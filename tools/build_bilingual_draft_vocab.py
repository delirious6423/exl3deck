#!/usr/bin/env python3
"""
build_bilingual_draft_vocab.py — P3 Bilingual-Pinned 49K Draft Vocab Sidecar (IK2DV01)

Zero external dependencies (Python 3.9+ standard library only).

Constructs a deterministic bilingual-pinned DFlash2 / shortlist vocabulary sidecar
("IK2DV01\\0", default 49,152 entries, multiple of 128) that explicitly pins:
  1. All Inkling-2 ChatML / tool / control special tokens
  2. All 256 byte-fallback single-byte tokens (guarantees 100% lossless byte coverage)
  3. Existing high-frequency English / code / JSON shortlist base (df2-vocab-32k.u32)
  4. Explicit Traditional Chinese (zh-TW) / CJK Unified Ideographs + CJK punctuation quota
     so bilingual zh-TW + en agent & ASR summarization decode never falls off the shortlist cliff!

Binary format ("IK2DV01\\0", little-endian):
  Header (32 B):
    char     magic[8]            = "IK2DV01\\0"
    uint32_t version             = 1
    uint32_t vocab_size          = full model vocab size (e.g. 201024)
    uint32_t shortlist_size      = multiple of 128 (e.g. 49152)
    uint32_t pinned_cjk          = count of CJK / zh-TW tokens in shortlist
    uint32_t pinned_special_byte = count of pinned special + byte-fallback tokens
    uint32_t crc32               = IEEE CRC32 over uint32_t ids[shortlist_size]
    uint32_t reserved            = 0
  Payload:
    uint32_t ids[shortlist_size] (strictly unique, each < vocab_size)
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import zlib
from typing import Dict, List, Optional, Set, Tuple

IK2DV01_MAGIC = b"IK2DV01\x00"
IK2DV01_VERSION = 1


def _build_gpt2_cp_to_byte() -> Dict[int, int]:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    cp_to_b: Dict[int, int] = {}
    n = 0
    for b in range(256):
        cp = b if b in direct else (256 + n)
        if b not in direct:
            n += 1
        cp_to_b[cp] = b
    return cp_to_b


GPT2_CP_TO_BYTE = _build_gpt2_cp_to_byte()


def decode_bytelevel_token(piece: str) -> bytes:
    out = bytearray()
    for ch in piece:
        cp = ord(ch)
        if cp in GPT2_CP_TO_BYTE:
            out.append(GPT2_CP_TO_BYTE[cp])
        else:
            out.extend(ch.encode("utf-8", errors="ignore"))
    return bytes(out)


def is_cjk_text(raw: bytes) -> bool:
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    for ch in s:
        cp = ord(ch)
        if (
            (0x4E00 <= cp <= 0x9FFF)    # CJK Unified Ideographs (zh-TW / zh-CN)
            or (0x3400 <= cp <= 0x4DBF) # CJK Extension A
            or (0x3000 <= cp <= 0x303F) # CJK Symbols & Punctuation
            or (0x3100 <= cp <= 0x312F) # Bopomofo (Zhuyin)
            or (0xFF00 <= cp <= 0xFFEF) # Fullwidth punctuation (，。：！？)
        ):
            return True
    return False


def build_bilingual_shortlist(
    vocab_map: Dict[str, int],
    added_special_ids: List[int],
    vocab_size: int,
    target_size: int = 49152,
    base_shortlist_ids: Optional[List[int]] = None,
    min_cjk_quota: int = 12000,
) -> Tuple[List[int], Dict[str, int]]:
    """Build deterministic bilingual-pinned shortlist of exact length `target_size`."""
    if target_size <= 0 or target_size > vocab_size:
        raise ValueError(f"target_size={target_size} out of range [1..{vocab_size}]")

    id_to_raw: Dict[int, bytes] = {}
    for piece, tid in vocab_map.items():
        if 0 <= tid < vocab_size:
            id_to_raw[tid] = decode_bytelevel_token(piece)

    selected: List[int] = []
    seen: Set[int] = set()

    def add_id(tid: int) -> bool:
        if 0 <= tid < vocab_size and tid not in seen and len(selected) < target_size:
            seen.add(tid)
            selected.append(tid)
            return True
        return False

    # Tier 1a: Pin all special / ChatML / tool tokens
    pinned_sp = 0
    for tid in sorted(set(added_special_ids)):
        if add_id(tid):
            pinned_sp += 1

    # Tier 1b: Pin all 256 single-byte fallback tokens
    pinned_byte = 0
    single_byte_ids: Dict[int, int] = {}
    for tid, raw in id_to_raw.items():
        if len(raw) == 1 and raw[0] not in single_byte_ids:
            single_byte_ids[raw[0]] = tid
    for b in range(256):
        if b in single_byte_ids and add_id(single_byte_ids[b]):
            pinned_byte += 1

    # Tier 2: Pin CJK / Traditional Chinese (zh-TW) anchor tokens (sorted by lowest BPE rank first!)
    cjk_candidates = sorted(tid for tid, raw in id_to_raw.items() if is_cjk_text(raw))
    # First include any CJK tokens already in base_shortlist, then fill up to min_cjk_quota
    cjk_count = sum(1 for tid in selected if tid in id_to_raw and is_cjk_text(id_to_raw[tid]))
    base_set = set(base_shortlist_ids or [])
    if base_shortlist_ids:
        # Reserve room for min_cjk_quota while keeping base English/code/JSON shortlist intact!
        cjk_in_base = sum(1 for tid in base_shortlist_ids if tid not in seen and tid in id_to_raw and is_cjk_text(id_to_raw[tid]))
        extra_cjk_needed = max(0, min(min_cjk_quota - cjk_count - cjk_in_base, len(cjk_candidates)))
        base_budget = max(0, target_size - len(selected) - extra_cjk_needed)
        added_base = 0
        for tid in base_shortlist_ids:
            if added_base >= base_budget:
                break
            if add_id(tid):
                added_base += 1
                if tid in id_to_raw and is_cjk_text(id_to_raw[tid]):
                    cjk_count += 1

    # Pin CJK / zh-TW anchors up to min_cjk_quota (or until shortlist full)
    for tid in cjk_candidates:
        if cjk_count >= min_cjk_quota or len(selected) >= target_size:
            break
        if add_id(tid):
            cjk_count += 1

    # Tier 3: Fill remaining slots from lowest BPE token IDs (highest corpus frequency)
    for tid in range(vocab_size):
        if len(selected) >= target_size:
            break
        if add_id(tid):
            if tid in id_to_raw and is_cjk_text(id_to_raw[tid]):
                cjk_count += 1

    stats = {
        "vocab_size": vocab_size,
        "shortlist_size": len(selected),
        "pinned_special": pinned_sp,
        "pinned_bytes": pinned_byte,
        "pinned_cjk": cjk_count,
        "total_cjk_in_vocab": len(cjk_candidates),
        "base_overlap": sum(1 for tid in selected if tid in base_set),
    }
    return selected, stats


def write_ik2dv01(out_path: str, ids: List[int], vocab_size: int, pinned_cjk: int, pinned_sb: int) -> None:
    payload = struct.pack(f"<{len(ids)}I", *ids)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = struct.pack(
        "<8sIIIIII",
        IK2DV01_MAGIC,
        IK2DV01_VERSION,
        vocab_size,
        len(ids),
        pinned_cjk,
        pinned_sb,
        crc,
    )
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)


def read_ik2dv01(path: str) -> Tuple[dict, List[int]]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 32:
        raise ValueError("IK2DV01 file too short")
    magic, ver, vocab_sz, sl_sz, p_cjk, p_sb, crc = struct.unpack("<8sIIIIII", data[:32])
    if magic != IK2DV01_MAGIC or ver != IK2DV01_VERSION:
        raise ValueError(f"Invalid IK2DV01 header: magic={magic!r} ver={ver}")
    payload = data[32:]
    if len(payload) != sl_sz * 4:
        raise ValueError("IK2DV01 payload length mismatch")
    if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("IK2DV01 CRC32 mismatch")
    ids = list(struct.unpack(f"<{sl_sz}I", payload))
    return {
        "version": ver,
        "vocab_size": vocab_sz,
        "shortlist_size": sl_sz,
        "pinned_cjk": p_cjk,
        "pinned_special_byte": p_sb,
        "crc32": crc,
    }, ids


def run_selftest() -> int:
    vocab: Dict[str, int] = {}
    # 256 byte tokens
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    n = 0
    for b in range(256):
        cp = b if b in direct else (256 + n)
        if b not in direct:
            n += 1
        vocab[chr(cp)] = b
    # English tokens
    for i in range(256, 700):
        vocab[f"tok_{i}"] = i
    # Traditional Chinese (zh-TW) tokens (strictly unique chars)
    zh_chars = list(dict.fromkeys("繁體中文測試台北訂單金額確認時間地址客服系統記憶模型加速推論工具呼叫"))
    for idx, ch in enumerate(zh_chars):
        vocab[ch] = 700 + idx
    specials = [900, 901, 902]
    vocab["<|message_user|>"] = 900
    vocab["<|content_text|>"] = 901
    vocab["<|content_model_end_sampling|>"] = 902

    ids, stats = build_bilingual_shortlist(
        vocab, specials, vocab_size=1024, target_size=384,
        base_shortlist_ids=list(range(256, 512)), min_cjk_quota=len(zh_chars),
    )
    assert len(ids) == 384 and len(set(ids)) == 384
    assert stats["pinned_special"] == 3 and stats["pinned_bytes"] == 256
    assert stats["pinned_cjk"] == len(zh_chars)
    for sp in specials:
        assert sp in ids

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.ik2dv01")
        write_ik2dv01(p, ids, 1024, stats["pinned_cjk"], stats["pinned_special"] + stats["pinned_bytes"])
        meta, loaded = read_ik2dv01(p)
        assert loaded == ids and meta["pinned_cjk"] == len(zh_chars)
    print(f"[build_bilingual_draft_vocab] SELFTEST PASS: {stats}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Bilingual-Pinned 49K DFlash2 Draft Vocab Sidecar (IK2DV01)")
    ap.add_argument("--model-dir", type=str, default=None, help="Path to Inkling-2-Mini-EXL3 directory")
    ap.add_argument("--out", type=str, default=None, help="Output IK2DV01 sidecar path")
    ap.add_argument("--size", type=int, default=49152, help="Shortlist size (multiple of 128, default: 49152)")
    ap.add_argument("--min-cjk", type=int, default=12000, help="Minimum pinned CJK/zh-TW tokens (default: 12000)")
    ap.add_argument("--selftest", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if not args.model_dir:
        ap.error("--model-dir is required unless --selftest is given")
    if args.size % 128 != 0:
        ap.error("--size must be a multiple of 128 for GPU shortlist warp alignment")

    tok_path = os.path.join(args.model_dir, "tokenizer.json")
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    vocab_map = tj["model"]["vocab"]
    added_ids = [int(a["id"]) for a in tj.get("added_tokens", []) if "id" in a]
    vocab_size = max(max(vocab_map.values()) + 1, (max(added_ids) + 1) if added_ids else 0)
    cfg_path = os.path.join(args.model_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cj = json.load(f)
        vocab_size = max(vocab_size, int(cj.get("text_config", cj).get("vocab_size", vocab_size)))

    base_ids = None
    base_path = os.path.join(args.model_dir, "dflash2", "df2-vocab-32k.u32")
    if os.path.isfile(base_path):
        with open(base_path, "rb") as f:
            raw = f.read()
        base_ids = list(struct.unpack(f"<{len(raw) // 4}I", raw))

    ids, stats = build_bilingual_shortlist(
        vocab_map, added_ids, vocab_size, target_size=args.size,
        base_shortlist_ids=base_ids, min_cjk_quota=args.min_cjk,
    )
    out_path = args.out or os.path.join(args.model_dir, "dflash2", f"df2-vocab-{args.size // 1024}k.ik2dv01")
    write_ik2dv01(out_path, ids, vocab_size, stats["pinned_cjk"], stats["pinned_special"] + stats["pinned_bytes"])
    print(f"[build_bilingual_draft_vocab] Wrote {out_path}: {json.dumps(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
