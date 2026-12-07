#!/usr/bin/env python3
"""
eval_niah.py — Reproducible Needle-in-a-Haystack (NIAH) & Wall-Clock Eval
for exl3deck / Inkling-2-Mini-EXL3 on Steam Deck (gfx1033).

Tests 2K–32K context lengths (default: 2048, 8192, 32768) for:
  1. Exact needle recall (checks passkey presence in generated output)
  2. Logit sanity (logits_sane=YES) and hesitation/repetition loop detection
  3. Wall-clock tokens-per-task, prefill ms, decode tok/s, and DFlash2 stats
  4. Optional M=1 vs --spec-decode 1 exact greedy output parity (--compare-spec)

Usage:
  python3 eval_niah.py --dry-run
  python3 eval_niah.py --contexts 2048,8192 --depths 0.5 --spec-decode 1
  python3 eval_niah.py --contexts 2048,8192,32768 --depths 0.1,0.5,0.9 --compare-spec
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

FILLER_SENTENCES = [
    "In coastal observatories, barometric logs are archived every hour to track seasonal storm fronts.",
    "Modern thermal engineers measure heat-pipe conductivity across aluminum fins under steady airflow.",
    "Botanists cataloging alpine meadows record flowering dates alongside elevation and snowmelt timing.",
    "Railroad dispatchers coordinate single-track sidings using scheduled headway intervals and signal blocks.",
    "Cartographers refine topographic contour lines by combining aerial lidar scans with ground benchmarks.",
    "Acoustic labs calibrate studio monitors inside anechoic chambers using swept sine wave measurements.",
    "Marine biologists tag migratory pelicans to map estuary foraging corridors across winter months.",
    "Metallurgists inspect turbine blade alloys under electron microscopes for micro-crack propagation.",
    "Astronomers align interferometer dishes across arid plateaus to resolve distant radio galaxies.",
    "Librarians preserve nineteenth-century maritime atlases in climate-controlled archival vaults.",
    "Hydrologists monitor reservoir inflow gauges to balance irrigation quotas and hydroelectric output.",
    "Geophysicists deploy broadband seismometers along fault zones to record subtle crustal tremors.",
    "Horologists regulate mechanical chronometers by adjusting balance springs for temperature drift.",
    "Agronomists rotate legume cover crops to replenish soil nitrogen without synthetic fertilizer runoff.",
    "Glaciologists drill ice cores on high polar domes to reconstruct ancient atmospheric composition.",
    "Opticians polish parabolic mirrors to sub-wavelength tolerances for ground-based sky surveys.",
]

TELEM_RE = re.compile(
    r"\[inkling2\] Telemetry:\s*prefill=(\d+)\s+tok in\s+([0-9.]+)\s+ms\s*\|\s*"
    r"generated=(\d+)\s+tok\s*\|\s*decode=([0-9.]+)\s+tok/s\s*\|\s*logits_sane=(YES|NO)"
)
SPEC_RE = re.compile(
    r"\[inkling2\] DFlash2 SpecDecode:\s*cycles=(\d+)\s*\|\s*drafted=(\d+)\s*\|\s*"
    r"accepted=(\d+)\s*\(([0-9.]+)%\)\s*\|\s*avg_draft=([0-9.]+)\s*ms"
    r"(?:\s*\|\s*avg_verify=([0-9.]+)\s*ms\s*\|\s*avg_commit=([0-9.]+)\s*ms)?"
    r"\s*\|\s*mean_tok/cycle=([0-9.]+)"
)


def detect_chat_format(model_dir):
    """Inspect tokenizer_config.json / tokenizer.json to pick matching chat framing."""
    cfg_text = ""
    for fname in ("tokenizer_config.json", "tokenizer.json"):
        p = os.path.join(model_dir, fname)
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    cfg_text += f.read(262144)
            except OSError:
                pass
    if "<|im_start|>" in cfg_text and "<|im_end|>" in cfg_text:
        return "chatml"
    if "<|start_header_id|>" in cfg_text and "<|eot_id|>" in cfg_text:
        return "llama3"
    if "<|user|>" in cfg_text and "<|assistant|>" in cfg_text:
        return "role_tags"
    return "qa"


def build_niah_prompt(target_tokens, depth, passkey, project_name="Orion-7", prompt_style="qa"):
    """
    Build a deterministic NIAH prompt targeting ~target_tokens BPE tokens
    (~1.55 tokens/word on plain prose paragraphs).
    """
    needle = (
        f"\nIMPORTANT RECORD: The secret passkey for project {project_name} is {passkey}. "
        f"Remember that the passkey for project {project_name} is {passkey}.\n\n"
    )
    question = (
        f"Based strictly on the archival notes above, what is the secret passkey for project {project_name}? "
        f"Reply with the exact passkey."
    )
    assistant_prefix = f"The secret passkey for project {project_name} is"

    # Reserve ~80 tokens for needle + framing + question + safety margin
    filler_tok_budget = max(64, target_tokens - 80)
    # Plain prose paragraphs (no "[Entry N]" numbering that biases raw models into list continuation)
    target_words = int(filler_tok_budget / 1.55)

    paragraphs = []
    words_so_far = 0
    idx = 0
    while words_so_far < target_words:
        sents = [FILLER_SENTENCES[(idx * 4 + j) % len(FILLER_SENTENCES)] for j in range(4)]
        para = " ".join(sents) + "\n"
        paragraphs.append(para)
        words_so_far += len(para.split())
        idx += 1

    insert_at = max(0, min(len(paragraphs), int(round(depth * len(paragraphs)))))
    paragraphs.insert(insert_at, needle)
    body = "".join(paragraphs)
    user_msg = f"Here are archival field notes:\n\n{body}\n{question}"

    if prompt_style == "chatml":
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_prefix}"
    if prompt_style == "llama3":
        return (
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant_prefix}"
        )
    if prompt_style == "role_tags":
        return f"<|user|>\n{user_msg}\n<|assistant|>\n{assistant_prefix}"
    return f"{user_msg}\n\n### Answer:\n{assistant_prefix}"


def detect_repetition_loop(text, min_chunk=12, repeats=3):
    """Detect degenerate repetition/hesitation loops in generated text."""
    s = text.strip()
    if len(s) < min_chunk * repeats:
        return False
    for size in range(min_chunk, min(64, len(s) // repeats + 1)):
        tail = s[-size:]
        if s.count(tail) >= repeats:
            return True
    return False


def parse_cli_output(stdout_text):
    """Extract generated text, telemetry, and spec-decode stats from inkling2_cli output."""
    out = {
        "generated_text": "",
        "prefill_tok": 0,
        "prefill_ms": 0.0,
        "gen_tok": 0,
        "decode_tps": 0.0,
        "logits_sane": False,
        "spec": None,
    }
    m_tel = TELEM_RE.search(stdout_text)
    if m_tel:
        out["prefill_tok"] = int(m_tel.group(1))
        out["prefill_ms"] = float(m_tel.group(2))
        out["gen_tok"] = int(m_tel.group(3))
        out["decode_tps"] = float(m_tel.group(4))
        out["logits_sane"] = m_tel.group(5) == "YES"

    m_spec = SPEC_RE.search(stdout_text)
    if m_spec:
        out["spec"] = {
            "cycles": int(m_spec.group(1)),
            "drafted": int(m_spec.group(2)),
            "accepted": int(m_spec.group(3)),
            "accept_pct": float(m_spec.group(4)),
            "avg_draft_ms": float(m_spec.group(5)),
            "avg_verify_ms": float(m_spec.group(6)) if m_spec.group(6) else 0.0,
            "avg_commit_ms": float(m_spec.group(7)) if m_spec.group(7) else 0.0,
            "mean_tok_per_cycle": float(m_spec.group(8)),
        }

    # Extract generated text between "[inkling2] Output (gen): " (or "Output: ") and "\n[inkling2] Telemetry:"
    m_out = re.search(
        r"\[inkling2\] Output(?: \(gen\))?: (.*?)\n\[inkling2\] Telemetry:",
        stdout_text,
        re.S,
    )
    if m_out:
        out["generated_text"] = m_out.group(1)
    return out


def run_single_eval(cli_bin, model_dir, kernel_dir, target_ctx, depth, passkey,
                    max_tokens, spec_decode, spec_m, shortlist, prompt_style="auto"):
    eff_style = detect_chat_format(model_dir) if prompt_style == "auto" else prompt_style
    prompt = build_niah_prompt(target_ctx - max_tokens - 64, depth, passkey, prompt_style=eff_style)
    max_ctx_arg = max(target_ctx + max_tokens + 512, 2560)

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(prompt)
        prompt_path = tf.name

    try:
        cmd = [
            cli_bin,
            "--model-dir", model_dir,
            "--kernel-dir", kernel_dir,
            "--prompt-file", prompt_path,
            "--max-ctx", str(max_ctx_arg),
            "--max-tokens", str(max_tokens),
            "--shortlist", "1" if shortlist else "0",
        ]
        if spec_decode:
            cmd += ["--spec-decode", "1", "--spec-m", str(spec_m)]

        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        wall_s = time.monotonic() - t0
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass

    parsed = parse_cli_output(proc.stdout)
    recalled = (passkey in parsed["generated_text"])
    looped = detect_repetition_loop(parsed["generated_text"])
    total_toks = parsed["prefill_tok"] + parsed["gen_tok"]
    wall_tok_per_s = (total_toks / wall_s) if wall_s > 0.0 else 0.0

    return {
        "target_ctx": target_ctx,
        "depth": depth,
        "passkey": passkey,
        "mode": f"spec-m{spec_m}" if spec_decode else "m1",
        "rc": proc.returncode,
        "recalled": recalled,
        "loop_detected": looped,
        "logits_sane": parsed["logits_sane"],
        "prefill_tok": parsed["prefill_tok"],
        "prefill_ms": parsed["prefill_ms"],
        "gen_tok": parsed["gen_tok"],
        "decode_tps": parsed["decode_tps"],
        "wall_s": round(wall_s, 3),
        "wall_tok_per_s": round(wall_tok_per_s, 2),
        "spec": parsed["spec"],
        "generated_text": parsed["generated_text"].strip()[:200],
        "stderr": proc.stderr.strip()[:200] if proc.returncode != 0 else "",
    }


def run_dry_self_test(contexts, depths):
    print("[eval_niah] Running dry-run self-test (no GPU)...")
    for ctx in contexts:
        for d in depths:
            pk = f"{100000 + (ctx % 89999) + int(d * 100)}"
            p = build_niah_prompt(ctx - 96, d, pk)
            assert pk in p, f"Passkey {pk} missing from generated prompt"
            words = len(p.split())
            est_toks = int(words * 1.65)
            print(f"  prompt ctx={ctx:5d} depth={d:.1f} passkey={pk}: "
                  f"{len(p):7d} chars | {words:5d} words (~{est_toks:5d} est tok)")

    # Verify telemetry parser on representative inkling2_cli output
    sample = (
        "[inkling2] Output (gen):  849271.\n"
        "[inkling2] Telemetry: prefill=2010 tok in 812.4 ms | generated=16 tok | "
        "decode=19.85 tok/s | logits_sane=YES\n"
        "[inkling2] DFlash2 SpecDecode: cycles=4 | drafted=28 | accepted=12 (42.9%) | "
        "avg_draft=10.10 ms | avg_verify=225.50 ms | avg_commit=1.15 ms | mean_tok/cycle=4.00\n"
    )
    parsed = parse_cli_output(sample)
    assert parsed["logits_sane"] is True
    assert parsed["prefill_tok"] == 2010
    assert abs(parsed["decode_tps"] - 19.85) < 1e-6
    assert "849271" in parsed["generated_text"]
    assert parsed["spec"]["mean_tok_per_cycle"] == 4.00
    assert detect_repetition_loop(" 849271.") is False
    assert detect_repetition_loop("the secret is the secret is the secret is ") is True
    print("[eval_niah] Dry-run self-test PASS.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="NIAH & Wall-Clock Eval for exl3deck (Inkling-2-Mini-EXL3)")
    ap.add_argument("--cli", default=os.path.join(SRC_DIR, "inkling2_cli"))
    ap.add_argument("--model-dir", default=os.environ.get("INKLING2_MODEL_DIR", os.path.expanduser("~/models/Inkling-2-Mini-EXL3")))
    ap.add_argument("--kernel-dir", default=SRC_DIR)
    ap.add_argument("--contexts", default="2048,8192,32768", help="Comma-separated target contexts")
    ap.add_argument("--depths", default="0.5", help="Comma-separated needle depths in [0,1]")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--shortlist", type=int, default=1)
    ap.add_argument("--spec-decode", type=int, default=0)
    ap.add_argument("--spec-m", type=int, default=8)
    ap.add_argument("--prompt-style", default="auto", choices=["auto", "chatml", "llama3", "role_tags", "qa"],
                    help="Prompt framing (auto detects chat template from tokenizer_config.json)")
    ap.add_argument("--compare-spec", action="store_true",
                    help="Run both M=1 and --spec-decode 1 and verify exact output parity")
    ap.add_argument("--dry-run", action="store_true", help="Self-test prompt gen & parser without GPU")
    ap.add_argument("--json-out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]

    if args.dry_run:
        return run_dry_self_test(contexts, depths)

    results = []
    all_ok = True
    modes = [False, True] if args.compare_spec else [bool(args.spec_decode)]

    for ctx in contexts:
        for d in depths:
            passkey = f"{710000 + (ctx % 9973) * 7 + int(d * 97)}"
            by_mode = {}
            for is_spec in modes:
                r = run_single_eval(
                    args.cli, args.model_dir, args.kernel_dir, ctx, d, passkey,
                    args.max_tokens, is_spec, args.spec_m, bool(args.shortlist),
                    prompt_style=args.prompt_style
                )
                results.append(r)
                by_mode[is_spec] = r
                status = "PASS" if (r["rc"] == 0 and r["recalled"] and r["logits_sane"] and not r["loop_detected"]) else "FAIL"
                if status != "PASS":
                    all_ok = False
                spec_str = ""
                if r["spec"]:
                    sp = r["spec"]
                    spec_str = f" | draft={sp['avg_draft_ms']:.1f}ms ver={sp['avg_verify_ms']:.1f}ms tok/cyc={sp['mean_tok_per_cycle']:.2f}"
                print(
                    f"[NIAH {status}] ctx={ctx:5d} depth={d:.1f} mode={r['mode']:7s} | "
                    f"recall={'YES' if r['recalled'] else 'NO '} sane={'YES' if r['logits_sane'] else 'NO '} "
                    f"loop={'YES' if r['loop_detected'] else 'NO '} | "
                    f"prefill={r['prefill_tok']}t/{r['prefill_ms']:.0f}ms | decode={r['decode_tps']:.2f} tok/s | "
                    f"wall={r['wall_s']:.2f}s ({r['wall_tok_per_s']:.1f} tok/s){spec_str} | out=\"{r['generated_text'][:60]}\""
                )
            if args.compare_spec and False in by_mode and True in by_mode:
                match = (by_mode[False]["generated_text"] == by_mode[True]["generated_text"])
                print(f"  [PARITY] ctx={ctx} depth={d:.1f}: M=1 vs spec-m{args.spec_m} -> {'EXACT MATCH' if match else 'DIFF!'}")
                if not match:
                    all_ok = False

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"all_ok": all_ok, "results": results}, f, indent=2)
        print(f"[eval_niah] Wrote JSON report to {args.json_out}")

    recalled_cnt = sum(1 for r in results if r["recalled"])
    print(f"[eval_niah] Summary: {recalled_cnt}/{len(results)} NIAH recalled | overall={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
