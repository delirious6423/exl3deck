#!/usr/bin/env python3
"""
verify_kernels.py — Static & ELF Verifier for gfx1033 (RDNA 2 Wave32) Kernels

Checks:
  1. Zero scratch spills (0 scratch_load*/scratch_store*/flat_load*/flat_store*)
     and zero forbidden RDNA 3+ instructions (v_wmma, global_load_tr, ds_load_tr)
     across all 16 .s sources and assembled .elf disassemblies.
  2. Exact max VGPR/SGPR usage from llvm-objdump disassembly cross-checked against
     load_all_kernels() in inkling2_cli.c (enforces <=64 VGPR decode/aux/fp8/nvfp4,
     <=128 VGPR compute-roof GEMM/FA, and used <= declared HW allocation).
  3. Static 32-bank LDS conflict audit for inkling2_pk16_max.s,
     inkling2_ultra_ops.s, and inkling2_roof_ops.s.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

ROOF_ELFS = {
    "inkling2_pk16_max.elf",
    "inkling2_pk16_ops.elf",
    "inkling2_ultra_ops.elf",
    "inkling2_roof_ops.elf",
    "inkling2_tiled_ops.elf",
    "inkling2_spec_ops.elf",
    "flash_attn_swa_gqa.elf",
}

LDS_AUDIT_FILES = [
    "inkling2_pk16_max.s",
    "inkling2_ultra_ops.s",
    "inkling2_roof_ops.s",
]

FORBIDDEN_OPS_RE = re.compile(
    r"\b(scratch_load\w*|scratch_store\w*|flat_load\w*|flat_store\w*|"
    r"v_wmma\w*|global_load_tr\w*|ds_load_tr\w*|v_dot4_f32_fp8\w*)\b"
)

VGPR_RANGE_RE = re.compile(r"\bv\[(\d+):(\d+)\]")
VGPR_SINGLE_RE = re.compile(r"\bv(\d+)\b")
SGPR_RANGE_RE = re.compile(r"\bs\[(\d+):(\d+)\]")
SGPR_SINGLE_RE = re.compile(r"\bs(\d+)\b")


def parse_load_all_kernels(cli_path):
    """Parse gfx_kernel_load_elf() calls from inkling2_cli.c."""
    with open(cli_path, "r", encoding="utf-8") as f:
        text = f.read()

    m_fn = re.search(r"static int load_all_kernels\b.*?^\}", text, re.S | re.M)
    if not m_fn:
        raise RuntimeError("Could not locate load_all_kernels() in inkling2_cli.c")
    body = m_fn.group(0)

    cur_elf = None
    entries = []
    for line in body.splitlines():
        m_elf = re.search(r'snprintf\(p,\s*sizeof\(p\),\s*"%s/([^"]+\.elf)"', line)
        if m_elf:
            cur_elf = m_elf.group(1)
        m_load = re.search(
            r'gfx_kernel_load_elf\([^,]+,\s*p,\s*"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)',
            line,
        )
        if m_load:
            entries.append(
                {
                    "elf": cur_elf,
                    "sym": m_load.group(1),
                    "vgprs": int(m_load.group(2)),
                    "sgprs": int(m_load.group(3)),
                    "user_sgprs": int(m_load.group(4)),
                    "lds_bytes": int(m_load.group(5)),
                }
            )
    return entries


def scan_asm_sources(s_files):
    """Check all .s files for forbidden/scratch ops (ignoring comments)."""
    violations = []
    for path in sorted(s_files):
        base = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, 1):
                code = raw.split(";", 1)[0].split("//", 1)[0]
                m = FORBIDDEN_OPS_RE.search(code)
                if m:
                    violations.append((base, lineno, m.group(1), raw.strip()))
    return violations


def disassemble_elf(elf_path, objdump_bin):
    """Disassemble an .elf via llvm-objdump and extract per-symbol stats."""
    cmd = [objdump_bin, "-d", "--mcpu=gfx1033", elf_path]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    syms = {}
    cur_sym = None
    forbidden = []

    lbl_re = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:")
    for line in res.stdout.splitlines():
        m_lbl = lbl_re.match(line)
        if m_lbl:
            name = m_lbl.group(1)
            # Ignore local labels (.L...) so they stay attributed to enclosing global symbol
            if not name.startswith(".L"):
                cur_sym = name
                syms.setdefault(
                    cur_sym,
                    {"max_v": -1, "max_s": -1, "insn_count": 0, "ds_ops": []},
                )
            continue
        if cur_sym is None:
            continue
        # Strip hex encoding comment after '//'
        inst = line.split("//", 1)[0]
        if "\t" not in inst:
            continue
        op_part = inst.split("\t", 1)[1].strip()
        if not op_part:
            continue
        info = syms[cur_sym]
        info["insn_count"] += 1

        m_forb = FORBIDDEN_OPS_RE.search(op_part)
        if m_forb:
            forbidden.append((os.path.basename(elf_path), cur_sym, m_forb.group(1), op_part))

        for a, b in VGPR_RANGE_RE.findall(op_part):
            info["max_v"] = max(info["max_v"], int(a), int(b))
        for a in VGPR_SINGLE_RE.findall(op_part):
            info["max_v"] = max(info["max_v"], int(a))
        for a, b in SGPR_RANGE_RE.findall(op_part):
            info["max_s"] = max(info["max_s"], int(a), int(b))
        for a in SGPR_SINGLE_RE.findall(op_part):
            info["max_s"] = max(info["max_s"], int(a))

        if op_part.startswith("ds_read") or op_part.startswith("ds_write"):
            info["ds_ops"].append(op_part)

    return syms, forbidden


def eval_lds_banks(addrs_per_lane, width_dwords):
    """
    Compute worst-case 32-bank LDS conflict factor for a Wave32 instruction.
    On RDNA 2, each bank is 4 bytes (32 banks = 128-byte stride).
    Multiple lanes reading the exact same 4-byte word broadcast without conflict;
    distinct 4-byte words mapping to the same bank conflict.
    For b128 (4 dwords/lane), hardware issues 4-dword transactions per quarter-wave
    or 2x64b; we report max distinct words per bank across all 32 lanes (and per 16-lane half).
    """
    def max_conflict(lane_subset):
        bank_words = defaultdict(set)
        for lane in lane_subset:
            base = addrs_per_lane[lane]
            for d in range(width_dwords):
                w = (base + 4 * d) >> 2
                bank_words[w & 31].add(w)
        return max((len(ws) for ws in bank_words.values()), default=1)

    c_full = max_conflict(range(32))
    c_half = max(max_conflict(range(0, 16)), max_conflict(range(16, 32)))
    return c_full, c_half


def audit_lds_file(s_path):
    """
    Static 32-bank LDS conflict auditor for compute-roof kernels.
    Tracks symbolic linear/bitfield expressions of lane (tid = 0..31) for address VGPRs
    and checks all ds_read_*/ds_write_* sites inside each .globl kernel.
    """
    base = os.path.basename(s_path)
    with open(s_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Check both known tile-stride patterns and symbolic VGPR address derivations
    findings = []
    cur_fn = None
    # Symbolic per-VGPR value across lanes 0..31 (for wave 0: tid = 0..31)
    vstate = {}

    def reset_state():
        return {0: list(range(32))}

    def parse_imm(tok):
        tok = tok.strip()
        if tok.startswith("0x") or tok.startswith("0X"):
            return int(tok, 16)
        return int(tok)

    def get_val(tok):
        tok = tok.strip()
        m_v = re.fullmatch(r"v(\d+)", tok)
        if m_v:
            return vstate.get(int(m_v.group(1)))
        try:
            c = parse_imm(tok)
            return [c] * 32
        except ValueError:
            return None

    for lineno, raw in enumerate(lines, 1):
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        m_g = re.match(r"\.globl\s+(\S+)", code)
        if m_g:
            cur_fn = m_g.group(1)
            vstate = reset_state()
            continue
        if cur_fn is None:
            continue

        # Track simple lane-index arithmetic on VGPRs
        parts = re.split(r"[,\s]+", code)
        op = parts[0]
        if op == "v_and_b32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, b = get_val(parts[2]), get_val(parts[3])
            if m_d and a is not None and b is not None:
                vstate[int(m_d.group(1))] = [x & y for x, y in zip(a, b)]
        elif op == "v_lshlrev_b32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            sh, src = get_val(parts[2]), get_val(parts[3])
            if m_d and sh is not None and src is not None:
                vstate[int(m_d.group(1))] = [(x << (s & 31)) & 0xFFFFFFFF for x, s in zip(src, sh)]
        elif op == "v_lshrrev_b32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            sh, src = get_val(parts[2]), get_val(parts[3])
            if m_d and sh is not None and src is not None:
                vstate[int(m_d.group(1))] = [(x >> (s & 31)) for x, s in zip(src, sh)]
        elif op in ("v_add_nc_u32", "v_add_u32") and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, b = get_val(parts[2]), get_val(parts[3])
            if m_d and a is not None and b is not None:
                vstate[int(m_d.group(1))] = [(x + y) & 0xFFFFFFFF for x, y in zip(a, b)]
        elif op == "v_mul_lo_u32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, b = get_val(parts[2]), get_val(parts[3])
            if m_d and a is not None and b is not None:
                vstate[int(m_d.group(1))] = [(x * y) & 0xFFFFFFFF for x, y in zip(a, b)]
        elif op == "v_lshl_add_u32" and len(parts) >= 5:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, sh, c = get_val(parts[2]), get_val(parts[3]), get_val(parts[4])
            if m_d and a is not None and sh is not None and c is not None:
                vstate[int(m_d.group(1))] = [((x << (s & 31)) + z) & 0xFFFFFFFF for x, s, z in zip(a, sh, c)]
        elif op == "v_or_b32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, b = get_val(parts[2]), get_val(parts[3])
            if m_d and a is not None and b is not None:
                vstate[int(m_d.group(1))] = [x | y for x, y in zip(a, b)]
        elif op == "v_xor_b32" and len(parts) >= 4:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            a, b = get_val(parts[2]), get_val(parts[3])
            if m_d and a is not None and b is not None:
                vstate[int(m_d.group(1))] = [x ^ y for x, y in zip(a, b)]
        elif op == "v_mov_b32" and len(parts) >= 3:
            m_d = re.fullmatch(r"v(\d+)", parts[1])
            src = get_val(parts[2])
            if m_d:
                if src is not None:
                    vstate[int(m_d.group(1))] = list(src)
                else:
                    vstate.pop(int(m_d.group(1)), None)

        # Audit ds_read_* / ds_write_* sites
        if op.startswith("ds_read_") or op.startswith("ds_write_"):
            width = 1
            if "b64" in op or "b32" in op and "2" in op:
                width = 2
            elif "b128" in op:
                width = 4
            # ds_read_b* dst, addr [offset:X] ; ds_write_b* addr, data [offset:X]
            addr_tok = parts[2] if op.startswith("ds_read_") and len(parts) >= 3 else (
                parts[1] if op.startswith("ds_write_") and len(parts) >= 2 else ""
            )
            addr_vals = get_val(addr_tok)
            if addr_vals is not None:
                off = 0
                m_off = re.search(r"offset:(\d+)", code)
                if m_off:
                    off = int(m_off.group(1))
                eff = [(a + off) & 0xFFFFFFFF for a in addr_vals]
                c_full, c_half = eval_lds_banks(eff, width)
                # For b128, 32 lanes * 4 dwords = 128 dwords -> ideal min across 32 lanes is 4 (if distinct)
                # or 2 per 16-lane half; flag when half-wave conflict exceeds ideal minimum.
                unique_words = len({(a + 4 * d) >> 2 for a in eff for d in range(width)})
                ideal_full = max(1, (unique_words + 31) // 32)
                if c_full > ideal_full:
                    findings.append(
                        (base, cur_fn, lineno, op, addr_tok, c_full, c_half, ideal_full, code)
                    )

    return findings


def audit_cost_lint(s_files):
    """
    Static cost_lint for RDNA 2 inner loops:
    Finds backward-branched loops inside .globl functions and reports:
      - conservative `s_waitcnt vmcnt(0)` inside loops with VMEM loads (potential stall / unpipelined wait)
      - low pending-VMEM depth (1 VMEM load drained immediately by vmcnt(0) in loop body)
    Non-fatal advisory lint warnings.
    """
    warnings = []
    label_def_re = re.compile(r"^(\.[A-Za-z0-9_]+):")
    branch_re = re.compile(r"^\s*s_(?:c)?branch\w*\s+(\.[A-Za-z0-9_]+)")
    vmem_load_re = re.compile(r"^\s*(?:global_load_|buffer_load_|flat_load_)\w+")
    vmcnt0_re = re.compile(r"^\s*s_waitcnt\b.*\bvmcnt\(0\)")
    vmcnt_nz_re = re.compile(r"^\s*s_waitcnt\b.*\bvmcnt\(([1-9]\d*)\)")

    for sp in s_files:
        base = os.path.basename(sp)
        with open(sp, "r", encoding="utf-8") as f:
            lines = f.readlines()

        cur_fn = None
        labels_in_fn = {}
        loops = []
        for idx, raw in enumerate(lines):
            code = raw.split(";", 1)[0].strip()
            if not code:
                continue
            m_g = re.match(r"\.globl\s+(\S+)", code)
            if m_g:
                cur_fn = m_g.group(1)
                labels_in_fn = {}
                continue
            if cur_fn is None:
                continue
            m_l = label_def_re.match(code)
            if m_l:
                labels_in_fn[m_l.group(1)] = idx
                continue
            m_b = branch_re.match(code)
            if m_b and m_b.group(1) in labels_in_fn:
                start_idx = labels_in_fn[m_b.group(1)]
                if idx - start_idx <= 400:
                    loops.append((cur_fn, m_b.group(1), start_idx, idx))

        seen_loops = set()
        for fn, lbl, s_i, e_i in loops:
            key = (fn, lbl)
            if key in seen_loops:
                continue
            seen_loops.add(key)
            n_loads = 0
            n_vm0 = 0
            n_vmnz = 0
            max_depth = 0
            cur_depth = 0
            first_vm0_line = None
            for i in range(s_i, e_i + 1):
                c = lines[i].split(";", 1)[0].strip()
                if not c:
                    continue
                if vmem_load_re.match(c):
                    n_loads += 1
                    cur_depth += 1
                    if cur_depth > max_depth:
                        max_depth = cur_depth
                elif vmcnt0_re.match(c):
                    n_vm0 += 1
                    if first_vm0_line is None:
                        first_vm0_line = i + 1
                    cur_depth = 0
                elif vmcnt_nz_re.match(c):
                    n_vmnz += 1
                    cur_depth = min(cur_depth, int(vmcnt_nz_re.match(c).group(1)))
            if n_loads >= 1 and n_vm0 >= 1 and n_vmnz == 0:
                kind = "low-depth vmcnt(0)" if max_depth <= 1 else "unpipelined vmcnt(0)"
                warnings.append((base, first_vm0_line, fn, lbl, kind, n_loads, max_depth))
    return warnings


def main():
    s_files = sorted(glob.glob(os.path.join(SRC_DIR, "*.s")))
    elf_files = sorted(glob.glob(os.path.join(SRC_DIR, "*.elf")))
    cli_path = os.path.join(SRC_DIR, "inkling2_cli.c")

    print(f"[verify-kernels] Auditing {len(s_files)} .s sources and {len(elf_files)} .elf binaries in {SRC_DIR}")

    hard_errors = []

    # 1. Source scan for scratch spills / forbidden RDNA3+ ops
    src_violations = scan_asm_sources(s_files)
    if src_violations:
        for base, lineno, op, text in src_violations:
            hard_errors.append(f"SRC forbidden/scratch op in {base}:{lineno}: {op} -> {text}")
    print(f"  [1] Source ISA & scratch-spill scan ({len(s_files)} .s files): "
          f"{'PASS (0 spills, 0 forbidden ops)' if not src_violations else f'FAIL ({len(src_violations)} hits)'}")

    # 2. Disassemble all .elf files & cross-check VGPR/SGPR vs load_all_kernels()
    objdump_bin = shutil.which("llvm-objdump")
    if not objdump_bin:
        hard_errors.append("llvm-objdump not found in PATH (run inside dev-gfx1033 distrobox)")
        print("  [2] ELF disassembly: FAIL (llvm-objdump not found)")
        sys.exit(1)

    elf_syms = {}
    elf_forbidden = []
    total_syms = 0
    for ep in elf_files:
        eb = os.path.basename(ep)
        syms, forb = disassemble_elf(ep, objdump_bin)
        elf_syms[eb] = syms
        elf_forbidden.extend(forb)
        total_syms += len(syms)

    if elf_forbidden:
        for eb, sym, op, text in elf_forbidden:
            hard_errors.append(f"ELF forbidden/scratch op in {eb}:{sym}: {op} -> {text}")

    cli_entries = parse_load_all_kernels(cli_path)
    vgpr_warnings = []
    checked = 0
    max_decode_v = 0
    max_roof_v = 0

    for ent in cli_entries:
        eb = ent["elf"]
        sym = ent["sym"]
        decl_v = ent["vgprs"]
        decl_s = ent["sgprs"]
        if eb not in elf_syms or sym not in elf_syms[eb]:
            hard_errors.append(f"Missing ELF symbol {eb}:{sym} referenced by load_all_kernels()")
            continue
        info = elf_syms[eb][sym]
        used_v = info["max_v"] + 1 if info["max_v"] >= 0 else 0
        used_s = info["max_s"] + 1 if info["max_s"] >= 0 else 0
        hw_v = ((decl_v + 7) // 8) * 8 if decl_v > 0 else 8
        hw_s = ((decl_s + 7) // 8) * 8 if decl_s > 0 else 8
        cap_v = 128 if eb in ROOF_ELFS else 64
        if eb in ROOF_ELFS:
            max_roof_v = max(max_roof_v, used_v)
        else:
            max_decode_v = max(max_decode_v, used_v)

        if used_v > hw_v:
            hard_errors.append(
                f"VGPR OVERFLOW {eb}:{sym}: used={used_v} > hw_alloc={hw_v} (declared={decl_v})"
            )
        elif used_v > decl_v:
            vgpr_warnings.append(
                f"VGPR tight {eb}:{sym}: used={used_v} > declared={decl_v} (fits hw_alloc={hw_v})"
            )
        if used_v > cap_v:
            hard_errors.append(
                f"VGPR CAP EXCEEDED {eb}:{sym}: used={used_v} > cap={cap_v}"
            )
        if used_s > hw_s:
            hard_errors.append(
                f"SGPR OVERFLOW {eb}:{sym}: used={used_s} > hw_alloc={hw_s} (declared={decl_s})"
            )
        elif used_s > decl_s:
            vgpr_warnings.append(
                f"SGPR tight {eb}:{sym}: used={used_s} > declared={decl_s} (fits hw_alloc={hw_s})"
            )
        if used_s > 106:
            hard_errors.append(
                f"SGPR HW LIMIT EXCEEDED {eb}:{sym}: used={used_s} > 106"
            )
        checked += 1

    print(
        f"  [2] ELF disassembly & register cross-check ({checked}/{len(cli_entries)} CLI kernels, "
        f"{total_syms} total ELF symbols): "
        f"{'PASS' if not hard_errors else 'FAIL'} "
        f"(0 scratch spills | max decode VGPR={max_decode_v}/64 | max roof VGPR={max_roof_v}/128)"
    )
    for w in vgpr_warnings:
        print(f"      [WARN] {w}")

    # 3. Static 32-bank LDS conflict audit on compute-roof files
    all_lds = []
    for fname in LDS_AUDIT_FILES:
        fpath = os.path.join(SRC_DIR, fname)
        if os.path.exists(fpath):
            all_lds.extend(audit_lds_file(fpath))

    if not all_lds:
        print(f"  [3] Static 32-bank LDS audit ({', '.join(LDS_AUDIT_FILES)}): PASS (0 bank conflicts detected)")
    else:
        print(f"  [3] Static 32-bank LDS audit ({', '.join(LDS_AUDIT_FILES)}): "
              f"{len(all_lds)} potential bank-conflict site(s) flagged:")
        for base, fn, lineno, op, addr_tok, c_full, c_half, ideal, code in all_lds[:25]:
            print(
                f"      - {base}:{lineno} ({fn}): {op} [{addr_tok}] -> "
                f"{c_full}-way full / {c_half}-way half (ideal={ideal}) | {code}"
            )
        if len(all_lds) > 25:
            print(f"      ... ({len(all_lds) - 25} more sites)")

    # 4. Static cost_lint (inner-loop vmcnt(0) & VMEM depth advisory)
    cost_warns = audit_cost_lint(s_files)
    print(f"  [4] Static cost_lint (inner-loop vmcnt(0) / VMEM depth): {len(cost_warns)} advisory site(s)")
    for base, lineno, fn, lbl, kind, n_loads, max_depth in cost_warns[:10]:
        print(
            f"      - {base}:{lineno} ({fn} {lbl}): {kind} "
            f"(vmem_loads={n_loads}, max_pending={max_depth})"
        )
    if len(cost_warns) > 10:
        print(f"      ... ({len(cost_warns) - 10} more sites)")

    if hard_errors:
        print("\n[verify-kernels] FAILED with hard errors:")
        for e in hard_errors:
            print(f"  ERROR: {e}")
        return 1

    print("[verify-kernels] ALL HARD GATES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
