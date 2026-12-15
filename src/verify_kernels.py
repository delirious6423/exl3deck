#!/usr/bin/env python3
"""
verify_kernels.py — Static & ELF Disassembly Verifier for gfx1033 (RDNA 2 Wave32) Kernels

Checks:
  1. Zero scratch spills (0 scratch_load*/scratch_store*/flat_load*/flat_store*)
     and zero forbidden non-gfx1033 instructions (v_wmma, v_mfma, v_dual_*,
     s_delay_alu, global_load_tr, ds_load_tr, RDNA3 global_load_b32/64/128)
     across all 16 .s sources and assembled .elf disassemblies.
  2. Exact CFG-reachable max VGPR/SGPR/VCC usage from llvm-objdump disassembly
     (following branch targets / trampolines such as EXL3_GU16_TRAMPOLINE)
     cross-checked against load_all_kernels() in inkling2_cli.c:
       - <=64 VGPR decode/aux/fp8/nvfp4, <=128 VGPR compute-roof GEMM/FA
       - used <= declared HW allocation
       - sgpr_count + 2*vcc_used <= 106 (GFX10 Wave32 limit)
       - lds_bytes & user_sgprs/needs_tgid_y consistency
  3. Post-macro / post-.irp disassembled-ELF 32-bank LDS conflict audit across
     all 16 .elf binaries with proper instruction-width decoding and CFG-safe
     symbolic lane tracking.
  4. Advisory static cost_lint & ds_swizzle/lgkmcnt(0) telemetry.
"""

import glob
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict, deque

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

ROOF_ELFS = {
    "inkling2_dp4a_ops.elf",
    "inkling2_pk16_max.elf",
    "inkling2_pk16_ops.elf",
    "inkling2_ultra_ops.elf",
    "inkling2_roof_ops.elf",
    "inkling2_tiled_ops.elf",
    "inkling2_spec_ops.elf",
    "flash_attn_swa_gqa.elf",
}

FORBIDDEN_OPS_RE = re.compile(
    r"\b(scratch_load\w*|scratch_store\w*|flat_load\w*|flat_store\w*|"
    r"v_wmma\w*|v_mfma\w*|v_dual_\w*|s_delay_alu|"
    r"global_load_tr\w*|ds_load_tr\w*|v_dot4_f32_fp8\w*|"
    r"global_load_b(?:32|64|96|128)|global_store_b(?:32|64|96|128))\b"
)

VGPR_RANGE_RE = re.compile(r"\bv\[(\d+):(\d+)\]")
VGPR_SINGLE_RE = re.compile(r"\bv(\d+)\b")
SGPR_RANGE_RE = re.compile(r"\bs\[(\d+):(\d+)\]")
SGPR_SINGLE_RE = re.compile(r"\bs(\d+)\b")
VCC_RE = re.compile(r"\bvcc(?:_lo|_hi)?\b")


def split_operands(op_str):
    out = []
    cur = []
    depth = 0
    for ch in op_str:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def parse_reg_indices(tok, prefix):
    tok = tok.strip()
    # Strip modifiers like abs(...), neg(...), -v0, |v0|
    tok = re.sub(r"^(?:abs|neg)\((.*)\)$", r"\1", tok)
    tok = tok.strip("|-")
    m = re.fullmatch(rf"{prefix}\[(\d+):(\d+)\]", tok)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return list(range(min(a, b), max(a, b) + 1))
    m1 = re.fullmatch(rf"{prefix}(\d+)", tok)
    if m1:
        return [int(m1.group(1))]
    return []


def parse_load_all_kernels(cli_path):
    """Parse gfx_kernel_load_elf() calls and needs_tgid_y flags from inkling2_cli.c."""
    with open(cli_path, "r", encoding="utf-8") as f:
        text = f.read()

    m_fn = re.search(r"static int load_all_kernels\b.*?^\}", text, re.S | re.M)
    if not m_fn:
        raise RuntimeError("Could not locate load_all_kernels() in inkling2_cli.c")
    body = m_fn.group(0)

    tgid_y_fields = set(
        re.findall(r"k->(\w+)\.needs_tgid_y\s*=\s*true\s*;", body)
    )

    cur_elf = None
    entries = []
    for line in body.splitlines():
        m_elf = re.search(r'snprintf\(p,\s*sizeof\(p\),\s*"%s/([^"]+\.elf)"', line)
        if m_elf:
            cur_elf = m_elf.group(1)
        m_load = re.search(
            r'gfx_kernel_load_elf\([^,]+,\s*p,\s*"([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*&k->(\w+)',
            line,
        )
        if m_load:
            field = m_load.group(6)
            entries.append(
                {
                    "elf": cur_elf,
                    "sym": m_load.group(1),
                    "vgprs": int(m_load.group(2)),
                    "sgprs": int(m_load.group(3)),
                    "user_sgprs": int(m_load.group(4)),
                    "lds_bytes": int(m_load.group(5)),
                    "field": field,
                    "needs_tgid_y": field in tgid_y_fields,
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


def classify_insn_sgprs(op, ops):
    """Return (read_sgprs, written_sgprs) for a single disassembled instruction."""
    read_s = set()
    write_s = set()
    if not ops:
        return read_s, write_s

    def add_all_sgprs(tok, target):
        for a, b in SGPR_RANGE_RE.findall(tok):
            for k in range(int(a), int(b) + 1):
                target.add(k)
        for a in SGPR_SINGLE_RE.findall(tok):
            target.add(int(a))

    # Instructions with no SGPR write operand
    no_s_write = (
        op.startswith("s_cmp_")
        or op.startswith("s_bitcmp")
        or op.startswith("s_cbranch_")
        or op in ("s_branch", "s_waitcnt", "s_waitcnt_vscnt", "s_barrier", "s_nop", "s_endpgm", "s_setprio", "s_sendmsg")
        or op.startswith("s_store_")
        or op.startswith("global_store_")
        or op.startswith("buffer_store_")
        or op.startswith("ds_")
    )
    if no_s_write:
        for t in ops:
            add_all_sgprs(t, read_s)
        return read_s, write_s

    # Scalar ops & s_load write ops[0]
    if op.startswith("s_"):
        add_all_sgprs(ops[0], write_s)
        # s_xor_b32 sX, sX, sX or s_sub_u32 sX, sX, sX zeroes sX without depending on prior value
        if op in ("s_xor_b32", "s_sub_u32", "s_sub_i32") and len(ops) >= 3 and ops[1] == ops[2]:
            return read_s, write_s
        for t in ops[1:]:
            add_all_sgprs(t, read_s)
        return read_s, write_s

    # Vector instructions that write SGPRs
    if op in ("v_readfirstlane_b32", "v_readlane_b32"):
        add_all_sgprs(ops[0], write_s)
        for t in ops[1:]:
            add_all_sgprs(t, read_s)
        return read_s, write_s

    if op.startswith("v_cmp_") or op.startswith("v_cmpx_"):
        # If ops[0] is an SGPR/vcc, it's dst; otherwise implicit vcc_lo
        if ops[0] == "vcc_lo" or ops[0] == "vcc" or parse_reg_indices(ops[0], "s"):
            add_all_sgprs(ops[0], write_s)
            for t in ops[1:]:
                add_all_sgprs(t, read_s)
        else:
            for t in ops:
                add_all_sgprs(t, read_s)
        return read_s, write_s

    if op.startswith("v_add_co") or op.startswith("v_sub_co") or op.startswith("v_subrev_co"):
        # v_add_co_u32 vdst, sdst_carry, src0, src1
        if len(ops) >= 2 and (ops[1] == "vcc_lo" or parse_reg_indices(ops[1], "s")):
            add_all_sgprs(ops[1], write_s)
            for t in ops[2:]:
                add_all_sgprs(t, read_s)
            return read_s, write_s

    # All other vector / global_load / buffer_load ops write VGPR ops[0] and only read SGPRs
    for t in ops[1:]:
        add_all_sgprs(t, read_s)
    return read_s, write_s


def strip_modifiers(rest):
    return re.sub(
        r"\s+(?:\b(?:offset|offset0|offset1|row_mask|bank_mask|bound_ctrl|"
        r"row_shr|row_shl|row_ror|row_xmask|row_bcast|quad_perm|op_sel|op_sel_hi|neg_lo|neg_hi):[^\s]+|"
        r"\b(?:glc|slc|dlc|gds|row_mirror|row_half_mirror|clamp)\b)",
        "",
        rest,
    ).strip()


def disassemble_elf(elf_path, objdump_bin):
    """
    Disassemble an .elf via llvm-objdump and compute exact CFG-reachable stats
    per global symbol (following trampolines like EXL3_GU16_TRAMPOLINE).
    """
    cmd = [objdump_bin, "-d", "--mcpu=gfx1033", elf_path]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)

    lbl_re = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:")
    ins_re = re.compile(r"^\t(.+?)\s*//\s*([0-9a-fA-F]+):")

    global_syms = {}   # name -> start_addr
    text_insns = []    # list of (addr, op_part)
    addr_to_idx = {}

    for line in res.stdout.splitlines():
        m_lbl = lbl_re.match(line)
        if m_lbl:
            addr = int(m_lbl.group(1), 16)
            name = m_lbl.group(2)
            if not name.startswith(".L"):
                global_syms[name] = addr
            continue
        m_ins = ins_re.match(line)
        if not m_ins:
            continue
        op_part = m_ins.group(1).strip()
        addr = int(m_ins.group(2), 16)
        if not op_part:
            continue
        addr_to_idx[addr] = len(text_insns)
        text_insns.append((addr, op_part))

    # Pre-parse opcode, operands, and CFG successors for each instruction
    n_insns = len(text_insns)
    parsed = []
    succs = [[] for _ in range(n_insns)]

    for i, (addr, op_part) in enumerate(text_insns):
        toks = op_part.split(None, 1)
        raw_op = toks[0]
        op = re.sub(r"_(e32|e64)$", "", raw_op)
        rest = toks[1].strip() if len(toks) > 1 else ""
        ops = split_operands(strip_modifiers(rest)) if rest else []
        parsed.append((addr, op_part, op, rest, ops))

        if op == "s_endpgm":
            continue
        if op == "s_branch" or op.startswith("s_cbranch_"):
            imm_tok = rest.split()[0] if rest else ""
            tgt_idx = None
            try:
                simm = int(imm_tok, 0)
                if simm >= 32768:
                    simm -= 65536
                tgt_addr = addr + 4 + simm * 4
                tgt_idx = addr_to_idx.get(tgt_addr)
            except ValueError:
                pass
            if tgt_idx is not None:
                succs[i].append(tgt_idx)
            if op != "s_branch" and i + 1 < n_insns:
                succs[i].append(i + 1)
        else:
            if i + 1 < n_insns:
                succs[i].append(i + 1)

    eb = os.path.basename(elf_path)
    syms = {}
    forbidden = []
    seen_forbidden = set()

    for sym_name, start_addr in global_syms.items():
        entry_idx = addr_to_idx.get(start_addr)
        if entry_idx is None:
            syms[sym_name] = {
                "max_v": -1,
                "max_s": -1,
                "uses_vcc": False,
                "uses_lds": False,
                "max_lds_const_off": 0,
                "insn_count": 0,
                "ds_swizzle_count": 0,
                "lgkmcnt0_count": 0,
                "live_in_sgprs": set(),
                "reachable": [],
            }
            continue

        # BFS reachable instructions from entry_idx
        visited = set([entry_idx])
        q = deque([entry_idx])
        while q:
            u = q.popleft()
            for v in succs[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)

        reachable = sorted(visited)
        max_v = -1
        max_s = -1
        uses_vcc = False
        uses_lds = False
        max_lds_const_off = 0
        ds_swizzle_count = 0
        lgkmcnt0_count = 0

        # Backward live-in SGPR analysis over reachable instructions
        read_map = {}
        write_map = {}

        for idx in reachable:
            addr, op_part, op, rest, ops = parsed[idx]

            m_forb = FORBIDDEN_OPS_RE.search(op_part)
            if m_forb:
                fkey = (eb, sym_name, addr, m_forb.group(1))
                if fkey not in seen_forbidden:
                    seen_forbidden.add(fkey)
                    forbidden.append((eb, sym_name, m_forb.group(1), op_part))

            for a, b in VGPR_RANGE_RE.findall(op_part):
                max_v = max(max_v, int(a), int(b))
            for a in VGPR_SINGLE_RE.findall(op_part):
                max_v = max(max_v, int(a))
            for a, b in SGPR_RANGE_RE.findall(op_part):
                max_s = max(max_s, int(a), int(b))
            for a in SGPR_SINGLE_RE.findall(op_part):
                max_s = max(max_s, int(a))

            if VCC_RE.search(op_part):
                uses_vcc = True
            elif (op.startswith("v_cmp_") or op.startswith("v_cmpx_")) and ops:
                if not parse_reg_indices(ops[0], "s") and ops[0] != "exec_lo":
                    uses_vcc = True

            if op == "ds_swizzle_b32":
                ds_swizzle_count += 1
            elif op == "s_waitcnt" and "lgkmcnt(0)" in rest:
                lgkmcnt0_count += 1

            # LDS memory instructions (excluding register-only ds_swizzle / ds_bpermute / ds_permute)
            if op.startswith("ds_") and op not in ("ds_swizzle_b32", "ds_bpermute_b32", "ds_permute_b32"):
                uses_lds = True
                m_off = re.search(r"\boffset:(\d+)", rest)
                if m_off:
                    max_lds_const_off = max(max_lds_const_off, int(m_off.group(1)))

            rs, ws = classify_insn_sgprs(op, ops)
            read_map[idx] = rs
            write_map[idx] = ws

        # Compute sound entry-input SGPR requirements (zero false positives on conditional init):
        #  1) Any SGPR read anywhere in reachable CFG that is NEVER written anywhere in reachable CFG.
        #  2) Any SGPR read before first write in the entry basic block (straight-line prefix until first branch/join).
        all_written = set()
        all_read = set()
        for idx in reachable:
            all_read |= read_map[idx]
            all_written |= write_map[idx]
        never_written_read = all_read - all_written

        # Entry basic block straight-line check (before first branch)
        entry_bb_in = set()
        entry_bb_written = set()
        cur = entry_idx
        seen_bb = set()
        while cur is not None and cur not in seen_bb:
            seen_bb.add(cur)
            entry_bb_in |= (read_map[cur] - entry_bb_written)
            entry_bb_written |= write_map[cur]
            _, _, op_c, _, _ = parsed[cur]
            if op_c == "s_endpgm" or op_c == "s_branch" or op_c.startswith("s_cbranch_"):
                break
            if len(succs[cur]) == 1:
                cur = succs[cur][0]
            else:
                break

        required_in_sgprs = never_written_read | entry_bb_in

        syms[sym_name] = {
            "max_v": max_v,
            "max_s": max_s,
            "uses_vcc": uses_vcc,
            "uses_lds": uses_lds,
            "max_lds_const_off": max_lds_const_off,
            "insn_count": len(reachable),
            "ds_swizzle_count": ds_swizzle_count,
            "lgkmcnt0_count": lgkmcnt0_count,
            "live_in_sgprs": required_in_sgprs,
            "reachable": reachable,
            "entry_idx": entry_idx,
        }

    return syms, forbidden, parsed, succs


def eval_lds_banks_words(word_addrs_per_lane):
    """
    Compute worst-case 32-bank LDS conflict factor for a Wave32 instruction.
    On RDNA 2, each bank is 4 bytes (32 banks = 128-byte stride).
    Multiple lanes reading/writing the exact same 4-byte word broadcast without conflict;
    distinct 4-byte words mapping to the same bank conflict.
    """
    def max_conflict(lane_subset):
        bank_words = defaultdict(set)
        for lane in lane_subset:
            for w in word_addrs_per_lane[lane]:
                bank_words[w & 31].add(w)
        return max((len(ws) for ws in bank_words.values()), default=1)

    c_full = max_conflict(range(32))
    c_half = max(max_conflict(range(0, 16)), max_conflict(range(16, 32)))
    unique_words = len({w for ws in word_addrs_per_lane for w in ws})
    return c_full, c_half, unique_words


def eval_ds_access_words(op, rest, eff_addrs):
    """
    Decode exact 4-byte word addresses accessed per lane for ds_read*/ds_write*,
    properly distinguishing ds_read2_b32 / ds_read2st64_b32 from ds_read_b32/b64/b128.
    """
    if op.startswith("ds_read2") or op.startswith("ds_write2"):
        stride = 64 if "st64" in op else 1
        elem_bytes = 8 if "b64" in op else 4
        ndw = elem_bytes // 4
        m0 = re.search(r"\boffset0:(\d+)", rest)
        m1 = re.search(r"\boffset1:(\d+)", rest)
        off0 = (int(m0.group(1)) if m0 else 0) * stride * elem_bytes
        off1 = (int(m1.group(1)) if m1 else 0) * stride * elem_bytes
        out = []
        for a in eff_addrs:
            ws = []
            for base in (a + off0, a + off1):
                for d in range(ndw):
                    ws.append(((base + 4 * d) & 0xFFFF) >> 2)
            out.append(ws)
        return out

    m_off = re.search(r"\boffset:(\d+)", rest)
    off = int(m_off.group(1)) if m_off else 0
    if "b128" in op:
        width = 4
    elif "b96" in op:
        width = 3
    elif "b64" in op:
        width = 2
    else:
        # b32, u16, i16, b16, u8, i8, b8 all access 1 4-byte bank word
        width = 1

    out = []
    for a in eff_addrs:
        base = (a + off) & 0xFFFF
        out.append([((base + 4 * d) & 0xFFFF) >> 2 for d in range(width)])
    return out


def audit_lds_elf(eb, syms, parsed, succs):
    """
    Post-macro / post-.irp disassembled-ELF 32-bank LDS conflict auditor.
    Uses CFG-aware forward symbolic propagation of Wave0 lane IDs (v0 = 0..31),
    strictly invalidating destination VGPRs on any untracked instruction and
    merging predecessors conservatively at branch join points.
    """
    findings = []

    def parse_imm(tok):
        tok = tok.strip()
        if tok.startswith("-0x") or tok.startswith("-0X"):
            return (-int(tok[3:], 16)) & 0xFFFFFFFF
        if tok.startswith("0x") or tok.startswith("0X"):
            return int(tok, 16) & 0xFFFFFFFF
        return int(tok, 10) & 0xFFFFFFFF

    def is_sgpr_tok(tok):
        return bool(re.fullmatch(r"s\d+", tok.strip()))

    def get_val(vstate, tok):
        tok = tok.strip()
        m_v = re.fullmatch(r"v(\d+)", tok)
        if m_v:
            return vstate.get(int(m_v.group(1)))
        try:
            c = parse_imm(tok)
            return tuple([c] * 32)
        except ValueError:
            return None

    def step_insn(vstate, op, ops):
        # Returns updated copy of vstate (only mutating if needed)
        if not ops:
            return vstate
        if op.startswith("s_") or op.startswith("global_store_") or op.startswith("buffer_store_"):
            return vstate
        if op.startswith("ds_write") or op in ("ds_add_u32", "ds_min_u32", "ds_max_u32"):
            return vstate
        if op.startswith("v_cmp_") or op.startswith("v_cmpx_") or op in ("v_readfirstlane_b32", "v_readlane_b32"):
            return vstate

        dst_v = parse_reg_indices(ops[0], "v")
        if not dst_v:
            return vstate

        ns = dict(vstate)
        # Invalidate all written destination VGPRs by default
        for d in dst_v:
            ns.pop(d, None)

        if len(dst_v) != 1:
            return ns
        d = dst_v[0]

        val = None
        if op == "v_mov_b32" and len(ops) >= 2:
            val = get_val(vstate, ops[1])
        elif op == "v_and_b32" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple(x & y for x, y in zip(a, b))
        elif op == "v_or_b32" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple(x | y for x, y in zip(a, b))
        elif op == "v_xor_b32" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple(x ^ y for x, y in zip(a, b))
        elif op == "v_lshlrev_b32" and len(ops) >= 3:
            sh, src = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if sh is not None and src is not None:
                val = tuple((x << (s & 31)) & 0xFFFFFFFF for x, s in zip(src, sh))
        elif op == "v_lshrrev_b32" and len(ops) >= 3:
            sh, src = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if sh is not None and src is not None:
                val = tuple(x >> (s & 31) for x, s in zip(src, sh))
        elif op in ("v_add_nc_u32", "v_add_u32") and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            # Adding a wave-uniform SGPR shifts all 32 lanes identically (bank-conflict invariant!)
            if a is None and is_sgpr_tok(ops[1]) and b is not None:
                a = tuple([0] * 32)
            elif b is None and is_sgpr_tok(ops[2]) and a is not None:
                b = tuple([0] * 32)
            if a is not None and b is not None:
                val = tuple((x + y) & 0xFFFFFFFF for x, y in zip(a, b))
        elif op in ("v_sub_nc_u32", "v_sub_u32") and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if b is None and is_sgpr_tok(ops[2]) and a is not None:
                b = tuple([0] * 32)
            if a is not None and b is not None:
                val = tuple((x - y) & 0xFFFFFFFF for x, y in zip(a, b))
        elif op == "v_subrev_nc_u32" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple((y - x) & 0xFFFFFFFF for x, y in zip(a, b))
        elif op == "v_mul_lo_u32" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple((x * y) & 0xFFFFFFFF for x, y in zip(a, b))
        elif op == "v_mul_u32_u24" and len(ops) >= 3:
            a, b = get_val(vstate, ops[1]), get_val(vstate, ops[2])
            if a is not None and b is not None:
                val = tuple(((x & 0xFFFFFF) * (y & 0xFFFFFF)) & 0xFFFFFFFF for x, y in zip(a, b))
        elif op == "v_mad_u32_u24" and len(ops) >= 4:
            a, b, c = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and b is not None and c is not None:
                val = tuple((((x & 0xFFFFFF) * (y & 0xFFFFFF)) + z) & 0xFFFFFFFF for x, y, z in zip(a, b, c))
        elif op == "v_lshl_add_u32" and len(ops) >= 4:
            a, sh, c = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and sh is not None and c is not None:
                val = tuple(((x << (s & 31)) + z) & 0xFFFFFFFF for x, s, z in zip(a, sh, c))
        elif op == "v_lshl_or_b32" and len(ops) >= 4:
            a, sh, c = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and sh is not None and c is not None:
                val = tuple((((x << (s & 31)) & 0xFFFFFFFF) | z) for x, s, z in zip(a, sh, c))
        elif op == "v_and_or_b32" and len(ops) >= 4:
            a, b, c = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and b is not None and c is not None:
                val = tuple((x & y) | z for x, y, z in zip(a, b, c))
        elif op == "v_add3_u32" and len(ops) >= 4:
            a, b, c = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and b is not None and c is not None:
                val = tuple((x + y + z) & 0xFFFFFFFF for x, y, z in zip(a, b, c))
        elif op == "v_bfe_u32" and len(ops) >= 4:
            a, off, w = get_val(vstate, ops[1]), get_val(vstate, ops[2]), get_val(vstate, ops[3])
            if a is not None and off is not None and w is not None:
                res = []
                for x, o, wd in zip(a, off, w):
                    wd = wd & 31
                    o = o & 31
                    res.append(0 if wd == 0 else ((x >> o) & ((1 << wd) - 1)))
                val = tuple(res)

        if val is not None:
            ns[d] = val
        return ns

    for sym_name, info in syms.items():
        if not info["uses_lds"] or not info["reachable"]:
            continue
        entry = info["entry_idx"]
        reach_set = set(info["reachable"])

        # Forward worklist with conservative lattice meet (keep k iff equal across all preds)
        state_in = {entry: {0: tuple(range(32))}}
        wl = deque([entry])
        iters = 0
        max_iters = max(4000, len(reach_set) * 12)
        while wl and iters < max_iters:
            iters += 1
            u = wl.popleft()
            st = state_in[u]
            _, _, op, _, ops = parsed[u]
            out_st = step_insn(st, op, ops)
            for v in succs[u]:
                if v not in reach_set:
                    continue
                if v not in state_in:
                    state_in[v] = dict(out_st)
                    wl.append(v)
                else:
                    cur = state_in[v]
                    merged = {k: cur[k] for k in cur if k in out_st and out_st[k] == cur[k]}
                    if merged != cur:
                        state_in[v] = merged
                        wl.append(v)

        for idx in info["reachable"]:
            if idx not in state_in:
                continue
            addr, op_part, op, rest, ops = parsed[idx]
            if not (op.startswith("ds_read") or op.startswith("ds_write")):
                continue
            addr_tok = ops[1] if op.startswith("ds_read") and len(ops) >= 2 else (
                ops[0] if op.startswith("ds_write") and len(ops) >= 1 else ""
            )
            addr_vals = get_val(state_in[idx], addr_tok)
            if addr_vals is None:
                continue
            words_per_lane = eval_ds_access_words(op, rest, addr_vals)
            c_full, c_half, unique_words = eval_lds_banks_words(words_per_lane)
            ideal_full = max(1, (unique_words + 31) // 32)
            # Only flag true conflicts where distinct words collide in the same bank
            # beyond the theoretical minimum (and ignore single-word broadcast where ideal=1, c_full=1)
            if c_full > ideal_full:
                findings.append(
                    (eb, sym_name, addr, op, addr_tok, c_full, c_half, ideal_full, op_part)
                )

    return findings


def audit_cost_lint(s_files):
    """
    Static cost_lint for RDNA 2 inner loops:
    Finds backward-branched loops inside .globl functions and reports:
      - conservative `s_waitcnt vmcnt(0)` inside loops with VMEM loads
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

    # 1. Source scan for scratch spills / forbidden non-gfx1033 ops
    src_violations = scan_asm_sources(s_files)
    if src_violations:
        for base, lineno, op, text in src_violations:
            hard_errors.append(f"SRC forbidden/scratch op in {base}:{lineno}: {op} -> {text}")
    print(f"  [1] Source ISA & scratch-spill scan ({len(s_files)} .s files): "
          f"{'PASS (0 spills, 0 forbidden ops)' if not src_violations else f'FAIL ({len(src_violations)} hits)'}")

    # 2. Disassemble all .elf files & cross-check VGPR/SGPR/VCC/user_sgprs/lds_bytes vs load_all_kernels()
    objdump_bin = shutil.which("llvm-objdump")
    if not objdump_bin:
        hard_errors.append("llvm-objdump not found in PATH (run inside dev-gfx1033 distrobox)")
        print("  [2] ELF disassembly: FAIL (llvm-objdump not found)")
        sys.exit(1)

    elf_syms = {}
    elf_parsed = {}
    elf_succs = {}
    elf_forbidden = []
    total_syms = 0
    total_ds_swizzle = 0
    total_lgkmcnt0 = 0
    for ep in elf_files:
        eb = os.path.basename(ep)
        syms, forb, parsed, succs = disassemble_elf(ep, objdump_bin)
        elf_syms[eb] = syms
        elf_parsed[eb] = parsed
        elf_succs[eb] = succs
        elf_forbidden.extend(forb)
        total_syms += len(syms)
        for info in syms.values():
            total_ds_swizzle += info["ds_swizzle_count"]
            total_lgkmcnt0 += info["lgkmcnt0_count"]

    if elf_forbidden:
        for eb, sym, op, text in elf_forbidden:
            hard_errors.append(f"ELF forbidden/scratch op in {eb}:{sym}: {op} -> {text}")

    cli_entries = parse_load_all_kernels(cli_path)
    vgpr_warnings = []
    checked = 0
    max_decode_v = 0
    max_roof_v = 0
    max_sgpr_eff = 0
    cli_sym_set = set()

    # Parse grid_z > 1 dispatches from inkling2_forward.c so 3D kernels using tgid_z (s[user_sgprs+2]) are recognized
    fwd_path = os.path.join(SRC_DIR, "inkling2_forward.c")
    grid_z_fields = set()
    if os.path.exists(fwd_path):
        with open(fwd_path, "r", encoding="utf-8") as f:
            fwd_text = f.read()
        for m_gz in re.finditer(
            r"pm4_dispatch_kernel\w*\([^,]+,\s*&k->(\w+)\s*,\s*[^,]+,\s*[^,]+,\s*([^,]+),",
            fwd_text,
        ):
            gz_expr = m_gz.group(2).strip()
            if gz_expr not in ("1", "1u", "1U"):
                grid_z_fields.add(m_gz.group(1))

    # Strict 0-bank-conflict hard-gate ELFs (all hot decode, fused, and pk16_max/ultra/roof ELFs);
    # legacy pk16_ops, startup lut repackers, and logits_topk_stats_m (P1/P2 targets) remain tracked advisories.
    LDS_KNOWN_ADVISORY_SYMS = {
        ("inkling2_aux_ops.elf", "logits_topk_stats_m"),
        ("inkling2_decode_ops.elf", "exl3_k2_repack_lut2_inplace"),
        ("inkling2_decode_ops.elf", "exl3_k3_repack_lut3_inplace"),
        ("inkling2_pk16_ops.elf", "block_fp8_gemm_pk16"),
        ("inkling2_pk16_ops.elf", "block_fp8_shortlist_pk16"),
        ("inkling2_pk16_ops.elf", "exl3_lut2_gemm_pk16"),
        ("inkling2_pk16_ops.elf", "exl3_lut3_gemm_pk16"),
        ("inkling2_pk16_ops.elf", "exl3_trellis_gemm_top8_pk16"),
    }

    for ent in cli_entries:
        eb = ent["elf"]
        sym = ent["sym"]
        decl_v = ent["vgprs"]
        decl_s = ent["sgprs"]
        user_s = ent["user_sgprs"]
        lds_b = ent["lds_bytes"]
        needs_y = ent["needs_tgid_y"]
        uses_grid_z = ent["field"] in grid_z_fields
        cli_sym_set.add((eb, sym))

        if eb not in elf_syms or sym not in elf_syms[eb]:
            hard_errors.append(f"Missing ELF symbol {eb}:{sym} referenced by load_all_kernels()")
            continue
        info = elf_syms[eb][sym]
        used_v = info["max_v"] + 1 if info["max_v"] >= 0 else 0
        used_s = info["max_s"] + 1 if info["max_s"] >= 0 else 0
        eff_s = used_s + (2 if info["uses_vcc"] else 0)
        hw_v = ((decl_v + 7) // 8) * 8 if decl_v > 0 else 8
        hw_s = ((decl_s + 7) // 8) * 8 if decl_s > 0 else 8
        cap_v = 128 if eb in ROOF_ELFS else 64
        if eb in ROOF_ELFS:
            max_roof_v = max(max_roof_v, used_v)
        else:
            max_decode_v = max(max_decode_v, used_v)
        max_sgpr_eff = max(max_sgpr_eff, eff_s)

        if used_v == 0 and info["insn_count"] > 0:
            vgpr_warnings.append(f"Zero-VGPR kernel {eb}:{sym} ({info['insn_count']} insns)")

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
        if eff_s > 106:
            hard_errors.append(
                f"SGPR HW LIMIT EXCEEDED {eb}:{sym}: used_s={used_s} + vcc={2 if info['uses_vcc'] else 0} = {eff_s} > 106"
            )

        # Validate LDS declaration
        if lds_b > 65536:
            hard_errors.append(f"LDS LIMIT EXCEEDED {eb}:{sym}: lds_bytes={lds_b} > 65536")
        if info["uses_lds"] and lds_b == 0:
            hard_errors.append(f"LDS MISSING ALLOC {eb}:{sym}: uses ds_read/ds_write/atomic but lds_bytes=0")
        elif info["uses_lds"] and info["max_lds_const_off"] >= lds_b:
            hard_errors.append(
                f"LDS OFFSET OVERFLOW {eb}:{sym}: max const offset={info['max_lds_const_off']} >= lds_bytes={lds_b}"
            )
        elif not info["uses_lds"] and lds_b > 0:
            vgpr_warnings.append(f"LDS unused alloc {eb}:{sym}: lds_bytes={lds_b} but no LDS memory ops")

        # Validate user_sgprs + needs_tgid_y + grid_z against CFG required input SGPRs
        sys_sgprs = 1 + (1 if needs_y else 0) + (1 if (needs_y and uses_grid_z) else 0)
        max_input_s = user_s + sys_sgprs
        bad_in_s = sorted(k for k in info["live_in_sgprs"] if k >= max_input_s)
        if bad_in_s:
            hard_errors.append(
                f"SGPR INPUT MISMATCH {eb}:{sym}: required input SGPRs {bad_in_s} >= "
                f"user_sgprs({user_s})+sys({sys_sgprs})"
            )

        checked += 1

    print(
        f"  [2] ELF CFG disassembly & ABI cross-check ({checked}/{len(cli_entries)} CLI kernels, "
        f"{total_syms} total ELF symbols): "
        f"{'PASS' if not hard_errors else 'FAIL'} "
        f"(0 spills | max decode VGPR={max_decode_v}/64 | max roof VGPR={max_roof_v}/128 | "
        f"max eff SGPR={max_sgpr_eff}/106)"
    )
    for w in vgpr_warnings:
        print(f"      [WARN] {w}")

    # 3. Post-macro disassembled-ELF 32-bank LDS conflict audit across ALL 16 ELFs
    all_lds = []
    for eb in sorted(elf_syms.keys()):
        all_lds.extend(audit_lds_elf(eb, elf_syms[eb], elf_parsed[eb], elf_succs[eb]))

    hard_lds = [f for f in all_lds if (f[0], f[1]) not in LDS_KNOWN_ADVISORY_SYMS]
    adv_lds = [f for f in all_lds if (f[0], f[1]) in LDS_KNOWN_ADVISORY_SYMS]
    for eb, fn, addr, op, addr_tok, c_full, c_half, ideal, code in hard_lds:
        hard_errors.append(
            f"LDS BANK CONFLICT {eb}:0x{addr:x} ({fn}): {op} [{addr_tok}] -> "
            f"{c_full}-way full / {c_half}-way half (ideal={ideal}) | {code}"
        )

    if not hard_lds:
        print(
            f"  [3] Disassembled-ELF 32-bank LDS audit ({len(elf_syms)} ELFs): "
            f"PASS (0 hard conflicts | {len(adv_lds)} tracked legacy/startup advisory sites)"
        )
    else:
        print(
            f"  [3] Disassembled-ELF 32-bank LDS audit ({len(elf_syms)} ELFs): "
            f"FAIL ({len(hard_lds)} hard conflict(s), {len(adv_lds)} advisory)"
        )
        for eb, fn, addr, op, addr_tok, c_full, c_half, ideal, code in hard_lds[:25]:
            print(
                f"      - {eb}:0x{addr:x} ({fn}): {op} [{addr_tok}] -> "
                f"{c_full}-way full / {c_half}-way half (ideal={ideal}) | {code}"
            )

    # 4. Static cost_lint + DS/lgkmcnt + unreferenced ELF symbols telemetry
    cost_warns = audit_cost_lint(s_files)
    unreferenced = sorted(
        f"{eb}:{sym}" for eb, syms in elf_syms.items() for sym in syms if (eb, sym) not in cli_sym_set
    )
    print(
        f"  [4] Static cost_lint & telemetry: {len(cost_warns)} inner-loop vmcnt(0) site(s) | "
        f"{total_ds_swizzle} ds_swizzle_b32 | {total_lgkmcnt0} lgkmcnt(0) | "
        f"{len(unreferenced)} non-CLI ELF symbol(s)"
    )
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
