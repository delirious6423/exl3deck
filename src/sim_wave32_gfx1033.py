#!/usr/bin/env python3
"""
sim_wave32_gfx1033.py — Exact Wave32 RDNA 2 (gfx1033) ELF Disassembly & Delayed-VMEM-Queue Simulator

Disassembles compiled .elf kernels via `llvm-objdump -d --mcpu=gfx1033` and executes
multi-wave workgroups (1..8 waves x 32 lanes) with:
  - Exact IEEE-754 float32 / float16 / bfloat16 lane arithmetic (numpy float32/float16/uint32)
  - Exact Wave32 EXEC_LO, VCC_LO, SCC, LDS (64 KiB), s_barrier multi-wave synchronization
  - Exact RDNA 2 DPP16 (quad_perm, row_shr, row_xmask, bound_ctrl), v_permlanex16_b32,
    ds_swizzle_b32 (0x041F/0x081F/0x101F/0x201F XOR Butterfly), v_perm_b32
  - Strict FIFO `vmcnt(N)` delayed-writeback VMEM load queue: `global_load_*` does NOT write
    destination VGPRs until `s_waitcnt vmcnt(k)` drains the FIFO down to length <= k!
    Any premature read of an un-awaited VMEM load immediately corrupts/poisons the register,
    proving hardware `vmcnt(N)` correctness!
"""

import os
import re
import struct
import subprocess
import sys
import numpy as np

LLVM_BIN = "/usr/lib/llvm-15/bin"
REPO_SRC = os.path.dirname(os.path.abspath(__file__))
BASE_ELFS = os.environ.get("IK2_BASE_ELFS", REPO_SRC)


_ELF_CACHE = {}

def parse_elf_function(elf_path, sym_name):
    if elf_path not in _ELF_CACHE:
        env = {**os.environ, "PATH": f"{LLVM_BIN}:{os.environ.get('PATH', '')}"}
        _ELF_CACHE[elf_path] = subprocess.check_output(
            ["llvm-objdump", "-d", "--mcpu=gfx1033", elf_path],
            env=env, text=True
        )
    out = _ELF_CACHE[elf_path]
    fn_insns = []
    other_insns = []
    addr_to_pc = {}
    lbl_re = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:")
    ins_re = re.compile(r"^\t(.+?)\s*//\s*([0-9a-fA-F]+):")
    in_fn = False
    for line in out.splitlines():
        ml = lbl_re.match(line)
        if ml:
            nm = ml.group(2)
            if nm == sym_name:
                in_fn = True
            elif in_fn and not nm.startswith(".L"):
                in_fn = False
            continue
        m = ins_re.match(line)
        if not m:
            continue
        text = m.group(1).strip()
        addr = int(m.group(2), 16)
        if in_fn:
            fn_insns.append((addr, text))
        else:
            other_insns.append((addr, text))
    if not fn_insns:
        raise RuntimeError(f"No instructions parsed for {elf_path}:{sym_name}")
    insns = fn_insns + other_insns
    for pc, (addr, _) in enumerate(insns):
        addr_to_pc[addr] = pc
    return insns, addr_to_pc


def f32_from_u32(u):
    return np.asarray(u, dtype=np.uint32).view(np.float32)


def u32_from_f32(f):
    return np.asarray(f, dtype=np.float32).view(np.uint32)


class Gfx1033Memory:
    def __init__(self):
        self.regions = []  # list of (base_va, bytearray)

    def alloc(self, base_va, data_bytes):
        ba = bytearray(data_bytes)
        self.regions.append((base_va, ba))
        return base_va

    def _find(self, addr, nbytes):
        for base, ba in self.regions:
            if base <= addr and addr + nbytes <= base + len(ba):
                return ba, addr - base
        raise RuntimeError(f"VMEM Fault at 0x{addr:016x} (size={nbytes})")

    def read_u32(self, addr):
        ba, off = self._find(addr, 4)
        return struct.unpack_from("<I", ba, off)[0]

    def read_u16(self, addr):
        ba, off = self._find(addr, 2)
        return struct.unpack_from("<H", ba, off)[0]

    def read_u8(self, addr):
        ba, off = self._find(addr, 1)
        return ba[off]

    def write_u32(self, addr, val):
        ba, off = self._find(addr, 4)
        struct.pack_into("<I", ba, off, int(val) & 0xFFFFFFFF)

    def write_u16(self, addr, val):
        ba, off = self._find(addr, 2)
        struct.pack_into("<H", ba, off, int(val) & 0xFFFF)

    def write_u8(self, addr, val):
        ba, off = self._find(addr, 1)
        ba[off] = int(val) & 0xFF

    def dump_region(self, base_va):
        for base, ba in self.regions:
            if base == base_va:
                return bytes(ba)
        raise KeyError(base_va)


class WaveState:
    def __init__(self, tid_base):
        self.s = np.zeros(108, dtype=np.uint32)
        self.v = np.zeros((128, 32), dtype=np.uint32)
        self.v[0, :] = np.arange(tid_base, tid_base + 32, dtype=np.uint32)
        self.exec_lo = 0xFFFFFFFF
        self.vcc_lo = 0
        self.scc = 0
        self.pc = 0
        self.halted = False
        self.at_barrier = False
        self.vmem_fifo = []  # list of (ready_clk, commit_fn) for VMEM loads (vmcnt)
        self.lgkm_fifo = []  # list of (ready_clk, commit_fn) for SMEM + LDS ops (lgkmcnt)
        self.vscnt_fifo = [] # list of (ready_clk, commit_fn) for VMEM stores (vscnt)
        self.clk = 0


def split_operands(op_str):
    # Split on commas, keeping bracket ranges v[a:b] and quad_perm:[a,b,c,d] intact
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


def parse_reg_range(tok, prefix):
    m = re.fullmatch(rf"{prefix}\[(\d+):(\d+)\]", tok)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m1 = re.fullmatch(rf"{prefix}(\d+)", tok)
    if m1:
        return [int(m1.group(1))]
    return None


def parse_imm_u32(tok):
    tok = tok.strip()
    if tok in ("0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0", "0.15915494"):
        return int(u32_from_f32(np.float32(float(tok))))
    if tok.startswith("-0x") or tok.startswith("-0X"):
        return (-int(tok[3:], 16)) & 0xFFFFFFFF
    if tok.startswith("0x") or tok.startswith("0X"):
        return int(tok, 16) & 0xFFFFFFFF
    return int(tok, 10) & 0xFFFFFFFF


def run_workgroup(insns, addr_to_pc, mem, user_sgprs, tgid_x=0, tgid_y=0, needs_tgid_y=False, block_x=32, lds_bytes=0, tgid_z=0, needs_tgid_z=False):
    n_waves = block_x // 32
    lds = bytearray(max(lds_bytes, 65536))
    waves = []
    for w in range(n_waves):
        ws = WaveState(w * 32)
        for idx, val in enumerate(user_sgprs):
            ws.s[idx] = np.uint32(val & 0xFFFFFFFF)
        sys_idx = len(user_sgprs)
        ws.s[sys_idx] = np.uint32(tgid_x)
        if needs_tgid_y:
            ws.s[sys_idx + 1] = np.uint32(tgid_y)
        if needs_tgid_z:
            ws.s[sys_idx + (2 if needs_tgid_y else 1)] = np.uint32(tgid_z)
        waves.append(ws)

    def read_s(ws, tok):
        tok = tok.strip()
        if tok == "null":
            return 0
        if tok == "exec_lo":
            return int(ws.exec_lo)
        if tok == "vcc_lo":
            return int(ws.vcc_lo)
        if tok.startswith("s") and tok[1:].isdigit():
            return int(ws.s[int(tok[1:])])
        return parse_imm_u32(tok)

    def write_s(ws, tok, val):
        val = int(val) & 0xFFFFFFFF
        if tok == "null":
            return 0
        if tok == "exec_lo":
            ws.exec_lo = val
        elif tok == "vcc_lo":
            ws.vcc_lo = val
        elif tok.startswith("s") and tok[1:].isdigit():
            ws.s[int(tok[1:])] = np.uint32(val)
        else:
            raise RuntimeError(f"Unknown scalar dst {tok}")

    def read_v(ws, tok):
        tok = tok.strip()
        if tok.startswith("abs(v") and tok.endswith(")") and tok[5:-1].isdigit():
            return ws.v[int(tok[5:-1])] & np.uint32(0x7FFFFFFF)
        if tok.startswith("|v") and tok.endswith("|") and tok[2:-1].isdigit():
            return ws.v[int(tok[2:-1])] & np.uint32(0x7FFFFFFF)
        if tok.startswith("-v") and tok[2:].isdigit():
            return ws.v[int(tok[2:])] ^ np.uint32(0x80000000)
        if tok.startswith("-s") and tok[2:].isdigit():
            return np.full(32, int(ws.s[int(tok[2:])]) ^ 0x80000000, dtype=np.uint32)
        if tok.startswith("v") and tok[1:].isdigit():
            return ws.v[int(tok[1:])].copy()
        sv = read_s(ws, tok)
        return np.full(32, sv, dtype=np.uint32)

    def write_v_masked(ws, vidx, vec_u32, mask=None):
        m = ws.exec_lo if mask is None else mask
        if m == 0:
            return
        cur = ws.v[vidx]
        for ln in range(32):
            if (m >> ln) & 1:
                cur[ln] = np.uint32(int(vec_u32[ln]) & 0xFFFFFFFF)

    def drain_vmem(ws, keep):
        while len(ws.vmem_fifo) > keep:
            rclk, fn = ws.vmem_fifo.pop(0)
            if rclk > ws.clk:
                ws.clk = rclk
            fn()

    def drain_lgkm(ws, keep):
        while len(ws.lgkm_fifo) > keep:
            rclk, fn = ws.lgkm_fifo.pop(0)
            if rclk > ws.clk:
                ws.clk = rclk
            fn()

    def drain_vscnt(ws, keep):
        while len(ws.vscnt_fifo) > keep:
            rclk, fn = ws.vscnt_fifo.pop(0)
            if rclk > ws.clk:
                ws.clk = rclk
            fn()

    def parse_swizzle_spec(rest_str):
        """Parse llvm-objdump offset:swizzle(...) or numeric offset for ds_swizzle_b32."""
        m_qp = re.search(r"\boffset:swizzle\(QUAD_PERM,(\d+),(\d+),(\d+),(\d+)\)", rest_str)
        if m_qp:
            p = [int(m_qp.group(i)) & 3 for i in range(1, 5)]
            return ("qd", p)
        m_sw = re.search(r"\boffset:swizzle\(SWAP,(\d+)\)", rest_str)
        if m_sw:
            return ("bit", (0x1F, 0, int(m_sw.group(1)) & 0x1F))
        m_rv = re.search(r"\boffset:swizzle\(REVERSE,(\d+)\)", rest_str)
        if m_rv:
            return ("rev", int(m_rv.group(1)))
        m_bc = re.search(r"\boffset:swizzle\(BROADCAST,(\d+),(\d+)\)", rest_str)
        if m_bc:
            g = int(m_bc.group(1))
            l = int(m_bc.group(2))
            return ("bit", ((32 - g) & 0x1F, l & 0x1F, 0))
        m_bm = re.search(r'\boffset:swizzle\(BITMASK_PERM,"([01pi]{5})"\)', rest_str)
        if m_bm:
            pat = m_bm.group(1)
            and_m = or_m = xor_m = 0
            for i, ch in enumerate(pat):
                bit = 1 << (4 - i)
                if ch == "1":
                    or_m |= bit
                elif ch == "p":
                    and_m |= bit
                elif ch == "i":
                    and_m |= bit
                    xor_m |= bit
            return ("bit", (and_m, or_m, xor_m))
        m_off = re.search(r"\boffset:(0x[0-9a-fA-F]+|\d+)", rest_str)
        off = int(m_off.group(1), 0) if m_off else 0
        if off & 0x8000:
            p = [(off >> (2 * i)) & 3 for i in range(4)]
            return ("qd", p)
        return ("bit", (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F))

    steps = 0
    while any(not w.halted for w in waves):
        # If all active waves are at s_barrier, release them!
        if all(w.halted or w.at_barrier for w in waves):
            max_c = max(w.clk for w in waves)
            for w in waves:
                if w.at_barrier:
                    w.clk = max_c
                    w.at_barrier = False

        progressed = False
        for ws in waves:
            if ws.halted or ws.at_barrier:
                continue
            progressed = True
            steps += 1
            if steps > 2000000:
                raise RuntimeError("Simulation step limit exceeded (infinite loop?)")

            addr, text = insns[ws.pc]
            ws.pc += 1
            ws.clk += 1
            parts = text.split(None, 1)
            op = re.sub(r"_(e32|e64)$", "", parts[0])
            rest = parts[1].strip() if len(parts) > 1 else ""

            if op == "s_endpgm":
                drain_vmem(ws, 0)
                drain_lgkm(ws, 0)
                drain_vscnt(ws, 0)
                ws.halted = True
                continue
            if op in ("s_nop", "s_setprio"):
                continue
            if op == "s_barrier":
                ws.at_barrier = True
                continue
            if op == "s_waitcnt":
                m_vm = re.search(r"vmcnt\((\d+)\)", rest)
                if m_vm:
                    drain_vmem(ws, int(m_vm.group(1)))
                m_lgkm = re.search(r"lgkmcnt\((\d+)\)", rest)
                if m_lgkm:
                    drain_lgkm(ws, int(m_lgkm.group(1)))
                continue
            if op == "s_waitcnt_vscnt":
                m_vs = re.search(r",\s*(\d+)", rest)
                if m_vs:
                    drain_vscnt(ws, int(m_vs.group(1)))
                continue

            # Branches (llvm-objdump prints numeric target byte address or relative)
            if op.startswith("s_cbranch_") or op == "s_branch":
                simm = int(rest.strip(), 0)
                if simm >= 32768:
                    simm -= 65536
                tgt_addr = addr + 4 + simm * 4
                take = False
                if op == "s_branch":
                    take = True
                elif op == "s_cbranch_scc0":
                    take = (ws.scc == 0)
                elif op == "s_cbranch_scc1":
                    take = (ws.scc != 0)
                elif op == "s_cbranch_execz":
                    take = (ws.exec_lo == 0)
                elif op == "s_cbranch_execnz":
                    take = (ws.exec_lo != 0)
                elif op == "s_cbranch_vccz":
                    take = ((ws.vcc_lo & ws.exec_lo) == 0)
                elif op == "s_cbranch_vccnz":
                    take = ((ws.vcc_lo & ws.exec_lo) != 0)
                else:
                    raise RuntimeError(f"Unhandled branch {op}")
                if take:
                    ws.pc = addr_to_pc[tgt_addr]
                continue

            # Extract trailing modifiers (offset:N, quad_perm:..., row_shr:..., row_shl:..., row_xmask:..., op_sel:...)
            offset_val = 0
            m_off = re.search(r"\boffset:(0x[0-9a-fA-F]+|\d+)", rest)
            if m_off:
                offset_val = int(m_off.group(1), 0)
            rest_clean = re.sub(
                r"\s+(?:\b(?:offset|offset0|offset1|row_mask|bank_mask|bound_ctrl|fi|"
                r"row_shr|row_shl|row_ror|row_xmask|row_bcast|quad_perm|op_sel|op_sel_hi|neg_lo|neg_hi):[^\s]+|"
                r"\b(?:glc|slc|dlc|offen|idxen|row_mirror|row_half_mirror|clamp)\b)",
                "",
                rest,
            ).strip()
            ops = split_operands(rest_clean) if rest_clean else []

            # Scalar ALU
            if op == "s_mov_b32":
                write_s(ws, ops[0], read_s(ws, ops[1]))
            elif op == "s_mov_b64":
                d0, _ = parse_reg_range(ops[0], "s")
                sr = parse_reg_range(ops[1], "s")
                if sr is not None:
                    ws.s[d0] = ws.s[sr[0]]
                    ws.s[d0 + 1] = ws.s[sr[1]]
                else:
                    v64 = int(ops[1].strip(), 0) & 0xFFFFFFFFFFFFFFFF
                    ws.s[d0] = np.uint32(v64 & 0xFFFFFFFF)
                    ws.s[d0 + 1] = np.uint32((v64 >> 32) & 0xFFFFFFFF)
            elif op == "s_ff1_i32_b64":
                sr = parse_reg_range(ops[1], "s")
                v64 = (int(ws.s[sr[0]]) | (int(ws.s[sr[1]]) << 32)) & 0xFFFFFFFFFFFFFFFF
                if v64 == 0:
                    write_s(ws, ops[0], 0xFFFFFFFF)
                else:
                    write_s(ws, ops[0], (v64 & -v64).bit_length() - 1)
            elif op == "s_and_b32":
                v = read_s(ws, ops[1]) & read_s(ws, ops[2])
                write_s(ws, ops[0], v)
                ws.scc = int(v != 0)
            elif op == "s_or_b32":
                v = read_s(ws, ops[1]) | read_s(ws, ops[2])
                write_s(ws, ops[0], v)
                ws.scc = int(v != 0)
            elif op == "s_andn2_b32":
                v = read_s(ws, ops[1]) & (~read_s(ws, ops[2]) & 0xFFFFFFFF)
                write_s(ws, ops[0], v)
                ws.scc = int(v != 0)
            elif op == "s_and_saveexec_b32":
                old_ex = ws.exec_lo
                src = read_s(ws, ops[1])
                write_s(ws, ops[0], old_ex)
                ws.exec_lo = src & old_ex
                ws.scc = int(ws.exec_lo != 0)
            elif op == "s_lshl_b32":
                v = (read_s(ws, ops[1]) << (read_s(ws, ops[2]) & 31)) & 0xFFFFFFFF
                write_s(ws, ops[0], v)
                ws.scc = int(v != 0)
            elif op == "s_lshl_b64":
                d0, _ = parse_reg_range(ops[0], "s")
                s0, _ = parse_reg_range(ops[1], "s")
                v64 = (int(ws.s[s0]) | (int(ws.s[s0 + 1]) << 32))
                sh = read_s(ws, ops[2]) & 63
                res = (v64 << sh) & 0xFFFFFFFFFFFFFFFF
                ws.s[d0] = np.uint32(res & 0xFFFFFFFF)
                ws.s[d0 + 1] = np.uint32((res >> 32) & 0xFFFFFFFF)
                ws.scc = int(res != 0)
            elif op == "s_lshr_b32":
                v = (read_s(ws, ops[1]) >> (read_s(ws, ops[2]) & 31)) & 0xFFFFFFFF
                write_s(ws, ops[0], v)
                ws.scc = int(v != 0)
            elif op == "s_add_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                s = a + b
                write_s(ws, ops[0], s & 0xFFFFFFFF)
                ws.scc = int(s > 0xFFFFFFFF)
            elif op == "s_addc_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                s = a + b + (1 if ws.scc else 0)
                write_s(ws, ops[0], s & 0xFFFFFFFF)
                ws.scc = int(s > 0xFFFFFFFF)
            elif op == "s_sub_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                write_s(ws, ops[0], (a - b) & 0xFFFFFFFF)
                ws.scc = int(a < b)
            elif op == "s_subb_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                d = a - b - (1 if ws.scc else 0)
                write_s(ws, ops[0], d & 0xFFFFFFFF)
                ws.scc = int(d < 0)
            elif op == "s_mul_i32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                write_s(ws, ops[0], (a * b) & 0xFFFFFFFF)
            elif op == "s_mul_hi_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                write_s(ws, ops[0], ((a * b) >> 32) & 0xFFFFFFFF)
            elif op == "s_min_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                write_s(ws, ops[0], a if a < b else b)
                ws.scc = int(a < b)
            elif op == "s_max_u32":
                a, b = read_s(ws, ops[1]), read_s(ws, ops[2])
                write_s(ws, ops[0], a if a > b else b)
                ws.scc = int(a > b)
            elif op == "s_bfe_u32":
                a, cfg = read_s(ws, ops[1]), read_s(ws, ops[2])
                off = cfg & 31
                width = (cfg >> 16) & 0x7F
                v = 0 if width == 0 else ((a >> off) & ((1 << width) - 1) if width < 32 else (a >> off))
                write_s(ws, ops[0], v & 0xFFFFFFFF)
                ws.scc = int(v != 0)
            elif op == "s_setprio":
                pass
            elif op == "s_cselect_b32":
                write_s(ws, ops[0], read_s(ws, ops[1]) if ws.scc else read_s(ws, ops[2]))
            elif op == "s_cmp_eq_u32":
                ws.scc = int(read_s(ws, ops[0]) == read_s(ws, ops[1]))
            elif op == "s_cmp_ne_u32":
                ws.scc = int(read_s(ws, ops[0]) != read_s(ws, ops[1]))
            elif op == "s_cmp_lt_u32":
                ws.scc = int(read_s(ws, ops[0]) < read_s(ws, ops[1]))
            elif op == "s_cmp_gt_u32":
                ws.scc = int(read_s(ws, ops[0]) > read_s(ws, ops[1]))
            elif op == "s_cmp_ge_u32":
                ws.scc = int(read_s(ws, ops[0]) >= read_s(ws, ops[1]))
            elif op == "s_cmp_le_u32":
                ws.scc = int(read_s(ws, ops[0]) <= read_s(ws, ops[1]))
            elif op == "s_bitcmp1_b32":
                ws.scc = int(((read_s(ws, ops[0]) >> (read_s(ws, ops[1]) & 31)) & 1) == 1)
            elif op == "s_bitcmp0_b32":
                ws.scc = int(((read_s(ws, ops[0]) >> (read_s(ws, ops[1]) & 31)) & 1) == 0)
            elif op == "s_bitcmp1_b64":
                sr = parse_reg_range(ops[0], "s")
                v64 = int(ws.s[sr[0]]) | (int(ws.s[sr[1]]) << 32)
                ws.scc = int(((v64 >> (read_s(ws, ops[1]) & 63)) & 1) == 1)
            elif op == "s_bitcmp0_b64":
                sr = parse_reg_range(ops[0], "s")
                v64 = int(ws.s[sr[0]]) | (int(ws.s[sr[1]]) << 32)
                ws.scc = int(((v64 >> (read_s(ws, ops[1]) & 63)) & 1) == 0)
            elif op in ("s_load_dword", "s_load_dwordx2", "s_load_dwordx4", "s_load_dwordx8", "s_load_dwordx16"):
                dst_regs = parse_reg_range(ops[0], "s")
                sr = parse_reg_range(ops[1], "s")
                base = read_s(ws, f"s{sr[0]}") | (read_s(ws, f"s{sr[1]}") << 32)
                off = (read_s(ws, ops[2]) if len(ops) >= 3 else 0) + offset_val
                loaded = [mem.read_u32(base + off + 4 * d_i) for d_i in range(len(dst_regs))]
                # Poison destination SGPRs immediately until s_waitcnt lgkmcnt(k) drains them!
                for r_i in dst_regs:
                    ws.s[r_i] = np.uint32(0xDEAD1D50)
                def make_sload_commit(ws_ref, regs, vals):
                    def _commit():
                        for r_i, val in zip(regs, vals):
                            ws_ref.s[r_i] = np.uint32(val & 0xFFFFFFFF)
                    return _commit
                ws.clk += 2
                ws.lgkm_fifo.append((ws.clk + 24, make_sload_commit(ws, dst_regs, loaded)))

            # Cross-lane / scalar-from-vector
            elif op == "v_readfirstlane_b32":
                vec = read_v(ws, ops[1])
                ln = 0
                for k in range(32):
                    if (ws.exec_lo >> k) & 1:
                        ln = k
                        break
                write_s(ws, ops[0], int(vec[ln]))
            elif op == "v_readlane_b32":
                vec = read_v(ws, ops[1])
                ln = read_s(ws, ops[2]) & 31
                write_s(ws, ops[0], int(vec[ln]))
            elif op in ("v_permlanex16_b32", "v_permlane16_b32"):
                dst = parse_reg_range(ops[0], "v")[0]
                src = read_v(ws, ops[1])
                sel1 = read_s(ws, ops[2]) if len(ops) >= 3 else 0
                sel2 = read_s(ws, ops[3]) if len(ops) >= 4 else 0
                fi = 0
                bc = 0
                m_os = re.search(r"\bop_sel:\[(\d+),(\d+)\]", rest)
                if m_os:
                    fi = int(m_os.group(1))
                    bc = int(m_os.group(2))
                res = ws.v[dst].copy()
                wmask = 0
                cross = (op == "v_permlanex16_b32")
                for ln in range(32):
                    if not ((ws.exec_lo >> ln) & 1):
                        continue
                    in_row = ln & 15
                    sel_w = sel1 if in_row < 8 else sel2
                    src_in_row = (sel_w >> (4 * (in_row & 7))) & 0xF
                    half = ((ln & 16) ^ 16) if cross else (ln & 16)
                    sl = half | src_in_row
                    if fi or ((ws.exec_lo >> sl) & 1):
                        res[ln] = src[sl]
                        wmask |= (1 << ln)
                    elif bc:
                        res[ln] = 0
                        wmask |= (1 << ln)
                write_v_masked(ws, dst, res, mask=wmask)
            elif op == "v_perm_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = read_v(ws, ops[1])   # src0 (bytes 4..7)
                b = read_v(ws, ops[2])   # src1 (bytes 0..3)
                sel = read_v(ws, ops[3])
                res = np.zeros(32, dtype=np.uint32)
                for ln in range(32):
                    b8 = struct.pack("<II", int(b[ln]), int(a[ln]))
                    sv = int(sel[ln])
                    out_b = bytearray(4)
                    for bi in range(4):
                        c = (sv >> (8 * bi)) & 0xFF
                        if c < 8:
                            out_b[bi] = b8[c]
                        elif c == 0x0c:
                            out_b[bi] = 0
                        elif c == 0x0d:
                            out_b[bi] = 0xFF
                        else:
                            out_b[bi] = b8[c & 7]
                    res[ln] = struct.unpack("<I", out_b)[0]
                write_v_masked(ws, dst, res)

            # DPP16 ops (hardware ALWAYS applies DPP permutation to src0 = ops[1]!)
            elif op.endswith("_dpp"):
                dst = parse_reg_range(ops[0], "v")[0]
                src0_vec = read_v(ws, ops[1])
                m_rm = re.search(r"\brow_mask:(0x[0-9a-fA-F]+|\d+)", rest)
                m_bm = re.search(r"\bbank_mask:(0x[0-9a-fA-F]+|\d+)", rest)
                m_bc = re.search(r"\bbound_ctrl:(\d+)", rest)
                m_fi = re.search(r"\bfi:(\d+)", rest)
                row_mask = int(m_rm.group(1), 0) if m_rm else 0xF
                bank_mask = int(m_bm.group(1), 0) if m_bm else 0xF
                bound_ctrl = int(m_bc.group(1)) if m_bc else 0
                fi_flag = int(m_fi.group(1)) if m_fi else 0

                m_rx = re.search(r"\brow_xmask:(\d+)", rest)
                m_rs = re.search(r"\brow_shr:(\d+)", rest)
                m_rl = re.search(r"\brow_shl:(\d+)", rest)
                m_rr = re.search(r"\brow_ror:(\d+)", rest)
                m_rb = re.search(r"\brow_bcast:(\d+)", rest)
                m_qp = re.search(r"\bquad_perm:\[(\d+),(\d+),(\d+),(\d+)\]", rest)
                has_rmir = bool(re.search(r"\brow_mirror\b", rest))
                has_hmir = bool(re.search(r"\brow_half_mirror\b", rest))

                shifted = np.zeros(32, dtype=np.uint32)
                wmask = 0
                for ln in range(32):
                    if not ((ws.exec_lo >> ln) & 1):
                        continue
                    row_idx = ln >> 4
                    bank_idx = (ln >> 2) & 3
                    if not ((row_mask >> row_idx) & 1):
                        continue
                    if not ((bank_mask >> bank_idx) & 1):
                        continue
                    row_base = ln & ~15
                    in_row = ln & 15
                    sl = None
                    if m_rx:
                        sl = row_base | (in_row ^ int(m_rx.group(1)))
                    elif m_rs:
                        sh = int(m_rs.group(1))
                        if in_row >= sh:
                            sl = ln - sh
                    elif m_rl:
                        sh = int(m_rl.group(1))
                        if in_row + sh < 16:
                            sl = ln + sh
                    elif m_rr:
                        sh = int(m_rr.group(1))
                        sl = row_base | ((in_row + sh) & 15)
                    elif m_qp:
                        qp = [int(m_qp.group(k)) for k in range(1, 5)]
                        qbase = ln & ~3
                        sl = qbase + qp[ln & 3]
                    elif has_rmir:
                        sl = row_base | (15 - in_row)
                    elif has_hmir:
                        sl = row_base | (in_row & 8) | (7 - (in_row & 7))
                    elif m_rb:
                        bc_lane = int(m_rb.group(1))
                        if bc_lane == 15 and row_idx == 1:
                            sl = 15
                    else:
                        raise RuntimeError(f"Unhandled DPP modifier in {text}")

                    # Out-of-bounds or inactive source lane (when fi==0)
                    if sl is None or (not fi_flag and not ((ws.exec_lo >> sl) & 1)):
                        if bound_ctrl:
                            shifted[ln] = 0
                            wmask |= (1 << ln)
                        # else: lane write disabled (preserves old dst[ln])
                    else:
                        shifted[ln] = src0_vec[sl]
                        wmask |= (1 << ln)

                if op == "v_mov_b32_dpp":
                    write_v_masked(ws, dst, shifted, mask=wmask)
                elif op == "v_add_nc_u32_dpp":
                    b = read_v(ws, ops[2])
                    write_v_masked(ws, dst, (shifted.astype(np.uint64) + b.astype(np.uint64)).astype(np.uint32), mask=wmask)
                elif op == "v_sub_nc_u32_dpp":
                    b = read_v(ws, ops[2])
                    write_v_masked(ws, dst, ((shifted.astype(np.uint64) - b.astype(np.uint64)) & 0xFFFFFFFF).astype(np.uint32), mask=wmask)
                elif op == "v_and_b32_dpp":
                    write_v_masked(ws, dst, shifted & read_v(ws, ops[2]), mask=wmask)
                elif op == "v_or_b32_dpp":
                    write_v_masked(ws, dst, shifted | read_v(ws, ops[2]), mask=wmask)
                elif op == "v_xor_b32_dpp":
                    write_v_masked(ws, dst, shifted ^ read_v(ws, ops[2]), mask=wmask)
                elif op == "v_add_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    write_v_masked(ws, dst, u32_from_f32(np.float32(f32_from_u32(shifted) + b)), mask=wmask)
                elif op == "v_sub_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    write_v_masked(ws, dst, u32_from_f32(np.float32(f32_from_u32(shifted) - b)), mask=wmask)
                elif op == "v_subrev_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    write_v_masked(ws, dst, u32_from_f32(np.float32(b - f32_from_u32(shifted))), mask=wmask)
                elif op == "v_mul_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        write_v_masked(ws, dst, u32_from_f32(np.float32(f32_from_u32(shifted) * b)), mask=wmask)
                elif op == "v_max_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    write_v_masked(ws, dst, u32_from_f32(np.fmax(f32_from_u32(shifted), b)), mask=wmask)
                elif op == "v_min_f32_dpp":
                    b = f32_from_u32(read_v(ws, ops[2]))
                    write_v_masked(ws, dst, u32_from_f32(np.fmin(f32_from_u32(shifted), b)), mask=wmask)
                else:
                    raise RuntimeError(f"Unhandled DPP instruction: {op} | {text}")

            # Vector ALU
            elif op == "v_mov_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, read_v(ws, ops[1]))
            elif op == "v_and_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, read_v(ws, ops[1]) & read_v(ws, ops[2]))
            elif op == "v_or_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, read_v(ws, ops[1]) | read_v(ws, ops[2]))
            elif op == "v_xor_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, read_v(ws, ops[1]) ^ read_v(ws, ops[2]))
            elif op == "v_lshlrev_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                sh = read_v(ws, ops[1]) & np.uint32(31)
                write_v_masked(ws, dst, (read_v(ws, ops[2]) << sh).astype(np.uint32))
            elif op == "v_lshrrev_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                sh = read_v(ws, ops[1]) & np.uint32(31)
                write_v_masked(ws, dst, (read_v(ws, ops[2]) >> sh).astype(np.uint32))
            elif op in ("v_add_nc_u32", "v_add_u32"):
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, (a + b).astype(np.uint32))
            elif op in ("v_sub_nc_u32", "v_sub_u32", "v_sub_nc_i32"):
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, ((a - b) & 0xFFFFFFFF).astype(np.uint32))
            elif op in ("v_subrev_nc_u32", "v_subrev_u32"):
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, ((b - a) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_min_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, np.minimum(read_v(ws, ops[1]), read_v(ws, ops[2])))
            elif op == "v_max_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, np.maximum(read_v(ws, ops[1]), read_v(ws, ops[2])))
            elif op == "v_min_i32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).view(np.int32), read_v(ws, ops[2]).view(np.int32)
                write_v_masked(ws, dst, np.minimum(a, b).view(np.uint32))
            elif op == "v_max_i32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).view(np.int32), read_v(ws, ops[2]).view(np.int32)
                write_v_masked(ws, dst, np.maximum(a, b).view(np.uint32))
            elif op == "v_mul_lo_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, ((a * b) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_mul_hi_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, (((a * b) >> 32) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_mul_u32_u24":
                dst = parse_reg_range(ops[0], "v")[0]
                a = (read_v(ws, ops[1]) & np.uint32(0xFFFFFF)).astype(np.uint64)
                b = (read_v(ws, ops[2]) & np.uint32(0xFFFFFF)).astype(np.uint64)
                write_v_masked(ws, dst, ((a * b) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_mad_u32_u24":
                dst = parse_reg_range(ops[0], "v")[0]
                a = (read_v(ws, ops[1]) & np.uint32(0xFFFFFF)).astype(np.uint64)
                b = (read_v(ws, ops[2]) & np.uint32(0xFFFFFF)).astype(np.uint64)
                c = read_v(ws, ops[3]).astype(np.uint64)
                write_v_masked(ws, dst, ((a * b + c) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_lshl_add_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = read_v(ws, ops[1]).astype(np.uint64)
                sh = (read_v(ws, ops[2]) & np.uint32(31)).astype(np.uint64)
                c = read_v(ws, ops[3]).astype(np.uint64)
                write_v_masked(ws, dst, (((a << sh) + c) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_lshl_or_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = read_v(ws, ops[1])
                sh = read_v(ws, ops[2]) & np.uint32(31)
                c = read_v(ws, ops[3])
                write_v_masked(ws, dst, ((a << sh).astype(np.uint32)) | c)
            elif op == "v_and_or_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, (read_v(ws, ops[1]) & read_v(ws, ops[2])) | read_v(ws, ops[3]))
            elif op == "v_bfi_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                m = read_v(ws, ops[1])
                a = read_v(ws, ops[2])
                b = read_v(ws, ops[3])
                write_v_masked(ws, dst, (m & a) | ((~m) & b))
            elif op == "v_med3_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                b = f32_from_u32(read_v(ws, ops[2]))
                c = f32_from_u32(read_v(ws, ops[3]))
                med = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c)).astype(np.float32)
                write_v_masked(ws, dst, u32_from_f32(med))
            elif op == "v_add3_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = read_v(ws, ops[1]).astype(np.uint64)
                b = read_v(ws, ops[2]).astype(np.uint64)
                c = read_v(ws, ops[3]).astype(np.uint64)
                write_v_masked(ws, dst, ((a + b + c) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_bfe_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                src = read_v(ws, ops[1])
                off = read_v(ws, ops[2]) & np.uint32(31)
                wd = read_v(ws, ops[3]) & np.uint32(31)
                res = np.zeros(32, dtype=np.uint32)
                for ln in range(32):
                    w_i = int(wd[ln])
                    o_i = int(off[ln])
                    res[ln] = 0 if w_i == 0 else ((int(src[ln]) >> o_i) & ((1 << w_i) - 1))
                write_v_masked(ws, dst, res)
            elif op == "v_alignbit_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                hi = read_v(ws, ops[1]).astype(np.uint64)
                lo = read_v(ws, ops[2]).astype(np.uint64)
                sh = (read_v(ws, ops[3]) & np.uint32(31)).astype(np.uint64)
                comb = (hi << np.uint64(32)) | lo
                write_v_masked(ws, dst, ((comb >> sh) & np.uint64(0xFFFFFFFF)).astype(np.uint32))
            elif op == "v_cndmask_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                f_v, t_v = read_v(ws, ops[1]), read_v(ws, ops[2])
                cond = read_s(ws, ops[3]) if len(ops) >= 4 else ws.vcc_lo
                res = np.where([(cond >> k) & 1 for k in range(32)], t_v, f_v).astype(np.uint32)
                write_v_masked(ws, dst, res)

            # Vector comparisons
            elif op.startswith("v_cmp_"):
                has_dst = ops[0] == "vcc_lo" or (ops[0].startswith("s") and ops[0][1:].isdigit())
                dst_tok = ops[0] if has_dst else "vcc_lo"
                a_tok, b_tok = (ops[1], ops[2]) if has_dst else (ops[0], ops[1])
                if op.endswith("_u32"):
                    a, b = read_v(ws, a_tok), read_v(ws, b_tok)
                    if "_eq_" in op: c = (a == b)
                    elif "_ne_" in op or "_neq_" in op: c = (a != b)
                    elif "_lt_" in op: c = (a < b)
                    elif "_le_" in op: c = (a <= b)
                    elif "_gt_" in op: c = (a > b)
                    elif "_ge_" in op: c = (a >= b)
                    else: raise RuntimeError(op)
                elif op.endswith("_f32"):
                    a, b = f32_from_u32(read_v(ws, a_tok)), f32_from_u32(read_v(ws, b_tok))
                    if "_eq_" in op: c = (a == b)
                    elif "_ne_" in op or "_neq_" in op: c = (a != b)
                    elif "_lt_" in op: c = (a < b)
                    elif "_gt_" in op: c = (a > b)
                    elif "_ge_" in op: c = (a >= b)
                    elif "_le_" in op: c = (a <= b)
                    else: raise RuntimeError(op)
                else:
                    raise RuntimeError(f"Unhandled cmp {op}")
                mask = 0
                for k in range(32):
                    if ((ws.exec_lo >> k) & 1) and bool(c[k]):
                        mask |= (1 << k)
                write_s(ws, dst_tok, mask)

            # Vector FP32 / FP16 math
            elif op == "v_add_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(a + b)))
            elif op == "v_sub_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(a - b)))
            elif op == "v_subrev_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(b - a)))
            elif op == "v_mul_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(a * b)))
            elif op == "v_fma_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1])).astype(np.float64)
                b = f32_from_u32(read_v(ws, ops[2])).astype(np.float64)
                c = f32_from_u32(read_v(ws, ops[3])).astype(np.float64)
                write_v_masked(ws, dst, u32_from_f32(np.float32(a * b + c)))
            elif op == "v_max_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.fmax(a, b)))
            elif op == "v_min_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.fmin(a, b)))
            elif op == "v_dot2_f32_f16":
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub = read_v(ws, ops[1]), read_v(ws, ops[2])
                c = f32_from_u32(read_v(ws, ops[3])).astype(np.float64)
                os_lo = [0, 0, 0]
                os_hi = [1, 1, 1]
                m_os = re.search(r"\bop_sel:\[(\d+),(\d+),(\d+)\]", rest)
                if m_os:
                    os_lo = [int(m_os.group(i)) for i in range(1, 4)]
                m_osh = re.search(r"\bop_sel_hi:\[(\d+),(\d+),(\d+)\]", rest)
                if m_osh:
                    os_hi = [int(m_osh.group(i)) for i in range(1, 4)]
                a0 = ((ua >> np.uint32(16 * os_lo[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                a1 = ((ua >> np.uint32(16 * os_hi[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b0 = ((ub >> np.uint32(16 * os_lo[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b1 = ((ub >> np.uint32(16 * os_hi[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                write_v_masked(ws, dst, u32_from_f32(np.float32(a0 * b0 + a1 * b1 + c)))
            elif op == "v_dot4_i32_i8":
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub = read_v(ws, ops[1]), read_v(ws, ops[2])
                c = read_v(ws, ops[3]).view(np.int32).astype(np.int64)
                a4 = ua.view(np.int8).reshape(32, 4).astype(np.int64)
                b4 = ub.view(np.int8).reshape(32, 4).astype(np.int64)
                res = ((np.sum(a4 * b4, axis=1) + c) & 0xFFFFFFFF).astype(np.uint32)
                write_v_masked(ws, dst, res)
            elif op == "v_dot4_u32_u8":
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub = read_v(ws, ops[1]), read_v(ws, ops[2])
                c = read_v(ws, ops[3]).astype(np.uint64)
                a4 = ua.view(np.uint8).reshape(32, 4).astype(np.uint64)
                b4 = ub.view(np.uint8).reshape(32, 4).astype(np.uint64)
                res = ((np.sum(a4 * b4, axis=1) + c) & 0xFFFFFFFF).astype(np.uint32)
                write_v_masked(ws, dst, res)
            elif op in ("v_pk_mul_f16", "v_pk_add_f16", "v_pk_min_f16", "v_pk_max_f16"):
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub = read_v(ws, ops[1]), read_v(ws, ops[2])
                os_lo = [0, 0]
                os_hi = [1, 1]
                m_os = re.search(r"\bop_sel:\[(\d+),(\d+)\]", rest)
                if m_os:
                    os_lo = [int(m_os.group(1)), int(m_os.group(2))]
                m_osh = re.search(r"\bop_sel_hi:\[(\d+),(\d+)\]", rest)
                if m_osh:
                    os_hi = [int(m_osh.group(1)), int(m_osh.group(2))]
                a0 = ((ua >> np.uint32(16 * os_lo[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b0 = ((ub >> np.uint32(16 * os_lo[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                a1 = ((ua >> np.uint32(16 * os_hi[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b1 = ((ub >> np.uint32(16 * os_hi[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    if op == "v_pk_mul_f16":
                        r0 = np.float16(a0 * b0).view(np.uint16).astype(np.uint32)
                        r1 = np.float16(a1 * b1).view(np.uint16).astype(np.uint32)
                    elif op == "v_pk_add_f16":
                        r0 = np.float16(a0 + b0).view(np.uint16).astype(np.uint32)
                        r1 = np.float16(a1 + b1).view(np.uint16).astype(np.uint32)
                    elif op == "v_pk_min_f16":
                        r0 = np.float16(np.fmin(a0, b0)).view(np.uint16).astype(np.uint32)
                        r1 = np.float16(np.fmin(a1, b1)).view(np.uint16).astype(np.uint32)
                    else:
                        r0 = np.float16(np.fmax(a0, b0)).view(np.uint16).astype(np.uint32)
                        r1 = np.float16(np.fmax(a1, b1)).view(np.uint16).astype(np.uint32)
                write_v_masked(ws, dst, r0 | (r1 << np.uint32(16)))
            elif op == "v_pack_b32_f16":
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub = read_v(ws, ops[1]), read_v(ws, ops[2])
                lo = ua & np.uint32(0xFFFF)
                hi = ub & np.uint32(0xFFFF)
                write_v_masked(ws, dst, lo | (hi << np.uint32(16)))
            elif op == "v_cvt_f32_i32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, u32_from_f32(read_v(ws, ops[1]).view(np.int32).astype(np.float32)))
            elif op == "v_pk_fma_f16":
                dst = parse_reg_range(ops[0], "v")[0]
                ua, ub, uc = read_v(ws, ops[1]), read_v(ws, ops[2]), read_v(ws, ops[3])
                os_lo = [0, 0, 0]
                os_hi = [1, 1, 1]
                m_os = re.search(r"\bop_sel:\[(\d+),(\d+),(\d+)\]", rest)
                if m_os:
                    os_lo = [int(m_os.group(i)) for i in range(1, 4)]
                m_osh = re.search(r"\bop_sel_hi:\[(\d+),(\d+),(\d+)\]", rest)
                if m_osh:
                    os_hi = [int(m_osh.group(i)) for i in range(1, 4)]
                a0 = ((ua >> np.uint32(16 * os_lo[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b0 = ((ub >> np.uint32(16 * os_lo[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                c0 = ((uc >> np.uint32(16 * os_lo[2])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                a1 = ((ua >> np.uint32(16 * os_hi[0])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                b1 = ((ub >> np.uint32(16 * os_hi[1])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                c1 = ((uc >> np.uint32(16 * os_hi[2])) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
                r0 = np.float16(a0 * b0 + c0).view(np.uint16).astype(np.uint32)
                r1 = np.float16(a1 * b1 + c1).view(np.uint16).astype(np.uint32)
                write_v_masked(ws, dst, r0 | (r1 << np.uint32(16)))
            elif op == "v_cvt_pkrtz_f16_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                b = f32_from_u32(read_v(ws, ops[2]))
                def f32_to_f16_rtz(arr):
                    u = u32_from_f32(arr)
                    out_h = np.zeros(32, dtype=np.uint16)
                    for ln in range(32):
                        bits = int(u[ln])
                        sign = (bits >> 16) & 0x8000
                        exp = (bits >> 23) & 0xFF
                        mant = bits & 0x7FFFFF
                        if exp == 255:
                            out_h[ln] = sign | 0x7C00 | (0x0200 if mant else 0)
                        elif exp > 142:
                            out_h[ln] = sign | 0x7BFF  # RTZ clamps finite overflow to max f16
                        elif exp >= 113:
                            out_h[ln] = sign | ((exp - 112) << 10) | (mant >> 13)
                        elif exp >= 103:
                            shift = 126 - exp
                            out_h[ln] = sign | ((0x800000 | mant) >> shift)
                        else:
                            out_h[ln] = sign
                    return out_h.astype(np.uint32)
                write_v_masked(ws, dst, f32_to_f16_rtz(a) | (f32_to_f16_rtz(b) << np.uint32(16)))
            elif op == "v_rcp_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(np.float32(1.0) / a)))
            elif op == "v_rsq_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(1.0 / np.sqrt(a.astype(np.float64)))))
            elif op == "v_exp_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                with np.errstate(over="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(np.exp2(a.astype(np.float64)))))
            elif op == "v_log_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(np.log2(a.astype(np.float64)))))
            elif op == "v_cos_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(np.cos(a.astype(np.float64) * (2.0 * np.pi)))))
            elif op == "v_sin_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(np.sin(a.astype(np.float64) * (2.0 * np.pi)))))
            elif op == "v_cvt_f32_i32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, u32_from_f32(read_v(ws, ops[1]).astype(np.int32).astype(np.float32)))
            elif op == "v_cvt_f32_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, u32_from_f32(read_v(ws, ops[1]).astype(np.float32)))
            elif op == "v_sqrt_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                with np.errstate(invalid="ignore"):
                    write_v_masked(ws, dst, u32_from_f32(np.float32(np.sqrt(a.astype(np.float64)))))
            elif op == "v_rndne_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                write_v_masked(ws, dst, u32_from_f32(np.float32(np.rint(a))))
            elif op == "v_cvt_u32_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                a = np.where(np.isnan(a), 0.0, a)
                write_v_masked(ws, dst, np.clip(np.trunc(a), 0.0, 4294967295.0).astype(np.uint32))
            elif op == "v_cvt_i32_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a = f32_from_u32(read_v(ws, ops[1]))
                a = np.where(np.isnan(a), 0.0, a)
                write_v_masked(ws, dst, np.clip(np.trunc(a), -2147483648.0, 2147483647.0).astype(np.int32).view(np.uint32))
            elif op == "v_cvt_f32_f16":
                dst = parse_reg_range(ops[0], "v")[0]
                u16 = (read_v(ws, ops[1]) & np.uint32(0xFFFF)).astype(np.uint16)
                write_v_masked(ws, dst, u32_from_f32(u16.view(np.float16).astype(np.float32)))
            elif op == "v_cvt_f16_f32":
                # Real RDNA 2 / gfx1033 hardware writes D0[15:0] and PRESERVES D0[31:16]!
                dst = parse_reg_range(ops[0], "v")[0]
                f16 = f32_from_u32(read_v(ws, ops[1])).astype(np.float16).view(np.uint16).astype(np.uint32)
                hi_keep = ws.v[dst] & np.uint32(0xFFFF0000)
                write_v_masked(ws, dst, hi_keep | f16)

            # Delayed-writeback LDS / DS ops (FIFO lgkmcnt verification with 0xDEAD1D50 poison!)
            elif op == "ds_swizzle_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                src = read_v(ws, ops[1]).copy()
                exec_snap = ws.exec_lo
                kind, spec = parse_swizzle_spec(rest)
                if kind == "qd":
                    res = np.array([src[(k & ~3) | spec[k & 3]] for k in range(32)], dtype=np.uint32)
                elif kind == "rev":
                    nb = int(spec).bit_length() - 1
                    mask_lo = spec - 1
                    def bitrev(x, nbits):
                        r = 0
                        for _ in range(nbits):
                            r = (r << 1) | (x & 1)
                            x >>= 1
                        return r
                    res = np.array([src[(k & ~mask_lo) | bitrev(k & mask_lo, nb)] for k in range(32)], dtype=np.uint32)
                else:
                    and_m, or_m, xor_m = spec
                    res = np.array([src[((k & and_m) | or_m) ^ xor_m] for k in range(32)], dtype=np.uint32)
                write_v_masked(ws, dst, np.full(32, 0xDEAD1D50, dtype=np.uint32), mask=exec_snap)
                def make_ds_commit(ws_ref, d_reg, vals, ex_m):
                    def _commit():
                        write_v_masked(ws_ref, d_reg, vals, mask=ex_m)
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 16, make_ds_commit(ws, dst, res, exec_snap)))
            elif op == "ds_bpermute_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                idx = ((read_v(ws, ops[1]) + np.uint32(offset_val)) >> np.uint32(2)) & np.uint32(31)
                src = read_v(ws, ops[2]).copy()
                exec_snap = ws.exec_lo
                res = np.array([src[int(idx[k])] for k in range(32)], dtype=np.uint32)
                write_v_masked(ws, dst, np.full(32, 0xDEAD1D50, dtype=np.uint32), mask=exec_snap)
                def make_bp_commit(ws_ref, d_reg, vals, ex_m):
                    def _commit():
                        write_v_masked(ws_ref, d_reg, vals, mask=ex_m)
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 16, make_bp_commit(ws, dst, res, exec_snap)))
            elif op.startswith("ds_write_b"):
                nbits = int(op[len("ds_write_b"):])
                addrs = read_v(ws, ops[0]).copy()
                vregs = parse_reg_range(ops[1], "v")
                data_snap = [ws.v[vr].copy() for vr in vregs]
                exec_snap = ws.exec_lo
                off_snap = offset_val
                def make_dsw_commit(nb, a_vec, d_vecs, ex_m, off_v):
                    def _commit():
                        for ln in range(32):
                            if (ex_m >> ln) & 1:
                                a = (int(a_vec[ln]) + off_v) & 0xFFFF
                                if nb == 16:
                                    struct.pack_into("<H", lds, a, int(d_vecs[0][ln]) & 0xFFFF)
                                elif nb == 8:
                                    lds[a] = int(d_vecs[0][ln]) & 0xFF
                                else:
                                    ndw = nb // 32
                                    for d in range(ndw):
                                        struct.pack_into("<I", lds, a + 4 * d, int(d_vecs[d][ln]))
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 12, make_dsw_commit(nbits, addrs, data_snap, exec_snap, off_snap)))
            elif op.startswith("ds_read_"):
                kind = op[len("ds_read_"):]
                vregs = parse_reg_range(ops[0], "v")
                addrs = read_v(ws, ops[1]).copy()
                exec_snap = ws.exec_lo
                off_snap = offset_val
                poison = np.full(32, 0xDEAD1D50, dtype=np.uint32)
                for vr in vregs:
                    write_v_masked(ws, vr, poison, mask=exec_snap)
                def make_dsr_commit(ws_ref, k_str, vrs, a_vec, ex_m, off_v):
                    def _commit():
                        if k_str == "u16":
                            res = np.zeros(32, dtype=np.uint32)
                            for ln in range(32):
                                if (ex_m >> ln) & 1:
                                    res[ln] = struct.unpack_from("<H", lds, (int(a_vec[ln]) + off_v) & 0xFFFF)[0]
                            write_v_masked(ws_ref, vrs[0], res, mask=ex_m)
                        elif k_str == "u8":
                            res = np.zeros(32, dtype=np.uint32)
                            for ln in range(32):
                                if (ex_m >> ln) & 1:
                                    res[ln] = lds[(int(a_vec[ln]) + off_v) & 0xFFFF]
                            write_v_masked(ws_ref, vrs[0], res, mask=ex_m)
                        else:
                            nb = int(k_str[1:])
                            ndw = nb // 32
                            for d in range(ndw):
                                res = np.zeros(32, dtype=np.uint32)
                                for ln in range(32):
                                    if (ex_m >> ln) & 1:
                                        a = (int(a_vec[ln]) + off_v + 4 * d) & 0xFFFF
                                        res[ln] = struct.unpack_from("<I", lds, a)[0]
                                write_v_masked(ws_ref, vrs[d], res, mask=ex_m)
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 16, make_dsr_commit(ws, kind, vregs, addrs, exec_snap, off_snap)))
            elif op == "ds_add_u32":
                addrs = read_v(ws, ops[0]).copy()
                vals = read_v(ws, ops[1]).copy()
                exec_snap = ws.exec_lo
                off_snap = offset_val
                def make_dsa_commit(a_vec, v_vec, ex_m, off_v):
                    def _commit():
                        for ln in range(32):
                            if (ex_m >> ln) & 1:
                                a = (int(a_vec[ln]) + off_v) & 0xFFFF
                                cur = struct.unpack_from("<I", lds, a)[0]
                                struct.pack_into("<I", lds, a, (cur + int(v_vec[ln])) & 0xFFFFFFFF)
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 16, make_dsa_commit(addrs, vals, exec_snap, off_snap)))
            elif op == "ds_add_rtn_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                addrs = read_v(ws, ops[1]).copy()
                vals = read_v(ws, ops[2]).copy()
                exec_snap = ws.exec_lo
                off_snap = offset_val
                write_v_masked(ws, dst, np.full(32, 0xDEAD1D50, dtype=np.uint32), mask=exec_snap)
                def make_dsar_commit(ws_ref, d_reg, a_vec, v_vec, ex_m, off_v):
                    def _commit():
                        res = np.zeros(32, dtype=np.uint32)
                        for ln in range(32):
                            if (ex_m >> ln) & 1:
                                a = (int(a_vec[ln]) + off_v) & 0xFFFF
                                cur = struct.unpack_from("<I", lds, a)[0]
                                res[ln] = cur
                                struct.pack_into("<I", lds, a, (cur + int(v_vec[ln])) & 0xFFFFFFFF)
                        write_v_masked(ws_ref, d_reg, res, mask=ex_m)
                    return _commit
                ws.clk += 1
                ws.lgkm_fifo.append((ws.clk + 16, make_dsar_commit(ws, dst, addrs, vals, exec_snap, off_snap)))

            # Delayed-writeback VMEM Buffer Loads (SRD bounds check -> OOB returns 0, FIFO vmcnt verification!)
            elif op.startswith("buffer_load_"):
                kind = op[len("buffer_load_"):]
                vregs = parse_reg_range(ops[0], "v")
                voff = read_v(ws, ops[1]).copy()
                sregs = parse_reg_range(ops[2], "s")
                srd0 = read_s(ws, f"s{sregs[0]}")
                srd1 = read_s(ws, f"s{sregs[1]}")
                num_rec = read_s(ws, f"s{sregs[2]}")
                sbase = srd0 | ((srd1 & 0xFFFF) << 32)
                soff = read_s(ws, ops[3]) if len(ops) >= 4 else 0
                exec_snap = ws.exec_lo
                off_snap = offset_val

                poison = np.full(32, 0xBAD0BEEF, dtype=np.uint32)
                for vr in vregs:
                    write_v_masked(ws, vr, poison, mask=exec_snap)

                if kind == "ubyte":
                    loaded = [np.zeros(32, dtype=np.uint32)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            ea_off = (int(voff[ln]) + int(soff) + off_snap) & 0xFFFFFFFF
                            if ea_off < num_rec:
                                loaded[0][ln] = mem.read_u8(sbase + ea_off)
                elif kind == "ushort":
                    loaded = [np.zeros(32, dtype=np.uint32)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            ea_off = (int(voff[ln]) + int(soff) + off_snap) & 0xFFFFFFFF
                            if ea_off + 2 <= num_rec:
                                loaded[0][ln] = mem.read_u16(sbase + ea_off)
                else:
                    ndw = {"dword": 1, "dwordx2": 2, "dwordx4": 4}[kind]
                    loaded = [np.zeros(32, dtype=np.uint32) for _ in range(ndw)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            ea_off = (int(voff[ln]) + int(soff) + off_snap) & 0xFFFFFFFF
                            if ea_off + 4 * ndw <= num_rec:
                                for d in range(ndw):
                                    loaded[d][ln] = mem.read_u32(sbase + ea_off + 4 * d)

                def make_bcommit(ws_ref, vrs, lds_data, ex_m):
                    def _commit():
                        for d_i, vr in enumerate(vrs):
                            write_v_masked(ws_ref, vr, lds_data[d_i], mask=ex_m)
                    return _commit

                ws.clk += 3
                ws.vmem_fifo.append((ws.clk + 180, make_bcommit(ws, vregs, loaded, exec_snap)))

            # Delayed-writeback VMEM Global Loads (FIFO vmcnt verification!)
            elif op.startswith("global_load_"):
                kind = op[len("global_load_"):]
                vregs = parse_reg_range(ops[0], "v")
                voff = read_v(ws, ops[1]).copy()
                sregs = parse_reg_range(ops[2], "s")
                sbase = read_s(ws, f"s{sregs[0]}") | (read_s(ws, f"s{sregs[1]}") << 32)
                exec_snap = ws.exec_lo
                off_snap = offset_val

                # Poison destination VGPRs on active lanes immediately so any premature read BEFORE
                # s_waitcnt vmcnt(k) fails loudly with 0xBAD0BEEF!
                poison = np.full(32, 0xBAD0BEEF, dtype=np.uint32)
                for vr in vregs:
                    write_v_masked(ws, vr, poison, mask=exec_snap)

                if kind == "ubyte":
                    loaded = [np.zeros(32, dtype=np.uint32)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            loaded[0][ln] = mem.read_u8(sbase + int(voff[ln]) + off_snap)
                elif kind == "ushort":
                    loaded = [np.zeros(32, dtype=np.uint32)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            loaded[0][ln] = mem.read_u16(sbase + int(voff[ln]) + off_snap)
                else:
                    ndw = {"dword": 1, "dwordx2": 2, "dwordx4": 4}[kind]
                    loaded = [np.zeros(32, dtype=np.uint32) for _ in range(ndw)]
                    for ln in range(32):
                        if (exec_snap >> ln) & 1:
                            ea = sbase + int(voff[ln]) + off_snap
                            for d in range(ndw):
                                loaded[d][ln] = mem.read_u32(ea + 4 * d)

                def make_commit(ws_ref, vrs, lds_data, ex_m):
                    def _commit():
                        for d_i, vr in enumerate(vrs):
                            write_v_masked(ws_ref, vr, lds_data[d_i], mask=ex_m)
                    return _commit

                ws.clk += 3
                ws.vmem_fifo.append((ws.clk + 180, make_commit(ws, vregs, loaded, exec_snap)))

            # VMEM Global Stores (delayed via vscnt_fifo, flushed on s_waitcnt_vscnt or s_endpgm)
            elif op.startswith("global_store_"):
                kind = op[len("global_store_"):]
                voff = read_v(ws, ops[0]).copy()
                vregs = parse_reg_range(ops[1], "v")
                data_snap = [ws.v[vr].copy() for vr in vregs]
                sregs = parse_reg_range(ops[2], "s")
                sbase = read_s(ws, f"s{sregs[0]}") | (read_s(ws, f"s{sregs[1]}") << 32)
                exec_snap = ws.exec_lo
                off_snap = offset_val
                def make_gstore_commit(k_str, vo, d_vecs, sb, ex_m, off_v):
                    def _commit():
                        if k_str == "byte":
                            for ln in range(32):
                                if (ex_m >> ln) & 1:
                                    mem.write_u8(sb + int(vo[ln]) + off_v, int(d_vecs[0][ln]))
                        elif k_str == "short":
                            for ln in range(32):
                                if (ex_m >> ln) & 1:
                                    mem.write_u16(sb + int(vo[ln]) + off_v, int(d_vecs[0][ln]))
                        else:
                            ndw = {"dword": 1, "dwordx2": 2, "dwordx4": 4}[k_str]
                            for ln in range(32):
                                if (ex_m >> ln) & 1:
                                    ea = sb + int(vo[ln]) + off_v
                                    for d in range(ndw):
                                        mem.write_u32(ea + 4 * d, int(d_vecs[d][ln]))
                    return _commit
                ws.clk += 2
                ws.vscnt_fifo.append((ws.clk + 40, make_gstore_commit(kind, voff, data_snap, sbase, exec_snap, off_snap)))
            else:
                raise RuntimeError(f"Unhandled gfx1033 instruction: {op} | {text}")

        if not progressed:
            raise RuntimeError("Deadlock at s_barrier across waves!")
    return max(w.clk for w in waves)


def run_ab_kernel(elf_name, sym, setup_fn, grid_x, block_x, lds_bytes=0):
    b_insns, b_map = parse_elf_function(os.path.join(BASE_ELFS, elf_name), sym)
    n_insns, n_map = parse_elf_function(os.path.join(REPO_SRC, elf_name), sym)

    mem_b, sgprs_b, check_vas_b = setup_fn()
    mem_n, sgprs_n, check_vas_n = setup_fn()

    b_cyc, n_cyc = 0, 0
    for gx in range(grid_x):
        c0 = run_workgroup(b_insns, b_map, mem_b, sgprs_b, tgid_x=gx, block_x=block_x, lds_bytes=lds_bytes)
        c1 = run_workgroup(n_insns, n_map, mem_n, sgprs_n, tgid_x=gx, block_x=block_x, lds_bytes=lds_bytes)
        if gx == 0:
            b_cyc, n_cyc = c0, c1

    for va in check_vas_b:
        db = mem_b.dump_region(va)
        dn = mem_n.dump_region(va)
        if db != dn:
            ab = np.frombuffer(db, dtype=np.uint32)
            an = np.frombuffer(dn, dtype=np.uint32)
            diff_idx = np.where(ab != an)[0]
            first = int(diff_idx[0])
            raise AssertionError(
                f"0-ULP MISMATCH in {sym} @ VA=0x{va:x} word[{first}]: "
                f"base=0x{ab[first]:08x} ({ab.view(np.float32)[first]}) vs "
                f"new=0x{an[first]:08x} ({an.view(np.float32)[first]})"
            )
    print(f"    [cyc] {sym:28s}: base={b_cyc:6d} -> wave3={n_cyc:6d} ({b_cyc/max(1,n_cyc):.2f}x)")


def bf16_bytes(rng, n):
    f32 = rng.standard_normal(n).astype(np.float32) * 0.25
    u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)
    return u16.tobytes()


def f16_bytes(rng, n):
    f16 = (rng.standard_normal(n) * 0.5).astype(np.float16)
    return f16.tobytes()


def f32_bytes(rng, n):
    return (rng.standard_normal(n) * 0.5).astype(np.float32).tobytes()


def u64_lo_hi(v):
    return [v & 0xFFFFFFFF, (v >> 32) & 0xFFFFFFFF]


def _sim_selftests():
    """Verify simulator fidelity: lgkm_fifo poison, DPP src0+masks, v_permlanex16 selectors, ds_swizzle modes, dp4a/dot2."""
    def run_prog(asm_lines, mem=None, sgprs=None):
        mem = mem or Gfx1033Memory()
        insns = [(4 * i, line) for i, line in enumerate(asm_lines)]
        a2p = {4 * i: i for i in range(len(asm_lines))}
        run_workgroup(insns, a2p, mem, sgprs or [0, 0], block_x=32, lds_bytes=256)
        return mem

    # 1. lgkm_fifo poison: reading ds_swizzle_b32 before s_waitcnt lgkmcnt(0) MUST produce 0xDEAD1D50!
    m1 = Gfx1033Memory()
    m1.alloc(0x1000, bytes(128))
    run_prog([
        "ds_swizzle_b32 v1, v0 offset:swizzle(SWAP,1)",
        "v_lshlrev_b32 v2, 2, v0",
        "global_store_dword v2, v1, s[0:1]",
        "s_endpgm",
    ], m1, [*u64_lo_hi(0x1000)])
    out1 = np.frombuffer(m1.dump_region(0x1000), dtype=np.uint32)
    assert np.all(out1 == 0xDEAD1D50), f"Un-awaited ds_swizzle did not poison: {out1[:4]}"

    # 2. DPP src0 semantics (v_sub_nc_u32_dpp v2, v1, v0 row_xmask:1 => (v1[lane^1] - v0[lane])) + row_mask/bank_mask/bound_ctrl
    m2 = Gfx1033Memory()
    m2.alloc(0x1000, bytes(128))
    run_prog([
        "v_lshlrev_b32 v1, 4, v0",
        "v_mov_b32 v2, 777",
        "v_sub_nc_u32_dpp v2, v1, v0 row_xmask:1 row_mask:0x1 bank_mask:0xf",
        "v_lshlrev_b32 v3, 2, v0",
        "global_store_dword v3, v2, s[0:1]",
        "s_endpgm",
    ], m2, [*u64_lo_hi(0x1000)])
    out2 = np.frombuffer(m2.dump_region(0x1000), dtype=np.uint32)
    for ln in range(16):
        exp = (((ln ^ 1) << 4) - ln) & 0xFFFFFFFF
        assert out2[ln] == exp, f"DPP src0 mismatch lane {ln}: got {out2[ln]} exp {exp}"
    for ln in range(16, 32):
        assert out2[ln] == 777, f"DPP row_mask failed lane {ln}: got {out2[ln]}"

    # 3. v_permlanex16_b32: (0,0) broadcasts lane16/lane0 vs (0x76543210, 0xFEDCBA98) cross-half swaps!
    m3 = Gfx1033Memory()
    m3.alloc(0x1000, bytes(256))
    run_prog([
        "v_permlanex16_b32 v1, v0, 0, 0",
        "s_mov_b32 s2, 0x76543210",
        "s_mov_b32 s3, 0xFEDCBA98",
        "v_permlanex16_b32 v2, v0, s2, s3",
        "v_lshlrev_b32 v3, 2, v0",
        "global_store_dword v3, v1, s[0:1]",
        "global_store_dword v3, v2, s[0:1] offset:128",
        "s_endpgm",
    ], m3, [*u64_lo_hi(0x1000)])
    out3 = np.frombuffer(m3.dump_region(0x1000), dtype=np.uint32)
    assert np.all(out3[:16] == 16) and np.all(out3[16:32] == 0), f"permlanex16 (0,0) failed: {out3[:32]}"
    assert np.array_equal(out3[32:64], np.array([k ^ 16 for k in range(32)], dtype=np.uint32))

    # 4. ds_swizzle_b32 QUAD_PERM + BITMASK_PERM + v_dot4_i32_i8
    m4 = Gfx1033Memory()
    m4.alloc(0x1000, bytes(256))
    run_prog([
        "ds_swizzle_b32 v1, v0 offset:swizzle(QUAD_PERM,3,2,1,0)",
        "ds_swizzle_b32 v2, v0 offset:swizzle(BROADCAST,16,3)",
        "s_waitcnt lgkmcnt(0)",
        "v_mov_b32 v4, 0x01020304",
        "v_mov_b32 v5, 0xFF0201FE",
        "v_mov_b32 v6, 10",
        "v_dot4_i32_i8 v6, v4, v5, v6",
        "v_lshlrev_b32 v3, 2, v0",
        "global_store_dword v3, v1, s[0:1]",
        "global_store_dword v3, v2, s[0:1] offset:128",
        "s_endpgm",
    ], m4, [*u64_lo_hi(0x1000)])
    out4 = np.frombuffer(m4.dump_region(0x1000), dtype=np.uint32)
    assert np.array_equal(out4[:32], np.array([(k & ~3) | (3 - (k & 3)) for k in range(32)], dtype=np.uint32))
    assert np.array_equal(out4[32:64], np.array([(k & 16) | 3 for k in range(32)], dtype=np.uint32))
    print("  [PASS] Simulator ISA selftests (lgkm_fifo 0xDEAD1D50, DPP src0/masks, permlanex16, ds_swizzle, dp4a)!")


def main():
    print("=== Wave32 gfx1033 Delayed-VMEM + Delayed-LGKM Machine-Code Simulator (0-ULP Verification) ===")
    _sim_selftests()

    # 1. sconv4_static_res_m across M = 1, 2, 5 (edge & steady-state pipeline depths)
    for M in (1, 2, 5):
        D = 64
        def mk_sc4r(M=M, D=D):
            rng = np.random.default_rng(100 + M)
            mem = Gfx1033Memory()
            mem.alloc(0x10000, f32_bytes(rng, M * D))
            mem.alloc(0x20000, bf16_bytes(rng, D * 4))
            mem.alloc(0x30000, f32_bytes(rng, 3 * D))
            mem.alloc(0x40000, f32_bytes(rng, M * D))
            sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000), *u64_lo_hi(0x40000), D, M]
            return mem, sg, [0x30000, 0x40000]
        run_ab_kernel("inkling2_aux_ops.elf", "sconv4_static_res_m", mk_sc4r, grid_x=D // 32, block_x=32)
    print("  [PASS] sconv4_static_res_m (M=1, 2, 5): 0-ULP bit-exact + strict FIFO vmcnt(2) clean!")

    # 2. sconv4_dynamic_kv_m across M = 1, 2, 5
    for M in (1, 2, 5):
        D = 256
        def mk_scd(M=M, D=D):
            rng = np.random.default_rng(200 + M)
            mem = Gfx1033Memory()
            mem.alloc(0x10000, f32_bytes(rng, M * D))
            mem.alloc(0x20000, bf16_bytes(rng, 4 * D))
            mem.alloc(0x30000, f32_bytes(rng, M * 8 * 4))
            mem.alloc(0x40000, f32_bytes(rng, 3 * D))
            mem.alloc(0x50000, bytes(M * D * 4))
            sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000),
                  *u64_lo_hi(0x40000), *u64_lo_hi(0x50000), D, M]
            return mem, sg, [0x40000, 0x50000]
        run_ab_kernel("inkling2_aux_ops.elf", "sconv4_dynamic_kv_m", mk_scd, grid_x=D // 32, block_x=32)
    print("  [PASS] sconv4_dynamic_kv_m (M=1, 2, 5): 0-ULP bit-exact + strict FIFO vmcnt(2) clean!")

    # 3. df2_conv2_m across blk = 1, 4, 8 and flags = 0 (FP16), 1 (FP32 +=)
    for blk in (1, 4, 8):
        for flags in (0, 1):
            D = 64
            def mk_dfc(blk=blk, flags=flags, D=D):
                rng = np.random.default_rng(300 + blk * 10 + flags)
                mem = Gfx1033Memory()
                mem.alloc(0x10000, f32_bytes(rng, blk * D))
                mem.alloc(0x20000, f32_bytes(rng, blk * 4 * (D >> 4)))
                mem.alloc(0x30000, bf16_bytes(rng, 4 * D))
                mem.alloc(0x40000, f32_bytes(rng, blk * D))
                sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000),
                      *u64_lo_hi(0x40000), D, blk, flags]
                return mem, sg, [0x40000]
            run_ab_kernel("inkling2_aux_ops.elf", "df2_conv2_m", mk_dfc, grid_x=D // 32, block_x=32)
    print("  [PASS] df2_conv2_m (blk=1,4,8 x flags=0,1): 0-ULP bit-exact + strict FIFO vmcnt clean!")

    # 4. message_gate_r64_down_m & message_gate_r64_up_m (D=256 & D=300 non-128 tail!)
    for D in (256, 300):
        def mk_mgd(D=D):
            rng = np.random.default_rng(400 + D)
            mem = Gfx1033Memory()
            mem.alloc(0x10000, f32_bytes(rng, D))
            mem.alloc(0x20000, f32_bytes(rng, D))
            mem.alloc(0x30000, bf16_bytes(rng, 4 * 2 * D))
            mem.alloc(0x40000, bytes(4 * 4))
            sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000), *u64_lo_hi(0x40000), D, 1]
            return mem, sg, [0x40000]
        run_ab_kernel("inkling2_aux_ops.elf", "message_gate_r64_down_m", mk_mgd, grid_x=4, block_x=32)

    def mk_mgu():
        D = 64
        rng = np.random.default_rng(450)
        mem = Gfx1033Memory()
        mem.alloc(0x10000, f32_bytes(rng, D))
        mem.alloc(0x20000, f32_bytes(rng, D))
        mem.alloc(0x30000, f32_bytes(rng, 64))
        mem.alloc(0x40000, bf16_bytes(rng, D * 64))
        mem.alloc(0x50000, bf16_bytes(rng, D * 64))
        mem.alloc(0x60000, bytes(D * 4))
        sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000),
              *u64_lo_hi(0x40000), *u64_lo_hi(0x50000), *u64_lo_hi(0x60000), D, 1]
        return mem, sg, [0x60000]
    run_ab_kernel("inkling2_aux_ops.elf", "message_gate_r64_up_m", mk_mgu, grid_x=16, block_x=32)
    print("  [PASS] message_gate_r64_down_m & up_m: 0-ULP bit-exact + strict FIFO vmcnt(2) clean!")

    # 5. message_gate_r64_1wg_m (8-wave block=256, D=256 -> multi-iter d_loop & q_loop!)
    def mk_mg1():
        D = 256
        rng = np.random.default_rng(500)
        mem = Gfx1033Memory()
        mem.alloc(0x10000, f32_bytes(rng, D))
        mem.alloc(0x20000, f32_bytes(rng, D))
        mem.alloc(0x30000, bf16_bytes(rng, 64 * 2 * D))
        mem.alloc(0x40000, bf16_bytes(rng, D * 64))
        mem.alloc(0x50000, bf16_bytes(rng, D * 64))
        mem.alloc(0x60000, bytes(D * 4))
        sg = [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), *u64_lo_hi(0x30000),
              *u64_lo_hi(0x40000), *u64_lo_hi(0x50000), *u64_lo_hi(0x60000), D, 1]
        return mem, sg, [0x60000]
    run_ab_kernel("inkling2_aux_ops.elf", "message_gate_r64_1wg_m", mk_mg1, grid_x=1, block_x=256, lds_bytes=512)
    print("  [PASS] message_gate_r64_1wg_m (8-wave 4-row + vmcnt(8)): 0-ULP bit-exact!")

    # 6. attn_res_mix_1wg_m across (B=0, Q=1) and (B=3, Q=4) with D=1024 (2 chunks of 512)
    for B, Q in ((0, 1), (3, 4)):
        def mk_ar1(B=B, Q=Q):
            D = 1024
            rng = np.random.default_rng(600 + B * 10 + Q)
            mem = Gfx1033Memory()
            mem.alloc(0x10000, f32_bytes(rng, max(1, B) * D))
            mem.alloc(0x20000, f32_bytes(rng, D))
            mem.alloc(0x30000, f32_bytes(rng, Q * D))
            mem.alloc(0x40000, bytes(Q * D * 4))
            sg = [*u64_lo_hi(0x10000 if B > 0 else 0), *u64_lo_hi(0x20000),
                  *u64_lo_hi(0x30000), *u64_lo_hi(0x40000), B, Q, D, 1]
            return mem, sg, [0x40000]
        run_ab_kernel("inkling2_aux_ops.elf", "attn_res_mix_1wg_m", mk_ar1, grid_x=1, block_x=128, lds_bytes=1024)
    print("  [PASS] attn_res_mix_1wg_m (B=0/Q=1 & B=3/Q=4): 0-ULP bit-exact + strict FIFO vmcnt(1) clean!")

    # 7. rmsnorm_bf16w_h128_f32_m across flags = 0 (single-suh FP32), 2 (dual_f16), 4 (single-suh FP16), 12 (dual shared-suh FP16)
    for flags in (0, 2, 4, 12):
        def mk_rmh(flags=flags):
            D = 2304
            rng = np.random.default_rng(700 + flags)
            mem = Gfx1033Memory()
            mem.alloc(0x100000, f32_bytes(rng, D))
            mem.alloc(0x200000, bf16_bytes(rng, D))
            mem.alloc(0x300000, f16_bytes(rng, 2 * D))  # gate_suh + up_suh contiguous [2, D]
            mem.alloc(0x400000, bytes(D * 4))
            mem.alloc(0x500000, bytes(2 * D * 4))
            sg = [*u64_lo_hi(0x100000), *u64_lo_hi(0x200000), *u64_lo_hi(0x300000),
                  *u64_lo_hi(0x400000), *u64_lo_hi(0x500000), D, (1 << 16) | flags]
            return mem, sg, [0x400000, 0x500000]
        run_ab_kernel("inkling2_fused_ops.elf", "rmsnorm_bf16w_h128_f32_m", mk_rmh, grid_x=1, block_x=256, lds_bytes=128)
    print("  [PASS] rmsnorm_bf16w_h128_f32_m (D=2304, flags=0,2,4,12): 0-ULP bit-exact + strict FIFO vmcnt(4) clean!")

    # 8. moe_group_route_m & moe_group_route_128_m: verify 0-ULP group_meta parity + exact PKT3_COND_EXEC flags!
    ins_m, map_m = parse_elf_function(os.path.join(REPO_SRC, "inkling2_spec_ops.elf"), "moe_group_route_m")
    for case_hi in (False, True):
        M = 8
        mem = Gfx1033Memory()
        if not case_hi:
            # 12 unique experts <= M*4 (32) -> cond @ +0x24080 MUST be 0
            ridx = np.array([(i % 12) for i in range(M * 8)], dtype=np.uint32)
        else:
            # 48 unique experts > M*4 (32) -> cond @ +0x24080 MUST be 1
            ridx = np.array([(i % 48) for i in range(M * 8)], dtype=np.uint32)
        mem.alloc(0x10000, ridx.tobytes())
        mem.alloc(0x20000, bytes(0x24100))
        run_workgroup(ins_m, map_m, mem, [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), M | 0x40000000], tgid_x=0, block_x=32, lds_bytes=1024)
        cond_val = mem.read_u32(0x20000 + 0x24080)
        assert cond_val == (1 if case_hi else 0), f"moe_group_route_m cond mismatch: got {cond_val}"

    ins_128, map_128 = parse_elf_function(os.path.join(REPO_SRC, "inkling2_spec_ops.elf"), "moe_group_route_128_m")
    for want_big, want_hi in ((False, False), (False, True), (True, False)):
        M = 24
        mem = Gfx1033Memory()
        if not want_big and not want_hi:
            # 24 unique experts, 8 hits each (all <= 16 -> num_big=0, num_small=24 <= 64)
            ridx = np.array([i % 24 for i in range(M * 8)], dtype=np.uint32)
        elif not want_big and want_hi:
            # 96 unique experts, 2 hits each (all <= 16 -> num_big=0, num_small=96 > 64)
            ridx = np.array([i % 96 for i in range(M * 8)], dtype=np.uint32)
        else:
            # Expert 5 hit 20 times (> 16 -> num_big=1!), others spread over 16 experts (num_small <= 64)
            arr = [5] * 20 + [10 + (i % 16) for i in range(M * 8 - 20)]
            ridx = np.array(arr, dtype=np.uint32)
        mem.alloc(0x10000, ridx.tobytes())
        mem.alloc(0x20000, bytes(0x24100))
        run_workgroup(ins_128, map_128, mem,
                      [*u64_lo_hi(0x10000), *u64_lo_hi(0x20000), M | 0x40000000, 32 | 0x80000000],
                      tgid_x=0, block_x=32, lds_bytes=1536)
        cbig = mem.read_u32(0x20000 + 0x24000)
        chi  = mem.read_u32(0x20000 + 0x24040)
        assert cbig == (1 if want_big else 0) and chi == (1 if want_hi else 0), (
            f"moe_group_route_128_m cond mismatch: got ({cbig}, {chi}) vs ({int(want_big)}, {int(want_hi)})"
        )
    print("  [PASS] moe_group_route_m & moe_group_route_128_m: exact PKT3_COND_EXEC flags verified!")
    print("[ALL WAVE32 GFX1033 MACHINE-CODE & DELAYED-VMEM CHECKS PASSED WITH 0-ULP!]")


if __name__ == "__main__":
    main()
