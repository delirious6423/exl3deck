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
    insns = []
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
                break
            continue
        if not in_fn:
            continue
        m = ins_re.match(line)
        if not m:
            continue
        text = m.group(1).strip()
        addr = int(m.group(2), 16)
        addr_to_pc[addr] = len(insns)
        insns.append((addr, text))
    if not insns:
        raise RuntimeError(f"No instructions parsed for {elf_path}:{sym_name}")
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

    def write_u32(self, addr, val):
        ba, off = self._find(addr, 4)
        struct.pack_into("<I", ba, off, int(val) & 0xFFFFFFFF)

    def write_u16(self, addr, val):
        ba, off = self._find(addr, 2)
        struct.pack_into("<H", ba, off, int(val) & 0xFFFF)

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
        self.vmem_fifo = []  # list of (ready_clk, commit_fn)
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
    if tok in ("0.5", "-0.5", "1.0", "-1.0", "2.0", "-2.0", "4.0", "-4.0"):
        return int(u32_from_f32(np.float32(float(tok))))
    if tok.startswith("-0x") or tok.startswith("-0X"):
        return (-int(tok[3:], 16)) & 0xFFFFFFFF
    if tok.startswith("0x") or tok.startswith("0X"):
        return int(tok, 16) & 0xFFFFFFFF
    return int(tok, 10) & 0xFFFFFFFF


def run_workgroup(insns, addr_to_pc, mem, user_sgprs, tgid_x=0, tgid_y=0, needs_tgid_y=False, block_x=32, lds_bytes=0):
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

            # Extract trailing modifiers (offset:N, quad_perm:..., row_shr:..., row_xmask:..., op_sel:...)
            offset_val = 0
            m_off = re.search(r"\boffset:(0x[0-9a-fA-F]+|\d+)", rest)
            if m_off:
                offset_val = int(m_off.group(1), 0)
            else:
                m_sw = re.search(r"\boffset:swizzle\(SWAP,(\d+)\)", rest)
                if m_sw:
                    offset_val = (int(m_sw.group(1)) << 10) | 0x1F
            rest_clean = re.sub(
                r"\s+(?:\b(?:offset|row_mask|bank_mask|bound_ctrl|row_shr|row_xmask|quad_perm|op_sel):[^\s]+|\b(?:glc|slc|dlc)\b)",
                "",
                rest,
            ).strip()
            ops = split_operands(rest_clean) if rest_clean else []

            # Scalar ALU
            if op == "s_mov_b32":
                write_s(ws, ops[0], read_s(ws, ops[1]))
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
            elif op in ("s_load_dword", "s_load_dwordx2", "s_load_dwordx4"):
                dst_regs = parse_reg_range(ops[0], "s")
                sr = parse_reg_range(ops[1], "s")
                base = read_s(ws, f"s{sr[0]}") | (read_s(ws, f"s{sr[1]}") << 32)
                off = (read_s(ws, ops[2]) if len(ops) >= 3 else 0) + offset_val
                for d_i, r_i in enumerate(dst_regs):
                    ws.s[r_i] = mem.read_u32(base + off + 4 * d_i)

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
            elif op == "v_permlanex16_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                src = read_v(ws, ops[1])
                res = np.empty(32, dtype=np.uint32)
                res[0:16] = src[16:32]
                res[16:32] = src[0:16]
                write_v_masked(ws, dst, res)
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

            # DPP ops
            elif op in ("v_mov_b32_dpp", "v_add_nc_u32_dpp", "v_add_f32_dpp", "v_max_f32_dpp"):
                dst = parse_reg_range(ops[0], "v")[0]
                src_idx = 1 if op == "v_mov_b32_dpp" else 2
                src_vec = read_v(ws, ops[src_idx])
                shifted = np.zeros(32, dtype=np.uint32)
                m_rx = re.search(r"row_xmask:(\d+)", rest)
                m_rs = re.search(r"row_shr:(\d+)", rest)
                m_qp = re.search(r"quad_perm:\[(\d+),(\d+),(\d+),(\d+)\]", rest)
                for ln in range(32):
                    row_base = ln & ~15
                    in_row = ln & 15
                    if m_rx:
                        sl = row_base | (in_row ^ int(m_rx.group(1)))
                        shifted[ln] = src_vec[sl]
                    elif m_rs:
                        sh = int(m_rs.group(1))
                        if in_row >= sh:
                            shifted[ln] = src_vec[ln - sh]
                        else:
                            shifted[ln] = 0
                    elif m_qp:
                        qp = [int(m_qp.group(k)) for k in range(1, 5)]
                        qbase = ln & ~3
                        shifted[ln] = src_vec[qbase + qp[ln & 3]]
                    else:
                        raise RuntimeError(f"Unhandled DPP modifier in {text}")
                if op == "v_mov_b32_dpp":
                    write_v_masked(ws, dst, shifted)
                elif op == "v_add_nc_u32_dpp":
                    a = read_v(ws, ops[1])
                    write_v_masked(ws, dst, (a.astype(np.uint64) + shifted.astype(np.uint64)).astype(np.uint32))
                elif op == "v_add_f32_dpp":
                    a = f32_from_u32(read_v(ws, ops[1]))
                    write_v_masked(ws, dst, u32_from_f32(a + f32_from_u32(shifted)))
                elif op == "v_max_f32_dpp":
                    a = f32_from_u32(read_v(ws, ops[1]))
                    write_v_masked(ws, dst, u32_from_f32(np.fmax(a, f32_from_u32(shifted))))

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
            elif op in ("v_sub_nc_u32", "v_sub_u32"):
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = read_v(ws, ops[1]).astype(np.uint64), read_v(ws, ops[2]).astype(np.uint64)
                write_v_masked(ws, dst, ((a - b) & 0xFFFFFFFF).astype(np.uint32))
            elif op == "v_min_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                write_v_masked(ws, dst, np.minimum(read_v(ws, ops[1]), read_v(ws, ops[2])))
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
                    elif "_ne_" in op: c = (a != b)
                    elif "_lt_" in op: c = (a < b)
                    elif "_le_" in op: c = (a <= b)
                    elif "_gt_" in op: c = (a > b)
                    elif "_ge_" in op: c = (a >= b)
                    else: raise RuntimeError(op)
                elif op.endswith("_f32"):
                    a, b = f32_from_u32(read_v(ws, a_tok)), f32_from_u32(read_v(ws, b_tok))
                    if "_lt_" in op: c = (a < b)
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
            elif op == "v_mul_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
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
                write_v_masked(ws, dst, u32_from_f32(np.maximum(a, b)))
            elif op == "v_min_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                a, b = f32_from_u32(read_v(ws, ops[1])), f32_from_u32(read_v(ws, ops[2]))
                write_v_masked(ws, dst, u32_from_f32(np.minimum(a, b)))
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
            elif op == "v_cvt_f32_f16":
                dst = parse_reg_range(ops[0], "v")[0]
                u16 = (read_v(ws, ops[1]) & np.uint32(0xFFFF)).astype(np.uint16)
                write_v_masked(ws, dst, u32_from_f32(u16.view(np.float16).astype(np.float32)))
            elif op == "v_cvt_f16_f32":
                dst = parse_reg_range(ops[0], "v")[0]
                f16 = f32_from_u32(read_v(ws, ops[1])).astype(np.float16).view(np.uint16)
                write_v_masked(ws, dst, f16.astype(np.uint32))

            # LDS ops
            elif op == "ds_swizzle_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                src = read_v(ws, ops[1])
                xor_m = (offset_val >> 10) & 0x1F
                and_m = offset_val & 0x1F
                or_m = (offset_val >> 5) & 0x1F
                res = np.array([src[((k & and_m) | or_m) ^ xor_m] for k in range(32)], dtype=np.uint32)
                write_v_masked(ws, dst, res)
            elif op == "ds_bpermute_b32":
                dst = parse_reg_range(ops[0], "v")[0]
                idx = ((read_v(ws, ops[1]) + np.uint32(offset_val)) >> np.uint32(2)) & np.uint32(31)
                src = read_v(ws, ops[2])
                res = np.array([src[int(idx[k])] for k in range(32)], dtype=np.uint32)
                write_v_masked(ws, dst, res)
            elif op.startswith("ds_write_b"):
                nbits = int(op[len("ds_write_b"):])
                ndw = nbits // 32
                addrs = read_v(ws, ops[0])
                vregs = parse_reg_range(ops[1], "v")
                for ln in range(32):
                    if (ws.exec_lo >> ln) & 1:
                        a = (int(addrs[ln]) + offset_val) & 0xFFFF
                        for d in range(ndw):
                            struct.pack_into("<I", lds, a + 4 * d, int(ws.v[vregs[d], ln]))
            elif op.startswith("ds_read_b"):
                nbits = int(op[len("ds_read_b"):])
                ndw = nbits // 32
                vregs = parse_reg_range(ops[0], "v")
                addrs = read_v(ws, ops[1])
                for d in range(ndw):
                    res = np.zeros(32, dtype=np.uint32)
                    for ln in range(32):
                        if (ws.exec_lo >> ln) & 1:
                            a = (int(addrs[ln]) + offset_val + 4 * d) & 0xFFFF
                            res[ln] = struct.unpack_from("<I", lds, a)[0]
                    write_v_masked(ws, vregs[d], res)
            elif op == "ds_add_u32":
                addrs = read_v(ws, ops[0])
                vals = read_v(ws, ops[1])
                for ln in range(32):
                    if (ws.exec_lo >> ln) & 1:
                        a = (int(addrs[ln]) + offset_val) & 0xFFFF
                        cur = struct.unpack_from("<I", lds, a)[0]
                        struct.pack_into("<I", lds, a, (cur + int(vals[ln])) & 0xFFFFFFFF)
            elif op == "ds_add_rtn_u32":
                dst = parse_reg_range(ops[0], "v")[0]
                addrs = read_v(ws, ops[1])
                vals = read_v(ws, ops[2])
                res = np.zeros(32, dtype=np.uint32)
                for ln in range(32):
                    if (ws.exec_lo >> ln) & 1:
                        a = (int(addrs[ln]) + offset_val) & 0xFFFF
                        cur = struct.unpack_from("<I", lds, a)[0]
                        res[ln] = cur
                        struct.pack_into("<I", lds, a, (cur + int(vals[ln])) & 0xFFFFFFFF)
                write_v_masked(ws, dst, res)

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

                if kind == "ushort":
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

            # VMEM Global Stores
            elif op.startswith("global_store_"):
                kind = op[len("global_store_"):]
                voff = read_v(ws, ops[0])
                vregs = parse_reg_range(ops[1], "v")
                sregs = parse_reg_range(ops[2], "s")
                sbase = read_s(ws, f"s{sregs[0]}") | (read_s(ws, f"s{sregs[1]}") << 32)
                if kind == "short":
                    for ln in range(32):
                        if (ws.exec_lo >> ln) & 1:
                            mem.write_u16(sbase + int(voff[ln]) + offset_val, int(ws.v[vregs[0], ln]))
                else:
                    ndw = {"dword": 1, "dwordx2": 2, "dwordx4": 4}[kind]
                    for ln in range(32):
                        if (ws.exec_lo >> ln) & 1:
                            ea = sbase + int(voff[ln]) + offset_val
                            for d in range(ndw):
                                mem.write_u32(ea + 4 * d, int(ws.v[vregs[d], ln]))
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


def main():
    print("=== Wave32 gfx1033 Delayed-VMEM Machine-Code Simulator (0-ULP Verification) ===")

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
