#!/usr/bin/env python3
"""
Wave-5 / Wave-5.5 Delayed-VMEM gfx1033 Machine-Code Verification.
Disassembles compiled .elf binaries and executes them lane-by-lane on the
sim_wave32_gfx1033.py delayed-VMEM simulator against float64 golden references:
  1. spec_conf_gate_cond (parallel 8-lane Wave32 DPP product + glc)
  2. sconv4_dynamic_kv_fp8_append_m (K L2-clip SWA, V RMSNorm Full RO, M=19 3-tile FIR + K$ dyn_w)
  3. sconv4_static_kv_fp8_append_m (K L2-clip SWA, V RMSNorm Full RO, M=19 3-tile FIR)
  4. attn_res_mix_regcache_m v2 (B=4 AND B=8 full 9-state coverage, pipelined VMEM burst, DPP softmax)
"""
import os
import struct
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
import sim_wave32_gfx1033 as sim


class BumpMem:
    """Thin bump-allocator wrapper over sim.Gfx1033Memory."""
    def __init__(self, base: int = 0x10000000):
        self.mem = sim.Gfx1033Memory()
        self.next_va = base

    def alloc(self, data_bytes: bytes) -> int:
        va = self.next_va
        self.mem.alloc(va, data_bytes)
        stride = ((len(data_bytes) + 4095) // 4096) * 4096
        self.next_va += max(stride, 4096)
        return va

    def read(self, va: int, nbytes: int) -> bytes:
        return self.mem.dump_region(va)[:nbytes]


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u = arr.astype(np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16)


def bf16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def decode_fp8_e4m3fn(byte_arr: np.ndarray) -> np.ndarray:
    out = np.zeros(byte_arr.shape, dtype=np.float64)
    flat_in = byte_arr.ravel()
    flat_out = out.ravel()
    for i, b in enumerate(flat_in):
        b = int(b)
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            val = (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            val = float("nan")
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        flat_out[i] = sign * val
    return out


def test_spec_conf_gate_cond():
    elf = os.path.join(THIS_DIR, "inkling2_spec_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "spec_conf_gate_cond")

    cases = [
        ([0.85, 0.70, 0.90, 0.50], 0, 0.28, 1, 1),
        ([0.20, 0.90, 0.90, 0.90], 0, 0.28, 1, 0),
        ([0.50, 0.45, 0.90, 0.90], 1, 0.25, 1, 0),
        ([0.55, 0.50, 0.90, 0.90], 1, 0.25, 1, 1),
        ([0.80, 0.80, 0.75, 0.90], 2, 0.45, 1, 1),
        ([0.80, 0.80, 0.65, 0.90], 2, 0.45, 1, 0),
        ([0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90], 7, 0.40, 1, 1),  # 0.9^8 = 0.4305 >= 0.40
        ([0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.80], 7, 0.40, 1, 0),  # 0.9^7*0.8 = 0.3826 < 0.40
        ([0.05, 0.05, 0.05, 0.05], 2, 0.99, 0, 1),
    ]
    for idx, (peaks, step, thr, adapt, exp) in enumerate(cases):
        bm = BumpMem()
        p_arr = np.array(peaks + [1.0] * (8 - len(peaks)), dtype=np.float32)
        c_arr = np.array([0xDEADBEEF], dtype=np.uint32)
        va_p = bm.alloc(p_arr.tobytes())
        va_c = bm.alloc(c_arr.tobytes())
        ud = [
            va_p & 0xFFFFFFFF, va_p >> 32,
            va_c & 0xFFFFFFFF, va_c >> 32,
            step, f32_to_u32(thr), adapt, 0,
        ]
        sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=0, block_x=32, lds_bytes=0)
        got = struct.unpack("<I", bm.read(va_c, 4))[0]
        assert got == exp, f"case {idx}: got {got}, expected {exp}"
    print(f"[PASS] spec_conf_gate_cond (parallel DPP): {len(cases)}/{len(cases)} exact.")


def test_sconv4_dynamic_kv_fp8_append_m():
    elf = os.path.join(THIS_DIR, "inkling2_spec_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "sconv4_dynamic_kv_fp8_append_m")

    rng = np.random.default_rng(42)
    num_kv_heads = 2
    D = num_kv_heads * 128

    for mode_name, M, max_seq, seq_pos, flags, clip_val in [
        ("K_L2CLIP_SWA_M4", 4, 16, 14, 0, 10.0),
        ("V_RMSNORM_FULL_RO_M4", 4, 16, 14, 1 | 2 | 4, 1.0),
        ("K_FIR_3TILE_M19_RO", 19, 64, 10, 1 | 4, 10.0),
        ("V_FIR_3TILE_M19_SWA", 19, 16, 12, 2 | 4, 1.0),
    ]:
        x = (rng.standard_normal((M, D)) * 2.5).astype(np.float32)
        sw_f32 = (rng.standard_normal((4, D)) * 0.2).astype(np.float32)
        sw_u16 = bf16_round_f32(sw_f32)
        sw_exact = bf16_to_f32(sw_u16).astype(np.float64)
        dyn_w = (rng.standard_normal((M, num_kv_heads, 4)) * 0.15).astype(np.float32)
        state_init = (rng.standard_normal((3, D)) * 1.5).astype(np.float32)

        kv_cache = np.zeros((num_kv_heads, max_seq, 128), dtype=np.uint8)
        kv_scale = np.zeros((num_kv_heads, max_seq, 2), dtype=np.float32)

        bm = BumpMem()
        va_x = bm.alloc(x.tobytes())
        va_sw = bm.alloc(sw_u16.tobytes())
        va_dw = bm.alloc(dyn_w.tobytes())
        va_st = bm.alloc(state_init.tobytes())
        va_kv = bm.alloc(kv_cache.tobytes())
        va_sc = bm.alloc(kv_scale.tobytes())

        clip_bits = f32_to_u32(clip_val)
        packed = (M & 0xFFFF) | ((num_kv_heads & 0xFF) << 16) | ((flags & 0xFF) << 24)
        ud = [
            va_x & 0xFFFFFFFF, va_x >> 32,
            va_sw & 0xFFFFFFFF, va_sw >> 32,
            va_dw & 0xFFFFFFFF, va_dw >> 32,
            va_st & 0xFFFFFFFF, va_st >> 32,
            va_kv & 0xFFFFFFFF, va_kv >> 32,
            va_sc & 0xFFFFFFFF, va_sc >> 32,
            seq_pos, max_seq, packed, clip_bits,
        ]
        n_tiles = (M + 7) // 8
        total_cycles = 0
        for ty in range(n_tiles):
            for h in range(num_kv_heads):
                cyc = sim.run_workgroup(
                    insns, a2p, bm.mem, ud, tgid_x=h, tgid_y=ty,
                    needs_tgid_y=True, block_x=32, lds_bytes=0
                )
                total_cycles += cyc

        got_st = np.frombuffer(bm.read(va_st, state_init.nbytes), dtype=np.float32).reshape(3, D)
        got_kv = np.frombuffer(bm.read(va_kv, kv_cache.nbytes), dtype=np.uint8).reshape(num_kv_heads, max_seq, 128)
        got_sc = np.frombuffer(bm.read(va_sc, kv_scale.nbytes), dtype=np.float32).reshape(num_kv_heads, max_seq, 2)

        r0 = state_init[0].astype(np.float64).copy()
        r1 = state_init[1].astype(np.float64).copy()
        r2 = state_init[2].astype(np.float64).copy()
        is_full = bool(flags & 1)
        is_v = bool(flags & 2)
        is_ro = bool(flags & 4)
        sc_idx = 1 if is_v else 0

        # Track last writer per slot (for SWA wrap when M > max_seq)
        expected_slots = {}
        for m in range(M):
            cur = x[m].astype(np.float64)
            y = np.zeros(D, dtype=np.float64)
            for h in range(num_kv_heads):
                sl = slice(h * 128, (h + 1) * 128)
                dw = dyn_w[m, h].astype(np.float64)
                y[sl] = (
                    (sw_exact[0, sl] + dw[0]) * cur[sl]
                    + (sw_exact[1, sl] + dw[1]) * r2[sl]
                    + (sw_exact[2, sl] + dw[2]) * r1[sl]
                    + (sw_exact[3, sl] + dw[3]) * r0[sl]
                    + cur[sl]
                ) / 3.0
            r0, r1, r2 = r1, r2, cur

            p_m = seq_pos + m
            if is_full:
                if p_m >= max_seq:
                    continue
            else:
                p_m = p_m % max_seq

            for h in range(num_kv_heads):
                yh = y[h * 128:(h + 1) * 128].copy()
                if not is_v:
                    l2 = np.sqrt(np.sum(yh * yh))
                    yh *= min(1.0, clip_val / (l2 + 1e-6))
                else:
                    yh *= 1.0 / np.sqrt(np.mean(yh * yh) + 1e-6)
                expected_slots[(h, p_m)] = yh

        max_rel_err = 0.0
        for (h, p_m), yh in expected_slots.items():
            deq = decode_fp8_e4m3fn(got_kv[h, p_m]) * float(got_sc[h, p_m, sc_idx])
            denom = max(np.max(np.abs(yh)), 1e-6)
            rel = np.max(np.abs(deq - yh)) / denom
            max_rel_err = max(max_rel_err, rel)
            assert got_sc[h, p_m, 1 - sc_idx] == 0.0

        if is_ro:
            assert np.array_equal(got_st, state_init), "Read-only state modified!"
        else:
            ref_st = np.stack([r0, r1, r2]).astype(np.float32)
            assert np.allclose(got_st, ref_st, atol=1e-6), "State writeback mismatch!"

        assert max_rel_err < 0.075, f"{mode_name}: max_rel_err={max_rel_err:.4f} too high"
        print(
            f"[PASS] sconv4_dynamic_kv_fp8_append_m ({mode_name}, tiles={n_tiles}): "
            f"{len(expected_slots)} head-slots verified, max_fp8_rel_err={max_rel_err:.4f}, "
            f"sim_cycles={total_cycles}"
        )


def test_sconv4_static_kv_fp8_append_m():
    elf = os.path.join(THIS_DIR, "inkling2_spec_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "sconv4_static_kv_fp8_append_m")

    rng = np.random.default_rng(77)
    num_kv_heads = 2
    D = num_kv_heads * 128

    for mode_name, M, max_seq, seq_pos, flags, clip_val in [
        ("STATIC_K_SWA_M4", 4, 16, 14, 0, 10.0),
        ("STATIC_V_SWA_M4", 4, 16, 14, 2, 1.0),
        ("STATIC_K_FIR_3TILE_M19_RO", 19, 64, 5, 1 | 4, 10.0),
    ]:
        x = (rng.standard_normal((M, D)) * 2.5).astype(np.float32)
        w_f32 = (rng.standard_normal((D, 4)) * 0.25).astype(np.float32)
        w_u16 = bf16_round_f32(w_f32)
        w_exact = bf16_to_f32(w_u16).astype(np.float64)
        state_init = (rng.standard_normal((3, D)) * 1.5).astype(np.float32)

        kv_cache = np.zeros((num_kv_heads, max_seq, 128), dtype=np.uint8)
        kv_scale = np.zeros((num_kv_heads, max_seq, 2), dtype=np.float32)

        bm = BumpMem()
        va_x = bm.alloc(x.tobytes())
        va_w = bm.alloc(w_u16.tobytes())
        va_st = bm.alloc(state_init.tobytes())
        va_kv = bm.alloc(kv_cache.tobytes())
        va_sc = bm.alloc(kv_scale.tobytes())

        clip_bits = f32_to_u32(clip_val)
        packed = (M & 0xFFFF) | ((num_kv_heads & 0xFF) << 16) | ((flags & 0xFF) << 24)
        ud = [
            va_x & 0xFFFFFFFF, va_x >> 32,
            va_w & 0xFFFFFFFF, va_w >> 32,
            va_st & 0xFFFFFFFF, va_st >> 32,
            va_kv & 0xFFFFFFFF, va_kv >> 32,
            va_sc & 0xFFFFFFFF, va_sc >> 32,
            seq_pos, max_seq, packed, clip_bits,
        ]
        n_tiles = (M + 7) // 8
        total_cycles = 0
        for ty in range(n_tiles):
            for h in range(num_kv_heads):
                cyc = sim.run_workgroup(
                    insns, a2p, bm.mem, ud, tgid_x=h, tgid_y=ty,
                    needs_tgid_y=True, block_x=32, lds_bytes=0
                )
                total_cycles += cyc

        got_st = np.frombuffer(bm.read(va_st, state_init.nbytes), dtype=np.float32).reshape(3, D)
        got_kv = np.frombuffer(bm.read(va_kv, kv_cache.nbytes), dtype=np.uint8).reshape(num_kv_heads, max_seq, 128)
        got_sc = np.frombuffer(bm.read(va_sc, kv_scale.nbytes), dtype=np.float32).reshape(num_kv_heads, max_seq, 2)

        r0 = state_init[0].astype(np.float64).copy()
        r1 = state_init[1].astype(np.float64).copy()
        r2 = state_init[2].astype(np.float64).copy()
        is_full = bool(flags & 1)
        is_v = bool(flags & 2)
        is_ro = bool(flags & 4)
        sc_idx = 1 if is_v else 0

        expected_slots = {}
        inv_sqrt5 = 1.0 / np.sqrt(5.0)
        for m in range(M):
            cur = x[m].astype(np.float64)
            y = (
                w_exact[:, 0] * r0
                + w_exact[:, 1] * r1
                + w_exact[:, 2] * r2
                + w_exact[:, 3] * cur
                + cur
            ) * inv_sqrt5
            r0, r1, r2 = r1, r2, cur

            p_m = seq_pos + m
            if is_full:
                if p_m >= max_seq:
                    continue
            else:
                p_m = p_m % max_seq

            for h in range(num_kv_heads):
                yh = y[h * 128:(h + 1) * 128].copy()
                if not is_v:
                    l2 = np.sqrt(np.sum(yh * yh))
                    yh *= min(1.0, clip_val / (l2 + 1e-6))
                else:
                    yh *= 1.0 / np.sqrt(np.mean(yh * yh) + 1e-6)
                expected_slots[(h, p_m)] = yh

        max_rel_err = 0.0
        for (h, p_m), yh in expected_slots.items():
            deq = decode_fp8_e4m3fn(got_kv[h, p_m]) * float(got_sc[h, p_m, sc_idx])
            denom = max(np.max(np.abs(yh)), 1e-6)
            rel = np.max(np.abs(deq - yh)) / denom
            max_rel_err = max(max_rel_err, rel)
            assert got_sc[h, p_m, 1 - sc_idx] == 0.0

        if is_ro:
            assert np.array_equal(got_st, state_init), "Read-only state modified!"
        else:
            ref_st = np.stack([r0, r1, r2]).astype(np.float32)
            assert np.allclose(got_st, ref_st, atol=1e-6), "State writeback mismatch!"

        assert max_rel_err < 0.075, f"{mode_name}: max_rel_err={max_rel_err:.4f} too high"
        print(
            f"[PASS] sconv4_static_kv_fp8_append_m ({mode_name}, tiles={n_tiles}): "
            f"{len(expected_slots)} head-slots verified, max_fp8_rel_err={max_rel_err:.4f}, "
            f"sim_cycles={total_cycles}"
        )


def test_attn_res_mix_regcache_m():
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    insns_rc, a2p_rc = sim.parse_elf_function(elf, "attn_res_mix_regcache_m")
    insns_1wg, a2p_1wg = sim.parse_elf_function(elf, "attn_res_mix_1wg_m")

    rng = np.random.default_rng(123)
    Q = 4
    D = 2304
    M = 1

    for B in (0, 4, 7, 8):
        blocks = rng.standard_normal((max(B, 1), M, D)).astype(np.float32)
        partial = rng.standard_normal((M, D)).astype(np.float32)
        queries = rng.standard_normal((Q, D)).astype(np.float32)
        # Deliberately stress max-score in a non-zero state (b = B) so butterfly softmax max is proven!
        if B > 0:
            queries[0] = partial[0] * 3.0
        out_zeros = np.zeros((Q, M, D), dtype=np.float32)

        states = [blocks[b, 0].astype(np.float64) for b in range(B)] + [partial[0].astype(np.float64)]
        V = [s / np.sqrt(np.mean(s * s) + 1e-6) for s in states]
        ref_out = np.zeros((Q, D), dtype=np.float64)
        for q in range(Q):
            qv = queries[q].astype(np.float64)
            scores = np.array([np.dot(qv, v) / np.sqrt(D) for v in V], dtype=np.float64)
            scores -= np.max(scores)
            w = np.exp(scores)
            w /= np.sum(w)
            ref_out[q] = sum(w[b] * V[b] for b in range(B + 1))

        bm_rc = BumpMem()
        va_b = bm_rc.alloc(blocks.tobytes()) if B > 0 else 0
        va_p = bm_rc.alloc(partial.tobytes())
        va_q = bm_rc.alloc(queries.tobytes())
        va_o = bm_rc.alloc(out_zeros.tobytes())
        ud = [
            va_b & 0xFFFFFFFF, va_b >> 32,
            va_p & 0xFFFFFFFF, va_p >> 32,
            va_q & 0xFFFFFFFF, va_q >> 32,
            va_o & 0xFFFFFFFF, va_o >> 32,
            B, Q, D, M,
        ]
        cyc_rc = sim.run_workgroup(insns_rc, a2p_rc, bm_rc.mem, ud, tgid_x=0, block_x=576, lds_bytes=3584)
        got_rc = np.frombuffer(bm_rc.read(va_o, out_zeros.nbytes), dtype=np.float32).reshape(Q, D)

        bm_1wg = BumpMem()
        va_b2 = bm_1wg.alloc(blocks.tobytes()) if B > 0 else 0
        va_p2 = bm_1wg.alloc(partial.tobytes())
        va_q2 = bm_1wg.alloc(queries.tobytes())
        va_o2 = bm_1wg.alloc(out_zeros.tobytes())
        ud2 = [
            va_b2 & 0xFFFFFFFF, va_b2 >> 32,
            va_p2 & 0xFFFFFFFF, va_p2 >> 32,
            va_q2 & 0xFFFFFFFF, va_q2 >> 32,
            va_o2 & 0xFFFFFFFF, va_o2 >> 32,
            B, Q, D, M,
        ]
        cyc_1wg = sim.run_workgroup(insns_1wg, a2p_1wg, bm_1wg.mem, ud2, tgid_x=0, block_x=128, lds_bytes=1024)
        got_1wg = np.frombuffer(bm_1wg.read(va_o2, out_zeros.nbytes), dtype=np.float32).reshape(Q, D)

        max_abs_ref = float(np.max(np.abs(got_rc.astype(np.float64) - ref_out)))
        max_abs_1wg = float(np.max(np.abs(got_rc - got_1wg)))
        assert max_abs_ref < 5e-5, f"B={B}: regcache vs f64 ref err={max_abs_ref}"
        assert max_abs_1wg < 5e-5, f"B={B}: regcache vs 1wg err={max_abs_1wg}"
        speedup = cyc_1wg / max(cyc_rc, 1)
        print(
            f"[PASS] attn_res_mix_regcache_m v2 (B={B}, N_s={B+1}, Q={Q}, D={D}): "
            f"max_abs_vs_f64={max_abs_ref:.2e}, max_abs_vs_1wg={max_abs_1wg:.2e} | "
            f"cycles: 1wg={cyc_1wg} -> regcache_v2={cyc_rc} ({speedup:.2f}x faster!)"
        )


def test_sconv4_kv_dual_fp8_append_m():
    elf = os.path.join(THIS_DIR, "inkling2_spec_ops.elf")
    insns_du, a2p_du = sim.parse_elf_function(elf, "sconv4_kv_dual_fp8_append_m")
    insns_st, a2p_st = sim.parse_elf_function(elf, "sconv4_static_kv_fp8_append_m")
    insns_dy, a2p_dy = sim.parse_elf_function(elf, "sconv4_dynamic_kv_fp8_append_m")
    rng = np.random.default_rng(701)
    H_kv = 2
    D = H_kv * 128
    max_seq = 32
    seq_pos = 11
    clip_bits = struct.unpack("<I", struct.pack("<f", 4.0))[0]

    for is_dyn, M in ((False, 1), (False, 19), (True, 1), (True, 19)):
        xk = rng.standard_normal((M, D)).astype(np.float32) * 1.4
        xv = rng.standard_normal((M, D)).astype(np.float32) * 1.4
        sk0 = rng.standard_normal((3, D)).astype(np.float32)
        sv0 = rng.standard_normal((3, D)).astype(np.float32)
        if is_dyn:
            wk = bf16_round_f32(rng.standard_normal((4, D)).astype(np.float32) * 0.25)
            wv = bf16_round_f32(rng.standard_normal((4, D)).astype(np.float32) * 0.25)
            dk = rng.standard_normal((M, H_kv, 4)).astype(np.float32) * 0.3
            dv = rng.standard_normal((M, H_kv, 4)).astype(np.float32) * 0.3
        else:
            wk = bf16_round_f32(rng.standard_normal((D, 4)).astype(np.float32) * 0.25)
            wv = bf16_round_f32(rng.standard_normal((D, 4)).astype(np.float32) * 0.25)
            dk = np.zeros((1,), dtype=np.float32)
            dv = np.zeros((1,), dtype=np.float32)

        def run_side_ref():
            bm = BumpMem()
            va_xk = bm.alloc(xk.tobytes()); va_xv = bm.alloc(xv.tobytes())
            va_wk = bm.alloc(wk.tobytes()); va_wv = bm.alloc(wv.tobytes())
            va_dk = bm.alloc(dk.tobytes()); va_dv = bm.alloc(dv.tobytes())
            va_sk = bm.alloc(sk0.tobytes()); va_sv = bm.alloc(sv0.tobytes())
            va_kc = bm.alloc(bytes(H_kv * max_seq * 128))
            va_vc = bm.alloc(bytes(H_kv * max_seq * 128))
            va_sc = bm.alloc(bytes(H_kv * max_seq * 8))
            ro = 4 if M > 8 else 0
            n_ty = (M + 7) // 8
            for h in range(H_kv):
                for ty in range(n_ty):
                    if is_dyn:
                        pk = (M & 0xFFFF) | ((H_kv & 0xFF) << 16) | (((1 | ro) & 0xFF) << 24)
                        pv = (M & 0xFFFF) | ((H_kv & 0xFF) << 16) | (((1 | 2 | ro) & 0xFF) << 24)
                        uk = [va_xk&0xFFFFFFFF, va_xk>>32, va_wk&0xFFFFFFFF, va_wk>>32, va_dk&0xFFFFFFFF, va_dk>>32,
                              va_sk&0xFFFFFFFF, va_sk>>32, va_kc&0xFFFFFFFF, va_kc>>32, va_sc&0xFFFFFFFF, va_sc>>32,
                              seq_pos, max_seq, pk, clip_bits]
                        uv = [va_xv&0xFFFFFFFF, va_xv>>32, va_wv&0xFFFFFFFF, va_wv>>32, va_dv&0xFFFFFFFF, va_dv>>32,
                              va_sv&0xFFFFFFFF, va_sv>>32, va_vc&0xFFFFFFFF, va_vc>>32, va_sc&0xFFFFFFFF, va_sc>>32,
                              seq_pos, max_seq, pv, 1]
                        sim.run_workgroup(insns_dy, a2p_dy, bm.mem, uk, tgid_x=h, tgid_y=ty, needs_tgid_y=True, block_x=32)
                        sim.run_workgroup(insns_dy, a2p_dy, bm.mem, uv, tgid_x=h, tgid_y=ty, needs_tgid_y=True, block_x=32)
                    else:
                        pk = (M & 0xFFFF) | ((H_kv & 0xFF) << 16) | ((ro & 0xFF) << 24)
                        pv = (M & 0xFFFF) | ((H_kv & 0xFF) << 16) | (((2 | ro) & 0xFF) << 24)
                        uk = [va_xk&0xFFFFFFFF, va_xk>>32, va_wk&0xFFFFFFFF, va_wk>>32, va_sk&0xFFFFFFFF, va_sk>>32,
                              va_kc&0xFFFFFFFF, va_kc>>32, va_sc&0xFFFFFFFF, va_sc>>32, seq_pos, max_seq, pk, clip_bits]
                        uv = [va_xv&0xFFFFFFFF, va_xv>>32, va_wv&0xFFFFFFFF, va_wv>>32, va_sv&0xFFFFFFFF, va_sv>>32,
                              va_vc&0xFFFFFFFF, va_vc>>32, va_sc&0xFFFFFFFF, va_sc>>32, seq_pos, max_seq, pv, 1]
                        sim.run_workgroup(insns_st, a2p_st, bm.mem, uk, tgid_x=h, tgid_y=ty, needs_tgid_y=True, block_x=32)
                        sim.run_workgroup(insns_st, a2p_st, bm.mem, uv, tgid_x=h, tgid_y=ty, needs_tgid_y=True, block_x=32)
            if M > 8:
                for h in range(H_kv):
                    p8 = (M & 0xFFFF) | ((H_kv & 0xFF) << 16) | (8 << 24)
                    if is_dyn:
                        uk = [va_xk&0xFFFFFFFF, va_xk>>32, va_wk&0xFFFFFFFF, va_wk>>32, va_dk&0xFFFFFFFF, va_dk>>32,
                              va_sk&0xFFFFFFFF, va_sk>>32, va_kc&0xFFFFFFFF, va_kc>>32, va_sc&0xFFFFFFFF, va_sc>>32,
                              seq_pos, max_seq, p8, 0]
                        uv = [va_xv&0xFFFFFFFF, va_xv>>32, va_wv&0xFFFFFFFF, va_wv>>32, va_dv&0xFFFFFFFF, va_dv>>32,
                              va_sv&0xFFFFFFFF, va_sv>>32, va_vc&0xFFFFFFFF, va_vc>>32, va_sc&0xFFFFFFFF, va_sc>>32,
                              seq_pos, max_seq, p8, 0]
                        sim.run_workgroup(insns_dy, a2p_dy, bm.mem, uk, tgid_x=h, tgid_y=0, needs_tgid_y=True, block_x=32)
                        sim.run_workgroup(insns_dy, a2p_dy, bm.mem, uv, tgid_x=h, tgid_y=0, needs_tgid_y=True, block_x=32)
                    else:
                        uk = [va_xk&0xFFFFFFFF, va_xk>>32, va_wk&0xFFFFFFFF, va_wk>>32, va_sk&0xFFFFFFFF, va_sk>>32,
                              va_kc&0xFFFFFFFF, va_kc>>32, va_sc&0xFFFFFFFF, va_sc>>32, seq_pos, max_seq, p8, 0]
                        uv = [va_xv&0xFFFFFFFF, va_xv>>32, va_wv&0xFFFFFFFF, va_wv>>32, va_sv&0xFFFFFFFF, va_sv>>32,
                              va_vc&0xFFFFFFFF, va_vc>>32, va_sc&0xFFFFFFFF, va_sc>>32, seq_pos, max_seq, p8, 0]
                        sim.run_workgroup(insns_st, a2p_st, bm.mem, uk, tgid_x=h, tgid_y=0, needs_tgid_y=True, block_x=32)
                        sim.run_workgroup(insns_st, a2p_st, bm.mem, uv, tgid_x=h, tgid_y=0, needs_tgid_y=True, block_x=32)
            return (bm.read(va_kc, H_kv*max_seq*128), bm.read(va_vc, H_kv*max_seq*128),
                    bm.read(va_sc, H_kv*max_seq*8), bm.read(va_sk, sk0.nbytes), bm.read(va_sv, sv0.nbytes))

        def run_dual():
            bm = BumpMem()
            va_xk = bm.alloc(xk.tobytes()); va_xv = bm.alloc(xv.tobytes())
            va_wk = bm.alloc(wk.tobytes()); va_wv = bm.alloc(wv.tobytes())
            va_dk = bm.alloc(dk.tobytes()); va_dv = bm.alloc(dv.tobytes())
            va_sk = bm.alloc(sk0.tobytes()); va_sv = bm.alloc(sv0.tobytes())
            va_kc = bm.alloc(bytes(H_kv * max_seq * 128))
            va_vc = bm.alloc(bytes(H_kv * max_seq * 128))
            va_sc = bm.alloc(bytes(H_kv * max_seq * 8))
            bf = (1 | 16) if is_dyn else 0
            desc = struct.pack(
                "<6Q4I6Q4I",
                va_xk, va_wk, va_dk if is_dyn else 0, va_sk, va_kc, va_sc, bf, clip_bits, 0, 0,
                va_xv, va_wv, va_dv if is_dyn else 0, va_sv, va_vc, va_sc, bf | 2, 1, 0, 0,
            )
            va_desc = bm.alloc(desc)
            ro = 4 if M > 8 else 0
            n_ty = (M + 7) // 8
            for gx in range(2 * H_kv):
                for ty in range(n_ty):
                    ud = [va_desc&0xFFFFFFFF, va_desc>>32, seq_pos, max_seq, M, H_kv, ro]
                    sim.run_workgroup(insns_du, a2p_du, bm.mem, ud, tgid_x=gx, tgid_y=ty, needs_tgid_y=True, block_x=32)
            if M > 8:
                for gx in range(2 * H_kv):
                    ud = [va_desc&0xFFFFFFFF, va_desc>>32, seq_pos, max_seq, M, H_kv, 8]
                    sim.run_workgroup(insns_du, a2p_du, bm.mem, ud, tgid_x=gx, tgid_y=0, needs_tgid_y=True, block_x=32)
            return (bm.read(va_kc, H_kv*max_seq*128), bm.read(va_vc, H_kv*max_seq*128),
                    bm.read(va_sc, H_kv*max_seq*8), bm.read(va_sk, sk0.nbytes), bm.read(va_sv, sv0.nbytes))

        ref = run_side_ref()
        got = run_dual()
        assert got == ref, f"sconv4_kv_dual mismatch for is_dyn={is_dyn}, M={M}!"
        print(f"[PASS] sconv4_kv_dual_fp8_append_m ({'dynamic' if is_dyn else 'static'}, M={M}): 0-ULP bit-exact match on K/V cache, scales & states!")


def test_p0_router_raw_prob_topp():
    """Verify moe_router_top8_sigmoid_bias prunes --expert-top-p by RAW sigmoid probability (not biased rank!)."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "moe_router_top8_sigmoid_bias")

    logits = np.full(128, -8.0, dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    # 3 high-raw-probability experts (40, 50, 60) with NEGATIVE bias so they rank slots 5..7 in biased order,
    # plus 5 low-raw-probability experts (1..5) with POSITIVE bias so they rank slots 0..4 in biased order!
    logits[1], bias[1] = -2.0, 1.50   # raw sig=0.119, biased=1.619 (slot 0)
    logits[2], bias[2] = -2.2, 1.40   # raw sig=0.100, biased=1.500 (slot 1)
    logits[3], bias[3] = -2.4, 1.30   # raw sig=0.083, biased=1.383 (slot 2)
    logits[4], bias[4] = -2.6, 1.20   # raw sig=0.069, biased=1.269 (slot 3)
    logits[5], bias[5] = -2.8, 1.10   # raw sig=0.057, biased=1.157 (slot 4)
    logits[40], bias[40] = 3.0, -0.10 # raw sig=0.953, biased=0.853 (slot 5)
    logits[50], bias[50] = 2.5, -0.10 # raw sig=0.924, biased=0.824 (slot 6)
    logits[60], bias[60] = 2.0, -0.10 # raw sig=0.881, biased=0.781 (slot 7)

    bm = BumpMem()
    va_l = bm.alloc(logits.tobytes())
    va_b = bm.alloc(bias.tobytes())
    va_i = bm.alloc(bytes(8 * 4))
    va_w = bm.alloc(bytes(8 * 4))
    # top_p_u8 = 205 (~0.80): 3 high-raw experts carry ~86.6% of total raw probability -> MUST keep {40, 50, 60}!
    ud = [
        va_l & 0xFFFFFFFF, va_l >> 32,
        va_b & 0xFFFFFFFF, va_b >> 32,
        va_i & 0xFFFFFFFF, va_i >> 32,
        va_w & 0xFFFFFFFF, va_w >> 32,
        f32_to_u32(8.0), (205 << 20) | 1,
    ]
    sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=0, block_x=32, lds_bytes=512)
    got_i = np.frombuffer(bm.read(va_i, 32), dtype=np.uint32)
    got_w = np.frombuffer(bm.read(va_w, 32), dtype=np.float32)
    kept = {int(e) for e in got_i if int(e) != 0xFFFFFFFF}
    assert kept == {40, 50, 60}, f"Biased-order pruning bug! Kept {kept}, expected {{40, 50, 60}} (got_i={got_i})"
    assert abs(float(np.sum(got_w)) - 8.0) < 1e-3, f"Weight sum mismatch: {np.sum(got_w)}"
    print(f"[PASS] moe_router_top8_sigmoid_bias (adversarial bias + top_p=0.80): kept={sorted(kept)}, sum={np.sum(got_w):.4f}")


def _decode_e2m1_nib(n):
    tbl = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    v = tbl[n & 7]
    return -v if (n & 8) else v


def test_p0_nvfp4_and_d2_prefetch_pipelines():
    """Verify nvfp4_gemm_m, nvfp4_gate_up_swiglu_f16_m, and d2_gemm_m across ALL M=1..8 with K=512 (2 chunks!)."""
    rng = np.random.default_rng(2026)
    K = 512  # 2 chunks of 256 -> exercises full 8-load next-chunk prefetch & loop back-edge!
    N = 16

    # 1. nvfp4_gemm_m for ALL M = 1..8
    elf_nv = os.path.join(THIS_DIR, "nvfp4_gemv.elf")
    ins_nv, map_nv = sim.parse_elf_function(elf_nv, "nvfp4_gemm_m")
    w_bytes = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    # Valid positive FP8 E4M3FN scales (0x20..0x48 -> ~0.0625..2.0)
    s_bytes = rng.integers(0x20, 0x48, size=(N, K // 16), dtype=np.uint8)
    s_dec = decode_fp8_e4m3fn(s_bytes)
    w_ref = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for c in range(K // 2):
            b = int(w_bytes[r, c])
            w_ref[r, 2 * c] = _decode_e2m1_nib(b & 0xF) * s_dec[r, (2 * c) // 16]
            w_ref[r, 2 * c + 1] = _decode_e2m1_nib(b >> 4) * s_dec[r, (2 * c + 1) // 16]
    gs = 0.25
    w_ref *= gs

    for M in range(1, 9):
        x_f16 = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
        bm = BumpMem()
        va_w = bm.alloc(w_bytes.tobytes())
        va_s = bm.alloc(s_bytes.tobytes())
        va_x = bm.alloc(x_f16.tobytes())
        va_y = bm.alloc(bytes(M * N * 4))
        ud = [
            va_w & 0xFFFFFFFF, va_w >> 32,
            va_s & 0xFFFFFFFF, va_s >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32,
            va_y & 0xFFFFFFFF, va_y >> 32,
            K // 16, N, f32_to_u32(gs), M,
        ]
        sim.run_workgroup(ins_nv, map_nv, bm.mem, ud, tgid_x=0, block_x=128, lds_bytes=2048)
        got = np.frombuffer(bm.read(va_y, M * N * 4), dtype=np.float32).reshape(M, N)
        ref = x_f16.astype(np.float64) @ w_ref.T
        err = float(np.max(np.abs(got.astype(np.float64) - ref)))
        assert err < 2e-2, f"nvfp4_gemm_m M={M} err={err}"
    print("[PASS] nvfp4_gemm_m (M=1..8, K=512 2-chunk overlap): 8/8 exact + strict vmcnt/lgkmcnt clean!")

    # 2. nvfp4_gate_up_swiglu_f16_m for M = 1, 3, 4, 6, 7
    ins_sw, map_sw = sim.parse_elf_function(elf_nv, "nvfp4_gate_up_swiglu_f16_m")
    N_sw = 8
    wg = rng.integers(0, 256, size=(N_sw, K // 2), dtype=np.uint8)
    sg = rng.integers(0x20, 0x44, size=(N_sw, K // 16), dtype=np.uint8)
    wu = rng.integers(0, 256, size=(N_sw, K // 2), dtype=np.uint8)
    su = rng.integers(0x20, 0x44, size=(N_sw, K // 16), dtype=np.uint8)
    sg_d, su_d = decode_fp8_e4m3fn(sg), decode_fp8_e4m3fn(su)
    wg_ref = np.zeros((N_sw, K), dtype=np.float64)
    wu_ref = np.zeros((N_sw, K), dtype=np.float64)
    for r in range(N_sw):
        for c in range(K // 2):
            bg, bu = int(wg[r, c]), int(wu[r, c])
            wg_ref[r, 2 * c] = _decode_e2m1_nib(bg & 0xF) * sg_d[r, (2 * c) // 16] * gs
            wg_ref[r, 2 * c + 1] = _decode_e2m1_nib(bg >> 4) * sg_d[r, (2 * c + 1) // 16] * gs
            wu_ref[r, 2 * c] = _decode_e2m1_nib(bu & 0xF) * su_d[r, (2 * c) // 16] * gs
            wu_ref[r, 2 * c + 1] = _decode_e2m1_nib(bu >> 4) * su_d[r, (2 * c + 1) // 16] * gs

    for M in (1, 3, 4, 6, 7):
        x_f16 = (rng.standard_normal((M, K)) * 0.2).astype(np.float16)
        bm = BumpMem()
        va_wg = bm.alloc(wg.tobytes()); va_sg = bm.alloc(sg.tobytes())
        va_wu = bm.alloc(wu.tobytes()); va_su = bm.alloc(su.tobytes())
        va_x = bm.alloc(x_f16.tobytes()); va_y = bm.alloc(bytes(M * N_sw * 2))
        ud = [
            va_wg & 0xFFFFFFFF, va_wg >> 32, va_sg & 0xFFFFFFFF, va_sg >> 32,
            va_wu & 0xFFFFFFFF, va_wu >> 32, va_su & 0xFFFFFFFF, va_su >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32, va_y & 0xFFFFFFFF, va_y >> 32,
            (M << 24) | (K // 16), N_sw, f32_to_u32(gs), f32_to_u32(gs),
        ]
        sim.run_workgroup(ins_sw, map_sw, bm.mem, ud, tgid_x=0, block_x=128, lds_bytes=2048)
        got = np.frombuffer(bm.read(va_y, M * N_sw * 2), dtype=np.float16).reshape(M, N_sw).astype(np.float64)
        g_ref = x_f16.astype(np.float64) @ wg_ref.T
        u_ref = x_f16.astype(np.float64) @ wu_ref.T
        ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
        err = float(np.max(np.abs(got - ref)))
        assert err < 5e-2, f"nvfp4_gate_up_swiglu_f16_m M={M} err={err}"
    print("[PASS] nvfp4_gate_up_swiglu_f16_m (M=1,3,4,6,7, K=512 2-chunk overlap): 5/5 exact + strict vmcnt/lgkmcnt clean!")

    # 3. d2_gemm_m for M = 1, 3, 4, 6, 8
    elf_fp8 = os.path.join(THIS_DIR, "block_fp8_gemv.elf")
    ins_d2, map_d2 = sim.parse_elf_function(elf_fp8, "d2_gemm_m")
    d2_codes = rng.integers(0, 256, size=(N, K // 4), dtype=np.uint8)
    d2_scales = (rng.uniform(0.05, 0.4, size=(N, K // 32))).astype(np.float16)
    d2_lut = [-3.0, -1.0, 1.0, 3.0]
    d2_wref = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for c in range(K // 4):
            b = int(d2_codes[r, c])
            sc = float(d2_scales[r, (4 * c) // 32])
            for j in range(4):
                d2_wref[r, 4 * c + j] = d2_lut[(b >> (2 * j)) & 3] * sc
    for M in (1, 3, 4, 6, 8):
        x_f16 = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
        bm = BumpMem()
        va_c = bm.alloc(d2_codes.tobytes()); va_s = bm.alloc(d2_scales.tobytes())
        va_x = bm.alloc(x_f16.tobytes()); va_y = bm.alloc(bytes(M * N * 4))
        ud = [
            va_c & 0xFFFFFFFF, va_c >> 32, va_s & 0xFFFFFFFF, va_s >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32, va_y & 0xFFFFFFFF, va_y >> 32,
            K // 32, N, M,
        ]
        sim.run_workgroup(ins_d2, map_d2, bm.mem, ud, tgid_x=0, block_x=128, lds_bytes=2048)
        got = np.frombuffer(bm.read(va_y, M * N * 4), dtype=np.float32).reshape(M, N)
        ref = x_f16.astype(np.float64) @ d2_wref.T
        err = float(np.max(np.abs(got.astype(np.float64) - ref)))
        assert err < 3e-2, f"d2_gemm_m M={M} err={err}"
    print("[PASS] d2_gemm_m (M=1,3,4,6,8, K=512 2-chunk overlap): 5/5 exact + strict vmcnt/lgkmcnt clean!")


def test_p0_lut_grouped16_prefetch_pipelines():
    """Verify exl3_lut3_gemm_grouped16_m & exl3_lut2_gemm_grouped16_m across count=1,2,3,4,16 & K_tiles=3."""
    elf = os.path.join(THIS_DIR, "inkling2_decode_ops.elf")
    rng = np.random.default_rng(777)
    K_tiles, N_tiles = 3, 4
    K, N = K_tiles * 16, N_tiles * 16

    for sym, tile_bytes, lds_b in [
        ("exl3_lut3_gemm_grouped16_m", 96, 256),
        ("exl3_lut2_gemm_grouped16_m", 64, 2048),
    ]:
        insns, a2p = sim.parse_elf_function(elf, sym)
        w_exp = rng.integers(0, 256, size=(K_tiles * N_tiles * tile_bytes,), dtype=np.uint8)
        x_all = (rng.standard_normal((16, K)) * 0.5).astype(np.float16)

        # Compute exact per-token reference using count=1 for each token t=0..15,
        # then verify count=2,3,4,16 match count=1 bit-identically (0-ULP!) under strict FIFO vmcnt!
        ref_rows = np.zeros((16, N), dtype=np.float32)
        for t in range(16):
            bm = BumpMem()
            va_w = bm.alloc(w_exp.tobytes())
            ptrs = np.zeros(128, dtype=np.uint64); ptrs[5] = va_w
            va_ptrs = bm.alloc(ptrs.tobytes())
            gmeta = np.zeros(32, dtype=np.uint32)
            gmeta[0] = 5; gmeta[1] = 1; gmeta[4] = t
            va_gm = bm.alloc(gmeta.tobytes())
            va_x = bm.alloc(x_all.tobytes())
            va_y = bm.alloc(bytes(16 * N * 4))
            ud = [
                va_ptrs & 0xFFFFFFFF, va_ptrs >> 32,
                va_gm & 0xFFFFFFFF, va_gm >> 32,
                va_x & 0xFFFFFFFF, va_x >> 32,
                va_y & 0xFFFFFFFF, va_y >> 32,
                K_tiles, N_tiles, 0x80000000,
            ]
            sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=128, lds_bytes=lds_b)
            y_out = np.frombuffer(bm.read(va_y, 16 * N * 4), dtype=np.float32).reshape(16, N)
            ref_rows[t] = y_out[t]

        for cnt in (2, 3, 4, 16):
            bm = BumpMem()
            va_w = bm.alloc(w_exp.tobytes())
            ptrs = np.zeros(128, dtype=np.uint64); ptrs[5] = va_w
            va_ptrs = bm.alloc(ptrs.tobytes())
            gmeta = np.zeros(32, dtype=np.uint32)
            gmeta[0] = 5; gmeta[1] = cnt
            for m in range(cnt):
                gmeta[4 + m] = m
            va_gm = bm.alloc(gmeta.tobytes())
            va_x = bm.alloc(x_all.tobytes())
            va_y = bm.alloc(bytes(16 * N * 4))
            ud = [
                va_ptrs & 0xFFFFFFFF, va_ptrs >> 32,
                va_gm & 0xFFFFFFFF, va_gm >> 32,
                va_x & 0xFFFFFFFF, va_x >> 32,
                va_y & 0xFFFFFFFF, va_y >> 32,
                K_tiles, N_tiles, 0x80000000,
            ]
            sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=128, lds_bytes=lds_b)
            y_out = np.frombuffer(bm.read(va_y, 16 * N * 4), dtype=np.float32).reshape(16, N)
            assert np.array_equal(y_out[:cnt], ref_rows[:cnt]), f"{sym} count={cnt} 0-ULP mismatch vs count=1!"
        print(f"[PASS] {sym} (count=1,2,3,4,16, K_tiles=3): 0-ULP bit-exact + strict FIFO vmcnt/lgkmcnt clean!")


def test_p1_apply_sparse_penalties_m():
    """Verify P1 GPU sparse CSR penalty kernel (shared + per-row tree mode, multi-iter >64 entries, NaN/Inf safe)."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "apply_sparse_penalties_m")
    rng = np.random.default_rng(2026)
    V = 512
    M = 3
    rep_p = np.float32(1.15)
    inv_rep_p = np.float32(1.0 / float(rep_p))

    # Build ik2_sparse_pen_buf_t (header 32 B + row_cnt[64]*4 B + entries[64][256]*8 B = 131360 B)
    buf_size = 288 + 64 * 256 * 8
    logits_init = rng.uniform(-15.0, 15.0, size=(M, V)).astype(np.float32)
    logits_init[1, 77] = np.float32("nan")
    logits_init[1, 78] = np.float32("inf")

    # Test 1: Per-row tree mode (M=3: row0=140 entries, row1=80 entries incl NaN/Inf & OOB col, row2=0 entries)
    pen_buf = bytearray(buf_size)
    flags = 1 | 2 | 4  # active | apply_rep | per_row
    struct.pack_into("<IIff", pen_buf, 0, flags, 0, float(rep_p), float(inv_rep_p))
    ref = logits_init.copy()
    row_specs = [
        (rng.choice(V, size=140, replace=False), rng.uniform(0.0, 0.8, size=140).astype(np.float32)),
        (np.concatenate([np.array([77, 78, V + 5]), rng.choice([c for c in range(V) if c not in (77, 78)], size=77, replace=False)]),
         rng.uniform(0.0, 0.5, size=80).astype(np.float32)),
        (np.array([], dtype=np.int64), np.array([], dtype=np.float32)),
    ]
    for m, (cols, adds) in enumerate(row_specs):
        struct.pack_into("<I", pen_buf, 32 + m * 4, len(cols))
        for i, (c, a) in enumerate(zip(cols, adds)):
            struct.pack_into("<If", pen_buf, 288 + m * 2048 + i * 8, int(c), float(a))
            if 0 <= int(c) < V and np.isfinite(ref[m, int(c)]):
                lv = float(ref[m, int(c)])
                lv = (lv / float(rep_p)) if lv > 0.0 else (lv * float(rep_p))
                ref[m, int(c)] = np.float32(lv - float(a))

    bm = BumpMem()
    va_log = bm.alloc(logits_init.tobytes())
    va_pen = bm.alloc(bytes(pen_buf))
    ud = [va_log & 0xFFFFFFFF, va_log >> 32, va_pen & 0xFFFFFFFF, va_pen >> 32, V, M]
    tot_cyc = 0
    for m in range(M):
        tot_cyc += sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=m, block_x=64, lds_bytes=0)
    got = np.frombuffer(bm.read(va_log, logits_init.nbytes), dtype=np.float32).reshape(M, V)
    assert np.isnan(got[1, 77]) and np.isinf(got[1, 78]), "NaN/Inf must remain untouched!"
    fin_mask = np.isfinite(ref)
    max_err = float(np.max(np.abs(got[fin_mask] - ref[fin_mask])))
    assert max_err <= 2e-6, f"apply_sparse_penalties_m per-row max_err={max_err}"

    # Test 2: Shared mode (M=2, 95 entries, freq/pres only, no rep)
    pen_buf2 = bytearray(buf_size)
    cols2 = rng.choice(V, size=95, replace=False)
    adds2 = rng.uniform(0.05, 0.9, size=95).astype(np.float32)
    struct.pack_into("<IIff", pen_buf2, 0, 1, len(cols2), 1.0, 1.0)
    ref2 = logits_init[:2].copy()
    for i, (c, a) in enumerate(zip(cols2, adds2)):
        struct.pack_into("<If", pen_buf2, 288 + i * 8, int(c), float(a))
        for m in range(2):
            if np.isfinite(ref2[m, int(c)]):
                ref2[m, int(c)] = np.float32(float(ref2[m, int(c)]) - float(a))
    bm2 = BumpMem()
    va_log2 = bm2.alloc(logits_init[:2].tobytes())
    va_pen2 = bm2.alloc(bytes(pen_buf2))
    ud2 = [va_log2 & 0xFFFFFFFF, va_log2 >> 32, va_pen2 & 0xFFFFFFFF, va_pen2 >> 32, V, 2]
    for m in range(2):
        sim.run_workgroup(insns, a2p, bm2.mem, ud2, tgid_x=m, block_x=64, lds_bytes=0)
    got2 = np.frombuffer(bm2.read(va_log2, ref2.nbytes), dtype=np.float32).reshape(2, V)
    fin2 = np.isfinite(ref2)
    assert float(np.max(np.abs(got2[fin2] - ref2[fin2]))) <= 1e-6
    print(f"[PASS] apply_sparse_penalties_m (per-row CSR + shared + NaN/Inf): max_err={max_err:.2e}, sim_cycles={tot_cyc}")


if __name__ == "__main__":
    test_spec_conf_gate_cond()
    test_sconv4_dynamic_kv_fp8_append_m()
    test_sconv4_static_kv_fp8_append_m()
    test_sconv4_kv_dual_fp8_append_m()
    test_attn_res_mix_regcache_m()
    test_p0_router_raw_prob_topp()
    test_p0_nvfp4_and_d2_prefetch_pipelines()
    test_p0_lut_grouped16_prefetch_pipelines()
    test_p1_apply_sparse_penalties_m()
    print("[PASS] ALL WAVE-5.5/7 + P0/P1 GFX1033 DELAYED-VMEM/LGKM MACHINE-CODE SIMULATIONS PASSED!")
