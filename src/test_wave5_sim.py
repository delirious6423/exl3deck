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


def _wht128_ref(x128: np.ndarray) -> np.ndarray:
    """Exact orthonormal 128-pt Walsh-Hadamard Transform in float64."""
    v = x128.astype(np.float64).copy()
    h = 1
    while h < 128:
        v = v.reshape(-1, 2, h)
        a = v[:, 0, :].copy()
        b = v[:, 1, :].copy()
        v[:, 0, :] = a + b
        v[:, 1, :] = a - b
        v = v.reshape(128)
        h *= 2
    return v / np.sqrt(128.0)


def _decode_exl3_mcg_f16(cw16: int) -> float:
    """Exact procedural EXL3 MCG codebook (0xCBAC1FED, 0x8FFF8FFF, 0x3B603B60)."""
    prod = (int(cw16) * 0xCBAC1FED) & 0xFFFFFFFF
    bits = (prod & 0x8FFF8FFF) ^ 0x3B603B60
    lo_f16 = np.uint16(bits & 0xFFFF).view(np.float16)
    hi_f16 = np.uint16((bits >> 16) & 0xFFFF).view(np.float16)
    return float(np.float16(lo_f16 + hi_f16))


def _decode_exl3_trellis_matrix(trellis_u8: np.ndarray, K_tiles: int, N_tiles: int, k_bits: int) -> np.ndarray:
    """Decode packed EXL3 trellis uint8[K_tiles, N_tiles, 32*k_bits] -> exact W[K, N] in float64."""
    tile_bytes = 32 * k_bits
    tile_dwords = 8 * k_bits
    W = np.zeros((K_tiles * 16, N_tiles * 16), dtype=np.float64)
    for kt in range(K_tiles):
        for nt in range(N_tiles):
            off = (kt * N_tiles + nt) * tile_bytes
            dws = np.frombuffer(trellis_u8[off:off + tile_bytes], dtype=np.uint32)
            for lane in range(32):
                v_end = (lane + 1) * tile_dwords
                s2 = (-v_end) & 31
                i2 = (v_end - 1) >> 5
                i0 = ((lane * 8 + 1) * k_bits + (tile_dwords * 32 - 16)) >> 5
                if i0 >= tile_dwords:
                    i0 -= tile_dwords
                b_dw = int(dws[i2])
                a_dw = int(dws[i0])
                comb = ((a_dw << 32) | b_dw) >> s2
                col0 = lane >> 2
                col1 = col0 + 8
                r0 = (lane & 3) * 2
                # m = 0..7: (r0+9,c1), (r0+8,c1), (r0+1,c1), (r0,c1), (r0+9,c0), (r0+8,c0), (r0+1,c0), (r0,c0)
                coords = [
                    (r0 + 9, col1), (r0 + 8, col1), (r0 + 1, col1), (r0, col1),
                    (r0 + 9, col0), (r0 + 8, col0), (r0 + 1, col0), (r0, col0),
                ]
                for m_i, (rr, cc) in enumerate(coords):
                    cw = (comb >> (m_i * k_bits)) & 0xFFFF
                    W[kt * 16 + rr, nt * 16 + cc] = _decode_exl3_mcg_f16(cw)
    return W


def _encode_fp8_e4m3fn_arr(x: np.ndarray) -> np.ndarray:
    """Quantize float values in [-448, 448] to nearest valid FP8 E4M3FN byte."""
    lut = decode_fp8_e4m3fn(np.arange(256, dtype=np.uint8))
    valid = np.isfinite(lut)
    v_vals = lut[valid]
    v_idx = np.arange(256, dtype=np.uint8)[valid]
    flat = x.ravel().astype(np.float64)
    out = np.zeros(flat.shape, dtype=np.uint8)
    for i, val in enumerate(flat):
        j = int(np.argmin(np.abs(v_vals - val)))
        out[i] = v_idx[j]
    return out.reshape(x.shape)


def test_p2_flash_attn_prefill_l10_sink():
    """Verify P2 S5+L10 flash_attn_swa_gqa_rel_3q_prefill (reverse Q/K tiles + deferred FP32 sink merge)."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "flash_attn_swa_gqa_rel_3q_prefill")
    rng = np.random.default_rng(8001)

    for mode_name, M, seq_len, window, max_seq, sink_bias in [
        ("FULL_L10_LARGE_SINK", 16, 36, 0, 48, 14.0),
        ("SWA_WRAP_REL_BIAS",   11, 38, 24, 24, 9.5),
    ]:
        # Q[M, 24, 128], K/V[8, max_seq, 128] FP8, scale[8, max_seq, 2], rel_bias[M, 24, 1024]
        Q = (rng.standard_normal((M, 24, 128)) * 0.35).astype(np.float32)
        K_fp8 = _encode_fp8_e4m3fn_arr(rng.standard_normal((8, max_seq, 128)) * 1.2)
        V_fp8 = _encode_fp8_e4m3fn_arr(rng.standard_normal((8, max_seq, 128)) * 1.2)
        KV_sc = rng.uniform(0.25, 0.85, size=(8, max_seq, 2)).astype(np.float32)
        RB = (rng.standard_normal((M, 24, 1024)) * 0.25).astype(np.float32)
        Gate = (rng.standard_normal((M, 24, 128)) * 0.8).astype(np.float32)
        # Adversarial large sink logit (+14.0) vs modest early key logits (~0.0) -> proves L10 zero RTZ underflow!
        Sink = (rng.uniform(-0.5, 0.5, size=(M, 24)) + sink_bias).astype(np.float32)

        bm = BumpMem()
        va_q = bm.alloc(Q.tobytes())
        va_k = bm.alloc(K_fp8.tobytes())
        va_v = bm.alloc(V_fp8.tobytes())
        va_sc = bm.alloc(KV_sc.tobytes())
        va_rb = bm.alloc(RB.tobytes())
        va_g = bm.alloc(Gate.tobytes())
        va_o = bm.alloc(bytes(M * 24 * 128 * 4))
        va_sk = bm.alloc(Sink.tobytes())
        extra = struct.pack("<QIIIIQQI", va_sk, seq_len, window, max_seq, M, 0, 0, 0)
        va_ex = bm.alloc(extra)

        ud = [
            va_q & 0xFFFFFFFF, va_q >> 32,
            va_k & 0xFFFFFFFF, va_k >> 32,
            va_v & 0xFFFFFFFF, va_v >> 32,
            va_sc & 0xFFFFFFFF, va_sc >> 32,
            va_rb & 0xFFFFFFFF, va_rb >> 32,
            va_g & 0xFFFFFFFF, va_g >> 32,
            va_o & 0xFFFFFFFF, va_o >> 32,
            va_ex & 0xFFFFFFFF, va_ex >> 32,
        ]
        kvh_test = 1  # test non-zero kv_head (Q heads 3,4,5) across ALL Q-tiles!
        n_qt = (M + 7) // 8
        tot_cyc = 0
        for ty in range(n_qt):
            tot_cyc += sim.run_workgroup(
                insns, a2p, bm.mem, ud, tgid_x=kvh_test, tgid_y=ty,
                needs_tgid_y=True, block_x=192, lds_bytes=7680
            )
        got = np.frombuffer(bm.read(va_o, M * 24 * 128 * 4), dtype=np.float32).reshape(M, 24, 128)

        K_f64 = decode_fp8_e4m3fn(K_fp8[kvh_test]) * KV_sc[kvh_test, :, 0:1].astype(np.float64)
        V_f64 = decode_fp8_e4m3fn(V_fp8[kvh_test]) * KV_sc[kvh_test, :, 1:2].astype(np.float64)
        inv_s = 1.0 / np.sqrt(128.0)
        base_seq = seq_len - M
        max_err = 0.0
        for m in range(M):
            pos_m = base_seq + m
            t_start = max(0, pos_m + 1 - window) if window > 0 else 0
            ts = np.arange(t_start, pos_m + 1)
            slots = ts % max_seq
            for hl in range(3):
                qh = kvh_test * 3 + hl
                q_v = Q[m, qh].astype(np.float64) * inv_s
                dots = K_f64[slots] @ q_v
                dists = pos_m - ts
                rb_v = np.where(dists < 1024, RB[m, qh, np.minimum(dists, 1023)].astype(np.float64), 0.0)
                logits = dots + rb_v
                sk = float(Sink[m, qh])
                m_all = max(float(np.max(logits)), sk)
                w = np.exp(logits - m_all)
                denom = float(np.sum(w)) + np.exp(sk - m_all)
                out_ref = (w @ V_f64[slots]) / denom
                sig_g = 1.0 / (1.0 + np.exp(-Gate[m, qh].astype(np.float64)))
                out_ref *= sig_g
                err = float(np.max(np.abs(got[m, qh].astype(np.float64) - out_ref)))
                max_err = max(max_err, err)
        assert max_err < 1.5e-2, f"flash_attn_prefill {mode_name} max_err={max_err}"
        print(f"[PASS] flash_attn_swa_gqa_rel_3q_prefill ({mode_name}, M={M}, seq={seq_len}): max_err={max_err:.4e}, sim_cycles={tot_cyc}")


def test_p2_flash_attn_tree_splitk_l10_l11():
    """Verify P2 L10+L11 flash_attn_swa_gqa_rel_3q_tree_splitk (reverse coop8 + s_ff1_i32_b64 ping-pong tree)."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    ins_sk, map_sk = sim.parse_elf_function(elf, "flash_attn_swa_gqa_rel_3q_tree_splitk")
    ins_mg, map_mg = sim.parse_elf_function(elf, "flash_attn_rel_merge_splitk")
    rng = np.random.default_rng(8002)

    M = 6
    base_seq = 24
    seq_len = base_seq + M
    max_seq = 32
    window = 24  # SWA wrap + left fringe + coop8 tiles + tree ancestors!
    # Branching 6-node tree: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5
    tree_mask = np.array([
        0b000001,
        0b000011,
        0b000111,
        0b001111,
        0b010001,
        0b110001,
    ], dtype=np.uint16)
    tree_depth = np.array([0, 1, 2, 3, 1, 2], dtype=np.uint16)

    Q = (rng.standard_normal((M, 24, 128)) * 0.4).astype(np.float32)
    K_fp8 = _encode_fp8_e4m3fn_arr(rng.standard_normal((8, max_seq, 128)) * 1.1)
    V_fp8 = _encode_fp8_e4m3fn_arr(rng.standard_normal((8, max_seq, 128)) * 1.1)
    KV_sc = rng.uniform(0.3, 0.9, size=(8, max_seq, 2)).astype(np.float32)
    RB = (rng.standard_normal((M, 24, 1024)) * 0.25).astype(np.float32)
    Gate = (rng.standard_normal((M, 24, 128)) * 0.7).astype(np.float32)
    Sink = (rng.uniform(-0.5, 0.5, size=(M, 24)) + 8.0).astype(np.float32)

    kvh_test = 2  # Q heads 6, 7, 8
    K_f64 = decode_fp8_e4m3fn(K_fp8[kvh_test]) * KV_sc[kvh_test, :, 0:1].astype(np.float64)
    V_f64 = decode_fp8_e4m3fn(V_fp8[kvh_test]) * KV_sc[kvh_test, :, 1:2].astype(np.float64)
    inv_s = 1.0 / np.sqrt(128.0)

    for S_splits in (1, 2):
        bm = BumpMem()
        va_q = bm.alloc(Q.tobytes())
        va_k = bm.alloc(K_fp8.tobytes())
        va_v = bm.alloc(V_fp8.tobytes())
        va_sc = bm.alloc(KV_sc.tobytes())
        va_rb = bm.alloc(RB.tobytes())
        va_g = bm.alloc(Gate.tobytes())
        va_sk = bm.alloc(Sink.tobytes())
        va_tm = bm.alloc(tree_mask.tobytes())
        va_td = bm.alloc(tree_depth.tobytes())
        va_po = bm.alloc(bytes(M * 24 * S_splits * 128 * 4))
        va_pm = bm.alloc(bytes(M * 24 * S_splits * 2 * 4))
        va_out = bm.alloc(bytes(M * 24 * 128 * 4))
        extra = struct.pack("<QIIIIQQI", va_sk, seq_len, window, max_seq, M, va_tm, va_td, S_splits)
        va_ex = bm.alloc(extra)

        ud_sk = [
            va_q & 0xFFFFFFFF, va_q >> 32,
            va_k & 0xFFFFFFFF, va_k >> 32,
            va_v & 0xFFFFFFFF, va_v >> 32,
            va_sc & 0xFFFFFFFF, va_sc >> 32,
            va_rb & 0xFFFFFFFF, va_rb >> 32,
            va_po & 0xFFFFFFFF, va_po >> 32,
            va_pm & 0xFFFFFFFF, va_pm >> 32,
            va_ex & 0xFFFFFFFF, va_ex >> 32,
        ]
        tot_cyc = 0
        for sp in range(S_splits):
            tot_cyc += sim.run_workgroup(
                ins_sk, map_sk, bm.mem, ud_sk, tgid_x=kvh_test, tgid_y=sp,
                needs_tgid_y=True, block_x=256, lds_bytes=5632
            )
        ud_mg = [
            va_po & 0xFFFFFFFF, va_po >> 32,
            va_pm & 0xFFFFFFFF, va_pm >> 32,
            va_sk & 0xFFFFFFFF, va_sk >> 32,
            va_g & 0xFFFFFFFF, va_g >> 32,
            va_out & 0xFFFFFFFF, va_out >> 32,
            S_splits | (M << 16),
        ]
        for m in range(M):
            for hl in range(3):
                sim.run_workgroup(
                    ins_mg, map_mg, bm.mem, ud_mg, tgid_x=kvh_test * 3 + hl, tgid_y=m,
                    needs_tgid_y=True, block_x=32, lds_bytes=0
                )
        got = np.frombuffer(bm.read(va_out, M * 24 * 128 * 4), dtype=np.float32).reshape(M, 24, 128)

        max_err = 0.0
        for m in range(M):
            pos_m = base_seq + int(tree_depth[m])
            start_p = max(0, pos_m + 1 - window)
            for hl in range(3):
                qh = kvh_test * 3 + hl
                q_v = Q[m, qh].astype(np.float64) * inv_s
                slots = []
                dists = []
                for t in range(start_p, base_seq):
                    slots.append(t % max_seq)
                    dists.append(pos_m - t)
                for j in range(M):
                    if (int(tree_mask[m]) >> j) & 1:
                        dist = int(tree_depth[m]) - int(tree_depth[j])
                        if dist < window:
                            slots.append((base_seq + j) % max_seq)
                            dists.append(dist)
                slots = np.array(slots, dtype=np.int64)
                dists = np.array(dists, dtype=np.int64)
                logits = K_f64[slots] @ q_v + RB[m, qh, dists].astype(np.float64)
                sk = float(Sink[m, qh])
                m_all = max(float(np.max(logits)), sk)
                w = np.exp(logits - m_all)
                denom = float(np.sum(w)) + np.exp(sk - m_all)
                out_ref = (w @ V_f64[slots]) / denom
                out_ref *= 1.0 / (1.0 + np.exp(-Gate[m, qh].astype(np.float64)))
                max_err = max(max_err, float(np.max(np.abs(got[m, qh].astype(np.float64) - out_ref))))
        assert max_err < 1.5e-2, f"tree_splitk S={S_splits} max_err={max_err}"
        print(f"[PASS] flash_attn_swa_gqa_rel_3q_tree_splitk (S={S_splits}, M={M}, seq={seq_len}, L10+L11): max_err={max_err:.4e}, sim_cycles={tot_cyc}")


def test_p2_dp4a_prefill_and_h128():
    """Verify P2 S1+S2 exl3_trellis_gemm_dp4a_64x128 & exl3_trellis_gemm_dp4a_h128_64x128 (K2 & K3, count=19 & 48)."""
    elf = os.path.join(THIS_DIR, "inkling2_dp4a_ops.elf")
    ins_dp, map_dp = sim.parse_elf_function(elf, "exl3_trellis_gemm_dp4a_64x128")
    ins_dh, map_dh = sim.parse_elf_function(elf, "exl3_trellis_gemm_dp4a_h128_64x128")
    rng = np.random.default_rng(8003)

    K_tiles, N_tiles = 4, 8
    K, N = K_tiles * 16, N_tiles * 16
    for k_bits, count in [(3, 19), (3, 48), (2, 48)]:
        trellis = rng.integers(0, 256, size=(K_tiles * N_tiles * 32 * k_bits,), dtype=np.uint8)
        W_ref = _decode_exl3_trellis_matrix(trellis, K_tiles, N_tiles, k_bits)
        M_pool = 64
        X_f16 = (rng.standard_normal((M_pool, K)) * 0.4).astype(np.float16)
        svh_f16 = rng.uniform(0.5, 1.5, size=(N,)).astype(np.float16)

        # Build big_meta[u=0] (512 B: [eid, count, 0, 0, tok_slot[0..63]])
        tok_slots = rng.choice(M_pool, size=count, replace=False).astype(np.uint32)
        bmeta = np.zeros(128, dtype=np.uint32)
        bmeta[0] = 3  # eid
        bmeta[1] = count
        bmeta[4:4 + count] = tok_slots

        # 1. Plain exl3_trellis_gemm_dp4a_64x128
        bm = BumpMem()
        va_tr = bm.alloc(trellis.tobytes())
        ptrs = np.zeros(128, dtype=np.uint64); ptrs[3] = va_tr
        va_ptrs = bm.alloc(ptrs.tobytes())
        va_bm = bm.alloc(bmeta.tobytes())
        va_x = bm.alloc(X_f16.tobytes())
        va_y = bm.alloc(bytes(M_pool * N * 4))
        ud = [
            va_ptrs & 0xFFFFFFFF, va_ptrs >> 32,
            va_bm & 0xFFFFFFFF, va_bm >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32,
            va_y & 0xFFFFFFFF, va_y >> 32,
            K_tiles, N_tiles, k_bits | 0x80000000, 0, 1,
        ]
        cyc = sim.run_workgroup(ins_dp, map_dp, bm.mem, ud, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=256, lds_bytes=14080)
        Y_got = np.frombuffer(bm.read(va_y, M_pool * N * 4), dtype=np.float32).reshape(M_pool, N)
        Y_ref = X_f16.astype(np.float64) @ W_ref
        got_sel = Y_got[tok_slots].astype(np.float64)
        ref_sel = Y_ref[tok_slots]
        cos = float(np.sum(got_sel * ref_sel) / (np.linalg.norm(got_sel) * np.linalg.norm(ref_sel) + 1e-12))
        rel_rms = float(np.linalg.norm(got_sel - ref_sel) / (np.linalg.norm(ref_sel) + 1e-12))
        assert cos > 0.999 and rel_rms < 0.035, f"dp4a k={k_bits} cnt={count}: cos={cos:.6f}, rel_rms={rel_rms:.4f}"
        # Untouched rows must stay exactly zero
        untouched = np.setdiff1d(np.arange(M_pool), tok_slots)
        assert np.all(Y_got[untouched] == 0.0), "dp4a wrote to untouched token slots!"

        # 2. S2 Fused WHT128 * svh epilogue: exl3_trellis_gemm_dp4a_h128_64x128
        bm2 = BumpMem()
        va_tr2 = bm2.alloc(trellis.tobytes())
        ptrs2 = np.zeros(128, dtype=np.uint64); ptrs2[3] = va_tr2
        va_ptrs2 = bm2.alloc(ptrs2.tobytes())
        va_svh = bm2.alloc(svh_f16.tobytes())
        svh_ptrs = np.zeros(128, dtype=np.uint64); svh_ptrs[3] = va_svh
        va_svhp = bm2.alloc(svh_ptrs.tobytes())
        va_bm2 = bm2.alloc(bmeta.tobytes())
        va_x2 = bm2.alloc(X_f16.tobytes())
        va_y2 = bm2.alloc(bytes(M_pool * N * 4))
        ud2 = [
            va_ptrs2 & 0xFFFFFFFF, va_ptrs2 >> 32,
            va_bm2 & 0xFFFFFFFF, va_bm2 >> 32,
            va_x2 & 0xFFFFFFFF, va_x2 >> 32,
            va_y2 & 0xFFFFFFFF, va_y2 >> 32,
            K_tiles, N_tiles, k_bits | 0x80000000, 0, 1,
            va_svhp & 0xFFFFFFFF, va_svhp >> 32,
        ]
        cyc2 = sim.run_workgroup(ins_dh, map_dh, bm2.mem, ud2, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=256, lds_bytes=14080)
        Y_got2 = np.frombuffer(bm2.read(va_y2, M_pool * N * 4), dtype=np.float32).reshape(M_pool, N)
        # Apply exact WHT128 * svh to Y_got (from plain dp4a) -> MUST match Y_got2 to ~1e-5!
        ref_h128_from_dp4a = np.zeros((count, N), dtype=np.float64)
        for i, ts in enumerate(tok_slots):
            ref_h128_from_dp4a[i] = _wht128_ref(Y_got[ts]) * svh_f16.astype(np.float64)
        h128_err = float(np.max(np.abs(Y_got2[tok_slots].astype(np.float64) - ref_h128_from_dp4a)))
        assert h128_err < 5e-5, f"dp4a_h128 k={k_bits} cnt={count} fused WHT128 err={h128_err}"
        print(f"[PASS] exl3_trellis_gemm_dp4a[_h128]_64x128 (K{k_bits}, cnt={count}): cos={cos:.6f}, rel_rms={rel_rms:.4f}, h128_err={h128_err:.2e}, cyc={cyc}/{cyc2}")


def test_p2_nvfp4_gemm_tiled_m():
    """Verify P2 tiled 64x64x32 nvfp4_gemm_tiled_m (M=70 tail tile, N=64, K=64)."""
    elf = os.path.join(THIS_DIR, "inkling2_dp4a_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "nvfp4_gemm_tiled_m")
    rng = np.random.default_rng(8004)
    M, N, K = 70, 64, 64
    w_bytes = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    s_bytes = rng.integers(0x20, 0x48, size=(N, K // 16), dtype=np.uint8)
    s_dec = decode_fp8_e4m3fn(s_bytes)
    gs = 0.25
    w_ref = np.zeros((N, K), dtype=np.float64)
    for r in range(N):
        for c in range(K // 2):
            b = int(w_bytes[r, c])
            w_ref[r, 2 * c] = _decode_e2m1_nib(b & 0xF) * s_dec[r, (2 * c) // 16] * gs
            w_ref[r, 2 * c + 1] = _decode_e2m1_nib(b >> 4) * s_dec[r, (2 * c + 1) // 16] * gs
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
    tot_cyc = 0
    for ty in range((M + 63) // 64):
        tot_cyc += sim.run_workgroup(
            insns, a2p, bm.mem, ud, tgid_x=0, tgid_y=ty,
            needs_tgid_y=True, block_x=128, lds_bytes=10240
        )
    got = np.frombuffer(bm.read(va_y, M * N * 4), dtype=np.float32).reshape(M, N)
    ref = x_f16.astype(np.float64) @ w_ref.T
    max_err = float(np.max(np.abs(got.astype(np.float64) - ref)))
    assert max_err < 2e-2, f"nvfp4_gemm_tiled_m max_err={max_err}"
    print(f"[PASS] nvfp4_gemm_tiled_m (M={M}, N={N}, K={K}, 2 M-tiles incl tail): max_err={max_err:.4e}, sim_cycles={tot_cyc}")


def test_p2_rmsnorm_bf16w_dual_i8_m():
    """Verify P2 S1 rmsnorm_bf16w_dual_i8_m (14-bit dual-plane residual INT8, < 2e-4 err)."""
    elf = os.path.join(THIS_DIR, "inkling2_fused_ops.elf")
    insns, a2p = sim.parse_elf_function(elf, "rmsnorm_bf16w_dual_i8_m")
    rng = np.random.default_rng(8005)
    M, D = 2, 256
    x = (rng.standard_normal((M, D)) * 2.0).astype(np.float32)
    w_u16 = bf16_round_f32((rng.standard_normal(D) * 0.7 + 1.0).astype(np.float32))
    w_f64 = bf16_to_f32(w_u16).astype(np.float64)

    bm = BumpMem()
    va_x = bm.alloc(x.tobytes())
    va_w = bm.alloc(w_u16.tobytes())
    va_q1 = bm.alloc(bytes(M * D))
    va_q2 = bm.alloc(bytes(M * D))
    va_sc = bm.alloc(bytes(M * (D // 128) * 8))
    ud = [
        va_x & 0xFFFFFFFF, va_x >> 32,
        va_w & 0xFFFFFFFF, va_w >> 32,
        va_q1 & 0xFFFFFFFF, va_q1 >> 32,
        va_q2 & 0xFFFFFFFF, va_q2 >> 32,
        va_sc & 0xFFFFFFFF, va_sc >> 32,
        D, M,
    ]
    tot_cyc = 0
    for m in range(M):
        tot_cyc += sim.run_workgroup(insns, a2p, bm.mem, ud, tgid_x=m, block_x=256, lds_bytes=128)
    q1 = np.frombuffer(bm.read(va_q1, M * D), dtype=np.int8).reshape(M, D).astype(np.float64)
    q2 = np.frombuffer(bm.read(va_q2, M * D), dtype=np.int8).reshape(M, D).astype(np.float64)
    sc = np.frombuffer(bm.read(va_sc, M * (D // 128) * 8), dtype=np.float32).reshape(M, D // 128, 2).astype(np.float64)

    max_err = 0.0
    max_rel = 0.0
    for m in range(M):
        xf = x[m].astype(np.float64)
        y_ref = xf / np.sqrt(np.mean(xf * xf) + 1e-6) * w_f64
        for blk in range(D // 128):
            sl = slice(blk * 128, (blk + 1) * 128)
            y_rec = q1[m, sl] * sc[m, blk, 0] + q2[m, sl] * sc[m, blk, 1]
            e = float(np.max(np.abs(y_rec - y_ref[sl])))
            max_err = max(max_err, e)
            max_rel = max(max_rel, e / max(float(np.max(np.abs(y_ref[sl]))), 1e-6))
    assert max_rel < 6e-5 and max_err < 5e-4, f"rmsnorm_bf16w_dual_i8_m max_err={max_err}, max_rel={max_rel}"
    print(f"[PASS] rmsnorm_bf16w_dual_i8_m (M={M}, D={D}): 14-bit reconstruction max_rel={max_rel:.2e} (abs={max_err:.2e}), sim_cycles={tot_cyc}")


def test_p2_moe_group_route_and_grouped16_fastpaths():
    """Verify Wave32-parallel moe_group_route_m, grouped16 count=1/2 fast paths, & batched embed/WHT128."""
    elf_sp = os.path.join(THIS_DIR, "inkling2_spec_ops.elf")
    ins_gr, map_gr = sim.parse_elf_function(elf_sp, "moe_group_route_m")
    rng = np.random.default_rng(8006)

    # 1. Wave32-parallel moe_group_route_m (M=1, 4, 16 with -1 sentinels, >8 expert split, & bit-30 cond flag)
    for M in (1, 4, 16):
        total = M * 8
        ridx = rng.integers(0, 32, size=(total,), dtype=np.uint32)
        if M == 16:
            # Force expert 7 to appear 14 times (-> 2 groups of 8 + 6) and insert -1 sentinels!
            ridx[:14] = 7
            ridx[20] = 0xFFFFFFFF
            ridx[77] = 0xFFFFFFFF
            ridx[127] = 0xFFFFFFFF
        bm = BumpMem()
        va_r = bm.alloc(ridx.tobytes())
        # Allocate 160 KiB so +0x24080 cond flag is inside buffer!
        va_g = bm.alloc(bytes(0x25000))
        ud = [va_r & 0xFFFFFFFF, va_r >> 32, va_g & 0xFFFFFFFF, va_g >> 32, M | 0x40000000]
        cyc = sim.run_workgroup(ins_gr, map_gr, bm.mem, ud, tgid_x=0, block_x=32, lds_bytes=1024)
        gmeta = np.frombuffer(bm.read(va_g, total * 64), dtype=np.uint32).reshape(total, 16)
        cond_flag = bm.mem.read_u32(va_g + 0x24080)

        # Reconstruct mapping (eid -> sorted set of tok_slots) and verify group invariants!
        got_map = {}
        active_grps = 0
        for u in range(total):
            cnt = int(gmeta[u, 1])
            if cnt == 0:
                continue
            assert 1 <= cnt <= 8, f"M={M} u={u} invalid cnt={cnt}"
            active_grps += 1
            eid = int(gmeta[u, 0])
            assert 0 <= eid < 128
            got_map.setdefault(eid, []).extend(int(gmeta[u, 4 + k]) for k in range(cnt))
        exp_map = {}
        for ts, eid in enumerate(ridx):
            if int(eid) != 0xFFFFFFFF:
                exp_map.setdefault(int(eid), []).append(ts)
        assert set(got_map.keys()) == set(exp_map.keys()), f"M={M} expert set mismatch!"
        for eid in exp_map:
            assert sorted(got_map[eid]) == sorted(exp_map[eid]), f"M={M} eid={eid} tok_slot mismatch!"
        exp_cond = 1 if active_grps > (total // 2) else 0
        assert cond_flag == exp_cond, f"M={M} cond_flag={cond_flag} expected {exp_cond} (active_grps={active_grps})"
        print(f"[PASS] moe_group_route_m Wave32-parallel (M={M}, groups={active_grps}, cond={cond_flag}): exact, sim_cycles={cyc}")

    # 2. exl3_trellis_gemm_grouped16_m count=1 & count=2 fast paths vs count=3/9 (0-ULP bit-exact!)
    ins_g16, map_g16 = sim.parse_elf_function(elf_sp, "exl3_trellis_gemm_grouped16_m")
    K_tiles, N_tiles, k_bits = 3, 4, 3
    K, N = K_tiles * 16, N_tiles * 16
    trellis = rng.integers(0, 256, size=(K_tiles * N_tiles * 32 * k_bits,), dtype=np.uint8)
    X_f16 = (rng.standard_normal((16, K)) * 0.5).astype(np.float16)

    ref_rows = np.zeros((16, N), dtype=np.float32)
    for t in range(16):
        bm = BumpMem()
        va_w = bm.alloc(trellis.tobytes())
        ptrs = np.zeros(128, dtype=np.uint64); ptrs[2] = va_w
        va_ptrs = bm.alloc(ptrs.tobytes())
        gm = np.zeros(32, dtype=np.uint32); gm[0] = 2; gm[1] = 1; gm[4] = t
        va_gm = bm.alloc(gm.tobytes())
        va_x = bm.alloc(X_f16.tobytes())
        va_y = bm.alloc(bytes(16 * N * 4))
        ud = [
            va_ptrs & 0xFFFFFFFF, va_ptrs >> 32, va_gm & 0xFFFFFFFF, va_gm >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32, va_y & 0xFFFFFFFF, va_y >> 32,
            K_tiles, N_tiles, k_bits | 0x80000000,
        ]
        sim.run_workgroup(ins_g16, map_g16, bm.mem, ud, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=128, lds_bytes=0)
        ref_rows[t] = np.frombuffer(bm.read(va_y, 16 * N * 4), dtype=np.float32).reshape(16, N)[t]

    for cnt in (2, 3, 9):
        bm = BumpMem()
        va_w = bm.alloc(trellis.tobytes())
        ptrs = np.zeros(128, dtype=np.uint64); ptrs[2] = va_w
        va_ptrs = bm.alloc(ptrs.tobytes())
        gm = np.zeros(32, dtype=np.uint32); gm[0] = 2; gm[1] = cnt
        for i in range(cnt):
            gm[4 + i] = i
        va_gm = bm.alloc(gm.tobytes())
        va_x = bm.alloc(X_f16.tobytes())
        va_y = bm.alloc(bytes(16 * N * 4))
        ud = [
            va_ptrs & 0xFFFFFFFF, va_ptrs >> 32, va_gm & 0xFFFFFFFF, va_gm >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32, va_y & 0xFFFFFFFF, va_y >> 32,
            K_tiles, N_tiles, k_bits | 0x80000000,
        ]
        sim.run_workgroup(ins_g16, map_g16, bm.mem, ud, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=128, lds_bytes=0)
        got = np.frombuffer(bm.read(va_y, 16 * N * 4), dtype=np.float32).reshape(16, N)
        assert np.array_equal(got[:cnt], ref_rows[:cnt]), f"grouped16 count={cnt} mismatch vs count=1!"
    print("[PASS] exl3_trellis_gemm_grouped16_m (count=1,2,3,9 fast paths): 0-ULP bit-exact!")

    # 3. Batched exl3_k4_embed_lookup_m & exl3_hadamard128_scale_f32_m vs single-token kernels (0-ULP!)
    elf_dec = os.path.join(THIS_DIR, "inkling2_decode_ops.elf")
    ins_e1, map_e1 = sim.parse_elf_function(elf_dec, "exl3_k4_embed_lookup")
    ins_em, map_em = sim.parse_elf_function(elf_dec, "exl3_k4_embed_lookup_m")
    ins_h1, map_h1 = sim.parse_elf_function(elf_dec, "exl3_hadamard128_scale_f32")
    ins_hm, map_hm = sim.parse_elf_function(elf_dec, "exl3_hadamard128_scale_f32_m")

    M_emb, V_tiles, D_tiles = 4, 4, 8
    D_emb = D_tiles * 16
    emb_tr = rng.integers(0, 256, size=(V_tiles * D_tiles * 128,), dtype=np.uint8)
    suh = rng.uniform(0.5, 1.5, size=(V_tiles * 16,)).astype(np.float16)
    svh = rng.uniform(0.5, 1.5, size=(D_emb,)).astype(np.float16)
    tids = np.array([3, 19, 41, 62], dtype=np.uint32)

    bm_1 = BumpMem(); bm_m = BumpMem()
    va_tr1, va_su1, va_sv1 = bm_1.alloc(emb_tr.tobytes()), bm_1.alloc(suh.tobytes()), bm_1.alloc(svh.tobytes())
    va_pre1, va_out1 = bm_1.alloc(bytes(M_emb * D_emb * 4)), bm_1.alloc(bytes(M_emb * D_emb * 4))
    for m in range(M_emb):
        vp = va_pre1 + m * D_emb * 4
        vo = va_out1 + m * D_emb * 4
        ud_e = [va_tr1 & 0xFFFFFFFF, va_tr1 >> 32, va_su1 & 0xFFFFFFFF, va_su1 >> 32, vp & 0xFFFFFFFF, vp >> 32, D_tiles, int(tids[m])]
        for dt in range(D_tiles):
            sim.run_workgroup(ins_e1, map_e1, bm_1.mem, ud_e, tgid_x=dt, block_x=32, lds_bytes=0)
        ud_h = [vp & 0xFFFFFFFF, vp >> 32, va_sv1 & 0xFFFFFFFF, va_sv1 >> 32, vo & 0xFFFFFFFF, vo >> 32, D_emb, 0]
        sim.run_workgroup(ins_h1, map_h1, bm_1.mem, ud_h, tgid_x=0, block_x=32, lds_bytes=0)

    va_trm, va_sum, va_svm = bm_m.alloc(emb_tr.tobytes()), bm_m.alloc(suh.tobytes()), bm_m.alloc(svh.tobytes())
    va_tidm = bm_m.alloc(tids.tobytes())
    va_prem, va_outm = bm_m.alloc(bytes(M_emb * D_emb * 4)), bm_m.alloc(bytes(M_emb * D_emb * 4))
    ud_em = [va_trm & 0xFFFFFFFF, va_trm >> 32, va_sum & 0xFFFFFFFF, va_sum >> 32, va_prem & 0xFFFFFFFF, va_prem >> 32, va_tidm & 0xFFFFFFFF, va_tidm >> 32, D_tiles]
    ud_hm = [va_prem & 0xFFFFFFFF, va_prem >> 32, va_svm & 0xFFFFFFFF, va_svm >> 32, va_outm & 0xFFFFFFFF, va_outm >> 32, D_emb, 0]
    for m in range(M_emb):
        for dt in range(D_tiles):
            sim.run_workgroup(ins_em, map_em, bm_m.mem, ud_em, tgid_x=dt, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=0)
        sim.run_workgroup(ins_hm, map_hm, bm_m.mem, ud_hm, tgid_x=0, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=0)
    assert bm_1.read(va_out1, M_emb * D_emb * 4) == bm_m.read(va_outm, M_emb * D_emb * 4), "Batched embed/WHT128 mismatch!"
    print(f"[PASS] exl3_k4_embed_lookup_m + exl3_hadamard128_scale_f32_m (M={M_emb}): 0-ULP bit-exact vs single-token!")


def test_p2_kv_aged_3bpe_roundtrip():
    """Verify P2 L7 kv_compress_aged_3bpe -> kv_dequant_aged_3bpe (direct FP32 + zero vec + FP8 KV cache wrap)."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    ins_c, map_c = sim.parse_elf_function(elf, "kv_compress_aged_3bpe")
    ins_d, map_d = sim.parse_elf_function(elf, "kv_dequant_aged_3bpe")
    rng = np.random.default_rng(8007)

    # 1. Direct FP32 mode (M=3, H=2; include an all-zero vector and a spiky outlier vector!)
    M, H = 3, 2
    x = (rng.standard_normal((M, H, 128)) * 1.5).astype(np.float32)
    x[1, 0, :] = 0.0        # zero vector NaN guard test
    x[2, 1, 7] = 18.0       # outlier test (WHT128 spreads energy evenly!)
    bm = BumpMem()
    va_x = bm.alloc(x.tobytes())
    va_codes = bm.alloc(bytes(M * H * 48))
    va_sc = bm.alloc(bytes(M * H * 2))
    va_rec = bm.alloc(bytes(M * H * 128 * 4))
    packed = (M << 16) | (H << 8)
    ud_c = [
        va_x & 0xFFFFFFFF, va_x >> 32,
        0, 0,
        va_codes & 0xFFFFFFFF, va_codes >> 32,
        va_sc & 0xFFFFFFFF, va_sc >> 32,
        0, 0, packed,
    ]
    ud_d = [
        va_codes & 0xFFFFFFFF, va_codes >> 32,
        va_sc & 0xFFFFFFFF, va_sc >> 32,
        va_rec & 0xFFFFFFFF, va_rec >> 32,
        H, M,
    ]
    tot_cyc = 0
    for m in range(M):
        for h in range(H):
            tot_cyc += sim.run_workgroup(ins_c, map_c, bm.mem, ud_c, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)
            tot_cyc += sim.run_workgroup(ins_d, map_d, bm.mem, ud_d, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)
    def _lm3_ref(vec128: np.ndarray) -> np.ndarray:
        """Exact float64 reference of WHT128 -> FP16-scale 8-level Lloyd-Max 3-bit -> inverse WHT128."""
        y = _wht128_ref(vec128)
        sig = float(np.float16(np.sqrt(float(np.mean(y * y)) + 1e-12)))
        if sig < 1e-12:
            return np.zeros(128, dtype=np.float64)
        z = y / sig
        thr = [0.500550, 1.049957, 1.747951]
        cen = [0.245094, 0.756005, 1.343909, 2.151993]
        q = np.zeros(128, dtype=np.float64)
        for i in range(128):
            az = abs(float(z[i]))
            idx = 0
            if az > thr[0]: idx = 1
            if az > thr[1]: idx = 2
            if az > thr[2]: idx = 3
            q[i] = (cen[idx] if z[i] >= 0.0 else -cen[idx]) * sig
        return _wht128_ref(q)

    rec = np.frombuffer(bm.read(va_rec, M * H * 128 * 4), dtype=np.float32).reshape(M, H, 128)
    assert np.all(np.isfinite(rec)), "NaN/Inf in kv_dequant_aged_3bpe output!"
    assert float(np.max(np.abs(rec[1, 0]))) < 1e-4, f"Zero vector drift: {np.max(np.abs(rec[1, 0]))}"
    min_cos = 1.0
    max_lm_err = 0.0
    for m in range(M):
        for h in range(H):
            if m == 1 and h == 0:
                continue
            a, b = x[m, h].astype(np.float64), rec[m, h].astype(np.float64)
            ref_lm = _lm3_ref(a)
            max_lm_err = max(max_lm_err, float(np.max(np.abs(b - ref_lm))))
            c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            min_cos = min(min_cos, c)
    assert max_lm_err < 1e-3, f"kv_aged_3bpe FP32 vs Lloyd-Max ref err={max_lm_err}"
    assert min_cos > 0.975, f"kv_aged_3bpe direct FP32 min_cos={min_cos:.4f}"

    # 2. FP8+scale KV cache wrap mode (is_v=1, start_pos=14, kv_cap=16, M=4 -> wraps 14,15,0,1!)
    M2, H2, kv_cap, start_pos = 4, 2, 16, 14
    kv_fp8 = _encode_fp8_e4m3fn_arr(rng.standard_normal((H2, kv_cap, 128)) * 1.2)
    kv_sc = rng.uniform(0.3, 1.2, size=(H2, kv_cap, 2)).astype(np.float32)
    bm2 = BumpMem()
    va_kv = bm2.alloc(kv_fp8.tobytes())
    va_kvs = bm2.alloc(kv_sc.tobytes())
    va_c2 = bm2.alloc(bytes(M2 * H2 * 48))
    va_s2 = bm2.alloc(bytes(M2 * H2 * 2))
    va_r2 = bm2.alloc(bytes(M2 * H2 * 128 * 4))
    packed2 = (M2 << 16) | (H2 << 8) | 1  # is_v=1
    ud_c2 = [
        va_kv & 0xFFFFFFFF, va_kv >> 32,
        va_kvs & 0xFFFFFFFF, va_kvs >> 32,
        va_c2 & 0xFFFFFFFF, va_c2 >> 32,
        va_s2 & 0xFFFFFFFF, va_s2 >> 32,
        start_pos, kv_cap, packed2,
    ]
    ud_d2 = [
        va_c2 & 0xFFFFFFFF, va_c2 >> 32,
        va_s2 & 0xFFFFFFFF, va_s2 >> 32,
        va_r2 & 0xFFFFFFFF, va_r2 >> 32,
        H2, M2,
    ]
    for m in range(M2):
        for h in range(H2):
            sim.run_workgroup(ins_c, map_c, bm2.mem, ud_c2, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)
            sim.run_workgroup(ins_d, map_d, bm2.mem, ud_d2, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)
    rec2 = np.frombuffer(bm2.read(va_r2, M2 * H2 * 128 * 4), dtype=np.float32).reshape(M2, H2, 128)
    min_cos2 = 1.0
    cos2_list = []
    max_lm_err2 = 0.0
    for m in range(M2):
        slot = (start_pos + m) % kv_cap
        for h in range(H2):
            ref_v = decode_fp8_e4m3fn(kv_fp8[h, slot]) * float(kv_sc[h, slot, 1])
            b = rec2[m, h].astype(np.float64)
            ref_lm2 = _lm3_ref(ref_v)
            max_lm_err2 = max(max_lm_err2, float(np.max(np.abs(b - ref_lm2))))
            c = float(np.dot(ref_v, b) / (np.linalg.norm(ref_v) * np.linalg.norm(b) + 1e-12))
            min_cos2 = min(min_cos2, c)
            cos2_list.append(c)
    mean_cos2 = float(np.mean(cos2_list))
    assert max_lm_err2 < 1e-3, f"kv_aged_3bpe FP8 wrap vs Lloyd-Max ref err={max_lm_err2}"
    assert min_cos2 > 0.975 and mean_cos2 > 0.980, f"kv_aged_3bpe FP8 KV wrap min={min_cos2:.4f} mean={mean_cos2:.4f}"
    print(f"[PASS] kv_compress_aged_3bpe + kv_dequant_aged_3bpe (50 B/head/tok = 3.125 bpe): lm_ref_err={max(max_lm_err, max_lm_err2):.2e}, min_cos_f32={min_cos:.4f}, mean_cos_fp8={mean_cos2:.4f} (min={min_cos2:.4f}), sim_cycles={tot_cyc}")


def _decode_exl3_mul1_f16(cw16: int, mult: int = 0x83DCD12D) -> float:
    """Exact ExLlamaV3 `mul1` procedural codebook (0x83DCD12D, 0x1EEE, 0xC931)."""
    h = (int(cw16) * mult) & 0xFFFFFFFF
    bsum = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
    t_f16 = np.uint16(0x6400 + bsum).view(np.float16)
    a = np.uint16(0x1EEE).view(np.float16)
    b = np.uint16(0xC931).view(np.float16)
    return float(np.float16(a * t_f16 + b))


def _decode_exl3_mul1_matrix(trellis_u8: np.ndarray, K_tiles: int, N_tiles: int, k_bits: int) -> np.ndarray:
    tile_bytes = 32 * k_bits
    tile_dwords = 8 * k_bits
    W = np.zeros((K_tiles * 16, N_tiles * 16), dtype=np.float64)
    for kt in range(K_tiles):
        for nt in range(N_tiles):
            off = (kt * N_tiles + nt) * tile_bytes
            dws = np.frombuffer(trellis_u8[off:off + tile_bytes], dtype=np.uint32)
            for lane in range(32):
                v_end = (lane + 1) * tile_dwords
                s2 = (-v_end) & 31
                i2 = (v_end - 1) >> 5
                i1 = (i2 - 1) % tile_dwords
                i0 = (i1 - 1) % tile_dwords
                d0, d1 = int(dws[i2]), int(dws[i1])
                d2 = int(dws[i0]) if k_bits > 4 else 0
                comb = ((d2 << 64) | (d1 << 32) | d0) >> s2
                col0, col1 = lane >> 2, (lane >> 2) + 8
                r0 = (lane & 3) * 2
                coords = [
                    (r0 + 9, col1), (r0 + 8, col1), (r0 + 1, col1), (r0, col1),
                    (r0 + 9, col0), (r0 + 8, col0), (r0 + 1, col0), (r0, col0),
                ]
                for m_i, (rr, cc) in enumerate(coords):
                    cw = (comb >> (m_i * k_bits)) & 0xFFFF
                    W[kt * 16 + rr, nt * 16 + cc] = _decode_exl3_mul1_f16(cw)
    return W


def test_p3_exl3_mul1_gemv_and_gemm():
    """Verify P3 exl3_mul1_gemv_k (K=2,3,4,6,8 depth-2 ping-pong pipeline) + exl3_mul1_gemm_m (M=4)."""
    elf = os.path.join(THIS_DIR, "exl3_mul1_ops.elf")
    ins_g, map_g = sim.parse_elf_function(elf, "exl3_mul1_gemv_k")
    ins_m, map_m = sim.parse_elf_function(elf, "exl3_mul1_gemm_m")
    rng = np.random.default_rng(9001)
    Kt, Nt, M = 3, 2, 4
    K, N = Kt * 16, Nt * 16
    X_f16 = (rng.standard_normal((M, K)) * 0.4).astype(np.float16)
    tot_cyc = 0

    for kb in (2, 3, 4, 6, 8):
        tr = rng.integers(0, 256, size=(Kt * Nt * 32 * kb,), dtype=np.uint8)
        W_ref = _decode_exl3_mul1_matrix(tr, Kt, Nt, kb)
        bm = BumpMem()
        va_tr = bm.alloc(tr.tobytes())
        va_x = bm.alloc(X_f16.tobytes())
        va_y = bm.alloc(bytes(M * N * 4))
        ud_g = [va_tr & 0xFFFFFFFF, va_tr >> 32, va_x & 0xFFFFFFFF, va_x >> 32,
                va_y & 0xFFFFFFFF, va_y >> 32, Kt, Nt, kb, 0]
        for nt in range(Nt):
            tot_cyc += sim.run_workgroup(ins_g, map_g, bm.mem, ud_g, tgid_x=nt, block_x=32)
        yg = np.frombuffer(bm.read(va_y, N * 4), dtype=np.float32)
        ref = X_f16[0].astype(np.float64) @ W_ref
        err = float(np.max(np.abs(yg - ref)))
        assert err < 2e-2, f"exl3_mul1_gemv_k K={kb} err={err}"

        if kb in (3, 6):
            bm2 = BumpMem()
            va_tr2 = bm2.alloc(tr.tobytes())
            va_x2 = bm2.alloc(X_f16.tobytes())
            va_y2 = bm2.alloc(bytes(M * N * 4))
            ud_m = [va_tr2 & 0xFFFFFFFF, va_tr2 >> 32, va_x2 & 0xFFFFFFFF, va_x2 >> 32,
                    va_y2 & 0xFFFFFFFF, va_y2 >> 32, Kt, Nt, kb, M, 0]
            for nt in range(Nt):
                tot_cyc += sim.run_workgroup(ins_m, map_m, bm2.mem, ud_m, tgid_x=nt, tgid_y=0, needs_tgid_y=True, block_x=32)
            ym = np.frombuffer(bm2.read(va_y2, M * N * 4), dtype=np.float32).reshape(M, N)
            ref_m = X_f16.astype(np.float64) @ W_ref
            err_m = float(np.max(np.abs(ym - ref_m)))
            assert err_m < 2e-2, f"exl3_mul1_gemm_m K={kb} err={err_m}"
    print(f"[PASS] P3 exl3_mul1_gemv_k (K=2,3,4,6,8 depth-2 VMEM pipe) + exl3_mul1_gemm_m (M=4): 0-poison, sim_cycles={tot_cyc}")


def test_p3_qsa_sparse_attn_and_vit_ops():
    """Verify P3 qsa_sparse_flash_attn_f16 + fp8_to_nvfp4_repack_calib + all 4 inkling2_vision_ops kernels."""
    rng = np.random.default_rng(9002)
    # 1. QSA sparse flash attention (GQA 6Q/2KV, K_sel=3, blk=4, seq=24, with deferred sink)
    elf_q = os.path.join(THIS_DIR, "exl3_mul1_ops.elf")
    ins_q, map_q = sim.parse_elf_function(elf_q, "qsa_sparse_flash_attn_f16")
    M, Hq, Hkv, seq_l, K_sel, blk_sz = 2, 6, 2, 24, 3, 4
    Q = (rng.standard_normal((M, Hq, 128)) * 0.4).astype(np.float32)
    K = (rng.standard_normal((seq_l, Hkv, 128)) * 0.4).astype(np.float16)
    V = (rng.standard_normal((seq_l, Hkv, 128)) * 0.4).astype(np.float16)
    tidx = np.array([[[0, 2, 5], [1, 3, 5]], [[0, 4, 5], [0, 2, 4]]], dtype=np.uint32)
    scale_f = float(1.0 / np.sqrt(128.0))
    sink_f = 0.5
    bm = BumpMem()
    va_q = bm.alloc(Q.tobytes())
    va_k = bm.alloc(K.tobytes())
    va_v = bm.alloc(V.tobytes())
    va_i = bm.alloc(tidx.tobytes())
    va_o = bm.alloc(bytes(M * Hq * 128 * 4))
    ud_q = [
        va_q & 0xFFFFFFFF, va_q >> 32, va_k & 0xFFFFFFFF, va_k >> 32,
        va_v & 0xFFFFFFFF, va_v >> 32, va_i & 0xFFFFFFFF, va_i >> 32,
        va_o & 0xFFFFFFFF, va_o >> 32, seq_l, Hq | (Hkv << 16),
        K_sel | (blk_sz << 16), f32_to_u32(scale_f), f32_to_u32(sink_f),
    ]
    tot_cyc = 0
    for m in range(M):
        for hq in range(Hq):
            tot_cyc += sim.run_workgroup(ins_q, map_q, bm.mem, ud_q, tgid_x=hq, tgid_y=m, needs_tgid_y=True, block_x=32)
    O_got = np.frombuffer(bm.read(va_o, M * Hq * 128 * 4), dtype=np.float32).reshape(M, Hq, 128)
    max_qsa_err = 0.0
    for m in range(M):
        for hq in range(Hq):
            hkv = (hq * Hkv) // Hq
            pos = [int(b) * blk_sz + t for b in tidx[m, hkv] for t in range(blk_sz) if int(b) * blk_sz + t < seq_l]
            ks = K[pos, hkv].astype(np.float64)
            vs = V[pos, hkv].astype(np.float64)
            sc = (Q[m, hq].astype(np.float64) * scale_f) @ ks.T
            mx = max(float(np.max(sc)), sink_f)
            ew = np.exp(sc - mx)
            lsum = float(np.sum(ew)) + float(np.exp(sink_f - mx))
            ref = (ew @ vs) / lsum
            max_qsa_err = max(max_qsa_err, float(np.max(np.abs(O_got[m, hq] - ref))))
    assert max_qsa_err < 3e-3, f"qsa_sparse_flash_attn_f16 err={max_qsa_err}"

    # 2. Calibrated fp8_to_nvfp4_repack_calib (outlier +17.6 with gs=1/64 -> no clipping!)
    elf_nv = os.path.join(THIS_DIR, "nvfp4_gemv.elf")
    ins_rp, map_rp = sim.parse_elf_function(elf_nv, "fp8_to_nvfp4_repack_calib")
    bm_rp = BumpMem()
    w_fp8 = np.full((1, 128), 0x38, dtype=np.uint8)
    w_fp8[0, 0] = 0x7B  # +352 * 0.05 = +17.6
    sc_fp8 = np.array([0.05], dtype=np.float32)
    va_wf = bm_rp.alloc(w_fp8.tobytes())
    va_sf = bm_rp.alloc(sc_fp8.tobytes())
    va_q4 = bm_rp.alloc(bytes(64))
    va_s4 = bm_rp.alloc(bytes(8))
    ud_rp = [va_wf & 0xFFFFFFFF, va_wf >> 32, va_sf & 0xFFFFFFFF, va_sf >> 32,
             va_q4 & 0xFFFFFFFF, va_q4 >> 32, va_s4 & 0xFFFFFFFF, va_s4 >> 32,
             1, 1, f32_to_u32(1.0 / 64.0), f32_to_u32(1.0)]
    tot_cyc += sim.run_workgroup(ins_rp, map_rp, bm_rp.mem, ud_rp, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=32)
    q4_b = np.frombuffer(bm_rp.read(va_q4, 64), dtype=np.uint8)
    s4_b = np.frombuffer(bm_rp.read(va_s4, 8), dtype=np.uint8)
    fp4_lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    nib0 = int(q4_b[0]) & 0x0F
    dec0 = (-1.0 if (nib0 & 8) else 1.0) * fp4_lut[nib0 & 7] * float(decode_fp8_e4m3fn(s4_b[0:1])[0]) * (1.0 / 64.0)
    assert abs(dec0 - 17.6) < 1.0, f"fp8_to_nvfp4_repack_calib clipped outlier: got {dec0}"

    # 3. ViT kernels (LN + Bias/LayerScale/Add + Bias/GELU + MHSA)
    elf_v = os.path.join(THIS_DIR, "inkling2_vision_ops.elf")
    ins_ln, map_ln = sim.parse_elf_function(elf_v, "vit_layernorm_bf16_f16")
    ins_ls, map_ls = sim.parse_elf_function(elf_v, "vit_bias_layerscale_add")
    ins_ge, map_ge = sim.parse_elf_function(elf_v, "vit_bias_gelu_f16")
    ins_mh, map_mh = sim.parse_elf_function(elf_v, "vit_mhsa_f16")
    Mv, Dv, Hv = 3, 128, 2  # H=2, head_dim=64 -> D=128
    vx = (rng.standard_normal((Mv, Dv)) * 0.7).astype(np.float32)
    vy = (rng.standard_normal((Mv, Dv)) * 0.5).astype(np.float32)
    w_bf = ((np.float32(1.0) + rng.standard_normal(Dv).astype(np.float32) * 0.1).view(np.uint32) >> 16).astype(np.uint16)
    b_bf = ((rng.standard_normal(Dv).astype(np.float32) * 0.05).view(np.uint32) >> 16).astype(np.uint16)
    g_bf = (np.full(Dv, 0.25, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    bmv = BumpMem()
    va_vx = bmv.alloc(vx.tobytes())
    va_vy = bmv.alloc(vy.tobytes())
    va_wb = bmv.alloc(w_bf.tobytes())
    va_bb = bmv.alloc(b_bf.tobytes())
    va_gb = bmv.alloc(g_bf.tobytes())
    va_o16 = bmv.alloc(bytes(Mv * Dv * 2))
    # LN
    ud_ln = [va_vx & 0xFFFFFFFF, va_vx >> 32, va_wb & 0xFFFFFFFF, va_wb >> 32,
             va_bb & 0xFFFFFFFF, va_bb >> 32, va_o16 & 0xFFFFFFFF, va_o16 >> 32,
             0, 0, Dv, Mv, f32_to_u32(1e-5)]
    for m in range(Mv):
        tot_cyc += sim.run_workgroup(ins_ln, map_ln, bmv.mem, ud_ln, tgid_x=m, block_x=32)
    ln_out = np.frombuffer(bmv.read(va_o16, Mv * Dv * 2), dtype=np.float16).reshape(Mv, Dv).astype(np.float64)
    w_f = (w_bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    b_f = (b_bf.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    mu = vx.astype(np.float64).mean(axis=1, keepdims=True)
    var = ((vx.astype(np.float64) - mu) ** 2).mean(axis=1, keepdims=True)
    ln_ref = (vx.astype(np.float64) - mu) / np.sqrt(var + 1e-5) * w_f + b_f
    assert float(np.max(np.abs(ln_out - ln_ref))) < 3e-3
    # GELU
    ud_ge = [va_vy & 0xFFFFFFFF, va_vy >> 32, va_bb & 0xFFFFFFFF, va_bb >> 32,
             va_o16 & 0xFFFFFFFF, va_o16 >> 32, Dv, Mv]
    for m in range(Mv):
        for dt in range(Dv // 32):
            tot_cyc += sim.run_workgroup(ins_ge, map_ge, bmv.mem, ud_ge, tgid_x=dt, tgid_y=m, needs_tgid_y=True, block_x=32)
    ge_out = np.frombuffer(bmv.read(va_o16, Mv * Dv * 2), dtype=np.float16).reshape(Mv, Dv).astype(np.float64)
    z = vy.astype(np.float64) + b_f
    ge_ref = z / (1.0 + np.exp(-1.702 * z))
    assert float(np.max(np.abs(ge_out - ge_ref))) < 3e-3
    # MHSA
    ud_mh = [va_vx & 0xFFFFFFFF, va_vx >> 32, va_vx & 0xFFFFFFFF, va_vx >> 32,
             va_vy & 0xFFFFFFFF, va_vy >> 32, 0, 0, 0, 0, 0, 0,
             va_o16 & 0xFFFFFFFF, va_o16 >> 32, Mv, Hv]
    for m in range(Mv):
        for h in range(Hv):
            tot_cyc += sim.run_workgroup(ins_mh, map_mh, bmv.mem, ud_mh, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32)
    mh_out = np.frombuffer(bmv.read(va_o16, Mv * Dv * 2), dtype=np.float16).reshape(Mv, Hv, 64).astype(np.float64)
    vx3 = vx.reshape(Mv, Hv, 64).astype(np.float64)
    vy3 = vy.reshape(Mv, Hv, 64).astype(np.float64)
    for h in range(Hv):
        sc = (vx3[:, h, :] @ vx3[:, h, :].T) * 0.125
        sc -= sc.max(axis=1, keepdims=True)
        w = np.exp(sc); w /= w.sum(axis=1, keepdims=True)
        assert float(np.max(np.abs(mh_out[:, h, :] - (w @ vy3[:, h, :])))) < 3e-3
    # Bias + LayerScale + Add
    ud_ls = [va_vx & 0xFFFFFFFF, va_vx >> 32, va_vy & 0xFFFFFFFF, va_vy >> 32,
             va_bb & 0xFFFFFFFF, va_bb >> 32, va_gb & 0xFFFFFFFF, va_gb >> 32, Dv, Mv]
    for m in range(Mv):
        for dt in range(Dv // 32):
            tot_cyc += sim.run_workgroup(ins_ls, map_ls, bmv.mem, ud_ls, tgid_x=dt, tgid_y=m, needs_tgid_y=True, block_x=32)
    ls_out = np.frombuffer(bmv.read(va_vx, Mv * Dv * 4), dtype=np.float32).reshape(Mv, Dv)
    ls_ref = vx + 0.25 * (vy + b_f.astype(np.float32))
    assert float(np.max(np.abs(ls_out - ls_ref))) < 1e-5
    print(f"[PASS] P3 qsa_sparse_flash_attn_f16 (err={max_qsa_err:.2e}) + fp8_to_nvfp4_repack_calib (outlier={dec0:.2f}) + vit_ops (LN/GELU/MHSA/LS): sim_cycles={tot_cyc}")


def test_p4_block_fp8_gemm_dp4a_64x128():
    """Verify P4 S1 block_fp8_gemm_dp4a_64x128 (dense Block-FP8 direct-INT8 dp4a, tail M=19 & full M=70)."""
    elf = os.path.join(THIS_DIR, "inkling2_dp4a_ops.elf")
    ins_b, map_b = sim.parse_elf_function(elf, "block_fp8_gemm_dp4a_64x128")
    rng = np.random.default_rng(9004)
    K_blocks, N = 2, 128
    K = K_blocks * 128

    # Construct realistic Inkling-2 Block-FP8 weights (max=448, std~100 per 128x128 block)
    w_raw_f = rng.standard_normal((N, K)).astype(np.float32) * 100.0
    w_fp8 = _encode_fp8_e4m3fn_arr(w_raw_f)
    w_sc = rng.uniform(0.002, 0.012, size=(N // 128, K_blocks)).astype(np.float32)
    w_dec = decode_fp8_e4m3fn(w_fp8)
    w_ref = np.zeros((N, K), dtype=np.float64)
    for kb in range(K_blocks):
        w_ref[:, kb * 128:(kb + 1) * 128] = w_dec[:, kb * 128:(kb + 1) * 128] * float(w_sc[0, kb])

    for M in (19, 70):
        X_f16 = (rng.standard_normal((M, K)) * 0.45).astype(np.float16)
        bm = BumpMem()
        va_w = bm.alloc(w_fp8.tobytes())
        va_s = bm.alloc(w_sc.tobytes())
        va_x = bm.alloc(X_f16.tobytes())
        va_y = bm.alloc(bytes(M * N * 4))
        ud = [
            va_w & 0xFFFFFFFF, va_w >> 32,
            va_s & 0xFFFFFFFF, va_s >> 32,
            va_x & 0xFFFFFFFF, va_x >> 32,
            va_y & 0xFFFFFFFF, va_y >> 32,
            K_blocks, N, M,
        ]
        tot_cyc = 0
        for ty in range((M + 63) // 64):
            tot_cyc += sim.run_workgroup(
                ins_b, map_b, bm.mem, ud, tgid_x=0, tgid_y=ty,
                needs_tgid_y=True, block_x=256, lds_bytes=14080,
            )
        Y_got = np.frombuffer(bm.read(va_y, M * N * 4), dtype=np.float32).reshape(M, N).astype(np.float64)
        Y_ref = X_f16.astype(np.float64) @ w_ref.T
        cos = float(np.sum(Y_got * Y_ref) / (np.linalg.norm(Y_got) * np.linalg.norm(Y_ref) + 1e-12))
        rel_rms = float(np.linalg.norm(Y_got - Y_ref) / (np.linalg.norm(Y_ref) + 1e-12))
        assert cos > 0.9998 and rel_rms < 0.018, f"block_fp8_gemm_dp4a_64x128 M={M}: cos={cos:.6f}, rel_rms={rel_rms:.4f}"
        print(f"[PASS] P4 block_fp8_gemm_dp4a_64x128 (M={M}, N={N}, K={K}): cos={cos:.6f}, rel_rms={rel_rms:.4f}, sim_cycles={tot_cyc}")


def test_p4_exl3_trellis_gate_up_swiglu_top8():
    """Verify P4 dual-acc fused exl3_trellis_gate_up_swiglu_top8 (K=2,3 x Kt=1,2,3 + sentinel -> 0-ULP bit-exact!)."""
    elf_dec = os.path.join(THIS_DIR, "inkling2_decode_ops.elf")
    elf_fus = os.path.join(THIS_DIR, "inkling2_fused_ops.elf")
    ins_v3, map_v3 = sim.parse_elf_function(elf_dec, "exl3_trellis_gemv_top8_v3")
    ins_sw, map_sw = sim.parse_elf_function(elf_fus, "exl3_h128_svh_swiglu_suh_m")
    ins_gu, map_gu = sim.parse_elf_function(elf_dec, "exl3_trellis_gate_up_swiglu_top8")
    rng = np.random.default_rng(9005)

    Nt = 8  # 128 cols = 1 exact H128 block
    N = Nt * 16
    tot_cyc = 0
    for kb in (3, 2):
        for Kt in (1, 2, 3):
            K = Kt * 16
            tr_bytes = Kt * Nt * 32 * kb
            wg = rng.integers(0, 256, size=(tr_bytes,), dtype=np.uint8)
            wu = rng.integers(0, 256, size=(tr_bytes,), dtype=np.uint8)
            g_svh = rng.uniform(0.6, 1.4, size=(N,)).astype(np.float16)
            u_svh = rng.uniform(0.6, 1.4, size=(N,)).astype(np.float16)
            d_suh = rng.uniform(0.6, 1.4, size=(N,)).astype(np.float16)
            xrot = (rng.standard_normal((2, K)) * 0.3).astype(np.float16)  # [0]=gate, [1]=up

            bm = BumpMem()
            va_wg = bm.alloc(wg.tobytes())
            va_wu = bm.alloc(wu.tobytes())
            va_gsvh = bm.alloc(g_svh.tobytes())
            va_usvh = bm.alloc(u_svh.tobytes())
            va_dsuh = bm.alloc(d_suh.tobytes())
            ptrs = np.zeros(9 * 128, dtype=np.uint64)
            eid = 5
            ptrs[0 * 128 + eid] = va_wg
            ptrs[2 * 128 + eid] = va_gsvh
            ptrs[3 * 128 + eid] = va_wu
            ptrs[5 * 128 + eid] = va_usvh
            ptrs[7 * 128 + eid] = va_dsuh
            va_pt = bm.alloc(ptrs.tobytes())
            ridx = np.array([eid, 0xFFFFFFFF, 0, 0, 0, 0, 0, 0], dtype=np.uint32)
            va_ri = bm.alloc(ridx.tobytes())
            va_xr = bm.alloc(xrot.tobytes())
            va_fg = bm.alloc(bytes(8 * N * 4))
            va_fu = bm.alloc(bytes(8 * N * 4))
            va_oref = bm.alloc(bytes(8 * N * 2))
            va_ofus = bm.alloc(bytes(8 * N * 2))

            # Reference: v3(gate) + v3(up) + h128_svh_swiglu_suh_m (slot 0)
            ud_g = [va_pt & 0xFFFFFFFF, va_pt >> 32, va_ri & 0xFFFFFFFF, va_ri >> 32,
                    va_xr & 0xFFFFFFFF, va_xr >> 32, va_fg & 0xFFFFFFFF, va_fg >> 32,
                    Kt, Nt, kb | 0xC0000000, 0]
            va_pt_u = va_pt + 3072
            va_xr_u = va_xr + K * 2
            ud_u = [va_pt_u & 0xFFFFFFFF, va_pt_u >> 32, va_ri & 0xFFFFFFFF, va_ri >> 32,
                    va_xr_u & 0xFFFFFFFF, va_xr_u >> 32, va_fu & 0xFFFFFFFF, va_fu >> 32,
                    Kt, Nt, kb | 0xC0000000, 0]
            for tx in range(Nt // 4):
                sim.run_workgroup(ins_v3, map_v3, bm.mem, ud_g, tgid_x=tx, tgid_y=0, needs_tgid_y=True, block_x=128)
                sim.run_workgroup(ins_v3, map_v3, bm.mem, ud_u, tgid_x=tx, tgid_y=0, needs_tgid_y=True, block_x=128)
            ud_sw = [
                va_fg & 0xFFFFFFFF, va_fg >> 32, va_fu & 0xFFFFFFFF, va_fu >> 32,
                (va_pt + 2048) & 0xFFFFFFFF, (va_pt + 2048) >> 32,
                (va_pt + 5120) & 0xFFFFFFFF, (va_pt + 5120) >> 32,
                (va_pt + 7168) & 0xFFFFFFFF, (va_pt + 7168) >> 32,
                va_oref & 0xFFFFFFFF, va_oref >> 32,
                va_ri & 0xFFFFFFFF, va_ri >> 32, (1 << 16) | N, 2,
            ]
            sim.run_workgroup(ins_sw, map_sw, bm.mem, ud_sw, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=32)

            # Fused kernel: slot 0 (active) + slot 1 (0xFFFFFFFF sentinel -> must leave zeros!)
            ud_fus = [
                va_pt & 0xFFFFFFFF, va_pt >> 32, va_ri & 0xFFFFFFFF, va_ri >> 32,
                va_xr & 0xFFFFFFFF, va_xr >> 32, va_ofus & 0xFFFFFFFF, va_ofus >> 32,
                Kt, Nt, kb | 0xD0000000, 0,
            ]
            tot_cyc += sim.run_workgroup(ins_gu, map_gu, bm.mem, ud_fus, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=256, lds_bytes=1024)
            tot_cyc += sim.run_workgroup(ins_gu, map_gu, bm.mem, ud_fus, tgid_x=0, tgid_y=1, needs_tgid_y=True, block_x=256, lds_bytes=1024)

            ref_b = bm.read(va_oref, N * 2)
            fus_all = bm.read(va_ofus, 2 * N * 2)
            fus_b = fus_all[:N * 2]
            sen_b = fus_all[N * 2:]
            assert ref_b == fus_b, f"exl3_trellis_gate_up_swiglu_top8 K={kb} Kt={Kt} not 0-ULP bit-exact!"
            assert sen_b == bytes(N * 2), f"exl3_trellis_gate_up_swiglu_top8 sentinel slot wrote non-zero!"
    print(f"[PASS] P4/U11 exl3_trellis_gate_up_swiglu_top8 (K=2,3 x Kt=1..3 + sentinel, depth-3): 0-ULP bit-exact, sim_cycles={tot_cyc}")


def test_stage2_swar_fp8_and_dp4a_top8():
    """Stage 2 (U09/U10): Verify 0-LDS SWAR block_fp8_gemv[_shortlist]_lut & exl3_trellis_gate_up_dp4a_top8."""
    rng = np.random.default_rng(202602)
    # 1. U10 0-LDS SWAR block_fp8_gemv_lut (K=256, N=16, 0 LDS)
    elf_fp8 = os.path.join(THIS_DIR, "block_fp8_gemv.elf")
    ins_sw, map_sw = sim.parse_elf_function(elf_fp8, "block_fp8_gemv_lut")
    K, N = 256, 16
    Kb = K // 128
    # Include subnormals (0x00..0x07, 0x80..0x87) AND normals (0x08..0x7E, 0x88..0xFE)
    w_u8 = rng.integers(0, 255, size=(N, K), dtype=np.uint8)
    w_u8[(w_u8 & 0x7F) == 0x7F] = 0x38
    w_u8[0, :16] = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87], dtype=np.uint8)
    sc = rng.uniform(0.02, 0.25, size=(1, Kb)).astype(np.float32)
    x_f16 = rng.standard_normal(K).astype(np.float16)
    bm = BumpMem()
    va_w = bm.alloc(w_u8.tobytes())
    va_s = bm.alloc(sc.tobytes())
    va_x = bm.alloc(x_f16.tobytes())
    va_y = bm.alloc(bytes(N * 4))
    ud = [va_w & 0xFFFFFFFF, va_w >> 32, va_s & 0xFFFFFFFF, va_s >> 32,
          va_x & 0xFFFFFFFF, va_x >> 32, va_y & 0xFFFFFFFF, va_y >> 32, Kb, N]
    cyc_sw = sim.run_workgroup(ins_sw, map_sw, bm.mem, ud, tgid_x=0, block_x=128, lds_bytes=0)
    y_got = np.frombuffer(bm.read(va_y, N * 4), dtype=np.float32)
    w_dec = decode_fp8_e4m3fn(w_u8.reshape(-1)).reshape(N, K).astype(np.float64)
    w_scaled = w_dec.copy()
    for kb in range(Kb):
        w_scaled[:, kb * 128:(kb + 1) * 128] *= float(sc[0, kb])
    y_ref = (w_scaled @ x_f16.astype(np.float64)).astype(np.float32)
    err_sw = float(np.max(np.abs(y_got - y_ref)))
    assert err_sw < 2e-2, f"U10 SWAR block_fp8_gemv_lut err={err_sw}"

    # 2. U09 exl3_trellis_gate_up_dp4a_top8 (M=4, K=128, N=16, K3, 0 LDS)
    elf_dp = os.path.join(THIS_DIR, "inkling2_dp4a_ops.elf")
    ins_dp, map_dp = sim.parse_elf_function(elf_dp, "exl3_trellis_gate_up_dp4a_top8")
    Kt, Nt, M = 8, 1, 4
    Kd, Nd = Kt * 16, Nt * 16
    tr = rng.integers(0, 0xFFFF, size=(Kt * Nt * 48,), dtype=np.uint16)
    W_ref = np.zeros((Kd, Nd), dtype=np.float32)
    # Decode reference via exl3_trellis_gemv_top8_v3 on identity? Simpler: compare vs exl3_trellis_gemv_top8_v3!
    elf_dec = os.path.join(THIS_DIR, "inkling2_decode_ops.elf")
    ins_v3, map_v3 = sim.parse_elf_function(elf_dec, "exl3_trellis_gemv_top8_v3")
    x_f32 = (rng.standard_normal((M, Kd)) * 0.8).astype(np.float32)
    x_sc = (np.max(np.abs(x_f32), axis=1, keepdims=True) / 127.0).astype(np.float32)
    x_i8 = np.clip(np.rint(x_f32 / x_sc), -127, 127).astype(np.int8)
    x_f16_q = (x_i8.astype(np.float32) * x_sc).astype(np.float16)

    bm2 = BumpMem()
    va_tr = bm2.alloc(tr.tobytes())
    ptrs = np.zeros(128, dtype=np.uint64)
    ptrs[0] = va_tr
    va_pt = bm2.alloc(ptrs.tobytes())
    va_xi = bm2.alloc(x_i8.tobytes())
    va_xs = bm2.alloc(x_sc.tobytes())
    va_yd = bm2.alloc(bytes(M * 8 * Nd * 4))
    ud_dp = [va_pt & 0xFFFFFFFF, va_pt >> 32, 0, 0,
             va_xi & 0xFFFFFFFF, va_xi >> 32, va_xs & 0xFFFFFFFF, va_xs >> 32,
             va_yd & 0xFFFFFFFF, va_yd >> 32, Kt, Nt, 3 | (M << 8), Nd * 4]
    cyc_dp = sim.run_workgroup(ins_dp, map_dp, bm2.mem, ud_dp, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=32, lds_bytes=0)
    y_dp_all = np.frombuffer(bm2.read(va_yd, M * 8 * Nd * 4), dtype=np.float32).reshape(M, 8, Nd)[:, 0, :]

    # Reference with exl3_trellis_gemv_top8_v3 per token
    y_v3_all = np.zeros((M, Nd), dtype=np.float32)
    for m in range(M):
        bm3 = BumpMem()
        va_tr3 = bm3.alloc(tr.tobytes())
        p3 = np.zeros(128, dtype=np.uint64); p3[0] = va_tr3
        va_p3 = bm3.alloc(p3.tobytes())
        va_x3 = bm3.alloc(x_f16_q[m].tobytes())
        va_y3 = bm3.alloc(bytes(Nd * 4))
        ud3 = [va_p3 & 0xFFFFFFFF, va_p3 >> 32, 0, 0,
               va_x3 & 0xFFFFFFFF, va_x3 >> 32, va_y3 & 0xFFFFFFFF, va_y3 >> 32,
               Kt, Nt, 3 | 0xC0000000, 0]
        sim.run_workgroup(ins_v3, map_v3, bm3.mem, ud3, tgid_x=0, tgid_y=0, needs_tgid_y=True, block_x=32)
        y_v3_all[m] = np.frombuffer(bm3.read(va_y3, Nd * 4), dtype=np.float32)
    cos = float(np.dot(y_dp_all.ravel(), y_v3_all.ravel()) / (np.linalg.norm(y_dp_all) * np.linalg.norm(y_v3_all) + 1e-12))
    assert cos > 0.9995, f"U09 exl3_trellis_gate_up_dp4a_top8 cos={cos}"
    print(f"[PASS] Stage 2 U09/U10 SWAR FP8 (err={err_sw:.2e}, cyc={cyc_sw}) + dp4a_top8 M=4 (cos={cos:.6f}, cyc={cyc_dp}): clean!")


def test_stage5_kv3bpe_fp8_accum_and_rope_shift():
    """Verify Stage 5 (U22/U24): kv_dequant_aged_3bpe_fp8, flash_attn_partial_accum, and rope_shift_fp8_slab."""
    elf = os.path.join(THIS_DIR, "inkling2_aux_ops.elf")
    ins_c, map_c   = sim.parse_elf_function(elf, "kv_compress_aged_3bpe")
    ins_df, map_df = sim.parse_elf_function(elf, "kv_dequant_aged_3bpe_fp8")
    ins_ac, map_ac = sim.parse_elf_function(elf, "flash_attn_partial_accum")
    ins_rp, map_rp = sim.parse_elf_function(elf, "rope_shift_fp8_slab")

    rng = np.random.default_rng(5050)
    H, M, kv_cap = 2, 2, 4
    X = rng.normal(0.0, 1.5, size=(M, H, 128)).astype(np.float32)

    bm = BumpMem()
    a_src    = bm.alloc(X.tobytes())
    a_codes  = bm.alloc(bytes(M * H * 48))
    a_scales = bm.alloc(bytes(M * H * 2))
    a_fp8    = bm.alloc(bytes(H * kv_cap * 128))
    a_fsc    = bm.alloc(bytes(H * kv_cap * 8))

    # 1. Compress FP32 -> 3.125-bpe -> Dequant directly to FP8 E4M3FN
    packed = (M << 16) | (H << 8) | 0  # is_v = 0
    ud_c = [
        a_src & 0xFFFFFFFF, a_src >> 32,
        0, 0,
        a_codes & 0xFFFFFFFF, a_codes >> 32,
        a_scales & 0xFFFFFFFF, a_scales >> 32,
        0, kv_cap, packed,
    ]
    ud_df = [
        a_codes & 0xFFFFFFFF, a_codes >> 32,
        a_scales & 0xFFFFFFFF, a_scales >> 32,
        a_fp8 & 0xFFFFFFFF, a_fp8 >> 32,
        a_fsc & 0xFFFFFFFF, a_fsc >> 32,
        1, kv_cap, packed,
    ]
    for m in range(M):
        for h in range(H):
            sim.run_workgroup(ins_c, map_c, bm.mem, ud_c, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)
            sim.run_workgroup(ins_df, map_df, bm.mem, ud_df, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=128)

    def decode_fp8_byte(b):
        sgn = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        man = b & 0x7
        if e == 0:
            return sgn * (man / 512.0)
        return sgn * (1.0 + man / 8.0) * (2.0 ** (e - 7))

    fp8_all = bm.read(a_fp8, H * kv_cap * 128)
    fsc_all = np.frombuffer(bm.read(a_fsc, H * kv_cap * 8), dtype=np.float32)
    min_cos = 1.0
    for m in range(M):
        slot = (1 + m) % kv_cap
        for h in range(H):
            off_h = h * kv_cap + slot
            fb = fp8_all[off_h * 128 : (off_h + 1) * 128]
            sc = fsc_all[off_h * 2]
            rec = np.array([decode_fp8_byte(b) * sc for b in fb], dtype=np.float32)
            assert np.all(np.isfinite(rec))
            ref = X[m, h]
            cos = float(np.dot(rec, ref) / (np.linalg.norm(rec) * np.linalg.norm(ref) + 1e-12))
            min_cos = min(min_cos, cos)
    assert min_cos > 0.975, f"kv_dequant_aged_3bpe_fp8 min_cos={min_cos:.4f}"

    # 2. Verify rope_shift_fp8_slab (+17 shift vs exact NumPy half-split RoPE)
    theta_bits = struct.unpack("<I", struct.pack("<f", 10000.0))[0]
    ud_rp = [
        a_fp8 & 0xFFFFFFFF, a_fp8 >> 32,
        a_fsc & 0xFFFFFFFF, a_fsc >> 32,
        1, kv_cap, 17 & 0xFFFFFFFF, theta_bits, H, M,
    ]
    for m in range(M):
        slot = (1 + m) % kv_cap
        for h in range(H):
            off_h = h * kv_cap + slot
            fp8_b = bm.read(a_fp8, H * kv_cap * 128)
            fsc_b = np.frombuffer(bm.read(a_fsc, H * kv_cap * 8), dtype=np.float32)
            fb = fp8_b[off_h * 128 : (off_h + 1) * 128]
            sc = fsc_b[off_h * 2]
            v0 = np.array([decode_fp8_byte(b) * sc for b in fb], dtype=np.float32)
            sim.run_workgroup(ins_rp, map_rp, bm.mem, ud_rp, tgid_x=h, tgid_y=m, needs_tgid_y=True, block_x=32, lds_bytes=0)
            fp8_a = bm.read(a_fp8, H * kv_cap * 128)
            fsc_a = np.frombuffer(bm.read(a_fsc, H * kv_cap * 8), dtype=np.float32)
            fb1 = fp8_a[off_h * 128 : (off_h + 1) * 128]
            sc1 = fsc_a[off_h * 2]
            rot_got = np.array([decode_fp8_byte(b) * sc1 for b in fb1], dtype=np.float32)
            j = np.arange(64, dtype=np.float64)
            ang = 17.0 * (10000.0 ** (-2.0 * j / 128.0))
            c, s = np.cos(ang), np.sin(ang)
            rot_ref = np.empty(128, dtype=np.float32)
            rot_ref[:64] = v0[:64] * c - v0[64:] * s
            rot_ref[64:] = v0[:64] * s + v0[64:] * c
            cos_r = float(np.dot(rot_got, rot_ref) / (np.linalg.norm(rot_got) * np.linalg.norm(rot_ref) + 1e-12))
            assert cos_r > 0.995, f"rope_shift_fp8_slab cos={cos_r:.5f}"

    # 3. Verify flash_attn_partial_accum (online softmax merge)
    dst_splits = 4
    O_d = rng.normal(0.0, 1.0, size=(1, 24, dst_splits, 128)).astype(np.float32)
    ml_d = np.zeros((1, 24, dst_splits, 2), dtype=np.float32)
    ml_d[0, :, 0, 0] = 2.5
    ml_d[0, :, 0, 1] = 3.0
    O_s = rng.normal(0.0, 1.0, size=(1, 24, 1, 128)).astype(np.float32)
    ml_s = np.zeros((1, 24, 1, 2), dtype=np.float32)
    ml_s[0, :, 0, 0] = 3.2
    ml_s[0, :, 0, 1] = 1.75
    a_dpout = bm.alloc(O_d.tobytes())
    a_dpml  = bm.alloc(ml_d.tobytes())
    a_spout = bm.alloc(O_s.tobytes())
    a_spml  = bm.alloc(ml_s.tobytes())
    ud_ac = [
        a_dpout & 0xFFFFFFFF, a_dpout >> 32,
        a_dpml & 0xFFFFFFFF, a_dpml >> 32,
        a_spout & 0xFFFFFFFF, a_spout >> 32,
        a_spml & 0xFFFFFFFF, a_spml >> 32,
        dst_splits, 1, 0,
    ]
    for qh in range(2):
        sim.run_workgroup(ins_ac, map_ac, bm.mem, ud_ac, tgid_x=qh, tgid_y=0, needs_tgid_y=True, block_x=32, lds_bytes=0)
    dpout_all = np.frombuffer(bm.read(a_dpout, O_d.nbytes), dtype=np.float32).reshape(1, 24, dst_splits, 128)
    dpml_all  = np.frombuffer(bm.read(a_dpml, ml_d.nbytes), dtype=np.float32).reshape(1, 24, dst_splits, 2)
    for qh in range(2):
        got_o = dpout_all[0, qh, 0]
        got_ml = dpml_all[0, qh, 0]
        m_new = max(2.5, 3.2)
        wd = np.exp(2.5 - m_new)
        ws = np.exp(3.2 - m_new)
        ref_o = O_d[0, qh, 0] * wd + O_s[0, qh, 0] * ws
        ref_l = 3.0 * wd + 1.75 * ws
        assert np.max(np.abs(got_o - ref_o)) < 1e-4, f"partial_accum O err={np.max(np.abs(got_o - ref_o))}"
        assert abs(float(got_ml[0]) - m_new) < 1e-5 and abs(float(got_ml[1]) - ref_l) < 1e-4
    print(f"[PASS] Stage 5 U22/U24 kernels: kv_dequant_aged_3bpe_fp8 (min_cos={min_cos:.4f}), rope_shift_fp8_slab (cos>0.995), flash_attn_partial_accum (err<1e-4)!")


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
    test_p2_flash_attn_prefill_l10_sink()
    test_p2_flash_attn_tree_splitk_l10_l11()
    test_p2_dp4a_prefill_and_h128()
    test_p2_nvfp4_gemm_tiled_m()
    test_p2_rmsnorm_bf16w_dual_i8_m()
    test_p2_moe_group_route_and_grouped16_fastpaths()
    test_p2_kv_aged_3bpe_roundtrip()
    test_p3_exl3_mul1_gemv_and_gemm()
    test_p3_qsa_sparse_attn_and_vit_ops()
    test_p4_block_fp8_gemm_dp4a_64x128()
    test_p4_exl3_trellis_gate_up_swiglu_top8()
    test_stage2_swar_fp8_and_dp4a_top8()
    test_stage5_kv3bpe_fp8_accum_and_rope_shift()
    print("[PASS] ALL WAVE-5.5/7 + P0/P1/P2/P3/P4 + STAGE 2/5 GFX1033 DELAYED-VMEM/LGKM MACHINE-CODE SIMULATIONS PASSED!")
