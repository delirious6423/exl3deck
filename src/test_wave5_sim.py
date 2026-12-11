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


if __name__ == "__main__":
    test_spec_conf_gate_cond()
    test_sconv4_dynamic_kv_fp8_append_m()
    test_sconv4_static_kv_fp8_append_m()
    test_sconv4_kv_dual_fp8_append_m()
    test_attn_res_mix_regcache_m()
    print("[PASS] ALL WAVE-5.5/7 GFX1033 DELAYED-VMEM MACHINE-CODE SIMULATIONS PASSED!")
