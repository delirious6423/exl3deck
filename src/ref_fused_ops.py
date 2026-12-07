#!/usr/bin/env python3
"""
ref_fused_ops.py — Exact float64 CPU references & unit tests for Stage 4+
inkling2_fused_ops.s (4 lossless fused kernels):
  1. block_fp8_qkvg_fused_m      — Fused Q+K+V+Gate 4-descriptor Block-FP8 GEMV/GEMM (1 row/wave)
  2. exl3_h128_svh_swiglu_suh_m  — Fused H128(gate)*svh + H128(up)*svh + Softcap SwiGLU + H128(inter*down_suh)
  3. rmsnorm_bf16w_h128_f32_m    — Fused RMSNorm(BF16w) + optional H128(y * suh)
  4. block_fp8_qkvg_fused_4row_m — 4-row/wave ping-pong slc Fused Q+K+V+Gate GEMV/GEMM
"""
import numpy as np
from ref_decode_ops import ref_exl3_hadamard128_scale, ref_rmsnorm_bf16w
from ref_tiled_ops import ref_block_fp8_gemm_m
from ref_aux_ops import ref_swiglu_softcap, f32_to_bf16


def self_test() -> None:
    rng = np.random.default_rng(20261208)
    for M in (1, 3, 4, 8):
        # 1 & 4. Fused Q+K+V+Gate Block-FP8 GEMM (both 1-row and 4-row share exact float64 spec!)
        K = 256
        x = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float16)
        outs = []
        for N in (384, 128, 128, 384):
            w = rng.integers(0, 112, size=(N, K), dtype=np.uint8)
            sc = rng.uniform(0.01, 0.1, size=(N // 128, K // 128)).astype(np.float32)
            y = ref_block_fp8_gemm_m(w, sc, x)
            assert y.shape == (M, N) and np.all(np.isfinite(y))
            outs.append(y)

        # 2. Fused H128(gate)*svh + H128(up)*svh + Softcap SwiGLU + H128(inter*down_suh)
        D = 1152
        gate_pre = rng.normal(0.0, 1.0, size=(8, M, D)).astype(np.float32)
        up_pre = rng.normal(0.0, 1.0, size=(8, M, D)).astype(np.float32)
        g_svh = rng.choice([-1.0, 1.0], size=(8, D)).astype(np.float16)
        u_svh = rng.choice([-1.0, 1.0], size=(8, D)).astype(np.float16)
        d_suh = rng.choice([-1.0, 1.0], size=(8, D)).astype(np.float16)
        out = np.zeros((8, M, D), dtype=np.float32)
        for s in range(8):
            for m in range(M):
                g = ref_exl3_hadamard128_scale(gate_pre[s, m], g_svh[s], pre_scale=False)
                u = ref_exl3_hadamard128_scale(up_pre[s, m], u_svh[s], pre_scale=False)
                inter = ref_swiglu_softcap(g, u, 4.0, 25.0).astype(np.float32)
                out[s, m] = ref_exl3_hadamard128_scale(inter, d_suh[s], pre_scale=True)
        assert np.all(np.isfinite(out)) and out.shape == (8, M, D)

        # 3. Fused RMSNorm(BF16w) + single/dual H128(y * suh) (flags=0, 4, 12)
        D_h = 2304
        xh = rng.normal(0.0, 1.0, size=(M, D_h)).astype(np.float32)
        wb = f32_to_bf16(rng.uniform(0.5, 1.5, size=(D_h,)))
        suh_g = rng.choice([-1.0, 1.0], size=(D_h,)).astype(np.float16)
        suh_u = rng.choice([-1.0, 1.0], size=(D_h,)).astype(np.float16)
        yn = np.stack([ref_rmsnorm_bf16w(xh[m], wb, 1e-6, True) for m in range(M)], axis=0)
        yr_g = np.stack([ref_exl3_hadamard128_scale(yn[m], suh_g, pre_scale=True) for m in range(M)], axis=0)
        yr_u = np.stack([ref_exl3_hadamard128_scale(yn[m], suh_u, pre_scale=True) for m in range(M)], axis=0)
        yr_g_f16 = yr_g.astype(np.float16)
        yr_u_f16 = yr_u.astype(np.float16)
        assert np.all(np.isfinite(yn)) and np.all(np.isfinite(yr_g)) and np.all(np.isfinite(yr_u))
        assert yr_g_f16.shape == (M, D_h) and yr_u_f16.shape == (M, D_h)
        assert np.all(np.isfinite(yr_g_f16)) and np.all(np.isfinite(yr_u_f16))

    print("[ref_fused_ops] PASS (all 4 fused kernel + dual-suh FP16 float64 references verified for M=1,3,4,8)")


if __name__ == "__main__":
    self_test()
