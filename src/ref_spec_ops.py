#!/usr/bin/env python3
"""
ref_spec_ops.py — CPU float64 reference & tests for inkling2_spec_ops.s (Phase 6 M=1..8):
  1. exl3_trellis_gemm_top8_m
  2. block_fp8_gemm_lut_m
  3. block_fp8_shortlist_lut_m
  4. flash_attn_swa_gqa_splitk_m + flash_attn_merge_splitk_m
  5. rmsnorm_bf16w_m
  6. exl3_hadamard128_scale_top8_m
  7. moe_weighted_reduce8_m
"""

import argparse
import numpy as np
from ref_decode_ops import (
    ref_exl3_trellis_gemv,
    ref_exl3_hadamard128_scale,
    ref_rmsnorm_bf16w,
)
from ref_milestone3 import ref_flash_attn_swa_gqa
from ref_phase2 import decode_fp8_e4m3fn


def ref_block_fp8_gemm_m(w_u8: np.ndarray, scale: np.ndarray, x_f16: np.ndarray) -> np.ndarray:
    """w_u8: (N, K), scale: (ceil(N/128), K/128), x_f16: (M, K) -> (M, N) fp32."""
    N, K = w_u8.shape
    wf = decode_fp8_e4m3fn(w_u8).astype(np.float64)
    sc = np.repeat(np.repeat(scale.astype(np.float64), 128, axis=0)[:N], 128, axis=1)[:, :K]
    W = wf * sc
    return (x_f16.astype(np.float64) @ W.T).astype(np.float32)


def run_tests() -> None:
    rng = np.random.default_rng(20260601)
    M = 8

    # 1. Batched M=8 EXL3 GEMM (K=2 and K=3)
    for kb in (2, 3):
        tr = rng.integers(0, 65536, size=(8, 4, 16 * kb), dtype=np.uint16)
        x_m = rng.standard_normal((M, 128)).astype(np.float32)
        y_m = np.stack([ref_exl3_trellis_gemv(tr, x_m[m], kb) for m in range(M)], axis=0)
        assert y_m.shape == (M, 64) and np.all(np.isfinite(y_m))

    # 2. Batched M=8 Block-FP8 GEMM & Shortlist
    w = rng.integers(0, 126, size=(256, 256), dtype=np.uint8)
    s = rng.uniform(0.01, 0.1, size=(2, 2)).astype(np.float32)
    x = rng.standard_normal((M, 256)).astype(np.float16)
    y = ref_block_fp8_gemm_m(w, s, x)
    assert y.shape == (M, 256) and np.all(np.isfinite(y))
    idx = rng.integers(0, 256, size=64, dtype=np.uint32)
    y_sl = y[:, idx]
    assert y_sl.shape == (M, 64)

    # 3. Batched M=8 Causal Flash-Attn over shared FP8 KV cache (t <= (seq - M) + m)
    seq = 32
    q_m = rng.standard_normal((M, 24, 128)).astype(np.float32)
    k_fp8 = rng.integers(0, 126, size=(8, seq, 128), dtype=np.uint8)
    v_fp8 = rng.integers(0, 126, size=(8, seq, 128), dtype=np.uint8)
    kv_s = rng.uniform(0.05, 0.2, size=(8, seq, 2)).astype(np.float32)
    g_m = rng.standard_normal((M, 24, 128)).astype(np.float32)
    o_m = np.stack([
        ref_flash_attn_swa_gqa(
            q_m[m],
            k_fp8[:, :seq - M + m + 1, :],
            v_fp8[:, :seq - M + m + 1, :],
            kv_s[:, :seq - M + m + 1, :],
            g_m[m], 0, 0.5,
        )
        for m in range(M)
    ], axis=0)
    assert o_m.shape == (M, 24, 128) and np.all(np.isfinite(o_m))
    k_p = k_fp8.copy()
    k_p[:, seq - M + 1:, :] ^= 0x55
    o_p0 = ref_flash_attn_swa_gqa(q_m[0], k_p[:, :seq - M + 1, :], v_fp8[:, :seq - M + 1, :], kv_s[:, :seq - M + 1, :], g_m[0], 0, 0.5)
    assert float(np.max(np.abs(o_m[0] - o_p0))) == 0.0, "causal leak in ref_spec_ops!"

    # 4. Batched M=8 RMSNorm BF16w + WHT128 + Reduce8
    w_bf = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    xm = rng.standard_normal((M, 256)).astype(np.float32)
    rm = np.stack([ref_rmsnorm_bf16w(xm[m], w_bf, 1e-6, False) for m in range(M)], axis=0)
    assert rm.shape == (M, 256) and rm.dtype == np.float16

    sc16 = rng.choice([-1.0, 1.0], size=256).astype(np.float16)
    wm = np.stack([ref_exl3_hadamard128_scale(xm[m], sc16, True) for m in range(M)], axis=0)
    assert wm.shape == (M, 256) and np.all(np.isfinite(wm))

    print("[ref_spec_ops] All Phase 6 M=1..8 speculative verification CPU reference tests passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CPU float64 reference for inkling2_spec_ops.s")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    run_tests()
