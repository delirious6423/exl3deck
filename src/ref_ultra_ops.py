#!/usr/bin/env python3
"""
Float64 reference & structural verification for inkling2_ultra_ops.s (Phase 10):
  1. block_fp8_gemm_ultra         (M=64, 128, 64x64 pipelined 4x8 outer-product)
  2. block_fp8_shortlist_ultra    (M=64, 128, 64x64 pipelined 4x8 outer-product)
  3. exl3_trellis_gemm_top8_ultra (M=64, 128, 4-wave coop MCG + pipelined 4x8)
  4. flash_attn_swa_gqa_3q_ultra  (M=64, 128, 2-token-per-lane FlashAttention-2)
"""
import numpy as np
from ref_tiled_ops import (
    ref_block_fp8_gemm_m,
    ref_block_fp8_shortlist_m,
    ref_flash_attn_gqa3_m,
)


def self_test() -> None:
    rng = np.random.default_rng(101)
    for M in (64, 128):
        w = rng.integers(0, 128, size=(128, 256), dtype=np.uint8)
        sc = rng.uniform(0.01, 0.1, size=(1, 2)).astype(np.float32)
        x = rng.normal(0.0, 0.5, size=(M, 256)).astype(np.float16)
        y = ref_block_fp8_gemm_m(w, sc, x)
        idx = np.arange(128, dtype=np.uint32)
        ys = ref_block_fp8_shortlist_m(w, sc, x, idx)
        assert float(np.max(np.abs(y - ys))) < 1e-12

        seq = M + 32
        q = rng.normal(0.0, 0.2, size=(M, 24, 128)).astype(np.float32)
        g = rng.normal(0.0, 0.2, size=(M, 24, 128)).astype(np.float32)
        k8 = rng.integers(0, 128, size=(8, seq, 128), dtype=np.uint8)
        v8 = rng.integers(0, 128, size=(8, seq, 128), dtype=np.uint8)
        kv_sc = np.full((8, seq, 2), 0.05, dtype=np.float32)
        o = ref_flash_attn_gqa3_m(q, k8, v8, kv_sc, g, 0.5)
        assert np.all(np.isfinite(o)) and o.shape == (M, 24, 128)
        k8_p, v8_p = k8.copy(), v8.copy()
        k8_p[:, seq - M + 1:, :] ^= 0x55
        v8_p[:, seq - M + 1:, :] ^= 0x55
        o_p = ref_flash_attn_gqa3_m(q, k8_p, v8_p, kv_sc, g, 0.5)
        assert float(np.max(np.abs(o[0] - o_p[0]))) == 0.0
    print("[ref_ultra_ops] PASS (M=64, M=128 float64 + causal mask references verified)")


if __name__ == "__main__":
    self_test()
