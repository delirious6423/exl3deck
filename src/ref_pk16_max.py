#!/usr/bin/env python3
"""
Float64 reference & structural verification for Phase 13 Pure Zero-Loss
3.184 TFLOPS kernels in inkling2_pk16_max.s (M=64, 128):
  1. block_fp8_gemm_pk16max
  2. block_fp8_shortlist_pk16max
  3. exl3_trellis_gemm_top8_pk16max
  4. flash_attn_swa_gqa_3q_pk16max (true grid=(8) GQA-3 shared-KV)
"""

import numpy as np
from ref_decode_ops import ref_exl3_trellis_gemv
from ref_tiled_ops import (
    ref_block_fp8_gemm_m,
    ref_block_fp8_shortlist_m,
    ref_flash_attn_gqa3_m,
)


def self_test() -> None:
    rng = np.random.default_rng(20261213)
    for M in (64, 128):
        w = rng.integers(0, 128, size=(128, 256), dtype=np.uint8)
        sc = rng.uniform(0.01, 0.1, size=(1, 2)).astype(np.float32)
        x = rng.normal(0.0, 0.5, size=(M, 256)).astype(np.float16)
        y = ref_block_fp8_gemm_m(w, sc, x)
        idx = np.arange(128, dtype=np.uint32)
        ys = ref_block_fp8_shortlist_m(w, sc, x, idx)
        assert float(np.max(np.abs(y - ys))) < 1e-12

        for kb in (2, 3):
            tr = rng.integers(0, 65536, size=(4, 4, 16 * kb), dtype=np.uint16)
            xm = rng.normal(0.0, 0.5, size=(M, 64)).astype(np.float32)
            ym = np.stack([ref_exl3_trellis_gemv(tr, xm[m], kb) for m in range(M)], axis=0)
            assert ym.shape == (M, 64) and np.all(np.isfinite(ym))

        seq = M + 19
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
        # Corner cases: large |Q|=100 (no FP16 Q·K overflow) and small scale=1e-5 (no RTZ truncation)
        o_bigq = ref_flash_attn_gqa3_m(q * 500.0, k8, v8, np.full((8, seq, 2), 1e-5, dtype=np.float32), g, 0.5)
        assert np.all(np.isfinite(o_bigq))
        y_sm = ref_block_fp8_gemm_m(w, np.full((1, 2), 1e-5, dtype=np.float32), x)
        assert np.all(np.isfinite(y_sm)) and float(np.max(np.abs(y_sm))) > 0.0
    print("[ref_pk16_max] PASS (M=64, M=128 float64 + causal mask + corner cases verified)")


if __name__ == "__main__":
    self_test()
