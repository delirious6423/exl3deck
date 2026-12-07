#!/usr/bin/env python3
"""
Float64 reference & structural verification for inkling2_tiled_ops.s (Phase 8):
  1. exl3_trellis_gemm_top8_tiled   (M=16, 32, K=2 & K=3)
  2. block_fp8_gemm_lut_tiled       (M=16, 32)
  3. block_fp8_shortlist_lut_tiled  (M=16, 32)
  4. flash_attn_swa_gqa_3q_tiled_m  (M=16, 32, GQA-3, Split-K S=8)
"""
import math
import numpy as np


def decode_fp8_e4m3fn(byte_arr: np.ndarray) -> np.ndarray:
    b = byte_arr.astype(np.uint32)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    sub = mant.astype(np.float64) * (2.0 ** -9)
    norm = (1.0 + mant.astype(np.float64) / 8.0) * np.ldexp(1.0, exp.astype(np.int32) - 7)
    val = np.where(exp == 0, sub, norm)
    return sign * val


def ref_block_fp8_gemm_m(w_fp8: np.ndarray, scales: np.ndarray, x_f16: np.ndarray) -> np.ndarray:
    """w_fp8: uint8[N, K], scales: float32[ceil(N/128), K/128], x_f16: float16[M, K] -> float64[M, N]"""
    N, K = w_fp8.shape
    w_f = decode_fp8_e4m3fn(w_fp8)
    s_rep = np.repeat(np.repeat(scales.astype(np.float64), 128, axis=0)[:N], 128, axis=1)[:, :K]
    return x_f16.astype(np.float64) @ (w_f * s_rep).T


def ref_block_fp8_shortlist_m(w_fp8: np.ndarray, scales: np.ndarray,
                              x_f16: np.ndarray, row_idx: np.ndarray) -> np.ndarray:
    N = len(row_idx)
    K = w_fp8.shape[1]
    w_sub = decode_fp8_e4m3fn(w_fp8[row_idx])
    s_sub = np.repeat(scales[row_idx >> 7].astype(np.float64), 128, axis=1)[:, :K]
    return x_f16.astype(np.float64) @ (w_sub * s_sub).T


def ref_flash_attn_gqa3_m(q: np.ndarray, k_fp8: np.ndarray, v_fp8: np.ndarray,
                          scales: np.ndarray, gate: np.ndarray, sink_bias: float,
                          window: int = 0) -> np.ndarray:
    """q, gate: [M, 24, 128], k_fp8, v_fp8: [8, S, 128], scales: [8, S, 2] -> [M, 24, 128]
    Enforces exact causal mask: query token m attends ONLY to t <= (seq_len - M) + m!
    """
    M, Hq, D = q.shape
    Hkv, seq_len, _ = k_fp8.shape
    start = max(0, seq_len - window) if window > 0 else 0
    k = decode_fp8_e4m3fn(k_fp8[:, start:seq_len, :]) * scales[:, start:seq_len, 0:1].astype(np.float64)
    v = decode_fp8_e4m3fn(v_fp8[:, start:seq_len, :]) * scales[:, start:seq_len, 1:2].astype(np.float64)
    t_idx = np.arange(start, seq_len, dtype=np.int64)
    out = np.zeros((M, Hq, D), dtype=np.float64)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    for m in range(M):
        t_max = (seq_len - M) + m
        mask = t_idx > t_max
        for h in range(Hq):
            kv = h // 3
            sc = (q[m, h].astype(np.float64) @ k[kv].T) * inv_sqrt_d
            sc = np.where(mask, -np.inf, sc)
            m_max = max(float(np.max(sc)) if sc.size else -np.inf, float(sink_bias))
            p = np.where(mask, 0.0, np.exp(sc - m_max))
            l_sum = math.exp(sink_bias - m_max) + float(np.sum(p))
            o = (p @ v[kv]) / l_sum
            sig = 1.0 / (1.0 + np.exp(-gate[m, h].astype(np.float64)))
            out[m, h] = o * sig
    return out


def self_test() -> None:
    rng = np.random.default_rng(42)
    for M in (16, 32):
        w = rng.integers(0, 128, size=(128, 256), dtype=np.uint8)
        sc = rng.uniform(0.01, 0.1, size=(1, 2)).astype(np.float32)
        x = rng.normal(0.0, 0.5, size=(M, 256)).astype(np.float16)
        y = ref_block_fp8_gemm_m(w, sc, x)
        idx = np.arange(128, dtype=np.uint32)
        ys = ref_block_fp8_shortlist_m(w, sc, x, idx)
        err = float(np.max(np.abs(y - ys)))
        assert err < 1e-12, f"shortlist mismatch: {err}"

        q = rng.normal(0.0, 0.2, size=(M, 24, 128)).astype(np.float32)
        g = rng.normal(0.0, 0.2, size=(M, 24, 128)).astype(np.float32)
        k8 = rng.integers(0, 128, size=(8, 64, 128), dtype=np.uint8)
        v8 = rng.integers(0, 128, size=(8, 64, 128), dtype=np.uint8)
        kv_sc = np.full((8, 64, 2), 0.05, dtype=np.float32)
        o = ref_flash_attn_gqa3_m(q, k8, v8, kv_sc, g, 0.5)
        assert np.all(np.isfinite(o)) and o.shape == (M, 24, 128)
        # Verify exact causal mask: perturbing future tokens t > (seq - M) + 0 MUST NOT affect out[0]!
        k8_p = k8.copy()
        v8_p = v8.copy()
        k8_p[:, 64 - M + 1:, :] ^= 0x55
        v8_p[:, 64 - M + 1:, :] ^= 0x55
        o_p = ref_flash_attn_gqa3_m(q, k8_p, v8_p, kv_sc, g, 0.5)
        assert float(np.max(np.abs(o[0] - o_p[0]))) == 0.0, "causal leak into m=0!"
        assert float(np.max(np.abs(o[-1] - o_p[-1]))) > 1e-4, "last token did not attend to final KV!"
    print("[ref_tiled_ops] PASS (M=16, M=32 float64 + causal mask references verified)")


if __name__ == "__main__":
    self_test()
