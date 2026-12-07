#!/usr/bin/env python3
"""
ref_milestone3.py — CPU float64 reference & tests for Milestone 3 kernels:
  1. EXL3 mcg with 256-entry Gaussian LUT + dual suh/svh 16-pt WHT GEMV
  2. Fused GQA (24 Q / 8 KV) online-softmax Flash-Attention over FP8 KV cache
     with 1024-token SWA mask, learned attention sink, and sigmoid output gate
  3. Fused SwiGLU (silu(gate) * up -> FP16)
"""

import argparse
import math
import struct
import numpy as np
from ref_exl3_mcg import wht16_butterfly, DEFAULT_MCG_MULT
from ref_phase2 import decode_fp8_e4m3fn


def build_gauss_lut_256() -> np.ndarray:
    """256-entry standard normal quantile LUT for EXL3 mcg top-8-bit index."""
    # Inverse error function via Acklam rational approximation (zero scipy dep)
    p = (np.arange(256, dtype=np.float64) + 0.5) / 256.0
    # Standard Beasley-Springer-Moro / Acklam approximation for Phi^-1(p)
    a = [-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00]
    b = [-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    out = np.empty_like(p)
    for i, pi in enumerate(p):
        if pi < plow:
            q = math.sqrt(-2.0 * math.log(pi))
            out[i] = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                     ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
        elif pi <= phigh:
            q = pi - 0.5
            r = q * q
            out[i] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
                     (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
        else:
            q = math.sqrt(-2.0 * math.log(1.0 - pi))
            out[i] = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                      ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    return out.astype(np.float32)


def ref_exl3_dual_wht_gemv(
    w_bytes: bytes,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    gauss_lut: np.ndarray,
    x_f16: np.ndarray,
    K_dim: int,
    N_dim: int,
    k_bits: int,
    mcg_mult: int = DEFAULT_MCG_MULT,
) -> np.ndarray:
    K_tiles = K_dim // 16
    N_tiles = N_dim // 16
    tile_bytes = 2 * k_bits
    raw = np.frombuffer(w_bytes, dtype=np.uint8).reshape(N_dim, K_tiles, tile_bytes)
    padded = np.zeros((N_dim, K_tiles, 8), dtype=np.uint8)
    padded[:, :, :tile_bytes] = raw
    packed_u64 = padded.view(np.uint64).reshape(N_dim, K_tiles)

    x_wht = wht16_butterfly((x_f16.astype(np.float64) * suh_f16.astype(np.float64)).reshape(K_tiles, 16))
    lanes = np.arange(16, dtype=np.uint64)
    states = (packed_u64[..., None] >> (lanes * np.uint64(k_bits))) & np.uint64(0xFFFF)
    lut_idx = ((states.astype(np.uint32) * np.uint32(mcg_mult)).astype(np.uint32) >> 24) & 0xFF
    w_gauss = gauss_lut[lut_idx].astype(np.float64)

    pre_y = np.einsum("nkl,kl->n", w_gauss, x_wht, optimize=True).reshape(N_tiles, 16)
    y_wht = wht16_butterfly(pre_y).reshape(N_dim)
    return (y_wht * svh_f16.astype(np.float64)).astype(np.float32)


def ref_flash_attn_swa_gqa(
    q: np.ndarray,           # (24, 128) fp32
    k_fp8: np.ndarray,       # (8, seq, 128) uint8
    v_fp8: np.ndarray,       # (8, seq, 128) uint8
    kv_scales: np.ndarray,   # (8, seq, 2) fp32
    gate: np.ndarray,        # (24, 128) fp32
    swa_window: int,
    sink_logit: float,
) -> np.ndarray:
    seq_len = k_fp8.shape[1]
    start = max(0, seq_len - swa_window) if swa_window > 0 else 0
    scale = 1.0 / math.sqrt(128.0)
    out = np.zeros((24, 128), dtype=np.float64)

    for qh in range(24):
        kvh = qh // 3
        qf = q[qh].astype(np.float64) * scale
        kf = decode_fp8_e4m3fn(k_fp8[kvh, start:seq_len]) * kv_scales[kvh, start:seq_len, 0:1]
        vf = decode_fp8_e4m3fn(v_fp8[kvh, start:seq_len]) * kv_scales[kvh, start:seq_len, 1:2]
        scores = kf @ qf  # (T,)
        # Include learned attention sink (contributes exp(sink - m) to denominator, 0 to value)
        m = max(float(sink_logit), float(np.max(scores)))
        p = np.exp(scores - m)
        denom = math.exp(sink_logit - m) + float(np.sum(p))
        ctx = (p @ vf) / denom
        sig = 1.0 / (1.0 + np.exp(-gate[qh].astype(np.float64)))
        out[qh] = ctx * sig
    return out.astype(np.float32)


def run_tests() -> None:
    rng = np.random.default_rng(2026)

    # 1. Gaussian LUT symmetry & variance (~1.0)
    lut = build_gauss_lut_256()
    assert abs(float(np.mean(lut))) < 1e-6, f"LUT mean not zero: {np.mean(lut)}"
    assert abs(float(np.std(lut)) - 1.0) < 0.03, f"LUT std drift: {np.std(lut)}"
    assert np.allclose(lut, -lut[::-1], atol=1e-5)

    # 2. Dual-WHT EXL3 mcg GEMV (K=2 and K=3)
    for k_bits in (2, 3):
        K, N = 256, 64
        w_bytes = rng.integers(0, 256, size=N * (K // 16) * 2 * k_bits, dtype=np.uint8).tobytes()
        suh = rng.choice([-1.0, 1.0], size=K).astype(np.float16)
        svh = rng.choice([-1.0, 1.0], size=N).astype(np.float16)
        x = rng.standard_normal(K).astype(np.float16)
        y = ref_exl3_dual_wht_gemv(w_bytes, suh, svh, lut, x, K, N, k_bits)
        assert y.shape == (N,) and np.all(np.isfinite(y))

    # 3. Flash-Attention GQA (both SWA=16 and full=0) with FP8 KV + sink + gate
    seq = 48
    q = rng.standard_normal((24, 128)).astype(np.float32)
    k_fp8 = rng.integers(0, 126, size=(8, seq, 128), dtype=np.uint8)
    v_fp8 = rng.integers(0, 126, size=(8, seq, 128), dtype=np.uint8)
    kv_s = rng.uniform(0.05, 0.25, size=(8, seq, 2)).astype(np.float32)
    gate = rng.standard_normal((24, 128)).astype(np.float32)
    o_swa = ref_flash_attn_swa_gqa(q, k_fp8, v_fp8, kv_s, gate, swa_window=16, sink_logit=0.5)
    o_full = ref_flash_attn_swa_gqa(q, k_fp8, v_fp8, kv_s, gate, swa_window=0, sink_logit=0.5)
    assert o_swa.shape == (24, 128) and np.all(np.isfinite(o_swa))
    assert o_full.shape == (24, 128) and np.all(np.isfinite(o_full))
    assert not np.allclose(o_swa, o_full)

    # 4. SwiGLU
    g = rng.standard_normal(1152).astype(np.float32)
    u = rng.standard_normal(1152).astype(np.float32)
    sw = ((g / (1.0 + np.exp(-g))) * u).astype(np.float16)
    assert sw.shape == (1152,) and np.all(np.isfinite(sw))

    print("[ref_milestone3] All Milestone 3 tests passed (Gaussian LUT, dual-WHT EXL3, GQA SWA/full Flash-Attn, SwiGLU).")


def emit_attn_vectors(out_path: str, seq_len: int = 128, swa_window: int = 64, sink_logit: float = 0.5) -> None:
    rng = np.random.default_rng(20260301)
    q = (rng.standard_normal((24, 128)) * 0.25).astype(np.float32)
    k_fp8 = rng.integers(0, 126, size=(8, seq_len, 128), dtype=np.uint8)
    v_fp8 = rng.integers(0, 126, size=(8, seq_len, 128), dtype=np.uint8)
    kv_s = rng.uniform(0.05, 0.25, size=(8, seq_len, 2)).astype(np.float32)
    gate = (rng.standard_normal((24, 128)) * 0.5).astype(np.float32)
    out_ref = ref_flash_attn_swa_gqa(q, k_fp8, v_fp8, kv_s, gate, swa_window=swa_window, sink_logit=sink_logit)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<3If", 0x4E545441, seq_len, swa_window, float(sink_logit)))  # "ATTN"
        f.write(q.tobytes())
        f.write(k_fp8.tobytes())
        f.write(v_fp8.tobytes())
        f.write(kv_s.tobytes())
        f.write(gate.tobytes())
        f.write(out_ref.tobytes())
    print(f"[ref_milestone3] Wrote Flash-Attn vectors {out_path} (seq={seq_len}, swa={swa_window}, "
          f"out min={out_ref.min():.4f} max={out_ref.max():.4f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Milestone 3 CPU reference & vector generator")
    p.add_argument("--test", action="store_true")
    p.add_argument("--emit-attn", type=str, default=None)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--swa", type=int, default=64)
    args = p.parse_args()
    if args.test or args.emit_attn is None:
        run_tests()
    if args.emit_attn:
        emit_attn_vectors(args.emit_attn, seq_len=args.seq, swa_window=args.swa)
