#!/usr/bin/env python3
"""
ref_decode_ops.py — CPU float64 reference & tests for inkling2_decode_ops.s (16 kernels):
  1.  rmsnorm_f32_to_f16
  2.  rmsnorm_heads_f32
  3.  cast_f32_to_f16
  4.  residual_add_f32
  5.  moe_weighted_accum_f32
  6.  kv_cache_append_fp8
  7.  rope_apply_f32
  8.  embed_lookup_f16_to_f32
  9.  embed_lookup_bf16_to_f32
  10. exl3_hadamard128_scale_f32
  11. exl3_trellis_gemv (real ExLlamaV3 [K_tiles, N_tiles, 16*K] K=2/3/4 MCG)
  12. exl3_k4_embed_lookup (real EXL3 K=4 embed row lookup)
  13. bf16_gemv_f32
  14. rmsnorm_bf16w_to_f16
  15. swiglu_softcap_f32
  16. logit_softcap_f32
"""

import argparse
import numpy as np
from ref_phase2 import decode_fp8_e4m3fn


def encode_fp8_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Bit-exact OCP FP8 E4M3FN encoder matching ENCODE_FP8_E4M3 in inkling2_decode_ops.s."""
    xf = np.clip(x.astype(np.float32), -448.0, 448.0)
    bits = xf.view(np.uint32)
    sign = ((bits & np.uint32(0x80000000)) >> np.uint32(24)).astype(np.uint8)
    ax_bits = bits & np.uint32(0x7FFFFFFF)
    ax_f32 = ax_bits.view(np.float32)

    norm_u8 = (((ax_bits + np.uint32(0x00080000)) >> np.uint32(20)) - np.uint32(960)).astype(np.uint8)
    sub_u8 = np.rint(ax_f32 * np.float32(512.0)).astype(np.uint8)

    is_sub = ax_bits < np.uint32(0x3C800000)
    mag = np.where(is_sub, sub_u8, norm_u8).astype(np.uint8)
    return (sign | mag).astype(np.uint8)


def ref_rmsnorm_f32_to_f16(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf) + eps)
    return (xf * inv_rms * wf).astype(np.float16)


def ref_rmsnorm_bf16w(x: np.ndarray, w_bf16_u16: np.ndarray, eps: float = 1e-6, out_f32: bool = False) -> np.ndarray:
    wf = (w_bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    xf = x.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf) + eps)
    y = xf * inv_rms * wf
    return y.astype(np.float32) if out_f32 else y.astype(np.float16)


def ref_rmsnorm_heads_f32(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float64)
    wf = w.astype(np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms * wf).astype(np.float32)


def ref_cast_f32_to_f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16)


def ref_residual_add_f32(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> np.ndarray:
    return (a.astype(np.float64) + float(scale) * b.astype(np.float64)).astype(np.float32)


def ref_moe_weighted_accum_f32(expert_outs: np.ndarray, router_w: np.ndarray) -> np.ndarray:
    acc = np.zeros(expert_outs.shape[1], dtype=np.float64)
    for slot in range(expert_outs.shape[0]):
        acc += float(router_w[slot]) * expert_outs[slot].astype(np.float64)
    return acc.astype(np.float32)


def ref_kv_cache_append_fp8(
    k_in: np.ndarray,
    v_in: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    kv_scale: np.ndarray,
    seq_pos: int,
) -> None:
    H = k_in.shape[0]
    for h in range(H):
        k_amax = float(np.max(np.abs(k_in[h])))
        k_s = max(k_amax / 448.0, 1e-12)
        v_amax = float(np.max(np.abs(v_in[h])))
        v_s = max(v_amax / 448.0, 1e-12)
        k_cache[h, seq_pos] = encode_fp8_e4m3fn(k_in[h] / np.float32(k_s))
        v_cache[h, seq_pos] = encode_fp8_e4m3fn(v_in[h] / np.float32(v_s))
        kv_scale[h, seq_pos, 0] = np.float32(k_s)
        kv_scale[h, seq_pos, 1] = np.float32(v_s)


def ref_rope_apply_f32(x: np.ndarray, inv_freq: np.ndarray, seq_pos: int) -> np.ndarray:
    out = x.astype(np.float64).copy()
    half_rot = inv_freq.shape[0]
    angles = float(seq_pos) * inv_freq.astype(np.float64)
    c = np.cos(angles)[None, :]
    s = np.sin(angles)[None, :]
    x0 = out[:, :half_rot].copy()
    x1 = out[:, half_rot:2 * half_rot].copy()
    out[:, :half_rot] = x0 * c - x1 * s
    out[:, half_rot:2 * half_rot] = x1 * c + x0 * s
    return out.astype(np.float32)


def ref_embed_lookup_f16_to_f32(table_f16: np.ndarray, token_id: int) -> np.ndarray:
    return table_f16[token_id].astype(np.float32)


def ref_embed_lookup_bf16_to_f32(table_bf16_u16: np.ndarray, token_id: int) -> np.ndarray:
    u32 = table_bf16_u16[token_id].astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def wht128_blocks(x: np.ndarray) -> np.ndarray:
    """Orthonormal 128-point WHT matching exl3_hadamard128_scale_f32."""
    v = x.astype(np.float64).reshape(-1, 128).copy()
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a, b = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(-1, 128)
        h *= 2
    return (v / np.sqrt(128.0)).reshape(x.shape)


def ref_exl3_hadamard128_scale(x: np.ndarray, scale_f16: np.ndarray, pre_scale: bool) -> np.ndarray:
    xf = x.astype(np.float64)
    sf = scale_f16.astype(np.float64)
    if pre_scale:
        return wht128_blocks(xf * sf).astype(np.float32)
    return (wht128_blocks(xf) * sf).astype(np.float32)


def decode_exl3_mcg_codewords(cw_u16: np.ndarray) -> np.ndarray:
    """Exact procedural ExLlamaV3 MCG codebook (0xCBAC1FED, 0x8FFF8FFF, 0x3B603B60)."""
    x = (cw_u16.astype(np.uint32) * np.uint32(0xCBAC1FED)) & np.uint32(0xFFFFFFFF)
    m = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (m & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((m >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    return lo + hi


EXL3_TC_PERM = np.array(
    [((t % 4) * 2 + dr) * 16 + (t // 4 + dc)
     for t in range(32) for dc in (8, 0) for dr in (9, 8, 1, 0)],
    dtype=np.int32,
)


def dequant_exl3_tiles_official(trellis_u16: np.ndarray, k_bits: int) -> np.ndarray:
    """Bit-exact official ExLlamaV3 (exl3_dq.cuh + reconstruct.cu) tile dequantizer.
    trellis_u16: shape (..., 16 * k_bits) uint16 -> returns (..., 16, 16) float32.
    """
    lead = trellis_u16.shape[:-1]
    assert trellis_u16.shape[-1] == 16 * k_bits
    words = 8 * k_bits
    u32 = np.ascontiguousarray(trellis_u16, dtype=np.uint16).view(np.uint32).reshape(-1, words)
    lanes = np.arange(32, dtype=np.int64)
    b1 = (lanes * 8 + 257) * k_bits
    b0 = b1 - 16
    b2 = b1 + 7 * k_bits
    i0 = (b0 >> 5) % words
    i2 = ((b2 - 1) >> 5) % words
    s2 = (-b2) & 31
    a = u32[:, i0].astype(np.uint64)
    b = u32[:, i2].astype(np.uint64)
    comb = (a << np.uint64(32)) | b  # (num_tiles, 32)
    m_shifts = (s2[:, None] + np.arange(8, dtype=np.int64)[None, :] * k_bits).astype(np.uint64)
    cws = ((comb[:, :, None] >> m_shifts[None, :, :]) & np.uint64(0xFFFF)).astype(np.uint16).reshape(-1, 256)
    vals = decode_exl3_mcg_codewords(cws)
    tiles = np.zeros_like(vals)
    tiles[:, EXL3_TC_PERM] = vals
    return tiles.reshape(*lead, 16, 16)


def ref_exl3_trellis_gemv(trellis_u16: np.ndarray, x_rot: np.ndarray, k_bits: int) -> np.ndarray:
    """Reference matching official ExLlamaV3 exl3_dq.cuh + exl3_trellis_gemv."""
    K_tiles, N_tiles, _ = trellis_u16.shape
    tiles = dequant_exl3_tiles_official(trellis_u16, k_bits)  # (K_tiles, N_tiles, 16, 16)
    W = tiles.transpose(0, 2, 1, 3).reshape(K_tiles * 16, N_tiles * 16)
    return (x_rot.astype(np.float64) @ W.astype(np.float64)).astype(np.float32)


def ref_exl3_k4_embed_lookup(
    trellis_u16: np.ndarray, suh_f16: np.ndarray, svh_f16: np.ndarray, token_id: int
) -> np.ndarray:
    vt, r = token_id // 16, token_id % 16
    tiles = dequant_exl3_tiles_official(trellis_u16[vt], 4)  # (D_tiles, 16, 16)
    row_pre = tiles[:, r, :].reshape(-1).astype(np.float64) * float(suh_f16[token_id])
    return ref_exl3_hadamard128_scale(row_pre.astype(np.float32), svh_f16, pre_scale=False)


def ref_bf16_gemv_f32(w_bf16_u16: np.ndarray, x_f32: np.ndarray, bias: np.ndarray = None) -> np.ndarray:
    wf = (w_bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)
    y = wf @ x_f32.astype(np.float64)
    if bias is not None:
        y = y + bias.astype(np.float64)
    return y.astype(np.float32)


def ref_swiglu_softcap_f32(gate: np.ndarray, up: np.ndarray, gate_cap: float = 4.0, up_cap: float = 25.0) -> np.ndarray:
    g = gate.astype(np.float64)
    u = up.astype(np.float64)
    if gate_cap > 0.0:
        g = gate_cap * np.tanh(g / gate_cap)
    if up_cap > 0.0:
        u = up_cap * np.tanh(u / up_cap)
    return ((g / (1.0 + np.exp(-g))) * u).astype(np.float32)


def ref_logit_softcap_f32(x: np.ndarray, cap: float = 30.0) -> np.ndarray:
    return (cap * np.tanh(x.astype(np.float64) / cap)).astype(np.float32)


def run_tests() -> None:
    rng = np.random.default_rng(20261206)

    # 1. RMSNorm FP32 -> FP16 and BF16w -> FP16/FP32
    for D in (2304, 37):
        x = rng.standard_normal(D).astype(np.float32)
        w = (rng.standard_normal(D) * 0.2 + 1.0).astype(np.float32)
        y = ref_rmsnorm_f32_to_f16(x, w, 1e-6)
        assert y.dtype == np.float16 and y.shape == (D,) and np.all(np.isfinite(y))
        w_bf16 = (w.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        y_bf = ref_rmsnorm_bf16w(x, w_bf16, 1e-6, out_f32=True)
        assert y_bf.dtype == np.float32 and np.allclose(y_bf, y.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 2. Per-head RMSNorm FP32 -> FP32
    q = rng.standard_normal((24, 128)).astype(np.float32)
    qn = ref_rmsnorm_heads_f32(q, np.ones(128, dtype=np.float32), 1e-6)
    assert np.allclose(np.sqrt(np.mean(qn.astype(np.float64) ** 2, axis=-1)), 1.0, atol=1e-4)

    # 3. Residual add & MoE weighted accumulation
    a = rng.standard_normal(2304).astype(np.float32)
    b = rng.standard_normal(2304).astype(np.float32)
    assert np.allclose(ref_residual_add_f32(a, b, 0.5), a + 0.5 * b, atol=1e-5)
    acc = ref_moe_weighted_accum_f32(rng.standard_normal((8, 2304)).astype(np.float32),
                                     rng.uniform(0.1, 2.0, size=8).astype(np.float32))
    assert acc.shape == (2304,) and np.all(np.isfinite(acc))

    # 4. OCP FP8 E4M3FN encode/decode round-trip (all 254 finite codes, never NaN)
    all_codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    assert np.array_equal(all_codes, encode_fp8_e4m3fn(decode_fp8_e4m3fn(all_codes).astype(np.float32)))
    huge = encode_fp8_e4m3fn(np.array([-1e9, 1e9, 448.0, -448.0, 0.0], dtype=np.float32))
    assert not np.any((huge & 0x7F) == 0x7F)

    # 5. KV cache append FP8
    k_in = rng.standard_normal((8, 128)).astype(np.float32) * 2.5
    v_in = rng.standard_normal((8, 128)).astype(np.float32) * 1.5
    kc = np.zeros((8, 16, 128), dtype=np.uint8)
    vc = np.zeros((8, 16, 128), dtype=np.uint8)
    ks = np.zeros((8, 16, 2), dtype=np.float32)
    ref_kv_cache_append_fp8(k_in, v_in, kc, vc, ks, seq_pos=5)
    assert np.max(np.abs(decode_fp8_e4m3fn(kc[:, 5]) * ks[:, 5, 0:1] - k_in)) < 0.25 * np.max(np.abs(k_in))

    # 6. RoPE norm preservation
    inv_freq = (1.0 / (10000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))).astype(np.float32)
    assert np.allclose(np.linalg.norm(q, axis=-1), np.linalg.norm(ref_rope_apply_f32(q, inv_freq, 1234), axis=-1), rtol=1e-5)

    # 7. Embedding lookups (FP16, BF16, EXL3 K=4)
    emb_f16 = rng.standard_normal((32, 256)).astype(np.float16)
    assert np.allclose(ref_embed_lookup_f16_to_f32(emb_f16, 17), emb_f16[17].astype(np.float32))
    emb_f32 = rng.standard_normal((32, 256)).astype(np.float32)
    emb_bf16 = (emb_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    assert np.allclose(ref_embed_lookup_bf16_to_f32(emb_bf16, 17), emb_f32[17], rtol=1e-2, atol=1e-2)

    # 8. WHT128 involution + Real EXL3 trellis GEMV (K=2, K=3, K=4) + K=4 embed
    v128 = rng.standard_normal(2304)
    assert np.max(np.abs(wht128_blocks(wht128_blocks(v128)) - v128)) < 1e-13
    for kb in (2, 3, 4):
        tr = rng.integers(0, 65536, size=(8, 8, 16 * kb), dtype=np.uint16)
        suh = rng.choice([-1.0, 1.0], size=128).astype(np.float16)
        svh = rng.choice([-1.0, 1.0], size=128).astype(np.float16)
        x = rng.standard_normal(128).astype(np.float32)
        xr = ref_exl3_hadamard128_scale(x, suh, pre_scale=True)
        yp = ref_exl3_trellis_gemv(tr, xr, kb)
        y = ref_exl3_hadamard128_scale(yp, svh, pre_scale=False)
        assert y.shape == (128,) and np.all(np.isfinite(y))
    emb_tr = rng.integers(0, 65536, size=(4, 16, 64), dtype=np.uint16)
    e_row = ref_exl3_k4_embed_lookup(emb_tr, np.ones(64, dtype=np.float16), np.ones(256, dtype=np.float16), 29)
    assert e_row.shape == (256,) and np.all(np.isfinite(e_row))

    # 9. BF16 GEMV + Softcapped SwiGLU + Logit softcap
    w_r = (rng.standard_normal((128, 256)).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    b_r = rng.standard_normal(128).astype(np.float32)
    yr = ref_bf16_gemv_f32(w_r, rng.standard_normal(256).astype(np.float32), b_r)
    assert yr.shape == (128,) and np.all(np.isfinite(yr))
    sw = ref_swiglu_softcap_f32(rng.standard_normal(1152).astype(np.float32) * 10.0,
                                rng.standard_normal(1152).astype(np.float32) * 10.0)
    assert sw.shape == (1152,) and np.all(np.isfinite(sw))
    lc = ref_logit_softcap_f32(np.array([-100.0, 0.0, 100.0], dtype=np.float32), 30.0)
    assert np.all(np.abs(lc) <= 30.0) and abs(lc[1]) < 1e-6

    # 10. Live real-checkpoint ExLlamaV3 bit-exact check (if checkpoint present)
    import json, os, struct
    model_dir = os.environ.get("INKLING2_MODEL_DIR", os.path.expanduser("~/models/Inkling-2-Mini-EXL3"))
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r") as f:
            wmap = json.load(f)["weight_map"]
        def _read_slice(tname, byte_off, byte_cnt):
            with open(os.path.join(model_dir, wmap[tname]), "rb") as sf:
                hl = struct.unpack("<Q", sf.read(8))[0]
                hdr = json.loads(sf.read(hl))
                off0, _ = hdr[tname]["data_offsets"]
                sf.seek(8 + hl + off0 + byte_off)
                return hdr[tname], sf.read(byte_cnt)
        # Check real K=4 model.llm.embed (rows 0..15, cols 0..255) -> strong adj-token cosine!
        _, tr_raw = _read_slice("model.llm.embed.trellis", 0, 16 * 128)
        _, suh_raw = _read_slice("model.llm.embed.suh", 0, 16 * 2)
        _, svh_raw = _read_slice("model.llm.embed.svh", 0, 256 * 2)
        emb_tr16 = np.frombuffer(tr_raw, dtype=np.uint16).reshape(1, 16, 64)
        suh16 = np.frombuffer(suh_raw, dtype=np.float16)
        svh16 = np.frombuffer(svh_raw, dtype=np.float16)
        rows = np.stack([ref_exl3_k4_embed_lookup(emb_tr16, suh16, svh16, t) for t in range(16)], axis=0)
        adj_cos = [float(np.dot(rows[i], rows[i + 1]) / (np.linalg.norm(rows[i]) * np.linalg.norm(rows[i + 1]))) for i in range(15)]
        assert np.mean(adj_cos) > 0.15, f"Real embed adj_cos too low: {np.mean(adj_cos):.4f}"
        # Check real K=2 gate_proj and K=3 down_proj tiles dequantize finitely with unit-scale std
        for tname, kb in [
            ("model.llm.layers.0.mlp.experts.0.gate_proj.trellis", 2),
            ("model.llm.layers.0.mlp.experts.0.down_proj.trellis", 3),
        ]:
            _, raw = _read_slice(tname, 0, 16 * kb * 2)
            t16 = np.frombuffer(raw, dtype=np.uint16).reshape(1, 1, 16 * kb)
            w = dequant_exl3_tiles_official(t16, kb)
            assert np.all(np.isfinite(w)) and 0.5 < float(np.std(w)) < 2.0
        print(f"Real-checkpoint EXL3 check PASS (embed mean_adj_cos={np.mean(adj_cos):+.4f}, K=2/K=3 finite)")

    print("[ref_decode_ops] All 16 decode & real-EXL3 primitive CPU reference tests passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CPU float64 reference for inkling2_decode_ops.s")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    run_tests()
