#!/usr/bin/env python3
"""
ref_phase2.py — Phase 2 CPU float64 reference & safetensors test generator

Validates:
  1. OCP FP8 E4M3FN byte decode + 128x128 Block-FP8 GEMV (matches block_fp8_gemv.s).
  2. NVFP4 E2M1 nibble decode + per-16 FP8 group scale GEMV (matches nvfp4_gemv.s).
  3. Emits a synthetic .safetensors shard matching grant-ai/Inkling-2-Mini-EXL3
     naming conventions to test safetensors_loader.c end-to-end.
"""

import argparse
import json
import struct
import numpy as np

E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def decode_fp8_e4m3fn(u8: np.ndarray) -> np.ndarray:
    """Bit-exact OCP FP8 E4M3FN decode matching DECODE_FP8_E4M3 in block_fp8_gemv.s."""
    u = u8.astype(np.uint32)
    sign = np.where((u & 0x80) != 0, -1.0, 1.0)
    exp = (u >> 3) & 0x0F
    mant = u & 0x07
    normal = np.ldexp(1.0 + mant / 8.0, exp.astype(np.int32) - 7)
    subnormal = (mant.astype(np.float64)) * (2.0 ** -9)
    return sign * np.where(exp == 0, subnormal, normal)


def decode_fp4_e2m1(packed_u8: np.ndarray) -> np.ndarray:
    """Decode packed uint8 (2x E2M1 nibbles/byte, low nibble first) -> float64."""
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    nibs = np.stack([lo, hi], axis=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)
    sign = np.where((nibs & 0x08) != 0, -1.0, 1.0)
    return sign * E2M1_MAG[nibs & 0x07]


def ref_block_fp8_gemv(w_u8: np.ndarray, scales_f32: np.ndarray, x_f16: np.ndarray) -> np.ndarray:
    N, K = w_u8.shape
    assert N % 128 == 0 and K % 128 == 0
    w = decode_fp8_e4m3fn(w_u8).reshape(N // 128, 128, K // 128, 128)
    s = scales_f32.astype(np.float64)[:, None, :, None]
    w_scaled = (w * s).reshape(N, K)
    return (w_scaled @ x_f16.astype(np.float64)).astype(np.float32)


def ref_nvfp4_gemv(
    w_packed_u8: np.ndarray,
    group_scales_u8: np.ndarray,
    x_f16: np.ndarray,
    tensor_scale: float,
) -> np.ndarray:
    N, K_half = w_packed_u8.shape
    K = K_half * 2
    assert K % 256 == 0
    w = decode_fp4_e2m1(w_packed_u8).reshape(N, K // 16, 16)
    gs = decode_fp8_e4m3fn(group_scales_u8).reshape(N, K // 16, 1)
    w_scaled = (w * gs).reshape(N, K)
    return ((w_scaled @ x_f16.astype(np.float64)) * float(tensor_scale)).astype(np.float32)


def write_synthetic_safetensors(out_path: str) -> None:
    """Create a realistic mini-shard mimicking grant-ai/Inkling-2-Mini-EXL3 tensors."""
    rng = np.random.default_rng(20261206)
    tensors = {
        "model.layers.9.attn.wo_ud.weight": (
            "F8_E4M3", [128, 256],
            rng.integers(0, 240, size=(128, 256), dtype=np.uint8).tobytes(),
        ),
        "model.layers.9.attn.wo_ud.weight_scale_inv": (
            "F32", [1, 2],
            np.array([[0.0625, 0.125]], dtype=np.float32).tobytes(),
        ),
        "model.layers.9.mlp.experts.0.down_proj.trellis": (
            "U16", [16, 16],
            rng.integers(0, 65536, size=(16, 16), dtype=np.uint16).tobytes(),
        ),
        "model.layers.9.shared.suh": (
            "F16", [256],
            rng.choice([-1.0, 1.0], size=256).astype(np.float16).tobytes(),
        ),
        "dflash2.layers.0.proj.weight": (
            "U8", [64, 128],
            rng.integers(0, 256, size=(64, 128), dtype=np.uint8).tobytes(),
        ),
    }

    header = {"__metadata__": {"format": "exl3-inkling2-mini", "codebook": "mcg"}}
    offset = 0
    blobs = []
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

    print(f"[ref_phase2] Wrote synthetic shard {out_path} ({len(tensors)} tensors, {8 + len(hdr_bytes) + offset} bytes)")


def run_self_tests() -> None:
    rng = np.random.default_rng(7)

    # 1. Verify FP8 E4M3FN corner values (0, -0, min subnormal 2^-9, 1.0, -1.5)
    test_bytes = np.array([0x00, 0x80, 0x01, 0x38, 0xBC], dtype=np.uint8)
    expected = np.array([0.0, -0.0, 2.0 ** -9, 1.0, -1.5], dtype=np.float64)
    got = decode_fp8_e4m3fn(test_bytes)
    assert np.allclose(got, expected, atol=0.0), f"FP8 decode mismatch: {got} vs {expected}"

    # 2. Verify FP4 E2M1 all 16 nibble codes
    packed = np.array([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=np.uint8)
    got_fp4 = decode_fp4_e2m1(packed)[0]
    exp_fp4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    assert np.allclose(got_fp4, exp_fp4, atol=0.0), f"FP4 decode mismatch: {got_fp4}"

    # 3. Block-FP8 128x128 GEMV smoke test
    w_u8 = rng.integers(0, 240, size=(256, 256), dtype=np.uint8)
    scales = rng.uniform(0.01, 0.25, size=(2, 2)).astype(np.float32)
    x = rng.standard_normal(256).astype(np.float16)
    y_fp8 = ref_block_fp8_gemv(w_u8, scales, x)
    assert y_fp8.shape == (256,) and np.all(np.isfinite(y_fp8))

    # 4. NVFP4 GEMV smoke test
    w_p = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    gs = rng.integers(0x20, 0x48, size=(64, 16), dtype=np.uint8)
    y_fp4 = ref_nvfp4_gemv(w_p, gs, x, 0.5)
    assert y_fp4.shape == (64,) and np.all(np.isfinite(y_fp4))

    print("[ref_phase2] All Phase 2 self-tests passed (FP8 E4M3FN, FP4 E2M1, Block-FP8 & NVFP4 GEMV OK).")


def emit_fp8_vectors(out_path: str, K_dim: int = 2304, N_dim: int = 3072) -> None:
    rng = np.random.default_rng(20260208)
    # Avoid 0x7F/0xFF NaN codes in random weights
    w_u8 = rng.integers(0, 127, size=(N_dim, K_dim), dtype=np.uint8) | (rng.integers(0, 2, size=(N_dim, K_dim), dtype=np.uint8) << 7)
    scales = rng.uniform(0.01, 0.25, size=(N_dim // 128, K_dim // 128)).astype(np.float32)
    x_f16 = (rng.standard_normal(K_dim) * 0.25).astype(np.float16)
    y_ref = ref_block_fp8_gemv(w_u8, scales, x_f16)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<3I", 0x38504642, K_dim, N_dim))  # "BFP8"
        f.write(w_u8.tobytes())
        f.write(scales.tobytes())
        f.write(x_f16.tobytes())
        f.write(y_ref.tobytes())
    print(f"[ref_phase2] Wrote Block-FP8 vectors {out_path} (K={K_dim}, N={N_dim}, y min={y_ref.min():.4f} max={y_ref.max():.4f})")


def emit_nvfp4_vectors(out_path: str, K_dim: int = 2304, N_dim: int = 1152) -> None:
    rng = np.random.default_rng(20260204)
    w_p = rng.integers(0, 256, size=(N_dim, K_dim // 2), dtype=np.uint8)
    gs = rng.integers(0x20, 0x48, size=(N_dim, K_dim // 16), dtype=np.uint8)
    x_f16 = (rng.standard_normal(K_dim) * 0.25).astype(np.float16)
    tensor_scale = np.float32(0.375)
    y_ref = ref_nvfp4_gemv(w_p, gs, x_f16, float(tensor_scale))
    with open(out_path, "wb") as f:
        f.write(struct.pack("<3If", 0x3450464E, K_dim, N_dim, float(tensor_scale)))  # "NFP4"
        f.write(w_p.tobytes())
        f.write(gs.tobytes())
        f.write(x_f16.tobytes())
        f.write(y_ref.tobytes())
    print(f"[ref_phase2] Wrote NVFP4 vectors {out_path} (K={K_dim}, N={N_dim}, y min={y_ref.min():.4f} max={y_ref.max():.4f})")


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 CPU reference & safetensors generator")
    p.add_argument("--test", action="store_true", help="Run self-tests")
    p.add_argument("--emit-st", type=str, default=None, help="Emit synthetic .safetensors file")
    p.add_argument("--emit-fp8", type=str, default=None, help="Emit Block-FP8 GEMV binary test vectors")
    p.add_argument("--emit-nvfp4", type=str, default=None, help="Emit NVFP4 GEMV binary test vectors")
    args = p.parse_args()

    if args.test or (args.emit_st is None and args.emit_fp8 is None and args.emit_nvfp4 is None):
        run_self_tests()
    if args.emit_st:
        write_synthetic_safetensors(args.emit_st)
    if args.emit_fp8:
        emit_fp8_vectors(args.emit_fp8)
    if args.emit_nvfp4:
        emit_nvfp4_vectors(args.emit_nvfp4)


if __name__ == "__main__":
    main()
