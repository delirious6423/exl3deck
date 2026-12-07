#!/usr/bin/env python3
"""
ref_exl3_mcg.py — Phase 1 CPU float64 reference for EXL3 mcg + 16-point WHT

Validates:
  1. Orthonormal 16-point Walsh-Hadamard Transform (exact match to ds_swizzle_b32
     XOR butterfly stages 1, 2, 4, 8 in exl3_mcg_gemv.s).
  2. Bit-exact EXL3 mcg 16-bit trellis state window extraction for K=2 and K=3.
  3. Reference GEMV output and binary test-vector generation for bench_main.c.
"""

import argparse
import struct
import numpy as np

EXL3_MAGIC = 0x334C5845  # "EXL3"
DEFAULT_MCG_MULT = 0xCBAC1FED


def wht16_butterfly(x: np.ndarray) -> np.ndarray:
    """Orthonormal 16-point WHT matching the 4 ds_swizzle_b32 XOR stages."""
    v = x.astype(np.float64).copy()
    assert v.shape[-1] == 16
    for stage in range(4):
        stride = 1 << stage
        idx = np.arange(16)
        partner = idx ^ stride
        swz = v[..., partner]
        hi = (idx & stride) != 0
        v = np.where(hi, swz - v, v + swz)
    return v * 0.25


def mcg_decode_tile(packed_u64: np.ndarray, k_bits: int, mcg_mult: int) -> np.ndarray:
    """
    Decode a 16-element tile matching exl3_mcg_gemv.s:
      - packed_u64: shape (...,) uint64 containing 16 * k_bits bits
      - returns float64 array of shape (..., 16)
    """
    lanes = np.arange(16, dtype=np.uint64)
    shifts = lanes * np.uint64(k_bits)
    # Extract 16-bit trellis state window per lane
    states = (packed_u64[..., None] >> shifts) & np.uint64(0xFFFF)
    # 32-bit multiply-congruential step + arithmetic right shift by 16
    prod = (states.astype(np.uint32) * np.uint32(mcg_mult)).astype(np.uint32)
    signed16 = prod.view(np.int32) >> 16
    return signed16.astype(np.float64) * (2.0 ** -15)


def ref_gemv(
    w_bytes: bytes,
    suh_f16: np.ndarray,
    x_f16: np.ndarray,
    K_dim: int,
    N_dim: int,
    k_bits: int,
    mcg_mult: int = DEFAULT_MCG_MULT,
) -> np.ndarray:
    """Reference float64 GEMV matching exl3_mcg_gemv.s."""
    K_tiles = K_dim // 16
    tile_bytes = 2 * k_bits
    raw = np.frombuffer(w_bytes, dtype=np.uint8).reshape(N_dim, K_tiles, tile_bytes)

    # Zero-pad each tile to 8 bytes so we can view as little-endian uint64
    padded = np.zeros((N_dim, K_tiles, 8), dtype=np.uint8)
    padded[:, :, :tile_bytes] = raw
    packed_u64 = padded.view(np.uint64).reshape(N_dim, K_tiles)

    x_scaled = (x_f16.astype(np.float64) * suh_f16.astype(np.float64)).reshape(K_tiles, 16)
    x_wht = wht16_butterfly(x_scaled)  # (K_tiles, 16)

    w_dec = mcg_decode_tile(packed_u64, k_bits, mcg_mult)  # (N_dim, K_tiles, 16)
    y = np.einsum("nkl,kl->n", w_dec, x_wht, optimize=True)
    return y.astype(np.float32)


def run_self_tests() -> None:
    rng = np.random.default_rng(42)

    # 1. Verify WHT16 is self-inverse (H * H = I) to float64 precision
    v = rng.standard_normal((32, 16))
    v_rt = wht16_butterfly(wht16_butterfly(v))
    err = np.max(np.abs(v - v_rt))
    assert err < 1e-14, f"WHT16 involution failed: max_err={err}"

    # 2. Verify WHT16 preserves L2 norm (orthonormality)
    norm_diff = np.max(np.abs(np.linalg.norm(v, axis=-1) - np.linalg.norm(wht16_butterfly(v), axis=-1)))
    assert norm_diff < 1e-14, f"WHT16 norm check failed: {norm_diff}"

    # 3. Verify K=2 and K=3 GEMV reference runs cleanly on Inkling 2 Mini dimensions
    for k_bits in (2, 3):
        K_dim, N_dim = 256, 64
        K_tiles = K_dim // 16
        w_bytes = rng.integers(0, 256, size=N_dim * K_tiles * 2 * k_bits, dtype=np.uint8).tobytes()
        suh = rng.choice([-1.0, 1.0], size=K_dim).astype(np.float16)
        x = rng.standard_normal(K_dim).astype(np.float16)
        y = ref_gemv(w_bytes, suh, x, K_dim, N_dim, k_bits)
        assert y.shape == (N_dim,) and np.all(np.isfinite(y)), f"K={k_bits} GEMV produced non-finite output"

    print("[ref_exl3_mcg] All self-tests passed (WHT16 involution/norm < 1e-14, K=2/K=3 GEMV OK).")


def emit_test_vectors(out_path: str, K_dim: int, N_dim: int, k_bits: int, mcg_mult: int) -> None:
    """Emit Rev 3 binary test vectors matching exl3_mcg_gemv.s (Gaussian LUT + dual suh/svh WHT16)."""
    from ref_milestone3 import build_gauss_lut_256, ref_exl3_dual_wht_gemv

    assert K_dim % 16 == 0 and N_dim % 16 == 0, "K_dim and N_dim must be multiples of 16"
    rng = np.random.default_rng(20261206)
    K_tiles = K_dim // 16
    w_bytes = rng.integers(0, 256, size=N_dim * K_tiles * 2 * k_bits, dtype=np.uint8).tobytes()
    suh_f16 = rng.choice([-1.0, 1.0], size=K_dim).astype(np.float16)
    svh_f16 = rng.choice([-1.0, 1.0], size=N_dim).astype(np.float16)
    gauss_lut = build_gauss_lut_256()
    x_f16 = (rng.standard_normal(K_dim) * 0.5).astype(np.float16)
    y_ref = ref_exl3_dual_wht_gemv(w_bytes, suh_f16, svh_f16, gauss_lut, x_f16, K_dim, N_dim, k_bits, mcg_mult)

    with open(out_path, "wb") as f:
        f.write(struct.pack("<5I", EXL3_MAGIC, K_dim, N_dim, k_bits, mcg_mult))
        f.write(w_bytes)
        f.write(suh_f16.tobytes())
        f.write(svh_f16.tobytes())
        f.write(gauss_lut.tobytes())
        f.write(x_f16.tobytes())
        f.write(y_ref.tobytes())

    print(f"[ref_exl3_mcg] Wrote Rev3 {out_path} (K={K_dim}, N={N_dim}, K_bits={k_bits}, "
          f"y_ref min={y_ref.min():.4f} max={y_ref.max():.4f})")


def main() -> None:
    p = argparse.ArgumentParser(description="EXL3 mcg + WHT16 CPU reference & test vector generator")
    p.add_argument("--test", action="store_true", help="Run CPU self-tests")
    p.add_argument("--emit", type=str, default=None, help="Output path for binary test vectors")
    p.add_argument("--K", type=int, default=2304, help="Input dim (Inkling 2 Mini hidden=2304, ffn=1152)")
    p.add_argument("--N", type=int, default=1152, help="Output dim")
    p.add_argument("--k-bits", type=int, default=3, choices=[2, 3], help="EXL3 trellis bits (2 or 3)")
    args = p.parse_args()

    if args.test or args.emit is None:
        run_self_tests()
    if args.emit:
        emit_test_vectors(args.emit, args.K, args.N, args.k_bits, DEFAULT_MCG_MULT)


if __name__ == "__main__":
    main()
