# Contributing to `exl3deck`

Thank you for your interest in contributing! `exl3deck` is a bare-metal RDNA 2 (`gfx1033`) universal EXL3 inference engine for Steam Deck (starting with Inkling 2 Mini), licensed under the **Apache License 2.0**.

## Development Environment

On SteamOS (where the root filesystem is read-only), we recommend developing inside an Arch Linux Distrobox with `/dev/dri` passthrough:

```bash
distrobox create --name dev-gfx1033 --image archlinux:latest --additional-flags '--device=/dev/dri'
distrobox enter dev-gfx1033 -- sudo pacman -Syu --needed make llvm lld gcc libdrm pkgconf python-numpy
```

On standard Arch Linux or another Linux distribution with `llvm-mc`, `ld.lld`, `llvm-objcopy`, `llvm-objdump`, `gcc`, `libdrm`, and `python3` + `numpy`, you can build directly on the host.

## Building and Verification

All build and test targets live in `src/Makefile`:

```bash
cd src
make all             # Assemble all 16 gfx1033 .s modules and build C11 binaries
make verify-kernels  # Run static ISA, zero-spill, VGPR/SGPR, and 32-bank LDS audits
make test-cpu        # Run float64 reference decoders, safetensors/tokenizer tests, and dry-run
make test-gpu        # Run live gfx1033 PM4 microbenchmarks and kernel verification (requires /dev/dri/renderD*)
```

For end-to-end Needle-in-a-Haystack (NIAH) and speculative-decoding parity evaluation:

```bash
python3 src/eval_niah.py --dry-run
python3 src/eval_niah.py --model-dir ~/models/Inkling-2-Mini-EXL3 --contexts 2048,8192 --depths 0.5 --compare-spec
```

## Assembly & Kernel Guidelines

When adding or modifying `gfx1033` (RDNA 2 Wave32) assembly kernels in `src/*.s`:

1. **Zero scratch spills:** `scratch_load*`, `scratch_store*`, `flat_load*`, and `flat_store*` are strictly forbidden and rejected by `make verify-kernels`.
2. **RDNA 2 ISA only:** Do not emit RDNA 3+ instructions (`v_wmma*`, `global_load_tr*`, `ds_load_tr*`, `v_dot4_f32_fp8*`).
3. **Register budgets:**
   - Decode / auxiliary / FP8 / NVFP4 kernels: **≤ 64 VGPRs/wave**
   - Compute-roof GEMM / Flash-Attention kernels: **≤ 128 VGPRs/wave**
   - SGPRs: **≤ 106 SGPRs**
   - Keep `gfx_kernel_load_elf(...)` declarations in `src/inkling2_cli.c` in sync with actual disassembled register counts (`make verify-kernels` enforces `used <= hw_alloc`).
4. **256-byte symbol alignment:** All PM4 entry points must be 256-byte aligned for `COMPUTE_PGM_LO`.
5. **L2 cache hygiene:** Streaming expert weight loads (`EXL3`) should use `slc` (non-temporal) to avoid evicting activations, KV cache, and `suh`/`svh` scales from Van Gogh's ~1 MB L2 cache.
6. **Bit-exact / tolerance verification:** Add or update the corresponding `src/ref_*.py` reference script whenever introducing a new kernel or math path.
7. **Default-safe opt-ins:** Any lossy optimization (e.g., in-place requantization, early loop exit, top-p expert pruning, relaxed speculative acceptance) must be opt-in and **OFF by default**, preserving bit-exact baseline behavior.

## Pull Requests

1. Fork the repository and create a topic branch from `main`.
2. Ensure `make all`, `make verify-kernels`, and `make test-cpu` pass cleanly with zero warnings or hard errors.
3. If your change affects GPU kernels or performance, include before/after telemetry (prefill ms, decode tok/s, NIAH recall, or `verify-kernels` output) in your PR description.
4. By submitting a pull request, you agree that your contribution is licensed under the [Apache License, Version 2.0](LICENSE).
