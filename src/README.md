# `src/` — Engine Runtime, `gfx1033` Kernels & Verification Suite

See the root [README.md](../README.md) for setup, quick start, and full CLI documentation, [SPEC.md](../SPEC.md) for the hardware/memory architecture, and [docs/KERNELS.md](../docs/KERNELS.md) for the complete 16-module assembly inventory.

## Key Components

- **PM4 Submission Layer:** `amdgpu_pm4.h`, `amdgpu_pm4.c` — Bare-metal `libdrm_amdgpu` PM4 compute submission harness (no Vulkan, Mesa/RADV, or ROCm).
- **Inference Runtime:** `inkling2_cli.c`, `inkling2_engine.{c,h}`, `inkling2_forward.{c,h}`, `ngram_drafter.{c,h}` — 12 GiB unified memory planner, 48-virtual-layer looped forward pass, DFlash2 r4 speculative decoding, and adaptive/tree verification.
- **Checkpoint & Tokenizer:** `checkpoint_loader.{c,h}`, `safetensors_loader.{c,h}`, `bpe_tokenizer.{c,h}` — Standalone C11 multi-shard safetensors loader and BPE tokenizer.
- **Assembly Kernels (`*.s`):** 16 hand-written RDNA 2 (`gfx1033`, Wave32) modules assembled with `llvm-mc -mcpu=gfx1033` + `ld.lld`.
- **Verification & Benchmarks:** `bench_main.c`, `test_loader.c`, `test_e2e_runtime.c`, `verify_kernels.py`, `eval_niah.py`, `ref_*.py`.

## Build & Test Targets

```bash
make all             # Build C11 binaries and assemble all 16 .elf/.bin kernels
make verify-kernels  # Static ISA, zero-spill, VGPR/SGPR, and 32-bank LDS audit
make test-cpu        # CPU float64 reference decoders, loader, tokenizer & dry-run
make test-gpu        # Live gfx1033 PM4 bandwidth, GEMV/FA, and peak TFLOPS checks
make clean           # Remove build artifacts and generated test fixtures
```
