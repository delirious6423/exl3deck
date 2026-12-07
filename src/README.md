# Inkling 2 Mini — Bare-Metal `gfx1033` EXL3 Inference Engine (Steam Deck OLED)

Bare-metal RDNA 2 (`gfx1033`) assembly inference engine targeting [grant-ai/Inkling-2-Mini-EXL3](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (10.08 GB / 9.39 GiB all-in: 2.67 bpw `mcg` EXL3 experts + Block-FP8 dense + NVFP4 vision + QAT DFlash2 r4 drafter) within the Steam Deck OLED's 12 GB unified RAM budget.

## Project Layout

- `Technical Specification - Inkling 2 Mini gfx1033 EXL3 Engine` (Google Doc) / `SPEC.md` — Full 8-section architecture, memory budget, kernel design, roofline, and 5-phase bring-up plan.
- `Inkling 2 Mini 12 GB Quantization Comparison` (Google Doc) — Head-to-head comparison of EXL3 vs. GSQ-RCO, Ora Computing, Unsloth, AtomicChat, and Strata quants under 12 GB unified RAM.
- `src/amdgpu_pm4.h`, `src/amdgpu_pm4.c` — Phase 0 bare-metal `libdrm_amdgpu` PM4 compute submission harness (no Vulkan, no Mesa/RADV, no ROCm) + `/dev/kfd` probe.
- `src/bw_slc_bench.s` — Phase 0 `gfx1033` Wave32 `global_load_dwordx4 ... slc` non-temporal LPDDR5 bandwidth microbenchmark.
- `src/exl3_mcg_gemv.s` — Phase 1 `gfx1033` Wave32 EXL3 `mcg` (`K=2` / `K=3`) + in-register `ds_swizzle_b32` 16-point WHT GEMV kernel.
- `src/bench_main.c` — Phase 0 + Phase 1 C benchmark & numerical verification runner.
- `src/ref_exl3_mcg.py` — Phase 1 CPU float64 reference decoder, WHT16 verifier, and binary test-vector generator.
- `src/Makefile` — SteamOS / Arch Linux build script (`llvm-mc -mcpu=gfx1033` + `ld.lld` + `gcc`).

## Steam Deck OLED Quick Start (Phase 0 & Phase 1)

```bash
cd src
make all
make test-cpu

# Phase 0: Verify sustained LPDDR5 slc streaming bandwidth (target >= 75 GB/s)
./pm4_bench bw bw_slc_bench.bin 256 16

# Phase 1: Verify gfx1033 EXL3 mcg + 16-pt WHT GEMV against CPU float64 reference
./pm4_bench gemv exl3_mcg_gemv.bin test_k3_2304x1152.bin
```
