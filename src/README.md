# `src/` — Engine Runtime, `gfx1033` Kernels & Verification Suite

See the root [README.md](../README.md) for setup, quick start, and full CLI documentation, [SPEC.md](../SPEC.md) for the hardware/memory architecture, [docs/KERNELS.md](../docs/KERNELS.md) for the complete 16-module (`140/140` CLI kernels) assembly inventory, and [docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md](../docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md) for the Wave-7 roofline optimization plan and live silicon results.

## Key Components

- **PM4 Submission Layer:** `amdgpu_pm4.{c,h}` — Bare-metal `libdrm_amdgpu` PM4 compute submission harness with AMDGPU context priority (`--gpu-priority`), refcounted shared-ELF BOs, Retained-IB replay, and async sub-IB prefill slicing (no Vulkan, Mesa/RADV, or ROCm).
- **Inference Runtime:** `inkling2_cli.c`, `inkling2_engine.{c,h}`, `inkling2_forward.{c,h}`, `ngram_drafter.{c,h}` — 12 GiB unified memory planner, 48-virtual-layer looped forward pass, DFlash2 r4 speculative decoding, compact `M=4`/`M=8`/`M≤64` tree verification, and in-place NVFP4/LUT repacking.
- **AgentCore Server & Structured Grammar:** `agent_grammar.{c,h}`, `agent_server.{c,h}`, `prefix_cache.{c,h}` — Pushdown JSON-Schema & native Inkling-2/OpenAI tool automaton, forced co-drafter, persistent HTTP/1.1 + SSE server (`--serve`), `--agent-jsonl` pipe, 8-slot in-VRAM LCP turn ring, and `IK2PFX03` disk prefix cache.
- **Checkpoint & Tokenizer:** `checkpoint_loader.{c,h}`, `safetensors_loader.{c,h}`, `bpe_tokenizer.{c,h}` — Standalone C11 multi-shard safetensors loader and BPE tokenizer (`IK2BPE02` zero-copy mmap sidecar).
- **Assembly Kernels (`*.s`):** 16 hand-written RDNA 2 (`gfx1033`, Wave32) modules (**140/140 CLI-loaded kernels**, 150 symbols) assembled with `llvm-mc -mcpu=gfx1033` + `ld.lld`.
- **Verification & Benchmarks:** `bench_main.c`, `test_loader.c`, `test_e2e_runtime.c`, `test_deck_hw_regressions.c`, `test_agent_workloads.c`, `verify_kernels.py`, `sim_wave32_gfx1033.py`, `test_wave5_sim.py`, `eval_niah.py`, `ref_*.py`.

## Build & Test Targets

> **Steam Deck 16 GiB Rule:** Use `make -j1` and run live GPU tests strictly sequentially (one GPU process at a time).

```bash
make -j1 all             # Build C11 binaries and assemble all 16 .elf/.bin kernels
make -j1 verify-kernels  # Static ISA, zero-spill, VGPR/SGPR, and 32-bank LDS audit (140/140 kernels)
python3 sim_wave32_gfx1033.py && python3 test_wave5_sim.py  # Delayed-VMEM Wave32 ISA simulation
make -j1 test-cpu        # CPU float64 refs, loader, tokenizer, AgentCore, dry-run & 36-task eval selftest
make -j1 test-gpu        # Live gfx1033 PM4 bandwidth, GEMV/FA, and peak TFLOPS checks
make clean               # Remove build artifacts and generated test fixtures
```
