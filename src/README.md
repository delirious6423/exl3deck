# `src/` — Engine Runtime, `gfx1033` Kernels & Verification Suite

See the root [README.md](../README.md) for setup, quick start, and full CLI documentation, [SPEC.md](../SPEC.md) for the hardware/memory architecture, [docs/KERNELS.md](../docs/KERNELS.md) for the complete 19-module (`147/147` CLI kernels, 167 symbols) assembly inventory, and [CHANGELOG.md](../CHANGELOG.md) for P0–P3 optimization, calibration, and live Steam Deck OLED benchmark details.

## Key Components

- **PM4 Submission Layer:** `amdgpu_pm4.{c,h}` — Bare-metal `libdrm_amdgpu` PM4 compute submission harness with AMDGPU context priority (`--gpu-priority`), hot-first UMA `VRAM` tiering, sparse `SlabTokens=1024` GPUVM KV mapping, `amdgpu_cs_query_reset_state2` TDR health probe, refcounted shared-ELF BOs, Retained-IB replay, and async sub-IB prefill slicing (no Vulkan, Mesa/RADV, or ROCm).
- **Inference Runtime:** `inkling2_cli.c`, `inkling2_engine.{c,h}`, `inkling2_forward.{c,h}`, `ngram_drafter.{c,h}` — 12 GiB unified memory planner, 48-virtual-layer looped forward pass, DFlash2 r4 speculative decoding (`5.05 ms` draft), Ratio-of-Sums governor, exact `Philox4x32-10` sampling, Shadow-SAM co-drafter, compact `M=4`/`M=8`/`M≤64` tree verification, and calibrated `IK2LH01`/`IK2DV01` in-place NVFP4/LUT repacking.
- **Multi-Model, Engram & Vision:** `model_arch.{c,h}`, `engram_loader.{c,h}`, `inkling2_vision.{c,h}` — Runtime multi-model descriptor (`inkling2_loop`, `qwen4_moe`, mainline `mul1` EXL3), `MADV_RANDOM` + async `POSIX_FADV_WILLNEED` BF16 NVMe SSD Engram LRU loader, and on-demand 23-layer NVFP4 ViT encoder (`dense-00002.safetensors`, sub-IB sliced, zero-dep PPM/BMP/stored-PNG/Base64 codecs).
- **AgentCore Server & Structured Grammar:** `agent_grammar.{c,h}`, `agent_server.{c,h}`, `prefix_cache.{c,h}` — Pushdown JSON-Schema & native Inkling-2/OpenAI tool automaton with Pillar 2A dynamic shortlist fast path, persistent HTTP/1.1 + SSE server (`--serve`, `image_url` multipart parsing, `/shutdown` auth, disconnect cancel), `--agent-jsonl` pipe, `PIN_SLOTS=2` 8-slot in-VRAM LCP turn ring (`W_ring=2048`), and bounded `IK2PFX03` disk prefix cache.
- **Checkpoint & Tokenizer:** `checkpoint_loader.{c,h}`, `safetensors_loader.{c,h}`, `bpe_tokenizer.{c,h}` — Standalone C11 multi-shard safetensors loader (up to 128 shards + `__metadata__`) and zero-dep BPE + base64-rank `.tiktoken` tokenizer (`IK2BPE02` zero-copy mmap sidecar).
- **Assembly Kernels (`*.s`):** 19 hand-written RDNA 2 (`gfx1033`, Wave32) modules (**147/147 CLI-loaded kernels**, 167 ELF symbols) assembled with `llvm-mc -mcpu=gfx1033` + `ld.lld`.
- **Verification & Benchmarks:** `bench_main.c`, `test_loader.c`, `test_e2e_runtime.c`, `test_deck_hw_regressions.c`, `test_agent_workloads.c`, `verify_kernels.py`, `sim_wave32_gfx1033.py`, `test_wave5_sim.py`, `eval_niah.py`, `ref_*.py`.

## Build & Test Targets

> **Steam Deck 16 GiB Rule:** Use `make -j1` and run live GPU tests strictly sequentially (one GPU process at a time).

```bash
make -j1 all             # Build C11 binaries and assemble all 19 .elf/.bin kernels
make -j1 verify-kernels  # Static ISA, zero-spill, VGPR/SGPR, and fatal disassembled-ELF 32-bank LDS audit (147/147 kernels)
python3 sim_wave32_gfx1033.py && python3 test_wave5_sim.py  # Delayed-VMEM + Delayed-LGKM Wave32 ISA simulation
make -j1 test-cpu        # CPU float64 refs, loader, tokenizer, AgentCore (11 suites), dry-run & 36-task eval selftest
make -j1 test-gpu        # Live gfx1033 PM4 bandwidth, GEMV/FA, and peak TFLOPS checks
./inkling2_cli --kernel-dir . --test-spec-kernels           # 16/16 live gfx1033 kernel silicon checks
make clean               # Remove build artifacts and generated test fixtures
```
