# `src/` — C11 Runtime, `gfx1033` Assembly & Verification

See [../README.md](../README.md) for CLI usage, [../AGENTS.md](../AGENTS.md) for hardware/Zero-OOM invariants, [../docs/KERNELS.md](../docs/KERNELS.md) for the 19-module (`149/149` CLI kernels, `169` symbols) ISA reference, and [../docs/PLAN_INKLING2_3PASS_KILOFOLD.md](../docs/PLAN_INKLING2_3PASS_KILOFOLD.md) for the active optimization roadmap.

## Module Map
- **PM4 & Memory (`amdgpu_pm4.{c,h}`)**: `libdrm_amdgpu` PM4 submission, context priority (`--gpu-priority`), UMA `VRAM` tiering (`HOT_VRAM`/`WARM_VRAM`), sparse `SlabTokens=1024` GPUVM KV, `amdgpu_cs_query_reset_state2` TDR probe, shared-ELF `.text` BOs, Retained-IB replay, and async sub-IB slicing.
- **Engine & Forward Graph (`inkling2_cli.c`, `inkling2_engine.{c,h}`, `inkling2_forward.{c,h}`, `ngram_drafter.{c,h}`)**: 12 GiB memory planner, 48-visit 3-pass looped graph, Retained-DFlash2-IB (`5.05 ms` draft), Ratio-of-Sums spec governor, `Philox4x32-10` sampler, Shadow-SAM, `M<=64` tree verify, and `IK2LH01`/`IK2DV01` in-place NVFP4/LUT repacking.
- **AgentCore & Caching (`agent_grammar.{c,h}`, `agent_server.{c,h}`, `prefix_cache.{c,h}`)**: Pushdown JSON-Schema & Inkling-2/OpenAI tool automaton + co-drafter, HTTP/1.1 + SSE (`--serve`) & `--agent-jsonl` daemon, `PIN_SLOTS=2` 8-slot LCP Turn Ring (`W_ring=2048`), `IK2PFX03` delta prefix cache, and `IK2MEMO1` ledger.
- **Loaders, Multi-Model & Vision (`checkpoint_loader.{c,h}`, `safetensors_loader.{c,h}`, `bpe_tokenizer.{c,h}`, `model_arch.{c,h}`, `engram_loader.{c,h}`, `inkling2_vision.{c,h}`)**: 128-shard `Wyhash64` safetensors loader, BPE + `.tiktoken` (`IK2BPE02` mmap), BF16 NVMe SSD Engram LRU loader, and on-demand 23-layer NVFP4 ViT encoder.
- **Kernels & Verification (`*.s`, `verify_kernels.py`, `sim_wave32_gfx1033.py`, `test_*.c`, `test_wave5_sim.py`, `eval_niah.py`, `ref_*.py`)**: 19 RDNA 2 Wave32 assembly modules, fatal disassembled-ELF 32-bank LDS/ABI auditor, delayed-VMEM/LGKM Wave32 simulator, and C11 unit/E2E/hardware-regression suites.

## Build & Gate Commands (`make -j1`, Strictly Sequential GPU Runs)
```bash
make -j1 all             # Build C11 binaries and assemble all 19 .elf/.bin modules
make -j1 verify-kernels  # Audit 149/149 CLI kernels (0 spills, VGPR/SGPR caps, 0 32-bank LDS conflicts)
python3 sim_wave32_gfx1033.py && python3 test_wave5_sim.py
make -j1 test-cpu        # Float64 refs, loader/BPE/E2E/AgentCore suites, 64K dry-run & 36-task eval selftest
make -j1 test-gpu && ./inkling2_cli --kernel-dir . --test-spec-kernels
```
