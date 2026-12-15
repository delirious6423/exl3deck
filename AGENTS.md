# AGENTS.md — `exl3deck` Autonomous Agent & `agy` (Google Antigravity) Runbook

## 1. Mission & Non-Negotiable Architecture Rules
- **Target Hardware**: Valve Steam Deck OLED (AMD Van Gogh APU, RDNA 2 `gfx1033`, 8 CUs / 16 SIMD32s, Wave32, 64 KiB LDS/CU, ~1 MiB L2, 16 GiB LPDDR5-6400 unified RAM with 12 GiB GTT ceiling; `79.78–82.19 GB/s` sustained `slc` bandwidth; `3.171 TFLOPS` theoretical / `3.149 TFLOPS` measured `v_pk_fma_f16`).
- **Target Model**: `grant-ai/Inkling-2-Mini-EXL3` (`10.08 GB` / `9.39 GiB` static; 26.4B total / 3.4B active / 5.4B effective across 24 physical layers / 48 virtual looped visits: entry `L0–5`, `3×` core `L6–17`, exit `L18–23`; 128 routed SwiGLU experts top-8, `hidden=2304`, `inter=1152`, `2.67 bpw` `mcg` EXL3; `5:1` SWA@1024 / Full-Attn, `24Q/8KV`, `head_dim=128`, 4-tap `sconv4`, rank-64 cross-pass gates; NVFP4 `DFlash2` r4 5-layer drafter + 32K shortlist).
- **Primary Target Workload (Wave-4 AgentCore)**: Local AI agent execution on Steam Deck OLED — structured multi-schema OpenAI tool calling, multi-turn tool-execution feedback loops (`Pi`, `Paseo`, `agy`, `deckvox`, `deckglide`), prompt-injection & missing-parameter abstention, and zero-hallucination noisy bilingual (`en` + `zh-TW`) ASR call summarization.
- **Zero-Dependency Mandate**: Pure C11 (`-O2 -Wall -Wextra -Werror -std=c11`), POSIX sockets/pthreads, raw `gfx1033` assembly (`llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033` + `ld.lld`) submitted directly to `/dev/dri/renderD128` via `libdrm_amdgpu` PM4 packets, and Python 3.9+ stdlib-only evaluation tooling (`eval/agent_eval_suite.py`). **NEVER** introduce Vulkan, SPIR-V, ROCm/HIP, Mesa compute shaders, `llama.cpp`, or GGUF.
- **Hard Kernel Gates (`python3 verify_kernels.py`)**:
  - `0` scratch/VGPR spills (`SCRATCH_EN=0` everywhere).
  - Decode/aux kernels `<= 64` VGPRs (`>= 16` Wave32/SIMD occupancy); roof/ultra/pk16 GEMM kernels `<= 128` VGPRs.
  - `<= 106` SGPRs (`sgpr_count + 2*(VCC_USED) <= 106` on GFX10).
  - `0` 32-bank LDS bank conflicts.
  - Every `s_waitcnt vmcnt(N)` and `lgkmcnt(N)` software pipeline **MUST** pass `python3 sim_wave32_gfx1033.py` (`0xBAD0BEEF` delayed-VMEM + `0xDEAD1D50` delayed-LGKM poison queues) and `python3 test_wave5_sim.py` with `0-ULP` parity.
- **Memory Ceiling**: Total resident memory (`./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1`) must remain `<= 10.72 GiB` (leaving `>= 1.28 GiB` OS/DRM headroom inside 12 GiB GTT), and exit check `gfx_bo_active_count()` must report `0` leaked BOs.

## 2. Mandatory Verification Sequence Before & After Any Code Change
Run from `src/` (on SteamOS/Arch ensure `llvm`, `lld`, `gcc`, `libdrm`, `pkgconf`, `python-numpy` are installed). **On Steam Deck OLED (16 GiB RAM / 12 GiB GTT cap), build with `make -j1` and run live GPU workloads strictly sequentially (at most ONE `inkling2_cli` process at a time, waiting for `GTT_Used <= 2048 MiB` between runs):**
```bash
cd src
make clean
make -j1 CFLAGS="-O2 -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)" all verify-kernels test-cpu
python3 sim_wave32_gfx1033.py
python3 test_wave5_sim.py
cd .. && python3 tools/test_compaction_and_serve.py
```
`make -j1 verify-kernels` audits all **147/147 CLI kernels** (167 total ELF symbols across 19 `.s` modules, fatal disassembled-ELF 32-bank LDS audit, CFG trampoline target following, and ABI `user_sgprs`/`lds_bytes` checks), and `make -j1 test-cpu` automatically runs all C11 unit/E2E/hardware-regression tests, `test_agent_workloads` (all 11 AgentCore + adversarial + P0/P1/P3 suites), `--dry-run` (`10.72 GiB <= 12 GiB`), AND the 36-task / 50-turn `eval/agent_eval_suite.py --selftest` across HTTP SSE, JSONL Pipe (`--fast`), and One-Shot CLI (`--turbo`).

Run AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer on any C runtime modification (strictly `make -j1` on 16 GiB Steam Deck):
```bash
cd src
make clean
ASAN_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)"
make -j1 CFLAGS="$ASAN_FLAGS" LDFLAGS="-fsanitize=address,undefined -ldrm -ldrm_amdgpu -lm -pthread" test_loader test_e2e_runtime test_deck_hw_regressions test_agent_workloads inkling2_cli
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1" UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" make -j1 CFLAGS="$ASAN_FLAGS" LDFLAGS="-fsanitize=address,undefined -ldrm -ldrm_amdgpu -lm -pthread" test-cpu
```

On live Steam Deck OLED hardware (`/dev/dri/renderD128` + `grant-ai/Inkling-2-Mini-EXL3`), run GPU kernel verification (`16/16` checks), live ViT smoke test, and the target-guided `Q-Delta` agent preset sweep:
```bash
cd src && make -j1 test-gpu && ./inkling2_cli --kernel-dir . --test-spec-kernels
./inkling2_cli --model-dir /path/to/Inkling-2-Mini-EXL3 --kernel-dir . --test-vision /path/to/image.ppm
cd .. && python3 eval/agent_eval_suite.py --sweep-presets --model-dir /path/to/Inkling-2-Mini-EXL3 --kernel-dir src
```

## 3. Confirmed Hardware & Runtime Invariants (DO NOT BREAK)
1. **No Persistent 8-CU Megakernel / `/dev/kfd` AQL Queue**: Van Gogh lacks `/dev/kfd` HSA queues by default on SteamOS, and global spin-barriers across 8 CUs risk GFX ring TDR timeouts (`amdgpu.lockup_timeout`). Keep 1-submit Single-IB / Retained-Tree-IB PM4 execution on MEC.
2. **No 128 KiB L2 MCG Lookup Table**: Van Gogh L2 is only ~1 MiB shared; a 128 KiB LUT thrashes EXL3 trellis tile locality and loses to the 3-instruction ALU MCG unpack (`0x00010410 * idx`) + 1 KiB LDS Gaussian LUT.
3. **No Dynamic Mid-Sequence `loop_passes` Early Exit**: Dropping from 3 to 2 core passes mid-generation desynchronizes the 48-visit `sconv4` and KV caches on future tokens. Keep `loop_passes` fixed per decode phase (`3` lossless default, `2` opt-in `--turbo`).
4. **No Untested `PKT3_DISPATCH_INDIRECT` + `SET_BASE` on Van Gogh Compute Ring**: Use verified `PKT3_COND_EXEC` (`0x22`) over 64B-aligned `GL2_WB`-flushed condition dwords instead.
5. **Coupled State Synchronization Across `turn_ring` and `IK2PFX03`**: Always flush deferred speculative `pend_commit` branches on `hit_eos`, stop-sequence match, or `max_tokens` exit before snapshotting `turn_ring`; track physical speculative write high-water marks via `ik2_turn_ring_note_touch`; and invalidate `ik2_prefix_session_t` whenever decode or `turn_ring` mutates live GPU BOs.
6. **Keep `--prefill-passes 3` in Fast/Turbo Presets & 32-Byte Bulk-Copy Descriptors**: Dropping `--prefill-passes` below `3` corrupts initial KV/sconv states and causes repetition collapse; `--turbo` must keep `--prefill-passes 3` alongside `--loop-passes 2`. Any caller of `sconv4_bulk_copy_vec4` must keep descriptor structs strictly 32-byte aligned (`_Static_assert(sizeof(...) == 32u)`).
7. **Wave-7 & P0–P3 Silicon Roofline Facts**: `exl3_trellis_gemv_top8_v3` is VALU-bound (`27.5–32.2 ms` floor across `11.94M` tiles on 16 SIMD32s), and all `201,024` rows of `model.llm.unembed.weight` are unit-normalized (`||W_v||_2 = 1.000 ± 0.008`), so opt-in `--fast-dense-nvfp4 1` (optionally paired with 3-loop joint Hessian `IK2LH01` calibration via `--nvfp4-calib`) repacks QKVG+O, 24 `Wr`, and the 201K LM head in-place (`+0 B` RAM) while keeping lossless `--fast-dense-nvfp4 0` 100% exact FP8. Keep all 40 SWA rings fixed at power-of-2 `W_ring = 2048` (`pos & 2047`), keep `PIN_SLOTS = 2` in `ik2_turn_ring_t`, and keep ViT / long-context prefill sliced across sub-IBs (`--layers-per-submit`) to prevent 2,000 ms AMDGPU TDR lockouts.

## 4. Detailed Findings & Handover Documentation
Read [docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md](docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md) (Wave-7 roofline plan & live Steam Deck OLED report), [docs/KERNELS.md](docs/KERNELS.md) (`147/147` CLI kernel reference across 19 `.s` modules), [CHANGELOG.md](CHANGELOG.md) (P0–P3 merged changes & live benchmarks), [HANDOVER_Wave4_AgentCore_SteamDeck_OLED_AGY.md](HANDOVER_Wave4_AgentCore_SteamDeck_OLED_AGY.md), and [HANDOVER_Wave3_Kilofold_SteamDeck_OLED_AGY.md](HANDOVER_Wave3_Kilofold_SteamDeck_OLED_AGY.md) for complete architecture, bug-fix, and benchmark details.
