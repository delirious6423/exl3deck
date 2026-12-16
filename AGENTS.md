# AGENTS.md — `exl3deck` Autonomous Agent & `agy` Runbook

## 1. Mission & Non-Negotiable Architecture Rules
- **Hardware**: Valve Steam Deck OLED (AMD Van Gogh `gfx1033`, RDNA 2, 8 CUs / 16 SIMD32s, Wave32, 64 KiB LDS/CU, ~1 MiB GL2, 16 GiB LPDDR5-6400 unified RAM / 12 GiB GTT cap; `79.78–82.19 GB/s` `slc` BW; `3.149 TFLOPS` `v_pk_fma_f16` / `6.34 TOPS` `v_dot4_i32_i8`).
- **Frozen Target Model**: `grant-ai/Inkling-2-Mini-EXL3` (`10.08 GB` / `9.39 GiB` static; 26.4B total / 3.4B active / 5.4B effective across 24 physical layers / **48 virtual visits**: entry `L0–5`, `3×` core `L6–17`, exit `L18–23`; 128 SwiGLU experts top-8, `hidden=2304`, `inter=1152`, `2.67 bpw` `mcg` EXL3; `5:1` SWA@1024 / Full-Attn, `24Q/8KV`, `head_dim=128`, 4-tap `sconv4`, rank-64 cross-pass gates; NVFP4 `DFlash2` r4 5-layer drafter + 32K/49K shortlist; 23-layer NVFP4 ViT).
- **Target Workload**: Local AI agents on Steam Deck OLED (`Pi`, `Paseo`, `agy`, `deckvox`, `deckglide`) — structured OpenAI tool calling, multi-turn feedback loops, prompt-injection/missing-param abstention, and bilingual (`en` + `zh-TW`) ASR call summarization.
- **Zero-Dependency Stack**: Pure C11 (`-O2 -Wall -Wextra -Werror -std=c11`), POSIX sockets/pthreads, raw `gfx1033` assembly (`llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033` + `ld.lld`), `libdrm_amdgpu` PM4 packets on `/dev/dri/renderD128`, and Python 3.9+ stdlib-only `eval/` & `tools/`. **NEVER** introduce Vulkan, SPIR-V, ROCm/HIP, Mesa compute, `llama.cpp`, or GGUF.
- **Hard Kernel Gates (`python3 verify_kernels.py`)**:
  - `0` scratch spills (`SCRATCH_EN=0`); `0` 32-bank disassembled-ELF LDS conflicts; `<= 106` effective SGPRs (`sgprs + 2*vcc_used`).
  - Decode/aux kernels `<= 64` VGPRs; compute-roof/GEMM/`dp4a`/FA kernels `<= 128` VGPRs.
  - Every `vmcnt(N)` / `lgkmcnt(N)` pipeline **MUST** pass `sim_wave32_gfx1033.py` (`0xBAD0BEEF` VMEM + `0xDEAD1D50` LGKM poison queues) and `test_wave5_sim.py` (`0-ULP`).
- **Zero-OOM Stack Ceiling**: `./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1` **MUST** remain `<= 10.72 GiB`, `gfx_bo_active_count() == 0` at exit, `MemAvailable >= 1536 MiB` at runtime, and **NEVER** write logs/caches to `/tmp` (SteamOS mounts `/tmp` as an in-RAM `tmpfs` stealing GTT pages).

## 2. Mandatory Verification Sequence (Strictly Sequential `make -j1`)
On Steam Deck OLED (16 GiB RAM / 12 GiB GTT), build with `make -j1` and run **at most ONE `inkling2_cli` GPU process at a time** (wait for `GTT_Used <= 2048 MiB` between GPU runs):
```bash
cd src && make clean
make -j1 CFLAGS="-O2 -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)" all verify-kernels test-cpu
python3 sim_wave32_gfx1033.py && python3 test_wave5_sim.py
cd .. && python3 tools/test_compaction_and_serve.py
```
On any C11 modification, run ASan + UBSan + LSan (`make -j1`):
```bash
cd src && make clean
ASAN_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)"
make -j1 CFLAGS="$ASAN_FLAGS" LDFLAGS="-fsanitize=address,undefined -ldrm -ldrm_amdgpu -lm -pthread" test_loader test_e2e_runtime test_deck_hw_regressions test_agent_workloads inkling2_cli
ASAN_OPTIONS="detect_leaks=1:halt_on_error=1" UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" make -j1 CFLAGS="$ASAN_FLAGS" LDFLAGS="-fsanitize=address,undefined -ldrm -ldrm_amdgpu -lm -pthread" test-cpu
```
Live silicon gates (`/dev/dri/renderD128`, sequential):
```bash
cd src && make -j1 test-gpu && ./inkling2_cli --kernel-dir . --test-spec-kernels
./inkling2_cli --model-dir /path/to/Inkling-2-Mini-EXL3 --kernel-dir . --test-vision /path/to/image.ppm
cd .. && python3 eval/agent_eval_suite.py --sweep-presets --model-dir /path/to/Inkling-2-Mini-EXL3 --kernel-dir src
```

## 3. Confirmed Hardware & Runtime Invariants (DO NOT BREAK)
1. **No Persistent 8-CU Megakernel / `/dev/kfd` AQL Queue**: Van Gogh lacks `/dev/kfd` HSA queues on stock SteamOS, and 8-CU spin-barriers risk `amdgpu.lockup_timeout` TDR resets. Keep Single-IB / Retained-IB / sub-IB PM4 on MEC.
2. **No 128 KiB L2 MCG LUT**: ~1 MiB shared GL2 thrashes under a 128 KiB LUT; keep 3-op ALU MCG unpack + 1 KiB LDS LUT.
3. **No Dynamic Mid-Sequence `loop_passes` Early Exit**: Dropping 3→2 passes mid-sequence desynchronizes 48-visit `sconv4` and KV states. Keep `loop_passes` fixed per decode phase (`3` default, `2` opt-in `--turbo`).
4. **No `PKT3_DISPATCH_INDIRECT` + `SET_BASE` on Van Gogh MEC**: Use verified `PKT3_COND_EXEC` (`0x22`) over 64B-aligned `GL2_WB`-flushed condition dwords.
5. **Coupled `turn_ring` & `IK2PFX03` Sync**: Always flush `pend_commit` on EOS/stop/`max_tokens` before snapshotting `turn_ring`, track speculative writes via `ik2_turn_ring_note_touch`, and call `ik2_prefix_session_invalidate` when live GPU BOs mutate.
6. **Keep `--prefill-passes 3` & 32B Descriptors**: `< 3` prefill passes cause repetition collapse; `sconv4_bulk_copy_vec4` descriptors must keep `_Static_assert(sizeof(...) == 32u)`.
7. **Silicon Roofline & Layout Constants**: `exl3_trellis_gemv_top8_v3` is VALU-bound (`27.5–32.2 ms` across `11.94M` tiles); `unembed.weight` rows are unit-normalized (`||W_v||_2 = 1.000 ± 0.008`); `--fast-dense-nvfp4 1` (+ `IK2LH01` `--nvfp4-calib`) repacks QKVG+O, 24 `Wr`, and 201K `lm_head` in-place (`+0 B` RAM). Keep 40 SWA rings at `W_ring = 2048` (`pos & 2047`), `PIN_SLOTS = 2` in `ik2_turn_ring_t`, and ViT / long-context prefill sliced via `--layers-per-submit`.

## 4. Token-Efficient Documentation Routing (DO NOT Bulk-Read)
- **Active Spec & Unimplemented Backlog (`U01`–`U28`)**: Read [docs/PLAN_INKLING2_3PASS_KILOFOLD.md](docs/PLAN_INKLING2_3PASS_KILOFOLD.md) **ONLY** when planning or implementing optimizations. Delete completed stages from it as they merge.
- **Assembly / Register / LDS Reference**: Read [docs/KERNELS.md](docs/KERNELS.md) **ONLY** when modifying `.s` modules or `load_all_kernels()`.
- **Current Baseline Benchmarks**: Read [CHANGELOG.md](CHANGELOG.md) **ONLY** when comparing throughput/latency numbers.
- **Historical Handovers (Wave 2–7 & Initial Spec)**: Archived out of the working tree in git tag `history/wave7-docs` (`git show history/wave7-docs:<path>`). Never read historical tag docs unless explicitly asked for root-cause archaeology.
