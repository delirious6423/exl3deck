# Changelog

## [2026-12-15] — P4 Inkling-2-Mini Lossless Performance Levers (`p4/inkling-lossless-levers`)

### Highlights
- **Direct-INT8 `v_dot4_i32_i8` (`dp4a`) Dense & MoE Prefill (`S1`, `src/inkling2_dp4a_ops.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`)**:
  - Upgraded `exl3_trellis_gemm_dp4a[_h128]_64x128` with 2-op IEEE-1024 FP16 magic-bias conversion (`v_pk_fma_f16(..., 32.0, 1152.0)` + `v_perm_b32` + `v_xor_b32 0x80808080`, mathematically exact across all 65,536 MCG codewords in `[-3.949, +3.949]`, `-248` VALU ops/K64 tile), batched 8× `DP4A_PRE_BPERMUTE_4W`, and hoisted parity masks (`1.08–1.11×` over `pk16max`, `cos = 0.999966`, `rel_rms = 0.0083`).
  - Added `block_fp8_gemm_dp4a_64x128` (`120` VGPRs, `64` SGPRs, `14,080 B` 1-way conflict-free parity-swizzled LDS, `0` spills) using a 14-op branchless zero-LDS OCP FP8 E4M3FN → `int8(round(w/4))` formula bit-exact across all 254 finite FP8 values (`1.51–1.78×` over `pk16max`, `1.94–2.05 TOPS`, `cos = 0.999958`), wired across all 6 dense QKVG+O prefill projections under `--prefill-dp4a 1` (keeping exact FP8 `lm_head` and exact `--prefill-dp4a 0` default).
  - Live Steam Deck OLED 996-token real prefill (`Inkling-2-Mini-EXL3`, 100%-GTT Single-IB): **`7,914.0 ms` (`125.9 tok/s`) → `6,239.4 ms` (`159.6 tok/s`, `1.27×` / `+26.8%` faster)**.
- **Hot-First UMA `VRAM` Tiering & VRAM-Aware Residency Accounting (`S7`, `src/amdgpu_pm4.{h,c}`, `src/checkpoint_loader.c`, `src/inkling2_cli.c`)**:
  - Added `GFX_BO_TIER_WARM_VRAM` (`384 MiB` reserve) alongside `GFX_BO_TIER_HOT_VRAM` (`128 MiB` Gamescope reserve) and per-BO `in_vram` tracking across `kv_bo`, sparse full-attention KV slabs (`gfx_sparse_kv_ensure`), `scratch_bo`, `shortlist_bo`, `expert_ptrs_bo`, retained IBs, and `df->bo` (`212.5–326.3 MiB` hot-resident in dedicated UMA VRAM on live Steam Deck OLED).
  - Hoisted `kv_bo` / `sparse_kv` / `scratch_bo` allocation ahead of the C2 OOM guard so dedicated UMA VRAM BOs are never double-counted against `MemAvailable` or the 12 GiB GTT cap, restoring 100%-GTT Single-IB residency (`3,072/3,072` experts) with DFlash2 + M=512 prefill (`113.3 s` LRU fallback → `7.91 s` / `6.24 s` `dp4a`).
- **Retained-DFlash2-IB Slot-Patched Replay (`S9`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`, `src/test_e2e_runtime.c`)**:
  - Added `ik2_retained_df2_ib_t` (`g_retained_df2_bo[2]` in UMA VRAM for `n_prefix=1` main draft and `n_prefix=2` 2-step chain draft), patching `embed_tok`, per-layer `blk_k_va`/`blk_v_va`, `seq_pos`, and `kv_len` in-place (verified dword-for-dword bit-exact across 8/8 `(n_prefix, kv_f16, mask_cached)` configs in `test_e2e_runtime`).
- **Dual-Accumulator Fused `exl3_trellis_gate_up_swiglu_top8` + Real RDNA 2 Simulator Hardening (`src/inkling2_decode_ops.s`, `src/sim_wave32_gfx1033.py`, `src/test_wave5_sim.py`)**:
  - Added `exl3_trellis_gate_up_swiglu_top8` (`48` VGPRs, `48` SGPRs, `1024 B` 0-bank-conflict LDS, `0` spills, `0-ULP` bit-exact `diffs=0/9216` on live `gfx1033` silicon; gated on `IK2_FUSED_GU_SWIGLU=1` while preserving faster 3-slot depth-2 `exl3_trellis_gate_up_top8_v4` on cold 7.58 GiB GTT).
  - Hardened `v_cvt_f16_f32` in `src/sim_wave32_gfx1033.py` to preserve `dst[31:16]` like real `gfx1033` hardware (preventing masked-pack regressions).
  - `verify_kernels.py`: **149/149 CLI kernels** (`169` ELF symbols), **0 spills**, **0 hard LDS conflicts**, **18/18** live `--test-spec-kernels` PASS, **0** ASan/UBSan/LSan issues, **0** leaked BOs.

---

## [2026-12-15] — P0–P3 Hardening, Decode/Prefill Roofline, Sparse 64K KV, Calibration, Multi-Model Qwen4 ISA & 23-Layer NVFP4 ViT (PRs #4–#7, merged into `main`, over `ade1873`)

### Highlights
- **P0 — Correctness, Security, Verifier & VMEM Pipeline Fixes (PR #4, `af94e4c`)**:
  - Fixed BPE punctuation/operator merge bypass (`src/bpe_tokenizer.c`), `sample_verified_tree_swor` `top64` truncation + `Philox4x32-10` counter RNG + `min_p`, disabled corrupted `--loop-exit-eps` mid-sequence Pass-3 skip, fixed `M > 64` `top8_all` stack overflow, Retained-Tree `sconv_dual_desc_cpu` multi-slot patch, double logit softcap, router raw-prob `--expert-top-p` sorting, and `nvfp4_gemm_m`/`d2_gemm_m`/`exl3_lut{2,3}_gemm_grouped16_m` VMEM prefetch-defeat bugs.
  - Hardened `src/verify_kernels.py` (fatal disassembled-ELF 32-bank LDS audit across all ELFs, CFG trampoline following, ABI `user_sgprs`/`lds_bytes` validation) and `src/sim_wave32_gfx1033.py` (fixed DPP `src0` + `v_permlanex16`, added delayed `lgkm_fifo` `0xDEAD1D50` poison queue).
  - Hardened `agent_server.c` (`/shutdown` auth + CORS, disconnect cancellation, Turn-Ring leaks, removed call-summary prompt injection from generic schemas) and `tools/exl3deck_serve.py`/`exl3deck_compaction.py` (`--raw-output`, cancel framing drain, CJK token estimation, `SawtoothSessionForest`).
- **P1 — Lossless Decode & Agent Speedups (PR #5, `bb40671`)**:
  - Zero-DS pure-VALU DPP16 `row_xmask` sweep across router, WHT128, `logits_topk_stats_m`, and `block_fp8_gemv.s`, plus `v_perm_b32` 0-LDS NVFP4/D2 register-LUT unpack (`nvfp4_gemv.s`, `block_fp8_gemv.s`), fused 3-desc DFlash2 QKV, and `apply_sparse_penalties_m` GPU sparse CSR penalty + grammar bitset kernel (eliminating 804 KiB CPU logit readback on `--turbo` / `--rep-penalty`).
  - Added Pillar 2A dynamic grammar-shortlist fast path (`agent_grammar.{h,c}`), Ratio-of-Sums `ms/tok` speculation governor with exponential probe backoff, fixed power-of-2 `W_ring = 2048` SWA ring, `PIN_SLOTS = 2` Turn Ring, and Shadow-SAM (`json_escape` + `diff` + O(1) `cur_q` cursor lock-on).
- **P2 — Prefill Roofline, Long-Context Sparse KV, VRAM Tiering & TDR Guard (PR #6, `9ee9b26`)**:
  - Added `src/inkling2_dp4a_ops.s` (dual-plane residual INT8 `v_dot4_i32_i8` `64×128×64` prefill GEMMs with `72 B` conflict-free LDS stride + fused `H128*svh`, plus 3.125-bpe Hadamard-Lloyd-Max aged KV `kv_{compress,dequant}_aged_3bpe`), `rmsnorm_bf16w_dual_i8_m`, tiled `nvfp4_gemm_tiled_m` (`1.93×`), LPT reverse Q-tiles + L10 reverse K-tiles/deferred sink, Wave32-parallel `moe_group_route_m`, batched `exl3_k4_embed_lookup_m`, hot-first UMA `VRAM` tiering, sparse `SlabTokens=1024` GPUVM KV (`AMDGPU_VA_OP_MAP`), and `amdgpu_cs_query_reset_state2` TDR guard.
- **P3 — Calibration, Stock 8 GiB Repacker, Multi-Model Qwen4 ISA/Engram & 23-Layer NVFP4 ViT (PR #7, `9cd8049`)**:
  - Added `src/model_arch.{h,c}` (runtime `inkling2_loop`/`qwen4_moe`/mainline EXL3 descriptor from `config.json` + safetensors `__metadata__`, `IK2_MAX_SHARDS = 128`, `mtp.*` head discovery), zero-dep base64-rank `.tiktoken` loader (`bpe_load_tiktoken` / `bpe_load_auto`, bit-exact 9/9 parity on bilingual `zh-TW`+`en`), `src/exl3_mul1_ops.s` (zero-LUT `mul1` EXL3 `K=2..8` + Qwen4 `qsa_sparse_flash_attn_f16`), `fp8_to_nvfp4_repack_calib`, and `src/engram_loader.{h,c}` (`MADV_RANDOM` + async `POSIX_FADV_WILLNEED` BF16 NVMe SSD LRU loader).
  - Added offline stdlib calibration/repack tools: `tools/calibrate_loop3_hessian.py` (`IK2LH01`, 121 real matrices @ mean `20.49 dB` SQNR), `tools/build_bilingual_draft_vocab.py` (`IK2DV01`, 49,152 tokens / 14,420 pinned CJK), and `tools/repack_cold_experts_k2.py` (64-beam Viterbi `K=3→K=2`, `tile_cos = 0.9503`, projecting `8.898 → 7.475 GiB` stock 8 GiB SteamOS fit), plus `setup_steamos_gtt_12gb.sh` read-only rootfs hardening.
  - Added real on-demand 23-layer NVFP4 ViT encoder (`src/inkling2_vision_ops.s`, `src/inkling2_vision.{h,c}` for `dense-00002.safetensors`, zero-dep PPM/BMP/stored-PNG/Base64 codecs, `5` TDR-safe sub-IB submits) and OpenAI multipart `image_url` support across `agent_server.c`, `inkling2_cli.c`, and `tools/exl3deck_{serve,compaction}.py`.

### Verified Live Steam Deck OLED (`gfx1033`) Benchmarks (`9cd8049`, 100%-GTT Single-IB Resident)

| Benchmark / Mode | Measured Result | Verification / Delta vs `ade1873` |
| :--- | :--- | :--- |
| **`verify-kernels` & `--test-spec-kernels`** | **147/147 CLI kernels** (19 `.s`, 167 ELF symbols) / **16/16 live GPU PASS** | `0` spills, `0` hard LDS conflicts, `0` ASan/UBSan/LSan leaks, `0` leaked BOs |
| **DFlash2 r4 5-Layer Draft (`--bench-spec-32k`)** | **`5.05 ms`** (`33.46 tok/s` @ 32K, 85% accept) | **`-41.3%`** draft latency (`8.60 → 5.05 ms`); Sparse KV `66 MiB` live of `528 MiB` VA |
| **M=1 Decode (`--bench-2k`, 32 iters)** | `lossless`: **`15.63`** (`16.55` sl) \| `--fast`+`IK2LH01`: **`21.87`** \| `--turbo`+`IK2LH01`: **`25.62 tok/s`** | `Aux+Norm+Rtr` **`6.97 → 2.53–3.89 ms`**; `--turbo` hits **`72.02 GB/s` (`90.0%` BW)** |
| **Live 5-Turn Agent Sweep (`--agent-jsonl`, 4K)** | `lossless`: `19.66` \| `--fast`: **`22.42`** \| `--turbo`: **`35.00 tok/s`** (`48.21` peak) | `--fast`: **`0.0000` Q-Delta**, **`144.8 ms`** Turn-2+ TTFT (`99.8%` LCP `live-exact`) |
| **Bilingual `zh-TW` JSON (`IK2LH01` + 49K `IK2DV01`)** | **`18.21 tok/s`** (`+34.8%` vs `13.51` lossless) | Draft accept `33.6% → 39.5%`, **100% zero-hallucination** numeric/entity extraction |
| **Live 23-Layer NVFP4 ViT (`--test-vision`)** | `80×80`: **`64.8 ms`** \| `160×160`: **`112.4 ms`** \| `320×320`: **`304.5 ms`** \| `640×640`: `3.37 s` | `170.0 MiB` on-demand slab, `5` sub-IB submits, `nans=0`, `0` leaked BOs |

---

## [2026-12-11] — Wave-7 Roofline & Lossless Speculative Breakthrough (PR #3, merged into `main`, over `56f8293`)

### Highlights
- **Engineering Plan (`docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md`)**: Documented ground-truth PM4 silicon roofline audit (including EXL3 VALU floor proof and unit-normalized 201K `lm_head` audit), 5-pillar execution plan, hardware verification gates, and live results.
- **Pillar 1 — Dual-Head Fused `sconv4_kv_dual_fp8_append_m` & `--turbo` Preset Fix (`src/inkling2_spec_ops.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`, `src/test_wave5_sim.py`, `src/sim_wave32_gfx1033.py`)**:
  - Merged separate K and V ShortConv4 + FP8 KV append dispatches across all 48 virtual layers (40 SWA static + 8 Full-Attn dynamic) into a single `grid_x=16` dispatch (`vgprs=48, sgprs=48, user_sgprs=7, lds=0`) driven by a 128-byte banked descriptor in `scratch_bo`, preserving Retained-IB `seq_pos` patching and `M > 8` race-free tail-3 copy (`-48` dispatches/tok, `0-ULP` simulator verified across 4 cases).
  - Fixed `--turbo` to preserve `--prefill-passes 3` alongside `--loop-passes 2 --dflash2 0 --fast-moe-lut 2 --fast-dense-nvfp4 1 --expert-top-p 0.88 --rep-penalty 1.08`, eliminating repetition loops cleanly.
- **Pillar 2 & Pillar 4A — In-Place `Wr` + `201K LM-Head` Block-16 NVFP4 Repack & Compact `M=4`/`M=8` Branching Tree Arms (`src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`)**:
  - Extended opt-in `--fast-dense-nvfp4 1` to repack all 24 `wr_fp8` matrices and the full `201,024×2304` `lm_head_fp8` in-place to Block-16 NVFP4 (`+0 B` steady RAM, `-43.8%` BW, 16-WG parallel copies in `225 ms`, `0.99556` weight cosine / `200/200` Top-1 agreement; lossless default `--fast-dense-nvfp4 0` remains 100% exact FP8).
  - Added compact `M=4` (`cand_tree4`) and `M=8` (`cand_tree8`) branching tree arms competing directly inside Adaptive-M (`+0.15 ms` commit, 100% bit-exact lossless), softened `df_skip_rem` backoff, and raised async-slice prefill threshold to `M >= 16` so `M=8` spec verify stays on Retained-Tree-IB.
- **Pillar 3A — Fused Gate+Up Top-8 MoE GEMV Trampolines (`src/inkling2_decode_ops.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`)**:
  - Added `exl3_trellis_gate_up_top8_v4`, `exl3_lut3_gate_up_top8`, and `exl3_lut2_gate_up_top8` (`grid_y=16` trampolines branching to local `.Lv3_body` / `.Llut3v_body` / `.Llut2v_body` with `0` extra VGPRs, `0` extra LDS, `0-ULP` exact parity), eliminating another `-48` MoE dispatches/tok (`1426 → 1330` total).
  - All **`140/140`** CLI kernels (`150` ELF symbols) pass `verify_kernels.py` (`0` spills, `0` forbidden ops, `0` LDS bank conflicts, decode VGPR `<= 64/64`, roof VGPR `<= 126/128`).

### Verified Real Steam Deck OLED (`gfx1033`) Sequential Silicon Benchmarks (`grant-ai/Inkling-2-Mini-EXL3`)

| Benchmark / Configuration | Wave-5.5/6 (`56f8293`) | **Wave-7 Build** | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **PM4 Profiled `M=1` Lossless** | `62.658 ms/tok` (`1426` disp, `15.40 tok/s`) | **`61.162 ms/tok`** (`1330` disp, **`16.07 tok/s`**) | **`-96` disp/tok**, `-1.50 ms/tok`, `0-ULP` |
| **Unprofiled `M=1` Lossless (71-tok ChatML, 128 gen)** | `15.45 tok/s` | **`16.31–16.37 tok/s`** | **`+5.6–6.0%`**, `EXACT_V4_PARITY_PASS` |
| **Lossless Speculative Prose (`--spec-decode 1 --spec-adaptive 1`)** | `14.65 tok/s` (`34.0%` acc) | **`16.30–16.39 tok/s`** (`45.1%` acc, `2.02` tok/cyc) | **`+11.9%`**, `EXACT_LOSSLESS_PARITY_PASS` |
| **Lossless Live `--serve` OpenAI Tool Call (`set_gpu_tdp`)** | — | **`22.31 tok/s`** (`63.8%` acc, `26` forced) | **0.00% quality loss**, 100% valid JSON, `0` BO leaks |
| **`--fast --fast-dense-nvfp4 1 --rep-penalty 1.05` (Prose)** | `21.13 tok/s` (`1001.7 ms` prefill) | **`23.25 tok/s`** (`961.2 ms` prefill, `59.5%` acc) | **`+10.0%`** decode, `-40.5 ms` prefill |
| **Live `--serve` OpenAI Tool Call (`--fast --fast-dense-nvfp4 1`)** | `26.42 tok/s` (`66.0%` acc) | **`31.81 tok/s`** (`75.4%` acc, `29` forced, `5` SAM) | **`+20.4%`**, Turn 2 LCP `255` cached (`22.26 tok/s`) |
| **Fixed `--turbo` Preset (2-pass decode, 3-pass prefill)** | `31.42 tok/s` (`873.4 ms` prefill) | **`34.67–34.99 tok/s`** (`824.3 ms` prefill) | **`+10.3–11.4%`**, `-256 MiB` VRAM, crisp prose |

---

## [2026-12-11] — Wave-5.5 & Wave-6 Steam Deck OLED Megapipeline, Native Inkling-2 Agent Protocol Hardening & Zero-Dependency Serving Tooling (over `929038d`)

### Highlights
- **Wave-5.5 / Wave-6 Bare-Metal `gfx1033` Kernel Fusions & Cache Discipline (`src/inkling2_aux_ops.s`, `src/inkling2_spec_ops.s`, `src/nvfp4_gemv.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`)**:
  - **`attn_res_mix_regcache_m` v2 (`vgprs=64, sgprs=48, lds=3584 B`)**: Covers all `B <= 8` (9 states / all 48 virtual layers) with a single pipelined VMEM load burst and butterfly Wave32 DPP softmax (`v_max_f32_dpp ... row_xmask:1/2/4/8`). Wired across **all `168/168`** `attn_res` dispatches (both intra-pass and cross-pass calls; toggleable via `IK2_ATTN_RES_REGCACHE=0|1`, default `1`). Simulated `5.61×–11.70×` fewer cycles than `attn_res_mix_1wg_m` (`max_abs_vs_f64 <= 4.13e-7`).
  - **Fused ShortConv4 + FP8 KV Append Across All 48 Virtual Layers**: Added `sconv4_dynamic_kv_fp8_append_m` v2 (8 Full-Attn layers; uniform `dyn_w` via Scalar Data Cache `s_load_dwordx4`) and `sconv4_static_kv_fp8_append_m` (40 SWA layers; `BF16[D,4]` PyTorch Conv1d order + `/sqrt(5)`), both with `vgprs=48, sgprs=48, lds=0`, 8-token causal FIR parallel tiling (`tgid_y`), race-free `flags bit3` tail-3 copy for `M > 8`, and full Retained-IB `seq_pos` patching (`IK2_FUSED_SCONV_KV=0|1`, default `1`). Eliminates **`-48` PM4 dispatches and `-48` barriers per token** (`-2.95 ms/tok` total decode savings with Wave-5.5 kernels).
  - **Parallel 8-Lane Wave32 DPP Speculative Confidence Gate (`spec_conf_gate_cond` v2)**: Replaces serial prefix-product loop with 3 `row_shr` Wave32 DPP shifts (`vgprs=16, sgprs=24, lds=0`, `glc` condition store for MEC `PKT3_COND_EXEC`), keeping Van Gogh's verified `PKT3_COND_EXEC` path without relying on unsupported `PKT3_DISPATCH_INDIRECT`.
  - **NVFP4 `slc` L2-Preserving Streaming (`src/nvfp4_gemv.s`)**: Added `slc` (GL2 evict-first without `dlc`) across all `112` streaming NVFP4 weight and scale loads while keeping activations pinned in GL2.
  - **Full Static & Simulator Audit**: All **`136/136`** CLI kernels (`146` symbols) pass `verify_kernels.py` (`0` scratch spills, `0` forbidden ops, `0` LDS bank conflicts, decode VGPR `<= 64/64`, roof VGPR `<= 126/128`) and delayed-VMEM Wave32 simulation (`src/sim_wave32_gfx1033.py`, `src/test_wave5_sim.py`).
- **SteamOS Compositor Priority & Non-Blocking Async Sub-IB Prefill Pacing (`src/amdgpu_pm4.{h,c}`, `src/inkling2_cli.c`)**:
  - Added `gfx_device_open_ex()` with AMDGPU compute context priority (`--gpu-priority very_low|low|normal|high`, default `low` via `amdgpu_cs_ctx_create2` with graceful fallback to normal) so inference yields cleanly to the SteamOS Gamescope compositor.
  - Added non-blocking `gfx_submit_slice_async()` + `gfx_wait_fence()` reusing `dev->cached_bo_list`, wired into `M >= 8` chunked prefill when `--layers-per-submit <N>` is set while keeping `M=1` (`g_retained_ib_bo`) and `M < 8` (`g_retained_tree_bo`) strictly on zero-overhead Retained-IB replay.
- **Wave-4.1 Native Inkling-2 Agent Protocol, Grammar & Unified Memory Hardening (`src/agent_grammar.{h,c}`, `src/agent_server.{h,c}`, `src/checkpoint_loader.c`, `src/prefix_cache.c`, `eval/agent_eval_suite.py`)**:
  - Full native Inkling-2-Mini chat & tool-calling protocol framing (`IK2_CHAT_FMT_INKLING2` / `IK2_TOOL_ENV_INKLING2` matching `chat_template.jinja`: `<|content_invoke_tool_json|>`, `<|end_message|>`, canonical tool declarations, `tool_call_id` resolution, prefix-invariant Turn-1 argument key preservation, and `reasoning_effort` thinking control).
  - Hardened grammar safety gates: C2 shortlist validation for required Inkling-2 control tokens, padded LM-head column masking, multi-tool chaining guards, and `ik2_turn_ring_mark_live_dirty`.
  - Unified 12 GiB memory hygiene: `MADV_DONTNEED` on dense shard after GTT copy, eviction of partial GTT experts on USERPTR boundary shards (eliminating double-pinning), on-demand HMM faulting for partial-GTT USERPTR shards, and `POSIX_FADV_DONTNEED` on `IK2PFX03` prefix-cache saves/restores.
  - Expanded `src/test_agent_workloads.c` and `eval/agent_eval_suite.py` (native Inkling-2 tokenizer selftest, GPU RAM reclaim settling, stderr tails).
- **Zero-Dependency Serving, LSM Sawtooth Compaction & Serial Deck Test Harness (`tools/`)**:
  - `tools/exl3deck_compaction.py`: Sticky & multi-epoch **LSM Sawtooth Compactor** (`76.0%` avg KV prefix reuse vs `19.1%` naive), hysteresis `PressureBand`, and `SawtoothSessionForest`.
  - `tools/exl3deck_serve.py`: Stdlib-only OpenAI HTTP/SSE proxy with `0.5 s` prefill heartbeats, ephemeral auto-title/summary isolation, ChatML injection sanitization, `tool_call_id` preservation, and `PersistentAgentJSONLBackend` (`--persistent-daemon`, `--max-inflight 1`).
  - `tools/test_compaction_and_serve.py` & `tools/run_serial_deck_tests.sh`: Full offline unit/HTTP suite plus strictly sequential, memory-drain-guarded Steam Deck OLED hardware gate.

### Verified Real Steam Deck OLED (`gfx1033`) Sequential Silicon Benchmarks (`grant-ai/Inkling-2-Mini-EXL3`)

| Benchmark / Configuration | Baseline (`929038d`) | Wave-5.5/6 Build | Delta / Verification |
| :--- | :---: | :---: | :--- |
| **PM4 Profiled `M=1` (22-tok prompt, 3-pass)** | `65.603 ms/tok` (`1474` disp, `987` bar, `14.82 tok/s`) | **`62.658 ms/tok`** (`1426` disp, `939` bar, **`15.40 tok/s`**) | **`-2.95 ms/tok`**, `-48` dispatches/barriers, 0-token divergence |
| **Unprofiled `M=1` Lossless (71-tok ChatML, 128 gen)** | `15.01 tok/s` (`1282.8 ms` prefill) | **`15.45 tok/s`** (`1243.4 ms` prefill) | Exact bit-for-bit lossless parity (`M=1` == spec) |
| **3,177-Tok Prefill (`--layers-per-submit 0` vs `8`)** | `27,178.5 ms` (`14.78 tok/s` decode) | **`27,014.5 ms`** (`14.69 tok/s` decode) | **`-164 ms` faster**, exact 0-token parity, Retained-IB intact |
| **`--fast --fast-dense-nvfp4 1 --rep-penalty 1.05` (3-pass)** | — | **`21.13 tok/s`** (`1001.7 ms` prefill, `54.7%` spec accept) | Best 3-pass speed/quality balance, crisp prose |
| **Live `--serve` OpenAI Tool Call (`set_gpu_tdp`, same preset)** | — | **`26.42 tok/s`** (`66.0%` accept, `33/47` forced) | 100% valid JSON, `gpu_bo_active=35` steady, `0` leaked BOs |
| **Max-Speed Non-Breaking Prose (2-pass decode, 3-pass prefill)** | `15.01 tok/s` (lossless) | **`31.42 tok/s`** (`873.4 ms` prefill) | **`2.09×` speedup**, `-256 MiB` VRAM, zero repetition collapse |

---

## [2026-12-08] — Wave-4 "AgentCore" Local AI Agent Engine, Structured Tool/Schema Co-Drafter & Realistic Evaluation Suite (over `d70c660`)

### Highlights
- **Pillar 1 — Bare-Metal Pushdown JSON-Schema & Dependent OpenAI Tool Automaton + Schema-Forced Speculative Co-Drafter (`src/agent_grammar.{h,c}`)**:
  - Pure-C11 RFC-8259 JSON Object (`--json-object`), JSON-Schema (`--json-schema`, including OpenAI `response_format.json_schema` unwrap and nullable union types `["string", "null"]`), and dependent OpenAI `tools` (`--tools`, `--tool-choice auto|required|none|<fn>`, `--tool-envelope xml|json|multi`) pushdown automaton (`248 B` value-copyable state).
  - Pre-indexed 256-bucket first-byte vocabulary acceleration table + Unicode-codepoint-exact `safe_str_bits` / `safe_str_cp_len` fast path (`bind = 2.7 ms` on `V = 201,088`; GPU Top-16 fast check = **`1.03 µs/step`** with `0` `804 KiB` USWC reads; 256-bucket fallback = **`41.7 µs/step`**).
  - Priority-0 BPE-boundary-safe `ik2_grammar_draft_forced` + `ik2_grammar_filter_top16` + `ik2_grammar_splice_linear_chain` co-drafter (`35.4%–48.0%` of structured tool-call and call-summary tokens drafted deterministically at `0 ms` neural draft cost with `0-ULP` target verify parity).
  - Multi-pattern UTF-8 streaming stop-sequence holdback (`ik2_stop_stream_t`, `--stop`, up to 8 sequences, chunked zero-loss partial-prefix holdback and mid-tree truncation).
- **Pillar 2 — Persistent Warm Multi-Turn Agent Daemon & 8-Slot In-VRAM LCP Turn Ring (`src/agent_server.{h,c}`, `src/inkling2_cli.c`)**:
  - Persistent OpenAI-compatible HTTP/1.1 + SSE server (`--serve [host:]port`, `/v1/chat/completions`, `/v1/models`, `/health`, `/shutdown`, clean `delta.tool_calls` streaming without raw XML leaking into `delta.content`, 30 s socket I/O timeouts) and persistent stdin/stdout JSONL agent pipe (`--agent-jsonl`), plus `--raw-output` and deterministic CPU CI mock backend (`--serve-mock`).
  - 8-slot In-VRAM Multi-Turn Longest-Common-Prefix (`LCP`) Turn-Boundary Ring (`ik2_turn_ring_t`): `0.002 ms` (`0 B` copied) `IK2_RING_HIT_LIVE_EXACT` continuation across prefix-invariant `<tool_call>` multi-turn loops (**`92.4%` prompt tokens cached and `100%` `live_exact` hits across all multi-turn follow-up turns**), SWA circular-window + DFlash2 rewind backups, and physical speculative write high-water tracking (`ik2_turn_ring_note_touch`).
- **Pillar 3 — Call-Transcript ASR Repetition Control, 2-Gram Rare-Entity SAM Tip Lock & 5 Core Engine Bug Fixes (`src/inkling2_engine.{h,c}`, `src/ngram_drafter.c`, `src/inkling2_cli.c`)**:
  - Zero-malloc 256-token windowed repetition/frequency/presence penalty ring (`ik2_penalty_ctx_t`, `--rep-penalty`, `--freq-penalty`, `--pres-penalty`) touching `<= 1 KiB` of unique logits per step, plus 2-gram rare-entity tip lock (`occ <= 4`, relay `<= 6` tokens) in `ik2_ngram_relay_linear_chain` for verbatim order IDs, phone numbers, and timestamps in call transcripts.
  - Fixed 5 latent CLI/speculative bugs uncovered on real agent & call workloads (final-cycle `pend_commit` GPU branch flush on `hit_eos`/stop/`max_tokens`; mid-tree stop truncation; `IK2MEMO1` grammar/stop/penalty/layer fingerprint folding; surgical cold-reset preserving cached DFlash2 `MASK_EMB`/`MASK_DSC`; and `ik2_prefix_session_t` invalidation across decode and `turn_ring` transitions), plus all 19 findings from independent zero-context adversarial audit (verified under ASan + UBSan + LSan).
- **Pillar 4 — Non-Synthetic 5-Track Agent & Call-Summarization Evaluation & `Q-Delta` Target Optimizer (`eval/agent_eval_suite.py`, `eval/datasets/agent_tool_and_call_eval.jsonl`, `src/test_agent_workloads.c`)**:
  - 36 realistic bilingual (`en` + `zh-TW`) tasks (`50` turns) spanning `T1_single_tool` (8), `T2_multi_turn_loop` (7), `T3_abstention_safety` (7, including indirect prompt-injection traps), `T4_call_summary` (8 noisy ASR transcripts with mid-call self-corrections and exact non-substring numeric grounding audit), and `T5_call_to_tool` (6).
  - Automated `--sweep-presets` and `--ab-compare` `Q-Delta` optimizer enforcing hard quality gates (`100%` schema validity, `100%` injection defense, `<= 1.5%` quality drop, `0` call self-correction regressions, `<= 1.0%` numeric grounding drop) before certifying speedups.

### Silicon-Calibrated Realistic Agent & Call-Summary A/B Benchmarks (Steam Deck OLED `gfx1033`)

| Workload (`Inkling-2-Mini-EXL3`) | Preset | Wave-3 Cold CLI | Wave-3 Warm (No Ring/Grammar) | Wave-4 AgentCore | Controlled Warm Speedup (vs Cold) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Workload F: 6-Tool Structured Call (`75` gen tok, TTFT / E2E / Decode)** | `lossless` | `3,421 ms` / `7.66 s` / `17.48 tok/s` | `1,581 ms` / `5.82 s` / `17.48 tok/s` | **`103.7 ms` / `2.79 s` / `27.54 tok/s`** | **`2.08×` E2E, `1.58×` tok/s** (`2.74×` vs Cold) |
| **Workload F: 6-Tool Structured Call (`75` gen tok)** | `--fast` | `2,796 ms` / `5.21 s` / `30.62 tok/s` | `956 ms` / `3.37 s` / `30.62 tok/s` | **`62.7 ms` / `1.61 s` / `47.88 tok/s`** | **`2.10×` E2E, `1.56×` tok/s** (`3.24×` vs Cold) |
| **Workload F: 6-Tool Structured Call (`75` gen tok)** | `--turbo` | `2,650 ms` / `4.35 s` / `43.53 tok/s` | `810 ms` / `2.51 s` / `43.53 tok/s` | **`53.1 ms` / `1.15 s` / `67.47 tok/s`** | **`2.18×` E2E, `1.55×` tok/s** (`3.78×` vs Cold) |
| **Workload G: 4-Turn Chained Tool Episode (`198` gen tok, cold Turn 0)** | `lossless` | `26.18 s` (DiskPFX `19.19 s`) | `18.82 s` | **`10.68 s`** (`forced=54`) | **`1.76×` vs Warm** (`2.45×` vs Cold) |
| **Workload G: 4-Turn Chained Tool Episode (`198` gen tok, cold Turn 0)** | `--fast` | `18.38 s` (DiskPFX `14.17 s`) | `11.02 s` | **`6.18 s`** (`forced=54`) | **`1.78×` vs Warm** (`2.97×` vs Cold) |
| **Workload G: 4-Turn Chained Tool Episode (`198` gen tok, cold Turn 0)** | `--turbo` | `15.81 s` (DiskPFX `12.25 s`) | `8.45 s` | **`4.58 s`** (`forced=54`) | **`1.85×` vs Warm** (`3.45×` vs Cold) |
| **Workload H: 2K Bilingual ASR Call Summary (`144` gen tok, `100%` schema)** | `lossless` | `15.61 tok/s` | `15.61 tok/s` | **`18.22 tok/s`** (`forced=58, sam=3`) | **`1.17×` decode tok/s** (`100%` schema) |
| **Workload H: 2K Bilingual ASR Call Summary (`144` gen tok, `100%` schema)** | `--fast` | `27.33 tok/s` | `27.33 tok/s` | **`31.82 tok/s`** (`forced=58, sam=3`) | **`1.16×` decode tok/s** (`100%` schema) |
| **Workload H: 2K Bilingual ASR Call Summary (`144` gen tok, `100%` schema)** | `--turbo` | `39.15 tok/s` | `39.15 tok/s` | **`45.88 tok/s`** (`forced=58, sam=3`) | **`1.17×` decode tok/s** (`100%` schema) |


## Wave-3 "Kilofold" Architecture & Bare-Metal RDNA 2 (`gfx1033`) Suite (`d70c660`)

- **Pillar 1 — Zero-Overhead Loader & Refcounted Shared-ELF Executable BOs (`safetensors_loader.{h,c}`, `checkpoint_loader.c`, `amdgpu_pm4.{h,c}`)**:
  - `memchr` JSON scanner + `Wyhash64` `O(1)` tensor hash table + 4-thread parallel `st_open` + single-pass `O(N)` structured expert tensor binder (`15.11 ms -> 6.70 ms` 25-shard load).
  - Thread-safe refcounted Shared-ELF `.text` BO & symbol cache (`142 -> 16` executable GPU BOs, `8.63 MB -> 0.57 MB` executable GTT, `2.01 ms -> 0.21 ms`, BO-handle deduplication in `gfx_submit_and_wait`, `0` leaks) + `pm4_cs_partial_flush_gl2_wb`.
- **Pillar 2 — Software-Pipelined `vmcnt(N)` `gfx1033` Kernels & `PKT3_COND_EXEC` Grouped-MoE (`inkling2_aux_ops.s`, `inkling2_fused_ops.s`, `inkling2_spec_ops.s`, `inkling2_forward.{h,c}`)**:
  - `A/B` register ping-pong `vmcnt(N)` software pipelines across `rmsnorm_bf16w_h128_f32_m`, `sconv4_static_res_m` (`1.65x`), `sconv4_dynamic_kv_m` (`1.57x`), `df2_conv2_m` (`1.77x`), `message_gate_r64_1wg_m` (`1.82x`), `message_gate_r64_{down,up}_m` (`1.15x`), and `attn_res_mix_1wg_m` (`1.74x`) (`132/132` kernels `verify_kernels.py` PASS, `0` spills, `0-ULP` delayed-VMEM Wave32 simulator verified).
  - `moe_group_route_m` and `moe_group_route_128_m` emit 64B-aligned `PKT3_COND_EXEC` flags; `ik2_emit_tree_moe_m` flushes `GL2_WB` and skips empty `k_big` + upper `k_grp` MoE dispatches on MEC while preserving static Retained-Tree-IB patch offsets.
- **Pillar 3 — Zero-Copy `mmap` `IK2BPE02` Sidecar, 2-Way 16K Memo BPE & `O(V)` IEEE-754 Radix Sampler (`bpe_tokenizer.{h,c}`, `inkling2_engine.c`)**:
  - Compact `Wyhash64` MAC-verified `IK2BPE02` binary sidecar mapped read-only (`36.94 ms` cold / `22.59 ms` warm -> `1.66 ms` = `22.22x`), 2-way 16,384-slot word memo cache, and exact `O(V)` 3-pass 10-bit stable LSD radix sort (`17.06 ms -> 2.80 ms` = `6.10x` on flat `V=201,088`).
- **Pillar 4 — `IK2SAM01` Instant Binary SAM Snapshot & Leaf-Anchored `SAM + DFlash2` Tail-Relay (`ngram_drafter.{h,c}`, `inkling2_cli.c`, `test_deck_hw_regressions.c`)**:
  - Slot-ordered `O(1)` `ht_gen` `IK2SAM01` binary snapshot for 65K-token `--ngram-seed` workspaces (`47.16 ms -> 1.81 ms` = `26.04x`).
  - `ik2_ngram_relay_linear_chain` & `ik2_ngram_lookup_branches_seq` splice exact workspace continuations onto DFlash2 bridge tokens while guarding divergent historical forks (`23.14 -> 29.09 tok/s` lossless 3-pass, `50.29 tok/s` `--fast`, `72.44 tok/s` `--turbo` on Multi-Line Code-RAG; all 4 Wave-2.1 Steam Deck OLED gates improved).
- **Pillar 5 — `IK2PFX03` Append-Only Incremental Delta Snapshot, Sparse-VMA Coalesced Rewind & `IK2MEMO1` Continuation Ledger (`prefix_cache.{h,c}`, `inkling2_cli.c`)**:
  - 1-hop 8-stripe MAC-verified `IK2PFX03` incremental delta saves (`1,378.16 ms -> 6.55 ms` = `210.27x` faster at 8K, `2,518.60 ms -> 79.60 ms` = `31.64x` at 32K; `11.80 MB` written), persistent sparse-VMA coalesced bucket `pread` rewinds (`47.70 ms -> 15.88 ms`), and `IK2MEMO1` MAC-certified deterministic greedy continuation ledger (`0.00504 ms` 64-tok replay).

## [2026-12-08] — Wave-2.1 (`400x` Suite + Steam Deck OLED Hardware Regression Fixes) (`b75858d`)

### Highlights
- **Software-Pipelined `gfx1033` Assembly Kernels**: `132/132` CLI ELF kernels pass `verify_kernels.py` with `0` scratch spills and `0` LDS bank conflicts.
- **`IK2PFX02` Differential Session Ring & 4-Thread `pread` Prefix Cache (`prefix_cache.{h,c}`)**: 1024-byte MAC-protected header, `SIGBUS`-immune 4-thread `pread` cold restore, differential session rewind, and `pthread_atfork` hardening.
- **Steam Deck OLED Speculative Controller & SAM Trie Regression Fixes**: Fixed Code-RAG `M=1` collapse (`6.95 -> 22.98 tok/s` lossless, `34.34 tok/s` `--fast`, `39.83 tok/s` `--turbo`).
