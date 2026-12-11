# Changelog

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
