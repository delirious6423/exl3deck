# Changelog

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
