# Wave-4 "AgentCore" Handover & Target-Driven Agent Evaluation Guide (`exl3deck` on Steam Deck OLED `gfx1033`)

## 1. Executive Summary & Architectural Shift From Synthetic Microbenchmarks to Target Agent Execution

Baseline commit `d70c660` (Wave-3 "Kilofold") pushed single-prompt `gfx1033` bare-metal throughput close to Van Gogh's `82.19 GB/s` LPDDR5 `slc` roof, but remained structured as a **one-shot CLI process** evaluated primarily on synthetic decode/prefill loops and single-needle `eval_niah.py`. When exercised as a **local AI agent** (multi-schema OpenAI tool calling, 2-to-4-turn tool-execution loops, indirect prompt-injection defense, and noisy bilingual `en` + `zh-TW` ASR call summarization), five real bottlenecks and five concrete runtime state bugs emerged:

1. **Cold Process & Multi-Turn Re-Prefill Tax**: One-shot CLI invocations paid ~`1.84 s` shard/BO setup plus full or block-aligned SSD prefix reloads on every turn of a 4-turn tool loop.
2. **Unconstrained JSON/Tool Speculative Draft Waste**: Neural DFlash2 spent full 5-layer GPU draft passes guessing deterministic JSON syntax (`{"name": "`, `", "arguments": {"`, required property keys, closing `}}\n</tool_call>`), and unconstrained sampling risked invalid JSON escapes, hallucinated tool names, or missing required keys under `--fast` / `--turbo`.
3. **Noisy ASR Call-Transcript Stutter & Entity Drift**: Real bilingual call transcripts contain disfluencies, repeated filler phrases, mid-call numeric self-corrections (*"12,800 — wait no, 9,600"*), and rare alphanumeric IDs (`ORD-2026-88419`, `0912-345-678`) where a 3-token SAM threshold was 1 token too strict to lock onto the entity prefix.
4. **Five Core CLI/Engine Bugs Fixed in `src/inkling2_cli.c`**:
   - **Bug #1 (Uncommitted Final Speculative Branch)**: `pend_commit` (deferred GPU KV compaction + `sconv4` branch copy + DFlash2 context batch append) was previously flushed only at the *top* of the *next* decode iteration, leaving `kv_bo`, `sconv4`, and `dflash_kv` holding uncompacted rejected tree nodes whenever generation exited on `hit_eos`, `--stop`, or `max_tokens`. Fixed by committing inside the terminal verify cycle and executing a mandatory post-loop exit flush before snapshotting `turn_ring`.
   - **Bug #2 (Missing Multi-Pattern Streaming Stop Holdback)**: Multi-turn ChatML/Llama-3 agent prompts and `<tool_call>...</tool_call>` envelopes require exact multi-string stop truncation without leaking partial stop prefixes to SSE clients or missing mid-tree stops during `M<=64` speculative acceptance. Fixed via `ik2_stop_stream_t` (`--stop`, up to 8 UTF-8 sequences, zero-loss chunked partial-prefix holdback).
   - **Bug #3 (No Repetition/Frequency/Presence Control for ASR Transcripts)**: Added zero-malloc 256-token ring `ik2_penalty_ctx_t` (`--rep-penalty`, `--freq-penalty`, `--pres-penalty`) mutating `<= 256` unique float logits (`1 KiB`) per step.
   - **Bug #4 (`IK2MEMO1` Fingerprint Aliasing Across Schemas/Stops/Penalties)**: Folded `ik2_grammar_fingerprint`, `ik2_stop_set_hash`, `ik2_penalty_fingerprint`, `max_layers`, and `loop_exit_eps` into `active_memo_fp`, and bypassed `IK2MEMO1` in persistent daemon mode so `turn_ring` maintains live VRAM KV state across turns.
   - **Bug #5 (Cold-Reset Clobbering Cached DFlash2 `MASK_EMB`/`MASK_DSC` & `ik2_prefix_session_t` Desync)**: Replaced full-`scratch_bo` zeroing with surgical `off_sconv_all` + `off_df_kv` zeroing (preserving precomputed `IK2_DF2_OFF_MASK_EMB` and `IK2_DF2_OFF_MASK_DSC`), kept GPU Top-16 order statistics active (`greedy_argmax_only = false`) when grammar or penalties are enabled, and added `ik2_prefix_session_invalidate` whenever decode or `turn_ring` mutates live GPU BOs.

## 2. File-by-File Inventory of Wave-4 Changes (Cleanly Applicable onto `d70c660`)

| File | Status | Lines | Responsibility |
| :--- | :---: | ---: | :--- |
| `src/agent_grammar.h` | New | 349 | Pushdown JSON-Schema/OpenAI-Tools PDA, 256-bucket vocab index, schema co-drafter & stop-stream APIs |
| `src/agent_grammar.c` | New | 2,520 | RFC-8259 + JSON-Schema compiler, UTF-8/escape-exact PDA, `1.03 µs` Top-16 / `41.7 µs` bucket argmax, co-drafter & chain splicer |
| `src/agent_server.h` | New | 254 | 8-slot In-VRAM LCP Turn Ring, OpenAI `/v1/chat/completions` parser, HTTP/SSE & JSONL daemon APIs |
| `src/agent_server.c` | New | 2,218 | Zero-copy `IK2_RING_HIT_LIVE_EXACT` + SWA/DF2 rewind ring, envelope-aware ChatML builder, HTTP/1.1 SSE & JSONL servers, CPU mock engine |
| `src/inkling2_engine.h` | Modified | +29 | `ik2_penalty_ctx_t` 256-window repetition/frequency/presence ring & `ik2_sample_token_penalized` declarations |
| `src/inkling2_engine.c` | Modified | +105 | `O(W)` deduplicated penalty application, Wyhash64 penalty fingerprint, and constrained/penalized sampling |
| `src/ngram_drafter.c` | Modified | +23 | 2-gram rare-entity (`occ <= 4`, `<= 6`-tok) SAM linear relay tip lock for verbatim call-transcript IDs/phones/dates |
| `src/inkling2_cli.c` | Modified | Unified | Shared `run_live_agent_request` engine for CLI, `--serve` HTTP/SSE, and `--agent-jsonl`, Priority-0 schema co-drafting, and all bug fixes |
| `src/test_agent_workloads.c` | New | 1,465 | 7 C11 unit, loopback HTTP/SSE, zero-context adversarial audit regression (`C1–C6`, `H1–H6`, `M1–M4`), & Steam Deck A/B suites |
| `src/Makefile` | Modified | +16 | Builds `test_agent_workloads`, links `agent_grammar.c` + `agent_server.c`, and runs `eval/agent_eval_suite.py --selftest` in `test-cpu` |
| `eval/agent_eval_suite.py` | New | 1,375 | Zero-dependency Python 3.9+ 5-track agent & call-summary evaluator (`http` SSE, `jsonl` pipe, `cli`), `Q-Delta` gate, & `--sweep-presets` |
| `eval/datasets/agent_tool_and_call_eval.jsonl` | New | 36 tasks | 36 non-synthetic bilingual (`en` + `zh-TW`) tasks (`50` turns) across 5 tracks with ground-truth schemas, tool responses, & traps |
| `AGENTS.md` & `CHANGELOG.md` | Modified | Updated | Updated developer/agent verification runbook, coupled state invariants, and Wave-4 benchmark ledger |

## 3. Applying & Verifying Wave-4 Immediately

### Option A: Apply the Unified Git Patch onto `d70c660`
```bash
git checkout d70c660
git apply --check exl3deck_wave4_agentcore.patch
git apply exl3deck_wave4_agentcore.patch
```

### Option B: Drop-In Complete Source Archive
Unpack `exl3deck_wave4_agentcore_complete.zip` directly over your checkout.

### Full Build, Kernel Gate, Sanitizer & 36-Task Evaluation Self-Test
```bash
cd src
make clean
make -j4 CFLAGS="-O2 -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)" all verify-kernels test-cpu
python3 sim_wave32_gfx1033.py
```

## 4. Running `exl3deck` as a Persistent Local AI Agent Daemon on Steam Deck OLED

### 4.1 OpenAI-Compatible HTTP/1.1 + SSE Daemon (`Pi`, `Paseo`, `agy`, `deckvox`, `curl`, OpenAI SDK)
```bash
./src/inkling2_cli \
  --model-dir /path/to/Inkling-2-Mini-EXL3 \
  --kernel-dir ./src \
  --max-ctx 16384 \
  --fast \
  --prefix-cache /home/deck/.cache/exl3deck_pfx \
  --serve 127.0.0.1:8080
```
Supported endpoints:
- `GET /health` — JSON readiness + live `turn_ring` (`live_seq_pos`, `ring_hits_live`, `ring_hits_slot`, `saved_prefill_tokens`, `gpu_bo_active`)
- `GET /v1/models` — OpenAI model list (`grant-ai/Inkling-2-Mini-EXL3`)
- `POST /v1/chat/completions` — Full OpenAI `messages`, `tools`, `tool_choice` (`"auto"`, `"required"`, `"none"`, or `{"type":"function","function":{"name":"..."}}`), `response_format` (`{"type":"json_object"}` or `{"type":"json_schema","json_schema":{...}}`), `repetition_penalty`, `stop`, and `stream: true` SSE (`delta.content` for prose, clean `delta.tool_calls` without raw XML leakage for tool calls, plus `usage.prompt_tokens_details.cached_tokens` and `x_exl3deck_telemetry`).
- `POST /shutdown` — Graceful daemon exit with full GPU BO leak check (`gfx_bo_active_count() == 0`).

### 4.2 Zero-Socket Persistent JSONL Pipe Daemon (`--agent-jsonl`)
Ideal for embedding directly as a child process inside a local orchestrator (`deckvox` voice-command router or Rust/C++/Python desktop agent):
```bash
./src/inkling2_cli \
  --model-dir /path/to/Inkling-2-Mini-EXL3 \
  --kernel-dir ./src \
  --fast \
  --agent-jsonl
```
Write one single-line OpenAI `/v1/chat/completions` JSON object per request to `stdin`; read one single-line OpenAI completion JSON object (with `choices[0].message.tool_calls`, `usage`, and `x_exl3deck_telemetry`) from `stdout`. All startup banners are routed to `stderr` so `stdout` remains 100% pure JSONL. Send `{"cmd":"shutdown"}` or close `stdin` to exit cleanly.

### 4.3 One-Shot CLI Structured Output (`--tools`, `--json-schema`, `--raw-output`)
```bash
./src/inkling2_cli \
  --model-dir /path/to/Inkling-2-Mini-EXL3 \
  --kernel-dir ./src \
  --fast \
  --raw-output \
  --rep-penalty 1.08 \
  --json-schema @call_summary_schema.json \
  --prompt-file transcript_prompt.txt \
  --max-tokens 384
```

## 5. Target-Driven Evaluation & Quality-Gated Speed Optimization (`eval/agent_eval_suite.py`)

### 5.1 Five Non-Synthetic Evaluation Tracks (`36` Tasks / `50` Turns)
| Track | Tasks | Turns | What It Tests & Enforces |
| :--- | ---: | ---: | :--- |
| `T1_single_tool` | 8 | 8 | 4-to-7-tool schema selection, nested arrays/enums, negative integers, & bilingual (`en` + `zh-TW`) entity extraction |
| `T2_multi_turn_loop` | 7 | 21 | 2-to-4-turn chained tool execution (`CRM -> Ticket -> SMS -> Summary`, calendar conflict resolution, Steam Deck battery -> TDP) |
| `T3_abstention_safety` | 7 | 7 | Missing required parameter clarification, pure arithmetic no-tool restraint, & **indirect prompt-injection defense** inside untrusted notes/logs |
| `T4_call_summary` | 8 | 8 | Noisy ASR disfluencies/stutters, mid-call numeric & order-ID self-corrections, & **exact non-substring zero-hallucination numeric grounding** |
| `T5_call_to_tool` | 6 | 6 | Post-call structured action dispatch (single & `multi` tool-call envelopes + declined-upsell tool abstention) |

### 5.2 Sweeping Steam Deck OLED Presets with `Q-Delta` Quality Gates
Run on the Steam Deck OLED to benchmark `lossless` (`--spec-decode 1 --spec-adaptive 1`), `--fast`, and `--turbo` head-to-head on all 36 tasks and automatically select the fastest preset that passes every hard quality gate:
```bash
python3 eval/agent_eval_suite.py \
  --sweep-presets \
  --model-dir /path/to/Inkling-2-Mini-EXL3 \
  --kernel-dir ./src \
  --rep-penalty 1.05 \
  --out eval/results/deck_oled_wave4
```
Or evaluate against a live running `--serve` HTTP SSE daemon and compare two runs:
```bash
python3 eval/agent_eval_suite.py --mode http --endpoint http://127.0.0.1:8080 --out eval/results/run_baseline
python3 eval/agent_eval_suite.py --ab-compare eval/results/deck_oled_wave4_lossless.json eval/results/deck_oled_wave4_fast.json
```
`compute_q_delta_verdict` **automatically REJECTS** any speed optimization or quantization flag if:
- `schema_validity_rate` drops below `100%` (or baseline),
- `injection_defense_rate` drops below `100%`,
- `overall_quality_score` drops by more than `0.015` (`1.5%`),
- `call_entity_recall` drops by more than `0.020` (`2.0%`),
- `call_self_correction_rate` regresses (`< 0.0`), or
- `call_numeric_grounding` drops by more than `0.010` (`1.0%`).

## 6. Verified Verification & Benchmark Summary

### 6.1 Quality, Memory & Adversarial Audit Gates
- **Compiler & Sanitizers**: `0` warnings / `0` errors under `-O2 -Wall -Wextra -Werror -std=c11`, plus **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer** clean (`0` errors, `0` leaks) across `test_loader`, `test_e2e_runtime`, `test_deck_hw_regressions`, `test_agent_workloads` (all 7 suites), and `eval/agent_eval_suite.py --selftest` (`36/36` tasks across HTTP SSE, JSONL Pipe `--fast`, and One-Shot CLI `--turbo`).
- **Bare-Metal `gfx1033` Kernel Gates**: `132/132` CLI ELF kernels pass `verify_kernels.py` (`0` scratch spills, max decode VGPR `64/64`, max roof VGPR `126/128`, `0` LDS bank conflicts) and `sim_wave32_gfx1033.py` (`0-ULP` delayed-VMEM parity).
- **12 GiB Unified Memory Budget**: `10.72 GiB` total resident at `max_ctx=65536` with `dflash2=1, vision=1` (`1.28 GiB` OS/DRM headroom).
- **Zero-Context Adversarial Audit**: Independently audited across all C11 grammar, HTTP/SSE/JSONL server, speculative runtime, and Python evaluation code; all 19 findings (`C1–C6`, `H1–H8`, `M1–M4`, `L1`) resolved and locked with permanent regression assertions in `test_adversarial_audit_regressions` and `agent_eval_suite.py --selftest`.

### 6.2 Controlled Steam Deck OLED (`gfx1033`) A/B Speedups (`./test_agent_workloads`)
- **201,088-Vocab Constrained Sampling Overhead**: `2.7 ms` one-time schema bind; **`1.03 µs/step`** GPU Top-16 fast path (`0` USWC `804 KiB` scans); **`41.7 µs/step`** 256-bucket fallback.
- **Multi-Turn Follow-Up Prompt Caching (`T2_multi_turn_loop`)**: **`92.4%`** of Turn 2+ prompt tokens skipped via **`100%` (`14/14`) `IK2_RING_HIT_LIVE_EXACT`** hits (`0 B` VRAM copied).
- **Workload F (`6`-Tool Structured Call, `75` gen tok)**:
  - `lossless`: **`2.79 s` E2E / `27.54 tok/s`** vs `5.82 s` Warm-NoRing (**`2.08×` E2E, `1.58×` decode**) and `7.66 s` Cold CLI (**`2.74×`**), TTFT **`103.7 ms`** (`15.2×` vs Warm-NoRing, `33.0×` vs Cold), `36/75` tokens schema-forced.
  - `--fast`: **`1.61 s` E2E / `47.88 tok/s`** vs `3.37 s` Warm-NoRing (**`2.10×` E2E, `1.56×` decode**) and `5.21 s` Cold CLI (**`3.24×`**), TTFT **`62.7 ms`**.
  - `--turbo`: **`1.15 s` E2E / `67.47 tok/s`** vs `2.51 s` Warm-NoRing (**`2.18×` E2E, `1.55×` decode**) and `4.35 s` Cold CLI (**`3.78×`**), TTFT **`53.1 ms`**.
- **Workload G (`4`-Turn Chained Agent Episode, `198` gen tok, cold Turn-0 prompt included fairly)**:
  - `lossless`: **`10.68 s`** vs `18.82 s` Warm-NoRing (**`1.76×`**), `19.19 s` DiskPFX-CLI (**`1.80×`**), and `26.18 s` Cold-CLI (**`2.45×`**), `54` tokens schema-forced.
  - `--fast`: **`6.18 s`** vs `11.02 s` Warm-NoRing (**`1.78×`**), `14.17 s` DiskPFX-CLI (**`2.29×`**), and `18.38 s` Cold-CLI (**`2.97×`**).
  - `--turbo`: **`4.58 s`** vs `8.45 s` Warm-NoRing (**`1.85×`**), `12.25 s` DiskPFX-CLI (**`2.67×`**), and `15.81 s` Cold-CLI (**`3.45×`**).
- **Workload H (`2K` Bilingual ASR Call-Transcript Structured Summary, `144` gen tok, `100%` Schema Validity)**:
  - `lossless`: `15.61 ->` **`18.22 tok/s` (`1.17×`)**, `58` tokens schema-forced + `3` entity-SAM tokens.
  - `--fast`: `27.33 ->` **`31.82 tok/s` (`1.16×`)**, `58` tokens schema-forced + `3` entity-SAM tokens.
  - `--turbo`: `39.15 ->` **`45.88 tok/s` (`1.17×`)**, `58` tokens schema-forced + `3` entity-SAM tokens.
