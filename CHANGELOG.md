# Changelog

## Wave-3 "Kilofold" Architecture & Bare-Metal RDNA 2 (`gfx1033`) Suite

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


All notable changes to `exl3deck` are documented in this file.

## [2026-12-08] — Wave-2.1 (`400x` Suite + Steam Deck OLED Hardware Regression Fixes)

### Highlights
- **Software-Pipelined `gfx1033` Assembly Kernels (`exl3_mcg_gemv.s`, `nvfp4_gemv.s`, `block_fp8_gemv.s`, `flash_attn_swa_gqa.s`, `inkling2_aux_ops.s`, `inkling2_fused_ops.s`, `inkling2_pk16_max.s`):**
  - Pipelined VMEM/MFMA/VALU scheduling across decode and verify kernels (`132/132` CLI ELF kernels pass `verify_kernels.py` with `0` scratch spills and `0` LDS bank conflicts).
- **`IK2PFX02` Differential Session Ring & 4-Thread `pread` Prefix Cache (`prefix_cache.{h,c}`):**
  - 1024-byte MAC-protected header, `SIGBUS`-immune 4-thread `pread` cold restore, differential session rewind, and `pthread_atfork` hardening.
- **AVX2 Online-Max Karamata Sampler & 65K Pair-Table / 4-Way Batch BPE (`inkling2_engine.c`, `bpe_tokenizer.{h,c}`):**
  - Single-pass AVX2 top-p / greedy sampling and 4-way batch BPE decode with exact byte parity.
- **Steam Deck OLED Speculative Controller & SAM Trie Regression Fixes (`inkling2_cli.c`, `ngram_drafter.{h,c}`, `test_deck_hw_regressions.c`):**
  - Expanded `pol_v_ms` to 6 preset-scaled buckets (`M4..M64`), restricted Cycle-1 global rescaling to linear `vb <= 1` (`M_t <= 10`), added linear-first cold probing with two-stage `M=32/64` unlock, and clamped `est_tot` downward to online empirical `cf_acc` (fixing Code-RAG `M=1` collapse).
  - Prevented cyclic 31-node De-Bruijn loops at internal SAM tree nodes, added `root_has_alt` gating for unforked phrase boundaries in exact greedy mode (`spec_eps == 0`), and added a 3-step cooldown after consecutive 0-draft DFlash2 self-aborts.

### Verified Live Benchmarks (Steam Deck OLED — `gfx1033`, 12 GiB GTT, `Inkling-2-Mini-EXL3`, 64 gen tokens)

| Workload / Mode | Wave-2.0 | Wave-2.1 | Speedup | Telemetry |
| :--- | :---: | :---: | :---: | :--- |
| **Code-RAG Lossless Spec Decode (`--ngram-seed`)** | `6.95 tok/s` | **`22.98 tok/s`** | **3.31×** | `13 cycles`, `68.0%` accept, `4.92 tok/cycle`, `M8=10 / M32+=0` |
| **`--fast` Preset (opt-in)** | `23.42 tok/s` | **`34.34 tok/s`** | **1.47×** | `16 cycles`, `80.0%` accept, `avg_verify=71.29 ms`, `M32+=0` |
| **`--turbo` Preset (opt-in)** | `30.73 tok/s` | **`39.83 tok/s`** | **1.30×** | `18 cycles`, `69.0%` accept, `3.22 tok/cycle`, `M32+=0` |

## [2026-12-08] — Prefix Cache, Suffix Automaton Co-Drafter & `gfx1033` Kernel Upgrades (`a3b9e70`)

### New Features
- **Block-Merkle 48-Virtual-Layer Prefix Cache (`--prefix-cache <dir>`):**
  - Persists and restores the full coupled state of Inkling-2-Mini's 48 virtual visits (40 SWA KV layers + 8 Full-Attention KV layers + `48×4` 3-tap FP32 short-conv ring histories + optional DFlash2 5-layer rolling KV cache).
  - Keyed by chained 128-bit Merkle digests over 64-token blocks plus a model/config fingerprint, with atomic `tmp+rename` writes, 64-bit payload integrity checks, and partial longest-prefix block hits (`O(N)` single-pass lookup).
- **Online Suffix Automaton (SAM) Co-Drafter & Workspace Seeding (`--ngram-seed <file>`):**
  - Replaces the fixed-window n-gram hash table with a mathematically complete `O(1)`-amortized Ukkonen/Blumer Suffix Automaton over 32-bit token IDs (`< 10 MiB` host RAM, `+0 B` GPU GTT).
  - Supports arbitrary-length Maximal Exact Match (`2..65,535` tokens) with zero collision cap, branch-entropy occurrence tracking for multi-branch tree grafting, and corpus/file pre-seeding with sentinel boundary isolation.
- **Retained-Tree-IB & Isolated `M=1` <-> `M=32` Dispatch:**
  - Patches retained PM4 Indirect Buffers in place across linear (`M=8`) and tree (`M=16`, 86,049 dwords) speculative verification steps, alongside Split-K attention and Chunked-QKVG paths.

### Performance Upgrades
- **Zero-Bank-Conflict XOR-Swizzled `gfx1033` GEMM Kernels (`inkling2_pk16_max.s`, `inkling2_roof_ops.s`, `inkling2_ultra_ops.s`):**
  - Reworked `block_fp8_gemm_*`, `block_fp8_shortlist_*`, and `exl3_trellis_gemm_top8_*` with XOR-swizzled `W_tile` / `X_tile` LDS layouts and software-pipelined 8/16 K-pair `v_dot2_f32_f16` compute loops (**0 LDS bank conflicts** verified across all audited modules).
- **Dense QKVG & Auxiliary Kernel Optimizations (`block_fp8_gemv.s`, `nvfp4_gemv.s`, `inkling2_aux_ops.s`):**
  - Tuned 4-descriptor fused QKVG (`block_fp8_qkvg_4desc_4row_m`, `nvfp4_qkvg_4desc_4row_m`), `flash_attn_swa_gqa_rel_3q_tree_splitk`, and `logits_topk_stats_m` (1-pass greedy argmax + NaN/Inf detection).
- **High-Throughput C11 BPE Tokenizer (`bpe_tokenizer.{c,h}`):**
  - Contiguous string & pre-decoded raw-byte arenas (eliminates 400K+ heap `malloc`/`free` calls; `O(1)` `memcpy` token decode).
  - 256-entry special-token first-byte filter, precomputed `byte_tok_id[256]` lookup table, `O(L log L)` intrusive doubly-linked list + binary min-heap BPE merger (replacing `O(L^2)` `memmove`), and a 4,096-slot direct-mapped pre-token word memoization cache (`>92%` hit rate on code/prose).
- **Faster CPU Sampling (`inkling2_engine.c`):**
  - Inline iterative quicksort + insertion sort (zero indirect comparator calls) with NaN-safe exact full-vocab fallback for nucleus (`top-p`) sampling.

### Verified Benchmarks (Steam Deck OLED — `gfx1033`, 12 GiB GTT, `Inkling-2-Mini-EXL3`)

| Workload / Mode | Measured Result | Notes |
| :--- | :--- | :--- |
| **LPDDR5 `slc` Bandwidth (`pm4_bench bw`)** | **82.19 GB/s** | 256 MB × 16 iters |
| **Peak Compute (`pm4_bench peak`)** | **2.809 TFLOPS** `pk_fma_f16` | **2.503 TFLOPS** `dot2_f32_f16` / **1.018 TFLOPS** `fma_f32` |
| **Block-FP8 Shortlist (`block_fp8_shortlist_4row_m`, `M=7`)** | **1.55 ms (48.6 GB/s)** | **2.19×** speedup over `lut_tiled` (3.40 ms) |
| **Baseline `M=1` Lossless Decode** | **14.91 tok/s** | 14 tok prompt, 64 gen (`logits_sane=YES`) |
| **Lossless Speculative Decode (`--spec-decode 1 --spec-adaptive 1`)** | **13.55 tok/s** *(prose)* / **21.91 tok/s** *(code-RAG)* | 100% exact `M=1` parity; **4.92 tok/cycle** (63.8% accept) on code-RAG with `--ngram-seed` |
| **Prefix Cache Warm Hit (`--prefix-cache`, 113 tok code-RAG)** | **111.6 ms prefill (17.1× faster)** | Cold: 1,906.3 ms -> Warm: 111.6 ms (112/113 tokens restored in **25.14 ms**, 99.1% prefill skipped, bit-exact output & spec telemetry) |
| **`--fast` Preset (opt-in)** | **32.23 tok/s** | In-place LUT3 MoE + NVFP4 dense (`+0 B` RAM) |
| **`--turbo` Preset (opt-in)** | **25.92 tok/s** | In-place LUT2/3 MoE + NVFP4 dense + `top-p 0.85` + `spec-eps 0.25` |

### Verification & Quality Gates
- **Clean Build:** 0 warnings / 0 errors across all 4 C binaries and 16 `gfx1033` assembly modules.
- **`make verify-kernels`:** ALL HARD GATES PASSED — 132/132 CLI kernels (142 ELF symbols), 0 scratch spills, 0 forbidden ops, max decode VGPR 64/64, max roof VGPR 126/128, 0 LDS bank conflicts.
- **`make test-cpu` & `make test-gpu` & `--test-spec-kernels`:** All unit, reference, E2E runtime (including Suffix Automaton, Block-Merkle Prefix Cache, Retained-Tree-IB, Split-K/Chunked-QKVG), and live GPU self-tests passed.

**Full Diff:** `205c40c...a3b9e70` (18 files changed, +3,016 / -780)
