# Wave-7 Engineering Plan: Roofline & Lossless Speculative Breakthrough (`gfx1033` / Steam Deck OLED)

**Status:** Active Implementation Plan  
**Baseline Commit:** `56f8293` (`main`, Wave-5.5/6 + Wave-4.1 AgentCore)  
**Target Hardware:** Steam Deck OLED (AMD Van Gogh APU, RDNA 2 `gfx1033`, 8 CUs / 16 SIMD32s, ~1.37–1.60 GHz sustained, 16 GiB LPDDR5-6400 / 12 GiB GTT cap, `79.78 GB/s` measured `slc` bandwidth)  
**Reference Model:** `grant-ai/Inkling-2-Mini-EXL3` (26.4B total, 128 experts top-8, 24 physical / 48 virtual layers across 3 loop passes, 201,088 vocab, bundled 5-layer NVFP4 DFlash2 r4 drafter)

---

## 1. Ground-Truth Silicon Bottleneck Audit (Why We Are at `15.45 tok/s` Lossless Today)

Live PM4 profiling on Steam Deck OLED (`a3_fused.err`, 3-pass lossless `M=1`, `62.658 ms/tok`, `1426` dispatches, `939` barriers) and DFlash2 speculative telemetry (`b4_fast.out`) establish the exact physics of every millisecond:

| Component (`M=1` Lossless, 48 Virtual Layers + 201K LM Head) | Bytes / Tok | Measured Time | Effective BW | % of `79.78 GB/s` | Root Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **EXL3 MoE (`exl3_trellis_gemv_top8_v3`, 144 disp)** | ~1.02 GB | **32.23 ms** (`51.4%`) | ~31.7 GB/s | **40%** | **VALU-bound**: `59` VALU ops/tile × `11.94M` tiles = `704.7M` Wave32 VALU ops (~`27.5–32 ms` at 1.37–1.6 GHz), plus separate `gate`/`up` dispatches reading `x_rot` 2× |
| **Dense Block-FP8 QKVG + O (96 disp)** | ~1.25 GB | **~17.6 ms** (`28.1%`) | ~71 GB/s | **89%** | Near LPDDR5 ceiling |
| **Full 201K Block-FP8 LM Head (1 disp)** | **~0.46 GB** | **~5.9 ms** (`9.4%`) | ~78 GB/s | **98%** | Reads all `201,088` vocab rows on every token even when the argmax is provably inside the 32K shortlist (or constrained by JSON/tool grammar) |
| **Aux / SConv4 / MessageGate / Router / Attn (`1,185` disp)** | ~0.10 GB | **~6.97 ms** (`11.1%`) | — | Launch/barrier overhead | Separate K & V `sconv4` dispatches (`96` disp), separate `l2_clip_logscale_m` + `l2clip_rel_bias_proj_m` (`96` disp), `message_gate` split `down`/`up` (`192` disp) |
| **Total Lossless `M=1`** | **~2.83 GB** | **62.66 ms** (`15.45 tok/s`) | **~45.2 GB/s** | **57%** | Hard `79.78 GB/s` roofline = `35.5 ms` (`28.2 tok/s`) full-vocab, `29.7 ms` (`33.7 tok/s`) with exact 2-stage LM head |

And for **Speculative Decoding (`b4_fast.out`)**:
- **DFlash2 draft latency:** **`8.60 ms`** for a `256 MiB` 5-layer NVFP4 drafter whose LPDDR5 bandwidth floor is **`3.28 ms`** (separate Q/K/V dispatches, per-cycle CPU IB rebuild, CPU sync on 2-step chain).
- **Adaptive-M under-drafting:** Averaged only **`1.65` drafted tokens/cycle** (`76` drafted / `46` cycles, `mean_tok/cycle = 1.91`) because conservative backoff (`df_skip_rem = 2..8`) and linear-only `M=4` left acceptance on the table.
- **128-Expert MoE Fan-Out Constraint:** Unlike dense models, `M=8` activates ~`30–38` unique experts (`~4×` MoE bytes) and `M=16` activates ~`60–80` unique experts. Therefore, the lossless speculative sweet spot on `Inkling-2-Mini` is **`M=4..6`** (compact confidence-pruned mini-tree + fast `~4 ms` DFlash2 + hybrid `count==1` GEMV vs `count>=2` GEMM verify).

---

## 2. Hard Constraints & Verification Gates (Non-Negotiable)

1. **Strictly Sequential Steam Deck Execution:** `make -j1`, **at most ONE GPU process at a time**, enforcing `pgrep -x inkling2_cli == 0`, `sync; sleep 2.5`, and `mem_info_gtt_used <= 2048 MiB` between every live silicon run.
2. **Zero-Quality-Loss Parity for Pillars 1–4:** Greedy `M=1` and speculative outputs must match the Wave-5.5/6 lossless reference **bit-for-bit (0-token divergence)** unless explicitly inside an opt-in fast flag.
3. **Hardware Invariants (`AGENTS.md`):**
   - Pure C11 (`-O2 -Wall -Wextra -Werror -std=c11`), raw `gfx1033` assembly, Python 3.9+ stdlib only.
   - `verify_kernels.py`: `0` scratch spills, `0` forbidden ops, `0` LDS bank conflicts, decode VGPR `<= 64/64`, roof VGPR `<= 128/128`.
   - Delayed-VMEM Wave32 simulator (`src/sim_wave32_gfx1033.py`, `src/test_wave5_sim.py`) passes before any new assembly kernel runs on live silicon.
   - Total 64K + DFlash2 + Vision `--dry-run` resident memory stays **`<= 10.80 GiB`** (comfortably under 12 GiB GTT cap).
   - No untested `PKT3_DISPATCH_INDIRECT` + `SET_BASE` on Van Gogh MEC (keep verified `PKT3_COND_EXEC` + `GL2_WB`).

---

## 3. Five-Pillar Execution Plan

### Pillar 1 (Phase 1 — Quick Win): Dual-Head K+V Fused `sconv4` & Aux Dispatch Collapse
**Goal:** Eliminate **48+ PM4 dispatches and 48+ barriers per token** with zero risk and `0-ULP` lossless parity.
- **1A. Dual-Head Fused `sconv4_{static,dynamic}_kv_dual_fp8_append_m` (`src/inkling2_spec_ops.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`):**
  - Merge the separate K (`grid_x=8`) and V (`grid_x=8`) fused ShortConv4+KV-append dispatches into a single **`grid_x=16`** dispatch per virtual layer (`tgid_x < 8` processes K heads 0..7 with L2-clip; `tgid_x >= 8` processes V heads 0..7 with RMSNorm).
  - Pack both K and V pointers/flags into a static 48-layer descriptor table in `scratch_bo` (or compact user SGPRs `<= 16`), preserving full Retained-IB `seq_pos` patching (`ik2_patch_retained_m1_ib` / `ik2_patch_retained_tree_ib`).
  - **Savings:** **`-48` dispatches & `-48` barriers/token** (`~1.2–2.0 ms/tok` pure lossless across all 48 virtual layers).
- **1B. Remove Redundant Barriers Between Independent Aux Dispatches (`src/inkling2_forward.c`):**
  - Overlap independent `l2_clip_logscale_m` / `l2clip_rel_bias_proj_m` and independent residual/norm pairs with `pm4_dispatch_kernel_nobarrier` wherever data hazards are provably absent (verified by `M=1` bit-exact parity).
- **1C. Fix `--turbo` Preset Default (`src/inkling2_cli.c`):**
  - Keep `--prefill-passes 3` in `--turbo` and add default `--rep-penalty 1.08` so `--turbo` no longer triggers the `GL_GL_GL` repetition collapse caused by 2-pass prefill corruption.
- **Verification:** `verify_kernels.py`, `test_wave5_sim.py` dual-head K+V test, `make -j1 test-cpu`, live sequential PM4 profile confirming `1426 → <= 1378` dispatches and 0-token divergence.

---

### Pillar 2 (Phase 2 — High-ROI Pure Lossless): Mathematically Exact 2-Stage LM Head (`--exact-lm-head`)
**Goal:** Cut the `~5.9 ms/tok` (`463 MB`) full 201K LM head down to **`~1.1–1.4 ms/tok`** on >95% of tokens (and 100% of JSON/tool-grammar tokens) with **100.00% provable mathematical argmax identity**.
- **2A. Grammar-Shortlist Fast Path (`src/agent_grammar.{h,c}`, `src/inkling2_cli.c`):**
  - During `ik2_grammar_bind_vocab`, compute a single bit `all_legal_in_shortlist` (or check whether any non-shortlist token is accepted in the current grammar state). Whenever grammar constrains output to tokens inside the 32K shortlist (true on ~99%+ of JSON/tool-call steps), dispatch the existing 32K `block_fp8_gemv_shortlist_lut` (`0.95 ms`) directly instead of scanning all 201K rows (`5.9 ms`).
  - **Savings:** **`-5.0 ms/tok` guaranteed on grammar-constrained agent/tool turns**, 0 extra RAM, 0% quality loss.
- **2B. Exact Cauchy-Schwarz / Low-Rank Residual Bound for Unconstrained `M=1` & Speculative Verify (`src/checkpoint_loader.{h,c}`, `src/inkling2_aux_ops.s`, `src/inkling2_forward.{h,c}`, `src/inkling2_cli.c`):**
  - First, calibrate tightness offline on the real `Inkling-2-Mini-EXL3` `lm_head` tensor (comparing rank-0 row L2 norm vs rank-16/32 PCA residual norm `r_v = ||W_v - U P_v||_2` across real hidden states).
  - Precompute compact tail-bound metadata at startup (`<= 8 MiB` GTT): `U` (`[R, 2304]`), `P_tail` (`[N_tail, R]` FP16), and exact residual norms `r_tail` (`[N_tail]` FP16) + block max bounds (`16` blocks of ~10.5K tail rows).
  - Stage 1: Score the 32K shortlist (`0.95 ms`) + compute exact upper bound `UB_b = max_{v in block b} (h_proj · P_v + ||h_perp||_2 * r_v)` (`~0.15 ms`).
  - Stage 2: Only evaluate tail blocks where `UB_b >= max_shortlist_logit` (skipped via `PKT3_COND_EXEC` on GPU or conditional fallback!). For greedy decoding (`temp=0`), if all tail blocks satisfy `UB_b < best_shortlist_logit`, the 32K shortlist argmax is **mathematically proven identical** to full 201K!
  - For speculative verify (`M=2..8`), evaluate 32K shortlist across all `M` tokens and only run full tail on any rejected/uncertified slot (`M=1` fallback, not `M` rows!).
- **Verification:** Offline float64 proof test + live silicon bit-exact parity check across 256+ generated tokens (comparing `--exact-lm-head 1` vs full 201K reference = 0-token divergence).

---

### Pillar 3 (Phase 3 — Core Lossless Compute Breakthrough): Fused `gate+up` EXL3 MoE & Hybrid `count==1` Verify Routing
**Goal:** Attack the `32.23 ms` (`51.4%`) EXL3 MoE bottleneck on `M=1` and the `M=4..8` MoE verify bottleneck without changing a single EXL3 weight bit.
- **3A. Fused `exl3_trellis_gate_up_top8_v4` (`src/inkling2_decode_ops.s`, `src/inkling2_forward.{h,c}`):**
  - Combine `gate_proj` and `up_proj` into a single `grid_y=8` dispatch reading `x_rot` **once** per K-tile instead of twice (when `gate_proj.suh == up_proj.suh`, which is already verified on all 24 layers of `Inkling-2-Mini-EXL3`!), cutting `x_rot` VMEM loads in half and eliminating **48 MoE dispatches + barriers**.
  - Interleave `gate` and `up` tile loads in a shared depth-2 ring to eliminate any remaining VMEM stall bubbles and maximize dual-issue VALU/VMEM overlap (`vgprs <= 64`, `0` spills, `0` LDS).
- **3B. Audit & Optimize `EXL3_STEP8` Instruction Count & Register Pressure (`src/inkling2_decode_ops.s`):**
  - Benchmark `v_mul_u32_u24` vs packed/interleaved scheduling and `s_setprio` placement in the delayed-VMEM simulator + `pm4_bench` microbenchmark on live silicon to squeeze maximum real sustained clock & VALU IPC under Van Gogh's 15W TDP envelope.
- **3C. Hybrid `count==1` GEMV vs `count>=2` GEMM Verify Routing (`src/inkling2_spec_ops.s`, `src/inkling2_forward.c`):**
  - Profile `M=4` and `M=8` MoE verify (`moe_group_route_m` + `exl3_trellis_gemm_grouped16_m`): identify how many active experts have `count == 1` token vs `count >= 2` tokens and eliminate wasted `M`-tile compute on singleton experts.
- **Verification:** `verify_kernels.py`, Wave32 simulator (`0-ULP` vs `exl3_trellis_gemv_top8_v3`), `pm4_bench` microbenchmark, and live sequential `M=1` + `M=4` A/B silicon run.

---

### Pillar 4 (Phase 4 — The `2×–4×` Lossless Speculative Multiplier): Fast DFlash2 (`8.6 ms` → `~4.5 ms`), GPU-Chained Drafting & MoE-Optimal `M=4..6` Tree
**Goal:** Break past the `M=1` LPDDR5 bandwidth wall with **0.00% quality loss** by halving DFlash2 latency and eliminating adaptive-M's `1.65` tok/cycle under-drafting.
- **4A. DFlash2 Kernel & IB Optimization (`src/inkling2_forward.c`, `src/nvfp4_gemv.s`, `src/inkling2_cli.c`):**
  - Profile `ik2_emit_dflash2_block_conv1ib` per-kernel on live silicon (`--profile-pm4` on DFlash2) to pinpoint every microsecond of the `8.60 ms` draft time.
  - Replace the 3 separate `q_proj`, `k_proj`, `v_proj` dispatches per DFlash2 layer with a single fused 3-descriptor NVFP4 QKV dispatch (reusing `nvfp4_qkvg_4desc_4row_m` pattern: `-10` dispatches, `3×` fewer `x_norm16` reads).
  - Add a **Retained-DFlash2-IB** for fixed `block_size` with in-place dword patching (`cur_tok`, `seq_pos`, `kv_len`) to eliminate per-cycle host PM4 IB rebuild overhead.
- **4B. Wire `spec_conf_gate_cond` v2 + Nested `PKT3_COND_EXEC` into 2-Step Chained DFlash2 (`src/inkling2_cli.c`):**
  - Replace the CPU round-trip between draft block 1 and draft block 2 (`--spec-chain`) with our already-verified GPU `spec_conf_gate_cond` v2 + `GL2_WB` + `PKT3_COND_EXEC` conditional block-2 dispatch.
- **4C. MoE-Optimal `M=4..6` Confidence-Pruned Mini-Tree & Recalibrated Adaptive-M (`src/inkling2_cli.c`):**
  - Tune the adaptive-M cost model (`pol_v_ms`, `pol_df2_ms`, backoff hysteresis) to reflect the faster Wave-7 verify & DFlash2 timings, and add a compact **`M=4..6` branch-2 mini-tree** arm (branching top-2 only at low-confidence positions 1–2) so prose acceptance jumps from `~1.9` → `~2.6–3.4` tok/cycle without triggering `M=16` MoE expert explosion.
- **Verification:** Live sequential lossless speculative parity test (`0-token divergence` vs `M=1` greedy) on prose, code-RAG, and live `--serve` OpenAI tool-calling turns.

---

### Pillar 5 (Phase 5 — Opt-In Near-Zero-Loss Bonus): Calibrated Per-Token Adaptive Loop Early Exit
**Goal:** Add an opt-in, Q-Delta-certified adaptive early exit (`--loop-exit-eps`) that skips pass 3 *only* on trivial high-confidence tokens while keeping all 3 loop passes for hard reasoning, code, and tool-calling tokens.
- Measure real pass-2 → pass-3 top-1 flip rate vs hidden-state cosine delta / pass-2 margin on `eval/datasets/agent_tool_and_call_eval.jsonl`.
- Wire fast GPU early-exit condition (`PKT3_COND_EXEC` skipping layers 30–41 when pass-2 margin exceeds threshold) with zero host stall.
- Gate with sequential `eval/agent_eval_suite.py` (`100%` schema validity, `100%` prompt-injection defense, `<= 1.0%` Q-Delta).

---

## 4. Honest Performance Targets (Steam Deck OLED `gfx1033`)

| Workload / Mode | Wave-5.5/6 Baseline (`56f8293`) | Wave-7 Target | Quality Impact |
| :--- | :---: | :---: | :--- |
| **Plain `M=1` Lossless (3-pass)** | `15.45 tok/s` | **`21–25 tok/s`** | **0.00% (bit-exact)** |
| **Lossless Speculative (Open Prose)** | `~15–17 tok/s` | **`28–38 tok/s`** | **0.00% (bit-exact)** |
| **Lossless Speculative (Code / OpenAI Tool Calls)** | `~26 tok/s` (`--fast`) | **`45–75+ tok/s`** | **0.00% (bit-exact)** |
| **Fast 3-Pass (`--fast --fast-dense-nvfp4 1` + Wave-7)** | `21.13 tok/s` prose / `26.42 tok/s` tools | **`35–48 tok/s` prose / `60–90+ tok/s` tools** | **Q-Delta `< 1%`** |
