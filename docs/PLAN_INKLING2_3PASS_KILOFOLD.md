# Master Specification & 6-Stage Roadmap: `1,000×` Acceleration for Unaltered 3-Pass `Inkling-2-Mini-EXL3` (Zero-OOM Stack)

> **Maintenance Rule:** This is the **only** active optimization backlog (`U01`–`U28`, baseline `78e0ccd`). Delete levers and stage sections from this file as they merge into `main` (recording final metrics in [../CHANGELOG.md](../CHANGELOG.md)). Never delete Section 1.2 (Excluded Traps) or Section 3 (Zero-OOM Contract).

---

## 1. Frozen 3-Pass Scope, Excluded Traps & Multiplicative `1,000×` Equation

### 1.1 Frozen Model & Stack Rules
- **Unaltered 3-Pass `grant-ai/Inkling-2-Mini-EXL3`**: All 24 physical layers / **48 virtual visits** (`entry L0–5`, **`3×` core `L6–17`**, `exit L18–23`), untouched `2.67 bpw` `mcg` safetensors shards, `5:1` SWA@1024 / Full-Attn, 4-tap `sconv4`, NVFP4 `DFlash2` r4 drafter, and 23-layer NVFP4 ViT.
- **Bare-Metal Stack**: Pure C11 (`-O2 -Wall -Wextra -Werror -std=c11`), raw `gfx1033` Wave32 assembly, `libdrm_amdgpu` PM4, Python 3.9+ stdlib tooling (`0` Vulkan/ROCm/Mesa/`llama.cpp`).

### 1.2 Permanently Excluded Ideas (Hardware & Architecture Traps — DO NOT RE-PROPOSE)
1. **Persistent 8-CU Megakernel / `/dev/kfd` AQL Ring**: Stock SteamOS lacks `/dev/kfd` HSA queues on Van Gogh; 8-CU spin-barriers risk `2,000 ms` AMDGPU TDR resets.
2. **128 KiB L2 MCG LUT**: Thrashing ~1 MiB shared GL2 loses to 3-op ALU MCG unpack + 1 KiB LDS LUT.
3. **Dynamic Mid-Sequence `--loop-exit-eps` Pass-3 Skip**: Desynchronizes 48-visit `sconv4` and KV states on subsequent tokens.
4. **`PKT3_DISPATCH_INDIRECT` + `SET_BASE` on Van Gogh MEC**: Use verified `PKT3_COND_EXEC` (`0x22`) + `GL2_WB` (`0x00008380u`) over 64B-aligned condition dwords.
5. **Non-`Inkling-2` Model Swaps**: Out of scope for this roadmap (keep `model_arch.c`, `exl3_mul1_ops.s`, `engram_loader.c` passing tests).

### 1.3 Roofline Bounds & Compounded `1,000×` Target
On `82.19 GB/s` LPDDR5 and `6.34 TOPS` INT8 silicon, one uncached 48-visit `Inkling-2-Mini` pass (`5.4B` active = `10.8 GIOP/tok`) has physical ceilings of `~35–40 tok/s` lossless `M=1` (`~53–60 tok/s` calibrated NVFP4+LUT3) and `~390–450 tok/s` single-pass dense prefill. Reaching **`>= 1,000×` end-to-end agent wall-clock speedup** compounds remaining `gfx1033` ISA/PM4 levers with `Inkling-2`'s **`3×` `L6–17` weight sharing (`75%` of visits)**, **`40 SWA@1024 + 8 Full-Attn` locality (`83.3%` local)**, and **`L5` (`dflash_taps[0]`) pre-loop tapping**:

$$\text{Speedup}_{\text{E2E}} = G_{\text{S1: PM4+DF2}}\;(\text{1.8}\times) \times G_{\text{S2: RDNA2 ISA}}\;(\text{1.6}\times) \times G_{\text{S3: 3-Pass Pipe}}\;(\text{2.1}\times) \times G_{\text{S4: dp4a Grammar}}\;(\text{2.5}\times) \times G_{\text{S5: 40-SWA ModKV}}\;(\text{500}\times\text{ TTFT}) \times G_{\text{S6: DAG+Memo2}}\;(\text{10–1,000}\times) \ge 1{,}000\times$$

---

## 2. Master Unimplemented Lever Inventory (`U01`–`U28` vs `HEAD 78e0ccd`)

| ID | Unimplemented / Unwired Lever | Verified Gap in `HEAD 78e0ccd` (`file:line`) | Stage |
| :---: | :--- | :--- | :---: |
| **`U01`** | `nvfp4_shortlist_4row_m` indexed shortlist GEMV/GEMM | `inkling2_forward.c:2321, 3406`: `!rt->lm_head_nvfp4` disables Pillar 2A grammar shortlist & DFlash2 32K/49K shortlist under `--fast-dense-nvfp4 1` (`201K` scan) | **S1** |
| **`U02`** | GPU `df2_selector_top16` bilinear rank-256 kernel | `inkling2_cli.c:2007, 5446`: `[256, 2304]` NVFP4 row dequant & logit scan still run on Zen 2 CPU across 7 draft slots | **S1** |
| **`U03`** | Wire `spec_conf_gate_cond` + `PKT3_COND_EXEC` 2-block DFlash2 | `inkling2_cli.c:199, 8221`: loaded in VRAM with `0` callers; chained `r4+r4` draft still syncs to CPU & lacks per-step confidence vector / short-prompt `spec_k=3` clamp | **S1** |
| **`U04`** | Branching-tree `sconv4_kv_dual_fp8_append_m` fusion | `inkling2_forward.c:4477, 4480`: gated on `is_linear_sconv`, turning off on `cand_tree4`/`cand_tree8`/`tree64` (`+48–96` disp & `+48` barriers/verify) | **S1** |
| **`U05`** | Hot Aux collapse (`message_gate` `M=1..2`, `l2clip` 32×, `attn_res` 8-CU, `Split-K` `<256`) | `inkling2_forward.c:600, 656` gates `1wg_m` on `M>=3/4` (64× RMSNorm on `M=1..2`); `l2clip_rel_bias_proj_m` recomputes 32×; `attn_res_mix_regcache_m` uses 1/8 CUs at `M=1`; `M=1` Full-Attn splits 16-way at `seq_pos < 256` | **S1** |
| **`U06`** | PM4 `GLK` scalar-cache (`0x0380`→`0x0300`) & barrier cleanup | `inkling2_forward.c`: `182` `GLK`-flushing `pm4_dispatch_kernel` vs `55` `_vmem`; redundant DFlash2 tap/AttnRes barriers + end-of-IB double CS drain | **S1** |
| **`U07`** | `AMDGPU_GEM_CREATE_NO_CPU_ACCESS`, 2 MiB `USERPTR` VA & `O(1)` BO dedup | `amdgpu_pm4.c`: `0` `NO_CPU_ACCESS` BOs, 4 KiB VA align on 300 MiB `USERPTR` shards, `O(N^2)` USERPTR BO-list dedup | **S1** |
| **`U08`** | LFU + age-tiebreak + first-touch-bypass fallback `ecache` | `inkling2_cli.c:7805`: C2 low-RAM / stock-8GB GTT fallback uses plain LRU (1-off cold experts evict hot core experts) | **S1** |
| **`U09`** | `M=1..8` `dp4a` (`v_dot4_i32_i8`) EXL3 MoE, NVFP4 & 3-op `d2_gemm_m` | `inkling2_decode_ops.s` MoE is VALU-bound (`32.2 ms`); `d2_gemm_m` (`s_d2=0x0301FFFD`) & small-`M` NVFP4 verify lack `dp4a` + algebraic zero-point (`Sum(q*x)-z*Sum(x)`) | **S2** |
| **`U10`** | Zero-LDS SWAR+`v_perm_b32` FP8 `M=1` GEMV & `dwordx4` coalescing | `block_fp8_gemv.s` & `inkling2_decode_ops.s`: narrow `dword`/`ubyte`/`ushort` loads & LDS LUT waits (`s_sub_lo=0x1E1C1800` unpacks in 24 VALU/dw, `0` LDS) | **S2** |
| **`U11`** | Depth-3 4-slot (`vmcnt(6)`) `exl3_*_gate_up_swiglu_top8` ON by default | `inkling2_forward.c:2003`: P4 `IK2_FUSED_GU_SWIGLU` defaults OFF (depth-2 trails 3-slot `v4` on cold GTT); needs depth-3 `vmcnt(6)` + `LUT3/2` variants (`-48` disp, `-3.54 MB/tok`) | **S2** |
| **`U12`** | `grouped16_m` `count==1/2` tiers, 2-tile LDS double-buffer & `96→80/64` VGPR drop | `inkling2_cli.c:201` (`96` VGPRs, `0` LDS) & `exl3_lut{3,2}_gemm_grouped16_m` lack singleton tiers; `moe_router_fused_bf16_top8` K-loop unpipelined `vmcnt(0)` | **S2** |
| **`U13`** | Attention `v_dot2_f32_f16`, `v_pk_max/mul_f16` softmax, static causal split & `L11` `M=16..64` GQA tree | `flash_attn_swa_gqa_rel*` uses scalar F32 (`0` `v_pk_max_f16`), re-reads prefix KV `ceil(M/8)`× for `M=16..64`, `M`× at `seq_pos<64`, and branches per causal tile | **S2** |
| **`U14`** | RDNA 2 ISA polish (`+1/+4` LDS pad, aligned `ds_read_b64/b128`, `v_med3_f32`, `LUT3/2` `lgkmcnt`, `pk16` scatter) | `0` `v_med3_f32` clamps across 19 `.s` files; remaining 32-dw strides in `aux_ops.s`/`block_fp8_gemv.s`; unpipelined `ds_read` in `LUT3/2_gemv` & `exl3_mcg_gemv.s` WHT | **S2** |
| **`U15`** | Measure-first `RSRC1_GFX1033` (`MEM_ORDERED=0`, `WGP_MODE`) & dummy-LDS occupancy cap | `amdgpu_pm4.h:72`: untested descriptor & ~4-wave/SIMD cache-thrash cap knobs in `pm4_bench` | **S2** |
| **`U16`** | Certified 2-stage 201K LM head (`--exact-lm-head`) | Unconstrained lossless prose scans `463 MB` (`5.9 ms`) 201K FP8 `lm_head` instead of NVFP4/rank-64 pre-filter + Top-2K exact FP8 | **S2** |
| **`U17`** | **3-Pass Causal Staggered Loop Pipeline** (`[C_{t-2}@P3, C_{t-1}@P2, C_t@P1]` sharing `phys_layers[6..17]`) + `B=3` swarm | `inkling2_forward.c` re-streams `phys_layers[6..17]` (`75%` of visits) `3×` per prefill/batch instead of 1× `3*M_c = 384 <= 512` sweep | **S3** |
| **`U18`** | Grammar `64 KiB` dynamic AST arena (`$ref`/`$defs`, `anyOf`/`oneOf`, `const`, numeric `enum`, >64 tools) | `agent_grammar.h:91`: fixed `MAX_NODES=128`, `MAX_TOOLS=24`, string-only `enum` | **S4** |
| **`U19`** | Tool-turn precision & ASR post-correction grounding (`--max-tools-per-turn`, `T2` Turn-0 promotion) | Prevents spurious multi-tool over-emission, Turn-0 prose hesitation (`tool_calls=[]`), and stale pre-correction number leakage (`-2..3×` retry turns) | **S4** |
| **`U20`** | Bulk-`dp4a` forced-grammar span fast-forward (`K = 12..64` entropy-0 tokens in 1 micro-prefill IB) | `agent_grammar.c` steps `35%–48%` forced JSON/Inkling-2 envelope tokens through `M=4..8` decode instead of `300+ tok/s` `dp4a` micro-prefill | **S4** |
| **`U21`** | Bijective schema-indexed compact tool wire aliasing (`--compact-tool-wire`) | Long JSON argument keys inflate emitted tool token counts `1.8×–2.5×` | **S4** |
| **`U22`** | **Wire `kv_{compress,dequant}_aged_3bpe` into live 32K–64K Full-Attn KV & OOM pressure compaction** | `inkling2_cli.c:3284`: P2 `3.125-bpe` kernels exist in VRAM with **`0` live prefill/decode/`gfx_sparse_kv_t` callers** | **S5** |
| **`U23`** | Bounded NVMe cache quota (`--prefix-cache-max-mb`), `fsync`-before-`rename`, & `/tmp` `tmpfs` evacuation | `prefix_cache.c` lacks disk quota/`fsync`; `run_serial_deck_tests.sh:8` logs to `/tmp` (`tmpfs` stealing GTT RAM) | **S5** |
| **`U24`** | **`IK2MODKV` Position-Decoupled Modular KV Slab Linker** (`40 SWA@1024 + 8 Full-Attn` pre-RoPE slabs) | `IK2PFX03` & `turn_ring` require exact `LCP`; reordered repo/RAG files pay `~204,000 ms` cold 32K prefill | **S5** |
| **`U25`** | Non-blocking HTTP Slowloris guard, `Transfer-Encoding: chunked`, `Expect: 100-continue` & `include_usage` | `agent_server.c`: blocking single-socket `recv()` allows 30 s idle stall; lacks chunked request decoding | **S6** |
| **`U26`** | Mid-stream speculative read-only SSE tool execution (`"x_readonly": true` overlap) | Idle tool runner waits for `<|end_message|>` instead of firing closed read-only tool calls mid-stream | **S6** |
| **`U27`** | 1-Turn dependency-ordered `$ref` Multi-Tool DAG batching (`6–12` ReAct turns → `1–2` turns) | Sequential ReAct loops pay `6–12` round-trips for local inspect/grep/read chains | **S6** |
| **`U28`** | **`IK2MEMO2` Slot-Canonicalized Action Ledger** tapped at `exl3_k4_embed_lookup_m` + `L5` (`dflash_taps[0]`) | `IK2MEMO1` (`0.005 ms`) misses whenever a timestamp, UUID, path, or number literal changes | **S6** |

---

## 3. Stack-Wide Zero-OOM Contract (Enforced Across All Stages)

1. **L0 Build, Serial GPU Lock & `/tmp` Ban (`Makefile`, `tools/run_serial_deck_tests.sh`)**: Strictly `make -j1`; `flock -xn /tmp/exl3deck_gpu.lock` (0-byte lock only — **never write logs/caches to SteamOS `/tmp` `tmpfs`**; use NVMe `$REPO_ROOT/eval/logs` or `~/.cache/exl3deck`); pre-check `pgrep` == 0; post-run TTM drain until `GTT_Used <= 2048 MiB` and `MemAvailable >= 3584 MiB`.
2. **L1 DRM / UMA Tiering & TDR (`src/amdgpu_pm4.{h,c}`)**: Keep `>= 128 MiB` (`HOT_VRAM`), `>= 384 MiB` (`WARM_VRAM`), and `819 MiB` desktop GTT reserves; subtract `/sys/module/ttm/parameters/page_pool_size`; never count `zram` (`SwapFree`) toward GTT when `--allow-swap 0`; never double-count `in_vram` BOs; `NO_CPU_ACCESS` on GPU-only BOs; `< 250 ms` sub-IBs (`gfx_query_reset_state()`); exit `gfx_bo_active_count() == 0`.
3. **L2 Loader C1/C2 Admission & Transient Cap (`src/checkpoint_loader.c`, `src/inkling2_cli.c`)**: 64K `--dry-run` **`<= 10.72 GiB`** (`+0 B` net GPU BOs across Stages 1–6). **C1:** abort cleanly if `MemAvailable <= 1536 MiB + non_weight`. **C2:** allocate hot KV/scratch/DFlash2 BOs first, then auto-downgrade MoE to `0-USERPTR` LFU-bypass GTT `ecache` (`U08`) if `MemAvailable - 1536 MiB < total_moe_bytes`. Cap transient startup repack BOs at `<= 32 MiB` (freed before KV/Turn-Ring init); immediate `MADV_DONTNEED` after GTT copy.
4. **L3 Sparse GPUVM KV Gate (`gfx_sparse_kv_ensure_safe`)**: Fixed `W_ring = 2048` on 40 SWA visits; `SlabTokens = 1024` (`16.5 MiB` FP8 / `6.2 MiB` `3.125-bpe`) on 8 Full-Attn visits. Before mapping any new slab, require `MemAvailable >= 1553 MiB` and `gtt_used + 16.5 MiB <= gtt_safe_total`; on pressure, **compress aged (`> 2048`) slabs in-place via `kv_compress_aged_3bpe` (`U22`)** or return `IK2_ERR_MEM_PRESSURE` (`HTTP 507`).
5. **L4 Zero-Malloc Loops, Turn-Ring Trim & ViT Release (`src/inkling2_forward.c`, `src/agent_server.c`, `src/inkling2_vision.c`)**: Zero `malloc`/`realloc`/`gfx_bo_alloc` in decode, verify, or staggered prefill loops (sub-allocate inside existing `0.38 GiB` `M=512` `scratch_bo`). **C3:** `PIN_SLOTS = 2`, allocate `1.31 GiB` host backups only if post-load `MemAvailable >= 3328 MiB`, add `ik2_turn_ring_trim_on_pressure()` freeing unpinned backups below `1536 MiB`, and release the `170 MiB` ViT working slab post-encode when `MemAvailable < 2048 MiB`.
6. **L5 Server/Proxy Backpressure & NVMe Quotas (`src/agent_server.c`, `src/prefix_cache.c`, `tools/exl3deck_*.py`)**: `--max-inflight 1` (`B <= 3` swarm only if `MemAvailable >= 2560 MiB`), `<= 8/16 MiB` HTTP body caps, disconnect GPU cancel, `PressureBand` watermark tightening, `--prefix-cache-max-mb` (`4096 MiB` NVMe LRU) + `fsync` + `POSIX_FADV_DONTNEED`, and `<= 16 MiB` `MAP_PRIVATE` sidecar index caps.
7. **L6 Post-Stage Telemetry Assertions**: Every stage test MUST log and pass: `dry_run_64k_gib <= 10.72`, `min_mem_available_mib >= 1536`, `peak_gtt_used_mib <= gtt_safe_total_mib`, `swap_delta_mib == 0` (`--allow-swap 0`), `gfx_bo_active_count() == 0`, and `ASan/LSan leaked_bytes == 0`.

---

## 4. Staged Engineering Spec, Expected Improvements & Required Gate Tests

### Stage 1 (`U01`–`U08`) — PM4/Aux Hygiene, NVFP4 Shortlist, GPU `df2_selector_top16`, GPU-Chained DFlash2 & LFU `ecache`
- **Implementation**:
  1. Add `nvfp4_shortlist_4row_m` (`src/nvfp4_gemv.s`, `<= 48` VGPRs, `0` LDS) and remove `!rt->lm_head_nvfp4` blocks in `ik2_emit_unembed` & `ik2_emit_dflash2_unembed_blk_ex` (`U01`).
  2. Move `df2_selector_top16` (`[256, 2304]` NVFP4 bilinear correction + Top-16) onto GPU (`U02`); wire `spec_conf_gate_cond` per-step vector + `spec_k=3` short-prompt clamp + `GL2_WB` + `PKT3_COND_EXEC` between `g_retained_df2_bo[0]` and `[1]` (`U03`).
  3. Enable non-destructive `sconv4_kv_dual_fp8_append_m` on branching trees (`U04`); lower `message_gate_r64_1wg_m` to `M >= 1`, deduplicate 32× `l2clip_rel_bias_proj_m` (+ `tree_depth_ptr`), tile `attn_res_mix_regcache_m` across 8 CUs at `M=1`, skip `M=1` Full-Attn Split-K at `seq_pos < 256` (`U05`); convert `~150+` weight-read dispatches from `0x0380` (`GLK_INV`) to `0x0300` (`_vmem`) & drop double end-of-IB drain (`U06`).
  4. Add `AMDGPU_GEM_CREATE_NO_CPU_ACCESS`, `2 MiB` `USERPTR` VA alignment + `O(1)` BO-list hash cache (`U07`), and `xtllm` LFU + age-tiebreak + first-touch-bypass `ecache` (`U08`).
- **Expected Gain (`+0 B` GPU BOs)**: DFlash2 draft `5.05 → 2.15–2.50 ms` (8-tok GPU chain `~3.9 ms`); `M=1` lossless `16.4 → 18.2–19.6 tok/s`; `--fast` prose `23.3 → 34–42 tok/s`, tools `31.8 → 52–68 tok/s` (`1.5×–2.1×`); C2 fallback `ecache` hits `+18%–28%`.
- **Required Gate**: `make -C src -j1 clean all verify-kernels test-cpu`, `sim_wave32_gfx1033.py`, `test_wave5_sim.py`, ASan/UBSan/LSan, C2 `--ecache-mb 2048` LFU vs LRU unit check, live `--test-spec-kernels`, `--bench-2k --profile-pm4` (`0`-tok `M=1` drift), and `agent_eval_suite.py --ab-compare` (`Q-Delta <= 0.2%`, `MemAvailable >= 1536 MiB`).

### Stage 2 (`U09`–`U16`) — RDNA 2 ISA Endgame: `dp4a` Decode/Verify, Depth-3 Fused Gate+Up+SwiGLU, `v_dot2`/Packed-FP16 FA & 2-Stage LM Head
- **Implementation**:
  1. Add `M=1..8` `exl3_trellis_{gate_up,down}_dp4a_top8` (`<= 64` VGPRs, `rmsnorm_bf16w_dual_i8_m` `36 KiB` scratch + 2-op IEEE-1024 MCG magic bias + `v_dot4_i32_i8` under `--decode-dp4a`), 3-VALU/quad `s_d2=0x0301FFFD` `dp4a` `d2_gemm_m`, and `dp4a` small-`M` NVFP4 verify (`U09`); add 24-VALU 0-LDS SWAR+`v_perm_b32` FP8 `M=1` GEMV and coalesce narrow loads to `16 B` `dwordx4` (`U10`).
  2. Upgrade `exl3_{trellis,lut3,lut2}_gate_up_swiglu_top8` to depth-3 4-slot `vmcnt(6)` (`<= 56` VGPRs, `1024 B` LDS) and enable ON by default (`-48` disp, `-3.54 MB/tok`, `U11`); add `count==1/2` tiers + 2-tile LDS double-buffer + `96→80/64` VGPR drop in `grouped16_m` and depth-2 prefetch in `moe_router_fused_bf16_top8` (`U12`).
  3. Convert `flash_attn_swa_gqa_rel*` QK^T / P·V to `v_dot2_f32_f16` + `v_pk_max/mul_f16` half2 softmax rescale, add static unmasked vs diagonal causal loop split, and complete `L11` `3*M` GQA tree verify for `M=16..64` & `seq_pos < 64` (`U13`); apply `+1/+4` LDS padding, aligned `ds_read_b64/b128`, `v_med3_f32`, `LUT3/2` `lgkmcnt(2/4)`, `pk16` batched scatters (`U14`), isolated `pm4_bench` `RSRC1`/dummy-LDS sweeps (`U15`), and `--exact-lm-head` 2-stage Top-2K FP8 unembed (`U16`).
- **Expected Gain (`+0 B` GPU BOs)**: 3-pass `M=1` `16.4 → 23–26 tok/s` (`32–37` `--fast`); speculative prose `23.3 → 48–64 tok/s` (`2.1×–2.75×`); 32K spec `33.5 → 52–72 tok/s`; live tools `31.8 → 75–105 tok/s` (`2.4×–3.3×`).
- **Required Gate**: Disassembled-ELF 32-bank LDS + `sim_wave32` (`dp4a`/`dot2`/packed-softmax `0`-NaN), per-knob `pm4_bench` win/revert table, live 32K `eval_niah.py --compare-spec` (`100%`), and `agent_eval_suite.py --sweep-presets` (`Q-Delta <= 0.5%`).

### Stage 3 (`U17`) — 3-Pass Causal Staggered Loop Pipeline (`phys_layers[6..17]` `3×` Weight Reuse)
- **Implementation**: For prefill $M \ge 384$, chunk tokens into $M_c = 128$ ($3 \times 128 = 384 \le 512$, reusing existing `0.38 GiB` `scratch_bo` at `+0 B`). Prime $(C_0@P_2,\; C_1@P_1,\; C_2@L_5)$ and sweep `L = 6..17` once per step on $[C_{t-2}^{(P_3)},\; C_{t-1}^{(P_2)},\; C_t^{(P_1)}]$ (`1×` dense `dp4a`/NVFP4 weight read + `1×` 384-token grouped MoE dispatch + per-pass causal `sconv4`/FA into `virt_state[L+24, L+12, L]`), sliced every 4 physical layers (`< 95 ms/IB`). Add optional `--stagger-batch 2..3` multi-branch swarm decode when `MemAvailable >= 2560 MiB`.
- **Expected Gain (`+0 B` GPU BOs)**: 3-pass cold prefill `159.6 → 300–385 tok/s` (`1.9×–2.4×`, `0-ULP` causal parity); `B=3` swarm `2.2×–2.8×` aggregate `tok/s`.
- **Required Gate**: `test_e2e_runtime.c` `0-ULP` staggered-vs-sequential `virt_state[0..47]` parity + 128-tok `0`-divergence decode under ASan/LSan; live 1K–32K prefill `< 200 ms`/slice TDR & `MemAvailable >= 1536 MiB` check.

### Stage 4 (`U18`–`U21`) — `64 KiB` Grammar AST, Tool-Turn Precision, Bulk-`dp4a` Forced-Span Fast-Forward & Compact Wire
- **Implementation**: Replace static `128`-node grammar tables with a `64 KiB` pre-allocated arena supporting `$ref`/`$defs`, `anyOf`/`oneOf`, `const`, numeric `enum`, and >64 MCP tools (`U18`); add `--max-tools-per-turn`, pending-tool Turn-0 auto-promotion, and post-correction numeric grounding framing (`U19`); roll `ik2_grammar_draft_forced_span` up to `K <= 64` entropy-0 tokens on a `248 B` stack clone and commit spans $K \ge 12$ in **one `M = K` `dp4a` micro-prefill IB (`300+ tok/s`)** with mid-span `ik2_stop_stream_push` safety (`U20`); add bijective `--compact-tool-wire` key aliasing (`U21`).
- **Expected Gain (`+0 B` GPU BOs)**: Structured OpenAI tool calls `31.8 → 135–210 eff tok/s` (`4.2×–6.6×` cumulative) + `100%` `schema_validity_rate` (`-2..3×` wasted retry turns).
- **Required Gate**: `test_agent_workloads.c` 64-tool `$ref`/`anyOf` fuzz + `K=64` `dp4a` span `0`-drift vs `M=1` across 50 schemas + Turn-Ring `LIVE_EXACT` check; live 36-task / 50-turn `agent_eval_suite.py` (`jsonl` + `http`, `100%` schema/injection/numeric-grounding).

### Stage 5 (`U22`–`U24`) — Live `3.125-bpe` Aged KV, NVMe Cache Quota & `IK2MODKV` (`40 SWA + 8 Full-Attn`) Modular KV Linker
- **Implementation**: Wire `kv_{compress,dequant}_aged_3bpe` into live `gfx_sparse_kv_t` + `flash_attn_swa_gqa_rel*` for Full-Attn slabs aged `> 2,048` tokens (`U22`); enforce `--prefix-cache-max-mb` (`4096 MiB` NVMe LRU), `fsync`-before-`rename`, and move `run_serial_deck_tests.sh` `LOG_DIR` off `/tmp` (`U23`); add `IK2MOD01` `1,024`-token `Wyhash64` 8-stripe pre-RoPE slabs (`6.19 MiB/1K-tok` `3.125-bpe` + `POSIX_FADV_DONTNEED`), zero-copy `AMDGPU_VA_OP_MAP` assembly, `rope_shift_fp8_slab` (`< 1.8 ms` across 8 Full-Attn visits), and Stage 3 `dp4a` `64`-token seam stitches (`U24`).
- **Expected Gain (`-580 MiB` 64K RAM)**: Dynamic/reordered 32K repo/RAG TTFT `204,000 ms → 240–450 ms` (`450×–850×` TTFT); 64K resident RAM drops `10.72 → ~10.14 GiB` (unlocking `96K–128K` context under 12 GiB).
- **Required Gate**: 5-permutation 32K `eval_niah.py` + seam (`tok 1020..1030`) recall (`100%`) + corrupt-slab fuzz (`0` BO dirtying); 6 GiB slab stream under `--prefix-cache-max-mb 2048 --allow-swap 0` (`<= 2048 MiB` disk, `<= 32 MiB` `MemAvailable` drift, `0` `/tmp`, `0` swap).

### Stage 6 (`U25`–`U28`) — Async HTTP, Streaming Read-Only Tool Overlap, 1-Turn `$ref` Tool DAGs & `L5`-Tapped `IK2MEMO2` Ledger
- **Implementation**: Decouple non-blocking HTTP ingestion (`chunked`, `100-continue`, `include_usage`, Slowloris isolation) from GPU execution (`U25`); fire `"x_readonly": true` tools mid-SSE stream on JSON argument close (`U26`); execute dependency-ordered `{"dag":[...,"$s0.match"]}` batches in 1 turn (`U27`); add `<= 16 MiB` `MAP_PRIVATE` `IK2MEMO2` canonical `$SLOT_0..7` action ledger with Tier-1 (`0.45 ms` skeleton+Merkle hit) and Tier-2 (`3.8 ms` `exl3_k4_embed_lookup_m` + Entry `L0–5` `dflash_taps_va[0]` `cos >= 0.995` hit, **resuming straight from `L5` into `L6–17 (3×) + L18–23` with `0.00 ms` wasted GPU compute on any miss**, `U28`).
- **Expected Gain (`+0 B` GPU BOs)**: Recurring parameterized `deckvox`/`deckglide`/`Paseo` intents `1,610 ms → 0.45–4.0 ms` (`400×–6,200×`); novel 10-op dynamic 32K repo episode `~215 s` cold (`~25 s` warm) → **`~0.19–0.40 s` (`535×–1,130×` end-to-end)**.
- **Required Gate**: 200-pair adversarial negation/missing-param/injection/ASR-self-correction/Slowloris suite (`0.00%` false `IK2MEMO2` hits) + 1,000-turn `--allow-swap 0` mixed daemon soak (`<= +16 MiB` RSS/GTT drift, `MemAvailable >= 1536 MiB`, `0` BO leaks on `/shutdown`).

---

## 5. Cumulative Execution & Gate Matrix

| Stage | Levers | GPU BO Delta | Target Milestone (All 48 Virtual Visits Active) | Blocking Gate |
| :---: | :---: | :---: | :--- | :--- |
| **1** | `U01`–`U08` | `+0 B` (`10.72 GiB`) | DF2 `2.25 ms` (8-tok chain `3.9 ms`); `M=1` `19 tok/s`; tools `55–68 tok/s` | `verify-kernels`, `sim_wave32`, ASan, LFU test, `--test-spec-kernels`, `Q-Delta <= 0.2%` |
| **2** | `U09`–`U16` | `+0 B` (`10.72 GiB`) | Prose `48–64 tok/s`; 32K spec `52–72 tok/s`; tools `75–105 tok/s` (`2.4×–3.3×`) | Disasm 32-bank LDS, `sim_wave32` (`dp4a`/`dot2`), `pm4_bench` wins, 32K NIAH `100%` |
| **3** | `U17` | `+0 B` ($384 \le 512$) | 3-pass prefill `300–385 tok/s` (`1.9×–2.4×`); `B=3` swarm `2.2×–2.8×` | `test_e2e_runtime` `0-ULP` parity + 32K `< 200 ms`/slice TDR gate |
| **4** | `U18`–`U21` | `+0 B` (`64 KiB` host) | Tool calls `135–210 eff tok/s` (`4.2×–6.6×`); `100%` schema (`-2..3×` retries) | 64-tool `$ref` fuzz + `K=64` `dp4a` span `0`-drift + 36-task `agent_eval_suite` |
| **5** | `U22`–`U24` | `0` to `-580 MiB` | Reordered 32K TTFT `240–450 ms` (`450×–850×`); `96K–128K` ctx under 12 GiB | 5-perm 32K NIAH + seam `100%`; 6 GiB stream (`<= 2 GiB` quota, `0` `/tmp`, `0` swap) |
| **6** | `U25`–`U28` | `+0 B` (`<= 16 MiB` mmap) | 10-op 32K episode `0.19–0.40 s` (`535×–1,130×`); recurring intents `0.45–4.0 ms` | 200-case adversarial (`0%` false hits) + 1,000-turn `--allow-swap 0` soak (`0` leaks) |
