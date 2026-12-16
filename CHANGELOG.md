# Changelog

> Historical pre-P0 release notes (Waves 2.1–7) are preserved in git tag `history/wave7-docs` (`git show history/wave7-docs:CHANGELOG.md`).

## [2026-12-16] — Stage 2 (`U09`–`U16`): RDNA 2 ISA Endgame (`dp4a` MoE, 0-LDS SWAR FP8, Depth-3 SwiGLU, 80-VGPR `grouped16` & `RSRC1` Sweep)
- **0-LDS SWAR FP8 & `M=1..8` `dp4a` EXL3 MoE (`src/block_fp8_gemv.s`, `src/inkling2_dp4a_ops.s`, `src/inkling2_cli.c`)**: Converted `block_fp8_gemv[_shortlist]_lut` to bit-exact 0-LDS SWAR+`v_perm_b32` (`s_sub_lo=0x1E1C1800`, `0 B` LDS, `max_err=0.00e+00`, `60.0 GB/s` on silicon); added 0-LDS `64`-VGPR `exl3_trellis_{gate_up,down}_dp4a_top8` (`M=1..8`, `cos=0.999970` in `sim_wave32`, wired under `--decode-dp4a`) and `--exact-lm-head` 2-stage FP8 shortlist path.
- **Depth-3 Fused Gate+Up+SwiGLU & 80-VGPR `grouped16` (`src/inkling2_decode_ops.s`, `src/inkling2_spec_ops.s`, `src/inkling2_aux_ops.s`, `src/inkling2_fused_ops.s`)**: Upgraded `exl3_trellis_gate_up_swiglu_top8` to depth-3 3-slot `vmcnt(12)/vmcnt(6)` (`56` VGPRs, `0-ULP`, `0.783 ms` vs `0.792 ms` sep; enabled ON by default, live `--bench-2k` GPU sum `64.04 → 62.17 ms`, live `M=1` NIAH decode `16.93–16.98 tok/s` with `M=1` vs `spec-m8` EXACT MATCH); dropped `exl3_trellis_gemm_grouped16_m` `96→80` VGPRs (`+20%` occ, `0-ULP`); added depth-2 ping-pong prefetch to `moe_router_fused_bf16_top8` (`32` VGPRs), `lgkmcnt(2/1)` in `LUT3/2`, and `v_med3_f32` clamps.
- **Measure-First `RSRC1` Sweep & Gates (`src/amdgpu_pm4.{h,c}`, `src/bench_main.c`)**: Added `pm4_bench rsrc1_sweep` (`MO=1,WGP=0,lds=0` won at `59.99 GB/s` vs `WGP=1` `59.47`, `MO=0+WGP=1` `45.24`, `dummy_lds=16K/32K` `22.9–23.0 GB/s` → non-winners kept OFF). Live 36-task/50-turn `agent_eval_suite --sweep-presets`: `--fast-agent` PASS (`Q-Delta=+0.0032`, `100%` prompt-injection defense, `100%` numeric grounding, `97.4%` Turn-2+ live-exact LCP), **153/153 CLI kernels** (`173` ELF symbols, `0` spills, `0` LDS conflicts), **20/20** `--test-spec-kernels`, `0` ASan/UBSan/LSan/BO leaks, 64K `--dry-run` **`10.72 GiB`**.

## [2026-12-16] — Stage 1 (`U01`–`U08`): PM4/Aux Hygiene, NVFP4 Shortlist, GPU Selector & LFU `ecache`
- **NVFP4 Shortlist & GPU DFlash2 Selector (`src/nvfp4_gemv.s`, `src/inkling2_forward.c`, `src/inkling2_cli.c`)**: Added 0-LDS `nvfp4_shortlist_4row_m` (`48` VGPRs, `0-ULP` vs `nvfp4_gemm_m`, unblocking Pillar 2A grammar & 32K/49K shortlist under `--fast-dense-nvfp4 1`) and 1-Wave32 `df2_selector_top16_m` (`32` VGPRs, `9.54e-7` max err) + `spec_conf_gate_cond` + `PKT3_COND_EXEC` + `spec_k=3` cold short-prompt clamp (`--fast-dense-nvfp4 1` verify `77.77 → 35.06 ms`, draft `8.85 ms`).
- **Branching-Tree Fusion, Aux & PM4 `GLK` Hygiene (`src/inkling2_spec_ops.s`, `src/inkling2_aux_ops.s`, `src/amdgpu_pm4.{h,c}`)**: Enabled branching-tree `sconv4_kv_dual_fp8_append_m` via `tree_parent_ptr` (`+0 B` descriptor), 4-tile `l2clip_rel_bias_proj_m` (`0.027 ms` / 48L) with `uint16_t` `tree_depth_ptr`, skipped `M=1` Split-K at `<256`, converted `168` VMEM-only dispatches `0x0380→0x0300` (`0.44 µs`/barrier), added `GFX_BO_TIER_NO_CPU_ACCESS`, 4-slot `O(1)` BO-list cache, and slice tail-flush upgrade (kept `message_gate_r64_1wg_m` at `M>=3/4` after silicon A/B showed `1.75 ms` vs `4.59 ms` at `M=1`).
- **LFU + First-Touch-Bypass `ecache` & Gates (`src/checkpoint_loader.{h,c}`, `src/test_e2e_runtime.c`)**: Upgraded C2 fallback `ecache` to LFU + age-tiebreak + 8-slot first-touch bypass (`60.97%` vs `48.04%` LRU, `+26.9%` rel on 2048 MiB unit check; `98.9%` live `--bench-2k` hit rate). Live 5-task agent eval: `28.53` lossless / `29.18 tok/s` `--fast` (`100%` schema, `Q-Delta = 0.0000` lossless spec), **151/151 CLI kernels** (`171` ELF symbols, `0` spills, `0` LDS conflicts), **20/20** live `--test-spec-kernels` PASS, `0` ASan/LSan/BO leaks, 64K `--dry-run` **`10.72 GiB`**.

## [2026-12-15] — P4 Inkling-2-Mini Lossless Levers (`78e0ccd`, Current Baseline)
- **Direct-INT8 `v_dot4_i32_i8` (`dp4a`) Dense & MoE Prefill (`src/inkling2_dp4a_ops.s`, `src/inkling2_forward.c`)**:
  - 2-op IEEE-1024 FP16 magic-bias MCG→INT8 conversion (`exl3_trellis_gemm_dp4a[_h128]_64x128`, exact across all 65,536 codewords, `1.08–1.11×` over `pk16max`, `cos = 0.999966`).
  - 14-op branchless zero-LDS OCP FP8→INT8 `block_fp8_gemm_dp4a_64x128` (`120` VGPRs, `14,080 B` 0-bank-conflict LDS, `1.94–2.05 TOPS`, `1.51–1.78×` over `pk16max`), wired under `--prefill-dp4a 1`.
  - **Live Steam Deck OLED 996-tok 3-pass prefill**: `7,914.0 ms` (`125.9 tok/s`) → **`6,239.4 ms` (`159.6 tok/s`, `1.27×`)**.
- **Hot-First UMA `VRAM` Tiering & Residency Accounting (`src/amdgpu_pm4.{h,c}`, `src/inkling2_cli.c`)**:
  - `GFX_BO_TIER_HOT_VRAM` (`128 MiB` Gamescope reserve) + `GFX_BO_TIER_WARM_VRAM` (`384 MiB` reserve) + `in_vram` tracking (`212.5–326.3 MiB` hot in dedicated UMA VRAM), hoisting hot BOs ahead of C2 OOM guard so `3,072/3,072` experts stay 100%-GTT resident (`113.3 s` LRU fallback → `6.24 s`).
- **Retained-DFlash2-IB Replay & Dual-Acc Fused Gate+Up+SwiGLU (`src/inkling2_decode_ops.s`, `src/inkling2_forward.c`)**:
  - Slot-patched `g_retained_df2_bo[0..1]` in UMA VRAM (`8/8` configs bit-exact) + `exl3_trellis_gate_up_swiglu_top8` (`48` VGPRs, `1024 B` LDS, `0-ULP` on silicon under `IK2_FUSED_GU_SWIGLU=1`).
  - Gates: **149/149 CLI kernels** (`169` ELF symbols across `19` `.s` files), `0` spills, `0` LDS conflicts, **18/18** live `--test-spec-kernels` PASS, `0` ASan/UBSan/LSan leaks, `0` leaked BOs.

## [2026-12-15] — P0–P3 Hardening, Roofline, Sparse 64K KV, Calibration & ViT (`9cd8049`)
- **P0 Correctness & Verifier**: Fixed BPE punctuation merge bypass, `sample_verified_tree_swor` full-vocab + `Philox4x32-10` + `min_p`, disabled broken mid-sequence `--loop-exit-eps`, fixed VMEM prefetch-defeat tails, hardened `verify_kernels.py` (fatal disassembled-ELF 32-bank LDS + trampoline audit) & `sim_wave32_gfx1033.py` (`lgkm_fifo` `0xDEAD1D50`), and hardened `agent_server.c` (`/shutdown` auth, disconnect cancel, Turn-Ring leak fix).
- **P1 Decode & Agent Speedups**: Zero-DS pure-VALU DPP16 `row_xmask` sweep (`-2,700+ lgkmcnt(0)`/tok), `v_perm_b32` 0-LDS NVFP4/D2 unpack, 3-desc DFlash2 QKV, GPU sparse CSR penalties (`apply_sparse_penalties_m`), Pillar 2A FP8 grammar shortlist, Ratio-of-Sums spec governor, fixed `W_ring = 2048` SWA ring, `PIN_SLOTS = 2` Turn Ring, and Shadow-SAM.
- **P2 Prefill, Sparse GPUVM KV & TDR Guard**: Added `inkling2_dp4a_ops.s`, `rmsnorm_bf16w_dual_i8_m`, `nvfp4_gemm_tiled_m` (`1.93×`), LPT reverse Q-tiles + reverse K-tiles/deferred sink, `kv_{compress,dequant}_aged_3bpe`, sparse `SlabTokens=1024` GPUVM KV (`AMDGPU_VA_OP_MAP`), and `amdgpu_cs_query_reset_state2`.
- **P3 Calibration, Multi-Model ISA & ViT**: `IK2LH01` 3-loop Hessian NVFP4 sidecar (`20.49 dB` SQNR), `IK2DV01` 49K bilingual draft vocab (`14,420` CJK tokens), stock-8GB `repack_cold_experts_k2.py`, `model_arch.{h,c}` + `.tiktoken` + `exl3_mul1_ops.s` + `engram_loader.{h,c}`, and on-demand 23-layer NVFP4 ViT (`inkling2_vision.{h,c}`).

### Verified Live Steam Deck OLED (`gfx1033`) Baseline Benchmarks (`grant-ai/Inkling-2-Mini-EXL3`, 100%-GTT)

| Workload / Mode | Measured Result | Notes |
| :--- | :--- | :--- |
| **996-Tok 3-Pass Prefill (`P4` `--prefill-dp4a 1`)** | **`6,239.4 ms` (`159.6 tok/s`)** | `+26.8%` vs `125.9 tok/s` `pk16max`; `3,072/3,072` experts resident |
| **DFlash2 r4 5-Layer Draft (`--bench-spec-32k`)** | **`5.05 ms` (`33.46 tok/s` @ 32K)** | `-41.3%` vs `8.60 ms`; `66 MiB` live sparse KV of `528 MiB` VA |
| **Plain `M=1` Decode (`--bench-2k`)** | `lossless`: **`15.63–16.55`** \| `--fast`: **`21.87`** \| `--turbo`: **`25.62 tok/s`** | `--turbo + IK2LH01` reaches **`72.02 GB/s` (`90.0%` LPDDR5 BW)** |
| **Live 5-Turn Agent Sweep (`--agent-jsonl`, 4K)** | `lossless`: **`19.66`** \| `--fast`: **`22.42`** \| `--turbo`: **`35.00 tok/s`** (`48.21` pk) | `--fast`: **`0.0000` Q-Delta**, **`144.8 ms`** Turn-2+ TTFT (`99.8%` `live-exact`) |
| **Live `--serve` OpenAI Tool Call (`set_gpu_tdp`)** | `lossless`: **`22.31`** \| `--fast`: **`31.81 tok/s`** (`75.4%` acc) | `100%` valid JSON, `0` BO leaks |
| **Bilingual `zh-TW` JSON (`IK2LH01` + 49K `IK2DV01`)** | **`18.21 tok/s`** (`+34.8%` vs `13.51` lossless) | `100%` zero-hallucination numeric/entity extraction |
| **23-Layer NVFP4 ViT (`--test-vision`)** | `80²`: **`64.8 ms`** \| `160²`: **`112.4 ms`** \| `320²`: **`304.5 ms`** \| `640²`: `3.37 s` | `170.0 MiB` on-demand slab, `5` TDR-safe sub-IBs, `nans=0` |

## Earlier Milestones (Archived in `history/wave7-docs`)
- **Wave-7 (`2026-12-11`)**: `sconv4_kv_dual_fp8_append_m` (`-48` disp/tok), in-place `Wr` + `201K lm_head` NVFP4 repack, `cand_tree4`/`cand_tree8`, and `exl3_trellis_gate_up_top8_v4` (`-48` disp/tok).
- **Wave-5.5 / Wave-6 (`2026-12-11`)**: `attn_res_mix_regcache_m`, `slc` NVFP4 streaming, AMDGPU context priority, async sub-IB prefill slicing, native Inkling-2 chat/tool framing, and Python LSM sawtooth compaction proxy.
- **Wave-4 AgentCore (`2026-12-08`)**: Pushdown JSON-Schema/OpenAI-tools PDA + forced co-drafter, persistent `--serve` HTTP/SSE & `--agent-jsonl` daemon, 8-slot in-VRAM LCP Turn Ring, and 36-task / 50-turn bilingual `agent_eval_suite.py`.
- **Wave-3 Kilofold (`2026-12-08`)**: Shared-ELF `.text` BO cache (`16` BOs), `PKT3_COND_EXEC` + `GL2_WB` grouped MoE, `IK2BPE02` mmap sidecar (`1.66 ms`), `IK2SAM01` binary SAM (`1.81 ms`), `IK2PFX03` delta KV cache (`6.55 ms`), and `IK2MEMO1` ledger (`5.04 µs`).
