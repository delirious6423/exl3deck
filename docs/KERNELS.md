# `exl3deck` — `gfx1033` Assembly Kernel Reference

This document catalogs the 16 hand-written AMD RDNA 2 (`gfx1033`, Wave32, `amdhsa` ABI) assembly modules in `src/` (**140/140 CLI-loaded kernels**, 150 total symbols) and explains how they are assembled, loaded, simulated, and audited.

## Build & Binary Pipeline

Each `.s` file is assembled and linked via `src/Makefile`:

```bash
llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033 -filetype=obj <kernel>.s -o <kernel>.o
ld.lld -shared <kernel>.o -o <kernel>.elf
llvm-objcopy -O binary --only-section=.text <kernel>.elf <kernel>.bin
```

- All `.globl` kernel entry points are **256-byte aligned** for `COMPUTE_PGM_LO`.
- `inkling2_cli.c` loads symbols from `.elf` files via `gfx_kernel_load_elf()` in `load_all_kernels()`, passing explicit VGPR, SGPR, user-SGPR, and LDS byte allocations.

---

## Static Verification Gates (`make verify-kernels`)

`src/verify_kernels.py` runs four automated checks across all `.s` sources and `.elf` binaries:

1. **Zero Scratch Spills & ISA Gate:** Rejects any `scratch_load*`, `scratch_store*`, `flat_load*`, `flat_store*`, and any RDNA 3+ instructions (`v_wmma*`, `global_load_tr*`, `ds_load_tr*`, `v_dot4_f32_fp8*`).
2. **Disassembly Register Cross-Check:** Disassembles every `.elf` with `llvm-objdump -d --mcpu=gfx1033` and verifies every kernel loaded in `inkling2_cli.c`:
   - `used_vgprs <= hw_vgpr_alloc` and `used_sgprs <= hw_sgpr_alloc` (rounded to 8-register hardware granularity)
   - Decode / auxiliary / FP8 / NVFP4 kernels: **≤ 64 VGPRs/wave**
   - Compute-roof GEMM / Flash-Attention kernels: **≤ 128 VGPRs/wave**
   - All kernels: **≤ 106 SGPRs**
3. **Static 32-Bank LDS Conflict Audit (Advisory):** Symbolically tracks per-lane (`tid = 0..31`) LDS addresses for `ds_read_*` / `ds_write_*` in the compute-roof modules (`inkling2_pk16_max.s`, `inkling2_ultra_ops.s`, `inkling2_roof_ops.s`) and reports potential bank-conflict sites.
4. **Inner-Loop `cost_lint` (Advisory):** Flags unpipelined `s_waitcnt vmcnt(0)` or low VMEM depth inside backward-branched inner loops.

In addition, `src/sim_wave32_gfx1033.py` and `src/test_wave5_sim.py` provide a delayed-VMEM Wave32 cycle-accurate ISA simulator for verifying numeric accuracy (`<= 4.13e-7` vs float64) and pipeline stalls offline before touching live silicon.

---

## Assembly Module Inventory

### Microbenchmarks & Calibration

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/bw_slc_bench.s` | `bw_slc_bench` | 2× double-buffered `global_load_dwordx4 ... slc` non-temporal LPDDR5 bandwidth benchmark. |
| `src/peak_tflops_bench.s` | `peak_dot2_f32_f16`, `peak_pk_fma_f16`, `peak_fma_f32` | Live silicon TFLOPS ceiling calibration for `gfx1033` under the Steam Deck OLED 15W TDP envelope. |

### Quantized Linear & Trellis Kernels

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/exl3_mcg_gemv.s` | `exl3_mcg_gemv` | EXL3 `mcg` (`K=2` / `K=3`) + 256-entry Gaussian LUT + dual `suh`/`svh` 16-pt WHT GEMV. |
| `src/block_fp8_gemv.s` | `block_fp8_gemv*`, `block_fp8_gemm_4row_m`, `block_fp8_shortlist_4row_m`, `block_fp8_qkvg_4desc_4row_m`, `fp8_to_d2_requant`, `d2_gemm_m` | `128×128` OCP E4M3FN Block-FP8 dense/unembed GEMV & small-`M` GEMM, 32K shortlist variants, 4-descriptor fused QKVG, and D2 drafter requant/GEMM. |
| `src/nvfp4_gemv.s` | `nvfp4_gemv*`, `nvfp4_gemm_m`, `nvfp4_gate_up_swiglu_f16_m`, `nvfp4_qkvg_4desc_4row_m`, `fp8_to_nvfp4_repack` | NVFP4 (E2M1 + per-16 FP8 E4M3 scale) kernels with `slc` streaming weight/scale loads for DFlash2 r4 drafter, vision encoder, and opt-in in-place `--fast-dense-nvfp4` repacking. |

### Decode, Looped-Transformer & Auxiliary Kernels

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/inkling2_decode_ops.s` | `exl3_k4_embed_lookup`, `exl3_hadamard128_scale_*`, `exl3_trellis_gemv_top8*`, `exl3_trellis_gate_up_top8_v4`, `exl3_lut3_gate_up_top8`, `exl3_lut2_gate_up_top8`, `exl3_h128_svh_reduce8_m`, `exl3_k3/k2_repack_lut*_inplace`, `exl3_lut3/lut2_gemv/gemm_*`, `rmsnorm_*`, `bf16_gemv_f32`, `kv_cache_append_fp8`, `swiglu_softcap_f32`, `logit_softcap_f32` | Core `M=1` decode primitives, EXL3 K4 embedding lookup, H128 WHT, top-8 MoE trellis GEMVs, Wave-7 fused Gate+Up top-8 MoE trampolines (`grid_y=16`, `-48` dispatches/tok), and opt-in in-place LUT3/LUT2 repacking & kernels (`--fast-moe-lut`). |
| `src/inkling2_loop_ops.s` | `moe_router_top8`, `short_conv4_kv`, `cross_pass_gate_r64` | Phase 2 looped-transformer primitives: top-8 MoE router, 4-tap KV short-convolution, and rank-64 cross-pass message gate. |
| `src/flash_attn_swa_gqa.s` | `flash_attn_swa_gqa`, `flash_attn_swa_gqa_splitk`, `flash_attn_swa_gqa_3q*`, `flash_attn_merge_splitk`, `swiglu_mul` | Fused 24Q/8KV GQA Flash-Attention with 1,024-token SWA, FP8 KV cache, and split-K parallelization. |
| `src/inkling2_aux_ops.s` | `l2_clip_logscale_m`, `l2clip_rel_bias_proj_m`, `sconv4_*`, `attn_res_mix_*`, `attn_res_mix_regcache_m`, `message_gate_r64_*`, `moe_router_top8_sigmoid_bias`, `moe_router_fused_bf16_top8`, `flash_attn_swa_gqa_rel*` (`_3q`, `_splitk`, `_tree`, `_tree64`, `_prefill`), `qwen3_qknorm_rope*`, `dflash2_bidir_attn*`, `df2_conv2_m`, `kv_compact_branch_fp8`, `logits_topk_stats_m` | Exact `M=1` and `M`-batched Inkling-2-Mini and DFlash2 auxiliary kernels: L2-clip logscale, static/dynamic 4-tap short-conv (linear & tree), register-cached attention residual mixing (`B <= 8` across all 168 dispatches with butterfly Wave32 DPP softmax), rank-64 message gates, relative-position-bias Flash-Attention (including `tree64` and prefill), QK-norm + RoPE, bidirectional DFlash2 attention, and logits top-k stats. |
| `src/inkling2_fused_ops.s` | `block_fp8_qkvg_fused_m`, `block_fp8_qkvg_fused_4row_m`, `exl3_h128_svh_swiglu_suh_m`, `rmsnorm_bf16w_h128_f32_m` | Lossless multi-op fusion kernels eliminating intermediate global memory traffic and PM4 barriers. |

### Batched Verify & Compute-Roof Prefill Kernels

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/inkling2_spec_ops.s` | `exl3_trellis_gemm_top8_m`, `exl3_trellis_gemm_grouped*_m`, `block_fp8_gemm_lut*_m`, `block_fp8_shortlist_lut_m`, `bf16_gemm_f32_m`, `bf16_gemm_tiled_m`, `moe_group_route*_m`, `flash_attn_swa_gqa_*_m`, `rmsnorm_bf16w_m`, `l2clip_kv_append_fp8_m`, `sconv4_dynamic_kv_fp8_append_m`, `sconv4_static_kv_fp8_append_m`, `sconv4_kv_dual_fp8_append_m`, `spec_conf_gate_cond` | `M`-batched register-reused speculative verification kernels, grouped MoE routing/GEMM (`M=2..64`), fused 48-layer ShortConv4 + L2-clip/RMSNorm + FP8 KV append kernels including Wave-7 dual-head K+V `sconv4_kv_dual_fp8_append_m` (`grid_x=16`, `-48` dispatches/tok), and parallel 8-lane Wave32 DPP speculative confidence gate (`PKT3_COND_EXEC`). |
| `src/inkling2_tiled_ops.s` | `exl3_trellis_gemm_top8_tiled`, `block_fp8_gemm_lut_tiled`, `block_fp8_shortlist_lut_tiled`, `flash_attn_swa_gqa_3q_tiled_m` | LDS-tiled `M=16/32` cooperative multi-wave GEMM and attention kernels. |
| `src/inkling2_roof_ops.s` | `exl3_trellis_gemm_top8_roof`, `block_fp8_gemm_roof`, `block_fp8_shortlist_roof`, `flash_attn_swa_gqa_3q_roof` | Coalesced 2D register outer-product (`4×8`) `v_dot2_f32_f16` compute-roof kernels. |
| `src/inkling2_ultra_ops.s` | `exl3_trellis_gemm_top8_ultra`, `block_fp8_gemm_ultra`, `block_fp8_shortlist_ultra`, `flash_attn_swa_gqa_3q_ultra` | Large-tile `M=32..128` compute-roof kernels. |
| `src/inkling2_pk16_ops.s` | `exl3_trellis_gemm_top8_pk16`, `block_fp8_gemm_pk16`, `block_fp8_shortlist_pk16`, `flash_attn_swa_gqa_3q_pk16`, `exl3_lut3_gemm_pk16`, `exl3_lut2_gemm_pk16` | `v_pk_fma_f16` packed-FP16 compute-roof kernels targeting `gfx1033`'s ~3.17 TFLOPS sustained FP16 ceiling (including LUT3/LUT2 prefill). |
| `src/inkling2_pk16_max.s` | `exl3_trellis_gemm_top8_pk16max`, `block_fp8_gemm_pk16max`, `block_fp8_shortlist_pk16max`, `flash_attn_swa_gqa_3q_pk16max` | XOR-swizzled, zero-LDS-bank-conflict `v_pk_fma_f16` kernels for `M=512` prefill. |
