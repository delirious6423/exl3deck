# `exl3deck` — `gfx1033` Assembly Kernel Reference

This document catalogs the 19 hand-written AMD RDNA 2 (`gfx1033`, Wave32, `amdhsa` ABI) assembly modules in `src/` (**149/149 CLI-loaded kernels**, 169 total ELF symbols) and explains how they are assembled, loaded, simulated, and audited.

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
2. **Disassembly CFG Register & ABI Cross-Check:** Disassembles every `.elf` with `llvm-objdump -d --mcpu=gfx1033`, follows local branch targets for trampolines (e.g., `EXL3_GU16_TRAMPOLINE`), and verifies every kernel loaded in `inkling2_cli.c`:
   - `used_vgprs <= hw_vgpr_alloc` and `used_sgprs <= hw_sgpr_alloc` (rounded to 8-register hardware granularity)
   - `user_sgprs`, `needs_tgid_y`, and `lds_bytes` match actual disassembled register/LDS usage
   - Decode / auxiliary / FP8 / NVFP4 / ViT / `mul1` kernels: **≤ 64 VGPRs/wave**
   - Compute-roof GEMM / `dp4a` / Flash-Attention kernels: **≤ 128 VGPRs/wave**
   - All kernels: **≤ 106 effective SGPRs** (`used_s + 2*vcc_used`)
3. **Disassembled-ELF 32-Bank LDS Conflict Audit (Fatal):** Symbolically tracks per-lane (`tid = 0..31`) LDS addresses across **all 19 disassembled ELFs** (post-macro/`.irp` expansion) and fails the build on any hard 32-bank conflict.
4. **Inner-Loop `cost_lint` (Advisory):** Flags unpipelined `s_waitcnt vmcnt(0)` or low VMEM depth inside backward-branched inner loops, plus `ds_swizzle_b32` / `lgkmcnt(0)` telemetry.

In addition, `src/sim_wave32_gfx1033.py` and `src/test_wave5_sim.py` provide a delayed-VMEM (`0xBAD0BEEF`) + delayed-LGKM (`0xDEAD1D50`) Wave32 cycle-accurate ISA simulator for verifying numeric accuracy (`<= 4.13e-7` vs float64) and pipeline stalls offline before touching live silicon.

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
| `src/nvfp4_gemv.s` | `nvfp4_gemv*`, `nvfp4_gemm_m`, `nvfp4_gemm_tiled_m`, `nvfp4_qkv_3desc_4row_m`, `nvfp4_gate_up_swiglu_f16_m`, `nvfp4_qkvg_4desc_4row_m`, `fp8_to_nvfp4_repack`, `fp8_to_nvfp4_repack_calib` | NVFP4 (E2M1 + per-16 FP8 E4M3 scale) kernels with `v_perm_b32` register-LUT decode (0 LDS), `slc` streaming loads, tiled `M>=32` prefill GEMM (`1.93×`), fused 3-desc DFlash2 QKV, and calibrated `IK2LH01` in-place `--fast-dense-nvfp4` repacking. |
| `src/exl3_mul1_ops.s` | `exl3_mul1_gemv_k`, `exl3_mul1_gemm_m`, `qsa_sparse_flash_attn_f16` | Zero-LUT procedural ExLlamaV3 `mul1` (`0x83DCD12D` + `v_dot4_u32_u8`, `K=2..8`, depth-2 ping-pong VMEM, 36–52 VGPRs, 0 B LDS) and Wave32 non-WMMA Qwen4 QSA top-K sparse Flash-Attention with L10 reverse traversal + deferred sink (36 VGPRs, 0 B LDS). |
| `src/inkling2_vision_ops.s` | `vit_layernorm_bf16_f16`, `vit_bias_layerscale_add`, `vit_bias_gelu_f16`, `vit_mhsa_f16` | On-demand 23-layer NVFP4 ViT backbone primitives (`<= 32` VGPRs, `0` B LDS, `0` spills) matching `dense-00002.safetensors` BF16 LayerNorm, LayerScale, GELU, and 16-head `head_dim=64` MHSA. |

### Decode, Looped-Transformer & Auxiliary Kernels

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/inkling2_decode_ops.s` | `exl3_k4_embed_lookup[_m]`, `exl3_hadamard128_scale_*`, `exl3_trellis_gemv_top8*`, `exl3_trellis_gate_up_top8_v4`, `exl3_trellis_gate_up_swiglu_top8`, `exl3_lut3_gate_up_top8`, `exl3_lut2_gate_up_top8`, `exl3_h128_svh_reduce8_m`, `exl3_k3/k2_repack_lut*_inplace`, `exl3_lut3/lut2_gemv/gemm_*`, `rmsnorm_*`, `bf16_gemv_f32`, `kv_cache_append_fp8`, `swiglu_softcap_f32`, `logit_softcap_f32`, `apply_sparse_penalties_m` | Core `M=1` & `M`-batched decode primitives, batched EXL3 K4 embedding lookup, pure-VALU DPP16 H128 WHT, top-8 MoE trellis GEMVs, fused Gate+Up top-8 MoE trampolines + 0-ULP dual-acc fused Gate+Up+WHT128+SwiGLU+H128 (`exl3_trellis_gate_up_swiglu_top8`, 48 VGPRs, 1024 B LDS), LUT3/LUT2 repacking & kernels, and GPU sparse CSR penalty + grammar bitset kernel. |
| `src/inkling2_loop_ops.s` | `moe_router_top8`, `short_conv4_kv`, `cross_pass_gate_r64` | Phase 2 looped-transformer primitives: top-8 MoE router, 4-tap KV short-convolution, and rank-64 cross-pass message gate. |
| `src/flash_attn_swa_gqa.s` | `flash_attn_swa_gqa`, `flash_attn_swa_gqa_splitk`, `flash_attn_swa_gqa_3q*`, `flash_attn_merge_splitk`, `swiglu_mul` | Fused 24Q/8KV GQA Flash-Attention with 1,024-token SWA, FP8 KV cache, and split-K parallelization. |
| `src/inkling2_aux_ops.s` | `l2_clip_logscale_m`, `l2clip_rel_bias_proj_m`, `sconv4_*`, `attn_res_mix_*`, `attn_res_mix_regcache_m`, `message_gate_r64_*`, `moe_router_top8_sigmoid_bias`, `moe_router_fused_bf16_top8`, `flash_attn_swa_gqa_rel*` (`_3q`, `_splitk`, `_tree`, `_tree64`, `_prefill`), `qwen3_qknorm_rope*`, `dflash2_bidir_attn*`, `df2_conv2_m`, `kv_compact_branch_fp8`, `logits_topk_stats_m` | Exact `M=1` and `M`-batched Inkling-2-Mini and DFlash2 auxiliary kernels: L2-clip logscale, static/dynamic 4-tap short-conv (linear & tree), register-cached attention residual mixing (`B <= 8` across all 168 dispatches with butterfly Wave32 DPP softmax), rank-64 message gates, relative-position-bias Flash-Attention (including `tree64` and prefill), QK-norm + RoPE, bidirectional DFlash2 attention, and logits top-k stats. |
| `src/inkling2_fused_ops.s` | `block_fp8_qkvg_fused_m`, `block_fp8_qkvg_fused_4row_m`, `exl3_h128_svh_swiglu_suh_m`, `rmsnorm_bf16w_h128_f32_m`, `rmsnorm_bf16w_dual_i8_m` | Lossless multi-op fusion kernels including pure-VALU DPP16 WHT128 and 14-bit dual-plane residual INT8 RMSNorm (`q1*a1 + q2*a2`) for `dp4a` prefill. |

### Batched Verify & Compute-Roof Prefill Kernels

| Module | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `src/inkling2_spec_ops.s` | `exl3_trellis_gemm_top8_m`, `exl3_trellis_gemm_grouped*_m`, `block_fp8_gemm_lut*_m`, `block_fp8_shortlist_lut_m`, `bf16_gemm_f32_m`, `bf16_gemm_tiled_m`, `moe_group_route*_m`, `flash_attn_swa_gqa_*_m`, `rmsnorm_bf16w_m`, `l2clip_kv_append_fp8_m`, `sconv4_dynamic_kv_fp8_append_m`, `sconv4_static_kv_fp8_append_m`, `sconv4_kv_dual_fp8_append_m`, `spec_conf_gate_cond` | `M`-batched register-reused speculative verification kernels, grouped MoE routing/GEMM (`M=2..64`), fused 48-layer ShortConv4 + L2-clip/RMSNorm + FP8 KV append kernels including Wave-7 dual-head K+V `sconv4_kv_dual_fp8_append_m` (`grid_x=16`, `-48` dispatches/tok), and parallel 8-lane Wave32 DPP speculative confidence gate (`PKT3_COND_EXEC`). |
| `src/inkling2_tiled_ops.s` | `exl3_trellis_gemm_top8_tiled`, `block_fp8_gemm_lut_tiled`, `block_fp8_shortlist_lut_tiled`, `flash_attn_swa_gqa_3q_tiled_m` | LDS-tiled `M=16/32` cooperative multi-wave GEMM and attention kernels. |
| `src/inkling2_roof_ops.s` | `exl3_trellis_gemm_top8_roof`, `block_fp8_gemm_roof`, `block_fp8_shortlist_roof`, `flash_attn_swa_gqa_3q_roof` | Coalesced 2D register outer-product (`4×8`) `v_dot2_f32_f16` compute-roof kernels. |
| `src/inkling2_ultra_ops.s` | `exl3_trellis_gemm_top8_ultra`, `block_fp8_gemm_ultra`, `block_fp8_shortlist_ultra`, `flash_attn_swa_gqa_3q_ultra` | Large-tile `M=32..128` compute-roof kernels. |
| `src/inkling2_pk16_ops.s` | `exl3_trellis_gemm_top8_pk16`, `block_fp8_gemm_pk16`, `block_fp8_shortlist_pk16`, `flash_attn_swa_gqa_3q_pk16`, `exl3_lut3_gemm_pk16`, `exl3_lut2_gemm_pk16` | `v_pk_fma_f16` packed-FP16 compute-roof kernels targeting `gfx1033`'s ~3.17 TFLOPS sustained FP16 ceiling (including LUT3/LUT2 prefill). |
| `src/inkling2_pk16_max.s` | `exl3_trellis_gemm_top8_pk16max`, `block_fp8_gemm_pk16max`, `block_fp8_shortlist_pk16max`, `flash_attn_swa_gqa_3q_pk16max` | XOR-swizzled, zero-LDS-bank-conflict `v_pk_fma_f16` kernels for `M=512` prefill. |
| `src/inkling2_dp4a_ops.s` | `exl3_trellis_gemm_dp4a_64x128`, `exl3_trellis_gemm_dp4a_h128_64x128`, `block_fp8_gemm_dp4a_64x128`, `nvfp4_gemm_tiled_m` | Direct-INT8 `v_dot4_i32_i8` (`dp4a`) `64×128×64` prefill GEMMs using 2-op IEEE-1024 FP16 magic-bias quantization (`exl3_trellis_gemm_dp4a[_h128]_64x128`) and 14-op bit-exact zero-LDS OCP FP8→INT8 decode (`block_fp8_gemm_dp4a_64x128`, `1.51–1.78×` over `pk16max`, `1.94–2.05 TOPS`, `14,080 B` 0-bank-conflict LDS), plus tiled `64×64×32` NVFP4 prefill GEMM. |
