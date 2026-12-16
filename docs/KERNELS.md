# `exl3deck` — `gfx1033` Assembly Kernel Reference

Catalogs the **19 hand-written AMD RDNA 2 (`gfx1033`, Wave32, `amdhsa` ABI) assembly modules** in `src/` (**153/153 CLI-loaded kernels**, `173` total ELF symbols).

## Build Pipeline & Verification Gates (`make -j1 verify-kernels`)
- Assembled via `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033 -filetype=obj` → `ld.lld -shared` (`.elf`) → `llvm-objcopy -O binary --only-section=.text` (`.bin`), with 256-byte aligned entry points loaded via `gfx_kernel_load_elf()` in `src/inkling2_cli.c`.
- `src/verify_kernels.py` enforces:
  1. **Zero Spills & RDNA 2 ISA Gate**: Forbids `scratch_*`, `flat_*`, and RDNA 3+/CDNA ops (`v_wmma*`, `v_mfma*`, `global_load_tr*`, `ds_load_tr*`, `v_dot4_f32_fp8*`).
  2. **Disassembled-ELF Register & ABI Match**: Follows local trampoline branches (`EXL3_GU16_TRAMPOLINE`); verifies `used <= hw_alloc`, `user_sgprs`, `needs_tgid_y`, `lds_bytes`, decode/aux **`<= 64` VGPRs**, roof/GEMM/`dp4a`/FA **`<= 128` VGPRs**, and **`<= 106` effective SGPRs** (`used_s + 2*vcc_used`).
  3. **Fatal Disassembled-ELF 32-Bank LDS Audit**: Symbolically evaluates lane `0..31` addresses post-macro expansion across all 19 `.elf` binaries; fails on any hard 32-bank conflict.
  4. **Delayed-VMEM & Delayed-LGKM Cycle Simulation**: `src/sim_wave32_gfx1033.py` + `src/test_wave5_sim.py` poison un-awaited `global_load*` (`0xBAD0BEEF`) and DS/SMEM (`0xDEAD1D50`) FIFOs until `s_waitcnt vmcnt(N) lgkmcnt(M)` drains.

## Assembly Module Inventory (`src/*.s`)

| Module | Key Kernel Symbols | Purpose |
| :--- | :--- | :--- |
| `bw_slc_bench.s` | `bw_slc_bench` | Double-buffered `global_load_dwordx4 ... slc` LPDDR5 bandwidth benchmark (`~80 GB/s`). |
| `peak_tflops_bench.s` | `peak_dot2_f32_f16`, `peak_pk_fma_f16`, `peak_fma_f32` | 15W Steam Deck OLED VALU ceiling calibration (`~3.15 TFLOPS` FP16). |
| `exl3_mcg_gemv.s` | `exl3_mcg_gemv` | Baseline EXL3 `mcg` (`K=2,3`) + 256-entry Gaussian LUT + `suh`/`svh` WHT16 GEMV. |
| `block_fp8_gemv.s` | `block_fp8_gemv*`, `block_fp8_{gemm,shortlist,qkvg}_4row_m`, `fp8_to_d2_requant`, `d2_gemm_m` | `128×128` OCP E4M3FN Block-FP8 GEMV (0-LDS SWAR+`v_perm_b32` `M=1` & 32K shortlist), small-`M` GEMM, 4-desc QKVG, and D2 draft head. |
| `nvfp4_gemv.s` | `nvfp4_gemv*`, `nvfp4_gemm[_tiled]_m`, `nvfp4_shortlist_4row_m`, `df2_selector_top16_m`, `nvfp4_qkv_3desc_4row_m`, `nvfp4_qkvg_4desc_4row_m`, `nvfp4_gate_up_swiglu_f16_m`, `fp8_to_nvfp4_repack[_calib]` | NVFP4 (E2M1 + per-16 FP8 scale) `v_perm_b32` 0-LDS kernels, indexed shortlist (`<=48` VGPRs), GPU rank-256 DFlash2 bilinear selector (`32` VGPRs), `slc` streaming, tiled `M>=16` prefill, 3-desc DFlash2 QKV, and `IK2LH01` calibrated in-place repack. |
| `exl3_mul1_ops.s` | `exl3_mul1_gemv_k`, `exl3_mul1_gemm_m`, `qsa_sparse_flash_attn_f16` | Zero-LUT procedural EXL3 `mul1` (`0x83DCD12D` + `v_dot4_u32_u8`, `K=2..8`) and Qwen4 QSA top-K sparse Flash-Attention. |
| `inkling2_vision_ops.s` | `vit_layernorm_bf16_f16`, `vit_bias_layerscale_add`, `vit_bias_gelu_f16`, `vit_mhsa_f16` | 23-layer NVFP4 ViT primitives (`<= 32` VGPRs, `0` LDS) for `dense-00002.safetensors`. |
| `inkling2_decode_ops.s` | `exl3_k4_embed_lookup[_m]`, `exl3_hadamard128_scale*`, `exl3_trellis_gemv_top8_v3`, `exl3_trellis_gate_up_top8_v4`, `exl3_trellis_gate_up_swiglu_top8`, `exl3_lut{3,2}_*`, `exl3_h128_svh_reduce8_m`, `rmsnorm_*`, `apply_sparse_penalties_m` | Core `M=1` & `M`-batched decode ops, pure-VALU DPP16 WHT128, top-8 MoE trellis & depth-3 3-slot (`vmcnt(12)/vmcnt(6)`, `56` VGPRs) fused Gate+Up+SwiGLU ON by default, `lgkmcnt(2/1)` LUT3/LUT2 GEMV/GEMM, `v_med3_f32` softcap clamps, and GPU sparse CSR penalty + grammar bitset kernel. |
| `inkling2_loop_ops.s` | `moe_router_top8`, `short_conv4_kv`, `cross_pass_gate_r64` | Phase-2 looped-core reference primitives (router, 4-tap conv, rank-64 cross-pass gate). |
| `flash_attn_swa_gqa.s` | `flash_attn_swa_gqa[_3q][_splitk]`, `flash_attn_merge_splitk`, `swiglu_mul` | Fused 24Q/8KV GQA Flash-Attention with SWA@1024, FP8 KV, and Split-K merge. |
| `inkling2_aux_ops.s` | `l2_clip_logscale_m`, `l2clip_rel_bias_proj_m`, `sconv4_*`, `attn_res_mix_regcache_m`, `message_gate_r64_*`, `moe_router_fused_bf16_top8`, `flash_attn_swa_gqa_rel*` (`_3q`, `_splitk`, `_tree`, `_tree64`, `_prefill`), `qwen3_qknorm_rope*`, `dflash2_bidir_attn*`, `df2_conv2_m`, `kv_compact_branch_fp8`, `logits_topk_stats_m` | Full Inkling-2-Mini & DFlash2 aux suite: L2-clip/rel-bias, register-cached `B<=8` AttnRes (`168` visits), rank-64 gates, fused atomic router, rel-bias Flash-Attention (reverse-K + deferred sink + LPT prefill), bidirectional DFlash2 attention, and GPU top-16 vstats. |
| `inkling2_fused_ops.s` | `block_fp8_qkvg_fused[_4row]_m`, `exl3_h128_svh_swiglu_suh_m`, `rmsnorm_bf16w_h128_f32_m`, `rmsnorm_bf16w_dual_i8_m` | Lossless multi-op fusions including DPP16 WHT128 and 14-bit dual-plane residual INT8 (`q1*a1+q2*a2`) RMSNorm for `dp4a`. |
| `inkling2_spec_ops.s` | `exl3_trellis_gemm_grouped[16]_m`, `moe_group_route[128]_m`, `sconv4_kv_dual_fp8_append_m`, `spec_conf_gate_cond`, `bf16_gemm_*` | `M`-batched speculative verify & `80`-VGPR (`+20%` occ) grouped MoE (`PKT3_COND_EXEC` + `GL2_WB`), dual-head K+V fused `sconv4`+FP8 KV append (`-48` disp/tok), and DPP confidence gate. |
| `inkling2_tiled_ops.s` | `exl3_trellis_gemm_top8_tiled`, `block_fp8_{gemm,shortlist}_lut_tiled`, `flash_attn_swa_gqa_3q_tiled_m` | LDS-tiled `M=16/32` cooperative multi-wave GEMM and attention kernels. |
| `inkling2_roof_ops.s` | `exl3_trellis_gemm_top8_roof`, `block_fp8_{gemm,shortlist}_roof`, `flash_attn_swa_gqa_3q_roof` | `4×8` register outer-product `v_dot2_f32_f16` compute-roof kernels. |
| `inkling2_ultra_ops.s` | `*_ultra` (`trellis`, `block_fp8`, `shortlist`, `flash_attn`) | Large-tile `M=32..128` compute-roof kernels (`pm4_bench` / verifier reference). |
| `inkling2_pk16_ops.s` | `exl3_lut{3,2}_gemm_pk16` (+ `pk16` bench kernels) | Packed `v_pk_fma_f16` LUT3/LUT2 prefill GEMMs. |
| `inkling2_pk16_max.s` | `exl3_trellis_gemm_top8_pk16max`, `block_fp8_{gemm,shortlist}_pk16max`, `flash_attn_swa_gqa_3q_pk16max` | Zero-LDS-conflict XOR-swizzled `v_pk_fma_f16` `M=512` prefill kernels (`16 KiB` LDS). |
| `inkling2_dp4a_ops.s` | `exl3_trellis_gemm_dp4a[_h128]_64x128`, `exl3_trellis_{gate_up,down}_dp4a_top8`, `block_fp8_gemm_dp4a_64x128`, `nvfp4_gemm_tiled_m`, `kv_{compress,dequant}_aged_3bpe` | Direct-INT8 `v_dot4_i32_i8` (`dp4a`) `64×128×64` prefill GEMMs (`2-op` IEEE-1024 MCG magic bias & `14-op` bit-exact FP8→INT8, `14,080 B` 0-conflict LDS, `2.05 TOPS`), `M=1..8` 0-LDS `64`-VGPR `dp4a` MoE decode/verify kernels (`--decode-dp4a`), tiled `64×64×32` NVFP4 GEMM, and `3.125-bpe` WHT128 Lloyd-Max aged KV ops. |
