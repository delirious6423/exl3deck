/*
 * inkling2_forward.h — 48-Visit PM4 Forward-Pass Graph Builder (Real EXL3 + Decode Ops)
 */

#ifndef INKLING2_FORWARD_H
#define INKLING2_FORWARD_H

#include "amdgpu_pm4.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_NUM_PHYS_LAYERS  24
#define IK2_LOOP_START       6
#define IK2_LOOP_END         17
#define IK2_LOOP_PASSES      3
#define IK2_NUM_VIRT_LAYERS  48
#define IK2_HIDDEN_DIM       2304
#define IK2_EXPERT_INTER_DIM 1152
#define IK2_NUM_EXPERTS      128
#define IK2_TOP_K            8
#define IK2_Q_HEADS          24
#define IK2_KV_HEADS         8
#define IK2_SWA_WINDOW       1024
#define IK2_DFLASH2_LAYERS   5
#define IK2_DFLASH2_INTER    6912
#define IK2_SPEC_MAX_M       128

typedef struct {
    uint64_t w_va;
    uint64_t s_va;
    uint32_t scale2_bits;
} ik2_nvfp4_lin_t;

typedef struct {
    uint64_t        in_norm_va;
    uint64_t        post_norm_va;
    uint64_t        q_norm_va;     /* BF16[128] QK-norm */
    uint64_t        k_norm_va;     /* BF16[128] QK-norm */
    uint64_t        attn_conv_base_va;  /* BF16[2, 2, 2304] */
    uint64_t        attn_conv_proj_va;  /* BF16[576, 2304] */
    uint64_t        mlp_conv_base_va;   /* BF16[2, 2, 2304] */
    uint64_t        mlp_conv_proj_va;   /* BF16[576, 2304] */
    ik2_nvfp4_lin_t q_proj;
    ik2_nvfp4_lin_t k_proj;
    ik2_nvfp4_lin_t v_proj;
    ik2_nvfp4_lin_t o_proj;
    ik2_nvfp4_lin_t gate_proj;
    ik2_nvfp4_lin_t up_proj;
    ik2_nvfp4_lin_t down_proj;
} ik2_dflash2_layer_t;

typedef struct {
    ik2_nvfp4_lin_t     fc;
    ik2_nvfp4_lin_t     selector_hidden_proj; /* 37th NVFP4 module: [256, 2304] */
    uint64_t            hidden_norm_va;
    uint64_t            final_norm_va;
    uint64_t            pred_cb_q_va;         /* S1 U02: GPU VA of pred_cb_q (0 if CPU fallback) */
    uint64_t            pred_cb_sc_va;
    uint64_t            succ_cb_q_va;
    uint64_t            succ_cb_sc_va;
    uint32_t            selector_vocab;
    uint32_t            selector_sc2_comb_bits;
    ik2_dflash2_layer_t layers[IK2_DFLASH2_LAYERS];
    bool                loaded;
} ik2_dflash2_weights_t;

typedef struct {
    uint64_t gate_trellis_va;
    uint64_t gate_suh_va;
    uint64_t gate_svh_va;
    uint64_t up_trellis_va;
    uint64_t up_suh_va;
    uint64_t up_svh_va;
    uint64_t down_trellis_va;
    uint64_t down_suh_va;
    uint64_t down_svh_va;
} ik2_expert_weights_t;

typedef struct {
    /* Legacy synthetic/single-expert fields (kept for test_e2e_runtime compatibility) */
    uint64_t exl3_experts_va;      /* K=2/K=3 mcg trellis expert weights */
    uint64_t shared_suh_va;        /* Shared input Hadamard scales */
    uint64_t shared_svh_va;        /* Shared output Hadamard scales (Rev 3) */
    uint64_t dense_qkv_fp8_va;     /* 128x128 Block-FP8 QKV projection (legacy) */
    uint64_t dense_qkv_scale_va;

    /* Real grant-ai/Inkling-2-Mini-EXL3 dense attention Block-FP8 projections */
    uint64_t wq_fp8_va;            /* [3072, 2304] F8_E4M3 */
    uint64_t wq_scale_va;          /* [24, 18] F32 */
    uint64_t wk_fp8_va;            /* [1024, 2304] F8_E4M3 */
    uint64_t wk_scale_va;          /* [8, 18] F32 */
    uint64_t wv_fp8_va;            /* [1024, 2304] F8_E4M3 */
    uint64_t wv_scale_va;          /* [8, 18] F32 */
    uint64_t wr_fp8_va;            /* [384, 2304] F8_E4M3 (wr_du relative pos query) */
    uint64_t wr_scale_va;          /* [3, 18] F32 */
    uint64_t gate_attn_fp8_va;     /* [3072, 2304] F8_E4M3 */
    uint64_t gate_attn_scale_va;   /* [24, 18] F32 */
    uint64_t dense_o_fp8_va;       /* [2304, 3072] F8_E4M3 (wo_ud) */
    uint64_t dense_o_scale_va;     /* [18, 24] F32 */

    /* Attention modifiers (BF16) */
    uint64_t rel_logits_proj_va;   /* BF16[16, 1024] */
    uint64_t attn_sink_proj_va;    /* BF16[24, 2304] */
    uint64_t q_l2_clip_scale_va;   /* BF16[24, 128] */
    uint64_t rel_l2_clip_scale_va; /* BF16[24, 16] */

    /* 4-tap Short-Convolutions (BF16) */
    uint64_t attn_sconv_w_va;      /* BF16[2304, 1, 4] */
    uint64_t mlp_sconv_w_va;       /* BF16[2304, 1, 4] */
    uint64_t k_sconv_w_va;         /* Local: BF16[1024, 1, 4]; Global static_w: BF16[4, 1024] */
    uint64_t v_sconv_w_va;         /* Local: BF16[1024, 1, 4]; Global static_w: BF16[4, 1024] */
    uint64_t k_sconv_proj_va;      /* Global only: BF16[32, 2304] */
    uint64_t v_sconv_proj_va;      /* Global only: BF16[32, 2304] */

    /* Cross-pass Rank-64 Controllers (core layers L=6..17, BF16): [0]=attn, [1]=k, [2]=v, [3]=mlp */
    uint64_t ctrl_down_va[4];      /* BF16[64, 4608] */
    uint64_t ctrl_forget_va[4];    /* BF16[2304, 64] */
    uint64_t ctrl_gain_va[4];      /* BF16[2304, 64] */

    /* BF16 RMSNorm weights */
    uint64_t attn_norm_va;         /* Local layers: attn_norm.weight BF16[2304] */
    uint64_t q_input_norm_va;      /* Global layers: q_input_norm.weight BF16[2304] */
    uint64_t k_input_norm_va;      /* Global layers: k_input_norm.weight BF16[2304] */
    uint64_t v_input_norm_va;      /* Global layers: v_input_norm.weight BF16[2304] */
    uint64_t mlp_norm_va;          /* All layers: mlp_norm.weight BF16[2304] */

    /* Router + short-conv */
    uint64_t router_w_va;          /* BF16[128, 2304] mlp.gate.weight */
    uint64_t router_bias_va;       /* F32[128] mlp.gate.bias */
    uint64_t conv4_w_va;           /* 4-tap dynamic KV short-conv weights */

    /* All 128 real EXL3 routed experts */
    ik2_expert_weights_t experts[IK2_NUM_EXPERTS];

    /* GPU-resident uint64_t[128] VA pointer tables for zero-sync indirect MoE dispatch */
    uint64_t gate_trellis_ptrs_va;
    uint64_t gate_suh_ptrs_va;
    uint64_t gate_svh_ptrs_va;
    uint64_t up_trellis_ptrs_va;
    uint64_t up_suh_ptrs_va;
    uint64_t up_svh_ptrs_va;
    uint64_t down_trellis_ptrs_va;
    uint64_t down_suh_ptrs_va;
    uint64_t down_svh_ptrs_va;

    /* Load-time verified shared gate_proj.suh & up_proj.suh (contiguous FP16[2, 2304]) */
    uint64_t shared_gu_suh_va;
    bool     has_shared_gu_suh;
    bool     lut3_gate_up;         /* opt-in --fast-moe-lut >=1: K=3 gate/up repacked in-place to LUT3 */
    bool     lut3_down;            /* opt-in --fast-moe-lut >=1: K=3 down repacked in-place to LUT3 */
    bool     lut2_gate_up;         /* opt-in --fast-moe-lut 2: K=2 gate/up repacked in-place to LUT2 */

    /* Opt-in --fast-dense-nvfp4: in-place compacted Block-16 NVFP4 scales inside FP8 buffers (+0 B RAM) */
    uint64_t wq_nv_scale_va;
    uint64_t wk_nv_scale_va;
    uint64_t wv_nv_scale_va;
    uint64_t gate_attn_nv_scale_va;
    uint64_t dense_o_nv_scale_va;
    uint64_t wr_nv_scale_va;
    uint32_t qkvg_nv_gs_bits;      /* P3 IK2LH01 calibrated global_scale (0 => 1/256) */
    uint32_t dense_o_nv_gs_bits;
    uint32_t wr_nv_gs_bits;
    bool     dense_nvfp4;
    bool     wr_nvfp4;

    uint32_t k_bits_gate_up;
    uint32_t k_bits_down;
    uint32_t sink_logit_bits;      /* FP32 learned attention sink logit */
    bool     is_full_attn;
} ik2_layer_weights_t;

typedef struct {
    uint64_t k_cache_va;           /* FP8 E4M3FN K cache [8, kv_cap, 128] */
    uint64_t v_cache_va;           /* FP8 E4M3FN V cache [8, kv_cap, 128] */
    uint64_t kv_scale_va;          /* FP32[8, kv_cap, 2] per-token K/V scales */
    uint64_t conv4_state_va;       /* Legacy 3-tap history buffer */
    uint64_t attn_sconv_state_va;  /* FP32[3, 2304] 4-tap ring state */
    uint64_t mlp_sconv_state_va;   /* FP32[3, 2304] 4-tap ring state */
    uint64_t k_sconv_state_va;     /* FP32[3, 1024] 4-tap ring state */
    uint64_t v_sconv_state_va;     /* FP32[3, 1024] 4-tap ring state */
    uint32_t kv_cap;               /* 1024 for SWA layers, max_ctx for Full layers */
} ik2_virt_state_t;

typedef struct {
    /* Core kernels */
    gfx_kernel_t k_exl3_mcg_gemv;
    gfx_kernel_t k_block_fp8_gemv;
    gfx_kernel_t k_nvfp4_gemv;
    gfx_kernel_t k_moe_router_top8;
    gfx_kernel_t k_short_conv4_kv;
    gfx_kernel_t k_cross_pass_gate_r64;
    gfx_kernel_t k_flash_attn_swa_gqa;
    gfx_kernel_t k_swiglu_mul;

    /* Real-checkpoint decode ops from inkling2_decode_ops.elf */
    gfx_kernel_t k_exl3_k4_embed_lookup;
    gfx_kernel_t k_exl3_k4_embed_lookup_m;
    gfx_kernel_t k_exl3_hadamard128_scale_f32;
    gfx_kernel_t k_exl3_hadamard128_scale_f32_m;
    gfx_kernel_t k_exl3_trellis_gemv;
    gfx_kernel_t k_bf16_gemv_f32;
    gfx_kernel_t k_rmsnorm_bf16w_to_f16;
    gfx_kernel_t k_cast_f32_to_f16;
    gfx_kernel_t k_residual_add_f32;
    gfx_kernel_t k_moe_weighted_accum_f32;
    gfx_kernel_t k_kv_cache_append_fp8;
    gfx_kernel_t k_swiglu_softcap_f32;
    gfx_kernel_t k_logit_softcap_f32;
    /* High-bandwidth & indirect kernels (Phase 2 + Round 2 + Round 3 + Round 4) */
    gfx_kernel_t k_block_fp8_gemv_4row;
    gfx_kernel_t k_block_fp8_gemv_lut;
    gfx_kernel_t k_block_fp8_gemv_shortlist;
    gfx_kernel_t k_block_fp8_gemv_shortlist_lut;
    gfx_kernel_t k_block_fp8_gemm_4row_m;
    gfx_kernel_t k_block_fp8_shortlist_4row_m;
    gfx_kernel_t k_exl3_trellis_gemv_indirect;
    gfx_kernel_t k_exl3_hadamard128_scale_indirect;
    gfx_kernel_t k_flash_attn_swa_gqa_splitk;
    gfx_kernel_t k_exl3_trellis_gemv_top8;
    gfx_kernel_t k_exl3_trellis_gemv_top8_pk;
    gfx_kernel_t k_exl3_trellis_gemv_top8_v2;
    gfx_kernel_t k_exl3_trellis_gemv_top8_v3;
    gfx_kernel_t k_exl3_trellis_gate_up_top8_v4;
    gfx_kernel_t k_exl3_trellis_gate_up_swiglu_top8;
    gfx_kernel_t k_exl3_lut3_gate_up_top8;
    gfx_kernel_t k_exl3_lut2_gate_up_top8;
    gfx_kernel_t k_exl3_hadamard128_scale_top8;
    gfx_kernel_t k_moe_weighted_reduce8_f32;
    gfx_kernel_t k_exl3_h128_svh_reduce8_m;
    gfx_kernel_t k_flash_attn_swa_gqa_3q;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_splitk;
    gfx_kernel_t k_flash_attn_merge_splitk;

    /* Phase 6/7 M-batched register-reused speculative verification + 4-row NVFP4 kernels */
    gfx_kernel_t k_nvfp4_gemv_4row;
    gfx_kernel_t k_nvfp4_gemm_m;
    gfx_kernel_t k_nvfp4_shortlist_4row_m;
    gfx_kernel_t k_df2_selector_top16_m;
    gfx_kernel_t k_exl3_trellis_gemm_top8_m;
    gfx_kernel_t k_block_fp8_gemm_lut_m;
    gfx_kernel_t k_block_fp8_shortlist_lut_m;
    gfx_kernel_t k_flash_attn_swa_gqa_splitk_m;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_splitk_m;
    gfx_kernel_t k_flash_attn_merge_splitk_m;
    gfx_kernel_t k_rmsnorm_bf16w_m;
    gfx_kernel_t k_exl3_hadamard128_scale_top8_m;
    gfx_kernel_t k_moe_weighted_reduce8_m;
    gfx_kernel_t k_moe_group_route_m;
    gfx_kernel_t k_exl3_trellis_gemm_grouped_m;
    gfx_kernel_t k_bf16_gemm_f32_m;
    gfx_kernel_t k_bf16_gemm_tiled_m;

    /* Phase 8 LDS-tiled M=16/32 compute-roof kernels */
    gfx_kernel_t k_exl3_trellis_gemm_top8_tiled;
    gfx_kernel_t k_block_fp8_gemm_lut_tiled;
    gfx_kernel_t k_block_fp8_shortlist_lut_tiled;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_tiled_m;

    /* Phase 9 Coalesced 2D Register Outer-Product M=32/64 compute-roof kernels */
    gfx_kernel_t k_exl3_trellis_gemm_top8_roof;
    gfx_kernel_t k_block_fp8_gemm_roof;
    gfx_kernel_t k_block_fp8_shortlist_roof;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_roof;

    /* Phase 10 Ultra 4-Wave Pipelined M=64/128 compute-roof kernels */
    gfx_kernel_t k_exl3_trellis_gemm_top8_ultra;
    gfx_kernel_t k_block_fp8_gemm_ultra;
    gfx_kernel_t k_block_fp8_shortlist_ultra;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_ultra;

    /* Phase 11 Hybrid PK16 / 2-K-Tile Unrolled M=64/128 compute-roof kernels */
    gfx_kernel_t k_exl3_trellis_gemm_top8_pk16;
    gfx_kernel_t k_block_fp8_gemm_pk16;
    gfx_kernel_t k_block_fp8_shortlist_pk16;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_pk16;

    /* Phase 13 Zero-Loss B_c=4 Ping-Pong Attention + Specialized EXL3/FP8 M=64/128 kernels */
    gfx_kernel_t k_exl3_trellis_gemm_top8_pk16max;
    gfx_kernel_t k_block_fp8_gemm_pk16max;
    gfx_kernel_t k_block_fp8_shortlist_pk16max;
    gfx_kernel_t k_flash_attn_swa_gqa_3q_pk16max;

    /* Stage 1 Inkling-2-Mini Auxiliary & DFlash2 Kernels (inkling2_aux_ops.elf, 12 kernels) */
    gfx_kernel_t k_l2_clip_logscale_m;
    gfx_kernel_t k_sconv4_static_m;
    gfx_kernel_t k_sconv4_dynamic_kv_m;
    gfx_kernel_t k_attn_res_mix_m;
    gfx_kernel_t k_message_gate_r64_m;
    gfx_kernel_t k_swiglu_softcap_mul;
    gfx_kernel_t k_aux_logit_softcap_f32;
    gfx_kernel_t k_moe_router_top8_sigmoid_bias;
    gfx_kernel_t k_rel_bias_proj_m;
    gfx_kernel_t k_flash_attn_swa_gqa_rel;
    gfx_kernel_t k_qwen3_qknorm_rope_m;
    gfx_kernel_t k_dflash2_bidir_attn;

    /* Stage 2 Dynamic Tree-Verification Kernels (inkling2_aux_ops.elf, 4 new kernels) */
    gfx_kernel_t k_flash_attn_swa_gqa_rel_tree;
    gfx_kernel_t k_sconv4_static_tree_m;
    gfx_kernel_t k_sconv4_dynamic_kv_tree_m;
    gfx_kernel_t k_kv_compact_branch_fp8;

    /* Stage 4 Lossless Fused Kernels (inkling2_fused_ops.elf, 3 new kernels -> 84 total) */
    gfx_kernel_t k_block_fp8_qkvg_fused_m;
    gfx_kernel_t k_exl3_h128_svh_swiglu_suh_m;
    gfx_kernel_t k_rmsnorm_bf16w_h128_f32_m;

    /* Stage 5 12-GiB-GTT Pre-MoE & 1-IB DFlash2 & Parallel Aux Accelerators (92 ELF kernels total) */
    gfx_kernel_t k_flash_attn_swa_gqa_rel_splitk;
    gfx_kernel_t k_flash_attn_rel_merge_splitk;
    gfx_kernel_t k_block_fp8_qkvg_fused_4row_m;
    gfx_kernel_t k_df2_conv2_m;
    gfx_kernel_t k_message_gate_r64_down_m;
    gfx_kernel_t k_message_gate_r64_up_m;
    gfx_kernel_t k_attn_res_mix_scores_m;
    gfx_kernel_t k_attn_res_mix_apply_m;
    gfx_kernel_t k_attn_res_mix_1wg_m;
    gfx_kernel_t k_message_gate_r64_1wg_m;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q_splitk;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q_tree;
    gfx_kernel_t k_qwen3_qknorm_rope_f16_m;
    /* v1.2 P1/P2 Aux Micro-Fusions & 32K Tree Split-K / Query-Tiled Prefill */
    gfx_kernel_t k_l2clip_rel_bias_proj_m;
    gfx_kernel_t k_sconv4_static_res_m;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q_tree_splitk;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q_prefill;
    gfx_kernel_t k_l2clip_kv_append_fp8_m;
    gfx_kernel_t k_block_fp8_qkvg_4desc_4row_m;
    gfx_kernel_t k_nvfp4_gate_up_swiglu_f16_m;
    /* v1.2 P2 M=32..128 Streaming Linear Prefill Grouped-MoE */
    gfx_kernel_t k_moe_group_route_128_m;
    gfx_kernel_t k_exl3_trellis_gemm_grouped16_m;
    /* v1.2a Stage 1: Fused Atomic BF16+Top8 Router (-48 PM4 barriers/tok) */
    gfx_kernel_t k_moe_router_fused_bf16_top8;
    /* v1.2b Stage 2: D2 2.5-bpw Draft LM Head */
    gfx_kernel_t k_fp8_to_d2_requant;
    gfx_kernel_t k_d2_gemm_m;
    /* v1.2b Stage 2: GPU Logits Top-K Stats & Vectorized Sconv4 Bulk Copy */
    gfx_kernel_t k_logits_topk_stats_m;
    gfx_kernel_t k_sconv4_bulk_copy_vec4;
    gfx_kernel_t k_dflash2_bidir_attn_gqa4_f16;
    /* Wave-5 / 5.5 Shifter-780M Learnings: Register-cached AttnRes v2, Fused sconv4+FP8 KV (dyn+static), GPU Conf Gate */
    gfx_kernel_t k_attn_res_mix_regcache_m;
    gfx_kernel_t k_sconv4_dynamic_kv_fp8_append_m;
    gfx_kernel_t k_sconv4_static_kv_fp8_append_m;
    gfx_kernel_t k_sconv4_kv_dual_fp8_append_m;
    gfx_kernel_t k_spec_conf_gate_cond;
    /* Opt-in --fast-moe-lut: In-place 3.0-bpw LUT3 & 2.0-bpw LUT2 MoE kernels (+0 B RAM) */
    gfx_kernel_t k_exl3_k3_repack_lut3_inplace;
    gfx_kernel_t k_exl3_lut3_gemv_top8;
    gfx_kernel_t k_exl3_lut3_gemm_grouped16_m;
    gfx_kernel_t k_exl3_lut3_gemm_pk16;
    gfx_kernel_t k_exl3_k2_repack_lut2_inplace;
    gfx_kernel_t k_exl3_lut2_gemv_top8;
    gfx_kernel_t k_exl3_lut2_gemm_grouped16_m;
    gfx_kernel_t k_exl3_lut2_gemm_pk16;
    gfx_kernel_t k_flash_attn_swa_gqa_rel_3q_tree64;
    /* Opt-in --fast-dense-nvfp4: In-place FP8->NVFP4 dense attention kernels (+0 B RAM) */
    gfx_kernel_t k_nvfp4_qkvg_4desc_4row_m;
    gfx_kernel_t k_fp8_to_nvfp4_repack;
    /* P1 Step 2: GPU Sparse CSR Penalty Kernel (<5 us before logits_topk_stats_m) */
    gfx_kernel_t k_apply_sparse_penalties_m;
    /* P2 Step 2: Dual-rate INT8 dp4a 64x128 prefill GEMM (+S2 H128*svh), tiled NVFP4 prefill, S1 Dual-Plane INT8 */
    gfx_kernel_t k_exl3_trellis_gemm_dp4a_64x128;
    gfx_kernel_t k_exl3_trellis_gemm_dp4a_h128_64x128;
    gfx_kernel_t k_exl3_trellis_gate_up_dp4a_top8;
    gfx_kernel_t k_exl3_trellis_down_dp4a_top8;
    gfx_kernel_t k_block_fp8_gemm_dp4a_64x128;
    gfx_kernel_t k_nvfp4_gemm_tiled_m;
    gfx_kernel_t k_rmsnorm_bf16w_dual_i8_m;
    /* P2 Step 4 (L7) + Stage 5 (U22/U24): Live 3.125-bpe aged KV, partial accum, & RoPE slab shift */
    gfx_kernel_t k_kv_compress_aged_3bpe;
    gfx_kernel_t k_kv_dequant_aged_3bpe;
    gfx_kernel_t k_kv_dequant_aged_3bpe_fp8;
    gfx_kernel_t k_flash_attn_partial_accum;
    gfx_kernel_t k_rope_shift_fp8_slab;
    /* P3: Calibrated NVFP4 repack, Zero-LUT mul1 EXL3, QSA Sparse Attn, & On-Demand ViT */
    gfx_kernel_t k_fp8_to_nvfp4_repack_calib;
    gfx_kernel_t k_exl3_mul1_gemv_k;
    gfx_kernel_t k_exl3_mul1_gemm_m;
    gfx_kernel_t k_qsa_sparse_flash_attn_f16;
    gfx_kernel_t k_vit_layernorm_bf16_f16;
    gfx_kernel_t k_vit_bias_layerscale_add;
    gfx_kernel_t k_vit_bias_gelu_f16;
    gfx_kernel_t k_vit_mhsa_f16;
} ik2_kernels_t;

#define IK2_SPARSE_PEN_MAX_ROWS    64u
#define IK2_SPARSE_PEN_MAX_ENTRIES 256u
#define IK2_DYN_SL_MAX_TOKENS      4096u

typedef struct {
    uint32_t col;
    float    add_pen;
} ik2_sparse_pen_entry_t; /* 8 bytes */

typedef struct {
    uint32_t flags;       /* bit0=active, bit1=apply_rep, bit2=per_row_mode */
    uint32_t shared_cnt;  /* entry count for shared mode (0..256) */
    float    rep_p;       /* repetition penalty (> 0.0f) */
    float    inv_rep_p;   /* (float)(1.0 / (double)rep_p) */
    uint32_t pad[4];      /* pad header to 32 bytes */
    uint32_t row_cnt[IK2_SPARSE_PEN_MAX_ROWS];
    ik2_sparse_pen_entry_t entries[IK2_SPARSE_PEN_MAX_ROWS][IK2_SPARSE_PEN_MAX_ENTRIES];
} ik2_sparse_pen_buf_t;

typedef struct {
    uint32_t argmax_id;
    float    max_val;
    float    p1;
    float    sum_exp;
    uint32_t topk_ids[16];
    float    topk_probs[16];
} ik2_logits_stats_t; /* 144 bytes per row */

typedef struct {
    uint64_t dst_va;
    uint64_t src_va;
    uint32_t num_vec4;
    uint32_t pad[3];
} ik2_sconv_copy_desc_t; /* 32 bytes per descriptor */

typedef struct {
    ik2_layer_weights_t phys_layers[IK2_NUM_PHYS_LAYERS];
    ik2_virt_state_t    virt_state[IK2_NUM_VIRT_LAYERS];

    /* Embedding & final unembed weights */
    uint64_t            embed_trellis_va; /* I16[12564, 144, 64] */
    uint64_t            embed_suh_va;     /* F16[201024] */
    uint64_t            embed_svh_va;     /* F16[2304] */
    uint64_t            embed_norm_va;    /* BF16[2304] (optional) */
    uint64_t            final_norm_va;    /* BF16[2304] model.llm.norm.weight */
    uint64_t            lm_head_fp8_va;   /* F8_E4M3[201024, 2304] */
    uint64_t            lm_head_scale_va; /* F32[1571, 18] */
    uint64_t            lm_head_nv_scale_va; /* Optional in-place Block-16 NVFP4 scales */
    uint32_t            lm_head_nvfp4_gs_bits; /* P3 IK2LH01 calibrated LM head global_scale (0 => 1/256) */
    bool                lm_head_nvfp4;    /* true when lm_head repacked in-place FP8->NVFP4 */
    uint64_t            shortlist_ids_va; /* Optional uint32[32768] df2-vocab-32k.u32 */
    uint32_t            shortlist_size;   /* 32768 when shortlist enabled, else 0 */
    uint64_t            d2_lm_codes_va;   /* Optional D2 2-bit codes uint8[d2_lm_n, 2304/4] */
    uint64_t            d2_lm_scales_va;  /* Optional D2 FP16 scales uint16[d2_lm_n, 2304/32] */
    uint32_t            d2_lm_n;          /* Number of rows in D2 draft LM head */
    bool                use_d2_draft;     /* true when --d2-draft 1 is active */

    /* Global Block Attention Residuals (F32 queries) */
    uint64_t            attn_res_attn_q_va[23]; /* [2304] or [3, 2304] for 4,10,16,22 */
    uint64_t            attn_res_mlp_q_va[24];  /* [2304] */
    uint64_t            attn_res_output_q_va;   /* [2304] */
    uint64_t            cross_pass_q_va;        /* F32[24, 2304] */
    uint64_t            cross_pass_kv_q_va;     /* F32[24, 2304] */

    /* Auxiliary scratch & state buffers (Stage 1 coherent output + DFlash2 taps) */
    uint64_t            rel_q_buf_va;           /* FP32[M, 384] wr_du output */
    uint64_t            rel_bias_buf_va;        /* FP32[M, 24, 1024] rel_q @ rel_logits_proj */
    uint64_t            sink_logits_va;         /* FP32[M, 24] dynamic per-head sink logits */
    uint64_t            attn_res_blocks_va;     /* FP32[16, M, 2304] completed block residuals */
    uint64_t            attn_res_mix_out_va;    /* FP32[3, M, 2304] attn_res_mix output (q/k/v) */
    uint64_t            pre_loop_blocks_va;     /* FP32[4, M, 2304] saved pre-loop block_states + partial */
    uint64_t            prev_pass_blocks_va;    /* FP32[4, M, 2304] saved prev-pass block_states + partial */
    uint64_t            dyn_sconv_w_va;         /* FP32[M, 32] global dynamic k/v_sconv weights */
    uint64_t            attn_rel_extra_va;      /* 48 * 64 B extra_ptr structs for flash_attn_swa_gqa_rel */
    void               *attn_rel_extra_cpu;     /* CPU pointer to attn_rel_extra_va */
    uint64_t            qkvg_desc_va;           /* 48 * 128 B 4-entry descriptors for block_fp8_qkvg_fused_m */
    void               *qkvg_desc_cpu;          /* CPU pointer to qkvg_desc_va */
    uint64_t            sconv_dual_desc_va;     /* 9 * 48 * 128 B dual K+V descriptors for sconv4_kv_dual_fp8_append_m */
    void               *sconv_dual_desc_cpu;    /* CPU pointer to sconv_dual_desc_va */
    uint64_t            dflash_taps_va;         /* FP32[4, M, 2304] tapped hidden states [5,23,41,48] */
    uint64_t            dflash_kv_va;           /* FP16/FP32[5, 2, cap+8, 1024] DFlash2 context+block KV cache */
    uint32_t            dflash_kv_cap;          /* 1024 FP16 (or 256 FP32) context slots (+ 8 block slots) */
    bool                dflash_kv_is_f16;       /* true when using compact FP16 context KV */
    bool                dflash_mask_cached;     /* true when MASK_TOK embedding is precomputed in df_scratch */
    bool                greedy_argmax_only;     /* true at T==0: skip logit_softcap + Pass 2 stats */
    uint64_t            ctrl_tmp_va;            /* FP32[M, 4608] controller scratch */
    uint64_t            aux_scratch_va;         /* FP32[M, 256] parallel message_gate z[M,64] / attn_res scores[M,16,8] */
    uint64_t            moe_group_meta_va;      /* M*8*64 B grouped-MoE route metadata (+256B cond tail) */
    bool                moe_cond_exec;          /* Wave-3: GL2_WB-coherent PKT3_COND_EXEC Grouped-MoE skip */
    bool                attn_res_regcache;      /* Wave-5.5: single-pass 576-thread register-cached AttnRes v2 (B <= 8) */
    bool                fused_sconv_kv;         /* Wave-5.5: fused sconv4 (dyn+static) + K-clip/V-RMSNorm + FP8 KV append */
    uint32_t            layers_per_submit;      /* Wave-5.5: async prefill sub-IB pacing (0 = single-IB) */
    uint64_t            router_counter_va;      /* U32[1] zero-init atomic counter for moe_router_fused_bf16_top8 */

    /* Activation & scratch GPU VAs */
    uint64_t            gauss_lut_va;     /* FP32[256] Gaussian codebook LUT */
    uint64_t            x_act_va;         /* Current hidden state FP32[2304] */
    uint64_t            x_norm_f16_va;    /* RMSNorm output FP16[2304] */
    uint64_t            x_norm_f32_va;    /* RMSNorm output FP32[2304] */
    uint64_t            x_rot_va;         /* WHT128 rotated input FP32[8, 2304] (gate) */
    uint64_t            x_rot_up_va;      /* WHT128 rotated input FP32[8, 2304] (up) */
    uint64_t            exp_out8_va;      /* Batched Top-8 down_proj outputs FP32[8, 2304] */
    uint64_t            qkv_buf_va;       /* Legacy QKV scratch */
    uint64_t            q_buf_va;         /* FP32[3072] Q projection */
    uint64_t            k_buf_va;         /* FP32[1024] K projection */
    uint64_t            v_buf_va;         /* FP32[1024] V projection */
    uint64_t            attn_out_va;      /* FP32[3072] Flash-Attn output */
    uint64_t            attn_out_f16_va;  /* FP16[3072] cast for wo_ud */
    uint64_t            attn_gate_va;     /* FP32[3072] attention output gate */
    uint64_t            attn_partial_out_va; /* FP32[24, 4, 128] split-K partial outputs */
    uint64_t            attn_partial_ml_va;  /* FP32[24, 4, 2] split-K partial (m, l) */
    uint64_t            proj_tmp_va;      /* FP32[2304] attention/expert output tmp */
    uint64_t            moe_acc_va;       /* FP32[2304] weighted top-8 MoE accumulator */
    uint64_t            router_logits_va; /* FP32[128] */
    uint64_t            router_idx_va;    /* uint32[8] */
    uint64_t            router_w_va;      /* FP32[8] */
    uint64_t            ffn_gate_va;      /* FP32[1152] expert gate_proj out */
    uint64_t            ffn_up_va;        /* FP32[1152] expert up_proj out */
    uint64_t            ffn_inter_va;     /* FP16[1152] legacy SwiGLU out */
    uint64_t            ffn_inter_f32_va; /* FP32[1152] softcap SwiGLU out */
    uint64_t            loop_resid_va[2]; /* Cross-pass residual blocks */
    uint64_t            gate_tmp_va;      /* Rank-64 gate pre-activation [2304] */
    uint64_t            logits_out_va;    /* Final output logits FP32[vocab_size] */
    uint64_t            logits_stats_va;  /* Optional ik2_logits_stats_t[M_logits] (144 B/row) */
    uint64_t            sparse_pen_va;    /* Optional ik2_sparse_pen_buf_t* in scratch_bo */
    bool                sparse_pen_active;/* true when apply_sparse_penalties_m runs before logits_topk_stats_m */
    uint64_t            dyn_shortlist_ids_va; /* Optional per-step grammar-legal uint32_t[] */
    uint32_t            dyn_shortlist_size;   /* Exact valid column count (V for softcap/pen/stats) */
    uint32_t            dyn_shortlist_pad;    /* Multiple-of-4 row count for FP8 shortlist GEMV/GEMM */

    uint32_t            max_seq;
    uint32_t            vocab_size;
    uint32_t            mcg_mult;         /* 0xCBAC1FED */
    uint32_t            turbo_topk;       /* 8 = bit-exact default; 4..7 = optional turbo pruning */
    uint32_t            expert_top_p_u8;  /* 0 = bit-exact OFF; 1..255 = dynamic top-p expert pruning (p = u8/256) */
    uint32_t            loop_passes;      /* 0 or 3 = bit-exact 3 passes (48L); 1 or 2 = opt-in fast loop passes */
    bool                has_real_weights; /* true when real Inkling-2-Mini weights bound */
    uint32_t            tree_extra_bank_off; /* byte offset in attn_rel_extra for M>=2 tree/linear verify (0 = shared) */
    uint32_t            tree_qkvg_bank_off;  /* byte offset in qkvg_desc for M>=2 tree/linear verify (0 = shared) */
    uint32_t            tree_qkvg_bank_cap;  /* # of 48*128 B QKVG banks available for chunked M=9..32 (0 = M<=8) */
    uint32_t            tree_splitk_max_m;   /* max M supported by attn_partial_out/ml for tree_splitk (0 -> 16) */
    bool                prefill_dp4a;        /* P2: use 64x128x64 v_dot4_i32_i8 dp4a prefill GEMM for big MoE groups */
    bool                decode_dp4a;         /* U09: opt-in M=1..8 dp4a EXL3 MoE decode/verify */
    bool                exact_lm_head;       /* U16: certified 2-stage 201K exact FP8 LM head */
    bool                kv_aged_3bit;        /* Stage 5 (U22): live 3.125-bpe WHT128 Lloyd-Max aged KV */
    uint32_t            aged_prefix_slabs;   /* Number of leading Full-Attn slabs [0..aged_prefix_slabs) in 3.125-bpe */
    uint64_t            aged_slab_va[GFX_SPARSE_KV_MAX_SLABS]; /* GPU VA of 6.25 MiB aged_slabs[s] BOs */
    uint64_t            aged_stage_k_va;     /* 1.00 MiB FP8 K staging slab inside scratch_bo (+0 B BOs) */
    uint64_t            aged_stage_v_va;     /* 1.00 MiB FP8 V staging slab inside scratch_bo */
    uint64_t            aged_stage_s_va;     /* 64 KiB FP32 scale staging slab inside scratch_bo */
    uint64_t            aged_stage_pout_va;  /* Single-split partial_out staging inside scratch_bo */
    uint64_t            aged_stage_pml_va;   /* Single-split partial_ml staging inside scratch_bo */
    uint64_t            aged_stage_extra_va; /* 64 B extra descriptor for aged slab dispatch */
    void               *aged_stage_extra_cpu;/* CPU pointer to aged_stage_extra_va */
    uint64_t            aged_zero_mask_va;   /* 512 B all-zero tree_mask for M>1 aged slab attention */
    uint32_t            swa_valid_start_pos; /* Stage 5 (U24): IK2MOD01 valid SWA start pos (0 = all valid) */
    uint64_t            embed_tok_ids_va;    /* P2: U32[512] token IDs buffer for batched exl3_k4_embed_lookup_m */
    uint32_t           *embed_tok_ids_cpu;   /* CPU pointer to embed_tok_ids_va */
} ik2_runtime_t;

/* P2 L11: Shared adaptive tree_splitk tier selection (threshold lowered 64 -> 16, S_splits = 1/4/8/16) */
static inline uint8_t ik2_tree_splitk_mode(uint32_t seq_pos, uint32_t M) {
    if (seq_pos < 16u) return 0u;
    if (seq_pos < 32u) return 1u;
    if (seq_pos < 128u) return 2u;
    return ((seq_pos + M) >= 4096u) ? 4u : 3u;
}

static inline uint32_t ik2_tree_splitk_splits(uint8_t mode, bool is_full) {
    switch (mode) {
        case 1u: return 1u;
        case 2u: return 4u;
        case 3u: return 8u;
        case 4u: return is_full ? 16u : 8u;
        default: return 0u;
    }
}

void ik2_virt_to_phys(uint32_t vlayer, uint32_t *phys_layer_out, uint32_t *pass_out);

/* Legacy single-IB 48-visit builder (used by test_e2e_runtime & synthetic fallback) */
int  ik2_build_decode_ib(pm4_ib_t *ib, const ik2_kernels_t *k,
                         const ik2_runtime_t *rt, uint32_t seq_pos);

/* Real autoregressive decode staged IB builders (fused for minimal GPU submits) */
int  ik2_emit_embed(pm4_ib_t *ib, const ik2_kernels_t *k,
                    const ik2_runtime_t *rt, uint32_t token_id);
int  ik2_emit_layer_pre_moe(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, uint32_t vlayer, uint32_t seq_pos);
int  ik2_emit_pre_moe_subbench(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint32_t max_vlayers,
                               uint32_t seq_pos, uint32_t sub_id);
int  ik2_emit_layer_moe(pm4_ib_t *ib, const ik2_kernels_t *k,
                        const ik2_runtime_t *rt, uint32_t vlayer,
                        const uint32_t top8_ids[IK2_TOP_K]);
int  ik2_emit_layer_moe_indirect(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, uint32_t vlayer);
int  ik2_emit_unembed(pm4_ib_t *ib, const ik2_kernels_t *k,
                      const ik2_runtime_t *rt, bool use_shortlist);
int  ik2_emit_full_token_indirect(pm4_ib_t *ib, const ik2_kernels_t *k,
                                  const ik2_runtime_t *rt, uint32_t token_id,
                                  uint32_t seq_pos, uint32_t max_vlayers,
                                  bool compute_logits, bool use_shortlist);
int  ik2_emit_dflash2_draft(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                            uint64_t df_scratch_va, bool use_shortlist);
int  ik2_emit_dflash2_ctx_append(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                 uint64_t df_scratch_va, uint32_t ctx_pos);
int  ik2_emit_dflash2_block(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                            uint64_t df_scratch_va, uint32_t last_token_id,
                            uint32_t seq_pos, uint32_t ctx_len, uint32_t block_size,
                            bool use_shortlist);
/* Staged DFlash2 block emitters for exact GroupedDynamicCausalConv (attention_conv / mlp_conv) */
#define IK2_DF2_OFF_X_BLK    0x00000ull
#define IK2_DF2_OFF_X_NORM32 0x12000ull
#define IK2_DF2_OFF_X_NORM16 0x24000ull
#define IK2_DF2_OFF_CONV_D   0x2D000ull
#define IK2_DF2_OFF_Q_F32    0x32000ull
#define IK2_DF2_OFF_ATTN_O   0x52000ull
#define IK2_DF2_OFF_ATTN_O16 0x72000ull
#define IK2_DF2_OFF_TMP_F32  0x82000ull
#define IK2_DF2_OFF_GATE_F32 0x94000ull
#define IK2_DF2_OFF_UP_F32   0xCA000ull
#define IK2_DF2_OFF_INTER16  0x100000ull
#define IK2_DF2_OFF_SEL_H    0x120000ull /* FP32[8, 256] = 8 KiB candidate_selector hidden_proj */
#define IK2_DF2_OFF_MASK_EMB  0x124000ull /* FP32[2304] = 9 KiB precomputed MASK_TOK embedding */
#define IK2_DF2_OFF_MASK_DSC  0x127000ull /* ik2_sconv_copy_desc_t[8] = 256 B mask broadcast descs */
#define IK2_DF2_OFF_SEL_OUT   0x128000ull /* S1 U02: 8 x (uint32[16] + float[16]) = 1024 B */
#define IK2_DF2_OFF_SEL_PEAKS 0x128400ull /* S1 U02/U03: float[8] top-1 confidence vector (+1024 from SEL_OUT) */
#define IK2_DF2_OFF_COND_DW   0x128440ull /* S1 U03: 64B-aligned PKT3_COND_EXEC condition dword */
#define IK2_DF2_OFF_CHAIN_TOK 0x128480ull /* S1 U02/U03: uint32[8] GPU chained top-1 tokens (+1152 from SEL_OUT) */
#define IK2_DF2_OFF_SEL_DESC  0x128500ull /* S1 U02: 64B ik2_df2_sel_desc_t */

typedef struct {
    uint64_t pred_cb_q_va;
    uint64_t pred_cb_sc_va;
    uint64_t succ_cb_q_va;
    uint64_t succ_cb_sc_va;
    uint64_t sel_h_va;
    uint64_t stats_va;
    uint64_t logits_va;
    uint64_t shortlist_ids_va;
} ik2_df2_sel_desc_t;

void ik2_emit_df2_selector_top16_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t desc_va, uint64_t out_va, uint32_t init_prev_tok,
    uint32_t m_cnt, uint32_t scan_vocab, uint32_t selector_vocab,
    uint32_t sc2_comb_bits, uint32_t flags, bool barrier);

int  ik2_emit_dflash2_cache_mask_emb(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     const ik2_runtime_t *rt, uint64_t df_scratch_va);
int  ik2_emit_dflash2_embed_blk(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, uint64_t df_scratch_va,
                                uint32_t last_token_id, uint32_t block_size);
int  ik2_emit_dflash2_norm_convproj(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    uint64_t df_scratch_va, uint64_t norm_w_va,
                                    uint64_t conv_proj_va, uint32_t block_size);
int  ik2_emit_dflash2_layer_attn(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                 uint64_t df_scratch_va, uint32_t layer_idx,
                                 uint32_t seq_pos, uint32_t ctx_len, uint32_t block_size);
int  ik2_emit_dflash2_layer_mlp(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_dflash2_weights_t *df, uint64_t df_scratch_va,
                                uint32_t layer_idx, uint32_t block_size);
int  ik2_emit_dflash2_unembed_blk(pm4_ib_t *ib, const ik2_kernels_t *k,
                                  const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                  uint64_t df_scratch_va, uint32_t block_size,
                                  bool use_shortlist);
int  ik2_emit_dflash2_block_conv1ib(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                    uint64_t df_scratch_va, uint32_t cur_tok,
                                    uint32_t seq_pos, uint32_t ctx_len,
                                    uint32_t block_size, bool use_shortlist);
int  ik2_emit_dflash2_block_conv1ib_prefix(pm4_ib_t *ib, const ik2_kernels_t *k,
                                           const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                           uint64_t df_scratch_va, const uint32_t *prefix_toks,
                                           uint32_t n_prefix, uint32_t seq_pos, uint32_t ctx_len,
                                           uint32_t block_size, bool use_shortlist);
int  ik2_emit_spec_verify_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, const uint32_t *token_ids,
                            uint32_t M, uint32_t seq_pos, uint32_t max_vlayers,
                            bool use_shortlist);

/* Stage 2 Dynamic Tree-Verification (M <= 16) with 100% Bit-Exact Inkling-2-Mini Aux Ops */
#define IK2_SCONV_SAVE_ELEMS_PER_TOK (1024u + 1024u + 2304u + 2304u)

int  ik2_emit_tree_embed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_runtime_t *rt, const uint32_t *token_ids, uint32_t M);
int  ik2_emit_tree_pre_moe_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                             const ik2_runtime_t *rt, uint32_t vlayer,
                             uint32_t seq_pos, uint32_t M,
                             uint64_t tree_mask_va, uint64_t tree_depth_va,
                             uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                             uint64_t sconv_save_vl_va);
int  ik2_emit_tree_moe_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                         const ik2_runtime_t *rt, uint32_t vlayer,
                         uint32_t M, uint64_t tree_parent_va,
                         uint64_t sconv_save_vl_va);
int  ik2_emit_tree_unembed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                             const ik2_runtime_t *rt, uint32_t M, bool use_shortlist);
int  ik2_emit_tree_unembed_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, uint32_t M, bool use_shortlist,
                                int32_t single_row);
int  ik2_emit_kv_compact_branch(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, uint64_t branch_slots_va,
                                uint32_t base_seq, uint32_t n_acc, uint32_t max_vlayers);
int  ik2_emit_dflash2_ctx_append_slot(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                      uint64_t df_scratch_va, uint32_t ctx_pos,
                                      uint32_t tap_slot, uint32_t tap_M);
int  ik2_emit_dflash2_ctx_append_batch(pm4_ib_t *ib, const ik2_kernels_t *k,
                                       const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                       uint64_t df_scratch_va, uint32_t base_ctx_pos,
                                       const uint32_t *tap_slots, uint32_t n_slots,
                                       uint32_t tap_M);

/* v1.2a Task 5B: Retained-IB Replay with Slot Patching for steady-state M=1 48-vlayer decode */
typedef struct {
    bool     valid;
    uint32_t max_vlayers;
    bool     compute_logits;
    bool     use_shortlist;
    bool     use_splitk_hi;
    uint32_t turbo_topk;
    uint32_t expert_top_p_u8;
    uint32_t loop_passes;
    pm4_ib_t ib;
    uint32_t off_embed_tok;
    uint32_t off_q_l2_pos[IK2_NUM_VIRT_LAYERS];
    uint32_t off_rel_pos[IK2_NUM_VIRT_LAYERS];
    uint32_t off_rel_gy[IK2_NUM_VIRT_LAYERS];
    uint32_t off_kv_pos[IK2_NUM_VIRT_LAYERS];
    uint32_t off_kv_pos_v[IK2_NUM_VIRT_LAYERS];
    uint8_t  fused_sconv_kv_vl[IK2_NUM_VIRT_LAYERS];
    uint8_t  has_rel[IK2_NUM_VIRT_LAYERS];
    uint8_t  is_full[IK2_NUM_VIRT_LAYERS];
    uint32_t kv_cap[IK2_NUM_VIRT_LAYERS];
    bool     used_fused_rel;
    bool     used_fused_kv;
    bool     greedy_argmax_only;
    bool     sparse_pen_active;
} ik2_retained_m1_ib_t;

int  ik2_build_retained_m1_ib(ik2_retained_m1_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                              const ik2_kernels_t *k, const ik2_runtime_t *rt,
                              uint32_t token_id, uint32_t seq_pos, uint32_t max_vlayers,
                              bool compute_logits, bool use_shortlist);
void ik2_patch_retained_m1_ib(ik2_retained_m1_ib_t *ret, const ik2_runtime_t *rt,
                              uint32_t token_id, uint32_t seq_pos);

/* Retained-IB Replay with Slot Patching for M-batched Linear/Tree Verify (M <= 16) */
typedef struct {
    bool     valid;
    uint32_t M;
    uint32_t max_vlayers;
    bool     use_shortlist;
    bool     is_tree;
    uint8_t  tree_splitk_mode; /* 0=off (<16), 1=S1 (16..31), 2=S4 (32..127), 3=S8 (128..4095-M), 4=S8 SWA/S16 Full (>=4096-M) */
    bool     greedy_argmax_only;
    bool     sparse_pen_active;
    int32_t  unembed_row;
    uint32_t turbo_topk;
    uint32_t expert_top_p_u8;
    uint32_t loop_passes;
    uint64_t tree_mask_va;
    uint64_t tree_depth_va;
    uint64_t tree_parent_va;
    uint64_t sconv_save_base_va;
    size_t   sconv_save_vl_bytes;
    pm4_ib_t ib;
    uint32_t off_embed_tok[64];
    uint32_t off_q_l2_pos[IK2_NUM_VIRT_LAYERS][64];
    uint8_t  q_l2_per_node[IK2_NUM_VIRT_LAYERS];
    uint32_t off_rel_pos[IK2_NUM_VIRT_LAYERS][64];
    uint8_t  rel_per_node[IK2_NUM_VIRT_LAYERS];
    uint32_t off_rel_gy[IK2_NUM_VIRT_LAYERS];
    uint32_t off_kv_pos[IK2_NUM_VIRT_LAYERS];
    uint32_t off_kv_pos_v[IK2_NUM_VIRT_LAYERS];
    uint8_t  fused_sconv_kv_vl[IK2_NUM_VIRT_LAYERS];
    uint8_t  has_rel[IK2_NUM_VIRT_LAYERS];
    uint8_t  is_full[IK2_NUM_VIRT_LAYERS];
    uint8_t  used_qkvg[IK2_NUM_VIRT_LAYERS];
    uint8_t  used_sconv_dual[IK2_NUM_VIRT_LAYERS]; /* 0=none, 1=static, 2=dynamic */
    uint32_t kv_cap[IK2_NUM_VIRT_LAYERS];
    uint64_t qkvg_k_dst[IK2_NUM_VIRT_LAYERS];
    uint64_t qkvg_v_dst[IK2_NUM_VIRT_LAYERS];
    bool     used_fused_kv;
    bool     used_fused_rel;
    bool     has_nv4_qkvg;
    bool     used_batched_embed;
} ik2_retained_tree_ib_t;

int  ik2_build_retained_tree_ib(ik2_retained_tree_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                                const ik2_kernels_t *k, const ik2_runtime_t *rt,
                                const uint32_t *token_ids, uint32_t M, uint32_t seq_pos,
                                uint32_t max_vlayers, bool use_shortlist, int32_t unembed_row,
                                uint64_t tree_mask_va, uint64_t tree_depth_va,
                                uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                                uint64_t sconv_save_base_va, size_t sconv_save_vl_bytes);
void ik2_patch_retained_tree_ib(ik2_retained_tree_ib_t *ret, const ik2_runtime_t *rt,
                                const uint32_t *token_ids, uint32_t seq_pos,
                                const uint16_t *tree_depth_cpu);

/* P4 S9: Retained-DFlash2-IB Replay with Slot Patching (5-layer NVFP4 drafter, zero IB rebuild!) */
typedef struct {
    bool     valid;
    uint32_t block_size;
    uint32_t n_prefix;          /* 1 = root+masks, 2 = 2-step chain prefix+masks */
    bool     use_shortlist;
    bool     kv_f16;
    bool     dflash_mask_cached;
    bool     d2_active;
    bool     lm_head_nvfp4;
    uint64_t df_scratch_va;
    pm4_ib_t ib;
    uint32_t off_embed_tok[8];
    uint32_t off_v_dst[IK2_DFLASH2_LAYERS];
    uint32_t off_k_dst[IK2_DFLASH2_LAYERS];
    uint32_t off_k_dst2[IK2_DFLASH2_LAYERS];
    uint32_t off_q_pos[IK2_DFLASH2_LAYERS];
    uint32_t off_k_pos[IK2_DFLASH2_LAYERS];
    uint32_t off_kv_len[IK2_DFLASH2_LAYERS];
} ik2_retained_df2_ib_t;

int  ik2_build_retained_df2_ib(ik2_retained_df2_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                               const ik2_kernels_t *k, const ik2_runtime_t *rt,
                               const ik2_dflash2_weights_t *df, uint64_t df_scratch_va,
                               const uint32_t *prefix_toks, uint32_t n_prefix,
                               uint32_t seq_pos, uint32_t ctx_len,
                               uint32_t block_size, bool use_shortlist);
void ik2_patch_retained_df2_ib(ik2_retained_df2_ib_t *ret, const ik2_runtime_t *rt,
                               const uint32_t *prefix_toks, uint32_t seq_pos, uint32_t ctx_len);

/* Wave-5 / 5.5 Shifter-780M Learning helpers (exported for forward pass + E2E verification) */
/* 64-byte per-side (K or V) descriptor for sconv4_kv_dual_fp8_append_m (128 B total per layer) */
typedef struct {
    uint64_t x_ptr;
    uint64_t static_w_ptr;
    uint64_t dyn_w_ptr;
    uint64_t state_ptr;
    uint64_t kv_cache_ptr;
    uint64_t kv_scale_ptr;
    uint32_t side_flags; /* bit0=is_full, bit1=is_v, bit4=is_dynamic */
    uint32_t clip_bits;  /* K: FP32 clip bits (0=off), V: non-zero=RMSNorm */
    uint64_t tree_parent_ptr; /* S1 U04: int32_t[M] parent indices (0 = linear FIR) */
} ik2_sconv_dual_side_t;

void ik2_emit_sconv4_kv_dual_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t desc_va, uint32_t seq_pos, uint32_t max_seq,
    uint32_t M, uint32_t num_kv_heads, uint32_t rt_flags, bool barrier);

void ik2_emit_sconv4_dynamic_kv_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va, uint64_t state_va,
    uint64_t kv_cache_va, uint64_t kv_scale_va,
    uint32_t seq_pos, uint32_t max_seq, uint32_t M, uint32_t num_kv_heads,
    uint32_t flags, uint32_t clip_bits, bool barrier);

void ik2_emit_sconv4_static_kv_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
    uint64_t kv_cache_va, uint64_t kv_scale_va,
    uint32_t seq_pos, uint32_t max_seq, uint32_t M, uint32_t num_kv_heads,
    uint32_t flags, uint32_t clip_bits, bool barrier);

void ik2_emit_spec_conf_gate_cond(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t peaks_va, uint64_t cond_out_va,
    uint32_t step, float threshold, bool adaptive_enable);

/* Stage 3 (U17): 3-Pass Causal Staggered Loop Pipeline (phys_layers[6..17] 3x weight reuse)
 * and Multi-Branch Swarm Decode (B=2..3) emitters (zero extra GPU BOs in prefill). */
#define IK2_STAGGER_MAX_SLOTS 3u
#define IK2_STAGGER_CHUNK_M   128u

typedef struct {
    uint32_t state_slot;                 /* 0..2: persistent bank in attn_res/pre_loop/prev_pass/dflash_taps */
    uint32_t vlayer;                     /* virtual layer 0..47 (e.g. pl+24, pl+12, pl) */
    uint32_t seq_pos;                    /* starting sequence position for this slot */
    uint32_t M;                          /* tokens in this slot (1..slot_cap) */
    const ik2_virt_state_t *vs_override; /* NULL = &rt->virt_state[vlayer]; non-NULL = isolated branch virt_state */
} ik2_stagger_slot_t;

/* Build a shallow runtime view pointing attn_res/pre_loop/prev_pass/dflash_taps at state_slot (0..2). */
ik2_runtime_t ik2_stagger_slot_rt(const ik2_runtime_t *rt, uint32_t state_slot, uint32_t slot_cap);

/* Emit one physical layer pl (0..23) across n_slots (1..3) sharing phys_layers[pl] weights once:
 * 1x dense QKVG/R/Sink/O + 1x grouped MoE over sum(M_i), with per-slot causal sconv4/KV/FA/AttnRes/MessageGate. */
int ik2_emit_staggered_layer_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint32_t pl,
                               const ik2_stagger_slot_t *slots, uint32_t n_slots,
                               uint32_t slot_cap);

/* Emit per-slot final AttnRes mix followed by 1x batched LM-head unembed across n_slots (B=2..3 swarm). */
int ik2_emit_staggered_unembed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt,
                                 const ik2_stagger_slot_t *slots, uint32_t n_slots,
                                 uint32_t slot_cap, bool use_shortlist);

#ifdef __cplusplus
}
#endif

#endif /* INKLING2_FORWARD_H */
