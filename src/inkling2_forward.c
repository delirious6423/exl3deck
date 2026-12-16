/*
 * inkling2_forward.c — 48-Visit PM4 Forward-Pass Graph Builder
 * Supports both:
 *   1. Real grant-ai/Inkling-2-Mini-EXL3 autoregressive decode (EXL3 K=4 embed,
 *      BF16 RMSNorm, Block-FP8 Q/K/V/gate/O/unembed, FP8 KV append, Flash-Attn,
 *      BF16 router + dynamic Top-8 EXL3 WHT128 experts + softcap SwiGLU/logits).
 *   2. Legacy single-IB synthetic graph (ik2_build_decode_ib) for test_e2e_runtime.
 */

#include "inkling2_forward.h"
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define IK2_RMS_EPS_BITS      0x358637BDu /* 1e-6f */
#define IK2_ONE_F32_BITS      0x3F800000u /* 1.0f */
#define IK2_QK_CLIP_BITS      0x41B504F3u /* 22.627416997969522f */
#define IK2_REL_CLIP_BITS     0x41000000u /* 8.0f */
#define IK2_ROUTE_SCALE_BITS  0x41000000u /* 8.0f */
#define IK2_ROPE_THETA_BITS   0x461C4000u /* 10000.0f */
#define IK2_DFLASH_MASK_TOK   200056u

typedef struct {
    uint64_t sink_ptr;
    uint32_t seq_len;
    uint32_t window;
    uint32_t max_seq;
    uint32_t M;
    uint64_t tree_mask_ptr;
    uint64_t tree_depth_ptr;
} ik2_attn_rel_extra_t;

/* Stage 5 (U22/U24): Effective SWA window clamped to [swa_valid_start_pos .. seq_len) */
static inline uint32_t ik2_eff_swa_window(const ik2_runtime_t *rt, uint32_t seq_len) {
    if (!rt || rt->swa_valid_start_pos == 0u || seq_len <= rt->swa_valid_start_pos) {
        return IK2_SWA_WINDOW;
    }
    uint32_t span = seq_len - rt->swa_valid_start_pos;
    return (span < IK2_SWA_WINDOW) ? span : IK2_SWA_WINDOW;
}

/* Stage 5 (U22): Dequantize leading 3.125-bpe aged Full-Attn slabs [0..aged_prefix_slabs)
 * into scratch_bo FP8 staging and online-softmax-accumulate into attn_partial_{out,ml}_va. */
static void ik2_emit_aged_3bpe_slabs_accum(pm4_ib_t *ib, const ik2_kernels_t *k,
                                           const ik2_runtime_t *rt, uint32_t vlayer,
                                           uint32_t M, uint32_t dst_splits) {
    if (!rt || rt->aged_prefix_slabs == 0u ||
        !k->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle ||
        !k->k_flash_attn_partial_accum.code_bo.bo_handle ||
        rt->aged_stage_k_va == 0ull || rt->aged_stage_pout_va == 0ull ||
        rt->aged_stage_extra_va == 0ull || !rt->aged_stage_extra_cpu) {
        return;
    }
    const uint32_t full_idx = vlayer / 6u;
    const uint64_t layer_off = (uint64_t)full_idx * (uint64_t)GFX_SPARSE_KV_AGED_LAYER_BYTES;
    const uint32_t packed_k = (GFX_SPARSE_KV_SLAB_TOKENS << 16) | (IK2_KV_HEADS << 8) | 0u;
    const uint32_t packed_v = (GFX_SPARSE_KV_SLAB_TOKENS << 16) | (IK2_KV_HEADS << 8) | 1u;

    if (M == 1u) {
        uint32_t *ex_a = (uint32_t *)rt->aged_stage_extra_cpu;
        ex_a[0] = GFX_SPARSE_KV_SLAB_TOKENS;
        ex_a[1] = 0u;
        ex_a[2] = GFX_SPARSE_KV_SLAB_TOKENS;
        ex_a[3] = 1u;
    } else {
        ik2_attn_rel_extra_t *ex_a = (ik2_attn_rel_extra_t *)rt->aged_stage_extra_cpu;
        memset(ex_a, 0, 64u);
        ex_a->sink_ptr       = rt->sink_logits_va;
        ex_a->seq_len        = GFX_SPARSE_KV_SLAB_TOKENS + M;
        ex_a->window         = 0u;
        ex_a->max_seq        = GFX_SPARSE_KV_SLAB_TOKENS;
        ex_a->M              = M | 0x80000000u;
        ex_a->tree_mask_ptr  = rt->aged_zero_mask_va;
        ex_a->tree_depth_ptr = 0ull;
        ((uint32_t *)rt->aged_stage_extra_cpu)[10] = 1u;
    }

    for (uint32_t s = 0u; s < rt->aged_prefix_slabs; ++s) {
        uint64_t slab_va = rt->aged_slab_va[s];
        if (slab_va == 0ull) continue;
        uint64_t kc_va = slab_va + layer_off;
        uint64_t ks_va = kc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;
        uint64_t vc_va = ks_va + GFX_SPARSE_KV_AGED_SCALE_BYTES;
        uint64_t vs_va = vc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;

        uint32_t ud_dk[11] = {
            (uint32_t)(kc_va & 0xFFFFFFFFu),               (uint32_t)(kc_va >> 32),
            (uint32_t)(ks_va & 0xFFFFFFFFu),               (uint32_t)(ks_va >> 32),
            (uint32_t)(rt->aged_stage_k_va & 0xFFFFFFFFu), (uint32_t)(rt->aged_stage_k_va >> 32),
            (uint32_t)(rt->aged_stage_s_va & 0xFFFFFFFFu), (uint32_t)(rt->aged_stage_s_va >> 32),
            0u, GFX_SPARSE_KV_SLAB_TOKENS, packed_k
        };
        uint32_t ud_dv[11] = {
            (uint32_t)(vc_va & 0xFFFFFFFFu),               (uint32_t)(vc_va >> 32),
            (uint32_t)(vs_va & 0xFFFFFFFFu),               (uint32_t)(vs_va >> 32),
            (uint32_t)(rt->aged_stage_v_va & 0xFFFFFFFFu), (uint32_t)(rt->aged_stage_v_va >> 32),
            (uint32_t)(rt->aged_stage_s_va & 0xFFFFFFFFu), (uint32_t)(rt->aged_stage_s_va >> 32),
            0u, GFX_SPARSE_KV_SLAB_TOKENS, packed_v
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_kv_dequant_aged_3bpe_fp8,
                                      IK2_KV_HEADS, GFX_SPARSE_KV_SLAB_TOKENS, 1u, 32u, 1u, 1u, ud_dk, 11);
        pm4_dispatch_kernel_vmem(ib, &k->k_kv_dequant_aged_3bpe_fp8,
                                 IK2_KV_HEADS, GFX_SPARSE_KV_SLAB_TOKENS, 1u, 32u, 1u, 1u, ud_dv, 11);

        uint32_t ud_sk[16] = {
            (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
            (uint32_t)(rt->aged_stage_k_va & 0xFFFFFFFFu),     (uint32_t)(rt->aged_stage_k_va >> 32),
            (uint32_t)(rt->aged_stage_v_va & 0xFFFFFFFFu),     (uint32_t)(rt->aged_stage_v_va >> 32),
            (uint32_t)(rt->aged_stage_s_va & 0xFFFFFFFFu),     (uint32_t)(rt->aged_stage_s_va >> 32),
            0u, 0u,
            (uint32_t)(rt->aged_stage_pout_va & 0xFFFFFFFFu),  (uint32_t)(rt->aged_stage_pout_va >> 32),
            (uint32_t)(rt->aged_stage_pml_va & 0xFFFFFFFFu),   (uint32_t)(rt->aged_stage_pml_va >> 32),
            (uint32_t)(rt->aged_stage_extra_va & 0xFFFFFFFFu), (uint32_t)(rt->aged_stage_extra_va >> 32)
        };
        if (M == 1u) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_splitk,
                                     IK2_KV_HEADS, 1u, 1u, 32u, 1u, 1u, ud_sk, 16);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_tree_splitk,
                                     IK2_KV_HEADS, 1u, (M + 7u) / 8u, 256u, 1u, 1u, ud_sk, 16);
        }

        uint32_t ud_ac[11] = {
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            (uint32_t)(rt->aged_stage_pout_va & 0xFFFFFFFFu),  (uint32_t)(rt->aged_stage_pout_va >> 32),
            (uint32_t)(rt->aged_stage_pml_va & 0xFFFFFFFFu),   (uint32_t)(rt->aged_stage_pml_va >> 32),
            dst_splits, M, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_partial_accum,
                                 IK2_Q_HEADS, M, 1u, 32u, 1u, 1u, ud_ac, 11);
    }
}

static void emit_gpu_copy_f32_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 uint64_t src_va, uint64_t dst_va, uint32_t n, bool barrier) {
    uint32_t ud[8] = {
        (uint32_t)(src_va & 0xFFFFFFFFu), (uint32_t)(src_va >> 32),
        (uint32_t)(src_va & 0xFFFFFFFFu), (uint32_t)(src_va >> 32),
        (uint32_t)(dst_va & 0xFFFFFFFFu), (uint32_t)(dst_va >> 32),
        n, 0u /* scale = 0.0f -> y = src + 0 * src */
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (n + 31u) / 32u, 1, 1, 32, 1, 1, ud, 8);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_residual_add_f32, (n + 31u) / 32u, 1, 1, 32, 1, 1, ud, 8);
}

static void emit_gpu_copy_f32(pm4_ib_t *ib, const ik2_kernels_t *k,
                              uint64_t src_va, uint64_t dst_va, uint32_t n) {
    emit_gpu_copy_f32_ex(ib, k, src_va, dst_va, n, true);
}

typedef struct {
    uint64_t w_va;
    uint64_t scale_va;
    uint64_t y_va;
    uint32_t row_start;
    uint32_t row_count;
} ik2_qkvg_desc_t;

#define IK2_DENSE_NVFP4_GS_BITS 0x3B800000u /* 1.0f / 256.0f */

static void emit_nvfp4_shortlist_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                   uint64_t w_va, uint64_t s_va,
                                   uint64_t x_va, uint64_t y_va, uint64_t ids_va,
                                   uint32_t K, uint32_t N_sl, uint32_t M,
                                   uint32_t scale2_bits, bool barrier) {
    uint32_t gx = (N_sl + 15u) / 16u;
    for (uint32_t m_off = 0u; m_off < M; m_off += 4u) {
        uint32_t mc = (M - m_off > 4u) ? 4u : (M - m_off);
        uint64_t xm = x_va + (uint64_t)m_off * (uint64_t)K * sizeof(uint16_t);
        uint64_t ym = y_va + (uint64_t)m_off * (uint64_t)N_sl * sizeof(float);
        uint32_t ud[14] = {
            (uint32_t)(w_va & 0xFFFFFFFFu),   (uint32_t)(w_va >> 32),
            (uint32_t)(s_va & 0xFFFFFFFFu),   (uint32_t)(s_va >> 32),
            (uint32_t)(xm & 0xFFFFFFFFu),     (uint32_t)(xm >> 32),
            (uint32_t)(ym & 0xFFFFFFFFu),     (uint32_t)(ym >> 32),
            (uint32_t)(ids_va & 0xFFFFFFFFu), (uint32_t)(ids_va >> 32),
            K / 16u, N_sl, scale2_bits, mc
        };
        bool last = barrier && (m_off + mc >= M);
        if (last) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_shortlist_4row_m, gx, 1, 1, 128, 1, 1, ud, 14);
        else      pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_shortlist_4row_m, gx, 1, 1, 128, 1, 1, ud, 14);
    }
}

static void emit_nvfp4_dense_m_gs(pm4_ib_t *ib, const ik2_kernels_t *k,
                                  uint64_t w_fp4_va, uint64_t sc_fp8_va,
                                  uint64_t x_f16_va, uint64_t y_f32_va,
                                  uint32_t K, uint32_t N, uint32_t M,
                                  uint32_t gs_bits, bool barrier) {
    if (M == 0u || K == 0u || N == 0u) return;
    uint32_t gs = gs_bits ? gs_bits : IK2_DENSE_NVFP4_GS_BITS;
    /* P2: Tiled 64x64x32 NVFP4 prefill GEMM for M >= 16 (eliminates 64-chunk M=512 DRAM cliff!) */
    if (M >= 16u && (K % 32u) == 0u && k->k_nvfp4_gemm_tiled_m.code_bo.bo_handle != NULL) {
        uint32_t ud_t[12] = {
            (uint32_t)(w_fp4_va & 0xFFFFFFFFu),  (uint32_t)(w_fp4_va >> 32),
            (uint32_t)(sc_fp8_va & 0xFFFFFFFFu), (uint32_t)(sc_fp8_va >> 32),
            (uint32_t)(x_f16_va & 0xFFFFFFFFu),  (uint32_t)(x_f16_va >> 32),
            (uint32_t)(y_f32_va & 0xFFFFFFFFu),  (uint32_t)(y_f32_va >> 32),
            K / 16u, N, gs, M
        };
        uint32_t gx_t = (N + 63u) / 64u;
        uint32_t gy_t = (M + 63u) / 64u;
        if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_gemm_tiled_m, gx_t, gy_t, 1, 128, 1, 1, ud_t, 12);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_tiled_m, gx_t, gy_t, 1, 128, 1, 1, ud_t, 12);
        return;
    }
    uint32_t gx = (N + 15u) / 16u;
    uint32_t done = 0u;
    while (done < M) {
        uint32_t c = M - done;
        if (c > 8u) c = 8u;
        uint64_t xc = x_f16_va + (uint64_t)done * (uint64_t)K * sizeof(uint16_t);
        uint64_t yc = y_f32_va + (uint64_t)done * (uint64_t)N * sizeof(float);
        uint32_t ud[12] = {
            (uint32_t)(w_fp4_va & 0xFFFFFFFFu),  (uint32_t)(w_fp4_va >> 32),
            (uint32_t)(sc_fp8_va & 0xFFFFFFFFu), (uint32_t)(sc_fp8_va >> 32),
            (uint32_t)(xc & 0xFFFFFFFFu),        (uint32_t)(xc >> 32),
            (uint32_t)(yc & 0xFFFFFFFFu),        (uint32_t)(yc >> 32),
            K / 16u, N, gs, c
        };
        bool last = (done + c == M) && barrier;
        if (last) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        else      pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        done += c;
    }
}

static inline void emit_nvfp4_dense_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                         uint64_t w_fp4_va, uint64_t sc_fp8_va,
                                         uint64_t x_f16_va, uint64_t y_f32_va,
                                         uint32_t K, uint32_t N, uint32_t M, bool barrier) {
    emit_nvfp4_dense_m_gs(ib, k, w_fp4_va, sc_fp8_va, x_f16_va, y_f32_va, K, N, M, 0u, barrier);
}

static void emit_qkvg_fused_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, const ik2_layer_weights_t *lw,
                                 uint32_t vlayer, uint64_t x_f16_va,
                                 uint64_t k_dst_va, uint64_t v_dst_va,
                                 uint32_t M, bool multi_x_slot, bool barrier) {
    ik2_qkvg_desc_t *d = (ik2_qkvg_desc_t *)((uint8_t *)rt->qkvg_desc_cpu + (size_t)vlayer * 128u);
    uint32_t k_rs = multi_x_slot ? (3072u | (1u << 30)) : 3072u;
    uint32_t v_rs = multi_x_slot ? (4096u | (2u << 30)) : 4096u;
    bool use_nv4 = (lw->dense_nvfp4 && M <= 8u && k->k_nvfp4_qkvg_4desc_4row_m.code_bo.bo_handle != NULL);
    d[0].w_va = lw->wq_fp8_va;        d[0].scale_va = use_nv4 ? lw->wq_nv_scale_va        : lw->wq_scale_va;        d[0].y_va = rt->q_buf_va;     d[0].row_start = 0u;    d[0].row_count = 3072u;
    d[1].w_va = lw->wk_fp8_va;        d[1].scale_va = use_nv4 ? lw->wk_nv_scale_va        : lw->wk_scale_va;        d[1].y_va = k_dst_va;         d[1].row_start = k_rs;  d[1].row_count = 1024u;
    d[2].w_va = lw->wv_fp8_va;        d[2].scale_va = use_nv4 ? lw->wv_nv_scale_va        : lw->wv_scale_va;        d[2].y_va = v_dst_va;         d[2].row_start = v_rs;  d[2].row_count = 1024u;
    d[3].w_va = lw->gate_attn_fp8_va; d[3].scale_va = use_nv4 ? lw->gate_attn_nv_scale_va : lw->gate_attn_scale_va; d[3].y_va = rt->attn_gate_va; d[3].row_start = 5120u; d[3].row_count = 3072u;
    uint64_t d_va = rt->qkvg_desc_va + (uint64_t)vlayer * 128ull;
    if (use_nv4) {
        uint32_t qgs = lw->qkvg_nv_gs_bits ? lw->qkvg_nv_gs_bits : IK2_DENSE_NVFP4_GS_BITS;
        uint32_t ud4[8] = {
            (uint32_t)(d_va & 0xFFFFFFFFu),     (uint32_t)(d_va >> 32),
            (uint32_t)(x_f16_va & 0xFFFFFFFFu), (uint32_t)(x_f16_va >> 32),
            IK2_HIDDEN_DIM / 16u, 8192u, M, qgs
        };
        uint32_t gx16 = (8192u + 15u) / 16u;
        if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud4, 8);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud4, 8);
        return;
    }
    uint32_t ud[7] = {
        (uint32_t)(d_va & 0xFFFFFFFFu),     (uint32_t)(d_va >> 32),
        (uint32_t)(x_f16_va & 0xFFFFFFFFu), (uint32_t)(x_f16_va >> 32),
        IK2_HIDDEN_DIM / 128u, 8192u, M
    };
    if (M >= 2u && M <= 8u && k->k_block_fp8_qkvg_4desc_4row_m.code_bo.bo_handle != NULL) {
        uint32_t gx16 = (8192u + 15u) / 16u;
        if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud, 7);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_block_fp8_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud, 7);
        return;
    }
    const gfx_kernel_t *kf = &k->k_block_fp8_qkvg_fused_m;
    uint32_t gx = 8192u;
    if (M == 1u && k->k_block_fp8_qkvg_fused_4row_m.code_bo.bo_handle != NULL) {
        kf = &k->k_block_fp8_qkvg_fused_4row_m;
        gx = 8192u / 4u;
    }
    if (barrier) pm4_dispatch_kernel_vmem(ib, kf, gx, 1, 1, 32, 1, 1, ud, 7);
    else         pm4_dispatch_kernel_nobarrier(ib, kf, gx, 1, 1, 32, 1, 1, ud, 7);
}

static void emit_qkvg_fused_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                              const ik2_runtime_t *rt, const ik2_layer_weights_t *lw,
                              uint32_t vlayer, uint64_t x_f16_va,
                              uint64_t k_dst_va, uint64_t v_dst_va,
                              uint32_t M, bool barrier) {
    emit_qkvg_fused_m_ex(ib, k, rt, lw, vlayer, x_f16_va, k_dst_va, v_dst_va, M, false, barrier);
}

static void populate_tree_qkvg_descs(const ik2_runtime_t *rt, const ik2_layer_weights_t *lw,
                                     uint32_t vlayer, uint64_t k_dst_va, uint64_t v_dst_va,
                                     uint32_t M, bool multi_x_slot, bool has_nv4_kern) {
    uint32_t n_chunks = (M + 7u) / 8u;
    if (n_chunks == 0u) n_chunks = 1u;
    size_t bank_stride = (size_t)IK2_NUM_VIRT_LAYERS * 128u;
    uint32_t k_rs = multi_x_slot ? (3072u | (1u << 30)) : 3072u;
    uint32_t v_rs = multi_x_slot ? (4096u | (2u << 30)) : 4096u;
    bool use_nv4 = (lw->dense_nvfp4 && M >= 2u && has_nv4_kern);
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t done = c * 8u;
        size_t off = (size_t)rt->tree_qkvg_bank_off + (size_t)c * bank_stride + (size_t)vlayer * 128u;
        ik2_qkvg_desc_t *d = (ik2_qkvg_desc_t *)((uint8_t *)rt->qkvg_desc_cpu + off);
        d[0].w_va = lw->wq_fp8_va;        d[0].scale_va = use_nv4 ? lw->wq_nv_scale_va        : lw->wq_scale_va;
        d[0].y_va = rt->q_buf_va + (uint64_t)done * 3072ull * sizeof(float);
        d[0].row_start = 0u;              d[0].row_count = 3072u;
        d[1].w_va = lw->wk_fp8_va;        d[1].scale_va = use_nv4 ? lw->wk_nv_scale_va        : lw->wk_scale_va;
        d[1].y_va = k_dst_va + (uint64_t)done * 1024ull * sizeof(float);
        d[1].row_start = k_rs;            d[1].row_count = 1024u;
        d[2].w_va = lw->wv_fp8_va;        d[2].scale_va = use_nv4 ? lw->wv_nv_scale_va        : lw->wv_scale_va;
        d[2].y_va = v_dst_va + (uint64_t)done * 1024ull * sizeof(float);
        d[2].row_start = v_rs;            d[2].row_count = 1024u;
        d[3].w_va = lw->gate_attn_fp8_va; d[3].scale_va = use_nv4 ? lw->gate_attn_nv_scale_va : lw->gate_attn_scale_va;
        d[3].y_va = rt->attn_gate_va + (uint64_t)done * 3072ull * sizeof(float);
        d[3].row_start = 5120u;           d[3].row_count = 3072u;
    }
}

static void emit_tree_qkvg_fused_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      const ik2_runtime_t *rt, const ik2_layer_weights_t *lw,
                                      uint32_t vlayer, uint64_t x_f16_va,
                                      uint64_t k_dst_va, uint64_t v_dst_va,
                                      uint32_t M, bool multi_x_slot, bool barrier) {
    bool has_nv4_kern = (k->k_nvfp4_qkvg_4desc_4row_m.code_bo.bo_handle != NULL);
    populate_tree_qkvg_descs(rt, lw, vlayer, k_dst_va, v_dst_va, M, multi_x_slot, has_nv4_kern);
    uint32_t n_chunks = (M + 7u) / 8u;
    if (n_chunks == 0u) n_chunks = 1u;
    size_t bank_stride = (size_t)IK2_NUM_VIRT_LAYERS * 128u;
    bool use_nv4 = (lw->dense_nvfp4 && M >= 2u && has_nv4_kern);
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t done = c * 8u;
        uint32_t c_m  = (M - done > 8u) ? 8u : (M - done);
        uint32_t m_arg = (n_chunks > 1u) ? (c_m | (M << 16)) : c_m;
        uint64_t d_va  = rt->qkvg_desc_va + (uint64_t)rt->tree_qkvg_bank_off +
                         (uint64_t)c * (uint64_t)bank_stride + (uint64_t)vlayer * 128ull;
        uint64_t xc_va = x_f16_va + (uint64_t)done * (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
        bool last_bar  = (c + 1u == n_chunks) && barrier;
        if (use_nv4) {
            uint32_t qgs = lw->qkvg_nv_gs_bits ? lw->qkvg_nv_gs_bits : IK2_DENSE_NVFP4_GS_BITS;
            uint32_t ud4[8] = {
                (uint32_t)(d_va & 0xFFFFFFFFu),  (uint32_t)(d_va >> 32),
                (uint32_t)(xc_va & 0xFFFFFFFFu), (uint32_t)(xc_va >> 32),
                IK2_HIDDEN_DIM / 16u, 8192u, m_arg, qgs
            };
            uint32_t gx16 = (8192u + 15u) / 16u;
            if (last_bar) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud4, 8);
            else          pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud4, 8);
            continue;
        }
        uint32_t ud[7] = {
            (uint32_t)(d_va & 0xFFFFFFFFu),  (uint32_t)(d_va >> 32),
            (uint32_t)(xc_va & 0xFFFFFFFFu), (uint32_t)(xc_va >> 32),
            IK2_HIDDEN_DIM / 128u, 8192u, m_arg
        };
        if (M >= 2u && k->k_block_fp8_qkvg_4desc_4row_m.code_bo.bo_handle != NULL) {
            uint32_t gx16 = (8192u + 15u) / 16u;
            if (last_bar) pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud, 7);
            else          pm4_dispatch_kernel_nobarrier(ib, &k->k_block_fp8_qkvg_4desc_4row_m, gx16, 1, 1, 128, 1, 1, ud, 7);
            continue;
        }
        const gfx_kernel_t *kf = &k->k_block_fp8_qkvg_fused_m;
        uint32_t gx = 8192u;
        if (k->k_block_fp8_qkvg_fused_4row_m.code_bo.bo_handle != NULL) {
            kf = &k->k_block_fp8_qkvg_fused_4row_m;
            gx = 8192u / 4u;
        }
        if (last_bar) pm4_dispatch_kernel_vmem(ib, kf, gx, 1, 1, 32, 1, 1, ud, 7);
        else          pm4_dispatch_kernel_nobarrier(ib, kf, gx, 1, 1, 32, 1, 1, ud, 7);
    }
}

static void emit_exl3_h128_svh_swiglu_suh_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                               uint64_t gate_va, uint64_t up_va,
                                               uint64_t gate_svh_ptrs_va, uint64_t up_svh_ptrs_va,
                                               uint64_t down_suh_ptrs_va, uint64_t out_va,
                                               uint64_t router_idx_va, uint32_t D, uint32_t M,
                                               uint32_t flags, bool barrier) {
    uint32_t ud[16] = {
        (uint32_t)(gate_va & 0xFFFFFFFFu),          (uint32_t)(gate_va >> 32),
        (uint32_t)(up_va & 0xFFFFFFFFu),            (uint32_t)(up_va >> 32),
        (uint32_t)(gate_svh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(gate_svh_ptrs_va >> 32),
        (uint32_t)(up_svh_ptrs_va & 0xFFFFFFFFu),   (uint32_t)(up_svh_ptrs_va >> 32),
        (uint32_t)(down_suh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(down_suh_ptrs_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),           (uint32_t)(out_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu),    (uint32_t)(router_idx_va >> 32),
        (M << 16) | (D & 0xFFFFu), flags /* bit 1 = FP16 out_ptr */
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_exl3_h128_svh_swiglu_suh_m, (D / 128u) * M, IK2_TOP_K, 1, 32, 1, 1, ud, 16);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_h128_svh_swiglu_suh_m, (D / 128u) * M, IK2_TOP_K, 1, 32, 1, 1, ud, 16);
}

static void emit_exl3_h128_svh_swiglu_suh_flat(pm4_ib_t *ib, const ik2_kernels_t *k,
                                               uint64_t gate_va, uint64_t up_va,
                                               uint64_t gate_svh_ptrs_va, uint64_t up_svh_ptrs_va,
                                               uint64_t down_suh_ptrs_va, uint64_t out_va,
                                               uint64_t router_idx_va, uint32_t D, uint32_t total_slots,
                                               uint32_t flags, bool barrier) {
    /* Token-major [M, 8, D] with router_idx[M*8]: M_arg=1, grid_y=M*8 indexes flat slot s17=m*8+k */
    uint32_t ud[16] = {
        (uint32_t)(gate_va & 0xFFFFFFFFu),          (uint32_t)(gate_va >> 32),
        (uint32_t)(up_va & 0xFFFFFFFFu),            (uint32_t)(up_va >> 32),
        (uint32_t)(gate_svh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(gate_svh_ptrs_va >> 32),
        (uint32_t)(up_svh_ptrs_va & 0xFFFFFFFFu),   (uint32_t)(up_svh_ptrs_va >> 32),
        (uint32_t)(down_suh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(down_suh_ptrs_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),           (uint32_t)(out_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu),    (uint32_t)(router_idx_va >> 32),
        (1u << 16) | (D & 0xFFFFu), flags /* bit 1 = FP16 out_ptr */
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_exl3_h128_svh_swiglu_suh_m, D / 128u, total_slots, 1, 32, 1, 1, ud, 16);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_h128_svh_swiglu_suh_m, D / 128u, total_slots, 1, 32, 1, 1, ud, 16);
}

static void emit_exl3_h128_svh_swiglu_suh_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                            uint64_t gate_va, uint64_t up_va,
                                            uint64_t gate_svh_ptrs_va, uint64_t up_svh_ptrs_va,
                                            uint64_t down_suh_ptrs_va, uint64_t out_va,
                                            uint64_t router_idx_va, uint32_t D, uint32_t M) {
    emit_exl3_h128_svh_swiglu_suh_m_ex(ib, k, gate_va, up_va, gate_svh_ptrs_va, up_svh_ptrs_va,
                                       down_suh_ptrs_va, out_va, router_idx_va, D, M, 0u, true);
}

static bool ik2_use_shared_gu_suh(const ik2_kernels_t *k, const ik2_runtime_t *rt,
                                  const ik2_layer_weights_t *lw) {
    return (lw->has_shared_gu_suh && lw->shared_gu_suh_va != 0ull &&
            rt->x_rot_va != 0ull &&
            k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle != NULL &&
            k->k_exl3_trellis_gemv_top8_v3.code_bo.bo_handle != NULL);
}

static void emit_rmsnorm_bf16w_h128_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                         uint64_t x_va, uint64_t w_va, uint64_t suh_va,
                                         uint64_t y_norm_va, uint64_t y_rot_va,
                                         uint32_t D, uint32_t M, uint32_t flags, bool barrier) {
    uint32_t ud[12] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),      (uint32_t)(x_va >> 32),
        (uint32_t)(w_va & 0xFFFFFFFFu),      (uint32_t)(w_va >> 32),
        (uint32_t)(suh_va & 0xFFFFFFFFu),    (uint32_t)(suh_va >> 32),
        (uint32_t)(y_norm_va & 0xFFFFFFFFu), (uint32_t)(y_norm_va >> 32),
        (uint32_t)(y_rot_va & 0xFFFFFFFFu),  (uint32_t)(y_rot_va >> 32),
        D, (M << 16) | (flags & 0xFFFFu)
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_h128_f32_m, M, 1, 1, 256, 1, 1, ud, 12);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_rmsnorm_bf16w_h128_f32_m, M, 1, 1, 256, 1, 1, ud, 12);
}

static void emit_rmsnorm_bf16w_h128_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      uint64_t x_va, uint64_t w_va, uint64_t suh_va,
                                      uint64_t y_norm_va, uint64_t y_rot_va,
                                      uint32_t D, uint32_t M, uint32_t flags) {
    emit_rmsnorm_bf16w_h128_m_ex(ib, k, x_va, w_va, suh_va, y_norm_va, y_rot_va, D, M, flags, true);
}

/* Dual-output BF16 RMSNorm: writes FP32 to y_f32_va AND FP16 to y_f16_va in ONE dispatch (flags=2) */
static void emit_rmsnorm_bf16w_dual_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      uint64_t x_va, uint64_t w_va,
                                      uint64_t y_f32_va, uint64_t y_f16_va,
                                      uint32_t D, uint32_t M) {
    if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
        emit_rmsnorm_bf16w_h128_m(ib, k, x_va, w_va, 0ull, y_f32_va, y_f16_va, D, M, 2u);
        return;
    }
    uint32_t ud_rn[9] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(w_va & 0xFFFFFFFFu),     (uint32_t)(w_va >> 32),
        (uint32_t)(y_f32_va & 0xFFFFFFFFu), (uint32_t)(y_f32_va >> 32),
        D, IK2_RMS_EPS_BITS, 1u
    };
    const gfx_kernel_t *krn = (M > 1u) ? &k->k_rmsnorm_bf16w_m : &k->k_rmsnorm_bf16w_to_f16;
    pm4_dispatch_kernel_vmem(ib, krn, M, 1, 1, 32, 1, 1, ud_rn, 9);
    uint32_t ud_cq[5] = {
        (uint32_t)(y_f32_va & 0xFFFFFFFFu), (uint32_t)(y_f32_va >> 32),
        (uint32_t)(y_f16_va & 0xFFFFFFFFu), (uint32_t)(y_f16_va >> 32),
        M * D
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (M * D + 31u) / 32u, 1, 1, 32, 1, 1, ud_cq, 5);
}

static void emit_l2_clip_logscale_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                       uint64_t x_va, uint64_t scale_bf16_va, uint64_t y_va,
                                       uint32_t D, uint32_t H, uint32_t thr_bits,
                                       uint32_t pos0, uint32_t M, uint32_t flags, bool barrier) {
    uint32_t ud[11] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),          (uint32_t)(x_va >> 32),
        (uint32_t)(scale_bf16_va & 0xFFFFFFFFu), (uint32_t)(scale_bf16_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),          (uint32_t)(y_va >> 32),
        D, H, thr_bits, pos0, (M << 16) | (flags & 0xFFFFu)
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_l2_clip_logscale_m, H, M, 1, 32, 1, 1, ud, 11);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_l2_clip_logscale_m, H, M, 1, 32, 1, 1, ud, 11);
}

static void emit_l2_clip_logscale_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    uint64_t x_va, uint64_t scale_bf16_va, uint64_t y_va,
                                    uint32_t D, uint32_t H, uint32_t thr_bits,
                                    uint32_t pos0, uint32_t M, uint32_t flags) {
    emit_l2_clip_logscale_m_ex(ib, k, x_va, scale_bf16_va, y_va, D, H, thr_bits, pos0, M, flags, true);
}

static void emit_sconv4_static_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
                                    uint64_t y_va, uint32_t D, uint32_t M, bool barrier) {
    uint32_t ud[10] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(w_bf16_va & 0xFFFFFFFFu),(uint32_t)(w_bf16_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu), (uint32_t)(state_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),     (uint32_t)(y_va >> 32),
        D, M
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_m, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 10);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_static_m, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 10);
}

static void emit_sconv4_static_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
                                 uint64_t y_va, uint32_t D, uint32_t M) {
    emit_sconv4_static_m_ex(ib, k, x_va, w_bf16_va, state_va, y_va, D, M, true);
}

static void emit_sconv4_dynamic_kv_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                        uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va,
                                        uint64_t state_va, uint64_t y_va, uint32_t D, uint32_t M,
                                        bool barrier) {
    uint32_t ud[12] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),       (uint32_t)(x_va >> 32),
        (uint32_t)(sw_bf16_va & 0xFFFFFFFFu), (uint32_t)(sw_bf16_va >> 32),
        (uint32_t)(dyn_w_va & 0xFFFFFFFFu),   (uint32_t)(dyn_w_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu),   (uint32_t)(state_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),       (uint32_t)(y_va >> 32),
        D, M
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_dynamic_kv_m, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 12);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_dynamic_kv_m, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 12);
}

static void emit_sconv4_dynamic_kv_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va,
                                     uint64_t state_va, uint64_t y_va, uint32_t D, uint32_t M) {
    emit_sconv4_dynamic_kv_m_ex(ib, k, x_va, sw_bf16_va, dyn_w_va, state_va, y_va, D, M, true);
}

static void emit_sconv4_static_tree_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                         uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
                                         uint64_t y_va, uint64_t parent_va, uint32_t D, uint32_t M, bool barrier) {
    uint32_t ud[12] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),      (uint32_t)(x_va >> 32),
        (uint32_t)(w_bf16_va & 0xFFFFFFFFu), (uint32_t)(w_bf16_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu),  (uint32_t)(state_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),      (uint32_t)(y_va >> 32),
        (uint32_t)(parent_va & 0xFFFFFFFFu), (uint32_t)(parent_va >> 32),
        D, M
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_tree_m, (D + 31u) / 32u, M, 1, 32, 1, 1, ud, 12);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_static_tree_m, (D + 31u) / 32u, M, 1, 32, 1, 1, ud, 12);
}

static void emit_sconv4_static_tree_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
                                      uint64_t y_va, uint64_t parent_va, uint32_t D, uint32_t M) {
    emit_sconv4_static_tree_m_ex(ib, k, x_va, w_bf16_va, state_va, y_va, parent_va, D, M, true);
}

static void emit_sconv4_dynamic_kv_tree_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                             uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va,
                                             uint64_t state_va, uint64_t y_va, uint64_t parent_va,
                                             uint32_t D, uint32_t M, bool barrier) {
    uint32_t ud[14] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),       (uint32_t)(x_va >> 32),
        (uint32_t)(sw_bf16_va & 0xFFFFFFFFu), (uint32_t)(sw_bf16_va >> 32),
        (uint32_t)(dyn_w_va & 0xFFFFFFFFu),   (uint32_t)(dyn_w_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu),   (uint32_t)(state_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),       (uint32_t)(y_va >> 32),
        (uint32_t)(parent_va & 0xFFFFFFFFu),  (uint32_t)(parent_va >> 32),
        D, M
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_dynamic_kv_tree_m, (D + 31u) / 32u, M, 1, 32, 1, 1, ud, 14);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_dynamic_kv_tree_m, (D + 31u) / 32u, M, 1, 32, 1, 1, ud, 14);
}

static void emit_sconv4_dynamic_kv_tree_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                          uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va,
                                          uint64_t state_va, uint64_t y_va, uint64_t parent_va,
                                          uint32_t D, uint32_t M) {
    emit_sconv4_dynamic_kv_tree_m_ex(ib, k, x_va, sw_bf16_va, dyn_w_va, state_va, y_va, parent_va, D, M, true);
}

static void emit_attn_res_mix_1wg_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     const ik2_runtime_t *rt,
                                     uint64_t blocks_va, uint64_t partial_va,
                                     uint64_t queries_va, uint64_t out_va,
                                     uint32_t B, uint32_t Q, uint32_t D, uint32_t M,
                                     bool barrier) {
    uint32_t ud[12] = {
        (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
        (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
        (uint32_t)(queries_va & 0xFFFFFFFFu), (uint32_t)(queries_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),     (uint32_t)(out_va >> 32),
        B, Q, D, M
    };
    if (rt && rt->attn_res_regcache &&
        k->k_attn_res_mix_regcache_m.code_bo.bo_handle &&
        M > 0u && B <= 8u && Q >= 1u && Q <= 4u && D > 0u && D <= 2304u && (D & 3u) == 0u) {
        if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_regcache_m, M, 1, 1, 576, 1, 1, ud, 12);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_attn_res_mix_regcache_m, M, 1, 1, 576, 1, 1, ud, 12);
        return;
    }
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_1wg_m, M, 1, 1, 128, 1, 1, ud, 12);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_attn_res_mix_1wg_m, M, 1, 1, 128, 1, 1, ud, 12);
}

static void emit_attn_res_mix_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt,
                                uint64_t blocks_va, uint64_t partial_va,
                                uint64_t queries_va, uint64_t out_va,
                                uint32_t B, uint32_t Q, uint32_t D, uint32_t M) {
    /* Wave-5.5: Single-pass 576-thread register-cached AttnRes v2 (B <= 8, ALL 48 vlayers!) */
    bool allow_rc = false;
    if (rt != NULL) {
        allow_rc = rt->attn_res_regcache;
    } else {
        static int s_rc_env_cached = -1;
        if (s_rc_env_cached < 0) {
            const char *env_rc = getenv("IK2_ATTN_RES_REGCACHE");
            s_rc_env_cached = (!env_rc || atoi(env_rc) != 0) ? 1 : 0;
        }
        allow_rc = (s_rc_env_cached != 0);
    }
    if (allow_rc &&
        k->k_attn_res_mix_regcache_m.code_bo.bo_handle &&
        M > 0u && B <= 8u && Q >= 1u && Q <= 4u && D > 0u && D <= 2304u && (D & 3u) == 0u) {
        uint32_t ud[12] = {
            (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
            (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
            (uint32_t)(queries_va & 0xFFFFFFFFu), (uint32_t)(queries_va >> 32),
            (uint32_t)(out_va & 0xFFFFFFFFu),     (uint32_t)(out_va >> 32),
            B, Q, D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_regcache_m, M, 1, 1, 576, 1, 1, ud, 12);
        return;
    }
    if (k->k_attn_res_mix_1wg_m.code_bo.bo_handle && B <= 8u && Q >= 1u && Q <= 4u) {
        uint32_t ud[12] = {
            (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
            (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
            (uint32_t)(queries_va & 0xFFFFFFFFu), (uint32_t)(queries_va >> 32),
            (uint32_t)(out_va & 0xFFFFFFFFu),     (uint32_t)(out_va >> 32),
            B, Q, D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_1wg_m, M, 1, 1, 128, 1, 1, ud, 12);
        return;
    }
    if (rt && rt->aux_scratch_va &&
        k->k_attn_res_mix_scores_m.code_bo.bo_handle &&
        k->k_attn_res_mix_apply_m.code_bo.bo_handle &&
        B <= 8u && Q >= 1u && Q <= 4u) {
        uint64_t sc_va = rt->aux_scratch_va;
        uint32_t ud_sc[12] = {
            (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
            (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
            (uint32_t)(queries_va & 0xFFFFFFFFu), (uint32_t)(queries_va >> 32),
            (uint32_t)(sc_va & 0xFFFFFFFFu),      (uint32_t)(sc_va >> 32),
            B, Q, D, M
        };
        pm4_dispatch_kernel(ib, &k->k_attn_res_mix_scores_m, (B + 1u) * M, 1, 1, 32, 1, 1, ud_sc, 12);
        uint32_t ud_ap[12] = {
            (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
            (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
            (uint32_t)(sc_va & 0xFFFFFFFFu),      (uint32_t)(sc_va >> 32),
            (uint32_t)(out_va & 0xFFFFFFFFu),     (uint32_t)(out_va >> 32),
            B, Q, D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_apply_m, ((D + 127u) / 128u) * M, 1, 1, 32, 1, 1, ud_ap, 12);
        return;
    }
    uint32_t ud[12] = {
        (uint32_t)(blocks_va & 0xFFFFFFFFu),  (uint32_t)(blocks_va >> 32),
        (uint32_t)(partial_va & 0xFFFFFFFFu), (uint32_t)(partial_va >> 32),
        (uint32_t)(queries_va & 0xFFFFFFFFu), (uint32_t)(queries_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),     (uint32_t)(out_va >> 32),
        B, Q, D, M
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_attn_res_mix_m, M, 1, 1, 32, 1, 1, ud, 12);
}

static void emit_bf16_gemm_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                uint64_t w_va, uint64_t x_va, uint64_t bias_va, uint64_t y_va,
                                uint32_t K, uint32_t N, uint32_t has_bias, uint32_t M, bool barrier);

static void emit_message_gate_r64_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    const ik2_runtime_t *rt,
                                    uint64_t h_va, uint64_t msg_va,
                                    uint64_t down_va, uint64_t forget_va, uint64_t gain_va,
                                    uint64_t out_va, uint32_t D, uint32_t M) {
    /* M >= 16 prefill batched MessageGate: reads down/forget/gain BF16 weights ONCE (in L2!)
     * instead of re-reading 151 MB/call across M tokens -> eliminates ~225 GB DRAM reads in 2K prefill! */
    if (M >= 16u && out_va == h_va && rt && rt->exp_out8_va && rt->aux_scratch_va &&
        k->k_rmsnorm_bf16w_m.code_bo.bo_handle && k->k_bf16_gemm_f32_m.code_bo.bo_handle &&
        (D % 4u) == 0u) {
        uint64_t tmp_va = rt->exp_out8_va;          /* FP32[M, 2*D] scratch (always >= 8*M*D*4 B) */
        uint64_t z_va   = rt->aux_scratch_va;       /* FP32[M, 64] */
        uint32_t total  = M * D;
        /* 1. Dual unweighted RMSNorm + concat [h_norm, m_norm] -> tmp_va[M, 2*D] */
        uint32_t ud_cat[9] = {
            (uint32_t)(h_va & 0xFFFFFFFFu),   (uint32_t)(h_va >> 32),
            (uint32_t)(msg_va & 0xFFFFFFFFu), (uint32_t)(msg_va >> 32),
            (uint32_t)(tmp_va & 0xFFFFFFFFu), (uint32_t)(tmp_va >> 32),
            D, 0x358637BDu, 2u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, M, 1, 1, 32, 1, 1, ud_cat, 9);
        /* 2. Batched down_proj: z[M, 64] = tmp_va[M, 2*D] @ down_w[64, 2*D]^T */
        emit_bf16_gemm_m_ex(ib, k, down_va, tmp_va, 0ull, z_va, 2u * D, 64u, 0u, M, true);
        /* 3. Batched forget_proj & gain_proj (K=64 fast path, concurrent nobarrier!) -> tmp_va[2, M*D] */
        emit_bf16_gemm_m_ex(ib, k, forget_va, z_va, 0ull, tmp_va, 64u, D, 0u, M, false);
        emit_bf16_gemm_m_ex(ib, k, gain_va,   z_va, 0ull, tmp_va + (uint64_t)total * sizeof(float),
                            64u, D, 0u, M, true);
        /* 4. Coalesced vec4 fused tanh forget/gain gate -> h_va in-place */
        uint32_t ud_gate[9] = {
            (uint32_t)(h_va & 0xFFFFFFFFu),   (uint32_t)(h_va >> 32),
            (uint32_t)(msg_va & 0xFFFFFFFFu), (uint32_t)(msg_va >> 32),
            (uint32_t)(tmp_va & 0xFFFFFFFFu), (uint32_t)(tmp_va >> 32),
            total, 0u, 3u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, (total + 127u) / 128u, 1, 1, 32, 1, 1, ud_gate, 9);
        return;
    }
    if (M >= 4u && k->k_message_gate_r64_1wg_m.code_bo.bo_handle && (D % 4u) == 0u) {
        uint32_t ud[14] = {
            (uint32_t)(h_va & 0xFFFFFFFFu),      (uint32_t)(h_va >> 32),
            (uint32_t)(msg_va & 0xFFFFFFFFu),    (uint32_t)(msg_va >> 32),
            (uint32_t)(down_va & 0xFFFFFFFFu),   (uint32_t)(down_va >> 32),
            (uint32_t)(forget_va & 0xFFFFFFFFu), (uint32_t)(forget_va >> 32),
            (uint32_t)(gain_va & 0xFFFFFFFFu),   (uint32_t)(gain_va >> 32),
            (uint32_t)(out_va & 0xFFFFFFFFu),    (uint32_t)(out_va >> 32),
            D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_1wg_m, M, 1, 1, 256, 1, 1, ud, 14);
        return;
    }
    if (rt && rt->aux_scratch_va &&
        k->k_message_gate_r64_down_m.code_bo.bo_handle &&
        k->k_message_gate_r64_up_m.code_bo.bo_handle &&
        (D % 4u) == 0u) {
        uint64_t z_va = rt->aux_scratch_va;
        uint32_t ud_dn[10] = {
            (uint32_t)(h_va & 0xFFFFFFFFu),    (uint32_t)(h_va >> 32),
            (uint32_t)(msg_va & 0xFFFFFFFFu),  (uint32_t)(msg_va >> 32),
            (uint32_t)(down_va & 0xFFFFFFFFu), (uint32_t)(down_va >> 32),
            (uint32_t)(z_va & 0xFFFFFFFFu),    (uint32_t)(z_va >> 32),
            D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_down_m, 64u * M, 1, 1, 32, 1, 1, ud_dn, 10);
        uint32_t ud_up[14] = {
            (uint32_t)(h_va & 0xFFFFFFFFu),      (uint32_t)(h_va >> 32),
            (uint32_t)(msg_va & 0xFFFFFFFFu),    (uint32_t)(msg_va >> 32),
            (uint32_t)(z_va & 0xFFFFFFFFu),      (uint32_t)(z_va >> 32),
            (uint32_t)(forget_va & 0xFFFFFFFFu), (uint32_t)(forget_va >> 32),
            (uint32_t)(gain_va & 0xFFFFFFFFu),   (uint32_t)(gain_va >> 32),
            (uint32_t)(out_va & 0xFFFFFFFFu),    (uint32_t)(out_va >> 32),
            D, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_up_m, (D / 4u) * M, 1, 1, 32, 1, 1, ud_up, 14);
        return;
    }
    uint32_t ud[14] = {
        (uint32_t)(h_va & 0xFFFFFFFFu),      (uint32_t)(h_va >> 32),
        (uint32_t)(msg_va & 0xFFFFFFFFu),    (uint32_t)(msg_va >> 32),
        (uint32_t)(down_va & 0xFFFFFFFFu),   (uint32_t)(down_va >> 32),
        (uint32_t)(forget_va & 0xFFFFFFFFu), (uint32_t)(forget_va >> 32),
        (uint32_t)(gain_va & 0xFFFFFFFFu),   (uint32_t)(gain_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),    (uint32_t)(out_va >> 32),
        D, M
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_m, M, 1, 1, 64, 1, 1, ud, 14);
}

/* Parallel 3-way Q/K/V cross-pass MessageGate: overlaps all 3 down+up or 1wg dispatches (cuts 4 barriers/layer!) */
static void emit_message_gate_r64_3way(pm4_ib_t *ib, const ik2_kernels_t *k,
                                       const ik2_runtime_t *rt,
                                       const uint64_t h_in[3], const uint64_t msg[3],
                                       const ik2_layer_weights_t *lw,
                                       const uint64_t h_out[3], uint32_t D, uint32_t M) {
    if (M >= 3u && k->k_message_gate_r64_1wg_m.code_bo.bo_handle && (D % 4u) == 0u) {
        for (uint32_t i = 0; i < 3u; ++i) {
            uint32_t ud[14] = {
                (uint32_t)(h_in[i] & 0xFFFFFFFFu),            (uint32_t)(h_in[i] >> 32),
                (uint32_t)(msg[i] & 0xFFFFFFFFu),             (uint32_t)(msg[i] >> 32),
                (uint32_t)(lw->ctrl_down_va[i] & 0xFFFFFFFFu),(uint32_t)(lw->ctrl_down_va[i] >> 32),
                (uint32_t)(lw->ctrl_forget_va[i] & 0xFFFFFFFFu),(uint32_t)(lw->ctrl_forget_va[i] >> 32),
                (uint32_t)(lw->ctrl_gain_va[i] & 0xFFFFFFFFu),(uint32_t)(lw->ctrl_gain_va[i] >> 32),
                (uint32_t)(h_out[i] & 0xFFFFFFFFu),           (uint32_t)(h_out[i] >> 32),
                D, M
            };
            if (i < 2u) pm4_dispatch_kernel_nobarrier(ib, &k->k_message_gate_r64_1wg_m, M, 1, 1, 256, 1, 1, ud, 14);
            else        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_1wg_m, M, 1, 1, 256, 1, 1, ud, 14);
        }
        return;
    }
    if (rt && rt->aux_scratch_va &&
        k->k_message_gate_r64_down_m.code_bo.bo_handle &&
        k->k_message_gate_r64_up_m.code_bo.bo_handle &&
        (D % 4u) == 0u) {
        uint64_t z_stride = (uint64_t)M * 256ull; /* 64 floats * M = 256*M B; 3*256*M <= 1024*M (aux_scratch_va) */
        for (uint32_t i = 0; i < 3u; ++i) {
            uint64_t zi = rt->aux_scratch_va + (uint64_t)i * z_stride;
            uint32_t ud_dn[10] = {
                (uint32_t)(h_in[i] & 0xFFFFFFFFu),             (uint32_t)(h_in[i] >> 32),
                (uint32_t)(msg[i] & 0xFFFFFFFFu),              (uint32_t)(msg[i] >> 32),
                (uint32_t)(lw->ctrl_down_va[i] & 0xFFFFFFFFu), (uint32_t)(lw->ctrl_down_va[i] >> 32),
                (uint32_t)(zi & 0xFFFFFFFFu),                  (uint32_t)(zi >> 32),
                D, M
            };
            if (i < 2u) pm4_dispatch_kernel_nobarrier(ib, &k->k_message_gate_r64_down_m, 64u * M, 1, 1, 32, 1, 1, ud_dn, 10);
            else        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_down_m, 64u * M, 1, 1, 32, 1, 1, ud_dn, 10);
        }
        for (uint32_t i = 0; i < 3u; ++i) {
            uint64_t zi = rt->aux_scratch_va + (uint64_t)i * z_stride;
            uint32_t ud_up[14] = {
                (uint32_t)(h_in[i] & 0xFFFFFFFFu),              (uint32_t)(h_in[i] >> 32),
                (uint32_t)(msg[i] & 0xFFFFFFFFu),               (uint32_t)(msg[i] >> 32),
                (uint32_t)(zi & 0xFFFFFFFFu),                   (uint32_t)(zi >> 32),
                (uint32_t)(lw->ctrl_forget_va[i] & 0xFFFFFFFFu),(uint32_t)(lw->ctrl_forget_va[i] >> 32),
                (uint32_t)(lw->ctrl_gain_va[i] & 0xFFFFFFFFu),  (uint32_t)(lw->ctrl_gain_va[i] >> 32),
                (uint32_t)(h_out[i] & 0xFFFFFFFFu),             (uint32_t)(h_out[i] >> 32),
                D, M
            };
            if (i < 2u) pm4_dispatch_kernel_nobarrier(ib, &k->k_message_gate_r64_up_m, (D / 4u) * M, 1, 1, 32, 1, 1, ud_up, 14);
            else        pm4_dispatch_kernel_vmem(ib, &k->k_message_gate_r64_up_m, (D / 4u) * M, 1, 1, 32, 1, 1, ud_up, 14);
        }
        return;
    }
    for (uint32_t i = 0; i < 3u; ++i) {
        emit_message_gate_r64_m(ib, k, rt, h_in[i], msg[i],
                                lw->ctrl_down_va[i], lw->ctrl_forget_va[i], lw->ctrl_gain_va[i],
                                h_out[i], D, M);
    }
}
#define IK2_GATE_CAP_BITS     0x40800000u /* 4.0f */
#define IK2_UP_CAP_BITS       0x41C80000u /* 25.0f */
#define IK2_LOGIT_CAP_BITS    0x41F00000u /* 30.0f */

void ik2_virt_to_phys(uint32_t vlayer, uint32_t *phys_layer_out, uint32_t *pass_out) {
    if (vlayer < IK2_LOOP_START) {
        *phys_layer_out = vlayer;
        *pass_out = 0;
    } else if (vlayer < IK2_LOOP_START + 12u * IK2_LOOP_PASSES) {
        uint32_t rel = vlayer - IK2_LOOP_START;
        *pass_out = rel / 12u;
        *phys_layer_out = IK2_LOOP_START + (rel % 12u);
    } else {
        *phys_layer_out = 18u + (vlayer - (IK2_LOOP_START + 12u * IK2_LOOP_PASSES));
        *pass_out = 0;
    }
}

static void emit_bf16_gemm_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                uint64_t w_va, uint64_t x_va, uint64_t bias_va, uint64_t y_va,
                                uint32_t K, uint32_t N, uint32_t has_bias, uint32_t M, bool barrier) {
    if (M == 0u) return;
    if (M >= 32u && N >= 64u && K >= 16u && (K & 15u) == 0u && k->k_bf16_gemm_tiled_m.code_bo.bo_handle) {
        /* Wave 3 4-wave 64x64x16 double-buffered LDS v_dot2 BF16 GEMM (64x less X DRAM!) */
        uint32_t ud[12] = {
            (uint32_t)(w_va & 0xFFFFFFFFu),    (uint32_t)(w_va >> 32),
            (uint32_t)(x_va & 0xFFFFFFFFu),    (uint32_t)(x_va >> 32),
            (uint32_t)(bias_va & 0xFFFFFFFFu), (uint32_t)(bias_va >> 32),
            (uint32_t)(y_va & 0xFFFFFFFFu),    (uint32_t)(y_va >> 32),
            K, N, has_bias, M
        };
        uint32_t gx = (N + 63u) / 64u;
        uint32_t gy = (M + 63u) / 64u;
        if (barrier) pm4_dispatch_kernel(ib, &k->k_bf16_gemm_tiled_m, gx, gy, 1, 128, 1, 1, ud, 12);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemm_tiled_m, gx, gy, 1, 128, 1, 1, ud, 12);
        return;
    }
    if (M >= 2u && k->k_bf16_gemm_f32_m.code_bo.bo_handle) {
        /* Uncapped M bf16_gemm_f32_m: 16-token register reuse, 1 single dispatch for any M! */
        uint32_t n_mchunks = (M + 15u) / 16u;
        uint32_t ud[12] = {
            (uint32_t)(w_va & 0xFFFFFFFFu),    (uint32_t)(w_va >> 32),
            (uint32_t)(x_va & 0xFFFFFFFFu),    (uint32_t)(x_va >> 32),
            (uint32_t)(bias_va & 0xFFFFFFFFu), (uint32_t)(bias_va >> 32),
            (uint32_t)(y_va & 0xFFFFFFFFu),    (uint32_t)(y_va >> 32),
            K, N, has_bias, M
        };
        if (barrier) pm4_dispatch_kernel(ib, &k->k_bf16_gemm_f32_m, N * n_mchunks, 1, 1, 32, 1, 1, ud, 12);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemm_f32_m, N * n_mchunks, 1, 1, 32, 1, 1, ud, 12);
        return;
    }
    for (uint32_t m = 0; m < M; ++m) {
        uint64_t xm = x_va + (uint64_t)m * (uint64_t)K * sizeof(float);
        uint64_t ym = y_va + (uint64_t)m * (uint64_t)N * sizeof(float);
        uint32_t ud[11] = {
            (uint32_t)(w_va & 0xFFFFFFFFu),    (uint32_t)(w_va >> 32),
            (uint32_t)(xm & 0xFFFFFFFFu),      (uint32_t)(xm >> 32),
            (uint32_t)(bias_va & 0xFFFFFFFFu), (uint32_t)(bias_va >> 32),
            (uint32_t)(ym & 0xFFFFFFFFu),      (uint32_t)(ym >> 32),
            K, N, has_bias
        };
        bool last = (m + 1u == M) && barrier;
        if (last) pm4_dispatch_kernel(ib, &k->k_bf16_gemv_f32, N, 1, 1, 32, 1, 1, ud, 11);
        else      pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, N, 1, 1, 32, 1, 1, ud, 11);
    }
}

static void emit_block_fp8(pm4_ib_t *ib, const gfx_kernel_t *k,
                           uint64_t w_va, uint64_t scale_va,
                           uint64_t x_va, uint64_t y_va,
                           uint32_t K_dim, uint32_t N_dim) {
    uint32_t ud[10] = {
        (uint32_t)(w_va & 0xFFFFFFFFu),     (uint32_t)(w_va >> 32),
        (uint32_t)(scale_va & 0xFFFFFFFFu), (uint32_t)(scale_va >> 32),
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),     (uint32_t)(y_va >> 32),
        K_dim / 128u, N_dim
    };
    pm4_dispatch_kernel_vmem(ib, k, N_dim, 1, 1, 32, 1, 1, ud, 10);
}

static void emit_block_fp8_fast_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                   uint64_t w_va, uint64_t scale_va,
                                   uint64_t x_va, uint64_t y_va,
                                   uint32_t K_dim, uint32_t N_dim,
                                   bool barrier) {
    uint32_t ud[10] = {
        (uint32_t)(w_va & 0xFFFFFFFFu),     (uint32_t)(w_va >> 32),
        (uint32_t)(scale_va & 0xFFFFFFFFu), (uint32_t)(scale_va >> 32),
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),     (uint32_t)(y_va >> 32),
        K_dim / 128u, N_dim
    };
    const gfx_kernel_t *kern = &k->k_block_fp8_gemv;
    uint32_t gx = N_dim, bx = 32u;
    if ((N_dim % 4u) == 0u) {
        if (k->k_block_fp8_gemv_lut.code_bo.bo_handle) {
            kern = &k->k_block_fp8_gemv_lut;
            gx = (N_dim + 15u) / 16u;
            bx = 128u;
        } else if (k->k_block_fp8_gemv_4row.code_bo.bo_handle) {
            kern = &k->k_block_fp8_gemv_4row;
            gx = N_dim / 4u;
        }
    }
    if (barrier) {
        pm4_dispatch_kernel_vmem(ib, kern, gx, 1, 1, bx, 1, 1, ud, 10);
    } else {
        pm4_dispatch_kernel_nobarrier(ib, kern, gx, 1, 1, bx, 1, 1, ud, 10);
    }
}

static void emit_block_fp8_fast(pm4_ib_t *ib, const ik2_kernels_t *k,
                                uint64_t w_va, uint64_t scale_va,
                                uint64_t x_va, uint64_t y_va,
                                uint32_t K_dim, uint32_t N_dim) {
    emit_block_fp8_fast_ex(ib, k, w_va, scale_va, x_va, y_va, K_dim, N_dim, true);
}

static void emit_hadamard128_top8(pm4_ib_t *ib, const gfx_kernel_t *k,
                                  uint64_t x_va, uint64_t scale_ptrs_va, uint64_t y_va,
                                  uint64_t router_idx_va, uint32_t D,
                                  uint32_t pre_scale, uint32_t x_stride_elems,
                                  bool barrier) {
    uint32_t ud[11] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),          (uint32_t)(x_va >> 32),
        (uint32_t)(scale_ptrs_va & 0xFFFFFFFFu), (uint32_t)(scale_ptrs_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),          (uint32_t)(y_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu), (uint32_t)(router_idx_va >> 32),
        D, pre_scale, x_stride_elems
    };
    if (barrier) {
        pm4_dispatch_kernel_vmem(ib, k, D / 128u, IK2_TOP_K, 1, 32, 1, 1, ud, 11);
    } else {
        pm4_dispatch_kernel_nobarrier(ib, k, D / 128u, IK2_TOP_K, 1, 32, 1, 1, ud, 11);
    }
}

static void emit_exl3_trellis_top8(pm4_ib_t *ib, const gfx_kernel_t *k,
                                   uint64_t expert_ptrs_va, uint64_t router_idx_va,
                                   uint64_t x_rot_va, uint64_t y_pre_va,
                                   uint32_t K_dim, uint32_t N_dim,
                                   uint32_t k_bits, uint32_t x_stride_elems,
                                   bool block128, bool barrier) {
    uint32_t K_tiles = K_dim / 16u;
    uint32_t N_tiles = N_dim / 16u;
    uint32_t ud[12] = {
        (uint32_t)(expert_ptrs_va & 0xFFFFFFFFu), (uint32_t)(expert_ptrs_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu),  (uint32_t)(router_idx_va >> 32),
        (uint32_t)(x_rot_va & 0xFFFFFFFFu),       (uint32_t)(x_rot_va >> 32),
        (uint32_t)(y_pre_va & 0xFFFFFFFFu),       (uint32_t)(y_pre_va >> 32),
        K_tiles, N_tiles, k_bits, x_stride_elems
    };
    uint32_t gx = block128 ? ((N_tiles + 3u) / 4u) : N_tiles;
    uint32_t bx = block128 ? 128u : 32u;
    if (barrier) {
        pm4_dispatch_kernel_vmem(ib, k, gx, IK2_TOP_K, 1, bx, 1, 1, ud, 12);
    } else {
        pm4_dispatch_kernel_nobarrier(ib, k, gx, IK2_TOP_K, 1, bx, 1, 1, ud, 12);
    }
}

static void emit_hadamard128_ind(pm4_ib_t *ib, const gfx_kernel_t *k,
                                 uint64_t x_va, uint64_t scale_ptrs_va, uint64_t y_va,
                                 uint64_t router_idx_va, uint32_t D,
                                 uint32_t pre_scale, uint32_t slot) {
    uint32_t ud[11] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),          (uint32_t)(x_va >> 32),
        (uint32_t)(scale_ptrs_va & 0xFFFFFFFFu), (uint32_t)(scale_ptrs_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),          (uint32_t)(y_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu), (uint32_t)(router_idx_va >> 32),
        D, pre_scale, slot
    };
    pm4_dispatch_kernel_vmem(ib, k, D / 128u, 1, 1, 32, 1, 1, ud, 11);
}

static void emit_exl3_trellis_ind(pm4_ib_t *ib, const gfx_kernel_t *k,
                                  uint64_t expert_ptrs_va, uint64_t router_idx_va,
                                  uint64_t x_rot_va, uint64_t y_pre_va,
                                  uint32_t K_dim, uint32_t N_dim,
                                  uint32_t k_bits, uint32_t slot) {
    uint32_t K_tiles = K_dim / 16u;
    uint32_t N_tiles = N_dim / 16u;
    uint32_t ud[12] = {
        (uint32_t)(expert_ptrs_va & 0xFFFFFFFFu), (uint32_t)(expert_ptrs_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu),  (uint32_t)(router_idx_va >> 32),
        (uint32_t)(x_rot_va & 0xFFFFFFFFu),       (uint32_t)(x_rot_va >> 32),
        (uint32_t)(y_pre_va & 0xFFFFFFFFu),       (uint32_t)(y_pre_va >> 32),
        K_tiles, N_tiles, k_bits, slot
    };
    pm4_dispatch_kernel_vmem(ib, k, N_tiles, 1, 1, 32, 1, 1, ud, 12);
}

static void emit_exl3_v3(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint64_t w_va, uint64_t suh_va, uint64_t svh_va,
                         uint64_t lut_va, uint64_t x_va, uint64_t y_va,
                         uint32_t K_dim, uint32_t N_dim,
                         uint32_t k_bits, uint32_t mcg_mult) {
    uint32_t n_tiles = (N_dim + 15u) / 16u;
    uint32_t ud[16] = {
        (uint32_t)(w_va & 0xFFFFFFFFu),   (uint32_t)(w_va >> 32),
        (uint32_t)(suh_va & 0xFFFFFFFFu), (uint32_t)(suh_va >> 32),
        (uint32_t)(svh_va & 0xFFFFFFFFu), (uint32_t)(svh_va >> 32),
        (uint32_t)(lut_va & 0xFFFFFFFFu), (uint32_t)(lut_va >> 32),
        (uint32_t)(x_va & 0xFFFFFFFFu),   (uint32_t)(x_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),   (uint32_t)(y_va >> 32),
        K_dim / 16u, n_tiles, k_bits, mcg_mult
    };
    pm4_dispatch_kernel_vmem(ib, k, n_tiles, 1, 1, 32, 1, 1, ud, 16);
}

static void emit_rmsnorm_bf16w(pm4_ib_t *ib, const gfx_kernel_t *k,
                               uint64_t x_va, uint64_t w_va, uint64_t y_va,
                               uint32_t D, uint32_t out_f32) {
    uint32_t ud[9] = {
        (uint32_t)(x_va & 0xFFFFFFFFu), (uint32_t)(x_va >> 32),
        (uint32_t)(w_va & 0xFFFFFFFFu), (uint32_t)(w_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu), (uint32_t)(y_va >> 32),
        D, IK2_RMS_EPS_BITS, out_f32
    };
    pm4_dispatch_kernel_vmem(ib, k, 1, 1, 1, 32, 1, 1, ud, 9);
}

static void emit_hadamard128(pm4_ib_t *ib, const gfx_kernel_t *k,
                             uint64_t x_va, uint64_t scale_va, uint64_t y_va,
                             uint32_t D, uint32_t pre_scale) {
    uint32_t ud[8] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(scale_va & 0xFFFFFFFFu), (uint32_t)(scale_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),     (uint32_t)(y_va >> 32),
        D, pre_scale
    };
    pm4_dispatch_kernel_vmem(ib, k, D / 128u, 1, 1, 32, 1, 1, ud, 8);
}

static void emit_exl3_trellis(pm4_ib_t *ib, const gfx_kernel_t *k,
                              uint64_t trellis_va, uint64_t x_rot_va, uint64_t y_pre_va,
                              uint32_t K_dim, uint32_t N_dim, uint32_t k_bits) {
    uint32_t K_tiles = K_dim / 16u;
    uint32_t N_tiles = N_dim / 16u;
    uint32_t ud[9] = {
        (uint32_t)(trellis_va & 0xFFFFFFFFu), (uint32_t)(trellis_va >> 32),
        (uint32_t)(x_rot_va & 0xFFFFFFFFu),   (uint32_t)(x_rot_va >> 32),
        (uint32_t)(y_pre_va & 0xFFFFFFFFu),   (uint32_t)(y_pre_va >> 32),
        K_tiles, N_tiles, k_bits
    };
    pm4_dispatch_kernel_vmem(ib, k, N_tiles, 1, 1, 32, 1, 1, ud, 9);
}

int ik2_emit_embed(pm4_ib_t *ib, const ik2_kernels_t *k,
                   const ik2_runtime_t *rt, uint32_t token_id) {
    if (token_id >= rt->vocab_size && rt->vocab_size > 0) {
        token_id = 0;
    }

    /* 1. EXL3 K=4 embedding row lookup -> x_act_va (FP32[2304]) */
    uint32_t ud_emb[8] = {
        (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
        (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),         (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM / 16u, token_id
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup,
                        IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);

    /* 2. Column-side 128-pt WHT + embed.svh scale (in-place) */
    emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                     rt->x_act_va, rt->embed_svh_va, rt->x_act_va,
                     IK2_HIDDEN_DIM, 0u);

    /* 3. Optional embed_norm (BF16[2304] -> FP32[2304] in-place) */
    if (rt->embed_norm_va) {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, rt->embed_norm_va, rt->x_act_va,
                           IK2_HIDDEN_DIM, 1u);
    }

    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_layer_pre_moe_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      const ik2_runtime_t *rt, uint32_t vlayer, uint32_t seq_pos,
                                      ik2_retained_m1_ib_t *rec) {
    uint32_t pl = 0, pass = 0;
    ik2_virt_to_phys(vlayer, &pl, &pass);
    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    const ik2_virt_state_t *vs = &rt->virt_state[vlayer];
    uint32_t seq_len = seq_pos + 1u;

    /* Stage 1 Full Exact Inkling-2-Mini Aux Path (AttnRes + Controllers + SConv4 + RelBias + Dynamic Sinks) */
    bool use_aux = (k->k_l2_clip_logscale_m.code_bo.bo_handle != NULL &&
                    k->k_flash_attn_swa_gqa_rel.code_bo.bo_handle != NULL &&
                    rt->attn_res_output_q_va != 0 && rt->attn_rel_extra_cpu != NULL);
    if (use_aux) {
        const size_t h_bytes = (size_t)IK2_HIDDEN_DIM * sizeof(float);
        uint32_t B_pre  = (pl == 0u) ? 0u : ((pl - 1u) / 6u + 1u);
        uint32_t B_post = pl / 6u + 1u;

        /* 0. Loop pass restart for passes 2 & 3 (vl=18, 30 -> pl=6, pass>0) */
        if (pass > 0u && pl == IK2_LOOP_START && rt->pre_loop_blocks_va) {
            emit_gpu_copy_f32_ex(ib, k, rt->pre_loop_blocks_va, rt->attn_res_blocks_va, IK2_HIDDEN_DIM, false);
            emit_gpu_copy_f32_ex(ib, k, rt->pre_loop_blocks_va + h_bytes, rt->x_act_va, IK2_HIDDEN_DIM, true);
        }

        /* 1. Pre-Attention AttnRes */
        uint64_t h_q_va = rt->x_act_va;
        uint64_t h_k_va = rt->x_act_va;
        uint64_t h_v_va = rt->x_act_va;
        if (pl >= 1u && rt->attn_res_attn_q_va[pl - 1u]) {
            uint32_t Q_ar = lw->is_full_attn ? 3u : 1u;
            emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                                rt->attn_res_attn_q_va[pl - 1u], rt->attn_res_mix_out_va,
                                B_pre, Q_ar, IK2_HIDDEN_DIM, 1u);
            h_q_va = rt->attn_res_mix_out_va;
            h_k_va = lw->is_full_attn ? (rt->attn_res_mix_out_va + h_bytes) : h_q_va;
            h_v_va = lw->is_full_attn ? (rt->attn_res_mix_out_va + 2u * h_bytes) : h_q_va;
        }
        if (rt->dflash_taps_va) {
            int tap = (vlayer == 5u) ? 0 : ((vlayer == 23u) ? 1 : ((vlayer == 41u) ? 2 : -1));
            if (tap >= 0) {
                emit_gpu_copy_f32(ib, k, h_q_va, rt->dflash_taps_va + (uint64_t)tap * h_bytes, IK2_HIDDEN_DIM);
            }
        }

        /* 1b. Cross-pass MessageGate for core layers on passes 2 & 3 (zero-copy fused 3-way parallel!) */
        if (pass > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
            rt->prev_pass_blocks_va && rt->cross_pass_q_va && lw->ctrl_down_va[0]) {
            uint32_t ci = pl - IK2_LOOP_START;
            uint64_t prev_partial_va = rt->prev_pass_blocks_va + 2u * h_bytes;
            if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[1] && lw->ctrl_down_va[2] && rt->x_rot_va != 0ull) {
                uint64_t msg_q  = rt->x_rot_va;
                uint64_t msg_kv = rt->x_rot_va + h_bytes; /* contiguous [msg_k, msg_v] */
                if (k->k_attn_res_mix_1wg_m.code_bo.bo_handle) {
                    emit_attn_res_mix_1wg_ex(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                             rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                             msg_q, 2u, 1u, IK2_HIDDEN_DIM, 1u, false);
                    emit_attn_res_mix_1wg_ex(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                             rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                             msg_kv, 2u, 2u, IK2_HIDDEN_DIM, 1u, true);
                } else {
                    emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                        rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                        msg_q, 2u, 1u, IK2_HIDDEN_DIM, 1u);
                    emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                        rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                        msg_kv, 2u, 2u, IK2_HIDDEN_DIM, 1u);
                }
                uint64_t h_in[3]  = { h_q_va, h_k_va, h_v_va };
                uint64_t msgs[3]  = { msg_q, msg_kv, msg_kv + h_bytes };
                uint64_t h_out[3] = {
                    lw->is_full_attn ? h_q_va : rt->ctrl_tmp_va,
                    rt->attn_res_mix_out_va + h_bytes,
                    rt->attn_res_mix_out_va + 2u * h_bytes
                };
                emit_message_gate_r64_3way(ib, k, rt, h_in, msgs, lw, h_out, IK2_HIDDEN_DIM, 1u);
                h_q_va = h_out[0];
                h_k_va = h_out[1];
                h_v_va = h_out[2];
            } else {
                if (!lw->is_full_attn) {
                    emit_gpu_copy_f32_ex(ib, k, h_q_va, rt->attn_res_mix_out_va + h_bytes, IK2_HIDDEN_DIM, false);
                    emit_gpu_copy_f32_ex(ib, k, h_q_va, rt->attn_res_mix_out_va + 2u * h_bytes, IK2_HIDDEN_DIM, true);
                    h_k_va = rt->attn_res_mix_out_va + h_bytes;
                    h_v_va = rt->attn_res_mix_out_va + 2u * h_bytes;
                }
                emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                    rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                    rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, 1u);
                emit_message_gate_r64_m(ib, k, rt, h_q_va, rt->ctrl_tmp_va,
                                        lw->ctrl_down_va[0], lw->ctrl_forget_va[0], lw->ctrl_gain_va[0],
                                        h_q_va, IK2_HIDDEN_DIM, 1u);
                if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[1]) {
                    emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                        rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                        rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, 1u);
                    emit_message_gate_r64_m(ib, k, rt, h_k_va, rt->ctrl_tmp_va,
                                            lw->ctrl_down_va[1], lw->ctrl_forget_va[1], lw->ctrl_gain_va[1],
                                            h_k_va, IK2_HIDDEN_DIM, 1u);
                }
                if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[2]) {
                    emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                        rt->cross_pass_kv_q_va + (uint64_t)(2u * ci + 1u) * h_bytes,
                                        rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, 1u);
                    emit_message_gate_r64_m(ib, k, rt, h_v_va, rt->ctrl_tmp_va,
                                            lw->ctrl_down_va[2], lw->ctrl_forget_va[2], lw->ctrl_gain_va[2],
                                            h_v_va, IK2_HIDDEN_DIM, 1u);
                }
            }
        }

        /* 2. Input RMSNorms + 48-Layer Fused Q/Gate/R/Sink/K/V projections (multi-slot x_f16 in x_rot_va!) */
        uint64_t q_norm_va = lw->is_full_attn ? lw->q_input_norm_va : lw->attn_norm_va;
        uint64_t k_norm_va = lw->is_full_attn ? lw->k_input_norm_va : lw->attn_norm_va;
        uint64_t v_norm_va = lw->is_full_attn ? lw->v_input_norm_va : lw->attn_norm_va;
        bool shared_kv = (h_k_va == h_q_va && h_v_va == h_q_va && !lw->is_full_attn);
        bool has_k_dyn = (lw->is_full_attn && lw->k_sconv_proj_va && lw->k_sconv_w_va);
        bool has_v_dyn = (lw->is_full_attn && lw->v_sconv_proj_va && lw->v_sconv_w_va);
        bool has_qkvg_k = (k->k_block_fp8_qkvg_fused_4row_m.code_bo.bo_handle != NULL ||
                           k->k_block_fp8_qkvg_fused_m.code_bo.bo_handle != NULL);
        bool use_qkvg_multi = (!shared_kv && has_qkvg_k && rt->qkvg_desc_cpu != NULL &&
                               rt->x_rot_va != 0ull && k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle != NULL);
        bool has_dual_sconv = (rt->sconv_dual_desc_cpu != NULL && rt->sconv_dual_desc_va != 0ull &&
                               k->k_sconv4_kv_dual_fp8_append_m.code_bo.bo_handle != NULL);
        bool fuse_dyn_kv = (rt->fused_sconv_kv && use_qkvg_multi && has_k_dyn && has_v_dyn &&
                            (has_dual_sconv || k->k_sconv4_dynamic_kv_fp8_append_m.code_bo.bo_handle != NULL));
        bool fuse_stat_kv = (rt->fused_sconv_kv && !lw->is_full_attn && lw->k_sconv_w_va && lw->v_sconv_w_va &&
                             (has_dual_sconv || k->k_sconv4_static_kv_fp8_append_m.code_bo.bo_handle != NULL));
        uint64_t m1_dyn_w_k = 0ull, m1_dyn_w_v = 0ull;
        if (use_qkvg_multi) {
            const uint64_t f16_s = (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
            uint64_t x_qkv_f16 = rt->x_rot_va;              /* slots 0, 1, 2 at +0, +4608, +9216 */
            uint64_t x_q_f32   = rt->x_norm_f32_va;
            uint64_t x_k_f32   = x_qkv_f16 + 3u * f16_s;    /* 9216 B */
            uint64_t x_v_f32   = x_k_f32 + h_bytes;         /* 9216 B */
            uint64_t dyn_w_k   = rt->dyn_sconv_w_va;
            uint64_t dyn_w_v   = x_v_f32 + h_bytes;         /* 128 B */
            m1_dyn_w_k = dyn_w_k;
            m1_dyn_w_v = dyn_w_v;
            emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_q_va, q_norm_va, 0ull, x_q_f32, x_qkv_f16, IK2_HIDDEN_DIM, 1u, 2u, false);
            emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_k_va, k_norm_va, 0ull, has_k_dyn ? x_k_f32 : 0ull, x_qkv_f16 + f16_s, IK2_HIDDEN_DIM, 1u, 2u, false);
            emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_v_va, v_norm_va, 0ull, has_v_dyn ? x_v_f32 : 0ull, x_qkv_f16 + 2u * f16_s, IK2_HIDDEN_DIM, 1u, 2u, true);

            emit_qkvg_fused_m_ex(ib, k, rt, lw, vlayer, x_qkv_f16, rt->k_buf_va, rt->v_buf_va, 1u, true, false);
            if (lw->wr_fp8_va) {
                if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                    emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, x_qkv_f16, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, 1u, lw->wr_nv_gs_bits, false);
                } else {
                    emit_block_fp8_fast_ex(ib, k, lw->wr_fp8_va, lw->wr_scale_va, x_qkv_f16, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, false);
                }
            }
            if (lw->attn_sink_proj_va) {
                uint32_t ud_skp[11] = {
                    (uint32_t)(lw->attn_sink_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->attn_sink_proj_va >> 32),
                    (uint32_t)(x_q_f32 & 0xFFFFFFFFu),               (uint32_t)(x_q_f32 >> 32),
                    0u, 0u,
                    (uint32_t)(rt->sink_logits_va & 0xFFFFFFFFu),    (uint32_t)(rt->sink_logits_va >> 32),
                    IK2_HIDDEN_DIM, IK2_Q_HEADS, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_skp, 11);
            }
            if (has_k_dyn) {
                uint32_t ud_kp[11] = {
                    (uint32_t)(lw->k_sconv_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->k_sconv_proj_va >> 32),
                    (uint32_t)(x_k_f32 & 0xFFFFFFFFu),             (uint32_t)(x_k_f32 >> 32),
                    0u, 0u,
                    (uint32_t)(dyn_w_k & 0xFFFFFFFFu),             (uint32_t)(dyn_w_k >> 32),
                    IK2_HIDDEN_DIM, 32u, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, 32u, 1, 1, 32, 1, 1, ud_kp, 11);
            }
            if (has_v_dyn) {
                uint32_t ud_vp[11] = {
                    (uint32_t)(lw->v_sconv_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->v_sconv_proj_va >> 32),
                    (uint32_t)(x_v_f32 & 0xFFFFFFFFu),             (uint32_t)(x_v_f32 >> 32),
                    0u, 0u,
                    (uint32_t)(dyn_w_v & 0xFFFFFFFFu),             (uint32_t)(dyn_w_v >> 32),
                    IK2_HIDDEN_DIM, 32u, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, 32u, 1, 1, 32, 1, 1, ud_vp, 11);
            }
            pm4_cs_partial_flush_and_acquire(ib);
            if (!fuse_dyn_kv) {
                if (has_k_dyn) {
                    emit_sconv4_dynamic_kv_m_ex(ib, k, rt->k_buf_va, lw->k_sconv_w_va, dyn_w_k,
                                                vs->k_sconv_state_va, rt->k_buf_va, 1024u, 1u, !has_v_dyn);
                }
                if (has_v_dyn) {
                    emit_sconv4_dynamic_kv_m_ex(ib, k, rt->v_buf_va, lw->v_sconv_w_va, dyn_w_v,
                                                vs->v_sconv_state_va, rt->v_buf_va, 1024u, 1u, true);
                }
            }
        } else {
            emit_rmsnorm_bf16w_dual_m(ib, k, h_q_va, q_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, 1u);

            bool use_qkvg_fused = (shared_kv && has_qkvg_k && rt->qkvg_desc_cpu != NULL);
            if (use_qkvg_fused) {
                emit_qkvg_fused_m(ib, k, rt, lw, vlayer, rt->x_norm_f16_va,
                                  rt->k_buf_va, rt->v_buf_va, 1u, false);
            } else if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_gs(ib, k, lw->wq_fp8_va, lw->wq_nv_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, 1u, lw->qkvg_nv_gs_bits, false);
                emit_nvfp4_dense_m_gs(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_nv_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, 1u, lw->qkvg_nv_gs_bits, false);
            } else {
                emit_block_fp8_fast_ex(ib, k, lw->wq_fp8_va, lw->wq_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, false);
                emit_block_fp8_fast_ex(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, false);
            }
            if (lw->wr_fp8_va) {
                if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                    emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, 1u, lw->wr_nv_gs_bits, false);
                } else {
                    emit_block_fp8_fast_ex(ib, k, lw->wr_fp8_va, lw->wr_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, false);
                }
            }
            if (lw->attn_sink_proj_va) {
                uint32_t ud_skp[11] = {
                    (uint32_t)(lw->attn_sink_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->attn_sink_proj_va >> 32),
                    (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_norm_f32_va >> 32),
                    0u, 0u,
                    (uint32_t)(rt->sink_logits_va & 0xFFFFFFFFu),    (uint32_t)(rt->sink_logits_va >> 32),
                    IK2_HIDDEN_DIM, IK2_Q_HEADS, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_skp, 11);
            }
            if (use_qkvg_fused) {
                pm4_cs_partial_flush_and_acquire(ib);
            } else {
                if (!shared_kv) pm4_cs_partial_flush_and_acquire(ib);

                /* K projection + SConv4 (static local / dynamic global) */
                if (!shared_kv) {
                    emit_rmsnorm_bf16w_dual_m(ib, k, h_k_va, k_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, 1u);
                }
                if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                    emit_nvfp4_dense_m_gs(ib, k, lw->wk_fp8_va, lw->wk_nv_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, 1u, lw->qkvg_nv_gs_bits, !shared_kv);
                } else {
                    emit_block_fp8_fast_ex(ib, k, lw->wk_fp8_va, lw->wk_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, !shared_kv);
                }
                if (has_k_dyn) {
                    uint32_t ud_kp[11] = {
                        (uint32_t)(lw->k_sconv_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->k_sconv_proj_va >> 32),
                        (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_norm_f32_va >> 32),
                        0u, 0u,
                        (uint32_t)(rt->dyn_sconv_w_va & 0xFFFFFFFFu),  (uint32_t)(rt->dyn_sconv_w_va >> 32),
                        IK2_HIDDEN_DIM, 32u, 0u
                    };
                    pm4_dispatch_kernel(ib, &k->k_bf16_gemv_f32, 32u, 1, 1, 32, 1, 1, ud_kp, 11);
                    emit_sconv4_dynamic_kv_m(ib, k, rt->k_buf_va, lw->k_sconv_w_va, rt->dyn_sconv_w_va,
                                             vs->k_sconv_state_va, rt->k_buf_va, 1024u, 1u);
                }

                /* V projection + SConv4 (static local / dynamic global) */
                if (!shared_kv) {
                    emit_rmsnorm_bf16w_dual_m(ib, k, h_v_va, v_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, 1u);
                }
                if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                    emit_nvfp4_dense_m_gs(ib, k, lw->wv_fp8_va, lw->wv_nv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, 1u, lw->qkvg_nv_gs_bits, true);
                } else {
                    emit_block_fp8_fast_ex(ib, k, lw->wv_fp8_va, lw->wv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, true);
                }
                if (has_v_dyn) {
                    uint32_t ud_vp[11] = {
                        (uint32_t)(lw->v_sconv_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->v_sconv_proj_va >> 32),
                        (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_norm_f32_va >> 32),
                        0u, 0u,
                        (uint32_t)(rt->dyn_sconv_w_va & 0xFFFFFFFFu),  (uint32_t)(rt->dyn_sconv_w_va >> 32),
                        IK2_HIDDEN_DIM, 32u, 0u
                    };
                    pm4_dispatch_kernel(ib, &k->k_bf16_gemv_f32, 32u, 1, 1, 32, 1, 1, ud_vp, 11);
                    emit_sconv4_dynamic_kv_m(ib, k, rt->v_buf_va, lw->v_sconv_w_va, rt->dyn_sconv_w_va,
                                             vs->v_sconv_state_va, rt->v_buf_va, 1024u, 1u);
                }
            }
        }
        if (!lw->is_full_attn && lw->k_sconv_w_va && lw->v_sconv_w_va && !fuse_stat_kv) {
            emit_sconv4_static_m_ex(ib, k, rt->k_buf_va, lw->k_sconv_w_va, vs->k_sconv_state_va, rt->k_buf_va, 1024u, 1u, false);
            emit_sconv4_static_m_ex(ib, k, rt->v_buf_va, lw->v_sconv_w_va, vs->v_sconv_state_va, rt->v_buf_va, 1024u, 1u, true);
        }

        /* 3+4. L2Clip + LogScale + V-RMSNorm + RelBias + FP8 KV Append (fused!) */
        uint32_t full_flag = lw->is_full_attn ? 4u : 0u;
        uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
        uint32_t kv_pos = lw->is_full_attn ? seq_pos : (seq_pos % kv_cap);
        uint32_t logical_seq_len = seq_len;
        if (lw->is_full_attn && logical_seq_len > kv_cap) logical_seq_len = kv_cap;
        bool use_fused_sconv_kv_here = (fuse_dyn_kv || fuse_stat_kv);
        bool use_fused_kv = (!use_fused_sconv_kv_here && k->k_l2clip_kv_append_fp8_m.code_bo.bo_handle != NULL);

        emit_l2_clip_logscale_m_ex(ib, k, rt->q_buf_va, lw->q_l2_clip_scale_va, rt->q_buf_va,
                                   128u, IK2_Q_HEADS, IK2_QK_CLIP_BITS, seq_pos, 1u,
                                   (lw->q_l2_clip_scale_va ? 1u : 0u) | full_flag, false);
        if (rec) rec->off_q_l2_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 9u;
        if (!use_fused_kv && !use_fused_sconv_kv_here) {
            emit_l2_clip_logscale_m_ex(ib, k, rt->k_buf_va, 0ull, rt->k_buf_va,
                                       128u, IK2_KV_HEADS, IK2_QK_CLIP_BITS, seq_pos, 1u, 0u, false);
            emit_l2_clip_logscale_m_ex(ib, k, rt->v_buf_va, 0ull, rt->v_buf_va,
                                       128u, IK2_KV_HEADS, 0u, seq_pos, 1u, 2u, !(lw->wr_fp8_va && lw->rel_logits_proj_va));
        }
        if (lw->wr_fp8_va && lw->rel_logits_proj_va) {
            uint32_t rel_len = (seq_len < 1024u) ? seq_len : 1024u;
            uint32_t rel_gy  = (rel_len + 31u) / 32u;
            if (k->k_l2clip_rel_bias_proj_m.code_bo.bo_handle) {
                uint32_t ud_rb[14] = {
                    (uint32_t)(rt->rel_q_buf_va & 0xFFFFFFFFu),         (uint32_t)(rt->rel_q_buf_va >> 32),
                    (uint32_t)(lw->rel_l2_clip_scale_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_l2_clip_scale_va >> 32),
                    (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu),   (uint32_t)(lw->rel_logits_proj_va >> 32),
                    (uint32_t)(rt->rel_bias_buf_va & 0xFFFFFFFFu),      (uint32_t)(rt->rel_bias_buf_va >> 32),
                    1u, 1024u, seq_pos, (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag, 0u, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_l2clip_rel_bias_proj_m,
                                              (IK2_Q_HEADS + 31u) / 32u, (rel_len + 127u) / 128u, 1, 128, 1, 1, ud_rb, 14);
                if (rec) {
                    rec->has_rel[vlayer]     = 1u;
                    rec->used_fused_rel      = true;
                    rec->off_rel_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
                    rec->off_rel_gy[vlayer]  = pm4_ib_last_dispatch_dw(ib) + 1u;
                }
            } else {
                emit_l2_clip_logscale_m(ib, k, rt->rel_q_buf_va, lw->rel_l2_clip_scale_va, rt->rel_q_buf_va,
                                        16u, IK2_Q_HEADS, IK2_REL_CLIP_BITS, seq_pos, 1u,
                                        (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag);
                if (rec) rec->off_rel_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 9u;
                uint32_t ud_rb[8] = {
                    (uint32_t)(rt->rel_q_buf_va & 0xFFFFFFFFu),       (uint32_t)(rt->rel_q_buf_va >> 32),
                    (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_logits_proj_va >> 32),
                    (uint32_t)(rt->rel_bias_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->rel_bias_buf_va >> 32),
                    1u, 1024u /* keep row stride = 1024; grid_y clamps active columns to rel_len */
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_rel_bias_proj_m, IK2_Q_HEADS, rel_gy, 1, 32, 1, 1, ud_rb, 8);
                if (rec) {
                    rec->has_rel[vlayer]    = 1u;
                    rec->used_fused_rel     = false;
                    rec->off_rel_gy[vlayer] = pm4_ib_last_dispatch_dw(ib) + 1u;
                }
            }
        }
        if ((fuse_dyn_kv || fuse_stat_kv) && has_dual_sconv) {
            size_t doff = (size_t)vlayer * 128u;
            ik2_sconv_dual_side_t *ds = (ik2_sconv_dual_side_t *)((uint8_t *)rt->sconv_dual_desc_cpu + doff);
            uint32_t base_f = fuse_dyn_kv ? (1u | 16u) : 0u;
            ds[0].x_ptr        = rt->k_buf_va;
            ds[0].static_w_ptr = lw->k_sconv_w_va;
            ds[0].dyn_w_ptr    = fuse_dyn_kv ? m1_dyn_w_k : 0ull;
            ds[0].state_ptr    = vs->k_sconv_state_va;
            ds[0].kv_cache_ptr = vs->k_cache_va;
            ds[0].kv_scale_ptr = vs->kv_scale_va;
            ds[0].side_flags   = base_f;
            ds[0].clip_bits    = IK2_QK_CLIP_BITS;
            ds[0].tree_parent_ptr = 0ull;
            ds[1].x_ptr        = rt->v_buf_va;
            ds[1].static_w_ptr = lw->v_sconv_w_va;
            ds[1].dyn_w_ptr    = fuse_dyn_kv ? m1_dyn_w_v : 0ull;
            ds[1].state_ptr    = vs->v_sconv_state_va;
            ds[1].kv_cache_ptr = vs->v_cache_va;
            ds[1].kv_scale_ptr = vs->kv_scale_va;
            ds[1].side_flags   = base_f | 2u;
            ds[1].clip_bits    = 1u;
            ds[1].tree_parent_ptr = 0ull;
            ik2_emit_sconv4_kv_dual_fp8_append_m(
                ib, k, rt->sconv_dual_desc_va + (uint64_t)doff,
                seq_pos, kv_cap, 1u, IK2_KV_HEADS, 0u, true);
            if (rec) {
                rec->used_fused_kv             = true;
                rec->fused_sconv_kv_vl[vlayer] = 0u;
                rec->is_full[vlayer]           = fuse_dyn_kv ? 1u : 0u;
                rec->kv_cap[vlayer]            = kv_cap;
                rec->off_kv_pos[vlayer]        = pm4_ib_last_user_data_dw(ib) + 2u;
            }
        } else if (fuse_dyn_kv) {
            ik2_emit_sconv4_dynamic_kv_fp8_append_m(
                ib, k, rt->k_buf_va, lw->k_sconv_w_va, m1_dyn_w_k, vs->k_sconv_state_va,
                vs->k_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, 1u, IK2_KV_HEADS, 1u, IK2_QK_CLIP_BITS, false);
            if (rec) rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 12u;
            ik2_emit_sconv4_dynamic_kv_fp8_append_m(
                ib, k, rt->v_buf_va, lw->v_sconv_w_va, m1_dyn_w_v, vs->v_sconv_state_va,
                vs->v_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, 1u, IK2_KV_HEADS, 1u | 2u, 1u, true);
            if (rec) {
                rec->used_fused_kv             = true;
                rec->fused_sconv_kv_vl[vlayer] = 1u;
                rec->is_full[vlayer]           = 1u;
                rec->kv_cap[vlayer]            = kv_cap;
                rec->off_kv_pos_v[vlayer]      = pm4_ib_last_user_data_dw(ib) + 12u;
            }
        } else if (fuse_stat_kv) {
            ik2_emit_sconv4_static_kv_fp8_append_m(
                ib, k, rt->k_buf_va, lw->k_sconv_w_va, vs->k_sconv_state_va,
                vs->k_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, 1u, IK2_KV_HEADS, 0u, IK2_QK_CLIP_BITS, false);
            if (rec) rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
            ik2_emit_sconv4_static_kv_fp8_append_m(
                ib, k, rt->v_buf_va, lw->v_sconv_w_va, vs->v_sconv_state_va,
                vs->v_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, 1u, IK2_KV_HEADS, 2u, 1u, true);
            if (rec) {
                rec->used_fused_kv             = true;
                rec->fused_sconv_kv_vl[vlayer] = 1u;
                rec->is_full[vlayer]           = 0u;
                rec->kv_cap[vlayer]            = kv_cap;
                rec->off_kv_pos_v[vlayer]      = pm4_ib_last_user_data_dw(ib) + 10u;
            }
        } else if (use_fused_kv) {
            uint32_t ud_fkv[15] = {
                (uint32_t)(rt->k_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->k_buf_va >> 32),
                (uint32_t)(rt->v_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->v_buf_va >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
                seq_pos, kv_cap, IK2_KV_HEADS, IK2_QK_CLIP_BITS,
                (lw->is_full_attn ? 1u : 0u) | 2u
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_l2clip_kv_append_fp8_m, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_fkv, 15);
            if (rec) {
                rec->used_fused_kv      = true;
                rec->is_full[vlayer]    = lw->is_full_attn ? 1u : 0u;
                rec->kv_cap[vlayer]     = kv_cap;
                rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
            }
        } else {
            uint32_t ud_kv[13] = {
                (uint32_t)(rt->k_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->k_buf_va >> 32),
                (uint32_t)(rt->v_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->v_buf_va >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
                kv_pos, kv_cap, IK2_KV_HEADS
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
            if (rec) {
                rec->used_fused_kv      = false;
                rec->is_full[vlayer]    = lw->is_full_attn ? 1u : 0u;
                rec->kv_cap[vlayer]     = kv_cap;
                rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
            }
        }

        uint64_t ex_va = rt->attn_rel_extra_va + (uint64_t)vlayer * 64ull;
        uint64_t rb_va = (lw->wr_fp8_va && lw->rel_logits_proj_va) ? rt->rel_bias_buf_va : 0ull;
        uint32_t aged_toks = (lw->is_full_attn && rt->aged_prefix_slabs > 0u)
                                 ? (rt->aged_prefix_slabs * GFX_SPARSE_KV_SLAB_TOKENS) : 0u;
        bool has_aged_slabs = (aged_toks > 0u && logical_seq_len > aged_toks &&
                               k->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle != NULL &&
                               k->k_flash_attn_partial_accum.code_bo.bo_handle != NULL &&
                               rt->aged_stage_k_va != 0ull);
        bool use_rel_splitk = ((rec != NULL || logical_seq_len >= 256u || has_aged_slabs) &&
                               k->k_flash_attn_swa_gqa_rel_3q_splitk.code_bo.bo_handle != NULL &&
                               k->k_flash_attn_rel_merge_splitk.code_bo.bo_handle != NULL &&
                               rt->attn_partial_out_va != 0ull && rt->attn_partial_ml_va != 0ull);
        if (use_rel_splitk) {
            const uint32_t S_splits = 16u;
            uint32_t *ex_sk = (uint32_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vlayer * 64u);
            ex_sk[0] = logical_seq_len;
            ex_sk[1] = lw->is_full_attn
                           ? (has_aged_slabs ? (logical_seq_len - aged_toks) : 0u)
                           : ik2_eff_swa_window(rt, logical_seq_len);
            ex_sk[2] = kv_cap;
            ex_sk[3] = S_splits;
            if (rec) {
                rec->is_full[vlayer] |= 2u; /* bit 1 = splitK extra layout (ex_sk[0] = seq_len) */
            }
            uint32_t ud_sk[16] = {
                (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),         (uint32_t)(vs->kv_scale_va >> 32),
                (uint32_t)(rb_va & 0xFFFFFFFFu),                   (uint32_t)(rb_va >> 32),
                (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
                (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
                (uint32_t)(ex_va & 0xFFFFFFFFu),                   (uint32_t)(ex_va >> 32)
            };
            if (k->k_flash_attn_swa_gqa_rel_3q_splitk.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_splitk, IK2_KV_HEADS, S_splits, 1, 32, 1, 1, ud_sk, 16);
            } else {
                pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_splitk, IK2_Q_HEADS, S_splits, 1, 32, 1, 1, ud_sk, 16);
            }
            if (has_aged_slabs) {
                ik2_emit_aged_3bpe_slabs_accum(ib, k, rt, vlayer, 1u, S_splits);
            }
            uint32_t ud_mg[11] = {
                (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
                (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
                (uint32_t)(rt->sink_logits_va & 0xFFFFFFFFu),      (uint32_t)(rt->sink_logits_va >> 32),
                (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),        (uint32_t)(rt->attn_gate_va >> 32),
                (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu),     (uint32_t)(rt->attn_out_f16_va >> 32),
                S_splits | 0x80000000u
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_rel_merge_splitk, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_mg, 11);
        } else {
            ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vlayer * 64u);
            ex->sink_ptr = rt->sink_logits_va;
            ex->seq_len  = logical_seq_len;
            ex->window   = lw->is_full_attn ? 0u : ik2_eff_swa_window(rt, logical_seq_len);
            ex->max_seq  = kv_cap;
            ex->M        = 1u | 0x80000000u; /* direct FP16 output -> skips cast_f32_to_f16! */
            uint32_t ud_ar[16] = {
                (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),        (uint32_t)(rt->q_buf_va >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),     (uint32_t)(vs->kv_scale_va >> 32),
                (uint32_t)(rb_va & 0xFFFFFFFFu),               (uint32_t)(rb_va >> 32),
                (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),    (uint32_t)(rt->attn_gate_va >> 32),
                (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_out_f16_va >> 32),
                (uint32_t)(ex_va & 0xFFFFFFFFu),               (uint32_t)(ex_va >> 32)
            };
            if (k->k_flash_attn_swa_gqa_rel_3q.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_ar, 16);
            } else {
                pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_ar, 16);
            }
        }

        /* 5. wo_ud (reads direct FP16 attn_out_f16_va!) + attn_sconv + AttnRes block push / residual add */
        if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
            emit_nvfp4_dense_m_gs(ib, k, lw->dense_o_fp8_va, lw->dense_o_nv_scale_va,
                                  rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM, 1u,
                                  lw->dense_o_nv_gs_bits, true);
        } else {
            emit_block_fp8_fast(ib, k, lw->dense_o_fp8_va, lw->dense_o_scale_va,
                                rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM);
        }
        if ((pl % 6u) == 0u) {
            if (lw->attn_sconv_w_va) {
                emit_sconv4_static_m(ib, k, rt->proj_tmp_va, lw->attn_sconv_w_va,
                                     vs->attn_sconv_state_va, rt->proj_tmp_va, IK2_HIDDEN_DIM, 1u);
            }
            emit_gpu_copy_f32(ib, k, rt->x_act_va, rt->attn_res_blocks_va + (uint64_t)B_pre * h_bytes, IK2_HIDDEN_DIM);
            emit_gpu_copy_f32(ib, k, rt->proj_tmp_va, rt->x_act_va, IK2_HIDDEN_DIM);
        } else if (lw->attn_sconv_w_va && k->k_sconv4_static_res_m.code_bo.bo_handle) {
            uint32_t ud_sr[10] = {
                (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu),         (uint32_t)(rt->proj_tmp_va >> 32),
                (uint32_t)(lw->attn_sconv_w_va & 0xFFFFFFFFu),     (uint32_t)(lw->attn_sconv_w_va >> 32),
                (uint32_t)(vs->attn_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(vs->attn_sconv_state_va >> 32),
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),            (uint32_t)(rt->x_act_va >> 32),
                IK2_HIDDEN_DIM, 1u
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
        } else {
            if (lw->attn_sconv_w_va) {
                emit_sconv4_static_m(ib, k, rt->proj_tmp_va, lw->attn_sconv_w_va,
                                     vs->attn_sconv_state_va, rt->proj_tmp_va, IK2_HIDDEN_DIM, 1u);
            }
            uint32_t ud_res[8] = {
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
                (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
                IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
        }

        /* 6. Pre-MLP AttnRes + Cross-Pass MessageGate + mlp_norm + Sigmoid+Bias Top-8 Router */
        uint64_t h_mlp_va = rt->x_act_va;
        if (rt->attn_res_mlp_q_va[pl]) {
            emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                                rt->attn_res_mlp_q_va[pl], rt->attn_res_mix_out_va,
                                B_post, 1u, IK2_HIDDEN_DIM, 1u);
            h_mlp_va = rt->attn_res_mix_out_va;
        }
        if (pass > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
            rt->prev_pass_blocks_va && rt->cross_pass_q_va && lw->ctrl_down_va[3]) {
            uint32_t ci = pl - IK2_LOOP_START;
            uint64_t prev_partial_va = rt->prev_pass_blocks_va + 2u * h_bytes;
            emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                rt->cross_pass_q_va + (uint64_t)(2u * ci + 1u) * h_bytes,
                                rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, 1u);
            emit_message_gate_r64_m(ib, k, rt, h_mlp_va, rt->ctrl_tmp_va,
                                    lw->ctrl_down_va[3], lw->ctrl_forget_va[3], lw->ctrl_gain_va[3],
                                    h_mlp_va, IK2_HIDDEN_DIM, 1u);
        }
        if (ik2_use_shared_gu_suh(k, rt, lw)) {
            /* Fused mlp_norm + 1x shared gate_suh & up_suh WHT128 -> FP16[2, 2304] in x_rot_va! */
            emit_rmsnorm_bf16w_h128_m(ib, k, h_mlp_va, lw->mlp_norm_va, lw->shared_gu_suh_va,
                                      rt->x_norm_f32_va, rt->x_rot_va, IK2_HIDDEN_DIM, 1u, 12u);
        } else {
            emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, h_mlp_va, lw->mlp_norm_va, rt->x_norm_f32_va, IK2_HIDDEN_DIM, 1u);
        }

        uint32_t rtr_k_eff = (rt->turbo_topk >= 1u && rt->turbo_topk < IK2_TOP_K) ? rt->turbo_topk : 0u;
        uint32_t rtr_cfg   = ((rt->expert_top_p_u8 & 0xFFu) << 20) | ((rtr_k_eff & 0xFu) << 16);
        if (k->k_moe_router_fused_bf16_top8.code_bo.bo_handle && rt->router_counter_va) {
            /* Task 3B: Fused BF16 GEMV + Top-8 Sigmoid+Bias Router (-48 full-chip PM4 barriers/tok!) */
            uint32_t ud_frt[16] = {
                (uint32_t)(lw->router_w_va & 0xFFFFFFFFu),       (uint32_t)(lw->router_w_va >> 32),
                (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_norm_f32_va >> 32),
                (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu),    (uint32_t)(lw->router_bias_va >> 32),
                (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu),  (uint32_t)(rt->router_logits_va >> 32),
                (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),     (uint32_t)(rt->router_idx_va >> 32),
                (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),       (uint32_t)(rt->router_w_va >> 32),
                (uint32_t)(rt->router_counter_va & 0xFFFFFFFFu), (uint32_t)(rt->router_counter_va >> 32),
                IK2_ROUTE_SCALE_BITS, rtr_cfg | (IK2_HIDDEN_DIM & 0xFFFFu)
            };
            pm4_dispatch_kernel(ib, &k->k_moe_router_fused_bf16_top8, 64u, 1, 1, 32, 1, 1, ud_frt, 16);
        } else {
            uint32_t ud_rgemv[11] = {
                (uint32_t)(lw->router_w_va & 0xFFFFFFFFu),      (uint32_t)(lw->router_w_va >> 32),
                (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f32_va >> 32),
                0u, 0u,
                (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
                IK2_HIDDEN_DIM, IK2_NUM_EXPERTS, 0u /* bias applied AFTER sigmoid inside router! */
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_bf16_gemv_f32, IK2_NUM_EXPERTS, 1, 1, 32, 1, 1, ud_rgemv, 11);

            uint32_t ud_rt[10] = {
                (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
                (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu),   (uint32_t)(lw->router_bias_va >> 32),
                (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
                (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32),
                IK2_ROUTE_SCALE_BITS, rtr_cfg | 1u
            };
            pm4_dispatch_kernel(ib, &k->k_moe_router_top8_sigmoid_bias, 1, 1, 1, 32, 1, 1, ud_rt, 10);
        }
        return ib->overflow ? -ENOSPC : 0;
    }
    (void)pass;

    /* 1. Pre-attention RMSNorm + Q/K/V/gate_attn Block-FP8 projections */
    uint64_t q_norm_va = lw->is_full_attn ? lw->q_input_norm_va : lw->attn_norm_va;
    if (q_norm_va) {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, q_norm_va, rt->x_norm_f16_va,
                           IK2_HIDDEN_DIM, 0u);
    } else {
        uint32_t ud_c[5] = {
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),      (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->x_norm_f16_va >> 32),
            IK2_HIDDEN_DIM
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16,
                            (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_c, 5);
    }

    /* Q [3072, 2304], gate_attn [3072, 2304], K [1024, 2304], V [1024, 2304]
     * On local layers all 4 share x_norm_f16_va -> overlap with nobarrier + 1 trailing barrier! */
    bool shared_qkv_norm = (!lw->is_full_attn) || (!lw->k_input_norm_va && !lw->v_input_norm_va);
    emit_block_fp8_fast_ex(ib, k,
                           lw->wq_fp8_va, lw->wq_scale_va,
                           rt->x_norm_f16_va, rt->q_buf_va,
                           IK2_HIDDEN_DIM, 3072u, false);
    emit_block_fp8_fast_ex(ib, k,
                           lw->gate_attn_fp8_va, lw->gate_attn_scale_va,
                           rt->x_norm_f16_va, rt->attn_gate_va,
                           IK2_HIDDEN_DIM, 3072u, !shared_qkv_norm);

    if (lw->is_full_attn && lw->k_input_norm_va) {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, lw->k_input_norm_va, rt->x_norm_f16_va,
                           IK2_HIDDEN_DIM, 0u);
    }
    emit_block_fp8_fast_ex(ib, k,
                           lw->wk_fp8_va, lw->wk_scale_va,
                           rt->x_norm_f16_va, rt->k_buf_va,
                           IK2_HIDDEN_DIM, 1024u, !shared_qkv_norm);

    if (lw->is_full_attn && lw->v_input_norm_va) {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, lw->v_input_norm_va, rt->x_norm_f16_va,
                           IK2_HIDDEN_DIM, 0u);
    }
    emit_block_fp8_fast_ex(ib, k,
                           lw->wv_fp8_va, lw->wv_scale_va,
                           rt->x_norm_f16_va, rt->v_buf_va,
                           IK2_HIDDEN_DIM, 1024u, true);

    /* 2. Quantize & append K, V into FP8 KV cache (ring-buffered at 1024 for SWA, full for global) */
    uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
    uint32_t kv_pos = lw->is_full_attn ? seq_pos : (seq_pos % kv_cap);
    uint32_t eff_seq_len = lw->is_full_attn ? seq_len : ((seq_len < kv_cap) ? seq_len : kv_cap);

    uint32_t ud_kv[13] = {
        (uint32_t)(rt->k_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->k_buf_va >> 32),
        (uint32_t)(rt->v_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->v_buf_va >> 32),
        (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
        (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
        (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
        kv_pos, kv_cap, IK2_KV_HEADS
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8,
                        IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);

    /* 3. Fused GQA Flash-Attention (use 8-wave split-K kernel when eff_seq_len >= 64) */
    uint32_t ud_attn[16] = {
        (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),     (uint32_t)(rt->q_buf_va >> 32),
        (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),   (uint32_t)(vs->k_cache_va >> 32),
        (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),   (uint32_t)(vs->v_cache_va >> 32),
        (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),  (uint32_t)(vs->kv_scale_va >> 32),
        (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_out_va >> 32),
        (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_gate_va >> 32),
        eff_seq_len, lw->is_full_attn ? 0u : IK2_SWA_WINDOW,
        lw->sink_logit_bits, kv_cap
    };
    if (lw->is_full_attn && eff_seq_len >= 1024u &&
        k->k_flash_attn_swa_gqa_3q_splitk.code_bo.bo_handle &&
        k->k_flash_attn_merge_splitk.code_bo.bo_handle &&
        rt->attn_partial_out_va != 0 && rt->attn_partial_ml_va != 0) {
        const uint32_t S_splits = 8u;
        uint32_t ud_sk[16] = {
            (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),         (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            eff_seq_len, 0u, lw->sink_logit_bits,
            (S_splits << 24) | (kv_cap & 0x00FFFFFFu)
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_splitk,
                            IK2_KV_HEADS, S_splits, 1, 256, 1, 1, ud_sk, 16);

        uint32_t ud_mg[9] = {
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),        (uint32_t)(rt->attn_gate_va >> 32),
            (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),         (uint32_t)(rt->attn_out_va >> 32),
            S_splits
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_merge_splitk,
                            IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_mg, 9);
    } else if (eff_seq_len >= 64u && k->k_flash_attn_swa_gqa_3q.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q,
                            IK2_KV_HEADS, 1, 1, 256, 1, 1, ud_attn, 16);
    } else if (eff_seq_len >= 64u && k->k_flash_attn_swa_gqa_splitk.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_splitk,
                            IK2_Q_HEADS, 1, 1, 256, 1, 1, ud_attn, 16);
    } else {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa,
                            IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_attn, 16);
    }

    /* 4. Cast attn_out FP32[3072] -> FP16[3072] -> Block-FP8 wo_ud -> residual add */
    uint32_t ud_cast[5] = {
        (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),     (uint32_t)(rt->attn_out_va >> 32),
        (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_out_f16_va >> 32),
        3072u
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16,
                        (3072u + 31u) / 32u, 1, 1, 32, 1, 1, ud_cast, 5);

    emit_block_fp8_fast(ib, k,
                        lw->dense_o_fp8_va, lw->dense_o_scale_va,
                        rt->attn_out_f16_va, rt->proj_tmp_va,
                        3072u, IK2_HIDDEN_DIM);

    uint32_t ud_res[8] = {
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
        (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32,
                        (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);

    /* 5. Pre-MLP RMSNorm (BF16[2304] -> FP32[2304] in x_norm_f32_va, + fused dual H128 if shared suh) */
    if (ik2_use_shared_gu_suh(k, rt, lw)) {
        emit_rmsnorm_bf16w_h128_m(ib, k, rt->x_act_va, lw->mlp_norm_va, lw->shared_gu_suh_va,
                                  rt->x_norm_f32_va, rt->x_rot_va, IK2_HIDDEN_DIM, 1u, 12u);
    } else {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, lw->mlp_norm_va, rt->x_norm_f32_va,
                           IK2_HIDDEN_DIM, 1u);
    }

    /* 6. MoE Router: BF16[128, 2304] + F32[128] bias -> moe_router_top8 */
    uint32_t ud_rgemv[11] = {
        (uint32_t)(lw->router_w_va & 0xFFFFFFFFu),      (uint32_t)(lw->router_w_va >> 32),
        (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f32_va >> 32),
        (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu),   (uint32_t)(lw->router_bias_va >> 32),
        (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
        IK2_HIDDEN_DIM, IK2_NUM_EXPERTS, (lw->router_bias_va != 0) ? 1u : 0u
    };
    pm4_dispatch_kernel(ib, &k->k_bf16_gemv_f32,
                        IK2_NUM_EXPERTS, 1, 1, 32, 1, 1, ud_rgemv, 11);

    uint32_t ud_router[6] = {
        (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
        (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
        (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32)
    };
    pm4_dispatch_kernel(ib, &k->k_moe_router_top8, 1, 1, 1, 32, 1, 1, ud_router, 6);

    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_layer_pre_moe(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_runtime_t *rt, uint32_t vlayer, uint32_t seq_pos) {
    return ik2_emit_layer_pre_moe_rec(ib, k, rt, vlayer, seq_pos, NULL);
}

int ik2_emit_pre_moe_subbench(pm4_ib_t *ib, const ik2_kernels_t *k,
                              const ik2_runtime_t *rt, uint32_t max_vlayers,
                              uint32_t seq_pos, uint32_t sub_id) {
    if (max_vlayers == 0 || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    uint32_t seq_len = seq_pos + 1u;
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        uint32_t pl = 0, pass = 0;
        ik2_virt_to_phys(vl, &pl, &pass);
        const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
        const ik2_virt_state_t *vs = &rt->virt_state[vl];
        if (sub_id == 0u) {
            /* QKV + Gate + Wr projections */
            bool shared_kv = (!lw->is_full_attn && !(pass > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
                                                     rt->prev_pass_blocks_va && rt->cross_pass_q_va && lw->ctrl_down_va[0]));
            if (shared_kv && (k->k_block_fp8_qkvg_fused_4row_m.code_bo.bo_handle || k->k_block_fp8_qkvg_fused_m.code_bo.bo_handle) &&
                rt->qkvg_desc_cpu) {
                emit_qkvg_fused_m(ib, k, rt, lw, vl, rt->x_norm_f16_va, rt->k_buf_va, rt->v_buf_va, 1u, false);
            } else if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_ex(ib, k, lw->wq_fp8_va, lw->wq_nv_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, 1u, false);
                emit_nvfp4_dense_m_ex(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_nv_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, 1u, false);
                emit_nvfp4_dense_m_ex(ib, k, lw->wk_fp8_va, lw->wk_nv_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, 1u, false);
                emit_nvfp4_dense_m_ex(ib, k, lw->wv_fp8_va, lw->wv_nv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, 1u, false);
            } else {
                emit_block_fp8_fast_ex(ib, k, lw->wq_fp8_va, lw->wq_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, false);
                emit_block_fp8_fast_ex(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, false);
                emit_block_fp8_fast_ex(ib, k, lw->wk_fp8_va, lw->wk_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, false);
                emit_block_fp8_fast_ex(ib, k, lw->wv_fp8_va, lw->wv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, false);
            }
            if (lw->wr_fp8_va) {
                if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                    emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, 1u, lw->wr_nv_gs_bits, false);
                } else {
                    emit_block_fp8_fast_ex(ib, k, lw->wr_fp8_va, lw->wr_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, false);
                }
            }
            pm4_cs_partial_flush_and_acquire(ib);
        } else if (sub_id == 1u) {
            /* Attention (Split-K Full-Attn >= 1536 or single-pass rel attn) */
            uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
            uint32_t logical_seq_len = (lw->is_full_attn && seq_len > kv_cap) ? kv_cap : seq_len;
            uint64_t ex_va = rt->attn_rel_extra_va + (uint64_t)vl * 64ull;
            uint64_t rb_va = (lw->wr_fp8_va && lw->rel_logits_proj_va) ? rt->rel_bias_buf_va : 0ull;
            uint32_t aged_toks = (lw->is_full_attn && rt->aged_prefix_slabs > 0u)
                                     ? (rt->aged_prefix_slabs * GFX_SPARSE_KV_SLAB_TOKENS) : 0u;
            bool has_aged_slabs = (aged_toks > 0u && logical_seq_len > aged_toks &&
                                   k->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle != NULL &&
                                   k->k_flash_attn_partial_accum.code_bo.bo_handle != NULL &&
                                   rt->aged_stage_k_va != 0ull);
            if ((logical_seq_len >= 256u || has_aged_slabs) &&
                k->k_flash_attn_swa_gqa_rel_3q_splitk.code_bo.bo_handle &&
                k->k_flash_attn_rel_merge_splitk.code_bo.bo_handle &&
                rt->attn_partial_out_va && rt->attn_partial_ml_va) {
                const uint32_t S_splits = 16u;
                uint32_t *ex_sk = (uint32_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vl * 64u);
                ex_sk[0] = logical_seq_len;
                ex_sk[1] = lw->is_full_attn
                               ? (has_aged_slabs ? (logical_seq_len - aged_toks) : 0u)
                               : ik2_eff_swa_window(rt, logical_seq_len);
                ex_sk[2] = kv_cap;
                ex_sk[3] = S_splits;
                uint32_t ud_sk[16] = {
                    (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
                    (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->k_cache_va >> 32),
                    (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->v_cache_va >> 32),
                    (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),         (uint32_t)(vs->kv_scale_va >> 32),
                    (uint32_t)(rb_va & 0xFFFFFFFFu),                   (uint32_t)(rb_va >> 32),
                    (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
                    (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
                    (uint32_t)(ex_va & 0xFFFFFFFFu),                   (uint32_t)(ex_va >> 32)
                };
                if (k->k_flash_attn_swa_gqa_rel_3q_splitk.code_bo.bo_handle) {
                    pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_splitk, IK2_KV_HEADS, S_splits, 1, 32, 1, 1, ud_sk, 16);
                } else {
                    pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_splitk, IK2_Q_HEADS, S_splits, 1, 32, 1, 1, ud_sk, 16);
                }
                if (has_aged_slabs) {
                    ik2_emit_aged_3bpe_slabs_accum(ib, k, rt, vl, 1u, S_splits);
                }
                uint32_t ud_mg[11] = {
                    (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
                    (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
                    (uint32_t)(rt->sink_logits_va & 0xFFFFFFFFu),      (uint32_t)(rt->sink_logits_va >> 32),
                    (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),        (uint32_t)(rt->attn_gate_va >> 32),
                    (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu),     (uint32_t)(rt->attn_out_f16_va >> 32),
                    S_splits | 0x80000000u
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_rel_merge_splitk, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_mg, 11);
            } else {
                ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vl * 64u);
                ex->sink_ptr = rt->sink_logits_va; ex->seq_len = logical_seq_len;
                ex->window = lw->is_full_attn ? 0u : ik2_eff_swa_window(rt, logical_seq_len); ex->max_seq = kv_cap; ex->M = 1u | 0x80000000u;
                uint32_t ud_ar[16] = {
                    (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),        (uint32_t)(rt->q_buf_va >> 32),
                    (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->k_cache_va >> 32),
                    (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->v_cache_va >> 32),
                    (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),     (uint32_t)(vs->kv_scale_va >> 32),
                    (uint32_t)(rb_va & 0xFFFFFFFFu),               (uint32_t)(rb_va >> 32),
                    (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),    (uint32_t)(rt->attn_gate_va >> 32),
                    (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_out_f16_va >> 32),
                    (uint32_t)(ex_va & 0xFFFFFFFFu),               (uint32_t)(ex_va >> 32)
                };
                if (k->k_flash_attn_swa_gqa_rel_3q.code_bo.bo_handle) {
                    pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_ar, 16);
                } else {
                    pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel, IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_ar, 16);
                }
            }
        } else if (sub_id == 2u) {
            /* O-projection (wo_ud) */
            emit_block_fp8_fast(ib, k, lw->dense_o_fp8_va, lw->dense_o_scale_va,
                                rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM);
        }
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_layer_moe(pm4_ib_t *ib, const ik2_kernels_t *k,
                       const ik2_runtime_t *rt, uint32_t vlayer,
                       const uint32_t top8_ids[IK2_TOP_K]) {
    uint32_t pl = 0, pass = 0;
    ik2_virt_to_phys(vlayer, &pl, &pass);
    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    (void)pass;

    for (uint32_t slot = 0; slot < IK2_TOP_K; ++slot) {
        uint32_t e = top8_ids[slot] % IK2_NUM_EXPERTS;
        const ik2_expert_weights_t *ex = &lw->experts[e];

        /* gate_proj: H128(x * suh) -> trellis GEMV -> H128(y) * svh */
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->x_norm_f32_va, ex->gate_suh_va, rt->x_rot_va,
                         IK2_HIDDEN_DIM, 1u);
        emit_exl3_trellis(ib, &k->k_exl3_trellis_gemv,
                          ex->gate_trellis_va, rt->x_rot_va, rt->ffn_gate_va,
                          IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up);
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->ffn_gate_va, ex->gate_svh_va, rt->ffn_gate_va,
                         IK2_EXPERT_INTER_DIM, 0u);

        /* up_proj: H128(x * suh) -> trellis GEMV -> H128(y) * svh */
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->x_norm_f32_va, ex->up_suh_va, rt->x_rot_va,
                         IK2_HIDDEN_DIM, 1u);
        emit_exl3_trellis(ib, &k->k_exl3_trellis_gemv,
                          ex->up_trellis_va, rt->x_rot_va, rt->ffn_up_va,
                          IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up);
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->ffn_up_va, ex->up_svh_va, rt->ffn_up_va,
                         IK2_EXPERT_INTER_DIM, 0u);

        /* SwiGLU with Inkling-2-Mini softcaps (gate=4.0, up=25.0) */
        uint32_t ud_swi[9] = {
            (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),      (uint32_t)(rt->ffn_gate_va >> 32),
            (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),        (uint32_t)(rt->ffn_up_va >> 32),
            (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_f32_va >> 32),
            IK2_EXPERT_INTER_DIM, IK2_GATE_CAP_BITS, IK2_UP_CAP_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_softcap_f32,
                            (IK2_EXPERT_INTER_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);

        /* down_proj: H128(inter * suh) -> trellis GEMV -> H128(y) * svh */
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->ffn_inter_f32_va, ex->down_suh_va, rt->ffn_inter_f32_va,
                         IK2_EXPERT_INTER_DIM, 1u);
        emit_exl3_trellis(ib, &k->k_exl3_trellis_gemv,
                          ex->down_trellis_va, rt->ffn_inter_f32_va, rt->proj_tmp_va,
                          IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM, lw->k_bits_down);
        emit_hadamard128(ib, &k->k_exl3_hadamard128_scale_f32,
                         rt->proj_tmp_va, ex->down_svh_va, rt->proj_tmp_va,
                         IK2_HIDDEN_DIM, 0u);

        /* Weighted accumulation into moe_acc_va */
        uint32_t ud_acc[9] = {
            (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu),  (uint32_t)(rt->moe_acc_va >> 32),
            (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
            (uint32_t)(rt->router_w_va & 0xFFFFFFFFu), (uint32_t)(rt->router_w_va >> 32),
            IK2_HIDDEN_DIM, slot, (slot == 0u) ? 1u : 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_accum_f32,
                            (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_acc, 9);
    }

    /* Residual add: x_act += moe_acc */
    uint32_t ud_res[8] = {
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
        (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_acc_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32,
                        (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);

    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_layer_moe_indirect(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, uint32_t vlayer) {
    uint32_t pl = 0, pass = 0;
    ik2_virt_to_phys(vlayer, &pl, &pass);
    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    (void)pass;

    /* Round 2/3/4/5 fast path: batched grid_y=8 all-8-experts dispatch (v3 u24-MCG + bpermute when available) */
    const gfx_kernel_t *k_top8 = k->k_exl3_trellis_gemv_top8_v3.code_bo.bo_handle
                                     ? &k->k_exl3_trellis_gemv_top8_v3
                                     : (k->k_exl3_trellis_gemv_top8_v2.code_bo.bo_handle
                                            ? &k->k_exl3_trellis_gemv_top8_v2
                                            : (k->k_exl3_trellis_gemv_top8_pk.code_bo.bo_handle
                                                   ? &k->k_exl3_trellis_gemv_top8_pk
                                                   : &k->k_exl3_trellis_gemv_top8));
    if (k_top8->code_bo.bo_handle &&
        k->k_exl3_hadamard128_scale_top8.code_bo.bo_handle &&
        k->k_moe_weighted_reduce8_f32.code_bo.bo_handle &&
        rt->x_rot_up_va != 0 && rt->exp_out8_va != 0) {
        /* 1. Batched input WHT128 + suh for gate (x_rot_va) and up (x_rot_up_va) concurrently.
         *    When gate_proj.suh & up_proj.suh are verified shared across all 128 experts, both
         *    FP16 rotated inputs were already fused into mlp_norm -> 0 WHT dispatches, 0 barrier! */
        bool use_xrot_f16  = (k_top8 == &k->k_exl3_trellis_gemv_top8_v3);
        bool use_shared_gu = (use_xrot_f16 && ik2_use_shared_gu_suh(k, rt, lw));
        uint32_t kb_gu     = use_xrot_f16 ? (lw->k_bits_gate_up | 0x80000000u) : lw->k_bits_gate_up;
        uint64_t xrot_g_va = rt->x_rot_va;
        uint64_t xrot_u_va = rt->x_rot_up_va;
        uint32_t xrot_str  = IK2_HIDDEN_DIM;
        if (use_shared_gu) {
            kb_gu    |= 0x40000000u; /* bit 30: shared [1, D] FP16 x_rot across all 8 expert slots */
            xrot_u_va = rt->x_rot_va + (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
            xrot_str  = 0u;
        } else {
            uint32_t h128_pre = use_xrot_f16 ? (1u | 0x80000000u) : 1u;
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  rt->x_norm_f32_va, lw->gate_suh_ptrs_va, rt->x_rot_va,
                                  rt->router_idx_va, IK2_HIDDEN_DIM, h128_pre, 0u, false);
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  rt->x_norm_f32_va, lw->up_suh_ptrs_va, rt->x_rot_up_va,
                                  rt->router_idx_va, IK2_HIDDEN_DIM, h128_pre, 0u, true);
        }

        /* 2+3+4+5a. P4 True Dual-Acc Fused Gate+Up + H128*svh + Softcap SwiGLU + *down_suh + H128!
         *    Eliminates -48 dispatches, -48 GPU barriers, and -14.16 MB/tok ffn_gate/ffn_up DRAM roundtrips
         *    with 0-ULP bit-exact parity! */
        bool use_down_f16 = (use_xrot_f16 &&
                             (k->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle != NULL ||
                              k->k_exl3_trellis_gate_up_swiglu_top8.code_bo.bo_handle != NULL));
        const gfx_kernel_t *k_gu = (lw->lut3_gate_up && use_xrot_f16 &&
                                    k->k_exl3_lut3_gemv_top8.code_bo.bo_handle)
                                       ? &k->k_exl3_lut3_gemv_top8
                                       : ((lw->lut2_gate_up && use_xrot_f16 &&
                                           k->k_exl3_lut2_gemv_top8.code_bo.bo_handle)
                                              ? &k->k_exl3_lut2_gemv_top8 : k_top8);
        bool did_fused_gu_swi = false;
        const char *env_fgu = getenv("IK2_FUSED_GU_SWIGLU");
        if ((!env_fgu || env_fgu[0] != '0') &&
            use_shared_gu &&
            k_gu == &k->k_exl3_trellis_gemv_top8_v3 &&
            k->k_exl3_trellis_gate_up_swiglu_top8.code_bo.bo_handle != NULL &&
            (IK2_EXPERT_INTER_DIM % 128u) == 0u &&
            lw->gate_trellis_ptrs_va != 0ull &&
            lw->gate_svh_ptrs_va   == lw->gate_trellis_ptrs_va + 2048ull &&
            lw->up_trellis_ptrs_va == lw->gate_trellis_ptrs_va + 3072ull &&
            lw->up_svh_ptrs_va     == lw->gate_trellis_ptrs_va + 5120ull &&
            lw->down_suh_ptrs_va   == lw->gate_trellis_ptrs_va + 7168ull) {
            uint32_t K_tiles  = IK2_HIDDEN_DIM / 16u;
            uint32_t N_tiles  = IK2_EXPERT_INTER_DIM / 16u;
            uint32_t kb_fused = kb_gu | (use_down_f16 ? 0x10000000u : 0u);
            uint32_t ud_fus[12] = {
                (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
                (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),        (uint32_t)(rt->router_idx_va >> 32),
                (uint32_t)(xrot_g_va & 0xFFFFFFFFu),                (uint32_t)(xrot_g_va >> 32),
                (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu),     (uint32_t)(rt->ffn_inter_f32_va >> 32),
                K_tiles, N_tiles, kb_fused, xrot_str
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_exl3_trellis_gate_up_swiglu_top8,
                                     N_tiles / 8u, IK2_TOP_K, 1, 256, 1, 1, ud_fus, 12);
            did_fused_gu_swi = true;
        }
        if (!did_fused_gu_swi) {
            /* Batched gate_proj + up_proj EXL3 (or opt-in LUT3 / LUT2) GEMV */
            const gfx_kernel_t *k_gu16 = NULL;
            if (use_shared_gu) {
                if (k_gu == &k->k_exl3_lut3_gemv_top8 && k->k_exl3_lut3_gate_up_top8.code_bo.bo_handle)
                    k_gu16 = &k->k_exl3_lut3_gate_up_top8;
                else if (k_gu == &k->k_exl3_lut2_gemv_top8 && k->k_exl3_lut2_gate_up_top8.code_bo.bo_handle)
                    k_gu16 = &k->k_exl3_lut2_gate_up_top8;
                else if (k_gu == &k->k_exl3_trellis_gemv_top8_v3 && k->k_exl3_trellis_gate_up_top8_v4.code_bo.bo_handle)
                    k_gu16 = &k->k_exl3_trellis_gate_up_top8_v4;
            }
            if (k_gu16 != NULL) {
                uint32_t K_tiles = IK2_HIDDEN_DIM / 16u;
                uint32_t N_tiles = IK2_EXPERT_INTER_DIM / 16u;
                uint32_t ud_gu[16] = {
                    (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
                    (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),        (uint32_t)(rt->router_idx_va >> 32),
                    (uint32_t)(xrot_g_va & 0xFFFFFFFFu),                (uint32_t)(xrot_g_va >> 32),
                    (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),          (uint32_t)(rt->ffn_gate_va >> 32),
                    K_tiles, N_tiles, kb_gu, xrot_str,
                    (uint32_t)(lw->up_trellis_ptrs_va & 0xFFFFFFFFu),   (uint32_t)(lw->up_trellis_ptrs_va >> 32),
                    (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),            (uint32_t)(rt->ffn_up_va >> 32)
                };
                pm4_dispatch_kernel_vmem(ib, k_gu16, (N_tiles + 3u) / 4u, 2u * IK2_TOP_K, 1, 128, 1, 1, ud_gu, 16);
            } else {
                emit_exl3_trellis_top8(ib, k_gu,
                                       lw->gate_trellis_ptrs_va, rt->router_idx_va,
                                       xrot_g_va, rt->ffn_gate_va,
                                       IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                       kb_gu, xrot_str, use_xrot_f16, false);
                emit_exl3_trellis_top8(ib, k_gu,
                                       lw->up_trellis_ptrs_va, rt->router_idx_va,
                                       xrot_u_va, rt->ffn_up_va,
                                       IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                       kb_gu, xrot_str, use_xrot_f16, true);
            }

            /* 3+4+5a. Fused H128(gate)*svh + H128(up)*svh + Softcap SwiGLU + H128(inter*down_suh) (4 dispatches -> 1!) */
            if (k->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle) {
                emit_exl3_h128_svh_swiglu_suh_m_ex(ib, k,
                                                   rt->ffn_gate_va, rt->ffn_up_va,
                                                   lw->gate_svh_ptrs_va, lw->up_svh_ptrs_va,
                                                   lw->down_suh_ptrs_va, rt->ffn_inter_f32_va,
                                                   rt->router_idx_va, IK2_EXPERT_INTER_DIM, 1u,
                                                   use_down_f16 ? 2u : 0u, true);
            } else {
                emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                      rt->ffn_gate_va, lw->gate_svh_ptrs_va, rt->ffn_gate_va,
                                      rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, IK2_EXPERT_INTER_DIM, false);
                emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                      rt->ffn_up_va, lw->up_svh_ptrs_va, rt->ffn_up_va,
                                      rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, IK2_EXPERT_INTER_DIM, true);

                /* 4. Single batched SwiGLU with softcap over all 8 * 1152 = 9216 elements */
                uint32_t total_inter = IK2_TOP_K * IK2_EXPERT_INTER_DIM;
                uint32_t ud_swi[9] = {
                    (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),      (uint32_t)(rt->ffn_gate_va >> 32),
                    (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),        (uint32_t)(rt->ffn_up_va >> 32),
                    (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_f32_va >> 32),
                    total_inter, IK2_GATE_CAP_BITS, IK2_UP_CAP_BITS
                };
                const gfx_kernel_t *k_swi = k->k_swiglu_softcap_mul.code_bo.bo_handle
                                                ? &k->k_swiglu_softcap_mul : &k->k_swiglu_softcap_f32;
                pm4_dispatch_kernel_vmem(ib, k_swi,
                                    (total_inter + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);

                /* 5. Batched down_proj: suh */
                emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                      rt->ffn_inter_f32_va, lw->down_suh_ptrs_va, rt->ffn_inter_f32_va,
                                      rt->router_idx_va, IK2_EXPERT_INTER_DIM, 1u, IK2_EXPERT_INTER_DIM, true);
            }
        }
        uint32_t kb_dn = use_down_f16 ? (lw->k_bits_down | 0x80000000u) : lw->k_bits_down;
        const gfx_kernel_t *k_dn = (lw->lut3_down && use_down_f16 &&
                                    k->k_exl3_lut3_gemv_top8.code_bo.bo_handle)
                                       ? &k->k_exl3_lut3_gemv_top8 : k_top8;
        emit_exl3_trellis_top8(ib, k_dn,
                               lw->down_trellis_ptrs_va, rt->router_idx_va,
                               rt->ffn_inter_f32_va, rt->exp_out8_va,
                               IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM,
                               kb_dn, IK2_EXPERT_INTER_DIM, use_xrot_f16, true);

        /* 6. Fused down_svh WHT128 + Weighted Top-8 reduction + optional mlp_sconv + residual add */
        bool use_mlp_sconv = (k->k_sconv4_static_m.code_bo.bo_handle != NULL && lw->mlp_sconv_w_va != 0);
        if (k->k_exl3_h128_svh_reduce8_m.code_bo.bo_handle) {
            uint64_t acc_dst = use_mlp_sconv ? rt->moe_acc_va : rt->x_act_va;
            uint32_t ud_fr[12] = {
                (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu),      (uint32_t)(rt->exp_out8_va >> 32),
                (uint32_t)(lw->down_svh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->down_svh_ptrs_va >> 32),
                (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
                (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32),
                (uint32_t)(acc_dst & 0xFFFFFFFFu),              (uint32_t)(acc_dst >> 32),
                IK2_HIDDEN_DIM, use_mlp_sconv ? 0u : 1u
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_exl3_h128_svh_reduce8_m, IK2_HIDDEN_DIM / 128u, 1u, 1, 256, 1, 1, ud_fr, 12);
            if (use_mlp_sconv) {
                if (k->k_sconv4_static_res_m.code_bo.bo_handle) {
                    uint32_t ud_sr[10] = {
                        (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu),                            (uint32_t)(rt->moe_acc_va >> 32),
                        (uint32_t)(lw->mlp_sconv_w_va & 0xFFFFFFFFu),                        (uint32_t)(lw->mlp_sconv_w_va >> 32),
                        (uint32_t)(rt->virt_state[vlayer].mlp_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(rt->virt_state[vlayer].mlp_sconv_state_va >> 32),
                        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),                              (uint32_t)(rt->x_act_va >> 32),
                        IK2_HIDDEN_DIM, 1u
                    };
                    pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
                } else {
                    emit_sconv4_static_m(ib, k, rt->moe_acc_va, lw->mlp_sconv_w_va,
                                         rt->virt_state[vlayer].mlp_sconv_state_va,
                                         rt->moe_acc_va, IK2_HIDDEN_DIM, 1u);
                    uint32_t ud_res[8] = {
                        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                        (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_acc_va >> 32),
                        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                        IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
                    };
                    pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32,
                                        (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
                }
            }
        } else {
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  rt->exp_out8_va, lw->down_svh_ptrs_va, rt->exp_out8_va,
                                  rt->router_idx_va, IK2_HIDDEN_DIM, 0u, IK2_HIDDEN_DIM, true);
            if (use_mlp_sconv) {
                uint32_t ud_red[8] = {
                    (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu),  (uint32_t)(rt->moe_acc_va >> 32),
                    (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu), (uint32_t)(rt->exp_out8_va >> 32),
                    (uint32_t)(rt->router_w_va & 0xFFFFFFFFu), (uint32_t)(rt->router_w_va >> 32),
                    IK2_HIDDEN_DIM, 0u /* pure moe_out before mlp_sconv */
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_reduce8_f32,
                                    (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_red, 8);
                emit_sconv4_static_m(ib, k, rt->moe_acc_va, lw->mlp_sconv_w_va,
                                     rt->virt_state[vlayer].mlp_sconv_state_va,
                                     rt->moe_acc_va, IK2_HIDDEN_DIM, 1u);
                uint32_t ud_res[8] = {
                    (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                    (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_acc_va >> 32),
                    (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                    IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32,
                                    (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
            } else {
                uint32_t ud_red[8] = {
                    (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
                    (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu), (uint32_t)(rt->exp_out8_va >> 32),
                    (uint32_t)(rt->router_w_va & 0xFFFFFFFFu), (uint32_t)(rt->router_w_va >> 32),
                    IK2_HIDDEN_DIM, 1u /* add_to_acc = 1 */
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_reduce8_f32,
                                    (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_red, 8);
            }
        }
        /* Save loop pass boundaries & DFlash2 taps [5, 23, 41, 48] */
        const size_t h_bytes = (size_t)IK2_HIDDEN_DIM * sizeof(float);
        if (vlayer == 5u && rt->pre_loop_blocks_va) {
            emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va, rt->pre_loop_blocks_va, IK2_HIDDEN_DIM, false);
            emit_gpu_copy_f32_ex(ib, k, rt->x_act_va, rt->pre_loop_blocks_va + h_bytes, IK2_HIDDEN_DIM, true);
        }
        if ((vlayer == 17u || vlayer == 29u) && rt->prev_pass_blocks_va) {
            emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va + h_bytes, rt->prev_pass_blocks_va, IK2_HIDDEN_DIM, false);
            emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va + 2u * h_bytes, rt->prev_pass_blocks_va + h_bytes, IK2_HIDDEN_DIM, false);
            emit_gpu_copy_f32_ex(ib, k, rt->x_act_va, rt->prev_pass_blocks_va + 2u * h_bytes, IK2_HIDDEN_DIM, true);
        }
        return ib->overflow ? -ENOSPC : 0;
    }

    for (uint32_t slot = 0; slot < IK2_TOP_K; ++slot) {
        /* gate_proj: indirect suh -> indirect trellis -> indirect svh */
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->x_norm_f32_va, lw->gate_suh_ptrs_va, rt->x_rot_va,
                             rt->router_idx_va, IK2_HIDDEN_DIM, 1u, slot);
        emit_exl3_trellis_ind(ib, &k->k_exl3_trellis_gemv_indirect,
                              lw->gate_trellis_ptrs_va, rt->router_idx_va,
                              rt->x_rot_va, rt->ffn_gate_va,
                              IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up, slot);
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->ffn_gate_va, lw->gate_svh_ptrs_va, rt->ffn_gate_va,
                             rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, slot);

        /* up_proj: indirect suh -> indirect trellis -> indirect svh */
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->x_norm_f32_va, lw->up_suh_ptrs_va, rt->x_rot_va,
                             rt->router_idx_va, IK2_HIDDEN_DIM, 1u, slot);
        emit_exl3_trellis_ind(ib, &k->k_exl3_trellis_gemv_indirect,
                              lw->up_trellis_ptrs_va, rt->router_idx_va,
                              rt->x_rot_va, rt->ffn_up_va,
                              IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up, slot);
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->ffn_up_va, lw->up_svh_ptrs_va, rt->ffn_up_va,
                             rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, slot);

        /* SwiGLU with softcap */
        uint32_t ud_swi[9] = {
            (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),      (uint32_t)(rt->ffn_gate_va >> 32),
            (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),        (uint32_t)(rt->ffn_up_va >> 32),
            (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_f32_va >> 32),
            IK2_EXPERT_INTER_DIM, IK2_GATE_CAP_BITS, IK2_UP_CAP_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_softcap_f32,
                            (IK2_EXPERT_INTER_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);

        /* down_proj: indirect suh -> indirect trellis -> indirect svh */
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->ffn_inter_f32_va, lw->down_suh_ptrs_va, rt->ffn_inter_f32_va,
                             rt->router_idx_va, IK2_EXPERT_INTER_DIM, 1u, slot);
        emit_exl3_trellis_ind(ib, &k->k_exl3_trellis_gemv_indirect,
                              lw->down_trellis_ptrs_va, rt->router_idx_va,
                              rt->ffn_inter_f32_va, rt->proj_tmp_va,
                              IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM, lw->k_bits_down, slot);
        emit_hadamard128_ind(ib, &k->k_exl3_hadamard128_scale_indirect,
                             rt->proj_tmp_va, lw->down_svh_ptrs_va, rt->proj_tmp_va,
                             rt->router_idx_va, IK2_HIDDEN_DIM, 0u, slot);

        /* Weighted accumulation into moe_acc_va */
        uint32_t ud_acc[9] = {
            (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu),  (uint32_t)(rt->moe_acc_va >> 32),
            (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
            (uint32_t)(rt->router_w_va & 0xFFFFFFFFu), (uint32_t)(rt->router_w_va >> 32),
            IK2_HIDDEN_DIM, slot, (slot == 0u) ? 1u : 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_accum_f32,
                            (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_acc, 9);
    }

    /* Residual add: x_act += moe_acc */
    uint32_t ud_res[8] = {
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
        (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_acc_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32,
                        (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);

    return ib->overflow ? -ENOSPC : 0;
}

_Static_assert(sizeof(ik2_sparse_pen_entry_t) == 8u, "ik2_sparse_pen_entry_t must be 8 bytes");
_Static_assert(offsetof(ik2_sparse_pen_buf_t, row_cnt) == 32u, "row_cnt must sit at +32");
_Static_assert(offsetof(ik2_sparse_pen_buf_t, entries) == 288u, "entries must sit at +288");

static void emit_apply_sparse_penalties_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                          uint64_t logits_va, uint64_t pen_buf_va,
                                          uint32_t V, uint32_t M) {
    if (!pen_buf_va || !k->k_apply_sparse_penalties_m.code_bo.bo_handle || M == 0u || V == 0u) return;
    uint32_t ud[6] = {
        (uint32_t)(logits_va & 0xFFFFFFFFu),  (uint32_t)(logits_va >> 32),
        (uint32_t)(pen_buf_va & 0xFFFFFFFFu), (uint32_t)(pen_buf_va >> 32),
        V, M
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_apply_sparse_penalties_m, M, 1, 1, 64, 1, 1, ud, 6);
}

static void emit_logits_topk_stats_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     uint64_t logits_va, uint64_t out_stats_va,
                                     uint32_t V, uint32_t M, uint32_t K) {
    if (!out_stats_va || !k->k_logits_topk_stats_m.code_bo.bo_handle || M == 0u || V == 0u) return;
    uint32_t ud[7] = {
        (uint32_t)(logits_va & 0xFFFFFFFFu),    (uint32_t)(logits_va >> 32),
        (uint32_t)(out_stats_va & 0xFFFFFFFFu), (uint32_t)(out_stats_va >> 32),
        V, M, K
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_logits_topk_stats_m, M, 1, 1, 256, 1, 1, ud, 7);
}

int ik2_emit_unembed(pm4_ib_t *ib, const ik2_kernels_t *k,
                     const ik2_runtime_t *rt, bool use_shortlist) {
    /* 1. Optional Final Output AttnRes + Final RMSNorm (BF16[2304] -> FP16[2304]) */
    uint64_t final_in_va = rt->x_act_va;
    if (k->k_attn_res_mix_m.code_bo.bo_handle && rt->attn_res_output_q_va && rt->attn_res_blocks_va) {
        emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                            rt->attn_res_output_q_va, rt->attn_res_mix_out_va,
                            4u, 1u, IK2_HIDDEN_DIM, 1u);
        final_in_va = rt->attn_res_mix_out_va;
        if (rt->dflash_taps_va) {
            emit_gpu_copy_f32(ib, k, final_in_va,
                              rt->dflash_taps_va + 3ull * (size_t)IK2_HIDDEN_DIM * sizeof(float),
                              IK2_HIDDEN_DIM);
        }
    }
    if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
        emit_rmsnorm_bf16w_h128_m(ib, k, final_in_va, rt->final_norm_va, 0ull,
                                  rt->x_norm_f16_va, 0ull, IK2_HIDDEN_DIM, 1u, 1u);
    } else {
        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16,
                           final_in_va, rt->final_norm_va, rt->x_norm_f16_va,
                           IK2_HIDDEN_DIM, 0u);
    }

    uint32_t out_n = rt->vocab_size;
    /* 2. LM head: Pillar 2A dynamic grammar shortlist, 32K/49K shortlist (FP8 or NVFP4 U01), or full 201K */
    bool can_nv_sl = (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va &&
                      k->k_nvfp4_shortlist_4row_m.code_bo.bo_handle != NULL);
    bool can_fp8_sl = (!rt->lm_head_nvfp4 &&
                       (k->k_block_fp8_gemv_shortlist_lut.code_bo.bo_handle ||
                        k->k_block_fp8_gemv_shortlist.code_bo.bo_handle));
    bool use_dyn_sl = ((can_nv_sl || can_fp8_sl) &&
                       rt->dyn_shortlist_ids_va != 0ull &&
                       rt->dyn_shortlist_size > 0u);
    if (use_dyn_sl ||
        ((can_nv_sl || can_fp8_sl) && (use_shortlist || rt->exact_lm_head) &&
         rt->shortlist_ids_va && rt->shortlist_size > 0)) {
        uint64_t sl_va  = use_dyn_sl ? rt->dyn_shortlist_ids_va : rt->shortlist_ids_va;
        uint32_t gemv_n = use_dyn_sl
                              ? (rt->dyn_shortlist_pad >= rt->dyn_shortlist_size
                                     ? rt->dyn_shortlist_pad : rt->dyn_shortlist_size)
                              : rt->shortlist_size;
        out_n = use_dyn_sl ? rt->dyn_shortlist_size : rt->shortlist_size;
        if (can_nv_sl) {
            emit_nvfp4_shortlist_m(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                                   rt->x_norm_f16_va, rt->logits_out_va, sl_va,
                                   IK2_HIDDEN_DIM, out_n, 1u, rt->lm_head_nvfp4_gs_bits, true);
        } else {
            uint32_t ud_sl[12] = {
                (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
                (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
                (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f16_va >> 32),
                (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu),    (uint32_t)(rt->logits_out_va >> 32),
                (uint32_t)(sl_va & 0xFFFFFFFFu),                (uint32_t)(sl_va >> 32),
                IK2_HIDDEN_DIM / 128u, gemv_n
            };
            if (k->k_block_fp8_gemv_shortlist_lut.code_bo.bo_handle && (gemv_n % 4u) == 0u) {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemv_shortlist_lut,
                                         (gemv_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 12);
            } else {
                ud_sl[11] = out_n;
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemv_shortlist,
                                         out_n, 1, 1, 32, 1, 1, ud_sl, 12);
            }
        }
    } else if (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                              rt->x_norm_f16_va, rt->logits_out_va,
                              IK2_HIDDEN_DIM, out_n, 1u, rt->lm_head_nvfp4_gs_bits, true);
    } else {
        emit_block_fp8_fast(ib, k,
                            rt->lm_head_fp8_va, rt->lm_head_scale_va,
                            rt->x_norm_f16_va, rt->logits_out_va,
                            IK2_HIDDEN_DIM, out_n);
    }

    /* 3. Final logit softcap (30.0f) + optional GPU sparse penalties + GPU stats */
    bool run_gpu_pen = (rt->sparse_pen_active && rt->sparse_pen_va != 0ull &&
                        k->k_apply_sparse_penalties_m.code_bo.bo_handle != NULL);
    if (rt->greedy_argmax_only && !run_gpu_pen &&
        k->k_logits_topk_stats_m.code_bo.bo_handle && rt->logits_stats_va) {
        emit_logits_topk_stats_m(ib, k, rt->logits_out_va, rt->logits_stats_va, out_n, 1u, 0x80000001u);
    } else {
        uint32_t ud_cap[4] = {
            (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu), (uint32_t)(rt->logits_out_va >> 32),
            out_n, IK2_LOGIT_CAP_BITS
        };
        const gfx_kernel_t *k_cap = k->k_aux_logit_softcap_f32.code_bo.bo_handle
                                        ? &k->k_aux_logit_softcap_f32 : &k->k_logit_softcap_f32;
        pm4_dispatch_kernel_vmem(ib, k_cap, (out_n + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);
        if (run_gpu_pen) {
            emit_apply_sparse_penalties_m(ib, k, rt->logits_out_va, rt->sparse_pen_va, out_n, 1u);
        }
        uint32_t stats_k = rt->greedy_argmax_only ? 0x80000001u : 16u;
        emit_logits_topk_stats_m(ib, k, rt->logits_out_va, rt->logits_stats_va, out_n, 1u, stats_k);
    }

    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_full_token_indirect(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, uint32_t token_id,
                                 uint32_t seq_pos, uint32_t max_vlayers,
                                 bool compute_logits, bool use_shortlist) {
    if (max_vlayers == 0 || max_vlayers > IK2_NUM_VIRT_LAYERS) {
        max_vlayers = IK2_NUM_VIRT_LAYERS;
    }
    pm4_ib_attach_active_profiler(ib);
    if (ik2_emit_embed(ib, k, rt, token_id) != 0) return -ENOSPC;
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
            vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
        if (ik2_emit_layer_pre_moe(ib, k, rt, vl, seq_pos) != 0) return -ENOSPC;
        if (ik2_emit_layer_moe_indirect(ib, k, rt, vl) != 0) return -ENOSPC;
    }
    if (compute_logits) {
        if (ik2_emit_unembed(ib, k, rt, use_shortlist) != 0) return -ENOSPC;
    }
    return ib->overflow ? -ENOSPC : 0;
}

static void emit_nvfp4_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                          const ik2_nvfp4_lin_t *lin,
                          uint64_t x_f16_va, uint64_t y_f32_va,
                          uint32_t K_dim, uint32_t N_dim, bool barrier) {
    uint32_t ud[11] = {
        (uint32_t)(lin->w_va & 0xFFFFFFFFu), (uint32_t)(lin->w_va >> 32),
        (uint32_t)(lin->s_va & 0xFFFFFFFFu), (uint32_t)(lin->s_va >> 32),
        (uint32_t)(x_f16_va & 0xFFFFFFFFu),  (uint32_t)(x_f16_va >> 32),
        (uint32_t)(y_f32_va & 0xFFFFFFFFu),  (uint32_t)(y_f32_va >> 32),
        K_dim / 16u, N_dim, lin->scale2_bits
    };
    const gfx_kernel_t *kern = &k->k_nvfp4_gemv;
    uint32_t gx = N_dim;
    if (k->k_nvfp4_gemv_4row.code_bo.bo_handle && (N_dim % 4u) == 0u && (K_dim % 256u) == 0u) {
        kern = &k->k_nvfp4_gemv_4row;
        gx = N_dim / 4u;
    }
    if (barrier) {
        pm4_dispatch_kernel_vmem(ib, kern, gx, 1, 1, 32, 1, 1, ud, 11);
    } else {
        pm4_dispatch_kernel_nobarrier(ib, kern, gx, 1, 1, 32, 1, 1, ud, 11);
    }
}

static void emit_nvfp4_m_f16_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_nvfp4_lin_t *lin,
                                uint64_t x_f16_va, uint64_t y_f16_va,
                                uint32_t K_dim, uint32_t N_dim, uint32_t M, bool barrier) {
    if (M == 0u) return;
    uint32_t done = 0u;
    while (done < M) {
        uint32_t c = M - done;
        if (c > 8u) c = 8u;
        uint64_t xc = x_f16_va + (uint64_t)done * (uint64_t)K_dim * sizeof(uint16_t);
        uint64_t yc = y_f16_va + (uint64_t)done * (uint64_t)N_dim * sizeof(uint16_t);
        uint32_t ud[12] = {
            (uint32_t)(lin->w_va & 0xFFFFFFFFu), (uint32_t)(lin->w_va >> 32),
            (uint32_t)(lin->s_va & 0xFFFFFFFFu), (uint32_t)(lin->s_va >> 32),
            (uint32_t)(xc & 0xFFFFFFFFu),        (uint32_t)(xc >> 32),
            (uint32_t)(yc & 0xFFFFFFFFu),        (uint32_t)(yc >> 32),
            K_dim / 16u, N_dim, lin->scale2_bits, c | 0x80000000u /* bit 31 = direct FP16 store */
        };
        bool last = (done + c == M) && barrier;
        uint32_t gx = (N_dim + 15u) / 16u;
        if (last) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        else      pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        done += c;
    }
}

static void emit_nvfp4_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_nvfp4_lin_t *lin,
                            uint64_t x_f16_va, uint64_t y_f32_va,
                            uint32_t K_dim, uint32_t N_dim, uint32_t M, bool barrier) {
    if (M == 0u) return;
    if (M >= 2u && k->k_nvfp4_gemm_m.code_bo.bo_handle &&
        (K_dim % 256u) == 0u && (N_dim % 4u) == 0u) {
        uint32_t done = 0u;
        while (done < M) {
            uint32_t c = M - done;
            if (c > 8u) c = 8u;
            uint64_t xc = x_f16_va + (uint64_t)done * (uint64_t)K_dim * sizeof(uint16_t);
            uint64_t yc = y_f32_va + (uint64_t)done * (uint64_t)N_dim * sizeof(float);
            uint32_t ud[12] = {
                (uint32_t)(lin->w_va & 0xFFFFFFFFu), (uint32_t)(lin->w_va >> 32),
                (uint32_t)(lin->s_va & 0xFFFFFFFFu), (uint32_t)(lin->s_va >> 32),
                (uint32_t)(xc & 0xFFFFFFFFu),        (uint32_t)(xc >> 32),
                (uint32_t)(yc & 0xFFFFFFFFu),        (uint32_t)(yc >> 32),
                K_dim / 16u, N_dim, lin->scale2_bits, c
            };
            bool last = (done + c == M) && barrier;
            uint32_t gx = (N_dim + 15u) / 16u;
            if (last) pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
            else      pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
            done += c;
        }
        return;
    }
    for (uint32_t m = 0; m < M; ++m) {
        uint64_t xm = x_f16_va + (uint64_t)m * (uint64_t)K_dim * sizeof(uint16_t);
        uint64_t ym = y_f32_va + (uint64_t)m * (uint64_t)N_dim * sizeof(float);
        emit_nvfp4_ex(ib, k, lin, xm, ym, K_dim, N_dim, (m + 1u == M) && barrier);
    }
}

/*
 * DFlash2 r4 5-layer NVFP4 drafter forward pass (1 Single-IB).
 * df_scratch_va layout (all 256B aligned, >= 256 KB):
 *   +0x00000: x_df_f32   FP32[2304]   (9216 B)
 *   +0x03000: x_norm_f16 FP16[9216]   (18432 B, reused for fc input + norms)
 *   +0x08000: q_f32      FP32[4096]   (16384 B)
 *   +0x0C000: q_f16      FP16[4096]   (8192 B)
 *   +0x0E000: k_f32      FP32[1024]   (4096 B)
 *   +0x0F000: v_f32      FP32[1024]   (4096 B)
 *   +0x10000: tmp_f32    FP32[2304]   (9216 B)
 *   +0x13000: gate_f32   FP32[6912]   (27648 B)
 *   +0x1A000: up_f32     FP32[6912]   (27648 B)
 *   +0x21000: inter_f16  FP16[6912]   (13824 B)
 */
int ik2_emit_dflash2_draft(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                           uint64_t df_scratch_va, bool use_shortlist) {
    if (!df || !df->loaded) return -EINVAL;
    uint64_t x_df_va     = df_scratch_va + 0x00000ull;
    uint64_t x_norm16_va = df_scratch_va + 0x03000ull;
    uint64_t q_f32_va    = df_scratch_va + 0x08000ull;
    uint64_t q_f16_va    = df_scratch_va + 0x0C000ull;
    uint64_t k_f32_va    = df_scratch_va + 0x0E000ull;
    uint64_t v_f32_va    = df_scratch_va + 0x0F000ull;
    uint64_t tmp_f32_va  = df_scratch_va + 0x10000ull;
    uint64_t gate_f32_va = df_scratch_va + 0x13000ull;
    uint64_t up_f32_va      = df_scratch_va + 0x1A000ull;
    uint64_t inter16_va     = df_scratch_va + 0x21000ull;
    uint64_t df_k_cache_va  = df_scratch_va + 0x25000ull; /* 8 KV heads * 16 * 128 B = 16 KiB */
    uint64_t df_v_cache_va  = df_scratch_va + 0x29000ull; /* 8 KV heads * 16 * 128 B = 16 KiB */
    uint64_t df_kv_scale_va = df_scratch_va + 0x2D000ull; /* 8 KV heads * 16 * 8 B   =  1 KiB */
    uint64_t df_attn_out_va = df_scratch_va + 0x2E000ull; /* FP32[4096]              = 16 KiB */
    uint64_t df_attn_g_va   = df_scratch_va + 0x32000ull; /* FP32[4096] zero gate    = 16 KiB */

    /* 1. Target hidden fusion projection fc (K=9216 -> N=2304) + hidden_norm */
    emit_nvfp4_ex(ib, k, &df->fc, x_norm16_va, x_df_va, 9216u, IK2_HIDDEN_DIM, true);
    emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, x_df_va, df->hidden_norm_va, x_df_va, IK2_HIDDEN_DIM, 1u);

    /* 2. 5 NVFP4 Qwen3-style drafter layers with real FP8 KV-cache self-attention */
    const uint32_t df_kv_cap = 16u;
    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];

        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, x_df_va, dl->in_norm_va, x_norm16_va, IK2_HIDDEN_DIM, 0u);
        emit_nvfp4_ex(ib, k, &dl->q_proj, x_norm16_va, q_f32_va, IK2_HIDDEN_DIM, 4096u, false);
        emit_nvfp4_ex(ib, k, &dl->k_proj, x_norm16_va, k_f32_va, IK2_HIDDEN_DIM, 1024u, false);
        emit_nvfp4_ex(ib, k, &dl->v_proj, x_norm16_va, v_f32_va, IK2_HIDDEN_DIM, 1024u, true);

        /* Append projected K/V into DFlash2 FP8 KV cache and run Flash-Attention across all 32 Q heads */
        uint32_t ud_dfkv[13] = {
            (uint32_t)(k_f32_va & 0xFFFFFFFFu),       (uint32_t)(k_f32_va >> 32),
            (uint32_t)(v_f32_va & 0xFFFFFFFFu),       (uint32_t)(v_f32_va >> 32),
            (uint32_t)(df_k_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_k_cache_va >> 32),
            (uint32_t)(df_v_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_v_cache_va >> 32),
            (uint32_t)(df_kv_scale_va & 0xFFFFFFFFu), (uint32_t)(df_kv_scale_va >> 32),
            0u, df_kv_cap, IK2_KV_HEADS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_dfkv, 13);

        uint32_t ud_dfa0[16] = {
            (uint32_t)(q_f32_va & 0xFFFFFFFFu),       (uint32_t)(q_f32_va >> 32),
            (uint32_t)(df_k_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_k_cache_va >> 32),
            (uint32_t)(df_v_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_v_cache_va >> 32),
            (uint32_t)(df_kv_scale_va & 0xFFFFFFFFu), (uint32_t)(df_kv_scale_va >> 32),
            (uint32_t)(df_attn_out_va & 0xFFFFFFFFu), (uint32_t)(df_attn_out_va >> 32),
            (uint32_t)(df_attn_g_va & 0xFFFFFFFFu),   (uint32_t)(df_attn_g_va >> 32),
            1u, 0u, 0xF1000000u, df_kv_cap
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_flash_attn_swa_gqa, 24u, 1, 1, 32, 1, 1, ud_dfa0, 16);

        uint64_t q_hi_va = q_f32_va + 3072ull * sizeof(float);
        uint64_t o_hi_va = df_attn_out_va + 3072ull * sizeof(float);
        uint64_t g_hi_va = df_attn_g_va + 3072ull * sizeof(float);
        uint32_t ud_dfa1[16] = {
            (uint32_t)(q_hi_va & 0xFFFFFFFFu),        (uint32_t)(q_hi_va >> 32),
            (uint32_t)(df_k_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_k_cache_va >> 32),
            (uint32_t)(df_v_cache_va & 0xFFFFFFFFu),  (uint32_t)(df_v_cache_va >> 32),
            (uint32_t)(df_kv_scale_va & 0xFFFFFFFFu), (uint32_t)(df_kv_scale_va >> 32),
            (uint32_t)(o_hi_va & 0xFFFFFFFFu),        (uint32_t)(o_hi_va >> 32),
            (uint32_t)(g_hi_va & 0xFFFFFFFFu),        (uint32_t)(g_hi_va >> 32),
            1u, 0u, 0xF1000000u, df_kv_cap
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa, 8u, 1, 1, 32, 1, 1, ud_dfa1, 16);

        uint32_t ud_c[5] = {
            (uint32_t)(df_attn_out_va & 0xFFFFFFFFu), (uint32_t)(df_attn_out_va >> 32),
            (uint32_t)(q_f16_va & 0xFFFFFFFFu),       (uint32_t)(q_f16_va >> 32),
            4096u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (4096u + 31u) / 32u, 1, 1, 32, 1, 1, ud_c, 5);
        emit_nvfp4_ex(ib, k, &dl->o_proj, q_f16_va, tmp_f32_va, 4096u, IK2_HIDDEN_DIM, true);

        uint32_t ud_r1[8] = {
            (uint32_t)(x_df_va & 0xFFFFFFFFu),    (uint32_t)(x_df_va >> 32),
            (uint32_t)(tmp_f32_va & 0xFFFFFFFFu), (uint32_t)(tmp_f32_va >> 32),
            (uint32_t)(x_df_va & 0xFFFFFFFFu),    (uint32_t)(x_df_va >> 32),
            IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_r1, 8);

        emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, x_df_va, dl->post_norm_va, x_norm16_va, IK2_HIDDEN_DIM, 0u);
        emit_nvfp4_ex(ib, k, &dl->gate_proj, x_norm16_va, gate_f32_va, IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, false);
        emit_nvfp4_ex(ib, k, &dl->up_proj,   x_norm16_va, up_f32_va,   IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, true);

        uint32_t ud_swi[7] = {
            (uint32_t)(gate_f32_va & 0xFFFFFFFFu), (uint32_t)(gate_f32_va >> 32),
            (uint32_t)(up_f32_va & 0xFFFFFFFFu),   (uint32_t)(up_f32_va >> 32),
            (uint32_t)(inter16_va & 0xFFFFFFFFu),  (uint32_t)(inter16_va >> 32),
            IK2_DFLASH2_INTER
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_mul, (IK2_DFLASH2_INTER + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 7);

        emit_nvfp4_ex(ib, k, &dl->down_proj, inter16_va, tmp_f32_va, IK2_DFLASH2_INTER, IK2_HIDDEN_DIM, true);
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_r1, 8);
    }

    /* 3. Final norm + shared 32K LUT shortlist LM head */
    emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, x_df_va, df->final_norm_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u);
    if (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0 &&
        k->k_block_fp8_gemv_shortlist_lut.code_bo.bo_handle) {
        uint32_t ud_sl[12] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f16_va >> 32),
            (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu),    (uint32_t)(rt->logits_out_va >> 32),
            (uint32_t)(rt->shortlist_ids_va & 0xFFFFFFFFu), (uint32_t)(rt->shortlist_ids_va >> 32),
            IK2_HIDDEN_DIM / 128u, rt->shortlist_size
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemv_shortlist_lut,
                            (rt->shortlist_size + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 12);
    }

    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_ctx_append_slot(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                     uint64_t df_scratch_va, uint32_t ctx_pos,
                                     uint32_t tap_slot, uint32_t tap_M) {
    if (!df || !df->loaded || !rt->dflash_kv_va || rt->dflash_kv_cap == 0u) return 0;
    if (tap_M == 0u || tap_slot >= tap_M) return -EINVAL;
    uint32_t kv_slot = ctx_pos % rt->dflash_kv_cap;
    uint64_t taps_f32_va = df_scratch_va + 0x00000ull; /* FP32[4, 2304] = 36864 B */
    uint64_t ctx_f32_va  = df_scratch_va + 0x14000ull; /* FP32[2304] */
    uint64_t x_norm16_va = df_scratch_va + 0x18000ull; /* FP16[9216] */
    uint64_t ctx_f16_va  = df_scratch_va + 0x21000ull; /* FP16[2304] */

    /* 1. Gather 4 tapped target hidden states [5, 23, 41, 48] for tap_slot out of [4, tap_M, 2304] */
    uint64_t src_taps_va = rt->dflash_taps_va;
    if (tap_M > 1u) {
        for (uint32_t t = 0; t < 4u; ++t) {
            uint64_t src = rt->dflash_taps_va + ((uint64_t)t * (uint64_t)tap_M + (uint64_t)tap_slot) *
                           (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
            uint64_t dst = taps_f32_va + (uint64_t)t * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
            emit_gpu_copy_f32_ex(ib, k, src, dst, IK2_HIDDEN_DIM, (t == 3u));
        }
        src_taps_va = taps_f32_va;
    }

    uint32_t ud_ctap[5] = {
        (uint32_t)(src_taps_va & 0xFFFFFFFFu), (uint32_t)(src_taps_va >> 32),
        (uint32_t)(x_norm16_va & 0xFFFFFFFFu), (uint32_t)(x_norm16_va >> 32),
        4u * IK2_HIDDEN_DIM
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (4u * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_ctap, 5);
    emit_nvfp4_ex(ib, k, &df->fc, x_norm16_va, ctx_f32_va, 4u * IK2_HIDDEN_DIM, IK2_HIDDEN_DIM, true);
    emit_rmsnorm_bf16w(ib, &k->k_rmsnorm_bf16w_to_f16, ctx_f32_va, df->hidden_norm_va, ctx_f32_va, IK2_HIDDEN_DIM, 1u);
    uint32_t ud_cctx[5] = {
        (uint32_t)(ctx_f32_va & 0xFFFFFFFFu), (uint32_t)(ctx_f32_va >> 32),
        (uint32_t)(ctx_f16_va & 0xFFFFFFFFu), (uint32_t)(ctx_f16_va >> 32),
        IK2_HIDDEN_DIM
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_cctx, 5);

    /* 2. Project & cache RoPE'd K and V for all 5 DFlash2 layers at slot ctx_pos (FP16 or FP32) */
    bool kv_f16 = (rt->dflash_kv_is_f16 && k->k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    uint64_t tok_bytes = kv_f16 ? (1024ull * sizeof(uint16_t)) : (1024ull * sizeof(float));
    uint64_t kv_stride = (uint64_t)(rt->dflash_kv_cap + 8u) * tok_bytes;
    if (kv_f16) {
        uint64_t k_tmp_va = df_scratch_va + 0x24000ull; /* FP32[5, 1024] = 20 KiB */
        uint64_t v_tmp_va = df_scratch_va + 0x29000ull; /* FP32[5, 1024] = 20 KiB */
        for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
            const ik2_dflash2_layer_t *dl = &df->layers[l];
            uint64_t kt = k_tmp_va + (uint64_t)l * 1024ull * sizeof(float);
            uint64_t vt = v_tmp_va + (uint64_t)l * 1024ull * sizeof(float);
            emit_nvfp4_ex(ib, k, &dl->k_proj, ctx_f16_va, kt, IK2_HIDDEN_DIM, 1024u, false);
            emit_nvfp4_ex(ib, k, &dl->v_proj, ctx_f16_va, vt, IK2_HIDDEN_DIM, 1024u, (l + 1u == IK2_DFLASH2_LAYERS));
        }
        for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
            const ik2_dflash2_layer_t *dl = &df->layers[l];
            uint64_t kt = k_tmp_va + (uint64_t)l * 1024ull * sizeof(float);
            uint64_t vt = v_tmp_va + (uint64_t)l * 1024ull * sizeof(float);
            uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
            uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
            uint64_t km = lk_base + (uint64_t)kv_slot * tok_bytes;
            uint64_t vm = lv_base + (uint64_t)kv_slot * tok_bytes;
            if (dl->k_norm_va) {
                uint32_t ud_kr[10] = {
                    (uint32_t)(kt & 0xFFFFFFFFu),            (uint32_t)(kt >> 32),
                    (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                    (uint32_t)(km & 0xFFFFFFFFu),            (uint32_t)(km >> 32),
                    8u, ctx_pos, IK2_ROPE_THETA_BITS, 1u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_f16_m, 8u, 1u, 1, 32, 1, 1, ud_kr, 10);
            } else {
                uint32_t ud_ck[5] = { (uint32_t)(kt & 0xFFFFFFFFu), (uint32_t)(kt >> 32), (uint32_t)(km & 0xFFFFFFFFu), (uint32_t)(km >> 32), 1024u };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_cast_f32_to_f16, 32u, 1, 1, 32, 1, 1, ud_ck, 5);
            }
            uint32_t ud_cv[5] = { (uint32_t)(vt & 0xFFFFFFFFu), (uint32_t)(vt >> 32), (uint32_t)(vm & 0xFFFFFFFFu), (uint32_t)(vm >> 32), 1024u };
            if (l + 1u == IK2_DFLASH2_LAYERS) pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, 32u, 1, 1, 32, 1, 1, ud_cv, 5);
            else                              pm4_dispatch_kernel_nobarrier(ib, &k->k_cast_f32_to_f16, 32u, 1, 1, 32, 1, 1, ud_cv, 5);
        }
    } else {
        for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
            const ik2_dflash2_layer_t *dl = &df->layers[l];
            uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
            uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
            uint64_t km = lk_base + (uint64_t)kv_slot * tok_bytes;
            uint64_t vm = lv_base + (uint64_t)kv_slot * tok_bytes;
            emit_nvfp4_ex(ib, k, &dl->k_proj, ctx_f16_va, km, IK2_HIDDEN_DIM, 1024u, false);
            emit_nvfp4_ex(ib, k, &dl->v_proj, ctx_f16_va, vm, IK2_HIDDEN_DIM, 1024u, (l + 1u == IK2_DFLASH2_LAYERS));
        }
        if (k->k_qwen3_qknorm_rope_m.code_bo.bo_handle) {
            bool any_knorm = false;
            for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                if (df->layers[l].k_norm_va) any_knorm = true;
            }
            if (any_knorm) {
                for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                    const ik2_dflash2_layer_t *dl = &df->layers[l];
                    if (!dl->k_norm_va) continue;
                    uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
                    uint64_t km = lk_base + (uint64_t)kv_slot * tok_bytes;
                    uint32_t ud_kr[8] = {
                        (uint32_t)(km & 0xFFFFFFFFu),            (uint32_t)(km >> 32),
                        (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                        8u, ctx_pos, IK2_ROPE_THETA_BITS, 1u
                    };
                    pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_m, 8u, 1u, 1, 32, 1, 1, ud_kr, 8);
                }
                pm4_cs_partial_flush_and_acquire(ib);
            }
        }
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_ctx_append(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                uint64_t df_scratch_va, uint32_t ctx_pos) {
    return ik2_emit_dflash2_ctx_append_slot(ib, k, rt, df, df_scratch_va, ctx_pos, 0u, 1u);
}

int ik2_emit_dflash2_ctx_append_batch(pm4_ib_t *ib, const ik2_kernels_t *k,
                                      const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                      uint64_t df_scratch_va, uint32_t base_ctx_pos,
                                      const uint32_t *tap_slots, uint32_t n_slots,
                                      uint32_t tap_M) {
    if (!df || !df->loaded || !rt->dflash_kv_va || rt->dflash_kv_cap == 0u || n_slots == 0u) return 0;
    if (tap_M == 0u) return -EINVAL;
    if (n_slots == 1u) {
        return ik2_emit_dflash2_ctx_append_slot(ib, k, rt, df, df_scratch_va,
                                                base_ctx_pos, tap_slots[0], tap_M);
    }

    bool kv_f16 = (rt->dflash_kv_is_f16 && k->k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    uint64_t tok_bytes = kv_f16 ? (1024ull * sizeof(uint16_t)) : (1024ull * sizeof(float));
    const uint64_t taps_f32_va = df_scratch_va + 0x00000ull; /* FP32[8, 9216] = 288 KiB */
    const uint64_t x_norm16_va = df_scratch_va + 0x48000ull; /* FP16[8, 9216] = 144 KiB */
    const uint64_t ctx_f32_va  = df_scratch_va + 0x6C000ull; /* FP32[8, 2304] =  72 KiB */
    const uint64_t ctx_f16_va  = df_scratch_va + 0x7E000ull; /* FP16[8, 2304] =  36 KiB */
    const uint64_t k_tmp_va    = df_scratch_va + 0x88000ull; /* FP32[5, 8, 1024] = 160 KiB */
    const uint64_t v_tmp_va    = df_scratch_va + 0xB0000ull; /* FP32[5, 8, 1024] = 160 KiB */
    const uint64_t kv_stride   = (uint64_t)(rt->dflash_kv_cap + 8u) * tok_bytes;

    uint32_t done = 0u;
    while (done < n_slots) {
        uint32_t pos0 = base_ctx_pos + done;
        uint32_t slot0 = pos0 % rt->dflash_kv_cap;
        uint32_t wrap_rem = rt->dflash_kv_cap - slot0;
        uint32_t c = n_slots - done;
        if (c > 8u) c = 8u;
        if (c > wrap_rem) c = wrap_rem;

        /* 1. Gather all c * 4 taps into contiguous taps_f32[c, 4, 2304] with 1 trailing barrier */
        for (uint32_t i = 0; i < c; ++i) {
            uint32_t slot = tap_slots[done + i];
            if (slot >= tap_M) return -EINVAL;
            for (uint32_t t = 0; t < 4u; ++t) {
                uint64_t src = rt->dflash_taps_va + ((uint64_t)t * (uint64_t)tap_M + (uint64_t)slot) *
                               (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
                uint64_t dst = taps_f32_va + ((uint64_t)i * 4ull + (uint64_t)t) *
                               (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
                bool last = (i + 1u == c && t == 3u);
                emit_gpu_copy_f32_ex(ib, k, src, dst, IK2_HIDDEN_DIM, last);
            }
        }

        /* 2. Cast all c * 9216 floats -> FP16 in 1 dispatch */
        uint32_t n_cast = c * 4u * IK2_HIDDEN_DIM;
        uint32_t ud_ctap[5] = {
            (uint32_t)(taps_f32_va & 0xFFFFFFFFu), (uint32_t)(taps_f32_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu), (uint32_t)(x_norm16_va >> 32),
            n_cast
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (n_cast + 31u) / 32u, 1, 1, 32, 1, 1, ud_ctap, 5);

        /* 3. Batched fc projection across all c tokens (1 nvfp4_gemm_m dispatch!) */
        emit_nvfp4_m_ex(ib, k, &df->fc, x_norm16_va, ctx_f32_va, 4u * IK2_HIDDEN_DIM, IK2_HIDDEN_DIM, c, true);

        /* 4. Batched hidden_norm directly FP32 -> FP16 (8-wave when available) */
        if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
            emit_rmsnorm_bf16w_h128_m(ib, k, ctx_f32_va, df->hidden_norm_va, 0ull,
                                      ctx_f16_va, 0ull, IK2_HIDDEN_DIM, c, 1u);
        } else {
            uint32_t ud_hn[9] = {
                (uint32_t)(ctx_f32_va & 0xFFFFFFFFu),        (uint32_t)(ctx_f32_va >> 32),
                (uint32_t)(df->hidden_norm_va & 0xFFFFFFFFu),(uint32_t)(df->hidden_norm_va >> 32),
                (uint32_t)(ctx_f16_va & 0xFFFFFFFFu),        (uint32_t)(ctx_f16_va >> 32),
                IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 0u
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, c, 1, 1, 32, 1, 1, ud_hn, 9);
        }

        /* 5+6. Batched K/V projections + QK-norm/RoPE -> compact FP16 (or FP32) context KV */
        if (kv_f16) {
            bool direct_v16 = (k->k_nvfp4_gemm_m.code_bo.bo_handle != NULL);
            for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                const ik2_dflash2_layer_t *dl = &df->layers[l];
                uint64_t kt = k_tmp_va + (uint64_t)l * 8ull * 1024ull * sizeof(float);
                uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
                uint64_t vm0 = lv_base + (uint64_t)slot0 * tok_bytes;
                emit_nvfp4_m_ex(ib, k, &dl->k_proj, ctx_f16_va, kt, IK2_HIDDEN_DIM, 1024u, c, false);
                if (direct_v16) {
                    emit_nvfp4_m_f16_ex(ib, k, &dl->v_proj, ctx_f16_va, vm0, IK2_HIDDEN_DIM, 1024u, c,
                                        (l + 1u == IK2_DFLASH2_LAYERS));
                } else {
                    uint64_t vt = v_tmp_va + (uint64_t)l * 8ull * 1024ull * sizeof(float);
                    emit_nvfp4_m_ex(ib, k, &dl->v_proj, ctx_f16_va, vt, IK2_HIDDEN_DIM, 1024u, c,
                                    (l + 1u == IK2_DFLASH2_LAYERS));
                }
            }
            for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                const ik2_dflash2_layer_t *dl = &df->layers[l];
                uint64_t kt = k_tmp_va + (uint64_t)l * 8ull * 1024ull * sizeof(float);
                uint64_t vt = v_tmp_va + (uint64_t)l * 8ull * 1024ull * sizeof(float);
                uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
                uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
                uint64_t km0 = lk_base + (uint64_t)slot0 * tok_bytes;
                uint64_t vm0 = lv_base + (uint64_t)slot0 * tok_bytes;
                bool is_last = (l + 1u == IK2_DFLASH2_LAYERS);
                if (dl->k_norm_va) {
                    uint32_t ud_kr[10] = {
                        (uint32_t)(kt & 0xFFFFFFFFu),            (uint32_t)(kt >> 32),
                        (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                        (uint32_t)(km0 & 0xFFFFFFFFu),           (uint32_t)(km0 >> 32),
                        8u, pos0, IK2_ROPE_THETA_BITS, c
                    };
                    if (direct_v16 && is_last) pm4_dispatch_kernel_vmem(ib, &k->k_qwen3_qknorm_rope_f16_m, 8u, c, 1, 32, 1, 1, ud_kr, 10);
                    else                       pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_f16_m, 8u, c, 1, 32, 1, 1, ud_kr, 10);
                } else {
                    uint32_t ud_ck[5] = { (uint32_t)(kt & 0xFFFFFFFFu), (uint32_t)(kt >> 32), (uint32_t)(km0 & 0xFFFFFFFFu), (uint32_t)(km0 >> 32), c * 1024u };
                    if (direct_v16 && is_last) pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (c * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_ck, 5);
                    else                       pm4_dispatch_kernel_nobarrier(ib, &k->k_cast_f32_to_f16, (c * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_ck, 5);
                }
                if (!direct_v16) {
                    uint32_t ud_cv[5] = { (uint32_t)(vt & 0xFFFFFFFFu), (uint32_t)(vt >> 32), (uint32_t)(vm0 & 0xFFFFFFFFu), (uint32_t)(vm0 >> 32), c * 1024u };
                    if (is_last) pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (c * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_cv, 5);
                    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_cast_f32_to_f16, (c * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_cv, 5);
                }
            }
        } else {
            for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                const ik2_dflash2_layer_t *dl = &df->layers[l];
                uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
                uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
                uint64_t km0 = lk_base + (uint64_t)slot0 * tok_bytes;
                uint64_t vm0 = lv_base + (uint64_t)slot0 * tok_bytes;
                emit_nvfp4_m_ex(ib, k, &dl->k_proj, ctx_f16_va, km0, IK2_HIDDEN_DIM, 1024u, c, false);
                emit_nvfp4_m_ex(ib, k, &dl->v_proj, ctx_f16_va, vm0, IK2_HIDDEN_DIM, 1024u, c, (l + 1u == IK2_DFLASH2_LAYERS));
            }
            if (k->k_qwen3_qknorm_rope_m.code_bo.bo_handle) {
                bool any_knorm = false;
                for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                    if (df->layers[l].k_norm_va) any_knorm = true;
                }
                if (any_knorm) {
                    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
                        const ik2_dflash2_layer_t *dl = &df->layers[l];
                        if (!dl->k_norm_va) continue;
                        uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
                        uint64_t km = lk_base + (uint64_t)slot0 * tok_bytes;
                        uint32_t ud_kr[8] = {
                            (uint32_t)(km & 0xFFFFFFFFu),            (uint32_t)(km >> 32),
                            (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                            8u, pos0, IK2_ROPE_THETA_BITS, c
                        };
                        pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_m, 8u, c, 1, 32, 1, 1, ud_kr, 8);
                    }
                    pm4_cs_partial_flush_and_acquire(ib);
                }
            }
        }
        done += c;
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_block(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                           uint64_t df_scratch_va, uint32_t last_token_id,
                           uint32_t seq_pos, uint32_t ctx_len, uint32_t block_size,
                           bool use_shortlist) {
    if (!df || !df->loaded || block_size == 0 || block_size > 8u) return -EINVAL;
    uint64_t x_blk_va    = df_scratch_va + 0x00000ull; /* FP32[8, 2304] */
    uint64_t x_norm16_va = df_scratch_va + 0x18000ull; /* FP16[8, 2304] */
    uint64_t q_f32_va    = df_scratch_va + 0x23000ull; /* FP32[8, 4096] */
    uint64_t attn_o_va   = df_scratch_va + 0x57000ull; /* FP32[8, 4096] */
    uint64_t attn_o16_va = df_scratch_va + 0x77000ull; /* FP16[8, 4096] */
    uint64_t tmp_f32_va  = df_scratch_va + 0x87000ull; /* FP32[8, 2304] */
    uint64_t gate_f32_va = df_scratch_va + 0x99000ull; /* FP32[6912] */
    uint64_t up_f32_va   = df_scratch_va + 0xA1000ull; /* FP32[6912] */
    uint64_t inter16_va  = df_scratch_va + 0xA9000ull; /* FP16[6912] */

    /* 1. Embed block tokens: [last_token_id, MASK, MASK, ...] via target EXL3 K=4 embed */
    for (uint32_t m = 0; m < block_size; ++m) {
        uint32_t tid = (m == 0u) ? last_token_id : IK2_DFLASH_MASK_TOK;
        if (tid >= rt->vocab_size) tid = 0u;
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_emb[8] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM / 16u, tid
        };
        if (m + 1 < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        else                    pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
    }
    for (uint32_t m = 0; m < block_size; ++m) {
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_h[8] = {
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        if (m + 1 < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        else                    pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    }
    if (rt->embed_norm_va) {
        uint32_t ud_rn[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_rn, 9);
    }

    /* 2. 5 NVFP4 Qwen3 bidirectional drafter layers attending to FULL context KV [0..ctx_len-1] + block [ctx_len..+7] */
    if (ctx_len > rt->dflash_kv_cap) ctx_len = rt->dflash_kv_cap;
    uint32_t kv_len = ctx_len + block_size;
    uint64_t kv_stride = (uint64_t)(rt->dflash_kv_cap + 8u) * 1024ull * sizeof(float);
    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];
        uint64_t lk_base = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
        uint64_t lv_base = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
        uint64_t blk_k_va = lk_base + (uint64_t)ctx_len * 1024ull * sizeof(float);
        uint64_t blk_v_va = lv_base + (uint64_t)ctx_len * 1024ull * sizeof(float);

        uint32_t ud_in[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),       (uint32_t)(x_blk_va >> 32),
            (uint32_t)(dl->in_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->in_norm_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),    (uint32_t)(x_norm16_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_in, 9);

        for (uint32_t m = 0; m < block_size; ++m) {
            uint64_t xm = x_norm16_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(uint16_t);
            uint64_t qm = q_f32_va + (uint64_t)m * 4096ull * sizeof(float);
            uint64_t km = blk_k_va + (uint64_t)m * 1024ull * sizeof(float);
            uint64_t vm = blk_v_va + (uint64_t)m * 1024ull * sizeof(float);
            emit_nvfp4_ex(ib, k, &dl->q_proj, xm, qm, IK2_HIDDEN_DIM, 4096u, false);
            emit_nvfp4_ex(ib, k, &dl->k_proj, xm, km, IK2_HIDDEN_DIM, 1024u, false);
            emit_nvfp4_ex(ib, k, &dl->v_proj, xm, vm, IK2_HIDDEN_DIM, 1024u, (m + 1u == block_size));
        }

        /* QK-norm + half-split RoPE (theta=10000) on block Q & block K (context K already RoPE'd!) */
        if (dl->q_norm_va && dl->k_norm_va && k->k_qwen3_qknorm_rope_m.code_bo.bo_handle) {
            uint32_t ud_qr[8] = {
                (uint32_t)(q_f32_va & 0xFFFFFFFFu),      (uint32_t)(q_f32_va >> 32),
                (uint32_t)(dl->q_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->q_norm_va >> 32),
                32u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_m, 32u, block_size, 1, 32, 1, 1, ud_qr, 8);
            uint32_t ud_kr[8] = {
                (uint32_t)(blk_k_va & 0xFFFFFFFFu),      (uint32_t)(blk_k_va >> 32),
                (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                8u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_qwen3_qknorm_rope_m, 8u, block_size, 1, 32, 1, 1, ud_kr, 8);
        }
        uint32_t ud_ba[10] = {
            (uint32_t)(q_f32_va & 0xFFFFFFFFu),  (uint32_t)(q_f32_va >> 32),
            (uint32_t)(lk_base & 0xFFFFFFFFu),   (uint32_t)(lk_base >> 32),
            (uint32_t)(lv_base & 0xFFFFFFFFu),   (uint32_t)(lv_base >> 32),
            (uint32_t)(attn_o_va & 0xFFFFFFFFu), (uint32_t)(attn_o_va >> 32),
            block_size, kv_len
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_dflash2_bidir_attn, 32u, block_size, 1, 32, 1, 1, ud_ba, 10);

        uint32_t ud_co[5] = {
            (uint32_t)(attn_o_va & 0xFFFFFFFFu),   (uint32_t)(attn_o_va >> 32),
            (uint32_t)(attn_o16_va & 0xFFFFFFFFu), (uint32_t)(attn_o16_va >> 32),
            block_size * 4096u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (block_size * 4096u + 31u) / 32u, 1, 1, 32, 1, 1, ud_co, 5);
        for (uint32_t m = 0; m < block_size; ++m) {
            uint64_t om = attn_o16_va + (uint64_t)m * 4096ull * sizeof(uint16_t);
            uint64_t tm = tmp_f32_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
            emit_nvfp4_ex(ib, k, &dl->o_proj, om, tm, 4096u, IK2_HIDDEN_DIM, (m + 1u == block_size));
        }
        uint32_t ud_r1[8] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),   (uint32_t)(x_blk_va >> 32),
            (uint32_t)(tmp_f32_va & 0xFFFFFFFFu), (uint32_t)(tmp_f32_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),   (uint32_t)(x_blk_va >> 32),
            block_size * IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (block_size * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_r1, 8);

        /* Post-attn norm + NVFP4 SwiGLU MLP */
        uint32_t ud_pn[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),         (uint32_t)(x_blk_va >> 32),
            (uint32_t)(dl->post_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->post_norm_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),      (uint32_t)(x_norm16_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_pn, 9);
        for (uint32_t m = 0; m < block_size; ++m) {
            uint64_t xm = x_norm16_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(uint16_t);
            uint64_t tm = tmp_f32_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
            emit_nvfp4_ex(ib, k, &dl->gate_proj, xm, gate_f32_va, IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, false);
            emit_nvfp4_ex(ib, k, &dl->up_proj,   xm, up_f32_va,   IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, true);
            uint32_t ud_swi[7] = {
                (uint32_t)(gate_f32_va & 0xFFFFFFFFu), (uint32_t)(gate_f32_va >> 32),
                (uint32_t)(up_f32_va & 0xFFFFFFFFu),   (uint32_t)(up_f32_va >> 32),
                (uint32_t)(inter16_va & 0xFFFFFFFFu),  (uint32_t)(inter16_va >> 32),
                IK2_DFLASH2_INTER
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_mul, (IK2_DFLASH2_INTER + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 7);
            emit_nvfp4_ex(ib, k, &dl->down_proj, inter16_va, tm, IK2_DFLASH2_INTER, IK2_HIDDEN_DIM, true);
        }
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (block_size * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_r1, 8);
    }

    /* 4. Final norm + shared LM head (32K shortlist or full 201K) + 30.0 softcap for all block_size tokens */
    uint32_t ud_fn[9] = {
        (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
        (uint32_t)(df->final_norm_va & 0xFFFFFFFFu), (uint32_t)(df->final_norm_va >> 32),
        (uint32_t)(x_norm16_va & 0xFFFFFFFFu),       (uint32_t)(x_norm16_va >> 32),
        IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 0u
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_fn, 9);

    uint32_t out_n = (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0)
                         ? rt->shortlist_size : rt->vocab_size;
    if (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0) {
        uint32_t ud_sl[13] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),          (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu),    (uint32_t)(rt->logits_out_va >> 32),
            (uint32_t)(rt->shortlist_ids_va & 0xFFFFFFFFu), (uint32_t)(rt->shortlist_ids_va >> 32),
            IK2_HIDDEN_DIM / 128u, out_n, block_size
        };
        if (block_size >= 1u && block_size <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_shortlist_4row_m.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_4row_m, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 13);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_m, out_n, 1, 1, 32, 1, 1, ud_sl, 13);
        }
    } else {
        uint32_t ud_lm[11] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),          (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu),    (uint32_t)(rt->logits_out_va >> 32),
            IK2_HIDDEN_DIM / 128u, out_n, block_size
        };
        if (block_size >= 1u && block_size <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_gemm_4row_m.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_4row_m, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_lm, 11);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_lut_m, out_n, 1, 1, 32, 1, 1, ud_lm, 11);
        }
    }
    uint32_t ud_cap[4] = {
        (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu), (uint32_t)(rt->logits_out_va >> 32),
        out_n * block_size, IK2_LOGIT_CAP_BITS
    };
    const gfx_kernel_t *k_cap = k->k_aux_logit_softcap_f32.code_bo.bo_handle
                                    ? &k->k_aux_logit_softcap_f32 : &k->k_logit_softcap_f32;
    pm4_dispatch_kernel_vmem(ib, k_cap, (out_n * block_size + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_cache_mask_emb(pm4_ib_t *ib, const ik2_kernels_t *k,
                                    const ik2_runtime_t *rt, uint64_t df_scratch_va) {
    uint64_t dst_va = df_scratch_va + IK2_DF2_OFF_MASK_EMB;
    uint32_t tid = (IK2_DFLASH_MASK_TOK < rt->vocab_size) ? IK2_DFLASH_MASK_TOK : 0u;
    uint32_t ud_emb[8] = {
        (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
        (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
        (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
        IK2_HIDDEN_DIM / 16u, tid
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
    uint32_t ud_h[8] = {
        (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
        (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
        (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
        IK2_HIDDEN_DIM, 0u
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    if (rt->embed_norm_va) {
        uint32_t ud_rn[9] = {
            (uint32_t)(dst_va & 0xFFFFFFFFu),            (uint32_t)(dst_va >> 32),
            (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),            (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, 1u, 1, 1, 32, 1, 1, ud_rn, 9);
    }
    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_dflash2_embed_blk_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                          const ik2_runtime_t *rt, uint64_t df_scratch_va,
                                          uint32_t last_token_id, uint32_t block_size,
                                          ik2_retained_df2_ib_t *rec) {
    if (block_size == 0u || block_size > 8u) return -EINVAL;
    uint64_t x_blk_va = df_scratch_va + IK2_DF2_OFF_X_BLK;
    if (rt->dflash_mask_cached && k->k_sconv4_bulk_copy_vec4.code_bo.bo_handle && block_size >= 2u) {
        /* Embed ONLY slot 0 (last_token_id); broadcast precomputed MASK_TOK to slots 1..blk-1 in parallel! */
        uint32_t tid0 = (last_token_id < rt->vocab_size) ? last_token_id : 0u;
        uint32_t ud_emb[8] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),             (uint32_t)(x_blk_va >> 32),
            IK2_HIDDEN_DIM / 16u, tid0
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        if (rec) rec->off_embed_tok[0] = pm4_ib_last_user_data_dw(ib) + 7u;
        uint64_t dsc_va = df_scratch_va + IK2_DF2_OFF_MASK_DSC;
        uint32_t ud_cp[4] = {
            (uint32_t)(dsc_va & 0xFFFFFFFFu), (uint32_t)(dsc_va >> 32), block_size - 1u, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_bulk_copy_vec4, block_size - 1u, 1, 1, 64, 1, 1, ud_cp, 4);
        uint32_t ud_h[8] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),        (uint32_t)(x_blk_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),        (uint32_t)(x_blk_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        if (rt->embed_norm_va) {
            if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
                emit_rmsnorm_bf16w_h128_m(ib, k, x_blk_va, rt->embed_norm_va, 0ull,
                                          x_blk_va, 0ull, IK2_HIDDEN_DIM, 1u, 0u);
            } else {
                uint32_t ud_rn[9] = {
                    (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
                    (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
                    (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
                    IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, 1u, 1, 1, 32, 1, 1, ud_rn, 9);
            }
        }
        return ib->overflow ? -ENOSPC : 0;
    }
    for (uint32_t m = 0; m < block_size; ++m) {
        uint32_t tid = (m == 0u) ? last_token_id : IK2_DFLASH_MASK_TOK;
        if (tid >= rt->vocab_size) tid = 0u;
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_emb[8] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM / 16u, tid
        };
        if (m + 1u < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        else                     pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        if (rec && m == 0u) rec->off_embed_tok[0] = pm4_ib_last_user_data_dw(ib) + 7u;
    }
    for (uint32_t m = 0; m < block_size; ++m) {
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_h[8] = {
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        if (m + 1u < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        else                     pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    }
    if (rt->embed_norm_va) {
        uint32_t ud_rn[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_rn, 9);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_embed_blk(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint64_t df_scratch_va,
                               uint32_t last_token_id, uint32_t block_size) {
    return ik2_emit_dflash2_embed_blk_rec(ib, k, rt, df_scratch_va, last_token_id, block_size, NULL);
}

int ik2_emit_dflash2_norm_convproj(pm4_ib_t *ib, const ik2_kernels_t *k,
                                   uint64_t df_scratch_va, uint64_t norm_w_va,
                                   uint64_t conv_proj_va, uint32_t block_size) {
    if (block_size == 0u || block_size > 8u) return -EINVAL;
    uint64_t x_blk_va    = df_scratch_va + IK2_DF2_OFF_X_BLK;
    uint64_t x_norm32_va = df_scratch_va + IK2_DF2_OFF_X_NORM32;
    uint64_t conv_d_va   = df_scratch_va + IK2_DF2_OFF_CONV_D;
    if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
        emit_rmsnorm_bf16w_h128_m(ib, k, x_blk_va, norm_w_va, 0ull,
                                  x_norm32_va, 0ull, IK2_HIDDEN_DIM, block_size, 0u);
    } else {
        uint32_t ud_in[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),    (uint32_t)(x_blk_va >> 32),
            (uint32_t)(norm_w_va & 0xFFFFFFFFu),   (uint32_t)(norm_w_va >> 32),
            (uint32_t)(x_norm32_va & 0xFFFFFFFFu), (uint32_t)(x_norm32_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_in, 9);
    }
    if (conv_proj_va) {
        emit_bf16_gemm_m_ex(ib, k, conv_proj_va, x_norm32_va, 0ull, conv_d_va,
                            IK2_HIDDEN_DIM, 576u, 0u, block_size, true);
    }
    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_dflash2_layer_attn_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                           const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                           uint64_t df_scratch_va, uint32_t layer_idx,
                                           uint32_t seq_pos, uint32_t ctx_len, uint32_t block_size,
                                           ik2_retained_df2_ib_t *rec) {
    if (!df || !df->loaded || layer_idx >= IK2_DFLASH2_LAYERS || block_size == 0u || block_size > 8u) return -EINVAL;
    if (ctx_len > rt->dflash_kv_cap) ctx_len = rt->dflash_kv_cap;
    uint32_t kv_len = ctx_len + block_size;
    bool kv_f16 = (rt->dflash_kv_is_f16 && k->k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    uint64_t tok_bytes = kv_f16 ? (1024ull * sizeof(uint16_t)) : (1024ull * sizeof(float));
    uint64_t kv_stride = (uint64_t)(rt->dflash_kv_cap + 8u) * tok_bytes;
    const ik2_dflash2_layer_t *dl = &df->layers[layer_idx];
    uint64_t lk_base  = rt->dflash_kv_va + (uint64_t)(2u * layer_idx) * kv_stride;
    uint64_t lv_base  = rt->dflash_kv_va + (uint64_t)(2u * layer_idx + 1u) * kv_stride;
    uint64_t blk_k_va = lk_base + (uint64_t)ctx_len * tok_bytes;
    uint64_t blk_v_va = lv_base + (uint64_t)ctx_len * tok_bytes;

    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16;
    uint64_t q_f32_va    = df_scratch_va + IK2_DF2_OFF_Q_F32;
    uint64_t attn_o16_va = df_scratch_va + IK2_DF2_OFF_ATTN_O16;
    uint64_t tmp_f32_va  = df_scratch_va + IK2_DF2_OFF_TMP_F32;

    if (kv_f16) {
        /* Direct FP16 store on v_proj (bit-31 flag) eliminates cast_f32_to_f16 on V! */
        uint64_t k_tmp_va = df_scratch_va + IK2_DF2_OFF_GATE_F32;
        emit_nvfp4_m_ex(ib, k, &dl->q_proj, x_norm16_va, q_f32_va, IK2_HIDDEN_DIM, 4096u, block_size, false);
        emit_nvfp4_m_ex(ib, k, &dl->k_proj, x_norm16_va, k_tmp_va, IK2_HIDDEN_DIM, 1024u, block_size, false);
        if (k->k_nvfp4_gemm_m.code_bo.bo_handle) {
            emit_nvfp4_m_f16_ex(ib, k, &dl->v_proj, x_norm16_va, blk_v_va, IK2_HIDDEN_DIM, 1024u, block_size, true);
            if (rec) rec->off_v_dst[layer_idx] = pm4_ib_last_user_data_dw(ib) + 6u;
        } else {
            uint64_t v_tmp_va = df_scratch_va + IK2_DF2_OFF_UP_F32;
            emit_nvfp4_m_ex(ib, k, &dl->v_proj, x_norm16_va, v_tmp_va, IK2_HIDDEN_DIM, 1024u, block_size, true);
            uint32_t ud_cv[5] = { (uint32_t)(v_tmp_va & 0xFFFFFFFFu), (uint32_t)(v_tmp_va >> 32), (uint32_t)(blk_v_va & 0xFFFFFFFFu), (uint32_t)(blk_v_va >> 32), block_size * 1024u };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_cast_f32_to_f16, (block_size * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_cv, 5);
            if (rec) rec->off_v_dst[layer_idx] = pm4_ib_last_user_data_dw(ib) + 2u;
        }
        if (dl->q_norm_va && k->k_qwen3_qknorm_rope_m.code_bo.bo_handle) {
            uint32_t ud_qr[8] = {
                (uint32_t)(q_f32_va & 0xFFFFFFFFu),      (uint32_t)(q_f32_va >> 32),
                (uint32_t)(dl->q_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->q_norm_va >> 32),
                32u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_m, 32u, block_size, 1, 32, 1, 1, ud_qr, 8);
            if (rec) rec->off_q_pos[layer_idx] = pm4_ib_last_user_data_dw(ib) + 5u;
        }
        if (dl->k_norm_va) {
            uint32_t ud_kr[10] = {
                (uint32_t)(k_tmp_va & 0xFFFFFFFFu),      (uint32_t)(k_tmp_va >> 32),
                (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                (uint32_t)(blk_k_va & 0xFFFFFFFFu),      (uint32_t)(blk_k_va >> 32),
                8u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_qwen3_qknorm_rope_f16_m, 8u, block_size, 1, 32, 1, 1, ud_kr, 10);
            if (rec) {
                uint32_t u0 = pm4_ib_last_user_data_dw(ib);
                rec->off_k_dst[layer_idx] = u0 + 4u;
                rec->off_k_pos[layer_idx] = u0 + 7u;
            }
        } else {
            uint32_t ud_ck[5] = { (uint32_t)(k_tmp_va & 0xFFFFFFFFu), (uint32_t)(k_tmp_va >> 32), (uint32_t)(blk_k_va & 0xFFFFFFFFu), (uint32_t)(blk_k_va >> 32), block_size * 1024u };
            pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (block_size * 1024u + 31u) / 32u, 1, 1, 32, 1, 1, ud_ck, 5);
            if (rec) rec->off_k_dst[layer_idx] = pm4_ib_last_user_data_dw(ib) + 2u;
        }
    } else {
        /* Batched M-token Q, K, V projections (1x weight load across all block_size tokens!) */
        emit_nvfp4_m_ex(ib, k, &dl->q_proj, x_norm16_va, q_f32_va, IK2_HIDDEN_DIM, 4096u, block_size, false);
        emit_nvfp4_m_ex(ib, k, &dl->k_proj, x_norm16_va, blk_k_va, IK2_HIDDEN_DIM, 1024u, block_size, false);
        if (rec) rec->off_k_dst[layer_idx] = pm4_ib_last_user_data_dw(ib) + 6u;
        emit_nvfp4_m_ex(ib, k, &dl->v_proj, x_norm16_va, blk_v_va, IK2_HIDDEN_DIM, 1024u, block_size, true);
        if (rec) rec->off_v_dst[layer_idx] = pm4_ib_last_user_data_dw(ib) + 6u;
        if (dl->q_norm_va && dl->k_norm_va && k->k_qwen3_qknorm_rope_m.code_bo.bo_handle) {
            uint32_t ud_qr[8] = {
                (uint32_t)(q_f32_va & 0xFFFFFFFFu),      (uint32_t)(q_f32_va >> 32),
                (uint32_t)(dl->q_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->q_norm_va >> 32),
                32u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_qwen3_qknorm_rope_m, 32u, block_size, 1, 32, 1, 1, ud_qr, 8);
            if (rec) rec->off_q_pos[layer_idx] = pm4_ib_last_user_data_dw(ib) + 5u;
            uint32_t ud_kr[8] = {
                (uint32_t)(blk_k_va & 0xFFFFFFFFu),      (uint32_t)(blk_k_va >> 32),
                (uint32_t)(dl->k_norm_va & 0xFFFFFFFFu), (uint32_t)(dl->k_norm_va >> 32),
                8u, seq_pos, IK2_ROPE_THETA_BITS, block_size
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_qwen3_qknorm_rope_m, 8u, block_size, 1, 32, 1, 1, ud_kr, 8);
            if (rec) {
                uint32_t u0 = pm4_ib_last_user_data_dw(ib);
                rec->off_k_dst2[layer_idx] = u0 + 0u;
                rec->off_k_pos[layer_idx]  = u0 + 5u;
            }
        }
    }
    uint32_t ud_ba[10] = {
        (uint32_t)(q_f32_va & 0xFFFFFFFFu),    (uint32_t)(q_f32_va >> 32),
        (uint32_t)(lk_base & 0xFFFFFFFFu),     (uint32_t)(lk_base >> 32),
        (uint32_t)(lv_base & 0xFFFFFFFFu),     (uint32_t)(lv_base >> 32),
        (uint32_t)(attn_o16_va & 0xFFFFFFFFu), (uint32_t)(attn_o16_va >> 32),
        block_size | 0x80000000u, kv_f16 ? (kv_len | 0x80000000u) : kv_len
    };
    if (kv_f16 && k->k_dflash2_bidir_attn_gqa4_f16.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_dflash2_bidir_attn_gqa4_f16, 8u, (block_size + 7u) / 8u, 1, 256, 1, 1, ud_ba, 10);
    } else {
        pm4_dispatch_kernel_vmem(ib, &k->k_dflash2_bidir_attn, 32u, block_size, 1, 32, 1, 1, ud_ba, 10);
    }
    if (rec) rec->off_kv_len[layer_idx] = pm4_ib_last_user_data_dw(ib) + 9u;
    emit_nvfp4_m_ex(ib, k, &dl->o_proj, attn_o16_va, tmp_f32_va, 4096u, IK2_HIDDEN_DIM, block_size, true);
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_layer_attn(pm4_ib_t *ib, const ik2_kernels_t *k,
                                const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                uint64_t df_scratch_va, uint32_t layer_idx,
                                uint32_t seq_pos, uint32_t ctx_len, uint32_t block_size) {
    return ik2_emit_dflash2_layer_attn_rec(ib, k, rt, df, df_scratch_va, layer_idx,
                                           seq_pos, ctx_len, block_size, NULL);
}

int ik2_emit_dflash2_layer_mlp(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_dflash2_weights_t *df, uint64_t df_scratch_va,
                               uint32_t layer_idx, uint32_t block_size) {
    if (!df || !df->loaded || layer_idx >= IK2_DFLASH2_LAYERS || block_size == 0u || block_size > 8u) return -EINVAL;
    const ik2_dflash2_layer_t *dl = &df->layers[layer_idx];
    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16;
    uint64_t tmp_f32_va  = df_scratch_va + IK2_DF2_OFF_TMP_F32;
    uint64_t gate_f32_va = df_scratch_va + IK2_DF2_OFF_GATE_F32;
    uint64_t up_f32_va   = df_scratch_va + IK2_DF2_OFF_UP_F32;
    uint64_t inter16_va  = df_scratch_va + IK2_DF2_OFF_INTER16;
    /* Fused NVFP4 gate_proj + up_proj + SiLU*up -> direct FP16 (1 dispatch vs 3!) */
    if (k->k_nvfp4_gate_up_swiglu_f16_m.code_bo.bo_handle && block_size >= 1u && block_size <= 8u) {
        uint32_t ud_gus[16] = {
            (uint32_t)(dl->gate_proj.w_va & 0xFFFFFFFFu), (uint32_t)(dl->gate_proj.w_va >> 32),
            (uint32_t)(dl->gate_proj.s_va & 0xFFFFFFFFu), (uint32_t)(dl->gate_proj.s_va >> 32),
            (uint32_t)(dl->up_proj.w_va & 0xFFFFFFFFu),   (uint32_t)(dl->up_proj.w_va >> 32),
            (uint32_t)(dl->up_proj.s_va & 0xFFFFFFFFu),   (uint32_t)(dl->up_proj.s_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),        (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(inter16_va & 0xFFFFFFFFu),         (uint32_t)(inter16_va >> 32),
            (IK2_HIDDEN_DIM / 16u) | (block_size << 24), IK2_DFLASH2_INTER,
            dl->gate_proj.scale2_bits, dl->up_proj.scale2_bits
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_nvfp4_gate_up_swiglu_f16_m, (IK2_DFLASH2_INTER + 7u) / 8u, 1, 1, 128, 1, 1, ud_gus, 16);
    } else {
        emit_nvfp4_m_ex(ib, k, &dl->gate_proj, x_norm16_va, gate_f32_va, IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, block_size, false);
        emit_nvfp4_m_ex(ib, k, &dl->up_proj,   x_norm16_va, up_f32_va,   IK2_HIDDEN_DIM, IK2_DFLASH2_INTER, block_size, true);
        uint32_t total_inter = block_size * IK2_DFLASH2_INTER;
        uint32_t ud_swi[7] = {
            (uint32_t)(gate_f32_va & 0xFFFFFFFFu), (uint32_t)(gate_f32_va >> 32),
            (uint32_t)(up_f32_va & 0xFFFFFFFFu),   (uint32_t)(up_f32_va >> 32),
            (uint32_t)(inter16_va & 0xFFFFFFFFu),  (uint32_t)(inter16_va >> 32),
            total_inter
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_mul, (total_inter + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 7);
    }
    emit_nvfp4_m_ex(ib, k, &dl->down_proj, inter16_va, tmp_f32_va, IK2_DFLASH2_INTER, IK2_HIDDEN_DIM, block_size, true);
    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_dflash2_unembed_blk_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                           const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                           uint64_t df_scratch_va, uint32_t block_size,
                                           uint32_t m_start, bool use_shortlist) {
    if (!df || !df->loaded || block_size == 0u || block_size > 8u || m_start >= block_size) return -EINVAL;
    uint32_t m_cnt   = block_size - m_start;
    bool can_d2      = (rt->use_d2_draft && rt->d2_lm_codes_va && rt->d2_lm_scales_va &&
                        k->k_d2_gemm_m.code_bo.bo_handle && m_cnt >= 1u && m_cnt <= 8u);
    bool can_nv_sl   = (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va &&
                        k->k_nvfp4_shortlist_4row_m.code_bo.bo_handle != NULL);
    bool want_sl     = (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0u &&
                        (!rt->lm_head_nvfp4 || can_nv_sl || (can_d2 && rt->d2_lm_n == rt->shortlist_size)));
    uint32_t out_n   = want_sl
                           ? rt->shortlist_size
                           : ((rt->vocab_size > 200056u) ? 200056u : rt->vocab_size);
    uint64_t x_blk_va    = df_scratch_va + IK2_DF2_OFF_X_BLK    + (uint64_t)m_start * IK2_HIDDEN_DIM * sizeof(float);
    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16 + (uint64_t)m_start * IK2_HIDDEN_DIM * sizeof(uint16_t);
    uint64_t log_dst_va  = rt->logits_out_va + (uint64_t)m_start * (uint64_t)out_n * sizeof(float);
    if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
        emit_rmsnorm_bf16w_h128_m(ib, k, x_blk_va, df->final_norm_va, 0ull,
                                  x_norm16_va, 0ull, IK2_HIDDEN_DIM, m_cnt, 1u);
    } else {
        uint32_t ud_fn[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            (uint32_t)(df->final_norm_va & 0xFFFFFFFFu), (uint32_t)(df->final_norm_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),       (uint32_t)(x_norm16_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, m_cnt, 1, 1, 32, 1, 1, ud_fn, 9);
    }

    bool has_sel = (df->selector_hidden_proj.w_va != 0ull);
    if (has_sel) {
        /* 37th NVFP4 module: H(h_t) [m_cnt, 256] overlapped with lm_head_fp8! */
        emit_nvfp4_m_ex(ib, k, &df->selector_hidden_proj, x_norm16_va,
                        df_scratch_va + IK2_DF2_OFF_SEL_H, IK2_HIDDEN_DIM, 256u, m_cnt, false);
    }

    if (can_d2 && rt->d2_lm_n == out_n) {
        /* Task 8B: D2 2.5-bpw Draft LM Head (23.59 MB vs 75.5 MB = 3.2x smaller!) */
        uint32_t ud_d2[11] = {
            (uint32_t)(rt->d2_lm_codes_va & 0xFFFFFFFFu),  (uint32_t)(rt->d2_lm_codes_va >> 32),
            (uint32_t)(rt->d2_lm_scales_va & 0xFFFFFFFFu), (uint32_t)(rt->d2_lm_scales_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),         (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(log_dst_va & 0xFFFFFFFFu),          (uint32_t)(log_dst_va >> 32),
            IK2_HIDDEN_DIM / 32u, out_n, m_cnt
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_d2_gemm_m, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_d2, 11);
    } else if (can_nv_sl && want_sl) {
        emit_nvfp4_shortlist_m(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                               x_norm16_va, log_dst_va, rt->shortlist_ids_va,
                               IK2_HIDDEN_DIM, out_n, m_cnt, rt->lm_head_nvfp4_gs_bits, true);
    } else if (!rt->lm_head_nvfp4 && want_sl) {
        uint32_t ud_sl[13] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),          (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(log_dst_va & 0xFFFFFFFFu),           (uint32_t)(log_dst_va >> 32),
            (uint32_t)(rt->shortlist_ids_va & 0xFFFFFFFFu), (uint32_t)(rt->shortlist_ids_va >> 32),
            IK2_HIDDEN_DIM / 128u, out_n, m_cnt
        };
        if (m_cnt >= 1u && m_cnt <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_shortlist_4row_m.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_4row_m, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 13);
        } else if (m_cnt >= 2u && k->k_block_fp8_shortlist_lut_tiled.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_tiled, (out_n + 3u) / 4u, 1, 1, 128, 1, 1, ud_sl, 13);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_m, out_n, 1, 1, 32, 1, 1, ud_sl, 13);
        }
    } else if (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                              x_norm16_va, log_dst_va, IK2_HIDDEN_DIM, out_n, m_cnt,
                              rt->lm_head_nvfp4_gs_bits, true);
    } else {
        uint32_t ud_lm[11] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(x_norm16_va & 0xFFFFFFFFu),          (uint32_t)(x_norm16_va >> 32),
            (uint32_t)(log_dst_va & 0xFFFFFFFFu),           (uint32_t)(log_dst_va >> 32),
            IK2_HIDDEN_DIM / 128u, out_n, m_cnt
        };
        if (m_cnt >= 1u && m_cnt <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_gemm_4row_m.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_4row_m, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_lm, 11);
        } else if (m_cnt >= 2u && k->k_block_fp8_gemm_lut_tiled.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_lut_tiled, (out_n + 3u) / 4u, 1, 1, 128, 1, 1, ud_lm, 11);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_lut_m, out_n, 1, 1, 32, 1, 1, ud_lm, 11);
        }
    }
    if (!has_sel) {
        /* Only apply pre-selector softcap when selector is absent; selector_softcap_mode="after_correction" */
        uint32_t ud_cap[4] = {
            (uint32_t)(log_dst_va & 0xFFFFFFFFu), (uint32_t)(log_dst_va >> 32),
            out_n * m_cnt, IK2_LOGIT_CAP_BITS
        };
        const gfx_kernel_t *k_cap = k->k_aux_logit_softcap_f32.code_bo.bo_handle
                                        ? &k->k_aux_logit_softcap_f32 : &k->k_logit_softcap_f32;
        pm4_dispatch_kernel_vmem(ib, k_cap, (out_n * m_cnt + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);
    }
    if (rt->logits_stats_va) {
        uint64_t stats_dst_va = rt->logits_stats_va + (uint64_t)m_start * sizeof(ik2_logits_stats_t);
        emit_logits_topk_stats_m(ib, k, log_dst_va, stats_dst_va, out_n, m_cnt, 16u);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_unembed_blk(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                 uint64_t df_scratch_va, uint32_t block_size,
                                 bool use_shortlist) {
    /* Slot 0 is the known root token; only draft slots 1..block_size-1 need logits! */
    uint32_t m_start = (block_size >= 2u) ? 1u : 0u;
    return ik2_emit_dflash2_unembed_blk_ex(ib, k, rt, df, df_scratch_va, block_size, m_start, use_shortlist);
}

static void emit_df2_conv2_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                             uint64_t x_va, uint64_t delta_va, uint64_t base_k_va,
                             uint64_t out_va, uint32_t D, uint32_t blk, uint32_t flags) {
    uint32_t ud[11] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),      (uint32_t)(x_va >> 32),
        (uint32_t)(delta_va & 0xFFFFFFFFu),  (uint32_t)(delta_va >> 32),
        (uint32_t)(base_k_va & 0xFFFFFFFFu), (uint32_t)(base_k_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),    (uint32_t)(out_va >> 32),
        D, blk, flags
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_df2_conv2_m, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 11);
}

static int ik2_emit_dflash2_embed_prefix_blk_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                                 const ik2_runtime_t *rt, uint64_t df_scratch_va,
                                                 const uint32_t *prefix_toks, uint32_t n_prefix,
                                                 uint32_t block_size, ik2_retained_df2_ib_t *rec) {
    if (block_size == 0u || block_size > 8u || n_prefix == 0u || n_prefix >= block_size) return -EINVAL;
    uint64_t x_blk_va = df_scratch_va + IK2_DF2_OFF_X_BLK;
    if (rt->dflash_mask_cached && k->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
        /* Embed prefix_toks[0..n_prefix-1]; broadcast cached MASK_TOK into slots n_prefix..blk-1 in parallel! */
        for (uint32_t m = 0u; m < n_prefix; ++m) {
            uint32_t tid = (prefix_toks[m] < rt->vocab_size) ? prefix_toks[m] : 0u;
            uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
            uint32_t ud_emb[8] = {
                (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
                (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
                (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
                IK2_HIDDEN_DIM / 16u, tid
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
            if (rec && m < 8u) rec->off_embed_tok[m] = pm4_ib_last_user_data_dw(ib) + 7u;
        }
        /* Descriptors at IK2_DF2_OFF_MASK_DSC[m-1] copy MASK_EMB -> slot m (for m = 1..7) */
        uint64_t dsc_va = df_scratch_va + IK2_DF2_OFF_MASK_DSC + (uint64_t)(n_prefix - 1u) * sizeof(ik2_sconv_copy_desc_t);
        uint32_t n_mask = block_size - n_prefix;
        uint32_t ud_cp[4] = {
            (uint32_t)(dsc_va & 0xFFFFFFFFu), (uint32_t)(dsc_va >> 32), n_mask, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_bulk_copy_vec4, n_mask, 1, 1, 64, 1, 1, ud_cp, 4);
        for (uint32_t m = 0u; m < n_prefix; ++m) {
            uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
            uint32_t ud_h[8] = {
                (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
                (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
                (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
                IK2_HIDDEN_DIM, 0u
            };
            if (m + 1u < n_prefix) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
            else                   pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        }
        if (rt->embed_norm_va) {
            if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
                emit_rmsnorm_bf16w_h128_m(ib, k, x_blk_va, rt->embed_norm_va, 0ull,
                                          x_blk_va, 0ull, IK2_HIDDEN_DIM, n_prefix, 0u);
            } else {
                uint32_t ud_rn[9] = {
                    (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
                    (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
                    (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
                    IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
                };
                pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, n_prefix, 1, 1, 32, 1, 1, ud_rn, 9);
            }
        }
        return ib->overflow ? -ENOSPC : 0;
    }
    for (uint32_t m = 0u; m < block_size; ++m) {
        uint32_t tid = (m < n_prefix) ? prefix_toks[m] : IK2_DFLASH_MASK_TOK;
        if (tid >= rt->vocab_size) tid = 0u;
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_emb[8] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM / 16u, tid
        };
        if (m + 1u < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        else                     pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        if (rec && m < n_prefix && m < 8u) rec->off_embed_tok[m] = pm4_ib_last_user_data_dw(ib) + 7u;
    }
    for (uint32_t m = 0u; m < block_size; ++m) {
        uint64_t dst_va = x_blk_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_h[8] = {
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        if (m + 1u < block_size) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        else                     pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    }
    if (rt->embed_norm_va) {
        uint32_t ud_rn[9] = {
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            (uint32_t)(rt->embed_norm_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_norm_va >> 32),
            (uint32_t)(x_blk_va & 0xFFFFFFFFu),          (uint32_t)(x_blk_va >> 32),
            IK2_HIDDEN_DIM, IK2_RMS_EPS_BITS, 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_rmsnorm_bf16w_m, block_size, 1, 1, 32, 1, 1, ud_rn, 9);
    }
    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_dflash2_embed_prefix_blk(pm4_ib_t *ib, const ik2_kernels_t *k,
                                             const ik2_runtime_t *rt, uint64_t df_scratch_va,
                                             const uint32_t *prefix_toks, uint32_t n_prefix,
                                             uint32_t block_size) {
    return ik2_emit_dflash2_embed_prefix_blk_rec(ib, k, rt, df_scratch_va, prefix_toks, n_prefix, block_size, NULL);
}

int ik2_emit_dflash2_block_conv1ib_prefix(pm4_ib_t *ib, const ik2_kernels_t *k,
                                          const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                          uint64_t df_scratch_va, const uint32_t *prefix_toks,
                                          uint32_t n_prefix, uint32_t seq_pos, uint32_t ctx_len,
                                          uint32_t block_size, bool use_shortlist) {
    if (!df || !df->loaded || !k->k_df2_conv2_m.code_bo.bo_handle ||
        block_size == 0u || block_size > 8u || n_prefix == 0u || n_prefix >= block_size) {
        return -EINVAL;
    }
    uint64_t x_blk_va    = df_scratch_va + IK2_DF2_OFF_X_BLK;
    uint64_t x_norm32_va = df_scratch_va + IK2_DF2_OFF_X_NORM32;
    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16;
    uint64_t conv_d_va   = df_scratch_va + IK2_DF2_OFF_CONV_D;
    uint64_t tmp_f32_va  = df_scratch_va + IK2_DF2_OFF_TMP_F32;

    int r = ik2_emit_dflash2_embed_prefix_blk(ib, k, rt, df_scratch_va, prefix_toks, n_prefix, block_size);
    if (r != 0) return r;

    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];
        uint64_t ad_va = dl->attn_conv_proj_va ? conv_d_va : 0ull;
        uint64_t md_va = dl->mlp_conv_proj_va  ? conv_d_va : 0ull;

        if ((r = ik2_emit_dflash2_norm_convproj(ib, k, df_scratch_va, dl->in_norm_va,
                                                dl->attn_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, x_norm32_va, ad_va, dl->attn_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_attn(ib, k, rt, df, df_scratch_va, l,
                                             seq_pos, ctx_len, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, tmp_f32_va, ad_va, dl->attn_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);

        if ((r = ik2_emit_dflash2_norm_convproj(ib, k, df_scratch_va, dl->post_norm_va,
                                                dl->mlp_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, x_norm32_va, md_va, dl->mlp_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_mlp(ib, k, df, df_scratch_va, l, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, tmp_f32_va, md_va, dl->mlp_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);
    }

    if ((r = ik2_emit_dflash2_unembed_blk_ex(ib, k, rt, df, df_scratch_va, block_size, n_prefix, use_shortlist)) != 0) return r;
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_dflash2_block_conv1ib(pm4_ib_t *ib, const ik2_kernels_t *k,
                                   const ik2_runtime_t *rt, const ik2_dflash2_weights_t *df,
                                   uint64_t df_scratch_va, uint32_t cur_tok,
                                   uint32_t seq_pos, uint32_t ctx_len,
                                   uint32_t block_size, bool use_shortlist) {
    if (!df || !df->loaded || !k->k_df2_conv2_m.code_bo.bo_handle || block_size == 0u || block_size > 8u) {
        return -EINVAL;
    }
    uint64_t x_blk_va    = df_scratch_va + IK2_DF2_OFF_X_BLK;
    uint64_t x_norm32_va = df_scratch_va + IK2_DF2_OFF_X_NORM32;
    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16;
    uint64_t conv_d_va   = df_scratch_va + IK2_DF2_OFF_CONV_D;
    uint64_t tmp_f32_va  = df_scratch_va + IK2_DF2_OFF_TMP_F32;

    int r = ik2_emit_dflash2_embed_blk(ib, k, rt, df_scratch_va, cur_tok, block_size);
    if (r != 0) return r;

    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];
        uint64_t ad_va = dl->attn_conv_proj_va ? conv_d_va : 0ull;
        uint64_t md_va = dl->mlp_conv_proj_va  ? conv_d_va : 0ull;

        if ((r = ik2_emit_dflash2_norm_convproj(ib, k, df_scratch_va, dl->in_norm_va,
                                                dl->attn_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, x_norm32_va, ad_va, dl->attn_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_attn(ib, k, rt, df, df_scratch_va, l,
                                             seq_pos, ctx_len, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, tmp_f32_va, ad_va, dl->attn_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);

        if ((r = ik2_emit_dflash2_norm_convproj(ib, k, df_scratch_va, dl->post_norm_va,
                                                dl->mlp_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, x_norm32_va, md_va, dl->mlp_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_mlp(ib, k, df, df_scratch_va, l, block_size)) != 0) return r;
        emit_df2_conv2_m(ib, k, tmp_f32_va, md_va, dl->mlp_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);
    }

    if ((r = ik2_emit_dflash2_unembed_blk(ib, k, rt, df, df_scratch_va, block_size, use_shortlist)) != 0) return r;
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_build_retained_df2_ib(ik2_retained_df2_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                              const ik2_kernels_t *k, const ik2_runtime_t *rt,
                              const ik2_dflash2_weights_t *df, uint64_t df_scratch_va,
                              const uint32_t *prefix_toks, uint32_t n_prefix,
                              uint32_t seq_pos, uint32_t ctx_len,
                              uint32_t block_size, bool use_shortlist) {
    if (!ret || !ib_backing || ib_cap_dw == 0u || !k || !rt || !df || !df->loaded || !prefix_toks ||
        !k->k_df2_conv2_m.code_bo.bo_handle || block_size == 0u || block_size > 8u ||
        n_prefix == 0u || (n_prefix > 1u && n_prefix >= block_size)) {
        return -EINVAL;
    }
    memset(ret, 0, sizeof(*ret));
    pm4_ib_init(&ret->ib, ib_backing, ib_cap_dw);

    uint64_t x_blk_va    = df_scratch_va + IK2_DF2_OFF_X_BLK;
    uint64_t x_norm32_va = df_scratch_va + IK2_DF2_OFF_X_NORM32;
    uint64_t x_norm16_va = df_scratch_va + IK2_DF2_OFF_X_NORM16;
    uint64_t conv_d_va   = df_scratch_va + IK2_DF2_OFF_CONV_D;
    uint64_t tmp_f32_va  = df_scratch_va + IK2_DF2_OFF_TMP_F32;

    int r = (n_prefix == 1u)
                ? ik2_emit_dflash2_embed_blk_rec(&ret->ib, k, rt, df_scratch_va, prefix_toks[0], block_size, ret)
                : ik2_emit_dflash2_embed_prefix_blk_rec(&ret->ib, k, rt, df_scratch_va, prefix_toks, n_prefix, block_size, ret);
    if (r != 0) return r;

    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];
        uint64_t ad_va = dl->attn_conv_proj_va ? conv_d_va : 0ull;
        uint64_t md_va = dl->mlp_conv_proj_va  ? conv_d_va : 0ull;

        if ((r = ik2_emit_dflash2_norm_convproj(&ret->ib, k, df_scratch_va, dl->in_norm_va,
                                                dl->attn_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(&ret->ib, k, x_norm32_va, ad_va, dl->attn_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_attn_rec(&ret->ib, k, rt, df, df_scratch_va, l,
                                                 seq_pos, ctx_len, block_size, ret)) != 0) return r;
        emit_df2_conv2_m(&ret->ib, k, tmp_f32_va, ad_va, dl->attn_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);

        if ((r = ik2_emit_dflash2_norm_convproj(&ret->ib, k, df_scratch_va, dl->post_norm_va,
                                                dl->mlp_conv_proj_va, block_size)) != 0) return r;
        emit_df2_conv2_m(&ret->ib, k, x_norm32_va, md_va, dl->mlp_conv_base_va, x_norm16_va,
                         IK2_HIDDEN_DIM, block_size, 0u);
        if ((r = ik2_emit_dflash2_layer_mlp(&ret->ib, k, df, df_scratch_va, l, block_size)) != 0) return r;
        emit_df2_conv2_m(&ret->ib, k, tmp_f32_va, md_va, dl->mlp_conv_base_va, x_blk_va,
                         IK2_HIDDEN_DIM, block_size, 1u);
    }

    uint32_t m_start = (n_prefix == 1u) ? ((block_size >= 2u) ? 1u : 0u) : n_prefix;
    if ((r = ik2_emit_dflash2_unembed_blk_ex(&ret->ib, k, rt, df, df_scratch_va, block_size, m_start, use_shortlist)) != 0) return r;
    if (ret->ib.overflow) return -ENOSPC;

    ret->block_size         = block_size;
    ret->n_prefix           = n_prefix;
    ret->use_shortlist      = use_shortlist;
    ret->kv_f16             = (rt->dflash_kv_is_f16 && k->k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    ret->dflash_mask_cached = rt->dflash_mask_cached;
    ret->d2_active          = (rt->use_d2_draft && rt->d2_lm_codes_va != 0ull && rt->d2_lm_scales_va != 0ull);
    ret->lm_head_nvfp4      = rt->lm_head_nvfp4;
    ret->df_scratch_va      = df_scratch_va;
    ret->valid              = true;
    return 0;
}

void ik2_patch_retained_df2_ib(ik2_retained_df2_ib_t *ret, const ik2_runtime_t *rt,
                               const uint32_t *prefix_toks, uint32_t seq_pos, uint32_t ctx_len) {
    if (!ret || !ret->valid || !rt || !prefix_toks) return;
    if (ctx_len > rt->dflash_kv_cap) ctx_len = rt->dflash_kv_cap;
    for (uint32_t m = 0u; m < ret->n_prefix && m < 8u; ++m) {
        uint32_t tid = (prefix_toks[m] < rt->vocab_size) ? prefix_toks[m] : 0u;
        if (ret->off_embed_tok[m] != 0u) {
            pm4_ib_patch_u32(&ret->ib, ret->off_embed_tok[m], tid);
        }
    }
    uint32_t kv_len    = ctx_len + ret->block_size;
    uint32_t kv_len_dw = ret->kv_f16 ? (kv_len | 0x80000000u) : kv_len;
    uint64_t tok_bytes = ret->kv_f16 ? (1024ull * sizeof(uint16_t)) : (1024ull * sizeof(float));
    uint64_t kv_stride = (uint64_t)(rt->dflash_kv_cap + 8u) * tok_bytes;
    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        uint64_t lk_base  = rt->dflash_kv_va + (uint64_t)(2u * l) * kv_stride;
        uint64_t lv_base  = rt->dflash_kv_va + (uint64_t)(2u * l + 1u) * kv_stride;
        uint64_t blk_k_va = lk_base + (uint64_t)ctx_len * tok_bytes;
        uint64_t blk_v_va = lv_base + (uint64_t)ctx_len * tok_bytes;
        if (ret->off_v_dst[l] != 0u) {
            pm4_ib_patch_u32(&ret->ib, ret->off_v_dst[l],      (uint32_t)(blk_v_va & 0xFFFFFFFFu));
            pm4_ib_patch_u32(&ret->ib, ret->off_v_dst[l] + 1u, (uint32_t)(blk_v_va >> 32));
        }
        if (ret->off_k_dst[l] != 0u) {
            pm4_ib_patch_u32(&ret->ib, ret->off_k_dst[l],      (uint32_t)(blk_k_va & 0xFFFFFFFFu));
            pm4_ib_patch_u32(&ret->ib, ret->off_k_dst[l] + 1u, (uint32_t)(blk_k_va >> 32));
        }
        if (ret->off_k_dst2[l] != 0u) {
            pm4_ib_patch_u32(&ret->ib, ret->off_k_dst2[l],      (uint32_t)(blk_k_va & 0xFFFFFFFFu));
            pm4_ib_patch_u32(&ret->ib, ret->off_k_dst2[l] + 1u, (uint32_t)(blk_k_va >> 32));
        }
        if (ret->off_q_pos[l] != 0u)  pm4_ib_patch_u32(&ret->ib, ret->off_q_pos[l], seq_pos);
        if (ret->off_k_pos[l] != 0u)  pm4_ib_patch_u32(&ret->ib, ret->off_k_pos[l], seq_pos);
        if (ret->off_kv_len[l] != 0u) pm4_ib_patch_u32(&ret->ib, ret->off_kv_len[l], kv_len_dw);
    }
}

static void emit_rmsnorm_bf16w_m(pm4_ib_t *ib, const gfx_kernel_t *k,
                                 uint64_t x_va, uint64_t w_va, uint64_t y_va,
                                 uint32_t D, uint32_t out_f32, uint32_t M) {
    uint32_t ud[9] = {
        (uint32_t)(x_va & 0xFFFFFFFFu), (uint32_t)(x_va >> 32),
        (uint32_t)(w_va & 0xFFFFFFFFu), (uint32_t)(w_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu), (uint32_t)(y_va >> 32),
        D, IK2_RMS_EPS_BITS, out_f32
    };
    pm4_dispatch_kernel_vmem(ib, k, M, 1, 1, 32, 1, 1, ud, 9);
}

static void emit_block_fp8_m_ex_dp4a(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     uint64_t w_va, uint64_t scale_va,
                                     uint64_t x_va, uint64_t y_va,
                                     uint32_t K_dim, uint32_t N_dim, uint32_t M,
                                     bool use_dp4a, bool barrier) {
    uint32_t ud[11] = {
        (uint32_t)(w_va & 0xFFFFFFFFu),     (uint32_t)(w_va >> 32),
        (uint32_t)(scale_va & 0xFFFFFFFFu), (uint32_t)(scale_va >> 32),
        (uint32_t)(x_va & 0xFFFFFFFFu),     (uint32_t)(x_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),     (uint32_t)(y_va >> 32),
        K_dim / 128u, N_dim, M
    };
    if (use_dp4a && M > 32u && (N_dim % 128u) == 0u && (K_dim % 128u) == 0u &&
        k->k_block_fp8_gemm_dp4a_64x128.code_bo.bo_handle) {
        uint32_t gx_d = N_dim / 128u;
        uint32_t gy_d = (M + 63u) / 64u;
        if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemm_dp4a_64x128, gx_d, gy_d, 1, 256u, 1, 1, ud, 11);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_block_fp8_gemm_dp4a_64x128, gx_d, gy_d, 1, 256u, 1, 1, ud, 11);
        return;
    }
    const gfx_kernel_t *kern = &k->k_block_fp8_gemm_lut_m;
    uint32_t gx = N_dim, bx = 32u;
    if (M > 32u && k->k_block_fp8_gemm_pk16max.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_pk16max;
        gx = ((N_dim + 63u) / 64u) * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M > 32u && k->k_block_fp8_gemm_pk16.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_pk16;
        gx = ((N_dim + 63u) / 64u) * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M > 32u && k->k_block_fp8_gemm_ultra.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_ultra;
        gx = ((N_dim + 63u) / 64u) * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M > 16u && k->k_block_fp8_gemm_roof.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_roof;
        gx = ((N_dim + 63u) / 64u) * ((M + 31u) / 32u);
        bx = 64u;
    } else if (M > 8u && k->k_block_fp8_gemm_lut_tiled.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_lut_tiled;
        gx = (N_dim + 3u) / 4u;
        bx = 128u;
    } else if (M >= 1u && M <= 8u && (N_dim % 4u) == 0u && k->k_block_fp8_gemm_4row_m.code_bo.bo_handle) {
        kern = &k->k_block_fp8_gemm_4row_m;
        gx = (N_dim + 15u) / 16u;
        bx = 128u;
    }
    if (barrier) pm4_dispatch_kernel_vmem(ib, kern, gx, 1, 1, bx, 1, 1, ud, 11);
    else         pm4_dispatch_kernel_nobarrier(ib, kern, gx, 1, 1, bx, 1, 1, ud, 11);
}

static void emit_block_fp8_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                uint64_t w_va, uint64_t scale_va,
                                uint64_t x_va, uint64_t y_va,
                                uint32_t K_dim, uint32_t N_dim, uint32_t M,
                                bool barrier) {
    emit_block_fp8_m_ex_dp4a(ib, k, w_va, scale_va, x_va, y_va, K_dim, N_dim, M, false, barrier);
}

static void emit_hadamard128_top8_m(pm4_ib_t *ib, const gfx_kernel_t *k,
                                    uint64_t x_va, uint64_t scale_ptrs_va, uint64_t y_va,
                                    uint64_t router_idx_va, uint32_t D,
                                    uint32_t pre_scale, uint32_t x_slot_stride,
                                    uint32_t M, bool barrier) {
    uint32_t ud[12] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),          (uint32_t)(x_va >> 32),
        (uint32_t)(scale_ptrs_va & 0xFFFFFFFFu), (uint32_t)(scale_ptrs_va >> 32),
        (uint32_t)(y_va & 0xFFFFFFFFu),          (uint32_t)(y_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu), (uint32_t)(router_idx_va >> 32),
        D, pre_scale, x_slot_stride, M
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, k, D / 128u, IK2_TOP_K, 1, 32, 1, 1, ud, 12);
    else         pm4_dispatch_kernel_nobarrier(ib, k, D / 128u, IK2_TOP_K, 1, 32, 1, 1, ud, 12);
}

static void emit_exl3_gemm_top8_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     uint64_t expert_ptrs_va, uint64_t router_idx_va,
                                     uint64_t x_rot_va, uint64_t y_pre_va,
                                     uint32_t K_dim, uint32_t N_dim, uint32_t k_bits,
                                     uint32_t x_slot_stride, uint32_t M, bool barrier) {
    uint32_t ud[13] = {
        (uint32_t)(expert_ptrs_va & 0xFFFFFFFFu), (uint32_t)(expert_ptrs_va >> 32),
        (uint32_t)(router_idx_va & 0xFFFFFFFFu),  (uint32_t)(router_idx_va >> 32),
        (uint32_t)(x_rot_va & 0xFFFFFFFFu),       (uint32_t)(x_rot_va >> 32),
        (uint32_t)(y_pre_va & 0xFFFFFFFFu),       (uint32_t)(y_pre_va >> 32),
        K_dim / 16u, N_dim / 16u, k_bits, x_slot_stride, M
    };
    const gfx_kernel_t *kern = &k->k_exl3_trellis_gemm_top8_m;
    uint32_t n_tiles = N_dim / 16u;
    uint32_t k_tiles = K_dim / 16u;
    uint32_t gx = n_tiles, gy = IK2_TOP_K, bx = 32u;
    if (M >= 64u && (n_tiles % 4u) == 0u && (k_tiles % 2u) == 0u &&
        k->k_exl3_trellis_gemm_top8_pk16max.code_bo.bo_handle) {
        kern = &k->k_exl3_trellis_gemm_top8_pk16max;
        gx = n_tiles / 4u;
        gy = IK2_TOP_K * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M >= 64u && (n_tiles % 4u) == 0u && (k_tiles % 2u) == 0u &&
               k->k_exl3_trellis_gemm_top8_pk16.code_bo.bo_handle) {
        kern = &k->k_exl3_trellis_gemm_top8_pk16;
        gx = n_tiles / 4u;
        gy = IK2_TOP_K * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M >= 64u && (n_tiles % 4u) == 0u && k->k_exl3_trellis_gemm_top8_ultra.code_bo.bo_handle) {
        kern = &k->k_exl3_trellis_gemm_top8_ultra;
        gx = n_tiles / 4u;
        gy = IK2_TOP_K * ((M + 63u) / 64u);
        bx = 128u;
    } else if (M >= 32u && (n_tiles % 4u) == 0u && k->k_exl3_trellis_gemm_top8_roof.code_bo.bo_handle) {
        kern = &k->k_exl3_trellis_gemm_top8_roof;
        gx = n_tiles / 4u;
        gy = IK2_TOP_K * ((M + 31u) / 32u);
        bx = 64u;
    } else if (M >= 16u && k->k_exl3_trellis_gemm_top8_tiled.code_bo.bo_handle) {
        kern = &k->k_exl3_trellis_gemm_top8_tiled;
        bx = 128u;
    }
    if (barrier) pm4_dispatch_kernel_vmem(ib, kern, gx, gy, 1, bx, 1, 1, ud, 13);
    else         pm4_dispatch_kernel_nobarrier(ib, kern, gx, gy, 1, bx, 1, 1, ud, 13);
}

int ik2_emit_spec_verify_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_runtime_t *rt, const uint32_t *token_ids,
                           uint32_t M, uint32_t seq_pos, uint32_t max_vlayers,
                           bool use_shortlist) {
    if (M == 0 || M > IK2_SPEC_MAX_M) return -EINVAL;
    if (max_vlayers == 0 || max_vlayers > IK2_NUM_VIRT_LAYERS) {
        max_vlayers = IK2_NUM_VIRT_LAYERS;
    }
    pm4_ib_attach_active_profiler(ib);

    /* 1. Batched EXL3 K=4 Embedding Lookup for all M draft tokens */
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t tid = (token_ids[m] < rt->vocab_size) ? token_ids[m] : 0u;
        uint64_t dst_va = rt->x_act_va + (uint64_t)m * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_emb[8] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM / 16u, tid
        };
        if (m + 1 < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
        else           pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
    }
    for (uint32_t m = 0; m < M; ++m) {
        uint64_t dst_va = rt->x_act_va + (uint64_t)m * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
        uint32_t ud_h[8] = {
            (uint32_t)(dst_va & 0xFFFFFFFFu),         (uint32_t)(dst_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(dst_va & 0xFFFFFFFFu),         (uint32_t)(dst_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        if (m + 1 < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        else           pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    }
    if (rt->embed_norm_va) {
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, rt->embed_norm_va,
                             rt->x_act_va, IK2_HIDDEN_DIM, 1u, M);
    }

    /* 2. All 48 virtual layers in ONE Single-IB with M-token register reuse */
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        uint32_t pl = 0, pass = 0;
        ik2_virt_to_phys(vl, &pl, &pass);
        const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
        const ik2_virt_state_t *vs = &rt->virt_state[vl];
        (void)pass;

        uint64_t q_norm_va = lw->is_full_attn ? lw->q_input_norm_va : lw->attn_norm_va;
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, q_norm_va,
                             rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u, M);

        bool shared_qkv_norm = (!lw->is_full_attn) || (!lw->k_input_norm_va && !lw->v_input_norm_va);
        emit_block_fp8_m_ex(ib, k, lw->wq_fp8_va, lw->wq_scale_va,
                            rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, M, false);
        emit_block_fp8_m_ex(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_scale_va,
                            rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, M, !shared_qkv_norm);

        if (lw->is_full_attn && lw->k_input_norm_va) {
            emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, lw->k_input_norm_va,
                                 rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u, M);
        }
        emit_block_fp8_m_ex(ib, k, lw->wk_fp8_va, lw->wk_scale_va,
                            rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, M, !shared_qkv_norm);

        if (lw->is_full_attn && lw->v_input_norm_va) {
            emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, lw->v_input_norm_va,
                                 rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u, M);
        }
        emit_block_fp8_m_ex(ib, k, lw->wv_fp8_va, lw->wv_scale_va,
                            rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, M, true);

        /* Append all M tokens into FP8 KV cache */
        uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t p_m = lw->is_full_attn ? (seq_pos + m) : ((seq_pos + m) % kv_cap);
            uint64_t k_m = rt->k_buf_va + (uint64_t)m * 1024ull * sizeof(float);
            uint64_t v_m = rt->v_buf_va + (uint64_t)m * 1024ull * sizeof(float);
            uint32_t ud_kv[13] = {
                (uint32_t)(k_m & 0xFFFFFFFFu),             (uint32_t)(k_m >> 32),
                (uint32_t)(v_m & 0xFFFFFFFFu),             (uint32_t)(v_m >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
                p_m, kv_cap, IK2_KV_HEADS
            };
            if (m + 1 < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
            else           pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
        }

        /* M-batched Split-K Flash-Attention + Merge (PK16MAX/PK16/Ultra M>=64, Roof M>=32, Tiled M>=16, GQA-3 M<16) */
        bool swa_wrapped = (!lw->is_full_attn && (seq_pos + M) > kv_cap);
        bool use_pk16max = (((M >= 64u) || swa_wrapped) && M >= 1u && M <= 255u &&
                            k->k_flash_attn_swa_gqa_3q_pk16max.code_bo.bo_handle != NULL);
        if (swa_wrapped && !use_pk16max) {
            return -EINVAL; /* Non-pk16max legacy verify kernels require linear non-wrapped KV */
        }
        uint32_t eff_seq_len = (lw->is_full_attn || use_pk16max)
                                   ? (seq_pos + M)
                                   : (((seq_pos + M) < kv_cap) ? (seq_pos + M) : kv_cap);
        bool use_pk16    = (!use_pk16max && M >= 64u && M <= 255u && k->k_flash_attn_swa_gqa_3q_pk16.code_bo.bo_handle != NULL);
        bool use_ultra   = (!use_pk16max && !use_pk16 && M >= 64u && M <= 255u && k->k_flash_attn_swa_gqa_3q_ultra.code_bo.bo_handle != NULL);
        bool use_roof    = (!use_pk16max && !use_pk16 && !use_ultra && M >= 32u && M <= 127u && k->k_flash_attn_swa_gqa_3q_roof.code_bo.bo_handle != NULL);
        bool use_tiled   = (!use_pk16max && !use_pk16 && !use_ultra && !use_roof && M >= 16u && M <= 63u && k->k_flash_attn_swa_gqa_3q_tiled_m.code_bo.bo_handle != NULL);
        bool use_3q      = (!use_pk16max && !use_pk16 && !use_ultra && !use_roof && !use_tiled && M <= 15u && k->k_flash_attn_swa_gqa_3q_splitk_m.code_bo.bo_handle != NULL);
        if (!use_pk16max && !use_pk16 && !use_ultra && !use_roof && !use_tiled && !use_3q && M > 15u) {
            return -EINVAL; /* Refuse silent s15_packed M bit-width overflow on missing higher-tier kernel */
        }
        /* Always use S_splits >= 2 on ALL split-K dispatches so grid_y >= 2 and TGID_Y_EN is guaranteed active */
        uint32_t S_splits = (lw->is_full_attn && eff_seq_len >= 1024u)
                                ? ((use_pk16max || use_pk16 || use_ultra || use_roof || use_tiled || use_3q) ? 8u : 4u)
                                : 2u;
        uint32_t s15_packed = (use_pk16max || use_pk16 || use_ultra)
                                  ? ((M << 24) | (S_splits << 20) | (kv_cap & 0xFFFFFu))
                                  : (use_roof
                                         ? ((M << 25) | (S_splits << 20) | (kv_cap & 0xFFFFFu))
                                         : (use_tiled
                                                ? ((M << 26) | (S_splits << 20) | (kv_cap & 0xFFFFFu))
                                                : ((M << 28) | (S_splits << 20) | (kv_cap & 0xFFFFFu))));
        uint32_t ud_sk[16] = {
            (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),         (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            eff_seq_len, lw->is_full_attn ? 0u : IK2_SWA_WINDOW, lw->sink_logit_bits,
            s15_packed
        };
        if (use_pk16max) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_pk16max,
                                IK2_Q_HEADS, S_splits * ((M + 63u) / 64u), 1, 128, 1, 1, ud_sk, 16);
        } else if (use_pk16) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_pk16,
                                IK2_Q_HEADS, S_splits * ((M + 63u) / 64u), 1, 128, 1, 1, ud_sk, 16);
        } else if (use_ultra) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_ultra,
                                IK2_Q_HEADS, S_splits * ((M + 63u) / 64u), 1, 128, 1, 1, ud_sk, 16);
        } else if (use_roof) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_roof,
                                IK2_Q_HEADS, S_splits * ((M + 31u) / 32u), 1, 128, 1, 1, ud_sk, 16);
        } else if (use_tiled) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_tiled_m,
                                IK2_Q_HEADS, S_splits, 1, 128, 1, 1, ud_sk, 16);
        } else if (use_3q) {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_3q_splitk_m,
                                IK2_KV_HEADS, S_splits, 1, 256, 1, 1, ud_sk, 16);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_splitk_m,
                                IK2_Q_HEADS, S_splits, 1, 256, 1, 1, ud_sk, 16);
        }

        uint32_t ud_mg[9] = {
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),        (uint32_t)(rt->attn_gate_va >> 32),
            (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),         (uint32_t)(rt->attn_out_va >> 32),
            S_splits
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_merge_splitk_m,
                            IK2_Q_HEADS * M, 1, 1, 32, 1, 1, ud_mg, 9);

        /* Output projection wo_ud + residual add for all M tokens */
        uint32_t ud_cast[5] = {
            (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),     (uint32_t)(rt->attn_out_va >> 32),
            (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_out_f16_va >> 32),
            3072u * M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_cast_f32_to_f16, (3072u * M + 31u) / 32u, 1, 1, 32, 1, 1, ud_cast, 5);

        emit_block_fp8_m_ex(ib, k, lw->dense_o_fp8_va, lw->dense_o_scale_va,
                            rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM, M, true);

        uint32_t ud_res[8] = {
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
            IK2_HIDDEN_DIM * M, IK2_ONE_F32_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (IK2_HIDDEN_DIM * M + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);

        /* Pre-MLP RMSNorm + Per-Token MoE Router (batched across all M tokens in 2 barriers!) */
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, lw->mlp_norm_va,
                             rt->x_norm_f32_va, IK2_HIDDEN_DIM, 1u, M);

        for (uint32_t m = 0; m < M; ++m) {
            uint64_t xm_va = rt->x_norm_f32_va + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
            uint64_t lm_va = rt->router_logits_va + (uint64_t)m * IK2_NUM_EXPERTS * sizeof(float);
            uint32_t ud_rgemv[11] = {
                (uint32_t)(lw->router_w_va & 0xFFFFFFFFu),    (uint32_t)(lw->router_w_va >> 32),
                (uint32_t)(xm_va & 0xFFFFFFFFu),              (uint32_t)(xm_va >> 32),
                (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu), (uint32_t)(lw->router_bias_va >> 32),
                (uint32_t)(lm_va & 0xFFFFFFFFu),              (uint32_t)(lm_va >> 32),
                IK2_HIDDEN_DIM, IK2_NUM_EXPERTS, (lw->router_bias_va != 0) ? 1u : 0u
            };
            if (m + 1 < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_bf16_gemv_f32, IK2_NUM_EXPERTS, 1, 1, 32, 1, 1, ud_rgemv, 11);
            else           pm4_dispatch_kernel(ib, &k->k_bf16_gemv_f32, IK2_NUM_EXPERTS, 1, 1, 32, 1, 1, ud_rgemv, 11);
        }
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t lm_va = rt->router_logits_va + (uint64_t)m * IK2_NUM_EXPERTS * sizeof(float);
            uint64_t im_va = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            uint64_t wm_va = rt->router_w_va + (uint64_t)m * IK2_TOP_K * sizeof(float);
            uint32_t ud_router[6] = {
                (uint32_t)(lm_va & 0xFFFFFFFFu), (uint32_t)(lm_va >> 32),
                (uint32_t)(im_va & 0xFFFFFFFFu), (uint32_t)(im_va >> 32),
                (uint32_t)(wm_va & 0xFFFFFFFFu), (uint32_t)(wm_va >> 32)
            };
            if (m + 1 < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_moe_router_top8, 1, 1, 1, 32, 1, 1, ud_router, 6);
            else           pm4_dispatch_kernel(ib, &k->k_moe_router_top8, 1, 1, 1, 32, 1, 1, ud_router, 6);
        }

        /* M-batched Register-Reused Top-8 EXL3 MoE */
        emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                rt->x_norm_f32_va, lw->gate_suh_ptrs_va, rt->x_rot_va,
                                rt->router_idx_va, IK2_HIDDEN_DIM, 1u, 0u, M, false);
        emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                rt->x_norm_f32_va, lw->up_suh_ptrs_va, rt->x_rot_up_va,
                                rt->router_idx_va, IK2_HIDDEN_DIM, 1u, 0u, M, true);

        emit_exl3_gemm_top8_m_ex(ib, k,
                                 lw->gate_trellis_ptrs_va, rt->router_idx_va,
                                 rt->x_rot_va, rt->ffn_gate_va,
                                 IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                 lw->k_bits_gate_up, M * IK2_HIDDEN_DIM, M, false);
        emit_exl3_gemm_top8_m_ex(ib, k,
                                 lw->up_trellis_ptrs_va, rt->router_idx_va,
                                 rt->x_rot_up_va, rt->ffn_up_va,
                                 IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                 lw->k_bits_gate_up, M * IK2_HIDDEN_DIM, M, true);

        if (k->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle) {
            emit_exl3_h128_svh_swiglu_suh_m(ib, k,
                                            rt->ffn_gate_va, rt->ffn_up_va,
                                            lw->gate_svh_ptrs_va, lw->up_svh_ptrs_va,
                                            lw->down_suh_ptrs_va, rt->ffn_inter_f32_va,
                                            rt->router_idx_va, IK2_EXPERT_INTER_DIM, M);
        } else {
            emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                    rt->ffn_gate_va, lw->gate_svh_ptrs_va, rt->ffn_gate_va,
                                    rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, M * IK2_EXPERT_INTER_DIM, M, false);
            emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                    rt->ffn_up_va, lw->up_svh_ptrs_va, rt->ffn_up_va,
                                    rt->router_idx_va, IK2_EXPERT_INTER_DIM, 0u, M * IK2_EXPERT_INTER_DIM, M, true);

            uint32_t total_inter = IK2_TOP_K * M * IK2_EXPERT_INTER_DIM;
            uint32_t ud_swi[9] = {
                (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),      (uint32_t)(rt->ffn_gate_va >> 32),
                (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),        (uint32_t)(rt->ffn_up_va >> 32),
                (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_f32_va >> 32),
                total_inter, IK2_GATE_CAP_BITS, IK2_UP_CAP_BITS
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_softcap_f32, (total_inter + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);

            emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                    rt->ffn_inter_f32_va, lw->down_suh_ptrs_va, rt->ffn_inter_f32_va,
                                    rt->router_idx_va, IK2_EXPERT_INTER_DIM, 1u, M * IK2_EXPERT_INTER_DIM, M, true);
        }
        emit_exl3_gemm_top8_m_ex(ib, k,
                                 lw->down_trellis_ptrs_va, rt->router_idx_va,
                                 rt->ffn_inter_f32_va, rt->exp_out8_va,
                                 IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM,
                                 lw->k_bits_down, M * IK2_EXPERT_INTER_DIM, M, true);
        emit_hadamard128_top8_m(ib, &k->k_exl3_hadamard128_scale_top8_m,
                                rt->exp_out8_va, lw->down_svh_ptrs_va, rt->exp_out8_va,
                                rt->router_idx_va, IK2_HIDDEN_DIM, 0u, M * IK2_HIDDEN_DIM, M, true);

        uint32_t ud_red[9] = {
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu), (uint32_t)(rt->exp_out8_va >> 32),
            (uint32_t)(rt->router_w_va & 0xFFFFFFFFu), (uint32_t)(rt->router_w_va >> 32),
            IK2_HIDDEN_DIM, 1u, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_reduce8_m,
                            (IK2_HIDDEN_DIM + 31u) / 32u, M, 1, 32, 1, 1, ud_red, 9);
    }

    /* 3. Batched Final Norm + 32K Shortlist Unembed + Logit Softcap for all M tokens */
    emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, rt->final_norm_va,
                         rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u, M);

    uint32_t out_n = (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0)
                         ? rt->shortlist_size : rt->vocab_size;
    if (use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0) {
        uint32_t ud_sl[13] = {
            (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
            (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
            (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f16_va >> 32),
            (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu),    (uint32_t)(rt->logits_out_va >> 32),
            (uint32_t)(rt->shortlist_ids_va & 0xFFFFFFFFu), (uint32_t)(rt->shortlist_ids_va >> 32),
            IK2_HIDDEN_DIM / 128u, out_n, M
        };
        if (M >= 64u && k->k_block_fp8_shortlist_pk16max.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_pk16max,
                                ((out_n + 63u) / 64u) * ((M + 63u) / 64u), 1, 1, 128, 1, 1, ud_sl, 13);
        } else if (M >= 64u && k->k_block_fp8_shortlist_pk16.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_pk16,
                                ((out_n + 63u) / 64u) * ((M + 63u) / 64u), 1, 1, 128, 1, 1, ud_sl, 13);
        } else if (M >= 64u && k->k_block_fp8_shortlist_ultra.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_ultra,
                                ((out_n + 63u) / 64u) * ((M + 63u) / 64u), 1, 1, 128, 1, 1, ud_sl, 13);
        } else if (M >= 32u && k->k_block_fp8_shortlist_roof.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_roof,
                                ((out_n + 63u) / 64u) * ((M + 31u) / 32u), 1, 1, 64, 1, 1, ud_sl, 13);
        } else if (M >= 16u && k->k_block_fp8_shortlist_lut_tiled.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_tiled,
                                (out_n + 3u) / 4u, 1, 1, 128, 1, 1, ud_sl, 13);
        } else if (M >= 1u && M <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_shortlist_4row_m.code_bo.bo_handle) {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_4row_m,
                                (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 13);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_m, out_n, 1, 1, 32, 1, 1, ud_sl, 13);
        }
    } else {
        emit_block_fp8_m_ex(ib, k, rt->lm_head_fp8_va, rt->lm_head_scale_va,
                            rt->x_norm_f16_va, rt->logits_out_va, IK2_HIDDEN_DIM, out_n, M, true);
    }

    uint32_t ud_cap[4] = {
        (uint32_t)(rt->logits_out_va & 0xFFFFFFFFu), (uint32_t)(rt->logits_out_va >> 32),
        out_n * M, IK2_LOGIT_CAP_BITS
    };
    pm4_dispatch_kernel_vmem(ib, &k->k_logit_softcap_f32, (out_n * M + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);

    return ib->overflow ? -ENOSPC : 0;
}

static int ik2_emit_tree_embed_m_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                     const ik2_runtime_t *rt, const uint32_t *token_ids,
                                     uint32_t M, ik2_retained_tree_ib_t *rec) {
    if (M == 0u || M > 512u) return -EINVAL;
    pm4_ib_attach_active_profiler(ib);
    bool use_batched = (M >= 2u &&
                        rt->embed_tok_ids_cpu != NULL && rt->embed_tok_ids_va != 0ull &&
                        k->k_exl3_k4_embed_lookup_m.code_bo.bo_handle != NULL &&
                        k->k_exl3_hadamard128_scale_f32_m.code_bo.bo_handle != NULL);
    if (use_batched) {
        for (uint32_t m = 0; m < M; ++m) {
            rt->embed_tok_ids_cpu[m] = (token_ids[m] < rt->vocab_size && rt->vocab_size > 0) ? token_ids[m] : 0u;
        }
        uint32_t ud_embm[9] = {
            (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
            (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),         (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->embed_tok_ids_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_tok_ids_va >> 32),
            IK2_HIDDEN_DIM / 16u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup_m, IK2_HIDDEN_DIM / 16u, M, 1, 32, 1, 1, ud_embm, 9);
        uint32_t ud_hm[8] = {
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_svh_va >> 32),
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_act_va >> 32),
            IK2_HIDDEN_DIM, 0u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32_m, IK2_HIDDEN_DIM / 128u, M, 1, 32, 1, 1, ud_hm, 8);
        if (rec) rec->used_batched_embed = true;
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t tid = (token_ids[m] < rt->vocab_size && rt->vocab_size > 0) ? token_ids[m] : 0u;
            uint64_t dst_va = rt->x_act_va + (uint64_t)m * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
            uint32_t ud_emb[8] = {
                (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
                (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
                (uint32_t)(dst_va & 0xFFFFFFFFu),               (uint32_t)(dst_va >> 32),
                IK2_HIDDEN_DIM / 16u, tid
            };
            if (m + 1u < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
            else            pm4_dispatch_kernel_vmem(ib, &k->k_exl3_k4_embed_lookup, IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
            if (rec && m < 64u) rec->off_embed_tok[m] = pm4_ib_last_user_data_dw(ib) + 7u;
        }
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t dst_va = rt->x_act_va + (uint64_t)m * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
            uint32_t ud_h[8] = {
                (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
                (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu),(uint32_t)(rt->embed_svh_va >> 32),
                (uint32_t)(dst_va & 0xFFFFFFFFu),          (uint32_t)(dst_va >> 32),
                IK2_HIDDEN_DIM, 0u
            };
            if (m + 1u < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
            else            pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_f32, IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
        }
    }
    if (rt->embed_norm_va) {
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, rt->x_act_va, rt->embed_norm_va,
                             rt->x_act_va, IK2_HIDDEN_DIM, 1u, M);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_tree_embed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                          const ik2_runtime_t *rt, const uint32_t *token_ids, uint32_t M) {
    return ik2_emit_tree_embed_m_rec(ib, k, rt, token_ids, M, NULL);
}

static int ik2_emit_tree_pre_moe_m_rec(pm4_ib_t *ib, const ik2_kernels_t *k,
                                       const ik2_runtime_t *rt, uint32_t vlayer,
                                       uint32_t seq_pos, uint32_t M,
                                       uint64_t tree_mask_va, uint64_t tree_depth_va,
                                       uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                                       uint64_t sconv_save_vl_va,
                                       ik2_retained_tree_ib_t *rec) {
    if (M == 0u || M > 512u || !rt->attn_rel_extra_cpu) return -EINVAL;
    if (M > 64u && tree_mask_va != 0ull) return -EINVAL;
    if (vlayer == 0u) pm4_ib_attach_active_profiler(ib);
    uint32_t pl = 0, pass = 0;
    ik2_virt_to_phys(vlayer, &pl, &pass);
    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    const ik2_virt_state_t *vs = &rt->virt_state[vlayer];

    const size_t h_bytes   = (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t h_m_bytes = (size_t)M * h_bytes;
    uint32_t B_pre  = (pl == 0u) ? 0u : ((pl - 1u) / 6u + 1u);
    uint32_t B_post = pl / 6u + 1u;

    bool sconv_inplace   = (sconv_save_vl_va == 0ull && tree_parent_va == 0ull);
    uint64_t k_raw_va    = sconv_inplace ? rt->k_buf_va : sconv_save_vl_va;
    uint64_t v_raw_va    = sconv_inplace ? rt->v_buf_va : (sconv_save_vl_va + (uint64_t)M * 1024ull * sizeof(float));
    uint64_t attn_raw_va = sconv_inplace ? rt->proj_tmp_va : (sconv_save_vl_va + (uint64_t)M * 2048ull * sizeof(float));

    /* 0. Loop pass restart for passes 2 & 3 (vl=18, 30 -> pl=6, pass>0) */
    if (pass > 0u && pl == IK2_LOOP_START && rt->pre_loop_blocks_va) {
        emit_gpu_copy_f32_ex(ib, k, rt->pre_loop_blocks_va, rt->attn_res_blocks_va, M * IK2_HIDDEN_DIM, false);
        emit_gpu_copy_f32_ex(ib, k, rt->pre_loop_blocks_va + h_m_bytes, rt->x_act_va, M * IK2_HIDDEN_DIM, true);
    }

    /* 1. Pre-Attention AttnRes */
    uint64_t h_q_va = rt->x_act_va;
    uint64_t h_k_va = rt->x_act_va;
    uint64_t h_v_va = rt->x_act_va;
    if (pl >= 1u && rt->attn_res_attn_q_va[pl - 1u]) {
        uint32_t Q_ar = lw->is_full_attn ? 3u : 1u;
        emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                            rt->attn_res_attn_q_va[pl - 1u], rt->attn_res_mix_out_va,
                            B_pre, Q_ar, IK2_HIDDEN_DIM, M);
        h_q_va = rt->attn_res_mix_out_va;
        h_k_va = lw->is_full_attn ? (rt->attn_res_mix_out_va + h_m_bytes) : h_q_va;
        h_v_va = lw->is_full_attn ? (rt->attn_res_mix_out_va + 2u * h_m_bytes) : h_q_va;
    }
    if (rt->dflash_taps_va) {
        int tap = (vlayer == 5u) ? 0 : ((vlayer == 23u) ? 1 : ((vlayer == 41u) ? 2 : -1));
        if (tap >= 0) {
            emit_gpu_copy_f32(ib, k, h_q_va, rt->dflash_taps_va + (uint64_t)tap * h_m_bytes, M * IK2_HIDDEN_DIM);
        }
        /* Opt-in --prefill-passes/--loop-passes < 3: populate skipped DFlash2 taps cleanly from last loop layer */
        if (rt->loop_passes == 2u && vlayer == 29u) {
            emit_gpu_copy_f32(ib, k, h_q_va, rt->dflash_taps_va + 2ull * h_m_bytes, M * IK2_HIDDEN_DIM);
        } else if (rt->loop_passes == 1u && vlayer == 17u) {
            emit_gpu_copy_f32_ex(ib, k, h_q_va, rt->dflash_taps_va + 1ull * h_m_bytes, M * IK2_HIDDEN_DIM, false);
            emit_gpu_copy_f32(ib, k, h_q_va, rt->dflash_taps_va + 2ull * h_m_bytes, M * IK2_HIDDEN_DIM);
        }
    }

    /* 1b. Cross-pass MessageGate for core layers on passes 2 & 3 (zero-copy fused 3-way parallel for M<=8!) */
    if (pass > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
        rt->prev_pass_blocks_va && rt->cross_pass_q_va && lw->ctrl_down_va[0]) {
        uint32_t ci = pl - IK2_LOOP_START;
        uint64_t prev_partial_va = rt->prev_pass_blocks_va + 2u * h_m_bytes;
        if (M <= 8u && rt->cross_pass_kv_q_va && lw->ctrl_down_va[1] && lw->ctrl_down_va[2] && rt->x_rot_va != 0ull) {
            uint64_t msg_q  = rt->x_rot_va;
            uint64_t msg_kv = rt->x_rot_va + h_m_bytes;
            if (k->k_attn_res_mix_1wg_m.code_bo.bo_handle) {
                emit_attn_res_mix_1wg_ex(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                         rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                         msg_q, 2u, 1u, IK2_HIDDEN_DIM, M, false);
                emit_attn_res_mix_1wg_ex(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                         rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                         msg_kv, 2u, 2u, IK2_HIDDEN_DIM, M, true);
            } else {
                emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                    rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                    msg_q, 2u, 1u, IK2_HIDDEN_DIM, M);
                emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                    rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                    msg_kv, 2u, 2u, IK2_HIDDEN_DIM, M);
            }
            uint64_t h_in[3]  = { h_q_va, h_k_va, h_v_va };
            uint64_t msgs[3]  = { msg_q, msg_kv, msg_kv + h_m_bytes };
            uint64_t h_out[3] = {
                lw->is_full_attn ? h_q_va : rt->ctrl_tmp_va,
                rt->attn_res_mix_out_va + h_m_bytes,
                rt->attn_res_mix_out_va + 2u * h_m_bytes
            };
            emit_message_gate_r64_3way(ib, k, rt, h_in, msgs, lw, h_out, IK2_HIDDEN_DIM, M);
            h_q_va = h_out[0];
            h_k_va = h_out[1];
            h_v_va = h_out[2];
        } else {
            if (!lw->is_full_attn) {
                emit_gpu_copy_f32_ex(ib, k, h_q_va, rt->attn_res_mix_out_va + h_m_bytes, M * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, h_q_va, rt->attn_res_mix_out_va + 2u * h_m_bytes, M * IK2_HIDDEN_DIM, true);
                h_k_va = rt->attn_res_mix_out_va + h_m_bytes;
                h_v_va = rt->attn_res_mix_out_va + 2u * h_m_bytes;
            }
            emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                rt->cross_pass_q_va + (uint64_t)(2u * ci) * h_bytes,
                                rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, M);
            emit_message_gate_r64_m(ib, k, rt, h_q_va, rt->ctrl_tmp_va,
                                    lw->ctrl_down_va[0], lw->ctrl_forget_va[0], lw->ctrl_gain_va[0],
                                    h_q_va, IK2_HIDDEN_DIM, M);
            if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[1]) {
                emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                    rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * h_bytes,
                                    rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, M);
                emit_message_gate_r64_m(ib, k, rt, h_k_va, rt->ctrl_tmp_va,
                                        lw->ctrl_down_va[1], lw->ctrl_forget_va[1], lw->ctrl_gain_va[1],
                                        h_k_va, IK2_HIDDEN_DIM, M);
            }
            if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[2]) {
                emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                                    rt->cross_pass_kv_q_va + (uint64_t)(2u * ci + 1u) * h_bytes,
                                    rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, M);
                emit_message_gate_r64_m(ib, k, rt, h_v_va, rt->ctrl_tmp_va,
                                        lw->ctrl_down_va[2], lw->ctrl_forget_va[2], lw->ctrl_gain_va[2],
                                        h_v_va, IK2_HIDDEN_DIM, M);
            }
        }
    }

    /* 2. Input RMSNorms + 48-Layer Fused Block-FP8 Q/Gate/R/Sink/K/V projections */
    uint64_t q_norm_va = lw->is_full_attn ? lw->q_input_norm_va : lw->attn_norm_va;
    uint64_t k_norm_va = lw->is_full_attn ? lw->k_input_norm_va : lw->attn_norm_va;
    uint64_t v_norm_va = lw->is_full_attn ? lw->v_input_norm_va : lw->attn_norm_va;
    bool shared_kv = (h_k_va == h_q_va && h_v_va == h_q_va && !lw->is_full_attn);
    bool has_k_dyn = (lw->is_full_attn && lw->k_sconv_proj_va && lw->k_sconv_w_va);
    bool has_v_dyn = (lw->is_full_attn && lw->v_sconv_proj_va && lw->v_sconv_w_va);
    bool has_kv_loc = (!lw->is_full_attn && lw->k_sconv_w_va && lw->v_sconv_w_va);
    uint64_t wk_dst = (has_k_dyn || has_kv_loc) ? k_raw_va : rt->k_buf_va;
    uint64_t wv_dst = (has_v_dyn || has_kv_loc) ? v_raw_va : rt->v_buf_va;
    uint32_t qkvg_max_m = (rt->tree_qkvg_bank_cap >= 2u)
                              ? ((rt->tree_qkvg_bank_cap >= 8u) ? 64u : (rt->tree_qkvg_bank_cap * 8u))
                              : 8u;
    bool has_qkvg_m = ((M == 1u && (k->k_block_fp8_qkvg_fused_4row_m.code_bo.bo_handle != NULL ||
                                    k->k_block_fp8_qkvg_fused_m.code_bo.bo_handle != NULL)) ||
                       (M >= 2u && M <= qkvg_max_m && k->k_block_fp8_qkvg_4desc_4row_m.code_bo.bo_handle != NULL));
    bool use_qkvg_multi = (!shared_kv && has_qkvg_m && rt->qkvg_desc_cpu != NULL &&
                           rt->x_rot_va != 0ull && k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle != NULL);
    bool has_dual_sconv = (rt->sconv_dual_desc_cpu != NULL && rt->sconv_dual_desc_va != 0ull &&
                           k->k_sconv4_kv_dual_fp8_append_m.code_bo.bo_handle != NULL);
    bool is_linear_sconv = (tree_parent_va == 0ull && tree_mask_va == 0ull && tree_depth_va == 0ull);
    bool tree_fuse_dyn_kv = (rt->fused_sconv_kv && use_qkvg_multi && has_k_dyn && has_v_dyn &&
                             M <= 0xFFFFu &&
                             (has_dual_sconv || (is_linear_sconv && k->k_sconv4_dynamic_kv_fp8_append_m.code_bo.bo_handle != NULL)));
    bool tree_fuse_stat_kv = (rt->fused_sconv_kv && has_kv_loc &&
                              M <= 0xFFFFu &&
                              (has_dual_sconv || (is_linear_sconv && k->k_sconv4_static_kv_fp8_append_m.code_bo.bo_handle != NULL)));
    uint64_t tm_dyn_w_k = 0ull, tm_dyn_w_v = 0ull;
    if (use_qkvg_multi) {
        const uint64_t f16_ms = (uint64_t)M * (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
        uint64_t x_qkv_f16 = rt->x_rot_va;
        uint64_t x_q_f32   = rt->x_norm_f32_va;
        uint64_t x_k_f32   = x_qkv_f16 + 3u * f16_ms;
        uint64_t x_v_f32   = x_k_f32 + h_m_bytes;
        uint64_t dyn_w_k   = rt->dyn_sconv_w_va;
        uint64_t dyn_w_v   = x_v_f32 + h_m_bytes;
        tm_dyn_w_k = dyn_w_k;
        tm_dyn_w_v = dyn_w_v;
        emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_q_va, q_norm_va, 0ull, x_q_f32, x_qkv_f16, IK2_HIDDEN_DIM, M, 2u, false);
        emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_k_va, k_norm_va, 0ull, has_k_dyn ? x_k_f32 : 0ull, x_qkv_f16 + f16_ms, IK2_HIDDEN_DIM, M, 2u, false);
        emit_rmsnorm_bf16w_h128_m_ex(ib, k, h_v_va, v_norm_va, 0ull, has_v_dyn ? x_v_f32 : 0ull, x_qkv_f16 + 2u * f16_ms, IK2_HIDDEN_DIM, M, 2u, true);

        emit_tree_qkvg_fused_m_ex(ib, k, rt, lw, vlayer, x_qkv_f16, wk_dst, wv_dst, M, true, false);
        if (rec) {
            rec->used_qkvg[vlayer]  = 2u;
            rec->qkvg_k_dst[vlayer] = wk_dst;
            rec->qkvg_v_dst[vlayer] = wv_dst;
        }
        if (lw->wr_fp8_va) {
            if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, x_qkv_f16, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M, lw->wr_nv_gs_bits, false);
            } else {
                emit_block_fp8_m_ex_dp4a(ib, k, lw->wr_fp8_va, lw->wr_scale_va, x_qkv_f16, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M, rt->prefill_dp4a, false);
            }
        }
        if (lw->attn_sink_proj_va) {
            emit_bf16_gemm_m_ex(ib, k, lw->attn_sink_proj_va, x_q_f32, 0ull, rt->sink_logits_va,
                                IK2_HIDDEN_DIM, IK2_Q_HEADS, 0u, M, false);
        }
        if (has_k_dyn) {
            emit_bf16_gemm_m_ex(ib, k, lw->k_sconv_proj_va, x_k_f32, 0ull, dyn_w_k, IK2_HIDDEN_DIM, 32u, 0u, M, false);
        }
        if (has_v_dyn) {
            emit_bf16_gemm_m_ex(ib, k, lw->v_sconv_proj_va, x_v_f32, 0ull, dyn_w_v, IK2_HIDDEN_DIM, 32u, 0u, M, false);
        }
        pm4_cs_partial_flush_and_acquire(ib);
        if (!tree_fuse_dyn_kv) {
            if (has_k_dyn) {
                if (sconv_inplace) {
                    emit_sconv4_dynamic_kv_m_ex(ib, k, rt->k_buf_va, lw->k_sconv_w_va, dyn_w_k,
                                                vs->k_sconv_state_va, rt->k_buf_va, 1024u, M, !has_v_dyn);
                } else {
                    emit_sconv4_dynamic_kv_tree_m_ex(ib, k, k_raw_va, lw->k_sconv_w_va, dyn_w_k,
                                                     vs->k_sconv_state_va, rt->k_buf_va, tree_parent_va, 1024u, M, !has_v_dyn);
                }
            }
            if (has_v_dyn) {
                if (sconv_inplace) {
                    emit_sconv4_dynamic_kv_m_ex(ib, k, rt->v_buf_va, lw->v_sconv_w_va, dyn_w_v,
                                                vs->v_sconv_state_va, rt->v_buf_va, 1024u, M, true);
                } else {
                    emit_sconv4_dynamic_kv_tree_m_ex(ib, k, v_raw_va, lw->v_sconv_w_va, dyn_w_v,
                                                     vs->v_sconv_state_va, rt->v_buf_va, tree_parent_va, 1024u, M, true);
                }
            }
        }
    } else {
        emit_rmsnorm_bf16w_dual_m(ib, k, h_q_va, q_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M);

        bool use_qkvg_fused = (shared_kv && rt->qkvg_desc_cpu != NULL && has_qkvg_m);
        if (use_qkvg_fused) {
            emit_tree_qkvg_fused_m_ex(ib, k, rt, lw, vlayer, rt->x_norm_f16_va, wk_dst, wv_dst, M, false, false);
            if (rec) {
                rec->used_qkvg[vlayer]  = 1u;
                rec->qkvg_k_dst[vlayer] = wk_dst;
                rec->qkvg_v_dst[vlayer] = wv_dst;
            }
        } else if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
            emit_nvfp4_dense_m_gs(ib, k, lw->wq_fp8_va, lw->wq_nv_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, M, lw->qkvg_nv_gs_bits, false);
            emit_nvfp4_dense_m_gs(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_nv_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, M, lw->qkvg_nv_gs_bits, false);
        } else {
            emit_block_fp8_m_ex_dp4a(ib, k, lw->wq_fp8_va, lw->wq_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, M, rt->prefill_dp4a, false);
            emit_block_fp8_m_ex_dp4a(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, M, rt->prefill_dp4a, false);
        }
        if (lw->wr_fp8_va) {
            if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M, lw->wr_nv_gs_bits, false);
            } else {
                emit_block_fp8_m_ex_dp4a(ib, k, lw->wr_fp8_va, lw->wr_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M, rt->prefill_dp4a, false);
            }
        }
        if (lw->attn_sink_proj_va) {
            emit_bf16_gemm_m_ex(ib, k, lw->attn_sink_proj_va, rt->x_norm_f32_va, 0ull, rt->sink_logits_va,
                                IK2_HIDDEN_DIM, IK2_Q_HEADS, 0u, M, false);
        }
        if (use_qkvg_fused) {
            pm4_cs_partial_flush_and_acquire(ib);
        } else {
            if (!shared_kv) pm4_cs_partial_flush_and_acquire(ib);

            /* K projection + Tree SConv4 (static local / dynamic global, raw saved in k_raw_va) */
            if (!shared_kv) {
                emit_rmsnorm_bf16w_dual_m(ib, k, h_k_va, k_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M);
            }
            if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_gs(ib, k, lw->wk_fp8_va, lw->wk_nv_scale_va, rt->x_norm_f16_va, wk_dst, IK2_HIDDEN_DIM, 1024u, M, lw->qkvg_nv_gs_bits, !shared_kv);
            } else {
                emit_block_fp8_m_ex_dp4a(ib, k, lw->wk_fp8_va, lw->wk_scale_va, rt->x_norm_f16_va, wk_dst, IK2_HIDDEN_DIM, 1024u, M, rt->prefill_dp4a, !shared_kv);
            }
            if (has_k_dyn) {
                emit_bf16_gemm_m_ex(ib, k, lw->k_sconv_proj_va, rt->x_norm_f32_va, 0ull, rt->dyn_sconv_w_va,
                                    IK2_HIDDEN_DIM, 32u, 0u, M, true);
                if (sconv_inplace) {
                    emit_sconv4_dynamic_kv_m(ib, k, rt->k_buf_va, lw->k_sconv_w_va, rt->dyn_sconv_w_va,
                                             vs->k_sconv_state_va, rt->k_buf_va, 1024u, M);
                } else {
                    emit_sconv4_dynamic_kv_tree_m(ib, k, k_raw_va, lw->k_sconv_w_va, rt->dyn_sconv_w_va,
                                                  vs->k_sconv_state_va, rt->k_buf_va, tree_parent_va, 1024u, M);
                }
            }

            /* V projection + Tree/Linear SConv4 */
            if (!shared_kv) {
                emit_rmsnorm_bf16w_dual_m(ib, k, h_v_va, v_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M);
            }
            if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
                emit_nvfp4_dense_m_ex(ib, k, lw->wv_fp8_va, lw->wv_nv_scale_va, rt->x_norm_f16_va, wv_dst, IK2_HIDDEN_DIM, 1024u, M, true);
            } else {
                emit_block_fp8_m_ex_dp4a(ib, k, lw->wv_fp8_va, lw->wv_scale_va, rt->x_norm_f16_va, wv_dst, IK2_HIDDEN_DIM, 1024u, M, rt->prefill_dp4a, true);
            }
            if (has_v_dyn) {
                emit_bf16_gemm_m_ex(ib, k, lw->v_sconv_proj_va, rt->x_norm_f32_va, 0ull, rt->dyn_sconv_w_va,
                                    IK2_HIDDEN_DIM, 32u, 0u, M, true);
                if (sconv_inplace) {
                    emit_sconv4_dynamic_kv_m(ib, k, rt->v_buf_va, lw->v_sconv_w_va, rt->dyn_sconv_w_va,
                                             vs->v_sconv_state_va, rt->v_buf_va, 1024u, M);
                } else {
                    emit_sconv4_dynamic_kv_tree_m(ib, k, v_raw_va, lw->v_sconv_w_va, rt->dyn_sconv_w_va,
                                                  vs->v_sconv_state_va, rt->v_buf_va, tree_parent_va, 1024u, M);
                }
            }
        }
    }
    if (has_kv_loc && !tree_fuse_stat_kv) {
        if (sconv_inplace) {
            emit_sconv4_static_m_ex(ib, k, rt->k_buf_va, lw->k_sconv_w_va, vs->k_sconv_state_va,
                                    rt->k_buf_va, 1024u, M, false);
            emit_sconv4_static_m_ex(ib, k, rt->v_buf_va, lw->v_sconv_w_va, vs->v_sconv_state_va,
                                    rt->v_buf_va, 1024u, M, true);
        } else {
            emit_sconv4_static_tree_m_ex(ib, k, k_raw_va, lw->k_sconv_w_va, vs->k_sconv_state_va,
                                         rt->k_buf_va, tree_parent_va, 1024u, M, false);
            emit_sconv4_static_tree_m_ex(ib, k, v_raw_va, lw->v_sconv_w_va, vs->v_sconv_state_va,
                                         rt->v_buf_va, tree_parent_va, 1024u, M, true);
        }
    }

    /* 3. L2Clip + Exact Tree-Depth LogScale + V-RMSNorm + RelBias (barrier-eliminated across disjoint Q/K/V/R!) */
    uint32_t full_flag = lw->is_full_attn ? 4u : 0u;
    bool has_rel = (lw->wr_fp8_va != 0 && lw->rel_logits_proj_va != 0);
    if (rec) {
        rec->has_rel[vlayer] = has_rel ? 1u : 0u;
        rec->is_full[vlayer] = lw->is_full_attn ? 1u : 0u;
        rec->kv_cap[vlayer]  = vs->kv_cap ? vs->kv_cap : rt->max_seq;
    }
    if (lw->is_full_attn && tree_depth_cpu) {
        if (rec) rec->q_l2_per_node[vlayer] = 1u;
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t qm = rt->q_buf_va + (uint64_t)m * 3072ull * sizeof(float);
            uint32_t pos_m = seq_pos + (uint32_t)tree_depth_cpu[m];
            emit_l2_clip_logscale_m_ex(ib, k, qm, lw->q_l2_clip_scale_va, qm,
                                       128u, IK2_Q_HEADS, IK2_QK_CLIP_BITS, pos_m, 1u,
                                       (lw->q_l2_clip_scale_va ? 1u : 0u) | full_flag, false);
            if (rec && m < 64u) rec->off_q_l2_pos[vlayer][m] = pm4_ib_last_user_data_dw(ib) + 9u;
        }
    } else {
        if (rec) rec->q_l2_per_node[vlayer] = 0u;
        emit_l2_clip_logscale_m_ex(ib, k, rt->q_buf_va, lw->q_l2_clip_scale_va, rt->q_buf_va,
                                   128u, IK2_Q_HEADS, IK2_QK_CLIP_BITS, seq_pos, M,
                                   (lw->q_l2_clip_scale_va ? 1u : 0u) | full_flag, false);
        if (rec) rec->off_q_l2_pos[vlayer][0] = pm4_ib_last_user_data_dw(ib) + 9u;
    }
    uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
    bool tree_fused_sconv_here = (tree_fuse_dyn_kv || tree_fuse_stat_kv);
    bool use_fused_kv = (!tree_fused_sconv_here && k->k_l2clip_kv_append_fp8_m.code_bo.bo_handle != NULL);
    if (rec) rec->used_fused_kv = (use_fused_kv || tree_fused_sconv_here);
    if (!use_fused_kv && !tree_fused_sconv_here) {
        emit_l2_clip_logscale_m_ex(ib, k, rt->k_buf_va, 0ull, rt->k_buf_va,
                                   128u, IK2_KV_HEADS, IK2_QK_CLIP_BITS, seq_pos, M, 0u, false);
        emit_l2_clip_logscale_m_ex(ib, k, rt->v_buf_va, 0ull, rt->v_buf_va,
                                   128u, IK2_KV_HEADS, 0u, seq_pos, M, 2u, !has_rel);
    }
    if (has_rel) {
        uint32_t seq_len_m = seq_pos + M;
        uint32_t rel_len = (seq_len_m < 1024u) ? seq_len_m : 1024u;
        uint32_t rel_gy  = (rel_len + 31u) / 32u;
        if (k->k_l2clip_rel_bias_proj_m.code_bo.bo_handle) {
            uint64_t td_va = (lw->is_full_attn && tree_depth_va) ? tree_depth_va : 0ull;
            uint32_t ud_rb[14] = {
                (uint32_t)(rt->rel_q_buf_va & 0xFFFFFFFFu),         (uint32_t)(rt->rel_q_buf_va >> 32),
                (uint32_t)(lw->rel_l2_clip_scale_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_l2_clip_scale_va >> 32),
                (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu),   (uint32_t)(lw->rel_logits_proj_va >> 32),
                (uint32_t)(rt->rel_bias_buf_va & 0xFFFFFFFFu),      (uint32_t)(rt->rel_bias_buf_va >> 32),
                M, 1024u, seq_pos, (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag,
                (uint32_t)(td_va & 0xFFFFFFFFu),                    (uint32_t)(td_va >> 32)
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_l2clip_rel_bias_proj_m,
                                          (IK2_Q_HEADS * M + 31u) / 32u, (rel_len + 127u) / 128u, 1, 128, 1, 1, ud_rb, 14);
            if (rec) {
                rec->used_fused_rel         = true;
                rec->rel_per_node[vlayer]   = 0u;
                rec->off_rel_pos[vlayer][0] = pm4_ib_last_user_data_dw(ib) + 10u;
                rec->off_rel_gy[vlayer]     = pm4_ib_last_dispatch_dw(ib) + 1u;
            }
        } else {
            if (lw->is_full_attn && tree_depth_cpu) {
                if (rec) rec->rel_per_node[vlayer] = 1u;
                for (uint32_t m = 0; m < M; ++m) {
                    uint64_t rm = rt->rel_q_buf_va + (uint64_t)m * 384ull * sizeof(float);
                    uint32_t pos_m = seq_pos + (uint32_t)tree_depth_cpu[m];
                    emit_l2_clip_logscale_m_ex(ib, k, rm, lw->rel_l2_clip_scale_va, rm,
                                               16u, IK2_Q_HEADS, IK2_REL_CLIP_BITS, pos_m, 1u,
                                               (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag, (m + 1u == M));
                    if (rec && m < 64u) rec->off_rel_pos[vlayer][m] = pm4_ib_last_user_data_dw(ib) + 9u;
                }
            } else {
                if (rec) rec->rel_per_node[vlayer] = 0u;
                emit_l2_clip_logscale_m(ib, k, rt->rel_q_buf_va, lw->rel_l2_clip_scale_va, rt->rel_q_buf_va,
                                        16u, IK2_Q_HEADS, IK2_REL_CLIP_BITS, seq_pos, M,
                                        (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag);
                if (rec) rec->off_rel_pos[vlayer][0] = pm4_ib_last_user_data_dw(ib) + 9u;
            }
            uint32_t ud_rb[8] = {
                (uint32_t)(rt->rel_q_buf_va & 0xFFFFFFFFu),       (uint32_t)(rt->rel_q_buf_va >> 32),
                (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_logits_proj_va >> 32),
                (uint32_t)(rt->rel_bias_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->rel_bias_buf_va >> 32),
                M, 1024u /* keep row stride = 1024; grid_y clamps active columns to rel_len */
            };
            pm4_dispatch_kernel_nobarrier(ib, &k->k_rel_bias_proj_m, IK2_Q_HEADS * M, rel_gy, 1, 32, 1, 1, ud_rb, 8);
            if (rec) rec->off_rel_gy[vlayer] = pm4_ib_last_dispatch_dw(ib) + 1u;
        }
    }

    /* 4. Append all M tree nodes' K/V to FP8 KV cache (fused sconv+l2clip+rmsnorm+append!) + attention */
    if ((tree_fuse_dyn_kv || tree_fuse_stat_kv) && has_dual_sconv) {
        size_t doff = (size_t)rt->tree_qkvg_bank_off + (size_t)vlayer * 128u;
        ik2_sconv_dual_side_t *ds = (ik2_sconv_dual_side_t *)((uint8_t *)rt->sconv_dual_desc_cpu + doff);
        uint32_t base_f = tree_fuse_dyn_kv ? (1u | 16u) : 0u;
        uint32_t ro_flag = (!sconv_inplace || tree_parent_va != 0ull || M > 8u) ? 4u : 0u;
        ds[0].x_ptr        = k_raw_va;
        ds[0].static_w_ptr = lw->k_sconv_w_va;
        ds[0].dyn_w_ptr    = tree_fuse_dyn_kv ? tm_dyn_w_k : 0ull;
        ds[0].state_ptr    = vs->k_sconv_state_va;
        ds[0].kv_cache_ptr = vs->k_cache_va;
        ds[0].kv_scale_ptr = vs->kv_scale_va;
        ds[0].side_flags   = base_f;
        ds[0].clip_bits    = IK2_QK_CLIP_BITS;
        ds[0].tree_parent_ptr = tree_parent_va;
        ds[1].x_ptr        = v_raw_va;
        ds[1].static_w_ptr = lw->v_sconv_w_va;
        ds[1].dyn_w_ptr    = tree_fuse_dyn_kv ? tm_dyn_w_v : 0ull;
        ds[1].state_ptr    = vs->v_sconv_state_va;
        ds[1].kv_cache_ptr = vs->v_cache_va;
        ds[1].kv_scale_ptr = vs->kv_scale_va;
        ds[1].side_flags   = base_f | 2u;
        ds[1].clip_bits    = 1u;
        ds[1].tree_parent_ptr = tree_parent_va;
        uint64_t d_va = rt->sconv_dual_desc_va + (uint64_t)doff;
        ik2_emit_sconv4_kv_dual_fp8_append_m(ib, k, d_va, seq_pos, kv_cap, M, IK2_KV_HEADS, ro_flag, true);
        if (rec) {
            rec->used_sconv_dual[vlayer]   = tree_fuse_dyn_kv ? 2u : 1u;
            rec->fused_sconv_kv_vl[vlayer] = 0u;
            rec->off_kv_pos[vlayer]        = pm4_ib_last_user_data_dw(ib) + 2u;
        }
        if (sconv_inplace && M > 8u) {
            ik2_emit_sconv4_kv_dual_fp8_append_m(ib, k, d_va, seq_pos, kv_cap, M, IK2_KV_HEADS, 8u, true);
        }
    } else if (tree_fuse_dyn_kv) {
        uint32_t ro_flag = (!sconv_inplace || M > 8u) ? 4u : 0u;
        ik2_emit_sconv4_dynamic_kv_fp8_append_m(
            ib, k, k_raw_va, lw->k_sconv_w_va, tm_dyn_w_k, vs->k_sconv_state_va,
            vs->k_cache_va, vs->kv_scale_va,
            seq_pos, kv_cap, M, IK2_KV_HEADS, 1u | ro_flag, IK2_QK_CLIP_BITS, false);
        if (rec) rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 12u;
        ik2_emit_sconv4_dynamic_kv_fp8_append_m(
            ib, k, v_raw_va, lw->v_sconv_w_va, tm_dyn_w_v, vs->v_sconv_state_va,
            vs->v_cache_va, vs->kv_scale_va,
            seq_pos, kv_cap, M, IK2_KV_HEADS, 1u | 2u | ro_flag, 1u, true);
        if (rec) {
            rec->fused_sconv_kv_vl[vlayer] = 1u;
            rec->off_kv_pos_v[vlayer]      = pm4_ib_last_user_data_dw(ib) + 12u;
        }
        if (sconv_inplace && M > 8u) {
            ik2_emit_sconv4_dynamic_kv_fp8_append_m(
                ib, k, k_raw_va, lw->k_sconv_w_va, tm_dyn_w_k, vs->k_sconv_state_va,
                vs->k_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, M, IK2_KV_HEADS, 8u, 0u, false);
            ik2_emit_sconv4_dynamic_kv_fp8_append_m(
                ib, k, v_raw_va, lw->v_sconv_w_va, tm_dyn_w_v, vs->v_sconv_state_va,
                vs->v_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, M, IK2_KV_HEADS, 8u, 0u, true);
        }
    } else if (tree_fuse_stat_kv) {
        uint32_t ro_flag = (!sconv_inplace || M > 8u) ? 4u : 0u;
        ik2_emit_sconv4_static_kv_fp8_append_m(
            ib, k, k_raw_va, lw->k_sconv_w_va, vs->k_sconv_state_va,
            vs->k_cache_va, vs->kv_scale_va,
            seq_pos, kv_cap, M, IK2_KV_HEADS, ro_flag, IK2_QK_CLIP_BITS, false);
        if (rec) rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
        ik2_emit_sconv4_static_kv_fp8_append_m(
            ib, k, v_raw_va, lw->v_sconv_w_va, vs->v_sconv_state_va,
            vs->v_cache_va, vs->kv_scale_va,
            seq_pos, kv_cap, M, IK2_KV_HEADS, 2u | ro_flag, 1u, true);
        if (rec) {
            rec->fused_sconv_kv_vl[vlayer] = 1u;
            rec->off_kv_pos_v[vlayer]      = pm4_ib_last_user_data_dw(ib) + 10u;
        }
        if (sconv_inplace && M > 8u) {
            ik2_emit_sconv4_static_kv_fp8_append_m(
                ib, k, k_raw_va, lw->k_sconv_w_va, vs->k_sconv_state_va,
                vs->k_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, M, IK2_KV_HEADS, 8u, 0u, false);
            ik2_emit_sconv4_static_kv_fp8_append_m(
                ib, k, v_raw_va, lw->v_sconv_w_va, vs->v_sconv_state_va,
                vs->v_cache_va, vs->kv_scale_va,
                seq_pos, kv_cap, M, IK2_KV_HEADS, 8u, 0u, true);
        }
    } else if (use_fused_kv) {
        uint32_t ud_fkv[15] = {
            (uint32_t)(rt->k_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->k_buf_va >> 32),
            (uint32_t)(rt->v_buf_va & 0xFFFFFFFFu),    (uint32_t)(rt->v_buf_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
            seq_pos, kv_cap, IK2_KV_HEADS, IK2_QK_CLIP_BITS,
            (lw->is_full_attn ? 1u : 0u) | 2u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_l2clip_kv_append_fp8_m, IK2_KV_HEADS, M, 1, 32, 1, 1, ud_fkv, 15);
        if (rec) rec->off_kv_pos[vlayer] = pm4_ib_last_user_data_dw(ib) + 10u;
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t p_m = lw->is_full_attn ? (seq_pos + m) : ((seq_pos + m) % kv_cap);
            uint64_t k_m = rt->k_buf_va + (uint64_t)m * 1024ull * sizeof(float);
            uint64_t v_m = rt->v_buf_va + (uint64_t)m * 1024ull * sizeof(float);
            uint32_t ud_kv[13] = {
                (uint32_t)(k_m & 0xFFFFFFFFu),             (uint32_t)(k_m >> 32),
                (uint32_t)(v_m & 0xFFFFFFFFu),             (uint32_t)(v_m >> 32),
                (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
                (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
                (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
                p_m, kv_cap, IK2_KV_HEADS
            };
            if (m + 1u < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
            else            pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
        }
    }

    bool is_tree_attn = (tree_mask_va != 0ull || tree_depth_va != 0ull);
    size_t ex_byte_off = (size_t)rt->tree_extra_bank_off + (size_t)vlayer * 64u;
    ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + ex_byte_off);
    ex->sink_ptr       = rt->sink_logits_va;
    ex->seq_len        = seq_pos + M;
    ex->window         = lw->is_full_attn ? 0u : IK2_SWA_WINDOW;
    ex->max_seq        = kv_cap;
    ex->M              = M | 0x80000000u; /* direct FP16 output for both rel and rel_tree! */
    ex->tree_mask_ptr  = tree_mask_va;
    ex->tree_depth_ptr = tree_depth_va;
    uint64_t ex_va = rt->attn_rel_extra_va + (uint64_t)ex_byte_off;
    uint64_t rb_va = (lw->wr_fp8_va && lw->rel_logits_proj_va) ? rt->rel_bias_buf_va : 0ull;
    uint32_t ud_ar[16] = {
        (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),        (uint32_t)(rt->q_buf_va >> 32),
        (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->k_cache_va >> 32),
        (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->v_cache_va >> 32),
        (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),     (uint32_t)(vs->kv_scale_va >> 32),
        (uint32_t)(rb_va & 0xFFFFFFFFu),               (uint32_t)(rb_va >> 32),
        (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),    (uint32_t)(rt->attn_gate_va >> 32),
        (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_out_f16_va >> 32),
        (uint32_t)(ex_va & 0xFFFFFFFFu),               (uint32_t)(ex_va >> 32)
    };
    uint32_t max_sk_m = (rt->tree_splitk_max_m >= 16u && rt->tree_splitk_max_m <= 64u)
                            ? rt->tree_splitk_max_m : 16u;
    uint32_t aged_toks_m = (lw->is_full_attn && rt->aged_prefix_slabs > 0u)
                               ? (rt->aged_prefix_slabs * GFX_SPARSE_KV_SLAB_TOKENS) : 0u;
    bool has_aged_m = (aged_toks_m > 0u && (seq_pos + M) > aged_toks_m && M <= max_sk_m &&
                       k->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle != NULL &&
                       k->k_flash_attn_partial_accum.code_bo.bo_handle != NULL &&
                       rt->aged_stage_k_va != 0ull);
    uint8_t sk_mode = ik2_tree_splitk_mode(seq_pos, M);
    bool use_tree_splitk = (M <= max_sk_m && (sk_mode > 0u || has_aged_m || rt->swa_valid_start_pos > 0u) &&
                            k->k_flash_attn_swa_gqa_rel_3q_tree_splitk.code_bo.bo_handle != NULL &&
                            k->k_flash_attn_rel_merge_splitk.code_bo.bo_handle != NULL &&
                            rt->attn_partial_out_va != 0ull && rt->attn_partial_ml_va != 0ull);
    if (!lw->is_full_attn) {
        if (use_tree_splitk && rt->swa_valid_start_pos > 0u && seq_pos >= rt->swa_valid_start_pos &&
            (seq_pos + M - rt->swa_valid_start_pos) <= IK2_SWA_WINDOW) {
            ex->window = rt->swa_valid_start_pos | 0x80000000u; /* exact SWA floor, 0 zero-slot reads! */
        } else {
            ex->window = ik2_eff_swa_window(rt, ex->seq_len);
        }
    } else if (has_aged_m && use_tree_splitk) {
        ex->window = aged_toks_m | 0x80000000u; /* exact aged-KV floor, 0 unmapped reads! */
    }
    if (use_tree_splitk) {
        const uint32_t S_splits = (sk_mode > 0u) ? ik2_tree_splitk_splits(sk_mode, lw->is_full_attn) : 4u;
        uint32_t *ex_u32 = (uint32_t *)((uint8_t *)rt->attn_rel_extra_cpu + ex_byte_off);
        ex_u32[10] = S_splits; /* offset +40 in 64 B slot */
        uint32_t ud_tsk[16] = {
            (uint32_t)(rt->q_buf_va & 0xFFFFFFFFu),            (uint32_t)(rt->q_buf_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),          (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),         (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(rb_va & 0xFFFFFFFFu),                   (uint32_t)(rb_va >> 32),
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            (uint32_t)(ex_va & 0xFFFFFFFFu),                   (uint32_t)(ex_va >> 32)
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_tree_splitk,
                            IK2_KV_HEADS, S_splits, (M + 7u) / 8u, 256, 1, 1, ud_tsk, 16);
        if (has_aged_m) {
            ik2_emit_aged_3bpe_slabs_accum(ib, k, rt, vlayer, M, S_splits);
        }
        /* Single batched merge across all M tree nodes (1 dispatch instead of M!) */
        uint32_t ud_mg[11] = {
            (uint32_t)(rt->attn_partial_out_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_partial_out_va >> 32),
            (uint32_t)(rt->attn_partial_ml_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_partial_ml_va >> 32),
            (uint32_t)(rt->sink_logits_va & 0xFFFFFFFFu),      (uint32_t)(rt->sink_logits_va >> 32),
            (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu),        (uint32_t)(rt->attn_gate_va >> 32),
            (uint32_t)(rt->attn_out_f16_va & 0xFFFFFFFFu),     (uint32_t)(rt->attn_out_f16_va >> 32),
            S_splits | (M << 16) | 0x80000000u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_rel_merge_splitk, IK2_Q_HEADS, M, 1, 32, 1, 1, ud_mg, 11);
    } else if (is_tree_attn && k->k_flash_attn_swa_gqa_rel_3q_tree64.code_bo.bo_handle) {
        /* tree64 now decodes BOTH M<=16 uint16_t and M>16 uint64_t tree_mask buffers! */
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_tree64, IK2_KV_HEADS, M, 1, 32, 1, 1, ud_ar, 16);
    } else if (is_tree_attn && M > 16u) {
        return -EINVAL; /* Refuse silent 64-bit -> 16-bit tree_mask truncation when M > 16 */
    } else if (is_tree_attn && k->k_flash_attn_swa_gqa_rel_3q_tree.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_tree, IK2_KV_HEADS, M, 1, 32, 1, 1, ud_ar, 16);
    } else if (!is_tree_attn && M >= 4u && k->k_flash_attn_swa_gqa_rel_3q_prefill.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_prefill, IK2_KV_HEADS, (M + 7u) / 8u, 1, 192, 1, 1, ud_ar, 16);
    } else if (!is_tree_attn && k->k_flash_attn_swa_gqa_rel_3q.code_bo.bo_handle) {
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q, IK2_KV_HEADS, M, 1, 32, 1, 1, ud_ar, 16);
    } else {
        const gfx_kernel_t *k_attn = is_tree_attn
                                         ? &k->k_flash_attn_swa_gqa_rel_tree
                                         : &k->k_flash_attn_swa_gqa_rel;
        pm4_dispatch_kernel_vmem(ib, k_attn, IK2_Q_HEADS, M, 1, 32, 1, 1, ud_ar, 16);
    }

    /* 5. wo_ud (reads direct FP16 attn_out_f16_va!) + Tree/Linear attn_sconv + AttnRes block push / residual add */
    uint64_t wo_dst = lw->attn_sconv_w_va ? attn_raw_va : rt->proj_tmp_va;
    if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, lw->dense_o_fp8_va, lw->dense_o_nv_scale_va,
                              rt->attn_out_f16_va, wo_dst, 3072u, IK2_HIDDEN_DIM, M,
                              lw->dense_o_nv_gs_bits, true);
    } else {
        emit_block_fp8_m_ex_dp4a(ib, k, lw->dense_o_fp8_va, lw->dense_o_scale_va,
                                 rt->attn_out_f16_va, wo_dst, 3072u, IK2_HIDDEN_DIM, M, rt->prefill_dp4a, true);
    }
    if ((pl % 6u) == 0u) {
        if (lw->attn_sconv_w_va) {
            if (sconv_inplace) {
                emit_sconv4_static_m(ib, k, rt->proj_tmp_va, lw->attn_sconv_w_va,
                                     vs->attn_sconv_state_va, rt->proj_tmp_va, IK2_HIDDEN_DIM, M);
            } else {
                emit_sconv4_static_tree_m(ib, k, attn_raw_va, lw->attn_sconv_w_va,
                                          vs->attn_sconv_state_va, rt->proj_tmp_va,
                                          tree_parent_va, IK2_HIDDEN_DIM, M);
            }
        }
        emit_gpu_copy_f32(ib, k, rt->x_act_va, rt->attn_res_blocks_va + (uint64_t)B_pre * h_m_bytes, M * IK2_HIDDEN_DIM);
        emit_gpu_copy_f32(ib, k, rt->proj_tmp_va, rt->x_act_va, M * IK2_HIDDEN_DIM);
    } else if (sconv_inplace && lw->attn_sconv_w_va && k->k_sconv4_static_res_m.code_bo.bo_handle) {
        uint32_t ud_sr[10] = {
            (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu),         (uint32_t)(rt->proj_tmp_va >> 32),
            (uint32_t)(lw->attn_sconv_w_va & 0xFFFFFFFFu),     (uint32_t)(lw->attn_sconv_w_va >> 32),
            (uint32_t)(vs->attn_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(vs->attn_sconv_state_va >> 32),
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),            (uint32_t)(rt->x_act_va >> 32),
            IK2_HIDDEN_DIM, M
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
    } else {
        if (lw->attn_sconv_w_va) {
            if (sconv_inplace) {
                emit_sconv4_static_m(ib, k, rt->proj_tmp_va, lw->attn_sconv_w_va,
                                     vs->attn_sconv_state_va, rt->proj_tmp_va, IK2_HIDDEN_DIM, M);
            } else {
                emit_sconv4_static_tree_m(ib, k, attn_raw_va, lw->attn_sconv_w_va,
                                          vs->attn_sconv_state_va, rt->proj_tmp_va,
                                          tree_parent_va, IK2_HIDDEN_DIM, M);
            }
        }
        uint32_t ud_res[8] = {
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
            (uint32_t)(rt->proj_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->proj_tmp_va >> 32),
            (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
            M * IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (M * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
    }

    /* 6. Pre-MLP AttnRes + Cross-Pass MessageGate + mlp_norm + Sigmoid+Bias Top-8 Router */
    uint64_t h_mlp_va = rt->x_act_va;
    if (rt->attn_res_mlp_q_va[pl]) {
        emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                            rt->attn_res_mlp_q_va[pl], rt->attn_res_mix_out_va,
                            B_post, 1u, IK2_HIDDEN_DIM, M);
        h_mlp_va = rt->attn_res_mix_out_va;
    }
    if (pass > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
        rt->prev_pass_blocks_va && rt->cross_pass_q_va && lw->ctrl_down_va[3]) {
        uint32_t ci = pl - IK2_LOOP_START;
        uint64_t prev_partial_va = rt->prev_pass_blocks_va + 2u * h_m_bytes;
        emit_attn_res_mix_m(ib, k, rt, rt->prev_pass_blocks_va, prev_partial_va,
                            rt->cross_pass_q_va + (uint64_t)(2u * ci + 1u) * h_bytes,
                            rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, M);
        emit_message_gate_r64_m(ib, k, rt, h_mlp_va, rt->ctrl_tmp_va,
                                lw->ctrl_down_va[3], lw->ctrl_forget_va[3], lw->ctrl_gain_va[3],
                                h_mlp_va, IK2_HIDDEN_DIM, M);
    }
    if (ik2_use_shared_gu_suh(k, rt, lw)) {
        emit_rmsnorm_bf16w_h128_m(ib, k, h_mlp_va, lw->mlp_norm_va, lw->shared_gu_suh_va,
                                  rt->x_norm_f32_va, rt->x_rot_va, IK2_HIDDEN_DIM, M, 12u);
    } else {
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, h_mlp_va, lw->mlp_norm_va, rt->x_norm_f32_va, IK2_HIDDEN_DIM, 1u, M);
    }

    emit_bf16_gemm_m_ex(ib, k, lw->router_w_va, rt->x_norm_f32_va, 0ull, rt->router_logits_va,
                        IK2_HIDDEN_DIM, IK2_NUM_EXPERTS, 0u, M, true);

    uint32_t rtr_k_eff = (rt->turbo_topk >= 1u && rt->turbo_topk < IK2_TOP_K) ? rt->turbo_topk : 0u;
    uint32_t rtr_cfg   = ((rt->expert_top_p_u8 & 0xFFu) << 20) | ((rtr_k_eff & 0xFu) << 16);
    uint32_t ud_rt[10] = {
        (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
        (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu),   (uint32_t)(lw->router_bias_va >> 32),
        (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
        (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32),
        IK2_ROUTE_SCALE_BITS, rtr_cfg | M
    };
    pm4_dispatch_kernel(ib, &k->k_moe_router_top8_sigmoid_bias, M, 1, 1, 32, 1, 1, ud_rt, 10);
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_tree_pre_moe_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, uint32_t vlayer,
                            uint32_t seq_pos, uint32_t M,
                            uint64_t tree_mask_va, uint64_t tree_depth_va,
                            uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                            uint64_t sconv_save_vl_va) {
    return ik2_emit_tree_pre_moe_m_rec(ib, k, rt, vlayer, seq_pos, M,
                                       tree_mask_va, tree_depth_va, tree_parent_va,
                                       tree_depth_cpu, sconv_save_vl_va, NULL);
}

static void ik2_emit_moe_compute_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                   const ik2_runtime_t *rt, const ik2_layer_weights_t *lw,
                                   uint32_t M, bool use_mlp_sconv, uint64_t mlp_raw_va) {
    const size_t h_bytes = (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const gfx_kernel_t *k_top8 = k->k_exl3_trellis_gemv_top8_v3.code_bo.bo_handle
                                     ? &k->k_exl3_trellis_gemv_top8_v3
                                     : (k->k_exl3_trellis_gemv_top8_v2.code_bo.bo_handle
                                            ? &k->k_exl3_trellis_gemv_top8_v2
                                            : &k->k_exl3_trellis_gemv_top8);
    const gfx_kernel_t *k_swi = k->k_swiglu_softcap_mul.code_bo.bo_handle
                                    ? &k->k_swiglu_softcap_mul : &k->k_swiglu_softcap_f32;
    uint32_t total_inter = IK2_TOP_K * IK2_EXPERT_INTER_DIM;

    /* Exact per-node Top-8 EXL3 MoE staged across all M tokens with disjoint scratch slices:
     * Uses GPU-side grouped expert GEMM (moe_group_route_m + exl3_trellis_gemm_grouped_m) for M=2..16
     * so shared experts across tokens are loaded ONCE in registers (100% bit-exact!). */
    const uint64_t rot_stride   = (uint64_t)IK2_TOP_K * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
    const uint64_t inter_stride = (uint64_t)IK2_TOP_K * (uint64_t)IK2_EXPERT_INTER_DIM * sizeof(float);
    bool use_grouped_moe = (M >= 2u && M <= 16u && rt->moe_group_meta_va != 0ull &&
                            k->k_moe_group_route_m.code_bo.bo_handle != NULL &&
                            k->k_exl3_trellis_gemm_grouped_m.code_bo.bo_handle != NULL);
    bool use_grouped16_moe = (M > 16u && M <= 512u && rt->moe_group_meta_va != 0ull &&
                              k->k_moe_group_route_128_m.code_bo.bo_handle != NULL &&
                              k->k_exl3_trellis_gemm_grouped16_m.code_bo.bo_handle != NULL);
    bool any_lut3 = (lw->lut3_gate_up || lw->lut3_down);
    bool use_hybrid_pk16 = (use_grouped16_moe &&
                            (!any_lut3 || k->k_exl3_lut3_gemm_pk16.code_bo.bo_handle != NULL) &&
                            (!lw->lut2_gate_up || k->k_exl3_lut2_gemm_pk16.code_bo.bo_handle != NULL) &&
                            k->k_exl3_trellis_gemm_top8_pk16max.code_bo.bo_handle != NULL);
    uint32_t grp16_max = 0u, hyb_max_big = 0u;
    if (use_hybrid_pk16) {
        hyb_max_big = (M <= 64u) ? 32u : ((M <= 128u) ? 64u : ((M * IK2_TOP_K) / 17u + 4u));
        if (hyb_max_big > 256u) hyb_max_big = 256u;
        grp16_max = 128u;
    } else if (use_grouped16_moe) {
        grp16_max = (M * IK2_TOP_K < 128u + M / 2u) ? (M * IK2_TOP_K) : (128u + M / 2u);
        if (grp16_max > 256u) grp16_max = 256u;
    }

    /* Phase 1: Deduplicate router_idx[M*8] + Batched FP16 Input WHT128 + suh.
     * With verified shared gate/up suh (24/24 layers), mlp_norm already computed [2, M, D] FP16
     * in x_rot_va -> skip 2x hadamard128_scale_top8 and pass bit-30 (0x40000000) x_dense_tok_idx! */
    bool use_xrot_f16  = (use_grouped_moe || use_grouped16_moe || k_top8 == &k->k_exl3_trellis_gemv_top8_v3);
    bool use_shared_gu = (ik2_use_shared_gu_suh(k, rt, lw) &&
                          (use_grouped_moe || use_grouped16_moe ||
                           (M == 1u && k_top8 == &k->k_exl3_trellis_gemv_top8_v3)));
    bool do_cond_moe = (rt->moe_cond_exec && rt->moe_group_meta_va != 0ull &&
                        (use_grouped16_moe || (use_grouped_moe && M >= 6u)));
    uint32_t m_route_arg = do_cond_moe ? (M | 0x40000000u) : M;
    if (use_grouped16_moe) {
        uint32_t route_s5 = use_hybrid_pk16 ? (hyb_max_big | 0x80000000u) : grp16_max;
        uint32_t ud_gr16[6] = {
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),     (uint32_t)(rt->router_idx_va >> 32),
            (uint32_t)(rt->moe_group_meta_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_group_meta_va >> 32),
            m_route_arg, route_s5
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_moe_group_route_128_m, 1, 1, 1, 32, 1, 1, ud_gr16, 6);
        if (use_shared_gu) {
            if (do_cond_moe) pm4_cs_partial_flush_gl2_wb(ib);
            else             pm4_cs_partial_flush_vmem(ib);
        }
    } else if (use_grouped_moe) {
        uint32_t ud_gr[5] = {
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),     (uint32_t)(rt->router_idx_va >> 32),
            (uint32_t)(rt->moe_group_meta_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_group_meta_va >> 32),
            m_route_arg
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_moe_group_route_m, 1, 1, 1, 32, 1, 1, ud_gr, 5);
        if (use_shared_gu) {
            if (do_cond_moe) pm4_cs_partial_flush_gl2_wb(ib);
            else             pm4_cs_partial_flush_vmem(ib);
        }
    }
    if (!use_shared_gu) {
        uint32_t h128_flags = 1u | 0x40000000u | (use_xrot_f16 ? 0x80000000u : 0u);
        uint32_t ud_hg[11] = {
            (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f32_va >> 32),
            (uint32_t)(lw->gate_suh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_suh_ptrs_va >> 32),
            (uint32_t)(rt->x_rot_va & 0xFFFFFFFFu),         (uint32_t)(rt->x_rot_va >> 32),
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
            IK2_HIDDEN_DIM, h128_flags, 0u
        };
        pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_top8,
                                      IK2_HIDDEN_DIM / 128u, M * IK2_TOP_K, 1, 32, 1, 1, ud_hg, 11);
        uint32_t ud_hu[11] = {
            (uint32_t)(rt->x_norm_f32_va & 0xFFFFFFFFu),  (uint32_t)(rt->x_norm_f32_va >> 32),
            (uint32_t)(lw->up_suh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->up_suh_ptrs_va >> 32),
            (uint32_t)(rt->x_rot_up_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_rot_up_va >> 32),
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),  (uint32_t)(rt->router_idx_va >> 32),
            IK2_HIDDEN_DIM, h128_flags, 0u
        };
        if (do_cond_moe) {
            pm4_dispatch_kernel_nobarrier(ib, &k->k_exl3_hadamard128_scale_top8,
                                          IK2_HIDDEN_DIM / 128u, M * IK2_TOP_K, 1, 32, 1, 1, ud_hu, 11);
            pm4_cs_partial_flush_gl2_wb(ib);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_exl3_hadamard128_scale_top8,
                                IK2_HIDDEN_DIM / 128u, M * IK2_TOP_K, 1, 32, 1, 1, ud_hu, 11);
        }
    }

    /* Phase 2: EXL3 (or opt-in LUT3 / LUT2) gate_proj + up_proj (4-wave block=128 grouped + hybrid 64-tok coop pk16!) */
    bool use_lut3_gu = (lw->lut3_gate_up && use_xrot_f16 &&
                        k->k_exl3_lut3_gemm_grouped16_m.code_bo.bo_handle != NULL &&
                        k->k_exl3_lut3_gemv_top8.code_bo.bo_handle != NULL);
    bool use_lut2_gu = (!use_lut3_gu && lw->lut2_gate_up && use_xrot_f16 &&
                        k->k_exl3_lut2_gemm_grouped16_m.code_bo.bo_handle != NULL &&
                        k->k_exl3_lut2_gemv_top8.code_bo.bo_handle != NULL);
    uint32_t kb_gu = use_xrot_f16 ? (lw->k_bits_gate_up | 0x80000000u) : lw->k_bits_gate_up;
    if (use_grouped16_moe || use_grouped_moe) {
        const gfx_kernel_t *k_grp = use_lut3_gu ? &k->k_exl3_lut3_gemm_grouped16_m
                                                : (use_lut2_gu ? &k->k_exl3_lut2_gemm_grouped16_m
                                                               : (use_grouped16_moe ? &k->k_exl3_trellis_gemm_grouped16_m
                                                                                    : &k->k_exl3_trellis_gemm_grouped_m));
        uint32_t gy_grp = use_grouped16_moe ? grp16_max : (M * IK2_TOP_K);
        uint32_t n_tiles = IK2_EXPERT_INTER_DIM / 16u;
        uint32_t gx_grp  = (n_tiles + 3u) / 4u;
        uint32_t kb_grp  = use_shared_gu ? (kb_gu | 0x40000000u) : kb_gu;
        uint32_t kb_gu_grp = ((use_lut3_gu || use_lut2_gu) && !use_grouped16_moe) ? (kb_grp | 0x20000000u) : kb_grp;
        uint64_t xrot_up_va_eff = use_shared_gu
                                      ? (rt->x_rot_va + (uint64_t)M * (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t))
                                      : rt->x_rot_up_va;
        uint64_t cond_big_va = rt->moe_group_meta_va + 0x24000ull;
        uint64_t cond_hi_va  = rt->moe_group_meta_va + (use_grouped16_moe ? 0x24040ull : 0x24080ull);
        uint32_t gy_lo       = do_cond_moe ? (use_hybrid_pk16 ? 64u : (gy_grp / 2u)) : gy_grp;
        uint32_t gy_hi       = (gy_grp > gy_lo) ? (gy_grp - gy_lo) : 0u;
        uint64_t meta_hi_va  = rt->moe_group_meta_va + (uint64_t)gy_lo * (use_grouped16_moe ? 128ull : 64ull);

        uint32_t ud_g[11] = {
            (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
            (uint32_t)(rt->moe_group_meta_va & 0xFFFFFFFFu),    (uint32_t)(rt->moe_group_meta_va >> 32),
            (uint32_t)(rt->x_rot_va & 0xFFFFFFFFu),             (uint32_t)(rt->x_rot_va >> 32),
            (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),          (uint32_t)(rt->ffn_gate_va >> 32),
            IK2_HIDDEN_DIM / 16u, n_tiles, kb_gu_grp
        };
        pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_lo, 1, 128, 1, 1, ud_g, 11);
        if (do_cond_moe && gy_hi > 0u) {
            uint32_t ud_g_hi[11];
            memcpy(ud_g_hi, ud_g, sizeof(ud_g));
            ud_g_hi[2] = (uint32_t)(meta_hi_va & 0xFFFFFFFFu);
            ud_g_hi[3] = (uint32_t)(meta_hi_va >> 32);
            size_t ce_ghi = pm4_emit_cond_exec_begin(ib, cond_hi_va);
            pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_hi, 1, 128, 1, 1, ud_g_hi, 11);
            pm4_emit_cond_exec_end(ib, ce_ghi);
        }
        if (use_hybrid_pk16) {
            bool use_dp4a_gu = (rt->prefill_dp4a && !use_lut3_gu && !use_lut2_gu &&
                                ((n_tiles % 8u) == 0u) && (((IK2_HIDDEN_DIM / 16u) % 4u) == 0u) &&
                                k->k_exl3_trellis_gemm_dp4a_64x128.code_bo.bo_handle != NULL);
            const gfx_kernel_t *k_big = use_lut3_gu ? &k->k_exl3_lut3_gemm_pk16
                                                    : (use_lut2_gu ? &k->k_exl3_lut2_gemm_pk16
                                                                   : (use_dp4a_gu ? &k->k_exl3_trellis_gemm_dp4a_64x128
                                                                                  : &k->k_exl3_trellis_gemm_top8_pk16max));
            uint32_t gx_big = use_dp4a_gu ? (n_tiles / 8u) : (n_tiles / 4u);
            uint32_t bx_big = use_dp4a_gu ? 256u : 128u;
            uint64_t big_va = rt->moe_group_meta_va + 16384ull;
            uint32_t ud_gb[13] = {
                (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
                (uint32_t)(big_va & 0xFFFFFFFFu),                   (uint32_t)(big_va >> 32),
                (uint32_t)(rt->x_rot_va & 0xFFFFFFFFu),             (uint32_t)(rt->x_rot_va >> 32),
                (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),          (uint32_t)(rt->ffn_gate_va >> 32),
                IK2_HIDDEN_DIM / 16u, n_tiles, kb_grp | 0x20000000u, 0u, hyb_max_big
            };
            if (do_cond_moe) {
                size_t ce_gb = pm4_emit_cond_exec_begin(ib, cond_big_va);
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_gb, 13);
                pm4_emit_cond_exec_end(ib, ce_gb);
            } else {
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_gb, 13);
            }
        }
        uint32_t ud_u[11] = {
            (uint32_t)(lw->up_trellis_ptrs_va & 0xFFFFFFFFu),   (uint32_t)(lw->up_trellis_ptrs_va >> 32),
            (uint32_t)(rt->moe_group_meta_va & 0xFFFFFFFFu),    (uint32_t)(rt->moe_group_meta_va >> 32),
            (uint32_t)(xrot_up_va_eff & 0xFFFFFFFFu),           (uint32_t)(xrot_up_va_eff >> 32),
            (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),            (uint32_t)(rt->ffn_up_va >> 32),
            IK2_HIDDEN_DIM / 16u, n_tiles, kb_gu_grp
        };
        pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_lo, 1, 128, 1, 1, ud_u, 11);
        if (do_cond_moe && gy_hi > 0u) {
            uint32_t ud_u_hi[11];
            memcpy(ud_u_hi, ud_u, sizeof(ud_u));
            ud_u_hi[2] = (uint32_t)(meta_hi_va & 0xFFFFFFFFu);
            ud_u_hi[3] = (uint32_t)(meta_hi_va >> 32);
            size_t ce_uhi = pm4_emit_cond_exec_begin(ib, cond_hi_va);
            pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_hi, 1, 128, 1, 1, ud_u_hi, 11);
            pm4_emit_cond_exec_end(ib, ce_uhi);
        }
        if (use_hybrid_pk16) {
            bool use_dp4a_gu = (rt->prefill_dp4a && !use_lut3_gu && !use_lut2_gu &&
                                ((n_tiles % 8u) == 0u) && (((IK2_HIDDEN_DIM / 16u) % 4u) == 0u) &&
                                k->k_exl3_trellis_gemm_dp4a_64x128.code_bo.bo_handle != NULL);
            const gfx_kernel_t *k_big = use_lut3_gu ? &k->k_exl3_lut3_gemm_pk16
                                                    : (use_lut2_gu ? &k->k_exl3_lut2_gemm_pk16
                                                                   : (use_dp4a_gu ? &k->k_exl3_trellis_gemm_dp4a_64x128
                                                                                  : &k->k_exl3_trellis_gemm_top8_pk16max));
            uint32_t gx_big = use_dp4a_gu ? (n_tiles / 8u) : (n_tiles / 4u);
            uint32_t bx_big = use_dp4a_gu ? 256u : 128u;
            uint64_t big_va = rt->moe_group_meta_va + 16384ull;
            uint32_t ud_ub[13] = {
                (uint32_t)(lw->up_trellis_ptrs_va & 0xFFFFFFFFu),   (uint32_t)(lw->up_trellis_ptrs_va >> 32),
                (uint32_t)(big_va & 0xFFFFFFFFu),                   (uint32_t)(big_va >> 32),
                (uint32_t)(xrot_up_va_eff & 0xFFFFFFFFu),           (uint32_t)(xrot_up_va_eff >> 32),
                (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),            (uint32_t)(rt->ffn_up_va >> 32),
                IK2_HIDDEN_DIM / 16u, n_tiles, kb_grp | 0x20000000u, 0u, hyb_max_big
            };
            if (do_cond_moe) {
                size_t ce_ub = pm4_emit_cond_exec_begin(ib, cond_big_va);
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_ub, 13);
                pm4_emit_cond_exec_end(ib, ce_ub);
            } else {
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_ub, 13);
            }
        }
        pm4_cs_partial_flush_vmem(ib);
    } else {
        const gfx_kernel_t *k_gu = use_lut3_gu ? &k->k_exl3_lut3_gemv_top8
                                               : (use_lut2_gu ? &k->k_exl3_lut2_gemv_top8 : k_top8);
        bool is_v3 = (k_top8 == &k->k_exl3_trellis_gemv_top8_v3 || use_lut3_gu || use_lut2_gu);
        uint64_t xrot_tok_stride = use_xrot_f16 ? (rot_stride / 2ull) : rot_stride;
        uint32_t kb_gu_eff = use_shared_gu ? (kb_gu | 0x40000000u) : kb_gu;
        uint32_t xrot_str  = use_shared_gu ? 0u : IK2_HIDDEN_DIM;
        uint64_t xrot_u_base = use_shared_gu ? (rt->x_rot_va + (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t))
                                             : rt->x_rot_up_va;
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            emit_exl3_trellis_top8(ib, k_gu, lw->gate_trellis_ptrs_va, rm_idx,
                                   rt->x_rot_va + (uint64_t)m * xrot_tok_stride,
                                   rt->ffn_gate_va + (uint64_t)m * inter_stride,
                                   IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                   kb_gu_eff, xrot_str, is_v3, false);
        }
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            emit_exl3_trellis_top8(ib, k_gu, lw->up_trellis_ptrs_va, rm_idx,
                                   xrot_u_base + (uint64_t)m * xrot_tok_stride,
                                   rt->ffn_up_va + (uint64_t)m * inter_stride,
                                   IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM,
                                   kb_gu_eff, xrot_str, is_v3, (m + 1u == M));
        }
    }

    /* Phase 3: Fused H128(gate)*svh + H128(up)*svh + Softcap SwiGLU + H128(inter*down_suh)
     * Single batched dispatch across all M*8 (token, expert) slots; FP16 output when down_proj supports it! */
    bool use_down_f16 = (use_xrot_f16 && k->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle != NULL);
    if (k->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle) {
        emit_exl3_h128_svh_swiglu_suh_flat(ib, k,
                                           rt->ffn_gate_va, rt->ffn_up_va,
                                           lw->gate_svh_ptrs_va, lw->up_svh_ptrs_va,
                                           lw->down_suh_ptrs_va,
                                           rt->ffn_inter_f32_va,
                                           rt->router_idx_va, IK2_EXPERT_INTER_DIM,
                                           M * IK2_TOP_K, use_down_f16 ? 2u : 0u, true);
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            uint64_t gm = rt->ffn_gate_va + (uint64_t)m * inter_stride;
            uint64_t um = rt->ffn_up_va + (uint64_t)m * inter_stride;
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  gm, lw->gate_svh_ptrs_va, gm,
                                  rm_idx, IK2_EXPERT_INTER_DIM, 0u, IK2_EXPERT_INTER_DIM, false);
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  um, lw->up_svh_ptrs_va, um,
                                  rm_idx, IK2_EXPERT_INTER_DIM, 0u, IK2_EXPERT_INTER_DIM, (m + 1u == M));
        }
        uint32_t all_inter = M * total_inter;
        uint32_t ud_swi[9] = {
            (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),      (uint32_t)(rt->ffn_gate_va >> 32),
            (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),        (uint32_t)(rt->ffn_up_va >> 32),
            (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_f32_va >> 32),
            all_inter, IK2_GATE_CAP_BITS, IK2_UP_CAP_BITS
        };
        pm4_dispatch_kernel_vmem(ib, k_swi, (all_inter + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            uint64_t im = rt->ffn_inter_f32_va + (uint64_t)m * inter_stride;
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  im, lw->down_suh_ptrs_va, im,
                                  rm_idx, IK2_EXPERT_INTER_DIM, 1u, IK2_EXPERT_INTER_DIM, (m + 1u == M));
        }
    }

    /* Phase 4: EXL3 (or opt-in LUT3) down_proj across all M tokens (4-wave block=128 grouped + hybrid 64-tok coop pk16!) */
    bool use_lut3_dn = (lw->lut3_down && use_down_f16 &&
                        k->k_exl3_lut3_gemm_grouped16_m.code_bo.bo_handle != NULL &&
                        k->k_exl3_lut3_gemv_top8.code_bo.bo_handle != NULL);
    uint32_t kb_dn = use_down_f16 ? (lw->k_bits_down | 0x80000000u) : lw->k_bits_down;
    if (use_grouped16_moe || use_grouped_moe) {
        const gfx_kernel_t *k_grp = use_lut3_dn ? &k->k_exl3_lut3_gemm_grouped16_m
                                                : (use_grouped16_moe ? &k->k_exl3_trellis_gemm_grouped16_m
                                                                     : &k->k_exl3_trellis_gemm_grouped_m);
        uint32_t kb_dn_grp = (use_lut3_dn && !use_grouped16_moe) ? (kb_dn | 0x20000000u) : kb_dn;
        uint32_t gy_grp = use_grouped16_moe ? grp16_max : (M * IK2_TOP_K);
        uint32_t n_tiles = IK2_HIDDEN_DIM / 16u;
        uint32_t gx_grp  = (n_tiles + 3u) / 4u;
        uint64_t cond_big_va = rt->moe_group_meta_va + 0x24000ull;
        uint64_t cond_hi_va  = rt->moe_group_meta_va + (use_grouped16_moe ? 0x24040ull : 0x24080ull);
        uint32_t gy_lo       = do_cond_moe ? (use_hybrid_pk16 ? 64u : (gy_grp / 2u)) : gy_grp;
        uint32_t gy_hi       = (gy_grp > gy_lo) ? (gy_grp - gy_lo) : 0u;
        uint64_t meta_hi_va  = rt->moe_group_meta_va + (uint64_t)gy_lo * (use_grouped16_moe ? 128ull : 64ull);

        uint32_t ud_d[11] = {
            (uint32_t)(lw->down_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->down_trellis_ptrs_va >> 32),
            (uint32_t)(rt->moe_group_meta_va & 0xFFFFFFFFu),    (uint32_t)(rt->moe_group_meta_va >> 32),
            (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu),     (uint32_t)(rt->ffn_inter_f32_va >> 32),
            (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu),          (uint32_t)(rt->exp_out8_va >> 32),
            IK2_EXPERT_INTER_DIM / 16u, n_tiles, kb_dn_grp
        };
        pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_lo, 1, 128, 1, 1, ud_d, 11);
        if (do_cond_moe && gy_hi > 0u) {
            uint32_t ud_d_hi[11];
            memcpy(ud_d_hi, ud_d, sizeof(ud_d));
            ud_d_hi[2] = (uint32_t)(meta_hi_va & 0xFFFFFFFFu);
            ud_d_hi[3] = (uint32_t)(meta_hi_va >> 32);
            size_t ce_dhi = pm4_emit_cond_exec_begin(ib, cond_hi_va);
            pm4_dispatch_kernel_nobarrier(ib, k_grp, gx_grp, gy_hi, 1, 128, 1, 1, ud_d_hi, 11);
            pm4_emit_cond_exec_end(ib, ce_dhi);
        }
        if (use_hybrid_pk16) {
            bool use_dp4a_dn = (rt->prefill_dp4a && !use_lut3_dn &&
                                ((n_tiles % 8u) == 0u) && (((IK2_EXPERT_INTER_DIM / 16u) % 4u) == 0u) &&
                                k->k_exl3_trellis_gemm_dp4a_64x128.code_bo.bo_handle != NULL);
            const gfx_kernel_t *k_big = use_lut3_dn ? &k->k_exl3_lut3_gemm_pk16
                                                    : (use_dp4a_dn ? &k->k_exl3_trellis_gemm_dp4a_64x128
                                                                   : &k->k_exl3_trellis_gemm_top8_pk16max);
            uint32_t gx_big = use_dp4a_dn ? (n_tiles / 8u) : (n_tiles / 4u);
            uint32_t bx_big = use_dp4a_dn ? 256u : 128u;
            uint64_t big_va = rt->moe_group_meta_va + 16384ull;
            uint32_t ud_db[13] = {
                (uint32_t)(lw->down_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->down_trellis_ptrs_va >> 32),
                (uint32_t)(big_va & 0xFFFFFFFFu),                   (uint32_t)(big_va >> 32),
                (uint32_t)(rt->ffn_inter_f32_va & 0xFFFFFFFFu),     (uint32_t)(rt->ffn_inter_f32_va >> 32),
                (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu),          (uint32_t)(rt->exp_out8_va >> 32),
                IK2_EXPERT_INTER_DIM / 16u, n_tiles, kb_dn | 0x20000000u, 0u, hyb_max_big
            };
            if (do_cond_moe) {
                size_t ce_db = pm4_emit_cond_exec_begin(ib, cond_big_va);
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_db, 13);
                pm4_emit_cond_exec_end(ib, ce_db);
            } else {
                pm4_dispatch_kernel_nobarrier(ib, k_big, gx_big, hyb_max_big, 1, bx_big, 1, 1, ud_db, 13);
            }
        }
        pm4_cs_partial_flush_vmem(ib);
    } else {
        const gfx_kernel_t *k_dn = use_lut3_dn ? &k->k_exl3_lut3_gemv_top8 : k_top8;
        bool is_v3 = (k_top8 == &k->k_exl3_trellis_gemv_top8_v3 || use_lut3_dn);
        uint64_t inter_in_stride = use_down_f16 ? (inter_stride / 2ull) : inter_stride;
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            emit_exl3_trellis_top8(ib, k_dn, lw->down_trellis_ptrs_va, rm_idx,
                                   rt->ffn_inter_f32_va + (uint64_t)m * inter_in_stride,
                                   rt->exp_out8_va + (uint64_t)m * rot_stride,
                                   IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM,
                                   kb_dn, IK2_EXPERT_INTER_DIM, is_v3, (m + 1u == M));
        }
    }

    /* Phase 5+6: Fused Output WHT128 * down_svh + Weighted Top-8 reduction across all M tokens (1 dispatch!) */
    if (k->k_exl3_h128_svh_reduce8_m.code_bo.bo_handle) {
        uint64_t acc_dst = use_mlp_sconv ? mlp_raw_va : rt->x_act_va;
        uint32_t ud_fr[12] = {
            (uint32_t)(rt->exp_out8_va & 0xFFFFFFFFu),      (uint32_t)(rt->exp_out8_va >> 32),
            (uint32_t)(lw->down_svh_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->down_svh_ptrs_va >> 32),
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
            (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32),
            (uint32_t)(acc_dst & 0xFFFFFFFFu),              (uint32_t)(acc_dst >> 32),
            IK2_HIDDEN_DIM, use_mlp_sconv ? 0u : 1u
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_exl3_h128_svh_reduce8_m, IK2_HIDDEN_DIM / 128u, M, 1, 256, 1, 1, ud_fr, 12);
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_idx = rt->router_idx_va + (uint64_t)m * IK2_TOP_K * sizeof(uint32_t);
            uint64_t em = rt->exp_out8_va + (uint64_t)m * rot_stride;
            emit_hadamard128_top8(ib, &k->k_exl3_hadamard128_scale_top8,
                                  em, lw->down_svh_ptrs_va, em,
                                  rm_idx, IK2_HIDDEN_DIM, 0u, IK2_HIDDEN_DIM, (m + 1u == M));
        }
        for (uint32_t m = 0; m < M; ++m) {
            uint64_t rm_w   = rt->router_w_va + (uint64_t)m * IK2_TOP_K * sizeof(float);
            uint64_t em     = rt->exp_out8_va + (uint64_t)m * rot_stride;
            uint64_t ym_dst = use_mlp_sconv
                                  ? (mlp_raw_va + (uint64_t)m * h_bytes)
                                  : (rt->x_act_va + (uint64_t)m * h_bytes);
            uint32_t ud_red[8] = {
                (uint32_t)(ym_dst & 0xFFFFFFFFu), (uint32_t)(ym_dst >> 32),
                (uint32_t)(em & 0xFFFFFFFFu),     (uint32_t)(em >> 32),
                (uint32_t)(rm_w & 0xFFFFFFFFu),   (uint32_t)(rm_w >> 32),
                IK2_HIDDEN_DIM, use_mlp_sconv ? 0u : 1u
            };
            if (m + 1u < M) pm4_dispatch_kernel_nobarrier(ib, &k->k_moe_weighted_reduce8_f32, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_red, 8);
            else            pm4_dispatch_kernel_vmem(ib, &k->k_moe_weighted_reduce8_f32, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_red, 8);
        }
    }
}

int ik2_emit_tree_moe_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                        const ik2_runtime_t *rt, uint32_t vlayer,
                        uint32_t M, uint64_t tree_parent_va,
                        uint64_t sconv_save_vl_va) {
    if (M == 0u || M > 512u) return -EINVAL;
    uint32_t pl = 0, pass = 0;
    ik2_virt_to_phys(vlayer, &pl, &pass);
    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    const ik2_virt_state_t *vs = &rt->virt_state[vlayer];
    (void)pass;

    const size_t h_bytes   = (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t h_m_bytes = (size_t)M * h_bytes;
    bool sconv_inplace     = (sconv_save_vl_va == 0ull && tree_parent_va == 0ull);
    uint64_t mlp_raw_va    = sconv_inplace ? rt->moe_acc_va
                                           : (sconv_save_vl_va + (uint64_t)M * (1024ull + 1024ull + 2304ull) * sizeof(float));
    bool use_mlp_sconv = (lw->mlp_sconv_w_va != 0 &&
                          (sconv_inplace ? (k->k_sconv4_static_m.code_bo.bo_handle != NULL)
                                         : (k->k_sconv4_static_tree_m.code_bo.bo_handle != NULL)));

    ik2_emit_moe_compute_m(ib, k, rt, lw, M, use_mlp_sconv, mlp_raw_va);

    if (use_mlp_sconv) {
        if (sconv_inplace && k->k_sconv4_static_res_m.code_bo.bo_handle) {
            uint32_t ud_sr[10] = {
                (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu),         (uint32_t)(rt->moe_acc_va >> 32),
                (uint32_t)(lw->mlp_sconv_w_va & 0xFFFFFFFFu),     (uint32_t)(lw->mlp_sconv_w_va >> 32),
                (uint32_t)(vs->mlp_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(vs->mlp_sconv_state_va >> 32),
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),           (uint32_t)(rt->x_act_va >> 32),
                IK2_HIDDEN_DIM, M
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
        } else {
            if (sconv_inplace) {
                emit_sconv4_static_m(ib, k, rt->moe_acc_va, lw->mlp_sconv_w_va,
                                     vs->mlp_sconv_state_va, rt->moe_acc_va, IK2_HIDDEN_DIM, M);
            } else {
                emit_sconv4_static_tree_m(ib, k, mlp_raw_va, lw->mlp_sconv_w_va,
                                          vs->mlp_sconv_state_va, rt->moe_acc_va,
                                          tree_parent_va, IK2_HIDDEN_DIM, M);
            }
            uint32_t ud_res[8] = {
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                (uint32_t)(rt->moe_acc_va & 0xFFFFFFFFu), (uint32_t)(rt->moe_acc_va >> 32),
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),   (uint32_t)(rt->x_act_va >> 32),
                M * IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (M * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
        }
    }

    /* Save loop pass boundaries & DFlash2 taps [5, 23, 41, 48] for all M tree nodes */
    if (vlayer == 5u && rt->pre_loop_blocks_va) {
        emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va, rt->pre_loop_blocks_va, M * IK2_HIDDEN_DIM, false);
        emit_gpu_copy_f32_ex(ib, k, rt->x_act_va, rt->pre_loop_blocks_va + h_m_bytes, M * IK2_HIDDEN_DIM, true);
    }
    if ((vlayer == 17u || vlayer == 29u) && rt->prev_pass_blocks_va) {
        emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va + h_m_bytes, rt->prev_pass_blocks_va, M * IK2_HIDDEN_DIM, false);
        emit_gpu_copy_f32_ex(ib, k, rt->attn_res_blocks_va + 2u * h_m_bytes, rt->prev_pass_blocks_va + h_m_bytes, M * IK2_HIDDEN_DIM, false);
        emit_gpu_copy_f32_ex(ib, k, rt->x_act_va, rt->prev_pass_blocks_va + 2u * h_m_bytes, M * IK2_HIDDEN_DIM, true);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_tree_unembed_m_ex(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint32_t M, bool use_shortlist,
                               int32_t single_row) {
    if (M == 0u || M > 512u) return -EINVAL;
    const size_t h_m_bytes = (size_t)M * (size_t)IK2_HIDDEN_DIM * sizeof(float);

    uint64_t final_in_va = rt->x_act_va;
    if (k->k_attn_res_mix_m.code_bo.bo_handle && rt->attn_res_output_q_va && rt->attn_res_blocks_va) {
        emit_attn_res_mix_m(ib, k, rt, rt->attn_res_blocks_va, rt->x_act_va,
                            rt->attn_res_output_q_va, rt->attn_res_mix_out_va,
                            4u, 1u, IK2_HIDDEN_DIM, M);
        final_in_va = rt->attn_res_mix_out_va;
        if (rt->dflash_taps_va) {
            emit_gpu_copy_f32(ib, k, final_in_va, rt->dflash_taps_va + 3ull * h_m_bytes, M * IK2_HIDDEN_DIM);
        }
    }
    if (single_row == INT32_MAX) {
        return ib->overflow ? -ENOSPC : 0;
    }

    bool can_nv_sl = (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va &&
                      k->k_nvfp4_shortlist_4row_m.code_bo.bo_handle != NULL);
    bool use_dyn_sl = ((!rt->lm_head_nvfp4 || can_nv_sl) && single_row < 0 &&
                       rt->dyn_shortlist_ids_va != 0ull && rt->dyn_shortlist_size > 0u);
    uint64_t active_sl_va = use_dyn_sl ? rt->dyn_shortlist_ids_va : rt->shortlist_ids_va;
    uint32_t out_n = use_dyn_sl
                         ? (rt->dyn_shortlist_pad >= rt->dyn_shortlist_size
                                ? rt->dyn_shortlist_pad : rt->dyn_shortlist_size)
                         : (((!rt->lm_head_nvfp4 || can_nv_sl) && use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0)
                                ? rt->shortlist_size : rt->vocab_size);
    uint32_t M_lm = M;
    uint64_t norm_in_va  = final_in_va;
    uint64_t log_dst_va  = rt->logits_out_va;
    if (single_row >= 0 && (uint32_t)single_row < M) {
        /* Write single final prompt token's logits into row 0 so logits_out doesn't need M_prefill rows */
        M_lm = 1u;
        norm_in_va += (uint64_t)(uint32_t)single_row * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
    }

    if (k->k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle) {
        emit_rmsnorm_bf16w_h128_m(ib, k, norm_in_va, rt->final_norm_va, 0ull,
                                  rt->x_norm_f16_va, 0ull, IK2_HIDDEN_DIM, M_lm, 1u);
    } else {
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, norm_in_va, rt->final_norm_va,
                             rt->x_norm_f16_va, IK2_HIDDEN_DIM, 0u, M_lm);
    }

    if (use_dyn_sl || ((!rt->lm_head_nvfp4 || can_nv_sl) && use_shortlist && rt->shortlist_ids_va && rt->shortlist_size > 0)) {
        if (can_nv_sl) {
            emit_nvfp4_shortlist_m(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                                   rt->x_norm_f16_va, log_dst_va, active_sl_va,
                                   IK2_HIDDEN_DIM, out_n, M_lm, rt->lm_head_nvfp4_gs_bits, true);
        } else if (M_lm == 1u && k->k_block_fp8_gemv_shortlist_lut.code_bo.bo_handle && (out_n % 4u) == 0u) {
            uint32_t ud_sl1[12] = {
                (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
                (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
                (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f16_va >> 32),
                (uint32_t)(log_dst_va & 0xFFFFFFFFu),           (uint32_t)(log_dst_va >> 32),
                (uint32_t)(active_sl_va & 0xFFFFFFFFu),         (uint32_t)(active_sl_va >> 32),
                IK2_HIDDEN_DIM / 128u, out_n
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_gemv_shortlist_lut, (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl1, 12);
        } else {
            uint32_t ud_sl[13] = {
                (uint32_t)(rt->lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt->lm_head_fp8_va >> 32),
                (uint32_t)(rt->lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt->lm_head_scale_va >> 32),
                (uint32_t)(rt->x_norm_f16_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_norm_f16_va >> 32),
                (uint32_t)(log_dst_va & 0xFFFFFFFFu),           (uint32_t)(log_dst_va >> 32),
                (uint32_t)(active_sl_va & 0xFFFFFFFFu),         (uint32_t)(active_sl_va >> 32),
                IK2_HIDDEN_DIM / 128u, out_n, M_lm
            };
            if (!use_dyn_sl && M_lm > 32u && k->k_block_fp8_shortlist_pk16max.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_pk16max,
                                    ((out_n + 63u) / 64u) * ((M_lm + 63u) / 64u), 1, 1, 128, 1, 1, ud_sl, 13);
            } else if (!use_dyn_sl && M_lm > 16u && k->k_block_fp8_shortlist_roof.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_roof,
                                    ((out_n + 63u) / 64u) * ((M_lm + 31u) / 32u), 1, 1, 64, 1, 1, ud_sl, 13);
            } else if (M_lm > 8u && k->k_block_fp8_shortlist_lut_tiled.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_tiled,
                                    (out_n + 3u) / 4u, 1, 1, 128, 1, 1, ud_sl, 13);
            } else if (M_lm >= 1u && M_lm <= 8u && (out_n % 4u) == 0u && k->k_block_fp8_shortlist_4row_m.code_bo.bo_handle) {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_4row_m,
                                    (out_n + 15u) / 16u, 1, 1, 128, 1, 1, ud_sl, 13);
            } else {
                pm4_dispatch_kernel_vmem(ib, &k->k_block_fp8_shortlist_lut_m, out_n, 1, 1, 32, 1, 1, ud_sl, 13);
            }
        }
    } else if (rt->lm_head_nvfp4 && rt->lm_head_nv_scale_va && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, rt->lm_head_fp8_va, rt->lm_head_nv_scale_va,
                              rt->x_norm_f16_va, log_dst_va, IK2_HIDDEN_DIM, out_n, M_lm,
                              rt->lm_head_nvfp4_gs_bits, true);
    } else {
        emit_block_fp8_m_ex(ib, k, rt->lm_head_fp8_va, rt->lm_head_scale_va,
                            rt->x_norm_f16_va, log_dst_va, IK2_HIDDEN_DIM, out_n, M_lm, true);
    }

    bool run_gpu_pen = (rt->sparse_pen_active && rt->sparse_pen_va != 0ull &&
                        k->k_apply_sparse_penalties_m.code_bo.bo_handle != NULL);
    if (rt->greedy_argmax_only && !run_gpu_pen &&
        k->k_logits_topk_stats_m.code_bo.bo_handle && rt->logits_stats_va) {
        emit_logits_topk_stats_m(ib, k, log_dst_va, rt->logits_stats_va, out_n, M_lm, 0x80000001u);
    } else {
        uint32_t ud_cap[4] = {
            (uint32_t)(log_dst_va & 0xFFFFFFFFu), (uint32_t)(log_dst_va >> 32),
            out_n * M_lm, IK2_LOGIT_CAP_BITS
        };
        const gfx_kernel_t *k_cap = k->k_aux_logit_softcap_f32.code_bo.bo_handle
                                        ? &k->k_aux_logit_softcap_f32 : &k->k_logit_softcap_f32;
        pm4_dispatch_kernel_vmem(ib, k_cap, (out_n * M_lm + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);
        if (run_gpu_pen) {
            emit_apply_sparse_penalties_m(ib, k, log_dst_va, rt->sparse_pen_va, out_n, M_lm);
        }
        uint32_t stats_k = rt->greedy_argmax_only ? 0x80000001u : 16u;
        emit_logits_topk_stats_m(ib, k, log_dst_va, rt->logits_stats_va, out_n, M_lm, stats_k);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_tree_unembed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                            const ik2_runtime_t *rt, uint32_t M, bool use_shortlist) {
    return ik2_emit_tree_unembed_m_ex(ib, k, rt, M, use_shortlist, -1);
}

int ik2_emit_kv_compact_branch(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint64_t branch_slots_va,
                               uint32_t base_seq, uint32_t n_acc, uint32_t max_vlayers) {
    if (n_acc == 0u || !k->k_kv_compact_branch_fp8.code_bo.bo_handle) return 0;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        const ik2_virt_state_t *vs = &rt->virt_state[vl];
        uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : rt->max_seq;
        uint32_t ud_kvc[11] = {
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),      (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),     (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(branch_slots_va & 0xFFFFFFFFu),     (uint32_t)(branch_slots_va >> 32),
            base_seq, kv_cap, n_acc
        };
        if (vl + 1u < max_vlayers) {
            pm4_dispatch_kernel_nobarrier(ib, &k->k_kv_compact_branch_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kvc, 11);
        } else {
            pm4_dispatch_kernel_vmem(ib, &k->k_kv_compact_branch_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kvc, 11);
        }
    }
    return ib->overflow ? -ENOSPC : 0;
}

/* Legacy single-IB 48-visit builder (kept intact for test_e2e_runtime & synthetic fallback) */
int ik2_build_decode_ib(pm4_ib_t *ib, const ik2_kernels_t *k,
                        const ik2_runtime_t *rt, uint32_t seq_pos) {
    uint32_t seq_len = seq_pos + 1u;

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        uint32_t pl = 0, pass = 0;
        ik2_virt_to_phys(vl, &pl, &pass);
        const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
        const ik2_virt_state_t *vs = &rt->virt_state[vl];

        if (pass > 0) {
            uint64_t msg_va = rt->loop_resid_va[(pass - 1u) & 1u];
            uint32_t ud_gate[9] = {
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
                (uint32_t)(rt->gate_tmp_va & 0xFFFFFFFFu), (uint32_t)(rt->gate_tmp_va >> 32),
                (uint32_t)(msg_va & 0xFFFFFFFFu),          (uint32_t)(msg_va >> 32),
                (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),    (uint32_t)(rt->x_act_va >> 32),
                IK2_HIDDEN_DIM
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_cross_pass_gate_r64,
                                (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_gate, 9);
        }

        emit_block_fp8(ib, &k->k_block_fp8_gemv,
                       lw->dense_qkv_fp8_va, lw->dense_qkv_scale_va,
                       rt->x_act_va, rt->qkv_buf_va,
                       IK2_HIDDEN_DIM, 3072u);

        if (lw->is_full_attn) {
            uint32_t res_scale_bits = 0x3F800000u;
            uint32_t kv_dim = IK2_KV_HEADS * 128u;
            uint32_t ud_conv[10] = {
                (uint32_t)(rt->qkv_buf_va & 0xFFFFFFFFu),     (uint32_t)(rt->qkv_buf_va >> 32),
                (uint32_t)(vs->conv4_state_va & 0xFFFFFFFFu), (uint32_t)(vs->conv4_state_va >> 32),
                (uint32_t)(lw->conv4_w_va & 0xFFFFFFFFu),     (uint32_t)(lw->conv4_w_va >> 32),
                (uint32_t)(rt->qkv_buf_va & 0xFFFFFFFFu),     (uint32_t)(rt->qkv_buf_va >> 32),
                kv_dim, res_scale_bits
            };
            pm4_dispatch_kernel_vmem(ib, &k->k_short_conv4_kv,
                                (kv_dim + 31u) / 32u, 1, 1, 32, 1, 1, ud_conv, 10);
        }

        uint32_t ud_attn[16] = {
            (uint32_t)(rt->qkv_buf_va & 0xFFFFFFFFu),   (uint32_t)(rt->qkv_buf_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),   (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),   (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu),  (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(rt->attn_out_va & 0xFFFFFFFFu),  (uint32_t)(rt->attn_out_va >> 32),
            (uint32_t)(rt->attn_gate_va & 0xFFFFFFFFu), (uint32_t)(rt->attn_gate_va >> 32),
            seq_len, lw->is_full_attn ? 0u : IK2_SWA_WINDOW,
            lw->sink_logit_bits, rt->max_seq
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa,
                            IK2_Q_HEADS, 1, 1, 32, 1, 1, ud_attn, 16);

        emit_block_fp8(ib, &k->k_block_fp8_gemv,
                       lw->dense_o_fp8_va, lw->dense_o_scale_va,
                       rt->attn_out_va, rt->x_act_va,
                       3072u, IK2_HIDDEN_DIM);

        uint32_t ud_router[6] = {
            (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
            (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
            (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32)
        };
        pm4_dispatch_kernel(ib, &k->k_moe_router_top8, 1, 1, 1, 32, 1, 1, ud_router, 6);

        emit_exl3_v3(ib, &k->k_exl3_mcg_gemv,
                     lw->exl3_experts_va, lw->shared_suh_va, lw->shared_svh_va, rt->gauss_lut_va,
                     rt->x_act_va, rt->ffn_gate_va,
                     IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up, rt->mcg_mult);

        emit_exl3_v3(ib, &k->k_exl3_mcg_gemv,
                     lw->exl3_experts_va, lw->shared_suh_va, lw->shared_svh_va, rt->gauss_lut_va,
                     rt->x_act_va, rt->ffn_up_va,
                     IK2_HIDDEN_DIM, IK2_EXPERT_INTER_DIM, lw->k_bits_gate_up, rt->mcg_mult);

        uint32_t ud_swi[7] = {
            (uint32_t)(rt->ffn_gate_va & 0xFFFFFFFFu),  (uint32_t)(rt->ffn_gate_va >> 32),
            (uint32_t)(rt->ffn_up_va & 0xFFFFFFFFu),    (uint32_t)(rt->ffn_up_va >> 32),
            (uint32_t)(rt->ffn_inter_va & 0xFFFFFFFFu), (uint32_t)(rt->ffn_inter_va >> 32),
            IK2_EXPERT_INTER_DIM
        };
        pm4_dispatch_kernel_vmem(ib, &k->k_swiglu_mul,
                            (IK2_EXPERT_INTER_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 7);

        emit_exl3_v3(ib, &k->k_exl3_mcg_gemv,
                     lw->exl3_experts_va, lw->shared_suh_va, lw->shared_svh_va, rt->gauss_lut_va,
                     rt->ffn_inter_va, rt->x_act_va,
                     IK2_EXPERT_INTER_DIM, IK2_HIDDEN_DIM, lw->k_bits_down, rt->mcg_mult);
    }

    if (rt->lm_head_fp8_va && rt->vocab_size > 0) {
        emit_block_fp8(ib, &k->k_block_fp8_gemv,
                       rt->lm_head_fp8_va, rt->lm_head_scale_va,
                       rt->x_act_va, rt->logits_out_va,
                       IK2_HIDDEN_DIM, rt->vocab_size);
    }

    return ib->overflow ? -ENOSPC : 0;
}

static inline bool ik2_skip_vlayer_for_passes(uint32_t loop_passes, uint32_t vl) {
    return (loop_passes >= 1u && loop_passes < 3u && vl >= (6u + 12u * loop_passes) && vl < 42u);
}

int ik2_build_retained_m1_ib(ik2_retained_m1_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                             const ik2_kernels_t *k, const ik2_runtime_t *rt,
                             uint32_t token_id, uint32_t seq_pos, uint32_t max_vlayers,
                             bool compute_logits, bool use_shortlist) {
    if (!ret || !ib_backing || !rt || !rt->attn_rel_extra_cpu) return -EINVAL;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    memset(ret, 0, sizeof(*ret));
    pm4_ib_init(&ret->ib, ib_backing, ib_cap_dw);

    /* Embed token_id and record token_id user_data[7] slot offset */
    uint32_t tid = (token_id < rt->vocab_size && rt->vocab_size > 0) ? token_id : 0u;
    uint32_t ud_emb[8] = {
        (uint32_t)(rt->embed_trellis_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_trellis_va >> 32),
        (uint32_t)(rt->embed_suh_va & 0xFFFFFFFFu),     (uint32_t)(rt->embed_suh_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),         (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM / 16u, tid
    };
    pm4_dispatch_kernel_vmem(&ret->ib, &k->k_exl3_k4_embed_lookup,
                             IK2_HIDDEN_DIM / 16u, 1, 1, 32, 1, 1, ud_emb, 8);
    ret->off_embed_tok = pm4_ib_last_user_data_dw(&ret->ib) + 7u;
    uint32_t ud_h[8] = {
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_act_va >> 32),
        (uint32_t)(rt->embed_svh_va & 0xFFFFFFFFu), (uint32_t)(rt->embed_svh_va >> 32),
        (uint32_t)(rt->x_act_va & 0xFFFFFFFFu),     (uint32_t)(rt->x_act_va >> 32),
        IK2_HIDDEN_DIM, 0u
    };
    pm4_dispatch_kernel_vmem(&ret->ib, &k->k_exl3_hadamard128_scale_f32,
                             IK2_HIDDEN_DIM / 128u, 1, 1, 32, 1, 1, ud_h, 8);
    if (rt->embed_norm_va) {
        emit_rmsnorm_bf16w(&ret->ib, &k->k_rmsnorm_bf16w_to_f16,
                           rt->x_act_va, rt->embed_norm_va, rt->x_act_va, IK2_HIDDEN_DIM, 1u);
    }

    for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
        if (ik2_skip_vlayer_for_passes(rt->loop_passes, vl)) continue;
        if (ik2_emit_layer_pre_moe_rec(&ret->ib, k, rt, vl, seq_pos, ret) != 0 ||
            ik2_emit_layer_moe_indirect(&ret->ib, k, rt, vl) != 0) {
            ret->valid = false;
            return -ENOSPC;
        }
    }
    if (compute_logits) {
        if (ik2_emit_unembed(&ret->ib, k, rt, use_shortlist) != 0) {
            ret->valid = false;
            return -ENOSPC;
        }
    }
    if (ret->ib.overflow) {
        ret->valid = false;
        return -ENOSPC;
    }
    ret->max_vlayers        = max_vlayers;
    ret->compute_logits     = compute_logits;
    ret->use_shortlist      = use_shortlist;
    ret->use_splitk_hi      = false;
    ret->turbo_topk         = rt->turbo_topk;
    ret->expert_top_p_u8    = rt->expert_top_p_u8;
    ret->loop_passes        = rt->loop_passes;
    ret->greedy_argmax_only = rt->greedy_argmax_only;
    ret->sparse_pen_active  = rt->sparse_pen_active;
    ret->valid              = true;
    return 0;
}

void ik2_patch_retained_m1_ib(ik2_retained_m1_ib_t *ret, const ik2_runtime_t *rt,
                              uint32_t token_id, uint32_t seq_pos) {
    if (!ret || !ret->valid || !rt || !rt->attn_rel_extra_cpu) return;
    uint32_t tid = (token_id < rt->vocab_size && rt->vocab_size > 0) ? token_id : 0u;
    pm4_ib_patch_u32(&ret->ib, ret->off_embed_tok, tid);

    uint32_t seq_len = seq_pos + 1u;
    uint32_t rel_len = (seq_len < 1024u) ? seq_len : 1024u;
    uint32_t rel_gy  = (rel_len + 31u) / 32u;
    for (uint32_t vl = 0u; vl < ret->max_vlayers; ++vl) {
        if (ik2_skip_vlayer_for_passes(ret->loop_passes, vl)) continue;
        pm4_ib_patch_u32(&ret->ib, ret->off_q_l2_pos[vl], seq_pos);
        if (ret->has_rel[vl]) {
            pm4_ib_patch_u32(&ret->ib, ret->off_rel_pos[vl], seq_pos);
            pm4_ib_patch_u32(&ret->ib, ret->off_rel_gy[vl],
                             ret->used_fused_rel ? ((rel_len + 127u) / 128u) : rel_gy);
        }
        uint32_t kv_cap = ret->kv_cap[vl];
        bool is_full = (ret->is_full[vl] & 1u) != 0u;
        bool used_sk = (ret->is_full[vl] & 2u) != 0u;
        uint32_t kv_pos = ret->used_fused_kv ? seq_pos : (is_full ? seq_pos : (seq_pos % kv_cap));
        pm4_ib_patch_u32(&ret->ib, ret->off_kv_pos[vl], kv_pos);
        if (ret->fused_sconv_kv_vl[vl]) {
            pm4_ib_patch_u32(&ret->ib, ret->off_kv_pos_v[vl], seq_pos);
        }

        uint32_t logical_seq_len = seq_len;
        if (is_full && logical_seq_len > kv_cap) logical_seq_len = kv_cap;
        if (used_sk) {
            uint32_t *ex_sk = (uint32_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vl * 64u);
            ex_sk[0] = logical_seq_len;
        } else {
            ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + (size_t)vl * 64u);
            ex->seq_len = logical_seq_len;
        }
    }
}

int ik2_build_retained_tree_ib(ik2_retained_tree_ib_t *ret, uint32_t *ib_backing, size_t ib_cap_dw,
                               const ik2_kernels_t *k, const ik2_runtime_t *rt,
                               const uint32_t *token_ids, uint32_t M, uint32_t seq_pos,
                               uint32_t max_vlayers, bool use_shortlist, int32_t unembed_row,
                               uint64_t tree_mask_va, uint64_t tree_depth_va,
                               uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                               uint64_t sconv_save_base_va, size_t sconv_save_vl_bytes) {
    if (!ret || !ib_backing || !rt || !rt->attn_rel_extra_cpu || M == 0u || M > 64u) return -EINVAL;
    if (k->k_l2clip_kv_append_fp8_m.code_bo.bo_handle == NULL) return -ENOSYS;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    memset(ret, 0, sizeof(*ret));
    pm4_ib_init(&ret->ib, ib_backing, ib_cap_dw);

    if (ik2_emit_tree_embed_m_rec(&ret->ib, k, rt, token_ids, M, ret) != 0) {
        ret->valid = false;
        return -ENOSPC;
    }
    for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
        if (ik2_skip_vlayer_for_passes(rt->loop_passes, vl)) continue;
        uint64_t sc_va = sconv_save_base_va ? (sconv_save_base_va + (uint64_t)vl * sconv_save_vl_bytes) : 0ull;
        if (ik2_emit_tree_pre_moe_m_rec(&ret->ib, k, rt, vl, seq_pos, M,
                                        tree_mask_va, tree_depth_va, tree_parent_va,
                                        tree_depth_cpu, sc_va, ret) != 0 ||
            ik2_emit_tree_moe_m(&ret->ib, k, rt, vl, M, tree_parent_va, sc_va) != 0) {
            ret->valid = false;
            return -ENOSPC;
        }
    }
    if (ik2_emit_tree_unembed_m_ex(&ret->ib, k, rt, M, use_shortlist, unembed_row) != 0 || ret->ib.overflow) {
        ret->valid = false;
        return -ENOSPC;
    }

    ret->M                   = M;
    ret->max_vlayers         = max_vlayers;
    ret->use_shortlist       = use_shortlist;
    ret->is_tree             = (tree_mask_va != 0ull || tree_depth_va != 0ull);
    uint32_t max_sk_m = (rt->tree_splitk_max_m >= 16u && rt->tree_splitk_max_m <= 64u)
                            ? rt->tree_splitk_max_m : 16u;
    bool has_sk_kerns = (k->k_flash_attn_swa_gqa_rel_3q_tree_splitk.code_bo.bo_handle != NULL &&
                         k->k_flash_attn_rel_merge_splitk.code_bo.bo_handle != NULL &&
                         rt->attn_partial_out_va != 0ull && rt->attn_partial_ml_va != 0ull);
    ret->tree_splitk_mode    = (has_sk_kerns && M <= max_sk_m)
                                   ? ik2_tree_splitk_mode(seq_pos, M) : 0u;
    ret->greedy_argmax_only  = rt->greedy_argmax_only;
    ret->sparse_pen_active   = rt->sparse_pen_active;
    ret->unembed_row         = unembed_row;
    ret->turbo_topk          = rt->turbo_topk;
    ret->expert_top_p_u8     = rt->expert_top_p_u8;
    ret->loop_passes         = rt->loop_passes;
    ret->tree_mask_va        = tree_mask_va;
    ret->tree_depth_va       = tree_depth_va;
    ret->tree_parent_va      = tree_parent_va;
    ret->sconv_save_base_va  = sconv_save_base_va;
    ret->sconv_save_vl_bytes = sconv_save_vl_bytes;
    ret->has_nv4_qkvg        = (k->k_nvfp4_qkvg_4desc_4row_m.code_bo.bo_handle != NULL);
    ret->valid               = true;
    return 0;
}

void ik2_patch_retained_tree_ib(ik2_retained_tree_ib_t *ret, const ik2_runtime_t *rt,
                                const uint32_t *token_ids, uint32_t seq_pos,
                                const uint16_t *tree_depth_cpu) {
    if (!ret || !ret->valid || !rt || !rt->attn_rel_extra_cpu) return;
    const uint32_t M = ret->M;
    if (ret->used_batched_embed && rt->embed_tok_ids_cpu != NULL) {
        for (uint32_t m = 0u; m < M; ++m) {
            rt->embed_tok_ids_cpu[m] = (token_ids[m] < rt->vocab_size && rt->vocab_size > 0) ? token_ids[m] : 0u;
        }
    } else {
        for (uint32_t m = 0u; m < M; ++m) {
            uint32_t tid = (token_ids[m] < rt->vocab_size && rt->vocab_size > 0) ? token_ids[m] : 0u;
            pm4_ib_patch_u32(&ret->ib, ret->off_embed_tok[m], tid);
        }
    }

    uint32_t seq_len_m = seq_pos + M;
    uint32_t rel_len   = (seq_len_m < 1024u) ? seq_len_m : 1024u;
    uint32_t rel_gy    = (rel_len + 31u) / 32u;

    for (uint32_t vl = 0u; vl < ret->max_vlayers; ++vl) {
        if (ik2_skip_vlayer_for_passes(ret->loop_passes, vl)) continue;
        if (ret->used_qkvg[vl] && rt->qkvg_desc_cpu) {
            uint32_t pl = 0u, pass = 0u;
            ik2_virt_to_phys(vl, &pl, &pass);
            const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
            bool multi_x = (ret->used_qkvg[vl] == 2u);
            populate_tree_qkvg_descs(rt, lw, vl, ret->qkvg_k_dst[vl], ret->qkvg_v_dst[vl], M, multi_x, ret->has_nv4_qkvg);
        }
        if (ret->used_sconv_dual[vl] && rt->sconv_dual_desc_cpu) {
            uint32_t pl = 0u, pass = 0u;
            ik2_virt_to_phys(vl, &pl, &pass);
            const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
            const ik2_virt_state_t *vs = &rt->virt_state[vl];
            bool is_dyn = (ret->used_sconv_dual[vl] == 2u);
            const uint64_t f16_ms    = (uint64_t)M * (uint64_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
            const uint64_t h_m_bytes = (uint64_t)M * (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
            uint64_t tm_dyn_w_k = rt->dyn_sconv_w_va;
            uint64_t tm_dyn_w_v = rt->x_rot_va + 3u * f16_ms + 2u * h_m_bytes;
            size_t doff = (size_t)rt->tree_qkvg_bank_off + (size_t)vl * 128u;
            ik2_sconv_dual_side_t *ds = (ik2_sconv_dual_side_t *)((uint8_t *)rt->sconv_dual_desc_cpu + doff);
            uint64_t sc_va = ret->sconv_save_base_va
                                 ? (ret->sconv_save_base_va + (uint64_t)vl * ret->sconv_save_vl_bytes) : 0ull;
            bool sconv_inplace = (sc_va == 0ull && ret->tree_parent_va == 0ull);
            uint64_t k_raw_va = sconv_inplace ? rt->k_buf_va : sc_va;
            uint64_t v_raw_va = sconv_inplace ? rt->v_buf_va : (sc_va + (uint64_t)M * 1024ull * sizeof(float));
            uint32_t base_f = is_dyn ? (1u | 16u) : 0u;
            ds[0].x_ptr        = k_raw_va;
            ds[0].static_w_ptr = lw->k_sconv_w_va;
            ds[0].dyn_w_ptr    = is_dyn ? tm_dyn_w_k : 0ull;
            ds[0].state_ptr    = vs->k_sconv_state_va;
            ds[0].kv_cache_ptr = vs->k_cache_va;
            ds[0].kv_scale_ptr = vs->kv_scale_va;
            ds[0].side_flags   = base_f;
            ds[0].clip_bits    = IK2_QK_CLIP_BITS;
            ds[0].tree_parent_ptr = ret->tree_parent_va;
            ds[1].x_ptr        = v_raw_va;
            ds[1].static_w_ptr = lw->v_sconv_w_va;
            ds[1].dyn_w_ptr    = is_dyn ? tm_dyn_w_v : 0ull;
            ds[1].state_ptr    = vs->v_sconv_state_va;
            ds[1].kv_cache_ptr = vs->v_cache_va;
            ds[1].kv_scale_ptr = vs->kv_scale_va;
            ds[1].side_flags   = base_f | 2u;
            ds[1].clip_bits    = 1u;
            ds[1].tree_parent_ptr = ret->tree_parent_va;
        }
        if (ret->q_l2_per_node[vl] && tree_depth_cpu) {
            for (uint32_t m = 0u; m < M; ++m) {
                pm4_ib_patch_u32(&ret->ib, ret->off_q_l2_pos[vl][m], seq_pos + (uint32_t)tree_depth_cpu[m]);
            }
        } else {
            pm4_ib_patch_u32(&ret->ib, ret->off_q_l2_pos[vl][0], seq_pos);
        }
        if (ret->has_rel[vl]) {
            if (ret->rel_per_node[vl] && tree_depth_cpu) {
                for (uint32_t m = 0u; m < M; ++m) {
                    pm4_ib_patch_u32(&ret->ib, ret->off_rel_pos[vl][m], seq_pos + (uint32_t)tree_depth_cpu[m]);
                }
            } else {
                pm4_ib_patch_u32(&ret->ib, ret->off_rel_pos[vl][0], seq_pos);
            }
            pm4_ib_patch_u32(&ret->ib, ret->off_rel_gy[vl],
                             ret->used_fused_rel ? ((rel_len + 127u) / 128u) : rel_gy);
        }
        pm4_ib_patch_u32(&ret->ib, ret->off_kv_pos[vl], seq_pos);
        if (ret->fused_sconv_kv_vl[vl]) {
            pm4_ib_patch_u32(&ret->ib, ret->off_kv_pos_v[vl], seq_pos);
        }

        size_t ex_byte_off = (size_t)rt->tree_extra_bank_off + (size_t)vl * 64u;
        ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + ex_byte_off);
        ex->sink_ptr       = rt->sink_logits_va;
        ex->seq_len        = seq_len_m;
        ex->window         = ret->is_full[vl] ? 0u : IK2_SWA_WINDOW;
        ex->max_seq        = ret->kv_cap[vl];
        ex->M              = M | 0x80000000u;
        ex->tree_mask_ptr  = ret->tree_mask_va;
        ex->tree_depth_ptr = ret->tree_depth_va;
        if (ret->tree_splitk_mode > 0u) {
            uint32_t *ex_u32 = (uint32_t *)((uint8_t *)rt->attn_rel_extra_cpu + ex_byte_off);
            ex_u32[10] = ik2_tree_splitk_splits(ret->tree_splitk_mode, ret->is_full[vl] != 0u);
        }
    }
}

/* ============================================================================
 * Wave-5 / 5.5 Shifter-780M Learning Helpers
 * ============================================================================ */
void ik2_emit_sconv4_kv_dual_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t desc_va, uint32_t seq_pos, uint32_t max_seq,
    uint32_t M, uint32_t num_kv_heads, uint32_t rt_flags, bool barrier)
{
    uint32_t ud[7] = {
        (uint32_t)(desc_va & 0xFFFFFFFFu), (uint32_t)(desc_va >> 32),
        seq_pos, max_seq, M, num_kv_heads, rt_flags
    };
    uint32_t grid_y = ((rt_flags & 8u) != 0u) ? 1u : ((M + 7u) / 8u);
    if (grid_y == 0u) grid_y = 1u;
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_kv_dual_fp8_append_m, 2u * num_kv_heads, grid_y, 1, 32, 1, 1, ud, 7);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_kv_dual_fp8_append_m, 2u * num_kv_heads, grid_y, 1, 32, 1, 1, ud, 7);
}

void ik2_emit_sconv4_dynamic_kv_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t x_va, uint64_t sw_bf16_va, uint64_t dyn_w_va, uint64_t state_va,
    uint64_t kv_cache_va, uint64_t kv_scale_va,
    uint32_t seq_pos, uint32_t max_seq, uint32_t M, uint32_t num_kv_heads,
    uint32_t flags, uint32_t clip_bits, bool barrier) {
    if (!ib || !k || M == 0u || M > 0xFFFFu || num_kv_heads == 0u || num_kv_heads > 0xFFu || max_seq == 0u) return;
    uint32_t packed = (M & 0xFFFFu) | ((num_kv_heads & 0xFFu) << 16) | ((flags & 0xFFu) << 24);
    uint32_t grid_y = (flags & 8u) ? 1u : ((M + 7u) / 8u);
    uint32_t ud[16] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),        (uint32_t)(x_va >> 32),
        (uint32_t)(sw_bf16_va & 0xFFFFFFFFu),  (uint32_t)(sw_bf16_va >> 32),
        (uint32_t)(dyn_w_va & 0xFFFFFFFFu),    (uint32_t)(dyn_w_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu),    (uint32_t)(state_va >> 32),
        (uint32_t)(kv_cache_va & 0xFFFFFFFFu), (uint32_t)(kv_cache_va >> 32),
        (uint32_t)(kv_scale_va & 0xFFFFFFFFu), (uint32_t)(kv_scale_va >> 32),
        seq_pos, max_seq, packed, clip_bits
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_dynamic_kv_fp8_append_m, num_kv_heads, grid_y, 1, 32, 1, 1, ud, 16);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_dynamic_kv_fp8_append_m, num_kv_heads, grid_y, 1, 32, 1, 1, ud, 16);
}

void ik2_emit_sconv4_static_kv_fp8_append_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t x_va, uint64_t w_bf16_va, uint64_t state_va,
    uint64_t kv_cache_va, uint64_t kv_scale_va,
    uint32_t seq_pos, uint32_t max_seq, uint32_t M, uint32_t num_kv_heads,
    uint32_t flags, uint32_t clip_bits, bool barrier) {
    if (!ib || !k || M == 0u || M > 0xFFFFu || num_kv_heads == 0u || num_kv_heads > 0xFFu || max_seq == 0u) return;
    uint32_t packed = (M & 0xFFFFu) | ((num_kv_heads & 0xFFu) << 16) | ((flags & 0xFFu) << 24);
    uint32_t grid_y = (flags & 8u) ? 1u : ((M + 7u) / 8u);
    uint32_t ud[14] = {
        (uint32_t)(x_va & 0xFFFFFFFFu),        (uint32_t)(x_va >> 32),
        (uint32_t)(w_bf16_va & 0xFFFFFFFFu),   (uint32_t)(w_bf16_va >> 32),
        (uint32_t)(state_va & 0xFFFFFFFFu),    (uint32_t)(state_va >> 32),
        (uint32_t)(kv_cache_va & 0xFFFFFFFFu), (uint32_t)(kv_cache_va >> 32),
        (uint32_t)(kv_scale_va & 0xFFFFFFFFu), (uint32_t)(kv_scale_va >> 32),
        seq_pos, max_seq, packed, clip_bits
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_kv_fp8_append_m, num_kv_heads, grid_y, 1, 32, 1, 1, ud, 14);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_static_kv_fp8_append_m, num_kv_heads, grid_y, 1, 32, 1, 1, ud, 14);
}

void ik2_emit_spec_conf_gate_cond(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t peaks_va, uint64_t cond_out_va,
    uint32_t step, float threshold, bool adaptive_enable) {
    if (!ib || !k) return;
    uint32_t thr_bits = 0u;
    memcpy(&thr_bits, &threshold, sizeof(thr_bits));
    uint32_t ud[8] = {
        (uint32_t)(peaks_va & 0xFFFFFFFFu),    (uint32_t)(peaks_va >> 32),
        (uint32_t)(cond_out_va & 0xFFFFFFFFu), (uint32_t)(cond_out_va >> 32),
        step, thr_bits, adaptive_enable ? 1u : 0u, 0u
    };
    pm4_dispatch_kernel_nobarrier(ib, &k->k_spec_conf_gate_cond, 1, 1, 1, 32, 1, 1, ud, 8);
    pm4_cs_partial_flush_gl2_wb(ib);
}

void ik2_emit_df2_selector_top16_m(
    pm4_ib_t *ib, const ik2_kernels_t *k,
    uint64_t desc_va, uint64_t out_va, uint32_t init_prev_tok,
    uint32_t m_cnt, uint32_t scan_vocab, uint32_t selector_vocab,
    uint32_t sc2_comb_bits, uint32_t flags, bool barrier) {
    if (!ib || !k || !k->k_df2_selector_top16_m.code_bo.bo_handle || m_cnt == 0u) return;
    uint32_t ud[10] = {
        (uint32_t)(desc_va & 0xFFFFFFFFu), (uint32_t)(desc_va >> 32),
        (uint32_t)(out_va & 0xFFFFFFFFu),  (uint32_t)(out_va >> 32),
        init_prev_tok, m_cnt, scan_vocab, selector_vocab, sc2_comb_bits, flags
    };
    if (barrier) pm4_dispatch_kernel_vmem(ib, &k->k_df2_selector_top16_m, 1, 1, 1, 32, 1, 1, ud, 10);
    else         pm4_dispatch_kernel_nobarrier(ib, &k->k_df2_selector_top16_m, 1, 1, 1, 32, 1, 1, ud, 10);
}

/* ============================================================================
 * Stage 3 (U17): 3-Pass Causal Staggered Loop Pipeline & B=2..3 Swarm Decode
 * ============================================================================ */
ik2_runtime_t ik2_stagger_slot_rt(const ik2_runtime_t *rt, uint32_t state_slot, uint32_t slot_cap) {
    ik2_runtime_t sub = *rt;
    if (state_slot >= IK2_STAGGER_MAX_SLOTS) state_slot = 0u;
    if (slot_cap == 0u) slot_cap = IK2_STAGGER_CHUNK_M;
    const uint64_t h_bytes = (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
    const uint64_t sc_bytes = (uint64_t)slot_cap * h_bytes;
    sub.attn_res_blocks_va  = rt->attn_res_blocks_va  + (uint64_t)state_slot * 5ull * sc_bytes;
    sub.pre_loop_blocks_va  = rt->pre_loop_blocks_va  ? (rt->pre_loop_blocks_va  + (uint64_t)state_slot * 2ull * sc_bytes) : 0ull;
    sub.prev_pass_blocks_va = rt->prev_pass_blocks_va ? (rt->prev_pass_blocks_va + (uint64_t)state_slot * 3ull * sc_bytes) : 0ull;
    sub.dflash_taps_va      = rt->dflash_taps_va      ? (rt->dflash_taps_va      + (uint64_t)state_slot * 4ull * sc_bytes) : 0ull;
    return sub;
}

int ik2_emit_staggered_layer_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                               const ik2_runtime_t *rt, uint32_t pl,
                               const ik2_stagger_slot_t *slots, uint32_t n_slots,
                               uint32_t slot_cap) {
    if (!ib || !k || !rt || !slots || n_slots == 0u || n_slots > IK2_STAGGER_MAX_SLOTS ||
        pl >= IK2_NUM_PHYS_LAYERS || !rt->attn_rel_extra_cpu) {
        return -EINVAL;
    }
    if (slot_cap == 0u) slot_cap = IK2_STAGGER_CHUNK_M;

    const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
    const size_t h_bytes = (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const uint64_t sc_bytes = (uint64_t)slot_cap * (uint64_t)h_bytes;

    uint32_t tok_off[IK2_STAGGER_MAX_SLOTS + 1u];
    uint32_t pass_s[IK2_STAGGER_MAX_SLOTS];
    const ik2_virt_state_t *vs_s[IK2_STAGGER_MAX_SLOTS];
    uint64_t arb_s[IK2_STAGGER_MAX_SLOTS];
    uint64_t pre_s[IK2_STAGGER_MAX_SLOTS];
    uint64_t prev_s[IK2_STAGGER_MAX_SLOTS];
    uint64_t df_s[IK2_STAGGER_MAX_SLOTS];
    uint64_t x_s[IK2_STAGGER_MAX_SLOTS];
    size_t   hm_s[IK2_STAGGER_MAX_SLOTS];

    tok_off[0] = 0u;
    bool any_pass_gt0 = false;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (slots[i].M == 0u || slots[i].M > slot_cap ||
            slots[i].state_slot >= IK2_STAGGER_MAX_SLOTS ||
            slots[i].vlayer >= IK2_NUM_VIRT_LAYERS) {
            return -EINVAL;
        }
        uint32_t pl_chk = 0u, ps = 0u;
        ik2_virt_to_phys(slots[i].vlayer, &pl_chk, &ps);
        if (pl_chk != pl) return -EINVAL;
        pass_s[i] = ps;
        if (ps > 0u) any_pass_gt0 = true;
        vs_s[i] = slots[i].vs_override ? slots[i].vs_override : &rt->virt_state[slots[i].vlayer];
        uint32_t ss = slots[i].state_slot;
        arb_s[i]  = rt->attn_res_blocks_va  + (uint64_t)ss * 5ull * sc_bytes;
        pre_s[i]  = rt->pre_loop_blocks_va  ? (rt->pre_loop_blocks_va  + (uint64_t)ss * 2ull * sc_bytes) : 0ull;
        prev_s[i] = rt->prev_pass_blocks_va ? (rt->prev_pass_blocks_va + (uint64_t)ss * 3ull * sc_bytes) : 0ull;
        df_s[i]   = rt->dflash_taps_va      ? (rt->dflash_taps_va      + (uint64_t)ss * 4ull * sc_bytes) : 0ull;
        x_s[i]    = rt->x_act_va + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
        hm_s[i]   = (size_t)slots[i].M * h_bytes;
        tok_off[i + 1u] = tok_off[i] + slots[i].M;
    }
    const uint32_t M_tot = tok_off[n_slots];
    if (M_tot == 0u || M_tot > 512u) return -EINVAL;
    const size_t h_tot_bytes = (size_t)M_tot * h_bytes;

    const uint32_t B_pre  = (pl == 0u) ? 0u : ((pl - 1u) / 6u + 1u);
    const uint32_t B_post = pl / 6u + 1u;

    /* Phase 0: Loop pass start (pl == 6) — restore pre_loop_blocks for P2/P3 & stage P1 x_act */
    if (pl == IK2_LOOP_START && rt->pre_loop_blocks_va) {
        bool did_copy = false;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            if (pass_s[i] > 0u) {
                emit_gpu_copy_f32_ex(ib, k, pre_s[i], arb_s[i], slots[i].M * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, pre_s[i] + hm_s[i], x_s[i], slots[i].M * IK2_HIDDEN_DIM, false);
                did_copy = true;
            } else if (slots[i].vs_override == NULL) {
                /* Staggered prefill P1 slot: restore x_act saved at end of Entry (vl == 5) */
                emit_gpu_copy_f32_ex(ib, k, pre_s[i] + hm_s[i], x_s[i], slots[i].M * IK2_HIDDEN_DIM, false);
                did_copy = true;
            }
        }
        if (did_copy) pm4_cs_partial_flush_vmem(ib);
    }

    /* Phase 1: Per-slot Pre-Attention AttnRes + DFlash2 taps + Cross-Pass MessageGate -> contiguous h_q/h_k/h_v */
    const bool all_shared_kv = (!lw->is_full_attn && !any_pass_gt0);
    const uint64_t h_q_all = rt->attn_res_mix_out_va;
    const uint64_t h_k_all = all_shared_kv ? h_q_all : (rt->attn_res_mix_out_va + (uint64_t)h_tot_bytes);
    const uint64_t h_v_all = all_shared_kv ? h_q_all : (rt->attn_res_mix_out_va + 2ull * (uint64_t)h_tot_bytes);

    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint64_t hq_i = h_q_all + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
        const uint64_t hk_i = h_k_all + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
        const uint64_t hv_i = h_v_all + (uint64_t)tok_off[i] * (uint64_t)h_bytes;

        if (pl >= 1u && rt->attn_res_attn_q_va[pl - 1u]) {
            if (lw->is_full_attn) {
                if (n_slots == 1u) {
                    emit_attn_res_mix_m(ib, k, rt, arb_s[i], x_s[i],
                                        rt->attn_res_attn_q_va[pl - 1u], h_q_all,
                                        B_pre, 3u, IK2_HIDDEN_DIM, Mi);
                } else {
                    /* q_buf_va is dead during Phase 1 and >= 3*slot_cap*2304*4 bytes */
                    emit_attn_res_mix_m(ib, k, rt, arb_s[i], x_s[i],
                                        rt->attn_res_attn_q_va[pl - 1u], rt->q_buf_va,
                                        B_pre, 3u, IK2_HIDDEN_DIM, Mi);
                    emit_gpu_copy_f32_ex(ib, k, rt->q_buf_va,               hq_i, Mi * IK2_HIDDEN_DIM, false);
                    emit_gpu_copy_f32_ex(ib, k, rt->q_buf_va + hm_s[i],     hk_i, Mi * IK2_HIDDEN_DIM, false);
                    emit_gpu_copy_f32_ex(ib, k, rt->q_buf_va + 2u * hm_s[i], hv_i, Mi * IK2_HIDDEN_DIM, true);
                }
            } else {
                emit_attn_res_mix_m(ib, k, rt, arb_s[i], x_s[i],
                                    rt->attn_res_attn_q_va[pl - 1u], hq_i,
                                    B_pre, 1u, IK2_HIDDEN_DIM, Mi);
                if (!all_shared_kv) {
                    emit_gpu_copy_f32_ex(ib, k, hq_i, hk_i, Mi * IK2_HIDDEN_DIM, false);
                    emit_gpu_copy_f32_ex(ib, k, hq_i, hv_i, Mi * IK2_HIDDEN_DIM, true);
                }
            }
        } else {
            emit_gpu_copy_f32_ex(ib, k, x_s[i], hq_i, Mi * IK2_HIDDEN_DIM, all_shared_kv);
            if (!all_shared_kv) {
                emit_gpu_copy_f32_ex(ib, k, x_s[i], hk_i, Mi * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, x_s[i], hv_i, Mi * IK2_HIDDEN_DIM, true);
            }
        }

        if (df_s[i]) {
            uint32_t vl_i = slots[i].vlayer;
            int tap = (vl_i == 5u) ? 0 : ((vl_i == 23u) ? 1 : ((vl_i == 41u) ? 2 : -1));
            if (tap >= 0) {
                emit_gpu_copy_f32(ib, k, hq_i, df_s[i] + (uint64_t)tap * (uint64_t)hm_s[i], Mi * IK2_HIDDEN_DIM);
            }
        }

        if (pass_s[i] > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
            prev_s[i] && rt->cross_pass_q_va && lw->ctrl_down_va[0]) {
            uint32_t ci = pl - IK2_LOOP_START;
            uint64_t prev_partial_va = prev_s[i] + 2u * hm_s[i];
            emit_attn_res_mix_m(ib, k, rt, prev_s[i], prev_partial_va,
                                rt->cross_pass_q_va + (uint64_t)(2u * ci) * (uint64_t)h_bytes,
                                rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, Mi);
            emit_message_gate_r64_m(ib, k, rt, hq_i, rt->ctrl_tmp_va,
                                    lw->ctrl_down_va[0], lw->ctrl_forget_va[0], lw->ctrl_gain_va[0],
                                    hq_i, IK2_HIDDEN_DIM, Mi);
            if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[1]) {
                emit_attn_res_mix_m(ib, k, rt, prev_s[i], prev_partial_va,
                                    rt->cross_pass_kv_q_va + (uint64_t)(2u * ci) * (uint64_t)h_bytes,
                                    rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, Mi);
                emit_message_gate_r64_m(ib, k, rt, hk_i, rt->ctrl_tmp_va,
                                        lw->ctrl_down_va[1], lw->ctrl_forget_va[1], lw->ctrl_gain_va[1],
                                        hk_i, IK2_HIDDEN_DIM, Mi);
            }
            if (rt->cross_pass_kv_q_va && lw->ctrl_down_va[2]) {
                emit_attn_res_mix_m(ib, k, rt, prev_s[i], prev_partial_va,
                                    rt->cross_pass_kv_q_va + (uint64_t)(2u * ci + 1u) * (uint64_t)h_bytes,
                                    rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, Mi);
                emit_message_gate_r64_m(ib, k, rt, hv_i, rt->ctrl_tmp_va,
                                        lw->ctrl_down_va[2], lw->ctrl_forget_va[2], lw->ctrl_gain_va[2],
                                        hv_i, IK2_HIDDEN_DIM, Mi);
            }
        }
    }

    /* Phase 2: Batched Input RMSNorm + 1x Physical Dense Projections (Q/Gate/R/Sink/K/V) over M_tot */
    const uint64_t q_norm_va = lw->is_full_attn ? lw->q_input_norm_va : lw->attn_norm_va;
    const uint64_t k_norm_va = lw->is_full_attn ? lw->k_input_norm_va : lw->attn_norm_va;
    const uint64_t v_norm_va = lw->is_full_attn ? lw->v_input_norm_va : lw->attn_norm_va;
    const bool has_k_dyn  = (lw->is_full_attn && lw->k_sconv_proj_va && lw->k_sconv_w_va);
    const bool has_v_dyn  = (lw->is_full_attn && lw->v_sconv_proj_va && lw->v_sconv_w_va);
    const bool has_kv_loc = (!lw->is_full_attn && lw->k_sconv_w_va && lw->v_sconv_w_va);
    const bool has_dual_sconv = (rt->sconv_dual_desc_cpu != NULL && rt->sconv_dual_desc_va != 0ull &&
                                 k->k_sconv4_kv_dual_fp8_append_m.code_bo.bo_handle != NULL);
    const bool fuse_stat_kv = (rt->fused_sconv_kv && has_kv_loc &&
                               (has_dual_sconv || k->k_sconv4_static_kv_fp8_append_m.code_bo.bo_handle != NULL));

    emit_rmsnorm_bf16w_dual_m(ib, k, h_q_all, q_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M_tot);
    if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, lw->wq_fp8_va, lw->wq_nv_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, M_tot, lw->qkvg_nv_gs_bits, false);
        emit_nvfp4_dense_m_gs(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_nv_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, M_tot, lw->qkvg_nv_gs_bits, false);
    } else {
        emit_block_fp8_m_ex_dp4a(ib, k, lw->wq_fp8_va, lw->wq_scale_va, rt->x_norm_f16_va, rt->q_buf_va, IK2_HIDDEN_DIM, 3072u, M_tot, rt->prefill_dp4a, false);
        emit_block_fp8_m_ex_dp4a(ib, k, lw->gate_attn_fp8_va, lw->gate_attn_scale_va, rt->x_norm_f16_va, rt->attn_gate_va, IK2_HIDDEN_DIM, 3072u, M_tot, rt->prefill_dp4a, false);
    }
    if (lw->wr_fp8_va) {
        if (lw->wr_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
            emit_nvfp4_dense_m_gs(ib, k, lw->wr_fp8_va, lw->wr_nv_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M_tot, lw->wr_nv_gs_bits, false);
        } else {
            emit_block_fp8_m_ex_dp4a(ib, k, lw->wr_fp8_va, lw->wr_scale_va, rt->x_norm_f16_va, rt->rel_q_buf_va, IK2_HIDDEN_DIM, 384u, M_tot, rt->prefill_dp4a, false);
        }
    }
    if (lw->attn_sink_proj_va) {
        emit_bf16_gemm_m_ex(ib, k, lw->attn_sink_proj_va, rt->x_norm_f32_va, 0ull, rt->sink_logits_va,
                            IK2_HIDDEN_DIM, IK2_Q_HEADS, 0u, M_tot, false);
    }
    if (!all_shared_kv) {
        pm4_cs_partial_flush_and_acquire(ib);
        emit_rmsnorm_bf16w_dual_m(ib, k, h_k_all, k_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M_tot);
    }
    if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, lw->wk_fp8_va, lw->wk_nv_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, M_tot, lw->qkvg_nv_gs_bits, !all_shared_kv || has_k_dyn);
    } else {
        emit_block_fp8_m_ex_dp4a(ib, k, lw->wk_fp8_va, lw->wk_scale_va, rt->x_norm_f16_va, rt->k_buf_va, IK2_HIDDEN_DIM, 1024u, M_tot, rt->prefill_dp4a, !all_shared_kv || has_k_dyn);
    }
    if (has_k_dyn) {
        emit_bf16_gemm_m_ex(ib, k, lw->k_sconv_proj_va, rt->x_norm_f32_va, 0ull, rt->dyn_sconv_w_va,
                            IK2_HIDDEN_DIM, 32u, 0u, M_tot, true);
        for (uint32_t i = 0u; i < n_slots; ++i) {
            uint64_t kb_i = rt->k_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
            uint64_t dw_i = rt->dyn_sconv_w_va + (uint64_t)tok_off[i] * 32ull * sizeof(float);
            emit_sconv4_dynamic_kv_m_ex(ib, k, kb_i, lw->k_sconv_w_va, dw_i,
                                        vs_s[i]->k_sconv_state_va, kb_i, 1024u, slots[i].M, (i + 1u == n_slots));
        }
    }
    if (!all_shared_kv) {
        emit_rmsnorm_bf16w_dual_m(ib, k, h_v_all, v_norm_va, rt->x_norm_f32_va, rt->x_norm_f16_va, IK2_HIDDEN_DIM, M_tot);
    }
    if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_ex(ib, k, lw->wv_fp8_va, lw->wv_nv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, M_tot, true);
    } else {
        emit_block_fp8_m_ex_dp4a(ib, k, lw->wv_fp8_va, lw->wv_scale_va, rt->x_norm_f16_va, rt->v_buf_va, IK2_HIDDEN_DIM, 1024u, M_tot, rt->prefill_dp4a, true);
    }
    if (has_v_dyn) {
        emit_bf16_gemm_m_ex(ib, k, lw->v_sconv_proj_va, rt->x_norm_f32_va, 0ull, rt->dyn_sconv_w_va,
                            IK2_HIDDEN_DIM, 32u, 0u, M_tot, true);
        for (uint32_t i = 0u; i < n_slots; ++i) {
            uint64_t vb_i = rt->v_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
            uint64_t dw_i = rt->dyn_sconv_w_va + (uint64_t)tok_off[i] * 32ull * sizeof(float);
            emit_sconv4_dynamic_kv_m_ex(ib, k, vb_i, lw->v_sconv_w_va, dw_i,
                                        vs_s[i]->v_sconv_state_va, vb_i, 1024u, slots[i].M, (i + 1u == n_slots));
        }
    }
    if (has_kv_loc && !fuse_stat_kv) {
        for (uint32_t i = 0u; i < n_slots; ++i) {
            uint64_t kb_i = rt->k_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
            uint64_t vb_i = rt->v_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
            emit_sconv4_static_m_ex(ib, k, kb_i, lw->k_sconv_w_va, vs_s[i]->k_sconv_state_va, kb_i, 1024u, slots[i].M, false);
            emit_sconv4_static_m_ex(ib, k, vb_i, lw->v_sconv_w_va, vs_s[i]->v_sconv_state_va, vb_i, 1024u, slots[i].M, (i + 1u == n_slots));
        }
    }

    /* Phase 3+4: Per-slot L2Clip, RelBias, FP8 KV Append, and Causal FlashAttention */
    const uint32_t full_flag = lw->is_full_attn ? 4u : 0u;
    const bool has_rel = (lw->wr_fp8_va != 0 && lw->rel_logits_proj_va != 0);
    const bool use_fused_kv = (!fuse_stat_kv && k->k_l2clip_kv_append_fp8_m.code_bo.bo_handle != NULL);

    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint32_t pos_i = slots[i].seq_pos;
        const uint64_t qb_i = rt->q_buf_va + (uint64_t)tok_off[i] * 3072ull * sizeof(float);
        const uint64_t kb_i = rt->k_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
        const uint64_t vb_i = rt->v_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
        const uint64_t rq_i = rt->rel_q_buf_va + (uint64_t)tok_off[i] * 384ull * sizeof(float);
        const uint64_t rb_i = rt->rel_bias_buf_va + (uint64_t)tok_off[i] * (uint64_t)IK2_Q_HEADS * 1024ull * sizeof(float);

        emit_l2_clip_logscale_m_ex(ib, k, qb_i, lw->q_l2_clip_scale_va, qb_i,
                                   128u, IK2_Q_HEADS, IK2_QK_CLIP_BITS, pos_i, Mi,
                                   (lw->q_l2_clip_scale_va ? 1u : 0u) | full_flag, false);
        if (!use_fused_kv && !fuse_stat_kv) {
            emit_l2_clip_logscale_m_ex(ib, k, kb_i, 0ull, kb_i,
                                       128u, IK2_KV_HEADS, IK2_QK_CLIP_BITS, pos_i, Mi, 0u, false);
            emit_l2_clip_logscale_m_ex(ib, k, vb_i, 0ull, vb_i,
                                       128u, IK2_KV_HEADS, 0u, pos_i, Mi, 2u, false);
        }
        if (has_rel) {
            uint32_t seq_len_m = pos_i + Mi;
            uint32_t rel_len = (seq_len_m < 1024u) ? seq_len_m : 1024u;
            if (k->k_l2clip_rel_bias_proj_m.code_bo.bo_handle) {
                uint32_t ud_rb[14] = {
                    (uint32_t)(rq_i & 0xFFFFFFFFu),                     (uint32_t)(rq_i >> 32),
                    (uint32_t)(lw->rel_l2_clip_scale_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_l2_clip_scale_va >> 32),
                    (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu),   (uint32_t)(lw->rel_logits_proj_va >> 32),
                    (uint32_t)(rb_i & 0xFFFFFFFFu),                     (uint32_t)(rb_i >> 32),
                    Mi, 1024u, pos_i, (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag,
                    0u, 0u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_l2clip_rel_bias_proj_m,
                                              (IK2_Q_HEADS * Mi + 31u) / 32u, (rel_len + 127u) / 128u, 1, 128, 1, 1, ud_rb, 14);
            } else {
                emit_l2_clip_logscale_m(ib, k, rq_i, lw->rel_l2_clip_scale_va, rq_i,
                                        16u, IK2_Q_HEADS, IK2_REL_CLIP_BITS, pos_i, Mi,
                                        (lw->rel_l2_clip_scale_va ? 1u : 0u) | full_flag);
                uint32_t ud_rb[8] = {
                    (uint32_t)(rq_i & 0xFFFFFFFFu),                   (uint32_t)(rq_i >> 32),
                    (uint32_t)(lw->rel_logits_proj_va & 0xFFFFFFFFu), (uint32_t)(lw->rel_logits_proj_va >> 32),
                    (uint32_t)(rb_i & 0xFFFFFFFFu),                   (uint32_t)(rb_i >> 32),
                    Mi, 1024u
                };
                pm4_dispatch_kernel_nobarrier(ib, &k->k_rel_bias_proj_m, IK2_Q_HEADS * Mi, (rel_len + 31u) / 32u, 1, 32, 1, 1, ud_rb, 8);
            }
        }
    }

    /* KV Append for each slot */
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint32_t pos_i = slots[i].seq_pos;
        const uint32_t vl_i = slots[i].vlayer;
        const uint32_t kv_cap = vs_s[i]->kv_cap ? vs_s[i]->kv_cap : rt->max_seq;
        const uint64_t kb_i = rt->k_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
        const uint64_t vb_i = rt->v_buf_va + (uint64_t)tok_off[i] * 1024ull * sizeof(float);
        const bool is_last_slot = (i + 1u == n_slots);

        if (fuse_stat_kv && has_dual_sconv) {
            size_t doff = slots[i].vs_override
                              ? (((size_t)(1u + i) * IK2_NUM_VIRT_LAYERS + (size_t)vl_i) * 128u)
                              : ((size_t)rt->tree_qkvg_bank_off + (size_t)vl_i * 128u);
            ik2_sconv_dual_side_t *ds = (ik2_sconv_dual_side_t *)((uint8_t *)rt->sconv_dual_desc_cpu + doff);
            uint32_t ro_flag = (Mi > 8u) ? 4u : 0u;
            ds[0].x_ptr           = kb_i;
            ds[0].static_w_ptr    = lw->k_sconv_w_va;
            ds[0].dyn_w_ptr       = 0ull;
            ds[0].state_ptr       = vs_s[i]->k_sconv_state_va;
            ds[0].kv_cache_ptr    = vs_s[i]->k_cache_va;
            ds[0].kv_scale_ptr    = vs_s[i]->kv_scale_va;
            ds[0].side_flags      = 0u;
            ds[0].clip_bits       = IK2_QK_CLIP_BITS;
            ds[0].tree_parent_ptr = 0ull;
            ds[1].x_ptr           = vb_i;
            ds[1].static_w_ptr    = lw->v_sconv_w_va;
            ds[1].dyn_w_ptr       = 0ull;
            ds[1].state_ptr       = vs_s[i]->v_sconv_state_va;
            ds[1].kv_cache_ptr    = vs_s[i]->v_cache_va;
            ds[1].kv_scale_ptr    = vs_s[i]->kv_scale_va;
            ds[1].side_flags      = 2u;
            ds[1].clip_bits       = 1u;
            ds[1].tree_parent_ptr = 0ull;
            uint64_t d_va = rt->sconv_dual_desc_va + (uint64_t)doff;
            ik2_emit_sconv4_kv_dual_fp8_append_m(ib, k, d_va, pos_i, kv_cap, Mi, IK2_KV_HEADS, ro_flag, (Mi > 8u) || is_last_slot);
            if (Mi > 8u) {
                ik2_emit_sconv4_kv_dual_fp8_append_m(ib, k, d_va, pos_i, kv_cap, Mi, IK2_KV_HEADS, 8u, is_last_slot);
            }
        } else if (fuse_stat_kv) {
            uint32_t ro_flag = (Mi > 8u) ? 4u : 0u;
            ik2_emit_sconv4_static_kv_fp8_append_m(ib, k, kb_i, lw->k_sconv_w_va, vs_s[i]->k_sconv_state_va,
                                                   vs_s[i]->k_cache_va, vs_s[i]->kv_scale_va,
                                                   pos_i, kv_cap, Mi, IK2_KV_HEADS, ro_flag, IK2_QK_CLIP_BITS, false);
            ik2_emit_sconv4_static_kv_fp8_append_m(ib, k, vb_i, lw->v_sconv_w_va, vs_s[i]->v_sconv_state_va,
                                                   vs_s[i]->v_cache_va, vs_s[i]->kv_scale_va,
                                                   pos_i, kv_cap, Mi, IK2_KV_HEADS, 2u | ro_flag, 1u, (Mi > 8u) || is_last_slot);
            if (Mi > 8u) {
                ik2_emit_sconv4_static_kv_fp8_append_m(ib, k, kb_i, lw->k_sconv_w_va, vs_s[i]->k_sconv_state_va,
                                                       vs_s[i]->k_cache_va, vs_s[i]->kv_scale_va,
                                                       pos_i, kv_cap, Mi, IK2_KV_HEADS, 8u, 0u, false);
                ik2_emit_sconv4_static_kv_fp8_append_m(ib, k, vb_i, lw->v_sconv_w_va, vs_s[i]->v_sconv_state_va,
                                                       vs_s[i]->v_cache_va, vs_s[i]->kv_scale_va,
                                                       pos_i, kv_cap, Mi, IK2_KV_HEADS, 8u, 0u, is_last_slot);
            }
        } else if (use_fused_kv) {
            uint32_t ud_fkv[15] = {
                (uint32_t)(kb_i & 0xFFFFFFFFu),               (uint32_t)(kb_i >> 32),
                (uint32_t)(vb_i & 0xFFFFFFFFu),               (uint32_t)(vb_i >> 32),
                (uint32_t)(vs_s[i]->k_cache_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->k_cache_va >> 32),
                (uint32_t)(vs_s[i]->v_cache_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->v_cache_va >> 32),
                (uint32_t)(vs_s[i]->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->kv_scale_va >> 32),
                pos_i, kv_cap, IK2_KV_HEADS, IK2_QK_CLIP_BITS,
                (lw->is_full_attn ? 1u : 0u) | 2u
            };
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_l2clip_kv_append_fp8_m, IK2_KV_HEADS, Mi, 1, 32, 1, 1, ud_fkv, 15);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_l2clip_kv_append_fp8_m, IK2_KV_HEADS, Mi, 1, 32, 1, 1, ud_fkv, 15);
        } else {
            if (i == 0u) pm4_cs_partial_flush_vmem(ib);
            for (uint32_t m = 0u; m < Mi; ++m) {
                uint32_t p_m = lw->is_full_attn ? (pos_i + m) : ((pos_i + m) % kv_cap);
                uint64_t k_m = kb_i + (uint64_t)m * 1024ull * sizeof(float);
                uint64_t v_m = vb_i + (uint64_t)m * 1024ull * sizeof(float);
                uint32_t ud_kv[13] = {
                    (uint32_t)(k_m & 0xFFFFFFFFu),                 (uint32_t)(k_m >> 32),
                    (uint32_t)(v_m & 0xFFFFFFFFu),                 (uint32_t)(v_m >> 32),
                    (uint32_t)(vs_s[i]->k_cache_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->k_cache_va >> 32),
                    (uint32_t)(vs_s[i]->v_cache_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->v_cache_va >> 32),
                    (uint32_t)(vs_s[i]->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->kv_scale_va >> 32),
                    p_m, kv_cap, IK2_KV_HEADS
                };
                if (is_last_slot && m + 1u == Mi) pm4_dispatch_kernel_vmem(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
                else                              pm4_dispatch_kernel_nobarrier(ib, &k->k_kv_cache_append_fp8, IK2_KV_HEADS, 1, 1, 32, 1, 1, ud_kv, 13);
            }
        }
    }

    /* Causal FlashAttention for each slot (disjoint outputs -> overlap across slots!) */
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint32_t pos_i = slots[i].seq_pos;
        const uint32_t vl_i = slots[i].vlayer;
        const uint32_t kv_cap = vs_s[i]->kv_cap ? vs_s[i]->kv_cap : rt->max_seq;
        const bool is_last_slot = (i + 1u == n_slots);

        size_t ex_byte_off = slots[i].vs_override
                                 ? (((size_t)(1u + i) * IK2_NUM_VIRT_LAYERS + (size_t)vl_i) * 64u)
                                 : ((size_t)rt->tree_extra_bank_off + (size_t)vl_i * 64u);
        ik2_attn_rel_extra_t *ex = (ik2_attn_rel_extra_t *)((uint8_t *)rt->attn_rel_extra_cpu + ex_byte_off);
        ex->sink_ptr       = rt->sink_logits_va + (uint64_t)tok_off[i] * (uint64_t)IK2_Q_HEADS * sizeof(float);
        ex->seq_len        = pos_i + Mi;
        ex->window         = lw->is_full_attn ? 0u : IK2_SWA_WINDOW;
        ex->max_seq        = kv_cap;
        ex->M              = Mi | 0x80000000u;
        ex->tree_mask_ptr  = 0ull;
        ex->tree_depth_ptr = 0ull;
        uint64_t ex_va = rt->attn_rel_extra_va + (uint64_t)ex_byte_off;
        uint64_t qb_i  = rt->q_buf_va + (uint64_t)tok_off[i] * 3072ull * sizeof(float);
        uint64_t rb_i  = has_rel ? (rt->rel_bias_buf_va + (uint64_t)tok_off[i] * (uint64_t)IK2_Q_HEADS * 1024ull * sizeof(float)) : 0ull;
        uint64_t ag_i  = rt->attn_gate_va + (uint64_t)tok_off[i] * 3072ull * sizeof(float);
        uint64_t ao_i  = rt->attn_out_f16_va + (uint64_t)tok_off[i] * 3072ull * sizeof(uint16_t);
        uint32_t ud_ar[16] = {
            (uint32_t)(qb_i & 0xFFFFFFFFu),                 (uint32_t)(qb_i >> 32),
            (uint32_t)(vs_s[i]->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs_s[i]->k_cache_va >> 32),
            (uint32_t)(vs_s[i]->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs_s[i]->v_cache_va >> 32),
            (uint32_t)(vs_s[i]->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->kv_scale_va >> 32),
            (uint32_t)(rb_i & 0xFFFFFFFFu),                 (uint32_t)(rb_i >> 32),
            (uint32_t)(ag_i & 0xFFFFFFFFu),                 (uint32_t)(ag_i >> 32),
            (uint32_t)(ao_i & 0xFFFFFFFFu),                 (uint32_t)(ao_i >> 32),
            (uint32_t)(ex_va & 0xFFFFFFFFu),                (uint32_t)(ex_va >> 32)
        };
        if (Mi >= 4u && k->k_flash_attn_swa_gqa_rel_3q_prefill.code_bo.bo_handle) {
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q_prefill, IK2_KV_HEADS, (Mi + 7u) / 8u, 1, 192, 1, 1, ud_ar, 16);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_flash_attn_swa_gqa_rel_3q_prefill, IK2_KV_HEADS, (Mi + 7u) / 8u, 1, 192, 1, 1, ud_ar, 16);
        } else if (k->k_flash_attn_swa_gqa_rel_3q.code_bo.bo_handle) {
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel_3q, IK2_KV_HEADS, Mi, 1, 32, 1, 1, ud_ar, 16);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_flash_attn_swa_gqa_rel_3q, IK2_KV_HEADS, Mi, 1, 32, 1, 1, ud_ar, 16);
        } else {
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_flash_attn_swa_gqa_rel, IK2_Q_HEADS, Mi, 1, 32, 1, 1, ud_ar, 16);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_flash_attn_swa_gqa_rel, IK2_Q_HEADS, Mi, 1, 32, 1, 1, ud_ar, 16);
        }
    }

    /* Phase 5: Batched wo (1x weight read over M_tot) + per-slot attn_sconv + AttnRes push / residual add */
    if (lw->dense_nvfp4 && k->k_nvfp4_gemm_m.code_bo.bo_handle) {
        emit_nvfp4_dense_m_gs(ib, k, lw->dense_o_fp8_va, lw->dense_o_nv_scale_va,
                              rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM, M_tot,
                              lw->dense_o_nv_gs_bits, true);
    } else {
        emit_block_fp8_m_ex_dp4a(ib, k, lw->dense_o_fp8_va, lw->dense_o_scale_va,
                                 rt->attn_out_f16_va, rt->proj_tmp_va, 3072u, IK2_HIDDEN_DIM, M_tot, rt->prefill_dp4a, true);
    }
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint64_t proj_i = rt->proj_tmp_va + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
        const bool is_last_slot = (i + 1u == n_slots);
        if ((pl % 6u) == 0u) {
            if (lw->attn_sconv_w_va) {
                emit_sconv4_static_m(ib, k, proj_i, lw->attn_sconv_w_va,
                                     vs_s[i]->attn_sconv_state_va, proj_i, IK2_HIDDEN_DIM, Mi);
            }
            emit_gpu_copy_f32_ex(ib, k, x_s[i], arb_s[i] + (uint64_t)B_pre * (uint64_t)hm_s[i], Mi * IK2_HIDDEN_DIM, true);
            emit_gpu_copy_f32_ex(ib, k, proj_i, x_s[i], Mi * IK2_HIDDEN_DIM, is_last_slot);
        } else if (lw->attn_sconv_w_va && k->k_sconv4_static_res_m.code_bo.bo_handle) {
            uint32_t ud_sr[10] = {
                (uint32_t)(proj_i & 0xFFFFFFFFu),                      (uint32_t)(proj_i >> 32),
                (uint32_t)(lw->attn_sconv_w_va & 0xFFFFFFFFu),         (uint32_t)(lw->attn_sconv_w_va >> 32),
                (uint32_t)(vs_s[i]->attn_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->attn_sconv_state_va >> 32),
                (uint32_t)(x_s[i] & 0xFFFFFFFFu),                      (uint32_t)(x_s[i] >> 32),
                IK2_HIDDEN_DIM, Mi
            };
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
        } else {
            if (lw->attn_sconv_w_va) {
                emit_sconv4_static_m(ib, k, proj_i, lw->attn_sconv_w_va,
                                     vs_s[i]->attn_sconv_state_va, proj_i, IK2_HIDDEN_DIM, Mi);
            }
            uint32_t ud_res[8] = {
                (uint32_t)(x_s[i] & 0xFFFFFFFFu), (uint32_t)(x_s[i] >> 32),
                (uint32_t)(proj_i & 0xFFFFFFFFu), (uint32_t)(proj_i >> 32),
                (uint32_t)(x_s[i] & 0xFFFFFFFFu), (uint32_t)(x_s[i] >> 32),
                Mi * IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
            };
            if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (Mi * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
            else              pm4_dispatch_kernel_nobarrier(ib, &k->k_residual_add_f32, (Mi * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
        }
    }

    /* Phase 6: Per-slot Pre-MLP AttnRes + Cross-Pass MessageGate -> contiguous h_mlp_all */
    const uint64_t h_mlp_all = rt->attn_res_mix_out_va;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        const uint32_t Mi = slots[i].M;
        const uint64_t h_mlp_i = h_mlp_all + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
        if (rt->attn_res_mlp_q_va[pl]) {
            emit_attn_res_mix_m(ib, k, rt, arb_s[i], x_s[i],
                                rt->attn_res_mlp_q_va[pl], h_mlp_i,
                                B_post, 1u, IK2_HIDDEN_DIM, Mi);
        } else {
            emit_gpu_copy_f32(ib, k, x_s[i], h_mlp_i, Mi * IK2_HIDDEN_DIM);
        }
        if (pass_s[i] > 0u && pl >= IK2_LOOP_START && pl <= IK2_LOOP_END &&
            prev_s[i] && rt->cross_pass_q_va && lw->ctrl_down_va[3]) {
            uint32_t ci = pl - IK2_LOOP_START;
            uint64_t prev_partial_va = prev_s[i] + 2u * hm_s[i];
            emit_attn_res_mix_m(ib, k, rt, prev_s[i], prev_partial_va,
                                rt->cross_pass_q_va + (uint64_t)(2u * ci + 1u) * (uint64_t)h_bytes,
                                rt->ctrl_tmp_va, 2u, 1u, IK2_HIDDEN_DIM, Mi);
            emit_message_gate_r64_m(ib, k, rt, h_mlp_i, rt->ctrl_tmp_va,
                                    lw->ctrl_down_va[3], lw->ctrl_forget_va[3], lw->ctrl_gain_va[3],
                                    h_mlp_i, IK2_HIDDEN_DIM, Mi);
        }
    }

    /* Phase 7: Batched mlp_norm + Router + 1x Grouped EXL3 MoE across ALL M_tot tokens! */
    if (ik2_use_shared_gu_suh(k, rt, lw)) {
        emit_rmsnorm_bf16w_h128_m(ib, k, h_mlp_all, lw->mlp_norm_va, lw->shared_gu_suh_va,
                                  rt->x_norm_f32_va, rt->x_rot_va, IK2_HIDDEN_DIM, M_tot, 12u);
    } else {
        emit_rmsnorm_bf16w_m(ib, &k->k_rmsnorm_bf16w_m, h_mlp_all, lw->mlp_norm_va, rt->x_norm_f32_va, IK2_HIDDEN_DIM, 1u, M_tot);
    }
    emit_bf16_gemm_m_ex(ib, k, lw->router_w_va, rt->x_norm_f32_va, 0ull, rt->router_logits_va,
                        IK2_HIDDEN_DIM, IK2_NUM_EXPERTS, 0u, M_tot, true);
    uint32_t rtr_k_eff = (rt->turbo_topk >= 1u && rt->turbo_topk < IK2_TOP_K) ? rt->turbo_topk : 0u;
    uint32_t rtr_cfg   = ((rt->expert_top_p_u8 & 0xFFu) << 20) | ((rtr_k_eff & 0xFu) << 16);
    uint32_t ud_rt[10] = {
        (uint32_t)(rt->router_logits_va & 0xFFFFFFFFu), (uint32_t)(rt->router_logits_va >> 32),
        (uint32_t)(lw->router_bias_va & 0xFFFFFFFFu),   (uint32_t)(lw->router_bias_va >> 32),
        (uint32_t)(rt->router_idx_va & 0xFFFFFFFFu),    (uint32_t)(rt->router_idx_va >> 32),
        (uint32_t)(rt->router_w_va & 0xFFFFFFFFu),      (uint32_t)(rt->router_w_va >> 32),
        IK2_ROUTE_SCALE_BITS, rtr_cfg | M_tot
    };
    pm4_dispatch_kernel(ib, &k->k_moe_router_top8_sigmoid_bias, M_tot, 1, 1, 32, 1, 1, ud_rt, 10);

    const bool use_mlp_sconv = (lw->mlp_sconv_w_va != 0 && k->k_sconv4_static_m.code_bo.bo_handle != NULL);
    ik2_emit_moe_compute_m(ib, k, rt, lw, M_tot, use_mlp_sconv, rt->moe_acc_va);

    /* Phase 8: Per-slot mlp_sconv + residual add */
    if (use_mlp_sconv) {
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const uint32_t Mi = slots[i].M;
            const uint64_t moe_i = rt->moe_acc_va + (uint64_t)tok_off[i] * (uint64_t)h_bytes;
            const bool is_last_slot = (i + 1u == n_slots);
            if (k->k_sconv4_static_res_m.code_bo.bo_handle) {
                uint32_t ud_sr[10] = {
                    (uint32_t)(moe_i & 0xFFFFFFFFu),                      (uint32_t)(moe_i >> 32),
                    (uint32_t)(lw->mlp_sconv_w_va & 0xFFFFFFFFu),         (uint32_t)(lw->mlp_sconv_w_va >> 32),
                    (uint32_t)(vs_s[i]->mlp_sconv_state_va & 0xFFFFFFFFu), (uint32_t)(vs_s[i]->mlp_sconv_state_va >> 32),
                    (uint32_t)(x_s[i] & 0xFFFFFFFFu),                     (uint32_t)(x_s[i] >> 32),
                    IK2_HIDDEN_DIM, Mi
                };
                if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
                else              pm4_dispatch_kernel_nobarrier(ib, &k->k_sconv4_static_res_m, (IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_sr, 10);
            } else {
                emit_sconv4_static_m(ib, k, moe_i, lw->mlp_sconv_w_va,
                                     vs_s[i]->mlp_sconv_state_va, moe_i, IK2_HIDDEN_DIM, Mi);
                uint32_t ud_res[8] = {
                    (uint32_t)(x_s[i] & 0xFFFFFFFFu), (uint32_t)(x_s[i] >> 32),
                    (uint32_t)(moe_i & 0xFFFFFFFFu),  (uint32_t)(moe_i >> 32),
                    (uint32_t)(x_s[i] & 0xFFFFFFFFu), (uint32_t)(x_s[i] >> 32),
                    Mi * IK2_HIDDEN_DIM, IK2_ONE_F32_BITS
                };
                if (is_last_slot) pm4_dispatch_kernel_vmem(ib, &k->k_residual_add_f32, (Mi * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
                else              pm4_dispatch_kernel_nobarrier(ib, &k->k_residual_add_f32, (Mi * IK2_HIDDEN_DIM + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
            }
        }
    }

    /* Phase 9: Loop boundary saves (vl == 5 -> pre_loop_blocks; vl == 17/29 -> prev_pass_blocks) */
    {
        bool did_save = false;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const uint32_t Mi = slots[i].M;
            const uint32_t vl_i = slots[i].vlayer;
            if (vl_i == 5u && pre_s[i]) {
                emit_gpu_copy_f32_ex(ib, k, arb_s[i], pre_s[i], Mi * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, x_s[i],   pre_s[i] + hm_s[i], Mi * IK2_HIDDEN_DIM, false);
                did_save = true;
            }
            if ((vl_i == 17u || vl_i == 29u) && prev_s[i]) {
                emit_gpu_copy_f32_ex(ib, k, arb_s[i] + hm_s[i],      prev_s[i], Mi * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, arb_s[i] + 2u * hm_s[i], prev_s[i] + hm_s[i], Mi * IK2_HIDDEN_DIM, false);
                emit_gpu_copy_f32_ex(ib, k, x_s[i],                  prev_s[i] + 2u * hm_s[i], Mi * IK2_HIDDEN_DIM, false);
                did_save = true;
            }
        }
        if (did_save) pm4_cs_partial_flush_vmem(ib);
    }
    return ib->overflow ? -ENOSPC : 0;
}

int ik2_emit_staggered_unembed_m(pm4_ib_t *ib, const ik2_kernels_t *k,
                                 const ik2_runtime_t *rt,
                                 const ik2_stagger_slot_t *slots, uint32_t n_slots,
                                 uint32_t slot_cap, bool use_shortlist) {
    if (!ib || !k || !rt || !slots || n_slots == 0u || n_slots > IK2_STAGGER_MAX_SLOTS) return -EINVAL;
    if (slot_cap == 0u) slot_cap = IK2_STAGGER_CHUNK_M;
    const size_t h_bytes = (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const uint64_t sc_bytes = (uint64_t)slot_cap * (uint64_t)h_bytes;
    uint32_t tok_off = 0u;
    for (uint32_t i = 0u; i < n_slots; ++i) {
        if (slots[i].M == 0u || slots[i].M > slot_cap || slots[i].state_slot >= IK2_STAGGER_MAX_SLOTS) return -EINVAL;
        uint64_t arb_i = rt->attn_res_blocks_va + (uint64_t)slots[i].state_slot * 5ull * sc_bytes;
        uint64_t x_i   = rt->x_act_va + (uint64_t)tok_off * (uint64_t)h_bytes;
        uint64_t out_i = rt->attn_res_mix_out_va + (uint64_t)tok_off * (uint64_t)h_bytes;
        if (k->k_attn_res_mix_m.code_bo.bo_handle && rt->attn_res_output_q_va && rt->attn_res_blocks_va) {
            emit_attn_res_mix_m(ib, k, rt, arb_i, x_i, rt->attn_res_output_q_va, out_i,
                                4u, 1u, IK2_HIDDEN_DIM, slots[i].M);
        } else {
            emit_gpu_copy_f32(ib, k, x_i, out_i, slots[i].M * IK2_HIDDEN_DIM);
        }
        tok_off += slots[i].M;
    }
    ik2_runtime_t rt_u = *rt;
    rt_u.x_act_va = rt->attn_res_mix_out_va;
    rt_u.attn_res_output_q_va = 0ull;
    return ik2_emit_tree_unembed_m_ex(ib, k, &rt_u, tok_off, use_shortlist, -1);
}
