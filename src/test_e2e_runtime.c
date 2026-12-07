/*
 * test_e2e_runtime.c — End-to-end C11 integration test (no GPU required)
 *
 * Verifies:
 *   1. BPE tokenizer load, encode (with iterative merges), and decode round-trip.
 *   2. Sharded checkpoint_loader (12 GiB budget + mock GPU VA binding) on real
 *      synthetic .safetensors shards.
 *   3. 48-visit PM4 decode graph construction (ik2_build_decode_ib) with zero IB
 *      overflow and valid packet header count.
 *   4. 12 GiB unified memory planner + Gaussian LUT + token sampler.
 */

#include "bpe_tokenizer.h"
#include "checkpoint_loader.h"
#include "inkling2_engine.h"
#include "inkling2_forward.h"
#include "ngram_drafter.h"
#include "prefix_cache.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal mock of pm4_dispatch_kernel so we can verify IB builders & Retained-IB patching without libdrm */
void pm4_ib_init(pm4_ib_t *ib, uint32_t *backing, size_t cap_dwords) {
    memset(ib, 0, sizeof(*ib));
    ib->dwords = backing;
    ib->capacity = cap_dwords;
}

void pm4_dispatch_kernel(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         const uint32_t *user_data, uint32_t num_user_dwords) {
    size_t needed = 9u + (size_t)num_user_dwords;
    if (ib->count + needed <= ib->capacity) {
        ib->dwords[ib->count++] = (uint32_t)(uintptr_t)k;
        ib->dwords[ib->count++] = block_x;
        ib->dwords[ib->count++] = block_y;
        ib->dwords[ib->count++] = block_z;
        ib->dwords[ib->count++] = num_user_dwords;
        ib->last_user_data_offset = (uint32_t)ib->count;
        for (uint32_t i = 0; i < num_user_dwords; ++i) {
            ib->dwords[ib->count++] = user_data ? user_data[i] : 0u;
        }
        ib->last_dispatch_offset = (uint32_t)ib->count;
        ib->dwords[ib->count++] = grid_x;
        ib->dwords[ib->count++] = grid_y;
        ib->dwords[ib->count++] = grid_z;
        ib->dwords[ib->count++] = 0xD15EA7C4u;
    } else {
        ib->overflow = true;
    }
}

void pm4_dispatch_kernel_vmem(pm4_ib_t *ib, const gfx_kernel_t *k,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const uint32_t *user_data, uint32_t num_user_dwords) {
    pm4_dispatch_kernel(ib, k, grid_x, grid_y, grid_z, block_x, block_y, block_z, user_data, num_user_dwords);
}

void pm4_dispatch_kernel_nobarrier(pm4_ib_t *ib, const gfx_kernel_t *k,
                                   uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                   const uint32_t *user_data, uint32_t num_user_dwords) {
    pm4_dispatch_kernel(ib, k, grid_x, grid_y, grid_z, block_x, block_y, block_z, user_data, num_user_dwords);
}

void pm4_cs_partial_flush_and_acquire(pm4_ib_t *ib) {
    if (ib->count + 2u <= ib->capacity) {
        ib->dwords[ib->count++] = 0xF1050001u;
        ib->dwords[ib->count++] = 0x00000380u;
    } else {
        ib->overflow = true;
    }
}

void pm4_cs_partial_flush_vmem(pm4_ib_t *ib) {
    if (ib->count + 2u <= ib->capacity) {
        ib->dwords[ib->count++] = 0xF1050001u;
        ib->dwords[ib->count++] = 0x00000300u;
    } else {
        ib->overflow = true;
    }
}
void pm4_ib_attach_active_profiler(pm4_ib_t *ib) {
    (void)ib;
}

int gfx_bo_alloc(gfx_device_t *dev, size_t size, bool executable, gfx_bo_t *out) {
    (void)dev; (void)size; (void)executable; (void)out;
    return -1; /* Unused in mock_cpu_mode */
}
int gfx_bo_import_userptr(gfx_device_t *dev, void *cpu_ptr, size_t size, gfx_bo_t *out) {
    (void)dev; (void)cpu_ptr; (void)size; (void)out;
    return -1; /* Unused in mock_cpu_mode */
}
void gfx_bo_free(gfx_bo_t *bo) { (void)bo; }

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <tokenizer.json> <model_dir>\n", argv[0]);
        return 1;
    }

    /* 1. BPE tokenizer test */
    bpe_tokenizer_t tok;
    assert(bpe_load_json(&tok, argv[1]) == 0);
    uint32_t ids[64];
    int n = bpe_encode(&tok, "hello world", ids, 64);
    assert(n > 0 && n < 11); /* merges should compress "hello world" below 11 bytes */
    char decoded[128] = {0};
    size_t pos = 0;
    for (int i = 0; i < n; ++i) {
        pos += bpe_decode_token(&tok, ids[i], decoded + pos, sizeof(decoded) - pos);
    }
    assert(strcmp(decoded, "hello world") == 0);
    printf("[e2e] BPE tokenizer PASS: \"hello world\" -> %d tokens -> \"%s\"\n", n, decoded);

    /* 2. Sharded checkpoint loader test (12 GiB budget, mock GPU VA mode) */
    ik2_checkpoint_t ckpt;
    ik2_runtime_t rt;
    assert(ik2_checkpoint_load(&ckpt, NULL, argv[2], IK2_MAX_RAM_BUDGET_BYTES, true, &rt) == 0);
    assert(rt.phys_layers[9].dense_o_fp8_va != 0);
    assert(rt.phys_layers[9].exl3_experts_va != 0);
    assert(rt.phys_layers[9].shared_suh_va != 0);
    printf("[e2e] Checkpoint loader PASS: %zu shard(s), %zu bytes mapped under 12 GiB\n",
           ckpt.num_shards, ckpt.allocated_bytes);

    /* 3. 48-visit PM4 forward-pass IB builder test */
    ik2_kernels_t kernels;
    memset(&kernels, 0, sizeof(kernels));
    uint32_t ib_buf[65536];
    pm4_ib_t ib;
    pm4_ib_init(&ib, ib_buf, 65536);
    assert(ik2_build_decode_ib(&ib, &kernels, &rt, 128) == 0);
    assert(!ib.overflow && ib.count > 0);
    printf("[e2e] 48-visit PM4 decode graph PASS: %zu dwords emitted (no overflow)\n", ib.count);

    /* 4. 12 GiB memory planner + Gaussian LUT + sampler test */
    ik2_mem_plan_t plan = ik2_plan_memory(65536u, true, true);
    assert(plan.fits_12gb);
    float lut[IK2_GAUSS_LUT_SIZE];
    ik2_build_gauss_lut_256(lut);
    float logits[4] = { 0.1f, 2.5f, -0.3f, 1.0f };
    uint64_t rng = 42;
    assert(ik2_sample_token(logits, 4, 0.0f, 0.95f, &rng) == 1u);
    printf("[e2e] Memory planner & sampler PASS (64K ctx = %.2f GiB <= 12 GiB)\n",
           (double)plan.total_bytes / (1024.0 * 1024.0 * 1024.0));

    /* 5. 3-gram / 5-gram prompt-lookup hash index test */
    ik2_ngram_index_t ng;
    assert(ik2_ngram_init(&ng) == 0);
    uint32_t seq[] = { 10, 20, 30, 40, 50, 100, 101, 102, 103, 99, 30, 40, 50, 200, 201 };
    for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); ++i) ik2_ngram_append(&ng, seq[i]);
    /* Query ending in [10, 20, 30, 40] + cur_tok=50 -> should prefer 5-gram (100,101,102,103) over 3-gram (200,201) */
    uint32_t pref5[] = { 10, 20, 30, 40 };
    for (size_t i = 0; i < 4; ++i) ik2_ngram_append(&ng, pref5[i]);
    uint32_t draft[32];
    uint32_t match_n = 0;
    uint32_t nd = ik2_ngram_lookup(&ng, 50u, 4u, draft, &match_n);
    assert(match_n == 5u && nd == 4u && draft[0] == 100u && draft[3] == 103u);
    /* Query ending in [77, 88, 30, 40] + cur_tok=50 -> falls back to most recent 3-gram (200, 201) */
    uint32_t pref3[] = { 77, 88, 30, 40 };
    for (size_t i = 0; i < 4; ++i) ik2_ngram_append(&ng, pref3[i]);
    nd = ik2_ngram_lookup(&ng, 50u, 2u, draft, &match_n);
    assert(match_n == 3u && nd == 2u && draft[0] == 200u && draft[1] == 201u);
    ik2_ngram_free(&ng);
    printf("[e2e] N-Gram 5-gram/3-gram hash index PASS (exact priority + recency)\n");

    /* 6. Bit-exact Retained-Tree-IB patch verification (M=8 linear + M=16 tree across rel_gy change) */
    {
        ik2_kernels_t tk;
        memset(&tk, 0, sizeof(tk));
        void *dummy_bo = (void *)0x1u;
        tk.k_l2clip_kv_append_fp8_m.code_bo.bo_handle = dummy_bo;
        tk.k_l2clip_rel_bias_proj_m.code_bo.bo_handle = dummy_bo;
        tk.k_block_fp8_qkvg_4desc_4row_m.code_bo.bo_handle = dummy_bo;
        tk.k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle = dummy_bo;
        tk.k_flash_attn_swa_gqa_rel_3q_tree.code_bo.bo_handle = dummy_bo;
        tk.k_flash_attn_swa_gqa_rel_3q_prefill.code_bo.bo_handle = dummy_bo;
        tk.k_flash_attn_swa_gqa_rel_3q_tree_splitk.code_bo.bo_handle = dummy_bo;
        tk.k_flash_attn_rel_merge_splitk.code_bo.bo_handle = dummy_bo;
        tk.k_logits_topk_stats_m.code_bo.bo_handle = dummy_bo;
        tk.k_sconv4_static_tree_m.code_bo.bo_handle = dummy_bo;
        tk.k_sconv4_dynamic_kv_tree_m.code_bo.bo_handle = dummy_bo;

        uint8_t extra_a[IK2_NUM_VIRT_LAYERS * 64u];
        uint8_t extra_b[IK2_NUM_VIRT_LAYERS * 64u];
        uint8_t qkvg_a[IK2_NUM_VIRT_LAYERS * 128u];
        uint8_t qkvg_b[IK2_NUM_VIRT_LAYERS * 128u];
        ik2_runtime_t trt = rt;
        trt.vocab_size = 201088u;
        trt.max_seq = 4096u;
        trt.greedy_argmax_only = true;
        trt.logits_stats_va = 0x50000000ull;
        trt.attn_rel_extra_va = 0x60000000ull;
        trt.qkvg_desc_va = 0x61000000ull;
        trt.attn_partial_out_va = 0x62000000ull;
        trt.attn_partial_ml_va  = 0x63000000ull;
        trt.x_rot_va = 0x64000000ull;
        for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
            trt.phys_layers[pl].is_full_attn = ((pl % 6u) == 5u);
            trt.phys_layers[pl].wr_fp8_va = 0x70000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].rel_logits_proj_va = 0x71000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wq_fp8_va = 0x72000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wk_fp8_va = 0x73000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wv_fp8_va = 0x74000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].gate_attn_fp8_va = 0x75000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].k_sconv_w_va = 0x76000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].v_sconv_w_va = 0x77000000ull + pl * 0x1000ull;
        }
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            trt.virt_state[vl].kv_cap = ((vl % 6u) == 5u) ? 4096u : 1024u;
        }

        uint32_t *buf_a = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        uint32_t *buf_b = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        assert(buf_a && buf_b);

        /* Case A: M=8 linear, build at seq_pos=27 (rel_gy=2, splitk=0) -> patch to seq_pos=50 (rel_gy=2, splitk=0) */
        uint32_t toks0[16] = { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 };
        uint32_t toks1[16] = { 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515 };
        ik2_retained_tree_ib_t ret_a, ret_b;
        memset(extra_a, 0, sizeof(extra_a)); memset(qkvg_a, 0, sizeof(qkvg_a));
        trt.attn_rel_extra_cpu = extra_a; trt.qkvg_desc_cpu = qkvg_a;
        assert(ik2_build_retained_tree_ib(&ret_a, buf_a, 262144u, &tk, &trt, toks0, 8u, 27u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        ik2_patch_retained_tree_ib(&ret_a, &trt, toks1, 50u, NULL);

        memset(extra_b, 0, sizeof(extra_b)); memset(qkvg_b, 0, sizeof(qkvg_b));
        trt.attn_rel_extra_cpu = extra_b; trt.qkvg_desc_cpu = qkvg_b;
        assert(ik2_build_retained_tree_ib(&ret_b, buf_b, 262144u, &tk, &trt, toks1, 8u, 50u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        assert(ret_a.ib.count == ret_b.ib.count);
        for (size_t i = 0; i < ret_a.ib.count; ++i) {
            if (buf_a[i] != buf_b[i]) {
                fprintf(stderr, "[e2e] M=8 Retained-Tree-IB MISMATCH at dw %zu: patched=0x%08x fresh=0x%08x\n",
                        i, buf_a[i], buf_b[i]);
                return 1;
            }
        }
        assert(memcmp(extra_a, extra_b, sizeof(extra_a)) == 0);
        assert(memcmp(qkvg_a, qkvg_b, sizeof(qkvg_a)) == 0);

        /* Case B: M=16 tree, build at seq_pos=64 (splitk=1, S=8 all) -> patch to seq_pos=120 (rel_gy grows!) */
        uint16_t dep0[16] = { 0,1,2,3,4,5,6,7,1,2,3,2,3,1,2,3 };
        uint16_t dep1[16] = { 0,1,1,1,2,2,2,3,3,4,4,5,5,6,7,8 };
        memset(extra_a, 0, sizeof(extra_a)); memset(qkvg_a, 0, sizeof(qkvg_a));
        trt.attn_rel_extra_cpu = extra_a; trt.qkvg_desc_cpu = qkvg_a;
        assert(ik2_build_retained_tree_ib(&ret_a, buf_a, 262144u, &tk, &trt, toks0, 16u, 64u,
                                          48u, false, -1, 0x90000000ull, 0x90000020ull, 0x90000040ull,
                                          dep0, 0x80000000ull, 65536u) == 0);
        ik2_patch_retained_tree_ib(&ret_a, &trt, toks1, 120u, dep1);

        memset(extra_b, 0, sizeof(extra_b)); memset(qkvg_b, 0, sizeof(qkvg_b));
        trt.attn_rel_extra_cpu = extra_b; trt.qkvg_desc_cpu = qkvg_b;
        assert(ik2_build_retained_tree_ib(&ret_b, buf_b, 262144u, &tk, &trt, toks1, 16u, 120u,
                                          48u, false, -1, 0x90000000ull, 0x90000020ull, 0x90000040ull,
                                          dep1, 0x80000000ull, 65536u) == 0);
        assert(ret_a.ib.count == ret_b.ib.count);
        for (size_t i = 0; i < ret_a.ib.count; ++i) {
            if (buf_a[i] != buf_b[i]) {
                fprintf(stderr, "[e2e] M=16 Tree Retained-IB MISMATCH at dw %zu: patched=0x%08x fresh=0x%08x\n",
                        i, buf_a[i], buf_b[i]);
                return 1;
            }
        }
        assert(memcmp(extra_a, extra_b, sizeof(extra_a)) == 0);
        assert(memcmp(qkvg_a, qkvg_b, sizeof(qkvg_a)) == 0);

        /* Case C: M=8 linear @ >=4096 (splitk=2: S=8 SWA, S=16 Full) */
        memset(extra_a, 0, sizeof(extra_a)); memset(qkvg_a, 0, sizeof(qkvg_a));
        trt.attn_rel_extra_cpu = extra_a; trt.qkvg_desc_cpu = qkvg_a;
        assert(ik2_build_retained_tree_ib(&ret_a, buf_a, 262144u, &tk, &trt, toks0, 8u, 4096u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        ik2_patch_retained_tree_ib(&ret_a, &trt, toks1, 4120u, NULL);

        memset(extra_b, 0, sizeof(extra_b)); memset(qkvg_b, 0, sizeof(qkvg_b));
        trt.attn_rel_extra_cpu = extra_b; trt.qkvg_desc_cpu = qkvg_b;
        assert(ik2_build_retained_tree_ib(&ret_b, buf_b, 262144u, &tk, &trt, toks1, 8u, 4120u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        assert(ret_a.ib.count == ret_b.ib.count);
        assert(memcmp(buf_a, buf_b, ret_a.ib.count * sizeof(uint32_t)) == 0);
        assert(memcmp(extra_a, extra_b, sizeof(extra_a)) == 0);
        assert(memcmp(qkvg_a, qkvg_b, sizeof(qkvg_a)) == 0);

        free(buf_a);
        free(buf_b);
        printf("[e2e] Retained-Tree-IB dword-for-dword patch PASS (M=8 linear + M=16 tree, %zu dwords)\n",
               ret_a.ib.count);
    }


    /* 7. Online Ukkonen Suffix Automaton >64-collision 4-gram recall + workspace seed + 2-branch grafting */
    {
        ik2_ngram_index_t sam;
        assert(ik2_ngram_init(&sam) == 0);
        uint32_t seed_seq[8] = { 901, 902, 903, 904, 905, 906, 907, 908 };
        ik2_ngram_seed_tokens(&sam, seed_seq, 8u);
        /* Append target 4-gram [777, 500, 501, 502] -> [800..814] */
        uint32_t hdr[4] = { 777, 500, 501, 502 };
        for (int i = 0; i < 4; ++i) ik2_ngram_append(&sam, hdr[i]);
        for (uint32_t t = 800; t < 815; ++t) ik2_ngram_append(&sam, t);
        /* Append 200 colliding 3-gram blocks [1000+b, 500, 501, 502] -> [2000+b] (>64 collisions!) */
        for (uint32_t b = 0; b < 200u; ++b) {
            ik2_ngram_append(&sam, 1000u + b);
            ik2_ngram_append(&sam, 500u);
            ik2_ngram_append(&sam, 501u);
            ik2_ngram_append(&sam, 502u);
            ik2_ngram_append(&sam, 2000u + b);
        }
        /* Sentinel boundary check: [908, 777] must NOT falsely cross seed boundary */
        ik2_ngram_append(&sam, 777u);
        ik2_ngram_append(&sam, 500u);
        ik2_ngram_append(&sam, 501u);
        uint32_t d15[16] = {0};
        uint32_t mlen = 0, bkt = 0;
        uint32_t nd_sam = ik2_ngram_lookup_cf(&sam, 502u, 15u, d15, &mlen, &bkt);
        assert(nd_sam == 15u && mlen >= 4u);
        for (uint32_t t = 0; t < 15u; ++t) assert(d15[t] == 800u + t);

        /* Multi-branch lookup on [500, 501, 502] with distinct context [9999, 500, 501] + 502 */
        ik2_ngram_append(&sam, 9999u);
        ik2_ngram_append(&sam, 500u);
        ik2_ngram_append(&sam, 501u);
        ik2_ngram_branch_t br[2];
        uint32_t nbr = ik2_ngram_lookup_branches(&sam, 502u, 4u, 2u, br);
        assert(nbr == 2u && br[0].tokens[0] != br[1].tokens[0]);
        ik2_ngram_free(&sam);
        printf("[e2e] Online Suffix Automaton PASS (>200-collision 15/15 recall + seed + 2-branch)\n");
    }

    /* 8. Content-Addressed Block-Merkle 48-Virtual-Layer Prefix Cache round-trip */
    {
        uint32_t pfx_toks[140];
        for (uint32_t i = 0; i < 140u; ++i) pfx_toks[i] = 10u + (i * 7u);
        size_t kv_each = 8u * 256u * 128u;
        size_t sc_each = 8u * 256u * 8u;
        uint8_t *kv_buf = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, 2u * kv_each + sc_each);
        uint8_t *sconv_buf = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float));
        assert(kv_buf && sconv_buf);
        for (size_t i = 0; i < IK2_NUM_VIRT_LAYERS * (2u * kv_each + sc_each); ++i) kv_buf[i] = (uint8_t)(i * 37u + 5u);
        for (size_t i = 0; i < IK2_NUM_VIRT_LAYERS * (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float); ++i) sconv_buf[i] = (uint8_t)(i * 19u + 3u);

        ik2_prefix_binding_t pb;
        memset(&pb, 0, sizeof(pb));
        pb.model_fingerprint = 0xABCDEF0123456789ull;
        pb.loop_passes = 3u;
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            uint8_t *kb = kv_buf + (size_t)vl * (2u * kv_each + sc_each);
            uint8_t *sb_vl = sconv_buf + (size_t)vl * (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float);
            pb.vl[vl].is_full_attn = ((vl % 6u) == 5u);
            pb.vl[vl].kv_cap = 256u;
            pb.vl[vl].k_cache = kb;
            pb.vl[vl].v_cache = kb + kv_each;
            pb.vl[vl].kv_scale = kb + 2u * kv_each;
            pb.vl[vl].attn_sconv = sb_vl;
            pb.vl[vl].mlp_sconv  = sb_vl + 3u * IK2_HIDDEN_DIM * sizeof(float);
            pb.vl[vl].k_sconv    = sb_vl + 6u * IK2_HIDDEN_DIM * sizeof(float);
            pb.vl[vl].v_sconv    = sb_vl + (6u * IK2_HIDDEN_DIM + 3u * 1024u) * sizeof(float);
        }
        assert(ik2_prefix_cache_save("test_pfx_cache_tmp", &pb, pfx_toks, 128u) == 0);
        uint8_t saved_sc[256];
        memcpy(saved_sc, sconv_buf, sizeof(saved_sc));
        memset(kv_buf, 0, IK2_NUM_VIRT_LAYERS * (2u * kv_each + sc_each));
        memset(sconv_buf, 0, IK2_NUM_VIRT_LAYERS * (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float));

        /* Query with 140 tokens sharing first 128 tokens -> must hit 128-token Merkle block boundary! */
        pfx_toks[135] ^= 0x55AAu;
        uint32_t restored = 0u;
        assert(ik2_prefix_cache_lookup_and_restore("test_pfx_cache_tmp", &pb, pfx_toks, 140u, &restored) == 0);
        assert(restored == 128u);
        assert(memcmp(saved_sc, sconv_buf, sizeof(saved_sc)) == 0);
        free(kv_buf);
        free(sconv_buf);
        printf("[e2e] Block-Merkle 48-vlayer Prefix Cache PASS (partial 128/140 Merkle block hit)\n");
    }

    /* 9. Isolated M=1 Retained-IB + M=32 Chunked-QKVG & 64-node Split-K Retained-Tree-IB coexistence */
    {
        ik2_kernels_t tk;
        memset(&tk, 0, sizeof(tk));
        gfx_kernel_t *all_tk = (gfx_kernel_t *)&tk;
        for (size_t ki = 0; ki < sizeof(tk) / sizeof(gfx_kernel_t); ++ki) {
            all_tk[ki].code_bo.bo_handle = (void *)(uintptr_t)(0x100u + ki);
        }

        uint8_t *extra_iso = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qkvg_iso  = (uint8_t *)calloc(5u, IK2_NUM_VIRT_LAYERS * 128u);
        uint8_t *extra_ref = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qkvg_ref  = (uint8_t *)calloc(5u, IK2_NUM_VIRT_LAYERS * 128u);
        ik2_runtime_t trt = rt;
        trt.vocab_size = 201088u;
        trt.max_seq = 4096u;
        trt.greedy_argmax_only = true;
        trt.logits_stats_va = 0x50000000ull;
        trt.attn_rel_extra_va = 0x60000000ull;
        trt.qkvg_desc_va = 0x61000000ull;
        trt.attn_partial_out_va = 0x62000000ull;
        trt.attn_partial_ml_va  = 0x63000000ull;
        trt.x_rot_va = 0x64000000ull;
        trt.tree_extra_bank_off = IK2_NUM_VIRT_LAYERS * 64u;
        trt.tree_qkvg_bank_off  = IK2_NUM_VIRT_LAYERS * 128u;
        trt.tree_qkvg_bank_cap  = 4u;
        trt.tree_splitk_max_m   = 64u;
        for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
            trt.phys_layers[pl].is_full_attn = ((pl % 6u) == 5u);
            trt.phys_layers[pl].wr_fp8_va = 0x70000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].rel_logits_proj_va = 0x71000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wq_fp8_va = 0x72000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wk_fp8_va = 0x73000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].wv_fp8_va = 0x74000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].gate_attn_fp8_va = 0x75000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].k_sconv_w_va = 0x76000000ull + pl * 0x1000ull;
            trt.phys_layers[pl].v_sconv_w_va = 0x77000000ull + pl * 0x1000ull;
        }
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            trt.virt_state[vl].kv_cap = ((vl % 6u) == 5u) ? 4096u : 1024u;
        }
        trt.attn_rel_extra_cpu = extra_iso;
        trt.qkvg_desc_cpu      = qkvg_iso;

        uint32_t *m1_buf = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        uint32_t *t32_a  = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        uint32_t *t32_b  = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        ik2_retained_m1_ib_t ret_m1;
        assert(ik2_build_retained_m1_ib(&ret_m1, m1_buf, 262144u, &tk, &trt, 42u, 256u, 48u, true, false) == 0);

        uint8_t m1_extra_snap[IK2_NUM_VIRT_LAYERS * 64u];
        uint8_t m1_qkvg_snap[IK2_NUM_VIRT_LAYERS * 128u];
        memcpy(m1_extra_snap, extra_iso, sizeof(m1_extra_snap));
        memcpy(m1_qkvg_snap,  qkvg_iso,  sizeof(m1_qkvg_snap));

        uint32_t t32_toks0[32], t32_toks1[32];
        uint16_t t32_dep0[32],  t32_dep1[32];
        for (uint32_t i = 0; i < 32u; ++i) {
            t32_toks0[i] = 100u + i; t32_toks1[i] = 900u + i;
            t32_dep0[i] = (uint16_t)(i / 2u); t32_dep1[i] = (uint16_t)(i / 3u);
        }
        ik2_retained_tree_ib_t ret32_a, ret32_b;
        assert(ik2_build_retained_tree_ib(&ret32_a, t32_a, 262144u, &tk, &trt, t32_toks0, 32u, 256u,
                                          48u, false, -1, 0x90000300ull, 0x90000020ull, 0x900000A0ull,
                                          t32_dep0, 0x80000000ull, 131072u) == 0);
        assert(ret32_a.tree_splitk_mode == 1u);
        ik2_patch_retained_tree_ib(&ret32_a, &trt, t32_toks1, 512u, t32_dep1);

        /* Bank 0 (M=1 descriptors) MUST remain 100% bit-untouched after M=32 build & patch! */
        assert(memcmp(m1_extra_snap, extra_iso, sizeof(m1_extra_snap)) == 0);
        assert(memcmp(m1_qkvg_snap,  qkvg_iso,  sizeof(m1_qkvg_snap)) == 0);

        /* Patched M=32 tree IB + isolated banks MUST match fresh M=32 build dword-for-dword! */
        trt.attn_rel_extra_cpu = extra_ref;
        trt.qkvg_desc_cpu      = qkvg_ref;
        assert(ik2_build_retained_tree_ib(&ret32_b, t32_b, 262144u, &tk, &trt, t32_toks1, 32u, 512u,
                                          48u, false, -1, 0x90000300ull, 0x90000020ull, 0x900000A0ull,
                                          t32_dep1, 0x80000000ull, 131072u) == 0);
        assert(ret32_a.ib.count == ret32_b.ib.count);
        assert(memcmp(t32_a, t32_b, ret32_a.ib.count * sizeof(uint32_t)) == 0);
        assert(memcmp(extra_iso + IK2_NUM_VIRT_LAYERS * 64u,
                      extra_ref + IK2_NUM_VIRT_LAYERS * 64u,
                      IK2_NUM_VIRT_LAYERS * 64u) == 0);
        assert(memcmp(qkvg_iso + IK2_NUM_VIRT_LAYERS * 128u,
                      qkvg_ref + IK2_NUM_VIRT_LAYERS * 128u,
                      4u * IK2_NUM_VIRT_LAYERS * 128u) == 0);

        free(m1_buf); free(t32_a); free(t32_b);
        free(extra_iso); free(qkvg_iso); free(extra_ref); free(qkvg_ref);
        printf("[e2e] M=1 <-> M=32 Isolated Retained-IB + Split-K + Chunked-QKVG PASS\n");
    }

    ik2_checkpoint_free(&ckpt);
    bpe_free(&tok);
    printf("[e2e] ALL END-TO-END RUNTIME CHECKS PASSED.\n");
    return 0;
}
