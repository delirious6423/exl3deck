#define _POSIX_C_SOURCE 200809L
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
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

void pm4_cs_partial_flush_gl2_wb(pm4_ib_t *ib) {
    if (ib->count + 2u <= ib->capacity) {
        ib->dwords[ib->count++] = 0xF1050001u;
        ib->dwords[ib->count++] = 0x00008380u;
    } else {
        ib->overflow = true;
    }
}

size_t pm4_emit_cond_exec_begin(pm4_ib_t *ib, uint64_t cond_gpu_va) {
    if (ib->count + 5u <= ib->capacity) {
        ib->dwords[ib->count++] = PM4_TYPE3_HEADER(PKT3_COND_EXEC, 3);
        ib->dwords[ib->count++] = (uint32_t)(cond_gpu_va & 0xFFFFFFFFu);
        ib->dwords[ib->count++] = (uint32_t)(cond_gpu_va >> 32);
        ib->dwords[ib->count++] = 0u;
        size_t off = ib->count;
        ib->dwords[ib->count++] = 0u;
        ib->state_init = false;
        return off;
    }
    ib->overflow = true;
    return ib->count;
}

void pm4_emit_cond_exec_end(pm4_ib_t *ib, size_t count_dw_offset) {
    if (!ib || ib->overflow) return;
    if (count_dw_offset < ib->count) {
        ib->dwords[count_dw_offset] = (uint32_t)(ib->count - (count_dw_offset + 1u));
    }
    ib->state_init = false;
}
void pm4_ib_attach_active_profiler(pm4_ib_t *ib) {
    (void)ib;
}

int gfx_bo_alloc_tiered(gfx_device_t *dev, size_t size, uint32_t tier_flags, gfx_bo_t *out) {
    (void)dev; (void)size; (void)tier_flags; (void)out;
    return -1; /* Unused in mock_cpu_mode */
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

        /* Case A: M=8 linear, build at seq_pos=4 (splitk=0) -> patch to seq_pos=12 (splitk=0) */
        uint32_t toks0[16] = { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 };
        uint32_t toks1[16] = { 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514, 515 };
        ik2_retained_tree_ib_t ret_a, ret_b;
        memset(extra_a, 0, sizeof(extra_a)); memset(qkvg_a, 0, sizeof(qkvg_a));
        trt.attn_rel_extra_cpu = extra_a; trt.qkvg_desc_cpu = qkvg_a;
        assert(ik2_build_retained_tree_ib(&ret_a, buf_a, 262144u, &tk, &trt, toks0, 8u, 4u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        ik2_patch_retained_tree_ib(&ret_a, &trt, toks1, 12u, NULL);

        memset(extra_b, 0, sizeof(extra_b)); memset(qkvg_b, 0, sizeof(qkvg_b));
        trt.attn_rel_extra_cpu = extra_b; trt.qkvg_desc_cpu = qkvg_b;
        assert(ik2_build_retained_tree_ib(&ret_b, buf_b, 262144u, &tk, &trt, toks1, 8u, 12u,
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

        /* Case A2: M=8 linear, P2 tier-1 splitk (seq_pos=18 -> 27, S=1 cooperative LDS!) */
        memset(extra_a, 0, sizeof(extra_a)); memset(qkvg_a, 0, sizeof(qkvg_a));
        trt.attn_rel_extra_cpu = extra_a; trt.qkvg_desc_cpu = qkvg_a;
        assert(ik2_build_retained_tree_ib(&ret_a, buf_a, 262144u, &tk, &trt, toks0, 8u, 18u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        assert(ret_a.tree_splitk_mode == 1u);
        ik2_patch_retained_tree_ib(&ret_a, &trt, toks1, 27u, NULL);
        memset(extra_b, 0, sizeof(extra_b)); memset(qkvg_b, 0, sizeof(qkvg_b));
        trt.attn_rel_extra_cpu = extra_b; trt.qkvg_desc_cpu = qkvg_b;
        assert(ik2_build_retained_tree_ib(&ret_b, buf_b, 262144u, &tk, &trt, toks1, 8u, 27u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        assert(ret_a.ib.count == ret_b.ib.count);
        assert(memcmp(buf_a, buf_b, ret_a.ib.count * sizeof(uint32_t)) == 0);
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
        assert(ret32_a.tree_splitk_mode == 3u);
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

    /* 10. Wave-2 M=64 SAM Trie + Dynamic Budget + M=64 8-Bank QKVG IB + Differential Session Restore + bpe_decode_batch */
    {
        /* 10a: bpe_decode_batch bit-exact match vs bpe_decode_token */
        uint32_t b_ids[64];
        int nb = bpe_encode(&tok, "Wave-2 bare-metal RDNA 2 gfx1033 400x push: hello world 12345!", b_ids, 64);
        assert(nb > 0);
        char dec_single[256] = {0}, dec_batch[256] = {0};
        size_t ps = 0;
        for (int i = 0; i < nb; ++i) ps += bpe_decode_token(&tok, b_ids[i], dec_single + ps, sizeof(dec_single) - ps);
        size_t pb_len = bpe_decode_batch(&tok, b_ids, (size_t)nb, dec_batch, sizeof(dec_batch));
        assert(pb_len == ps && memcmp(dec_single, dec_batch, ps) == 0);

        /* 10b: M=64 4-leaf SAM speculative prefix-trie + dynamic Van Gogh tree budget */
        ik2_ngram_index_t sam64;
        assert(ik2_ngram_init(&sam64) == 0);
        for (uint32_t br = 0; br < 4u; ++br) {
            uint32_t prefix[6] = { 400, 401, 402, 403, 404, 405 };
            for (int i = 0; i < 6; ++i) ik2_ngram_append(&sam64, prefix[i]);
            for (uint32_t k = 0; k < 24u; ++k) ik2_ngram_append(&sam64, 1000u + br * 100u + k);
        }
        for (int i = 0; i < 5; ++i) ik2_ngram_append(&sam64, 400u + (uint32_t)i);
        ik2_sam_tree_t tree64;
        uint32_t drafted = ik2_ngram_draft_tree(&sam64, 405u, 64u, &tree64);
        assert(drafted > 16u && tree64.num_nodes == drafted + 1u && tree64.num_nodes <= 64u);
        uint32_t leaves = ik2_sam_tree_count_leaves(&tree64);
        assert(leaves >= 2u && leaves <= 4u);
        for (uint32_t ni = 1u; ni < tree64.num_nodes; ++ni) {
            assert(tree64.parent[ni] >= 0 && (uint32_t)tree64.parent[ni] < ni);
            assert(tree64.depth[ni] == tree64.depth[tree64.parent[ni]] + 1u);
            assert((tree64.anc_mask[ni] & (1ull << ni)) != 0ull);
        }
        uint32_t m_star = ik2_choose_tree_budget(tree64.root_match_len, leaves, 0.92f, NULL);
        assert(m_star == 32u || m_star == 64u);
        assert(ik2_choose_tree_budget(0u, 0u, 0.25f, NULL) == 1u);
        /* 10d: Wave-2.1 Steam Deck OLED regression invariants:
         *  (i)  Parasitic internal 3-gram alt_pos must NOT sprout branches when max_leaves=1 or suffix-degraded
         *  (ii) Short match_len < 6 with high p1=0.96 must NOT over-excite E[acc] into M=64 block copy
         *  (iii) 1-sample counterfactual update immediately pulls bucket-2 prior (10.0) down after a 2-tok misfire */
        {
            ik2_ngram_index_t wht;
            assert(ik2_ngram_init(&wht) == 0);
            const uint32_t phrase[8] = { 701, 702, 703, 704, 705, 706, 707, 708 };
            for (int i = 0; i < 8; ++i) ik2_ngram_append(&wht, phrase[i]);
            ik2_ngram_append(&wht, 900u);
            /* Inject degraded 3-gram sub-occurrences that previously caused 4-branch bloat */
            ik2_ngram_append(&wht, 703u); ik2_ngram_append(&wht, 704u); ik2_ngram_append(&wht, 705u); ik2_ngram_append(&wht, 991u);
            ik2_ngram_append(&wht, 705u); ik2_ngram_append(&wht, 706u); ik2_ngram_append(&wht, 707u); ik2_ngram_append(&wht, 992u);
            ik2_ngram_append(&wht, 701u); ik2_ngram_append(&wht, 702u);
            ik2_sam_tree_t tr_lin, tr_coh;
            uint32_t d_lin = ik2_ngram_draft_tree_ex(&wht, 703u, 8u, 1u, &tr_lin);
            assert(d_lin >= 4u && ik2_sam_tree_count_leaves(&tr_lin) == 1u);
            uint32_t d_coh = ik2_ngram_draft_tree_ex(&wht, 703u, 32u, 4u, &tr_coh);
            assert(d_coh >= 4u && ik2_sam_tree_count_leaves(&tr_coh) == 1u);
            float e_short = ik2_estimate_accepted_tokens(64u, 3u, 1u, 0.96f);
            assert(e_short < 8.0f);
            ik2_ngram_update_cf(&wht, 2u, 2u);
            assert(ik2_ngram_expected_acc(&wht, 2u) <= 4.0f);
            ik2_ngram_free(&wht);
        }
        ik2_ngram_free(&sam64);

        /* 10c: M=64 8-Bank Fused QKVG + 64-node Split-K Retained-Tree-IB dword-for-dword patch */
        ik2_kernels_t tk;
        memset(&tk, 0, sizeof(tk));
        gfx_kernel_t *all_tk = (gfx_kernel_t *)&tk;
        for (size_t ki = 0; ki < sizeof(tk) / sizeof(gfx_kernel_t); ++ki) {
            all_tk[ki].code_bo.bo_handle = (void *)(uintptr_t)(0x200u + ki);
        }
        uint8_t *extra_iso = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qkvg_iso  = (uint8_t *)calloc(9u, IK2_NUM_VIRT_LAYERS * 128u);
        uint8_t *extra_ref = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qkvg_ref  = (uint8_t *)calloc(9u, IK2_NUM_VIRT_LAYERS * 128u);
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
        trt.tree_qkvg_bank_cap  = 8u;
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

        uint32_t *t64_a = (uint32_t *)calloc(393216u, sizeof(uint32_t));
        uint32_t *t64_b = (uint32_t *)calloc(393216u, sizeof(uint32_t));
        uint32_t t64_toks0[64], t64_toks1[64];
        uint16_t t64_dep0[64],  t64_dep1[64];
        for (uint32_t i = 0; i < 64u; ++i) {
            t64_toks0[i] = 200u + i; t64_toks1[i] = 1200u + i;
            t64_dep0[i] = (uint16_t)(i / 4u); t64_dep1[i] = (uint16_t)(i / 3u);
        }
        ik2_retained_tree_ib_t ret64_a, ret64_b;
        assert(ik2_build_retained_tree_ib(&ret64_a, t64_a, 393216u, &tk, &trt, t64_toks0, 64u, 256u,
                                          48u, false, -1, 0x90000300ull, 0x90000020ull, 0x90000220ull,
                                          t64_dep0, 0x80000000ull, 262144u) == 0);
        assert(ret64_a.tree_splitk_mode == 3u);
        ik2_patch_retained_tree_ib(&ret64_a, &trt, t64_toks1, 640u, t64_dep1);

        trt.attn_rel_extra_cpu = extra_ref;
        trt.qkvg_desc_cpu      = qkvg_ref;
        assert(ik2_build_retained_tree_ib(&ret64_b, t64_b, 393216u, &tk, &trt, t64_toks1, 64u, 640u,
                                          48u, false, -1, 0x90000300ull, 0x90000020ull, 0x90000220ull,
                                          t64_dep1, 0x80000000ull, 262144u) == 0);
        assert(ret64_a.ib.count == ret64_b.ib.count);
        assert(memcmp(t64_a, t64_b, ret64_a.ib.count * sizeof(uint32_t)) == 0);
        assert(memcmp(qkvg_iso + IK2_NUM_VIRT_LAYERS * 128u,
                      qkvg_ref + IK2_NUM_VIRT_LAYERS * 128u,
                      8u * IK2_NUM_VIRT_LAYERS * 128u) == 0);
        free(t64_a); free(t64_b);
        free(extra_iso); free(qkvg_iso); free(extra_ref); free(qkvg_ref);

        /* 10d: IK2PFX02 Differential Session Tail-Only Rewind (160 -> 128) & Exact Watermark Hit (128 -> 128) */
        uint32_t sess_toks[160];
        for (uint32_t i = 0; i < 160u; ++i) sess_toks[i] = 50u + i * 3u;
        size_t kv_each = 8u * 256u * 128u;
        size_t sc_each = 8u * 256u * 8u;
        size_t sconv_vl_sz = (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float);
        uint8_t *kv_buf = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, 2u * kv_each + sc_each);
        uint8_t *sc_buf = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, sconv_vl_sz);
        uint8_t *sc_gold = (uint8_t *)malloc(IK2_NUM_VIRT_LAYERS * sconv_vl_sz);
        for (size_t i = 0; i < IK2_NUM_VIRT_LAYERS * (2u * kv_each + sc_each); ++i) kv_buf[i] = (uint8_t)(i * 41u + 9u);
        for (size_t i = 0; i < IK2_NUM_VIRT_LAYERS * sconv_vl_sz; ++i) sc_buf[i] = (uint8_t)(i * 23u + 7u);
        memcpy(sc_gold, sc_buf, IK2_NUM_VIRT_LAYERS * sconv_vl_sz);

        ik2_prefix_binding_t spb;
        memset(&spb, 0, sizeof(spb));
        spb.model_fingerprint = 0x123456789ABCDEF0ull;
        spb.loop_passes = 3u;
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            uint8_t *kb = kv_buf + (size_t)vl * (2u * kv_each + sc_each);
            uint8_t *sb = sc_buf + (size_t)vl * sconv_vl_sz;
            spb.vl[vl].is_full_attn = ((vl % 6u) == 5u);
            spb.vl[vl].kv_cap = 256u;
            spb.vl[vl].k_cache = kb;
            spb.vl[vl].v_cache = kb + kv_each;
            spb.vl[vl].kv_scale = kb + 2u * kv_each;
            spb.vl[vl].attn_sconv = sb;
            spb.vl[vl].mlp_sconv  = sb + 3u * IK2_HIDDEN_DIM * sizeof(float);
            spb.vl[vl].k_sconv    = sb + 6u * IK2_HIDDEN_DIM * sizeof(float);
            spb.vl[vl].v_sconv    = sb + (6u * IK2_HIDDEN_DIM + 3u * 1024u) * sizeof(float);
        }
        ik2_prefix_session_t sess;
        ik2_prefix_session_init(&sess);
        assert(ik2_prefix_cache_save_session(&sess, "test_pfx_cache_tmp", sess_toks, 128u, &spb) == 0);
        /* Advance live session to 160 tokens (overwriting sconv4 rings, while SWA kv_cap=256 is not wrapped) */
        memset(sc_buf, 0xEE, IK2_NUM_VIRT_LAYERS * sconv_vl_sz);
        assert(ik2_prefix_session_set_live(&sess, sess_toks, 160u, &spb) == 0);

        ik2_pfx_restore_stats_t rstats;
        uint32_t rtoks = 0u;
        assert(ik2_prefix_cache_restore_session(&sess, "test_pfx_cache_tmp", sess_toks, 128u, &spb, &rtoks, &rstats) == 0);
        assert(rtoks == 128u && rstats.mode == IK2_PFX_MODE_DELTA_TAIL);
        assert(rstats.bytes_copied == IK2_NUM_VIRT_LAYERS * sconv_vl_sz);
        assert(memcmp(sc_buf, sc_gold, IK2_NUM_VIRT_LAYERS * sconv_vl_sz) == 0);

        /* Second restore at exact live watermark (128 -> 128) must be a 0-byte EXACT_NOOP! */
        assert(ik2_prefix_cache_restore_session(&sess, "test_pfx_cache_tmp", sess_toks, 128u, &spb, &rtoks, &rstats) == 0);
        assert(rtoks == 128u && rstats.mode == IK2_PFX_MODE_EXACT_NOOP && rstats.bytes_copied == 0u);
        ik2_prefix_session_free(&sess);
        ik2_prefix_cache_shutdown_pool();
        free(sc_gold); free(sc_buf); free(kv_buf);
        printf("[e2e] Wave-2 M=64 SAM Trie + 8-Bank QKVG IB + Differential Session Restore + Batch BPE PASS\n");
    }

    /* 11. Wave-3 "Kilofold" Adversarial & Bit-Exactness Suite (All 5 Pillars) */
    {
        /* 11a: Pillar 2 — Retained-Tree-IB with moe_cond_exec=true emits PKT3_COND_EXEC (0x44) & patches bit-identically */
        ik2_kernels_t tk3;
        memset(&tk3, 0, sizeof(tk3));
        gfx_kernel_t *all_tk3 = (gfx_kernel_t *)&tk3;
        for (size_t ki = 0; ki < sizeof(tk3) / sizeof(gfx_kernel_t); ++ki) {
            all_tk3[ki].code_bo.bo_handle = (void *)(uintptr_t)(0x300u + ki);
        }
        uint8_t *ex_a = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qk_a = (uint8_t *)calloc(9u, IK2_NUM_VIRT_LAYERS * 128u);
        uint8_t *ex_b = (uint8_t *)calloc(2u, IK2_NUM_VIRT_LAYERS * 64u);
        uint8_t *qk_b = (uint8_t *)calloc(9u, IK2_NUM_VIRT_LAYERS * 128u);
        ik2_runtime_t rt3 = rt;
        rt3.vocab_size = 201088u;
        rt3.max_seq = 4096u;
        rt3.greedy_argmax_only = true;
        rt3.moe_cond_exec = true;
        rt3.moe_group_meta_va = 0x55000000ull;
        rt3.logits_stats_va = 0x50000000ull;
        rt3.attn_rel_extra_va = 0x60000000ull;
        rt3.qkvg_desc_va = 0x61000000ull;
        rt3.attn_partial_out_va = 0x62000000ull;
        rt3.attn_partial_ml_va  = 0x63000000ull;
        rt3.x_rot_va = 0x64000000ull;
        rt3.tree_extra_bank_off = IK2_NUM_VIRT_LAYERS * 64u;
        rt3.tree_qkvg_bank_off  = IK2_NUM_VIRT_LAYERS * 128u;
        rt3.tree_qkvg_bank_cap  = 8u;
        rt3.tree_splitk_max_m   = 64u;
        for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
            rt3.phys_layers[pl].is_full_attn = ((pl % 6u) == 5u);
            rt3.phys_layers[pl].wr_fp8_va = 0x70000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].rel_logits_proj_va = 0x71000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].wq_fp8_va = 0x72000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].wk_fp8_va = 0x73000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].wv_fp8_va = 0x74000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].gate_attn_fp8_va = 0x75000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].k_sconv_w_va = 0x76000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].v_sconv_w_va = 0x77000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].gate_trellis_ptrs_va = 0x78000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].up_trellis_ptrs_va   = 0x79000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].down_trellis_ptrs_va = 0x7A000000ull + pl * 0x1000ull;
            rt3.phys_layers[pl].k_bits_gate_up = 3u;
            rt3.phys_layers[pl].k_bits_down    = 3u;
        }
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            rt3.virt_state[vl].kv_cap = ((vl % 6u) == 5u) ? 4096u : 1024u;
        }
        uint32_t *ib_a = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        uint32_t *ib_b = (uint32_t *)calloc(262144u, sizeof(uint32_t));
        uint32_t t16_0[16], t16_1[16];
        for (uint32_t i = 0; i < 16u; ++i) { t16_0[i] = 10u + i; t16_1[i] = 90u + i; }
        rt3.attn_rel_extra_cpu = ex_a; rt3.qkvg_desc_cpu = qk_a;
        ik2_retained_tree_ib_t rta, rtb;
        assert(ik2_build_retained_tree_ib(&rta, ib_a, 262144u, &tk3, &rt3, t16_0, 16u, 128u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        uint32_t cond_pkts = 0u;
        for (size_t di = 0; di < rta.ib.count; ++di) {
            if (ib_a[di] == PM4_TYPE3_HEADER(PKT3_COND_EXEC, 3)) cond_pkts++;
        }
        assert(cond_pkts >= 2u * IK2_NUM_VIRT_LAYERS);
        ik2_patch_retained_tree_ib(&rta, &rt3, t16_1, 320u, NULL);
        rt3.attn_rel_extra_cpu = ex_b; rt3.qkvg_desc_cpu = qk_b;
        assert(ik2_build_retained_tree_ib(&rtb, ib_b, 262144u, &tk3, &rt3, t16_1, 16u, 320u,
                                          48u, false, -1, 0ull, 0ull, 0ull, NULL, 0x80000000ull, 65536u) == 0);
        assert(rta.ib.count == rtb.ib.count && memcmp(ib_a, ib_b, rta.ib.count * sizeof(uint32_t)) == 0);
        free(ib_a); free(ib_b); free(ex_a); free(qk_a); free(ex_b); free(qk_b);

        /* 11b: Pillar 3 — IK2BPE02 zero-copy mmap sidecar roundtrip + 1-bit tamper rejection + O(V) radix sampler */
        {
            const char *sc_path = "test_tok_wave3.ik2bpe";
            unlink(sc_path);
            assert(bpe_save_compiled(&tok, sc_path, 12345ull, 100, 200, 0xABCDEF01ull) == 0);
            bpe_tokenizer_t tok_mm;
            assert(bpe_load_compiled(&tok_mm, sc_path, 12345ull, 100, 200, 0xABCDEF01ull) == 0);
            assert(tok_mm.mmap_base != NULL);
            uint32_t ids_a[32], ids_b[32];
            int na = bpe_encode(&tok, "hello world hello world", ids_a, 32);
            int nb2 = bpe_encode(&tok_mm, "hello world hello world", ids_b, 32);
            assert(na == nb2 && na > 0 && memcmp(ids_a, ids_b, (size_t)na * sizeof(uint32_t)) == 0);
            bpe_free(&tok_mm);
            /* Stale source fingerprint must return -ESTALE */
            assert(bpe_load_compiled(&tok_mm, sc_path, 12346ull, 100, 200, 0xABCDEF01ull) != 0);
            /* 1-bit payload corruption must fail pre-commit MAC and self-unlink */
            FILE *sf = fopen(sc_path, "r+b");
            assert(sf != NULL);
            fseek(sf, -16, SEEK_END);
            uint8_t byte_flip = 0;
            assert(fread(&byte_flip, 1, 1, sf) == 1);
            byte_flip ^= 0x01u;
            fseek(sf, -16, SEEK_END);
            assert(fwrite(&byte_flip, 1, 1, sf) == 1);
            fclose(sf);
            assert(bpe_load_compiled(&tok_mm, sc_path, 12345ull, 100, 200, 0xABCDEF01ull) == -EBADMSG);
            unlink(sc_path);

            /* O(V) 3-pass IEEE-754 radix sampler stress: flat + exact ties + NaN safety */
            const uint32_t V_test = 4096u;
            float *flat_l = (float *)malloc(V_test * sizeof(float));
            for (uint32_t i = 0; i < V_test; ++i) flat_l[i] = (float)(i & 15u) * 0.05f;
            uint64_t rstate = 987654321ull;
            for (int it = 0; it < 32; ++it) {
                uint32_t pick = ik2_sample_token(flat_l, V_test, 5.0f, 0.995f, &rstate);
                assert(pick < V_test);
            }
            flat_l[5] = (float)NAN;
            flat_l[77] = 12.5f;
            assert(ik2_sample_token(flat_l, V_test, 0.0f, 1.0f, &rstate) == 77u);
            flat_l[0] = (float)NAN;
            assert(ik2_sample_token(flat_l, V_test, 0.0f, 1.0f, &rstate) == 0u);
            free(flat_l);
        }

        /* 11c: Pillar 4 — IK2SAM01 binary SAM snapshot + MAC tamper self-healing + Leaf-Anchored SAM+DFlash2 relay */
        {
            const char *sam_snap = "test_sam_wave3.ik2sam";
            unlink(sam_snap);
            ik2_ngram_index_t s1, s2;
            assert(ik2_ngram_init(&s1) == 0 && ik2_ngram_init(&s2) == 0);
            uint32_t repo_span[64];
            for (uint32_t i = 0; i < 64u; ++i) repo_span[i] = 7000u + i;
            ik2_ngram_seed_tokens(&s1, repo_span, 64u);
            assert(ik2_ngram_save_snapshot(&s1, sam_snap, 0xCAFEBABE12345678ull) == 0);
            assert(ik2_ngram_load_snapshot(&s2, sam_snap, 0xCAFEBABE12345678ull) == 0);
            assert(s2.len == s1.len && s2.sam_sz == s1.sam_sz && s2.edge_sz == s1.edge_sz);

            /* Novel bridge cur_tok=99999 -> DFlash2 drafts [99998, 7010, 7011, 7012, 7013, 88888(low conf)] */
            uint32_t dtoks[14] = { 99998u, 7010u, 7011u, 7012u, 7013u, 88888u, 88889u };
            float    dprobs[14] = { 0.92f, 0.91f, 0.90f, 0.90f, 0.89f, 0.45f, 0.40f };
            ik2_sam_relay_info_t rinfo;
            uint32_t out_k = ik2_ngram_relay_linear_chain(&s2, 99999u, dtoks, dprobs, 7u, 13u, true, &rinfo);
            assert(rinfo.repaired_slots == 2u && out_k == 13u);
            for (uint32_t k = 1u; k < out_k; ++k) {
                assert(dtoks[k] == 7010u + (k - 1u));
            }
            /* Stale fingerprint returns -ENOENT without deleting valid snapshot */
            assert(ik2_ngram_load_snapshot(&s2, sam_snap, 0xDEADBEEFull) == -ENOENT);
            /* 1-bit tamper in snapshot payload must return -EBADMSG and unlink */
            FILE *sf = fopen(sam_snap, "r+b");
            assert(sf != NULL);
            fseek(sf, 200, SEEK_SET);
            uint8_t b = 0;
            assert(fread(&b, 1, 1, sf) == 1);
            b ^= 0x80u;
            fseek(sf, 200, SEEK_SET);
            assert(fwrite(&b, 1, 1, sf) == 1);
            fclose(sf);
            assert(ik2_ngram_load_snapshot(&s2, sam_snap, 0xCAFEBABE12345678ull) == -EBADMSG);
            unlink(sam_snap);
            ik2_ngram_free(&s1);
            ik2_ngram_free(&s2);
        }

        /* 11d: Pillar 5 — IK2PFX03 incremental delta save/restore (bit-exact across all 48 vlayers + pre-commit tamper guard) + IK2MEMO1 */
        {
            const char *pdir = "test_pfx_v3_tmp";
            uint32_t ptoks[320];
            for (uint32_t i = 0; i < 320u; ++i) ptoks[i] = 100u + i * 7u;
            const uint32_t f_cap = 512u, s_cap = 128u;
            size_t sconv_sz = (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float);
            size_t df_bytes = 10ull * 136ull * 2048ull;
            uint8_t *sc_live = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, sconv_sz);
            uint8_t *sc_exp  = (uint8_t *)malloc(IK2_NUM_VIRT_LAYERS * sconv_sz);
            uint8_t *df_live = (uint8_t *)calloc(1u, df_bytes);
            uint8_t *df_exp  = (uint8_t *)malloc(df_bytes);

            ik2_prefix_binding_t b3;
            memset(&b3, 0, sizeof(b3));
            b3.model_fingerprint = 0x777788889999AAAAull;
            b3.loop_passes = 3u;
            b3.dflash_kv = df_live;
            b3.dflash_kv_bytes = df_bytes;
            b3.dflash_kv_cap = 128u;
            b3.dflash_kv_planes = 10u;
            b3.dflash_kv_stride_slots = 136u;
            b3.dflash_tok_bytes = 2048u;
            b3.dflash_ctx_len = 128u;

            uint8_t *kv_live[IK2_NUM_VIRT_LAYERS], *kv_exp[IK2_NUM_VIRT_LAYERS];
            size_t   kv_bytes[IK2_NUM_VIRT_LAYERS];
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                bool is_f = ((vl % 6u) == 5u);
                uint32_t cap = is_f ? f_cap : s_cap;
                size_t ke = 8ull * cap * 128ull, se = 8ull * cap * 8ull;
                kv_bytes[vl] = 2u * ke + se;
                kv_live[vl] = (uint8_t *)calloc(1u, kv_bytes[vl]);
                kv_exp[vl]  = (uint8_t *)malloc(kv_bytes[vl]);
                for (size_t j = 0; j < kv_bytes[vl]; ++j) kv_live[vl][j] = (uint8_t)((vl * 17u + j * 31u) & 0xFFu);
                uint8_t *sb = sc_live + (size_t)vl * sconv_sz;
                b3.vl[vl].is_full_attn = is_f;
                b3.vl[vl].kv_cap = cap;
                b3.vl[vl].k_cache = kv_live[vl];
                b3.vl[vl].v_cache = kv_live[vl] + ke;
                b3.vl[vl].kv_scale = kv_live[vl] + 2u * ke;
                b3.vl[vl].attn_sconv = sb;
                b3.vl[vl].mlp_sconv  = sb + 3u * IK2_HIDDEN_DIM * sizeof(float);
                b3.vl[vl].k_sconv    = sb + 6u * IK2_HIDDEN_DIM * sizeof(float);
                b3.vl[vl].v_sconv    = sb + (6u * IK2_HIDDEN_DIM + 3u * 1024u) * sizeof(float);
            }
            for (size_t j = 0; j < IK2_NUM_VIRT_LAYERS * sconv_sz; ++j) sc_live[j] = (uint8_t)(j * 13u + 3u);
            for (size_t j = 0; j < df_bytes; ++j) df_live[j] = (uint8_t)(j * 7u + 11u);

            ik2_prefix_session_t ps;
            ik2_prefix_session_init(&ps);
            /* Save IK2PFX02 base at 256 tokens */
            assert(ik2_prefix_cache_save_session(&ps, pdir, ptoks, 256u, &b3) == 0);

            /* Advance 256 -> 320 (+64 tokens): mutate sconv4, wrapped SWA [0..64), wrapped DFlash2 [0..64), and Full-Attn [256..320) */
            for (size_t j = 0; j < IK2_NUM_VIRT_LAYERS * sconv_sz; ++j) sc_live[j] ^= 0x55u;
            for (uint32_t p = 0; p < 10u; ++p) {
                memset(df_live + (size_t)p * 136u * 2048u, (int)(0xA0u + p), 64u * 2048u);
            }
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                bool is_f = b3.vl[vl].is_full_attn;
                uint32_t cap = b3.vl[vl].kv_cap;
                uint32_t slo = is_f ? 256u : 0u;
                for (uint32_t h = 0; h < 8u; ++h) {
                    memset((uint8_t *)b3.vl[vl].k_cache + ((size_t)h * cap + slo) * 128u, 0xC3, 64u * 128u);
                    memset((uint8_t *)b3.vl[vl].v_cache + ((size_t)h * cap + slo) * 128u, 0xD4, 64u * 128u);
                    memset((uint8_t *)b3.vl[vl].kv_scale + ((size_t)h * cap + slo) * 8u,  0x3F, 64u * 8u);
                }
                memcpy(kv_exp[vl], kv_live[vl], kv_bytes[vl]);
            }
            memcpy(sc_exp, sc_live, IK2_NUM_VIRT_LAYERS * sconv_sz);
            memcpy(df_exp, df_live, df_bytes);

            /* Save +64-token IK2PFX03 incremental delta at 320 tokens */
            assert(ik2_prefix_cache_save_session(&ps, pdir, ptoks, 320u, &b3) == 0);

            /* Rewind 320 -> 256 via selective sparse-VMA bucket pread, then forward-apply 256 -> 320 (DELTA_FWD)! */
            ik2_pfx_restore_stats_t rst;
            uint32_t r_n = 0u;
            assert(ik2_prefix_cache_restore_session(&ps, pdir, ptoks, 256u, &b3, &r_n, &rst) == 0);
            assert(r_n == 256u && rst.mode == IK2_PFX_MODE_DELTA_TAIL);
            assert(ik2_prefix_cache_restore_session(&ps, pdir, ptoks, 320u, &b3, &r_n, &rst) == 0);
            assert(r_n == 320u && rst.mode == IK2_PFX_MODE_DELTA_FWD);
            assert(memcmp(sc_live, sc_exp, IK2_NUM_VIRT_LAYERS * sconv_sz) == 0);
            assert(memcmp(df_live, df_exp, df_bytes) == 0);

            /* Wipe all buffers to 0x00 and test COLD restore of 320 (base IK2PFX02 + IK2PFX03 delta chain)! */
            ik2_prefix_session_free(&ps);
            ik2_prefix_session_init(&ps);
            memset(sc_live, 0, IK2_NUM_VIRT_LAYERS * sconv_sz);
            memset(df_live, 0, df_bytes);
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) memset(kv_live[vl], 0, kv_bytes[vl]);

            assert(ik2_prefix_cache_restore_session(&ps, pdir, ptoks, 320u, &b3, &r_n, &rst) == 0);
            assert(r_n == 320u && rst.mode == IK2_PFX_MODE_COLD_MMAP);
            assert(memcmp(sc_live, sc_exp, IK2_NUM_VIRT_LAYERS * sconv_sz) == 0);
            assert(memcmp(df_live, df_exp, df_bytes) == 0);
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                if (b3.vl[vl].is_full_attn) {
                    size_t ke = 8ull * f_cap * 128ull;
                    for (uint32_t h = 0; h < 8u; ++h) {
                        assert(memcmp(kv_live[vl] + (size_t)h * f_cap * 128u,
                                      kv_exp[vl]  + (size_t)h * f_cap * 128u, 320u * 128u) == 0);
                        assert(memcmp(kv_live[vl] + ke + (size_t)h * f_cap * 128u,
                                      kv_exp[vl]  + ke + (size_t)h * f_cap * 128u, 320u * 128u) == 0);
                    }
                } else {
                    assert(memcmp(kv_live[vl], kv_exp[vl], kv_bytes[vl]) == 0);
                }
            }

            /* IK2MEMO1 MAC-certified deterministic continuation save, lookup, & tamper rejection */
            uint64_t mfp = ik2_prefix_memo_fingerprint(b3.model_fingerprint, 3u, 3u, false);
            uint32_t gtoks[64], got_g[64];
            for (uint32_t i = 0; i < 64u; ++i) gtoks[i] = 9000u + i;
            assert(ik2_prefix_memo_save(pdir, mfp, ptoks, 128u, gtoks, 64u, true) == 0);
            uint32_t got_n = 0u;
            bool got_eos = false;
            assert(ik2_prefix_memo_lookup(pdir, mfp, ptoks, 128u, got_g, 64u, &got_n, &got_eos) == 0);
            assert(got_n == 64u && got_eos && memcmp(gtoks, got_g, sizeof(gtoks)) == 0);
            /* Different loop_passes fingerprint must miss (-ENOENT) */
            uint64_t mfp2 = ik2_prefix_memo_fingerprint(b3.model_fingerprint, 3u, 2u, false);
            assert(ik2_prefix_memo_lookup(pdir, mfp2, ptoks, 128u, got_g, 64u, &got_n, &got_eos) == -ENOENT);

            ik2_prefix_session_free(&ps);
            ik2_prefix_cache_shutdown_pool();
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                free(kv_live[vl]);
                free(kv_exp[vl]);
            }
            free(sc_live); free(sc_exp); free(df_live); free(df_exp);
        }
        printf("[e2e] Wave-3 Kilofold Suite (COND_EXEC Retained-IB + IK2BPE02 + O(V) Radix + IK2SAM01/Relay + IK2PFX03 + IK2MEMO1) PASS\n");
    }

    /* ----------------------------------------------------------------------
     * Wave-5 / 5.5 Shifter-780M Learnings Runtime & PM4 Emission Suite:
     *   1. GPU context priority parsing & naming (VERY_LOW/LOW/NORMAL/HIGH)
     *   2. sconv4_dynamic_kv_fp8_append_m & sconv4_static_kv_fp8_append_m PM4 emission
     *   3. spec_conf_gate_cond + nested PKT3_COND_EXEC GPU confidence gate emission
     * -------------------------------------------------------------------- */
    {
        assert(gfx_parse_priority("very_low") == GFX_CTX_PRIO_VERY_LOW);
        assert(gfx_parse_priority("low") == GFX_CTX_PRIO_LOW);
        assert(gfx_parse_priority("LOW") == GFX_CTX_PRIO_LOW);
        assert(gfx_parse_priority("normal") == GFX_CTX_PRIO_NORMAL);
        assert(gfx_parse_priority("high") == GFX_CTX_PRIO_HIGH);
        assert(gfx_parse_priority("unknown_val") == GFX_CTX_PRIO_LOW);
        assert(gfx_parse_priority(NULL) == GFX_CTX_PRIO_LOW);
        assert(strcmp(gfx_priority_name(GFX_CTX_PRIO_VERY_LOW), "very_low") == 0);
        assert(strcmp(gfx_priority_name(GFX_CTX_PRIO_LOW), "low") == 0);
        assert(strcmp(gfx_priority_name(GFX_CTX_PRIO_NORMAL), "normal") == 0);
        assert(strcmp(gfx_priority_name(GFX_CTX_PRIO_HIGH), "high") == 0);

        uint32_t w5_ib_buf[2048];
        pm4_ib_t w5_ib;
        pm4_ib_init(&w5_ib, w5_ib_buf, 2048u);

        ik2_kernels_t wk;
        memset(&wk, 0, sizeof(wk));
        wk.k_sconv4_dynamic_kv_fp8_append_m.code_bo.gpu_va = 0x55550000ull;
        wk.k_sconv4_dynamic_kv_fp8_append_m.vgprs = 48u;
        wk.k_sconv4_dynamic_kv_fp8_append_m.sgprs = 48u;
        wk.k_sconv4_dynamic_kv_fp8_append_m.user_sgprs = 16u;
        wk.k_sconv4_dynamic_kv_fp8_append_m.needs_tgid_y = true;
        wk.k_sconv4_static_kv_fp8_append_m.code_bo.gpu_va = 0x55560000ull;
        wk.k_sconv4_static_kv_fp8_append_m.vgprs = 48u;
        wk.k_sconv4_static_kv_fp8_append_m.sgprs = 48u;
        wk.k_sconv4_static_kv_fp8_append_m.user_sgprs = 14u;
        wk.k_sconv4_static_kv_fp8_append_m.needs_tgid_y = true;
        wk.k_spec_conf_gate_cond.code_bo.gpu_va = 0x66660000ull;
        wk.k_spec_conf_gate_cond.vgprs = 16u;
        wk.k_spec_conf_gate_cond.sgprs = 24u;
        wk.k_spec_conf_gate_cond.user_sgprs = 8u;

        size_t len0 = w5_ib.count;
        ik2_emit_sconv4_dynamic_kv_fp8_append_m(
            &w5_ib, &wk,
            0x100000ull, 0x200000ull, 0x300000ull, 0x400000ull,
            0x500000ull, 0x600000ull,
            14u, 2048u, 19u, 8u, 4u, 0x41200000u, true);
        assert(w5_ib.count > len0 && !w5_ib.overflow);

        size_t len1 = w5_ib.count;
        ik2_emit_sconv4_static_kv_fp8_append_m(
            &w5_ib, &wk,
            0x100000ull, 0x200000ull, 0x400000ull,
            0x500000ull, 0x600000ull,
            14u, 1024u, 19u, 8u, 2u | 4u, 1u, false);
        assert(w5_ib.count > len1 && !w5_ib.overflow);

        /* Test nested spec_conf_gate_cond + PKT3_COND_EXEC emission (zero CPU sync) */
        size_t len2 = w5_ib.count;
        ik2_emit_spec_conf_gate_cond(&w5_ib, &wk, 0x700000ull, 0x701000ull, 0u, 0.35f, true);
        assert(w5_ib.count > len2 && !w5_ib.overflow);
        size_t cond_outer = pm4_emit_cond_exec_begin(&w5_ib, 0x701000ull);
        ik2_emit_spec_conf_gate_cond(&w5_ib, &wk, 0x700000ull, 0x701040ull, 1u, 0.45f, true);
        size_t cond_inner = pm4_emit_cond_exec_begin(&w5_ib, 0x701040ull);
        ik2_emit_spec_conf_gate_cond(&w5_ib, &wk, 0x700000ull, 0x701080ull, 2u, 0.50f, true);
        pm4_emit_cond_exec_end(&w5_ib, cond_inner);
        pm4_emit_cond_exec_end(&w5_ib, cond_outer);
        assert(!w5_ib.overflow);
        assert(((w5_ib.dwords[cond_outer - 4u] >> 8) & 0xFFu) == 0x22u);
        assert(((w5_ib.dwords[cond_inner - 4u] >> 8) & 0xFFu) == 0x22u);
        assert(w5_ib.dwords[cond_outer] > w5_ib.dwords[cond_inner]);
        printf("[e2e] Wave-5.5 Shifter-Learnings Suite (Priority + Fused Dyn/Stat KV-FP8 SConv + Nested COND_EXEC) PASS\n");
    }

    /* ----------------------------------------------------------------------
     * P2 Prefill/Long-Context/Sparse-KV Runtime Unit Tests:
     *   1. ik2_tree_splitk_mode & ik2_tree_splitk_splits boundary tiers (16/32/128/4096)
     *   2. prefix_cache sparse full-attn slab <-> flat roundtrip + IK2PFX03 delta across slab boundary
     * -------------------------------------------------------------------- */
    {
        /* 1. Tree Split-K adaptive tier boundaries */
        assert(ik2_tree_splitk_mode(0u, 8u) == 0u);
        assert(ik2_tree_splitk_mode(15u, 8u) == 0u);
        assert(ik2_tree_splitk_mode(16u, 8u) == 1u);
        assert(ik2_tree_splitk_mode(31u, 8u) == 1u);
        assert(ik2_tree_splitk_mode(32u, 8u) == 2u);
        assert(ik2_tree_splitk_mode(127u, 8u) == 2u);
        assert(ik2_tree_splitk_mode(128u, 8u) == 3u);
        assert(ik2_tree_splitk_mode(4087u, 8u) == 3u);
        assert(ik2_tree_splitk_mode(4088u, 8u) == 4u);
        assert(ik2_tree_splitk_mode(4096u, 8u) == 4u);
        assert(ik2_tree_splitk_splits(0u, false) == 0u && ik2_tree_splitk_splits(0u, true) == 0u);
        assert(ik2_tree_splitk_splits(1u, false) == 1u && ik2_tree_splitk_splits(1u, true) == 1u);
        assert(ik2_tree_splitk_splits(2u, false) == 4u && ik2_tree_splitk_splits(2u, true) == 4u);
        assert(ik2_tree_splitk_splits(3u, false) == 8u && ik2_tree_splitk_splits(3u, true) == 8u);
        assert(ik2_tree_splitk_splits(4u, false) == 8u && ik2_tree_splitk_splits(4u, true) == 16u);

        /* 2. Prefix cache sparse full-attn slab <-> flat byte-exact parity + IK2PFX03 cross-slab delta */
        const char *spdir = "test_pfx_sparse_p2_tmp";
        uint32_t stoks[256];
        for (uint32_t i = 0u; i < 256u; ++i) stoks[i] = 500u + i * 11u;
        const uint32_t f_cap = 320u, s_cap = 128u, slab_toks = 64u, n_slabs = 5u, n_full = 8u;
        const size_t sconv_sz = (6u * IK2_HIDDEN_DIM + 6u * 1024u) * sizeof(float);
        const size_t k_slice = (size_t)slab_toks * IK2_HEAD_DIM;
        const size_t s_slice = (size_t)slab_toks * 2u * sizeof(float);
        const size_t n_fh    = (size_t)n_full * IK2_KV_HEADS;
        const size_t slab_bytes = 2u * n_fh * k_slice + n_fh * s_slice;

        uint8_t *sc_flat = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, sconv_sz);
        uint8_t *sc_sp   = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, sconv_sz);
        uint8_t *kv_flat[IK2_NUM_VIRT_LAYERS], *kv_swa_sp[IK2_NUM_VIRT_LAYERS];
        void    *slab_ptrs[5];
        for (uint32_t s = 0u; s < n_slabs; ++s) slab_ptrs[s] = calloc(1u, slab_bytes);

        ik2_prefix_binding_t bf, bs;
        memset(&bf, 0, sizeof(bf)); memset(&bs, 0, sizeof(bs));
        bf.model_fingerprint = bs.model_fingerprint = 0x1122334455667788ull;
        bf.loop_passes = bs.loop_passes = 3u;
        uint32_t full_idx = 0u;
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            bool is_f = ((vl % 6u) == 5u);
            uint32_t cap = is_f ? f_cap : s_cap;
            size_t ke = 8ull * cap * 128ull, se = 8ull * cap * 8ull;
            kv_flat[vl]   = (uint8_t *)calloc(1u, 2u * ke + se);
            kv_swa_sp[vl] = is_f ? NULL : (uint8_t *)calloc(1u, 2u * ke + se);
            for (size_t j = 0; j < 2u * ke + se; ++j) kv_flat[vl][j] = (uint8_t)((vl * 29u + j * 13u + 7u) & 0xFFu);

            uint8_t *sbf = sc_flat + (size_t)vl * sconv_sz;
            uint8_t *sbs = sc_sp   + (size_t)vl * sconv_sz;
            bf.vl[vl].is_full_attn = bs.vl[vl].is_full_attn = is_f;
            bf.vl[vl].kv_cap = bs.vl[vl].kv_cap = cap;
            bf.vl[vl].k_cache = kv_flat[vl];
            bf.vl[vl].v_cache = kv_flat[vl] + ke;
            bf.vl[vl].kv_scale = kv_flat[vl] + 2u * ke;
            bf.vl[vl].attn_sconv = sbf;
            bf.vl[vl].mlp_sconv  = sbf + 3u * IK2_HIDDEN_DIM * sizeof(float);
            bf.vl[vl].k_sconv    = sbf + 6u * IK2_HIDDEN_DIM * sizeof(float);
            bf.vl[vl].v_sconv    = sbf + (6u * IK2_HIDDEN_DIM + 3u * 1024u) * sizeof(float);
            bs.vl[vl].attn_sconv = sbs;
            bs.vl[vl].mlp_sconv  = sbs + 3u * IK2_HIDDEN_DIM * sizeof(float);
            bs.vl[vl].k_sconv    = sbs + 6u * IK2_HIDDEN_DIM * sizeof(float);
            bs.vl[vl].v_sconv    = sbs + (6u * IK2_HIDDEN_DIM + 3u * 1024u) * sizeof(float);
            if (is_f) {
                bs.vl[vl].slab_cpus       = slab_ptrs;
                bs.vl[vl].slab_tokens     = slab_toks;
                bs.vl[vl].slab_count      = n_slabs;
                bs.vl[vl].full_layer_idx  = full_idx++;
                bs.vl[vl].num_full_layers = n_full;
            } else {
                bs.vl[vl].k_cache  = kv_swa_sp[vl];
                bs.vl[vl].v_cache  = kv_swa_sp[vl] + ke;
                bs.vl[vl].kv_scale = kv_swa_sp[vl] + 2u * ke;
            }
        }
        assert(full_idx == n_full);
        for (size_t j = 0; j < IK2_NUM_VIRT_LAYERS * sconv_sz; ++j) sc_flat[j] = (uint8_t)((j * 17u + 5u) & 0xFFu);

        /* Save 192 tokens (3 full slabs) from FLAT binding, cold-restore into SPARSE binding! */
        ik2_prefix_session_t ps_f, ps_s;
        ik2_prefix_session_init(&ps_f);
        ik2_prefix_session_init(&ps_s);
        assert(ik2_prefix_cache_save_session(&ps_f, spdir, stoks, 192u, &bf) == 0);
        uint32_t r_n = 0u;
        ik2_pfx_restore_stats_t rst;
        assert(ik2_prefix_cache_restore_session(&ps_s, spdir, stoks, 192u, &bs, &r_n, &rst) == 0);
        assert(r_n == 192u && memcmp(sc_sp, sc_flat, IK2_NUM_VIRT_LAYERS * sconv_sz) == 0);
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            if (!bf.vl[vl].is_full_attn) {
                size_t ke = 8ull * s_cap * 128ull, se = 8ull * s_cap * 8ull;
                assert(memcmp(kv_swa_sp[vl], kv_flat[vl], 2u * ke + se) == 0);
            } else {
                uint32_t fl = bs.vl[vl].full_layer_idx;
                size_t ke = 8ull * f_cap * 128ull;
                for (uint32_t h = 0u; h < 8u; ++h) {
                    size_t idx = (size_t)fl * 8u + h;
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        const uint8_t *sp = (const uint8_t *)slab_ptrs[s];
                        const uint8_t *fk = kv_flat[vl] + ((size_t)h * f_cap + s * slab_toks) * 128u;
                        const uint8_t *fv = kv_flat[vl] + ke + ((size_t)h * f_cap + s * slab_toks) * 128u;
                        const uint8_t *fs = kv_flat[vl] + 2u * ke + ((size_t)h * f_cap + s * slab_toks) * 8u;
                        assert(memcmp(sp + idx * k_slice, fk, k_slice) == 0);
                        assert(memcmp(sp + n_fh * k_slice + idx * k_slice, fv, k_slice) == 0);
                        assert(memcmp(sp + 2u * n_fh * k_slice + idx * s_slice, fs, s_slice) == 0);
                    }
                }
            }
        }

        /* Mutate tokens [192..256) (slab 3!) in SPARSE binding + save IK2PFX03 delta -> restore into wiped FLAT! */
        for (size_t j = 0; j < IK2_NUM_VIRT_LAYERS * sconv_sz; ++j) sc_sp[j] ^= 0x3Cu;
        memset(slab_ptrs[3], 0x5A, slab_bytes);
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            if (!bs.vl[vl].is_full_attn) {
                for (uint32_t h = 0u; h < 8u; ++h) {
                    memset((uint8_t *)bs.vl[vl].k_cache + ((size_t)h * s_cap + 64u) * 128u, 0x6B, 64u * 128u);
                    memset((uint8_t *)bs.vl[vl].v_cache + ((size_t)h * s_cap + 64u) * 128u, 0x7C, 64u * 128u);
                    memset((uint8_t *)bs.vl[vl].kv_scale + ((size_t)h * s_cap + 64u) * 8u, 0x41, 64u * 8u);
                }
            }
        }
        assert(ik2_prefix_cache_save_session(&ps_s, spdir, stoks, 256u, &bs) == 0);

        ik2_prefix_session_free(&ps_f);
        ik2_prefix_session_init(&ps_f);
        memset(sc_flat, 0, IK2_NUM_VIRT_LAYERS * sconv_sz);
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            uint32_t cap = bf.vl[vl].kv_cap;
            memset(kv_flat[vl], 0, 8ull * cap * (256ull + 8ull));
        }
        assert(ik2_prefix_cache_restore_session(&ps_f, spdir, stoks, 256u, &bf, &r_n, &rst) == 0);
        assert(r_n == 256u && memcmp(sc_flat, sc_sp, IK2_NUM_VIRT_LAYERS * sconv_sz) == 0);
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            if (!bf.vl[vl].is_full_attn) {
                size_t ke = 8ull * s_cap * 128ull, se = 8ull * s_cap * 8ull;
                assert(memcmp(kv_flat[vl], kv_swa_sp[vl], 2u * ke + se) == 0);
            } else {
                uint32_t fl = bs.vl[vl].full_layer_idx;
                size_t ke = 8ull * f_cap * 128ull;
                for (uint32_t h = 0u; h < 8u; ++h) {
                    size_t idx = (size_t)fl * 8u + h;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint8_t *sp = (const uint8_t *)slab_ptrs[s];
                        const uint8_t *fk = kv_flat[vl] + ((size_t)h * f_cap + s * slab_toks) * 128u;
                        const uint8_t *fv = kv_flat[vl] + ke + ((size_t)h * f_cap + s * slab_toks) * 128u;
                        const uint8_t *fs = kv_flat[vl] + 2u * ke + ((size_t)h * f_cap + s * slab_toks) * 8u;
                        assert(memcmp(fk, sp + idx * k_slice, k_slice) == 0);
                        assert(memcmp(fv, sp + n_fh * k_slice + idx * k_slice, k_slice) == 0);
                        assert(memcmp(fs, sp + 2u * n_fh * k_slice + idx * s_slice, s_slice) == 0);
                    }
                }
            }
        }

        ik2_prefix_session_free(&ps_f);
        ik2_prefix_session_free(&ps_s);
        ik2_prefix_cache_shutdown_pool();
        for (uint32_t s = 0u; s < n_slabs; ++s) free(slab_ptrs[s]);
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            free(kv_flat[vl]);
            free(kv_swa_sp[vl]);
        }
        free(sc_flat);
        free(sc_sp);
        printf("[e2e] P2 Prefill/Long-Ctx Suite (Tree Split-K Tiers + Sparse Full-Attn KV Prefix Save/Delta/Restore) PASS\n");
    }

    /* P3 Suite: safetensors __metadata__, runtime model_arch_t (Inkling-2 + Qwen4), .tiktoken, IK2LH01 & IK2DV01 */
    {
        /* 1. Synthetic safetensors with __metadata__ + .mul1 marker + MTP head */
        const char *meta_st_path = "test_p3_meta.safetensors";
        const char *hdr_json =
            "{\"__metadata__\":{\"format\":\"pt\",\"codebook\":\"mul1\",\"quant_method\":\"exl3\"},"
            "\"model.layers.0.mlp.experts.0.down_proj.mul1\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[0,4]},"
            "\"mtp.layers.0.eh_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[4,36]}}";
        uint64_t hlen = (uint64_t)strlen(hdr_json);
        FILE *sf = fopen(meta_st_path, "wb");
        assert(sf != NULL);
        fwrite(&hlen, 8, 1, sf);
        fwrite(hdr_json, 1, (size_t)hlen, sf);
        uint32_t mul1_val = 0x83DCD12Du;
        fwrite(&mul1_val, 4, 1, sf);
        uint16_t mtp_w[16] = {0};
        fwrite(mtp_w, 2, 16, sf);
        fclose(sf);

        st_file_t st_m;
        assert(st_open(&st_m, meta_st_path) == 0);
        assert(st_meta_find(&st_m, "codebook") != NULL && strcmp(st_meta_find(&st_m, "codebook"), "mul1") == 0);
        assert(st_meta_find(&st_m, "quant_method") != NULL && strcmp(st_meta_find(&st_m, "quant_method"), "exl3") == 0);
        assert(st_advise_random(&st_m) == 0);

        ik2_model_arch_t q4;
        ik2_model_arch_init_inkling2_default(&q4);
        const char *q4_cfg =
            "{\"model_type\":\"qwen4_moe\",\"hidden_size\":2048,\"num_hidden_layers\":40,"
            "\"vocab_size\":151936,\"num_attention_heads\":32,\"num_key_value_heads\":4,"
            "\"n_routed_experts\":128,\"num_experts_per_tok\":8,\"qsa_topk\":16,\"qsa_block_size\":64,"
            "\"num_nextn_predict_layers\":1,\"engram_vocab_size\":524288,\"engram_dim\":2048,"
            "\"quantization_config\":{\"quant_method\":\"exl3\",\"codebook\":\"mul1\",\"bits_per_weight\":2.5}}";
        assert(ik2_model_arch_parse_config_json(&q4, q4_cfg, strlen(q4_cfg)) == 0);
        ik2_model_arch_probe_shard(&q4, &st_m);
        assert(q4.family == IK2_ARCH_QWEN4_MOE);
        assert(q4.codebook == IK2_CODEBOOK_MUL1 && q4.mul1_mult == 0x83DCD12Du);
        assert(q4.has_qsa && q4.qsa_topk == 16u && q4.qsa_block_size == 64u);
        assert(q4.num_nextn_predict_layers == 1u && q4.has_engram && q4.engram_vocab_size == 524288u);
        assert(strcmp(q4.tensor_prefix, "model.") == 0);
        char sum_buf[256];
        ik2_model_arch_summary(&q4, sum_buf, sizeof(sum_buf));
        assert(strstr(sum_buf, "mul1") != NULL && strstr(sum_buf, "+QSA") != NULL && strstr(sum_buf, "+Engram") != NULL);
        st_close(&st_m);
        remove(meta_st_path);

        /* 2. .tiktoken base64-rank loader + exact byte_pair_merge roundtrip */
        const char *tk_path = "test_p3.tiktoken";
        FILE *tf = fopen(tk_path, "wb");
        assert(tf != NULL);
        /* Base64 single bytes for 'h','e','l','o',' ','w','r','d' + BPE merge chain he->hel->hell->hello */
        fprintf(tf, "aA== 0\nZQ== 1\nbA== 2\nbw== 3\nIA== 4\ndw== 5\ncg== 6\nZA== 7\n"
                    "aGU= 8\naGVs 9\naGVsbA== 10\naGVsbG8= 11\nbGw= 12\nbG8= 13\nd28= 14\nd29y 15\n");
        fclose(tf);
        const char *sp_s[1] = { "<|im_end|>" };
        const uint32_t sp_id[1] = { 16u };
        bpe_tokenizer_t tk;
        assert(bpe_load_tiktoken(&tk, tk_path, sp_s, sp_id, 1u) == 0);
        assert(tk.is_tiktoken && tk.vocab_size == 17u && tk.eos_id == 16u);
        uint32_t tids[32];
        int nt = bpe_encode(&tk, "hello<|im_end|>", tids, 32u);
        assert(nt == 2 && tids[0] == 11u && tids[1] == 16u);
        char dec[64];
        size_t dl = bpe_decode_batch(&tk, tids, (size_t)nt, dec, sizeof(dec));
        assert(dl == 15u && strcmp(dec, "hello<|im_end|>") == 0);
        bpe_free(&tk);
        remove(tk_path);

        /* 3. IK2LH01 calibration & IK2DV01 bilingual draft vocab C loaders + CRC32 tamper rejection */
        const char *lh_path = "test_p3.ik2lh01";
        uint8_t lh_payload[24];
        uint32_t lh_pl = 9u, lh_mid = 4u;
        float lh_gs = 1.0f / 64.0f, lh_al = 0.92f, lh_rm = 1.02f, lh_sq = 22.4f;
        memcpy(lh_payload + 0, &lh_pl, 4); memcpy(lh_payload + 4, &lh_mid, 4);
        memcpy(lh_payload + 8, &lh_gs, 4); memcpy(lh_payload + 12, &lh_al, 4);
        memcpy(lh_payload + 16, &lh_rm, 4); memcpy(lh_payload + 20, &lh_sq, 4);
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < sizeof(lh_payload); ++i) {
            crc ^= lh_payload[i];
            for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        }
        crc = ~crc;
        uint8_t lh_hdr[32] = { 'I','K','2','L','H','0','1','\0' };
        uint32_t v1 = 1u, n1 = 1u, s48 = 48u, fl3 = 3u, z0 = 0u;
        memcpy(lh_hdr + 8, &v1, 4); memcpy(lh_hdr + 12, &n1, 4); memcpy(lh_hdr + 16, &s48, 4);
        memcpy(lh_hdr + 20, &fl3, 4); memcpy(lh_hdr + 24, &crc, 4); memcpy(lh_hdr + 28, &z0, 4);
        FILE *lf = fopen(lh_path, "wb");
        assert(lf != NULL);
        fwrite(lh_hdr, 1, 32, lf); fwrite(lh_payload, 1, sizeof(lh_payload), lf);
        fclose(lf);
        ik2_nvfp4_calib_t cal;
        assert(ik2_load_nvfp4_calib(&cal, lh_path) == 0);
        assert(cal.loaded && cal.has_mat[9][4] && fabsf(cal.repack_gs[9][4] - lh_gs) < 1e-6f);
        assert(fabsf(cal.clip_alpha[9][4] - 0.92f) < 1e-6f && fabsf(cal.rms_match[9][4] - 1.02f) < 1e-6f);
        remove(lh_path);

        const char *dv_path = "test_p3.ik2dv01";
        uint32_t dv_ids[4] = { 10u, 25u, 700u, 900u };
        uint32_t dv_crc = 0xFFFFFFFFu;
        const uint8_t *dv_b = (const uint8_t *)dv_ids;
        for (size_t i = 0; i < sizeof(dv_ids); ++i) {
            dv_crc ^= dv_b[i];
            for (int b = 0; b < 8; ++b) dv_crc = (dv_crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(dv_crc & 1u));
        }
        dv_crc = ~dv_crc;
        uint8_t dv_hdr[32] = { 'I','K','2','D','V','0','1','\0' };
        uint32_t vsz = 1024u, slsz = 4u, pcjk = 2u, psb = 2u;
        memcpy(dv_hdr + 8, &v1, 4); memcpy(dv_hdr + 12, &vsz, 4); memcpy(dv_hdr + 16, &slsz, 4);
        memcpy(dv_hdr + 20, &pcjk, 4); memcpy(dv_hdr + 24, &psb, 4); memcpy(dv_hdr + 28, &dv_crc, 4);
        FILE *dfp = fopen(dv_path, "wb");
        assert(dfp != NULL);
        fwrite(dv_hdr, 1, 32, dfp); fwrite(dv_ids, 4, 4, dfp);
        fclose(dfp);
        uint32_t *loaded_ids = NULL, loaded_cnt = 0u, loaded_cjk = 0u;
        assert(ik2_load_draft_vocab_sidecar(dv_path, 1024u, &loaded_ids, &loaded_cnt, &loaded_cjk) == 0);
        assert(loaded_cnt == 4u && loaded_cjk == 2u && loaded_ids[2] == 700u);
        assert(ik2_checkpoint_override_shortlist(&ckpt, NULL, &rt, loaded_ids, loaded_cnt) == 0);
        assert(rt.shortlist_size == 4u && ckpt.shortlist_ids_cpu[3] == 900u);
        free(loaded_ids);
        remove(dv_path);
        printf("[e2e] P3 Multi-Model Suite (safetensors __metadata__, Qwen4 arch/mul1/QSA/MTP, .tiktoken, IK2LH01 & IK2DV01) PASS\n");
    }

    /* ----------------------------------------------------------------------
     * P4 Lossless Levers Suite:
     *   1. Retained-DFlash2-IB (S9) dword-for-dword bit-exact parity vs fresh emit
     *      across (n_prefix=1,2) x (kv_f16=true,false) x (mask_cached=true,false)
     * -------------------------------------------------------------------- */
    {
        ik2_kernels_t dk;
        memset(&dk, 0, sizeof(dk));
        gfx_kernel_t *all_dk = (gfx_kernel_t *)&dk;
        for (size_t ki = 0; ki < sizeof(dk) / sizeof(gfx_kernel_t); ++ki) {
            all_dk[ki].code_bo.bo_handle = (void *)(uintptr_t)(0x400u + ki);
            all_dk[ki].code_bo.gpu_va    = 0x10000000ull + (uint64_t)ki * 0x1000ull;
        }
        ik2_runtime_t drt = rt;
        drt.vocab_size         = 201088u;
        drt.embed_trellis_va   = 0x20000000ull;
        drt.embed_suh_va       = 0x20100000ull;
        drt.embed_svh_va       = 0x20200000ull;
        drt.embed_norm_va      = 0x20300000ull;
        drt.lm_head_fp8_va     = 0x21000000ull;
        drt.lm_head_scale_va   = 0x22000000ull;
        drt.shortlist_ids_va   = 0x23000000ull;
        drt.shortlist_size     = 32768u;
        drt.logits_out_va      = 0x24000000ull;
        drt.logits_stats_va    = 0x25000000ull;
        drt.dflash_kv_va       = 0x30000000ull;
        drt.dflash_kv_cap      = 2048u;

        ik2_dflash2_weights_t dw;
        memset(&dw, 0, sizeof(dw));
        dw.loaded              = true;
        dw.hidden_norm_va      = 0x40001000ull;
        dw.final_norm_va       = 0x40002000ull;
        dw.selector_hidden_proj.w_va = 0x40003000ull;
        dw.selector_hidden_proj.s_va = 0x40004000ull;
        dw.selector_hidden_proj.scale2_bits = 0x3F800000u;
        for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
            uint64_t b = 0x41000000ull + (uint64_t)l * 0x100000ull;
            dw.layers[l].in_norm_va        = b + 0x0100ull;
            dw.layers[l].post_norm_va      = b + 0x0200ull;
            dw.layers[l].q_norm_va         = b + 0x0300ull;
            dw.layers[l].k_norm_va         = b + 0x0400ull;
            dw.layers[l].attn_conv_base_va = b + 0x0500ull;
            dw.layers[l].attn_conv_proj_va = b + 0x0600ull;
            dw.layers[l].mlp_conv_base_va  = b + 0x0700ull;
            dw.layers[l].mlp_conv_proj_va  = b + 0x0800ull;
            dw.layers[l].q_proj.w_va = b + 0x1000ull; dw.layers[l].q_proj.s_va = b + 0x1800ull; dw.layers[l].q_proj.scale2_bits = 0x3F800000u;
            dw.layers[l].k_proj.w_va = b + 0x2000ull; dw.layers[l].k_proj.s_va = b + 0x2800ull; dw.layers[l].k_proj.scale2_bits = 0x3F800000u;
            dw.layers[l].v_proj.w_va = b + 0x3000ull; dw.layers[l].v_proj.s_va = b + 0x3800ull; dw.layers[l].v_proj.scale2_bits = 0x3F800000u;
            dw.layers[l].o_proj.w_va = b + 0x4000ull; dw.layers[l].o_proj.s_va = b + 0x4800ull; dw.layers[l].o_proj.scale2_bits = 0x3F800000u;
            dw.layers[l].gate_proj.w_va = b + 0x5000ull; dw.layers[l].gate_proj.s_va = b + 0x5800ull; dw.layers[l].gate_proj.scale2_bits = 0x3F800000u;
            dw.layers[l].up_proj.w_va   = b + 0x6000ull; dw.layers[l].up_proj.s_va   = b + 0x6800ull; dw.layers[l].up_proj.scale2_bits   = 0x3F800000u;
            dw.layers[l].down_proj.w_va = b + 0x7000ull; dw.layers[l].down_proj.s_va = b + 0x7800ull; dw.layers[l].down_proj.scale2_bits = 0x3F800000u;
        }
        uint32_t *buf_ret = (uint32_t *)calloc(16384u, sizeof(uint32_t));
        uint32_t *buf_ref = (uint32_t *)calloc(16384u, sizeof(uint32_t));
        assert(buf_ret && buf_ref);
        uint64_t df_scr = 0x50000000ull;
        for (int kv16 = 0; kv16 <= 1; ++kv16) {
            for (int mc = 0; mc <= 1; ++mc) {
                for (uint32_t npfx = 1u; npfx <= 2u; ++npfx) {
                    drt.dflash_kv_is_f16   = (kv16 != 0);
                    drt.dflash_mask_cached = (mc != 0);
                    uint32_t t0[2] = { 101u, 202u };
                    uint32_t t1[2] = { 9981u, 42424u };
                    ik2_retained_df2_ib_t ret_df;
                    assert(ik2_build_retained_df2_ib(&ret_df, buf_ret, 16384u, &dk, &drt, &dw, df_scr,
                                                     t0, npfx, 17u, 16u, 8u, true) == 0);
                    ik2_patch_retained_df2_ib(&ret_df, &drt, t1, 319u, 305u);

                    pm4_ib_t ref_ib;
                    pm4_ib_init(&ref_ib, buf_ref, 16384u);
                    if (npfx == 1u) {
                        assert(ik2_emit_dflash2_block_conv1ib(&ref_ib, &dk, &drt, &dw, df_scr,
                                                              t1[0], 319u, 305u, 8u, true) == 0);
                    } else {
                        assert(ik2_emit_dflash2_block_conv1ib_prefix(&ref_ib, &dk, &drt, &dw, df_scr,
                                                                     t1, 2u, 319u, 305u, 8u, true) == 0);
                    }
                    assert(ret_df.ib.count == ref_ib.count);
                    assert(memcmp(ret_df.ib.dwords, ref_ib.dwords, ref_ib.count * sizeof(uint32_t)) == 0);
                }
            }
        }
        free(buf_ref);
        free(buf_ret);
        printf("[e2e] P4 Retained-DFlash2-IB (S9) 8/8 configs dword-for-dword bit-exact PASS\n");
    }

    /* Stage 1 U08: C2 --ecache-mb 2048 (655 slots) LFU+age+first-touch-bypass vs plain LRU check */
    {
        const uint32_t num_slots = (2048u * 1024u) / 3200u; /* 655 slots @ 3.125 MiB */
        ik2_expert_cache_t lfu_c;
        assert(ik2_expert_cache_init(&lfu_c, NULL, num_slots) == 0);
        int32_t  *lru_tag = (int32_t *)malloc((size_t)num_slots * sizeof(int32_t));
        uint64_t *lru_ts  = (uint64_t *)calloc((size_t)num_slots, sizeof(uint64_t));
        assert(lru_tag && lru_ts);
        for (uint32_t i = 0; i < num_slots; ++i) lru_tag[i] = -1;
        uint64_t lru_hits = 0, lru_misses = 0, lru_tick = 0;
        uint32_t rng = 0x12345678u;
        for (uint32_t tok = 0; tok < 120u; ++tok) {
            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                uint32_t pl = (vl < 6u) ? vl : ((vl < 42u) ? (6u + ((vl - 6u) % 12u)) : (18u + (vl - 42u)));
                uint64_t p_lfu = ++lfu_c.tick;
                uint64_t p_lru = ++lru_tick;
                for (uint32_t k = 0; k < IK2_TOP_K; ++k) {
                    rng = rng * 1664525u + 1013904223u;
                    uint32_t e;
                    if (k < 5u) {
                        /* Hot core set: 24 experts per layer (24 * 24 = 576 < 647 LFU slots!) */
                        e = (rng >> 16) % 24u;
                    } else {
                        /* 1-off / cold tail experts across remaining 104 experts */
                        e = 24u + ((rng >> 16) % 104u);
                    }
                    bool hit = false;
                    int32_t s = ik2_expert_cache_select_slot(&lfu_c, pl, e, p_lfu, &hit);
                    assert(s >= 0 && (uint32_t)s < num_slots);
                    if (!hit) {
                        lfu_c.slot_tag[s]  = (int32_t)((pl << 8) | e);
                        lfu_c.slot_lru[s]  = p_lfu;
                        lfu_c.slot_freq[s] = lfu_c.touch_count[pl][e];
                        lfu_c.misses++;
                    }
                    /* Plain LRU baseline */
                    int32_t tag = (int32_t)((pl << 8) | e);
                    int32_t h = -1;
                    for (uint32_t i = 0; i < num_slots; ++i) {
                        if (lru_tag[i] == tag) { h = (int32_t)i; break; }
                    }
                    if (h >= 0) {
                        lru_ts[h] = p_lru;
                        lru_hits++;
                    } else {
                        uint32_t vic = 0; uint64_t best = UINT64_MAX;
                        for (uint32_t i = 0; i < num_slots; ++i) {
                            if (lru_tag[i] < 0 && lru_ts[i] != p_lru) { vic = i; break; }
                            if (lru_ts[i] < best && lru_ts[i] != p_lru) { best = lru_ts[i]; vic = i; }
                        }
                        lru_tag[vic] = tag;
                        lru_ts[vic]  = p_lru;
                        lru_misses++;
                    }
                }
            }
        }
        double lfu_rate = 100.0 * (double)lfu_c.hits / (double)(lfu_c.hits + lfu_c.misses);
        double lru_rate = 100.0 * (double)lru_hits / (double)(lru_hits + lru_misses);
        double rel_gain = (lru_rate > 0.0) ? (100.0 * (lfu_rate - lru_rate) / lru_rate) : 0.0;
        printf("[e2e] Stage 1 U08 C2 ecache-2048MiB (%u slots): LFU+bypass=%.2f%% vs LRU=%.2f%% (+%.2fpp / +%.1f%% rel, bypass=%llu) PASS\n",
               num_slots, lfu_rate, lru_rate, lfu_rate - lru_rate, rel_gain, (unsigned long long)lfu_c.bypass_stages);
        fflush(stdout);
        assert(lfu_rate - lru_rate >= 10.0 && rel_gain >= 18.0);
        free(lru_tag);
        free(lru_ts);
        ik2_expert_cache_free(&lfu_c);
    }

    /* Stage 3 (U17): 3-Pass Causal Staggered Loop Pipeline (M=384, +0 B) & B=3 Swarm Decode Verification */
    {
        ik2_kernels_t sk;
        memset(&sk, 0, sizeof(sk));
        void *dummy_bo = (void *)0x1u;
        sk.k_rmsnorm_bf16w_m.code_bo.bo_handle                 = dummy_bo;
        sk.k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle        = dummy_bo;
        sk.k_block_fp8_gemm_pk16max.code_bo.bo_handle          = dummy_bo;
        sk.k_block_fp8_gemm_dp4a_64x128.code_bo.bo_handle      = dummy_bo;
        sk.k_l2clip_kv_append_fp8_m.code_bo.bo_handle          = dummy_bo;
        sk.k_l2clip_rel_bias_proj_m.code_bo.bo_handle          = dummy_bo;
        sk.k_sconv4_kv_dual_fp8_append_m.code_bo.bo_handle     = dummy_bo;
        sk.k_sconv4_static_m.code_bo.bo_handle                 = dummy_bo;
        sk.k_sconv4_static_res_m.code_bo.bo_handle             = dummy_bo;
        sk.k_sconv4_dynamic_kv_m.code_bo.bo_handle             = dummy_bo;
        sk.k_flash_attn_swa_gqa_rel_3q_prefill.code_bo.bo_handle = dummy_bo;
        sk.k_flash_attn_swa_gqa_rel_3q.code_bo.bo_handle       = dummy_bo;
        sk.k_attn_res_mix_m.code_bo.bo_handle                  = dummy_bo;
        sk.k_moe_group_route_128_m.code_bo.bo_handle           = dummy_bo;
        sk.k_moe_group_route_m.code_bo.bo_handle               = dummy_bo;
        sk.k_exl3_trellis_gemm_grouped16_m.code_bo.bo_handle   = dummy_bo;
        sk.k_exl3_trellis_gemm_grouped_m.code_bo.bo_handle     = dummy_bo;
        sk.k_exl3_trellis_gemm_top8_pk16max.code_bo.bo_handle  = dummy_bo;
        sk.k_exl3_trellis_gemm_dp4a_64x128.code_bo.bo_handle   = dummy_bo;
        sk.k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle      = dummy_bo;
        sk.k_exl3_h128_svh_reduce8_m.code_bo.bo_handle         = dummy_bo;
        sk.k_logits_topk_stats_m.code_bo.bo_handle             = dummy_bo;
        sk.k_residual_add_f32.code_bo.bo_handle                = dummy_bo;

        uint8_t extra_buf[4u * IK2_NUM_VIRT_LAYERS * 64u];
        uint8_t sconv_buf[9u * IK2_NUM_VIRT_LAYERS * 128u];
        memset(extra_buf, 0, sizeof(extra_buf));
        memset(sconv_buf, 0, sizeof(sconv_buf));

        ik2_runtime_t srt = rt;
        srt.vocab_size         = 201088u;
        srt.max_seq            = 4096u;
        srt.loop_passes        = 3u;
        srt.fused_sconv_kv     = true;
        srt.prefill_dp4a       = true;
        srt.moe_cond_exec      = true;
        srt.greedy_argmax_only = true;
        srt.x_act_va           = 0x10000000ull;
        srt.x_norm_f16_va      = 0x11000000ull;
        srt.x_norm_f32_va      = 0x12000000ull;
        srt.x_rot_va           = 0x13000000ull;
        srt.q_buf_va           = 0x14000000ull;
        srt.k_buf_va           = 0x15000000ull;
        srt.v_buf_va           = 0x16000000ull;
        srt.attn_out_f16_va    = 0x17000000ull;
        srt.attn_gate_va       = 0x18000000ull;
        srt.rel_q_buf_va       = 0x19000000ull;
        srt.rel_bias_buf_va    = 0x1A000000ull;
        srt.proj_tmp_va        = 0x1B000000ull;
        srt.moe_acc_va         = 0x1C000000ull;
        srt.router_logits_va   = 0x1D000000ull;
        srt.router_idx_va      = 0x1E000000ull;
        srt.router_w_va        = 0x1F000000ull;
        srt.sink_logits_va     = 0x20000000ull;
        srt.attn_res_blocks_va = 0x21000000ull;
        srt.attn_res_mix_out_va= 0x24000000ull;
        srt.pre_loop_blocks_va = 0x27000000ull;
        srt.prev_pass_blocks_va= 0x29000000ull;
        srt.dflash_taps_va     = 0x2C000000ull;
        srt.dyn_sconv_w_va     = 0x2F000000ull;
        srt.ctrl_tmp_va        = 0x30000000ull;
        srt.moe_group_meta_va  = 0x31000000ull;
        srt.ffn_gate_va        = 0x32000000ull;
        srt.ffn_up_va          = 0x36000000ull;
        srt.ffn_inter_f32_va   = 0x3A000000ull;
        srt.exp_out8_va        = 0x32000000ull;
        srt.logits_out_va      = 0x40000000ull;
        srt.logits_stats_va    = 0x44000000ull;
        srt.attn_rel_extra_cpu = extra_buf;
        srt.attn_rel_extra_va  = 0x50000000ull;
        srt.sconv_dual_desc_cpu= sconv_buf;
        srt.sconv_dual_desc_va = 0x51000000ull;
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            srt.virt_state[vl].k_cache_va          = 0x60000000ull + (uint64_t)vl * 0x100000ull;
            srt.virt_state[vl].v_cache_va          = 0x64000000ull + (uint64_t)vl * 0x100000ull;
            srt.virt_state[vl].kv_scale_va         = 0x68000000ull + (uint64_t)vl * 0x10000ull;
            srt.virt_state[vl].k_sconv_state_va    = 0x69000000ull + (uint64_t)vl * 0x4000ull;
            srt.virt_state[vl].v_sconv_state_va    = 0x6A000000ull + (uint64_t)vl * 0x4000ull;
            srt.virt_state[vl].attn_sconv_state_va = 0x6B000000ull + (uint64_t)vl * 0x8000ull;
            srt.virt_state[vl].mlp_sconv_state_va  = 0x6C000000ull + (uint64_t)vl * 0x8000ull;
            srt.virt_state[vl].kv_cap              = 2048u;
        }

        /* 1. Verify +0 B slot bank isolation fits strictly inside M_alloc = 384 */
        const uint64_t h_bytes = (uint64_t)IK2_HIDDEN_DIM * sizeof(float);
        for (uint32_t ss = 0u; ss < IK2_STAGGER_MAX_SLOTS; ++ss) {
            ik2_runtime_t sub = ik2_stagger_slot_rt(&srt, ss, IK2_STAGGER_CHUNK_M);
            assert(sub.attn_res_blocks_va + 5ull * 128ull * h_bytes <= srt.attn_res_blocks_va + 5ull * 384ull * h_bytes);
            assert(sub.pre_loop_blocks_va + 2ull * 128ull * h_bytes <= srt.pre_loop_blocks_va + 2ull * 384ull * h_bytes);
            assert(sub.prev_pass_blocks_va + 3ull * 128ull * h_bytes <= srt.prev_pass_blocks_va + 3ull * 384ull * h_bytes);
            assert(sub.dflash_taps_va + 4ull * 128ull * h_bytes <= srt.dflash_taps_va + 4ull * 384ull * h_bytes);
        }

        /* 2. Verify full 3-chunk (384-tok) staggered 3-pass pipeline visits every virt_state[0..47] causally */
        uint32_t *sib_buf = (uint32_t *)malloc(262144u * sizeof(uint32_t));
        assert(sib_buf != NULL);
        uint32_t vl_seen[IK2_NUM_VIRT_LAYERS];
        memset(vl_seen, 0, sizeof(vl_seen));
        for (uint32_t step = 0u; step < 5u; ++step) {
            pm4_ib_t sib;
            pm4_ib_init(&sib, sib_buf, 262144u);
            for (uint32_t pl = IK2_LOOP_START; pl <= IK2_LOOP_END; ++pl) {
                ik2_stagger_slot_t slots[3];
                uint32_t ns = 0u;
                if (step >= 2u && step - 2u < 3u) {
                    uint32_t c3 = step - 2u;
                    slots[ns++] = (ik2_stagger_slot_t){ c3 % 3u, pl + 24u, c3 * 128u, 128u, NULL };
                }
                if (step >= 1u && step - 1u < 3u) {
                    uint32_t c2 = step - 1u;
                    slots[ns++] = (ik2_stagger_slot_t){ c2 % 3u, pl + 12u, c2 * 128u, 128u, NULL };
                }
                if (step < 3u) {
                    slots[ns++] = (ik2_stagger_slot_t){ step % 3u, pl, step * 128u, 128u, NULL };
                }
                assert(ik2_emit_staggered_layer_m(&sib, &sk, &srt, pl, slots, ns, 128u) == 0);
                for (uint32_t i = 0u; i < ns; ++i) {
                    vl_seen[slots[i].vlayer] += slots[i].M;
                    const uint32_t *ex_u32 = (const uint32_t *)(extra_buf + slots[i].vlayer * 64u);
                    assert(ex_u32[2] == slots[i].seq_pos + slots[i].M);
                    assert((ex_u32[5] & 0x7FFFFFFFu) == slots[i].M);
                }
            }
            assert(!sib.overflow && sib.count > 0u);
        }
        for (uint32_t vl = 6u; vl < 42u; ++vl) {
            assert(vl_seen[vl] == 384u);
        }

        /* 3. Verify B=3 multi-branch swarm decode across all 48 virtual layers + unembed */
        {
            ik2_virt_state_t bvs[3][IK2_NUM_VIRT_LAYERS];
            for (uint32_t b = 0u; b < 3u; ++b) {
                for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                    bvs[b][vl] = srt.virt_state[vl];
                    bvs[b][vl].k_cache_va += (uint64_t)b * 0x10000000ull;
                    bvs[b][vl].v_cache_va += (uint64_t)b * 0x10000000ull;
                }
            }
            pm4_ib_t sib;
            pm4_ib_init(&sib, sib_buf, 262144u);
            ik2_stagger_slot_t bslots[3];
            for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                uint32_t pl = 0u, ps = 0u;
                ik2_virt_to_phys(vl, &pl, &ps);
                for (uint32_t b = 0u; b < 3u; ++b) {
                    bslots[b] = (ik2_stagger_slot_t){ b, vl, 128u + b, 1u, &bvs[b][vl] };
                }
                assert(ik2_emit_staggered_layer_m(&sib, &sk, &srt, pl, bslots, 3u, 128u) == 0);
                for (uint32_t b = 0u; b < 3u; ++b) {
                    size_t off = ((size_t)(1u + b) * IK2_NUM_VIRT_LAYERS + (size_t)vl) * 64u;
                    const uint32_t *ex_u32 = (const uint32_t *)(extra_buf + off);
                    assert(ex_u32[2] == 129u + b);
                }
            }
            assert(ik2_emit_staggered_unembed_m(&sib, &sk, &srt, bslots, 3u, 128u, false) == 0);
            assert(!sib.overflow && sib.count > 0u);
        }

        /* 4. Verify defensive bounds checks */
        {
            pm4_ib_t sib;
            pm4_ib_init(&sib, sib_buf, 4096u);
            ik2_stagger_slot_t bad = { 0u, 7u, 0u, 128u, NULL };
            assert(ik2_emit_staggered_layer_m(&sib, &sk, &srt, 6u, &bad, 1u, 128u) == -EINVAL);
            assert(ik2_emit_staggered_layer_m(&sib, &sk, &srt, 6u, &bad, 0u, 128u) == -EINVAL);
            assert(ik2_emit_staggered_layer_m(&sib, &sk, &srt, 6u, &bad, 4u, 128u) == -EINVAL);
        }
        free(sib_buf);
        printf("[e2e] Stage 3 U17 Staggered 3-Pass Prefill (384 tok, +0 B) & B=3 Swarm Decode PASS\n");
    }

    /* Stage 5 (U22-U24): 3.125-bpe 64K/128K Memory Plan + IK2MOD01 Corrupt-Slab Fuzz (0 BO dirtying) + NVMe LRU Quota */
    {
        /* 1. U22 3.125-bpe aged KV memory plan: 64K drops to <= 10.20 GiB, 96K-128K fits under 12 GiB! */
        ik2_mem_plan_t p64  = ik2_plan_memory(65536u, true, true);
        ik2_mem_plan_t p128 = ik2_plan_memory(131072u, true, true);
        double gib64  = (double)p64.total_bytes  / (1024.0 * 1024.0 * 1024.0);
        double gib128 = (double)p128.total_bytes / (1024.0 * 1024.0 * 1024.0);
        assert(p64.fits_12gb && gib64 <= 10.20);
        assert(p128.fits_12gb && gib128 <= 10.72);

        /* 2. U24 IK2MOD01 save/load + 100-iteration corrupt-slab fuzz (0 bytes of dst dirtied!) */
        const char *mdir = "test_modkv_stage5_tmp";
        (void)mkdir(mdir, 0755);
        ik2_prefix_cache_set_max_bytes(4096ull * 1024ull * 1024ull);

        const size_t pay_sz = 65536u; /* 64 KiB synthetic 3.125-bpe slab for fast ASan/CPU fuzz */
        uint8_t *src_pay = (uint8_t *)malloc(pay_sz);
        uint8_t *dst_pay = (uint8_t *)malloc(pay_sz);
        uint8_t *canary  = (uint8_t *)malloc(pay_sz);
        assert(src_pay && dst_pay && canary);
        for (size_t i = 0; i < pay_sz; ++i) {
            src_pay[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
            canary[i]  = (uint8_t)(0xA5u ^ (i & 0xFFu));
        }

        uint32_t slab_toks[IK2_MODKV_SLAB_TOKENS];
        for (uint32_t i = 0u; i < IK2_MODKV_SLAB_TOKENS; ++i) slab_toks[i] = 1000u + i;
        const uint64_t mfp = 0x5354414745354D4FULL;
        assert(ik2_modkv_save_slab(mdir, mfp, 3u, 2048u, slab_toks, IK2_MODKV_SLAB_TOKENS,
                                   0x1111ull, 0x2222ull, src_pay, pay_sz) == 0);
        assert(ik2_modkv_probe_slab(mdir, mfp, 3u, slab_toks, IK2_MODKV_SLAB_TOKENS));

        uint32_t got_pos = 0u;
        uint64_t got_phi = 0ull, got_plo = 0ull;
        memset(dst_pay, 0, pay_sz);
        assert(ik2_modkv_load_slab(mdir, mfp, 3u, slab_toks, IK2_MODKV_SLAB_TOKENS,
                                   dst_pay, pay_sz, &got_pos, &got_phi, &got_plo) == 0);
        assert(got_pos == 2048u && got_phi == 0x1111ull && got_plo == 0x2222ull);
        assert(memcmp(dst_pay, src_pay, pay_sz) == 0);

        /* Corrupt-slab fuzz: flip 1 byte at 64 different offsets across header + all 8 payload stripes */
        uint64_t hi = 0ull, lo = 0ull;
        ik2_modkv_slab_hash(mfp, 3u, slab_toks, IK2_MODKV_SLAB_TOKENS, &hi, &lo);
        char spath[512];
        snprintf(spath, sizeof(spath), "%s/ik2mod_%016llx_%016llx.bin",
                 mdir, (unsigned long long)hi, (unsigned long long)lo);
        for (uint32_t iter = 0u; iter < 64u; ++iter) {
            assert(ik2_modkv_save_slab(mdir, mfp, 3u, 2048u, slab_toks, IK2_MODKV_SLAB_TOKENS,
                                       0x1111ull, 0x2222ull, src_pay, pay_sz) == 0);
            FILE *cf = fopen(spath, "r+b");
            assert(cf != NULL);
            size_t flip_off = (iter < 16u)
                                  ? ((size_t)iter * 60u) /* header offsets */
                                  : (1024u + ((size_t)(iter - 16u) * (pay_sz / 48u))); /* all 8 stripes */
            assert(fseek(cf, (long)flip_off, SEEK_SET) == 0);
            int ch = fgetc(cf);
            assert(ch != EOF);
            assert(fseek(cf, (long)flip_off, SEEK_SET) == 0);
            assert(fputc((ch ^ 0x5Au) & 0xFF, cf) != EOF);
            fclose(cf);

            memcpy(dst_pay, canary, pay_sz);
            int lrc = ik2_modkv_load_slab(mdir, mfp, 3u, slab_toks, IK2_MODKV_SLAB_TOKENS,
                                          dst_pay, pay_sz, &got_pos, &got_phi, &got_plo);
            assert(lrc == -EBADMSG);
            /* Zero BO dirtying: destination buffer must remain 100% identical to canary! */
            assert(memcmp(dst_pay, canary, pay_sz) == 0);
            /* Self-healing: corrupt slab file must have been unlinked */
            assert(!ik2_modkv_probe_slab(mdir, mfp, 3u, slab_toks, IK2_MODKV_SLAB_TOKENS));
        }

        /* 3. U23 Bounded NVMe LRU quota enforcement on ik2mod_ slabs */
        const uint64_t quota_bytes = 3u * (1024ull + pay_sz);
        ik2_prefix_cache_set_max_bytes(quota_bytes);
        for (uint32_t k = 0u; k < 8u; ++k) {
            for (uint32_t i = 0u; i < IK2_MODKV_SLAB_TOKENS; ++i) slab_toks[i] = 10000u + k * 2048u + i;
            assert(ik2_modkv_save_slab(mdir, mfp, 3u, k * 1024u, slab_toks, IK2_MODKV_SLAB_TOKENS,
                                       0ull, 0ull, src_pay, pay_sz) == 0);
        }
        /* Verify total bytes in mdir <= quota_bytes and clean up */
        DIR *qd = opendir(mdir);
        assert(qd != NULL);
        uint64_t tot_disk = 0ull;
        struct dirent *qde;
        while ((qde = readdir(qd)) != NULL) {
            if (strncmp(qde->d_name, "ik2mod_", 7u) != 0) continue;
            char fp[512];
            snprintf(fp, sizeof(fp), "%s/%s", mdir, qde->d_name);
            struct stat qst;
            if (stat(fp, &qst) == 0) tot_disk += (uint64_t)qst.st_size;
            (void)unlink(fp);
        }
        closedir(qd);
        (void)rmdir(mdir);
        assert(tot_disk > 0ull && tot_disk <= quota_bytes);
        ik2_prefix_cache_set_max_bytes(4096ull * 1024ull * 1024ull);

        free(canary);
        free(dst_pay);
        free(src_pay);
        printf("[e2e] Stage 5 U22-U24 Suite (64K=%.2f GiB, 128K=%.2f GiB, IK2MOD01 64x corrupt-slab fuzz 0B dirty, LRU quota=%llu/%llu B) PASS\n",
               gib64, gib128, (unsigned long long)tot_disk, (unsigned long long)quota_bytes);
    }

    ik2_checkpoint_free(&ckpt);
    bpe_free(&tok);
    printf("[e2e] ALL END-TO-END RUNTIME CHECKS PASSED.\n");
    return 0;
}
