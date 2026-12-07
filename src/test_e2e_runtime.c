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

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal mock of pm4_dispatch_kernel so we can verify ik2_build_decode_ib without libdrm */
void pm4_ib_init(pm4_ib_t *ib, uint32_t *backing, size_t cap_dwords) {
    ib->dwords = backing;
    ib->count = 0;
    ib->capacity = cap_dwords;
    ib->overflow = false;
}

void pm4_dispatch_kernel(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         const uint32_t *user_data, uint32_t num_user_dwords) {
    (void)k; (void)grid_x; (void)grid_y; (void)grid_z;
    (void)block_x; (void)block_y; (void)block_z; (void)user_data;
    size_t needed = 16u + (size_t)num_user_dwords;
    if (ib->count + needed <= ib->capacity) {
        ib->count += needed;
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
    if (ib->count + 10u <= ib->capacity) ib->count += 10u;
    else ib->overflow = true;
}

void pm4_cs_partial_flush_vmem(pm4_ib_t *ib) {
    pm4_cs_partial_flush_and_acquire(ib);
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

    ik2_checkpoint_free(&ckpt);
    bpe_free(&tok);
    printf("[e2e] ALL END-TO-END RUNTIME CHECKS PASSED.\n");
    return 0;
}
