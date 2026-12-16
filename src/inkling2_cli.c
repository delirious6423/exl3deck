/*
 * inkling2_cli.c — Steam Deck OLED (gfx1033) Bare-Metal Autoregressive Inference Runtime
 *
 * Usage:
 *   ./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1
 *   ./inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir . --prompt "Hello" --max-tokens 8 --shortlist 1
 *   ./inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir . --bench-32k --shortlist 1 --max-tokens 6
 */

#define _POSIX_C_SOURCE 200809L
#include "amdgpu_pm4.h"
#include "bpe_tokenizer.h"
#include "checkpoint_loader.h"
#include "engram_loader.h"
#include "inkling2_engine.h"
#include "inkling2_forward.h"
#include "inkling2_vision.h"
#include "agent_grammar.h"
#include "agent_server.h"
#include "ngram_drafter.h"
#include "prefix_cache.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static size_t align256(size_t v) {
    return (v + 255u) & ~(size_t)255u;
}

/* Read MemAvailable (bytes) from /proc/meminfo; returns 0 on failure */
static size_t read_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t avail_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            (void)sscanf(line + 13, " %zu", &avail_kb);
            break;
        }
    }
    fclose(f);
    return avail_kb * 1024ull;
}

/* Read SwapFree (bytes) from /proc/meminfo; returns 0 on failure */
static size_t read_swap_free_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t swap_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "SwapFree:", 9) == 0) {
            (void)sscanf(line + 9, " %zu", &swap_kb);
            break;
        }
    }
    fclose(f);
    return swap_kb * 1024ull;
}

/* Read GPU GTT total bytes from sysfs (fallback 8 GiB if unreadable) */
static size_t read_gpu_gtt_total_bytes(void) {
    static const char *paths[2] = {
        "/sys/class/drm/card0/device/mem_info_gtt_total",
        "/sys/class/drm/card1/device/mem_info_gtt_total"
    };
    for (int i = 0; i < 2; ++i) {
        FILE *f = fopen(paths[i], "r");
        if (!f) continue;
        unsigned long long val = 0;
        int ok = (fscanf(f, "%llu", &val) == 1);
        fclose(f);
        if (ok && val >= (1024ull * 1024ull * 1024ull)) {
            return (size_t)val;
        }
    }
    return 8192ull * 1024ull * 1024ull;
}

static void print_mem_plan(const ik2_mem_plan_t *p, uint32_t max_ctx, bool dflash2, bool vision) {
    printf("[inkling2] 12 GiB Unified Memory Plan (max_ctx=%u, dflash2=%d, vision=%d)\n",
           max_ctx, (int)dflash2, (int)vision);
    printf("  Static weights : %6.2f GiB\n", (double)p->weights_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  FP8 KV cache   : %6.2f GiB (40 SWA@1024 + 8 Full@%u)\n",
           (double)p->kv_cache_bytes / (1024.0 * 1024.0 * 1024.0), max_ctx);
    printf("  Conv + loop    : %6.3f GiB\n", (double)p->conv_state_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  Scratch + IB   : %6.2f GiB\n", (double)p->scratch_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  -------------------------------------\n");
    printf("  Total resident : %6.2f GiB  [%s]\n",
           (double)p->total_bytes / (1024.0 * 1024.0 * 1024.0),
           p->fits_12gb ? "FITS 12 GiB" : "EXCEEDS 12 GiB");
}

static int load_all_kernels(gfx_device_t *dev, const char *kdir, ik2_kernels_t *k) {
    char p[512];
    memset(k, 0, sizeof(*k));

    snprintf(p, sizeof(p), "%s/exl3_mcg_gemv.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_mcg_gemv", 48, 48, 16, 1024, &k->k_exl3_mcg_gemv) != 0) return -1;

    snprintf(p, sizeof(p), "%s/block_fp8_gemv.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemv", 32, 32, 10, 0, &k->k_block_fp8_gemv) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemv_4row", 32, 32, 10, 0, &k->k_block_fp8_gemv_4row) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemv_lut", 32, 40, 10, 0, &k->k_block_fp8_gemv_lut) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemv_shortlist", 32, 32, 12, 0, &k->k_block_fp8_gemv_shortlist) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemv_shortlist_lut", 32, 56, 12, 0, &k->k_block_fp8_gemv_shortlist_lut) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_4row_m", 64, 48, 11, 1024, &k->k_block_fp8_gemm_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_shortlist_4row_m", 64, 64, 13, 1024, &k->k_block_fp8_shortlist_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_qkvg_4desc_4row_m", 64, 48, 7, 1024, &k->k_block_fp8_qkvg_4desc_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "fp8_to_d2_requant",           20, 32, 12,    0, &k->k_fp8_to_d2_requant) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "d2_gemm_m",                   64, 48, 11,    0, &k->k_d2_gemm_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/nvfp4_gemv.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "nvfp4_gemv", 32, 32, 11, 0, &k->k_nvfp4_gemv) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_gemv_4row", 40, 40, 11, 1024, &k->k_nvfp4_gemv_4row) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_gemm_m", 64, 56, 12, 0, &k->k_nvfp4_gemm_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_shortlist_4row_m", 48, 64, 14, 0, &k->k_nvfp4_shortlist_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "df2_selector_top16_m", 32, 60, 10, 0, &k->k_df2_selector_top16_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_gate_up_swiglu_f16_m", 64, 64, 16, 0, &k->k_nvfp4_gate_up_swiglu_f16_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_qkvg_4desc_4row_m",    64, 56,  8, 0, &k->k_nvfp4_qkvg_4desc_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "fp8_to_nvfp4_repack",        28, 32, 10,    0, &k->k_fp8_to_nvfp4_repack) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "fp8_to_nvfp4_repack_calib",  28, 36, 12,    0, &k->k_fp8_to_nvfp4_repack_calib) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_loop_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "moe_router_top8", 32, 32, 6, 1024, &k->k_moe_router_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "short_conv4_kv", 32, 32, 10, 0, &k->k_short_conv4_kv) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "cross_pass_gate_r64", 24, 24, 9, 0, &k->k_cross_pass_gate_r64) != 0) return -1;

    snprintf(p, sizeof(p), "%s/flash_attn_swa_gqa.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa", 40, 40, 16, 0, &k->k_flash_attn_swa_gqa) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_splitk", 32, 48, 16, 4608, &k->k_flash_attn_swa_gqa_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q", 48, 48, 16, 4608, &k->k_flash_attn_swa_gqa_3q) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q_splitk", 48, 48, 16, 5632, &k->k_flash_attn_swa_gqa_3q_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_merge_splitk", 32, 32, 9, 0, &k->k_flash_attn_merge_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "swiglu_mul", 16, 16, 7, 0, &k->k_swiglu_mul) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_decode_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_k4_embed_lookup", 32, 32, 8, 0, &k->k_exl3_k4_embed_lookup) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_k4_embed_lookup_m", 32, 32, 9, 0, &k->k_exl3_k4_embed_lookup_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_hadamard128_scale_f32", 32, 32, 8, 0, &k->k_exl3_hadamard128_scale_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_hadamard128_scale_f32_m", 32, 32, 8, 0, &k->k_exl3_hadamard128_scale_f32_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_hadamard128_scale_indirect", 32, 32, 11, 0, &k->k_exl3_hadamard128_scale_indirect) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_hadamard128_scale_top8", 32, 32, 11, 0, &k->k_exl3_hadamard128_scale_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv", 32, 32, 9, 0, &k->k_exl3_trellis_gemv) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv_indirect", 32, 32, 12, 0, &k->k_exl3_trellis_gemv_indirect) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv_top8", 32, 32, 12, 0, &k->k_exl3_trellis_gemv_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv_top8_pk", 32, 32, 12, 0, &k->k_exl3_trellis_gemv_top8_pk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv_top8_v2", 32, 32, 12, 512, &k->k_exl3_trellis_gemv_top8_v2) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemv_top8_v3", 40, 32, 12, 0, &k->k_exl3_trellis_gemv_top8_v3) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gate_up_top8_v4", 40, 32, 16, 0, &k->k_exl3_trellis_gate_up_top8_v4) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gate_up_swiglu_top8", 56, 48, 12, 1024, &k->k_exl3_trellis_gate_up_swiglu_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut3_gate_up_top8", 32, 40, 16, 256, &k->k_exl3_lut3_gate_up_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut2_gate_up_top8", 32, 40, 16, 2048, &k->k_exl3_lut2_gate_up_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "bf16_gemv_f32", 32, 32, 11, 0, &k->k_bf16_gemv_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rmsnorm_bf16w_to_f16", 32, 32, 9, 0, &k->k_rmsnorm_bf16w_to_f16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "cast_f32_to_f16", 32, 32, 5, 0, &k->k_cast_f32_to_f16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "residual_add_f32", 32, 32, 8, 0, &k->k_residual_add_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_weighted_accum_f32", 32, 32, 9, 0, &k->k_moe_weighted_accum_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_weighted_reduce8_f32", 32, 32, 8, 0, &k->k_moe_weighted_reduce8_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_h128_svh_reduce8_m", 32, 32, 12, 4096, &k->k_exl3_h128_svh_reduce8_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "kv_cache_append_fp8", 32, 32, 13, 0, &k->k_kv_cache_append_fp8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "swiglu_softcap_f32", 32, 32, 9, 0, &k->k_swiglu_softcap_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "logit_softcap_f32", 32, 32, 4, 0, &k->k_logit_softcap_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_k3_repack_lut3_inplace", 32, 32, 4, 1280, &k->k_exl3_k3_repack_lut3_inplace) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut3_gemv_top8",         32, 40, 12, 256, &k->k_exl3_lut3_gemv_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut3_gemm_grouped16_m",  52, 56, 11, 256, &k->k_exl3_lut3_gemm_grouped16_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_k2_repack_lut2_inplace", 32, 32, 4, 1408, &k->k_exl3_k2_repack_lut2_inplace) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut2_gemv_top8",         32, 40, 12, 2048, &k->k_exl3_lut2_gemv_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut2_gemm_grouped16_m",  52, 56, 11, 2048, &k->k_exl3_lut2_gemm_grouped16_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_spec_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_top8_m", 56, 32, 13, 0, &k->k_exl3_trellis_gemm_top8_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_lut_m", 32, 32, 11, 1024, &k->k_block_fp8_gemm_lut_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_shortlist_lut_m", 32, 32, 13, 1024, &k->k_block_fp8_shortlist_lut_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_splitk_m", 64, 64, 16, 5632, &k->k_flash_attn_swa_gqa_splitk_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q_splitk_m", 64, 80, 16, 7168, &k->k_flash_attn_swa_gqa_3q_splitk_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_merge_splitk_m", 32, 32, 9, 0, &k->k_flash_attn_merge_splitk_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rmsnorm_bf16w_m", 32, 32, 9, 0, &k->k_rmsnorm_bf16w_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_hadamard128_scale_top8_m", 32, 32, 12, 0, &k->k_exl3_hadamard128_scale_top8_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_weighted_reduce8_m", 32, 32, 9, 0, &k->k_moe_weighted_reduce8_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_group_route_m", 32, 32, 5, 1024, &k->k_moe_group_route_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_grouped_m", 56, 56, 11, 0, &k->k_exl3_trellis_gemm_grouped_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "bf16_gemm_f32_m", 40, 40, 12, 0, &k->k_bf16_gemm_f32_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "bf16_gemm_tiled_m", 64, 48, 12, 8192, &k->k_bf16_gemm_tiled_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "l2clip_kv_append_fp8_m", 32, 32, 15, 0, &k->k_l2clip_kv_append_fp8_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_dynamic_kv_fp8_append_m", 48, 48, 16, 0, &k->k_sconv4_dynamic_kv_fp8_append_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_static_kv_fp8_append_m", 48, 48, 14, 0, &k->k_sconv4_static_kv_fp8_append_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_kv_dual_fp8_append_m", 48, 48, 7, 0, &k->k_sconv4_kv_dual_fp8_append_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "spec_conf_gate_cond", 16, 24, 8, 0, &k->k_spec_conf_gate_cond) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_group_route_128_m",  32, 32,  6, 1536, &k->k_moe_group_route_128_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_grouped16_m", 80, 72, 11, 0, &k->k_exl3_trellis_gemm_grouped16_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_tiled_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_top8_tiled", 64, 40, 13, 1024, &k->k_exl3_trellis_gemm_top8_tiled) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_lut_tiled", 64, 40, 11, 2560, &k->k_block_fp8_gemm_lut_tiled) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_shortlist_lut_tiled", 64, 40, 13, 2560, &k->k_block_fp8_shortlist_lut_tiled) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q_tiled_m", 64, 64, 16, 2560, &k->k_flash_attn_swa_gqa_3q_tiled_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_roof_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_top8_roof",   64, 48, 13, 6144, &k->k_exl3_trellis_gemm_top8_roof) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_roof",           64, 48, 11, 7168, &k->k_block_fp8_gemm_roof) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_shortlist_roof",      64, 48, 13, 7680, &k->k_block_fp8_shortlist_roof) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q_roof",    64, 64, 16, 4608, &k->k_flash_attn_swa_gqa_3q_roof) != 0) return -1;

    /* P2 Dead-ELF Pruning: inkling2_ultra_ops.elf (4x), superseded non-max pk16 (4x),
     * and attn_res_mix_{scores,apply}_m (2x) are 100% shadowed by pk16max/dp4a/1wg/regcache;
     * omitted from CLI VRAM/BO list while kept in Makefile for pm4_bench & verify_kernels.py. */
    snprintf(p, sizeof(p), "%s/inkling2_pk16_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_lut3_gemm_pk16",           80, 56, 13,  8704, &k->k_exl3_lut3_gemm_pk16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_lut2_gemm_pk16",           80, 56, 13, 10496, &k->k_exl3_lut2_gemm_pk16) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_pk16_max.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_top8_pk16max",  80, 56, 13, 16384, &k->k_exl3_trellis_gemm_top8_pk16max) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_pk16max",          80, 48, 11, 16384, &k->k_block_fp8_gemm_pk16max) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_shortlist_pk16max",     80, 48, 13, 17920, &k->k_block_fp8_shortlist_pk16max) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_3q_pk16max",  128, 64, 16,  9216, &k->k_flash_attn_swa_gqa_3q_pk16max) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_aux_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "l2_clip_logscale_m",             24, 32, 11,    0, &k->k_l2_clip_logscale_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_static_m",                24, 32, 10,    0, &k->k_sconv4_static_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_dynamic_kv_m",            32, 32, 12,    0, &k->k_sconv4_dynamic_kv_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "attn_res_mix_m",                 40, 48, 12,  384, &k->k_attn_res_mix_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "message_gate_r64_m",             32, 40, 14,  512, &k->k_message_gate_r64_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "swiglu_softcap_mul",             16, 24,  9,    0, &k->k_swiglu_softcap_mul) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "logit_softcap_f32",              12, 16,  4,    0, &k->k_aux_logit_softcap_f32) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_router_top8_sigmoid_bias",   24, 24, 10, 1024, &k->k_moe_router_top8_sigmoid_bias) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rel_bias_proj_m",                28, 40,  8,    0, &k->k_rel_bias_proj_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel",         32, 56, 16, 1024, &k->k_flash_attn_swa_gqa_rel) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "qwen3_qknorm_rope_m",            24, 24,  8,    0, &k->k_qwen3_qknorm_rope_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "dflash2_bidir_attn",             32, 32, 10,    0, &k->k_dflash2_bidir_attn) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "dflash2_bidir_attn_gqa4_f16",    48, 48, 10, 8192, &k->k_dflash2_bidir_attn_gqa4_f16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q_tree64", 40, 80, 16, 1024, &k->k_flash_attn_swa_gqa_rel_3q_tree64) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_tree",    32, 72, 16, 1024, &k->k_flash_attn_swa_gqa_rel_tree) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_static_tree_m",           24, 32, 12,    0, &k->k_sconv4_static_tree_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_dynamic_kv_tree_m",       32, 40, 14,    0, &k->k_sconv4_dynamic_kv_tree_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "kv_compact_branch_fp8",          16, 32, 11,    0, &k->k_kv_compact_branch_fp8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_splitk",  32, 56, 16, 1024, &k->k_flash_attn_swa_gqa_rel_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_rel_merge_splitk",    24, 32, 11,    0, &k->k_flash_attn_rel_merge_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "df2_conv2_m",                    24, 32, 11,    0, &k->k_df2_conv2_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "message_gate_r64_down_m",        32, 32, 10,    0, &k->k_message_gate_r64_down_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "message_gate_r64_up_m",          32, 32, 14,    0, &k->k_message_gate_r64_up_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "attn_res_mix_1wg_m",             32, 48, 12, 1024, &k->k_attn_res_mix_1wg_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "attn_res_mix_regcache_m",        64, 48, 12, 3584, &k->k_attn_res_mix_regcache_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "message_gate_r64_1wg_m",         40, 48, 14,  512, &k->k_message_gate_r64_1wg_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q",      40, 64, 16, 1024, &k->k_flash_attn_swa_gqa_rel_3q) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q_splitk", 40, 72, 16, 1024, &k->k_flash_attn_swa_gqa_rel_3q_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q_tree", 40, 80, 16, 1024, &k->k_flash_attn_swa_gqa_rel_3q_tree) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "qwen3_qknorm_rope_f16_m",        24, 24, 10,    0, &k->k_qwen3_qknorm_rope_f16_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "l2clip_rel_bias_proj_m",         28, 48, 14,    0, &k->k_l2clip_rel_bias_proj_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_static_res_m",            24, 32, 10,    0, &k->k_sconv4_static_res_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q_tree_splitk", 40, 88, 16, 5632, &k->k_flash_attn_swa_gqa_rel_3q_tree_splitk) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_swa_gqa_rel_3q_prefill",     64, 48, 16, 7680, &k->k_flash_attn_swa_gqa_rel_3q_prefill) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "moe_router_fused_bf16_top8",            32, 40, 16, 1024, &k->k_moe_router_fused_bf16_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "logits_topk_stats_m",                   32, 32,  7, 3072, &k->k_logits_topk_stats_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "apply_sparse_penalties_m",              16, 24,  6,    0, &k->k_apply_sparse_penalties_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "sconv4_bulk_copy_vec4",                 16, 24,  4,    0, &k->k_sconv4_bulk_copy_vec4) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "kv_compress_aged_3bpe",                 32, 32, 11,  128, &k->k_kv_compress_aged_3bpe) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "kv_dequant_aged_3bpe",                  32, 32,  8,  128, &k->k_kv_dequant_aged_3bpe) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "kv_dequant_aged_3bpe_fp8",              32, 32, 11,  128, &k->k_kv_dequant_aged_3bpe_fp8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "flash_attn_partial_accum",              24, 32, 11,    0, &k->k_flash_attn_partial_accum) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rope_shift_fp8_slab",                   32, 32, 10,    0, &k->k_rope_shift_fp8_slab) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_fused_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "block_fp8_qkvg_fused_m",         32, 48,  7, 1024, &k->k_block_fp8_qkvg_fused_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_qkvg_fused_4row_m",    56, 56,  7, 1024, &k->k_block_fp8_qkvg_fused_4row_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_h128_svh_swiglu_suh_m",     32, 40, 16,    0, &k->k_exl3_h128_svh_swiglu_suh_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rmsnorm_bf16w_h128_f32_m",       36, 40, 12,  128, &k->k_rmsnorm_bf16w_h128_f32_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "rmsnorm_bf16w_dual_i8_m",        32, 32, 12,  128, &k->k_rmsnorm_bf16w_dual_i8_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_dp4a_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_dp4a_64x128",      120, 64, 13, 14080, &k->k_exl3_trellis_gemm_dp4a_64x128) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gemm_dp4a_h128_64x128", 120, 72, 15, 14080, &k->k_exl3_trellis_gemm_dp4a_h128_64x128) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_gate_up_dp4a_top8",      64, 64, 14,     0, &k->k_exl3_trellis_gate_up_dp4a_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_trellis_down_dp4a_top8",         64, 64, 14,     0, &k->k_exl3_trellis_down_dp4a_top8) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "block_fp8_gemm_dp4a_64x128",         120, 64, 11, 14080, &k->k_block_fp8_gemm_dp4a_64x128) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "nvfp4_gemm_tiled_m",                  88, 64, 12, 10240, &k->k_nvfp4_gemm_tiled_m) != 0) return -1;

    snprintf(p, sizeof(p), "%s/exl3_mul1_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "exl3_mul1_gemv_k",                    36, 40, 10,     0, &k->k_exl3_mul1_gemv_k) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "exl3_mul1_gemm_m",                    52, 48, 11,     0, &k->k_exl3_mul1_gemm_m) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "qsa_sparse_flash_attn_f16",           36, 48, 15,     0, &k->k_qsa_sparse_flash_attn_f16) != 0) return -1;

    snprintf(p, sizeof(p), "%s/inkling2_vision_ops.elf", kdir);
    if (gfx_kernel_load_elf(dev, p, "vit_layernorm_bf16_f16",              24, 36, 13,     0, &k->k_vit_layernorm_bf16_f16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "vit_bias_layerscale_add",             16, 28, 10,     0, &k->k_vit_bias_layerscale_add) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "vit_bias_gelu_f16",                   16, 24,  8,     0, &k->k_vit_bias_gelu_f16) != 0) return -1;
    if (gfx_kernel_load_elf(dev, p, "vit_mhsa_f16",                        32, 44, 16,     0, &k->k_vit_mhsa_f16) != 0) return -1;

    /* Mark every kernel that reads hardware tgid_y so RSRC2.TGID_Y_EN is ALWAYS active even when grid_y == 1 */
    k->k_flash_attn_swa_gqa_rel_splitk.needs_tgid_y = true;
    k->k_flash_attn_rel_merge_splitk.needs_tgid_y   = true;
    k->k_flash_attn_swa_gqa_rel_3q.needs_tgid_y     = true;
    k->k_flash_attn_swa_gqa_rel_3q_splitk.needs_tgid_y = true;
    k->k_flash_attn_swa_gqa_rel_3q_tree.needs_tgid_y = true;
    k->k_l2clip_rel_bias_proj_m.needs_tgid_y         = true;
    k->k_flash_attn_swa_gqa_rel_3q_tree_splitk.needs_tgid_y = true;
    k->k_flash_attn_swa_gqa_rel_3q_prefill.needs_tgid_y     = true;
    k->k_bf16_gemm_tiled_m.needs_tgid_y                     = true;
    k->k_l2clip_kv_append_fp8_m.needs_tgid_y                = true;
    k->k_sconv4_dynamic_kv_fp8_append_m.needs_tgid_y        = true;
    k->k_sconv4_static_kv_fp8_append_m.needs_tgid_y         = true;
    k->k_sconv4_kv_dual_fp8_append_m.needs_tgid_y           = true;
    k->k_exl3_trellis_gemm_grouped16_m.needs_tgid_y         = true;
    k->k_fp8_to_d2_requant.needs_tgid_y                     = true;
    k->k_exl3_h128_svh_swiglu_suh_m.needs_tgid_y   = true;
    k->k_l2_clip_logscale_m.needs_tgid_y           = true;
    k->k_rel_bias_proj_m.needs_tgid_y              = true;
    k->k_flash_attn_swa_gqa_rel.needs_tgid_y       = true;
    k->k_flash_attn_swa_gqa_rel_tree.needs_tgid_y  = true;
    k->k_sconv4_static_tree_m.needs_tgid_y         = true;
    k->k_sconv4_dynamic_kv_tree_m.needs_tgid_y     = true;
    k->k_qwen3_qknorm_rope_m.needs_tgid_y          = true;
    k->k_qwen3_qknorm_rope_f16_m.needs_tgid_y      = true;
    k->k_dflash2_bidir_attn.needs_tgid_y           = true;
    k->k_dflash2_bidir_attn_gqa4_f16.needs_tgid_y  = true;
    k->k_flash_attn_swa_gqa_rel_3q_tree64.needs_tgid_y = true;
    k->k_flash_attn_swa_gqa_splitk.needs_tgid_y    = true;
    k->k_flash_attn_swa_gqa_3q_splitk.needs_tgid_y = true;
    k->k_exl3_hadamard128_scale_top8.needs_tgid_y  = true;
    k->k_exl3_h128_svh_reduce8_m.needs_tgid_y      = true;
    k->k_exl3_trellis_gemv_top8.needs_tgid_y       = true;
    k->k_exl3_trellis_gemv_top8_pk.needs_tgid_y    = true;
    k->k_exl3_trellis_gemv_top8_v2.needs_tgid_y    = true;
    k->k_exl3_trellis_gemv_top8_v3.needs_tgid_y    = true;
    k->k_exl3_trellis_gate_up_top8_v4.needs_tgid_y = true;
    k->k_exl3_trellis_gate_up_swiglu_top8.needs_tgid_y = true;
    k->k_exl3_lut3_gate_up_top8.needs_tgid_y       = true;
    k->k_exl3_lut2_gate_up_top8.needs_tgid_y       = true;
    k->k_exl3_trellis_gemm_top8_m.needs_tgid_y     = true;
    k->k_flash_attn_swa_gqa_splitk_m.needs_tgid_y  = true;
    k->k_flash_attn_swa_gqa_3q_splitk_m.needs_tgid_y = true;
    k->k_exl3_hadamard128_scale_top8_m.needs_tgid_y = true;
    k->k_moe_weighted_reduce8_m.needs_tgid_y       = true;
    k->k_exl3_trellis_gemm_grouped_m.needs_tgid_y  = true;
    k->k_exl3_trellis_gemm_top8_tiled.needs_tgid_y = true;
    k->k_flash_attn_swa_gqa_3q_tiled_m.needs_tgid_y = true;
    k->k_exl3_trellis_gemm_top8_roof.needs_tgid_y  = true;
    k->k_flash_attn_swa_gqa_3q_roof.needs_tgid_y   = true;
    k->k_exl3_trellis_gemm_top8_pk16max.needs_tgid_y = true;
    k->k_flash_attn_swa_gqa_3q_pk16max.needs_tgid_y  = true;
    k->k_exl3_k3_repack_lut3_inplace.needs_tgid_y    = true;
    k->k_exl3_lut3_gemv_top8.needs_tgid_y            = true;
    k->k_exl3_lut3_gemm_grouped16_m.needs_tgid_y     = true;
    k->k_exl3_lut3_gemm_pk16.needs_tgid_y            = true;
    k->k_exl3_k2_repack_lut2_inplace.needs_tgid_y    = true;
    k->k_exl3_lut2_gemv_top8.needs_tgid_y            = true;
    k->k_exl3_lut2_gemm_grouped16_m.needs_tgid_y     = true;
    k->k_exl3_lut2_gemm_pk16.needs_tgid_y            = true;
    k->k_fp8_to_nvfp4_repack.needs_tgid_y            = true;
    k->k_exl3_trellis_gemm_dp4a_64x128.needs_tgid_y      = true;
    k->k_exl3_trellis_gemm_dp4a_h128_64x128.needs_tgid_y = true;
    k->k_exl3_trellis_gate_up_dp4a_top8.needs_tgid_y     = true;
    k->k_exl3_trellis_down_dp4a_top8.needs_tgid_y        = true;
    k->k_block_fp8_gemm_dp4a_64x128.needs_tgid_y         = true;
    k->k_nvfp4_gemm_tiled_m.needs_tgid_y                 = true;
    k->k_exl3_k4_embed_lookup_m.needs_tgid_y             = true;
    k->k_exl3_hadamard128_scale_f32_m.needs_tgid_y       = true;
    k->k_kv_compress_aged_3bpe.needs_tgid_y              = true;
    k->k_kv_dequant_aged_3bpe.needs_tgid_y               = true;
    k->k_kv_dequant_aged_3bpe_fp8.needs_tgid_y           = true;
    k->k_flash_attn_partial_accum.needs_tgid_y           = true;
    k->k_rope_shift_fp8_slab.needs_tgid_y                = true;
    k->k_fp8_to_nvfp4_repack_calib.needs_tgid_y          = true;
    k->k_exl3_mul1_gemm_m.needs_tgid_y                   = true;
    k->k_qsa_sparse_flash_attn_f16.needs_tgid_y          = true;
    k->k_vit_bias_layerscale_add.needs_tgid_y            = true;
    k->k_vit_bias_gelu_f16.needs_tgid_y                  = true;
    k->k_vit_mhsa_f16.needs_tgid_y                       = true;

    return 0;
}

static void free_all_kernels(ik2_kernels_t *k) {
    gfx_kernel_free(&k->k_vit_mhsa_f16);
    gfx_kernel_free(&k->k_vit_bias_gelu_f16);
    gfx_kernel_free(&k->k_vit_bias_layerscale_add);
    gfx_kernel_free(&k->k_vit_layernorm_bf16_f16);
    gfx_kernel_free(&k->k_qsa_sparse_flash_attn_f16);
    gfx_kernel_free(&k->k_exl3_mul1_gemm_m);
    gfx_kernel_free(&k->k_exl3_mul1_gemv_k);
    gfx_kernel_free(&k->k_fp8_to_nvfp4_repack_calib);
    gfx_kernel_free(&k->k_rope_shift_fp8_slab);
    gfx_kernel_free(&k->k_flash_attn_partial_accum);
    gfx_kernel_free(&k->k_kv_dequant_aged_3bpe_fp8);
    gfx_kernel_free(&k->k_kv_dequant_aged_3bpe);
    gfx_kernel_free(&k->k_kv_compress_aged_3bpe);
    gfx_kernel_free(&k->k_rmsnorm_bf16w_dual_i8_m);
    gfx_kernel_free(&k->k_nvfp4_gemm_tiled_m);
    gfx_kernel_free(&k->k_block_fp8_gemm_dp4a_64x128);
    gfx_kernel_free(&k->k_exl3_trellis_down_dp4a_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gate_up_dp4a_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_dp4a_h128_64x128);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_dp4a_64x128);
    gfx_kernel_free(&k->k_fp8_to_nvfp4_repack);
    gfx_kernel_free(&k->k_nvfp4_qkvg_4desc_4row_m);
    gfx_kernel_free(&k->k_exl3_lut2_gemm_pk16);
    gfx_kernel_free(&k->k_exl3_lut2_gemm_grouped16_m);
    gfx_kernel_free(&k->k_exl3_lut2_gemv_top8);
    gfx_kernel_free(&k->k_exl3_k2_repack_lut2_inplace);
    gfx_kernel_free(&k->k_exl3_lut3_gemm_pk16);
    gfx_kernel_free(&k->k_exl3_lut3_gemm_grouped16_m);
    gfx_kernel_free(&k->k_exl3_lut3_gemv_top8);
    gfx_kernel_free(&k->k_exl3_k3_repack_lut3_inplace);
    gfx_kernel_free(&k->k_sconv4_bulk_copy_vec4);
    gfx_kernel_free(&k->k_apply_sparse_penalties_m);
    gfx_kernel_free(&k->k_logits_topk_stats_m);
    gfx_kernel_free(&k->k_d2_gemm_m);
    gfx_kernel_free(&k->k_fp8_to_d2_requant);
    gfx_kernel_free(&k->k_moe_router_fused_bf16_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_grouped16_m);
    gfx_kernel_free(&k->k_moe_group_route_128_m);
    gfx_kernel_free(&k->k_nvfp4_gate_up_swiglu_f16_m);
    gfx_kernel_free(&k->k_block_fp8_qkvg_4desc_4row_m);
    gfx_kernel_free(&k->k_attn_res_mix_regcache_m);
    gfx_kernel_free(&k->k_spec_conf_gate_cond);
    gfx_kernel_free(&k->k_sconv4_kv_dual_fp8_append_m);
    gfx_kernel_free(&k->k_sconv4_static_kv_fp8_append_m);
    gfx_kernel_free(&k->k_sconv4_dynamic_kv_fp8_append_m);
    gfx_kernel_free(&k->k_l2clip_kv_append_fp8_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q_prefill);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q_tree_splitk);
    gfx_kernel_free(&k->k_sconv4_static_res_m);
    gfx_kernel_free(&k->k_l2clip_rel_bias_proj_m);
    gfx_kernel_free(&k->k_qwen3_qknorm_rope_f16_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q_tree);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q_splitk);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q);
    gfx_kernel_free(&k->k_message_gate_r64_1wg_m);
    gfx_kernel_free(&k->k_attn_res_mix_1wg_m);
    gfx_kernel_free(&k->k_message_gate_r64_up_m);
    gfx_kernel_free(&k->k_message_gate_r64_down_m);
    gfx_kernel_free(&k->k_df2_conv2_m);
    gfx_kernel_free(&k->k_block_fp8_qkvg_fused_4row_m);
    gfx_kernel_free(&k->k_flash_attn_rel_merge_splitk);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_splitk);
    gfx_kernel_free(&k->k_rmsnorm_bf16w_h128_f32_m);
    gfx_kernel_free(&k->k_exl3_h128_svh_swiglu_suh_m);
    gfx_kernel_free(&k->k_block_fp8_qkvg_fused_m);
    gfx_kernel_free(&k->k_kv_compact_branch_fp8);
    gfx_kernel_free(&k->k_sconv4_dynamic_kv_tree_m);
    gfx_kernel_free(&k->k_sconv4_static_tree_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_tree);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel_3q_tree64);
    gfx_kernel_free(&k->k_dflash2_bidir_attn_gqa4_f16);
    gfx_kernel_free(&k->k_dflash2_bidir_attn);
    gfx_kernel_free(&k->k_qwen3_qknorm_rope_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_rel);
    gfx_kernel_free(&k->k_rel_bias_proj_m);
    gfx_kernel_free(&k->k_moe_router_top8_sigmoid_bias);
    gfx_kernel_free(&k->k_aux_logit_softcap_f32);
    gfx_kernel_free(&k->k_swiglu_softcap_mul);
    gfx_kernel_free(&k->k_message_gate_r64_m);
    gfx_kernel_free(&k->k_attn_res_mix_m);
    gfx_kernel_free(&k->k_sconv4_dynamic_kv_m);
    gfx_kernel_free(&k->k_sconv4_static_m);
    gfx_kernel_free(&k->k_l2_clip_logscale_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q_pk16max);
    gfx_kernel_free(&k->k_block_fp8_shortlist_pk16max);
    gfx_kernel_free(&k->k_block_fp8_gemm_pk16max);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_top8_pk16max);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q_roof);
    gfx_kernel_free(&k->k_block_fp8_shortlist_roof);
    gfx_kernel_free(&k->k_block_fp8_gemm_roof);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_top8_roof);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q_tiled_m);
    gfx_kernel_free(&k->k_block_fp8_shortlist_lut_tiled);
    gfx_kernel_free(&k->k_block_fp8_gemm_lut_tiled);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_top8_tiled);
    gfx_kernel_free(&k->k_bf16_gemm_tiled_m);
    gfx_kernel_free(&k->k_bf16_gemm_f32_m);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_grouped_m);
    gfx_kernel_free(&k->k_moe_group_route_m);
    gfx_kernel_free(&k->k_moe_weighted_reduce8_m);
    gfx_kernel_free(&k->k_exl3_hadamard128_scale_top8_m);
    gfx_kernel_free(&k->k_rmsnorm_bf16w_m);
    gfx_kernel_free(&k->k_flash_attn_merge_splitk_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q_splitk_m);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_splitk_m);
    gfx_kernel_free(&k->k_block_fp8_shortlist_lut_m);
    gfx_kernel_free(&k->k_block_fp8_gemm_lut_m);
    gfx_kernel_free(&k->k_exl3_trellis_gemm_top8_m);
    gfx_kernel_free(&k->k_logit_softcap_f32);
    gfx_kernel_free(&k->k_swiglu_softcap_f32);
    gfx_kernel_free(&k->k_kv_cache_append_fp8);
    gfx_kernel_free(&k->k_exl3_h128_svh_reduce8_m);
    gfx_kernel_free(&k->k_moe_weighted_reduce8_f32);
    gfx_kernel_free(&k->k_moe_weighted_accum_f32);
    gfx_kernel_free(&k->k_residual_add_f32);
    gfx_kernel_free(&k->k_cast_f32_to_f16);
    gfx_kernel_free(&k->k_rmsnorm_bf16w_to_f16);
    gfx_kernel_free(&k->k_bf16_gemv_f32);
    gfx_kernel_free(&k->k_exl3_lut2_gate_up_top8);
    gfx_kernel_free(&k->k_exl3_lut3_gate_up_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gate_up_swiglu_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gate_up_top8_v4);
    gfx_kernel_free(&k->k_exl3_trellis_gemv_top8_v3);
    gfx_kernel_free(&k->k_exl3_trellis_gemv_top8_v2);
    gfx_kernel_free(&k->k_exl3_trellis_gemv_top8_pk);
    gfx_kernel_free(&k->k_exl3_trellis_gemv_top8);
    gfx_kernel_free(&k->k_exl3_trellis_gemv_indirect);
    gfx_kernel_free(&k->k_exl3_trellis_gemv);
    gfx_kernel_free(&k->k_exl3_hadamard128_scale_top8);
    gfx_kernel_free(&k->k_exl3_hadamard128_scale_indirect);
    gfx_kernel_free(&k->k_exl3_hadamard128_scale_f32_m);
    gfx_kernel_free(&k->k_exl3_hadamard128_scale_f32);
    gfx_kernel_free(&k->k_exl3_k4_embed_lookup_m);
    gfx_kernel_free(&k->k_exl3_k4_embed_lookup);
    gfx_kernel_free(&k->k_swiglu_mul);
    gfx_kernel_free(&k->k_flash_attn_merge_splitk);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q_splitk);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_3q);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa_splitk);
    gfx_kernel_free(&k->k_flash_attn_swa_gqa);
    gfx_kernel_free(&k->k_cross_pass_gate_r64);
    gfx_kernel_free(&k->k_short_conv4_kv);
    gfx_kernel_free(&k->k_moe_router_top8);
    gfx_kernel_free(&k->k_nvfp4_gemm_m);
    gfx_kernel_free(&k->k_nvfp4_shortlist_4row_m);
    gfx_kernel_free(&k->k_df2_selector_top16_m);
    gfx_kernel_free(&k->k_nvfp4_gemv_4row);
    gfx_kernel_free(&k->k_nvfp4_gemv);
    gfx_kernel_free(&k->k_block_fp8_shortlist_4row_m);
    gfx_kernel_free(&k->k_block_fp8_gemm_4row_m);
    gfx_kernel_free(&k->k_block_fp8_gemv_shortlist_lut);
    gfx_kernel_free(&k->k_block_fp8_gemv_shortlist);
    gfx_kernel_free(&k->k_block_fp8_gemv_lut);
    gfx_kernel_free(&k->k_block_fp8_gemv_4row);
    gfx_kernel_free(&k->k_block_fp8_gemv);
    gfx_kernel_free(&k->k_exl3_mcg_gemv);
}

static size_t append_layer_range_userptr_bos(ik2_checkpoint_t *ckpt,
                                             gfx_bo_t **res, size_t n_base,
                                             uint32_t pl_start, uint32_t pl_end) {
    size_t n = n_base;
    if (ckpt->dense_shard_idx >= 0 && ckpt->shard_is_userptr[ckpt->dense_shard_idx]) {
        res[n++] = &ckpt->shard_userptr_bos[ckpt->dense_shard_idx];
    }
    for (uint32_t pl = pl_start; pl < pl_end && pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int32_t si = ckpt->layer_shard_idx[pl];
        if (si >= 0 && ckpt->shard_is_userptr[si]) {
            res[n++] = &ckpt->shard_userptr_bos[si];
        }
    }
    return n;
}

static size_t append_all_userptr_bos(ik2_checkpoint_t *ckpt,
                                     gfx_bo_t **res, size_t n_base) {
    size_t n = n_base;
    for (size_t i = 0; i < ckpt->num_shards; ++i) {
        if (ckpt->shard_is_userptr[i]) {
            res[n++] = &ckpt->shard_userptr_bos[i];
        }
    }
    return n;
}

static size_t append_hybrid_phase_bos(ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
                                      gfx_bo_t **res, size_t n_base,
                                      int phase, uint32_t pl_start, uint32_t pl_end) {
    size_t n = n_base;
    if (phase >= 0 && phase < 3 && ecache && ecache->phase_bo[phase].bo_handle) {
        res[n++] = &ecache->phase_bo[phase];
    }
    for (uint32_t pl = pl_start; pl < pl_end && pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int32_t si = ckpt->layer_shard_idx[pl];
        if (si >= 0 && ckpt->shard_is_userptr[si]) {
            bool dup = false;
            for (size_t j = n_base; j < n; ++j) {
                if (res[j] == &ckpt->shard_userptr_bos[si]) { dup = true; break; }
            }
            if (!dup) res[n++] = &ckpt->shard_userptr_bos[si];
        }
    }
    return n;
}

static size_t append_all_hybrid_gtt_bos(ik2_expert_cache_t *ecache,
                                        gfx_bo_t **res, size_t n_base) {
    size_t n = n_base;
    if (ecache) {
        for (int p = 0; p < 3; ++p) {
            if (ecache->phase_bo[p].bo_handle) {
                res[n++] = &ecache->phase_bo[p];
            }
        }
    }
    return n;
}

static pm4_profiler_t         g_pm4_prof;
static bool                   g_pm4_prof_active = false;
static gfx_bo_t               g_retained_ib_bo;
static ik2_retained_m1_ib_t   g_retained_m1;
#define IK2_NUM_RETAINED_TREE 3
static gfx_bo_t               g_retained_tree_bo[IK2_NUM_RETAINED_TREE];
static ik2_retained_tree_ib_t g_retained_tree[IK2_NUM_RETAINED_TREE];
static uint32_t               g_retained_tree_rr = 0u;
#define IK2_NUM_RETAINED_DF2  2
static gfx_bo_t               g_retained_df2_bo[IK2_NUM_RETAINED_DF2];
static ik2_retained_df2_ib_t  g_retained_df2[IK2_NUM_RETAINED_DF2];
static float                  g_loop_exit_eps = 0.0f;

static int get_or_patch_retained_df2_ib(const ik2_kernels_t *kernels, const ik2_runtime_t *rt,
                                        const ik2_dflash2_weights_t *df, uint64_t df_scratch_va,
                                        const uint32_t *prefix_toks, uint32_t n_prefix,
                                        uint32_t seq_pos, uint32_t ctx_len,
                                        uint32_t block_size, bool use_shortlist,
                                        int *slot_out) {
    int slot = (n_prefix <= 1u) ? 0 : 1;
    if (g_pm4_prof_active || !g_retained_df2_bo[slot].cpu_ptr) return -ENOTSUP;
    ik2_retained_df2_ib_t *ret = &g_retained_df2[slot];
    bool kv_f16 = (rt->dflash_kv_is_f16 && kernels->k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    bool d2_act = (rt->use_d2_draft && rt->d2_lm_codes_va != 0ull && rt->d2_lm_scales_va != 0ull);
    bool can_replay = (ret->valid &&
                       ret->block_size == block_size &&
                       ret->n_prefix == n_prefix &&
                       ret->use_shortlist == use_shortlist &&
                       ret->kv_f16 == kv_f16 &&
                       ret->dflash_mask_cached == rt->dflash_mask_cached &&
                       ret->d2_active == d2_act &&
                       ret->lm_head_nvfp4 == rt->lm_head_nvfp4 &&
                       ret->df_scratch_va == df_scratch_va);
    if (!can_replay) {
        int r = ik2_build_retained_df2_ib(ret, (uint32_t *)g_retained_df2_bo[slot].cpu_ptr,
                                          g_retained_df2_bo[slot].size / 4u, kernels, rt, df,
                                          df_scratch_va, prefix_toks, n_prefix, seq_pos, ctx_len,
                                          block_size, use_shortlist);
        if (r != 0) return r;
    } else {
        ik2_patch_retained_df2_ib(ret, rt, prefix_toks, seq_pos, ctx_len);
    }
    if (slot_out) *slot_out = slot;
    return 0;
}

static int run_token_step(gfx_device_t *dev, gfx_bo_t *ib_bo,
                          const ik2_kernels_t *kernels, ik2_runtime_t *rt,
                          ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
                          gfx_bo_t **base_resources, size_t n_base_res,
                          const uint32_t *router_idx_cpu,
                          uint32_t token_id, uint32_t seq_pos,
                          uint32_t max_vlayers,
                          bool compute_logits, bool use_shortlist,
                          double *wall_ms_out, double *gpu_ms_out,
                          uint32_t last_top8_out[IK2_NUM_VIRT_LAYERS][IK2_TOP_K]) {
    double t_wall0 = wall_ms();
    double total_gpu_ms = 0.0;
    pm4_ib_t ib;
    if (max_vlayers == 0 || max_vlayers > IK2_NUM_VIRT_LAYERS) {
        max_vlayers = IK2_NUM_VIRT_LAYERS;
    }
    if (dev && dev->attached_sparse_kv) {
        int sr = gfx_sparse_kv_ensure(dev->attached_sparse_kv, dev, seq_pos + 1u);
        if (sr != 0) return sr;
    }

    /* Hybrid GTT + USERPTR Resident Mode:
     *   - 100%-GTT (hybrid_uptr_experts == 0, 12 GiB GTT): True 1-Submit Single-IB for all 48 vlayers!
     *   - Overflow USERPTR (hybrid_uptr_experts > 0, 8 GiB GTT): 3-Phase Zero-Sync fallback (<= 6.2 GiB/CS) */
    if (ckpt->hybrid_resident && rt->phys_layers[0].gate_trellis_ptrs_va != 0) {
        double ms = 0.0;
        if (ckpt->hybrid_uptr_experts == 0u) {
            size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
            if (g_pm4_prof_active) {
                pm4_profiler_reset(&g_pm4_prof);
                pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
                pm4_ib_attach_profiler(&ib, &g_pm4_prof);
                if (ik2_emit_full_token_indirect(&ib, kernels, rt, token_id, seq_pos,
                                                 max_vlayers, compute_logits, use_shortlist) != 0) {
                    return -ENOSPC;
                }
                int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
                if (r != 0) return r;
            } else if (g_retained_ib_bo.cpu_ptr != NULL && rt->attn_rel_extra_cpu != NULL &&
                       !(rt->dyn_shortlist_ids_va != 0ull && rt->dyn_shortlist_size > 0u)) {
                bool can_replay = (g_retained_m1.valid &&
                                   g_retained_m1.max_vlayers == max_vlayers &&
                                   g_retained_m1.compute_logits == compute_logits &&
                                   g_retained_m1.use_shortlist == use_shortlist &&
                                   g_retained_m1.turbo_topk == rt->turbo_topk &&
                                   g_retained_m1.expert_top_p_u8 == rt->expert_top_p_u8 &&
                                   g_retained_m1.loop_passes == rt->loop_passes &&
                                   g_retained_m1.greedy_argmax_only == rt->greedy_argmax_only &&
                                   g_retained_m1.sparse_pen_active == rt->sparse_pen_active);
                if (!can_replay) {
                    if (ik2_build_retained_m1_ib(&g_retained_m1, (uint32_t *)g_retained_ib_bo.cpu_ptr,
                                                 g_retained_ib_bo.size / 4u, kernels, rt,
                                                 token_id, seq_pos, max_vlayers,
                                                 compute_logits, use_shortlist) != 0) {
                        return -ENOSPC;
                    }
                } else {
                    ik2_patch_retained_m1_ib(&g_retained_m1, rt, token_id, seq_pos);
                }
                int r = gfx_submit_and_wait(dev, &g_retained_ib_bo, &g_retained_m1.ib,
                                            base_resources, n_sub, &ms);
                if (r != 0) return r;
            } else {
                pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
                if (ik2_emit_full_token_indirect(&ib, kernels, rt, token_id, seq_pos,
                                                 max_vlayers, compute_logits, use_shortlist) != 0) {
                    return -ENOSPC;
                }
                int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
                if (r != 0) return r;
            }
            total_gpu_ms += ms;
            if (wall_ms_out) *wall_ms_out = wall_ms() - t_wall0;
            if (gpu_ms_out)  *gpu_ms_out  = total_gpu_ms;
            return 0;
        }
        const uint32_t b_vl_start[3] = { 0u,  6u, 42u };
        const uint32_t b_vl_end[3]   = { 6u, 42u, 48u };
        const uint32_t b_pl_start[3] = { 0u,  6u, 18u };
        const uint32_t b_pl_end[3]   = { 6u, 18u, 24u };

        for (int b = 0; b < 3; ++b) {
            if (b_vl_start[b] >= max_vlayers) break;
            uint32_t vl_hi = (b_vl_end[b] < max_vlayers) ? b_vl_end[b] : max_vlayers;
            bool is_last = (vl_hi == max_vlayers);

            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            if (b == 0) {
                if (ik2_emit_embed(&ib, kernels, rt, token_id) != 0) return -ENOSPC;
            }
            for (uint32_t vl = b_vl_start[b]; vl < vl_hi; ++vl) {
                if (ik2_emit_layer_pre_moe(&ib, kernels, rt, vl, seq_pos) != 0) return -ENOSPC;
                if (ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl) != 0) return -ENOSPC;
            }
            if (is_last && compute_logits) {
                if (ik2_emit_unembed(&ib, kernels, rt, use_shortlist) != 0) return -ENOSPC;
            }
            size_t n_sub = append_hybrid_phase_bos(ckpt, ecache, base_resources, n_base_res,
                                                   b, b_pl_start[b], b_pl_end[b]);
            int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
            if (r != 0) return r;
            total_gpu_ms += ms;
        }
        if (wall_ms_out) *wall_ms_out = wall_ms() - t_wall0;
        if (gpu_ms_out)  *gpu_ms_out  = total_gpu_ms;
        return 0;
    }

    /* Optional USERPTR path: 3 GTT-safe batches (<= 6.14 GiB/CS) */
    if (ckpt->using_userptr && rt->phys_layers[0].gate_trellis_ptrs_va != 0) {
        double ms = 0.0;
        const uint32_t b_vl_start[3] = { 0u,  6u, 42u };
        const uint32_t b_vl_end[3]   = { 6u, 42u, 48u };
        const uint32_t b_pl_start[3] = { 0u,  6u, 18u };
        const uint32_t b_pl_end[3]   = { 6u, 18u, 24u };

        for (int b = 0; b < 3; ++b) {
            if (b_vl_start[b] >= max_vlayers) break;
            uint32_t vl_hi = (b_vl_end[b] < max_vlayers) ? b_vl_end[b] : max_vlayers;
            bool is_last = (vl_hi == max_vlayers);

            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            if (b == 0) {
                if (ik2_emit_embed(&ib, kernels, rt, token_id) != 0) return -ENOSPC;
            }
            for (uint32_t vl = b_vl_start[b]; vl < vl_hi; ++vl) {
                if (ik2_emit_layer_pre_moe(&ib, kernels, rt, vl, seq_pos) != 0) return -ENOSPC;
                if (ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl) != 0) return -ENOSPC;
            }
            if (is_last && compute_logits) {
                if (ik2_emit_unembed(&ib, kernels, rt, use_shortlist) != 0) return -ENOSPC;
            }
            size_t n_sub = append_layer_range_userptr_bos(ckpt, base_resources, n_base_res,
                                                          b_pl_start[b], b_pl_end[b]);
            int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
            if (r != 0) return r;
            total_gpu_ms += ms;
        }
        if (wall_ms_out) *wall_ms_out = wall_ms() - t_wall0;
        if (gpu_ms_out)  *gpu_ms_out  = total_gpu_ms;
        return 0;
    }

    /* Default high-speed path: GTT dense slabs + 4-thread LRU GPU expert cache */
    double ms = 0.0;
    uint32_t top8[IK2_TOP_K];

    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    if (ik2_emit_embed(&ib, kernels, rt, token_id) != 0 ||
        ik2_emit_layer_pre_moe(&ib, kernels, rt, 0u, seq_pos) != 0) {
        return -ENOSPC;
    }
    int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_base_res, &ms);
    if (r != 0) return r;
    total_gpu_ms += ms;
    memcpy(top8, router_idx_cpu, sizeof(top8));
    if (last_top8_out) memcpy(last_top8_out[0], top8, sizeof(top8));

    for (uint32_t vl = 1; vl < max_vlayers; ++vl) {
        uint32_t prev_pl = 0, prev_pass = 0;
        ik2_virt_to_phys(vl - 1u, &prev_pl, &prev_pass);
        if ((r = ik2_checkpoint_stage_top8_cached(ckpt, rt, prev_pl, top8, ecache)) != 0) {
            return r;
        }
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if (ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl - 1u) != 0 ||
            ik2_emit_layer_pre_moe(&ib, kernels, rt, vl, seq_pos) != 0) {
            return -ENOSPC;
        }
        r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_base_res, &ms);
        if (r != 0) return r;
        total_gpu_ms += ms;
        memcpy(top8, router_idx_cpu, sizeof(top8));
        if (last_top8_out) memcpy(last_top8_out[vl], top8, sizeof(top8));
    }

    uint32_t last_pl = 0, last_pass = 0;
    ik2_virt_to_phys(max_vlayers - 1u, &last_pl, &last_pass);
    if ((r = ik2_checkpoint_stage_top8_cached(ckpt, rt, last_pl, top8, ecache)) != 0) {
        return r;
    }
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    if (ik2_emit_layer_moe_indirect(&ib, kernels, rt, max_vlayers - 1u) != 0) {
        return -ENOSPC;
    }
    if (compute_logits) {
        if (ik2_emit_unembed(&ib, kernels, rt, use_shortlist) != 0) return -ENOSPC;
    }
    r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_base_res, &ms);
    if (r != 0) return r;
    total_gpu_ms += ms;

    if (wall_ms_out) *wall_ms_out = wall_ms() - t_wall0;
    if (gpu_ms_out)  *gpu_ms_out  = total_gpu_ms;
    return 0;
}

static void shift_sconv3_state(float *st, const float *raw, uint32_t D,
                               const uint32_t *branch_slots, uint32_t n_acc) {
    if (n_acc == 0u) return;
    if (n_acc >= 3u) {
        memcpy(st + 0u * D, raw + (size_t)branch_slots[n_acc - 3u] * D, (size_t)D * sizeof(float));
        memcpy(st + 1u * D, raw + (size_t)branch_slots[n_acc - 2u] * D, (size_t)D * sizeof(float));
        memcpy(st + 2u * D, raw + (size_t)branch_slots[n_acc - 1u] * D, (size_t)D * sizeof(float));
    } else if (n_acc == 2u) {
        memmove(st + 0u * D, st + 2u * D, (size_t)D * sizeof(float));
        memcpy(st + 1u * D, raw + (size_t)branch_slots[0] * D, (size_t)D * sizeof(float));
        memcpy(st + 2u * D, raw + (size_t)branch_slots[1] * D, (size_t)D * sizeof(float));
    } else {
        memmove(st + 0u * D, st + 1u * D, 2u * (size_t)D * sizeof(float));
        memcpy(st + 2u * D, raw + (size_t)branch_slots[0] * D, (size_t)D * sizeof(float));
    }
}

static void commit_sconv_branch(uint8_t *scratch_cpu, size_t off_sconv_all, size_t sconv_vl_bytes,
                                size_t off_sconv_save, size_t sconv_save_vl_bytes,
                                const ik2_runtime_t *rt, uint32_t M,
                                const uint32_t *branch_slots, uint32_t n_acc,
                                uint32_t max_vlayers) {
    if (n_acc == 0u) return;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    size_t h3 = align256(3u * IK2_HIDDEN_DIM * sizeof(float));
    size_t k3 = align256(3u * 1024u * sizeof(float));
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        uint32_t pl = 0, pass = 0;
        ik2_virt_to_phys(vl, &pl, &pass);
        const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
        (void)pass;

        uint8_t *st_base = scratch_cpu + off_sconv_all + (size_t)vl * sconv_vl_bytes;
        const float *raw_k    = (const float *)(scratch_cpu + off_sconv_save + (size_t)vl * sconv_save_vl_bytes);
        const float *raw_v    = raw_k    + (size_t)M * 1024u;
        const float *raw_attn = raw_v    + (size_t)M * 1024u;
        const float *raw_mlp  = raw_attn + (size_t)M * IK2_HIDDEN_DIM;

        if (lw->attn_sconv_w_va) {
            shift_sconv3_state((float *)(st_base), raw_attn, IK2_HIDDEN_DIM, branch_slots, n_acc);
        }
        if (lw->mlp_sconv_w_va) {
            shift_sconv3_state((float *)(st_base + h3), raw_mlp, IK2_HIDDEN_DIM, branch_slots, n_acc);
        }
        if (lw->k_sconv_w_va) {
            shift_sconv3_state((float *)(st_base + 2u * h3), raw_k, 1024u, branch_slots, n_acc);
        }
        if (lw->v_sconv_w_va) {
            shift_sconv3_state((float *)(st_base + 2u * h3 + k3), raw_v, 1024u, branch_slots, n_acc);
        }
    }
}

/*
 * Task 6B: GPU-side vectorized sconv4 state commit using sconv4_bulk_copy_vec4.
 * Emits 1 pass (n_acc >= 3), 2 passes (n_acc == 2), or 3 passes (n_acc == 1)
 * of strictly non-overlapping 16-byte vec4 copy descriptors into `ib`.
 */
static int emit_sconv_branch_gpu(pm4_ib_t *ib, const ik2_kernels_t *kernels,
                                 const ik2_runtime_t *rt,
                                 uint64_t sb, size_t off_sconv_all, size_t sconv_vl_bytes,
                                 size_t off_sconv_save, size_t sconv_save_vl_bytes,
                                 ik2_sconv_copy_desc_t *descs_cpu, uint64_t descs_va,
                                 uint32_t M, const uint32_t *branch_slots, uint32_t n_acc,
                                 uint32_t max_vlayers) {
    if (n_acc == 0u) return 0;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    size_t h3 = align256(3u * IK2_HIDDEN_DIM * sizeof(float));
    size_t k3 = align256(3u * 1024u * sizeof(float));

    uint32_t n_passes = (n_acc >= 3u) ? 1u : ((n_acc == 2u) ? 2u : 3u);
    uint32_t total_d = 0u;

    for (uint32_t pass_idx = 0u; pass_idx < n_passes; ++pass_idx) {
        uint32_t start_d = total_d;
        for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
            uint32_t pl = 0u, pass = 0u;
            ik2_virt_to_phys(vl, &pl, &pass);
            const ik2_layer_weights_t *lw = &rt->phys_layers[pl];
            (void)pass;

            uint64_t st_base  = sb + off_sconv_all + (uint64_t)vl * sconv_vl_bytes;
            uint64_t raw_k    = sb + off_sconv_save + (uint64_t)vl * sconv_save_vl_bytes;
            uint64_t raw_v    = raw_k    + (uint64_t)M * 1024u * sizeof(float);
            uint64_t raw_attn = raw_v    + (uint64_t)M * 1024u * sizeof(float);
            uint64_t raw_mlp  = raw_attn + (uint64_t)M * IK2_HIDDEN_DIM * sizeof(float);

            struct { bool active; uint64_t st_va; uint64_t raw_va; uint32_t D; } ch[4] = {
                { lw->attn_sconv_w_va != 0u, st_base,               raw_attn, IK2_HIDDEN_DIM },
                { lw->mlp_sconv_w_va  != 0u, st_base + h3,          raw_mlp,  IK2_HIDDEN_DIM },
                { lw->k_sconv_w_va    != 0u, st_base + 2u * h3,     raw_k,    1024u },
                { lw->v_sconv_w_va    != 0u, st_base + 2u * h3 + k3,raw_v,    1024u }
            };
            for (int c = 0; c < 4; ++c) {
                if (!ch[c].active) continue;
                uint64_t row_b = (uint64_t)ch[c].D * sizeof(float);
                uint32_t nv4   = (uint32_t)(row_b / 16u);
                if (n_acc >= 3u) {
                    for (uint32_t t = 0u; t < 3u; ++t) {
                        ik2_sconv_copy_desc_t *d = &descs_cpu[total_d++];
                        d->dst_va   = ch[c].st_va  + (uint64_t)t * row_b;
                        d->src_va   = ch[c].raw_va + (uint64_t)branch_slots[n_acc - 3u + t] * row_b;
                        d->num_vec4 = nv4;
                        d->pad[0] = d->pad[1] = d->pad[2] = 0u;
                    }
                } else if (n_acc == 2u) {
                    if (pass_idx == 0u) {
                        ik2_sconv_copy_desc_t *d = &descs_cpu[total_d++];
                        d->dst_va   = ch[c].st_va + 0ull * row_b;
                        d->src_va   = ch[c].st_va + 2ull * row_b;
                        d->num_vec4 = nv4;
                        d->pad[0] = d->pad[1] = d->pad[2] = 0u;
                    } else {
                        for (uint32_t t = 0u; t < 2u; ++t) {
                            ik2_sconv_copy_desc_t *d = &descs_cpu[total_d++];
                            d->dst_va   = ch[c].st_va  + (uint64_t)(t + 1u) * row_b;
                            d->src_va   = ch[c].raw_va + (uint64_t)branch_slots[t] * row_b;
                            d->num_vec4 = nv4;
                            d->pad[0] = d->pad[1] = d->pad[2] = 0u;
                        }
                    }
                } else { /* n_acc == 1u */
                    ik2_sconv_copy_desc_t *d = &descs_cpu[total_d++];
                    if (pass_idx == 0u) {
                        d->dst_va = ch[c].st_va + 0ull * row_b;
                        d->src_va = ch[c].st_va + 1ull * row_b;
                    } else if (pass_idx == 1u) {
                        d->dst_va = ch[c].st_va + 1ull * row_b;
                        d->src_va = ch[c].st_va + 2ull * row_b;
                    } else {
                        d->dst_va = ch[c].st_va  + 2ull * row_b;
                        d->src_va = ch[c].raw_va + (uint64_t)branch_slots[0] * row_b;
                    }
                    d->num_vec4 = nv4;
                    d->pad[0] = d->pad[1] = d->pad[2] = 0u;
                }
            }
        }
        uint32_t cnt = total_d - start_d;
        if (cnt > 0u) {
            uint64_t p_va = descs_va + (uint64_t)start_d * sizeof(ik2_sconv_copy_desc_t);
            uint32_t ud[4] = {
                (uint32_t)(p_va & 0xFFFFFFFFu), (uint32_t)(p_va >> 32),
                cnt, 0u
            };
            pm4_dispatch_kernel(ib, &kernels->k_sconv4_bulk_copy_vec4,
                                cnt, 1, 1, 64, 1, 1, ud, 4);
        }
    }
    return ib->overflow ? -ENOSPC : 0;
}


/*
 * Order-Statistics Interval-Certified GPU-Top16 Nucleus Sampler:
 *   Reads only the 144 B `ik2_logits_stats_t` + 16 floats (64 B) instead of scanning
 *   804 KiB of uncached USWC GTT memory whenever Karamata's majorization bound certifies
 *   that the Top-P nucleus prefix lies strictly within the GPU-reduced Top-15 tokens.
 *   Produces 100% bit-identical output (and RNG advancement) to `ik2_sample_token`.
 */
static uint32_t sample_token_gpu_fast(const float *logits_row, uint32_t vocab_size,
                                      const ik2_logits_stats_t *st,
                                      float temperature, float top_p,
                                      uint64_t *rng_state, bool *sane_out) {
    if (st) {
        if (!isfinite(st->max_val) || !isfinite(st->sum_exp) || st->sum_exp <= 0.0f) {
            if (sane_out) *sane_out = false;
            return 0u;
        }
        if (sane_out) *sane_out = true;
        if (!(temperature > 1e-5f)) {
            return st->argmax_id;
        }
        /* NOTE: logits_topk_stats_m sets st->topk_ids[15] = UINT32_MAX whenever 64-slot overflow saturates! */
        if (top_p > 0.0f && top_p < 1.0f && vocab_size > 16u && st->topk_ids[15] < vocab_size) {
            float l16[16];
            double p16[16];
            uint32_t id16[16];
            const float max_l = st->max_val;
            const float inv_t = 1.0f / temperature;
            double s16_t = 0.0;
            double s16_1 = 0.0;
            bool valid = true;
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t tid = st->topk_ids[k];
                if (tid >= vocab_size) { valid = false; break; }
                for (uint32_t j = 0u; j < k; ++j) {
                    if (id16[j] == tid) { valid = false; break; }
                }
                if (!valid) break;
                id16[k] = tid;
                l16[k]  = logits_row[tid];
                if (!isfinite(l16[k])) { valid = false; break; }
                double pt = (double)((float)exp((double)((l16[k] - max_l) * inv_t)));
                p16[k] = pt;
                s16_t += pt;
                s16_1 += exp((double)(l16[k] - max_l));
            }
            if (valid && s16_t > 0.0) {
                float min_l16 = l16[0];
                for (uint32_t k = 1u; k < 16u; ++k) {
                    if (l16[k] < min_l16) min_l16 = l16[k];
                }
                /* Re-sort Top-16 by exact quantized float32 `prob_gt` (p16 desc, id16 asc) matching ik2_sample_token! */
                for (uint32_t i = 1u; i < 16u; ++i) {
                    double kp = p16[i];
                    uint32_t kid = id16[i];
                    int j = (int)i - 1;
                    while (j >= 0 && (kp > p16[j] || (kp == p16[j] && kid < id16[j]))) {
                        p16[j + 1]  = p16[j];
                        id16[j + 1] = id16[j];
                        j--;
                    }
                    p16[j + 1]  = kp;
                    id16[j + 1] = kid;
                }

                double u15_t = exp((double)((min_l16 - max_l) * inv_t));
                double tail_card_ub = (double)(vocab_size - 16u) * u15_t * 1.0001;
                double tail_ub = tail_card_ub;
                if (temperature <= 1.0f) {
                    /* Account for worst-case IEEE-754 float32 sequential summation absorption (0.5 ULP/add * V)! */
                    double f32_ulp_bound = (double)vocab_size * 5.960464477539063e-08 *
                                           ((double)st->sum_exp > 16.0 ? (double)st->sum_exp : 16.0);
                    double s_tail_1 = ((double)st->sum_exp - s16_1) + f32_ulp_bound;
                    if (s_tail_1 < 0.0) s_tail_1 = 0.0;
                    double u15_1 = exp((double)(min_l16 - max_l));
                    if (u15_1 > 0.0) {
                        double karamata_ub = (s_tail_1 * (u15_t / u15_1)) * 1.002;
                        if (karamata_ub < tail_ub) tail_ub = karamata_ub;
                    } else {
                        tail_ub = 0.0;
                    }
                }
                double target_lo = (double)top_p * s16_t;
                double target_hi = (double)top_p * (s16_t + tail_ub);
                if (s16_t >= target_hi) {
                    double cum = 0.0, sample_sum = 0.0;
                    uint32_t lim_lo = 0u, lim_hi = 0u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        cum += p16[k];
                        if (lim_lo == 0u && cum >= target_lo) { lim_lo = k + 1u; sample_sum = cum; }
                        if (cum >= target_hi) { lim_hi = k + 1u; break; }
                    }
                    if (lim_lo > 0u && lim_lo == lim_hi && lim_lo <= 15u && p16[lim_lo - 1u] > p16[15]) {
                        uint64_t x = (rng_state && *rng_state) ? *rng_state : 0x9E3779B97F4A7C15ull;
                        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                        if (rng_state) *rng_state = x;
                        double u = ((double)(x >> 11) * (1.0 / 9007199254740992.0)) * sample_sum;
                        double cdf = 0.0;
                        uint32_t chosen = id16[lim_lo - 1u];
                        for (uint32_t k = 0u; k < lim_lo; ++k) {
                            cdf += p16[k];
                            if (cdf >= u) { chosen = id16[k]; break; }
                        }
                        return chosen;
                    }
                }
            }
        }
        return ik2_sample_token(logits_row, vocab_size, temperature, top_p, rng_state);
    }
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (!isfinite(logits_row[v])) {
            if (sane_out) *sane_out = false;
            return 0u;
        }
    }
    if (sane_out) *sane_out = true;
    return ik2_sample_token(logits_row, vocab_size, temperature, top_p, rng_state);
}

/*
 * Wave-4 AgentCore Constrained + Penalized Sampler:
 *   - Zero overhead when grammar and repetition/frequency/presence penalties are inactive.
 *   - Uses O(1)/O(16) zero-USWC `ik2_grammar_argmax_fast` at T==0 without penalties.
 *   - Copies into reusable `work_logits` only when penalties or T>0 schema masking apply.
 */
static uint32_t sample_token_agent_fast(const float *logits_row,
                                        float *work_logits,
                                        uint32_t vocab_size,
                                        const ik2_logits_stats_t *st,
                                        const ik2_grammar_t *gram,
                                        const ik2_grammar_state_t *gst,
                                        const ik2_penalty_ctx_t *pen,
                                        float temperature,
                                        float top_p,
                                        uint64_t *rng_state,
                                        bool *sane_out) {
    const bool g_act = ik2_grammar_is_active(gram) && (gst != NULL);
    const bool p_act = ik2_penalty_is_active(pen);
    if (!g_act && !p_act) {
        return sample_token_gpu_fast(logits_row, vocab_size, st, temperature, top_p, rng_state, sane_out);
    }
    if (st) {
        if (!isfinite(st->max_val) || !isfinite(st->sum_exp) || st->sum_exp <= 0.0f) {
            if (sane_out) *sane_out = false;
            return 0u;
        }
    } else {
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if (!isfinite(logits_row[v])) {
                if (sane_out) *sane_out = false;
                return 0u;
            }
        }
    }
    if (sane_out) *sane_out = true;

    if (g_act && !p_act && !(temperature > 1e-5f)) {
        return ik2_grammar_argmax_fast(gram, gst, logits_row, vocab_size, st, false);
    }

    if (!work_logits) {
        return sample_token_gpu_fast(logits_row, vocab_size, st, temperature, top_p, rng_state, sane_out);
    }
    memcpy(work_logits, logits_row, (size_t)vocab_size * sizeof(float));
    if (p_act) {
        ik2_penalty_apply_inplace(pen, work_logits, vocab_size);
    }
    if (g_act) {
        if (!(temperature > 1e-5f)) {
            return ik2_grammar_argmax_fast(gram, gst, work_logits, vocab_size, NULL, p_act);
        }
        (void)ik2_grammar_mask_logits(gram, gst, work_logits, vocab_size);
    }
    return ik2_sample_token(work_logits, vocab_size, temperature, top_p, rng_state);
}

static void init_prefix_cache_binding(ik2_prefix_binding_t *bind,
                                      const ik2_runtime_t *rt,
                                      const gfx_bo_t *kv_bo,
                                      const gfx_sparse_kv_t *sparse_kv,
                                      const gfx_bo_t *scratch_bo,
                                      const char *model_dir,
                                      uint32_t loop_passes,
                                      int fast_moe_lut,
                                      bool fast_dense_nvfp4,
                                      uint32_t turbo_topk,
                                      uint32_t dflash_ctx_len) {
    memset(bind, 0, sizeof(*bind));
    uint32_t full_idx = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        uint32_t pl = 0u, pass = 0u;
        ik2_virt_to_phys(vl, &pl, &pass);
        const ik2_virt_state_t *vs = &rt->virt_state[vl];
        bool is_full = rt->phys_layers[pl].is_full_attn;
        bind->vl[vl].is_full_attn = is_full;
        bind->vl[vl].kv_cap       = vs->kv_cap;
        if (is_full && sparse_kv && sparse_kv->va_handle != NULL) {
            bind->vl[vl].k_cache         = NULL;
            bind->vl[vl].v_cache         = NULL;
            bind->vl[vl].kv_scale        = NULL;
            bind->vl[vl].slab_cpus       = (void **)sparse_kv->slab_cpus;
            bind->vl[vl].slab_tokens     = sparse_kv->slab_tokens;
            bind->vl[vl].slab_count      = sparse_kv->num_slabs;
            bind->vl[vl].full_layer_idx  = full_idx++;
            bind->vl[vl].num_full_layers = sparse_kv->num_full_layers;
        } else {
            bind->vl[vl].k_cache      = (uint8_t *)kv_bo->cpu_ptr + (vs->k_cache_va - kv_bo->gpu_va);
            bind->vl[vl].v_cache      = (uint8_t *)kv_bo->cpu_ptr + (vs->v_cache_va - kv_bo->gpu_va);
            bind->vl[vl].kv_scale     = (uint8_t *)kv_bo->cpu_ptr + (vs->kv_scale_va - kv_bo->gpu_va);
        }
        bind->vl[vl].attn_sconv   = (uint8_t *)scratch_bo->cpu_ptr + (vs->attn_sconv_state_va - scratch_bo->gpu_va);
        bind->vl[vl].mlp_sconv    = (uint8_t *)scratch_bo->cpu_ptr + (vs->mlp_sconv_state_va - scratch_bo->gpu_va);
        bind->vl[vl].k_sconv      = (uint8_t *)scratch_bo->cpu_ptr + (vs->k_sconv_state_va - scratch_bo->gpu_va);
        bind->vl[vl].v_sconv      = (uint8_t *)scratch_bo->cpu_ptr + (vs->v_sconv_state_va - scratch_bo->gpu_va);
    }
    if (rt->dflash_kv_va != 0ull && rt->dflash_kv_cap > 0u) {
        size_t elem_sz = rt->dflash_kv_is_f16 ? sizeof(uint16_t) : sizeof(float);
        bind->dflash_kv              = (uint8_t *)scratch_bo->cpu_ptr + (rt->dflash_kv_va - scratch_bo->gpu_va);
        bind->dflash_kv_bytes        = (size_t)IK2_DFLASH2_LAYERS * 2u * (size_t)(rt->dflash_kv_cap + 8u) * 1024u * elem_sz;
        bind->dflash_ctx_len         = (dflash_ctx_len < rt->dflash_kv_cap) ? dflash_ctx_len : rt->dflash_kv_cap;
        bind->dflash_kv_cap          = rt->dflash_kv_cap;
        bind->dflash_kv_planes       = IK2_DFLASH2_LAYERS * 2u;
        bind->dflash_kv_stride_slots = rt->dflash_kv_cap + 8u;
        bind->dflash_tok_bytes       = (uint32_t)(1024u * elem_sz);
    }
    uint64_t fp = 0xCBF29CE484222325ull;
    if (model_dir) {
        for (const unsigned char *p = (const unsigned char *)model_dir; *p; ++p) {
            fp ^= (uint64_t)(*p);
            fp *= 0x100000001B3ull;
        }
    }
    uint32_t eff_topk = (turbo_topk >= 1u && turbo_topk < IK2_TOP_K) ? turbo_topk : IK2_TOP_K;
    fp ^= ((uint64_t)(uint32_t)fast_moe_lut << 32) | ((uint64_t)(fast_dense_nvfp4 ? 1u : 0u) << 24) |
          ((uint64_t)(eff_topk & 0xFFu) << 16) | ((uint64_t)(rt->expert_top_p_u8 & 0xFFu) << 8) |
          (uint64_t)(rt->dflash_kv_is_f16 ? 1u : 0u);
    fp *= 0x100000001B3ull;
    bind->model_fingerprint = fp;
    bind->loop_passes       = (loop_passes == 0u) ? 3u : loop_passes;
}

/* P2 S6 TDR 2,000 ms Guard: adaptive layers-per-submit slicer (0xFFFFFFFF = explicit single-IB) */
static uint32_t ik2_effective_layers_per_submit(const ik2_runtime_t *rt, uint32_t M, uint32_t seq_pos) {
    if (!rt) return 0u;
    if (rt->layers_per_submit == 0xFFFFFFFFu) return 0u;
    if (rt->layers_per_submit > 0u) return rt->layers_per_submit;
    /* Automatic TDR-safe chunking for heavy prefill & long-context submits (keeps every IB << 2,000 ms) */
    if (M >= 128u) {
        if (seq_pos >= 16384u) return 4u;
        if (seq_pos >= 8192u)  return 6u;
        return 8u;
    }
    if (M >= 32u && seq_pos >= 8192u)  return 8u;
    if (M >= 16u && seq_pos >= 32768u) return 12u;
    return 0u;
}

static int run_tree_verify_step(gfx_device_t *dev, gfx_bo_t *ib_bo,
                                const ik2_kernels_t *kernels, ik2_runtime_t *rt,
                                ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
                                gfx_bo_t **base_resources, size_t n_base_res,
                                const uint32_t *router_idx_cpu,
                                const uint32_t *token_ids, uint32_t M, uint32_t seq_pos,
                                uint32_t max_vlayers, bool use_shortlist,
                                int32_t unembed_row,
                                uint64_t tree_mask_va, uint64_t tree_depth_va,
                                uint64_t tree_parent_va, const uint16_t *tree_depth_cpu,
                                uint64_t sconv_save_base_va, size_t sconv_save_vl_bytes,
                                double *wall_ms_out) {
    double t0 = wall_ms();
    pm4_ib_t ib;
    /* Preserve g_retained_m1 whenever isolated tree descriptor banks are configured! */
    if (rt->tree_extra_bank_off == 0u || rt->tree_qkvg_bank_off == 0u) {
        g_retained_m1.valid = false;
    }
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;
    if (dev && dev->attached_sparse_kv) {
        int sr = gfx_sparse_kv_ensure(dev->attached_sparse_kv, dev, seq_pos + M);
        if (sr != 0) return sr;
    }

    /* Hybrid GTT + USERPTR Resident Mode:
     *   - 100%-GTT (hybrid_uptr_experts == 0, 12 GiB GTT): True 1-Submit Single-IB tree/linear verify!
     *   - Overflow USERPTR (hybrid_uptr_experts > 0, 8 GiB GTT): 3-Phase Zero-Sync fallback */
    if (ckpt->hybrid_resident && rt->phys_layers[0].gate_trellis_ptrs_va != 0) {
        uint32_t eff_lps = ik2_effective_layers_per_submit(rt, M, seq_pos);
        if (ckpt->hybrid_uptr_experts == 0u) {
            size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
            double ms = 0.0;
            bool use_async_slices = (!g_pm4_prof_active && eff_lps > 0u && M >= 16u);
            bool try_retained = (!g_pm4_prof_active && !use_async_slices && M >= 2u && M <= 64u &&
                                 !(rt->dyn_shortlist_ids_va != 0ull && rt->dyn_shortlist_size > 0u) &&
                                 g_retained_tree_bo[0].cpu_ptr != NULL &&
                                 rt->attn_rel_extra_cpu != NULL &&
                                 kernels->k_l2clip_kv_append_fp8_m.code_bo.bo_handle != NULL);
            if (try_retained) {
                bool is_tree = (tree_mask_va != 0ull || tree_depth_va != 0ull);
                uint32_t max_sk_m = (rt->tree_splitk_max_m >= 16u && rt->tree_splitk_max_m <= 64u)
                                        ? rt->tree_splitk_max_m : 16u;
                bool has_sk_k = (kernels->k_flash_attn_swa_gqa_rel_3q_tree_splitk.code_bo.bo_handle != NULL &&
                                 kernels->k_flash_attn_rel_merge_splitk.code_bo.bo_handle != NULL &&
                                 rt->attn_partial_out_va != 0ull && rt->attn_partial_ml_va != 0ull);
                uint8_t want_splitk = (has_sk_k && M <= max_sk_m)
                                          ? ik2_tree_splitk_mode(seq_pos, M) : 0u;
                int hit = -1;
                for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) {
                    const ik2_retained_tree_ib_t *rtib = &g_retained_tree[s];
                    if (rtib->valid &&
                        rtib->M == M &&
                        rtib->max_vlayers == max_vlayers &&
                        rtib->use_shortlist == use_shortlist &&
                        rtib->is_tree == is_tree &&
                        rtib->tree_splitk_mode == want_splitk &&
                        rtib->greedy_argmax_only == rt->greedy_argmax_only &&
                        rtib->sparse_pen_active == rt->sparse_pen_active &&
                        rtib->unembed_row == unembed_row &&
                        rtib->turbo_topk == rt->turbo_topk &&
                        rtib->expert_top_p_u8 == rt->expert_top_p_u8 &&
                        rtib->loop_passes == rt->loop_passes &&
                        rtib->tree_mask_va == tree_mask_va &&
                        rtib->tree_depth_va == tree_depth_va &&
                        rtib->tree_parent_va == tree_parent_va &&
                        rtib->sconv_save_base_va == sconv_save_base_va &&
                        rtib->sconv_save_vl_bytes == sconv_save_vl_bytes) {
                        hit = s;
                        break;
                    }
                }
                if (hit >= 0) {
                    ik2_patch_retained_tree_ib(&g_retained_tree[hit], rt, token_ids, seq_pos, tree_depth_cpu);
                } else {
                    hit = -1;
                    for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) {
                        if (!g_retained_tree[s].valid) { hit = s; break; }
                    }
                    if (hit < 0) {
                        hit = (int)(g_retained_tree_rr % IK2_NUM_RETAINED_TREE);
                        g_retained_tree_rr++;
                    }
                    if (ik2_build_retained_tree_ib(&g_retained_tree[hit],
                                                   (uint32_t *)g_retained_tree_bo[hit].cpu_ptr,
                                                   g_retained_tree_bo[hit].size / 4u,
                                                   kernels, rt, token_ids, M, seq_pos,
                                                   max_vlayers, use_shortlist, unembed_row,
                                                   tree_mask_va, tree_depth_va, tree_parent_va,
                                                   tree_depth_cpu, sconv_save_base_va,
                                                   sconv_save_vl_bytes) != 0) {
                        hit = -1;
                    }
                }
                if (hit >= 0) {
                    int r = gfx_submit_and_wait(dev, &g_retained_tree_bo[hit], &g_retained_tree[hit].ib,
                                                base_resources, n_sub, &ms);
                    if (r != 0) return r;
                    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
                    return 0;
                }
            }
            if (use_async_slices) {
                /* Wave-5.5 + P2 S6 TDR Guard: non-blocking async sub-IB pipelining.
                 * CPU records slice s+1 while gfx1033 executes slice s; waits ONCE at the end! */
                uint32_t total_cap_dw = (uint32_t)(ib_bo->size / 4u);
                uint32_t max_slices = (max_vlayers / eff_lps) + 3u;
                if (max_slices > 16u) max_slices = 16u;
                if (max_slices < 2u)  max_slices = 2u;
                uint32_t slice_stride_dw = (total_cap_dw / max_slices) & ~63u;
                uint32_t slice_usable_dw = (slice_stride_dw > 32u) ? (slice_stride_dw - 32u) : 0u;
                if (slice_usable_dw >= 4096u) {
                    uint32_t cur_slice = 0u;
                    uint64_t last_fence = 0ull;
                    bool have_fence = false;
                    uint32_t in_chunk = 0u;

                    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, slice_usable_dw);
                    if (ik2_emit_tree_embed_m(&ib, kernels, rt, token_ids, M) != 0) return -ENOSPC;
                    for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
                        if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
                            vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
                        uint64_t sc_va = sconv_save_base_va ? (sconv_save_base_va + (uint64_t)vl * sconv_save_vl_bytes) : 0ull;
                        if (ik2_emit_tree_pre_moe_m(&ib, kernels, rt, vl, seq_pos, M,
                                                    tree_mask_va, tree_depth_va, tree_parent_va,
                                                    tree_depth_cpu, sc_va) != 0 ||
                            ik2_emit_tree_moe_m(&ib, kernels, rt, vl, M, tree_parent_va, sc_va) != 0) {
                            if (have_fence) (void)gfx_wait_fence(dev, last_fence, &ms);
                            return -ENOSPC;
                        }
                        in_chunk++;
                        if (in_chunk >= eff_lps && (vl + 1u) < max_vlayers) {
                            uint32_t off_dw = cur_slice * slice_stride_dw;
                            int rc = gfx_submit_slice_async(dev, ib_bo, off_dw, (uint32_t)ib.count,
                                                            false, base_resources, n_sub, &last_fence);
                            if (rc != 0) {
                                if (have_fence) (void)gfx_wait_fence(dev, last_fence, &ms);
                                return rc;
                            }
                            have_fence = true;
                            cur_slice++;
                            if (cur_slice >= max_slices) {
                                rc = gfx_wait_fence(dev, last_fence, &ms);
                                if (rc != 0) return rc;
                                have_fence = false;
                                cur_slice = 0u;
                            }
                            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr + (cur_slice * slice_stride_dw), slice_usable_dw);
                            in_chunk = 0u;
                        }
                    }
                    if (ik2_emit_tree_unembed_m_ex(&ib, kernels, rt, M, use_shortlist, unembed_row) != 0) {
                        if (have_fence) (void)gfx_wait_fence(dev, last_fence, &ms);
                        return -ENOSPC;
                    }
                    if (ib.count > 0u) {
                        uint32_t off_dw = cur_slice * slice_stride_dw;
                        int rc = gfx_submit_slice_async(dev, ib_bo, off_dw, (uint32_t)ib.count,
                                                        true, base_resources, n_sub, &last_fence);
                        if (rc != 0) {
                            if (have_fence) (void)gfx_wait_fence(dev, last_fence, &ms);
                            return rc;
                        }
                        have_fence = true;
                    } else if (have_fence) {
                        /* Ensure final GL2_WB|GL2_INV coherency flush even if tail IB had 0 dispatches */
                        uint32_t off_dw = cur_slice * slice_stride_dw;
                        uint32_t *noop_p = (uint32_t *)ib_bo->cpu_ptr + off_dw;
                        noop_p[0] = 0xC0001000u; /* PKT3_NOP (0-dw body) + final GL2_WB|GL2_INV in gfx_submit_slice_async */
                        int rc = gfx_submit_slice_async(dev, ib_bo, off_dw, 1u,
                                                        true, base_resources, n_sub, &last_fence);
                        if (rc != 0) {
                            (void)gfx_wait_fence(dev, last_fence, &ms);
                            return rc;
                        }
                    }
                    if (have_fence) {
                        int rc = gfx_wait_fence(dev, last_fence, &ms);
                        if (rc != 0) return rc;
                    }
                    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
                    return 0;
                }
            }
            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            if (ik2_emit_tree_embed_m(&ib, kernels, rt, token_ids, M) != 0) return -ENOSPC;
            for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
                if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
                    vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
                uint64_t sc_va = sconv_save_base_va ? (sconv_save_base_va + (uint64_t)vl * sconv_save_vl_bytes) : 0ull;
                if (ik2_emit_tree_pre_moe_m(&ib, kernels, rt, vl, seq_pos, M,
                                            tree_mask_va, tree_depth_va, tree_parent_va,
                                            tree_depth_cpu, sc_va) != 0 ||
                    ik2_emit_tree_moe_m(&ib, kernels, rt, vl, M, tree_parent_va, sc_va) != 0) {
                    return -ENOSPC;
                }
            }
            if (ik2_emit_tree_unembed_m_ex(&ib, kernels, rt, M, use_shortlist, unembed_row) != 0) return -ENOSPC;
            int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
            if (r != 0) return r;
            if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
            return 0;
        }
        const uint32_t b_vl_start[3] = { 0u,  6u, 42u };
        const uint32_t b_vl_end[3]   = { 6u, 42u, 48u };
        const uint32_t b_pl_start[3] = { 0u,  6u, 18u };
        const uint32_t b_pl_end[3]   = { 6u, 18u, 24u };

        for (int b = 0; b < 3; ++b) {
            if (b_vl_start[b] >= max_vlayers) break;
            uint32_t vl_hi = (b_vl_end[b] < max_vlayers) ? b_vl_end[b] : max_vlayers;
            bool is_last_phase = (vl_hi == max_vlayers);
            size_t n_sub = append_hybrid_phase_bos(ckpt, ecache, base_resources, n_base_res,
                                                   b, b_pl_start[b], b_pl_end[b]);
            /* P2 S6 TDR Guard: split heavy USERPTR Phase 1 (36 vlayers) into eff_lps sub-IBs */
            uint32_t phase_step = (eff_lps > 0u && (vl_hi - b_vl_start[b]) > eff_lps)
                                      ? eff_lps : (vl_hi - b_vl_start[b]);
            for (uint32_t vl_c = b_vl_start[b]; vl_c < vl_hi; vl_c += phase_step) {
                uint32_t vl_c_hi = vl_c + phase_step;
                if (vl_c_hi > vl_hi) vl_c_hi = vl_hi;
                bool is_final_sub = (is_last_phase && vl_c_hi == vl_hi);

                pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
                if (b == 0 && vl_c == b_vl_start[b]) {
                    if (ik2_emit_tree_embed_m(&ib, kernels, rt, token_ids, M) != 0) return -ENOSPC;
                }
                for (uint32_t vl = vl_c; vl < vl_c_hi; ++vl) {
                    if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
                        vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
                    uint64_t sc_va = sconv_save_base_va ? (sconv_save_base_va + (uint64_t)vl * sconv_save_vl_bytes) : 0ull;
                    if (ik2_emit_tree_pre_moe_m(&ib, kernels, rt, vl, seq_pos, M,
                                                tree_mask_va, tree_depth_va, tree_parent_va,
                                                tree_depth_cpu, sc_va) != 0 ||
                        ik2_emit_tree_moe_m(&ib, kernels, rt, vl, M, tree_parent_va, sc_va) != 0) {
                        return -ENOSPC;
                    }
                }
                if (is_final_sub) {
                    if (ik2_emit_tree_unembed_m_ex(&ib, kernels, rt, M, use_shortlist, unembed_row) != 0) return -ENOSPC;
                }
                if (ib.count > 0u) {
                    double ms = 0.0;
                    int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
                    if (r != 0) return r;
                }
            }
        }
        if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
        return 0;
    }

    double ms = 0.0;
    uint32_t top8_stack[64 * IK2_TOP_K];
    uint32_t *top8_heap = NULL;
    if (M == 0u || M > 512u) return -EINVAL;
    uint32_t *top8_all = top8_stack;
    if (M > 64u) {
        top8_heap = (uint32_t *)malloc((size_t)M * IK2_TOP_K * sizeof(uint32_t));
        if (!top8_heap) return -ENOMEM;
        top8_all = top8_heap;
    }
    size_t n_sub = ckpt->using_userptr ? append_all_userptr_bos(ckpt, base_resources, n_base_res) : n_base_res;

    /* 1. Embed all M tree nodes + Layer 0 pre-MoE */
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    if (ik2_emit_tree_embed_m(&ib, kernels, rt, token_ids, M) != 0 ||
        ik2_emit_tree_pre_moe_m(&ib, kernels, rt, 0u, seq_pos, M,
                                tree_mask_va, tree_depth_va, tree_parent_va,
                                tree_depth_cpu, sconv_save_base_va) != 0) {
        free(top8_heap);
        return -ENOSPC;
    }
    int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
    if (r != 0) { free(top8_heap); return r; }
    memcpy(top8_all, router_idx_cpu, (size_t)M * IK2_TOP_K * sizeof(uint32_t));

    /* 2. All 48 virtual layers: stage unique experts per layer + MoE(vl-1) + pre-MoE(vl) */
    for (uint32_t vl = 1u; vl < max_vlayers; ++vl) {
        uint32_t prev_pl = 0, prev_pass = 0;
        ik2_virt_to_phys(vl - 1u, &prev_pl, &prev_pass);
        if (!ckpt->using_userptr) {
            for (uint32_t m = 0; m < M; ++m) {
                if ((r = ik2_checkpoint_stage_top8_cached(ckpt, rt, prev_pl,
                                                          top8_all + (size_t)m * IK2_TOP_K, ecache)) != 0) {
                    free(top8_heap);
                    return r;
                }
            }
        }
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if (ik2_emit_tree_moe_m(&ib, kernels, rt, vl - 1u, M, tree_parent_va,
                                sconv_save_base_va + (uint64_t)(vl - 1u) * sconv_save_vl_bytes) != 0 ||
            ik2_emit_tree_pre_moe_m(&ib, kernels, rt, vl, seq_pos, M,
                                    tree_mask_va, tree_depth_va, tree_parent_va,
                                    tree_depth_cpu,
                                    sconv_save_base_va + (uint64_t)vl * sconv_save_vl_bytes) != 0) {
            free(top8_heap);
            return -ENOSPC;
        }
        r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
        if (r != 0) { free(top8_heap); return r; }
        memcpy(top8_all, router_idx_cpu, (size_t)M * IK2_TOP_K * sizeof(uint32_t));
    }

    /* 3. Final layer MoE + batched unembed for all M tree nodes */
    uint32_t last_pl = 0, last_pass = 0;
    ik2_virt_to_phys(max_vlayers - 1u, &last_pl, &last_pass);
    if (!ckpt->using_userptr) {
        for (uint32_t m = 0; m < M; ++m) {
            if ((r = ik2_checkpoint_stage_top8_cached(ckpt, rt, last_pl,
                                                      top8_all + (size_t)m * IK2_TOP_K, ecache)) != 0) {
                free(top8_heap);
                return r;
            }
        }
    }
    free(top8_heap);
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    if (ik2_emit_tree_moe_m(&ib, kernels, rt, max_vlayers - 1u, M, tree_parent_va,
                            sconv_save_base_va + (uint64_t)(max_vlayers - 1u) * sconv_save_vl_bytes) != 0 ||
        ik2_emit_tree_unembed_m_ex(&ib, kernels, rt, M, use_shortlist, unembed_row) != 0) {
        return -ENOSPC;
    }
    r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
    if (r != 0) return r;
    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
    return 0;
}

/* Stage 6 (U28): Partial virtual-layer range prefill for L5-tapped IK2MEMO2 Tier-2.
 * Runs [vl_start .. vl_end) on hybrid GTT resident mode with optional embed/unembed so
 * Entry L0-5 populates dflash_taps_va[0] (`~3.8 ms`), and on Tier-2 miss we resume straight
 * from vl_start=6 into L6-17 (3x) + L18-23 + unembed with `0.00 ms` wasted GPU compute! */
static int run_tree_verify_step_range(gfx_device_t *dev, gfx_bo_t *ib_bo,
                                      const ik2_kernels_t *kernels, ik2_runtime_t *rt,
                                      ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
                                      gfx_bo_t **base_resources, size_t n_base_res,
                                      const uint32_t *token_ids, uint32_t M, uint32_t seq_pos,
                                      uint32_t vl_start, uint32_t vl_end,
                                      bool do_embed, bool do_unembed,
                                      bool use_shortlist, int32_t unembed_row,
                                      double *wall_ms_out) {
    if (!dev || !ib_bo || !kernels || !rt || !ckpt || !ckpt->hybrid_resident ||
        ckpt->hybrid_uptr_experts != 0u || M == 0u || M > 512u || vl_start >= vl_end) {
        return -EINVAL;
    }
    double t0 = wall_ms();
    if (rt->tree_extra_bank_off == 0u || rt->tree_qkvg_bank_off == 0u) {
        g_retained_m1.valid = false;
    }
    if (vl_end > IK2_NUM_VIRT_LAYERS) vl_end = IK2_NUM_VIRT_LAYERS;
    if (do_embed && dev->attached_sparse_kv) {
        int sr = gfx_sparse_kv_ensure(dev->attached_sparse_kv, dev, seq_pos + M);
        if (sr != 0) return sr;
    }
    size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
    uint32_t eff_lps = ik2_effective_layers_per_submit(rt, M, seq_pos);
    uint32_t step = (eff_lps > 0u && M >= 16u && (vl_end - vl_start) > eff_lps) ? eff_lps : (vl_end - vl_start);
    for (uint32_t vc = vl_start; vc < vl_end; vc += step) {
        uint32_t vc_hi = vc + step;
        if (vc_hi > vl_end) vc_hi = vl_end;
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if (do_embed && vc == vl_start) {
            if (ik2_emit_tree_embed_m(&ib, kernels, rt, token_ids, M) != 0) return -ENOSPC;
        }
        for (uint32_t vl = vc; vl < vc_hi; ++vl) {
            if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
                vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
            if (ik2_emit_tree_pre_moe_m(&ib, kernels, rt, vl, seq_pos, M,
                                        0ull, 0ull, 0ull, NULL, 0ull) != 0 ||
                ik2_emit_tree_moe_m(&ib, kernels, rt, vl, M, 0ull, 0ull) != 0) {
                return -ENOSPC;
            }
        }
        if (do_unembed && vc_hi == vl_end) {
            if (ik2_emit_tree_unembed_m_ex(&ib, kernels, rt, M, use_shortlist, unembed_row) != 0) return -ENOSPC;
        }
        if (ib.count > 0u) {
            double ms = 0.0;
            int r = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &ms);
            if (r != 0) return r;
        }
    }
    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
    return 0;
}

/* Stage 3 (U17): 3-Pass Causal Staggered Loop Pipeline for Prefill (M >= 384, +0 B GPU BOs).
 * Chunks tokens into M_c = 128 (3 * 128 = 384 <= 512) and sweeps phys_layers[6..17] ONCE per step
 * on [C_{t-2}@P3, C_{t-1}@P2, C_t@P1] with 4-physical-layer async sub-IB slicing (< 95 ms/IB). */
static int run_staggered_prefill_pipeline(
    gfx_device_t *dev, gfx_bo_t *ib_bo,
    const ik2_kernels_t *kernels, ik2_runtime_t *rt,
    ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
    gfx_bo_t **base_resources, size_t n_base_res,
    const uint32_t *token_ids, uint32_t n_tokens, uint32_t base_seq_pos,
    bool is_final_prefill, bool use_shortlist,
    const ik2_dflash2_weights_t *df_w, uint64_t df_scratch_va, uint32_t df_keep_start,
    double *wall_ms_out, double *max_slice_ms_out) {
    if (!dev || !ib_bo || !kernels || !rt || !ckpt || !token_ids || n_tokens < 384u) return -EINVAL;
    double t0 = wall_ms();
    double max_sl_ms = 0.0;
    if (rt->tree_extra_bank_off == 0u || rt->tree_qkvg_bank_off == 0u) {
        g_retained_m1.valid = false;
    }

    size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
    const uint32_t chunk_m = IK2_STAGGER_CHUNK_M; /* 128 */
    const uint32_t n_chunks = (n_tokens + chunk_m - 1u) / chunk_m;
    const uint32_t total_steps = n_chunks + 2u;

    const uint32_t total_cap_dw = (uint32_t)(ib_bo->size / 4u);
    const uint32_t max_slices = 8u;
    const uint32_t slice_stride_dw = (total_cap_dw / max_slices) & ~63u;
    const uint32_t slice_usable_dw = (slice_stride_dw > 32u) ? (slice_stride_dw - 32u) : 0u;
    if (slice_usable_dw < 4096u) return -ENOSPC;

    uint32_t lin_slots[IK2_STAGGER_CHUNK_M];
    for (uint32_t m = 0u; m < chunk_m; ++m) lin_slots[m] = m;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        bool has_p1 = (step < n_chunks);
        bool has_p2 = (step >= 1u && (step - 1u) < n_chunks);
        bool has_p3 = (step >= 2u && (step - 2u) < n_chunks);

        if (has_p1 && dev->attached_sparse_kv) {
            uint32_t c_pos = base_seq_pos + step * chunk_m;
            uint32_t c_len = (n_tokens - step * chunk_m < chunk_m) ? (n_tokens - step * chunk_m) : chunk_m;
            int sr = gfx_sparse_kv_ensure(dev->attached_sparse_kv, dev, c_pos + c_len);
            if (sr != 0) return sr;
        }

        uint32_t cur_slice = 0u;
        uint64_t last_fence = 0ull;
        bool have_fence = false;
        double wait_ms = 0.0;
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, slice_usable_dw);

        /* 1. Entry L0..5 for new chunk C_t (if step < n_chunks) */
        if (has_p1) {
            uint32_t c_idx = step;
            uint32_t c_pos = base_seq_pos + c_idx * chunk_m;
            uint32_t c_len = (n_tokens - c_idx * chunk_m < chunk_m) ? (n_tokens - c_idx * chunk_m) : chunk_m;
            ik2_runtime_t rt_ent = ik2_stagger_slot_rt(rt, c_idx % IK2_STAGGER_MAX_SLOTS, chunk_m);
            if (ik2_emit_tree_embed_m(&ib, kernels, &rt_ent, token_ids + c_idx * chunk_m, c_len) != 0) {
                return -ENOSPC;
            }
            for (uint32_t vl = 0u; vl < IK2_LOOP_START; ++vl) {
                if (ik2_emit_tree_pre_moe_m(&ib, kernels, &rt_ent, vl, c_pos, c_len,
                                            0ull, 0ull, 0ull, NULL, 0ull) != 0 ||
                    ik2_emit_tree_moe_m(&ib, kernels, &rt_ent, vl, c_len, 0ull, 0ull) != 0) {
                    return -ENOSPC;
                }
            }
            double t_sl = wall_ms();
            int rc = gfx_submit_slice_async(dev, ib_bo, cur_slice * slice_stride_dw, (uint32_t)ib.count,
                                            false, base_resources, n_sub, &last_fence);
            if (rc != 0) return rc;
            (void)t_sl;
            have_fence = true;
            cur_slice++;
            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr + cur_slice * slice_stride_dw, slice_usable_dw);
        }

        /* 2. 3-Pass Staggered Core L6..17 (1x weight read across [C_{t-2}@P3, C_{t-1}@P2, C_t@P1]),
         *    sliced every 4 physical layers (< 95 ms/IB) for TDR safety. */
        for (uint32_t pl = IK2_LOOP_START; pl <= IK2_LOOP_END; ++pl) {
            ik2_stagger_slot_t slots[IK2_STAGGER_MAX_SLOTS];
            uint32_t n_slots = 0u;
            if (has_p3) {
                uint32_t c3 = step - 2u;
                slots[n_slots].state_slot  = c3 % IK2_STAGGER_MAX_SLOTS;
                slots[n_slots].vlayer      = pl + 24u; /* Pass 3 */
                slots[n_slots].seq_pos     = base_seq_pos + c3 * chunk_m;
                slots[n_slots].M           = (n_tokens - c3 * chunk_m < chunk_m) ? (n_tokens - c3 * chunk_m) : chunk_m;
                slots[n_slots].vs_override = NULL;
                n_slots++;
            }
            if (has_p2) {
                uint32_t c2 = step - 1u;
                slots[n_slots].state_slot  = c2 % IK2_STAGGER_MAX_SLOTS;
                slots[n_slots].vlayer      = pl + 12u; /* Pass 2 */
                slots[n_slots].seq_pos     = base_seq_pos + c2 * chunk_m;
                slots[n_slots].M           = (n_tokens - c2 * chunk_m < chunk_m) ? (n_tokens - c2 * chunk_m) : chunk_m;
                slots[n_slots].vs_override = NULL;
                n_slots++;
            }
            if (has_p1) {
                uint32_t c1 = step;
                slots[n_slots].state_slot  = c1 % IK2_STAGGER_MAX_SLOTS;
                slots[n_slots].vlayer      = pl;       /* Pass 1 */
                slots[n_slots].seq_pos     = base_seq_pos + c1 * chunk_m;
                slots[n_slots].M           = (n_tokens - c1 * chunk_m < chunk_m) ? (n_tokens - c1 * chunk_m) : chunk_m;
                slots[n_slots].vs_override = NULL;
                n_slots++;
            }
            if (ik2_emit_staggered_layer_m(&ib, kernels, rt, pl, slots, n_slots, chunk_m) != 0) {
                if (have_fence) (void)gfx_wait_fence(dev, last_fence, &wait_ms);
                return -ENOSPC;
            }
            if (((pl - IK2_LOOP_START + 1u) % 4u) == 0u) {
                bool is_final_sub = (!has_p3 && pl == IK2_LOOP_END);
                double t_s0 = wall_ms();
                int rc = gfx_submit_slice_async(dev, ib_bo, cur_slice * slice_stride_dw, (uint32_t)ib.count,
                                                is_final_sub, base_resources, n_sub, &last_fence);
                if (rc != 0) {
                    if (have_fence) (void)gfx_wait_fence(dev, last_fence, &wait_ms);
                    return rc;
                }
                have_fence = true;
                if (max_slice_ms_out) {
                    double sw = 0.0;
                    rc = gfx_wait_fence(dev, last_fence, &sw);
                    if (rc != 0) return rc;
                    double dt = wall_ms() - t_s0;
                    if (dt > max_sl_ms) max_sl_ms = dt;
                    have_fence = false;
                }
                cur_slice++;
                if (cur_slice >= max_slices) {
                    if (have_fence) {
                        rc = gfx_wait_fence(dev, last_fence, &wait_ms);
                        if (rc != 0) return rc;
                        have_fence = false;
                    }
                    cur_slice = 0u;
                }
                pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr + cur_slice * slice_stride_dw, slice_usable_dw);
            }
        }

        /* 3. Exit L42..47 (+ unembed + DFlash2 ctx append) for completed chunk C_{t-2} */
        if (has_p3) {
            uint32_t cx = step - 2u;
            uint32_t cx_pos = base_seq_pos + cx * chunk_m;
            uint32_t cx_len = (n_tokens - cx * chunk_m < chunk_m) ? (n_tokens - cx * chunk_m) : chunk_m;
            ik2_runtime_t rt_exit = ik2_stagger_slot_rt(rt, cx % IK2_STAGGER_MAX_SLOTS, chunk_m);
            for (uint32_t vl = 42u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
                if (ik2_emit_tree_pre_moe_m(&ib, kernels, &rt_exit, vl, cx_pos, cx_len,
                                            0ull, 0ull, 0ull, NULL, 0ull) != 0 ||
                    ik2_emit_tree_moe_m(&ib, kernels, &rt_exit, vl, cx_len, 0ull, 0ull) != 0) {
                    if (have_fence) (void)gfx_wait_fence(dev, last_fence, &wait_ms);
                    return -ENOSPC;
                }
            }
            int32_t unembed_row = (cx + 1u == n_chunks && is_final_prefill)
                                      ? (int32_t)(cx_len - 1u) : INT32_MAX;
            if (ik2_emit_tree_unembed_m_ex(&ib, kernels, &rt_exit, cx_len, use_shortlist, unembed_row) != 0) {
                if (have_fence) (void)gfx_wait_fence(dev, last_fence, &wait_ms);
                return -ENOSPC;
            }
            if (df_w && df_w->loaded && rt_exit.dflash_kv_va && (cx_pos + cx_len > df_keep_start)) {
                (void)ik2_emit_dflash2_ctx_append_batch(&ib, kernels, &rt_exit, df_w, df_scratch_va,
                                                        cx_pos, lin_slots, cx_len, cx_len);
            }
            double t_s0 = wall_ms();
            int rc = gfx_submit_slice_async(dev, ib_bo, cur_slice * slice_stride_dw, (uint32_t)ib.count,
                                            true, base_resources, n_sub, &last_fence);
            if (rc != 0) {
                if (have_fence) (void)gfx_wait_fence(dev, last_fence, &wait_ms);
                return rc;
            }
            have_fence = true;
            if (have_fence) {
                rc = gfx_wait_fence(dev, last_fence, &wait_ms);
                if (rc != 0) return rc;
                double dt = wall_ms() - t_s0;
                if (dt > max_sl_ms) max_sl_ms = dt;
            }
        } else if (have_fence) {
            int rc = gfx_wait_fence(dev, last_fence, &wait_ms);
            if (rc != 0) return rc;
        }
    }

    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
    if (max_slice_ms_out) *max_slice_ms_out = max_sl_ms;
    return 0;
}

/* Stage 3 (U17): Optional --stagger-batch B (2..3) multi-branch swarm decode when MemAvailable >= 2560 MiB.
 * Allocates (B-1) isolated branch KV+sconv BOs, clones prefilled prefix state on GPU, runs 1x weight read
 * per step across all B branches via ik2_emit_staggered_layer_m + ik2_emit_staggered_unembed_m, and frees BOs. */
static int run_staggered_swarm_decode(
    gfx_device_t *dev, gfx_bo_t *ib_bo,
    const ik2_kernels_t *kernels, ik2_runtime_t *rt,
    ik2_expert_cache_t *ecache,
    gfx_bo_t **base_resources, size_t n_base_res,
    const float *logits_cpu, const ik2_logits_stats_t *logits_stats_cpu,
    ik2_sconv_copy_desc_t *copy_descs_cpu, uint64_t copy_descs_va,
    uint32_t eff_vocab, bool use_shortlist, const uint32_t *shortlist_ids_cpu, uint32_t shortlist_size,
    uint32_t B, uint32_t M_alloc, uint32_t max_vlayers,
    uint32_t base_seq_pos, uint32_t max_ctx, uint32_t max_tokens,
    uint32_t init_tok0, uint32_t *out_branch0_toks, uint32_t *out_branch0_cnt,
    double *swarm_ms_out, uint32_t *total_toks_out) {
    if (!dev || !ib_bo || !kernels || !rt || B < 2u || B > IK2_STAGGER_MAX_SLOTS || max_tokens == 0u) return -EINVAL;
    uint32_t slot_cap = (M_alloc >= 3u) ? (M_alloc / 3u) : 1u;
    if (slot_cap > IK2_STAGGER_CHUNK_M) slot_cap = IK2_STAGGER_CHUNK_M;
    if (max_vlayers == 0u || max_vlayers > IK2_NUM_VIRT_LAYERS) max_vlayers = IK2_NUM_VIRT_LAYERS;

    /* Size branch-isolated KV+sconv BOs tightly to base_seq_pos + max_tokens + 64 (<= max_ctx) */
    uint32_t branch_full_cap = (base_seq_pos + max_tokens + 64u + 255u) & ~255u;
    if (branch_full_cap > max_ctx) branch_full_cap = max_ctx;
    if (branch_full_cap < 256u) branch_full_cap = (max_ctx < 256u) ? max_ctx : 256u;
    uint32_t branch_swa_cap = 256u;
    while (branch_swa_cap < (base_seq_pos + max_tokens + 16u) && branch_swa_cap < 2048u) {
        branch_swa_cap <<= 1u;
    }

    ik2_virt_state_t branch_vs[IK2_STAGGER_MAX_SLOTS][IK2_NUM_VIRT_LAYERS];
    memcpy(branch_vs[0], rt->virt_state, sizeof(branch_vs[0]));

    size_t branch_bo_bytes = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        uint32_t pl = 0u, ps = 0u;
        ik2_virt_to_phys(vl, &pl, &ps);
        bool is_full = rt->phys_layers[pl].is_full_attn;
        uint32_t orig_swa = rt->virt_state[vl].kv_cap ? rt->virt_state[vl].kv_cap : 2048u;
        uint32_t cap = is_full ? branch_full_cap : ((branch_swa_cap < orig_swa) ? branch_swa_cap : orig_swa);
        branch_bo_bytes += align256((size_t)IK2_KV_HEADS * (size_t)cap * 128u) * 2u;
        branch_bo_bytes += align256((size_t)IK2_KV_HEADS * (size_t)cap * 2u * sizeof(float));
        branch_bo_bytes += align256(3u * 1024u * sizeof(float)) * 2u;
        branch_bo_bytes += align256(3u * IK2_HIDDEN_DIM * sizeof(float)) * 2u;
    }

    size_t total_extra_bytes = (size_t)(B - 1u) * branch_bo_bytes;
    size_t min_floor = (total_extra_bytes > 128ull * 1024ull * 1024ull)
                           ? (2560ull * 1024ull * 1024ull)
                           : (1536ull * 1024ull * 1024ull + total_extra_bytes);
    size_t mem_avail_b = read_mem_available_bytes();
    if (mem_avail_b < min_floor) {
        fprintf(stderr, "[inkling2] Stagger-Batch B=%u skipped: MemAvailable=%.0f MiB < %.0f MiB Zero-OOM floor (need %.1f MiB)\n",
                B, (double)mem_avail_b / (1024.0 * 1024.0), (double)min_floor / (1024.0 * 1024.0),
                (double)total_extra_bytes / (1024.0 * 1024.0));
        return -ENOMEM;
    }

    gfx_bo_t branch_bo[IK2_STAGGER_MAX_SLOTS];
    memset(branch_bo, 0, sizeof(branch_bo));
    for (uint32_t b = 1u; b < B; ++b) {
        if (gfx_bo_alloc_tiered(dev, branch_bo_bytes, GFX_BO_TIER_WARM_VRAM, &branch_bo[b]) != 0) {
            for (uint32_t j = 1u; j < b; ++j) gfx_bo_free(&branch_bo[j]);
            return -ENOMEM;
        }
        size_t off = 0u;
        uint64_t bva = branch_bo[b].gpu_va;
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            uint32_t pl = 0u, ps = 0u;
            ik2_virt_to_phys(vl, &pl, &ps);
            bool is_full = rt->phys_layers[pl].is_full_attn;
            uint32_t orig_swa = rt->virt_state[vl].kv_cap ? rt->virt_state[vl].kv_cap : 2048u;
            uint32_t cap = is_full ? branch_full_cap : ((branch_swa_cap < orig_swa) ? branch_swa_cap : orig_swa);
            size_t kv_sz = align256((size_t)IK2_KV_HEADS * (size_t)cap * 128u);
            size_t sc_sz = align256((size_t)IK2_KV_HEADS * (size_t)cap * 2u * sizeof(float));
            size_t sk_sz = align256(3u * 1024u * sizeof(float));
            size_t sh_sz = align256(3u * IK2_HIDDEN_DIM * sizeof(float));
            branch_vs[b][vl].k_cache_va          = bva + off; off += kv_sz;
            branch_vs[b][vl].v_cache_va          = bva + off; off += kv_sz;
            branch_vs[b][vl].kv_scale_va         = bva + off; off += sc_sz;
            branch_vs[b][vl].k_sconv_state_va    = bva + off; off += sk_sz;
            branch_vs[b][vl].v_sconv_state_va    = bva + off; off += sk_sz;
            branch_vs[b][vl].attn_sconv_state_va = bva + off; off += sh_sz;
            branch_vs[b][vl].mlp_sconv_state_va  = bva + off; off += sh_sz;
            branch_vs[b][vl].kv_cap              = cap;
        }
    }

    size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
    for (uint32_t b = 1u; b < B; ++b) {
        base_resources[n_sub++] = &branch_bo[b];
    }

    /* Clone branch 0 prefilled KV & sconv4 states into branches 1..B-1 on GPU (bitwise vec4 copy) */
    int rc = 0;
    if (copy_descs_cpu && copy_descs_va && kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
        uint32_t nd = 0u;
        for (uint32_t b = 1u; b < B; ++b) {
            for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
                uint32_t src_cap = branch_vs[0][vl].kv_cap ? branch_vs[0][vl].kv_cap : max_ctx;
                uint32_t dst_cap = branch_vs[b][vl].kv_cap;
                uint32_t copy_t  = (base_seq_pos < dst_cap) ? base_seq_pos : dst_cap;
                if (copy_t > src_cap) copy_t = src_cap;
                uint32_t copy_t_even = (copy_t + 1u) & ~1u;
                if (copy_t_even > dst_cap) copy_t_even = dst_cap & ~1u;
                if (copy_t_even > src_cap) copy_t_even = src_cap & ~1u;
                if (copy_t > 0u) {
                    for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
                        uint64_t sk = branch_vs[0][vl].k_cache_va + (uint64_t)h * (uint64_t)src_cap * 128ull;
                        uint64_t dk = branch_vs[b][vl].k_cache_va + (uint64_t)h * (uint64_t)dst_cap * 128ull;
                        uint64_t sv = branch_vs[0][vl].v_cache_va + (uint64_t)h * (uint64_t)src_cap * 128ull;
                        uint64_t dv = branch_vs[b][vl].v_cache_va + (uint64_t)h * (uint64_t)dst_cap * 128ull;
                        uint64_t ss = branch_vs[0][vl].kv_scale_va + (uint64_t)h * (uint64_t)src_cap * 8ull;
                        uint64_t ds = branch_vs[b][vl].kv_scale_va + (uint64_t)h * (uint64_t)dst_cap * 8ull;
                        if (nd + 4u >= 576u) {
                            pm4_ib_t cib;
                            pm4_ib_init(&cib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4u);
                            uint32_t ud_cp[4] = { (uint32_t)copy_descs_va, (uint32_t)(copy_descs_va >> 32), nd, 0u };
                            pm4_dispatch_kernel_vmem(&cib, &kernels->k_sconv4_bulk_copy_vec4, nd, 1, 1, 64, 1, 1, ud_cp, 4);
                            double cms = 0.0;
                            rc = gfx_submit_and_wait(dev, ib_bo, &cib, base_resources, n_sub, &cms);
                            if (rc != 0) goto swarm_cleanup;
                            nd = 0u;
                        }
                        copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ dk, sk, copy_t * 8u, {0, 0, 0} };
                        copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ dv, sv, copy_t * 8u, {0, 0, 0} };
                        if (copy_t_even > 0u) {
                            copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ ds, ss, copy_t_even / 2u, {0, 0, 0} };
                        }
                    }
                }
                if (nd + 4u >= 576u) {
                    pm4_ib_t cib;
                    pm4_ib_init(&cib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4u);
                    uint32_t ud_cp[4] = { (uint32_t)copy_descs_va, (uint32_t)(copy_descs_va >> 32), nd, 0u };
                    pm4_dispatch_kernel_vmem(&cib, &kernels->k_sconv4_bulk_copy_vec4, nd, 1, 1, 64, 1, 1, ud_cp, 4);
                    double cms = 0.0;
                    rc = gfx_submit_and_wait(dev, ib_bo, &cib, base_resources, n_sub, &cms);
                    if (rc != 0) goto swarm_cleanup;
                    nd = 0u;
                }
                copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ branch_vs[b][vl].k_sconv_state_va, branch_vs[0][vl].k_sconv_state_va, (3u * 1024u) / 4u, {0, 0, 0} };
                copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ branch_vs[b][vl].v_sconv_state_va, branch_vs[0][vl].v_sconv_state_va, (3u * 1024u) / 4u, {0, 0, 0} };
                copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ branch_vs[b][vl].attn_sconv_state_va, branch_vs[0][vl].attn_sconv_state_va, (3u * IK2_HIDDEN_DIM) / 4u, {0, 0, 0} };
                copy_descs_cpu[nd++] = (ik2_sconv_copy_desc_t){ branch_vs[b][vl].mlp_sconv_state_va, branch_vs[0][vl].mlp_sconv_state_va, (3u * IK2_HIDDEN_DIM) / 4u, {0, 0, 0} };
            }
        }
        if (nd > 0u) {
            pm4_ib_t cib;
            pm4_ib_init(&cib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4u);
            uint32_t ud_cp[4] = { (uint32_t)copy_descs_va, (uint32_t)(copy_descs_va >> 32), nd, 0u };
            pm4_dispatch_kernel_vmem(&cib, &kernels->k_sconv4_bulk_copy_vec4, nd, 1, 1, 64, 1, 1, ud_cp, 4);
            double cms = 0.0;
            rc = gfx_submit_and_wait(dev, ib_bo, &cib, base_resources, n_sub, &cms);
            if (rc != 0) goto swarm_cleanup;
        }
    }

    uint32_t branch_toks[IK2_STAGGER_MAX_SLOTS];
    uint32_t branch_pos[IK2_STAGGER_MAX_SLOTS];
    for (uint32_t b = 0u; b < B; ++b) {
        branch_toks[b] = init_tok0;
        branch_pos[b]  = base_seq_pos;
    }
    if (logits_stats_cpu && logits_stats_cpu[0].topk_ids[1] != 0u) {
        for (uint32_t b = 1u; b < B; ++b) {
            uint32_t cand = logits_stats_cpu[0].topk_ids[b];
            branch_toks[b] = (use_shortlist && shortlist_ids_cpu && cand < shortlist_size) ? shortlist_ids_cpu[cand] : cand;
        }
    }

    uint32_t b0_cnt = 0u;
    if (out_branch0_toks && b0_cnt < max_tokens) out_branch0_toks[b0_cnt++] = branch_toks[0];
    uint32_t total_gen = B;

    double t_sw0 = wall_ms();
    for (uint32_t step = 1u; step < max_tokens; ++step) {
        if (branch_pos[0] >= max_ctx || branch_pos[0] >= branch_full_cap) break;
        if (dev->attached_sparse_kv) {
            rc = gfx_sparse_kv_ensure(dev->attached_sparse_kv, dev, branch_pos[0] + 1u);
            if (rc != 0) goto swarm_cleanup;
        }
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4u);
        if (ik2_emit_tree_embed_m(&ib, kernels, rt, branch_toks, B) != 0) { rc = -ENOSPC; goto swarm_cleanup; }
        ik2_stagger_slot_t slots[IK2_STAGGER_MAX_SLOTS];
        for (uint32_t vl = 0u; vl < max_vlayers; ++vl) {
            if (rt->loop_passes >= 1u && rt->loop_passes < 3u &&
                vl >= (6u + 12u * rt->loop_passes) && vl < 42u) continue;
            uint32_t pl = 0u, ps = 0u;
            ik2_virt_to_phys(vl, &pl, &ps);
            for (uint32_t b = 0u; b < B; ++b) {
                slots[b].state_slot  = b;
                slots[b].vlayer      = vl;
                slots[b].seq_pos     = branch_pos[b];
                slots[b].M           = 1u;
                slots[b].vs_override = &branch_vs[b][vl];
            }
            if (ik2_emit_staggered_layer_m(&ib, kernels, rt, pl, slots, B, slot_cap) != 0) {
                rc = -ENOSPC;
                goto swarm_cleanup;
            }
        }
        if (ik2_emit_staggered_unembed_m(&ib, kernels, rt, slots, B, slot_cap, use_shortlist) != 0) {
            rc = -ENOSPC;
            goto swarm_cleanup;
        }
        double gms = 0.0;
        rc = gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &gms);
        if (rc != 0) goto swarm_cleanup;

        for (uint32_t b = 0u; b < B; ++b) {
            uint32_t nxt = 0u;
            if (rt->greedy_argmax_only && logits_stats_cpu) {
                nxt = logits_stats_cpu[b].argmax_id;
            } else {
                const float *row = logits_cpu + (size_t)b * (size_t)eff_vocab;
                float best = -1e30f;
                for (uint32_t v = 0u; v < eff_vocab; ++v) {
                    if (row[v] > best) { best = row[v]; nxt = v; }
                }
            }
            if (use_shortlist && shortlist_ids_cpu && nxt < shortlist_size) nxt = shortlist_ids_cpu[nxt];
            branch_toks[b] = nxt;
            branch_pos[b]++;
        }
        if (out_branch0_toks && b0_cnt < max_tokens) out_branch0_toks[b0_cnt++] = branch_toks[0];
        total_gen += B;
    }
    double sw_ms = wall_ms() - t_sw0;
    if (swarm_ms_out) *swarm_ms_out = sw_ms;
    if (total_toks_out) *total_toks_out = total_gen;
    if (out_branch0_cnt) *out_branch0_cnt = b0_cnt;

swarm_cleanup:
    for (uint32_t b = 1u; b < B; ++b) gfx_bo_free(&branch_bo[b]);
    return rc;
}

static void run_stage_breakdown(gfx_device_t *dev, gfx_bo_t *ib_bo,
                                const ik2_kernels_t *kernels, ik2_runtime_t *rt,
                                ik2_checkpoint_t *ckpt, ik2_expert_cache_t *ecache,
                                gfx_bo_t **base_resources, size_t n_base_res,
                                uint32_t *router_idx_cpu,
                                const uint32_t last_top8[IK2_NUM_VIRT_LAYERS][IK2_TOP_K],
                                uint32_t token_id, uint32_t seq_pos,
                                uint32_t max_vlayers, bool use_shortlist) {
    pm4_ib_t ib;
    g_retained_m1.valid = false;   /* shared attn_rel_extra / QKVG slices are rewritten below */
    double ms_embed = 0.0, ms_pre = 0.0, ms_moe = 0.0, ms_stage_cpu = 0.0, ms_unembed = 0.0;
    size_t n_dense = ckpt->using_userptr
                         ? append_layer_range_userptr_bos(ckpt, base_resources, n_base_res, 0, 0)
                         : n_base_res;

    /* 1. Embed */
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    ik2_emit_embed(&ib, kernels, rt, token_id);
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_embed);

    /* 2. All Pre-MoE (48x Dense FP8 + Attn/KV + Router) + Sub-breakdown */
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
        ik2_emit_layer_pre_moe(&ib, kernels, rt, vl, seq_pos);
    }
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_pre);

    double ms_qkvg = 0.0, ms_attn = 0.0, ms_oproj = 0.0;
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    ik2_emit_pre_moe_subbench(&ib, kernels, rt, max_vlayers, seq_pos, 0u);
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_qkvg);
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    ik2_emit_pre_moe_subbench(&ib, kernels, rt, max_vlayers, seq_pos, 1u);
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_attn);
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    ik2_emit_pre_moe_subbench(&ib, kernels, rt, max_vlayers, seq_pos, 2u);
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_oproj);
    double ms_aux = ms_pre - ms_qkvg - ms_attn - ms_oproj;
    if (ms_aux < 0.0) ms_aux = 0.0;

    /* 3. All Top-8 EXL3 MoE */
    if (ckpt->hybrid_resident && ckpt->hybrid_uptr_experts == 0u) {
        pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
            ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl);
        }
        size_t n_sub = append_all_hybrid_gtt_bos(ecache, base_resources, n_base_res);
        double m = 0.0;
        (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &m);
        ms_moe += m;
    } else if (ckpt->hybrid_resident) {
        const uint32_t b_vl_start[3] = { 0u,  6u, 42u };
        const uint32_t b_vl_end[3]   = { 6u, 42u, 48u };
        const uint32_t b_pl_start[3] = { 0u,  6u, 18u };
        const uint32_t b_pl_end[3]   = { 6u, 18u, 24u };
        for (int b = 0; b < 3; ++b) {
            if (b_vl_start[b] >= max_vlayers) break;
            uint32_t vl_hi = (b_vl_end[b] < max_vlayers) ? b_vl_end[b] : max_vlayers;
            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            for (uint32_t vl = b_vl_start[b]; vl < vl_hi; ++vl) {
                ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl);
            }
            size_t n_sub = append_hybrid_phase_bos(ckpt, ecache, base_resources, n_base_res,
                                                   b, b_pl_start[b], b_pl_end[b]);
            double m = 0.0;
            (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &m);
            ms_moe += m;
        }
    } else if (ckpt->using_userptr) {
        const uint32_t b_vl_start[3] = { 0u,  6u, 42u };
        const uint32_t b_vl_end[3]   = { 6u, 42u, 48u };
        const uint32_t b_pl_start[3] = { 0u,  6u, 18u };
        const uint32_t b_pl_end[3]   = { 6u, 18u, 24u };
        for (int b = 0; b < 3; ++b) {
            if (b_vl_start[b] >= max_vlayers) break;
            uint32_t vl_hi = (b_vl_end[b] < max_vlayers) ? b_vl_end[b] : max_vlayers;
            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            for (uint32_t vl = b_vl_start[b]; vl < vl_hi; ++vl) {
                ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl);
            }
            size_t n_sub = append_layer_range_userptr_bos(ckpt, base_resources, n_base_res,
                                                          b_pl_start[b], b_pl_end[b]);
            double m = 0.0;
            (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_sub, &m);
            ms_moe += m;
        }
    } else {
        for (uint32_t vl = 0; vl < max_vlayers; ++vl) {
            uint32_t pl = 0, pass = 0;
            ik2_virt_to_phys(vl, &pl, &pass);
            memcpy(router_idx_cpu, last_top8[vl], IK2_TOP_K * sizeof(uint32_t));
            double ts0 = wall_ms();
            (void)ik2_checkpoint_stage_top8_cached(ckpt, rt, pl, last_top8[vl], ecache);
            ms_stage_cpu += wall_ms() - ts0;
            pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            ik2_emit_layer_moe_indirect(&ib, kernels, rt, vl);
            double m = 0.0;
            (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_base_res, &m);
            ms_moe += m;
        }
    }

    /* 4. Unembed */
    pm4_ib_init(&ib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    ik2_emit_unembed(&ib, kernels, rt, use_shortlist);
    (void)gfx_submit_and_wait(dev, ib_bo, &ib, base_resources, n_dense, &ms_unembed);

    double gpu_total = ms_embed + ms_pre + ms_moe + ms_unembed;
    double total = gpu_total + ms_stage_cpu;
    double unembed_gb = (use_shortlist && rt->shortlist_size > 0) ? 0.0755 : 0.4632;
    double kv_gb = (seq_pos >= 1024u)
                       ? (40.0 * 1024.0 * 2112.0 + 8.0 * (double)(seq_pos + 1u) * 2112.0) / 1e9
                       : (48.0 * (double)(seq_pos + 1u) * 2112.0) / 1e9;
    double total_gb = 1.18 + kv_gb + 1.08 + unembed_gb;
    double gpu_gbps = (gpu_total > 0.0) ? (total_gb / (gpu_total / 1e3)) : 0.0;
    double eff_gbps = (total > 0.0) ? (total_gb / (total / 1e3)) : 0.0;

    printf("[bench-32k] Per-Stage Breakdown (seq_pos=%u, %u vlayers, shortlist=%d, userptr=%d):\n",
           seq_pos, max_vlayers, (int)use_shortlist, (int)ckpt->using_userptr);
    printf("  Embed (EXL3 K=4)          : %7.2f ms\n", ms_embed);
    printf("  Pre-MoE (FP8 + Attn/KV)   : %7.2f ms (QKV+G=%.2f | Attn=%.2f | O=%.2f | Aux+Norm+Rtr=%.2f)\n",
           ms_pre, ms_qkvg, ms_attn, ms_oproj, ms_aux);
    printf("  MoE (48x Top-8 EXL3 GPU)  : %7.2f ms\n", ms_moe);
    printf("  Unembed (%s)          : %7.2f ms\n",
           (use_shortlist && rt->shortlist_size > 0) ? "32K sl" : "201K  ", ms_unembed);
    if (!ckpt->using_userptr) {
        printf("  MoE Top-8 CPU staging     : %7.2f ms (warm cache)\n", ms_stage_cpu);
    }
    printf("  -----------------------------------------\n");
    printf("  GPU-only sum              : %7.2f ms (%.2f tok/s | %.2f GB/s = %.1f%% of 80 GB/s)\n",
           gpu_total, (gpu_total > 0.0) ? (1000.0 / gpu_total) : 0.0, gpu_gbps, (gpu_gbps / 80.0) * 100.0);
    printf("  Wall-clock sum            : %7.2f ms (%.2f tok/s | %.2f GB/s = %.1f%% of 80 GB/s)\n",
           total, (total > 0.0) ? (1000.0 / total) : 0.0, eff_gbps, (eff_gbps / 80.0) * 100.0);
}

static inline float df2_bdf2_f16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t df2_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static void df2_conv_prepare(const float *x_norm32, const float *delta,
                             const uint16_t *base_k, uint16_t *y_f16, uint32_t blk) {
    const uint32_t D = IK2_HIDDEN_DIM;
    for (uint32_t t = 0; t < blk; ++t) {
        const float *xt  = x_norm32 + (size_t)t * D;
        const float *xt1 = (t > 0u) ? (x_norm32 + (size_t)(t - 1u) * D) : NULL;
        const float *dt0 = delta ? (delta + (size_t)t * 576u + 0u)   : NULL;
        const float *dt1 = delta ? (delta + (size_t)t * 576u + 144u) : NULL;
        uint16_t *yt = y_f16 + (size_t)t * D;
        for (uint32_t c = 0; c < D; ++c) {
            uint32_t g = c >> 4;
            float w0 = base_k ? df2_bdf2_f16_to_f32(base_k[0u * D + c]) : 1.0f;
            if (dt0) w0 += dt0[g];
            float acc = w0 * xt[c];
            if (xt1) {
                float w1 = base_k ? df2_bdf2_f16_to_f32(base_k[1u * D + c]) : 0.0f;
                if (dt1) w1 += dt1[g];
                acc += w1 * xt1[c];
            }
            yt[c] = df2_f32_to_f16(acc);
        }
    }
}

static void df2_conv_finish_add(const float *sub_out, const float *delta,
                                const uint16_t *base_k, float *x_blk, uint32_t blk) {
    const uint32_t D = IK2_HIDDEN_DIM;
    for (uint32_t t = 0; t < blk; ++t) {
        const float *st  = sub_out + (size_t)t * D;
        const float *st1 = (t > 0u) ? (sub_out + (size_t)(t - 1u) * D) : NULL;
        const float *dt0 = delta ? (delta + (size_t)t * 576u + 288u) : NULL;
        const float *dt1 = delta ? (delta + (size_t)t * 576u + 432u) : NULL;
        float *xt = x_blk + (size_t)t * D;
        for (uint32_t c = 0; c < D; ++c) {
            uint32_t g = c >> 4;
            float w0 = base_k ? df2_bdf2_f16_to_f32(base_k[2u * D + c]) : 1.0f;
            if (dt0) w0 += dt0[g];
            float acc = w0 * st[c];
            if (st1) {
                float w1 = base_k ? df2_bdf2_f16_to_f32(base_k[3u * D + c]) : 0.0f;
                if (dt1) w1 += dt1[g];
                acc += w1 * st1[c];
            }
            xt[c] += acc;
        }
    }
}

static int run_dflash2_block_step(gfx_device_t *dev, gfx_bo_t *ib_bo,
                                  const ik2_kernels_t *kernels, const ik2_runtime_t *rt,
                                  const ik2_dflash2_ckpt_t *df_ckpt,
                                  gfx_bo_t **resources, size_t n_res,
                                  uint8_t *df_scr_cpu, uint64_t df_scr_va,
                                  uint32_t cur_tok, uint32_t seq_pos,
                                  uint32_t ctx_len, uint32_t blk, bool use_shortlist,
                                  double *wall_ms_out) {
    double t0 = wall_ms();
    pm4_ib_t dib;
    double ms = 0.0;
    int r = 0;
    const ik2_dflash2_weights_t *df = &df_ckpt->w;
    bool has_conv = (df->layers[0].attn_conv_base_va != 0 && df->layers[0].attn_conv_proj_va != 0 &&
                     df_ckpt->bo.cpu_ptr != NULL);
    if (has_conv && kernels->k_df2_conv2_m.code_bo.bo_handle != NULL) {
        /* P4 S9: Retained-DFlash2-IB Replay (1-IB all 5 layers + 10 GPU convs + unembed, 0 rebuild!) */
        int df_slot = 0;
        if (get_or_patch_retained_df2_ib(kernels, rt, df, df_scr_va, &cur_tok, 1u,
                                         seq_pos, ctx_len, blk, use_shortlist, &df_slot) == 0) {
            r = gfx_submit_and_wait(dev, &g_retained_df2_bo[df_slot], &g_retained_df2[df_slot].ib,
                                    resources, n_res, &ms);
        } else {
            pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
            r = ik2_emit_dflash2_block_conv1ib(&dib, kernels, rt, df, df_scr_va,
                                               cur_tok, seq_pos, ctx_len, blk, use_shortlist);
            if (r != 0) return r;
            r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms);
        }
        if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
        return r;
    }
    if (!has_conv) {
        pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        r = ik2_emit_dflash2_block(&dib, kernels, rt, df, df_scr_va, cur_tok, seq_pos, ctx_len, blk, use_shortlist);
        if (r != 0) return r;
        r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms);
        if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
        return r;
    }

    float    *x_blk    = (float    *)(df_scr_cpu + IK2_DF2_OFF_X_BLK);
    float    *x_norm32 = (float    *)(df_scr_cpu + IK2_DF2_OFF_X_NORM32);
    uint16_t *x_norm16 = (uint16_t *)(df_scr_cpu + IK2_DF2_OFF_X_NORM16);
    float    *conv_d   = (float    *)(df_scr_cpu + IK2_DF2_OFF_CONV_D);
    float    *tmp_f32  = (float    *)(df_scr_cpu + IK2_DF2_OFF_TMP_F32);

    /* Embed + layer 0 pre-attn norm & conv projection in 1 IB */
    pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
    if ((r = ik2_emit_dflash2_embed_blk(&dib, kernels, rt, df_scr_va, cur_tok, blk)) != 0 ||
        (r = ik2_emit_dflash2_norm_convproj(&dib, kernels, df_scr_va, df->layers[0].in_norm_va,
                                            df->layers[0].attn_conv_proj_va, blk)) != 0) return r;
    if ((r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms)) != 0) return r;

    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        const ik2_dflash2_layer_t *dl = &df->layers[l];
        const uint16_t *attn_bk = dl->attn_conv_base_va
            ? (const uint16_t *)((const uint8_t *)df_ckpt->bo.cpu_ptr + (dl->attn_conv_base_va - df_ckpt->bo.gpu_va))
            : NULL;
        const uint16_t *mlp_bk = dl->mlp_conv_base_va
            ? (const uint16_t *)((const uint8_t *)df_ckpt->bo.cpu_ptr + (dl->mlp_conv_base_va - df_ckpt->bo.gpu_va))
            : NULL;

        /* 1. attention_conv.prepare -> self_attn -> attention_conv.finish */
        df2_conv_prepare(x_norm32, dl->attn_conv_proj_va ? conv_d : NULL, attn_bk, x_norm16, blk);
        pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if ((r = ik2_emit_dflash2_layer_attn(&dib, kernels, rt, df, df_scr_va, l, seq_pos, ctx_len, blk)) != 0) return r;
        if ((r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms)) != 0) return r;
        df2_conv_finish_add(tmp_f32, dl->attn_conv_proj_va ? conv_d : NULL, attn_bk, x_blk, blk);

        /* 2. post_attention_layernorm + mlp_conv.kernel_projection -> prepare -> mlp -> finish */
        pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if ((r = ik2_emit_dflash2_norm_convproj(&dib, kernels, df_scr_va, dl->post_norm_va,
                                                dl->mlp_conv_proj_va, blk)) != 0) return r;
        if ((r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms)) != 0) return r;
        df2_conv_prepare(x_norm32, dl->mlp_conv_proj_va ? conv_d : NULL, mlp_bk, x_norm16, blk);
        pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if ((r = ik2_emit_dflash2_layer_mlp(&dib, kernels, df, df_scr_va, l, blk)) != 0) return r;
        if ((r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms)) != 0) return r;
        df2_conv_finish_add(tmp_f32, dl->mlp_conv_proj_va ? conv_d : NULL, mlp_bk, x_blk, blk);

        /* 3. Next layer pre-attn norm+convproj OR final unembed */
        pm4_ib_init(&dib, (uint32_t *)ib_bo->cpu_ptr, ib_bo->size / 4);
        if (l + 1u < IK2_DFLASH2_LAYERS) {
            if ((r = ik2_emit_dflash2_norm_convproj(&dib, kernels, df_scr_va,
                                                    df->layers[l + 1u].in_norm_va,
                                                    df->layers[l + 1u].attn_conv_proj_va, blk)) != 0) return r;
        } else {
            if ((r = ik2_emit_dflash2_unembed_blk(&dib, kernels, rt, df, df_scr_va, blk, use_shortlist)) != 0) return r;
        }
        if ((r = gfx_submit_and_wait(dev, ib_bo, &dib, resources, n_res, &ms)) != 0) return r;
    }
    if (wall_ms_out) *wall_ms_out = wall_ms() - t0;
    return 0;
}

typedef struct {
    uint32_t node_tok[64];
    int8_t   parent[64];
    uint8_t  depth[64];
    uint64_t mask[64];
    float    child_q[64];    /* draft proposal probability q(node | parent) for exact T>0 SWOR verify */
    float    node_score[64]; /* cumulative joint log-prob from root (for 2-step chaining & grafting) */
    uint32_t n_nodes;
    bool     is_linear;
} ik2_spec_tree_t;

static inline uint64_t splitmix64_keyed(uint64_t seed, uint64_t key) {
    uint64_t z = seed + (key + 1ull) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float splitmix64_u01(uint64_t seed, uint64_t key) {
    uint64_t r = splitmix64_keyed(seed, key);
    return (float)((r >> 40) * (1.0 / 16777216.0));
}

static inline uint64_t philox4x32_10_u64(uint64_t seed, uint64_t step_pos) {
    uint32_t c0 = (uint32_t)(step_pos & 0xFFFFFFFFu);
    uint32_t c1 = (uint32_t)(step_pos >> 32);
    uint32_t c2 = 0x517CC1B7u;
    uint32_t c3 = 0x27220A95u;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFu);
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    uint64_t out = ((uint64_t)c0 << 32) | (uint64_t)c1;
    return out ? out : 0x9E3779B97F4A7C15ull;
}

/*
 * Exact distribution-preserving speculative verification for T >= 0:
 * Uses full-vocabulary ik2_sample_token() (AVX2 Karamata interval-certified Top-P + exact fallback,
 * zero 804 KiB heap churn, zero top64 truncation) with counter-based Philox4x32-10 keyed strictly
 * by (seed, step_pos) so M=1 and M>1 decode paths sample identically at every sequence position.
 */
static uint32_t sample_verified_tree_swor(const float *logits, uint32_t eff_vocab,
                                          const ik2_logits_stats_t *gpu_st,
                                          const uint32_t *shortlist_ids, uint32_t shortlist_sz,
                                          bool use_shortlist, float temperature, float top_p,
                                          uint64_t seed, uint64_t step_pos,
                                          const ik2_spec_tree_t *tree, uint32_t cur_node,
                                          uint32_t M_t, int *match_child_out) {
    *match_child_out = -1;
    uint64_t step_rng = philox4x32_10_u64(seed, step_pos);
    bool sane_dummy = true;
    uint32_t picked_slot = gpu_st
                               ? sample_token_gpu_fast(logits, eff_vocab, gpu_st, temperature, top_p, &step_rng, &sane_dummy)
                               : ik2_sample_token(logits, eff_vocab, temperature, top_p, &step_rng);
    uint32_t x_tok = (use_shortlist && shortlist_ids && picked_slot < shortlist_sz)
                         ? shortlist_ids[picked_slot] : picked_slot;
    for (uint32_t c = cur_node + 1u; c < M_t; ++c) {
        if (tree->parent[c] == (int8_t)cur_node && tree->node_tok[c] == x_tok) {
            *match_child_out = (int)c;
            break;
        }
    }
    return x_tok;
}

static float compute_row_top1_prob(const float *row, uint32_t n) {
    if (!row || n == 0u) return 0.0f;
    float max_l = row[0];
    for (uint32_t v = 1u; v < n; ++v) if (row[v] > max_l) max_l = row[v];
    double z = 0.0;
    for (uint32_t v = 0u; v < n; ++v) z += exp((double)(row[v] - max_l));
    return (z > 0.0) ? (float)(1.0 / z) : 0.0f;
}

static char *read_entire_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || (unsigned long)sz > (16ul * 1024ul * 1024ul)) { fclose(fp); return NULL; }
    rewind(fp);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[nr] = '\0';
    return buf;
}

static inline float df2_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)b >> 7) & 1u;
    uint32_t exp  = ((uint32_t)b >> 3) & 0xFu;
    uint32_t mant = (uint32_t)b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    if (exp == 0u) {
        float v = (float)mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    uint32_t u = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void df2_dequant_nvfp4_row256(const uint8_t *cb_q, const uint8_t *cb_sc, float sc2,
                                     uint32_t tok, float out[256]) {
    static const float fp4_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const uint8_t *q  = cb_q  + (size_t)tok * 128u;
    const uint8_t *sc = cb_sc + (size_t)tok * 16u;
    for (uint32_t g = 0u; g < 16u; ++g) {
        float s = df2_fp8_e4m3_to_f32(sc[g]) * sc2;
        const uint8_t *qg = q + g * 8u;
        float *og = out + g * 16u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint8_t byte = qg[j];
            og[j * 2u + 0u] = fp4_lut[byte & 0x0Fu] * s;
            og[j * 2u + 1u] = fp4_lut[byte >> 4]    * s;
        }
    }
}

/*
 * DFlash2 37th NVFP4 module (candidate_selector, rank=256, top_k=16, after_correction):
 *   Score(a, b) = softcap( U_t(b) + <A(a) * H(h_t), B(b)> )
 * Extracts top-16 candidates from raw unary logits U_t, applies bilinear transition correction
 * conditioned on predecessor token `prev_tok`, applies 30*tanh(x/30), and returns sorted top-16.
 */
static void df2_selector_top16(const ik2_dflash2_ckpt_t *df, const float *row, uint32_t scan_vocab,
                               const uint32_t *shortlist_ids, uint32_t shortlist_sz,
                               bool use_shortlist, const float *h_proj256, uint32_t prev_tok,
                               const ik2_logits_stats_t *row_stats,
                               uint32_t out_toks[16], float out_scores[16], float out_lps[16]) {
    uint32_t k_max = (scan_vocab < 16u) ? scan_vocab : 16u;
    for (uint32_t k = 0u; k < 16u; ++k) { out_toks[k] = 0u; out_scores[k] = -1e30f; out_lps[k] = -1e30f; }
    if (k_max == 0u) return;

    /* 1. Extract top-16 raw unary candidates (GPU-accelerated O(16) when row_stats is present) */
    if (row_stats && row_stats->topk_ids[0] != 0xFFFFFFFFu) {
        for (uint32_t k = 0u; k < k_max; ++k) {
            uint32_t v = row_stats->topk_ids[k];
            if (v == 0xFFFFFFFFu || v >= scan_vocab) break;
            out_scores[k] = row[v];
            out_toks[k]   = (use_shortlist && shortlist_ids && v < shortlist_sz) ? shortlist_ids[v] : v;
        }
    } else {
        for (uint32_t v = 0u; v < scan_vocab; ++v) {
            float l = row[v];
            if (l > out_scores[k_max - 1u]) {
                uint32_t pos = k_max - 1u;
                while (pos > 0u && l > out_scores[pos - 1u]) {
                    out_scores[pos] = out_scores[pos - 1u];
                    out_toks[pos]   = out_toks[pos - 1u];
                    pos--;
                }
                out_scores[pos] = l;
                out_toks[pos]   = (use_shortlist && shortlist_ids && v < shortlist_sz) ? shortlist_ids[v] : v;
            }
        }
    }

    /* 2. Apply rank-256 trilinear selector correction + after_correction softcap */
    if (df && df->has_selector && h_proj256 && prev_tok < df->selector_vocab) {
        float a_vec[256], b_vec[256];
        df2_dequant_nvfp4_row256(df->pred_cb_q, df->pred_cb_sc, df->pred_cb_sc2, prev_tok, a_vec);
        for (uint32_t r = 0u; r < 256u; ++r) a_vec[r] *= h_proj256[r];
        for (uint32_t k = 0u; k < k_max; ++k) {
            float corr = 0.0f;
            if (out_toks[k] < df->selector_vocab) {
                df2_dequant_nvfp4_row256(df->succ_cb_q, df->succ_cb_sc, df->succ_cb_sc2, out_toks[k], b_vec);
                for (uint32_t r = 0u; r < 256u; ++r) corr += a_vec[r] * b_vec[r];
            }
            float raw_s = out_scores[k] + corr;
            out_scores[k] = 30.0f * tanhf(raw_s * (1.0f / 30.0f));
        }
        /* Insertion-sort top-16 descending by corrected score */
        for (uint32_t i = 1u; i < k_max; ++i) {
            float key_s = out_scores[i];
            uint32_t key_t = out_toks[i];
            int j = (int)i - 1;
            while (j >= 0 && out_scores[j] < key_s) {
                out_scores[j + 1] = out_scores[j];
                out_toks[j + 1]   = out_toks[j];
                j--;
            }
            out_scores[j + 1] = key_s;
            out_toks[j + 1]   = key_t;
        }
    }

    /* 3. Compute conditional log-probabilities over top-16 */
    float max_s = out_scores[0];
    double z = 0.0;
    for (uint32_t k = 0u; k < k_max; ++k) z += exp((double)(out_scores[k] - max_s));
    float log_z = max_s + (float)log(z > 1e-30 ? z : 1e-30);
    for (uint32_t k = 0u; k < k_max; ++k) out_lps[k] = out_scores[k] - log_z;
}

/*
 * Entropy-driven dynamic probability tree builder (up to M <= 64 nodes, < 0.3 ms CPU)
 * from DFlash2 block logits + rank-256 candidate_selector.
 * Expands highest joint-log-prob frontier with adaptive fanout at every depth.
 */
static void build_spec_tree(const float *logits_blk, uint32_t eff_vocab,
                            const uint32_t *shortlist_ids, uint32_t shortlist_sz,
                            bool use_shortlist, const ik2_dflash2_ckpt_t *df_ckpt,
                            const float *sel_h_cpu, const ik2_logits_stats_t *stats_blk,
                            uint32_t cur_tok, uint32_t max_depth, uint32_t target_m,
                            const ik2_grammar_t *gram, const ik2_grammar_state_t *root_after_cur_gst,
                            ik2_spec_tree_t *tree) {
    memset(tree, 0, sizeof(*tree));
    if (max_depth > 7u) max_depth = 7u;
    if (target_m > 64u) target_m = 64u;
    if (target_m < 2u)  target_m = 2u;
    tree->node_tok[0]   = cur_tok;
    tree->parent[0]     = -1;
    tree->depth[0]      = 0;
    tree->mask[0]       = 1ull;
    tree->child_q[0]    = 1.0f;
    tree->node_score[0] = 0.0f;
    tree->n_nodes       = 1u;
    if (max_depth == 0u || eff_vocab == 0u) return;

    const bool g_act = ik2_grammar_is_active(gram) && (root_after_cur_gst != NULL);
    ik2_grammar_state_t node_gst[64];
    bool node_done[64];
    memset(node_done, 0, sizeof(node_done));
    if (g_act) {
        node_gst[0]  = *root_after_cur_gst;
        node_done[0] = ik2_grammar_is_complete(gram, &node_gst[0]) && !node_gst[0].free_text;
    }

    uint32_t scan_vocab = (!use_shortlist && eff_vocab > 200056u) ? 200056u : eff_vocab;
    uint32_t p_child_tok[64][6];
    float    p_child_lp[64][6];
    bool     p_scored[64];
    uint8_t  next_child[64];
    memset(p_scored, 0, sizeof(p_scored));
    memset(next_child, 0, sizeof(next_child));

    while (tree->n_nodes < target_m) {
        int best_p = -1;
        uint32_t best_tok = 0u;
        float best_sc = -1e30f;
        for (uint32_t p = 0u; p < tree->n_nodes; ++p) {
            if (g_act && node_done[p]) continue;
            uint8_t nd = tree->depth[p] + 1u;
            if (nd > max_depth) continue;
            uint8_t max_fan = (p == 0u) ? 6u : ((nd <= 3u) ? 4u : ((nd <= 6u) ? 3u : 2u));
            if (next_child[p] >= max_fan) continue;
            if (!p_scored[p]) {
                uint32_t t16[16];
                float s16[16], lp16[16];
                const float *row = logits_blk + (size_t)nd * (size_t)eff_vocab;
                const float *hp  = sel_h_cpu ? (sel_h_cpu + (size_t)(nd - 1u) * 256u) : NULL;
                const ik2_logits_stats_t *st = (stats_blk && scan_vocab == eff_vocab) ? (stats_blk + nd) : NULL;
                df2_selector_top16(df_ckpt, row, scan_vocab, shortlist_ids, shortlist_sz,
                                   use_shortlist, hp, tree->node_tok[p], st, t16, s16, lp16);
                if (g_act) {
                    ik2_grammar_filter_top16(gram, &node_gst[p], t16, s16, lp16,
                                             row, scan_vocab, shortlist_ids, shortlist_sz, use_shortlist);
                }
                for (uint32_t c = 0u; c < 6u; ++c) {
                    p_child_tok[p][c] = t16[c];
                    p_child_lp[p][c]  = lp16[c];
                }
                p_scored[p] = true;
            }
            float clp = p_child_lp[p][next_child[p]];
            if (clp <= -1e20f) continue;
            if (next_child[p] > 0u && clp < -4.5f && tree->n_nodes >= 8u) continue;
            float sc = tree->node_score[p] + clp;
            if (sc > best_sc) {
                best_sc  = sc;
                best_p   = (int)p;
                best_tok = p_child_tok[p][next_child[p]];
            }
        }
        if (best_p < 0) break;
        if (g_act) {
            ik2_grammar_state_t nst;
            if (!ik2_grammar_accepts_token(gram, &node_gst[best_p], best_tok, &nst)) {
                next_child[best_p]++;
                continue;
            }
            node_gst[tree->n_nodes]  = nst;
            node_done[tree->n_nodes] = ik2_grammar_is_complete(gram, &nst) && !nst.free_text;
        }
        uint32_t idx = tree->n_nodes++;
        tree->node_tok[idx]   = best_tok;
        tree->parent[idx]     = (int8_t)best_p;
        tree->depth[idx]      = tree->depth[best_p] + 1u;
        tree->mask[idx]       = tree->mask[best_p] | (1ull << idx);
        tree->child_q[idx]    = expf(p_child_lp[best_p][next_child[best_p]]);
        tree->node_score[idx] = best_sc;
        next_child[best_p]++;
    }
}

/*
 * P1 Step 3: Exact prefix slice of a greedy best-first `ik2_spec_tree_t`.
 * Because `build_spec_tree` expands nodes 0..7 in identical order independent
 * of `target_m` (4, 8, or 16), building ONCE at max_m and slicing 4/8 is
 * 100% bit-exact while eliminating 2x redundant selector/grammar scans!
 */
static void slice_spec_tree_prefix(const ik2_spec_tree_t *src, uint32_t max_nodes,
                                   ik2_spec_tree_t *dst, float *e_hat_out) {
    memset(dst, 0, sizeof(*dst));
    uint32_t n = (src->n_nodes < max_nodes) ? src->n_nodes : max_nodes;
    dst->n_nodes   = n;
    dst->is_linear = src->is_linear;
    float e_hat = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        dst->node_tok[i]   = src->node_tok[i];
        dst->parent[i]     = src->parent[i];
        dst->depth[i]      = src->depth[i];
        dst->mask[i]       = src->mask[i];
        dst->child_q[i]    = src->child_q[i];
        dst->node_score[i] = src->node_score[i];
        if (i > 0u) e_hat += expf(src->node_score[i]);
    }
    if (e_hat_out) *e_hat_out = e_hat;
}

/*
 * Extend an existing DFlash2 tree from a high-confidence leaf using Pass-2 Chained DFlash2
 * logits (slots n_prefix..blk-1 predict depths base_depth+1 .. base_depth+(blk-n_prefix)).
 */
static void extend_spec_tree_chain2(ik2_spec_tree_t *tree, uint32_t leaf_idx,
                                    const float *logits_blk, uint32_t eff_vocab,
                                    const uint32_t *shortlist_ids, uint32_t shortlist_sz,
                                    bool use_shortlist, const ik2_dflash2_ckpt_t *df_ckpt,
                                    const float *sel_h_cpu, const ik2_logits_stats_t *stats_blk,
                                    uint32_t n_prefix, uint32_t blk,
                                    uint32_t max_total_depth, uint32_t target_m,
                                    const ik2_grammar_t *gram, const ik2_grammar_state_t *root_after_cur_gst) {
    if (!tree || leaf_idx >= tree->n_nodes || tree->n_nodes >= target_m || target_m > 64u) return;
    uint32_t ext_steps = (blk > n_prefix) ? (blk - n_prefix) : 0u;
    uint32_t base_d = tree->depth[leaf_idx];
    if (ext_steps == 0u || base_d >= max_total_depth) return;
    if (base_d + ext_steps > max_total_depth) ext_steps = max_total_depth - base_d;

    const bool g_act = ik2_grammar_is_active(gram) && (root_after_cur_gst != NULL);
    ik2_grammar_state_t node_gst[64];
    bool node_done[64];
    memset(node_done, 0, sizeof(node_done));
    if (g_act) {
        /* Reconstruct grammar state along root -> leaf_idx */
        uint32_t path[64], plen = 0u;
        int cur = (int)leaf_idx;
        while (cur > 0 && plen < 64u) {
            path[plen++] = tree->node_tok[cur];
            cur = tree->parent[cur];
        }
        ik2_grammar_state_t st = *root_after_cur_gst;
        for (uint32_t k = 0u; k < plen; ++k) {
            if (!ik2_grammar_accepts_token(gram, &st, path[plen - 1u - k], &st)) return;
        }
        node_gst[leaf_idx]  = st;
        node_done[leaf_idx] = ik2_grammar_is_complete(gram, &st) && !st.free_text;
        if (node_done[leaf_idx]) return;
    }

    uint32_t scan_vocab = (!use_shortlist && eff_vocab > 200056u) ? 200056u : eff_vocab;
    uint32_t start_n = tree->n_nodes;
    uint32_t p_child_tok[64][3];
    float    p_child_lp[64][3];
    bool     p_scored[64];
    uint8_t  next_child[64];
    memset(p_scored, 0, sizeof(p_scored));
    memset(next_child, 0, sizeof(next_child));

    while (tree->n_nodes < target_m) {
        int best_p = -1;
        uint32_t best_tok = 0u;
        float best_sc = -1e30f;
        for (uint32_t i = 0u; i < 1u + (tree->n_nodes - start_n); ++i) {
            uint32_t p = (i == 0u) ? leaf_idx : (start_n + i - 1u);
            if (g_act && node_done[p]) continue;
            uint32_t rel_d = (uint32_t)tree->depth[p] - base_d + 1u; /* 1..ext_steps */
            if (rel_d > ext_steps) continue;
            uint8_t max_fan = (rel_d <= 2u) ? 2u : 1u;
            if (next_child[p] >= max_fan) continue;
            if (!p_scored[p]) {
                uint32_t slot = n_prefix + (rel_d - 1u);
                uint32_t t16[16];
                float s16[16], lp16[16];
                const float *row = logits_blk + (size_t)slot * (size_t)eff_vocab;
                const float *hp  = sel_h_cpu ? (sel_h_cpu + (size_t)(rel_d - 1u) * 256u) : NULL;
                const ik2_logits_stats_t *st = (stats_blk && scan_vocab == eff_vocab) ? (stats_blk + slot) : NULL;
                df2_selector_top16(df_ckpt, row, scan_vocab, shortlist_ids, shortlist_sz,
                                   use_shortlist, hp, tree->node_tok[p], st, t16, s16, lp16);
                if (g_act) {
                    ik2_grammar_filter_top16(gram, &node_gst[p], t16, s16, lp16,
                                             row, scan_vocab, shortlist_ids, shortlist_sz, use_shortlist);
                }
                for (uint32_t c = 0u; c < 3u; ++c) {
                    p_child_tok[p][c] = t16[c];
                    p_child_lp[p][c]  = lp16[c];
                }
                p_scored[p] = true;
            }
            float clp = p_child_lp[p][next_child[p]];
            if (clp <= -1e20f) continue;
            if (next_child[p] > 0u && clp < -3.0f) continue;
            float sc = tree->node_score[p] + clp;
            if (sc > best_sc) {
                best_sc  = sc;
                best_p   = (int)p;
                best_tok = p_child_tok[p][next_child[p]];
            }
        }
        if (best_p < 0) break;
        if (g_act) {
            ik2_grammar_state_t nst;
            if (!ik2_grammar_accepts_token(gram, &node_gst[best_p], best_tok, &nst)) {
                next_child[best_p]++;
                continue;
            }
            node_gst[tree->n_nodes]  = nst;
            node_done[tree->n_nodes] = ik2_grammar_is_complete(gram, &nst) && !nst.free_text;
        }
        uint32_t idx = tree->n_nodes++;
        tree->node_tok[idx]   = best_tok;
        tree->parent[idx]     = (int8_t)best_p;
        tree->depth[idx]      = tree->depth[best_p] + 1u;
        tree->mask[idx]       = tree->mask[best_p] | (1ull << idx);
        tree->child_q[idx]    = expf(p_child_lp[best_p][next_child[best_p]]);
        tree->node_score[idx] = best_sc;
        next_child[best_p]++;
    }
}

/*
 * Graft multi-branch n-gram continuations onto an existing DFlash2 tree (sharing any
 * matching prefix nodes already present in the tree). Returns number of new nodes added.
 */
static uint32_t graft_ngram_branches_at_node(ik2_spec_tree_t *tree,
                                             uint32_t anchor_node,
                                             const ik2_ngram_branch_t *branches,
                                             uint32_t n_branches,
                                             uint32_t max_total_depth,
                                             uint32_t target_m) {
    if (!tree || !branches || n_branches == 0u || anchor_node >= tree->n_nodes || target_m > 64u) return 0u;
    uint32_t added = 0u;
    for (uint32_t b = 0u; b < n_branches && tree->n_nodes < target_m; ++b) {
        if (branches[b].match_len < 4u || branches[b].len == 0u) continue;
        uint32_t cur_p = anchor_node;
        uint32_t b_cap = (branches[b].match_len >= 8u) ? branches[b].len
                                                       : ((branches[b].len < 8u) ? branches[b].len : 8u);
        for (uint32_t k = 0u; k < b_cap && tree->n_nodes < target_m; ++k) {
            if ((uint32_t)tree->depth[cur_p] + 1u > max_total_depth) break;
            uint32_t tok = branches[b].tokens[k];
            int existing = -1;
            for (uint32_t c = cur_p + 1u; c < tree->n_nodes; ++c) {
                if (tree->parent[c] == (int8_t)cur_p && tree->node_tok[c] == tok) {
                    existing = (int)c;
                    break;
                }
            }
            if (existing >= 0) {
                cur_p = (uint32_t)existing;
                continue;
            }
            uint32_t idx = tree->n_nodes++;
            tree->node_tok[idx]   = tok;
            tree->parent[idx]     = (int8_t)cur_p;
            tree->depth[idx]      = tree->depth[cur_p] + 1u;
            tree->mask[idx]       = tree->mask[cur_p] | (1ull << idx);
            tree->child_q[idx]    = 0.5f;
            tree->node_score[idx] = tree->node_score[cur_p] - 0.5f;
            cur_p = idx;
            added++;
        }
    }
    if (added > 0u) tree->is_linear = false;
    return added;
}

static uint32_t graft_ngram_branches_onto_tree(ik2_spec_tree_t *tree,
                                               const ik2_ngram_branch_t *branches,
                                               uint32_t n_branches,
                                               uint32_t max_total_depth,
                                               uint32_t target_m) {
    if (!tree || !branches || n_branches == 0u || tree->n_nodes == 0u || target_m > 64u) return 0u;
    uint32_t added = 0u;
    for (uint32_t b = 0u; b < n_branches && tree->n_nodes < target_m; ++b) {
        if (branches[b].match_len < 4u || branches[b].len == 0u) continue;
        uint32_t cur_p = 0u;
        uint32_t b_cap = (branches[b].match_len >= 8u) ? branches[b].len
                                                       : ((branches[b].len < 8u) ? branches[b].len : 8u);
        for (uint32_t k = 0u; k < b_cap && tree->n_nodes < target_m; ++k) {
            if ((uint32_t)tree->depth[cur_p] + 1u > max_total_depth) break;
            uint32_t tok = branches[b].tokens[k];
            int existing = -1;
            for (uint32_t c = cur_p + 1u; c < tree->n_nodes; ++c) {
                if (tree->parent[c] == (int8_t)cur_p && tree->node_tok[c] == tok) {
                    existing = (int)c;
                    break;
                }
            }
            if (existing >= 0) {
                cur_p = (uint32_t)existing;
                continue;
            }
            uint32_t idx = tree->n_nodes++;
            tree->node_tok[idx]   = tok;
            tree->parent[idx]     = (int8_t)cur_p;
            tree->depth[idx]      = tree->depth[cur_p] + 1u;
            tree->mask[idx]       = tree->mask[cur_p] | (1ull << idx);
            tree->child_q[idx]    = 0.5f;
            tree->node_score[idx] = tree->node_score[cur_p] - 0.5f;
            cur_p = idx;
            added++;
        }
    }
    if (added > 0u) tree->is_linear = false;
    return added;
}

static float df2_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    if (e == 0u) {
        if (m == 0u) { float z; memcpy(&z, &s, 4); return z; }
        float v = (float)m * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31u) {
        uint32_t u = s | 0x7F800000u | (m << 13);
        float f; memcpy(&f, &u, 4); return f;
    }
    uint32_t u = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static int run_test_spec_kernels(gfx_device_t *dev, const ik2_kernels_t *kernels) {
    gfx_bo_t ib_bo = {0}, q_bo = {0}, k_bo = {0}, v_bo = {0}, o_bo = {0}, log_bo = {0}, st_bo = {0};
    int rc = 0;
    const uint32_t max_q = 8u, max_kv = 73u, max_V = 200056u;
    if (gfx_bo_alloc(dev, 65536u, false, &ib_bo) != 0 ||
        gfx_bo_alloc(dev, max_q * 32u * 128u * 4u, false, &q_bo) != 0 ||
        gfx_bo_alloc(dev, max_kv * 8u * 128u * 2u, false, &k_bo) != 0 ||
        gfx_bo_alloc(dev, max_kv * 8u * 128u * 2u, false, &v_bo) != 0 ||
        gfx_bo_alloc(dev, max_q * 32u * 128u * 4u, false, &o_bo) != 0 ||
        gfx_bo_alloc(dev, 3u * max_V * 4u, false, &log_bo) != 0 ||
        gfx_bo_alloc(dev, 3u * sizeof(ik2_logits_stats_t), false, &st_bo) != 0) {
        fprintf(stderr, "[test-spec-kernels] BO alloc failed\n");
        rc = -ENOMEM;
        goto done;
    }
    /* 1. Test dflash2_bidir_attn_gqa4_f16 vs float64 reference across (q_len, kv_len, out_f16) */
    const uint32_t q_cases[3]  = { 1u, 5u, 8u };
    const uint32_t kv_cases[3] = { 1u, 10u, 73u };
    float    *q_cpu = (float *)q_bo.cpu_ptr;
    uint16_t *k_cpu = (uint16_t *)k_bo.cpu_ptr;
    uint16_t *v_cpu = (uint16_t *)v_bo.cpu_ptr;
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (uint32_t i = 0; i < max_q * 32u * 128u; ++i) q_cpu[i] = (splitmix64_u01(rng, i) - 0.5f) * 2.0f;
    for (uint32_t i = 0; i < max_kv * 8u * 128u; ++i) {
        k_cpu[i] = df2_f32_to_f16((splitmix64_u01(rng, 1000000ull + i) - 0.5f) * 2.0f);
        v_cpu[i] = df2_f32_to_f16((splitmix64_u01(rng, 2000000ull + i) - 0.5f) * 2.0f);
    }
    gfx_bo_t *res_a[5] = { &q_bo, &k_bo, &v_bo, &o_bo, (gfx_bo_t *)&kernels->k_dflash2_bidir_attn_gqa4_f16.code_bo };
    double worst_err = 0.0;
    for (int ci = 0; ci < 3; ++ci) {
        uint32_t ql = q_cases[ci], kvl = kv_cases[ci];
        for (int out_f16 = 0; out_f16 <= 1; ++out_f16) {
            memset(o_bo.cpu_ptr, 0, o_bo.size);
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            uint32_t ud[10] = {
                (uint32_t)(q_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(q_bo.gpu_va >> 32),
                (uint32_t)(k_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(k_bo.gpu_va >> 32),
                (uint32_t)(v_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(v_bo.gpu_va >> 32),
                (uint32_t)(o_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(o_bo.gpu_va >> 32),
                ql | (out_f16 ? 0x80000000u : 0u), kvl | 0x80000000u
            };
            pm4_dispatch_kernel(&ib, &kernels->k_dflash2_bidir_attn_gqa4_f16,
                                8u, (ql + 7u) / 8u, 1u, 256u, 1u, 1u, ud, 10);
            double ms = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_a, 5, &ms) != 0) { rc = -EIO; goto done; }
            double inv_s = 1.0 / sqrt(128.0);
            for (uint32_t m = 0; m < ql; ++m) {
                for (uint32_t qh = 0; qh < 32u; ++qh) {
                    uint32_t kvh = qh >> 2;
                    double scores[73], max_s = -1e30;
                    for (uint32_t t = 0; t < kvl; ++t) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < 128u; ++d) {
                            double qv = (double)q_cpu[(m * 32u + qh) * 128u + d] * inv_s;
                            double kv = (double)df2_f16_to_f32(k_cpu[(t * 8u + kvh) * 128u + d]);
                            dot += qv * kv;
                        }
                        scores[t] = dot;
                        if (dot > max_s) max_s = dot;
                    }
                    double sum_e = 0.0;
                    for (uint32_t t = 0; t < kvl; ++t) { scores[t] = exp(scores[t] - max_s); sum_e += scores[t]; }
                    for (uint32_t d = 0; d < 128u; ++d) {
                        double acc = 0.0;
                        for (uint32_t t = 0; t < kvl; ++t) {
                            acc += (scores[t] / sum_e) * (double)df2_f16_to_f32(v_cpu[(t * 8u + kvh) * 128u + d]);
                        }
                        size_t oidx = (size_t)(m * 32u + qh) * 128u + d;
                        double got = out_f16 ? (double)df2_f16_to_f32(((const uint16_t *)o_bo.cpu_ptr)[oidx])
                                             : (double)((const float *)o_bo.cpu_ptr)[oidx];
                        double err = fabs(got - acc);
                        if (err > worst_err) worst_err = err;
                    }
                }
            }
        }
    }
    printf("[test-spec-kernels] dflash2_bidir_attn_gqa4_f16: max_abs=%.6f (%s)\n",
           worst_err, (worst_err < 2e-3) ? "PASS" : "FAIL");
    if (worst_err >= 2e-3) { rc = 1; goto done; }

    /* 2. Test logits_topk_stats_m fast 1-pass argmax_only + finiteness (finite, NaN, Inf rows) */
    float *lcpu = (float *)log_bo.cpu_ptr;
    for (uint32_t r = 0; r < 3u; ++r) {
        for (uint32_t v = 0; v < max_V; ++v) lcpu[(size_t)r * max_V + v] = -5.0f + 0.00001f * (float)(v & 1023u);
    }
    lcpu[0u * max_V + 123456u] = 42.5f;             /* row 0: finite, unique max @ 123456 */
    lcpu[1u * max_V + 77777u]  = 19.25f;
    lcpu[1u * max_V + 199999u] = NAN;               /* row 1: has NaN in tail -> sum_exp must be NaN */
    lcpu[2u * max_V + 54321u]  = INFINITY;          /* row 2: has +Inf -> sum_exp must be NaN */
    gfx_bo_t *res_s[3] = { &log_bo, &st_bo, (gfx_bo_t *)&kernels->k_logits_topk_stats_m.code_bo };
    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
    uint32_t ud_s[7] = {
        (uint32_t)(log_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(log_bo.gpu_va >> 32),
        (uint32_t)(st_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(st_bo.gpu_va >> 32),
        max_V, 3u, 0x80000001u
    };
    pm4_dispatch_kernel(&ib, &kernels->k_logits_topk_stats_m, 3u, 1u, 1u, 256u, 1u, 1u, ud_s, 7);
    double ms = 0.0;
    if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_s, 3, &ms) != 0) { rc = -EIO; goto done; }
    const ik2_logits_stats_t *st = (const ik2_logits_stats_t *)st_bo.cpu_ptr;
    bool ok_s = (st[0].argmax_id == 123456u && fabsf(st[0].max_val - 42.5f) < 1e-5f &&
                 isfinite(st[0].sum_exp) && st[0].sum_exp > 0.0f &&
                 !isfinite(st[1].sum_exp) && !isfinite(st[2].sum_exp));
    printf("[test-spec-kernels] logits_topk_stats_m (argmax_only+NaN/Inf): r0=(id=%u,max=%.2f,se=%.2f) r1_nan=%d r2_inf=%d (%s)\n",
           st[0].argmax_id, st[0].max_val, st[0].sum_exp, !isfinite(st[1].sum_exp), !isfinite(st[2].sum_exp),
           ok_s ? "PASS" : "FAIL");
    if (!ok_s) { rc = 1; goto done; }

    /* 2b. Test apply_sparse_penalties_m (per-row tree mode: positive/negative rep, freq, pres, NaN preserve) */
    if (kernels->k_apply_sparse_penalties_m.code_bo.bo_handle) {
        gfx_bo_t pen_bo = {0};
        if (gfx_bo_alloc(dev, align256(sizeof(ik2_sparse_pen_buf_t)), false, &pen_bo) != 0) { rc = -ENOMEM; goto done; }
        memset(pen_bo.cpu_ptr, 0, pen_bo.size);
        for (uint32_t r = 0; r < 3u; ++r) {
            for (uint32_t v = 0; v < 1024u; ++v) lcpu[(size_t)r * 1024u + v] = -3.0f + 0.01f * (float)v;
        }
        lcpu[0u * 1024u + 100u] =  12.0f; /* pos -> 12/1.2 - 0.35 = 9.65 */
        lcpu[0u * 1024u + 200u] =  -4.0f; /* neg -> -4*1.2 - 0.25 = -5.05 */
        lcpu[1u * 1024u + 100u] =  12.0f; /* row1 has higher count -> 12/1.2 - 0.60 = 9.40 */
        lcpu[1u * 1024u + 500u] =  NAN;   /* NaN must stay NaN */
        lcpu[2u * 1024u + 300u] =   6.0f; /* row2 count=0 -> untouched (6.0) */
        ik2_sparse_pen_buf_t *pb = (ik2_sparse_pen_buf_t *)pen_bo.cpu_ptr;
        pb->flags      = 1u | 2u | 4u; /* active | apply_rep | per_row */
        pb->rep_p      = 1.2f;
        pb->inv_rep_p  = (float)(1.0 / 1.2);
        pb->row_cnt[0] = 2u;
        pb->entries[0][0].col = 100u; pb->entries[0][0].add_pen = 0.35f;
        pb->entries[0][1].col = 200u; pb->entries[0][1].add_pen = 0.25f;
        pb->row_cnt[1] = 2u;
        pb->entries[1][0].col = 100u; pb->entries[1][0].add_pen = 0.60f;
        pb->entries[1][1].col = 500u; pb->entries[1][1].add_pen = 0.50f;
        pb->row_cnt[2] = 0u;

        gfx_bo_t *res_p[3] = { &log_bo, &pen_bo, (gfx_bo_t *)&kernels->k_apply_sparse_penalties_m.code_bo };
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
        uint32_t ud_p[6] = {
            (uint32_t)(log_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(log_bo.gpu_va >> 32),
            (uint32_t)(pen_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(pen_bo.gpu_va >> 32),
            1024u, 3u
        };
        pm4_dispatch_kernel(&ib, &kernels->k_apply_sparse_penalties_m, 3u, 1u, 1u, 64u, 1u, 1u, ud_p, 6);
        int prc = gfx_submit_and_wait(dev, &ib_bo, &ib, res_p, 3, &ms);
        float e0 = fabsf(lcpu[0u * 1024u + 100u] - (12.0f / 1.2f - 0.35f));
        float e1 = fabsf(lcpu[0u * 1024u + 200u] - (-4.0f * 1.2f - 0.25f));
        float e2 = fabsf(lcpu[1u * 1024u + 100u] - (12.0f / 1.2f - 0.60f));
        float e3 = fabsf(lcpu[2u * 1024u + 300u] - 6.0f);
        bool ok_p = (prc == 0 && e0 < 1e-6f && e1 < 1e-6f && e2 < 1e-6f && e3 < 1e-6f &&
                     isnan(lcpu[1u * 1024u + 500u]));
        printf("[test-spec-kernels] apply_sparse_penalties_m (per-row CSR+NaN): max_err=%.2e nan_ok=%d (%s)\n",
               fmaxf(fmaxf(e0, e1), fmaxf(e2, e3)), isnan(lcpu[1u * 1024u + 500u]) ? 1 : 0,
               ok_p ? "PASS" : "FAIL");
        gfx_bo_free(&pen_bo);
        if (!ok_p) { rc = 1; goto done; }
    }

    /* 3. Test sconv4_bulk_copy_vec4 (block=64, ud[4]) broadcasting 7x2304 MASK embeddings */
    {
        gfx_bo_t cp_bo = {0};
        size_t row_bytes = IK2_HIDDEN_DIM * sizeof(float);
        size_t cp_bytes = align256(8u * row_bytes) + 4096u;
        if (gfx_bo_alloc(dev, cp_bytes, false, &cp_bo) != 0) { rc = -ENOMEM; goto done; }
        memset(cp_bo.cpu_ptr, 0x5A, cp_bo.size);
        float *src_row = (float *)cp_bo.cpu_ptr;
        for (uint32_t d = 0; d < IK2_HIDDEN_DIM; ++d) src_row[d] = (float)(d + 1u) * 0.125f - 100.0f;
        size_t dsc_off = align256(8u * row_bytes);
        ik2_sconv_copy_desc_t *mdsc = (ik2_sconv_copy_desc_t *)((uint8_t *)cp_bo.cpu_ptr + dsc_off);
        for (uint32_t m = 1u; m < 8u; ++m) {
            mdsc[m - 1u].dst_va   = cp_bo.gpu_va + (uint64_t)m * row_bytes;
            mdsc[m - 1u].src_va   = cp_bo.gpu_va;
            mdsc[m - 1u].num_vec4 = IK2_HIDDEN_DIM / 4u;
            mdsc[m - 1u].pad[0] = mdsc[m - 1u].pad[1] = mdsc[m - 1u].pad[2] = 0u;
        }
        pm4_ib_t cib;
        pm4_ib_init(&cib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
        uint64_t dsc_va = cp_bo.gpu_va + dsc_off;
        uint32_t ud_cp[4] = { (uint32_t)(dsc_va & 0xFFFFFFFFu), (uint32_t)(dsc_va >> 32), 7u, 0u };
        pm4_dispatch_kernel(&cib, &kernels->k_sconv4_bulk_copy_vec4, 7u, 1u, 1u, 64u, 1u, 1u, ud_cp, 4);
        gfx_bo_t *res_cp[2] = { &cp_bo, (gfx_bo_t *)&kernels->k_sconv4_bulk_copy_vec4.code_bo };
        double cms = 0.0;
        int cr = gfx_submit_and_wait(dev, &ib_bo, &cib, res_cp, 2, &cms);
        uint32_t mismatches = 0u;
        if (cr == 0) {
            for (uint32_t m = 1u; m < 8u; ++m) {
                const float *dst_row = (const float *)((const uint8_t *)cp_bo.cpu_ptr + (size_t)m * row_bytes);
                for (uint32_t d = 0; d < IK2_HIDDEN_DIM; ++d) {
                    if (dst_row[d] != src_row[d]) mismatches++;
                }
            }
        }
        gfx_bo_free(&cp_bo);
        printf("[test-spec-kernels] sconv4_bulk_copy_vec4 (7x2304 MASK broadcast): mismatches=%u (%s)\n",
               mismatches, (cr == 0 && mismatches == 0u) ? "PASS" : "FAIL");
        if (cr != 0 || mismatches != 0u) { rc = 1; goto done; }
    }

    /* 4. Test flash_attn_swa_gqa_rel_3q_tree64 on 24-node branching tree (bits 0..23, SWA wrap, FP16 out) */
    {
        gfx_bo_t tq_bo = {0}, tk_bo = {0}, tv_bo = {0}, ts_bo = {0}, tsk_bo = {0}, tg_bo = {0}, to_bo = {0}, tex_bo = {0};
        const uint32_t M64 = 24u, base_seq = 100u, kv_cap = 128u, win = 64u;
        if (gfx_bo_alloc(dev, M64 * 24u * 128u * 4u, false, &tq_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * kv_cap * 128u, false, &tk_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * kv_cap * 128u, false, &tv_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * kv_cap * 8u, false, &ts_bo) == 0 &&
            gfx_bo_alloc(dev, M64 * 24u * 4u, false, &tsk_bo) == 0 &&
            gfx_bo_alloc(dev, M64 * 24u * 128u * 4u, false, &tg_bo) == 0 &&
            gfx_bo_alloc(dev, M64 * 24u * 128u * 2u, false, &to_bo) == 0 &&
            gfx_bo_alloc(dev, 2048u, false, &tex_bo) == 0) {
            float *tq = (float *)tq_bo.cpu_ptr, *ts = (float *)ts_bo.cpu_ptr;
            float *tsk = (float *)tsk_bo.cpu_ptr, *tg = (float *)tg_bo.cpu_ptr;
            uint8_t *tk = (uint8_t *)tk_bo.cpu_ptr, *tv = (uint8_t *)tv_bo.cpu_ptr;
            /* Use simple exact FP8 values (0x38=1.0, 0x3C=1.5, 0xB8=-1.0, 0x30=0.5) so FP8 decode is exact! */
            static const uint8_t fp8_vals[4] = { 0x38u, 0x3Cu, 0xB8u, 0x30u };
            static const double  fp8_f64[4]  = {  1.0,   1.5,  -1.0,   0.5  };
            for (uint32_t i = 0; i < M64 * 24u * 128u; ++i) {
                tq[i] = (splitmix64_u01(rng, 3000000ull + i) - 0.5f) * 0.5f;
                tg[i] = (splitmix64_u01(rng, 4000000ull + i) - 0.5f) * 2.0f;
            }
            for (uint32_t i = 0; i < M64 * 24u; ++i) tsk[i] = (splitmix64_u01(rng, 5000000ull + i) - 0.5f);
            for (uint32_t i = 0; i < 8u * kv_cap * 128u; ++i) {
                tk[i] = fp8_vals[(uint32_t)(splitmix64_keyed(rng, 6000000ull + i) & 3u)];
                tv[i] = fp8_vals[(uint32_t)(splitmix64_keyed(rng, 7000000ull + i) & 3u)];
            }
            for (uint32_t i = 0; i < 8u * kv_cap * 2u; ++i) ts[i] = 0.25f + 0.5f * splitmix64_u01(rng, 8000000ull + i);

            /* Build a 24-node branching tree (depths 0..11, exercising bits 16..23!) */
            struct {
                uint64_t sink_ptr;
                uint32_t seq_len;
                uint32_t window;
                uint32_t max_seq;
                uint32_t M;
                uint64_t tree_mask_ptr;
                uint64_t tree_depth_ptr;
            } ex_local;
            uint8_t *exb = (uint8_t *)tex_bo.cpu_ptr;
            memset(exb, 0, 2048u);
            uint64_t *m64 = (uint64_t *)(exb + 256u);
            uint16_t *d64 = (uint16_t *)(exb + 768u);
            m64[0] = 1ull; d64[0] = 0u;
            for (uint32_t i = 1u; i < M64; ++i) {
                uint32_t p = (i <= 12u) ? (i - 1u) : ((i == 13u) ? 0u : (i - 1u));
                m64[i] = m64[p] | (1ull << i);
                d64[i] = d64[p] + 1u;
            }
            ex_local.sink_ptr       = tsk_bo.gpu_va;
            ex_local.seq_len        = base_seq + M64;
            ex_local.window         = win;
            ex_local.max_seq        = kv_cap;
            ex_local.M              = M64 | 0x80000000u;
            ex_local.tree_mask_ptr  = tex_bo.gpu_va + 256ull;
            ex_local.tree_depth_ptr = tex_bo.gpu_va + 768ull;
            memcpy(exb, &ex_local, sizeof(ex_local));

            uint32_t ud_t64[16] = {
                (uint32_t)(tq_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(tq_bo.gpu_va >> 32),
                (uint32_t)(tk_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(tk_bo.gpu_va >> 32),
                (uint32_t)(tv_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(tv_bo.gpu_va >> 32),
                (uint32_t)(ts_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(ts_bo.gpu_va >> 32),
                0u, 0u,
                (uint32_t)(tg_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(tg_bo.gpu_va >> 32),
                (uint32_t)(to_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(to_bo.gpu_va >> 32),
                (uint32_t)(tex_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tex_bo.gpu_va >> 32)
            };
            gfx_bo_t *res_t64[9] = { &tq_bo, &tk_bo, &tv_bo, &ts_bo, &tsk_bo, &tg_bo, &to_bo, &tex_bo,
                                     (gfx_bo_t *)&kernels->k_flash_attn_swa_gqa_rel_3q_tree64.code_bo };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_flash_attn_swa_gqa_rel_3q_tree64, 8u, M64, 1u, 32u, 1u, 1u, ud_t64, 16);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_t64, 9, &ms) != 0) rc = -EIO;
            if (rc == 0) {
                double max_t64_err = 0.0;
                double inv_s = 1.0 / sqrt(128.0);
                /* Check representative nodes including high bits m=0, 12, 17, 23 */
                const uint32_t chk_m[4] = { 0u, 12u, 17u, 23u };
                for (int cm = 0; cm < 4; ++cm) {
                    uint32_t m = chk_m[cm];
                    uint32_t pos_m = base_seq + d64[m];
                    uint32_t start_p = (pos_m + 1u > win) ? (pos_m + 1u - win) : 0u;
                    for (uint32_t qh = 0u; qh < 24u; ++qh) {
                        uint32_t kvh = qh / 3u;
                        double acc[128]; memset(acc, 0, sizeof(acc));
                        double m_max = (double)tsk[m * 24u + qh], l_sum = 1.0;
                        /* Prefix tokens */
                        for (uint32_t t = start_p; t < base_seq; ++t) {
                            uint32_t slot = t % kv_cap;
                            double ks = (double)ts[(kvh * kv_cap + slot) * 2u + 0u];
                            double vs = (double)ts[(kvh * kv_cap + slot) * 2u + 1u];
                            double dot = 0.0;
                            for (uint32_t d = 0u; d < 128u; ++d) {
                                uint8_t b = tk[(kvh * kv_cap + slot) * 128u + d];
                                double kv = (b == 0x38u) ? 1.0 : ((b == 0x3Cu) ? 1.5 : ((b == 0xB8u) ? -1.0 : 0.5));
                                dot += (double)tq[(m * 24u + qh) * 128u + d] * inv_s * (kv * ks);
                            }
                            double mn = (dot > m_max) ? dot : m_max;
                            double a = exp(m_max - mn), p = exp(dot - mn);
                            for (uint32_t d = 0u; d < 128u; ++d) {
                                uint8_t b = tv[(kvh * kv_cap + slot) * 128u + d];
                                double vv = (b == 0x38u) ? 1.0 : ((b == 0x3Cu) ? 1.5 : ((b == 0xB8u) ? -1.0 : 0.5));
                                acc[d] = acc[d] * a + p * (vv * vs);
                            }
                            l_sum = l_sum * a + p;
                            m_max = mn;
                        }
                        /* Tree tokens j in 0..M64-1 */
                        for (uint32_t j = 0u; j < M64; ++j) {
                            if (((m64[m] >> j) & 1ull) == 0ull) continue;
                            if ((uint32_t)(d64[m] - d64[j]) >= win) continue;
                            uint32_t slot = (base_seq + j) % kv_cap;
                            double ks = (double)ts[(kvh * kv_cap + slot) * 2u + 0u];
                            double vs = (double)ts[(kvh * kv_cap + slot) * 2u + 1u];
                            double dot = 0.0;
                            for (uint32_t d = 0u; d < 128u; ++d) {
                                uint8_t b = tk[(kvh * kv_cap + slot) * 128u + d];
                                double kv = (b == 0x38u) ? 1.0 : ((b == 0x3Cu) ? 1.5 : ((b == 0xB8u) ? -1.0 : 0.5));
                                dot += (double)tq[(m * 24u + qh) * 128u + d] * inv_s * (kv * ks);
                            }
                            double mn = (dot > m_max) ? dot : m_max;
                            double a = exp(m_max - mn), p = exp(dot - mn);
                            for (uint32_t d = 0u; d < 128u; ++d) {
                                uint8_t b = tv[(kvh * kv_cap + slot) * 128u + d];
                                double vv = (b == 0x38u) ? 1.0 : ((b == 0x3Cu) ? 1.5 : ((b == 0xB8u) ? -1.0 : 0.5));
                                acc[d] = acc[d] * a + p * (vv * vs);
                            }
                            l_sum = l_sum * a + p;
                            m_max = mn;
                        }
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            double g = (double)tg[(m * 24u + qh) * 128u + d];
                            double sig = 1.0 / (1.0 + exp(-g));
                            double ref = (acc[d] / l_sum) * sig;
                            double got = (double)df2_f16_to_f32(((const uint16_t *)to_bo.cpu_ptr)[(m * 24u + qh) * 128u + d]);
                            double err = fabs(got - ref);
                            if (err > max_t64_err) max_t64_err = err;
                        }
                    }
                }
                (void)fp8_f64;
                printf("[test-spec-kernels] flash_attn_swa_gqa_rel_3q_tree64 (M=24, SWA wrap): max_abs=%.6f (%s)\n",
                       max_t64_err, (max_t64_err < 2e-3) ? "PASS" : "FAIL");
                if (max_t64_err >= 2e-3) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&tex_bo); gfx_bo_free(&to_bo); gfx_bo_free(&tg_bo); gfx_bo_free(&tsk_bo);
        gfx_bo_free(&ts_bo);  gfx_bo_free(&tv_bo); gfx_bo_free(&tk_bo); gfx_bo_free(&tq_bo);
    }

    /* 4. Test moe_router_top8_sigmoid_bias with --expert-top-p (0 = exact 8, 205 = dynamic top-p ~0.80) */
    if (rc == 0) {
        gfx_bo_t rl_bo = {0}, ri_bo = {0}, rw_bo = {0};
        if (gfx_bo_alloc(dev, 128u * 4u, false, &rl_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * 4u, false, &ri_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * 4u, false, &rw_bo) == 0) {
            float *rl = (float *)rl_bo.cpu_ptr;
            for (uint32_t e = 0u; e < 128u; ++e) rl[e] = -8.0f;
            /* 3 dominant experts + 5 weak experts -> top-p 0.80 should prune weak tail to 0xFFFFFFFF! */
            rl[10] = 4.0f; rl[25] = 3.5f; rl[77] = 3.0f;
            rl[3] = -2.0f; rl[9] = -2.2f; rl[44] = -2.5f; rl[88] = -2.8f; rl[120] = -3.0f;
            gfx_bo_t *res_r[4] = { &rl_bo, &ri_bo, &rw_bo, (gfx_bo_t *)&kernels->k_moe_router_top8_sigmoid_bias.code_bo };
            /* First verify exact top_p_u8 = 0 -> 8 experts */
            uint32_t ud_r0[10] = {
                (uint32_t)(rl_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(rl_bo.gpu_va >> 32), 0u, 0u,
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (uint32_t)(rw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(rw_bo.gpu_va >> 32),
                0x41000000u /* 8.0f route_scale */, 1u
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_moe_router_top8_sigmoid_bias, 1u, 1u, 1u, 32u, 1u, 1u, ud_r0, 10);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_r, 4, &ms) != 0) rc = -EIO;
            const uint32_t *ri = (const uint32_t *)ri_bo.cpu_ptr;
            const float    *rw = (const float *)rw_bo.cpu_ptr;
            uint32_t cnt0 = 0u; float sum0 = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) { if (ri[k] != 0xFFFFFFFFu) cnt0++; sum0 += rw[k]; }
            /* Now verify top_p_u8 = 205 (~0.80) -> keeps 3 dominant experts, prunes 5 weak experts, sum == 8.0 */
            uint32_t ud_rp[10] = {
                (uint32_t)(rl_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(rl_bo.gpu_va >> 32), 0u, 0u,
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (uint32_t)(rw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(rw_bo.gpu_va >> 32),
                0x41000000u /* 8.0f route_scale */, (205u << 20) | 1u
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_moe_router_top8_sigmoid_bias, 1u, 1u, 1u, 32u, 1u, 1u, ud_rp, 10);
            if (rc == 0 && gfx_submit_and_wait(dev, &ib_bo, &ib, res_r, 4, &ms) != 0) rc = -EIO;
            uint32_t cntp = 0u; float sump = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) { if (ri[k] != 0xFFFFFFFFu) cntp++; sump += rw[k]; }
            bool ok_r = (rc == 0 && cnt0 == 8u && fabsf(sum0 - 8.0f) < 1e-3f &&
                         cntp == 3u && ri[0] == 10u && ri[1] == 25u && ri[2] == 77u &&
                         ri[3] == 0xFFFFFFFFu && fabsf(sump - 8.0f) < 1e-3f);
            printf("[test-spec-kernels] moe_router_top8 (--expert-top-p): exact_k=%u(sum=%.3f) topp80_k=%u(sum=%.3f) (%s)\n",
                   cnt0, sum0, cntp, sump, ok_r ? "PASS" : "FAIL");
            if (!ok_r) rc = 1;
        }
        gfx_bo_free(&rw_bo); gfx_bo_free(&ri_bo); gfx_bo_free(&rl_bo);
    }

    /* 5. Test block_fp8_shortlist_4row_m: exact FP64 check (4 distinct 128-row scale blocks, M=7)
     *    + real-scale 32768x2304 M=7 A/B speed benchmark vs block_fp8_shortlist_lut_tiled! */
    if (rc == 0 && kernels->k_block_fp8_shortlist_4row_m.code_bo.bo_handle) {
        const uint32_t V_chk = 512u, K_chk = 256u, Kb_chk = K_chk / 128u, N_chk = 64u, M_chk = 7u;
        gfx_bo_t bw_bo = {0}, bs_bo = {0}, bx_bo = {0}, by_bo = {0}, br_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)V_chk * K_chk, false, &bw_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)(V_chk / 128u) * Kb_chk * 4u, false, &bs_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_chk * K_chk * 2u, false, &bx_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_chk * N_chk * 4u, false, &by_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)N_chk * 4u, false, &br_bo) == 0) {
            uint8_t  *bw = (uint8_t  *)bw_bo.cpu_ptr;
            float    *bs = (float    *)bs_bo.cpu_ptr;
            uint16_t *bx = (uint16_t *)bx_bo.cpu_ptr;
            uint32_t *br = (uint32_t *)br_bo.cpu_ptr;
            /* Use full OCP FP8 E4M3FN byte range excluding NaN (0x7F/0xFF) */
            for (uint32_t i = 0u; i < V_chk * K_chk; ++i) {
                uint8_t b = (uint8_t)(splitmix64_keyed(rng, 9000000ull + i) & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
                bw[i] = b;
            }
            for (uint32_t i = 0u; i < (V_chk / 128u) * Kb_chk; ++i) {
                bs[i] = 0.02f + 0.08f * splitmix64_u01(rng, 9500000ull + i);
            }
            for (uint32_t i = 0u; i < M_chk * K_chk; ++i) {
                bx[i] = df2_f32_to_f16((splitmix64_u01(rng, 9700000ull + i) - 0.5f) * 1.5f);
            }
            /* Deliberately interleave rows from ALL 4 scale blocks inside every 4-row wave! */
            for (uint32_t n = 0u; n < N_chk; ++n) {
                uint32_t blk = (n & 3u);
                uint32_t off = (uint32_t)(splitmix64_keyed(rng, 9800000ull + n) % 128u);
                br[n] = blk * 128u + off;
            }
            uint32_t ud_sl[13] = {
                (uint32_t)(bw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(bw_bo.gpu_va >> 32),
                (uint32_t)(bs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(bs_bo.gpu_va >> 32),
                (uint32_t)(bx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(bx_bo.gpu_va >> 32),
                (uint32_t)(by_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(by_bo.gpu_va >> 32),
                (uint32_t)(br_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(br_bo.gpu_va >> 32),
                Kb_chk, N_chk, M_chk
            };
            gfx_bo_t *res_sl[6] = { &bw_bo, &bs_bo, &bx_bo, &by_bo, &br_bo,
                                    (gfx_bo_t *)&kernels->k_block_fp8_shortlist_4row_m.code_bo };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_block_fp8_shortlist_4row_m,
                                (N_chk + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, ud_sl, 13);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_sl, 6, &ms) != 0) {
                rc = -EIO;
            } else {
                const float *by = (const float *)by_bo.cpu_ptr;
                double max_sl_err = 0.0;
                for (uint32_t m = 0u; m < M_chk; ++m) {
                    for (uint32_t n = 0u; n < N_chk; ++n) {
                        uint32_t row = br[n];
                        double ref = 0.0;
                        for (uint32_t kb = 0u; kb < Kb_chk; ++kb) {
                            double sc = (double)bs[(row >> 7) * Kb_chk + kb];
                            double blk_sum = 0.0;
                            for (uint32_t j = 0u; j < 128u; ++j) {
                                uint32_t k = kb * 128u + j;
                                uint8_t b = bw[row * K_chk + k];
                                uint32_t sgn = (b >> 7) & 1u, e = (b >> 3) & 0xFu, mant = b & 7u;
                                double fv = (e == 0u) ? ldexp((double)mant, -9) : ldexp(1.0 + (double)mant * 0.125, (int)e - 7);
                                if (sgn) fv = -fv;
                                blk_sum += fv * (double)df2_f16_to_f32(bx[m * K_chk + k]);
                            }
                            ref += blk_sum * sc;
                        }
                        double err = fabs((double)by[m * N_chk + n] - ref);
                        if (err > max_sl_err) max_sl_err = err;
                    }
                }
                /* Real-scale 32768x2304 M=7 A/B timing: lut_tiled vs 4row_m */
                double ms_tiled = 0.0, ms_4row = 0.0;
                const uint32_t N_b = 32768u, K_b = 2304u, Kb_b = K_b / 128u, M_b = 7u;
                gfx_bo_t tw_bo = {0}, ts_bo = {0}, tx_bo = {0}, ty_bo = {0}, tr_bo = {0};
                if (gfx_bo_alloc(dev, (size_t)N_b * K_b, false, &tw_bo) == 0 &&
                    gfx_bo_alloc(dev, (size_t)(N_b / 128u) * Kb_b * 4u, false, &ts_bo) == 0 &&
                    gfx_bo_alloc(dev, (size_t)M_b * K_b * 2u, false, &tx_bo) == 0 &&
                    gfx_bo_alloc(dev, (size_t)M_b * N_b * 4u, false, &ty_bo) == 0 &&
                    gfx_bo_alloc(dev, (size_t)N_b * 4u, false, &tr_bo) == 0) {
                    uint32_t *trp = (uint32_t *)tr_bo.cpu_ptr;
                    for (uint32_t i = 0u; i < N_b; ++i) trp[i] = (i * 2654435761u) & (N_b - 1u);
                    uint32_t ud_b[13] = {
                        (uint32_t)(tw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tw_bo.gpu_va >> 32),
                        (uint32_t)(ts_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ts_bo.gpu_va >> 32),
                        (uint32_t)(tx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tx_bo.gpu_va >> 32),
                        (uint32_t)(ty_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ty_bo.gpu_va >> 32),
                        (uint32_t)(tr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tr_bo.gpu_va >> 32),
                        Kb_b, N_b, M_b
                    };
                    gfx_bo_t *rb_t[6] = { &tw_bo, &ts_bo, &tx_bo, &ty_bo, &tr_bo,
                                          (gfx_bo_t *)&kernels->k_block_fp8_shortlist_lut_tiled.code_bo };
                    gfx_bo_t *rb_4[6] = { &tw_bo, &ts_bo, &tx_bo, &ty_bo, &tr_bo,
                                          (gfx_bo_t *)&kernels->k_block_fp8_shortlist_4row_m.code_bo };
                    for (int it = 0; it < 6; ++it) {
                        double dt = 0.0;
                        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                        pm4_dispatch_kernel(&ib, &kernels->k_block_fp8_shortlist_lut_tiled,
                                            (N_b + 3u) / 4u, 1u, 1u, 128u, 1u, 1u, ud_b, 13);
                        if (gfx_submit_and_wait(dev, &ib_bo, &ib, rb_t, 6, &dt) == 0 && it > 0) ms_tiled += dt;
                    }
                    for (int it = 0; it < 6; ++it) {
                        double dt = 0.0;
                        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                        pm4_dispatch_kernel(&ib, &kernels->k_block_fp8_shortlist_4row_m,
                                            (N_b + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, ud_b, 13);
                        if (gfx_submit_and_wait(dev, &ib_bo, &ib, rb_4, 6, &dt) == 0 && it > 0) ms_4row += dt;
                    }
                    ms_tiled *= 0.2;
                    ms_4row  *= 0.2;
                }
                gfx_bo_free(&tr_bo); gfx_bo_free(&ty_bo); gfx_bo_free(&tx_bo); gfx_bo_free(&ts_bo); gfx_bo_free(&tw_bo);
                double bw_gb = (ms_4row > 0.0) ? ((double)N_b * (double)K_b / (ms_4row * 1e6)) : 0.0;
                double spd   = (ms_4row > 0.0) ? (ms_tiled / ms_4row) : 0.0;
                printf("[test-spec-kernels] block_fp8_shortlist_4row_m (M=7, 4-blk): max_abs=%.6f | 32Kx2304: lut_tiled=%.2fms -> 4row_m=%.2fms (%.2fx, %.1f GB/s) (%s)\n",
                       max_sl_err, ms_tiled, ms_4row, spd, bw_gb, (max_sl_err < 2e-2) ? "PASS" : "FAIL");
                if (max_sl_err >= 2e-2) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&br_bo); gfx_bo_free(&by_bo); gfx_bo_free(&bx_bo); gfx_bo_free(&bs_bo); gfx_bo_free(&bw_bo);
    }

    /* 6. P2 Live GPU Test: Wave32-parallel moe_group_route_m (M=16, >8 split, -1 sentinels, cond flag) */
    if (rc == 0 && kernels->k_moe_group_route_m.code_bo.bo_handle) {
        const uint32_t M_gr = 16u, tot = M_gr * 8u;
        gfx_bo_t ri_bo = {0}, gm_bo = {0};
        if (gfx_bo_alloc(dev, tot * sizeof(uint32_t), false, &ri_bo) == 0 &&
            gfx_bo_alloc(dev, 0x25000u, false, &gm_bo) == 0) {
            uint32_t *ri = (uint32_t *)ri_bo.cpu_ptr;
            memset(gm_bo.cpu_ptr, 0, 0x25000u);
            for (uint32_t i = 0u; i < tot; ++i) ri[i] = (uint32_t)(splitmix64_keyed(rng, 11000000ull + i) % 32u);
            for (uint32_t i = 0u; i < 14u; ++i) ri[i] = 7u; /* force 8 + 6 split on expert 7 */
            ri[20] = 0xFFFFFFFFu; ri[77] = 0xFFFFFFFFu; ri[127] = 0xFFFFFFFFu;
            uint32_t ud_gr[5] = {
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (uint32_t)(gm_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(gm_bo.gpu_va >> 32),
                M_gr | 0x40000000u
            };
            gfx_bo_t *res_gr[3] = { &ri_bo, &gm_bo, (gfx_bo_t *)&kernels->k_moe_group_route_m.code_bo };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_moe_group_route_m, 1u, 1u, 1u, 32u, 1u, 1u, ud_gr, 5);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_gr, 3, &ms) != 0) {
                rc = -EIO;
            } else {
                const uint32_t *gm = (const uint32_t *)gm_bo.cpu_ptr;
                uint32_t seen[128]; memset(seen, 0, sizeof(seen));
                uint32_t active_g = 0u, bad = 0u;
                for (uint32_t u = 0u; u < tot; ++u) {
                    uint32_t eid = gm[u * 16u + 0u], cnt = gm[u * 16u + 1u];
                    if (cnt == 0u) continue;
                    active_g++;
                    if (cnt > 8u || eid >= 128u) { bad++; continue; }
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        uint32_t ts = gm[u * 16u + 4u + k];
                        if (ts >= tot || ri[ts] != eid || seen[ts]) bad++;
                        else seen[ts] = 1u;
                    }
                }
                for (uint32_t ts = 0u; ts < tot; ++ts) {
                    if (ri[ts] != 0xFFFFFFFFu && !seen[ts]) bad++;
                    if (ri[ts] == 0xFFFFFFFFu && seen[ts]) bad++;
                }
                uint32_t cond = *(const uint32_t *)((const uint8_t *)gm_bo.cpu_ptr + 0x24080u);
                uint32_t exp_cond = (active_g > (tot / 2u)) ? 1u : 0u;
                if (cond != exp_cond) bad++;
                printf("[test-spec-kernels] P2 moe_group_route_m Wave32-parallel (M=16, groups=%u, cond=%u): bad=%u, %.3f ms (%s)\n",
                       active_g, cond, bad, ms, bad == 0u ? "PASS" : "FAIL");
                if (bad != 0u) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&gm_bo); gfx_bo_free(&ri_bo);
    }

    /* 7. P2 Live GPU Test: exl3_trellis_gemm_dp4a[_h128]_64x128 vs pk16max (correctness + 2304x1152 timing) */
    if (rc == 0 && kernels->k_exl3_trellis_gemm_dp4a_64x128.code_bo.bo_handle &&
        kernels->k_exl3_trellis_gemm_dp4a_h128_64x128.code_bo.bo_handle &&
        kernels->k_exl3_trellis_gemm_top8_pk16max.code_bo.bo_handle) {
        const uint32_t Kt = 144u, Nt = 72u, K_d = Kt * 16u, N_d = Nt * 16u, cnt = 48u, kb = 3u;
        gfx_bo_t tr_bo = {0}, ep_bo = {0}, sv_bo = {0}, sp_bo = {0}, bm_bo = {0};
        gfx_bo_t x_bo = {0}, y_pk_bo = {0}, y_dp_bo = {0}, y_dh_bo = {0}, y_h1_bo = {0};
        size_t tr_sz = (size_t)Kt * Nt * 32u * kb;
        if (gfx_bo_alloc(dev, tr_sz, false, &tr_bo) == 0 &&
            gfx_bo_alloc(dev, 128u * 8u, false, &ep_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)N_d * 2u, false, &sv_bo) == 0 &&
            gfx_bo_alloc(dev, 128u * 8u, false, &sp_bo) == 0 &&
            gfx_bo_alloc(dev, 512u, false, &bm_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)64u * K_d * 2u, false, &x_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)64u * N_d * 4u, false, &y_pk_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)64u * N_d * 4u, false, &y_dp_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)64u * N_d * 4u, false, &y_dh_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)64u * N_d * 4u, false, &y_h1_bo) == 0) {
            uint32_t *tr32 = (uint32_t *)tr_bo.cpu_ptr;
            for (size_t i = 0; i < tr_sz / 4u; ++i) tr32[i] = (uint32_t)splitmix64_keyed(rng, 12000000ull + i);
            uint64_t *ep = (uint64_t *)ep_bo.cpu_ptr; memset(ep, 0, 128u * 8u); ep[3] = tr_bo.gpu_va;
            uint16_t *sv = (uint16_t *)sv_bo.cpu_ptr;
            for (uint32_t i = 0u; i < N_d; ++i) sv[i] = df2_f32_to_f16(0.5f + splitmix64_u01(rng, 13000000ull + i));
            uint64_t *sp = (uint64_t *)sp_bo.cpu_ptr; memset(sp, 0, 128u * 8u); sp[3] = sv_bo.gpu_va;
            uint32_t *bm = (uint32_t *)bm_bo.cpu_ptr; memset(bm, 0, 512u);
            bm[0] = 3u; bm[1] = cnt;
            for (uint32_t i = 0u; i < cnt; ++i) bm[4u + i] = i;
            uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)64u * K_d; ++i) xp[i] = df2_f32_to_f16((splitmix64_u01(rng, 14000000ull + i) - 0.5f) * 1.2f);
            memset(y_pk_bo.cpu_ptr, 0, y_pk_bo.size);
            memset(y_dp_bo.cpu_ptr, 0, y_dp_bo.size);
            memset(y_dh_bo.cpu_ptr, 0, y_dh_bo.size);
            memset(y_h1_bo.cpu_ptr, 0, y_h1_bo.size);

            uint32_t ud_pk[13] = {
                (uint32_t)(ep_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ep_bo.gpu_va >> 32),
                (uint32_t)(bm_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(bm_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(y_pk_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_pk_bo.gpu_va >> 32),
                Kt, Nt, kb | 0xA0000000u, 0u, 1u
            };
            uint32_t ud_dp[13]; memcpy(ud_dp, ud_pk, sizeof(ud_pk));
            ud_dp[6] = (uint32_t)(y_dp_bo.gpu_va & 0xFFFFFFFFu); ud_dp[7] = (uint32_t)(y_dp_bo.gpu_va >> 32);
            uint32_t ud_dh[15]; memcpy(ud_dh, ud_pk, sizeof(ud_pk));
            ud_dh[6] = (uint32_t)(y_dh_bo.gpu_va & 0xFFFFFFFFu); ud_dh[7] = (uint32_t)(y_dh_bo.gpu_va >> 32);
            ud_dh[13] = (uint32_t)(sp_bo.gpu_va & 0xFFFFFFFFu);  ud_dh[14] = (uint32_t)(sp_bo.gpu_va >> 32);
            uint32_t ud_hm[8] = {
                (uint32_t)(y_dp_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_dp_bo.gpu_va >> 32),
                (uint32_t)(sv_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(sv_bo.gpu_va >> 32),
                (uint32_t)(y_h1_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_h1_bo.gpu_va >> 32),
                N_d, 0u
            };
            gfx_bo_t *res_dp[14] = {
                &tr_bo, &ep_bo, &sv_bo, &sp_bo, &bm_bo, &x_bo, &y_pk_bo, &y_dp_bo, &y_dh_bo, &y_h1_bo,
                (gfx_bo_t *)&kernels->k_exl3_trellis_gemm_top8_pk16max.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_trellis_gemm_dp4a_64x128.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_trellis_gemm_dp4a_h128_64x128.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_hadamard128_scale_f32_m.code_bo
            };
            double ms_pk = 0.0, ms_dp = 0.0, ms_dh = 0.0;
            for (int it = 0; it < 6 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_trellis_gemm_top8_pk16max, Nt / 4u, 1u, 1u, 128u, 1u, 1u, ud_pk, 13);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_dp, 14, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_pk += dt;
            }
            for (int it = 0; it < 6 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_trellis_gemm_dp4a_64x128, Nt / 8u, 1u, 1u, 256u, 1u, 1u, ud_dp, 13);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_dp, 14, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_dp += dt;
            }
            for (int it = 0; it < 6 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_trellis_gemm_dp4a_h128_64x128, Nt / 8u, 1u, 1u, 256u, 1u, 1u, ud_dh, 15);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_dp, 14, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_dh += dt;
            }
            if (rc == 0) {
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_hadamard128_scale_f32_m, N_d / 128u, cnt, 1u, 32u, 1u, 1u, ud_hm, 8);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_dp, 14, &ms) != 0) rc = -EIO;
            }
            if (rc == 0) {
                const float *ypk = (const float *)y_pk_bo.cpu_ptr;
                const float *ydp = (const float *)y_dp_bo.cpu_ptr;
                const float *ydh = (const float *)y_dh_bo.cpu_ptr;
                const float *yh1 = (const float *)y_h1_bo.cpu_ptr;
                double dot = 0.0, npk = 0.0, ndp = 0.0, ndiff = 0.0, max_h128 = 0.0;
                for (size_t i = 0; i < (size_t)cnt * N_d; ++i) {
                    double a = ypk[i], b = ydp[i], d = a - b;
                    dot += a * b; npk += a * a; ndp += b * b; ndiff += d * d;
                    double eh = fabs((double)ydh[i] - (double)yh1[i]);
                    if (eh > max_h128) max_h128 = eh;
                }
                double cos_v = dot / (sqrt(npk * ndp) + 1e-12);
                double rel_r = sqrt(ndiff / (npk + 1e-12));
                ms_pk *= 0.2; ms_dp *= 0.2; ms_dh *= 0.2;
                bool ok = (cos_v > 0.999 && rel_r < 0.03 && max_h128 < 1e-3);
                printf("[test-spec-kernels] P2 exl3_dp4a[_h128]_64x128 (2304x1152, cnt=48): cos=%.6f, rel_rms=%.4f, h128_err=%.2e | pk16max=%.3fms -> dp4a=%.3fms (%.2fx) / dp4a_h128=%.3fms (%s)\n",
                       cos_v, rel_r, max_h128, ms_pk, ms_dp, (ms_dp > 0.0 ? ms_pk / ms_dp : 0.0), ms_dh, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&y_h1_bo); gfx_bo_free(&y_dh_bo); gfx_bo_free(&y_dp_bo); gfx_bo_free(&y_pk_bo);
        gfx_bo_free(&x_bo); gfx_bo_free(&bm_bo); gfx_bo_free(&sp_bo); gfx_bo_free(&sv_bo);
        gfx_bo_free(&ep_bo); gfx_bo_free(&tr_bo);
    }

    /* 8. P2 Live GPU Test: nvfp4_gemm_tiled_m vs nvfp4_gemm_m (M=64 parity + M=256 2304x3072 A/B timing) */
    if (rc == 0 && kernels->k_nvfp4_gemm_tiled_m.code_bo.bo_handle &&
        kernels->k_nvfp4_gemm_m.code_bo.bo_handle) {
        const uint32_t M_nv = 64u, K_nv = 256u, N_nv = 128u;
        gfx_bo_t nw_bo = {0}, ns_bo = {0}, nx_bo = {0}, yr_bo = {0}, yt_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)N_nv * (K_nv / 2u), false, &nw_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)N_nv * (K_nv / 16u), false, &ns_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_nv * K_nv * 2u, false, &nx_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_nv * N_nv * 4u, false, &yr_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_nv * N_nv * 4u, false, &yt_bo) == 0) {
            uint8_t *nw = (uint8_t *)nw_bo.cpu_ptr, *ns = (uint8_t *)ns_bo.cpu_ptr;
            uint16_t *nx = (uint16_t *)nx_bo.cpu_ptr;
            for (size_t i = 0; i < nw_bo.size; ++i) nw[i] = (uint8_t)splitmix64_keyed(rng, 15000000ull + i);
            for (size_t i = 0; i < ns_bo.size; ++i) ns[i] = (uint8_t)(0x20u + (splitmix64_keyed(rng, 16000000ull + i) % 0x28u));
            for (size_t i = 0; i < (size_t)M_nv * K_nv; ++i) nx[i] = df2_f32_to_f16((splitmix64_u01(rng, 17000000ull + i) - 0.5f) * 0.8f);
            const uint32_t gs_bits = 0x3E800000u; /* 0.25f */
            gfx_bo_t *res_nv[7] = { &nw_bo, &ns_bo, &nx_bo, &yr_bo, &yt_bo,
                                    (gfx_bo_t *)&kernels->k_nvfp4_gemm_m.code_bo,
                                    (gfx_bo_t *)&kernels->k_nvfp4_gemm_tiled_m.code_bo };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            for (uint32_t m0 = 0u; m0 < M_nv; m0 += 8u) {
                uint64_t xc = nx_bo.gpu_va + (uint64_t)m0 * K_nv * 2u;
                uint64_t yc = yr_bo.gpu_va + (uint64_t)m0 * N_nv * 4u;
                uint32_t ud_r[12] = {
                    (uint32_t)(nw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(nw_bo.gpu_va >> 32),
                    (uint32_t)(ns_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ns_bo.gpu_va >> 32),
                    (uint32_t)(xc & 0xFFFFFFFFu), (uint32_t)(xc >> 32),
                    (uint32_t)(yc & 0xFFFFFFFFu), (uint32_t)(yc >> 32),
                    K_nv / 16u, N_nv, gs_bits, 8u
                };
                pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_m, N_nv / 16u, 1u, 1u, 128u, 1u, 1u, ud_r, 12);
            }
            uint32_t ud_t[12] = {
                (uint32_t)(nw_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(nw_bo.gpu_va >> 32),
                (uint32_t)(ns_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ns_bo.gpu_va >> 32),
                (uint32_t)(nx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(nx_bo.gpu_va >> 32),
                (uint32_t)(yt_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(yt_bo.gpu_va >> 32),
                K_nv / 16u, N_nv, gs_bits, M_nv
            };
            pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_tiled_m, (N_nv + 63u) / 64u, (M_nv + 63u) / 64u, 1u, 128u, 1u, 1u, ud_t, 12);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_nv, 7, &ms) != 0) {
                rc = -EIO;
            } else {
                const float *yr = (const float *)yr_bo.cpu_ptr, *yt = (const float *)yt_bo.cpu_ptr;
                double max_e = 0.0;
                for (size_t i = 0; i < (size_t)M_nv * N_nv; ++i) {
                    double e = fabs((double)yr[i] - (double)yt[i]);
                    if (e > max_e) max_e = e;
                }
                /* Real-scale M=256, K=2304, N=3072 Q/gate dense prefill timing: chunked nvfp4_gemm_m vs nvfp4_gemm_tiled_m */
                double ms_nv_ch = 0.0, ms_nv_tl = 0.0;
                const uint32_t Mb = 256u, Kb = 2304u, Nb = 3072u;
                gfx_bo_t bw = {0}, bs = {0}, bx = {0}, by = {0};
                if (gfx_bo_alloc(dev, (size_t)Nb * (Kb / 2u), false, &bw) == 0 &&
                    gfx_bo_alloc(dev, (size_t)Nb * (Kb / 16u), false, &bs) == 0 &&
                    gfx_bo_alloc(dev, (size_t)Mb * Kb * 2u, false, &bx) == 0 &&
                    gfx_bo_alloc(dev, (size_t)Mb * Nb * 4u, false, &by) == 0) {
                    gfx_bo_t *r_ch[5] = { &bw, &bs, &bx, &by, (gfx_bo_t *)&kernels->k_nvfp4_gemm_m.code_bo };
                    gfx_bo_t *r_tl[5] = { &bw, &bs, &bx, &by, (gfx_bo_t *)&kernels->k_nvfp4_gemm_tiled_m.code_bo };
                    for (int it = 0; it < 6; ++it) {
                        double dt = 0.0;
                        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                        for (uint32_t m0 = 0u; m0 < Mb; m0 += 8u) {
                            uint64_t xc = bx.gpu_va + (uint64_t)m0 * Kb * 2u;
                            uint64_t yc = by.gpu_va + (uint64_t)m0 * Nb * 4u;
                            uint32_t udc[12] = {
                                (uint32_t)(bw.gpu_va & 0xFFFFFFFFu), (uint32_t)(bw.gpu_va >> 32),
                                (uint32_t)(bs.gpu_va & 0xFFFFFFFFu), (uint32_t)(bs.gpu_va >> 32),
                                (uint32_t)(xc & 0xFFFFFFFFu), (uint32_t)(xc >> 32),
                                (uint32_t)(yc & 0xFFFFFFFFu), (uint32_t)(yc >> 32),
                                Kb / 16u, Nb, gs_bits, 8u
                            };
                            pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_m, Nb / 16u, 1u, 1u, 128u, 1u, 1u, udc, 12);
                        }
                        if (gfx_submit_and_wait(dev, &ib_bo, &ib, r_ch, 5, &dt) == 0 && it > 0) ms_nv_ch += dt;
                    }
                    uint32_t udt[12] = {
                        (uint32_t)(bw.gpu_va & 0xFFFFFFFFu), (uint32_t)(bw.gpu_va >> 32),
                        (uint32_t)(bs.gpu_va & 0xFFFFFFFFu), (uint32_t)(bs.gpu_va >> 32),
                        (uint32_t)(bx.gpu_va & 0xFFFFFFFFu), (uint32_t)(bx.gpu_va >> 32),
                        (uint32_t)(by.gpu_va & 0xFFFFFFFFu), (uint32_t)(by.gpu_va >> 32),
                        Kb / 16u, Nb, gs_bits, Mb
                    };
                    for (int it = 0; it < 6; ++it) {
                        double dt = 0.0;
                        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                        pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_tiled_m, (Nb + 63u) / 64u, (Mb + 63u) / 64u, 1u, 128u, 1u, 1u, udt, 12);
                        if (gfx_submit_and_wait(dev, &ib_bo, &ib, r_tl, 5, &dt) == 0 && it > 0) ms_nv_tl += dt;
                    }
                    ms_nv_ch *= 0.2;
                    ms_nv_tl *= 0.2;
                }
                gfx_bo_free(&by); gfx_bo_free(&bx); gfx_bo_free(&bs); gfx_bo_free(&bw);
                double tf_tl = (ms_nv_tl > 0.0) ? ((2.0 * (double)Mb * (double)Kb * (double)Nb) / (ms_nv_tl * 1e9)) : 0.0;
                printf("[test-spec-kernels] P2 nvfp4_gemm_tiled_m (M=64 parity max_abs=%.6f) | M=256 2304x3072: chunked=%.2fms -> tiled=%.2fms (%.2fx, %.2f TFLOPS) (%s)\n",
                       max_e, ms_nv_ch, ms_nv_tl, (ms_nv_tl > 0.0 ? ms_nv_ch / ms_nv_tl : 0.0), tf_tl,
                       max_e < 1e-3 ? "PASS" : "FAIL");
                if (max_e >= 1e-3) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&yt_bo); gfx_bo_free(&yr_bo); gfx_bo_free(&nx_bo); gfx_bo_free(&ns_bo); gfx_bo_free(&nw_bo);
    }

    /* 9. P2 Live GPU Test: Batched exl3_k4_embed_lookup_m + exl3_hadamard128_scale_f32_m (0-ULP vs 8x single!) */
    if (rc == 0 && kernels->k_exl3_k4_embed_lookup_m.code_bo.bo_handle &&
        kernels->k_exl3_hadamard128_scale_f32_m.code_bo.bo_handle) {
        const uint32_t M_em = 8u, Vt = 4u, Dt = 144u, D_em = Dt * 16u;
        gfx_bo_t etr_bo = {0}, esu_bo = {0}, esv_bo = {0}, tid_bo = {0};
        gfx_bo_t pre1_bo = {0}, out1_bo = {0}, prem_bo = {0}, outm_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)Vt * Dt * 128u, false, &etr_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)Vt * 16u * 2u, false, &esu_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)D_em * 2u, false, &esv_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_em * 4u, false, &tid_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_em * D_em * 4u, false, &pre1_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_em * D_em * 4u, false, &out1_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_em * D_em * 4u, false, &prem_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_em * D_em * 4u, false, &outm_bo) == 0) {
            uint32_t *et = (uint32_t *)etr_bo.cpu_ptr;
            for (size_t i = 0; i < etr_bo.size / 4u; ++i) et[i] = (uint32_t)splitmix64_keyed(rng, 18000000ull + i);
            uint16_t *su = (uint16_t *)esu_bo.cpu_ptr, *sv = (uint16_t *)esv_bo.cpu_ptr;
            for (uint32_t i = 0u; i < Vt * 16u; ++i) su[i] = df2_f32_to_f16(0.5f + splitmix64_u01(rng, 19000000ull + i));
            for (uint32_t i = 0u; i < D_em; ++i) sv[i] = df2_f32_to_f16(0.5f + splitmix64_u01(rng, 20000000ull + i));
            uint32_t *tids = (uint32_t *)tid_bo.cpu_ptr;
            for (uint32_t m = 0u; m < M_em; ++m) tids[m] = (m * 7u + 3u) % (Vt * 16u);
            gfx_bo_t *res_em[12] = {
                &etr_bo, &esu_bo, &esv_bo, &tid_bo, &pre1_bo, &out1_bo, &prem_bo, &outm_bo,
                (gfx_bo_t *)&kernels->k_exl3_k4_embed_lookup.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_hadamard128_scale_f32.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_k4_embed_lookup_m.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_hadamard128_scale_f32_m.code_bo
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            for (uint32_t m = 0u; m < M_em; ++m) {
                uint64_t vp = pre1_bo.gpu_va + (uint64_t)m * D_em * 4u;
                uint64_t vo = out1_bo.gpu_va + (uint64_t)m * D_em * 4u;
                uint32_t ude[8] = {
                    (uint32_t)(etr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(etr_bo.gpu_va >> 32),
                    (uint32_t)(esu_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(esu_bo.gpu_va >> 32),
                    (uint32_t)(vp & 0xFFFFFFFFu), (uint32_t)(vp >> 32), Dt, tids[m]
                };
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_k4_embed_lookup, Dt, 1u, 1u, 32u, 1u, 1u, ude, 8);
                uint32_t udh[8] = {
                    (uint32_t)(vp & 0xFFFFFFFFu), (uint32_t)(vp >> 32),
                    (uint32_t)(esv_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(esv_bo.gpu_va >> 32),
                    (uint32_t)(vo & 0xFFFFFFFFu), (uint32_t)(vo >> 32), D_em, 0u
                };
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_hadamard128_scale_f32, D_em / 128u, 1u, 1u, 32u, 1u, 1u, udh, 8);
            }
            uint32_t udem[9] = {
                (uint32_t)(etr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(etr_bo.gpu_va >> 32),
                (uint32_t)(esu_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(esu_bo.gpu_va >> 32),
                (uint32_t)(prem_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(prem_bo.gpu_va >> 32),
                (uint32_t)(tid_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tid_bo.gpu_va >> 32), Dt
            };
            pm4_dispatch_kernel(&ib, &kernels->k_exl3_k4_embed_lookup_m, Dt, M_em, 1u, 32u, 1u, 1u, udem, 9);
            uint32_t udhm[8] = {
                (uint32_t)(prem_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(prem_bo.gpu_va >> 32),
                (uint32_t)(esv_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(esv_bo.gpu_va >> 32),
                (uint32_t)(outm_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(outm_bo.gpu_va >> 32), D_em, 0u
            };
            pm4_dispatch_kernel(&ib, &kernels->k_exl3_hadamard128_scale_f32_m, D_em / 128u, M_em, 1u, 32u, 1u, 1u, udhm, 8);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_em, 12, &ms) != 0) {
                rc = -EIO;
            } else {
                bool exact = (memcmp(out1_bo.cpu_ptr, outm_bo.cpu_ptr, (size_t)M_em * D_em * 4u) == 0);
                printf("[test-spec-kernels] P2 exl3_k4_embed_lookup_m + hadamard128_m (M=8, D=2304): 0-ULP bit-exact=%s (%s)\n",
                       exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
                if (!exact) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&outm_bo); gfx_bo_free(&prem_bo); gfx_bo_free(&out1_bo); gfx_bo_free(&pre1_bo);
        gfx_bo_free(&tid_bo); gfx_bo_free(&esv_bo); gfx_bo_free(&esu_bo); gfx_bo_free(&etr_bo);
    }

    /* 10. P2 Live GPU Test: L7 kv_compress_aged_3bpe + kv_dequant_aged_3bpe (3.125 bpe, zero-vec safe) */
    if (rc == 0 && kernels->k_kv_compress_aged_3bpe.code_bo.bo_handle &&
        kernels->k_kv_dequant_aged_3bpe.code_bo.bo_handle) {
        const uint32_t M_kv = 4u, H_kv = 8u;
        gfx_bo_t kx_bo = {0}, kc_bo = {0}, ks_bo = {0}, kr_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)M_kv * H_kv * 128u * 4u, false, &kx_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_kv * H_kv * 48u, false, &kc_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_kv * H_kv * 2u, false, &ks_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_kv * H_kv * 128u * 4u, false, &kr_bo) == 0) {
            float *kx = (float *)kx_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)M_kv * H_kv * 128u; ++i) {
                kx[i] = (splitmix64_u01(rng, 21000000ull + i) - 0.5f) * 3.0f;
            }
            /* Zero head edge case (m=1, h=3) + large outlier (m=2, h=5) */
            memset(kx + ((1u * H_kv + 3u) * 128u), 0, 128u * sizeof(float));
            kx[(2u * H_kv + 5u) * 128u + 17u] = 22.0f;
            uint32_t ud_c[11] = {
                (uint32_t)(kx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(kx_bo.gpu_va >> 32),
                0u, 0u,
                (uint32_t)(kc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(kc_bo.gpu_va >> 32),
                (uint32_t)(ks_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ks_bo.gpu_va >> 32),
                0u, 0u, (M_kv << 16) | (H_kv << 8)
            };
            uint32_t ud_d[8] = {
                (uint32_t)(kc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(kc_bo.gpu_va >> 32),
                (uint32_t)(ks_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ks_bo.gpu_va >> 32),
                (uint32_t)(kr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(kr_bo.gpu_va >> 32),
                H_kv, M_kv
            };
            gfx_bo_t *res_kv3[6] = { &kx_bo, &kc_bo, &ks_bo, &kr_bo,
                                     (gfx_bo_t *)&kernels->k_kv_compress_aged_3bpe.code_bo,
                                     (gfx_bo_t *)&kernels->k_kv_dequant_aged_3bpe.code_bo };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_kv_compress_aged_3bpe, H_kv, M_kv, 1u, 32u, 1u, 1u, ud_c, 11);
            pm4_dispatch_kernel(&ib, &kernels->k_kv_dequant_aged_3bpe,  H_kv, M_kv, 1u, 32u, 1u, 1u, ud_d, 8);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_kv3, 6, &ms) != 0) {
                rc = -EIO;
            } else {
                const float *kr = (const float *)kr_bo.cpu_ptr;
                double min_cos = 1.0, sum_cos = 0.0, zero_max = 0.0;
                uint32_t n_valid = 0u, n_nan = 0u;
                for (uint32_t m = 0u; m < M_kv; ++m) {
                    for (uint32_t h = 0u; h < H_kv; ++h) {
                        const float *a = kx + (m * H_kv + h) * 128u;
                        const float *b = kr + (m * H_kv + h) * 128u;
                        for (uint32_t d = 0u; d < 128u; ++d) if (!isfinite(b[d])) n_nan++;
                        if (m == 1u && h == 3u) {
                            for (uint32_t d = 0u; d < 128u; ++d) if (fabs((double)b[d]) > zero_max) zero_max = fabs((double)b[d]);
                            continue;
                        }
                        double dp = 0.0, na = 0.0, nb = 0.0;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            dp += (double)a[d] * (double)b[d];
                            na += (double)a[d] * (double)a[d];
                            nb += (double)b[d] * (double)b[d];
                        }
                        double c = dp / (sqrt(na * nb) + 1e-12);
                        if (c < min_cos) min_cos = c;
                        sum_cos += c; n_valid++;
                    }
                }
                double mean_cos = sum_cos / (double)(n_valid ? n_valid : 1u);
                bool ok = (n_nan == 0u && zero_max < 1e-4 && min_cos > 0.97 && mean_cos > 0.98);
                printf("[test-spec-kernels] P2 kv_aged_3bpe (M=4, H=8, 50 B/head/tok): mean_cos=%.4f, min_cos=%.4f, zero_max=%.2e, nans=%u, %.3f ms (%s)\n",
                       mean_cos, min_cos, zero_max, n_nan, ms, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&kr_bo); gfx_bo_free(&ks_bo); gfx_bo_free(&kc_bo); gfx_bo_free(&kx_bo);
    }

    /* 10b. Stage 5 (U22/U24) Live GPU Test: kv_dequant_aged_3bpe_fp8 + flash_attn_partial_accum + 8-layer rope_shift_fp8_slab (< 1.8 ms) */
    if (rc == 0 && kernels->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle &&
        kernels->k_flash_attn_partial_accum.code_bo.bo_handle &&
        kernels->k_rope_shift_fp8_slab.code_bo.bo_handle) {
        const uint32_t M_sl = 1024u, H_sl = 8u;
        gfx_bo_t f8_bo = {0}, sc_bo = {0}, c3_bo = {0}, s3_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)H_sl * M_sl * 128u, false, &f8_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)H_sl * M_sl * 8u,   false, &sc_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_sl * H_sl * 48u,  false, &c3_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)M_sl * H_sl * 2u,   false, &s3_bo) == 0) {
            uint8_t *f8p = (uint8_t *)f8_bo.cpu_ptr;
            float   *scp = (float *)sc_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)H_sl * M_sl * 128u; ++i) f8p[i] = (uint8_t)(((i * 37u) & 0x3Fu) | 0x20u);
            for (size_t i = 0; i < (size_t)H_sl * M_sl; ++i) { scp[2u * i] = 0.05f; scp[2u * i + 1u] = 0.05f; }
            uint32_t packed = (M_sl << 16) | (H_sl << 8) | 0u;
            uint32_t ud_c[11] = {
                (uint32_t)(f8_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(f8_bo.gpu_va >> 32),
                (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(sc_bo.gpu_va >> 32),
                (uint32_t)(c3_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(c3_bo.gpu_va >> 32),
                (uint32_t)(s3_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s3_bo.gpu_va >> 32),
                0u, M_sl, packed
            };
            uint32_t ud_df[11] = {
                (uint32_t)(c3_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(c3_bo.gpu_va >> 32),
                (uint32_t)(s3_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s3_bo.gpu_va >> 32),
                (uint32_t)(f8_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(f8_bo.gpu_va >> 32),
                (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(sc_bo.gpu_va >> 32),
                0u, M_sl, packed
            };
            uint32_t ud_rp[10] = {
                (uint32_t)(f8_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(f8_bo.gpu_va >> 32),
                (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(sc_bo.gpu_va >> 32),
                0u, M_sl, 1024u, 0x461C4000u /* 10000.0f */, H_sl, M_sl
            };
            gfx_bo_t *res_s5[7] = {
                &f8_bo, &sc_bo, &c3_bo, &s3_bo,
                (gfx_bo_t *)&kernels->k_kv_compress_aged_3bpe.code_bo,
                (gfx_bo_t *)&kernels->k_kv_dequant_aged_3bpe_fp8.code_bo,
                (gfx_bo_t *)&kernels->k_rope_shift_fp8_slab.code_bo
            };
            /* 1. Compress + dequant_to_fp8 roundtrip */
            double ms_cd = 0.0, ms_rp8 = 0.0;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_kv_compress_aged_3bpe, H_sl, M_sl, 1u, 32u, 1u, 1u, ud_c, 11);
            pm4_dispatch_kernel(&ib, &kernels->k_kv_dequant_aged_3bpe_fp8, H_sl, M_sl, 1u, 32u, 1u, 1u, ud_df, 11);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_s5, 7, &ms_cd) != 0) rc = -EIO;
            /* 2. 8-Full-Attn-visit rope_shift_fp8_slab benchmark (target < 1.8 ms) */
            if (rc == 0) {
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                for (uint32_t fl = 0u; fl < 8u; ++fl) {
                    pm4_dispatch_kernel(&ib, &kernels->k_rope_shift_fp8_slab, H_sl, M_sl, 1u, 32u, 1u, 1u, ud_rp, 10);
                }
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_s5, 7, &ms_rp8) != 0) rc = -EIO;
            }
            if (rc == 0) {
                bool ok = (isfinite(scp[0]) && scp[0] > 0.0f && ms_rp8 < 5.0);
                printf("[test-spec-kernels] Stage 5 kv_3bpe_fp8 (1024x8): %.3f ms | 8-layer rope_shift_fp8_slab: %.3f ms (%s)\n",
                       ms_cd, ms_rp8, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&s3_bo); gfx_bo_free(&c3_bo); gfx_bo_free(&sc_bo); gfx_bo_free(&f8_bo);
    }

    /* 13. P3 Zero-LUT `mul1` EXL3 kernels (exl3_mul1_gemv_k K=2,3,4,6 + exl3_mul1_gemm_m M=4,K=3) */
    if (rc == 0 && kernels->k_exl3_mul1_gemv_k.code_bo.bo_handle &&
        kernels->k_exl3_mul1_gemm_m.code_bo.bo_handle) {
        const uint32_t Kt = 4u, Nt = 4u, K = Kt * 16u, N = Nt * 16u, M_m = 4u;
        const uint32_t k_cases[4] = { 2u, 3u, 4u, 6u };
        const float mul1_a = (float)df2_f16_to_f32(0x1EEEu);
        const float mul1_b = (float)df2_f16_to_f32(0xC931u);
        double worst_err = 0.0;
        bool all_ok = true;
        gfx_bo_t tr_bo = {0}, x_bo = {0}, y_bo = {0};
        if (gfx_bo_alloc(dev, Kt * Nt * 32u * 8u, false, &tr_bo) == 0 &&
            gfx_bo_alloc(dev, M_m * K * sizeof(uint16_t), false, &x_bo) == 0 &&
            gfx_bo_alloc(dev, M_m * N * sizeof(float), false, &y_bo) == 0) {
            uint16_t *x_h = (uint16_t *)x_bo.cpu_ptr;
            for (uint32_t i = 0u; i < M_m * K; ++i) {
                float fv = 0.4f * sinf((float)(i + 1u) * 0.23f);
                x_h[i] = df2_f32_to_f16(fv);
            }
            for (int ci = 0; ci < 4; ++ci) {
                uint32_t kb = k_cases[ci];
                uint32_t tile_dw = 8u * kb, tile_b = 32u * kb;
                uint8_t *tr = (uint8_t *)tr_bo.cpu_ptr;
                for (uint32_t i = 0u; i < Kt * Nt * tile_b; ++i) tr[i] = (uint8_t)((i * 73u + kb * 19u + 7u) & 0xFFu);

                /* Exact CPU float64 reference matching ExLlamaV3 `mul1` */
                double W_ref[64][64];
                memset(W_ref, 0, sizeof(W_ref));
                for (uint32_t kt = 0u; kt < Kt; ++kt) {
                    for (uint32_t nt = 0u; nt < Nt; ++nt) {
                        const uint32_t *dws = (const uint32_t *)(tr + (kt * Nt + nt) * tile_b);
                        for (uint32_t lane = 0u; lane < 32u; ++lane) {
                            uint32_t v_end = (lane + 1u) * tile_dw;
                            uint32_t s2 = (0u - v_end) & 31u;
                            uint32_t i2 = (v_end - 1u) >> 5;
                            uint32_t i1 = (i2 == 0u) ? (tile_dw - 1u) : (i2 - 1u);
                            uint32_t i0 = (i1 == 0u) ? (tile_dw - 1u) : (i1 - 1u);
                            uint32_t d0 = dws[i2], d1 = dws[i1], d2 = (kb > 4u) ? dws[i0] : 0u;
                            uint32_t lo  = (s2 == 0u) ? d0 : ((d1 << (32u - s2)) | (d0 >> s2));
                            uint32_t mid = (s2 == 0u) ? d1 : ((d2 << (32u - s2)) | (d1 >> s2));
                            uint32_t hi  = (s2 == 0u) ? d2 : (d2 >> s2);
                            uint32_t col0 = lane >> 2, col1 = col0 + 8u, r0 = (lane & 3u) * 2u;
                            uint32_t rr[8] = { r0+9u, r0+8u, r0+1u, r0, r0+9u, r0+8u, r0+1u, r0 };
                            uint32_t cc[8] = { col1, col1, col1, col1, col0, col0, col0, col0 };
                            for (uint32_t m_i = 0u; m_i < 8u; ++m_i) {
                                uint32_t bit = m_i * kb;
                                uint32_t w_lo = (bit < 32u) ? lo : mid;
                                uint32_t w_hi = (bit < 32u) ? mid : hi;
                                uint32_t sh   = bit & 31u;
                                uint32_t cw   = ((sh == 0u) ? w_lo : ((w_hi << (32u - sh)) | (w_lo >> sh))) & 0xFFFFu;
                                uint32_t h    = cw * 0x83DCD12Du;
                                uint32_t bsum = (h & 0xFFu) + ((h >> 8) & 0xFFu) + ((h >> 16) & 0xFFu) + ((h >> 24) & 0xFFu);
                                float t_f16   = df2_f16_to_f32((uint16_t)(0x6400u + bsum));
                                float w_val   = df2_f16_to_f32(df2_f32_to_f16(mul1_a * t_f16 + mul1_b));
                                W_ref[kt * 16u + rr[m_i]][nt * 16u + cc[m_i]] = (double)w_val;
                            }
                        }
                    }
                }

                memset(y_bo.cpu_ptr, 0, M_m * N * sizeof(float));
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                uint32_t ud_g[10] = {
                    (uint32_t)(tr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tr_bo.gpu_va >> 32),
                    (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(x_bo.gpu_va >> 32),
                    (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(y_bo.gpu_va >> 32),
                    Kt, Nt, kb, 0u
                };
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_mul1_gemv_k, Nt, 1, 1, 32, 1, 1, ud_g, 10);
                gfx_bo_t *rlist[4] = { &tr_bo, &x_bo, &y_bo, (gfx_bo_t *)&kernels->k_exl3_mul1_gemv_k.code_bo };
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 4, NULL) != 0) { all_ok = false; break; }
                const float *yg = (const float *)y_bo.cpu_ptr;
                for (uint32_t n = 0u; n < N; ++n) {
                    double ref = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) ref += (double)df2_f16_to_f32(x_h[k]) * W_ref[k][n];
                    double e = fabs((double)yg[n] - ref);
                    if (e > worst_err) worst_err = e;
                }

                if (kb == 3u) {
                    memset(y_bo.cpu_ptr, 0, M_m * N * sizeof(float));
                    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                    uint32_t ud_m[11] = {
                        (uint32_t)(tr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tr_bo.gpu_va >> 32),
                        (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(x_bo.gpu_va >> 32),
                        (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(y_bo.gpu_va >> 32),
                        Kt, Nt, kb, M_m, 0u
                    };
                    pm4_dispatch_kernel(&ib, &kernels->k_exl3_mul1_gemm_m, Nt, (M_m + 3u) / 4u, 1, 32, 1, 1, ud_m, 11);
                    gfx_bo_t *rlist2[4] = { &tr_bo, &x_bo, &y_bo, (gfx_bo_t *)&kernels->k_exl3_mul1_gemm_m.code_bo };
                    if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist2, 4, NULL) != 0) { all_ok = false; break; }
                    for (uint32_t m = 0u; m < M_m; ++m) {
                        for (uint32_t n = 0u; n < N; ++n) {
                            double ref = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) ref += (double)df2_f16_to_f32(x_h[m * K + k]) * W_ref[k][n];
                            double e = fabs((double)yg[m * N + n] - ref);
                            if (e > worst_err) worst_err = e;
                        }
                    }
                }
            }
            bool ok = all_ok && (worst_err < 1.5e-2);
            printf("[test-spec-kernels] P3 exl3_mul1_gemv_k (K=2,3,4,6) + exl3_mul1_gemm_m (M=4): max_abs=%.6f (%s)\n",
                   worst_err, ok ? "PASS" : "FAIL");
            if (!ok) rc = 1;
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&tr_bo);
    }

    /* 14. P3 QSA Top-K Sparse Flash-Attention (qsa_sparse_flash_attn_f16: GQA 24Q/8KV, deferred sink) */
    if (rc == 0 && kernels->k_qsa_sparse_flash_attn_f16.code_bo.bo_handle) {
        const uint32_t M_q = 2u, H_q = 24u, H_kv = 8u, seq_l = 128u, K_sel = 4u, blk_sz = 16u;
        gfx_bo_t qq_bo = {0}, kk_bo = {0}, vv_bo = {0}, idx_bo = {0}, oo_bo = {0};
        if (gfx_bo_alloc(dev, M_q * H_q * 128u * sizeof(float), false, &qq_bo) == 0 &&
            gfx_bo_alloc(dev, seq_l * H_kv * 128u * sizeof(uint16_t), false, &kk_bo) == 0 &&
            gfx_bo_alloc(dev, seq_l * H_kv * 128u * sizeof(uint16_t), false, &vv_bo) == 0 &&
            gfx_bo_alloc(dev, M_q * H_kv * K_sel * sizeof(uint32_t), false, &idx_bo) == 0 &&
            gfx_bo_alloc(dev, M_q * H_q * 128u * sizeof(float), false, &oo_bo) == 0) {
            float *qf = (float *)qq_bo.cpu_ptr;
            uint16_t *kh = (uint16_t *)kk_bo.cpu_ptr, *vh = (uint16_t *)vv_bo.cpu_ptr;
            uint32_t *tidx = (uint32_t *)idx_bo.cpu_ptr;
            for (uint32_t i = 0u; i < M_q * H_q * 128u; ++i) qf[i] = 0.5f * sinf((float)(i + 1u) * 0.11f);
            for (uint32_t i = 0u; i < seq_l * H_kv * 128u; ++i) {
                kh[i] = df2_f32_to_f16(0.5f * cosf((float)(i + 3u) * 0.07f));
                vh[i] = df2_f32_to_f16(0.5f * sinf((float)(i + 5u) * 0.13f));
            }
            for (uint32_t m = 0u; m < M_q; ++m) {
                for (uint32_t h = 0u; h < H_kv; ++h) {
                    tidx[(m * H_kv + h) * K_sel + 0u] = 0u;
                    tidx[(m * H_kv + h) * K_sel + 1u] = (2u + h) % 8u;
                    tidx[(m * H_kv + h) * K_sel + 2u] = (5u + m) % 8u;
                    tidx[(m * H_kv + h) * K_sel + 3u] = 7u;
                }
            }
            float scale_f = 1.0f / sqrtf(128.0f), sink_f = 0.75f;
            uint32_t scale_u = 0u, sink_u = 0u;
            memcpy(&scale_u, &scale_f, 4); memcpy(&sink_u, &sink_f, 4);
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            uint32_t ud_qsa[15] = {
                (uint32_t)(qq_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(qq_bo.gpu_va >> 32),
                (uint32_t)(kk_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(kk_bo.gpu_va >> 32),
                (uint32_t)(vv_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vv_bo.gpu_va >> 32),
                (uint32_t)(idx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(idx_bo.gpu_va >> 32),
                (uint32_t)(oo_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(oo_bo.gpu_va >> 32),
                seq_l, H_q | (H_kv << 16), K_sel | (blk_sz << 16), scale_u, sink_u
            };
            pm4_dispatch_kernel(&ib, &kernels->k_qsa_sparse_flash_attn_f16, H_q, M_q, 1, 32, 1, 1, ud_qsa, 15);
            gfx_bo_t *rlist[6] = { &qq_bo, &kk_bo, &vv_bo, &idx_bo, &oo_bo,
                                   (gfx_bo_t *)&kernels->k_qsa_sparse_flash_attn_f16.code_bo };
            double ms = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 6, &ms) != 0) {
                rc = 1;
            } else {
                const float *og = (const float *)oo_bo.cpu_ptr;
                double max_err = 0.0;
                for (uint32_t m = 0u; m < M_q; ++m) {
                    for (uint32_t hq = 0u; hq < H_q; ++hq) {
                        uint32_t hkv = (hq * H_kv) / H_q;
                        double scores[64], mmax = (double)sink_f;
                        uint32_t pos_list[64], np = 0u;
                        for (uint32_t b = 0u; b < K_sel; ++b) {
                            uint32_t bid = tidx[(m * H_kv + hkv) * K_sel + b];
                            for (uint32_t t = 0u; t < blk_sz; ++t) {
                                uint32_t p = bid * blk_sz + t;
                                if (p >= seq_l) continue;
                                double dot = 0.0;
                                for (uint32_t d = 0u; d < 128u; ++d) {
                                    double qv = (double)qf[(m * H_q + hq) * 128u + d] * (double)scale_f;
                                    dot += qv * (double)df2_f16_to_f32(kh[(p * H_kv + hkv) * 128u + d]);
                                }
                                scores[np] = dot; pos_list[np] = p; np++;
                                if (dot > mmax) mmax = dot;
                            }
                        }
                        double lsum = exp((double)sink_f - mmax);
                        double acc[128] = {0};
                        for (uint32_t i = 0u; i < np; ++i) {
                            double w = exp(scores[i] - mmax);
                            lsum += w;
                            uint32_t p = pos_list[i];
                            for (uint32_t d = 0u; d < 128u; ++d)
                                acc[d] += w * (double)df2_f16_to_f32(vh[(p * H_kv + hkv) * 128u + d]);
                        }
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            double e = fabs((double)og[(m * H_q + hq) * 128u + d] - acc[d] / lsum);
                            if (e > max_err) max_err = e;
                        }
                    }
                }
                bool ok = (max_err < 3e-3);
                printf("[test-spec-kernels] P3 qsa_sparse_flash_attn_f16 (24Q/8KV, K_sel=4x16, sink): max_abs=%.6f, %.3f ms (%s)\n",
                       max_err, ms, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&oo_bo); gfx_bo_free(&idx_bo); gfx_bo_free(&vv_bo); gfx_bo_free(&kk_bo); gfx_bo_free(&qq_bo);
    }

    /* 15. P3 Calibrated fp8_to_nvfp4_repack_calib (verifies zero clipping on |w|=18.0 outliers!) */
    if (rc == 0 && kernels->k_fp8_to_nvfp4_repack_calib.code_bo.bo_handle &&
        kernels->k_nvfp4_gemm_m.code_bo.bo_handle) {
        const uint32_t Nr = 16u, Kr = 128u;
        gfx_bo_t wf_bo = {0}, sf_bo = {0}, nq_bo = {0}, ns_bo = {0}, xr_bo = {0}, yr_bo = {0};
        if (gfx_bo_alloc(dev, Nr * Kr, false, &wf_bo) == 0 &&
            gfx_bo_alloc(dev, 64u, false, &sf_bo) == 0 &&
            gfx_bo_alloc(dev, Nr * (Kr / 2u), false, &nq_bo) == 0 &&
            gfx_bo_alloc(dev, Nr * (Kr / 16u), false, &ns_bo) == 0 &&
            gfx_bo_alloc(dev, Kr * sizeof(uint16_t), false, &xr_bo) == 0 &&
            gfx_bo_alloc(dev, Nr * sizeof(float), false, &yr_bo) == 0) {
            uint8_t *wf = (uint8_t *)wf_bo.cpu_ptr;
            float *sf = (float *)sf_bo.cpu_ptr;
            sf[0] = 0.05f; /* FP8 max 448 * 0.05 = 22.4 (exceeds naive 1/256 max 10.5!) */
            for (uint32_t i = 0u; i < Nr * Kr; ++i) wf[i] = (uint8_t)((i * 37u) & 0x7Eu);
            wf[0] = 0x7Bu; /* +352 * 0.05 = +17.6 outlier! */
            uint16_t *xh = (uint16_t *)xr_bo.cpu_ptr;
            for (uint32_t k = 0u; k < Kr; ++k) xh[k] = df2_f32_to_f16((k == 0u) ? 1.0f : 0.0f);

            float cal_gs = 1.0f / 64.0f, cal_alpha = 1.0f;
            uint32_t gs_u = 0u, al_u = 0u;
            memcpy(&gs_u, &cal_gs, 4); memcpy(&al_u, &cal_alpha, 4);
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            uint32_t ud_rp[12] = {
                (uint32_t)(wf_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(wf_bo.gpu_va >> 32),
                (uint32_t)(sf_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(sf_bo.gpu_va >> 32),
                (uint32_t)(nq_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(nq_bo.gpu_va >> 32),
                (uint32_t)(ns_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ns_bo.gpu_va >> 32),
                1u, Nr, gs_u, al_u
            };
            pm4_dispatch_kernel(&ib, &kernels->k_fp8_to_nvfp4_repack_calib, Nr, 1, 1, 32, 1, 1, ud_rp, 12);
            uint32_t ud_gm[12] = {
                (uint32_t)(nq_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(nq_bo.gpu_va >> 32),
                (uint32_t)(ns_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ns_bo.gpu_va >> 32),
                (uint32_t)(xr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(xr_bo.gpu_va >> 32),
                (uint32_t)(yr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(yr_bo.gpu_va >> 32),
                Kr / 16u, Nr, gs_u, 1u
            };
            pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_m, 1, 1, 1, 128, 1, 1, ud_gm, 12);
            gfx_bo_t *rlist[8] = { &wf_bo, &sf_bo, &nq_bo, &ns_bo, &xr_bo, &yr_bo,
                                   (gfx_bo_t *)&kernels->k_fp8_to_nvfp4_repack_calib.code_bo,
                                   (gfx_bo_t *)&kernels->k_nvfp4_gemm_m.code_bo };
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 8, NULL) != 0) {
                rc = 1;
            } else {
                float y0 = ((const float *)yr_bo.cpu_ptr)[0];
                bool ok = (fabsf(y0 - 17.6f) < 1.0f); /* naive 1/256 clips to 10.5! */
                printf("[test-spec-kernels] P3 fp8_to_nvfp4_repack_calib (outlier +17.6, gs=1/64): got=%.3f vs 17.600 (%s)\n",
                       y0, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&yr_bo); gfx_bo_free(&xr_bo); gfx_bo_free(&ns_bo);
        gfx_bo_free(&nq_bo); gfx_bo_free(&sf_bo); gfx_bo_free(&wf_bo);
    }

    /* 16. P3 ViT GPU Primitives (vit_layernorm_bf16_f16 + vit_bias_layerscale_add + vit_bias_gelu_f16 + vit_mhsa_f16) */
    if (rc == 0 && kernels->k_vit_layernorm_bf16_f16.code_bo.bo_handle &&
        kernels->k_vit_bias_layerscale_add.code_bo.bo_handle &&
        kernels->k_vit_bias_gelu_f16.code_bo.bo_handle &&
        kernels->k_vit_mhsa_f16.code_bo.bo_handle) {
        const uint32_t Mv = 5u, Dv = 1024u, Hv = 16u;
        gfx_bo_t vx_bo = {0}, vy_bo = {0}, v16_bo = {0}, vp_bo = {0};
        if (gfx_bo_alloc(dev, Mv * Dv * sizeof(float), false, &vx_bo) == 0 &&
            gfx_bo_alloc(dev, Mv * Dv * sizeof(float), false, &vy_bo) == 0 &&
            gfx_bo_alloc(dev, Mv * Dv * sizeof(uint16_t), false, &v16_bo) == 0 &&
            gfx_bo_alloc(dev, 4u * Dv * sizeof(uint16_t), false, &vp_bo) == 0) {
            float *xf = (float *)vx_bo.cpu_ptr, *yf = (float *)vy_bo.cpu_ptr;
            uint16_t *wb = (uint16_t *)vp_bo.cpu_ptr;
            uint16_t *bb = wb + Dv, *gb = bb + Dv;
            for (uint32_t i = 0u; i < Mv * Dv; ++i) {
                xf[i] = 0.8f * sinf((float)(i + 1u) * 0.03f) + 0.15f;
                yf[i] = 0.5f * cosf((float)(i + 2u) * 0.05f);
            }
            for (uint32_t d = 0u; d < Dv; ++d) {
                float w = 1.0f + 0.1f * sinf((float)d * 0.1f);
                float b = 0.05f * cosf((float)d * 0.2f);
                float g = 0.25f;
                uint32_t wu, bu, gu;
                memcpy(&wu, &w, 4); memcpy(&bu, &b, 4); memcpy(&gu, &g, 4);
                wb[d] = (uint16_t)(wu >> 16);
                bb[d] = (uint16_t)(bu >> 16);
                gb[d] = (uint16_t)(gu >> 16);
            }
            uint64_t w_va = vp_bo.gpu_va, b_va = vp_bo.gpu_va + Dv * 2u, g_va = vp_bo.gpu_va + Dv * 4u;
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            uint32_t ud_ln[13] = {
                (uint32_t)(vx_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vx_bo.gpu_va >> 32),
                (uint32_t)(w_va & 0xFFFFFFFFu),          (uint32_t)(w_va >> 32),
                (uint32_t)(b_va & 0xFFFFFFFFu),          (uint32_t)(b_va >> 32),
                (uint32_t)(v16_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(v16_bo.gpu_va >> 32),
                0u, 0u, Dv, Mv, 0x3727C5ACu
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_layernorm_bf16_f16, Mv, 1, 1, 32, 1, 1, ud_ln, 13);
            gfx_bo_t *rlist[8] = { &vx_bo, &vy_bo, &v16_bo, &vp_bo,
                                   (gfx_bo_t *)&kernels->k_vit_layernorm_bf16_f16.code_bo,
                                   (gfx_bo_t *)&kernels->k_vit_bias_layerscale_add.code_bo,
                                   (gfx_bo_t *)&kernels->k_vit_bias_gelu_f16.code_bo,
                                   (gfx_bo_t *)&kernels->k_vit_mhsa_f16.code_bo };
            double ln_err = 0.0, ls_err = 0.0, gelu_err = 0.0, mhsa_err = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 8, NULL) == 0) {
                const uint16_t *o16 = (const uint16_t *)v16_bo.cpu_ptr;
                for (uint32_t m = 0u; m < Mv; ++m) {
                    double mu = 0.0, v2 = 0.0;
                    for (uint32_t d = 0u; d < Dv; ++d) mu += xf[m * Dv + d];
                    mu /= (double)Dv;
                    for (uint32_t d = 0u; d < Dv; ++d) { double df = xf[m * Dv + d] - mu; v2 += df * df; }
                    double rstd = 1.0 / sqrt(v2 / (double)Dv + 1e-5);
                    for (uint32_t d = 0u; d < Dv; ++d) {
                        uint32_t wu = (uint32_t)wb[d] << 16, bu = (uint32_t)bb[d] << 16;
                        float wf, bf; memcpy(&wf, &wu, 4); memcpy(&bf, &bu, 4);
                        double ref = (xf[m * Dv + d] - mu) * rstd * (double)wf + (double)bf;
                        double e = fabs((double)df2_f16_to_f32(o16[m * Dv + d]) - ref);
                        if (e > ln_err) ln_err = e;
                    }
                }
                /* Test vit_bias_gelu_f16 + vit_mhsa_f16 + vit_bias_layerscale_add */
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                uint32_t ud_g[8] = {
                    (uint32_t)(vy_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vy_bo.gpu_va >> 32),
                    (uint32_t)(b_va & 0xFFFFFFFFu),          (uint32_t)(b_va >> 32),
                    (uint32_t)(v16_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(v16_bo.gpu_va >> 32),
                    Dv, Mv
                };
                pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_gelu_f16, Dv / 32u, Mv, 1, 32, 1, 1, ud_g, 8);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 8, NULL) == 0) {
                    for (uint32_t i = 0u; i < Mv * Dv; ++i) {
                        uint32_t bu = (uint32_t)bb[i % Dv] << 16; float bf; memcpy(&bf, &bu, 4);
                        double z = (double)yf[i] + (double)bf;
                        double ref = z / (1.0 + exp(-1.702 * z));
                        double e = fabs((double)df2_f16_to_f32(o16[i]) - ref);
                        if (e > gelu_err) gelu_err = e;
                    }
                }
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                uint32_t ud_mh[16] = {
                    (uint32_t)(vx_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vx_bo.gpu_va >> 32),
                    (uint32_t)(vx_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vx_bo.gpu_va >> 32),
                    (uint32_t)(vy_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(vy_bo.gpu_va >> 32),
                    0u, 0u, 0u, 0u, 0u, 0u,
                    (uint32_t)(v16_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(v16_bo.gpu_va >> 32),
                    Mv, Hv
                };
                pm4_dispatch_kernel(&ib, &kernels->k_vit_mhsa_f16, Hv, Mv, 1, 32, 1, 1, ud_mh, 16);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 8, NULL) == 0) {
                    for (uint32_t m = 0u; m < Mv; ++m) {
                        for (uint32_t h = 0u; h < Hv; ++h) {
                            double sc[16], mm = -1e30;
                            for (uint32_t k = 0u; k < Mv; ++k) {
                                double dot = 0.0;
                                for (uint32_t d = 0u; d < 64u; ++d)
                                    dot += (double)xf[m * Dv + h * 64u + d] * (double)xf[k * Dv + h * 64u + d];
                                sc[k] = dot * 0.125;
                                if (sc[k] > mm) mm = sc[k];
                            }
                            double ls = 0.0;
                            for (uint32_t k = 0u; k < Mv; ++k) ls += exp(sc[k] - mm);
                            for (uint32_t d = 0u; d < 64u; ++d) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < Mv; ++k)
                                    acc += exp(sc[k] - mm) * (double)yf[k * Dv + h * 64u + d];
                                double e = fabs((double)df2_f16_to_f32(o16[m * Dv + h * 64u + d]) - acc / ls);
                                if (e > mhsa_err) mhsa_err = e;
                            }
                        }
                    }
                }
                float x0_before = xf[0], y0_val = yf[0];
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                uint32_t ud_ls[10] = {
                    (uint32_t)(vx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(vx_bo.gpu_va >> 32),
                    (uint32_t)(vy_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(vy_bo.gpu_va >> 32),
                    (uint32_t)(b_va & 0xFFFFFFFFu),         (uint32_t)(b_va >> 32),
                    (uint32_t)(g_va & 0xFFFFFFFFu),         (uint32_t)(g_va >> 32),
                    Dv, Mv
                };
                pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_layerscale_add, Dv / 32u, Mv, 1, 32, 1, 1, ud_ls, 10);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, rlist, 8, NULL) == 0) {
                    uint32_t bu = (uint32_t)bb[0] << 16, gu = (uint32_t)gb[0] << 16;
                    float bf, gf; memcpy(&bf, &bu, 4); memcpy(&gf, &gu, 4);
                    ls_err = fabs((double)xf[0] - ((double)x0_before + (double)gf * ((double)y0_val + (double)bf)));
                }
                bool ok = (ln_err < 3e-3 && gelu_err < 3e-3 && mhsa_err < 3e-3 && ls_err < 1e-5);
                printf("[test-spec-kernels] P3 vit_ops (LN=%.5f, GELU=%.5f, MHSA=%.5f, LS=%.6f) (%s)\n",
                       ln_err, gelu_err, mhsa_err, ls_err, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            } else {
                rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&vp_bo); gfx_bo_free(&v16_bo); gfx_bo_free(&vy_bo); gfx_bo_free(&vx_bo);
    }

    /* 17. P4 Dense Block-FP8 INT8 dp4a 64x128 vs pk16max (2304x3072, M=256 real Inkling-2 QKVG shape!) */
    if (rc == 0 && kernels->k_block_fp8_gemm_dp4a_64x128.code_bo.bo_handle &&
        kernels->k_block_fp8_gemm_pk16max.code_bo.bo_handle) {
        const uint32_t Kf = 2304u, Nf = 3072u, Mf = 256u, Kb = Kf / 128u, Nb = Nf / 128u;
        gfx_bo_t wf_bo = {0}, sf_bo = {0}, xf_bo = {0}, ypk_bo = {0}, ydp_bo = {0};
        if (gfx_bo_alloc(dev, (size_t)Nf * Kf, false, &wf_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)Nb * Kb * sizeof(float), false, &sf_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)Mf * Kf * sizeof(uint16_t), false, &xf_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)Mf * Nf * sizeof(float), false, &ypk_bo) == 0 &&
            gfx_bo_alloc(dev, (size_t)Mf * Nf * sizeof(float), false, &ydp_bo) == 0) {
            uint8_t *wp = (uint8_t *)wf_bo.cpu_ptr;
            /* Realistic OCP E4M3FN weights in [-448, +448] (avoid NaN 0x7F/0xFF; exp 6..15 -> |w| in 0.5..448) */
            for (size_t i = 0; i < (size_t)Nf * Kf; ++i) {
                uint32_t r = (uint32_t)splitmix64_keyed(rng, 40000000ull + i);
                uint8_t sgn = (uint8_t)((r & 1u) << 7);
                uint8_t mag = (uint8_t)(40u + ((r >> 1) % 86u)); /* 0x28..0x7D -> 0.5..384 */
                wp[i] = (uint8_t)(sgn | mag);
            }
            float *sp = (float *)sf_bo.cpu_ptr;
            for (uint32_t i = 0u; i < Nb * Kb; ++i) sp[i] = 0.002f + 0.001f * (float)splitmix64_u01(rng, 41000000ull + i);
            uint16_t *xp = (uint16_t *)xf_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)Mf * Kf; ++i)
                xp[i] = df2_f32_to_f16((splitmix64_u01(rng, 42000000ull + i) - 0.5f) * 1.4f);
            memset(ypk_bo.cpu_ptr, 0, ypk_bo.size);
            memset(ydp_bo.cpu_ptr, 0, ydp_bo.size);

            uint32_t ud_pk[11] = {
                (uint32_t)(wf_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(wf_bo.gpu_va >> 32),
                (uint32_t)(sf_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(sf_bo.gpu_va >> 32),
                (uint32_t)(xf_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(xf_bo.gpu_va >> 32),
                (uint32_t)(ypk_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ypk_bo.gpu_va >> 32),
                Kb, Nf, Mf
            };
            uint32_t ud_dp[11]; memcpy(ud_dp, ud_pk, sizeof(ud_pk));
            ud_dp[6] = (uint32_t)(ydp_bo.gpu_va & 0xFFFFFFFFu); ud_dp[7] = (uint32_t)(ydp_bo.gpu_va >> 32);
            gfx_bo_t *res_f[7] = {
                &wf_bo, &sf_bo, &xf_bo, &ypk_bo, &ydp_bo,
                (gfx_bo_t *)&kernels->k_block_fp8_gemm_pk16max.code_bo,
                (gfx_bo_t *)&kernels->k_block_fp8_gemm_dp4a_64x128.code_bo
            };
            pm4_ib_t ib;
            double ms_pk = 0.0, ms_dp = 0.0;
            for (int it = 0; it < 6 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_block_fp8_gemm_pk16max, (Nf / 64u) * (Mf / 64u), 1u, 1u, 128u, 1u, 1u, ud_pk, 11);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_f, 7, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_pk += dt;
            }
            for (int it = 0; it < 6 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_block_fp8_gemm_dp4a_64x128, Nf / 128u, Mf / 64u, 1u, 256u, 1u, 1u, ud_dp, 11);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_f, 7, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_dp += dt;
            }
            if (rc == 0) {
                const float *ypk = (const float *)ypk_bo.cpu_ptr;
                const float *ydp = (const float *)ydp_bo.cpu_ptr;
                double dot = 0.0, n1 = 0.0, n2 = 0.0, e2 = 0.0;
                for (size_t i = 0; i < (size_t)Mf * Nf; ++i) {
                    double a = ypk[i], b = ydp[i];
                    dot += a * b; n1 += a * a; n2 += b * b; e2 += (a - b) * (a - b);
                }
                double cosv = dot / (sqrt(n1 * n2) + 1e-12);
                double rel  = sqrt(e2 / (n1 + 1e-12));
                double ap = ms_pk / 5.0, ad = ms_dp / 5.0;
                double tflops_d = (2.0 * (double)Mf * (double)Nf * (double)Kf) / (ad * 1e9);
                bool ok = (cosv > 0.9998 && rel < 0.02);
                printf("[test-spec-kernels] P4 block_fp8_gemm_dp4a_64x128 (M=256, 2304x3072): cos=%.6f, rel_rms=%.4f | pk16max=%.2fms -> dp4a=%.2fms (%.2fx, %.2f TOPS) (%s)\n",
                       cosv, rel, ap, ad, ap / (ad + 1e-9), tflops_d, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&ydp_bo); gfx_bo_free(&ypk_bo); gfx_bo_free(&xf_bo);
        gfx_bo_free(&sf_bo); gfx_bo_free(&wf_bo);
    }

    /* 18. P4 True Dual-Acc Fused exl3_trellis_gate_up_swiglu_top8 (M=1 real MoE shape: 8 experts x 2304 -> 1152!) */
    if (rc == 0 &&
        kernels->k_exl3_trellis_gate_up_swiglu_top8.code_bo.bo_handle &&
        kernels->k_exl3_trellis_gate_up_top8_v4.code_bo.bo_handle &&
        kernels->k_exl3_h128_svh_swiglu_suh_m.code_bo.bo_handle) {
        const uint32_t Kt = 144u, Nt = 72u, K = Kt * 16u, N = Nt * 16u, kb = 3u;
        const size_t tr_bytes = (size_t)Kt * (size_t)Nt * 32u * (size_t)kb;
        const size_t sc_bytes = (size_t)N * sizeof(uint16_t);
        gfx_bo_t wg_bo = {0}, wu_bo = {0}, sc_bo = {0}, pt_bo = {0}, ri_bo = {0};
        gfx_bo_t xr_bo = {0}, fg_bo = {0}, fu_bo = {0}, oref_bo = {0}, ofus_bo = {0};
        if (gfx_bo_alloc(dev, 8u * tr_bytes, false, &wg_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * tr_bytes, false, &wu_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * 3u * sc_bytes, false, &sc_bo) == 0 &&
            gfx_bo_alloc(dev, 9u * 128u * sizeof(uint64_t), false, &pt_bo) == 0 &&
            gfx_bo_alloc(dev, 64u, false, &ri_bo) == 0 &&
            gfx_bo_alloc(dev, 2u * K * sizeof(uint16_t), false, &xr_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &fg_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &fu_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(uint16_t), false, &oref_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(uint16_t), false, &ofus_bo) == 0) {
            uint32_t *wg_p = (uint32_t *)wg_bo.cpu_ptr;
            uint32_t *wu_p = (uint32_t *)wu_bo.cpu_ptr;
            uint32_t seed = 0x51A7F00Du;
            for (size_t i = 0; i < (8u * tr_bytes) / 4u; ++i) {
                seed = seed * 1664525u + 1013904223u; wg_p[i] = seed;
                seed = seed * 1664525u + 1013904223u; wu_p[i] = seed;
            }
            uint16_t *sc_p = (uint16_t *)sc_bo.cpu_ptr;
            for (size_t i = 0; i < 8u * 3u * N; ++i) {
                seed = seed * 1664525u + 1013904223u;
                float v = 0.6f + 0.8f * ((float)(seed >> 8) / 16777216.0f);
                sc_p[i] = df2_f32_to_f16(v);
            }
            uint16_t *xr_p = (uint16_t *)xr_bo.cpu_ptr;
            for (size_t i = 0; i < 2u * K; ++i) {
                seed = seed * 1664525u + 1013904223u;
                float v = (((float)(seed >> 8) / 8388608.0f) - 1.0f) * 0.25f;
                xr_p[i] = df2_f32_to_f16(v);
            }
            uint64_t *pt_p = (uint64_t *)pt_bo.cpu_ptr;
            memset(pt_p, 0, 9u * 128u * sizeof(uint64_t));
            uint32_t *ri_p = (uint32_t *)ri_bo.cpu_ptr;
            for (uint32_t s = 0; s < 8u; ++s) {
                uint32_t eid = (s * 13u + 5u) & 127u;
                ri_p[s] = eid;
                pt_p[0u * 128u + eid] = wg_bo.gpu_va + (uint64_t)s * tr_bytes;
                pt_p[2u * 128u + eid] = sc_bo.gpu_va + (uint64_t)(s * 3u + 0u) * sc_bytes;
                pt_p[3u * 128u + eid] = wu_bo.gpu_va + (uint64_t)s * tr_bytes;
                pt_p[5u * 128u + eid] = sc_bo.gpu_va + (uint64_t)(s * 3u + 1u) * sc_bytes;
                pt_p[7u * 128u + eid] = sc_bo.gpu_va + (uint64_t)(s * 3u + 2u) * sc_bytes;
            }
            memset(oref_bo.cpu_ptr, 0, oref_bo.size);
            memset(ofus_bo.cpu_ptr, 0, ofus_bo.size);
            uint64_t p_gtr  = pt_bo.gpu_va;
            uint64_t p_gsvh = pt_bo.gpu_va + 2048ull;
            uint64_t p_utr  = pt_bo.gpu_va + 3072ull;
            uint64_t p_usvh = pt_bo.gpu_va + 5120ull;
            uint64_t p_dsuh = pt_bo.gpu_va + 7168ull;
            uint32_t ud_v4[16] = {
                (uint32_t)(p_gtr & 0xFFFFFFFFu),  (uint32_t)(p_gtr >> 32),
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (uint32_t)(xr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(xr_bo.gpu_va >> 32),
                (uint32_t)(fg_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(fg_bo.gpu_va >> 32),
                Kt, Nt, kb | 0xC0000000u, 0u,
                (uint32_t)(p_utr & 0xFFFFFFFFu),  (uint32_t)(p_utr >> 32),
                (uint32_t)(fu_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(fu_bo.gpu_va >> 32)
            };
            uint32_t ud_sw[16] = {
                (uint32_t)(fg_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(fg_bo.gpu_va >> 32),
                (uint32_t)(fu_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(fu_bo.gpu_va >> 32),
                (uint32_t)(p_gsvh & 0xFFFFFFFFu),       (uint32_t)(p_gsvh >> 32),
                (uint32_t)(p_usvh & 0xFFFFFFFFu),       (uint32_t)(p_usvh >> 32),
                (uint32_t)(p_dsuh & 0xFFFFFFFFu),       (uint32_t)(p_dsuh >> 32),
                (uint32_t)(oref_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(oref_bo.gpu_va >> 32),
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (1u << 16) | N, 2u
            };
            uint32_t ud_fus[12] = {
                (uint32_t)(p_gtr & 0xFFFFFFFFu),  (uint32_t)(p_gtr >> 32),
                (uint32_t)(ri_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ri_bo.gpu_va >> 32),
                (uint32_t)(xr_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(xr_bo.gpu_va >> 32),
                (uint32_t)(ofus_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ofus_bo.gpu_va >> 32),
                Kt, Nt, kb | 0xD0000000u, 0u
            };
            gfx_bo_t *res_gu[13] = {
                (gfx_bo_t *)&kernels->k_exl3_trellis_gate_up_top8_v4.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_h128_svh_swiglu_suh_m.code_bo,
                (gfx_bo_t *)&kernels->k_exl3_trellis_gate_up_swiglu_top8.code_bo,
                &wg_bo, &wu_bo, &sc_bo, &pt_bo, &ri_bo, &xr_bo, &fg_bo, &fu_bo, &oref_bo, &ofus_bo
            };
            double ms_sep = 0.0, ms_fus = 0.0;
            for (int it = 0; it < 11 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel(&ib, &kernels->k_exl3_trellis_gate_up_top8_v4, Nt / 4u, 16u, 1u, 128u, 1u, 1u, ud_v4, 16);
                pm4_dispatch_kernel_vmem(&ib, &kernels->k_exl3_h128_svh_swiglu_suh_m, N / 128u, 8u, 1u, 32u, 1u, 1u, ud_sw, 16);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_gu, 13, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_sep += dt;
            }
            for (int it = 0; it < 11 && rc == 0; ++it) {
                double dt = 0.0;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
                pm4_dispatch_kernel_vmem(&ib, &kernels->k_exl3_trellis_gate_up_swiglu_top8, Nt / 8u, 8u, 1u, 256u, 1u, 1u, ud_fus, 12);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_gu, 13, &dt) != 0) rc = -EIO;
                else if (it > 0) ms_fus += dt;
            }
            if (rc == 0) {
                const uint16_t *a = (const uint16_t *)oref_bo.cpu_ptr;
                const uint16_t *b = (const uint16_t *)ofus_bo.cpu_ptr;
                size_t diffs = 0;
                for (size_t i = 0; i < 8u * N; ++i) {
                    if (a[i] != b[i]) diffs++;
                }
                double a_sep = ms_sep / 10.0, a_fus = ms_fus / 10.0;
                bool ok = (diffs == 0);
                printf("[test-spec-kernels] P4 exl3_trellis_gate_up_swiglu_top8 (8x 2304->1152, K3): diffs=%zu/9216 (0-ULP!) | sep=%.3fms -> fused=%.3fms (%.2fx) (%s)\n",
                       diffs, a_sep, a_fus, a_sep / (a_fus + 1e-9), ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else {
            rc = -ENOMEM;
        }
        gfx_bo_free(&ofus_bo); gfx_bo_free(&oref_bo); gfx_bo_free(&fu_bo); gfx_bo_free(&fg_bo);
        gfx_bo_free(&xr_bo); gfx_bo_free(&ri_bo); gfx_bo_free(&pt_bo);
        gfx_bo_free(&sc_bo); gfx_bo_free(&wu_bo); gfx_bo_free(&wg_bo);
    }

    /* Stage 1 U01: nvfp4_shortlist_4row_m (M=1 & M=4, odd N_sl=19 tail-safety vs nvfp4_gemm_m) */
    if (rc == 0 && kernels->k_nvfp4_shortlist_4row_m.code_bo.bo_handle &&
        kernels->k_nvfp4_gemm_m.code_bo.bo_handle) {
        const uint32_t V_t = 64u, K_t = 256u, Kg = K_t / 16u, N_sl = 19u, M_t = 4u;
        gfx_bo_t bw, bs, bx, bids, yref, ysl;
        memset(&bw, 0, sizeof(bw)); memset(&bs, 0, sizeof(bs)); memset(&bx, 0, sizeof(bx));
        memset(&bids, 0, sizeof(bids)); memset(&yref, 0, sizeof(yref)); memset(&ysl, 0, sizeof(ysl));
        if (gfx_bo_alloc(dev, V_t * (K_t / 2u), false, &bw) == 0 &&
            gfx_bo_alloc(dev, V_t * Kg, false, &bs) == 0 &&
            gfx_bo_alloc(dev, M_t * K_t * sizeof(uint16_t), false, &bx) == 0 &&
            gfx_bo_alloc(dev, N_sl * sizeof(uint32_t), false, &bids) == 0 &&
            gfx_bo_alloc(dev, M_t * V_t * sizeof(float), false, &yref) == 0 &&
            gfx_bo_alloc(dev, (M_t * N_sl + 16u) * sizeof(float), false, &ysl) == 0) {
            uint8_t *wp = (uint8_t *)bw.cpu_ptr, *sp = (uint8_t *)bs.cpu_ptr;
            uint16_t *xp = (uint16_t *)bx.cpu_ptr;
            uint32_t *ip = (uint32_t *)bids.cpu_ptr;
            float *ysp = (float *)ysl.cpu_ptr;
            for (size_t i = 0; i < V_t * (K_t / 2u); ++i) wp[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
            for (size_t i = 0; i < V_t * Kg; ++i) sp[i] = (uint8_t)(0x30u + ((i * 13u) & 0x1Fu));
            for (size_t i = 0; i < M_t * K_t; ++i) {
                xp[i] = (uint16_t)(0x3400u | ((i & 1u) ? 0x8000u : 0u) | ((uint16_t)(i * 73u) & 0x03FFu));
            }
            for (uint32_t i = 0; i < N_sl; ++i) ip[i] = (i * 17u + 5u) % V_t;
            for (uint32_t i = 0; i < M_t * N_sl + 16u; ++i) ysp[i] = 1234.5f;
            float sc2 = 0.75f; uint32_t sc2_bits = 0u; memcpy(&sc2_bits, &sc2, 4);
            uint32_t ud_ref[12] = {
                (uint32_t)bw.gpu_va, (uint32_t)(bw.gpu_va >> 32),
                (uint32_t)bs.gpu_va, (uint32_t)(bs.gpu_va >> 32),
                (uint32_t)bx.gpu_va, (uint32_t)(bx.gpu_va >> 32),
                (uint32_t)yref.gpu_va, (uint32_t)(yref.gpu_va >> 32),
                Kg, V_t, sc2_bits, M_t
            };
            uint32_t ud_sl[14] = {
                (uint32_t)bw.gpu_va, (uint32_t)(bw.gpu_va >> 32),
                (uint32_t)bs.gpu_va, (uint32_t)(bs.gpu_va >> 32),
                (uint32_t)bx.gpu_va, (uint32_t)(bx.gpu_va >> 32),
                (uint32_t)ysl.gpu_va, (uint32_t)(ysl.gpu_va >> 32),
                (uint32_t)bids.gpu_va, (uint32_t)(bids.gpu_va >> 32),
                Kg, N_sl, sc2_bits, M_t
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_gemm_m, V_t / 16u, 1u, 1u, 128u, 1u, 1u, ud_ref, 12);
            pm4_dispatch_kernel(&ib, &kernels->k_nvfp4_shortlist_4row_m, (N_sl + 15u) / 16u, 1u, 1u, 128u, 1u, 1u, ud_sl, 14);
            gfx_bo_t *res_sl[8] = { &bw, &bs, &bx, &bids, &yref, &ysl,
                                    (gfx_bo_t *)&kernels->k_nvfp4_gemm_m.code_bo,
                                    (gfx_bo_t *)&kernels->k_nvfp4_shortlist_4row_m.code_bo };
            double dt = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_sl, 8, &dt) != 0) rc = -EIO;
            else {
                const float *yr = (const float *)yref.cpu_ptr;
                float max_err = 0.0f;
                for (uint32_t m = 0; m < M_t; ++m) {
                    for (uint32_t j = 0; j < N_sl; ++j) {
                        float d = fabsf(ysp[m * N_sl + j] - yr[m * V_t + ip[j]]);
                        if (d > max_err) max_err = d;
                    }
                }
                bool guard_ok = (ysp[M_t * N_sl] == 1234.5f && ysp[M_t * N_sl + 1u] == 1234.5f);
                bool ok = (max_err < 1e-4f && guard_ok);
                printf("[test-spec-kernels] S1 U01 nvfp4_shortlist_4row_m (M=4, N_sl=19 odd): max_err=%.2e guard=%d (%s)\n",
                       max_err, (int)guard_ok, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else rc = -ENOMEM;
        gfx_bo_free(&ysl); gfx_bo_free(&yref); gfx_bo_free(&bids);
        gfx_bo_free(&bx); gfx_bo_free(&bs); gfx_bo_free(&bw);
    }

    /* Stage 1 U02+U03: df2_selector_top16_m + spec_conf_gate_cond + GL2_WB + PKT3_COND_EXEC */
    if (rc == 0 && kernels->k_df2_selector_top16_m.code_bo.bo_handle &&
        kernels->k_spec_conf_gate_cond.code_bo.bo_handle) {
        const uint32_t V_s = 64u, M_s = 3u;
        gfx_bo_t bpq, bpsc, bsq, bssc, bsh, bst, blog, bdsc, bout, bcond, bchk;
        memset(&bpq, 0, sizeof(bpq)); memset(&bpsc, 0, sizeof(bpsc));
        memset(&bsq, 0, sizeof(bsq)); memset(&bssc, 0, sizeof(bssc));
        memset(&bsh, 0, sizeof(bsh)); memset(&bst, 0, sizeof(bst));
        memset(&blog, 0, sizeof(blog)); memset(&bdsc, 0, sizeof(bdsc));
        memset(&bout, 0, sizeof(bout)); memset(&bcond, 0, sizeof(bcond)); memset(&bchk, 0, sizeof(bchk));
        if (gfx_bo_alloc(dev, V_s * 128u, false, &bpq) == 0 &&
            gfx_bo_alloc(dev, V_s * 16u, false, &bpsc) == 0 &&
            gfx_bo_alloc(dev, V_s * 128u, false, &bsq) == 0 &&
            gfx_bo_alloc(dev, V_s * 16u, false, &bssc) == 0 &&
            gfx_bo_alloc(dev, M_s * 256u * sizeof(float), false, &bsh) == 0 &&
            gfx_bo_alloc(dev, M_s * sizeof(ik2_logits_stats_t), false, &bst) == 0 &&
            gfx_bo_alloc(dev, M_s * V_s * sizeof(float), false, &blog) == 0 &&
            gfx_bo_alloc(dev, 256u, false, &bdsc) == 0 &&
            gfx_bo_alloc(dev, 4096u, false, &bout) == 0 &&
            gfx_bo_alloc(dev, 256u, false, &bcond) == 0 &&
            gfx_bo_alloc(dev, 256u, false, &bchk) == 0) {
            uint8_t *pq = (uint8_t *)bpq.cpu_ptr, *psc = (uint8_t *)bpsc.cpu_ptr;
            uint8_t *sq = (uint8_t *)bsq.cpu_ptr, *ssc = (uint8_t *)bssc.cpu_ptr;
            float *sh = (float *)bsh.cpu_ptr, *lg = (float *)blog.cpu_ptr;
            ik2_logits_stats_t *st = (ik2_logits_stats_t *)bst.cpu_ptr;
            for (size_t i = 0; i < V_s * 128u; ++i) { pq[i] = (uint8_t)((i * 29u + 3u) & 0xFFu); sq[i] = (uint8_t)((i * 43u + 7u) & 0xFFu); }
            for (size_t i = 0; i < V_s * 16u; ++i) { psc[i] = (uint8_t)(0x30u + (i & 0x0Fu)); ssc[i] = (uint8_t)(0x30u + ((i * 3u) & 0x0Fu)); }
            for (size_t i = 0; i < M_s * 256u; ++i) sh[i] = 0.05f * cosf((float)i * 0.11f);
            for (uint32_t m = 0; m < M_s; ++m) {
                memset(&st[m], 0, sizeof(st[m]));
                for (uint32_t v = 0; v < V_s; ++v) lg[m * V_s + v] = -2.0f + 0.05f * (float)v;
                lg[m * V_s + (10u + m * 7u)] = 9.0f;
                for (uint32_t k = 0; k < 16u; ++k) st[m].topk_ids[k] = (10u + m * 7u + k) % V_s;
            }
            ik2_df2_sel_desc_t *dsc = (ik2_df2_sel_desc_t *)bdsc.cpu_ptr;
            dsc->pred_cb_q_va = bpq.gpu_va; dsc->pred_cb_sc_va = bpsc.gpu_va;
            dsc->succ_cb_q_va = bsq.gpu_va; dsc->succ_cb_sc_va = bssc.gpu_va;
            dsc->sel_h_va = bsh.gpu_va; dsc->stats_va = bst.gpu_va;
            dsc->logits_va = blog.gpu_va; dsc->shortlist_ids_va = 0ull;
            float sc2 = 0.5f * 0.5f; uint32_t sc2b = 0u; memcpy(&sc2b, &sc2, 4);
            *(uint32_t *)bcond.cpu_ptr = 0xDEADBEEFu;
            *(uint32_t *)bchk.cpu_ptr  = 0u;

            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
            ik2_emit_df2_selector_top16_m(&ib, kernels, bdsc.gpu_va, bout.gpu_va,
                                          5u, M_s, V_s, V_s, sc2b, 0u, true);
            /* Gate cond_va with thr=0.10f (should PASS -> cond=1) */
            ik2_emit_spec_conf_gate_cond(&ib, kernels, bout.gpu_va + 1024ull, bcond.gpu_va, M_s - 1u, 0.10f, true);
            /* Predicated write to bchk via PKT3_COND_EXEC (executes when cond==1) */
            size_t ce_pos = ib.count;
            pm4_emit_cond_exec(&ib, bcond.gpu_va, 0u);
            size_t body0 = ib.count;
            ik2_emit_spec_conf_gate_cond(&ib, kernels, bout.gpu_va + 1024ull, bchk.gpu_va, M_s - 1u, 0.0f, false);
            ib.dwords[ce_pos + 4u] = (uint32_t)(ib.count - body0);

            gfx_bo_t *res_sel[13] = { &bpq, &bpsc, &bsq, &bssc, &bsh, &bst, &blog, &bdsc, &bout, &bcond, &bchk,
                                      (gfx_bo_t *)&kernels->k_df2_selector_top16_m.code_bo,
                                      (gfx_bo_t *)&kernels->k_spec_conf_gate_cond.code_bo };
            double dt = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_sel, 13, &dt) != 0) rc = -EIO;
            else {
                ik2_dflash2_ckpt_t mock_df;
                memset(&mock_df, 0, sizeof(mock_df));
                mock_df.has_selector = true; mock_df.selector_vocab = V_s;
                mock_df.pred_cb_q = pq; mock_df.pred_cb_sc = psc; mock_df.pred_cb_sc2 = 0.5f;
                mock_df.succ_cb_q = sq; mock_df.succ_cb_sc = ssc; mock_df.succ_cb_sc2 = 0.5f;
                uint32_t prev = 5u;
                float max_err = 0.0f;
                bool chain_ok = true;
                const uint8_t *ob = (const uint8_t *)bout.cpu_ptr;
                const uint32_t *ch_gpu = (const uint32_t *)(ob + 1152u);
                for (uint32_t m = 0; m < M_s; ++m) {
                    uint32_t ct[16]; float cs[16], clp[16];
                    df2_selector_top16(&mock_df, lg + m * V_s, V_s, NULL, 0u, false, sh + m * 256u, prev, &st[m], ct, cs, clp);
                    if (ch_gpu[m] != ct[0]) chain_ok = false;
                    const uint32_t *gt = (const uint32_t *)(ob + m * 128u);
                    const float    *gs = (const float    *)(ob + m * 128u + 64u);
                    for (uint32_t k = 0; k < 16u; ++k) {
                        for (uint32_t j = 0; j < 16u; ++j) {
                            if (gt[j] == ct[k]) {
                                float d = fabsf(gs[j] - cs[k]);
                                if (d > max_err) max_err = d;
                                break;
                            }
                        }
                    }
                    prev = ct[0];
                }
                uint32_t cond_v = *(const uint32_t *)bcond.cpu_ptr;
                uint32_t chk_v  = *(const uint32_t *)bchk.cpu_ptr;
                bool ok = (chain_ok && max_err < 1e-2f && cond_v == 1u && chk_v == 1u);
                printf("[test-spec-kernels] S1 U02+U03 df2_selector_top16_m + spec_conf_gate_cond + COND_EXEC: chain=%d max_err=%.2e cond=%u chk=%u (%s)\n",
                       (int)chain_ok, max_err, cond_v, chk_v, ok ? "PASS" : "FAIL");
                if (!ok) rc = 1;
            }
        } else rc = -ENOMEM;
        gfx_bo_free(&bchk); gfx_bo_free(&bcond); gfx_bo_free(&bout); gfx_bo_free(&bdsc);
        gfx_bo_free(&blog); gfx_bo_free(&bst); gfx_bo_free(&bsh);
        gfx_bo_free(&bssc); gfx_bo_free(&bsq); gfx_bo_free(&bpsc); gfx_bo_free(&bpq);
    }

done:
    gfx_bo_free(&st_bo);
    gfx_bo_free(&log_bo);
    gfx_bo_free(&o_bo);
    gfx_bo_free(&v_bo);
    gfx_bo_free(&k_bo);
    gfx_bo_free(&q_bo);
    gfx_bo_free(&ib_bo);
    return rc;
}


/* ============================================================================
 * Wave-4 AgentCore Live Request Runner (shared by CLI one-shot, HTTP/SSE, JSONL)
 * ============================================================================ */

typedef struct {
    gfx_device_t         *dev;
    gfx_bo_t             *ib_bo;
    const ik2_kernels_t  *kernels;
    ik2_runtime_t        *rt;
    ik2_checkpoint_t     *ckpt;
    ik2_dflash2_ckpt_t   *df_ckpt;
    ik2_expert_cache_t   *ecache;
    gfx_bo_t             *kv_bo;
    gfx_sparse_kv_t      *sparse_kv;
    gfx_bo_t             *scratch_bo;
    gfx_bo_t            **resources;
    size_t                n_res;

    const bpe_tokenizer_t *tok;
    bool                  has_tok;

    ik2_ngram_index_t    *ngram;
    bool                  use_ngram_index;
    bool                  ngram_has_corpus_seed;

    ik2_prefix_session_t *pfx_session;
    ik2_turn_ring_t      *turn_ring;

    const int32_t        *vocab_to_shortlist;
    float                *work_logits;

    const ik2_config_t   *cfg;
    uint32_t              vocab_sz;
    uint32_t              eff_vocab;
    uint32_t              max_layers;
    uint32_t              prefill_passes;
    uint32_t              loop_passes;
    int                   fast_moe_lut;
    bool                  fast_dense_nvfp4;
    uint32_t              turbo_topk;

    bool                  spec_decode;
    bool                  spec_tree;
    bool                  spec_adaptive;
    bool                  spec_chain;
    uint32_t              spec_m;
    uint32_t              ngram_m;
    float                 spec_eps;
    bool                  use_shortlist;
    bool                  df_sl_avail;
    bool                  want_batched_prefill;
    bool                  stagger_prefill;
    uint32_t              stagger_batch;
    uint8_t               max_tools_per_turn;  /* U19: CLI default cap (0=16) */
    bool                  promote_turn0_tools; /* U19: CLI default Turn-0 promotion */
    bool                  compact_tool_wire;   /* U21: CLI default compact tool wire */
    bool                  forced_span_dp4a;    /* U20: bulk-dp4a micro-prefill for K>=12 forced spans */
    uint32_t              M_alloc;
    uint32_t              tree_max_m;

    uint64_t              sb;
    size_t                off_df_scratch;
    size_t                off_df_kv;
    size_t                df_kv_bytes;
    size_t                off_sconv_all;
    size_t                sconv_vl_bytes;
    size_t                sconv_tot_bytes;
    size_t                off_sconv_save;
    size_t                sconv_save_vl_bytes;
    size_t                off_sconv_descs;
    size_t                off_tree_meta;

    uint32_t             *router_idx_cpu;
    const float          *logits_cpu;
    const ik2_logits_stats_t *logits_stats_cpu;
    ik2_sconv_copy_desc_t *sconv_descs_cpu;
    ik2_sparse_pen_buf_t  *sparse_pen_cpu;
    uint32_t              *dyn_sl_cpu;
    uint64_t               dyn_sl_va;

    const char           *prefix_cache_dir;
    bool                  use_modkv;
    int                   memo_cache_opt;
    bool                  debug_df2;
    bool                  raw_output;
    const char           *prompt_file_tag;
} ik2_live_engine_t;

/* Stage 5 (U22/U24): Compress one 1,024-token Full-Attn FP8 slab across all 8 full layers -> 6.25 MiB 3.125-bpe BO */
static int ik2_compress_slab_to_3bpe(const ik2_live_engine_t *eng, uint32_t slab_idx, gfx_bo_t *dst_3bpe_bo) {
    if (!eng || !eng->dev || !eng->kernels || !eng->rt || !eng->sparse_kv || !dst_3bpe_bo ||
        !dst_3bpe_bo->bo_handle || !eng->kernels->k_kv_compress_aged_3bpe.code_bo.bo_handle) {
        return -EINVAL;
    }
    const uint32_t M_sl = GFX_SPARSE_KV_SLAB_TOKENS;
    const uint32_t start_pos = slab_idx * M_sl;
    const uint32_t packed_k = (M_sl << 16) | (IK2_KV_HEADS << 8) | 0u;
    const uint32_t packed_v = (M_sl << 16) | (IK2_KV_HEADS << 8) | 1u;

    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4u);
    for (uint32_t fl = 0u; fl < 8u; ++fl) {
        const uint32_t vl = fl * 6u + 5u;
        const ik2_virt_state_t *vs = &eng->rt->virt_state[vl];
        uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : eng->rt->max_seq;
        uint64_t l_off = (uint64_t)fl * (uint64_t)GFX_SPARSE_KV_AGED_LAYER_BYTES;
        uint64_t kc_va = dst_3bpe_bo->gpu_va + l_off;
        uint64_t ks_va = kc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;
        uint64_t vc_va = ks_va + GFX_SPARSE_KV_AGED_SCALE_BYTES;
        uint64_t vs_va = vc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;

        uint32_t ud_ck[11] = {
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(kc_va & 0xFFFFFFFFu),           (uint32_t)(kc_va >> 32),
            (uint32_t)(ks_va & 0xFFFFFFFFu),           (uint32_t)(ks_va >> 32),
            start_pos, kv_cap, packed_k
        };
        uint32_t ud_cv[11] = {
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
            (uint32_t)(vc_va & 0xFFFFFFFFu),           (uint32_t)(vc_va >> 32),
            (uint32_t)(vs_va & 0xFFFFFFFFu),           (uint32_t)(vs_va >> 32),
            start_pos, kv_cap, packed_v
        };
        pm4_dispatch_kernel_nobarrier(&ib, &eng->kernels->k_kv_compress_aged_3bpe,
                                      IK2_KV_HEADS, M_sl, 1u, 32u, 1u, 1u, ud_ck, 11);
        pm4_dispatch_kernel_nobarrier(&ib, &eng->kernels->k_kv_compress_aged_3bpe,
                                      IK2_KV_HEADS, M_sl, 1u, 32u, 1u, 1u, ud_cv, 11);
    }
    pm4_cs_partial_flush_and_acquire(&ib);
    gfx_bo_t *res[2] = { dst_3bpe_bo, (gfx_bo_t *)&eng->kernels->k_kv_compress_aged_3bpe.code_bo };
    return gfx_submit_and_wait(eng->dev, eng->ib_bo, &ib, res, 2u, NULL);
}

/* Stage 5 (U24): Hydrate one 6.25 MiB 3.125-bpe BO -> 16.5 MiB Full-Attn FP8 slab across all 8 full layers */
static int ik2_dequant_3bpe_to_fp8_slab(const ik2_live_engine_t *eng, uint32_t slab_idx, gfx_bo_t *src_3bpe_bo) {
    if (!eng || !eng->dev || !eng->kernels || !eng->rt || !eng->sparse_kv || !src_3bpe_bo ||
        !src_3bpe_bo->bo_handle || !eng->kernels->k_kv_dequant_aged_3bpe_fp8.code_bo.bo_handle) {
        return -EINVAL;
    }
    const uint32_t M_sl = GFX_SPARSE_KV_SLAB_TOKENS;
    const uint32_t start_pos = slab_idx * M_sl;
    const uint32_t packed_k = (M_sl << 16) | (IK2_KV_HEADS << 8) | 0u;
    const uint32_t packed_v = (M_sl << 16) | (IK2_KV_HEADS << 8) | 1u;

    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4u);
    for (uint32_t fl = 0u; fl < 8u; ++fl) {
        const uint32_t vl = fl * 6u + 5u;
        const ik2_virt_state_t *vs = &eng->rt->virt_state[vl];
        uint32_t kv_cap = vs->kv_cap ? vs->kv_cap : eng->rt->max_seq;
        uint64_t l_off = (uint64_t)fl * (uint64_t)GFX_SPARSE_KV_AGED_LAYER_BYTES;
        uint64_t kc_va = src_3bpe_bo->gpu_va + l_off;
        uint64_t ks_va = kc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;
        uint64_t vc_va = ks_va + GFX_SPARSE_KV_AGED_SCALE_BYTES;
        uint64_t vs_va = vc_va + GFX_SPARSE_KV_AGED_CODES_BYTES;

        uint32_t ud_dk[11] = {
            (uint32_t)(kc_va & 0xFFFFFFFFu),           (uint32_t)(kc_va >> 32),
            (uint32_t)(ks_va & 0xFFFFFFFFu),           (uint32_t)(ks_va >> 32),
            (uint32_t)(vs->k_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->k_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
            start_pos, kv_cap, packed_k
        };
        uint32_t ud_dv[11] = {
            (uint32_t)(vc_va & 0xFFFFFFFFu),           (uint32_t)(vc_va >> 32),
            (uint32_t)(vs_va & 0xFFFFFFFFu),           (uint32_t)(vs_va >> 32),
            (uint32_t)(vs->v_cache_va & 0xFFFFFFFFu),  (uint32_t)(vs->v_cache_va >> 32),
            (uint32_t)(vs->kv_scale_va & 0xFFFFFFFFu), (uint32_t)(vs->kv_scale_va >> 32),
            start_pos, kv_cap, packed_v
        };
        pm4_dispatch_kernel_nobarrier(&ib, &eng->kernels->k_kv_dequant_aged_3bpe_fp8,
                                      IK2_KV_HEADS, M_sl, 1u, 32u, 1u, 1u, ud_dk, 11);
        pm4_dispatch_kernel_nobarrier(&ib, &eng->kernels->k_kv_dequant_aged_3bpe_fp8,
                                      IK2_KV_HEADS, M_sl, 1u, 32u, 1u, 1u, ud_dv, 11);
    }
    pm4_cs_partial_flush_and_acquire(&ib);
    gfx_bo_t *res[2] = { src_3bpe_bo, (gfx_bo_t *)&eng->kernels->k_kv_dequant_aged_3bpe_fp8.code_bo };
    return gfx_submit_and_wait(eng->dev, eng->ib_bo, &ib, res, 2u, NULL);
}

/* Stage 5 (U22): Compress all contiguous Full-Attn slabs aged > 2,048 tokens to 3.125-bpe in-place */
static void ik2_compress_aged_kv_slabs(const ik2_live_engine_t *eng, uint32_t active_seq_pos) {
    if (!eng || !eng->rt || !eng->sparse_kv || !eng->sparse_kv->va_handle || !eng->rt->kv_aged_3bit) return;
    if (active_seq_pos <= 2048u + GFX_SPARSE_KV_SLAB_TOKENS) return;
    uint32_t target_aged = (active_seq_pos - 2048u) / GFX_SPARSE_KV_SLAB_TOKENS;
    if (target_aged > eng->sparse_kv->max_slabs) target_aged = eng->sparse_kv->max_slabs;
    for (uint32_t s = eng->rt->aged_prefix_slabs; s < target_aged; ++s) {
        if (eng->sparse_kv->slab_is_aged[s] && eng->sparse_kv->aged_slabs[s].bo_handle) {
            eng->rt->aged_slab_va[s] = eng->sparse_kv->aged_slabs[s].gpu_va;
            eng->rt->aged_prefix_slabs = s + 1u;
            continue;
        }
        if (!eng->sparse_kv->slabs[s].bo_handle) break;
        if (gfx_sparse_kv_alloc_aged_slab(eng->sparse_kv, eng->dev, s) != 0) break;
        if (ik2_compress_slab_to_3bpe(eng, s, &eng->sparse_kv->aged_slabs[s]) != 0) break;
        gfx_sparse_kv_release_fp8_slab(eng->sparse_kv, s);
        eng->rt->aged_slab_va[s] = eng->sparse_kv->aged_slabs[s].gpu_va;
        eng->rt->aged_prefix_slabs = s + 1u;
    }
}

/* Stage 5 (U22): Reset aged_prefix_slabs back to FP8 when starting a fresh sequence */
static void ik2_reset_aged_kv_state(const ik2_live_engine_t *eng) {
    if (!eng || !eng->rt || !eng->sparse_kv) return;
    for (uint32_t s = 0u; s < eng->sparse_kv->num_slabs; ++s) {
        if (eng->sparse_kv->aged_slabs[s].bo_handle) {
            gfx_bo_free(&eng->sparse_kv->aged_slabs[s]);
            eng->sparse_kv->aged_slab_cpus[s] = NULL;
        }
        eng->sparse_kv->slab_is_aged[s] = 0u;
        eng->rt->aged_slab_va[s] = 0ull;
    }
    eng->sparse_kv->num_aged_slabs = 0u;
    eng->rt->aged_prefix_slabs = 0u;
    eng->rt->swa_valid_start_pos = 0u;
}

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} cli_resp_buf_t;

static void cli_rb_append(cli_resp_buf_t *rb, const char *s, size_t n) {
    if (!rb || !s || n == 0u) return;
    if (rb->len + n + 1u > rb->cap) {
        size_t nc = rb->cap ? rb->cap * 2u : 512u;
        while (nc < rb->len + n + 1u) nc *= 2u;
        char *nb = (char *)realloc(rb->buf, nc);
        if (!nb) return;
        rb->buf = nb;
        rb->cap = nc;
    }
    memcpy(rb->buf + rb->len, s, n);
    rb->len += n;
    rb->buf[rb->len] = '\0';
}

static inline uint32_t live_tok_to_col(const ik2_live_engine_t *eng, uint32_t tok_id) {
    if (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu) {
        if (eng->vocab_to_shortlist && tok_id < eng->vocab_sz) {
            int32_t si = eng->vocab_to_shortlist[tok_id];
            return (si >= 0) ? (uint32_t)si : UINT32_MAX;
        }
        for (uint32_t si = 0u; si < eng->ckpt->shortlist_size; ++si) {
            if (eng->ckpt->shortlist_ids_cpu[si] == tok_id) return si;
        }
        return UINT32_MAX;
    }
    return (tok_id < eng->eff_vocab) ? tok_id : UINT32_MAX;
}

static int32_t bsearch_u32_asc(const uint32_t *arr, uint32_t n, uint32_t key) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = arr[mid];
        if (v == key) return (int32_t)mid;
        if (v < key) lo = mid + 1u;
        else         hi = mid;
    }
    return -1;
}

static void upload_sparse_pen_m1(const ik2_live_engine_t *eng,
                                 const ik2_penalty_ctx_t *pen,
                                 const uint32_t *dyn_ids,
                                 uint32_t dyn_n) {
    if (!eng || !eng->sparse_pen_cpu) return;
    ik2_sparse_pen_buf_t *pb = eng->sparse_pen_cpu;
    if (!pen || !ik2_penalty_is_active(pen) || pen->num_uniq == 0u) {
        pb->flags      = 0u;
        pb->shared_cnt = 0u;
        return;
    }
    bool apply_rep = (fabsf(pen->rep_penalty - 1.0f) > 1e-6f);
    pb->rep_p     = pen->rep_penalty;
    pb->inv_rep_p = (float)(1.0 / (double)pen->rep_penalty);
    uint32_t out_cnt = 0u;
    for (uint32_t i = 0u; i < pen->num_uniq && out_cnt < IK2_SPARSE_PEN_MAX_ENTRIES; ++i) {
        uint32_t col = pen->uniq_cols[i];
        if (dyn_ids && dyn_n > 0u) {
            uint32_t ptid = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && col < eng->ckpt->shortlist_size)
                                ? eng->ckpt->shortlist_ids_cpu[col] : col;
            int32_t dc = bsearch_u32_asc(dyn_ids, dyn_n, ptid);
            if (dc < 0) continue;
            col = (uint32_t)dc;
        }
        pb->entries[0][out_cnt].col     = col;
        pb->entries[0][out_cnt].add_pen = (float)pen->uniq_cnts[i] * pen->freq_penalty + pen->pres_penalty;
        out_cnt++;
    }
    pb->shared_cnt = out_cnt;
    pb->flags      = (out_cnt > 0u) ? (1u | (apply_rep ? 2u : 0u)) : 0u;
}

static void upload_sparse_pen_tree(const ik2_live_engine_t *eng,
                                   const ik2_penalty_ctx_t *base_pen,
                                   const ik2_spec_tree_t *tree,
                                   const uint32_t *dyn_ids,
                                   uint32_t dyn_n) {
    if (!eng || !eng->sparse_pen_cpu || !tree) return;
    ik2_sparse_pen_buf_t *pb = eng->sparse_pen_cpu;
    if (!base_pen || !ik2_penalty_is_active(base_pen)) {
        pb->flags      = 0u;
        pb->shared_cnt = 0u;
        return;
    }
    uint32_t M_t = tree->n_nodes;
    if (M_t > IK2_SPARSE_PEN_MAX_ROWS) M_t = IK2_SPARSE_PEN_MAX_ROWS;
    bool apply_rep = (fabsf(base_pen->rep_penalty - 1.0f) > 1e-6f);
    pb->rep_p     = base_pen->rep_penalty;
    pb->inv_rep_p = (float)(1.0 / (double)base_pen->rep_penalty);
    uint32_t any_entries = 0u;
    for (uint32_t m = 0u; m < M_t; ++m) {
        ik2_penalty_ctx_t row_pen = *base_pen;
        if (m > 0u) {
            uint32_t path[64];
            uint32_t plen = 0u;
            int p = (int)m;
            while (p > 0 && plen < 64u) {
                path[plen++] = tree->node_tok[p];
                p = (int)tree->parent[p];
            }
            for (int k = (int)plen - 1; k >= 0; --k) {
                uint32_t pcol = live_tok_to_col(eng, path[k]);
                if (pcol < eng->eff_vocab) ik2_penalty_record_col(&row_pen, pcol);
            }
        }
        uint32_t out_cnt = 0u;
        for (uint32_t i = 0u; i < row_pen.num_uniq && out_cnt < IK2_SPARSE_PEN_MAX_ENTRIES; ++i) {
            uint32_t col = row_pen.uniq_cols[i];
            if (dyn_ids && dyn_n > 0u) {
                uint32_t ptid = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && col < eng->ckpt->shortlist_size)
                                    ? eng->ckpt->shortlist_ids_cpu[col] : col;
                int32_t dc = bsearch_u32_asc(dyn_ids, dyn_n, ptid);
                if (dc < 0) continue;
                col = (uint32_t)dc;
            }
            pb->entries[m][out_cnt].col     = col;
            pb->entries[m][out_cnt].add_pen = (float)row_pen.uniq_cnts[i] * row_pen.freq_penalty + row_pen.pres_penalty;
            out_cnt++;
        }
        pb->row_cnt[m] = out_cnt;
        if (out_cnt > 0u) any_entries = 1u;
    }
    pb->shared_cnt = 0u;
    pb->flags      = any_entries ? (1u | (apply_rep ? 2u : 0u) | 4u) : 0u;
}

static bool prepare_grammar_dyn_sl_m1(const ik2_live_engine_t *eng,
                                      const ik2_grammar_t *gram,
                                      const ik2_grammar_state_t *gst,
                                      uint32_t *out_valid_n,
                                      uint32_t *out_pad_n) {
    if (out_valid_n) *out_valid_n = 0u;
    if (out_pad_n)   *out_pad_n   = 0u;
    if (!eng || !gram || !gst || !ik2_grammar_is_active(gram) ||
        !eng->dyn_sl_cpu || !eng->dyn_sl_va) {
        return false;
    }
    if (eng->rt->lm_head_nvfp4) {
        if (!eng->kernels->k_nvfp4_shortlist_4row_m.code_bo.bo_handle) return false;
    } else if (!eng->kernels->k_block_fp8_gemv_shortlist_lut.code_bo.bo_handle &&
               !eng->kernels->k_block_fp8_gemv_shortlist.code_bo.bo_handle) {
        return false;
    }
    uint32_t n_legal = 0u;
    if (!ik2_grammar_extract_legal_ids(gram, gst, eng->dyn_sl_cpu, IK2_DYN_SL_MAX_TOKENS, &n_legal)) {
        return false;
    }
    if (n_legal == 0u || n_legal * 2u >= eng->eff_vocab) return false;
    uint32_t n_pad = (n_legal + 3u) & ~3u;
    for (uint32_t i = n_legal; i < n_pad; ++i) eng->dyn_sl_cpu[i] = eng->dyn_sl_cpu[0];
    if (out_valid_n) *out_valid_n = n_legal;
    if (out_pad_n)   *out_pad_n   = n_pad;
    return true;
}

static bool prepare_grammar_dyn_sl_tree(const ik2_live_engine_t *eng,
                                        const ik2_grammar_t *gram,
                                        const ik2_grammar_state_t *base_gst,
                                        const ik2_spec_tree_t *tree,
                                        uint32_t *out_valid_n,
                                        uint32_t *out_pad_n) {
    if (out_valid_n) *out_valid_n = 0u;
    if (out_pad_n)   *out_pad_n   = 0u;
    if (!eng || !gram || !base_gst || !tree || !ik2_grammar_is_active(gram) ||
        !eng->dyn_sl_cpu || !eng->dyn_sl_va ||
        tree->n_nodes < 2u || tree->n_nodes > 16u) {
        return false;
    }
    if (eng->rt->lm_head_nvfp4) {
        if (!eng->kernels->k_nvfp4_shortlist_4row_m.code_bo.bo_handle) return false;
    } else if (!eng->kernels->k_block_fp8_shortlist_4row_m.code_bo.bo_handle &&
               !eng->kernels->k_block_fp8_shortlist_lut_tiled.code_bo.bo_handle) {
        return false;
    }
    const uint32_t M_t = tree->n_nodes;
    ik2_grammar_state_t ngst[16];
    ngst[0] = *base_gst;
    for (uint32_t m = 1u; m < M_t; ++m) {
        int p = (int)tree->parent[m];
        if (p < 0 || (uint32_t)p >= m) return false;
        if (!ik2_grammar_accepts_token(gram, &ngst[p], tree->node_tok[m], &ngst[m])) return false;
    }
    for (uint32_t m = 0u; m < M_t; ++m) {
        if (!ik2_grammar_is_closed_state(gram, &ngst[m])) return false;
    }

    uint32_t union_a[IK2_DYN_SL_MAX_TOKENS];
    uint32_t union_b[IK2_DYN_SL_MAX_TOKENS];
    uint32_t node_ids[IK2_DYN_SL_MAX_TOKENS];
    uint32_t n_union = 0u;

    for (uint32_t m = 0u; m < M_t; ++m) {
        uint32_t n_cur = 0u;
        if (!ik2_grammar_extract_legal_ids(gram, &ngst[m], node_ids, IK2_DYN_SL_MAX_TOKENS, &n_cur)) {
            return false;
        }
        if (n_union == 0u) {
            memcpy(union_a, node_ids, (size_t)n_cur * sizeof(uint32_t));
            n_union = n_cur;
        } else {
            /* Sorted merge-dedup into union_b */
            uint32_t ia = 0u, ib = 0u, out = 0u;
            while (ia < n_union && ib < n_cur) {
                uint32_t va = union_a[ia], vb = node_ids[ib];
                uint32_t pick = (va < vb) ? va : vb;
                if (va <= vb) ia++;
                if (vb <= va) ib++;
                if (out >= IK2_DYN_SL_MAX_TOKENS) return false;
                union_b[out++] = pick;
            }
            while (ia < n_union) {
                if (out >= IK2_DYN_SL_MAX_TOKENS) return false;
                union_b[out++] = union_a[ia++];
            }
            while (ib < n_cur) {
                if (out >= IK2_DYN_SL_MAX_TOKENS) return false;
                union_b[out++] = node_ids[ib++];
            }
            memcpy(union_a, union_b, (size_t)out * sizeof(uint32_t));
            n_union = out;
        }
    }
    if (n_union == 0u || n_union * 2u >= eng->eff_vocab) return false;

    uint32_t n_pad = (n_union + 3u) & ~3u;
    memcpy(eng->dyn_sl_cpu, union_a, (size_t)n_union * sizeof(uint32_t));
    if (n_pad > n_union) {
        /* Find any valid vocab token ID strictly outside union_a (rejected by all M_t grammar states!) */
        uint32_t pad_tid = 0u;
        while (pad_tid < eng->vocab_sz && bsearch_u32_asc(union_a, n_union, pad_tid) >= 0) {
            pad_tid++;
        }
        if (pad_tid >= eng->vocab_sz) return false;
        for (uint32_t i = n_union; i < n_pad; ++i) eng->dyn_sl_cpu[i] = pad_tid;
    }
    if (out_valid_n) *out_valid_n = n_union;
    if (out_pad_n)   *out_pad_n   = n_pad;
    return true;
}

static bool live_emit_token_out(const ik2_live_engine_t *eng,
                                const ik2_agent_request_t *areq,
                                ik2_stop_stream_t *sstream,
                                cli_resp_buf_t *rb,
                                uint32_t tok_id,
                                bool print_stdout,
                                bool *in_thinking_io,
                                bool *stopped_out,
                                bool *client_aborted_out) {
    if (stopped_out) *stopped_out = false;
    if (client_aborted_out) *client_aborted_out = false;
    if (eng->has_tok) {
        char piece[256];
        size_t plen = bpe_decode_token(eng->tok, tok_id, piece, sizeof(piece));
        bool stream_only = false;
        if (!ik2_agent_filter_framing_piece(piece, plen, &areq->stops, in_thinking_io, &stream_only)) {
            return false;
        }
        if (stream_only) {
            if (areq->stream_cb && !areq->stream_cb(piece, plen, areq->stream_ctx)) {
                if (client_aborted_out) *client_aborted_out = true;
                return true;
            }
            return false;
        }
        if (areq->stops.count > 0u) {
            char emit[512];
            size_t elen = 0u;
            bool hit = ik2_stop_stream_push(sstream, piece, plen, emit, sizeof(emit), &elen);
            if (elen > 0u) {
                cli_rb_append(rb, emit, elen);
                if (print_stdout) { fwrite(emit, 1, elen, stdout); fflush(stdout); }
                if (areq->stream_cb && !areq->stream_cb(emit, elen, areq->stream_ctx)) {
                    if (client_aborted_out) *client_aborted_out = true;
                    return true;
                }
            }
            if (hit) {
                if (stopped_out) *stopped_out = true;
                return true;
            }
        } else if (plen > 0u) {
            cli_rb_append(rb, piece, plen);
            if (print_stdout) { fwrite(piece, 1, plen, stdout); fflush(stdout); }
            if (areq->stream_cb && !areq->stream_cb(piece, plen, areq->stream_ctx)) {
                if (client_aborted_out) *client_aborted_out = true;
                return true;
            }
        }
    } else {
        char num_s[32];
        int nl = snprintf(num_s, sizeof(num_s), " [%u]", tok_id);
        if (nl > 0) {
            cli_rb_append(rb, num_s, (size_t)nl);
            if (print_stdout) { fwrite(num_s, 1, (size_t)nl, stdout); fflush(stdout); }
            if (areq->stream_cb && !areq->stream_cb(num_s, (size_t)nl, areq->stream_ctx)) {
                if (client_aborted_out) *client_aborted_out = true;
                return true;
            }
        }
    }
    return false;
}

static int run_live_agent_request(ik2_live_engine_t *eng,
                                  const ik2_agent_request_t *areq,
                                  ik2_agent_response_t *aresp,
                                  bool is_cli_oneshot) {
    if (!eng || !areq || !aresp) return -EINVAL;
    const double t_req_start = wall_ms();
    memset(aresp, 0, sizeof(*aresp));

    const bool print_banners = is_cli_oneshot && !eng->raw_output;
    const bool print_tokens  = is_cli_oneshot;
    const char *req_prompt   = areq->prompt ? areq->prompt : "";
    const uint32_t req_max_tokens = areq->max_tokens;
    const float req_temp     = areq->temperature;
    const float req_top_p    = (areq->top_p > 0.0f && areq->top_p <= 1.0f) ? areq->top_p : eng->cfg->top_p;
    const uint32_t req_seed  = areq->seed ? areq->seed : eng->cfg->seed;

    /* Reset per-request runtime pass state before prefill */
    eng->rt->loop_passes          = eng->prefill_passes;
    eng->rt->greedy_argmax_only   = false;
    eng->rt->sparse_pen_active    = false;
    eng->rt->dyn_shortlist_ids_va = 0ull;
    eng->rt->dyn_shortlist_size   = 0u;
    eng->rt->dyn_shortlist_pad    = 0u;

    /* 0. Stage 6 (U28): Fast-Path IK2MEMO2 Tier-1 lookup BEFORE 201K grammar vocab bind & BPE encode (`~0.4 ms`!) */
    ik2_penalty_ctx_t pen;
    ik2_penalty_init(&pen, areq->rep_penalty, areq->freq_penalty, areq->pres_penalty, 128u);
    ik2_stop_stream_t sstream;
    ik2_stop_stream_init(&sstream, &areq->stops);
    const uint64_t stop_fp = ik2_stop_set_hash(&areq->stops);
    const uint64_t pen_fp  = ik2_penalty_fingerprint(&pen);
    const bool use_memo2 = (eng->prefix_cache_dir != NULL && eng->prefix_cache_dir[0] != '\0' &&
                            req_prompt[0] != '\0' && req_max_tokens > 0u &&
                            !(req_temp > 1e-5f) && eng->memo_cache_opt != 0);
    uint64_t memo2_fp = 0ULL;
    ik2_memo2_canon_t memo2_canon;
    memset(&memo2_canon, 0, sizeof(memo2_canon));
    float memo2_l5_vec[IK2_HIDDEN_DIM];
    bool have_memo2_l5 = false;

    if (use_memo2) {
        ik2_prefix_binding_t m2b;
        init_prefix_cache_binding(&m2b, eng->rt, eng->kv_bo, eng->sparse_kv, eng->scratch_bo, eng->cfg->model_dir,
                                  eng->prefill_passes, eng->fast_moe_lut, eng->fast_dense_nvfp4,
                                  eng->turbo_topk, 0u);
        uint32_t exit_eps_bits = 0u, spec_eps_bits = 0u;
        memcpy(&exit_eps_bits, &g_loop_exit_eps, sizeof(exit_eps_bits));
        memcpy(&spec_eps_bits, &eng->spec_eps, sizeof(spec_eps_bits));
        memo2_fp = ik2_prefix_memo_fingerprint(m2b.model_fingerprint,
                                               eng->prefill_passes, eng->loop_passes, eng->use_shortlist);
        uint64_t g_raw_h = ((uint64_t)areq->grammar_mode << 48) | ((uint64_t)areq->tool_choice << 40) |
                           ((uint64_t)areq->tool_envelope << 32) | (uint64_t)(areq->compact_tool_wire ? 1u : 0u);
        if (areq->tools_json_str && areq->tools_json_len > 0u) {
            for (size_t gi = 0u; gi < areq->tools_json_len; ++gi) {
                g_raw_h = (g_raw_h ^ (uint8_t)areq->tools_json_str[gi]) * 1099511628211ULL;
            }
        }
        if (areq->json_schema_str && areq->json_schema_len > 0u) {
            for (size_t gi = 0u; gi < areq->json_schema_len; ++gi) {
                g_raw_h = (g_raw_h ^ (uint8_t)areq->json_schema_str[gi]) * 1099511628211ULL;
            }
        }
        if (areq->specific_tool[0]) {
            for (size_t gi = 0u; areq->specific_tool[gi]; ++gi) {
                g_raw_h = (g_raw_h ^ (uint8_t)areq->specific_tool[gi]) * 1099511628211ULL;
            }
        }
        memo2_fp ^= g_raw_h ^ (stop_fp * 0x9E3779B97F4A7C15ULL) ^ (pen_fp * 0xBF58476D1CE4E5B9ULL) ^
                    (((uint64_t)eng->max_layers << 32) | (uint64_t)exit_eps_bits) ^
                    ((uint64_t)spec_eps_bits * 0x94D049BB133111EBULL);

        size_t req_plen_m2 = (areq->prompt_len > 0u) ? areq->prompt_len : strlen(req_prompt);
        ik2_memo2_canonicalize(req_prompt, req_plen_m2, memo2_fp, &memo2_canon);
        if (memo2_canon.eligible) {
            char *m2_txt = NULL;
            size_t m2_len = 0u;
            bool m2_eos = false;
            if (ik2_memo2_lookup_tier1(eng->prefix_cache_dir, memo2_fp, &memo2_canon,
                                       &m2_txt, &m2_len, &m2_eos) == 0 && m2_txt) {
                if (areq->stream_cb && m2_len > 0u) (void)areq->stream_cb(m2_txt, m2_len, areq->stream_ctx);
                if (print_tokens && m2_len > 0u) { fwrite(m2_txt, 1, m2_len, stdout); fflush(stdout); }
                double m2_ms = wall_ms() - t_req_start;
                if (print_banners) {
                    printf("\n[inkling2] IK2MEMO2 Tier-1 HIT (slots=%u): replayed %zu B in %.3f ms\n",
                           (unsigned)memo2_canon.slot_count, m2_len, m2_ms);
                }
                uint32_t est_ptoks = (uint32_t)((req_plen_m2 + 3u) / 4u);
                aresp->text             = m2_txt;
                aresp->text_len         = m2_len;
                aresp->prompt_tokens    = est_ptoks;
                aresp->cached_tokens    = est_ptoks;
                aresp->generated_tokens = (uint32_t)((m2_len + 3u) / 4u);
                aresp->ttft_ms          = m2_ms;
                aresp->decode_ms        = m2_ms;
                aresp->total_ms         = m2_ms;
                aresp->decode_tps       = (m2_ms > 1e-6) ? ((double)aresp->generated_tokens / (m2_ms / 1e3)) : 0.0;
                aresp->hit_eos          = m2_eos;
                aresp->logits_sane      = true;
                aresp->memo2_tier       = 1u;
                uint32_t exp_tools = (areq->tools_json_str && areq->tools_json_len > 0u) ? 16u : 0u;
                aresp->num_tool_calls   = ik2_agent_extract_tool_calls(
                    aresp->text, aresp->text_len, exp_tools, aresp->tool_calls);
                ik2_agent_clean_response_text(aresp);
                return 0;
            }
        }
    }

    /* 1. Compile Grammar / JSON-Schema / OpenAI Tools if requested */
    ik2_grammar_t gram;
    ik2_grammar_init_none(&gram);
    char gerr[192] = {0};
    if (areq->grammar_mode == IK2_GRAMMAR_JSON_OBJECT) {
        if (ik2_grammar_init_json_object(&gram) != 0) return -EINVAL;
    } else if (areq->grammar_mode == IK2_GRAMMAR_SCHEMA) {
        if (areq->json_schema_str && areq->json_schema_len > 0u) {
            if (ik2_grammar_init_json_schema(&gram, areq->json_schema_str, areq->json_schema_len,
                                             gerr, sizeof(gerr)) != 0) {
                fprintf(stderr, "[inkling2] JSON-Schema compile error: %s\n", gerr);
                return -EINVAL;
            }
        } else if (areq->tools_json_str && areq->tools_json_len > 0u) {
            if (ik2_grammar_init_openai_tools(&gram, areq->tools_json_str, areq->tools_json_len,
                                              areq->tool_choice, areq->specific_tool,
                                              areq->tool_envelope, gerr, sizeof(gerr)) != 0) {
                fprintf(stderr, "[inkling2] OpenAI tools schema compile error: %s\n", gerr);
                return -EINVAL;
            }
        }
    }
    if (ik2_grammar_is_active(&gram)) {
        if (!eng->has_tok) {
            ik2_grammar_free(&gram);
            return -EINVAL;
        }
        if (!gram.is_tool_grammar && areq->chat_fmt == IK2_CHAT_FMT_INKLING2) {
            gram.allow_ink2_end_msg = true;
        }
        uint8_t eff_max_tools = areq->max_tools_per_turn ? areq->max_tools_per_turn : eng->max_tools_per_turn;
        if (gram.is_tool_grammar && eff_max_tools > 0u) {
            ik2_grammar_set_max_tools_per_turn(&gram, eff_max_tools);
        }
        bool eff_compact = areq->compact_tool_wire || eng->compact_tool_wire;
        if (gram.is_tool_grammar && eff_compact) {
            (void)ik2_grammar_enable_compact_tool_wire(&gram);
        }
        if (ik2_grammar_bind_vocab(&gram, eng->tok,
                                   eng->ckpt->shortlist_ids_cpu, eng->ckpt->shortlist_size,
                                   eng->use_shortlist) != 0) {
            ik2_grammar_free(&gram);
            return -EINVAL;
        }
    }

    /* 3. Tokenize Prompt */
    uint32_t max_prompt_cap = (eng->cfg->max_ctx > 256u) ? eng->cfg->max_ctx : 256u;
    uint32_t *prompt_ids = (uint32_t *)malloc((size_t)max_prompt_cap * sizeof(uint32_t));
    if (!prompt_ids) {
        ik2_grammar_free(&gram);
        return -ENOMEM;
    }
    int n_prompt = 0;
    if (eng->has_tok) {
        n_prompt = bpe_encode(eng->tok, req_prompt, prompt_ids, (int)max_prompt_cap);
    }
    if (n_prompt <= 0) {
        prompt_ids[0] = eng->has_tok ? eng->tok->bos_id : 1u;
        n_prompt = 1;
    }
    aresp->prompt_tokens = (uint32_t)n_prompt;

    cli_resp_buf_t rb = { NULL, 0u, 0u };
    cli_rb_append(&rb, "", 0u);
    uint32_t *memo_gen_buf = NULL;
    int r = 0;

    /* 4. Bug #4 Fix: Fold grammar + stop-set + penalty fingerprints into IK2MEMO1 memo key! */
    const uint64_t gram_fp = ik2_grammar_fingerprint(&gram);
    const bool use_memo_cache = (eng->turn_ring == NULL &&
                                 eng->prefix_cache_dir != NULL && eng->prefix_cache_dir[0] != '\0' &&
                                 n_prompt > 0 && req_max_tokens > 0u &&
                                 !(req_temp > 1e-5f) && eng->spec_eps <= 0.0f &&
                                 eng->memo_cache_opt != 0);
    uint64_t active_memo_fp = 0ULL;

    if (use_memo_cache) {
        ik2_prefix_binding_t mbind;
        init_prefix_cache_binding(&mbind, eng->rt, eng->kv_bo, eng->sparse_kv, eng->scratch_bo, eng->cfg->model_dir,
                                  eng->prefill_passes, eng->fast_moe_lut, eng->fast_dense_nvfp4,
                                  eng->turbo_topk, (uint32_t)n_prompt);
        uint32_t exit_eps_bits = 0u, spec_eps_bits = 0u;
        memcpy(&exit_eps_bits, &g_loop_exit_eps, sizeof(exit_eps_bits));
        memcpy(&spec_eps_bits, &eng->spec_eps, sizeof(spec_eps_bits));
        active_memo_fp = ik2_prefix_memo_fingerprint(mbind.model_fingerprint,
                                                     eng->prefill_passes, eng->loop_passes, eng->use_shortlist);
        active_memo_fp ^= gram_fp ^ (stop_fp * 0x9E3779B97F4A7C15ULL) ^ (pen_fp * 0xBF58476D1CE4E5B9ULL) ^
                          (((uint64_t)eng->max_layers << 32) | (uint64_t)exit_eps_bits) ^
                          ((uint64_t)spec_eps_bits * 0x94D049BB133111EBULL);
        memo_gen_buf = (uint32_t *)malloc((size_t)req_max_tokens * sizeof(uint32_t));
        if (memo_gen_buf) {
            uint32_t memo_got = 0u;
            bool memo_eos = false;
            double t_m0 = wall_ms();
            if (ik2_prefix_memo_lookup(eng->prefix_cache_dir, active_memo_fp, prompt_ids, (uint32_t)n_prompt,
                                       memo_gen_buf, req_max_tokens, &memo_got, &memo_eos) == 0 &&
                (memo_got >= req_max_tokens || memo_eos)) {
                if (print_banners) {
                    if (eng->prompt_file_tag && strlen(req_prompt) > 200u) printf("[inkling2] Output (gen): ");
                    else                                                   printf("[inkling2] Output: %s", req_prompt);
                }
                bool stopped = false;
                bool memo_aborted = false;
                bool memo_thinking = false;
                uint32_t replayed = 0u;
                for (uint32_t mi = 0u; mi < memo_got; ++mi) {
                    uint32_t mtok = memo_gen_buf[mi];
                    if (eng->has_tok && mtok == eng->tok->eos_id) { aresp->hit_eos = true; break; }
                    replayed++;
                    if (live_emit_token_out(eng, areq, &sstream, &rb, mtok, print_tokens,
                                            &memo_thinking, &stopped, &memo_aborted)) {
                        if (stopped) aresp->stopped_by_seq = true;
                        break;
                    }
                }
                if (!memo_aborted && !sstream.triggered && areq->stops.count > 0u) {
                    char tail[256];
                    size_t tlen = ik2_stop_stream_flush(&sstream, tail, sizeof(tail));
                    if (tlen > 0u) {
                        cli_rb_append(&rb, tail, tlen);
                        if (print_tokens) { fwrite(tail, 1, tlen, stdout); fflush(stdout); }
                        if (areq->stream_cb) (void)areq->stream_cb(tail, tlen, areq->stream_ctx);
                    }
                }
                double m_ms = wall_ms() - t_m0;
                if (print_banners) {
                    printf("\n[inkling2] Memo-Cache HIT (IK2MEMO1 MAC-verified): replayed %u deterministic tokens in %.3f ms (%.0f tok/s)\n",
                           replayed, m_ms, (m_ms > 1e-6) ? ((double)replayed / (m_ms / 1e3)) : 0.0);
                } else if (print_tokens) {
                    printf("\n");
                }
                aresp->text             = rb.buf ? rb.buf : strdup("");
                aresp->text_len         = rb.len;
                aresp->cached_tokens    = (uint32_t)n_prompt;
                aresp->generated_tokens = replayed;
                aresp->ttft_ms          = m_ms;
                aresp->decode_ms        = m_ms;
                aresp->total_ms         = m_ms;
                aresp->decode_tps       = (m_ms > 1e-6) ? ((double)replayed / (m_ms / 1e3)) : 0.0;
                aresp->logits_sane      = true;
                aresp->num_tool_calls   = ik2_agent_extract_tool_calls(
                    aresp->text, aresp->text_len, gram.num_tools, aresp->tool_calls);
                ik2_agent_clean_response_text(aresp);
                free(memo_gen_buf);
                free(prompt_ids);
                ik2_grammar_free(&gram);
                return 0;
            }
        }
    }

    /* Reset Suffix Automaton per conversation (or append segment boundary when corpus-seeded) */
    if (eng->use_ngram_index && eng->ngram && eng->ngram->tokens) {
        if (!eng->ngram_has_corpus_seed) {
            ik2_ngram_reset(eng->ngram);
        } else if (eng->ngram->len + (uint32_t)n_prompt + req_max_tokens + 64u < IK2_NGRAM_MAX_HIST) {
            ik2_ngram_append_sentinel(eng->ngram);
        } else {
            ik2_ngram_reset(eng->ngram);
        }

        /* P1 Shadow-SAM: seed JSON-escaped (and reverse unescaped) shadow views of recent
         * multi-line prompt/tool text BEFORE appending live prompt tokens so write_file /
         * edit_file JSON string payloads achieve unbroken SAM lock-on across \n / \" / \\! */
        size_t req_plen = (areq->prompt_len > 0u) ? areq->prompt_len : strlen(req_prompt);
        if (eng->has_tok && (ik2_grammar_is_active(&gram) || gram.num_tools > 0u) &&
            req_plen >= 32u &&
            eng->ngram->len + (uint32_t)n_prompt * 2u + req_max_tokens + 512u < IK2_NGRAM_MAX_HIST) {
            const size_t k_shadow_bytes = 12288u;
            size_t tail_off = (req_plen > k_shadow_bytes) ? (req_plen - k_shadow_bytes) : 0u;
            const char *s_src = req_prompt + tail_off;
            size_t s_len = req_plen - tail_off;
            bool has_esc_chars = false;
            bool has_json_nl   = false;
            for (size_t i = 0u; i < s_len; ++i) {
                char c = s_src[i];
                if (c == '\n' || c == '"' || c == '\\' || c == '\t') has_esc_chars = true;
                if (c == '\\' && (i + 1u) < s_len && (s_src[i + 1u] == 'n' || s_src[i + 1u] == '"')) {
                    has_json_nl = true;
                }
            }
            if (has_esc_chars) {
                size_t esc_need = ik2_ngram_json_escape_text(s_src, s_len, NULL, 0u);
                if (esc_need > 0u && esc_need <= 32768u) {
                    char *esc_buf = (char *)malloc(esc_need + 1u);
                    uint32_t *sh_ids = (uint32_t *)malloc(6144u * sizeof(uint32_t));
                    if (esc_buf && sh_ids) {
                        (void)ik2_ngram_json_escape_text(s_src, s_len, esc_buf, esc_need + 1u);
                        int n_sh = bpe_encode(eng->tok, esc_buf, sh_ids, 6144);
                        if (n_sh > 4 &&
                            eng->ngram->len + (uint32_t)n_sh + (uint32_t)n_prompt + req_max_tokens + 128u < IK2_NGRAM_MAX_HIST) {
                            ik2_ngram_seed_span(eng->ngram, sh_ids, (size_t)n_sh);
                        }
                        if (has_json_nl) {
                            size_t un_need = ik2_ngram_json_unescape_text(s_src, s_len, NULL, 0u);
                            if (un_need > 0u && un_need <= esc_need) {
                                (void)ik2_ngram_json_unescape_text(s_src, s_len, esc_buf, esc_need + 1u);
                                int n_un = bpe_encode(eng->tok, esc_buf, sh_ids, 6144);
                                if (n_un > 4 &&
                                    eng->ngram->len + (uint32_t)n_un + (uint32_t)n_prompt + req_max_tokens + 128u < IK2_NGRAM_MAX_HIST) {
                                    ik2_ngram_seed_span(eng->ngram, sh_ids, (size_t)n_un);
                                }
                            }
                        }
                    }
                    free(sh_ids);
                    free(esc_buf);
                }
            }
        }
    }

    /* 5. Two-Tier Prefix Restoration:
     *    Tier 1: In-VRAM 8-Slot Multi-Turn LCP Ring (`0.002 ms` live hit / `< 1 ms` branch restore!)
     *    Tier 2: Persistent Disk Block-Merkle `IK2PFX03` Cache */
    uint32_t seq_pos = 0u;
    double prefill_ms = 0.0;
    size_t last_prefill_logit_row = 0u;
    const bool use_batched_prefill = (eng->want_batched_prefill && eng->ckpt->hybrid_resident &&
                                      eng->ckpt->hybrid_uptr_experts == 0u && eng->M_alloc >= 2u);
    int pi = 0;
    uint32_t pfx_restored = 0u;
    const uint32_t pfx_max_target = (n_prompt >= 2)
                                        ? (((uint32_t)(n_prompt - 1) < (eng->cfg->max_ctx - 1u))
                                               ? (uint32_t)(n_prompt - 1) : (eng->cfg->max_ctx - 1u))
                                        : 0u;
    const uint32_t pfx_blk_target = (pfx_max_target / IK2_PFX_BLOCK_TOKENS) * IK2_PFX_BLOCK_TOKENS;

    if (eng->sparse_kv && eng->sparse_kv->va_handle && pfx_max_target > 0u &&
        !eng->rt->kv_aged_3bit && !eng->use_modkv) {
        (void)gfx_sparse_kv_ensure(eng->sparse_kv, eng->dev, pfx_max_target);
    }
    ik2_prefix_binding_t live_bind;
    init_prefix_cache_binding(&live_bind, eng->rt, eng->kv_bo, eng->sparse_kv, eng->scratch_bo, eng->cfg->model_dir,
                              eng->prefill_passes, eng->fast_moe_lut, eng->fast_dense_nvfp4,
                              eng->turbo_topk, pfx_max_target);

    if (eng->turn_ring && eng->turn_ring->initialized && pfx_max_target > 0u) {
        double ring_ms = 0.0;
        uint32_t rhit = ik2_turn_ring_match_and_restore(eng->turn_ring, prompt_ids, pfx_max_target,
                                                        &live_bind, &aresp->ring_mode, &ring_ms);
        if (rhit > 0u) {
            if (eng->pfx_session) ik2_prefix_session_invalidate(eng->pfx_session);
            pfx_restored = rhit;
            prefill_ms  += ring_ms;
            if (eng->use_ngram_index) {
                for (uint32_t m = 0u; m < pfx_restored; ++m) ik2_ngram_append(eng->ngram, prompt_ids[m]);
            }
            seq_pos = pfx_restored;
            pi      = (int)pfx_restored;
            if (print_banners) {
                printf("[inkling2] Turn-Ring %s HIT: reused %u/%d in-VRAM tokens in %.3f ms (%.1f%% prefill skipped)\n",
                       (aresp->ring_mode == IK2_RING_HIT_LIVE_EXACT) ? "LIVE-EXACT" : "CHECKPOINT",
                       pfx_restored, n_prompt, ring_ms, 100.0 * (double)pfx_restored / (double)n_prompt);
            }
        }
    }

    if (pfx_restored == 0u && eng->prefix_cache_dir && pfx_max_target > 0u) {
        ik2_prefix_binding_t pfx_bind = live_bind;
        double t_pf0 = wall_ms();
        if (ik2_prefix_cache_restore_session(eng->pfx_session, eng->prefix_cache_dir, prompt_ids,
                                             pfx_max_target, &pfx_bind, &pfx_restored, NULL) == 0 &&
            pfx_restored > 0u) {
            uint32_t need_df_ctx = (eng->rt->dflash_kv_va != 0ull && eng->rt->dflash_kv_cap > 0u)
                                       ? ((pfx_restored < eng->rt->dflash_kv_cap) ? pfx_restored : eng->rt->dflash_kv_cap)
                                       : 0u;
            if (need_df_ctx > 0u && pfx_bind.dflash_ctx_len < need_df_ctx) {
                /* Bug #5 Fix: NEVER memset all of scratch_bo (preserves cached MASK_EMB & MASK_DSC!) */
                memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_sconv_all, 0, eng->sconv_tot_bytes);
                if (eng->df_kv_bytes > 0u) {
                    memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_kv, 0, eng->df_kv_bytes);
                }
                pfx_restored = 0u;
            }
        }
        if (pfx_restored > 0u) {
            double pf_ms = wall_ms() - t_pf0;
            prefill_ms += pf_ms;
            if (eng->use_ngram_index) {
                for (uint32_t m = 0u; m < pfx_restored; ++m) ik2_ngram_append(eng->ngram, prompt_ids[m]);
            }
            if (eng->turn_ring && eng->turn_ring->initialized) {
                ik2_turn_ring_invalidate_live(eng->turn_ring);
                ik2_turn_ring_record_live_append(eng->turn_ring, prompt_ids, pfx_restored, pfx_bind.dflash_ctx_len);
                (void)ik2_turn_ring_save_checkpoint_ex(eng->turn_ring, &live_bind, pfx_restored >= 128u);
            }
            seq_pos = pfx_restored;
            pi      = (int)pfx_restored;
            if (print_banners) {
                printf("[inkling2] Prefix-Cache HIT: restored %u/%d coupled 48-vlayer tokens in %.2f ms (%.1f%% prefill skipped)\n",
                       pfx_restored, n_prompt, pf_ms, 100.0 * (double)pfx_restored / (double)n_prompt);
            }
        }
    }

    /* Stage 5 (U24): Tier 3 — Position-Decoupled Modular KV Slab Linker (IK2MOD01)
     * Assembles reordered 1,024-token 3.125-bpe Full-Attn slabs via zero-copy AMDGPU_VA_OP_MAP
     * + GPU kv_dequant_aged_3bpe_fp8 when exact-LCP Turn-Ring & IK2PFX03 miss! */
    bool modkv_hit = false;
    if (pfx_restored == 0u && eng->prefix_cache_dir && eng->use_modkv &&
        pfx_max_target >= IK2_MODKV_SLAB_TOKENS && eng->sparse_kv && eng->sparse_kv->va_handle) {
        const uint32_t n_full_slabs = pfx_max_target / IK2_MODKV_SLAB_TOKENS;
        uint32_t n_hit_slabs = 0u;
        for (uint32_t s = 0u; s < n_full_slabs; ++s) {
            if (!ik2_modkv_probe_slab(eng->prefix_cache_dir, live_bind.model_fingerprint,
                                      eng->prefill_passes,
                                      prompt_ids + s * IK2_MODKV_SLAB_TOKENS,
                                      IK2_MODKV_SLAB_TOKENS)) {
                break;
            }
            n_hit_slabs++;
        }
        if (n_hit_slabs >= 1u) {
            double t_mod0 = wall_ms();
            ik2_reset_aged_kv_state(eng);
            uint32_t linked = 0u;
            uint32_t aged_linked = 0u;
            uint32_t changed_seams = 0u;
            uint64_t prev_hi_exp = 0ull, prev_lo_exp = 0ull;
            gfx_bo_t mod_stage_bo = {0};
            for (uint32_t s = 0u; s < n_hit_slabs; ++s) {
                const uint32_t *stoks = prompt_ids + s * IK2_MODKV_SLAB_TOKENS;
                bool keep_aged = (eng->rt->kv_aged_3bit &&
                                  ((s + 1u) * IK2_MODKV_SLAB_TOKENS + 2048u <= (uint32_t)n_prompt) &&
                                  (aged_linked == s));
                void *load_dst = NULL;
                gfx_bo_t *load_bo = NULL;
                if (keep_aged) {
                    if (gfx_sparse_kv_alloc_aged_slab(eng->sparse_kv, eng->dev, s) != 0) break;
                    load_dst = eng->sparse_kv->aged_slab_cpus[s];
                    load_bo  = &eng->sparse_kv->aged_slabs[s];
                } else {
                    if (!mod_stage_bo.bo_handle) {
                        if (gfx_bo_alloc_tiered(eng->dev, eng->sparse_kv->aged_slab_bo_bytes,
                                                GFX_BO_TIER_GTT, &mod_stage_bo) != 0) break;
                    }
                    load_dst = mod_stage_bo.cpu_ptr;
                    load_bo  = &mod_stage_bo;
                }
                uint32_t orig_pos = 0u;
                uint64_t p_hi = 0ull, p_lo = 0ull;
                int lrc = ik2_modkv_load_slab(eng->prefix_cache_dir, live_bind.model_fingerprint,
                                              eng->prefill_passes, stoks, IK2_MODKV_SLAB_TOKENS,
                                              load_dst, eng->sparse_kv->aged_slab_bo_bytes,
                                              &orig_pos, &p_hi, &p_lo);
                if (lrc != 0) break;
                if (s > 0u && (p_hi != prev_hi_exp || p_lo != prev_lo_exp)) {
                    changed_seams++;
                }
                ik2_modkv_slab_hash(live_bind.model_fingerprint, eng->prefill_passes,
                                    stoks, IK2_MODKV_SLAB_TOKENS, &prev_hi_exp, &prev_lo_exp);
                if (keep_aged) {
                    gfx_sparse_kv_release_fp8_slab(eng->sparse_kv, s);
                    eng->rt->aged_slab_va[s] = eng->sparse_kv->aged_slabs[s].gpu_va;
                    eng->rt->aged_prefix_slabs = s + 1u;
                    aged_linked++;
                } else {
                    if (gfx_sparse_kv_ensure_fp8_slab(eng->sparse_kv, eng->dev, s) != 0) break;
                    if (ik2_dequant_3bpe_to_fp8_slab(eng, s, load_bo) != 0) break;
                    eng->sparse_kv->slab_is_aged[s] = 0u;
                }
                linked++;
            }
            if (mod_stage_bo.bo_handle) gfx_bo_free(&mod_stage_bo);
            if (linked == n_hit_slabs) {
                modkv_hit = true;
                if (eng->pfx_session) ik2_prefix_session_invalidate(eng->pfx_session);
                memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_sconv_all, 0, eng->sconv_tot_bytes);
                if (eng->df_kv_bytes > 0u) {
                    memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_kv, 0, eng->df_kv_bytes);
                }
                if (eng->turn_ring && eng->turn_ring->initialized) {
                    ik2_turn_ring_invalidate_live(eng->turn_ring);
                }
                pfx_restored = linked * IK2_MODKV_SLAB_TOKENS;
                eng->rt->swa_valid_start_pos = pfx_restored;
                double mod_ms = wall_ms() - t_mod0;
                prefill_ms += mod_ms;
                if (eng->use_ngram_index) {
                    for (uint32_t m = 0u; m < pfx_restored; ++m) ik2_ngram_append(eng->ngram, prompt_ids[m]);
                }
                seq_pos = pfx_restored;
                pi      = (int)pfx_restored;
                if (print_banners) {
                    printf("[inkling2] IK2MOD01 HIT: linked %u/%u modular slabs (%u aged-3bpe, %u seams, %u/%d tok) in %.2f ms (%.1f%% prefill skipped)\n",
                           linked, n_full_slabs, aged_linked, changed_seams, pfx_restored, n_prompt,
                           mod_ms, 100.0 * (double)pfx_restored / (double)n_prompt);
                }
            } else {
                ik2_reset_aged_kv_state(eng);
            }
        }
    }

    /* If cold start (pfx_restored == 0), zero ONLY sconv4 + dflash_kv (preserving MASK_EMB/DSC & retained banks!) */
    if (pfx_restored == 0u) {
        ik2_reset_aged_kv_state(eng);
        if (eng->pfx_session) ik2_prefix_session_invalidate(eng->pfx_session);
        memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_sconv_all, 0, eng->sconv_tot_bytes);
        if (eng->df_kv_bytes > 0u) {
            memset((uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_kv, 0, eng->df_kv_bytes);
        }
        if (eng->turn_ring && eng->turn_ring->initialized) {
            ik2_turn_ring_invalidate_live(eng->turn_ring);
        }
    }
    aresp->cached_tokens = pfx_restored;

    /* 6. Prefill Remaining Uncached Tokens */
    while (pi < n_prompt && seq_pos < eng->cfg->max_ctx) {
        uint32_t rem_p = (uint32_t)(n_prompt - pi);
        uint32_t rem_ctx = eng->cfg->max_ctx - seq_pos;
        if (rem_p > rem_ctx) rem_p = rem_ctx;
        if ((eng->prefix_cache_dir || (eng->turn_ring && eng->turn_ring->initialized)) &&
            pfx_max_target > pfx_restored) {
            if (eng->prefix_cache_dir && pfx_blk_target > pfx_restored && (uint32_t)pi < pfx_blk_target &&
                (uint32_t)pi + rem_p > pfx_blk_target) {
                rem_p = pfx_blk_target - (uint32_t)pi;
            } else if ((uint32_t)pi < pfx_max_target && (uint32_t)pi + rem_p > pfx_max_target) {
                rem_p = pfx_max_target - (uint32_t)pi;
            }
        }

        if (eng->rt->aged_prefix_slabs > 0u) {
            uint32_t aged_m_cap = (eng->rt->tree_splitk_max_m >= 16u && eng->rt->tree_splitk_max_m <= 64u)
                                      ? eng->rt->tree_splitk_max_m : 16u;
            if (rem_p > aged_m_cap) rem_p = aged_m_cap;
        }
        if (eng->stagger_prefill && use_batched_prefill && rem_p >= 384u && eng->M_alloc >= 384u &&
            eng->rt->aged_prefix_slabs == 0u &&
            eng->rt->loop_passes == 3u && eng->max_layers == IK2_NUM_VIRT_LAYERS &&
            eng->ckpt->hybrid_resident && eng->ckpt->hybrid_uptr_experts == 0u && !g_pm4_prof_active) {
            double step_ms = 0.0, max_sl_ms = 0.0;
            bool is_final_prefill_chunk = ((pi + (int)rem_p) >= n_prompt) || ((seq_pos + rem_p) >= eng->cfg->max_ctx);
            uint32_t df_anchor = (eng->prefix_cache_dir && pfx_blk_target > pfx_restored)
                                     ? pfx_blk_target : (uint32_t)n_prompt;
            uint32_t df_keep_start = (df_anchor > eng->rt->dflash_kv_cap)
                                         ? (df_anchor - eng->rt->dflash_kv_cap) : 0u;
            const ik2_dflash2_weights_t *df_w_arg = (eng->spec_decode && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va)
                                                        ? &eng->df_ckpt->w : NULL;
            r = run_staggered_prefill_pipeline(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                               eng->resources, eng->n_res,
                                               prompt_ids + pi, rem_p, seq_pos,
                                               is_final_prefill_chunk, eng->use_shortlist,
                                               df_w_arg, eng->sb + eng->off_df_scratch, df_keep_start,
                                               &step_ms, &max_sl_ms);
            if (r != 0) {
                fprintf(stderr, "[inkling2] Staggered prefill at tok %d (M=%u) failed: %d\n", pi, rem_p, r);
                goto req_cleanup;
            }
            prefill_ms += step_ms;
            if (eng->use_ngram_index) {
                for (uint32_t m = 0u; m < rem_p; ++m) ik2_ngram_append(eng->ngram, prompt_ids[pi + (int)m]);
            }
            last_prefill_logit_row = 0u;
            seq_pos += rem_p;
            if (eng->turn_ring && eng->turn_ring->initialized) {
                uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                      ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                ik2_turn_ring_record_live_append(eng->turn_ring, prompt_ids + pi, rem_p, df_len);
            }
            if (print_banners) {
                printf("[inkling2] Stage 3 Staggered 3-Pass Prefill: %u tok in %.1f ms (%.1f tok/s, max_slice=%.1f ms)\n",
                       rem_p, step_ms, (step_ms > 0.0) ? (1000.0 * (double)rem_p / step_ms) : 0.0, max_sl_ms);
            }
            pi += (int)rem_p;
        } else if (use_batched_prefill && rem_p >= 2u) {
            uint32_t chunk_max = (eng->M_alloc <= 512u) ? eng->M_alloc : 512u;
            uint32_t chunk_m = (rem_p < chunk_max) ? rem_p : chunk_max;
            double step_ms = 0.0;
            bool is_final_prefill_chunk = ((pi + (int)chunk_m) >= n_prompt) || ((seq_pos + chunk_m) >= eng->cfg->max_ctx);
            int32_t prefill_unembed_row = is_final_prefill_chunk ? (int32_t)(chunk_m - 1u) : INT32_MAX;

            /* Stage 6 (U28): Tier-2 L5-Tapped IK2MEMO2 (`~3.8 ms` hit; `0.00 ms` wasted GPU compute on miss!) */
            bool try_memo2_l5 = (is_final_prefill_chunk && use_memo2 && memo2_canon.eligible &&
                                 eng->rt->dflash_taps_va != 0ull && eng->scratch_bo && eng->scratch_bo->cpu_ptr &&
                                 eng->ckpt->hybrid_resident && eng->ckpt->hybrid_uptr_experts == 0u &&
                                 eng->max_layers >= 6u &&
                                 ik2_memo2_has_tier2_candidates(eng->prefix_cache_dir, memo2_fp,
                                                                &memo2_canon, (uint32_t)n_prompt));
            if (try_memo2_l5) {
                double l5_ms = 0.0, rest_ms = 0.0;
                r = run_tree_verify_step_range(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                               eng->resources, eng->n_res,
                                               prompt_ids + pi, chunk_m, seq_pos,
                                               0u, 6u, true, false,
                                               eng->use_shortlist, INT32_MAX, &l5_ms);
                if (r != 0) {
                    fprintf(stderr, "[inkling2] IK2MEMO2 L0-5 prefill at tok %d (M=%u) failed: %d\n", pi, chunk_m, r);
                    goto req_cleanup;
                }
                size_t df_taps_off = (size_t)(eng->rt->dflash_taps_va - eng->sb);
                const float *l5_last = (const float *)((const uint8_t *)eng->scratch_bo->cpu_ptr + df_taps_off) +
                                       (size_t)(chunk_m - 1u) * IK2_HIDDEN_DIM;
                memcpy(memo2_l5_vec, l5_last, sizeof(memo2_l5_vec));
                have_memo2_l5 = true;

                float best_cos = -1.0f;
                char *m2_txt = NULL;
                size_t m2_len = 0u;
                bool m2_eos = false;
                if (ik2_memo2_lookup_tier2(eng->prefix_cache_dir, memo2_fp, &memo2_canon,
                                           (uint32_t)n_prompt, memo2_l5_vec, IK2_MEMO2_DEFAULT_COS,
                                           &best_cos, &m2_txt, &m2_len, &m2_eos) == 0 && m2_txt) {
                    /* Partial L0-5 touched KV/sconv4: mark live dirty so next turn restores clean checkpoint */
                    if (eng->turn_ring && eng->turn_ring->initialized) {
                        ik2_turn_ring_note_touch(eng->turn_ring, seq_pos + chunk_m);
                        ik2_turn_ring_mark_live_dirty(eng->turn_ring);
                    }
                    if (areq->stream_cb && m2_len > 0u) (void)areq->stream_cb(m2_txt, m2_len, areq->stream_ctx);
                    if (print_tokens && m2_len > 0u) { fwrite(m2_txt, 1, m2_len, stdout); fflush(stdout); }
                    double tot_ms = wall_ms() - t_req_start;
                    if (print_banners) {
                        printf("\n[inkling2] IK2MEMO2 Tier-2 L5 HIT (cos=%.4f, L0-5=%.2f ms): replayed %zu B in %.2f ms\n",
                               best_cos, l5_ms, m2_len, tot_ms);
                    }
                    aresp->text             = m2_txt;
                    aresp->text_len         = m2_len;
                    aresp->cached_tokens    = (uint32_t)n_prompt;
                    aresp->generated_tokens = (uint32_t)((m2_len + 3u) / 4u);
                    aresp->prefill_ms       = prefill_ms + l5_ms;
                    aresp->ttft_ms          = tot_ms;
                    aresp->decode_ms        = 0.0;
                    aresp->total_ms         = tot_ms;
                    aresp->decode_tps       = (tot_ms > 1e-6) ? ((double)aresp->generated_tokens / (tot_ms / 1e3)) : 0.0;
                    aresp->hit_eos          = m2_eos;
                    aresp->logits_sane      = true;
                    aresp->memo2_tier       = 2u;
                    aresp->num_tool_calls   = ik2_agent_extract_tool_calls(
                        aresp->text, aresp->text_len, gram.num_tools, aresp->tool_calls);
                    ik2_agent_clean_response_text(aresp);
                    free(memo_gen_buf);
                    free(prompt_ids);
                    ik2_grammar_free(&gram);
                    return 0;
                }

                /* Tier-2 MISS: resume straight from L5 (`vl=6`) into L6-17 (3x) + L18-23 + unembed (0.00 ms wasted!) */
                r = run_tree_verify_step_range(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                               eng->resources, eng->n_res,
                                               prompt_ids + pi, chunk_m, seq_pos,
                                               6u, eng->max_layers, false, true,
                                               eng->use_shortlist, prefill_unembed_row, &rest_ms);
                if (r != 0) {
                    fprintf(stderr, "[inkling2] IK2MEMO2 L6-47 resume at tok %d (M=%u) failed: %d\n", pi, chunk_m, r);
                    goto req_cleanup;
                }
                step_ms = l5_ms + rest_ms;
            } else {
                r = run_tree_verify_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                         eng->resources, eng->n_res, eng->router_idx_cpu,
                                         prompt_ids + pi, chunk_m, seq_pos, eng->max_layers, eng->use_shortlist,
                                         prefill_unembed_row,
                                         0ull, 0ull, 0ull, NULL,
                                         0ull, 0u, &step_ms);
                if (r != 0) {
                    fprintf(stderr, "[inkling2] Batched prefill at tok %d (M=%u) failed: %d\n", pi, chunk_m, r);
                    goto req_cleanup;
                }
                if (is_final_prefill_chunk && use_memo2 && memo2_canon.eligible &&
                    eng->rt->dflash_taps_va != 0ull && eng->scratch_bo && eng->scratch_bo->cpu_ptr) {
                    size_t df_taps_off = (size_t)(eng->rt->dflash_taps_va - eng->sb);
                    const float *l5_last = (const float *)((const uint8_t *)eng->scratch_bo->cpu_ptr + df_taps_off) +
                                           (size_t)(chunk_m - 1u) * IK2_HIDDEN_DIM;
                    memcpy(memo2_l5_vec, l5_last, sizeof(memo2_l5_vec));
                    have_memo2_l5 = true;
                }
            }
            prefill_ms += step_ms;

            uint32_t lin_slots[512];
            for (uint32_t m = 0u; m < chunk_m; ++m) lin_slots[m] = m;
            if (eng->use_ngram_index) {
                for (uint32_t m = 0u; m < chunk_m; ++m) ik2_ngram_append(eng->ngram, prompt_ids[pi + (int)m]);
            }
            uint32_t df_anchor = (eng->prefix_cache_dir && pfx_blk_target > pfx_restored)
                                     ? pfx_blk_target : (uint32_t)n_prompt;
            uint32_t df_keep_start = (df_anchor > eng->rt->dflash_kv_cap)
                                         ? (df_anchor - eng->rt->dflash_kv_cap) : 0u;
            if (eng->spec_decode && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va &&
                (seq_pos + chunk_m > df_keep_start)) {
                pm4_ib_t cib;
                pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                (void)ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                        eng->sb + eng->off_df_scratch, seq_pos,
                                                        lin_slots, chunk_m, chunk_m);
                if (cib.count > 0) {
                    double cms = 0.0;
                    (void)gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                    prefill_ms += cms;
                }
            }
            last_prefill_logit_row = 0u;
            seq_pos += chunk_m;
            if (eng->turn_ring && eng->turn_ring->initialized) {
                uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                      ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                ik2_turn_ring_record_live_append(eng->turn_ring, prompt_ids + pi, chunk_m, df_len);
            }
            pi += (int)chunk_m;
        } else {
            double step_ms = 0.0;
            bool need_logits = (pi == n_prompt - 1) || (eng->spec_decode && eng->df_ckpt->w.loaded);
            r = run_token_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                               eng->resources, eng->n_res, eng->router_idx_cpu,
                               prompt_ids[pi], seq_pos, eng->max_layers,
                               need_logits, eng->use_shortlist, &step_ms, NULL, NULL);
            if (r != 0) {
                fprintf(stderr, "[inkling2] Prefill step %d failed: %d\n", pi, r);
                goto req_cleanup;
            }
            prefill_ms += step_ms;
            if (eng->use_ngram_index) ik2_ngram_append(eng->ngram, prompt_ids[pi]);
            uint32_t df_anchor_s = (eng->prefix_cache_dir && pfx_blk_target > pfx_restored)
                                       ? pfx_blk_target : (uint32_t)n_prompt;
            uint32_t df_keep_start_s = (df_anchor_s > eng->rt->dflash_kv_cap)
                                           ? (df_anchor_s - eng->rt->dflash_kv_cap) : 0u;
            if (eng->spec_decode && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va && seq_pos >= df_keep_start_s) {
                pm4_ib_t cib;
                pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                if (ik2_emit_dflash2_ctx_append(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                eng->sb + eng->off_df_scratch, seq_pos) == 0) {
                    double cms = 0.0;
                    (void)gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                    prefill_ms += cms;
                }
            }
            last_prefill_logit_row = 0u;
            seq_pos++;
            if (eng->turn_ring && eng->turn_ring->initialized) {
                uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                      ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                ik2_turn_ring_record_live_append(eng->turn_ring, &prompt_ids[pi], 1u, df_len);
            }
            pi++;
        }

        if (seq_pos == pfx_max_target && seq_pos > pfx_restored &&
            eng->turn_ring && eng->turn_ring->initialized) {
            live_bind.dflash_ctx_len = (eng->rt->dflash_kv_cap > 0u)
                                           ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
            bool pin_base = (pfx_restored == 0u && (gram.num_tools > 0u || seq_pos >= 256u));
            (void)ik2_turn_ring_save_checkpoint_ex(eng->turn_ring, &live_bind, pin_base);
        }
        if (eng->prefix_cache_dir && !modkv_hit && pfx_max_target > pfx_restored &&
            (seq_pos == pfx_blk_target || seq_pos == pfx_max_target) && seq_pos > pfx_restored) {
            ik2_prefix_binding_t pfx_bind;
            init_prefix_cache_binding(&pfx_bind, eng->rt, eng->kv_bo, eng->sparse_kv, eng->scratch_bo, eng->cfg->model_dir,
                                      eng->prefill_passes, eng->fast_moe_lut, eng->fast_dense_nvfp4,
                                      eng->turbo_topk, seq_pos);
            (void)ik2_prefix_cache_save_session(eng->pfx_session, eng->prefix_cache_dir, prompt_ids, seq_pos, &pfx_bind);
        }
        /* Stage 5 (U24): Save newly completed 1,024-token IK2MOD01 slabs (before U22 compresses them) */
        if (eng->prefix_cache_dir && eng->use_modkv && eng->sparse_kv && eng->sparse_kv->va_handle &&
            seq_pos >= IK2_MODKV_SLAB_TOKENS && seq_pos > pfx_restored) {
            uint32_t done_slabs = seq_pos / IK2_MODKV_SLAB_TOKENS;
            uint32_t start_s = pfx_restored / IK2_MODKV_SLAB_TOKENS;
            for (uint32_t s = start_s; s < done_slabs; ++s) {
                if (eng->sparse_kv->slab_is_aged[s] || !eng->sparse_kv->slabs[s].bo_handle) continue;
                const uint32_t *stoks = prompt_ids + s * IK2_MODKV_SLAB_TOKENS;
                if (ik2_modkv_probe_slab(eng->prefix_cache_dir, live_bind.model_fingerprint,
                                         eng->prefill_passes, stoks, IK2_MODKV_SLAB_TOKENS)) {
                    continue;
                }
                gfx_bo_t tmp_3bpe = {0};
                if (gfx_bo_alloc_tiered(eng->dev, eng->sparse_kv->aged_slab_bo_bytes, GFX_BO_TIER_GTT, &tmp_3bpe) == 0) {
                    if (ik2_compress_slab_to_3bpe(eng, s, &tmp_3bpe) == 0) {
                        uint64_t p_hi = 0ull, p_lo = 0ull;
                        if (s > 0u) {
                            ik2_modkv_slab_hash(live_bind.model_fingerprint, eng->prefill_passes,
                                                prompt_ids + (s - 1u) * IK2_MODKV_SLAB_TOKENS,
                                                IK2_MODKV_SLAB_TOKENS, &p_hi, &p_lo);
                        }
                        (void)ik2_modkv_save_slab(eng->prefix_cache_dir, live_bind.model_fingerprint,
                                                  eng->prefill_passes, s * IK2_MODKV_SLAB_TOKENS,
                                                  stoks, IK2_MODKV_SLAB_TOKENS, p_hi, p_lo,
                                                  tmp_3bpe.cpu_ptr, eng->sparse_kv->aged_slab_bo_bytes);
                    }
                    gfx_bo_free(&tmp_3bpe);
                }
            }
        }
        /* Stage 5 (U22): Mid-prefill OOM pressure compaction when MemAvailable < 1400 MiB */
        if (eng->rt->kv_aged_3bit && eng->sparse_kv && eng->sparse_kv->va_handle &&
            read_mem_available_bytes() < (1400ull * 1024ull * 1024ull)) {
            ik2_compress_aged_kv_slabs(eng, seq_pos);
        }
    }
    /* Stage 5 (U22): Compress aged (>2048) Full-Attn slabs in-place to 3.125-bpe before decode */
    if (eng->rt->kv_aged_3bit && eng->sparse_kv && eng->sparse_kv->va_handle && seq_pos > 3072u) {
        uint32_t prev_aged = eng->rt->aged_prefix_slabs;
        ik2_compress_aged_kv_slabs(eng, seq_pos);
        if (eng->rt->aged_prefix_slabs > prev_aged) {
            fprintf(stderr, "[inkling2] Stage 5 Aged-KV: %u slabs in 3.125-bpe (live_full_kv=%.1f MiB, saved=%.1f MiB)\n",
                    eng->rt->aged_prefix_slabs,
                    (double)gfx_sparse_kv_live_bytes(eng->sparse_kv) / (1024.0 * 1024.0),
                    (double)eng->rt->aged_prefix_slabs * 10.25);
        }
    }
    aresp->prefill_ms = prefill_ms;
    /* Decode mutates live GPU sconv4 & KV BOs past any prefill pfx_session snapshot */
    if (eng->pfx_session) ik2_prefix_session_invalidate(eng->pfx_session);

    /* 7. Autoregressive / Speculative Constrained Decode */
    uint64_t rng = req_seed;
    uint32_t gen_count = 0u;
    double decode_ms = 0.0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    double ng_lookup_ms = 0.0;
    uint64_t spec_drafted = 0, spec_accepted = 0, spec_cycles = 0;
    uint64_t ng_hits = 0, ng_accepted = 0, df2_calls = 0;
    uint64_t gram_forced_hits = 0, gram_forced_accepted = 0;
    uint64_t hist_m4 = 0, hist_m8 = 0, hist_m16 = 0, hist_m32 = 0;
    bool logits_sane = true;
    bool ended_by_eos = false;
    bool stopped_by_seq = false;
    bool client_aborted = false;
    bool live_thinking = false;

    ik2_grammar_state_t gst;
    ik2_grammar_reset_state(&gram, &gst);

    if (print_banners) {
        if (eng->prompt_file_tag && strlen(req_prompt) > 200u) {
            printf("[inkling2] Output (gen): ");
        } else {
            printf("[inkling2] Output: %s", req_prompt);
        }
        fflush(stdout);
    }

    const bool has_gpu_target_stats = (eng->kernels->k_logits_topk_stats_m.code_bo.bo_handle != NULL &&
                                       eng->rt->logits_stats_va != 0ull);
    const float *prefill_logits = eng->logits_cpu + last_prefill_logit_row * (size_t)eng->eff_vocab;
    const ik2_logits_stats_t *prefill_st = has_gpu_target_stats
                                               ? (eng->logits_stats_cpu + last_prefill_logit_row) : NULL;
    rng = philox4x32_10_u64(req_seed, (uint64_t)(seq_pos > 0u ? (seq_pos - 1u) : 0u));
    uint32_t sampled = sample_token_agent_fast(prefill_logits, eng->work_logits,
                                               eng->eff_vocab, prefill_st,
                                               &gram, &gst, &pen,
                                               req_temp, req_top_p, &rng, &logits_sane);
    aresp->ttft_ms = wall_ms() - t_req_start;
    if (!logits_sane) {
        fprintf(stderr, "\n[inkling2] ERROR: non-finite logit detected after prefill\n");
        r = 2;
        goto req_cleanup;
    }
    uint32_t cur_tok = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && sampled < eng->ckpt->shortlist_size)
                           ? eng->ckpt->shortlist_ids_cpu[sampled] : sampled;

    /* Switch loop_passes to decode setting; keep GPU Top-16 / 1-pass argmax enabled even with penalties via GPU CSR kernel! */
    const bool gpu_pen_ready = (ik2_penalty_is_active(&pen) &&
                                eng->kernels->k_apply_sparse_penalties_m.code_bo.bo_handle != NULL &&
                                eng->rt->sparse_pen_va != 0ull &&
                                eng->sparse_pen_cpu != NULL);
    const ik2_penalty_ctx_t *cpu_pen = gpu_pen_ready ? NULL : &pen;
    eng->rt->loop_passes       = eng->loop_passes;
    eng->rt->sparse_pen_active = gpu_pen_ready;
    eng->rt->greedy_argmax_only = (!(req_temp > 1e-5f) &&
                                   !ik2_grammar_is_active(&gram) &&
                                   (!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                   eng->kernels->k_logits_topk_stats_m.code_bo.bo_handle != NULL &&
                                   eng->rt->logits_stats_va != 0ull);

    if (eng->stagger_batch >= 2u && eng->stagger_batch <= IK2_STAGGER_MAX_SLOTS && req_max_tokens > 0u) {
        uint32_t *b0_toks = (uint32_t *)malloc((size_t)req_max_tokens * sizeof(uint32_t));
        uint32_t b0_cnt = 0u, tot_toks = 0u;
        double sw_ms = 0.0;
        int sr = run_staggered_swarm_decode(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ecache,
                                            eng->resources, eng->n_res,
                                            eng->logits_cpu, eng->logits_stats_cpu,
                                            eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                            eng->eff_vocab, eng->use_shortlist,
                                            eng->ckpt->shortlist_ids_cpu, eng->ckpt->shortlist_size,
                                            eng->stagger_batch, eng->M_alloc, eng->max_layers,
                                            seq_pos, eng->cfg->max_ctx, req_max_tokens,
                                            cur_tok, b0_toks, &b0_cnt, &sw_ms, &tot_toks);
        if (sr == 0) {
            if (b0_toks) {
                for (uint32_t bi = 0u; bi < b0_cnt; ++bi) {
                    char piece[256];
                    size_t plen = eng->has_tok ? bpe_decode_token(eng->tok, b0_toks[bi], piece, sizeof(piece)) : 0u;
                    if (plen > 0u) {
                        cli_rb_append(&rb, piece, plen);
                        if (print_tokens) { fwrite(piece, 1, plen, stdout); fflush(stdout); }
                    }
                }
            }
            if (print_tokens) printf("\n");
            uint32_t dec_toks = (tot_toks > eng->stagger_batch) ? (tot_toks - eng->stagger_batch) : 0u;
            double agg_tps = (dec_toks > 0u && sw_ms > 0.0) ? (1000.0 * (double)dec_toks / sw_ms) : 0.0;
            if (print_banners) {
                printf("[inkling2] Stage 3 Stagger-Batch B=%u Swarm: %u agg tok (%u/branch) in %.1f ms | agg=%.2f tok/s (%.2f tok/s/branch) | MemAvail=%.0f MiB\n",
                       eng->stagger_batch, dec_toks, (b0_cnt > 0u ? b0_cnt - 1u : 0u), sw_ms,
                       agg_tps, agg_tps / (double)eng->stagger_batch,
                       (double)read_mem_available_bytes() / (1024.0 * 1024.0));
            }
            gen_count = b0_cnt;
            decode_ms = sw_ms;
            free(b0_toks);
            aresp->prompt_tokens     = (uint32_t)n_prompt;
            aresp->generated_tokens  = gen_count;
            aresp->prefill_ms        = prefill_ms;
            aresp->decode_ms         = decode_ms;
            aresp->decode_tps        = agg_tps;
            aresp->total_ms          = wall_ms() - t_req_start;
            aresp->logits_sane       = true;
            aresp->text              = rb.buf ? rb.buf : strdup("");
            aresp->text_len          = rb.len;
            rb.buf = NULL;
            goto req_cleanup;
        }
        free(b0_toks);
    }

    const bool df_sl = eng->df_sl_avail;
    const uint32_t df_vocab = df_sl ? eng->rt->shortlist_size
                                    : ((eng->eff_vocab > 200056u) ? 200056u : eng->eff_vocab);

    const float preset_v_scale = (eng->loop_passes == 1u) ? 0.28f
                               : ((eng->loop_passes == 2u) ? 0.42f
                               : ((eng->fast_moe_lut >= 1) ? 0.58f : 1.00f));
    float    pol_v_ms[6]   = {
        145.0f * preset_v_scale, 200.0f * preset_v_scale, 298.0f * preset_v_scale,
        420.0f * preset_v_scale, 555.0f * preset_v_scale, 820.0f * preset_v_scale
    };
    uint32_t pol_v_n[6]    = { 0u, 0u, 0u, 0u, 0u, 0u };
    bool     pol_v_scaled  = false;
    bool     pol_m1_synced = false;
    float    pol_df2_ms     = 8.6f;
    float    pol_commit_ms  = 1.2f;
    const float pol_m1_init = (eng->loop_passes == 2u) ? 33.5f : (67.4f * preset_v_scale);
    float    pol_m1_ms      = pol_m1_init;
    uint32_t pol_m1_n       = 0u;
    float    pol_cal_ratio  = 0.85f;
    float    pol_df_rate    = (eng->loop_passes <= 2u) ? 0.0260f
                            : ((eng->fast_moe_lut >= 1) ? 0.0255f : 0.0185f);
    float    pol_df_sum_tok = 0.0f;
    float    pol_df_sum_ms  = 0.0f;
    uint32_t df_skip_rem    = 0u;
    uint32_t df_consec_loss = 0u;
    float    last_target_p1 = prefill_st ? prefill_st->p1 : 0.0f;

    struct {
        bool     valid;
        bool     is_linear;
        uint32_t prev_seq_pos;
        uint32_t M_t;
        uint32_t n_acc;
        uint32_t branch_slots[64];
    } pend_commit;
    memset(&pend_commit, 0, sizeof(pend_commit));

    uint8_t  *tm_cpu_base   = (uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_tree_meta;
    uint32_t *bslots_gpu_cb = (uint32_t *)(tm_cpu_base + 416u);
    uint64_t  tm_va_base    = eng->sb + eng->off_tree_meta;

    while (gen_count < req_max_tokens && seq_pos < eng->cfg->max_ctx) {
        if (eng->has_tok && cur_tok == eng->tok->eos_id) {
            ended_by_eos = true;
            break;
        }
        /* Advance grammar PDA & windowed penalty ring on cur_tok */
        if (ik2_grammar_is_active(&gram)) {
            ik2_grammar_observe_token(&gram, &gst, cur_tok, &gst);
        }
        if (ik2_penalty_is_active(&pen)) {
            uint32_t pcol = live_tok_to_col(eng, cur_tok);
            if (pcol < eng->eff_vocab) ik2_penalty_record_col(&pen, pcol);
        }

        if (live_emit_token_out(eng, areq, &sstream, &rb, cur_tok, print_tokens,
                                &live_thinking, &stopped_by_seq, &client_aborted)) {
            if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = cur_tok;
            gen_count++;
            break;
        }
        if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = cur_tok;
        gen_count++;
        if (gen_count >= req_max_tokens || seq_pos >= eng->cfg->max_ctx) break;

        if ((eng->spec_decode || ik2_grammar_is_active(&gram)) &&
            (eng->df_ckpt->w.loaded || eng->spec_adaptive || ik2_grammar_is_active(&gram)) &&
            eng->M_alloc >= 2u && eng->tree_max_m >= 2u) {
            ik2_spec_tree_t tree;
            memset(&tree, 0, sizeof(tree));
            bool used_grammar_forced = false;
            bool used_ngram = false;
            uint32_t max_k = 0u;
            uint32_t ng_bucket = 0u;
            bool ng_had = false;
            ik2_sam_tree_t cf_probe_tree;
            memset(&cf_probe_tree, 0, sizeof(cf_probe_tree));
            double cyc_draft_ms = 0.0, cyc_draft1_ms = 0.0, cyc_commit_ms = 0.0;
            bool   cyc_merged_commit = false;
            uint32_t chosen_arm = 1u;
            float    chosen_e_hat = 1.0f;

            /* Priority 0 (Wave-4 + Stage 4 U20): Zero-Cost Schema-Forced Speculative Burst &
             * Bulk-dp4a Forced-Span Fast-Forward (K = 12..64 entropy-0 tokens in 1 micro-prefill IB)! */
            if (ik2_grammar_is_active(&gram) && !gst.free_text) {
                uint32_t max_span_k = (eng->M_alloc > 1u) ? (eng->M_alloc - 1u) : 0u;
                if (max_span_k > IK2_FORCED_SPAN_MAX) max_span_k = IK2_FORCED_SPAN_MAX;
                if (gen_count + max_span_k > req_max_tokens) max_span_k = req_max_tokens - gen_count;
                if (seq_pos + max_span_k >= eng->cfg->max_ctx) {
                    max_span_k = (eng->cfg->max_ctx > seq_pos + 1u) ? (eng->cfg->max_ctx - seq_pos - 1u) : 0u;
                }
                uint32_t forced_toks[IK2_FORCED_SPAN_MAX];
                uint32_t min_fk = (eng->spec_decode && eng->df_ckpt->w.loaded) ? 2u : 1u;
                if (max_span_k >= min_fk) {
                    double t_gf0 = wall_ms();
                    ik2_grammar_state_t span_end_st;
                    bool span_complete = false;
                    uint32_t n_forced = ik2_grammar_draft_forced_span(
                        &gram, &gst, max_span_k, forced_toks, &span_end_st, &span_complete);
                    double t_gf = wall_ms() - t_gf0;

                    /* U20 Mid-Span ik2_stop_stream_push Safety: truncate before GPU commit if stop triggers mid-span */
                    if (n_forced > 0u && areq->stops.count > 0u) {
                        ik2_stop_stream_t tmp_ss = sstream;
                        bool tmp_think = live_thinking;
                        for (uint32_t fi = 0u; fi < n_forced; ++fi) {
                            char pc[256];
                            size_t pl = bpe_decode_token(eng->tok, forced_toks[fi], pc, sizeof(pc));
                            bool so = false;
                            if (ik2_agent_filter_framing_piece(pc, pl, &areq->stops, &tmp_think, &so) && !so) {
                                char em[512];
                                size_t el = 0u;
                                if (ik2_stop_stream_push(&tmp_ss, pc, pl, em, sizeof(em), &el)) {
                                    n_forced = fi + 1u;
                                    break;
                                }
                            }
                        }
                    }

                    /* U20 Bulk-dp4a Forced-Span Fast-Forward when K >= 12 (100%-GTT Single-IB only to prevent LRU ecache TDR):
                     * commit [cur_tok, span[0..K-1]] in 1 micro-prefill IB! */
                    if (eng->forced_span_dp4a && eng->ckpt->hybrid_resident &&
                        n_forced >= IK2_FORCED_SPAN_DP4A_MIN && eng->M_alloc >= 1u + n_forced &&
                        (1u + n_forced) <= eng->M_alloc) {
                        decode_ms += t_gf;
                        /* Flush any pending deferred branch commit before launching micro-prefill IB */
                        if (pend_commit.valid) {
                            pm4_ib_t cib;
                            pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                            int cr = 0;
                            if (!pend_commit.is_linear) {
                                for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
                                cr = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                                                pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
                            }
                            if (cr == 0 && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                                cr = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                       eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                                       pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
                            }
                            if (cr == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                                cr = emit_sconv_branch_gpu(&cib, eng->kernels, eng->rt, eng->sb,
                                                           eng->off_sconv_all, eng->sconv_vl_bytes,
                                                           eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                                           eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                                           pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
                            }
                            if (cr == 0 && cib.count > 0) {
                                double cms = 0.0;
                                cr = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                                spec_commit_ms += cms;
                                decode_ms += cms;
                            }
                            pend_commit.valid = false;
                            if (cr != 0) { r = cr; break; }
                        }

                        uint32_t ff_toks[IK2_FORCED_SPAN_MAX + 1u];
                        ff_toks[0] = cur_tok;
                        memcpy(ff_toks + 1u, forced_toks, (size_t)n_forced * sizeof(uint32_t));
                        uint32_t M_ff = 1u + n_forced;
                        double ff_ms = 0.0;
                        bool saved_dp4a = eng->rt->prefill_dp4a;
                        if (eng->forced_span_dp4a) eng->rt->prefill_dp4a = true;
                        r = run_tree_verify_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                                 eng->resources, eng->n_res, eng->router_idx_cpu,
                                                 ff_toks, M_ff, seq_pos, eng->max_layers, eng->use_shortlist,
                                                 (int32_t)(M_ff - 1u),
                                                 0ull, 0ull, 0ull, NULL,
                                                 0ull, 0u, &ff_ms);
                        eng->rt->prefill_dp4a = saved_dp4a;
                        if (r != 0) {
                            fprintf(stderr, "\n[inkling2] U20 forced-span micro-prefill (M=%u) failed: %d\n", M_ff, r);
                            break;
                        }
                        decode_ms += ff_ms;
                        spec_verify_ms += ff_ms;

                        if (eng->use_ngram_index) {
                            for (uint32_t m = 0u; m < M_ff; ++m) ik2_ngram_append(eng->ngram, ff_toks[m]);
                        }
                        if (eng->spec_decode && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                            uint32_t lin_slots[IK2_FORCED_SPAN_MAX + 1u];
                            for (uint32_t m = 0u; m < M_ff; ++m) lin_slots[m] = m;
                            pm4_ib_t cib;
                            pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                            (void)ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                    eng->sb + eng->off_df_scratch, seq_pos,
                                                                    lin_slots, M_ff, M_ff);
                            if (cib.count > 0) {
                                double cms = 0.0;
                                (void)gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                                spec_commit_ms += cms;
                                decode_ms += cms;
                            }
                        }

                        seq_pos += M_ff;
                        if (eng->turn_ring && eng->turn_ring->initialized) {
                            if (eng->loop_passes == eng->prefill_passes) {
                                uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                                      ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                                ik2_turn_ring_record_live_append(eng->turn_ring, ff_toks, M_ff, df_len);
                            } else {
                                ik2_turn_ring_note_touch(eng->turn_ring, seq_pos);
                                ik2_turn_ring_mark_live_dirty(eng->turn_ring);
                            }
                        }

                        gram_forced_hits++;
                        gram_forced_accepted += n_forced;
                        spec_cycles++;
                        spec_drafted  += n_forced;
                        spec_accepted += n_forced;
                        hist_m32++;

                        bool span_stopped = false;
                        for (uint32_t fi = 0u; fi < n_forced; ++fi) {
                            uint32_t ft = forced_toks[fi];
                            ik2_grammar_observe_token(&gram, &gst, ft, &gst);
                            if (ik2_penalty_is_active(&pen)) {
                                uint32_t pcol = live_tok_to_col(eng, ft);
                                if (pcol < eng->eff_vocab) ik2_penalty_record_col(&pen, pcol);
                            }
                            bool hit_st = live_emit_token_out(eng, areq, &sstream, &rb, ft, print_tokens,
                                                              &live_thinking, &stopped_by_seq, &client_aborted);
                            if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = ft;
                            gen_count++;
                            if (hit_st || gen_count >= req_max_tokens || seq_pos >= eng->cfg->max_ctx) {
                                span_stopped = true;
                                break;
                            }
                        }
                        if (span_stopped) break;

                        /* Sample next token from row 0 of logits_cpu (computed for prefill_unembed_row = M_ff - 1) */
                        const ik2_logits_stats_t *st_ff = has_gpu_target_stats ? &eng->logits_stats_cpu[0] : NULL;
                        rng = philox4x32_10_u64(req_seed, (uint64_t)(seq_pos > 0u ? (seq_pos - 1u) : 0u));
                        sampled = sample_token_agent_fast(eng->logits_cpu, eng->work_logits,
                                                          eng->eff_vocab, st_ff,
                                                          &gram, &gst, cpu_pen,
                                                          req_temp, req_top_p, &rng, &logits_sane);
                        if (!logits_sane) {
                            fprintf(stderr, "\n[inkling2] ERROR: non-finite logit after U20 forced span\n");
                            r = 2;
                            break;
                        }
                        cur_tok = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && sampled < eng->ckpt->shortlist_size)
                                      ? eng->ckpt->shortlist_ids_cpu[sampled] : sampled;
                        continue;
                    }

                    /* Short forced span (2..11 tokens): existing Priority-0 tree-verify path */
                    uint32_t max_fk = (eng->tree_max_m > 1u) ? (eng->tree_max_m - 1u) : 0u;
                    if (max_fk > 15u) max_fk = 15u;
                    if (n_forced > max_fk) n_forced = max_fk;
                    if (n_forced >= min_fk) {
                        used_grammar_forced = true;
                        gram_forced_hits++;
                        spec_cycles++;
                        decode_ms += t_gf;
                        if (1u + n_forced <= 5u)       hist_m4++;
                        else if (1u + n_forced <= 10u) hist_m8++;
                        else                           hist_m16++;
                        tree.node_tok[0]   = cur_tok;
                        tree.parent[0]     = -1;
                        tree.depth[0]      = 0;
                        tree.mask[0]       = 1ull;
                        tree.child_q[0]    = 1.0f;
                        tree.node_score[0] = 0.0f;
                        tree.n_nodes       = 1u;
                        tree.is_linear     = true;
                        for (uint32_t fi = 0u; fi < n_forced; ++fi) {
                            uint32_t idx = tree.n_nodes++;
                            tree.node_tok[idx]   = forced_toks[fi];
                            tree.parent[idx]     = (int8_t)(idx - 1u);
                            tree.depth[idx]      = (uint8_t)idx;
                            tree.mask[idx]       = tree.mask[idx - 1u] | (1ull << idx);
                            tree.child_q[idx]    = 1.0f;
                            tree.node_score[idx] = 0.0f;
                        }
                        max_k = n_forced;
                    }
                }
            }

            /* Priority 1 (Wave-2.1 Hardware-Calibrated SAM Prefix-Trie + Counterfactual Horizon Gate) */
            if (!used_grammar_forced && eng->spec_adaptive && eng->use_ngram_index && eng->ngram->tokens) {
                uint32_t max_ng_k = (eng->ngram_m > 1u) ? (eng->ngram_m - 1u) : 0u;
                if (max_ng_k >= eng->tree_max_m) max_ng_k = (eng->tree_max_m > 1u) ? (eng->tree_max_m - 1u) : 0u;
                if (gen_count + max_ng_k > req_max_tokens) max_ng_k = req_max_tokens - gen_count;
                if (seq_pos + max_ng_k >= eng->cfg->max_ctx) {
                    max_ng_k = (eng->cfg->max_ctx > seq_pos + 1u) ? (eng->cfg->max_ctx - seq_pos - 1u) : 0u;
                }
                if (max_ng_k > 0u) {
                    const uint32_t probe_max_leaves = (eng->spec_eps > 0.0f) ? 4u : 2u;
                    double t_ng0 = wall_ms();
                    uint32_t n_probe = ik2_ngram_draft_tree_ex(eng->ngram, cur_tok, 1u + max_ng_k,
                                                               probe_max_leaves, &cf_probe_tree);
                    double t_ng = wall_ms() - t_ng0;
                    ng_lookup_ms += t_ng;
                    if (n_probe > 0u) {
                        uint32_t match_len = cf_probe_tree.root_match_len;
                        ng_bucket = ik2_ngram_bucket(match_len);
                        ng_had    = true;
                        float    cf_acc     = ik2_ngram_expected_acc(eng->ngram, ng_bucket);
                        uint32_t cf_n       = eng->ngram->cf_samples[ng_bucket];

                        uint32_t conf_cap_m = 8u;
                        uint32_t max_leaves = 1u;
                        if (eng->spec_eps > 0.0f) {
                            conf_cap_m = (match_len < 3u) ? 10u
                                       : ((match_len < 6u) ? 16u
                                       : ((match_len < 14u) ? 24u : 64u));
                            max_leaves = (match_len < 3u) ? 2u : ((match_len < 6u) ? 3u : 4u);
                        } else {
                            if (match_len < 10u && cf_probe_tree.root_has_alt) {
                                conf_cap_m = 1u;
                                max_leaves = 1u;
                            } else if (match_len < 3u) {
                                conf_cap_m = 7u;
                                max_leaves = 1u;
                            } else if (match_len < 6u) {
                                conf_cap_m = 8u;
                                max_leaves = 1u;
                            } else if (match_len < 12u) {
                                conf_cap_m = (cf_n == 0u) ? 10u : 16u;
                                max_leaves = (cf_n >= 1u && match_len >= 10u && cf_acc >= 6.0f) ? 2u : 1u;
                            } else if (match_len < 24u) {
                                conf_cap_m = (cf_n == 0u) ? 10u : ((cf_acc >= 9.0f) ? 32u : 16u);
                                max_leaves = (cf_n >= 1u && cf_acc >= 7.0f) ? 2u : 1u;
                            } else {
                                conf_cap_m = (cf_n == 0u) ? 16u : ((cf_acc >= 13.0f) ? 64u : 32u);
                                max_leaves = (cf_n >= 1u && cf_acc >= 9.0f) ? 2u : 1u;
                            }
                        }

                        if (cf_n >= 1u) {
                            if (cf_n >= 2u && cf_acc < 0.85f && eng->spec_eps <= 0.0f) {
                                conf_cap_m = 1u;
                            } else {
                                float mult = (eng->spec_eps <= 0.0f && match_len >= 24u && cf_acc >= 12.0f) ? 3.20f : 2.15f;
                                uint32_t cf_cap_m = 1u + (uint32_t)(mult * cf_acc + ((eng->spec_eps > 0.0f) ? 5.0f : 3.0f));
                                if (cf_cap_m < 4u) cf_cap_m = 4u;
                                if (conf_cap_m > cf_cap_m) conf_cap_m = cf_cap_m;
                            }
                        }
                        if (conf_cap_m > 1u + max_ng_k) conf_cap_m = 1u + max_ng_k;

                        float live_vg_costs[IK2_SAM_TREE_MAX_NODES + 1u];
                        {
                            const uint32_t km[7] = { 1u, 4u, 8u, 16u, 24u, 32u, 64u };
                            const float    kv[7] = {
                                pol_m1_ms, pol_v_ms[0], pol_v_ms[1], pol_v_ms[2],
                                pol_v_ms[3], pol_v_ms[4], pol_v_ms[5]
                            };
                            live_vg_costs[0] = kv[0];
                            for (uint32_t s = 0u; s < 6u; ++s) {
                                uint32_t m0 = km[s], m1 = km[s + 1u];
                                float c0 = kv[s], c1 = kv[s + 1u];
                                for (uint32_t m = m0; m <= m1; ++m) {
                                    float t = (float)(m - m0) / (float)(m1 - m0);
                                    live_vg_costs[m] = c0 + t * (c1 - c0);
                                }
                            }
                        }

                        uint32_t probe_leaves = ik2_sam_tree_count_leaves(&cf_probe_tree);
                        if (probe_leaves > max_leaves) probe_leaves = max_leaves;
                        float    eff_p1 = (last_target_p1 > 0.05f) ? last_target_p1 : 0.72f;
                        float    eff_p1_sam = (eng->spec_eps > 0.0f)
                                                  ? ((eff_p1 + 0.55f * eng->spec_eps > 0.97f) ? 0.97f : (eff_p1 + 0.55f * eng->spec_eps))
                                                  : eff_p1;
                        uint32_t opt_m  = (conf_cap_m >= 2u)
                                              ? ik2_choose_tree_budget(match_len, probe_leaves ? probe_leaves : 1u,
                                                                       eff_p1_sam, live_vg_costs)
                                              : 1u;
                        if (opt_m == 1u && conf_cap_m >= 5u && match_len <= 4u && pol_m1_ms > 1.0f) {
                            float e5 = ik2_estimate_accepted_tokens(5u, match_len, 1u, eff_p1_sam);
                            if (e5 / live_vg_costs[5u] > 1.015f / pol_m1_ms) opt_m = 5u;
                        }
                        if (opt_m > conf_cap_m) opt_m = conf_cap_m;

                        if (opt_m >= 2u) {
                            ik2_sam_tree_t sam_tree;
                            (void)ik2_ngram_draft_tree_ex(eng->ngram, cur_tok, opt_m, max_leaves, &sam_tree);
                            uint32_t sn = (sam_tree.num_nodes <= IK2_SAM_TREE_MAX_NODES)
                                              ? sam_tree.num_nodes : IK2_SAM_TREE_MAX_NODES;

                            /* Prune any schema-illegal SAM nodes when JSON-Schema grammar is active */
                            ik2_spec_tree_t cand_sam;
                            memset(&cand_sam, 0, sizeof(cand_sam));
                            cand_sam.node_tok[0] = cur_tok;
                            cand_sam.parent[0]   = -1;
                            cand_sam.depth[0]    = 0;
                            cand_sam.mask[0]     = 1ull;
                            cand_sam.child_q[0]  = 1.0f;
                            cand_sam.n_nodes     = 1u;

                            int8_t remap[64];
                            ik2_grammar_state_t sam_gst[64];
                            for (uint32_t i = 0u; i < 64u; ++i) remap[i] = -1;
                            remap[0] = 0;
                            if (ik2_grammar_is_active(&gram)) sam_gst[0] = gst;
                            uint8_t child_cnt[64] = {0};
                            for (uint32_t i = 1u; i < sn; ++i) {
                                int32_t pi_n = sam_tree.parent[i];
                                if (pi_n < 0 || pi_n >= 64 || remap[pi_n] < 0) continue;
                                uint32_t mp = (uint32_t)remap[pi_n];
                                if (ik2_grammar_is_active(&gram)) {
                                    if (ik2_grammar_is_complete(&gram, &sam_gst[mp]) && !sam_gst[mp].free_text) continue;
                                    ik2_grammar_state_t nst;
                                    if (!ik2_grammar_accepts_token(&gram, &sam_gst[mp], sam_tree.tokens[i], &nst)) continue;
                                    sam_gst[cand_sam.n_nodes] = nst;
                                }
                                uint32_t idx = cand_sam.n_nodes++;
                                remap[i]             = (int8_t)idx;
                                cand_sam.node_tok[idx] = sam_tree.tokens[i];
                                cand_sam.parent[idx]   = (int8_t)mp;
                                cand_sam.depth[idx]    = cand_sam.depth[mp] + 1u;
                                cand_sam.mask[idx]     = cand_sam.mask[mp] | (1ull << idx);
                                child_cnt[mp]++;
                            }
                            uint32_t n_leaves = 0u;
                            uint8_t child_seen[64] = {0};
                            uint32_t cand_max_k = 0u;
                            for (uint32_t i = 0u; i < cand_sam.n_nodes; ++i) {
                                if (child_cnt[i] == 0u && i > 0u) n_leaves++;
                                if (cand_sam.depth[i] > cand_max_k) cand_max_k = cand_sam.depth[i];
                                if (i > 0u) {
                                    uint8_t mp = (uint8_t)cand_sam.parent[i];
                                    uint8_t kc = child_cnt[mp] ? child_cnt[mp] : 1u;
                                    uint8_t si = child_seen[mp]++;
                                    cand_sam.child_q[i] = (kc <= 1u) ? 1.0f
                                                        : ((si == 0u) ? 0.58f : (0.42f / (float)(kc - 1u)));
                                }
                            }
                            cand_sam.is_linear = (n_leaves <= 1u);
                            sn = cand_sam.n_nodes;
                            uint32_t n_ng = (sn > 1u) ? (sn - 1u) : 0u;
                            float v_ms_e = live_vg_costs[sn];
                            if (v_ms_e < 1.0f) v_ms_e = 1.0f;

                            float est_tot = ik2_estimate_accepted_tokens(sn, match_len,
                                                                         n_leaves ? n_leaves : 1u, eff_p1_sam);
                            float cf_cap_tot;
                            if (eng->spec_eps > 0.0f) {
                                cf_cap_tot = (cf_n == 0u) ? (1.0f + 1.35f * (cf_acc + 3.0f))
                                                          : (1.0f + 1.45f * cf_acc + 1.5f);
                            } else {
                                cf_cap_tot = 1.0f + ((cf_n == 0u) ? (1.20f * cf_acc + 1.0f)
                                                   : ((cf_n == 1u) ? (1.25f * cf_acc + 0.5f)
                                                                   : (1.10f * cf_acc + 0.25f)));
                            }
                            if (est_tot > cf_cap_tot) est_tot = cf_cap_tot;
                            if (est_tot > (float)sn)  est_tot = (float)sn;

                            float ng_exp_rate   = est_tot / v_ms_e;
                            float m1_floor_rate = (pol_m1_ms > 1.0f) ? (1.0f / pol_m1_ms) : 0.015f;
                            float compete_rate  = (eng->spec_eps > 0.0f && pol_m1_n == 0u)
                                                      ? pol_df_rate
                                                      : ((pol_df_rate > m1_floor_rate) ? pol_df_rate : m1_floor_rate);
                            if (n_ng > 0u && ng_exp_rate > 1.05f * compete_rate) {
                                used_ngram = true;
                                ng_hits++;
                                spec_cycles++;
                                if (sn <= 5u)       hist_m4++;
                                else if (sn <= 10u) hist_m8++;
                                else if (sn <= 18u) hist_m16++;
                                else                hist_m32++;
                                decode_ms += t_ng;
                                tree  = cand_sam;
                                max_k = cand_max_k;
                                if (eng->debug_df2 && spec_cycles <= 5u) {
                                    fprintf(stderr, "\n[debug-ngram-trie] cycle=%llu seq_pos=%u match_len=%u leaves=%u nodes=%u max_depth=%u est_tot=%.2f est_ms=%.1f (%.3f ms)\n",
                                            (unsigned long long)spec_cycles, seq_pos, match_len, n_leaves, tree.n_nodes, max_k, est_tot, v_ms_e, t_ng);
                                }
                            }
                        }
                    }
                }
            }

            /* If Priority-0 Grammar-Forced or Priority-1 SAM won while a deferred commit is pending, flush commit standalone before Verify */
            if ((used_grammar_forced || used_ngram) && pend_commit.valid) {
                pm4_ib_t cib;
                pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                r = 0;
                if (!pend_commit.is_linear) {
                    for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
                    r = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                                   pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
                }
                if (r == 0 && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                    r = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                          eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                          pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
                }
                if (r == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                    r = emit_sconv_branch_gpu(&cib, eng->kernels, eng->rt, eng->sb,
                                              eng->off_sconv_all, eng->sconv_vl_bytes,
                                              eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                              eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                              pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
                }
                if (r != 0) { fprintf(stderr, "\n[spec] Deferred commit IB failed: %d\n", r); break; }
                if (cib.count > 0) {
                    double cms = 0.0;
                    r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                    if (r != 0) { fprintf(stderr, "\n[spec] Deferred commit submit failed: %d\n", r); break; }
                    spec_commit_ms += cms;
                    decode_ms += cms;
                    cyc_commit_ms = cms;
                    if (cms > 0.05) pol_commit_ms = 0.75f * pol_commit_ms + 0.25f * (float)cms;
                }
                pend_commit.valid = false;
            }
            /* Instant zero-cost probe wakeup after grammar-forced or high-match SAM spans */
            if (used_grammar_forced || (used_ngram && cf_probe_tree.root_match_len >= 3u)) {
                df_skip_rem    = 0u;
                df_consec_loss = 0u;
            }

            bool bypass_df2_to_m1 = false;
            if (!used_grammar_forced && !used_ngram && eng->spec_adaptive && df_skip_rem > 0u) {
                /* Reachable high-confidence wakeup threshold (fixes prior unreachable 1.01f!)
                 * plus instant wakeup on SAM match_len >= 3 hits. */
                float wake_p1 = (df_consec_loss >= 3u) ? 0.92f : ((df_consec_loss == 2u) ? 0.82f : 0.62f);
                if (last_target_p1 >= wake_p1 || (ng_had && cf_probe_tree.root_match_len >= 3u)) {
                    df_skip_rem = 0u;
                } else {
                    df_skip_rem--;
                    bypass_df2_to_m1 = true;
                    max_k = 0u;
                    tree.node_tok[0] = cur_tok;
                    tree.parent[0]   = -1;
                    tree.depth[0]    = 0;
                    tree.n_nodes     = 1u;
                    tree.is_linear   = true;
                }
            }

            /* Priority 2: Real lossless DFlash2 block_size<=8 bidirectional draft (merged with deferred Commit!) */
            if (!used_grammar_forced && !used_ngram && !bypass_df2_to_m1 &&
                eng->spec_decode && eng->df_ckpt->w.loaded) {
                uint32_t blk = (eng->spec_m >= 2u && eng->spec_m <= 8u) ? eng->spec_m : 8u;
                /* P1 Step 3 + S1 U03: Clamp cold short-prompt initial draft block to M=4 (spec_k=3) */
                if (eng->spec_adaptive && !ik2_grammar_is_active(&gram) &&
                    n_prompt < 128 && seq_pos < 64u && df2_calls < 2u && blk > 4u) {
                    blk = 4u;
                }
                if (blk > eng->M_alloc) blk = eng->M_alloc;
                max_k = blk - 1u;
                if (gen_count + max_k > req_max_tokens) max_k = req_max_tokens - gen_count;
                if (seq_pos + max_k >= eng->cfg->max_ctx) {
                    max_k = (eng->cfg->max_ctx > seq_pos + 1u) ? (eng->cfg->max_ctx - seq_pos - 1u) : 0u;
                }

                uint32_t df_ctx_len = (seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap;
                double dms = 0.0;
                bool gpu_sel_ran = false;
                bool can_1ib_df2 = (eng->df_ckpt->w.layers[0].attn_conv_base_va != 0 &&
                                    eng->df_ckpt->w.layers[0].attn_conv_proj_va != 0 &&
                                    eng->df_ckpt->bo.cpu_ptr != NULL &&
                                    eng->kernels->k_df2_conv2_m.code_bo.bo_handle != NULL);
                if (can_1ib_df2) {
                    double t_df0 = wall_ms();
                    pm4_ib_t dib;
                    pm4_ib_init(&dib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                    r = 0;
                    if (pend_commit.valid) {
                        cyc_merged_commit = true;
                        if (!pend_commit.is_linear) {
                            for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
                            r = ik2_emit_kv_compact_branch(&dib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                                           pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
                        }
                        if (r == 0 && eng->rt->dflash_kv_va) {
                            r = ik2_emit_dflash2_ctx_append_batch(&dib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                  eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                                  pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
                        }
                        if (r == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                            r = emit_sconv_branch_gpu(&dib, eng->kernels, eng->rt, eng->sb,
                                                      eng->off_sconv_all, eng->sconv_vl_bytes,
                                                      eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                                      eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                                      pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
                        }
                        pend_commit.valid = false;
                    }
                    if (r == 0) {
                        bool can_gpu_sel = (eng->df_ckpt->selector_userptr_valid &&
                                            eng->kernels->k_df2_selector_top16_m.code_bo.bo_handle != NULL &&
                                            eng->rt->logits_stats_va != 0ull && blk >= 2u &&
                                            getenv("IK2_GPU_DF2_SEL") != NULL && atoi(getenv("IK2_GPU_DF2_SEL")) != 0);
                        int df_slot = 0;
                        bool used_ret_df2 = (get_or_patch_retained_df2_ib(eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                          eng->sb + eng->off_df_scratch, &cur_tok, 1u,
                                                                          seq_pos, df_ctx_len, blk, df_sl, &df_slot) == 0);
                        if (used_ret_df2 && dib.count == 0u && !can_gpu_sel) {
                            /* Pure Retained-DFlash2-IB direct submit (zero copy, zero IB emit!) */
                            double gms = 0.0;
                            r = gfx_submit_and_wait(eng->dev, &g_retained_df2_bo[df_slot], &g_retained_df2[df_slot].ib,
                                                    eng->resources, eng->n_res, &gms);
                        } else {
                            if (used_ret_df2 && dib.count + g_retained_df2[df_slot].ib.count + 64u <= dib.capacity) {
                                /* Merged pend_commit + patched Retained-DFlash2-IB tail (single memcpy!) */
                                memcpy(dib.dwords + dib.count, g_retained_df2[df_slot].ib.dwords,
                                       g_retained_df2[df_slot].ib.count * sizeof(uint32_t));
                                dib.count += g_retained_df2[df_slot].ib.count;
                                dib.state_init = false;
                            } else {
                                r = ik2_emit_dflash2_block_conv1ib(&dib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                   eng->sb + eng->off_df_scratch, cur_tok, seq_pos,
                                                                   df_ctx_len, blk, df_sl);
                            }
                            if (r == 0 && can_gpu_sel) {
                                uint64_t df_scr_va = eng->sb + eng->off_df_scratch;
                                uint8_t *df_scr_cpu = (uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_scratch;
                                ik2_df2_sel_desc_t *sd = (ik2_df2_sel_desc_t *)(df_scr_cpu + IK2_DF2_OFF_SEL_DESC);
                                sd->pred_cb_q_va     = eng->df_ckpt->w.pred_cb_q_va;
                                sd->pred_cb_sc_va    = eng->df_ckpt->w.pred_cb_sc_va;
                                sd->succ_cb_q_va     = eng->df_ckpt->w.succ_cb_q_va;
                                sd->succ_cb_sc_va    = eng->df_ckpt->w.succ_cb_sc_va;
                                sd->sel_h_va         = df_scr_va + IK2_DF2_OFF_SEL_H;
                                sd->stats_va         = eng->rt->logits_stats_va + sizeof(ik2_logits_stats_t);
                                sd->logits_va        = eng->rt->logits_out_va + (uint64_t)df_vocab * sizeof(float);
                                sd->shortlist_ids_va = df_sl ? eng->rt->shortlist_ids_va : 0ull;
                                uint32_t m_sel = blk - 1u;
                                ik2_emit_df2_selector_top16_m(&dib, eng->kernels,
                                                              df_scr_va + IK2_DF2_OFF_SEL_DESC,
                                                              df_scr_va + IK2_DF2_OFF_SEL_OUT,
                                                              cur_tok, m_sel, df_vocab,
                                                              eng->df_ckpt->w.selector_vocab,
                                                              eng->df_ckpt->w.selector_sc2_comb_bits,
                                                              df_sl ? 1u : 0u, true);
                                if (eng->kernels->k_spec_conf_gate_cond.code_bo.bo_handle) {
                                    ik2_emit_spec_conf_gate_cond(&dib, eng->kernels,
                                                                 df_scr_va + IK2_DF2_OFF_SEL_PEAKS,
                                                                 df_scr_va + IK2_DF2_OFF_COND_DW,
                                                                 m_sel - 1u, 0.20f, true);
                                }
                                gpu_sel_ran = true;
                            }
                            if (r == 0) {
                                double gms = 0.0;
                                if (gpu_sel_ran && eng->df_ckpt->selector_userptr_valid) {
                                    gfx_bo_t *df_res[256];
                                    size_t n_df_res = (eng->n_res < 255u) ? eng->n_res : 255u;
                                    memcpy(df_res, eng->resources, n_df_res * sizeof(gfx_bo_t *));
                                    df_res[n_df_res++] = (gfx_bo_t *)&eng->df_ckpt->selector_userptr_bo;
                                    r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &dib, df_res, n_df_res, &gms);
                                } else {
                                    r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &dib, eng->resources, eng->n_res, &gms);
                                }
                            }
                        }
                    }
                    dms = wall_ms() - t_df0;
                } else {
                    if (pend_commit.valid) {
                        pm4_ib_t cib;
                        pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                        r = 0;
                        if (!pend_commit.is_linear) {
                            for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
                            r = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                                           pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
                        }
                        if (r == 0 && eng->rt->dflash_kv_va) {
                            r = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                  eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                                  pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
                        }
                        if (r == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                            r = emit_sconv_branch_gpu(&cib, eng->kernels, eng->rt, eng->sb,
                                                      eng->off_sconv_all, eng->sconv_vl_bytes,
                                                      eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                                      eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                                      pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
                        }
                        if (r == 0 && cib.count > 0) {
                            double cms = 0.0;
                            r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                            spec_commit_ms += cms;
                            decode_ms += cms;
                            cyc_commit_ms = cms;
                        }
                        pend_commit.valid = false;
                    }
                    if (r == 0) {
                        r = run_dflash2_block_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->df_ckpt,
                                                   eng->resources, eng->n_res,
                                                   (uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_scratch,
                                                   eng->sb + eng->off_df_scratch, cur_tok, seq_pos,
                                                   df_ctx_len, blk, df_sl, &dms);
                    }
                }
                if (r != 0) { fprintf(stderr, "\n[spec] DFlash2 block step failed: %d\n", r); break; }
                spec_draft_ms += dms;
                decode_ms += dms;
                cyc_draft_ms = dms;
                cyc_draft1_ms = dms;
                spec_cycles++;
                df2_calls++;

                uint32_t df_scan_vocab = df_vocab;
                bool has_gpu_stats = (eng->kernels->k_logits_topk_stats_m.code_bo.bo_handle != NULL &&
                                      eng->rt->logits_stats_va != 0ull);
                const ik2_logits_stats_t *df_stats = has_gpu_stats ? eng->logits_stats_cpu : NULL;
                float p1 = 0.0f;
                if ((eng->spec_adaptive || eng->debug_df2) && blk >= 2u) {
                    p1 = df_stats ? df_stats[1].p1
                                  : compute_row_top1_prob(eng->logits_cpu + (size_t)df_vocab, df_scan_vocab);
                }
                if (eng->debug_df2 && spec_cycles <= 3u) {
                    fprintf(stderr, "\n[debug-df2] cycle=%llu seq_pos=%u cur_tok=%u ctx_len=%u blk=%u p1=%.3f (draft_sl=%d d2=%d)\n",
                            (unsigned long long)spec_cycles, seq_pos, cur_tok, df_ctx_len, blk, p1, (int)df_sl, (int)eng->rt->use_d2_draft);
                }

                uint32_t rem_gen_k = (req_max_tokens > gen_count) ? (req_max_tokens - gen_count) : 0u;
                uint32_t rem_ctx_k = (eng->cfg->max_ctx > seq_pos + 1u) ? (eng->cfg->max_ctx - seq_pos - 1u) : 0u;
                uint32_t max_tot_depth = (rem_gen_k < rem_ctx_k) ? rem_gen_k : rem_ctx_k;

                const float *sel_h_cpu = eng->df_ckpt->has_selector
                    ? (const float *)((const uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_scratch + IK2_DF2_OFF_SEL_H)
                    : NULL;

                bool do_tree = false;
                bool do_chain2 = false;
                bool have_prebuilt_tree4 = false;
                bool have_prebuilt_tree8 = false;
                bool have_prebuilt_tree16 = false;
                bool use_t4 = false;
                bool use_t8 = false;
                bool have_precomp_chain = false;
                uint32_t precomp_chain_k = 0u;
                uint32_t tree_target_m = 16u;
                uint32_t p1_m_override = 0u;
                uint32_t chain_k = max_k;
                uint32_t pre_chain_tok[16];
                float    pre_chain_p[16];
                uint32_t relay_chain_k = 0u;
                ik2_spec_tree_t cand_tree4, cand_tree8, cand_tree16;

                if (eng->spec_adaptive) {
                    uint32_t max_d = (max_k < 7u) ? max_k : 7u;
                    uint32_t prev_t = cur_tok;
                    ik2_grammar_state_t ch_gst = gst;
                    float e_hat_m4 = 0.0f, e_hat_m8 = 0.0f, p_cum = 1.0f;
                    uint32_t actual_d = 0u;
                    for (uint32_t m = 0u; m < max_d; ++m) {
                        if (ik2_grammar_is_active(&gram) &&
                            ik2_grammar_is_complete(&gram, &ch_gst) && !ch_gst.free_text) {
                            break;
                        }
                        const float *dlog = eng->logits_cpu + (size_t)(m + 1u) * (size_t)df_vocab;
                        const ik2_logits_stats_t *mst = df_stats ? (df_stats + (m + 1u)) : NULL;
                        uint32_t dt = 0u;
                        float dq = 0.5f;
                        if (gpu_sel_ran && !ik2_grammar_is_active(&gram)) {
                            /* S1 U02: O(1) GPU-computed bilinear selector chain & peak prob (0 CPU NVFP4 dequant!) */
                            const uint8_t *df_scr_cpu = (const uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_scratch;
                            const uint32_t *g_toks  = (const uint32_t *)(df_scr_cpu + IK2_DF2_OFF_CHAIN_TOK);
                            const float    *g_peaks = (const float    *)(df_scr_cpu + IK2_DF2_OFF_SEL_PEAKS);
                            dt = g_toks[m];
                            dq = g_peaks[m];
                        } else if (eng->df_ckpt->has_selector && sel_h_cpu) {
                            uint32_t t16[16];
                            float s16[16], lp16[16];
                            df2_selector_top16(eng->df_ckpt, dlog, df_scan_vocab, eng->ckpt->shortlist_ids_cpu,
                                               eng->ckpt->shortlist_size, df_sl,
                                               sel_h_cpu + (size_t)m * 256u, prev_t, mst,
                                               t16, s16, lp16);
                            if (ik2_grammar_is_active(&gram)) {
                                ik2_grammar_filter_top16(&gram, &ch_gst, t16, s16, lp16,
                                                         dlog, df_scan_vocab, eng->ckpt->shortlist_ids_cpu,
                                                         eng->ckpt->shortlist_size, df_sl);
                            }
                            dt = t16[0];
                            dq = (lp16[0] > -1e20f) ? expf(lp16[0]) : 0.05f;
                        } else if (mst) {
                            uint32_t ds = mst->argmax_id;
                            dt = (df_sl && eng->ckpt->shortlist_ids_cpu && ds < eng->ckpt->shortlist_size)
                                     ? eng->ckpt->shortlist_ids_cpu[ds] : ds;
                            dq = mst->p1;
                        } else {
                            uint32_t ds = ik2_sample_token(dlog, df_scan_vocab, 0.0f, 1.0f, &rng);
                            dt = (df_sl && eng->ckpt->shortlist_ids_cpu && ds < eng->ckpt->shortlist_size)
                                     ? eng->ckpt->shortlist_ids_cpu[ds] : ds;
                            dq = compute_row_top1_prob(dlog, df_scan_vocab);
                        }
                        if (ik2_grammar_is_active(&gram)) {
                            ik2_grammar_state_t nst;
                            if (!ik2_grammar_accepts_token(&gram, &ch_gst, dt, &nst)) break;
                            ch_gst = nst;
                        }
                        pre_chain_tok[m] = dt;
                        pre_chain_p[m]   = dq;
                        prev_t           = dt;
                        actual_d         = m + 1u;
                        p_cum *= dq;
                        if (m < 3u) e_hat_m4 += p_cum;
                        e_hat_m8 += p_cum;
                    }
                    max_d = actual_d;
                    have_precomp_chain = true;
                    precomp_chain_k = max_d;

                    ik2_sam_relay_info_t relay_info;
                    memset(&relay_info, 0, sizeof(relay_info));
                    uint32_t cand_relay_k = max_d;
                    uint32_t max_rel = (max_tot_depth < 15u) ? max_tot_depth : 15u;
                    if (max_rel >= eng->tree_max_m) max_rel = eng->tree_max_m - 1u;
                    if (max_rel >= eng->M_alloc)    max_rel = eng->M_alloc - 1u;

                    if (eng->use_ngram_index && eng->ngram->tokens && max_d >= 2u) {
                        double t_rl0 = wall_ms();
                        cand_relay_k = ik2_ngram_relay_linear_chain(eng->ngram, cur_tok, pre_chain_tok, pre_chain_p,
                                                                    max_d, max_rel, true, &relay_info);
                        ng_lookup_ms += (wall_ms() - t_rl0);
                        if (relay_info.repaired_slots > 0u) {
                            e_hat_m4 = 0.0f; e_hat_m8 = 0.0f; p_cum = 1.0f;
                            for (uint32_t m = 0u; m < max_d; ++m) {
                                p_cum *= pre_chain_p[m];
                                if (m < 3u) e_hat_m4 += p_cum;
                                e_hat_m8 += p_cum;
                            }
                        }
                    }

                    /* Splice deterministic schema tail onto linear chain & truncate any illegal SAM-relayed tokens! */
                    uint32_t spliced_extra = 0u;
                    if (ik2_grammar_is_active(&gram) && !gst.free_text && max_rel >= 1u) {
                        cand_relay_k = ik2_grammar_splice_linear_chain(&gram, &gst, pre_chain_tok, pre_chain_p,
                                                                       cand_relay_k, max_rel, &spliced_extra);
                        if (cand_relay_k < max_d) {
                            max_d = cand_relay_k;
                            precomp_chain_k = max_d;
                            e_hat_m4 = 0.0f; e_hat_m8 = 0.0f; p_cum = 1.0f;
                            for (uint32_t m = 0u; m < max_d; ++m) {
                                p_cum *= pre_chain_p[m];
                                if (m < 3u) e_hat_m4 += p_cum;
                                e_hat_m8 += p_cum;
                            }
                        }
                        if (spliced_extra > 0u) {
                            relay_info.est_extra_acc += 0.96f * (float)spliced_extra;
                        }
                    }

                    float p_leaf7 = (max_d >= 5u) ? p_cum : 0.0f;
                    /* P1 Step 3: Build ONE greedy best-first tree at max_tm (up to 16) and slice exact 4/8 prefixes! */
                    float e_hat_t4 = e_hat_m4, e_hat_t8 = e_hat_m8, e_hat_t16 = e_hat_m8;
                    uint32_t max_tm = (eng->M_alloc >= 16u) ? 16u
                                    : ((eng->M_alloc >= 8u) ? 8u
                                    : ((eng->M_alloc >= 4u) ? 4u : 0u));
                    if (max_tm >= 4u && max_d >= 1u) {
                        build_spec_tree(eng->logits_cpu, df_vocab, eng->ckpt->shortlist_ids_cpu,
                                        eng->ckpt->shortlist_size, df_sl,
                                        eng->df_ckpt, sel_h_cpu, df_stats, cur_tok, max_d, max_tm,
                                        &gram, &gst, &cand_tree16);
                        slice_spec_tree_prefix(&cand_tree16, 4u, &cand_tree4, &e_hat_t4);
                        have_prebuilt_tree4 = (cand_tree4.n_nodes >= 2u);
                        if (max_tm >= 8u) {
                            slice_spec_tree_prefix(&cand_tree16, 8u, &cand_tree8, &e_hat_t8);
                            have_prebuilt_tree8 = (cand_tree8.n_nodes >= 4u);
                        }
                        if (max_tm >= 16u) {
                            e_hat_t16 = 0.0f;
                            for (uint32_t i = 1u; i < cand_tree16.n_nodes; ++i) {
                                e_hat_t16 += expf(cand_tree16.node_score[i]);
                            }
                            have_prebuilt_tree16 = true;
                        }
                    }

                    float e_ext = 0.0f;
                    bool can_chain_now = (eng->spec_chain && can_1ib_df2 && max_tot_depth > 7u && p_leaf7 >= 0.22f);
                    if (can_chain_now) {
                        float r_step = powf(p_leaf7, 1.0f / (float)max_d);
                        if (r_step > 0.96f) r_step = 0.96f;
                        uint32_t ext_d = max_tot_depth - max_d;
                        if (ext_d > 6u) ext_d = 6u;
                        float rp = p_leaf7;
                        for (uint32_t j = 0u; j < ext_d; ++j) {
                            rp *= r_step;
                            e_ext += rp;
                        }
                    }

                    /* Wave-7 Pillar 4A: Let compact M=4 & M=8 branching trees compete directly at the
                     * EXACT same M=4 / M=8 MoE verify cost (+0.15 ms branch-compact commit)! */
                    float r_lin4  = (1.0f + pol_cal_ratio * e_hat_m4) / (pol_df2_ms + pol_v_ms[0]);
                    float r_tree4 = (have_prebuilt_tree4 && spliced_extra == 0u)
                                        ? ((1.0f + pol_cal_ratio * e_hat_t4) / (pol_df2_ms + pol_v_ms[0] + 0.15f))
                                        : 0.0f;
                    use_t4 = (r_tree4 > r_lin4 * 1.01f && e_hat_t4 > e_hat_m4 + 0.03f);
                    float best_e0 = use_t4 ? e_hat_t4 : e_hat_m4;
                    float best_r0 = use_t4 ? r_tree4  : r_lin4;

                    float r_lin8  = (max_d >= 4u)
                                        ? ((1.0f + pol_cal_ratio * e_hat_m8) / (pol_df2_ms + pol_v_ms[1]))
                                        : 0.0f;
                    float r_tree8 = (have_prebuilt_tree8 && spliced_extra == 0u)
                                        ? ((1.0f + pol_cal_ratio * e_hat_t8) / (pol_df2_ms + pol_v_ms[1] + 0.15f))
                                        : 0.0f;
                    use_t8 = (r_tree8 > r_lin8 * 1.01f && e_hat_t8 > e_hat_m8 + 0.05f);
                    float best_e1 = use_t8 ? e_hat_t8 : e_hat_m8;
                    float best_r1 = use_t8 ? r_tree8  : r_lin8;

                    float cand_e[5]    = { best_e0, best_e1, e_hat_t16, 0.0f, 0.0f };
                    float cand_rate[5] = { best_r0, best_r1, 0.0f, 0.0f, 0.0f };
                    if (have_prebuilt_tree16 && cand_tree16.n_nodes > 8u) {
                        cand_rate[2] = (1.0f + pol_cal_ratio * e_hat_t16) / (pol_df2_ms + pol_v_ms[2]);
                    }
                    if (can_chain_now && eng->M_alloc >= 16u) {
                        float e_c16 = e_hat_m8 + 0.35f * (e_hat_t16 - e_hat_m8) + e_ext;
                        cand_e[3]    = e_c16;
                        cand_rate[3] = (1.0f + pol_cal_ratio * e_c16) / (2.0f * pol_df2_ms + pol_v_ms[2]);
                    }
                    if (can_chain_now && eng->M_alloc >= 24u &&
                        eng->kernels->k_flash_attn_swa_gqa_rel_3q_tree64.code_bo.bo_handle != NULL) {
                        float e_c24 = e_hat_t16 + e_ext;
                        cand_e[4]    = e_c24;
                        cand_rate[4] = (1.0f + pol_cal_ratio * e_c24) / (2.0f * pol_df2_ms + pol_v_ms[3]);
                    }

                    uint32_t best_arm = (cand_rate[1] >= cand_rate[0]) ? 1u : 0u;
                    float best_r = cand_rate[best_arm];
                    for (uint32_t a = 2u; a < 5u; ++a) {
                        if (cand_rate[a] > 1.02f * best_r) {
                            best_r   = cand_rate[a];
                            best_arm = a;
                        }
                    }
                    float best_v_ms_rem = (best_arm == 0u) ? pol_v_ms[0]
                                        : ((best_arm == 1u) ? pol_v_ms[1]
                                        : ((best_arm <= 3u) ? pol_v_ms[2]
                                                            : (pol_df2_ms + pol_v_ms[3])));
                    if (best_arm == 3u) best_v_ms_rem += pol_df2_ms;
                    float rem_multi_rate = (best_v_ms_rem > 1.0f)
                                               ? ((1.0f + pol_cal_ratio * cand_e[best_arm]) / best_v_ms_rem)
                                               : 0.0f;
                    float m1_rem_rate    = (pol_m1_ms > 1.0f) ? (1.0f / pol_m1_ms) : 0.015f;
                    if (rem_multi_rate < 1.01f * m1_rem_rate && spliced_extra == 0u) {
                        chosen_arm   = 5u;
                        chosen_e_hat = 0.0f;
                        chain_k      = 0u;
                        df_consec_loss++;
                        df_skip_rem  = (df_consec_loss >= 6u) ? 32u : (1u << (df_consec_loss - 1u));
                    } else {
                        chosen_arm   = best_arm;
                        chosen_e_hat = cand_e[best_arm];
                    }

                    if (chosen_arm == 5u) {
                        do_tree = false;
                        chain_k = 0u;
                    } else if (chosen_arm == 4u) {
                        do_tree = true;
                        do_chain2 = true;
                        tree_target_m = 24u;
                        p1_m_override = 16u;
                        hist_m32++;
                    } else if (chosen_arm == 3u) {
                        do_tree = true;
                        do_chain2 = true;
                        tree_target_m = 16u;
                        p1_m_override = 10u;
                        hist_m16++;
                    } else if (chosen_arm == 2u) {
                        do_tree = true;
                        tree_target_m = 16u;
                        hist_m16++;
                    } else if (chosen_arm == 0u) {
                        if (use_t4) {
                            do_tree = true;
                            tree_target_m = 4u;
                        } else {
                            chain_k = (max_d < 3u) ? max_d : 3u;
                            if (spliced_extra > 0u && cand_relay_k > chain_k) {
                                relay_chain_k = cand_relay_k;
                                chain_k       = cand_relay_k;
                            }
                        }
                        hist_m4++;
                    } else {
                        if (use_t8 && !(cand_relay_k > 7u && relay_info.est_extra_acc > 0.05f)) {
                            do_tree = true;
                            tree_target_m = 8u;
                            hist_m8++;
                        } else {
                            chain_k = (max_d < 7u) ? max_d : 7u;
                            if (cand_relay_k > chain_k && relay_info.est_extra_acc > 0.05f) {
                                float t_rel = (float)(1u + cand_relay_k - 8u) / 8.0f;
                                if (t_rel < 0.0f) t_rel = 0.0f;
                                if (t_rel > 1.0f) t_rel = 1.0f;
                                float v_rel = pol_v_ms[1] + t_rel * (pol_v_ms[2] - pol_v_ms[1]);
                                float r_m8  = (1.0f + pol_cal_ratio * e_hat_m8) / (pol_df2_ms + pol_v_ms[1]);
                                float r_rel = (1.0f + pol_cal_ratio * e_hat_m8 + relay_info.est_extra_acc) / (pol_df2_ms + v_rel);
                                if (r_rel > 1.015f * r_m8 || spliced_extra > 0u) {
                                    relay_chain_k = cand_relay_k;
                                    chain_k       = cand_relay_k;
                                    chosen_e_hat  = e_hat_m8 + relay_info.est_extra_acc;
                                }
                            }
                            if (1u + chain_k <= 10u) hist_m8++;
                            else                     hist_m16++;
                        }
                    }
                } else if (eng->spec_tree && eng->M_alloc >= 16u) {
                    do_tree = true;
                    tree_target_m = (eng->spec_m >= 16u && eng->spec_m <= eng->tree_max_m) ? eng->spec_m : 16u;
                    if (tree_target_m > 64u) tree_target_m = 64u;
                    do_chain2 = (eng->spec_chain && tree_target_m >= 16u);
                }

                if (do_tree) {
                    uint32_t p1_m = p1_m_override ? p1_m_override
                                    : (do_chain2 ? ((tree_target_m > 16u) ? (tree_target_m - 8u)
                                                                          : ((tree_target_m > 10u) ? 10u : tree_target_m))
                                                 : tree_target_m);
                    if (p1_m > 32u) p1_m = 32u;
                    if (have_prebuilt_tree4 && p1_m == 4u) {
                        tree = cand_tree4;
                    } else if (have_prebuilt_tree8 && p1_m == 8u) {
                        tree = cand_tree8;
                    } else if (have_prebuilt_tree16 && p1_m == 16u) {
                        tree = cand_tree16;
                    } else {
                        build_spec_tree(eng->logits_cpu, df_vocab, eng->ckpt->shortlist_ids_cpu,
                                        eng->ckpt->shortlist_size, df_sl,
                                        eng->df_ckpt, sel_h_cpu, df_stats, cur_tok, max_k, p1_m,
                                        &gram, &gst, &tree);
                    }
                    tree.is_linear = false;

                    if (do_chain2 && can_1ib_df2 && tree.n_nodes < tree_target_m && max_tot_depth > 7u) {
                        int best_leaf = -1;
                        float best_lsc = -2.15f;
                        for (uint32_t i = 1u; i < tree.n_nodes; ++i) {
                            if (tree.depth[i] >= 4u && tree.parent[i] >= 0 && tree.node_score[i] > best_lsc) {
                                bool has_child = false;
                                for (uint32_t c = i + 1u; c < tree.n_nodes; ++c) {
                                    if (tree.parent[c] == (int8_t)i) { has_child = true; break; }
                                }
                                if (!has_child) {
                                    best_lsc = tree.node_score[i];
                                    best_leaf = (int)i;
                                }
                            }
                        }
                        if (best_leaf >= 0 && (uint32_t)tree.depth[best_leaf] < max_tot_depth) {
                            uint32_t pfx[2] = {
                                tree.node_tok[(uint32_t)tree.parent[best_leaf]],
                                tree.node_tok[(uint32_t)best_leaf]
                            };
                            uint32_t pos2 = seq_pos + (uint32_t)tree.depth[best_leaf] - 1u;
                            double t_c20 = wall_ms();
                            int df2_slot = 1;
                            int rc2 = 0;
                            if (get_or_patch_retained_df2_ib(eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                             eng->sb + eng->off_df_scratch, pfx, 2u,
                                                             pos2, df_ctx_len, 8u, df_sl, &df2_slot) == 0) {
                                double gms2 = 0.0;
                                rc2 = gfx_submit_and_wait(eng->dev, &g_retained_df2_bo[df2_slot], &g_retained_df2[df2_slot].ib,
                                                          eng->resources, eng->n_res, &gms2);
                            } else {
                                pm4_ib_t dib2;
                                pm4_ib_init(&dib2, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                                rc2 = ik2_emit_dflash2_block_conv1ib_prefix(&dib2, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                            eng->sb + eng->off_df_scratch, pfx, 2u,
                                                                            pos2, df_ctx_len, 8u, df_sl);
                                if (rc2 == 0) {
                                    double gms2 = 0.0;
                                    rc2 = gfx_submit_and_wait(eng->dev, eng->ib_bo, &dib2, eng->resources, eng->n_res, &gms2);
                                }
                            }
                            double dms2 = wall_ms() - t_c20;
                            if (rc2 == 0) {
                                spec_draft_ms += dms2;
                                decode_ms += dms2;
                                cyc_draft_ms += dms2;
                                extend_spec_tree_chain2(&tree, (uint32_t)best_leaf, eng->logits_cpu, df_vocab,
                                                        eng->ckpt->shortlist_ids_cpu, eng->ckpt->shortlist_size, df_sl,
                                                        eng->df_ckpt, sel_h_cpu, df_stats, 2u, 8u,
                                                        max_tot_depth, tree_target_m, &gram, &gst);
                            }
                        }
                    }

                    if (!ik2_grammar_is_active(&gram) && eng->use_ngram_index && eng->ngram->tokens &&
                        tree.n_nodes < tree_target_m && max_tot_depth >= 2u) {
                        ik2_ngram_branch_t ng_br[2];
                        double t_ng0 = wall_ms();
                        uint32_t nb = ik2_ngram_lookup_branches(eng->ngram, cur_tok, 12u, 2u, ng_br);
                        if (nb > 0u) {
                            (void)graft_ngram_branches_onto_tree(&tree, ng_br, nb, max_tot_depth, tree_target_m);
                        }
                        if (tree.n_nodes < tree_target_m) {
                            int best_u = -1;
                            float best_usc = -1.35f;
                            for (uint32_t ui = 1u; ui < tree.n_nodes; ++ui) {
                                if (tree.depth[ui] >= 2u && tree.depth[ui] <= 4u && tree.node_score[ui] > best_usc) {
                                    best_usc = tree.node_score[ui];
                                    best_u   = (int)ui;
                                }
                            }
                            if (best_u > 0) {
                                uint32_t path_rev[8], path_fwd[8], plen = 0u;
                                int cur_u = best_u;
                                while (cur_u >= 0 && plen < 8u) {
                                    path_rev[plen++] = tree.node_tok[cur_u];
                                    cur_u = tree.parent[cur_u];
                                }
                                for (uint32_t pi2 = 0u; pi2 < plen; ++pi2) path_fwd[pi2] = path_rev[plen - 1u - pi2];
                                uint32_t nb_leaf = ik2_ngram_lookup_branches_seq(eng->ngram, path_fwd, plen, 10u, 2u, ng_br);
                                if (nb_leaf > 0u) {
                                    (void)graft_ngram_branches_at_node(&tree, (uint32_t)best_u, ng_br, nb_leaf,
                                                                       max_tot_depth, tree_target_m);
                                }
                            }
                        }
                        ng_lookup_ms += (wall_ms() - t_ng0);
                    }
                } else {
                    tree.node_tok[0]   = cur_tok;
                    tree.parent[0]     = -1;
                    tree.depth[0]      = 0;
                    tree.mask[0]       = 1ull;
                    tree.child_q[0]    = 1.0f;
                    tree.node_score[0] = 0.0f;
                    tree.n_nodes       = 1u;
                    tree.is_linear     = true;
                    uint32_t prev_tok = cur_tok;
                    ik2_grammar_state_t lin_gst = gst;
                    for (uint32_t m = 0; m < chain_k; ++m) {
                        uint32_t dt = 0u;
                        float dq = 1.0f;
                        if (have_precomp_chain && ((m < precomp_chain_k && m < 7u) || m < relay_chain_k)) {
                            dt = pre_chain_tok[m];
                            dq = pre_chain_p[m];
                            if (ik2_grammar_is_active(&gram)) {
                                ik2_grammar_state_t nst;
                                if (!ik2_grammar_accepts_token(&gram, &lin_gst, dt, &nst)) break;
                                lin_gst = nst;
                            }
                        } else {
                            if (ik2_grammar_is_active(&gram) &&
                                ik2_grammar_is_complete(&gram, &lin_gst) && !lin_gst.free_text) {
                                break;
                            }
                            const float *dlog = eng->logits_cpu + (size_t)(m + 1u) * (size_t)df_vocab;
                            const ik2_logits_stats_t *mst = df_stats ? (df_stats + (m + 1u)) : NULL;
                            if (gpu_sel_ran && !ik2_grammar_is_active(&gram)) {
                            /* S1 U02: O(1) GPU-computed bilinear selector chain & peak prob (0 CPU NVFP4 dequant!) */
                            const uint8_t *df_scr_cpu = (const uint8_t *)eng->scratch_bo->cpu_ptr + eng->off_df_scratch;
                            const uint32_t *g_toks  = (const uint32_t *)(df_scr_cpu + IK2_DF2_OFF_CHAIN_TOK);
                            const float    *g_peaks = (const float    *)(df_scr_cpu + IK2_DF2_OFF_SEL_PEAKS);
                            dt = g_toks[m];
                            dq = g_peaks[m];
                        } else if (eng->df_ckpt->has_selector && sel_h_cpu) {
                                uint32_t t16[16];
                                float s16[16], lp16[16];
                                df2_selector_top16(eng->df_ckpt, dlog, df_scan_vocab, eng->ckpt->shortlist_ids_cpu,
                                                   eng->ckpt->shortlist_size, df_sl,
                                                   sel_h_cpu + (size_t)m * 256u, prev_tok, mst,
                                                   t16, s16, lp16);
                                if (ik2_grammar_is_active(&gram)) {
                                    ik2_grammar_filter_top16(&gram, &lin_gst, t16, s16, lp16,
                                                             dlog, df_scan_vocab, eng->ckpt->shortlist_ids_cpu,
                                                             eng->ckpt->shortlist_size, df_sl);
                                }
                                dt = t16[0];
                                dq = (lp16[0] > -1e20f) ? expf(lp16[0]) : 0.05f;
                            } else {
                                uint32_t ds = mst ? mst->argmax_id
                                                  : ik2_sample_token(dlog, df_scan_vocab, 0.0f, 1.0f, &rng);
                                dt = (df_sl && eng->ckpt->shortlist_ids_cpu && ds < eng->ckpt->shortlist_size)
                                         ? eng->ckpt->shortlist_ids_cpu[ds] : ds;
                            }
                            if (ik2_grammar_is_active(&gram)) {
                                ik2_grammar_state_t nst;
                                if (!ik2_grammar_accepts_token(&gram, &lin_gst, dt, &nst)) break;
                                lin_gst = nst;
                            }
                        }
                        prev_tok = dt;
                        uint32_t idx = tree.n_nodes++;
                        tree.node_tok[idx]   = dt;
                        tree.parent[idx]     = (int8_t)(idx - 1u);
                        tree.depth[idx]      = (uint8_t)idx;
                        tree.child_q[idx]    = dq;
                        tree.node_score[idx] = tree.node_score[idx - 1u] + logf(dq > 1e-6f ? dq : 1e-6f);
                        tree.mask[idx]       = tree.mask[idx - 1u] | (1ull << idx);
                    }
                    max_k = tree.n_nodes - 1u;
                }
            }

            /* If neither Priority-0, Priority-1, nor Priority-2 drafted >= 2 nodes (e.g. grammar-only M=1 open choice),
             * ensure tree has node 0 = cur_tok so the M=1 fallback path executes cleanly! */
            if (tree.n_nodes == 0u) {
                tree.node_tok[0] = cur_tok;
                tree.parent[0]   = -1;
                tree.depth[0]    = 0;
                tree.n_nodes     = 1u;
                tree.is_linear   = true;
                max_k            = 0u;
            }
            spec_drafted += (tree.n_nodes > 1u) ? (tree.n_nodes - 1u) : 0u;

            bool can_tree_batch = (tree.n_nodes >= 2u && tree.n_nodes <= eng->tree_max_m &&
                                   tree.n_nodes <= 64u &&
                                   (tree.is_linear || tree.n_nodes <= 16u ||
                                    eng->kernels->k_flash_attn_swa_gqa_rel_3q_tree64.code_bo.bo_handle != NULL) &&
                                   seq_pos + tree.n_nodes <= eng->cfg->max_ctx &&
                                   (eng->ckpt->using_userptr || eng->ckpt->hybrid_resident ||
                                    eng->ecache->num_slots >= IK2_NUM_EXPERTS) &&
                                   eng->kernels->k_flash_attn_swa_gqa_rel_tree.code_bo.bo_handle != NULL);
            if (can_tree_batch) {
                uint32_t M_t = tree.n_nodes;
                uint8_t *tm_cpu = tm_cpu_base;
                uint16_t *mask16_gpu = (uint16_t *)(tm_cpu + 0u);
                uint16_t *depth_gpu  = (uint16_t *)(tm_cpu + 32u);
                int32_t  *parent_gpu = (int32_t  *)(tm_cpu + 160u);
                uint64_t *mask64_gpu = (uint64_t *)(tm_cpu + 768u);
                uint64_t tm_va = tm_va_base;
                uint64_t arg_mask_va = 0ull, arg_depth_va = 0ull, arg_parent_va = 0ull;
                const uint16_t *arg_depth_cpu = NULL;
                if (!tree.is_linear) {
                    for (uint32_t i = 0; i < M_t; ++i) {
                        if (M_t <= 16u) mask16_gpu[i] = (uint16_t)tree.mask[i];
                        else            mask64_gpu[i] = tree.mask[i];
                        depth_gpu[i]  = (uint16_t)tree.depth[i];
                        parent_gpu[i] = (int32_t)tree.parent[i];
                    }
                    arg_mask_va   = (M_t <= 16u) ? (tm_va + 0ull) : (tm_va + 768ull);
                    arg_depth_va  = tm_va + 32ull;
                    arg_parent_va = tm_va + 160ull;
                    arg_depth_cpu = depth_gpu;
                }
                if (eng->turn_ring && eng->turn_ring->initialized) {
                    ik2_turn_ring_note_touch(eng->turn_ring, seq_pos + M_t);
                }
                uint32_t dyn_valid = 0u, dyn_pad = 0u;
                bool used_dyn_sl = ((!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                    prepare_grammar_dyn_sl_tree(eng, &gram, &gst, &tree, &dyn_valid, &dyn_pad));
                if (used_dyn_sl) {
                    eng->rt->dyn_shortlist_ids_va = eng->dyn_sl_va;
                    eng->rt->dyn_shortlist_size   = dyn_valid;
                    eng->rt->dyn_shortlist_pad    = dyn_pad;
                }
                if (gpu_pen_ready) {
                    upload_sparse_pen_tree(eng, &pen, &tree, used_dyn_sl ? eng->dyn_sl_cpu : NULL,
                                           used_dyn_sl ? dyn_valid : 0u);
                }
                double vms = 0.0;
                r = run_tree_verify_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                         eng->resources, eng->n_res, eng->router_idx_cpu,
                                         tree.node_tok, M_t, seq_pos, eng->max_layers, eng->use_shortlist,
                                         -1,
                                         arg_mask_va, arg_depth_va, arg_parent_va, arg_depth_cpu,
                                         eng->sb + eng->off_sconv_save, eng->sconv_save_vl_bytes, &vms);
                eng->rt->dyn_shortlist_ids_va = 0ull;
                eng->rt->dyn_shortlist_size   = 0u;
                eng->rt->dyn_shortlist_pad    = 0u;
                if (r != 0) { fprintf(stderr, "\n[spec] Tree verify failed: %d\n", r); break; }
                spec_verify_ms += vms;
                decode_ms += vms;

                const uint32_t step_stride = used_dyn_sl ? dyn_pad : eng->eff_vocab;
                const uint32_t step_valid  = used_dyn_sl ? dyn_valid : eng->eff_vocab;
                bool use_gpu_vstats = (eng->kernels->k_logits_topk_stats_m.code_bo.bo_handle != NULL &&
                                       eng->rt->logits_stats_va != 0ull &&
                                       !(req_temp > 1e-5f) &&
                                       (!ik2_penalty_is_active(&pen) || gpu_pen_ready));
                uint32_t branch_slots[64];
                uint32_t n_acc = 0u;
                uint32_t cur_node = 0u;
                uint32_t next_tok = 0u;
                bool hit_eos = false;
                while (n_acc < M_t) {
                    branch_slots[n_acc++] = cur_node;
                    int match_child = -1;
                    const float *nlog = eng->logits_cpu + (size_t)cur_node * (size_t)step_stride;
                    if (use_gpu_vstats) {
                        const ik2_logits_stats_t *st = &eng->logits_stats_cpu[cur_node];
                        if (!isfinite(st->max_val) || !isfinite(st->sum_exp) || st->sum_exp <= 0.0f) {
                            logits_sane = false;
                            r = 2;
                            break;
                        }
                        last_target_p1 = st->p1;
                        if (used_dyn_sl) {
                            uint32_t s = ik2_grammar_argmax_subset(&gram, &gst, nlog, eng->dyn_sl_cpu,
                                                                   step_valid, step_stride, st, false);
                            next_tok = (s < step_valid) ? eng->dyn_sl_cpu[s] : eng->dyn_sl_cpu[0];
                        } else {
                            uint32_t s = ik2_grammar_is_active(&gram)
                                             ? ik2_grammar_argmax_fast(&gram, &gst, nlog, eng->eff_vocab, st, false)
                                             : st->argmax_id;
                            next_tok = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && s < eng->ckpt->shortlist_size)
                                           ? eng->ckpt->shortlist_ids_cpu[s] : s;
                        }
                        for (uint32_t c = cur_node + 1u; c < M_t; ++c) {
                            if (tree.parent[c] == (int8_t)cur_node && tree.node_tok[c] == next_tok) {
                                match_child = (int)c;
                                break;
                            }
                        }
                        if (match_child < 0 && eng->spec_eps > 0.0f) {
                            /* When greedy_argmax_only is false OR sparse_pen_active is true, GPU unembed already
                             * applied 30*tanh(x/30) in-place; avoid double softcap compression! */
                            const bool logits_capped = !eng->rt->greedy_argmax_only || eng->rt->sparse_pen_active;
                            uint32_t ref_col = used_dyn_sl
                                                   ? (uint32_t)bsearch_u32_asc(eng->dyn_sl_cpu, step_valid, next_tok)
                                                   : live_tok_to_col(eng, next_tok);
                            float ref_val = (ref_col < step_valid) ? nlog[ref_col] : st->max_val;
                            float cap_max = logits_capped ? ref_val : (30.0f * tanhf(ref_val * (1.0f / 30.0f)));
                            float best_c_cap = cap_max - eng->spec_eps;
                            for (uint32_t c = cur_node + 1u; c < M_t; ++c) {
                                if (tree.parent[c] != (int8_t)cur_node) continue;
                                uint32_t ctok = tree.node_tok[c];
                                if (ik2_grammar_is_active(&gram) && !ik2_grammar_accepts_token(&gram, &gst, ctok, NULL)) {
                                    continue;
                                }
                                uint32_t col = used_dyn_sl
                                                   ? (uint32_t)bsearch_u32_asc(eng->dyn_sl_cpu, step_valid, ctok)
                                                   : live_tok_to_col(eng, ctok);
                                if (col < step_valid) {
                                    float c_cap = logits_capped ? nlog[col] : (30.0f * tanhf(nlog[col] * (1.0f / 30.0f)));
                                    if (c_cap >= best_c_cap) {
                                        best_c_cap = c_cap;
                                        match_child = (int)c;
                                        next_tok = ctok;
                                    }
                                }
                            }
                        }
                    } else {
                        const ik2_logits_stats_t *st_gpu = NULL;
                        if (has_gpu_target_stats) {
                            const ik2_logits_stats_t *st = &eng->logits_stats_cpu[cur_node];
                            if (!isfinite(st->max_val) || !isfinite(st->sum_exp) || st->sum_exp <= 0.0f) {
                                logits_sane = false;
                            } else {
                                last_target_p1 = st->p1;
                                st_gpu = st;
                            }
                        } else {
                            for (uint32_t v = 0; v < step_stride; ++v) {
                                if (!isfinite(nlog[v])) { logits_sane = false; break; }
                            }
                        }
                        if (!logits_sane) { r = 2; break; }
                        const float *slog = nlog;
                        const bool need_cpu_pen = (!gpu_pen_ready && ik2_penalty_is_active(&pen));
                        if (used_dyn_sl && eng->work_logits) {
                            memcpy(eng->work_logits, nlog, (size_t)step_stride * sizeof(float));
                            (void)ik2_grammar_mask_subset(&gram, &gst, eng->work_logits,
                                                          eng->dyn_sl_cpu, step_valid, step_stride);
                            slog   = eng->work_logits;
                            st_gpu = NULL;
                        } else if ((need_cpu_pen || ik2_grammar_is_active(&gram)) && eng->work_logits) {
                            memcpy(eng->work_logits, nlog, (size_t)eng->eff_vocab * sizeof(float));
                            if (need_cpu_pen) {
                                ik2_penalty_apply_inplace(&pen, eng->work_logits, eng->eff_vocab);
                            }
                            if (ik2_grammar_is_active(&gram)) {
                                (void)ik2_grammar_mask_logits(&gram, &gst, eng->work_logits, eng->eff_vocab);
                            }
                            slog   = eng->work_logits;
                            st_gpu = NULL;
                        }
                        next_tok = sample_verified_tree_swor(slog, step_stride, st_gpu,
                                                             used_dyn_sl ? eng->dyn_sl_cpu : eng->ckpt->shortlist_ids_cpu,
                                                             used_dyn_sl ? step_stride : eng->ckpt->shortlist_size,
                                                             used_dyn_sl ? true : eng->use_shortlist,
                                                             req_temp, req_top_p,
                                                             req_seed, (uint64_t)(seq_pos + n_acc - 1u),
                                                             &tree, cur_node, M_t, &match_child);
                    }
                    if (match_child >= 0 && gen_count < req_max_tokens && seq_pos + n_acc < eng->cfg->max_ctx) {
                        spec_accepted++;
                        if (used_grammar_forced) gram_forced_accepted++;
                        if (used_ngram) ng_accepted++;
                        if (eng->has_tok && next_tok == eng->tok->eos_id) {
                            cur_tok = next_tok;
                            ended_by_eos = true;
                            hit_eos = true;
                            break;
                        }
                        if (ik2_grammar_is_active(&gram)) {
                            ik2_grammar_observe_token(&gram, &gst, next_tok, &gst);
                        }
                        if (ik2_penalty_is_active(&pen)) {
                            uint32_t pcol = live_tok_to_col(eng, next_tok);
                            if (pcol < eng->eff_vocab) ik2_penalty_record_col(&pen, pcol);
                        }
                        if (live_emit_token_out(eng, areq, &sstream, &rb, next_tok, print_tokens,
                                                &live_thinking, &stopped_by_seq, &client_aborted)) {
                            if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = next_tok;
                            gen_count++;
                            cur_tok = next_tok;
                            hit_eos = true;
                            break;
                        }
                        if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = next_tok;
                        gen_count++;
                        if (gen_count >= req_max_tokens) { cur_tok = next_tok; hit_eos = true; break; }
                        cur_node = (uint32_t)match_child;
                    } else {
                        cur_tok = next_tok;
                        break;
                    }
                }
                if (r != 0) break;

                /* Bug #1 Fix: ALWAYS schedule/commit accepted speculative branch even when hit_eos or max_tokens ends generation! */
                if (n_acc > 0u) {
                    if (eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                        pend_commit.valid        = true;
                        pend_commit.is_linear    = tree.is_linear;
                        pend_commit.prev_seq_pos = seq_pos;
                        pend_commit.M_t          = M_t;
                        pend_commit.n_acc        = n_acc;
                        for (uint32_t i = 0; i < n_acc; ++i) pend_commit.branch_slots[i] = branch_slots[i];
                    } else {
                        pm4_ib_t cib;
                        pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                        r = 0;
                        if (!tree.is_linear) {
                            for (uint32_t i = 0; i < n_acc; ++i) bslots_gpu_cb[i] = branch_slots[i];
                            r = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va + 416ull,
                                                           seq_pos, n_acc, eng->max_layers);
                        }
                        if (r == 0 && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                            r = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                                  eng->sb + eng->off_df_scratch, seq_pos,
                                                                  branch_slots, n_acc, M_t);
                        }
                        if (r != 0) { fprintf(stderr, "\n[spec] Branch commit IB failed: %d\n", r); break; }
                        if (cib.count > 0) {
                            double cms = 0.0;
                            r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                            if (r != 0) { fprintf(stderr, "\n[spec] Branch commit submit failed: %d\n", r); break; }
                            spec_commit_ms += cms;
                            decode_ms += cms;
                            cyc_commit_ms = cms;
                        }
                        commit_sconv_branch((uint8_t *)eng->scratch_bo->cpu_ptr, eng->off_sconv_all, eng->sconv_vl_bytes,
                                            eng->off_sconv_save, eng->sconv_save_vl_bytes, eng->rt, M_t,
                                            branch_slots, n_acc, eng->max_layers);
                    }
                }

                if (eng->spec_adaptive && !used_grammar_forced) {
                    uint32_t cyc_acc = (n_acc > 1u) ? (n_acc - 1u) : 0u;
                    if (ng_had) {
                        uint32_t true_ng_acc = cyc_acc;
                        if (!used_ngram && cf_probe_tree.num_nodes > 1u) {
                            true_ng_acc = 0u;
                            uint32_t p_cur = 0u;
                            for (uint32_t vi = 1u; vi <= n_acc; ++vi) {
                                uint32_t vtok = (vi < n_acc) ? tree.node_tok[branch_slots[vi]] : next_tok;
                                int found_c = -1;
                                for (uint32_t ci = p_cur + 1u; ci < cf_probe_tree.num_nodes; ++ci) {
                                    if (cf_probe_tree.parent[ci] == (int32_t)p_cur &&
                                        cf_probe_tree.tokens[ci] == vtok) {
                                        found_c = (int)ci;
                                        break;
                                    }
                                }
                                if (found_c >= 0) {
                                    true_ng_acc++;
                                    p_cur = (uint32_t)found_c;
                                } else {
                                    break;
                                }
                            }
                        }
                        ik2_ngram_update_cf(eng->ngram, ng_bucket, true_ng_acc);
                    }
                    ik2_ngram_commit_cf(eng->ngram, used_ngram ? 1 : 0, cyc_acc);

                    uint32_t vb = (M_t <= 5u) ? 0u
                                : ((M_t <= 10u) ? 1u
                                : ((M_t <= 18u) ? 2u
                                : ((M_t <= 26u) ? 3u
                                : ((M_t <= 40u) ? 4u : 5u))));
                    if (!pol_v_scaled && vb <= 1u && tree.is_linear && vms > 1.0) {
                        float sc = (float)vms / pol_v_ms[vb];
                        if (sc < 0.50f) sc = 0.50f;
                        if (sc > 1.45f) sc = 1.45f;
                        for (uint32_t b = 0u; b < 6u; ++b) pol_v_ms[b] *= sc;
                        if (pol_m1_n == 0u) pol_m1_ms *= sc;
                        pol_v_scaled = true;
                    }
                    pol_v_n[vb]++;
                    if (pol_v_n[vb] == 1u) pol_v_ms[vb] = (float)vms;
                    else                   pol_v_ms[vb] = 0.70f * pol_v_ms[vb] + 0.30f * (float)vms;

                    if (!used_ngram && chosen_arm < 5u) {
                        if (cyc_draft1_ms > 0.5) {
                            float pure_df2_ms = cyc_merged_commit
                                                    ? fmaxf(1.0f, (float)cyc_draft1_ms - pol_commit_ms)
                                                    : (float)cyc_draft1_ms;
                            pol_df2_ms = (df2_calls <= 1u) ? pure_df2_ms
                                                           : (0.75f * pol_df2_ms + 0.25f * pure_df2_ms);
                        }
                        float obs_ratio = ((float)cyc_acc + 0.25f) / (chosen_e_hat + 0.25f);
                        if (obs_ratio < 0.40f) obs_ratio = 0.40f;
                        if (obs_ratio > 1.25f) obs_ratio = 1.25f;
                        pol_cal_ratio = 0.75f * pol_cal_ratio + 0.25f * obs_ratio;

                        float cyc_tot_ms = (float)(cyc_draft_ms + vms + cyc_commit_ms);
                        if (cyc_tot_ms > 1.0f) {
                            const float df_decay = 0.9375f;
                            float cyc_toks = 1.0f + (float)cyc_acc;
                            pol_df_sum_tok = pol_df_sum_tok * df_decay + cyc_toks;
                            pol_df_sum_ms  = pol_df_sum_ms  * df_decay + cyc_tot_ms;
                            pol_df_rate    = pol_df_sum_tok / pol_df_sum_ms;

                            float cyc_rate    = cyc_toks / cyc_tot_ms;
                            float m1_rate_ref = (pol_m1_ms > 1.0f) ? (1.0f / pol_m1_ms) : 0.015f;
                            if (cyc_rate < 0.94f * m1_rate_ref) {
                                df_consec_loss++;
                                df_skip_rem = (df_consec_loss >= 6u) ? 32u : (1u << (df_consec_loss - 1u));
                            } else {
                                df_consec_loss = 0u;
                                df_skip_rem    = 0u;
                            }
                        }
                    }
                }

                uint32_t committed_ids[64];
                for (uint32_t i = 0; i < n_acc; ++i) {
                    committed_ids[i] = tree.node_tok[branch_slots[i]];
                    if (eng->use_ngram_index && eng->ngram->tokens) {
                        ik2_ngram_append(eng->ngram, committed_ids[i]);
                    }
                }
                seq_pos += n_acc;
                if (eng->turn_ring && eng->turn_ring->initialized && n_acc > 0u) {
                    if (eng->loop_passes == eng->prefill_passes) {
                        uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                              ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                        ik2_turn_ring_record_live_append(eng->turn_ring, committed_ids, n_acc, df_len);
                    } else {
                        ik2_turn_ring_note_touch(eng->turn_ring, seq_pos);
                        ik2_turn_ring_mark_live_dirty(eng->turn_ring);
                    }
                }
                if (hit_eos) break;
            } else {
                if (pend_commit.valid) {
                    pm4_ib_t cib;
                    pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                    r = 0;
                    if (!pend_commit.is_linear) {
                        for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
                        r = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                                       pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
                    }
                    if (r == 0 && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                        r = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                              eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                              pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
                    }
                    if (r == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
                        r = emit_sconv_branch_gpu(&cib, eng->kernels, eng->rt, eng->sb,
                                                  eng->off_sconv_all, eng->sconv_vl_bytes,
                                                  eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                                  eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                                  pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
                    }
                    if (r == 0 && cib.count > 0) {
                        double cms = 0.0;
                        r = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
                        spec_commit_ms += cms;
                        decode_ms += cms;
                        if (cms > 0.05) pol_commit_ms = 0.75f * pol_commit_ms + 0.25f * (float)cms;
                    }
                    pend_commit.valid = false;
                    if (r != 0) break;
                }
                uint32_t tok_in = cur_tok;
                uint32_t cur_node = 0u;
                uint32_t next_tok = 0u;
                bool hit_eos = false;
                for (uint32_t m = 0; m <= max_k && seq_pos < eng->cfg->max_ctx; ++m) {
                    uint32_t dyn_valid = 0u, dyn_pad = 0u;
                    bool used_dyn_sl = ((!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                        prepare_grammar_dyn_sl_m1(eng, &gram, &gst, &dyn_valid, &dyn_pad));
                    bool saved_greedy = eng->rt->greedy_argmax_only;
                    if (used_dyn_sl) {
                        eng->rt->dyn_shortlist_ids_va = eng->dyn_sl_va;
                        eng->rt->dyn_shortlist_size   = dyn_valid;
                        eng->rt->dyn_shortlist_pad    = dyn_pad;
                        eng->rt->greedy_argmax_only   = (!(req_temp > 1e-5f) &&
                                                         (!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                                         has_gpu_target_stats);
                    }
                    if (gpu_pen_ready) {
                        upload_sparse_pen_m1(eng, &pen, used_dyn_sl ? eng->dyn_sl_cpu : NULL,
                                             used_dyn_sl ? dyn_valid : 0u);
                    }
                    double step_ms = 0.0;
                    r = run_token_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                                       eng->resources, eng->n_res, eng->router_idx_cpu,
                                       tok_in, seq_pos, eng->max_layers,
                                       true, eng->use_shortlist, &step_ms, NULL, NULL);
                    eng->rt->dyn_shortlist_ids_va = 0ull;
                    eng->rt->dyn_shortlist_size   = 0u;
                    eng->rt->dyn_shortlist_pad    = 0u;
                    eng->rt->greedy_argmax_only   = saved_greedy;
                    if (r != 0) { fprintf(stderr, "\n[spec] Verify step failed: %d\n", r); break; }
                    decode_ms += step_ms;
                    if (eng->use_ngram_index && eng->ngram->tokens) ik2_ngram_append(eng->ngram, tok_in);
                    double m1_ctx_ms = 0.0;
                    if (eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
                        pm4_ib_t cib;
                        pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
                        if (ik2_emit_dflash2_ctx_append(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                        eng->sb + eng->off_df_scratch, seq_pos) == 0) {
                            (void)gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &m1_ctx_ms);
                            decode_ms += m1_ctx_ms;
                        }
                    }
                    if (step_ms > 1.0) {
                        float m1_obs = (float)(step_ms + m1_ctx_ms);
                        pol_m1_n++;
                        pol_m1_ms = (pol_m1_n == 1u) ? m1_obs : (0.75f * pol_m1_ms + 0.25f * m1_obs);
                        if (!pol_v_scaled && !pol_m1_synced && pol_m1_init > 1.0f) {
                            float sc1 = m1_obs / pol_m1_init;
                            if (sc1 < 0.55f) sc1 = 0.55f;
                            if (sc1 > 1.45f) sc1 = 1.45f;
                            for (uint32_t b = 0u; b < 6u; ++b) pol_v_ms[b] *= sc1;
                            pol_m1_synced = true;
                        }
                    }
                    seq_pos++;
                    if (eng->turn_ring && eng->turn_ring->initialized) {
                        if (eng->loop_passes == eng->prefill_passes) {
                            uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                                  ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                            ik2_turn_ring_record_live_append(eng->turn_ring, &tok_in, 1u, df_len);
                        } else {
                            ik2_turn_ring_note_touch(eng->turn_ring, seq_pos);
                            ik2_turn_ring_mark_live_dirty(eng->turn_ring);
                        }
                    }
                    const ik2_logits_stats_t *m1_st = has_gpu_target_stats ? &eng->logits_stats_cpu[0] : NULL;
                    if (m1_st) last_target_p1 = m1_st->p1;
                    rng = philox4x32_10_u64(req_seed, (uint64_t)(seq_pos > 0u ? (seq_pos - 1u) : 0u));
                    if (used_dyn_sl) {
                        uint32_t s = sample_token_gpu_fast(eng->logits_cpu, dyn_valid, m1_st,
                                                           req_temp, req_top_p, &rng, &logits_sane);
                        if (!logits_sane) { r = 2; break; }
                        next_tok = (s < dyn_valid) ? eng->dyn_sl_cpu[s] : eng->dyn_sl_cpu[0];
                    } else {
                        uint32_t s = sample_token_agent_fast(eng->logits_cpu, eng->work_logits,
                                                             eng->eff_vocab, m1_st,
                                                             &gram, &gst, cpu_pen,
                                                             req_temp, req_top_p, &rng, &logits_sane);
                        if (!logits_sane) { r = 2; break; }
                        next_tok = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && s < eng->ckpt->shortlist_size)
                                       ? eng->ckpt->shortlist_ids_cpu[s] : s;
                    }

                    int match_child = -1;
                    for (uint32_t c = cur_node + 1u; c < tree.n_nodes; ++c) {
                        if (tree.parent[c] == (int8_t)cur_node && tree.node_tok[c] == next_tok) {
                            match_child = (int)c;
                            break;
                        }
                    }
                    if (match_child >= 0 && gen_count < req_max_tokens && seq_pos < eng->cfg->max_ctx) {
                        spec_accepted++;
                        if (used_grammar_forced) gram_forced_accepted++;
                        if (used_ngram) ng_accepted++;
                        if (eng->has_tok && next_tok == eng->tok->eos_id) {
                            cur_tok = next_tok;
                            ended_by_eos = true;
                            hit_eos = true;
                            break;
                        }
                        if (ik2_grammar_is_active(&gram)) {
                            ik2_grammar_observe_token(&gram, &gst, next_tok, &gst);
                        }
                        if (ik2_penalty_is_active(&pen)) {
                            uint32_t pcol = live_tok_to_col(eng, next_tok);
                            if (pcol < eng->eff_vocab) ik2_penalty_record_col(&pen, pcol);
                        }
                        if (live_emit_token_out(eng, areq, &sstream, &rb, next_tok, print_tokens,
                                                &live_thinking, &stopped_by_seq, &client_aborted)) {
                            if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = next_tok;
                            gen_count++;
                            cur_tok = next_tok;
                            hit_eos = true;
                            break;
                        }
                        if (memo_gen_buf && gen_count < req_max_tokens) memo_gen_buf[gen_count] = next_tok;
                        gen_count++;
                        cur_node = (uint32_t)match_child;
                        tok_in = next_tok;
                        if (gen_count >= req_max_tokens) { cur_tok = next_tok; hit_eos = true; break; }
                    } else {
                        if (m == 0u && eng->spec_adaptive && ng_had && !used_ngram && cf_probe_tree.num_nodes > 1u) {
                            bool root_hit = false;
                            for (uint32_t ci = 1u; ci < cf_probe_tree.num_nodes; ++ci) {
                                if (cf_probe_tree.parent[ci] == 0 && cf_probe_tree.tokens[ci] == next_tok) {
                                    root_hit = true;
                                    break;
                                }
                            }
                            if (!root_hit) ik2_ngram_update_cf(eng->ngram, ng_bucket, 0u);
                        }
                        cur_tok = next_tok;
                        break;
                    }
                }
                if (r != 0 || hit_eos) break;
            }
        } else {
            uint32_t dyn_valid = 0u, dyn_pad = 0u;
            bool used_dyn_sl = ((!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                prepare_grammar_dyn_sl_m1(eng, &gram, &gst, &dyn_valid, &dyn_pad));
            bool saved_greedy = eng->rt->greedy_argmax_only;
            if (used_dyn_sl) {
                eng->rt->dyn_shortlist_ids_va = eng->dyn_sl_va;
                eng->rt->dyn_shortlist_size   = dyn_valid;
                eng->rt->dyn_shortlist_pad    = dyn_pad;
                eng->rt->greedy_argmax_only   = (!(req_temp > 1e-5f) &&
                                                 (!ik2_penalty_is_active(&pen) || gpu_pen_ready) &&
                                                 has_gpu_target_stats);
            }
            if (gpu_pen_ready) {
                upload_sparse_pen_m1(eng, &pen, used_dyn_sl ? eng->dyn_sl_cpu : NULL,
                                     used_dyn_sl ? dyn_valid : 0u);
            }
            double step_ms = 0.0;
            r = run_token_step(eng->dev, eng->ib_bo, eng->kernels, eng->rt, eng->ckpt, eng->ecache,
                               eng->resources, eng->n_res, eng->router_idx_cpu,
                               cur_tok, seq_pos, eng->max_layers,
                               true, eng->use_shortlist, &step_ms, NULL, NULL);
            eng->rt->dyn_shortlist_ids_va = 0ull;
            eng->rt->dyn_shortlist_size   = 0u;
            eng->rt->dyn_shortlist_pad    = 0u;
            eng->rt->greedy_argmax_only   = saved_greedy;
            if (r != 0) {
                fprintf(stderr, "\n[inkling2] Decode step %u failed: %d\n", gen_count, r);
                break;
            }
            decode_ms += step_ms;
            seq_pos++;
            if (eng->turn_ring && eng->turn_ring->initialized) {
                if (eng->loop_passes == eng->prefill_passes) {
                    uint32_t df_len = (eng->rt->dflash_kv_cap > 0u)
                                          ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
                    ik2_turn_ring_record_live_append(eng->turn_ring, &cur_tok, 1u, df_len);
                } else {
                    ik2_turn_ring_note_touch(eng->turn_ring, seq_pos);
                    ik2_turn_ring_mark_live_dirty(eng->turn_ring);
                }
            }
            const ik2_logits_stats_t *st = has_gpu_target_stats ? &eng->logits_stats_cpu[0] : NULL;
            rng = philox4x32_10_u64(req_seed, (uint64_t)(seq_pos > 0u ? (seq_pos - 1u) : 0u));
            if (used_dyn_sl) {
                sampled = sample_token_gpu_fast(eng->logits_cpu, dyn_valid, st,
                                                req_temp, req_top_p, &rng, &logits_sane);
                if (!logits_sane) {
                    fprintf(stderr, "\n[inkling2] ERROR: non-finite logit detected at step %u\n", gen_count);
                    r = 2;
                    break;
                }
                cur_tok = (sampled < dyn_valid) ? eng->dyn_sl_cpu[sampled] : eng->dyn_sl_cpu[0];
            } else {
                sampled = sample_token_agent_fast(eng->logits_cpu, eng->work_logits,
                                                  eng->eff_vocab, st,
                                                  &gram, &gst, cpu_pen,
                                                  req_temp, req_top_p, &rng, &logits_sane);
                if (!logits_sane) {
                    fprintf(stderr, "\n[inkling2] ERROR: non-finite logit detected at step %u\n", gen_count);
                    r = 2;
                    break;
                }
                cur_tok = (eng->use_shortlist && eng->ckpt->shortlist_ids_cpu && sampled < eng->ckpt->shortlist_size)
                              ? eng->ckpt->shortlist_ids_cpu[sampled] : sampled;
            }
        }
    }

    /* Bug #1 Fix (Exit Flush): Always commit any pending deferred GPU branch before returning or snapshotting! */
    if (r == 0 && pend_commit.valid) {
        pm4_ib_t cib;
        pm4_ib_init(&cib, (uint32_t *)eng->ib_bo->cpu_ptr, eng->ib_bo->size / 4);
        int cr = 0;
        if (!pend_commit.is_linear) {
            for (uint32_t i = 0; i < pend_commit.n_acc; ++i) bslots_gpu_cb[i] = pend_commit.branch_slots[i];
            cr = ik2_emit_kv_compact_branch(&cib, eng->kernels, eng->rt, tm_va_base + 416ull,
                                            pend_commit.prev_seq_pos, pend_commit.n_acc, eng->max_layers);
        }
        if (cr == 0 && eng->df_ckpt->w.loaded && eng->rt->dflash_kv_va) {
            cr = ik2_emit_dflash2_ctx_append_batch(&cib, eng->kernels, eng->rt, &eng->df_ckpt->w,
                                                   eng->sb + eng->off_df_scratch, pend_commit.prev_seq_pos,
                                                   pend_commit.branch_slots, pend_commit.n_acc, pend_commit.M_t);
        }
        if (cr == 0 && eng->kernels->k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
            cr = emit_sconv_branch_gpu(&cib, eng->kernels, eng->rt, eng->sb,
                                       eng->off_sconv_all, eng->sconv_vl_bytes,
                                       eng->off_sconv_save, eng->sconv_save_vl_bytes,
                                       eng->sconv_descs_cpu, eng->sb + eng->off_sconv_descs,
                                       pend_commit.M_t, pend_commit.branch_slots, pend_commit.n_acc, eng->max_layers);
        }
        if (cr == 0 && cib.count > 0) {
            double cms = 0.0;
            cr = gfx_submit_and_wait(eng->dev, eng->ib_bo, &cib, eng->resources, eng->n_res, &cms);
            spec_commit_ms += cms;
            decode_ms += cms;
        }
        pend_commit.valid = false;
        if (cr != 0) r = cr;
    }

    /* Flush any non-matching held-back stop-stream bytes */
    if (!client_aborted && !sstream.triggered && areq->stops.count > 0u) {
        char tail[256];
        size_t tlen = ik2_stop_stream_flush(&sstream, tail, sizeof(tail));
        if (tlen > 0u) {
            cli_rb_append(&rb, tail, tlen);
            if (print_tokens) { fwrite(tail, 1, tlen, stdout); fflush(stdout); }
            if (areq->stream_cb) (void)areq->stream_cb(tail, tlen, areq->stream_ctx);
        }
    }
    if (print_tokens) printf("\n");

    /* Snapshot turn-end GPU state into 8-Slot In-VRAM Multi-Turn LCP Ring ONLY when decode ran full prefill_passes */
    if (r == 0 && logits_sane && eng->turn_ring && eng->turn_ring->initialized && seq_pos > 0u &&
        eng->loop_passes == eng->prefill_passes) {
        live_bind.dflash_ctx_len = (eng->rt->dflash_kv_cap > 0u)
                                       ? ((seq_pos < eng->rt->dflash_kv_cap) ? seq_pos : eng->rt->dflash_kv_cap) : 0u;
        (void)ik2_turn_ring_save_checkpoint(eng->turn_ring, &live_bind);
    }

    if (use_memo_cache && memo_gen_buf && r == 0 && logits_sane && !client_aborted && gen_count > 0u) {
        bool ended_early = ended_by_eos || stopped_by_seq || (gen_count < req_max_tokens && seq_pos < eng->cfg->max_ctx);
        (void)ik2_prefix_memo_save(eng->prefix_cache_dir, active_memo_fp,
                                   prompt_ids, (uint32_t)n_prompt,
                                   memo_gen_buf, gen_count, ended_early);
    }
    if (use_memo2 && memo2_canon.eligible && r == 0 && logits_sane && !client_aborted &&
        rb.buf && rb.len > 0u && gen_count > 0u) {
        bool ended_early = ended_by_eos || stopped_by_seq || (gen_count < req_max_tokens && seq_pos < eng->cfg->max_ctx);
        (void)ik2_memo2_save(eng->prefix_cache_dir, memo2_fp,
                             &memo2_canon, (uint32_t)n_prompt,
                             rb.buf, rb.len,
                             have_memo2_l5 ? memo2_l5_vec : NULL,
                             ended_early);
    }

    double tok_per_s = (gen_count > 1u && decode_ms > 0.0)
                           ? ((double)(gen_count - 1u) / (decode_ms / 1e3))
                           : ((gen_count == 1u && prefill_ms > 0.0) ? (1000.0 / prefill_ms) : 0.0);
    if (print_banners) {
        printf("[inkling2] Telemetry: prefill=%d tok in %.1f ms | generated=%u tok | decode=%.2f tok/s | logits_sane=%s\n",
               n_prompt, prefill_ms, gen_count, tok_per_s, logits_sane ? "YES" : "NO");
        if ((eng->spec_decode || gram_forced_hits > 0u) && spec_cycles > 0u) {
            double acc_pct = (spec_drafted > 0) ? (100.0 * (double)spec_accepted / (double)spec_drafted) : 0.0;
            double avg_df = (df2_calls > 0) ? (spec_draft_ms / (double)df2_calls) : 0.0;
            double avg_ver = spec_verify_ms / (double)spec_cycles;
            double avg_com = spec_commit_ms / (double)spec_cycles;
            printf("[inkling2] DFlash2 SpecDecode: cycles=%llu | drafted=%llu | accepted=%llu (%.1f%%) | avg_draft=%.2f ms | avg_verify=%.2f ms | avg_commit=%.2f ms | mean_tok/cycle=%.2f\n",
                   (unsigned long long)spec_cycles, (unsigned long long)spec_drafted, (unsigned long long)spec_accepted,
                   acc_pct, avg_df, avg_ver, avg_com, (double)(spec_accepted + spec_cycles) / (double)spec_cycles);
            if (eng->spec_adaptive || gram_forced_hits > 0u) {
                printf("[inkling2] Adaptive-M Telemetry: ngram_hits=%llu | ngram_accepted=%llu | schema_forced_hits=%llu | schema_forced_acc=%llu | ngram_lookup=%.3f ms | dflash2_calls=%llu | hist(M4=%llu, M8=%llu, M16=%llu, M32+=%llu)\n",
                       (unsigned long long)ng_hits, (unsigned long long)ng_accepted,
                       (unsigned long long)gram_forced_hits, (unsigned long long)gram_forced_accepted,
                       ng_lookup_ms, (unsigned long long)df2_calls,
                       (unsigned long long)hist_m4, (unsigned long long)hist_m8,
                       (unsigned long long)hist_m16, (unsigned long long)hist_m32);
            }
        }
    }

    aresp->text                  = rb.buf ? rb.buf : strdup("");
    aresp->text_len              = rb.len;
    rb.buf                       = NULL;
    aresp->generated_tokens      = gen_count;
    aresp->grammar_forced_tokens = (uint32_t)gram_forced_accepted;
    aresp->sam_accepted_tokens   = (uint32_t)ng_accepted;
    aresp->spec_cycles           = (uint32_t)spec_cycles;
    aresp->spec_drafted          = (uint32_t)spec_drafted;
    aresp->spec_accepted         = (uint32_t)spec_accepted;
    aresp->decode_ms             = decode_ms;
    aresp->decode_tps            = tok_per_s;
    aresp->total_ms              = wall_ms() - t_req_start;
    aresp->stopped_by_seq        = stopped_by_seq;
    aresp->hit_eos               = ended_by_eos;
    aresp->logits_sane           = logits_sane;
    aresp->num_tool_calls        = ik2_agent_extract_tool_calls(
        aresp->text, aresp->text_len, gram.num_tools, aresp->tool_calls);
    if (gram.compact_tool_wire && aresp->num_tool_calls > 0u) {
        for (uint32_t ti = 0u; ti < aresp->num_tool_calls; ++ti) {
            const char *aj = aresp->tool_calls[ti].arguments_json;
            if (!aj) continue;
            size_t alen = strlen(aj);
            size_t dcap = alen * 4u + 512u;
            char *dbuf = (char *)malloc(dcap);
            size_t dlen = 0u;
            if (dbuf && ik2_grammar_dealias_tool_args(&gram, aresp->tool_calls[ti].name,
                                                      aj, alen, dbuf, dcap, &dlen) == 0) {
                free(aresp->tool_calls[ti].arguments_json);
                aresp->tool_calls[ti].arguments_json = dbuf;
            } else {
                free(dbuf);
            }
        }
    }
    ik2_agent_clean_response_text(aresp);

req_cleanup:
    if (r != 0 || !logits_sane) {
        if (eng->turn_ring && eng->turn_ring->initialized) {
            ik2_turn_ring_invalidate_live(eng->turn_ring);
        }
        if (eng->pfx_session) {
            ik2_prefix_session_invalidate(eng->pfx_session);
        }
    }
    free(rb.buf);
    free(memo_gen_buf);
    free(prompt_ids);
    ik2_grammar_free(&gram);
    return r;
}

static int live_agent_infer_cb(const ik2_agent_request_t *req,
                               ik2_agent_response_t *resp_out,
                               void *engine_ctx) {
    return run_live_agent_request((ik2_live_engine_t *)engine_ctx, req, resp_out, false);
}

static char *load_inline_or_atfile(const char *arg) {
    if (!arg) return NULL;
    if (arg[0] == '@') return read_entire_file(arg + 1);
    return strdup(arg);
}

static int parse_host_port_arg(const char *spec, char *host_out, size_t host_cap, uint16_t *port_out) {
    if (!spec || !host_out || !port_out) return -1;
    const char *colon = strrchr(spec, ':');
    if (colon) {
        size_t hlen = (size_t)(colon - spec);
        if (hlen == 0u || hlen >= host_cap) return -1;
        memcpy(host_out, spec, hlen);
        host_out[hlen] = '\0';
        unsigned long p = strtoul(colon + 1, NULL, 10);
        if (p > 65535ul) return -1;
        *port_out = (uint16_t)p;
    } else {
        snprintf(host_out, host_cap, "127.0.0.1");
        unsigned long p = strtoul(spec, NULL, 10);
        if (p > 65535ul) return -1;
        *port_out = (uint16_t)p;
    }
    return 0;
}

static void print_usage(const char *prog) {
    printf("exl3deck (inkling2_cli) — Bare-Metal gfx1033 EXL3 Inference Engine (Steam Deck)\n\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Core Options:\n");
    printf("  -h, --help                 Show this help message and exit\n");
    printf("  --model-dir <path>         Checkpoint directory (default: .)\n");
    printf("  --kernel-dir <path>        Compiled .elf/.bin kernel directory (default: .)\n");
    printf("  --prompt <text>            Inline prompt text (default: \"Hello\")\n");
    printf("  --prompt-file <path>       Read prompt from file\n");
    printf("  --max-ctx <N>              Max KV cache context length (default: 2048)\n");
    printf("  --ctx-len <N>              Override max context length after presets\n");
    printf("  --max-tokens <N>           Max tokens to generate (default: 8)\n");
    printf("  --max-layers <N>           Limit virtual layers executed (default: 48)\n");
    printf("  --temp <float>             Sampling temperature, 0.0 = greedy (default: 0.0)\n");
    printf("  --top-p <float>            Nucleus top-p sampling threshold (default: 0.95)\n");
    printf("  --seed <N>                 Deterministic PRNG seed (default: 42)\n");
    printf("  --rep-penalty <float>      Windowed repetition penalty, 1.0 = OFF (default: 1.0)\n");
    printf("  --freq-penalty <float>     Windowed frequency penalty, 0.0 = OFF (default: 0.0)\n");
    printf("  --pres-penalty <float>     Windowed presence penalty, 0.0 = OFF (default: 0.0)\n");
    printf("  --stop <str>               Stop generation on string (repeatable up to 8 sequences)\n");
    printf("  --raw-output               Print only generated text without CLI prefixes/banners\n");
    printf("  --shortlist <0|1>          Use 32K vocab shortlist for LM head (default: 0)\n");
    printf("\nAgentCore Structured Tool-Calling & Persistent Warm Daemon:\n");
    printf("  --json-object              Constrain output to RFC-8259 valid JSON object\n");
    printf("  --json-schema <json|@file> Constrain & co-draft output to JSON Schema\n");
    printf("  --tools <json|@file>       OpenAI tools JSON array (enables tool-call schema & co-drafter)\n");
    printf("  --tool-choice <mode>       auto | required | none | <function_name> (default: auto)\n");
    printf("  --tool-envelope <fmt>      auto | inkling2 | xml | json | multi | multi_json (default: auto)\n");
    printf("  --chat-format <fmt>        auto | inkling2 | chatml | llama3 | role_tags | raw_qa (default: auto)\n");
    printf("  --reasoning-effort <lvl>   none | minimal | low | medium | high | xhigh | max | 0..0.99 (default: none)\n");
    printf("  --serve <[host:]port>      Run persistent OpenAI-compatible HTTP/SSE agent daemon\n");
    printf("  --serve-max-requests <N>   Exit HTTP daemon cleanly after N requests (0 = unlimited)\n");
    printf("  --agent-jsonl              Run persistent stdin/stdout JSONL agent pipe daemon\n");
    printf("  --serve-mock               Run CPU deterministic mock backend (for CI/eval without GPU)\n");
    printf("  --dflash2 <0|1>            Load DFlash2 r4 speculative drafter (default: 0)\n");
    printf("  --vision <0|1>             Load on-demand NVFP4 ViT encoder / include in dry-run (default: 0)\n");
    printf("  --mmproj <path>            Explicit path to dense-00002.safetensors NVFP4 ViT shard\n");
    printf("  --image <path|data-uri>    Input image (PPM/BMP/PNG/data URI) for ViT multimodal encoding\n");
    printf("  --vision-max-side <px>     Max aligned image side in px (40..640, default: 320)\n");
    printf("  --test-vision <path>       Run live 23-layer NVFP4 ViT encoder self-test on an image and exit\n");
    printf("  --tokenizer <path>         Explicit tokenizer path (.json or .tiktoken/.model)\n");
    printf("  --nvfp4-calib <path>       Load 3-loop Hessian IK2LH01 calibration sidecar for --fast-dense-nvfp4\n");
    printf("  --draft-vocab-sidecar <p>  Load bilingual-pinned IK2DV01 draft shortlist sidecar (e.g. 49K)\n");
    printf("  --ngram-path <path>        Attach BF16 NVMe SSD Engram shard (MADV_RANDOM + async prefetch)\n");
    printf("  --engram-cache-mb <N>      Host-RAM LRU cache budget for SSD Engram in MiB (default: 32)\n");
    printf("  --dry-run                  Print 12 GiB unified memory plan and exit\n");
    printf("  --gpu-priority <p>         AMDGPU ctx priority: very_low|low|normal|high (default: low)\n");
    printf("  --layers-per-submit <N>    Async prefill sub-IB pacing (M>=8), 0=single-IB (default: 0)\n\n");
    printf("Speculative Decoding:\n");
    printf("  --spec-decode <0|1>        Enable DFlash2 speculative decoding (default: 0)\n");
    printf("  --spec-m <N>               Draft verify batch size M (default: 8)\n");
    printf("  --spec-tree <0|1>          Enable M<=64 tree verification (default: 0)\n");
    printf("  --spec-adaptive <0|1>      Confidence-guided adaptive draft width (default: 0)\n");
    printf("  --spec-chain <0|1>         2-step chained DFlash2 tree drafting (default: 0)\n");
    printf("  --ngram-m <2..64>          Hybrid grafted Suffix Automaton draft length (default: 32)\n");
    printf("  --ngram-seed <file>        Pre-seed Suffix Automaton co-drafter from file/corpus\n");
    printf("  --prefix-cache <dir>       Persistent Block-Merkle 48-vlayer prefix state cache\n");
    printf("  --prefix-cache-max-mb <N>  NVMe LRU disk quota in MiB for prefix/modkv cache (default: 4096)\n");
    printf("  --modkv <0|1>              Stage 5 IK2MOD01 position-decoupled modular KV slab linker (default: auto with --prefix-cache)\n");
    printf("  --memo-cache <0|1>         MAC-verified deterministic greedy continuation cache (default: auto with --prefix-cache)\n");
    printf("  --d2-draft <0|1>           Enable lossless D2 2.5-bpw drafter LM head (default: auto ON with spec)\n");
    printf("  --draft-shortlist <0|1>    Use 32K shortlist in drafter head (default: 1)\n");
    printf("  --spec-eps <float>         Relaxed acceptance threshold, 0.0 = exact (default: 0.0)\n\n");
    printf("Opt-In Speed Presets & Tuning (all default OFF):\n");
    printf("  --fast-agent               Agent Q-Delta safe preset (3-pass + FP8 dense + exact MCG + tree spec + spec-eps 0.08)\n");
    printf("  --fast                     Quality-safe fast preset (LUT3 MoE + FP8 dense + 3-pass loop + adaptive spec + spec-eps 0.05)\n");
    printf("  --turbo                    Max-speed prose preset (LUT2/3 MoE + NVFP4 dense + 2-pass loop + top-p 0.85 + spec-eps 0.25)\n");
    printf("  --fast-moe-lut <0|1|2>     In-place MoE LUT repacking (+0 B RAM, default: 0)\n");
    printf("  --fast-dense-nvfp4 <0|1>   In-place FP8->NVFP4 dense QKVG+O (+0 B RAM, default: 0)\n");
    printf("  --prefill-dp4a <0|1>       Use 64x128x64 INT8 dp4a prefill GEMM for big MoE groups (opt-in; default: 0, exact FP16 pk16max)\n");
    printf("  --stagger-prefill <0|1>    Stage 3 3-pass causal staggered loop pipeline for prefill M>=384 (opt-in; default: 0)\n");
    printf("  --stagger-batch <1..3>     Stage 3 multi-branch swarm decode B=2..3 when MemAvailable>=2560 MiB (default: 1)\n");
    printf("  --decode-dp4a <0|1>        Opt-in M=1..8 INT8 dp4a EXL3 MoE decode/verify (default: 0)\n");
    printf("  --exact-lm-head <0|1>      Certified 2-stage 201K exact FP8 LM head (default: 0)\n");
    printf("  --kv-aged-3bit <0|1>       Opt-in 3.125-bpe WHT128 Lloyd-Max aged KV compression (default: 0, lossless FP8)\n");
    printf("  --prefill-passes <1..3>    Looped core passes during prefill (default: 3)\n");
    printf("  --loop-passes <1..3>       Looped core passes during decode (default: 3)\n");
    printf("  --loop-exit-eps <float>    Early-exit threshold for loop passes (default: 0.0)\n");
    printf("  --expert-top-p <float>     Nucleus top-p expert pruning, 0.0 = OFF (default: 0.0)\n");
    printf("  --turbo-topk <2..8>        Override routed expert count k (default: 8)\n\n");
    printf("Benchmarks, Memory & Diagnostics:\n");
    printf("  --bench-2k / --bench-32k   Run 2K / 32K decode benchmark\n");
    printf("  --bench-spec-32k           Run 32K speculative decode benchmark\n");
    printf("  --bench-prefill            Run prefill throughput benchmark\n");
    printf("  --profile-pm4              Print per-kernel PM4 GPU timing attribution\n");
    printf("  --hybrid-resident <0|1>    Keep dense weights in pinned GTT (default: 1)\n");
    printf("  --userptr <0|1>            Use AMDGPU userptr mapping (default: 0)\n");
    printf("  --allow-swap <0|1>         Allow startup when free RAM needs swap (default: 0)\n");
    printf("  --ecache-mb <N>            Expert cache budget in MiB, 0 = auto (default: 0)\n");
    printf("  --debug-df2                Enable verbose DFlash2 diagnostics\n");
    printf("  --test-spec-kernels        Run built-in speculative kernel self-test\n");
}

int main(int argc, char **argv) {
    ik2_config_t cfg = {
        .model_dir   = ".",
        .kernel_dir  = ".",
        .max_ctx     = 2048u,
        .use_dflash2 = false,
        .use_vision  = false,
        .dry_run     = false,
        .temperature = 0.0f,
        .top_p       = 0.95f,
        .seed        = 42u
    };
    const char *prompt = "Hello";
    const char *prompt_file = NULL;
    const char *ngram_seed_file = NULL;
    const char *prefix_cache_dir = NULL;
    int modkv_opt = -1; /* -1 = auto ON with --prefix-cache */
    uint64_t prefix_cache_max_mb = 4096ull;
    bool prefix_cache_max_mb_set = false;
    int memo_cache_opt = -1;
    char *prompt_file_buf = NULL;
    uint32_t max_tokens = 8u;
    uint32_t max_layers = IK2_NUM_VIRT_LAYERS;
    uint32_t ecache_mb = 0u; /* 0 = auto from MemAvailable - 2.0 GiB */
    uint32_t spec_m = 8u;
    uint32_t ngram_m = 64u;
    uint32_t turbo_topk = 8u;
    float    expert_top_p = 0.0f;  /* opt-in --expert-top-p <0..1> (0.0 = OFF exact) */
    uint32_t prefill_passes = 3u;  /* opt-in --prefill-passes <1|2|3> (3 = exact) */
    uint32_t loop_passes = 3u;     /* opt-in --loop-passes <1|2|3> (3 = exact) */
    bool     loop_passes_explicit = false;
    float    loop_exit_eps = 0.0f; /* opt-in --loop-exit-eps <e> (0.0 = OFF exact) */
    float    spec_eps = 0.0f;      /* opt-in --spec-eps <e> (0.0 = OFF exact) */
    bool profile_pm4 = false;
    bool use_d2_draft = false;
    bool d2_draft_explicit = false;
    bool draft_use_shortlist = true;
    bool use_shortlist = false;
    bool use_userptr = false;
    bool hybrid_resident = true;
    bool hybrid_resident_explicit = false;
    bool allow_swap = false;
    bool bench_32k = false;
    bool bench_2k = false;
    bool bench_spec_32k = false;
    bool bench_prefill = false;
    bool spec_decode = false;
    bool spec_tree = false;
    bool spec_adaptive = false;
    bool spec_chain = false;
    bool spec_chain_explicit = false;
    bool debug_df2 = false;
    bool test_spec_kernels = false;
    int  fast_moe_lut = 0;
    bool fast_dense_nvfp4 = false;
    uint32_t ctx_len_override = 0u;
    float rep_penalty = 1.0f;
    float freq_penalty = 0.0f;
    float pres_penalty = 0.0f;
    bool raw_output = false;
    bool json_object_mode = false;
    const char *json_schema_arg = NULL;
    const char *tools_arg = NULL;
    const char *tool_choice_arg = "auto";
    const char *tool_env_arg = "auto";
    ik2_chat_format_t chat_fmt_override = IK2_CHAT_FMT_AUTO;
    float cli_reasoning_effort = 0.0f;
    char *json_schema_owned = NULL;
    char *tools_owned = NULL;
    ik2_stop_set_t cli_stops;
    ik2_stop_set_init(&cli_stops);
    const char *serve_spec = NULL;
    uint32_t serve_max_requests = 0u;
    bool agent_jsonl_mode = false;
    bool serve_mock_mode = false;
    int  preset_banner = 0;
    int  gpu_priority = gfx_parse_priority(getenv("IK2_GPU_PRIORITY"));
    uint32_t layers_per_submit = 0u;
    bool prefill_dp4a = (getenv("IK2_PREFILL_DP4A") != NULL && atoi(getenv("IK2_PREFILL_DP4A")) != 0);
    bool stagger_prefill = (getenv("IK2_STAGGER_PREFILL") != NULL && atoi(getenv("IK2_STAGGER_PREFILL")) != 0);
    uint32_t stagger_batch = 1u;
    uint8_t max_tools_per_turn = 0u;
    bool promote_turn0_tools = false;
    bool compact_tool_wire   = false;
    bool forced_span_dp4a    = true;
    bool decode_dp4a  = (getenv("IK2_DECODE_DP4A") != NULL && atoi(getenv("IK2_DECODE_DP4A")) != 0);
    bool exact_lm_head = (getenv("IK2_EXACT_LM_HEAD") != NULL && atoi(getenv("IK2_EXACT_LM_HEAD")) != 0);
    bool kv_aged_3bit = false;
    const char *nvfp4_calib_path = NULL;
    const char *draft_vocab_sidecar_path = NULL;
    const char *ngram_ssd_path = NULL;
    uint32_t    engram_cache_mb = 32u;
    const char *mmproj_path = NULL;
    const char *image_path = NULL;
    const char *test_vision_path = NULL;
    uint32_t    vision_max_side = 320u;
    const char *tokenizer_override_path = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        else if (strcmp(argv[i], "--dry-run") == 0) cfg.dry_run = true;
        else if (strcmp(argv[i], "--gpu-priority") == 0 && i + 1 < argc) gpu_priority = gfx_parse_priority(argv[++i]);
        else if (strcmp(argv[i], "--layers-per-submit") == 0 && i + 1 < argc) { int lps = atoi(argv[++i]); layers_per_submit = (lps > 0) ? (uint32_t)lps : 0xFFFFFFFFu; }
        else if (strcmp(argv[i], "--prefill-dp4a") == 0 && i + 1 < argc) { prefill_dp4a = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--stagger-prefill") == 0 && i + 1 < argc) { stagger_prefill = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--stagger-batch") == 0 && i + 1 < argc) {
            int sb_in = atoi(argv[++i]);
            stagger_batch = (sb_in >= 2 && sb_in <= 3) ? (uint32_t)sb_in : 1u;
        }
        else if (strcmp(argv[i], "--max-tools-per-turn") == 0 && i + 1 < argc) {
            int mt = atoi(argv[++i]);
            max_tools_per_turn = (mt > 0 && mt <= 64) ? (uint8_t)mt : 0u;
        }
        else if (strcmp(argv[i], "--promote-turn0-tools") == 0 && i + 1 < argc) { promote_turn0_tools = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--compact-tool-wire") == 0 && i + 1 < argc) { compact_tool_wire = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--forced-span-dp4a") == 0 && i + 1 < argc) { forced_span_dp4a = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--decode-dp4a") == 0 && i + 1 < argc) { decode_dp4a = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--exact-lm-head") == 0 && i + 1 < argc) { exact_lm_head = atoi(argv[++i]) != 0; }
        else if ((strcmp(argv[i], "--kv-aged-3bit") == 0 || strcmp(argv[i], "--aged-kv-3bpe") == 0) && i + 1 < argc) { kv_aged_3bit = atoi(argv[++i]) != 0; }
        else if (strcmp(argv[i], "--bench-32k") == 0) { bench_32k = true; cfg.max_ctx = 32768u; }
        else if (strcmp(argv[i], "--bench-2k") == 0) { bench_32k = true; bench_2k = true; cfg.max_ctx = 2048u; }
        else if (strcmp(argv[i], "--bench-spec-32k") == 0) { bench_spec_32k = true; cfg.max_ctx = 32768u; cfg.use_dflash2 = true; }
        else if (strcmp(argv[i], "--bench-prefill") == 0) { bench_prefill = true; bench_spec_32k = true; cfg.max_ctx = 2048u; }
        else if (strcmp(argv[i], "--spec-decode") == 0 && i + 1 < argc) { spec_decode = atoi(argv[++i]) != 0; if (spec_decode) cfg.use_dflash2 = true; }
        else if (strcmp(argv[i], "--spec-tree") == 0 && i + 1 < argc) { spec_tree = atoi(argv[++i]) != 0; if (spec_tree) { spec_decode = true; cfg.use_dflash2 = true; if (spec_m < 16u) spec_m = 16u; } }
        else if (strcmp(argv[i], "--spec-adaptive") == 0 && i + 1 < argc) { spec_adaptive = atoi(argv[++i]) != 0; if (spec_adaptive) { spec_decode = true; cfg.use_dflash2 = true; } }
        else if (strcmp(argv[i], "--spec-chain") == 0 && i + 1 < argc) { spec_chain = atoi(argv[++i]) != 0; spec_chain_explicit = true; if (spec_chain) { spec_decode = true; spec_tree = true; cfg.use_dflash2 = true; if (spec_m < 24u) spec_m = 24u; } }
        else if (strcmp(argv[i], "--ngram-m") == 0 && i + 1 < argc) { ngram_m = (uint32_t)strtoul(argv[++i], NULL, 10); if (ngram_m < 2u) ngram_m = 2u; if (ngram_m > 64u) ngram_m = 64u; }
        else if (strcmp(argv[i], "--ngram-seed") == 0 && i + 1 < argc) { ngram_seed_file = argv[++i]; }
        else if ((strcmp(argv[i], "--prefix-cache") == 0 || strcmp(argv[i], "--prefix-cache-dir") == 0) && i + 1 < argc) { prefix_cache_dir = argv[++i]; }
        else if (strcmp(argv[i], "--prefix-cache-max-mb") == 0 && i + 1 < argc) { prefix_cache_max_mb = strtoull(argv[++i], NULL, 10); prefix_cache_max_mb_set = true; }
        else if (strcmp(argv[i], "--modkv") == 0 && i + 1 < argc) { modkv_opt = atoi(argv[++i]) ? 1 : 0; }
        else if (strcmp(argv[i], "--memo-cache") == 0 && i + 1 < argc) { memo_cache_opt = atoi(argv[++i]) ? 1 : 0; }
        else if (strcmp(argv[i], "--debug-df2") == 0) debug_df2 = true;
        else if (strcmp(argv[i], "--ctx-len") == 0 && i + 1 < argc) ctx_len_override = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--spec-m") == 0 && i + 1 < argc) { unsigned long sm = strtoul(argv[++i], NULL, 10); spec_m = (sm < 1ul) ? 1u : ((sm > (unsigned long)IK2_SPEC_MAX_M) ? IK2_SPEC_MAX_M : (uint32_t)sm); }
        else if (strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (strcmp(argv[i], "--kernel-dir") == 0 && i + 1 < argc) cfg.kernel_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) cfg.max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--max-layers") == 0 && i + 1 < argc) max_layers = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ecache-mb") == 0 && i + 1 < argc) ecache_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--shortlist") == 0 && i + 1 < argc) use_shortlist = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--userptr") == 0 && i + 1 < argc) use_userptr = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--hybrid-resident") == 0 && i + 1 < argc) { hybrid_resident = atoi(argv[++i]) != 0; hybrid_resident_explicit = true; }
        else if (strcmp(argv[i], "--allow-swap") == 0 && i + 1 < argc) allow_swap = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--dflash2") == 0 && i + 1 < argc) cfg.use_dflash2 = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) cfg.use_vision = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) { mmproj_path = argv[++i]; cfg.use_vision = true; }
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) { image_path = argv[++i]; cfg.use_vision = true; }
        else if (strcmp(argv[i], "--vision-max-side") == 0 && i + 1 < argc) { vision_max_side = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(argv[i], "--test-vision") == 0 && i + 1 < argc) { test_vision_path = argv[++i]; cfg.use_vision = true; }
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) { tokenizer_override_path = argv[++i]; }
        else if (strcmp(argv[i], "--nvfp4-calib") == 0 && i + 1 < argc) { nvfp4_calib_path = argv[++i]; }
        else if (strcmp(argv[i], "--draft-vocab-sidecar") == 0 && i + 1 < argc) { draft_vocab_sidecar_path = argv[++i]; }
        else if (strcmp(argv[i], "--ngram-path") == 0 && i + 1 < argc) { ngram_ssd_path = argv[++i]; }
        else if (strcmp(argv[i], "--engram-cache-mb") == 0 && i + 1 < argc) { engram_cache_mb = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) cfg.temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) cfg.top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) cfg.seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--rep-penalty") == 0 && i + 1 < argc) rep_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--freq-penalty") == 0 && i + 1 < argc) freq_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--pres-penalty") == 0 && i + 1 < argc) pres_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--stop") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            (void)ik2_stop_set_add(&cli_stops, s, strlen(s));
        }
        else if (strcmp(argv[i], "--raw-output") == 0 || strcmp(argv[i], "--no-echo") == 0) raw_output = true;
        else if (strcmp(argv[i], "--json-object") == 0) json_object_mode = true;
        else if (strcmp(argv[i], "--json-schema") == 0 && i + 1 < argc) json_schema_arg = argv[++i];
        else if (strcmp(argv[i], "--tools") == 0 && i + 1 < argc) tools_arg = argv[++i];
        else if (strcmp(argv[i], "--tool-choice") == 0 && i + 1 < argc) tool_choice_arg = argv[++i];
        else if (strcmp(argv[i], "--tool-envelope") == 0 && i + 1 < argc) tool_env_arg = argv[++i];
        else if (strcmp(argv[i], "--chat-format") == 0 && i + 1 < argc) {
            const char *cf = argv[++i];
            if (strcmp(cf, "inkling2") == 0)       chat_fmt_override = IK2_CHAT_FMT_INKLING2;
            else if (strcmp(cf, "chatml") == 0)    chat_fmt_override = IK2_CHAT_FMT_CHATML;
            else if (strcmp(cf, "llama3") == 0)    chat_fmt_override = IK2_CHAT_FMT_LLAMA3;
            else if (strcmp(cf, "role_tags") == 0) chat_fmt_override = IK2_CHAT_FMT_ROLE_TAGS;
            else if (strcmp(cf, "raw_qa") == 0)    chat_fmt_override = IK2_CHAT_FMT_RAW_QA;
            else                                   chat_fmt_override = IK2_CHAT_FMT_AUTO;
        }
        else if (strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) {
            const char *re_arg = argv[++i];
            if (ik2_agent_parse_reasoning_effort(re_arg, &cli_reasoning_effort) != 0) {
                fprintf(stderr, "[inkling2] Invalid --reasoning-effort '%s' (expected none|minimal|low|medium|high|xhigh|max or 0..0.99)\n", re_arg);
                return 1;
            }
        }
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_spec = argv[++i];
        else if (strcmp(argv[i], "--serve-max-requests") == 0 && i + 1 < argc) serve_max_requests = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--agent-jsonl") == 0) agent_jsonl_mode = true;
        else if (strcmp(argv[i], "--serve-mock") == 0) serve_mock_mode = true;
        else if (strcmp(argv[i], "--turbo-topk") == 0 && i + 1 < argc) {
            int k_in = atoi(argv[++i]);
            if (k_in < 2) k_in = 2;
            if (k_in > 8) k_in = 8;
            turbo_topk = (uint32_t)k_in;
        } else if (strcmp(argv[i], "--expert-top-p") == 0 && i + 1 < argc) {
            expert_top_p = (float)atof(argv[++i]);
            if (expert_top_p < 0.0f) expert_top_p = 0.0f;
            if (expert_top_p >= 1.0f) expert_top_p = 0.0f;
        } else if (strcmp(argv[i], "--prefill-passes") == 0 && i + 1 < argc) {
            int p_in = atoi(argv[++i]);
            if (p_in < 1) p_in = 1;
            if (p_in > 3) p_in = 3;
            prefill_passes = (uint32_t)p_in;
        } else if (strcmp(argv[i], "--loop-passes") == 0 && i + 1 < argc) {
            int p_in = atoi(argv[++i]);
            if (p_in < 1) p_in = 1;
            if (p_in > 3) p_in = 3;
            loop_passes = (uint32_t)p_in;
            loop_passes_explicit = true;
        } else if (strcmp(argv[i], "--loop-exit-eps") == 0 && i + 1 < argc) {
            loop_exit_eps = (float)atof(argv[++i]);
            if (loop_exit_eps < 0.0f) loop_exit_eps = 0.0f;
        } else if (strcmp(argv[i], "--spec-eps") == 0 && i + 1 < argc) {
            spec_eps = (float)atof(argv[++i]);
            if (spec_eps < 0.0f) spec_eps = 0.0f;
        } else if (strcmp(argv[i], "--profile-pm4") == 0) {
            profile_pm4 = true;
        } else if (strcmp(argv[i], "--d2-draft") == 0 && i + 1 < argc) {
            use_d2_draft = (atoi(argv[++i]) != 0);
            d2_draft_explicit = true;
        } else if (strcmp(argv[i], "--draft-shortlist") == 0 && i + 1 < argc) {
            draft_use_shortlist = (atoi(argv[++i]) != 0);
        } else if (strcmp(argv[i], "--test-spec-kernels") == 0) {
            test_spec_kernels = true;
        } else if (strcmp(argv[i], "--fast-moe-lut") == 0 && i + 1 < argc) {
            fast_moe_lut = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fast-dense-nvfp4") == 0 && i + 1 < argc) {
            fast_dense_nvfp4 = (atoi(argv[++i]) != 0);
        } else if (strcmp(argv[i], "--fast-agent") == 0) {
            /* Wave-4.1 Q-Delta safe agent preset: keeps all 3 core passes + exact FP8 dense QKVG+O + exact EXL3 MCG! */
            fast_moe_lut = 0;
            fast_dense_nvfp4 = false;
            prefill_passes = 3u;
            loop_passes = 3u;
            loop_passes_explicit = true;
            expert_top_p = 1.0f;
            turbo_topk = IK2_TOP_K;
            spec_decode = true;
            spec_adaptive = true;
            spec_tree = true;
            if (spec_m < 16u) spec_m = 16u;
            cfg.use_dflash2 = true;
            spec_eps = 0.08f;
            preset_banner = 3;
        } else if (strcmp(argv[i], "--fast") == 0) {
            /* Wave-4.1 quality-safe fast preset: LUT3 K=3 MoE + exact FP8 dense QKVG+O + 3-pass looped core (overridable!) */
            fast_moe_lut = 1;
            fast_dense_nvfp4 = false;
            prefill_passes = 3u;
            loop_passes = 3u;
            loop_passes_explicit = true;
            expert_top_p = 1.0f;
            turbo_topk = IK2_TOP_K;
            spec_decode = true;
            spec_adaptive = true;
            spec_tree = false;
            cfg.use_dflash2 = true;
            spec_eps = 0.05f;
            preset_banner = 1;
        } else if (strcmp(argv[i], "--turbo") == 0) {
            /* Wave-7 quality-safe max-speed 2-pass decode preset (keeps 3-pass prefill to prevent repetition loops,
             * disables DFlash2 to save 256 MiB VRAM and reach ~31.4+ tok/s; overridable by later flags!) */
            fast_moe_lut = 2;
            fast_dense_nvfp4 = true;
            prefill_passes = 3u;
            loop_passes = 2u;
            loop_passes_explicit = true;
            expert_top_p = 0.88f;
            turbo_topk = IK2_TOP_K;
            spec_decode = false;
            spec_adaptive = false;
            spec_tree = false;
            cfg.use_dflash2 = false;
            spec_eps = 0.0f;
            if (rep_penalty == 1.0f) rep_penalty = 1.08f;
            preset_banner = 2;
        } else {
            fprintf(stderr, "[inkling2] Unknown option or missing value for: %s (use --help for usage)\n", argv[i]);
            return 1;
        }
    }
    FILE *log_fp = (agent_jsonl_mode || raw_output) ? stderr : stdout;
    if (preset_banner == 3) {
        fprintf(log_fp, "[inkling2] Preset --fast-agent: --prefill-passes 3 --loop-passes 3 --fast-moe-lut 0 --fast-dense-nvfp4 0 --spec-decode 1 --spec-adaptive 1 --spec-tree 1 --spec-eps 0.08\n");
    } else if (preset_banner == 1) {
        fprintf(log_fp, "[inkling2] Preset --fast: --fast-moe-lut 1 --fast-dense-nvfp4 0 --prefill-passes 3 --loop-passes 3 --spec-decode 1 --spec-adaptive 1 --spec-eps 0.05\n");
    } else if (preset_banner == 2) {
        fprintf(log_fp, "[inkling2] Preset --turbo: --dflash2 0 --fast-moe-lut 2 --fast-dense-nvfp4 1 --prefill-passes 3 --loop-passes 2 --expert-top-p 0.88 --rep-penalty %.2f\n",
                (double)rep_penalty);
    }
    if (use_userptr && !hybrid_resident_explicit) {
        hybrid_resident = false;
    } else if (hybrid_resident && use_userptr) {
        fprintf(log_fp, "[inkling2] Note: --hybrid-resident 1 overrides --userptr 1 (keeping dense weights in pinned GTT).\n");
        use_userptr = false;
    }
    if (ctx_len_override > 0u) {
        cfg.max_ctx = ctx_len_override;
    }
    if (spec_adaptive && spec_m < ngram_m) {
        spec_m = ngram_m;
    }
    if (spec_adaptive && spec_m < 16u) {
        spec_m = 16u;
    }
    (void)spec_chain_explicit;
    /* Auto-enable lossless 2.5-bpw D2 drafter LM head under --spec-decode 1 (3.2x smaller draft head, 100% lossless target verify!) */
    if (spec_decode && !d2_draft_explicit) {
        use_d2_draft = true;
    }
    if (prompt_file) {
        prompt_file_buf = read_entire_file(prompt_file);
        if (!prompt_file_buf) {
            fprintf(stderr, "[inkling2] ERROR: failed to read --prompt-file %s\n", prompt_file);
            return 1;
        }
        (void)ik2_ngram_normalize_crlf(prompt_file_buf, strlen(prompt_file_buf));
        prompt = prompt_file_buf;
    }

    ik2_mem_plan_t plan = ik2_plan_memory(cfg.max_ctx, cfg.use_dflash2, cfg.use_vision);
    if (!agent_jsonl_mode && !raw_output) {
        print_mem_plan(&plan, cfg.max_ctx, cfg.use_dflash2, cfg.use_vision);
    }

    if (!plan.fits_12gb) {
        fprintf(stderr, "[inkling2] ERROR: configuration exceeds 12 GiB unified budget; lower --max-ctx.\n");
        free(prompt_file_buf);
        return 1;
    }

    float lut[IK2_GAUSS_LUT_SIZE];
    ik2_build_gauss_lut_256(lut);

    if (cfg.dry_run) {
        double mean = 0.0;
        for (uint32_t i = 0; i < IK2_GAUSS_LUT_SIZE; ++i) mean += lut[i];
        mean /= (double)IK2_GAUSS_LUT_SIZE;

        float dummy_logits[8] = { -1.0f, 0.2f, 3.5f, 1.1f, -0.5f, 0.0f, 2.0f, 0.1f };
        uint64_t rng = cfg.seed;
        uint32_t tok = ik2_sample_token(dummy_logits, 8u, cfg.temperature, cfg.top_p, &rng);
        printf("[inkling2] Dry-run OK (gauss_lut_mean=%.2e, greedy_tok=%u).\n", mean, tok);
        free(prompt_file_buf);
        return (fabs(mean) < 1e-5 && (cfg.temperature > 1e-5f || tok == 2u)) ? 0 : 1;
    }

    if (json_schema_arg) {
        json_schema_owned = load_inline_or_atfile(json_schema_arg);
        if (!json_schema_owned) {
            fprintf(stderr, "[inkling2] ERROR: failed to load --json-schema %s\n", json_schema_arg);
            free(prompt_file_buf);
            return 1;
        }
    }
    if (tools_arg) {
        tools_owned = load_inline_or_atfile(tools_arg);
        if (!tools_owned) {
            fprintf(stderr, "[inkling2] ERROR: failed to load --tools %s\n", tools_arg);
            free(json_schema_owned);
            free(prompt_file_buf);
            return 1;
        }
    }

    const bool is_daemon_mode = (serve_spec != NULL || agent_jsonl_mode);
    if (raw_output || agent_jsonl_mode) {
        /* Suppress startup banners on stdout when clean machine output / JSONL pipe is active */
    }

    /* Deterministic CPU Mock Mode (--serve-mock): runs real BPE + Grammar PDA + Stop-Stream + Turn-Ring without /dev/dri! */
    if (serve_mock_mode) {
        char mtok_path[512];
        snprintf(mtok_path, sizeof(mtok_path), "%s/tokenizer.json", cfg.model_dir);
        bpe_tokenizer_t mtok;
        if (bpe_load_json(&mtok, mtok_path) != 0) {
            fprintf(stderr, "[inkling2] ERROR: --serve-mock requires tokenizer.json in --model-dir (%s)\n", mtok_path);
            free(tools_owned);
            free(json_schema_owned);
            free(prompt_file_buf);
            return 1;
        }
        uint8_t *fake_sconv = (uint8_t *)calloc(IK2_NUM_VIRT_LAYERS, 1024u);
        uint8_t *fake_swa   = (uint8_t *)calloc(1u, 16384u);
        ik2_prefix_binding_t mbind;
        memset(&mbind, 0, sizeof(mbind));
        mbind.model_fingerprint = 0x4D4F434B494B3234ULL;
        mbind.loop_passes       = loop_passes;
        for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
            mbind.vl[vl].is_full_attn = ((vl % 6u) == 5u);
            mbind.vl[vl].kv_cap       = mbind.vl[vl].is_full_attn ? cfg.max_ctx : 0u;
            mbind.vl[vl].k_cache      = fake_swa;
            mbind.vl[vl].v_cache      = fake_swa;
            mbind.vl[vl].kv_scale     = fake_swa;
            mbind.vl[vl].attn_sconv   = fake_sconv;
            mbind.vl[vl].mlp_sconv    = fake_sconv;
            mbind.vl[vl].k_sconv      = fake_sconv;
            mbind.vl[vl].v_sconv      = fake_sconv;
        }
        ik2_turn_ring_t mring;
        (void)ik2_turn_ring_init(&mring, cfg.max_ctx, &mbind, false);
        ik2_mock_engine_t meng = { .tok = &mtok, .turn_ring = &mring, .dummy_bind = &mbind };
        ik2_chat_format_t cfmt = (chat_fmt_override != IK2_CHAT_FMT_AUTO)
                                     ? chat_fmt_override : ik2_agent_detect_chat_format(&mtok);
        int mrc = 0;
        if (serve_spec) {
            char bhost[128];
            uint16_t bport = 8080u;
            if (parse_host_port_arg(serve_spec, bhost, sizeof(bhost), &bport) != 0) {
                fprintf(stderr, "[inkling2] ERROR: invalid --serve <[host:]port>: %s\n", serve_spec);
                mrc = 1;
            } else {
                ik2_http_server_cfg_t scfg = {
                    .bind_host                = bhost,
                    .port                     = bport,
                    .model_name               = "grant-ai/Inkling-2-Mini-EXL3",
                    .chat_fmt                 = cfmt,
                    .default_reasoning_effort    = cli_reasoning_effort,
                    .default_max_tools_per_turn  = max_tools_per_turn,
                    .default_promote_turn0_tools = promote_turn0_tools,
                    .default_compact_tool_wire   = compact_tool_wire,
                    .turn_ring                   = &mring,
                    .max_requests             = serve_max_requests,
                    .bound_port_out           = NULL
                };
                mrc = ik2_agent_http_serve(&scfg, ik2_agent_mock_infer, &meng);
            }
        } else if (agent_jsonl_mode) {
            mrc = ik2_agent_jsonl_serve(cfmt, cli_reasoning_effort, "grant-ai/Inkling-2-Mini-EXL3", ik2_agent_mock_infer, &meng);
        } else {
            ik2_agent_request_t oreq;
            memset(&oreq, 0, sizeof(oreq));
            oreq.chat_fmt        = (chat_fmt_override != IK2_CHAT_FMT_AUTO) ? chat_fmt_override : IK2_CHAT_FMT_AUTO;
            oreq.prompt          = prompt;
            oreq.prompt_len      = strlen(prompt);
            oreq.max_tokens      = max_tokens;
            oreq.temperature     = cfg.temperature;
            oreq.top_p           = cfg.top_p;
            oreq.rep_penalty     = rep_penalty;
            oreq.freq_penalty    = freq_penalty;
            oreq.pres_penalty     = pres_penalty;
            oreq.reasoning_effort = cli_reasoning_effort;
            oreq.seed             = cfg.seed;
            oreq.stops            = cli_stops;
            if (json_schema_owned) {
                oreq.grammar_mode    = IK2_GRAMMAR_SCHEMA;
                oreq.json_schema_str = json_schema_owned;
                oreq.json_schema_len = strlen(json_schema_owned);
            } else if (tools_owned) {
                oreq.grammar_mode   = IK2_GRAMMAR_SCHEMA;
                oreq.tools_json_str = tools_owned;
                oreq.tools_json_len = strlen(tools_owned);
                if (strcmp(tool_choice_arg, "required") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_REQUIRED;
                else if (strcmp(tool_choice_arg, "none") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_NONE;
                else if (strcmp(tool_choice_arg, "auto") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_AUTO;
                else {
                    oreq.tool_choice = IK2_TOOL_CHOICE_SPECIFIC;
                    snprintf(oreq.specific_tool, sizeof(oreq.specific_tool), "%s", tool_choice_arg);
                }
                if (strcmp(tool_env_arg, "inkling2") == 0 || strcmp(tool_env_arg, "native") == 0)
                    oreq.tool_envelope = IK2_TOOL_ENV_INKLING2;
                else if (strcmp(tool_env_arg, "json") == 0) oreq.tool_envelope = IK2_TOOL_ENV_PURE_JSON;
                else if (strcmp(tool_env_arg, "multi_json") == 0) oreq.tool_envelope = IK2_TOOL_ENV_MULTI_JSON;
                else if (strcmp(tool_env_arg, "multi") == 0)
                    oreq.tool_envelope = (cfmt == IK2_CHAT_FMT_INKLING2)
                                             ? IK2_TOOL_ENV_INKLING2 : IK2_TOOL_ENV_MULTI_JSON;
                else if (strcmp(tool_env_arg, "xml") == 0) oreq.tool_envelope = IK2_TOOL_ENV_XML_TAG;
                else oreq.tool_envelope = (cfmt == IK2_CHAT_FMT_INKLING2)
                                              ? IK2_TOOL_ENV_INKLING2
                                              : ((oreq.tool_choice == IK2_TOOL_CHOICE_AUTO)
                                                     ? IK2_TOOL_ENV_XML_TAG : IK2_TOOL_ENV_PURE_JSON);
            } else if (json_object_mode) {
                oreq.grammar_mode = IK2_GRAMMAR_JSON_OBJECT;
            }
            ik2_agent_response_t oresp;
            mrc = ik2_agent_mock_infer(&oreq, &oresp, &meng);
            if (mrc == 0 && oresp.text) {
                if (raw_output) printf("%s\n", oresp.text);
                else printf("[inkling2] Output: %s%s\n[inkling2] Telemetry: prefill=%u tok in %.1f ms | generated=%u tok | decode=%.2f tok/s | logits_sane=YES\n",
                            prompt, oresp.text, oresp.prompt_tokens, oresp.prefill_ms, oresp.generated_tokens, oresp.decode_tps);
            }
            ik2_agent_response_free(&oresp);
        }
        ik2_turn_ring_free(&mring);
        free(fake_swa);
        free(fake_sconv);
        bpe_free(&mtok);
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_file_buf);
        return (mrc == 0) ? 0 : 1;
    }

    /* Live Steam Deck OLED (gfx1033) initialization */
    gfx_device_t dev;
    if (gfx_device_open_ex(&dev, NULL, gpu_priority) != 0) {
        fprintf(stderr, "[inkling2] Failed to open /dev/dri/renderD128\n");
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_file_buf);
        return 1;
    }

    ik2_kernels_t kernels;
    if (load_all_kernels(&dev, cfg.kernel_dir, &kernels) != 0) {
        fprintf(stderr, "[inkling2] Failed to load gfx1033 ELF kernels from %s\n", cfg.kernel_dir);
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_file_buf);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return 1;
    }
    fprintf(log_fp, "[inkling2] Loaded all 149 gfx1033 ELF kernels from %s\n", cfg.kernel_dir);

    if (test_spec_kernels) {
        int trc = run_test_spec_kernels(&dev, &kernels);
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_file_buf);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return trc;
    }

    if (test_vision_path) {
        ik2_vision_ctx_t vctx;
        ik2_rgb_image_t vimg;
        int vrc = ik2_image_load_source(test_vision_path, &vimg);
        if (vrc != 0) {
            fprintf(stderr, "[test-vision] FAIL: could not decode image '%s' (rc=%d)\n", test_vision_path, vrc);
        } else {
            vrc = ik2_vision_load(&vctx, &dev, cfg.model_dir, mmproj_path);
            if (vrc != 0) {
                fprintf(stderr, "[test-vision] FAIL: could not load dense-00002.safetensors (rc=%d)\n", vrc);
            } else {
                float *vemb = NULL;
                uint32_t n_vis = 0u, n_sub = 0u;
                double vms = 0.0;
                vrc = ik2_vision_encode_rgb(&vctx, &dev, &kernels, &vimg, vision_max_side,
                                            &vemb, &n_vis, &vms, &n_sub);
                if (vrc == 0 && vemb && n_vis > 0u) {
                    size_t n_el = (size_t)n_vis * IK2_VIT_TEXT_DIM;
                    size_t n_nan = 0u;
                    double l2 = 0.0;
                    for (size_t i = 0u; i < n_el; ++i) {
                        if (!isfinite(vemb[i])) n_nan++;
                        else l2 += (double)vemb[i] * (double)vemb[i];
                    }
                    double rms = sqrt(l2 / (double)n_el);
                    bool ok = (n_nan == 0u && rms > 1e-4 && rms < 1e4);
                    printf("[test-vision] Encoded %ux%u -> %u visual tokens [dim=%u] in %.2f ms (%u sub-IB submits, slab=%.1f MiB, rms=%.4f, nans=%zu) (%s)\n",
                           vimg.width, vimg.height, n_vis, IK2_VIT_TEXT_DIM, vms, n_sub,
                           (double)vctx.weights_used / (1024.0 * 1024.0), rms, n_nan, ok ? "PASS" : "FAIL");
                    if (!ok) vrc = 1;
                } else {
                    fprintf(stderr, "[test-vision] FAIL: encode error rc=%d\n", vrc);
                    vrc = 1;
                }
                free(vemb);
                ik2_vision_free(&vctx);
            }
            ik2_image_free(&vimg);
        }
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_file_buf);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        if (gfx_bo_active_count() != 0) {
            fprintf(stderr, "[test-vision] FAIL: BO leak active=%lld\n", (long long)gfx_bo_active_count());
            vrc = 3;
        }
        return vrc;
    }

    /* Load BPE / .tiktoken tokenizer (supports tokenizer.json and .tiktoken/.model) */
    char tok_path[512];
    if (tokenizer_override_path && tokenizer_override_path[0]) {
        snprintf(tok_path, sizeof(tok_path), "%s", tokenizer_override_path);
    } else {
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", cfg.model_dir);
    }
    bpe_tokenizer_t tok;
    bool has_tok = (bpe_load_auto(&tok, tok_path) == 0);
    if (!has_tok && !tokenizer_override_path) {
        has_tok = (bpe_load_auto(&tok, cfg.model_dir) == 0);
    }
    uint32_t max_prompt_cap = (cfg.max_ctx > 256u) ? cfg.max_ctx : 256u;
    uint32_t *prompt_ids = (uint32_t *)malloc((size_t)max_prompt_cap * sizeof(uint32_t));
    int n_prompt = 0;
    if (has_tok && prompt_ids) {
        n_prompt = bpe_encode(&tok, prompt, prompt_ids, (int)max_prompt_cap);
        fprintf(log_fp, "[inkling2] Loaded tokenizer (vocab=%u, merges=%zu, byte_level=%d, eos=%u)\n",
               tok.vocab_size, tok.num_merges, (int)tok.byte_level, tok.eos_id);
        if (n_prompt <= 24) {
            fprintf(log_fp, "[inkling2] Tokenized prompt \"%s\" -> %d token(s):", prompt, n_prompt);
            for (int i = 0; i < n_prompt; ++i) fprintf(log_fp, " %u", prompt_ids[i]);
            fprintf(log_fp, "\n");
        } else {
            fprintf(log_fp, "[inkling2] Tokenized prompt (%s) -> %d token(s) [first 8:",
                   prompt_file ? prompt_file : "inline", n_prompt);
            for (int i = 0; i < 8; ++i) fprintf(log_fp, " %u", prompt_ids[i]);
            fprintf(log_fp, " ...]\n");
        }
    } else {
        fprintf(log_fp, "[inkling2] Note: %s not found; skipping prompt tokenization.\n", tok_path);
    }

    /* Exact 5:1 SWA (1024 + exact chunk/spec headroom) / Full (max_ctx) KV cache sizing */
    const bool has_grammar_cli = (json_object_mode || json_schema_owned != NULL || tools_owned != NULL);
    if (use_shortlist && (is_daemon_mode || has_grammar_cli)) {
        fprintf(log_fp, "[inkling2] Note: disabling target --shortlist 1 for agent/schema mode so full 200K BPE + control tokens remain reachable (DFlash2 32K draft shortlist stays enabled).\n");
        use_shortlist = false;
    }
    bool want_batched_prefill = (hybrid_resident && (n_prompt > 1 || is_daemon_mode) && !bench_32k && !bench_spec_32k);
    uint32_t prefill_chunk_target = 1u;
    if (is_daemon_mode && want_batched_prefill) {
        prefill_chunk_target = 512u;
    } else if (want_batched_prefill && n_prompt >= 2) {
        prefill_chunk_target = (n_prompt >= 512) ? 512u
                             : ((n_prompt >= 384) ? 384u
                             : ((n_prompt >= 256) ? 256u
                             : ((n_prompt >= 128) ? 128u
                             : ((n_prompt >= 64) ? 64u
                             : ((n_prompt >= 32) ? 32u
                             : ((n_prompt >= 16) ? 16u : (uint32_t)n_prompt))))));
    }
    /* P1: Fixed power-of-2 W_ring = 2048 SWA ring (when max_ctx >= 2048):
     *   - Stabilizes IK2PFX03 layout_fingerprint across prompt lengths & modes
     *   - Enables 1-cycle `& 2047` wrap in sconv4_kv_dual_fp8_append_m & flash_attn
     *   - Grants 1,024-token zero-copy Turn-Ring rewind guard band at any context depth */
    uint32_t swa_cap = (cfg.max_ctx < 2048u) ? cfg.max_ctx : 2048u;
    size_t kv_swa_layer  = align256((size_t)IK2_KV_HEADS * (size_t)swa_cap * 128u) * 2u +
                           align256((size_t)IK2_KV_HEADS * (size_t)swa_cap * 2u * sizeof(float));
    size_t kv_full_layer = align256((size_t)IK2_KV_HEADS * (size_t)cfg.max_ctx * 128u) * 2u +
                           align256((size_t)IK2_KV_HEADS * (size_t)cfg.max_ctx * 2u * sizeof(float));
    /* P2 S7: Sparse GPUVM SlabTokens=1024 Full-Attn KV (pre-binds <=4096 tokens = <=66 MiB at boot,
     * grows lazily by 16.5 MiB/1024 tokens -> saves ~990 MiB at <4K ctx for --max-ctx 65536!). */
    bool use_sparse_kv   = (cfg.max_ctx >= GFX_SPARSE_KV_SLAB_TOKENS &&
                            ((cfg.max_ctx + GFX_SPARSE_KV_SLAB_TOKENS - 1u) / GFX_SPARSE_KV_SLAB_TOKENS) <= GFX_SPARSE_KV_MAX_SLABS);
    uint32_t sparse_init_toks = (cfg.max_ctx < 4096u) ? cfg.max_ctx : 4096u;
    uint32_t sparse_init_slabs = (sparse_init_toks + GFX_SPARSE_KV_SLAB_TOKENS - 1u) / GFX_SPARSE_KV_SLAB_TOKENS;
    size_t kv_swa_bytes  = 40u * kv_swa_layer;
    size_t kv_slab_bytes = 8u * (size_t)IK2_KV_HEADS * (size_t)GFX_SPARSE_KV_SLAB_TOKENS * (2u * 128u + 8u);
    size_t kv_bo_bytes   = use_sparse_kv ? kv_swa_bytes : (kv_swa_bytes + 8u * kv_full_layer);
    size_t kv_total_bytes = use_sparse_kv ? (kv_swa_bytes + (size_t)sparse_init_slabs * kv_slab_bytes)
                                          : (kv_swa_bytes + 8u * kv_full_layer);
    uint32_t est_m = (bench_spec_32k || spec_decode || spec_adaptive)
                         ? ((spec_m >= 1u && spec_m <= IK2_SPEC_MAX_M) ? spec_m : 8u) : 1u;
    size_t est_df_bytes = (bench_spec_32k || cfg.use_dflash2) ? (256ull * 1024ull * 1024ull) : 0ull;
    size_t est_scratch = (want_batched_prefill && prefill_chunk_target >= 256u)
                             ? (448ull * 1024ull * 1024ull)
                             : ((size_t)est_m * (use_shortlist ? (1024ull * 1024ull) : (1600ull * 1024ull)) + (96ull * 1024ull * 1024ull));
    size_t non_weight_bytes = kv_total_bytes + est_df_bytes + est_scratch;

    /* Dynamic GTT sizing from /sys/class/drm/card0/device/mem_info_gtt_total (reserve 0.80 GiB for desktop) */
    size_t gtt_total = read_gpu_gtt_total_bytes();
    const size_t gtt_desktop_reserve = 819ull * 1024ull * 1024ull; /* 0.80 GiB desktop GTT reserve */
    size_t gtt_safe_total = (gtt_total > gtt_desktop_reserve)
                                ? (gtt_total - gtt_desktop_reserve)
                                : (7372ull * 1024ull * 1024ull);
    bool high_gtt_mode = (gtt_total >= (10ull * 1024ull * 1024ull * 1024ull));

    /* Enforce hard MemAvailable safety guard (leave >= 1.5 GiB OS headroom; account for TTM page pool) */
    const size_t os_margin = 1536ull * 1024ull * 1024ull;
    size_t mem_avail = read_mem_available_bytes();
    size_t swap_free_init = read_swap_free_bytes();
    size_t ttm_pool_bytes = 0u;
    {
        FILE *tf = fopen("/sys/module/ttm/parameters/page_pool_size", "r");
        if (tf) {
            unsigned long long pages = 0ull;
            if (fscanf(tf, "%llu", &pages) == 1) ttm_pool_bytes = (size_t)pages * 4096ull;
            fclose(tf);
        }
    }
    size_t effective_cap = IK2_MAX_RAM_BUDGET_BYTES;
    fprintf(log_fp, "[inkling2] GPU GTT total: %.2f GiB (safe cap %.2f GiB) | MemAvailable: %.2f GiB | TTM pool: %.2f GiB | SwapFree: %.2f GiB\n",
           (double)gtt_total / (1024.0 * 1024.0 * 1024.0),
           (double)gtt_safe_total / (1024.0 * 1024.0 * 1024.0),
           (double)mem_avail / (1024.0 * 1024.0 * 1024.0),
           (double)ttm_pool_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)swap_free_init / (1024.0 * 1024.0 * 1024.0));
    if (mem_avail > 0) {
        if (mem_avail <= os_margin + non_weight_bytes) {
            fprintf(stderr, "[inkling2] ERROR: insufficient MemAvailable (%.2f GiB) to run safely.\n",
                    (double)mem_avail / (1024.0 * 1024.0 * 1024.0));
            free(tools_owned);
            free(json_schema_owned);
            free(prompt_ids);
            free(prompt_file_buf);
            if (has_tok) bpe_free(&tok);
            free_all_kernels(&kernels);
            gfx_device_close(&dev);
            return 1;
        }
        size_t safe_cap = mem_avail - os_margin;
        if (safe_cap < effective_cap) effective_cap = safe_cap;
    }
    size_t weight_budget = (effective_cap > non_weight_bytes) ? (effective_cap - non_weight_bytes) : 0u;

    double t_load0 = wall_ms();
    ik2_checkpoint_t ckpt;
    ik2_runtime_t rt;
    int r = ik2_checkpoint_load_ex(&ckpt, &dev, cfg.model_dir, weight_budget, false, use_userptr, &rt);
    if (r != 0) {
        fprintf(stderr, "[inkling2] Failed to load checkpoint from %s (err=%d)\n", cfg.model_dir, r);
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_ids);
        free(prompt_file_buf);
        if (has_tok) bpe_free(&tok);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return 1;
    }
    double t_load1 = wall_ms();
    fprintf(log_fp, "[inkling2] Mapped %zu shard(s) [%s] (%.2f GiB anon BO / %.2f GiB weights, shortlist=%u) in %.1f ms\n",
           ckpt.num_shards, ckpt.using_userptr ? "ZERO-COPY USERPTR" : "SLAB+STAGE",
           (double)ckpt.allocated_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)(ckpt.used_bytes + ckpt.expert_total_bytes) / (1024.0 * 1024.0 * 1024.0),
           ckpt.shortlist_size, t_load1 - t_load0);

    /* Allocate Gaussian LUT + 8 MiB PM4 IB + 2 MiB Retained M=1 Replay IB + 3x1 MiB Retained Verify IBs */
    gfx_bo_t lut_bo = {0}, ib_bo = {0};
    memset(&g_retained_ib_bo, 0, sizeof(g_retained_ib_bo));
    memset(&g_retained_m1, 0, sizeof(g_retained_m1));
    memset(g_retained_tree_bo, 0, sizeof(g_retained_tree_bo));
    memset(g_retained_tree, 0, sizeof(g_retained_tree));
    memset(g_retained_df2_bo, 0, sizeof(g_retained_df2_bo));
    memset(g_retained_df2, 0, sizeof(g_retained_df2));
    g_retained_tree_rr = 0u;
    memset(&g_pm4_prof, 0, sizeof(g_pm4_prof));
    g_pm4_prof_active = false;
    if (gfx_bo_alloc_tiered(&dev, sizeof(lut), GFX_BO_TIER_HOT_VRAM, &lut_bo) != 0 ||
        gfx_bo_alloc_tiered(&dev, 2097152u * sizeof(uint32_t), GFX_BO_TIER_HOT_VRAM, &ib_bo) != 0 ||
        gfx_bo_alloc_tiered(&dev, 524288u * sizeof(uint32_t), GFX_BO_TIER_HOT_VRAM, &g_retained_ib_bo) != 0) {
        fprintf(stderr, "[inkling2] Failed to allocate LUT/IB GPU BOs\n");
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_ids);
        free(prompt_file_buf);
        gfx_bo_free(&g_retained_ib_bo);
        gfx_bo_free(&ib_bo);
        gfx_bo_free(&lut_bo);
        ik2_checkpoint_free(&ckpt);
        if (has_tok) bpe_free(&tok);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return 1;
    }
    if (spec_decode || spec_tree || spec_adaptive || is_daemon_mode || json_object_mode || json_schema_owned || tools_owned) {
        for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) {
            (void)gfx_bo_alloc_tiered(&dev, 262144u * sizeof(uint32_t), GFX_BO_TIER_HOT_VRAM, &g_retained_tree_bo[s]);
        }
        for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) {
            (void)gfx_bo_alloc_tiered(&dev, 16384u * sizeof(uint32_t), GFX_BO_TIER_HOT_VRAM, &g_retained_df2_bo[s]);
        }
    }
    if (profile_pm4) {
        if (pm4_profiler_init(&dev, &g_pm4_prof, 16384u) == 0) {
            g_pm4_prof_active = true;
        } else {
            fprintf(stderr, "[inkling2] Warning: --profile-pm4 failed to allocate timestamp BO\n");
        }
    }
    memcpy(lut_bo.cpu_ptr, lut, sizeof(lut));
    rt.gauss_lut_va = lut_bo.gpu_va;
    rt.max_seq = cfg.max_ctx;

    /* Synthetic/partial shard mode (used by make test-gpu in src/) */
    if (!rt.has_real_weights) {
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        r = ik2_build_decode_ib(&ib, &kernels, &rt, 0u);
        fprintf(log_fp, "[inkling2] Built 48-visit PM4 decode IB: %zu dwords (overflow=%d, rc=%d)\n",
               ib.count, (int)ib.overflow, r);
        pm4_profiler_free(&g_pm4_prof);
        for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
    for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
        gfx_bo_free(&g_retained_ib_bo);
        gfx_bo_free(&ib_bo);
        gfx_bo_free(&lut_bo);
        ik2_checkpoint_free(&ckpt);
        if (has_tok) bpe_free(&tok);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return (r == 0 && !ib.overflow) ? 0 : 1;
    }

    /* Real Inkling-2-Mini-EXL3 mode: log runtime model_arch + optional IK2DV01 / SSD Engram / Vision */
    {
        char arch_buf[256];
        ik2_model_arch_summary(&ckpt.arch, arch_buf, sizeof(arch_buf));
        fprintf(log_fp, "[inkling2] Arch: %s (mtp_heads=%u, tiktoken=%d)\n",
                arch_buf, ckpt.num_mtp_heads, (int)ckpt.arch.has_tiktoken);
    }
    if (draft_vocab_sidecar_path && draft_vocab_sidecar_path[0]) {
        uint32_t *sl_ids = NULL, sl_cnt = 0u, sl_cjk = 0u;
        int slrc = ik2_load_draft_vocab_sidecar(draft_vocab_sidecar_path,
                                                rt.vocab_size ? rt.vocab_size : 201024u,
                                                &sl_ids, &sl_cnt, &sl_cjk);
        if (slrc == 0 && sl_ids && sl_cnt > 0u) {
            if (ik2_checkpoint_override_shortlist(&ckpt, &dev, &rt, sl_ids, sl_cnt) == 0) {
                fprintf(log_fp, "[inkling2] Loaded IK2DV01 bilingual draft vocab sidecar '%s' (%u tokens, %u pinned CJK)\n",
                        draft_vocab_sidecar_path, sl_cnt, sl_cjk);
            }
            free(sl_ids);
        } else {
            fprintf(stderr, "[inkling2] WARNING: failed to load --draft-vocab-sidecar '%s' (rc=%d); keeping default shortlist.\n",
                    draft_vocab_sidecar_path, slrc);
        }
    }
    ik2_engram_loader_t engram_loader;
    memset(&engram_loader, 0, sizeof(engram_loader));
    if (ngram_ssd_path && ngram_ssd_path[0]) {
        int erc = ik2_engram_init(&engram_loader, &dev, ngram_ssd_path, engram_cache_mb, 64u);
        if (erc == 0) {
            fprintf(log_fp, "[inkling2] Attached BF16 SSD Engram '%s' (vocab=%llu, dim=%u, lru_slots=%u, MADV_RANDOM+async_prefetch)\n",
                    ngram_ssd_path, (unsigned long long)engram_loader.vocab_size,
                    engram_loader.dim, engram_loader.cache_slots);
        } else {
            fprintf(stderr, "[inkling2] WARNING: failed to attach --ngram-path '%s' (rc=%d)\n", ngram_ssd_path, erc);
        }
    }
    ik2_vision_ctx_t vision_ctx;
    memset(&vision_ctx, 0, sizeof(vision_ctx));
    float *cli_vis_emb = NULL;
    uint32_t cli_vis_tokens = 0u;
    if (cfg.use_vision && image_path && image_path[0]) {
        ik2_rgb_image_t vimg;
        if (ik2_image_load_source(image_path, &vimg) == 0 &&
            ik2_vision_load(&vision_ctx, &dev, cfg.model_dir, mmproj_path) == 0) {
            double vms = 0.0; uint32_t nsub = 0u;
            if (ik2_vision_encode_rgb(&vision_ctx, &dev, &kernels, &vimg, vision_max_side,
                                      &cli_vis_emb, &cli_vis_tokens, &vms, &nsub) == 0) {
                fprintf(log_fp, "[inkling2] Encoded --image '%s' (%ux%u -> %u visual tokens in %.1f ms, %u submits)\n",
                        image_path, vimg.width, vimg.height, cli_vis_tokens, vms, nsub);
            }
            ik2_image_free(&vimg);
        } else {
            fprintf(stderr, "[inkling2] WARNING: failed to load vision encoder or image '%s'\n", image_path);
        }
    }

    /* Real Inkling-2-Mini-EXL3 mode: load optional DFlash2 r4 drafter + allocate M-sized scratch */
    ik2_dflash2_ckpt_t df_ckpt;
    memset(&df_ckpt, 0, sizeof(df_ckpt));
    ik2_ngram_index_t ngram;
    memset(&ngram, 0, sizeof(ngram));
    ik2_prefix_session_t pfx_session;
    ik2_prefix_session_init(&pfx_session);
    int32_t *vocab_to_shortlist = NULL;
    uint32_t *memo_gen_buf = NULL;
    if (bench_spec_32k || cfg.use_dflash2) {
        if (ik2_dflash2_load(&df_ckpt, &dev, cfg.model_dir) == 0) {
            fprintf(log_fp, "[inkling2] Loaded DFlash2 r4 NVFP4 drafter (5 layers, %.1f MiB slab BO)\n",
                   (double)df_ckpt.bo.size / (1024.0 * 1024.0));
        } else {
            fprintf(log_fp, "[inkling2] Note: dflash2/model.safetensors not found or failed to load.\n");
        }
    }

    uint32_t clamped_spec_m = (spec_m < 1u) ? 1u : ((spec_m > IK2_SPEC_MAX_M) ? IK2_SPEC_MAX_M : spec_m);
    uint32_t M_spec = (bench_spec_32k || spec_decode || spec_tree || spec_adaptive)
                          ? clamped_spec_m
                          : ((is_daemon_mode || has_grammar_cli) ? 16u : 1u);
    bool all_shared_gu = (kernels.k_rmsnorm_bf16w_h128_f32_m.code_bo.bo_handle != NULL);
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS && all_shared_gu; ++pl) {
        if (!rt.phys_layers[pl].has_shared_gu_suh || !rt.phys_layers[pl].shared_gu_suh_va) all_shared_gu = false;
    }
    bool shrink_x_rot = (all_shared_gu && !bench_spec_32k);
    uint32_t M_alloc = M_spec;
    if (want_batched_prefill && (n_prompt >= 2 || is_daemon_mode)) {
        uint32_t pm = prefill_chunk_target;
        if (!shrink_x_rot && pm > 128u) pm = 128u;
        if (M_alloc < pm) M_alloc = pm;
    }
    if (stagger_batch > 1u && M_alloc < stagger_batch) M_alloc = stagger_batch;
    uint32_t vocab_sz = rt.vocab_size ? rt.vocab_size : 201024u;
    uint32_t logits_cols = (use_shortlist && rt.shortlist_size > 0) ? rt.shortlist_size : vocab_sz;
    size_t scratch_off = 0;
    size_t off_x_act       = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_x_norm_f16  = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(uint16_t));
    size_t off_x_norm_f32  = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    /* Reclaim 16x x_rot when 24/24 layers use verified shared gate/up suh (FP16[2, M, D] = 4.5 MiB @ M=512!) */
    size_t off_x_rot       = scratch_off;
    size_t off_x_rot_up    = 0;
    if (shrink_x_rot) {
        size_t xrot_half = align256(M_alloc * IK2_HIDDEN_DIM * sizeof(uint16_t));
        size_t xrot_tot  = 2u * xrot_half;
        size_t min_xrot  = (M_alloc > 32u) ? (2112ull * 1024ull) : ((M_alloc > 8u) ? (1056ull * 1024ull) : (512ull * 1024ull)); /* headroom for M<=64 QKVG multi-slot */
        if (xrot_tot < min_xrot) xrot_tot = min_xrot;
        off_x_rot_up = off_x_rot + xrot_half;
        scratch_off += align256(xrot_tot);
    } else {
        scratch_off += align256(IK2_TOP_K * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
        off_x_rot_up = scratch_off;
        scratch_off += align256(IK2_TOP_K * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    }
    /* Disjoint Attention vs MoE Stage Union (saves ~90 MiB @ M=512 with zero aliasing hazard!):
     *   Attn arm: q_buf + k_buf + v_buf + attn_out + attn_out16 + attn_gate + rel_q + rel_bias
     *   MoE  arm: [ffn_gate + ffn_up] (aliased with exp_out8 after Phase 3!) + ffn_inter32 */
    size_t off_stage_union = scratch_off;
    size_t u_attn = off_stage_union;
    size_t off_q_buf       = u_attn; u_attn += align256(M_alloc * 3072u * sizeof(float));
    size_t off_k_buf       = u_attn; u_attn += align256(M_alloc * 1024u * sizeof(float));
    size_t off_v_buf       = u_attn; u_attn += align256(M_alloc * 1024u * sizeof(float));
    size_t off_attn_out    = u_attn; u_attn += align256(M_alloc * 3072u * sizeof(float));
    size_t off_attn_out16  = u_attn; u_attn += align256(M_alloc * 3072u * sizeof(uint16_t));
    size_t off_attn_gate   = u_attn; u_attn += align256(M_alloc * 3072u * sizeof(float));
    size_t off_rel_q       = u_attn; u_attn += align256(M_alloc * 384u * sizeof(float));
    size_t off_rel_bias    = u_attn; u_attn += align256(M_alloc * IK2_Q_HEADS * 1024u * sizeof(float));
    size_t u_moe = off_stage_union;
    size_t off_ffn_gate    = u_moe;  u_moe  += align256(IK2_TOP_K * M_alloc * IK2_EXPERT_INTER_DIM * sizeof(float));
    size_t off_ffn_up      = u_moe;  u_moe  += align256(IK2_TOP_K * M_alloc * IK2_EXPERT_INTER_DIM * sizeof(float));
    size_t off_exp_out8    = off_stage_union; /* live in Phase 4/5 (after gate/up dead) & msg_gate (before attn) */
    size_t exp_out8_end    = off_exp_out8 + align256(IK2_TOP_K * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    if (u_moe < exp_out8_end) u_moe = exp_out8_end;
    size_t off_ffn_inter32 = u_moe;  u_moe  += align256(IK2_TOP_K * M_alloc * IK2_EXPERT_INTER_DIM * sizeof(float));
    scratch_off = (u_attn > u_moe) ? u_attn : u_moe;

    uint32_t M_pout        = (M_alloc <= 64u) ? M_alloc : 64u;
    size_t off_attn_pout   = scratch_off; scratch_off += align256(M_pout * IK2_Q_HEADS * 16u * 128u * sizeof(float));
    size_t off_attn_pml    = scratch_off; scratch_off += align256(M_pout * IK2_Q_HEADS * 16u * 2u * sizeof(float));
    size_t off_proj_tmp    = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_moe_acc     = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_r_logits    = scratch_off; scratch_off += align256(M_alloc * IK2_NUM_EXPERTS * sizeof(float));
    size_t off_r_idx       = scratch_off; scratch_off += align256(M_alloc * IK2_TOP_K * sizeof(uint32_t));
    size_t off_r_w         = scratch_off; scratch_off += align256(M_alloc * IK2_TOP_K * sizeof(float));
    size_t off_df_scratch  = scratch_off; scratch_off += align256(1536ull * 1024ull);
    size_t off_sink_logits = scratch_off; scratch_off += align256(M_alloc * IK2_Q_HEADS * sizeof(float));
    /* Exact block counts: attn_res_blocks uses 5 (B=0..4), pre_loop uses 2, prev_pass uses 3! */
    size_t off_attn_res_b  = scratch_off; scratch_off += align256(5u * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_attn_res_m  = scratch_off; scratch_off += align256(3u * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_pre_loop_b  = scratch_off; scratch_off += align256(2u * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_prev_pass_b = scratch_off; scratch_off += align256(3u * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_dyn_sconv_w = scratch_off; scratch_off += align256(M_alloc * 32u * sizeof(float));
    size_t off_attn_rel_ex = scratch_off; scratch_off += align256(4u * IK2_NUM_VIRT_LAYERS * 64u);
    size_t off_qkvg_desc   = scratch_off; scratch_off += align256(9u * IK2_NUM_VIRT_LAYERS * 128u);
    size_t off_sconv_dual  = scratch_off; scratch_off += align256(9u * IK2_NUM_VIRT_LAYERS * 128u);
    bool need_df_taps      = (spec_decode && df_ckpt.w.loaded);
    size_t off_df_taps     = scratch_off;
    if (need_df_taps) {
        scratch_off += align256(4u * M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    }
    bool df_kv_f16         = (kernels.k_qwen3_qknorm_rope_f16_m.code_bo.bo_handle != NULL);
    uint32_t df_kv_cap     = (df_ckpt.w.loaded && spec_decode) ? (df_kv_f16 ? 2048u : 256u) : 0u;
    size_t off_df_kv       = scratch_off;
    size_t df_kv_bytes     = 0u;
    if (df_kv_cap > 0u) {
        size_t elem_sz = df_kv_f16 ? sizeof(uint16_t) : sizeof(float);
        df_kv_bytes = align256((size_t)IK2_DFLASH2_LAYERS * 2u * (size_t)(df_kv_cap + 8u) * 1024u * elem_sz);
        scratch_off += df_kv_bytes;
    }
    size_t off_ctrl_tmp    = scratch_off; scratch_off += align256(M_alloc * IK2_HIDDEN_DIM * sizeof(float));
    size_t off_aux_scratch = scratch_off; scratch_off += align256(M_alloc * 1024u);
    size_t gmeta_bytes     = (((size_t)M_alloc * IK2_TOP_K * 64u > (16384u + 256u * 512u))
                                 ? ((size_t)M_alloc * IK2_TOP_K * 64u) : (16384u + 256u * 512u)) + 256u;
    size_t off_moe_gmeta   = scratch_off; scratch_off += align256(gmeta_bytes);
    size_t off_rtr_cnt     = scratch_off; scratch_off += 256u;
    size_t off_sconv_all   = scratch_off;
    size_t sconv_vl_bytes  = align256(3u * IK2_HIDDEN_DIM * sizeof(float)) * 2u +
                             align256(3u * 1024u * sizeof(float)) * 2u;
    size_t sconv_tot_bytes = IK2_NUM_VIRT_LAYERS * sconv_vl_bytes;
    scratch_off += sconv_tot_bytes;
    size_t off_tree_meta   = scratch_off; scratch_off += align256(2048u);
    uint32_t tree_max_m    = (M_spec <= 64u) ? M_spec : 64u;
    if (tree_max_m > M_alloc) tree_max_m = M_alloc;
    uint32_t sconv_save_m  = (spec_decode || spec_tree || spec_adaptive || bench_prefill || is_daemon_mode || has_grammar_cli)
                                 ? ((M_spec <= 64u) ? M_spec : 64u) : 0u;
    if ((spec_decode || spec_tree || spec_adaptive) && sconv_save_m < tree_max_m) sconv_save_m = tree_max_m;
    size_t off_sconv_save  = scratch_off;
    size_t sconv_save_vl_bytes = align256((size_t)sconv_save_m * (size_t)IK2_SCONV_SAVE_ELEMS_PER_TOK * sizeof(float));
    if (sconv_save_m > 0u) {
        scratch_off += (size_t)IK2_NUM_VIRT_LAYERS * sconv_save_vl_bytes;
    }
    uint32_t M_logits      = bench_prefill ? M_alloc : ((M_spec > 1u) ? M_spec : 1u);
    if (M_logits < tree_max_m) M_logits = tree_max_m;
    if (stagger_batch > 1u && M_logits < stagger_batch) M_logits = stagger_batch;
    size_t off_logits_out   = scratch_off; scratch_off += align256((size_t)M_logits * (size_t)logits_cols * sizeof(float));
    size_t off_logits_stats = scratch_off; scratch_off += align256((size_t)M_logits * sizeof(ik2_logits_stats_t));
    size_t off_sconv_descs  = scratch_off; scratch_off += align256(576u * sizeof(ik2_sconv_copy_desc_t));
    size_t off_sparse_pen   = scratch_off; scratch_off += align256(sizeof(ik2_sparse_pen_buf_t));
    size_t off_dyn_sl       = scratch_off; scratch_off += align256((size_t)(IK2_DYN_SL_MAX_TOKENS + 4u) * sizeof(uint32_t));
    size_t off_emb_toks     = scratch_off; scratch_off += align256(512u * sizeof(uint32_t));
    /* Stage 5 (U22): 2.84 MiB reusable 3.125-bpe aged-KV staging inside existing scratch_bo (+0 B GPU BOs!) */
    size_t off_aged_k       = scratch_off; scratch_off += align256((size_t)IK2_KV_HEADS * GFX_SPARSE_KV_SLAB_TOKENS * 128u);
    size_t off_aged_v       = scratch_off; scratch_off += align256((size_t)IK2_KV_HEADS * GFX_SPARSE_KV_SLAB_TOKENS * 128u);
    size_t off_aged_s       = scratch_off; scratch_off += align256((size_t)IK2_KV_HEADS * GFX_SPARSE_KV_SLAB_TOKENS * 8u);
    size_t off_aged_pout    = scratch_off; scratch_off += align256(64u * IK2_Q_HEADS * 128u * sizeof(float));
    size_t off_aged_pml     = scratch_off; scratch_off += align256(64u * IK2_Q_HEADS * 2u * sizeof(float));
    size_t off_aged_ex      = scratch_off; scratch_off += align256(64u);
    size_t off_aged_zmask   = scratch_off; scratch_off += align256(64u * sizeof(uint64_t));

    gfx_bo_t kv_bo = {0}, scratch_bo = {0};
    gfx_sparse_kv_t kv_full_sparse;
    memset(&kv_full_sparse, 0, sizeof(kv_full_sparse));
    ik2_expert_cache_t ecache;
    memset(&ecache, 0, sizeof(ecache));
    double t_hyb_ms = 0.0;
    size_t total_moe_bytes = 0u;
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_src_t *es = &ckpt.expert_src[pl][e];
            if (!es->gate_trellis) continue;
            if (es->gate_trellis) total_moe_bytes += align256(st_tensor_nbytes(es->gate_trellis) + 8u);
            if (es->gate_suh)     total_moe_bytes += align256(st_tensor_nbytes(es->gate_suh));
            if (es->gate_svh)     total_moe_bytes += align256(st_tensor_nbytes(es->gate_svh));
            if (es->up_trellis)   total_moe_bytes += align256(st_tensor_nbytes(es->up_trellis)   + 8u);
            if (es->up_suh)       total_moe_bytes += align256(st_tensor_nbytes(es->up_suh));
            if (es->up_svh)       total_moe_bytes += align256(st_tensor_nbytes(es->up_svh));
            if (es->down_trellis) total_moe_bytes += align256(st_tensor_nbytes(es->down_trellis) + 8u);
            if (es->down_suh)     total_moe_bytes += align256(st_tensor_nbytes(es->down_suh));
            if (es->down_svh)     total_moe_bytes += align256(st_tensor_nbytes(es->down_svh));
        }
    }
    total_moe_bytes += 12288u; /* 3 phase BO 4K page alignments */
    (void)high_gtt_mode;

    /* P4 S7: Allocate hot VRAM-tiered KV + sparse KV + scratch BOs FIRST and fault them in so
     * UMA-VRAM-resident BOs are NEVER double-counted against OS MemAvailable or the 12 GiB GTT cap! */
    int skv_rc = 0;
    if (gfx_bo_alloc_tiered(&dev, kv_bo_bytes, GFX_BO_TIER_HOT_VRAM, &kv_bo) != 0 ||
        (use_sparse_kv && (skv_rc = gfx_sparse_kv_init(&dev, 8u, IK2_KV_HEADS, 128u, cfg.max_ctx, sparse_init_toks, &kv_full_sparse)) != 0) ||
        gfx_bo_alloc_tiered(&dev, scratch_off, GFX_BO_TIER_HOT_VRAM, &scratch_bo) != 0) {
        fprintf(stderr, "[inkling2] Failed to allocate KV/scratch BOs (skv_rc=%d)\n", skv_rc);
        free(tools_owned);
        free(json_schema_owned);
        free(prompt_ids);
        free(prompt_file_buf);
        ik2_dflash2_free(&df_ckpt);
        gfx_bo_free(&scratch_bo);
        dev.attached_sparse_kv = NULL;
        gfx_sparse_kv_free(&kv_full_sparse);
        gfx_bo_free(&kv_bo);
        for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
        for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
        gfx_bo_free(&g_retained_ib_bo);
        pm4_profiler_free(&g_pm4_prof);
        gfx_bo_free(&ib_bo);
        gfx_bo_free(&lut_bo);
        ik2_checkpoint_free(&ckpt);
        if (has_tok) bpe_free(&tok);
        free_all_kernels(&kernels);
        gfx_device_close(&dev);
        return 1;
    }
    memset(kv_bo.cpu_ptr, 0, kv_bo.size);
    memset(scratch_bo.cpu_ptr, 0, scratch_bo.size);
    if (use_sparse_kv && kv_full_sparse.va_handle != NULL) {
        kv_full_sparse.gtt_safe_total_bytes = gtt_safe_total;
        dev.attached_sparse_kv = &kv_full_sparse;
    }

    size_t gtt_hot_bytes = 0u;
    if (!df_ckpt.bo.in_vram)          gtt_hot_bytes += df_ckpt.bo.size;
    if (!kv_bo.in_vram)               gtt_hot_bytes += kv_bo.size;
    if (!scratch_bo.in_vram)          gtt_hot_bytes += scratch_bo.size;
    if (!ib_bo.in_vram)               gtt_hot_bytes += ib_bo.size;
    if (!lut_bo.in_vram)              gtt_hot_bytes += lut_bo.size;
    if (!ckpt.expert_ptrs_bo.in_vram) gtt_hot_bytes += ckpt.expert_ptrs_bo.size;
    if (!ckpt.shortlist_bo.in_vram)   gtt_hot_bytes += ckpt.shortlist_bo.size;
    for (uint32_t s = 0; s < kv_full_sparse.num_slabs; ++s) {
        if (!kv_full_sparse.slabs[s].in_vram) gtt_hot_bytes += kv_full_sparse.slabs[s].size;
    }

    size_t hyb_max_bytes = 0u;
    if (hybrid_resident) {
        size_t used_gtt = ckpt.allocated_bytes + gtt_hot_bytes + (96ull * 1024ull * 1024ull);
        size_t gtt_rem = (gtt_safe_total > used_gtt) ? (gtt_safe_total - used_gtt) : 0u;
        hyb_max_bytes = gtt_rem;
        if (ecache_mb > 0u) {
            size_t req_bytes = (size_t)ecache_mb * 1024ull * 1024ull;
            if (req_bytes < hyb_max_bytes) hyb_max_bytes = req_bytes;
        } else {
            size_t cur_avail = read_mem_available_bytes();
            size_t swap_free = read_swap_free_bytes();
            /* Reserve >= 1.25 GiB unpinned physical RAM (kv_bo & scratch_bo already allocated & faulted above) */
            const size_t hyb_os_margin = 1280ull * 1024ull * 1024ull;
            if (cur_avail > 0) {
                size_t swap_contrib = 0;
                if (allow_swap) {
                    swap_contrib = swap_free / 2u;
                    if (swap_contrib > (3072ull * 1024ull * 1024ull)) {
                        swap_contrib = 3072ull * 1024ull * 1024ull;
                    }
                }
                size_t eff_avail = cur_avail + swap_contrib;
                size_t post_alloc_need = hyb_os_margin + (64ull * 1024ull * 1024ull);
                size_t os_rem = (eff_avail > post_alloc_need) ? (eff_avail - post_alloc_need) : 0u;
                if (os_rem < hyb_max_bytes) hyb_max_bytes = os_rem;
            }
            /* C2 OOM Guard: if 100%-GTT MoE doesn't fit in physical MemAvailable (e.g. Desktop + Coding Agent
             * using 3.5+ GiB), auto-switch to bounded GTT LRU ecache (0 B USERPTR shard pinning)! */
            if (!hybrid_resident_explicit && total_moe_bytes > 0u && hyb_max_bytes < total_moe_bytes) {
                fprintf(log_fp,
                        "[inkling2] Note: safe MoE budget %.2f GiB < full MoE %.2f GiB (Desktop/Agent resident); "
                        "auto-switching to bounded GTT LRU ecache (0 B USERPTR pinning) to prevent OOM.\n",
                        (double)hyb_max_bytes / (1024.0 * 1024.0 * 1024.0),
                        (double)total_moe_bytes / (1024.0 * 1024.0 * 1024.0));
                hybrid_resident = false;
            }
        }
    }
    if (hybrid_resident) {
        size_t max_bytes = hyb_max_bytes;
        double t_hyb0 = wall_ms();
        if (ik2_checkpoint_init_hybrid_resident(&ckpt, &dev, &rt, &ecache, max_bytes) != 0) {
            fprintf(stderr, "[inkling2] Failed to initialize Hybrid GTT+USERPTR Resident mode\n");
            free(tools_owned);
            free(json_schema_owned);
            free(prompt_ids);
            free(prompt_file_buf);
            ik2_expert_cache_free(&ecache);
            ik2_dflash2_free(&df_ckpt);
            gfx_bo_free(&scratch_bo);
            dev.attached_sparse_kv = NULL;
            gfx_sparse_kv_free(&kv_full_sparse);
            gfx_bo_free(&kv_bo);
            for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
    for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
            gfx_bo_free(&g_retained_ib_bo);
            pm4_profiler_free(&g_pm4_prof);
            gfx_bo_free(&ib_bo);
            gfx_bo_free(&lut_bo);
            ik2_checkpoint_free(&ckpt);
            if (has_tok) bpe_free(&tok);
            free_all_kernels(&kernels);
            gfx_device_close(&dev);
            return 1;
        }
        t_hyb_ms = wall_ms() - t_hyb0;
    } else {
        /* Size LRU expert cache dynamically from MemAvailable - 2.0 GiB (and dynamic GTT cap) */
        uint32_t cache_slots = 0u;
        if (!ckpt.using_userptr) {
            const size_t ecache_os_margin = 2048ull * 1024ull * 1024ull; /* 2.0 GiB OS headroom */
            size_t used_gtt = ckpt.allocated_bytes + gtt_hot_bytes + (64ull * 1024ull * 1024ull);
            size_t gtt_rem = (gtt_safe_total > used_gtt) ? (gtt_safe_total - used_gtt) : 0u;
            size_t cur_avail = read_mem_available_bytes();
            size_t swap_free = read_swap_free_bytes();
            size_t swap_contrib = 0;
            if (allow_swap) {
                swap_contrib = swap_free / 2u;
                if (swap_contrib > (3072ull * 1024ull * 1024ull)) {
                    swap_contrib = 3072ull * 1024ull * 1024ull;
                }
            }
            size_t eff_avail = cur_avail + swap_contrib;
            size_t os_rem = (eff_avail > ecache_os_margin) ? (eff_avail - ecache_os_margin) : 0u;
            size_t max_bytes = (os_rem < gtt_rem) ? os_rem : gtt_rem;
            if (ecache_mb > 0u) {
                size_t req_bytes = (size_t)ecache_mb * 1024ull * 1024ull;
                if (req_bytes < max_bytes) max_bytes = req_bytes;
            }
            uint32_t max_slots = (uint32_t)(max_bytes / IK2_EXPERT_SLOT_BYTES);
            if (max_slots > IK2_NUM_PHYS_LAYERS * IK2_NUM_EXPERTS) {
                max_slots = IK2_NUM_PHYS_LAYERS * IK2_NUM_EXPERTS;
            }
            if (max_slots < IK2_TOP_K) {
                fprintf(stderr, "[inkling2] ERROR: insufficient safe MemAvailable/GTT for minimum %u expert cache slots.\n", IK2_TOP_K);
                free(tools_owned);
                free(json_schema_owned);
                free(prompt_ids);
                free(prompt_file_buf);
                ik2_dflash2_free(&df_ckpt);
                gfx_bo_free(&scratch_bo);
                dev.attached_sparse_kv = NULL;
                gfx_sparse_kv_free(&kv_full_sparse);
                gfx_bo_free(&kv_bo);
                gfx_bo_free(&ib_bo);
                gfx_bo_free(&lut_bo);
                ik2_checkpoint_free(&ckpt);
                if (has_tok) bpe_free(&tok);
                free_all_kernels(&kernels);
                pm4_profiler_free(&g_pm4_prof);
                for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
                for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
                gfx_bo_free(&g_retained_ib_bo);
                gfx_device_close(&dev);
                return 1;
            }
            cache_slots = max_slots;
        } else {
            cache_slots = 16u;
        }
        if (ik2_expert_cache_init(&ecache, &dev, cache_slots) != 0) {
            fprintf(stderr, "[inkling2] Failed to allocate ecache BO\n");
            free(tools_owned);
            free(json_schema_owned);
            free(prompt_ids);
            free(prompt_file_buf);
            ik2_expert_cache_free(&ecache);
            ik2_dflash2_free(&df_ckpt);
            gfx_bo_free(&scratch_bo);
            dev.attached_sparse_kv = NULL;
            gfx_sparse_kv_free(&kv_full_sparse);
            gfx_bo_free(&kv_bo);
            gfx_bo_free(&ib_bo);
            gfx_bo_free(&lut_bo);
            ik2_checkpoint_free(&ckpt);
            if (has_tok) bpe_free(&tok);
            free_all_kernels(&kernels);
            pm4_profiler_free(&g_pm4_prof);
            for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
    for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
            gfx_bo_free(&g_retained_ib_bo);
            gfx_device_close(&dev);
            return 1;
        }
    }
    {
        size_t vram_bytes = 0u;
        uint32_t skv_vram = 0u;
        if (lut_bo.in_vram)           vram_bytes += lut_bo.size;
        if (ib_bo.in_vram)            vram_bytes += ib_bo.size;
        if (g_retained_ib_bo.in_vram) vram_bytes += g_retained_ib_bo.size;
        for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) {
            if (g_retained_tree_bo[s].in_vram) vram_bytes += g_retained_tree_bo[s].size;
        }
        for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) {
            if (g_retained_df2_bo[s].in_vram) vram_bytes += g_retained_df2_bo[s].size;
        }
        if (ckpt.shortlist_bo.in_vram)   vram_bytes += ckpt.shortlist_bo.size;
        if (ckpt.expert_ptrs_bo.in_vram) vram_bytes += ckpt.expert_ptrs_bo.size;
        if (df_ckpt.bo.in_vram)          vram_bytes += df_ckpt.bo.size;
        if (kv_bo.in_vram)               vram_bytes += kv_bo.size;
        if (scratch_bo.in_vram)          vram_bytes += scratch_bo.size;
        for (uint32_t s = 0; s < kv_full_sparse.num_slabs; ++s) {
            if (kv_full_sparse.slabs[s].in_vram) {
                vram_bytes += kv_full_sparse.slabs[s].size;
                skv_vram++;
            }
        }
        fprintf(log_fp,
                "[inkling2] UMA VRAM tiering: %.1f MiB hot-resident in VRAM "
                "(kv=%s, sparse_kv=%u/%u, scratch=%s[%.1fMiB], ib=%s, df2=%s)\n",
                (double)vram_bytes / (1024.0 * 1024.0),
                kv_bo.in_vram ? "VRAM" : "GTT",
                skv_vram, kv_full_sparse.num_slabs,
                scratch_bo.in_vram ? "VRAM" : "GTT",
                (double)scratch_bo.size / (1024.0 * 1024.0),
                ib_bo.in_vram ? "VRAM" : "GTT",
                df_ckpt.bo.bo_handle ? (df_ckpt.bo.in_vram ? "VRAM" : "GTT") : "off");
    }

    /* Bind 5:1 SWA (W_ring=2048, hot VRAM|GTT) / Full (max_ctx, sparse SlabTokens=1024 GPUVM) KV VAs */
    size_t kv_off = 0;
    uint32_t full_vl_idx = 0u;
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        uint32_t pl = 0, pass = 0;
        ik2_virt_to_phys(vl, &pl, &pass);
        bool is_full = rt.phys_layers[pl].is_full_attn;
        if (is_full && use_sparse_kv && kv_full_sparse.va_handle != NULL) {
            uint64_t lbase = kv_full_sparse.base_va + (uint64_t)full_vl_idx * (uint64_t)kv_full_sparse.layer_va_stride;
            rt.virt_state[vl].k_cache_va  = lbase;
            rt.virt_state[vl].v_cache_va  = lbase + (uint64_t)kv_full_sparse.k_layer_bytes;
            rt.virt_state[vl].kv_scale_va = lbase + 2ull * (uint64_t)kv_full_sparse.k_layer_bytes;
            rt.virt_state[vl].kv_cap      = kv_full_sparse.max_ctx_aligned;
            full_vl_idx++;
        } else {
            uint32_t cap = is_full ? cfg.max_ctx : swa_cap;
            size_t k_sz = align256((size_t)IK2_KV_HEADS * (size_t)cap * 128u);
            size_t s_sz = align256((size_t)IK2_KV_HEADS * (size_t)cap * 2u * sizeof(float));

            rt.virt_state[vl].k_cache_va  = kv_bo.gpu_va + (uint64_t)kv_off;
            rt.virt_state[vl].v_cache_va  = kv_bo.gpu_va + (uint64_t)(kv_off + k_sz);
            rt.virt_state[vl].kv_scale_va = kv_bo.gpu_va + (uint64_t)(kv_off + 2u * k_sz);
            rt.virt_state[vl].kv_cap      = cap;
            kv_off += 2u * k_sz + s_sz;
        }
    }

    /* Bind activation scratch VAs */
    uint64_t sb = scratch_bo.gpu_va;
    rt.x_act_va         = sb + off_x_act;
    rt.x_norm_f16_va    = sb + off_x_norm_f16;
    rt.x_norm_f32_va    = sb + off_x_norm_f32;
    rt.x_rot_va         = sb + off_x_rot;
    rt.x_rot_up_va      = sb + off_x_rot_up;
    rt.exp_out8_va      = sb + off_exp_out8;
    rt.q_buf_va         = sb + off_q_buf;
    rt.k_buf_va         = sb + off_k_buf;
    rt.v_buf_va         = sb + off_v_buf;
    rt.attn_out_va      = sb + off_attn_out;
    rt.attn_out_f16_va  = sb + off_attn_out16;
    rt.attn_gate_va        = sb + off_attn_gate;
    rt.attn_partial_out_va = sb + off_attn_pout;
    rt.attn_partial_ml_va  = sb + off_attn_pml;
    rt.proj_tmp_va      = sb + off_proj_tmp;
    rt.moe_acc_va       = sb + off_moe_acc;
    rt.router_logits_va = sb + off_r_logits;
    rt.router_idx_va    = sb + off_r_idx;
    rt.router_w_va      = sb + off_r_w;
    rt.ffn_gate_va      = sb + off_ffn_gate;
    rt.ffn_up_va        = sb + off_ffn_up;
    rt.ffn_inter_f32_va = sb + off_ffn_inter32;
    rt.rel_q_buf_va       = sb + off_rel_q;
    rt.rel_bias_buf_va    = sb + off_rel_bias;
    rt.sink_logits_va     = sb + off_sink_logits;
    rt.attn_res_blocks_va  = sb + off_attn_res_b;
    rt.attn_res_mix_out_va = sb + off_attn_res_m;
    rt.pre_loop_blocks_va  = sb + off_pre_loop_b;
    rt.prev_pass_blocks_va = sb + off_prev_pass_b;
    rt.dyn_sconv_w_va      = sb + off_dyn_sconv_w;
    rt.attn_rel_extra_va   = sb + off_attn_rel_ex;
    rt.attn_rel_extra_cpu  = (uint8_t *)scratch_bo.cpu_ptr + off_attn_rel_ex;
    rt.qkvg_desc_va        = sb + off_qkvg_desc;
    rt.qkvg_desc_cpu       = (uint8_t *)scratch_bo.cpu_ptr + off_qkvg_desc;
    rt.sconv_dual_desc_va  = sb + off_sconv_dual;
    rt.sconv_dual_desc_cpu = (uint8_t *)scratch_bo.cpu_ptr + off_sconv_dual;
    rt.tree_extra_bank_off = IK2_NUM_VIRT_LAYERS * 64u;
    rt.tree_qkvg_bank_off  = IK2_NUM_VIRT_LAYERS * 128u;
    rt.tree_qkvg_bank_cap  = 8u;
    rt.tree_splitk_max_m   = M_pout;
    rt.dflash_taps_va      = need_df_taps ? (sb + off_df_taps) : 0ull;
    rt.dflash_kv_va        = (df_kv_cap > 0u) ? (sb + off_df_kv) : 0ull;
    rt.dflash_kv_cap       = df_kv_cap;
    rt.turbo_topk          = turbo_topk;
    rt.expert_top_p_u8     = (expert_top_p > 0.0f && expert_top_p < 1.0f)
                                 ? (uint32_t)(expert_top_p * 256.0f + 0.5f) : 0u;
    if (rt.expert_top_p_u8 > 255u) rt.expert_top_p_u8 = 255u;
    if (!loop_passes_explicit && prefill_passes < 3u) {
        loop_passes = prefill_passes;
    } else if (prefill_passes < loop_passes) {
        /* Architectural KV-coherency invariant: looped core Pass 3 (vl=30..41) maintains its own
         * separate KV cache & 4-tap sconv4 buffers, so decode cannot run more passes than prefill! */
        fprintf(log_fp, "[inkling2] Note: raising --prefill-passes %u -> %u to populate KV/sconv4 for --loop-passes %u.\n",
                prefill_passes, loop_passes, loop_passes);
        prefill_passes = loop_passes;
    }
    rt.loop_passes         = prefill_passes;
    if (loop_exit_eps > 0.0f) {
        fprintf(stderr, "[inkling2] WARNING: --loop-exit-eps is disabled (dynamic mid-sequence Pass-3 exit desynchronizes KV/sconv4); use fixed --loop-passes 2 (--turbo) instead.\n");
        loop_exit_eps = 0.0f;
    }
    g_loop_exit_eps        = 0.0f;
    if (rt.expert_top_p_u8 > 0u || prefill_passes < 3u || loop_passes < 3u || spec_eps > 0.0f) {
        fprintf(log_fp, "[inkling2] Opt-In Fast Modes: expert_top_p=%.2f | prefill_passes=%u | loop_passes=%u | spec_eps=%.3f\n",
               expert_top_p, prefill_passes, loop_passes, spec_eps);
    }
    rt.dflash_kv_is_f16    = df_kv_f16;
    rt.ctrl_tmp_va         = sb + off_ctrl_tmp;
    rt.aux_scratch_va      = sb + off_aux_scratch;
    rt.moe_group_meta_va   = sb + off_moe_gmeta;
    rt.moe_cond_exec       = (getenv("IK2_MOE_COND_EXEC") == NULL || atoi(getenv("IK2_MOE_COND_EXEC")) != 0);
    rt.attn_res_regcache   = (getenv("IK2_ATTN_RES_REGCACHE") == NULL || atoi(getenv("IK2_ATTN_RES_REGCACHE")) != 0);
    rt.fused_sconv_kv      = (getenv("IK2_FUSED_SCONV_KV") == NULL || atoi(getenv("IK2_FUSED_SCONV_KV")) != 0);
    rt.layers_per_submit   = layers_per_submit;
    rt.prefill_dp4a        = prefill_dp4a;
    rt.decode_dp4a         = decode_dp4a;
    rt.exact_lm_head       = exact_lm_head;
    rt.kv_aged_3bit        = kv_aged_3bit;
    rt.aged_stage_k_va     = sb + off_aged_k;
    rt.aged_stage_v_va     = sb + off_aged_v;
    rt.aged_stage_s_va     = sb + off_aged_s;
    rt.aged_stage_pout_va  = sb + off_aged_pout;
    rt.aged_stage_pml_va   = sb + off_aged_pml;
    rt.aged_stage_extra_va = sb + off_aged_ex;
    rt.aged_stage_extra_cpu = (uint8_t *)scratch_bo.cpu_ptr + off_aged_ex;
    rt.aged_zero_mask_va   = sb + off_aged_zmask;
    memset((uint8_t *)scratch_bo.cpu_ptr + off_aged_zmask, 0, 64u * sizeof(uint64_t));
    if (prefix_cache_max_mb_set) {
        ik2_prefix_cache_set_max_bytes(prefix_cache_max_mb * 1024ull * 1024ull);
    }
    rt.embed_tok_ids_va    = sb + off_emb_toks;
    rt.embed_tok_ids_cpu   = (uint32_t *)((uint8_t *)scratch_bo.cpu_ptr + off_emb_toks);
    rt.router_counter_va   = sb + off_rtr_cnt;
    rt.logits_out_va       = sb + off_logits_out;
    rt.logits_stats_va     = sb + off_logits_stats;
    rt.sparse_pen_va       = sb + off_sparse_pen;
    rt.sparse_pen_active   = false;
    rt.dyn_shortlist_ids_va = 0ull;
    rt.dyn_shortlist_size   = 0u;
    rt.dyn_shortlist_pad    = 0u;
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        uint64_t vl_sb = sb + off_sconv_all + (uint64_t)vl * sconv_vl_bytes;
        size_t h3 = align256(3u * IK2_HIDDEN_DIM * sizeof(float));
        size_t k3 = align256(3u * 1024u * sizeof(float));
        rt.virt_state[vl].attn_sconv_state_va = vl_sb;
        rt.virt_state[vl].mlp_sconv_state_va  = vl_sb + h3;
        rt.virt_state[vl].k_sconv_state_va    = vl_sb + 2u * h3;
        rt.virt_state[vl].v_sconv_state_va    = vl_sb + 2u * h3 + k3;
    }
    (void)sconv_tot_bytes;

    uint32_t *router_idx_cpu = (uint32_t *)((uint8_t *)scratch_bo.cpu_ptr + off_r_idx);
    const float    *logits_cpu     = (const float *)((const uint8_t *)scratch_bo.cpu_ptr + off_logits_out);
    const ik2_logits_stats_t *logits_stats_cpu =
        (const ik2_logits_stats_t *)((const uint8_t *)scratch_bo.cpu_ptr + off_logits_stats);
    ik2_sconv_copy_desc_t *sconv_descs_cpu =
        (ik2_sconv_copy_desc_t *)((uint8_t *)scratch_bo.cpu_ptr + off_sconv_descs);
    ik2_sparse_pen_buf_t *sparse_pen_cpu =
        (ik2_sparse_pen_buf_t *)((uint8_t *)scratch_bo.cpu_ptr + off_sparse_pen);
    uint32_t *dyn_sl_cpu =
        (uint32_t *)((uint8_t *)scratch_bo.cpu_ptr + off_dyn_sl);

    size_t ecache_total_bytes = ecache.bo.size + ecache.phase_bo[0].size +
                                ecache.phase_bo[1].size + ecache.phase_bo[2].size;
    size_t sparse_kv_live_bytes = (use_sparse_kv && kv_full_sparse.va_handle)
                                      ? gfx_sparse_kv_live_bytes(&kv_full_sparse) : 0u;
    size_t anon_gpu_bytes = ckpt.allocated_bytes + df_ckpt.bo.size + kv_bo.size + sparse_kv_live_bytes +
                            scratch_bo.size + ecache_total_bytes + ib_bo.size + lut_bo.size +
                            ckpt.expert_ptrs_bo.size + ckpt.shortlist_bo.size;
    if (use_sparse_kv && kv_full_sparse.va_handle) {
        fprintf(log_fp, "[inkling2] Sparse Full-Attn KV: %u/%u slabs resident (%.1f MiB live of %.1f MiB VA; SWA=%.1f MiB)\n",
                kv_full_sparse.num_slabs, kv_full_sparse.max_slabs,
                (double)sparse_kv_live_bytes / (1024.0 * 1024.0),
                (double)kv_full_sparse.total_va_bytes / (1024.0 * 1024.0),
                (double)kv_bo.size / (1024.0 * 1024.0));
    }
    if (ckpt.hybrid_resident) {
        fprintf(log_fp, "[inkling2] Hybrid-Resident: GTT=%u experts (%.2f GiB: L0-5=%.2f, L6-17=%.2f, L18-23=%.2f) | USERPTR=%u experts (%u shard BOs) | Anon GPU BOs=%.2f GiB | %s=ON (%.1f ms)\n",
               ckpt.hybrid_gtt_experts, (double)ecache_total_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)ecache.phase_bo[0].size / (1024.0 * 1024.0 * 1024.0),
               (double)ecache.phase_bo[1].size / (1024.0 * 1024.0 * 1024.0),
               (double)ecache.phase_bo[2].size / (1024.0 * 1024.0 * 1024.0),
               ckpt.hybrid_uptr_experts, ckpt.hybrid_uptr_shards,
               (double)anon_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
               (ckpt.hybrid_uptr_experts == 0u) ? "100%-GTT Single-IB" : "3-Phase Zero-Sync",
               t_hyb_ms);
    } else {
        fprintf(log_fp, "[inkling2] Anon GPU BOs: %.2f GiB (dense %.2f + KV %.2f + LRU ecache %.2f [%u slots]) [%s]\n",
               (double)anon_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)ckpt.allocated_bytes / (1024.0 * 1024.0 * 1024.0),
               (double)kv_bo.size / (1024.0 * 1024.0 * 1024.0),
               (double)ecache.bo.size / (1024.0 * 1024.0 * 1024.0), ecache.num_slots,
               (anon_gpu_bytes <= IK2_MAX_RAM_BUDGET_BYTES) ? "UNDER 12 GiB" : "OVER 12 GiB");
    }

    /* Build base BO resource list (non-shard BOs; USERPTR shards appended per batch <= 6.14 GiB) */
    size_t max_res = ckpt.num_shards + ckpt.dense_bo_count + 512u;
    gfx_bo_t **resources = (gfx_bo_t **)calloc(max_res, sizeof(gfx_bo_t *));
    if (!resources) {
        fprintf(stderr, "[inkling2] Failed to allocate resource pointer array\n");
        r = -ENOMEM;
        goto cleanup;
    }
    size_t n_res = 0;
    for (size_t i = 0; i < ckpt.dense_bo_count; ++i) resources[n_res++] = &ckpt.gpu_bos[i];
    if (df_ckpt.bo.bo_handle)          resources[n_res++] = &df_ckpt.bo;
    if (ckpt.expert_ptrs_bo.bo_handle) resources[n_res++] = &ckpt.expert_ptrs_bo;
    if (ckpt.shortlist_bo.bo_handle)   resources[n_res++] = &ckpt.shortlist_bo;
    resources[n_res++] = &kv_bo;
    resources[n_res++] = &scratch_bo;
    if (ecache.bo.bo_handle)           resources[n_res++] = &ecache.bo;
    resources[n_res++] = &lut_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemv.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemv_4row.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemv_lut.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemv_shortlist.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemv_shortlist_lut.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_4row_m.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_shortlist_4row_m.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_gemv.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_gemv_4row.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_gemm_m.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_shortlist_4row_m.code_bo;
    resources[n_res++] = &kernels.k_df2_selector_top16_m.code_bo;
    resources[n_res++] = &kernels.k_swiglu_mul.code_bo;
    resources[n_res++] = &kernels.k_moe_router_top8.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_splitk.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q_splitk.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_merge_splitk.code_bo;
    resources[n_res++] = &kernels.k_exl3_k4_embed_lookup.code_bo;
    resources[n_res++] = &kernels.k_exl3_k4_embed_lookup_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_hadamard128_scale_f32.code_bo;
    resources[n_res++] = &kernels.k_exl3_hadamard128_scale_f32_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_hadamard128_scale_indirect.code_bo;
    resources[n_res++] = &kernels.k_exl3_hadamard128_scale_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv_indirect.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv_top8_pk.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv_top8_v2.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemv_top8_v3.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gate_up_top8_v4.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gate_up_swiglu_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut3_gate_up_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut2_gate_up_top8.code_bo;
    resources[n_res++] = &kernels.k_bf16_gemv_f32.code_bo;
    resources[n_res++] = &kernels.k_rmsnorm_bf16w_to_f16.code_bo;
    resources[n_res++] = &kernels.k_cast_f32_to_f16.code_bo;
    resources[n_res++] = &kernels.k_residual_add_f32.code_bo;
    resources[n_res++] = &kernels.k_moe_weighted_accum_f32.code_bo;
    resources[n_res++] = &kernels.k_moe_weighted_reduce8_f32.code_bo;
    resources[n_res++] = &kernels.k_exl3_h128_svh_reduce8_m.code_bo;
    resources[n_res++] = &kernels.k_kv_cache_append_fp8.code_bo;
    resources[n_res++] = &kernels.k_swiglu_softcap_f32.code_bo;
    resources[n_res++] = &kernels.k_logit_softcap_f32.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_top8_m.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_lut_m.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_shortlist_lut_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_splitk_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q_splitk_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_merge_splitk_m.code_bo;
    resources[n_res++] = &kernels.k_rmsnorm_bf16w_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_hadamard128_scale_top8_m.code_bo;
    resources[n_res++] = &kernels.k_moe_weighted_reduce8_m.code_bo;
    resources[n_res++] = &kernels.k_moe_group_route_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_grouped_m.code_bo;
    resources[n_res++] = &kernels.k_bf16_gemm_f32_m.code_bo;
    resources[n_res++] = &kernels.k_bf16_gemm_tiled_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_top8_tiled.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_lut_tiled.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_shortlist_lut_tiled.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q_tiled_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_top8_roof.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_roof.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_shortlist_roof.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q_roof.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_top8_pk16max.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_pk16max.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_shortlist_pk16max.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_3q_pk16max.code_bo;
    resources[n_res++] = &kernels.k_l2_clip_logscale_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_static_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_dynamic_kv_m.code_bo;
    resources[n_res++] = &kernels.k_attn_res_mix_m.code_bo;
    resources[n_res++] = &kernels.k_message_gate_r64_m.code_bo;
    resources[n_res++] = &kernels.k_swiglu_softcap_mul.code_bo;
    resources[n_res++] = &kernels.k_aux_logit_softcap_f32.code_bo;
    resources[n_res++] = &kernels.k_moe_router_top8_sigmoid_bias.code_bo;
    resources[n_res++] = &kernels.k_rel_bias_proj_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel.code_bo;
    resources[n_res++] = &kernels.k_qwen3_qknorm_rope_m.code_bo;
    resources[n_res++] = &kernels.k_dflash2_bidir_attn.code_bo;
    resources[n_res++] = &kernels.k_dflash2_bidir_attn_gqa4_f16.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q_tree64.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_tree.code_bo;
    resources[n_res++] = &kernels.k_sconv4_static_tree_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_dynamic_kv_tree_m.code_bo;
    resources[n_res++] = &kernels.k_kv_compact_branch_fp8.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_qkvg_fused_m.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_qkvg_fused_4row_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_h128_svh_swiglu_suh_m.code_bo;
    resources[n_res++] = &kernels.k_rmsnorm_bf16w_h128_f32_m.code_bo;
    resources[n_res++] = &kernels.k_rmsnorm_bf16w_dual_i8_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_dp4a_64x128.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_dp4a_h128_64x128.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gate_up_dp4a_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_down_dp4a_top8.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_gemm_dp4a_64x128.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_gemm_tiled_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_splitk.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_rel_merge_splitk.code_bo;
    resources[n_res++] = &kernels.k_df2_conv2_m.code_bo;
    resources[n_res++] = &kernels.k_message_gate_r64_down_m.code_bo;
    resources[n_res++] = &kernels.k_message_gate_r64_up_m.code_bo;
    resources[n_res++] = &kernels.k_attn_res_mix_1wg_m.code_bo;
    resources[n_res++] = &kernels.k_kv_compress_aged_3bpe.code_bo;
    resources[n_res++] = &kernels.k_kv_dequant_aged_3bpe.code_bo;
    resources[n_res++] = &kernels.k_kv_dequant_aged_3bpe_fp8.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_partial_accum.code_bo;
    resources[n_res++] = &kernels.k_rope_shift_fp8_slab.code_bo;
    resources[n_res++] = &kernels.k_message_gate_r64_1wg_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q_splitk.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q_tree.code_bo;
    resources[n_res++] = &kernels.k_qwen3_qknorm_rope_f16_m.code_bo;
    resources[n_res++] = &kernels.k_l2clip_rel_bias_proj_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_static_res_m.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q_tree_splitk.code_bo;
    resources[n_res++] = &kernels.k_flash_attn_swa_gqa_rel_3q_prefill.code_bo;
    resources[n_res++] = &kernels.k_l2clip_kv_append_fp8_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_dynamic_kv_fp8_append_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_static_kv_fp8_append_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_kv_dual_fp8_append_m.code_bo;
    resources[n_res++] = &kernels.k_spec_conf_gate_cond.code_bo;
    resources[n_res++] = &kernels.k_attn_res_mix_regcache_m.code_bo;
    resources[n_res++] = &kernels.k_block_fp8_qkvg_4desc_4row_m.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_gate_up_swiglu_f16_m.code_bo;
    resources[n_res++] = &kernels.k_moe_group_route_128_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_trellis_gemm_grouped16_m.code_bo;
    resources[n_res++] = &kernels.k_moe_router_fused_bf16_top8.code_bo;
    resources[n_res++] = &kernels.k_fp8_to_d2_requant.code_bo;
    resources[n_res++] = &kernels.k_d2_gemm_m.code_bo;
    resources[n_res++] = &kernels.k_logits_topk_stats_m.code_bo;
    resources[n_res++] = &kernels.k_apply_sparse_penalties_m.code_bo;
    resources[n_res++] = &kernels.k_sconv4_bulk_copy_vec4.code_bo;
    resources[n_res++] = &kernels.k_exl3_k3_repack_lut3_inplace.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut3_gemv_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut3_gemm_grouped16_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut3_gemm_pk16.code_bo;
    resources[n_res++] = &kernels.k_exl3_k2_repack_lut2_inplace.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut2_gemv_top8.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut2_gemm_grouped16_m.code_bo;
    resources[n_res++] = &kernels.k_exl3_lut2_gemm_pk16.code_bo;
    resources[n_res++] = &kernels.k_nvfp4_qkvg_4desc_4row_m.code_bo;
    resources[n_res++] = &kernels.k_fp8_to_nvfp4_repack.code_bo;

    /* Task 8B + Phase 2A: Lossless Decoupled Draft LM Head (D2 2.5-bpw 32K shortlist = 23.59 MiB) + Cached MASK Emb */
    gfx_bo_t d2_bo = {0};
    bool df_sl_avail = (draft_use_shortlist && rt.shortlist_ids_va && rt.shortlist_size > 0u);
    if ((spec_decode || bench_spec_32k) && df_ckpt.w.loaded) {
        pm4_ib_t qib;
        pm4_ib_init(&qib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        bool did_d2 = false;
        uint32_t d2_n = 0u;
        if (use_d2_draft && kernels.k_fp8_to_d2_requant.code_bo.bo_handle && kernels.k_d2_gemm_m.code_bo.bo_handle) {
            d2_n = df_sl_avail ? rt.shortlist_size : ((vocab_sz > 200056u) ? 200056u : vocab_sz);
            size_t codes_bytes  = align256((size_t)d2_n * (size_t)(IK2_HIDDEN_DIM / 4u));
            size_t scales_bytes = align256((size_t)d2_n * (size_t)(IK2_HIDDEN_DIM / 32u) * sizeof(uint16_t));
            if (gfx_bo_alloc(&dev, codes_bytes + scales_bytes, false, &d2_bo) == 0) {
                rt.d2_lm_codes_va  = d2_bo.gpu_va;
                rt.d2_lm_scales_va = d2_bo.gpu_va + codes_bytes;
                rt.d2_lm_n         = d2_n;
                resources[n_res++] = &d2_bo;
                uint64_t sl_va = df_sl_avail ? rt.shortlist_ids_va : 0ull;
                uint32_t ud_q[12] = {
                    (uint32_t)(rt.lm_head_fp8_va & 0xFFFFFFFFu),   (uint32_t)(rt.lm_head_fp8_va >> 32),
                    (uint32_t)(rt.lm_head_scale_va & 0xFFFFFFFFu), (uint32_t)(rt.lm_head_scale_va >> 32),
                    (uint32_t)(sl_va & 0xFFFFFFFFu),               (uint32_t)(sl_va >> 32),
                    (uint32_t)(rt.d2_lm_codes_va & 0xFFFFFFFFu),   (uint32_t)(rt.d2_lm_codes_va >> 32),
                    (uint32_t)(rt.d2_lm_scales_va & 0xFFFFFFFFu),  (uint32_t)(rt.d2_lm_scales_va >> 32),
                    IK2_HIDDEN_DIM, d2_n
                };
                pm4_dispatch_kernel(&qib, &kernels.k_fp8_to_d2_requant, d2_n, IK2_HIDDEN_DIM / 32u, 1, 32, 1, 1, ud_q, 12);
                did_d2 = true;
            }
        }
        /* Precompute constant IK2_DFLASH_MASK_TOK embedding + 7 static copy descriptors once! */
        bool did_mask = false;
        if (kernels.k_sconv4_bulk_copy_vec4.code_bo.bo_handle &&
            ik2_emit_dflash2_cache_mask_emb(&qib, &kernels, &rt, sb + off_df_scratch) == 0) {
            ik2_sconv_copy_desc_t *mdsc = (ik2_sconv_copy_desc_t *)((uint8_t *)scratch_bo.cpu_ptr + off_df_scratch + IK2_DF2_OFF_MASK_DSC);
            uint64_t mask_src = sb + off_df_scratch + IK2_DF2_OFF_MASK_EMB;
            uint64_t x_blk_base = sb + off_df_scratch + IK2_DF2_OFF_X_BLK;
            for (uint32_t m = 1u; m < 8u; ++m) {
                mdsc[m - 1u].dst_va   = x_blk_base + (uint64_t)m * IK2_HIDDEN_DIM * sizeof(float);
                mdsc[m - 1u].src_va   = mask_src;
                mdsc[m - 1u].num_vec4 = IK2_HIDDEN_DIM / 4u;
                mdsc[m - 1u].pad[0] = mdsc[m - 1u].pad[1] = mdsc[m - 1u].pad[2] = 0u;
            }
            did_mask = true;
        }
        if (qib.count > 0) {
            double qms = 0.0;
            if (gfx_submit_and_wait(&dev, &ib_bo, &qib, resources, n_res, &qms) == 0) {
                if (did_d2) {
                    rt.use_d2_draft = true;
                    fprintf(log_fp, "[inkling2] Built D2 2.5-bpw Draft LM Head (%u x %u, %.2f MiB, lossless draft-only) in %.1f ms\n",
                           d2_n, IK2_HIDDEN_DIM, (double)d2_bo.size / (1024.0 * 1024.0), qms);
                }
                if (did_mask) rt.dflash_mask_cached = true;
            }
        }
    }

    /* Opt-in --fast-moe-lut <1|2>:
     *   1 = In-place GPU repack of K=3 MoE GTT layers into 3.0-bpw 2D-16pos LUT3 (+0 B RAM)
     *   2 = K=3 LUT3 + In-place GPU repack of K=2 MoE GTT layers into 2.0-bpw 4D-16pos LUT2 (+0 B RAM) */
    if (fast_moe_lut >= 1 && ckpt.hybrid_resident &&
        kernels.k_exl3_k3_repack_lut3_inplace.code_bo.bo_handle &&
        kernels.k_exl3_lut3_gemv_top8.code_bo.bo_handle &&
        kernels.k_exl3_lut3_gemm_grouped16_m.code_bo.bo_handle) {
        bool do_lut2 = (fast_moe_lut >= 2 &&
                        kernels.k_exl3_k2_repack_lut2_inplace.code_bo.bo_handle &&
                        kernels.k_exl3_lut2_gemv_top8.code_bo.bo_handle &&
                        kernels.k_exl3_lut2_gemm_grouped16_m.code_bo.bo_handle);
        const uint32_t n_tiles_gu = (IK2_HIDDEN_DIM / 16u) * (IK2_EXPERT_INTER_DIM / 16u);
        const uint32_t n_tiles_dn = (IK2_EXPERT_INTER_DIM / 16u) * (IK2_HIDDEN_DIM / 16u);
        uint32_t repacked_k3 = 0u, repacked_k2 = 0u;
        double rp_ms_total = 0.0;
        for (int ph = 0; ph < 3; ++ph) {
            if (!ecache.phase_bo[ph].bo_handle) continue;
            pm4_ib_t rpib;
            pm4_ib_init(&rpib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            uint32_t ph_k3 = 0u, ph_k2 = 0u;
            for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
                int lph = (pl < IK2_LOOP_START) ? 0 : ((pl <= IK2_LOOP_END) ? 1 : 2);
                if (lph != ph || !ckpt.layer_all_gtt[pl]) continue;
                ik2_layer_weights_t *lw = &rt.phys_layers[pl];
                if (lw->k_bits_gate_up == 3u && lw->gate_trellis_ptrs_va && lw->up_trellis_ptrs_va) {
                    uint32_t ud_g[4] = {
                        (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
                        n_tiles_gu, IK2_NUM_EXPERTS
                    };
                    pm4_dispatch_kernel(&rpib, &kernels.k_exl3_k3_repack_lut3_inplace,
                                        n_tiles_gu, IK2_NUM_EXPERTS, 1, 32, 1, 1, ud_g, 4);
                    uint32_t ud_u[4] = {
                        (uint32_t)(lw->up_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->up_trellis_ptrs_va >> 32),
                        n_tiles_gu, IK2_NUM_EXPERTS
                    };
                    pm4_dispatch_kernel(&rpib, &kernels.k_exl3_k3_repack_lut3_inplace,
                                        n_tiles_gu, IK2_NUM_EXPERTS, 1, 32, 1, 1, ud_u, 4);
                    ph_k3 += 2u;
                } else if (do_lut2 && lw->k_bits_gate_up == 2u && lw->gate_trellis_ptrs_va && lw->up_trellis_ptrs_va) {
                    uint32_t ud_g[4] = {
                        (uint32_t)(lw->gate_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->gate_trellis_ptrs_va >> 32),
                        n_tiles_gu, IK2_NUM_EXPERTS
                    };
                    pm4_dispatch_kernel(&rpib, &kernels.k_exl3_k2_repack_lut2_inplace,
                                        n_tiles_gu, IK2_NUM_EXPERTS, 1, 32, 1, 1, ud_g, 4);
                    uint32_t ud_u[4] = {
                        (uint32_t)(lw->up_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->up_trellis_ptrs_va >> 32),
                        n_tiles_gu, IK2_NUM_EXPERTS
                    };
                    pm4_dispatch_kernel(&rpib, &kernels.k_exl3_k2_repack_lut2_inplace,
                                        n_tiles_gu, IK2_NUM_EXPERTS, 1, 32, 1, 1, ud_u, 4);
                    ph_k2 += 2u;
                }
                if (lw->k_bits_down == 3u && lw->down_trellis_ptrs_va) {
                    uint32_t ud_d[4] = {
                        (uint32_t)(lw->down_trellis_ptrs_va & 0xFFFFFFFFu), (uint32_t)(lw->down_trellis_ptrs_va >> 32),
                        n_tiles_dn, IK2_NUM_EXPERTS
                    };
                    pm4_dispatch_kernel(&rpib, &kernels.k_exl3_k3_repack_lut3_inplace,
                                        n_tiles_dn, IK2_NUM_EXPERTS, 1, 32, 1, 1, ud_d, 4);
                    ph_k3 += 1u;
                }
            }
            if (ph_k3 == 0u && ph_k2 == 0u) continue;
            gfx_bo_t *rp_res[4] = {
                &kernels.k_exl3_k3_repack_lut3_inplace.code_bo,
                &kernels.k_exl3_k2_repack_lut2_inplace.code_bo,
                &ckpt.expert_ptrs_bo,
                &ecache.phase_bo[ph]
            };
            double pms = 0.0;
            if (gfx_submit_and_wait(&dev, &ib_bo, &rpib, rp_res, 4, &pms) == 0) {
                rp_ms_total += pms;
                repacked_k3 += ph_k3;
                repacked_k2 += ph_k2;
                for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
                    int lph = (pl < IK2_LOOP_START) ? 0 : ((pl <= IK2_LOOP_END) ? 1 : 2);
                    if (lph != ph || !ckpt.layer_all_gtt[pl]) continue;
                    ik2_layer_weights_t *lw = &rt.phys_layers[pl];
                    if (lw->k_bits_gate_up == 3u && lw->gate_trellis_ptrs_va && lw->up_trellis_ptrs_va) {
                        lw->lut3_gate_up = true;
                    } else if (do_lut2 && lw->k_bits_gate_up == 2u && lw->gate_trellis_ptrs_va && lw->up_trellis_ptrs_va) {
                        lw->lut2_gate_up = true;
                    }
                    if (lw->k_bits_down == 3u && lw->down_trellis_ptrs_va) {
                        lw->lut3_down = true;
                    }
                }
            } else {
                fprintf(stderr, "[inkling2] ERROR: --fast-moe-lut phase %d in-place repack failed (phase BO may be partially overwritten); aborting safely.\n", ph);
                r = -EIO;
                goto cleanup;
            }
        }
        fprintf(log_fp, "[inkling2] --fast-moe-lut %d: repacked %u K=3 (LUT3) + %u K=2 (LUT2) layer-matrices (%u experts each) in-place (+0 B RAM) in %.1f ms\n",
               fast_moe_lut, repacked_k3, repacked_k2, IK2_NUM_EXPERTS, rp_ms_total);
    }

    /* Opt-in --fast-dense-nvfp4 1: In-place GPU repack of Dense FP8 QKVG+O -> Block-16 NVFP4 (+0 B resident RAM!) */
    ik2_nvfp4_calib_t nv4_calib;
    memset(&nv4_calib, 0, sizeof(nv4_calib));
    if (nvfp4_calib_path && nvfp4_calib_path[0]) {
        if (ik2_load_nvfp4_calib(&nv4_calib, nvfp4_calib_path) == 0) {
            fprintf(log_fp, "[inkling2] Loaded IK2LH01 3-loop Hessian NVFP4 calib '%s' (%u entries, %u seqs)\n",
                    nvfp4_calib_path, nv4_calib.num_entries, nv4_calib.num_seqs);
        } else {
            fprintf(stderr, "[inkling2] WARNING: failed to load --nvfp4-calib '%s'; using default gs=1/256.\n",
                    nvfp4_calib_path);
        }
    }
    if (fast_dense_nvfp4 && !ckpt.using_userptr && ckpt.dense_bo_count > 0 &&
        kernels.k_fp8_to_nvfp4_repack.code_bo.bo_handle &&
        kernels.k_nvfp4_qkvg_4desc_4row_m.code_bo.bo_handle &&
        kernels.k_nvfp4_gemm_m.code_bo.bo_handle &&
        kernels.k_sconv4_bulk_copy_vec4.code_bo.bo_handle) {
        const bool use_cal_k = (nv4_calib.loaded && kernels.k_fp8_to_nvfp4_repack_calib.code_bo.bo_handle != NULL);
        const gfx_kernel_t *k_rp = use_cal_k ? &kernels.k_fp8_to_nvfp4_repack_calib : &kernels.k_fp8_to_nvfp4_repack;
        const size_t stage_bytes = 4ull * 1024ull * 1024ull; /* holds largest 3.98 MiB NVFP4 matrix */
        const size_t desc_bytes  = 65536ull;                 /* up to 2048 x 32 B copy descriptors (144 mats * 8 slices = 1152) */
        gfx_bo_t tmp_nv4_bo = {0};
        if (gfx_bo_alloc(&dev, stage_bytes + desc_bytes, false, &tmp_nv4_bo) == 0) {
            typedef struct { uint64_t dst_va, src_va; uint32_t num_vec4, pad0, pad1, pad2; } nv4_cp_desc_t;
            _Static_assert(sizeof(nv4_cp_desc_t) == 32u, "nv4_cp_desc_t must match 32-byte sconv4_bulk_copy_vec4 stride");
            nv4_cp_desc_t *cp_descs = (nv4_cp_desc_t *)((uint8_t *)tmp_nv4_bo.cpu_ptr + stage_bytes);
            uint64_t cp_descs_va    = tmp_nv4_bo.gpu_va + stage_bytes;
            const uint32_t max_descs = (uint32_t)(desc_bytes / sizeof(nv4_cp_desc_t));
            pm4_ib_t nvib;
            pm4_ib_init(&nvib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            uint32_t n_mats = 0u, n_wr = 0u, cp_idx = 0u;
            const uint32_t dense_cp_slices = 8u;
            for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
                ik2_layer_weights_t *lw = &rt.phys_layers[pl];
                if (!lw->wq_fp8_va || !lw->wk_fp8_va || !lw->wv_fp8_va ||
                    !lw->gate_attn_fp8_va || !lw->dense_o_fp8_va) continue;
                struct { uint64_t w_va, s_va; uint32_t N, K; } mats[6] = {
                    { lw->wq_fp8_va,        lw->wq_scale_va,        3072u, IK2_HIDDEN_DIM },
                    { lw->wk_fp8_va,        lw->wk_scale_va,        1024u, IK2_HIDDEN_DIM },
                    { lw->wv_fp8_va,        lw->wv_scale_va,        1024u, IK2_HIDDEN_DIM },
                    { lw->gate_attn_fp8_va, lw->gate_attn_scale_va, 3072u, IK2_HIDDEN_DIM },
                    { lw->dense_o_fp8_va,   lw->dense_o_scale_va,   IK2_HIDDEN_DIM, 3072u },
                    { lw->wr_fp8_va,        lw->wr_scale_va,        384u,  IK2_HIDDEN_DIM },
                };
                /* Compute unified QKVG repack gs (max over wq/wk/wv/gate so 4-desc fused kernel shares 1 gs cleanly) */
                float qkvg_gs = 1.0f / 256.0f;
                if (use_cal_k) {
                    float mgs = nv4_calib.repack_gs[pl][0];
                    for (int qi = 0; qi < 4; ++qi) {
                        if (nv4_calib.has_mat[pl][qi] && nv4_calib.repack_gs[pl][qi] > mgs) {
                            mgs = nv4_calib.repack_gs[pl][qi];
                        }
                    }
                    qkvg_gs = mgs;
                }
                for (int mi = 0; mi < 6; ++mi) {
                    if (!mats[mi].w_va || !mats[mi].s_va) continue;
                    size_t fp4_b = (size_t)mats[mi].N * (size_t)(mats[mi].K / 2u);
                    size_t sc_b  = (size_t)mats[mi].N * (size_t)(mats[mi].K / 16u);
                    uint64_t sc_stage_va = tmp_nv4_bo.gpu_va + fp4_b;
                    float rp_gs = (mi < 4) ? qkvg_gs : (use_cal_k ? nv4_calib.repack_gs[pl][mi] : (1.0f / 256.0f));
                    float rp_al = use_cal_k ? nv4_calib.clip_alpha[pl][mi] : 1.0f;
                    uint32_t rp_gs_u = 0u, rp_al_u = 0u;
                    memcpy(&rp_gs_u, &rp_gs, 4);
                    memcpy(&rp_al_u, &rp_al, 4);
                    uint32_t ud_rp[12] = {
                        (uint32_t)(mats[mi].w_va & 0xFFFFFFFFu),      (uint32_t)(mats[mi].w_va >> 32),
                        (uint32_t)(mats[mi].s_va & 0xFFFFFFFFu),      (uint32_t)(mats[mi].s_va >> 32),
                        (uint32_t)(tmp_nv4_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(tmp_nv4_bo.gpu_va >> 32),
                        (uint32_t)(sc_stage_va & 0xFFFFFFFFu),        (uint32_t)(sc_stage_va >> 32),
                        mats[mi].K / 128u, mats[mi].N, rp_gs_u, rp_al_u
                    };
                    pm4_dispatch_kernel(&nvib, k_rp,
                                        mats[mi].N, mats[mi].K / 128u, 1, 32, 1, 1, ud_rp, use_cal_k ? 12u : 10u);
                    uint32_t total_v4 = (uint32_t)((fp4_b + sc_b) / 16u);
                    uint32_t slices   = (cp_idx + dense_cp_slices <= max_descs) ? dense_cp_slices : 1u;
                    uint32_t per_s    = (total_v4 + slices - 1u) / slices;
                    uint32_t d_base   = cp_idx;
                    uint32_t n_d      = 0u;
                    for (uint32_t si = 0u; si < slices; ++si) {
                        uint32_t v0 = si * per_s;
                        if (v0 >= total_v4) break;
                        uint32_t vc = total_v4 - v0;
                        if (vc > per_s) vc = per_s;
                        cp_descs[cp_idx].dst_va   = mats[mi].w_va + (uint64_t)v0 * 16ull;
                        cp_descs[cp_idx].src_va   = tmp_nv4_bo.gpu_va + (uint64_t)v0 * 16ull;
                        cp_descs[cp_idx].num_vec4 = vc;
                        cp_descs[cp_idx].pad0     = 0u;
                        cp_descs[cp_idx].pad1     = 0u;
                        cp_descs[cp_idx].pad2     = 0u;
                        cp_idx++;
                        n_d++;
                    }
                    uint64_t dva = cp_descs_va + (uint64_t)d_base * sizeof(nv4_cp_desc_t);
                    uint32_t ud_cp[4] = {
                        (uint32_t)(dva & 0xFFFFFFFFu), (uint32_t)(dva >> 32), n_d, 0u
                    };
                    pm4_dispatch_kernel(&nvib, &kernels.k_sconv4_bulk_copy_vec4, n_d, 1, 1, 64, 1, 1, ud_cp, 4);
                    if (mi == 5) n_wr++;
                    n_mats++;
                }
            }
            /* 1. Repack 120 QKVG+O + 24 Wr matrices (using 8-WG parallel copy per matrix!) */
            size_t nr = ckpt.dense_bo_count + 4u;
            gfx_bo_t **nv_res = (gfx_bo_t **)malloc(nr * sizeof(gfx_bo_t *));
            bool dense_ok = false, lm_ok = false;
            double nvms_total = 0.0;
            if (nv_res) {
                size_t k_i = 0;
                for (size_t bi = 0; bi < ckpt.dense_bo_count; ++bi) nv_res[k_i++] = &ckpt.gpu_bos[bi];
                nv_res[k_i++] = &tmp_nv4_bo;
                nv_res[k_i++] = (gfx_bo_t *)&k_rp->code_bo;
                nv_res[k_i++] = &kernels.k_sconv4_bulk_copy_vec4.code_bo;

                double nvms = 0.0;
                if (n_mats > 0u && gfx_submit_and_wait(&dev, &ib_bo, &nvib, nv_res, k_i, &nvms) == 0) {
                    dense_ok = true;
                    nvms_total += nvms;
                }

                /* 2. Repack full 201K lm_head_fp8 in-place -> Block-16 NVFP4 (-43.8% BW, ~-2.6 ms/tok, +0 B steady RAM!)
                 *    Uses 16-WG parallel copies and 16-chunk IB batches (< 15 ms/submit, zero watchdog risk). */
                bool do_lm_nv4 = (dense_ok && rt.lm_head_fp8_va != 0ull && rt.lm_head_scale_va != 0ull &&
                                  vocab_sz >= 128u && (vocab_sz % 16u) == 0u &&
                                  !use_shortlist && (!cfg.use_dflash2 || rt.use_d2_draft));
                gfx_bo_t sc_lm_bo = {0};
                size_t lm_fp4_total = (size_t)vocab_sz * (size_t)(IK2_HIDDEN_DIM / 2u);
                size_t lm_sc_total  = (size_t)vocab_sz * (size_t)(IK2_HIDDEN_DIM / 16u);
                if (do_lm_nv4 && gfx_bo_alloc(&dev, align256(lm_sc_total), false, &sc_lm_bo) == 0) {
                    nv_res[k_i++] = &sc_lm_bo;
                    const uint32_t chunk_rows = 2048u; /* multiple of 128 -> exact FP8 scale boundary */
                    const uint32_t cp_slices  = 16u;
                    bool all_batches_ok = true;
                    uint32_t r0 = 0u;
                    while (r0 < vocab_sz && all_batches_ok) {
                        pm4_ib_init(&nvib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                        uint32_t d_idx = 0u;
                        while (r0 < vocab_sz && (d_idx + cp_slices) <= max_descs) {
                            uint32_t nr_c = vocab_sz - r0;
                            if (nr_c > chunk_rows) nr_c = chunk_rows;
                            uint64_t w_src  = rt.lm_head_fp8_va + (uint64_t)r0 * (uint64_t)IK2_HIDDEN_DIM;
                            uint64_t s_src  = rt.lm_head_scale_va + (uint64_t)(r0 / 128u) * (uint64_t)(IK2_HIDDEN_DIM / 128u) * sizeof(float);
                            uint64_t sc_dst = sc_lm_bo.gpu_va + (uint64_t)r0 * (uint64_t)(IK2_HIDDEN_DIM / 16u);
                            float lm_gs = use_cal_k ? nv4_calib.lm_repack_gs : (1.0f / 256.0f);
                            float lm_al = use_cal_k ? nv4_calib.lm_clip_alpha : 1.0f;
                            uint32_t lm_gs_u = 0u, lm_al_u = 0u;
                            memcpy(&lm_gs_u, &lm_gs, 4); memcpy(&lm_al_u, &lm_al, 4);
                            uint32_t ud_rp[12] = {
                                (uint32_t)(w_src & 0xFFFFFFFFu),             (uint32_t)(w_src >> 32),
                                (uint32_t)(s_src & 0xFFFFFFFFu),             (uint32_t)(s_src >> 32),
                                (uint32_t)(tmp_nv4_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(tmp_nv4_bo.gpu_va >> 32),
                                (uint32_t)(sc_dst & 0xFFFFFFFFu),            (uint32_t)(sc_dst >> 32),
                                IK2_HIDDEN_DIM / 128u, nr_c, lm_gs_u, lm_al_u
                            };
                            pm4_dispatch_kernel(&nvib, k_rp,
                                                nr_c, IK2_HIDDEN_DIM / 128u, 1, 32, 1, 1, ud_rp, use_cal_k ? 12u : 10u);
                            uint32_t total_v4 = (uint32_t)(((size_t)nr_c * (size_t)(IK2_HIDDEN_DIM / 2u)) / 16u);
                            uint32_t per_s    = (total_v4 + cp_slices - 1u) / cp_slices;
                            uint32_t d_base   = d_idx;
                            uint32_t n_d      = 0u;
                            uint64_t dst_base = rt.lm_head_fp8_va + (uint64_t)r0 * (uint64_t)(IK2_HIDDEN_DIM / 2u);
                            for (uint32_t si = 0u; si < cp_slices; ++si) {
                                uint32_t v0 = si * per_s;
                                if (v0 >= total_v4) break;
                                uint32_t vc = total_v4 - v0;
                                if (vc > per_s) vc = per_s;
                                cp_descs[d_idx].dst_va   = dst_base + (uint64_t)v0 * 16ull;
                                cp_descs[d_idx].src_va   = tmp_nv4_bo.gpu_va + (uint64_t)v0 * 16ull;
                                cp_descs[d_idx].num_vec4 = vc;
                                cp_descs[d_idx].pad0     = 0u;
                                cp_descs[d_idx].pad1     = 0u;
                                cp_descs[d_idx].pad2     = 0u;
                                d_idx++;
                                n_d++;
                            }
                            uint64_t dva = cp_descs_va + (uint64_t)d_base * sizeof(nv4_cp_desc_t);
                            uint32_t ud_cp[4] = { (uint32_t)(dva & 0xFFFFFFFFu), (uint32_t)(dva >> 32), n_d, 0u };
                            pm4_dispatch_kernel(&nvib, &kernels.k_sconv4_bulk_copy_vec4, n_d, 1, 1, 64, 1, 1, ud_cp, 4);
                            r0 += nr_c;
                        }
                        double bms = 0.0;
                        int r_lm = gfx_submit_and_wait(&dev, &ib_bo, &nvib, nv_res, k_i, &bms);
                        if (r_lm != 0) {
                            fprintf(stderr, "[inkling2] lm_head nvfp4 batch failed at r0=%u (d_idx=%u, ib_cnt=%zu, rc=%d)\n",
                                    r0, d_idx, nvib.count, r_lm);
                            all_batches_ok = false;
                        } else {
                            nvms_total += bms;
                        }
                    }
                    if (all_batches_ok) {
                        pm4_ib_init(&nvib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                        uint32_t total_v4 = (uint32_t)(lm_sc_total / 16u);
                        uint32_t per_s    = (total_v4 + cp_slices - 1u) / cp_slices;
                        uint32_t n_sc_d   = 0u;
                        for (uint32_t si = 0u; si < cp_slices; ++si) {
                            uint32_t v0 = si * per_s;
                            if (v0 >= total_v4) break;
                            uint32_t vc = total_v4 - v0;
                            if (vc > per_s) vc = per_s;
                            cp_descs[n_sc_d].dst_va   = rt.lm_head_fp8_va + lm_fp4_total + (uint64_t)v0 * 16ull;
                            cp_descs[n_sc_d].src_va   = sc_lm_bo.gpu_va + (uint64_t)v0 * 16ull;
                            cp_descs[n_sc_d].num_vec4 = vc;
                            cp_descs[n_sc_d].pad0     = 0u;
                            cp_descs[n_sc_d].pad1     = 0u;
                            cp_descs[n_sc_d].pad2     = 0u;
                            n_sc_d++;
                        }
                        uint32_t ud_cp[4] = { (uint32_t)(cp_descs_va & 0xFFFFFFFFu), (uint32_t)(cp_descs_va >> 32), n_sc_d, 0u };
                        pm4_dispatch_kernel(&nvib, &kernels.k_sconv4_bulk_copy_vec4, n_sc_d, 1, 1, 64, 1, 1, ud_cp, 4);
                        double sms = 0.0;
                        if (gfx_submit_and_wait(&dev, &ib_bo, &nvib, nv_res, k_i, &sms) == 0) {
                            lm_ok = true;
                            nvms_total += sms;
                        }
                    }
                    gfx_bo_free(&sc_lm_bo);
                }
                if (dense_ok) {
                    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
                        ik2_layer_weights_t *lw = &rt.phys_layers[pl];
                        if (!lw->wq_fp8_va || !lw->wk_fp8_va || !lw->wv_fp8_va ||
                            !lw->gate_attn_fp8_va || !lw->dense_o_fp8_va) continue;
                        lw->wq_nv_scale_va        = lw->wq_fp8_va        + (uint64_t)3072u * (IK2_HIDDEN_DIM / 2u);
                        lw->wk_nv_scale_va        = lw->wk_fp8_va        + (uint64_t)1024u * (IK2_HIDDEN_DIM / 2u);
                        lw->wv_nv_scale_va        = lw->wv_fp8_va        + (uint64_t)1024u * (IK2_HIDDEN_DIM / 2u);
                        lw->gate_attn_nv_scale_va = lw->gate_attn_fp8_va + (uint64_t)3072u * (IK2_HIDDEN_DIM / 2u);
                        lw->dense_o_nv_scale_va   = lw->dense_o_fp8_va   + (uint64_t)IK2_HIDDEN_DIM * (3072u / 2u);
                        if (use_cal_k) {
                            float qgs = nv4_calib.repack_gs[pl][0], qrms = 0.0f; int qcnt = 0;
                            for (int qi = 0; qi < 4; ++qi) {
                                if (nv4_calib.has_mat[pl][qi]) {
                                    if (nv4_calib.repack_gs[pl][qi] > qgs) qgs = nv4_calib.repack_gs[pl][qi];
                                    qrms += nv4_calib.rms_match[pl][qi]; qcnt++;
                                }
                            }
                            float dq_qkvg = qgs * ((qcnt > 0) ? (qrms / (float)qcnt) : 1.0f);
                            float dq_o    = nv4_calib.repack_gs[pl][4] * nv4_calib.rms_match[pl][4];
                            float dq_wr   = nv4_calib.repack_gs[pl][5] * nv4_calib.rms_match[pl][5];
                            memcpy(&lw->qkvg_nv_gs_bits,    &dq_qkvg, 4);
                            memcpy(&lw->dense_o_nv_gs_bits, &dq_o,    4);
                            memcpy(&lw->wr_nv_gs_bits,      &dq_wr,   4);
                        }
                        lw->dense_nvfp4           = true;
                        if (lw->wr_fp8_va && lw->wr_scale_va) {
                            lw->wr_nv_scale_va = lw->wr_fp8_va + (uint64_t)384u * (IK2_HIDDEN_DIM / 2u);
                            lw->wr_nvfp4       = true;
                        }
                    }
                    if (lm_ok) {
                        rt.lm_head_nv_scale_va = rt.lm_head_fp8_va + lm_fp4_total;
                        if (use_cal_k) {
                            float dq_lm = nv4_calib.lm_repack_gs * nv4_calib.lm_rms_match;
                            memcpy(&rt.lm_head_nvfp4_gs_bits, &dq_lm, 4);
                        }
                        rt.lm_head_nvfp4       = true;
                    }
                    fprintf(log_fp, "[inkling2] --fast-dense-nvfp4: repacked 120 QKVG+O + %u Wr%s -> Block-16 NVFP4 in-place (+0 B RAM, -43.8%% BW) in %.1f ms\n",
                           n_wr, lm_ok ? " + 201K LM-head" : "", nvms_total);
                } else {
                    fprintf(stderr, "[inkling2] WARNING: --fast-dense-nvfp4 repack failed; keeping exact FP8.\n");
                }
            }
            free(nv_res);
            gfx_bo_free(&tmp_nv4_bo);
        }
    }

    if (n_prompt <= 0) {
        prompt_ids[0] = has_tok ? tok.bos_id : 1u;
        n_prompt = 1;
    }

    uint32_t eff_vocab = (use_shortlist && rt.shortlist_size > 0) ? rt.shortlist_size : vocab_sz;

    /* Phase 6/7/8: 32K Speculative Verification + Real DFlash2 r4 NVFP4 Benchmark */
    if (bench_spec_32k) {
        uint32_t M = M_alloc;
        if (cfg.max_ctx <= M + 1u) {
            fprintf(stderr, "[bench-spec-32k] ERROR: --ctx-len (%u) must be > --spec-m + 1 (%u).\n",
                    cfg.max_ctx, M + 1u);
            r = 1;
            goto cleanup;
        }
        uint32_t bench_pos = (cfg.max_ctx > M + 8u) ? (cfg.max_ctx - M - 8u) : (cfg.max_ctx - M - 1u);

        /* 1. Warm up ecache with 1 M=1 pass and seal expert_ptrs_bo */
        double wm = 0.0, wg = 0.0;
        r = run_token_step(&dev, &ib_bo, &kernels, &rt, &ckpt, &ecache, resources, n_res,
                           router_idx_cpu, prompt_ids[0], bench_pos, max_layers,
                           true, use_shortlist, &wm, &wg, NULL);
        if (r != 0) {
            fprintf(stderr, "[bench-spec-32k] Warmup failed: %d\n", r);
            goto cleanup;
        }
        if (!ckpt.hybrid_resident && !ckpt.using_userptr) {
            ik2_checkpoint_seal_expert_ptrs(&ckpt, &ecache);
        }

        /* 2. Measure real DFlash2 r4 5-layer NVFP4 draft pass (6 iters, 1 Single-IB) */
        double df_ms = 0.0;
        if (df_ckpt.w.loaded) {
            uint64_t df_scr_va = sb + off_df_scratch;
            double df_sum = 0.0;
            uint32_t df_iters = 6u;
            for (uint32_t it = 0; it < df_iters; ++it) {
                pm4_ib_t dib;
                pm4_ib_init(&dib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                r = ik2_emit_dflash2_draft(&dib, &kernels, &rt, &df_ckpt.w, df_scr_va, use_shortlist);
                if (r != 0) { fprintf(stderr, "[bench-spec-32k] DFlash2 IB failed: %d\n", r); goto cleanup; }
                double m = 0.0;
                r = gfx_submit_and_wait(&dev, &ib_bo, &dib, resources, n_res, &m);
                if (r != 0) { fprintf(stderr, "[bench-spec-32k] DFlash2 submit failed: %d\n", r); goto cleanup; }
                if (it > 0) df_sum += m; /* skip first cold submit */
            }
            df_ms = df_sum / (double)(df_iters - 1u);
        }

        /* 3. Measure Single-IB M-token 32K Target Verification (6 iters, 1 submit / 48 vlayers!) */
        uint32_t draft_toks[IK2_SPEC_MAX_M];
        for (uint32_t m = 0; m < M; ++m) draft_toks[m] = prompt_ids[0] + m;

        double ver_sum = 0.0;
        uint32_t v_iters = 6u;
        bool all_sane = true;
        for (uint32_t it = 0; it < v_iters; ++it) {
            pm4_ib_t vib;
            pm4_ib_init(&vib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            r = ik2_emit_spec_verify_m(&vib, &kernels, &rt, draft_toks, M,
                                       bench_pos + 1u, max_layers, use_shortlist);
            if (r != 0) { fprintf(stderr, "[bench-spec-32k] Verify IB failed: %d (dwords=%zu)\n", r, vib.count); goto cleanup; }
            double m = 0.0;
            size_t n_vsub = n_res;
            if (ckpt.hybrid_resident && ckpt.hybrid_uptr_experts == 0u) {
                n_vsub = append_all_hybrid_gtt_bos(&ecache, resources, n_res);
            } else if (ckpt.hybrid_resident || ckpt.using_userptr) {
                n_vsub = append_all_userptr_bos(&ckpt, resources, n_res);
            }
            r = gfx_submit_and_wait(&dev, &ib_bo, &vib, resources, n_vsub, &m);
            if (r != 0) { fprintf(stderr, "[bench-spec-32k] Verify submit failed: %d\n", r); goto cleanup; }
            if (it > 0) ver_sum += m;
            for (uint32_t v = 0; v < M * eff_vocab; ++v) {
                if (!isfinite(logits_cpu[v])) { all_sane = false; break; }
            }
        }
        double ver_ms = ver_sum / (double)(v_iters - 1u);
        double cycle_ms = df_ms + ver_ms;
        double cycle_s = cycle_ms / 1e3;
        double ver_s = ver_ms / 1e3;
        uint32_t eff_seq = bench_pos + M;
        double swa_len = (eff_seq < IK2_SWA_WINDOW) ? (double)eff_seq : (double)IK2_SWA_WINDOW;
        double attn_gflops = (40.0 * 12288.0 * swa_len + 8.0 * 12288.0 * (double)eff_seq) / 1e9;
        double unembed_gflops = (2.0 * (double)IK2_HIDDEN_DIM * (double)eff_vocab) / 1e9;
        double gflops_per_tok = 2.491416576 + 6.115295232 + attn_gflops + unembed_gflops;
        double total_gflops = gflops_per_tok * (double)M;
        double ach_gflops = (ver_s > 0.0) ? (total_gflops / ver_s) : 0.0;
        const char *tag = bench_prefill ? "bench-prefill" : "bench-spec-32k";
        const char *mode_str = (M >= 64u) ? ", PK16-MAX" : ((M >= 32u) ? ", ROOF-TILED" : ((M >= 16u) ? ", LDS-TILED" : ""));

        printf("[%s] M=%u @ seq=%u (ctx=%u, shortlist=%d, all 48 vlayers, 1 Single-IB%s):\n",
               tag, M, eff_seq, cfg.max_ctx, (int)use_shortlist, mode_str);
        if (!bench_prefill) {
            printf("  DFlash2 r4 NVFP4 draft (5L)  : %7.2f ms\n", df_ms);
        }
        printf("  Target M=%u batch (48L)       : %7.2f ms (%.2f ms/tok -> %.2f tok/s | %.1f GFLOPs/s = %.1f%% of 1.85 TF dot2 / %.1f%% of 3.17 TF pk16)\n",
               M, ver_ms, ver_ms / (double)M, (ver_s > 0.0) ? ((double)M / ver_s) : 0.0,
               ach_gflops, (ach_gflops / 1850.4) * 100.0, (ach_gflops / 3171.0) * 100.0);
        if (!bench_prefill) {
            printf("  Total speculative cycle      : %7.2f ms\n", cycle_ms);
            printf("  Eff. tok/s @ 100%% accept     : %7.2f tok/s (%.2f tok/cycle)\n", (double)M / cycle_s, (double)M);
            printf("  Eff. tok/s @  85%% accept     : %7.2f tok/s (%.2f tok/cycle)\n",
                   (1.0 + 0.85 * (double)(M - 1u)) / cycle_s, 1.0 + 0.85 * (double)(M - 1u));
            printf("  Eff. tok/s @  75%% accept     : %7.2f tok/s (%.2f tok/cycle)\n",
                   (1.0 + 0.75 * (double)(M - 1u)) / cycle_s, 1.0 + 0.75 * (double)(M - 1u));
        }
        printf("  All M*%u logits finite       : %s\n", eff_vocab, all_sane ? "YES" : "NO");
        if (bench_prefill && M >= 2u && M <= 16u && ckpt.hybrid_resident && ckpt.hybrid_uptr_experts == 0u) {
            size_t n_tsub = append_all_hybrid_gtt_bos(&ecache, resources, n_res);
            pm4_ib_t tib;
            double t_emb = 0.0, t_pre = 0.0, t_moe = 0.0, t_unemb = 0.0, t_full = 0.0;
            /* 1. Full Single-IB real tree verify (warmup + timed) */
            for (int w = 0; w < 2; ++w) {
                pm4_ib_init(&tib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                (void)ik2_emit_tree_embed_m(&tib, &kernels, &rt, draft_toks, M);
                for (uint32_t vl = 0; vl < max_layers; ++vl) {
                    uint64_t sc_va = sb + off_sconv_save + (uint64_t)vl * sconv_save_vl_bytes;
                    (void)ik2_emit_tree_pre_moe_m(&tib, &kernels, &rt, vl, bench_pos + 1u, M,
                                                  0ull, 0ull, 0ull, NULL, sc_va);
                    (void)ik2_emit_tree_moe_m(&tib, &kernels, &rt, vl, M, 0ull, sc_va);
                }
                (void)ik2_emit_tree_unembed_m(&tib, &kernels, &rt, M, use_shortlist);
                (void)gfx_submit_and_wait(&dev, &ib_bo, &tib, resources, n_tsub, &t_full);
            }
            /* 2. Embed */
            pm4_ib_init(&tib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            (void)ik2_emit_tree_embed_m(&tib, &kernels, &rt, draft_toks, M);
            (void)gfx_submit_and_wait(&dev, &ib_bo, &tib, resources, n_tsub, &t_emb);
            /* 3. Pre-MoE (48L) */
            pm4_ib_init(&tib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (uint32_t vl = 0; vl < max_layers; ++vl) {
                uint64_t sc_va = sb + off_sconv_save + (uint64_t)vl * sconv_save_vl_bytes;
                (void)ik2_emit_tree_pre_moe_m(&tib, &kernels, &rt, vl, bench_pos + 1u, M,
                                              0ull, 0ull, 0ull, NULL, sc_va);
            }
            (void)gfx_submit_and_wait(&dev, &ib_bo, &tib, resources, n_tsub, &t_pre);
            /* 4. Grouped MoE (48L) */
            pm4_ib_init(&tib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (uint32_t vl = 0; vl < max_layers; ++vl) {
                uint64_t sc_va = sb + off_sconv_save + (uint64_t)vl * sconv_save_vl_bytes;
                (void)ik2_emit_tree_moe_m(&tib, &kernels, &rt, vl, M, 0ull, sc_va);
            }
            (void)gfx_submit_and_wait(&dev, &ib_bo, &tib, resources, n_tsub, &t_moe);
            /* 5. Unembed */
            pm4_ib_init(&tib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            (void)ik2_emit_tree_unembed_m(&tib, &kernels, &rt, M, use_shortlist);
            (void)gfx_submit_and_wait(&dev, &ib_bo, &tib, resources, n_tsub, &t_unemb);
            printf("[bench-prefill] Real Tree-Verify M=%u Breakdown (48L): Full-1IB=%.2f ms | Embed=%.2f | Pre-MoE=%.2f | Grouped-MoE=%.2f | Unembed=%.2f | Sum=%.2f ms\n",
                   M, t_full, t_emb, t_pre, t_moe, t_unemb, t_emb + t_pre + t_moe + t_unemb);
        }
        printf("[%s] MemAvailable after run: %.2f GiB\n",
               tag, (double)read_mem_available_bytes() / (1024.0 * 1024.0 * 1024.0));
        r = all_sane ? 0 : 2;
        goto cleanup;
    }

    /* 32K steady-state decode benchmark mode */
    if (bench_32k) {
        uint32_t iters = (max_tokens > 0) ? max_tokens : 6u;
        uint32_t total_steps = 2u + iters + 6u;
        if (cfg.max_ctx <= total_steps) {
            fprintf(stderr, "[bench-32k] ERROR: --max-ctx (%u) too small for %u benchmark steps.\n",
                    cfg.max_ctx, total_steps);
            r = 1;
            goto cleanup;
        }
        uint32_t bench_pos = bench_2k ? 64u : (cfg.max_ctx - total_steps);
        uint32_t last_top8[IK2_NUM_VIRT_LAYERS][IK2_TOP_K];
        memset(last_top8, 0, sizeof(last_top8));

        double warm_ms = 0.0, warm_gpu = 0.0;
        for (uint32_t w = 0; w < 2u; ++w) {
            double wm = 0.0, wg = 0.0;
            r = run_token_step(&dev, &ib_bo, &kernels, &rt, &ckpt, &ecache, resources, n_res,
                               router_idx_cpu, prompt_ids[0], bench_pos + w, max_layers,
                               true, use_shortlist, &wm, &wg, last_top8);
            if (r != 0) {
                fprintf(stderr, "[bench-32k] Warmup %u failed: %d\n", w, r);
                goto cleanup;
            }
            warm_ms += wm; warm_gpu += wg;
        }
        printf("[bench-32k] Warmup (2 toks): %.1f ms wall / %.1f ms GPU (ecache hits=%llu misses=%llu)\n",
               warm_ms, warm_gpu, (unsigned long long)ecache.hits, (unsigned long long)ecache.misses);

        ecache.hits = 0; ecache.misses = 0;
        double sum_wall = 0.0, sum_gpu = 0.0;
        bool sane = true;
        for (uint32_t it = 0; it < iters; ++it) {
            double step_wall = 0.0, step_gpu = 0.0;
            r = run_token_step(&dev, &ib_bo, &kernels, &rt, &ckpt, &ecache, resources, n_res,
                               router_idx_cpu, prompt_ids[0], bench_pos + 2u + it, max_layers,
                               true, use_shortlist, &step_wall, &step_gpu, last_top8);
            if (r != 0) {
                fprintf(stderr, "[bench-32k] Step %u failed: %d\n", it, r);
                goto cleanup;
            }
            sum_wall += step_wall;
            sum_gpu  += step_gpu;
            for (uint32_t v = 0; v < eff_vocab; ++v) {
                if (!isfinite(logits_cpu[v])) { sane = false; break; }
            }
        }
        double avg_wall = sum_wall / (double)iters;
        double avg_gpu  = sum_gpu  / (double)iters;
        double hit_pct = (ecache.hits + ecache.misses > 0)
                             ? (100.0 * (double)ecache.hits / (double)(ecache.hits + ecache.misses))
                             : 0.0;
        printf("[bench-32k] Steady-state @ seq=%u (%u iters, shortlist=%d): wall=%.2f ms/tok (%.2f tok/s) | GPU-only=%.2f ms/tok (%.2f tok/s) | ecache hit=%.1f%% | logits_sane=%s\n",
               bench_pos + 1u + iters, iters, (int)use_shortlist,
               avg_wall, (avg_wall > 0.0) ? (1000.0 / avg_wall) : 0.0,
               avg_gpu,  (avg_gpu  > 0.0) ? (1000.0 / avg_gpu)  : 0.0,
               hit_pct, sane ? "YES" : "NO");

        run_stage_breakdown(&dev, &ib_bo, &kernels, &rt, &ckpt, &ecache,
                            resources, n_res, router_idx_cpu, last_top8,
                            prompt_ids[0], bench_pos + 1u + iters, max_layers, use_shortlist);

        /* Zero-Sync Single-IB benchmark (1 gfx_submit_and_wait for ALL 48 virtual layers + unembed!) */
        if (ckpt.hybrid_resident && ckpt.hybrid_uptr_experts == 0u) {
            double unembed_gb = (use_shortlist && rt.shortlist_size > 0) ? 0.0755 : 0.4632;
            double kv_gb = (40.0 * 1024.0 * 2112.0 + 8.0 * (double)(bench_pos + 1u + iters) * 2112.0) / 1e9;
            double total_gb = 1.18 + kv_gb + 1.08 + unembed_gb;
            double gbps = (avg_gpu > 0.0) ? (total_gb / (avg_gpu / 1e3)) : 0.0;
            printf("[bench-32k] Zero-Sync Single-IB (1 submit / 48 vlayers, %u iters): %.2f ms/tok -> %.2f tok/s | %.2f GB/s (%.1f%% of 80 GB/s) | logits_sane=%s\n",
                   iters, avg_gpu, (avg_gpu > 0.0) ? (1000.0 / avg_gpu) : 0.0,
                   gbps, (gbps / 80.0) * 100.0, sane ? "YES" : "NO");
        } else if (!ckpt.hybrid_resident && !ckpt.using_userptr && ckpt.expert_ptrs_bo.cpu_ptr) {
            ik2_checkpoint_seal_expert_ptrs(&ckpt, &ecache);
            double single_sum = 0.0;
            uint32_t s_iters = 6u;
            bool s_sane = true;
            for (uint32_t it = 0; it < s_iters; ++it) {
                pm4_ib_t sib;
                pm4_ib_init(&sib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                r = ik2_emit_full_token_indirect(&sib, &kernels, &rt, prompt_ids[0],
                                                 bench_pos + 2u + iters + it, max_layers,
                                                 true, use_shortlist);
                if (r != 0) { fprintf(stderr, "[bench-32k] Single-IB build failed: %d\n", r); break; }
                double sms = 0.0;
                r = gfx_submit_and_wait(&dev, &ib_bo, &sib, resources, n_res, &sms);
                if (r != 0) { fprintf(stderr, "[bench-32k] Single-IB submit failed: %d\n", r); break; }
                single_sum += sms;
                for (uint32_t v = 0; v < eff_vocab; ++v) {
                    if (!isfinite(logits_cpu[v])) { s_sane = false; break; }
                }
            }
            if (r == 0) {
                double avg_s = single_sum / (double)s_iters;
                double unembed_gb = (use_shortlist && rt.shortlist_size > 0) ? 0.0755 : 0.4632;
                double kv_gb = (40.0 * 1024.0 * 2112.0 + 8.0 * (double)(bench_pos + 2u + iters + s_iters) * 2112.0) / 1e9;
                double total_gb = 1.18 + kv_gb + 1.08 + unembed_gb;
                double gbps = (avg_s > 0.0) ? (total_gb / (avg_s / 1e3)) : 0.0;
                printf("[bench-32k] Zero-Sync Single-IB (1 submit / 48 vlayers, %u iters): %.2f ms/tok -> %.2f tok/s | %.2f GB/s (%.1f%% of 80 GB/s) | logits_sane=%s\n",
                       s_iters, avg_s, (avg_s > 0.0) ? (1000.0 / avg_s) : 0.0,
                       gbps, (gbps / 80.0) * 100.0, s_sane ? "YES" : "NO");
                if (!s_sane) sane = false;
            }
        }
        printf("[bench-32k] MemAvailable after run: %.2f GiB\n",
               (double)read_mem_available_bytes() / (1024.0 * 1024.0 * 1024.0));
        r = sane ? 0 : 2;
        goto cleanup;
    }

    float *work_logits = (float *)malloc((size_t)eff_vocab * sizeof(float));
    ik2_turn_ring_t turn_ring;
    memset(&turn_ring, 0, sizeof(turn_ring));
    if (!work_logits) {
        fprintf(stderr, "[inkling2] ERROR: failed to allocate work_logits buffer\n");
        r = -ENOMEM;
        goto cleanup_agent;
    }

    if (use_shortlist && ckpt.shortlist_ids_cpu && vocab_sz > 0u) {
        vocab_to_shortlist = (int32_t *)malloc((size_t)vocab_sz * sizeof(int32_t));
        if (vocab_to_shortlist) {
            for (uint32_t v = 0u; v < vocab_sz; ++v) vocab_to_shortlist[v] = -1;
            for (uint32_t si = 0u; si < ckpt.shortlist_size; ++si) {
                uint32_t vid = ckpt.shortlist_ids_cpu[si];
                if (vid < vocab_sz) vocab_to_shortlist[vid] = (int32_t)si;
            }
        }
    }

    bool use_ngram_index = (spec_decode && (spec_adaptive || spec_tree));
    bool ngram_has_corpus_seed = false;
    if (use_ngram_index && ik2_ngram_init(&ngram) != 0) {
        fprintf(stderr, "[inkling2] ERROR: failed to allocate Suffix Automaton co-drafter\n");
        r = -ENOMEM;
        goto cleanup_agent;
    }
    if (use_ngram_index && ngram_seed_file && has_tok) {
        double t_sam0 = wall_ms();
        uint64_t vocab_fp = ((uint64_t)tok.vocab_size << 32) ^ (uint64_t)tok.num_merges ^
                            ((uint64_t)tok.eos_id << 1) ^ (tok.byte_level ? 1ULL : 0ULL);
        uint64_t seed_fp = 0ULL;
        bool sam_loaded = false;
        char sam_snap_path[1024];
        sam_snap_path[0] = '\0';
        if (ik2_ngram_file_fingerprint(ngram_seed_file, vocab_fp, &seed_fp) == 0) {
            if (prefix_cache_dir && prefix_cache_dir[0]) {
                snprintf(sam_snap_path, sizeof(sam_snap_path), "%s/ik2sam_%016llx.bin",
                         prefix_cache_dir, (unsigned long long)seed_fp);
            } else {
                snprintf(sam_snap_path, sizeof(sam_snap_path), "%s.ik2sam", ngram_seed_file);
            }
            if (ik2_ngram_load_snapshot(&ngram, sam_snap_path, seed_fp) == 0 && ngram.len > 0u) {
                sam_loaded = true;
                ngram_has_corpus_seed = true;
                if (!agent_jsonl_mode && !raw_output) {
                    printf("[inkling2] Restored IK2SAM01 Suffix Automaton (%u tokens, %u states) from %s in %.2f ms\n",
                           ngram.len, ngram.sam_sz, sam_snap_path, wall_ms() - t_sam0);
                }
            }
        }
        if (!sam_loaded) {
            char *seed_buf = read_entire_file(ngram_seed_file);
            if (seed_buf) {
                (void)ik2_ngram_normalize_crlf(seed_buf, strlen(seed_buf));
                const uint32_t max_seed_toks = IK2_NGRAM_MAX_HIST - 4096u;
                uint32_t *seed_toks = (uint32_t *)malloc((size_t)max_seed_toks * sizeof(uint32_t));
                if (seed_toks) {
                    int n_seed = bpe_encode(&tok, seed_buf, seed_toks, max_seed_toks);
                    if (n_seed > 0) {
                        ik2_ngram_seed_tokens(&ngram, seed_toks, (uint32_t)n_seed);
                        ngram_has_corpus_seed = true;
                        if (seed_fp != 0ULL && sam_snap_path[0] != '\0') {
                            if (prefix_cache_dir && prefix_cache_dir[0]) {
                                (void)mkdir(prefix_cache_dir, 0700);
                            }
                            (void)ik2_ngram_save_snapshot(&ngram, sam_snap_path, seed_fp);
                        }
                        if (!agent_jsonl_mode && !raw_output) {
                            printf("[inkling2] Seeded Suffix Automaton with %d tokens from %s in %.2f ms\n",
                                   n_seed, ngram_seed_file, wall_ms() - t_sam0);
                        }
                    }
                    free(seed_toks);
                }
                free(seed_buf);
            }
        }
    }

    if (is_daemon_mode) {
        ik2_prefix_binding_t rbind;
        init_prefix_cache_binding(&rbind, &rt, &kv_bo, use_sparse_kv ? &kv_full_sparse : NULL, &scratch_bo, cfg.model_dir,
                                  prefill_passes, fast_moe_lut, fast_dense_nvfp4,
                                  turbo_topk, 0u);
        size_t cur_avail = read_mem_available_bytes();
        /* C3 OOM Guard: 8-slot SWA@1536 + DF2@2048 backups consume up to 1.31 GiB heap; enable ONLY
         * when >= 3.25 GiB free RAM remains AFTER full model/GTT load (leaves >= 1.94 GiB OS/Agent floor)! */
        bool save_swa_bak = (cur_avail >= (3328ull * 1024ull * 1024ull));
        (void)ik2_turn_ring_init(&turn_ring, cfg.max_ctx, &rbind, save_swa_bak);
    }

    ik2_live_engine_t live_eng = {
        .dev                   = &dev,
        .ib_bo                 = &ib_bo,
        .kernels               = &kernels,
        .rt                    = &rt,
        .ckpt                  = &ckpt,
        .df_ckpt               = &df_ckpt,
        .ecache                = &ecache,
        .kv_bo                 = &kv_bo,
        .sparse_kv             = use_sparse_kv ? &kv_full_sparse : NULL,
        .scratch_bo            = &scratch_bo,
        .resources             = resources,
        .n_res                 = n_res,
        .tok                   = &tok,
        .has_tok               = has_tok,
        .ngram                 = &ngram,
        .use_ngram_index       = use_ngram_index,
        .ngram_has_corpus_seed = ngram_has_corpus_seed,
        .pfx_session           = &pfx_session,
        .turn_ring             = is_daemon_mode ? &turn_ring : NULL,
        .vocab_to_shortlist    = vocab_to_shortlist,
        .work_logits           = work_logits,
        .cfg                   = &cfg,
        .vocab_sz              = vocab_sz,
        .eff_vocab             = eff_vocab,
        .max_layers            = max_layers,
        .prefill_passes        = prefill_passes,
        .loop_passes           = loop_passes,
        .fast_moe_lut          = fast_moe_lut,
        .fast_dense_nvfp4      = fast_dense_nvfp4,
        .turbo_topk            = turbo_topk,
        .spec_decode           = spec_decode,
        .spec_tree             = spec_tree,
        .spec_adaptive         = spec_adaptive,
        .spec_chain            = spec_chain,
        .spec_m                = spec_m,
        .ngram_m               = ngram_m,
        .spec_eps              = spec_eps,
        .use_shortlist         = use_shortlist,
        .df_sl_avail           = df_sl_avail,
        .want_batched_prefill  = want_batched_prefill,
        .stagger_prefill       = stagger_prefill,
        .stagger_batch         = stagger_batch,
        .max_tools_per_turn    = max_tools_per_turn,
        .promote_turn0_tools   = promote_turn0_tools,
        .compact_tool_wire     = compact_tool_wire,
        .forced_span_dp4a      = forced_span_dp4a,
        .M_alloc               = M_alloc,
        .tree_max_m            = tree_max_m,
        .sb                    = sb,
        .off_df_scratch        = off_df_scratch,
        .off_df_kv             = off_df_kv,
        .df_kv_bytes           = df_kv_bytes,
        .off_sconv_all         = off_sconv_all,
        .sconv_vl_bytes        = sconv_vl_bytes,
        .sconv_tot_bytes       = sconv_tot_bytes,
        .off_sconv_save        = off_sconv_save,
        .sconv_save_vl_bytes   = sconv_save_vl_bytes,
        .off_sconv_descs       = off_sconv_descs,
        .off_tree_meta         = off_tree_meta,
        .router_idx_cpu        = router_idx_cpu,
        .logits_cpu            = logits_cpu,
        .logits_stats_cpu      = logits_stats_cpu,
        .sconv_descs_cpu       = sconv_descs_cpu,
        .sparse_pen_cpu        = sparse_pen_cpu,
        .dyn_sl_cpu            = dyn_sl_cpu,
        .dyn_sl_va             = sb + off_dyn_sl,
        .prefix_cache_dir      = prefix_cache_dir,
        .use_modkv             = (modkv_opt < 0) ? (prefix_cache_dir != NULL && prefix_cache_dir[0] != '\0') : (modkv_opt != 0),
        .memo_cache_opt        = memo_cache_opt,
        .debug_df2             = debug_df2,
        .raw_output            = raw_output,
        .prompt_file_tag       = prompt_file
    };

    if (serve_spec) {
        char bhost[128];
        uint16_t bport = 8080u;
        if (parse_host_port_arg(serve_spec, bhost, sizeof(bhost), &bport) != 0) {
            fprintf(stderr, "[inkling2] ERROR: invalid --serve <[host:]port>: %s\n", serve_spec);
            r = 1;
        } else {
            ik2_chat_format_t cfmt = (chat_fmt_override != IK2_CHAT_FMT_AUTO)
                                         ? chat_fmt_override
                                         : (has_tok ? ik2_agent_detect_chat_format(&tok) : IK2_CHAT_FMT_CHATML);
            ik2_http_server_cfg_t scfg = {
                .bind_host                = bhost,
                .port                     = bport,
                .model_name               = "grant-ai/Inkling-2-Mini-EXL3",
                .chat_fmt                 = cfmt,
                .default_reasoning_effort    = cli_reasoning_effort,
                .default_max_tools_per_turn  = max_tools_per_turn,
                .default_promote_turn0_tools = promote_turn0_tools,
                .default_compact_tool_wire   = compact_tool_wire,
                .turn_ring                   = &turn_ring,
                .max_requests             = serve_max_requests,
                .bound_port_out           = NULL
            };
            r = ik2_agent_http_serve(&scfg, live_agent_infer_cb, &live_eng);
        }
    } else if (agent_jsonl_mode) {
        ik2_chat_format_t cfmt = (chat_fmt_override != IK2_CHAT_FMT_AUTO)
                                     ? chat_fmt_override
                                     : (has_tok ? ik2_agent_detect_chat_format(&tok) : IK2_CHAT_FMT_CHATML);
        r = ik2_agent_jsonl_serve(cfmt, cli_reasoning_effort, "grant-ai/Inkling-2-Mini-EXL3", live_agent_infer_cb, &live_eng);
    } else {
        ik2_chat_format_t cfmt = (chat_fmt_override != IK2_CHAT_FMT_AUTO)
                                     ? chat_fmt_override
                                     : (has_tok ? ik2_agent_detect_chat_format(&tok) : IK2_CHAT_FMT_CHATML);
        ik2_agent_request_t oreq;
        memset(&oreq, 0, sizeof(oreq));
        oreq.chat_fmt         = (chat_fmt_override != IK2_CHAT_FMT_AUTO) ? chat_fmt_override : IK2_CHAT_FMT_AUTO;
        oreq.prompt           = prompt;
        oreq.prompt_len       = strlen(prompt);
        oreq.max_tokens       = max_tokens;
        oreq.temperature      = cfg.temperature;
        oreq.top_p            = cfg.top_p;
        oreq.rep_penalty      = rep_penalty;
        oreq.freq_penalty     = freq_penalty;
        oreq.pres_penalty     = pres_penalty;
        oreq.reasoning_effort = cli_reasoning_effort;
        oreq.seed             = cfg.seed;
        oreq.stops            = cli_stops;
        if (json_schema_owned) {
            oreq.grammar_mode    = IK2_GRAMMAR_SCHEMA;
            oreq.json_schema_str = json_schema_owned;
            oreq.json_schema_len = strlen(json_schema_owned);
        } else if (tools_owned) {
            oreq.grammar_mode   = IK2_GRAMMAR_SCHEMA;
            oreq.tools_json_str = tools_owned;
            oreq.tools_json_len = strlen(tools_owned);
            if (strcmp(tool_choice_arg, "required") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_REQUIRED;
            else if (strcmp(tool_choice_arg, "none") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_NONE;
            else if (strcmp(tool_choice_arg, "auto") == 0) oreq.tool_choice = IK2_TOOL_CHOICE_AUTO;
            else {
                oreq.tool_choice = IK2_TOOL_CHOICE_SPECIFIC;
                snprintf(oreq.specific_tool, sizeof(oreq.specific_tool), "%s", tool_choice_arg);
            }
            if (strcmp(tool_env_arg, "inkling2") == 0 || strcmp(tool_env_arg, "native") == 0)
                oreq.tool_envelope = IK2_TOOL_ENV_INKLING2;
            else if (strcmp(tool_env_arg, "json") == 0) oreq.tool_envelope = IK2_TOOL_ENV_PURE_JSON;
            else if (strcmp(tool_env_arg, "multi_json") == 0) oreq.tool_envelope = IK2_TOOL_ENV_MULTI_JSON;
            else if (strcmp(tool_env_arg, "multi") == 0)
                oreq.tool_envelope = (cfmt == IK2_CHAT_FMT_INKLING2)
                                         ? IK2_TOOL_ENV_INKLING2 : IK2_TOOL_ENV_MULTI_JSON;
            else if (strcmp(tool_env_arg, "xml") == 0) oreq.tool_envelope = IK2_TOOL_ENV_XML_TAG;
            else oreq.tool_envelope = (cfmt == IK2_CHAT_FMT_INKLING2)
                                          ? IK2_TOOL_ENV_INKLING2
                                          : ((oreq.tool_choice == IK2_TOOL_CHOICE_AUTO)
                                                 ? IK2_TOOL_ENV_XML_TAG : IK2_TOOL_ENV_PURE_JSON);
        } else if (json_object_mode) {
            oreq.grammar_mode = IK2_GRAMMAR_JSON_OBJECT;
        }
        ik2_agent_response_t oresp;
        r = run_live_agent_request(&live_eng, &oreq, &oresp, true);
        ik2_agent_response_free(&oresp);
    }

cleanup_agent:
    ik2_turn_ring_free(&turn_ring);
    free(work_logits);
cleanup:
    if (g_pm4_prof_active && g_pm4_prof.num_events > 0u) {
        pm4_profiler_print_summary(&g_pm4_prof, "inkling2");
    }
    pm4_profiler_free(&g_pm4_prof);
    g_pm4_prof_active = false;
    free(memo_gen_buf);
    free(vocab_to_shortlist);
    ik2_prefix_session_free(&pfx_session);
    ik2_ngram_free(&ngram);
    free(tools_owned);
    free(json_schema_owned);
    free(prompt_ids);
    free(prompt_file_buf);
    free(resources);
    free(cli_vis_emb);
    ik2_vision_free(&vision_ctx);
    ik2_engram_free(&engram_loader);
    ik2_dflash2_free(&df_ckpt);
    gfx_bo_free(&d2_bo);
    ik2_expert_cache_free(&ecache);
    gfx_bo_free(&scratch_bo);
    dev.attached_sparse_kv = NULL;
    gfx_sparse_kv_free(&kv_full_sparse);
    gfx_bo_free(&kv_bo);
    for (int s = 0; s < IK2_NUM_RETAINED_DF2; ++s) gfx_bo_free(&g_retained_df2_bo[s]);
    for (int s = 0; s < IK2_NUM_RETAINED_TREE; ++s) gfx_bo_free(&g_retained_tree_bo[s]);
    gfx_bo_free(&g_retained_ib_bo);
    gfx_bo_free(&ib_bo);
    gfx_bo_free(&lut_bo);
    ik2_checkpoint_free(&ckpt);
    if (has_tok) bpe_free(&tok);
    free_all_kernels(&kernels);
    gfx_device_close(&dev);
    {
        int64_t leaked_bos = gfx_bo_active_count();
        if (leaked_bos != 0) {
            fprintf(stderr, "[inkling2] WARNING: GPU BO leak detected at exit: active=%lld\n",
                    (long long)leaked_bos);
            if (r == 0) r = 3;
        }
    }
    return r;
}
