/*
 * bench_main.c — Phase 0 + Phase 1 runner for Steam Deck OLED (gfx1033)
 *
 * Modes:
 *   ./pm4_bench bw   <bw_slc_bench.bin> [size_mb] [iters]
 *   ./pm4_bench gemv <exl3_mcg_gemv.bin> <test_vectors.bin>
 */

#define _POSIX_C_SOURCE 200809L
#include "amdgpu_pm4.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int run_bw_bench(gfx_device_t *dev, const char *bin_path, size_t size_mb, uint32_t iters) {
    gfx_kernel_t k;
    if (gfx_kernel_load_bin(dev, bin_path, 24, 24, 6, 0, &k) != 0) {
        return 1;
    }

    size_t bytes = size_mb * 1024ull * 1024ull;
    uint32_t n_vec4 = (uint32_t)(bytes / 16u);
    uint32_t grid_x = 1024;
    uint32_t block_x = 256; /* 8 Wave32 waves/WG */

    gfx_bo_t src_bo, dst_bo, ib_bo;
    if (gfx_bo_alloc(dev, bytes, false, &src_bo) != 0 ||
        gfx_bo_alloc(dev, grid_x * sizeof(uint32_t), false, &dst_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) {
        fprintf(stderr, "[bw] BO allocation failed\n");
        return 1;
    }

    /* Touch pages so LPDDR5 backing is faulted in before timing */
    memset(src_bo.cpu_ptr, 0x5A, bytes);
    memset(dst_bo.cpu_ptr, 0, grid_x * sizeof(uint32_t));

    uint32_t user_data[6] = {
        (uint32_t)(src_bo.gpu_va & 0xFFFFFFFFu),
        (uint32_t)(src_bo.gpu_va >> 32),
        (uint32_t)(dst_bo.gpu_va & 0xFFFFFFFFu),
        (uint32_t)(dst_bo.gpu_va >> 32),
        n_vec4,
        iters
    };

    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
    pm4_dispatch_kernel(&ib, &k, grid_x, 1, 1, block_x, 1, 1, user_data, 6);

    gfx_bo_t *res[3] = { &k.code_bo, &src_bo, &dst_bo };
    double ms = 0.0;
    int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 3, &ms);
    if (r == 0) {
        double total_gb = ((double)bytes * (double)iters) / 1e9;
        double gbps = total_gb / (ms / 1e3);
        printf("[bw] %zu MB x %u iters = %.2f GB in %.3f ms -> %.2f GB/s (slc)\n",
               size_mb, iters, total_gb, ms, gbps);
    } else {
        fprintf(stderr, "[bw] submit failed: %d\n", r);
    }

    gfx_bo_free(&ib_bo);
    gfx_bo_free(&dst_bo);
    gfx_bo_free(&src_bo);
    gfx_kernel_free(&k);
    return r;
}

typedef struct {
    uint32_t magic;      /* 0x334C5845 = "EXL3" */
    uint32_t K_dim;
    uint32_t N_dim;
    uint32_t k_bits;
    uint32_t mcg_mult;
} test_vec_header_t;

static int run_gemv_test(gfx_device_t *dev, const char *bin_path, const char *vec_path) {
    FILE *f = fopen(vec_path, "rb");
    if (!f) {
        fprintf(stderr, "[gemv] failed to open %s\n", vec_path);
        return 1;
    }

    test_vec_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != 0x334C5845u ||
        hdr.K_dim == 0 || (hdr.K_dim % 16u) != 0 || hdr.N_dim == 0 || (hdr.N_dim % 16u) != 0 ||
        (hdr.k_bits != 2u && hdr.k_bits != 3u)) {
        fprintf(stderr, "[gemv] invalid test vector header\n");
        fclose(f);
        return 1;
    }

    uint32_t K_tiles = hdr.K_dim / 16u;
    uint32_t N_tiles = hdr.N_dim / 16u;
    size_t w_bytes = (size_t)hdr.N_dim * (size_t)K_tiles * (size_t)(2u * hdr.k_bits);
    size_t suh_bytes = (size_t)hdr.K_dim * sizeof(uint16_t);
    size_t svh_bytes = (size_t)hdr.N_dim * sizeof(uint16_t);
    size_t lut_bytes = 256u * sizeof(float);
    size_t x_bytes = (size_t)hdr.K_dim * sizeof(uint16_t);
    size_t y_bytes = (size_t)hdr.N_dim * sizeof(float);

    gfx_kernel_t k;
    /* Rev 3 exl3_mcg_gemv: 16 user SGPRs, 1024 B LDS for 256-entry Gaussian LUT */
    if (gfx_kernel_load_bin(dev, bin_path, 48, 48, 16, 1024, &k) != 0) {
        fclose(f);
        return 1;
    }

    gfx_bo_t w_bo, suh_bo, svh_bo, lut_bo, x_bo, y_bo, ib_bo;
    if (gfx_bo_alloc(dev, w_bytes + 8u, false, &w_bo) != 0 ||
        gfx_bo_alloc(dev, suh_bytes, false, &suh_bo) != 0 ||
        gfx_bo_alloc(dev, svh_bytes, false, &svh_bo) != 0 ||
        gfx_bo_alloc(dev, lut_bytes, false, &lut_bo) != 0 ||
        gfx_bo_alloc(dev, x_bytes, false, &x_bo) != 0 ||
        gfx_bo_alloc(dev, y_bytes, false, &y_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) {
        fclose(f);
        return 1;
    }

    float *y_ref = (float *)malloc(y_bytes);
    if (!y_ref ||
        fread(w_bo.cpu_ptr, 1, w_bytes, f) != w_bytes ||
        fread(suh_bo.cpu_ptr, 1, suh_bytes, f) != suh_bytes ||
        fread(svh_bo.cpu_ptr, 1, svh_bytes, f) != svh_bytes ||
        fread(lut_bo.cpu_ptr, 1, lut_bytes, f) != lut_bytes ||
        fread(x_bo.cpu_ptr, 1, x_bytes, f) != x_bytes ||
        fread(y_ref, 1, y_bytes, f) != y_bytes) {
        fprintf(stderr, "[gemv] short read from %s\n", vec_path);
        free(y_ref);
        fclose(f);
        return 1;
    }
    fclose(f);
    memset((uint8_t *)w_bo.cpu_ptr + w_bytes, 0, 8u);
    memset(y_bo.cpu_ptr, 0, y_bytes);

    uint32_t user_data[16] = {
        (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(w_bo.gpu_va >> 32),
        (uint32_t)(suh_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(suh_bo.gpu_va >> 32),
        (uint32_t)(svh_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(svh_bo.gpu_va >> 32),
        (uint32_t)(lut_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(lut_bo.gpu_va >> 32),
        (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(x_bo.gpu_va >> 32),
        (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(y_bo.gpu_va >> 32),
        K_tiles, N_tiles, hdr.k_bits, hdr.mcg_mult
    };

    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
    pm4_dispatch_kernel(&ib, &k, N_tiles, 1, 1, 32, 1, 1, user_data, 16);

    gfx_bo_t *res[7] = { &k.code_bo, &w_bo, &suh_bo, &svh_bo, &lut_bo, &x_bo, &y_bo };
    double ms = 0.0;
    int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 7, &ms);
    if (r == 0) {
        const float *y_gpu = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0;
        for (uint32_t i = 0; i < hdr.N_dim; ++i) {
            double d = fabs((double)y_gpu[i] - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
        }
        double rmse = sqrt(sum_sq / (double)hdr.N_dim);
        printf("[gemv] K=%u N=%u k_bits=%u | %.3f ms | max_abs_err=%.6g rmse=%.6g %s\n",
               hdr.K_dim, hdr.N_dim, hdr.k_bits, ms, max_abs, rmse,
               (max_abs < 1e-3) ? "[PASS]" : "[FAIL]");
        if (max_abs >= 1e-3) r = 2;
    }

    free(y_ref);
    gfx_bo_free(&ib_bo);
    gfx_bo_free(&y_bo);
    gfx_bo_free(&x_bo);
    gfx_bo_free(&lut_bo);
    gfx_bo_free(&svh_bo);
    gfx_bo_free(&suh_bo);
    gfx_bo_free(&w_bo);
    gfx_kernel_free(&k);
    return r;
}

static int run_fp8_test(gfx_device_t *dev, const char *bin_path, const char *vec_path) {
    FILE *f = fopen(vec_path, "rb");
    if (!f) { fprintf(stderr, "[fp8] failed to open %s\n", vec_path); return 1; }
    uint32_t hdr[3];
    if (fread(hdr, sizeof(uint32_t), 3, f) != 3 || hdr[0] != 0x38504642u) {
        fprintf(stderr, "[fp8] invalid header\n"); fclose(f); return 1;
    }
    uint32_t K_dim = hdr[1], N_dim = hdr[2];
    size_t w_bytes = (size_t)N_dim * (size_t)K_dim;
    size_t s_bytes = (size_t)(N_dim / 128u) * (size_t)(K_dim / 128u) * sizeof(float);
    size_t x_bytes = (size_t)K_dim * sizeof(uint16_t);
    size_t y_bytes = (size_t)N_dim * sizeof(float);

    gfx_kernel_t k;
    if (gfx_kernel_load_bin(dev, bin_path, 32, 32, 10, 0, &k) != 0) { fclose(f); return 1; }

    gfx_bo_t w_bo, s_bo, x_bo, y_bo, ib_bo;
    if (gfx_bo_alloc(dev, w_bytes, false, &w_bo) != 0 ||
        gfx_bo_alloc(dev, s_bytes, false, &s_bo) != 0 ||
        gfx_bo_alloc(dev, x_bytes, false, &x_bo) != 0 ||
        gfx_bo_alloc(dev, y_bytes, false, &y_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) { fclose(f); return 1; }

    float *y_ref = (float *)malloc(y_bytes);
    if (!y_ref ||
        fread(w_bo.cpu_ptr, 1, w_bytes, f) != w_bytes ||
        fread(s_bo.cpu_ptr, 1, s_bytes, f) != s_bytes ||
        fread(x_bo.cpu_ptr, 1, x_bytes, f) != x_bytes ||
        fread(y_ref, 1, y_bytes, f) != y_bytes) {
        free(y_ref); fclose(f); return 1;
    }
    fclose(f);
    memset(y_bo.cpu_ptr, 0, y_bytes);

    uint32_t ud[10] = {
        (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
        (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
        (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
        (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
        K_dim / 128u, N_dim
    };
    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
    pm4_dispatch_kernel(&ib, &k, N_dim, 1, 1, 32, 1, 1, ud, 10);

    gfx_bo_t *res[5] = { &k.code_bo, &w_bo, &s_bo, &x_bo, &y_bo };
    double ms = 0.0;
    int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
    if (r == 0) {
        const float *y_gpu = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0;
        for (uint32_t i = 0; i < N_dim; ++i) {
            double d = fabs((double)y_gpu[i] - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
        }
        double rmse = sqrt(sum_sq / (double)N_dim);
        printf("[fp8]  K=%u N=%u | %.3f ms | max_abs_err=%.6g rmse=%.6g %s\n",
               K_dim, N_dim, ms, max_abs, rmse, (max_abs < 1e-2) ? "[PASS]" : "[FAIL]");
        if (max_abs >= 1e-2) r = 2;
    }

    free(y_ref);
    gfx_bo_free(&ib_bo); gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&s_bo); gfx_bo_free(&w_bo);
    gfx_kernel_free(&k);
    return r;
}

static int run_nvfp4_test(gfx_device_t *dev, const char *bin_path, const char *vec_path) {
    FILE *f = fopen(vec_path, "rb");
    if (!f) { fprintf(stderr, "[nvfp4] failed to open %s\n", vec_path); return 1; }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != 0x3450464Eu) {
        fprintf(stderr, "[nvfp4] invalid header\n"); fclose(f); return 1;
    }
    uint32_t K_dim = hdr[1], N_dim = hdr[2], tscale_bits = hdr[3];
    size_t w_bytes = (size_t)N_dim * (size_t)(K_dim / 2u);
    size_t s_bytes = (size_t)N_dim * (size_t)(K_dim / 16u);
    size_t x_bytes = (size_t)K_dim * sizeof(uint16_t);
    size_t y_bytes = (size_t)N_dim * sizeof(float);

    gfx_kernel_t k;
    if (gfx_kernel_load_bin(dev, bin_path, 32, 32, 11, 0, &k) != 0) { fclose(f); return 1; }

    gfx_bo_t w_bo, s_bo, x_bo, y_bo, ib_bo;
    if (gfx_bo_alloc(dev, w_bytes, false, &w_bo) != 0 ||
        gfx_bo_alloc(dev, s_bytes, false, &s_bo) != 0 ||
        gfx_bo_alloc(dev, x_bytes, false, &x_bo) != 0 ||
        gfx_bo_alloc(dev, y_bytes, false, &y_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) { fclose(f); return 1; }

    float *y_ref = (float *)malloc(y_bytes);
    if (!y_ref ||
        fread(w_bo.cpu_ptr, 1, w_bytes, f) != w_bytes ||
        fread(s_bo.cpu_ptr, 1, s_bytes, f) != s_bytes ||
        fread(x_bo.cpu_ptr, 1, x_bytes, f) != x_bytes ||
        fread(y_ref, 1, y_bytes, f) != y_bytes) {
        free(y_ref); fclose(f); return 1;
    }
    fclose(f);
    memset(y_bo.cpu_ptr, 0, y_bytes);

    uint32_t ud[11] = {
        (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
        (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
        (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
        (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
        K_dim / 16u, N_dim, tscale_bits
    };
    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
    pm4_dispatch_kernel(&ib, &k, N_dim, 1, 1, 32, 1, 1, ud, 11);

    gfx_bo_t *res[5] = { &k.code_bo, &w_bo, &s_bo, &x_bo, &y_bo };
    double ms = 0.0;
    int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
    if (r == 0) {
        const float *y_gpu = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0;
        for (uint32_t i = 0; i < N_dim; ++i) {
            double d = fabs((double)y_gpu[i] - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
        }
        double rmse = sqrt(sum_sq / (double)N_dim);
        printf("[nvfp4] K=%u N=%u | %.3f ms | max_abs_err=%.6g rmse=%.6g %s\n",
               K_dim, N_dim, ms, max_abs, rmse, (max_abs < 1e-2) ? "[PASS]" : "[FAIL]");
        if (max_abs >= 1e-2) r = 2;
    }

    free(y_ref);
    gfx_bo_free(&ib_bo); gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&s_bo); gfx_bo_free(&w_bo);
    gfx_kernel_free(&k);
    return r;
}

static int run_attn_test(gfx_device_t *dev, const char *elf_path, const char *vec_path) {
    FILE *f = fopen(vec_path, "rb");
    if (!f) { fprintf(stderr, "[attn] failed to open %s\n", vec_path); return 1; }
    uint32_t hdr[4];
    if (fread(hdr, sizeof(uint32_t), 4, f) != 4 || hdr[0] != 0x4E545441u) {
        fprintf(stderr, "[attn] invalid header\n"); fclose(f); return 1;
    }
    uint32_t seq_len = hdr[1], swa_window = hdr[2], sink_bits = hdr[3];
    size_t q_bytes = 24u * 128u * sizeof(float);
    size_t kv_bytes = 8u * (size_t)seq_len * 128u;
    size_t kvs_bytes = 8u * (size_t)seq_len * 2u * sizeof(float);

    gfx_kernel_t k;
    if (gfx_kernel_load_elf(dev, elf_path, "flash_attn_swa_gqa", 40, 40, 16, 0, &k) != 0) {
        fclose(f); return 1;
    }

    gfx_bo_t q_bo, k_bo, v_bo, s_bo, g_bo, o_bo, ib_bo;
    if (gfx_bo_alloc(dev, q_bytes, false, &q_bo) != 0 ||
        gfx_bo_alloc(dev, kv_bytes, false, &k_bo) != 0 ||
        gfx_bo_alloc(dev, kv_bytes, false, &v_bo) != 0 ||
        gfx_bo_alloc(dev, kvs_bytes, false, &s_bo) != 0 ||
        gfx_bo_alloc(dev, q_bytes, false, &g_bo) != 0 ||
        gfx_bo_alloc(dev, q_bytes, false, &o_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) { fclose(f); return 1; }

    float *o_ref = (float *)malloc(q_bytes);
    if (!o_ref ||
        fread(q_bo.cpu_ptr, 1, q_bytes, f) != q_bytes ||
        fread(k_bo.cpu_ptr, 1, kv_bytes, f) != kv_bytes ||
        fread(v_bo.cpu_ptr, 1, kv_bytes, f) != kv_bytes ||
        fread(s_bo.cpu_ptr, 1, kvs_bytes, f) != kvs_bytes ||
        fread(g_bo.cpu_ptr, 1, q_bytes, f) != q_bytes ||
        fread(o_ref, 1, q_bytes, f) != q_bytes) {
        free(o_ref); fclose(f); return 1;
    }
    fclose(f);
    memset(o_bo.cpu_ptr, 0, q_bytes);

    uint32_t ud[16] = {
        (uint32_t)(q_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(q_bo.gpu_va >> 32),
        (uint32_t)(k_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(k_bo.gpu_va >> 32),
        (uint32_t)(v_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(v_bo.gpu_va >> 32),
        (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
        (uint32_t)(o_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(o_bo.gpu_va >> 32),
        (uint32_t)(g_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(g_bo.gpu_va >> 32),
        seq_len, swa_window, sink_bits, seq_len
    };
    pm4_ib_t ib;
    pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
    pm4_dispatch_kernel(&ib, &k, 24, 1, 1, 32, 1, 1, ud, 16);

    gfx_bo_t *res[7] = { &k.code_bo, &q_bo, &k_bo, &v_bo, &s_bo, &g_bo, &o_bo };
    double ms = 0.0;
    int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 7, &ms);
    if (r == 0) {
        const float *o_gpu = (const float *)o_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0;
        for (uint32_t i = 0; i < 24u * 128u; ++i) {
            double d = fabs((double)o_gpu[i] - (double)o_ref[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
        }
        double rmse = sqrt(sum_sq / (double)(24u * 128u));
        printf("[attn] seq=%u swa=%u | %.3f ms | max_abs_err=%.6g rmse=%.6g %s\n",
               seq_len, swa_window, ms, max_abs, rmse, (max_abs < 1e-3) ? "[PASS]" : "[FAIL]");
        if (max_abs >= 1e-3) r = 2;
    }

    free(o_ref);
    gfx_bo_free(&ib_bo); gfx_bo_free(&o_bo); gfx_bo_free(&g_bo);
    gfx_bo_free(&s_bo); gfx_bo_free(&v_bo); gfx_bo_free(&k_bo); gfx_bo_free(&q_bo);
    gfx_kernel_free(&k);
    return r;
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float v = ldexpf((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int run_loopops_test(gfx_device_t *dev, const char *loop_elf, const char *attn_elf) {
    int rc = 0;
    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) return 1;

    /* 1. moe_router_top8 (LDS=1024 B) */
    {
        gfx_kernel_t k;
        gfx_bo_t logits_bo, idx_bo, w_bo;
        if (gfx_kernel_load_elf(dev, loop_elf, "moe_router_top8", 32, 32, 6, 1024, &k) != 0 ||
            gfx_bo_alloc(dev, 128 * sizeof(float), false, &logits_bo) != 0 ||
            gfx_bo_alloc(dev, 8 * sizeof(uint32_t), false, &idx_bo) != 0 ||
            gfx_bo_alloc(dev, 8 * sizeof(float), false, &w_bo) != 0) return 1;

        float *logits = (float *)logits_bo.cpu_ptr;
        for (int i = 0; i < 128; ++i) logits[i] = sinf((float)i * 0.37f) * 2.5f + (i == 42 ? 5.0f : 0.0f);
        uint32_t ud[6] = {
            (uint32_t)(logits_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(logits_bo.gpu_va >> 32),
            (uint32_t)(idx_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(idx_bo.gpu_va >> 32),
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu),      (uint32_t)(w_bo.gpu_va >> 32)
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, 1, 1, 1, 32, 1, 1, ud, 6);
        gfx_bo_t *res[4] = { &k.code_bo, &logits_bo, &idx_bo, &w_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 4, &ms);
        const uint32_t *idx = (const uint32_t *)idx_bo.cpu_ptr;
        const float *w = (const float *)w_bo.cpu_ptr;
        double sum_w = 0.0;
        for (int i = 0; i < 8; ++i) sum_w += w[i];
        bool ok = (r == 0 && idx[0] == 42u && fabs(sum_w - 8.0) < 1e-3);
        printf("[router] top0=%u sum_w=%.6f | %.3f ms %s\n", idx[0], sum_w, ms, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&w_bo); gfx_bo_free(&idx_bo); gfx_bo_free(&logits_bo); gfx_kernel_free(&k);
    }

    /* 2. short_conv4_kv */
    {
        const uint32_t D = 1024;
        gfx_kernel_t k;
        gfx_bo_t x_bo, st_bo, w_bo, y_bo;
        if (gfx_kernel_load_elf(dev, loop_elf, "short_conv4_kv", 32, 32, 10, 0, &k) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, 3 * D * sizeof(float), false, &st_bo) != 0 ||
            gfx_bo_alloc(dev, 4 * D * sizeof(float), false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &y_bo) != 0) return 1;

        float *x = (float *)x_bo.cpu_ptr;
        float *st = (float *)st_bo.cpu_ptr;
        float *w = (float *)w_bo.cpu_ptr;
        float y_ref[1024];
        for (uint32_t c = 0; c < D; ++c) {
            x[c] = sinf((float)c * 0.11f);
            st[c] = cosf((float)c * 0.07f);
            st[D + c] = sinf((float)c * 0.05f);
            st[2 * D + c] = cosf((float)c * 0.03f);
            w[4 * c + 0] = 0.1f; w[4 * c + 1] = 0.2f; w[4 * c + 2] = -0.15f; w[4 * c + 3] = 0.3f;
            float conv = w[4 * c + 0] * st[c] + w[4 * c + 1] * st[D + c] + w[4 * c + 2] * st[2 * D + c] + w[4 * c + 3] * x[c];
            y_ref[c] = conv + x[c];
        }
        uint32_t ud[10] = {
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(st_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(st_bo.gpu_va >> 32),
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(w_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(y_bo.gpu_va >> 32),
            D, 0x3F800000u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, D / 32u, 1, 1, 32, 1, 1, ud, 10);
        gfx_bo_t *res[5] = { &k.code_bo, &x_bo, &st_bo, &w_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
        const float *y_gpu = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t c = 0; c < D; ++c) {
            double d = fabs((double)y_gpu[c] - (double)y_ref[c]);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-5);
        printf("[conv4]  D=%u | %.3f ms | max_abs_err=%.6g %s\n", D, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&w_bo); gfx_bo_free(&st_bo); gfx_bo_free(&x_bo); gfx_kernel_free(&k);
    }

    /* 3. cross_pass_gate_r64 */
    {
        const uint32_t D = 2304;
        gfx_kernel_t k;
        gfx_bo_t x_bo, g_bo, m_bo, y_bo;
        if (gfx_kernel_load_elf(dev, loop_elf, "cross_pass_gate_r64", 24, 24, 9, 0, &k) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &g_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &m_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &y_bo) != 0) return 1;

        float *x = (float *)x_bo.cpu_ptr, *g = (float *)g_bo.cpu_ptr, *m = (float *)m_bo.cpu_ptr;
        float y_ref[2304];
        for (uint32_t i = 0; i < D; ++i) {
            x[i] = sinf((float)i * 0.03f);
            g[i] = cosf((float)i * 0.07f) * 3.0f;
            m[i] = sinf((float)i * 0.13f);
            y_ref[i] = x[i] + tanhf(g[i]) * m[i];
        }
        uint32_t ud[9] = {
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(g_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(g_bo.gpu_va >> 32),
            (uint32_t)(m_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(m_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            D
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, (D + 31u) / 32u, 1, 1, 32, 1, 1, ud, 9);
        gfx_bo_t *res[5] = { &k.code_bo, &x_bo, &g_bo, &m_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
        const float *y_gpu = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double d = fabs((double)y_gpu[i] - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-4);
        printf("[gate64] D=%u | %.3f ms | max_abs_err=%.6g %s\n", D, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&m_bo); gfx_bo_free(&g_bo); gfx_bo_free(&x_bo); gfx_kernel_free(&k);
    }

    /* 4. swiglu_mul */
    {
        const uint32_t N = 1152;
        gfx_kernel_t k;
        gfx_bo_t g_bo, u_bo, y_bo;
        if (gfx_kernel_load_elf(dev, attn_elf, "swiglu_mul", 16, 16, 7, 0, &k) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &g_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &u_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(uint16_t), false, &y_bo) != 0) return 1;

        float *g = (float *)g_bo.cpu_ptr, *u = (float *)u_bo.cpu_ptr;
        float y_ref[1152];
        for (uint32_t i = 0; i < N; ++i) {
            g[i] = sinf((float)i * 0.09f) * 2.0f;
            u[i] = cosf((float)i * 0.05f) * 1.5f;
            y_ref[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
        }
        uint32_t ud[7] = {
            (uint32_t)(g_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(g_bo.gpu_va >> 32),
            (uint32_t)(u_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(u_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            N
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, (N + 31u) / 32u, 1, 1, 32, 1, 1, ud, 7);
        gfx_bo_t *res[4] = { &k.code_bo, &g_bo, &u_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 4, &ms);
        const uint16_t *y_gpu = (const uint16_t *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double d = fabs((double)f16_to_f32(y_gpu[i]) - (double)y_ref[i]);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 2e-3);
        printf("[swiglu] N=%u | %.3f ms | max_abs_err=%.6g (FP16 out) %s\n", N, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&u_bo); gfx_bo_free(&g_bo); gfx_kernel_free(&k);
    }

    gfx_bo_free(&ib_bo);
    return rc;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static uint16_t f32_to_f16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static int run_decodeops_test(gfx_device_t *dev, const char *dec_elf) {
    int rc = 0;
    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) return 1;

    /* 1. rmsnorm_bf16w_to_f16 (both f32 and f16 output) */
    {
        const uint32_t D = 2304;
        gfx_kernel_t k;
        gfx_bo_t x_bo, w_bo, y_bo;
        if (gfx_kernel_load_elf(dev, dec_elf, "rmsnorm_bf16w_to_f16", 32, 32, 9, 0, &k) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(uint16_t), false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &y_bo) != 0) return 1;

        float *x = (float *)x_bo.cpu_ptr;
        uint16_t *w = (uint16_t *)w_bo.cpu_ptr;
        double ss = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            x[i] = sinf((float)i * 0.03f) * 1.5f;
            w[i] = f32_to_bf16(0.8f + 0.4f * cosf((float)i * 0.02f));
            ss += (double)x[i] * (double)x[i];
        }
        double inv_rms = 1.0 / sqrt(ss / (double)D + 1e-6);

        uint32_t ud[9] = {
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            D, 0x358637BDu, 1u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, 1, 1, 1, 32, 1, 1, ud, 9);
        gfx_bo_t *res[4] = { &k.code_bo, &x_bo, &w_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 4, &ms);
        const float *y = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double ref = (double)x[i] * inv_rms * (double)bf16_to_f32(w[i]);
            double d = fabs((double)y[i] - ref);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-4);
        printf("[dec:rmsnorm_bf16] D=%u | %.3f ms | max_abs_err=%.6g %s\n", D, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&w_bo); gfx_bo_free(&x_bo); gfx_kernel_free(&k);
    }

    /* 2. bf16_gemv_f32 (router 128 x 2304 + bias) */
    {
        const uint32_t K = 2304, N = 128;
        gfx_kernel_t k;
        gfx_bo_t w_bo, x_bo, b_bo, y_bo;
        if (gfx_kernel_load_elf(dev, dec_elf, "bf16_gemv_f32", 32, 32, 11, 0, &k) != 0 ||
            gfx_bo_alloc(dev, (size_t)N * K * sizeof(uint16_t), false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, K * sizeof(float), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &b_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &y_bo) != 0) return 1;

        uint16_t *w = (uint16_t *)w_bo.cpu_ptr;
        float *x = (float *)x_bo.cpu_ptr;
        float *b = (float *)b_bo.cpu_ptr;
        for (uint32_t i = 0; i < K; ++i) x[i] = sinf((float)i * 0.01f) * 0.5f;
        for (uint32_t n = 0; n < N; ++n) {
            b[n] = cosf((float)n * 0.1f) * 0.25f;
            for (uint32_t j = 0; j < K; ++j) {
                w[n * K + j] = f32_to_bf16(sinf((float)(n * 7u + j) * 0.005f) * 0.1f);
            }
        }
        uint32_t ud[11] = {
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(b_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            K, N, 1u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, N, 1, 1, 32, 1, 1, ud, 11);
        gfx_bo_t *res[5] = { &k.code_bo, &w_bo, &x_bo, &b_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
        const float *y = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t n = 0; n < N; ++n) {
            double acc = b[n];
            for (uint32_t j = 0; j < K; ++j) acc += (double)bf16_to_f32(w[n * K + j]) * (double)x[j];
            double d = fabs((double)y[n] - acc);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-3);
        printf("[dec:bf16_gemv]    %ux%u | %.3f ms | max_abs_err=%.6g %s\n", N, K, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&b_bo); gfx_bo_free(&x_bo); gfx_bo_free(&w_bo); gfx_kernel_free(&k);
    }

    /* 3. swiglu_softcap_f32 + logit_softcap_f32 */
    {
        const uint32_t N = 1152;
        gfx_kernel_t k_swi, k_cap;
        gfx_bo_t g_bo, u_bo, y_bo;
        if (gfx_kernel_load_elf(dev, dec_elf, "swiglu_softcap_f32", 32, 32, 9, 0, &k_swi) != 0 ||
            gfx_kernel_load_elf(dev, dec_elf, "logit_softcap_f32", 32, 32, 4, 0, &k_cap) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &g_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &u_bo) != 0 ||
            gfx_bo_alloc(dev, N * sizeof(float), false, &y_bo) != 0) return 1;

        float *g = (float *)g_bo.cpu_ptr, *u = (float *)u_bo.cpu_ptr;
        for (uint32_t i = 0; i < N; ++i) {
            g[i] = sinf((float)i * 0.07f) * 3.0f;
            u[i] = cosf((float)i * 0.04f) * 10.0f;
        }
        uint32_t ud_swi[9] = {
            (uint32_t)(g_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(g_bo.gpu_va >> 32),
            (uint32_t)(u_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(u_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            N, 0x40800000u, 0x41C80000u
        };
        uint32_t ud_cap[4] = {
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            N, 0x41F00000u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k_swi, (N + 31u) / 32u, 1, 1, 32, 1, 1, ud_swi, 9);
        pm4_dispatch_kernel(&ib, &k_cap, (N + 31u) / 32u, 1, 1, 32, 1, 1, ud_cap, 4);
        gfx_bo_t *res[5] = { &k_swi.code_bo, &k_cap.code_bo, &g_bo, &u_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
        const float *y = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            double gc = 4.0 * tanh((double)g[i] / 4.0);
            double uc = 25.0 * tanh((double)u[i] / 25.0);
            double s = (gc / (1.0 + exp(-gc))) * uc;
            double ref = 30.0 * tanh(s / 30.0);
            double d = fabs((double)y[i] - ref);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-4);
        printf("[dec:softcap]      N=%u | %.3f ms | max_abs_err=%.6g %s\n", N, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&u_bo); gfx_bo_free(&g_bo);
        gfx_kernel_free(&k_cap); gfx_kernel_free(&k_swi);
    }

    /* 4. exl3_hadamard128_scale_f32 (involution check: H128(H128(x)) == x with scale=1) */
    {
        const uint32_t D = 2304;
        gfx_kernel_t k;
        gfx_bo_t x_bo, s_bo, y_bo;
        if (gfx_kernel_load_elf(dev, dec_elf, "exl3_hadamard128_scale_f32", 32, 32, 8, 0, &k) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(uint16_t), false, &s_bo) != 0 ||
            gfx_bo_alloc(dev, D * sizeof(float), false, &y_bo) != 0) return 1;

        float *x = (float *)x_bo.cpu_ptr;
        uint16_t *s = (uint16_t *)s_bo.cpu_ptr;
        uint16_t one_h = f32_to_f16(1.0f);
        for (uint32_t i = 0; i < D; ++i) {
            x[i] = sinf((float)i * 0.11f) * 2.0f;
            s[i] = one_h;
        }
        uint32_t ud1[8] = {
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            D, 1u
        };
        uint32_t ud2[8] = {
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            D, 0u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, D / 128u, 1, 1, 32, 1, 1, ud1, 8);
        pm4_dispatch_kernel(&ib, &k, D / 128u, 1, 1, 32, 1, 1, ud2, 8);
        gfx_bo_t *res[4] = { &k.code_bo, &x_bo, &s_bo, &y_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 4, &ms);
        const float *y = (const float *)y_bo.cpu_ptr;
        double max_abs = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double d = fabs((double)y[i] - (double)x[i]);
            if (d > max_abs) max_abs = d;
        }
        bool ok = (r == 0 && max_abs < 1e-4);
        printf("[dec:wht128]       D=%u | %.3f ms | roundtrip_err=%.6g %s\n", D, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&y_bo); gfx_bo_free(&s_bo); gfx_bo_free(&x_bo); gfx_kernel_free(&k);
    }

    /* 5. kv_cache_append_fp8 + residual_add_f32 + moe_weighted_accum_f32 + cast_f32_to_f16 */
    {
        gfx_kernel_t k_kv, k_res, k_acc, k_cast;
        gfx_bo_t k_in, v_in, k_c, v_c, sc, a_bo, b_bo, w_bo, f16_bo;
        if (gfx_kernel_load_elf(dev, dec_elf, "kv_cache_append_fp8", 32, 32, 13, 0, &k_kv) != 0 ||
            gfx_kernel_load_elf(dev, dec_elf, "residual_add_f32", 32, 32, 8, 0, &k_res) != 0 ||
            gfx_kernel_load_elf(dev, dec_elf, "moe_weighted_accum_f32", 32, 32, 9, 0, &k_acc) != 0 ||
            gfx_kernel_load_elf(dev, dec_elf, "cast_f32_to_f16", 32, 32, 5, 0, &k_cast) != 0 ||
            gfx_bo_alloc(dev, 1024 * sizeof(float), false, &k_in) != 0 ||
            gfx_bo_alloc(dev, 1024 * sizeof(float), false, &v_in) != 0 ||
            gfx_bo_alloc(dev, 8 * 16 * 128, false, &k_c) != 0 ||
            gfx_bo_alloc(dev, 8 * 16 * 128, false, &v_c) != 0 ||
            gfx_bo_alloc(dev, 8 * 16 * 2 * sizeof(float), false, &sc) != 0 ||
            gfx_bo_alloc(dev, 2304 * sizeof(float), false, &a_bo) != 0 ||
            gfx_bo_alloc(dev, 2304 * sizeof(float), false, &b_bo) != 0 ||
            gfx_bo_alloc(dev, 8 * sizeof(float), false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, 2304 * sizeof(uint16_t), false, &f16_bo) != 0) return 1;

        float *kp = (float *)k_in.cpu_ptr, *vp = (float *)v_in.cpu_ptr;
        for (uint32_t i = 0; i < 1024; ++i) { kp[i] = sinf((float)i * 0.1f) * 3.0f; vp[i] = cosf((float)i * 0.1f) * 2.0f; }
        float *ap = (float *)a_bo.cpu_ptr, *bp = (float *)b_bo.cpu_ptr, *wp = (float *)w_bo.cpu_ptr;
        for (uint32_t i = 0; i < 2304; ++i) { ap[i] = 1.0f; bp[i] = 2.0f; }
        for (uint32_t i = 0; i < 8; ++i) wp[i] = 0.25f;

        uint32_t ud_kv[13] = {
            (uint32_t)(k_in.gpu_va & 0xFFFFFFFFu), (uint32_t)(k_in.gpu_va >> 32),
            (uint32_t)(v_in.gpu_va & 0xFFFFFFFFu), (uint32_t)(v_in.gpu_va >> 32),
            (uint32_t)(k_c.gpu_va & 0xFFFFFFFFu),  (uint32_t)(k_c.gpu_va >> 32),
            (uint32_t)(v_c.gpu_va & 0xFFFFFFFFu),  (uint32_t)(v_c.gpu_va >> 32),
            (uint32_t)(sc.gpu_va & 0xFFFFFFFFu),   (uint32_t)(sc.gpu_va >> 32),
            3u, 16u, 8u
        };
        uint32_t ud_acc[9] = {
            (uint32_t)(a_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(a_bo.gpu_va >> 32),
            (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(b_bo.gpu_va >> 32),
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
            2304u, 0u, 1u
        };
        uint32_t ud_res[8] = {
            (uint32_t)(a_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(a_bo.gpu_va >> 32),
            (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(b_bo.gpu_va >> 32),
            (uint32_t)(a_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(a_bo.gpu_va >> 32),
            2304u, 0x3F800000u
        };
        uint32_t ud_cast[5] = {
            (uint32_t)(a_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(a_bo.gpu_va >> 32),
            (uint32_t)(f16_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(f16_bo.gpu_va >> 32),
            2304u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k_kv, 8, 1, 1, 32, 1, 1, ud_kv, 13);
        pm4_dispatch_kernel(&ib, &k_acc, (2304u + 31u) / 32u, 1, 1, 32, 1, 1, ud_acc, 9);
        pm4_dispatch_kernel(&ib, &k_res, (2304u + 31u) / 32u, 1, 1, 32, 1, 1, ud_res, 8);
        pm4_dispatch_kernel(&ib, &k_cast, (2304u + 31u) / 32u, 1, 1, 32, 1, 1, ud_cast, 5);
        gfx_bo_t *res[13] = { &k_kv.code_bo, &k_res.code_bo, &k_acc.code_bo, &k_cast.code_bo,
                              &k_in, &v_in, &k_c, &v_c, &sc, &a_bo, &b_bo, &w_bo, &f16_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 13, &ms);
        const float *scp = (const float *)sc.cpu_ptr;
        const uint16_t *f16p = (const uint16_t *)f16_bo.cpu_ptr;
        /* a = 0.25*2.0 + 1.0*2.0 = 2.5f */
        float got_f16 = f16_to_f32(f16p[0]);
        bool ok = (r == 0 && scp[3 * 2] > 0.0f && fabsf(got_f16 - 2.5f) < 1e-3f);
        printf("[dec:kv+res+acc]   %.3f ms | k_scale=%.4f f16_out=%.3f (exp 2.500) %s\n",
               ms, scp[3 * 2], got_f16, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&f16_bo); gfx_bo_free(&w_bo); gfx_bo_free(&b_bo); gfx_bo_free(&a_bo);
        gfx_bo_free(&sc); gfx_bo_free(&v_c); gfx_bo_free(&k_c); gfx_bo_free(&v_in); gfx_bo_free(&k_in);
        gfx_kernel_free(&k_cast); gfx_kernel_free(&k_acc); gfx_kernel_free(&k_res); gfx_kernel_free(&k_kv);
    }

    gfx_bo_free(&ib_bo);
    return rc;
}

static size_t bench_mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            (void)sscanf(line + 13, " %zu", &kb);
            break;
        }
    }
    fclose(f);
    return kb / 1024u;
}

static int run_userptr_probe(gfx_device_t *dev, const char *bw_bin, const char *model_dir) {
    printf("[userptr] MemAvailable before: %zu MiB\n", bench_mem_avail_mb());
    gfx_kernel_t k;
    if (gfx_kernel_load_bin(dev, bw_bin, 24, 24, 6, 0, &k) != 0) return 1;
    gfx_bo_t dst_bo, ib_bo;
    if (gfx_bo_alloc(dev, 4096, false, &dst_bo) != 0 ||
        gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0) {
        gfx_kernel_free(&k);
        return 1;
    }

    int fds[24];
    void *maps[24];
    size_t sizes[24];
    gfx_bo_t ubos[24];
    size_t n_ok = 0;
    memset(fds, -1, sizeof(fds));
    memset(maps, 0, sizeof(maps));
    memset(sizes, 0, sizeof(sizes));
    memset(ubos, 0, sizeof(ubos));

    for (int l = 0; l < 24; ++l) {
        char path[512];
        snprintf(path, sizeof(path), "%s/exl3-layer-%02d.safetensors", model_dir, l);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) break;
        struct stat sb;
        if (fstat(fd, &sb) != 0 || sb.st_size <= 0) { close(fd); break; }
        void *m = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); break; }
        int r = gfx_bo_import_userptr(dev, m, (size_t)sb.st_size, &ubos[n_ok]);
        if (r != 0) {
            printf("[userptr] import failed at shard %d (err=%d)\n", l, r);
            munmap(m, (size_t)sb.st_size);
            close(fd);
            break;
        }
        fds[n_ok] = fd;
        maps[n_ok] = m;
        sizes[n_ok] = (size_t)sb.st_size;
        n_ok++;
    }
    printf("[userptr] Imported %zu/24 mmap shards via USERPTR (MemAvailable=%zu MiB)\n",
           n_ok, bench_mem_avail_mb());

    int rc = (n_ok > 0) ? 0 : 1;
    size_t test_counts[3] = { 1, 12, 24 };
    for (int t = 0; t < 3; ++t) {
        size_t cnt = test_counts[t];
        if (cnt > n_ok) continue;
        uint32_t ud[6] = {
            (uint32_t)(ubos[0].gpu_va & 0xFFFFFFFFu), (uint32_t)(ubos[0].gpu_va >> 32),
            (uint32_t)(dst_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(dst_bo.gpu_va >> 32),
            65536u, 1u
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k, 16, 1, 1, 256, 1, 1, ud, 6);

        gfx_bo_t *res[28];
        size_t nr = 0;
        res[nr++] = &k.code_bo;
        res[nr++] = &dst_bo;
        for (size_t i = 0; i < cnt; ++i) res[nr++] = &ubos[i];
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, nr, &ms);
        printf("[userptr] CS submit with %2zu shards: rc=%d (%.3f ms, MemAvailable=%zu MiB) %s\n",
               cnt, r, ms, bench_mem_avail_mb(), (r == 0) ? "[PASS]" : "[FAIL]");
        if (t == 0 && r != 0) rc = 2;
    }

    for (size_t i = 0; i < n_ok; ++i) {
        gfx_bo_free(&ubos[i]);
        munmap(maps[i], sizes[i]);
        close(fds[i]);
    }
    gfx_bo_free(&ib_bo);
    gfx_bo_free(&dst_bo);
    gfx_kernel_free(&k);
    printf("[userptr] MemAvailable after cleanup: %zu MiB\n", bench_mem_avail_mb());
    return rc;
}

static int run_peak_bench(gfx_device_t *dev, const char *elf_path, uint32_t outer_iters) {
    if (outer_iters == 0) outer_iters = 512u;
    const uint32_t gx = 64u, bx = 256u;
    const uint32_t total_threads = gx * bx;
    gfx_bo_t ib_bo, out_bo;
    if (gfx_bo_alloc(dev, 4096, false, &ib_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)total_threads * sizeof(float), false, &out_bo) != 0) {
        return 1;
    }

    const char *syms[3] = { "peak_fma_f32", "peak_dot2_f32_f16", "peak_pk_fma_f16" };
    const double flops_per_op[3] = { 2.0, 4.0, 4.0 };
    int rc = 0;

    for (int i = 0; i < 3; ++i) {
        gfx_kernel_t k;
        if (gfx_kernel_load_elf(dev, elf_path, syms[i], 32, 16, 3, 0, &k) != 0) {
            fprintf(stderr, "[peak] Failed to load %s from %s\n", syms[i], elf_path);
            rc = 1;
            continue;
        }
        uint32_t ud[3] = {
            (uint32_t)(out_bo.gpu_va & 0xFFFFFFFFu),
            (uint32_t)(out_bo.gpu_va >> 32),
            outer_iters
        };
        gfx_bo_t *res[2] = { &k.code_bo, &out_bo };
        double best_ms = 1e9;
        for (int it = 0; it < 3; ++it) {
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k, gx, 1, 1, bx, 1, 1, ud, 3);
            double ms = 0.0;
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 2, &ms) != 0) {
                rc = 2;
                break;
            }
            if (it > 0 && ms < best_ms) best_ms = ms;
        }
        double total_flops = (double)total_threads * 4096.0 * (double)outer_iters * flops_per_op[i];
        double gflops = (best_ms > 0.0 && best_ms < 1e8) ? (total_flops / (best_ms * 1e6)) : 0.0;
        printf("[peak] %-18s (outer=%u): %7.3f ms -> %7.1f GFLOPs/s (%.3f TFLOPS) [PASS]\n",
               syms[i], outer_iters, best_ms, gflops, gflops / 1000.0);
        gfx_kernel_free(&k);
    }

    gfx_bo_free(&out_bo);
    gfx_bo_free(&ib_bo);
    return rc;
}

static void wht128_f64_inplace(double *v, uint32_t D) {
    const double inv_s = 1.0 / sqrt(128.0);
    for (uint32_t b = 0; b < D; b += 128u) {
        double *p = v + b;
        for (uint32_t h = 1u; h < 128u; h <<= 1) {
            for (uint32_t i = 0; i < 128u; i += (h << 1)) {
                for (uint32_t j = 0; j < h; ++j) {
                    double a = p[i + j], c = p[i + j + h];
                    p[i + j]     = a + c;
                    p[i + j + h] = a - c;
                }
            }
        }
        for (uint32_t i = 0; i < 128u; ++i) p[i] *= inv_s;
    }
}

static double decode_exl3_mcg_cw(uint16_t cw) {
    uint32_t x = ((uint32_t)cw * 0xCBAC1FEDu);
    uint32_t m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return (double)f16_to_f32((uint16_t)(m & 0xFFFFu)) + (double)f16_to_f32((uint16_t)(m >> 16));
}

static void dequant_exl3_tile_f64(const uint32_t *u32, uint32_t k_bits, double out_16x16[256]) {
    uint32_t words = 8u * k_bits;
    static const uint32_t dcs[2] = { 8u, 0u };
    static const uint32_t drs[4] = { 9u, 8u, 1u, 0u };
    for (uint32_t t = 0; t < 32u; ++t) {
        uint32_t b1 = (t * 8u + 257u) * k_bits;
        uint32_t b0 = b1 - 16u;
        uint32_t b2 = b1 + 7u * k_bits;
        uint32_t i0 = (b0 >> 5) % words;
        uint32_t i2 = ((b2 - 1u) >> 5) % words;
        uint32_t s2 = (uint32_t)(-(int32_t)b2) & 31u;
        uint64_t comb = ((uint64_t)u32[i0] << 32) | (uint64_t)u32[i2];
        uint32_t m = 0u;
        for (uint32_t di = 0; di < 2u; ++di) {
            for (uint32_t dj = 0; dj < 4u; ++dj) {
                uint16_t cw = (uint16_t)((comb >> (s2 + m * k_bits)) & 0xFFFFu);
                uint32_t r = (t % 4u) * 2u + drs[dj];
                uint32_t c = (t / 4u) + dcs[di];
                out_16x16[r * 16u + c] = decode_exl3_mcg_cw(cw);
                m++;
            }
        }
    }
}

static float fp8_e4m3fn_to_f32_c2(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0u && m == 0u) return s ? -0.0f : 0.0f;
    if (e == 15u && m == 7u) return 0.0f; /* NaN not generated in test */
    float val = (e == 0u) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, (int)e - 7);
    return s ? -val : val;
}

/* Standalone GPU unit test for Commit 1+2+Wave2B Trellis, 8-wave RMSNorm, & Multi-x_slot QKVG kernels */
static int run_trellis_c2_test(gfx_device_t *dev, const char *fused_elf, const char *dec_elf, const char *fp8_elf) {
    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) return 1;
    int rc = 0;

    /* 1. 8-wave rmsnorm_bf16w_h128_f32_m (block=256, lds=128) flags=12 & flags=2, D=2304 & D=512 (D<1024 barrier guard!) */
    {
        gfx_kernel_t k_rmh;
        if (gfx_kernel_load_elf(dev, fused_elf, "rmsnorm_bf16w_h128_f32_m", 36, 40, 12, 128, &k_rmh) != 0) {
            gfx_bo_free(&ib_bo);
            return 1;
        }
        const struct { uint32_t M, D, flags; } cases[3] = {
            { 1u, 2304u, 12u },
            { 8u, 2304u, 12u },
            { 4u,  512u,  2u }, /* D<1024 (4 waves active, 4 idle) + dual FP32/FP16 norm */
        };
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t M = cases[ci].M, D = cases[ci].D, flags = cases[ci].flags;
            gfx_bo_t x_bo, w_bo, suh_bo, yn_bo, yr_bo;
            if (gfx_bo_alloc(dev, (size_t)M * D * sizeof(float), false, &x_bo) != 0 ||
                gfx_bo_alloc(dev, D * sizeof(uint16_t), false, &w_bo) != 0 ||
                gfx_bo_alloc(dev, 2u * D * sizeof(uint16_t), false, &suh_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * D * sizeof(float), false, &yn_bo) != 0 ||
                gfx_bo_alloc(dev, 2u * (size_t)M * D * sizeof(uint16_t), false, &yr_bo) != 0) return 1;
            float *xp = (float *)x_bo.cpu_ptr;
            uint16_t *wp = (uint16_t *)w_bo.cpu_ptr;
            uint16_t *sp = (uint16_t *)suh_bo.cpu_ptr;
            for (uint32_t i = 0; i < M * D; ++i) xp[i] = sinf((float)i * 0.031f) * 1.7f + cosf((float)i * 0.013f);
            for (uint32_t i = 0; i < D; ++i) {
                wp[i]     = f32_to_bf16(0.75f + 0.5f * sinf((float)i * 0.07f));
                sp[i]     = f32_to_f16(((i * 37u + 11u) & 1u) ? 1.0f : -1.0f);
                sp[D + i] = f32_to_f16(((i * 53u + 7u)  & 1u) ? 1.0f : -1.0f);
            }
            uint32_t ud[12] = {
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(w_bo.gpu_va >> 32),
                (uint32_t)(suh_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(suh_bo.gpu_va >> 32),
                (uint32_t)(yn_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(yn_bo.gpu_va >> 32),
                (uint32_t)(yr_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(yr_bo.gpu_va >> 32),
                D, (M << 16) | flags
            };
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_rmh, M, 1, 1, 256, 1, 1, ud, 12);
            gfx_bo_t *res[6] = { &k_rmh.code_bo, &x_bo, &w_bo, &suh_bo, &yn_bo, &yr_bo };
            double ms = 0.0;
            int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 6, &ms);
            const float *yn = (const float *)yn_bo.cpu_ptr;
            const uint16_t *yr_g = (const uint16_t *)yr_bo.cpu_ptr;
            const uint16_t *yr_u = yr_g + (size_t)M * D;
            double max_yn = 0.0, max_g = 0.0, max_u = 0.0;
            double *tmp_g = (double *)malloc(D * sizeof(double));
            double *tmp_u = (double *)malloc(D * sizeof(double));
            for (uint32_t m = 0; m < M; ++m) {
                double ss = 0.0;
                for (uint32_t i = 0; i < D; ++i) { double xv = (double)xp[m * D + i]; ss += xv * xv; }
                double inv = 1.0 / sqrt(ss / (double)D + 1e-6);
                for (uint32_t i = 0; i < D; ++i) {
                    double yv = (double)xp[m * D + i] * inv * (double)bf16_to_f32(wp[i]);
                    double dy = fabs((double)yn[m * D + i] - yv);
                    if (dy > max_yn) max_yn = dy;
                    tmp_g[i] = (flags == 2u) ? yv : (yv * (double)f16_to_f32(sp[i]));
                    tmp_u[i] = yv * (double)f16_to_f32(sp[D + i]);
                }
                if (flags != 2u) {
                    wht128_f64_inplace(tmp_g, D);
                    wht128_f64_inplace(tmp_u, D);
                }
                for (uint32_t i = 0; i < D; ++i) {
                    double dg = fabs((double)f16_to_f32(yr_g[m * D + i]) - tmp_g[i]);
                    if (dg > max_g) max_g = dg;
                    if (flags != 2u) {
                        double du = fabs((double)f16_to_f32(yr_u[m * D + i]) - tmp_u[i]);
                        if (du > max_u) max_u = du;
                    }
                }
            }
            free(tmp_g); free(tmp_u);
            bool ok = (r == 0 && max_yn < 1e-4 && max_g < 5e-3 && max_u < 5e-3);
            printf("[c2:rmsnorm_8wave] M=%u D=%u fl=%u | %.3f ms | err_yn=%.3g err_g=%.3g err_u=%.3g %s\n",
                   M, D, flags, ms, max_yn, max_g, max_u, ok ? "[PASS]" : "[FAIL]");
            if (!ok) rc = 2;
            gfx_bo_free(&yr_bo); gfx_bo_free(&yn_bo); gfx_bo_free(&suh_bo); gfx_bo_free(&w_bo); gfx_bo_free(&x_bo);
        }
        gfx_kernel_free(&k_rmh);
    }

    /* 2. exl3_trellis_gemv_top8_v3 (block=128, 3-slot ring, bit30+bit31 shared FP16 x_rot, K=2 & K=3) */
    {
        gfx_kernel_t k_v3;
        if (gfx_kernel_load_elf(dev, dec_elf, "exl3_trellis_gemv_top8_v3", 40, 32, 12, 0, &k_v3) != 0) return 1;
        k_v3.needs_tgid_y = true;
        const uint32_t ks[2] = { 2u, 3u };
        const uint32_t K = 256u, N = 128u; /* 16 K_tiles, 8 N_tiles (2 WGs x 4 waves) */
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t k_bits = ks[ki];
            uint32_t Kt = K / 16u, Nt = N / 16u;
            size_t tile_bytes = (size_t)k_bits * 32u;
            size_t exp_bytes  = (size_t)Kt * (size_t)Nt * tile_bytes;
            gfx_bo_t w_bo, ptrs_bo, ridx_bo, x_bo, y_bo;
            if (gfx_bo_alloc(dev, 8u * exp_bytes, false, &w_bo) != 0 ||
                gfx_bo_alloc(dev, 8u * sizeof(uint64_t), false, &ptrs_bo) != 0 ||
                gfx_bo_alloc(dev, 8u * sizeof(uint32_t), false, &ridx_bo) != 0 ||
                gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) != 0 ||
                gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &y_bo) != 0) return 1;
            uint32_t *wp = (uint32_t *)w_bo.cpu_ptr;
            uint32_t seed = 0x13579BDFu + k_bits * 97u;
            for (size_t i = 0; i < (8u * exp_bytes) / 4u; ++i) {
                seed = seed * 1664525u + 1013904223u;
                wp[i] = seed;
            }
            uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
            uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
            for (uint32_t s = 0; s < 8u; ++s) {
                pp[s] = w_bo.gpu_va + (uint64_t)s * (uint64_t)exp_bytes;
                ri[s] = (s == 6u) ? 0xFFFFFFFFu : ((s * 3u + 1u) & 7u); /* include sentinel slot 6! */
            }
            uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
            for (uint32_t i = 0; i < K; ++i) xp[i] = f32_to_f16(sinf((float)i * 0.09f) * 0.5f);
            memset(y_bo.cpu_ptr, 0, 8u * N * sizeof(float));

            uint32_t ud[12] = {
                (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(y_bo.gpu_va >> 32),
                Kt, Nt, k_bits | 0xC0000000u /* bit31=FP16 + bit30=shared x_rot */, K /* ignored by bit30! */
            };
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_v3, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud, 12);
            gfx_bo_t *res[6] = { &k_v3.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
            double ms = 0.0;
            int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 6, &ms);
            const float *yp = (const float *)y_bo.cpu_ptr;
            double max_abs = 0.0;
            double tile[256];
            for (uint32_t s = 0; s < 8u; ++s) {
                if (ri[s] == 0xFFFFFFFFu) continue;
                const uint32_t *ew = wp + (size_t)ri[s] * (exp_bytes / 4u);
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    double acc[16] = { 0 };
                    for (uint32_t kt = 0; kt < Kt; ++kt) {
                        const uint32_t *tw = ew + ((size_t)kt * Nt + nt) * (8u * k_bits);
                        dequant_exl3_tile_f64(tw, k_bits, tile);
                        for (uint32_t rk = 0; rk < 16u; ++rk) {
                            double xv = (double)f16_to_f32(xp[kt * 16u + rk]);
                            for (uint32_t cn = 0; cn < 16u; ++cn) acc[cn] += xv * tile[rk * 16u + cn];
                        }
                    }
                    for (uint32_t cn = 0; cn < 16u; ++cn) {
                        double d = fabs((double)yp[s * N + nt * 16u + cn] - acc[cn]);
                        if (d > max_abs) max_abs = d;
                    }
                }
            }
            bool ok = (r == 0 && max_abs < 5e-3);
            printf("[c2:v3_ring_shared] K=%u N=%u k_bits=%u | %.3f ms | max_abs_err=%.4g %s\n",
                   K, N, k_bits, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
            if (!ok) rc = 2;
            gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&ptrs_bo); gfx_bo_free(&w_bo);
        }
        gfx_kernel_free(&k_v3);
    }

    /* 3. exl3_h128_svh_reduce8_m (8-wave block=256, lds=4096, M=4, acc_add=1, sentinel slot) */
    {
        gfx_kernel_t k_red;
        if (gfx_kernel_load_elf(dev, dec_elf, "exl3_h128_svh_reduce8_m", 32, 32, 12, 4096, &k_red) != 0) return 1;
        k_red.needs_tgid_y = true;
        const uint32_t M = 4u, D = 512u;
        gfx_bo_t exp_bo, svh_bo, ptrs_bo, ridx_bo, rw_bo, acc_bo;
        if (gfx_bo_alloc(dev, (size_t)M * 8u * D * sizeof(float), false, &exp_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * D * sizeof(uint16_t), false, &svh_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * sizeof(uint64_t), false, &ptrs_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * 8u * sizeof(uint32_t), false, &ridx_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * 8u * sizeof(float), false, &rw_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * D * sizeof(float), false, &acc_bo) != 0) return 1;
        float *ep = (float *)exp_bo.cpu_ptr;
        uint16_t *sp = (uint16_t *)svh_bo.cpu_ptr;
        uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
        uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
        float *rw = (float *)rw_bo.cpu_ptr;
        float *ap = (float *)acc_bo.cpu_ptr;
        for (uint32_t i = 0; i < M * 8u * D; ++i) ep[i] = sinf((float)i * 0.041f) * 1.2f;
        for (uint32_t e = 0; e < 8u; ++e) {
            pp[e] = svh_bo.gpu_va + (uint64_t)e * D * sizeof(uint16_t);
            for (uint32_t i = 0; i < D; ++i) sp[e * D + i] = f32_to_f16((((e + i) * 29u) & 1u) ? 1.0f : -1.0f);
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t s = 0; s < 8u; ++s) {
                ri[m * 8u + s] = (m == 2u && s == 5u) ? 0xFFFFFFFFu : ((m + s) & 7u);
                rw[m * 8u + s] = 0.05f + 0.03f * (float)s;
            }
            for (uint32_t i = 0; i < D; ++i) ap[m * D + i] = cosf((float)(m * D + i) * 0.02f);
        }
        float *ap_init = (float *)malloc((size_t)M * D * sizeof(float));
        memcpy(ap_init, ap, (size_t)M * D * sizeof(float));

        uint32_t ud[12] = {
            (uint32_t)(exp_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(exp_bo.gpu_va >> 32),
            (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
            (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
            (uint32_t)(rw_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(rw_bo.gpu_va >> 32),
            (uint32_t)(acc_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(acc_bo.gpu_va >> 32),
            D, 1u /* acc_add = 1 */
        };
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        pm4_dispatch_kernel(&ib, &k_red, D / 128u, M, 1, 256, 1, 1, ud, 12);
        gfx_bo_t *res[7] = { &k_red.code_bo, &exp_bo, &svh_bo, &ptrs_bo, &ridx_bo, &rw_bo, &acc_bo };
        double ms = 0.0;
        int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 7, &ms);
        double max_abs = 0.0;
        double *tmp = (double *)malloc(D * sizeof(double));
        for (uint32_t m = 0; m < M; ++m) {
            double ref[512];
            for (uint32_t i = 0; i < D; ++i) ref[i] = (double)ap_init[m * D + i];
            for (uint32_t s = 0; s < 8u; ++s) {
                uint32_t eid = ri[m * 8u + s];
                if (eid == 0xFFFFFFFFu) continue;
                for (uint32_t i = 0; i < D; ++i) tmp[i] = (double)ep[(m * 8u + s) * D + i];
                wht128_f64_inplace(tmp, D);
                for (uint32_t i = 0; i < D; ++i) {
                    ref[i] += (double)rw[m * 8u + s] * tmp[i] * (double)f16_to_f32(sp[eid * D + i]);
                }
            }
            for (uint32_t i = 0; i < D; ++i) {
                double d = fabs((double)ap[m * D + i] - ref[i]);
                if (d > max_abs) max_abs = d;
            }
        }
        free(tmp); free(ap_init);
        bool ok = (r == 0 && max_abs < 1e-4);
        printf("[c2:reduce8_8wave] M=%u D=%u | %.3f ms | max_abs_err=%.4g %s\n",
               M, D, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
        if (!ok) rc = 2;
        gfx_bo_free(&acc_bo); gfx_bo_free(&rw_bo); gfx_bo_free(&ridx_bo);
        gfx_bo_free(&ptrs_bo); gfx_bo_free(&svh_bo); gfx_bo_free(&exp_bo);
        gfx_kernel_free(&k_red);
    }

    /* 4. Multi-x_slot (row_start | (slot<<30)) QKVG fused kernels (4row M=1 & 4desc M=4) */
    {
        const uint32_t K = 256u, Kb = K / 128u;
        const uint32_t d_rows[4]  = { 128u, 128u, 128u, 128u };
        const uint32_t d_slots[4] = { 0u, 1u, 2u, 0u };
        const uint32_t total_rows = 512u;
        const uint32_t Ms[2] = { 1u, 4u };
        for (int ki = 0; ki < 2; ++ki) {
            if (ki == 1 && !fp8_elf) continue;
            uint32_t M = Ms[ki];
            gfx_kernel_t k_qkvg;
            if (ki == 0) {
                if (gfx_kernel_load_elf(dev, fused_elf, "block_fp8_qkvg_fused_4row_m", 32, 48, 7, 1024, &k_qkvg) != 0) return 1;
            } else {
                if (gfx_kernel_load_elf(dev, fp8_elf, "block_fp8_qkvg_4desc_4row_m", 64, 48, 7, 1024, &k_qkvg) != 0) return 1;
            }
            gfx_bo_t desc_bo, x_bo, w_bo, s_bo, y_bo;
            if (gfx_bo_alloc(dev, 4u * 32u, false, &desc_bo) != 0 ||
                gfx_bo_alloc(dev, 3u * (size_t)M * K * sizeof(uint16_t), false, &x_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)total_rows * K, false, &w_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)(total_rows / 128u) * Kb * sizeof(float), false, &s_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * total_rows * sizeof(float), false, &y_bo) != 0) return 1;
            uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
            for (uint32_t sl = 0; sl < 3u; ++sl) {
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t k = 0; k < K; ++k) {
                        float v = sinf((float)(k + m * 17u + sl * 73u) * 0.07f) * (0.4f + 0.3f * (float)sl);
                        xp[(sl * M + m) * K + k] = f32_to_f16(v);
                    }
                }
            }
            uint8_t *wp = (uint8_t *)w_bo.cpu_ptr;
            uint32_t seed = 0x2468ACE1u + (uint32_t)ki * 131u;
            for (uint32_t i = 0; i < total_rows * K; ++i) {
                seed = seed * 1664525u + 1013904223u;
                uint8_t b = (uint8_t)(seed >> 24);
                if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu; /* avoid FP8 NaN */
                wp[i] = b;
            }
            float *sp = (float *)s_bo.cpu_ptr;
            for (uint32_t i = 0; i < (total_rows / 128u) * Kb; ++i) {
                sp[i] = 0.05f + 0.02f * (float)(i & 7u);
            }
            memset(y_bo.cpu_ptr, 0, (size_t)M * total_rows * sizeof(float));
            struct { uint64_t w_va, scale_va, y_va; uint32_t row_start, row_count; } *descs = desc_bo.cpu_ptr;
            uint32_t roff = 0;
            for (uint32_t d = 0; d < 4u; ++d) {
                descs[d].w_va      = w_bo.gpu_va + (uint64_t)roff * K;
                descs[d].scale_va  = s_bo.gpu_va + (uint64_t)(roff / 128u) * Kb * sizeof(float);
                descs[d].y_va      = y_bo.gpu_va + (uint64_t)roff * M * sizeof(float);
                descs[d].row_start = roff | (d_slots[d] << 30);
                descs[d].row_count = d_rows[d];
                roff += d_rows[d];
            }
            uint32_t ud[7] = {
                (uint32_t)(desc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(desc_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
                Kb, total_rows, M
            };
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            if (ki == 0) {
                pm4_dispatch_kernel(&ib, &k_qkvg, (total_rows + 3u) / 4u, 1, 1, 32, 1, 1, ud, 7);
            } else {
                pm4_dispatch_kernel(&ib, &k_qkvg, (total_rows + 15u) / 16u, 1, 1, 128, 1, 1, ud, 7);
            }
            gfx_bo_t *res[6] = { &k_qkvg.code_bo, &desc_bo, &x_bo, &w_bo, &s_bo, &y_bo };
            double ms = 0.0;
            int r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 6, &ms);
            const float *yp = (const float *)y_bo.cpu_ptr;
            double max_abs = 0.0;
            roff = 0;
            for (uint32_t d = 0; d < 4u; ++d) {
                const float *yd = yp + (size_t)roff * M;
                const uint16_t *xs = xp + (size_t)d_slots[d] * M * K;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t lr = 0; lr < d_rows[d]; ++lr) {
                        uint32_t gr = roff + lr;
                        double acc = 0.0;
                        for (uint32_t kb = 0; kb < Kb; ++kb) {
                            double sc = (double)sp[(gr / 128u) * Kb + kb];
                            double bsum = 0.0;
                            for (uint32_t j = 0; j < 128u; ++j) {
                                uint32_t k = kb * 128u + j;
                                bsum += (double)fp8_e4m3fn_to_f32_c2(wp[(size_t)gr * K + k]) * (double)f16_to_f32(xs[m * K + k]);
                            }
                            acc += bsum * sc;
                        }
                        double err = fabs((double)yd[m * d_rows[d] + lr] - acc);
                        if (err > max_abs) max_abs = err;
                    }
                }
                roff += d_rows[d];
            }
            bool ok = (r == 0 && max_abs < 5e-3);
            printf("[c2:qkvg_xslot_%s] M=%u K=%u | %.3f ms | max_abs_err=%.4g %s\n",
                   ki == 0 ? "4row" : "4desc", M, K, ms, max_abs, ok ? "[PASS]" : "[FAIL]");
            if (!ok) rc = 2;
            gfx_bo_free(&y_bo); gfx_bo_free(&s_bo); gfx_bo_free(&w_bo); gfx_bo_free(&x_bo); gfx_bo_free(&desc_bo);
            gfx_kernel_free(&k_qkvg);
        }
    }

    gfx_bo_free(&ib_bo);
    return rc;
}


static double fp8_e4m3fn_to_f64(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0; /* NaN excluded in tests */
    double v = (e == 0u) ? ((double)m * (1.0 / 512.0))
                         : ((1.0 + (double)m / 8.0) * ldexp(1.0, (int)e - 7));
    return s ? -v : v;
}

static uint32_t pu_lcg(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static double pu_mcg_decode_cw(uint16_t cw) {
    uint32_t x = (uint32_t)cw * 0xCBAC1FEDu;
    uint32_t m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return (double)f16_to_f32((uint16_t)(m & 0xFFFFu)) + (double)f16_to_f32((uint16_t)(m >> 16));
}

/* Official ExLlamaV3 exl3_dq.cuh 16x16 tile dequantizer -> out[r*16 + c] (r=k_in_16, c=n_in_16) */
static void pu_dequant_exl3_tile(const uint32_t *u32, uint32_t k_bits, double out[256]) {
    uint32_t words = 8u * k_bits;
    static const int drs[4] = { 9, 8, 1, 0 };
    static const int dcs[2] = { 8, 0 };
    for (uint32_t t = 0; t < 32u; ++t) {
        uint32_t b1 = (t * 8u + 257u) * k_bits;
        uint32_t b0 = b1 - 16u;
        uint32_t b2 = b1 + 7u * k_bits;
        uint32_t i0 = (b0 >> 5) % words;
        uint32_t i2 = ((b2 - 1u) >> 5) % words;
        uint32_t s2 = (0u - b2) & 31u;
        uint64_t comb = ((uint64_t)u32[i0] << 32) | (uint64_t)u32[i2];
        int idx = 0;
        for (int dc_i = 0; dc_i < 2; ++dc_i) {
            for (int dr_i = 0; dr_i < 4; ++dr_i) {
                uint32_t sh = s2 + (uint32_t)idx * k_bits;
                uint16_t cw = (uint16_t)((comb >> sh) & 0xFFFFu);
                int r = (int)((t % 4u) * 2u) + drs[dr_i];
                int c = (int)(t / 4u) + dcs[dc_i];
                out[r * 16 + c] = pu_mcg_decode_cw(cw);
                idx++;
            }
        }
    }
}

static int run_prefill_unit(gfx_device_t *dev, const char *pk16_elf, const char *spec_elf) {
    int rc = 0;
    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 16384, false, &ib_bo) != 0) return 1;

    /* ---- 1. block_fp8_gemm_pk16max (v2: 0-LUT branchless ALU + XOR-swizzle + VMEM pipe) ---- */
    {
        gfx_kernel_t k;
        if (gfx_kernel_load_elf(dev, pk16_elf, "block_fp8_gemm_pk16max", 80, 48, 11, 16384, &k) != 0) {
            fprintf(stderr, "[prefill_unit] Failed to load block_fp8_gemm_pk16max\n");
            gfx_bo_free(&ib_bo);
            return 1;
        }
        struct { uint32_t M, K, N; float sc_lo, sc_hi; const char *tag; } cases[4] = {
            {  64, 2304, 3072, 0.01f,  0.20f, "M64_K2304_N3072" },
            { 128, 2304, 2304, 1e-5f,  5e-5f, "M128_K2304_N2304_tiny_sc" },
            {  70,  256,  192, 0.02f,  0.15f, "M70_K256_N192_oob" },
            { 512, 2304, 3072, 0.01f,  0.20f, "M512_K2304_N3072_warm" }
        };
        uint32_t rng = 0x12345678u;
        for (int c = 0; c < 4; ++c) {
            uint32_t M = cases[c].M, K = cases[c].K, N = cases[c].N;
            uint32_t Kb = K / 128u;
            uint32_t Nb = (N + 127u) / 128u;
            gfx_bo_t w_bo, s_bo, x_bo, y_bo;
            if (gfx_bo_alloc(dev, (size_t)N * K, false, &w_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)Nb * Kb * sizeof(float), false, &s_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * K * sizeof(uint16_t), false, &x_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * N * sizeof(float), false, &y_bo) != 0) {
                rc = 1; break;
            }
            uint8_t *w = (uint8_t *)w_bo.cpu_ptr;
            float *sc = (float *)s_bo.cpu_ptr;
            uint16_t *x = (uint16_t *)x_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)N * K; ++i) {
                uint8_t b = (uint8_t)(pu_lcg(&rng) >> 24);
                if ((b & 0x7Fu) == 0x7Fu) b ^= 1u; /* avoid FP8 NaN */
                w[i] = b;
            }
            for (size_t i = 0; i < (size_t)Nb * Kb; ++i) {
                float u = (float)(pu_lcg(&rng) & 0xFFFFu) / 65535.0f;
                sc[i] = cases[c].sc_lo + u * (cases[c].sc_hi - cases[c].sc_lo);
            }
            for (size_t i = 0; i < (size_t)M * K; ++i) {
                float v = ((float)(int32_t)(pu_lcg(&rng) >> 16) / 32768.0f) - 1.0f;
                x[i] = f32_to_f16(v * 0.5f);
            }
            memset(y_bo.cpu_ptr, 0, (size_t)M * N * sizeof(float));

            uint32_t ud[11] = {
                (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
                (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
                Kb, N, M
            };
            uint32_t gx = ((N + 63u) / 64u) * ((M + 63u) / 64u);
            gfx_bo_t *res[5] = { &k.code_bo, &w_bo, &s_bo, &x_bo, &y_bo };
            double best_ms = 1e9;
            int n_iters = (M >= 512u) ? 8 : 4;
            for (int it = 0; it < n_iters; ++it) {
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k, gx, 1, 1, 128, 1, 1, ud, 11);
                double ms = 0.0;
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms) != 0) { rc = 2; break; }
                if (it >= (n_iters / 2) && ms < best_ms) best_ms = ms;
            }
            /* Float64 CPU reference check (sample up to 256 (m,n) pairs for speed on large shapes, full on small) */
            const float *yg = (const float *)y_bo.cpu_ptr;
            double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
            uint32_t step_m = (M > 16u && K > 512u) ? (M / 8u) : 1u;
            uint32_t step_n = (N > 256u && K > 512u) ? (N / 32u) : 1u;
            for (uint32_t m = 0; m < M; m += step_m) {
                for (uint32_t n = 0; n < N; n += step_n) {
                    double acc = 0.0;
                    uint32_t nb = n / 128u;
                    for (uint32_t kb = 0; kb < Kb; ++kb) {
                        double s_val = (double)sc[nb * Kb + kb];
                        double blk = 0.0;
                        const uint8_t *wr = w + (size_t)n * K + kb * 128u;
                        const uint16_t *xr = x + (size_t)m * K + kb * 128u;
                        for (uint32_t kk = 0; kk < 128u; ++kk) {
                            blk += fp8_e4m3fn_to_f64(wr[kk]) * (double)f16_to_f32(xr[kk]);
                        }
                        acc += blk * s_val;
                    }
                    double d = (double)yg[(size_t)m * N + n] - acc;
                    if (fabs(d) > max_abs) max_abs = fabs(d);
                    sum_err2 += d * d;
                    sum_ref2 += acc * acc;
                }
            }
            double rel_rms = sqrt(sum_err2 / (sum_ref2 + 1e-30));
            double tflops = (2.0 * (double)M * (double)N * (double)K) / (best_ms * 1e9);
            int pass = (rel_rms < 2e-3);
            printf("[prefill_unit] fp8_pk16max %-26s | %6.3f ms (%5.3f TF) | rel_rms=%.3e max_abs=%.3e %s\n",
                   cases[c].tag, best_ms, tflops, rel_rms, max_abs, pass ? "[PASS]" : "[FAIL]");
            if (!pass) rc = 2;
            gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&s_bo); gfx_bo_free(&w_bo);
        }
        gfx_kernel_free(&k);
    }

    /* ---- 2. bf16_gemm_f32_m (uncapped M, 16-tok reuse, 1 dispatch) ---- */
    {
        gfx_kernel_t k;
        if (gfx_kernel_load_elf(dev, spec_elf, "bf16_gemm_f32_m", 40, 32, 12, 0, &k) != 0) {
            fprintf(stderr, "[prefill_unit] Failed to load bf16_gemm_f32_m\n");
            gfx_bo_free(&ib_bo);
            return 1;
        }
        struct { uint32_t M, K, N, bias; const char *tag; } cases[4] = {
            {   1, 2304, 128, 1, "M1_K2304_N128_bias" },
            {   7,  300,  64, 0, "M7_K300_N64_tail" },
            {  16, 2304, 128, 1, "M16_K2304_N128_bias" },
            { 128, 2304, 128, 1, "M128_K2304_N128_bias" }
        };
        uint32_t rng = 0xCAFEBABEu;
        for (int c = 0; c < 4; ++c) {
            uint32_t M = cases[c].M, K = cases[c].K, N = cases[c].N, bias = cases[c].bias;
            gfx_bo_t w_bo, x_bo, b_bo, y_bo;
            if (gfx_bo_alloc(dev, (size_t)N * K * sizeof(uint16_t), false, &w_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * K * sizeof(float), false, &x_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)N * sizeof(float), false, &b_bo) != 0 ||
                gfx_bo_alloc(dev, (size_t)M * N * sizeof(float), false, &y_bo) != 0) {
                rc = 1; break;
            }
            uint16_t *w = (uint16_t *)w_bo.cpu_ptr;
            float *x = (float *)x_bo.cpu_ptr;
            float *b = (float *)b_bo.cpu_ptr;
            for (size_t i = 0; i < (size_t)N * K; ++i)
                w[i] = f32_to_bf16((((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.2f);
            for (size_t i = 0; i < (size_t)M * K; ++i)
                x[i] = (((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.5f;
            for (uint32_t i = 0; i < N; ++i)
                b[i] = (((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.1f;
            memset(y_bo.cpu_ptr, 0, (size_t)M * N * sizeof(float));

            uint32_t ud[12] = {
                (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(b_bo.gpu_va >> 32),
                (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
                K, N, bias, M
            };
            uint32_t gx = N * ((M + 15u) / 16u);
            gfx_bo_t *res[5] = { &k.code_bo, &w_bo, &x_bo, &b_bo, &y_bo };
            double best_ms = 1e9;
            for (int it = 0; it < 4; ++it) {
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k, gx, 1, 1, 32, 1, 1, ud, 12);
                double ms = 0.0;
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms) != 0) { rc = 2; break; }
                if (it > 0 && ms < best_ms) best_ms = ms;
            }
            const float *yg = (const float *)y_bo.cpu_ptr;
            double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = bias ? (double)b[n] : 0.0;
                    const uint16_t *wr = w + (size_t)n * K;
                    const float *xr = x + (size_t)m * K;
                    for (uint32_t kk = 0; kk < K; ++kk) acc += (double)bf16_to_f32(wr[kk]) * (double)xr[kk];
                    double d = (double)yg[(size_t)m * N + n] - acc;
                    if (fabs(d) > max_abs) max_abs = fabs(d);
                    sum_err2 += d * d;
                    sum_ref2 += acc * acc;
                }
            }
            double rel_rms = sqrt(sum_err2 / (sum_ref2 + 1e-30));
            int pass = (rel_rms < 1e-4 && max_abs < 1e-3);
            printf("[prefill_unit] bf16_gemm_m %-26s | %6.3f ms | rel_rms=%.3e max_abs=%.3e %s\n",
                   cases[c].tag, best_ms, rel_rms, max_abs, pass ? "[PASS]" : "[FAIL]");
            if (!pass) rc = 2;
            gfx_bo_free(&y_bo); gfx_bo_free(&b_bo); gfx_bo_free(&x_bo); gfx_bo_free(&w_bo);
        }
        gfx_kernel_free(&k);
    }

    /* ---- 3. moe_group_route_128_m (Wave32 parallel LDS histogram + DPP16 prefix sum) ---- */
    {
        gfx_kernel_t k;
        if (gfx_kernel_load_elf(dev, spec_elf, "moe_group_route_128_m", 32, 32, 6, 1536, &k) != 0) {
            fprintf(stderr, "[prefill_unit] Failed to load moe_group_route_128_m\n");
            gfx_bo_free(&ib_bo);
            return 1;
        }
        for (int mode = 0; mode < 2; ++mode) {
            uint32_t M = (mode == 0) ? 128u : 16u;
            uint32_t total = M * 8u;
            uint32_t max_groups = (mode == 0) ? 192u : 128u;
            gfx_bo_t idx_bo, meta_bo;
            if (gfx_bo_alloc(dev, total * sizeof(uint32_t), false, &idx_bo) != 0 ||
                gfx_bo_alloc(dev, max_groups * 32u * sizeof(uint32_t), false, &meta_bo) != 0) {
                rc = 1; break;
            }
            uint32_t *idx = (uint32_t *)idx_bo.cpu_ptr;
            uint32_t rng = 0xDEADBEEFu + (uint32_t)mode;
            uint32_t expected_valid = 0;
            for (uint32_t ts = 0; ts < total; ++ts) {
                if (mode == 1) {
                    idx[ts] = 42u; /* worst-case 32-lane same-expert atomic collision! */
                    expected_valid++;
                } else if ((ts % 29u) == 0u) {
                    idx[ts] = 0xFFFFFFFFu; /* -1 sentinel */
                } else {
                    /* Skewed distribution: half into hot experts 0..15, half uniform 0..127 */
                    uint32_t r = pu_lcg(&rng);
                    idx[ts] = (r & 1u) ? ((r >> 8) & 15u) : ((r >> 8) & 127u);
                    expected_valid++;
                }
            }
            memset(meta_bo.cpu_ptr, 0xCC, max_groups * 32u * sizeof(uint32_t));

            uint32_t ud[6] = {
                (uint32_t)(idx_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(idx_bo.gpu_va >> 32),
                (uint32_t)(meta_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(meta_bo.gpu_va >> 32),
                M, max_groups
            };
            gfx_bo_t *res[3] = { &k.code_bo, &idx_bo, &meta_bo };
            double ms = 0.0;
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k, 1, 1, 1, 32, 1, 1, ud, 6);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 3, &ms) != 0) { rc = 2; break; }

            const uint32_t *meta = (const uint32_t *)meta_bo.cpu_ptr;
            uint8_t *seen = (uint8_t *)calloc(total, 1);
            int ok = 1;
            uint32_t found = 0, used_grps = 0, zero_started = 0;
            for (uint32_t u = 0; u < max_groups; ++u) {
                uint32_t eid = meta[u * 32u + 0u];
                uint32_t cnt = meta[u * 32u + 1u];
                if (cnt == 0u) { zero_started = 1; continue; }
                if (zero_started || cnt > 16u || eid >= 128u) { ok = 0; break; }
                used_grps++;
                for (uint32_t c = 0; c < cnt; ++c) {
                    uint32_t ts = meta[u * 32u + 4u + c];
                    if (ts >= total || seen[ts] || idx[ts] != eid) { ok = 0; break; }
                    seen[ts] = 1;
                    found++;
                }
                if (!ok) break;
            }
            if (found != expected_valid) ok = 0;
            printf("[prefill_unit] moe_route_128 %-24s | %6.3f ms | valid=%u/%u groups=%u/%u %s\n",
                   (mode == 0) ? "M128_skewed_sentinel" : "M16_all_same_eid42",
                   ms, found, expected_valid, used_grps, max_groups, ok ? "[PASS]" : "[FAIL]");
            if (!ok) rc = 2;
            free(seen);
            gfx_bo_free(&meta_bo); gfx_bo_free(&idx_bo);
        }
        gfx_kernel_free(&k);
    }

    /* ---- 4. Batched message_gate_r64 (M=128, D=2304: 4-step rmsnorm(2)+bf16_gemm+K64+rmsnorm(3)) ---- */
    {
        gfx_kernel_t k_rms, k_bf16;
        if (gfx_kernel_load_elf(dev, spec_elf, "rmsnorm_bf16w_m", 32, 32, 9, 0, &k_rms) != 0 ||
            gfx_kernel_load_elf(dev, spec_elf, "bf16_gemm_f32_m", 40, 32, 12, 0, &k_bf16) != 0) {
            fprintf(stderr, "[prefill_unit] Failed to load rmsnorm/bf16 for batched message_gate\n");
            gfx_bo_free(&ib_bo); return 1;
        }
        const uint32_t M = 128u, D = 2304u, total = M * D;
        gfx_bo_t h_bo, msg_bo, dn_bo, fg_bo, gn_bo, tmp_bo, z_bo;
        if (gfx_bo_alloc(dev, (size_t)total * 4u, false, &h_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)total * 4u, false, &msg_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)64u * 2u * D * 2u, false, &dn_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)D * 64u * 2u, false, &fg_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)D * 64u * 2u, false, &gn_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)total * 8u, false, &tmp_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * 64u * 4u, false, &z_bo) != 0) {
            rc = 1;
        } else {
            uint32_t rng = 0x55AA1234u;
            float *h_orig = (float *)malloc((size_t)total * sizeof(float));
            float *hp = (float *)h_bo.cpu_ptr, *mp = (float *)msg_bo.cpu_ptr;
            uint16_t *dw = (uint16_t *)dn_bo.cpu_ptr, *fw = (uint16_t *)fg_bo.cpu_ptr, *gw = (uint16_t *)gn_bo.cpu_ptr;
            for (uint32_t i = 0; i < total; ++i) {
                hp[i] = h_orig[i] = (((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 1.2f;
                mp[i] = (((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 1.2f;
            }
            for (size_t i = 0; i < (size_t)64u * 2u * D; ++i)
                dw[i] = f32_to_bf16((((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.05f);
            for (size_t i = 0; i < (size_t)D * 64u; ++i) {
                fw[i] = f32_to_bf16((((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.1f);
                gw[i] = f32_to_bf16((((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.1f);
            }
            uint32_t ud_cat[9] = {
                (uint32_t)h_bo.gpu_va, (uint32_t)(h_bo.gpu_va >> 32),
                (uint32_t)msg_bo.gpu_va, (uint32_t)(msg_bo.gpu_va >> 32),
                (uint32_t)tmp_bo.gpu_va, (uint32_t)(tmp_bo.gpu_va >> 32),
                D, 0x358637BDu, 2u
            };
            uint32_t ud_dn[12] = {
                (uint32_t)dn_bo.gpu_va, (uint32_t)(dn_bo.gpu_va >> 32),
                (uint32_t)tmp_bo.gpu_va, (uint32_t)(tmp_bo.gpu_va >> 32),
                0u, 0u,
                (uint32_t)z_bo.gpu_va, (uint32_t)(z_bo.gpu_va >> 32),
                2u * D, 64u, 0u, M
            };
            uint32_t ud_fg[12] = {
                (uint32_t)fg_bo.gpu_va, (uint32_t)(fg_bo.gpu_va >> 32),
                (uint32_t)z_bo.gpu_va, (uint32_t)(z_bo.gpu_va >> 32),
                0u, 0u,
                (uint32_t)tmp_bo.gpu_va, (uint32_t)(tmp_bo.gpu_va >> 32),
                64u, D, 0u, M
            };
            uint64_t g_dst = tmp_bo.gpu_va + (uint64_t)total * 4ull;
            uint32_t ud_gn[12] = {
                (uint32_t)gn_bo.gpu_va, (uint32_t)(gn_bo.gpu_va >> 32),
                (uint32_t)z_bo.gpu_va, (uint32_t)(z_bo.gpu_va >> 32),
                0u, 0u,
                (uint32_t)g_dst, (uint32_t)(g_dst >> 32),
                64u, D, 0u, M
            };
            uint32_t ud_gt[9] = {
                (uint32_t)h_bo.gpu_va, (uint32_t)(h_bo.gpu_va >> 32),
                (uint32_t)msg_bo.gpu_va, (uint32_t)(msg_bo.gpu_va >> 32),
                (uint32_t)tmp_bo.gpu_va, (uint32_t)(tmp_bo.gpu_va >> 32),
                total, 0u, 3u
            };
            gfx_bo_t *res[9] = { &k_rms.code_bo, &k_bf16.code_bo, &h_bo, &msg_bo, &dn_bo, &fg_bo, &gn_bo, &tmp_bo, &z_bo };
            uint32_t n_mc = (M + 15u) / 16u;
            double best_ms = 1e9;
            for (int it = 0; it < 3; ++it) {
                memcpy(hp, h_orig, (size_t)total * sizeof(float));
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_rms,  M, 1, 1, 32, 1, 1, ud_cat, 9);
                pm4_dispatch_kernel(&ib, &k_bf16, 64u * n_mc, 1, 1, 32, 1, 1, ud_dn, 12);
                pm4_dispatch_kernel_nobarrier(&ib, &k_bf16, D * n_mc, 1, 1, 32, 1, 1, ud_fg, 12);
                pm4_dispatch_kernel(&ib, &k_bf16, D * n_mc, 1, 1, 32, 1, 1, ud_gn, 12);
                pm4_dispatch_kernel(&ib, &k_rms,  (total + 127u) / 128u, 1, 1, 32, 1, 1, ud_gt, 9);
                double ms_it = 0.0;
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 9, &ms_it) != 0) { rc = 2; break; }
                if (it > 0 && ms_it < best_ms) best_ms = ms_it;
            }
            double ms = best_ms;

            /* Exact float64 verification over 8 sampled tokens */
            double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
            for (uint32_t m = 0; m < M; m += 16u) {
                double sh2 = 0.0, sm2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double hv = h_orig[m * D + d], mv = mp[m * D + d];
                    sh2 += hv * hv; sm2 += mv * mv;
                }
                double irh = 1.0 / sqrt(sh2 / (double)D + 1e-6);
                double irm = 1.0 / sqrt(sm2 / (double)D + 1e-6);
                double zref[64];
                for (uint32_t r = 0; r < 64u; ++r) {
                    double a = 0.0;
                    const uint16_t *dr = dw + (size_t)r * 2u * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        a += (double)bf16_to_f32(dr[d]) * (h_orig[m * D + d] * irh)
                           + (double)bf16_to_f32(dr[D + d]) * (mp[m * D + d] * irm);
                    }
                    zref[r] = a;
                }
                for (uint32_t d = 0; d < D; d += 17u) {
                    double fv = 0.0, gv = 0.0;
                    const uint16_t *fr = fw + (size_t)d * 64u, *gr = gw + (size_t)d * 64u;
                    for (uint32_t r = 0; r < 64u; ++r) {
                        fv += (double)bf16_to_f32(fr[r]) * zref[r];
                        gv += (double)bf16_to_f32(gr[r]) * zref[r];
                    }
                    double ref_o = (1.0 - tanh(fv)) * (double)h_orig[m * D + d] + tanh(gv) * (double)mp[m * D + d];
                    double diff = (double)hp[m * D + d] - ref_o;
                    if (fabs(diff) > max_abs) max_abs = fabs(diff);
                    sum_err2 += diff * diff;
                    sum_ref2 += ref_o * ref_o;
                }
            }
            double rel_rms = sqrt(sum_err2 / (sum_ref2 + 1e-30));
            int pass = (rel_rms < 5e-4 && max_abs < 2e-3);
            printf("[prefill_unit] msg_gate_r64_batched M128_D2304 | %6.3f ms | rel_rms=%.3e max_abs=%.3e %s\n",
                   ms, rel_rms, max_abs, pass ? "[PASS]" : "[FAIL]");
            if (!pass) rc = 2;
            free(h_orig);
            gfx_bo_free(&z_bo); gfx_bo_free(&tmp_bo); gfx_bo_free(&gn_bo); gfx_bo_free(&fg_bo);
            gfx_bo_free(&dn_bo); gfx_bo_free(&msg_bo); gfx_bo_free(&h_bo);
        }
        gfx_kernel_free(&k_bf16); gfx_kernel_free(&k_rms);
    }

    /* ---- 5. EXL3 Grouped-MoE Suite: grouped_m v2 + hybrid route + grouped16_m v2 + grouped_pk16 ---- */
    {
        gfx_kernel_t k_r128, k_g8, k_g16, k_pk;
        if (gfx_kernel_load_elf(dev, spec_elf, "moe_group_route_128_m",         32, 32,  6,  1536, &k_r128) != 0 ||
            gfx_kernel_load_elf(dev, spec_elf, "exl3_trellis_gemm_grouped_m",   56, 48, 11,     0, &k_g8)   != 0 ||
            gfx_kernel_load_elf(dev, spec_elf, "exl3_trellis_gemm_grouped16_m", 96, 64, 11,     0, &k_g16)  != 0 ||
            gfx_kernel_load_elf(dev, pk16_elf, "exl3_trellis_gemm_top8_pk16max",80, 48, 13, 16384, &k_pk)   != 0) {
            fprintf(stderr, "[prefill_unit] Failed to load Commit 2 EXL3 MoE kernels\n");
            gfx_bo_free(&ib_bo); return 1;
        }
        k_g8.needs_tgid_y = true;
        k_g16.needs_tgid_y = true;
        k_pk.needs_tgid_y = true;

        /* Test K_tiles=6 (96, even & mult of 3), N_tiles=8 (128, mult of 4), 128 experts sharing 8 unique weights */
        const uint32_t K_tiles = 6u, N_tiles = 8u, K_dim = K_tiles * 16u, N_dim = N_tiles * 16u;
        const uint32_t M = 128u, total_ts = M * 8u;
        for (uint32_t k_bits = 2u; k_bits <= 3u; ++k_bits) {
            for (uint32_t dense = 0u; dense <= 1u; ++dense) {
                uint32_t tile_u32 = 8u * k_bits;
                size_t exp_bytes = (size_t)K_tiles * N_tiles * tile_u32 * 4u;
                gfx_bo_t w_bo, eptr_bo, ridx_bo, meta_bo, x_bo, y_bo, g8meta_bo;
                if (gfx_bo_alloc(dev, 8u * exp_bytes, false, &w_bo) != 0 ||
                    gfx_bo_alloc(dev, 128u * sizeof(uint64_t), false, &eptr_bo) != 0 ||
                    gfx_bo_alloc(dev, total_ts * sizeof(uint32_t), false, &ridx_bo) != 0 ||
                    gfx_bo_alloc(dev, 65536u, false, &meta_bo) != 0 ||
                    gfx_bo_alloc(dev, (size_t)total_ts * K_dim * sizeof(uint16_t), false, &x_bo) != 0 ||
                    gfx_bo_alloc(dev, (size_t)total_ts * N_dim * sizeof(float), false, &y_bo) != 0 ||
                    gfx_bo_alloc(dev, 16u * 64u, false, &g8meta_bo) != 0) {
                    rc = 1; break;
                }
                uint32_t rng = 0x99887766u + k_bits * 13u + dense * 97u;
                uint32_t *wu32 = (uint32_t *)w_bo.cpu_ptr;
                for (size_t i = 0; i < (8u * exp_bytes) / 4u; ++i) wu32[i] = pu_lcg(&rng);
                uint64_t *eptrs = (uint64_t *)eptr_bo.cpu_ptr;
                for (uint32_t e = 0; e < 128u; ++e) eptrs[e] = w_bo.gpu_va + (uint64_t)(e & 7u) * exp_bytes;

                /* Pre-dequantize all 8 unique experts into float64 [8, K_dim, N_dim] */
                double *W_ref = (double *)calloc((size_t)8u * K_dim * N_dim, sizeof(double));
                for (uint32_t e = 0; e < 8u; ++e) {
                    for (uint32_t kt = 0; kt < K_tiles; ++kt) {
                        for (uint32_t nt = 0; nt < N_tiles; ++nt) {
                            double tile[256];
                            const uint32_t *tp = wu32 + ((size_t)e * K_tiles * N_tiles + kt * N_tiles + nt) * tile_u32;
                            pu_dequant_exl3_tile(tp, k_bits, tile);
                            for (uint32_t r = 0; r < 16u; ++r)
                                for (uint32_t c = 0; c < 16u; ++c)
                                    W_ref[((size_t)e * K_dim + kt * 16u + r) * N_dim + nt * 16u + c] = tile[r * 16u + c];
                        }
                    }
                }
                uint16_t *xh = (uint16_t *)x_bo.cpu_ptr;
                for (size_t i = 0; i < (size_t)total_ts * K_dim; ++i)
                    xh[i] = f32_to_f16((((float)(pu_lcg(&rng) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.5f);

                /* Build skewed router_idx[1024]: eid 0 gets 50 (>32), eid 1 gets 25 (17..32), eid 2 gets 15 (b16),
                 * eid 3 gets 7 (b8), eid 4 gets 3 (b4), rest spread across 5..127 + sentinels! */
                uint32_t *ridx = (uint32_t *)ridx_bo.cpu_ptr;
                for (uint32_t ts = 0; ts < total_ts; ++ts) {
                    if (ts < 50u)       ridx[ts] = 0u;
                    else if (ts < 75u)  ridx[ts] = 1u;
                    else if (ts < 90u)  ridx[ts] = 2u;
                    else if (ts < 97u)  ridx[ts] = 3u;
                    else if (ts < 100u) ridx[ts] = 4u;
                    else if (ts == 101u || ts == 513u) ridx[ts] = 0xFFFFFFFFu;
                    else                ridx[ts] = 5u + (ts % 123u);
                }
                memset(meta_bo.cpu_ptr, 0xCC, 65536u);
                memset(y_bo.cpu_ptr, 0, (size_t)total_ts * N_dim * sizeof(float));

                uint32_t kb_flag = k_bits | 0x80000000u | (dense ? 0x40000000u : 0u);
                uint32_t ud_rt[6] = {
                    (uint32_t)ridx_bo.gpu_va, (uint32_t)(ridx_bo.gpu_va >> 32),
                    (uint32_t)meta_bo.gpu_va, (uint32_t)(meta_bo.gpu_va >> 32),
                    M, 64u | 0x80000000u
                };
                uint32_t ud_g16[11] = {
                    (uint32_t)eptr_bo.gpu_va, (uint32_t)(eptr_bo.gpu_va >> 32),
                    (uint32_t)meta_bo.gpu_va, (uint32_t)(meta_bo.gpu_va >> 32),
                    (uint32_t)x_bo.gpu_va,    (uint32_t)(x_bo.gpu_va >> 32),
                    (uint32_t)y_bo.gpu_va,    (uint32_t)(y_bo.gpu_va >> 32),
                    K_tiles, N_tiles, kb_flag
                };
                uint64_t big_va = meta_bo.gpu_va + 16384ull;
                uint32_t ud_pk[13] = {
                    (uint32_t)eptr_bo.gpu_va, (uint32_t)(eptr_bo.gpu_va >> 32),
                    (uint32_t)big_va,         (uint32_t)(big_va >> 32),
                    (uint32_t)x_bo.gpu_va,    (uint32_t)(x_bo.gpu_va >> 32),
                    (uint32_t)y_bo.gpu_va,    (uint32_t)(y_bo.gpu_va >> 32),
                    K_tiles, N_tiles, kb_flag | 0x20000000u, 0u, 64u
                };
                gfx_bo_t *res[9] = { &k_r128.code_bo, &k_g16.code_bo, &k_pk.code_bo, &w_bo, &eptr_bo, &ridx_bo, &meta_bo, &x_bo, &y_bo };
                double ms = 0.0;
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_r128, 1, 1, 1, 32, 1, 1, ud_rt, 6);
                pm4_dispatch_kernel_nobarrier(&ib, &k_g16, N_tiles / 4u, 128u, 1, 128, 1, 1, ud_g16, 11);
                pm4_dispatch_kernel(&ib, &k_pk, N_tiles / 4u, 64u, 1, 128, 1, 1, ud_pk, 13);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 9, &ms) != 0) rc = 2;

                const float *yg = (const float *)y_bo.cpu_ptr;
                double sum_err2 = 0.0, sum_ref2 = 0.0, max_abs = 0.0;
                for (uint32_t ts = 0; ts < total_ts; ++ts) {
                    if (ridx[ts] == 0xFFFFFFFFu) continue;
                    uint32_t e = ridx[ts] & 7u;
                    uint32_t x_row = dense ? (ts >> 3) : ts;
                    const uint16_t *xr = xh + (size_t)x_row * K_dim;
                    for (uint32_t n = 0; n < N_dim; ++n) {
                        double acc = 0.0;
                        for (uint32_t kk = 0; kk < K_dim; ++kk)
                            acc += (double)f16_to_f32(xr[kk]) * W_ref[((size_t)e * K_dim + kk) * N_dim + n];
                        double d = (double)yg[(size_t)ts * N_dim + n] - acc;
                        if (fabs(d) > max_abs) max_abs = fabs(d);
                        sum_err2 += d * d;
                        sum_ref2 += acc * acc;
                    }
                }
                double rel_rms = sqrt(sum_err2 / (sum_ref2 + 1e-30));
                int pass = (rel_rms < 1e-3 && max_abs < 2e-2);
                printf("[prefill_unit] hybrid_moe_k%u_dense%u (g16+pk16) | %6.3f ms | rel_rms=%.3e max_abs=%.3e %s\n",
                       k_bits, dense, ms, rel_rms, max_abs, pass ? "[PASS]" : "[FAIL]");
                if (!pass) rc = 2;

                /* Also test exl3_trellis_gemm_grouped_m v2 (block=128) across counts 1, 2, 4, 7! */
                memset(g8meta_bo.cpu_ptr, 0, 16u * 64u);
                uint32_t *gm = (uint32_t *)g8meta_bo.cpu_ptr;
                uint32_t g_cnts[4] = { 1u, 2u, 4u, 7u };
                uint32_t ts_cur = 0u;
                for (uint32_t u = 0; u < 4u; ++u) {
                    gm[u * 16u + 0u] = u;          /* eid */
                    gm[u * 16u + 1u] = g_cnts[u];  /* count */
                    for (uint32_t c = 0; c < g_cnts[u]; ++c) gm[u * 16u + 4u + c] = ts_cur++;
                }
                memset(y_bo.cpu_ptr, 0, (size_t)ts_cur * N_dim * sizeof(float));
                uint32_t ud_g8[11] = {
                    (uint32_t)eptr_bo.gpu_va,   (uint32_t)(eptr_bo.gpu_va >> 32),
                    (uint32_t)g8meta_bo.gpu_va, (uint32_t)(g8meta_bo.gpu_va >> 32),
                    (uint32_t)x_bo.gpu_va,      (uint32_t)(x_bo.gpu_va >> 32),
                    (uint32_t)y_bo.gpu_va,      (uint32_t)(y_bo.gpu_va >> 32),
                    K_tiles, N_tiles, kb_flag
                };
                gfx_bo_t *res8[6] = { &k_g8.code_bo, &w_bo, &eptr_bo, &g8meta_bo, &x_bo, &y_bo };
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_g8, N_tiles / 4u, 8u, 1, 128, 1, 1, ud_g8, 11);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res8, 6, &ms) != 0) rc = 2;

                sum_err2 = 0.0; sum_ref2 = 0.0; max_abs = 0.0;
                ts_cur = 0u;
                for (uint32_t u = 0; u < 4u; ++u) {
                    for (uint32_t c = 0; c < g_cnts[u]; ++c) {
                        uint32_t ts = ts_cur++;
                        uint32_t x_row = dense ? (ts >> 3) : ts;
                        const uint16_t *xr = xh + (size_t)x_row * K_dim;
                        for (uint32_t n = 0; n < N_dim; ++n) {
                            double acc = 0.0;
                            for (uint32_t kk = 0; kk < K_dim; ++kk)
                                acc += (double)f16_to_f32(xr[kk]) * W_ref[((size_t)u * K_dim + kk) * N_dim + n];
                            double d = (double)yg[(size_t)ts * N_dim + n] - acc;
                            if (fabs(d) > max_abs) max_abs = fabs(d);
                            sum_err2 += d * d;
                            sum_ref2 += acc * acc;
                        }
                    }
                }
                rel_rms = sqrt(sum_err2 / (sum_ref2 + 1e-30));
                pass = (rel_rms < 1e-3 && max_abs < 2e-2);
                printf("[prefill_unit] grouped_v2_k%u_dense%u (c=1,2,4,7) | %6.3f ms | rel_rms=%.3e max_abs=%.3e %s\n",
                       k_bits, dense, ms, rel_rms, max_abs, pass ? "[PASS]" : "[FAIL]");
                if (!pass) rc = 2;

                free(W_ref);
                gfx_bo_free(&g8meta_bo); gfx_bo_free(&y_bo); gfx_bo_free(&x_bo);
                gfx_bo_free(&meta_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&eptr_bo); gfx_bo_free(&w_bo);
            }
        }
        /* M=512 hybrid 16/64 router stress test (4096 slots, max_big=256 -> avg 32 tok/expert!) */
        {
            const uint32_t M512 = 512u, tot512 = M512 * 8u, max_big = 256u;
            gfx_bo_t ridx512_bo, meta512_bo;
            if (gfx_bo_alloc(dev, tot512 * sizeof(uint32_t), false, &ridx512_bo) == 0 &&
                gfx_bo_alloc(dev, 16384u + max_big * 512u, false, &meta512_bo) == 0) {
                uint32_t *ridx = (uint32_t *)ridx512_bo.cpu_ptr;
                uint32_t rng = 0x51205120u, exp_valid = 0;
                for (uint32_t ts = 0; ts < tot512; ++ts) {
                    if ((ts % 251u) == 0u) { ridx[ts] = 0xFFFFFFFFu; continue; }
                    uint32_t r = pu_lcg(&rng);
                    /* Skewed: 30% hot (0..15, ~80 tok/exp -> 2 chunks!), 70% spread across 16..127 (~25 tok/exp) */
                    ridx[ts] = ((r % 10u) < 3u) ? ((r >> 8) & 15u) : (16u + ((r >> 8) % 112u));
                    exp_valid++;
                }
                memset(meta512_bo.cpu_ptr, 0xCC, 16384u + max_big * 512u);
                uint32_t ud_rt[6] = {
                    (uint32_t)ridx512_bo.gpu_va, (uint32_t)(ridx512_bo.gpu_va >> 32),
                    (uint32_t)meta512_bo.gpu_va, (uint32_t)(meta512_bo.gpu_va >> 32),
                    M512, max_big | 0x80000000u
                };
                gfx_bo_t *res[3] = { &k_r128.code_bo, &ridx512_bo, &meta512_bo };
                double ms = 0.0;
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_r128, 1, 1, 1, 32, 1, 1, ud_rt, 6);
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 3, &ms) != 0) rc = 2;

                const uint32_t *sm = (const uint32_t *)meta512_bo.cpu_ptr;
                const uint32_t *bg = (const uint32_t *)((const uint8_t *)meta512_bo.cpu_ptr + 16384u);
                uint8_t *seen = (uint8_t *)calloc(tot512, 1);
                int ok = 1;
                uint32_t found = 0, n_sm = 0, n_bg = 0, z = 0;
                for (uint32_t u = 0; u < 128u; ++u) {
                    uint32_t eid = sm[u * 32u + 0u], cnt = sm[u * 32u + 1u];
                    if (cnt == 0u) { z = 1; continue; }
                    if (z || cnt > 16u || eid >= 128u) { ok = 0; break; }
                    n_sm++;
                    for (uint32_t c = 0; c < cnt; ++c) {
                        uint32_t ts = sm[u * 32u + 4u + c];
                        if (ts >= tot512 || seen[ts] || ridx[ts] != eid) { ok = 0; break; }
                        seen[ts] = 1; found++;
                    }
                    if (!ok) break;
                }
                z = 0;
                for (uint32_t u = 0; u < max_big && ok; ++u) {
                    uint32_t eid = bg[u * 128u + 0u], cnt = bg[u * 128u + 1u];
                    if (cnt == 0u) { z = 1; continue; }
                    if (z || cnt > 64u || eid >= 128u) { ok = 0; break; }
                    n_bg++;
                    for (uint32_t c = 0; c < cnt; ++c) {
                        uint32_t ts = bg[u * 128u + 4u + c];
                        if (ts >= tot512 || seen[ts] || ridx[ts] != eid) { ok = 0; break; }
                        seen[ts] = 1; found++;
                    }
                }
                if (found != exp_valid) ok = 0;
                printf("[prefill_unit] moe_route_512_hybrid (4096 ts)  | %6.3f ms | valid=%u/%u sm=%u bg=%u %s\n",
                       ms, found, exp_valid, n_sm, n_bg, ok ? "[PASS]" : "[FAIL]");
                if (!ok) rc = 2;
                free(seen);
                gfx_bo_free(&meta512_bo); gfx_bo_free(&ridx512_bo);
            }
        }
        gfx_kernel_free(&k_pk); gfx_kernel_free(&k_g16); gfx_kernel_free(&k_g8); gfx_kernel_free(&k_r128);
    }

    gfx_bo_free(&ib_bo);
    return rc;
}





static float decode_fp8_e4m3_cpu(uint8_t b) {
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 7u;
    float v = (e == 0u) ? ((float)m * (1.0f / 512.0f)) : ((1.0f + (float)m / 8.0f) * ldexpf(1.0f, (int)e - 7));
    return s ? -v : v;
}

static float fp16_to_f32_cpu(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            float v = ldexpf((float)m, -24);
            return s ? -v : v;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static int run_attn_rel_test(gfx_device_t *dev, const char *aux_elf) {
    gfx_kernel_t k_prefill, k_tsk, k_merge;
    if (gfx_kernel_load_elf(dev, aux_elf, "flash_attn_swa_gqa_rel_3q_prefill",     64, 48, 16, 7680, &k_prefill) != 0 ||
        gfx_kernel_load_elf(dev, aux_elf, "flash_attn_swa_gqa_rel_3q_tree_splitk", 40, 80, 16, 5632, &k_tsk) != 0 ||
        gfx_kernel_load_elf(dev, aux_elf, "flash_attn_rel_merge_splitk",           24, 32, 11,    0, &k_merge) != 0) {
        return 1;
    }
    k_prefill.needs_tgid_y = true;
    k_tsk.needs_tgid_y     = true;

    const uint32_t H = 24u, KVH = 8u, D = 128u, MAX_M = 16u, MAX_SEQ = 1152u, S_SPLITS = 8u;
    gfx_bo_t q_bo, k_bo, v_bo, sc_bo, rb_bo, sink_bo, gate_bo, out_bo, pout_bo, pml_bo, mask_bo, depth_bo, ex_bo, ib_bo;
    if (gfx_bo_alloc(dev, (size_t)MAX_M * H * D * 4u, false, &q_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)KVH * MAX_SEQ * D, false, &k_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)KVH * MAX_SEQ * D, false, &v_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)KVH * MAX_SEQ * 8u, false, &sc_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * 1024u * 4u, false, &rb_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * 4u, false, &sink_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * D * 4u, false, &gate_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * D * 2u, false, &out_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * S_SPLITS * D * 4u, false, &pout_bo) != 0 ||
        gfx_bo_alloc(dev, (size_t)MAX_M * H * S_SPLITS * 8u, false, &pml_bo) != 0 ||
        gfx_bo_alloc(dev, 64u, false, &mask_bo) != 0 ||
        gfx_bo_alloc(dev, 64u, false, &depth_bo) != 0 ||
        gfx_bo_alloc(dev, 256u, false, &ex_bo) != 0 ||
        gfx_bo_alloc(dev, 4096u, false, &ib_bo) != 0) {
        return 1;
    }

    /* Deterministic pseudo-random inputs */
    uint32_t rng = 0x12345678u;
    #define NEXT_F() ((float)((int32_t)((rng = rng * 1664525u + 1013904223u) >> 16) - 32768) / 32768.0f)
    float *q_cpu    = (float *)q_bo.cpu_ptr;
    uint8_t *k_cpu  = (uint8_t *)k_bo.cpu_ptr;
    uint8_t *v_cpu  = (uint8_t *)v_bo.cpu_ptr;
    float *sc_cpu   = (float *)sc_bo.cpu_ptr;
    float *rb_cpu   = (float *)rb_bo.cpu_ptr;
    float *sink_cpu = (float *)sink_bo.cpu_ptr;
    float *gate_cpu = (float *)gate_bo.cpu_ptr;
    for (size_t i = 0; i < (size_t)MAX_M * H * D; ++i) {
        q_cpu[i]    = NEXT_F() * 1.5f;
        gate_cpu[i] = NEXT_F() * 2.0f;
    }
    for (size_t i = 0; i < (size_t)KVH * MAX_SEQ * D; ++i) {
        uint8_t bk = (uint8_t)((rng = rng * 1664525u + 1013904223u) >> 24);
        uint8_t bv = (uint8_t)((rng = rng * 1664525u + 1013904223u) >> 24);
        if ((bk & 0x7Fu) == 0x7Fu) bk &= 0xFEu; /* avoid NaN */
        if ((bv & 0x7Fu) == 0x7Fu) bv &= 0xFEu;
        k_cpu[i] = bk;
        v_cpu[i] = bv;
    }
    for (size_t i = 0; i < (size_t)KVH * MAX_SEQ * 2u; ++i) {
        /* Realistic FP8 KV scales: max_abs / 448.0 (~0.001..0.005 for |K|,|V| <= 2.2) */
        sc_cpu[i] = 0.001f + fabsf(NEXT_F()) * 0.004f;
    }
    for (size_t i = 0; i < (size_t)MAX_M * H * 1024u; ++i) {
        rb_cpu[i] = NEXT_F() * 0.5f;
    }
    for (size_t i = 0; i < (size_t)MAX_M * H; ++i) {
        sink_cpu[i] = NEXT_F() * 1.5f;
    }
    #undef NEXT_F

    /* Branching 13-node tree: root(0), branch A(1->2->3->4), branch B(5->6->7->8), branch C(9->10->11->12) */
    uint16_t masks[16]  = { 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x0021, 0x0061, 0x00E1, 0x01E1, 0x0201, 0x0601, 0x0E01, 0x1E01, 0, 0, 0 };
    uint16_t depths[16] = { 0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 0, 0, 0 };
    memcpy(mask_bo.cpu_ptr, masks, sizeof(masks));
    memcpy(depth_bo.cpu_ptr, depths, sizeof(depths));

    struct { const char *name; int is_tree; uint32_t M, seq_len, window, kv_cap; } cases[6] = {
        { "prefill_swa_wrap_M13",    0, 13u,  150u, 64u,   64u },
        { "prefill_full_M16",        0, 16u,  150u,  0u,  256u },
        { "prefill_full_rb1024_M13", 0, 13u, 1100u,  0u, 1152u },
        { "prefill_short_M13",       0, 13u,   15u, 64u,   64u },
        { "tree_splitk_swa_wrap_M13",1, 13u,  150u, 64u,   64u },
        { "tree_splitk_full_M13",    1, 13u,  150u,  0u,  256u },
    };

    int rc = 0;
    for (int ci = 0; ci < 6; ++ci) {
        uint32_t M = cases[ci].M, seq_len = cases[ci].seq_len, win = cases[ci].window, cap = cases[ci].kv_cap;
        uint32_t *ex = (uint32_t *)ex_bo.cpu_ptr;
        memset(ex, 0, 64u);
        ex[0] = (uint32_t)(sink_bo.gpu_va & 0xFFFFFFFFu);
        ex[1] = (uint32_t)(sink_bo.gpu_va >> 32);
        ex[2] = seq_len;
        ex[3] = win;
        ex[4] = cap;
        ex[5] = M | 0x80000000u; /* FP16 output */
        if (cases[ci].is_tree) {
            ex[6]  = (uint32_t)(mask_bo.gpu_va & 0xFFFFFFFFu);
            ex[7]  = (uint32_t)(mask_bo.gpu_va >> 32);
            ex[8]  = (uint32_t)(depth_bo.gpu_va & 0xFFFFFFFFu);
            ex[9]  = (uint32_t)(depth_bo.gpu_va >> 32);
            ex[10] = S_SPLITS;
        }
        memset(out_bo.cpu_ptr, 0, out_bo.size);

        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
        double ms = 0.0;
        if (!cases[ci].is_tree) {
            uint32_t ud[16] = {
                (uint32_t)(q_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(q_bo.gpu_va >> 32),
                (uint32_t)(k_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(k_bo.gpu_va >> 32),
                (uint32_t)(v_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(v_bo.gpu_va >> 32),
                (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(sc_bo.gpu_va >> 32),
                (uint32_t)(rb_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(rb_bo.gpu_va >> 32),
                (uint32_t)(gate_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(gate_bo.gpu_va >> 32),
                (uint32_t)(out_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(out_bo.gpu_va >> 32),
                (uint32_t)(ex_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ex_bo.gpu_va >> 32)
            };
            pm4_dispatch_kernel(&ib, &k_prefill, KVH, (M + 7u) / 8u, 1, 192, 1, 1, ud, 16);
            gfx_bo_t *res[] = { &k_prefill.code_bo, &q_bo, &k_bo, &v_bo, &sc_bo, &rb_bo, &sink_bo, &gate_bo, &out_bo, &ex_bo };
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 10, &ms) != 0) { rc = 1; break; }
        } else {
            uint32_t ud[16] = {
                (uint32_t)(q_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(q_bo.gpu_va >> 32),
                (uint32_t)(k_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(k_bo.gpu_va >> 32),
                (uint32_t)(v_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(v_bo.gpu_va >> 32),
                (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(sc_bo.gpu_va >> 32),
                (uint32_t)(rb_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(rb_bo.gpu_va >> 32),
                (uint32_t)(pout_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(pout_bo.gpu_va >> 32),
                (uint32_t)(pml_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(pml_bo.gpu_va >> 32),
                (uint32_t)(ex_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ex_bo.gpu_va >> 32)
            };
            pm4_dispatch_kernel(&ib, &k_tsk, KVH, S_SPLITS, (M + 7u) / 8u, 256, 1, 1, ud, 16);
            uint32_t ud_mg[11] = {
                (uint32_t)(pout_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(pout_bo.gpu_va >> 32),
                (uint32_t)(pml_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(pml_bo.gpu_va >> 32),
                (uint32_t)(sink_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(sink_bo.gpu_va >> 32),
                (uint32_t)(gate_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(gate_bo.gpu_va >> 32),
                (uint32_t)(out_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(out_bo.gpu_va >> 32),
                S_SPLITS | (M << 16) | 0x80000000u
            };
            pm4_dispatch_kernel(&ib, &k_merge, H, M, 1, 32, 1, 1, ud_mg, 11);
            gfx_bo_t *res[] = { &k_tsk.code_bo, &k_merge.code_bo, &q_bo, &k_bo, &v_bo, &sc_bo, &rb_bo, &sink_bo, &gate_bo, &out_bo, &pout_bo, &pml_bo, &mask_bo, &depth_bo, &ex_bo };
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 15, &ms) != 0) { rc = 1; break; }
        }

        /* Exact FP64 CPU reference */
        const uint16_t *out16 = (const uint16_t *)out_bo.cpu_ptr;
        double max_err = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        size_t n_tot = (size_t)M * H * D;
        uint32_t base_seq = seq_len - M;
        const double inv_sqrt_d = 1.0 / sqrt((double)D);
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t dm = cases[ci].is_tree ? depths[m] : m;
            uint32_t pos_m = base_seq + dm;
            uint32_t start_pos = (win > 0u && pos_m + 1u > win) ? (pos_m + 1u - win) : 0u;
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kvh = h / 3u;
                uint32_t flat_q = m * H + h;
                const float *qh = q_cpu + (size_t)flat_q * D;
                const float *rbh = rb_cpu + (size_t)flat_q * 1024u;
                double m_max = (double)sink_cpu[flat_q];
                double scores[1200];
                uint32_t slots[1200];
                uint32_t n_tok = 0;
                /* Prefix [start_pos .. base_seq) */
                for (uint32_t t = start_pos; t < base_seq; ++t) {
                    uint32_t sl = t % cap;
                    double dot = 0.0;
                    const uint8_t *kt = k_cpu + ((size_t)kvh * cap + sl) * D;
                    for (uint32_t d = 0; d < D; ++d) dot += (double)qh[d] * inv_sqrt_d * (double)decode_fp8_e4m3_cpu(kt[d]);
                    dot *= (double)sc_cpu[((size_t)kvh * cap + sl) * 2u];
                    uint32_t dist = pos_m - t;
                    if (dist < 1024u) dot += (double)rbh[dist];
                    if (dot > m_max) m_max = dot;
                    scores[n_tok] = dot;
                    slots[n_tok++] = sl;
                }
                /* Intra-batch / tree [0 .. M) */
                uint32_t msk = cases[ci].is_tree ? masks[m] : ((2u << m) - 1u);
                for (uint32_t j = 0; j < M; ++j) {
                    if (!((msk >> j) & 1u)) continue;
                    uint32_t dj = cases[ci].is_tree ? depths[j] : j;
                    uint32_t dist = dm - dj;
                    if (win > 0u && dist >= win) continue;
                    uint32_t sl = (base_seq + j) % cap;
                    double dot = 0.0;
                    const uint8_t *kt = k_cpu + ((size_t)kvh * cap + sl) * D;
                    for (uint32_t d = 0; d < D; ++d) dot += (double)qh[d] * inv_sqrt_d * (double)decode_fp8_e4m3_cpu(kt[d]);
                    dot *= (double)sc_cpu[((size_t)kvh * cap + sl) * 2u];
                    if (dist < 1024u) dot += (double)rbh[dist];
                    if (dot > m_max) m_max = dot;
                    scores[n_tok] = dot;
                    slots[n_tok++] = sl;
                }
                double l_sum = exp((double)sink_cpu[flat_q] - m_max);
                double acc[128] = {0};
                for (uint32_t ti = 0; ti < n_tok; ++ti) {
                    double p = exp(scores[ti] - m_max);
                    l_sum += p;
                    uint32_t sl = slots[ti];
                    double vsc = (double)sc_cpu[((size_t)kvh * cap + sl) * 2u + 1u];
                    const uint8_t *vt = v_cpu + ((size_t)kvh * cap + sl) * D;
                    for (uint32_t d = 0; d < D; ++d) acc[d] += p * (double)decode_fp8_e4m3_cpu(vt[d]) * vsc;
                }
                const float *gh = gate_cpu + (size_t)flat_q * D;
                const uint16_t *oh = out16 + (size_t)flat_q * D;
                for (uint32_t d = 0; d < D; ++d) {
                    double sig = 1.0 / (1.0 + exp(-(double)gh[d]));
                    double ref = (acc[d] / l_sum) * sig;
                    double got = (double)fp16_to_f32_cpu(oh[d]);
                    double err = fabs(got - ref);
                    if (err > max_err) max_err = err;
                    sum_sq += err * err;
                    ref_sq += ref * ref;
                }
            }
        }
        double rmse = sqrt(sum_sq / (double)n_tot);
        double rel_rms = (ref_sq > 0.0) ? sqrt(sum_sq / ref_sq) : 0.0;
        int pass = (max_err < 2e-3 && rel_rms < 1e-3);
        if (!pass) rc = 1;
        printf("[attn_rel] %-26s | %.3f ms | max_abs=%.6g rmse=%.6g rel_rms=%.6g [%s]\n",
               cases[ci].name, ms, max_err, rmse, rel_rms, pass ? "PASS" : "FAIL");
    }

    gfx_bo_free(&ib_bo); gfx_bo_free(&ex_bo); gfx_bo_free(&depth_bo); gfx_bo_free(&mask_bo);
    gfx_bo_free(&pml_bo); gfx_bo_free(&pout_bo); gfx_bo_free(&out_bo); gfx_bo_free(&gate_bo);
    gfx_bo_free(&sink_bo); gfx_bo_free(&rb_bo); gfx_bo_free(&sc_bo); gfx_bo_free(&v_bo);
    gfx_bo_free(&k_bo); gfx_bo_free(&q_bo);
    gfx_kernel_free(&k_merge); gfx_kernel_free(&k_tsk); gfx_kernel_free(&k_prefill);
    return rc;
}

static int run_rel_bias_test(gfx_device_t *dev, const char *aux_elf) {
    gfx_kernel_t k_rb;
    if (gfx_kernel_load_elf(dev, aux_elf, "l2clip_rel_bias_proj_m", 28, 48, 14, 0, &k_rb) != 0) {
        return 1;
    }
    k_rb.needs_tgid_y = true;

    struct {
        const char *name;
        uint32_t M;
        uint32_t rel_len;
        uint32_t pos0;
        uint32_t flags;
    } cases[4] = {
        { "M=1  rel=64   flags=1",     1u,   64u,     0u, 1u },
        { "M=13 rel=1024 flags=5",    13u, 1024u, 10000u, 5u },
        { "M=8  rel=100  flags=0",     8u,  100u,    50u, 0u },
        { "M=128 rel=1024 flags=1",  128u, 1024u,  1920u, 1u },
    };

    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) {
        gfx_kernel_free(&k_rb);
        return 1;
    }

    int rc = 0;
    for (int ci = 0; ci < 4; ++ci) {
        uint32_t M = cases[ci].M;
        uint32_t rel_len = cases[ci].rel_len;
        uint32_t pos0 = cases[ci].pos0;
        uint32_t flags = cases[ci].flags;
        size_t n_q = (size_t)M * 24u * 16u;
        size_t n_out = (size_t)M * 24u * rel_len;

        gfx_bo_t q_bo, sc_bo, pr_bo, out_bo;
        if (gfx_bo_alloc(dev, n_q * sizeof(float), false, &q_bo) != 0 ||
            gfx_bo_alloc(dev, 24u * 16u * sizeof(uint16_t), false, &sc_bo) != 0 ||
            gfx_bo_alloc(dev, 16u * rel_len * sizeof(uint16_t), false, &pr_bo) != 0 ||
            gfx_bo_alloc(dev, n_out * sizeof(float), false, &out_bo) != 0) {
            rc = 1;
            break;
        }

        float *q_cpu = (float *)q_bo.cpu_ptr;
        uint16_t *sc_cpu = (uint16_t *)sc_bo.cpu_ptr;
        uint16_t *pr_cpu = (uint16_t *)pr_bo.cpu_ptr;
        memset(out_bo.cpu_ptr, 0, n_out * sizeof(float));

        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < 24u; ++h) {
                float amp = (h & 1u) ? 0.55f : 3.2f; /* test both unclipped (<8) and clipped (>8) */
                for (uint32_t k = 0; k < 16u; ++k) {
                    size_t idx = ((size_t)m * 24u + h) * 16u + k;
                    q_cpu[idx] = amp * sinf((float)(idx * 17u + 3u) * 0.13f);
                }
            }
        }
        for (uint32_t i = 0; i < 24u * 16u; ++i) {
            sc_cpu[i] = f32_to_bf16(0.8f + 0.6f * cosf((float)i * 0.19f));
        }
        for (uint32_t i = 0; i < 16u * rel_len; ++i) {
            pr_cpu[i] = f32_to_bf16(0.25f * sinf((float)i * 0.071f) + 0.12f * cosf((float)i * 0.037f));
        }

        uint32_t ud[14] = {
            (uint32_t)(q_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(q_bo.gpu_va >> 32),
            (uint32_t)(sc_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(sc_bo.gpu_va >> 32),
            (uint32_t)(pr_bo.gpu_va & 0xFFFFFFFFu),  (uint32_t)(pr_bo.gpu_va >> 32),
            (uint32_t)(out_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(out_bo.gpu_va >> 32),
            M, rel_len, pos0, flags, 0u, 0u
        };
        uint32_t gx = (24u * M + 31u) / 32u;
        uint32_t gy = (rel_len + 127u) / 128u;
        gfx_bo_t *res[5] = { &k_rb.code_bo, &q_bo, &sc_bo, &pr_bo, &out_bo };
        double ms = 0.0;
        int r = 0;
        for (int it = 0; it < (M >= 64u ? 2 : 1); ++it) {
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_rb, gx, gy, 1, 128, 1, 1, ud, 14);
            r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms);
            if (r != 0) break;
        }

        const float *out_cpu = (const float *)out_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            double log_sc = 1.0;
            if (flags & 4u) {
                double ratio = (double)(pos0 + m + 1u) / 8192.0;
                if (ratio < 1.0) ratio = 1.0;
                log_sc = 1.0 + 0.1 * log(ratio);
            }
            for (uint32_t h = 0; h < 24u; ++h) {
                double qv[16], ss = 0.0;
                for (uint32_t k = 0; k < 16u; ++k) {
                    double v = (double)q_cpu[((size_t)m * 24u + h) * 16u + k];
                    if (flags & 1u) v *= (double)bf16_to_f32(sc_cpu[h * 16u + k]);
                    qv[k] = v;
                    ss += v * v;
                }
                double clip = 8.0 / (sqrt(ss) + 1e-6);
                if (clip > 1.0) clip = 1.0;
                double mult = clip * log_sc;
                for (uint32_t k = 0; k < 16u; ++k) qv[k] *= mult;
                const float *oh = out_cpu + ((size_t)m * 24u + h) * rel_len;
                for (uint32_t d = 0; d < rel_len; ++d) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < 16u; ++k) {
                        acc += qv[k] * (double)bf16_to_f32(pr_cpu[(size_t)k * rel_len + d]);
                    }
                    double err = fabs((double)oh[d] - acc);
                    if (err > max_abs) max_abs = err;
                    sum_sq += err * err;
                    ref_sq += acc * acc;
                }
            }
        }
        double rel_rms = (ref_sq > 0.0) ? sqrt(sum_sq / ref_sq) : 0.0;
        int pass = (r == 0 && max_abs < 1e-4 && rel_rms < 1e-5);
        if (!pass) rc = 1;
        printf("[rel_bias] %-24s | %.3f ms | max_abs=%.4g rel_rms=%.4g [%s]\n",
               cases[ci].name, ms, max_abs, rel_rms, pass ? "PASS" : "FAIL");

        gfx_bo_free(&out_bo); gfx_bo_free(&pr_bo); gfx_bo_free(&sc_bo); gfx_bo_free(&q_bo);
    }

    gfx_bo_free(&ib_bo);
    gfx_kernel_free(&k_rb);
    return rc;
}

static int run_bf16_tiled_test(gfx_device_t *dev, const char *spec_elf) {
    gfx_kernel_t k_tiled, k_old;
    if (gfx_kernel_load_elf(dev, spec_elf, "bf16_gemm_tiled_m", 64, 48, 12, 8192, &k_tiled) != 0 ||
        gfx_kernel_load_elf(dev, spec_elf, "bf16_gemm_f32_m",   40, 32, 12,    0, &k_old) != 0) {
        return 1;
    }
    k_tiled.needs_tgid_y = true;

    struct {
        const char *name;
        uint32_t M, K, N, has_bias;
    } cases[5] = {
        { "edge_M17_K2304_N37_bias",  17u, 2304u,   37u, 1u },
        { "sink_M150_K2304_N24_bias",150u, 2304u,   24u, 1u },
        { "router_M512_K2304_N128",  512u, 2304u,  128u, 1u },
        { "mg_down_M512_K4608_N64",  512u, 4608u,   64u, 0u },
        { "mg_up_M512_K64_N2304",    512u,   64u, 2304u, 0u },
    };

    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) {
        gfx_kernel_free(&k_old); gfx_kernel_free(&k_tiled);
        return 1;
    }

    int rc = 0;
    for (int ci = 0; ci < 5; ++ci) {
        uint32_t M = cases[ci].M, K = cases[ci].K, N = cases[ci].N, hb = cases[ci].has_bias;
        gfx_bo_t w_bo, x_bo, b_bo, y_bo, y_old_bo;
        if (gfx_bo_alloc(dev, (size_t)N * K * 2u, false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * K * 4u, false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)N * 4u, false, &b_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * N * 4u, false, &y_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)M * N * 4u, false, &y_old_bo) != 0) {
            rc = 1; break;
        }
        uint16_t *wp = (uint16_t *)w_bo.cpu_ptr;
        float *xp = (float *)x_bo.cpu_ptr;
        float *bp = (float *)b_bo.cpu_ptr;
        for (size_t i = 0; i < (size_t)N * K; ++i) wp[i] = f32_to_bf16(0.35f * sinf((float)(i % 4099u) * 0.037f + (float)(i / 4099u) * 0.11f));
        for (size_t i = 0; i < (size_t)M * K; ++i) xp[i] = 0.75f * cosf((float)(i % 3571u) * 0.029f - (float)(i / 3571u) * 0.07f);
        for (uint32_t n = 0; n < N; ++n) bp[n] = 0.2f * sinf((float)n * 0.31f);
        memset(y_bo.cpu_ptr, 0, y_bo.size);
        memset(y_old_bo.cpu_ptr, 0, y_old_bo.size);

        uint32_t ud_new[12] = {
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(b_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
            K, N, hb, M
        };
        gfx_bo_t *res_new[5] = { &k_tiled.code_bo, &w_bo, &x_bo, &b_bo, &y_bo };
        double ms_new = 0.0;
        int r = 0;
        for (int it = 0; it < 3; ++it) {
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_tiled, (N + 63u) / 64u, (M + 63u) / 64u, 1, 128, 1, 1, ud_new, 12);
            r = gfx_submit_and_wait(dev, &ib_bo, &ib, res_new, 5, &ms_new);
            if (r != 0) break;
        }

        /* Run old bf16_gemm_f32_m for direct A/B timing + exact FP32 reference! */
        uint32_t ud_old[12] = {
            (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu),     (uint32_t)(w_bo.gpu_va >> 32),
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),     (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(b_bo.gpu_va & 0xFFFFFFFFu),     (uint32_t)(b_bo.gpu_va >> 32),
            (uint32_t)(y_old_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_old_bo.gpu_va >> 32),
            K, N, hb, M
        };
        gfx_bo_t *res_old[5] = { &k_old.code_bo, &w_bo, &x_bo, &b_bo, &y_old_bo };
        double ms_old = 0.0;
        for (int it = 0; it < 3; ++it) {
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_old, N * ((M + 15u) / 16u), 1, 1, 32, 1, 1, ud_old, 12);
            if (gfx_submit_and_wait(dev, &ib_bo, &ib, res_old, 5, &ms_old) != 0) r = 1;
        }

        /* Compare tiled vs exact C double reference (on small shapes or sampled rows + full vs old FP32!) */
        const float *yn = (const float *)y_bo.cpu_ptr;
        const float *yo = (const float *)y_old_bo.cpu_ptr;
        double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < (size_t)M * N; ++i) {
            double d = fabs((double)yn[i] - (double)yo[i]);
            if (d > max_abs) max_abs = d;
            sum_sq += d * d;
            ref_sq += (double)yo[i] * (double)yo[i];
        }
        /* Also spot-check 8 rows against pure C double CPU GEMM! */
        double cpu_max = 0.0, cpu_sq = 0.0, cpu_ref = 0.0;
        uint32_t m_step = (M > 8u) ? (M / 8u) : 1u;
        for (uint32_t m = 0; m < M; m += m_step) {
            for (uint32_t n = 0; n < N; ++n) {
                double acc = hb ? (double)bp[n] : 0.0;
                const uint16_t *wr = wp + (size_t)n * K;
                const float *xr = xp + (size_t)m * K;
                for (uint32_t k = 0; k < K; ++k) acc += (double)bf16_to_f32(wr[k]) * (double)xr[k];
                double d = fabs((double)yn[(size_t)m * N + n] - acc);
                if (d > cpu_max) cpu_max = d;
                cpu_sq += d * d;
                cpu_ref += acc * acc;
            }
        }
        double rel_rms = (ref_sq > 0.0) ? sqrt(sum_sq / ref_sq) : 0.0;
        double cpu_rel = (cpu_ref > 0.0) ? sqrt(cpu_sq / cpu_ref) : 0.0;
        double gflops = 2.0 * (double)M * (double)K * (double)N / 1e9;
        double tf_new = (ms_new > 0.0) ? (gflops / (ms_new * 1e-3)) / 1e3 : 0.0;
        double sp = (ms_new > 0.0) ? (ms_old / ms_new) : 0.0;
        int pass = (r == 0 && rel_rms < 1e-3 && cpu_rel < 1e-3);
        if (!pass) rc = 1;
        printf("[bf16_tiled] %-24s | old=%6.3fms new=%6.3fms (%5.2fx, %.3f TF) | rel_rms=%.3e cpu_rel=%.3e cpu_max=%.3e [%s]\n",
               cases[ci].name, ms_old, ms_new, sp, tf_new, rel_rms, cpu_rel, cpu_max, pass ? "PASS" : "FAIL");
        gfx_bo_free(&y_old_bo); gfx_bo_free(&y_bo); gfx_bo_free(&b_bo); gfx_bo_free(&x_bo); gfx_bo_free(&w_bo);
    }

    gfx_bo_free(&ib_bo);
    gfx_kernel_free(&k_old);
    gfx_kernel_free(&k_tiled);
    return rc;
}


/* Standalone GPU unit + microbench test for opt-in --fast-moe-lut (3.0-bpw 2D-16pos Pair-LUT) */
static int run_lut3_test(gfx_device_t *dev, const char *dec_elf, const char *pk16_elf) {
    static const uint32_t cb_fp16x2[16] = {
        0x338A3417u, 0x3B1F32BCu, 0x3E3C34B6u, 0x40BA357Eu,
        0x32223B9Fu, 0x38D13913u, 0x3CC63A2Du, 0x3FDA3BF5u,
        0x341E3F0Au, 0x39943D07u, 0x3D6A3DCCu, 0x42383BC7u,
        0x36A64194u, 0x3B3F4002u, 0x3E03417Eu, 0x40613FCEu
    };
    double cb_x[16], cb_y[16];
    for (int i = 0; i < 16; ++i) {
        cb_x[i] = (double)f16_to_f32((uint16_t)(cb_fp16x2[i] & 0xFFFFu));
        cb_y[i] = (double)f16_to_f32((uint16_t)(cb_fp16x2[i] >> 16));
    }

    gfx_kernel_t k_rp, k_v3, k_lut, k_g16;
    if (gfx_kernel_load_elf(dev, dec_elf, "exl3_k3_repack_lut3_inplace", 32, 32, 4, 1280, &k_rp) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_trellis_gemv_top8_v3",   40, 32, 12, 0,   &k_v3) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_lut3_gemv_top8",         32, 40, 12, 256, &k_lut) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_lut3_gemm_grouped16_m",  52, 56, 11, 256, &k_g16) != 0) {
        return 1;
    }
    k_rp.needs_tgid_y  = true;
    k_v3.needs_tgid_y  = true;
    k_lut.needs_tgid_y = true;
    k_g16.needs_tgid_y = true;

    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) return 1;
    int rc = 0;

    /* 1. Exact float64 correctness: In-place repack + M=1 GEMV (bit30 + sentinel) + Grouped16 (64B & 128B) */
    {
        const uint32_t K = 256u, N = 128u, Kt = K / 16u, Nt = N / 16u;
        const size_t exp_bytes = (size_t)Kt * Nt * 96u;
        const uint32_t E = 8u;
        gfx_bo_t w_bo, ptrs_bo, ridx_bo, x_bo, y_bo, meta_bo, xm_bo, ym_bo;
        if (gfx_bo_alloc(dev, E * exp_bytes, false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, E * sizeof(uint64_t), false, &ptrs_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * sizeof(uint32_t), false, &ridx_bo) != 0 ||
            gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &y_bo) != 0 ||
            gfx_bo_alloc(dev, 16u * 128u, false, &meta_bo) != 0 ||
            gfx_bo_alloc(dev, 128u * K * sizeof(uint16_t), false, &xm_bo) != 0 ||
            gfx_bo_alloc(dev, 128u * N * sizeof(float), false, &ym_bo) != 0) return 1;

        uint32_t *wp = (uint32_t *)w_bo.cpu_ptr;
        uint32_t seed = 0x51A7BEEFu;
        for (size_t i = 0; i < (E * exp_bytes) / 4u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            wp[i] = seed;
        }
        uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
        uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
        for (uint32_t e = 0; e < E; ++e) {
            pp[e] = w_bo.gpu_va + (uint64_t)e * exp_bytes;
            ri[e] = (e == 6u) ? 0xFFFFFFFFu : ((e * 5u + 3u) & 7u);
        }
        uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
        for (uint32_t i = 0; i < K; ++i) xp[i] = f32_to_f16(sinf((float)i * 0.11f) * 0.6f);

        /* Precompute CPU float64 exact EXL3 & exact LUT3 weights for all 8 experts BEFORE in-place repack! */
        double *w_exl3 = (double *)malloc((size_t)E * K * N * sizeof(double));
        double *w_lut3 = (double *)malloc((size_t)E * K * N * sizeof(double));
        double tile[256];
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t *ew = wp + (size_t)e * (exp_bytes / 4u);
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    dequant_exl3_tile_f64(ew + ((size_t)kt * Nt + nt) * 24u, 3u, tile);
                    for (uint32_t cn = 0; cn < 16u; ++cn) {
                        for (uint32_t p = 0; p < 8u; ++p) {
                            double w0 = tile[(2u * p) * 16u + cn];
                            double w1 = tile[(2u * p + 1u) * 16u + cn];
                            w_exl3[((size_t)e * K + (kt * 16u + 2u * p)) * N + (nt * 16u + cn)] = w0;
                            w_exl3[((size_t)e * K + (kt * 16u + 2u * p + 1u)) * N + (nt * 16u + cn)] = w1;
                            double a0 = fabs(w0), a1 = fabs(w1);
                            int bc = 0; double bd = 1e30;
                            for (int c = 0; c < 16; ++c) {
                                double dx = a0 - cb_x[c], dy = a1 - cb_y[c];
                                double d = dx * dx + dy * dy;
                                if (d < bd) { bd = d; bc = c; }
                            }
                            double q0 = (w0 < 0.0) ? -cb_x[bc] : cb_x[bc];
                            double q1 = (w1 < 0.0) ? -cb_y[bc] : cb_y[bc];
                            w_lut3[((size_t)e * K + (kt * 16u + 2u * p)) * N + (nt * 16u + cn)] = q0;
                            w_lut3[((size_t)e * K + (kt * 16u + 2u * p + 1u)) * N + (nt * 16u + cn)] = q1;
                        }
                    }
                }
            }
        }

        /* Step 1a: In-place GPU repack */
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        uint32_t ud_rp[4] = {
            (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
            Kt * Nt, E
        };
        pm4_dispatch_kernel(&ib, &k_rp, Kt * Nt, E, 1, 32, 1, 1, ud_rp, 4);
        gfx_bo_t *res_rp[3] = { &k_rp.code_bo, &ptrs_bo, &w_bo };
        double ms_rp = 0.0;
        int r_rp = gfx_submit_and_wait(dev, &ib_bo, &ib, res_rp, 3, &ms_rp);

        /* Step 1b: M=1 exl3_lut3_gemv_top8 (bit30 shared x_rot + sentinel slot 6) */
        memset(y_bo.cpu_ptr, 0, 8u * N * sizeof(float));
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        uint32_t ud_v[12] = {
            (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
            (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(y_bo.gpu_va >> 32),
            Kt, Nt, 3u | 0xC0000000u, K
        };
        pm4_dispatch_kernel(&ib, &k_lut, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud_v, 12);
        gfx_bo_t *res_v[6] = { &k_lut.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
        double ms_v = 0.0;
        int r_v = gfx_submit_and_wait(dev, &ib_bo, &ib, res_v, 6, &ms_v);
        const float *yp = (const float *)y_bo.cpu_ptr;
        double max_lut_err = 0.0, dot_ex = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (ri[s] == 0xFFFFFFFFu) {
                for (uint32_t n = 0; n < N; ++n) if (yp[s * N + n] != 0.0f) max_lut_err = 999.0;
                continue;
            }
            uint32_t e = ri[s];
            for (uint32_t n = 0; n < N; ++n) {
                double ref_l = 0.0, ref_e = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    double xv = (double)f16_to_f32(xp[k]);
                    ref_l += xv * w_lut3[((size_t)e * K + k) * N + n];
                    ref_e += xv * w_exl3[((size_t)e * K + k) * N + n];
                }
                double g = (double)yp[s * N + n];
                double d = fabs(g - ref_l);
                if (d > max_lut_err) max_lut_err = d;
                dot_ex += g * ref_e; na += g * g; nb += ref_e * ref_e;
            }
        }
        double cos_ex = dot_ex / sqrt(na * nb);
        bool ok1 = (r_rp == 0 && r_v == 0 && max_lut_err < 5e-3 && cos_ex > 0.975);
        printf("[lut3:gemv_top8] K=%u N=%u | rp=%.3fms gemv=%.3fms | lut_err=%.4g cos_vs_exl3=%.5f %s\n",
               K, N, ms_rp, ms_v, max_lut_err, cos_ex, ok1 ? "[PASS]" : "[FAIL]");
        if (!ok1) rc = 2;

        /* Step 1c: exl3_lut3_gemm_grouped16_m (both bit29=1 64B & bit29=0 128B+bit30) */
        uint16_t *xmp = (uint16_t *)xm_bo.cpu_ptr;
        for (uint32_t i = 0; i < 128u * K; ++i) xmp[i] = f32_to_f16(sinf((float)i * 0.073f) * 0.5f);
        for (int mode = 0; mode < 2; ++mode) {
            bool is64 = (mode == 0);
            uint32_t stride_u32 = is64 ? 16u : 32u;
            uint32_t counts[5]  = { 1u, 3u, is64 ? 5u : 9u, is64 ? 8u : 15u, is64 ? 8u : 16u };
            uint32_t eids[5]    = { 0u, 2u, 4u, 6u, 7u };
            memset(meta_bo.cpu_ptr, 0, 16u * 128u);
            memset(ym_bo.cpu_ptr, 0, 128u * N * sizeof(float));
            uint32_t *mp = (uint32_t *)meta_bo.cpu_ptr;
            uint32_t ts_cur = 0u;
            for (uint32_t g = 0; g < 5u; ++g) {
                uint32_t *gm = mp + g * stride_u32;
                gm[0] = eids[g];
                gm[1] = counts[g];
                for (uint32_t j = 0; j < counts[g]; ++j) gm[4u + j] = ts_cur++;
            }
            uint32_t fl = 3u | 0x80000000u | (is64 ? 0x20000000u : 0x40000000u);
            uint32_t ud_g[11] = {
                (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                (uint32_t)(meta_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(meta_bo.gpu_va >> 32),
                (uint32_t)(xm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(xm_bo.gpu_va >> 32),
                (uint32_t)(ym_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ym_bo.gpu_va >> 32),
                Kt, Nt, fl
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_g16, (Nt + 3u) / 4u, 6u, 1, 128, 1, 1, ud_g, 11);
            gfx_bo_t *res_g[6] = { &k_g16.code_bo, &w_bo, &ptrs_bo, &meta_bo, &xm_bo, &ym_bo };
            double ms_g = 0.0;
            int r_g = gfx_submit_and_wait(dev, &ib_bo, &ib, res_g, 6, &ms_g);
            const float *ymp = (const float *)ym_bo.cpu_ptr;
            double max_g = 0.0;
            for (uint32_t g = 0; g < 5u; ++g) {
                uint32_t *gm = mp + g * stride_u32;
                uint32_t e = gm[0], cnt = gm[1];
                for (uint32_t j = 0; j < cnt; ++j) {
                    uint32_t ts = gm[4u + j];
                    uint32_t xidx = is64 ? ts : (ts >> 3);
                    for (uint32_t n = 0; n < N; ++n) {
                        double ref = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            ref += (double)f16_to_f32(xmp[xidx * K + k]) * w_lut3[((size_t)e * K + k) * N + n];
                        }
                        double d = fabs((double)ymp[ts * N + n] - ref);
                        if (d > max_g) max_g = d;
                    }
                }
            }
            bool okg = (r_g == 0 && max_g < 5e-3);
            printf("[lut3:grouped16_%s] K=%u N=%u | %.3f ms | max_abs_err=%.4g %s\n",
                   is64 ? "64B" : "128B_b30", K, N, ms_g, max_g, okg ? "[PASS]" : "[FAIL]");
            if (!okg) rc = 2;
        }

        /* Step 1d: exl3_lut3_gemm_pk16 (cooperative 64x(32|64): count=24 4x4+b30 & count=56 4x8!) */
        if (pk16_elf) {
            gfx_kernel_t k_lpk;
            if (gfx_kernel_load_elf(dev, pk16_elf, "exl3_lut3_gemm_pk16", 80, 48, 13, 8448, &k_lpk) != 0) return 1;
            k_lpk.needs_tgid_y = true;
            gfx_bo_t bm_bo;
            if (gfx_bo_alloc(dev, 4u * 512u, false, &bm_bo) != 0) return 1;
            const uint32_t cnts[2] = { 24u, 56u };
            for (int ti = 0; ti < 2; ++ti) {
                bool b30 = (ti == 0);
                uint32_t cnt = cnts[ti];
                memset(bm_bo.cpu_ptr, 0, 4u * 512u);
                memset(ym_bo.cpu_ptr, 0, 128u * N * sizeof(float));
                uint32_t *bm = (uint32_t *)bm_bo.cpu_ptr;
                /* Group 0: eid=3, count=cnt; Group 1: eid=5, count=cnt (offset ts by 64) */
                for (uint32_t g = 0; g < 2u; ++g) {
                    uint32_t *gm = bm + g * 128u;
                    gm[0] = (g == 0u) ? 3u : 5u;
                    gm[1] = cnt;
                    for (uint32_t j = 0; j < cnt; ++j) gm[4u + j] = g * 64u + j;
                }
                uint32_t fl = 3u | 0xA0000000u | (b30 ? 0x40000000u : 0u);
                uint32_t ud_p[13] = {
                    (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                    (uint32_t)(bm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(bm_bo.gpu_va >> 32),
                    (uint32_t)(xm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(xm_bo.gpu_va >> 32),
                    (uint32_t)(ym_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ym_bo.gpu_va >> 32),
                    Kt, Nt, fl, 0u, 3u
                };
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_lpk, Nt / 4u, 3u, 1, 128, 1, 1, ud_p, 13);
                gfx_bo_t *res_p[6] = { &k_lpk.code_bo, &w_bo, &ptrs_bo, &bm_bo, &xm_bo, &ym_bo };
                double ms_p = 0.0;
                int r_p = gfx_submit_and_wait(dev, &ib_bo, &ib, res_p, 6, &ms_p);
                const float *ymp = (const float *)ym_bo.cpu_ptr;
                double max_p = 0.0;
                for (uint32_t g = 0; g < 2u; ++g) {
                    uint32_t *gm = bm + g * 128u;
                    uint32_t e = gm[0];
                    for (uint32_t j = 0; j < cnt; ++j) {
                        uint32_t ts = gm[4u + j];
                        uint32_t xidx = b30 ? (ts >> 3) : ts;
                        for (uint32_t n = 0; n < N; ++n) {
                            double ref = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                ref += (double)f16_to_f32(xmp[xidx * K + k]) * w_lut3[((size_t)e * K + k) * N + n];
                            }
                            double d = fabs((double)ymp[ts * N + n] - ref);
                            if (d > max_p) max_p = d;
                        }
                    }
                }
                bool okp = (r_p == 0 && max_p < 5e-3);
                printf("[lut3:pk16_c%u%s] K=%u N=%u | %.3f ms | max_abs_err=%.4g %s\n",
                       cnt, b30 ? "_b30" : "", K, N, ms_p, max_p, okp ? "[PASS]" : "[FAIL]");
                if (!okp) rc = 2;
            }
            gfx_bo_free(&bm_bo);
            gfx_kernel_free(&k_lpk);
        }
        free(w_exl3); free(w_lut3);
        gfx_bo_free(&ym_bo); gfx_bo_free(&xm_bo); gfx_bo_free(&meta_bo);
        gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&ptrs_bo); gfx_bo_free(&w_bo);
    }

    /* 2. Real-scale M=1 A/B microbench: K=2304, N=1152, 8 experts (7.96 MB) — exact v3 vs LUT3 */
    {
        const uint32_t K = 2304u, N = 1152u, Kt = K / 16u, Nt = N / 16u;
        const size_t exp_bytes = (size_t)Kt * Nt * 96u; /* 995,328 B / expert */
        gfx_bo_t w_bo, ptrs_bo, ridx_bo, x_bo, y_bo;
        if (gfx_bo_alloc(dev, 8u * exp_bytes, false, &w_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * sizeof(uint64_t), false, &ptrs_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * sizeof(uint32_t), false, &ridx_bo) == 0 &&
            gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &y_bo) == 0) {
            uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
            uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
            for (uint32_t s = 0; s < 8u; ++s) { pp[s] = w_bo.gpu_va + (uint64_t)s * exp_bytes; ri[s] = s; }
            uint32_t ud[12] = {
                (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(y_bo.gpu_va >> 32),
                Kt, Nt, 3u | 0xC0000000u, K
            };
            const int iters = 16;
            double ms_v3 = 0.0, ms_l3 = 0.0;
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_v3, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud, 12);
            gfx_bo_t *r1[6] = { &k_v3.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
            gfx_submit_and_wait(dev, &ib_bo, &ib, r1, 6, &ms_v3);

            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_lut, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud, 12);
            gfx_bo_t *r2[6] = { &k_lut.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
            gfx_submit_and_wait(dev, &ib_bo, &ib, r2, 6, &ms_l3);

            double mb = (double)(8u * exp_bytes) / (1024.0 * 1024.0);
            double t_v3 = ms_v3 / iters, t_l3 = ms_l3 / iters;
            printf("[lut3:bench_2304x1152] exact_v3=%.3fms (%.1f GB/s) vs lut3=%.3fms (%.1f GB/s) | speedup=%.2fx\n",
                   t_v3, mb / t_v3, t_l3, mb / t_l3, t_v3 / t_l3);
            gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&ptrs_bo); gfx_bo_free(&w_bo);
        }
    }

    gfx_bo_free(&ib_bo);
    gfx_kernel_free(&k_g16); gfx_kernel_free(&k_lut); gfx_kernel_free(&k_v3); gfx_kernel_free(&k_rp);
    return rc;
}


/* Standalone GPU unit + microbench test for opt-in --fast-moe-lut 2 (2.0-bpw 4D-16pos VQ) */
static int run_lut2_test(gfx_device_t *dev, const char *dec_elf, const char *pk16_elf) {
    static const uint32_t cb_lo[16] = {
        0x37BD37B0u, 0x38A13E0Cu, 0x3ECA383Au, 0x405D3EA4u,
        0x3888382Au, 0x39EF3C48u, 0x416638B6u, 0x3D833EE3u,
        0x3829381Du, 0x39423F1Fu, 0x40113978u, 0x3A8341A4u,
        0x379938E4u, 0x390939D3u, 0x3D9537A6u, 0x3ED43DACu
    };
    static const uint32_t cb_hi[16] = {
        0x368436DEu, 0x3805391Cu, 0x38133792u, 0x39973837u,
        0x37703DFAu, 0x396F4170u, 0x39603E24u, 0x374F3EFEu,
        0x3DC7381Bu, 0x3F293937u, 0x4004384Bu, 0x3AFE3AE3u,
        0x3E8C3FFDu, 0x41893AB5u, 0x3CB23CF1u, 0x3F9C3FAAu
    };
    double cb[16][4];
    for (int i = 0; i < 16; ++i) {
        cb[i][0] = (double)f16_to_f32((uint16_t)(cb_lo[i] & 0xFFFFu));
        cb[i][1] = (double)f16_to_f32((uint16_t)(cb_lo[i] >> 16));
        cb[i][2] = (double)f16_to_f32((uint16_t)(cb_hi[i] & 0xFFFFu));
        cb[i][3] = (double)f16_to_f32((uint16_t)(cb_hi[i] >> 16));
    }

    gfx_kernel_t k_rp, k_v3, k_lut, k_g16;
    if (gfx_kernel_load_elf(dev, dec_elf, "exl3_k2_repack_lut2_inplace", 32, 32, 4, 1408, &k_rp) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_trellis_gemv_top8_v3",   40, 32, 12, 0,   &k_v3) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_lut2_gemv_top8",         32, 40, 12, 2048, &k_lut) != 0 ||
        gfx_kernel_load_elf(dev, dec_elf, "exl3_lut2_gemm_grouped16_m",  52, 56, 11, 2048, &k_g16) != 0) {
        return 1;
    }
    k_rp.needs_tgid_y  = true;
    k_v3.needs_tgid_y  = true;
    k_lut.needs_tgid_y = true;
    k_g16.needs_tgid_y = true;

    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) return 1;
    int rc = 0;

    {
        const uint32_t K = 256u, N = 128u, Kt = K / 16u, Nt = N / 16u;
        const size_t exp_bytes = (size_t)Kt * Nt * 64u;
        const uint32_t E = 8u;
        gfx_bo_t w_bo, ptrs_bo, ridx_bo, x_bo, y_bo, meta_bo, xm_bo, ym_bo;
        if (gfx_bo_alloc(dev, E * exp_bytes, false, &w_bo) != 0 ||
            gfx_bo_alloc(dev, E * sizeof(uint64_t), false, &ptrs_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * sizeof(uint32_t), false, &ridx_bo) != 0 ||
            gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &y_bo) != 0 ||
            gfx_bo_alloc(dev, 16u * 128u, false, &meta_bo) != 0 ||
            gfx_bo_alloc(dev, 128u * K * sizeof(uint16_t), false, &xm_bo) != 0 ||
            gfx_bo_alloc(dev, 128u * N * sizeof(float), false, &ym_bo) != 0) return 1;

        uint32_t *wp = (uint32_t *)w_bo.cpu_ptr;
        uint32_t seed = 0x72A1CAFEu;
        for (size_t i = 0; i < (E * exp_bytes) / 4u; ++i) {
            seed = seed * 1664525u + 1013904223u;
            wp[i] = seed;
        }
        uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
        uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
        for (uint32_t e = 0; e < E; ++e) {
            pp[e] = w_bo.gpu_va + (uint64_t)e * exp_bytes;
            ri[e] = (e == 6u) ? 0xFFFFFFFFu : ((e * 5u + 3u) & 7u);
        }
        uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
        for (uint32_t i = 0; i < K; ++i) xp[i] = f32_to_f16(sinf((float)i * 0.13f) * 0.6f);

        double *w_exl3 = (double *)malloc((size_t)E * K * N * sizeof(double));
        double *w_lut2 = (double *)malloc((size_t)E * K * N * sizeof(double));
        double tile[256];
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t *ew = wp + (size_t)e * (exp_bytes / 4u);
            for (uint32_t kt = 0; kt < Kt; ++kt) {
                for (uint32_t nt = 0; nt < Nt; ++nt) {
                    dequant_exl3_tile_f64(ew + ((size_t)kt * Nt + nt) * 16u, 2u, tile);
                    for (uint32_t cn = 0; cn < 16u; ++cn) {
                        for (uint32_t q = 0; q < 4u; ++q) {
                            double wv[4], av[4];
                            for (uint32_t j = 0; j < 4u; ++j) {
                                wv[j] = tile[(4u * q + j) * 16u + cn];
                                av[j] = fabs(wv[j]);
                                w_exl3[((size_t)e * K + (kt * 16u + 4u * q + j)) * N + (nt * 16u + cn)] = wv[j];
                            }
                            int bc = 0; double bd = 1e30;
                            for (int c = 0; c < 16; ++c) {
                                double d = 0.0;
                                for (int j = 0; j < 4; ++j) { double df = av[j] - cb[c][j]; d += df * df; }
                                if (d < bd) { bd = d; bc = c; }
                            }
                            for (uint32_t j = 0; j < 4u; ++j) {
                                double qv = (wv[j] < 0.0) ? -cb[bc][j] : cb[bc][j];
                                w_lut2[((size_t)e * K + (kt * 16u + 4u * q + j)) * N + (nt * 16u + cn)] = qv;
                            }
                        }
                    }
                }
            }
        }

        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        uint32_t ud_rp[4] = {
            (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
            Kt * Nt, E
        };
        pm4_dispatch_kernel(&ib, &k_rp, Kt * Nt, E, 1, 32, 1, 1, ud_rp, 4);
        gfx_bo_t *res_rp[3] = { &k_rp.code_bo, &ptrs_bo, &w_bo };
        double ms_rp = 0.0;
        int r_rp = gfx_submit_and_wait(dev, &ib_bo, &ib, res_rp, 3, &ms_rp);

        memset(y_bo.cpu_ptr, 0, 8u * N * sizeof(float));
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        uint32_t ud_v[12] = {
            (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
            (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
            (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
            (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(y_bo.gpu_va >> 32),
            Kt, Nt, 2u | 0xC0000000u, K
        };
        pm4_dispatch_kernel(&ib, &k_lut, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud_v, 12);
        gfx_bo_t *res_v[6] = { &k_lut.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
        double ms_v = 0.0;
        int r_v = gfx_submit_and_wait(dev, &ib_bo, &ib, res_v, 6, &ms_v);
        const float *yp = (const float *)y_bo.cpu_ptr;
        double max_lut_err = 0.0, dot_ex = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t s = 0; s < 8u; ++s) {
            if (ri[s] == 0xFFFFFFFFu) {
                for (uint32_t n = 0; n < N; ++n) if (yp[s * N + n] != 0.0f) max_lut_err = 999.0;
                continue;
            }
            uint32_t e = ri[s];
            for (uint32_t n = 0; n < N; ++n) {
                double ref_l = 0.0, ref_e = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    double xv = (double)f16_to_f32(xp[k]);
                    ref_l += xv * w_lut2[((size_t)e * K + k) * N + n];
                    ref_e += xv * w_exl3[((size_t)e * K + k) * N + n];
                }
                double g = (double)yp[s * N + n];
                double d = fabs(g - ref_l);
                if (d > max_lut_err) max_lut_err = d;
                dot_ex += g * ref_e; na += g * g; nb += ref_e * ref_e;
            }
        }
        double cos_ex = dot_ex / sqrt(na * nb);
        bool ok1 = (r_rp == 0 && r_v == 0 && max_lut_err < 5e-3 && cos_ex > 0.935);
        printf("[lut2:gemv_top8] K=%u N=%u | rp=%.3fms gemv=%.3fms | lut_err=%.4g cos_vs_exl3=%.5f %s\n",
               K, N, ms_rp, ms_v, max_lut_err, cos_ex, ok1 ? "[PASS]" : "[FAIL]");
        if (!ok1) rc = 2;

        uint16_t *xmp = (uint16_t *)xm_bo.cpu_ptr;
        for (uint32_t i = 0; i < 128u * K; ++i) xmp[i] = f32_to_f16(sinf((float)i * 0.073f) * 0.5f);
        for (int mode = 0; mode < 2; ++mode) {
            bool is64 = (mode == 0);
            uint32_t stride_u32 = is64 ? 16u : 32u;
            uint32_t counts[5]  = { 1u, 3u, is64 ? 5u : 9u, is64 ? 8u : 15u, is64 ? 8u : 16u };
            uint32_t eids[5]    = { 0u, 2u, 4u, 6u, 7u };
            memset(meta_bo.cpu_ptr, 0, 16u * 128u);
            memset(ym_bo.cpu_ptr, 0, 128u * N * sizeof(float));
            uint32_t *mp = (uint32_t *)meta_bo.cpu_ptr;
            uint32_t next_ts = 0u;
            for (uint32_t g = 0; g < 5u; ++g) {
                uint32_t *gm = mp + g * stride_u32;
                gm[0] = eids[g];
                gm[1] = counts[g];
                for (uint32_t j = 0; j < counts[g]; ++j) gm[4u + j] = next_ts++;
            }
            uint32_t fl = 2u | 0x80000000u | (is64 ? 0x20000000u : 0x40000000u);
            uint32_t ud_g[11] = {
                (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                (uint32_t)(meta_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(meta_bo.gpu_va >> 32),
                (uint32_t)(xm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(xm_bo.gpu_va >> 32),
                (uint32_t)(ym_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ym_bo.gpu_va >> 32),
                Kt, Nt, fl
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_g16, (Nt + 3u) / 4u, 6u, 1, 128, 1, 1, ud_g, 11);
            gfx_bo_t *res_g[6] = { &k_g16.code_bo, &w_bo, &ptrs_bo, &meta_bo, &xm_bo, &ym_bo };
            double ms_g = 0.0;
            int r_g = gfx_submit_and_wait(dev, &ib_bo, &ib, res_g, 6, &ms_g);
            const float *ymp = (const float *)ym_bo.cpu_ptr;
            double max_g = 0.0;
            for (uint32_t g = 0; g < 5u; ++g) {
                uint32_t *gm = mp + g * stride_u32;
                uint32_t e = gm[0], cnt = gm[1];
                for (uint32_t j = 0; j < cnt; ++j) {
                    uint32_t ts = gm[4u + j];
                    uint32_t xidx = is64 ? ts : (ts >> 3);
                    for (uint32_t n = 0; n < N; ++n) {
                        double ref = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            ref += (double)f16_to_f32(xmp[xidx * K + k]) * w_lut2[((size_t)e * K + k) * N + n];
                        }
                        double d = fabs((double)ymp[ts * N + n] - ref);
                        if (d > max_g) max_g = d;
                    }
                }
            }
            bool okg = (r_g == 0 && max_g < 5e-3);
            printf("[lut2:grouped16_%s] K=%u N=%u | %.3f ms | max_abs_err=%.4g %s\n",
                   is64 ? "64B" : "128B_b30", K, N, ms_g, max_g, okg ? "[PASS]" : "[FAIL]");
            if (!okg) rc = 2;
        }

        if (pk16_elf) {
            gfx_kernel_t k_lpk;
            if (gfx_kernel_load_elf(dev, pk16_elf, "exl3_lut2_gemm_pk16", 80, 48, 13, 10240, &k_lpk) != 0) return 1;
            k_lpk.needs_tgid_y = true;
            gfx_bo_t bm_bo;
            if (gfx_bo_alloc(dev, 4u * 512u, false, &bm_bo) != 0) return 1;
            const uint32_t cnts[2] = { 24u, 56u };
            for (int ti = 0; ti < 2; ++ti) {
                bool b30 = (ti == 0);
                uint32_t cnt = cnts[ti];
                memset(bm_bo.cpu_ptr, 0, 4u * 512u);
                memset(ym_bo.cpu_ptr, 0, 128u * N * sizeof(float));
                uint32_t *bm = (uint32_t *)bm_bo.cpu_ptr;
                for (uint32_t g = 0; g < 2u; ++g) {
                    uint32_t *gm = bm + g * 128u;
                    gm[0] = (g == 0u) ? 3u : 5u;
                    gm[1] = cnt;
                    for (uint32_t j = 0; j < cnt; ++j) gm[4u + j] = g * 64u + j;
                }
                uint32_t fl = 2u | 0xA0000000u | (b30 ? 0x40000000u : 0u);
                uint32_t ud_p[13] = {
                    (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                    (uint32_t)(bm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(bm_bo.gpu_va >> 32),
                    (uint32_t)(xm_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(xm_bo.gpu_va >> 32),
                    (uint32_t)(ym_bo.gpu_va & 0xFFFFFFFFu),   (uint32_t)(ym_bo.gpu_va >> 32),
                    Kt, Nt, fl, 0u, 3u
                };
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k_lpk, Nt / 4u, 3u, 1, 128, 1, 1, ud_p, 13);
                gfx_bo_t *res_p[6] = { &k_lpk.code_bo, &w_bo, &ptrs_bo, &bm_bo, &xm_bo, &ym_bo };
                double ms_p = 0.0;
                int r_p = gfx_submit_and_wait(dev, &ib_bo, &ib, res_p, 6, &ms_p);
                const float *ymp = (const float *)ym_bo.cpu_ptr;
                double max_p = 0.0;
                for (uint32_t g = 0; g < 2u; ++g) {
                    uint32_t *gm = bm + g * 128u;
                    uint32_t e = gm[0];
                    for (uint32_t j = 0; j < cnt; ++j) {
                        uint32_t ts = gm[4u + j];
                        uint32_t xidx = b30 ? (ts >> 3) : ts;
                        for (uint32_t n = 0; n < N; ++n) {
                            double ref = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                ref += (double)f16_to_f32(xmp[xidx * K + k]) * w_lut2[((size_t)e * K + k) * N + n];
                            }
                            double d = fabs((double)ymp[ts * N + n] - ref);
                            if (d > max_p) max_p = d;
                        }
                    }
                }
                bool okp = (r_p == 0 && max_p < 5e-3);
                printf("[lut2:pk16_c%u%s] K=%u N=%u | %.3f ms | max_abs_err=%.4g %s\n",
                       cnt, b30 ? "_b30" : "", K, N, ms_p, max_p, okp ? "[PASS]" : "[FAIL]");
                if (!okp) rc = 2;
            }
            gfx_bo_free(&bm_bo);
            gfx_kernel_free(&k_lpk);
        }
        free(w_exl3); free(w_lut2);
        gfx_bo_free(&ym_bo); gfx_bo_free(&xm_bo); gfx_bo_free(&meta_bo);
        gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&ptrs_bo); gfx_bo_free(&w_bo);
    }

    /* Real-scale M=1 A/B microbench: K=2304, N=1152, 8 experts (5.31 MB K=2) — exact v3 vs LUT2 */
    {
        const uint32_t K = 2304u, N = 1152u, Kt = K / 16u, Nt = N / 16u;
        const size_t exp_bytes = (size_t)Kt * Nt * 64u;
        gfx_bo_t w_bo, ptrs_bo, ridx_bo, x_bo, y_bo;
        if (gfx_bo_alloc(dev, 8u * exp_bytes, false, &w_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * sizeof(uint64_t), false, &ptrs_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * sizeof(uint32_t), false, &ridx_bo) == 0 &&
            gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) == 0 &&
            gfx_bo_alloc(dev, 8u * N * sizeof(float), false, &y_bo) == 0) {
            uint64_t *pp = (uint64_t *)ptrs_bo.cpu_ptr;
            uint32_t *ri = (uint32_t *)ridx_bo.cpu_ptr;
            for (uint32_t s = 0; s < 8u; ++s) { pp[s] = w_bo.gpu_va + (uint64_t)s * exp_bytes; ri[s] = s; }
            uint32_t ud[12] = {
                (uint32_t)(ptrs_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ptrs_bo.gpu_va >> 32),
                (uint32_t)(ridx_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(ridx_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
                (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(y_bo.gpu_va >> 32),
                Kt, Nt, 2u | 0xC0000000u, K
            };
            const int iters = 16;
            double ms_v3 = 0.0, ms_l2 = 0.0;
            pm4_ib_t ib;
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_v3, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud, 12);
            gfx_bo_t *r1[6] = { &k_v3.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
            gfx_submit_and_wait(dev, &ib_bo, &ib, r1, 6, &ms_v3);

            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_lut, (Nt + 3u) / 4u, 8u, 1, 128, 1, 1, ud, 12);
            gfx_bo_t *r2[6] = { &k_lut.code_bo, &w_bo, &ptrs_bo, &ridx_bo, &x_bo, &y_bo };
            gfx_submit_and_wait(dev, &ib_bo, &ib, r2, 6, &ms_l2);

            double mb = (double)(8u * exp_bytes) / (1024.0 * 1024.0);
            double t_v3 = ms_v3 / iters, t_l2 = ms_l2 / iters;
            printf("[lut2:bench_2304x1152] exact_v3=%.3fms (%.1f GB/s) vs lut2=%.3fms (%.1f GB/s) | speedup=%.2fx\n",
                   t_v3, mb / t_v3, t_l2, mb / t_l2, t_v3 / t_l2);
            gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&ridx_bo); gfx_bo_free(&ptrs_bo); gfx_bo_free(&w_bo);
        }
    }

    gfx_bo_free(&ib_bo);
    gfx_kernel_free(&k_g16); gfx_kernel_free(&k_lut); gfx_kernel_free(&k_v3); gfx_kernel_free(&k_rp);
    return rc;
}


/* Standalone GPU unit + microbench test for opt-in --fast-dense-nvfp4 (FP8 -> Block-16 NVFP4) */
static int run_dense_nvfp4_test(gfx_device_t *dev, const char *nv4_elf, const char *fp8_elf) {
    gfx_kernel_t k_rp, k_qkvg;
    if (gfx_kernel_load_elf(dev, nv4_elf, "fp8_to_nvfp4_repack",     28, 32, 10,    0, &k_rp) != 0 ||
        gfx_kernel_load_elf(dev, nv4_elf, "nvfp4_qkvg_4desc_4row_m", 64, 48,  8, 2048, &k_qkvg) != 0) {
        return 1;
    }
    k_rp.needs_tgid_y = true;

    gfx_bo_t ib_bo;
    if (gfx_bo_alloc(dev, 65536, false, &ib_bo) != 0) return 1;
    int rc = 0;

    static const double fp4_mag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

    /* 1. Exact float64 correctness: fp8_to_nvfp4_repack + nvfp4_qkvg_4desc_4row_m (multi-x_slot, M=1 & M=4) */
    {
        const uint32_t K = 256u, Kb = K / 128u, N = 512u;
        const uint32_t d_rows[4]  = { 128u, 128u, 128u, 128u };
        const uint32_t d_slots[4] = { 0u, 1u, 2u, 0u };
        gfx_bo_t w_fp8_bo, s_fp8_bo, w_fp4_bo, s_nv4_bo, desc_bo, x_bo, y_bo;
        if (gfx_bo_alloc(dev, (size_t)N * K, false, &w_fp8_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)(N / 128u) * Kb * sizeof(float), false, &s_fp8_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)N * (K / 2u), false, &w_fp4_bo) != 0 ||
            gfx_bo_alloc(dev, (size_t)N * (K / 16u), false, &s_nv4_bo) != 0 ||
            gfx_bo_alloc(dev, 4u * 32u, false, &desc_bo) != 0 ||
            gfx_bo_alloc(dev, 3u * 4u * K * sizeof(uint16_t), false, &x_bo) != 0 ||
            gfx_bo_alloc(dev, 4u * N * sizeof(float), false, &y_bo) != 0) return 1;

        uint8_t *wfp8 = (uint8_t *)w_fp8_bo.cpu_ptr;
        uint32_t seed = 0x76543219u;
        for (uint32_t i = 0; i < N * K; ++i) {
            seed = seed * 1664525u + 1013904223u;
            /* Bias toward realistic normal attention weights (~[-1.5, +1.5] FP8 * scale 0.05) */
            uint8_t b = (uint8_t)((seed >> 24) & 0xBFu); /* exp <= 7 */
            if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;
            wfp8[i] = b;
        }
        float *sfp8 = (float *)s_fp8_bo.cpu_ptr;
        for (uint32_t i = 0; i < (N / 128u) * Kb; ++i) sfp8[i] = 0.04f + 0.015f * (float)(i & 3u);

        /* Run GPU repack */
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        uint32_t ud_rp[10] = {
            (uint32_t)(w_fp8_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_fp8_bo.gpu_va >> 32),
            (uint32_t)(s_fp8_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_fp8_bo.gpu_va >> 32),
            (uint32_t)(w_fp4_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_fp4_bo.gpu_va >> 32),
            (uint32_t)(s_nv4_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_nv4_bo.gpu_va >> 32),
            Kb, N
        };
        pm4_dispatch_kernel(&ib, &k_rp, N, Kb, 1, 32, 1, 1, ud_rp, 10);
        gfx_bo_t *res_rp[5] = { &k_rp.code_bo, &w_fp8_bo, &s_fp8_bo, &w_fp4_bo, &s_nv4_bo };
        double ms_rp = 0.0;
        int r_rp = gfx_submit_and_wait(dev, &ib_bo, &ib, res_rp, 5, &ms_rp);

        /* Verify repacked NVFP4 weights cosine vs exact FP8 in float64 */
        const uint8_t *wfp4 = (const uint8_t *)w_fp4_bo.cpu_ptr;
        const uint8_t *snv4 = (const uint8_t *)s_nv4_bo.cpu_ptr;
        double w_dot = 0.0, w_na = 0.0, w_nb = 0.0;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t k = 0; k < K; ++k) {
                double wf = (double)fp8_e4m3fn_to_f32_c2(wfp8[r * K + k]) * (double)sfp8[(r / 128u) * Kb + (k / 128u)];
                uint8_t byte = wfp4[r * (K / 2u) + (k / 2u)];
                uint8_t nib  = (k & 1u) ? (byte >> 4) : (byte & 0xFu);
                double mag = fp4_mag[nib & 7u];
                double qv  = ((nib & 8u) ? -mag : mag) * (double)fp8_e4m3fn_to_f32_c2(snv4[r * (K / 16u) + (k / 16u)]) * (1.0 / 256.0);
                w_dot += wf * qv; w_na += wf * wf; w_nb += qv * qv;
            }
        }
        double w_cos = w_dot / sqrt(w_na * w_nb);
        bool ok_rp = (r_rp == 0 && w_cos > 0.990);
        printf("[nv4:repack] N=%u K=%u | %.3f ms | weight_cos_vs_fp8=%.6f %s\n",
               N, K, ms_rp, w_cos, ok_rp ? "[PASS]" : "[FAIL]");
        if (!ok_rp) rc = 2;

        /* Test nvfp4_qkvg_4desc_4row_m for M=1 & M=4 with multi-x_slot {0,1,2,0} */
        const uint32_t Ms[2] = { 1u, 4u };
        for (int mi = 0; mi < 2; ++mi) {
            uint32_t M = Ms[mi];
            uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
            for (uint32_t sl = 0; sl < 3u; ++sl) {
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t k = 0; k < K; ++k) {
                        xp[(sl * M + m) * K + k] = f32_to_f16(sinf((float)(k + m * 19u + sl * 61u) * 0.08f) * (0.4f + 0.3f * (float)sl));
                    }
                }
            }
            memset(y_bo.cpu_ptr, 0, (size_t)M * N * sizeof(float));
            struct { uint64_t w_va, scale_va, y_va; uint32_t row_start, row_count; } *descs = desc_bo.cpu_ptr;
            uint32_t roff = 0;
            for (uint32_t d = 0; d < 4u; ++d) {
                descs[d].w_va      = w_fp4_bo.gpu_va + (uint64_t)roff * (K / 2u);
                descs[d].scale_va  = s_nv4_bo.gpu_va + (uint64_t)roff * (K / 16u);
                descs[d].y_va      = y_bo.gpu_va     + (uint64_t)roff * M * sizeof(float);
                descs[d].row_start = roff | (d_slots[d] << 30);
                descs[d].row_count = d_rows[d];
                roff += d_rows[d];
            }
            uint32_t ud4[8] = {
                (uint32_t)(desc_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(desc_bo.gpu_va >> 32),
                (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu),    (uint32_t)(x_bo.gpu_va >> 32),
                K / 16u, N, M, 0x3B800000u /* 1/256 */
            };
            pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
            pm4_dispatch_kernel(&ib, &k_qkvg, (N + 15u) / 16u, 1, 1, 128, 1, 1, ud4, 8);
            gfx_bo_t *res_q[6] = { &k_qkvg.code_bo, &desc_bo, &x_bo, &w_fp4_bo, &s_nv4_bo, &y_bo };
            double ms_q = 0.0;
            int r_q = gfx_submit_and_wait(dev, &ib_bo, &ib, res_q, 6, &ms_q);
            const float *yp = (const float *)y_bo.cpu_ptr;
            double max_nv = 0.0, y_dot = 0.0, y_na = 0.0, y_nb = 0.0;
            roff = 0;
            for (uint32_t d = 0; d < 4u; ++d) {
                const float *yd = yp + (size_t)roff * M;
                const uint16_t *xs = xp + (size_t)d_slots[d] * M * K;
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t lr = 0; lr < d_rows[d]; ++lr) {
                        uint32_t gr = roff + lr;
                        double acc_nv = 0.0, acc_fp8 = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            double xv = (double)f16_to_f32(xs[m * K + k]);
                            uint8_t byte = wfp4[gr * (K / 2u) + (k / 2u)];
                            uint8_t nib  = (k & 1u) ? (byte >> 4) : (byte & 0xFu);
                            double mag   = fp4_mag[nib & 7u];
                            double qv    = ((nib & 8u) ? -mag : mag) * (double)fp8_e4m3fn_to_f32_c2(snv4[gr * (K / 16u) + (k / 16u)]) * (1.0 / 256.0);
                            double wf    = (double)fp8_e4m3fn_to_f32_c2(wfp8[gr * K + k]) * (double)sfp8[(gr / 128u) * Kb + (k / 128u)];
                            acc_nv  += qv * xv;
                            acc_fp8 += wf * xv;
                        }
                        double g = (double)yd[m * d_rows[d] + lr];
                        double err = fabs(g - acc_nv);
                        if (err > max_nv) max_nv = err;
                        y_dot += g * acc_fp8; y_na += g * g; y_nb += acc_fp8 * acc_fp8;
                    }
                }
                roff += d_rows[d];
            }
            double y_cos = y_dot / sqrt(y_na * y_nb);
            bool okq = (r_q == 0 && max_nv < 5e-3 && y_cos > 0.990);
            printf("[nv4:qkvg_xslot] M=%u K=%u | %.3f ms | nv4_err=%.4g cos_vs_fp8=%.6f %s\n",
                   M, K, ms_q, max_nv, y_cos, okq ? "[PASS]" : "[FAIL]");
            if (!okq) rc = 2;
        }
        gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&desc_bo);
        gfx_bo_free(&s_nv4_bo); gfx_bo_free(&w_fp4_bo); gfx_bo_free(&s_fp8_bo); gfx_bo_free(&w_fp8_bo);
    }

    /* 2. Real-scale M=1 QKVG A/B microbench: 8192 x 2304 FP8 (18.9 MB) vs NVFP4 (10.6 MB) */
    if (fp8_elf) {
        gfx_kernel_t k_fp8;
        if (gfx_kernel_load_elf(dev, fp8_elf, "block_fp8_qkvg_4desc_4row_m", 64, 48, 7, 1024, &k_fp8) == 0) {
            const uint32_t K = 2304u, N = 8192u;
            gfx_bo_t w_bo, s_bo, d_bo, x_bo, y_bo;
            if (gfx_bo_alloc(dev, (size_t)N * K, false, &w_bo) == 0 &&
                gfx_bo_alloc(dev, (size_t)N * (K / 16u), false, &s_bo) == 0 &&
                gfx_bo_alloc(dev, 4u * 32u, false, &d_bo) == 0 &&
                gfx_bo_alloc(dev, K * sizeof(uint16_t), false, &x_bo) == 0 &&
                gfx_bo_alloc(dev, N * sizeof(float), false, &y_bo) == 0) {
                struct { uint64_t w_va, scale_va, y_va; uint32_t row_start, row_count; } *descs = d_bo.cpu_ptr;
                const uint32_t rows[4] = { 3072u, 1024u, 1024u, 3072u };
                uint32_t ro = 0;
                for (int d = 0; d < 4; ++d) {
                    descs[d].w_va = w_bo.gpu_va + (uint64_t)ro * K;
                    descs[d].scale_va = s_bo.gpu_va;
                    descs[d].y_va = y_bo.gpu_va + (uint64_t)ro * 4u;
                    descs[d].row_start = ro; descs[d].row_count = rows[d];
                    ro += rows[d];
                }
                const int iters = 16;
                double ms_f8 = 0.0, ms_n4 = 0.0;
                pm4_ib_t ib;
                uint32_t ud8[7] = { (uint32_t)d_bo.gpu_va, (uint32_t)(d_bo.gpu_va >> 32), (uint32_t)x_bo.gpu_va, (uint32_t)(x_bo.gpu_va >> 32), K / 128u, N, 1u };
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_fp8, N / 16u, 1, 1, 128, 1, 1, ud8, 7);
                gfx_bo_t *r1[6] = { &k_fp8.code_bo, &d_bo, &x_bo, &w_bo, &s_bo, &y_bo };
                gfx_submit_and_wait(dev, &ib_bo, &ib, r1, 6, &ms_f8);

                ro = 0;
                for (int d = 0; d < 4; ++d) {
                    descs[d].w_va = w_bo.gpu_va + (uint64_t)ro * (K / 2u);
                    descs[d].scale_va = s_bo.gpu_va + (uint64_t)ro * (K / 16u);
                    ro += rows[d];
                }
                uint32_t ud4[8] = { (uint32_t)d_bo.gpu_va, (uint32_t)(d_bo.gpu_va >> 32), (uint32_t)x_bo.gpu_va, (uint32_t)(x_bo.gpu_va >> 32), K / 16u, N, 1u, 0x3B800000u };
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                for (int it = 0; it < iters; ++it) pm4_dispatch_kernel(&ib, &k_qkvg, N / 16u, 1, 1, 128, 1, 1, ud4, 8);
                gfx_bo_t *r2[6] = { &k_qkvg.code_bo, &d_bo, &x_bo, &w_bo, &s_bo, &y_bo };
                gfx_submit_and_wait(dev, &ib_bo, &ib, r2, 6, &ms_n4);

                double t8 = ms_f8 / iters, t4 = ms_n4 / iters;
                printf("[nv4:bench_qkvg_8192x2304] fp8=%.3fms (%.1f GB/s) vs nvfp4=%.3fms (%.1f GB/s) | speedup=%.2fx\n",
                       t8, 18.0 / t8, t4, 10.125 / t4, t8 / t4);
                gfx_bo_free(&y_bo); gfx_bo_free(&x_bo); gfx_bo_free(&d_bo); gfx_bo_free(&s_bo); gfx_bo_free(&w_bo);
            }
            gfx_kernel_free(&k_fp8);
        }
    }

    gfx_bo_free(&ib_bo);
    gfx_kernel_free(&k_qkvg); gfx_kernel_free(&k_rp);
    return rc;
}


/* U15: Measure-first RSRC1_GFX1033 (MEM_ORDERED=0, WGP_MODE=1) & dummy-LDS occupancy sweep */
static int run_rsrc1_sweep(gfx_device_t *dev, const char *fp8_elf_path) {
    gfx_kernel_t k_fp8;
    if (gfx_kernel_load_elf(dev, fp8_elf_path, "block_fp8_gemv_lut", 32, 40, 10, 0, &k_fp8) != 0) {
        fprintf(stderr, "[rsrc1_sweep] failed to load block_fp8_gemv_lut from %s\n", fp8_elf_path);
        return 1;
    }
    const uint32_t K = 2304u, N = 8192u, Kb = K / 128u, Nb = (N + 127u) / 128u;
    const size_t w_bytes = (size_t)N * K;
    const size_t s_bytes = (size_t)Nb * Kb * sizeof(float);
    const size_t x_bytes = (size_t)K * sizeof(uint16_t);
    const size_t y_bytes = (size_t)N * sizeof(float);
    gfx_bo_t w_bo, s_bo, x_bo, y_bo, ib_bo;
    if (gfx_bo_alloc(dev, w_bytes, false, &w_bo) != 0 ||
        gfx_bo_alloc(dev, s_bytes, false, &s_bo) != 0 ||
        gfx_bo_alloc(dev, x_bytes, false, &x_bo) != 0 ||
        gfx_bo_alloc(dev, y_bytes, false, &y_bo) != 0 ||
        gfx_bo_alloc(dev, 65536,   false, &ib_bo) != 0) {
        fprintf(stderr, "[rsrc1_sweep] BO alloc failed\n");
        gfx_kernel_free(&k_fp8);
        return 1;
    }
    memset(w_bo.cpu_ptr, 0x38, w_bytes); /* 1.0 in OCP FP8 E4M3 */
    float *sc = (float *)s_bo.cpu_ptr;
    for (size_t i = 0; i < (size_t)Nb * Kb; ++i) sc[i] = 1.0f;
    uint16_t *xp = (uint16_t *)x_bo.cpu_ptr;
    for (uint32_t i = 0; i < K; ++i) xp[i] = 0x3C00u; /* 1.0f in FP16 */

    struct { const char *label; uint32_t xor_mask; uint32_t dummy_lds; } cfgs[6] = {
        { "baseline (MO=1,WGP=0,lds=0)",    0u, 0u },
        { "MEM_ORDERED=0",                  RSRC1_MEM_ORDERED_BIT, 0u },
        { "WGP_MODE=1",                     RSRC1_WGP_MODE_BIT, 0u },
        { "MEM_ORDERED=0+WGP_MODE=1",       RSRC1_MEM_ORDERED_BIT | RSRC1_WGP_MODE_BIT, 0u },
        { "dummy_lds=16384 (cap occ)",      0u, 16384u },
        { "dummy_lds=32768 (4w/SIMD cap)",  0u, 32768u }
    };
    uint32_t ud[10] = {
        (uint32_t)(w_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(w_bo.gpu_va >> 32),
        (uint32_t)(s_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(s_bo.gpu_va >> 32),
        (uint32_t)(x_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(x_bo.gpu_va >> 32),
        (uint32_t)(y_bo.gpu_va & 0xFFFFFFFFu), (uint32_t)(y_bo.gpu_va >> 32),
        Kb, N
    };
    gfx_bo_t *res[5] = { &k_fp8.code_bo, &w_bo, &s_bo, &x_bo, &y_bo };
    const int iters = 16;
    printf("[U15 rsrc1_sweep] block_fp8_gemv_lut (0-LDS SWAR, N=%u, K=%u, %.2f MB/iter):\n",
           N, K, (double)w_bytes / 1e6);
    int rc = 0;
    for (int c = 0; c < 6; ++c) {
        k_fp8.rsrc1_xor_mask = cfgs[c].xor_mask;
        k_fp8.lds_bytes      = cfgs[c].dummy_lds;
        memset(y_bo.cpu_ptr, 0, y_bytes);
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
        for (int it = 0; it < iters; ++it) {
            pm4_dispatch_kernel_vmem(&ib, &k_fp8, (N + 15u) / 16u, 1, 1, 128, 1, 1, ud, 10);
        }
        double ms = 0.0;
        /* Warmup + timed */
        if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms) != 0 ||
            gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms) != 0) {
            fprintf(stderr, "[rsrc1_sweep] submit failed for %s\n", cfgs[c].label);
            rc = 1;
            break;
        }
        float *yp = (float *)y_bo.cpu_ptr;
        float max_err = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            float e = fabsf(yp[i] - (float)K);
            if (e > max_err) max_err = e;
        }
        double ms_per = ms / (double)iters;
        double gbps = ((double)w_bytes / 1e9) / (ms_per / 1e3);
        printf("  %-32s : %.4f ms/iter | %.2f GB/s | y0=%.2f exp=%u max_err=%.2e\n",
               cfgs[c].label, ms_per, gbps, yp[0], K, max_err);
        if (max_err > 1e-2f) rc = 1;
    }
    gfx_bo_free(&ib_bo); gfx_bo_free(&y_bo); gfx_bo_free(&x_bo);
    gfx_bo_free(&s_bo);  gfx_bo_free(&w_bo);
    gfx_kernel_free(&k_fp8);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s bw        <bw_slc_bench.bin> [size_mb=256] [iters=16]\n"
                        "  %s gemv      <exl3_mcg_gemv.bin> <test_vectors.bin>\n"
                        "  %s fp8       <block_fp8_gemv.bin> <test_fp8.bin>\n"
                        "  %s nvfp4     <nvfp4_gemv.bin> <test_nvfp4.bin>\n"
                        "  %s attn      <flash_attn_swa_gqa.elf> <test_attn.bin>\n"
                        "  %s loopops   <inkling2_loop_ops.elf> <flash_attn_swa_gqa.elf>\n"
                        "  %s decodeops <inkling2_decode_ops.elf>\n"
                        "  %s peak      <peak_tflops_bench.elf> [outer_iters=512]\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    gfx_device_t dev;
    if (gfx_device_open(&dev, NULL) != 0) {
        return 1;
    }

    int rc = 1;
    if (strcmp(argv[1], "bw") == 0) {
        size_t mb = (argc >= 4) ? (size_t)strtoull(argv[3], NULL, 10) : 256;
        uint32_t iters = (argc >= 5) ? (uint32_t)strtoul(argv[4], NULL, 10) : 16;
        rc = run_bw_bench(&dev, argv[2], mb, iters);
    } else if (strcmp(argv[1], "gemv") == 0 && argc >= 4) {
        rc = run_gemv_test(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "fp8") == 0 && argc >= 4) {
        rc = run_fp8_test(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "nvfp4") == 0 && argc >= 4) {
        rc = run_nvfp4_test(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "attn") == 0 && argc >= 4) {
        rc = run_attn_test(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "loopops") == 0 && argc >= 4) {
        rc = run_loopops_test(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "decodeops") == 0) {
        rc = run_decodeops_test(&dev, argv[2]);
    } else if (strcmp(argv[1], "peak") == 0) {
        uint32_t outer = (argc >= 4) ? (uint32_t)strtoul(argv[3], NULL, 10) : 512u;
        rc = run_peak_bench(&dev, argv[2], outer);
    } else if (strcmp(argv[1], "userptr") == 0 && argc >= 4) {
        rc = run_userptr_probe(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "trellis_c2") == 0 && argc >= 4) {
        rc = run_trellis_c2_test(&dev, argv[2], argv[3], argc >= 5 ? argv[4] : NULL);
    } else if (strcmp(argv[1], "prefill_unit") == 0 && argc >= 4) {
        rc = run_prefill_unit(&dev, argv[2], argv[3]);
    } else if (strcmp(argv[1], "attn_rel") == 0) {
        rc = run_attn_rel_test(&dev, argv[2]);
    } else if (strcmp(argv[1], "rel_bias") == 0) {
        rc = run_rel_bias_test(&dev, argv[2]);
    } else if (strcmp(argv[1], "lut3_test") == 0) {
        rc = run_lut3_test(&dev, argv[2], argc >= 4 ? argv[3] : NULL);
    } else if (strcmp(argv[1], "lut2_test") == 0) {
        rc = run_lut2_test(&dev, argv[2], argc >= 4 ? argv[3] : NULL);
    } else if (strcmp(argv[1], "dense_nvfp4") == 0) {
        rc = run_dense_nvfp4_test(&dev, argv[2], argc >= 4 ? argv[3] : NULL);
    } else if (strcmp(argv[1], "bf16_tiled") == 0) {
        rc = run_bf16_tiled_test(&dev, argv[2]);
    } else if (strcmp(argv[1], "rsrc1_sweep") == 0) {
        rc = run_rsrc1_sweep(&dev, argv[2]);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    }

    gfx_device_close(&dev);
    return rc;
}
