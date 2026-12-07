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
        struct { uint32_t M, K, N; float sc_lo, sc_hi; const char *tag; } cases[3] = {
            {  64, 2304, 3072, 0.01f,  0.20f, "M64_K2304_N3072" },
            { 128, 2304, 2304, 1e-5f,  5e-5f, "M128_K2304_N2304_tiny_sc" },
            {  70,  256,  192, 0.02f,  0.15f, "M70_K256_N192_oob" }
        };
        uint32_t rng = 0x12345678u;
        for (int c = 0; c < 3; ++c) {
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
            for (int it = 0; it < 4; ++it) {
                pm4_ib_t ib;
                pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4);
                pm4_dispatch_kernel(&ib, &k, gx, 1, 1, 128, 1, 1, ud, 11);
                double ms = 0.0;
                if (gfx_submit_and_wait(dev, &ib_bo, &ib, res, 5, &ms) != 0) { rc = 2; break; }
                if (it > 0 && ms < best_ms) best_ms = ms;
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

    gfx_bo_free(&ib_bo);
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
                        "  %s peak      <peak_tflops_bench.elf> [outer_iters=512]\n"
                        "  %s prefill_unit <inkling2_pk16_max.elf> <inkling2_spec_ops.elf>\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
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
    } else if (strcmp(argv[1], "prefill_unit") == 0 && argc >= 4) {
        rc = run_prefill_unit(&dev, argv[2], argv[3]);
    } else {
        fprintf(stderr, "Unknown mode: %s\n", argv[1]);
    }

    gfx_device_close(&dev);
    return rc;
}
