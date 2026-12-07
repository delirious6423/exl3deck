/*
 * inkling2_engine.c — Milestone 4 12 GB Memory Planner, Gaussian LUT, & Sampler
 */

#include "inkling2_engine.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

ik2_mem_plan_t ik2_plan_memory(uint32_t max_ctx, bool use_dflash2, bool use_vision) {
    ik2_mem_plan_t p;
    memset(&p, 0, sizeof(p));

    /* Static weights from grant-ai/Inkling-2-Mini-EXL3 (bytes) */
    size_t experts_and_dense = (size_t)(8.14 * 1e9 + 1.42 * 1e9 + 0.04 * 1e9); /* 9.60 GB */
    size_t vision_b          = use_vision  ? (16ull * 1024ull * 1024ull) : 0u; /* streamed layer-by-layer <= 16 MiB staging */
    size_t dflash2_b         = use_dflash2 ? (size_t)(0.30 * 1e9) : 0u;
    p.weights_bytes = experts_and_dense + vision_b + dflash2_b;

    /*
     * 48 virtual layers: 5 of every 6 layers are SWA (capped at 1024 tokens),
     * 1 of every 6 layers is full attention (up to max_ctx tokens).
     * -> 40 SWA virtual layers, 8 full-attention virtual layers.
     * FP8 E4M3FN KV cache: K + V = 2 * 8 KV heads * 128 head_dim * 1 byte = 2048 B/tok/layer
     * + per-token (k_scale, v_scale) = 8 KV heads * 8 B = 64 B/tok/layer -> 2112 B/tok/layer.
     */
    uint32_t swa_toks = (max_ctx < IK2_SWA_WINDOW) ? max_ctx : IK2_SWA_WINDOW;
    size_t bytes_per_tok_layer = (size_t)(2u * IK2_KV_HEADS * IK2_HEAD_DIM + IK2_KV_HEADS * 8u);
    p.kv_cache_bytes = (size_t)40u * (size_t)swa_toks * bytes_per_tok_layer +
                       (size_t)8u  * (size_t)max_ctx  * bytes_per_tok_layer;

    /* 8 full-attention virtual layers x 3-tap history x 2 (K,V) x 1024 FP32 + cross-pass residuals */
    p.conv_state_bytes = (size_t)8u * 3u * 2u * (IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float) +
                         (size_t)4u * IK2_HIDDEN_DIM * sizeof(float);

    /* Activation scratch + M=8 verify buffers + PM4 IB ring + 1 KB Gauss LUT */
    p.scratch_bytes = 256ull * 1024ull * 1024ull;

    p.total_bytes = p.weights_bytes + p.kv_cache_bytes + p.conv_state_bytes + p.scratch_bytes;
    /* Leave at least 512 MiB headroom inside 12 GiB for kernel/DRM tables */
    p.fits_12gb = (p.total_bytes <= (IK2_MAX_RAM_BUDGET_BYTES - 512ull * 1024ull * 1024ull));
    return p;
}

/* Acklam inverse normal CDF (exact match to ref_milestone3.py) */
void ik2_build_gauss_lut_256(float out_lut[IK2_GAUSS_LUT_SIZE]) {
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
         3.754408661907416e+00
    };
    const double plow = 0.02425;
    const double phigh = 1.0 - plow;

    for (uint32_t i = 0; i < IK2_GAUSS_LUT_SIZE; ++i) {
        double p = ((double)i + 0.5) / 256.0;
        double x;
        if (p < plow) {
            double q = sqrt(-2.0 * log(p));
            x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
        } else if (p <= phigh) {
            double q = p - 0.5;
            double r = q * q;
            x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
                (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
        } else {
            double q = sqrt(-2.0 * log(1.0 - p));
            x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
                 ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
        }
        out_lut[i] = (float)x;
    }
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

typedef struct {
    float    prob;
    uint32_t id;
} ik2_prob_idx_t;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ik2_prob_idx_t *)a)->prob;
    float pb = ((const ik2_prob_idx_t *)b)->prob;
    if (pb > pa) return 1;
    if (pb < pa) return -1;
    return 0;
}

uint32_t ik2_sample_token(const float *logits, uint32_t vocab_size,
                          float temperature, float top_p, uint64_t *rng_state) {
    if (!logits || vocab_size == 0) return 0;

    /* Greedy fast path */
    if (temperature <= 1e-5f) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    float max_l = logits[0];
    for (uint32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }

    double sum = 0.0;
    ik2_prob_idx_t *items = (ik2_prob_idx_t *)malloc((size_t)vocab_size * sizeof(ik2_prob_idx_t));
    if (!items) {
        uint32_t best = 0;
        for (uint32_t i = 1; i < vocab_size; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }

    float inv_t = 1.0f / temperature;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        double p = exp((double)((logits[i] - max_l) * inv_t));
        items[i].prob = (float)p;
        items[i].id = i;
        sum += p;
    }

    uint32_t limit = vocab_size;
    double sample_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        qsort(items, (size_t)vocab_size, sizeof(ik2_prob_idx_t), cmp_prob_desc);
        double target = (double)top_p * sum;
        double cum = 0.0;
        limit = 0;
        for (uint32_t i = 0; i < vocab_size; ++i) {
            cum += (double)items[i].prob;
            limit = i + 1u;
            if (cum >= target) break;
        }
        sample_sum = cum;
    }

    uint64_t fallback_rng = 0x9E3779B97F4A7C15ull;
    uint64_t *rng_p = rng_state ? rng_state : &fallback_rng;
    double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * sample_sum;
    double cdf = 0.0;
    uint32_t chosen = items[limit - 1u].id;
    for (uint32_t i = 0; i < limit; ++i) {
        cdf += (double)items[i].prob;
        if (cdf >= u) {
            chosen = items[i].id;
            break;
        }
    }
    free(items);
    return chosen;
}
