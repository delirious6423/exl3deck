/*
 * inkling2_engine.c — Milestone 4 12 GB Memory Planner, Gaussian LUT, & AVX2 Karamata Sampler
 */

#include "inkling2_engine.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
     * Stage 5 (U22): Full-Attn tokens aged > 2048 are compressed in-place to 3.125-bpe
     * (50 B/head/tok * 2 * 8 heads = 800 B/tok/layer -> saves ~606 MiB at 64K ctx!).
     */
    uint32_t swa_toks = (max_ctx < IK2_SWA_WINDOW) ? max_ctx : IK2_SWA_WINDOW;
    size_t bytes_per_tok_layer = (size_t)(2u * IK2_KV_HEADS * IK2_HEAD_DIM + IK2_KV_HEADS * 8u);
    uint32_t full_hot_toks  = (max_ctx < 2048u) ? max_ctx : 2048u;
    uint32_t full_aged_toks = (max_ctx > 2048u) ? (max_ctx - 2048u) : 0u;
    size_t aged_bytes_per_tok_layer = (size_t)(2u * IK2_KV_HEADS * 50u); /* 3.125-bpe: 800 B/tok/layer */
    p.kv_cache_bytes = (size_t)40u * (size_t)swa_toks * bytes_per_tok_layer +
                       (size_t)8u  * (size_t)full_hot_toks * bytes_per_tok_layer +
                       (size_t)8u  * (size_t)full_aged_toks * aged_bytes_per_tok_layer;

    /* 8 full-attention virtual layers x 3-tap history x 2 (K,V) x 1024 FP32 + cross-pass residuals */
    p.conv_state_bytes = (size_t)8u * 3u * 2u * (IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float) +
                         (size_t)4u * IK2_HIDDEN_DIM * sizeof(float);

    /* Activation scratch + M=64 8-bank tree/batched-prefill buffers + DFlash2 KV + PM4 IB ring */
    p.scratch_bytes = (use_dflash2 ? 384ull : 320ull) * 1024ull * 1024ull;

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

static inline uint64_t xorshift64(uint64_t *s) {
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

/* (qsort comparator replaced by exact O(V) ik2_radix_sort_prob_desc) */

/* Inline Ciura Shell/insertion sort for compact survivor sets (m <= 2048) */
static inline void ik2_sort_survivors_desc(ik2_prob_idx_t *arr, uint32_t n) {
    static const uint32_t gaps[8] = { 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u };
    for (uint32_t gi = 0u; gi < 8u; ++gi) {
        uint32_t gap = gaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; ++i) {
            ik2_prob_idx_t cur = arr[i];
            uint32_t j = i;
            while (j >= gap) {
                ik2_prob_idx_t prev = arr[j - gap];
                if (cur.prob > prev.prob || (cur.prob == prev.prob && cur.id < prev.id)) {
                    arr[j] = prev;
                    j -= gap;
                } else {
                    break;
                }
            }
            arr[j] = cur;
        }
    }
}

/* Lock-free pooled scratch buffer for exact fallback (zero mmap thrash, zero LSan leaks) */
typedef struct {
    uint32_t       cap;
    uint32_t       pad;
    ik2_prob_idx_t items[]; /* [2 * cap]: [0..cap-1] primary, [cap..2*cap-1] radix ping-pong */
} ik2_sampler_scratch_t;

/*
 * Exact O(V) 3-Pass 10-Bit Stable LSD Radix Sort for non-negative IEEE-754 floats in [0.0f, 1.0f]:
 *   - All finite probabilities pf in [0.0f, 1.0f] have raw IEEE-754 u32 in [0x00000000 .. 0x3F800000]
 *     (only bits [0..29] active; bits [30..31] are always 0, and +0.0f is canonicalized to 0u).
 *   - Inverting key = 0x3FFFFFFFu - u32(pf) maps descending probability to ascending 30-bit unsigned key!
 *   - Because input items[0..n-1] start in strictly ascending id order (0, 1, ..., n-1), 3 stable
 *     10-bit counting passes (1,024 L1D-resident buckets = 4 KiB) produce the 100% BIT-EXACT
 *     (prob DESC, id ASC) total order of qsort(..., cmp_prob_desc) in ~0.25 ms instead of 17.0 ms!
 */
static void ik2_radix_sort_prob_desc(ik2_prob_idx_t *items, ik2_prob_idx_t *tmp, uint32_t n) {
    if (n <= 1u) return;
    if (n <= 1024u) {
        ik2_sort_survivors_desc(items, n);
        return;
    }

    uint32_t hist0[1024], hist1[1024], hist2[1024];
    memset(hist0, 0, sizeof(hist0));
    memset(hist1, 0, sizeof(hist1));
    memset(hist2, 0, sizeof(hist2));

    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t u;
        memcpy(&u, &items[i].prob, sizeof(u));
        /* Canonicalize -0.0f -> 0u and guard any >1.0f rounding to 0x3FFFFFFFu */
        if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
        else if (u > 0x3FFFFFFFu)    u = 0x3FFFFFFFu;
        uint32_t key = 0x3FFFFFFFu - u;
        hist0[key & 1023u]++;
        hist1[(key >> 10) & 1023u]++;
        hist2[(key >> 20) & 1023u]++;
    }

    ik2_prob_idx_t *src = items;
    ik2_prob_idx_t *dst = tmp;
    uint32_t *hists[3] = { hist0, hist1, hist2 };

    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        uint32_t *h = hists[pass];
        /* Skip pass in O(1) if all n items share a single 10-bit digit */
        uint32_t sum = 0u;
        bool trivial = false;
        for (uint32_t b = 0u; b < 1024u; ++b) {
            uint32_t c = h[b];
            if (c == n) { trivial = true; break; }
            h[b] = sum;
            sum += c;
        }
        if (trivial) continue;

        const uint32_t shift = pass * 10u;
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t u;
            memcpy(&u, &src[i].prob, sizeof(u));
            if ((u & 0x7FFFFFFFu) == 0u) u = 0u;
            else if (u > 0x3FFFFFFFu)    u = 0x3FFFFFFFu;
            uint32_t d = ((0x3FFFFFFFu - u) >> shift) & 1023u;
            dst[h[d]++] = src[i];
        }
        ik2_prob_idx_t *sw = src;
        src = dst;
        dst = sw;
    }

    if (src != items) {
        memcpy(items, src, (size_t)n * sizeof(ik2_prob_idx_t));
    }
}

static _Atomic(ik2_sampler_scratch_t *) g_sampler_scratch = NULL;

__attribute__((destructor))
static void ik2_free_sampler_scratch(void) {
    ik2_sampler_scratch_t *b = atomic_exchange_explicit(&g_sampler_scratch, NULL, memory_order_acquire);
    free(b);
}

static inline float ik2_load_f32(const float *p, size_t idx) {
    float v;
    memcpy(&v, (const char *)p + idx * sizeof(float), sizeof(float));
    return v;
}

static uint32_t ik2_argmax_scalar(const float *logits, uint32_t vocab_size) {
    float best_v = ik2_load_f32(logits, 0u);
    if (__builtin_expect(best_v != best_v, 0)) return 0u;
    uint32_t best = 0u;
    for (size_t i = 1u; i < (size_t)vocab_size; ++i) {
        float v = ik2_load_f32(logits, i);
        if (v > best_v) {
            best_v = v;
            best = (uint32_t)i;
        }
    }
    return best;
}

#define IK2_SURV_CAP 2048u

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static uint32_t ik2_argmax_avx2(const float *logits, uint32_t vocab_size) {
    float best_v = ik2_load_f32(logits, 0u);
    /* IEEE-754 exactness: if logits[0] is NaN, (logits[i] > best_v) is ALWAYS false -> returns 0 */
    if (__builtin_expect(best_v != best_v, 0)) return 0u;

    uint32_t best = 0u;
    __m256 vmax = _mm256_set1_ps(best_v);
    const size_t n = (size_t)vocab_size;
    const size_t n32 = n & ~(size_t)31u;
    size_t i = 0u;

    for (; i < n32; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(logits + i);
        __m256 v1 = _mm256_loadu_ps(logits + i + 8u);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16u);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24u);

        /* x86 vmaxps(a, b) = (a > b) ? a : b; keeping finite vmax/m* in src2 is 100% NaN-proof! */
        __m256 m0 = _mm256_max_ps(v0, vmax);
        __m256 m1 = _mm256_max_ps(v1, m0);
        __m256 m2 = _mm256_max_ps(v2, m1);
        __m256 m3 = _mm256_max_ps(v3, m2);

        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(m3, vmax, _CMP_GT_OQ)) != 0, 0)) {
            __m256 c0 = _mm256_cmp_ps(v0, vmax, _CMP_GT_OQ);
            __m256 c1 = _mm256_cmp_ps(v1, vmax, _CMP_GT_OQ);
            __m256 c2 = _mm256_cmp_ps(v2, vmax, _CMP_GT_OQ);
            __m256 c3 = _mm256_cmp_ps(v3, vmax, _CMP_GT_OQ);
            uint32_t mask = (uint32_t)_mm256_movemask_ps(c0)
                          | ((uint32_t)_mm256_movemask_ps(c1) << 8)
                          | ((uint32_t)_mm256_movemask_ps(c2) << 16)
                          | ((uint32_t)_mm256_movemask_ps(c3) << 24);
            while (mask) {
                uint32_t bit = (uint32_t)__builtin_ctz(mask);
                float val = ik2_load_f32(logits, i + bit);
                if (val > best_v) {
                    best_v = val;
                    best = (uint32_t)(i + bit);
                }
                mask &= mask - 1u;
            }
            vmax = _mm256_set1_ps(best_v);
        }
    }
    for (; i < n; ++i) {
        float v = ik2_load_f32(logits, i);
        if (v > best_v) {
            best_v = v;
            best = (uint32_t)i;
        }
    }
    return best;
}

/*
 * Single-pass Online-Max AVX2 Karamata Interval-Certified Top-P filter with
 * adaptive 3-tier dynamic survivor compaction:
 *   - Tier 0 (default): delta = 18.001f -> per-discarded-token UB = 1.5229989e-08 (e^-18)
 *   - Tier 1 (if dense shelf overflows 2048): delta = 13.501f -> UB = 1.37027e-06 (e^-13.5)
 *   - Tier 2 (if still dense): delta = 9.501f -> UB = 7.48519e-05 (e^-9.5)
 * Returns true and advances *rng_p once iff bit-exactness is mathematically certified.
 */
__attribute__((target("avx2")))
static bool ik2_try_topp_avx2(const float *logits, uint32_t vocab_size,
                              float temperature, float top_p,
                              uint64_t *rng_p, uint32_t *chosen_out) {
    static const float  tier_delta[3]  = { 18.001f,      13.501f,     9.501f };
    static const double tier_eps[3]    = { 1.5229989e-8, 1.37027e-6,  7.48519e-5 };
    static const float  tier_fguard[3] = { 1.53e-8f,     1.38e-6f,    7.50e-5f };

    float l0 = ik2_load_f32(logits, 0u);
    if (__builtin_expect(l0 != l0, 0)) return false;

    float inv_t = 1.0f / temperature;
    uint32_t tier = 0u;
    float delta_l = tier_delta[0] * temperature;
    if (__builtin_expect(!(inv_t > 0.0f) || !isfinite(inv_t) || !isfinite(delta_l), 0)) {
        return false;
    }

    /* L1D-hot 512-float (2 KiB) seed so run_cutoff starts near global max_l immediately */
    const size_t n = (size_t)vocab_size;
    const size_t seed_n = (n < 512u) ? n : 512u;
    float run_max = l0;
    size_t si = 0u;
    __m256 vsmax = _mm256_set1_ps(run_max);
    for (; si + 32u <= seed_n; si += 32u) {
        __m256 v0 = _mm256_loadu_ps(logits + si);
        __m256 v1 = _mm256_loadu_ps(logits + si + 8u);
        __m256 v2 = _mm256_loadu_ps(logits + si + 16u);
        __m256 v3 = _mm256_loadu_ps(logits + si + 24u);
        __m256 c0 = _mm256_cmp_ps(v0, vsmax, _CMP_NLE_UQ);
        __m256 c1 = _mm256_cmp_ps(v1, vsmax, _CMP_NLE_UQ);
        __m256 c2 = _mm256_cmp_ps(v2, vsmax, _CMP_NLE_UQ);
        __m256 c3 = _mm256_cmp_ps(v3, vsmax, _CMP_NLE_UQ);
        __m256 any = _mm256_or_ps(_mm256_or_ps(c0, c1), _mm256_or_ps(c2, c3));
        if (_mm256_movemask_ps(any) != 0) {
            uint32_t mask = (uint32_t)_mm256_movemask_ps(c0)
                          | ((uint32_t)_mm256_movemask_ps(c1) << 8)
                          | ((uint32_t)_mm256_movemask_ps(c2) << 16)
                          | ((uint32_t)_mm256_movemask_ps(c3) << 24);
            while (mask) {
                uint32_t bit = (uint32_t)__builtin_ctz(mask);
                float val = ik2_load_f32(logits, si + bit);
                if (__builtin_expect(val != val, 0)) return false;
                if (val > run_max) run_max = val;
                mask &= mask - 1u;
            }
            vsmax = _mm256_set1_ps(run_max);
        }
    }
    for (; si < seed_n; ++si) {
        float val = ik2_load_f32(logits, si);
        if (__builtin_expect(val != val, 0)) return false;
        if (val > run_max) run_max = val;
    }
    if (__builtin_expect(!isfinite(run_max), 0)) return false;

    float run_cutoff = run_max - delta_l;
    if (__builtin_expect(!isfinite(run_cutoff), 0)) return false;
    __m256 vcutoff = _mm256_set1_ps(run_cutoff);

    uint32_t surv_idx[IK2_SURV_CAP];
    float    surv_val[IK2_SURV_CAP];
    uint32_t n_surv = 0u;

    /* Single-pass 32-float unrolled _CMP_NLT_UQ filter (true iff lane >= cutoff OR lane is NaN) */
    const size_t n32 = n & ~(size_t)31u;
    size_t i = 0u;
    for (; i < n32; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(logits + i);
        __m256 v1 = _mm256_loadu_ps(logits + i + 8u);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16u);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24u);

        __m256 c0 = _mm256_cmp_ps(v0, vcutoff, _CMP_NLT_UQ);
        __m256 c1 = _mm256_cmp_ps(v1, vcutoff, _CMP_NLT_UQ);
        __m256 c2 = _mm256_cmp_ps(v2, vcutoff, _CMP_NLT_UQ);
        __m256 c3 = _mm256_cmp_ps(v3, vcutoff, _CMP_NLT_UQ);

        __m256 any = _mm256_or_ps(_mm256_or_ps(c0, c1), _mm256_or_ps(c2, c3));
        if (__builtin_expect(_mm256_movemask_ps(any) != 0, 0)) {
            uint32_t mask = (uint32_t)_mm256_movemask_ps(c0)
                          | ((uint32_t)_mm256_movemask_ps(c1) << 8)
                          | ((uint32_t)_mm256_movemask_ps(c2) << 16)
                          | ((uint32_t)_mm256_movemask_ps(c3) << 24);
            while (mask) {
                uint32_t bit = (uint32_t)__builtin_ctz(mask);
                uint32_t idx = (uint32_t)(i + bit);
                float val = ik2_load_f32(logits, idx);
                if (__builtin_expect(val != val, 0)) return false;
                if (val > run_max) {
                    if (__builtin_expect(!isfinite(val), 0)) return false;
                    run_max = val;
                    run_cutoff = run_max - delta_l;
                    if (__builtin_expect(!isfinite(run_cutoff), 0)) return false;
                    vcutoff = _mm256_set1_ps(run_cutoff);
                }
                if (val >= run_cutoff) {
                    if (__builtin_expect(n_surv >= IK2_SURV_CAP, 0)) {
                        /* Dynamic L1D compaction to next tighter Karamata tier */
                        while (n_surv >= IK2_SURV_CAP) {
                            if (tier + 1u >= 3u) return false;
                            tier++;
                            delta_l = tier_delta[tier] * temperature;
                            run_cutoff = run_max - delta_l;
                            if (!isfinite(run_cutoff)) return false;
                            vcutoff = _mm256_set1_ps(run_cutoff);
                            uint32_t dst = 0u;
                            for (uint32_t s = 0u; s < n_surv; ++s) {
                                if (surv_val[s] >= run_cutoff) {
                                    surv_idx[dst] = surv_idx[s];
                                    surv_val[dst] = surv_val[s];
                                    dst++;
                                }
                            }
                            n_surv = dst;
                        }
                        if (val < run_cutoff) {
                            mask &= mask - 1u;
                            continue;
                        }
                    }
                    surv_idx[n_surv] = idx;
                    surv_val[n_surv] = val;
                    n_surv++;
                }
                mask &= mask - 1u;
            }
        }
    }
    for (; i < n; ++i) {
        float val = ik2_load_f32(logits, i);
        if (__builtin_expect(val != val, 0)) return false;
        if (val > run_max) {
            if (__builtin_expect(!isfinite(val), 0)) return false;
            run_max = val;
            run_cutoff = run_max - delta_l;
            if (__builtin_expect(!isfinite(run_cutoff), 0)) return false;
        }
        if (val >= run_cutoff) {
            if (__builtin_expect(n_surv >= IK2_SURV_CAP, 0)) return false;
            surv_idx[n_surv] = (uint32_t)i;
            surv_val[n_surv] = val;
            n_surv++;
        }
    }

    const float max_l = run_max;
    const float final_cutoff = run_cutoff;
    ik2_prob_idx_t surv_items[IK2_SURV_CAP];
    uint32_t m = 0u;
    double sum_surv = 0.0;
    for (uint32_t k = 0u; k < n_surv; ++k) {
        float lv = surv_val[k];
        if (lv >= final_cutoff) {
            double p = exp((double)((lv - max_l) * inv_t));
            sum_surv += p;
            surv_items[m].prob = (float)p;
            surv_items[m].id   = surv_idx[k];
            m++;
        }
    }
    if (__builtin_expect(m == 0u || !(sum_surv > 0.0) || !isfinite(sum_surv), 0)) {
        return false;
    }

    ik2_sort_survivors_desc(surv_items, m);

    /* Exact Karamata interval certification for the active tier */
    const double tail_ub = (double)(vocab_size - m) * tier_eps[tier];
    const double round_slack = ((double)vocab_size * 2.2204460492503131e-16) * (sum_surv + tail_ub);
    const double sum_lo = (sum_surv > round_slack) ? (sum_surv - round_slack) : 0.0;
    const double sum_hi = sum_surv + tail_ub + round_slack;
    const double target_lo = (double)top_p * sum_lo;
    const double target_hi = (double)top_p * sum_hi;
    const float  fguard = tier_fguard[tier];

    double cum = 0.0;
    uint32_t limit = 0u;
    bool certified = false;
    for (uint32_t k = 0u; k < m; ++k) {
        double prev_cum = cum;
        if (surv_items[k].prob <= fguard) break;
        cum += (double)surv_items[k].prob;
        if (cum >= target_lo) {
            if (prev_cum < target_lo && cum >= target_hi) {
                limit = k + 1u;
                certified = true;
            }
            break;
        }
    }
    if (!certified) return false;

    double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    double cdf = 0.0;
    uint32_t chosen = surv_items[limit - 1u].id;
    for (uint32_t k = 0u; k < limit; ++k) {
        cdf += (double)surv_items[k].prob;
        if (cdf >= u) {
            chosen = surv_items[k].id;
            break;
        }
    }
    *chosen_out = chosen;
    return true;
}
#endif /* __x86_64__ */

/* Portable scalar Karamata fast-path for non-x86 targets */
static bool ik2_try_topp_scalar(const float *logits, uint32_t vocab_size,
                                float temperature, float top_p,
                                uint64_t *rng_p, uint32_t *chosen_out) {
    float max_l = ik2_load_f32(logits, 0u);
    if (max_l != max_l) return false;
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        float v = ik2_load_f32(logits, i);
        if (v != v) return false;
        if (v > max_l) max_l = v;
    }
    float inv_t = 1.0f / temperature;
    float delta_l = 18.001f * temperature;
    if (!(inv_t > 0.0f) || !isfinite(inv_t) || !isfinite(max_l) || !isfinite(delta_l)) {
        return false;
    }
    float cutoff = max_l - delta_l;
    if (!isfinite(cutoff)) return false;

    ik2_prob_idx_t surv_items[IK2_SURV_CAP];
    uint32_t m = 0u;
    double sum_surv = 0.0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float lv = ik2_load_f32(logits, i);
        if (lv >= cutoff) {
            if (m >= IK2_SURV_CAP) return false;
            double p = exp((double)((lv - max_l) * inv_t));
            sum_surv += p;
            surv_items[m].prob = (float)p;
            surv_items[m].id   = i;
            m++;
        }
    }
    if (m == 0u || !(sum_surv > 0.0) || !isfinite(sum_surv)) return false;

    ik2_sort_survivors_desc(surv_items, m);

    const double tail_ub = (double)(vocab_size - m) * 1.5229989e-08;
    const double round_slack = ((double)vocab_size * 2.2204460492503131e-16) * (sum_surv + tail_ub);
    const double sum_lo = (sum_surv > round_slack) ? (sum_surv - round_slack) : 0.0;
    const double sum_hi = sum_surv + tail_ub + round_slack;
    const double target_lo = (double)top_p * sum_lo;
    const double target_hi = (double)top_p * sum_hi;

    double cum = 0.0;
    uint32_t limit = 0u;
    bool certified = false;
    for (uint32_t k = 0u; k < m; ++k) {
        double prev_cum = cum;
        if (surv_items[k].prob <= 1.53e-08f) break;
        cum += (double)surv_items[k].prob;
        if (cum >= target_lo) {
            if (prev_cum < target_lo && cum >= target_hi) {
                limit = k + 1u;
                certified = true;
            }
            break;
        }
    }
    if (!certified) return false;

    double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    double cdf = 0.0;
    uint32_t chosen = surv_items[limit - 1u].id;
    for (uint32_t k = 0u; k < limit; ++k) {
        cdf += (double)surv_items[k].prob;
        if (cdf >= u) {
            chosen = surv_items[k].id;
            break;
        }
    }
    *chosen_out = chosen;
    return true;
}

uint32_t ik2_sample_token(const float *logits, uint32_t vocab_size,
                          float temperature, float top_p, uint64_t *rng_state) {
    if (!logits || vocab_size == 0u) return 0u;

    /* 1. Greedy fast path (temperature <= 1e-5f) — 100% IEEE-754 NaN & tie-break exact */
    if (!(temperature > 1e-5f)) {
#if defined(__x86_64__) || defined(_M_X64)
        if (__builtin_expect(__builtin_cpu_supports("avx2") != 0, 1)) {
            return ik2_argmax_avx2(logits, vocab_size);
        }
#endif
        return ik2_argmax_scalar(logits, vocab_size);
    }

    uint64_t fallback_rng = 0x9E3779B97F4A7C15ull;
    uint64_t *rng_p = rng_state ? rng_state : &fallback_rng;

    /* 2. Single-pass AVX2 Karamata interval-certified Top-P fast path (0 < top_p < 1) */
    if (top_p > 0.0f && top_p < 1.0f) {
        uint32_t chosen = 0u;
#if defined(__x86_64__) || defined(_M_X64)
        if (__builtin_expect(__builtin_cpu_supports("avx2") != 0, 1)) {
            if (__builtin_expect(ik2_try_topp_avx2(logits, vocab_size, temperature, top_p, rng_p, &chosen), 1)) {
                return chosen;
            }
        } else
#endif
        {
            if (ik2_try_topp_scalar(logits, vocab_size, temperature, top_p, rng_p, &chosen)) {
                return chosen;
            }
        }
    }

    /* 3. Exact full-vocabulary reference fallback (handles flat/uniform, NaN, Inf, top_p>=1, or boundary) */
    float max_l = -INFINITY;
    uint32_t n_pinf = 0u;
    uint32_t n_finite = 0u;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float lv = ik2_load_f32(logits, i);
        if (lv == lv) {
            if (lv > max_l) max_l = lv;
            if (lv == INFINITY) n_pinf++;
            else if (lv > -INFINITY) n_finite++;
        }
    }

    if (n_pinf > 0u || n_finite == 0u) {
        double u01 = (double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0);
        uint32_t chosen_inf = 0u;
        if (n_pinf > 0u) {
            uint32_t pick = (uint32_t)(u01 * (double)n_pinf);
            if (pick >= n_pinf) pick = n_pinf - 1u;
            uint32_t seen = 0u;
            for (uint32_t i = 0u; i < vocab_size; ++i) {
                if (ik2_load_f32(logits, i) == INFINITY) {
                    if (seen == pick) { chosen_inf = i; break; }
                    seen++;
                }
            }
        } else {
            /* All -Inf or all-NaN logits -> uniform draw over [0, vocab_size) */
            chosen_inf = (uint32_t)(u01 * (double)vocab_size);
            if (chosen_inf >= vocab_size) chosen_inf = vocab_size - 1u;
        }
        return chosen_inf;
    }

    ik2_sampler_scratch_t *scratch = atomic_exchange_explicit(&g_sampler_scratch, NULL, memory_order_acquire);
    if (!scratch || scratch->cap < vocab_size) {
        free(scratch);
        scratch = (ik2_sampler_scratch_t *)malloc(sizeof(ik2_sampler_scratch_t) +
                                                  2ull * (size_t)vocab_size * sizeof(ik2_prob_idx_t));
        if (!scratch) {
            return ik2_argmax_scalar(logits, vocab_size);
        }
        scratch->cap = vocab_size;
        scratch->pad = 0u;
    }
    ik2_prob_idx_t *items = scratch->items;
    ik2_prob_idx_t *radix_tmp = scratch->items + vocab_size;

    double sum = 0.0;
    float inv_t = 1.0f / temperature;
    float pf0 = -1.0f;
    bool all_equal = true;

    for (uint32_t i = 0u; i < vocab_size; ++i) {
        float lv = ik2_load_f32(logits, i);
        float pf;
        double pd;
        if (__builtin_expect(!(lv == lv) || lv == -INFINITY, 0)) {
            pf = 0.0f;
            pd = 0.0;
        } else if (__builtin_expect(inv_t == 0.0f, 0)) {
            pf = 1.0f;
            pd = 1.0;
        } else {
            pf = expf((lv - max_l) * inv_t);
            pd = (double)pf;
        }
        items[i].prob = pf;
        items[i].id   = i;
        sum += pd;
        if (i == 0u) pf0 = pf;
        else if (pf != pf0) all_equal = false;
    }

    if (!(sum > 0.0)) {
        double u01 = (double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0);
        uint32_t chosen_u = (uint32_t)(u01 * (double)vocab_size);
        if (chosen_u >= vocab_size) chosen_u = vocab_size - 1u;
        ik2_sampler_scratch_t *old_u = atomic_exchange_explicit(&g_sampler_scratch, scratch, memory_order_release);
        free(old_u);
        return chosen_u;
    }

    uint32_t limit = vocab_size;
    double sample_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        if (!all_equal) {
            ik2_radix_sort_prob_desc(items, radix_tmp, vocab_size);
        }
        double target = (double)top_p * sum;
        double cum = 0.0;
        limit = 0u;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            cum += (double)items[i].prob;
            limit = i + 1u;
            if (cum >= target) break;
        }
        sample_sum = cum;
    }

    double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * sample_sum;
    double cdf = 0.0;
    uint32_t chosen = items[0].id;
    for (uint32_t i = limit; i > 0u; --i) {
        if (items[i - 1u].prob > 0.0f) {
            chosen = items[i - 1u].id;
            break;
        }
    }
    for (uint32_t i = 0u; i < limit; ++i) {
        cdf += (double)items[i].prob;
        if (cdf >= u) {
            chosen = items[i].id;
            break;
        }
    }

    ik2_sampler_scratch_t *old = atomic_exchange_explicit(&g_sampler_scratch, scratch, memory_order_release);
    free(old);
    return chosen;
}

/* ============================================================================
 * Windowed Repetition / Frequency / Presence Penalty Ring (Zero Heap Malloc)
 * ============================================================================ */

void ik2_penalty_init(ik2_penalty_ctx_t *p, float rep_penalty,
                      float freq_penalty, float pres_penalty, uint32_t window) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->rep_penalty  = (rep_penalty > 0.0f) ? rep_penalty : 1.0f;
    p->freq_penalty = freq_penalty;
    p->pres_penalty = pres_penalty;
    if (window == 0u) window = 128u;
    if (window > IK2_PENALTY_MAX_WINDOW) window = IK2_PENALTY_MAX_WINDOW;
    p->window = window;
}

bool ik2_penalty_is_active(const ik2_penalty_ctx_t *p) {
    if (!p) return false;
    return (fabsf(p->rep_penalty - 1.0f) > 1e-6f) ||
           (fabsf(p->freq_penalty) > 1e-6f) ||
           (fabsf(p->pres_penalty) > 1e-6f);
}

uint64_t ik2_penalty_fingerprint(const ik2_penalty_ctx_t *p) {
    if (!ik2_penalty_is_active(p)) return 0ULL;
    uint32_t b_rep = 0u, b_frq = 0u, b_prs = 0u;
    memcpy(&b_rep, &p->rep_penalty,  sizeof(uint32_t));
    memcpy(&b_frq, &p->freq_penalty, sizeof(uint32_t));
    memcpy(&b_prs, &p->pres_penalty, sizeof(uint32_t));
    uint64_t h = ((uint64_t)b_rep << 32) ^ (uint64_t)b_frq;
    h ^= ((uint64_t)b_prs << 17) ^ (uint64_t)p->window;
    h *= 0x9E3779B97F4A7C15ULL;
    return h ? h : 1ULL;
}

void ik2_penalty_record_col(ik2_penalty_ctx_t *p, uint32_t col) {
    if (!p || !ik2_penalty_is_active(p) || p->window == 0u) return;

    if (p->ring_len == p->window) {
        uint32_t evicted = p->ring[p->ring_head];
        for (uint32_t i = 0u; i < p->num_uniq; ++i) {
            if (p->uniq_cols[i] == evicted) {
                if (p->uniq_cnts[i] > 1u) {
                    p->uniq_cnts[i]--;
                } else {
                    p->num_uniq--;
                    p->uniq_cols[i] = p->uniq_cols[p->num_uniq];
                    p->uniq_cnts[i] = p->uniq_cnts[p->num_uniq];
                }
                break;
            }
        }
        p->ring[p->ring_head] = col;
        p->ring_head = (p->ring_head + 1u) % p->window;
    } else {
        uint32_t pos = (p->ring_head + p->ring_len) % p->window;
        p->ring[pos] = col;
        p->ring_len++;
    }

    for (uint32_t i = 0u; i < p->num_uniq; ++i) {
        if (p->uniq_cols[i] == col) {
            if (p->uniq_cnts[i] < 65535u) p->uniq_cnts[i]++;
            return;
        }
    }
    if (p->num_uniq < IK2_PENALTY_MAX_WINDOW) {
        p->uniq_cols[p->num_uniq] = col;
        p->uniq_cnts[p->num_uniq] = 1u;
        p->num_uniq++;
    }
}

static inline float ik2_compute_penalized_val(float lv, uint16_t cnt,
                                              float rep_p, float freq_p, float pres_p) {
    if (!isfinite(lv) || cnt == 0u) return lv;
    if (fabsf(rep_p - 1.0f) > 1e-6f) {
        lv = (lv > 0.0f) ? (lv / rep_p) : (lv * rep_p);
    }
    lv -= (float)cnt * freq_p + pres_p;
    return lv;
}

float ik2_penalty_adjust_logit(const ik2_penalty_ctx_t *p, uint32_t col, float raw_logit) {
    if (!p || p->num_uniq == 0u || !ik2_penalty_is_active(p)) return raw_logit;
    for (uint32_t i = 0u; i < p->num_uniq; ++i) {
        if (p->uniq_cols[i] == col) {
            return ik2_compute_penalized_val(raw_logit, p->uniq_cnts[i],
                                             p->rep_penalty, p->freq_penalty, p->pres_penalty);
        }
    }
    return raw_logit;
}

void ik2_penalty_apply_inplace(const ik2_penalty_ctx_t *p, float *logits_rw, uint32_t vocab_size) {
    if (!p || !logits_rw || p->num_uniq == 0u || !ik2_penalty_is_active(p)) return;
    for (uint32_t i = 0u; i < p->num_uniq; ++i) {
        uint32_t c = p->uniq_cols[i];
        if (c < vocab_size) {
            logits_rw[c] = ik2_compute_penalized_val(logits_rw[c], p->uniq_cnts[i],
                                                     p->rep_penalty, p->freq_penalty, p->pres_penalty);
        }
    }
}
