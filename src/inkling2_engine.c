/*
 * inkling2_engine.c — Milestone 4 12 GB Memory Planner, Gaussian LUT, & Single-Pass Interval-Exact Nucleus Sampler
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
    size_t vision_b          = use_vision  ? (16ull * 1024ull * 1024ull) : 0u;
    size_t dflash2_b         = use_dflash2 ? (size_t)(0.30 * 1e9) : 0u;
    p.weights_bytes = experts_and_dense + vision_b + dflash2_b;

    uint32_t swa_toks = (max_ctx < IK2_SWA_WINDOW) ? max_ctx : IK2_SWA_WINDOW;
    size_t bytes_per_tok_layer = (size_t)(2u * IK2_KV_HEADS * IK2_HEAD_DIM + IK2_KV_HEADS * 8u);
    p.kv_cache_bytes = (size_t)40u * (size_t)swa_toks * bytes_per_tok_layer +
                       (size_t)8u  * (size_t)max_ctx  * bytes_per_tok_layer;

    p.conv_state_bytes = (size_t)8u * 3u * 2u * (IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float) +
                         (size_t)4u * IK2_HIDDEN_DIM * sizeof(float);

    p.scratch_bytes = 256ull * 1024ull * 1024ull;

    p.total_bytes = p.weights_bytes + p.kv_cache_bytes + p.conv_state_bytes + p.scratch_bytes;
    p.fits_12gb = (p.total_bytes <= (IK2_MAX_RAM_BUDGET_BYTES - 512ull * 1024ull * 1024ull));
    return p;
}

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

static inline bool prob_gt(ik2_prob_idx_t a, ik2_prob_idx_t b) {
    return (a.prob > b.prob) || (a.prob == b.prob && a.id < b.id);
}

/* Inline iterative quicksort + insertion sort (zero indirect comparator calls!) */
static void sort_prob_desc_fast(ik2_prob_idx_t *arr, uint32_t n) {
    if (n <= 1u) return;
    int32_t stack_lo[64], stack_hi[64];
    int sp = 0;
    stack_lo[sp] = 0;
    stack_hi[sp] = (int32_t)n - 1;
    sp++;

    while (sp > 0) {
        sp--;
        int32_t lo = stack_lo[sp];
        int32_t hi = stack_hi[sp];
        while (hi - lo > 16) {
            int32_t mid = lo + ((hi - lo) >> 1);
            ik2_prob_idx_t pivot = arr[mid];
            int32_t i = lo, j = hi;
            while (i <= j) {
                while (prob_gt(arr[i], pivot)) i++;
                while (prob_gt(pivot, arr[j])) j--;
                if (i <= j) {
                    ik2_prob_idx_t t = arr[i];
                    arr[i] = arr[j];
                    arr[j] = t;
                    i++;
                    j--;
                }
            }
            if (j - lo < hi - i) {
                if (i < hi) { stack_lo[sp] = i; stack_hi[sp] = hi; sp++; }
                hi = j;
            } else {
                if (lo < j) { stack_lo[sp] = lo; stack_hi[sp] = j; sp++; }
                lo = i;
            }
        }
        for (int32_t i = lo + 1; i <= hi; ++i) {
            ik2_prob_idx_t key = arr[i];
            int32_t j = i - 1;
            while (j >= lo && prob_gt(key, arr[j])) {
                arr[j + 1] = arr[j];
                j--;
            }
            arr[j + 1] = key;
        }
    }
}

static _Thread_local ik2_prob_idx_t *g_samp_buf = NULL;
static _Thread_local uint32_t        g_samp_cap = 0u;

/*
 * Single-Pass 8-Wide Branch-Skipped Interval-Exact Nucleus (Top-P) & Greedy Sampler:
 *   - For T == 0 (greedy): 4-lane ILP max-reduction finds running threshold in L1/L2 bandwidth.
 *   - For 0 < top_p < 1: fuses `max_l` discovery and `l >= running_max_l - 18*T` candidate
 *     extraction into ONE single 8-wide branch-skipped streaming pass over `logits[0..V-1]`,
 *     calling `exp()` ONLY on the ~32-128 true post-filter survivors (0.03% of V)!
 *   - Certifies exact Top-P cutoff parity via `[sum_surv, sum_surv + tail_ub]`.
 */
uint32_t ik2_sample_token(const float *logits, uint32_t vocab_size,
                          float temperature, float top_p, uint64_t *rng_state) {
    if (!logits || vocab_size == 0u) return 0u;

    if (temperature <= 1e-5f) {
        float max_l = logits[0];
        uint32_t best = 0u;
        uint32_t i = 0u;
        uint32_t v8 = vocab_size & ~7u;
        for (; i < v8; i += 8u) {
            float l0 = logits[i + 0u], l1 = logits[i + 1u], l2 = logits[i + 2u], l3 = logits[i + 3u];
            float l4 = logits[i + 4u], l5 = logits[i + 5u], l6 = logits[i + 6u], l7 = logits[i + 7u];
            float m01 = (l0 > l1) ? l0 : l1;
            float m23 = (l2 > l3) ? l2 : l3;
            float m45 = (l4 > l5) ? l4 : l5;
            float m67 = (l6 > l7) ? l6 : l7;
            float m03 = (m01 > m23) ? m01 : m23;
            float m47 = (m45 > m67) ? m45 : m67;
            float mb  = (m03 > m47) ? m03 : m47;
            float s8  = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            /* If any lane is NaN, s8 != s8 triggers exact per-element loop (preventing NaN right-operand poisoning!) */
            if (__builtin_expect(!(mb <= max_l) || (s8 != s8) || (max_l != max_l), 0)) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (logits[i + k] > max_l) {
                        max_l = logits[i + k];
                        best  = i + k;
                    }
                }
            }
        }
        for (; i < vocab_size; ++i) {
            if (logits[i] > max_l) {
                max_l = logits[i];
                best  = i;
            }
        }
        return best;
    }

    if (vocab_size > g_samp_cap) {
        uint32_t ncap = (vocab_size < 262144u) ? 262144u : vocab_size;
        ik2_prob_idx_t *nb = (ik2_prob_idx_t *)realloc(g_samp_buf, (size_t)ncap * sizeof(ik2_prob_idx_t));
        if (!nb) return 0u;
        g_samp_buf = nb;
        g_samp_cap = ncap;
    }

    const float inv_t = 1.0f / temperature;
    uint64_t fallback_rng = 0x9E3779B97F4A7C15ull;
    uint64_t *rng_p = rng_state ? rng_state : &fallback_rng;
    ik2_prob_idx_t *items = g_samp_buf;

    if (top_p > 0.0f && top_p < 1.0f) {
        const float margin = 18.0f * temperature;
        float max_l = logits[0];
        bool saw_nan = (max_l != max_l);
        for (uint32_t s = 1u; s < 32u; ++s) {
            uint32_t idx = (s * 6283u) % vocab_size;
            float lv = logits[idx];
            if (lv != lv) saw_nan = true;
            if (lv > max_l) max_l = lv;
        }
        if (!saw_nan && isfinite(max_l)) {
            float cutoff_l = nextafterf(max_l - margin, -INFINITY);
            uint32_t n_cand = 0u;
            uint32_t i = 0u;
            uint32_t v8 = vocab_size & ~7u;

            for (; i < v8; i += 8u) {
                float l0 = logits[i + 0u], l1 = logits[i + 1u], l2 = logits[i + 2u], l3 = logits[i + 3u];
                float l4 = logits[i + 4u], l5 = logits[i + 5u], l6 = logits[i + 6u], l7 = logits[i + 7u];
                float m01 = (l0 > l1) ? l0 : l1;
                float m23 = (l2 > l3) ? l2 : l3;
                float m45 = (l4 > l5) ? l4 : l5;
                float m67 = (l6 > l7) ? l6 : l7;
                float m03 = (m01 > m23) ? m01 : m23;
                float m47 = (m45 > m67) ? m45 : m67;
                float mb  = (m03 > m47) ? m03 : m47;
                float s8  = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
                if (__builtin_expect(!(mb < cutoff_l) || (s8 != s8), 0)) {
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        float lk = logits[i + k];
                        if (lk != lk) { saw_nan = true; }
                        if (lk >= cutoff_l) {
                            if (lk > max_l) {
                                max_l    = lk;
                                cutoff_l = nextafterf(max_l - margin, -INFINITY);
                            }
                            items[n_cand].prob = lk;
                            items[n_cand].id   = i + k;
                            n_cand++;
                        }
                    }
                }
            }
            for (; i < vocab_size; ++i) {
                float lk = logits[i];
                if (lk != lk) { saw_nan = true; }
                if (lk >= cutoff_l) {
                    if (lk > max_l) {
                        max_l    = lk;
                        cutoff_l = nextafterf(max_l - margin, -INFINITY);
                    }
                    items[n_cand].prob = lk;
                    items[n_cand].id   = i;
                    n_cand++;
                }
            }

            if (!saw_nan && isfinite(max_l)) {
                const float final_cutoff = nextafterf(max_l - margin, -INFINITY);
                const double exp_m18 = 1.5229989e-08; /* conservative bound including 1-ULP float round-up */
                uint32_t n_surv = 0u;
                double sum_surv_f = 0.0;
                double sum_surv_d = 0.0;
                for (uint32_t c_i = 0u; c_i < n_cand; ++c_i) {
                    float lk = items[c_i].prob;
                    if (lk >= final_cutoff) {
                        double pd = exp((double)((lk - max_l) * inv_t));
                        float  pf = (float)pd;
                        items[n_surv].prob = pf;
                        items[n_surv].id   = items[c_i].id;
                        n_surv++;
                        sum_surv_f += (double)pf;
                        sum_surv_d += pd;
                    }
                }

                double tail_ub   = (double)(vocab_size - n_surv) * exp_m18;
                double target_lo = (double)top_p * sum_surv_d;
                double target_hi = (double)top_p * (sum_surv_d + tail_ub);

                /* Require float-quantized cumulative mass `sum_surv_f` >= target_hi so `cum` cannot fall short! */
                if (n_surv > 0u && sum_surv_f >= target_hi) {
                    sort_prob_desc_fast(items, n_surv);
                    double cum = 0.0, sample_sum = 0.0;
                    uint32_t limit_lo = 0u, limit_hi = 0u;
                    for (uint32_t k = 0u; k < n_surv; ++k) {
                        cum += (double)items[k].prob;
                        if (limit_lo == 0u && cum >= target_lo) {
                            limit_lo   = k + 1u;
                            sample_sum = cum;
                        }
                        if (cum >= target_hi) {
                            limit_hi = k + 1u;
                            break;
                        }
                    }
                    if (limit_lo > 0u && limit_lo == limit_hi) {
                        double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * sample_sum;
                        double cdf = 0.0;
                        uint32_t chosen = items[limit_lo - 1u].id;
                        for (uint32_t k = 0u; k < limit_lo; ++k) {
                            cdf += (double)items[k].prob;
                            if (cdf >= u) { chosen = items[k].id; break; }
                        }
                        return chosen;
                    }
                    double exact_tail = 0.0;
                    for (uint32_t v = 0u; v < vocab_size; ++v) {
                        float lv = logits[v];
                        if (lv < final_cutoff) {
                            exact_tail += exp((double)((lv - max_l) * inv_t));
                        }
                    }
                    double exact_target = (double)top_p * (sum_surv_d + exact_tail);
                    if (sum_surv_f >= exact_target) {
                        cum = 0.0;
                        uint32_t limit = 0u;
                        for (uint32_t k = 0u; k < n_surv; ++k) {
                            cum += (double)items[k].prob;
                            if (cum >= exact_target) { limit = k + 1u; break; }
                        }
                        if (limit > 0u) {
                            double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * cum;
                            double cdf = 0.0;
                            uint32_t chosen = items[limit - 1u].id;
                            for (uint32_t k = 0u; k < limit; ++k) {
                                cdf += (double)items[k].prob;
                                if (cdf >= u) { chosen = items[k].id; break; }
                            }
                            return chosen;
                        }
                    }
                }
            }
        }
    }

    /* Exact baseline-equivalent full-vocab fallback (covers NaN, top_p >= 1.0, or tail-spanning nucleus) */
    float max_l = logits[0];
    for (uint32_t v = 1u; v < vocab_size; ++v) {
        if (logits[v] > max_l) max_l = logits[v];
    }
    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        double p = exp((double)((logits[v] - max_l) * inv_t));
        items[v].prob = (float)p;
        items[v].id   = v;
        sum += p;
    }
    uint32_t limit = vocab_size;
    double sample_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        sort_prob_desc_fast(items, vocab_size);
        double target = (double)top_p * sum;
        double cum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            cum += (double)items[v].prob;
            limit = v + 1u;
            if (cum >= target) break;
        }
        sample_sum = cum;
    }
    double u = ((double)(xorshift64(rng_p) >> 11) * (1.0 / 9007199254740992.0)) * sample_sum;
    double cdf = 0.0;
    uint32_t chosen = items[limit - 1u].id;
    for (uint32_t v = 0u; v < limit; ++v) {
        cdf += (double)items[v].prob;
        if (cdf >= u) { chosen = items[v].id; break; }
    }
    return chosen;
}
