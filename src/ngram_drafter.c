/*
 * ngram_drafter.c — Zero-Cost 32K Prompt-Lookup 3-Gram / 5-Gram Hash Index Drafter
 */

#include "ngram_drafter.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t hash3(uint32_t a, uint32_t b, uint32_t c) {
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= h >> 31;
    h *= 0x9E3779B97F4A7C15ull;
    return (uint32_t)(h >> 32) & IK2_NGRAM_TABLE_MASK;
}

static inline uint32_t hash5(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e) {
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= (uint64_t)e * 0xA0761D6478BD642Full;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    return (uint32_t)(h >> 32) & IK2_NGRAM_TABLE_MASK;
}

int ik2_ngram_init(ik2_ngram_index_t *idx) {
    if (!idx) return -EINVAL;
    memset(idx, 0, sizeof(*idx));
    idx->tokens = (uint32_t *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(uint32_t));
    idx->head5  = (int32_t  *)malloc((size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->prev5  = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(int32_t));
    idx->head3  = (int32_t  *)malloc((size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->prev3  = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(int32_t));
    if (!idx->tokens || !idx->head5 || !idx->prev5 || !idx->head3 || !idx->prev3) {
        ik2_ngram_free(idx);
        return -ENOMEM;
    }
    ik2_ngram_reset(idx);
    return 0;
}

void ik2_ngram_free(ik2_ngram_index_t *idx) {
    if (!idx) return;
    free(idx->tokens);
    free(idx->head5);
    free(idx->prev5);
    free(idx->head3);
    free(idx->prev3);
    memset(idx, 0, sizeof(*idx));
}

void ik2_ngram_reset(ik2_ngram_index_t *idx) {
    if (!idx || !idx->head5) return;
    memset(idx->head5, 0xFF, (size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    memset(idx->head3, 0xFF, (size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->len = 0u;
}

void ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id) {
    if (!idx || !idx->tokens || idx->len >= IK2_NGRAM_MAX_HIST) return;
    uint32_t pos = idx->len++;
    idx->tokens[pos] = token_id;
    idx->prev3[pos] = -1;
    idx->prev5[pos] = -1;
    if (pos >= 2u) {
        uint32_t h3 = hash3(idx->tokens[pos - 2u], idx->tokens[pos - 1u], token_id);
        idx->prev3[pos] = idx->head3[h3];
        idx->head3[h3] = (int32_t)pos;
    }
    if (pos >= 4u) {
        uint32_t h5 = hash5(idx->tokens[pos - 4u], idx->tokens[pos - 3u],
                            idx->tokens[pos - 2u], idx->tokens[pos - 1u], token_id);
        idx->prev5[pos] = idx->head5[h5];
        idx->head5[h5] = (int32_t)pos;
    }
}

uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out) {
    if (match_n_out) *match_n_out = 0u;
    if (!idx || !idx->tokens || !out_draft || max_draft == 0u || idx->len < 2u) return 0u;

    const uint32_t *t = idx->tokens;
    const uint32_t len = idx->len;

    /* Priority 1: Exact 5-gram match (most recent occurrence with at least 1 following token) */
    if (len >= 4u) {
        uint32_t q0 = t[len - 4u], q1 = t[len - 3u], q2 = t[len - 2u], q3 = t[len - 1u], q4 = cur_tok;
        uint32_t h5 = hash5(q0, q1, q2, q3, q4);
        int32_t p = idx->head5[h5];
        int hops = 0;
        while (p >= 4 && hops < 32) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len &&
                t[up - 4u] == q0 && t[up - 3u] == q1 && t[up - 2u] == q2 &&
                t[up - 1u] == q3 && t[up] == q4) {
                uint32_t avail = len - (up + 1u);
                uint32_t n = (avail < max_draft) ? avail : max_draft;
                for (uint32_t i = 0; i < n; ++i) out_draft[i] = t[up + 1u + i];
                if (match_n_out) *match_n_out = 5u;
                return n;
            }
            p = idx->prev5[up];
            hops++;
        }
    }

    /* Priority 2: Exact 3-gram match (most recent occurrence with at least 1 following token) */
    {
        uint32_t q0 = t[len - 2u], q1 = t[len - 1u], q2 = cur_tok;
        uint32_t h3 = hash3(q0, q1, q2);
        int32_t p = idx->head3[h3];
        int hops = 0;
        while (p >= 2 && hops < 32) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len &&
                t[up - 2u] == q0 && t[up - 1u] == q1 && t[up] == q2) {
                uint32_t avail = len - (up + 1u);
                uint32_t n = (avail < max_draft) ? avail : max_draft;
                for (uint32_t i = 0; i < n; ++i) out_draft[i] = t[up + 1u + i];
                if (match_n_out) *match_n_out = 3u;
                return n;
            }
            p = idx->prev3[up];
            hops++;
        }
    }

    return 0u;
}
