/*
 * ngram_drafter.c — 12-Gram / 3-Gram Prompt-Lookup Drafter with cur_q Continuation,
 * 256-Token Longest Backward Match, CRLF->LF Normalization, and 3-Bucket Counterfactual Scoring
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

static inline uint32_t hash5(const uint32_t *base, uint32_t last_tok) {
    uint64_t h = 0x517CC1B727220A95ull;
    for (uint32_t i = 0u; i < 4u; ++i) {
        h ^= (uint64_t)base[i] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    }
    h ^= (uint64_t)last_tok + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= h >> 31;
    h *= 0x94D049BB133111EBull;
    return (uint32_t)(h >> 32) & IK2_NGRAM_TABLE_MASK;
}

static inline uint32_t hash12(const uint32_t *base, uint32_t last_tok) {
    uint64_t h = 0x14650FB0739D0383ull;
    for (uint32_t i = 0u; i < 11u; ++i) {
        h ^= (uint64_t)base[i] + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
    }
    h ^= (uint64_t)last_tok + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= h >> 31;
    h *= 0x94D049BB133111EBull;
    return (uint32_t)(h >> 32) & IK2_NGRAM_TABLE_MASK;
}

size_t ik2_ngram_normalize_crlf(char *buf, size_t len) {
    if (!buf || len == 0u) return 0u;
    size_t w = 0u;
    for (size_t r = 0u; r < len; ++r) {
        if (buf[r] == '\r' && (r + 1u < len) && buf[r + 1u] == '\n') continue;
        buf[w++] = buf[r];
    }
    buf[w] = '\0';
    return w;
}

uint32_t ik2_ngram_bucket(uint32_t match_len) {
    if (match_len < 8u)  return 0u;
    if (match_len < 24u) return 1u;
    return 2u;
}

void ik2_ngram_update_cf(ik2_ngram_index_t *idx, uint32_t bucket, uint32_t accepted) {
    if (!idx || bucket >= IK2_NGRAM_CF_BUCKETS) return;
    const float alpha = 0.25f;
    if (idx->cf_samples[bucket] == 0u) {
        idx->cf_ema_acc[bucket] = (float)accepted;
    } else {
        idx->cf_ema_acc[bucket] = (1.0f - alpha) * idx->cf_ema_acc[bucket] + alpha * (float)accepted;
    }
    idx->cf_samples[bucket]++;
}

float ik2_ngram_expected_acc(const ik2_ngram_index_t *idx, uint32_t bucket) {
    static const float priors[IK2_NGRAM_CF_BUCKETS] = { 1.5f, 4.5f, 10.0f };
    if (!idx || bucket >= IK2_NGRAM_CF_BUCKETS) return 0.0f;
    if (idx->cf_samples[bucket] < 2u) return priors[bucket];
    return idx->cf_ema_acc[bucket];
}

int ik2_ngram_init(ik2_ngram_index_t *idx) {
    if (!idx) return -EINVAL;
    memset(idx, 0, sizeof(*idx));
    idx->tokens = (uint32_t *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(uint32_t));
    idx->head12 = (int32_t  *)malloc((size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->prev12 = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(int32_t));
    idx->head5  = (int32_t  *)malloc((size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->prev5  = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(int32_t));
    idx->head3  = (int32_t  *)malloc((size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->prev3  = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(int32_t));
    if (!idx->tokens || !idx->head12 || !idx->prev12 || !idx->head5 || !idx->prev5 || !idx->head3 || !idx->prev3) {
        ik2_ngram_free(idx);
        return -ENOMEM;
    }
    ik2_ngram_reset(idx);
    return 0;
}

void ik2_ngram_free(ik2_ngram_index_t *idx) {
    if (!idx) return;
    free(idx->tokens);
    free(idx->head12);
    free(idx->prev12);
    free(idx->head5);
    free(idx->prev5);
    free(idx->head3);
    free(idx->prev3);
    memset(idx, 0, sizeof(*idx));
}

void ik2_ngram_reset(ik2_ngram_index_t *idx) {
    if (!idx || !idx->head12) return;
    memset(idx->head12, 0xFF, (size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    memset(idx->head5,  0xFF, (size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    memset(idx->head3,  0xFF, (size_t)IK2_NGRAM_TABLE_SIZE * sizeof(int32_t));
    idx->len = 0u;
    idx->cur_q = -1;
    idx->cur_q_next = -1;
    for (uint32_t b = 0u; b < IK2_NGRAM_CF_BUCKETS; ++b) {
        idx->cf_ema_acc[b] = 0.0f;
        idx->cf_samples[b] = 0u;
    }
}

void ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id) {
    if (!idx || !idx->tokens || idx->len >= IK2_NGRAM_MAX_HIST) return;
    uint32_t pos = idx->len++;
    idx->tokens[pos] = token_id;
    idx->prev3[pos]  = -1;
    idx->prev5[pos]  = -1;
    idx->prev12[pos] = -1;
    if (pos >= 2u) {
        uint32_t h3 = hash3(idx->tokens[pos - 2u], idx->tokens[pos - 1u], token_id);
        idx->prev3[pos] = idx->head3[h3];
        idx->head3[h3]  = (int32_t)pos;
    }
    if (pos >= 4u) {
        uint32_t h5 = hash5(idx->tokens + (pos - 4u), token_id);
        idx->prev5[pos] = idx->head5[h5];
        idx->head5[h5]  = (int32_t)pos;
    }
    if (pos >= 11u) {
        uint32_t h12 = hash12(idx->tokens + (pos - 11u), token_id);
        idx->prev12[pos] = idx->head12[h12];
        idx->head12[h12] = (int32_t)pos;
    }
}

static uint32_t extend_match_backward(const uint32_t *t, uint32_t len, uint32_t cand_pos, uint32_t cur_tok) {
    if (cand_pos >= len || t[cand_pos] != cur_tok) return 0u;
    uint32_t m = 1u;
    uint32_t max_k = IK2_NGRAM_MAX_BACK;
    if (cand_pos + 1u < max_k) max_k = cand_pos + 1u;
    if (len + 1u < max_k)      max_k = len + 1u;
    while (m < max_k && t[cand_pos - m] == t[len - m]) {
        m++;
    }
    return m;
}

static uint32_t ngram_lookup_impl(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                  uint32_t max_draft, uint32_t *out_draft,
                                  uint32_t *match_len_out, int32_t *best_pos_out) {
    if (match_len_out) *match_len_out = 0u;
    if (best_pos_out)  *best_pos_out  = -1;
    if (!idx || !idx->tokens || !out_draft || max_draft == 0u || idx->len < 2u) return 0u;

    const uint32_t *t = idx->tokens;
    const uint32_t len = idx->len;
    int32_t  best_pos = -1;
    uint32_t best_ml  = 0u;

    /* Priority 0: cur_q continuation cursor (O(1) verbatim span follow!) */
    if (idx->cur_q >= 2 && (uint32_t)idx->cur_q + 1u < len && t[idx->cur_q] == cur_tok) {
        uint32_t ml = extend_match_backward(t, len, (uint32_t)idx->cur_q, cur_tok);
        if (ml >= 3u) {
            best_pos = idx->cur_q;
            best_ml  = ml;
        }
    }

    /* Priority 1: Exact 12-gram hash chain (prefer longest backward match up to 256, tie-break most recent) */
    if (len >= 11u && best_ml < IK2_NGRAM_MAX_BACK) {
        uint32_t h12 = hash12(t + (len - 11u), cur_tok);
        int32_t p = idx->head12[h12];
        int hops = 0;
        while (p >= 11 && hops < 64) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml >= 12u && ml > best_ml) {
                    best_ml  = ml;
                    best_pos = p;
                    if (best_ml >= IK2_NGRAM_MAX_BACK) break;
                }
            }
            p = idx->prev12[up];
            hops++;
        }
    }

    /* Priority 1.5: Exact 5-gram hash chain (bridges 3-gram <-> 12-gram with minimal hash collisions) */
    if (len >= 4u && best_ml < 12u) {
        uint32_t h5 = hash5(t + (len - 4u), cur_tok);
        int32_t p = idx->head5[h5];
        int hops = 0;
        while (p >= 4 && hops < 64) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml >= 5u && ml > best_ml) {
                    best_ml  = ml;
                    best_pos = p;
                }
            }
            p = idx->prev5[up];
            hops++;
        }
    }

    /* Priority 2: Exact 3-gram hash chain (only if no >= 5-gram hit yet) */
    if (best_ml < 5u) {
        uint32_t h3 = hash3(t[len - 2u], t[len - 1u], cur_tok);
        int32_t p = idx->head3[h3];
        int hops = 0;
        while (p >= 2 && hops < 64) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok &&
                t[up - 1u] == t[len - 1u] && t[up - 2u] == t[len - 2u]) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml > best_ml) {
                    best_ml  = ml;
                    best_pos = p;
                }
            }
            p = idx->prev3[up];
            hops++;
        }
    }

    if (best_pos < 0 || best_ml < 3u) return 0u;
    uint32_t up = (uint32_t)best_pos;
    uint32_t avail = len - (up + 1u);
    uint32_t n = (avail < max_draft) ? avail : max_draft;
    for (uint32_t i = 0u; i < n; ++i) out_draft[i] = t[up + 1u + i];
    if (match_len_out) *match_len_out = best_ml;
    if (best_pos_out)  *best_pos_out  = best_pos;
    return n;
}

uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out) {
    uint32_t ml = 0u;
    int32_t bpos = -1;
    uint32_t n = ngram_lookup_impl(idx, cur_tok, max_draft, out_draft, &ml, &bpos);
    /* Read-only w.r.t. cur_q: the continuation cursor is committed post-verify
     * (see ik2_ngram_commit_cf) so a rejected draft cannot poison it. */
    if (idx) idx->cur_q_next = bpos;
    if (match_len_out) *match_len_out = ml;
    if (bucket_out)    *bucket_out    = ik2_ngram_bucket(ml);
    return n;
}

void ik2_ngram_commit_cf(ik2_ngram_index_t *idx, int used_ngram, uint32_t n_acc) {
    if (!idx) return;
    idx->cur_q = (used_ngram && idx->cur_q_next >= 0)
                     ? (idx->cur_q_next + (int32_t)n_acc) : -1;
}

uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out) {
    return ngram_lookup_impl(idx, cur_tok, max_draft, out_draft, match_n_out, NULL);
}

static void insert_ngram_branch(ik2_ngram_branch_t *branches, uint32_t *nb,
                                uint32_t max_branches, const uint32_t *t, uint32_t len,
                                uint32_t cand_pos, uint32_t ml, uint32_t max_draft) {
    if (cand_pos + 1u >= len || ml < 3u || max_branches == 0u) return;
    uint32_t next0 = t[cand_pos + 1u];
    uint32_t avail = len - (cand_pos + 1u);
    uint32_t n = (avail < max_draft) ? avail : max_draft;
    if (n > 32u) n = 32u;
    if (n == 0u) return;

    /* Deduplicate by first continuation token (keep longest match, tie-break most recent) */
    for (uint32_t i = 0u; i < *nb; ++i) {
        if (branches[i].tokens[0] == next0) {
            if (ml > branches[i].match_len) {
                branches[i].match_len = ml;
                branches[i].len = n;
                for (uint32_t k = 0u; k < n; ++k) branches[i].tokens[k] = t[cand_pos + 1u + k];
            }
            return;
        }
    }
    uint32_t slot = *nb;
    if (slot < max_branches) {
        (*nb)++;
    } else {
        uint32_t worst = 0u;
        for (uint32_t i = 1u; i < max_branches; ++i) {
            if (branches[i].match_len < branches[worst].match_len) worst = i;
        }
        if (ml <= branches[worst].match_len) return;
        slot = worst;
    }
    branches[slot].match_len = ml;
    branches[slot].len = n;
    for (uint32_t k = 0u; k < n; ++k) branches[slot].tokens[k] = t[cand_pos + 1u + k];
}

uint32_t ik2_ngram_lookup_branches(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                   uint32_t max_draft, uint32_t max_branches,
                                   ik2_ngram_branch_t *out_branches) {
    if (!idx || !idx->tokens || !out_branches || max_draft == 0u || max_branches == 0u || idx->len < 2u) {
        return 0u;
    }
    if (max_branches > 4u) max_branches = 4u;
    const uint32_t *t = idx->tokens;
    const uint32_t len = idx->len;
    uint32_t nb = 0u;

    if (idx->cur_q >= 2 && (uint32_t)idx->cur_q + 1u < len && t[idx->cur_q] == cur_tok) {
        uint32_t ml = extend_match_backward(t, len, (uint32_t)idx->cur_q, cur_tok);
        if (ml >= 3u) insert_ngram_branch(out_branches, &nb, max_branches, t, len, (uint32_t)idx->cur_q, ml, max_draft);
    }
    if (len >= 11u) {
        uint32_t h12 = hash12(t + (len - 11u), cur_tok);
        int32_t p = idx->head12[h12];
        for (int hops = 0; p >= 11 && hops < 64; ++hops, p = idx->prev12[p]) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml >= 12u) insert_ngram_branch(out_branches, &nb, max_branches, t, len, up, ml, max_draft);
            }
        }
    }
    if (len >= 4u) {
        uint32_t h5 = hash5(t + (len - 4u), cur_tok);
        int32_t p = idx->head5[h5];
        for (int hops = 0; p >= 4 && hops < 64; ++hops, p = idx->prev5[p]) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml >= 5u) insert_ngram_branch(out_branches, &nb, max_branches, t, len, up, ml, max_draft);
            }
        }
    }
    if (nb < max_branches) {
        uint32_t h3 = hash3(t[len - 2u], t[len - 1u], cur_tok);
        int32_t p = idx->head3[h3];
        for (int hops = 0; p >= 2 && hops < 64; ++hops, p = idx->prev3[p]) {
            uint32_t up = (uint32_t)p;
            if (up + 1u < len && t[up] == cur_tok &&
                t[up - 1u] == t[len - 1u] && t[up - 2u] == t[len - 2u]) {
                uint32_t ml = extend_match_backward(t, len, up, cur_tok);
                if (ml >= 3u) insert_ngram_branch(out_branches, &nb, max_branches, t, len, up, ml, max_draft);
            }
        }
    }
    /* Sort branches descending by match_len */
    for (uint32_t i = 1u; i < nb; ++i) {
        ik2_ngram_branch_t key = out_branches[i];
        int j = (int)i - 1;
        while (j >= 0 && out_branches[j].match_len < key.match_len) {
            out_branches[j + 1] = out_branches[j];
            j--;
        }
        out_branches[j + 1] = key;
    }
    return nb;
}
