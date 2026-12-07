/*
 * ngram_drafter.c — Online Ukkonen/Blumer Suffix Automaton (SAM) Co-Drafter & Workspace Seeder
 */

#include "ngram_drafter.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t hash_trans(uint64_t key) {
    key ^= key >> 33;
    key *= 0xFF51AFD7ED558CCDull;
    key ^= key >> 33;
    return (uint32_t)key & IK2_NGRAM_TRANS_MASK;
}

static inline int32_t sam_get_trans(const ik2_ngram_index_t *idx, int32_t state, uint32_t tok) {
    uint64_t key  = ((uint64_t)(uint32_t)state << 32) | (uint64_t)tok;
    uint32_t slot = hash_trans(key);
    uint16_t gen  = idx->cur_gen;
    while (idx->trans_gen[slot] == gen) {
        if (idx->trans_key[slot] == key) {
            return idx->trans_val[slot];
        }
        slot = (slot + 1u) & IK2_NGRAM_TRANS_MASK;
    }
    return -1;
}

/* Insert or update transition (state, tok) -> next_st; appends to state's outgoing list if new */
static inline void sam_put_trans(ik2_ngram_index_t *idx, int32_t state, uint32_t tok, int32_t next_st) {
    uint64_t key  = ((uint64_t)(uint32_t)state << 32) | (uint64_t)tok;
    uint32_t slot = hash_trans(key);
    uint16_t gen  = idx->cur_gen;
    while (idx->trans_gen[slot] == gen) {
        if (idx->trans_key[slot] == key) {
            idx->trans_val[slot] = next_st;
            return;
        }
        slot = (slot + 1u) & IK2_NGRAM_TRANS_MASK;
    }
    idx->trans_gen[slot] = gen;
    idx->trans_key[slot] = key;
    idx->trans_val[slot] = next_st;
    if (idx->num_edges < IK2_NGRAM_MAX_EDGES) {
        uint32_t e = idx->num_edges++;
        idx->edge_tok[e]          = tok;
        idx->edge_next[e]         = idx->sam_edge_head[state];
        idx->sam_edge_head[state] = (int32_t)e;
    }
}

size_t ik2_ngram_normalize_crlf(char *buf, size_t len) {
    if (!buf || len == 0u) return 0u;
    size_t w = 0u;
    for (size_t r = 0u; r < len; ++r) {
        if (buf[r] == '\r' && (r + 1u < len) && buf[r + 1u] == '\n') continue;
        buf[w++] = buf[r];
    }
    if (w < len) buf[w] = '\0';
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
    idx->tokens        = (uint32_t *)malloc((size_t)IK2_NGRAM_MAX_HIST * sizeof(uint32_t));
    idx->sam_len       = (uint32_t *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(uint32_t));
    idx->sam_link      = (int32_t  *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(int32_t));
    idx->sam_first_pos = (int32_t  *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(int32_t));
    idx->sam_ready_pos = (int32_t  *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(int32_t));
    idx->sam_alt_pos   = (int32_t  *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(int32_t));
    idx->sam_occ       = (uint16_t *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(uint16_t));
    idx->sam_edge_head = (int32_t  *)malloc((size_t)IK2_NGRAM_SAM_STATES * sizeof(int32_t));
    idx->edge_tok      = (uint32_t *)malloc((size_t)IK2_NGRAM_MAX_EDGES * sizeof(uint32_t));
    idx->edge_next     = (int32_t  *)malloc((size_t)IK2_NGRAM_MAX_EDGES * sizeof(int32_t));
    idx->trans_key     = (uint64_t *)malloc((size_t)IK2_NGRAM_TRANS_CAP * sizeof(uint64_t));
    idx->trans_val     = (int32_t  *)malloc((size_t)IK2_NGRAM_TRANS_CAP * sizeof(int32_t));
    idx->trans_gen     = (uint16_t *)calloc((size_t)IK2_NGRAM_TRANS_CAP, sizeof(uint16_t));
    if (!idx->tokens || !idx->sam_len || !idx->sam_link || !idx->sam_first_pos ||
        !idx->sam_ready_pos || !idx->sam_alt_pos || !idx->sam_occ ||
        !idx->sam_edge_head || !idx->edge_tok || !idx->edge_next ||
        !idx->trans_key || !idx->trans_val || !idx->trans_gen) {
        ik2_ngram_free(idx);
        return -ENOMEM;
    }
    idx->cur_gen = 0u;
    ik2_ngram_reset(idx);
    return 0;
}

void ik2_ngram_free(ik2_ngram_index_t *idx) {
    if (!idx) return;
    free(idx->tokens);
    free(idx->sam_len);
    free(idx->sam_link);
    free(idx->sam_first_pos);
    free(idx->sam_ready_pos);
    free(idx->sam_alt_pos);
    free(idx->sam_occ);
    free(idx->sam_edge_head);
    free(idx->edge_tok);
    free(idx->edge_next);
    free(idx->trans_key);
    free(idx->trans_val);
    free(idx->trans_gen);
    memset(idx, 0, sizeof(*idx));
}

void ik2_ngram_reset(ik2_ngram_index_t *idx) {
    if (!idx || !idx->trans_gen) return;
    idx->cur_gen++;
    if (idx->cur_gen == 0u) {
        memset(idx->trans_gen, 0, (size_t)IK2_NGRAM_TRANS_CAP * sizeof(uint16_t));
        idx->cur_gen = 1u;
    }
    idx->sam_len[0]       = 0u;
    idx->sam_link[0]      = -1;
    idx->sam_first_pos[0] = -1;
    idx->sam_ready_pos[0] = -1;
    idx->sam_alt_pos[0]   = -1;
    idx->sam_occ[0]       = 0u;
    idx->sam_edge_head[0] = -1;
    idx->num_edges        = 0u;
    idx->sam_sz           = 1u;
    idx->sam_last         = 0;

    idx->len        = 0u;
    idx->cur_q      = -1;
    idx->cur_q_next = -1;
    for (uint32_t b = 0u; b < IK2_NGRAM_CF_BUCKETS; ++b) {
        idx->cf_ema_acc[b] = 0.0f;
        idx->cf_samples[b] = 0u;
    }
}

void ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id) {
    if (!idx || !idx->tokens || idx->len >= IK2_NGRAM_MAX_HIST) return;
    if (idx->sam_sz + 2u >= IK2_NGRAM_SAM_STATES) return;

    uint32_t pos = idx->len++;
    idx->tokens[pos] = token_id;

    /* 1. Commit (pos - 1) as a ready continuation site (since tokens[pos] = token_id now exists!) */
    if (pos > 0u && token_id != IK2_NGRAM_SENTINEL && idx->tokens[pos - 1u] != IK2_NGRAM_SENTINEL) {
        int32_t prev_p = (int32_t)(pos - 1u);
        int32_t u      = idx->sam_last;
        for (int hops = 0; u > 0 && hops < 512; ++hops) {
            int32_t old_p = idx->sam_ready_pos[u];
            if (old_p >= 0 && (uint32_t)old_p + 1u < pos &&
                idx->tokens[(uint32_t)old_p + 1u] != token_id &&
                idx->tokens[(uint32_t)old_p + 1u] != IK2_NGRAM_SENTINEL) {
                idx->sam_alt_pos[u] = old_p;
            }
            idx->sam_ready_pos[u] = prev_p;
            if (idx->sam_occ[u] < 65535u) idx->sam_occ[u]++;
            u = idx->sam_link[u];
        }
    }

    if (token_id == IK2_NGRAM_SENTINEL) {
        idx->sam_last = 0;
        return;
    }

    /* 2. Generalized Ukkonen O(1)-amortized online Suffix Automaton extension:
     *    Handle existing transition (sam_last, token_id) after sentinel reset cleanly! */
    int32_t p  = idx->sam_last;
    int32_t ex = sam_get_trans(idx, p, token_id);
    if (ex >= 0) {
        if (idx->sam_len[p] + 1u == idx->sam_len[ex]) {
            idx->sam_last = ex;
            return;
        }
        int32_t clone = (int32_t)(idx->sam_sz++);
        idx->sam_len[clone]       = idx->sam_len[p] + 1u;
        idx->sam_link[clone]      = idx->sam_link[ex];
        idx->sam_first_pos[clone] = idx->sam_first_pos[ex];
        idx->sam_ready_pos[clone] = idx->sam_ready_pos[ex];
        idx->sam_alt_pos[clone]   = idx->sam_alt_pos[ex];
        idx->sam_occ[clone]       = idx->sam_occ[ex];
        idx->sam_edge_head[clone] = -1;
        for (int32_t e = idx->sam_edge_head[ex]; e >= 0; e = idx->edge_next[e]) {
            uint32_t etok = idx->edge_tok[e];
            int32_t  etgt = sam_get_trans(idx, ex, etok);
            if (etgt >= 0) sam_put_trans(idx, clone, etok, etgt);
        }
        idx->sam_link[ex] = clone;
        while (p >= 0 && sam_get_trans(idx, p, token_id) == ex) {
            sam_put_trans(idx, p, token_id, clone);
            p = idx->sam_link[p];
        }
        idx->sam_last = clone;
        return;
    }

    int32_t cur = (int32_t)(idx->sam_sz++);
    idx->sam_len[cur]       = idx->sam_len[p] + 1u;
    idx->sam_first_pos[cur] = (int32_t)pos;
    idx->sam_ready_pos[cur] = -1;
    idx->sam_alt_pos[cur]   = -1;
    idx->sam_occ[cur]       = 0u;
    idx->sam_edge_head[cur] = -1;

    while (p >= 0 && sam_get_trans(idx, p, token_id) < 0) {
        sam_put_trans(idx, p, token_id, cur);
        p = idx->sam_link[p];
    }

    if (p < 0) {
        idx->sam_link[cur] = 0;
    } else {
        int32_t q = sam_get_trans(idx, p, token_id);
        if (idx->sam_len[p] + 1u == idx->sam_len[q]) {
            idx->sam_link[cur] = q;
        } else {
            int32_t clone = (int32_t)(idx->sam_sz++);
            idx->sam_len[clone]       = idx->sam_len[p] + 1u;
            idx->sam_link[clone]      = idx->sam_link[q];
            idx->sam_first_pos[clone] = idx->sam_first_pos[q];
            idx->sam_ready_pos[clone] = idx->sam_ready_pos[q];
            idx->sam_alt_pos[clone]   = idx->sam_alt_pos[q];
            idx->sam_occ[clone]       = idx->sam_occ[q];
            idx->sam_edge_head[clone] = -1;

            /* Exact O(out_degree(q)) transition clone via q's outgoing token list */
            for (int32_t e = idx->sam_edge_head[q]; e >= 0; e = idx->edge_next[e]) {
                uint32_t etok = idx->edge_tok[e];
                int32_t  etgt = sam_get_trans(idx, q, etok);
                if (etgt >= 0) {
                    sam_put_trans(idx, clone, etok, etgt);
                }
            }

            idx->sam_link[q]   = clone;
            idx->sam_link[cur] = clone;
            while (p >= 0 && sam_get_trans(idx, p, token_id) == q) {
                sam_put_trans(idx, p, token_id, clone);
                p = idx->sam_link[p];
            }
        }
    }
    idx->sam_last = cur;
}

void ik2_ngram_seed_tokens(ik2_ngram_index_t *idx, const uint32_t *tokens, uint32_t n_tokens) {
    if (!idx || !tokens || n_tokens == 0u) return;
    /* Reserve at least half of the 64K history buffer for live prompt + generation */
    uint32_t budget = (IK2_NGRAM_MAX_HIST / 2u);
    uint32_t start  = (n_tokens > budget) ? (n_tokens - budget) : 0u;
    for (uint32_t i = start; i < n_tokens; ++i) {
        if (idx->len + 2u >= budget) break;
        ik2_ngram_append(idx, tokens[i]);
    }
    ik2_ngram_append(idx, IK2_NGRAM_SENTINEL);
    idx->cur_q      = -1;
    idx->cur_q_next = -1;
}

static uint32_t copy_valid_continuation(const uint32_t *t, uint32_t len,
                                        uint32_t start_pos, uint32_t max_draft,
                                        uint32_t *out_draft) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < max_draft && start_pos + 1u + i < len; ++i) {
        uint32_t tok = t[start_pos + 1u + i];
        if (tok == IK2_NGRAM_SENTINEL) break;
        out_draft[n++] = tok;
    }
    return n;
}

static uint32_t extend_match_backward(const uint32_t *t, uint32_t len, uint32_t cand_pos, uint32_t cur_tok) {
    if (cand_pos >= len || t[cand_pos] != cur_tok || cur_tok == IK2_NGRAM_SENTINEL) return 0u;
    uint32_t m = 1u;
    uint32_t max_k = IK2_NGRAM_MAX_BACK;
    if (cand_pos + 1u < max_k) max_k = cand_pos + 1u;
    if (len + 1u < max_k)      max_k = len + 1u;
    while (m < max_k) {
        uint32_t a = t[cand_pos - m];
        uint32_t b = t[len - m];
        if (a != b || a == IK2_NGRAM_SENTINEL) break;
        m++;
    }
    return m;
}

/* Pick valid continuation endpos for SAM state `u`: prefers most recent `ready_pos`, else `first_pos` */
static inline int32_t pick_state_pos(const ik2_ngram_index_t *idx, int32_t u) {
    int32_t rp = idx->sam_ready_pos[u];
    if (rp >= 0 && (uint32_t)rp + 1u < idx->len && idx->tokens[(uint32_t)rp + 1u] != IK2_NGRAM_SENTINEL) {
        return rp;
    }
    int32_t fp = idx->sam_first_pos[u];
    if (fp >= 0 && (uint32_t)fp + 1u < idx->len && idx->tokens[(uint32_t)fp + 1u] != IK2_NGRAM_SENTINEL) {
        return fp;
    }
    return -1;
}

static uint32_t sam_lookup_impl(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                uint32_t max_draft, uint32_t *out_draft,
                                uint32_t *match_len_out, int32_t *best_pos_out) {
    if (match_len_out) *match_len_out = 0u;
    if (best_pos_out)  *best_pos_out  = -1;
    if (!idx || !idx->tokens || !out_draft || max_draft == 0u || idx->len < 1u) return 0u;
    if (cur_tok == IK2_NGRAM_SENTINEL) return 0u;

    const uint32_t *t   = idx->tokens;
    const uint32_t  len = idx->len;

    /* Priority 0: O(1) active continuation cursor `cur_q` if still matching >= 3 tokens */
    if (idx->cur_q >= 2 && (uint32_t)idx->cur_q + 1u < len &&
        t[idx->cur_q] == cur_tok && t[(uint32_t)idx->cur_q + 1u] != IK2_NGRAM_SENTINEL) {
        uint32_t ml = extend_match_backward(t, len, (uint32_t)idx->cur_q, cur_tok);
        if (ml >= 3u) {
            uint32_t n = copy_valid_continuation(t, len, (uint32_t)idx->cur_q, max_draft, out_draft);
            if (n > 0u) {
                if (match_len_out) *match_len_out = ml;
                if (best_pos_out)  *best_pos_out  = idx->cur_q;
                return n;
            }
        }
    }

    /* Priority 1: O(1)-amortized Suffix Automaton Maximal Exact Match walk from `sam_last` */
    int32_t v = idx->sam_last;
    int32_t w = -1;
    while (v >= 0) {
        w = sam_get_trans(idx, v, cur_tok);
        if (w >= 0) break;
        v = idx->sam_link[v];
    }
    if (v < 0 || w <= 0) return 0u;

    uint32_t ml = idx->sam_len[v] + 1u;

    /* Find deepest suffix state of `w` that already has a committed continuation in [0..len-2] */
    int32_t u = w;
    int32_t best_pos = -1;
    while (u > 0) {
        best_pos = pick_state_pos(idx, u);
        if (best_pos >= 0) {
            if (u != w && idx->sam_len[u] < ml) {
                ml = idx->sam_len[u];
            }
            break;
        }
        u = idx->sam_link[u];
    }

    if (best_pos < 0) return 0u;

    /* Confidence gate:
     *   - ml >= 3: always accept (exact >=3-gram Maximal Exact Match, zero collision loss!)
     *   - ml == 2: accept ONLY when deterministic / low branch entropy (unique continuation:
     *              alt_pos < 0 and <= 3 occurrences, e.g. rare identifier bigram) */
    if (ml < 2u) return 0u;
    if (ml == 2u && (idx->sam_alt_pos[u] >= 0 || idx->sam_occ[u] > 3u)) return 0u;

    uint32_t n = copy_valid_continuation(t, len, (uint32_t)best_pos, max_draft, out_draft);
    if (n == 0u) return 0u;
    if (ml > IK2_NGRAM_MAX_BACK) ml = IK2_NGRAM_MAX_BACK;
    if (match_len_out) *match_len_out = ml;
    if (best_pos_out)  *best_pos_out  = best_pos;
    return n;
}

uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out) {
    uint32_t ml  = 0u;
    int32_t bpos = -1;
    uint32_t n   = sam_lookup_impl(idx, cur_tok, max_draft, out_draft, &ml, &bpos);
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
    return sam_lookup_impl(idx, cur_tok, max_draft, out_draft, match_n_out, NULL);
}

static void push_branch_candidate(ik2_ngram_branch_t *out_branches, uint32_t *nb,
                                  uint32_t max_branches, const uint32_t *t, uint32_t len,
                                  int32_t pos, uint32_t ml, uint32_t max_draft) {
    if (pos < 0 || (uint32_t)pos + 1u >= len || ml < 2u || *nb >= max_branches) return;
    uint32_t next0 = t[(uint32_t)pos + 1u];
    if (next0 == IK2_NGRAM_SENTINEL) return;
    for (uint32_t i = 0u; i < *nb; ++i) {
        if (out_branches[i].len > 0u && out_branches[i].tokens[0] == next0) return;
    }
    uint32_t cap = (max_draft <= 32u) ? max_draft : 32u;
    ik2_ngram_branch_t *br = &out_branches[*nb];
    br->len = copy_valid_continuation(t, len, (uint32_t)pos, cap, br->tokens);
    if (br->len > 0u) {
        br->match_len = (ml <= IK2_NGRAM_MAX_BACK) ? ml : IK2_NGRAM_MAX_BACK;
        (*nb)++;
    }
}

uint32_t ik2_ngram_lookup_branches(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                   uint32_t max_draft, uint32_t max_branches,
                                   ik2_ngram_branch_t *out_branches) {
    if (!idx || !idx->tokens || !out_branches || max_draft == 0u ||
        max_branches == 0u || idx->len < 1u || cur_tok == IK2_NGRAM_SENTINEL) {
        return 0u;
    }
    const uint32_t *t   = idx->tokens;
    const uint32_t  len = idx->len;
    uint32_t nb = 0u;

    if (idx->cur_q >= 2 && (uint32_t)idx->cur_q + 1u < len && t[idx->cur_q] == cur_tok) {
        uint32_t ml = extend_match_backward(t, len, (uint32_t)idx->cur_q, cur_tok);
        if (ml >= 3u) {
            push_branch_candidate(out_branches, &nb, max_branches, t, len, idx->cur_q, ml, max_draft);
        }
    }

    int32_t v = idx->sam_last;
    int32_t w = -1;
    while (v >= 0) {
        w = sam_get_trans(idx, v, cur_tok);
        if (w >= 0) break;
        v = idx->sam_link[v];
    }
    if (v < 0 || w <= 0) return nb;

    uint32_t cur_ml = idx->sam_len[v] + 1u;
    int32_t  u      = w;
    while (u > 0 && nb < max_branches) {
        uint32_t ml = (u == w) ? cur_ml : idx->sam_len[u];
        if (ml < 2u) break;
        if (ml == 2u && (idx->sam_alt_pos[u] >= 0 || idx->sam_occ[u] > 3u)) break;
        int32_t p1 = pick_state_pos(idx, u);
        if (p1 >= 0) {
            push_branch_candidate(out_branches, &nb, max_branches, t, len, p1, ml, max_draft);
        }
        if (nb < max_branches && ml >= 3u && idx->sam_alt_pos[u] >= 0) {
            push_branch_candidate(out_branches, &nb, max_branches, t, len, idx->sam_alt_pos[u], ml, max_draft);
        }
        u = idx->sam_link[u];
    }
    return nb;
}
