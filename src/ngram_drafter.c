/*
 * ngram_drafter.c — Generalized Online Suffix Automaton (SAM) M=64 Prefix-Trie
 * Speculative Drafter & Dynamic Van Gogh (gfx1033) Multi-Horizon Controller
 *
 * Target: exl3deck (Bare-Metal RDNA 2 / gfx1033 Inference Engine on Steam Deck OLED)
 * Standard: C11 (-O2 -Wall -Wextra -std=c11)
 */

#define _POSIX_C_SOURCE 200809L
#include "ngram_drafter.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * 1. Generation-Tagged Open-Addressed SAM Transition Hash Table
 * ============================================================================ */

static inline uint64_t sam_pack_key(int32_t state, uint32_t tok) {
    return ((uint64_t)(uint32_t)state << 32) | (uint64_t)tok;
}

static inline uint32_t sam_hash_key(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return (uint32_t)key & IK2_SAM_HT_MASK;
}

int32_t sam_get_trans(const ik2_ngram_index_t *idx, int32_t state, uint32_t tok) {
    if (!idx || !idx->ht || state < 0 || (uint32_t)state >= idx->sam_sz) {
        return -1;
    }
    const uint64_t key = sam_pack_key(state, tok);
    const uint32_t gen = idx->ht_gen;
    uint32_t slot = sam_hash_key(key);
    for (uint32_t probe = 0u; probe < IK2_SAM_HT_SIZE; ++probe) {
        const ik2_sam_ht_slot_t *s = &idx->ht[slot];
        if (s->gen != gen) {
            return -1;
        }
        if (s->key == key) {
            return s->dst;
        }
        slot = (slot + 1u) & IK2_SAM_HT_MASK;
    }
    return -1;
}

/* Insert or update transition (state, tok) -> dst; returns true if brand-new key */
static bool sam_put_trans_ht(ik2_ngram_index_t *idx, int32_t state, uint32_t tok, int32_t dst) {
    const uint64_t key = sam_pack_key(state, tok);
    const uint32_t gen = idx->ht_gen;
    uint32_t slot = sam_hash_key(key);
    for (uint32_t probe = 0u; probe < IK2_SAM_HT_SIZE; ++probe) {
        ik2_sam_ht_slot_t *s = &idx->ht[slot];
        if (s->gen != gen) {
            if (idx->ht_count >= IK2_SAM_HT_MAX_LOAD) {
                return false;
            }
            s->key = key;
            s->gen = gen;
            s->dst = dst;
            idx->ht_count++;
            return true;
        }
        if (s->key == key) {
            s->dst = dst;
            return false;
        }
        slot = (slot + 1u) & IK2_SAM_HT_MASK;
    }
    return false;
}

static void sam_set_trans(ik2_ngram_index_t *idx, int32_t state, uint32_t tok, int32_t dst) {
    bool is_new = sam_put_trans_ht(idx, state, tok, dst);
    if (is_new && idx->edge_sz < IK2_SAM_MAX_EDGES) {
        uint32_t e = idx->edge_sz++;
        idx->edge_tok[e]          = tok;
        idx->edge_next[e]         = idx->sam_edge_head[state];
        idx->sam_edge_head[state] = (int32_t)e;
    }
}

static int32_t sam_alloc_state(ik2_ngram_index_t *idx, uint32_t length, int32_t first_pos) {
    if (idx->sam_sz >= IK2_SAM_MAX_STATES) {
        return -1;
    }
    uint32_t u = idx->sam_sz++;
    idx->sam_len[u]       = length;
    idx->sam_link[u]      = 0;
    idx->sam_first_pos[u] = first_pos;
    idx->sam_ready_pos[u] = -1;
    idx->sam_alt_pos[u]   = -1;
    idx->sam_occ[u]       = 0u;
    idx->sam_edge_head[u] = -1;
    return (int32_t)u;
}

/* ============================================================================
 * 2. SAM Lifecycle, Generalized Online Ukkonen Extension, & Utilities
 * ============================================================================ */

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

size_t ik2_ngram_json_escape_text(const char *src, size_t src_len, char *dst, size_t dst_cap) {
    static const char hex[17] = "0123456789abcdef";
    if (!src || src_len == 0u) {
        if (dst && dst_cap > 0u) dst[0] = '\0';
        return 0u;
    }
    size_t w = 0u;
    const size_t max_w = (dst && dst_cap > 0u) ? (dst_cap - 1u) : 0u;
    for (size_t i = 0u; i < src_len; ++i) {
        unsigned char c = (unsigned char)src[i];
        char tmp[6];
        size_t n = 1u;
        if (c == '"')       { tmp[0] = '\\'; tmp[1] = '"';  n = 2u; }
        else if (c == '\\') { tmp[0] = '\\'; tmp[1] = '\\'; n = 2u; }
        else if (c == '\n') { tmp[0] = '\\'; tmp[1] = 'n';  n = 2u; }
        else if (c == '\r') { tmp[0] = '\\'; tmp[1] = 'r';  n = 2u; }
        else if (c == '\t') { tmp[0] = '\\'; tmp[1] = 't';  n = 2u; }
        else if (c == '\b') { tmp[0] = '\\'; tmp[1] = 'b';  n = 2u; }
        else if (c == '\f') { tmp[0] = '\\'; tmp[1] = 'f';  n = 2u; }
        else if (c < 0x20u) {
            tmp[0] = '\\'; tmp[1] = 'u'; tmp[2] = '0'; tmp[3] = '0';
            tmp[4] = hex[(c >> 4) & 0xFu];
            tmp[5] = hex[c & 0xFu];
            n = 6u;
        } else {
            tmp[0] = (char)c;
        }
        if (dst) {
            if (w + n > max_w) break;
            memcpy(dst + w, tmp, n);
        }
        w += n;
    }
    if (dst && dst_cap > 0u) dst[w] = '\0';
    return w;
}

size_t ik2_ngram_json_unescape_text(const char *src, size_t src_len, char *dst, size_t dst_cap) {
    if (!src || src_len == 0u) {
        if (dst && dst_cap > 0u) dst[0] = '\0';
        return 0u;
    }
    size_t w = 0u;
    const size_t max_w = (dst && dst_cap > 0u) ? (dst_cap - 1u) : 0u;
    for (size_t i = 0u; i < src_len; ++i) {
        char out_c = src[i];
        if (out_c == '\\' && (i + 1u) < src_len) {
            char nx = src[i + 1u];
            if      (nx == 'n')  { out_c = '\n'; i++; }
            else if (nx == 'r')  { out_c = '\r'; i++; }
            else if (nx == 't')  { out_c = '\t'; i++; }
            else if (nx == '"')  { out_c = '"';  i++; }
            else if (nx == '\\') { out_c = '\\'; i++; }
            else if (nx == 'b')  { out_c = '\b'; i++; }
            else if (nx == 'f')  { out_c = '\f'; i++; }
            else if (nx == '/')  { out_c = '/';  i++; }
        }
        if (dst) {
            if (w >= max_w) break;
            dst[w] = out_c;
        }
        w++;
    }
    if (dst && dst_cap > 0u) dst[w] = '\0';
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
    if (idx->cf_samples[bucket] == 0u) return priors[bucket];
    if (idx->cf_samples[bucket] == 1u) {
        return 0.20f * priors[bucket] + 0.80f * idx->cf_ema_acc[bucket];
    }
    return idx->cf_ema_acc[bucket];
}

int ik2_ngram_init(ik2_ngram_index_t *idx) {
    if (!idx) return -EINVAL;
    memset(idx, 0, sizeof(*idx));

    idx->tokens        = (uint32_t *)malloc((size_t)IK2_NGRAM_MAX_HIST   * sizeof(uint32_t));
    idx->sam_len       = (uint32_t *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(uint32_t));
    idx->sam_link      = (int32_t  *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(int32_t));
    idx->sam_first_pos = (int32_t  *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(int32_t));
    idx->sam_ready_pos = (int32_t  *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(int32_t));
    idx->sam_alt_pos   = (int32_t  *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(int32_t));
    idx->sam_occ       = (uint16_t *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(uint16_t));
    idx->sam_edge_head = (int32_t  *)malloc((size_t)IK2_SAM_MAX_STATES   * sizeof(int32_t));
    idx->edge_tok      = (uint32_t *)malloc((size_t)IK2_SAM_MAX_EDGES    * sizeof(uint32_t));
    idx->edge_next     = (int32_t  *)malloc((size_t)IK2_SAM_MAX_EDGES    * sizeof(int32_t));
    idx->ht            = (ik2_sam_ht_slot_t *)calloc((size_t)IK2_SAM_HT_SIZE, sizeof(ik2_sam_ht_slot_t));

    if (!idx->tokens || !idx->sam_len || !idx->sam_link || !idx->sam_first_pos ||
        !idx->sam_ready_pos || !idx->sam_alt_pos || !idx->sam_occ ||
        !idx->sam_edge_head || !idx->edge_tok || !idx->edge_next || !idx->ht) {
        ik2_ngram_free(idx);
        return -ENOMEM;
    }

    idx->ht_gen = 0u;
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
    free(idx->ht);
    memset(idx, 0, sizeof(*idx));
}

void ik2_ngram_reset(ik2_ngram_index_t *idx) {
    if (!idx || !idx->ht || !idx->sam_len) return;

    idx->ht_gen++;
    if (idx->ht_gen == 0u) {
        memset(idx->ht, 0, (size_t)IK2_SAM_HT_SIZE * sizeof(ik2_sam_ht_slot_t));
        idx->ht_gen = 1u;
    }

    idx->ht_count     = 0u;
    idx->len          = 0u;
    idx->sam_sz       = 1u;
    idx->edge_sz      = 0u;
    idx->sam_last      = 0;
    idx->pending_last  = -1;
    idx->unary_run_len = 0u;
    idx->cur_q         = 0;

    idx->sam_len[0]       = 0u;
    idx->sam_link[0]      = -1;
    idx->sam_first_pos[0] = -1;
    idx->sam_ready_pos[0] = -1;
    idx->sam_alt_pos[0]   = -1;
    idx->sam_occ[0]       = 0u;
    idx->sam_edge_head[0] = -1;

    for (uint32_t b = 0u; b < IK2_NGRAM_CF_BUCKETS; ++b) {
        idx->cf_ema_acc[b] = 0.0f;
        idx->cf_samples[b] = 0u;
    }
}

/* Clone SAM state q at length target_len, preserving ready_pos/alt_pos/occ/edges */
static int32_t sam_clone_state(ik2_ngram_index_t *idx, int32_t q, uint32_t target_len) {
    int32_t clone = sam_alloc_state(idx, target_len, idx->sam_first_pos[q]);
    if (clone < 0) return -1;

    idx->sam_link[clone]      = idx->sam_link[q];
    idx->sam_ready_pos[clone] = idx->sam_ready_pos[q];
    idx->sam_alt_pos[clone]   = idx->sam_alt_pos[q];
    idx->sam_occ[clone]       = idx->sam_occ[q];

    for (int32_t e = idx->sam_edge_head[q]; e >= 0; e = idx->edge_next[e]) {
        uint32_t etok = idx->edge_tok[e];
        int32_t  edst = sam_get_trans(idx, q, etok);
        if (edst >= 0) {
            sam_set_trans(idx, clone, etok, edst);
        }
    }
    return clone;
}

/*
 * Commit ready continuation (prev_pos -> tok) across the suffix-link chain
 * of prev_last. Includes exact Period-1 fixed-point termination so 64K unary
 * runs (e.g. repeated spaces/zeroes) execute in O(N) total time.
 */
static void sam_commit_ready_continuation(ik2_ngram_index_t *idx,
                                          int32_t prev_last,
                                          uint32_t prev_pos,
                                          uint32_t next_tok) {
    bool same_tok = (idx->tokens[prev_pos] == next_tok);
    if (same_tok) {
        idx->unary_run_len++;
    } else {
        /* If a >=256-token pathological unary run just ended, flush deferred (prev_pos - 1 -> tokens[prev_pos])
         * across the full suffix chain once so shorter states record both unary and post-unary continuations! */
        if (idx->unary_run_len >= 256u && prev_pos >= 1u) {
            uint32_t unary_tok = idx->tokens[prev_pos];
            int32_t flush_r = (int32_t)(prev_pos - 1u);
            for (int32_t u = prev_last; u > 0; u = idx->sam_link[u]) {
                int32_t old_r = idx->sam_ready_pos[u];
                if (old_r < flush_r) {
                    if (old_r >= 0 && idx->tokens[(uint32_t)old_r + 1u] != unary_tok) {
                        idx->sam_alt_pos[u] = old_r;
                    }
                    idx->sam_ready_pos[u] = flush_r;
                }
            }
        }
        idx->unary_run_len = 0u;
    }

    uint32_t hops = 0u;
    for (int32_t u = prev_last; u > 0; u = idx->sam_link[u]) {
        int32_t old_r = idx->sam_ready_pos[u];
        /* Only activate O(N) hop cap on pathological >=256-token unary floods (runs <256 update 100% of links!) */
        if (same_tok &&
            idx->unary_run_len >= 256u &&
            hops >= 128u &&
            idx->sam_occ[u] >= 64u &&
            old_r >= 0 &&
            idx->tokens[(uint32_t)old_r + 1u] == next_tok) {
            break;
        }

        if (idx->sam_occ[u] < UINT16_MAX) {
            idx->sam_occ[u]++;
        }
        if (old_r < 0) {
            idx->sam_ready_pos[u] = (int32_t)prev_pos;
        } else {
            uint32_t old_tok = idx->tokens[(uint32_t)old_r + 1u];
            if (old_tok != next_tok) {
                idx->sam_alt_pos[u] = old_r;
            }
            idx->sam_ready_pos[u] = (int32_t)prev_pos;
        }
        hops++;
    }
}

void ik2_ngram_append_sentinel(ik2_ngram_index_t *idx) {
    if (!idx || !idx->tokens || idx->len >= IK2_NGRAM_MAX_HIST) return;
    /* Do NOT commit pending_last: tokens[pos] is SENTINEL, so prev_pos has no valid next token */
    idx->tokens[idx->len++] = IK2_NGRAM_SENTINEL;
    idx->sam_last      = 0;
    idx->pending_last  = -1;
    idx->unary_run_len = 0u;
    idx->cur_q         = 0;
}

void ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id) {
    if (!idx || !idx->tokens || idx->len >= IK2_NGRAM_MAX_HIST) return;

    if (token_id == IK2_NGRAM_SENTINEL) {
        ik2_ngram_append_sentinel(idx);
        return;
    }

    const uint32_t pos = idx->len++;
    idx->tokens[pos] = token_id;

    /* 1. Reveal token_id as the valid non-sentinel continuation for pos - 1 */
    if (pos > 0u && idx->pending_last > 0 && idx->tokens[pos - 1u] != IK2_NGRAM_SENTINEL) {
        sam_commit_ready_continuation(idx, idx->pending_last, pos - 1u, token_id);
    }

    /* 2. Generalized Online Ukkonen/Blumer SAM extension from p = idx->sam_last */
    int32_t p = idx->sam_last;
    int32_t existing = sam_get_trans(idx, p, token_id);
    if (existing >= 0) {
        /* Generalized multi-segment case: transition (p, token_id) already exists */
        if (idx->sam_len[existing] == idx->sam_len[p] + 1u) {
            idx->sam_last     = existing;
            idx->pending_last = existing;
            idx->cur_q        = existing;
            return;
        }
        int32_t clone = sam_clone_state(idx, existing, idx->sam_len[p] + 1u);
        if (clone < 0) {
            idx->sam_last     = existing;
            idx->pending_last = existing;
            idx->cur_q        = existing;
            return;
        }
        while (p >= 0 && sam_get_trans(idx, p, token_id) == existing) {
            sam_set_trans(idx, p, token_id, clone);
            p = idx->sam_link[p];
        }
        idx->sam_link[existing] = clone;
        idx->sam_last           = clone;
        idx->pending_last       = clone;
        idx->cur_q              = clone;
        return;
    }

    int32_t cur = sam_alloc_state(idx, idx->sam_len[p] + 1u, (int32_t)pos);
    if (cur < 0) {
        idx->pending_last = -1;
        return;
    }

    while (p >= 0 && sam_get_trans(idx, p, token_id) < 0) {
        sam_set_trans(idx, p, token_id, cur);
        p = idx->sam_link[p];
    }

    if (p < 0) {
        idx->sam_link[cur] = 0;
    } else {
        int32_t q = sam_get_trans(idx, p, token_id);
        if (idx->sam_len[p] + 1u == idx->sam_len[q]) {
            idx->sam_link[cur] = q;
        } else {
            int32_t clone = sam_clone_state(idx, q, idx->sam_len[p] + 1u);
            if (clone >= 0) {
                while (p >= 0 && sam_get_trans(idx, p, token_id) == q) {
                    sam_set_trans(idx, p, token_id, clone);
                    p = idx->sam_link[p];
                }
                idx->sam_link[q]   = clone;
                idx->sam_link[cur] = clone;
            } else {
                idx->sam_link[cur] = q;
            }
        }
    }

    idx->sam_last     = cur;
    idx->pending_last = cur;
    idx->cur_q        = cur;
}

void ik2_ngram_seed_span(ik2_ngram_index_t *idx, const uint32_t *toks, size_t n_toks) {
    if (!idx || !toks) return;
    for (size_t i = 0u; i < n_toks && idx->len < IK2_NGRAM_MAX_HIST; ++i) {
        ik2_ngram_append(idx, toks[i]);
    }
    if (idx->len > 0u && idx->len < IK2_NGRAM_MAX_HIST &&
        idx->tokens[idx->len - 1u] != IK2_NGRAM_SENTINEL) {
        ik2_ngram_append_sentinel(idx);
    }
}

/* ============================================================================
 * 3. SAM State Machine Traversal & M=64 Speculative Prefix-Trie Drafter
 * ============================================================================ */

static inline void sam_advance_with_fallback(const ik2_ngram_index_t *idx,
                                             int32_t *state_io,
                                             uint32_t *ml_io,
                                             uint32_t tok) {
    int32_t  q  = *state_io;
    uint32_t ml = *ml_io;
    while (q > 0 && sam_get_trans(idx, q, tok) < 0) {
        q  = idx->sam_link[q];
        ml = (uint32_t)idx->sam_len[q];
    }
    int32_t nxt = sam_get_trans(idx, q, tok);
    if (nxt > 0) {
        q  = nxt;
        ml = ml + 1u;
    } else {
        q  = 0;
        ml = 0u;
    }
    *state_io = q;
    *ml_io    = ml;
}

static inline void sam_ensure_ready_state(const ik2_ngram_index_t *idx,
                                          int32_t *state_io,
                                          uint32_t *ml_io) {
    int32_t  q  = *state_io;
    uint32_t ml = *ml_io;
    while (q > 0 && idx->sam_ready_pos[q] < 0) {
        q = idx->sam_link[q];
        if (ml > (uint32_t)idx->sam_len[q]) {
            ml = (uint32_t)idx->sam_len[q];
        }
    }
    if (q <= 0) {
        ml = 0u;
    }
    *state_io = q;
    *ml_io    = ml;
}

int32_t ik2_ngram_query_root_state(const ik2_ngram_index_t *idx, uint32_t cur_tok, uint32_t *ml_out) {
    if (ml_out) *ml_out = 0u;
    if (!idx || !idx->tokens || !idx->sam_len || idx->sam_sz <= 1u ||
        idx->len < 2u || cur_tok == IK2_NGRAM_SENTINEL) {
        return -1;
    }
    int32_t q = idx->sam_last;
    if (q < 0 || (uint32_t)q >= idx->sam_sz) {
        return -1;
    }
    uint32_t ml = (q > 0) ? idx->sam_len[q] : 0u;
    sam_advance_with_fallback(idx, &q, &ml, cur_tok);
    sam_ensure_ready_state(idx, &q, &ml);
    if (q <= 0 || (uint32_t)q >= idx->sam_sz || idx->sam_ready_pos[q] < 0) {
        return -1;
    }
    if (ml_out) *ml_out = ml;
    return q;
}

typedef struct {
    int32_t  parent_node;   /* materialized parent index in out_tree (0 .. num_nodes-1) */
    uint32_t tok;           /* candidate token ID (!= IK2_NGRAM_SENTINEL) */
    int32_t  sam_state;     /* SAM state after consuming tok */
    uint32_t cur_match_len; /* matched suffix length after consuming tok */
    int32_t  stream_pos;    /* position in idx->tokens[] where tok was matched */
    float    ev_score;      /* path expected-acceptance weight for best-first expansion */
} ik2_sam_frontier_cand_t;

static bool frontier_push(ik2_sam_frontier_cand_t *q, uint32_t *q_len,
                          uint32_t q_cap, ik2_sam_frontier_cand_t item) {
    if (q_cap == 0u) return false;
    if (*q_len < q_cap) {
        q[(*q_len)++] = item;
        return true;
    }
    /* Defensive fallback if queue is full: replace worst candidate only if strictly better */
    uint32_t worst_i = 0u;
    for (uint32_t i = 1u; i < q_cap; ++i) {
        if (q[i].ev_score < q[worst_i].ev_score) worst_i = i;
    }
    if (item.ev_score > q[worst_i].ev_score) {
        q[worst_i] = item;
        return true;
    }
    return false;
}

static ik2_sam_frontier_cand_t frontier_pop_best(ik2_sam_frontier_cand_t *q, uint32_t *q_len) {
    uint32_t best_i = 0u;
    float    best_v = q[0].ev_score;
    for (uint32_t i = 1u; i < *q_len; ++i) {
        /* Tie-break by shallower parent_node so BFS order holds on equal scores */
        if (q[i].ev_score > best_v + 1e-7f ||
            (q[i].ev_score >= best_v - 1e-7f && q[i].parent_node < q[best_i].parent_node)) {
            best_v = q[i].ev_score;
            best_i = i;
        }
    }
    ik2_sam_frontier_cand_t out = q[best_i];
    for (uint32_t i = best_i + 1u; i < *q_len; ++i) {
        q[i - 1u] = q[i];
    }
    (*q_len)--;
    return out;
}

/* Enqueue 1 (unambiguous) or 2 (forked) child candidates from materialized node u */
static void sam_expand_frontier_node(const ik2_ngram_index_t *idx,
                                     int32_t u_node,
                                     uint32_t node_depth,
                                     uint32_t root_ml,
                                     int32_t q_state,
                                     uint32_t ml,
                                     int32_t stream_pos,
                                     float parent_ev,
                                     uint32_t cur_num_nodes,
                                     uint32_t max_nodes,
                                     uint32_t max_leaves,
                                     uint32_t *active_leaves_io,
                                     ik2_sam_frontier_cand_t *fq,
                                     uint32_t *fq_len,
                                     uint32_t fq_cap) {
    /* Internal nodes (u_node > 0) follow a concrete historical trajectory at stream_pos.
     * Stop cleanly when that trajectory hits end-of-history or a file/seed sentinel — NEVER
     * stitch cyclic De-Bruijn loops across EOF via 2-gram suffix-link fallbacks! */
    if (u_node > 0) {
        if (stream_pos < 0 || (uint32_t)stream_pos + 1u >= idx->len ||
            idx->tokens[(uint32_t)stream_pos + 1u] == IK2_NGRAM_SENTINEL) {
            return;
        }
    }

    sam_ensure_ready_state(idx, &q_state, &ml);
    if (u_node == 0 && (q_state <= 0 || ml < 2u || idx->sam_ready_pos[q_state] < 0)) {
        return;
    }

    int32_t  p1   = (q_state > 0) ? idx->sam_ready_pos[q_state] : -1;
    uint32_t tok1 = (p1 >= 0 && (uint32_t)p1 + 1u < idx->len) ? idx->tokens[(uint32_t)p1 + 1u] : IK2_NGRAM_SENTINEL;
    int32_t  p2   = (q_state > 0) ? idx->sam_alt_pos[q_state] : -1;
    uint32_t tok2 = (p2 >= 0 && (uint32_t)p2 + 1u < idx->len)
                        ? idx->tokens[(uint32_t)p2 + 1u]
                        : IK2_NGRAM_SENTINEL;

    /* Preserve exact trajectory cursor at internal nodes (even when tok_s == tok1, keep
     * p1 = stream_pos so the cursor never teleports to a newer occurrence near idx->len!) */
    if (u_node > 0) {
        uint32_t tok_s = idx->tokens[(uint32_t)stream_pos + 1u];
        if (tok_s != tok1) {
            p2   = p1;
            tok2 = tok1;
        }
        p1   = stream_pos;
        tok1 = tok_s;
    }

    if (tok1 == IK2_NGRAM_SENTINEL) {
        return;
    }

    /* Internal nodes (u_node > 0) may fork ONLY when p2 shares the full unbroken template prefix
     * from the root (ml >= root_ml + node_depth, zero suffix-link degradation) — eliminating
     * parasitic mid-sentence 3-gram forks while preserving true multi-branch template forks! */
    const bool coherent_prefix_fork = (u_node == 0)
                                          ? (ml >= 3u)
                                          : (ml >= 4u && ml >= root_ml + node_depth);
    const bool has_clean_alt = (p2 >= 0 &&
                                tok2 != IK2_NGRAM_SENTINEL &&
                                tok2 != tok1 &&
                                coherent_prefix_fork);

    const uint32_t min_fork_slack = (max_nodes >= 12u) ? 4u : 2u;
    const bool can_fork = has_clean_alt &&
                          (*active_leaves_io < max_leaves) &&
                          (*fq_len + 2u <= fq_cap) &&
                          (cur_num_nodes + *fq_len + min_fork_slack <= max_nodes);

    if (can_fork) {
        int32_t  q1  = q_state;
        uint32_t ml1 = ml;
        sam_advance_with_fallback(idx, &q1, &ml1, tok1);

        int32_t  q2  = q_state;
        uint32_t ml2 = ml;
        sam_advance_with_fallback(idx, &q2, &ml2, tok2);

        /* Recency-weighted split (0.58 / 0.42) ensures balanced best-first horizon
         * across all <= 4 active branches while prioritizing most recent edits */
        ik2_sam_frontier_cand_t c1 = {
            .parent_node   = u_node,
            .tok           = tok1,
            .sam_state     = q1,
            .cur_match_len = ml1,
            .stream_pos    = p1 + 1,
            .ev_score      = parent_ev * 0.58f
        };
        ik2_sam_frontier_cand_t c2 = {
            .parent_node   = u_node,
            .tok           = tok2,
            .sam_state     = q2,
            .cur_match_len = ml2,
            .stream_pos    = p2 + 1,
            .ev_score      = parent_ev * 0.42f
        };
        bool pushed1 = frontier_push(fq, fq_len, fq_cap, c1);
        bool pushed2 = frontier_push(fq, fq_len, fq_cap, c2);
        if (pushed1 && pushed2) {
            (*active_leaves_io)++;
        }
    } else {
        int32_t  q1  = q_state;
        uint32_t ml1 = ml;
        sam_advance_with_fallback(idx, &q1, &ml1, tok1);

        /* Smooth match-length confidence decay in [0.91, 0.985] */
        float step_decay = ((float)ml + 10.0f) / ((float)ml + 11.0f);
        if (has_clean_alt) {
            /* Unforked branch point carries higher divergence hazard */
            step_decay *= 0.62f;
        }
        ik2_sam_frontier_cand_t c1 = {
            .parent_node   = u_node,
            .tok           = tok1,
            .sam_state     = q1,
            .cur_match_len = ml1,
            .stream_pos    = p1 + 1,
            .ev_score      = parent_ev * step_decay
        };
        frontier_push(fq, fq_len, fq_cap, c1);
    }
}

uint32_t ik2_ngram_draft_tree_ex(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                 uint32_t max_nodes, uint32_t max_leaves,
                                 ik2_sam_tree_t *out_tree) {
    if (!out_tree) return 0u;

    memset(out_tree, 0, sizeof(*out_tree));
    if (max_nodes == 0u) return 0u;
    out_tree->num_nodes      = 1u;
    out_tree->tokens[0]      = cur_tok;
    out_tree->parent[0]      = -1;
    out_tree->depth[0]       = 0u;
    out_tree->anc_mask[0]    = (uint64_t)1u;
    out_tree->root_match_len = 0u;

    if (!idx || idx->sam_sz <= 1u || idx->len < 2u || cur_tok == IK2_NGRAM_SENTINEL) {
        return 0u;
    }
    if (max_nodes > IK2_SAM_TREE_MAX_NODES) {
        max_nodes = IK2_SAM_TREE_MAX_NODES;
    }
    if (max_leaves < 1u) max_leaves = 1u;
    if (max_leaves > IK2_SAM_TREE_MAX_LEAVES) max_leaves = IK2_SAM_TREE_MAX_LEAVES;

    /* 1. Find longest suffix match ending with cur_tok via O(1) live cursor */
    uint32_t ml_root = 0u;
    int32_t  q_root  = ik2_ngram_query_root_state(idx, cur_tok, &ml_root);

    /* Root eligibility: ml >= 3, OR ml == 2 ONLY if unambiguous (sam_alt_pos[q] < 0) */
    const bool valid_root = (q_root > 0) &&
                            (idx->sam_ready_pos[q_root] >= 0) &&
                            (ml_root >= 3u || (ml_root == 2u && idx->sam_alt_pos[q_root] < 0));
    if (!valid_root) {
        return 0u;
    }

    out_tree->root_match_len = ml_root;
    {
        int32_t rp0 = idx->sam_ready_pos[q_root];
        int32_t ap0 = idx->sam_alt_pos[q_root];
        uint32_t t_r = (rp0 >= 0 && (uint32_t)rp0 + 1u < idx->len) ? idx->tokens[(uint32_t)rp0 + 1u] : IK2_NGRAM_SENTINEL;
        uint32_t t_a = (ap0 >= 0 && (uint32_t)ap0 + 1u < idx->len) ? idx->tokens[(uint32_t)ap0 + 1u] : IK2_NGRAM_SENTINEL;
        out_tree->root_has_alt = (ap0 >= 0 && t_a != IK2_NGRAM_SENTINEL && t_a != t_r) ? 1u : 0u;
    }
    if (max_nodes <= 1u) {
        return 0u;
    }

    /* 2. Expected-Value best-first prefix-trie expansion (<= max_leaves active leaves) */
    ik2_sam_frontier_cand_t fq[16];
    uint32_t fq_len        = 0u;
    uint32_t active_leaves = 1u;

    sam_expand_frontier_node(idx, 0, 0u, ml_root, q_root, ml_root, idx->sam_ready_pos[q_root],
                             1.0f, out_tree->num_nodes, max_nodes, max_leaves,
                             &active_leaves, fq, &fq_len, 16u);

    while (fq_len > 0u && out_tree->num_nodes < max_nodes) {
        ik2_sam_frontier_cand_t best = frontier_pop_best(fq, &fq_len);
        if (best.tok == IK2_NGRAM_SENTINEL) {
            continue;
        }

        /* Defensive duplicate-sibling check under best.parent_node */
        bool dup_sibling = false;
        for (uint32_t j = (uint32_t)best.parent_node + 1u; j < out_tree->num_nodes; ++j) {
            if (out_tree->parent[j] == best.parent_node && out_tree->tokens[j] == best.tok) {
                dup_sibling = true;
                break;
            }
        }
        if (dup_sibling) {
            continue;
        }

        const uint32_t node_i = out_tree->num_nodes++;
        const uint32_t p_idx  = (uint32_t)best.parent_node;

        out_tree->tokens[node_i]   = best.tok;
        out_tree->parent[node_i]   = best.parent_node;
        out_tree->depth[node_i]    = out_tree->depth[p_idx] + 1u;
        out_tree->anc_mask[node_i] = out_tree->anc_mask[p_idx] | ((uint64_t)1u << node_i);

        if (out_tree->num_nodes < max_nodes) {
            sam_expand_frontier_node(idx, (int32_t)node_i, out_tree->depth[node_i], ml_root,
                                     best.sam_state, best.cur_match_len, best.stream_pos,
                                     best.ev_score, out_tree->num_nodes, max_nodes, max_leaves,
                                     &active_leaves, fq, &fq_len, 16u);
        }
    }

    return out_tree->num_nodes - 1u;
}

uint32_t ik2_ngram_draft_tree(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                              uint32_t max_nodes, ik2_sam_tree_t *out_tree) {
    return ik2_ngram_draft_tree_ex(idx, cur_tok, max_nodes, IK2_SAM_TREE_MAX_LEAVES, out_tree);
}

uint32_t ik2_sam_tree_count_leaves(const ik2_sam_tree_t *tree) {
    if (!tree || tree->num_nodes <= 1u) return 0u;
    uint32_t n = tree->num_nodes;
    if (n > IK2_SAM_TREE_MAX_NODES) n = IK2_SAM_TREE_MAX_NODES;

    uint64_t has_child_mask = 0ULL;
    for (uint32_t i = 1u; i < n; ++i) {
        int32_t p = tree->parent[i];
        if (p >= 0 && (uint32_t)p < i) {
            has_child_mask |= ((uint64_t)1u << (uint32_t)p);
        }
    }

    uint32_t leaves = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((has_child_mask & ((uint64_t)1u << i)) == 0ULL) {
            leaves++;
        }
    }
    return leaves;
}

/* Linear SAM draft wrapper (Round-1 drop-in compatible; read-only on cur_q) */
uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out) {
    if (match_n_out) *match_n_out = 0u;
    if (!idx || !out_draft || max_draft == 0u || idx->sam_sz <= 1u ||
        idx->len < 2u || cur_tok == IK2_NGRAM_SENTINEL) {
        return 0u;
    }

    uint32_t ml = 0u;
    int32_t  q  = ik2_ngram_query_root_state(idx, cur_tok, &ml);

    if (q <= 0 || idx->sam_ready_pos[q] < 0 ||
        !(ml >= 3u || (ml == 2u && idx->sam_alt_pos[q] < 0))) {
        return 0u;
    }
    if (match_n_out) *match_n_out = ml;

    uint32_t n = 0u;
    while (n < max_draft) {
        sam_ensure_ready_state(idx, &q, &ml);
        if (q <= 0 || ml < 2u || idx->sam_ready_pos[q] < 0) break;
        int32_t p1 = idx->sam_ready_pos[q];
        if ((uint32_t)p1 + 1u >= idx->len) break;
        uint32_t tok = idx->tokens[(uint32_t)p1 + 1u];
        if (tok == IK2_NGRAM_SENTINEL) break;
        out_draft[n++] = tok;
        sam_advance_with_fallback(idx, &q, &ml, tok);
    }
    return n;
}

uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out) {
    uint32_t ml = 0u;
    uint32_t n  = ik2_ngram_lookup(idx, cur_tok, max_draft, out_draft, &ml);
    if (match_len_out) *match_len_out = ml;
    if (bucket_out)    *bucket_out    = ik2_ngram_bucket(ml);
    return n;
}

/* ============================================================================
 * 4. Optimal Dynamic Tree-Budget Controller (Van Gogh / gfx1033 Renewal-Reward)
 * ============================================================================ */

void ik2_init_vangogh_cost_ms(float out_cost_ms[IK2_SAM_TREE_MAX_NODES + 1u]) {
    if (!out_cost_ms) return;
    static const uint32_t knots_m[5]  = {  1u,     8u,     16u,    32u,    64u    };
    static const float    knots_ms[5] = { 66.45f, 146.2f, 199.4f, 268.0f, 388.0f  };

    out_cost_ms[0] = knots_ms[0];
    for (uint32_t seg = 0u; seg < 4u; ++seg) {
        uint32_t m0 = knots_m[seg];
        uint32_t m1 = knots_m[seg + 1u];
        float    c0 = knots_ms[seg];
        float    c1 = knots_ms[seg + 1u];
        for (uint32_t m = m0; m <= m1; ++m) {
            float t = (float)(m - m0) / (float)(m1 - m0);
            out_cost_ms[m] = c0 + t * (c1 - c0);
        }
    }
}

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/*
 * Compute E[accepted_tokens] = 1 + E[draft_accepted] for a prefix-trie of
 * budget M in {1..64}, verified root match length ml0, B active branches (1..4),
 * and target model top-1 confidence p1.
 *
 * Uses a two-component Bayesian mixture combining SAM match-length + structural
 * multi-branch template evidence with target top-1 likelihood odds (zero libm):
 *   1. Block/Template Copy Component (posterior pi_block(ml0, B, p1)):
 *      High survival gamma_block in [0.955, 0.995] across deep horizons.
 *   2. Local Syntactic Idiom Component (1 - pi_block):
 *      Short geometric decay gamma_local = p1 * ml0 / (ml0 + 0.50), throttling
 *      noisy low-p1 bigrams to M=1 while unlocking M=64 on confident blocks.
 */
float ik2_estimate_accepted_tokens(uint32_t M,
                                   uint32_t root_match_len,
                                   uint32_t num_tree_branches,
                                   float target_top1_prob) {
    if (M <= 1u || root_match_len < 2u || num_tree_branches == 0u) {
        return 1.0f;
    }
    if (M > IK2_SAM_TREE_MAX_NODES) {
        M = IK2_SAM_TREE_MAX_NODES;
    }

    const uint32_t B  = (num_tree_branches > IK2_SAM_TREE_MAX_LEAVES)
                            ? IK2_SAM_TREE_MAX_LEAVES
                            : num_tree_branches;
    const float    p1 = clampf(target_top1_prob, 0.05f, 0.995f);
    const float    K  = (float)(M - 1u);

    /* 1. Effective path horizon H(M, B) in a B-leaf EV-balanced prefix trie */
    float H = K;
    if (B == 2u) {
        float t1 = 0.30f * K;
        if (t1 > 8.0f) t1 = 8.0f;
        H = t1 + 0.52f * (K - t1);
    } else if (B == 3u) {
        float t1 = 0.25f * K;
        if (t1 > 6.0f) t1 = 6.0f;
        float rem1 = K - t1;
        float l1 = 0.22f * rem1;
        if (l1 > 7.0f) l1 = 7.0f;
        float rem2 = rem1 - 2.0f * l1;
        if (rem2 < 0.0f) rem2 = 0.0f;
        H = t1 + l1 + 0.36f * rem2;
    } else if (B >= 4u) {
        float t1 = 0.22f * K;
        if (t1 > 6.0f) t1 = 6.0f;
        float rem1 = K - t1;
        float l1 = 0.22f * rem1;
        if (l1 > 7.0f) l1 = 7.0f;
        float rem2 = rem1 - 2.0f * l1;
        if (rem2 < 0.0f) rem2 = 0.0f;
        H = t1 + l1 + 0.27f * rem2;
    }

    /* 2. Bayesian block-copy posterior combining ml0, downstream multi-branch
     *    template structure (B > 1 requires >=3-gram downstream consensus), and
     *    target top-1 likelihood ratio p1 / (1.03 - p1) */
    /* Prevent single-token high p1 (e.g. 0.96 on deterministic punctuation/keywords) from
     * hallucinating a 64-token block copy when root_match_len < 6! */
    const float ml_f     = (float)root_match_len;
    const float ml_eff   = ml_f + ((root_match_len >= 5u) ? (1.25f * (float)(B - 1u)) : 0.0f);
    const float shifted  = (ml_eff > 3.25f) ? (ml_eff - 3.25f) : 0.0f;
    const float p1_blk   = (root_match_len < 6u && p1 > 0.84f) ? 0.84f : p1;
    const float lr_p1    = (p1_blk > 0.35f) ? (p1_blk / (1.03f - p1_blk)) : 0.0f;
    const float odds     = (root_match_len >= 4u)
                               ? (((shifted * shifted) / 24.0f) * (lr_p1 * lr_p1 * 0.12f))
                               : 0.0f;
    const float pi_block = odds / (1.0f + odds);

    const float gamma_block = clampf(0.955f + 0.041f * p1, 0.85f, 0.995f);
    const float gamma_local = clampf(p1 * (ml_f / (ml_f + 0.50f)), 0.05f, 0.86f);

    /* 3. Uncovered-branch hazard when M cannot deeply populate all B detected leaves */
    const uint32_t fit_branches = (M < 12u) ? 1u : ((M < 24u) ? 2u : ((M < 48u) ? 3u : 4u));
    const float    uncovered_pen = (B > fit_branches)
                                       ? ((B - fit_branches >= 2u) ? 0.50f : 0.72f)
                                       : 1.0f;

    const uint32_t full_steps = (uint32_t)H;
    const float    frac_step  = H - (float)full_steps;

    float s_block = 1.0f;
    float s_local = 1.0f;
    float exp_acc = 0.0f;

    for (uint32_t d = 0u; d <= full_steps; ++d) {
        if (d == full_steps && frac_step <= 1e-5f) {
            break;
        }
        s_block *= gamma_block;
        s_local *= gamma_local;

        if (d == 4u && uncovered_pen < 1.0f) {
            s_block *= uncovered_pen;
            s_local *= uncovered_pen;
        }

        float surv = pi_block * s_block + (1.0f - pi_block) * s_local;
        if (d < full_steps) {
            exp_acc += surv;
        } else {
            exp_acc += frac_step * surv;
        }
    }

    return 1.0f + exp_acc;
}

uint32_t ik2_choose_tree_budget(uint32_t root_match_len,
                                uint32_t num_tree_branches,
                                float target_top1_prob,
                                const float *calibrated_vangogh_cost_ms) {
    static const uint32_t candidates[5] = { 1u, 8u, 16u, 32u, 64u };
    float default_costs[IK2_SAM_TREE_MAX_NODES + 1u];
    const float *costs = calibrated_vangogh_cost_ms;

    if (!costs) {
        ik2_init_vangogh_cost_ms(default_costs);
        costs = default_costs;
    }

    /* Fast path: no valid root SAM match -> bypass tree verify (M=1) */
    if (root_match_len < 2u || num_tree_branches == 0u) {
        return 1u;
    }

    uint32_t best_m    = 1u;
    float    m1_cost   = (costs[1] > 1.0f) ? costs[1] : 66.45f;
    float    best_rate = 1.0f / m1_cost;

    for (uint32_t i = 1u; i < 5u; ++i) {
        uint32_t M       = candidates[i];
        float    gpu_ms  = (costs[M] > 1.0f) ? costs[M] : m1_cost;
        float    cpu_ms  = 0.004f + 0.0003f * (float)M;
        float    exp_tok = ik2_estimate_accepted_tokens(M, root_match_len,
                                                        num_tree_branches,
                                                        target_top1_prob);
        float    rate    = exp_tok / (gpu_ms + cpu_ms);

        /* Require 1.5% net throughput margin over smaller M to avoid tail-jitter upshifts */
        if (rate > 1.015f * best_rate) {
            best_rate = rate;
            best_m    = M;
        }
    }

    return best_m;
}

/* ============================================================================
 * Round-1 Compatibility Wrappers (backed by Generalized SAM + Prefix-Trie)
 * ============================================================================ */
void ik2_ngram_seed_tokens(ik2_ngram_index_t *idx, const uint32_t *tokens, uint32_t n_tokens) {
    ik2_ngram_seed_span(idx, tokens, (size_t)n_tokens);
}

void ik2_ngram_commit_cf(ik2_ngram_index_t *idx, int used_ngram, uint32_t n_acc) {
    (void)idx;
    (void)used_ngram;
    (void)n_acc;
}

uint32_t ik2_ngram_lookup_branches(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                   uint32_t max_draft, uint32_t max_branches,
                                   ik2_ngram_branch_t *out_branches) {
    if (!idx || !idx->tokens || !idx->sam_len || idx->sam_sz <= 1u ||
        !out_branches || max_draft == 0u || max_branches == 0u) return 0u;
    if (max_draft > 32u) max_draft = 32u;

    /* Query root state matching longest suffix ending in cur_tok via O(1) cursor */
    uint32_t ml = 0u;
    int32_t  q  = ik2_ngram_query_root_state(idx, cur_tok, &ml);
    if (q <= 0 || ml < 2u || idx->sam_ready_pos[q] < 0) return 0u;
    /* Ambiguous 2-gram guard (M-3): block ml == 2 whenever sam_alt_pos >= 0 */
    if (ml == 2u && idx->sam_alt_pos[q] >= 0) return 0u;

    int32_t starts[2] = { idx->sam_ready_pos[q], (ml >= 3u) ? idx->sam_alt_pos[q] : -1 };
    uint32_t nb = 0u;
    for (int s = 0; s < 2 && nb < max_branches; ++s) {
        int32_t p = starts[s];
        if (p < 0 || (uint32_t)p + 1u >= idx->len) continue;
        uint32_t first_tok = idx->tokens[(uint32_t)p + 1u];
        if (first_tok == IK2_NGRAM_SENTINEL) continue;
        if (nb > 0u && out_branches[0].tokens[0] == first_tok) continue;
        uint32_t d = 0u;
        while (d < max_draft && (uint32_t)p + 1u + d < idx->len) {
            uint32_t t = idx->tokens[(uint32_t)p + 1u + d];
            if (t == IK2_NGRAM_SENTINEL) break;
            out_branches[nb].tokens[d++] = t;
        }
        if (d > 0u) {
            out_branches[nb].len       = d;
            out_branches[nb].match_len = ml;
            nb++;
        }
    }
    return nb;
}


/* ============================================================================
 * 5. Wave-3: IK2SAM01 Pre-Indexed Binary SAM Snapshot & Leaf-Anchored Relay
 * ============================================================================ */

static inline uint64_t sam_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static inline uint64_t sam_read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t sam_wymum(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = (__uint128_t)a * (__uint128_t)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
#else
    uint64_t ha = a >> 32, la = (uint32_t)a;
    uint64_t hb = b >> 32, lb = (uint32_t)b;
    uint64_t rh = ha * hb, rm0 = ha * lb, rm1 = hb * la, rl = la * lb;
    uint64_t t = rl + (rm0 << 32);
    uint64_t c = (t < rl);
    uint64_t lo = t + (rm1 << 32);
    c += (lo < t);
    uint64_t hi = rh + (rm0 >> 32) + (rm1 >> 32) + c;
    return lo ^ hi;
#endif
}

static uint64_t sam_wyhash64(const void *data, size_t len, uint64_t seed) {
    static const uint64_t P0 = 0xa0761d6478bd642full;
    static const uint64_t P1 = 0xe7037ed1a0b428dbull;
    static const uint64_t P2 = 0x8ebc6af09c88c6e3ull;
    static const uint64_t P3 = 0x589965cc75374cc3ull;
    const uint8_t *p = (const uint8_t *)data;
    seed ^= sam_wymum(seed ^ P0, P1);
    uint64_t a = 0ull, b = 0ull;
    size_t i = len;
    if (i > 64u) {
        uint64_t see1 = seed, see2 = seed;
        do {
            seed = sam_wymum(sam_read_u64_le(p +  0) ^ P1, sam_read_u64_le(p +  8) ^ seed);
            see1 = sam_wymum(sam_read_u64_le(p + 16) ^ P2, sam_read_u64_le(p + 24) ^ see1);
            see2 = sam_wymum(sam_read_u64_le(p + 32) ^ P3, sam_read_u64_le(p + 40) ^ see2);
            seed = sam_wymum(sam_read_u64_le(p + 48) ^ P0, sam_read_u64_le(p + 56) ^ seed);
            p += 64;
            i -= 64;
        } while (i > 64u);
        seed ^= see1 ^ see2;
    }
    while (i > 16u) {
        seed = sam_wymum(sam_read_u64_le(p) ^ P1, sam_read_u64_le(p + 8) ^ seed);
        p += 16;
        i -= 16;
    }
    if (i >= 8u) {
        a = sam_read_u64_le(p);
        b = sam_read_u64_le(p + i - 8u);
    } else if (i > 0u) {
        a = ((uint64_t)p[0] << 16) | ((uint64_t)p[i >> 1] << 8) | (uint64_t)p[i - 1u];
        b = 0ull;
    }
    a ^= P1;
    b ^= seed;
    return sam_wymum(sam_wymum(a, b) ^ P0 ^ (uint64_t)len, P1);
}

typedef struct {
    char     magic[8];          /* "IK2SAM01" */
    uint32_t version;           /* 1u */
    uint32_t flags;             /* 0u */
    uint32_t len;
    uint32_t sam_sz;
    uint32_t edge_sz;
    uint32_t ht_count;
    int32_t  sam_last;
    int32_t  pending_last;
    uint32_t unary_run_len;
    uint32_t reserved0;
    uint64_t source_fingerprint;
    uint64_t payload_bytes;
    uint64_t payload_mac;
    uint64_t reserved1[5];
    uint64_t header_mac;
} ik2_sam_snap_hdr_t;

typedef struct {
    uint32_t slot;
    int32_t  dst;
    uint64_t key;
} ik2_sam_ht_entry_t;

static inline size_t sam_align8(size_t x) {
    return (x + 7u) & ~(size_t)7u;
}

static size_t sam_compute_payload_layout(uint32_t len, uint32_t sam_sz,
                                         uint32_t edge_sz, uint32_t ht_count,
                                         size_t offs[11]) {
    size_t cur = 0u;
    offs[0]  = cur; cur += sam_align8((size_t)len      * sizeof(uint32_t));           /* tokens */
    offs[1]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(uint32_t));           /* sam_len */
    offs[2]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(int32_t));            /* sam_link */
    offs[3]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(int32_t));            /* sam_first_pos */
    offs[4]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(int32_t));            /* sam_ready_pos */
    offs[5]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(int32_t));            /* sam_alt_pos */
    offs[6]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(uint16_t));           /* sam_occ */
    offs[7]  = cur; cur += sam_align8((size_t)sam_sz   * sizeof(int32_t));            /* sam_edge_head */
    offs[8]  = cur; cur += sam_align8((size_t)edge_sz  * sizeof(uint32_t));           /* edge_tok */
    offs[9]  = cur; cur += sam_align8((size_t)edge_sz  * sizeof(int32_t));            /* edge_next */
    offs[10] = cur; cur += sam_align8((size_t)ht_count * sizeof(ik2_sam_ht_entry_t)); /* ht_entries */
    return cur;
}

int ik2_ngram_file_fingerprint(const char *seed_path, uint64_t vocab_fp, uint64_t *fp_out) {
    if (!seed_path || !fp_out) return -EINVAL;
    int fd = open(seed_path, O_RDONLY);
    if (fd < 0) return -errno;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        int err = errno ? -errno : -EIO;
        close(fd);
        return err;
    }
    uint8_t sample[8192];
    size_t n_sample = 0u;
    size_t fsz = (size_t)st.st_size;
    if (fsz <= sizeof(sample)) {
        ssize_t nr = pread(fd, sample, fsz, 0);
        if (nr < 0) { close(fd); return -EIO; }
        n_sample = (size_t)nr;
    } else {
        ssize_t nr1 = pread(fd, sample, 4096u, 0);
        ssize_t nr2 = pread(fd, sample + 4096u, 4096u, (off_t)(fsz - 4096u));
        if (nr1 != 4096 || nr2 != 4096) { close(fd); return -EIO; }
        n_sample = 8192u;
    }
    close(fd);

    uint64_t meta[4] = {
        vocab_fp,
        (uint64_t)fsz,
        (uint64_t)st.st_mtim.tv_sec,
        (uint64_t)st.st_mtim.tv_nsec
    };
    uint64_t h_meta = sam_wyhash64(meta, sizeof(meta), 0x494B3253414D4650ull);
    *fp_out = sam_wyhash64(sample, n_sample, h_meta);
    if (*fp_out == 0ull) *fp_out = 1ull;
    return 0;
}

int ik2_ngram_save_snapshot(const ik2_ngram_index_t *idx, const char *snap_path,
                            uint64_t source_fingerprint) {
    if (!idx || !idx->tokens || !idx->ht || !snap_path || !snap_path[0]) return -EINVAL;
    if (idx->len > IK2_NGRAM_MAX_HIST || idx->sam_sz == 0u ||
        idx->sam_sz > IK2_SAM_MAX_STATES || idx->edge_sz > IK2_SAM_MAX_EDGES) {
        return -EINVAL;
    }

    const uint32_t gen = idx->ht_gen;
    uint32_t ht_count = 0u;
    for (uint32_t s = 0u; s < IK2_SAM_HT_SIZE; ++s) {
        if (idx->ht[s].gen == gen) ht_count++;
    }

    size_t offs[11];
    size_t payload_sz = sam_compute_payload_layout(idx->len, idx->sam_sz, idx->edge_sz, ht_count, offs);
    size_t total_sz   = sizeof(ik2_sam_snap_hdr_t) + payload_sz;
    uint8_t *buf = (uint8_t *)calloc(1u, total_sz);
    if (!buf) return -ENOMEM;

    uint8_t *pl = buf + sizeof(ik2_sam_snap_hdr_t);
    if (idx->len > 0u) {
        memcpy(pl + offs[0], idx->tokens, (size_t)idx->len * sizeof(uint32_t));
    }
    memcpy(pl + offs[1], idx->sam_len,       (size_t)idx->sam_sz * sizeof(uint32_t));
    memcpy(pl + offs[2], idx->sam_link,      (size_t)idx->sam_sz * sizeof(int32_t));
    memcpy(pl + offs[3], idx->sam_first_pos, (size_t)idx->sam_sz * sizeof(int32_t));
    memcpy(pl + offs[4], idx->sam_ready_pos, (size_t)idx->sam_sz * sizeof(int32_t));
    memcpy(pl + offs[5], idx->sam_alt_pos,   (size_t)idx->sam_sz * sizeof(int32_t));
    memcpy(pl + offs[6], idx->sam_occ,       (size_t)idx->sam_sz * sizeof(uint16_t));
    memcpy(pl + offs[7], idx->sam_edge_head, (size_t)idx->sam_sz * sizeof(int32_t));
    if (idx->edge_sz > 0u) {
        memcpy(pl + offs[8], idx->edge_tok,  (size_t)idx->edge_sz * sizeof(uint32_t));
        memcpy(pl + offs[9], idx->edge_next, (size_t)idx->edge_sz * sizeof(int32_t));
    }

    ik2_sam_ht_entry_t *hte = (ik2_sam_ht_entry_t *)(pl + offs[10]);
    uint32_t w = 0u;
    for (uint32_t s = 0u; s < IK2_SAM_HT_SIZE; ++s) {
        if (idx->ht[s].gen == gen) {
            hte[w].slot = s;
            hte[w].dst  = idx->ht[s].dst;
            hte[w].key  = idx->ht[s].key;
            w++;
        }
    }

    ik2_sam_snap_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, IK2_SAM_SNAP_MAGIC, 8);
    hdr.version            = IK2_SAM_SNAP_VERSION;
    hdr.len                = idx->len;
    hdr.sam_sz             = idx->sam_sz;
    hdr.edge_sz            = idx->edge_sz;
    hdr.ht_count           = ht_count;
    hdr.sam_last           = idx->sam_last;
    hdr.pending_last       = idx->pending_last;
    hdr.unary_run_len      = idx->unary_run_len;
    hdr.source_fingerprint = source_fingerprint;
    hdr.payload_bytes      = (uint64_t)payload_sz;
    hdr.payload_mac        = sam_wyhash64(pl, payload_sz, 0x53414D5041594C44ull);
    hdr.header_mac         = sam_wyhash64(&hdr, offsetof(ik2_sam_snap_hdr_t, header_mac), 0x53414D4844524D41ull);
    memcpy(buf, &hdr, sizeof(hdr));

    char tmp_path[1024];
    int n_fmt = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.XXXXXX", snap_path, (int)getpid());
    if (n_fmt <= 0 || (size_t)n_fmt >= sizeof(tmp_path)) {
        free(buf);
        return -ENAMETOOLONG;
    }
    int fd = mkstemp(tmp_path);
    if (fd < 0) {
        int err = -errno;
        free(buf);
        return err;
    }

    size_t done = 0u;
    int rc = 0;
    while (done < total_sz) {
        ssize_t nw = write(fd, buf + done, total_sz - done);
        if (nw < 0) {
            if (errno == EINTR) continue;
            rc = -errno;
            break;
        }
        if (nw == 0) { rc = -EIO; break; }
        done += (size_t)nw;
    }
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    if (close(fd) != 0 && rc == 0) rc = -errno;
    free(buf);

    if (rc != 0) {
        (void)unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, snap_path) != 0) {
        rc = -errno;
        (void)unlink(tmp_path);
        return rc;
    }
    return 0;
}

int ik2_ngram_load_snapshot(ik2_ngram_index_t *idx, const char *snap_path,
                            uint64_t expected_source_fp) {
    if (!idx || !idx->tokens || !idx->ht || !snap_path || !snap_path[0]) return -EINVAL;

    int fd = open(snap_path, O_RDONLY);
    if (fd < 0) return -errno;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ik2_sam_snap_hdr_t)) {
        close(fd);
        (void)unlink(snap_path);
        return -EBADMSG;
    }

    ik2_sam_snap_hdr_t hdr;
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        (void)unlink(snap_path);
        return -EBADMSG;
    }

    uint64_t want_hmac = sam_wyhash64(&hdr, offsetof(ik2_sam_snap_hdr_t, header_mac), 0x53414D4844524D41ull);
    if (memcmp(hdr.magic, IK2_SAM_SNAP_MAGIC, 8) != 0 ||
        hdr.version != IK2_SAM_SNAP_VERSION ||
        hdr.header_mac != want_hmac ||
        hdr.len > IK2_NGRAM_MAX_HIST ||
        hdr.sam_sz == 0u || hdr.sam_sz > IK2_SAM_MAX_STATES ||
        hdr.edge_sz > IK2_SAM_MAX_EDGES ||
        hdr.ht_count > IK2_SAM_HT_MAX_LOAD ||
        hdr.sam_last < 0 || (uint32_t)hdr.sam_last >= hdr.sam_sz ||
        hdr.pending_last < -1 || (hdr.pending_last >= 0 && (uint32_t)hdr.pending_last >= hdr.sam_sz)) {
        close(fd);
        (void)unlink(snap_path);
        return -EBADMSG;
    }

    if (expected_source_fp != 0ull && hdr.source_fingerprint != expected_source_fp) {
        close(fd);
        return -ENOENT;
    }

    size_t offs[11];
    size_t want_payload = sam_compute_payload_layout(hdr.len, hdr.sam_sz, hdr.edge_sz, hdr.ht_count, offs);
    if (hdr.payload_bytes != (uint64_t)want_payload ||
        (size_t)st.st_size != sizeof(ik2_sam_snap_hdr_t) + want_payload) {
        close(fd);
        (void)unlink(snap_path);
        return -EBADMSG;
    }

    uint8_t *pl = (uint8_t *)malloc(want_payload > 0u ? want_payload : 1u);
    if (!pl) {
        close(fd);
        return -ENOMEM;
    }

    size_t got = 0u;
    while (got < want_payload) {
        ssize_t nr = pread(fd, pl + got, want_payload - got, (off_t)(sizeof(ik2_sam_snap_hdr_t) + got));
        if (nr < 0) {
            if (errno == EINTR) continue;
            free(pl);
            close(fd);
            (void)unlink(snap_path);
            return -EBADMSG;
        }
        if (nr == 0) {
            free(pl);
            close(fd);
            (void)unlink(snap_path);
            return -EBADMSG;
        }
        got += (size_t)nr;
    }
    close(fd);

    /* Pre-commit payload MAC & index invariant check BEFORE touching idx! */
    if (sam_wyhash64(pl, want_payload, 0x53414D5041594C44ull) != hdr.payload_mac) {
        free(pl);
        (void)unlink(snap_path);
        return -EBADMSG;
    }

    const int32_t *s_link  = (const int32_t *)(pl + offs[2]);
    const int32_t *s_rpos  = (const int32_t *)(pl + offs[4]);
    const int32_t *s_apos  = (const int32_t *)(pl + offs[5]);
    const int32_t *s_ehead = (const int32_t *)(pl + offs[7]);
    const int32_t *e_next  = (const int32_t *)(pl + offs[9]);
    const ik2_sam_ht_entry_t *hte = (const ik2_sam_ht_entry_t *)(pl + offs[10]);

    if (s_link[0] != -1) {
        free(pl);
        (void)unlink(snap_path);
        return -EBADMSG;
    }
    for (uint32_t u = 1u; u < hdr.sam_sz; ++u) {
        if (s_link[u] < 0 || (uint32_t)s_link[u] >= hdr.sam_sz ||
            s_rpos[u] < -1 || (s_rpos[u] >= 0 && (uint32_t)s_rpos[u] >= hdr.len) ||
            s_apos[u] < -1 || (s_apos[u] >= 0 && (uint32_t)s_apos[u] >= hdr.len) ||
            s_ehead[u] < -1 || (s_ehead[u] >= 0 && (uint32_t)s_ehead[u] >= hdr.edge_sz)) {
            free(pl);
            (void)unlink(snap_path);
            return -EBADMSG;
        }
    }
    for (uint32_t e = 0u; e < hdr.edge_sz; ++e) {
        if (e_next[e] < -1 || (e_next[e] >= 0 && (uint32_t)e_next[e] >= hdr.edge_sz)) {
            free(pl);
            (void)unlink(snap_path);
            return -EBADMSG;
        }
    }
    uint32_t prev_slot = 0u;
    for (uint32_t i = 0u; i < hdr.ht_count; ++i) {
        uint32_t sl = hte[i].slot;
        int32_t  ds = hte[i].dst;
        uint32_t st_id = (uint32_t)(hte[i].key >> 32);
        if (sl >= IK2_SAM_HT_SIZE || (i > 0u && sl <= prev_slot) ||
            ds <= 0 || (uint32_t)ds >= hdr.sam_sz || st_id >= hdr.sam_sz) {
            free(pl);
            (void)unlink(snap_path);
            return -EBADMSG;
        }
        prev_slot = sl;
    }

    /* O(1) generation bump reset + sequential slice restore */
    ik2_ngram_reset(idx);
    const uint32_t gen = idx->ht_gen;

    idx->len           = hdr.len;
    idx->sam_sz        = hdr.sam_sz;
    idx->edge_sz       = hdr.edge_sz;
    idx->ht_count      = hdr.ht_count;
    idx->sam_last      = hdr.sam_last;
    idx->pending_last  = hdr.pending_last;
    idx->unary_run_len = hdr.unary_run_len;
    idx->cur_q         = hdr.sam_last;

    if (hdr.len > 0u) {
        memcpy(idx->tokens, pl + offs[0], (size_t)hdr.len * sizeof(uint32_t));
    }
    memcpy(idx->sam_len,       pl + offs[1], (size_t)hdr.sam_sz * sizeof(uint32_t));
    memcpy(idx->sam_link,      pl + offs[2], (size_t)hdr.sam_sz * sizeof(int32_t));
    memcpy(idx->sam_first_pos, pl + offs[3], (size_t)hdr.sam_sz * sizeof(int32_t));
    memcpy(idx->sam_ready_pos, pl + offs[4], (size_t)hdr.sam_sz * sizeof(int32_t));
    memcpy(idx->sam_alt_pos,   pl + offs[5], (size_t)hdr.sam_sz * sizeof(int32_t));
    memcpy(idx->sam_occ,       pl + offs[6], (size_t)hdr.sam_sz * sizeof(uint16_t));
    memcpy(idx->sam_edge_head, pl + offs[7], (size_t)hdr.sam_sz * sizeof(int32_t));
    if (hdr.edge_sz > 0u) {
        memcpy(idx->edge_tok,  pl + offs[8], (size_t)hdr.edge_sz * sizeof(uint32_t));
        memcpy(idx->edge_next, pl + offs[9], (size_t)hdr.edge_sz * sizeof(int32_t));
    }
    for (uint32_t i = 0u; i < hdr.ht_count; ++i) {
        uint32_t sl = hte[i].slot;
        idx->ht[sl].key = hte[i].key;
        idx->ht[sl].gen = gen;
        idx->ht[sl].dst = hte[i].dst;
    }

    free(pl);
    return 0;
}

uint32_t ik2_ngram_relay_linear_chain(const ik2_ngram_index_t *idx,
                                      uint32_t cur_tok,
                                      uint32_t *draft_toks_io,
                                      float    *draft_probs_io,
                                      uint32_t  in_draft_k,
                                      uint32_t  max_draft_k,
                                      bool      allow_repair,
                                      ik2_sam_relay_info_t *info_out) {
    if (info_out) memset(info_out, 0, sizeof(*info_out));
    if (!idx || !idx->tokens || !draft_toks_io || in_draft_k == 0u ||
        idx->sam_sz <= 1u || idx->len < 4u || cur_tok == IK2_NGRAM_SENTINEL) {
        return in_draft_k;
    }
    if (max_draft_k < in_draft_k) max_draft_k = in_draft_k;
    if (max_draft_k > IK2_SAM_TREE_MAX_NODES - 1u) {
        max_draft_k = IK2_SAM_TREE_MAX_NODES - 1u;
    }

    int32_t  q  = idx->sam_last;
    uint32_t ml = (q > 0) ? idx->sam_len[q] : 0u;
    sam_advance_with_fallback(idx, &q, &ml, cur_tok);

    int32_t  locked_pos  = -1;
    uint32_t anchor_step = 0u;
    uint32_t anchor_ml   = 0u;
    uint32_t repaired    = 0u;

    for (uint32_t s = 0u; s < in_draft_k; ++s) {
        uint32_t dtok = draft_toks_io[s];
        if (dtok == IK2_NGRAM_SENTINEL) return in_draft_k;

        if (locked_pos >= 0) {
            int32_t  qc  = q;
            uint32_t mlc = ml;
            sam_ensure_ready_state(idx, &qc, &mlc);
            bool ambig_here = (qc <= 0 || (mlc < 8u && idx->sam_alt_pos[qc] >= 0));
            if (!ambig_here &&
                (uint32_t)locked_pos + 1u < idx->len &&
                idx->tokens[(uint32_t)locked_pos + 1u] != IK2_NGRAM_SENTINEL) {
                uint32_t want_tok = idx->tokens[(uint32_t)locked_pos + 1u];
                if (dtok == want_tok) {
                    locked_pos++;
                    sam_advance_with_fallback(idx, &q, &ml, dtok);
                    continue;
                }
                float dp = draft_probs_io ? draft_probs_io[s] : 0.70f;
                if (allow_repair && dp < 0.68f) {
                    draft_toks_io[s] = want_tok;
                    if (draft_probs_io) draft_probs_io[s] = 0.90f;
                    repaired++;
                    locked_pos++;
                    sam_advance_with_fallback(idx, &q, &ml, want_tok);
                    continue;
                }
            }
            /* Historical trajectory forked or neural drafter confidently edited: drop lock cleanly */
            locked_pos = -1;
        }

        sam_advance_with_fallback(idx, &q, &ml, dtok);
        int32_t  qr  = q;
        uint32_t mlr = ml;
        sam_ensure_ready_state(idx, &qr, &mlr);
        if (qr <= 0 || idx->sam_ready_pos[qr] < 0) continue;

        int32_t rp = idx->sam_ready_pos[qr];
        if ((uint32_t)rp + 1u >= idx->len || idx->tokens[(uint32_t)rp + 1u] == IK2_NGRAM_SENTINEL) {
            continue;
        }

        /* Respect empirical counterfactual bucket health */
        uint32_t bkt = ik2_ngram_bucket(mlr);
        if (idx->cf_samples[bkt] >= 2u && ik2_ngram_expected_acc(idx, bkt) < 1.25f) {
            continue;
        }

        bool unambig = (idx->sam_alt_pos[qr] < 0);
        bool next_agrees = (s + 1u < in_draft_k && draft_toks_io[s + 1u] == idx->tokens[(uint32_t)rp + 1u]);
        bool low_next_conf = (s + 1u < in_draft_k && draft_probs_io && draft_probs_io[s + 1u] < 0.75f);
        /* Prompt-entity 2-gram tip anchor: unlocks unique single-occurrence call-transcript entities
         * (e.g. "AX-90482-TW", "2026-12-17T14:30", "+886-2-2541", CJK names) when DFlash2 reaches
         * a 2-token unique occurrence (`sam_occ == 1`) with >=2 unambiguous continuation tokens
         * and healthy bucket-0 counterfactual accuracy! */
        bool unique_entity_2gram = false;
        if (mlr == 2u && unambig && idx->sam_occ[qr] == 1u &&
            (idx->cf_samples[0] == 0u || ik2_ngram_expected_acc(idx, 0u) >= 1.85f)) {
            if (next_agrees) {
                unique_entity_2gram = true;
            } else if (s + 1u == in_draft_k &&
                       (!draft_probs_io || draft_probs_io[s] >= 0.72f) &&
                       (uint32_t)rp + 2u < idx->len &&
                       idx->tokens[(uint32_t)rp + 1u] != IK2_NGRAM_SENTINEL &&
                       idx->tokens[(uint32_t)rp + 2u] != IK2_NGRAM_SENTINEL) {
                int32_t q_next = sam_get_trans(idx, qr, idx->tokens[(uint32_t)rp + 1u]);
                if (q_next > 0 && idx->sam_occ[q_next] == 1u && idx->sam_alt_pos[q_next] < 0) {
                    unique_entity_2gram = true;
                }
            }
        }
        bool can_lock = (mlr >= 8u) ||
                        (mlr >= 4u && unambig) ||
                        (mlr == 3u && unambig && (s + 1u == in_draft_k || next_agrees || low_next_conf)) ||
                        unique_entity_2gram;
        if (can_lock) {
            locked_pos  = rp;
            anchor_step = s + 1u;
            anchor_ml   = mlr;
        }
    }

    uint32_t out_k = in_draft_k;
    float    extra_acc = 0.0f;

    if (locked_pos >= 0 && out_k < max_draft_k) {
        /* Conditional survival to tip: neural survival up to anchor_step, then workspace block survival */
        const float gamma_sam = (anchor_ml >= 6u) ? 0.96f : 0.93f;
        float p_tip = 1.0f;
        uint32_t pre_steps = (anchor_step > 0u && anchor_step <= in_draft_k) ? anchor_step : in_draft_k;
        for (uint32_t m = 0u; m < pre_steps; ++m) {
            float pm = draft_probs_io ? clampf(draft_probs_io[m], 0.05f, 0.99f) : 0.80f;
            p_tip *= pm;
        }
        for (uint32_t m = pre_steps; m < in_draft_k; ++m) {
            p_tip *= gamma_sam;
        }
        float surv = p_tip;

        while (out_k < max_draft_k && (uint32_t)locked_pos + 1u < idx->len) {
            int32_t  qr  = q;
            uint32_t mlr = ml;
            sam_ensure_ready_state(idx, &qr, &mlr);
            /* Stop extending if short-context trajectory reaches an ambiguous historical fork */
            if (qr > 0 && mlr < 8u && idx->sam_alt_pos[qr] >= 0) {
                break;
            }
            uint32_t ntok = idx->tokens[(uint32_t)locked_pos + 1u];
            if (ntok == IK2_NGRAM_SENTINEL) break;

            draft_toks_io[out_k] = ntok;
            surv *= gamma_sam;
            if (draft_probs_io) draft_probs_io[out_k] = gamma_sam;
            extra_acc += surv;
            out_k++;
            locked_pos++;
            sam_advance_with_fallback(idx, &q, &ml, ntok);
        }
    }

    if (info_out && (repaired > 0u || out_k > in_draft_k)) {
        info_out->anchor_step    = anchor_step;
        info_out->anchor_ml      = anchor_ml;
        info_out->repaired_slots = repaired;
        info_out->extended_slots = out_k - in_draft_k;
        info_out->est_extra_acc  = extra_acc;
    }
    return out_k;
}

uint32_t ik2_ngram_lookup_branches_seq(const ik2_ngram_index_t *idx,
                                       const uint32_t *path_toks, uint32_t path_len,
                                       uint32_t max_draft, uint32_t max_branches,
                                       ik2_ngram_branch_t *out_branches) {
    if (!idx || !path_toks || path_len == 0u || !out_branches ||
        max_draft == 0u || max_branches == 0u || idx->sam_sz <= 1u) {
        return 0u;
    }
    if (max_draft > 32u) max_draft = 32u;

    int32_t  q  = idx->sam_last;
    uint32_t ml = (q > 0) ? idx->sam_len[q] : 0u;
    for (uint32_t i = 0u; i < path_len; ++i) {
        if (path_toks[i] == IK2_NGRAM_SENTINEL) return 0u;
        sam_advance_with_fallback(idx, &q, &ml, path_toks[i]);
    }
    sam_ensure_ready_state(idx, &q, &ml);
    if (q <= 0 || ml < 3u || idx->sam_ready_pos[q] < 0) return 0u;
    if (path_len > 1u && ml < 4u) return 0u;

    int32_t starts[2] = { idx->sam_ready_pos[q], (ml >= 4u) ? idx->sam_alt_pos[q] : -1 };
    uint32_t nb = 0u;
    for (int s = 0; s < 2 && nb < max_branches; ++s) {
        int32_t p = starts[s];
        if (p < 0 || (uint32_t)p + 1u >= idx->len) continue;
        uint32_t first_tok = idx->tokens[(uint32_t)p + 1u];
        if (first_tok == IK2_NGRAM_SENTINEL) continue;
        if (nb > 0u && out_branches[0].tokens[0] == first_tok) continue;
        uint32_t d = 0u;
        while (d < max_draft && (uint32_t)p + 1u + d < idx->len) {
            uint32_t t = idx->tokens[(uint32_t)p + 1u + d];
            if (t == IK2_NGRAM_SENTINEL) break;
            out_branches[nb].tokens[d++] = t;
        }
        if (d > 0u) {
            out_branches[nb].len       = d;
            out_branches[nb].match_len = ml;
            nb++;
        }
    }
    return nb;
}
