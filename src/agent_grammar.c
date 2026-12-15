/*
 * agent_grammar.c — Bare-Metal Zero-Dependency Pushdown JSON-Schema & Tool-Call
 * Automaton, Schema-Forced Speculative Co-Drafter, and Streaming Stop Matcher
 *
 * Standard: Pure C11 (-O2 -Wall -Wextra -Werror -std=c11)
 */

#define _POSIX_C_SOURCE 200809L
#include "agent_grammar.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Multi-Pattern Streaming Stop-Sequence Matcher
 * ============================================================================ */

static uint64_t ag_wyhash_mix(uint64_t a, uint64_t b) {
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

static uint64_t ag_hash_bytes(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = seed ^ 0x9E3779B97F4A7C15ULL ^ (uint64_t)len;
    size_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, sizeof(w));
        h = ag_wyhash_mix(h ^ w, 0xBF58476D1CE4E5B9ULL);
    }
    uint64_t tail = 0ULL;
    for (size_t r = i; r < len; ++r) {
        tail |= (uint64_t)p[r] << ((r - i) * 8u);
    }
    return ag_wyhash_mix(h ^ tail, 0x94D049BB133111EBULL);
}

void ik2_stop_set_init(ik2_stop_set_t *set) {
    if (!set) return;
    memset(set, 0, sizeof(*set));
}

int ik2_stop_set_add(ik2_stop_set_t *set, const char *seq, size_t len) {
    if (!set || !seq || len == 0u) return -EINVAL;
    if (len >= IK2_MAX_STOP_LEN) return -ENAMETOOLONG;
    for (uint32_t i = 0u; i < set->count; ++i) {
        if (set->lens[i] == (uint16_t)len && memcmp(set->seqs[i], seq, len) == 0) {
            return 0; /* deduplicate */
        }
    }
    if (set->count >= IK2_MAX_STOP_SEQS) return -ENOSPC;
    uint32_t idx = set->count++;
    memcpy(set->seqs[idx], seq, len);
    set->seqs[idx][len] = '\0';
    set->lens[idx] = (uint16_t)len;
    if ((uint16_t)len > set->max_len) set->max_len = (uint16_t)len;
    return 0;
}

uint64_t ik2_stop_set_hash(const ik2_stop_set_t *set) {
    if (!set || set->count == 0u) return 0ULL;
    uint64_t h = 0x53544F5053455431ULL;
    for (uint32_t i = 0u; i < set->count; ++i) {
        h = ag_hash_bytes(set->seqs[i], set->lens[i], h + (uint64_t)(i + 1u));
    }
    return h ? h : 1ULL;
}

void ik2_stop_stream_init(ik2_stop_stream_t *st, const ik2_stop_set_t *set) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->set = set;
    st->matched_idx = -1;
}

bool ik2_stop_stream_push(ik2_stop_stream_t *st,
                          const char *piece, size_t piece_len,
                          char *emit_buf, size_t emit_cap,
                          size_t *emit_len_out) {
    if (emit_len_out) *emit_len_out = 0u;
    if (!st) return false;
    if (st->triggered) return true;

    if (!st->set || st->set->count == 0u) {
        size_t total_in = st->hold_len + piece_len;
        size_t out_n = 0u;
        if (st->hold_len > 0u) {
            size_t hn = (st->hold_len < emit_cap) ? st->hold_len : emit_cap;
            if (hn > 0u && emit_buf) memcpy(emit_buf, st->hold, hn);
            if (hn < st->hold_len) memmove(st->hold, st->hold + hn, st->hold_len - hn);
            st->hold_len -= hn;
            out_n += hn;
        }
        if (piece && piece_len > 0u) {
            size_t rem_cap = (emit_cap > out_n) ? (emit_cap - out_n) : 0u;
            size_t pn = (piece_len < rem_cap) ? piece_len : rem_cap;
            if (pn > 0u && emit_buf) memcpy(emit_buf + out_n, piece, pn);
            out_n += pn;
            if (pn < piece_len) {
                size_t spill = piece_len - pn;
                if (st->hold_len + spill > IK2_STOP_HOLD_CAP) spill = IK2_STOP_HOLD_CAP - st->hold_len;
                if (spill > 0u) {
                    memcpy(st->hold + st->hold_len, piece + pn, spill);
                    st->hold_len += spill;
                }
            }
        }
        (void)total_in;
        if (emit_len_out) *emit_len_out = out_n;
        return false;
    }
    if ((piece_len == 0u || !piece) && st->hold_len == 0u) return false;

    size_t emitted_total = 0u;
    size_t cursor = 0u;

    do {
        char work[IK2_STOP_HOLD_CAP + 512u];
        size_t hlen = st->hold_len;
        if (hlen > IK2_STOP_HOLD_CAP) hlen = IK2_STOP_HOLD_CAP;
        size_t rem_piece = (piece && cursor < piece_len) ? (piece_len - cursor) : 0u;
        size_t max_add = sizeof(work) - hlen;
        if (max_add > 512u) max_add = 512u;
        /* Bound chunk by remaining emit_cap so safe bytes are never silently dropped */
        size_t rem_emit = (emit_cap > emitted_total) ? (emit_cap - emitted_total) : 0u;
        if (rem_emit + IK2_MAX_STOP_LEN < hlen + max_add) {
            max_add = (rem_emit + IK2_MAX_STOP_LEN > hlen) ? (rem_emit + IK2_MAX_STOP_LEN - hlen) : 0u;
        }
        size_t plen = (rem_piece <= max_add) ? rem_piece : max_add;
        if (hlen > 0u) memcpy(work, st->hold, hlen);
        if (plen > 0u && piece) memcpy(work + hlen, piece + cursor, plen);
        cursor += plen;
        size_t total = hlen + plen;

        /* 1. Find earliest full match of any stop sequence in work[0..total) */
        size_t best_pos = total + 1u;
        int    best_idx = -1;
        for (uint32_t s = 0u; s < st->set->count; ++s) {
            size_t slen = st->set->lens[s];
            if (slen == 0u || slen > total) continue;
            const char *pat = st->set->seqs[s];
            for (size_t p = 0u; p + slen <= total; ++p) {
                if (p > best_pos) break;
                if (work[p] == pat[0] && memcmp(work + p, pat, slen) == 0) {
                    if (p < best_pos || (p == best_pos && (best_idx < 0 || slen > st->set->lens[best_idx]))) {
                        best_pos = p;
                        best_idx = (int)s;
                    }
                    break;
                }
            }
        }

        if (best_idx >= 0) {
            size_t emit_n = (best_pos < rem_emit) ? best_pos : rem_emit;
            if (emit_n > 0u && emit_buf) memcpy(emit_buf + emitted_total, work, emit_n);
            emitted_total  += emit_n;
            if (emit_len_out) *emit_len_out = emitted_total;
            st->hold_len    = 0u;
            st->triggered   = true;
            st->matched_idx = best_idx;
            return true;
        }

        /* 2. Compute longest suffix of work[0..total) that is a proper prefix of any stop sequence */
        size_t keep = 0u;
        for (uint32_t s = 0u; s < st->set->count; ++s) {
            size_t slen = st->set->lens[s];
            if (slen <= 1u) continue;
            size_t max_k = (slen - 1u < total) ? (slen - 1u) : total;
            const char *pat = st->set->seqs[s];
            for (size_t k = max_k; k > keep; --k) {
                if (memcmp(work + (total - k), pat, k) == 0) {
                    keep = k;
                    break;
                }
            }
        }
        if (keep >= IK2_STOP_HOLD_CAP) keep = IK2_STOP_HOLD_CAP - 1u;

        size_t safe_n = total - keep;
        size_t out_n  = (safe_n < rem_emit) ? safe_n : rem_emit;
        if (out_n > 0u && emit_buf) memcpy(emit_buf + emitted_total, work, out_n);
        emitted_total += out_n;

        size_t unemitted = total - out_n;
        if (unemitted > IK2_STOP_HOLD_CAP) unemitted = IK2_STOP_HOLD_CAP;
        if (unemitted > 0u) memcpy(st->hold, work + out_n, unemitted);
        st->hold_len = unemitted;

        if (plen == 0u && cursor < piece_len) {
            /* emit_buf is full; preserve remaining incoming bytes in hold if room */
            size_t rem_in = piece_len - cursor;
            size_t can_hold = (st->hold_len < IK2_STOP_HOLD_CAP) ? (IK2_STOP_HOLD_CAP - st->hold_len) : 0u;
            size_t add_h = (rem_in < can_hold) ? rem_in : can_hold;
            if (add_h > 0u && piece) {
                memcpy(st->hold + st->hold_len, piece + cursor, add_h);
                st->hold_len += add_h;
            }
            break;
        }
    } while (cursor < piece_len);

    if (emit_len_out) *emit_len_out = emitted_total;
    return false;
}

size_t ik2_stop_stream_flush(ik2_stop_stream_t *st,
                             char *emit_buf, size_t emit_cap) {
    if (!st || st->triggered || st->hold_len == 0u) return 0u;
    size_t n = (st->hold_len < emit_cap) ? st->hold_len : emit_cap;
    if (n > 0u && emit_buf) memcpy(emit_buf, st->hold, n);
    if (n < st->hold_len) {
        memmove(st->hold, st->hold + n, st->hold_len - n);
        st->hold_len -= n;
    } else {
        st->hold_len = 0u;
    }
    return n;
}

/* ============================================================================
 * 2. Minimal Zero-Malloc JSON Parser for JSON-Schema & OpenAI `tools` Specs
 * ============================================================================ */

typedef struct {
    const char *s;
    const char *end;
} ag_jcur_t;

static void ag_skip_ws(ag_jcur_t *c) {
    while (c->s < c->end && (unsigned char)*c->s <= ' ') c->s++;
}

static int ag_hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/*
 * Parse a JSON string literal into its exact JSON-escaped inner representation
 * (suitable for matching directly against model-emitted JSON string content!).
 */
static int ag_parse_schema_kw(ag_jcur_t *c, char *out, size_t cap) {
    ag_skip_ws(c);
    if (c->s >= c->end || *c->s != '"') return -1;
    c->s++;
    size_t w = 0u;
    while (c->s < c->end) {
        char ch = *c->s++;
        if (ch == '"') {
            if (out && cap > 0u) out[(w < cap) ? w : (cap - 1u)] = '\0';
            return 0;
        }
        if ((unsigned char)ch < 0x20u) return -1;
        if (ch == '\\') {
            if (c->s >= c->end) return -1;
            char e = *c->s++;
            if (e == 'u') {
                if (c->s + 4 > c->end) return -1;
                for (int k = 0; k < 4; ++k) if (ag_hex_val(c->s[k]) < 0) return -1;
                c->s += 4;
            }
            if (w + 1u < cap && out) out[w++] = e;
        } else {
            if (w + 1u < cap && out) out[w++] = ch;
            else w++;
        }
    }
    return -1;
}

static int ag_parse_escaped_inner(ag_jcur_t *c, char *out, size_t cap, uint16_t *len_out) {
    ag_skip_ws(c);
    if (c->s >= c->end || *c->s != '"') return -1;
    c->s++;
    size_t w = 0u;
    while (c->s < c->end) {
        char ch = *c->s++;
        if (ch == '"') {
            if (out && cap > 0u) out[(w < cap) ? w : (cap - 1u)] = '\0';
            if (len_out) *len_out = (uint16_t)w;
            return (w < cap) ? 0 : -ENOSPC;
        }
        if ((unsigned char)ch < 0x20u) return -1;
        if (ch == '\\') {
            if (c->s >= c->end) return -1;
            char e = *c->s++;
            if (e == '"' || e == '\\' || e == '/' || e == 'b' ||
                e == 'f' || e == 'n'  || e == 'r' || e == 't') {
                if (w + 2u >= cap) return -ENOSPC;
                if (out) { out[w] = '\\'; out[w + 1u] = e; }
                w += 2u;
            } else if (e == 'u') {
                if (c->s + 4 > c->end) return -1;
                for (int k = 0; k < 4; ++k) {
                    if (ag_hex_val(c->s[k]) < 0) return -1;
                }
                if (w + 6u >= cap) return -ENOSPC;
                if (out) {
                    out[w] = '\\'; out[w + 1u] = 'u';
                    memcpy(out + w + 2u, c->s, 4u);
                }
                w += 6u;
                c->s += 4;
            } else {
                return -1;
            }
        } else {
            if (w + 1u >= cap) return -ENOSPC;
            if (out) out[w] = ch;
            w++;
        }
    }
    return -1;
}

static int ag_parse_int(ag_jcur_t *c, int *val_out) {
    ag_skip_ws(c);
    if (c->s >= c->end) return -1;
    int sign = 1;
    if (*c->s == '-') { sign = -1; c->s++; }
    if (c->s >= c->end || !isdigit((unsigned char)*c->s)) return -1;
    long v = 0;
    while (c->s < c->end && isdigit((unsigned char)*c->s)) {
        v = v * 10 + (*c->s - '0');
        if (v > 1000000L) v = 1000000L;
        c->s++;
    }
    if (c->s < c->end && (*c->s == '.' || *c->s == 'e' || *c->s == 'E')) {
        while (c->s < c->end && (isdigit((unsigned char)*c->s) || *c->s == '.' ||
               *c->s == 'e' || *c->s == 'E' || *c->s == '+' || *c->s == '-')) {
            c->s++;
        }
    }
    if (val_out) *val_out = (int)(v * sign);
    return 0;
}

static int ag_parse_bool(ag_jcur_t *c, bool *val_out) {
    ag_skip_ws(c);
    if ((size_t)(c->end - c->s) >= 4u && memcmp(c->s, "true", 4u) == 0) {
        c->s += 4;
        if (val_out) *val_out = true;
        return 0;
    }
    if ((size_t)(c->end - c->s) >= 5u && memcmp(c->s, "false", 5u) == 0) {
        c->s += 5;
        if (val_out) *val_out = false;
        return 0;
    }
    return -1;
}

static int ag_skip_value(ag_jcur_t *c) {
    ag_skip_ws(c);
    if (c->s >= c->end) return -1;
    char ch = *c->s;
    if (ch == '"') {
        char dummy[4];
        ag_jcur_t tmp = *c;
        tmp.s++;
        while (tmp.s < tmp.end) {
            char b = *tmp.s++;
            if (b == '"') { *c = tmp; return 0; }
            if (b == '\\') {
                if (tmp.s >= tmp.end) return -1;
                tmp.s++;
            }
        }
        (void)dummy;
        return -1;
    }
    if (ch == '{') {
        c->s++;
        ag_skip_ws(c);
        if (c->s < c->end && *c->s == '}') { c->s++; return 0; }
        for (;;) {
            if (ag_skip_value(c) != 0) return -1;
            ag_skip_ws(c);
            if (c->s >= c->end || *c->s != ':') return -1;
            c->s++;
            if (ag_skip_value(c) != 0) return -1;
            ag_skip_ws(c);
            if (c->s < c->end && *c->s == ',') { c->s++; continue; }
            if (c->s < c->end && *c->s == '}') { c->s++; return 0; }
            return -1;
        }
    }
    if (ch == '[') {
        c->s++;
        ag_skip_ws(c);
        if (c->s < c->end && *c->s == ']') { c->s++; return 0; }
        for (;;) {
            if (ag_skip_value(c) != 0) return -1;
            ag_skip_ws(c);
            if (c->s < c->end && *c->s == ',') { c->s++; continue; }
            if (c->s < c->end && *c->s == ']') { c->s++; return 0; }
            return -1;
        }
    }
    if (ch == 't' || ch == 'f') {
        bool b = false;
        return ag_parse_bool(c, &b);
    }
    if (ch == 'n' && (size_t)(c->end - c->s) >= 4u && memcmp(c->s, "null", 4u) == 0) {
        c->s += 4;
        return 0;
    }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        int v = 0;
        return ag_parse_int(c, &v);
    }
    return -1;
}

static int ag_alloc_node(ik2_grammar_t *g, ik2_schema_type_t type) {
    if (g->num_nodes >= IK2_SCHEMA_MAX_NODES) return -ENOSPC;
    uint16_t id = g->num_nodes++;
    ik2_schema_node_t *n = &g->nodes[id];
    memset(n, 0, sizeof(*n));
    n->type        = type;
    n->max_str_len = 4096u;
    n->max_items   = 64u;
    return (int)id;
}

static int ag_compile_schema_obj(ik2_grammar_t *g, ag_jcur_t *c,
                                 char *err_buf, size_t err_cap) {
    ag_skip_ws(c);
    /* Support unwrap of {"name":..., "schema": {...}} (OpenAI response_format.json_schema) */
    if (c->s >= c->end || *c->s != '{') {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "expected '{' in JSON schema");
        return -EINVAL;
    }

    int nid = ag_alloc_node(g, IK2_SCH_ANY);
    if (nid < 0) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "schema exceeded %u AST nodes", IK2_SCHEMA_MAX_NODES);
        return nid;
    }

    bool saw_type = false;
    bool saw_props = false;
    bool explicit_addl = false;
    bool addl_val = false;
    bool unwrapped_schema = false;

    char req_names[IK2_SCHEMA_MAX_PROPS][IK2_SCHEMA_KEY_CAP];
    uint16_t req_lens[IK2_SCHEMA_MAX_PROPS];
    uint16_t n_req = 0u;

    c->s++;
    ag_skip_ws(c);
    if (c->s < c->end && *c->s == '}') {
        c->s++;
        return nid;
    }

    for (;;) {
        char key[64];
        if (ag_parse_schema_kw(c, key, sizeof(key)) != 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "invalid property key in schema");
            return -EINVAL;
        }
        ag_skip_ws(c);
        if (c->s >= c->end || *c->s != ':') return -EINVAL;
        c->s++;
        ag_skip_ws(c);

        if (strcmp(key, "schema") == 0 && !saw_type && !saw_props && c->s < c->end && *c->s == '{') {
            /* OpenAI json_schema wrapper {"name": "...", "strict": true, "schema": {...}} */
            int inner = ag_compile_schema_obj(g, c, err_buf, err_cap);
            if (inner < 0) return inner;
            g->nodes[nid] = g->nodes[inner];
            saw_type = true;
            unwrapped_schema = true;
        } else if (strcmp(key, "type") == 0) {
            char tstr[32];
            uint16_t tlen = 0u;
            if (c->s < c->end && *c->s == '[') {
                /* Union type like ["string", "null"] -> record nullable & pick primary type */
                c->s++;
                ag_skip_ws(c);
                ik2_schema_type_t chosen = IK2_SCH_ANY;
                bool saw_primary = false;
                bool saw_null = false;
                while (c->s < c->end && *c->s != ']') {
                    if (ag_parse_escaped_inner(c, tstr, sizeof(tstr), &tlen) != 0) return -EINVAL;
                    if (strcmp(tstr, "null") == 0) {
                        saw_null = true;
                    } else if (!saw_primary) {
                        if (strcmp(tstr, "object") == 0)       { chosen = IK2_SCH_OBJECT;  saw_primary = true; }
                        else if (strcmp(tstr, "array") == 0)   { chosen = IK2_SCH_ARRAY;   saw_primary = true; }
                        else if (strcmp(tstr, "string") == 0)  { chosen = IK2_SCH_STRING;  saw_primary = true; }
                        else if (strcmp(tstr, "integer") == 0) { chosen = IK2_SCH_INTEGER; saw_primary = true; }
                        else if (strcmp(tstr, "number") == 0)  { chosen = IK2_SCH_NUMBER;  saw_primary = true; }
                        else if (strcmp(tstr, "boolean") == 0) { chosen = IK2_SCH_BOOLEAN; saw_primary = true; }
                    }
                    ag_skip_ws(c);
                    if (c->s < c->end && *c->s == ',') { c->s++; ag_skip_ws(c); }
                }
                if (c->s >= c->end || *c->s != ']') return -EINVAL;
                c->s++;
                if (!saw_primary && saw_null) {
                    g->nodes[nid].type     = IK2_SCH_NULL;
                    g->nodes[nid].nullable = false;
                } else {
                    g->nodes[nid].type     = saw_primary ? chosen : IK2_SCH_ANY;
                    g->nodes[nid].nullable = saw_null;
                }
            } else {
                if (ag_parse_escaped_inner(c, tstr, sizeof(tstr), &tlen) != 0) return -EINVAL;
                if (strcmp(tstr, "object") == 0)       g->nodes[nid].type = IK2_SCH_OBJECT;
                else if (strcmp(tstr, "array") == 0)   g->nodes[nid].type = IK2_SCH_ARRAY;
                else if (strcmp(tstr, "string") == 0)  g->nodes[nid].type = IK2_SCH_STRING;
                else if (strcmp(tstr, "integer") == 0) g->nodes[nid].type = IK2_SCH_INTEGER;
                else if (strcmp(tstr, "number") == 0)  g->nodes[nid].type = IK2_SCH_NUMBER;
                else if (strcmp(tstr, "boolean") == 0) g->nodes[nid].type = IK2_SCH_BOOLEAN;
                else if (strcmp(tstr, "null") == 0)    g->nodes[nid].type = IK2_SCH_NULL;
                else                                   g->nodes[nid].type = IK2_SCH_ANY;
            }
            saw_type = true;
        } else if (strcmp(key, "properties") == 0) {
            if (c->s >= c->end || *c->s != '{') return -EINVAL;
            c->s++;
            saw_props = true;
            if (!saw_type) { g->nodes[nid].type = IK2_SCH_OBJECT; saw_type = true; }
            ag_skip_ws(c);
            if (c->s < c->end && *c->s == '}') {
                c->s++;
            } else {
                for (;;) {
                    char pkey[IK2_SCHEMA_KEY_CAP];
                    uint16_t pklen = 0u;
                    if (ag_parse_escaped_inner(c, pkey, sizeof(pkey), &pklen) != 0) return -EINVAL;
                    ag_skip_ws(c);
                    if (c->s >= c->end || *c->s != ':') return -EINVAL;
                    c->s++;
                    int child = ag_compile_schema_obj(g, c, err_buf, err_cap);
                    if (child < 0) return child;
                    if (g->nodes[nid].n_props >= IK2_SCHEMA_MAX_PROPS) return -ENOSPC;
                    uint16_t pidx = g->nodes[nid].n_props++;
                    memcpy(g->nodes[nid].props[pidx].name, pkey, (size_t)pklen + 1u);
                    g->nodes[nid].props[pidx].name_len   = pklen;
                    g->nodes[nid].props[pidx].child_node = (uint16_t)child;
                    g->nodes[nid].props[pidx].required   = false;
                    ag_skip_ws(c);
                    if (c->s < c->end && *c->s == ',') { c->s++; continue; }
                    if (c->s < c->end && *c->s == '}') { c->s++; break; }
                    return -EINVAL;
                }
            }
        } else if (strcmp(key, "required") == 0) {
            if (c->s >= c->end || *c->s != '[') return -EINVAL;
            c->s++;
            ag_skip_ws(c);
            if (c->s < c->end && *c->s == ']') {
                c->s++;
            } else {
                for (;;) {
                    char rname[IK2_SCHEMA_KEY_CAP];
                    uint16_t rlen = 0u;
                    if (ag_parse_escaped_inner(c, rname, sizeof(rname), &rlen) != 0) return -EINVAL;
                    if (n_req < IK2_SCHEMA_MAX_PROPS) {
                        memcpy(req_names[n_req], rname, (size_t)rlen + 1u);
                        req_lens[n_req] = rlen;
                        n_req++;
                    }
                    ag_skip_ws(c);
                    if (c->s < c->end && *c->s == ',') { c->s++; continue; }
                    if (c->s < c->end && *c->s == ']') { c->s++; break; }
                    return -EINVAL;
                }
            }
        } else if (strcmp(key, "additionalProperties") == 0) {
            explicit_addl = true;
            if (c->s < c->end && *c->s == '{') {
                if (ag_skip_value(c) != 0) return -EINVAL;
                addl_val = true;
            } else {
                if (ag_parse_bool(c, &addl_val) != 0) return -EINVAL;
            }
        } else if (strcmp(key, "items") == 0) {
            if (!saw_type) { g->nodes[nid].type = IK2_SCH_ARRAY; saw_type = true; }
            int item_id = ag_compile_schema_obj(g, c, err_buf, err_cap);
            if (item_id < 0) return item_id;
            g->nodes[nid].item_node = (uint16_t)item_id;
        } else if (strcmp(key, "minItems") == 0) {
            int v = 0;
            if (ag_parse_int(c, &v) != 0) return -EINVAL;
            g->nodes[nid].min_items = (v > 0 && v <= 64) ? (uint16_t)v : 0u;
        } else if (strcmp(key, "maxItems") == 0) {
            int v = 0;
            if (ag_parse_int(c, &v) != 0) return -EINVAL;
            g->nodes[nid].max_items = (v >= 0 && v <= 256) ? (uint16_t)v : 64u;
        } else if (strcmp(key, "maxLength") == 0) {
            int v = 0;
            if (ag_parse_int(c, &v) != 0) return -EINVAL;
            g->nodes[nid].max_str_len = (v > 0 && v <= 32768) ? (uint16_t)v : 4096u;
        } else if (strcmp(key, "enum") == 0) {
            if (c->s >= c->end || *c->s != '[') return -EINVAL;
            c->s++;
            if (!saw_type) { g->nodes[nid].type = IK2_SCH_STRING; saw_type = true; }
            ag_skip_ws(c);
            if (c->s < c->end && *c->s == ']') {
                c->s++;
            } else {
                for (;;) {
                    char eval[IK2_SCHEMA_ENUM_CAP];
                    uint16_t elen = 0u;
                    if (ag_parse_escaped_inner(c, eval, sizeof(eval), &elen) != 0) return -EINVAL;
                    if (g->nodes[nid].n_enums >= IK2_SCHEMA_MAX_ENUMS) return -ENOSPC;
                    uint16_t eidx = g->nodes[nid].n_enums++;
                    memcpy(g->nodes[nid].enums[eidx].val, eval, (size_t)elen + 1u);
                    g->nodes[nid].enums[eidx].len = elen;
                    ag_skip_ws(c);
                    if (c->s < c->end && *c->s == ',') { c->s++; continue; }
                    if (c->s < c->end && *c->s == ']') { c->s++; break; }
                    return -EINVAL;
                }
            }
        } else {
            if (ag_skip_value(c) != 0) return -EINVAL;
        }

        ag_skip_ws(c);
        if (c->s < c->end && *c->s == ',') { c->s++; continue; }
        if (c->s < c->end && *c->s == '}') { c->s++; break; }
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "unexpected token in schema object");
        return -EINVAL;
    }

    if (unwrapped_schema) {
        return nid;
    }

    ik2_schema_node_t *fn = &g->nodes[nid];
    if (fn->type == IK2_SCH_OBJECT) {
        if (explicit_addl) fn->additional_props = addl_val;
        else               fn->additional_props = (fn->n_props == 0u);
        uint32_t rmask = 0u;
        for (uint16_t r = 0u; r < n_req; ++r) {
            for (uint16_t p = 0u; p < fn->n_props; ++p) {
                if (fn->props[p].name_len == req_lens[r] &&
                    memcmp(fn->props[p].name, req_names[r], req_lens[r]) == 0) {
                    fn->props[p].required = true;
                    rmask |= (1u << p);
                    break;
                }
            }
        }
        fn->req_mask = rmask;
    } else if (fn->type == IK2_SCH_ARRAY && fn->item_node == 0u && nid == 0) {
        /* If array was root node 0 and had no `items`, allocate an ANY item node */
        int any_id = ag_alloc_node(g, IK2_SCH_ANY);
        if (any_id < 0) return any_id;
        g->nodes[nid].item_node = (uint16_t)any_id;
    } else if (fn->type == IK2_SCH_ARRAY && fn->item_node == 0u && g->nodes[0].type != IK2_SCH_ANY) {
        int any_id = ag_alloc_node(g, IK2_SCH_ANY);
        if (any_id < 0) return any_id;
        g->nodes[nid].item_node = (uint16_t)any_id;
    }
    return nid;
}

static int ag_parse_single_tool(ik2_grammar_t *g, ag_jcur_t *c,
                                char *err_buf, size_t err_cap) {
    ag_skip_ws(c);
    if (c->s >= c->end || *c->s != '{') return -EINVAL;
    c->s++;

    char fname[IK2_SCHEMA_KEY_CAP];
    uint16_t flen = 0u;
    int params_node = -1;

    ag_skip_ws(c);
    while (c->s < c->end && *c->s != '}') {
        char key[64];
        uint16_t klen = 0u;
        if (ag_parse_escaped_inner(c, key, sizeof(key), &klen) != 0) return -EINVAL;
        ag_skip_ws(c);
        if (c->s >= c->end || *c->s != ':') return -EINVAL;
        c->s++;
        ag_skip_ws(c);

        if (strcmp(key, "function") == 0 && c->s < c->end && *c->s == '{') {
            /* OpenAI {"type": "function", "function": {"name": ..., "parameters": ...}} */
            c->s++;
            ag_skip_ws(c);
            while (c->s < c->end && *c->s != '}') {
                char fkey[64];
                uint16_t fklen = 0u;
                if (ag_parse_escaped_inner(c, fkey, sizeof(fkey), &fklen) != 0) return -EINVAL;
                ag_skip_ws(c);
                if (c->s >= c->end || *c->s != ':') return -EINVAL;
                c->s++;
                ag_skip_ws(c);
                if (strcmp(fkey, "name") == 0) {
                    if (ag_parse_escaped_inner(c, fname, sizeof(fname), &flen) != 0) return -EINVAL;
                } else if (strcmp(fkey, "parameters") == 0 || strcmp(fkey, "input_schema") == 0) {
                    params_node = ag_compile_schema_obj(g, c, err_buf, err_cap);
                    if (params_node < 0) return params_node;
                } else {
                    if (ag_skip_value(c) != 0) return -EINVAL;
                }
                ag_skip_ws(c);
                if (c->s < c->end && *c->s == ',') { c->s++; ag_skip_ws(c); continue; }
                if (c->s < c->end && *c->s == '}') break;
                return -EINVAL;
            }
            if (c->s >= c->end || *c->s != '}') return -EINVAL;
            c->s++;
        } else if (strcmp(key, "name") == 0) {
            /* Flat MCP/Anthropic style {"name": ..., "parameters" / "input_schema": ...} */
            if (ag_parse_escaped_inner(c, fname, sizeof(fname), &flen) != 0) return -EINVAL;
        } else if (strcmp(key, "parameters") == 0 || strcmp(key, "input_schema") == 0) {
            params_node = ag_compile_schema_obj(g, c, err_buf, err_cap);
            if (params_node < 0) return params_node;
        } else {
            if (ag_skip_value(c) != 0) return -EINVAL;
        }
        ag_skip_ws(c);
        if (c->s < c->end && *c->s == ',') { c->s++; ag_skip_ws(c); continue; }
        if (c->s < c->end && *c->s == '}') break;
        return -EINVAL;
    }
    if (c->s >= c->end || *c->s != '}') return -EINVAL;
    c->s++;

    if (flen == 0u) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "tool definition missing function.name");
        return -EINVAL;
    }
    if (params_node < 0) {
        params_node = ag_alloc_node(g, IK2_SCH_OBJECT);
        if (params_node < 0) return params_node;
        g->nodes[params_node].additional_props = false;
    }
    if (g->num_tools >= IK2_SCHEMA_MAX_TOOLS) return -ENOSPC;
    uint16_t tid = g->num_tools++;
    memcpy(g->tools[tid].name, fname, (size_t)flen + 1u);
    g->tools[tid].name_len    = flen;
    g->tools[tid].params_node = (uint16_t)params_node;
    return 0;
}

/* ============================================================================
 * 3. Grammar Lifecycle & Vocabulary Bucket Indexer
 * ============================================================================ */

void ik2_grammar_init_none(ik2_grammar_t *g) {
    if (!g) return;
    memset(g, 0, sizeof(*g));
    g->mode = IK2_GRAMMAR_NONE;
    g->is_tool_grammar = false;
    g->tool_choice = IK2_TOOL_CHOICE_NONE;
    g->forced_tool_idx     = -1;
    g->eos_col             = UINT32_MAX;
    g->tok_msg_model_id    = UINT32_MAX;
    g->tok_content_text_id = UINT32_MAX;
    g->tok_end_msg_id      = UINT32_MAX;
    g->tok_invoke_json_id  = UINT32_MAX;
    g->col_msg_model       = UINT32_MAX;
    g->col_content_text    = UINT32_MAX;
    g->col_end_msg         = UINT32_MAX;
    g->col_invoke_json     = UINT32_MAX;
}

void ik2_grammar_free(ik2_grammar_t *g) {
    if (!g) return;
    free(g->bucket_cols);
    free(g->empty_cols);
    free(g->safe_str_bits);
    free(g->safe_str_cp_len);
    free(g->in_shortlist_bits);
    ik2_grammar_init_none(g);
}

int ik2_grammar_init_json_object(ik2_grammar_t *g) {
    if (!g) return -EINVAL;
    ik2_grammar_init_none(g);
    g->mode = IK2_GRAMMAR_JSON_OBJECT;
    /* Always reserve node 0 as IK2_SCH_ANY so arbitrary property/array values resolve to 0u */
    if (ag_alloc_node(g, IK2_SCH_ANY) < 0) return -ENOSPC;
    int root = ag_alloc_node(g, IK2_SCH_OBJECT);
    if (root < 0) return root;
    g->nodes[root].additional_props = true;
    g->root_node   = (uint16_t)root;
    g->schema_hash = 0x4A534F4E4F424A31ULL;
    return 0;
}

int ik2_grammar_init_json_schema(ik2_grammar_t *g,
                                 const char *schema_json, size_t len,
                                 char *err_buf, size_t err_cap) {
    if (!g || !schema_json || len == 0u) return -EINVAL;
    ik2_grammar_init_none(g);
    g->mode = IK2_GRAMMAR_SCHEMA;

    /* Reserve node 0 as generic SCH_ANY helper */
    if (ag_alloc_node(g, IK2_SCH_ANY) < 0) return -ENOSPC;

    ag_jcur_t cur = { schema_json, schema_json + len };
    int root = ag_compile_schema_obj(g, &cur, err_buf, err_cap);
    if (root < 0) {
        ik2_grammar_free(g);
        return root;
    }
    g->root_node   = (uint16_t)root;
    g->schema_hash = ag_hash_bytes(schema_json, len, 0x494B325343484D31ULL);
    if (g->schema_hash == 0ULL) g->schema_hash = 2ULL;
    return 0;
}

int ik2_grammar_init_openai_tools(ik2_grammar_t *g,
                                  const char *tools_json, size_t len,
                                  ik2_tool_choice_t choice,
                                  const char *specific_tool_name,
                                  ik2_tool_envelope_t env,
                                  char *err_buf, size_t err_cap) {
    if (!g || !tools_json || len == 0u) return -EINVAL;
    ik2_grammar_init_none(g);
    if (choice == IK2_TOOL_CHOICE_NONE) {
        return 0; /* unconstrained plain text */
    }
    g->mode            = IK2_GRAMMAR_SCHEMA;
    g->is_tool_grammar = true;
    g->tool_choice     = choice;
    g->envelope        = env;

    if (ag_alloc_node(g, IK2_SCH_ANY) < 0) return -ENOSPC;

    ag_jcur_t cur = { tools_json, tools_json + len };
    ag_skip_ws(&cur);
    /* Allow either top-level `[...]` array or `{"tools": [...]}` object */
    if (cur.s < cur.end && *cur.s == '{') {
        ag_jcur_t probe = cur;
        probe.s++;
        ag_skip_ws(&probe);
        char k0[32] = {0};
        uint16_t kl = 0u;
        if (ag_parse_escaped_inner(&probe, k0, sizeof(k0), &kl) == 0 && strcmp(k0, "tools") == 0) {
            ag_skip_ws(&probe);
            if (probe.s < probe.end && *probe.s == ':') {
                probe.s++;
                ag_skip_ws(&probe);
                cur = probe;
            }
        }
    }
    if (cur.s >= cur.end) return -EINVAL;
    if (*cur.s == '[') {
        cur.s++;
        ag_skip_ws(&cur);
        while (cur.s < cur.end && *cur.s != ']') {
            int rc = ag_parse_single_tool(g, &cur, err_buf, err_cap);
            if (rc != 0) { ik2_grammar_free(g); return rc; }
            ag_skip_ws(&cur);
            if (cur.s < cur.end && *cur.s == ',') { cur.s++; ag_skip_ws(&cur); continue; }
            if (cur.s < cur.end && *cur.s == ']') break;
            ik2_grammar_free(g);
            return -EINVAL;
        }
    } else if (*cur.s == '{') {
        int rc = ag_parse_single_tool(g, &cur, err_buf, err_cap);
        if (rc != 0) { ik2_grammar_free(g); return rc; }
    } else {
        ik2_grammar_free(g);
        return -EINVAL;
    }

    if (g->num_tools == 0u) {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "no valid tools found in tools JSON");
        ik2_grammar_free(g);
        return -EINVAL;
    }

    if (choice == IK2_TOOL_CHOICE_SPECIFIC && specific_tool_name && specific_tool_name[0]) {
        int found = -1;
        for (uint16_t t = 0u; t < g->num_tools; ++t) {
            if (strcmp(g->tools[t].name, specific_tool_name) == 0) {
                found = (int)t;
                break;
            }
        }
        if (found < 0) {
            if (err_buf && err_cap) snprintf(err_buf, err_cap, "specific tool '%s' not found", specific_tool_name);
            ik2_grammar_free(g);
            return -EINVAL;
        }
        g->forced_tool_idx = (int16_t)found;
    } else if (g->num_tools == 1u && choice != IK2_TOOL_CHOICE_AUTO) {
        g->forced_tool_idx = 0;
    }

    int td = ag_alloc_node(g, IK2_SCH_TOOL_DISPATCH);
    if (td < 0) { ik2_grammar_free(g); return td; }

    if (env == IK2_TOOL_ENV_XML_TAG) {
        memcpy(g->env_prefix, "<tool_call>\n", 12u);
        g->env_prefix_len = 12u;
        memcpy(g->env_suffix, "\n</tool_call>", 13u);
        g->env_suffix_len = 13u;
        g->root_node      = (uint16_t)td;
    } else if (env == IK2_TOOL_ENV_MULTI_JSON) {
        int arr = ag_alloc_node(g, IK2_SCH_ARRAY);
        int obj = ag_alloc_node(g, IK2_SCH_OBJECT);
        if (arr < 0 || obj < 0) { ik2_grammar_free(g); return -ENOSPC; }
        g->nodes[arr].item_node = (uint16_t)td;
        g->nodes[arr].min_items = (choice == IK2_TOOL_CHOICE_REQUIRED) ? 1u : 0u;
        g->nodes[arr].max_items = 16u;
        g->nodes[obj].n_props   = 1u;
        g->nodes[obj].additional_props = false;
        g->nodes[obj].req_mask  = 1u;
        memcpy(g->nodes[obj].props[0].name, "tool_calls", 11u);
        g->nodes[obj].props[0].name_len   = 10u;
        g->nodes[obj].props[0].child_node = (uint16_t)arr;
        g->nodes[obj].props[0].required   = true;
        g->root_node = (uint16_t)obj;
    } else if (env == IK2_TOOL_ENV_INKLING2) {
        g->ws_style           = IK2_WS_STYLE_COMPACT;
        g->allow_ink2_end_msg = true;
        g->root_node          = (uint16_t)td;
    } else {
        g->root_node = (uint16_t)td;
    }

    uint64_t h = ag_hash_bytes(tools_json, len, 0x494B32544F4F4C53ULL);
    h = ag_wyhash_mix(h ^ ((uint64_t)choice << 8) ^ (uint64_t)env, 0x9E3779B97F4A7C15ULL);
    if (specific_tool_name) h = ag_hash_bytes(specific_tool_name, strlen(specific_tool_name), h);
    g->schema_hash = h ? h : 3ULL;
    return 0;
}

/* Check whether raw token bytes form complete, safe, unescaped UTF-8 JSON string content */
static bool ag_is_pure_safe_utf8_str(const uint8_t *raw, size_t len, uint8_t *cp_count_out) {
    if (len == 0u || len > 32u) return false;
    size_t i = 0u;
    uint8_t cps = 0u;
    while (i < len) {
        uint8_t b = raw[i];
        if (b < 0x20u || b == '"' || b == '\\') return false;
        if (b < 0x80u) {
            i++;
        } else if (b >= 0xC2u && b <= 0xDFu) {
            if (i + 2u > len) return false;
            if ((raw[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b >= 0xE0u && b <= 0xEFu) {
            if (i + 3u > len) return false;
            uint8_t b1 = raw[i + 1u], b2 = raw[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b == 0xE0u && b1 < 0xA0u) return false;
            if (b == 0xEDu && b1 >= 0xA0u) return false;
            i += 3u;
        } else if (b >= 0xF0u && b <= 0xF4u) {
            if (i + 4u > len) return false;
            uint8_t b1 = raw[i + 1u], b2 = raw[i + 2u], b3 = raw[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b == 0xF0u && b1 < 0x90u) return false;
            if (b == 0xF4u && b1 >= 0x90u) return false;
            i += 4u;
        } else {
            return false;
        }
        cps++;
    }
    if (cp_count_out) *cp_count_out = cps;
    return true;
}

int ik2_grammar_bind_vocab(ik2_grammar_t *g,
                           const bpe_tokenizer_t *tok,
                           const uint32_t *shortlist_ids,
                           uint32_t shortlist_sz,
                           bool use_shortlist) {
    if (!g || !tok || tok->vocab_size == 0u) return -EINVAL;
    free(g->bucket_cols);       g->bucket_cols       = NULL;
    free(g->empty_cols);        g->empty_cols        = NULL;
    free(g->safe_str_bits);     g->safe_str_bits     = NULL;
    free(g->safe_str_cp_len);   g->safe_str_cp_len   = NULL;
    free(g->in_shortlist_bits); g->in_shortlist_bits = NULL;
    g->aux_shortlist_ids = NULL;
    g->aux_shortlist_sz  = 0u;

    uint32_t eff = (use_shortlist && shortlist_ids && shortlist_sz > 0u)
                       ? shortlist_sz : tok->vocab_size;
    g->tok           = tok;
    g->shortlist_ids = (use_shortlist && shortlist_ids && shortlist_sz > 0u) ? shortlist_ids : NULL;
    g->shortlist_sz  = shortlist_sz;
    g->use_shortlist       = (g->shortlist_ids != NULL);
    g->eff_vocab           = eff;
    if (shortlist_ids && shortlist_sz > 0u) {
        g->aux_shortlist_ids = shortlist_ids;
        g->aux_shortlist_sz  = shortlist_sz;
        size_t sl_words = ((size_t)tok->vocab_size + 63u) / 64u;
        g->in_shortlist_bits = (uint64_t *)calloc(sl_words ? sl_words : 1u, sizeof(uint64_t));
        if (!g->in_shortlist_bits) return -ENOMEM;
        for (uint32_t s = 0u; s < shortlist_sz; ++s) {
            uint32_t tid = shortlist_ids[s];
            if (tid < tok->vocab_size) {
                g->in_shortlist_bits[tid >> 6] |= (1ULL << (tid & 63u));
            }
        }
    }
    g->eos_col             = UINT32_MAX;
    const bool is_ink_env  = (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2);
    const bool use_end_msg = (is_ink_env || g->allow_ink2_end_msg);
    g->tok_msg_model_id    = is_ink_env  ? bpe_lookup_id(tok, "<|message_model|>", 17u)            : UINT32_MAX;
    g->tok_content_text_id = is_ink_env  ? bpe_lookup_id(tok, "<|content_text|>", 16u)             : UINT32_MAX;
    g->tok_end_msg_id      = use_end_msg ? bpe_lookup_id(tok, "<|end_message|>", 15u)              : UINT32_MAX;
    g->tok_invoke_json_id  = is_ink_env  ? bpe_lookup_id(tok, "<|content_invoke_tool_json|>", 28u) : UINT32_MAX;
    g->col_msg_model       = UINT32_MAX;
    g->col_content_text    = UINT32_MAX;
    g->col_end_msg         = UINT32_MAX;
    g->col_invoke_json     = UINT32_MAX;

    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    uint32_t empty_cnt = 0u;

    size_t n_words = ((size_t)eff + 63u) / 64u;
    g->safe_str_bits   = (uint64_t *)calloc(n_words ? n_words : 1u, sizeof(uint64_t));
    g->safe_str_cp_len = (uint8_t  *)calloc(eff ? eff : 1u, sizeof(uint8_t));
    g->bucket_cols     = (uint32_t *)malloc((size_t)(eff ? eff : 1u) * sizeof(uint32_t));
    if (!g->safe_str_bits || !g->safe_str_cp_len || !g->bucket_cols) return -ENOMEM;

    for (uint32_t c = 0u; c < eff; ++c) {
        uint32_t tid = g->use_shortlist ? g->shortlist_ids[c] : c;
        if (tid == g->tok_msg_model_id)    g->col_msg_model    = c;
        if (tid == g->tok_content_text_id) g->col_content_text = c;
        if (tid == g->tok_end_msg_id)      g->col_end_msg      = c;
        if (tid == g->tok_invoke_json_id)  g->col_invoke_json  = c;
        if (tid == tok->eos_id) {
            g->eos_col = c;
            empty_cnt++;
            continue;
        }
        if (tid >= tok->vocab_size || !tok->id_to_raw[tid] || tok->id_to_raw_len[tid] == 0u) {
            empty_cnt++;
            continue;
        }
        /* Skip special control tokens like <|im_end|> / <|endoftext|> from normal raw text emission */
        bool is_special = false;
        for (size_t sp = 0u; sp < tok->num_special; ++sp) {
            if (tok->special_tokens[sp].id == tid) { is_special = true; break; }
        }
        if (is_special) {
            empty_cnt++;
            continue;
        }

        const uint8_t *raw = (const uint8_t *)tok->id_to_raw[tid];
        uint16_t rlen      = tok->id_to_raw_len[tid];
        counts[raw[0]]++;
        uint8_t cps = 0u;
        if (ag_is_pure_safe_utf8_str(raw, rlen, &cps)) {
            g->safe_str_bits[c >> 6] |= (1ULL << (c & 63u));
            g->safe_str_cp_len[c] = cps;
        }
    }

    /* C2 Safety Gate: Reject incomplete target shortlists missing EOS or required Inkling-2 control tokens */
    if (g->use_shortlist) {
        if (g->eos_col >= eff) return -EINVAL;
        if (is_ink_env && (g->tok_invoke_json_id != UINT32_MAX && g->col_invoke_json >= eff)) return -EINVAL;
        if (is_ink_env && (g->tok_end_msg_id != UINT32_MAX && g->col_end_msg >= eff)) return -EINVAL;
        if (is_ink_env && g->tool_choice == IK2_TOOL_CHOICE_AUTO &&
            (g->tok_content_text_id != UINT32_MAX && g->col_content_text >= eff)) return -EINVAL;
        if (use_end_msg && g->tok_end_msg_id != UINT32_MAX && g->col_end_msg >= eff) return -EINVAL;
    }

    g->empty_cols = (uint32_t *)malloc((size_t)(empty_cnt ? empty_cnt : 1u) * sizeof(uint32_t));
    if (!g->empty_cols) return -ENOMEM;

    uint32_t sum = 0u;
    uint32_t cursors[256];
    for (uint32_t b = 0u; b < 256u; ++b) {
        g->bucket_off[b] = sum;
        cursors[b]       = sum;
        sum += counts[b];
    }
    g->bucket_off[256] = sum;

    uint32_t e_cur = 0u;
    for (uint32_t c = 0u; c < eff; ++c) {
        uint32_t tid = g->use_shortlist ? g->shortlist_ids[c] : c;
        if (tid == tok->eos_id || tid >= tok->vocab_size ||
            !tok->id_to_raw[tid] || tok->id_to_raw_len[tid] == 0u) {
            g->empty_cols[e_cur++] = c;
            continue;
        }
        bool is_special = false;
        for (size_t sp = 0u; sp < tok->num_special; ++sp) {
            if (tok->special_tokens[sp].id == tid) { is_special = true; break; }
        }
        if (is_special) {
            g->empty_cols[e_cur++] = c;
            continue;
        }
        uint8_t b0 = (uint8_t)tok->id_to_raw[tid][0];
        g->bucket_cols[cursors[b0]++] = c;
    }
    g->num_empty_cols = e_cur;
    return 0;
}

/* ============================================================================
 * 4. Pushdown Automaton Byte-Level Execution Engine
 * ============================================================================ */

enum {
    PH_VAL_START      = 0,
    /* Object phases */
    PH_OBJ_OPEN       = 1, /* Just saw '{' */
    PH_OBJ_KEY        = 2, /* Inside key "..." */
    PH_OBJ_KEY_ESC    = 3,
    PH_OBJ_KEY_U1     = 4,
    PH_OBJ_KEY_U2     = 5,
    PH_OBJ_KEY_U3     = 6,
    PH_OBJ_KEY_U4     = 7,
    PH_OBJ_COLON      = 8, /* Expecting ':' */
    PH_OBJ_AFTER_VAL  = 9, /* Expecting ',' or '}' */
    PH_OBJ_NEXT_QUOTE = 10,/* Just saw ',', expecting '"' */
    /* Array phases */
    PH_ARR_OPEN       = 11,/* Just saw '[' */
    PH_ARR_AFTER_ITEM = 12,/* Expecting ',' or ']' */
    /* String & Enum phases */
    PH_STR_BODY       = 13,
    PH_STR_ESC        = 14,
    PH_STR_U1         = 15,
    PH_STR_U2         = 16,
    PH_STR_U3         = 17,
    PH_STR_U4         = 18,
    PH_ENUM_STR       = 19,
    /* Number / Integer phases */
    PH_NUM_AFTER_SIGN = 20,
    PH_NUM_ZERO       = 21,
    PH_NUM_INT        = 22,
    PH_NUM_FRAC_FIRST = 23,
    PH_NUM_FRAC       = 24,
    PH_NUM_EXP_SIGN   = 25,
    PH_NUM_EXP_FIRST  = 26,
    PH_NUM_EXP        = 27,
    /* Literal phases ("true", "false", "null") */
    PH_LIT_TRUE       = 28,
    PH_LIT_FALSE      = 29,
    PH_LIT_NULL       = 30,
    /* OpenAI Tool Dispatch: {"name": "<fn>", "arguments": <params>} */
    PH_TD_NAME_Q      = 31, /* Expecting '"' before name */
    PH_TD_NAME_KEY    = 32, /* Matching "name" + '"' */
    PH_TD_NAME_COLON  = 33, /* Expecting ':' */
    PH_TD_FN_Q        = 34, /* Expecting '"' before fn name */
    PH_TD_FN_STR      = 35, /* Matching tool name + '"' */
    PH_TD_COMMA       = 36, /* Expecting ',' */
    PH_TD_ARGS_Q      = 37, /* Expecting '"' before arguments */
    PH_TD_ARGS_KEY    = 38, /* Matching "arguments" + '"' */
    PH_TD_ARGS_COLON  = 39, /* Expecting ':' -> pushes params_node! */
    PH_TD_CLOSE       = 40  /* Expecting outer '}' */
};

/* Inkling-2 Native Tool-Call & Content Framing Envelope Phases (`st->env_phase`) */
enum {
    INK_ENV_HEAD_FN      = 10u, /* After <|message_model|>: <fn_name> (or <|content_text|> when AUTO) */
    INK_ENV_NEED_END_MSG = 11u, /* Immediately after tool JSON '}': requires <|end_message|> */
    INK_ENV_AFTER_CALL   = 12u, /* After tool <|end_message|>: EOS or <|message_model|> (multi-tool) */
    INK_ENV_AFTER_TEXT   = 13u, /* After text <|end_message|>: EOS or <|message_model|> (preamble->tool) */
    INK_ENV_FREE_TEXT    = 14u  /* Inside <|content_text|>...: UTF-8 text until <|end_message|> */
};

static inline bool ag_is_json_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

static inline bool ag_is_hex(uint8_t b) {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

bool ik2_grammar_is_active(const ik2_grammar_t *g) {
    return g && g->mode != IK2_GRAMMAR_NONE;
}

uint64_t ik2_grammar_fingerprint(const ik2_grammar_t *g) {
    if (!ik2_grammar_is_active(g)) return 0ULL;
    return g->schema_hash ^ (g->allow_ink2_end_msg ? 0x494E4B32454E444DULL : 0ULL);
}

static uint32_t ag_init_tool_cand_mask(const ik2_grammar_t *g) {
    if (g->forced_tool_idx >= 0) {
        return (1u << (uint32_t)g->forced_tool_idx);
    }
    return (g->num_tools >= 32u) ? 0xFFFFFFFFu : ((1u << g->num_tools) - 1u);
}

void ik2_grammar_reset_state(const ik2_grammar_t *g, ik2_grammar_state_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->head_tool_idx = 0xFFu;
    if (!ik2_grammar_is_active(g)) {
        st->mode = IK2_GRAMMAR_NONE;
        st->sp   = -1;
        return;
    }
    st->mode = (uint8_t)g->mode;
    if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
        st->env_phase          = INK_ENV_HEAD_FN;
        st->sp                 = 0;
        st->stack[0].cand_mask = ag_init_tool_cand_mask(g);
        st->stack[0].match_pos = 0u;
        return;
    }
    st->env_phase = (g->env_prefix_len > 0u) ? 0u : 1u;
    st->env_pos   = 0u;
    st->sp        = 0;
    st->stack[0].schema_node = g->root_node;
    st->stack[0].phase       = PH_VAL_START;
}

bool ik2_grammar_is_complete(const ik2_grammar_t *g, const ik2_grammar_state_t *st) {
    if (!ik2_grammar_is_active(g) || !st) return true;
    if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
        if (st->env_phase == INK_ENV_AFTER_CALL || st->env_phase == INK_ENV_AFTER_TEXT) return true;
        if (st->env_phase == INK_ENV_FREE_TEXT) {
            return (g->col_end_msg >= g->eff_vocab) && (st->has_text_byte != 0u) && (st->utf8_rem == 0u);
        }
        if (st->env_phase == 3u && st->root_done != 0u) return true;
        return false;
    }
    if (st->free_text) return st->utf8_rem == 0u;
    if (st->root_done != 0u) return true;
    if (st->env_phase == 1u && g->env_suffix_len == 0u && st->sp == 0) {
        uint8_t ph = st->stack[0].phase;
        if (ph == PH_NUM_ZERO || ph == PH_NUM_INT || ph == PH_NUM_FRAC || ph == PH_NUM_EXP) {
            return true;
        }
    }
    return false;
}

static bool ag_push_frame(ik2_grammar_state_t *st, uint16_t schema_node, uint8_t phase) {
    if (st->sp + 1 >= (int8_t)IK2_GRAMMAR_MAX_DEPTH) return false;
    st->sp++;
    ik2_gframe_t *f = &st->stack[st->sp];
    memset(f, 0, sizeof(*f));
    f->schema_node = schema_node;
    f->phase       = phase;
    return true;
}

static void ag_pop_completed_value(const ik2_grammar_t *g, ik2_grammar_state_t *st) {
    st->sp--;
    st->ws_run = 0u;
    if (st->sp < 0) {
        if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
            if (st->n_calls_done < 255u) st->n_calls_done++;
            if (g->col_end_msg < g->eff_vocab) {
                st->env_phase = INK_ENV_NEED_END_MSG;
                st->env_pos   = 0u;
            } else {
                st->env_phase = 3u;
                st->root_done = 1u;
            }
        } else if (g->env_suffix_len > 0u) {
            st->env_phase = 2u;
            st->env_pos   = 0u;
        } else {
            st->env_phase = 3u;
            st->root_done = 1u;
        }
        return;
    }
    ik2_gframe_t *pf = &st->stack[st->sp];
    if (pf->phase == PH_OBJ_COLON) {
        pf->phase = PH_OBJ_AFTER_VAL;
    } else if (pf->phase == PH_ARR_OPEN || pf->phase == PH_ARR_AFTER_ITEM) {
        pf->match_pos++; /* array item count */
        pf->phase = PH_ARR_AFTER_ITEM;
    } else if (pf->phase == PH_TD_ARGS_COLON) {
        pf->phase = PH_TD_CLOSE;
    }
}

/* Validate & advance UTF-8 state inside a JSON string body (unescaped byte >= 0x20) */
static bool ag_advance_str_utf8(ik2_grammar_state_t *st, uint8_t b) {
    if (st->utf8_rem > 0u) {
        if ((b & 0xC0u) != 0x80u) return false;
        if (st->utf8_constraint == 1u && b < 0xA0u) return false;
        if (st->utf8_constraint == 2u && b >= 0xA0u) return false;
        if (st->utf8_constraint == 3u && b < 0x90u) return false;
        if (st->utf8_constraint == 4u && b >= 0x90u) return false;
        st->utf8_constraint = 0u;
        st->utf8_rem--;
        return true;
    }
    if (b < 0x20u) return false;
    if (b < 0x80u) return true;
    if (b >= 0xC2u && b <= 0xDFu) {
        st->utf8_rem = 1u;
        st->utf8_constraint = 0u;
        return true;
    }
    if (b >= 0xE0u && b <= 0xEFu) {
        st->utf8_rem = 2u;
        st->utf8_constraint = (b == 0xE0u) ? 1u : ((b == 0xEDu) ? 2u : 0u);
        return true;
    }
    if (b >= 0xF0u && b <= 0xF4u) {
        st->utf8_rem = 3u;
        st->utf8_constraint = (b == 0xF0u) ? 3u : ((b == 0xF4u) ? 4u : 0u);
        return true;
    }
    return false;
}

/* Compute candidate property bitmask for an object when entering a new key */
static uint32_t ag_object_allowed_props(const ik2_schema_node_t *node, uint32_t seen_mask) {
    if (node->n_props == 0u) return 0u;
    uint32_t all = (node->n_props >= 32u) ? 0xFFFFFFFFu : ((1u << node->n_props) - 1u);
    return all & ~seen_mask;
}

bool ik2_grammar_advance_byte(const ik2_grammar_t *g,
                              ik2_grammar_state_t *st,
                              uint8_t b) {
    if (!g || !st || st->mode == IK2_GRAMMAR_NONE) return true;
    if (st->end_msg_done) return false;

    /* Inkling-2 Native Tool-Call Envelope Phases */
    if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
        if (st->env_phase == INK_ENV_NEED_END_MSG ||
            st->env_phase == INK_ENV_AFTER_CALL   ||
            st->env_phase == INK_ENV_AFTER_TEXT) {
            return false; /* Only special tokens (<|end_message|>, <|message_model|>, EOS) allowed */
        }
        if (st->env_phase == INK_ENV_HEAD_FN) {
            ik2_gframe_t *f0 = &st->stack[0];
            uint32_t next_m = 0u;
            uint32_t m = f0->cand_mask;
            while (m) {
                uint32_t t = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const ik2_schema_tool_t *tl = &g->tools[t];
                if (f0->match_pos < tl->name_len && (uint8_t)tl->name[f0->match_pos] == b) {
                    next_m |= (1u << t);
                }
            }
            if (next_m == 0u) return false;
            f0->cand_mask = next_m;
            f0->match_pos++;
            return true;
        }
    }

    /* Free-text branch for tool_choice == AUTO when model chose natural language */
    if (st->free_text) {
        if (b == 0u) return false;
        if (st->utf8_rem > 0u) {
            bool ok = ag_advance_str_utf8(st, b);
            if (ok && st->utf8_rem == 0u) st->has_text_byte = 1u;
            return ok;
        }
        if (b == '\n' || b == '\r' || b == '\t') {
            if (st->has_text_byte) return true;
            return true;
        }
        bool ok = ag_advance_str_utf8(st, b);
        if (ok && st->utf8_rem == 0u && b > (uint8_t)' ') st->has_text_byte = 1u;
        return ok;
    }

    /* Post-completion trailing whitespace (at most 2 trailing newline/space bytes; 0 for Inkling-2 native) */
    if (st->root_done) {
        if (g->envelope == IK2_TOOL_ENV_INKLING2) return false;
        if (ag_is_json_ws(b) && st->ws_run < 2u) {
            st->ws_run++;
            return true;
        }
        return false;
    }

    /* Envelope prefix (e.g. "<tool_call>\n") */
    if (st->env_phase == 0u) {
        if (st->env_pos == 0u && ag_is_json_ws(b) && st->ws_run < 3u) {
            st->ws_run++;
            return true;
        }
        if (st->env_pos == 0u && g->is_tool_grammar && g->tool_choice == IK2_TOOL_CHOICE_AUTO &&
            b != (uint8_t)g->env_prefix[0]) {
            st->free_text = 1u;
            st->ws_run    = 0u;
            if (b == '\n' || b == '\r' || b == '\t') return true;
            return ag_advance_str_utf8(st, b);
        }
        /* Allow optional omitting of '\n' right after '<tool_call>' if model emits '{' directly */
        if (g->env_prefix[st->env_pos] == '\n' && st->env_pos + 1u == g->env_prefix_len && b == '{') {
            st->env_phase = 1u;
            st->ws_run    = 0u;
            /* fall through to process '{' in JSON body! */
        } else if (b == (uint8_t)g->env_prefix[st->env_pos]) {
            st->env_pos++;
            if (st->env_pos >= g->env_prefix_len) {
                st->env_phase = 1u;
                st->ws_run    = 0u;
            }
            return true;
        } else {
            return false;
        }
    }

    /* Envelope suffix (e.g. "\n</tool_call>") */
    if (st->env_phase == 2u) {
        if (st->env_pos == 0u && g->env_suffix[0] == '\n' && b == '<' &&
            g->env_suffix_len > 1u && g->env_suffix[1] == '<') {
            /* not used */
        }
        if (st->env_pos == 0u && g->env_suffix[0] == '\n' && b == '<') {
            /* Model skipped optional newline before </tool_call> */
            st->env_pos = 1u;
        }
        if (st->env_pos < g->env_suffix_len && b == (uint8_t)g->env_suffix[st->env_pos]) {
            st->env_pos++;
            if (st->env_pos >= g->env_suffix_len) {
                st->env_phase = 3u;
                st->root_done = 1u;
                st->ws_run    = 0u;
            }
            return true;
        }
        return false;
    }

    /* Main Pushdown Loop (loops ONLY when a completed number frame pops and re-dispatches delimiter) */
    for (int iter = 0; iter < 4; ++iter) {
        if (st->sp < 0) return false;
        ik2_gframe_t *f = &st->stack[st->sp];
        const ik2_schema_node_t *node = &g->nodes[f->schema_node];
        uint8_t ph = f->phase;

        switch (ph) {
        case PH_VAL_START: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            /* tool_choice == AUTO at root pure-JSON tool start: non-'{' switches to natural prose */
            if (st->sp == 0 && g->is_tool_grammar && g->envelope != IK2_TOOL_ENV_INKLING2 &&
                g->tool_choice == IK2_TOOL_CHOICE_AUTO && g->env_prefix_len == 0u && b != '{') {
                st->free_text = 1u;
                st->ws_run    = 0u;
                return ag_advance_str_utf8(st, b);
            }
            st->ws_run = 0u;
            if (node->nullable && b == 'n') {
                f->phase     = PH_LIT_NULL;
                f->match_pos = 1u;
                return true;
            }
            ik2_schema_type_t tp = node->type;
            if (tp == IK2_SCH_TOOL_DISPATCH) {
                if (b != '{') return false;
                f->phase = PH_TD_NAME_Q;
                return true;
            }
            if (tp == IK2_SCH_OBJECT || (tp == IK2_SCH_ANY && b == '{')) {
                if (b != '{') return false;
                f->phase     = PH_OBJ_OPEN;
                f->seen_mask = 0u;
                return true;
            }
            if (tp == IK2_SCH_ARRAY || (tp == IK2_SCH_ANY && b == '[')) {
                if (b != '[') return false;
                f->phase     = PH_ARR_OPEN;
                f->match_pos = 0u; /* item count */
                return true;
            }
            if (tp == IK2_SCH_STRING || (tp == IK2_SCH_ANY && b == '"')) {
                if (b != '"') return false;
                st->utf8_rem = 0u;
                st->utf8_constraint = 0u;
                if (tp == IK2_SCH_STRING && node->n_enums > 0u) {
                    f->phase     = PH_ENUM_STR;
                    f->cand_mask = (node->n_enums >= 32u) ? 0xFFFFFFFFu : ((1u << node->n_enums) - 1u);
                    f->match_pos = 0u;
                } else {
                    f->phase   = PH_STR_BODY;
                    f->str_len = 0u;
                }
                return true;
            }
            if (tp == IK2_SCH_BOOLEAN || (tp == IK2_SCH_ANY && (b == 't' || b == 'f'))) {
                if (b == 't') { f->phase = PH_LIT_TRUE;  f->match_pos = 1u; return true; }
                if (b == 'f') { f->phase = PH_LIT_FALSE; f->match_pos = 1u; return true; }
                return false;
            }
            if (tp == IK2_SCH_NULL || (tp == IK2_SCH_ANY && b == 'n')) {
                if (b != 'n') return false;
                f->phase     = PH_LIT_NULL;
                f->match_pos = 1u;
                return true;
            }
            if (tp == IK2_SCH_INTEGER || tp == IK2_SCH_NUMBER ||
                (tp == IK2_SCH_ANY && (b == '-' || (b >= '0' && b <= '9')))) {
                if (b == '-') { f->phase = PH_NUM_AFTER_SIGN; return true; }
                if (b == '0') { f->phase = PH_NUM_ZERO;       return true; }
                if (b >= '1' && b <= '9') { f->phase = PH_NUM_INT; return true; }
                return false;
            }
            return false;
        }

        /* ---------------- Object States ---------------- */
        case PH_OBJ_OPEN: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            uint32_t rem_req  = is_typed_obj ? (node->req_mask & ~f->seen_mask) : 0u;
            if (b == '}' && rem_req == 0u) {
                ag_pop_completed_value(g, st);
                return true;
            }
            if (b == '"') {
                uint32_t allowed = is_typed_obj ? ag_object_allowed_props(node, f->seen_mask) : 0u;
                bool allow_any   = !is_typed_obj || node->additional_props;
                if (allowed == 0u && !allow_any) return false;
                f->phase         = PH_OBJ_KEY;
                f->cand_mask     = allowed;
                f->match_pos     = 0u;
                f->str_len       = 0xFFFFu; /* unmatched / generic */
                st->utf8_rem     = 0u;
                st->utf8_constraint = 0u;
                return true;
            }
            return false;
        }

        case PH_OBJ_NEXT_QUOTE: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != '"') return false;
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            uint32_t allowed  = is_typed_obj ? ag_object_allowed_props(node, f->seen_mask) : 0u;
            bool allow_any    = !is_typed_obj || node->additional_props;
            if (allowed == 0u && !allow_any) return false;
            f->phase     = PH_OBJ_KEY;
            f->cand_mask = allowed;
            f->match_pos = 0u;
            f->str_len   = 0xFFFFu;
            st->utf8_rem = 0u;
            st->utf8_constraint = 0u;
            return true;
        }

        case PH_OBJ_KEY: {
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            bool allow_any    = !is_typed_obj || node->additional_props;

            /* 1. Active multi-byte UTF-8 continuation byte inside key */
            if (st->utf8_rem > 0u) {
                if (!ag_advance_str_utf8(st, b)) return false;
                uint32_t next_mask = 0u;
                uint32_t m = f->cand_mask;
                while (m) {
                    uint32_t p = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    const ik2_schema_prop_t *pr = &node->props[p];
                    if (f->match_pos < pr->name_len && (uint8_t)pr->name[f->match_pos] == b) {
                        next_mask |= (1u << p);
                    }
                }
                if (next_mask == 0u && !allow_any) return false;
                f->cand_mask = next_mask;
                f->match_pos++;
                return true;
            }

            /* 2. Unescaped closing quote (guaranteed NOT inside PH_OBJ_KEY_ESC and utf8_rem == 0) */
            if (b == '"') {
                uint16_t exact_hit = 0xFFFFu;
                uint32_t m = f->cand_mask;
                while (m) {
                    uint32_t p = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    if (f->match_pos == node->props[p].name_len) {
                        exact_hit = (uint16_t)p;
                        break;
                    }
                }
                if (exact_hit != 0xFFFFu) {
                    f->seen_mask |= (1u << exact_hit);
                    f->str_len    = exact_hit;
                    f->phase      = PH_OBJ_COLON;
                    return true;
                }
                if (!allow_any) return false;
                f->str_len = 0xFFFFu;
                f->phase   = PH_OBJ_COLON;
                return true;
            }

            if (f->match_pos >= 256u) return false;

            /* 3. Escape sequence start ('\\') -> enter PH_OBJ_KEY_ESC in lockstep with cand_mask */
            if (b == '\\') {
                uint32_t next_mask = 0u;
                uint32_t m = f->cand_mask;
                while (m) {
                    uint32_t p = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    const ik2_schema_prop_t *pr = &node->props[p];
                    if (f->match_pos < pr->name_len && (uint8_t)pr->name[f->match_pos] == b) {
                        next_mask |= (1u << p);
                    }
                }
                if (next_mask == 0u && !allow_any) return false;
                f->cand_mask = next_mask;
                f->match_pos++;
                f->phase = PH_OBJ_KEY_ESC;
                return true;
            }

            /* 4. Unescaped ASCII / UTF-8 lead byte -> validate UTF-8 AND filter cand_mask */
            if (!ag_advance_str_utf8(st, b)) return false;
            {
                uint32_t next_mask = 0u;
                uint32_t m = f->cand_mask;
                while (m) {
                    uint32_t p = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    const ik2_schema_prop_t *pr = &node->props[p];
                    if (f->match_pos < pr->name_len && (uint8_t)pr->name[f->match_pos] == b) {
                        next_mask |= (1u << p);
                    }
                }
                if (next_mask == 0u && !allow_any) return false;
                f->cand_mask = next_mask;
                f->match_pos++;
                return true;
            }
        }

        case PH_OBJ_KEY_ESC: {
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            bool allow_any    = !is_typed_obj || node->additional_props;
            if (!(b == '"' || b == '\\' || b == '/' || b == 'b' ||
                  b == 'f' || b == 'n'  || b == 'r' || b == 't' || b == 'u')) {
                return false;
            }
            uint32_t next_mask = 0u;
            uint32_t m = f->cand_mask;
            while (m) {
                uint32_t p = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const ik2_schema_prop_t *pr = &node->props[p];
                if (f->match_pos < pr->name_len && (uint8_t)pr->name[f->match_pos] == b) {
                    next_mask |= (1u << p);
                }
            }
            if (next_mask == 0u && !allow_any) return false;
            f->cand_mask = next_mask;
            f->match_pos++;
            f->phase = (b == 'u') ? PH_OBJ_KEY_U1 : PH_OBJ_KEY;
            return true;
        }
        case PH_OBJ_KEY_U1:
        case PH_OBJ_KEY_U2:
        case PH_OBJ_KEY_U3:
        case PH_OBJ_KEY_U4: {
            if (!ag_is_hex(b)) return false;
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            bool allow_any    = !is_typed_obj || node->additional_props;
            uint32_t next_mask = 0u;
            uint32_t m = f->cand_mask;
            while (m) {
                uint32_t p = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const ik2_schema_prop_t *pr = &node->props[p];
                if (f->match_pos < pr->name_len && (uint8_t)pr->name[f->match_pos] == b) {
                    next_mask |= (1u << p);
                }
            }
            if (next_mask == 0u && !allow_any) return false;
            f->cand_mask = next_mask;
            f->match_pos++;
            f->phase = (ph == PH_OBJ_KEY_U1) ? PH_OBJ_KEY_U2
                     : ((ph == PH_OBJ_KEY_U2) ? PH_OBJ_KEY_U3
                     : ((ph == PH_OBJ_KEY_U3) ? PH_OBJ_KEY_U4 : PH_OBJ_KEY));
            return true;
        }

        case PH_OBJ_COLON: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != ':') return false;
            uint16_t child_schema = 0u; /* node 0 is SCH_ANY (or root JSON_OBJECT uses 0? Careful!) */
            if (g->mode == IK2_GRAMMAR_JSON_OBJECT) {
                child_schema = 0u; /* node 0 is IK2_SCH_ANY */
            } else if (node->type == IK2_SCH_OBJECT && f->str_len < node->n_props) {
                child_schema = node->props[f->str_len].child_node;
            } else {
                child_schema = 0u; /* node 0 is always SCH_ANY in IK2_GRAMMAR_SCHEMA */
            }
            return ag_push_frame(st, child_schema, PH_VAL_START);
        }

        case PH_OBJ_AFTER_VAL: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            bool is_typed_obj = (node->type == IK2_SCH_OBJECT);
            uint32_t rem_req  = is_typed_obj ? (node->req_mask & ~f->seen_mask) : 0u;
            uint32_t rem_opt  = is_typed_obj ? ag_object_allowed_props(node, f->seen_mask) : 1u;
            bool can_more     = !is_typed_obj || node->additional_props || (rem_opt != 0u);
            if (b == '}' && rem_req == 0u) {
                ag_pop_completed_value(g, st);
                return true;
            }
            if (b == ',' && can_more) {
                f->phase = PH_OBJ_NEXT_QUOTE;
                return true;
            }
            return false;
        }

        /* ---------------- Array States ---------------- */
        case PH_ARR_OPEN: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            uint16_t min_it = (node->type == IK2_SCH_ARRAY) ? node->min_items : 0u;
            uint16_t max_it = (node->type == IK2_SCH_ARRAY) ? node->max_items : 64u;
            if (b == ']' && min_it == 0u) {
                ag_pop_completed_value(g, st);
                return true;
            }
            if (max_it == 0u) return false;
            uint16_t item_sch = (node->type == IK2_SCH_ARRAY) ? node->item_node
                                : 0u;
            if (!ag_push_frame(st, item_sch, PH_VAL_START)) return false;
            continue; /* Re-dispatch `b` as first byte of array item[0]! */
        }

        case PH_ARR_AFTER_ITEM: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            uint16_t min_it = (node->type == IK2_SCH_ARRAY) ? node->min_items : 0u;
            uint16_t max_it = (node->type == IK2_SCH_ARRAY) ? node->max_items : 64u;
            if (b == ']' && f->match_pos >= min_it) {
                ag_pop_completed_value(g, st);
                return true;
            }
            if (b == ',' && f->match_pos < max_it) {
                uint16_t item_sch = (node->type == IK2_SCH_ARRAY) ? node->item_node
                                    : 0u;
                return ag_push_frame(st, item_sch, PH_VAL_START);
            }
            return false;
        }

        /* ---------------- String & Enum States ---------------- */
        case PH_STR_BODY: {
            if (st->utf8_rem > 0u) {
                return ag_advance_str_utf8(st, b);
            }
            if (b == '"') {
                ag_pop_completed_value(g, st);
                return true;
            }
            uint16_t cap = (node->type == IK2_SCH_STRING && node->max_str_len > 0u) ? node->max_str_len : 4096u;
            if (f->str_len >= cap) return false;
            if (b == '\\') {
                f->phase = PH_STR_ESC;
                f->str_len++;
                return true;
            }
            if (!ag_advance_str_utf8(st, b)) return false;
            f->str_len++;
            return true;
        }

        case PH_STR_ESC: {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' ||
                b == 'f' || b == 'n'  || b == 'r' || b == 't') {
                f->phase = PH_STR_BODY;
                return true;
            }
            if (b == 'u') { f->phase = PH_STR_U1; return true; }
            return false;
        }
        case PH_STR_U1: if (!ag_is_hex(b)) return false; f->phase = PH_STR_U2; return true;
        case PH_STR_U2: if (!ag_is_hex(b)) return false; f->phase = PH_STR_U3; return true;
        case PH_STR_U3: if (!ag_is_hex(b)) return false; f->phase = PH_STR_U4; return true;
        case PH_STR_U4: if (!ag_is_hex(b)) return false; f->phase = PH_STR_BODY; return true;

        case PH_ENUM_STR: {
            uint32_t next_m = 0u;
            bool exact = false;
            uint32_t m = f->cand_mask;
            while (m) {
                uint32_t e = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const ik2_schema_enum_t *en = &node->enums[e];
                if (b == '"' && f->match_pos == en->len) {
                    exact = true;
                } else if (f->match_pos < en->len && (uint8_t)en->val[f->match_pos] == b) {
                    next_m |= (1u << e);
                }
            }
            if (b == '"' && exact) {
                ag_pop_completed_value(g, st);
                return true;
            }
            if (next_m == 0u) return false;
            f->cand_mask = next_m;
            f->match_pos++;
            return true;
        }

        /* ---------------- Number & Integer States ---------------- */
        case PH_NUM_AFTER_SIGN: {
            if (b == '0') { f->phase = PH_NUM_ZERO; return true; }
            if (b >= '1' && b <= '9') { f->phase = PH_NUM_INT; f->str_len = 1u; return true; }
            return false;
        }
        case PH_NUM_ZERO: {
            if (node->type != IK2_SCH_INTEGER) {
                if (b == '.') { f->phase = PH_NUM_FRAC_FIRST; return true; }
                if (b == 'e' || b == 'E') { f->phase = PH_NUM_EXP_SIGN; return true; }
            }
            if (b >= '0' && b <= '9') return false; /* leading zero cannot be followed by digit */
            ag_pop_completed_value(g, st);
            if (st->root_done) return ag_is_json_ws(b);
            if (st->env_phase == 2u) return ik2_grammar_advance_byte(g, st, b);
            continue;
        }
        case PH_NUM_INT: {
            if (b >= '0' && b <= '9') {
                if (f->str_len >= 24u) return false;
                f->str_len++;
                return true;
            }
            if (node->type != IK2_SCH_INTEGER) {
                if (b == '.') { f->phase = PH_NUM_FRAC_FIRST; return true; }
                if (b == 'e' || b == 'E') { f->phase = PH_NUM_EXP_SIGN; return true; }
            }
            ag_pop_completed_value(g, st);
            if (st->root_done) return ag_is_json_ws(b);
            if (st->env_phase == 2u) return ik2_grammar_advance_byte(g, st, b);
            continue;
        }
        case PH_NUM_FRAC_FIRST: {
            if (b >= '0' && b <= '9') { f->phase = PH_NUM_FRAC; f->str_len = 1u; return true; }
            return false;
        }
        case PH_NUM_FRAC: {
            if (b >= '0' && b <= '9') {
                if (f->str_len >= 16u) return false;
                f->str_len++;
                return true;
            }
            if (b == 'e' || b == 'E') { f->phase = PH_NUM_EXP_SIGN; return true; }
            ag_pop_completed_value(g, st);
            if (st->root_done) return ag_is_json_ws(b);
            if (st->env_phase == 2u) return ik2_grammar_advance_byte(g, st, b);
            continue;
        }
        case PH_NUM_EXP_SIGN: {
            if (b == '+' || b == '-') { f->phase = PH_NUM_EXP_FIRST; return true; }
            if (b >= '0' && b <= '9') { f->phase = PH_NUM_EXP; f->str_len = 1u; return true; }
            return false;
        }
        case PH_NUM_EXP_FIRST: {
            if (b >= '0' && b <= '9') { f->phase = PH_NUM_EXP; f->str_len = 1u; return true; }
            return false;
        }
        case PH_NUM_EXP: {
            if (b >= '0' && b <= '9') {
                if (f->str_len >= 6u) return false;
                f->str_len++;
                return true;
            }
            ag_pop_completed_value(g, st);
            if (st->root_done) return ag_is_json_ws(b);
            if (st->env_phase == 2u) return ik2_grammar_advance_byte(g, st, b);
            continue;
        }

        /* ---------------- Boolean & Null Literals ---------------- */
        case PH_LIT_TRUE: {
            static const char lit[] = "true";
            if (b != (uint8_t)lit[f->match_pos]) return false;
            f->match_pos++;
            if (f->match_pos == 4u) ag_pop_completed_value(g, st);
            return true;
        }
        case PH_LIT_FALSE: {
            static const char lit[] = "false";
            if (b != (uint8_t)lit[f->match_pos]) return false;
            f->match_pos++;
            if (f->match_pos == 5u) ag_pop_completed_value(g, st);
            return true;
        }
        case PH_LIT_NULL: {
            static const char lit[] = "null";
            if (b != (uint8_t)lit[f->match_pos]) return false;
            f->match_pos++;
            if (f->match_pos == 4u) ag_pop_completed_value(g, st);
            return true;
        }

        /* ---------------- OpenAI Dependent Tool Dispatch ---------------- */
        case PH_TD_NAME_Q: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != '"') return false;
            f->phase     = PH_TD_NAME_KEY;
            f->match_pos = 0u;
            return true;
        }
        case PH_TD_NAME_KEY: {
            static const char kname[] = "name\"";
            if (b != (uint8_t)kname[f->match_pos]) return false;
            f->match_pos++;
            if (f->match_pos == 5u) f->phase = PH_TD_NAME_COLON;
            return true;
        }
        case PH_TD_NAME_COLON: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != ':') return false;
            f->phase = PH_TD_FN_Q;
            return true;
        }
        case PH_TD_FN_Q: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != '"') return false;
            f->phase     = PH_TD_FN_STR;
            f->match_pos = 0u;
            if (g->envelope == IK2_TOOL_ENV_INKLING2 && st->head_tool_idx < g->num_tools) {
                f->cand_mask = (1u << (uint32_t)st->head_tool_idx);
            } else if (g->forced_tool_idx >= 0) {
                f->cand_mask = (1u << (uint32_t)g->forced_tool_idx);
            } else {
                f->cand_mask = (g->num_tools >= 32u) ? 0xFFFFFFFFu : ((1u << g->num_tools) - 1u);
            }
            return true;
        }
        case PH_TD_FN_STR: {
            uint32_t next_m = 0u;
            int exact_t = -1;
            uint32_t m = f->cand_mask;
            while (m) {
                uint32_t t = (uint32_t)__builtin_ctz(m);
                m &= m - 1u;
                const ik2_schema_tool_t *tl = &g->tools[t];
                if (b == '"' && f->match_pos == tl->name_len) {
                    exact_t = (int)t;
                } else if (f->match_pos < tl->name_len && (uint8_t)tl->name[f->match_pos] == b) {
                    next_m |= (1u << t);
                }
            }
            if (b == '"' && exact_t >= 0) {
                f->str_len = (uint16_t)exact_t; /* Selected tool index! */
                f->phase   = PH_TD_COMMA;
                return true;
            }
            if (next_m == 0u) return false;
            f->cand_mask = next_m;
            f->match_pos++;
            return true;
        }
        case PH_TD_COMMA: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != ',') return false;
            f->phase = PH_TD_ARGS_Q;
            return true;
        }
        case PH_TD_ARGS_Q: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != '"') return false;
            f->phase     = PH_TD_ARGS_KEY;
            f->match_pos = 0u;
            return true;
        }
        case PH_TD_ARGS_KEY: {
            const char *kargs = (g->envelope == IK2_TOOL_ENV_INKLING2) ? "args\"" : "arguments\"";
            uint16_t klen     = (g->envelope == IK2_TOOL_ENV_INKLING2) ? 5u : 10u;
            if (b != (uint8_t)kargs[f->match_pos]) return false;
            f->match_pos++;
            if (f->match_pos == klen) f->phase = PH_TD_ARGS_COLON;
            return true;
        }
        case PH_TD_ARGS_COLON: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != ':') return false;
            uint16_t t_idx = (f->str_len < g->num_tools) ? f->str_len : 0u;
            uint16_t p_sch = g->tools[t_idx].params_node;
            return ag_push_frame(st, p_sch, PH_VAL_START);
        }
        case PH_TD_CLOSE: {
            if (ag_is_json_ws(b)) {
                if (g->envelope == IK2_TOOL_ENV_INKLING2 || st->ws_run >= 5u) return false;
                st->ws_run++;
                return true;
            }
            st->ws_run = 0u;
            if (b != '}') return false;
            ag_pop_completed_value(g, st);
            return true;
        }

        default:
            return false;
        }
    }
    return false;
}

bool ik2_grammar_advance_bytes(const ik2_grammar_t *g,
                               ik2_grammar_state_t *st,
                               const char *bytes, size_t len) {
    if (!g || !st) return false;
    if (st->mode == IK2_GRAMMAR_NONE) return true;
    for (size_t i = 0u; i < len; ++i) {
        if (!ik2_grammar_advance_byte(g, st, (uint8_t)bytes[i])) return false;
    }
    return true;
}

/* Fix up JSON_OBJECT mode helper node 1 = SCH_ANY lazily/cleanly during init */
static inline bool ag_is_fast_str_state(const ik2_grammar_t *g,
                                        const ik2_grammar_state_t *st,
                                        uint16_t *rem_cap_out) {
    if (st->free_text) {
        if (st->utf8_rem == 0u) {
            if (rem_cap_out) *rem_cap_out = 65535u;
            return true;
        }
        return false;
    }
    if (st->root_done || st->env_phase != 1u || st->sp < 0 || st->utf8_rem != 0u) return false;
    const ik2_gframe_t *f = &st->stack[st->sp];
    if (f->phase != PH_STR_BODY) return false;
    const ik2_schema_node_t *node = &g->nodes[f->schema_node];
    uint16_t cap = (node->type == IK2_SCH_STRING && node->max_str_len > 0u) ? node->max_str_len : 4096u;
    if (f->str_len >= cap) return false;
    if (rem_cap_out) *rem_cap_out = (uint16_t)(cap - f->str_len);
    return true;
}

static inline bool ag_is_special_control_tok(const ik2_grammar_t *g, uint32_t tok_id) {
    if (!g || !g->tok) return false;
    if (tok_id == g->tok->eos_id ||
        tok_id == g->tok_msg_model_id ||
        tok_id == g->tok_content_text_id ||
        tok_id == g->tok_end_msg_id ||
        tok_id == g->tok_invoke_json_id) {
        return true;
    }
    return false;
}

bool ik2_grammar_accepts_token(const ik2_grammar_t *g,
                               const ik2_grammar_state_t *st,
                               uint32_t tok_id,
                               ik2_grammar_state_t *next_st_out) {
    if (!ik2_grammar_is_active(g) || !st || !g->tok) {
        if (next_st_out && st) *next_st_out = *st;
        return true;
    }
    const bpe_tokenizer_t *tok = g->tok;
    if (tok_id == tok->eos_id) {
        if (!ik2_grammar_is_complete(g, st)) return false;
        if (next_st_out) *next_st_out = *st;
        return true;
    }

    /* Handle Inkling-2 Native Framing & Tool-Call Control Special Tokens */
    if (tok_id != UINT32_MAX) {
        if (tok_id == g->tok_content_text_id && g->col_content_text < g->eff_vocab) {
            if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2 &&
                st->env_phase == INK_ENV_HEAD_FN && st->n_calls_done == 0u &&
                st->saw_free_text == 0u && st->end_msg_done == 0u &&
                st->stack[0].match_pos == 0u &&
                g->tool_choice == IK2_TOOL_CHOICE_AUTO) {
                if (next_st_out) {
                    ik2_grammar_state_t tmp = *st;
                    tmp.free_text       = 1u;
                    tmp.saw_free_text   = 1u;
                    tmp.has_text_byte   = 0u;
                    tmp.env_phase       = INK_ENV_FREE_TEXT;
                    tmp.ws_run          = 0u;
                    tmp.utf8_rem        = 0u;
                    tmp.utf8_constraint = 0u;
                    *next_st_out        = tmp;
                }
                return true;
            }
            return false;
        }
        if (tok_id == g->tok_invoke_json_id) {
            if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2 &&
                st->env_phase == INK_ENV_HEAD_FN) {
                int exact_t = -1;
                uint32_t m = st->stack[0].cand_mask;
                while (m) {
                    uint32_t t = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    if (st->stack[0].match_pos == g->tools[t].name_len) {
                        exact_t = (int)t;
                        break;
                    }
                }
                if (exact_t >= 0) {
                    if (next_st_out) {
                        ik2_grammar_state_t tmp = *st;
                        tmp.head_tool_idx = (uint8_t)exact_t;
                        tmp.env_phase     = 1u;
                        tmp.ws_run        = 0u;
                        tmp.sp            = 0;
                        memset(&tmp.stack[0], 0, sizeof(tmp.stack[0]));
                        tmp.stack[0].schema_node = g->root_node;
                        tmp.stack[0].phase       = PH_VAL_START;
                        *next_st_out      = tmp;
                    }
                    return true;
                }
            }
            return false;
        }
        if (tok_id == g->tok_end_msg_id) {
            if (st->end_msg_done) return false;
            if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
                if (st->env_phase == INK_ENV_NEED_END_MSG) {
                    if (next_st_out) {
                        ik2_grammar_state_t tmp = *st;
                        tmp.env_phase    = INK_ENV_AFTER_CALL;
                        tmp.root_done    = 1u;
                        tmp.end_msg_done = 1u;
                        tmp.ws_run       = 0u;
                        *next_st_out     = tmp;
                    }
                    return true;
                }
                if (st->env_phase == INK_ENV_FREE_TEXT && st->has_text_byte != 0u && st->utf8_rem == 0u) {
                    if (next_st_out) {
                        ik2_grammar_state_t tmp = *st;
                        tmp.free_text    = 0u;
                        tmp.env_phase    = INK_ENV_AFTER_TEXT;
                        tmp.root_done    = 1u;
                        tmp.end_msg_done = 1u;
                        tmp.ws_run       = 0u;
                        *next_st_out     = tmp;
                    }
                    return true;
                }
                return false;
            }
            if ((st->free_text && st->utf8_rem == 0u) || ik2_grammar_is_complete(g, st)) {
                if (next_st_out) {
                    ik2_grammar_state_t tmp = *st;
                    tmp.free_text    = 0u;
                    tmp.root_done    = 1u;
                    tmp.end_msg_done = 1u;
                    tmp.ws_run       = 0u;
                    *next_st_out     = tmp;
                }
                return true;
            }
            return false;
        }
        if (tok_id == g->tok_msg_model_id && g->col_msg_model < g->eff_vocab) {
            if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
                /* Multi-tool chaining ONLY after a completed tool call (`INK_ENV_AFTER_CALL`);
                 * disallowing `INK_ENV_AFTER_TEXT -> <|message_model|>` prevents infinite prose loops
                 * and guarantees 100% Turn-2 `IK2_RING_HIT_LIVE_EXACT` parity! */
                bool can_chain = (st->env_phase == INK_ENV_AFTER_CALL &&
                                  st->n_calls_done < 16u &&
                                  g->tool_choice != IK2_TOOL_CHOICE_SPECIFIC);
                if (can_chain) {
                    if (next_st_out) {
                        ik2_grammar_state_t tmp = *st;
                        tmp.free_text     = 0u;
                        tmp.root_done     = 0u;
                        tmp.end_msg_done  = 0u;
                        tmp.head_tool_idx = 0xFFu;
                        tmp.env_phase     = INK_ENV_HEAD_FN;
                        tmp.ws_run        = 0u;
                        tmp.sp            = 0;
                        memset(&tmp.stack[0], 0, sizeof(tmp.stack[0]));
                        tmp.stack[0].cand_mask = ag_init_tool_cand_mask(g);
                        tmp.stack[0].match_pos = 0u;
                        *next_st_out      = tmp;
                    }
                    return true;
                }
            }
            return false;
        }
    }

    if (tok_id >= tok->vocab_size || !tok->id_to_raw[tok_id] || tok->id_to_raw_len[tok_id] == 0u) {
        return false;
    }
    /* Reject all other special control tokens (<|message_user|>, <|endoftext|>, <|unused_*|>, etc.) */
    for (size_t sp = 0u; sp < tok->num_special; ++sp) {
        if (tok->special_tokens[sp].id == tok_id) return false;
    }
    ik2_grammar_state_t tmp = *st;
    if (!ik2_grammar_advance_bytes(g, &tmp, tok->id_to_raw[tok_id], tok->id_to_raw_len[tok_id])) {
        return false;
    }
    if (next_st_out) *next_st_out = tmp;
    return true;
}

bool ik2_grammar_accepts_col(const ik2_grammar_t *g,
                             const ik2_grammar_state_t *st,
                             uint32_t col,
                             ik2_grammar_state_t *next_st_out) {
    if (!ik2_grammar_is_active(g) || !st || !g->tok) {
        if (next_st_out && st) *next_st_out = *st;
        return true;
    }
    if (col >= g->eff_vocab) return false;
    if (col == g->eos_col) {
        if (!ik2_grammar_is_complete(g, st)) return false;
        if (next_st_out) *next_st_out = *st;
        return true;
    }
    uint32_t tid = g->use_shortlist ? g->shortlist_ids[col] : col;

    /* O(1) Bitset Fast-Path for inside-string safe UTF-8 tokens (~88% of BPE vocab!) */
    uint16_t rem_cap = 0u;
    if (g->safe_str_bits && g->safe_str_cp_len &&
        (g->safe_str_bits[col >> 6] & (1ULL << (col & 63u))) != 0ULL &&
        ag_is_fast_str_state(g, st, &rem_cap)) {
        uint16_t cplen = (uint16_t)g->safe_str_cp_len[col];
        if (cplen > rem_cap) return false;
        if (next_st_out) {
            *next_st_out = *st;
            if (!st->free_text) {
                next_st_out->stack[next_st_out->sp].str_len =
                    (uint16_t)(next_st_out->stack[next_st_out->sp].str_len + cplen);
            }
        }
        return true;
    }
    return ik2_grammar_accepts_token(g, st, tid, next_st_out);
}

void ik2_grammar_observe_token(ik2_grammar_t *g,
                               const ik2_grammar_state_t *prev_st,
                               uint32_t tok_id,
                               ik2_grammar_state_t *st_io) {
    if (!ik2_grammar_is_active(g) || !st_io || !g->tok) return;
    ik2_grammar_state_t base = prev_st ? *prev_st : *st_io;

    /* Learn natural JSON spacing preference (`: ` vs `:`) on the first colon/comma! */
    if (g->ws_style == IK2_WS_STYLE_AUTO && !base.free_text &&
        !ag_is_special_control_tok(g, tok_id) &&
        tok_id < g->tok->vocab_size && g->tok->id_to_raw[tok_id]) {
        const char *raw = g->tok->id_to_raw[tok_id];
        uint16_t rlen   = g->tok->id_to_raw_len[tok_id];
        ik2_grammar_state_t cur = base;
        for (uint16_t i = 0u; i < rlen; ++i) {
            bool was_after_punct = (!cur.root_done && cur.env_phase == 1u && cur.sp >= 0 && cur.ws_run == 0u &&
                ((cur.stack[cur.sp].phase == PH_VAL_START && cur.sp > 0 &&
                  cur.stack[cur.sp - 1].phase == PH_OBJ_COLON) ||
                 cur.stack[cur.sp].phase == PH_TD_FN_Q ||
                 cur.stack[cur.sp].phase == PH_OBJ_NEXT_QUOTE ||
                 cur.stack[cur.sp].phase == PH_TD_ARGS_Q));
            uint8_t b = (uint8_t)raw[i];
            if (!ik2_grammar_advance_byte(g, &cur, b)) break;
            if (was_after_punct && g->ws_style == IK2_WS_STYLE_AUTO) {
                g->ws_style = (b == ' ' || b == '\n') ? IK2_WS_STYLE_SPACED : IK2_WS_STYLE_COMPACT;
            }
        }
        *st_io = cur;
        return;
    }

    ik2_grammar_state_t nxt = base;
    if (ik2_grammar_accepts_token(g, &base, tok_id, &nxt)) {
        *st_io = nxt;
    }
}

/* ============================================================================
 * 5. Fast 256-Bucket Constrained Argmax & Logit Masking
 * ============================================================================ */

static void ag_compute_valid_first_bytes(const ik2_grammar_t *g,
                                         const ik2_grammar_state_t *st,
                                         uint64_t valid_bmask[4],
                                         bool *allow_eos_out) {
    valid_bmask[0] = valid_bmask[1] = valid_bmask[2] = valid_bmask[3] = 0ULL;
    if (allow_eos_out) *allow_eos_out = ik2_grammar_is_complete(g, st);
    for (uint32_t b = 0u; b < 256u; ++b) {
        ik2_grammar_state_t tmp = *st;
        if (ik2_grammar_advance_byte(g, &tmp, (uint8_t)b)) {
            valid_bmask[b >> 6] |= (1ULL << (b & 63u));
        }
    }
}

uint32_t ik2_grammar_argmax_fast(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 const float *logits_row,
                                 uint32_t eff_vocab,
                                 const ik2_logits_stats_t *gpu_st,
                                 bool has_penalties) {
    if (!ik2_grammar_is_active(g) || !st || !g->bucket_cols) {
        if (!has_penalties && gpu_st) return gpu_st->argmax_id;
        uint32_t best = 0u;
        float best_v = logits_row[0];
        for (uint32_t i = 1u; i < eff_vocab; ++i) {
            if (logits_row[i] > best_v) { best_v = logits_row[i]; best = i; }
        }
        return best;
    }

    /* Fast Path 1: Zero-USWC-read O(1) GPU argmax check (>92% hit rate!) */
    if (!has_penalties && gpu_st && gpu_st->argmax_id < eff_vocab) {
        if (ik2_grammar_accepts_col(g, st, gpu_st->argmax_id, NULL)) {
            return gpu_st->argmax_id;
        }
        /* Fast Path 2: GPU Top-16 order-statistics check (guaranteed global argmax when topk_ids[15] valid!) */
        if (gpu_st->topk_ids[15] < eff_vocab) {
            uint32_t best_col = UINT32_MAX;
            float    best_val = -1e30f;
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t c = gpu_st->topk_ids[k];
                if (c < eff_vocab && ik2_grammar_accepts_col(g, st, c, NULL)) {
                    float v = logits_row[c];
                    if (best_col == UINT32_MAX || v > best_val || (v == best_val && c < best_col)) {
                        best_val = v;
                        best_col = c;
                    }
                }
            }
            if (best_col != UINT32_MAX) return best_col;
        }
    }

    /* Fast Path 3: 256-bucket valid-first-byte scan (visits ONLY buckets whose first byte is PDA-legal!) */
    uint64_t bmask[4];
    bool allow_eos = false;
    ag_compute_valid_first_bytes(g, st, bmask, &allow_eos);

    uint32_t best_col = UINT32_MAX;
    float    best_val = -1e30f;

    if (allow_eos && g->eos_col < eff_vocab) {
        best_col = g->eos_col;
        best_val = logits_row[g->eos_col];
    }
    {
        const uint32_t sp_cols[4] = {
            g->col_end_msg, g->col_invoke_json, g->col_content_text, g->col_msg_model
        };
        for (uint32_t si = 0u; si < 4u; ++si) {
            uint32_t sc = sp_cols[si];
            if (sc < eff_vocab && ik2_grammar_accepts_col(g, st, sc, NULL)) {
                float sv = logits_row[sc];
                if (best_col == UINT32_MAX || sv > best_val || (sv == best_val && sc < best_col)) {
                    best_val = sv;
                    best_col = sc;
                }
            }
        }
    }

    uint16_t rem_cap = 0u;
    bool fast_str = (g->safe_str_bits != NULL) && ag_is_fast_str_state(g, st, &rem_cap);

    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t m = bmask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t b0  = (w << 6) + bit;
            uint32_t lo  = g->bucket_off[b0];
            uint32_t hi  = g->bucket_off[b0 + 1u];
            for (uint32_t idx = lo; idx < hi; ++idx) {
                uint32_t col = g->bucket_cols[idx];
                float v = logits_row[col];
                if (best_col != UINT32_MAX && v < best_val) continue;
                if (best_col != UINT32_MAX && v == best_val && col > best_col) continue;

                bool ok = false;
                if (fast_str && g->safe_str_cp_len &&
                    (g->safe_str_bits[col >> 6] & (1ULL << (col & 63u))) != 0ULL) {
                    ok = ((uint16_t)g->safe_str_cp_len[col] <= rem_cap);
                } else {
                    ok = ik2_grammar_accepts_col(g, st, col, NULL);
                }
                if (ok) {
                    best_val = v;
                    best_col = col;
                }
            }
        }
    }

    if (best_col != UINT32_MAX) return best_col;
    if (g->eos_col < eff_vocab) return g->eos_col;
    return 0u;
}

uint32_t ik2_grammar_mask_logits(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 float *logits_rw,
                                 uint32_t eff_vocab) {
    if (!ik2_grammar_is_active(g) || !st || !logits_rw || !g->bucket_cols) return eff_vocab;

    uint64_t bmask[4];
    bool allow_eos = false;
    ag_compute_valid_first_bytes(g, st, bmask, &allow_eos);

    uint32_t valid_cnt = 0u;
    uint16_t rem_cap   = 0u;
    bool fast_str      = (g->safe_str_bits != NULL) && ag_is_fast_str_state(g, st, &rem_cap);

    /* Mask all empty/special columns except currently legal protocol control tokens / EOS */
    for (uint32_t i = 0u; i < g->num_empty_cols; ++i) {
        uint32_t col = g->empty_cols[i];
        if (col >= eff_vocab) continue;
        bool sp_ok = (allow_eos && col == g->eos_col) ||
                     ((col == g->col_end_msg || col == g->col_invoke_json ||
                       col == g->col_content_text || col == g->col_msg_model) &&
                      ik2_grammar_accepts_col(g, st, col, NULL));
        if (sp_ok) {
            valid_cnt++;
        } else {
            logits_rw[col] = -1e30f;
        }
    }
    /* Mask padded checkpoint LM-head columns [g->eff_vocab .. eff_vocab) beyond unpadded BPE vocab */
    for (uint32_t col = g->eff_vocab; col < eff_vocab; ++col) {
        logits_rw[col] = -1e30f;
    }

    for (uint32_t b0 = 0u; b0 < 256u; ++b0) {
        uint32_t lo = g->bucket_off[b0];
        uint32_t hi = g->bucket_off[b0 + 1u];
        if (((bmask[b0 >> 6] >> (b0 & 63u)) & 1ULL) == 0ULL) {
            for (uint32_t idx = lo; idx < hi; ++idx) {
                uint32_t col = g->bucket_cols[idx];
                if (col < eff_vocab) logits_rw[col] = -1e30f;
            }
            continue;
        }
        for (uint32_t idx = lo; idx < hi; ++idx) {
            uint32_t col = g->bucket_cols[idx];
            if (col >= eff_vocab) continue;
            bool ok = false;
            if (fast_str && g->safe_str_cp_len &&
                (g->safe_str_bits[col >> 6] & (1ULL << (col & 63u))) != 0ULL) {
                ok = ((uint16_t)g->safe_str_cp_len[col] <= rem_cap);
            } else {
                ok = ik2_grammar_accepts_col(g, st, col, NULL);
            }
            if (ok) valid_cnt++;
            else    logits_rw[col] = -1e30f;
        }
    }

    if (valid_cnt == 0u && g->eos_col < eff_vocab) {
        logits_rw[g->eos_col] = 0.0f;
        valid_cnt = 1u;
    }
    return valid_cnt;
}

/* ============================================================================
 * 5b. Pillar 2A Lossless Dynamic Grammar-Shortlist Fast Path
 * ============================================================================ */

static int ag_cmp_u32_asc(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua > ub) - (ua < ub);
}

bool ik2_grammar_is_closed_state(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st) {
    if (!ik2_grammar_is_active(g) || !st || !g->tok || !g->bucket_cols) return false;
    if (st->free_text != 0u) return false;

    if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
        if (st->env_phase == INK_ENV_FREE_TEXT) return false;
        if (st->env_phase == INK_ENV_NEED_END_MSG ||
            st->env_phase == INK_ENV_AFTER_CALL   ||
            st->env_phase == INK_ENV_AFTER_TEXT   ||
            st->env_phase == INK_ENV_HEAD_FN) {
            return true;
        }
    }
    if (st->root_done != 0u) return true;
    if (st->env_phase == 0u) {
        if (st->env_pos == 0u && g->is_tool_grammar && g->tool_choice == IK2_TOOL_CHOICE_AUTO) {
            return false;
        }
        return true;
    }
    if (st->env_phase == 2u) return true;
    if (st->sp < 0) return true;

    const ik2_gframe_t *f = &st->stack[st->sp];
    const ik2_schema_node_t *node = &g->nodes[f->schema_node];
    uint8_t ph = f->phase;

    if (ph == PH_VAL_START) {
        if (st->sp == 0 && g->is_tool_grammar && g->envelope != IK2_TOOL_ENV_INKLING2 &&
            g->tool_choice == IK2_TOOL_CHOICE_AUTO && g->env_prefix_len == 0u) {
            return false;
        }
        if (node->type == IK2_SCH_ANY) return false;
        return true;
    }
    if (ph == PH_STR_BODY || ph == PH_STR_ESC ||
        ph == PH_STR_U1 || ph == PH_STR_U2 || ph == PH_STR_U3 || ph == PH_STR_U4) {
        return false;
    }
    if (ph == PH_OBJ_KEY || ph == PH_OBJ_KEY_ESC ||
        ph == PH_OBJ_KEY_U1 || ph == PH_OBJ_KEY_U2 || ph == PH_OBJ_KEY_U3 || ph == PH_OBJ_KEY_U4) {
        if (node->type != IK2_SCH_OBJECT || node->additional_props) return false;
        return true;
    }
    return true;
}

bool ik2_grammar_all_legal_in_shortlist(const ik2_grammar_t *g,
                                        const ik2_grammar_state_t *st) {
    if (!ik2_grammar_is_closed_state(g, st)) return false;
    if (g->use_shortlist) return true;
    if (!g->in_shortlist_bits || !g->aux_shortlist_ids || g->aux_shortlist_sz == 0u) return false;

    uint64_t bmask[4];
    bool allow_eos = false;
    ag_compute_valid_first_bytes(g, st, bmask, &allow_eos);

    uint32_t n_b0 = (uint32_t)(__builtin_popcountll(bmask[0]) + __builtin_popcountll(bmask[1]) +
                               __builtin_popcountll(bmask[2]) + __builtin_popcountll(bmask[3]));
    if (n_b0 > 48u) return false;

    if (allow_eos && g->eos_col < g->eff_vocab) {
        uint32_t tid = g->eos_col;
        if (tid >= g->tok->vocab_size ||
            ((g->in_shortlist_bits[tid >> 6] >> (tid & 63u)) & 1ULL) == 0ULL) {
            return false;
        }
    }
    {
        const uint32_t sp_cols[4] = {
            g->col_end_msg, g->col_invoke_json, g->col_content_text, g->col_msg_model
        };
        for (uint32_t si = 0u; si < 4u; ++si) {
            uint32_t sc = sp_cols[si];
            if (sc < g->eff_vocab && ik2_grammar_accepts_col(g, st, sc, NULL)) {
                if (sc >= g->tok->vocab_size ||
                    ((g->in_shortlist_bits[sc >> 6] >> (sc & 63u)) & 1ULL) == 0ULL) {
                    return false;
                }
            }
        }
    }

    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t m = bmask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t b0 = (w << 6) + bit;
            uint32_t lo = g->bucket_off[b0];
            uint32_t hi = g->bucket_off[b0 + 1u];
            for (uint32_t idx = lo; idx < hi; ++idx) {
                uint32_t tid = g->bucket_cols[idx];
                if (tid < g->tok->vocab_size &&
                    ((g->in_shortlist_bits[tid >> 6] >> (tid & 63u)) & 1ULL) != 0ULL) {
                    continue; /* already inside static 32K shortlist */
                }
                if (ik2_grammar_accepts_col(g, st, tid, NULL)) {
                    return false; /* found a legal token outside shortlist -> keep full 201K! */
                }
            }
        }
    }
    return true;
}

bool ik2_grammar_extract_legal_ids(const ik2_grammar_t *g,
                                   const ik2_grammar_state_t *st,
                                   uint32_t *out_ids,
                                   uint32_t max_ids,
                                   uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!out_ids || max_ids == 0u || !ik2_grammar_is_closed_state(g, st)) return false;

    uint64_t bmask[4];
    bool allow_eos = false;
    ag_compute_valid_first_bytes(g, st, bmask, &allow_eos);

    uint32_t n_b0 = (uint32_t)(__builtin_popcountll(bmask[0]) + __builtin_popcountll(bmask[1]) +
                               __builtin_popcountll(bmask[2]) + __builtin_popcountll(bmask[3]));
    if (n_b0 > 48u) return false;

    uint32_t cnt = 0u;
    if (allow_eos && g->eos_col < g->eff_vocab) {
        uint32_t tid = g->use_shortlist ? g->shortlist_ids[g->eos_col] : g->eos_col;
        if (cnt >= max_ids) return false;
        out_ids[cnt++] = tid;
    }
    {
        const uint32_t sp_cols[4] = {
            g->col_end_msg, g->col_invoke_json, g->col_content_text, g->col_msg_model
        };
        for (uint32_t si = 0u; si < 4u; ++si) {
            uint32_t sc = sp_cols[si];
            if (sc < g->eff_vocab && ik2_grammar_accepts_col(g, st, sc, NULL)) {
                uint32_t tid = g->use_shortlist ? g->shortlist_ids[sc] : sc;
                if (cnt >= max_ids) return false;
                out_ids[cnt++] = tid;
            }
        }
    }

    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t m = bmask[w];
        while (m) {
            uint32_t bit = (uint32_t)__builtin_ctzll(m);
            m &= m - 1ULL;
            uint32_t b0 = (w << 6) + bit;
            uint32_t lo = g->bucket_off[b0];
            uint32_t hi = g->bucket_off[b0 + 1u];
            for (uint32_t idx = lo; idx < hi; ++idx) {
                uint32_t col = g->bucket_cols[idx];
                if (ik2_grammar_accepts_col(g, st, col, NULL)) {
                    if (cnt >= max_ids) return false;
                    out_ids[cnt++] = g->use_shortlist ? g->shortlist_ids[col] : col;
                }
            }
        }
    }

    if (cnt == 0u) return false;
    if (cnt > 1u) {
        qsort(out_ids, cnt, sizeof(uint32_t), ag_cmp_u32_asc);
        uint32_t u = 1u;
        for (uint32_t i = 1u; i < cnt; ++i) {
            if (out_ids[i] != out_ids[u - 1u]) out_ids[u++] = out_ids[i];
        }
        cnt = u;
    }
    if (out_count) *out_count = cnt;
    return true;
}

uint32_t ik2_grammar_argmax_subset(const ik2_grammar_t *g,
                                   const ik2_grammar_state_t *st,
                                   const float *logits_row,
                                   const uint32_t *subset_ids,
                                   uint32_t subset_valid,
                                   uint32_t subset_stride,
                                   const ik2_logits_stats_t *gpu_st,
                                   bool has_penalties) {
    if (!subset_ids || subset_valid == 0u) return 0u;
    if (subset_valid > subset_stride) subset_valid = subset_stride;

    if (!has_penalties && gpu_st && gpu_st->argmax_id < subset_valid) {
        if (!ik2_grammar_is_active(g) || !st ||
            ik2_grammar_accepts_token(g, st, subset_ids[gpu_st->argmax_id], NULL)) {
            return gpu_st->argmax_id;
        }
        if (gpu_st->topk_ids[15] < subset_stride) {
            uint32_t best_c = UINT32_MAX;
            float    best_v = -1e30f;
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t c = gpu_st->topk_ids[k];
                if (c < subset_valid && ik2_grammar_accepts_token(g, st, subset_ids[c], NULL)) {
                    float v = logits_row[c];
                    if (best_c == UINT32_MAX || v > best_v || (v == best_v && c < best_c)) {
                        best_v = v;
                        best_c = c;
                    }
                }
            }
            if (best_c != UINT32_MAX) return best_c;
        }
    }

    uint32_t best_c = UINT32_MAX;
    float    best_v = -1e30f;
    for (uint32_t c = 0u; c < subset_valid; ++c) {
        float v = logits_row[c];
        if (best_c != UINT32_MAX && v < best_v) continue;
        if (best_c != UINT32_MAX && v == best_v && c > best_c) continue;
        if (!ik2_grammar_is_active(g) || !st ||
            ik2_grammar_accepts_token(g, st, subset_ids[c], NULL)) {
            best_v = v;
            best_c = c;
        }
    }
    return (best_c != UINT32_MAX) ? best_c : 0u;
}

uint32_t ik2_grammar_mask_subset(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 float *logits_rw,
                                 const uint32_t *subset_ids,
                                 uint32_t subset_valid,
                                 uint32_t subset_stride) {
    if (!logits_rw || !subset_ids || subset_stride == 0u) return 0u;
    if (subset_valid > subset_stride) subset_valid = subset_stride;
    uint32_t valid_cnt = 0u;
    for (uint32_t c = 0u; c < subset_valid; ++c) {
        if (!ik2_grammar_is_active(g) || !st ||
            ik2_grammar_accepts_token(g, st, subset_ids[c], NULL)) {
            valid_cnt++;
        } else {
            logits_rw[c] = -1e30f;
        }
    }
    for (uint32_t c = subset_valid; c < subset_stride; ++c) {
        logits_rw[c] = -1e30f;
    }
    if (valid_cnt == 0u && subset_valid > 0u) {
        logits_rw[0] = 0.0f;
        valid_cnt = 1u;
    }
    return valid_cnt;
}

/* ============================================================================
 * 6. Schema-Forced Speculative Co-Drafter & DFlash2 Candidate Filter
 * ============================================================================ */

/*
 * Extract maximal deterministic forced byte string from `st`, injecting the
 * model's learned (or default spaced) JSON formatting style after ':' and ','.
 * Sets `*hits_complete_out = true` iff the forced bytes reach root completion.
 */
static size_t ag_extract_forced_bytes(const ik2_grammar_t *g,
                                      const ik2_grammar_state_t *st,
                                      char *out_buf, size_t max_bytes,
                                      bool *hits_complete_out) {
    if (hits_complete_out) *hits_complete_out = false;
    if (!ik2_grammar_is_active(g) || !st || st->free_text || st->root_done || max_bytes == 0u) {
        return 0u;
    }
    /* At start of AUTO tool_choice, do NOT force a tool call — let target decide tool vs text! */
    if (g->is_tool_grammar && g->tool_choice == IK2_TOOL_CHOICE_AUTO) {
        if (g->envelope == IK2_TOOL_ENV_INKLING2) {
            if (st->env_phase == INK_ENV_HEAD_FN && st->stack[0].match_pos == 0u &&
                st->n_calls_done == 0u && st->end_msg_done == 0u) {
                return 0u;
            }
        } else if ((g->env_prefix_len > 0u && st->env_phase == 0u && st->env_pos == 0u) ||
                   (g->env_prefix_len == 0u && st->sp == 0 && st->stack[0].phase == PH_VAL_START)) {
            return 0u;
        }
    }

    ik2_grammar_state_t cur = *st;
    size_t n = 0u;
    bool prefer_space = (g->ws_style != IK2_WS_STYLE_COMPACT); /* default ": " and ", " */

    while (n < max_bytes) {
        if (g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
            if (cur.env_phase == INK_ENV_AFTER_CALL || cur.env_phase == INK_ENV_AFTER_TEXT) {
                if (hits_complete_out) *hits_complete_out = true;
                break;
            }
            if (cur.env_phase == INK_ENV_NEED_END_MSG) {
                if (g->col_end_msg < g->eff_vocab && n + 15u <= max_bytes) {
                    ik2_grammar_state_t nxt;
                    if (ik2_grammar_accepts_token(g, &cur, g->tok_end_msg_id, &nxt)) {
                        memcpy(out_buf + n, "<|end_message|>", 15u);
                        n += 15u;
                        cur = nxt;
                        if (hits_complete_out) *hits_complete_out = true;
                    }
                }
                break;
            }
            if (cur.env_phase == INK_ENV_HEAD_FN) {
                bool can_invoke = (g->col_invoke_json < g->eff_vocab) &&
                                  ik2_grammar_accepts_token(g, &cur, g->tok_invoke_json_id, NULL);
                uint32_t m = cur.stack[0].cand_mask;
                if (can_invoke && m != 0u && (m & (m - 1u)) == 0u) {
                    uint32_t t = (uint32_t)__builtin_ctz(m);
                    if (cur.stack[0].match_pos == g->tools[t].name_len) {
                        if (n + 28u > max_bytes) break;
                        ik2_grammar_state_t nxt;
                        if (!ik2_grammar_accepts_token(g, &cur, g->tok_invoke_json_id, &nxt)) break;
                        memcpy(out_buf + n, "<|content_invoke_tool_json|>", 28u);
                        n += 28u;
                        cur = nxt;
                        continue;
                    }
                }
                if (can_invoke) {
                    /* Prefix-overlapping tool names: both <|content_invoke_tool_json|> and longer name bytes are valid */
                    break;
                }
            }
        }
        if (cur.root_done) {
            if (hits_complete_out) *hits_complete_out = true;
            break;
        }

        /* Envelope prefix / suffix are 100% deterministic once entered */
        if (cur.env_phase == 0u && cur.env_pos < g->env_prefix_len) {
            uint8_t nb = (uint8_t)g->env_prefix[cur.env_pos];
            if (!ik2_grammar_advance_byte(g, &cur, nb)) break;
            out_buf[n++] = (char)nb;
            continue;
        }
        if (cur.env_phase == 2u && cur.env_pos < g->env_suffix_len) {
            uint8_t nb = (uint8_t)g->env_suffix[cur.env_pos];
            if (!ik2_grammar_advance_byte(g, &cur, nb)) break;
            out_buf[n++] = (char)nb;
            continue;
        }

        /* Inject canonical space right after ':' or ',' when prefer_space is active */
        if (prefer_space && cur.ws_run == 0u && cur.env_phase == 1u && cur.sp >= 0) {
            uint8_t ph = cur.stack[cur.sp].phase;
            bool right_after_punct =
                (ph == PH_OBJ_NEXT_QUOTE || ph == PH_TD_FN_Q || ph == PH_TD_ARGS_Q) ||
                (ph == PH_VAL_START && cur.sp > 0 &&
                 (cur.stack[cur.sp - 1].phase == PH_OBJ_COLON ||
                  cur.stack[cur.sp - 1].phase == PH_TD_ARGS_COLON ||
                  cur.stack[cur.sp - 1].phase == PH_ARR_AFTER_ITEM));
            if (right_after_punct) {
                ik2_grammar_state_t sp_st = cur;
                if (ik2_grammar_advance_byte(g, &sp_st, ' ')) {
                    cur = sp_st;
                    out_buf[n++] = ' ';
                    continue;
                }
            }
        }

        /* Only ignore optional JSON structural whitespace in structural phases — NEVER inside strings/enums/keys/numbers! */
        bool skip_struct_ws = false;
        if (cur.env_phase == 1u && cur.sp >= 0) {
            uint8_t ph = cur.stack[cur.sp].phase;
            skip_struct_ws =
                (ph == PH_VAL_START      || ph == PH_OBJ_OPEN       || ph == PH_OBJ_NEXT_QUOTE ||
                 ph == PH_OBJ_COLON      || ph == PH_OBJ_AFTER_VAL  || ph == PH_ARR_OPEN       ||
                 ph == PH_ARR_AFTER_ITEM || ph == PH_TD_NAME_Q      || ph == PH_TD_NAME_COLON  ||
                 ph == PH_TD_FN_Q        || ph == PH_TD_COMMA       || ph == PH_TD_ARGS_Q      ||
                 ph == PH_TD_ARGS_COLON  || ph == PH_TD_CLOSE);
        }

        uint32_t non_ws_cnt = 0u;
        uint8_t  sole_byte  = 0u;
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (skip_struct_ws && ag_is_json_ws((uint8_t)b)) continue;
            ik2_grammar_state_t probe = cur;
            if (ik2_grammar_advance_byte(g, &probe, (uint8_t)b)) {
                non_ws_cnt++;
                sole_byte = (uint8_t)b;
                if (non_ws_cnt > 1u) break;
            }
        }
        if (non_ws_cnt != 1u) break;

        if (!ik2_grammar_advance_byte(g, &cur, sole_byte)) break;
        out_buf[n++] = (char)sole_byte;
    }

    if (cur.root_done && hits_complete_out) *hits_complete_out = true;
    return n;
}

uint32_t ik2_grammar_draft_forced(const ik2_grammar_t *g,
                                  const ik2_grammar_state_t *st,
                                  uint32_t max_draft,
                                  uint32_t *out_tok_ids) {
    if (!ik2_grammar_is_active(g) || !st || !out_tok_ids || max_draft == 0u || !g->tok) {
        return 0u;
    }
    char forced[256];
    bool hits_complete = false;
    size_t flen = ag_extract_forced_bytes(g, st, forced, sizeof(forced) - 1u, &hits_complete);
    if (flen < 2u) return 0u;
    forced[flen] = '\0';

    uint32_t enc[128];
    int n_enc = bpe_encode(g->tok, forced, enc, 128);
    if (n_enc <= 0) return 0u;

    /*
     * BPE-Boundary Safety Invariant:
     *   If `forced` stops at an open value boundary (e.g. `{"title": "` before `"Team`),
     *   the final BPE token (`"` or ` "`) can merge with the upcoming value word (`"Team`).
     *   Dropping the single trailing boundary token when `!hits_complete` guarantees
     *   100% canonical BPE merge invariance on `enc[0 .. keep-1]`!
     */
    uint32_t keep = (uint32_t)n_enc;
    if (!hits_complete) {
        if (keep <= 1u) return 0u;
        keep -= 1u;
    }
    if (keep > max_draft) keep = max_draft;

    /* Certify every drafted token is accepted by `st` (and mapped in shortlist if active) */
    ik2_grammar_state_t cur = *st;
    uint32_t valid_k = 0u;
    for (uint32_t i = 0u; i < keep; ++i) {
        uint32_t tid = enc[i];
        if (g->use_shortlist) {
            bool in_sl = false;
            for (uint32_t s = 0u; s < g->shortlist_sz; ++s) {
                if (g->shortlist_ids[s] == tid) { in_sl = true; break; }
            }
            if (!in_sl) break;
        }
        ik2_grammar_state_t nxt;
        if (!ik2_grammar_accepts_token(g, &cur, tid, &nxt)) break;
        out_tok_ids[valid_k++] = tid;
        cur = nxt;
    }
    return valid_k;
}

void ik2_grammar_filter_top16(const ik2_grammar_t *g,
                              const ik2_grammar_state_t *st,
                              uint32_t cand_toks[16],
                              float    cand_scores[16],
                              float    cand_lps[16],
                              const float *raw_logits_row,
                              uint32_t df_scan_vocab,
                              const uint32_t *df_shortlist_ids,
                              uint32_t df_shortlist_sz,
                              bool     df_use_shortlist) {
    if (!ik2_grammar_is_active(g) || !st || !cand_toks) return;

    uint32_t valid_t[16];
    float    valid_s[16];
    float    valid_lp[16];
    uint32_t n_valid = 0u;

    for (uint32_t k = 0u; k < 16u; ++k) {
        if (cand_scores && cand_scores[k] <= -1e20f) continue;
        if (ik2_grammar_accepts_token(g, st, cand_toks[k], NULL)) {
            valid_t[n_valid]  = cand_toks[k];
            valid_s[n_valid]  = cand_scores ? cand_scores[k] : 0.0f;
            valid_lp[n_valid] = cand_lps    ? cand_lps[k]    : -0.2f;
            n_valid++;
        }
    }

    if (n_valid == 0u && raw_logits_row && df_scan_vocab > 0u) {
        /* Fallback: find highest-logit schema-valid token in DFlash2 row */
        uint32_t best_tid = g->tok ? g->tok->eos_id : 0u;
        float    best_v   = -1e30f;
        bool     found    = false;
        if (df_scan_vocab == g->eff_vocab && df_use_shortlist == g->use_shortlist) {
            uint32_t col = ik2_grammar_argmax_fast(g, st, raw_logits_row, df_scan_vocab, NULL, false);
            best_tid = (df_use_shortlist && df_shortlist_ids && col < df_shortlist_sz)
                           ? df_shortlist_ids[col] : col;
            best_v   = raw_logits_row[col];
            found    = true;
        } else {
            for (uint32_t c = 0u; c < df_scan_vocab; ++c) {
                float v = raw_logits_row[c];
                if (found && v <= best_v) continue;
                uint32_t tid = (df_use_shortlist && df_shortlist_ids && c < df_shortlist_sz)
                                   ? df_shortlist_ids[c] : c;
                if (ik2_grammar_accepts_token(g, st, tid, NULL)) {
                    best_v   = v;
                    best_tid = tid;
                    found    = true;
                }
            }
        }
        if (found) {
            valid_t[0]  = best_tid;
            valid_s[0]  = best_v;
            valid_lp[0] = -0.05f;
            n_valid     = 1u;
        }
    }

    /* Renormalize log-probs over surviving schema-valid candidates */
    if (n_valid > 0u && cand_lps) {
        float max_s = valid_s[0];
        for (uint32_t i = 1u; i < n_valid; ++i) {
            if (valid_s[i] > max_s) max_s = valid_s[i];
        }
        double z = 0.0;
        for (uint32_t i = 0u; i < n_valid; ++i) z += exp((double)(valid_s[i] - max_s));
        float lse = max_s + (float)log(z > 1e-30 ? z : 1e-30);
        for (uint32_t i = 0u; i < n_valid; ++i) valid_lp[i] = valid_s[i] - lse;
    }

    for (uint32_t k = 0u; k < 16u; ++k) {
        if (k < n_valid) {
            cand_toks[k] = valid_t[k];
            if (cand_scores) cand_scores[k] = valid_s[k];
            if (cand_lps)    cand_lps[k]    = valid_lp[k];
        } else {
            cand_toks[k] = (n_valid > 0u) ? valid_t[0] : 0u;
            if (cand_scores) cand_scores[k] = -1e30f;
            if (cand_lps)    cand_lps[k]    = -1e30f;
        }
    }
}

uint32_t ik2_grammar_splice_linear_chain(const ik2_grammar_t *g,
                                         const ik2_grammar_state_t *after_cur_st,
                                         uint32_t *draft_toks_io,
                                         float    *draft_probs_io,
                                         uint32_t  in_draft_k,
                                         uint32_t  max_draft_k,
                                         uint32_t *spliced_extra_out) {
    if (spliced_extra_out) *spliced_extra_out = 0u;
    if (!ik2_grammar_is_active(g) || !after_cur_st || !draft_toks_io) return in_draft_k;
    if (max_draft_k < in_draft_k) max_draft_k = in_draft_k;

    ik2_grammar_state_t cur = *after_cur_st;
    uint32_t out_k = 0u;
    uint32_t spliced = 0u;

    for (uint32_t i = 0u; i < in_draft_k && out_k < max_draft_k; ++i) {
        if (ik2_grammar_is_complete(g, &cur)) {
            /* Root JSON / tool call already closed! Splice <|end_message|> (if applicable) + EOS! */
            if (!cur.end_msg_done && g->col_end_msg < g->eff_vocab && out_k < max_draft_k &&
                ik2_grammar_accepts_token(g, &cur, g->tok_end_msg_id, &cur)) {
                draft_toks_io[out_k] = g->tok_end_msg_id;
                if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
                out_k++;
                spliced++;
            }
            if (g->tok && g->eos_col < g->eff_vocab && out_k < max_draft_k) {
                draft_toks_io[out_k] = g->tok->eos_id;
                if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
                out_k++;
                spliced++;
            }
            if (spliced_extra_out) *spliced_extra_out = spliced;
            return out_k;
        }

        /* Check if schema forces a deterministic multi-token burst right here! */
        uint32_t forced_ids[64];
        uint32_t rem_f = max_draft_k - out_k;
        if (rem_f > 64u) rem_f = 64u;
        uint32_t nf = ik2_grammar_draft_forced(g, &cur, rem_f, forced_ids);
        if (nf >= 2u) {
            /* Consume matching neural prefix & splice forced deterministic tokens! */
            uint32_t matched_neural = 0u;
            while (i + matched_neural < in_draft_k && matched_neural < nf &&
                   draft_toks_io[i + matched_neural] == forced_ids[matched_neural]) {
                matched_neural++;
            }
            for (uint32_t f = 0u; f < nf && out_k < max_draft_k; ++f) {
                draft_toks_io[out_k] = forced_ids[f];
                if (draft_probs_io) draft_probs_io[out_k] = 0.985f;
                (void)ik2_grammar_accepts_token(g, &cur, forced_ids[f], &cur);
                out_k++;
                if (f >= matched_neural) spliced++;
            }
            if (matched_neural < nf) {
                /* Neural drafter diverged from forced spine; downstream neural tokens are stale, stop or extend forced! */
                if (ik2_grammar_is_complete(g, &cur)) {
                    if (!cur.end_msg_done && g->col_end_msg < g->eff_vocab && out_k < max_draft_k &&
                        ik2_grammar_accepts_token(g, &cur, g->tok_end_msg_id, &cur)) {
                        draft_toks_io[out_k] = g->tok_end_msg_id;
                        if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
                        out_k++;
                        spliced++;
                    }
                    if (g->tok && g->eos_col < g->eff_vocab && out_k < max_draft_k) {
                        draft_toks_io[out_k] = g->tok->eos_id;
                        if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
                        out_k++;
                        spliced++;
                    }
                }
                if (spliced_extra_out) *spliced_extra_out = spliced;
                return out_k;
            }
            i += matched_neural - 1u;
            continue;
        }

        uint32_t dtok = draft_toks_io[i];
        ik2_grammar_state_t nxt;
        if (ik2_grammar_accepts_token(g, &cur, dtok, &nxt)) {
            draft_toks_io[out_k] = dtok;
            if (draft_probs_io && out_k != i) draft_probs_io[out_k] = draft_probs_io[i];
            cur = nxt;
            out_k++;
        } else {
            /* Illegal token at step i: attempt forced replacement, else truncate cleanly */
            if (nf == 1u) {
                draft_toks_io[out_k] = forced_ids[0];
                if (draft_probs_io) draft_probs_io[out_k] = 0.985f;
                (void)ik2_grammar_accepts_token(g, &cur, forced_ids[0], &cur);
                out_k++;
                spliced++;
            }
            break;
        }
    }

    /* Tail extension: if DFlash2 ended right at a closing quote/value, splice forced `, "next_key":`! */
    if (out_k < max_draft_k && !ik2_grammar_is_complete(g, &cur)) {
        uint32_t tail_ids[64];
        uint32_t rem_t = max_draft_k - out_k;
        if (rem_t > 64u) rem_t = 64u;
        uint32_t ntail = ik2_grammar_draft_forced(g, &cur, rem_t, tail_ids);
        for (uint32_t f = 0u; f < ntail && out_k < max_draft_k; ++f) {
            draft_toks_io[out_k] = tail_ids[f];
            if (draft_probs_io) draft_probs_io[out_k] = 0.985f;
            (void)ik2_grammar_accepts_token(g, &cur, tail_ids[f], &cur);
            out_k++;
            spliced++;
        }
    }
    if (ik2_grammar_is_complete(g, &cur)) {
        if (!cur.end_msg_done && g->col_end_msg < g->eff_vocab && out_k < max_draft_k &&
            ik2_grammar_accepts_token(g, &cur, g->tok_end_msg_id, &cur)) {
            draft_toks_io[out_k] = g->tok_end_msg_id;
            if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
            out_k++;
            spliced++;
        }
        if (out_k < max_draft_k && g->tok && g->eos_col < g->eff_vocab) {
            draft_toks_io[out_k] = g->tok->eos_id;
            if (draft_probs_io) draft_probs_io[out_k] = 0.99f;
            out_k++;
            spliced++;
        }
    }

    if (spliced_extra_out) *spliced_extra_out = spliced;
    return out_k;
}
