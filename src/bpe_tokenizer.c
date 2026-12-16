/*
 * bpe_tokenizer.c — High-Throughput Zero-Dependency C11 Hugging Face tokenizer.json BPE Codec
 */

#define _POSIX_C_SOURCE 200809L
#include "bpe_tokenizer.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ctype.h>
#include <stdatomic.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t g_byte_to_cp[256];
static int16_t  g_cp_to_byte[512];
static bool     g_tables_ready = false;

static void init_byte_level_tables(void) {
    if (g_tables_ready) return;
    for (int i = 0; i < 512; ++i) g_cp_to_byte[i] = -1;

    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33;  b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint16_t cp = direct[b] ? (uint16_t)b : (uint16_t)(256 + n++);
        g_byte_to_cp[b] = cp;
        if (cp < 512u) g_cp_to_byte[cp] = (int16_t)b;
    }
    g_tables_ready = true;
}

static inline uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ull;
    const uint8_t *p = (const uint8_t *)s;
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, sizeof(w));
        h ^= w;
        h *= 1099511628211ull;
    }
    for (; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h ^ (h >> 32);
}

static inline uint64_t hash_pair(uint32_t a, uint32_t b) {
    uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return x;
}

static size_t encode_utf8_cp(uint32_t cp, char out[4]) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = (char)(0xF0u | (cp >> 18));
    out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4;
}

static char *arena_push(char **base_ptr, size_t *used, size_t *cap, const char *src, size_t len) {
    if (*used + len + 65u > *cap) {
        return NULL; /* Arena pre-sized generously from JSON file size */
    }
    char *dst = *base_ptr + *used;
    if (len > 0u) memcpy(dst, src, len);
    dst[len] = '\0';
    *used += len + 1u;
    return dst;
}

static int vocab_insert(bpe_tokenizer_t *tok, const char *s, size_t len, uint32_t id) {
    if (id >= (1u << 24)) return -EINVAL;
    if (id >= tok->id_cap) {
        uint32_t new_cap = (tok->id_cap == 0u) ? 262144u : (tok->id_cap * 2u);
        while (new_cap <= id) new_cap *= 2u;
        char    **n_str = (char    **)realloc(tok->id_to_str,     (size_t)new_cap * sizeof(char *));
        uint16_t *n_len = (uint16_t *)realloc(tok->id_to_len,     (size_t)new_cap * sizeof(uint16_t));
        char    **n_raw = (char    **)realloc(tok->id_to_raw,     (size_t)new_cap * sizeof(char *));
        uint16_t *n_rln = (uint16_t *)realloc(tok->id_to_raw_len, (size_t)new_cap * sizeof(uint16_t));
        if (!n_str || !n_len || !n_raw || !n_rln) {
            if (n_str) tok->id_to_str = n_str;
            if (n_len) tok->id_to_len = n_len;
            if (n_raw) tok->id_to_raw = n_raw;
            if (n_rln) tok->id_to_raw_len = n_rln;
            return -ENOMEM;
        }
        memset(n_str + tok->id_cap, 0, (size_t)(new_cap - tok->id_cap) * sizeof(char *));
        memset(n_len + tok->id_cap, 0, (size_t)(new_cap - tok->id_cap) * sizeof(uint16_t));
        memset(n_raw + tok->id_cap, 0, (size_t)(new_cap - tok->id_cap) * sizeof(char *));
        memset(n_rln + tok->id_cap, 0, (size_t)(new_cap - tok->id_cap) * sizeof(uint16_t));
        tok->id_to_str     = n_str;
        tok->id_to_len     = n_len;
        tok->id_to_raw     = n_raw;
        tok->id_to_raw_len = n_rln;
        tok->id_cap        = new_cap;
    }
    if (id >= tok->vocab_size) tok->vocab_size = id + 1u;

    char *copy = arena_push(&tok->str_arena, &tok->arena_used, &tok->arena_cap, s, len);
    if (!copy) return -ENOMEM;

    tok->id_to_str[id] = copy;
    tok->id_to_len[id] = (len <= 65535u) ? (uint16_t)len : 65535u;

    size_t mask = tok->hash_cap - 1u;
    size_t idx = (size_t)(fnv1a_bytes(s, len) & mask);
    for (size_t probe = 0; probe < tok->hash_cap; ++probe) {
        if (tok->str_to_id[idx].text == NULL) {
            tok->str_to_id[idx].text = copy;
            tok->str_to_id[idx].id   = id;
            tok->str_to_id[idx].len  = (uint32_t)len;
            return 0;
        }
        if (tok->str_to_id[idx].len == (uint32_t)len &&
            memcmp(tok->str_to_id[idx].text, s, len) == 0) {
            tok->str_to_id[idx].id = id;
            return 0;
        }
        idx = (idx + 1u) & mask;
    }
    return -ENOSPC;
}

uint32_t bpe_lookup_id(const bpe_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok->str_to_id || tok->hash_cap == 0) return UINT32_MAX;
    size_t mask = tok->hash_cap - 1u;
    size_t idx = (size_t)(fnv1a_bytes(s, len) & mask);
    for (size_t probe = 0; probe < tok->hash_cap; ++probe) {
        const bpe_vocab_entry_t *e = &tok->str_to_id[idx];
        if (e->text == NULL) return UINT32_MAX;
        if (e->len == (uint32_t)len && memcmp(e->text, s, len) == 0) {
            return e->id;
        }
        idx = (idx + 1u) & mask;
    }
    return UINT32_MAX;
}

static void merge_insert(bpe_tokenizer_t *tok, uint32_t a, uint32_t b, uint32_t merged_id, uint32_t rank) {
    size_t mask = tok->merge_cap - 1u;
    size_t idx = (size_t)(hash_pair(a, b) & mask);
    for (size_t probe = 0; probe < tok->merge_cap; ++probe) {
        if (tok->merge_table[idx].rank == UINT32_MAX) {
            tok->merge_table[idx].a = a;
            tok->merge_table[idx].b = b;
            tok->merge_table[idx].merged_id = merged_id;
            tok->merge_table[idx].rank = rank;
            tok->num_merges++;
            return;
        }
        if (tok->merge_table[idx].a == a && tok->merge_table[idx].b == b) {
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static inline const bpe_merge_t *merge_lookup(const bpe_tokenizer_t *tok, uint32_t a, uint32_t b) {
    if (!tok->merge_table || tok->merge_cap == 0u) return NULL;
    size_t mask = tok->merge_cap - 1u;
    size_t idx = (size_t)(hash_pair(a, b) & mask);
    for (size_t probe = 0; probe < tok->merge_cap; ++probe) {
        const bpe_merge_t *m = &tok->merge_table[idx];
        if (m->rank == UINT32_MAX) return NULL;
        if (m->a == a && m->b == b) return m;
        idx = (idx + 1u) & mask;
    }
    return NULL;
}

static inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

static inline uint32_t parse_hex4(const char *p) {
    return ((uint32_t)hex_nibble(p[0]) << 12) |
           ((uint32_t)hex_nibble(p[1]) << 8)  |
           ((uint32_t)hex_nibble(p[2]) << 4)  |
           (uint32_t)hex_nibble(p[3]);
}

/* Fast JSON string unescaper: uses memchr fast-scan for plain unescaped runs */
static int parse_json_str(const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
    const char *p = *pp;
    while (p < end && (unsigned char)*p <= ' ') p++;
    if (p >= end || *p != '"') return -1;
    p++;
    /* Fast unescaped run scan via SIMD memchr for '"' */
    const char *q = (const char *)memchr(p, '"', (size_t)(end - p));
    if (!q) return -1;
    const char *bs = (const char *)memchr(p, '\\', (size_t)(q - p));
    if (__builtin_expect(bs == NULL, 1)) {
        size_t len = (size_t)(q - p);
        if (len >= cap) len = cap - 1u;
        memcpy(out, p, len);
        out[len] = '\0';
        *out_len = len;
        *pp = q + 1;
        return 0;
    }
    size_t n = 0;
    if (bs > p) {
        size_t pre = (size_t)(bs - p);
        if (pre >= cap) pre = cap - 1u;
        memcpy(out, p, pre);
        n = pre;
        p = bs;
    }
    while (p < end && *p != '"') {
        char ch = *p++;
        if (ch == '\\' && p < end) {
            char esc = *p++;
            if (esc == 'n') ch = '\n';
            else if (esc == 't') ch = '\t';
            else if (esc == 'r') ch = '\r';
            else if (esc == 'b') ch = '\b';
            else if (esc == 'f') ch = '\f';
            else if (esc == '"' || esc == '\\' || esc == '/') ch = esc;
            else if (esc == 'u' && p + 4 <= end) {
                uint32_t cp = parse_hex4(p);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    uint32_t low = parse_hex4(p + 2);
                    if (low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        p += 6;
                    }
                }
                char u8[4];
                size_t ulen = encode_utf8_cp(cp, u8);
                if (n + ulen < cap) {
                    memcpy(out + n, u8, ulen);
                    n += ulen;
                }
                continue;
            }
        }
        if (n + 1 < cap) out[n++] = ch;
    }
    if (p >= end || *p != '"') return -1;
    p++;
    out[n] = '\0';
    *out_len = n;
    *pp = p;
    return 0;
}

static inline uint32_t parse_u32_fast(const char **p, const char *end) {
    const char *s = *p;
    uint64_t v = 0ull;
    while (s < end) {
        unsigned d = (unsigned)(*s - '0');
        if (d >= 10u) break;
        v = v * 10ull + (uint64_t)d;
        if (v >= (1ull << 24)) v = (1ull << 24);
        s++;
    }
    *p = s;
    return (uint32_t)v;
}

static void parse_added_tokens(bpe_tokenizer_t *tok, const char *buf, const char *end) {
    const char *ap = strstr(buf, "\"added_tokens\"");
    if (!ap) return;
    ap = strchr(ap + 14, '[');
    if (!ap) return;
    ap++;

    char key[128], content[1024];
    size_t klen = 0, clen = 0;

    while (ap < end) {
        while (ap < end && ((unsigned char)*ap <= ' ' || *ap == ',')) ap++;
        if (ap >= end || *ap == ']') break;
        if (*ap != '{') break;
        ap++;

        bool has_id = false, has_content = false;
        uint32_t id = 0;
        clen = 0;
        content[0] = '\0';

        while (ap < end) {
            while (ap < end && ((unsigned char)*ap <= ' ' || *ap == ',')) ap++;
            if (ap >= end || *ap == '}') { if (ap < end) ap++; break; }
            if (parse_json_str(&ap, end, key, sizeof(key), &klen) != 0) return;
            while (ap < end && ((unsigned char)*ap <= ' ' || *ap == ':')) ap++;
            if (ap >= end) return;

            if (klen == 2 && key[0] == 'i' && key[1] == 'd' && (unsigned)(*ap - '0') < 10u) {
                id = parse_u32_fast(&ap, end);
                has_id = true;
            } else if (klen == 7 && memcmp(key, "content", 7) == 0 && *ap == '"') {
                if (parse_json_str(&ap, end, content, sizeof(content), &clen) != 0) return;
                has_content = true;
            } else if (*ap == '"') {
                char skip[256]; size_t slen = 0;
                if (parse_json_str(&ap, end, skip, sizeof(skip), &slen) != 0) return;
            } else {
                while (ap < end && *ap != ',' && *ap != '}') ap++;
            }
        }
        if (has_id && has_content && clen > 0 && id < (1u << 24) && tok->num_special < (1u << 20)) {
            if (vocab_insert(tok, content, clen, id) == 0 && id < tok->vocab_size && tok->id_to_str[id]) {
                if (tok->num_special == tok->cap_special) {
                    size_t ncap = tok->cap_special ? tok->cap_special * 2u : 64u;
                    bpe_vocab_entry_t *grown = (bpe_vocab_entry_t *)realloc(
                        tok->special_tokens, ncap * sizeof(bpe_vocab_entry_t));
                    if (grown) {
                        tok->special_tokens = grown;
                        tok->cap_special = ncap;
                    }
                }
                if (tok->num_special < tok->cap_special) {
                    tok->special_tokens[tok->num_special].text = tok->id_to_str[id];
                    tok->special_tokens[tok->num_special].id   = id;
                    tok->special_tokens[tok->num_special].len  = (uint32_t)clen;
                    tok->num_special++;
                }
            }
        }
    }
}

static size_t decode_bytelevel_piece(const char *s, size_t slen, char *out_buf, size_t out_cap) {
    size_t out_n = 0;
    size_t i = 0;
    while (i < slen && out_n + 1u < out_cap) {
        uint8_t c0 = (uint8_t)s[i];
        uint32_t cp = 0;
        size_t adv = 1;
        if (c0 < 0x80u) {
            cp = c0;
            adv = 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < slen) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[i + 1u] & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < slen) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                 ((uint32_t)((uint8_t)s[i + 1u] & 0x3Fu) << 6) |
                 (uint32_t)((uint8_t)s[i + 2u] & 0x3Fu);
            adv = 3;
        } else {
            out_buf[out_n++] = (char)c0;
            i++;
            continue;
        }
        if (cp < 512u && g_cp_to_byte[cp] >= 0) {
            out_buf[out_n++] = (char)g_cp_to_byte[cp];
        } else {
            for (size_t k = 0; k < adv && out_n + 1u < out_cap; ++k) {
                out_buf[out_n++] = s[i + k];
            }
        }
        i += adv;
    }
    out_buf[out_n] = '\0';
    return out_n;
}

static void build_fast_lookup_tables(bpe_tokenizer_t *tok) {
    /* 1. O(1) single-byte token lookup */
    for (int b = 0; b < 256; ++b) {
        uint32_t id = UINT32_MAX;
        if (tok->byte_level) {
            char u8[4];
            size_t ulen = encode_utf8_cp(g_byte_to_cp[b], u8);
            id = bpe_lookup_id(tok, u8, ulen);
        } else {
            char ch = (char)b;
            id = bpe_lookup_id(tok, &ch, 1u);
        }
        tok->byte_tok_id[b] = (id != UINT32_MAX) ? id : 0u;
    }

    /* 2. Pre-decode all pieces into zeroed raw_arena (isolating id_to_raw from str_arena & supporting up to 64 KiB tokens) */
    tok->raw_cap   = tok->arena_used + 8192u;
    tok->raw_arena = (char *)calloc(1u, tok->raw_cap);
    tok->raw_used  = 0u;
    if (tok->raw_arena) {
        size_t dec_cap = 65536u;
        char *dec_tmp = (char *)malloc(dec_cap);
        if (dec_tmp) {
            for (uint32_t id = 0; id < tok->vocab_size; ++id) {
                const char *s = tok->id_to_str[id];
                if (!s) continue;
                size_t slen = tok->id_to_len[id];
                if (!tok->byte_level) {
                    char *rcopy = arena_push(&tok->raw_arena, &tok->raw_used, &tok->raw_cap, s, slen);
                    if (rcopy) {
                        tok->id_to_raw[id]     = rcopy;
                        tok->id_to_raw_len[id] = (uint16_t)slen;
                    }
                } else if (slen + 1u < dec_cap) {
                    size_t rlen = decode_bytelevel_piece(s, slen, dec_tmp, dec_cap);
                    char *rcopy = arena_push(&tok->raw_arena, &tok->raw_used, &tok->raw_cap, dec_tmp, rlen);
                    if (rcopy) {
                        tok->id_to_raw[id]     = rcopy;
                        tok->id_to_raw_len[id] = (uint16_t)rlen;
                    }
                }
            }
            free(dec_tmp);
        }
    }

    /* 3. 256-bucket 32-bit first-byte index for special tokens (no 16-bit wraparound on >=65536 added_tokens!) */
    memset(tok->special_first_mask, 0, sizeof(tok->special_first_mask));
    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (size_t s = 0; s < tok->num_special; ++s) {
        if (tok->special_tokens[s].len > 0u) {
            uint8_t c0 = (uint8_t)tok->special_tokens[s].text[0];
            tok->special_first_mask[c0] = 1u;
            counts[c0]++;
        }
    }
    uint32_t sum = 0u;
    for (int b = 0; b < 256; ++b) {
        tok->special_bucket_off[b] = sum;
        sum += counts[b];
    }
    tok->special_bucket_off[256] = sum;
    if (sum > 0u) {
        tok->special_sorted_idx = (uint32_t *)malloc((size_t)sum * sizeof(uint32_t));
        if (tok->special_sorted_idx) {
            uint32_t cur[256];
            memcpy(cur, tok->special_bucket_off, sizeof(cur));
            for (size_t s = 0; s < tok->num_special; ++s) {
                if (tok->special_tokens[s].len > 0u) {
                    uint8_t c0 = (uint8_t)tok->special_tokens[s].text[0];
                    tok->special_sorted_idx[cur[c0]++] = (uint32_t)s;
                }
            }
            /* Insertion-sort each bucket descending by token length for early longest-match exit */
            for (int b = 0; b < 256; ++b) {
                uint32_t lo = tok->special_bucket_off[b];
                uint32_t hi = tok->special_bucket_off[b + 1];
                for (uint32_t i = lo + 1u; i < hi; ++i) {
                    uint32_t key = tok->special_sorted_idx[i];
                    uint32_t klen = tok->special_tokens[key].len;
                    size_t j = (size_t)i;
                    while (j > (size_t)lo && tok->special_tokens[tok->special_sorted_idx[j - 1u]].len < klen) {
                        tok->special_sorted_idx[j] = tok->special_sorted_idx[j - 1u];
                        j--;
                    }
                    tok->special_sorted_idx[j] = key;
                }
            }
        }
    }
    int active_fb = 0, single_ch = -1;
    for (int b = 0; b < 256; ++b) {
        if (tok->special_first_mask[b]) {
            active_fb++;
            single_ch = b;
        }
    }
    tok->special_single_ch = (active_fb == 1) ? (int16_t)single_ch : -1;

    /* 4. Precompute 65,536-entry O(1) 2-byte chunk merge ID & rank tables (2 x 256 KiB) */
    tok->byte_pair_tok  = (uint32_t *)malloc(65536u * sizeof(uint32_t));
    tok->byte_pair_rank = (uint32_t *)malloc(65536u * sizeof(uint32_t));
    if (tok->byte_pair_tok && tok->byte_pair_rank) {
        if (tok->is_tiktoken) {
            for (uint32_t b0 = 0; b0 < 256u; ++b0) {
                uint32_t row = b0 << 8;
                char p2[2];
                p2[0] = (char)b0;
                for (uint32_t b1 = 0; b1 < 256u; ++b1) {
                    p2[1] = (char)b1;
                    uint32_t mid = bpe_lookup_id(tok, p2, 2u);
                    tok->byte_pair_tok[row | b1]  = mid;
                    tok->byte_pair_rank[row | b1] = mid;
                }
            }
        } else {
            for (uint32_t b0 = 0; b0 < 256u; ++b0) {
                uint32_t id0 = tok->byte_tok_id[b0];
                uint32_t row = b0 << 8;
                for (uint32_t b1 = 0; b1 < 256u; ++b1) {
                    const bpe_merge_t *m = merge_lookup(tok, id0, tok->byte_tok_id[b1]);
                    tok->byte_pair_tok[row | b1]  = m ? m->merged_id : UINT32_MAX;
                    tok->byte_pair_rank[row | b1] = m ? m->rank      : UINT32_MAX;
                }
            }
        }
    }
}

/* =========================================================================
 * Wave-3 Compiled Tokenizer Sidecar ("IK2BPE01"):
 *   Eliminates 18 MB JSON parsing + 400K hash-table insertions on warm startups
 *   (< 0.3 ms vs 37-140 ms) while validating exact source file size, mtime_nsec,
 *   head/tail content hash, and a 64-bit MAC over the entire binary payload.
 * ========================================================================= */
#define BPE_BIN_MAGIC "IK2BPE02"
#define BPE_BIN_VER   2u

typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t byte_level;
    uint64_t src_size;
    int64_t  src_mtime_sec;
    int64_t  src_mtime_nsec;
    uint64_t src_sample_hash;
    uint32_t vocab_size;
    uint32_t id_cap;
    uint32_t eos_id;
    uint32_t bos_id;
    int32_t  special_single_ch;
    uint32_t num_special;
    uint64_t arena_used;
    uint64_t raw_used;
    uint64_t hash_cap;
    uint64_t merge_cap;
    uint64_t num_merges;
    uint64_t payload_bytes;
    uint64_t payload_hash;
    uint64_t header_mac;
} bpe_bin_hdr_t;

static inline uint64_t bpe_read_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t bpe_wymum(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = (__uint128_t)a * (__uint128_t)b;
    return (uint64_t)r ^ (uint64_t)(r >> 64);
#else
    uint64_t ha = a >> 32, la = (uint32_t)a, hb = b >> 32, lb = (uint32_t)b;
    uint64_t rh = ha * hb, rm0 = ha * lb, rm1 = hb * la, rl = la * lb;
    uint64_t t = rl + (rm0 << 32), c = (t < rl), lo = t + (rm1 << 32);
    c += (lo < t);
    return lo ^ (rh + (rm0 >> 32) + (rm1 >> 32) + c);
#endif
}

static uint64_t bpe_wyhash64(const void *data, size_t len, uint64_t seed) {
    static const uint64_t P0 = 0xa0761d6478bd642full;
    static const uint64_t P1 = 0xe7037ed1a0b428dbull;
    static const uint64_t P2 = 0x8ebc6af09c88c6e3ull;
    static const uint64_t P3 = 0x589965cc75374cc3ull;
    const uint8_t *p = (const uint8_t *)data;
    seed ^= bpe_wymum(seed ^ P0, P1);
    uint64_t a = 0ull, b = 0ull;
    size_t i = len;
    if (i > 64u) {
        uint64_t see1 = seed, see2 = seed;
        do {
            seed = bpe_wymum(bpe_read_u64_le(p +  0) ^ P1, bpe_read_u64_le(p +  8) ^ seed);
            see1 = bpe_wymum(bpe_read_u64_le(p + 16) ^ P2, bpe_read_u64_le(p + 24) ^ see1);
            see2 = bpe_wymum(bpe_read_u64_le(p + 32) ^ P3, bpe_read_u64_le(p + 40) ^ see2);
            seed = bpe_wymum(bpe_read_u64_le(p + 48) ^ P0, bpe_read_u64_le(p + 56) ^ seed);
            p += 64;
            i -= 64;
        } while (i > 64u);
        seed ^= see1 ^ see2;
    }
    while (i > 16u) {
        seed = bpe_wymum(bpe_read_u64_le(p) ^ P1, bpe_read_u64_le(p + 8) ^ seed);
        p += 16;
        i -= 16;
    }
    if (i >= 8u) {
        a = bpe_read_u64_le(p);
        b = bpe_read_u64_le(p + i - 8u);
    } else if (i > 0u) {
        a = ((uint64_t)p[0] << 16) | ((uint64_t)p[i >> 1] << 8) | (uint64_t)p[i - 1u];
        b = 0ull;
    }
    return bpe_wymum(bpe_wymum(a ^ P1, b ^ seed) ^ P0 ^ (uint64_t)len, P1);
}

static inline size_t bpe_align8(size_t x) { return (x + 7u) & ~(size_t)7u; }

static size_t bpe_compute_sidecar_layout(uint32_t v, size_t arena_used, size_t raw_used,
                                         size_t hcap, size_t mcap, uint32_t n_sp, uint32_t sp_tot,
                                         size_t offs[17]) {
    size_t cur = 0u;
    offs[0]  = cur; cur += bpe_align8(arena_used);                          /* str_arena */
    offs[1]  = cur; cur += bpe_align8(raw_used);                            /* raw_arena */
    offs[2]  = cur; cur += bpe_align8((size_t)v * sizeof(int32_t));         /* str_offs */
    offs[3]  = cur; cur += bpe_align8((size_t)v * sizeof(int32_t));         /* raw_offs */
    offs[4]  = cur; cur += bpe_align8((size_t)v * sizeof(uint16_t));        /* id_to_len */
    offs[5]  = cur; cur += bpe_align8((size_t)v * sizeof(uint16_t));        /* id_to_raw_len */
    offs[6]  = cur; cur += bpe_align8(hcap * sizeof(int32_t));              /* ht_offs */
    offs[7]  = cur; cur += bpe_align8(hcap * sizeof(uint32_t));             /* ht_ids */
    offs[8]  = cur; cur += bpe_align8(hcap * sizeof(uint32_t));             /* ht_lens */
    offs[9]  = cur; cur += bpe_align8(mcap * sizeof(bpe_merge_t));          /* merge_table */
    offs[10] = cur; cur += bpe_align8(256u * sizeof(uint32_t));             /* byte_tok_id */
    offs[11] = cur; cur += bpe_align8(65536u * sizeof(uint32_t));           /* byte_pair_tok */
    offs[12] = cur; cur += bpe_align8(65536u * sizeof(uint32_t));           /* byte_pair_rank */
    offs[13] = cur; cur += bpe_align8(256u * sizeof(uint8_t));              /* special_first_mask */
    offs[14] = cur; cur += bpe_align8(257u * sizeof(uint32_t));             /* special_bucket_off */
    offs[15] = cur; cur += bpe_align8((size_t)n_sp * 2u * sizeof(uint32_t));/* sp_ids + sp_lens */
    offs[16] = cur; cur += bpe_align8((size_t)sp_tot * sizeof(uint32_t));   /* special_sorted_idx */
    return cur;
}

static uint64_t bpe_hash_source_sample(int fd, size_t fsz) {
    uint8_t sample[8192];
    size_t n_head = (fsz < 4096u) ? fsz : 4096u;
    if (pread(fd, sample, n_head, 0) != (ssize_t)n_head) return 0;
    size_t total = n_head;
    if (fsz > 4096u) {
        size_t tail_off = fsz - 4096u;
        if (pread(fd, sample + total, 4096u, (off_t)tail_off) == 4096) {
            total += 4096u;
        }
    }
    return bpe_wyhash64(sample, total, 0x425045535243534Dull ^ (uint64_t)fsz);
}

static bool bpe_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t nw = write(fd, p + done, len - done);
        if (nw <= 0) return false;
        done += (size_t)nw;
    }
    return true;
}

int bpe_save_compiled(const bpe_tokenizer_t *tok, const char *bin_path,
                      uint64_t src_size, int64_t mtime_sec, int64_t mtime_nsec, uint64_t sample_hash) {
    if (!tok || !bin_path || tok->vocab_size == 0u || !tok->str_arena || !tok->raw_arena ||
        !tok->str_to_id || !tok->merge_table || !tok->byte_pair_tok || !tok->byte_pair_rank) {
        return -EINVAL;
    }

    const uint32_t v = tok->vocab_size;
    /* Right-size compact power-of-2 hash & merge tables (~4-8x smaller than JSON file-size estimate!) */
    size_t c_hcap = 1024u;
    while (c_hcap < (size_t)v * 2u && c_hcap < (1u << 21)) c_hcap <<= 1;
    size_t c_mcap = 1024u;
    while (c_mcap < (tok->num_merges + 1u) * 2u && c_mcap < (1u << 21)) c_mcap <<= 1;

    uint32_t sp_total = tok->special_bucket_off[256];
    size_t offs[17];
    size_t payload_bytes = bpe_compute_sidecar_layout(v, tok->arena_used, tok->raw_used,
                                                      c_hcap, c_mcap, (uint32_t)tok->num_special,
                                                      sp_total, offs);
    size_t total_sz = sizeof(bpe_bin_hdr_t) + payload_bytes;
    uint8_t *img = (uint8_t *)calloc(1u, total_sz);
    if (!img) return -ENOMEM;

    uint8_t *pl = img + sizeof(bpe_bin_hdr_t);
    memcpy(pl + offs[0], tok->str_arena, tok->arena_used);
    memcpy(pl + offs[1], tok->raw_arena, tok->raw_used);

    int32_t *str_offs = (int32_t *)(pl + offs[2]);
    int32_t *raw_offs = (int32_t *)(pl + offs[3]);
    for (uint32_t i = 0; i < v; ++i) {
        str_offs[i] = tok->id_to_str[i] ? (int32_t)(tok->id_to_str[i] - tok->str_arena) : -1;
        raw_offs[i] = tok->id_to_raw[i] ? (int32_t)(tok->id_to_raw[i] - tok->raw_arena) : -1;
    }
    memcpy(pl + offs[4], tok->id_to_len,     (size_t)v * sizeof(uint16_t));
    memcpy(pl + offs[5], tok->id_to_raw_len, (size_t)v * sizeof(uint16_t));

    int32_t  *ht_offs = (int32_t  *)(pl + offs[6]);
    uint32_t *ht_ids  = (uint32_t *)(pl + offs[7]);
    uint32_t *ht_lens = (uint32_t *)(pl + offs[8]);
    for (size_t i = 0; i < c_hcap; ++i) ht_offs[i] = -1;
    size_t hmask = c_hcap - 1u;
    for (size_t s = 0; s < tok->hash_cap; ++s) {
        const bpe_vocab_entry_t *e = &tok->str_to_id[s];
        if (!e->text) continue;
        size_t idx = (size_t)(fnv1a_bytes(e->text, e->len) & hmask);
        for (size_t pr = 0; pr < c_hcap; ++pr) {
            if (ht_offs[idx] < 0) {
                ht_offs[idx] = (int32_t)(e->text - tok->str_arena);
                ht_ids[idx]  = e->id;
                ht_lens[idx] = e->len;
                break;
            }
            idx = (idx + 1u) & hmask;
        }
    }

    bpe_merge_t *mtab = (bpe_merge_t *)(pl + offs[9]);
    for (size_t i = 0; i < c_mcap; ++i) mtab[i].rank = UINT32_MAX;
    size_t mmask = c_mcap - 1u;
    for (size_t s = 0; s < tok->merge_cap; ++s) {
        const bpe_merge_t *m = &tok->merge_table[s];
        if (m->rank == UINT32_MAX) continue;
        size_t idx = (size_t)(hash_pair(m->a, m->b) & mmask);
        for (size_t pr = 0; pr < c_mcap; ++pr) {
            if (mtab[idx].rank == UINT32_MAX) {
                mtab[idx] = *m;
                break;
            }
            idx = (idx + 1u) & mmask;
        }
    }

    memcpy(pl + offs[10], tok->byte_tok_id,        sizeof(tok->byte_tok_id));
    memcpy(pl + offs[11], tok->byte_pair_tok,      65536u * sizeof(uint32_t));
    memcpy(pl + offs[12], tok->byte_pair_rank,     65536u * sizeof(uint32_t));
    memcpy(pl + offs[13], tok->special_first_mask, sizeof(tok->special_first_mask));
    memcpy(pl + offs[14], tok->special_bucket_off, sizeof(tok->special_bucket_off));
    if (tok->num_special > 0u) {
        uint32_t *sp_ids  = (uint32_t *)(pl + offs[15]);
        uint32_t *sp_lens = sp_ids + tok->num_special;
        for (size_t i = 0; i < tok->num_special; ++i) {
            sp_ids[i]  = tok->special_tokens[i].id;
            sp_lens[i] = tok->special_tokens[i].len;
        }
    }
    if (sp_total > 0u && tok->special_sorted_idx) {
        memcpy(pl + offs[16], tok->special_sorted_idx, (size_t)sp_total * sizeof(uint32_t));
    }

    bpe_bin_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, BPE_BIN_MAGIC, 8);
    hdr.version           = BPE_BIN_VER;
    hdr.byte_level        = tok->byte_level ? 1u : 0u;
    hdr.src_size          = src_size;
    hdr.src_mtime_sec     = mtime_sec;
    hdr.src_mtime_nsec    = mtime_nsec;
    hdr.src_sample_hash   = sample_hash;
    hdr.vocab_size        = v;
    hdr.id_cap            = v;
    hdr.eos_id            = tok->eos_id;
    hdr.bos_id            = tok->bos_id;
    hdr.special_single_ch = (int32_t)tok->special_single_ch;
    hdr.num_special       = (uint32_t)tok->num_special;
    hdr.arena_used        = tok->arena_used;
    hdr.raw_used          = tok->raw_used;
    hdr.hash_cap          = c_hcap;
    hdr.merge_cap         = c_mcap;
    hdr.num_merges        = tok->num_merges;
    hdr.payload_bytes     = payload_bytes;
    hdr.payload_hash      = bpe_wyhash64(pl, payload_bytes, 0x4250455041594C44ull);
    hdr.header_mac        = bpe_wyhash64(&hdr, offsetof(bpe_bin_hdr_t, header_mac), 0x4250454844524D41ull);
    memcpy(img, &hdr, sizeof(hdr));

    char tmp_path[1024];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", bin_path, (int)getpid());
    int rc = -1;
    if (tn > 0 && (size_t)tn < sizeof(tmp_path)) {
        int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd >= 0) {
            bool ok = bpe_write_all(fd, img, total_sz);
            if (ok && fsync(fd) != 0) ok = false;
            if (ok) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            if (close(fd) != 0) ok = false;
            if (ok && rename(tmp_path, bin_path) == 0) {
                rc = 0;
            } else {
                unlink(tmp_path);
            }
        }
    }
    free(img);
    return rc;
}

static atomic_uint_fast64_t g_bpe_uid_counter = 1u;

int bpe_load_compiled(bpe_tokenizer_t *tok, const char *bin_path,
                      uint64_t exp_size, int64_t exp_mtime_sec, int64_t exp_mtime_nsec, uint64_t exp_sample_hash) {
    int fd = open(bin_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -errno;

    struct stat sb;
    if (fstat(fd, &sb) != 0 || (size_t)sb.st_size < sizeof(bpe_bin_hdr_t)) {
        close(fd);
        return -EINVAL;
    }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -EIO;

    bpe_bin_hdr_t hdr;
    memcpy(&hdr, map, sizeof(hdr));
    if (memcmp(hdr.magic, BPE_BIN_MAGIC, 8) != 0 ||
        hdr.version != BPE_BIN_VER ||
        hdr.header_mac != bpe_wyhash64(&hdr, offsetof(bpe_bin_hdr_t, header_mac), 0x4250454844524D41ull) ||
        sizeof(bpe_bin_hdr_t) + hdr.payload_bytes != fsz ||
        hdr.vocab_size == 0u || hdr.vocab_size > (1u << 22) ||
        hdr.hash_cap == 0u || (hdr.hash_cap & (hdr.hash_cap - 1u)) != 0u ||
        hdr.merge_cap == 0u || (hdr.merge_cap & (hdr.merge_cap - 1u)) != 0u) {
        munmap(map, fsz);
        (void)unlink(bin_path);
        return -EBADMSG;
    }
    if (exp_size != 0u &&
        (hdr.src_size != exp_size ||
         hdr.src_mtime_sec != exp_mtime_sec ||
         hdr.src_mtime_nsec != exp_mtime_nsec ||
         hdr.src_sample_hash != exp_sample_hash)) {
        munmap(map, fsz);
        return -ESTALE;
    }

    const uint8_t *pl = map + sizeof(bpe_bin_hdr_t);
    /* Pre-commit 64-bit Wyhash64 MAC over 100% of payload bytes! */
    if (bpe_wyhash64(pl, (size_t)hdr.payload_bytes, 0x4250455041594C44ull) != hdr.payload_hash) {
        munmap(map, fsz);
        (void)unlink(bin_path);
        return -EBADMSG;
    }

    uint32_t sp_total_probe = 0u;
    size_t offs[17];
    /* Read special_bucket_off[256] safely after computing base offsets */
    (void)bpe_compute_sidecar_layout(hdr.vocab_size, (size_t)hdr.arena_used, (size_t)hdr.raw_used,
                                     (size_t)hdr.hash_cap, (size_t)hdr.merge_cap, hdr.num_special,
                                     0u, offs);
    if (offs[14] + 257u * sizeof(uint32_t) > hdr.payload_bytes) {
        munmap(map, fsz);
        (void)unlink(bin_path);
        return -EBADMSG;
    }
    memcpy(&sp_total_probe, pl + offs[14] + 256u * sizeof(uint32_t), sizeof(uint32_t));
    size_t want_pay = bpe_compute_sidecar_layout(hdr.vocab_size, (size_t)hdr.arena_used, (size_t)hdr.raw_used,
                                                 (size_t)hdr.hash_cap, (size_t)hdr.merge_cap, hdr.num_special,
                                                 sp_total_probe, offs);
    if (want_pay != (size_t)hdr.payload_bytes) {
        munmap(map, fsz);
        (void)unlink(bin_path);
        return -EBADMSG;
    }

    const uint32_t v = hdr.vocab_size;
    init_byte_level_tables();
    memset(tok, 0, sizeof(*tok));
    tok->mmap_base    = map;
    tok->mmap_size    = fsz;
    tok->instance_uid = (uint64_t)atomic_fetch_add(&g_bpe_uid_counter, 1u);
    tok->vocab_size   = v;
    tok->id_cap       = v;
    tok->eos_id       = hdr.eos_id;
    tok->bos_id       = hdr.bos_id;
    tok->byte_level   = (hdr.byte_level != 0u);
    tok->arena_used   = (size_t)hdr.arena_used;
    tok->arena_cap    = (size_t)hdr.arena_used;
    tok->raw_used     = (size_t)hdr.raw_used;
    tok->raw_cap      = (size_t)hdr.raw_used;
    tok->hash_cap     = (size_t)hdr.hash_cap;
    tok->merge_cap    = (size_t)hdr.merge_cap;
    tok->num_merges   = (size_t)hdr.num_merges;
    tok->num_special  = hdr.num_special;
    tok->cap_special  = hdr.num_special;
    tok->special_single_ch = (int16_t)hdr.special_single_ch;

    /* Zero-copy read-only pointers directly into verified MAP_PRIVATE VMA! */
    tok->str_arena          = (char *)(uintptr_t)(pl + offs[0]);
    tok->raw_arena          = (char *)(uintptr_t)(pl + offs[1]);
    tok->id_to_len          = (uint16_t *)(uintptr_t)(pl + offs[4]);
    tok->id_to_raw_len      = (uint16_t *)(uintptr_t)(pl + offs[5]);
    tok->merge_table        = (bpe_merge_t *)(uintptr_t)(pl + offs[9]);
    tok->byte_pair_tok      = (uint32_t *)(uintptr_t)(pl + offs[11]);
    tok->byte_pair_rank     = (uint32_t *)(uintptr_t)(pl + offs[12]);
    tok->special_sorted_idx = (sp_total_probe > 0u) ? (uint32_t *)(uintptr_t)(pl + offs[16]) : NULL;

    memcpy(tok->byte_tok_id,        pl + offs[10], sizeof(tok->byte_tok_id));
    memcpy(tok->special_first_mask, pl + offs[13], sizeof(tok->special_first_mask));
    memcpy(tok->special_bucket_off, pl + offs[14], sizeof(tok->special_bucket_off));

    tok->id_to_str = (char **)malloc((size_t)v * sizeof(char *));
    tok->id_to_raw = (char **)malloc((size_t)v * sizeof(char *));
    tok->str_to_id = (bpe_vocab_entry_t *)malloc(tok->hash_cap * sizeof(bpe_vocab_entry_t));
    if (!tok->id_to_str || !tok->id_to_raw || !tok->str_to_id) {
        bpe_free(tok);
        return -ENOMEM;
    }

    const int32_t  *str_offs = (const int32_t  *)(pl + offs[2]);
    const int32_t  *raw_offs = (const int32_t  *)(pl + offs[3]);
    const int32_t  *ht_offs  = (const int32_t  *)(pl + offs[6]);
    const uint32_t *ht_ids   = (const uint32_t *)(pl + offs[7]);
    const uint32_t *ht_lens  = (const uint32_t *)(pl + offs[8]);
    for (uint32_t i = 0; i < v; ++i) {
        int32_t so = str_offs[i];
        int32_t ro = raw_offs[i];
        tok->id_to_str[i] = (so >= 0 && (size_t)so < tok->arena_used) ? (tok->str_arena + so) : NULL;
        tok->id_to_raw[i] = (ro >= 0 && (size_t)ro < tok->raw_used)   ? (tok->raw_arena + ro) : NULL;
    }
    for (size_t i = 0; i < tok->hash_cap; ++i) {
        int32_t ho = ht_offs[i];
        tok->str_to_id[i].text = (ho >= 0 && (size_t)ho < tok->arena_used) ? (tok->str_arena + ho) : NULL;
        tok->str_to_id[i].id   = ht_ids[i];
        tok->str_to_id[i].len  = ht_lens[i];
    }

    if (hdr.num_special > 0u) {
        const uint32_t *sp_ids  = (const uint32_t *)(pl + offs[15]);
        const uint32_t *sp_lens = sp_ids + hdr.num_special;
        tok->special_tokens = (bpe_vocab_entry_t *)calloc(hdr.num_special, sizeof(bpe_vocab_entry_t));
        if (!tok->special_tokens) {
            bpe_free(tok);
            return -ENOMEM;
        }
        for (size_t i = 0; i < hdr.num_special; ++i) {
            uint32_t sid = sp_ids[i];
            tok->special_tokens[i].id   = sid;
            tok->special_tokens[i].len  = sp_lens[i];
            tok->special_tokens[i].text = (sid < v) ? tok->id_to_str[sid] : NULL;
        }
    }
    return 0;
}

int bpe_load_json(bpe_tokenizer_t *tok, const char *path) {
    init_byte_level_tables();
    memset(tok, 0, sizeof(*tok));
    if (!path) return -EINVAL;

    uint64_t src_size = 0, src_hash = 0;
    int64_t  src_msec = 0, src_mnsec = 0;
    char     sidecar_path[1024];
    bool     can_sidecar = false;
    {
        int sfd = open(path, O_RDONLY | O_CLOEXEC);
        if (sfd < 0) return -errno;
        struct stat sb;
        if (fstat(sfd, &sb) != 0 || sb.st_size <= 0) {
            close(sfd);
            return -EINVAL;
        }
        src_size  = (uint64_t)sb.st_size;
        src_msec  = (int64_t)sb.st_mtim.tv_sec;
        src_mnsec = (int64_t)sb.st_mtim.tv_nsec;
        if (src_size >= 16384u) {
            src_hash = bpe_hash_source_sample(sfd, (size_t)src_size);
            int sn = snprintf(sidecar_path, sizeof(sidecar_path), "%s.ik2bpe", path);
            if (sn > 0 && (size_t)sn < sizeof(sidecar_path)) {
                can_sidecar = true;
                if (bpe_load_compiled(tok, sidecar_path, src_size, src_msec, src_mnsec, src_hash) == 0) {
                    close(sfd);
                    return 0;
                }
            }
        }
        close(sfd);
    }

    FILE *f = fopen(path, "rb");
    if (!f) return -errno;

    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return -EINVAL; }

    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return -ENOMEM; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return -EIO;
    }
    buf[sz] = '\0';
    fclose(f);

    /* Size hash tables & contiguous string arena proportionally to JSON size (avoids 16 MiB over-alloc on tiny tests, fits 524K vocab) */
    size_t est_entries = (size_t)sz / 8u + 1024u;
    size_t hcap = 4096u;
    tok->instance_uid = (uint64_t)atomic_fetch_add(&g_bpe_uid_counter, 1u);
    while (hcap < est_entries * 2u && hcap < (1u << 22)) hcap <<= 1;
    tok->hash_cap  = hcap;
    tok->merge_cap = hcap;
    tok->arena_cap = (size_t)sz * 2u + 65536u;
    tok->str_arena = (char *)calloc(1u, tok->arena_cap);
    tok->str_to_id = (bpe_vocab_entry_t *)calloc(tok->hash_cap, sizeof(bpe_vocab_entry_t));
    tok->merge_table = (bpe_merge_t *)malloc(tok->merge_cap * sizeof(bpe_merge_t));
    if (!tok->str_arena || !tok->str_to_id || !tok->merge_table) {
        free(buf); bpe_free(tok); return -ENOMEM;
    }
    for (size_t i = 0; i < tok->merge_cap; ++i) tok->merge_table[i].rank = UINT32_MAX;

    const char *end = buf + sz;
    size_t tmp_cap = 65536u;
    char *tmp = (char *)malloc(tmp_cap), *tmp2 = (char *)malloc(tmp_cap);
    if (!tmp || !tmp2) { free(tmp); free(tmp2); free(buf); bpe_free(tok); return -ENOMEM; }
    size_t tlen = 0, tlen2 = 0;

    const char *model_p = strstr(buf, "\"model\"");
    const char *vp = strstr(model_p ? model_p : buf, "\"vocab\"");
    if (vp) {
        vp = strchr(vp + 7, '{');
        if (vp) {
            vp++;
            while (vp < end) {
                while (vp < end && ((unsigned char)*vp <= ' ' || *vp == ',')) vp++;
                if (vp >= end || *vp == '}') break;
                if (parse_json_str(&vp, end, tmp, tmp_cap, &tlen) != 0) break;
                while (vp < end && ((unsigned char)*vp <= ' ' || *vp == ':')) vp++;
                if (vp >= end || (unsigned)(*vp - '0') >= 10u) break;
                uint32_t id = parse_u32_fast(&vp, end);
                if (vocab_insert(tok, tmp, tlen, id) != 0) {
                    free(tmp); free(tmp2); free(buf); bpe_free(tok); return -ENOMEM;
                }
            }
        }
    }

    parse_added_tokens(tok, buf, end);

    const char *mp = strstr(vp ? vp : buf, "\"merges\"");
    if (!mp) mp = strstr(buf, "\"merges\"");
    if (mp) {
        mp = strchr(mp + 8, '[');
        if (mp) {
            mp++;
            uint32_t rank = 0;
            while (mp < end) {
                while (mp < end && ((unsigned char)*mp <= ' ' || *mp == ',')) mp++;
                if (mp >= end || *mp == ']') break;

                const char *a_str = NULL, *b_str = NULL;
                size_t la = 0, lb = 0;

                if (*mp == '[') {
                    mp++;
                    if (parse_json_str(&mp, end, tmp, tmp_cap, &tlen) != 0) break;
                    while (mp < end && ((unsigned char)*mp <= ' ' || *mp == ',')) mp++;
                    if (parse_json_str(&mp, end, tmp2, tmp_cap, &tlen2) != 0) break;
                    while (mp < end && (unsigned char)*mp <= ' ') mp++;
                    if (mp < end && *mp == ']') mp++;
                    a_str = tmp;  la = tlen;
                    b_str = tmp2; lb = tlen2;
                } else {
                    if (parse_json_str(&mp, end, tmp, tmp_cap, &tlen) != 0) break;
                    char *sp = (char *)memchr(tmp, ' ', tlen);
                    if (sp) {
                        a_str = tmp;
                        la = (size_t)(sp - tmp);
                        b_str = sp + 1;
                        lb = tlen - la - 1u;
                    }
                }

                if (a_str && b_str) {
                    uint32_t id_a = bpe_lookup_id(tok, a_str, la);
                    uint32_t id_b = bpe_lookup_id(tok, b_str, lb);
                    if (id_a != UINT32_MAX && id_b != UINT32_MAX && la + lb < tmp_cap) {
                        memmove(tmp + la, b_str, lb);
                        uint32_t id_m = bpe_lookup_id(tok, tmp, la + lb);
                        if (id_m != UINT32_MAX) {
                            merge_insert(tok, id_a, id_b, id_m, rank);
                        }
                    }
                }
                rank++;
            }
        }
    }

    tok->byte_level = (strstr(buf, "\"ByteLevel\"") != NULL) ||
                      (bpe_lookup_id(tok, "\xC4\xA0", 2) != UINT32_MAX);

    tok->eos_id = bpe_lookup_id(tok, "<|content_model_end_sampling|>", 30);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = bpe_lookup_id(tok, "<|endoftext|>", 13);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = bpe_lookup_id(tok, "<|im_end|>", 10);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = bpe_lookup_id(tok, "</s>", 4);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = 0;
    tok->bos_id = bpe_lookup_id(tok, "<|begin_of_text|>", 17);
    if (tok->bos_id == UINT32_MAX) tok->bos_id = bpe_lookup_id(tok, "<s>", 3);
    if (tok->bos_id == UINT32_MAX) tok->bos_id = bpe_lookup_id(tok, "<|endoftext|>", 13);
    if (tok->bos_id == UINT32_MAX) tok->bos_id = tok->eos_id;

    free(tmp);
    free(tmp2);
    free(buf);
    if (tok->vocab_size == 0u) {
        bpe_free(tok);
        return -EINVAL;
    }
    build_fast_lookup_tables(tok);
    if (can_sidecar) {
        (void)bpe_save_compiled(tok, sidecar_path, src_size, src_msec, src_mnsec, src_hash);
    }
    return 0;
}

static int bpe_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int bpe_b64_decode(const char *src, size_t slen, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t out = 0u;
    uint32_t acc = 0u;
    int bits = 0;
    for (size_t i = 0u; i < slen; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        int v = bpe_b64_val(c);
        if (v < 0) return -EINVAL;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out >= dst_cap) return -ENOSPC;
            dst[out++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out_len = out;
    return 0;
}

int bpe_load_tiktoken(bpe_tokenizer_t *tok, const char *tiktoken_path,
                      const char *const *special_strs, const uint32_t *special_ids,
                      size_t num_specials) {
    if (!tok || !tiktoken_path) return -EINVAL;
    memset(tok, 0, sizeof(*tok));
    tok->instance_uid = atomic_fetch_add_explicit(&g_bpe_uid_counter, 1u, memory_order_relaxed);
    tok->byte_level   = false;
    tok->is_tiktoken  = true;
    init_byte_level_tables();

    FILE *fp = fopen(tiktoken_path, "rb");
    if (!fp) return -errno;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz_l = ftell(fp);
    if (fsz_l <= 0) { fclose(fp); return -EINVAL; }
    rewind(fp);
    size_t fsz = (size_t)fsz_l;
    char *buf = (char *)malloc(fsz + 1u);
    if (!buf) { fclose(fp); return -ENOMEM; }
    size_t nr = fread(buf, 1, fsz, fp);
    fclose(fp);
    buf[nr] = '\0';

    /* Count non-empty lines to size open-addressing hash table + arena once */
    size_t n_lines = 0u;
    for (size_t i = 0u; i < nr; ++i) {
        if (buf[i] == '\n') n_lines++;
    }
    n_lines += num_specials + 64u;
    size_t hcap = 1024u;
    while (hcap < n_lines * 2u) hcap <<= 1u;

    tok->hash_cap  = hcap;
    tok->str_to_id = (bpe_vocab_entry_t *)calloc(hcap, sizeof(bpe_vocab_entry_t));
    tok->arena_cap = nr + num_specials * 64u + 65536u;
    tok->str_arena = (char *)calloc(1u, tok->arena_cap);
    if (!tok->str_to_id || !tok->str_arena) {
        free(buf);
        bpe_free(tok);
        return -ENOMEM;
    }

    uint8_t dec_buf[4096];
    const char *p = buf;
    const char *end = buf + nr;
    while (p < end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
        if (p >= end) break;
        const char *b64_s = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
        const char *b64_e = p;
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || *p == '\r' || *p == '\n') {
            while (p < end && *p != '\n') p++;
            continue;
        }
        uint32_t rank = parse_u32_fast(&p, end);
        while (p < end && *p != '\n') p++;

        size_t dlen = 0u;
        if (bpe_b64_decode(b64_s, (size_t)(b64_e - b64_s), dec_buf, sizeof(dec_buf), &dlen) == 0 && dlen > 0u) {
            if (vocab_insert(tok, (const char *)dec_buf, dlen, rank) != 0) {
                free(buf);
                bpe_free(tok);
                return -ENOMEM;
            }
        }
    }
    free(buf);

    /* Optional caller-supplied special tokens (e.g., Qwen4 <|im_start|>/<|im_end|> or Inkling-2) */
    for (size_t i = 0u; i < num_specials; ++i) {
        if (!special_strs || !special_strs[i] || !special_ids) continue;
        size_t slen = strlen(special_strs[i]);
        if (slen == 0u) continue;
        uint32_t sid = special_ids[i];
        if (vocab_insert(tok, special_strs[i], slen, sid) == 0 && sid < tok->vocab_size && tok->id_to_str[sid]) {
            if (tok->num_special == tok->cap_special) {
                size_t ncap = tok->cap_special ? tok->cap_special * 2u : 32u;
                bpe_vocab_entry_t *grown = (bpe_vocab_entry_t *)realloc(
                    tok->special_tokens, ncap * sizeof(bpe_vocab_entry_t));
                if (!grown) { bpe_free(tok); return -ENOMEM; }
                tok->special_tokens = grown;
                tok->cap_special = ncap;
            }
            tok->special_tokens[tok->num_special].text = tok->id_to_str[sid];
            tok->special_tokens[tok->num_special].id   = sid;
            tok->special_tokens[tok->num_special].len  = (uint32_t)slen;
            tok->num_special++;
        }
    }

    if (tok->vocab_size == 0u) {
        bpe_free(tok);
        return -EINVAL;
    }

    tok->eos_id = bpe_lookup_id(tok, "<|content_model_end_sampling|>", 30);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = bpe_lookup_id(tok, "<|im_end|>", 10);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = bpe_lookup_id(tok, "<|endoftext|>", 13);
    if (tok->eos_id == UINT32_MAX) tok->eos_id = 0u;
    tok->bos_id = bpe_lookup_id(tok, "<|begin_of_text|>", 17);
    if (tok->bos_id == UINT32_MAX) tok->bos_id = bpe_lookup_id(tok, "<|im_start|>", 12);
    if (tok->bos_id == UINT32_MAX) tok->bos_id = tok->eos_id;

    build_fast_lookup_tables(tok);
    return 0;
}

int bpe_load_auto(bpe_tokenizer_t *tok, const char *path_or_dir) {
    if (!tok || !path_or_dir) return -EINVAL;
    struct stat sb;
    if (stat(path_or_dir, &sb) != 0) return -errno;
    if (S_ISDIR(sb.st_mode)) {
        char cand[640];
        snprintf(cand, sizeof(cand), "%s/tokenizer.json", path_or_dir);
        if (stat(cand, &sb) == 0 && S_ISREG(sb.st_mode)) {
            return bpe_load_json(tok, cand);
        }
        snprintf(cand, sizeof(cand), "%s/tiktoken/tokenizer.model", path_or_dir);
        if (stat(cand, &sb) == 0 && S_ISREG(sb.st_mode)) {
            return bpe_load_tiktoken(tok, cand, NULL, NULL, 0u);
        }
        snprintf(cand, sizeof(cand), "%s/tokenizer.tiktoken", path_or_dir);
        if (stat(cand, &sb) == 0 && S_ISREG(sb.st_mode)) {
            return bpe_load_tiktoken(tok, cand, NULL, NULL, 0u);
        }
        return -ENOENT;
    }
    size_t l = strlen(path_or_dir);
    if ((l >= 9u && strcmp(path_or_dir + l - 9u, ".tiktoken") == 0) ||
        (l >= 6u && strcmp(path_or_dir + l - 6u, ".model") == 0)) {
        return bpe_load_tiktoken(tok, path_or_dir, NULL, NULL, 0u);
    }
    return bpe_load_json(tok, path_or_dir);
}

void bpe_free(bpe_tokenizer_t *tok) {
    if (!tok) return;
    free(tok->id_to_str);
    free(tok->id_to_raw);
    free(tok->str_to_id);
    free(tok->special_tokens);
    if (tok->mmap_base != NULL) {
        munmap(tok->mmap_base, tok->mmap_size);
    } else {
        free(tok->id_to_len);
        free(tok->id_to_raw_len);
        free(tok->str_arena);
        free(tok->raw_arena);
        free(tok->merge_table);
        free(tok->special_sorted_idx);
        free(tok->byte_pair_tok);
        free(tok->byte_pair_rank);
    }
    memset(tok, 0, sizeof(*tok));
}

/* =========================================================================
 * O(L log L) Zero-Malloc Floyd-Heapify + 64-Bit-Key Min-Heap BPE Merger,
 * O(1) 65K 2-Byte Pair Table, 8K Word Memo Cache, & SIMD memchr Special Scan
 * ========================================================================= */
typedef struct {
    uint64_t key;       /* (rank << 32) | left -> single-instruction tie-breaking! */
    uint32_t right;
    uint32_t merged_id;
    uint32_t left_gen;
    uint32_t right_gen;
} bpe_heap_item_t;

static inline void heap_sift_down(bpe_heap_item_t *h, size_t n, size_t i) {
    bpe_heap_item_t item = h[i];
    uint64_t ikey = item.key;
    for (;;) {
        size_t l = (i << 1) + 1u;
        if (l >= n) break;
        size_t r = l + 1u;
        size_t c = (r < n && h[r].key < h[l].key) ? r : l;
        if (h[c].key >= ikey) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = item;
}

static inline void heap_push(bpe_heap_item_t *h, size_t *sz, bpe_heap_item_t item) {
    size_t i = (*sz)++;
    uint64_t ikey = item.key;
    while (i > 0u) {
        size_t p = (i - 1u) >> 1;
        if (ikey >= h[p].key) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

static inline bpe_heap_item_t heap_pop(bpe_heap_item_t *h, size_t *sz) {
    bpe_heap_item_t top = h[0];
    size_t n = --(*sz);
    if (n > 0u) {
        h[0] = h[n];
        heap_sift_down(h, n, 0u);
    }
    return top;
}

static _Thread_local int32_t         g_tl_prev[4096];
static _Thread_local int32_t         g_tl_next[4096];
static _Thread_local uint32_t        g_tl_gen[4096];
static _Thread_local bpe_heap_item_t g_tl_heap[12288];

static size_t bpe_merge_heap(const bpe_tokenizer_t *tok, const uint8_t *raw_seg, uint32_t *syms, size_t n) {
    int32_t  *prev = (n <= 4096u) ? g_tl_prev : (int32_t  *)malloc(n * sizeof(int32_t));
    int32_t  *next = (n <= 4096u) ? g_tl_next : (int32_t  *)malloc(n * sizeof(int32_t));
    uint32_t *gen  = (n <= 4096u) ? g_tl_gen  : (uint32_t *)malloc(n * sizeof(uint32_t));
    size_t    hcap = n * 3u;
    bpe_heap_item_t *heap = (hcap <= 12288u) ? g_tl_heap : (bpe_heap_item_t *)malloc(hcap * sizeof(bpe_heap_item_t));
    if (!prev || !next || !gen || !heap) {
        if (prev != g_tl_prev) free(prev);
        if (next != g_tl_next) free(next);
        if (gen  != g_tl_gen)  free(gen);
        if (heap != g_tl_heap) free(heap);
        return n;
    }

    for (size_t i = 0; i < n; ++i) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1u < n) ? (int32_t)(i + 1u) : -1;
        gen[i]  = 1u;
    }

    /* Collect initial mergeable adjacent pairs via O(1) 65K byte_pair_rank table (0 hash probes!), then O(n) Floyd heapify! */
    size_t hsz = 0u;
    if (raw_seg && tok->byte_pair_rank && tok->byte_pair_tok) {
        const uint32_t *bpr = tok->byte_pair_rank;
        const uint32_t *bpt = tok->byte_pair_tok;
        for (size_t i = 0; i + 1u < n; ++i) {
            uint32_t idx2 = ((uint32_t)raw_seg[i] << 8) | (uint32_t)raw_seg[i + 1u];
            uint32_t rnk = bpr[idx2];
            if (rnk != UINT32_MAX) {
                heap[hsz].key       = ((uint64_t)rnk << 32) | (uint64_t)i;
                heap[hsz].right     = (uint32_t)(i + 1u);
                heap[hsz].merged_id = bpt[idx2];
                heap[hsz].left_gen  = 1u;
                heap[hsz].right_gen = 1u;
                hsz++;
            }
        }
    } else {
        for (size_t i = 0; i + 1u < n; ++i) {
            const bpe_merge_t *m = merge_lookup(tok, syms[i], syms[i + 1u]);
            if (m) {
                heap[hsz].key       = ((uint64_t)m->rank << 32) | (uint64_t)i;
                heap[hsz].right     = (uint32_t)(i + 1u);
                heap[hsz].merged_id = m->merged_id;
                heap[hsz].left_gen  = 1u;
                heap[hsz].right_gen = 1u;
                hsz++;
            }
        }
    }
    if (hsz > 1u) {
        for (size_t i = hsz >> 1; i > 0u; --i) {
            heap_sift_down(heap, hsz, i - 1u);
        }
    }

    while (hsz > 0u) {
        bpe_heap_item_t it = heap_pop(heap, &hsz);
        uint32_t L = (uint32_t)(it.key & 0xFFFFFFFFu);
        uint32_t R = it.right;
        if (gen[L] != it.left_gen || gen[R] != it.right_gen) continue;

        syms[L] = it.merged_id;
        uint32_t gl = ++gen[L];
        gen[R] = 0u;

        int32_t nr = next[R];
        next[L] = nr;
        if (nr >= 0) prev[nr] = (int32_t)L;

        int32_t pl = prev[L];
        if (pl >= 0) {
            const bpe_merge_t *ml = merge_lookup(tok, syms[pl], syms[L]);
            if (ml) {
                if (hsz >= hcap) {
                    size_t ncap = hcap * 2u;
                    bpe_heap_item_t *nh = (heap == g_tl_heap)
                        ? (bpe_heap_item_t *)malloc(ncap * sizeof(bpe_heap_item_t))
                        : (bpe_heap_item_t *)realloc(heap, ncap * sizeof(bpe_heap_item_t));
                    if (nh) {
                        if (heap == g_tl_heap) memcpy(nh, g_tl_heap, hsz * sizeof(bpe_heap_item_t));
                        heap = nh;
                        hcap = ncap;
                    }
                }
                if (hsz < hcap) {
                    bpe_heap_item_t nl = {
                        ((uint64_t)ml->rank << 32) | (uint64_t)(uint32_t)pl,
                        L, ml->merged_id, gen[pl], gl
                    };
                    heap_push(heap, &hsz, nl);
                }
            }
        }
        if (nr >= 0) {
            const bpe_merge_t *mr = merge_lookup(tok, syms[L], syms[nr]);
            if (mr) {
                if (hsz >= hcap) {
                    size_t ncap = hcap * 2u;
                    bpe_heap_item_t *nh = (heap == g_tl_heap)
                        ? (bpe_heap_item_t *)malloc(ncap * sizeof(bpe_heap_item_t))
                        : (bpe_heap_item_t *)realloc(heap, ncap * sizeof(bpe_heap_item_t));
                    if (nh) {
                        if (heap == g_tl_heap) memcpy(nh, g_tl_heap, hsz * sizeof(bpe_heap_item_t));
                        heap = nh;
                        hcap = ncap;
                    }
                }
                if (hsz < hcap) {
                    bpe_heap_item_t nr_it = {
                        ((uint64_t)mr->rank << 32) | (uint64_t)L,
                        (uint32_t)nr, mr->merged_id, gl, gen[nr]
                    };
                    heap_push(heap, &hsz, nr_it);
                }
            }
        }
    }

    size_t out_n = 0u;
    for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
        syms[out_n++] = syms[cur];
    }

    if (prev != g_tl_prev) free(prev);
    if (next != g_tl_next) free(next);
    if (gen  != g_tl_gen)  free(gen);
    if (heap != g_tl_heap) free(heap);
    return out_n;
}

#define BPE_MEMO_SETS  8192u
#define BPE_MEMO_MASK  (BPE_MEMO_SETS - 1u)

typedef struct {
    uint64_t               tok_uid;
    uint8_t                in_len;
    uint8_t                out_len;
    char                   in_bytes[30];
    uint32_t               out_ids[16];
} bpe_word_memo_t;

static _Thread_local bpe_word_memo_t g_word_memo[BPE_MEMO_SETS][2];
static _Thread_local uint8_t         g_word_memo_victim[BPE_MEMO_SETS];
static _Thread_local uint32_t        g_tl_syms[4096];

static inline bool memo_entry_matches(const bpe_word_memo_t *mc, uint64_t uid, const char *seg, size_t len) {
    if (mc->tok_uid != uid || mc->in_len != (uint8_t)len) return false;
    if (len <= 8u) {
        if (len >= 4u) {
            uint32_t a0, b0, a1, b1;
            memcpy(&a0, mc->in_bytes, 4);
            memcpy(&b0, seg, 4);
            memcpy(&a1, mc->in_bytes + len - 4u, 4);
            memcpy(&b1, seg + len - 4u, 4);
            return ((a0 ^ b0) | (a1 ^ b1)) == 0u;
        }
        return (mc->in_bytes[0] == seg[0] && mc->in_bytes[1] == seg[1] && mc->in_bytes[2] == seg[2]);
    } else if (len <= 16u) {
        uint64_t a0, b0, a1, b1;
        memcpy(&a0, mc->in_bytes, 8);
        memcpy(&b0, seg, 8);
        memcpy(&a1, mc->in_bytes + len - 8u, 8);
        memcpy(&b1, seg + len - 8u, 8);
        return ((a0 ^ b0) | (a1 ^ b1)) == 0ull;
    }
    return (memcmp(mc->in_bytes, seg, len) == 0);
}

static inline uint64_t fast_word_hash(const char *s, size_t len) {
    uint64_t h = (uint64_t)len * 0x9E3779B97F4A7C15ull;
    if (len >= 8u) {
        uint64_t w0, w1;
        memcpy(&w0, s, 8);
        memcpy(&w1, s + len - 8u, 8);
        h ^= w0 * 0xBF58476D1CE4E5B9ull;
        h ^= ((w1 << 23) | (w1 >> 41)) * 0x94D049BB133111EBull;
        if (len > 16u) {
            uint64_t wm;
            memcpy(&wm, s + (len >> 1) - 4u, 8);
            h ^= wm * 0xD6E8FEB86659FD93ull;
        }
    } else if (len >= 4u) {
        uint32_t a, b;
        memcpy(&a, s, 4);
        memcpy(&b, s + len - 4u, 4);
        h ^= (((uint64_t)a << 32) | (uint64_t)b) * 0xBF58476D1CE4E5B9ull;
    } else {
        uint64_t v = (uint8_t)s[0];
        if (len >= 2u) v |= (uint64_t)(uint8_t)s[1] << 8;
        if (len == 3u) v |= (uint64_t)(uint8_t)s[2] << 16;
        h ^= v * 0xBF58476D1CE4E5B9ull;
    }
    h ^= h >> 31;
    return h;
}

/*
 * Merges the FULL `len`-byte pre-tokenized chunk first (never truncating raw input bytes
 * before BPE merges!), then copies `min(merged_n, max_out)` tokens and sets `*truncated = true`
 * if `merged_n > max_out` so outer segment iteration halts immediately at the true prefix.
 */
static size_t bpe_encode_chunk_ex(const bpe_tokenizer_t *tok, const char *seg, size_t len,
                                  uint32_t *out_ids, size_t max_out, bool *truncated) {
    if (len == 0u || max_out == 0u) return 0u;
    if (len == 1u) {
        out_ids[0] = tok->byte_tok_id[(uint8_t)seg[0]];
        return 1u;
    }
    if (len == 2u && tok->byte_pair_tok) {
        uint32_t b0 = (uint8_t)seg[0];
        uint32_t b1 = (uint8_t)seg[1];
        uint32_t mp = tok->byte_pair_tok[(b0 << 8) | b1];
        if (mp != UINT32_MAX) {
            out_ids[0] = mp;
            return 1u;
        }
        out_ids[0] = tok->byte_tok_id[b0];
        if (max_out >= 2u) {
            out_ids[1] = tok->byte_tok_id[b1];
            return 2u;
        }
        if (truncated) *truncated = true;
        return 1u;
    }

    bpe_word_memo_t *mc = NULL;
    size_t memo_set = 0u;
    if (len <= 30u) {
        uint64_t h = fast_word_hash(seg, len);
        memo_set = (size_t)(h & BPE_MEMO_MASK);
        bpe_word_memo_t *w0 = &g_word_memo[memo_set][0];
        bpe_word_memo_t *w1 = &g_word_memo[memo_set][1];
        const bpe_word_memo_t *hit = NULL;
        if (memo_entry_matches(w0, tok->instance_uid, seg, len)) {
            hit = w0;
            g_word_memo_victim[memo_set] = 1u;
        } else if (memo_entry_matches(w1, tok->instance_uid, seg, len)) {
            hit = w1;
            g_word_memo_victim[memo_set] = 0u;
        }
        if (hit) {
            size_t cnt = hit->out_len;
            if (cnt == 1u) {
                out_ids[0] = hit->out_ids[0];
                return 1u;
            }
            if (cnt > max_out) {
                cnt = max_out;
                if (truncated) *truncated = true;
            }
            memcpy(out_ids, hit->out_ids, cnt * sizeof(uint32_t));
            return cnt;
        }
        uint8_t vic = (w0->tok_uid != tok->instance_uid) ? 0u
                    : ((w1->tok_uid != tok->instance_uid) ? 1u : (g_word_memo_victim[memo_set] & 1u));
        g_word_memo_victim[memo_set] = (uint8_t)(vic ^ 1u);
        mc = &g_word_memo[memo_set][vic];
    }

    bool direct_out = (max_out >= len);
    uint32_t *syms = direct_out
                         ? out_ids
                         : ((len <= 4096u) ? g_tl_syms : (uint32_t *)malloc(len * sizeof(uint32_t)));
    if (!syms) return 0u;

    if (tok->is_tiktoken) {
        /* Exact tiktoken byte_pair_merge over raw byte spans using rank == token_id */
        size_t stk_parts[257];
        uint32_t stk_ranks[257];
        size_t *parts = (len <= 256u) ? stk_parts : (size_t *)malloc((len + 1u) * sizeof(size_t));
        uint32_t *ranks = (len <= 256u) ? stk_ranks : (uint32_t *)malloc((len + 1u) * sizeof(uint32_t));
        if (!parts || !ranks) {
            if (parts != stk_parts) free(parts);
            if (ranks != stk_ranks) free(ranks);
            if (!direct_out && syms != g_tl_syms) free(syms);
            return 0u;
        }
        size_t np = len + 1u;
        for (size_t i = 0u; i < np; ++i) parts[i] = i;
        for (size_t i = 0u; i + 2u < np; ++i) {
            ranks[i] = bpe_lookup_id(tok, seg + parts[i], parts[i + 2u] - parts[i]);
        }
        ranks[np - 2u] = UINT32_MAX;
        ranks[np - 1u] = UINT32_MAX;

        while (np > 2u) {
            uint32_t best_r = UINT32_MAX;
            size_t best_i = 0u;
            for (size_t i = 0u; i + 2u < np; ++i) {
                if (ranks[i] < best_r) {
                    best_r = ranks[i];
                    best_i = i;
                }
            }
            if (best_r == UINT32_MAX) break;
            /* Remove boundary parts[best_i + 1] */
            for (size_t j = best_i + 1u; j + 1u < np; ++j) {
                parts[j] = parts[j + 1u];
                ranks[j] = ranks[j + 1u];
            }
            np--;
            if (best_i + 2u < np) {
                ranks[best_i] = bpe_lookup_id(tok, seg + parts[best_i], parts[best_i + 2u] - parts[best_i]);
            } else {
                ranks[best_i] = UINT32_MAX;
            }
            if (best_i > 0u && best_i + 1u < np) {
                ranks[best_i - 1u] = bpe_lookup_id(tok, seg + parts[best_i - 1u], parts[best_i + 1u] - parts[best_i - 1u]);
            }
        }
        size_t n = np - 1u;
        for (size_t i = 0u; i < n; ++i) {
            size_t slen = parts[i + 1u] - parts[i];
            uint32_t id = (slen == 1u)
                              ? tok->byte_tok_id[(uint8_t)seg[parts[i]]]
                              : bpe_lookup_id(tok, seg + parts[i], slen);
            syms[i] = (id != UINT32_MAX) ? id : tok->byte_tok_id[(uint8_t)seg[parts[i]]];
        }
        if (parts != stk_parts) free(parts);
        if (ranks != stk_ranks) free(ranks);

        if (mc && n <= 16u && len <= 30u) {
            mc->tok_uid = tok->instance_uid;
            mc->in_len  = (uint8_t)len;
            mc->out_len = (uint8_t)n;
            memcpy(mc->in_bytes, seg, len);
            memcpy(mc->out_ids, syms, n * sizeof(uint32_t));
        }
        size_t emit_n = n;
        if (emit_n > max_out) {
            emit_n = max_out;
            if (truncated) *truncated = true;
        }
        if (!direct_out) {
            memcpy(out_ids, syms, emit_n * sizeof(uint32_t));
            if (syms != g_tl_syms) free(syms);
        }
        return emit_n;
    }

    for (size_t i = 0; i < len; ++i) {
        syms[i] = tok->byte_tok_id[(uint8_t)seg[i]];
    }

    size_t n = len;
    if (n <= 12u) {
        while (n >= 2u) {
            uint32_t best_rank = UINT32_MAX;
            size_t best_pos = 0u;
            uint32_t best_merged = 0u;
            for (size_t i = 0u; i + 1u < n; ++i) {
                const bpe_merge_t *m = merge_lookup(tok, syms[i], syms[i + 1u]);
                if (m && m->rank < best_rank) {
                    best_rank = m->rank;
                    best_pos = i;
                    best_merged = m->merged_id;
                }
            }
            if (best_rank == UINT32_MAX) break;
            syms[best_pos] = best_merged;
            for (size_t j = best_pos + 1u; j + 1u < n; ++j) syms[j] = syms[j + 1u];
            n--;
        }
    } else {
        n = bpe_merge_heap(tok, (const uint8_t *)seg, syms, n);
    }

    if (mc && n <= 16u && len <= 30u) {
        mc->tok_uid = tok->instance_uid;
        mc->in_len  = (uint8_t)len;
        mc->out_len = (uint8_t)n;
        memcpy(mc->in_bytes, seg, len);
        memcpy(mc->out_ids, syms, n * sizeof(uint32_t));
    }

    size_t emit_n = n;
    if (emit_n > max_out) {
        emit_n = max_out;
        if (truncated) *truncated = true;
    }
    if (!direct_out) {
        memcpy(out_ids, syms, emit_n * sizeof(uint32_t));
        if (syms != g_tl_syms) free(syms);
    }
    return emit_n;
}

/*
 * Exact UTF-8 + OpenAI o200k_base pre-tokenizer matching Inkling-2-Mini tokenizer.json:
 *   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *  |\p{N}{1,3}
 *  | ?[^\s\p{L}\p{N}]+[\r\n/]*
 *  |\s*[\r\n]+
 *  |\s+(?!\S)
 *  |\s+
 */
enum {
    BPE_CAT_OTHER = 0,
    BPE_CAT_NL    = 1,
    BPE_CAT_WS    = 2,
    BPE_CAT_NUM   = 3,
    BPE_CAT_LU    = 4,
    BPE_CAT_LL    = 5,
    BPE_CAT_LO    = 6,
    BPE_CAT_MARK  = 7
};

static inline size_t bpe_utf8_next(const char *s, size_t len, size_t pos, uint32_t *cp_out) {
    uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        *cp_out = (uint32_t)b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *cp_out = cp;
                return 2u;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12)
                        | ((uint32_t)(b1 & 0x3Fu) << 6)
                        | (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *cp_out = cp;
                return 3u;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        uint8_t b1 = (uint8_t)s[pos + 1u];
        uint8_t b2 = (uint8_t)s[pos + 2u];
        uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18)
                        | ((uint32_t)(b1 & 0x3Fu) << 12)
                        | ((uint32_t)(b2 & 0x3Fu) << 6)
                        | (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *cp_out = cp;
                return 4u;
            }
        }
    }
    *cp_out = 0xFFFDu;
    return 1u;
}

static inline uint8_t bpe_unicode_cat(uint32_t cp) {
    if (cp < 0x80u) {
        if (cp >= 'a' && cp <= 'z') return BPE_CAT_LL;
        if (cp >= 'A' && cp <= 'Z') return BPE_CAT_LU;
        if (cp >= '0' && cp <= '9') return BPE_CAT_NUM;
        if (cp == '\n' || cp == '\r') return BPE_CAT_NL;
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return BPE_CAT_WS;
        return BPE_CAT_OTHER;
    }
    /* Whitespace (Unicode Zs/Zl/Zp + NEL) */
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
        (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return BPE_CAT_WS;
    }
    /* Combining Marks (\p{M}: Mn/Mc/Me, including emoji variation selectors & keycap) */
    if ((cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
        (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
        cp == 0x3099u || cp == 0x309Au ||
        (cp >= 0xFE00u && cp <= 0xFE0Fu) || (cp >= 0xFE20u && cp <= 0xFE2Fu) ||
        (cp >= 0xE0100u && cp <= 0xE01EFu)) {
        return BPE_CAT_MARK;
    }
    /* Numbers (\p{N}: Nd/Nl/No) */
    if (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
        (cp >= 0x00BCu && cp <= 0x00BEu) ||
        (cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u) ||
        (cp >= 0x0966u && cp <= 0x096Fu) ||
        cp == 0x2070u || (cp >= 0x2074u && cp <= 0x2079u) ||
        (cp >= 0x2080u && cp <= 0x2089u) || (cp >= 0x2150u && cp <= 0x218Bu) ||
        (cp >= 0x2460u && cp <= 0x249Bu) || (cp >= 0x24EAu && cp <= 0x24FFu) ||
        (cp >= 0x3021u && cp <= 0x3029u) || (cp >= 0x3038u && cp <= 0x303Au) ||
        (cp >= 0xFF10u && cp <= 0xFF19u)) {
        return BPE_CAT_NUM;
    }
    /* Latin-1 Supplement letters */
    if (cp <= 0x00FFu) {
        if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu)) return BPE_CAT_LU;
        if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu ||
            (cp >= 0x00DFu && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x00FFu)) return BPE_CAT_LL;
        return BPE_CAT_OTHER;
    }
    /* Latin Extended-A/B */
    if (cp <= 0x024Fu) {
        if (cp <= 0x017Eu) {
            if (cp == 0x0138u || cp == 0x0149u || cp == 0x017Fu) return BPE_CAT_LL;
            if (cp == 0x0178u) return BPE_CAT_LU;
            if (cp <= 0x0137u || (cp >= 0x014Au && cp <= 0x0177u)) return (cp & 1u) ? BPE_CAT_LL : BPE_CAT_LU;
            return (cp & 1u) ? BPE_CAT_LU : BPE_CAT_LL;
        }
        return BPE_CAT_LO;
    }
    /* Greek & Cyrillic */
    if (cp >= 0x0370u && cp <= 0x052Fu) {
        if ((cp >= 0x0391u && cp <= 0x03ABu && cp != 0x03A2u) ||
            (cp >= 0x0400u && cp <= 0x042Fu)) return BPE_CAT_LU;
        if ((cp >= 0x03B1u && cp <= 0x03CEu) ||
            (cp >= 0x0430u && cp <= 0x045Fu)) return BPE_CAT_LL;
        if (cp >= 0x0370u && cp <= 0x03FFu && cp != 0x037Eu && cp != 0x0387u) return BPE_CAT_LO;
        if (cp >= 0x0460u && cp <= 0x052Fu) return (cp & 1u) ? BPE_CAT_LL : BPE_CAT_LU;
        return BPE_CAT_OTHER;
    }
    /* CJK Unified Ideographs, Ext A..G, Compatibility, Kana, Hangul, Bopomofo */
    if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x323AFu) ||
        (cp >= 0x3041u && cp <= 0x3096u) || (cp >= 0x309Du && cp <= 0x309Fu) ||
        (cp >= 0x30A1u && cp <= 0x30FAu) || (cp >= 0x30FCu && cp <= 0x30FFu) ||
        (cp >= 0x3105u && cp <= 0x312Fu) || (cp >= 0x3131u && cp <= 0x318Eu) ||
        (cp >= 0x31A0u && cp <= 0x31BFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
        (cp >= 0x1100u && cp <= 0x11FFu) || (cp >= 0xAC00u && cp <= 0xD7A3u) ||
        cp == 0x3005u || (cp >= 0x3031u && cp <= 0x3035u) ||
        cp == 0x303Bu || cp == 0x303Cu ||
        (cp >= 0xFF66u && cp <= 0xFF9Fu)) {
        return BPE_CAT_LO;
    }
    /* Fullwidth ASCII Latin letters */
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return BPE_CAT_LU;
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return BPE_CAT_LL;
    /* Other alphabetic scripts (Armenian, Hebrew, Arabic, Devanagari, Thai, Georgian, etc.) */
    if ((cp >= 0x0531u && cp <= 0x0556u) || (cp >= 0x10A0u && cp <= 0x10C5u)) return BPE_CAT_LU;
    if ((cp >= 0x0561u && cp <= 0x0587u)) return BPE_CAT_LL;
    if ((cp >= 0x05D0u && cp <= 0x05EAu) || (cp >= 0x0620u && cp <= 0x064Au) ||
        (cp >= 0x066Eu && cp <= 0x06D3u) || (cp >= 0x0904u && cp <= 0x0939u) ||
        (cp >= 0x0958u && cp <= 0x0961u) || (cp >= 0x0E01u && cp <= 0x0E30u) ||
        (cp >= 0x0E40u && cp <= 0x0E46u) || (cp >= 0x10D0u && cp <= 0x10FAu) ||
        (cp >= 0x1E00u && cp <= 0x1EFFu)) {
        return BPE_CAT_LO;
    }
    return BPE_CAT_OTHER;
}

static inline bool bpe_cat_is_letter(uint8_t c) {
    return c == BPE_CAT_LU || c == BPE_CAT_LL || c == BPE_CAT_LO;
}
static inline bool bpe_cat_is_prefix_ok(uint8_t c) {
    return c != BPE_CAT_NL && !bpe_cat_is_letter(c) && c != BPE_CAT_NUM;
}
static inline bool bpe_cat_is_U(uint8_t c) {
    return c == BPE_CAT_LU || c == BPE_CAT_LO || c == BPE_CAT_MARK;
}
static inline bool bpe_cat_is_L(uint8_t c) {
    return c == BPE_CAT_LL || c == BPE_CAT_LO || c == BPE_CAT_MARK;
}
static inline bool bpe_cat_is_space(uint8_t c) {
    return c == BPE_CAT_NL || c == BPE_CAT_WS;
}
static inline bool bpe_cat_is_non_ws_ln(uint8_t c) {
    return !bpe_cat_is_space(c) && !bpe_cat_is_letter(c) && c != BPE_CAT_NUM;
}

static inline size_t bpe_match_contraction(const char *s, size_t len, size_t pos) {
    if (pos + 1u >= len || s[pos] != '\'') return pos;
    uint8_t c1 = (uint8_t)s[pos + 1u] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2u;
    if (pos + 2u < len) {
        uint8_t c2 = (uint8_t)s[pos + 2u] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return pos + 3u;
        }
    }
    return pos;
}

static size_t bpe_match_alt1_body(const char *s, size_t len, size_t p) {
    size_t q = p;
    size_t last_l_end = 0u;
    while (q < len) {
        uint32_t cp;
        size_t cl = bpe_utf8_next(s, len, q, &cp);
        uint8_t cat = bpe_unicode_cat(cp);
        if (!bpe_cat_is_U(cat)) break;
        q += cl;
        if (bpe_cat_is_L(cat)) last_l_end = q;
    }
    size_t r = q;
    while (r < len) {
        uint32_t cp;
        size_t cl = bpe_utf8_next(s, len, r, &cp);
        uint8_t cat = bpe_unicode_cat(cp);
        if (!bpe_cat_is_L(cat)) break;
        r += cl;
    }
    size_t end = (r > q) ? r : last_l_end;
    if (end <= p) return 0u;
    return bpe_match_contraction(s, len, end);
}

static size_t bpe_match_alt2_body(const char *s, size_t len, size_t p) {
    size_t q = p;
    while (q < len) {
        uint32_t cp;
        size_t cl = bpe_utf8_next(s, len, q, &cp);
        uint8_t cat = bpe_unicode_cat(cp);
        if (!bpe_cat_is_U(cat)) break;
        q += cl;
    }
    if (q == p) return 0u;
    size_t r = q;
    while (r < len) {
        uint32_t cp;
        size_t cl = bpe_utf8_next(s, len, r, &cp);
        uint8_t cat = bpe_unicode_cat(cp);
        if (!bpe_cat_is_L(cat)) break;
        r += cl;
    }
    return bpe_match_contraction(s, len, r);
}

static size_t bpe_next_pretoken_o200k(const char *s, size_t len, size_t i) {
    uint32_t cp0 = 0u;
    size_t cl0 = bpe_utf8_next(s, len, i, &cp0);
    uint8_t cat0 = bpe_unicode_cat(cp0);

    /* Alt 1: [^\r\n\p{L}\p{N}]? U* L+ contraction? */
    if (bpe_cat_is_prefix_ok(cat0) && i + cl0 < len) {
        size_t end = bpe_match_alt1_body(s, len, i + cl0);
        if (end > 0u) return end;
    }
    if (bpe_cat_is_U(cat0) || bpe_cat_is_L(cat0)) {
        size_t end = bpe_match_alt1_body(s, len, i);
        if (end > 0u) return end;
    }

    /* Alt 2: [^\r\n\p{L}\p{N}]? U+ L* contraction? */
    if (bpe_cat_is_prefix_ok(cat0) && i + cl0 < len) {
        size_t end = bpe_match_alt2_body(s, len, i + cl0);
        if (end > 0u) return end;
    }
    if (bpe_cat_is_U(cat0)) {
        size_t end = bpe_match_alt2_body(s, len, i);
        if (end > 0u) return end;
    }

    /* Alt 3: \p{N}{1,3} */
    if (cat0 == BPE_CAT_NUM) {
        size_t p = i + cl0;
        for (int cnt = 1; cnt < 3 && p < len; ++cnt) {
            uint32_t cp;
            size_t cl = bpe_utf8_next(s, len, p, &cp);
            if (bpe_unicode_cat(cp) != BPE_CAT_NUM) break;
            p += cl;
        }
        return p;
    }

    /* Alt 4: ' '?[^\s\p{L}\p{N}]+[\r\n/]* */
    {
        size_t p = i;
        bool ok = false;
        if (cp0 == ' ' && i + 1u < len) {
            uint32_t cp1;
            size_t cl1 = bpe_utf8_next(s, len, i + 1u, &cp1);
            if (bpe_cat_is_non_ws_ln(bpe_unicode_cat(cp1))) {
                p = i + 1u + cl1;
                ok = true;
            }
        } else if (bpe_cat_is_non_ws_ln(cat0)) {
            p = i + cl0;
            ok = true;
        }
        if (ok) {
            while (p < len) {
                uint32_t cp;
                size_t cl = bpe_utf8_next(s, len, p, &cp);
                if (!bpe_cat_is_non_ws_ln(bpe_unicode_cat(cp))) break;
                p += cl;
            }
            while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) {
                p++;
            }
            return p;
        }
    }

    /* Alt 5: \s*[\r\n]+ | Alt 6: \s+(?!\S) | Alt 7: \s+ */
    if (bpe_cat_is_space(cat0)) {
        size_t p = i;
        size_t last_nl_end = 0u;
        size_t prev_ws_start = i;
        while (p < len) {
            uint32_t cp;
            size_t cl = bpe_utf8_next(s, len, p, &cp);
            uint8_t cat = bpe_unicode_cat(cp);
            if (!bpe_cat_is_space(cat)) break;
            prev_ws_start = p;
            p += cl;
            if (cat == BPE_CAT_NL) last_nl_end = p;
        }
        if (last_nl_end > i) return last_nl_end;              /* Alt 5 */
        if (p == len) return p;                               /* Alt 6 at EOF */
        if (prev_ws_start > i) return prev_ws_start;          /* Alt 6 before \S */
        return p;                                             /* Alt 7 single \s before \S */
    }

    return i + cl0;
}

static size_t bpe_encode_segment(const bpe_tokenizer_t *tok, const char *seg, size_t len,
                                 uint32_t *out_ids, size_t max_out) {
    bool truncated = false;
    if (!tok->byte_level) {
        return bpe_encode_chunk_ex(tok, seg, len, out_ids, max_out, &truncated);
    }
    const uint32_t *b1_tab = tok->byte_tok_id;
    const uint32_t *b2_tab = tok->byte_pair_tok;
    size_t total = 0, i = 0;
    while (i < len && total < max_out && !truncated) {
        size_t start = i;
        i = bpe_next_pretoken_o200k(seg, len, i);
        if (i <= start) i = start + 1u;
        size_t clen = i - start;
        if (clen == 1u) {
            out_ids[total++] = b1_tab[(uint8_t)seg[start]];
        } else if (clen == 2u && b2_tab) {
            uint32_t b0 = (uint8_t)seg[start];
            uint32_t b1 = (uint8_t)seg[start + 1u];
            uint32_t mp = b2_tab[(b0 << 8) | b1];
            if (mp != UINT32_MAX) {
                out_ids[total++] = mp;
            } else {
                out_ids[total++] = b1_tab[b0];
                if (total < max_out) out_ids[total++] = b1_tab[b1];
                else break;
            }
        } else {
            total += bpe_encode_chunk_ex(tok, seg + start, clen, out_ids + total, max_out - total, &truncated);
        }
    }
    return total;
}

int bpe_encode(const bpe_tokenizer_t *tok, const char *text, uint32_t *out_ids, size_t max_out) {
    init_byte_level_tables();
    size_t len = strlen(text);
    if (len == 0 || max_out == 0) return 0;

    if (tok->num_special == 0u || !tok->special_sorted_idx) {
        return (int)bpe_encode_segment(tok, text, len, out_ids, max_out);
    }

    size_t total = 0;
    size_t seg_start = 0;
    size_t pos = 0;
    const uint8_t *fmask = tok->special_first_mask;
    const int single_ch  = tok->special_single_ch;

    while (pos < len && total < max_out) {
        if (single_ch >= 0) {
            const char *hit = (const char *)memchr(text + pos, single_ch, len - pos);
            if (!hit) {
                pos = len;
                break;
            }
            pos = (size_t)(hit - text);
        } else if (!fmask[(uint8_t)text[pos]]) {
            pos++;
            continue;
        }

        uint8_t c0 = (uint8_t)text[pos];
        size_t best_slen = 0;
        uint32_t best_sid = UINT32_MAX;
        uint32_t lo = tok->special_bucket_off[c0];
        uint32_t hi = tok->special_bucket_off[(size_t)c0 + 1u];
        for (uint32_t bi = lo; bi < hi; ++bi) {
            const bpe_vocab_entry_t *sp = &tok->special_tokens[tok->special_sorted_idx[bi]];
            size_t slen = sp->len;
            if (pos + slen <= len && memcmp(text + pos, sp->text, slen) == 0) {
                best_slen = slen;
                best_sid  = sp->id;
                break;
            }
        }
        if (best_slen > 0u) {
            if (pos > seg_start) {
                total += bpe_encode_segment(tok, text + seg_start, pos - seg_start,
                                            out_ids + total, max_out - total);
            }
            if (total < max_out) {
                out_ids[total++] = best_sid;
            }
            pos += best_slen;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (seg_start < len && total < max_out) {
        total += bpe_encode_segment(tok, text + seg_start, len - seg_start,
                                    out_ids + total, max_out - total);
    }
    return (int)total;
}

size_t bpe_decode_token(const bpe_tokenizer_t *tok, uint32_t id, char *out_buf, size_t out_cap) {
    if (id >= tok->vocab_size || out_cap == 0u) return 0u;
    if (tok->id_to_raw && tok->id_to_raw[id]) {
        size_t rlen = tok->id_to_raw_len[id];
        if (rlen >= out_cap) rlen = out_cap - 1u;
        memcpy(out_buf, tok->id_to_raw[id], rlen);
        out_buf[rlen] = '\0';
        return rlen;
    }
    init_byte_level_tables();
    if (!tok->id_to_str || !tok->id_to_str[id]) return 0u;
    return decode_bytelevel_piece(tok->id_to_str[id], tok->id_to_len[id], out_buf, out_cap);
}

size_t bpe_decode_batch(const bpe_tokenizer_t *tok, const uint32_t *ids,
                        size_t n_ids, char *out_buf, size_t out_cap) {
    if (!tok || !ids || !out_buf || out_cap == 0u) return 0u;
    if (n_ids == 0u) {
        out_buf[0] = '\0';
        return 0u;
    }
    if (!tok->id_to_raw || !tok->id_to_raw_len) {
        size_t pos = 0u;
        for (size_t i = 0; i < n_ids && pos + 1u < out_cap; ++i) {
            pos += bpe_decode_token(tok, ids[i], out_buf + pos, out_cap - pos);
        }
        out_buf[pos] = '\0';
        return pos;
    }

    char * const *raw_ptrs = tok->id_to_raw;
    const uint16_t *raw_lens = tok->id_to_raw_len;
    const uint32_t v_sz = tok->vocab_size;
    size_t pos = 0u;
    size_t i = 0u;

    /* 4-way unrolled 16-byte register-move fast path (>99% of BPE tokens are <= 16 bytes;
     * both raw_arena and str_arena reserve +64B trailing padding, and out_cap margin >= 80B
     * guarantees overlapping 16B stores never exceed out_buf[0..out_cap-1]). */
    while (i + 4u <= n_ids && pos + 80u <= out_cap) {
        uint32_t id0 = ids[i], id1 = ids[i + 1u], id2 = ids[i + 2u], id3 = ids[i + 3u];
        if ((id0 >= v_sz) | (id1 >= v_sz) | (id2 >= v_sz) | (id3 >= v_sz)) break;
        uint16_t l0 = raw_lens[id0], l1 = raw_lens[id1], l2 = raw_lens[id2], l3 = raw_lens[id3];
        const char *p0 = raw_ptrs[id0], *p1 = raw_ptrs[id1], *p2 = raw_ptrs[id2], *p3 = raw_ptrs[id3];
        if (((l0 | l1 | l2 | l3) > 16u) || !p0 || !p1 || !p2 || !p3) {
            if (!p0) {
                pos += bpe_decode_token(tok, id0, out_buf + pos, out_cap - pos);
                i++;
                continue;
            }
            if (pos + (size_t)l0 < out_cap) {
                memcpy(out_buf + pos, p0, l0);
                pos += l0;
                i++;
                continue;
            }
            break;
        }
        uint64_t a, b;
        memcpy(&a, p0, 8); memcpy(&b, p0 + 8, 8);
        memcpy(out_buf + pos, &a, 8); memcpy(out_buf + pos + 8, &b, 8);
        pos += l0;

        memcpy(&a, p1, 8); memcpy(&b, p1 + 8, 8);
        memcpy(out_buf + pos, &a, 8); memcpy(out_buf + pos + 8, &b, 8);
        pos += l1;

        memcpy(&a, p2, 8); memcpy(&b, p2 + 8, 8);
        memcpy(out_buf + pos, &a, 8); memcpy(out_buf + pos + 8, &b, 8);
        pos += l2;

        memcpy(&a, p3, 8); memcpy(&b, p3 + 8, 8);
        memcpy(out_buf + pos, &a, 8); memcpy(out_buf + pos + 8, &b, 8);
        pos += l3;

        i += 4u;
    }

    /* Exact bounds-checked tail (falls back to bpe_decode_token if id_to_raw[id] was not pre-cached) */
    for (; i < n_ids && pos + 1u < out_cap; ++i) {
        uint32_t id = ids[i];
        if (id >= v_sz) continue;
        const char *p = raw_ptrs[id];
        if (!p) {
            pos += bpe_decode_token(tok, id, out_buf + pos, out_cap - pos);
            continue;
        }
        size_t rlen = raw_lens[id];
        if (rlen >= out_cap - pos) rlen = (out_cap - pos) - 1u;
        memcpy(out_buf + pos, p, rlen);
        pos += rlen;
    }
    out_buf[pos] = '\0';
    return pos;
}
