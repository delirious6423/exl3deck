/*
 * bpe_tokenizer.c — Zero-dependency C11 Hugging Face tokenizer.json BPE codec
 * Supports both legacy string merges ("a b") and modern pair merges (["a", "b"]),
 * added_tokens, UTF-16 surrogate escapes, and GPT-2 ByteLevel BPE mapping.
 */

#define _POSIX_C_SOURCE 200809L
#include "bpe_tokenizer.h"

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t hash_pair(uint32_t a, uint32_t b) {
    uint64_t k = ((uint64_t)a << 32) | (uint64_t)b;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return k;
}

/* GPT-2 ByteLevel BPE tables: byte (0..255) <-> Unicode codepoint */
static uint32_t g_byte_to_cp[256];
static int16_t  g_cp_to_byte[512];
static bool     g_byte_tables_init = false;

static void init_byte_level_tables(void) {
    if (g_byte_tables_init) return;
    for (int i = 0; i < 512; ++i) g_cp_to_byte[i] = -1;

    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    uint32_t extra = 256u;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        g_byte_to_cp[b] = cp;
        if (cp < 512u) g_cp_to_byte[cp] = (int16_t)b;
    }
    g_byte_tables_init = true;
}

static size_t encode_utf8_cp(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

static int vocab_insert(bpe_tokenizer_t *tok, const char *s, size_t len, uint32_t id) {
    if (id >= (1u << 24)) return -EINVAL; /* guard against malicious id >= 2^31 */
    if (id >= tok->vocab_size) {
        uint32_t new_sz = tok->vocab_size ? tok->vocab_size : 4096u;
        while (new_sz <= id) new_sz *= 2u;
        char **grown = (char **)realloc(tok->id_to_str, (size_t)new_sz * sizeof(char *));
        if (!grown) return -ENOMEM;
        memset(grown + tok->vocab_size, 0, (size_t)(new_sz - tok->vocab_size) * sizeof(char *));
        tok->id_to_str = grown;
        tok->vocab_size = new_sz;
    }

    char *copy = (char *)malloc(len + 1u);
    if (!copy) return -ENOMEM;
    memcpy(copy, s, len);
    copy[len] = '\0';
    if (tok->id_to_str[id]) free(tok->id_to_str[id]);
    tok->id_to_str[id] = copy;

    size_t mask = tok->hash_cap - 1u;
    size_t slot = (size_t)(fnv1a_bytes(s, len) & mask);
    for (size_t probes = 0; probes < tok->hash_cap; ++probes) {
        if (tok->str_to_id[slot].text == NULL) {
            tok->str_to_id[slot].text = copy;
            tok->str_to_id[slot].id = id;
            return 0;
        }
        if (strcmp(tok->str_to_id[slot].text, copy) == 0) {
            tok->str_to_id[slot].text = copy;
            tok->str_to_id[slot].id = id;
            return 0;
        }
        slot = (slot + 1u) & mask;
    }
    return -ENOSPC;
}

uint32_t bpe_lookup_id(const bpe_tokenizer_t *tok, const char *s, size_t len) {
    if (!tok->str_to_id || tok->hash_cap == 0) return UINT32_MAX;
    size_t mask = tok->hash_cap - 1u;
    size_t slot = (size_t)(fnv1a_bytes(s, len) & mask);
    for (size_t probes = 0; probes < tok->hash_cap && tok->str_to_id[slot].text != NULL; ++probes) {
        const char *t = tok->str_to_id[slot].text;
        if (strlen(t) == len && memcmp(t, s, len) == 0) {
            return tok->str_to_id[slot].id;
        }
        slot = (slot + 1u) & mask;
    }
    return UINT32_MAX;
}

static void merge_insert(bpe_tokenizer_t *tok, uint32_t a, uint32_t b, uint32_t merged, uint32_t rank) {
    size_t mask = tok->merge_cap - 1u;
    size_t slot = (size_t)(hash_pair(a, b) & mask);
    for (size_t probes = 0; probes < tok->merge_cap; ++probes) {
        if (tok->merge_table[slot].rank == UINT32_MAX) {
            tok->merge_table[slot].a = a;
            tok->merge_table[slot].b = b;
            tok->merge_table[slot].merged_id = merged;
            tok->merge_table[slot].rank = rank;
            tok->num_merges++;
            return;
        }
        if (tok->merge_table[slot].a == a && tok->merge_table[slot].b == b) return;
        slot = (slot + 1u) & mask;
    }
}

static const bpe_merge_t *merge_lookup(const bpe_tokenizer_t *tok, uint32_t a, uint32_t b) {
    if (!tok->merge_table || tok->merge_cap == 0) return NULL;
    size_t mask = tok->merge_cap - 1u;
    size_t slot = (size_t)(hash_pair(a, b) & mask);
    for (size_t probes = 0; probes < tok->merge_cap && tok->merge_table[slot].rank != UINT32_MAX; ++probes) {
        if (tok->merge_table[slot].a == a && tok->merge_table[slot].b == b) {
            return &tok->merge_table[slot];
        }
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

/* JSON string unescaper (\n, \t, \r, \b, \f, \", \\, \/, \uXXXX including surrogates) */
static int parse_json_str(const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
    const char *p = *pp;
    while (p < end && isspace((unsigned char)*p)) p++;
    if (p >= end || *p != '"') return -1;
    p++;
    size_t n = 0;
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
                char hex[5] = { p[0], p[1], p[2], p[3], '\0' };
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                    char hex2[5] = { p[2], p[3], p[4], p[5], '\0' };
                    uint32_t low = (uint32_t)strtoul(hex2, NULL, 16);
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

static void parse_added_tokens(bpe_tokenizer_t *tok, const char *buf, const char *end) {
    const char *ap = strstr(buf, "\"added_tokens\"");
    if (!ap) return;
    ap = strchr(ap + 14, '[');
    if (!ap) return;
    ap++;

    char key[128], content[1024];
    size_t klen = 0, clen = 0;

    while (ap < end) {
        while (ap < end && (isspace((unsigned char)*ap) || *ap == ',')) ap++;
        if (ap >= end || *ap == ']') break;
        if (*ap != '{') break;
        ap++;

        bool has_id = false, has_content = false;
        uint32_t id = 0;
        clen = 0;
        content[0] = '\0';

        while (ap < end) {
            while (ap < end && (isspace((unsigned char)*ap) || *ap == ',')) ap++;
            if (ap >= end || *ap == '}') { if (ap < end) ap++; break; }
            if (parse_json_str(&ap, end, key, sizeof(key), &klen) != 0) return;
            while (ap < end && (isspace((unsigned char)*ap) || *ap == ':')) ap++;
            if (ap >= end) return;

            if (strcmp(key, "id") == 0 && isdigit((unsigned char)*ap)) {
                id = (uint32_t)strtoul(ap, (char **)&ap, 10);
                has_id = true;
            } else if (strcmp(key, "content") == 0 && *ap == '"') {
                if (parse_json_str(&ap, end, content, sizeof(content), &clen) != 0) return;
                has_content = true;
            } else if (*ap == '"') {
                char skip[256]; size_t slen = 0;
                if (parse_json_str(&ap, end, skip, sizeof(skip), &slen) != 0) return;
            } else {
                while (ap < end && *ap != ',' && *ap != '}') ap++;
            }
        }
        if (has_id && has_content && clen > 0) {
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
                    tok->special_tokens[tok->num_special].id = id;
                    tok->num_special++;
                }
            }
        }
    }
}

int bpe_load_json(bpe_tokenizer_t *tok, const char *path) {
    init_byte_level_tables();
    memset(tok, 0, sizeof(*tok));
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

    /* Allocate generous open-addressing hash tables (supports up to 524K vocab/merges) */
    tok->hash_cap = 1u << 20;  /* 1,048,576 slots */
    tok->merge_cap = 1u << 20;
    tok->str_to_id = (bpe_vocab_entry_t *)calloc(tok->hash_cap, sizeof(bpe_vocab_entry_t));
    tok->merge_table = (bpe_merge_t *)malloc(tok->merge_cap * sizeof(bpe_merge_t));
    if (!tok->str_to_id || !tok->merge_table) {
        free(buf); bpe_free(tok); return -ENOMEM;
    }
    for (size_t i = 0; i < tok->merge_cap; ++i) tok->merge_table[i].rank = UINT32_MAX;

    const char *end = buf + sz;
    char tmp[1024];
    char tmp2[1024];
    size_t tlen = 0, tlen2 = 0;

    /* 1. Locate "model" -> "vocab": { ... } */
    const char *model_p = strstr(buf, "\"model\"");
    const char *vp = strstr(model_p ? model_p : buf, "\"vocab\"");
    if (vp) {
        vp = strchr(vp + 7, '{');
        if (vp) {
            vp++;
            while (vp < end) {
                while (vp < end && (isspace((unsigned char)*vp) || *vp == ',')) vp++;
                if (vp >= end || *vp == '}') break;
                if (parse_json_str(&vp, end, tmp, sizeof(tmp), &tlen) != 0) break;
                while (vp < end && (isspace((unsigned char)*vp) || *vp == ':')) vp++;
                if (vp >= end || !isdigit((unsigned char)*vp)) break;
                uint32_t id = (uint32_t)strtoul(vp, (char **)&vp, 10);
                if (vocab_insert(tok, tmp, tlen, id) != 0) {
                    free(buf); bpe_free(tok); return -ENOMEM;
                }
            }
        }
    }

    /* 1b. Parse "added_tokens" so special tokens are also in vocab */
    parse_added_tokens(tok, buf, end);

    /* 2. Locate "merges": [ "a b", ... ] OR [ ["a", "b"], ... ] */
    const char *mp = strstr(vp ? vp : buf, "\"merges\"");
    if (!mp) mp = strstr(buf, "\"merges\"");
    if (mp) {
        mp = strchr(mp + 8, '[');
        if (mp) {
            mp++;
            uint32_t rank = 0;
            while (mp < end) {
                while (mp < end && (isspace((unsigned char)*mp) || *mp == ',')) mp++;
                if (mp >= end || *mp == ']') break;

                const char *a_str = NULL, *b_str = NULL;
                size_t la = 0, lb = 0;

                if (*mp == '[') {
                    /* Modern HF tokenizers format: ["a", "b"] */
                    mp++;
                    if (parse_json_str(&mp, end, tmp, sizeof(tmp), &tlen) != 0) break;
                    while (mp < end && (isspace((unsigned char)*mp) || *mp == ',')) mp++;
                    if (parse_json_str(&mp, end, tmp2, sizeof(tmp2), &tlen2) != 0) break;
                    while (mp < end && isspace((unsigned char)*mp)) mp++;
                    if (mp < end && *mp == ']') mp++;
                    a_str = tmp;  la = tlen;
                    b_str = tmp2; lb = tlen2;
                } else {
                    /* Legacy format: "a b" */
                    if (parse_json_str(&mp, end, tmp, sizeof(tmp), &tlen) != 0) break;
                    char *sp = strchr(tmp, ' ');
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
                    char merged_str[2048];
                    if (la + lb < sizeof(merged_str)) {
                        memcpy(merged_str, a_str, la);
                        memcpy(merged_str + la, b_str, lb);
                        uint32_t id_m = bpe_lookup_id(tok, merged_str, la + lb);
                        if (id_a != UINT32_MAX && id_b != UINT32_MAX && id_m != UINT32_MAX) {
                            merge_insert(tok, id_a, id_b, id_m, rank);
                        }
                    }
                }
                rank++;
            }
        }
    }

    /* Detect GPT-2 ByteLevel BPE (space encoded as Ġ = U+0120 = 0xC4 0xA0) */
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

    free(buf);
    return (tok->vocab_size > 0) ? 0 : -EINVAL;
}

void bpe_free(bpe_tokenizer_t *tok) {
    if (tok->id_to_str) {
        for (uint32_t i = 0; i < tok->vocab_size; ++i) {
            free(tok->id_to_str[i]);
        }
        free(tok->id_to_str);
    }
    free(tok->str_to_id);
    free(tok->merge_table);
    free(tok->special_tokens);
    memset(tok, 0, sizeof(*tok));
}

static size_t bpe_encode_chunk(const bpe_tokenizer_t *tok, const char *seg, size_t len,
                               uint32_t *out_ids, size_t max_out) {
    size_t n = 0;
    for (size_t i = 0; i < len && n < max_out; ++i) {
        uint32_t id = UINT32_MAX;
        if (tok->byte_level) {
            char u8[4];
            size_t ulen = encode_utf8_cp(g_byte_to_cp[(uint8_t)seg[i]], u8);
            id = bpe_lookup_id(tok, u8, ulen);
        } else {
            id = bpe_lookup_id(tok, seg + i, 1);
        }
        out_ids[n++] = (id != UINT32_MAX) ? id : 0u;
    }

    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = 0;
        uint32_t best_merged = 0;

        for (size_t i = 0; i + 1 < n; ++i) {
            const bpe_merge_t *m = merge_lookup(tok, out_ids[i], out_ids[i + 1]);
            if (m && m->rank < best_rank) {
                best_rank = m->rank;
                best_pos = i;
                best_merged = m->merged_id;
            }
        }
        if (best_rank == UINT32_MAX) break;

        out_ids[best_pos] = best_merged;
        memmove(out_ids + best_pos + 1, out_ids + best_pos + 2, (n - best_pos - 2) * sizeof(uint32_t));
        n--;
    }
    return n;
}

static size_t bpe_encode_segment(const bpe_tokenizer_t *tok, const char *seg, size_t len,
                                 uint32_t *out_ids, size_t max_out) {
    if (!tok->byte_level) {
        return bpe_encode_chunk(tok, seg, len, out_ids, max_out);
    }
    /* GPT-4o / o200k-style pre-tokenization: split into optional-space+word, digits (<=3), newlines, or punct */
    size_t total = 0, i = 0;
    while (i < len && total < max_out) {
        size_t start = i;
        unsigned char c = (unsigned char)seg[i];
        if (c == '\r' || c == '\n') {
            while (i < len && (seg[i] == '\r' || seg[i] == '\n')) i++;
        } else if (c == ' ' && i + 1 < len && isalpha((unsigned char)seg[i + 1])) {
            i++;
            while (i < len && (isalpha((unsigned char)seg[i]) || (unsigned char)seg[i] >= 0x80u)) i++;
        } else if (isalpha(c) || c >= 0x80u) {
            while (i < len && (isalpha((unsigned char)seg[i]) || (unsigned char)seg[i] >= 0x80u)) i++;
        } else if (isdigit(c)) {
            size_t cnt = 0;
            while (i < len && isdigit((unsigned char)seg[i]) && cnt < 3u) { i++; cnt++; }
        } else if (c == ' ' && i + 1 < len && isdigit((unsigned char)seg[i + 1])) {
            i++; /* keep leading space separate or with digit? o200k keeps space separate before digits */
        } else if (c == ' ') {
            while (i < len && seg[i] == ' ' && !(i + 1 < len && isalpha((unsigned char)seg[i + 1]))) i++;
            if (i == start) i++;
        } else {
            /* Punctuation */
            i++;
        }
        total += bpe_encode_chunk(tok, seg + start, i - start, out_ids + total, max_out - total);
    }
    return total;
}

int bpe_encode(const bpe_tokenizer_t *tok, const char *text, uint32_t *out_ids, size_t max_out) {
    init_byte_level_tables();
    size_t len = strlen(text);
    if (len == 0 || max_out == 0) return 0;

    size_t total = 0;
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < len && total < max_out) {
        /* Longest-match scan for added/special tokens */
        size_t best_slen = 0;
        uint32_t best_sid = UINT32_MAX;
        for (size_t s = 0; s < tok->num_special; ++s) {
            const char *st = tok->special_tokens[s].text;
            size_t slen = strlen(st);
            if (slen > best_slen && pos + slen <= len && memcmp(text + pos, st, slen) == 0) {
                best_slen = slen;
                best_sid = tok->special_tokens[s].id;
            }
        }
        if (best_slen > 0) {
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
    init_byte_level_tables();
    if (id >= tok->vocab_size || !tok->id_to_str[id] || out_cap == 0) return 0;
    const char *s = tok->id_to_str[id];
    size_t slen = strlen(s);

    if (!tok->byte_level) {
        size_t len = (slen < out_cap) ? slen : (out_cap - 1u);
        memcpy(out_buf, s, len);
        out_buf[len] = '\0';
        return len;
    }

    /* Decode UTF-8 codepoints back through GPT-2 ByteLevel reverse map */
    size_t out_n = 0;
    size_t i = 0;
    while (i < slen && out_n + 1 < out_cap) {
        uint8_t c0 = (uint8_t)s[i];
        uint32_t cp = 0;
        size_t adv = 1;
        if (c0 < 0x80u) {
            cp = c0;
            adv = 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < slen) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s[i + 1] & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < slen) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                 ((uint32_t)((uint8_t)s[i + 1] & 0x3Fu) << 6) |
                 (uint32_t)((uint8_t)s[i + 2] & 0x3Fu);
            adv = 3;
        } else {
            out_buf[out_n++] = (char)c0;
            i++;
            continue;
        }

        if (cp < 512u && g_cp_to_byte[cp] >= 0) {
            out_buf[out_n++] = (char)g_cp_to_byte[cp];
        } else {
            for (size_t k = 0; k < adv && out_n + 1 < out_cap; ++k) {
                out_buf[out_n++] = s[i + k];
            }
        }
        i += adv;
    }
    out_buf[out_n] = '\0';
    return out_n;
}
