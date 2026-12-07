/*
 * safetensors_loader.c — Zero-dependency C11 mmap safetensors parser
 * Rev 2: Fixes EOF dereference in shape loop, uint64_t addition wraparound,
 *        fd=-1 initialization, and >ST_MAX_DIMS rejection.
 */

#define _POSIX_C_SOURCE 200809L
#include "safetensors_loader.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static st_dtype_t parse_dtype(const char *s, size_t len) {
    if (len == 3 && memcmp(s, "F32", 3) == 0) return ST_DTYPE_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0) return ST_DTYPE_F16;
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return ST_DTYPE_BF16;
    if (len == 7 && memcmp(s, "F8_E4M3", 7) == 0) return ST_DTYPE_F8_E4M3;
    if (len == 7 && memcmp(s, "F8_E5M2", 7) == 0) return ST_DTYPE_F8_E5M2;
    if (len == 3 && memcmp(s, "I32", 3) == 0) return ST_DTYPE_I32;
    if (len == 3 && memcmp(s, "I16", 3) == 0) return ST_DTYPE_I16;
    if (len == 3 && memcmp(s, "U16", 3) == 0) return ST_DTYPE_U16;
    if (len == 2 && memcmp(s, "U8", 2) == 0) return ST_DTYPE_U8;
    if (len == 2 && memcmp(s, "I8", 2) == 0) return ST_DTYPE_I8;
    return ST_DTYPE_UNKNOWN;
}

const char *st_dtype_str(st_dtype_t dt) {
    switch (dt) {
        case ST_DTYPE_F32:     return "F32";
        case ST_DTYPE_F16:     return "F16";
        case ST_DTYPE_BF16:    return "BF16";
        case ST_DTYPE_F8_E4M3: return "F8_E4M3";
        case ST_DTYPE_F8_E5M2: return "F8_E5M2";
        case ST_DTYPE_I32:     return "I32";
        case ST_DTYPE_I16:     return "I16";
        case ST_DTYPE_U16:     return "U16";
        case ST_DTYPE_U8:      return "U8";
        case ST_DTYPE_I8:      return "I8";
        default:               return "UNKNOWN";
    }
}

typedef struct {
    const char *p;
    const char *end;
} json_cur_t;

static void skip_ws(json_cur_t *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) {
        c->p++;
    }
}

static bool parse_string(json_cur_t *c, const char **out_ptr, size_t *out_len) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    const char *start = c->p;
    while (c->p < c->end && *c->p != '"') {
        if (*c->p == '\\' && c->p + 1 < c->end) c->p++;
        c->p++;
    }
    if (c->p >= c->end) return false;
    *out_ptr = start;
    *out_len = (size_t)(c->p - start);
    c->p++;
    return true;
}

static bool parse_u64(json_cur_t *c, uint64_t *out) {
    skip_ws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t v = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
        c->p++;
    }
    *out = v;
    return true;
}

static bool skip_json_value(json_cur_t *c) {
    skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        const char *s; size_t l;
        return parse_string(c, &s, &l);
    }
    if (ch == '{' || ch == '[') {
        char open_c = ch, close_c = (ch == '{') ? '}' : ']';
        int depth = 0;
        while (c->p < c->end) {
            if (*c->p == '"') {
                const char *s; size_t l;
                if (!parse_string(c, &s, &l)) return false;
                continue;
            }
            if (*c->p == open_c) depth++;
            else if (*c->p == close_c) {
                depth--;
                c->p++;
                if (depth == 0) return true;
                continue;
            }
            c->p++;
        }
        return false;
    }
    const char *start = c->p;
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' && !isspace((unsigned char)*c->p)) {
        c->p++;
    }
    return c->p > start;
}

static bool parse_tensor_obj(json_cur_t *c, st_tensor_t *t) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '{') return false;
    c->p++;
    while (c->p < c->end) {
        skip_ws(c);
        if (c->p >= c->end) return false;
        if (*c->p == '}') { c->p++; return true; }
        const char *k; size_t klen;
        if (!parse_string(c, &k, &klen)) return false;
        skip_ws(c);
        if (c->p >= c->end || *c->p != ':') return false;
        c->p++;

        if (klen == 5 && memcmp(k, "dtype", 5) == 0) {
            const char *v; size_t vlen;
            if (!parse_string(c, &v, &vlen)) return false;
            t->dtype = parse_dtype(v, vlen);
        } else if (klen == 5 && memcmp(k, "shape", 5) == 0) {
            skip_ws(c);
            if (c->p >= c->end || *c->p != '[') return false;
            c->p++;
            t->ndim = 0;
            bool closed = false;
            while (c->p < c->end) {
                skip_ws(c);
                if (c->p >= c->end) return false;
                if (*c->p == ']') { c->p++; closed = true; break; }
                uint64_t dim = 0;
                if (!parse_u64(c, &dim)) return false;
                if (t->ndim >= ST_MAX_DIMS) return false;
                t->shape[t->ndim++] = dim;
                skip_ws(c);
                if (c->p < c->end && *c->p == ',') c->p++;
            }
            if (!closed) return false;
        } else if (klen == 12 && memcmp(k, "data_offsets", 12) == 0) {
            skip_ws(c);
            if (c->p >= c->end || *c->p != '[') return false;
            c->p++;
            if (!parse_u64(c, &t->data_offset_begin)) return false;
            skip_ws(c);
            if (c->p >= c->end || *c->p != ',') return false;
            c->p++;
            if (!parse_u64(c, &t->data_offset_end)) return false;
            skip_ws(c);
            if (c->p >= c->end || *c->p != ']') return false;
            c->p++;
        } else {
            if (!skip_json_value(c)) return false;
        }

        skip_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
    return false;
}

static int cmp_tensor_by_name(const void *a, const void *b) {
    const st_tensor_t *ta = (const st_tensor_t *)a;
    const st_tensor_t *tb = (const st_tensor_t *)b;
    return strcmp(ta->name, tb->name);
}

int st_open(st_file_t *st, const char *path) {
    memset(st, 0, sizeof(*st));
    st->fd = -1;

    st->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (st->fd < 0) {
        fprintf(stderr, "[st] failed to open %s: %s\n", path, strerror(errno));
        return -1;
    }

    struct stat sb;
    if (fstat(st->fd, &sb) != 0 || sb.st_size < 10) {
        close(st->fd);
        st->fd = -1;
        return -1;
    }
    st->file_size = (size_t)sb.st_size;

    void *map = mmap(NULL, st->file_size, PROT_READ, MAP_PRIVATE, st->fd, 0);
    if (map == MAP_FAILED) {
        close(st->fd);
        st->fd = -1;
        return -1;
    }
    st->mapped = (uint8_t *)map;

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, st->mapped, sizeof(hdr_len));
    if (hdr_len > (uint64_t)(st->file_size - 8u)) {
        fprintf(stderr, "[st] corrupt header length %llu in %s\n",
                (unsigned long long)hdr_len, path);
        st_close(st);
        return -1;
    }
    st->data_base_offset = (size_t)(8u + hdr_len);

    json_cur_t cur = {
        .p = (const char *)(st->mapped + 8u),
        .end = (const char *)(st->mapped + 8u + hdr_len)
    };
    skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') {
        st_close(st);
        return -1;
    }
    cur.p++;

    size_t cap = 64;
    st->tensors = (st_tensor_t *)calloc(cap, sizeof(st_tensor_t));
    if (!st->tensors) {
        st_close(st);
        return -ENOMEM;
    }

    uint64_t max_data_bytes = (uint64_t)(st->file_size - st->data_base_offset);
    while (cur.p < cur.end) {
        skip_ws(&cur);
        if (cur.p >= cur.end) { st_close(st); return -1; }
        if (*cur.p == '}') break;

        const char *name; size_t nlen;
        if (!parse_string(&cur, &name, &nlen)) { st_close(st); return -1; }
        skip_ws(&cur);
        if (cur.p >= cur.end || *cur.p != ':') { st_close(st); return -1; }
        cur.p++;

        if (nlen == 12 && memcmp(name, "__metadata__", 12) == 0) {
            if (!skip_json_value(&cur)) { st_close(st); return -1; }
        } else {
            if (st->num_tensors == cap) {
                cap *= 2;
                st_tensor_t *grown = (st_tensor_t *)realloc(st->tensors, cap * sizeof(st_tensor_t));
                if (!grown) { st_close(st); return -ENOMEM; }
                st->tensors = grown;
            }
            st_tensor_t *t = &st->tensors[st->num_tensors];
            memset(t, 0, sizeof(*t));
            size_t copy_len = (nlen < ST_MAX_NAME_LEN - 1) ? nlen : (ST_MAX_NAME_LEN - 1);
            memcpy(t->name, name, copy_len);
            t->name[copy_len] = '\0';

            if (!parse_tensor_obj(&cur, t)) { st_close(st); return -1; }
            if (t->data_offset_end < t->data_offset_begin ||
                t->data_offset_end > max_data_bytes) {
                st_close(st);
                return -1;
            }
            st->num_tensors++;
        }

        skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') cur.p++;
    }

    if (st->num_tensors > 1) {
        qsort(st->tensors, st->num_tensors, sizeof(st_tensor_t), cmp_tensor_by_name);
    }

    return 0;
}

void st_close(st_file_t *st) {
    if (st->tensors) {
        free(st->tensors);
        st->tensors = NULL;
    }
    if (st->mapped && st->file_size > 0) {
        munmap(st->mapped, st->file_size);
        st->mapped = NULL;
    }
    if (st->fd >= 0) {
        close(st->fd);
        st->fd = -1;
    }
    st->num_tensors = 0;
    st->file_size = 0;
}

static int cmp_key_to_tensor(const void *key, const void *elem) {
    const char *k = (const char *)key;
    const st_tensor_t *t = (const st_tensor_t *)elem;
    return strcmp(k, t->name);
}

const st_tensor_t *st_find(const st_file_t *st, const char *name) {
    if (!st || !st->tensors || st->num_tensors == 0 || !name) return NULL;
    return (const st_tensor_t *)bsearch(name, st->tensors, st->num_tensors,
                                        sizeof(st_tensor_t), cmp_key_to_tensor);
}

const uint8_t *st_tensor_data(const st_file_t *st, const st_tensor_t *t) {
    return st->mapped + st->data_base_offset + t->data_offset_begin;
}

size_t st_tensor_nbytes(const st_tensor_t *t) {
    return (size_t)(t->data_offset_end - t->data_offset_begin);
}
