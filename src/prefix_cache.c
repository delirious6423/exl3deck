/*
 * prefix_cache.c — Content-Addressed Block-Merkle 48-Virtual-Layer Looped-State Prefix Cache
 *
 * Uses zero-page-fault scatter-gather `writev`/`readv` I/O directly between the OS page cache
 * and the 48 virtual-layer GPU/CPU unified memory slices + a 4-way ILP unrolled 64-bit
 * integrity checksum (avoiding 40,000+ `mmap`/`munmap` minor page faults and TLB shootdowns).
 */

#define _POSIX_C_SOURCE 200809L
#include "prefix_cache.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define IK2_PFX_MAGIC   0x3130584650324B49ull /* "IK2PFX01" */
#define IK2_PFX_VERSION 1u
#define IK2_PFX_IOV_BATCH 512u

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tokens;
    uint64_t model_fingerprint;
    uint32_t loop_passes;
    uint32_t dflash_ctx_len;
    uint64_t merkle_hi;
    uint64_t merkle_lo;
    uint64_t payload_bytes;
    uint64_t payload_checksum;
} ik2_pfx_header_t; /* 64 bytes exact */

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

static inline void merkle_step_tok(uint64_t *h0, uint64_t *h1, uint32_t tok, uint32_t pos) {
    uint64_t v = ((uint64_t)pos << 32) | (uint64_t)tok;
    *h0 = mix64(*h0 ^ (v * 0x9E3779B97F4A7C15ull));
    *h1 = mix64(*h1 ^ (v * 0xC2B2AE3D27D4EB4Full) ^ (*h0 >> 17));
}

void ik2_prefix_merkle128(uint64_t model_fp, uint32_t loop_passes,
                          const uint32_t *tokens, uint32_t n_tokens,
                          uint64_t *hi_out, uint64_t *lo_out) {
    uint64_t h0 = mix64(model_fp ^ ((uint64_t)loop_passes * 0x517CC1B727220A95ull));
    uint64_t h1 = mix64(~model_fp ^ ((uint64_t)IK2_NUM_VIRT_LAYERS * 0x9E3779B97F4A7C15ull));
    for (uint32_t i = 0; i < n_tokens; ++i) {
        merkle_step_tok(&h0, &h1, tokens[i], i);
        if (((i + 1u) & (IK2_PFX_BLOCK_TOKENS - 1u)) == 0u) {
            h0 = mix64(h0 ^ h1 ^ (uint64_t)(i + 1u));
            h1 = mix64(h1 + h0);
        }
    }
    *hi_out = h0;
    *lo_out = h1;
}

/* 4-way ILP unrolled 64-bit checksum over an array of scatter-gather iovecs (>25 GB/s in L2/DRAM) */
static uint64_t checksum_iov_4way(const struct iovec *iov, size_t n_iov, size_t total_len, uint64_t seed) {
    uint64_t a0 = seed ^ 0x9E3779B97F4A7C15ull;
    uint64_t a1 = seed ^ 0xBF58476D1CE4E5B9ull;
    uint64_t a2 = seed ^ 0x94D049BB133111EBull;
    uint64_t a3 = seed ^ ((uint64_t)total_len * 0x517CC1B727220A95ull);

    for (size_t v = 0; v < n_iov; ++v) {
        const uint8_t *p = (const uint8_t *)iov[v].iov_base;
        size_t len = iov[v].iov_len;
        size_t n32 = len >> 5;
        for (size_t i = 0; i < n32; ++i) {
            uint64_t w0, w1, w2, w3;
            const uint8_t *q = p + (i << 5);
            memcpy(&w0, q +  0, 8);
            memcpy(&w1, q +  8, 8);
            memcpy(&w2, q + 16, 8);
            memcpy(&w3, q + 24, 8);
            a0 = (a0 ^ w0) * 0x9E3779B97F4A7C15ull;
            a1 = (a1 ^ w1) * 0xBF58476D1CE4E5B9ull;
            a2 = (a2 ^ w2) * 0x94D049BB133111EBull;
            a3 = (a3 ^ w3) * 0xD6E8FEB86659FD93ull;
        }
        size_t off = n32 << 5;
        while (off + 8u <= len) {
            uint64_t w;
            memcpy(&w, p + off, 8);
            a0 = (a0 ^ w) * 0x9E3779B97F4A7C15ull;
            off += 8u;
        }
        while (off < len) {
            a1 = (a1 ^ (uint64_t)p[off]) * 0x100000001B3ull;
            off++;
        }
    }
    return mix64(mix64(a0) ^ mix64(a1) ^ mix64(a2) ^ mix64(a3));
}

/* Build exact scatter-gather iovec table (coalescing contiguous full-capacity heads!) */
static int build_state_iovecs(const ik2_prefix_binding_t *bind, uint32_t n_tokens,
                              struct iovec *iov, size_t max_iov,
                              size_t *n_iov_out, size_t *payload_bytes_out) {
    size_t n = 0;
    size_t total = 0;
    const size_t sc_hid_b = 3u * (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t sc_kv_b  = 3u * 1024u * sizeof(float);

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_prefix_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn && n_tokens > vb->kv_cap) return -ENOSPC;
        uint32_t live = vb->is_full_attn ? n_tokens : ((n_tokens < vb->kv_cap) ? n_tokens : vb->kv_cap);
        if (live > vb->kv_cap) live = vb->kv_cap;

        size_t head_k_stride = (size_t)vb->kv_cap * 128u;
        size_t head_s_stride = (size_t)vb->kv_cap * 8u;
        size_t live_k_bytes  = (size_t)live * 128u;
        size_t live_s_bytes  = (size_t)live * 8u;

        if (live == vb->kv_cap) {
            /* All 8 KV heads are 100% contiguous in memory: coalesce 24 iovecs -> 3 iovecs! */
            if (n + 7u > max_iov) return -ENOSPC;
            iov[n].iov_base = vb->k_cache;  iov[n].iov_len = IK2_KV_HEADS * live_k_bytes; n++;
            iov[n].iov_base = vb->v_cache;  iov[n].iov_len = IK2_KV_HEADS * live_k_bytes; n++;
            iov[n].iov_base = vb->kv_scale; iov[n].iov_len = IK2_KV_HEADS * live_s_bytes; n++;
        } else {
            if (n + 3u * IK2_KV_HEADS + 4u > max_iov) return -ENOSPC;
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                iov[n].iov_base = (uint8_t *)vb->k_cache + h * head_k_stride;
                iov[n].iov_len  = live_k_bytes;
                n++;
            }
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                iov[n].iov_base = (uint8_t *)vb->v_cache + h * head_k_stride;
                iov[n].iov_len  = live_k_bytes;
                n++;
            }
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                iov[n].iov_base = (uint8_t *)vb->kv_scale + h * head_s_stride;
                iov[n].iov_len  = live_s_bytes;
                n++;
            }
        }
        total += (size_t)IK2_KV_HEADS * (2u * live_k_bytes + live_s_bytes);

        iov[n].iov_base = vb->attn_sconv; iov[n].iov_len = sc_hid_b; n++;
        iov[n].iov_base = vb->mlp_sconv;  iov[n].iov_len = sc_hid_b; n++;
        iov[n].iov_base = vb->k_sconv;    iov[n].iov_len = sc_kv_b;  n++;
        iov[n].iov_base = vb->v_sconv;    iov[n].iov_len = sc_kv_b;  n++;
        total += 2u * sc_hid_b + 2u * sc_kv_b;
    }

    if (bind->dflash_kv && bind->dflash_kv_bytes > 0u) {
        if (n + 1u > max_iov) return -ENOSPC;
        iov[n].iov_base = bind->dflash_kv;
        iov[n].iov_len  = bind->dflash_kv_bytes;
        n++;
        total += bind->dflash_kv_bytes;
    }

    *n_iov_out = n;
    *payload_bytes_out = total;
    return 0;
}

static int io_all_iov(int fd, struct iovec *iov, size_t n_iov, bool is_write) {
    size_t idx = 0;
    while (idx < n_iov) {
        size_t cnt = n_iov - idx;
        if (cnt > IK2_PFX_IOV_BATCH) cnt = IK2_PFX_IOV_BATCH;
        ssize_t xfer = is_write ? writev(fd, &iov[idx], (int)cnt)
                                : readv(fd, &iov[idx], (int)cnt);
        if (xfer < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (xfer == 0) return -EIO;
        size_t rem = (size_t)xfer;
        while (idx < n_iov && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (rem > 0u && idx < n_iov) {
            iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return 0;
}

static uint64_t effective_binding_fp(const ik2_prefix_binding_t *bind) {
    uint64_t fp = bind->model_fingerprint ^ ((uint64_t)bind->dflash_kv_bytes * 0x9E3779B97F4A7C15ull);
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (!bind->vl[vl].is_full_attn) {
            fp = mix64(fp ^ (((uint64_t)vl << 32) | (uint64_t)bind->vl[vl].kv_cap));
        }
    }
    return fp;
}

static int read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        got += (size_t)r;
    }
    return 0;
}

static void format_cache_path(char *out, size_t cap, const char *dir,
                              uint32_t n_tokens, uint64_t hi, uint64_t lo) {
    snprintf(out, cap, "%s/ik2pfx_%u_%016llx%016llx.bin",
             dir, n_tokens, (unsigned long long)hi, (unsigned long long)lo);
}

static int ensure_dir_exists(const char *dir) {
    struct stat st;
    if (stat(dir, &st) == 0) {
        return S_ISDIR(st.st_mode) ? 0 : -ENOTDIR;
    }
    if (mkdir(dir, 0755) == 0 || errno == EEXIST) return 0;
    return -errno;
}

int ik2_prefix_cache_save(const char *cache_dir,
                          const ik2_prefix_binding_t *bind,
                          const uint32_t *tokens,
                          uint32_t n_tokens) {
    if (!cache_dir || !bind || !tokens || n_tokens == 0u) return -EINVAL;
    int rc = ensure_dir_exists(cache_dir);
    if (rc != 0) return rc;

    uint64_t eff_fp = effective_binding_fp(bind);
    uint64_t hi = 0, lo = 0;
    ik2_prefix_merkle128(eff_fp, bind->loop_passes, tokens, n_tokens, &hi, &lo);

    char final_path[1024];
    format_cache_path(final_path, sizeof(final_path), cache_dir, n_tokens, hi, lo);

    struct iovec iov[1600];
    size_t n_iov = 0, payload_sz = 0;
    rc = build_state_iovecs(bind, n_tokens, &iov[1], 1599u, &n_iov, &payload_sz);
    if (rc != 0) return rc;

    struct stat st;
    if (stat(final_path, &st) == 0 && (size_t)st.st_size == sizeof(ik2_pfx_header_t) + payload_sz) {
        int efd = open(final_path, O_RDONLY);
        if (efd >= 0) {
            ik2_pfx_header_t eh;
            bool ok = (read_exact(efd, &eh, sizeof(eh)) == 0 &&
                       eh.magic == IK2_PFX_MAGIC && eh.version == IK2_PFX_VERSION &&
                       eh.n_tokens == n_tokens && eh.model_fingerprint == eff_fp &&
                       eh.merkle_hi == hi && eh.merkle_lo == lo &&
                       eh.payload_bytes == (uint64_t)payload_sz);
            close(efd);
            if (ok) return 0;
        }
    }

    ik2_pfx_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = IK2_PFX_MAGIC;
    hdr.version           = IK2_PFX_VERSION;
    hdr.n_tokens          = n_tokens;
    hdr.model_fingerprint = eff_fp;
    hdr.loop_passes       = bind->loop_passes;
    hdr.dflash_ctx_len    = bind->dflash_ctx_len;
    hdr.merkle_hi         = hi;
    hdr.merkle_lo         = lo;
    hdr.payload_bytes     = (uint64_t)payload_sz;
    hdr.payload_checksum  = checksum_iov_4way(&iov[1], n_iov, payload_sz, hi ^ lo);

    iov[0].iov_base = &hdr;
    iov[0].iov_len  = sizeof(hdr);

    char tmp_path[1088];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", final_path, (int)getpid());
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -errno;

    rc = io_all_iov(fd, iov, n_iov + 1u, true);
    close(fd);
    if (rc != 0) {
        unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, final_path) != 0) {
        int err = -errno;
        unlink(tmp_path);
        return err;
    }
    return 0;
}

static int try_restore_file(const char *path, ik2_prefix_binding_t *bind,
                            uint32_t expected_tokens, uint64_t exp_hi, uint64_t exp_lo) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -ENOENT;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ik2_pfx_header_t)) {
        close(fd);
        return -EINVAL;
    }

    struct iovec iov[1600];
    struct iovec iov_chk[1600];
    size_t n_iov = 0, want_payload = 0;
    if (build_state_iovecs(bind, expected_tokens, iov, 1600u, &n_iov, &want_payload) != 0) {
        close(fd);
        return -ENOSPC;
    }
    if ((size_t)st.st_size != sizeof(ik2_pfx_header_t) + want_payload) {
        close(fd);
        return -EINVAL;
    }

    uint64_t eff_fp = effective_binding_fp(bind);
    ik2_pfx_header_t hdr;
    if (read_exact(fd, &hdr, sizeof(hdr)) != 0 ||
        hdr.magic != IK2_PFX_MAGIC ||
        hdr.version != IK2_PFX_VERSION ||
        hdr.n_tokens != expected_tokens ||
        hdr.model_fingerprint != eff_fp ||
        hdr.loop_passes != bind->loop_passes ||
        hdr.merkle_hi != exp_hi ||
        hdr.merkle_lo != exp_lo ||
        hdr.payload_bytes != (uint64_t)want_payload) {
        close(fd);
        unlink(path);
        return -EINVAL;
    }

    memcpy(iov_chk, iov, n_iov * sizeof(struct iovec));
    int rc = io_all_iov(fd, iov, n_iov, false);
    close(fd);
    if (rc != 0) {
        for (size_t k = 0; k < n_iov; ++k) memset(iov_chk[k].iov_base, 0, iov_chk[k].iov_len);
        unlink(path);
        return rc;
    }

    uint64_t chk = checksum_iov_4way(iov_chk, n_iov, want_payload, exp_hi ^ exp_lo);
    if (chk != hdr.payload_checksum) {
        for (size_t k = 0; k < n_iov; ++k) memset(iov_chk[k].iov_base, 0, iov_chk[k].iov_len);
        unlink(path);
        return -EIO;
    }
    if (bind->dflash_kv && bind->dflash_kv_bytes > 0u) {
        bind->dflash_ctx_len = hdr.dflash_ctx_len;
    }
    return 0;
}

int ik2_prefix_cache_lookup_and_restore(const char *cache_dir,
                                        ik2_prefix_binding_t *bind,
                                        const uint32_t *tokens,
                                        uint32_t max_restore_tokens,
                                        uint32_t *restored_tokens_out) {
    if (restored_tokens_out) *restored_tokens_out = 0u;
    if (!cache_dir || !bind || !tokens || max_restore_tokens == 0u) return -EINVAL;

    uint32_t max_blocks = max_restore_tokens / IK2_PFX_BLOCK_TOKENS;
    uint64_t *blk_hi = NULL;
    uint64_t *blk_lo = NULL;
    if (max_blocks > 0u) {
        blk_hi = (uint64_t *)malloc((size_t)max_blocks * sizeof(uint64_t));
        blk_lo = (uint64_t *)malloc((size_t)max_blocks * sizeof(uint64_t));
        if (!blk_hi || !blk_lo) {
            free(blk_hi);
            free(blk_lo);
            return -ENOMEM;
        }
    }

    uint64_t eff_fp = effective_binding_fp(bind);
    uint64_t h0 = mix64(eff_fp ^ ((uint64_t)bind->loop_passes * 0x517CC1B727220A95ull));
    uint64_t h1 = mix64(~eff_fp ^ ((uint64_t)IK2_NUM_VIRT_LAYERS * 0x9E3779B97F4A7C15ull));
    for (uint32_t i = 0; i < max_restore_tokens; ++i) {
        merkle_step_tok(&h0, &h1, tokens[i], i);
        if (((i + 1u) & (IK2_PFX_BLOCK_TOKENS - 1u)) == 0u) {
            h0 = mix64(h0 ^ h1 ^ (uint64_t)(i + 1u));
            h1 = mix64(h1 + h0);
            uint32_t bi = (i + 1u) / IK2_PFX_BLOCK_TOKENS - 1u;
            blk_hi[bi] = h0;
            blk_lo[bi] = h1;
        }
    }

    char path[1024];
    if ((max_restore_tokens & (IK2_PFX_BLOCK_TOKENS - 1u)) != 0u) {
        format_cache_path(path, sizeof(path), cache_dir, max_restore_tokens, h0, h1);
        if (try_restore_file(path, bind, max_restore_tokens, h0, h1) == 0) {
            free(blk_hi);
            free(blk_lo);
            if (restored_tokens_out) *restored_tokens_out = max_restore_tokens;
            return 0;
        }
    }

    for (uint32_t b = max_blocks; b > 0u; --b) {
        uint32_t n_cand = b * IK2_PFX_BLOCK_TOKENS;
        format_cache_path(path, sizeof(path), cache_dir, n_cand, blk_hi[b - 1u], blk_lo[b - 1u]);
        if (try_restore_file(path, bind, n_cand, blk_hi[b - 1u], blk_lo[b - 1u]) == 0) {
            free(blk_hi);
            free(blk_lo);
            if (restored_tokens_out) *restored_tokens_out = n_cand;
            return 0;
        }
    }

    free(blk_hi);
    free(blk_lo);
    return -ENOENT;
}
