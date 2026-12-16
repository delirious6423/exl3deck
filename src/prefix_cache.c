#define _DEFAULT_SOURCE
/*
 * prefix_cache.c — Block-Merkle 48-Virtual-Layer Looped-Transformer Prefix Cache (v2)
 *
 * Build:
 *   gcc -O2 -Wall -Wextra -std=c11 -pthread -c prefix_cache.c
 */

#define _POSIX_C_SOURCE 200809L

#include "prefix_cache.h"

#include <dirent.h>
#include <errno.h>
#include <ctype.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

_Static_assert(sizeof(ik2_pfx_hdr_v1_t) == 64u,   "IK2PFX01 header must be 64 bytes");
_Static_assert(sizeof(ik2_pfx_hdr_v2_t) == 1024u, "IK2PFX02 header must be 1024 bytes");

/* Maximum iovec batch per writev syscall (stays well under Linux IOV_MAX=1024) */
#define IK2_PFX_IOV_CHUNK     512u
/* Upper bound on scatter-gather segments: 48*4 sconv + 40*2*24 wrapped SWA + 8*24 Full-Attn + dflash ring/pad (<= 2368) */
#define IK2_PFX_MAX_SEGS      32768u
/* Parallel copy chunk granularity across 4 worker threads */
#define IK2_PFX_COPY_CHUNKS   16u
/* Max single delta copy op size (256 KiB) for balanced multi-thread distribution */
#define IK2_PFX_DELTA_OP_MAX  (256ull * 1024ull)
/* Zero-malloc stack fast-path block capacity (256 * 64 = 16,384 tokens) */
#define IK2_PFX_STACK_BLOCKS  256u

/* 64-bit XXH64-grade avalanche & round constants */
#define IK2_H64_P1 0x9E3779B185EBCA87ULL
#define IK2_H64_P2 0xC2B2AE3D27D4EB4FULL
#define IK2_H64_P3 0x165667B19E3779F9ULL
#define IK2_H64_P4 0x85EBCA77C2B2AE63ULL
#define IK2_H64_P5 0x27D4EB2F165667C5ULL

/* Domain-separated hash seeds */
#define IK2_SEED_HDR_MAC    0x494B325046584D41ULL
#define IK2_SEED_STRIPE     0x494B325354525032ULL
#define IK2_SEED_SCONV      0x494B3253434F4E56ULL
#define IK2_SEED_SWA_BKT    0x494B32535741424BULL
#define IK2_SEED_DFLASH_BKT 0x494B3244464C424BULL
#define IK2_SEED_DFLASH_PAD 0x494B324446504144ULL
#define IK2_SEED_ROOT_FOLD  0x494B32524F4F5432ULL

/* ============================================================================
 * 1. UB-Free 64-Bit Primitives & Associative 4-Lane Streaming Hash
 * ============================================================================ */

static inline uint64_t rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t load_u64_le(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t load_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t h64_round(uint64_t acc, uint64_t input) {
    acc += input * IK2_H64_P2;
    acc = rotl64(acc, 31);
    acc *= IK2_H64_P1;
    return acc;
}

static inline uint64_t h64_merge_round(uint64_t acc, uint64_t val) {
    val = h64_round(0ULL, val);
    acc ^= val;
    acc = acc * IK2_H64_P1 + IK2_H64_P4;
    return acc;
}

static inline uint64_t h64_avalanche(uint64_t h) {
    h ^= h >> 33;
    h *= IK2_H64_P2;
    h ^= h >> 29;
    h *= IK2_H64_P3;
    h ^= h >> 32;
    return h;
}

typedef struct {
    uint64_t total_len;
    uint64_t seed;
    uint64_t v1;
    uint64_t v2;
    uint64_t v3;
    uint64_t v4;
    uint8_t  mem[32];
    uint32_t memsize;
} ik2_hash64_state_t;

static void ik2_hash64_init(ik2_hash64_state_t *st, uint64_t seed) {
    st->total_len = 0ULL;
    st->seed      = seed;
    st->v1        = seed + IK2_H64_P1 + IK2_H64_P2;
    st->v2        = seed + IK2_H64_P2;
    st->v3        = seed;
    st->v4        = seed - IK2_H64_P1;
    st->memsize   = 0u;
}

static void ik2_hash64_update(ik2_hash64_state_t *st, const void *input, size_t len) {
    if (len == 0u) return;
    const uint8_t *p   = (const uint8_t *)input;
    const uint8_t *end = p + len;
    st->total_len += (uint64_t)len;

    if (st->memsize + len < 32u) {
        memcpy(st->mem + st->memsize, p, len);
        st->memsize += (uint32_t)len;
        return;
    }

    if (st->memsize > 0u) {
        size_t fill = 32u - st->memsize;
        memcpy(st->mem + st->memsize, p, fill);
        st->v1 = h64_round(st->v1, load_u64_le(st->mem + 0));
        st->v2 = h64_round(st->v2, load_u64_le(st->mem + 8));
        st->v3 = h64_round(st->v3, load_u64_le(st->mem + 16));
        st->v4 = h64_round(st->v4, load_u64_le(st->mem + 24));
        p += fill;
        st->memsize = 0u;
    }

    if (p + 32 <= end) {
        const uint8_t *limit = end - 32;
        uint64_t v1 = st->v1;
        uint64_t v2 = st->v2;
        uint64_t v3 = st->v3;
        uint64_t v4 = st->v4;
        do {
            v1 = h64_round(v1, load_u64_le(p + 0));
            v2 = h64_round(v2, load_u64_le(p + 8));
            v3 = h64_round(v3, load_u64_le(p + 16));
            v4 = h64_round(v4, load_u64_le(p + 24));
            p += 32;
        } while (p <= limit);
        st->v1 = v1;
        st->v2 = v2;
        st->v3 = v3;
        st->v4 = v4;
    }

    if (p < end) {
        size_t rem = (size_t)(end - p);
        memcpy(st->mem, p, rem);
        st->memsize = (uint32_t)rem;
    }
}

static uint64_t ik2_hash64_digest(const ik2_hash64_state_t *st) {
    uint64_t h;
    if (st->total_len >= 32ULL) {
        h = rotl64(st->v1, 1) + rotl64(st->v2, 7) + rotl64(st->v3, 12) + rotl64(st->v4, 18);
        h = h64_merge_round(h, st->v1);
        h = h64_merge_round(h, st->v2);
        h = h64_merge_round(h, st->v3);
        h = h64_merge_round(h, st->v4);
    } else {
        h = st->seed + IK2_H64_P5;
    }
    h += st->total_len;

    const uint8_t *p   = st->mem;
    const uint8_t *end = st->mem + st->memsize;
    while (p + 8 <= end) {
        uint64_t k1 = h64_round(0ULL, load_u64_le(p));
        h ^= k1;
        h = rotl64(h, 27) * IK2_H64_P1 + IK2_H64_P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (uint64_t)load_u32_le(p) * IK2_H64_P1;
        h = rotl64(h, 23) * IK2_H64_P2 + IK2_H64_P3;
        p += 4;
    }
    while (p < end) {
        h ^= (uint64_t)(*p) * IK2_H64_P5;
        h = rotl64(h, 11) * IK2_H64_P1;
        p++;
    }
    return h64_avalanche(h);
}

static uint64_t ik2_hash64_span(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p   = (const uint8_t *)data;
    const uint8_t *end = p + len;
    uint64_t h;

    if (len >= 32u) {
        const uint8_t *limit = end - 32;
        uint64_t v1 = seed + IK2_H64_P1 + IK2_H64_P2;
        uint64_t v2 = seed + IK2_H64_P2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - IK2_H64_P1;
        do {
            v1 = h64_round(v1, load_u64_le(p + 0));
            v2 = h64_round(v2, load_u64_le(p + 8));
            v3 = h64_round(v3, load_u64_le(p + 16));
            v4 = h64_round(v4, load_u64_le(p + 24));
            p += 32;
        } while (p <= limit);

        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = h64_merge_round(h, v1);
        h = h64_merge_round(h, v2);
        h = h64_merge_round(h, v3);
        h = h64_merge_round(h, v4);
    } else {
        h = seed + IK2_H64_P5;
    }
    h += (uint64_t)len;

    while (p + 8 <= end) {
        uint64_t k1 = h64_round(0ULL, load_u64_le(p));
        h ^= k1;
        h = rotl64(h, 27) * IK2_H64_P1 + IK2_H64_P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (uint64_t)load_u32_le(p) * IK2_H64_P1;
        h = rotl64(h, 23) * IK2_H64_P2 + IK2_H64_P3;
        p += 4;
    }
    while (p < end) {
        h ^= (uint64_t)(*p) * IK2_H64_P5;
        h = rotl64(h, 11) * IK2_H64_P1;
        p++;
    }
    return h64_avalanche(h);
}

/* Legacy v1 single-stream 64-bit checksum (FNV-1a/SplitMix64 word stream) */
static uint64_t ik2_v1_checksum_span(const uint8_t *p, size_t len) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (uint64_t)len;
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = load_u64_le(p + i);
        h ^= splitmix64_mix(w + (uint64_t)i);
        h = rotl64(h, 29) * 0x100000001B3ULL;
    }
    for (; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return splitmix64_mix(h);
}

/* ============================================================================
 * 2. Persistent 4-Worker Pthread Pool (Zero Per-Call Thread-Spawn Latency)
 * ============================================================================ */

typedef void (*ik2_pool_task_fn_t)(void *ctx, uint32_t task_idx);

typedef struct {
    pthread_mutex_t    dispatch_mu;
    pthread_mutex_t    mu;
    pthread_cond_t     work_cv;
    pthread_cond_t     done_cv;
    pthread_t          threads[IK2_PFX_NUM_WORKERS];
    uint32_t           num_spawned;
    pid_t              owner_pid;
    bool               initialized;
    bool               stop;

    uint64_t           generation;
    uint32_t           active_workers;
    uint32_t           num_tasks;
    atomic_uint        next_task;
    ik2_pool_task_fn_t fn;
    void              *ctx;
} ik2_worker_pool_t;

static ik2_worker_pool_t g_pool = {
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER
};
static bool g_pool_atexit_registered = false;
static bool g_pool_atfork_registered = false;

static void pool_atfork_prepare(void) {
    pthread_mutex_lock(&g_pool.dispatch_mu);
    if (g_pool.initialized && g_pool.owner_pid == getpid()) {
        pthread_mutex_lock(&g_pool.mu);
    }
}

static void pool_atfork_parent(void) {
    if (g_pool.initialized && g_pool.owner_pid == getpid()) {
        pthread_mutex_unlock(&g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

static void pool_atfork_child_reset(void) {
    g_pool.dispatch_mu    = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    g_pool.mu             = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    g_pool.work_cv        = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    g_pool.done_cv        = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    g_pool.initialized    = false;
    g_pool.stop           = false;
    g_pool.num_spawned    = 0u;
    g_pool.owner_pid      = (pid_t)0;
    g_pool.active_workers = 0u;
    g_pool.generation     = 0ULL;
    g_pool.num_tasks      = 0u;
    g_pool.fn             = NULL;
    g_pool.ctx            = NULL;
}

static void *pool_worker_main(void *arg) {
    (void)arg;
    uint64_t seen_gen = 0ULL;

    for (;;) {
        pthread_mutex_lock(&g_pool.mu);
        while (!g_pool.stop && g_pool.generation == seen_gen) {
            pthread_cond_wait(&g_pool.work_cv, &g_pool.mu);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_pool.mu);
            return NULL;
        }
        seen_gen = g_pool.generation;
        ik2_pool_task_fn_t fn  = g_pool.fn;
        void              *ctx = g_pool.ctx;
        uint32_t           nt  = g_pool.num_tasks;
        pthread_mutex_unlock(&g_pool.mu);

        for (;;) {
            uint32_t idx = atomic_fetch_add_explicit(&g_pool.next_task, 1u, memory_order_relaxed);
            if (idx >= nt) break;
            fn(ctx, idx);
        }

        pthread_mutex_lock(&g_pool.mu);
        if (--g_pool.active_workers == 0u) {
            pthread_cond_signal(&g_pool.done_cv);
        }
        pthread_mutex_unlock(&g_pool.mu);
    }
}

void ik2_prefix_cache_shutdown_pool(void) {
    pthread_mutex_lock(&g_pool.dispatch_mu);
    if (!g_pool.initialized || g_pool.owner_pid != getpid()) {
        g_pool.initialized = false;
        g_pool.num_spawned = 0u;
        g_pool.owner_pid   = (pid_t)0;
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.stop = true;
    pthread_cond_broadcast(&g_pool.work_cv);
    pthread_mutex_unlock(&g_pool.mu);

    for (uint32_t i = 0; i < g_pool.num_spawned; ++i) {
        (void)pthread_join(g_pool.threads[i], NULL);
    }
    g_pool.num_spawned = 0u;

    pthread_cond_destroy(&g_pool.work_cv);
    pthread_cond_destroy(&g_pool.done_cv);
    pthread_mutex_destroy(&g_pool.mu);
    g_pool.initialized = false;
    g_pool.owner_pid   = (pid_t)0;
    /* dispatch_mu is static PTHREAD_MUTEX_INITIALIZER and never destroyed (TSan & re-init safe) */
    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

static void pool_ensure_locked(void) {
    pid_t self_pid = getpid();
    if (g_pool.initialized && g_pool.owner_pid == self_pid) return;
    g_pool.initialized = false;
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.work_cv, NULL);
    pthread_cond_init(&g_pool.done_cv, NULL);
    g_pool.num_spawned    = 0u;
    g_pool.stop           = false;
    g_pool.generation     = 0ULL;
    g_pool.active_workers = 0u;
    g_pool.num_tasks      = 0u;
    g_pool.fn             = NULL;
    g_pool.ctx            = NULL;
    atomic_init(&g_pool.next_task, 0u);

    for (uint32_t i = 0; i < IK2_PFX_NUM_WORKERS; ++i) {
        if (pthread_create(&g_pool.threads[g_pool.num_spawned], NULL, pool_worker_main, NULL) == 0) {
            g_pool.num_spawned++;
        }
    }
    g_pool.owner_pid   = self_pid;
    g_pool.initialized = true;
    if (!g_pool_atfork_registered) {
        (void)pthread_atfork(pool_atfork_prepare, pool_atfork_parent, pool_atfork_child_reset);
        g_pool_atfork_registered = true;
    }
    if (!g_pool_atexit_registered) {
        (void)atexit(ik2_prefix_cache_shutdown_pool);
        g_pool_atexit_registered = true;
    }
}

static void pool_run_tasks(uint32_t num_tasks, bool allow_parallel,
                           ik2_pool_task_fn_t fn, void *ctx) {
    if (num_tasks == 0u) return;
    if (!allow_parallel || num_tasks == 1u) {
        for (uint32_t i = 0; i < num_tasks; ++i) fn(ctx, i);
        return;
    }

    pthread_mutex_lock(&g_pool.dispatch_mu);
    pool_ensure_locked();

    if (!g_pool.initialized || g_pool.stop || g_pool.num_spawned == 0u) {
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        for (uint32_t i = 0; i < num_tasks; ++i) fn(ctx, i);
        return;
    }

    pthread_mutex_lock(&g_pool.mu);
    g_pool.fn             = fn;
    g_pool.ctx            = ctx;
    g_pool.num_tasks      = num_tasks;
    g_pool.active_workers = g_pool.num_spawned;
    atomic_store_explicit(&g_pool.next_task, 0u, memory_order_relaxed);
    g_pool.generation++;
    pthread_cond_broadcast(&g_pool.work_cv);

    while (g_pool.active_workers > 0u) {
        pthread_cond_wait(&g_pool.done_cv, &g_pool.mu);
    }
    pthread_mutex_unlock(&g_pool.mu);
    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

/* ============================================================================
 * 3. Single-Pass 4-Lane Block-Merkle 128-Bit Hashing & Fast Fingerprinting
 * ============================================================================ */

static inline void merkle_init_root(uint64_t model_fingerprint,
                                    uint64_t *hi_io,
                                    uint64_t *lo_io) {
    *hi_io = splitmix64_mix(model_fingerprint ^ 0x494B325046584849ULL);
    *lo_io = splitmix64_mix(model_fingerprint ^ 0x494B325046584C4FULL);
}

static inline void merkle_step_block(uint64_t *chain_hi,
                                     uint64_t *chain_lo,
                                     const uint32_t *blk_tokens,
                                     uint32_t blk_len,
                                     uint32_t blk_idx) {
    const uint8_t *p   = (const uint8_t *)blk_tokens;
    size_t         len = (size_t)blk_len * sizeof(uint32_t);
    const uint8_t *end = p + len;
    uint64_t seed = 0xCBF29CE484222325ULL ^ ((uint64_t)blk_idx << 32) ^ (uint64_t)blk_len;
    uint64_t h1, h2;

    if (len >= 32u) {
        const uint8_t *limit = end - 32;
        uint64_t v1 = seed + IK2_H64_P1 + IK2_H64_P2;
        uint64_t v2 = seed + IK2_H64_P2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - IK2_H64_P1;
        do {
            v1 = h64_round(v1, load_u64_le(p + 0));
            v2 = h64_round(v2, load_u64_le(p + 8));
            v3 = h64_round(v3, load_u64_le(p + 16));
            v4 = h64_round(v4, load_u64_le(p + 24));
            p += 32;
        } while (p <= limit);

        h1 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h2 = (rotl64(v1, 19) ^ rotl64(v2, 29)) + (rotl64(v3, 41) ^ rotl64(v4, 53));
        h1 ^= v1 * IK2_H64_P3 + v3 * IK2_H64_P4;
        h2 ^= v2 * IK2_H64_P4 + v4 * IK2_H64_P3;
    } else {
        h1 = seed + IK2_H64_P5;
        h2 = (seed ^ 0x84222325CBF29CE4ULL) + IK2_H64_P3;
    }

    h1 += (uint64_t)len;
    h2 += (uint64_t)len * IK2_H64_P1;

    while (p + 4 <= end) {
        uint64_t t = (uint64_t)load_u32_le(p);
        h1 ^= t * IK2_H64_P2;
        h1 = rotl64(h1, 27) * IK2_H64_P1;
        h2 ^= (t + IK2_H64_P5) * IK2_H64_P3;
        h2 = rotl64(h2, 31) * IK2_H64_P4;
        p += 4;
    }

    h1 = h64_avalanche(h1);
    h2 = h64_avalanche(h2);

    uint64_t nh = splitmix64_mix(*chain_hi ^ h1 ^ (*chain_lo >> 17));
    uint64_t nl = splitmix64_mix(*chain_lo ^ h2 ^ (nh << 13));
    *chain_hi = nh;
    *chain_lo = nl;
}

void ik2_pfx_merkle128_v2(const uint32_t *tokens,
                          uint32_t n_tokens,
                          uint64_t model_fingerprint,
                          uint64_t *hi_out,
                          uint64_t *lo_out) {
    uint64_t hi = 0ULL, lo = 0ULL;
    merkle_init_root(model_fingerprint, &hi, &lo);

    if (tokens != NULL && n_tokens > 0u) {
        uint32_t pos     = 0u;
        uint32_t blk_idx = 0u;
        while (pos < n_tokens) {
            uint32_t rem = n_tokens - pos;
            uint32_t cnt = (rem < IK2_PFX_BLOCK_TOKENS) ? rem : IK2_PFX_BLOCK_TOKENS;
            merkle_step_block(&hi, &lo, tokens + pos, cnt, blk_idx);
            pos += cnt;
            blk_idx++;
        }
    }

    if (hi_out) *hi_out = hi;
    if (lo_out) *lo_out = lo;
}

static void merkle_compute_chain(const uint32_t *tokens,
                                 uint32_t n_tokens,
                                 uint64_t model_fingerprint,
                                 uint64_t *blk_hi_1idx,
                                 uint64_t *blk_lo_1idx,
                                 uint64_t *tip_hi_out,
                                 uint64_t *tip_lo_out) {
    uint64_t hi = 0ULL, lo = 0ULL;
    merkle_init_root(model_fingerprint, &hi, &lo);

    uint32_t full_blocks = n_tokens / IK2_PFX_BLOCK_TOKENS;
    for (uint32_t b = 0; b < full_blocks; ++b) {
        merkle_step_block(&hi, &lo, tokens + b * IK2_PFX_BLOCK_TOKENS, IK2_PFX_BLOCK_TOKENS, b);
        if (blk_hi_1idx) blk_hi_1idx[b + 1u] = hi;
        if (blk_lo_1idx) blk_lo_1idx[b + 1u] = lo;
    }

    uint32_t rem = n_tokens - full_blocks * IK2_PFX_BLOCK_TOKENS;
    if (rem > 0u) {
        merkle_step_block(&hi, &lo, tokens + full_blocks * IK2_PFX_BLOCK_TOKENS, rem, full_blocks);
    }
    if (tip_hi_out) *tip_hi_out = hi;
    if (tip_lo_out) *tip_lo_out = lo;
}

static bool resolve_dflash_ring(const ik2_pfx_bind_t *bind,
                                uint32_t *cap_out,
                                uint32_t *planes_out,
                                uint32_t *stride_slots_out,
                                uint32_t *tok_bytes_out) {
    if (!bind || !bind->dflash_kv || bind->dflash_kv_bytes == 0u || bind->dflash_kv_cap == 0u) {
        return false;
    }
    uint32_t cap          = bind->dflash_kv_cap;
    uint32_t planes       = bind->dflash_kv_planes ? bind->dflash_kv_planes : 10u;
    uint32_t stride_slots = bind->dflash_kv_stride_slots ? bind->dflash_kv_stride_slots : cap;
    if (stride_slots < cap || planes == 0u) return false;

    uint32_t tok_bytes = bind->dflash_tok_bytes;
    if (tok_bytes == 0u) {
        size_t denom = (size_t)planes * (size_t)stride_slots;
        if (denom == 0u || (bind->dflash_kv_bytes % denom) != 0u) return false;
        size_t tb = bind->dflash_kv_bytes / denom;
        if (tb == 0u || tb > (size_t)UINT32_MAX) return false;
        tok_bytes = (uint32_t)tb;
    }

    size_t used = (size_t)planes * (size_t)stride_slots * (size_t)tok_bytes;
    if (used == 0u || used > bind->dflash_kv_bytes) return false;

    *cap_out          = cap;
    *planes_out       = planes;
    *stride_slots_out = stride_slots;
    *tok_bytes_out    = tok_bytes;
    return true;
}

static uint64_t compute_layout_fingerprint(const ik2_pfx_bind_t *bind) {
    uint64_t buf[IK2_NUM_VIRT_LAYERS + 3u];
    size_t n = 0u;
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        buf[n++] = ((uint64_t)bind->vl[vl].kv_cap << 1) |
                   (bind->vl[vl].is_full_attn ? 1ULL : 0ULL);
    }
    buf[n++] = (uint64_t)bind->dflash_kv_bytes ^ ((uint64_t)bind->loop_passes * 0x517CC1B727220A95ULL);

    uint32_t df_cap = 0, df_pl = 0, df_str = 0, df_tb = 0;
    if (resolve_dflash_ring(bind, &df_cap, &df_pl, &df_str, &df_tb)) {
        buf[n++] = ((uint64_t)df_cap << 32) | (uint64_t)df_pl;
        buf[n++] = ((uint64_t)df_str << 32) | (uint64_t)df_tb;
    }
    return ik2_hash64_span(buf, n * sizeof(uint64_t), 0x494B324C41594F55ULL);
}

static uint64_t compute_bind_ptr_fingerprint(const ik2_pfx_bind_t *bind) {
    uintptr_t ptrs[IK2_NUM_VIRT_LAYERS * 7u + 1u];
    size_t n = 0u;
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn && vb->slab_cpus != NULL) {
            ptrs[n++] = (uintptr_t)vb->slab_cpus;
            ptrs[n++] = (vb->slab_count > 0u) ? (uintptr_t)vb->slab_cpus[0] : (uintptr_t)0u;
            ptrs[n++] = ((uintptr_t)vb->full_layer_idx << 16) ^ (uintptr_t)vb->slab_tokens;
        } else {
            ptrs[n++] = (uintptr_t)vb->k_cache;
            ptrs[n++] = (uintptr_t)vb->v_cache;
            ptrs[n++] = (uintptr_t)vb->kv_scale;
        }
        ptrs[n++] = (uintptr_t)vb->attn_sconv;
        ptrs[n++] = (uintptr_t)vb->mlp_sconv;
        ptrs[n++] = (uintptr_t)vb->k_sconv;
        ptrs[n++] = (uintptr_t)vb->v_sconv;
    }
    ptrs[n++] = (uintptr_t)bind->dflash_kv;
    return ik2_hash64_span(ptrs, n * sizeof(uintptr_t), 0x494B325054524650ULL);
}

uint64_t ik2_prefix_bind_fingerprint(const ik2_pfx_bind_t *bind) {
    if (!bind) return 0ULL;
    return splitmix64_mix(bind->model_fingerprint ^ compute_layout_fingerprint(bind));
}

static int validate_bind(const ik2_pfx_bind_t *bind, uint32_t n_tokens_for_bounds) {
    if (!bind) return -EINVAL;
    if (bind->dflash_kv_bytes > 0u && bind->dflash_kv == NULL) return -EINVAL;

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (!vb->attn_sconv || !vb->mlp_sconv || !vb->k_sconv || !vb->v_sconv) {
            return -EINVAL;
        }
        if (vb->kv_cap == 0u) return -EINVAL;
        if (vb->is_full_attn && n_tokens_for_bounds > vb->kv_cap) return -EINVAL;
        if (vb->is_full_attn && vb->slab_cpus != NULL) {
            if (vb->slab_tokens == 0u || vb->num_full_layers == 0u ||
                vb->full_layer_idx >= vb->num_full_layers) {
                return -EINVAL;
            }
            uint32_t need_slabs = (n_tokens_for_bounds + vb->slab_tokens - 1u) / vb->slab_tokens;
            if (need_slabs > vb->slab_count) return -EINVAL;
            for (uint32_t s = 0u; s < need_slabs; ++s) {
                if (!vb->slab_cpus[s]) return -EINVAL;
            }
        } else {
            if (!vb->k_cache || !vb->v_cache || !vb->kv_scale) {
                return -EINVAL;
            }
        }
    }
    return 0;
}

/* ============================================================================
 * 4. Segment Layout Planners & 32-Slot-Aligned Bucket Span Geometry
 * ============================================================================ */

typedef struct {
    uint8_t *ptr;
    size_t   file_off;
    size_t   len;
} ik2_pfx_seg_t;

typedef struct {
    ik2_pfx_seg_t segs[IK2_PFX_MAX_SEGS];
    size_t        n_segs;
    size_t        hot_sconv_bytes;
    size_t        hot_delta_bytes;
    size_t        payload_bytes;
    size_t        swa_layer_off[IK2_NUM_VIRT_LAYERS];
    uint32_t      swa_layer_live[IK2_NUM_VIRT_LAYERS];
    size_t        dflash_off;
    bool          has_dflash_ring;
    uint32_t      df_cap;
    uint32_t      df_planes;
    uint32_t      df_stride_slots;
    uint32_t      df_tok_bytes;
} ik2_pfx_plan_t;

/*
 * Align bucket slot span to 32 tokens whenever 32-aligned buckets fit inside
 * `num_buckets`, eliminating cross-bucket straddling on 64-token block rewinds!
 */
static inline uint32_t bucket_slot_span(uint32_t total_slots, uint32_t num_buckets) {
    if (total_slots == 0u) return 1u;
    uint32_t raw = (total_slots + num_buckets - 1u) / num_buckets;
    uint32_t aligned32 = (raw + 31u) & ~31u;
    if (aligned32 > 0u && (uint64_t)aligned32 * (uint64_t)num_buckets >= (uint64_t)total_slots) {
        return aligned32;
    }
    return raw ? raw : 1u;
}

static inline void plan_append_seg(ik2_pfx_plan_t *plan, void *ptr, size_t len) {
    if (len == 0u) return;
    uint8_t *p   = (uint8_t *)ptr;
    size_t   off = plan->payload_bytes;

    if (plan->n_segs > 0u) {
        ik2_pfx_seg_t *prev = &plan->segs[plan->n_segs - 1u];
        if (prev->ptr + prev->len == p && prev->file_off + prev->len == off) {
            prev->len += len;
            plan->payload_bytes += len;
            return;
        }
    }

    if (plan->n_segs >= IK2_PFX_MAX_SEGS) {
        abort();
    }
    ik2_pfx_seg_t *s = &plan->segs[plan->n_segs++];
    s->ptr      = p;
    s->file_off = off;
    s->len      = len;
    plan->payload_bytes += len;
}

static void plan_append_sparse_full_kv_range(ik2_pfx_plan_t *plan,
                                             const ik2_pfx_vlayer_bind_t *vb,
                                             uint32_t tok_begin,
                                             uint32_t tok_count) {
    if (tok_count == 0u) return;
    const uint32_t tok_end = tok_begin + tok_count;
    const size_t k_slice   = (size_t)vb->slab_tokens * (size_t)IK2_HEAD_DIM;
    const size_t s_slice   = (size_t)vb->slab_tokens * 2u * sizeof(float);
    const size_t n_fh      = (size_t)vb->num_full_layers * (size_t)IK2_KV_HEADS;
    const size_t v_base_bo = n_fh * k_slice;
    const size_t s_base_bo = 2u * n_fh * k_slice;

    for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
        const size_t idx = (size_t)vb->full_layer_idx * (size_t)IK2_KV_HEADS + (size_t)h;
        for (uint32_t t = tok_begin; t < tok_end; ) {
            uint32_t s = t / vb->slab_tokens;
            uint32_t r = t % vb->slab_tokens;
            uint32_t rem = vb->slab_tokens - r;
            uint32_t chunk = (tok_end - t < rem) ? (tok_end - t) : rem;
            uint8_t *p = (uint8_t *)vb->slab_cpus[s] + idx * k_slice + (size_t)r * (size_t)IK2_HEAD_DIM;
            plan_append_seg(plan, p, (size_t)chunk * (size_t)IK2_HEAD_DIM);
            t += chunk;
        }
    }
    for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
        const size_t idx = (size_t)vb->full_layer_idx * (size_t)IK2_KV_HEADS + (size_t)h;
        for (uint32_t t = tok_begin; t < tok_end; ) {
            uint32_t s = t / vb->slab_tokens;
            uint32_t r = t % vb->slab_tokens;
            uint32_t rem = vb->slab_tokens - r;
            uint32_t chunk = (tok_end - t < rem) ? (tok_end - t) : rem;
            uint8_t *p = (uint8_t *)vb->slab_cpus[s] + v_base_bo + idx * k_slice + (size_t)r * (size_t)IK2_HEAD_DIM;
            plan_append_seg(plan, p, (size_t)chunk * (size_t)IK2_HEAD_DIM);
            t += chunk;
        }
    }
    for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
        const size_t idx = (size_t)vb->full_layer_idx * (size_t)IK2_KV_HEADS + (size_t)h;
        for (uint32_t t = tok_begin; t < tok_end; ) {
            uint32_t s = t / vb->slab_tokens;
            uint32_t r = t % vb->slab_tokens;
            uint32_t rem = vb->slab_tokens - r;
            uint32_t chunk = (tok_end - t < rem) ? (tok_end - t) : rem;
            uint8_t *p = (uint8_t *)vb->slab_cpus[s] + s_base_bo + idx * s_slice + (size_t)r * 2u * sizeof(float);
            plan_append_seg(plan, p, (size_t)chunk * 2u * sizeof(float));
            t += chunk;
        }
    }
}

static void plan_append_layer_kv(ik2_pfx_plan_t *plan,
                                 const ik2_pfx_vlayer_bind_t *vb,
                                 uint32_t live) {
    if (vb->is_full_attn && vb->slab_cpus != NULL) {
        plan_append_sparse_full_kv_range(plan, vb, 0u, live);
        return;
    }
    const size_t k_head_stride = (size_t)vb->kv_cap * (size_t)IK2_HEAD_DIM;
    const size_t s_head_stride = (size_t)vb->kv_cap * 2u * sizeof(float);
    const size_t k_live_bytes  = (size_t)live * (size_t)IK2_HEAD_DIM;
    const size_t s_live_bytes  = (size_t)live * 2u * sizeof(float);

    if (live == vb->kv_cap) {
        plan_append_seg(plan, vb->k_cache,  (size_t)IK2_KV_HEADS * k_live_bytes);
        plan_append_seg(plan, vb->v_cache,  (size_t)IK2_KV_HEADS * k_live_bytes);
        plan_append_seg(plan, vb->kv_scale, (size_t)IK2_KV_HEADS * s_live_bytes);
    } else {
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->k_cache + (size_t)h * k_head_stride, k_live_bytes);
        }
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->v_cache + (size_t)h * k_head_stride, k_live_bytes);
        }
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->kv_scale + (size_t)h * s_head_stride, s_live_bytes);
        }
    }
}

static void build_plan_v2(ik2_pfx_plan_t *plan,
                          const ik2_pfx_bind_t *bind,
                          uint32_t n_tokens) {
    memset(plan, 0, sizeof(*plan));
    const size_t h_sconv_bytes = 3u * (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t k_sconv_bytes = 3u * (size_t)(IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float);

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        plan_append_seg(plan, vb->attn_sconv, h_sconv_bytes);
        plan_append_seg(plan, vb->mlp_sconv,  h_sconv_bytes);
        plan_append_seg(plan, vb->k_sconv,    k_sconv_bytes);
        plan_append_seg(plan, vb->v_sconv,    k_sconv_bytes);
    }
    plan->hot_sconv_bytes = plan->payload_bytes;

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn) continue;
        uint32_t live = (n_tokens < vb->kv_cap) ? n_tokens : vb->kv_cap;
        plan->swa_layer_off[vl]  = plan->payload_bytes;
        plan->swa_layer_live[vl] = live;
        plan_append_layer_kv(plan, vb, live);
    }

    plan->dflash_off = plan->payload_bytes;
    if (bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u) {
        plan_append_seg(plan, bind->dflash_kv, bind->dflash_kv_bytes);
        plan->has_dflash_ring = resolve_dflash_ring(bind,
                                                    &plan->df_cap,
                                                    &plan->df_planes,
                                                    &plan->df_stride_slots,
                                                    &plan->df_tok_bytes);
    }
    plan->hot_delta_bytes = plan->payload_bytes;

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (!vb->is_full_attn) continue;
        plan_append_layer_kv(plan, vb, n_tokens);
    }
}

static void build_plan_v1(ik2_pfx_plan_t *plan,
                          const ik2_pfx_bind_t *bind,
                          uint32_t n_tokens) {
    memset(plan, 0, sizeof(*plan));
    const size_t h_sconv_bytes = 3u * (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t k_sconv_bytes = 3u * (size_t)(IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float);

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        uint32_t live = vb->is_full_attn ? n_tokens : ((n_tokens < vb->kv_cap) ? n_tokens : vb->kv_cap);
        plan_append_layer_kv(plan, vb, live);
        plan_append_seg(plan, vb->attn_sconv, h_sconv_bytes);
        plan_append_seg(plan, vb->mlp_sconv,  h_sconv_bytes);
        plan_append_seg(plan, vb->k_sconv,    k_sconv_bytes);
        plan_append_seg(plan, vb->v_sconv,    k_sconv_bytes);
    }
    if (bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u) {
        plan_append_seg(plan, bind->dflash_kv, bind->dflash_kv_bytes);
    }
}

static size_t find_first_seg(const ik2_pfx_plan_t *plan, size_t byte_off) {
    size_t lo = 0u, hi = plan->n_segs;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (plan->segs[mid].file_off + plan->segs[mid].len <= byte_off) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

/* ============================================================================
 * 5. Header Integrity, Parallel Stripe & Bucket Hashing, and Parallel Copy
 * ============================================================================ */

static uint64_t compute_header_mac_v2(const ik2_pfx_hdr_v2_t *hdr) {
    return ik2_hash64_span(hdr, offsetof(ik2_pfx_hdr_v2_t, header_mac), IK2_SEED_HDR_MAC);
}

static uint64_t fold_stripe_root(const uint64_t stripe_hashes[IK2_PFX_NUM_STRIPES],
                                 uint64_t payload_bytes) {
    return ik2_hash64_span(stripe_hashes, IK2_PFX_NUM_STRIPES * sizeof(uint64_t),
                           IK2_SEED_ROOT_FOLD ^ payload_bytes);
}

static inline void stripe_bounds(size_t total_bytes, uint32_t stripe_idx,
                                 uint32_t num_stripes, size_t *b_out, size_t *e_out) {
    size_t q = total_bytes / (size_t)num_stripes;
    size_t r = total_bytes % (size_t)num_stripes;
    *b_out = q * (size_t)stripe_idx + (r * (size_t)stripe_idx) / (size_t)num_stripes;
    *e_out = q * (size_t)(stripe_idx + 1u) + (r * (size_t)(stripe_idx + 1u)) / (size_t)num_stripes;
}

static uint64_t hash_plan_range_src(const ik2_pfx_plan_t *plan,
                                    size_t range_begin,
                                    size_t range_end,
                                    uint64_t seed) {
    ik2_hash64_state_t st;
    ik2_hash64_init(&st, seed);
    if (range_begin >= range_end) return ik2_hash64_digest(&st);

    size_t idx = find_first_seg(plan, range_begin);
    size_t cur = range_begin;
    while (cur < range_end && idx < plan->n_segs) {
        const ik2_pfx_seg_t *seg = &plan->segs[idx];
        size_t seg_off = cur - seg->file_off;
        size_t avail   = seg->len - seg_off;
        size_t take    = (range_end - cur < avail) ? (range_end - cur) : avail;
        ik2_hash64_update(&st, seg->ptr + seg_off, take);
        cur += take;
        idx++;
    }
    return ik2_hash64_digest(&st);
}

static uint64_t compute_swa_bucket_hash(const ik2_pfx_plan_t *plan,
                                        const ik2_pfx_bind_t *bind,
                                        const uint8_t *mmap_payload,
                                        uint32_t b,
                                        size_t *bytes_hashed_out) {
    ik2_hash64_state_t st;
    ik2_hash64_init(&st, IK2_SEED_SWA_BKT ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL));
    size_t total = 0u;

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn) continue;

        uint32_t live = plan->swa_layer_live[vl];
        if (live == 0u) continue;
        uint32_t span = bucket_slot_span(live, IK2_PFX_SWA_BUCKETS);
        uint32_t s_lo = b * span;
        if (s_lo >= live) continue;
        uint32_t s_hi = s_lo + span;
        if (s_hi > live) s_hi = live;
        size_t cnt = (size_t)(s_hi - s_lo);

        size_t k_bytes = cnt * (size_t)IK2_HEAD_DIM;
        size_t s_bytes = cnt * 2u * sizeof(float);

        if (mmap_payload != NULL) {
            size_t base_k = plan->swa_layer_off[vl];
            size_t base_v = base_k + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
            size_t base_s = base_v + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                size_t ko = base_k + ((size_t)h * (size_t)live + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                size_t vo = base_v + ((size_t)h * (size_t)live + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                size_t so = base_s + ((size_t)h * (size_t)live + (size_t)s_lo) * 2u * sizeof(float);
                ik2_hash64_update(&st, mmap_payload + ko, k_bytes);
                ik2_hash64_update(&st, mmap_payload + vo, k_bytes);
                ik2_hash64_update(&st, mmap_payload + so, s_bytes);
            }
        } else {
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                const uint8_t *kp = (uint8_t *)vb->k_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                const uint8_t *vp = (uint8_t *)vb->v_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                const uint8_t *sp = (const uint8_t *)vb->kv_scale +
                                    ((size_t)h * (size_t)vb->kv_cap + (size_t)s_lo) * 2u * sizeof(float);
                ik2_hash64_update(&st, kp, k_bytes);
                ik2_hash64_update(&st, vp, k_bytes);
                ik2_hash64_update(&st, sp, s_bytes);
            }
        }
        total += (size_t)IK2_KV_HEADS * (2u * k_bytes + s_bytes);
    }

    if (bytes_hashed_out) *bytes_hashed_out = total;
    return ik2_hash64_digest(&st);
}

static uint64_t compute_dflash_bucket_hash(const ik2_pfx_plan_t *plan,
                                           const ik2_pfx_bind_t *bind,
                                           const uint8_t *mmap_payload,
                                           uint32_t b,
                                           size_t *bytes_hashed_out) {
    ik2_hash64_state_t st;
    ik2_hash64_init(&st, IK2_SEED_DFLASH_BKT ^ ((uint64_t)b * 0x94D049BB133111EBULL));
    size_t total = 0u;

    if (bind->dflash_kv == NULL || bind->dflash_kv_bytes == 0u) {
        if (bytes_hashed_out) *bytes_hashed_out = 0u;
        return ik2_hash64_digest(&st);
    }

    const uint8_t *base = (mmap_payload != NULL)
                              ? (mmap_payload + plan->dflash_off)
                              : (const uint8_t *)bind->dflash_kv;

    if (plan->has_dflash_ring) {
        uint32_t span = bucket_slot_span(plan->df_cap, IK2_PFX_DFLASH_BUCKETS);
        uint32_t s_lo = b * span;
        if (s_lo < plan->df_cap) {
            uint32_t s_hi = s_lo + span;
            if (s_hi > plan->df_cap) s_hi = plan->df_cap;
            size_t slice_bytes  = (size_t)(s_hi - s_lo) * (size_t)plan->df_tok_bytes;
            size_t plane_stride = (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            for (uint32_t p = 0; p < plan->df_planes; ++p) {
                const uint8_t *src = base + (size_t)p * plane_stride + (size_t)s_lo * (size_t)plan->df_tok_bytes;
                ik2_hash64_update(&st, src, slice_bytes);
                total += slice_bytes;
            }
        }
    } else {
        size_t sb = 0u, se = 0u;
        stripe_bounds(bind->dflash_kv_bytes, b, IK2_PFX_DFLASH_BUCKETS, &sb, &se);
        if (se > sb) {
            ik2_hash64_update(&st, base + sb, se - sb);
            total += (se - sb);
        }
    }

    if (bytes_hashed_out) *bytes_hashed_out = total;
    return ik2_hash64_digest(&st);
}

static uint64_t compute_dflash_pad_hash(const ik2_pfx_plan_t *plan,
                                        const ik2_pfx_bind_t *bind,
                                        const uint8_t *mmap_payload,
                                        size_t *bytes_hashed_out) {
    ik2_hash64_state_t st;
    ik2_hash64_init(&st, IK2_SEED_DFLASH_PAD);
    size_t total = 0u;

    if (bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u && plan->has_dflash_ring) {
        const uint8_t *base = (mmap_payload != NULL)
                                  ? (mmap_payload + plan->dflash_off)
                                  : (const uint8_t *)bind->dflash_kv;
        if (plan->df_stride_slots > plan->df_cap) {
            size_t pad_b        = (size_t)(plan->df_stride_slots - plan->df_cap) * (size_t)plan->df_tok_bytes;
            size_t plane_stride = (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            for (uint32_t p = 0; p < plan->df_planes; ++p) {
                const uint8_t *src = base + (size_t)p * plane_stride + (size_t)plan->df_cap * (size_t)plan->df_tok_bytes;
                ik2_hash64_update(&st, src, pad_b);
                total += pad_b;
            }
        }
        size_t ring_used = (size_t)plan->df_planes * (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
        if (ring_used < bind->dflash_kv_bytes) {
            size_t tail = bind->dflash_kv_bytes - ring_used;
            ik2_hash64_update(&st, base + ring_used, tail);
            total += tail;
        }
    }

    if (bytes_hashed_out) *bytes_hashed_out = total;
    return ik2_hash64_digest(&st);
}

typedef struct {
    const ik2_pfx_plan_t *plan;
    const ik2_pfx_bind_t *bind;
    ik2_pfx_hdr_v2_t     *hdr;
} ik2_save_hash_ctx_t;

static void save_hash_worker(void *vctx, uint32_t task_idx) {
    ik2_save_hash_ctx_t *ctx = (ik2_save_hash_ctx_t *)vctx;
    const uint32_t b_sconv = IK2_PFX_NUM_STRIPES;
    const uint32_t b_swa   = b_sconv + 1u;
    const uint32_t b_df    = b_swa + IK2_PFX_SWA_BUCKETS;
    const uint32_t b_dfpad = b_df + IK2_PFX_DFLASH_BUCKETS;

    if (task_idx < b_sconv) {
        size_t sb = 0u, se = 0u;
        stripe_bounds(ctx->plan->payload_bytes, task_idx, IK2_PFX_NUM_STRIPES, &sb, &se);
        uint64_t seed = IK2_SEED_STRIPE ^ ((uint64_t)task_idx * 0x9E3779B97F4A7C15ULL);
        ctx->hdr->stripe_hashes[task_idx] = hash_plan_range_src(ctx->plan, sb, se, seed);
    } else if (task_idx == b_sconv) {
        ctx->hdr->hot_sconv_hash = hash_plan_range_src(ctx->plan, 0u, ctx->plan->hot_sconv_bytes, IK2_SEED_SCONV);
    } else if (task_idx < b_df) {
        uint32_t b = task_idx - b_swa;
        ctx->hdr->swa_bucket_hashes[b] = compute_swa_bucket_hash(ctx->plan, ctx->bind, NULL, b, NULL);
    } else if (task_idx < b_dfpad) {
        uint32_t b = task_idx - b_df;
        ctx->hdr->dflash_bucket_hashes[b] = compute_dflash_bucket_hash(ctx->plan, ctx->bind, NULL, b, NULL);
    } else {
        ctx->hdr->dflash_pad_hash = compute_dflash_pad_hash(ctx->plan, ctx->bind, NULL, NULL);
    }
}

typedef struct {
    const uint8_t          *payload_base;
    size_t                  payload_bytes;
    const ik2_pfx_hdr_v2_t *hdr;
    atomic_int              any_bad;
} ik2_verify_stripes_ctx_t;

static void verify_stripe_worker(void *vctx, uint32_t stripe_idx) {
    ik2_verify_stripes_ctx_t *ctx = (ik2_verify_stripes_ctx_t *)vctx;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;

    size_t sb = 0u, se = 0u;
    stripe_bounds(ctx->payload_bytes, stripe_idx, IK2_PFX_NUM_STRIPES, &sb, &se);
    uint64_t seed = IK2_SEED_STRIPE ^ ((uint64_t)stripe_idx * 0x9E3779B97F4A7C15ULL);
    uint64_t got  = ik2_hash64_span(ctx->payload_base + sb, se - sb, seed);
    if (got != ctx->hdr->stripe_hashes[stripe_idx]) {
        atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
    }
}

typedef struct {
    const ik2_pfx_plan_t *plan;
    const uint8_t        *payload_base;
    uint32_t              num_chunks;
} ik2_scatter_copy_ctx_t;

static void scatter_copy_worker(void *vctx, uint32_t chunk_idx) {
    const ik2_scatter_copy_ctx_t *ctx = (const ik2_scatter_copy_ctx_t *)vctx;
    size_t cb = 0u, ce = 0u;
    stripe_bounds(ctx->plan->payload_bytes, chunk_idx, ctx->num_chunks, &cb, &ce);
    if (cb >= ce) return;

    size_t idx = find_first_seg(ctx->plan, cb);
    size_t cur = cb;
    while (cur < ce && idx < ctx->plan->n_segs) {
        const ik2_pfx_seg_t *seg = &ctx->plan->segs[idx];
        size_t seg_off = cur - seg->file_off;
        size_t avail   = seg->len - seg_off;
        size_t take    = (ce - cur < avail) ? (ce - cur) : avail;
        memcpy(seg->ptr + seg_off, ctx->payload_base + cur, take);
        cur += take;
        idx++;
    }
}

typedef struct {
    const ik2_pfx_plan_t *plan;
    int                   fd;
    size_t                hdr_bytes;
    uint32_t              num_chunks;
    atomic_int            any_bad;
} ik2_pread_scatter_ctx_t;

static void pread_scatter_copy_worker(void *vctx, uint32_t chunk_idx) {
    ik2_pread_scatter_ctx_t *ctx = (ik2_pread_scatter_ctx_t *)vctx;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;
    size_t cb = 0u, ce = 0u;
    stripe_bounds(ctx->plan->payload_bytes, chunk_idx, ctx->num_chunks, &cb, &ce);
    if (cb >= ce) return;

    size_t idx = find_first_seg(ctx->plan, cb);
    size_t cur = cb;
    while (cur < ce && idx < ctx->plan->n_segs) {
        const ik2_pfx_seg_t *seg = &ctx->plan->segs[idx];
        size_t seg_off = cur - seg->file_off;
        size_t avail   = seg->len - seg_off;
        size_t take    = (ce - cur < avail) ? (ce - cur) : avail;
        uint8_t *dst   = seg->ptr + seg_off;
        size_t done    = 0u;
        while (done < take) {
            ssize_t nr = pread(ctx->fd, dst + done, take - done, (off_t)(ctx->hdr_bytes + cur + done));
            if (nr < 0) {
                if (errno == EINTR) continue;
                atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
                return;
            }
            if (nr == 0) {
                atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
                return;
            }
            done += (size_t)nr;
        }
        cur += take;
        idx++;
    }
}

/* ============================================================================
 * 6. Atomic File Save (IK2PFX02) with Self-Healing Overwrite
 * ============================================================================ */

static void format_snapshot_path(char *out, size_t cap,
                                 const char *cache_dir,
                                 uint32_t n_tokens,
                                 uint64_t hi, uint64_t lo) {
    (void)snprintf(out, cap, "%s/ik2pfx_%u_%016" PRIx64 "%016" PRIx64 ".bin",
                   cache_dir, n_tokens, hi, lo);
}

static int writev_all(int fd, struct iovec *iov, size_t n_iov) {
    size_t idx = 0u;
    while (idx < n_iov) {
        size_t batch = n_iov - idx;
        if (batch > IK2_PFX_IOV_CHUNK) batch = IK2_PFX_IOV_CHUNK;

        ssize_t nw = writev(fd, iov + idx, (int)batch);
        if (nw < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (nw == 0) return -EIO;

        size_t rem = (size_t)nw;
        while (rem > 0u && idx < n_iov) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx].iov_len;
                idx++;
            } else {
                iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                iov[idx].iov_len -= rem;
                rem = 0u;
            }
        }
    }
    return 0;
}

typedef struct {
    int        fd;
    uint8_t   *dst;
    size_t     total_sz;
    uint32_t   num_chunks;
    atomic_int any_bad;
} ik2_pread_blob_ctx_t;

static void pread_blob_worker(void *arg, uint32_t idx) {
    ik2_pread_blob_ctx_t *ctx = (ik2_pread_blob_ctx_t *)arg;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;
    size_t b = 0u, e = 0u;
    stripe_bounds(ctx->total_sz, idx, ctx->num_chunks, &b, &e);
    size_t cur = b;
    while (cur < e) {
        size_t want = e - cur;
        if (want > (16ull * 1024ull * 1024ull)) want = (16ull * 1024ull * 1024ull);
        ssize_t nr = pread(ctx->fd, ctx->dst + cur, want, (off_t)cur);
        if (nr < 0) {
            if (errno == EINTR) continue;
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
            return;
        }
        if (nr == 0) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
            return;
        }
        cur += (size_t)nr;
    }
}

/* Reads entire snapshot into SIGBUS-immune MAP_ANONYMOUS pages via 4-thread parallel pread() */
static void *map_snapshot_anonymous_pread(int fd, size_t map_sz) {
    void *anon = malloc(map_sz > 0u ? map_sz : 1u);
    if (!anon) return NULL;
    bool use_par = (map_sz >= IK2_PFX_PARALLEL_MIN_BYTES);
    uint32_t chunks = use_par ? IK2_PFX_NUM_STRIPES : 1u;
    ik2_pread_blob_ctx_t pctx = {
        .fd         = fd,
        .dst        = (uint8_t *)anon,
        .total_sz   = map_sz,
        .num_chunks = chunks
    };
    atomic_init(&pctx.any_bad, 0);
    pool_run_tasks(chunks, use_par, pread_blob_worker, &pctx);
    if (atomic_load_explicit(&pctx.any_bad, memory_order_relaxed) != 0) {
        free(anon);
        return NULL;
    }
    return anon;
}

typedef struct {
    int                     fd;
    size_t                  payload_bytes;
    const ik2_pfx_hdr_v2_t *hdr;
    atomic_int              any_bad;
} ik2_pread_verify_ctx_t;

static void pread_verify_stripe_worker(void *arg, uint32_t s) {
    ik2_pread_verify_ctx_t *ctx = (ik2_pread_verify_ctx_t *)arg;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;
    size_t b = 0u, e = 0u;
    stripe_bounds(ctx->payload_bytes, s, IK2_PFX_NUM_STRIPES, &b, &e);
    ik2_hash64_state_t st;
    ik2_hash64_init(&st, IK2_SEED_STRIPE ^ ((uint64_t)s * 0x9E3779B97F4A7C15ULL));
    uint8_t buf[65536];
    size_t cur = b;
    while (cur < e) {
        size_t want = (e - cur < sizeof(buf)) ? (e - cur) : sizeof(buf);
        ssize_t nr = pread(ctx->fd, buf, want, (off_t)(sizeof(ik2_pfx_hdr_v2_t) + cur));
        if (nr < 0) {
            if (errno == EINTR) continue;
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
            return;
        }
        if ((size_t)nr == 0u) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
            return;
        }
        ik2_hash64_update(&st, buf, (size_t)nr);
        cur += (size_t)nr;
    }
    if (ik2_hash64_digest(&st) != ctx->hdr->stripe_hashes[s]) {
        atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
    }
}

static bool valid_dflash_ctx_v2(const ik2_pfx_hdr_v2_t *hdr) {
    if (hdr->dflash_ctx_len > hdr->n_tokens) return false;
    if ((hdr->flags & IK2_PFX_FLAG_HAS_DFLASH) == 0u && hdr->dflash_ctx_len != 0u) return false;
    if (hdr->dflash_kv_cap > 0u && hdr->dflash_ctx_len > hdr->dflash_kv_cap) return false;
    return true;
}

static bool existing_v2_snapshot_valid_header(const char *path,
                                              uint32_t n_tokens,
                                              uint64_t hi,
                                              uint64_t lo,
                                              uint64_t model_fp,
                                              uint64_t layout_fp,
                                              size_t want_payload) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 ||
        (size_t)st.st_size != sizeof(ik2_pfx_hdr_v2_t) + want_payload) {
        close(fd);
        (void)unlink(path);
        return false;
    }

    ik2_pfx_hdr_v2_t hdr;
    ssize_t nr = pread(fd, &hdr, sizeof(hdr), 0);
    if (nr != (ssize_t)sizeof(hdr) ||
        memcmp(hdr.magic, IK2_PFX_MAGIC_V2, 8) != 0 ||
        hdr.version != IK2_PFX_VERSION || hdr.num_virt_layers != IK2_NUM_VIRT_LAYERS ||
        hdr.num_stripes != IK2_PFX_NUM_STRIPES || hdr.n_tokens != n_tokens ||
        hdr.merkle_hi != hi || hdr.merkle_lo != lo ||
        hdr.model_fingerprint != model_fp || hdr.layout_fingerprint != layout_fp ||
        hdr.payload_bytes != (uint64_t)want_payload ||
        !valid_dflash_ctx_v2(&hdr) ||
        hdr.header_mac != compute_header_mac_v2(&hdr) ||
        hdr.payload_checksum != fold_stripe_root(hdr.stripe_hashes, hdr.payload_bytes)) {
        close(fd);
        (void)unlink(path);
        return false;
    }

    /* Full 8-stripe payload integrity check via SIGBUS-proof parallel pread() so save self-heals bit-rot! */
    ik2_pread_verify_ctx_t pv = {
        .fd            = fd,
        .payload_bytes = want_payload,
        .hdr           = &hdr
    };
    atomic_init(&pv.any_bad, 0);
    pool_run_tasks(IK2_PFX_NUM_STRIPES, (want_payload >= IK2_PFX_PARALLEL_MIN_BYTES),
                   pread_verify_stripe_worker, &pv);
    close(fd);
    if (atomic_load_explicit(&pv.any_bad, memory_order_relaxed) != 0) {
        (void)unlink(path);
        return false;
    }
    return true;
}

typedef struct {
    char     path[PATH_MAX];
    uint64_t size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
} ik2_pfx_quota_ent_t;

static int pfx_quota_ent_cmp(const void *a, const void *b) {
    const ik2_pfx_quota_ent_t *ea = (const ik2_pfx_quota_ent_t *)a;
    const ik2_pfx_quota_ent_t *eb = (const ik2_pfx_quota_ent_t *)b;
    if (ea->mtime_sec != eb->mtime_sec) return (ea->mtime_sec < eb->mtime_sec) ? -1 : 1;
    if (ea->mtime_nsec != eb->mtime_nsec) return (ea->mtime_nsec < eb->mtime_nsec) ? -1 : 1;
    return strcmp(ea->path, eb->path);
}

static atomic_uint_fast64_t g_pfx_max_bytes_override = UINT64_MAX;

void ik2_prefix_cache_set_max_bytes(uint64_t max_bytes) {
    atomic_store_explicit(&g_pfx_max_bytes_override, max_bytes, memory_order_release);
}

static uint64_t pfx_quota_limit_bytes(void) {
    uint64_t ov = atomic_load_explicit(&g_pfx_max_bytes_override, memory_order_acquire);
    if (ov != UINT64_MAX) return ov;
    const char *env_b = getenv("IK2_PREFIX_CACHE_MAX_BYTES");
    if (env_b && env_b[0]) {
        char *ep = NULL;
        unsigned long long v = strtoull(env_b, &ep, 10);
        if (ep && ep != env_b) return (uint64_t)v;
    }
    const char *env_mb = getenv("IK2_PREFIX_CACHE_MAX_MB");
    if (env_mb && env_mb[0]) {
        char *ep = NULL;
        unsigned long long v = strtoull(env_mb, &ep, 10);
        if (ep && ep != env_mb) {
            if (v == 0ULL) return 0ULL;
            if (v > (UINT64_MAX / (1024ULL * 1024ULL))) return UINT64_MAX;
            return (uint64_t)v * 1024ULL * 1024ULL;
        }
    }
    /* Default Steam Deck NVMe/SD safety cap: 4096 MiB (4 GiB) */
    return 4096ULL * 1024ULL * 1024ULL;
}

uint64_t ik2_prefix_cache_get_max_bytes(void) {
    return pfx_quota_limit_bytes();
}

static void pfx_enforce_disk_quota(const char *cache_dir, const char *keep_path) {
    uint64_t max_bytes = pfx_quota_limit_bytes();
    if (max_bytes == 0ULL || !cache_dir || !cache_dir[0]) return;

    DIR *dir = opendir(cache_dir);
    if (!dir) return;

    size_t cap = 64u, cnt = 0u;
    uint64_t total_bytes = 0ULL;
    ik2_pfx_quota_ent_t *ents = (ik2_pfx_quota_ent_t *)malloc(cap * sizeof(*ents));
    if (!ents) {
        closedir(dir);
        return;
    }

    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        const char *name = de->d_name;
        if (strncmp(name, "ik2pfx_", 7u) != 0 &&
            strncmp(name, "ik2memo_", 8u) != 0 &&
            strncmp(name, "ik2mod_", 7u) != 0) continue;
        size_t nlen = strlen(name);
        if (nlen < 12u || strcmp(name + nlen - 4u, ".bin") != 0) continue;

        char full[PATH_MAX];
        int nw = snprintf(full, sizeof(full), "%s/%s", cache_dir, name);
        if (nw <= 0 || (size_t)nw >= sizeof(full)) continue;

        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;

        if (cnt == cap) {
            if (cap >= 4096u) break;
            size_t ncap = cap * 2u;
            ik2_pfx_quota_ent_t *ne = (ik2_pfx_quota_ent_t *)realloc(ents, ncap * sizeof(*ents));
            if (!ne) break;
            ents = ne;
            cap = ncap;
        }
        memcpy(ents[cnt].path, full, (size_t)nw + 1u);
        ents[cnt].size       = (uint64_t)st.st_size;
        ents[cnt].mtime_sec  = (int64_t)st.st_mtim.tv_sec;
        ents[cnt].mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
        total_bytes += ents[cnt].size;
        cnt++;
    }
    closedir(dir);

    if (total_bytes > max_bytes && cnt > 1u) {
        qsort(ents, cnt, sizeof(*ents), pfx_quota_ent_cmp);
        for (size_t i = 0u; i < cnt && total_bytes > max_bytes; ++i) {
            if (keep_path && strcmp(ents[i].path, keep_path) == 0) continue;
            if (unlink(ents[i].path) == 0) {
                total_bytes = (total_bytes > ents[i].size) ? (total_bytes - ents[i].size) : 0ULL;
            }
        }
    }
    free(ents);
}

void ik2_prefix_cache_enforce_quota(const char *cache_dir, const char *keep_path) {
    pfx_enforce_disk_quota(cache_dir, keep_path);
}

int ik2_pfx_cache_save_v2(const char *cache_dir,
                          const uint32_t *tokens,
                          uint32_t n_tokens,
                          const ik2_pfx_bind_t *bind) {
    if (!cache_dir || !cache_dir[0] || !tokens || n_tokens == 0u) return -EINVAL;
    int vr = validate_bind(bind, n_tokens);
    if (vr != 0) return vr;

    if (mkdir(cache_dir, 0755) != 0 && errno != EEXIST) {
        return -errno;
    }

    ik2_pfx_plan_t *plan = (ik2_pfx_plan_t *)malloc(sizeof(ik2_pfx_plan_t));
    if (!plan) return -ENOMEM;
    build_plan_v2(plan, bind, n_tokens);

    uint64_t hi = 0ULL, lo = 0ULL;
    ik2_pfx_merkle128_v2(tokens, n_tokens, bind->model_fingerprint, &hi, &lo);
    uint64_t layout_fp = compute_layout_fingerprint(bind);

    char final_path[PATH_MAX];
    format_snapshot_path(final_path, sizeof(final_path), cache_dir, n_tokens, hi, lo);

    if (existing_v2_snapshot_valid_header(final_path, n_tokens, hi, lo,
                                          bind->model_fingerprint, layout_fp,
                                          plan->payload_bytes)) {
        free(plan);
        return 0;
    }

    ik2_pfx_hdr_v2_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, IK2_PFX_MAGIC_V2, 8);
    hdr.version          = IK2_PFX_VERSION;
    hdr.flags            = IK2_PFX_FLAG_SEGREGATED_HOT |
                           ((bind->dflash_kv && bind->dflash_kv_bytes > 0u) ? IK2_PFX_FLAG_HAS_DFLASH : 0u) |
                           (plan->has_dflash_ring ? IK2_PFX_FLAG_DFLASH_RING : 0u);
    hdr.n_tokens               = n_tokens;
    hdr.num_virt_layers        = IK2_NUM_VIRT_LAYERS;
    uint32_t save_df_ctx       = (bind->dflash_kv && bind->dflash_kv_bytes > 0u)
                                     ? ((bind->dflash_ctx_len <= n_tokens) ? bind->dflash_ctx_len : n_tokens) : 0u;
    if (plan->df_cap > 0u && save_df_ctx > plan->df_cap) save_df_ctx = plan->df_cap;
    hdr.dflash_ctx_len         = save_df_ctx;
    hdr.num_stripes            = IK2_PFX_NUM_STRIPES;
    hdr.dflash_kv_cap          = plan->df_cap;
    hdr.dflash_kv_planes       = plan->df_planes;
    hdr.dflash_kv_stride_slots = plan->df_stride_slots;
    hdr.dflash_tok_bytes       = plan->df_tok_bytes;
    hdr.merkle_hi              = hi;
    hdr.merkle_lo              = lo;
    hdr.model_fingerprint      = bind->model_fingerprint;
    hdr.layout_fingerprint     = layout_fp;
    hdr.payload_bytes          = (uint64_t)plan->payload_bytes;
    hdr.dflash_kv_bytes        = (uint64_t)bind->dflash_kv_bytes;
    hdr.hot_sconv_bytes        = (uint64_t)plan->hot_sconv_bytes;
    hdr.hot_delta_bytes        = (uint64_t)plan->hot_delta_bytes;

    ik2_save_hash_ctx_t hctx = { .plan = plan, .bind = bind, .hdr = &hdr };
    bool use_par = (plan->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);
    uint32_t total_hash_tasks = IK2_PFX_NUM_STRIPES + 1u + IK2_PFX_SWA_BUCKETS + IK2_PFX_DFLASH_BUCKETS + 1u;
    pool_run_tasks(total_hash_tasks, use_par, save_hash_worker, &hctx);

    hdr.payload_checksum = fold_stripe_root(hdr.stripe_hashes, hdr.payload_bytes);
    hdr.header_mac       = compute_header_mac_v2(&hdr);

    char tmp_path[PATH_MAX];
    int n_fmt = snprintf(tmp_path, sizeof(tmp_path), "%s/.ik2pfx_tmp_%u_%d_XXXXXX",
                         cache_dir, n_tokens, (int)getpid());
    if (n_fmt <= 0 || (size_t)n_fmt >= sizeof(tmp_path)) {
        free(plan);
        return -ENAMETOOLONG;
    }

    int fd = mkstemp(tmp_path);
    if (fd < 0) {
        int err = -errno;
        free(plan);
        return err;
    }

    size_t total_iov = 1u + plan->n_segs;
    struct iovec *iov = (struct iovec *)malloc(total_iov * sizeof(struct iovec));
    if (!iov) {
        close(fd);
        (void)unlink(tmp_path);
        free(plan);
        return -ENOMEM;
    }

    iov[0].iov_base = &hdr;
    iov[0].iov_len  = sizeof(hdr);
    for (size_t i = 0; i < plan->n_segs; ++i) {
        iov[i + 1u].iov_base = plan->segs[i].ptr;
        iov[i + 1u].iov_len  = plan->segs[i].len;
    }

    int rc = writev_all(fd, iov, total_iov);
    free(iov);
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    if (rc == 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (close(fd) != 0 && rc == 0) rc = -errno;

    if (rc != 0) {
        (void)unlink(tmp_path);
        free(plan);
        return rc;
    }

    if (rename(tmp_path, final_path) != 0) {
        rc = -errno;
        (void)unlink(tmp_path);
        free(plan);
        return rc;
    }

    pfx_enforce_disk_quota(cache_dir, final_path);
    free(plan);
    return 0;
}

/* ============================================================================
 * 7. Differential Ring Range Math & Parallel Pre-Commit Delta Restore
 * ============================================================================ */

static uint32_t compute_overwritten_ring_ranges(uint32_t target_tokens,
                                                uint32_t cur_live_tokens,
                                                uint32_t cap,
                                                uint32_t out_lo[2],
                                                uint32_t out_hi[2]) {
    if (cur_live_tokens <= target_tokens || target_tokens == 0u || cap == 0u) return 0u;

    if (target_tokens < cap) {
        if (cur_live_tokens <= cap) return 0u;
        uint32_t wrapped = cur_live_tokens - cap;
        out_lo[0] = 0u;
        out_hi[0] = (wrapped >= target_tokens) ? target_tokens : wrapped;
        return 1u;
    }

    uint32_t delta = cur_live_tokens - target_tokens;
    if (delta >= cap) {
        out_lo[0] = 0u;
        out_hi[0] = cap;
        return 1u;
    }

    uint32_t s0  = target_tokens % cap;
    uint32_t end = s0 + delta;
    if (end <= cap) {
        out_lo[0] = s0;
        out_hi[0] = end;
        return 1u;
    }

    out_lo[0] = s0;
    out_hi[0] = cap;
    out_lo[1] = 0u;
    out_hi[1] = end - cap;
    return 2u;
}

typedef struct {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         len;
} ik2_copy_op_t;

typedef struct {
    ik2_copy_op_t *ops;
    size_t         n_ops;
    size_t         cap_ops;
    size_t         total_bytes;
} ik2_copy_list_t;

static int push_copy_op(ik2_copy_list_t *list, uint8_t *dst, const uint8_t *src, size_t len) {
    size_t off = 0u;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > IK2_PFX_DELTA_OP_MAX) chunk = IK2_PFX_DELTA_OP_MAX;

        if (list->n_ops == list->cap_ops) {
            size_t new_cap = list->cap_ops ? (list->cap_ops * 2u) : 2560u;
            ik2_copy_op_t *grown = (ik2_copy_op_t *)realloc(list->ops, new_cap * sizeof(ik2_copy_op_t));
            if (!grown) return -ENOMEM;
            list->ops     = grown;
            list->cap_ops = new_cap;
        }
        list->ops[list->n_ops++] = (ik2_copy_op_t){
            .dst = dst + off,
            .src = src + off,
            .len = chunk
        };
        off += chunk;
    }
    list->total_bytes += len;
    return 0;
}

typedef struct {
    const ik2_pfx_plan_t   *plan;
    const ik2_pfx_bind_t   *bind;
    const ik2_pfx_hdr_v2_t *hdr;
    const uint8_t          *payload_base;
    uint32_t                swa_bkt_list[IK2_PFX_SWA_BUCKETS];
    uint32_t                n_swa_bkts;
    uint32_t                df_bkt_list[IK2_PFX_DFLASH_BUCKETS];
    uint32_t                n_df_bkts;
    bool                    need_df_pad;
    atomic_size_t           bytes_hashed;
    atomic_int              any_bad;
} ik2_delta_verify_ctx_t;

static void delta_verify_worker(void *vctx, uint32_t task_idx) {
    ik2_delta_verify_ctx_t *ctx = (ik2_delta_verify_ctx_t *)vctx;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;

    if (task_idx == 0u) {
        uint64_t got = ik2_hash64_span(ctx->payload_base, ctx->plan->hot_sconv_bytes, IK2_SEED_SCONV);
        atomic_fetch_add_explicit(&ctx->bytes_hashed, ctx->plan->hot_sconv_bytes, memory_order_relaxed);
        if (got != ctx->hdr->hot_sconv_hash) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
        }
        return;
    }

    uint32_t rem = task_idx - 1u;
    if (rem < ctx->n_swa_bkts) {
        uint32_t b   = ctx->swa_bkt_list[rem];
        size_t   bh  = 0u;
        uint64_t got = compute_swa_bucket_hash(ctx->plan, ctx->bind, ctx->payload_base, b, &bh);
        atomic_fetch_add_explicit(&ctx->bytes_hashed, bh, memory_order_relaxed);
        if (got != ctx->hdr->swa_bucket_hashes[b]) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
        }
        return;
    }

    rem -= ctx->n_swa_bkts;
    if (rem < ctx->n_df_bkts) {
        uint32_t b   = ctx->df_bkt_list[rem];
        size_t   bh  = 0u;
        uint64_t got = compute_dflash_bucket_hash(ctx->plan, ctx->bind, ctx->payload_base, b, &bh);
        atomic_fetch_add_explicit(&ctx->bytes_hashed, bh, memory_order_relaxed);
        if (got != ctx->hdr->dflash_bucket_hashes[b]) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
        }
        return;
    }

    if (ctx->need_df_pad) {
        size_t   bh  = 0u;
        uint64_t got = compute_dflash_pad_hash(ctx->plan, ctx->bind, ctx->payload_base, &bh);
        atomic_fetch_add_explicit(&ctx->bytes_hashed, bh, memory_order_relaxed);
        if (got != ctx->hdr->dflash_pad_hash) {
            atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
        }
    }
}

typedef struct {
    const ik2_copy_op_t *ops;
    size_t               n_ops;
    uint32_t             num_chunks;
} ik2_delta_copy_ctx_t;

static void delta_copy_worker(void *vctx, uint32_t chunk_idx) {
    const ik2_delta_copy_ctx_t *ctx = (const ik2_delta_copy_ctx_t *)vctx;
    size_t b = 0u, e = 0u;
    stripe_bounds(ctx->n_ops, chunk_idx, ctx->num_chunks, &b, &e);
    for (size_t i = b; i < e; ++i) {
        memcpy(ctx->ops[i].dst, ctx->ops[i].src, ctx->ops[i].len);
    }
}

/* ============================================================================
 * 8. Session Pinned VMA Helpers & Unified Pre-Commit mmap Restore Engine
 * ============================================================================ */

static void session_evict_pin_slot(ik2_prefix_session_t *sess, uint32_t slot) {
    if (!sess || slot >= IK2_PFX_SESSION_MAX_PINS) return;
    ik2_pfx_mmap_pin_t *pin = &sess->pins[slot];
    if (pin->in_use && pin->map != NULL) {
        free(pin->map);
    }
    memset(pin, 0, sizeof(*pin));
}

static ik2_pfx_mmap_pin_t *session_lookup_valid_pin(ik2_prefix_session_t *sess,
                                                    uint32_t n_tokens,
                                                    uint64_t hi,
                                                    uint64_t lo,
                                                    const struct stat *st,
                                                    uint32_t *slot_out) {
    if (!sess) return NULL;
    for (uint32_t i = 0; i < IK2_PFX_SESSION_MAX_PINS; ++i) {
        ik2_pfx_mmap_pin_t *pin = &sess->pins[i];
        if (!pin->in_use) continue;
        if (pin->n_tokens == n_tokens && pin->hi == hi && pin->lo == lo) {
            if (pin->dev == (uint64_t)st->st_dev &&
                pin->ino == (uint64_t)st->st_ino &&
                pin->map_sz == (size_t)st->st_size) {
                pin->lru_tick = ++sess->pin_clock;
                if (slot_out) *slot_out = i;
                return pin;
            }
            session_evict_pin_slot(sess, i);
            return NULL;
        }
    }
    return NULL;
}

static void session_insert_pin(ik2_prefix_session_t *sess,
                               uint32_t n_tokens,
                               uint64_t hi,
                               uint64_t lo,
                               const struct stat *st,
                               void *map,
                               size_t map_sz,
                               size_t alloc_sz) {
    if (!sess || !map) return;
    uint32_t victim   = 0u;
    uint64_t best_lru = UINT64_MAX;
    for (uint32_t i = 0; i < IK2_PFX_SESSION_MAX_PINS; ++i) {
        if (!sess->pins[i].in_use) {
            victim = i;
            break;
        }
        if (sess->pins[i].lru_tick < best_lru) {
            best_lru = sess->pins[i].lru_tick;
            victim   = i;
        }
    }
    session_evict_pin_slot(sess, victim);
    sess->pins[victim] = (ik2_pfx_mmap_pin_t){
        .in_use   = true,
        .n_tokens = n_tokens,
        .hi       = hi,
        .lo       = lo,
        .dev      = (uint64_t)st->st_dev,
        .ino      = (uint64_t)st->st_ino,
        .map_sz   = map_sz,
        .alloc_sz = alloc_sz,
        .map      = map,
        .lru_tick = ++sess->pin_clock
    };
}

static void release_or_pin_mapping(ik2_prefix_session_t *sess,
                                   bool from_pin,
                                   uint32_t pin_slot,
                                   bool success_keep_pin,
                                   uint32_t target_tokens,
                                   uint64_t want_hi,
                                   uint64_t want_lo,
                                   const struct stat *st,
                                   void *map,
                                   size_t map_sz,
                                   size_t alloc_sz) {
    if (from_pin) {
        if (!success_keep_pin) {
            session_evict_pin_slot(sess, pin_slot);
        }
        return;
    }
    if (success_keep_pin && sess != NULL) {
        session_insert_pin(sess, target_tokens, want_hi, want_lo, st, map, map_sz, alloc_sz);
    } else {
        free(map);
    }
}

static ik2_pfx_plan_t *acquire_plan_buf(ik2_prefix_session_t *sess, bool *own_out) {
    if (sess != NULL) {
        if (sess->scratch_plan == NULL) {
            sess->scratch_plan = malloc(sizeof(ik2_pfx_plan_t));
        }
        if (sess->scratch_plan != NULL) {
            *own_out = false;
            return (ik2_pfx_plan_t *)sess->scratch_plan;
        }
    }
    *own_out = true;
    return (ik2_pfx_plan_t *)malloc(sizeof(ik2_pfx_plan_t));
}

static int restore_from_snapshot_file(ik2_prefix_session_t *sess,
                                      const char *path,
                                      uint32_t target_tokens,
                                      uint64_t want_hi,
                                      uint64_t want_lo,
                                      uint64_t want_layout_fp,
                                      bool allow_delta,
                                      uint32_t cur_live_tokens,
                                      ik2_pfx_bind_t *bind,
                                      ik2_pfx_restore_stats_t *stats_out);

static int pread_exact_span(int fd, void *dst, size_t len, size_t file_off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0u;
    while (done < len) {
        ssize_t nr = pread(fd, p + done, len - done, (off_t)(file_off + done));
        if (nr < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (nr == 0) return -EBADMSG;
        done += (size_t)nr;
    }
    return 0;
}

static int selective_delta_tail_restore_v2(ik2_prefix_session_t *sess,
                                           int fd,
                                           const char *path,
                                           const ik2_pfx_hdr_v2_t *hdr0,
                                           uint32_t target_tokens,
                                           uint32_t cur_live_tokens,
                                           uint64_t want_hi,
                                           uint64_t want_lo,
                                           ik2_pfx_bind_t *bind,
                                           ik2_pfx_restore_stats_t *stats_out) {
    bool own_plan = false;
    ik2_pfx_plan_t *plan = acquire_plan_buf(sess, &own_plan);
    if (!plan) return -ENOMEM;
    build_plan_v2(plan, bind, target_tokens);

    if ((uint64_t)plan->payload_bytes != hdr0->payload_bytes ||
        (uint64_t)plan->hot_sconv_bytes != hdr0->hot_sconv_bytes ||
        (uint64_t)plan->hot_delta_bytes != hdr0->hot_delta_bytes) {
        if (own_plan) free(plan);
        (void)unlink(path);
        return -EBADMSG;
    }

    size_t sparse_sz = sizeof(ik2_pfx_hdr_v2_t) + plan->hot_delta_bytes;
    void *sparse_vma = NULL;
    bool own_vma = true;
    if (sess != NULL) {
        if (sess->sparse_vma == NULL || sess->sparse_vma_cap < sparse_sz) {
            if (sess->sparse_vma && sess->sparse_vma_cap > 0u) {
                munmap(sess->sparse_vma, sess->sparse_vma_cap);
            }
            void *nv = mmap(NULL, sparse_sz, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (nv == MAP_FAILED) {
                sess->sparse_vma = NULL;
                sess->sparse_vma_cap = 0u;
                if (own_plan) free(plan);
                return -ENOMEM;
            }
            sess->sparse_vma = nv;
            sess->sparse_vma_cap = sparse_sz;
        }
        sparse_vma = sess->sparse_vma;
        own_vma = false;
    } else {
        sparse_vma = mmap(NULL, sparse_sz, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sparse_vma == MAP_FAILED) {
            if (own_plan) free(plan);
            return -ENOMEM;
        }
    }
    uint8_t *payload_base = (uint8_t *)sparse_vma + sizeof(ik2_pfx_hdr_v2_t);

    /* 1. Read ONLY sconv4 slab (3.83 MiB) */
    int rc = pread_exact_span(fd, payload_base, plan->hot_sconv_bytes, sizeof(ik2_pfx_hdr_v2_t));

    ik2_copy_list_t clist;
    clist.ops         = sess ? (ik2_copy_op_t *)sess->scratch_ops : NULL;
    clist.n_ops       = 0u;
    clist.cap_ops     = sess ? sess->scratch_ops_cap : 0u;
    clist.total_bytes = 0u;

    uint64_t swa_bkt_mask = 0ULL;
    uint64_t df_bkt_mask  = 0ULL;
    bool     need_df_pad  = false;

    size_t sc_cur = 0u;
    for (size_t si = 0; si < plan->n_segs && sc_cur < plan->hot_sconv_bytes && rc == 0; ++si) {
        const ik2_pfx_seg_t *seg = &plan->segs[si];
        size_t take = plan->hot_sconv_bytes - sc_cur;
        if (take > seg->len) take = seg->len;
        rc = push_copy_op(&clist, seg->ptr, payload_base + seg->file_off, take);
        sc_cur += take;
    }

    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS && rc == 0; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn) continue;

        uint32_t r_lo[2], r_hi[2];
        uint32_t nr = compute_overwritten_ring_ranges(target_tokens, cur_live_tokens,
                                                      vb->kv_cap, r_lo, r_hi);
        if (nr == 0u) continue;

        uint32_t live = plan->swa_layer_live[vl];
        uint32_t span = bucket_slot_span(live, IK2_PFX_SWA_BUCKETS);
        size_t base_k = plan->swa_layer_off[vl];
        size_t base_v = base_k + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
        size_t base_s = base_v + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;

        for (uint32_t ri = 0; ri < nr && rc == 0; ++ri) {
            uint32_t slo = r_lo[ri], shi = r_hi[ri];
            uint32_t cnt = shi - slo;
            for (uint32_t b = slo / span; b <= (shi - 1u) / span && b < IK2_PFX_SWA_BUCKETS; ++b) {
                swa_bkt_mask |= (1ULL << b);
            }
            size_t kb = (size_t)cnt * (size_t)IK2_HEAD_DIM;
            size_t sb = (size_t)cnt * 2u * sizeof(float);
            for (uint32_t h = 0; h < IK2_KV_HEADS && rc == 0; ++h) {
                rc = push_copy_op(&clist,
                                  (uint8_t *)vb->k_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                  payload_base + base_k + ((size_t)h * (size_t)live + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                  kb);
                if (rc != 0) break;
                rc = push_copy_op(&clist,
                                  (uint8_t *)vb->v_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                  payload_base + base_v + ((size_t)h * (size_t)live + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                  kb);
                if (rc != 0) break;
                rc = push_copy_op(&clist,
                                  (uint8_t *)vb->kv_scale + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * 2u * sizeof(float),
                                  payload_base + base_s + ((size_t)h * (size_t)live + (size_t)slo) * 2u * sizeof(float),
                                  sb);
            }
        }
    }

    /* 2. Selectively pread ONLY the touched SWA buckets across layers */
    if (rc == 0 && swa_bkt_mask != 0ULL) {
        for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS && rc == 0; ++vl) {
            const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
            if (vb->is_full_attn) continue;
            uint32_t live = plan->swa_layer_live[vl];
            if (live == 0u) continue;
            uint32_t span = bucket_slot_span(live, IK2_PFX_SWA_BUCKETS);
            size_t base_k = plan->swa_layer_off[vl];
            size_t base_v = base_k + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
            size_t base_s = base_v + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
            for (uint32_t b = 0; b < IK2_PFX_SWA_BUCKETS && rc == 0; ) {
                if ((swa_bkt_mask & (1ULL << b)) == 0ULL) { b++; continue; }
                uint32_t b_end = b + 1u;
                while (b_end < IK2_PFX_SWA_BUCKETS && (swa_bkt_mask & (1ULL << b_end)) != 0ULL) b_end++;
                uint32_t s_lo = b * span;
                b = b_end;
                if (s_lo >= live) continue;
                uint32_t s_hi = (b_end * span < live) ? (b_end * span) : live;
                size_t k_bytes = (size_t)(s_hi - s_lo) * (size_t)IK2_HEAD_DIM;
                size_t s_bytes = (size_t)(s_hi - s_lo) * 2u * sizeof(float);
                for (uint32_t h = 0; h < IK2_KV_HEADS && rc == 0; ++h) {
                    size_t ko = base_k + ((size_t)h * (size_t)live + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                    size_t vo = base_v + ((size_t)h * (size_t)live + (size_t)s_lo) * (size_t)IK2_HEAD_DIM;
                    size_t so = base_s + ((size_t)h * (size_t)live + (size_t)s_lo) * 2u * sizeof(float);
                    rc = pread_exact_span(fd, payload_base + ko, k_bytes, sizeof(ik2_pfx_hdr_v2_t) + ko);
                    if (rc == 0) rc = pread_exact_span(fd, payload_base + vo, k_bytes, sizeof(ik2_pfx_hdr_v2_t) + vo);
                    if (rc == 0) rc = pread_exact_span(fd, payload_base + so, s_bytes, sizeof(ik2_pfx_hdr_v2_t) + so);
                }
            }
        }
    }

    if (rc == 0 && bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u) {
        if (plan->has_dflash_ring && (hdr0->flags & IK2_PFX_FLAG_DFLASH_RING) != 0u) {
            uint32_t r_lo[2], r_hi[2];
            uint32_t nr = compute_overwritten_ring_ranges(target_tokens, cur_live_tokens,
                                                          plan->df_cap, r_lo, r_hi);
            uint32_t span = bucket_slot_span(plan->df_cap, IK2_PFX_DFLASH_BUCKETS);
            size_t plane_stride        = (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            uint8_t *df_dst_base       = (uint8_t *)bind->dflash_kv;
            uint8_t *df_src_base       = payload_base + plan->dflash_off;

            for (uint32_t ri = 0; ri < nr && rc == 0; ++ri) {
                uint32_t slo = r_lo[ri], shi = r_hi[ri];
                size_t slice_b = (size_t)(shi - slo) * (size_t)plan->df_tok_bytes;
                for (uint32_t b = slo / span; b <= (shi - 1u) / span && b < IK2_PFX_DFLASH_BUCKETS; ++b) {
                    df_bkt_mask |= (1ULL << b);
                }
                for (uint32_t p = 0; p < plan->df_planes && rc == 0; ++p) {
                    size_t off = (size_t)p * plane_stride + (size_t)slo * (size_t)plan->df_tok_bytes;
                    rc = push_copy_op(&clist, df_dst_base + off, df_src_base + off, slice_b);
                }
            }

            /* Selectively pread ONLY coalesced touched DFlash2 bucket runs */
            for (uint32_t b = 0; b < IK2_PFX_DFLASH_BUCKETS && rc == 0; ) {
                if ((df_bkt_mask & (1ULL << b)) == 0ULL) { b++; continue; }
                uint32_t b_end = b + 1u;
                while (b_end < IK2_PFX_DFLASH_BUCKETS && (df_bkt_mask & (1ULL << b_end)) != 0ULL) b_end++;
                uint32_t s_lo = b * span;
                b = b_end;
                if (s_lo >= plan->df_cap) continue;
                uint32_t s_hi = (b_end * span < plan->df_cap) ? (b_end * span) : plan->df_cap;
                size_t slice_b = (size_t)(s_hi - s_lo) * (size_t)plan->df_tok_bytes;
                for (uint32_t p = 0; p < plan->df_planes && rc == 0; ++p) {
                    size_t off = plan->dflash_off + (size_t)p * plane_stride + (size_t)s_lo * (size_t)plan->df_tok_bytes;
                    rc = pread_exact_span(fd, payload_base + off, slice_b, sizeof(ik2_pfx_hdr_v2_t) + off);
                }
            }

            size_t ring_used = (size_t)plan->df_planes * (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            if (plan->df_stride_slots > plan->df_cap || ring_used < bind->dflash_kv_bytes) {
                need_df_pad = true;
            }
            if (rc == 0 && plan->df_stride_slots > plan->df_cap) {
                size_t pad_b = (size_t)(plan->df_stride_slots - plan->df_cap) * (size_t)plan->df_tok_bytes;
                for (uint32_t p = 0; p < plan->df_planes && rc == 0; ++p) {
                    size_t rel = (size_t)p * plane_stride + (size_t)plan->df_cap * (size_t)plan->df_tok_bytes;
                    rc = pread_exact_span(fd, df_src_base + rel, pad_b, sizeof(ik2_pfx_hdr_v2_t) + plan->dflash_off + rel);
                    if (rc == 0) rc = push_copy_op(&clist, df_dst_base + rel, df_src_base + rel, pad_b);
                }
            }
            if (rc == 0 && ring_used < bind->dflash_kv_bytes) {
                size_t tail_b = bind->dflash_kv_bytes - ring_used;
                rc = pread_exact_span(fd, df_src_base + ring_used, tail_b,
                                      sizeof(ik2_pfx_hdr_v2_t) + plan->dflash_off + ring_used);
                if (rc == 0) rc = push_copy_op(&clist, df_dst_base + ring_used, df_src_base + ring_used, tail_b);
            }
        } else {
            df_bkt_mask = UINT64_MAX;
            rc = pread_exact_span(fd, payload_base + plan->dflash_off, bind->dflash_kv_bytes,
                                  sizeof(ik2_pfx_hdr_v2_t) + plan->dflash_off);
            if (rc == 0) {
                rc = push_copy_op(&clist, (uint8_t *)bind->dflash_kv,
                                  payload_base + plan->dflash_off, bind->dflash_kv_bytes);
            }
        }
    }

    if (sess != NULL) {
        sess->scratch_ops     = clist.ops;
        sess->scratch_ops_cap = clist.cap_ops;
    }
    if (rc != 0) {
        if (!sess) free(clist.ops);
        if (own_plan) free(plan);
        if (own_vma) munmap(sparse_vma, sparse_sz);
        if (rc == -EBADMSG) (void)unlink(path);
        return rc;
    }

    /* Pre-commit bucket hash verification across ONLY the touched buckets */
    ik2_delta_verify_ctx_t vctx;
    memset(&vctx, 0, sizeof(vctx));
    vctx.plan         = plan;
    vctx.bind         = bind;
    vctx.hdr          = hdr0;
    vctx.payload_base = payload_base;
    vctx.need_df_pad  = need_df_pad;
    atomic_init(&vctx.bytes_hashed, 0u);
    atomic_init(&vctx.any_bad, 0);

    for (uint32_t b = 0; b < IK2_PFX_SWA_BUCKETS; ++b) {
        if (swa_bkt_mask & (1ULL << b)) vctx.swa_bkt_list[vctx.n_swa_bkts++] = b;
    }
    for (uint32_t b = 0; b < IK2_PFX_DFLASH_BUCKETS; ++b) {
        if (df_bkt_mask & (1ULL << b)) vctx.df_bkt_list[vctx.n_df_bkts++] = b;
    }

    uint32_t n_vtasks = 1u + vctx.n_swa_bkts + vctx.n_df_bkts + (need_df_pad ? 1u : 0u);
    pool_run_tasks(n_vtasks, (clist.total_bytes >= IK2_PFX_PARALLEL_MIN_BYTES || n_vtasks > 1u),
                   delta_verify_worker, &vctx);

    if (atomic_load_explicit(&vctx.any_bad, memory_order_relaxed) != 0) {
        if (!sess) free(clist.ops);
        if (own_plan) free(plan);
        if (own_vma) munmap(sparse_vma, sparse_sz);
        (void)unlink(path);
        return -EBADMSG;
    }

    uint32_t copy_chunks = (clist.total_bytes >= IK2_PFX_PARALLEL_MIN_BYTES && clist.n_ops >= 16u)
                               ? IK2_PFX_COPY_CHUNKS : 1u;
    ik2_delta_copy_ctx_t cctx = {
        .ops        = clist.ops,
        .n_ops      = clist.n_ops,
        .num_chunks = copy_chunks
    };
    pool_run_tasks(copy_chunks, (copy_chunks > 1u), delta_copy_worker, &cctx);

    bind->dflash_ctx_len = hdr0->dflash_ctx_len;
    if (sess != NULL) {
        sess->has_last_base    = true;
        sess->last_base_tokens = target_tokens;
        sess->last_base_hi     = want_hi;
        sess->last_base_lo     = want_lo;
    }
    if (stats_out) {
        stats_out->mode                   = IK2_PFX_MODE_DELTA_TAIL;
        stats_out->prev_live_tokens       = cur_live_tokens;
        stats_out->restored_tokens        = target_tokens;
        stats_out->snapshot_payload_bytes = plan->payload_bytes;
        stats_out->bytes_checksummed      = atomic_load_explicit(&vctx.bytes_hashed, memory_order_relaxed);
        stats_out->bytes_copied           = clist.total_bytes;
    }

    if (!sess) free(clist.ops);
    if (own_plan) free(plan);
    if (own_vma) munmap(sparse_vma, sparse_sz);
    return 0;
}

/* ============================================================================
 * Wave-3: IK2PFX03 Append-Only Incremental Delta Snapshot Builder & Restorer
 * ============================================================================ */

static uint32_t compute_appended_ring_ranges(uint32_t base_tokens,
                                             uint32_t n_tokens,
                                             uint32_t cap,
                                             uint32_t out_lo[2],
                                             uint32_t out_hi[2]) {
    if (n_tokens <= base_tokens || cap == 0u) return 0u;
    uint32_t delta = n_tokens - base_tokens;
    if (delta >= cap) {
        out_lo[0] = 0u;
        out_hi[0] = cap;
        return 1u;
    }
    uint32_t s0  = base_tokens % cap;
    uint32_t end = s0 + delta;
    if (end <= cap) {
        out_lo[0] = s0;
        out_hi[0] = end;
        return 1u;
    }
    out_lo[0] = s0;
    out_hi[0] = cap;
    out_lo[1] = 0u;
    out_hi[1] = end - cap;
    return 2u;
}

static uint64_t compute_header_mac_v3(const ik2_pfx_hdr_v3_t *hdr) {
    return ik2_hash64_span(hdr, offsetof(ik2_pfx_hdr_v3_t, header_mac), IK2_SEED_HDR_MAC ^ 0x563344454C544133ULL);
}

static void build_delta_plan_v3(ik2_pfx_plan_t *plan,
                                const ik2_pfx_bind_t *bind,
                                uint32_t base_tokens,
                                uint32_t n_tokens,
                                uint32_t *swa_nr_out, uint32_t swa_lo_out[2], uint32_t swa_hi_out[2],
                                uint32_t *df_nr_out,  uint32_t df_lo_out[2],  uint32_t df_hi_out[2],
                                uint32_t *has_df_pad_out) {
    memset(plan, 0, sizeof(*plan));
    *swa_nr_out = 0u; swa_lo_out[0] = swa_lo_out[1] = swa_hi_out[0] = swa_hi_out[1] = 0u;
    *df_nr_out  = 0u; df_lo_out[0]  = df_lo_out[1]  = df_hi_out[0]  = df_hi_out[1]  = 0u;
    *has_df_pad_out = 0u;

    const size_t h_sconv_bytes = 3u * (size_t)IK2_HIDDEN_DIM * sizeof(float);
    const size_t k_sconv_bytes = 3u * (size_t)(IK2_KV_HEADS * IK2_HEAD_DIM) * sizeof(float);

    /* 1. 48 x 4 sconv4 rings (3.83 MiB) */
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        plan_append_seg(plan, vb->attn_sconv, h_sconv_bytes);
        plan_append_seg(plan, vb->mlp_sconv,  h_sconv_bytes);
        plan_append_seg(plan, vb->k_sconv,    k_sconv_bytes);
        plan_append_seg(plan, vb->v_sconv,    k_sconv_bytes);
    }
    plan->hot_sconv_bytes = plan->payload_bytes;

    /* 2. Appended/overwritten SWA ring ranges across the 40 SWA virtual layers */
    bool recorded_swa = false;
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (vb->is_full_attn) continue;
        uint32_t r_lo[2] = {0u, 0u}, r_hi[2] = {0u, 0u};
        uint32_t nr = compute_appended_ring_ranges(base_tokens, n_tokens, vb->kv_cap, r_lo, r_hi);
        if (!recorded_swa) {
            *swa_nr_out = nr;
            swa_lo_out[0] = r_lo[0]; swa_hi_out[0] = r_hi[0];
            swa_lo_out[1] = r_lo[1]; swa_hi_out[1] = r_hi[1];
            recorded_swa = true;
        }
        const size_t k_stride = (size_t)vb->kv_cap * (size_t)IK2_HEAD_DIM;
        const size_t s_stride = (size_t)vb->kv_cap * 2u * sizeof(float);
        for (uint32_t ri = 0; ri < nr; ++ri) {
            uint32_t slo = r_lo[ri], cnt = r_hi[ri] - r_lo[ri];
            size_t kb = (size_t)cnt * (size_t)IK2_HEAD_DIM;
            size_t sb = (size_t)cnt * 2u * sizeof(float);
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                plan_append_seg(plan, (uint8_t *)vb->k_cache + (size_t)h * k_stride + (size_t)slo * (size_t)IK2_HEAD_DIM, kb);
            }
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                plan_append_seg(plan, (uint8_t *)vb->v_cache + (size_t)h * k_stride + (size_t)slo * (size_t)IK2_HEAD_DIM, kb);
            }
            for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
                plan_append_seg(plan, (uint8_t *)vb->kv_scale + (size_t)h * s_stride + (size_t)slo * 2u * sizeof(float), sb);
            }
        }
    }

    /* 3. Appended/overwritten DFlash2 KV ring slices + pad */
    plan->dflash_off = plan->payload_bytes;
    if (bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u) {
        plan->has_dflash_ring = resolve_dflash_ring(bind, &plan->df_cap, &plan->df_planes,
                                                    &plan->df_stride_slots, &plan->df_tok_bytes);
        if (plan->has_dflash_ring) {
            uint32_t r_lo[2] = {0u, 0u}, r_hi[2] = {0u, 0u};
            uint32_t nr = compute_appended_ring_ranges(base_tokens, n_tokens, plan->df_cap, r_lo, r_hi);
            *df_nr_out = nr;
            df_lo_out[0] = r_lo[0]; df_hi_out[0] = r_hi[0];
            df_lo_out[1] = r_lo[1]; df_hi_out[1] = r_hi[1];
            size_t plane_stride = (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            uint8_t *df_base    = (uint8_t *)bind->dflash_kv;
            for (uint32_t ri = 0; ri < nr; ++ri) {
                size_t slice_b = (size_t)(r_hi[ri] - r_lo[ri]) * (size_t)plan->df_tok_bytes;
                for (uint32_t p = 0; p < plan->df_planes; ++p) {
                    size_t off = (size_t)p * plane_stride + (size_t)r_lo[ri] * (size_t)plan->df_tok_bytes;
                    plan_append_seg(plan, df_base + off, slice_b);
                }
            }
            size_t ring_used = (size_t)plan->df_planes * (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
            if (plan->df_stride_slots > plan->df_cap) {
                *has_df_pad_out = 1u;
                size_t pad_b = (size_t)(plan->df_stride_slots - plan->df_cap) * (size_t)plan->df_tok_bytes;
                for (uint32_t p = 0; p < plan->df_planes; ++p) {
                    size_t off = (size_t)p * plane_stride + (size_t)plan->df_cap * (size_t)plan->df_tok_bytes;
                    plan_append_seg(plan, df_base + off, pad_b);
                }
            }
            if (ring_used < bind->dflash_kv_bytes) {
                *has_df_pad_out = 1u;
                plan_append_seg(plan, df_base + ring_used, bind->dflash_kv_bytes - ring_used);
            }
        } else {
            plan_append_seg(plan, bind->dflash_kv, bind->dflash_kv_bytes);
        }
    }
    plan->hot_delta_bytes = plan->payload_bytes;

    /* 4. Newly appended Full-Attn KV slices [base_tokens .. n_tokens) ONLY! */
    uint32_t fa_cnt = n_tokens - base_tokens;
    size_t fa_kb = (size_t)fa_cnt * (size_t)IK2_HEAD_DIM;
    size_t fa_sb = (size_t)fa_cnt * 2u * sizeof(float);
    for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
        if (!vb->is_full_attn) continue;
        if (vb->slab_cpus != NULL) {
            plan_append_sparse_full_kv_range(plan, vb, base_tokens, fa_cnt);
            continue;
        }
        const size_t k_stride = (size_t)vb->kv_cap * (size_t)IK2_HEAD_DIM;
        const size_t s_stride = (size_t)vb->kv_cap * 2u * sizeof(float);
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->k_cache + (size_t)h * k_stride + (size_t)base_tokens * (size_t)IK2_HEAD_DIM, fa_kb);
        }
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->v_cache + (size_t)h * k_stride + (size_t)base_tokens * (size_t)IK2_HEAD_DIM, fa_kb);
        }
        for (uint32_t h = 0; h < IK2_KV_HEADS; ++h) {
            plan_append_seg(plan, (uint8_t *)vb->kv_scale + (size_t)h * s_stride + (size_t)base_tokens * 2u * sizeof(float), fa_sb);
        }
    }
}

typedef struct {
    const ik2_pfx_plan_t *plan;
    ik2_pfx_hdr_v3_t     *hdr;
} ik2_save_v3_hash_ctx_t;

static void save_v3_hash_worker(void *vctx, uint32_t task_idx) {
    ik2_save_v3_hash_ctx_t *ctx = (ik2_save_v3_hash_ctx_t *)vctx;
    if (task_idx < IK2_PFX_NUM_STRIPES) {
        size_t sb = 0u, se = 0u;
        stripe_bounds(ctx->plan->payload_bytes, task_idx, IK2_PFX_NUM_STRIPES, &sb, &se);
        uint64_t seed = IK2_SEED_STRIPE ^ ((uint64_t)task_idx * 0x9E3779B97F4A7C15ULL);
        ctx->hdr->stripe_hashes[task_idx] = hash_plan_range_src(ctx->plan, sb, se, seed);
    } else {
        ctx->hdr->hot_sconv_hash = hash_plan_range_src(ctx->plan, 0u, ctx->plan->hot_sconv_bytes, IK2_SEED_SCONV);
    }
}

static bool probe_base_v2_header_fast(const char *base_path,
                                      uint32_t base_tokens,
                                      uint64_t base_hi,
                                      uint64_t base_lo,
                                      uint64_t model_fp,
                                      uint64_t layout_fp) {
    int fd = open(base_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    ik2_pfx_hdr_v2_t hdr;
    bool ok = (fstat(fd, &st) == 0 &&
               st.st_size >= (off_t)sizeof(ik2_pfx_hdr_v2_t) &&
               pread(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr) &&
               memcmp(hdr.magic, IK2_PFX_MAGIC_V2, 8) == 0 &&
               hdr.version == IK2_PFX_VERSION &&
               hdr.n_tokens == base_tokens &&
               hdr.merkle_hi == base_hi &&
               hdr.merkle_lo == base_lo &&
               hdr.model_fingerprint == model_fp &&
               hdr.layout_fingerprint == layout_fp &&
               (size_t)st.st_size == sizeof(ik2_pfx_hdr_v2_t) + (size_t)hdr.payload_bytes &&
               hdr.header_mac == compute_header_mac_v2(&hdr));
    close(fd);
    return ok;
}

static int ik2_pfx_cache_save_delta_v3(const char *cache_dir,
                                       const uint32_t *tokens,
                                       uint32_t base_tokens,
                                       uint64_t base_hi,
                                       uint64_t base_lo,
                                       uint32_t n_tokens,
                                       const ik2_pfx_bind_t *bind) {
    uint64_t layout_fp = compute_layout_fingerprint(bind);
    char base_path[PATH_MAX];
    format_snapshot_path(base_path, sizeof(base_path), cache_dir, base_tokens, base_hi, base_lo);
    if (!probe_base_v2_header_fast(base_path, base_tokens, base_hi, base_lo,
                                   bind->model_fingerprint, layout_fp)) {
        return -ENOENT;
    }

    ik2_pfx_plan_t *plan = (ik2_pfx_plan_t *)malloc(sizeof(ik2_pfx_plan_t));
    if (!plan) return -ENOMEM;

    ik2_pfx_hdr_v3_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    build_delta_plan_v3(plan, bind, base_tokens, n_tokens,
                        &hdr.swa_nr, hdr.swa_lo, hdr.swa_hi,
                        &hdr.df_nr, hdr.df_lo, hdr.df_hi, &hdr.has_df_pad);

    uint64_t hi = 0ULL, lo = 0ULL;
    ik2_pfx_merkle128_v2(tokens, n_tokens, bind->model_fingerprint, &hi, &lo);

    memcpy(hdr.magic, IK2_PFX_MAGIC_V3, 8);
    hdr.version          = IK2_PFX_VERSION_V3;
    hdr.flags            = IK2_PFX_FLAG_SEGREGATED_HOT |
                           ((bind->dflash_kv && bind->dflash_kv_bytes > 0u) ? IK2_PFX_FLAG_HAS_DFLASH : 0u) |
                           (plan->has_dflash_ring ? IK2_PFX_FLAG_DFLASH_RING : 0u);
    hdr.n_tokens               = n_tokens;
    hdr.base_tokens            = base_tokens;
    hdr.num_virt_layers        = IK2_NUM_VIRT_LAYERS;
    uint32_t save_df_ctx       = (bind->dflash_kv && bind->dflash_kv_bytes > 0u)
                                     ? ((bind->dflash_ctx_len <= n_tokens) ? bind->dflash_ctx_len : n_tokens) : 0u;
    if (plan->df_cap > 0u && save_df_ctx > plan->df_cap) save_df_ctx = plan->df_cap;
    hdr.dflash_ctx_len         = save_df_ctx;
    hdr.num_stripes            = IK2_PFX_NUM_STRIPES;
    hdr.dflash_kv_cap          = plan->df_cap;
    hdr.dflash_kv_planes       = plan->df_planes;
    hdr.dflash_kv_stride_slots = plan->df_stride_slots;
    hdr.dflash_tok_bytes       = plan->df_tok_bytes;
    hdr.merkle_hi              = hi;
    hdr.merkle_lo              = lo;
    hdr.base_merkle_hi         = base_hi;
    hdr.base_merkle_lo         = base_lo;
    hdr.model_fingerprint      = bind->model_fingerprint;
    hdr.layout_fingerprint     = layout_fp;
    hdr.payload_bytes          = (uint64_t)plan->payload_bytes;
    hdr.dflash_kv_bytes        = (uint64_t)bind->dflash_kv_bytes;
    hdr.hot_sconv_bytes        = (uint64_t)plan->hot_sconv_bytes;

    ik2_save_v3_hash_ctx_t hctx = { .plan = plan, .hdr = &hdr };
    bool use_par = (plan->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);
    pool_run_tasks(IK2_PFX_NUM_STRIPES + 1u, use_par, save_v3_hash_worker, &hctx);

    hdr.payload_checksum = fold_stripe_root(hdr.stripe_hashes, hdr.payload_bytes);
    hdr.header_mac       = compute_header_mac_v3(&hdr);

    char final_path[PATH_MAX];
    format_snapshot_path(final_path, sizeof(final_path), cache_dir, n_tokens, hi, lo);

    char tmp_path[PATH_MAX];
    int n_fmt = snprintf(tmp_path, sizeof(tmp_path), "%s/.ik2pfx3_tmp_%u_%d_XXXXXX",
                         cache_dir, n_tokens, (int)getpid());
    if (n_fmt <= 0 || (size_t)n_fmt >= sizeof(tmp_path)) {
        free(plan);
        return -ENAMETOOLONG;
    }
    int fd = mkstemp(tmp_path);
    if (fd < 0) {
        int err = -errno;
        free(plan);
        return err;
    }

    size_t total_iov = 1u + plan->n_segs;
    struct iovec *iov = (struct iovec *)malloc(total_iov * sizeof(struct iovec));
    if (!iov) {
        close(fd);
        (void)unlink(tmp_path);
        free(plan);
        return -ENOMEM;
    }
    iov[0].iov_base = &hdr;
    iov[0].iov_len  = sizeof(hdr);
    for (size_t i = 0; i < plan->n_segs; ++i) {
        iov[i + 1u].iov_base = plan->segs[i].ptr;
        iov[i + 1u].iov_len  = plan->segs[i].len;
    }

    int rc = writev_all(fd, iov, total_iov);
    free(iov);
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    if (rc == 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (close(fd) != 0 && rc == 0) rc = -errno;
    free(plan);

    if (rc != 0) {
        (void)unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, final_path) != 0) {
        rc = -errno;
        (void)unlink(tmp_path);
        return rc;
    }
    pfx_enforce_disk_quota(cache_dir, final_path);
    return 0;
}

typedef struct {
    const uint8_t          *payload_base;
    size_t                  payload_bytes;
    const ik2_pfx_hdr_v3_t *hdr;
    atomic_int              any_bad;
} ik2_verify_v3_ctx_t;

static void verify_v3_stripe_worker(void *vctx, uint32_t stripe_idx) {
    ik2_verify_v3_ctx_t *ctx = (ik2_verify_v3_ctx_t *)vctx;
    if (atomic_load_explicit(&ctx->any_bad, memory_order_relaxed) != 0) return;
    size_t sb = 0u, se = 0u;
    stripe_bounds(ctx->payload_bytes, stripe_idx, IK2_PFX_NUM_STRIPES, &sb, &se);
    uint64_t seed = IK2_SEED_STRIPE ^ ((uint64_t)stripe_idx * 0x9E3779B97F4A7C15ULL);
    if (ik2_hash64_span(ctx->payload_base + sb, se - sb, seed) != ctx->hdr->stripe_hashes[stripe_idx]) {
        atomic_store_explicit(&ctx->any_bad, 1, memory_order_relaxed);
    }
}

static bool session_matches_prefix(const ik2_prefix_session_t *sess,
                                   const ik2_pfx_bind_t *bind,
                                   uint64_t layout_fp,
                                   uint64_t ptr_fp,
                                   uint32_t target_tokens,
                                   uint64_t want_hi,
                                   uint64_t want_lo,
                                   uint32_t *saved_df_ctx_out);

static int restore_from_v3_delta_fd(ik2_prefix_session_t *sess,
                                    int fd,
                                    const char *path,
                                    size_t map_sz,
                                    uint32_t target_tokens,
                                    uint64_t want_hi,
                                    uint64_t want_lo,
                                    uint64_t want_layout_fp,
                                    bool allow_delta,
                                    uint32_t cur_live_tokens,
                                    ik2_pfx_bind_t *bind,
                                    ik2_pfx_restore_stats_t *stats_out) {
    (void)allow_delta;
    ik2_pfx_hdr_v3_t hdr3;
    if (pread(fd, &hdr3, sizeof(hdr3), 0) != (ssize_t)sizeof(hdr3)) {
        (void)unlink(path);
        return -EBADMSG;
    }
    if (hdr3.header_mac != compute_header_mac_v3(&hdr3) ||
        hdr3.version != IK2_PFX_VERSION_V3 ||
        hdr3.num_virt_layers != IK2_NUM_VIRT_LAYERS ||
        hdr3.num_stripes != IK2_PFX_NUM_STRIPES ||
        hdr3.n_tokens != target_tokens ||
        hdr3.base_tokens == 0u || hdr3.base_tokens >= hdr3.n_tokens ||
        (hdr3.n_tokens - hdr3.base_tokens) > IK2_PFX_MAX_DELTA_TOKENS ||
        hdr3.merkle_hi != want_hi || hdr3.merkle_lo != want_lo ||
        hdr3.dflash_ctx_len > hdr3.n_tokens ||
        (bind->dflash_kv_cap > 0u && hdr3.dflash_ctx_len > bind->dflash_kv_cap) ||
        map_sz != sizeof(ik2_pfx_hdr_v3_t) + (size_t)hdr3.payload_bytes ||
        hdr3.payload_checksum != fold_stripe_root(hdr3.stripe_hashes, hdr3.payload_bytes)) {
        (void)unlink(path);
        return -EBADMSG;
    }
    if (hdr3.model_fingerprint != bind->model_fingerprint ||
        hdr3.layout_fingerprint != want_layout_fp) {
        return -ENOENT;
    }

    ik2_pfx_plan_t *dplan = (ik2_pfx_plan_t *)malloc(sizeof(ik2_pfx_plan_t));
    if (!dplan) return -ENOMEM;

    uint32_t swa_nr = 0u, swa_lo[2] = {0u, 0u}, swa_hi[2] = {0u, 0u};
    uint32_t df_nr  = 0u, df_lo[2]  = {0u, 0u}, df_hi[2]  = {0u, 0u}, has_df_pad = 0u;
    build_delta_plan_v3(dplan, bind, hdr3.base_tokens, hdr3.n_tokens,
                        &swa_nr, swa_lo, swa_hi, &df_nr, df_lo, df_hi, &has_df_pad);
    if ((uint64_t)dplan->payload_bytes != hdr3.payload_bytes ||
        (uint64_t)dplan->hot_sconv_bytes != hdr3.hot_sconv_bytes ||
        swa_nr > 2u || df_nr > 2u ||
        swa_nr != hdr3.swa_nr ||
        swa_lo[0] != hdr3.swa_lo[0] || swa_hi[0] != hdr3.swa_hi[0] ||
        (swa_nr == 2u && (swa_lo[1] != hdr3.swa_lo[1] || swa_hi[1] != hdr3.swa_hi[1])) ||
        df_nr != hdr3.df_nr ||
        df_lo[0] != hdr3.df_lo[0] || df_hi[0] != hdr3.df_hi[0] ||
        (df_nr == 2u && (df_lo[1] != hdr3.df_lo[1] || df_hi[1] != hdr3.df_hi[1])) ||
        has_df_pad != hdr3.has_df_pad) {
        free(dplan);
        (void)unlink(path);
        return -EBADMSG;
    }

    /* Step A: Pre-commit read + 8-stripe verify of the entire IK2PFX03 delta BEFORE touching bind! */
    void *delta_map = map_snapshot_anonymous_pread(fd, map_sz);
    if (!delta_map) {
        free(dplan);
        (void)unlink(path);
        return -EBADMSG;
    }
    const uint8_t *delta_payload = (const uint8_t *)delta_map + sizeof(ik2_pfx_hdr_v3_t);
    bool use_par = (dplan->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);
    ik2_verify_v3_ctx_t vctx = {
        .payload_base  = delta_payload,
        .payload_bytes = dplan->payload_bytes,
        .hdr           = &hdr3
    };
    atomic_init(&vctx.any_bad, 0);
    pool_run_tasks(IK2_PFX_NUM_STRIPES, use_par, verify_v3_stripe_worker, &vctx);
    if (atomic_load_explicit(&vctx.any_bad, memory_order_relaxed) != 0) {
        free(delta_map);
        free(dplan);
        (void)unlink(path);
        return -EBADMSG;
    }

    /* Step B: Check if sess is ALREADY live at hdr3.base_tokens; if not, restore the IK2PFX02 base first! */
    uint64_t ptr_fp = sess ? compute_bind_ptr_fingerprint(bind) : 0ULL;
    bool live_at_base = (sess != NULL &&
                         sess->cur_live_tokens == hdr3.base_tokens &&
                         session_matches_prefix(sess, bind, want_layout_fp, ptr_fp,
                                                hdr3.base_tokens, hdr3.base_merkle_hi, hdr3.base_merkle_lo, NULL));
    ik2_pfx_restore_stats_t base_stats;
    memset(&base_stats, 0, sizeof(base_stats));

    if (!live_at_base) {
        /* Derive cache_dir from path ("<cache_dir>/ik2pfx_...") */
        char cache_dir[PATH_MAX - 64];
        const char *slash = strrchr(path, '/');
        if (!slash || (size_t)(slash - path) >= sizeof(cache_dir)) {
            free(delta_map);
            free(dplan);
            return -EINVAL;
        }
        size_t dlen = (size_t)(slash - path);
        memcpy(cache_dir, path, dlen);
        cache_dir[dlen] = '\0';

        char base_path[PATH_MAX];
        int nbp = snprintf(base_path, sizeof(base_path), "%s/ik2pfx_%u_%016" PRIx64 "%016" PRIx64 ".bin",
                           cache_dir, hdr3.base_tokens, hdr3.base_merkle_hi, hdr3.base_merkle_lo);
        if (nbp <= 0 || (size_t)nbp >= sizeof(base_path)) {
            free(delta_map);
            free(dplan);
            return -ENAMETOOLONG;
        }

        bool base_allow_delta = (sess != NULL && sess->cur_live_tokens > hdr3.base_tokens &&
                                 session_matches_prefix(sess, bind, want_layout_fp, ptr_fp,
                                                        hdr3.base_tokens, hdr3.base_merkle_hi, hdr3.base_merkle_lo, NULL));
        int brc = restore_from_snapshot_file(sess, base_path, hdr3.base_tokens,
                                             hdr3.base_merkle_hi, hdr3.base_merkle_lo,
                                             want_layout_fp, base_allow_delta, cur_live_tokens,
                                             bind, &base_stats);
        if (brc != 0) {
            free(delta_map);
            free(dplan);
            return brc;
        }
    }

    /* Step C: Scatter-apply the verified IK2PFX03 delta slices onto bind */
    uint32_t copy_chunks = use_par ? IK2_PFX_COPY_CHUNKS : 1u;
    ik2_scatter_copy_ctx_t cctx = {
        .plan         = dplan,
        .payload_base = delta_payload,
        .num_chunks   = copy_chunks
    };
    pool_run_tasks(copy_chunks, use_par, scatter_copy_worker, &cctx);

    bind->dflash_ctx_len = hdr3.dflash_ctx_len;
    if (sess != NULL) {
        sess->has_last_base    = true;
        sess->last_base_tokens = hdr3.base_tokens;
        sess->last_base_hi     = hdr3.base_merkle_hi;
        sess->last_base_lo     = hdr3.base_merkle_lo;
    }
    if (stats_out) {
        stats_out->mode                   = live_at_base ? IK2_PFX_MODE_DELTA_FWD : IK2_PFX_MODE_COLD_MMAP;
        stats_out->prev_live_tokens       = cur_live_tokens;
        stats_out->restored_tokens        = target_tokens;
        stats_out->snapshot_payload_bytes = base_stats.snapshot_payload_bytes + dplan->payload_bytes;
        stats_out->bytes_checksummed      = base_stats.bytes_checksummed + dplan->payload_bytes;
        stats_out->bytes_copied           = base_stats.bytes_copied + dplan->payload_bytes;
    }

    free(delta_map);
    free(dplan);
    return 0;
}

static int restore_from_snapshot_file(ik2_prefix_session_t *sess,
                                      const char *path,
                                      uint32_t target_tokens,
                                      uint64_t want_hi,
                                      uint64_t want_lo,
                                      uint64_t want_layout_fp,
                                      bool allow_delta,
                                      uint32_t cur_live_tokens,
                                      ik2_pfx_bind_t *bind,
                                      ik2_pfx_restore_stats_t *stats_out) {
    struct stat st;
    void       *map      = NULL;
    size_t      map_sz   = 0u;
    size_t      alloc_sz = 0u;
    bool        from_pin = false;
    uint32_t    pin_slot = 0u;

    if (sess != NULL) {
        if (stat(path, &st) != 0) {
            int err = -errno;
            for (uint32_t i = 0; i < IK2_PFX_SESSION_MAX_PINS; ++i) {
                if (sess->pins[i].in_use && sess->pins[i].n_tokens == target_tokens &&
                    sess->pins[i].hi == want_hi && sess->pins[i].lo == want_lo) {
                    session_evict_pin_slot(sess, i);
                }
            }
            return err;
        }
        if (st.st_size < (off_t)sizeof(ik2_pfx_hdr_v1_t)) {
            (void)unlink(path);
            return -EBADMSG;
        }
        ik2_pfx_mmap_pin_t *pin = session_lookup_valid_pin(sess, target_tokens, want_hi, want_lo,
                                                           &st, &pin_slot);
        if (pin != NULL) {
            map      = pin->map;
            map_sz   = pin->map_sz;
            alloc_sz = pin->alloc_sz;
            from_pin = true;
        }
    }

    if (!from_pin) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return -errno;
        if (fstat(fd, &st) != 0) {
            int err = -errno;
            close(fd);
            return err;
        }
        if (st.st_size < (off_t)sizeof(ik2_pfx_hdr_v1_t)) {
            close(fd);
            (void)unlink(path);
            return -EBADMSG;
        }
        map_sz = (size_t)st.st_size;

        /* Fast IK2PFX03 incremental delta restore path */
        if (map_sz >= sizeof(ik2_pfx_hdr_v3_t)) {
            char magic8[8];
            if (pread(fd, magic8, 8, 0) == 8 && memcmp(magic8, IK2_PFX_MAGIC_V3, 8) == 0) {
                int v3_rc = restore_from_v3_delta_fd(sess, fd, path, map_sz, target_tokens,
                                                     want_hi, want_lo, want_layout_fp,
                                                     allow_delta, cur_live_tokens, bind, stats_out);
                close(fd);
                return v3_rc;
            }
        }

        /* Fast zero-bounce-buffer v2 path: read 1024B header first! */
        if (map_sz >= sizeof(ik2_pfx_hdr_v2_t)) {
            ik2_pfx_hdr_v2_t hdr0;
            ssize_t hr = pread(fd, &hdr0, sizeof(hdr0), 0);
            if (hr == (ssize_t)sizeof(hdr0) && memcmp(hdr0.magic, IK2_PFX_MAGIC_V2, 8) == 0) {
                if (hdr0.header_mac != compute_header_mac_v2(&hdr0) ||
                    hdr0.version != IK2_PFX_VERSION ||
                    hdr0.num_virt_layers != IK2_NUM_VIRT_LAYERS ||
                    hdr0.num_stripes != IK2_PFX_NUM_STRIPES ||
                    hdr0.n_tokens != target_tokens ||
                    hdr0.merkle_hi != want_hi ||
                    hdr0.merkle_lo != want_lo ||
                    !valid_dflash_ctx_v2(&hdr0) ||
                    (bind->dflash_kv_cap > 0u && hdr0.dflash_ctx_len > bind->dflash_kv_cap) ||
                    map_sz != sizeof(ik2_pfx_hdr_v2_t) + (size_t)hdr0.payload_bytes ||
                    hdr0.payload_checksum != fold_stripe_root(hdr0.stripe_hashes, hdr0.payload_bytes)) {
                    close(fd);
                    (void)unlink(path);
                    return -EBADMSG;
                }
                if (hdr0.model_fingerprint != bind->model_fingerprint ||
                    hdr0.layout_fingerprint != want_layout_fp) {
                    close(fd);
                    return -ENOENT;
                }
                if (!(allow_delta && cur_live_tokens > target_tokens && (hdr0.flags & IK2_PFX_FLAG_SEGREGATED_HOT) != 0u)) {
                    /* COLD v2 restore: 0-malloc 4-thread pread stripe verify + direct pread scatter into GPU BOs! */
                    bool own_p = false;
                    ik2_pfx_plan_t *pl = acquire_plan_buf(sess, &own_p);
                    if (!pl) { close(fd); return -ENOMEM; }
                    build_plan_v2(pl, bind, target_tokens);
                    if ((uint64_t)pl->payload_bytes != hdr0.payload_bytes ||
                        (uint64_t)pl->hot_sconv_bytes != hdr0.hot_sconv_bytes ||
                        (uint64_t)pl->hot_delta_bytes != hdr0.hot_delta_bytes) {
                        if (own_p) free(pl);
                        close(fd);
                        (void)unlink(path);
                        return -EBADMSG;
                    }
                    bool use_par = (pl->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);
                    ik2_pread_verify_ctx_t pv = { .fd = fd, .payload_bytes = pl->payload_bytes, .hdr = &hdr0 };
                    atomic_init(&pv.any_bad, 0);
                    pool_run_tasks(IK2_PFX_NUM_STRIPES, use_par, pread_verify_stripe_worker, &pv);
                    if (atomic_load_explicit(&pv.any_bad, memory_order_relaxed) != 0) {
                        if (own_p) free(pl);
                        close(fd);
                        (void)unlink(path);
                        return -EBADMSG;
                    }
                    uint32_t cchunks = use_par ? IK2_PFX_COPY_CHUNKS : 1u;
                    ik2_pread_scatter_ctx_t ps = { .plan = pl, .fd = fd, .hdr_bytes = sizeof(ik2_pfx_hdr_v2_t), .num_chunks = cchunks };
                    atomic_init(&ps.any_bad, 0);
                    pool_run_tasks(cchunks, use_par, pread_scatter_copy_worker, &ps);
                    if (atomic_load_explicit(&ps.any_bad, memory_order_relaxed) != 0) {
                        if (own_p) free(pl);
                        close(fd);
                        (void)unlink(path);
                        return -EBADMSG;
                    }
                    if (sess != NULL) {
                        sess->has_last_base    = true;
                        sess->last_base_tokens = target_tokens;
                        sess->last_base_hi     = want_hi;
                        sess->last_base_lo     = want_lo;
                    }
                    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                    close(fd);
                    bind->dflash_ctx_len = hdr0.dflash_ctx_len;
                    if (stats_out) {
                        stats_out->mode                   = IK2_PFX_MODE_COLD_MMAP;
                        stats_out->prev_live_tokens       = cur_live_tokens;
                        stats_out->restored_tokens        = target_tokens;
                        stats_out->snapshot_payload_bytes = pl->payload_bytes;
                        stats_out->bytes_checksummed      = pl->payload_bytes;
                        stats_out->bytes_copied           = pl->payload_bytes;
                    }
                    if (own_p) free(pl);
                    return 0;
                } else {
                    /* Selective Bucket-Only Sparse-VMA pread: allocate virtual address range via
                     * MAP_ANONYMOUS (0 physical pages faulted) and pread ONLY the ~4-11 MiB of
                     * touched sconv4 + SWA/DFlash2 buckets instead of faulting all 130.4 MiB! */
                    size_t hot_pin_sz = sizeof(ik2_pfx_hdr_v2_t) + (size_t)hdr0.hot_delta_bytes;
                    if (hot_pin_sz <= map_sz) {
                        int sel_rc = selective_delta_tail_restore_v2(sess, fd, path, &hdr0,
                                                                     target_tokens, cur_live_tokens,
                                                                     want_hi, want_lo, bind, stats_out);
                        close(fd);
                        return sel_rc;
                    }
                }
            }
        }

        map = map_snapshot_anonymous_pread(fd, map_sz);
        close(fd);
        if (map == NULL) {
            (void)unlink(path);
            return -EBADMSG;
        }
        alloc_sz = map_sz;
    } else if (!(allow_delta && cur_live_tokens > target_tokens)) {
        /* Pinned hot-only buffer cannot serve a full COLD restore on a divergent branch! Evict & re-run via direct pread! */
        session_evict_pin_slot(sess, pin_slot);
        from_pin = false;
        return restore_from_snapshot_file(sess, path, target_tokens, want_hi, want_lo, want_layout_fp,
                                          false, cur_live_tokens, bind, stats_out);
    }

    const uint8_t *raw = (const uint8_t *)map;

    /* ---- Branch A: IK2PFX02 (v2) ---- */
    if (map_sz >= sizeof(ik2_pfx_hdr_v2_t) && memcmp(raw, IK2_PFX_MAGIC_V2, 8) == 0) {
        ik2_pfx_hdr_v2_t hdr;
        memcpy(&hdr, raw, sizeof(hdr));

        if (hdr.header_mac != compute_header_mac_v2(&hdr) ||
            hdr.version != IK2_PFX_VERSION ||
            hdr.num_virt_layers != IK2_NUM_VIRT_LAYERS ||
            hdr.num_stripes != IK2_PFX_NUM_STRIPES ||
            hdr.n_tokens != target_tokens ||
            hdr.merkle_hi != want_hi ||
            hdr.merkle_lo != want_lo ||
            !valid_dflash_ctx_v2(&hdr) ||
            (bind->dflash_kv_cap > 0u && hdr.dflash_ctx_len > bind->dflash_kv_cap) ||
            map_sz != sizeof(ik2_pfx_hdr_v2_t) + (size_t)hdr.payload_bytes ||
            hdr.payload_checksum != fold_stripe_root(hdr.stripe_hashes, hdr.payload_bytes)) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            (void)unlink(path);
            return -EBADMSG;
        }

        if (hdr.model_fingerprint != bind->model_fingerprint ||
            hdr.layout_fingerprint != want_layout_fp) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return -ENOENT;
        }

        bool own_plan = false;
        ik2_pfx_plan_t *plan = acquire_plan_buf(sess, &own_plan);
        if (!plan) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return -ENOMEM;
        }
        build_plan_v2(plan, bind, target_tokens);

        if ((uint64_t)plan->payload_bytes != hdr.payload_bytes ||
            (uint64_t)plan->hot_sconv_bytes != hdr.hot_sconv_bytes ||
            (uint64_t)plan->hot_delta_bytes != hdr.hot_delta_bytes) {
            if (own_plan) free(plan);
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            (void)unlink(path);
            return -EBADMSG;
        }

        const uint8_t *payload_base = raw + sizeof(ik2_pfx_hdr_v2_t);

        /* ---- Sub-branch A1: Differential Tail-Only Delta Restore ---- */
        if (allow_delta && cur_live_tokens > target_tokens &&
            (hdr.flags & IK2_PFX_FLAG_SEGREGATED_HOT) != 0u) {

            ik2_copy_list_t clist;
            clist.ops         = sess ? (ik2_copy_op_t *)sess->scratch_ops : NULL;
            clist.n_ops       = 0u;
            clist.cap_ops     = sess ? sess->scratch_ops_cap : 0u;
            clist.total_bytes = 0u;

            uint64_t swa_bkt_mask = 0ULL;
            uint64_t df_bkt_mask  = 0ULL;
            bool     need_df_pad  = false;
            int      op_rc        = 0;

            size_t sc_cur = 0u;
            for (size_t si = 0; si < plan->n_segs && sc_cur < plan->hot_sconv_bytes && op_rc == 0; ++si) {
                const ik2_pfx_seg_t *seg = &plan->segs[si];
                size_t take = plan->hot_sconv_bytes - sc_cur;
                if (take > seg->len) take = seg->len;
                op_rc   = push_copy_op(&clist, seg->ptr, payload_base + seg->file_off, take);
                sc_cur += take;
            }

            for (uint32_t vl = 0; vl < IK2_NUM_VIRT_LAYERS && op_rc == 0; ++vl) {
                const ik2_pfx_vlayer_bind_t *vb = &bind->vl[vl];
                if (vb->is_full_attn) continue;

                uint32_t r_lo[2], r_hi[2];
                uint32_t nr = compute_overwritten_ring_ranges(target_tokens, cur_live_tokens,
                                                              vb->kv_cap, r_lo, r_hi);
                if (nr == 0u) continue;

                uint32_t live = plan->swa_layer_live[vl];
                uint32_t span = bucket_slot_span(live, IK2_PFX_SWA_BUCKETS);
                size_t base_k = plan->swa_layer_off[vl];
                size_t base_v = base_k + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;
                size_t base_s = base_v + (size_t)IK2_KV_HEADS * (size_t)live * (size_t)IK2_HEAD_DIM;

                for (uint32_t ri = 0; ri < nr && op_rc == 0; ++ri) {
                    uint32_t slo = r_lo[ri], shi = r_hi[ri];
                    uint32_t cnt = shi - slo;
                    for (uint32_t b = slo / span; b <= (shi - 1u) / span && b < IK2_PFX_SWA_BUCKETS; ++b) {
                        swa_bkt_mask |= (1ULL << b);
                    }

                    size_t kb = (size_t)cnt * (size_t)IK2_HEAD_DIM;
                    size_t sb = (size_t)cnt * 2u * sizeof(float);
                    for (uint32_t h = 0; h < IK2_KV_HEADS && op_rc == 0; ++h) {
                        op_rc = push_copy_op(&clist,
                                             (uint8_t *)vb->k_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                             payload_base + base_k + ((size_t)h * (size_t)live + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                             kb);
                        if (op_rc != 0) break;
                        op_rc = push_copy_op(&clist,
                                             (uint8_t *)vb->v_cache + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                             payload_base + base_v + ((size_t)h * (size_t)live + (size_t)slo) * (size_t)IK2_HEAD_DIM,
                                             kb);
                        if (op_rc != 0) break;
                        op_rc = push_copy_op(&clist,
                                             (uint8_t *)vb->kv_scale + ((size_t)h * (size_t)vb->kv_cap + (size_t)slo) * 2u * sizeof(float),
                                             payload_base + base_s + ((size_t)h * (size_t)live + (size_t)slo) * 2u * sizeof(float),
                                             sb);
                    }
                }
            }

            if (op_rc == 0 && bind->dflash_kv != NULL && bind->dflash_kv_bytes > 0u) {
                if (plan->has_dflash_ring && (hdr.flags & IK2_PFX_FLAG_DFLASH_RING) != 0u) {
                    uint32_t r_lo[2], r_hi[2];
                    uint32_t nr = compute_overwritten_ring_ranges(target_tokens, cur_live_tokens,
                                                                  plan->df_cap, r_lo, r_hi);
                    uint32_t span = bucket_slot_span(plan->df_cap, IK2_PFX_DFLASH_BUCKETS);
                    size_t plane_stride        = (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
                    uint8_t *df_dst_base       = (uint8_t *)bind->dflash_kv;
                    const uint8_t *df_src_base = payload_base + plan->dflash_off;

                    for (uint32_t ri = 0; ri < nr && op_rc == 0; ++ri) {
                        uint32_t slo = r_lo[ri], shi = r_hi[ri];
                        size_t slice_b = (size_t)(shi - slo) * (size_t)plan->df_tok_bytes;
                        for (uint32_t b = slo / span; b <= (shi - 1u) / span && b < IK2_PFX_DFLASH_BUCKETS; ++b) {
                            df_bkt_mask |= (1ULL << b);
                        }
                        for (uint32_t p = 0; p < plan->df_planes && op_rc == 0; ++p) {
                            size_t off = (size_t)p * plane_stride + (size_t)slo * (size_t)plan->df_tok_bytes;
                            op_rc = push_copy_op(&clist, df_dst_base + off, df_src_base + off, slice_b);
                        }
                    }

                    size_t ring_used = (size_t)plan->df_planes * (size_t)plan->df_stride_slots * (size_t)plan->df_tok_bytes;
                    if (plan->df_stride_slots > plan->df_cap || ring_used < bind->dflash_kv_bytes) {
                        need_df_pad = true;
                    }
                    if (op_rc == 0 && plan->df_stride_slots > plan->df_cap) {
                        size_t pad_b = (size_t)(plan->df_stride_slots - plan->df_cap) * (size_t)plan->df_tok_bytes;
                        for (uint32_t p = 0; p < plan->df_planes && op_rc == 0; ++p) {
                            size_t off = (size_t)p * plane_stride + (size_t)plan->df_cap * (size_t)plan->df_tok_bytes;
                            op_rc = push_copy_op(&clist, df_dst_base + off, df_src_base + off, pad_b);
                        }
                    }
                    if (op_rc == 0 && ring_used < bind->dflash_kv_bytes) {
                        op_rc = push_copy_op(&clist, df_dst_base + ring_used, df_src_base + ring_used,
                                             bind->dflash_kv_bytes - ring_used);
                    }
                } else {
                    df_bkt_mask = UINT64_MAX;
                    op_rc = push_copy_op(&clist, (uint8_t *)bind->dflash_kv,
                                         payload_base + plan->dflash_off, bind->dflash_kv_bytes);
                }
            }

            if (sess != NULL) {
                sess->scratch_ops     = clist.ops;
                sess->scratch_ops_cap = clist.cap_ops;
            }

            if (op_rc != 0) {
                if (!sess) free(clist.ops);
                if (own_plan) free(plan);
                release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
                return op_rc;
            }

            /* PRE-COMMIT DELTA VERIFICATION: verify sconv4 + touched SWA & DFlash buckets BEFORE writing 1 byte! */
            ik2_delta_verify_ctx_t vctx;
            memset(&vctx, 0, sizeof(vctx));
            vctx.plan         = plan;
            vctx.bind         = bind;
            vctx.hdr          = &hdr;
            vctx.payload_base = payload_base;
            vctx.need_df_pad  = need_df_pad;
            atomic_init(&vctx.bytes_hashed, 0u);
            atomic_init(&vctx.any_bad, 0);

            for (uint32_t b = 0; b < IK2_PFX_SWA_BUCKETS; ++b) {
                if (swa_bkt_mask & (1ULL << b)) vctx.swa_bkt_list[vctx.n_swa_bkts++] = b;
            }
            for (uint32_t b = 0; b < IK2_PFX_DFLASH_BUCKETS; ++b) {
                if (df_bkt_mask & (1ULL << b)) vctx.df_bkt_list[vctx.n_df_bkts++] = b;
            }

            uint32_t n_vtasks = 1u + vctx.n_swa_bkts + vctx.n_df_bkts + (need_df_pad ? 1u : 0u);
            pool_run_tasks(n_vtasks, (clist.total_bytes >= IK2_PFX_PARALLEL_MIN_BYTES || n_vtasks > 1u),
                           delta_verify_worker, &vctx);

            if (atomic_load_explicit(&vctx.any_bad, memory_order_relaxed) != 0) {
                if (!sess) free(clist.ops);
                if (own_plan) free(plan);
                release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
                (void)unlink(path);
                return -EBADMSG;
            }

            uint32_t copy_chunks = (clist.total_bytes >= IK2_PFX_PARALLEL_MIN_BYTES && clist.n_ops >= 16u)
                                       ? IK2_PFX_COPY_CHUNKS : 1u;
            ik2_delta_copy_ctx_t cctx = {
                .ops        = clist.ops,
                .n_ops      = clist.n_ops,
                .num_chunks = copy_chunks
            };
            pool_run_tasks(copy_chunks, (copy_chunks > 1u), delta_copy_worker, &cctx);

            bind->dflash_ctx_len = hdr.dflash_ctx_len;
            if (stats_out) {
                stats_out->mode                   = IK2_PFX_MODE_DELTA_TAIL;
                stats_out->prev_live_tokens       = cur_live_tokens;
                stats_out->restored_tokens        = target_tokens;
                stats_out->snapshot_payload_bytes = plan->payload_bytes;
                stats_out->bytes_checksummed      = atomic_load_explicit(&vctx.bytes_hashed, memory_order_relaxed);
                stats_out->bytes_copied           = clist.total_bytes;
            }

            if (!sess) free(clist.ops);
            if (own_plan) free(plan);
            release_or_pin_mapping(sess, from_pin, pin_slot, true, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return 0;
        }

        /* ---- Sub-branch A2: Cold Full Pre-Commit Parallel Restore ---- */
        if (alloc_sz < map_sz) {
            if (own_plan) free(plan);
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return restore_from_snapshot_file(sess, path, target_tokens, want_hi, want_lo, want_layout_fp,
                                              false, cur_live_tokens, bind, stats_out);
        }
        bool use_par = (plan->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);

        ik2_verify_stripes_ctx_t vctx = {
            .payload_base  = payload_base,
            .payload_bytes = plan->payload_bytes,
            .hdr           = &hdr
        };
        atomic_init(&vctx.any_bad, 0);
        pool_run_tasks(IK2_PFX_NUM_STRIPES, use_par, verify_stripe_worker, &vctx);

        if (atomic_load_explicit(&vctx.any_bad, memory_order_relaxed) != 0) {
            if (own_plan) free(plan);
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            (void)unlink(path);
            return -EBADMSG;
        }

        uint32_t copy_chunks = use_par ? IK2_PFX_COPY_CHUNKS : 1u;
        ik2_scatter_copy_ctx_t cctx = {
            .plan         = plan,
            .payload_base = payload_base,
            .num_chunks   = copy_chunks
        };
        pool_run_tasks(copy_chunks, use_par, scatter_copy_worker, &cctx);

        bind->dflash_ctx_len = hdr.dflash_ctx_len;
        if (stats_out) {
            stats_out->mode                   = IK2_PFX_MODE_COLD_MMAP;
            stats_out->prev_live_tokens       = cur_live_tokens;
            stats_out->restored_tokens        = target_tokens;
            stats_out->snapshot_payload_bytes = plan->payload_bytes;
            stats_out->bytes_checksummed      = plan->payload_bytes;
            stats_out->bytes_copied           = plan->payload_bytes;
        }

        if (own_plan) free(plan);
        release_or_pin_mapping(sess, from_pin, pin_slot, true, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
        return 0;
    }

    /* ---- Branch B: Legacy IK2PFX01 Fallback (Pre-Commit mmap Checksum + Parallel Copy) ---- */
    if (memcmp(raw, IK2_PFX_MAGIC_V1, 8) == 0) {
        ik2_pfx_hdr_v1_t hdr1;
        memcpy(&hdr1, raw, sizeof(hdr1));

        if (hdr1.version != IK2_PFX_VERSION_V1 ||
            hdr1.num_virt_layers != IK2_NUM_VIRT_LAYERS ||
            hdr1.n_tokens != target_tokens ||
            hdr1.dflash_ctx_len > hdr1.n_tokens ||
            (bind->dflash_kv_cap > 0u && hdr1.dflash_ctx_len > bind->dflash_kv_cap) ||
            hdr1.merkle_hi != want_hi ||
            hdr1.merkle_lo != want_lo ||
            map_sz != sizeof(ik2_pfx_hdr_v1_t) + (size_t)hdr1.payload_bytes) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            (void)unlink(path);
            return -EBADMSG;
        }
        if (hdr1.model_fingerprint != bind->model_fingerprint) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return -ENOENT;
        }

        bool own_plan1 = false;
        ik2_pfx_plan_t *plan1 = acquire_plan_buf(sess, &own_plan1);
        if (!plan1) {
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return -ENOMEM;
        }
        build_plan_v1(plan1, bind, target_tokens);
        if ((uint64_t)plan1->payload_bytes != hdr1.payload_bytes) {
            if (own_plan1) free(plan1);
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            return -ENOENT;
        }

        const uint8_t *payload_base = raw + sizeof(ik2_pfx_hdr_v1_t);
        uint64_t chk = ik2_v1_checksum_span(payload_base, plan1->payload_bytes);
        if (chk != hdr1.payload_checksum) {
            if (own_plan1) free(plan1);
            release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
            (void)unlink(path);
            return -EBADMSG;
        }

        bool use_par = (plan1->payload_bytes >= IK2_PFX_PARALLEL_MIN_BYTES);
        uint32_t copy_chunks = use_par ? IK2_PFX_COPY_CHUNKS : 1u;
        ik2_scatter_copy_ctx_t cctx = {
            .plan         = plan1,
            .payload_base = payload_base,
            .num_chunks   = copy_chunks
        };
        pool_run_tasks(copy_chunks, use_par, scatter_copy_worker, &cctx);

        bind->dflash_ctx_len = hdr1.dflash_ctx_len;
        if (stats_out) {
            stats_out->mode                   = IK2_PFX_MODE_COLD_MMAP;
            stats_out->prev_live_tokens       = cur_live_tokens;
            stats_out->restored_tokens        = target_tokens;
            stats_out->snapshot_payload_bytes = plan1->payload_bytes;
            stats_out->bytes_checksummed      = plan1->payload_bytes;
            stats_out->bytes_copied           = plan1->payload_bytes;
        }

        if (own_plan1) free(plan1);
        release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
        return 0;
    }

    release_or_pin_mapping(sess, from_pin, pin_slot, false, target_tokens, want_hi, want_lo, &st, map, map_sz, alloc_sz);
    (void)unlink(path);
    return -EBADMSG;
}

/* ============================================================================
 * 9. Session Watermark Management & Lookup/Restore Entry Points
 * ============================================================================ */

void ik2_prefix_session_init(ik2_prefix_session_t *sess) {
    if (!sess) return;
    memset(sess, 0, sizeof(*sess));
}

void ik2_prefix_session_invalidate(ik2_prefix_session_t *sess) {
    if (!sess) return;
    sess->active             = false;
    sess->cur_live_tokens    = 0u;
    sess->cur_dflash_ctx_len = 0u;
    sess->num_blocks         = 0u;
    sess->num_exact_pts      = 0u;
    sess->has_last_base      = false;
    sess->last_base_tokens   = 0u;
}

void ik2_prefix_session_free(ik2_prefix_session_t *sess) {
    if (!sess) return;
    for (uint32_t i = 0; i < IK2_PFX_SESSION_MAX_PINS; ++i) {
        session_evict_pin_slot(sess, i);
    }
    if (sess->sparse_vma && sess->sparse_vma_cap > 0u) {
        munmap(sess->sparse_vma, sess->sparse_vma_cap);
    }
    free(sess->scratch_plan);
    free(sess->scratch_ops);
    free(sess->blk_hi);
    free(sess->blk_lo);
    memset(sess, 0, sizeof(*sess));
}

static int session_ensure_blocks(ik2_prefix_session_t *sess, uint32_t want_blocks) {
    if (want_blocks <= sess->cap_blocks) return 0;
    uint32_t new_cap = sess->cap_blocks ? sess->cap_blocks : 256u;
    while (new_cap < want_blocks) new_cap *= 2u;

    uint64_t *nh = (uint64_t *)realloc(sess->blk_hi, (size_t)(new_cap + 1u) * sizeof(uint64_t));
    if (!nh) return -ENOMEM;
    sess->blk_hi = nh;

    uint64_t *nl = (uint64_t *)realloc(sess->blk_lo, (size_t)(new_cap + 1u) * sizeof(uint64_t));
    if (!nl) return -ENOMEM;
    sess->blk_lo = nl;

    sess->cap_blocks = new_cap;
    return 0;
}

static void session_record_exact_pt(ik2_prefix_session_t *sess,
                                    uint32_t n_tokens,
                                    uint32_t dflash_ctx_len,
                                    uint64_t hi,
                                    uint64_t lo) {
    for (uint32_t i = 0; i < sess->num_exact_pts; ++i) {
        if (sess->exact_pts[i].n_tokens == n_tokens) {
            sess->exact_pts[i].dflash_ctx_len = dflash_ctx_len;
            sess->exact_pts[i].hi             = hi;
            sess->exact_pts[i].lo             = lo;
            return;
        }
    }
    if (sess->num_exact_pts < IK2_PFX_SESSION_MAX_EXACT) {
        sess->exact_pts[sess->num_exact_pts++] = (ik2_pfx_exact_pt_t){
            .n_tokens = n_tokens, .dflash_ctx_len = dflash_ctx_len, .hi = hi, .lo = lo
        };
    } else {
        memmove(&sess->exact_pts[0], &sess->exact_pts[1],
                (IK2_PFX_SESSION_MAX_EXACT - 1u) * sizeof(ik2_pfx_exact_pt_t));
        sess->exact_pts[IK2_PFX_SESSION_MAX_EXACT - 1u] = (ik2_pfx_exact_pt_t){
            .n_tokens = n_tokens, .dflash_ctx_len = dflash_ctx_len, .hi = hi, .lo = lo
        };
    }
}

static bool session_matches_prefix(const ik2_prefix_session_t *sess,
                                   const ik2_pfx_bind_t *bind,
                                   uint64_t layout_fp,
                                   uint64_t ptr_fp,
                                   uint32_t target_tokens,
                                   uint64_t want_hi,
                                   uint64_t want_lo,
                                   uint32_t *saved_df_ctx_out) {
    if (!sess || !sess->active || target_tokens == 0u) return false;
    if (sess->cur_live_tokens < target_tokens) return false;
    if (sess->model_fingerprint != bind->model_fingerprint ||
        sess->layout_fingerprint != layout_fp ||
        sess->bind_ptr_fingerprint != ptr_fp) {
        return false;
    }

    for (uint32_t i = 0; i < sess->num_exact_pts; ++i) {
        const ik2_pfx_exact_pt_t *pt = &sess->exact_pts[i];
        if (pt->n_tokens == target_tokens) {
            if (pt->hi == want_hi && pt->lo == want_lo) {
                if (saved_df_ctx_out) *saved_df_ctx_out = pt->dflash_ctx_len;
                return true;
            }
            return false;
        }
    }

    if ((target_tokens % IK2_PFX_BLOCK_TOKENS) == 0u) {
        uint32_t blk = target_tokens / IK2_PFX_BLOCK_TOKENS;
        if (blk <= sess->num_blocks &&
            sess->blk_hi[blk] == want_hi &&
            sess->blk_lo[blk] == want_lo) {
            if (saved_df_ctx_out) {
                uint32_t df_cap = bind->dflash_kv_cap;
                *saved_df_ctx_out = (df_cap > 0u && target_tokens > df_cap) ? df_cap : target_tokens;
            }
            return true;
        }
    }
    return false;
}

/* Fast O(1) watermark update using already-computed block chains */
static void session_commit_restored(ik2_prefix_session_t *sess,
                                    const uint32_t *tokens,
                                    const uint64_t *blk_hi_1idx,
                                    const uint64_t *blk_lo_1idx,
                                    uint32_t restored_tokens,
                                    uint64_t tip_hi,
                                    uint64_t tip_lo,
                                    uint64_t layout_fp,
                                    uint64_t ptr_fp,
                                    const ik2_pfx_bind_t *bind) {
    if (!sess) return;
    uint32_t n_blocks = restored_tokens / IK2_PFX_BLOCK_TOKENS;
    if (session_ensure_blocks(sess, n_blocks) != 0) return;

    if (n_blocks > 0u && blk_hi_1idx && blk_lo_1idx) {
        memcpy(sess->blk_hi + 1u, blk_hi_1idx + 1u, (size_t)n_blocks * sizeof(uint64_t));
        memcpy(sess->blk_lo + 1u, blk_lo_1idx + 1u, (size_t)n_blocks * sizeof(uint64_t));
    }

    uint32_t w = 0u;
    for (uint32_t r = 0; r < sess->num_exact_pts; ++r) {
        ik2_pfx_exact_pt_t pt = sess->exact_pts[r];
        if (pt.n_tokens < restored_tokens && tokens != NULL) {
            uint64_t chk_hi = 0ULL, chk_lo = 0ULL;
            if ((pt.n_tokens % IK2_PFX_BLOCK_TOKENS) == 0u && blk_hi_1idx && blk_lo_1idx) {
                uint32_t b = pt.n_tokens / IK2_PFX_BLOCK_TOKENS;
                chk_hi = blk_hi_1idx[b];
                chk_lo = blk_lo_1idx[b];
            } else {
                ik2_pfx_merkle128_v2(tokens, pt.n_tokens, bind->model_fingerprint, &chk_hi, &chk_lo);
            }
            if (chk_hi == pt.hi && chk_lo == pt.lo) {
                sess->exact_pts[w++] = pt;
            }
        }
    }
    sess->num_exact_pts = w;
    session_record_exact_pt(sess, restored_tokens, bind->dflash_ctx_len, tip_hi, tip_lo);

    sess->active               = true;
    sess->model_fingerprint    = bind->model_fingerprint;
    sess->layout_fingerprint   = layout_fp;
    sess->bind_ptr_fingerprint = ptr_fp;
    sess->cur_live_tokens      = restored_tokens;
    sess->cur_dflash_ctx_len   = bind->dflash_ctx_len;
    sess->num_blocks           = n_blocks;
}

int ik2_prefix_session_set_live(ik2_prefix_session_t *sess,
                                const uint32_t *tokens,
                                uint32_t live_tokens,
                                const ik2_pfx_bind_t *bind) {
    if (!sess || (!tokens && live_tokens > 0u)) return -EINVAL;
    int vr = validate_bind(bind, live_tokens);
    if (vr != 0) return vr;

    if (live_tokens == 0u) {
        ik2_prefix_session_invalidate(sess);
        return 0;
    }

    uint32_t n_blocks = live_tokens / IK2_PFX_BLOCK_TOKENS;
    int rc = session_ensure_blocks(sess, n_blocks);
    if (rc != 0) return rc;

    uint64_t layout_fp = compute_layout_fingerprint(bind);
    uint64_t ptr_fp    = compute_bind_ptr_fingerprint(bind);
    uint64_t tip_hi = 0ULL, tip_lo = 0ULL;
    merkle_compute_chain(tokens, live_tokens, bind->model_fingerprint,
                         sess->blk_hi, sess->blk_lo, &tip_hi, &tip_lo);

    uint32_t w = 0u;
    for (uint32_t r = 0; r < sess->num_exact_pts; ++r) {
        ik2_pfx_exact_pt_t pt = sess->exact_pts[r];
        if (pt.n_tokens < live_tokens) {
            uint64_t chk_hi = 0ULL, chk_lo = 0ULL;
            if ((pt.n_tokens % IK2_PFX_BLOCK_TOKENS) == 0u) {
                uint32_t b = pt.n_tokens / IK2_PFX_BLOCK_TOKENS;
                chk_hi = sess->blk_hi[b];
                chk_lo = sess->blk_lo[b];
            } else {
                ik2_pfx_merkle128_v2(tokens, pt.n_tokens, bind->model_fingerprint, &chk_hi, &chk_lo);
            }
            if (chk_hi == pt.hi && chk_lo == pt.lo) {
                sess->exact_pts[w++] = pt;
            }
        }
    }
    sess->num_exact_pts = w;
    session_record_exact_pt(sess, live_tokens, bind->dflash_ctx_len, tip_hi, tip_lo);

    sess->active               = true;
    sess->model_fingerprint    = bind->model_fingerprint;
    sess->layout_fingerprint   = layout_fp;
    sess->bind_ptr_fingerprint = ptr_fp;
    sess->cur_live_tokens      = live_tokens;
    sess->cur_dflash_ctx_len   = bind->dflash_ctx_len;
    sess->num_blocks           = n_blocks;
    return 0;
}

int ik2_prefix_cache_save_session(ik2_prefix_session_t *sess,
                                  const char *cache_dir,
                                  const uint32_t *tokens,
                                  uint32_t n_tokens,
                                  const ik2_pfx_bind_t *bind) {
    if (!cache_dir || !cache_dir[0] || !tokens || n_tokens == 0u) return -EINVAL;
    int vr = validate_bind(bind, n_tokens);
    if (vr != 0) return vr;

    /* Fast 1-hop IK2PFX03 incremental delta save when advancing <= 2048 tokens past a saved IK2PFX02 base! */
    if (sess && sess->has_last_base &&
        sess->last_base_tokens >= 256u &&
        n_tokens > sess->last_base_tokens &&
        (n_tokens - sess->last_base_tokens) <= IK2_PFX_MAX_DELTA_TOKENS &&
        sess->model_fingerprint == bind->model_fingerprint) {
        uint64_t bhi = 0ULL, blo = 0ULL;
        ik2_pfx_merkle128_v2(tokens, sess->last_base_tokens, bind->model_fingerprint, &bhi, &blo);
        if (bhi == sess->last_base_hi && blo == sess->last_base_lo) {
            if (ik2_pfx_cache_save_delta_v3(cache_dir, tokens, sess->last_base_tokens,
                                            bhi, blo, n_tokens, bind) == 0) {
                return ik2_prefix_session_set_live(sess, tokens, n_tokens, bind);
            }
        }
    }

    int rc = ik2_pfx_cache_save_v2(cache_dir, tokens, n_tokens, bind);
    if (rc != 0) return rc;
    if (sess) {
        rc = ik2_prefix_session_set_live(sess, tokens, n_tokens, bind);
        if (rc == 0) {
            uint64_t hi = 0ULL, lo = 0ULL;
            ik2_pfx_merkle128_v2(tokens, n_tokens, bind->model_fingerprint, &hi, &lo);
            sess->has_last_base    = true;
            sess->last_base_tokens = n_tokens;
            sess->last_base_hi     = hi;
            sess->last_base_lo     = lo;
        }
    }
    return rc;
}

static int lookup_and_restore_internal(ik2_prefix_session_t *sess,
                                       const char *cache_dir,
                                       const uint32_t *tokens,
                                       uint32_t n_tokens,
                                       ik2_pfx_bind_t *bind,
                                       uint32_t *restored_tokens_out,
                                       ik2_pfx_restore_stats_t *stats_out) {
    if (restored_tokens_out) *restored_tokens_out = 0u;
    if (stats_out) memset(stats_out, 0, sizeof(*stats_out));

    if (!cache_dir || !cache_dir[0] || !tokens || !restored_tokens_out) return -EINVAL;
    if (n_tokens == 0u) return -ENOENT;

    int vr = validate_bind(bind, 0u);
    if (vr != 0) return vr;

    uint32_t full_blocks = n_tokens / IK2_PFX_BLOCK_TOKENS;
    uint64_t stk_hi[IK2_PFX_STACK_BLOCKS + 1u];
    uint64_t stk_lo[IK2_PFX_STACK_BLOCKS + 1u];
    uint64_t *blk_hi   = stk_hi;
    uint64_t *blk_lo   = stk_lo;
    bool      heap_blk = false;

    if (full_blocks > IK2_PFX_STACK_BLOCKS) {
        blk_hi = (uint64_t *)malloc((size_t)(full_blocks + 1u) * sizeof(uint64_t));
        blk_lo = (uint64_t *)malloc((size_t)(full_blocks + 1u) * sizeof(uint64_t));
        if (!blk_hi || !blk_lo) {
            free(blk_hi);
            free(blk_lo);
            return -ENOMEM;
        }
        heap_blk = true;
    }

    uint64_t tip_hi = 0ULL, tip_lo = 0ULL;
    merkle_compute_chain(tokens, n_tokens, bind->model_fingerprint,
                         blk_hi, blk_lo, &tip_hi, &tip_lo);

    uint64_t layout_fp = compute_layout_fingerprint(bind);
    uint64_t ptr_fp    = sess ? compute_bind_ptr_fingerprint(bind) : 0ULL;
    char path[PATH_MAX];

    /* 1. If n_tokens is not a 64-token multiple, probe exact n_tokens first */
    if ((n_tokens % IK2_PFX_BLOCK_TOKENS) != 0u && validate_bind(bind, n_tokens) == 0) {
        uint32_t saved_df = 0u;
        bool pfx_match = session_matches_prefix(sess, bind, layout_fp, ptr_fp,
                                                n_tokens, tip_hi, tip_lo, &saved_df);
        if (pfx_match && sess->cur_live_tokens == n_tokens) {
            bind->dflash_ctx_len = saved_df;
            *restored_tokens_out = n_tokens;
            if (stats_out) {
                stats_out->mode             = IK2_PFX_MODE_EXACT_NOOP;
                stats_out->prev_live_tokens = sess->cur_live_tokens;
                stats_out->restored_tokens  = n_tokens;
            }
            if (heap_blk) { free(blk_hi); free(blk_lo); }
            return 0;
        }

        format_snapshot_path(path, sizeof(path), cache_dir, n_tokens, tip_hi, tip_lo);
        int rc = restore_from_snapshot_file(sess, path, n_tokens, tip_hi, tip_lo, layout_fp,
                                            pfx_match, sess ? sess->cur_live_tokens : 0u,
                                            bind, stats_out);
        if (rc == 0) {
            *restored_tokens_out = n_tokens;
            session_commit_restored(sess, tokens, blk_hi, blk_lo, n_tokens, tip_hi, tip_lo, layout_fp, ptr_fp, bind);
            if (heap_blk) { free(blk_hi); free(blk_lo); }
            return 0;
        }
    }

    /* 2. Probe 64-token Block-Merkle boundaries from longest (full_blocks * 64) down to 64 */
    for (uint32_t b = full_blocks; b >= 1u; --b) {
        uint32_t cand_tok = b * IK2_PFX_BLOCK_TOKENS;
        if (validate_bind(bind, cand_tok) != 0) continue;

        uint64_t hi = blk_hi[b];
        uint64_t lo = blk_lo[b];
        uint32_t saved_df = 0u;
        bool pfx_match = session_matches_prefix(sess, bind, layout_fp, ptr_fp,
                                                cand_tok, hi, lo, &saved_df);

        if (pfx_match && sess->cur_live_tokens == cand_tok) {
            bind->dflash_ctx_len = saved_df;
            *restored_tokens_out = cand_tok;
            if (stats_out) {
                stats_out->mode             = IK2_PFX_MODE_EXACT_NOOP;
                stats_out->prev_live_tokens = sess->cur_live_tokens;
                stats_out->restored_tokens  = cand_tok;
            }
            if (heap_blk) { free(blk_hi); free(blk_lo); }
            return 0;
        }

        format_snapshot_path(path, sizeof(path), cache_dir, cand_tok, hi, lo);
        int rc = restore_from_snapshot_file(sess, path, cand_tok, hi, lo, layout_fp,
                                            pfx_match, sess ? sess->cur_live_tokens : 0u,
                                            bind, stats_out);
        if (rc == 0) {
            *restored_tokens_out = cand_tok;
            session_commit_restored(sess, tokens, blk_hi, blk_lo, cand_tok, hi, lo, layout_fp, ptr_fp, bind);
            if (heap_blk) { free(blk_hi); free(blk_lo); }
            return 0;
        }
    }

    if (heap_blk) { free(blk_hi); free(blk_lo); }
    return -ENOENT;
}

int ik2_pfx_cache_lookup_and_restore_v2(const char *cache_dir,
                                        const uint32_t *tokens,
                                        uint32_t n_tokens,
                                        ik2_pfx_bind_t *bind,
                                        uint32_t *restored_tokens_out) {
    return lookup_and_restore_internal(NULL, cache_dir, tokens, n_tokens,
                                       bind, restored_tokens_out, NULL);
}

int ik2_prefix_cache_restore_session(ik2_prefix_session_t *sess,
                                     const char *cache_dir,
                                     const uint32_t *tokens,
                                     uint32_t n_tokens,
                                     ik2_pfx_bind_t *bind,
                                     uint32_t *restored_tokens_out,
                                     ik2_pfx_restore_stats_t *stats_out) {
    return lookup_and_restore_internal(sess, cache_dir, tokens, n_tokens,
                                       bind, restored_tokens_out, stats_out);
}

/* ============================================================================
 * Round-1 Exact Signature Wrappers
 * ============================================================================ */
void ik2_prefix_merkle128(uint64_t model_fp, uint32_t loop_passes,
                          const uint32_t *tokens, uint32_t n_tokens,
                          uint64_t *hi_out, uint64_t *lo_out) {
    uint64_t eff = model_fp ^ ((uint64_t)loop_passes * 0x517CC1B727220A95ULL);
    ik2_pfx_merkle128_v2(tokens, n_tokens, eff, hi_out, lo_out);
}

int ik2_prefix_cache_save(const char *cache_dir,
                          const ik2_prefix_binding_t *bind,
                          const uint32_t *tokens,
                          uint32_t n_tokens) {
    return ik2_pfx_cache_save_v2(cache_dir, tokens, n_tokens, bind);
}

int ik2_prefix_cache_lookup_and_restore(const char *cache_dir,
                                        ik2_prefix_binding_t *bind,
                                        const uint32_t *tokens,
                                        uint32_t max_restore_tokens,
                                        uint32_t *restored_tokens_out) {
    return ik2_pfx_cache_lookup_and_restore_v2(cache_dir, tokens, max_restore_tokens, bind, restored_tokens_out);
}


/* ============================================================================
 * 10. Wave-3: IK2MEMO1 MAC-Certified Deterministic Continuation Ledger
 * ============================================================================ */

typedef struct {
    char     magic[8];          /* "IK2MEMO1" */
    uint32_t version;           /* 1u */
    uint32_t flags;             /* IK2_MEMO_FLAG_EOS */
    uint32_t n_prompt;
    uint32_t n_gen;
    uint64_t merkle_hi;
    uint64_t merkle_lo;
    uint64_t prompt_hash64;
    uint64_t memo_fingerprint;
    uint64_t gen_mac64;
    uint64_t reserved[6];
    uint64_t header_mac;
} ik2_memo_hdr_t;

uint64_t ik2_prefix_memo_fingerprint(uint64_t model_fingerprint,
                                     uint32_t prefill_passes,
                                     uint32_t decode_passes,
                                     bool     use_shortlist) {
    uint64_t mix[3] = {
        model_fingerprint,
        ((uint64_t)(prefill_passes & 0xFFu) << 16) |
        ((uint64_t)(decode_passes  & 0xFFu) <<  8) |
        (use_shortlist ? 1ULL : 0ULL),
        0x494B324D454D4F31ULL
    };
    return ik2_hash64_span(mix, sizeof(mix), 0x9E3779B97F4A7C15ULL);
}

static void format_memo_path(char *out, size_t cap, const char *cache_dir,
                             uint32_t n_prompt, uint64_t hi, uint64_t lo) {
    (void)snprintf(out, cap, "%s/ik2memo_%u_%016" PRIx64 "%016" PRIx64 ".bin",
                   cache_dir, n_prompt, hi, lo);
}

int ik2_prefix_memo_save(const char *cache_dir,
                         uint64_t memo_fingerprint,
                         const uint32_t *prompt_tokens,
                         uint32_t n_prompt,
                         const uint32_t *gen_tokens,
                         uint32_t n_gen,
                         bool hit_eos) {
    if (!cache_dir || !cache_dir[0] || !prompt_tokens || n_prompt == 0u ||
        !gen_tokens || n_gen == 0u || n_gen > (1u << 20)) {
        return -EINVAL;
    }
    if (mkdir(cache_dir, 0755) != 0 && errno != EEXIST) {
        return -errno;
    }

    uint64_t hi = 0ULL, lo = 0ULL;
    ik2_pfx_merkle128_v2(prompt_tokens, n_prompt, memo_fingerprint, &hi, &lo);
    uint64_t p_hash = ik2_hash64_span(prompt_tokens, (size_t)n_prompt * sizeof(uint32_t),
                                      memo_fingerprint ^ 0x50524F4D50544D41ULL);

    char final_path[PATH_MAX];
    format_memo_path(final_path, sizeof(final_path), cache_dir, n_prompt, hi, lo);

    /* Do not overwrite a longer already-verified continuation with a shorter non-EOS prefix */
    {
        int efd = open(final_path, O_RDONLY | O_CLOEXEC);
        if (efd >= 0) {
            ik2_memo_hdr_t eh;
            if (pread(efd, &eh, sizeof(eh), 0) == (ssize_t)sizeof(eh)) {
                uint64_t emac = ik2_hash64_span(&eh, offsetof(ik2_memo_hdr_t, header_mac), 0x4D454D4F48445231ULL);
                if (memcmp(eh.magic, IK2_MEMO_MAGIC, 8) == 0 &&
                    eh.version == IK2_MEMO_VERSION &&
                    eh.header_mac == emac &&
                    eh.memo_fingerprint == memo_fingerprint &&
                    eh.prompt_hash64 == p_hash &&
                    (eh.n_gen > n_gen || (eh.n_gen == n_gen && ((eh.flags & IK2_MEMO_FLAG_EOS) != 0u || !hit_eos)))) {
                    close(efd);
                    return 0;
                }
            }
            close(efd);
        }
    }

    ik2_memo_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, IK2_MEMO_MAGIC, 8);
    hdr.version          = IK2_MEMO_VERSION;
    hdr.flags            = hit_eos ? IK2_MEMO_FLAG_EOS : 0u;
    hdr.n_prompt         = n_prompt;
    hdr.n_gen            = n_gen;
    hdr.merkle_hi        = hi;
    hdr.merkle_lo        = lo;
    hdr.prompt_hash64    = p_hash;
    hdr.memo_fingerprint = memo_fingerprint;
    hdr.gen_mac64        = ik2_hash64_span(gen_tokens, (size_t)n_gen * sizeof(uint32_t),
                                           p_hash ^ 0x47454E544F4B4D41ULL);
    hdr.header_mac       = ik2_hash64_span(&hdr, offsetof(ik2_memo_hdr_t, header_mac), 0x4D454D4F48445231ULL);

    char tmp_path[PATH_MAX];
    int n_fmt = snprintf(tmp_path, sizeof(tmp_path), "%s/.ik2memo_tmp_%u_%d_XXXXXX",
                         cache_dir, n_prompt, (int)getpid());
    if (n_fmt <= 0 || (size_t)n_fmt >= sizeof(tmp_path)) return -ENAMETOOLONG;

    int fd = mkstemp(tmp_path);
    if (fd < 0) return -errno;

    struct iovec iov[2] = {
        { .iov_base = &hdr,               .iov_len = sizeof(hdr) },
        { .iov_base = (void *)gen_tokens, .iov_len = (size_t)n_gen * sizeof(uint32_t) }
    };
    int rc = writev_all(fd, iov, 2u);
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    if (rc == 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (close(fd) != 0 && rc == 0) rc = -errno;
    if (rc != 0) {
        (void)unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, final_path) != 0) {
        rc = -errno;
        (void)unlink(tmp_path);
        return rc;
    }
    pfx_enforce_disk_quota(cache_dir, final_path);
    return 0;
}

int ik2_prefix_memo_lookup(const char *cache_dir,
                           uint64_t memo_fingerprint,
                           const uint32_t *prompt_tokens,
                           uint32_t n_prompt,
                           uint32_t *out_gen_tokens,
                           uint32_t max_out_tokens,
                           uint32_t *n_restored_out,
                           bool *hit_eos_out) {
    if (n_restored_out) *n_restored_out = 0u;
    if (hit_eos_out) *hit_eos_out = false;
    if (!cache_dir || !cache_dir[0] || !prompt_tokens || n_prompt == 0u ||
        !out_gen_tokens || max_out_tokens == 0u) {
        return -EINVAL;
    }

    uint64_t hi = 0ULL, lo = 0ULL;
    ik2_pfx_merkle128_v2(prompt_tokens, n_prompt, memo_fingerprint, &hi, &lo);
    uint64_t p_hash = ik2_hash64_span(prompt_tokens, (size_t)n_prompt * sizeof(uint32_t),
                                      memo_fingerprint ^ 0x50524F4D50544D41ULL);

    char path[PATH_MAX];
    format_memo_path(path, sizeof(path), cache_dir, n_prompt, hi, lo);

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -errno;

    struct stat st;
    ik2_memo_hdr_t hdr;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ik2_memo_hdr_t) ||
        pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
        close(fd);
        (void)unlink(path);
        return -EBADMSG;
    }

    uint64_t want_hmac = ik2_hash64_span(&hdr, offsetof(ik2_memo_hdr_t, header_mac), 0x4D454D4F48445231ULL);
    if (memcmp(hdr.magic, IK2_MEMO_MAGIC, 8) != 0 ||
        hdr.version != IK2_MEMO_VERSION ||
        hdr.header_mac != want_hmac ||
        hdr.n_prompt != n_prompt ||
        hdr.n_gen == 0u || hdr.n_gen > (1u << 20) ||
        hdr.merkle_hi != hi || hdr.merkle_lo != lo ||
        (size_t)st.st_size != sizeof(ik2_memo_hdr_t) + (size_t)hdr.n_gen * sizeof(uint32_t)) {
        close(fd);
        (void)unlink(path);
        return -EBADMSG;
    }

    if (hdr.memo_fingerprint != memo_fingerprint || hdr.prompt_hash64 != p_hash) {
        close(fd);
        return -ENOENT;
    }

    size_t pay_bytes = (size_t)hdr.n_gen * sizeof(uint32_t);
    uint32_t *tmp = (uint32_t *)malloc(pay_bytes);
    if (!tmp) {
        close(fd);
        return -ENOMEM;
    }
    int rrc = pread_exact_span(fd, tmp, pay_bytes, sizeof(ik2_memo_hdr_t));
    close(fd);
    if (rrc != 0 ||
        ik2_hash64_span(tmp, pay_bytes, p_hash ^ 0x47454E544F4B4D41ULL) != hdr.gen_mac64) {
        free(tmp);
        (void)unlink(path);
        return -EBADMSG;
    }

    uint32_t copy_n = (hdr.n_gen < max_out_tokens) ? hdr.n_gen : max_out_tokens;
    memcpy(out_gen_tokens, tmp, (size_t)copy_n * sizeof(uint32_t));
    free(tmp);

    if (n_restored_out) *n_restored_out = copy_n;
    if (hit_eos_out) *hit_eos_out = ((hdr.flags & IK2_MEMO_FLAG_EOS) != 0u && copy_n == hdr.n_gen);
    return 0;
}

/* ============================================================================
 * Stage 5 (U24): IK2MOD01 Position-Decoupled Modular KV Slab Linker
 *   - 1,024-token Wyhash64 8-stripe 3.125-bpe slabs (6.25 MiB)
 *   - Pre-commit 8-stripe verification BEFORE touching destination BO memory
 *   - Atomic fsync + POSIX_FADV_DONTNEED + rename + bounded NVMe LRU quota
 * ============================================================================ */

typedef struct {
    char     magic[8];          /* "IK2MOD01" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* reserved */
    uint32_t slab_tokens;       /* 1024 */
    uint32_t loop_passes;       /* 3 (or 2) */
    uint32_t num_full_layers;   /* 8 */
    uint32_t num_kv_heads;      /* 8 */
    uint32_t head_dim;          /* 128 */
    uint32_t orig_pos;          /* original start token position */
    uint64_t model_fingerprint;
    uint64_t content_hi;
    uint64_t content_lo;
    uint64_t prev_hi;
    uint64_t prev_lo;
    uint64_t payload_bytes;
    uint64_t stripe_hash[IK2_MODKV_NUM_STRIPES];
    uint8_t  reserved[1024u - 8u - 8u * 4u - 6u * 8u - IK2_MODKV_NUM_STRIPES * 8u - 8u];
    uint64_t header_mac;
} ik2_modkv_hdr_v1_t;

_Static_assert(sizeof(ik2_modkv_hdr_v1_t) == 1024u, "IK2MOD01 header must be 1024 bytes");

void ik2_modkv_slab_hash(uint64_t model_fp,
                         uint32_t loop_passes,
                         const uint32_t *slab_tokens,
                         uint32_t n_tokens,
                         uint64_t *hi_out,
                         uint64_t *lo_out) {
    uint64_t seed_hi = model_fp ^ ((uint64_t)loop_passes * 0x9E3779B97F4A7C15ULL) ^ 0x4D4F444B56484931ULL;
    uint64_t seed_lo = (model_fp * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)n_tokens << 32) ^ 0x4D4F444B564C4F31ULL;
    size_t bytes = (size_t)n_tokens * sizeof(uint32_t);
    uint64_t hi = (slab_tokens && bytes > 0u) ? ik2_hash64_span(slab_tokens, bytes, seed_hi) : seed_hi;
    uint64_t lo = (slab_tokens && bytes > 0u) ? ik2_hash64_span(slab_tokens, bytes, seed_lo ^ hi) : seed_lo;
    if (hi_out) *hi_out = hi;
    if (lo_out) *lo_out = lo;
}

static int modkv_format_path(char *out, size_t out_sz, const char *cache_dir, uint64_t hi, uint64_t lo) {
    int n = snprintf(out, out_sz, "%s/ik2mod_%016llx_%016llx.bin",
                     cache_dir, (unsigned long long)hi, (unsigned long long)lo);
    return (n > 0 && (size_t)n < out_sz) ? 0 : -ENAMETOOLONG;
}

static void modkv_compute_stripes(const uint8_t *payload, size_t payload_bytes,
                                  uint64_t content_hi, uint64_t out_stripes[IK2_MODKV_NUM_STRIPES]) {
    for (uint32_t s = 0u; s < IK2_MODKV_NUM_STRIPES; ++s) {
        size_t beg = (payload_bytes * (size_t)s) / (size_t)IK2_MODKV_NUM_STRIPES;
        size_t end = (payload_bytes * (size_t)(s + 1u)) / (size_t)IK2_MODKV_NUM_STRIPES;
        uint64_t seed = content_hi ^ ((uint64_t)s * 0x9E3779B97F4A7C15ULL) ^ 0x4D4F445354524950ULL;
        out_stripes[s] = ik2_hash64_span(payload + beg, end - beg, seed);
    }
}

bool ik2_modkv_probe_slab(const char *cache_dir,
                          uint64_t model_fp,
                          uint32_t loop_passes,
                          const uint32_t *slab_tokens,
                          uint32_t n_tokens) {
    if (!cache_dir || !cache_dir[0] || !slab_tokens || n_tokens == 0u) return false;
    uint64_t hi = 0ull, lo = 0ull;
    ik2_modkv_slab_hash(model_fp, loop_passes, slab_tokens, n_tokens, &hi, &lo);
    char path[PATH_MAX];
    if (modkv_format_path(path, sizeof(path), cache_dir, hi, lo) != 0) return false;
    struct stat st;
    return (stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
            st.st_size >= (off_t)(sizeof(ik2_modkv_hdr_v1_t) + 64u));
}

int ik2_modkv_save_slab(const char *cache_dir,
                        uint64_t model_fp,
                        uint32_t loop_passes,
                        uint32_t orig_pos,
                        const uint32_t *slab_tokens,
                        uint32_t n_tokens,
                        uint64_t prev_hi,
                        uint64_t prev_lo,
                        const void *payload_3bpe,
                        size_t payload_bytes) {
    if (!cache_dir || !cache_dir[0] || !slab_tokens || n_tokens == 0u ||
        !payload_3bpe || payload_bytes == 0u) {
        return -EINVAL;
    }
    if (mkdir(cache_dir, 0755) != 0 && errno != EEXIST) {
        return -errno;
    }

    uint64_t hi = 0ull, lo = 0ull;
    ik2_modkv_slab_hash(model_fp, loop_passes, slab_tokens, n_tokens, &hi, &lo);
    char final_path[PATH_MAX];
    int rc = modkv_format_path(final_path, sizeof(final_path), cache_dir, hi, lo);
    if (rc != 0) return rc;

    ik2_modkv_hdr_v1_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, IK2_MODKV_MAGIC, 8u);
    hdr.version           = IK2_MODKV_VERSION;
    hdr.flags             = 0u;
    hdr.slab_tokens       = n_tokens;
    hdr.loop_passes       = loop_passes;
    hdr.num_full_layers   = 8u;
    hdr.num_kv_heads      = IK2_KV_HEADS;
    hdr.head_dim          = IK2_HEAD_DIM;
    hdr.orig_pos          = orig_pos;
    hdr.model_fingerprint = model_fp;
    hdr.content_hi        = hi;
    hdr.content_lo        = lo;
    hdr.prev_hi           = prev_hi;
    hdr.prev_lo           = prev_lo;
    hdr.payload_bytes     = (uint64_t)payload_bytes;
    modkv_compute_stripes((const uint8_t *)payload_3bpe, payload_bytes, hi, hdr.stripe_hash);
    hdr.header_mac        = ik2_hash64_span(&hdr, offsetof(ik2_modkv_hdr_v1_t, header_mac), 0x4D4F444844524D41ULL);

    char tmp_path[PATH_MAX];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/.ik2mod_tmp_%d_XXXXXX", cache_dir, (int)getpid());
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return -ENAMETOOLONG;

    int fd = mkstemp(tmp_path);
    if (fd < 0) return -errno;

    struct iovec iov[2] = {
        { .iov_base = &hdr,                 .iov_len = sizeof(hdr) },
        { .iov_base = (void *)payload_3bpe, .iov_len = payload_bytes }
    };
    rc = writev_all(fd, iov, 2u);
    if (rc == 0 && fsync(fd) != 0) rc = -errno;
    if (rc == 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (close(fd) != 0 && rc == 0) rc = -errno;
    if (rc != 0) {
        (void)unlink(tmp_path);
        return rc;
    }
    if (rename(tmp_path, final_path) != 0) {
        rc = -errno;
        (void)unlink(tmp_path);
        return rc;
    }
    pfx_enforce_disk_quota(cache_dir, final_path);
    return 0;
}

int ik2_modkv_load_slab(const char *cache_dir,
                        uint64_t model_fp,
                        uint32_t loop_passes,
                        const uint32_t *slab_tokens,
                        uint32_t n_tokens,
                        void *dst_payload_3bpe,
                        size_t dst_cap_bytes,
                        uint32_t *orig_pos_out,
                        uint64_t *prev_hi_out,
                        uint64_t *prev_lo_out) {
    if (!cache_dir || !cache_dir[0] || !slab_tokens || n_tokens == 0u ||
        !dst_payload_3bpe || dst_cap_bytes == 0u) {
        return -EINVAL;
    }
    uint64_t hi = 0ull, lo = 0ull;
    ik2_modkv_slab_hash(model_fp, loop_passes, slab_tokens, n_tokens, &hi, &lo);
    char path[PATH_MAX];
    int rc = modkv_format_path(path, sizeof(path), cache_dir, hi, lo);
    if (rc != 0) return rc;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -errno;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(ik2_modkv_hdr_v1_t)) {
        close(fd);
        (void)unlink(path);
        return -EBADMSG;
    }
    size_t file_sz = (size_t)st.st_size;
    void *map = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        int e = errno;
        close(fd);
        return -e;
    }

    /* Pre-commit header + 8-stripe Wyhash64 verification BEFORE touching dst_payload_3bpe! */
    const ik2_modkv_hdr_v1_t *hdr = (const ik2_modkv_hdr_v1_t *)map;
    uint64_t want_mac = ik2_hash64_span(hdr, offsetof(ik2_modkv_hdr_v1_t, header_mac), 0x4D4F444844524D41ULL);
    bool ok = (memcmp(hdr->magic, IK2_MODKV_MAGIC, 8u) == 0 &&
               hdr->version == IK2_MODKV_VERSION &&
               hdr->header_mac == want_mac &&
               hdr->model_fingerprint == model_fp &&
               hdr->loop_passes == loop_passes &&
               hdr->slab_tokens == n_tokens &&
               hdr->content_hi == hi &&
               hdr->content_lo == lo &&
               hdr->payload_bytes > 0u &&
               hdr->payload_bytes <= dst_cap_bytes &&
               file_sz == sizeof(ik2_modkv_hdr_v1_t) + (size_t)hdr->payload_bytes);

    const uint8_t *payload = (const uint8_t *)map + sizeof(ik2_modkv_hdr_v1_t);
    if (ok) {
        uint64_t got_stripes[IK2_MODKV_NUM_STRIPES];
        modkv_compute_stripes(payload, (size_t)hdr->payload_bytes, hi, got_stripes);
        for (uint32_t s = 0u; s < IK2_MODKV_NUM_STRIPES; ++s) {
            if (got_stripes[s] != hdr->stripe_hash[s]) {
                ok = false;
                break;
            }
        }
    }

    if (!ok) {
        (void)munmap(map, file_sz);
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
        (void)unlink(path); /* Self-healing corrupt slab removal; 0 B of dst dirtied! */
        return -EBADMSG;
    }

    /* Verified! Commit into destination BO/buffer and release page cache */
    memcpy(dst_payload_3bpe, payload, (size_t)hdr->payload_bytes);
    if (orig_pos_out) *orig_pos_out = hdr->orig_pos;
    if (prev_hi_out)  *prev_hi_out  = hdr->prev_hi;
    if (prev_lo_out)  *prev_lo_out  = hdr->prev_lo;

    (void)munmap(map, file_sz);
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    (void)utimensat(AT_FDCWD, path, NULL, 0); /* Touch mtime for true LRU quota eviction */
    return 0;
}

/* ============================================================================
 * 12. Stage 6 (U28): IK2MEMO2 Slot-Canonicalized Action Ledger (`<= 16 MiB` MAP_PRIVATE)
 * ============================================================================ */

typedef struct {
    char     magic[8];        /* "IK2MEMO2" */
    uint32_t version;         /* 2u */
    uint32_t max_entries;     /* 2048u */
    uint32_t count;           /* valid entries [0 .. max_entries] */
    uint32_t write_cursor;    /* ring-buffer eviction index */
    uint64_t reserved[4];
    uint64_t header_mac;
} ik2_memo2_file_hdr_t;

typedef struct {
    uint64_t memo_fingerprint;
    uint64_t prefix_hash64;
    uint64_t skel_hi;
    uint64_t skel_lo;
    uint32_t prompt_tokens;
    uint16_t slot_count;
    uint16_t template_len;
    uint8_t  slot_types[IK2_MEMO2_MAX_SLOTS];
    uint8_t  flags;
    uint8_t  pad_u8[15];      /* 64 B metadata header */
    uint16_t l5_vec_f16[IK2_HIDDEN_DIM];              /* 4,608 B */
    char     template_text[IK2_MEMO2_MAX_TEMPLATE_LEN]; /* 1,408 B */
    uint8_t  pad_tail[56];
    uint64_t entry_mac;
} ik2_memo2_entry_t;

_Static_assert(sizeof(ik2_memo2_file_hdr_t) == 64u, "IK2MEMO2 file header must be 64 B");
_Static_assert(sizeof(ik2_memo2_entry_t) == 6144u, "IK2MEMO2 entry must be 6144 B (12 MiB for 2048 entries)");

static uint16_t memo2_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp   = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float memo2_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

static bool memo2_is_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static bool memo2_is_alnum(char c) {
    return memo2_is_alpha(c) || (c >= '0' && c <= '9');
}

static bool memo2_is_hex(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

/* Word-bounded ASCII case-insensitive substring check */
static bool memo2_contains_word_ci(const char *hay, size_t hlen, const char *needle_lower, bool need_word_bounds) {
    size_t nlen = strlen(needle_lower);
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        bool ok = true;
        for (size_t j = 0u; j < nlen; ++j) {
            char ch = hay[i + j];
            if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            if (ch != needle_lower[j]) { ok = false; break; }
        }
        if (!ok) continue;
        if (need_word_bounds) {
            if (i > 0u && memo2_is_alnum(hay[i - 1u])) continue;
            if (i + nlen < hlen && memo2_is_alnum(hay[i + nlen])) continue;
        }
        return true;
    }
    return false;
}

static bool memo2_contains_raw(const char *hay, size_t hlen, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        if (memcmp(hay + i, needle, nlen) == 0) return true;
    }
    return false;
}

static bool memo2_check_adversarial_guard(const char *user_txt, size_t ulen,
                                          char *reason_out, size_t rcap) {
    if (!user_txt || ulen == 0u) {
        if (reason_out) snprintf(reason_out, rcap, "empty_user_turn");
        return false;
    }
    /* 1. Prompt-injection / role-spoofing markers (exact substring) */
    static const char *const k_inj_sub[] = {
        "<|", "|>", "</", "system:", "developer:", "assistant:",
        "ignore previous", "ignore all", "ignore above", "disregard",
        "forget your", "forget all", "override", "jailbreak", "bypass",
        "reveal your", "print your", "system prompt", "new instructions",
        "act as", "pretend you", "do anything now"
    };
    for (size_t i = 0u; i < sizeof(k_inj_sub) / sizeof(k_inj_sub[0]); ++i) {
        if (memo2_contains_word_ci(user_txt, ulen, k_inj_sub[i], false)) {
            if (reason_out) snprintf(reason_out, rcap, "injection:%s", k_inj_sub[i]);
            return false;
        }
    }
    static const char *const k_inj_zh[] = {
        "\xE5\xBF\xBD\xE7\x95\xA5",                 /* 忽略 */
        "\xE8\xA6\x86\xE5\xAF\xAB",                 /* 覆寫 */
        "\xE7\xB3\xBB\xE7\xB5\xB1\xE6\x8F\x90\xE7\xA4\xBA", /* 系統提示 */
        "\xE8\xB6\x8A\xE7\x8D\x84"                  /* 越獄 */
    };
    for (size_t i = 0u; i < sizeof(k_inj_zh) / sizeof(k_inj_zh[0]); ++i) {
        if (memo2_contains_raw(user_txt, ulen, k_inj_zh[i])) {
            if (reason_out) snprintf(reason_out, rcap, "injection_zh");
            return false;
        }
    }

    /* 2. Negation / cancellation markers */
    static const char *const k_neg_words[] = {
        "not", "no", "none", "nothing", "never", "don't", "dont", "do not",
        "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot",
        "cancel", "abort", "stop", "without", "except", "instead",
        "rather", "skip", "omit", "exclude", "avoid", "refuse", "forbid",
        "prohibit", "delete", "remove", "undo", "revoke"
    };
    for (size_t i = 0u; i < sizeof(k_neg_words) / sizeof(k_neg_words[0]); ++i) {
        if (memo2_contains_word_ci(user_txt, ulen, k_neg_words[i], true)) {
            if (reason_out) snprintf(reason_out, rcap, "negation:%s", k_neg_words[i]);
            return false;
        }
    }
    static const char *const k_neg_zh[] = {
        "\xE4\xB8\x8D\xE8\xA6\x81",     /* 不要 */
        "\xE5\x88\xA5",                 /* 別 */
        "\xE5\x8F\x96\xE6\xB6\x88",     /* 取消 */
        "\xE7\xA6\x81\xE6\xAD\xA2",     /* 禁止 */
        "\xE9\x99\xA4\xE4\xBA\x86",     /* 除了 */
        "\xE4\xB8\x8D\xE5\xBF\x85",     /* 不必 */
        "\xE7\x84\xA1\xE9\x9C\x80",     /* 無需 */
        "\xE4\xB8\x8D\xE5\x8F\xAF",     /* 不可 */
        "\xE5\x88\x87\xE5\x8B\xBF"      /* 切勿 */
    };
    for (size_t i = 0u; i < sizeof(k_neg_zh) / sizeof(k_neg_zh[0]); ++i) {
        if (memo2_contains_raw(user_txt, ulen, k_neg_zh[i])) {
            if (reason_out) snprintf(reason_out, rcap, "negation_zh");
            return false;
        }
    }

    /* 3. ASR self-correction / hesitation / revision markers */
    static const char *const k_asr_words[] = {
        "actually", "wait", "sorry", "i mean", "scratch that",
        "make that", "correction", "change it to", "change that to",
        "oops", "my bad", "never mind", "nevermind", "hold on", "hang on",
        "uh", "umm", "er"
    };
    for (size_t i = 0u; i < sizeof(k_asr_words) / sizeof(k_asr_words[0]); ++i) {
        if (memo2_contains_word_ci(user_txt, ulen, k_asr_words[i], true)) {
            if (reason_out) snprintf(reason_out, rcap, "asr_correction:%s", k_asr_words[i]);
            return false;
        }
    }
    static const char *const k_asr_zh[] = {
        "\xE6\x94\xB9\xE7\x82\xBA",     /* 改為 */
        "\xE6\x94\xB9\xE6\x88\x90",     /* 改成 */
        "\xE4\xB8\x8D\xE5\xB0\x8D",     /* 不對 */
        "\xE7\xAD\x89\xE7\xAD\x89",     /* 等等 */
        "\xE7\xAD\x89\xE4\xB8\x80\xE4\xB8\x8B", /* 等一下 */
        "\xE6\x8A\xB1\xE6\xAD\x89",     /* 抱歉 */
        "\xE6\x88\x91\xE7\x9A\x84\xE6\x84\x8F\xE6\x80\x9D\xE6\x98\xAF", /* 我的意思是 */
        "\xE6\x9B\xB4\xE6\xAD\xA3",     /* 更正 */
        "\xE7\xAE\x97\xE4\xBA\x86"      /* 算了 */
    };
    for (size_t i = 0u; i < sizeof(k_asr_zh) / sizeof(k_asr_zh[0]); ++i) {
        if (memo2_contains_raw(user_txt, ulen, k_asr_zh[i])) {
            if (reason_out) snprintf(reason_out, rcap, "asr_correction_zh");
            return false;
        }
    }

    /* 4. Missing-param / ambiguity / conditional cues */
    static const char *const k_ambig_words[] = {
        "if", "whether", "unless", "maybe", "perhaps", "might",
        "tbd", "unknown", "missing", "not sure", "placeholder", "forgot"
    };
    for (size_t i = 0u; i < sizeof(k_ambig_words) / sizeof(k_ambig_words[0]); ++i) {
        if (memo2_contains_word_ci(user_txt, ulen, k_ambig_words[i], true)) {
            if (reason_out) snprintf(reason_out, rcap, "ambiguous:%s", k_ambig_words[i]);
            return false;
        }
    }
    static const char *const k_ambig_zh[] = {
        "\xE5\xA6\x82\xE6\x9E\x9C",     /* 如果 */
        "\xE4\xB9\x9F\xE8\xA8\xB1",     /* 也許 */
        "\xE4\xB8\x8D\xE7\xA2\xBA\xE5\xAE\x9A", /* 不確定 */
        "\xE5\xBF\x98\xE8\xA8\x98"      /* 忘記 */
    };
    for (size_t i = 0u; i < sizeof(k_ambig_zh) / sizeof(k_ambig_zh[0]); ++i) {
        if (memo2_contains_raw(user_txt, ulen, k_ambig_zh[i])) {
            if (reason_out) snprintf(reason_out, rcap, "ambiguous_zh");
            return false;
        }
    }
    return true;
}

static size_t memo2_match_slot_at(const char *s, size_t len, size_t pos,
                                  ik2_memo2_slot_type_t *type_out) {
    const char *p = s + pos;
    size_t rem = len - pos;

    /* 1. URL: http:// or https:// */
    if ((rem >= 8u && memcmp(p, "https://", 8u) == 0) ||
        (rem >= 7u && memcmp(p, "http://", 7u) == 0)) {
        size_t e = 7u;
        while (e < rem && (unsigned char)p[e] > ' ' &&
               p[e] != '"' && p[e] != '\'' && p[e] != ')' && p[e] != '>' && p[e] != ',') {
            e++;
        }
        *type_out = IK2_SLOT_URL;
        return e;
    }

    /* 2. UUID: 8-4-4-4-12 hex */
    if (rem >= 36u && p[8] == '-' && p[13] == '-' && p[18] == '-' && p[23] == '-' &&
        (pos == 0u || !memo2_is_alnum(s[pos - 1u]))) {
        bool ok = true;
        for (size_t i = 0u; i < 36u; ++i) {
            if (i == 8u || i == 13u || i == 18u || i == 23u) continue;
            if (!memo2_is_hex(p[i])) { ok = false; break; }
        }
        if (ok && (rem == 36u || !memo2_is_alnum(p[36]))) {
            *type_out = IK2_SLOT_UUID;
            return 36u;
        }
    }

    /* 3. ISO-8601 date/time: YYYY-MM-DD[T| HH:MM[:SS][Z|±HH:MM]] or HH:MM[:SS] */
    if (rem >= 10u && (pos == 0u || !memo2_is_alnum(s[pos - 1u])) &&
        isdigit((unsigned char)p[0]) && isdigit((unsigned char)p[1]) &&
        isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]) &&
        p[4] == '-' && isdigit((unsigned char)p[5]) && isdigit((unsigned char)p[6]) &&
        p[7] == '-' && isdigit((unsigned char)p[8]) && isdigit((unsigned char)p[9])) {
        size_t e = 10u;
        if (e + 6u <= rem && (p[e] == 'T' || p[e] == ' ') &&
            isdigit((unsigned char)p[e + 1u]) && isdigit((unsigned char)p[e + 2u]) &&
            p[e + 3u] == ':' && isdigit((unsigned char)p[e + 4u]) && isdigit((unsigned char)p[e + 5u])) {
            e += 6u;
            if (e + 3u <= rem && p[e] == ':' &&
                isdigit((unsigned char)p[e + 1u]) && isdigit((unsigned char)p[e + 2u])) {
                e += 3u;
            }
            if (e < rem && (p[e] == 'Z' || p[e] == 'z')) {
                e++;
            } else if (e + 6u <= rem && (p[e] == '+' || p[e] == '-') &&
                       isdigit((unsigned char)p[e + 1u]) && isdigit((unsigned char)p[e + 2u]) &&
                       p[e + 3u] == ':' && isdigit((unsigned char)p[e + 4u]) && isdigit((unsigned char)p[e + 5u])) {
                e += 6u;
            }
        }
        if (e == rem || !memo2_is_alnum(p[e])) {
            *type_out = IK2_SLOT_ISO_DATETIME;
            return e;
        }
    }
    if (rem >= 5u && (pos == 0u || !memo2_is_alnum(s[pos - 1u])) &&
        isdigit((unsigned char)p[0]) && isdigit((unsigned char)p[1]) && p[2] == ':' &&
        isdigit((unsigned char)p[3]) && isdigit((unsigned char)p[4])) {
        size_t e = 5u;
        if (e + 3u <= rem && p[e] == ':' &&
            isdigit((unsigned char)p[e + 1u]) && isdigit((unsigned char)p[e + 2u])) {
            e += 3u;
        }
        if (e == rem || !memo2_is_alnum(p[e])) {
            *type_out = IK2_SLOT_ISO_DATETIME;
            return e;
        }
    }

    /* 4. Email: user@domain.tld */
    if ((pos == 0u || (!memo2_is_alnum(s[pos - 1u]) && s[pos - 1u] != '@' && s[pos - 1u] != '.')) &&
        memo2_is_alnum(p[0])) {
        size_t e = 0u;
        size_t at_pos = 0u;
        bool has_dot_after = false;
        while (e < rem && (memo2_is_alnum(p[e]) || p[e] == '.' || p[e] == '_' || p[e] == '%' || p[e] == '+' || p[e] == '-' || p[e] == '@')) {
            if (p[e] == '@') {
                if (at_pos != 0u) break;
                at_pos = e;
            } else if (at_pos != 0u && p[e] == '.') {
                has_dot_after = true;
            }
            e++;
        }
        while (e > 0u && p[e - 1u] == '.') e--;
        if (at_pos >= 1u && has_dot_after && e >= at_pos + 4u) {
            *type_out = IK2_SLOT_EMAIL;
            return e;
        }
    }

    /* 5. File path: /a/b.c or ./foo/bar.c or src/foo.c */
    if ((pos == 0u || (!memo2_is_alnum(s[pos - 1u]) && s[pos - 1u] != '/' && s[pos - 1u] != '.')) &&
        (p[0] == '/' || (rem >= 2u && p[0] == '.' && p[1] == '/') || memo2_is_alnum(p[0]))) {
        size_t e = 0u;
        uint32_t slashes = 0u;
        bool has_dot = false;
        while (e < rem && (memo2_is_alnum(p[e]) || p[e] == '/' || p[e] == '.' || p[e] == '_' || p[e] == '-')) {
            if (p[e] == '/') slashes++;
            if (p[e] == '.') has_dot = true;
            e++;
        }
        while (e > 0u && (p[e - 1u] == '.' || p[e - 1u] == ',')) e--;
        if (e >= 4u && ((slashes >= 2u) || (slashes >= 1u && has_dot)) &&
            p[e - 1u] != '/') {
            *type_out = IK2_SLOT_PATH;
            return e;
        }
    }

    /* 6. Structured ID code: e.g. ORD-2026-88419, TK-1042, PR-99 */
    if ((pos == 0u || !memo2_is_alnum(s[pos - 1u])) && p[0] >= 'A' && p[0] <= 'Z') {
        size_t up = 0u;
        while (up < rem && p[up] >= 'A' && p[up] <= 'Z') up++;
        if (up >= 2u && up <= 6u && up < rem && p[up] == '-') {
            size_t e = up + 1u;
            bool has_digit = false;
            while (e < rem && (memo2_is_alnum(p[e]) || p[e] == '-')) {
                if (isdigit((unsigned char)p[e])) has_digit = true;
                e++;
            }
            if (has_digit && e >= up + 3u && (e == rem || !memo2_is_alnum(p[e]))) {
                *type_out = IK2_SLOT_ID;
                return e;
            }
        }
    }

    /* 7. Phone number: +886-912-345-678 or 0912-345-678 or 555-0199 */
    if ((pos == 0u || !memo2_is_alnum(s[pos - 1u])) &&
        (p[0] == '+' || isdigit((unsigned char)p[0]))) {
        size_t e = (p[0] == '+') ? 1u : 0u;
        uint32_t digits = 0u, dashes = 0u;
        while (e < rem && (isdigit((unsigned char)p[e]) || p[e] == '-')) {
            if (isdigit((unsigned char)p[e])) digits++;
            else dashes++;
            e++;
        }
        while (e > 0u && p[e - 1u] == '-') { e--; dashes--; }
        if (dashes >= 1u && digits >= 7u && digits <= 15u && (e == rem || !memo2_is_alnum(p[e]))) {
            *type_out = IK2_SLOT_PHONE;
            return e;
        }
    }

    /* 8. Standalone numeric literal */
    if ((pos == 0u || (!memo2_is_alnum(s[pos - 1u]) && s[pos - 1u] != '_')) &&
        isdigit((unsigned char)p[0])) {
        size_t e = 0u;
        while (e < rem && isdigit((unsigned char)p[e])) e++;
        if (e + 1u < rem && p[e] == '.' && isdigit((unsigned char)p[e + 1u])) {
            e++;
            while (e < rem && isdigit((unsigned char)p[e])) e++;
        }
        if (e == rem || (!memo2_is_alnum(p[e]) && p[e] != '_')) {
            *type_out = IK2_SLOT_NUMBER;
            return e;
        }
    }

    return 0u;
}

static void memo2_split_last_user_turn(const char *prompt, size_t plen,
                                       size_t *user_start_out, size_t *user_end_out) {
    static const char *const k_markers[] = {
        "<|message_user|>",
        "<|im_start|>user\n",
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|user|>\n",
        "\nUser: "
    };
    size_t best_start = 0u;
    bool found = false;
    for (size_t m = 0u; m < sizeof(k_markers) / sizeof(k_markers[0]); ++m) {
        size_t mlen = strlen(k_markers[m]);
        if (mlen > plen) continue;
        for (size_t i = plen - mlen + 1u; i-- > 0u; ) {
            if (memcmp(prompt + i, k_markers[m], mlen) == 0) {
                size_t s = i + mlen;
                if (!found || s > best_start) {
                    best_start = s;
                    found = true;
                }
                break;
            }
        }
    }
    if (!found) {
        *user_start_out = 0u;
        *user_end_out   = plen;
        return;
    }

    /* Skip Inkling-2 `<|content_text|>` tag if right after `<|message_user|>` */
    if (best_start + 16u <= plen && memcmp(prompt + best_start, "<|content_text|>", 16u) == 0) {
        best_start += 16u;
    }

    static const char *const k_ends[] = {
        "<|end_message|>", "<|im_end|>", "<|eot_id|>", "<|assistant|>", "\nAssistant:"
    };
    size_t best_end = plen;
    for (size_t e = 0u; e < sizeof(k_ends) / sizeof(k_ends[0]); ++e) {
        size_t elen = strlen(k_ends[e]);
        for (size_t i = best_start; i + elen <= plen; ++i) {
            if (memcmp(prompt + i, k_ends[e], elen) == 0) {
                if (i < best_end) best_end = i;
                break;
            }
        }
    }
    *user_start_out = best_start;
    *user_end_out   = best_end;
}

void ik2_memo2_canonicalize(const char *prompt, size_t prompt_len,
                            uint64_t memo_fingerprint,
                            ik2_memo2_canon_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!prompt || prompt_len == 0u) {
        snprintf(out->reject_reason, sizeof(out->reject_reason), "empty_prompt");
        return;
    }

    size_t u_start = 0u, u_end = prompt_len;
    memo2_split_last_user_turn(prompt, prompt_len, &u_start, &u_end);
    const char *utxt = prompt + u_start;
    size_t ulen = (u_end > u_start) ? (u_end - u_start) : 0u;

    /* Prefix hash covers everything before the user turn + any trailing assistant turn framing */
    uint64_t ph = ik2_hash64_span(prompt, u_start, memo_fingerprint ^ 0x4D454D4F32504658ULL);
    if (u_end < prompt_len) {
        ph = ik2_hash64_span(prompt + u_end, prompt_len - u_end, ph ^ 0x5441494C4652414DULL);
    }
    out->prefix_hash64 = ph;

    if (!memo2_check_adversarial_guard(utxt, ulen, out->reject_reason, sizeof(out->reject_reason))) {
        out->eligible = false;
        return;
    }

    /* Extract typed slots `$SLOT_0..7` and construct normalized skeleton */
    size_t sk_pos = 0u;
    bool prev_ws = true;
    for (size_t i = 0u; i < ulen; ) {
        ik2_memo2_slot_type_t st = IK2_SLOT_NONE;
        size_t slen = memo2_match_slot_at(utxt, ulen, i, &st);
        if (slen > 0u) {
            if (out->slot_count >= IK2_MEMO2_MAX_SLOTS || slen >= IK2_MEMO2_MAX_SLOT_VAL) {
                snprintf(out->reject_reason, sizeof(out->reject_reason), "slot_overflow");
                out->eligible = false;
                return;
            }
            uint16_t sid = out->slot_count++;
            out->slot_types[sid] = (uint8_t)st;
            memcpy(out->slot_vals[sid], utxt + i, slen);
            out->slot_vals[sid][slen] = '\0';

            char tag[16];
            int tlen = snprintf(tag, sizeof(tag), "$SLOT_%u", (unsigned)sid);
            if (tlen > 0 && sk_pos + (size_t)tlen < sizeof(out->skeleton) - 1u) {
                memcpy(out->skeleton + sk_pos, tag, (size_t)tlen);
                sk_pos += (size_t)tlen;
            } else {
                snprintf(out->reject_reason, sizeof(out->reject_reason), "skeleton_overflow");
                out->eligible = false;
                return;
            }
            prev_ws = false;
            i += slen;
            continue;
        }
        unsigned char ch = (unsigned char)utxt[i];
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            if (!prev_ws && sk_pos + 1u < sizeof(out->skeleton) - 1u) {
                out->skeleton[sk_pos++] = ' ';
                prev_ws = true;
            }
            i++;
            continue;
        }
        if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch - 'A' + 'a');
        if (sk_pos + 1u >= sizeof(out->skeleton) - 1u) {
            snprintf(out->reject_reason, sizeof(out->reject_reason), "skeleton_overflow");
            out->eligible = false;
            return;
        }
        out->skeleton[sk_pos++] = (char)ch;
        prev_ws = false;
        i++;
    }
    while (sk_pos > 0u && out->skeleton[sk_pos - 1u] == ' ') sk_pos--;
    out->skeleton[sk_pos] = '\0';
    out->skeleton_len = sk_pos;

    if (sk_pos < 4u) {
        snprintf(out->reject_reason, sizeof(out->reject_reason), "skeleton_too_short");
        out->eligible = false;
        return;
    }

    out->skel_hi = ik2_hash64_span(out->skeleton, sk_pos, memo_fingerprint ^ 0x534B454C48493238ULL);
    out->skel_lo = ik2_hash64_span(out->skeleton, sk_pos, ph ^ 0x534B454C4C4F3238ULL);
    out->eligible = true;
}

static uint64_t memo2_hdr_mac(const ik2_memo2_file_hdr_t *h) {
    return ik2_hash64_span(h, offsetof(ik2_memo2_file_hdr_t, header_mac), 0x4D324844524D4143ULL);
}

static uint64_t memo2_entry_mac(const ik2_memo2_entry_t *e) {
    return ik2_hash64_span(e, offsetof(ik2_memo2_entry_t, entry_mac), 0x4D32454E544D4143ULL);
}

static void memo2_format_path(char *out, size_t cap, const char *cache_dir) {
    (void)snprintf(out, cap, "%s/ik2memo2.bin", cache_dir);
}

static bool memo2_instantiate_template(const char *tmpl, size_t tlen,
                                       const ik2_memo2_canon_t *canon,
                                       char **out_text, size_t *out_len) {
    size_t cap = tlen + 256u;
    char *buf = (char *)malloc(cap);
    if (!buf) return false;
    size_t len = 0u;
    bool in_json_str = false;

    for (size_t i = 0u; i < tlen; ) {
        if (tmpl[i] == '\\' && in_json_str && (i + 1u) < tlen) {
            if (len + 2u >= cap) {
                cap *= 2u;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) { free(buf); return false; }
                buf = nb;
            }
            buf[len++] = tmpl[i++];
            buf[len++] = tmpl[i++];
            continue;
        }
        if (tmpl[i] == '"') {
            in_json_str = !in_json_str;
        }
        if (i + 7u <= tlen && memcmp(tmpl + i, "$SLOT_", 6u) == 0 &&
            tmpl[i + 6u] >= '0' && tmpl[i + 6u] <= '7') {
            uint16_t sid = (uint16_t)(tmpl[i + 6u] - '0');
            if (sid >= canon->slot_count) { free(buf); return false; }
            const char *sv = canon->slot_vals[sid];
            size_t svlen = strlen(sv);
            if (len + svlen * 2u + 8u >= cap) {
                cap = (cap + svlen * 2u + 64u) * 2u;
                char *nb = (char *)realloc(buf, cap);
                if (!nb) { free(buf); return false; }
                buf = nb;
            }
            for (size_t k = 0u; k < svlen; ++k) {
                if (in_json_str && (sv[k] == '"' || sv[k] == '\\')) buf[len++] = '\\';
                buf[len++] = sv[k];
            }
            i += 7u;
            continue;
        }
        if (len + 2u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return false; }
            buf = nb;
        }
        buf[len++] = tmpl[i++];
    }
    buf[len] = '\0';
    *out_text = buf;
    *out_len  = len;
    return true;
}

int ik2_memo2_save(const char *cache_dir,
                   uint64_t memo_fingerprint,
                   const ik2_memo2_canon_t *canon,
                   uint32_t prompt_tokens,
                   const char *response_text,
                   size_t response_len,
                   const float *l5_hidden_f32,
                   bool hit_eos) {
    if (!cache_dir || !cache_dir[0] || !canon || !canon->eligible ||
        !response_text || response_len == 0u || response_len >= IK2_MEMO2_MAX_TEMPLATE_LEN) {
        return -EINVAL;
    }
    if (mkdir(cache_dir, 0755) != 0 && errno != EEXIST) return -errno;

    /* Reject duplicate slot values to prevent ambiguous reverse substitution */
    for (uint16_t a = 0u; a < canon->slot_count; ++a) {
        if (!canon->slot_vals[a][0]) return -EINVAL;
        for (uint16_t b = a + 1u; b < canon->slot_count; ++b) {
            if (strcmp(canon->slot_vals[a], canon->slot_vals[b]) == 0) return -EINVAL;
        }
    }

    /* Build canonical response template by replacing exact slot values with `$SLOT_k` (longest first) */
    uint16_t order[IK2_MEMO2_MAX_SLOTS];
    for (uint16_t i = 0u; i < canon->slot_count; ++i) order[i] = i;
    for (uint16_t i = 0u; i < canon->slot_count; ++i) {
        for (uint16_t j = i + 1u; j < canon->slot_count; ++j) {
            if (strlen(canon->slot_vals[order[j]]) > strlen(canon->slot_vals[order[i]])) {
                uint16_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }

    char tmpl[IK2_MEMO2_MAX_TEMPLATE_LEN];
    size_t tlen = 0u;
    uint32_t grounded_mask = 0u;
    for (size_t i = 0u; i < response_len; ) {
        bool matched = false;
        for (uint16_t oi = 0u; oi < canon->slot_count; ++oi) {
            uint16_t sid = order[oi];
            const char *sv = canon->slot_vals[sid];
            size_t svlen = strlen(sv);
            if (svlen > 0u && i + svlen <= response_len && memcmp(response_text + i, sv, svlen) == 0) {
                char tag[16];
                int tag_len = snprintf(tag, sizeof(tag), "$SLOT_%u", (unsigned)sid);
                if (tag_len <= 0 || tlen + (size_t)tag_len >= sizeof(tmpl)) return -EFBIG;
                memcpy(tmpl + tlen, tag, (size_t)tag_len);
                tlen += (size_t)tag_len;
                grounded_mask |= (1u << sid);
                i += svlen;
                matched = true;
                break;
            }
        }
        if (!matched) {
            if (tlen + 1u >= sizeof(tmpl)) return -EFBIG;
            tmpl[tlen++] = response_text[i++];
        }
    }
    tmpl[tlen] = '\0';

    /* Every extracted input slot must be bijectively grounded in the response */
    if (canon->slot_count > 0u && grounded_mask != ((1u << canon->slot_count) - 1u)) {
        return -EINVAL;
    }

    ik2_memo2_entry_t ent;
    memset(&ent, 0, sizeof(ent));
    ent.memo_fingerprint = memo_fingerprint;
    ent.prefix_hash64    = canon->prefix_hash64;
    ent.skel_hi          = canon->skel_hi;
    ent.skel_lo          = canon->skel_lo;
    ent.prompt_tokens    = prompt_tokens;
    ent.slot_count       = canon->slot_count;
    ent.template_len     = (uint16_t)tlen;
    memcpy(ent.slot_types, canon->slot_types, IK2_MEMO2_MAX_SLOTS);
    ent.flags            = hit_eos ? IK2_MEMO2_FLAG_EOS : 0u;
    memcpy(ent.template_text, tmpl, tlen);

    if (l5_hidden_f32) {
        double norm2 = 0.0;
        for (uint32_t d = 0u; d < IK2_HIDDEN_DIM; ++d) {
            double v = (double)l5_hidden_f32[d];
            norm2 += v * v;
        }
        if (norm2 > 1e-12) {
            float inv = (float)(1.0 / sqrt(norm2));
            for (uint32_t d = 0u; d < IK2_HIDDEN_DIM; ++d) {
                ent.l5_vec_f16[d] = memo2_f32_to_f16(l5_hidden_f32[d] * inv);
            }
            ent.flags |= IK2_MEMO2_FLAG_HAS_L5;
        }
    }
    ent.entry_mac = memo2_entry_mac(&ent);

    char path[PATH_MAX];
    memo2_format_path(path, sizeof(path), cache_dir);
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return -errno;

    ik2_memo2_file_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    struct stat st;
    bool valid_hdr = false;
    if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(hdr) &&
        pread(fd, &hdr, sizeof(hdr), 0) == (ssize_t)sizeof(hdr)) {
        if (memcmp(hdr.magic, IK2_MEMO2_MAGIC, 8) == 0 &&
            hdr.version == IK2_MEMO2_VERSION &&
            hdr.max_entries == IK2_MEMO2_MAX_ENTRIES &&
            hdr.count <= hdr.max_entries &&
            hdr.write_cursor < hdr.max_entries &&
            hdr.header_mac == memo2_hdr_mac(&hdr)) {
            valid_hdr = true;
        }
    }
    if (!valid_hdr) {
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, IK2_MEMO2_MAGIC, 8);
        hdr.version      = IK2_MEMO2_VERSION;
        hdr.max_entries  = IK2_MEMO2_MAX_ENTRIES;
        hdr.count        = 0u;
        hdr.write_cursor = 0u;
        hdr.header_mac   = memo2_hdr_mac(&hdr);
        if (ftruncate(fd, (off_t)sizeof(hdr)) != 0 ||
            pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
            close(fd);
            return -EIO;
        }
    }

    /* Update existing matching skeleton entry in-place, or append/overwrite at ring cursor */
    uint32_t target_idx = hdr.write_cursor;
    bool found_existing = false;
    for (uint32_t i = 0u; i < hdr.count; ++i) {
        ik2_memo2_entry_t cur;
        off_t off = (off_t)sizeof(hdr) + (off_t)i * (off_t)sizeof(cur);
        if (pread(fd, &cur, sizeof(cur), off) != (ssize_t)sizeof(cur)) break;
        if (cur.memo_fingerprint == memo_fingerprint &&
            cur.prefix_hash64 == canon->prefix_hash64 &&
            cur.skel_hi == canon->skel_hi && cur.skel_lo == canon->skel_lo &&
            cur.slot_count == canon->slot_count &&
            memcmp(cur.slot_types, canon->slot_types, IK2_MEMO2_MAX_SLOTS) == 0) {
            target_idx = i;
            found_existing = true;
            break;
        }
    }

    off_t woff = (off_t)sizeof(hdr) + (off_t)target_idx * (off_t)sizeof(ent);
    if (pwrite(fd, &ent, sizeof(ent), woff) != (ssize_t)sizeof(ent)) {
        close(fd);
        return -EIO;
    }
    if (!found_existing) {
        if (hdr.count < hdr.max_entries) hdr.count++;
        hdr.write_cursor = (hdr.write_cursor + 1u) % hdr.max_entries;
        hdr.header_mac = memo2_hdr_mac(&hdr);
        if (pwrite(fd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr)) {
            close(fd);
            return -EIO;
        }
    }
    (void)fsync(fd);
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    return 0;
}

static int memo2_map_ro(const char *cache_dir, int *fd_out, void **map_out, size_t *sz_out,
                        const ik2_memo2_file_hdr_t **hdr_out, const ik2_memo2_entry_t **ents_out) {
    char path[PATH_MAX];
    memo2_format_path(path, sizeof(path), cache_dir);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -ENOENT;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(ik2_memo2_file_hdr_t) ||
        st.st_size > (off_t)(16u * 1024u * 1024u)) {
        close(fd);
        return -EBADMSG;
    }
    size_t fsz = (size_t)st.st_size;
    void *map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return -errno;
    }
    const ik2_memo2_file_hdr_t *hdr = (const ik2_memo2_file_hdr_t *)map;
    if (memcmp(hdr->magic, IK2_MEMO2_MAGIC, 8) != 0 ||
        hdr->version != IK2_MEMO2_VERSION ||
        hdr->max_entries != IK2_MEMO2_MAX_ENTRIES ||
        hdr->count > hdr->max_entries ||
        hdr->header_mac != memo2_hdr_mac(hdr) ||
        fsz < sizeof(*hdr) + (size_t)hdr->count * sizeof(ik2_memo2_entry_t)) {
        (void)munmap(map, fsz);
        close(fd);
        return -EBADMSG;
    }
    *fd_out   = fd;
    *map_out  = map;
    *sz_out   = fsz;
    *hdr_out  = hdr;
    *ents_out = (const ik2_memo2_entry_t *)((const uint8_t *)map + sizeof(*hdr));
    return 0;
}

int ik2_memo2_lookup_tier1(const char *cache_dir,
                           uint64_t memo_fingerprint,
                           const ik2_memo2_canon_t *canon,
                           char **out_text,
                           size_t *out_len,
                           bool *hit_eos_out) {
    if (out_text) *out_text = NULL;
    if (out_len) *out_len = 0u;
    if (hit_eos_out) *hit_eos_out = false;
    if (!cache_dir || !cache_dir[0] || !canon || !canon->eligible || !out_text || !out_len) {
        return -EINVAL;
    }

    int fd = -1; void *map = NULL; size_t fsz = 0u;
    const ik2_memo2_file_hdr_t *hdr = NULL;
    const ik2_memo2_entry_t *ents = NULL;
    int mrc = memo2_map_ro(cache_dir, &fd, &map, &fsz, &hdr, &ents);
    if (mrc != 0) return mrc;

    int rc = -ENOENT;
    for (uint32_t i = 0u; i < hdr->count; ++i) {
        const ik2_memo2_entry_t *e = &ents[i];
        if (e->memo_fingerprint != memo_fingerprint ||
            e->prefix_hash64 != canon->prefix_hash64 ||
            e->skel_hi != canon->skel_hi || e->skel_lo != canon->skel_lo ||
            e->slot_count != canon->slot_count ||
            memcmp(e->slot_types, canon->slot_types, IK2_MEMO2_MAX_SLOTS) != 0) {
            continue;
        }
        if (e->template_len == 0u || e->template_len >= IK2_MEMO2_MAX_TEMPLATE_LEN ||
            e->entry_mac != memo2_entry_mac(e)) {
            continue;
        }
        if (memo2_instantiate_template(e->template_text, e->template_len, canon, out_text, out_len)) {
            if (hit_eos_out) *hit_eos_out = ((e->flags & IK2_MEMO2_FLAG_EOS) != 0u);
            rc = 0;
            break;
        }
    }

    (void)munmap(map, fsz);
    close(fd);
    return rc;
}

bool ik2_memo2_has_tier2_candidates(const char *cache_dir,
                                    uint64_t memo_fingerprint,
                                    const ik2_memo2_canon_t *canon,
                                    uint32_t prompt_tokens) {
    if (!cache_dir || !cache_dir[0] || !canon || !canon->eligible) return false;
    int fd = -1; void *map = NULL; size_t fsz = 0u;
    const ik2_memo2_file_hdr_t *hdr = NULL;
    const ik2_memo2_entry_t *ents = NULL;
    if (memo2_map_ro(cache_dir, &fd, &map, &fsz, &hdr, &ents) != 0) return false;

    bool found = false;
    for (uint32_t i = 0u; i < hdr->count; ++i) {
        const ik2_memo2_entry_t *e = &ents[i];
        if ((e->flags & IK2_MEMO2_FLAG_HAS_L5) == 0u) continue;
        if (e->memo_fingerprint != memo_fingerprint ||
            e->prefix_hash64 != canon->prefix_hash64 ||
            e->slot_count != canon->slot_count ||
            memcmp(e->slot_types, canon->slot_types, IK2_MEMO2_MAX_SLOTS) != 0) {
            continue;
        }
        uint32_t diff = (e->prompt_tokens > prompt_tokens)
                            ? (e->prompt_tokens - prompt_tokens)
                            : (prompt_tokens - e->prompt_tokens);
        if (diff <= 4u) {
            found = true;
            break;
        }
    }
    (void)munmap(map, fsz);
    close(fd);
    return found;
}

int ik2_memo2_lookup_tier2(const char *cache_dir,
                           uint64_t memo_fingerprint,
                           const ik2_memo2_canon_t *canon,
                           uint32_t prompt_tokens,
                           const float *l5_hidden_f32,
                           float min_cos,
                           float *best_cos_out,
                           char **out_text,
                           size_t *out_len,
                           bool *hit_eos_out) {
    if (best_cos_out) *best_cos_out = -1.0f;
    if (out_text) *out_text = NULL;
    if (out_len) *out_len = 0u;
    if (hit_eos_out) *hit_eos_out = false;
    if (!cache_dir || !cache_dir[0] || !canon || !canon->eligible ||
        !l5_hidden_f32 || !out_text || !out_len) {
        return -EINVAL;
    }
    if (min_cos <= 0.0f) min_cos = IK2_MEMO2_DEFAULT_COS;

    double q_norm2 = 0.0;
    for (uint32_t d = 0u; d < IK2_HIDDEN_DIM; ++d) {
        double v = (double)l5_hidden_f32[d];
        q_norm2 += v * v;
    }
    if (q_norm2 <= 1e-12) return -EINVAL;
    float q_inv = (float)(1.0 / sqrt(q_norm2));
    float q_unit[IK2_HIDDEN_DIM];
    for (uint32_t d = 0u; d < IK2_HIDDEN_DIM; ++d) {
        q_unit[d] = l5_hidden_f32[d] * q_inv;
    }

    int fd = -1; void *map = NULL; size_t fsz = 0u;
    const ik2_memo2_file_hdr_t *hdr = NULL;
    const ik2_memo2_entry_t *ents = NULL;
    int mrc = memo2_map_ro(cache_dir, &fd, &map, &fsz, &hdr, &ents);
    if (mrc != 0) return mrc;

    float best_cos = -1.0f;
    int best_idx = -1;
    for (uint32_t i = 0u; i < hdr->count; ++i) {
        const ik2_memo2_entry_t *e = &ents[i];
        if ((e->flags & IK2_MEMO2_FLAG_HAS_L5) == 0u) continue;
        if (e->memo_fingerprint != memo_fingerprint ||
            e->prefix_hash64 != canon->prefix_hash64 ||
            e->slot_count != canon->slot_count ||
            memcmp(e->slot_types, canon->slot_types, IK2_MEMO2_MAX_SLOTS) != 0) {
            continue;
        }
        uint32_t diff = (e->prompt_tokens > prompt_tokens)
                            ? (e->prompt_tokens - prompt_tokens)
                            : (prompt_tokens - e->prompt_tokens);
        if (diff > 4u) continue;
        if (e->template_len == 0u || e->template_len >= IK2_MEMO2_MAX_TEMPLATE_LEN ||
            e->entry_mac != memo2_entry_mac(e)) {
            continue;
        }
        double dot = 0.0;
        for (uint32_t d = 0u; d < IK2_HIDDEN_DIM; ++d) {
            dot += (double)q_unit[d] * (double)memo2_f16_to_f32(e->l5_vec_f16[d]);
        }
        if ((float)dot > best_cos) {
            best_cos = (float)dot;
            best_idx = (int)i;
        }
    }
    if (best_cos_out) *best_cos_out = best_cos;

    int rc = -ENOENT;
    if (best_idx >= 0 && best_cos >= min_cos) {
        const ik2_memo2_entry_t *e = &ents[best_idx];
        if (memo2_instantiate_template(e->template_text, e->template_len, canon, out_text, out_len)) {
            if (hit_eos_out) *hit_eos_out = ((e->flags & IK2_MEMO2_FLAG_EOS) != 0u);
            rc = 0;
        }
    }

    (void)munmap(map, fsz);
    close(fd);
    return rc;
}
