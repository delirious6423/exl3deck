/*
 * engram_loader.h — P3 BF16 NVMe SSD Engram Loader (MADV_RANDOM + Async Prefetch + Bounded LRU)
 *
 * Streams sparse N-gram BF16 embedding rows from multi-GB NVMe safetensors shards
 * (e.g., Qwen4-35B-A3B ~9.84 GiB `ngram_embedding.safetensors`) into a tiny GPU
 * staging BO without ever USERPTR-pinning the 9.84 GiB shard into Steam Deck GTT.
 */

#ifndef ENGRAM_LOADER_H
#define ENGRAM_LOADER_H

#include "amdgpu_pm4.h"
#include "safetensors_loader.h"

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_ENGRAM_PREFETCH_Q_CAP 256u

typedef struct {
    st_file_t          st;
    bool               st_open_ok;
    const st_tensor_t *tensor;
    uint64_t           vocab_size;
    uint32_t           dim;
    size_t             row_bytes;       /* dim * 2 (BF16) */
    uint64_t           tensor_file_off; /* byte offset of tensor start in fd */

    /* Bounded host-RAM hot-row LRU cache (zero malloc in steady state) */
    uint8_t           *cache_data;      /* [cache_slots, row_bytes] BF16 */
    uint64_t          *slot_row_id;     /* row id stored in slot, or UINT64_MAX */
    uint64_t          *slot_lru;        /* monotonic access tick */
    uint32_t          *ht_slots;        /* open-addressed hash table: 0=empty, slot+1 */
    size_t             ht_mask;
    uint32_t           cache_slots;
    uint64_t           lru_tick;
    uint64_t           hits;
    uint64_t           misses;
    uint64_t           prefetches;

    /* Small GPU staging BO (optional; only allocated when dev != NULL) */
    gfx_bo_t           staging_bo;
    uint32_t           staging_max_rows;
    bool               has_gpu_staging;

    /* Background posix_fadvise(POSIX_FADV_WILLNEED) prefetch thread */
    pthread_t          pf_thread;
    pthread_mutex_t    pf_mu;
    pthread_cond_t     pf_cv;
    uint64_t           pf_ring[IK2_ENGRAM_PREFETCH_Q_CAP];
    uint32_t           pf_head;
    uint32_t           pf_tail;
    bool               pf_stop;
    bool               pf_running;
} ik2_engram_loader_t;

/*
 * Open a BF16 N-gram safetensors shard with MADV_RANDOM, bounded host-RAM LRU
 * (`cache_mb`, e.g. 16..64 MiB), async posix_fadvise prefetch thread, and optional
 * small GPU staging BO (`dev == NULL` runs in CPU/mock mode).
 */
int  ik2_engram_init(ik2_engram_loader_t *el, gfx_device_t *dev,
                     const char *ngram_path, uint32_t cache_mb,
                     uint32_t staging_max_rows);

void ik2_engram_free(ik2_engram_loader_t *el);

/* Enqueue speculative lookahead row IDs for async NVMe POSIX_FADV_WILLNEED */
void ik2_engram_prefetch(ik2_engram_loader_t *el, const uint64_t *row_ids, size_t count);

/* Fetch a single BF16 row (from LRU or mmap) and copy raw BF16 bytes into dst */
int  ik2_engram_fetch_bf16(ik2_engram_loader_t *el, uint64_t row_id, uint16_t *dst_bf16);

/* Gather `count` rows as decoded FP32 [count, dim] into caller buffer */
int  ik2_engram_gather_f32(ik2_engram_loader_t *el, const uint64_t *row_ids,
                           size_t count, float *dst_f32);

/* Gather `count` BF16 rows into the small GPU staging BO (returns staging_bo.gpu_va) */
int  ik2_engram_gather_to_gpu(ik2_engram_loader_t *el, const uint64_t *row_ids,
                              size_t count, uint64_t *gpu_va_out);

/* Deterministic rolling hash mapping an N-gram token tuple into [0, vocab_size) */
uint64_t ik2_engram_hash_ngram(const uint32_t *tokens, size_t n, uint64_t vocab_size);

#ifdef __cplusplus
}
#endif

#endif /* ENGRAM_LOADER_H */
