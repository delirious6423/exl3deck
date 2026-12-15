/*
 * engram_loader.c — P3 BF16 NVMe SSD Engram Loader Implementation
 */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#include "engram_loader.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static inline uint64_t engram_hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint64_t ik2_engram_hash_ngram(const uint32_t *tokens, size_t n, uint64_t vocab_size) {
    if (!tokens || n == 0u || vocab_size == 0u) return 0u;
    uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t)n * 0x517cc1b727220a95ull);
    for (size_t i = 0u; i < n; ++i) {
        h ^= engram_hash64((uint64_t)tokens[i] + 0x9e3779b97f4a7c15ull * (i + 1u));
        h = (h << 13) | (h >> 51);
        h *= 0x94d049bb133111ebull;
    }
    return h % vocab_size;
}

/* Open-addressed LRU lookup (caller holds no lock; cache is single-inference-thread) */
static int32_t engram_ht_find(const ik2_engram_loader_t *el, uint64_t row_id) {
    if (!el->ht_slots || el->ht_mask == 0u) return -1;
    size_t idx = (size_t)engram_hash64(row_id) & el->ht_mask;
    for (size_t p = 0u; p <= el->ht_mask; ++p) {
        uint32_t ent = el->ht_slots[idx];
        if (ent == 0u) return -1;
        uint32_t slot = ent - 1u;
        if (el->slot_row_id[slot] == row_id) return (int32_t)slot;
        idx = (idx + 1u) & el->ht_mask;
    }
    return -1;
}

static void engram_ht_remove(ik2_engram_loader_t *el, uint64_t old_row_id, uint32_t target_slot) {
    if (!el->ht_slots || old_row_id == UINT64_MAX) return;
    size_t mask = el->ht_mask;
    size_t idx = (size_t)engram_hash64(old_row_id) & mask;
    size_t found = SIZE_MAX;
    for (size_t p = 0u; p <= mask; ++p) {
        uint32_t ent = el->ht_slots[idx];
        if (ent == 0u) return;
        if (ent == target_slot + 1u) {
            found = idx;
            break;
        }
        idx = (idx + 1u) & mask;
    }
    if (found == SIZE_MAX) return;

    /* Backward-shift deletion preserves probe invariants with zero tombstones */
    size_t hole = found;
    size_t cur  = (hole + 1u) & mask;
    for (;;) {
        uint32_t ent = el->ht_slots[cur];
        if (ent == 0u) {
            el->ht_slots[hole] = 0u;
            return;
        }
        uint32_t s = ent - 1u;
        size_t nat = (size_t)engram_hash64(el->slot_row_id[s]) & mask;
        /* Check if cur can safely move back into hole */
        size_t dist_cur  = (cur  - nat) & mask;
        size_t dist_hole = (hole - nat) & mask;
        if (dist_hole < dist_cur) {
            el->ht_slots[hole] = ent;
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
}

static void engram_ht_insert(ik2_engram_loader_t *el, uint64_t row_id, uint32_t slot) {
    if (!el->ht_slots) return;
    size_t mask = el->ht_mask;
    size_t idx = (size_t)engram_hash64(row_id) & mask;
    for (size_t p = 0u; p <= mask; ++p) {
        if (el->ht_slots[idx] == 0u) {
            el->ht_slots[idx] = slot + 1u;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static void *engram_prefetch_worker(void *arg) {
    ik2_engram_loader_t *el = (ik2_engram_loader_t *)arg;
    for (;;) {
        pthread_mutex_lock(&el->pf_mu);
        while (!el->pf_stop && el->pf_head == el->pf_tail) {
            pthread_cond_wait(&el->pf_cv, &el->pf_mu);
        }
        if (el->pf_stop) {
            pthread_mutex_unlock(&el->pf_mu);
            break;
        }
        uint64_t batch[32];
        size_t nb = 0u;
        while (el->pf_head != el->pf_tail && nb < 32u) {
            batch[nb++] = el->pf_ring[el->pf_head];
            el->pf_head = (el->pf_head + 1u) % IK2_ENGRAM_PREFETCH_Q_CAP;
        }
        pthread_mutex_unlock(&el->pf_mu);

        for (size_t i = 0u; i < nb; ++i) {
            uint64_t rid = batch[i];
            if (rid >= el->vocab_size) continue;
            off_t off = (off_t)(el->tensor_file_off + rid * (uint64_t)el->row_bytes);
#ifdef POSIX_FADV_WILLNEED
            (void)posix_fadvise(el->st.fd, off, (off_t)el->row_bytes, POSIX_FADV_WILLNEED);
#else
            (void)off;
#endif
        }
    }
    return NULL;
}

static const st_tensor_t *find_engram_bf16_tensor(const st_file_t *st) {
    const char *cands[] = {
        "ngram_embedding.weight",
        "model.ngram_embedding.weight",
        "engram_embedding.weight",
        "model.engram_embedding.weight",
        "weight"
    };
    for (size_t i = 0u; i < sizeof(cands) / sizeof(cands[0]); ++i) {
        const st_tensor_t *t = st_find(st, cands[i]);
        if (t && t->dtype == ST_DTYPE_BF16 && t->ndim == 2u) return t;
    }
    for (size_t i = 0u; i < st->num_tensors; ++i) {
        const st_tensor_t *t = &st->tensors[i];
        if (t->dtype == ST_DTYPE_BF16 && t->ndim == 2u) return t;
    }
    return NULL;
}

int ik2_engram_init(ik2_engram_loader_t *el, gfx_device_t *dev,
                    const char *ngram_path, uint32_t cache_mb,
                    uint32_t staging_max_rows) {
    if (!el || !ngram_path || !ngram_path[0]) return -EINVAL;
    memset(el, 0, sizeof(*el));

    if (st_open(&el->st, ngram_path) != 0) {
        return -ENOENT;
    }
    el->st_open_ok = true;

    /* Locate & strictly verify ST_DTYPE_BF16 2D embedding table */
    el->tensor = find_engram_bf16_tensor(&el->st);
    if (!el->tensor || el->tensor->dtype != ST_DTYPE_BF16 ||
        el->tensor->ndim != 2u || el->tensor->shape[0] == 0u || el->tensor->shape[1] == 0u) {
        fprintf(stderr, "[engram] ERROR: %s does not contain a valid 2D ST_DTYPE_BF16 table\n", ngram_path);
        ik2_engram_free(el);
        return -EINVAL;
    }
    el->vocab_size      = el->tensor->shape[0];
    el->dim             = (uint32_t)el->tensor->shape[1];
    el->row_bytes       = (size_t)el->dim * sizeof(uint16_t);
    el->tensor_file_off = (uint64_t)el->st.data_base_offset + el->tensor->data_offset_begin;

    if (el->vocab_size > (uint64_t)(st_tensor_nbytes(el->tensor) / el->row_bytes)) {
        fprintf(stderr, "[engram] ERROR: BF16 tensor byte size smaller than [vocab=%llu, dim=%u]\n",
                (unsigned long long)el->vocab_size, el->dim);
        ik2_engram_free(el);
        return -EINVAL;
    }

    /* Prevent 128 KiB kernel readahead thrashing on random SSD N-gram lookups */
    (void)st_advise_random(&el->st);

    /* Allocate bounded host-RAM hot-row LRU cache */
    if (cache_mb == 0u) cache_mb = 32u;
    if (cache_mb > 512u) cache_mb = 512u;
    size_t budget_bytes = (size_t)cache_mb * 1024ull * 1024ull;
    uint32_t slots = (uint32_t)(budget_bytes / el->row_bytes);
    if (slots < 16u) slots = 16u;
    if ((uint64_t)slots > el->vocab_size) slots = (uint32_t)el->vocab_size;
    el->cache_slots = slots;

    size_t ht_cap = 32u;
    while (ht_cap < (size_t)slots * 2u) ht_cap <<= 1u;
    el->ht_mask = ht_cap - 1u;

    el->cache_data  = (uint8_t  *)malloc((size_t)slots * el->row_bytes);
    el->slot_row_id = (uint64_t *)malloc((size_t)slots * sizeof(uint64_t));
    el->slot_lru    = (uint64_t *)calloc((size_t)slots, sizeof(uint64_t));
    el->ht_slots    = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    if (!el->cache_data || !el->slot_row_id || !el->slot_lru || !el->ht_slots) {
        ik2_engram_free(el);
        return -ENOMEM;
    }
    for (uint32_t s = 0u; s < slots; ++s) el->slot_row_id[s] = UINT64_MAX;

    /* Optional small GPU staging BO (never USERPTR-pinning the multi-GB SSD shard!) */
    if (staging_max_rows == 0u) staging_max_rows = 64u;
    el->staging_max_rows = staging_max_rows;
    if (dev != NULL) {
        size_t stg_bytes = (size_t)staging_max_rows * el->row_bytes;
        if (stg_bytes < 4096u) stg_bytes = 4096u;
        stg_bytes = (stg_bytes + 4095u) & ~(size_t)4095u;
        if (gfx_bo_alloc(dev, stg_bytes, false, &el->staging_bo) != 0) {
            ik2_engram_free(el);
            return -ENOMEM;
        }
        el->has_gpu_staging = true;
    }

    /* Spawn background posix_fadvise prefetch worker */
    if (pthread_mutex_init(&el->pf_mu, NULL) == 0 &&
        pthread_cond_init(&el->pf_cv, NULL) == 0) {
        if (pthread_create(&el->pf_thread, NULL, engram_prefetch_worker, el) == 0) {
            el->pf_running = true;
        } else {
            pthread_cond_destroy(&el->pf_cv);
            pthread_mutex_destroy(&el->pf_mu);
        }
    }
    return 0;
}

void ik2_engram_free(ik2_engram_loader_t *el) {
    if (!el) return;
    if (el->pf_running) {
        pthread_mutex_lock(&el->pf_mu);
        el->pf_stop = true;
        pthread_cond_signal(&el->pf_cv);
        pthread_mutex_unlock(&el->pf_mu);
        pthread_join(el->pf_thread, NULL);
        pthread_cond_destroy(&el->pf_cv);
        pthread_mutex_destroy(&el->pf_mu);
        el->pf_running = false;
    }
    if (el->has_gpu_staging) {
        gfx_bo_free(&el->staging_bo);
        el->has_gpu_staging = false;
    }
    free(el->cache_data);
    free(el->slot_row_id);
    free(el->slot_lru);
    free(el->ht_slots);
    if (el->st_open_ok) {
        st_close(&el->st);
        el->st_open_ok = false;
    }
    memset(el, 0, sizeof(*el));
}

void ik2_engram_prefetch(ik2_engram_loader_t *el, const uint64_t *row_ids, size_t count) {
    if (!el || !row_ids || count == 0u || !el->pf_running) return;
    size_t queued = 0u;
    pthread_mutex_lock(&el->pf_mu);
    for (size_t i = 0u; i < count; ++i) {
        uint64_t rid = row_ids[i];
        if (rid >= el->vocab_size) continue;
        if (engram_ht_find(el, rid) >= 0) continue; /* already hot in RAM LRU */
        uint32_t next_tail = (el->pf_tail + 1u) % IK2_ENGRAM_PREFETCH_Q_CAP;
        if (next_tail == el->pf_head) break; /* queue full */
        el->pf_ring[el->pf_tail] = rid;
        el->pf_tail = next_tail;
        queued++;
    }
    if (queued > 0u) {
        el->prefetches += queued;
        pthread_cond_signal(&el->pf_cv);
    }
    pthread_mutex_unlock(&el->pf_mu);
}

int ik2_engram_fetch_bf16(ik2_engram_loader_t *el, uint64_t row_id, uint16_t *dst_bf16) {
    if (!el || !dst_bf16 || !el->st_open_ok || row_id >= el->vocab_size) return -EINVAL;

    int32_t hit = engram_ht_find(el, row_id);
    if (hit >= 0) {
        el->hits++;
        el->slot_lru[hit] = ++el->lru_tick;
        memcpy(dst_bf16, el->cache_data + (size_t)hit * el->row_bytes, el->row_bytes);
        return 0;
    }

    /* Cache miss: fault exact BF16 row from MADV_RANDOM mmap and insert into LRU victim */
    el->misses++;
    const uint8_t *base = st_tensor_data(&el->st, el->tensor);
    const uint8_t *src  = base + (size_t)(row_id * (uint64_t)el->row_bytes);

    /* Find empty slot or oldest LRU victim (bounded 16-way sampled sweep for O(1) latency) */
    uint32_t vic = 0u;
    if (el->cache_slots <= 64u) {
        uint64_t best_lru = UINT64_MAX;
        for (uint32_t s = 0u; s < el->cache_slots; ++s) {
            if (el->slot_row_id[s] == UINT64_MAX) { vic = s; break; }
            if (el->slot_lru[s] < best_lru) { best_lru = el->slot_lru[s]; vic = s; }
        }
    } else {
        uint32_t probe0 = (uint32_t)(engram_hash64(row_id ^ el->lru_tick) % el->cache_slots);
        uint64_t best_lru = UINT64_MAX;
        for (uint32_t k = 0u; k < 16u; ++k) {
            uint32_t s = (probe0 + k * 7u) % el->cache_slots;
            if (el->slot_row_id[s] == UINT64_MAX) { vic = s; break; }
            if (el->slot_lru[s] < best_lru) { best_lru = el->slot_lru[s]; vic = s; }
        }
    }

    if (el->slot_row_id[vic] != UINT64_MAX) {
        engram_ht_remove(el, el->slot_row_id[vic], vic);
    }
    uint8_t *slot_ptr = el->cache_data + (size_t)vic * el->row_bytes;
    memcpy(slot_ptr, src, el->row_bytes);
    el->slot_row_id[vic] = row_id;
    el->slot_lru[vic]    = ++el->lru_tick;
    engram_ht_insert(el, row_id, vic);

    memcpy(dst_bf16, slot_ptr, el->row_bytes);
    return 0;
}

int ik2_engram_gather_f32(ik2_engram_loader_t *el, const uint64_t *row_ids,
                          size_t count, float *dst_f32) {
    if (!el || !row_ids || !dst_f32) return -EINVAL;
    uint16_t *tmp = (uint16_t *)malloc(el->row_bytes);
    if (!tmp) return -ENOMEM;
    for (size_t i = 0u; i < count; ++i) {
        int r = ik2_engram_fetch_bf16(el, row_ids[i], tmp);
        if (r != 0) { free(tmp); return r; }
        float *out = dst_f32 + i * (size_t)el->dim;
        for (uint32_t d = 0u; d < el->dim; ++d) {
            out[d] = bf16_to_f32(tmp[d]);
        }
    }
    free(tmp);
    return 0;
}

int ik2_engram_gather_to_gpu(ik2_engram_loader_t *el, const uint64_t *row_ids,
                             size_t count, uint64_t *gpu_va_out) {
    if (!el || !row_ids || !gpu_va_out || !el->has_gpu_staging || !el->staging_bo.cpu_ptr) {
        return -EINVAL;
    }
    if (count > el->staging_max_rows) return -ENOSPC;
    uint8_t *dst = (uint8_t *)el->staging_bo.cpu_ptr;
    for (size_t i = 0u; i < count; ++i) {
        int r = ik2_engram_fetch_bf16(el, row_ids[i], (uint16_t *)(dst + i * el->row_bytes));
        if (r != 0) return r;
    }
    *gpu_va_out = el->staging_bo.gpu_va;
    return 0;
}
