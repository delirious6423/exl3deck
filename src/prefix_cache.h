/*
 * prefix_cache.h — Content-Addressed Block-Merkle 48-Virtual-Layer Looped-State Prefix Cache
 *
 * Persists and restores the coupled state of Inkling-2-Mini's 48 virtual visits:
 *   - 40 SWA virtual layers (FP8 K, FP8 V, FP32 KV scales up to min(N, 1024) live ring slots)
 *   -  8 Full-Attention virtual layers (FP8 K, FP8 V, FP32 KV scales for 0..N-1 active tokens)
 *   - 48 x 4 Short-Convolution 3-tap FP32 ring histories (attn, mlp, k, v)
 *   - Optional DFlash2 5-layer rolling context KV cache
 *
 * Keyed by chained 128-bit Merkle digests over 64-token blocks + model/config fingerprint,
 * with atomic tmp+rename writes and 64-bit payload integrity verification.
 */

#ifndef PREFIX_CACHE_H
#define PREFIX_CACHE_H

#include "inkling2_forward.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_PFX_BLOCK_TOKENS 64u

typedef struct {
    void    *k_cache;      /* uint8_t[8, kv_cap, 128] */
    void    *v_cache;      /* uint8_t[8, kv_cap, 128] */
    void    *kv_scale;     /* float[8, kv_cap, 2] */
    void    *attn_sconv;   /* float[3, 2304] */
    void    *mlp_sconv;    /* float[3, 2304] */
    void    *k_sconv;      /* float[3, 1024] */
    void    *v_sconv;      /* float[3, 1024] */
    uint32_t kv_cap;
    bool     is_full_attn;
} ik2_prefix_vlayer_bind_t;

typedef struct {
    ik2_prefix_vlayer_bind_t vl[IK2_NUM_VIRT_LAYERS];
    void    *dflash_kv;
    size_t   dflash_kv_bytes;
    uint32_t dflash_ctx_len;
    uint64_t model_fingerprint;
    uint32_t loop_passes;
} ik2_prefix_binding_t;

/* Compute chained 128-bit Merkle digest for tokens[0..n_tokens-1] */
void ik2_prefix_merkle128(uint64_t model_fp, uint32_t loop_passes,
                          const uint32_t *tokens, uint32_t n_tokens,
                          uint64_t *hi_out, uint64_t *lo_out);

/* Atomically snapshot coupled 48-virtual-layer state after prefilling `n_tokens` tokens */
int ik2_prefix_cache_save(const char *cache_dir,
                          const ik2_prefix_binding_t *bind,
                          const uint32_t *tokens,
                          uint32_t n_tokens);

/*
 * Probe `cache_dir` for the longest valid cached prefix <= `max_restore_tokens`
 * (checking exact `max_restore_tokens` and all 64-token Merkle block boundaries
 * in a single O(N) hash pass). Restores all 48 virtual layers bit-for-bit on hit.
 * Sets `*restored_tokens_out` to restored token count (0 on miss).
 */
int ik2_prefix_cache_lookup_and_restore(const char *cache_dir,
                                        ik2_prefix_binding_t *bind,
                                        const uint32_t *tokens,
                                        uint32_t max_restore_tokens,
                                        uint32_t *restored_tokens_out);

#ifdef __cplusplus
}
#endif

#endif /* PREFIX_CACHE_H */
