/*
 * prefix_cache.h — Block-Merkle 48-Virtual-Layer Looped-Transformer Prefix Cache (v2)
 *
 * Target: exl3deck (grant-ai/Inkling-2-Mini-EXL3 on Steam Deck OLED, 16 GB LPDDR5,
 *         4-core/8-thread Zen 2 CPU + bare-metal RDNA 2 gfx1033 unified GTT BOs)
 *
 * Breakthroughs over v1 (IK2PFX01 -> IK2PFX02):
 *   1. Pre-Commit mmap + 4-Thread Parallel Stripe Checksum & Scatter Copy:
 *      Maps snapshot read-only via mmap(), validates a 1024-byte MAC-protected header
 *      and P=8 parallel 64-bit payload stripe hashes across 4 persistent worker
 *      pthreads BEFORE writing a single byte to destination GPU BO pointers
 *      (zero destination dirtying on corrupt files, zero rollback clobber, automatic
 *      munmap + unlink self-healing, and transparent v1 IK2PFX01 fallback).
 *   2. In-RAM Differential Session Watermark, Pinned Read-Only VMA Ring & Tail-Only Delta Restore:
 *      Tracks live GPU BO token watermarks, 64-token Block-Merkle chains, and an
 *      inode-validated LRU cache of read-only snapshot mappings in ik2_prefix_session_t.
 *      When rewinding cur_live_tokens -> target_tokens:
 *        - cur_live_tokens == target_tokens: 0-byte instant hit (~1-3 us).
 *        - cur_live_tokens >  target_tokens: copies 0 B of Full-Attn KV, only
 *          overwritten SWA ring slots (0 B when cur_live_tokens <= kv_cap, or
 *          min(delta, kv_cap) slots when wrapped), 48x4 sconv4 rings (3.83 MB),
 *          and overwritten DFlash2 KV ring slots — all pre-commit verified via
 *          32-slot-aligned bucket hashes in the IK2PFX02 header with zero read
 *          amplification, zero malloc/free churn, and zero PTE/TLB shootdown churn.
 */

#ifndef IK2_PREFIX_CACHE_H
#define IK2_PREFIX_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef IK2_NUM_VIRT_LAYERS
#define IK2_NUM_VIRT_LAYERS 48u
#endif

#ifndef IK2_HIDDEN_DIM
#define IK2_HIDDEN_DIM 2304u
#endif

#ifndef IK2_KV_HEADS
#define IK2_KV_HEADS 8u
#endif

#ifndef IK2_HEAD_DIM
#define IK2_HEAD_DIM 128u
#endif

#define IK2_PFX_BLOCK_TOKENS       64u
#define IK2_PFX_VERSION_V1         1u
#define IK2_PFX_VERSION            2u
#define IK2_PFX_VERSION_V3         3u
#define IK2_PFX_MAGIC_V1           "IK2PFX01"
#define IK2_PFX_MAGIC_V2           "IK2PFX02"
#define IK2_PFX_MAGIC_V3           "IK2PFX03"
#define IK2_PFX_MAX_DELTA_TOKENS   2048u
#define IK2_PFX_NUM_STRIPES        8u
#define IK2_PFX_SWA_BUCKETS        36u
#define IK2_PFX_DFLASH_BUCKETS     64u
#define IK2_PFX_NUM_WORKERS        4u
#define IK2_PFX_PARALLEL_MIN_BYTES (4ull * 1024ull * 1024ull)
#define IK2_PFX_SESSION_MAX_EXACT  16u
#define IK2_PFX_SESSION_MAX_PINS   4u

/* Header flags for IK2PFX02 */
#define IK2_PFX_FLAG_HAS_DFLASH      (1u << 0)
#define IK2_PFX_FLAG_SEGREGATED_HOT  (1u << 1)
#define IK2_PFX_FLAG_DFLASH_RING     (1u << 2)

/*
 * Per-virtual-layer host-mapped GPU BO binding (48 virtual visits: 40 SWA + 8 Full-Attn).
 * Shapes:
 *   k_cache    : uint8_t[8, kv_cap, 128]  (FP8 E4M3FN K cache)
 *   v_cache    : uint8_t[8, kv_cap, 128]  (FP8 E4M3FN V cache)
 *   kv_scale   : float[8, kv_cap, 2]      (FP32 K/V scales)
 *   attn_sconv : float[3, 2304]           (3-tap FP32 attention short-conv ring)
 *   mlp_sconv  : float[3, 2304]           (3-tap FP32 MLP short-conv ring)
 *   k_sconv    : float[3, 1024]           (3-tap FP32 dynamic K short-conv ring)
 *   v_sconv    : float[3, 1024]           (3-tap FP32 dynamic V short-conv ring)
 */
typedef struct {
    void    *k_cache;
    void    *v_cache;
    void    *kv_scale;
    void    *attn_sconv;
    void    *mlp_sconv;
    void    *k_sconv;
    void    *v_sconv;
    uint32_t kv_cap;
    bool     is_full_attn;
    /* Optional P2 S7 sparse slab backing for full-attn layers (NULL = flat k_cache/v_cache/kv_scale) */
    void   **slab_cpus;
    uint32_t slab_tokens;
    uint32_t slab_count;
    uint32_t full_layer_idx;
    uint32_t num_full_layers;
} ik2_pfx_vlayer_bind_t;

typedef ik2_pfx_vlayer_bind_t ik2_prefix_vlayer_bind_t;

/*
 * Aggregate 48-visit + optional DFlash2 KV binding descriptor.
 *
 * Optional DFlash2 ring geometry fields (leave 0 for legacy opaque full-buffer copy,
 * or set dflash_kv_cap > 0 for 64x smaller tail-only DFlash2 ring delta restore;
 * e.g. exl3deck FP16 DFlash2: dflash_kv_cap=2048, dflash_kv_planes=10,
 * dflash_kv_stride_slots=2056, dflash_tok_bytes=2048).
 */
typedef struct {
    ik2_pfx_vlayer_bind_t vl[IK2_NUM_VIRT_LAYERS];
    void                 *dflash_kv;
    size_t                dflash_kv_bytes;
    uint32_t              dflash_ctx_len;
    uint64_t              model_fingerprint;
    uint32_t              loop_passes;

    /* Optional DFlash2 ring geometry for sub-plane delta restore (0 = opaque blob) */
    uint32_t              dflash_kv_cap;
    uint32_t              dflash_kv_planes;
    uint32_t              dflash_kv_stride_slots;
    uint32_t              dflash_tok_bytes;
} ik2_pfx_bind_t;

typedef ik2_pfx_bind_t ik2_prefix_binding_t;

/* On-disk 64-byte v1 header (preserved for backward-compatible mmap restore) */
typedef struct {
    char     magic[8];          /* "IK2PFX01" */
    uint32_t version;           /* 1u */
    uint32_t n_tokens;
    uint32_t num_virt_layers;
    uint32_t dflash_ctx_len;
    uint64_t merkle_hi;
    uint64_t merkle_lo;
    uint64_t model_fingerprint;
    uint64_t payload_bytes;
    uint64_t payload_checksum;
} ik2_pfx_hdr_v1_t;

/*
 * On-disk 1024-byte (16 x 64B cache-line / 4 x 256B AVX/RDNA2-aligned) v2 header ("IK2PFX02").
 * Segregates hot delta state (sconv4 + SWA KV + dflash_kv) ahead of cold Full-Attn KV,
 * embeds an 8-stripe 64-bit hash tree for 4-thread cold verification, and embeds
 * 32-slot-aligned SWA (36 buckets) & DFlash2 (64 buckets) hashes for zero-amplification
 * pre-commit verified differential delta restores.
 */
typedef struct {
    char     magic[8];                                     /* "IK2PFX02" */
    uint32_t version;                                      /* 2u */
    uint32_t flags;                                        /* IK2_PFX_FLAG_* */
    uint32_t n_tokens;
    uint32_t num_virt_layers;                              /* 48u */
    uint32_t dflash_ctx_len;
    uint32_t num_stripes;                                  /* 8u */
    uint32_t dflash_kv_cap;
    uint32_t dflash_kv_planes;
    uint32_t dflash_kv_stride_slots;
    uint32_t dflash_tok_bytes;

    uint64_t merkle_hi;
    uint64_t merkle_lo;
    uint64_t model_fingerprint;
    uint64_t layout_fingerprint;
    uint64_t payload_bytes;
    uint64_t dflash_kv_bytes;
    uint64_t hot_sconv_bytes;                              /* [0 .. hot_sconv_bytes) = 48x4 sconv4 */
    uint64_t hot_delta_bytes;                              /* [0 .. hot_delta_bytes) = sconv4 + SWA + dflash */
    uint64_t hot_sconv_hash;                               /* Pre-commit hash of sconv4 slab */
    uint64_t payload_checksum;                             /* Root hash over stripe_hashes[0..7] */

    uint64_t stripe_hashes[IK2_PFX_NUM_STRIPES];           /* 8 uniform byte-stripe hashes */
    uint64_t swa_bucket_hashes[IK2_PFX_SWA_BUCKETS];       /* 36 32-slot-aligned SWA hashes */
    uint64_t dflash_bucket_hashes[IK2_PFX_DFLASH_BUCKETS]; /* 64 32-slot-aligned DFlash2 hashes */
    uint64_t dflash_pad_hash;                              /* Dedicated hash for DFlash2 draft scratch tail */
    uint64_t reserved[2];
    uint64_t header_mac;                                   /* 64-bit MAC over header bytes [0..1015] */
} ik2_pfx_hdr_v2_t;

/* Restore execution path telemetry */
typedef enum {
    IK2_PFX_MODE_MISS       = 0,
    IK2_PFX_MODE_COLD_MMAP  = 1, /* Full 4-thread pre-commit mmap checksum + scatter copy */
    IK2_PFX_MODE_DELTA_TAIL = 2, /* Differential tail-only delta restore from mmap */
    IK2_PFX_MODE_EXACT_NOOP = 3, /* 0-byte instant in-RAM watermark match */
    IK2_PFX_MODE_DELTA_FWD  = 4  /* Incremental forward IK2PFX03 delta applied onto live base */
} ik2_pfx_restore_mode_t;

/*
 * On-disk 512-byte v3 incremental delta header ("IK2PFX03").
 * Stores 1-hop append-only diff from a verified IK2PFX02 base snapshot:
 *   sconv4 (3.83 MB) + modified SWA ring slices + modified DFlash2 ring slices +
 *   appended Full-Attn KV slices [base_tokens .. n_tokens).
 */
typedef struct {
    char     magic[8];                               /* "IK2PFX03" */
    uint32_t version;                                /* 3u */
    uint32_t flags;                                  /* IK2_PFX_FLAG_* */
    uint32_t n_tokens;
    uint32_t base_tokens;
    uint32_t num_virt_layers;                        /* 48u */
    uint32_t dflash_ctx_len;
    uint32_t num_stripes;                            /* 8u */
    uint32_t dflash_kv_cap;
    uint32_t dflash_kv_planes;
    uint32_t dflash_kv_stride_slots;
    uint32_t dflash_tok_bytes;
    uint32_t swa_nr;
    uint32_t swa_lo[2];
    uint32_t swa_hi[2];
    uint32_t df_nr;
    uint32_t df_lo[2];
    uint32_t df_hi[2];
    uint32_t has_df_pad;

    uint64_t merkle_hi;
    uint64_t merkle_lo;
    uint64_t base_merkle_hi;
    uint64_t base_merkle_lo;
    uint64_t model_fingerprint;
    uint64_t layout_fingerprint;
    uint64_t payload_bytes;
    uint64_t dflash_kv_bytes;
    uint64_t hot_sconv_bytes;
    uint64_t hot_sconv_hash;
    uint64_t payload_checksum;
    uint64_t stripe_hashes[IK2_PFX_NUM_STRIPES];
    uint64_t reserved[27];
    uint64_t header_mac;                             /* 64-bit MAC over header bytes [0..503] */
} ik2_pfx_hdr_v3_t;

typedef struct {
    ik2_pfx_restore_mode_t mode;
    uint32_t               prev_live_tokens;
    uint32_t               restored_tokens;
    size_t                 snapshot_payload_bytes;
    size_t                 bytes_checksummed;
    size_t                 bytes_copied;
} ik2_pfx_restore_stats_t;

/* Exact non-64-multiple checkpoint entry tracked in an active session */
typedef struct {
    uint32_t n_tokens;
    uint32_t dflash_ctx_len;
    uint64_t hi;
    uint64_t lo;
} ik2_pfx_exact_pt_t;

/* Inode-validated persistent read-only VMA slot avoiding PTE fault & munmap TLB churn */
typedef struct {
    bool     in_use;
    uint32_t n_tokens;
    uint64_t hi;
    uint64_t lo;
    uint64_t dev;
    uint64_t ino;
    size_t   map_sz;
    size_t   alloc_sz;
    void    *map;
    uint64_t lru_tick;
} ik2_pfx_mmap_pin_t;

/*
 * In-RAM differential prefix session tracker.
 */
typedef struct {
    bool               active;
    uint64_t           model_fingerprint;
    uint64_t           layout_fingerprint;
    uint64_t           bind_ptr_fingerprint;
    uint32_t           cur_live_tokens;
    uint32_t           cur_dflash_ctx_len;

    uint64_t          *blk_hi;       /* 1-indexed [1..num_blocks], block k = 64*k tokens */
    uint64_t          *blk_lo;
    uint32_t           num_blocks;   /* Valid blocks <= cur_live_tokens / 64 */
    uint32_t           cap_blocks;

    ik2_pfx_exact_pt_t exact_pts[IK2_PFX_SESSION_MAX_EXACT];
    uint32_t           num_exact_pts;

    ik2_pfx_mmap_pin_t pins[IK2_PFX_SESSION_MAX_PINS];
    uint64_t           pin_clock;

    /* Anchor to latest verified IK2PFX02 base snapshot for 1-hop IK2PFX03 incremental saves */
    bool               has_last_base;
    uint32_t           last_base_tokens;
    uint64_t           last_base_hi;
    uint64_t           last_base_lo;

    /* Reusable scratch buffers & sparse VMA eliminating per-rewind munmap TLB shootdowns */
    void              *scratch_plan;
    void              *scratch_ops;
    size_t             scratch_ops_cap;
    void              *sparse_vma;
    size_t             sparse_vma_cap;
} ik2_prefix_session_t;

/* ============================================================================
 * Backward-Compatible Core Prefix Cache APIs
 * ============================================================================ */

void ik2_pfx_merkle128_v2(const uint32_t *tokens,
                          uint32_t n_tokens,
                          uint64_t model_fingerprint,
                          uint64_t *hi_out,
                          uint64_t *lo_out);

void ik2_prefix_merkle128(uint64_t model_fp, uint32_t loop_passes,
                          const uint32_t *tokens, uint32_t n_tokens,
                          uint64_t *hi_out, uint64_t *lo_out);

uint64_t ik2_prefix_bind_fingerprint(const ik2_pfx_bind_t *bind);

int ik2_pfx_cache_save_v2(const char *cache_dir,
                          const uint32_t *tokens,
                          uint32_t n_tokens,
                          const ik2_pfx_bind_t *bind);

int ik2_prefix_cache_save(const char *cache_dir,
                          const ik2_prefix_binding_t *bind,
                          const uint32_t *tokens,
                          uint32_t n_tokens);

int ik2_pfx_cache_lookup_and_restore_v2(const char *cache_dir,
                                        const uint32_t *tokens,
                                        uint32_t n_tokens,
                                        ik2_pfx_bind_t *bind,
                                        uint32_t *restored_tokens_out);

int ik2_prefix_cache_lookup_and_restore(const char *cache_dir,
                                        ik2_prefix_binding_t *bind,
                                        const uint32_t *tokens,
                                        uint32_t max_restore_tokens,
                                        uint32_t *restored_tokens_out);

/* ============================================================================
 * Differential In-RAM Session Watermark & Tail-Only Delta Restore APIs
 * ============================================================================ */

void ik2_prefix_session_init(ik2_prefix_session_t *sess);
void ik2_prefix_session_invalidate(ik2_prefix_session_t *sess);
void ik2_prefix_session_free(ik2_prefix_session_t *sess);

int ik2_prefix_session_set_live(ik2_prefix_session_t *sess,
                                const uint32_t *tokens,
                                uint32_t live_tokens,
                                const ik2_pfx_bind_t *bind);

int ik2_prefix_cache_save_session(ik2_prefix_session_t *sess,
                                  const char *cache_dir,
                                  const uint32_t *tokens,
                                  uint32_t n_tokens,
                                  const ik2_pfx_bind_t *bind);

int ik2_prefix_cache_restore_session(ik2_prefix_session_t *sess,
                                     const char *cache_dir,
                                     const uint32_t *tokens,
                                     uint32_t n_tokens,
                                     ik2_pfx_bind_t *bind,
                                     uint32_t *restored_tokens_out,
                                     ik2_pfx_restore_stats_t *stats_out);

void ik2_prefix_cache_shutdown_pool(void);

/* Stage 5 (U23): Bounded NVMe cache quota (default 4096 MiB, 0 = disabled) */
void     ik2_prefix_cache_set_max_bytes(uint64_t max_bytes);
uint64_t ik2_prefix_cache_get_max_bytes(void);
void     ik2_prefix_cache_enforce_quota(const char *cache_dir, const char *keep_path);

/* ============================================================================
 * Wave-3: IK2MEMO1 MAC-Certified Deterministic Continuation Ledger
 * ============================================================================ */
#define IK2_MEMO_MAGIC     "IK2MEMO1"
#define IK2_MEMO_VERSION   1u
#define IK2_MEMO_FLAG_EOS  (1u << 0)

uint64_t ik2_prefix_memo_fingerprint(uint64_t model_fingerprint,
                                     uint32_t prefill_passes,
                                     uint32_t decode_passes,
                                     bool     use_shortlist);

int ik2_prefix_memo_save(const char *cache_dir,
                         uint64_t memo_fingerprint,
                         const uint32_t *prompt_tokens,
                         uint32_t n_prompt,
                         const uint32_t *gen_tokens,
                         uint32_t n_gen,
                         bool hit_eos);

int ik2_prefix_memo_lookup(const char *cache_dir,
                           uint64_t memo_fingerprint,
                           const uint32_t *prompt_tokens,
                           uint32_t n_prompt,
                           uint32_t *out_gen_tokens,
                           uint32_t max_out_tokens,
                           uint32_t *n_restored_out,
                           bool *hit_eos_out);

/* ============================================================================
 * Stage 5 (U24): IK2MOD01 Position-Decoupled Modular KV Slab Linker
 *   - 1,024-token Wyhash64 8-stripe pre-RoPE / NoPE 3.125-bpe slabs (6.25 MiB)
 *   - Pre-commit 8-stripe verification (0 BO dirtying on corrupt slab)
 *   - Atomic fsync + POSIX_FADV_DONTNEED + rename + bounded NVMe LRU quota
 * ============================================================================ */
#define IK2_MODKV_MAGIC            "IK2MOD01"
#define IK2_MODKV_VERSION          1u
#define IK2_MODKV_SLAB_TOKENS      1024u
#define IK2_MODKV_NUM_STRIPES      8u
#define IK2_MODKV_PAYLOAD_BYTES    (8u * 8u * IK2_MODKV_SLAB_TOKENS * 2u * 50u) /* 6,553,600 B */

void ik2_modkv_slab_hash(uint64_t model_fp,
                         uint32_t loop_passes,
                         const uint32_t *slab_tokens,
                         uint32_t n_tokens,
                         uint64_t *hi_out,
                         uint64_t *lo_out);

bool ik2_modkv_probe_slab(const char *cache_dir,
                          uint64_t model_fp,
                          uint32_t loop_passes,
                          const uint32_t *slab_tokens,
                          uint32_t n_tokens);

int ik2_modkv_save_slab(const char *cache_dir,
                        uint64_t model_fp,
                        uint32_t loop_passes,
                        uint32_t orig_pos,
                        const uint32_t *slab_tokens,
                        uint32_t n_tokens,
                        uint64_t prev_hi,
                        uint64_t prev_lo,
                        const void *payload_3bpe,
                        size_t payload_bytes);

int ik2_modkv_load_slab(const char *cache_dir,
                        uint64_t model_fp,
                        uint32_t loop_passes,
                        const uint32_t *slab_tokens,
                        uint32_t n_tokens,
                        void *dst_payload_3bpe,
                        size_t dst_cap_bytes,
                        uint32_t *orig_pos_out,
                        uint64_t *prev_hi_out,
                        uint64_t *prev_lo_out);

/* ============================================================================
 * Stage 6 (U28): IK2MEMO2 Slot-Canonicalized Action Ledger (`<= 16 MiB` MAP_PRIVATE)
 *   - Tier-1 (`0.45 ms`): exact skeleton + Merkle + slot-type match -> `$SLOT_0..7` replay
 *   - Tier-2 (`3.8 ms`): `exl3_k4_embed_lookup_m` + Entry `L0–5` `dflash_taps[0]`
 *     (`cos >= 0.995`) -> replay or resume straight from `L5` into `L6–17 (3x) + L18–23`
 *   - Adversarial guard: 0.00% false hits on negation, missing-param, injection,
 *     and ASR self-correction turns.
 * ============================================================================ */
#define IK2_MEMO2_MAGIC             "IK2MEMO2"
#define IK2_MEMO2_VERSION           2u
#define IK2_MEMO2_MAX_SLOTS         8u
#define IK2_MEMO2_MAX_SLOT_VAL      160u
#define IK2_MEMO2_MAX_TEMPLATE_LEN  1408u
#define IK2_MEMO2_MAX_ENTRIES       2048u /* 64 + 2048 * 6144 B = 12.00 MiB (<= 16 MiB MAP_PRIVATE cap) */
#define IK2_MEMO2_FLAG_EOS          (1u << 0)
#define IK2_MEMO2_FLAG_HAS_L5       (1u << 1)
#define IK2_MEMO2_DEFAULT_COS       0.995f

typedef enum {
    IK2_SLOT_NONE         = 0,
    IK2_SLOT_URL          = 1,
    IK2_SLOT_UUID         = 2,
    IK2_SLOT_ISO_DATETIME = 3,
    IK2_SLOT_EMAIL        = 4,
    IK2_SLOT_PATH         = 5,
    IK2_SLOT_ID           = 6,
    IK2_SLOT_PHONE        = 7,
    IK2_SLOT_NUMBER       = 8
} ik2_memo2_slot_type_t;

typedef struct {
    bool     eligible;        /* False if adversarial guard triggered (negation/injection/ASR-correction/etc.) */
    char     reject_reason[32];
    uint64_t prefix_hash64;   /* Hash of system+tools+prior turns before the last user turn */
    uint64_t skel_hi;         /* 128-bit hash of canonicalized user skeleton */
    uint64_t skel_lo;
    uint16_t slot_count;
    uint8_t  slot_types[IK2_MEMO2_MAX_SLOTS];
    char     slot_vals[IK2_MEMO2_MAX_SLOTS][IK2_MEMO2_MAX_SLOT_VAL];
    char     skeleton[2048];
    size_t   skeleton_len;
} ik2_memo2_canon_t;

/* Canonicalize prompt into typed `$SLOT_0..7` skeleton + adversarial safety guard */
void ik2_memo2_canonicalize(const char *prompt, size_t prompt_len,
                            uint64_t memo_fingerprint,
                            ik2_memo2_canon_t *out);

/* Save a canonicalized response template (with optional 2304-dim FP32 L5 tap vector) */
int  ik2_memo2_save(const char *cache_dir,
                    uint64_t memo_fingerprint,
                    const ik2_memo2_canon_t *canon,
                    uint32_t prompt_tokens,
                    const char *response_text,
                    size_t response_len,
                    const float *l5_hidden_f32, /* Optional FP32[2304] L5 tap */
                    bool hit_eos);

/* Tier-1 lookup: exact skeleton + slot-type match (`<= 16 MiB` MAP_PRIVATE) */
int  ik2_memo2_lookup_tier1(const char *cache_dir,
                            uint64_t memo_fingerprint,
                            const ik2_memo2_canon_t *canon,
                            char **out_text,
                            size_t *out_len,
                            bool *hit_eos_out);

/* Fast check: does ledger contain any Tier-2 L5 candidate matching fingerprint/prefix/slot_types? */
bool ik2_memo2_has_tier2_candidates(const char *cache_dir,
                                    uint64_t memo_fingerprint,
                                    const ik2_memo2_canon_t *canon,
                                    uint32_t prompt_tokens);

/* Tier-2 lookup: Entry `L0–5` `dflash_taps[0]` cosine >= `min_cos` (default 0.995) */
int  ik2_memo2_lookup_tier2(const char *cache_dir,
                            uint64_t memo_fingerprint,
                            const ik2_memo2_canon_t *canon,
                            uint32_t prompt_tokens,
                            const float *l5_hidden_f32, /* FP32[2304] L5 tap */
                            float min_cos,
                            float *best_cos_out,
                            char **out_text,
                            size_t *out_len,
                            bool *hit_eos_out);

#ifdef __cplusplus
}
#endif

#endif /* IK2_PREFIX_CACHE_H */
