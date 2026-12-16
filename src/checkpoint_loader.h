/*
 * checkpoint_loader.h — Sharded grant-ai/Inkling-2-Mini-EXL3 -> 12 GiB Slab GPU BO Loader
 */

#ifndef CHECKPOINT_LOADER_H
#define CHECKPOINT_LOADER_H

#include "amdgpu_pm4.h"
#include "inkling2_forward.h"
#include "model_arch.h"
#include "safetensors_loader.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_MAX_SHARDS 128
#define IK2_MAX_MTP_LAYERS 4

/* MTP (Multi-Token Prediction) draft head source descriptors (Qwen4 / DeepSeek-style) */
typedef struct {
    const st_file_t   *shard;
    const st_tensor_t *enorm;
    const st_tensor_t *hnorm;
    const st_tensor_t *eh_proj;
    const st_tensor_t *shared_head_norm;
    uint32_t           layer_idx;
    bool               present;
} ik2_mtp_head_src_t;

typedef struct {
    const st_file_t   *shard;
    const st_tensor_t *gate_trellis;
    const st_tensor_t *gate_suh;
    const st_tensor_t *gate_svh;
    const st_tensor_t *up_trellis;
    const st_tensor_t *up_suh;
    const st_tensor_t *up_svh;
    const st_tensor_t *down_trellis;
    const st_tensor_t *down_suh;
    const st_tensor_t *down_svh;
} ik2_expert_src_t;

typedef struct {
    st_file_t shards[IK2_MAX_SHARDS];
    char      shard_names[IK2_MAX_SHARDS][128];
    gfx_bo_t  shard_userptr_bos[IK2_MAX_SHARDS];     /* zero-copy USERPTR BOs for mmap'd shards */
    bool      shard_is_userptr[IK2_MAX_SHARDS];
    int32_t   dense_shard_idx;                       /* shard index of dense-00001.safetensors (-1 if none) */
    int32_t   layer_shard_idx[IK2_NUM_PHYS_LAYERS];  /* shard index of exl3-layer-XX.safetensors (-1 if none) */
    size_t    num_shards;

    gfx_bo_t  expert_ptrs_bo;                        /* GPU-resident uint64[24][9][128] VA table */
    gfx_bo_t  shortlist_bo;                          /* Optional 32K vocab shortlist uint32[32768] */
    uint32_t *shortlist_ids_cpu;                     /* CPU copy of 32K shortlist token IDs */
    uint32_t  shortlist_size;
    bool      using_userptr;                         /* true when all shards mapped zero-copy via USERPTR */
    bool      hybrid_resident;                       /* true when all 3072 experts resident (GTT + USERPTR overflow) */
    uint32_t  hybrid_gtt_experts;                    /* experts permanently pinned in GTT ecache BO */
    uint32_t  hybrid_uptr_experts;                   /* overflow experts mapped zero-copy via USERPTR */
    uint32_t  hybrid_uptr_shards;                    /* number of USERPTR shard BOs attached to CS */
    bool      layer_all_gtt[IK2_NUM_PHYS_LAYERS];    /* true iff all 128 experts of layer live in writable GTT */

    gfx_bo_t *gpu_bos;
    size_t    num_bos;
    size_t    cap_bos;
    size_t    dense_bo_count;                        /* gpu_bos[0..dense_bo_count-1] hold all dense weights */
    int32_t   layer_expert_bo[IK2_NUM_PHYS_LAYERS];  /* -1 when staged on demand */
    ik2_expert_src_t expert_src[IK2_NUM_PHYS_LAYERS][IK2_NUM_EXPERTS];
    size_t    expert_total_bytes;                    /* total mmap'd EXL3 expert bytes across 24 layers */
    size_t    cur_slab_used;   /* bump offset inside gpu_bos[num_bos - 1] */
    size_t    allocated_bytes; /* total GPU BO bytes allocated */
    size_t    used_bytes;      /* actual tensor bytes packed into slabs */
    size_t    budget_bytes;
    bool      mock_cpu_mode;   /* true when running without /dev/dri for CI tests */

    /* P3 Runtime Multi-Model Architecture + MTP discovery */
    ik2_model_arch_t   arch;
    ik2_mtp_head_src_t mtp_heads[IK2_MAX_MTP_LAYERS];
    uint32_t           num_mtp_heads;
} ik2_checkpoint_t;

/*
 * Direct-mapped / LRU GPU expert cache: caches up to `num_slots` experts
 * (each 3.125 MiB) inside a single GTT BO so hot experts across loop passes
 * and consecutive tokens require ZERO CPU memcpy.
 */
#define IK2_EXPERT_SLOT_BYTES (3200ull * 1024ull) /* 3.125 MiB per expert slot */

typedef struct {
    gfx_bo_t  bo;
    gfx_bo_t  phase_bo[3]; /* Hybrid-resident per-phase pinned GTT BOs: [0]=L0..5, [1]=L6..17, [2]=L18..23 */
    uint32_t  num_slots;
    uint32_t  lfu_slots;    /* [0 .. lfu_slots-1]: LFU + age-tiebreak resident slots */
    uint32_t  bypass_slots; /* [lfu_slots .. num_slots-1]: first-touch bypass ring */
    int32_t  *slot_tag;     /* (pl << 8) | e, or -1 if empty */
    uint64_t *slot_lru;     /* monotonic tick for age-tiebreak / bypass LRU */
    uint32_t *slot_freq;    /* access frequency for LFU eviction */
    uint32_t  touch_count[IK2_NUM_PHYS_LAYERS][IK2_NUM_EXPERTS];
    uint64_t  tick;
    uint64_t  hits;
    uint64_t  misses;
    uint64_t  bypass_stages;
    ik2_expert_weights_t *slot_vas;
} ik2_expert_cache_t;

int  ik2_expert_cache_init(ik2_expert_cache_t *c, gfx_device_t *dev, uint32_t num_slots);
void ik2_expert_cache_free(ik2_expert_cache_t *c);
/* Pure-CPU lookup/victim selection (U08 LFU + age-tiebreak + first-touch bypass; testable with dev==NULL) */
int32_t ik2_expert_cache_select_slot(ik2_expert_cache_t *c, uint32_t pl, uint32_t e,
                                     uint64_t pinned_tick, bool *is_hit_out);

/* Stage/lookup the 8 router-selected experts for physical layer `pl` via the GPU cache */
int  ik2_checkpoint_stage_top8_cached(const ik2_checkpoint_t *ckpt, ik2_runtime_t *rt,
                                      uint32_t pl, const uint32_t top8_ids[IK2_TOP_K],
                                      ik2_expert_cache_t *cache);

/* Backfill any uncached (VA==0) entries in expert_ptrs_bo with a valid same-layer
 * resident expert VA so single-IB 48-layer indirect dispatch can never VM-fault. */
void ik2_checkpoint_seal_expert_ptrs(const ik2_checkpoint_t *ckpt,
                                     const ik2_expert_cache_t *cache);

/*
 * Hybrid GTT + USERPTR Resident Mode (--hybrid-resident 1):
 * Pre-loads hot experts (prioritizing looped layers 6..17, then 0..5, then 18..23)
 * tightly packed into a single pinned GTT BO (<= gtt_budget_bytes), maps ONLY the
 * remaining overflow shards via DRM_AMDGPU_GEM_USERPTR (with MADV_WILLNEED), drops
 * duplicate page cache on 100%-GTT shards (MADV_DONTNEED), and permanently seals
 * expert_ptrs_bo with exact GPU VAs for all 3,072 experts.
 */
int  ik2_checkpoint_init_hybrid_resident(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                         ik2_runtime_t *rt, ik2_expert_cache_t *cache,
                                         size_t gtt_budget_bytes);

/* Load bundled DFlash2 r4 NVFP4 drafter from <model_dir>/dflash2/model.safetensors */
typedef struct {
    gfx_bo_t              bo;
    ik2_dflash2_weights_t w;
    st_file_t             st;
    bool                  st_open_ok;
    bool                  has_selector;
    uint32_t              selector_vocab;
    uint32_t              selector_rank;
    const uint8_t        *pred_cb_q;   /* [vocab, 128] U8 packed FP4 E2M1 (mmap'd, 0 GTT) */
    const uint8_t        *pred_cb_sc;  /* [vocab, 16]  FP8 E4M3 */
    float                 pred_cb_sc2;
    const uint8_t        *succ_cb_q;   /* [vocab, 128] U8 packed FP4 E2M1 (mmap'd, 0 GTT) */
    const uint8_t        *succ_cb_sc;  /* [vocab, 16]  FP8 E4M3 */
    float                 succ_cb_sc2;
    gfx_bo_t              selector_userptr_bo;    /* S1 U02: zero-copy USERPTR for GPU df2_selector_top16_m */
    bool                  selector_userptr_valid;
} ik2_dflash2_ckpt_t;

int  ik2_dflash2_load(ik2_dflash2_ckpt_t *df, gfx_device_t *dev, const char *model_dir);
void ik2_dflash2_free(ik2_dflash2_ckpt_t *df);

/* Legacy uncached 32 MiB staging helper */
int  ik2_checkpoint_stage_top8(const ik2_checkpoint_t *ckpt, ik2_runtime_t *rt,
                               uint32_t pl, const uint32_t top8_ids[IK2_TOP_K],
                               const gfx_bo_t *stage_bo);

/*
 * Open a sharded checkpoint directory (discovers LLM *.safetensors shards,
 * skips vision/dflash2 unless needed), packs tensors into 256-512 MiB slab BOs
 * under budget_bytes (12 GiB cap), and populates ik2_runtime_t GPU VAs.
 */
int  ik2_checkpoint_load(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                         const char *model_dir, size_t budget_bytes,
                         bool mock_cpu_mode, ik2_runtime_t *rt_out);
int  ik2_checkpoint_load_ex(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                            const char *model_dir, size_t budget_bytes,
                            bool mock_cpu_mode, bool use_userptr,
                            ik2_runtime_t *rt_out);

void ik2_checkpoint_free(ik2_checkpoint_t *ckpt);

/* Lookup a tensor across all opened shards */
const st_tensor_t *ik2_checkpoint_find(const ik2_checkpoint_t *ckpt,
                                       const char *tensor_name,
                                       const st_file_t **owner_shard_out);

/* P3: 3-Loop Joint Hessian NVFP4 Calibration Sidecar ("IK2LH01") */
typedef struct {
    bool     loaded;
    uint32_t num_entries;
    uint32_t num_seqs;
    uint32_t flags;
    /* Per physical layer [24] x dense matrix [6: wq,wk,wv,gate,o,wr] */
    float    repack_gs[IK2_NUM_PHYS_LAYERS][6];
    float    clip_alpha[IK2_NUM_PHYS_LAYERS][6];
    float    rms_match[IK2_NUM_PHYS_LAYERS][6];
    bool     has_mat[IK2_NUM_PHYS_LAYERS][6];
    /* LM head calibration */
    float    lm_repack_gs;
    float    lm_clip_alpha;
    float    lm_rms_match;
    bool     has_lm;
} ik2_nvfp4_calib_t;

int  ik2_load_nvfp4_calib(ik2_nvfp4_calib_t *cal, const char *path);

/* P3: Bilingual-Pinned 49K DFlash2 Draft Vocab Sidecar ("IK2DV01") */
int  ik2_load_draft_vocab_sidecar(const char *path, uint32_t max_vocab,
                                  uint32_t **ids_out, uint32_t *count_out,
                                  uint32_t *pinned_cjk_out);

/* Override loaded checkpoint shortlist with a validated IK2DV01 sidecar (any multiple of 128) */
int  ik2_checkpoint_override_shortlist(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                       ik2_runtime_t *rt, const uint32_t *ids, uint32_t count);

#ifdef __cplusplus
}
#endif

#endif /* CHECKPOINT_LOADER_H */
