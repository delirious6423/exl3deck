/*
 * inkling2_engine.h — Milestone 4 End-to-End 12 GB Steam Deck OLED Runtime
 * Target: grant-ai/Inkling-2-Mini-EXL3 on AMD Van Gogh (gfx1033) via libdrm_amdgpu
 */

#ifndef INKLING2_ENGINE_H
#define INKLING2_ENGINE_H

#include "amdgpu_pm4.h"
#include "inkling2_forward.h"
#include "safetensors_loader.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_MAX_RAM_BUDGET_BYTES (12ull * 1024ull * 1024ull * 1024ull)
#define IK2_VOCAB_SHORTLIST      32768u
#define IK2_HEAD_DIM             128u
#define IK2_GAUSS_LUT_SIZE       256u
#define IK2_PENALTY_MAX_WINDOW   256u

typedef struct {
    const char *model_dir;
    const char *kernel_dir;
    uint32_t    max_ctx;         /* Default 32768 (fits under 12 GiB with 5:1 SWA) */
    bool        use_dflash2;     /* Enable bundled 298 MB DFlash2 r4 drafter */
    bool        use_vision;      /* Load 180 MB NVFP4-4/6 vision encoder */
    bool        dry_run;         /* CPU-only budget/plan verification without /dev/dri */
    float       temperature;
    float       top_p;
    uint32_t    seed;
} ik2_config_t;

typedef struct {
    size_t weights_bytes;
    size_t kv_cache_bytes;
    size_t conv_state_bytes;
    size_t scratch_bytes;
    size_t total_bytes;
    bool   fits_12gb;
} ik2_mem_plan_t;

/*
 * Zero-Allocation Windowed Repetition / Frequency / Presence Penalty Ring:
 *   Tracks up to `window` (<= 256) most recent generated vocabulary columns so
 *   hesitation/repetition loops on noisy ASR call transcripts are suppressed
 *   while touching <= 256 floats (1 KiB) instead of scanning 804 KiB of USWC GTT.
 */
typedef struct {
    float    rep_penalty;                       /* 1.0 = OFF (>1.0 penalizes repeated tokens) */
    float    freq_penalty;                      /* 0.0 = OFF (>0.0 subtracts count * freq_penalty) */
    float    pres_penalty;                      /* 0.0 = OFF (>0.0 subtracts pres_penalty once) */
    uint32_t window;                            /* Active sliding window size (1..256, default 128) */
    uint32_t ring[IK2_PENALTY_MAX_WINDOW];      /* Circular buffer of recent column IDs */
    uint32_t ring_len;
    uint32_t ring_head;
    uint32_t uniq_cols[IK2_PENALTY_MAX_WINDOW]; /* Compact deduplicated active columns */
    uint16_t uniq_cnts[IK2_PENALTY_MAX_WINDOW]; /* Occurrence count in active window */
    uint32_t num_uniq;
} ik2_penalty_ctx_t;

/* Compute exact 12 GB unified memory budget for a given context length & options */
ik2_mem_plan_t ik2_plan_memory(uint32_t max_ctx, bool use_dflash2, bool use_vision);

/* Generate the exact 256-entry standard normal quantile LUT (matches ref_milestone3.py) */
void ik2_build_gauss_lut_256(float out_lut[IK2_GAUSS_LUT_SIZE]);

/* Top-p / temperature / greedy token sampler */
uint32_t ik2_sample_token(const float *logits, uint32_t vocab_size,
                          float temperature, float top_p, uint64_t *rng_state);

/* Windowed Penalty Lifecycle & O(U) Application */
void     ik2_penalty_init(ik2_penalty_ctx_t *p, float rep_penalty,
                          float freq_penalty, float pres_penalty, uint32_t window);
bool     ik2_penalty_is_active(const ik2_penalty_ctx_t *p);
uint64_t ik2_penalty_fingerprint(const ik2_penalty_ctx_t *p);
void     ik2_penalty_record_col(ik2_penalty_ctx_t *p, uint32_t col);
float    ik2_penalty_adjust_logit(const ik2_penalty_ctx_t *p, uint32_t col, float raw_logit);
void     ik2_penalty_apply_inplace(const ik2_penalty_ctx_t *p, float *logits_rw, uint32_t vocab_size);

#ifdef __cplusplus
}
#endif

#endif /* INKLING2_ENGINE_H */
