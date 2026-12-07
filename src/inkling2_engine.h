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

/* Compute exact 12 GB unified memory budget for a given context length & options */
ik2_mem_plan_t ik2_plan_memory(uint32_t max_ctx, bool use_dflash2, bool use_vision);

/* Generate the exact 256-entry standard normal quantile LUT (matches ref_milestone3.py) */
void ik2_build_gauss_lut_256(float out_lut[IK2_GAUSS_LUT_SIZE]);

/* Top-p / temperature / greedy token sampler */
uint32_t ik2_sample_token(const float *logits, uint32_t vocab_size,
                          float temperature, float top_p, uint64_t *rng_state);

#ifdef __cplusplus
}
#endif

#endif /* INKLING2_ENGINE_H */
