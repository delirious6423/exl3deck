/*
 * inkling2_vision.h — P3 On-Demand NVFP4 ViT Image Encoder (dense-00002.safetensors)
 *
 * Zero external dependencies (pure C11 + raw gfx1033 PM4 dispatches).
 * Features:
 *   - Loads `dense-00002.safetensors` ONLY on demand (`--vision 1` / `--mmproj` / `image_url`)
 *     so text-only inference pays 0 B GPU RAM!
 *   - Reuses `nvfp4_gemm_tiled_m` (M>=16) & `nvfp4_gemm_m` (M<16) across all 140 NVFP4 linears.
 *   - Enforces Learning S6 TDR guard via sub-IB layer slicing (<= 6 ViT layers per PM4 submit).
 *   - Built-in zero-dep image decoder: PPM (P6/P3), 24/32-bit BMP, uncompressed PNG,
 *     and `data:image/...;base64,...` URIs + bilinear resize to multiples of 40 px.
 */

#ifndef INKLING2_VISION_H
#define INKLING2_VISION_H

#include "amdgpu_pm4.h"
#include "inkling2_forward.h"
#include "safetensors_loader.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_VIT_LAYERS            23u
#define IK2_VIT_HIDDEN            1024u
#define IK2_VIT_HEADS             16u
#define IK2_VIT_MLP_DIM           4096u
#define IK2_VIT_PATCH_SIZE        20u
#define IK2_VIT_MERGE_SIZE        2u
#define IK2_VIT_POSEMB_GRID       32u
#define IK2_VIT_PROJ_DIM          4096u
#define IK2_VIT_TEXT_DIM          2304u
#define IK2_VIT_MAX_LAYERS_PER_IB 6u  /* S6 TDR guard: <= 6 ViT layers per PM4 submit */
#define IK2_IMAGE_PLACEHOLDER_ID  200054u

typedef struct {
    ik2_nvfp4_lin_t q_proj;
    ik2_nvfp4_lin_t k_proj;
    ik2_nvfp4_lin_t v_proj;
    ik2_nvfp4_lin_t out_proj;
    ik2_nvfp4_lin_t c_fc;
    ik2_nvfp4_lin_t c_proj;

    uint64_t ln1_w_va, ln1_b_va;
    uint64_t ln2_w_va, ln2_b_va;
    uint64_t ls1_gamma_va, ls2_gamma_va;
    uint64_t q_bias_va, k_bias_va, v_bias_va, out_bias_va;
    uint64_t c_fc_bias_va, c_proj_bias_va;
} ik2_vit_layer_t;

typedef struct {
    bool            loaded;
    bool            mock_mode;
    st_file_t       st;
    bool            st_open_ok;
    gfx_bo_t        weights_bo;      /* Single ~185 MiB GTT slab for all 140 NVFP4 + BF16 tensors */
    size_t          weights_used;

    /* CPU-accessible BF16 embedding tables (mmap'd inside st, 0 extra GTT) */
    const uint16_t *patch_emb_bf16;  /* [1024, 1200] */
    const uint16_t *cls_emb_bf16;    /* [1024] */
    const uint16_t *cls_pos_bf16;    /* [1024] */
    const uint16_t *pos_emb_bf16;    /* [1024, 1024] (32x32 grid) */

    /* GPU-resident backbone & projector tensors */
    uint64_t        ln_pre_w_va;
    uint64_t        ln_pre_b_va;
    ik2_vit_layer_t layers[IK2_VIT_LAYERS];
    ik2_nvfp4_lin_t proj_in;         /* [4096, 4096] */
    ik2_nvfp4_lin_t proj_out;        /* [2304, 4096] */
} ik2_vision_ctx_t;

typedef struct {
    uint8_t *rgb;     /* packed RGB888 [height, width, 3] */
    uint32_t width;
    uint32_t height;
} ik2_rgb_image_t;

/* Decode an image from memory bytes (PPM P6/P3, 24/32-bit BMP, uncompressed PNG) */
int  ik2_image_decode_bytes(const uint8_t *data, size_t len, ik2_rgb_image_t *out);

/* Decode an image from file path or `data:image/...;base64,...` URI */
int  ik2_image_load_source(const char *path_or_uri, ik2_rgb_image_t *out);

/* Bilinear resize RGB888 image to exact target (out_w, out_h) */
int  ik2_image_resize_rgb(const ik2_rgb_image_t *src, uint32_t out_w, uint32_t out_h,
                          ik2_rgb_image_t *dst);

void ik2_image_free(ik2_rgb_image_t *img);

/* On-demand load/free of `dense-00002.safetensors` (`mmproj_path == NULL` uses `<model_dir>/dense-00002.safetensors`) */
int  ik2_vision_load(ik2_vision_ctx_t *v, gfx_device_t *dev,
                     const char *model_dir, const char *mmproj_path);
void ik2_vision_free(ik2_vision_ctx_t *v);

/*
 * Encode an RGB image through the full 23-layer NVFP4 ViT + 2x2 spatial merger +
 * proj_in/proj_out into [n_vis_tokens, 2304] FP32 embeddings (caller frees *emb_out).
 * Automatically slices 23 ViT layers into <= 6 layers per PM4 submit (S6 TDR guard!).
 */
int  ik2_vision_encode_rgb(const ik2_vision_ctx_t *v, gfx_device_t *dev,
                           const ik2_kernels_t *kernels,
                           const ik2_rgb_image_t *img,
                           uint32_t max_side_px,
                           float **emb_out, uint32_t *n_vis_tokens_out,
                           double *elapsed_ms_out, uint32_t *num_submits_out);

#ifdef __cplusplus
}
#endif

#endif /* INKLING2_VISION_H */
