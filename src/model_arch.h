/*
 * model_arch.h — Runtime Multi-Model Architecture Descriptor (P3)
 *
 * Replaces Inkling-2-only compile-time assumptions with a runtime descriptor
 * loaded from config.json + processor_config.json + quantization_config.json +
 * safetensors __metadata__, supporting:
 *   - grant-ai/Inkling-2-Mini-EXL3 (24/48 looped MoE, mcg codebook, NVFP4 ViT)
 *   - Qwen4-35B-A3B-EXL3-v2 + BF16 SSD Engram (mul1 codebook, QSA, MTP, .tiktoken)
 *   - Mainline turboderp EXL3 checkpoints (auto-detected mul1 vs mcg)
 */

#ifndef MODEL_ARCH_H
#define MODEL_ARCH_H

#include "safetensors_loader.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_EXL3_MCG_DEFAULT_MULT  0xCBAC1FEDu
#define IK2_EXL3_MUL1_DEFAULT_MULT 0x83DCD12Du

typedef enum {
    IK2_ARCH_INKLING2_LOOP = 0,
    IK2_ARCH_QWEN4_MOE     = 1,
    IK2_ARCH_GENERIC_EXL3  = 2
} ik2_arch_family_t;

typedef enum {
    IK2_CODEBOOK_MCG  = 0,
    IK2_CODEBOOK_MUL1 = 1
} ik2_codebook_t;

typedef struct {
    ik2_arch_family_t family;
    char              model_type[64];
    char              quant_method[32];
    char              tensor_prefix[64];     /* "model.llm." or "model." */

    ik2_codebook_t    codebook;              /* MCG (0xCBAC1FED) or MUL1 (0x83DCD12D) */
    uint32_t          mcg_mult;
    uint32_t          mul1_mult;
    float             bits_per_weight;

    /* Core text transformer geometry */
    uint32_t          hidden_size;
    uint32_t          num_hidden_layers;
    uint32_t          num_virtual_layers;
    uint32_t          vocab_size;
    uint32_t          unpadded_vocab_size;
    uint32_t          num_attention_heads;
    uint32_t          num_key_value_heads;
    uint32_t          head_dim;
    uint32_t          intermediate_size;
    uint32_t          n_routed_experts;
    uint32_t          num_experts_per_tok;
    uint32_t          n_shared_experts;
    uint32_t          sliding_window_size;
    uint32_t          sconv_kernel_size;
    uint32_t          loop_core_start;
    uint32_t          loop_core_end;
    uint32_t          loop_num_passes;
    uint32_t          loop_gate_rank;
    uint32_t          eos_token_id;
    float             final_logit_softcap;
    float             rms_norm_eps;
    float             route_scale;

    /* Qwen4-35B-A3B EXL3 v2 extensions: QSA Sparse Attention, MTP, SSD Engram */
    bool              has_qsa;
    uint32_t          qsa_topk;
    uint32_t          qsa_block_size;
    uint32_t          num_nextn_predict_layers; /* MTP layers (>0 when present) */
    bool              has_engram;
    uint32_t          engram_vocab_size;
    uint32_t          engram_dim;

    /* Vision tower config (Inkling2Vision / ViT) */
    bool              has_vision;
    uint32_t          vis_hidden_size;
    uint32_t          vis_num_layers;
    uint32_t          vis_num_heads;
    uint32_t          vis_mlp_dim;
    uint32_t          vis_patch_size;
    uint32_t          vis_merge_size;
    uint32_t          vis_posemb_grid;
    uint32_t          vis_proj_hidden_dim;
    float             vis_ln_eps;
    uint32_t          image_token_id;

    /* Optional .tiktoken tokenizer path auto-discovered in model_dir */
    bool              has_tiktoken;
    char              tiktoken_path[512];
} ik2_model_arch_t;

/* Initialize descriptor with exact Inkling-2-Mini-EXL3 defaults */
void ik2_model_arch_init_inkling2_default(ik2_model_arch_t *a);

/* Parse config.json / processor_config.json / tiktoken discovery in model_dir */
int  ik2_model_arch_load_dir(ik2_model_arch_t *a, const char *model_dir);

/* Parse an in-memory config.json string (useful for unit tests & synthetic checkpoints) */
int  ik2_model_arch_parse_config_json(ik2_model_arch_t *a, const char *json, size_t len);

/* Refine architecture/codebook/MTP/prefix flags from an opened safetensors shard */
void ik2_model_arch_probe_shard(ik2_model_arch_t *a, const st_file_t *st);

/* Format a concise one-line diagnostic summary */
void ik2_model_arch_summary(const ik2_model_arch_t *a, char *buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* MODEL_ARCH_H */
