/*
 * model_arch.c — Zero-Dependency Runtime Multi-Model Config & Metadata Parser (P3)
 */

#define _POSIX_C_SOURCE 200809L
#include "model_arch.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

void ik2_model_arch_init_inkling2_default(ik2_model_arch_t *a) {
    if (!a) return;
    memset(a, 0, sizeof(*a));
    a->family                 = IK2_ARCH_INKLING2_LOOP;
    snprintf(a->model_type, sizeof(a->model_type), "inkling2_loop");
    snprintf(a->quant_method, sizeof(a->quant_method), "exl3");
    snprintf(a->tensor_prefix, sizeof(a->tensor_prefix), "model.llm.");

    a->codebook               = IK2_CODEBOOK_MCG;
    a->mcg_mult               = IK2_EXL3_MCG_DEFAULT_MULT;
    a->mul1_mult              = IK2_EXL3_MUL1_DEFAULT_MULT;
    a->bits_per_weight        = 2.67f;

    a->hidden_size            = 2304u;
    a->num_hidden_layers      = 24u;
    a->num_virtual_layers     = 48u;
    a->vocab_size             = 201024u;
    a->unpadded_vocab_size    = 200058u;
    a->num_attention_heads    = 24u;
    a->num_key_value_heads    = 8u;
    a->head_dim               = 128u;
    a->intermediate_size      = 1152u;
    a->n_routed_experts       = 128u;
    a->num_experts_per_tok    = 8u;
    a->n_shared_experts       = 0u;
    a->sliding_window_size    = 1024u;
    a->sconv_kernel_size      = 4u;
    a->loop_core_start        = 6u;
    a->loop_core_end          = 18u;
    a->loop_num_passes        = 3u;
    a->loop_gate_rank         = 64u;
    a->eos_token_id           = 200006u;
    a->final_logit_softcap    = 30.0f;
    a->rms_norm_eps           = 1e-6f;
    a->route_scale            = 8.0f;

    a->has_qsa                = false;
    a->qsa_topk               = 0u;
    a->qsa_block_size         = 64u;
    a->num_nextn_predict_layers = 0u;
    a->has_engram             = false;
    a->engram_vocab_size      = 0u;
    a->engram_dim             = 0u;

    a->has_vision             = false;
    a->vis_hidden_size        = 1024u;
    a->vis_num_layers         = 23u;
    a->vis_num_heads          = 16u;
    a->vis_mlp_dim            = 4096u;
    a->vis_patch_size         = 20u;
    a->vis_merge_size         = 2u;
    a->vis_posemb_grid        = 32u;
    a->vis_proj_hidden_dim    = 4096u;
    a->vis_ln_eps             = 1e-5f;
    a->image_token_id         = 200054u;
}

/* Lightweight scoped JSON helpers (zero external deps) */
static const char *skip_ws_n(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *skip_val_n(const char *p, const char *end) {
    p = skip_ws_n(p, end);
    if (p >= end) return end;
    if (*p == '"') {
        p++;
        while (p < end) {
            if (*p == '\\' && p + 1 < end) { p += 2; continue; }
            if (*p == '"') return p + 1;
            p++;
        }
        return end;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (p < end) {
            if (*p == '"') { p = skip_val_n(p, end); continue; }
            if (*p == open) depth++;
            else if (*p == close) { depth--; p++; if (depth == 0) return p; continue; }
            p++;
        }
        return end;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static bool json_find_key(const char *obj, const char *end, const char *key,
                          const char **val_begin, const char **val_end) {
    const char *p = skip_ws_n(obj, end);
    if (p >= end || *p != '{') return false;
    p++;
    size_t klen = strlen(key);
    while (p < end) {
        p = skip_ws_n(p, end);
        if (p >= end || *p == '}') return false;
        if (*p != '"') return false;
        const char *ks = p + 1;
        const char *ke = skip_val_n(p, end);
        if (ke <= ks) return false;
        size_t len = (size_t)((ke - 1) - ks);
        p = skip_ws_n(ke, end);
        if (p >= end || *p != ':') return false;
        p = skip_ws_n(p + 1, end);
        const char *ve = skip_val_n(p, end);
        if (len == klen && memcmp(ks, key, klen) == 0) {
            *val_begin = p;
            *val_end   = ve;
            return true;
        }
        p = skip_ws_n(ve, end);
        if (p < end && *p == ',') p++;
    }
    return false;
}

static bool json_get_u32(const char *obj, const char *end, const char *key, uint32_t *out) {
    const char *vs, *ve;
    if (!json_find_key(obj, end, key, &vs, &ve) || vs >= ve) return false;
    if (!isdigit((unsigned char)*vs)) return false;
    char buf[40];
    size_t n = (size_t)(ve - vs);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1u;
    memcpy(buf, vs, n);
    buf[n] = '\0';
    char *ep = NULL;
    unsigned long v = strtoul(buf, &ep, 10);
    if (ep == buf) return false;
    *out = (uint32_t)v;
    return true;
}

static bool json_get_f32(const char *obj, const char *end, const char *key, float *out) {
    const char *vs, *ve;
    if (!json_find_key(obj, end, key, &vs, &ve) || vs >= ve) return false;
    if (*vs != '-' && *vs != '+' && !isdigit((unsigned char)*vs)) return false;
    char buf[64];
    size_t n = (size_t)(ve - vs);
    if (n >= sizeof(buf)) n = sizeof(buf) - 1u;
    memcpy(buf, vs, n);
    buf[n] = '\0';
    char *ep = NULL;
    float v = strtof(buf, &ep);
    if (ep == buf || !isfinite(v)) return false;
    *out = v;
    return true;
}

static bool json_get_bool(const char *obj, const char *end, const char *key, bool *out) {
    const char *vs, *ve;
    if (!json_find_key(obj, end, key, &vs, &ve) || vs >= ve) return false;
    size_t n = (size_t)(ve - vs);
    if (n == 4u && memcmp(vs, "true", 4) == 0)  { *out = true;  return true; }
    if (n == 5u && memcmp(vs, "false", 5) == 0) { *out = false; return true; }
    return false;
}

static bool json_get_str(const char *obj, const char *end, const char *key, char *dst, size_t cap) {
    const char *vs, *ve;
    if (!json_find_key(obj, end, key, &vs, &ve) || vs + 2 > ve || *vs != '"') return false;
    size_t n = (size_t)((ve - 1) - (vs + 1));
    if (n >= cap) n = cap - 1u;
    memcpy(dst, vs + 1, n);
    dst[n] = '\0';
    return true;
}

int ik2_model_arch_parse_config_json(ik2_model_arch_t *a, const char *json, size_t len) {
    if (!a || !json || len == 0u) return -EINVAL;
    const char *root = json;
    const char *end  = json + len;

    char mt[64] = {0};
    if (json_get_str(root, end, "model_type", mt, sizeof(mt))) {
        snprintf(a->model_type, sizeof(a->model_type), "%s", mt);
        if (strstr(mt, "qwen4") != NULL || strstr(mt, "qwen3_moe") != NULL || strstr(mt, "qwen3_next") != NULL) {
            a->family = IK2_ARCH_QWEN4_MOE;
            snprintf(a->tensor_prefix, sizeof(a->tensor_prefix), "model.");
            a->loop_num_passes = 1u;
            a->loop_core_start = 0u;
            a->loop_core_end   = 0u;
            a->sconv_kernel_size = 0u;
            a->final_logit_softcap = 0.0f;
        } else if (strstr(mt, "inkling2") != NULL) {
            a->family = IK2_ARCH_INKLING2_LOOP;
            snprintf(a->tensor_prefix, sizeof(a->tensor_prefix), "model.llm.");
        } else {
            a->family = IK2_ARCH_GENERIC_EXL3;
            snprintf(a->tensor_prefix, sizeof(a->tensor_prefix), "model.");
            a->loop_num_passes = 1u;
            a->loop_core_start = 0u;
            a->loop_core_end   = 0u;
        }
    }

    (void)json_get_u32(root, end, "eos_token_id", &a->eos_token_id);

    /* Text config may be nested under "text_config" (Inkling-2) or flat at root (Qwen4/Llama) */
    const char *tc_s = root, *tc_e = end;
    const char *sub_s = NULL, *sub_e = NULL;
    if (json_find_key(root, end, "text_config", &sub_s, &sub_e) && sub_s < sub_e && *sub_s == '{') {
        tc_s = sub_s;
        tc_e = sub_e;
    }

    (void)json_get_u32(tc_s, tc_e, "hidden_size",          &a->hidden_size);
    (void)json_get_u32(tc_s, tc_e, "num_hidden_layers",    &a->num_hidden_layers);
    (void)json_get_u32(tc_s, tc_e, "vocab_size",           &a->vocab_size);
    (void)json_get_u32(tc_s, tc_e, "unpadded_vocab_size",  &a->unpadded_vocab_size);
    (void)json_get_u32(tc_s, tc_e, "num_attention_heads",  &a->num_attention_heads);
    (void)json_get_u32(tc_s, tc_e, "num_key_value_heads",  &a->num_key_value_heads);
    (void)json_get_u32(tc_s, tc_e, "head_dim",             &a->head_dim);
    (void)json_get_u32(tc_s, tc_e, "intermediate_size",    &a->intermediate_size);
    (void)json_get_u32(tc_s, tc_e, "moe_intermediate_size",&a->intermediate_size);
    (void)json_get_u32(tc_s, tc_e, "n_routed_experts",     &a->n_routed_experts);
    (void)json_get_u32(tc_s, tc_e, "num_experts",          &a->n_routed_experts);
    (void)json_get_u32(tc_s, tc_e, "num_experts_per_tok",  &a->num_experts_per_tok);
    (void)json_get_u32(tc_s, tc_e, "n_shared_experts",     &a->n_shared_experts);
    (void)json_get_u32(tc_s, tc_e, "sliding_window_size",  &a->sliding_window_size);
    (void)json_get_u32(tc_s, tc_e, "sliding_window",       &a->sliding_window_size);
    (void)json_get_u32(tc_s, tc_e, "sconv_kernel_size",    &a->sconv_kernel_size);
    (void)json_get_f32(tc_s, tc_e, "final_logit_softcapping", &a->final_logit_softcap);
    (void)json_get_f32(tc_s, tc_e, "rms_norm_eps",         &a->rms_norm_eps);
    (void)json_get_f32(tc_s, tc_e, "route_scale",          &a->route_scale);

    /* Qwen4 / QSA / MTP / Engram fields */
    (void)json_get_u32(tc_s, tc_e, "num_nextn_predict_layers", &a->num_nextn_predict_layers);
    if (json_get_u32(tc_s, tc_e, "qsa_topk", &a->qsa_topk) && a->qsa_topk > 0u) {
        a->has_qsa = true;
    }
    if (json_get_u32(tc_s, tc_e, "sparse_topk", &a->qsa_topk) && a->qsa_topk > 0u) {
        a->has_qsa = true;
    }
    (void)json_get_u32(tc_s, tc_e, "qsa_block_size", &a->qsa_block_size);
    if (json_get_u32(tc_s, tc_e, "ngram_vocab_size", &a->engram_vocab_size) && a->engram_vocab_size > 0u) {
        a->has_engram = true;
    }
    if (json_get_u32(tc_s, tc_e, "engram_vocab_size", &a->engram_vocab_size) && a->engram_vocab_size > 0u) {
        a->has_engram = true;
    }
    (void)json_get_u32(tc_s, tc_e, "engram_dim", &a->engram_dim);
    if (a->has_engram && a->engram_dim == 0u) a->engram_dim = a->hidden_size;
    if (a->head_dim == 0u && a->num_attention_heads > 0u) {
        a->head_dim = a->hidden_size / a->num_attention_heads;
    }

    /* Loop config (Inkling-2) */
    const char *lc_s = NULL, *lc_e = NULL;
    if (json_find_key(tc_s, tc_e, "loop_config", &lc_s, &lc_e) && lc_s < lc_e && *lc_s == '{') {
        (void)json_get_u32(lc_s, lc_e, "core_start", &a->loop_core_start);
        (void)json_get_u32(lc_s, lc_e, "core_end",   &a->loop_core_end);
        (void)json_get_u32(lc_s, lc_e, "num_passes", &a->loop_num_passes);
        (void)json_get_u32(lc_s, lc_e, "gate_rank",  &a->loop_gate_rank);
    }
    if (a->loop_num_passes > 1u && a->loop_core_end > a->loop_core_start) {
        uint32_t core = a->loop_core_end - a->loop_core_start;
        a->num_virtual_layers = a->num_hidden_layers + core * (a->loop_num_passes - 1u);
    } else {
        a->num_virtual_layers = a->num_hidden_layers;
    }

    /* Vision config */
    const char *vc_s = NULL, *vc_e = NULL;
    if (json_find_key(root, end, "vision_config", &vc_s, &vc_e) && vc_s < vc_e && *vc_s == '{') {
        a->has_vision = true;
        (void)json_get_u32(vc_s, vc_e, "hidden_size",           &a->vis_hidden_size);
        (void)json_get_u32(vc_s, vc_e, "num_hidden_layers",     &a->vis_num_layers);
        (void)json_get_u32(vc_s, vc_e, "num_attention_heads",   &a->vis_num_heads);
        (void)json_get_u32(vc_s, vc_e, "native_patch_size",     &a->vis_patch_size);
        (void)json_get_u32(vc_s, vc_e, "adapter_merge_size",    &a->vis_merge_size);
        (void)json_get_u32(vc_s, vc_e, "posemb_grid_size",      &a->vis_posemb_grid);
        (void)json_get_u32(vc_s, vc_e, "projection_hidden_dim", &a->vis_proj_hidden_dim);
        (void)json_get_f32(vc_s, vc_e, "layer_norm_eps",        &a->vis_ln_eps);
        float mlp_ratio = 4.0f;
        if (json_get_f32(vc_s, vc_e, "mlp_ratio", &mlp_ratio) && mlp_ratio > 0.0f) {
            a->vis_mlp_dim = (uint32_t)(mlp_ratio * (float)a->vis_hidden_size + 0.5f);
        }
    }

    /* Quantization config */
    const char *qc_s = NULL, *qc_e = NULL;
    if (json_find_key(root, end, "quantization_config", &qc_s, &qc_e) && qc_s < qc_e && *qc_s == '{') {
        (void)json_get_str(qc_s, qc_e, "quant_method", a->quant_method, sizeof(a->quant_method));
        (void)json_get_f32(qc_s, qc_e, "bits_per_weight", &a->bits_per_weight);
        (void)json_get_f32(qc_s, qc_e, "bits",            &a->bits_per_weight);
        char cb[32] = {0};
        if (json_get_str(qc_s, qc_e, "codebook", cb, sizeof(cb))) {
            if (strcmp(cb, "mul1") == 0) a->codebook = IK2_CODEBOOK_MUL1;
            else if (strcmp(cb, "mcg") == 0) a->codebook = IK2_CODEBOOK_MCG;
        }
        bool use_mul1 = false;
        if (json_get_bool(qc_s, qc_e, "mul1_multiplier", &use_mul1) && use_mul1) {
            a->codebook = IK2_CODEBOOK_MUL1;
        }
    }
    return 0;
}

static bool file_exists_regular(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 && S_ISREG(sb.st_mode);
}

int ik2_model_arch_load_dir(ik2_model_arch_t *a, const char *model_dir) {
    if (!a) return -EINVAL;
    ik2_model_arch_init_inkling2_default(a);
    if (!model_dir || !model_dir[0]) return 0;

    char path[640];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);
    FILE *fp = fopen(path, "rb");
    if (fp) {
        if (fseek(fp, 0, SEEK_END) == 0) {
            long sz = ftell(fp);
            if (sz > 0 && sz < (4l * 1024l * 1024l)) {
                rewind(fp);
                char *buf = (char *)malloc((size_t)sz + 1u);
                if (buf) {
                    size_t n = fread(buf, 1, (size_t)sz, fp);
                    buf[n] = '\0';
                    (void)ik2_model_arch_parse_config_json(a, buf, n);
                    free(buf);
                }
            }
        }
        fclose(fp);
    }

    /* Check quantization_config.json prefix (only read first 4 KiB; file can be 9 MiB) */
    snprintf(path, sizeof(path), "%s/quantization_config.json", model_dir);
    fp = fopen(path, "rb");
    if (fp) {
        char head[4096];
        size_t n = fread(head, 1, sizeof(head) - 1u, fp);
        head[n] = '\0';
        fclose(fp);
        if (strstr(head, "\"mul1\"") != NULL || strstr(head, "\"mul1_multiplier\": true") != NULL) {
            a->codebook = IK2_CODEBOOK_MUL1;
        }
    }

    /* Auto-discover bundled .tiktoken vocabulary file */
    const char *tk_cands[3] = {
        "%s/tiktoken/tokenizer.model",
        "%s/tokenizer.tiktoken",
        "%s/qwen.tiktoken"
    };
    for (int i = 0; i < 3; ++i) {
        snprintf(path, sizeof(path), tk_cands[i], model_dir);
        if (file_exists_regular(path)) {
            a->has_tiktoken = true;
            snprintf(a->tiktoken_path, sizeof(a->tiktoken_path), "%.511s", path);
            break;
        }
    }
    return 0;
}

void ik2_model_arch_probe_shard(ik2_model_arch_t *a, const st_file_t *st) {
    if (!a || !st) return;

    /* Check safetensors __metadata__ for EXL3 codebook / format markers */
    const char *cb = st_meta_find(st, "codebook");
    if (!cb) cb = st_meta_find(st, "exl3_codebook");
    if (cb) {
        if (strcmp(cb, "mul1") == 0) a->codebook = IK2_CODEBOOK_MUL1;
        else if (strcmp(cb, "mcg") == 0) a->codebook = IK2_CODEBOOK_MCG;
    }
    const char *qm = st_meta_find(st, "quant_method");
    if (qm && qm[0]) {
        snprintf(a->quant_method, sizeof(a->quant_method), "%s", qm);
    }

    /* Scan tensor names for .mul1 / .mcg marker tensors, MTP heads, and prefix */
    for (size_t i = 0u; i < st->num_tensors; ++i) {
        const st_tensor_t *t = &st->tensors[i];
        size_t l = t->name_len;
        if (l >= 5u && memcmp(t->name + l - 5u, ".mul1", 5) == 0) {
            a->codebook = IK2_CODEBOOK_MUL1;
            if (st_tensor_nbytes(t) >= 4u) {
                uint32_t m = 0u;
                memcpy(&m, st_tensor_data(st, t), 4u);
                if (m != 0u) a->mul1_mult = m;
            }
        } else if (l >= 4u && memcmp(t->name + l - 4u, ".mcg", 4) == 0) {
            if (st_tensor_nbytes(t) >= 4u) {
                uint32_t m = 0u;
                memcpy(&m, st_tensor_data(st, t), 4u);
                if (m != 0u) a->mcg_mult = m;
            }
        }
        if (strncmp(t->name, "model.layers.", 13) == 0 &&
            strcmp(a->tensor_prefix, "model.llm.") == 0 &&
            a->family != IK2_ARCH_INKLING2_LOOP) {
            snprintf(a->tensor_prefix, sizeof(a->tensor_prefix), "model.");
        }
        if (strncmp(t->name, "mtp.", 4) == 0 || strncmp(t->name, "model.mtp.", 10) == 0) {
            if (a->num_nextn_predict_layers == 0u) a->num_nextn_predict_layers = 1u;
        }
    }
}

void ik2_model_arch_summary(const ik2_model_arch_t *a, char *buf, size_t cap) {
    if (!a || !buf || cap == 0u) return;
    snprintf(buf, cap,
             "type=%s quant=%s(%s) L=%u/%u D=%u H=%u/%u E=%u(top%u) V=%u bpw=%.2f%s%s%s%s",
             a->model_type,
             a->quant_method,
             (a->codebook == IK2_CODEBOOK_MUL1) ? "mul1" : "mcg",
             a->num_hidden_layers, a->num_virtual_layers,
             a->hidden_size,
             a->num_attention_heads, a->num_key_value_heads,
             a->n_routed_experts, a->num_experts_per_tok,
             a->vocab_size,
             a->bits_per_weight,
             a->has_qsa ? " +QSA" : "",
             a->num_nextn_predict_layers ? " +MTP" : "",
             a->has_engram ? " +Engram" : "",
             a->has_vision ? " +ViT" : "");
}
