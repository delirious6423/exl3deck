/*
 * checkpoint_loader.c — Sharded grant-ai/Inkling-2-Mini-EXL3 -> 12 GiB Slab GPU BO Loader
 */

#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#include "checkpoint_loader.h"

#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define IK2_SLAB_DEFAULT_BYTES (256ull * 1024ull * 1024ull)
#define IK2_TENSOR_ALIGN       256ull

static bool ends_with(const char *s, const char *suffix) {
    size_t ls = strlen(s), lf = strlen(suffix);
    return (ls >= lf) && (memcmp(s + ls - lf, suffix, lf) == 0);
}

static size_t align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* Sub-allocate a tensor inside large GPU slab BOs (keeps total BO count ~35 for 38K tensors) */
static int alloc_tensor_bo(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                           const uint8_t *src, size_t nbytes, size_t pad_bytes,
                           uint64_t *gpu_va_out) {
    if (nbytes > SIZE_MAX - pad_bytes - 4095u) return -EOVERFLOW;
    size_t total = nbytes + pad_bytes;
    size_t aligned = align_up(total, IK2_TENSOR_ALIGN);

    if (ckpt->mock_cpu_mode) {
        size_t page_aligned = align_up(total, 4096u);
        if (page_aligned > ckpt->budget_bytes ||
            ckpt->allocated_bytes > ckpt->budget_bytes - page_aligned) {
            fprintf(stderr, "[ckpt] 12 GiB budget exceeded (%zu + %zu > %zu)\n",
                    ckpt->allocated_bytes, page_aligned, ckpt->budget_bytes);
            return -ENOMEM;
        }
        *gpu_va_out = 0x100000000ull + (uint64_t)ckpt->allocated_bytes;
        ckpt->allocated_bytes += page_aligned;
        ckpt->used_bytes += total;
        return 0;
    }

    /* Check if current slab has space */
    gfx_bo_t *slab = (ckpt->num_bos > 0) ? &ckpt->gpu_bos[ckpt->num_bos - 1u] : NULL;
    if (!slab || ckpt->cur_slab_used + aligned > slab->size) {
        size_t slab_req = (aligned > IK2_SLAB_DEFAULT_BYTES)
                              ? align_up(aligned, 4096u)
                              : IK2_SLAB_DEFAULT_BYTES;
        /* Clamp slab size to remaining budget if smaller than default */
        if (ckpt->allocated_bytes >= ckpt->budget_bytes) {
            fprintf(stderr, "[ckpt] 12 GiB budget exceeded (%zu >= %zu)\n",
                    ckpt->allocated_bytes, ckpt->budget_bytes);
            return -ENOMEM;
        }
        size_t rem = ckpt->budget_bytes - ckpt->allocated_bytes;
        if (slab_req > rem) {
            if (align_up(aligned, 4096u) > rem) {
                fprintf(stderr, "[ckpt] 12 GiB budget exceeded (%zu + %zu > %zu)\n",
                        ckpt->allocated_bytes, aligned, ckpt->budget_bytes);
                return -ENOMEM;
            }
            slab_req = rem & ~(size_t)4095u;
        }

        if (ckpt->num_bos == ckpt->cap_bos) {
            size_t new_cap = ckpt->cap_bos ? ckpt->cap_bos * 2u : 64u;
            gfx_bo_t *grown = (gfx_bo_t *)realloc(ckpt->gpu_bos, new_cap * sizeof(gfx_bo_t));
            if (!grown) return -ENOMEM;
            ckpt->gpu_bos = grown;
            ckpt->cap_bos = new_cap;
        }

        slab = &ckpt->gpu_bos[ckpt->num_bos];
        int r = gfx_bo_alloc(dev, slab_req, false, slab);
        if (r != 0) return r;

        ckpt->allocated_bytes += slab->size;
        ckpt->num_bos++;
        ckpt->cur_slab_used = 0;
    }

    size_t off = ckpt->cur_slab_used;
    uint8_t *dst = (uint8_t *)slab->cpu_ptr + off;
    if (src && nbytes > 0) {
        memcpy(dst, src, nbytes);
    }
    if (pad_bytes > 0) {
        memset(dst + nbytes, 0, pad_bytes);
    }

    *gpu_va_out = slab->gpu_va + (uint64_t)off;
    ckpt->cur_slab_used += aligned;
    ckpt->used_bytes += total;
    return 0;
}

/* Allocate an exact-sized dense BO (avoids 256 MiB slab over-allocation & temp malloc peak) */
static int alloc_exact_dense_bo(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                size_t req_bytes, uint8_t **cpu_out, uint64_t *gpu_va_out) {
    size_t sz = align_up(req_bytes + 64u, 4096u); /* +64B guard page margin against trailing vector loads */
    if (ckpt->allocated_bytes >= ckpt->budget_bytes ||
        sz > ckpt->budget_bytes - ckpt->allocated_bytes) {
        return -ENOMEM;
    }
    if (ckpt->num_bos == ckpt->cap_bos) {
        size_t new_cap = ckpt->cap_bos ? ckpt->cap_bos * 2u : 64u;
        gfx_bo_t *grown = (gfx_bo_t *)realloc(ckpt->gpu_bos, new_cap * sizeof(gfx_bo_t));
        if (!grown) return -ENOMEM;
        ckpt->gpu_bos = grown;
        ckpt->cap_bos = new_cap;
    }
    gfx_bo_t *bo = &ckpt->gpu_bos[ckpt->num_bos];
    int r = gfx_bo_alloc(dev, sz, false, bo);
    if (r != 0) return r;
    ckpt->allocated_bytes += bo->size;
    ckpt->num_bos++;
    ckpt->cur_slab_used = bo->size; /* sealed exact BO; next alloc_tensor_bo opens fresh slab */
    ckpt->used_bytes += req_bytes;
    *cpu_out = (uint8_t *)bo->cpu_ptr;
    *gpu_va_out = bo->gpu_va;
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

typedef struct {
    const char *dir_path;
    char      **names;
    st_file_t  *tmp_shards;
    int        *ok_flags;
    size_t      n_open;
    size_t      next_idx;
} ckpt_open_job_t;

static void *ckpt_open_worker(void *arg) {
    ckpt_open_job_t *job = (ckpt_open_job_t *)arg;
    for (;;) {
        size_t idx = __atomic_fetch_add(&job->next_idx, 1u, __ATOMIC_RELAXED);
        if (idx >= job->n_open) break;
        char full[512];
        int n = snprintf(full, sizeof(full), "%s/%s", job->dir_path, job->names[idx]);
        if (n > 0 && (size_t)n < sizeof(full)) {
            if (st_open(&job->tmp_shards[idx], full) == 0) {
                job->ok_flags[idx] = 1;
            }
        }
    }
    return NULL;
}

static int open_shards_parallel_impl(ik2_checkpoint_t *ckpt, const char *dir_path,
                                     char **names, size_t count, size_t n_open) {
    st_file_t *tmp_shards = (st_file_t *)calloc(n_open, sizeof(st_file_t));
    int *ok_flags = (int *)calloc(n_open, sizeof(int));
    if (!tmp_shards || !ok_flags) {
        free(tmp_shards);
        free(ok_flags);
        for (size_t i = 0; i < count; ++i) free(names[i]);
        return -ENOMEM;
    }

    ckpt_open_job_t job = {
        .dir_path = dir_path,
        .names = names,
        .tmp_shards = tmp_shards,
        .ok_flags = ok_flags,
        .n_open = n_open,
        .next_idx = 0
    };

    size_t nw = (n_open < 4u) ? n_open : 4u;
    pthread_t th[4];
    size_t spawned = 0;
    for (size_t w = 1; w < nw; ++w) {
        if (pthread_create(&th[spawned], NULL, ckpt_open_worker, &job) == 0) {
            spawned++;
        }
    }
    ckpt_open_worker(&job);
    for (size_t w = 0; w < spawned; ++w) {
        pthread_join(th[w], NULL);
    }

    for (size_t i = 0; i < count; ++i) {
        if (i < n_open && ok_flags[i] && ckpt->num_shards < IK2_MAX_SHARDS) {
            ckpt->shards[ckpt->num_shards] = tmp_shards[i];
            snprintf(ckpt->shard_names[ckpt->num_shards],
                     sizeof(ckpt->shard_names[0]), "%s", names[i]);
            ckpt->num_shards++;
        }
        free(names[i]);
    }
    free(tmp_shards);
    free(ok_flags);
    return 0;
}

static int open_shards_in_dir(ik2_checkpoint_t *ckpt, const char *dir_path) {
    DIR *d = opendir(dir_path);
    if (!d) return -errno;

    char *names[IK2_MAX_SHARDS];
    size_t count = 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (!ends_with(ent->d_name, ".safetensors")) continue;
        /* Skip vision encoder shard (dense-00002.safetensors) for text-only 12 GiB budget */
        if (strcmp(ent->d_name, "dense-00002.safetensors") == 0) continue;
        if (count >= IK2_MAX_SHARDS) {
            fprintf(stderr, "[ckpt] warning: reached IK2_MAX_SHARDS (%d)\n", IK2_MAX_SHARDS);
            break;
        }
        names[count++] = strdup(ent->d_name);
    }
    closedir(d);

    if (count > 1) {
        qsort(names, count, sizeof(names[0]), cmp_str_ptr);
    }

    size_t n_open = (count < IK2_MAX_SHARDS) ? count : IK2_MAX_SHARDS;
    if (n_open >= 4u) {
        return open_shards_parallel_impl(ckpt, dir_path, names, count, n_open);
    }
    for (size_t i = 0; i < count; ++i) {
        if (i < n_open && ckpt->num_shards < IK2_MAX_SHARDS) {
            char full[512];
            int n = snprintf(full, sizeof(full), "%s/%s", dir_path, names[i]);
            if (n > 0 && (size_t)n < sizeof(full)) {
                if (st_open(&ckpt->shards[ckpt->num_shards], full) == 0) {
                    snprintf(ckpt->shard_names[ckpt->num_shards],
                             sizeof(ckpt->shard_names[0]), "%s", names[i]);
                    ckpt->num_shards++;
                }
            }
        }
        free(names[i]);
    }
    return 0;
}

const st_tensor_t *ik2_checkpoint_find(const ik2_checkpoint_t *ckpt,
                                       const char *tensor_name,
                                       const st_file_t **owner_shard_out) {
    if (!ckpt || !tensor_name) return NULL;
    size_t nlen = strlen(tensor_name);
    if (ckpt->dense_shard_idx >= 0 && (size_t)ckpt->dense_shard_idx < ckpt->num_shards) {
        const st_file_t *dsh = &ckpt->shards[ckpt->dense_shard_idx];
        const st_tensor_t *t = st_find_n(dsh, tensor_name, nlen);
        if (t) {
            if (owner_shard_out) *owner_shard_out = dsh;
            return t;
        }
    }
    for (size_t i = 0; i < ckpt->num_shards; ++i) {
        if ((int32_t)i == ckpt->dense_shard_idx) continue;
        const st_tensor_t *t = st_find_n(&ckpt->shards[i], tensor_name, nlen);
        if (t) {
            if (owner_shard_out) *owner_shard_out = &ckpt->shards[i];
            return t;
        }
    }
    return NULL;
}

static int find_shard_index(const ik2_checkpoint_t *ckpt, const st_file_t *shard) {
    for (size_t i = 0; i < ckpt->num_shards; ++i) {
        if (&ckpt->shards[i] == shard) return (int)i;
    }
    return -1;
}

static int bind_optional_tensor(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                const char *name, size_t pad_bytes,
                                uint64_t *va_out, const st_tensor_t **t_out) {
    const st_file_t *shard = NULL;
    const st_tensor_t *t = ik2_checkpoint_find(ckpt, name, &shard);
    if (t_out) *t_out = t;
    if (!t) return 0;

    if (!ckpt->mock_cpu_mode) {
        int si = find_shard_index(ckpt, shard);
        if (si >= 0 && ckpt->shard_is_userptr[si]) {
            uint64_t rel_off = (uint64_t)shard->data_base_offset + t->data_offset_begin;
            size_t t_bytes = st_tensor_nbytes(t);
            if (rel_off + t_bytes + pad_bytes <= ckpt->shard_userptr_bos[si].size) {
                *va_out = ckpt->shard_userptr_bos[si].gpu_va + rel_off;
                ckpt->used_bytes += t_bytes;
                return 0;
            }
            /* Tensor + pad_bytes crosses EOF page boundary: fall back to padded slab BO */
        }
    }

    return alloc_tensor_bo(ckpt, dev, st_tensor_data(shard, t),
                           st_tensor_nbytes(t), pad_bytes, va_out);
}

int ik2_checkpoint_load(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                        const char *model_dir, size_t budget_bytes,
                        bool mock_cpu_mode, ik2_runtime_t *rt_out) {
    return ik2_checkpoint_load_ex(ckpt, dev, model_dir, budget_bytes,
                                  mock_cpu_mode, false, rt_out);
}

int ik2_checkpoint_load_ex(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                           const char *model_dir, size_t budget_bytes,
                           bool mock_cpu_mode, bool use_userptr,
                           ik2_runtime_t *rt_out) {
    memset(ckpt, 0, sizeof(*ckpt));
    memset(rt_out, 0, sizeof(*rt_out));
    ckpt->dense_shard_idx = -1;
    for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
        ckpt->layer_expert_bo[l] = -1;
        ckpt->layer_shard_idx[l] = -1;
    }
    ckpt->budget_bytes = budget_bytes;
    ckpt->mock_cpu_mode = mock_cpu_mode;
    (void)ik2_model_arch_load_dir(&ckpt->arch, model_dir);
    rt_out->mcg_mult = ckpt->arch.mcg_mult ? ckpt->arch.mcg_mult : 0xCBAC1FEDu;

    int r = open_shards_in_dir(ckpt, model_dir);
    if (r != 0) return r;

    if (ckpt->num_shards == 0) {
        fprintf(stderr, "[ckpt] no .safetensors shards found in %s\n", model_dir);
        return -ENOENT;
    }

    for (size_t i = 0; i < ckpt->num_shards; ++i) {
        ik2_model_arch_probe_shard(&ckpt->arch, &ckpt->shards[i]);
        if (strcmp(ckpt->shard_names[i], "dense-00001.safetensors") == 0) {
            ckpt->dense_shard_idx = (int32_t)i;
        }
    }
    if (ckpt->dense_shard_idx < 0) {
        for (size_t i = 0; i < ckpt->num_shards; ++i) {
            if (st_find(&ckpt->shards[i], "model.llm.embed.trellis") ||
                st_find(&ckpt->shards[i], "model.embed_tokens.weight") ||
                st_find(&ckpt->shards[i], "lm_head.weight")) {
                ckpt->dense_shard_idx = (int32_t)i;
                break;
            }
        }
    }
    if (ckpt->arch.mcg_mult != 0u) {
        rt_out->mcg_mult = ckpt->arch.mcg_mult;
    }

    /* Probe optional MTP (Multi-Token Prediction) draft head layers (Qwen4/DeepSeek-style) */
    ckpt->num_mtp_heads = 0u;
    for (uint32_t ml = 0u; ml < IK2_MAX_MTP_LAYERS; ++ml) {
        char p1[160], p2[160], p3[160], p4[160];
        const st_file_t *sh = NULL;
        const st_tensor_t *eh = NULL;
        snprintf(p1, sizeof(p1), "mtp.layers.%u.eh_proj.weight", ml);
        eh = ik2_checkpoint_find(ckpt, p1, &sh);
        if (!eh) {
            snprintf(p1, sizeof(p1), "model.mtp.layers.%u.eh_proj.weight", ml);
            eh = ik2_checkpoint_find(ckpt, p1, &sh);
        }
        if (!eh) {
            snprintf(p1, sizeof(p1), "mtp.layers.%u.eh_proj.trellis", ml);
            eh = ik2_checkpoint_find(ckpt, p1, &sh);
        }
        if (eh && sh) {
            ik2_mtp_head_src_t *mh = &ckpt->mtp_heads[ckpt->num_mtp_heads++];
            mh->shard     = sh;
            mh->eh_proj   = eh;
            mh->layer_idx = ml;
            mh->present   = true;
            snprintf(p2, sizeof(p2), "mtp.layers.%u.enorm.weight", ml);
            mh->enorm = ik2_checkpoint_find(ckpt, p2, NULL);
            snprintf(p3, sizeof(p3), "mtp.layers.%u.hnorm.weight", ml);
            mh->hnorm = ik2_checkpoint_find(ckpt, p3, NULL);
            snprintf(p4, sizeof(p4), "mtp.layers.%u.shared_head.norm.weight", ml);
            mh->shared_head_norm = ik2_checkpoint_find(ckpt, p4, NULL);
        }
    }
    if (ckpt->num_mtp_heads > ckpt->arch.num_nextn_predict_layers) {
        ckpt->arch.num_nextn_predict_layers = ckpt->num_mtp_heads;
    }

    /* Optional zero-copy USERPTR import (enable with --userptr 1; default uses
     * GTT dense slabs + 32 MiB Top-8 staging to avoid per-CS hmm_range_fault over 7.5 GiB). */
    if (!mock_cpu_mode && dev != NULL && use_userptr) {
        size_t uptr_ok = 0;
        for (size_t i = 0; i < ckpt->num_shards; ++i) {
            if (ckpt->shards[i].mapped && ckpt->shards[i].file_size > 0) {
                if (gfx_bo_import_userptr(dev, ckpt->shards[i].mapped,
                                          ckpt->shards[i].file_size,
                                          &ckpt->shard_userptr_bos[i]) == 0) {
                    ckpt->shard_is_userptr[i] = true;
                    uptr_ok++;
                }
            }
        }
        ckpt->using_userptr = (uptr_ok == ckpt->num_shards);
    }

    const st_tensor_t *t = NULL;

    /* 1. Embedding (EXL3 K=4) + optional embed_norm */
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.embed.trellis", 8, &rt_out->embed_trellis_va, &t)) != 0) goto fail;
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.embed.suh", 0, &rt_out->embed_suh_va, NULL)) != 0) goto fail;
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.embed.svh", 0, &rt_out->embed_svh_va, NULL)) != 0) goto fail;
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.embed_norm.weight", 0, &rt_out->embed_norm_va, NULL)) != 0) goto fail;

    /* 2. Final norm + Unembed (LM Head Block-FP8) */
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.norm.weight", 0, &rt_out->final_norm_va, NULL)) != 0) goto fail;
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.unembed.weight", 0, &rt_out->lm_head_fp8_va, &t)) != 0) goto fail;
    if (t && t->ndim >= 1) rt_out->vocab_size = (uint32_t)t->shape[0];
    if ((r = bind_optional_tensor(ckpt, dev, "model.llm.unembed.weight_scale_inv", 0, &rt_out->lm_head_scale_va, NULL)) != 0) goto fail;

    /* 3. Per-layer dense attention, norms, router, and 128 EXL3 experts */
    for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
        ik2_layer_weights_t *lw = &rt_out->phys_layers[l];
        lw->is_full_attn = ((l % 6u) == 5u);
        lw->k_bits_gate_up = (l >= 7u && l <= 17u) ? 3u : 2u;
        lw->k_bits_down = 3u;
        lw->sink_logit_bits = 0u; /* 0.0f */

        char name[192];

        /* Dense Block-FP8 Q/K/V/gate_attn/O */
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wq_du.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wq_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wq_du.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wq_scale_va, NULL)) != 0) goto fail;

        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wk_dv.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wk_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wk_dv.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wk_scale_va, NULL)) != 0) goto fail;

        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wv_dv.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wv_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wv_dv.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wv_scale_va, NULL)) != 0) goto fail;

        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wr_du.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wr_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wr_du.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->wr_scale_va, NULL)) != 0) goto fail;

        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.gate_attn.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->gate_attn_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.gate_attn.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->gate_attn_scale_va, NULL)) != 0) goto fail;

        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wo_ud.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->dense_o_fp8_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.wo_ud.weight_scale_inv", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->dense_o_scale_va, NULL)) != 0) goto fail;

        /* Attention modifiers (rel_logits_proj, attn_sink_proj, q_l2_clip, rel_l2_clip) */
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.rel_logits_proj.proj", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->rel_logits_proj_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.attn_sink_proj.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->attn_sink_proj_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.q_l2_clip.scale", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->q_l2_clip_scale_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn.rel_l2_clip.scale", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->rel_l2_clip_scale_va, NULL)) != 0) goto fail;

        /* 4-tap Short-Convolutions (local static vs global dynamic) */
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn_sconv.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->attn_sconv_w_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.mlp_sconv.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->mlp_sconv_w_va, NULL)) != 0) goto fail;
        if (lw->is_full_attn) {
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.k_sconv.static_w", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->k_sconv_w_va, NULL)) != 0) goto fail;
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.k_sconv.weight_proj", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->k_sconv_proj_va, NULL)) != 0) goto fail;
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.v_sconv.static_w", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->v_sconv_w_va, NULL)) != 0) goto fail;
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.v_sconv.weight_proj", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->v_sconv_proj_va, NULL)) != 0) goto fail;
        } else {
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.k_sconv.weight", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->k_sconv_w_va, NULL)) != 0) goto fail;
            snprintf(name, sizeof(name), "model.llm.layers.%u.attn.v_sconv.weight", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->v_sconv_w_va, NULL)) != 0) goto fail;
        }

        /* Cross-pass Rank-64 Controllers (core layers L=6..17) */
        if (l >= IK2_LOOP_START && l <= IK2_LOOP_END) {
            const char *cnames[4] = { "attn", "k", "v", "mlp" };
            for (int c = 0; c < 4; ++c) {
                snprintf(name, sizeof(name), "model.llm.layers.%u.controllers.%s.down_weight", l, cnames[c]);
                if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->ctrl_down_va[c], NULL)) != 0) goto fail;
                snprintf(name, sizeof(name), "model.llm.layers.%u.controllers.%s.forget_weight", l, cnames[c]);
                if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->ctrl_forget_va[c], NULL)) != 0) goto fail;
                snprintf(name, sizeof(name), "model.llm.layers.%u.controllers.%s.gain_weight", l, cnames[c]);
                if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->ctrl_gain_va[c], NULL)) != 0) goto fail;
            }
        }

        /* Norms (BF16) */
        snprintf(name, sizeof(name), "model.llm.layers.%u.attn_norm.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->attn_norm_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.q_input_norm.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->q_input_norm_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.k_input_norm.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->k_input_norm_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.v_input_norm.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->v_input_norm_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.mlp_norm.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->mlp_norm_va, NULL)) != 0) goto fail;

        /* Router (BF16 weight + F32 bias) */
        snprintf(name, sizeof(name), "model.llm.layers.%u.mlp.gate.weight", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->router_w_va, NULL)) != 0) goto fail;
        snprintf(name, sizeof(name), "model.llm.layers.%u.mlp.gate.bias", l);
        if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->router_bias_va, NULL)) != 0) goto fail;

        /* Legacy synthetic shard fallback (for test_e2e_runtime) */
        if (lw->dense_o_fp8_va == 0) {
            snprintf(name, sizeof(name), "model.layers.%u.attn.wo_ud.weight", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->dense_o_fp8_va, NULL)) != 0) goto fail;
            snprintf(name, sizeof(name), "model.layers.%u.attn.wo_ud.weight_scale_inv", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->dense_o_scale_va, NULL)) != 0) goto fail;
        }
        if (lw->shared_suh_va == 0) {
            snprintf(name, sizeof(name), "model.layers.%u.shared.suh", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &lw->shared_suh_va, NULL)) != 0) goto fail;
        }
        if (lw->exl3_experts_va == 0) {
            snprintf(name, sizeof(name), "model.layers.%u.mlp.experts.0.down_proj.trellis", l);
            if ((r = bind_optional_tensor(ckpt, dev, name, 8, &lw->exl3_experts_va, NULL)) != 0) goto fail;
        }
    }

    /* 3b. Global Block Attention Residuals + Middle-Cycle Cross-Pass Queries */
    {
        char name[192];
        for (uint32_t i = 0; i < 23u; ++i) {
            snprintf(name, sizeof(name), "model.llm.attn_res.attn_queries.%u", i);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &rt_out->attn_res_attn_q_va[i], NULL)) != 0) goto fail;
        }
        for (uint32_t i = 0; i < 24u; ++i) {
            snprintf(name, sizeof(name), "model.llm.attn_res.mlp_queries.%u", i);
            if ((r = bind_optional_tensor(ckpt, dev, name, 0, &rt_out->attn_res_mlp_q_va[i], NULL)) != 0) goto fail;
        }
        if ((r = bind_optional_tensor(ckpt, dev, "model.llm.attn_res.output_query", 0, &rt_out->attn_res_output_q_va, NULL)) != 0) goto fail;
        if ((r = bind_optional_tensor(ckpt, dev, "model.llm.middle_cycle_cross_pass_queries", 0, &rt_out->cross_pass_q_va, NULL)) != 0) goto fail;
        if ((r = bind_optional_tensor(ckpt, dev, "model.llm.middle_cycle_cross_pass_kv_queries", 0, &rt_out->cross_pass_kv_q_va, NULL)) != 0) goto fail;
    }

    /* 3c. Load optional 32K vocab shortlist (dflash2/df2-vocab-32k.u32) */
    if (!mock_cpu_mode && dev != NULL) {
        char sl_path[512];
        snprintf(sl_path, sizeof(sl_path), "%s/dflash2/df2-vocab-32k.u32", model_dir);
        FILE *sf = fopen(sl_path, "rb");
        if (sf) {
            fseek(sf, 0, SEEK_END);
            long ssz = ftell(sf);
            fseek(sf, 0, SEEK_SET);
            if (ssz > 0 && (ssz % 4) == 0) {
                if (gfx_bo_alloc_tiered(dev, (size_t)ssz, GFX_BO_TIER_HOT_VRAM, &ckpt->shortlist_bo) == 0) {
                    if (fread(ckpt->shortlist_bo.cpu_ptr, 1, (size_t)ssz, sf) == (size_t)ssz) {
                        ckpt->shortlist_ids_cpu = (uint32_t *)ckpt->shortlist_bo.cpu_ptr;
                        ckpt->shortlist_size = (uint32_t)(ssz / 4);
                        rt_out->shortlist_ids_va = ckpt->shortlist_bo.gpu_va;
                        rt_out->shortlist_size = ckpt->shortlist_size;
                    } else {
                        gfx_bo_free(&ckpt->shortlist_bo);
                    }
                }
            }
            fclose(sf);
        }
    }

    /* 4. Single-pass O(N) structured expert indexer across all shards (Wave-3:
     *    eliminates 33,792 snprintf + 75,000+ cross-shard bsearch calls!). */
    bool has_any_experts = false;
    for (size_t si = 0; si < ckpt->num_shards; ++si) {
        const st_file_t *sh = &ckpt->shards[si];
        for (size_t ti = 0; ti < sh->num_tensors; ++ti) {
            const st_tensor_t *ten = &sh->tensors[ti];
            const char *p = ten->name;
            /* Prefix: "model.llm.layers." (17 chars) */
            if (ten->name_len < 36u || memcmp(p, "model.llm.layers.", 17) != 0) continue;
            p += 17;
            uint32_t l = 0;
            if ((unsigned char)(*p - '0') > 9u) continue;
            while ((unsigned char)(*p - '0') <= 9u) {
                l = l * 10u + (uint32_t)(*p - '0');
                p++;
            }
            if (l >= IK2_NUM_PHYS_LAYERS) continue;
            /* Substring: ".mlp.experts." (13 chars) */
            if (memcmp(p, ".mlp.experts.", 13) != 0) continue;
            p += 13;
            uint32_t e = 0;
            if ((unsigned char)(*p - '0') > 9u) continue;
            while ((unsigned char)(*p - '0') <= 9u) {
                e = e * 10u + (uint32_t)(*p - '0');
                p++;
            }
            if (e >= IK2_NUM_EXPERTS || *p != '.') continue;
            p++;

            ik2_expert_src_t *src = &ckpt->expert_src[l][e];
            src->shard = sh;
            ckpt->layer_shard_idx[l] = (int32_t)si;

            if (memcmp(p, "gate_proj.", 10) == 0) {
                p += 10;
                if (strcmp(p, "trellis") == 0)      { src->gate_trellis = ten; has_any_experts = true; }
                else if (strcmp(p, "suh") == 0)     { src->gate_suh = ten; }
                else if (strcmp(p, "svh") == 0)     { src->gate_svh = ten; }
            } else if (memcmp(p, "up_proj.", 8) == 0) {
                p += 8;
                if (strcmp(p, "trellis") == 0)      { src->up_trellis = ten; }
                else if (strcmp(p, "suh") == 0)     { src->up_suh = ten; }
                else if (strcmp(p, "svh") == 0)     { src->up_svh = ten; }
            } else if (memcmp(p, "down_proj.", 10) == 0) {
                p += 10;
                if (strcmp(p, "trellis") == 0)      { src->down_trellis = ten; }
                else if (strcmp(p, "suh") == 0)     { src->down_suh = ten; }
                else if (strcmp(p, "svh") == 0)     { src->down_svh = ten; }
            }
        }
    }

    for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
        ik2_layer_weights_t *lw = &rt_out->phys_layers[l];
        const ik2_expert_src_t *s0 = &ckpt->expert_src[l][0];
        if (s0->gate_trellis && s0->gate_trellis->ndim == 3 && s0->gate_trellis->shape[2] >= 32) {
            lw->k_bits_gate_up = (uint32_t)(s0->gate_trellis->shape[2] / 16u);
        }
        if (s0->down_trellis && s0->down_trellis->ndim == 3 && s0->down_trellis->shape[2] >= 32) {
            lw->k_bits_down = (uint32_t)(s0->down_trellis->shape[2] / 16u);
        }
        int32_t si = ckpt->layer_shard_idx[l];
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_src_t *src = &ckpt->expert_src[l][e];
            if (!src->gate_trellis) break;
            if (src->gate_trellis) ckpt->expert_total_bytes += st_tensor_nbytes(src->gate_trellis);
            if (src->up_trellis)   ckpt->expert_total_bytes += st_tensor_nbytes(src->up_trellis);
            if (src->down_trellis) ckpt->expert_total_bytes += st_tensor_nbytes(src->down_trellis);

            if (!mock_cpu_mode && si >= 0 && ckpt->shard_is_userptr[si] && src->shard) {
                uint64_t base = ckpt->shard_userptr_bos[si].gpu_va + (uint64_t)src->shard->data_base_offset;
                ik2_expert_weights_t *ex = &lw->experts[e];
                if (src->gate_trellis) ex->gate_trellis_va = base + src->gate_trellis->data_offset_begin;
                if (src->gate_suh)     ex->gate_suh_va     = base + src->gate_suh->data_offset_begin;
                if (src->gate_svh)     ex->gate_svh_va     = base + src->gate_svh->data_offset_begin;
                if (src->up_trellis)   ex->up_trellis_va   = base + src->up_trellis->data_offset_begin;
                if (src->up_suh)       ex->up_suh_va       = base + src->up_suh->data_offset_begin;
                if (src->up_svh)       ex->up_svh_va       = base + src->up_svh->data_offset_begin;
                if (src->down_trellis) ex->down_trellis_va = base + src->down_trellis->data_offset_begin;
                if (src->down_suh)     ex->down_suh_va     = base + src->down_suh->data_offset_begin;
                if (src->down_svh)     ex->down_svh_va     = base + src->down_svh->data_offset_begin;
            }
        }
    }

    /* 3d. Verify bit-identical shared gate_proj.suh & up_proj.suh directly via indexed expert_src pointers
     *     and upload contiguous FP16[2, 2304] pairs into one 216 KiB exact dense BO (before dense_bo_count). */
    if (!mock_cpu_mode && dev != NULL) {
        const size_t suh_bytes  = (size_t)IK2_HIDDEN_DIM * sizeof(uint16_t);
        const size_t pair_bytes = 2u * suh_bytes;
        const uint8_t *g_ptrs[IK2_NUM_PHYS_LAYERS];
        const uint8_t *u_ptrs[IK2_NUM_PHYS_LAYERS];
        uint32_t n_shared_layers = 0u;
        memset(g_ptrs, 0, sizeof(g_ptrs));
        memset(u_ptrs, 0, sizeof(u_ptrs));
        for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
            const ik2_expert_src_t *s0 = &ckpt->expert_src[l][0];
            if (!s0->shard || !s0->gate_suh || !s0->up_suh) continue;
            if (st_tensor_nbytes(s0->gate_suh) != suh_bytes || st_tensor_nbytes(s0->up_suh) != suh_bytes) continue;
            const uint8_t *g0 = st_tensor_data(s0->shard, s0->gate_suh);
            const uint8_t *u0 = st_tensor_data(s0->shard, s0->up_suh);
            if (!g0 || !u0) continue;

            bool all_same = true;
            for (uint32_t e = 1u; e < IK2_NUM_EXPERTS; ++e) {
                const ik2_expert_src_t *se = &ckpt->expert_src[l][e];
                if (!se->shard || !se->gate_suh || !se->up_suh ||
                    st_tensor_nbytes(se->gate_suh) != suh_bytes ||
                    st_tensor_nbytes(se->up_suh) != suh_bytes) {
                    all_same = false;
                    break;
                }
                const uint8_t *ge = st_tensor_data(se->shard, se->gate_suh);
                const uint8_t *ue = st_tensor_data(se->shard, se->up_suh);
                if (!ge || !ue || memcmp(ge, g0, suh_bytes) != 0 || memcmp(ue, u0, suh_bytes) != 0) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                g_ptrs[l] = g0;
                u_ptrs[l] = u0;
                n_shared_layers++;
            }
        }
        if (n_shared_layers > 0u) {
            uint8_t *bo_cpu = NULL;
            uint64_t bo_va  = 0;
            if (alloc_exact_dense_bo(ckpt, dev, (size_t)n_shared_layers * pair_bytes, &bo_cpu, &bo_va) == 0) {
                size_t off = 0;
                for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
                    if (!g_ptrs[l] || !u_ptrs[l]) continue;
                    memcpy(bo_cpu + off,             g_ptrs[l], suh_bytes);
                    memcpy(bo_cpu + off + suh_bytes, u_ptrs[l], suh_bytes);
                    rt_out->phys_layers[l].shared_gu_suh_va  = bo_va + (uint64_t)off;
                    rt_out->phys_layers[l].has_shared_gu_suh = true;
                    off += pair_bytes;
                }
            }
        }
    }

    ckpt->dense_bo_count = ckpt->num_bos;

    /* 5. Build GPU-resident uint64_t[128] VA pointer tables (used by both USERPTR and LRU ecache) */
    if (!mock_cpu_mode && dev != NULL && has_any_experts) {
        size_t tbl_bytes = (size_t)IK2_NUM_PHYS_LAYERS * 9u * (size_t)IK2_NUM_EXPERTS * sizeof(uint64_t);
        if (gfx_bo_alloc_tiered(dev, tbl_bytes, GFX_BO_TIER_HOT_VRAM, &ckpt->expert_ptrs_bo) == 0) {
            uint64_t *p = (uint64_t *)ckpt->expert_ptrs_bo.cpu_ptr;
            uint64_t va = ckpt->expert_ptrs_bo.gpu_va;
            for (uint32_t l = 0; l < IK2_NUM_PHYS_LAYERS; ++l) {
                ik2_layer_weights_t *lw = &rt_out->phys_layers[l];
                uint64_t *ptrs[9] = {
                    &lw->gate_trellis_ptrs_va, &lw->gate_suh_ptrs_va, &lw->gate_svh_ptrs_va,
                    &lw->up_trellis_ptrs_va,   &lw->up_suh_ptrs_va,   &lw->up_svh_ptrs_va,
                    &lw->down_trellis_ptrs_va, &lw->down_suh_ptrs_va, &lw->down_svh_ptrs_va
                };
                for (int k = 0; k < 9; ++k) {
                    size_t idx = ((size_t)l * 9u + (size_t)k) * (size_t)IK2_NUM_EXPERTS;
                    *ptrs[k] = va + (uint64_t)(idx * sizeof(uint64_t));
                    for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
                        const ik2_expert_weights_t *ex = &lw->experts[e];
                        uint64_t v = 0;
                        switch (k) {
                            case 0: v = ex->gate_trellis_va; break;
                            case 1: v = ex->gate_suh_va; break;
                            case 2: v = ex->gate_svh_va; break;
                            case 3: v = ex->up_trellis_va; break;
                            case 4: v = ex->up_suh_va; break;
                            case 5: v = ex->up_svh_va; break;
                            case 6: v = ex->down_trellis_va; break;
                            case 7: v = ex->down_suh_va; break;
                            case 8: v = ex->down_svh_va; break;
                        }
                        p[idx + e] = v;
                    }
                }
            }
        }
    }

    /* (32K shortlist & contiguous pre-gather already loaded in Step 3c before dense_bo_count) */
    if (!mock_cpu_mode && ckpt->dense_shard_idx >= 0 && !ckpt->shard_is_userptr[ckpt->dense_shard_idx]) {
        st_file_t *dsh = &ckpt->shards[ckpt->dense_shard_idx];
        if (dsh->mapped && dsh->file_size > 0) {
            (void)madvise(dsh->mapped, dsh->file_size, MADV_DONTNEED);
        }
    }

    rt_out->has_real_weights = (rt_out->embed_trellis_va != 0 &&
                                rt_out->lm_head_fp8_va != 0 &&
                                rt_out->final_norm_va != 0 &&
                                rt_out->phys_layers[0].wq_fp8_va != 0 &&
                                has_any_experts);
    return 0;

fail:
    ik2_checkpoint_free(ckpt);
    return r;
}

static int stage_copy(const st_file_t *sh, const st_tensor_t *t, size_t pad,
                      const gfx_bo_t *bo, size_t *off_io, uint64_t *va_out) {
    if (!sh || !t) return -ENOENT;
    size_t nb = st_tensor_nbytes(t);
    size_t aligned = align_up(nb + pad, IK2_TENSOR_ALIGN);
    if (*off_io + aligned > bo->size) return -ENOSPC;
    uint8_t *dst = (uint8_t *)bo->cpu_ptr + *off_io;
    memcpy(dst, st_tensor_data(sh, t), nb);
    if (pad > 0) memset(dst + nb, 0, pad);
    *va_out = bo->gpu_va + (uint64_t)(*off_io);
    *off_io += aligned;
    return 0;
}

int ik2_expert_cache_init(ik2_expert_cache_t *c, gfx_device_t *dev, uint32_t num_slots) {
    memset(c, 0, sizeof(*c));
    if (num_slots < IK2_TOP_K) num_slots = IK2_TOP_K;
    if (dev != NULL) {
        size_t total = (size_t)num_slots * IK2_EXPERT_SLOT_BYTES;
        int r = gfx_bo_alloc(dev, total, false, &c->bo);
        if (r != 0) return r;
    }
    c->slot_tag  = (int32_t *)malloc((size_t)num_slots * sizeof(int32_t));
    c->slot_lru  = (uint64_t *)calloc((size_t)num_slots, sizeof(uint64_t));
    c->slot_freq = (uint32_t *)calloc((size_t)num_slots, sizeof(uint32_t));
    c->slot_vas  = (ik2_expert_weights_t *)calloc((size_t)num_slots, sizeof(ik2_expert_weights_t));
    if (!c->slot_tag || !c->slot_lru || !c->slot_freq || !c->slot_vas) {
        ik2_expert_cache_free(c);
        return -ENOMEM;
    }
    for (uint32_t i = 0; i < num_slots; ++i) c->slot_tag[i] = -1;
    c->num_slots    = num_slots;
    c->bypass_slots = (num_slots >= 3u * IK2_TOP_K) ? IK2_TOP_K : 0u;
    c->lfu_slots    = num_slots - c->bypass_slots;
    return 0;
}

void ik2_expert_cache_free(ik2_expert_cache_t *c) {
    gfx_bo_free(&c->bo);
    for (int p = 0; p < 3; ++p) gfx_bo_free(&c->phase_bo[p]);
    free(c->slot_tag);
    free(c->slot_lru);
    free(c->slot_freq);
    free(c->slot_vas);
    memset(c, 0, sizeof(*c));
}

int32_t ik2_expert_cache_select_slot(ik2_expert_cache_t *c, uint32_t pl, uint32_t e,
                                     uint64_t pinned_tick, bool *is_hit_out) {
    if (!c || !c->slot_tag || !c->slot_lru || !c->slot_freq ||
        pl >= IK2_NUM_PHYS_LAYERS || e >= IK2_NUM_EXPERTS) {
        if (is_hit_out) *is_hit_out = false;
        return -1;
    }
    int32_t tag = (int32_t)((pl << 8) | e);
    for (uint32_t i = 0; i < c->num_slots; ++i) {
        if (c->slot_tag[i] == tag) {
            if (c->touch_count[pl][e] < UINT32_MAX) c->touch_count[pl][e]++;
            c->slot_lru[i]  = pinned_tick;
            c->slot_freq[i] = c->touch_count[pl][e];
            c->hits++;
            if (is_hit_out) *is_hit_out = true;
            return (int32_t)i;
        }
    }

    if (is_hit_out) *is_hit_out = false;
    if (c->touch_count[pl][e] < UINT32_MAX) c->touch_count[pl][e]++;
    uint32_t freq = c->touch_count[pl][e];

    /* Periodic frequency aging so phase shifts don't pin stale experts forever */
    if ((pinned_tick & 4095ull) == 0ull && pinned_tick > 0ull) {
        for (uint32_t p = 0; p < IK2_NUM_PHYS_LAYERS; ++p) {
            for (uint32_t j = 0; j < IK2_NUM_EXPERTS; ++j) {
                uint32_t tc = c->touch_count[p][j];
                if (tc > 1u) c->touch_count[p][j] = tc >> 1;
            }
        }
        for (uint32_t i = 0; i < c->num_slots; ++i) {
            if (c->slot_freq[i] > 1u) c->slot_freq[i] >>= 1;
        }
    }

    /* 1. Always fill any empty LFU slot first before using bypass or evicting */
    uint32_t lfu_end = (c->lfu_slots > 0u) ? c->lfu_slots : c->num_slots;
    for (uint32_t i = 0; i < lfu_end; ++i) {
        if (c->slot_tag[i] < 0 && c->slot_lru[i] != pinned_tick) {
            return (int32_t)i;
        }
    }

    /* 2. First-touch bypass: 1-off cold experts use the tail bypass ring instead of evicting hot core experts */
    if (c->bypass_slots > 0u && freq <= 1u) {
        uint32_t victim = lfu_end;
        uint64_t best_lru = UINT64_MAX;
        bool found = false;
        for (uint32_t i = lfu_end; i < c->num_slots; ++i) {
            if (c->slot_tag[i] < 0 && c->slot_lru[i] != pinned_tick) {
                victim = i; found = true; break;
            }
            if (c->slot_lru[i] < best_lru && c->slot_lru[i] != pinned_tick) {
                best_lru = c->slot_lru[i];
                victim = i;
                found = true;
            }
        }
        if (found) {
            c->bypass_stages++;
            return (int32_t)victim;
        }
    }

    /* 3. LFU + oldest-age tiebreak over [0 .. lfu_end) (fallback to full range if all pinned) */
    uint32_t victim = 0u;
    uint32_t best_freq = UINT32_MAX;
    uint64_t best_lru  = UINT64_MAX;
    bool found = false;
    for (uint32_t i = 0; i < lfu_end; ++i) {
        if (c->slot_lru[i] == pinned_tick) continue;
        uint32_t sf = c->slot_freq[i];
        if (!found || sf < best_freq || (sf == best_freq && c->slot_lru[i] < best_lru)) {
            best_freq = sf;
            best_lru  = c->slot_lru[i];
            victim    = i;
            found     = true;
        }
    }
    if (!found) {
        for (uint32_t i = lfu_end; i < c->num_slots; ++i) {
            if (c->slot_lru[i] == pinned_tick) continue;
            if (!found || c->slot_lru[i] < best_lru) {
                best_lru = c->slot_lru[i];
                victim   = i;
                found    = true;
            }
        }
    }
    return found ? (int32_t)victim : -1;
}

typedef struct {
    const ik2_expert_src_t *src;
    const gfx_bo_t         *bo;
    uint32_t                victim;
    uint32_t                e;
    int32_t                 tag;
    ik2_expert_weights_t    vas;
    int                     rc;
} stage_miss_job_t;

typedef struct {
    stage_miss_job_t *jobs;
    uint32_t          start;
    uint32_t          end;
} stage_worker_arg_t;

static void exec_stage_job(stage_miss_job_t *j) {
    memset(&j->vas, 0, sizeof(j->vas));
    size_t off = (size_t)j->victim * IK2_EXPERT_SLOT_BYTES;
    const ik2_expert_src_t *src = j->src;
    int r;
    if ((r = stage_copy(src->shard, src->gate_trellis, 8, j->bo, &off, &j->vas.gate_trellis_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->gate_suh,     0, j->bo, &off, &j->vas.gate_suh_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->gate_svh,     0, j->bo, &off, &j->vas.gate_svh_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->up_trellis,   8, j->bo, &off, &j->vas.up_trellis_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->up_suh,       0, j->bo, &off, &j->vas.up_suh_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->up_svh,       0, j->bo, &off, &j->vas.up_svh_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->down_trellis, 8, j->bo, &off, &j->vas.down_trellis_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->down_suh,     0, j->bo, &off, &j->vas.down_suh_va)) != 0) { j->rc = r; return; }
    if ((r = stage_copy(src->shard, src->down_svh,     0, j->bo, &off, &j->vas.down_svh_va)) != 0) { j->rc = r; return; }
    j->rc = 0;
}

static void *stage_worker_fn(void *arg) {
    stage_worker_arg_t *wa = (stage_worker_arg_t *)arg;
    for (uint32_t i = wa->start; i < wa->end; ++i) {
        exec_stage_job(&wa->jobs[i]);
    }
    return NULL;
}

int ik2_checkpoint_stage_top8_cached(const ik2_checkpoint_t *ckpt, ik2_runtime_t *rt,
                                     uint32_t pl, const uint32_t top8_ids[IK2_TOP_K],
                                     ik2_expert_cache_t *cache) {
    if (ckpt->hybrid_resident || ckpt->using_userptr) return 0;
    if (pl >= IK2_NUM_PHYS_LAYERS || !cache || !cache->bo.cpu_ptr) return -EINVAL;
    uint64_t pinned_tick = ++cache->tick;

    stage_miss_job_t jobs[IK2_TOP_K];
    uint32_t n_misses = 0;
    bool seen_in_batch[IK2_NUM_EXPERTS] = { false };

    for (uint32_t slot = 0; slot < IK2_TOP_K; ++slot) {
        uint32_t e = top8_ids[slot] % IK2_NUM_EXPERTS;
        if (seen_in_batch[e]) continue;
        seen_in_batch[e] = true;
        int32_t tag = (int32_t)((pl << 8) | e);

        bool is_hit = false;
        int32_t sel = ik2_expert_cache_select_slot(cache, pl, e, pinned_tick, &is_hit);
        if (sel < 0) return -ENOSPC;
        if (is_hit) {
            rt->phys_layers[pl].experts[e] = cache->slot_vas[sel];
            continue;
        }
        uint32_t victim = (uint32_t)sel;

        /* Invalidate evicted expert's VAs before overwriting the slot */
        int32_t old_tag = cache->slot_tag[victim];
        if (old_tag >= 0) {
            uint32_t old_pl = (uint32_t)(old_tag >> 8);
            uint32_t old_e  = (uint32_t)(old_tag & 0xFF);
            if (old_pl < IK2_NUM_PHYS_LAYERS && old_e < IK2_NUM_EXPERTS) {
                memset(&rt->phys_layers[old_pl].experts[old_e], 0, sizeof(ik2_expert_weights_t));
                if (ckpt->expert_ptrs_bo.cpu_ptr) {
                    uint64_t *pt = (uint64_t *)ckpt->expert_ptrs_bo.cpu_ptr;
                    size_t obase = (size_t)old_pl * 9u * (size_t)IK2_NUM_EXPERTS;
                    for (uint32_t k = 0; k < 9u; ++k) {
                        pt[obase + k * IK2_NUM_EXPERTS + old_e] = 0ull;
                    }
                }
            }
        }
        /* Mark slot uncommitted (-1) but pinned until copy succeeds */
        cache->slot_tag[victim]  = -1;
        cache->slot_lru[victim]  = pinned_tick;
        cache->slot_freq[victim] = cache->touch_count[pl][e];

        jobs[n_misses].src    = &ckpt->expert_src[pl][e];
        jobs[n_misses].bo     = &cache->bo;
        jobs[n_misses].victim = victim;
        jobs[n_misses].e      = e;
        jobs[n_misses].tag    = tag;
        jobs[n_misses].rc     = 0;
        n_misses++;
    }

    if (n_misses == 0) return 0;

    /* Copy missing experts in parallel across up to 4 threads (safe sync fallback) */
    if (n_misses == 1) {
        exec_stage_job(&jobs[0]);
    } else {
        uint32_t n_thr = (n_misses < 4u) ? n_misses : 4u;
        pthread_t thrs[4];
        bool thr_ok[4] = { false, false, false, false };
        stage_worker_arg_t args[4];
        uint32_t base = 0;
        for (uint32_t t = 0; t < n_thr; ++t) {
            uint32_t chunk = (n_misses - base + (n_thr - t - 1u)) / (n_thr - t);
            args[t].jobs  = jobs;
            args[t].start = base;
            args[t].end   = base + chunk;
            base += chunk;
        }
        for (uint32_t t = 1; t < n_thr; ++t) {
            if (pthread_create(&thrs[t], NULL, stage_worker_fn, &args[t]) == 0) {
                thr_ok[t] = true;
            } else {
                stage_worker_fn(&args[t]);
            }
        }
        stage_worker_fn(&args[0]);
        for (uint32_t t = 1; t < n_thr; ++t) {
            if (thr_ok[t]) (void)pthread_join(thrs[t], NULL);
        }
    }

    int first_err = 0;
    for (uint32_t m = 0; m < n_misses; ++m) {
        if (jobs[m].rc != 0) {
            if (first_err == 0) first_err = jobs[m].rc;
            continue;
        }
        uint32_t victim = jobs[m].victim;
        uint32_t e = jobs[m].e;
        cache->slot_tag[victim] = jobs[m].tag;
        cache->slot_vas[victim] = jobs[m].vas;
        rt->phys_layers[pl].experts[e] = jobs[m].vas;
        if (ckpt->expert_ptrs_bo.cpu_ptr) {
            uint64_t *pt = (uint64_t *)ckpt->expert_ptrs_bo.cpu_ptr;
            size_t base = (size_t)pl * 9u * (size_t)IK2_NUM_EXPERTS;
            pt[base + 0u * IK2_NUM_EXPERTS + e] = jobs[m].vas.gate_trellis_va;
            pt[base + 1u * IK2_NUM_EXPERTS + e] = jobs[m].vas.gate_suh_va;
            pt[base + 2u * IK2_NUM_EXPERTS + e] = jobs[m].vas.gate_svh_va;
            pt[base + 3u * IK2_NUM_EXPERTS + e] = jobs[m].vas.up_trellis_va;
            pt[base + 4u * IK2_NUM_EXPERTS + e] = jobs[m].vas.up_suh_va;
            pt[base + 5u * IK2_NUM_EXPERTS + e] = jobs[m].vas.up_svh_va;
            pt[base + 6u * IK2_NUM_EXPERTS + e] = jobs[m].vas.down_trellis_va;
            pt[base + 7u * IK2_NUM_EXPERTS + e] = jobs[m].vas.down_suh_va;
            pt[base + 8u * IK2_NUM_EXPERTS + e] = jobs[m].vas.down_svh_va;
        }
        cache->misses++;
    }
    return first_err;
}

void ik2_checkpoint_seal_expert_ptrs(const ik2_checkpoint_t *ckpt,
                                     const ik2_expert_cache_t *cache) {
    if (!ckpt || !ckpt->expert_ptrs_bo.cpu_ptr || !cache) return;
    uint64_t *pt = (uint64_t *)ckpt->expert_ptrs_bo.cpu_ptr;
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        size_t base = (size_t)pl * 9u * (size_t)IK2_NUM_EXPERTS;
        /* Find first valid resident expert for this physical layer */
        int32_t ref_e = -1;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            if (pt[base + e] != 0) { ref_e = (int32_t)e; break; }
        }
        if (ref_e < 0) continue;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            if (pt[base + e] == 0) {
                for (uint32_t k = 0; k < 9u; ++k) {
                    pt[base + k * IK2_NUM_EXPERTS + e] = pt[base + k * IK2_NUM_EXPERTS + (uint32_t)ref_e];
                }
            }
        }
    }
}

static size_t expert_packed_bytes(const ik2_expert_src_t *src) {
    size_t sz = 0;
    if (src->gate_trellis) sz += align_up(st_tensor_nbytes(src->gate_trellis) + 8u, IK2_TENSOR_ALIGN);
    if (src->gate_suh)     sz += align_up(st_tensor_nbytes(src->gate_suh),          IK2_TENSOR_ALIGN);
    if (src->gate_svh)     sz += align_up(st_tensor_nbytes(src->gate_svh),          IK2_TENSOR_ALIGN);
    if (src->up_trellis)   sz += align_up(st_tensor_nbytes(src->up_trellis)   + 8u, IK2_TENSOR_ALIGN);
    if (src->up_suh)       sz += align_up(st_tensor_nbytes(src->up_suh),            IK2_TENSOR_ALIGN);
    if (src->up_svh)       sz += align_up(st_tensor_nbytes(src->up_svh),            IK2_TENSOR_ALIGN);
    if (src->down_trellis) sz += align_up(st_tensor_nbytes(src->down_trellis) + 8u, IK2_TENSOR_ALIGN);
    if (src->down_suh)     sz += align_up(st_tensor_nbytes(src->down_suh),          IK2_TENSOR_ALIGN);
    if (src->down_svh)     sz += align_up(st_tensor_nbytes(src->down_svh),          IK2_TENSOR_ALIGN);
    return sz;
}

static bool expert_trellis_needs_gtt_pad(const ik2_expert_src_t *src) {
    if (!src || !src->shard) return false;
    size_t aligned_sz = align_up(src->shard->file_size, 4096u);
    const st_tensor_t *ts[3] = { src->gate_trellis, src->up_trellis, src->down_trellis };
    for (int i = 0; i < 3; ++i) {
        if (!ts[i]) continue;
        uint64_t rel_off = (uint64_t)src->shard->data_base_offset + ts[i]->data_offset_begin;
        size_t nb = st_tensor_nbytes(ts[i]);
        if (rel_off + nb + 8u > aligned_sz) return true;
    }
    return false;
}

typedef struct {
    const ik2_expert_src_t *src;
    const gfx_bo_t         *bo;
    size_t                  bo_off;
    ik2_expert_weights_t   *dst_va;
    int                     rc;
} hybrid_copy_job_t;

typedef struct {
    hybrid_copy_job_t *jobs;
    uint32_t           start;
    uint32_t           end;
} hybrid_worker_arg_t;

static void *hybrid_copy_worker_fn(void *arg) {
    hybrid_worker_arg_t *wa = (hybrid_worker_arg_t *)arg;
    for (uint32_t i = wa->start; i < wa->end; ++i) {
        hybrid_copy_job_t *j = &wa->jobs[i];
        size_t off = j->bo_off;
        const ik2_expert_src_t *src = j->src;
        ik2_expert_weights_t *dst = j->dst_va;
        memset(dst, 0, sizeof(*dst));
        int r;
        if ((r = stage_copy(src->shard, src->gate_trellis, 8, j->bo, &off, &dst->gate_trellis_va)) != 0) { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->gate_suh,     0, j->bo, &off, &dst->gate_suh_va)) != 0)     { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->gate_svh,     0, j->bo, &off, &dst->gate_svh_va)) != 0)     { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->up_trellis,   8, j->bo, &off, &dst->up_trellis_va)) != 0)   { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->up_suh,       0, j->bo, &off, &dst->up_suh_va)) != 0)       { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->up_svh,       0, j->bo, &off, &dst->up_svh_va)) != 0)       { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->down_trellis, 8, j->bo, &off, &dst->down_trellis_va)) != 0) { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->down_suh,     0, j->bo, &off, &dst->down_suh_va)) != 0)     { j->rc = r; continue; }
        if ((r = stage_copy(src->shard, src->down_svh,     0, j->bo, &off, &dst->down_svh_va)) != 0)     { j->rc = r; continue; }
        j->rc = 0;
    }
    return NULL;
}

static inline int hybrid_layer_phase(uint32_t pl) {
    if (pl < IK2_LOOP_START) return 0;      /* L0..5  */
    if (pl <= IK2_LOOP_END)  return 1;      /* L6..17 (3x looped core) */
    return 2;                               /* L18..23 */
}

int ik2_checkpoint_init_hybrid_resident(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                        ik2_runtime_t *rt, ik2_expert_cache_t *cache,
                                        size_t gtt_budget_bytes) {
    if (!ckpt || !dev || !rt || !cache || ckpt->mock_cpu_mode || !ckpt->expert_ptrs_bo.cpu_ptr) {
        return -EINVAL;
    }
    memset(cache, 0, sizeof(*cache));

    /* Priority order: looped layers 6..17 (3x/token = 36/48 vlayers), then 0..5, then 18..23 */
    static const uint32_t layer_order[IK2_NUM_PHYS_LAYERS] = {
        6u,  7u,  8u,  9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u,
        0u,  1u,  2u,  3u,  4u,  5u,
        18u, 19u, 20u, 21u, 22u, 23u
    };

    bool   in_gtt[IK2_NUM_PHYS_LAYERS][IK2_NUM_EXPERTS];
    size_t gtt_off[IK2_NUM_PHYS_LAYERS][IK2_NUM_EXPERTS];
    memset(in_gtt, 0, sizeof(in_gtt));
    memset(gtt_off, 0, sizeof(gtt_off));

    size_t phase_used[3] = { 0, 0, 0 };
    size_t gtt_used = 0;
    uint32_t gtt_count = 0;

    /* Pass 0: Guarantee any expert whose trellis is within 8 bytes of shard EOF page lives in GTT */
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int ph = hybrid_layer_phase(pl);
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
            if (!src->gate_trellis) continue;
            if (expert_trellis_needs_gtt_pad(src)) {
                size_t sz = expert_packed_bytes(src);
                if (gtt_used + sz <= gtt_budget_bytes) {
                    in_gtt[pl][e] = true;
                    gtt_off[pl][e] = phase_used[ph];
                    phase_used[ph] += sz;
                    gtt_used += sz;
                    gtt_count++;
                }
            }
        }
    }

    /* Pass 1: Greedily pack experts into per-phase pinned GTT BOs in priority layer order */
    for (uint32_t oi = 0; oi < IK2_NUM_PHYS_LAYERS; ++oi) {
        uint32_t pl = layer_order[oi];
        int ph = hybrid_layer_phase(pl);
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            if (in_gtt[pl][e]) continue;
            const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
            if (!src->gate_trellis) continue;
            size_t sz = expert_packed_bytes(src);
            if (gtt_used + sz <= gtt_budget_bytes) {
                in_gtt[pl][e] = true;
                gtt_off[pl][e] = phase_used[ph];
                phase_used[ph] += sz;
                gtt_used += sz;
                gtt_count++;
            }
        }
    }

    /* Determine which shards have >= 1 overflow expert needing USERPTR, and evict any non-pad
     * partial GTT experts on those shards so boundary shards are never double-pinned in GTT + USERPTR! */
    bool shard_needs_uptr[IK2_MAX_SHARDS];
    memset(shard_needs_uptr, 0, sizeof(shard_needs_uptr));
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int32_t si = ckpt->layer_shard_idx[pl];
        if (si < 0 || (size_t)si >= ckpt->num_shards) continue;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            if (ckpt->expert_src[pl][e].gate_trellis && !in_gtt[pl][e]) {
                shard_needs_uptr[si] = true;
                break;
            }
        }
    }
    bool evicted_partial = false;
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int32_t si = ckpt->layer_shard_idx[pl];
        if (si < 0 || (size_t)si >= ckpt->num_shards || !shard_needs_uptr[si]) continue;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
            if (in_gtt[pl][e] && !expert_trellis_needs_gtt_pad(src)) {
                in_gtt[pl][e] = false;
                evicted_partial = true;
            }
        }
    }
    if (evicted_partial) {
        phase_used[0] = phase_used[1] = phase_used[2] = 0u;
        gtt_used = 0u;
        gtt_count = 0u;
        for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
            int ph = hybrid_layer_phase(pl);
            for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
                const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
                if (!in_gtt[pl][e] || !expert_trellis_needs_gtt_pad(src)) continue;
                size_t sz = expert_packed_bytes(src);
                gtt_off[pl][e] = phase_used[ph];
                phase_used[ph] += sz;
                gtt_used += sz;
                gtt_count++;
            }
        }
        for (uint32_t oi = 0; oi < IK2_NUM_PHYS_LAYERS; ++oi) {
            uint32_t pl = layer_order[oi];
            int ph = hybrid_layer_phase(pl);
            for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
                const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
                if (!in_gtt[pl][e] || expert_trellis_needs_gtt_pad(src)) continue;
                size_t sz = expert_packed_bytes(src);
                gtt_off[pl][e] = phase_used[ph];
                phase_used[ph] += sz;
                gtt_used += sz;
                gtt_count++;
            }
        }
    }

    /* Drop duplicate page cache on dense shard (already copied into pinned GTT slabs) */
    if (ckpt->dense_shard_idx >= 0 && !ckpt->shard_is_userptr[ckpt->dense_shard_idx]) {
        st_file_t *dsh = &ckpt->shards[ckpt->dense_shard_idx];
        if (dsh->mapped && dsh->file_size > 0) {
            (void)madvise(dsh->mapped, dsh->file_size, MADV_DONTNEED);
        }
    }

    /* Allocate separate per-phase pinned GTT BOs so each CS submit stays <= 6.2 GiB GTT */
    if (gtt_used > 0) {
        for (int ph = 0; ph < 3; ++ph) {
            if (phase_used[ph] == 0) continue;
            size_t bo_sz = align_up(phase_used[ph], 4096u);
            int r = gfx_bo_alloc(dev, bo_sz, false, &cache->phase_bo[ph]);
            if (r != 0) {
                ik2_expert_cache_free(cache);
                return r;
            }
        }
        cache->num_slots = gtt_count;

        /* Copy layer-by-layer across 4 pthreads and immediately drop page cache on 100%-GTT shards */
        hybrid_copy_job_t jobs[IK2_NUM_EXPERTS];
        for (uint32_t oi = 0; oi < IK2_NUM_PHYS_LAYERS; ++oi) {
            uint32_t pl = layer_order[oi];
            int ph = hybrid_layer_phase(pl);
            uint32_t n_jobs = 0;
            for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
                if (!in_gtt[pl][e]) continue;
                jobs[n_jobs].src    = &ckpt->expert_src[pl][e];
                jobs[n_jobs].bo     = &cache->phase_bo[ph];
                jobs[n_jobs].bo_off = gtt_off[pl][e];
                jobs[n_jobs].dst_va = &rt->phys_layers[pl].experts[e];
                jobs[n_jobs].rc     = 0;
                n_jobs++;
            }
            if (n_jobs == 0) continue;

            uint32_t n_thr = (n_jobs < 8u) ? n_jobs : 8u;
            pthread_t thrs[8];
            bool thr_ok[8] = { false, false, false, false, false, false, false, false };
            hybrid_worker_arg_t args[8];
            int32_t pre_si = ckpt->layer_shard_idx[pl];
            if (pre_si >= 0 && (size_t)pre_si < ckpt->num_shards) {
                st_file_t *sh = &ckpt->shards[pre_si];
                if (sh->mapped && sh->file_size > 0) {
                    (void)madvise(sh->mapped, sh->file_size, MADV_SEQUENTIAL);
                }
            }
            uint32_t base = 0;
            for (uint32_t t = 0; t < n_thr; ++t) {
                uint32_t chunk = (n_jobs - base + (n_thr - t - 1u)) / (n_thr - t);
                args[t].jobs  = jobs;
                args[t].start = base;
                args[t].end   = base + chunk;
                base += chunk;
            }
            for (uint32_t t = 1; t < n_thr; ++t) {
                if (pthread_create(&thrs[t], NULL, hybrid_copy_worker_fn, &args[t]) == 0) {
                    thr_ok[t] = true;
                } else {
                    hybrid_copy_worker_fn(&args[t]);
                }
            }
            hybrid_copy_worker_fn(&args[0]);
            for (uint32_t t = 1; t < n_thr; ++t) {
                if (thr_ok[t]) (void)pthread_join(thrs[t], NULL);
            }
            for (uint32_t j = 0; j < n_jobs; ++j) {
                if (jobs[j].rc != 0) {
                    ik2_expert_cache_free(cache);
                    return jobs[j].rc;
                }
            }

            /* Release duplicate file page cache for 100%-GTT shards immediately */
            int32_t si = ckpt->layer_shard_idx[pl];
            if (si >= 0 && (size_t)si < ckpt->num_shards && !shard_needs_uptr[si]) {
                st_file_t *sh = &ckpt->shards[si];
                if (sh->mapped && sh->file_size > 0) {
                    (void)madvise(sh->mapped, sh->file_size, MADV_DONTNEED);
                }
            }
        }
    }

    /* Map ONLY overflow shards via DRM_AMDGPU_GEM_USERPTR + MADV_WILLNEED */
    uint32_t uptr_shards = 0;
    uint32_t uptr_experts = 0;
    for (size_t si = 0; si < ckpt->num_shards; ++si) {
        if (!shard_needs_uptr[si]) continue;
        st_file_t *sh = &ckpt->shards[si];
        if (!sh->mapped || sh->file_size == 0) {
            ik2_expert_cache_free(cache);
            return -EINVAL;
        }
        /* Only eagerly fault USERPTR shard when 100%-USERPTR; under partial GTT let HMM fault on demand */
        if (gtt_used == 0u) (void)madvise(sh->mapped, sh->file_size, MADV_WILLNEED);
        if (!ckpt->shard_is_userptr[si]) {
            int r = gfx_bo_import_userptr(dev, sh->mapped, sh->file_size, &ckpt->shard_userptr_bos[si]);
            if (r != 0) {
                fprintf(stderr, "[ckpt] Hybrid USERPTR import failed for %s: %d\n",
                        ckpt->shard_names[si], r);
                ik2_expert_cache_free(cache);
                return r;
            }
            ckpt->shard_is_userptr[si] = true;
            uptr_shards++;
        }
    }

    /* Bind overflow experts directly to USERPTR GPU VAs */
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        int32_t si = ckpt->layer_shard_idx[pl];
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
            if (!src->gate_trellis || in_gtt[pl][e]) continue;
            if (si < 0 || !ckpt->shard_is_userptr[si]) {
                ik2_expert_cache_free(cache);
                return -EINVAL;
            }
            const st_file_t *sh = src->shard;
            uint64_t base = ckpt->shard_userptr_bos[si].gpu_va + (uint64_t)sh->data_base_offset;
            ik2_expert_weights_t *ex = &rt->phys_layers[pl].experts[e];
            ex->gate_trellis_va = src->gate_trellis ? (base + src->gate_trellis->data_offset_begin) : 0ull;
            ex->gate_suh_va     = src->gate_suh     ? (base + src->gate_suh->data_offset_begin)     : 0ull;
            ex->gate_svh_va     = src->gate_svh     ? (base + src->gate_svh->data_offset_begin)     : 0ull;
            ex->up_trellis_va   = src->up_trellis   ? (base + src->up_trellis->data_offset_begin)   : 0ull;
            ex->up_suh_va       = src->up_suh       ? (base + src->up_suh->data_offset_begin)       : 0ull;
            ex->up_svh_va       = src->up_svh       ? (base + src->up_svh->data_offset_begin)       : 0ull;
            ex->down_trellis_va = src->down_trellis ? (base + src->down_trellis->data_offset_begin) : 0ull;
            ex->down_suh_va     = src->down_suh     ? (base + src->down_suh->data_offset_begin)     : 0ull;
            ex->down_svh_va     = src->down_svh     ? (base + src->down_svh->data_offset_begin)     : 0ull;
            uptr_experts++;
        }
    }

    /* Permanently seal expert_ptrs_bo with exact GPU VAs for ALL 3,072 experts */
    uint64_t *pt = (uint64_t *)ckpt->expert_ptrs_bo.cpu_ptr;
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        size_t base = (size_t)pl * 9u * (size_t)IK2_NUM_EXPERTS;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            const ik2_expert_weights_t *ex = &rt->phys_layers[pl].experts[e];
            pt[base + 0u * IK2_NUM_EXPERTS + e] = ex->gate_trellis_va;
            pt[base + 1u * IK2_NUM_EXPERTS + e] = ex->gate_suh_va;
            pt[base + 2u * IK2_NUM_EXPERTS + e] = ex->gate_svh_va;
            pt[base + 3u * IK2_NUM_EXPERTS + e] = ex->up_trellis_va;
            pt[base + 4u * IK2_NUM_EXPERTS + e] = ex->up_suh_va;
            pt[base + 5u * IK2_NUM_EXPERTS + e] = ex->up_svh_va;
            pt[base + 6u * IK2_NUM_EXPERTS + e] = ex->down_trellis_va;
            pt[base + 7u * IK2_NUM_EXPERTS + e] = ex->down_suh_va;
            pt[base + 8u * IK2_NUM_EXPERTS + e] = ex->down_svh_va;
            if (ckpt->expert_src[pl][e].gate_trellis &&
                (!ex->gate_trellis_va || !ex->up_trellis_va || !ex->down_trellis_va)) {
                fprintf(stderr, "[ckpt] Hybrid seal incomplete at layer %u expert %u\n", pl, e);
                ik2_expert_cache_free(cache);
                return -EFAULT;
            }
        }
    }

    ckpt->hybrid_resident     = true;
    ckpt->hybrid_gtt_experts  = gtt_count;
    ckpt->hybrid_uptr_experts = uptr_experts;
    for (uint32_t pl = 0; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        bool all_g = true;
        for (uint32_t e = 0; e < IK2_NUM_EXPERTS; ++e) {
            if (!ckpt->expert_src[pl][e].gate_trellis || !in_gtt[pl][e]) { all_g = false; break; }
        }
        ckpt->layer_all_gtt[pl] = all_g;
    }
    ckpt->hybrid_uptr_shards  = uptr_shards;
    return 0;
}

static int df_copy(const st_file_t *st, const char *name, const gfx_bo_t *bo,
                   size_t *off_io, uint64_t *va_out) {
    const st_tensor_t *t = st_find(st, name);
    if (!t) return -ENOENT;
    size_t nb = st_tensor_nbytes(t);
    size_t aligned = align_up(nb, IK2_TENSOR_ALIGN);
    if (*off_io + aligned > bo->size) return -ENOSPC;
    memcpy((uint8_t *)bo->cpu_ptr + *off_io, st_tensor_data(st, t), nb);
    *va_out = bo->gpu_va + (uint64_t)(*off_io);
    *off_io += aligned;
    return 0;
}

static int df_copy_nvfp4(const st_file_t *st, const char *prefix, const gfx_bo_t *bo,
                         size_t *off_io, ik2_nvfp4_lin_t *out) {
    char name[192];
    int r;
    snprintf(name, sizeof(name), "%s.weight", prefix);
    if ((r = df_copy(st, name, bo, off_io, &out->w_va)) != 0) return r;
    snprintf(name, sizeof(name), "%s.weight_scale", prefix);
    if ((r = df_copy(st, name, bo, off_io, &out->s_va)) != 0) return r;
    snprintf(name, sizeof(name), "%s.weight_scale_2", prefix);
    const st_tensor_t *t2 = st_find(st, name);
    if (!t2 || st_tensor_nbytes(t2) < 4u) return -ENOENT;
    memcpy(&out->scale2_bits, st_tensor_data(st, t2), sizeof(uint32_t));
    return 0;
}

int ik2_dflash2_load(ik2_dflash2_ckpt_t *df, gfx_device_t *dev, const char *model_dir) {
    memset(df, 0, sizeof(*df));
    char path[512];
    snprintf(path, sizeof(path), "%s/dflash2/model.safetensors", model_dir);
    if (st_open(&df->st, path) != 0) return -ENOENT;
    df->st_open_ok = true;

    /* Allocate single 256 MiB slab BO for all 5 DFlash2 r4 NVFP4 layers + convs + fc + selector_proj + norms */
    size_t slab_bytes = 256ull * 1024ull * 1024ull;
    int r = gfx_bo_alloc_tiered(dev, slab_bytes, GFX_BO_TIER_WARM_VRAM, &df->bo);
    if (r != 0) { st_close(&df->st); df->st_open_ok = false; return r; }

    size_t off = 0;
    if ((r = df_copy_nvfp4(&df->st, "fc", &df->bo, &off, &df->w.fc)) != 0) goto fail;
    if ((r = df_copy(&df->st, "hidden_norm.weight", &df->bo, &off, &df->w.hidden_norm_va)) != 0) goto fail;
    if ((r = df_copy(&df->st, "norm.weight", &df->bo, &off, &df->w.final_norm_va)) != 0) goto fail;

    /* Load 37th NVFP4 module: candidate_selector.hidden_projection [256, 2304] + mmap codebooks (0 GTT) */
    if (df_copy_nvfp4(&df->st, "candidate_selector.hidden_projection",
                      &df->bo, &off, &df->w.selector_hidden_proj) == 0) {
        const st_tensor_t *tpq  = st_find(&df->st, "candidate_selector.predecessor_codebook");
        const st_tensor_t *tpsc = st_find(&df->st, "candidate_selector.predecessor_codebook_scale");
        const st_tensor_t *tps2 = st_find(&df->st, "candidate_selector.predecessor_codebook_scale_2");
        const st_tensor_t *tsq  = st_find(&df->st, "candidate_selector.successor_codebook");
        const st_tensor_t *tssc = st_find(&df->st, "candidate_selector.successor_codebook_scale");
        const st_tensor_t *tss2 = st_find(&df->st, "candidate_selector.successor_codebook_scale_2");
        if (tpq && tpsc && tps2 && tsq && tssc && tss2 &&
            tpq->ndim == 2 && tpq->shape[1] == 128 && tsq->ndim == 2 && tsq->shape[1] == 128 &&
            tpq->shape[0] == tsq->shape[0]) {
            df->selector_vocab = (uint32_t)tpq->shape[0];
            df->selector_rank  = 256u;
            df->pred_cb_q      = (const uint8_t *)st_tensor_data(&df->st, tpq);
            df->pred_cb_sc     = (const uint8_t *)st_tensor_data(&df->st, tpsc);
            memcpy(&df->pred_cb_sc2, st_tensor_data(&df->st, tps2), sizeof(float));
            df->succ_cb_q      = (const uint8_t *)st_tensor_data(&df->st, tsq);
            df->succ_cb_sc     = (const uint8_t *)st_tensor_data(&df->st, tssc);
            memcpy(&df->succ_cb_sc2, st_tensor_data(&df->st, tss2), sizeof(float));
            df->has_selector   = true;
            /* S1 U02: Zero-copy USERPTR import of DFlash2 safetensors mmap for GPU df2_selector_top16_m (+0 B BOs) */
            if (dev && df->st.mapped && df->st.file_size > 0u &&
                gfx_bo_import_userptr(dev, df->st.mapped, df->st.file_size, &df->selector_userptr_bo) == 0) {
                uint64_t base_va = df->selector_userptr_bo.gpu_va;
                const uint8_t *base_cpu = (const uint8_t *)df->st.mapped;
                df->selector_userptr_valid = true;
                df->w.pred_cb_q_va  = base_va + (uint64_t)(df->pred_cb_q  - base_cpu);
                df->w.pred_cb_sc_va = base_va + (uint64_t)(df->pred_cb_sc - base_cpu);
                df->w.succ_cb_q_va  = base_va + (uint64_t)(df->succ_cb_q  - base_cpu);
                df->w.succ_cb_sc_va = base_va + (uint64_t)(df->succ_cb_sc - base_cpu);
                df->w.selector_vocab = df->selector_vocab;
                float sc2_comb = df->pred_cb_sc2 * df->succ_cb_sc2;
                memcpy(&df->w.selector_sc2_comb_bits, &sc2_comb, sizeof(uint32_t));
            }
        } else {
            memset(&df->w.selector_hidden_proj, 0, sizeof(df->w.selector_hidden_proj));
        }
    }

    for (uint32_t l = 0; l < IK2_DFLASH2_LAYERS; ++l) {
        ik2_dflash2_layer_t *dl = &df->w.layers[l];
        char pfx[128];
        snprintf(pfx, sizeof(pfx), "layers.%u.input_layernorm.weight", l);
        if ((r = df_copy(&df->st, pfx, &df->bo, &off, &dl->in_norm_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.post_attention_layernorm.weight", l);
        if ((r = df_copy(&df->st, pfx, &df->bo, &off, &dl->post_norm_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_norm.weight", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->q_norm_va);
        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_norm.weight", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->k_norm_va);
        snprintf(pfx, sizeof(pfx), "layers.%u.attention_conv.base_kernel", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->attn_conv_base_va);
        snprintf(pfx, sizeof(pfx), "layers.%u.attention_conv.kernel_projection.weight", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->attn_conv_proj_va);
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp_conv.base_kernel", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->mlp_conv_base_va);
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp_conv.kernel_projection.weight", l);
        (void)df_copy(&df->st, pfx, &df->bo, &off, &dl->mlp_conv_proj_va);

        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->q_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->k_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.v_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->v_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.o_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->o_proj)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.gate_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->gate_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.up_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->up_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "layers.%u.mlp.down_proj", l);
        if ((r = df_copy_nvfp4(&df->st, pfx, &df->bo, &off, &dl->down_proj)) != 0) goto fail;
    }

    if (!df->has_selector) {
        st_close(&df->st);
        df->st_open_ok = false;
    }
    df->w.loaded = true;
    return 0;

fail:
    ik2_dflash2_free(df);
    return r;
}

void ik2_dflash2_free(ik2_dflash2_ckpt_t *df) {
    if (df->selector_userptr_valid) {
        gfx_bo_free(&df->selector_userptr_bo);
        df->selector_userptr_valid = false;
    }
    if (df->st_open_ok) {
        st_close(&df->st);
        df->st_open_ok = false;
    }
    gfx_bo_free(&df->bo);
    memset(df, 0, sizeof(*df));
}

int ik2_checkpoint_stage_top8(const ik2_checkpoint_t *ckpt, ik2_runtime_t *rt,
                              uint32_t pl, const uint32_t top8_ids[IK2_TOP_K],
                              const gfx_bo_t *stage_bo) {
    if (pl >= IK2_NUM_PHYS_LAYERS || !stage_bo || !stage_bo->cpu_ptr) return -EINVAL;
    size_t off = 0;
    for (uint32_t slot = 0; slot < IK2_TOP_K; ++slot) {
        uint32_t e = top8_ids[slot] % IK2_NUM_EXPERTS;
        const ik2_expert_src_t *src = &ckpt->expert_src[pl][e];
        ik2_expert_weights_t *dst = &rt->phys_layers[pl].experts[e];
        int r;
        if ((r = stage_copy(src->shard, src->gate_trellis, 8, stage_bo, &off, &dst->gate_trellis_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->gate_suh,     0, stage_bo, &off, &dst->gate_suh_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->gate_svh,     0, stage_bo, &off, &dst->gate_svh_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->up_trellis,   8, stage_bo, &off, &dst->up_trellis_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->up_suh,       0, stage_bo, &off, &dst->up_suh_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->up_svh,       0, stage_bo, &off, &dst->up_svh_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->down_trellis, 8, stage_bo, &off, &dst->down_trellis_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->down_suh,     0, stage_bo, &off, &dst->down_suh_va)) != 0) return r;
        if ((r = stage_copy(src->shard, src->down_svh,     0, stage_bo, &off, &dst->down_svh_va)) != 0) return r;
    }
    return 0;
}

void ik2_checkpoint_free(ik2_checkpoint_t *ckpt) {
    if (!ckpt->mock_cpu_mode) {
        gfx_bo_free(&ckpt->shortlist_bo);
        gfx_bo_free(&ckpt->expert_ptrs_bo);
        for (size_t i = 0; i < ckpt->num_shards; ++i) {
            if (ckpt->shard_is_userptr[i]) {
                gfx_bo_free(&ckpt->shard_userptr_bos[i]);
            }
        }
        if (ckpt->gpu_bos) {
            for (size_t i = 0; i < ckpt->num_bos; ++i) {
                gfx_bo_free(&ckpt->gpu_bos[i]);
            }
        }
    } else {
        free(ckpt->shortlist_ids_cpu);
    }
    free(ckpt->gpu_bos);
    for (size_t i = 0; i < ckpt->num_shards; ++i) {
        st_close(&ckpt->shards[i]);
    }
    memset(ckpt, 0, sizeof(*ckpt));
}

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32) */
static uint32_t ik2_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

int ik2_load_nvfp4_calib(ik2_nvfp4_calib_t *cal, const char *path) {
    if (!cal || !path || !path[0]) return -EINVAL;
    memset(cal, 0, sizeof(*cal));
    for (uint32_t pl = 0u; pl < IK2_NUM_PHYS_LAYERS; ++pl) {
        for (int m = 0; m < 6; ++m) {
            cal->repack_gs[pl][m]  = 1.0f / 256.0f;
            cal->clip_alpha[pl][m] = 1.0f;
            cal->rms_match[pl][m]  = 1.0f;
        }
    }
    cal->lm_repack_gs  = 1.0f / 256.0f;
    cal->lm_clip_alpha = 1.0f;
    cal->lm_rms_match  = 1.0f;

    FILE *fp = fopen(path, "rb");
    if (!fp) return -errno;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz = ftell(fp);
    if (fsz < 32l || fsz > (16l * 1024l * 1024l)) { fclose(fp); return -EINVAL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -ENOMEM; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -EIO;
    }
    fclose(fp);

    static const uint8_t k_magic[8] = { 'I', 'K', '2', 'L', 'H', '0', '1', '\0' };
    uint32_t ver = 0u, n_ent = 0u, n_seq = 0u, flags = 0u, crc = 0u;
    memcpy(&ver,   buf + 8,  4);
    memcpy(&n_ent, buf + 12, 4);
    memcpy(&n_seq, buf + 16, 4);
    memcpy(&flags, buf + 20, 4);
    memcpy(&crc,   buf + 24, 4);

    if (memcmp(buf, k_magic, 8) != 0 || ver != 1u ||
        (size_t)fsz != 32u + (size_t)n_ent * 24u) {
        free(buf);
        return -EBADMSG;
    }
    if (ik2_crc32_ieee(buf + 32u, (size_t)n_ent * 24u) != crc) {
        free(buf);
        return -EBADMSG;
    }

    for (uint32_t i = 0u; i < n_ent; ++i) {
        const uint8_t *e = buf + 32u + (size_t)i * 24u;
        uint32_t pl = 0u, mid = 0u;
        float gs = 0.0f, alpha = 1.0f, rms_m = 1.0f;
        memcpy(&pl,    e + 0,  4);
        memcpy(&mid,   e + 4,  4);
        memcpy(&gs,    e + 8,  4);
        memcpy(&alpha, e + 12, 4);
        memcpy(&rms_m, e + 16, 4);
        if (!(gs > 0.0f && gs < 16.0f)) gs = 1.0f / 256.0f;
        if (!(alpha >= 0.5f && alpha <= 1.0f)) alpha = 1.0f;
        if (!(rms_m >= 0.85f && rms_m <= 1.15f)) rms_m = 1.0f;

        if (pl == 0xFFFFFFFFu && mid == 0u) {
            cal->lm_repack_gs  = gs;
            cal->lm_clip_alpha = alpha;
            cal->lm_rms_match  = rms_m;
            cal->has_lm        = true;
        } else if (pl < IK2_NUM_PHYS_LAYERS && mid < 6u) {
            cal->repack_gs[pl][mid]  = gs;
            cal->clip_alpha[pl][mid] = alpha;
            cal->rms_match[pl][mid]  = rms_m;
            cal->has_mat[pl][mid]    = true;
        }
    }
    free(buf);
    cal->loaded      = true;
    cal->num_entries = n_ent;
    cal->num_seqs    = n_seq;
    cal->flags       = flags;
    return 0;
}

int ik2_load_draft_vocab_sidecar(const char *path, uint32_t max_vocab,
                                 uint32_t **ids_out, uint32_t *count_out,
                                 uint32_t *pinned_cjk_out) {
    if (!path || !ids_out || !count_out) return -EINVAL;
    *ids_out = NULL;
    *count_out = 0u;
    if (pinned_cjk_out) *pinned_cjk_out = 0u;

    FILE *fp = fopen(path, "rb");
    if (!fp) return -errno;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz = ftell(fp);
    if (fsz < 32l || fsz > (8l * 1024l * 1024l)) { fclose(fp); return -EINVAL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return -ENOMEM; }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -EIO;
    }
    fclose(fp);

    static const uint8_t k_magic[8] = { 'I', 'K', '2', 'D', 'V', '0', '1', '\0' };
    uint32_t ver = 0u, vsz = 0u, sl_sz = 0u, p_cjk = 0u, p_sb = 0u, crc = 0u;
    memcpy(&ver,   buf + 8,  4);
    memcpy(&vsz,   buf + 12, 4);
    memcpy(&sl_sz, buf + 16, 4);
    memcpy(&p_cjk, buf + 20, 4);
    memcpy(&p_sb,  buf + 24, 4);
    memcpy(&crc,   buf + 28, 4);
    (void)p_sb;

    if (memcmp(buf, k_magic, 8) != 0 || ver != 1u || sl_sz == 0u ||
        (size_t)fsz != 32u + (size_t)sl_sz * sizeof(uint32_t)) {
        free(buf);
        return -EBADMSG;
    }
    if (ik2_crc32_ieee(buf + 32u, (size_t)sl_sz * sizeof(uint32_t)) != crc) {
        free(buf);
        return -EBADMSG;
    }
    uint32_t bound = (max_vocab > 0u) ? max_vocab : vsz;
    uint32_t *ids = (uint32_t *)malloc((size_t)sl_sz * sizeof(uint32_t));
    if (!ids) { free(buf); return -ENOMEM; }
    memcpy(ids, buf + 32u, (size_t)sl_sz * sizeof(uint32_t));
    free(buf);

    for (uint32_t i = 0u; i < sl_sz; ++i) {
        if (bound > 0u && ids[i] >= bound) {
            free(ids);
            return -ERANGE;
        }
    }
    *ids_out = ids;
    *count_out = sl_sz;
    if (pinned_cjk_out) *pinned_cjk_out = p_cjk;
    return 0;
}

int ik2_checkpoint_override_shortlist(ik2_checkpoint_t *ckpt, gfx_device_t *dev,
                                      ik2_runtime_t *rt, const uint32_t *ids, uint32_t count) {
    if (!ckpt || !rt || !ids || count == 0u) return -EINVAL;
    size_t nbytes = (size_t)count * sizeof(uint32_t);
    if (ckpt->mock_cpu_mode || !dev) {
        uint32_t *cp = (uint32_t *)malloc(nbytes);
        if (!cp) return -ENOMEM;
        memcpy(cp, ids, nbytes);
        free(ckpt->shortlist_ids_cpu);
        ckpt->shortlist_ids_cpu = cp;
        ckpt->shortlist_size    = count;
        rt->shortlist_size      = count;
        return 0;
    }
    gfx_bo_t new_bo = {0};
    if (gfx_bo_alloc(dev, nbytes, false, &new_bo) != 0) return -ENOMEM;
    memcpy(new_bo.cpu_ptr, ids, nbytes);
    gfx_bo_free(&ckpt->shortlist_bo);
    ckpt->shortlist_bo      = new_bo;
    ckpt->shortlist_ids_cpu = (uint32_t *)ckpt->shortlist_bo.cpu_ptr;
    ckpt->shortlist_size    = count;
    rt->shortlist_ids_va    = ckpt->shortlist_bo.gpu_va;
    rt->shortlist_size      = count;
    return 0;
}
