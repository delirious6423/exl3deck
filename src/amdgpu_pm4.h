/*
 * amdgpu_pm4.h — Bare-metal libdrm_amdgpu PM4 compute harness for RDNA 2 (gfx1033)
 * Rev 2: Applies GFX10 RSRC1/RSRC2, CS_PARTIAL_FLUSH, GCR_CNTL, and IB overflow fixes.
 */

#ifndef AMDGPU_PM4_H
#define AMDGPU_PM4_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* RDNA 2 (gfx1033) SH register offsets (word offsets from 0x2C00 base) */
#define R_00B800_COMPUTE_DISPATCH_INITIATOR   0x2E00u
#define R_00B804_COMPUTE_DIM_X                0x2E01u
#define R_00B808_COMPUTE_DIM_Y                0x2E02u
#define R_00B80C_COMPUTE_DIM_Z                0x2E03u
#define R_00B810_COMPUTE_START_X              0x2E04u
#define R_00B814_COMPUTE_START_Y              0x2E05u
#define R_00B818_COMPUTE_START_Z              0x2E06u
#define R_00B81C_COMPUTE_NUM_THREAD_X         0x2E07u
#define R_00B820_COMPUTE_NUM_THREAD_Y         0x2E08u
#define R_00B824_COMPUTE_NUM_THREAD_Z         0x2E09u
#define R_00B830_COMPUTE_PGM_LO               0x2E0Cu
#define R_00B834_COMPUTE_PGM_HI               0x2E0Du
#define R_00B848_COMPUTE_PGM_RSRC1            0x2E12u
#define R_00B84C_COMPUTE_PGM_RSRC2            0x2E13u
#define R_00B854_COMPUTE_RESOURCE_LIMITS      0x2E15u
#define R_00B8A0_COMPUTE_PGM_RSRC3            0x2E28u
#define R_00B900_COMPUTE_USER_DATA_0          0x2E40u

/* PM4 Type-3 opcodes */
#define PKT3_NOP                              0x10u
#define PKT3_DISPATCH_DIRECT                  0x15u
#define PKT3_COND_EXEC                        0x22u
#define PKT3_COPY_DATA                        0x40u
#define PKT3_EVENT_WRITE                      0x46u
#define PKT3_ACQUIRE_MEM                      0x58u
#define PKT3_SET_SH_REG                       0x76u

/* COPY_DATA flags: GPU 64-bit timestamp (src=9) -> TC/GL2 memory (dst=5), 64-bit (count=1) */
#define COPY_DATA_TIMESTAMP_TO_MEMORY_64      (9u | (5u << 8) | (1u << 16))

/* GFX10 COMPUTE_RESOURCE_LIMITS wave distribution bits */
#define S_00B854_SIMD_DEST_CNTL(x)            (((uint32_t)(x) & 1u) << 22)
#define S_00B854_FORCE_SIMD_DIST(x)           (((uint32_t)(x) & 1u) << 23)

/* GFX10 code BO tail padding: 384 bytes of s_code_end (0xbf9f0000) */
#define GFX10_CODE_END_PADDING_BYTES          384u
#define GFX10_S_CODE_END_INSN                 0xbf9f0000u

#define PM4_TYPE3_HEADER(op, count_minus_1) \
    ((3u << 30) | (((uint32_t)(count_minus_1) & 0x3FFFu) << 16) | (((uint32_t)(op) & 0xFFu) << 8) | (1u << 1))

/* Compute dispatch initiator bits (gfx1033 Wave32) */
#define S_00B800_COMPUTE_SHADER_EN(x)         (((uint32_t)(x) & 1u) << 0)
#define S_00B800_FORCE_START_AT_000(x)        (((uint32_t)(x) & 1u) << 2)
#define S_00B800_ORDER_MODE(x)                (((uint32_t)(x) & 1u) << 6)
#define S_00B800_CS_W32_EN(x)                 (((uint32_t)(x) & 1u) << 15)

/*
 * COMPUTE_PGM_RSRC1 for GFX10 / RDNA 2 (gfx1033, Wave32):
 *   - VGPRS [5:0]: granularity 8 VGPRs in Wave32 (guarded against vgprs == 0)
 *   - SGPRS [9:6]: reserved 0 on GFX10 (128 SGPRs always allocated)
 *   - FLOAT_MODE [19:12]: 0xC0 -> preserve FP16/FP64 denormals
 *   - DX10_CLAMP [21], MEM_ORDERED [30], FWD_PROGRESS [31]
 */
#define RSRC1_MEM_ORDERED_BIT (1u << 30)
#define RSRC1_WGP_MODE_BIT    (1u << 29)

#define RSRC1_GFX1033(vgprs, sgprs) \
    ((void)(sgprs), \
     (((vgprs) > 0u ? (((((uint32_t)(vgprs) + 7u) / 8u) - 1u) & 0x3Fu) : 0u) | \
      (0xC0u << 12) | (1u << 21) | (1u << 30) | (1u << 31)))

/* COMPUTE_PGM_RSRC2 helper with TIDIG_COMP_CNT [12:11] */
#define RSRC2_GFX1033(user_sgprs, lds_bytes, tgid_x, tgid_y, tgid_z, tidig_comp_cnt) \
    ((((uint32_t)(user_sgprs) & 0x1Fu) << 1) | \
     (((uint32_t)(tgid_x) & 1u) << 7) | \
     (((uint32_t)(tgid_y) & 1u) << 8) | \
     (((uint32_t)(tgid_z) & 1u) << 9) | \
     (((uint32_t)(tidig_comp_cnt) & 3u) << 11) | \
     (((((uint32_t)(lds_bytes) + 511u) / 512u) & 0x1FFu) << 15))

typedef struct {
    void     *bo_handle;
    void     *va_handle;
    uint64_t  gpu_va;
    void     *cpu_ptr;
    size_t    size;
    uint32_t  kms_handle;
    int       drm_fd;
    bool      is_userptr;
    bool      in_vram;
} gfx_bo_t;

struct gfx_sparse_kv_s;

#define PM4_BO_LIST_CACHE_SLOTS 4u

typedef struct {
    void     *bo_list;
    void    **bo_handles;
    size_t    bo_count;
    uint64_t  bo_gen;
    uint64_t  lru;
} pm4_bo_list_cache_entry_t;

typedef struct {
    int       drm_fd;
    void     *dev_handle;
    void     *ctx_handle;
    uint32_t  raw_ctx_id;
    uint32_t  family_id;
    uint32_t  chip_external_rev;
    uint32_t  cu_active_number;
    uint32_t  gpu_counter_freq_khz;
    bool      kfd_available;
    int       ctx_priority;
    pm4_bo_list_cache_entry_t bo_list_cache[PM4_BO_LIST_CACHE_SLOTS];
    uint64_t  bo_list_lru_tick;
    uint64_t  vram_total_bytes;
    uint64_t  vram_free_bytes;
    uint64_t  vram_budget_bytes;
    struct gfx_sparse_kv_s *attached_sparse_kv;
} gfx_device_t;

/* Hardware PM4 timestamp profiler (--profile-pm4) */
#define PM4_PROF_EV_IB_START      0u
#define PM4_PROF_EV_DISPATCH_END  1u
#define PM4_PROF_EV_FLUSH_END     2u
#define PM4_PROF_EV_BARRIER_END   3u
#define PM4_PROF_EV_IB_END        4u

typedef struct {
    gfx_bo_t     ts_bo;            /* GTT BO holding uint64_t timestamps[max_events] */
    uint8_t     *ev_types;         /* CPU array[max_events]: PM4_PROF_EV_* */
    const char **ev_tags;          /* Optional CPU array[max_events] */
    uint32_t     max_events;
    uint32_t     num_events;
    uint32_t     counter_freq_khz;
    bool         enabled;
} pm4_profiler_t;

typedef struct {
    uint32_t *dwords;
    size_t    count;
    size_t    capacity;
    bool      overflow;
    bool      state_init;
    uint64_t  last_entry_va;
    uint32_t  last_rsrc1;
    uint32_t  last_rsrc2;
    uint32_t  last_res_limits;
    uint32_t  last_bx;
    uint32_t  last_by;
    uint32_t  last_bz;
    uint32_t  last_user_data_offset;
    uint32_t  last_dispatch_offset;
    pm4_profiler_t *prof;
} pm4_ib_t;

typedef struct {
    gfx_bo_t  code_bo;
    uint64_t  code_offset;
    uint32_t  vgprs;
    uint32_t  sgprs;
    uint32_t  user_sgprs;
    uint32_t  lds_bytes;
    uint32_t  rsrc1_xor_mask; /* Optional RSRC1 bit toggles (e.g. MEM_ORDERED=0, WGP_MODE=1) */
    bool      needs_tgid_y;
    char      name[64];   /* ELF symbol, used as PM4 profiler tag */
} gfx_kernel_t;

/* AMDGPU compute context priority (matches AMDGPU_CTX_PRIORITY_*) */
#define GFX_CTX_PRIO_VERY_LOW (-1023)
#define GFX_CTX_PRIO_LOW      (-512)
#define GFX_CTX_PRIO_NORMAL   (0)
#define GFX_CTX_PRIO_HIGH     (512)

static inline int gfx_parse_priority(const char *s) {
    if (!s || !s[0]) return GFX_CTX_PRIO_LOW;
    if (s[0] == 'v' || s[0] == 'V') return GFX_CTX_PRIO_VERY_LOW;
    if ((s[0] == 'h' || s[0] == 'H') && (s[1] == 'i' || s[1] == 'I')) return GFX_CTX_PRIO_HIGH;
    if ((s[0] == 'n' || s[0] == 'N') && (s[1] == 'o' || s[1] == 'O')) return GFX_CTX_PRIO_NORMAL;
    return GFX_CTX_PRIO_LOW;
}
static inline const char *gfx_priority_name(int prio) {
    if (prio >= GFX_CTX_PRIO_HIGH)     return "high";
    if (prio <= GFX_CTX_PRIO_VERY_LOW) return "very_low";
    if (prio <= GFX_CTX_PRIO_LOW)      return "low";
    return "normal";
}
int  gfx_device_open_ex(gfx_device_t *dev, const char *render_node, int priority);
int  gfx_device_open(gfx_device_t *dev, const char *render_node);
void gfx_device_close(gfx_device_t *dev);
bool gfx_probe_kfd(void);
int  gfx_query_reset_state(gfx_device_t *dev, uint64_t *flags_out);

/* P2/P4 S7 + S1 U07: Hot-first UMA VRAM tiering flags (always preserves Gamescope VRAM headroom) */
#define GFX_BO_TIER_GTT           0u
#define GFX_BO_TIER_EXEC          (1u << 0)
#define GFX_BO_TIER_HOT_VRAM      (1u << 1) /* reserve >= 128 MiB Gamescope VRAM headroom */
#define GFX_BO_TIER_WARM_VRAM     (1u << 2) /* reserve >= 384 MiB so hotter kv/scratch win VRAM first */
#define GFX_BO_TIER_NO_CPU_ACCESS (1u << 3) /* GPU-only BO: AMDGPU_GEM_CREATE_NO_CPU_ACCESS, no CPU mmap */

/* P2 S7 + Stage 5 (U22): Sparse GPUVM SlabTokens=1024 Full-Attn KV
 * (16.5 MiB/slab FP8 or 6.25 MiB/slab 3.125-bpe aged across 8 full-attn layers) */
#define GFX_SPARSE_KV_SLAB_TOKENS       1024u
#define GFX_SPARSE_KV_MAX_SLABS         256u
#define GFX_SPARSE_KV_AGED_CODES_BYTES  (GFX_SPARSE_KV_SLAB_TOKENS * 8u * 48u) /* 393,216 B per K or V */
#define GFX_SPARSE_KV_AGED_SCALE_BYTES  (GFX_SPARSE_KV_SLAB_TOKENS * 8u * 2u)  /* 16,384 B per K or V */
#define GFX_SPARSE_KV_AGED_LAYER_BYTES  (2u * (GFX_SPARSE_KV_AGED_CODES_BYTES + GFX_SPARSE_KV_AGED_SCALE_BYTES)) /* 819,200 B */
#define GFX_SPARSE_KV_AGED_SLAB_BYTES   (8u * GFX_SPARSE_KV_AGED_LAYER_BYTES)  /* 6,553,600 B = 6.25 MiB */
#define IK2_ERR_MEM_PRESSURE            (-10507)

typedef struct gfx_sparse_kv_s {
    void     *dev_handle;
    void     *va_handle;
    uint64_t  base_va;
    size_t    total_va_bytes;
    uint32_t  num_full_layers;
    uint32_t  num_kv_heads;
    uint32_t  head_dim;
    uint32_t  max_ctx_aligned;
    uint32_t  slab_tokens;
    uint32_t  max_slabs;
    uint32_t  num_slabs;
    size_t    k_layer_bytes;
    size_t    s_layer_bytes;
    size_t    layer_va_stride;
    size_t    slab_bo_bytes;
    gfx_bo_t  slabs[GFX_SPARSE_KV_MAX_SLABS];
    void     *slab_cpus[GFX_SPARSE_KV_MAX_SLABS];
    /* Stage 5 (U22): 3.125-bpe aged slab BOs (6.25 MiB/slab vs 16.5 MiB/slab FP8) */
    size_t    aged_slab_bo_bytes;
    gfx_bo_t  aged_slabs[GFX_SPARSE_KV_MAX_SLABS];
    void     *aged_slab_cpus[GFX_SPARSE_KV_MAX_SLABS];
    uint8_t   slab_is_aged[GFX_SPARSE_KV_MAX_SLABS];
    uint32_t  num_aged_slabs;
    size_t    gtt_safe_total_bytes;
    bool      enforce_mem_gate;
} gfx_sparse_kv_t;

int  gfx_bo_alloc_tiered(gfx_device_t *dev, size_t size, uint32_t tier_flags, gfx_bo_t *out);
int  gfx_bo_alloc(gfx_device_t *dev, size_t size, bool executable, gfx_bo_t *out);
int  gfx_bo_import_userptr(gfx_device_t *dev, void *cpu_ptr, size_t size, gfx_bo_t *out);
void gfx_bo_free(gfx_bo_t *bo);
int64_t gfx_bo_active_count(void);

int  gfx_sparse_kv_init(gfx_device_t *dev, uint32_t num_full_layers,
                        uint32_t num_kv_heads, uint32_t head_dim,
                        uint32_t max_ctx, uint32_t initial_tokens,
                        gfx_sparse_kv_t *out);
int  gfx_sparse_kv_ensure(gfx_sparse_kv_t *skv, gfx_device_t *dev, uint32_t req_tokens);
int  gfx_sparse_kv_ensure_safe(gfx_sparse_kv_t *skv, gfx_device_t *dev, uint32_t req_tokens);
int  gfx_sparse_kv_alloc_aged_slab(gfx_sparse_kv_t *skv, gfx_device_t *dev, uint32_t slab_idx);
void gfx_sparse_kv_release_fp8_slab(gfx_sparse_kv_t *skv, uint32_t slab_idx);
int  gfx_sparse_kv_ensure_fp8_slab(gfx_sparse_kv_t *skv, gfx_device_t *dev, uint32_t slab_idx);
size_t gfx_sparse_kv_live_bytes(const gfx_sparse_kv_t *skv);
void gfx_sparse_kv_free(gfx_sparse_kv_t *skv);

int  pm4_profiler_init(gfx_device_t *dev, pm4_profiler_t *prof, uint32_t max_events);
void pm4_profiler_free(pm4_profiler_t *prof);
void pm4_profiler_reset(pm4_profiler_t *prof);
void pm4_ib_attach_profiler(pm4_ib_t *ib, pm4_profiler_t *prof);
void pm4_ib_attach_active_profiler(pm4_ib_t *ib);
void pm4_emit_timestamp(pm4_ib_t *ib, uint64_t dst_gpu_va);
void pm4_profiler_record(pm4_ib_t *ib, uint8_t ev_type, const char *tag);
void pm4_profiler_print_summary(const pm4_profiler_t *prof, const char *label);

int  gfx_kernel_load_bin(gfx_device_t *dev, const char *bin_path,
                         uint32_t vgprs, uint32_t sgprs,
                         uint32_t user_sgprs, uint32_t lds_bytes,
                         gfx_kernel_t *out);
int  gfx_kernel_load_elf(gfx_device_t *dev, const char *elf_path,
                         const char *sym_name,
                         uint32_t vgprs, uint32_t sgprs,
                         uint32_t user_sgprs, uint32_t lds_bytes,
                         gfx_kernel_t *out);
void gfx_kernel_free(gfx_kernel_t *k);

void pm4_ib_init(pm4_ib_t *ib, uint32_t *backing, size_t cap_dwords);
void pm4_set_sh_reg(pm4_ib_t *ib, uint32_t reg_offset, const uint32_t *vals, uint32_t n);
void pm4_cs_partial_flush_and_acquire(pm4_ib_t *ib);
void pm4_cs_partial_flush_vmem(pm4_ib_t *ib);
void pm4_cs_partial_flush_gl2_wb(pm4_ib_t *ib);
void pm4_cs_full_flush_and_acquire(pm4_ib_t *ib);
void pm4_emit_cond_exec(pm4_ib_t *ib, uint64_t cond_gpu_va, uint32_t exec_count_dwords);
size_t pm4_emit_cond_exec_begin(pm4_ib_t *ib, uint64_t cond_gpu_va);
void pm4_emit_cond_exec_end(pm4_ib_t *ib, size_t count_dw_offset);
void pm4_dispatch_kernel(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         const uint32_t *user_data, uint32_t num_user_dwords);
void pm4_dispatch_kernel_vmem(pm4_ib_t *ib, const gfx_kernel_t *k,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const uint32_t *user_data, uint32_t num_user_dwords);
void pm4_dispatch_kernel_nobarrier(pm4_ib_t *ib, const gfx_kernel_t *k,
                                   uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                   const uint32_t *user_data, uint32_t num_user_dwords);

/* Retained-IB Replay slot-patch helpers (Task 5A) */
static inline uint32_t pm4_ib_last_user_data_dw(const pm4_ib_t *ib) {
    return ib->last_user_data_offset;
}
static inline uint32_t pm4_ib_last_dispatch_dw(const pm4_ib_t *ib) {
    return ib->last_dispatch_offset;
}
static inline void pm4_ib_patch_u32(pm4_ib_t *ib, uint32_t dw_offset, uint32_t val) {
    if (ib && ib->dwords && dw_offset < ib->count) {
        ib->dwords[dw_offset] = val;
    }
}
static inline void pm4_ib_patch_u64(pm4_ib_t *ib, uint32_t dw_offset, uint64_t val) {
    if (ib && ib->dwords && (size_t)dw_offset + 1u < ib->count) {
        ib->dwords[dw_offset]      = (uint32_t)(val & 0xFFFFFFFFu);
        ib->dwords[dw_offset + 1u] = (uint32_t)(val >> 32);
    }
}
static inline void pm4_ib_invalidate_state_cache(pm4_ib_t *ib) {
    if (ib) ib->state_init = false;
}

int  gfx_submit_and_wait(gfx_device_t *dev, gfx_bo_t *ib_bo, const pm4_ib_t *ib,
                         gfx_bo_t **resources, size_t num_resources,
                         double *elapsed_ms_out);

/* Wave-5.5: Non-blocking async sub-IB slice submission & fence wait (Gamescope 90Hz pacing) */
int  gfx_submit_slice_async(gfx_device_t *dev, gfx_bo_t *ib_bo,
                            uint32_t offset_dw, uint32_t count_dw, bool is_final,
                            gfx_bo_t **resources, size_t num_resources,
                            uint64_t *fence_seq_out);
int  gfx_wait_fence(gfx_device_t *dev, uint64_t fence_seq, double *elapsed_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* AMDGPU_PM4_H */
