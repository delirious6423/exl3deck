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
#define PKT3_EVENT_WRITE                      0x46u
#define PKT3_ACQUIRE_MEM                      0x58u
#define PKT3_SET_SH_REG                       0x76u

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
} gfx_bo_t;

typedef struct {
    int       drm_fd;
    void     *dev_handle;
    void     *ctx_handle;
    uint32_t  raw_ctx_id;
    uint32_t  family_id;
    uint32_t  chip_external_rev;
    uint32_t  cu_active_number;
    bool      kfd_available;
    void     *cached_bo_list;
    void    **cached_bo_handles;
    size_t    cached_bo_count;
    uint64_t  cached_bo_gen;
} gfx_device_t;

typedef struct {
    uint32_t *dwords;
    size_t    count;
    size_t    capacity;
    bool      overflow;
    bool      state_init;
    uint64_t  last_entry_va;
    uint32_t  last_rsrc1;
    uint32_t  last_rsrc2;
    uint32_t  last_bx;
    uint32_t  last_by;
    uint32_t  last_bz;
} pm4_ib_t;

typedef struct {
    gfx_bo_t  code_bo;
    uint64_t  code_offset;
    uint32_t  vgprs;
    uint32_t  sgprs;
    uint32_t  user_sgprs;
    uint32_t  lds_bytes;
    bool      needs_tgid_y;
} gfx_kernel_t;

int  gfx_device_open(gfx_device_t *dev, const char *render_node);
void gfx_device_close(gfx_device_t *dev);
bool gfx_probe_kfd(void);

int  gfx_bo_alloc(gfx_device_t *dev, size_t size, bool executable, gfx_bo_t *out);
int  gfx_bo_import_userptr(gfx_device_t *dev, void *cpu_ptr, size_t size, gfx_bo_t *out);
void gfx_bo_free(gfx_bo_t *bo);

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
void pm4_cs_full_flush_and_acquire(pm4_ib_t *ib);
void pm4_dispatch_kernel(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         const uint32_t *user_data, uint32_t num_user_dwords);
void pm4_dispatch_kernel_nobarrier(pm4_ib_t *ib, const gfx_kernel_t *k,
                                   uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                   const uint32_t *user_data, uint32_t num_user_dwords);

int  gfx_submit_and_wait(gfx_device_t *dev, gfx_bo_t *ib_bo, const pm4_ib_t *ib,
                         gfx_bo_t **resources, size_t num_resources,
                         double *elapsed_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* AMDGPU_PM4_H */
