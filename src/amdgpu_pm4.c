/*
 * amdgpu_pm4.c — Bare-metal libdrm_amdgpu PM4 compute harness for RDNA 2 (gfx1033)
 * Rev 2: Fixes >4 GB BO alignment truncation, GFX10 CS_PARTIAL_FLUSH + GCR_CNTL,
 *        SH register resets, double-close safety, and IB overflow guard.
 */

#define _POSIX_C_SOURCE 200809L
#include "amdgpu_pm4.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <xf86drm.h>
#include <libdrm/amdgpu.h>
#include <libdrm/amdgpu_drm.h>

static uint64_t g_bo_free_gen = 1;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

bool gfx_probe_kfd(void) {
    int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
        close(fd);
        return true;
    }
    return false;
}

int gfx_device_open(gfx_device_t *dev, const char *render_node) {
    memset(dev, 0, sizeof(*dev));
    dev->drm_fd = -1;

    const char *path = render_node ? render_node : "/dev/dri/renderD128";
    dev->drm_fd = open(path, O_RDWR | O_CLOEXEC);
    if (dev->drm_fd < 0) {
        fprintf(stderr, "[pm4] failed to open %s: %s\n", path, strerror(errno));
        return -1;
    }

    uint32_t major = 0, minor = 0;
    amdgpu_device_handle handle = NULL;
    int r = amdgpu_device_initialize(dev->drm_fd, &major, &minor, &handle);
    if (r) {
        fprintf(stderr, "[pm4] amdgpu_device_initialize failed: %d\n", r);
        close(dev->drm_fd);
        dev->drm_fd = -1;
        return r;
    }
    dev->dev_handle = handle;

    amdgpu_context_handle ctx = NULL;
    r = amdgpu_cs_ctx_create(handle, &ctx);
    if (r) {
        fprintf(stderr, "[pm4] amdgpu_cs_ctx_create failed: %d\n", r);
        amdgpu_device_deinitialize(handle);
        dev->dev_handle = NULL;
        close(dev->drm_fd);
        dev->drm_fd = -1;
        return r;
    }
    dev->ctx_handle = ctx;

    union drm_amdgpu_ctx raw_ctx;
    memset(&raw_ctx, 0, sizeof(raw_ctx));
    raw_ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    if (drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_CTX, &raw_ctx, sizeof(raw_ctx)) == 0) {
        dev->raw_ctx_id = raw_ctx.out.alloc.ctx_id;
    } else {
        fprintf(stderr, "[pm4] warning: AMDGPU_CTX_OP_ALLOC_CTX failed (errno=%d); raw USERPTR CS disabled\n", errno);
        dev->raw_ctx_id = 0;
    }

    struct amdgpu_gpu_info info;
    memset(&info, 0, sizeof(info));
    if (amdgpu_query_gpu_info(handle, &info) == 0) {
        dev->family_id = info.family_id;
        dev->chip_external_rev = info.chip_external_rev;
        dev->cu_active_number = info.cu_active_number;
    }
    dev->kfd_available = gfx_probe_kfd();

    fprintf(stderr, "[pm4] opened %s (DRM %u.%u, family=0x%x, rev=0x%x, CUs=%u, /dev/kfd=%s)\n",
            path, major, minor, dev->family_id, dev->chip_external_rev,
            dev->cu_active_number, dev->kfd_available ? "yes" : "no");
    return 0;
}

void gfx_device_close(gfx_device_t *dev) {
    if (dev->cached_bo_list) {
        amdgpu_bo_list_destroy((amdgpu_bo_list_handle)dev->cached_bo_list);
        dev->cached_bo_list = NULL;
    }
    if (dev->cached_bo_handles) {
        free(dev->cached_bo_handles);
        dev->cached_bo_handles = NULL;
        dev->cached_bo_count = 0;
    }
    if (dev->drm_fd >= 0 && dev->raw_ctx_id != 0) {
        union drm_amdgpu_ctx raw_ctx;
        memset(&raw_ctx, 0, sizeof(raw_ctx));
        raw_ctx.in.op = AMDGPU_CTX_OP_FREE_CTX;
        raw_ctx.in.ctx_id = dev->raw_ctx_id;
        (void)drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_CTX, &raw_ctx, sizeof(raw_ctx));
        dev->raw_ctx_id = 0;
    }
    if (dev->ctx_handle) {
        amdgpu_cs_ctx_free((amdgpu_context_handle)dev->ctx_handle);
        dev->ctx_handle = NULL;
    }
    if (dev->dev_handle) {
        amdgpu_device_deinitialize((amdgpu_device_handle)dev->dev_handle);
        dev->dev_handle = NULL;
    }
    if (dev->drm_fd >= 0) {
        close(dev->drm_fd);
        dev->drm_fd = -1;
    }
}

int gfx_bo_alloc(gfx_device_t *dev, size_t size, bool executable, gfx_bo_t *out) {
    memset(out, 0, sizeof(*out));
    if (size == 0 || size > SIZE_MAX - (size_t)4095u) {
        return -EINVAL;
    }

    /* P0 Hugepage TLB: align BOs >= 2 MiB to 2 MiB physical & GPU VA (graceful fallback to 4 KiB) */
    const size_t huge_align = (size_t)2u * 1024u * 1024u;
    size_t align = (!executable && size >= huge_align && size <= SIZE_MAX - (huge_align - 1u))
                       ? huge_align : (size_t)4096u;
    size_t aligned = (size + (align - 1u)) & ~(align - 1u);

    struct amdgpu_bo_alloc_request req;
    memset(&req, 0, sizeof(req));
    req.alloc_size = aligned;
    req.phys_alignment = align;
    req.preferred_heap = executable ? AMDGPU_GEM_DOMAIN_VRAM : AMDGPU_GEM_DOMAIN_GTT;
    req.flags = AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED;

    amdgpu_bo_handle bo = NULL;
    int r = amdgpu_bo_alloc((amdgpu_device_handle)dev->dev_handle, &req, &bo);
    if (r && align > (size_t)4096u) {
        /* Fallback to 4 KiB alignment if 2 MiB contiguous/aligned alloc fails */
        align = (size_t)4096u;
        aligned = (size + (size_t)4095u) & ~(size_t)4095u;
        req.alloc_size = aligned;
        req.phys_alignment = align;
        r = amdgpu_bo_alloc((amdgpu_device_handle)dev->dev_handle, &req, &bo);
    }
    if (r) {
        fprintf(stderr, "[pm4] amdgpu_bo_alloc(%zu) failed: %d\n", aligned, r);
        return r;
    }

    uint64_t va = 0;
    amdgpu_va_handle va_h = NULL;
    r = amdgpu_va_range_alloc((amdgpu_device_handle)dev->dev_handle,
                              amdgpu_gpu_va_range_general,
                              aligned, align, 0, &va, &va_h, 0);
    if (r && align > (size_t)4096u) {
        r = amdgpu_va_range_alloc((amdgpu_device_handle)dev->dev_handle,
                                  amdgpu_gpu_va_range_general,
                                  aligned, 4096, 0, &va, &va_h, 0);
    }
    if (r) {
        amdgpu_bo_free(bo);
        return r;
    }

    uint64_t vm_flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
    if (executable) {
        vm_flags |= AMDGPU_VM_PAGE_EXECUTABLE;
    }
    r = amdgpu_bo_va_op(bo, 0, aligned, va, vm_flags, AMDGPU_VA_OP_MAP);
    if (r) {
        amdgpu_va_range_free(va_h);
        amdgpu_bo_free(bo);
        return r;
    }

    void *cpu = NULL;
    r = amdgpu_bo_cpu_map(bo, &cpu);
    if (r) {
        amdgpu_bo_va_op(bo, 0, aligned, va, 0, AMDGPU_VA_OP_UNMAP);
        amdgpu_va_range_free(va_h);
        amdgpu_bo_free(bo);
        return r;
    }
#ifdef MADV_HUGEPAGE
    if (aligned >= huge_align) {
        (void)madvise(cpu, aligned, MADV_HUGEPAGE);
    }
#endif

    uint32_t kms_h = 0;
    (void)amdgpu_bo_export(bo, amdgpu_bo_handle_type_kms, &kms_h);

    out->bo_handle = bo;
    out->va_handle = va_h;
    out->gpu_va = va;
    out->cpu_ptr = cpu;
    out->size = aligned;
    out->kms_handle = kms_h;
    out->drm_fd = dev->drm_fd;
    out->is_userptr = false;
    return 0;
}

int gfx_bo_import_userptr(gfx_device_t *dev, void *cpu_ptr, size_t size, gfx_bo_t *out) {
    memset(out, 0, sizeof(*out));
    if (!cpu_ptr || size == 0 || size > SIZE_MAX - (size_t)4095u || ((uintptr_t)cpu_ptr & 4095u) != 0) {
        return -EINVAL;
    }
    size_t aligned = (size + (size_t)4095u) & ~(size_t)4095u;

    struct drm_amdgpu_gem_userptr up;
    memset(&up, 0, sizeof(up));
    up.addr = (uint64_t)(uintptr_t)cpu_ptr;
    up.size = aligned;
    up.flags = AMDGPU_GEM_USERPTR_READONLY | AMDGPU_GEM_USERPTR_REGISTER;

    int r = drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_GEM_USERPTR, &up, sizeof(up));
    if (r) {
        fprintf(stderr, "[pm4] DRM_AMDGPU_GEM_USERPTR(%zu) failed: %d (errno=%d)\n",
                aligned, r, errno);
        return r;
    }

    uint64_t va = 0;
    amdgpu_va_handle va_h = NULL;
    r = amdgpu_va_range_alloc((amdgpu_device_handle)dev->dev_handle,
                              amdgpu_gpu_va_range_general,
                              aligned, 4096, 0, &va, &va_h, 0);
    if (r) {
        struct drm_gem_close cl = { .handle = up.handle };
        (void)drmIoctl(dev->drm_fd, DRM_IOCTL_GEM_CLOSE, &cl);
        return r;
    }

    struct drm_amdgpu_gem_va gva;
    memset(&gva, 0, sizeof(gva));
    gva.handle = up.handle;
    gva.operation = AMDGPU_VA_OP_MAP;
    gva.flags = AMDGPU_VM_PAGE_READABLE;
    gva.va_address = va;
    gva.offset_in_bo = 0;
    gva.map_size = aligned;

    r = drmCommandWrite(dev->drm_fd, DRM_AMDGPU_GEM_VA, &gva, sizeof(gva));
    if (r) {
        amdgpu_va_range_free(va_h);
        struct drm_gem_close cl = { .handle = up.handle };
        (void)drmIoctl(dev->drm_fd, DRM_IOCTL_GEM_CLOSE, &cl);
        fprintf(stderr, "[pm4] DRM_AMDGPU_GEM_VA(MAP) failed: %d\n", r);
        return r;
    }

    out->bo_handle = NULL;
    out->va_handle = va_h;
    out->gpu_va = va;
    out->cpu_ptr = cpu_ptr;
    out->size = aligned;
    out->kms_handle = up.handle;
    out->drm_fd = dev->drm_fd;
    out->is_userptr = true;
    return 0;
}

void gfx_bo_free(gfx_bo_t *bo) {
    __atomic_fetch_add(&g_bo_free_gen, 1, __ATOMIC_RELAXED);
    if (bo->is_userptr) {
        if (bo->kms_handle && bo->drm_fd >= 0) {
            struct drm_amdgpu_gem_va gva;
            memset(&gva, 0, sizeof(gva));
            gva.handle = bo->kms_handle;
            gva.operation = AMDGPU_VA_OP_UNMAP;
            gva.va_address = bo->gpu_va;
            gva.map_size = bo->size;
            (void)drmCommandWrite(bo->drm_fd, DRM_AMDGPU_GEM_VA, &gva, sizeof(gva));
            if (bo->va_handle) amdgpu_va_range_free((amdgpu_va_handle)bo->va_handle);
            struct drm_gem_close cl = { .handle = bo->kms_handle };
            (void)drmIoctl(bo->drm_fd, DRM_IOCTL_GEM_CLOSE, &cl);
        }
        memset(bo, 0, sizeof(*bo));
        return;
    }
    if (!bo->bo_handle) return;
    amdgpu_bo_cpu_unmap((amdgpu_bo_handle)bo->bo_handle);
    amdgpu_bo_va_op((amdgpu_bo_handle)bo->bo_handle, 0, bo->size, bo->gpu_va, 0, AMDGPU_VA_OP_UNMAP);
    amdgpu_va_range_free((amdgpu_va_handle)bo->va_handle);
    amdgpu_bo_free((amdgpu_bo_handle)bo->bo_handle);
    memset(bo, 0, sizeof(*bo));
}

int gfx_kernel_load_bin(gfx_device_t *dev, const char *bin_path,
                        uint32_t vgprs, uint32_t sgprs,
                        uint32_t user_sgprs, uint32_t lds_bytes,
                        gfx_kernel_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(bin_path, "rb");
    if (!f) {
        fprintf(stderr, "[pm4] failed to open kernel binary %s: %s\n", bin_path, strerror(errno));
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return -1;
    }

    int r = gfx_bo_alloc(dev, (size_t)sz, true, &out->code_bo);
    if (r) {
        fclose(f);
        return r;
    }
    if (fread(out->code_bo.cpu_ptr, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        gfx_bo_free(&out->code_bo);
        return -1;
    }
    fclose(f);

    out->code_offset = 0;
    out->vgprs = vgprs;
    out->sgprs = sgprs;
    out->user_sgprs = user_sgprs;
    out->lds_bytes = lds_bytes;
    return 0;
}

int gfx_kernel_load_elf(gfx_device_t *dev, const char *elf_path,
                        const char *sym_name,
                        uint32_t vgprs, uint32_t sgprs,
                        uint32_t user_sgprs, uint32_t lds_bytes,
                        gfx_kernel_t *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(elf_path, "rb");
    if (!f) {
        fprintf(stderr, "[pm4] failed to open ELF %s: %s\n", elf_path, strerror(errno));
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < (long)sizeof(Elf64_Ehdr)) {
        fclose(f);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return -ENOMEM;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);

    size_t fsz = (size_t)sz;
    if (fsz < sizeof(Elf64_Ehdr)) {
        fprintf(stderr, "[pm4] truncated ELF header: %s\n", elf_path);
        free(buf);
        return -EINVAL;
    }
    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)buf;
    if (memcmp(eh->e_ident, ELFMAG, SELFMAG) != 0 || eh->e_ident[EI_CLASS] != ELFCLASS64) {
        fprintf(stderr, "[pm4] invalid 64-bit ELF: %s\n", elf_path);
        free(buf);
        return -EINVAL;
    }
    if (eh->e_shnum == 0 || eh->e_shstrndx >= eh->e_shnum ||
        eh->e_shoff > fsz || (size_t)eh->e_shnum * sizeof(Elf64_Shdr) > fsz - eh->e_shoff) {
        fprintf(stderr, "[pm4] out-of-bounds ELF section table: %s\n", elf_path);
        free(buf);
        return -EINVAL;
    }

    const Elf64_Shdr *shdrs = (const Elf64_Shdr *)(buf + eh->e_shoff);
    const Elf64_Shdr *shstr_sh = &shdrs[eh->e_shstrndx];
    if (shstr_sh->sh_offset > fsz || shstr_sh->sh_size > fsz - shstr_sh->sh_offset) {
        fprintf(stderr, "[pm4] out-of-bounds ELF shstrtab: %s\n", elf_path);
        free(buf);
        return -EINVAL;
    }
    const char *shstr = (const char *)(buf + shstr_sh->sh_offset);

    const Elf64_Shdr *text_sh = NULL;
    const Elf64_Shdr *symtab_sh = NULL;
    const Elf64_Shdr *dynsym_sh = NULL;
    for (uint16_t i = 0; i < eh->e_shnum; ++i) {
        if (shdrs[i].sh_name >= shstr_sh->sh_size) continue;
        const char *sname = shstr + shdrs[i].sh_name;
        if (strcmp(sname, ".text") == 0) text_sh = &shdrs[i];
        else if (shdrs[i].sh_type == SHT_SYMTAB) symtab_sh = &shdrs[i];
        else if (shdrs[i].sh_type == SHT_DYNSYM) dynsym_sh = &shdrs[i];
    }
    if (!text_sh || text_sh->sh_size == 0 ||
        text_sh->sh_offset > fsz || text_sh->sh_size > fsz - text_sh->sh_offset) {
        fprintf(stderr, "[pm4] no valid .text section in %s\n", elf_path);
        free(buf);
        return -ENOENT;
    }

    uint64_t sym_offset = 0;
    bool found_sym = (sym_name == NULL || sym_name[0] == '\0');
    const Elf64_Shdr *tables[2] = { symtab_sh, dynsym_sh };
    for (int t = 0; t < 2 && !found_sym; ++t) {
        const Elf64_Shdr *st = tables[t];
        if (!st || st->sh_entsize < sizeof(Elf64_Sym) || st->sh_link >= eh->e_shnum) continue;
        if (st->sh_offset > fsz || st->sh_size > fsz - st->sh_offset) continue;
        const Elf64_Shdr *str_sh = &shdrs[st->sh_link];
        if (str_sh->sh_offset > fsz || str_sh->sh_size > fsz - str_sh->sh_offset) continue;
        const char *strtab = (const char *)(buf + str_sh->sh_offset);
        size_t nsyms = st->sh_size / st->sh_entsize;
        const Elf64_Sym *syms = (const Elf64_Sym *)(buf + st->sh_offset);
        for (size_t i = 0; i < nsyms; ++i) {
            if (syms[i].st_name >= str_sh->sh_size) continue;
            const char *name = strtab + syms[i].st_name;
            if (strcmp(name, sym_name) == 0) {
                if (syms[i].st_value < text_sh->sh_addr ||
                    syms[i].st_value - text_sh->sh_addr >= text_sh->sh_size) {
                    continue;
                }
                sym_offset = syms[i].st_value - text_sh->sh_addr;
                found_sym = true;
                break;
            }
        }
    }
    if (!found_sym) {
        fprintf(stderr, "[pm4] symbol '%s' not found in %s\n", sym_name, elf_path);
        free(buf);
        return -ENOENT;
    }

    int r = gfx_bo_alloc(dev, (size_t)text_sh->sh_size, true, &out->code_bo);
    if (r != 0) {
        free(buf);
        return r;
    }
    memcpy(out->code_bo.cpu_ptr, buf + text_sh->sh_offset, (size_t)text_sh->sh_size);
    free(buf);

    out->code_offset = sym_offset;
    out->vgprs = vgprs;
    out->sgprs = sgprs;
    out->user_sgprs = user_sgprs;
    out->lds_bytes = lds_bytes;
    return 0;
}

void gfx_kernel_free(gfx_kernel_t *k) {
    gfx_bo_free(&k->code_bo);
}

void pm4_ib_init(pm4_ib_t *ib, uint32_t *backing, size_t cap_dwords) {
    ib->dwords = backing;
    ib->count = 0;
    /* Reserve 10 dwords for the trailing end-of-IB full GL2_WB|GL2_INV flush in gfx_submit_and_wait */
    ib->capacity = (cap_dwords > 10u) ? (cap_dwords - 10u) : 0u;
    ib->overflow = (cap_dwords <= 10u);
    ib->state_init = false;
    ib->last_entry_va = 0;
    ib->last_rsrc1 = 0;
    ib->last_rsrc2 = 0;
    ib->last_bx = 0;
    ib->last_by = 0;
    ib->last_bz = 0;
}

static inline void pm4_emit(pm4_ib_t *ib, uint32_t v) {
    if (ib->count < ib->capacity) {
        ib->dwords[ib->count++] = v;
    } else {
        ib->overflow = true;
    }
}

void pm4_set_sh_reg(pm4_ib_t *ib, uint32_t reg_offset, const uint32_t *vals, uint32_t n) {
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_SET_SH_REG, n));
    pm4_emit(ib, reg_offset - 0x2C00u);
    for (uint32_t i = 0; i < n; ++i) {
        pm4_emit(ib, vals[i]);
    }
}

void pm4_cs_partial_flush_and_acquire(pm4_ib_t *ib) {
    /* 1. Wait for all compute waves to retire before invalidating L0/L1 */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0));
    pm4_emit(ib, (0x07u) | (4u << 8)); /* EVENT_TYPE=CS_PARTIAL_FLUSH, EVENT_INDEX=4 */

    /*
     * 2. Lightweight GFX10 compute-to-compute ACQUIRE_MEM:
     *    On RDNA 2 (gfx1033), GL2 is unified and coherent across all 8 CUs,
     *    and vector L0 (GLV) / L1 (GL1) are write-through to GL2.
     *    Only invalidate GL1, GLV, GLK (0x0380) — keep GL2 and I-cache (GLI) hot!
     */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6));
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_CNTL */
    pm4_emit(ib, 0xFFFFFFFFu);   /* CP_COHER_SIZE */
    pm4_emit(ib, 0x00FFFFFFu);   /* CP_COHER_SIZE_HI */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE_HI */
    pm4_emit(ib, 0x0000000Au);   /* POLL_INTERVAL */
    pm4_emit(ib, 0x00000380u);   /* GCR_CNTL: GL1_INV|GLV_INV|GLK_INV (no GL2_WB/INV, no GLI_INV) */
}

void pm4_cs_full_flush_and_acquire(pm4_ib_t *ib) {
    /* 1. Wait for all compute waves to retire before flushing caches */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0));
    pm4_emit(ib, (0x07u) | (4u << 8)); /* EVENT_TYPE=CS_PARTIAL_FLUSH, EVENT_INDEX=4 */

    /* 2. Full GFX10 ACQUIRE_MEM: writeback + invalidate GL2, GL1, GLV, GLK, GLM, GLI (for CPU readback) */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6));
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_CNTL */
    pm4_emit(ib, 0xFFFFFFFFu);   /* CP_COHER_SIZE */
    pm4_emit(ib, 0x00FFFFFFu);   /* CP_COHER_SIZE_HI */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE_HI */
    pm4_emit(ib, 0x0000000Au);   /* POLL_INTERVAL */
    pm4_emit(ib, 0x0000C3F1u);   /* GCR_CNTL: GL2_WB|GL2_INV|GL1_INV|GLV_INV|GLK_INV|GLK_WB|GLM_INV|GLM_WB|GLI_INV */
}

void pm4_dispatch_kernel_nobarrier(pm4_ib_t *ib, const gfx_kernel_t *k,
                                   uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                   uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                   const uint32_t *user_data, uint32_t num_user_dwords) {
    /* Program entry address (256-byte aligned, shifted right by 8) */
    uint64_t entry_va = k->code_bo.gpu_va + k->code_offset;
    if ((entry_va & 255ull) != 0 || num_user_dwords > 16u) {
        ib->overflow = true;
        return;
    }

    uint32_t tidig_cnt = (block_z > 1u) ? 2u : ((block_y > 1u) ? 1u : 0u);
    uint32_t rsrc1 = RSRC1_GFX1033(k->vgprs, k->sgprs);
    uint32_t rsrc2 = RSRC2_GFX1033(k->user_sgprs, k->lds_bytes, 1u, (grid_y > 1u || k->needs_tgid_y), (grid_z > 1u), tidig_cnt);

    /* One-time IB prologue for constant registers */
    if (!ib->state_init) {
        uint32_t start_xyz[3] = { 0u, 0u, 0u };
        pm4_set_sh_reg(ib, R_00B810_COMPUTE_START_X, start_xyz, 3);
        uint32_t res_limits = 0u;
        pm4_set_sh_reg(ib, R_00B854_COMPUTE_RESOURCE_LIMITS, &res_limits, 1);
        uint32_t rsrc3 = 0u;
        pm4_set_sh_reg(ib, R_00B8A0_COMPUTE_PGM_RSRC3, &rsrc3, 1);
    }

    if (!ib->state_init || entry_va != ib->last_entry_va) {
        uint32_t pgm_addr[2] = {
            (uint32_t)((entry_va >> 8) & 0xFFFFFFFFu),
            (uint32_t)((entry_va >> 40) & 0xFFu)
        };
        pm4_set_sh_reg(ib, R_00B830_COMPUTE_PGM_LO, pgm_addr, 2);
        ib->last_entry_va = entry_va;
    }

    if (!ib->state_init || rsrc1 != ib->last_rsrc1 || rsrc2 != ib->last_rsrc2) {
        uint32_t rsrc12[2] = { rsrc1, rsrc2 };
        pm4_set_sh_reg(ib, R_00B848_COMPUTE_PGM_RSRC1, rsrc12, 2);
        ib->last_rsrc1 = rsrc1;
        ib->last_rsrc2 = rsrc2;
    }

    if (!ib->state_init || block_x != ib->last_bx || block_y != ib->last_by || block_z != ib->last_bz) {
        uint32_t num_threads[3] = { block_x, block_y, block_z };
        pm4_set_sh_reg(ib, R_00B81C_COMPUTE_NUM_THREAD_X, num_threads, 3);
        ib->last_bx = block_x;
        ib->last_by = block_y;
        ib->last_bz = block_z;
    }
    ib->state_init = true;

    if (num_user_dwords > 0 && user_data) {
        pm4_set_sh_reg(ib, R_00B900_COMPUTE_USER_DATA_0, user_data, num_user_dwords);
    }

    uint32_t initiator = S_00B800_COMPUTE_SHADER_EN(1) |
                         S_00B800_FORCE_START_AT_000(1) |
                         S_00B800_ORDER_MODE(1) |
                         S_00B800_CS_W32_EN(1);
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_DISPATCH_DIRECT, 3));
    pm4_emit(ib, grid_x);
    pm4_emit(ib, grid_y);
    pm4_emit(ib, grid_z);
    pm4_emit(ib, initiator);
}

void pm4_dispatch_kernel(pm4_ib_t *ib, const gfx_kernel_t *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         const uint32_t *user_data, uint32_t num_user_dwords) {
    pm4_dispatch_kernel_nobarrier(ib, k, grid_x, grid_y, grid_z,
                                  block_x, block_y, block_z,
                                  user_data, num_user_dwords);
    pm4_cs_partial_flush_and_acquire(ib);
}

int gfx_submit_and_wait(gfx_device_t *dev, gfx_bo_t *ib_bo, const pm4_ib_t *ib,
                        gfx_bo_t **resources, size_t num_resources,
                        double *elapsed_ms_out) {
    if (!ib || ib->overflow || ib->count == 0) {
        fprintf(stderr, "[pm4] invalid or overflowed IB (count=%zu, overflow=%d)\n",
                ib ? ib->count : 0, ib ? (int)ib->overflow : 1);
        return -EINVAL;
    }

    /*
     * Append a single end-of-IB full GL2_WB|GL2_INV flush so CPU readbacks
     * are 100% coherent without flushing GL2 between intra-IB dispatches.
     */
    size_t submit_count = ib->count;
    if (ib_bo->cpu_ptr == (void *)ib->dwords) {
        if ((ib->count + 10u) > (ib_bo->size / 4u)) {
            fprintf(stderr, "[pm4] IB too full for end-of-IB GL2 flush (count=%zu, cap=%zu)\n",
                    ib->count, ib_bo->size / 4u);
            return -ENOSPC;
        }
        uint32_t *tail = (uint32_t *)ib_bo->cpu_ptr + ib->count;
        tail[0] = PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0);
        tail[1] = (0x07u) | (4u << 8);
        tail[2] = PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6);
        tail[3] = 0x00000000u;
        tail[4] = 0xFFFFFFFFu;
        tail[5] = 0x00FFFFFFu;
        tail[6] = 0x00000000u;
        tail[7] = 0x00000000u;
        tail[8] = 0x0000000Au;
        tail[9] = 0x0000C3F1u;
        submit_count = ib->count + 10u;
    }

    size_t total_bos = num_resources + 1;
    bool has_userptr = ib_bo->is_userptr;
    for (size_t i = 0; i < num_resources && !has_userptr; ++i) {
        if (resources[i]->is_userptr) has_userptr = true;
    }

    if (has_userptr) {
        struct drm_amdgpu_bo_list_entry *entries =
            (struct drm_amdgpu_bo_list_entry *)calloc(total_bos, sizeof(*entries));
        if (!entries) return -ENOMEM;
        entries[0].bo_handle = ib_bo->kms_handle;
        entries[0].bo_priority = 0;
        for (size_t i = 0; i < num_resources; ++i) {
            entries[i + 1].bo_handle = resources[i]->kms_handle;
            entries[i + 1].bo_priority = 0;
        }

        struct drm_amdgpu_cs_chunk_ib ib_chunk_data;
        memset(&ib_chunk_data, 0, sizeof(ib_chunk_data));
        ib_chunk_data.va_start = ib_bo->gpu_va;
        ib_chunk_data.ib_bytes = (uint32_t)(submit_count * 4u);
        ib_chunk_data.ip_type = AMDGPU_HW_IP_COMPUTE;
        ib_chunk_data.ip_instance = 0;
        ib_chunk_data.ring = 0;

        struct drm_amdgpu_bo_list_in bo_list_data;
        memset(&bo_list_data, 0, sizeof(bo_list_data));
        bo_list_data.operation = AMDGPU_BO_LIST_OP_CREATE;
        bo_list_data.bo_number = (uint32_t)total_bos;
        bo_list_data.bo_info_size = sizeof(struct drm_amdgpu_bo_list_entry);
        bo_list_data.bo_info_ptr = (uint64_t)(uintptr_t)entries;

        struct drm_amdgpu_cs_chunk chunks[2];
        memset(chunks, 0, sizeof(chunks));
        chunks[0].chunk_id = AMDGPU_CHUNK_ID_IB;
        chunks[0].length_dw = sizeof(ib_chunk_data) / 4u;
        chunks[0].chunk_data = (uint64_t)(uintptr_t)&ib_chunk_data;
        chunks[1].chunk_id = AMDGPU_CHUNK_ID_BO_HANDLES;
        chunks[1].length_dw = sizeof(bo_list_data) / 4u;
        chunks[1].chunk_data = (uint64_t)(uintptr_t)&bo_list_data;

        uint64_t chunk_ptrs[2] = {
            (uint64_t)(uintptr_t)&chunks[0],
            (uint64_t)(uintptr_t)&chunks[1]
        };

        union drm_amdgpu_cs cs;
        memset(&cs, 0, sizeof(cs));
        cs.in.ctx_id = dev->raw_ctx_id;
        cs.in.bo_list_handle = 0;
        cs.in.num_chunks = 2;
        cs.in.chunks = (uint64_t)(uintptr_t)chunk_ptrs;

        double t0 = now_ms();
        int r = drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_CS, &cs, sizeof(cs));
        free(entries);
        if (r) return r;

        union drm_amdgpu_wait_cs wcs;
        memset(&wcs, 0, sizeof(wcs));
        wcs.in.handle = cs.out.handle;
        wcs.in.timeout = AMDGPU_TIMEOUT_INFINITE;
        wcs.in.ip_type = AMDGPU_HW_IP_COMPUTE;
        wcs.in.ip_instance = 0;
        wcs.in.ring = 0;
        wcs.in.ctx_id = dev->raw_ctx_id;
        r = drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_WAIT_CS, &wcs, sizeof(wcs));
        double t1 = now_ms();
        if (elapsed_ms_out) *elapsed_ms_out = t1 - t0;
        return r;
    }

    uint64_t cur_gen = __atomic_load_n(&g_bo_free_gen, __ATOMIC_RELAXED);
    amdgpu_bo_list_handle bo_list = NULL;
    bool cache_hit = (dev->cached_bo_list != NULL &&
                      dev->cached_bo_gen == cur_gen &&
                      dev->cached_bo_count == total_bos &&
                      dev->cached_bo_handles != NULL &&
                      dev->cached_bo_handles[0] == ib_bo->bo_handle);
    if (cache_hit) {
        for (size_t i = 0; i < num_resources; ++i) {
            if (dev->cached_bo_handles[i + 1] != resources[i]->bo_handle) {
                cache_hit = false;
                break;
            }
        }
    }

    if (cache_hit) {
        bo_list = (amdgpu_bo_list_handle)dev->cached_bo_list;
    } else {
        amdgpu_bo_handle *handles = (amdgpu_bo_handle *)calloc(total_bos, sizeof(amdgpu_bo_handle));
        if (!handles) return -ENOMEM;
        handles[0] = (amdgpu_bo_handle)ib_bo->bo_handle;
        for (size_t i = 0; i < num_resources; ++i) {
            handles[i + 1] = (amdgpu_bo_handle)resources[i]->bo_handle;
        }
        int r = amdgpu_bo_list_create((amdgpu_device_handle)dev->dev_handle,
                                      (uint32_t)total_bos, handles, NULL, &bo_list);
        if (r) {
            free(handles);
            return r;
        }
        if (dev->cached_bo_list) {
            amdgpu_bo_list_destroy((amdgpu_bo_list_handle)dev->cached_bo_list);
        }
        free(dev->cached_bo_handles);
        dev->cached_bo_list = bo_list;
        dev->cached_bo_handles = (void **)handles;
        dev->cached_bo_count = total_bos;
        dev->cached_bo_gen = cur_gen;
    }

    struct amdgpu_cs_ib_info ib_info;
    memset(&ib_info, 0, sizeof(ib_info));
    ib_info.ib_mc_address = ib_bo->gpu_va;
    ib_info.size = (uint32_t)submit_count;

    struct amdgpu_cs_request req;
    memset(&req, 0, sizeof(req));
    req.ip_type = AMDGPU_HW_IP_COMPUTE;
    req.ring = 0;
    req.number_of_ibs = 1;
    req.ibs = &ib_info;
    req.resources = bo_list;

    double t0 = now_ms();
    int r = amdgpu_cs_submit((amdgpu_context_handle)dev->ctx_handle, 0, &req, 1);
    if (r) {
        return r;
    }

    struct amdgpu_cs_fence fence;
    memset(&fence, 0, sizeof(fence));
    fence.context = (amdgpu_context_handle)dev->ctx_handle;
    fence.ip_type = AMDGPU_HW_IP_COMPUTE;
    fence.ring = 0;
    fence.fence = req.seq_no;

    uint32_t expired = 0;
    r = amdgpu_cs_query_fence_status(&fence, AMDGPU_TIMEOUT_INFINITE, 0, &expired);
    double t1 = now_ms();

    if (elapsed_ms_out) *elapsed_ms_out = t1 - t0;
    return r;
}
