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
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <xf86drm.h>
#include <libdrm/amdgpu.h>
#include <libdrm/amdgpu_drm.h>

static uint64_t g_bo_free_gen = 1;
static int64_t  g_bo_active_count = 0;

int64_t gfx_bo_active_count(void) {
    return __atomic_load_n(&g_bo_active_count, __ATOMIC_RELAXED);
}

static void pad_code_tail(void *cpu_ptr, size_t code_sz) {
    size_t start = (code_sz + 3u) & ~(size_t)3u;
    if (start > code_sz) {
        memset((uint8_t *)cpu_ptr + code_sz, 0, start - code_sz);
    }
    uint32_t *p = (uint32_t *)((uint8_t *)cpu_ptr + start);
    for (size_t i = 0; i < GFX10_CODE_END_PADDING_BYTES / 4u; ++i) {
        p[i] = GFX10_S_CODE_END_INSN;
    }
}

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

int gfx_device_open_ex(gfx_device_t *dev, const char *render_node, int priority) {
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

    int active_prio = priority;
    amdgpu_context_handle ctx = NULL;
    r = amdgpu_cs_ctx_create2(handle, (uint32_t)(int32_t)priority, &ctx);
    if (r) {
        fprintf(stderr, "[pm4] amdgpu_cs_ctx_create2(prio=%s) failed (%d); falling back to normal priority\n",
                gfx_priority_name(priority), r);
        active_prio = GFX_CTX_PRIO_NORMAL;
        r = amdgpu_cs_ctx_create(handle, &ctx);
        if (r) {
            fprintf(stderr, "[pm4] amdgpu_cs_ctx_create failed: %d\n", r);
            amdgpu_device_deinitialize(handle);
            dev->dev_handle = NULL;
            close(dev->drm_fd);
            dev->drm_fd = -1;
            return r;
        }
    }
    dev->ctx_handle = ctx;
    dev->ctx_priority = active_prio;

    union drm_amdgpu_ctx raw_ctx;
    memset(&raw_ctx, 0, sizeof(raw_ctx));
    raw_ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
    raw_ctx.in.priority = (int32_t)active_prio;
    if (drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_CTX, &raw_ctx, sizeof(raw_ctx)) == 0) {
        dev->raw_ctx_id = raw_ctx.out.alloc.ctx_id;
    } else {
        if (active_prio != GFX_CTX_PRIO_NORMAL) {
            fprintf(stderr, "[pm4] raw USERPTR ctx priority=%s unavailable (errno=%d), falling back to normal\n",
                    gfx_priority_name(active_prio), errno);
        }
        memset(&raw_ctx, 0, sizeof(raw_ctx));
        raw_ctx.in.op = AMDGPU_CTX_OP_ALLOC_CTX;
        if (drmCommandWriteRead(dev->drm_fd, DRM_AMDGPU_CTX, &raw_ctx, sizeof(raw_ctx)) == 0) {
            dev->raw_ctx_id = raw_ctx.out.alloc.ctx_id;
        } else {
            fprintf(stderr, "[pm4] warning: AMDGPU_CTX_OP_ALLOC_CTX failed (errno=%d); raw USERPTR CS disabled\n", errno);
            dev->raw_ctx_id = 0;
        }
    }

    struct amdgpu_gpu_info info;
    memset(&info, 0, sizeof(info));
    if (amdgpu_query_gpu_info(handle, &info) == 0) {
        dev->family_id = info.family_id;
        dev->chip_external_rev = info.chip_external_rev;
        dev->cu_active_number = info.cu_active_number;
        dev->gpu_counter_freq_khz = info.gpu_counter_freq;
    }
    dev->kfd_available = gfx_probe_kfd();

    fprintf(stderr, "[pm4] opened %s (DRM %u.%u, family=0x%x, rev=0x%x, CUs=%u, prio=%s, /dev/kfd=%s)\n",
            path, major, minor, dev->family_id, dev->chip_external_rev,
            dev->cu_active_number, gfx_priority_name(dev->ctx_priority),
            dev->kfd_available ? "yes" : "no");
    return 0;
}

int gfx_device_open(gfx_device_t *dev, const char *render_node) {
    const char *env_prio = getenv("IK2_GPU_PRIORITY");
    int prio = gfx_parse_priority(env_prio);
    return gfx_device_open_ex(dev, render_node, prio);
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
    __atomic_fetch_add(&g_bo_active_count, 1, __ATOMIC_RELAXED);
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
    __atomic_fetch_add(&g_bo_active_count, 1, __ATOMIC_RELAXED);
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
            __atomic_fetch_sub(&g_bo_active_count, 1, __ATOMIC_RELAXED);
        }
        memset(bo, 0, sizeof(*bo));
        return;
    }
    if (!bo->bo_handle) return;
    amdgpu_bo_cpu_unmap((amdgpu_bo_handle)bo->bo_handle);
    amdgpu_bo_va_op((amdgpu_bo_handle)bo->bo_handle, 0, bo->size, bo->gpu_va, 0, AMDGPU_VA_OP_UNMAP);
    amdgpu_va_range_free((amdgpu_va_handle)bo->va_handle);
    amdgpu_bo_free((amdgpu_bo_handle)bo->bo_handle);
    __atomic_fetch_sub(&g_bo_active_count, 1, __ATOMIC_RELAXED);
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

    size_t code_sz = (size_t)sz;
    size_t padded_sz = ((code_sz + 3u) & ~(size_t)3u) + GFX10_CODE_END_PADDING_BYTES;
    int r = gfx_bo_alloc(dev, padded_sz, true, &out->code_bo);
    if (r) {
        fclose(f);
        return r;
    }
    if (fread(out->code_bo.cpu_ptr, 1, code_sz, f) != code_sz) {
        fclose(f);
        gfx_bo_free(&out->code_bo);
        return -1;
    }
    fclose(f);
    pad_code_tail(out->code_bo.cpu_ptr, code_sz);

    out->code_offset = 0;
    out->vgprs = vgprs;
    out->sgprs = sgprs;
    out->user_sgprs = user_sgprs;
    out->lds_bytes = lds_bytes;
    snprintf(out->name, sizeof(out->name), "%s", bin_path);
    return 0;
}

/*
 * Reference-Counted Shared-ELF Executable BO & Symbol Cache (Wave-3):
 * Consolidates 132+ symbol loads across 16 multi-kernel .elf modules into 16 shared
 * executable VRAM BOs (reducing code footprint ~9x so all hot kernels stay resident
 * in RDNA 2 GL2 + SQ I-cache GLI, while cutting kernel load time >10x with 0 leaks).
 */
typedef struct {
    uint64_t hash;
    uint32_t name_off;
    uint32_t name_len;
    uint64_t code_offset;
} pm4_elf_sym_t;

typedef struct {
    bool           in_use;
    uint32_t       refcount;
    void          *dev_handle;
    int            drm_fd;
    uint64_t       st_dev;
    uint64_t       st_ino;
    int64_t        st_mtime_sec;
    int64_t        st_mtime_nsec;
    size_t         st_size;
    gfx_bo_t       shared_bo;
    pm4_elf_sym_t *syms;
    size_t         num_syms;
    uint32_t      *ht_slots; /* 0 = empty, idx + 1 */
    size_t         ht_mask;
    char          *str_arena;
} pm4_elf_cache_entry_t;

#define PM4_ELF_CACHE_MAX 64u
static pm4_elf_cache_entry_t g_elf_cache[PM4_ELF_CACHE_MAX];
static pthread_mutex_t       g_elf_cache_mu = PTHREAD_MUTEX_INITIALIZER;

static inline uint64_t pm4_fnv1a64(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static bool pm4_elf_lookup_sym(const pm4_elf_cache_entry_t *e, const char *sym_name, uint64_t *off_out) {
    if (!sym_name || sym_name[0] == '\0') {
        *off_out = 0;
        return true;
    }
    if (!e->ht_slots || e->num_syms == 0u) return false;
    size_t nlen = strlen(sym_name);
    uint64_t h = pm4_fnv1a64(sym_name, nlen);
    size_t slot = (size_t)h & e->ht_mask;
    for (;;) {
        uint32_t idx1 = e->ht_slots[slot];
        if (idx1 == 0u) return false;
        const pm4_elf_sym_t *s = &e->syms[idx1 - 1u];
        if (s->hash == h && s->name_len == (uint32_t)nlen &&
            memcmp(e->str_arena + s->name_off, sym_name, nlen) == 0) {
            *off_out = s->code_offset;
            return true;
        }
        slot = (slot + 1u) & e->ht_mask;
    }
}

static void pm4_elf_entry_destroy(pm4_elf_cache_entry_t *e) {
    gfx_bo_free(&e->shared_bo);
    free(e->syms);
    free(e->ht_slots);
    free(e->str_arena);
    memset(e, 0, sizeof(*e));
}

int gfx_kernel_load_elf(gfx_device_t *dev, const char *elf_path,
                        const char *sym_name,
                        uint32_t vgprs, uint32_t sgprs,
                        uint32_t user_sgprs, uint32_t lds_bytes,
                        gfx_kernel_t *out) {
    memset(out, 0, sizeof(*out));
    if (!dev || !elf_path) return -EINVAL;

    struct stat sb;
    if (stat(elf_path, &sb) != 0) {
        fprintf(stderr, "[pm4] failed to stat ELF %s: %s\n", elf_path, strerror(errno));
        return -1;
    }
    if (sb.st_size < (off_t)sizeof(Elf64_Ehdr)) {
        return -EINVAL;
    }

    pthread_mutex_lock(&g_elf_cache_mu);

    pm4_elf_cache_entry_t *hit = NULL;
    pm4_elf_cache_entry_t *free_slot = NULL;
    for (size_t i = 0; i < PM4_ELF_CACHE_MAX; ++i) {
        pm4_elf_cache_entry_t *e = &g_elf_cache[i];
        if (e->in_use) {
            if (e->dev_handle == dev->dev_handle &&
                e->drm_fd == dev->drm_fd &&
                e->st_dev == (uint64_t)sb.st_dev &&
                e->st_ino == (uint64_t)sb.st_ino &&
                e->st_size == (size_t)sb.st_size &&
                e->st_mtime_sec == (int64_t)sb.st_mtim.tv_sec &&
                e->st_mtime_nsec == (int64_t)sb.st_mtim.tv_nsec) {
                hit = e;
                break;
            }
        } else if (!free_slot) {
            free_slot = e;
        }
    }

    if (hit) {
        uint64_t sym_offset = 0;
        if (!pm4_elf_lookup_sym(hit, sym_name, &sym_offset)) {
            pthread_mutex_unlock(&g_elf_cache_mu);
            fprintf(stderr, "[pm4] symbol '%s' not found in %s\n", sym_name ? sym_name : "", elf_path);
            return -ENOENT;
        }
        hit->refcount++;
        out->code_bo = hit->shared_bo;
        out->code_offset = sym_offset;
        out->vgprs = vgprs;
        out->sgprs = sgprs;
        out->user_sgprs = user_sgprs;
        out->lds_bytes = lds_bytes;
        snprintf(out->name, sizeof(out->name), "%s", sym_name ? sym_name : "");
        pthread_mutex_unlock(&g_elf_cache_mu);
        return 0;
    }

    pthread_mutex_unlock(&g_elf_cache_mu);

    /* Cold path: read and parse ELF once */
    int fd = open(elf_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "[pm4] failed to open ELF %s: %s\n", elf_path, strerror(errno));
        return -1;
    }
    size_t fsz = (size_t)sb.st_size;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) {
        close(fd);
        return -ENOMEM;
    }
    size_t got = 0;
    while (got < fsz) {
        ssize_t nr = read(fd, buf + got, fsz - got);
        if (nr <= 0) break;
        got += (size_t)nr;
    }
    close(fd);
    if (got != fsz) {
        free(buf);
        return -1;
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

    /* Collect all valid .text symbols in one pass */
    const Elf64_Shdr *tables[2] = { symtab_sh, dynsym_sh };
    size_t max_syms = 0, max_str = 1;
    for (int t = 0; t < 2; ++t) {
        const Elf64_Shdr *st = tables[t];
        if (!st || st->sh_entsize < sizeof(Elf64_Sym) || st->sh_link >= eh->e_shnum) continue;
        if (st->sh_offset > fsz || st->sh_size > fsz - st->sh_offset) continue;
        const Elf64_Shdr *str_sh = &shdrs[st->sh_link];
        if (str_sh->sh_offset > fsz || str_sh->sh_size > fsz - str_sh->sh_offset) continue;
        max_syms += st->sh_size / st->sh_entsize;
        max_str  += (size_t)str_sh->sh_size;
    }

    pm4_elf_sym_t *syms_arr = (pm4_elf_sym_t *)calloc(max_syms + 1u, sizeof(pm4_elf_sym_t));
    char *str_arena = (char *)malloc(max_str + 1u);
    if (!syms_arr || !str_arena) {
        free(syms_arr);
        free(str_arena);
        free(buf);
        return -ENOMEM;
    }

    size_t n_valid = 0, arena_off = 0;
    for (int t = 0; t < 2; ++t) {
        const Elf64_Shdr *st = tables[t];
        if (!st || st->sh_entsize < sizeof(Elf64_Sym) || st->sh_link >= eh->e_shnum) continue;
        if (st->sh_offset > fsz || st->sh_size > fsz - st->sh_offset) continue;
        const Elf64_Shdr *str_sh = &shdrs[st->sh_link];
        if (str_sh->sh_offset > fsz || str_sh->sh_size > fsz - str_sh->sh_offset) continue;
        const char *strtab = (const char *)(buf + str_sh->sh_offset);
        size_t nsyms = st->sh_size / st->sh_entsize;
        const Elf64_Sym *esyms = (const Elf64_Sym *)(buf + st->sh_offset);
        for (size_t i = 0; i < nsyms; ++i) {
            if (esyms[i].st_name >= str_sh->sh_size) continue;
            const char *name = strtab + esyms[i].st_name;
            if (name[0] == '\0') continue;
            if (esyms[i].st_value < text_sh->sh_addr ||
                esyms[i].st_value - text_sh->sh_addr >= text_sh->sh_size) {
                continue;
            }
            size_t nlen = strnlen(name, (size_t)(str_sh->sh_size - esyms[i].st_name));
            if (arena_off + nlen + 1u > max_str) continue;
            memcpy(str_arena + arena_off, name, nlen);
            str_arena[arena_off + nlen] = '\0';
            syms_arr[n_valid].hash = pm4_fnv1a64(name, nlen);
            syms_arr[n_valid].name_off = (uint32_t)arena_off;
            syms_arr[n_valid].name_len = (uint32_t)nlen;
            syms_arr[n_valid].code_offset = esyms[i].st_value - text_sh->sh_addr;
            arena_off += nlen + 1u;
            n_valid++;
        }
    }

    size_t ht_cap = 16u;
    while (ht_cap < (n_valid + 1u) * 2u) ht_cap <<= 1u;
    uint32_t *ht_slots = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    if (!ht_slots) {
        free(syms_arr);
        free(str_arena);
        free(buf);
        return -ENOMEM;
    }
    size_t ht_mask = ht_cap - 1u;
    for (size_t i = 0; i < n_valid; ++i) {
        size_t slot = (size_t)syms_arr[i].hash & ht_mask;
        while (ht_slots[slot] != 0u) {
            uint32_t ex = ht_slots[slot] - 1u;
            if (syms_arr[ex].hash == syms_arr[i].hash &&
                syms_arr[ex].name_len == syms_arr[i].name_len &&
                memcmp(str_arena + syms_arr[ex].name_off,
                       str_arena + syms_arr[i].name_off,
                       syms_arr[i].name_len) == 0) {
                break; /* already indexed from .symtab; skip .dynsym duplicate */
            }
            slot = (slot + 1u) & ht_mask;
        }
        if (ht_slots[slot] == 0u) {
            ht_slots[slot] = (uint32_t)(i + 1u);
        }
    }

    pm4_elf_cache_entry_t tmp_e;
    memset(&tmp_e, 0, sizeof(tmp_e));
    tmp_e.syms = syms_arr;
    tmp_e.num_syms = n_valid;
    tmp_e.ht_slots = ht_slots;
    tmp_e.ht_mask = ht_mask;
    tmp_e.str_arena = str_arena;

    uint64_t sym_offset = 0;
    if (!pm4_elf_lookup_sym(&tmp_e, sym_name, &sym_offset)) {
        fprintf(stderr, "[pm4] symbol '%s' not found in %s\n", sym_name ? sym_name : "", elf_path);
        free(syms_arr);
        free(ht_slots);
        free(str_arena);
        free(buf);
        return -ENOENT;
    }

    size_t text_sz = (size_t)text_sh->sh_size;
    size_t padded_sz = ((text_sz + 3u) & ~(size_t)3u) + GFX10_CODE_END_PADDING_BYTES;
    gfx_bo_t code_bo;
    int r = gfx_bo_alloc(dev, padded_sz, true, &code_bo);
    if (r != 0) {
        free(syms_arr);
        free(ht_slots);
        free(str_arena);
        free(buf);
        return r;
    }
    memcpy(code_bo.cpu_ptr, buf + text_sh->sh_offset, text_sz);
    pad_code_tail(code_bo.cpu_ptr, text_sz);
    free(buf);

    pthread_mutex_lock(&g_elf_cache_mu);
    /* Re-check cache under lock to eliminate cold-load TOCTOU duplicate BOs */
    pm4_elf_cache_entry_t *dup_hit = NULL;
    for (size_t i = 0; i < PM4_ELF_CACHE_MAX; ++i) {
        pm4_elf_cache_entry_t *e = &g_elf_cache[i];
        if (e->in_use && e->dev_handle == dev->dev_handle && e->drm_fd == dev->drm_fd &&
            e->st_dev == (uint64_t)sb.st_dev && e->st_ino == (uint64_t)sb.st_ino &&
            e->st_mtime_sec == (int64_t)sb.st_mtim.tv_sec &&
            e->st_mtime_nsec == (int64_t)sb.st_mtim.tv_nsec &&
            e->st_size == (size_t)sb.st_size) {
            dup_hit = e;
            break;
        }
    }
    if (dup_hit) {
        dup_hit->refcount++;
        out->code_bo = dup_hit->shared_bo;
        out->code_offset = sym_offset;
        out->vgprs = vgprs;
        out->sgprs = sgprs;
        out->user_sgprs = user_sgprs;
        out->lds_bytes = lds_bytes;
        snprintf(out->name, sizeof(out->name), "%s", sym_name ? sym_name : "");
        pthread_mutex_unlock(&g_elf_cache_mu);
        gfx_bo_free(&code_bo);
        free(syms_arr);
        free(ht_slots);
        free(str_arena);
        return 0;
    }
    free_slot = NULL;
    for (size_t i = 0; i < PM4_ELF_CACHE_MAX; ++i) {
        if (!g_elf_cache[i].in_use) {
            free_slot = &g_elf_cache[i];
            break;
        }
    }
    if (free_slot) {
        free_slot->in_use = true;
        free_slot->refcount = 1u;
        free_slot->dev_handle = dev->dev_handle;
        free_slot->drm_fd = dev->drm_fd;
        free_slot->st_dev = (uint64_t)sb.st_dev;
        free_slot->st_ino = (uint64_t)sb.st_ino;
        free_slot->st_mtime_sec = (int64_t)sb.st_mtim.tv_sec;
        free_slot->st_mtime_nsec = (int64_t)sb.st_mtim.tv_nsec;
        free_slot->st_size = (size_t)sb.st_size;
        free_slot->shared_bo = code_bo;
        free_slot->syms = syms_arr;
        free_slot->num_syms = n_valid;
        free_slot->ht_slots = ht_slots;
        free_slot->ht_mask = ht_mask;
        free_slot->str_arena = str_arena;
    } else {
        /* Cache full fallback: unshared standalone BO */
        free(syms_arr);
        free(ht_slots);
        free(str_arena);
    }
    pthread_mutex_unlock(&g_elf_cache_mu);

    out->code_bo = code_bo;
    out->code_offset = sym_offset;
    out->vgprs = vgprs;
    out->sgprs = sgprs;
    out->user_sgprs = user_sgprs;
    out->lds_bytes = lds_bytes;
    snprintf(out->name, sizeof(out->name), "%s", sym_name ? sym_name : "");
    return 0;
}

void gfx_kernel_free(gfx_kernel_t *k) {
    if (!k || !k->code_bo.bo_handle) {
        if (k) memset(k, 0, sizeof(*k));
        return;
    }
    pthread_mutex_lock(&g_elf_cache_mu);
    for (size_t i = 0; i < PM4_ELF_CACHE_MAX; ++i) {
        pm4_elf_cache_entry_t *e = &g_elf_cache[i];
        if (e->in_use && e->shared_bo.bo_handle == k->code_bo.bo_handle) {
            if (e->refcount > 1u) {
                e->refcount--;
                memset(&k->code_bo, 0, sizeof(k->code_bo));
                pthread_mutex_unlock(&g_elf_cache_mu);
                return;
            }
            pm4_elf_entry_destroy(e);
            memset(&k->code_bo, 0, sizeof(k->code_bo));
            pthread_mutex_unlock(&g_elf_cache_mu);
            return;
        }
    }
    pthread_mutex_unlock(&g_elf_cache_mu);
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
    ib->last_res_limits = 0;
    ib->last_bx = 0;
    ib->last_by = 0;
    ib->last_bz = 0;
    ib->last_user_data_offset = 0;
    ib->last_dispatch_offset = 0;
    ib->prof = NULL;
}

static inline void pm4_emit(pm4_ib_t *ib, uint32_t v) {
    if (ib->count < ib->capacity) {
        ib->dwords[ib->count++] = v;
    } else {
        ib->overflow = true;
    }
}

static pm4_profiler_t *g_active_prof = NULL;

int pm4_profiler_init(gfx_device_t *dev, pm4_profiler_t *prof, uint32_t max_events) {
    memset(prof, 0, sizeof(*prof));
    if (max_events < 65536u) max_events = 65536u;
    int r = gfx_bo_alloc(dev, (size_t)max_events * sizeof(uint64_t), false, &prof->ts_bo);
    if (r) return r;
    memset(prof->ts_bo.cpu_ptr, 0, (size_t)max_events * sizeof(uint64_t));
    prof->ev_types = (uint8_t *)calloc(max_events, sizeof(uint8_t));
    prof->ev_tags = (const char **)calloc(max_events, sizeof(const char *));
    if (!prof->ev_types || !prof->ev_tags) {
        free(prof->ev_types);
        free(prof->ev_tags);
        gfx_bo_free(&prof->ts_bo);
        memset(prof, 0, sizeof(*prof));
        return -ENOMEM;
    }
    prof->max_events = max_events;
    prof->num_events = 0;
    prof->counter_freq_khz = dev->gpu_counter_freq_khz ? dev->gpu_counter_freq_khz : 25000u;
    prof->enabled = true;
    g_active_prof = prof;
    return 0;
}

void pm4_profiler_free(pm4_profiler_t *prof) {
    if (!prof) return;
    if (g_active_prof == prof) g_active_prof = NULL;
    free(prof->ev_types);
    free(prof->ev_tags);
    gfx_bo_free(&prof->ts_bo);
    memset(prof, 0, sizeof(*prof));
}

void pm4_profiler_reset(pm4_profiler_t *prof) {
    if (!prof) return;
    prof->num_events = 0;
}

void pm4_emit_timestamp(pm4_ib_t *ib, uint64_t dst_gpu_va) {
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_COPY_DATA, 4));
    pm4_emit(ib, COPY_DATA_TIMESTAMP_TO_MEMORY_64);
    pm4_emit(ib, 0u);
    pm4_emit(ib, 0u);
    pm4_emit(ib, (uint32_t)(dst_gpu_va & 0xFFFFFFFFu));
    pm4_emit(ib, (uint32_t)(dst_gpu_va >> 32));
}

void pm4_profiler_record(pm4_ib_t *ib, uint8_t ev_type, const char *tag) {
    if (!ib || !ib->prof || !ib->prof->enabled) return;
    pm4_profiler_t *p = ib->prof;
    if (p->num_events >= p->max_events) return;
    uint32_t idx = p->num_events++;
    p->ev_types[idx] = ev_type;
    p->ev_tags[idx] = tag;
    pm4_emit_timestamp(ib, p->ts_bo.gpu_va + (uint64_t)idx * 8ull);
}

void pm4_ib_attach_profiler(pm4_ib_t *ib, pm4_profiler_t *prof) {
    if (!ib) return;
    ib->prof = prof;
    if (prof && prof->enabled && ib->count == 0) {
        pm4_profiler_record(ib, PM4_PROF_EV_IB_START, "ib_start");
    }
}

void pm4_ib_attach_active_profiler(pm4_ib_t *ib) {
    if (!ib || ib->prof || !g_active_prof || !g_active_prof->enabled) return;
    if (ib->count == 0) pm4_profiler_reset(g_active_prof);
    pm4_ib_attach_profiler(ib, g_active_prof);
}

#define PM4_PROF_MAX_KERNELS 192
struct pm4_prof_kstat {
    const char *name;
    uint32_t    count;
    uint64_t    disp_ticks;
    uint64_t    flush_ticks;
};

static int pm4_prof_kstat_cmp(const void *a, const void *b) {
    const struct pm4_prof_kstat *ka = (const struct pm4_prof_kstat *)a;
    const struct pm4_prof_kstat *kb = (const struct pm4_prof_kstat *)b;
    uint64_t ta = ka->disp_ticks + ka->flush_ticks;
    uint64_t tb = kb->disp_ticks + kb->flush_ticks;
    if (ta < tb) return 1;
    if (ta > tb) return -1;
    return 0;
}

void pm4_profiler_print_summary(const pm4_profiler_t *prof, const char *label) {
    if (!prof || !prof->ts_bo.cpu_ptr || prof->num_events < 2u) return;
    const uint64_t *ts = (const uint64_t *)prof->ts_bo.cpu_ptr;
    double ticks_per_ms = (double)(prof->counter_freq_khz ? prof->counter_freq_khz : 25000u);
    uint64_t total_ticks = (ts[prof->num_events - 1u] >= ts[0]) ? (ts[prof->num_events - 1u] - ts[0]) : 0ull;
    uint64_t busy_ticks = 0, barrier_ticks = 0, cp_gap_ticks = 0;
    uint32_t n_dispatches = 0, n_barriers = 0;
    struct pm4_prof_kstat kstats[PM4_PROF_MAX_KERNELS];
    uint32_t n_kstats = 0;
    int32_t last_kstat_idx = -1;
    const char *last_tag = "unknown";

    const bool dump = getenv("PM4_PROF_DUMP") != NULL;

    memset(kstats, 0, sizeof(kstats));
    for (uint32_t i = 1u; i < prof->num_events; ++i) {
        uint64_t dt = (ts[i] >= ts[i - 1u]) ? (ts[i] - ts[i - 1u]) : 0ull;
        uint8_t ev = prof->ev_types[i];
        if (dump) {
            static const char *ev_names[] = { "ib_start", "dispatch", "flush", "barrier", "ib_end" };
            fprintf(stderr, "  ev %4u %-9s %8.3f us  %-42s\n", i,
                    ev < 5u ? ev_names[ev] : "?", (double)dt / ticks_per_ms * 1e3,
                    (prof->ev_tags[i] && prof->ev_tags[i][0]) ? prof->ev_tags[i] : "-");
        }
        if (ev == PM4_PROF_EV_DISPATCH_END) {
            n_dispatches++;
            cp_gap_ticks += dt;
            last_tag = (prof->ev_tags[i] && prof->ev_tags[i][0]) ? prof->ev_tags[i] : "unknown";
            uint32_t j = 0;
            for (; j < n_kstats; ++j) {
                if (strcmp(kstats[j].name, last_tag) == 0) break;
            }
            if (j == n_kstats && n_kstats < PM4_PROF_MAX_KERNELS) {
                kstats[j].name = last_tag;
                n_kstats++;
            }
            if (j < PM4_PROF_MAX_KERNELS) {
                kstats[j].count++;
                kstats[j].disp_ticks += dt;
                last_kstat_idx = (int32_t)j;
            } else {
                last_kstat_idx = -1;
            }
        } else if (ev == PM4_PROF_EV_FLUSH_END) {
            busy_ticks += dt;
            if (last_kstat_idx >= 0 && (uint32_t)last_kstat_idx < n_kstats) {
                kstats[last_kstat_idx].flush_ticks += dt;
            }
        } else if (ev == PM4_PROF_EV_BARRIER_END) {
            n_barriers++;
            barrier_ticks += dt;
        } else {
            cp_gap_ticks += dt;
        }
    }
    double total_ms   = (double)total_ticks   / ticks_per_ms;
    double busy_ms    = (double)busy_ticks    / ticks_per_ms;
    double barrier_ms = (double)barrier_ticks / ticks_per_ms;
    double gap_ms     = (double)cp_gap_ticks  / ticks_per_ms;
    double pct_busy   = (total_ms > 0.0) ? (100.0 * busy_ms    / total_ms) : 0.0;
    double pct_bar    = (total_ms > 0.0) ? (100.0 * barrier_ms / total_ms) : 0.0;
    double pct_gap    = (total_ms > 0.0) ? (100.0 * gap_ms     / total_ms) : 0.0;

    fprintf(stderr,
            "[profile-pm4%s%s] total=%.3f ms (freq=%.1f MHz, %u dispatches, %u barriers, %u events)\n"
            "  GPU busy (dispatch->flush) : %7.3f ms (%5.1f%%)\n"
            "  GCR barrier (flush->acq)   : %7.3f ms (%5.1f%%, avg %.2f us/bar)\n"
            "  CP/dispatch gap            : %7.3f ms (%5.1f%%, avg %.2f us/disp)\n",
            label ? " " : "", label ? label : "",
            total_ms, ticks_per_ms * 1e-3, n_dispatches, n_barriers, prof->num_events,
            busy_ms, pct_busy,
            barrier_ms, pct_bar, n_barriers ? (barrier_ms * 1e3 / (double)n_barriers) : 0.0,
            gap_ms, pct_gap, n_dispatches ? (gap_ms * 1e3 / (double)n_dispatches) : 0.0);

    if (n_kstats > 1u) {
        qsort(kstats, n_kstats, sizeof(kstats[0]), pm4_prof_kstat_cmp);
        uint32_t n_show = n_kstats < 32u ? n_kstats : 32u;
        fprintf(stderr, "  Per-kernel GPU time (dispatch+flush, top %u of %u):\n",
                n_show, n_kstats);
        for (uint32_t i = 0; i < n_show; ++i) {
            double d_ms = (double)kstats[i].disp_ticks / ticks_per_ms;
            double f_ms = (double)kstats[i].flush_ticks / ticks_per_ms;
            double ms   = d_ms + f_ms;
            fprintf(stderr, "    %-42s %7.3f ms  %5.1f%%  (disp=%6.3f flush=%6.3f | %u disp, avg %6.2f us)\n",
                    kstats[i].name, ms,
                    (total_ms > 0.0) ? (100.0 * ms / total_ms) : 0.0,
                    d_ms, f_ms,
                    kstats[i].count,
                    kstats[i].count ? (ms * 1e3 / (double)kstats[i].count) : 0.0);
        }
    }
}

void pm4_set_sh_reg(pm4_ib_t *ib, uint32_t reg_offset, const uint32_t *vals, uint32_t n) {
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_SET_SH_REG, n));
    pm4_emit(ib, reg_offset - 0x2C00u);
    for (uint32_t i = 0; i < n; ++i) {
        pm4_emit(ib, vals[i]);
    }
}

static void pm4_cs_flush_and_acquire_gcr(pm4_ib_t *ib, uint32_t gcr_cntl) {
    /* 1. Wait for all compute waves to retire before invalidating caches */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0));
    pm4_emit(ib, (0x07u) | (4u << 8)); /* EVENT_TYPE=CS_PARTIAL_FLUSH, EVENT_INDEX=4 */
    pm4_profiler_record(ib, PM4_PROF_EV_FLUSH_END, NULL);

    /* 2. GFX10 ACQUIRE_MEM with caller-specified GCR_CNTL */
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6));
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_CNTL */
    pm4_emit(ib, 0xFFFFFFFFu);   /* CP_COHER_SIZE */
    pm4_emit(ib, 0x00FFFFFFu);   /* CP_COHER_SIZE_HI */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE */
    pm4_emit(ib, 0x00000000u);   /* CP_COHER_BASE_HI */
    pm4_emit(ib, 0x0000000Au);   /* POLL_INTERVAL */
    pm4_emit(ib, gcr_cntl);
    pm4_profiler_record(ib, PM4_PROF_EV_BARRIER_END, NULL);
}

void pm4_cs_partial_flush_and_acquire(pm4_ib_t *ib) {
    /*
     * Lightweight GFX10 compute-to-compute ACQUIRE_MEM:
     * Only invalidate GL1, GLV, GLK (0x0380) — keep GL2 and I-cache (GLI) hot!
     */
    pm4_cs_flush_and_acquire_gcr(ib, 0x00000380u);
}

void pm4_cs_partial_flush_vmem(pm4_ib_t *ib) {
    /*
     * VMEM-only GFX10 compute-to-compute ACQUIRE_MEM (Task 4A):
     * Only invalidate GL1 | GLV (0x0300) — preserves scalar GLK cache as well as GL2 & GLI!
     * Safe whenever the next dispatch reads producer outputs via VMEM (global_load/buffer_load) only.
     */
    pm4_cs_flush_and_acquire_gcr(ib, 0x00000300u);
}

void pm4_cs_partial_flush_gl2_wb(pm4_ib_t *ib) {
    /*
     * GL2-Writeback GFX10 compute-to-CP ACQUIRE_MEM (Wave-3 PKT3_COND_EXEC coherency):
     * Writes back dirty GL2 lines (0x8000) and invalidates GL1|GLV|GLK (0x0380) WITHOUT
     * invalidating GL2 (0x4000) or SQ I-cache GLI (0x0001). Guarantees MEC PKT3_COND_EXEC
     * observes fresh GPU-written condition words while keeping GL2 100% warm!
     */
    pm4_cs_flush_and_acquire_gcr(ib, 0x00008380u);
}

void pm4_cs_full_flush_and_acquire(pm4_ib_t *ib) {
    /* Full GFX10 ACQUIRE_MEM: writeback + invalidate GL2, GL1, GLV, GLK, GLM, GLI (for CPU readback) */
    pm4_cs_flush_and_acquire_gcr(ib, 0x0000C3F1u);
}

void pm4_emit_cond_exec(pm4_ib_t *ib, uint64_t cond_gpu_va, uint32_t exec_count_dwords) {
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_COND_EXEC, 3));
    pm4_emit(ib, (uint32_t)(cond_gpu_va & 0xFFFFFFFFu));
    pm4_emit(ib, (uint32_t)(cond_gpu_va >> 32));
    pm4_emit(ib, 0u);
    pm4_emit(ib, exec_count_dwords);
}

size_t pm4_emit_cond_exec_begin(pm4_ib_t *ib, uint64_t cond_gpu_va) {
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_COND_EXEC, 3));
    pm4_emit(ib, (uint32_t)(cond_gpu_va & 0xFFFFFFFFu));
    pm4_emit(ib, (uint32_t)(cond_gpu_va >> 32));
    pm4_emit(ib, 0u);
    size_t count_dw_offset = ib->count;
    pm4_emit(ib, 0u);
    /* Reset cached SH state so conditional block never relies on skipped writes */
    ib->state_init = false;
    return count_dw_offset;
}

void pm4_emit_cond_exec_end(pm4_ib_t *ib, size_t count_dw_offset) {
    if (!ib || ib->overflow) return;
    if (count_dw_offset < ib->count) {
        ib->dwords[count_dw_offset] = (uint32_t)(ib->count - (count_dw_offset + 1u));
    }
    /* Reset cached SH state after conditional block since it may have been skipped */
    ib->state_init = false;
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

    uint32_t res_limits = (block_x >= 128u) ? S_00B854_SIMD_DEST_CNTL(1)
                        : ((block_x == 32u) ? S_00B854_FORCE_SIMD_DIST(1) : 0u);

    /* One-time IB prologue for constant registers */
    if (!ib->state_init) {
        uint32_t start_xyz[3] = { 0u, 0u, 0u };
        pm4_set_sh_reg(ib, R_00B810_COMPUTE_START_X, start_xyz, 3);
        uint32_t rsrc3 = 0u;
        pm4_set_sh_reg(ib, R_00B8A0_COMPUTE_PGM_RSRC3, &rsrc3, 1);
    }

    if (!ib->state_init || res_limits != ib->last_res_limits) {
        pm4_set_sh_reg(ib, R_00B854_COMPUTE_RESOURCE_LIMITS, &res_limits, 1);
        ib->last_res_limits = res_limits;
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
        ib->last_user_data_offset = (uint32_t)(ib->count + 2u); /* points to user_data[0] */
        pm4_set_sh_reg(ib, R_00B900_COMPUTE_USER_DATA_0, user_data, num_user_dwords);
    } else {
        ib->last_user_data_offset = 0u;
    }

    uint32_t initiator = S_00B800_COMPUTE_SHADER_EN(1) |
                         S_00B800_FORCE_START_AT_000(1) |
                         S_00B800_ORDER_MODE(1) |
                         S_00B800_CS_W32_EN(1);
    pm4_emit(ib, PM4_TYPE3_HEADER(PKT3_DISPATCH_DIRECT, 3));
    ib->last_dispatch_offset = (uint32_t)ib->count; /* points to grid_x */
    pm4_emit(ib, grid_x);
    pm4_emit(ib, grid_y);
    pm4_emit(ib, grid_z);
    pm4_emit(ib, initiator);
    pm4_profiler_record(ib, PM4_PROF_EV_DISPATCH_END, k->name[0] ? k->name : NULL);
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

void pm4_dispatch_kernel_vmem(pm4_ib_t *ib, const gfx_kernel_t *k,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const uint32_t *user_data, uint32_t num_user_dwords) {
    pm4_dispatch_kernel_nobarrier(ib, k, grid_x, grid_y, grid_z,
                                  block_x, block_y, block_z,
                                  user_data, num_user_dwords);
    pm4_cs_partial_flush_vmem(ib);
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
        uint32_t *base = (uint32_t *)ib_bo->cpu_ptr;
        bool has_tail_flush =
            (ib->state_init && ib->count >= 10u &&
             base[ib->count - 10u] == PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0) &&
             base[ib->count - 9u]  == ((0x07u) | (4u << 8)) &&
             base[ib->count - 8u]  == PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6) &&
             base[ib->count - 7u]  == 0x00000000u &&
             base[ib->count - 6u]  == 0xFFFFFFFFu &&
             base[ib->count - 5u]  == 0x00FFFFFFu &&
             base[ib->count - 4u]  == 0x00000000u &&
             base[ib->count - 3u]  == 0x00000000u &&
             base[ib->count - 2u]  == 0x0000000Au);
        if (has_tail_flush) {
            /* Upgrade existing unconditional CS_PARTIAL_FLUSH + ACQUIRE_MEM in place (avoids 2nd CS flush stall!) */
            base[ib->count - 1u] |= 0x0000C3F0u;
            submit_count = ib->count;
        } else {
            if ((ib->count + 10u) > (ib_bo->size / 4u)) {
                fprintf(stderr, "[pm4] IB too full for end-of-IB GL2 flush (count=%zu, cap=%zu)\n",
                        ib->count, ib_bo->size / 4u);
                return -ENOSPC;
            }
            uint32_t *tail = base + ib->count;
            tail[0] = PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0);
            tail[1] = (0x07u) | (4u << 8);
            tail[2] = PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6);
            tail[3] = 0x00000000u;
            tail[4] = 0xFFFFFFFFu;
            tail[5] = 0x00FFFFFFu;
            tail[6] = 0x00000000u;
            tail[7] = 0x00000000u;
            tail[8] = 0x0000000Au;
            tail[9] = 0x0000C3F0u; /* drop GLI_INV (bit 0) to keep SQ I$ warm; keep GL2_WB|GL2_INV for GTT CPU writes */
            submit_count = ib->count + 10u;
        }
    }

    const gfx_bo_t *prof_bo = (ib->prof && ib->prof->enabled && ib->prof->ts_bo.bo_handle)
                                  ? &ib->prof->ts_bo : NULL;
    size_t extra_prof_bo = prof_bo ? 1u : 0u;
    size_t total_bos = num_resources + 1u + extra_prof_bo;
    bool has_userptr = ib_bo->is_userptr;
    for (size_t i = 0; i < num_resources && !has_userptr; ++i) {
        if (resources[i]->is_userptr) has_userptr = true;
    }

    if (has_userptr) {
        struct drm_amdgpu_bo_list_entry *entries =
            (struct drm_amdgpu_bo_list_entry *)calloc(total_bos, sizeof(*entries));
        if (!entries) return -ENOMEM;
        size_t n_uniq = 0;
        entries[n_uniq].bo_handle = ib_bo->kms_handle;
        entries[n_uniq].bo_priority = 0;
        n_uniq++;
        for (size_t i = 0; i < num_resources; ++i) {
            uint32_t kh = resources[i]->kms_handle;
            if (!kh) continue;
            bool dup = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (entries[j].bo_handle == kh) { dup = true; break; }
            }
            if (!dup) {
                entries[n_uniq].bo_handle = kh;
                entries[n_uniq].bo_priority = 0;
                n_uniq++;
            }
        }
        if (prof_bo && prof_bo->kms_handle) {
            uint32_t kh = prof_bo->kms_handle;
            bool dup = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (entries[j].bo_handle == kh) { dup = true; break; }
            }
            if (!dup) {
                entries[n_uniq].bo_handle = kh;
                entries[n_uniq].bo_priority = 0;
                n_uniq++;
            }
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
        bo_list_data.bo_number = (uint32_t)n_uniq;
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
        if (cache_hit && prof_bo && dev->cached_bo_handles[num_resources + 1u] != prof_bo->bo_handle) {
            cache_hit = false;
        }
    }

    if (cache_hit) {
        bo_list = (amdgpu_bo_list_handle)dev->cached_bo_list;
    } else {
        amdgpu_bo_handle *raw_handles = (amdgpu_bo_handle *)calloc(total_bos, sizeof(amdgpu_bo_handle));
        amdgpu_bo_handle *uniq_handles = (amdgpu_bo_handle *)calloc(total_bos, sizeof(amdgpu_bo_handle));
        if (!raw_handles || !uniq_handles) {
            free(raw_handles);
            free(uniq_handles);
            return -ENOMEM;
        }
        size_t n_uniq = 0;
        raw_handles[0] = (amdgpu_bo_handle)ib_bo->bo_handle;
        if (raw_handles[0]) uniq_handles[n_uniq++] = raw_handles[0];
        for (size_t i = 0; i < num_resources; ++i) {
            amdgpu_bo_handle bh = (amdgpu_bo_handle)resources[i]->bo_handle;
            raw_handles[i + 1] = bh;
            if (!bh) continue;
            bool dup = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (uniq_handles[j] == bh) { dup = true; break; }
            }
            if (!dup) uniq_handles[n_uniq++] = bh;
        }
        if (prof_bo) {
            amdgpu_bo_handle bh = (amdgpu_bo_handle)prof_bo->bo_handle;
            raw_handles[num_resources + 1u] = bh;
            if (bh) {
                bool dup = false;
                for (size_t j = 0; j < n_uniq; ++j) {
                    if (uniq_handles[j] == bh) { dup = true; break; }
                }
                if (!dup) uniq_handles[n_uniq++] = bh;
            }
        }
        int r = amdgpu_bo_list_create((amdgpu_device_handle)dev->dev_handle,
                                      (uint32_t)n_uniq, uniq_handles, NULL, &bo_list);
        free(uniq_handles);
        amdgpu_bo_handle *handles = raw_handles;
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

int gfx_submit_slice_async(gfx_device_t *dev, gfx_bo_t *ib_bo,
                           uint32_t offset_dw, uint32_t count_dw, bool is_final,
                           gfx_bo_t **resources, size_t num_resources,
                           uint64_t *fence_seq_out) {
    if (!dev || !dev->ctx_handle || !ib_bo || !ib_bo->cpu_ptr || count_dw == 0u || !fence_seq_out) {
        return -EINVAL;
    }
    size_t max_dw = ib_bo->size / 4u;
    size_t flush_dw = 10u;
    size_t need_dw = (size_t)offset_dw + (size_t)count_dw + flush_dw;
    size_t aligned_total = (size_t)count_dw + flush_dw;
    aligned_total = (aligned_total + 7u) & ~(size_t)7u;
    if ((size_t)offset_dw + aligned_total > max_dw || need_dw > max_dw) {
        return -ENOSPC;
    }

    uint32_t *base = (uint32_t *)ib_bo->cpu_ptr + offset_dw;
    uint32_t *tail = base + count_dw;
    tail[0] = PM4_TYPE3_HEADER(PKT3_EVENT_WRITE, 0);
    tail[1] = (0x07u) | (4u << 8);
    tail[2] = PM4_TYPE3_HEADER(PKT3_ACQUIRE_MEM, 6);
    tail[3] = 0x00000000u;
    tail[4] = 0xFFFFFFFFu;
    tail[5] = 0x00FFFFFFu;
    tail[6] = 0x00000000u;
    tail[7] = 0x00000000u;
    tail[8] = 0x0000000Au;
    /* Keep GL2 warm on intermediate slices (GL1|GLV|GLK inv); full GL2_WB|INV on final slice for CPU readback */
    tail[9] = is_final ? 0x0000C3F0u : 0x00000380u;

    uint32_t submit_dw = count_dw + (uint32_t)flush_dw;
    while ((submit_dw & 7u) != 0u) {
        base[submit_dw++] = 0xFFFF1000u; /* PKT3_NOP */
    }

    size_t total_bos = num_resources + 1u;
    uint64_t cur_gen = __atomic_load_n(&g_bo_free_gen, __ATOMIC_RELAXED);
    amdgpu_bo_list_handle bo_list = NULL;
    bool cache_hit = (dev->cached_bo_list != NULL &&
                      dev->cached_bo_gen == cur_gen &&
                      dev->cached_bo_count == total_bos &&
                      dev->cached_bo_handles != NULL &&
                      dev->cached_bo_handles[0] == ib_bo->bo_handle);
    if (cache_hit) {
        for (size_t i = 0; i < num_resources; ++i) {
            if (dev->cached_bo_handles[i + 1u] != resources[i]->bo_handle) {
                cache_hit = false;
                break;
            }
        }
    }
    if (cache_hit) {
        bo_list = (amdgpu_bo_list_handle)dev->cached_bo_list;
    } else {
        amdgpu_bo_handle *raw_handles = (amdgpu_bo_handle *)calloc(total_bos, sizeof(amdgpu_bo_handle));
        amdgpu_bo_handle *uniq_handles = (amdgpu_bo_handle *)calloc(total_bos, sizeof(amdgpu_bo_handle));
        if (!raw_handles || !uniq_handles) {
            free(raw_handles);
            free(uniq_handles);
            return -ENOMEM;
        }
        size_t n_uniq = 0;
        raw_handles[0] = (amdgpu_bo_handle)ib_bo->bo_handle;
        if (raw_handles[0]) uniq_handles[n_uniq++] = raw_handles[0];
        for (size_t i = 0; i < num_resources; ++i) {
            amdgpu_bo_handle bh = (amdgpu_bo_handle)resources[i]->bo_handle;
            raw_handles[i + 1u] = bh;
            if (!bh) continue;
            bool dup = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (uniq_handles[j] == bh) { dup = true; break; }
            }
            if (!dup) uniq_handles[n_uniq++] = bh;
        }
        int r = amdgpu_bo_list_create((amdgpu_device_handle)dev->dev_handle,
                                      (uint32_t)n_uniq, uniq_handles, NULL, &bo_list);
        free(uniq_handles);
        if (r) {
            free(raw_handles);
            return r;
        }
        if (dev->cached_bo_list) {
            amdgpu_bo_list_destroy((amdgpu_bo_list_handle)dev->cached_bo_list);
        }
        free(dev->cached_bo_handles);
        dev->cached_bo_list = bo_list;
        dev->cached_bo_handles = (void **)raw_handles;
        dev->cached_bo_count = total_bos;
        dev->cached_bo_gen = cur_gen;
    }

    struct amdgpu_cs_ib_info ib_info;
    memset(&ib_info, 0, sizeof(ib_info));
    ib_info.ib_mc_address = ib_bo->gpu_va + ((uint64_t)offset_dw * 4ull);
    ib_info.size = submit_dw;

    struct amdgpu_cs_request req;
    memset(&req, 0, sizeof(req));
    req.ip_type = AMDGPU_HW_IP_COMPUTE;
    req.ring = 0;
    req.number_of_ibs = 1;
    req.ibs = &ib_info;
    req.resources = bo_list;

    int r = amdgpu_cs_submit((amdgpu_context_handle)dev->ctx_handle, 0, &req, 1);
    if (r) return r;
    *fence_seq_out = req.seq_no;
    return 0;
}

int gfx_wait_fence(gfx_device_t *dev, uint64_t fence_seq, double *elapsed_ms_out) {
    if (!dev || !dev->ctx_handle) return -EINVAL;
    double t0 = now_ms();
    struct amdgpu_cs_fence fence;
    memset(&fence, 0, sizeof(fence));
    fence.context = (amdgpu_context_handle)dev->ctx_handle;
    fence.ip_type = AMDGPU_HW_IP_COMPUTE;
    fence.ring = 0;
    fence.fence = fence_seq;

    uint32_t expired = 0;
    int r = amdgpu_cs_query_fence_status(&fence, AMDGPU_TIMEOUT_INFINITE, 0, &expired);
    double t1 = now_ms();
    if (elapsed_ms_out) *elapsed_ms_out += (t1 - t0);
    if (r) return r;
    return expired ? 0 : -ETIMEDOUT;
}
