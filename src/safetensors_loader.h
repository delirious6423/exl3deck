/*
 * safetensors_loader.h — Zero-dependency C11 mmap safetensors loader (Wave-3 Wyhash64 O(1) Index)
 * Target: grant-ai/Inkling-2-Mini-EXL3 sharded layout:
 *   - exl3-layer-*.safetensors (24 per-layer EXL3 mcg expert + shared suh shards)
 *   - dense-00001.safetensors  (128x128 OCP E4M3FN Block-FP8 dense/unembed + EXL3-K4 emb)
 *   - dense-00002.safetensors  (NVFP4-4/6 vision encoder)
 *   - dflash2/ shards          (NVFP4-4/6 DFlash2 r4 drafter + 32K shortlist)
 */

#ifndef SAFETENSORS_LOADER_H
#define SAFETENSORS_LOADER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ST_MAX_NAME_LEN 256
#define ST_MAX_DIMS     6
#define ST_MAX_META     32
#define ST_META_KEY_LEN 64
#define ST_META_VAL_LEN 256

typedef enum {
    ST_DTYPE_UNKNOWN = 0,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16,
    ST_DTYPE_F8_E4M3,
    ST_DTYPE_F8_E5M2,
    ST_DTYPE_I32,
    ST_DTYPE_I16,
    ST_DTYPE_U16,
    ST_DTYPE_U8,
    ST_DTYPE_I8
} st_dtype_t;

typedef struct {
    char       name[ST_MAX_NAME_LEN];
    uint32_t   name_len;
    st_dtype_t dtype;
    uint32_t   ndim;
    uint64_t   name_hash;
    uint64_t   shape[ST_MAX_DIMS];
    uint64_t   data_offset_begin; /* relative to data section start */
    uint64_t   data_offset_end;
} st_tensor_t;

typedef struct {
    char key[ST_META_KEY_LEN];
    char val[ST_META_VAL_LEN];
} st_meta_entry_t;

typedef struct {
    int             fd;
    uint8_t        *mapped;
    size_t          file_size;
    size_t          data_base_offset; /* 8 + header_len */
    st_tensor_t    *tensors;
    size_t          num_tensors;
    uint32_t       *ht_slots;         /* Open-addressed Wyhash64 index: 0=empty, idx+1 */
    size_t          ht_mask;          /* (ht_cap - 1), power of 2 */
    st_meta_entry_t meta[ST_MAX_META];/* Parsed __metadata__ string key/value pairs */
    size_t          num_meta;
} st_file_t;

/* Open and mmap a .safetensors shard, parsing its JSON tensor index + __metadata__ in O(N) */
int  st_open(st_file_t *st, const char *path);
void st_close(st_file_t *st);

/* Lookup a string entry parsed from the safetensors __metadata__ header (NULL if absent) */
const char *st_meta_find(const st_file_t *st, const char *key);

/* Advise OS page cache for random access (prevents 128 KiB readahead thrashing on SSD Engram) */
int st_advise_random(const st_file_t *st);

/* O(1) Wyhash64 tensor metadata lookup and zero-copy pointer inside mmap'd file */
const st_tensor_t *st_find(const st_file_t *st, const char *name);
const st_tensor_t *st_find_n(const st_file_t *st, const char *name, size_t name_len);
const uint8_t     *st_tensor_data(const st_file_t *st, const st_tensor_t *t);
size_t             st_tensor_nbytes(const st_tensor_t *t);
const char        *st_dtype_str(st_dtype_t dt);

#ifdef __cplusplus
}
#endif

#endif /* SAFETENSORS_LOADER_H */
