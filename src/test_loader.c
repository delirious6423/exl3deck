/*
 * test_loader.c — End-to-end C11 test for safetensors_loader.c
 */

#include "safetensors_loader.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <shard.safetensors>\n", argv[0]);
        return 1;
    }

    st_file_t st;
    if (st_open(&st, argv[1]) != 0) {
        fprintf(stderr, "[test_loader] FAIL: could not open %s\n", argv[1]);
        return 1;
    }

    printf("[test_loader] Loaded %zu tensors from %s (data_base=%zu, file_size=%zu)\n",
           st.num_tensors, argv[1], st.data_base_offset, st.file_size);

    for (size_t i = 0; i < st.num_tensors; ++i) {
        const st_tensor_t *t = &st.tensors[i];
        printf("  - %-48s dtype=%-7s nbytes=%zu shape=[",
               t->name, st_dtype_str(t->dtype), st_tensor_nbytes(t));
        for (uint32_t d = 0; d < t->ndim; ++d) {
            printf("%s%llu", d ? "," : "", (unsigned long long)t->shape[d]);
        }
        printf("]\n");
    }

    const st_tensor_t *w = st_find(&st, "model.layers.9.attn.wo_ud.weight");
    const st_tensor_t *s = st_find(&st, "model.layers.9.attn.wo_ud.weight_scale_inv");
    const st_tensor_t *tr = st_find(&st, "model.layers.9.mlp.experts.0.down_proj.trellis");
    const st_tensor_t *df = st_find(&st, "dflash2.layers.0.proj.weight");

    assert(w && w->dtype == ST_DTYPE_F8_E4M3 && st_tensor_nbytes(w) == 128u * 256u);
    assert(s && s->dtype == ST_DTYPE_F32 && st_tensor_nbytes(s) == 8u);
    assert(tr && tr->dtype == ST_DTYPE_U16 && st_tensor_nbytes(tr) == 16u * 16u * 2u);
    assert(df && df->dtype == ST_DTYPE_U8 && st_tensor_nbytes(df) == 64u * 128u);

    const float *scales = (const float *)st_tensor_data(&st, s);
    assert(scales[0] == 0.0625f && scales[1] == 0.125f);

    printf("[test_loader] PASS: all tensor lookups, dtypes, shapes, and scale values verified.\n");
    st_close(&st);
    return 0;
}
