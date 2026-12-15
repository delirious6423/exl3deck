/*
 * inkling2_vision.c — P3 On-Demand NVFP4 ViT Encoder + Zero-Dep Image Codec
 */

#define _POSIX_C_SOURCE 200809L
#include "inkling2_vision.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float vit_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t vit_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man  = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man = (man | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((man + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((man + 0x00001000u) >> 13));
}

static size_t vit_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/* =========================================================================
 * 1. Zero-Dependency Image Decoders (PPM P6/P3, 24/32-bit BMP, Stored PNG, Base64 URI)
 * ========================================================================= */

void ik2_image_free(ik2_rgb_image_t *img) {
    if (!img) return;
    free(img->rgb);
    memset(img, 0, sizeof(*img));
}

static int decode_ppm(const uint8_t *data, size_t len, ik2_rgb_image_t *out) {
    if (len < 8u || data[0] != 'P' || (data[1] != '6' && data[1] != '3')) return -EINVAL;
    bool binary = (data[1] == '6');
    size_t pos = 2u;
    uint32_t hdr[3] = {0u, 0u, 0u};
    for (int f = 0; f < 3; ++f) {
        while (pos < len) {
            if (data[pos] == '#') {
                while (pos < len && data[pos] != '\n') pos++;
            } else if (isspace(data[pos])) {
                pos++;
            } else {
                break;
            }
        }
        if (pos >= len || !isdigit(data[pos])) return -EINVAL;
        uint64_t val = 0u;
        while (pos < len && isdigit(data[pos])) {
            val = val * 10u + (uint64_t)(data[pos++] - '0');
            if (val > 16384u) return -EINVAL;
        }
        hdr[f] = (uint32_t)val;
    }
    if (hdr[0] == 0u || hdr[1] == 0u || hdr[2] == 0u || hdr[2] > 255u) return -EINVAL;
    if (pos >= len || !isspace(data[pos])) return -EINVAL;
    pos++;

    size_t npix = (size_t)hdr[0] * (size_t)hdr[1];
    size_t nbytes = npix * 3u;
    uint8_t *rgb = (uint8_t *)malloc(nbytes);
    if (!rgb) return -ENOMEM;

    if (binary) {
        if (pos + nbytes > len) { free(rgb); return -EINVAL; }
        memcpy(rgb, data + pos, nbytes);
    } else {
        for (size_t i = 0u; i < nbytes; ++i) {
            while (pos < len && isspace(data[pos])) pos++;
            if (pos >= len || !isdigit(data[pos])) { free(rgb); return -EINVAL; }
            uint32_t v = 0u;
            while (pos < len && isdigit(data[pos])) v = v * 10u + (uint32_t)(data[pos++] - '0');
            rgb[i] = (uint8_t)((v * 255u) / hdr[2]);
        }
    }
    out->rgb    = rgb;
    out->width  = hdr[0];
    out->height = hdr[1];
    return 0;
}

static uint32_t rd_le32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int decode_bmp(const uint8_t *data, size_t len, ik2_rgb_image_t *out) {
    if (len < 54u || data[0] != 'B' || data[1] != 'M') return -EINVAL;
    uint32_t pix_off = rd_le32(data + 10);
    int32_t  w       = (int32_t)rd_le32(data + 18);
    int32_t  h_raw   = (int32_t)rd_le32(data + 22);
    uint16_t bpp     = (uint16_t)(data[28] | ((uint16_t)data[29] << 8));
    uint32_t comp    = rd_le32(data + 30);
    bool top_down    = (h_raw < 0);
    uint32_t h       = (uint32_t)(top_down ? -h_raw : h_raw);
    if (w <= 0 || h == 0u || w > 16384 || h > 16384u || comp != 0u || (bpp != 24u && bpp != 32u)) {
        return -EINVAL;
    }
    uint32_t spp = bpp / 8u;
    size_t row_stride = (((size_t)w * (size_t)spp) + 3u) & ~(size_t)3u;
    if ((size_t)pix_off + row_stride * (size_t)h > len) return -EINVAL;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!rgb) return -ENOMEM;
    for (uint32_t y = 0u; y < h; ++y) {
        uint32_t src_y = top_down ? y : (h - 1u - y);
        const uint8_t *srow = data + pix_off + (size_t)src_y * row_stride;
        uint8_t *drow = rgb + (size_t)y * (size_t)w * 3u;
        for (uint32_t x = 0u; x < (uint32_t)w; ++x) {
            drow[x * 3u + 0u] = srow[x * spp + 2u];
            drow[x * 3u + 1u] = srow[x * spp + 1u];
            drow[x * 3u + 2u] = srow[x * spp + 0u];
        }
    }
    out->rgb    = rgb;
    out->width  = (uint32_t)w;
    out->height = h;
    return 0;
}

static uint8_t png_paeth(uint8_t a, uint8_t b, uint8_t c) {
    int p = (int)a + (int)b - (int)c;
    int pa = abs(p - (int)a), pb = abs(p - (int)b), pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    return (pb <= pc) ? b : c;
}

/* Decode uncompressed (zlib stored BTYPE=00) 8-bit RGB/RGBA PNGs cleanly with zero deps */
static int decode_png_stored(const uint8_t *data, size_t len, ik2_rgb_image_t *out) {
    static const uint8_t sig[8] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
    if (len < 33u || memcmp(data, sig, 8) != 0) return -EINVAL;

    uint32_t w = 0u, h = 0u;
    uint8_t depth = 0u, ctype = 0u;
    uint8_t *idat = NULL;
    size_t idat_len = 0u, idat_cap = 0u;

    size_t pos = 8u;
    while (pos + 12u <= len) {
        uint32_t clen = rd_be32(data + pos);
        const uint8_t *ctype4 = data + pos + 4u;
        if (pos + 12u + (size_t)clen > len) break;
        const uint8_t *cdata = data + pos + 8u;
        if (memcmp(ctype4, "IHDR", 4) == 0 && clen >= 13u) {
            w = rd_be32(cdata);
            h = rd_be32(cdata + 4);
            depth = cdata[8];
            ctype = cdata[9];
        } else if (memcmp(ctype4, "IDAT", 4) == 0 && clen > 0u) {
            if (idat_len + clen > idat_cap) {
                size_t nc = idat_cap ? idat_cap * 2u : (size_t)clen + 4096u;
                while (nc < idat_len + clen) nc *= 2u;
                uint8_t *g = (uint8_t *)realloc(idat, nc);
                if (!g) { free(idat); return -ENOMEM; }
                idat = g;
                idat_cap = nc;
            }
            memcpy(idat + idat_len, cdata, clen);
            idat_len += clen;
        } else if (memcmp(ctype4, "IEND", 4) == 0) {
            break;
        }
        pos += 12u + (size_t)clen;
    }
    if (w == 0u || h == 0u || w > 8192u || h > 8192u || depth != 8u ||
        (ctype != 2u && ctype != 6u) || !idat || idat_len < 7u) {
        free(idat);
        return -ENOTSUP;
    }

    uint32_t bpp = (ctype == 6u) ? 4u : 3u;
    size_t raw_row = 1u + (size_t)w * (size_t)bpp;
    size_t raw_tot = raw_row * (size_t)h;
    uint8_t *raw = (uint8_t *)malloc(raw_tot);
    if (!raw) { free(idat); return -ENOMEM; }

    /* Parse zlib header (2 bytes) + sequence of stored deflate blocks (BTYPE=00) */
    size_t ip = 2u, op = 0u;
    bool ok = true;
    while (ip < idat_len && op < raw_tot) {
        uint8_t hdr = idat[ip++];
        uint8_t btype = (hdr >> 1) & 3u;
        if (btype != 0u || ip + 4u > idat_len) { ok = false; break; }
        uint16_t blen  = (uint16_t)(idat[ip] | ((uint16_t)idat[ip + 1] << 8));
        uint16_t nblen = (uint16_t)(idat[ip + 2] | ((uint16_t)idat[ip + 3] << 8));
        ip += 4u;
        if ((uint16_t)(blen ^ 0xFFFFu) != nblen || ip + blen > idat_len || op + blen > raw_tot) {
            ok = false; break;
        }
        memcpy(raw + op, idat + ip, blen);
        ip += blen;
        op += blen;
        if (hdr & 1u) break;
    }
    free(idat);
    if (!ok || op != raw_tot) { free(raw); return -ENOTSUP; }

    /* Unfilter scanlines (None/Sub/Up/Average/Paeth) */
    size_t stride = (size_t)w * (size_t)bpp;
    uint8_t *recon = (uint8_t *)calloc(1u, stride * (size_t)h);
    uint8_t *rgb   = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!recon || !rgb) { free(raw); free(recon); free(rgb); return -ENOMEM; }

    for (uint32_t y = 0u; y < h; ++y) {
        uint8_t filt = raw[(size_t)y * raw_row];
        const uint8_t *src = raw + (size_t)y * raw_row + 1u;
        uint8_t *cur  = recon + (size_t)y * stride;
        const uint8_t *prev = (y > 0u) ? (recon + (size_t)(y - 1u) * stride) : NULL;
        for (size_t x = 0u; x < stride; ++x) {
            uint8_t a = (x >= bpp) ? cur[x - bpp] : 0u;
            uint8_t b = prev ? prev[x] : 0u;
            uint8_t c = (prev && x >= bpp) ? prev[x - bpp] : 0u;
            uint8_t v = src[x];
            if (filt == 1u)      v = (uint8_t)(v + a);
            else if (filt == 2u) v = (uint8_t)(v + b);
            else if (filt == 3u) v = (uint8_t)(v + (((unsigned)a + (unsigned)b) >> 1));
            else if (filt == 4u) v = (uint8_t)(v + png_paeth(a, b, c));
            cur[x] = v;
        }
        uint8_t *drow = rgb + (size_t)y * (size_t)w * 3u;
        for (uint32_t x = 0u; x < w; ++x) {
            drow[x * 3u + 0u] = cur[x * bpp + 0u];
            drow[x * 3u + 1u] = cur[x * bpp + 1u];
            drow[x * 3u + 2u] = cur[x * bpp + 2u];
        }
    }
    free(raw);
    free(recon);
    out->rgb    = rgb;
    out->width  = w;
    out->height = h;
    return 0;
}

int ik2_image_decode_bytes(const uint8_t *data, size_t len, ik2_rgb_image_t *out) {
    if (!data || len < 8u || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    if (data[0] == 'P' && (data[1] == '6' || data[1] == '3')) return decode_ppm(data, len, out);
    if (data[0] == 'B' && data[1] == 'M')                     return decode_bmp(data, len, out);
    if (data[0] == 0x89 && data[1] == 'P')                    return decode_png_stored(data, len, out);
    return -ENOTSUP;
}

static int vit_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

int ik2_image_load_source(const char *path_or_uri, ik2_rgb_image_t *out) {
    if (!path_or_uri || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    /* Handle `data:image/...;base64,<payload>` URIs */
    if (strncmp(path_or_uri, "data:", 5) == 0) {
        const char *b64 = strstr(path_or_uri, "base64,");
        if (!b64) return -EINVAL;
        b64 += 7;
        size_t slen = strlen(b64);
        size_t cap = (slen * 3u) / 4u + 16u;
        uint8_t *raw = (uint8_t *)malloc(cap);
        if (!raw) return -ENOMEM;
        size_t out_n = 0u;
        uint32_t acc = 0u;
        int bits = 0;
        for (size_t i = 0u; i < slen; ++i) {
            unsigned char c = (unsigned char)b64[i];
            if (c == '=' || isspace(c)) continue;
            int v = vit_b64_val(c);
            if (v < 0) { free(raw); return -EINVAL; }
            acc = (acc << 6) | (uint32_t)v;
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                raw[out_n++] = (uint8_t)((acc >> bits) & 0xFFu);
            }
        }
        int r = ik2_image_decode_bytes(raw, out_n, out);
        free(raw);
        return r;
    }

    const char *path = (strncmp(path_or_uri, "file://", 7) == 0) ? (path_or_uri + 7) : path_or_uri;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -errno;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -EIO; }
    long fsz = ftell(fp);
    if (fsz <= 0 || fsz > (64l * 1024l * 1024l)) { fclose(fp); return -EINVAL; }
    rewind(fp);
    uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
    if (!raw) { fclose(fp); return -ENOMEM; }
    size_t nr = fread(raw, 1, (size_t)fsz, fp);
    fclose(fp);
    int r = ik2_image_decode_bytes(raw, nr, out);
    free(raw);
    return r;
}

int ik2_image_resize_rgb(const ik2_rgb_image_t *src, uint32_t out_w, uint32_t out_h,
                         ik2_rgb_image_t *dst) {
    if (!src || !src->rgb || src->width == 0u || src->height == 0u ||
        out_w == 0u || out_h == 0u || !dst) return -EINVAL;
    uint8_t *rgb = (uint8_t *)malloc((size_t)out_w * (size_t)out_h * 3u);
    if (!rgb) return -ENOMEM;

    for (uint32_t y = 0u; y < out_h; ++y) {
        float fy = ((float)y + 0.5f) * ((float)src->height / (float)out_h) - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        uint32_t y0 = (uint32_t)fy;
        uint32_t y1 = (y0 + 1u < src->height) ? (y0 + 1u) : (src->height - 1u);
        float wy = fy - (float)y0;
        for (uint32_t x = 0u; x < out_w; ++x) {
            float fx = ((float)x + 0.5f) * ((float)src->width / (float)out_w) - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            uint32_t x0 = (uint32_t)fx;
            uint32_t x1 = (x0 + 1u < src->width) ? (x0 + 1u) : (src->width - 1u);
            float wx = fx - (float)x0;
            const uint8_t *p00 = src->rgb + ((size_t)y0 * src->width + x0) * 3u;
            const uint8_t *p01 = src->rgb + ((size_t)y0 * src->width + x1) * 3u;
            const uint8_t *p10 = src->rgb + ((size_t)y1 * src->width + x0) * 3u;
            const uint8_t *p11 = src->rgb + ((size_t)y1 * src->width + x1) * 3u;
            uint8_t *dp = rgb + ((size_t)y * out_w + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                float top = (float)p00[c] * (1.0f - wx) + (float)p01[c] * wx;
                float bot = (float)p10[c] * (1.0f - wx) + (float)p11[c] * wx;
                int v = (int)(top * (1.0f - wy) + bot * wy + 0.5f);
                if (v < 0) v = 0; else if (v > 255) v = 255;
                dp[c] = (uint8_t)v;
            }
        }
    }
    dst->rgb    = rgb;
    dst->width  = out_w;
    dst->height = out_h;
    return 0;
}

/* =========================================================================
 * 2. On-Demand `dense-00002.safetensors` Loader (140 NVFP4 Linears + BF16 Norms)
 * ========================================================================= */

static int vit_copy_tensor(const st_file_t *st, const char *name, const gfx_bo_t *bo,
                           size_t *off_io, uint64_t *va_out) {
    const st_tensor_t *t = st_find(st, name);
    if (!t) return -ENOENT;
    size_t nb = st_tensor_nbytes(t);
    size_t al = vit_align_up(nb, 256u);
    if (*off_io + al > bo->size) return -ENOSPC;
    memcpy((uint8_t *)bo->cpu_ptr + *off_io, st_tensor_data(st, t), nb);
    *va_out = bo->gpu_va + (uint64_t)(*off_io);
    *off_io += al;
    return 0;
}

static int vit_copy_nvfp4(const st_file_t *st, const char *prefix, const gfx_bo_t *bo,
                          size_t *off_io, ik2_nvfp4_lin_t *out) {
    char name[192];
    int r;
    snprintf(name, sizeof(name), "%s.weight", prefix);
    if ((r = vit_copy_tensor(st, name, bo, off_io, &out->w_va)) != 0) return r;
    snprintf(name, sizeof(name), "%s.weight_scale", prefix);
    if ((r = vit_copy_tensor(st, name, bo, off_io, &out->s_va)) != 0) return r;
    snprintf(name, sizeof(name), "%s.weight_scale_2", prefix);
    const st_tensor_t *t2 = st_find(st, name);
    if (!t2 || st_tensor_nbytes(t2) < 4u) return -ENOENT;
    memcpy(&out->scale2_bits, st_tensor_data(st, t2), sizeof(uint32_t));
    return 0;
}

int ik2_vision_load(ik2_vision_ctx_t *v, gfx_device_t *dev,
                    const char *model_dir, const char *mmproj_path) {
    if (!v || !dev) return -EINVAL;
    memset(v, 0, sizeof(*v));

    char path[640];
    if (mmproj_path && mmproj_path[0]) {
        snprintf(path, sizeof(path), "%s", mmproj_path);
    } else if (model_dir && model_dir[0]) {
        snprintf(path, sizeof(path), "%s/dense-00002.safetensors", model_dir);
    } else {
        return -EINVAL;
    }

    if (st_open(&v->st, path) != 0) return -ENOENT;
    v->st_open_ok = true;

    const st_tensor_t *t_patch = st_find(&v->st, "model.visual.backbone.embeddings.patch_embedding.weight");
    const st_tensor_t *t_cls   = st_find(&v->st, "model.visual.backbone.embeddings.class_embedding");
    const st_tensor_t *t_cpos  = st_find(&v->st, "model.visual.backbone.embeddings.cls_position_embedding");
    const st_tensor_t *t_pos   = st_find(&v->st, "model.visual.backbone.embeddings.position_embedding");
    if (!t_patch || !t_cls || !t_cpos || !t_pos) {
        ik2_vision_free(v);
        return -ENOENT;
    }
    v->patch_emb_bf16 = (const uint16_t *)st_tensor_data(&v->st, t_patch);
    v->cls_emb_bf16   = (const uint16_t *)st_tensor_data(&v->st, t_cls);
    v->cls_pos_bf16   = (const uint16_t *)st_tensor_data(&v->st, t_cpos);
    v->pos_emb_bf16   = (const uint16_t *)st_tensor_data(&v->st, t_pos);

    /* Size slab BO tightly from actual shard data size (+2 MiB alignment slack) */
    size_t slab_bytes = vit_align_up(v->st.file_size + 2ull * 1024ull * 1024ull, 4096u);
    int r = gfx_bo_alloc(dev, slab_bytes, false, &v->weights_bo);
    if (r != 0) {
        ik2_vision_free(v);
        return r;
    }

    size_t off = 0u;
    if ((r = vit_copy_tensor(&v->st, "model.visual.backbone.ln_pre.weight", &v->weights_bo, &off, &v->ln_pre_w_va)) != 0) goto fail;
    if ((r = vit_copy_tensor(&v->st, "model.visual.backbone.ln_pre.bias",   &v->weights_bo, &off, &v->ln_pre_b_va)) != 0) goto fail;

    for (uint32_t l = 0u; l < IK2_VIT_LAYERS; ++l) {
        ik2_vit_layer_t *vl = &v->layers[l];
        char pfx[160];
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ln_1.weight", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ln1_w_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ln_1.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ln1_b_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ln_2.weight", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ln2_w_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ln_2.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ln2_b_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ls_1.gamma", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ls1_gamma_va)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.ls_2.gamma", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->ls2_gamma_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.q_proj", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->q_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.q_proj.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->q_bias_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.k_proj", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->k_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.k_proj.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->k_bias_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.v_proj", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->v_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.v_proj.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->v_bias_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.out_proj", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->out_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.self_attn.out_proj.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->out_bias_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.mlp.c_fc", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->c_fc)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.mlp.c_fc.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->c_fc_bias_va)) != 0) goto fail;

        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.mlp.c_proj", l);
        if ((r = vit_copy_nvfp4(&v->st, pfx, &v->weights_bo, &off, &vl->c_proj)) != 0) goto fail;
        snprintf(pfx, sizeof(pfx), "model.visual.backbone.layers.%u.mlp.c_proj.bias", l);
        if ((r = vit_copy_tensor(&v->st, pfx, &v->weights_bo, &off, &vl->c_proj_bias_va)) != 0) goto fail;
    }

    if ((r = vit_copy_nvfp4(&v->st, "model.visual.proj_in",  &v->weights_bo, &off, &v->proj_in))  != 0) goto fail;
    if ((r = vit_copy_nvfp4(&v->st, "model.visual.proj_out", &v->weights_bo, &off, &v->proj_out)) != 0) goto fail;

    v->weights_used = off;
    v->loaded = true;
    return 0;

fail:
    ik2_vision_free(v);
    return r;
}

void ik2_vision_free(ik2_vision_ctx_t *v) {
    if (!v) return;
    gfx_bo_free(&v->weights_bo);
    if (v->st_open_ok) {
        st_close(&v->st);
        v->st_open_ok = false;
    }
    memset(v, 0, sizeof(*v));
}

/* =========================================================================
 * 3. Sub-IB Sliced GPU ViT Forward (23 Layers + 2x2 Spatial Merge + Projector)
 * ========================================================================= */

static void vit_emit_nvfp4(pm4_ib_t *ib, const ik2_kernels_t *k,
                           const ik2_nvfp4_lin_t *lin,
                           uint64_t x_f16_va, uint64_t y_f32_va,
                           uint32_t K, uint32_t N, uint32_t M, bool barrier) {
    if (M >= 16u && (K % 32u) == 0u && k->k_nvfp4_gemm_tiled_m.code_bo.bo_handle != NULL) {
        uint32_t ud[12] = {
            (uint32_t)(lin->w_va & 0xFFFFFFFFu), (uint32_t)(lin->w_va >> 32),
            (uint32_t)(lin->s_va & 0xFFFFFFFFu), (uint32_t)(lin->s_va >> 32),
            (uint32_t)(x_f16_va & 0xFFFFFFFFu),  (uint32_t)(x_f16_va >> 32),
            (uint32_t)(y_f32_va & 0xFFFFFFFFu),  (uint32_t)(y_f32_va >> 32),
            K / 16u, N, lin->scale2_bits, M
        };
        uint32_t gx = (N + 63u) / 64u, gy = (M + 63u) / 64u;
        if (barrier) pm4_dispatch_kernel(ib, &k->k_nvfp4_gemm_tiled_m, gx, gy, 1, 128, 1, 1, ud, 12);
        else         pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_tiled_m, gx, gy, 1, 128, 1, 1, ud, 12);
        return;
    }
    uint32_t gx = (N + 15u) / 16u;
    uint32_t done = 0u;
    while (done < M) {
        uint32_t c = M - done;
        if (c > 8u) c = 8u;
        uint64_t xc = x_f16_va + (uint64_t)done * (uint64_t)K * sizeof(uint16_t);
        uint64_t yc = y_f32_va + (uint64_t)done * (uint64_t)N * sizeof(float);
        uint32_t ud[12] = {
            (uint32_t)(lin->w_va & 0xFFFFFFFFu), (uint32_t)(lin->w_va >> 32),
            (uint32_t)(lin->s_va & 0xFFFFFFFFu), (uint32_t)(lin->s_va >> 32),
            (uint32_t)(xc & 0xFFFFFFFFu),        (uint32_t)(xc >> 32),
            (uint32_t)(yc & 0xFFFFFFFFu),        (uint32_t)(yc >> 32),
            K / 16u, N, lin->scale2_bits, c
        };
        bool last = (done + c == M) && barrier;
        if (last) pm4_dispatch_kernel(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        else      pm4_dispatch_kernel_nobarrier(ib, &k->k_nvfp4_gemm_m, gx, 1, 1, 128, 1, 1, ud, 12);
        done += c;
    }
}

int ik2_vision_encode_rgb(const ik2_vision_ctx_t *v, gfx_device_t *dev,
                          const ik2_kernels_t *kernels,
                          const ik2_rgb_image_t *img,
                          uint32_t max_side_px,
                          float **emb_out, uint32_t *n_vis_tokens_out,
                          double *elapsed_ms_out, uint32_t *num_submits_out) {
    if (!v || !v->loaded || !dev || !kernels || !img || !img->rgb || !emb_out || !n_vis_tokens_out) {
        return -EINVAL;
    }
    if (!kernels->k_vit_layernorm_bf16_f16.code_bo.bo_handle ||
        !kernels->k_vit_bias_layerscale_add.code_bo.bo_handle ||
        !kernels->k_vit_bias_gelu_f16.code_bo.bo_handle ||
        !kernels->k_vit_mhsa_f16.code_bo.bo_handle ||
        !kernels->k_nvfp4_gemm_m.code_bo.bo_handle) {
        return -ENOENT;
    }
    if (max_side_px < 40u) max_side_px = 40u;
    if (max_side_px > 640u) max_side_px = 640u;
    const uint32_t unit = IK2_VIT_PATCH_SIZE * IK2_VIT_MERGE_SIZE; /* 40 px */

    /* Align image dimensions to multiples of 40 px preserving aspect ratio */
    float scale = 1.0f;
    uint32_t max_dim = (img->width > img->height) ? img->width : img->height;
    if (max_dim > max_side_px) scale = (float)max_side_px / (float)max_dim;
    uint32_t tw = (uint32_t)((float)img->width  * scale + 20.0f) / unit * unit;
    uint32_t th = (uint32_t)((float)img->height * scale + 20.0f) / unit * unit;
    if (tw < unit) tw = unit;
    if (th < unit) th = unit;
    if (tw > max_side_px) tw = (max_side_px / unit) * unit;
    if (th > max_side_px) th = (max_side_px / unit) * unit;

    ik2_rgb_image_t resized = {0};
    const ik2_rgb_image_t *use_img = img;
    if (img->width != tw || img->height != th) {
        int rr = ik2_image_resize_rgb(img, tw, th, &resized);
        if (rr != 0) return rr;
        use_img = &resized;
    }

    uint32_t gh = th / IK2_VIT_PATCH_SIZE;
    uint32_t gw = tw / IK2_VIT_PATCH_SIZE;
    uint32_t n_patches = gh * gw;
    uint32_t n_tok = 1u + n_patches; /* CLS + spatial patches */
    uint32_t n_vis = (gh / IK2_VIT_MERGE_SIZE) * (gw / IK2_VIT_MERGE_SIZE);

    /* Allocate transient GPU activation scratch + IB BO (freed on exit => 0 leaked BOs) */
    size_t sz_x_f32   = vit_align_up((size_t)n_tok * IK2_VIT_HIDDEN * sizeof(float), 256u);
    size_t sz_x_f16   = vit_align_up((size_t)n_tok * IK2_VIT_HIDDEN * sizeof(uint16_t), 256u);
    size_t sz_qkv     = vit_align_up((size_t)n_tok * IK2_VIT_HIDDEN * sizeof(float), 256u);
    size_t sz_mlp_f32 = vit_align_up((size_t)n_tok * IK2_VIT_MLP_DIM * sizeof(float), 256u);
    size_t sz_mlp_f16 = vit_align_up((size_t)n_tok * IK2_VIT_MLP_DIM * sizeof(uint16_t), 256u);
    size_t sz_mrg_f16 = vit_align_up((size_t)n_vis * IK2_VIT_PROJ_DIM * sizeof(uint16_t), 256u);
    size_t sz_out_f32 = vit_align_up((size_t)n_vis * IK2_VIT_TEXT_DIM * sizeof(float), 256u);
    size_t total_scr  = sz_x_f32 + sz_x_f16 + 4u * sz_qkv + sz_mlp_f32 + sz_mlp_f16 + sz_mrg_f16 + sz_out_f32;

    gfx_bo_t scr_bo = {0}, ib_bo = {0};
    int r = gfx_bo_alloc(dev, vit_align_up(total_scr, 4096u), false, &scr_bo);
    if (r == 0) r = gfx_bo_alloc(dev, 256u * 1024u, false, &ib_bo);
    if (r != 0) {
        gfx_bo_free(&scr_bo);
        gfx_bo_free(&ib_bo);
        ik2_image_free(&resized);
        return r;
    }

    size_t o = 0u;
    uint64_t x_f32_va   = scr_bo.gpu_va + o; float *x_f32_cpu = (float *)((uint8_t *)scr_bo.cpu_ptr + o); o += sz_x_f32;
    uint64_t x_f16_va   = scr_bo.gpu_va + o; o += sz_x_f16;
    uint64_t q_va       = scr_bo.gpu_va + o; o += sz_qkv;
    uint64_t k_va       = scr_bo.gpu_va + o; o += sz_qkv;
    uint64_t v_va       = scr_bo.gpu_va + o; o += sz_qkv;
    uint64_t y_va       = scr_bo.gpu_va + o; o += sz_qkv;
    uint64_t mlp_f32_va = scr_bo.gpu_va + o; o += sz_mlp_f32;
    uint64_t mlp_f16_va = scr_bo.gpu_va + o; o += sz_mlp_f16;
    uint64_t mrg_f16_va = scr_bo.gpu_va + o; uint16_t *mrg_f16_cpu = (uint16_t *)((uint8_t *)scr_bo.cpu_ptr + o); o += sz_mrg_f16;
    uint64_t out_f32_va = scr_bo.gpu_va + o; float *out_f32_cpu = (float *)((uint8_t *)scr_bo.cpu_ptr + o);

    /* Step A: CPU Patch Embedding [N_patches, 1200] @ patch_emb[1024, 1200]^T + CLS + bilinear pos_emb */
    for (uint32_t d = 0u; d < IK2_VIT_HIDDEN; ++d) {
        x_f32_cpu[d] = vit_bf16_to_f32(v->cls_emb_bf16[d]) + vit_bf16_to_f32(v->cls_pos_bf16[d]);
    }
    float patch_vec[3u * IK2_VIT_PATCH_SIZE * IK2_VIT_PATCH_SIZE]; /* 1200 floats */
    for (uint32_t py = 0u; py < gh; ++py) {
        float pos_y = ((float)py + 0.5f) * ((float)IK2_VIT_POSEMB_GRID / (float)gh) - 0.5f;
        if (pos_y < 0.0f) pos_y = 0.0f;
        uint32_t py0 = (uint32_t)pos_y;
        uint32_t py1 = (py0 + 1u < IK2_VIT_POSEMB_GRID) ? (py0 + 1u) : (IK2_VIT_POSEMB_GRID - 1u);
        float wy = pos_y - (float)py0;
        for (uint32_t px = 0u; px < gw; ++px) {
            float pos_x = ((float)px + 0.5f) * ((float)IK2_VIT_POSEMB_GRID / (float)gw) - 0.5f;
            if (pos_x < 0.0f) pos_x = 0.0f;
            uint32_t px0 = (uint32_t)pos_x;
            uint32_t px1 = (px0 + 1u < IK2_VIT_POSEMB_GRID) ? (px0 + 1u) : (IK2_VIT_POSEMB_GRID - 1u);
            float wx = pos_x - (float)px0;

            /* Extract CHW normalized patch [-1, +1] matching Inkling2ImageProcessor */
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t dy = 0u; dy < IK2_VIT_PATCH_SIZE; ++dy) {
                    const uint8_t *row_px = use_img->rgb + ((size_t)(py * IK2_VIT_PATCH_SIZE + dy) * tw + px * IK2_VIT_PATCH_SIZE) * 3u;
                    for (uint32_t dx = 0u; dx < IK2_VIT_PATCH_SIZE; ++dx) {
                        uint8_t u = row_px[dx * 3u + c];
                        patch_vec[(c * IK2_VIT_PATCH_SIZE + dy) * IK2_VIT_PATCH_SIZE + dx] = (float)u * (2.0f / 255.0f) - 1.0f;
                    }
                }
            }

            float *dst_row = x_f32_cpu + (size_t)(1u + py * gw + px) * IK2_VIT_HIDDEN;
            const uint16_t *pe00 = v->pos_emb_bf16 + (size_t)(py0 * IK2_VIT_POSEMB_GRID + px0) * IK2_VIT_HIDDEN;
            const uint16_t *pe01 = v->pos_emb_bf16 + (size_t)(py0 * IK2_VIT_POSEMB_GRID + px1) * IK2_VIT_HIDDEN;
            const uint16_t *pe10 = v->pos_emb_bf16 + (size_t)(py1 * IK2_VIT_POSEMB_GRID + px0) * IK2_VIT_HIDDEN;
            const uint16_t *pe11 = v->pos_emb_bf16 + (size_t)(py1 * IK2_VIT_POSEMB_GRID + px1) * IK2_VIT_HIDDEN;
            for (uint32_t d = 0u; d < IK2_VIT_HIDDEN; ++d) {
                const uint16_t *wrow = v->patch_emb_bf16 + (size_t)d * 1200u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 1200u; ++k) {
                    acc += vit_bf16_to_f32(wrow[k]) * patch_vec[k];
                }
                float top = vit_bf16_to_f32(pe00[d]) * (1.0f - wx) + vit_bf16_to_f32(pe01[d]) * wx;
                float bot = vit_bf16_to_f32(pe10[d]) * (1.0f - wx) + vit_bf16_to_f32(pe11[d]) * wx;
                dst_row[d] = acc + top * (1.0f - wy) + bot * wy;
            }
        }
    }
    ik2_image_free(&resized);

    /* Collect BO list for PM4 submits */
    gfx_bo_t *res[12];
    size_t n_res = 0u;
    res[n_res++] = (gfx_bo_t *)&v->weights_bo;
    res[n_res++] = &scr_bo;
    res[n_res++] = (gfx_bo_t *)&kernels->k_vit_layernorm_bf16_f16.code_bo;
    res[n_res++] = (gfx_bo_t *)&kernels->k_vit_bias_layerscale_add.code_bo;
    res[n_res++] = (gfx_bo_t *)&kernels->k_vit_bias_gelu_f16.code_bo;
    res[n_res++] = (gfx_bo_t *)&kernels->k_vit_mhsa_f16.code_bo;
    res[n_res++] = (gfx_bo_t *)&kernels->k_nvfp4_gemm_m.code_bo;
    if (kernels->k_nvfp4_gemm_tiled_m.code_bo.bo_handle) {
        res[n_res++] = (gfx_bo_t *)&kernels->k_nvfp4_gemm_tiled_m.code_bo;
    }

    const uint32_t eps_bits = 0x3727C5ACu; /* 1e-5f */
    double total_ms = 0.0;
    uint32_t submits = 0u;

    /* Step B: Sub-IB Sliced 23-Layer ViT Forward (<= 6 layers/submit — S6 TDR guard!) */
    for (uint32_t l0 = 0u; l0 < IK2_VIT_LAYERS; l0 += IK2_VIT_MAX_LAYERS_PER_IB) {
        uint32_t l1 = l0 + IK2_VIT_MAX_LAYERS_PER_IB;
        if (l1 > IK2_VIT_LAYERS) l1 = IK2_VIT_LAYERS;
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);

        if (l0 == 0u) {
            /* ln_pre in-place into x_f32 (also writes x_f16 scratch) */
            uint32_t ud_ln[13] = {
                (uint32_t)(x_f32_va & 0xFFFFFFFFu), (uint32_t)(x_f32_va >> 32),
                (uint32_t)(v->ln_pre_w_va & 0xFFFFFFFFu), (uint32_t)(v->ln_pre_w_va >> 32),
                (uint32_t)(v->ln_pre_b_va & 0xFFFFFFFFu), (uint32_t)(v->ln_pre_b_va >> 32),
                (uint32_t)(x_f16_va & 0xFFFFFFFFu), (uint32_t)(x_f16_va >> 32),
                (uint32_t)(x_f32_va & 0xFFFFFFFFu), (uint32_t)(x_f32_va >> 32),
                IK2_VIT_HIDDEN, n_tok, eps_bits
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_layernorm_bf16_f16, n_tok, 1, 1, 32, 1, 1, ud_ln, 13);
        }

        for (uint32_t l = l0; l < l1; ++l) {
            const ik2_vit_layer_t *vl = &v->layers[l];
            /* 1. LN1 -> x_f16 */
            uint32_t ud_ln1[13] = {
                (uint32_t)(x_f32_va & 0xFFFFFFFFu),    (uint32_t)(x_f32_va >> 32),
                (uint32_t)(vl->ln1_w_va & 0xFFFFFFFFu),(uint32_t)(vl->ln1_w_va >> 32),
                (uint32_t)(vl->ln1_b_va & 0xFFFFFFFFu),(uint32_t)(vl->ln1_b_va >> 32),
                (uint32_t)(x_f16_va & 0xFFFFFFFFu),    (uint32_t)(x_f16_va >> 32),
                0u, 0u, IK2_VIT_HIDDEN, n_tok, eps_bits
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_layernorm_bf16_f16, n_tok, 1, 1, 32, 1, 1, ud_ln1, 13);

            /* 2. Q/K/V NVFP4 projections */
            vit_emit_nvfp4(&ib, kernels, &vl->q_proj, x_f16_va, q_va, IK2_VIT_HIDDEN, IK2_VIT_HIDDEN, n_tok, false);
            vit_emit_nvfp4(&ib, kernels, &vl->k_proj, x_f16_va, k_va, IK2_VIT_HIDDEN, IK2_VIT_HIDDEN, n_tok, false);
            vit_emit_nvfp4(&ib, kernels, &vl->v_proj, x_f16_va, v_va, IK2_VIT_HIDDEN, IK2_VIT_HIDDEN, n_tok, true);

            /* 3. Bidirectional 16-head MHSA -> x_f16 */
            uint32_t ud_attn[16] = {
                (uint32_t)(q_va & 0xFFFFFFFFu),          (uint32_t)(q_va >> 32),
                (uint32_t)(k_va & 0xFFFFFFFFu),          (uint32_t)(k_va >> 32),
                (uint32_t)(v_va & 0xFFFFFFFFu),          (uint32_t)(v_va >> 32),
                (uint32_t)(vl->q_bias_va & 0xFFFFFFFFu), (uint32_t)(vl->q_bias_va >> 32),
                (uint32_t)(vl->k_bias_va & 0xFFFFFFFFu), (uint32_t)(vl->k_bias_va >> 32),
                (uint32_t)(vl->v_bias_va & 0xFFFFFFFFu), (uint32_t)(vl->v_bias_va >> 32),
                (uint32_t)(x_f16_va & 0xFFFFFFFFu),      (uint32_t)(x_f16_va >> 32),
                n_tok, IK2_VIT_HEADS
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_mhsa_f16, IK2_VIT_HEADS, n_tok, 1, 32, 1, 1, ud_attn, 16);

            /* 4. out_proj NVFP4 + bias + ls_1 LayerScale residual */
            vit_emit_nvfp4(&ib, kernels, &vl->out_proj, x_f16_va, y_va, IK2_VIT_HIDDEN, IK2_VIT_HIDDEN, n_tok, true);
            uint32_t ud_ls1[10] = {
                (uint32_t)(x_f32_va & 0xFFFFFFFFu),       (uint32_t)(x_f32_va >> 32),
                (uint32_t)(y_va & 0xFFFFFFFFu),           (uint32_t)(y_va >> 32),
                (uint32_t)(vl->out_bias_va & 0xFFFFFFFFu),(uint32_t)(vl->out_bias_va >> 32),
                (uint32_t)(vl->ls1_gamma_va & 0xFFFFFFFFu),(uint32_t)(vl->ls1_gamma_va >> 32),
                IK2_VIT_HIDDEN, n_tok
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_layerscale_add,
                                IK2_VIT_HIDDEN / 32u, n_tok, 1, 32, 1, 1, ud_ls1, 10);

            /* 5. LN2 -> x_f16 */
            uint32_t ud_ln2[13] = {
                (uint32_t)(x_f32_va & 0xFFFFFFFFu),    (uint32_t)(x_f32_va >> 32),
                (uint32_t)(vl->ln2_w_va & 0xFFFFFFFFu),(uint32_t)(vl->ln2_w_va >> 32),
                (uint32_t)(vl->ln2_b_va & 0xFFFFFFFFu),(uint32_t)(vl->ln2_b_va >> 32),
                (uint32_t)(x_f16_va & 0xFFFFFFFFu),    (uint32_t)(x_f16_va >> 32),
                0u, 0u, IK2_VIT_HIDDEN, n_tok, eps_bits
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_layernorm_bf16_f16, n_tok, 1, 1, 32, 1, 1, ud_ln2, 13);

            /* 6. MLP: c_fc (1024->4096) + bias + GELU -> c_proj (4096->1024) + bias + ls_2 residual */
            vit_emit_nvfp4(&ib, kernels, &vl->c_fc, x_f16_va, mlp_f32_va, IK2_VIT_HIDDEN, IK2_VIT_MLP_DIM, n_tok, true);
            uint32_t ud_g1[8] = {
                (uint32_t)(mlp_f32_va & 0xFFFFFFFFu),      (uint32_t)(mlp_f32_va >> 32),
                (uint32_t)(vl->c_fc_bias_va & 0xFFFFFFFFu),(uint32_t)(vl->c_fc_bias_va >> 32),
                (uint32_t)(mlp_f16_va & 0xFFFFFFFFu),      (uint32_t)(mlp_f16_va >> 32),
                IK2_VIT_MLP_DIM, n_tok
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_gelu_f16,
                                IK2_VIT_MLP_DIM / 32u, n_tok, 1, 32, 1, 1, ud_g1, 8);
            vit_emit_nvfp4(&ib, kernels, &vl->c_proj, mlp_f16_va, y_va, IK2_VIT_MLP_DIM, IK2_VIT_HIDDEN, n_tok, true);
            uint32_t ud_ls2[10] = {
                (uint32_t)(x_f32_va & 0xFFFFFFFFu),         (uint32_t)(x_f32_va >> 32),
                (uint32_t)(y_va & 0xFFFFFFFFu),             (uint32_t)(y_va >> 32),
                (uint32_t)(vl->c_proj_bias_va & 0xFFFFFFFFu),(uint32_t)(vl->c_proj_bias_va >> 32),
                (uint32_t)(vl->ls2_gamma_va & 0xFFFFFFFFu), (uint32_t)(vl->ls2_gamma_va >> 32),
                IK2_VIT_HIDDEN, n_tok
            };
            pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_layerscale_add,
                                IK2_VIT_HIDDEN / 32u, n_tok, 1, 32, 1, 1, ud_ls2, 10);
        }

        double ms = 0.0;
        r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, n_res, &ms);
        if (r != 0) {
            gfx_bo_free(&ib_bo);
            gfx_bo_free(&scr_bo);
            return r;
        }
        total_ms += ms;
        submits++;
    }

    /* Step C: Drop CLS token (row 0), perform 2x2 spatial patch merge -> FP16[n_vis, 4096] */
    uint32_t m_idx = 0u;
    for (uint32_t my = 0u; my < gh; my += IK2_VIT_MERGE_SIZE) {
        for (uint32_t mx = 0u; mx < gw; mx += IK2_VIT_MERGE_SIZE) {
            uint16_t *dst_m = mrg_f16_cpu + (size_t)m_idx * IK2_VIT_PROJ_DIM;
            uint32_t sub = 0u;
            for (uint32_t dy = 0u; dy < IK2_VIT_MERGE_SIZE; ++dy) {
                for (uint32_t dx = 0u; dx < IK2_VIT_MERGE_SIZE; ++dx) {
                    const float *src_p = x_f32_cpu + (size_t)(1u + (my + dy) * gw + (mx + dx)) * IK2_VIT_HIDDEN;
                    uint16_t *dp = dst_m + (size_t)sub * IK2_VIT_HIDDEN;
                    for (uint32_t d = 0u; d < IK2_VIT_HIDDEN; ++d) {
                        dp[d] = vit_f32_to_f16(src_p[d]);
                    }
                    sub++;
                }
            }
            m_idx++;
        }
    }

    /* Step D: Multimodal Projector (proj_in [4096->4096] -> GELU -> proj_out [4096->2304]) */
    {
        pm4_ib_t ib;
        pm4_ib_init(&ib, (uint32_t *)ib_bo.cpu_ptr, ib_bo.size / 4u);
        vit_emit_nvfp4(&ib, kernels, &v->proj_in, mrg_f16_va, mlp_f32_va, IK2_VIT_PROJ_DIM, IK2_VIT_PROJ_DIM, n_vis, true);
        uint32_t ud_gp[8] = {
            (uint32_t)(mlp_f32_va & 0xFFFFFFFFu), (uint32_t)(mlp_f32_va >> 32),
            0u, 0u,
            (uint32_t)(mlp_f16_va & 0xFFFFFFFFu), (uint32_t)(mlp_f16_va >> 32),
            IK2_VIT_PROJ_DIM, n_vis
        };
        pm4_dispatch_kernel(&ib, &kernels->k_vit_bias_gelu_f16,
                            IK2_VIT_PROJ_DIM / 32u, n_vis, 1, 32, 1, 1, ud_gp, 8);
        vit_emit_nvfp4(&ib, kernels, &v->proj_out, mlp_f16_va, out_f32_va, IK2_VIT_PROJ_DIM, IK2_VIT_TEXT_DIM, n_vis, true);
        double ms = 0.0;
        r = gfx_submit_and_wait(dev, &ib_bo, &ib, res, n_res, &ms);
        if (r != 0) {
            gfx_bo_free(&ib_bo);
            gfx_bo_free(&scr_bo);
            return r;
        }
        total_ms += ms;
        submits++;
    }

    size_t out_bytes = (size_t)n_vis * IK2_VIT_TEXT_DIM * sizeof(float);
    float *out_buf = (float *)malloc(out_bytes);
    if (!out_buf) {
        gfx_bo_free(&ib_bo);
        gfx_bo_free(&scr_bo);
        return -ENOMEM;
    }
    memcpy(out_buf, out_f32_cpu, out_bytes);

    gfx_bo_free(&ib_bo);
    gfx_bo_free(&scr_bo);

    *emb_out = out_buf;
    *n_vis_tokens_out = n_vis;
    if (elapsed_ms_out) *elapsed_ms_out = total_ms;
    if (num_submits_out) *num_submits_out = submits;
    return 0;
}
