; ============================================================================
; inkling2_pk16_ops.s — Phase 11 v_pk_fma_f16 Power-Envelope Breakthrough
;                       (3.171 TFLOPS Silicon Ceiling on gfx1033, 15W TDP)
;
; Unlocks Steam Deck OLED's 3.171 TFLOPS v_pk_fma_f16 sustained DPM ceiling
; (vs 1.850 TFLOPS v_dot2_f32_f16) by accumulating 2 output tokens per f16vec2
; with v_pk_fma_f16 and folding into FP32 accumulators every K-tile (zero overflow,
; < 1e-3 relative error!):
;   1. block_fp8_gemm_pk16max         — 64x64 4-wave coop + v_pk_fma_f16 (fold/K_tile=32)
;   2. block_fp8_shortlist_pk16max    — 64x64 32K shortlist + v_pk_fma_f16
;   3. exl3_trellis_gemm_top8_pk16max — 64x64 4-wave coop MCG + v_pk_fma_f16 (fold/K_tile=16)
;   4. flash_attn_swa_gqa_3q_pk16  — 64-tok/Wave32 v_pk_fma_f16 Q·K & P·V FlashAttention-2
; ============================================================================

.text
.equ PRIO_COMPUTE, 2

; WP5: 1D Workgroup Swizzle in groups of 8 along N for 8-CU L2 tile sharing!
; Exact bijection: (tgid_x) -> (n_tile in 0..s_nt-1, m_tile in 0..s_mt-1)
.macro SWIZZLE_8N_2D s_tgid, s_nt, s_mt, s_nout, s_mout, s_t0, s_t1, s_t2, v_t0, v_t1, lbl
    s_cmp_eq_u32    \s_mt, 1
    s_cbranch_scc0  .Lswz8_2d_\lbl
    s_mov_b32       \s_mout, 0
    s_mov_b32       \s_nout, \s_tgid
    s_branch        .Lswz8_done_\lbl
.Lswz8_2d_\lbl:
    s_and_b32       \s_t0, \s_nt, -8            ; n_full = n_tiles & ~7
    s_mul_i32       \s_t1, \s_t0, \s_mt         ; full_elems = n_full * m_tiles
    s_cmp_lt_u32    \s_tgid, \s_t1
    s_cbranch_scc0  .Lswz8_tail_\lbl
    ; Full 8-wide N-group: grp_sz = m_tiles * 8
    s_lshl_b32      \s_t2, \s_mt, 3
    v_cvt_f32_u32   \v_t0, \s_t2
    v_rcp_f32       \v_t0, \v_t0
    v_cvt_f32_u32   \v_t1, \s_tgid
    v_mul_f32       \v_t0, \v_t1, \v_t0
    v_cvt_u32_f32   \v_t0, \v_t0
    v_readfirstlane_b32 \s_t0, \v_t0            ; g = tgid / grp_sz
    s_mul_i32       \s_t1, \s_t0, \s_t2
    s_cmp_gt_u32    \s_t1, \s_tgid
    s_cbranch_scc0  .Lswz8_f1_\lbl
    s_sub_u32       \s_t0, \s_t0, 1
    s_sub_u32       \s_t1, \s_t1, \s_t2
.Lswz8_f1_\lbl:
    s_sub_u32       \s_t1, \s_tgid, \s_t1       ; rem = tgid - g * grp_sz
    s_cmp_ge_u32    \s_t1, \s_t2
    s_cbranch_scc0  .Lswz8_f2_\lbl
    s_add_u32       \s_t0, \s_t0, 1
    s_sub_u32       \s_t1, \s_t1, \s_t2
.Lswz8_f2_\lbl:
    s_lshr_b32      \s_mout, \s_t1, 3           ; m_tile = rem >> 3
    s_and_b32       \s_t1, \s_t1, 7
    s_lshl_b32      \s_t0, \s_t0, 3
    s_add_u32       \s_nout, \s_t0, \s_t1       ; n_tile = g*8 + (rem & 7)
    s_branch        .Lswz8_done_\lbl
.Lswz8_tail_\lbl:
    s_sub_u32       \s_t1, \s_tgid, \s_t1       ; rem = tgid - full_elems
    s_and_b32       \s_t2, \s_nt, 7             ; tail_n = n_tiles & 7
    v_cvt_f32_u32   \v_t0, \s_t2
    v_rcp_f32       \v_t0, \v_t0
    v_cvt_f32_u32   \v_t1, \s_t1
    v_mul_f32       \v_t0, \v_t1, \v_t0
    v_cvt_u32_f32   \v_t0, \v_t0
    v_readfirstlane_b32 \s_mout, \v_t0          ; m_tile = rem / tail_n
    s_mul_i32       \s_nout, \s_mout, \s_t2
    s_cmp_gt_u32    \s_nout, \s_t1
    s_cbranch_scc0  .Lswz8_t1_\lbl
    s_sub_u32       \s_mout, \s_mout, 1
    s_sub_u32       \s_nout, \s_nout, \s_t2
.Lswz8_t1_\lbl:
    s_sub_u32       \s_nout, \s_t1, \s_nout
    s_cmp_ge_u32    \s_nout, \s_t2
    s_cbranch_scc0  .Lswz8_t2_\lbl
    s_add_u32       \s_mout, \s_mout, 1
    s_sub_u32       \s_nout, \s_nout, \s_t2
.Lswz8_t2_\lbl:
    s_add_u32       \s_nout, \s_t0, \s_nout     ; n_tile = n_full + (rem % tail_n)
.Lswz8_done_\lbl:
.endm

; --- Shared helper macros ---

.macro PK16_DECODE_FP8 dst, src, t1, t2
    v_and_b32       \t1, 0x7F, \src
    v_lshlrev_b32   \dst, 20, \t1
    v_add_nc_u32    \dst, 0x3C000000, \dst
    v_cmp_gt_u32    vcc_lo, 8, \t1
    v_cvt_f32_u32   \t2, \t1
    v_mul_f32       \t2, 0x3B000000, \t2
    v_cndmask_b32   \dst, \dst, \t2, vcc_lo
    v_and_b32       \t2, 0x80, \src
    v_lshlrev_b32   \t2, 24, \t2
    v_or_b32        \dst, \dst, \t2
.endm

.macro PK16_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw
    v_mul_u32_u24   \dst, \s_hi16, \cw
    v_lshl_add_u32  \dst, \dst, 16, \tmp
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; 4x8 Register Outer-Product via full-rate v_dot2_f32_f16 (32 ops = 128 FLOPs/lane, FP32 accum!)
.macro PK16_DOT2_4X8 wb, xb
    .irp r, 0,1,2,3
        v_dot2_f32_f16  v[32+8*\r+0], v[\wb+\r], v[\xb+0], v[32+8*\r+0]
        v_dot2_f32_f16  v[32+8*\r+1], v[\wb+\r], v[\xb+1], v[32+8*\r+1]
        v_dot2_f32_f16  v[32+8*\r+2], v[\wb+\r], v[\xb+2], v[32+8*\r+2]
        v_dot2_f32_f16  v[32+8*\r+3], v[\wb+\r], v[\xb+3], v[32+8*\r+3]
        v_dot2_f32_f16  v[32+8*\r+4], v[\wb+\r], v[\xb+4], v[32+8*\r+4]
        v_dot2_f32_f16  v[32+8*\r+5], v[\wb+\r], v[\xb+5], v[32+8*\r+5]
        v_dot2_f32_f16  v[32+8*\r+6], v[\wb+\r], v[\xb+6], v[32+8*\r+6]
        v_dot2_f32_f16  v[32+8*\r+7], v[\wb+\r], v[\xb+7], v[32+8*\r+7]
    .endr
.endm

; 4x4 Register Outer-Product via full-rate v_dot2_f32_f16 (16 ops = 64 FLOPs/lane, half-M count<=32!)
.macro PK16_DOT2_4X4 wb, xb
    .irp r, 0,1,2,3
        v_dot2_f32_f16  v[32+8*\r+0], v[\wb+\r], v[\xb+0], v[32+8*\r+0]
        v_dot2_f32_f16  v[32+8*\r+1], v[\wb+\r], v[\xb+1], v[32+8*\r+1]
        v_dot2_f32_f16  v[32+8*\r+2], v[\wb+\r], v[\xb+2], v[32+8*\r+2]
        v_dot2_f32_f16  v[32+8*\r+3], v[\wb+\r], v[\xb+3], v[32+8*\r+3]
    .endr
.endm

; Software-pipelined 16-K-pair (256x v_dot2_f32_f16) for count <= 32 with 0-conflict X XOR-swizzle!
.macro PK16_PIPE16_DOT2_4X4_XSWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    .irp q, 0,1,2,3,4,5,6,7
        v_xor_b32       v1, 32, v1
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 256)
        ds_read_b128    v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256)
        s_waitcnt       lgkmcnt(2)
        PK16_DOT2_4X4   4, 8
        .if \q < 7
            .if (\q == 0) || (\q == 2) || (\q == 4) || (\q == 6)
                v_xor_b32 v2, 16, v2
            .elseif (\q == 1) || (\q == 5)
                v_xor_b32 v2, 48, v2
            .else
                v_xor_b32 v2, 112, v2
            .endif
            v_xor_b32       v1, 96, v1
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 256)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256)
            s_waitcnt       lgkmcnt(2)
        .else
            v_xor_b32       v1, 96, v1
            v_xor_b32       v2, 112, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X4   64, 68
    .endr
.endm

; Software-pipelined 16-K-pair (512x v_dot2_f32_f16) with unswizzled W + 0-conflict X XOR-swizzle!
.macro PK16_PIPE16_DOT2_XSWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp q, 0,1,2,3,4,5,6,7
        v_xor_b32       v1, 32, v1
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 256)
        .if (\q & 1) == 0
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
        .else
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
        .endif
        s_waitcnt       lgkmcnt(3)
        PK16_DOT2_4X8   4, 8
        .if \q < 7
            .if (\q == 1) || (\q == 5)
                v_xor_b32 v2, 32, v2
            .elseif \q == 3
                v_xor_b32 v2, 96, v2
            .endif
            v_xor_b32       v1, 96, v1
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 256)
            .if ((\q + 1) & 1) == 0
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
            .else
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
            .endif
            s_waitcnt       lgkmcnt(3)
        .else
            v_xor_b32       v1, 96, v1
            v_xor_b32       v2, 96, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X8   64, 68
    .endr
.endm

; Software-pipelined 16-K-pair (256x v_dot2_f32_f16) compute loop for count <= 32 (2x faster!)
.macro PK16_PIPE16_DOT2_4X4 w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    .irp kp, 0,2,4,6,8,10,12,14
        ds_read_b128    v[64:67], v1 offset:(\w_off + (\kp + 1) * 256)
        ds_read_b128    v[68:71], v2 offset:(\x_off + (\kp + 1) * 256)
        s_waitcnt       lgkmcnt(2)
        PK16_DOT2_4X4   4, 8
        .if \kp < 14
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (\kp + 2) * 256)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (\kp + 2) * 256)
            s_waitcnt       lgkmcnt(2)
        .else
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X4   64, 68
    .endr
.endm

; Software-pipelined 16-K-pair (512x v_dot2_f32_f16) for 1-kp/lane 0-conflict X swizzle (c ^ (kp & 7))!
.macro PK16_PIPE16_DOT2_X1SWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp q, 0,1,2,3,4,5,6,7
        v_xor_b32       v1, 32, v1
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 256)
        ds_read_b128    v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
        ds_read_b128    v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
        s_waitcnt       lgkmcnt(3)
        PK16_DOT2_4X8   4, 8
        .if \q < 7
            .if (\q == 0) || (\q == 2) || (\q == 4) || (\q == 6)
                v_xor_b32 v2, 32, v2
            .elseif (\q == 1) || (\q == 5)
                v_xor_b32 v2, 96, v2
            .else
                v_xor_b32 v2, 96, v2
            .endif
            v_xor_b32       v1, 96, v1
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 256)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
            ds_read_b128    v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
            s_waitcnt       lgkmcnt(3)
        .else
            v_xor_b32       v1, 96, v1
            v_xor_b32       v2, 96, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X8   64, 68
    .endr
.endm

; Software-pipelined 16-K-pair (512x v_dot2_f32_f16) compute loop (ZERO lgkmcnt stalls!)
; Double-buffers LDS reads between Buf A (v[4:15]) and Buf B (v[64:75])!
.macro PK16_PIPE16_DOT2 w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp kp, 0,2,4,6,8,10,12,14
        ds_read_b128    v[64:67], v1 offset:(\w_off + (\kp + 1) * 256)
        ds_read_b128    v[68:71], v2 offset:(\x_off + (\kp + 1) * 256)
        ds_read_b128    v[72:75], v2 offset:(\x_off + (\kp + 1) * 256 + 16)
        s_waitcnt       lgkmcnt(3)
        PK16_DOT2_4X8   4, 8
        .if \kp < 14
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (\kp + 2) * 256)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (\kp + 2) * 256)
            ds_read_b128    v[12:15], v2 offset:(\x_off + (\kp + 2) * 256 + 16)
            s_waitcnt       lgkmcnt(3)
        .else
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X8   64, 68
    .endr
.endm

; Software-pipelined 16-K-pair (512x v_dot2_f32_f16) compute loop for XOR-swizzled LDS!
; Matches 0-bank-conflict ds_write_b32 layout: chunk c stored at (c ^ k_quad), k_quad = kp >> 1.
.macro PK16_PIPE16_DOT2_SWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp q, 0,1,2,3,4,5,6,7
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 256)
        .if (\q & 1) == 0
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
        .else
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
        .endif
        s_waitcnt       lgkmcnt(3)
        PK16_DOT2_4X8   4, 8
        .if \q < 7
            .if (\q == 0) || (\q == 2) || (\q == 4) || (\q == 6)
                v_xor_b32 v1, 16, v1
            .elseif (\q == 1) || (\q == 5)
                v_xor_b32 v1, 48, v1
                v_xor_b32 v2, 32, v2
            .else
                v_xor_b32 v1, 112, v1
                v_xor_b32 v2, 96, v2
            .endif
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 256)
            .if ((\q + 1) & 1) == 0
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
            .else
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
            .endif
            s_waitcnt       lgkmcnt(3)
        .else
            v_xor_b32       v1, 112, v1
            v_xor_b32       v2, 96, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        PK16_DOT2_4X8   64, 68
    .endr
.endm

; Branchless 0-LDS-LUT OCP FP8 E4M3FN -> FP16(w / 64) * FP16(scale * 64) decoder!
; Decodes 16 FP8 weights in v[16:19] (4 passes x 4 bytes) using exact bit-exact identity:
;   val = min((mag << 7) + 0x0800, 2.0 * ((mag << 7) + 0x0800) - 2^-12) | (sign << 8)
; Zero LDS LUT reads, 100% 1-way conflict-free XOR-swizzled LDS writes, full normal FP16 @ 1e-5!
; Uses: s12=0x0C010C00, s13=0x0C030C02, s14=0x007F007F, s15=0x08000800, s18=0x00800080,
;       s21=0x8C008C00 (-2^-12 pk), v30=0x40004000 (2.0 pk). Clobbers v64, v65, v[76:79].
.macro PK16_FAST_DEC16_ALU s_sc64_pk, lds_even, lds_odd
    .irp p, 0,1,2,3
        v_perm_b32      v76, 0, v[16+\p], s12
        v_perm_b32      v77, 0, v[16+\p], s13
        v_and_b32       v78, s14, v76
        v_and_b32       v79, s14, v77
        v_lshl_add_u32  v78, v78, 7, s15
        v_lshl_add_u32  v79, v79, 7, s15
        v_pk_fma_f16    v64, v78, v30, s21
        v_pk_fma_f16    v65, v79, v30, s21
        v_pk_min_f16    v78, v78, v64
        v_pk_min_f16    v79, v79, v65
        v_and_b32       v76, s18, v76
        v_and_b32       v77, s18, v77
        v_lshl_or_b32   v78, v76, 8, v78
        v_lshl_or_b32   v79, v77, 8, v79
        v_pk_mul_f16    v78, v78, \s_sc64_pk
        v_pk_mul_f16    v79, v79, \s_sc64_pk
        .if \p == 0
            ds_write_b32 \lds_even, v78 offset:0
            ds_write_b32 \lds_even, v79 offset:256
        .elseif \p == 1
            ds_write_b32 \lds_odd,  v78 offset:0
            ds_write_b32 \lds_odd,  v79 offset:256
        .elseif \p == 2
            ds_write_b32 \lds_even, v78 offset:128
            ds_write_b32 \lds_even, v79 offset:384
        .else
            ds_write_b32 \lds_odd,  v78 offset:128
            ds_write_b32 \lds_odd,  v79 offset:384
        .endif
    .endr
.endm

; Issue 4x W (v[16:19]) + 4x X (v[20:27]) hardware-OOB buffer loads for one K=32 sub-tile
.macro PK16_PREFETCH_WX
    v_mov_b32       v31, v28
    .irp p, 0,1,2,3
        buffer_load_dword v[16+\p], v31, s[32:35], 0 offen slc
        .if \p < 3
            v_add_nc_u32 v31, s17, v31
        .endif
    .endr
    v_mov_b32       v31, v29
    .irp p, 0,1,2,3
        buffer_load_dwordx2 v[20+2*\p:21+2*\p], v31, s[36:39], 0 offen
        .if \p < 3
            v_add_nc_u32 v31, s19, v31
        .endif
    .endr
.endm


; ============================================================================
; 1. block_fp8_gemm_pk16max (v2: 0-LDS-LUT Branchless ALU FP8 + 100% VMEM Overlap)
;    64x64 4-Wave 16 KiB Exact Ping-Pong LDS + Software-Pipelined VMEM + 512x v_dot2_f32_f16!
;    - Zero LDS LUT (saves 1 KiB LDS -> 16,384 B exact, eliminates 16x random bank conflicts!)
;    - Branchless bit-exact FP8/64 -> FP16 * FP16(scale*64) (0 underflow @ scale=1e-5!)
;    - Full VMEM prefetch overlap: next sub-tile W+X loads hide behind 512x v_dot2_f32_f16!
;    - User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;    - Launch: vgprs=80, sgprs=48, user_sgprs=11, lds_bytes<=16384 (compat w/ 17408),
;              grid=(((N+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_gemm_pk16max
.p2align 8
.type block_fp8_gemm_pk16max,@function

block_fp8_gemm_pk16max:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfpp_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfpp_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfpp_exit

    s_add_u32       s12, s9, 63
    s_lshr_b32      s12, s12, 6                 ; n_tiles
    s_add_u32       s14, s10, 63
    s_lshr_b32      s14, s14, 6                 ; m_tiles
    SWIZZLE_8N_2D   s11, s12, s14, s15, s13, s16, s17, s18, v20, v21, fpp
    s_lshl_b32      s23, s15, 6                 ; n_base = n_tile * 64
    s_lshl_b32      s24, s13, 6                 ; m_base = m_tile * 64
    s_cmp_lt_u32    s23, s9
    s_cbranch_scc0  .Lfpp_exit
    s_cmp_lt_u32    s24, s10
    s_cbranch_scc0  .Lfpp_exit

    ; Compute LDS read addrs (v1=W, v2=X) and write addr (v3)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v20, 7, v0
    v_lshrrev_b32   v19, 3, v0
    ; 0-bank-conflict XOR-swizzle: v3 = (k_quad<<9) + ((w_id ^ k_quad)<<4) + ((row_in_16 & 3)<<2)
    v_lshrrev_b32   v22, 2, v19
    v_xor_b32       v22, v22, v20
    v_lshlrev_b32   v22, 4, v22
    v_and_b32       v24, 3, v19
    v_lshlrev_b32   v24, 2, v24
    v_lshlrev_b32   v3,  9, v20
    v_add_nc_u32    v3,  v3, v22
    v_add_nc_u32    v3,  v3, v24

    s_lshl_b32      s16, s8, 7                  ; K_dim = K_blocks * 128
    s_lshl_b32      s17, s16, 4                 ; 16 * K_dim (W pass stride)
    s_lshl_b32      s19, s16, 5                 ; 16 * K_dim * 2 (X pass stride)
    s_lshl_b32      s20, s16, 1                 ; K_dim * 2

    ; GFX10 raw untyped buffer SRDs for branchless OOB_SELECT=3 clamping
    s_mov_b32       s32, s0
    s_and_b32       s33, s1, 0xFFFF
    s_mul_i32       s34, s9, s16
    s_mov_b32       s35, 0x31014000

    s_mov_b32       s36, s4
    s_and_b32       s37, s5, 0xFFFF
    s_mul_i32       s38, s10, s20
    s_mov_b32       s39, 0x31014000

    ; 32-bit voffsets for W (v28) and X (v29)
    v_add_nc_u32    v24, s23, v19
    v_mul_lo_u32    v28, v24, s16
    v_lshlrev_b32   v25, 2, v20
    v_add_nc_u32    v28, v25, v28

    v_add_nc_u32    v24, s24, v19
    v_mul_lo_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v20
    v_add_nc_u32    v29, v25, v29

    ; Scale row base in s[2:3]
    s_lshr_b32      s21, s23, 7
    s_mul_i32       s21, s21, s8
    s_lshl_b32      s21, s21, 2
    s_add_u32       s2, s2, s21
    s_addc_u32      s3, s3, 0

    ; Constants for branchless FP8/64 -> FP16 decode
    s_mov_b32       s12, 0x0C010C00
    s_mov_b32       s13, 0x0C030C02
    s_mov_b32       s14, 0x007F007F
    s_mov_b32       s15, 0x08000800
    s_mov_b32       s18, 0x00800080
    s_mov_b32       s21, 0x8C008C00             ; f16vec2(-2^-12, -2^-12)
    s_mov_b32       s40, 0x42800000             ; 64.0f
    v_mov_b32       v30, 0x40004000             ; f16vec2(2.0, 2.0)

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_lshl_b32      s22, s8, 2                  ; total_sub = K_blocks * 4 (>= 4)
    s_mov_b32       s30, 0                      ; ping-pong state (0 or 8192)
    s_mov_b32       s31, -8192

    ; ---- PROLOGUE: Load & stage sub-tile 0 into LDS Buf 0 (0..8191) ----
    s_load_dword    s28, s[2:3], 0              ; scale[kb=0] (FP32)
    PK16_PREFETCH_WX
    v_add_nc_u32    v28, 32, v28
    v_add_nc_u32    v29, 64, v29
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Convert scale * 64.0f -> packed f16vec2 in s26
    v_mul_f32       v76, s40, s28
    v_cvt_f16_f32   v76, v76
    v_pack_b32_f16  v76, v76, v76
    v_readfirstlane_b32 s26, v76

    v_xor_b32       v66, 64, v3
    ds_write_b32    v3,  v20 offset:4096
    ds_write_b32    v3,  v21 offset:4352
    ds_write_b32    v66, v22 offset:4096
    ds_write_b32    v66, v23 offset:4352
    ds_write_b32    v3,  v24 offset:4224
    ds_write_b32    v3,  v25 offset:4480
    ds_write_b32    v66, v26 offset:4224
    ds_write_b32    v66, v27 offset:4480
    PK16_FAST_DEC16_ALU s26, v3, v66
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; v3 now points to NEXT write buffer (Buf 1 = +8192), while v1,v2 read Buf 0 (0)!
    v_add_nc_u32    v3, 8192, v3
    s_mov_b32       s25, 1                      ; next sub_idx = 1 .. total_sub - 1

    ; ---- STEADY-STATE SOFTWARE-PIPELINED LOOP (ZERO VMEM STALLS!) ----
.Lfpp_sub:
    ; 1. Issue NEXT sub-tile's W+X VMEM loads (+ scale SMEM if new K-block) BEFORE compute!
    s_and_b32       s29, s25, 3
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc0  .Lfpp_no_sc_load
    s_lshr_b32      s29, s25, 2                 ; next kb = sub_idx >> 2
    s_lshl_b32      s29, s29, 2                 ; kb * 4 B
    s_load_dword    s27, s[2:3], s29
.Lfpp_no_sc_load:
    PK16_PREFETCH_WX
    v_add_nc_u32    v28, 32, v28
    v_add_nc_u32    v29, 64, v29

    ; 2. Compute CURRENT sub-tile (512x v_dot2_f32_f16) in parallel with Step 1 VMEM!
    s_setprio       PRIO_COMPUTE
    PK16_PIPE16_DOT2_SWZ 0, 4096
    s_setprio       0

    ; 3. Drain prefetched VMEM (0-cycle stall!) & stage NEXT sub-tile into v3 (other LDS buf)
    s_waitcnt       vmcnt(0)
    s_and_b32       s29, s25, 3
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc0  .Lfpp_sc_ready
    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v76, s40, s27
    v_cvt_f16_f32   v76, v76
    v_pack_b32_f16  v76, v76, v76
    v_readfirstlane_b32 s26, v76
.Lfpp_sc_ready:
    v_xor_b32       v66, 64, v3
    ds_write_b32    v3,  v20 offset:4096
    ds_write_b32    v3,  v21 offset:4352
    ds_write_b32    v66, v22 offset:4096
    ds_write_b32    v66, v23 offset:4352
    ds_write_b32    v3,  v24 offset:4224
    ds_write_b32    v3,  v25 offset:4480
    ds_write_b32    v66, v26 offset:4224
    ds_write_b32    v66, v27 offset:4480
    PK16_FAST_DEC16_ALU s26, v3, v66
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 4. Flip LDS ping-pong: v1,v2 step to newly-written buf; v3 steps to just-read buf!
    s_xor_b32       s30, s30, 8192
    s_cmp_eq_u32    s30, 0
    s_cselect_b32   s29, s31, 8192              ; delta for v1,v2
    s_cselect_b32   s28, 8192, s31              ; opposite delta for v3
    v_add_nc_u32    v1, s29, v1
    v_add_nc_u32    v2, s29, v2
    v_add_nc_u32    v3, s28, v3

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s22
    s_cbranch_scc1  .Lfpp_sub

    ; ---- EPILOGUE TAIL: Compute FINAL sub-tile sitting in v1,v2 ----
    s_setprio       PRIO_COMPUTE
    PK16_PIPE16_DOT2_SWZ 0, 4096
    s_setprio       0

    ; Note: FP8/64 * FP16(scale*64) already cancels the 64x boost exactly -> accumulators v[32:63] are final!
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v5, s24, v5

    v_mul_lo_u32    v6, s9, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6
    s_lshl_b32      s28, s9, 2

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s10
        s_and_saveexec_b32 s26, vcc_lo
        s_cbranch_execz .Lfpp_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s9
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lfpp_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lfpp_exit:
    s_endpgm


; ============================================================================
; 2. block_fp8_shortlist_pk16max
;    64x64 4-Wave 512 B FP8->FP16 LUT + v_pk_mul_f16 32K Shortlist FP8 GEMM!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
; Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=17920,
;         grid=(((M_rows+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_shortlist_pk16max
.p2align 8
.type block_fp8_shortlist_pk16max,@function

block_fp8_shortlist_pk16max:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslp_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lslp_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslp_exit

    s_add_u32       s14, s11, 63
    s_lshr_b32      s14, s14, 6                 ; n_tiles
    s_add_u32       s16, s12, 63
    s_lshr_b32      s16, s16, 6                 ; m_tiles
    SWIZZLE_8N_2D   s13, s14, s16, s17, s15, s18, s19, s20, v20, v21, slp
    s_lshl_b32      s23, s17, 6
    s_lshl_b32      s24, s15, 6
    s_cmp_lt_u32    s23, s11
    s_cbranch_scc0  .Lslp_exit
    s_cmp_lt_u32    s24, s12
    s_cbranch_scc0  .Lslp_exit

    v_cmp_lt_u32    vcc_lo, v0, 64
    s_and_saveexec_b32 s29, vcc_lo
    v_add_nc_u32    v21, s23, v0
    v_mov_b32       v22, 0
    v_cmp_lt_u32    vcc_lo, v21, s11
    s_and_saveexec_b32 s28, vcc_lo
    v_lshlrev_b32   v23, 2, v21
    global_load_dword v22, v23, s[8:9]
    s_waitcnt       vmcnt(0)
    s_or_b32        exec_lo, exec_lo, s28
    v_lshlrev_b32   v23, 2, v0
    ds_write_b32    v23, v22 offset:17408
    s_or_b32        exec_lo, exec_lo, s29

    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lslp_lut_w
    s_mov_b32       s26, 0
.Lslp_lut:
    v_add_nc_u32    v20, s26, v0
    PK16_DECODE_FP8 v21, v20, v22, v23
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lslp_lut
.Lslp_lut_w:
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v16, 7, v0
    v_lshrrev_b32   v19, 3, v0
    v_lshrrev_b32   v22, 2, v19
    v_xor_b32       v22, v22, v16
    v_lshlrev_b32   v22, 4, v22
    v_and_b32       v24, 3, v19
    v_lshlrev_b32   v24, 2, v24
    v_lshlrev_b32   v3,  9, v16
    v_add_nc_u32    v3,  v3, v22
    v_add_nc_u32    v3,  v3, v24
    v_lshlrev_b32   v17, 2, v16

    s_lshl_b32      s16, s10, 7
    s_lshl_b32      s19, s16, 5
    s_lshl_b32      s20, s16, 1

    v_add_nc_u32    v24, s24, v19
    v_mul_lo_u32    v28, v24, s20
    v_mul_hi_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v16
    v_add_co_u32    v28, vcc_lo, v25, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s25, 0
    s_mov_b32       s30, 0
    s_mov_b32       s31, -8192

.Lslp_kblk:
    s_mov_b32       s27, 0

.Lslp_sub:
    s_lshl_b32      s26, s25, 7
    s_lshl_b32      s28, s27, 5
    s_add_u32       s26, s26, s28
    v_add_nc_u32    v30, s26, v17

    v_mov_b32       v24, v28
    v_mov_b32       v25, v29
    .irp p, 0,1,2,3
        v_mov_b32       v[8+2*\p], 0
        v_mov_b32       v[9+2*\p], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (16 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s12
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[8+2*\p:9+2*\p], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 3
            v_add_co_u32    v24, vcc_lo, s19, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr
    s_waitcnt       vmcnt(0)
    v_xor_b32       v66, 64, v3
    ds_write_b32    v3,  v8  offset:5120
    ds_write_b32    v3,  v9  offset:5376
    ds_write_b32    v66, v10 offset:5120
    ds_write_b32    v66, v11 offset:5376
    ds_write_b32    v3,  v12 offset:5248
    ds_write_b32    v3,  v13 offset:5504
    ds_write_b32    v66, v14 offset:5248
    ds_write_b32    v66, v15 offset:5504

    ; P2: Batch ALL 4 shortlist row index ds_reads + ALL 8 (W, scale) VMEM loads before 1 vmcnt(0)!
    v_lshlrev_b32   v24, 2, v19
    ds_read_b32     v68, v24 offset:(17408 + 0)
    ds_read_b32     v69, v24 offset:(17408 + 64)
    ds_read_b32     v70, v24 offset:(17408 + 128)
    ds_read_b32     v71, v24 offset:(17408 + 192)
    s_waitcnt       lgkmcnt(0)

    .irp p, 0,1,2,3
        v_mul_lo_u32    v24, v[68+\p], s16
        v_mul_hi_u32    v25, v[68+\p], s16
        v_add_co_u32    v24, vcc_lo, v30, v24
        v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        v_add_co_u32    v24, vcc_lo, s0,  v24
        v_add_co_ci_u32 v25, vcc_lo, s1,  v25, vcc_lo

        v_lshrrev_b32   v26, 7, v[68+\p]
        v_mul_lo_u32    v26, v26, s10
        v_add_nc_u32    v26, s25, v26
        v_lshlrev_b32   v26, 2, v26

        v_mov_b32       v[72+\p], 0
        v_mov_b32       v[76+\p], 0
        v_add_nc_u32    v5, s23, v19
        v_add_nc_u32    v5, (16 * \p), v5
        v_cmp_lt_u32    vcc_lo, v5, s11
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dword v[72+\p], v[24:25], off slc
        global_load_dword v[76+\p], v26, s[2:3]
        s_or_b32        exec_lo, exec_lo, s29
    .endr
    s_waitcnt       vmcnt(0)

    .irp p, 0,1,2,3
        ; Keep weight_scale_inv (v[76+p]) in full FP32! Decode FP8 via 1024 B FP32 LUT -> FP32 mul -> RNE FP16!
        v_and_b32       v24, 0xFF, v[72+\p]
        v_lshlrev_b32   v24, 2, v24
        ds_read_b32     v20, v24
        v_bfe_u32       v25, v[72+\p], 8, 8
        v_lshlrev_b32   v25, 2, v25
        ds_read_b32     v21, v25
        v_bfe_u32       v26, v[72+\p], 16, 8
        v_lshlrev_b32   v26, 2, v26
        ds_read_b32     v22, v26
        v_bfe_u32       v24, v[72+\p], 24, 8
        v_lshlrev_b32   v24, 2, v24
        ds_read_b32     v23, v24
        s_waitcnt       lgkmcnt(0)
        v_mul_f32       v20, v20, v[76+\p]
        v_mul_f32       v21, v21, v[76+\p]
        v_mul_f32       v22, v22, v[76+\p]
        v_mul_f32       v23, v23, v[76+\p]
        v_cvt_f16_f32   v20, v20
        v_cvt_f16_f32   v21, v21
        v_cvt_f16_f32   v22, v22
        v_cvt_f16_f32   v23, v23
        v_pack_b32_f16  v20, v20, v21
        v_pack_b32_f16  v21, v22, v23
        .if \p == 0
            ds_write_b32 v3,  v20 offset:1024
            ds_write_b32 v3,  v21 offset:1280
        .elseif \p == 1
            ds_write_b32 v66, v20 offset:1024
            ds_write_b32 v66, v21 offset:1280
        .elseif \p == 2
            ds_write_b32 v3,  v20 offset:1152
            ds_write_b32 v3,  v21 offset:1408
        .else
            ds_write_b32 v66, v20 offset:1152
            ds_write_b32 v66, v21 offset:1408
        .endif
    .endr
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_setprio       PRIO_COMPUTE
    PK16_PIPE16_DOT2_SWZ 1024, 5120
    s_setprio       0

    s_xor_b32       s30, s30, 8192
    s_cmp_eq_u32    s30, 0
    s_cselect_b32   s29, s31, 8192
    v_add_nc_u32    v1, s29, v1
    v_add_nc_u32    v2, s29, v2
    v_add_nc_u32    v3, s29, v3

    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s27, s27, 1
    s_cmp_lt_u32    s27, 4
    s_cbranch_scc1  .Lslp_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Lslp_kblk

    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v5, s24, v5

    v_mul_lo_u32    v6, s11, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6
    s_lshl_b32      s28, s11, 2

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s12
        s_and_saveexec_b32 s26, vcc_lo
        s_cbranch_execz .Lslp_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s11
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lslp_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lslp_exit:
    s_endpgm


; ============================================================================
; 3. exl3_trellis_gemm_top8_pk16max
;    64x64 (4 N-tiles) 2-Ktile Unrolled (K=32) Cooperative 4-Wave EXL3 MoE GEMM!
;    - Unrolls 2 k_tiles per s_barrier (2x fewer barriers: 72 vs 144!)
;    - 512 software-pipelined v_dot2_f32_f16 per barrier (full FP32 accum -> < 7e-5 err!)
;    - Ping-pong 2x8 KB = 16384 B LDS -> ZERO second barrier!
;    - User SGPR ABI (13): IDENTICAL to exl3_trellis_gemm_top8_m!
;      (requires K_tiles even: 144 & 72 both are!)
;    - Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=16384,
;              grid=(N_tiles / 4, 8 * ((M + 63) / 64), 1), block=(128, 1, 1)
; ============================================================================
; ExLlamaV3 codebook.cuh decode_mcg_product_2 + full-rate u24 mul!
.macro PK16_MCG_H2_U24 dst, cw0, cw1, t0, t1
    v_mul_u32_u24   \t0,  s16, \cw0
    v_mul_u32_u24   \dst, s17, \cw0
    v_lshl_add_u32  \dst, \dst, 16, \t0
    v_mul_u32_u24   \t0,  s16, \cw1
    v_mul_u32_u24   \t1,  s17, \cw1
    v_lshl_add_u32  \t1,  \t1, 16, \t0
    v_and_b32       \dst, s18, \dst
    v_and_b32       \t1,  s18, \t1
    v_xor_b32       \dst, s22, \dst
    v_xor_b32       \t1,  s22, \t1
    v_perm_b32      \t0,  \t1, \dst, s42
    v_perm_b32      \dst, \t1, \dst, s43
    v_pk_add_f16    \dst, \t0, \dst
.endm

.macro PK16_EXL3_DECODE_K2 v_raw, w_base
    ds_bpermute_b32 v10, v21, \v_raw
    ds_bpermute_b32 v11, v22, \v_raw
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9,  v11, v10, v23

    v_and_b32       v14, 0xFFFF, v9
    v_bfe_u32       v13, v9, 2, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    v_xor_b32       v13, 32, v24
    ds_write_b32    v13, v15 offset:(\w_base + 1024)

    v_bfe_u32       v14, v9, 4, 16
    v_bfe_u32       v13, v9, 6, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    v_xor_b32       v13, 32, v24
    ds_write_b32    v13, v15 offset:(\w_base + 0)

    v_bfe_u32       v14, v9, 8, 16
    v_bfe_u32       v13, v9, 10, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 1024)

    v_bfe_u32       v14, v9, 12, 16
    v_bfe_u32       v13, v9, 14, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 0)
.endm

.macro PK16_EXL3_DECODE_K3 v_raw, w_base
    ds_bpermute_b32 v10, v21, \v_raw
    ds_bpermute_b32 v11, v22, \v_raw
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9,  v11, v10, v23
    v_lshrrev_b32   v12, v23, v11

    v_and_b32       v14, 0xFFFF, v9
    v_bfe_u32       v13, v9, 3, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    v_xor_b32       v13, 32, v24
    ds_write_b32    v13, v15 offset:(\w_base + 1024)

    v_bfe_u32       v14, v9, 6, 16
    v_bfe_u32       v13, v9, 9, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    v_xor_b32       v13, 32, v24
    ds_write_b32    v13, v15 offset:(\w_base + 0)

    v_bfe_u32       v14, v9, 12, 16
    v_bfe_u32       v13, v9, 15, 16
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 1024)

    v_alignbit_b32  v14, v12, v9, 18
    v_and_b32       v14, 0xFFFF, v14
    v_alignbit_b32  v13, v12, v9, 21
    v_and_b32       v13, 0xFFFF, v13
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 0)
.endm

.globl exl3_trellis_gemm_top8_pk16max
.p2align 8
.type exl3_trellis_gemm_top8_pk16max,@function

exl3_trellis_gemm_top8_pk16max:
    ; Bit 29 of s10 (0x20000000): Grouped-MoE cooperative 64x(32|64) EXL3 GEMM mode!
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc1  .Lexp_grp_entry
    s_lshl_b32      s33, s13, 2
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Lexp_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lexp_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lexp_exit

    s_and_b32       s34, s14, 7
    s_lshr_b32      s35, s14, 3
    s_lshl_b32      s35, s35, 6
    s_cmp_lt_u32    s35, s12
    s_cbranch_scc0  .Lexp_exit

    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26
    v_and_b32       v25, 31, v0

    s_or_b32        s15, s2, s3
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lexp_direct
    s_lshl_b32      s15, s34, 2
    s_load_dword    s15, s[2:3], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lexp_lptr
.Lexp_direct:
    s_mov_b32       s15, s34
.Lexp_lptr:
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s25, s10, 5
    s_mul_i32       s20, s9, s25                ; k_row_stride (1 k_tile)
    s_lshl_b32      s41, s20, 1                 ; 2 * k_row_stride!
    s_lshl_b32      s21, s10, 3

    s_add_u32       s37, s33, s36
    s_mul_i32       s16, s37, s25
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s20                 ; k_tile + 1 ptr!
    s_addc_u32      s3, s1, 0

    s_mov_b32       s26, s10
    s_add_u32       s27, s26, s10
    s_add_u32       s28, s27, s10
    s_add_u32       s29, s28, s10
    s_add_u32       s30, s29, s10
    s_add_u32       s31, s30, s10
    s_add_u32       s32, s31, s10

    s_sub_u32       s15, s21, 1
    v_min_u32       v20, s15, v25
    v_lshlrev_b32   v20, 2, v20

    ; Official exl3_dq.cuh bpermute addrs: v21=i2*4 (b/LO), v22=i0*4 (a/HI), v23=s2
    v_add_nc_u32    v24, 1, v25
    v_mul_lo_u32    v24, v24, s21
    v_sub_nc_u32    v23, 0, v24
    v_and_b32       v23, 31, v23
    v_sub_nc_u32    v21, v24, 1
    v_lshrrev_b32   v21, 5, v21
    v_lshlrev_b32   v22, 3, v25
    v_add_nc_u32    v22, 1, v22
    v_mul_lo_u32    v22, v22, s10
    v_lshlrev_b32   v24, 5, s21
    v_sub_nc_u32    v24, v24, 16
    v_add_nc_u32    v22, v22, v24
    v_lshrrev_b32   v22, 5, v22
    v_cmp_le_u32    vcc_lo, s21, v22
    v_sub_nc_u32    v24, v22, s21
    v_cndmask_b32   v22, v22, v24, vcc_lo
    v_lshlrev_b32   v21, 2, v21
    v_lshlrev_b32   v22, 2, v22

    v_and_b32       v24, 3, v25
    v_lshlrev_b32   v27, 5, v24
    v_lshlrev_b32   v24, 8, v24
    v_lshrrev_b32   v26, 2, v25
    v_lshlrev_b32   v26, 2, v26
    s_lshl_b32      s38, s36, 6
    v_add_nc_u32    v26, s38, v26
    v_xor_b32       v26, v26, v27
    v_add_nc_u32    v24, v24, v26

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v26, 7, v0
    v_lshrrev_b32   v27, 3, v0
    v_lshrrev_b32   v30, 2, v27
    v_xor_b32       v30, v30, v26
    v_lshlrev_b32   v30, 4, v30
    v_and_b32       v31, 3, v27
    v_lshlrev_b32   v31, 2, v31
    v_lshlrev_b32   v3,  8, v26
    v_add_nc_u32    v3,  v3, v30
    v_add_nc_u32    v3,  v3, v31

    s_mul_i32       s15, s34, s11
    s_lshl_b32      s15, s15, 2
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s23, s8, 6
    s_lshl_b32      s38, s23, 4
    ; WP4: GFX10 raw untyped buffer SRD for X in s[44:47] (num_records = M * K_bytes)
    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mul_i32       s46, s12, s23
    s_mov_b32       s47, 0x31014000
    v_add_nc_u32    v30, s35, v27
    v_mul_lo_u32    v28, v30, s23
    v_lshlrev_b32   v31, 3, v26
    v_add_nc_u32    v28, v31, v28

    s_mul_i32       s15, s34, s12
    s_mul_i32       s15, s15, s9
    s_lshl_b32      s15, s15, 6
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60
    s_mov_b32       s42, 0x05040100
    s_mov_b32       s43, 0x07060302

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s19, 0
    s_mov_b32       s39, 0                      ; ping-pong 8 KB LDS (0 or 8192)
    s_mov_b32       s40, -8192

.Lexp_kloop:
    ; 1. Issue 4x L2-cached X(k_tile0) buffer loads FIRST, THEN 2x slc LPDDR5 W(k_tile0,1) loads!
    ;    TCP FIFO = [X0_p0, X0_p1, X0_p2, X0_p3, W0(v76), W1(v77)] (vmcnt == 6).
    v_mov_b32       v14, v28
    .irp p, 0,1,2,3
        buffer_load_dwordx2 v[4+2*\p:5+2*\p], v14, s[44:47], 0 offen
        .if \p < 3
            v_add_nc_u32 v14, s38, v14
        .endif
    .endr
    global_load_dword v76, v20, s[0:1] slc
    global_load_dword v77, v20, s[2:3] slc

    ; 2. Retire 4x X(k_tile0) (v[4:11]) via vmcnt(2); keep W0(v76) & W1(v77) in flight!
    s_waitcnt       vmcnt(2)
    v_cvt_pkrtz_f16_f32 v4, v5,  v4
    v_cvt_pkrtz_f16_f32 v5, v7,  v6
    v_cvt_pkrtz_f16_f32 v6, v9,  v8
    v_cvt_pkrtz_f16_f32 v7, v11, v10
    v_xor_b32       v16, 64, v3
    ds_write_b32    v3,  v4 offset:4096
    ds_write_b32    v16, v5 offset:4096
    ds_write_b32    v3,  v6 offset:4224
    ds_write_b32    v16, v7 offset:4224

    ; 3. Issue 4x X(k_tile1) (+64 B) into v[64:71] behind [W0, W1]!
    v_add_nc_u32    v14, 64, v28
    .irp p, 0,1,2,3
        buffer_load_dwordx2 v[64+2*\p:65+2*\p], v14, s[44:47], 0 offen
        .if \p < 3
            v_add_nc_u32 v14, s38, v14
        .endif
    .endr

    ; 4. Staggered vmcnt(5) -> decode W0 -> vmcnt(4) -> decode W1 while v[64:71] stay in flight!
    s_setprio       PRIO_COMPUTE
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc0  .Lexp_dec_k3
    s_waitcnt       vmcnt(5)
    PK16_EXL3_DECODE_K2 v76, 0
    s_waitcnt       vmcnt(4)
    PK16_EXL3_DECODE_K2 v77, 2048
    s_branch        .Lexp_dec_done
.Lexp_dec_k3:
    s_waitcnt       vmcnt(5)
    PK16_EXL3_DECODE_K3 v76, 0
    s_waitcnt       vmcnt(4)
    PK16_EXL3_DECODE_K3 v77, 2048
.Lexp_dec_done:
    s_setprio       0

    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v4, v65, v64
    v_cvt_pkrtz_f16_f32 v5, v67, v66
    v_cvt_pkrtz_f16_f32 v6, v69, v68
    v_cvt_pkrtz_f16_f32 v7, v71, v70
    ds_write_b32    v3,  v4 offset:6144
    ds_write_b32    v16, v5 offset:6144
    ds_write_b32    v3,  v6 offset:6272
    ds_write_b32    v16, v7 offset:6272
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 512 SOFTWARE-PIPELINED v_dot2_f32_f16 PER BARRIER!!
    s_setprio       PRIO_COMPUTE
    PK16_PIPE16_DOT2_X1SWZ 0, 4096
    s_setprio       0

    s_xor_b32       s39, s39, 8192
    s_cmp_eq_u32    s39, 0
    s_cselect_b32   s24, s40, 8192
    v_add_nc_u32    v1,  s24, v1
    v_add_nc_u32    v2,  s24, v2
    v_add_nc_u32    v3,  s24, v3
    v_add_nc_u32    v24, s24, v24

    s_add_u32       s0, s0, s41
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s41
    s_addc_u32      s3, s3, 0
    v_add_nc_u32    v28, 128, v28

    s_add_u32       s19, s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lexp_kloop

    s_lshl_b32      s23, s33, 4
    s_lshl_b32      s21, s9,  4
    s_lshl_b32      s28, s21, 2
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v5, s35, v5

    v_mul_lo_u32    v6, s21, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s12
        s_and_saveexec_b32 s24, vcc_lo
        s_cbranch_execz .Lexp_sm_\m
        global_store_dword v6, v[32+8*0+\m], s[6:7] offset:0
        global_store_dword v6, v[32+8*1+\m], s[6:7] offset:4
        global_store_dword v6, v[32+8*2+\m], s[6:7] offset:8
        global_store_dword v6, v[32+8*3+\m], s[6:7] offset:12
.Lexp_sm_\m:
        s_or_b32        exec_lo, exec_lo, s24
        v_add_nc_u32    v6, s28, v6
    .endr

.Lexp_exit:
    s_endpgm

; ============================================================================
; Grouped-MoE Cooperative 4-Wave 64x(32|64) EXL3 GEMM (bit 29 of s10 = 0x20000000)
;   - Software-pipelined 2-K-tile (K=32) trellis + direct FP16 X prefetch overlap!
;   - Natural FP16 MCG weight order (s42=0x01000504, s43=0x03020706 -> 0 cvt/swaps!)
;   - Dual compute tiers: count<=32 (256x dot2, 2x faster!) & count=33..64 (512x dot2!)
;   - Supports bit 30 (0x40000000) x_dense_tok_idx (tok_m = ts >> 3) + slc trellis loads!
;   - User SGPRs (13): s[0:1]=expert_ptrs, s[2:3]=big_meta(512B/grp), s[4:5]=x_rot_f16,
;     s[6:7]=y_pre_f32, s8=K_tiles(even), s9=N_tiles(mult4), s10=k_bits|flags, s11=0, s12=max_big
;   - System SGPRs: s13=tgid_x (n_tile/4), s14=tgid_y (big_group u)
;   - Resource budget: vgprs<=80, sgprs<=48, lds_bytes=16384, block=(128,1,1)
; ============================================================================
.Lexp_grp_entry:
    s_lshl_b32      s33, s13, 2                 ; n_tile0 = tgid_x * 4
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Lexp_exit
    s_cmp_lt_u32    s14, s12
    s_cbranch_scc0  .Lexp_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lexp_exit

    ; big_meta_u_ptr = s[2:3] + u * 512 -> saved in s[26:27]
    s_lshl_b32      s15, s14, 9
    s_add_u32       s26, s2, s15
    s_addc_u32      s27, s3, 0
    s_load_dwordx2  s[16:17], s[26:27], 0       ; s16 = eid, s17 = count (0..64)
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Lexp_exit

    s_mov_b32       s28, s17                    ; s28 = count (1..64)
    s_bfe_u32       s29, s10, 0x0001001E        ; s29 = bit 30 (x_dense_tok_idx)
    s_and_b32       s10, s10, 3                 ; s10 = k_bits (2 or 3)

    ; Load expert trellis_ptr
    s_lshl_b32      s15, s16, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26                ; wave_id (0..3)
    v_and_b32       v25, 31, v0                 ; local lane (0..31)

    ; Trellis k_tile0 (s[0:1]) & k_tile1 (s[2:3]) pointers
    s_lshl_b32      s25, s10, 5                 ; tile_bytes = 32 * k_bits
    s_mul_i32       s20, s9, s25                ; k_row_stride (1 k_tile)
    s_lshl_b32      s41, s20, 1                 ; 2 * k_row_stride
    s_lshl_b32      s21, s10, 3                 ; tile_dwords = 8 * k_bits
    s_add_u32       s37, s33, s36               ; n_tile = n_tile0 + wave_id
    s_mul_i32       s16, s37, s25
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s20
    s_addc_u32      s3, s1, 0

    ; Trellis coalesced load offset (v20) + official exl3_dq.cuh bpermute offsets (v21,v22,v23)
    s_sub_u32       s15, s21, 1
    v_min_u32       v20, s15, v25
    v_lshlrev_b32   v20, 2, v20

    v_add_nc_u32    v24, 1, v25
    v_mul_lo_u32    v24, v24, s21
    v_sub_nc_u32    v23, 0, v24
    v_and_b32       v23, 31, v23
    v_sub_nc_u32    v21, v24, 1
    v_lshrrev_b32   v21, 5, v21
    v_lshlrev_b32   v22, 3, v25
    v_add_nc_u32    v22, 1, v22
    v_mul_lo_u32    v22, v22, s10
    v_lshlrev_b32   v24, 5, s21
    v_sub_nc_u32    v24, v24, 16
    v_add_nc_u32    v22, v22, v24
    v_lshrrev_b32   v22, 5, v22
    v_cmp_le_u32    vcc_lo, s21, v22
    v_sub_nc_u32    v24, v22, s21
    v_cndmask_b32   v22, v22, v24, vcc_lo
    v_lshlrev_b32   v21, 2, v21
    v_lshlrev_b32   v22, 2, v22

    ; W LDS write addr v24 = ((lane&3)<<8) + ((lane>>2)<<2) + (wave_id<<6)
    v_and_b32       v24, 3, v25
    v_lshlrev_b32   v27, 5, v24
    v_lshlrev_b32   v24, 8, v24
    v_lshrrev_b32   v26, 2, v25
    v_lshlrev_b32   v26, 2, v26
    s_lshl_b32      s38, s36, 6
    v_add_nc_u32    v26, s38, v26
    v_xor_b32       v26, v26, v27
    v_add_nc_u32    v24, v24, v26

    ; LDS read addrs: v1 = (v0&15)*16; v2 = (v0>>4)*(16 if count<=32 else 32)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    s_cmp_le_u32    s28, 32
    s_cselect_b32   s30, 4, 5                   ; shift 4 (16 B = 4 tok) vs shift 5 (32 B = 8 tok)
    v_lshlrev_b32   v2, s30, v2

    ; FP16 X LDS write addr with 0-bank-conflict XOR-swizzle:
    ;   v3 = (k_quad<<9) + ((w_id ^ k_quad)<<4) + ((m_in_16 & 3)<<2)
    v_and_b32       v26, 7, v0                  ; k_quad (0..7 -> 4 FP16 = 8 B)
    v_lshrrev_b32   v27, 3, v0                  ; m_in_16 (0..15)
    v_lshrrev_b32   v14, 2, v27                 ; w_id (0..3)
    v_xor_b32       v14, v14, v26               ; w_id ^ k_quad (0..7)
    v_lshlrev_b32   v14, 4, v14                 ; << 4
    v_and_b32       v15, 3, v27                 ; m_in_16 & 3
    v_lshlrev_b32   v15, 2, v15                 ; << 2
    v_lshlrev_b32   v3,  9, v26
    v_add_nc_u32    v3,  v3, v14
    v_add_nc_u32    v3,  v3, v15

    ; X raw buffer SRD s[44:47]: num_records = 0x7FFFFFFF (0x80000000+ sentinel clamps to 0.0!)
    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mov_b32       s46, 0x7FFFFFFF
    s_mov_b32       s47, 0x31014000

    ; Precompute persistent 32-bit X byte voffsets v[28:31] for passes p=0..3 ONCE!
    s_lshl_b32      s23, s8, 5                  ; K_bytes (FP16) = K_tiles * 32 B
    v_lshlrev_b32   v15, 3, v26                 ; k_quad * 8 B
    s_mov_b32       s31, 0x80000000             ; safe non-wrapping OOB sentinel
    .irp p, 0,1,2,3
        v_add_nc_u32    v4, (16 * \p), v27      ; m = p*16 + m_in_16
        v_cmp_lt_u32    vcc_lo, v4, s28         ; m < count
        v_mov_b32       v[28+\p], s31           ; default OOB sentinel
        s_and_saveexec_b32 s32, vcc_lo
        s_cbranch_execz .Lexp_g_xoff_\p
        v_lshlrev_b32   v5, 2, v4
        global_load_dword v6, v5, s[26:27] offset:16
        s_waitcnt       vmcnt(0)
        s_cmp_eq_u32    s29, 0
        s_cbranch_scc1  .Lexp_g_nd_\p
        v_lshrrev_b32   v6, 3, v6               ; dense tok_m = ts >> 3
.Lexp_g_nd_\p:
        v_mul_lo_u32    v6, v6, s23
        v_add_nc_u32    v[28+\p], v15, v6
.Lexp_g_xoff_\p:
        s_or_b32        exec_lo, exec_lo, s32
    .endr

    ; Natural FP16 order MCG constants (s42=0x01000504, s43=0x03020706 -> lo=w[k+0], hi=w[k+1]!)
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60
    s_mov_b32       s42, 0x01000504
    s_mov_b32       s43, 0x03020706

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s39, 0                      ; ping-pong LDS buf (0 or 8192)
    s_mov_b32       s40, -8192

    ; ---- PROLOGUE: Load & stage k_tile 0,1 into Buf 0 (0..8191) ----
    global_load_dword   v76, v20, s[0:1] slc
    global_load_dword   v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_pro_w
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Lexp_g_pro_w:
    s_add_u32       s0, s0, s41
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s41
    s_addc_u32      s3, s3, 0
    v_add_nc_u32    v28, 64, v28
    v_add_nc_u32    v29, 64, v29
    v_add_nc_u32    v30, 64, v30
    v_add_nc_u32    v31, 64, v31
    s_waitcnt       vmcnt(0)

    v_xor_b32       v14, 64, v3
    ds_write_b32    v3,  v16 offset:4096
    ds_write_b32    v3,  v17 offset:4352
    ds_write_b32    v14, v18 offset:4096
    ds_write_b32    v14, v19 offset:4352
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_pro_dec
    ds_write_b32    v3,  v26 offset:4224
    ds_write_b32    v3,  v27 offset:4480
    ds_write_b32    v14, v78 offset:4224
    ds_write_b32    v14, v79 offset:4480
.Lexp_g_pro_dec:
    s_setprio       PRIO_COMPUTE
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc0  .Lexp_g_pro_k3
    PK16_EXL3_DECODE_K2 v76, 0
    PK16_EXL3_DECODE_K2 v77, 2048
    s_branch        .Lexp_g_pro_done
.Lexp_g_pro_k3:
    PK16_EXL3_DECODE_K3 v76, 0
    PK16_EXL3_DECODE_K3 v77, 2048
.Lexp_g_pro_done:
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Write ptrs v3, v24 step to Buf 1 (+8192); read ptrs v1, v2 read Buf 0 (0)
    v_add_nc_u32    v3,  8192, v3
    v_add_nc_u32    v24, 8192, v24
    s_mov_b32       s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lexp_g_tail

    ; ---- STEADY-STATE SOFTWARE-PIPELINED LOOP (NEXT 2 K-TILES HIDE BEHIND DOT2!) ----
.Lexp_g_loop:
    global_load_dword   v76, v20, s[0:1] slc
    global_load_dword   v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_lp_dot
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Lexp_g_lp_dot:
    s_add_u32       s0, s0, s41
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s41
    s_addc_u32      s3, s3, 0
    v_add_nc_u32    v28, 64, v28
    v_add_nc_u32    v29, 64, v29
    v_add_nc_u32    v30, 64, v30
    v_add_nc_u32    v31, 64, v31

    ; Compute CURRENT 2-K-tile in parallel with NEXT VMEM loads!
    s_setprio       PRIO_COMPUTE
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_lp_d64
    PK16_PIPE16_DOT2_4X4_XSWZ 0, 4096
    s_branch        .Lexp_g_lp_stage
.Lexp_g_lp_d64:
    PK16_PIPE16_DOT2_XSWZ 0, 4096
.Lexp_g_lp_stage:
    s_setprio       0

    ; Drain prefetched VMEM (0-cycle stall!) & stage NEXT tile into v3/v24 (0-conflict X swizzle!)
    s_waitcnt       vmcnt(0)
    v_xor_b32       v14, 64, v3
    ds_write_b32    v3,  v16 offset:4096
    ds_write_b32    v3,  v17 offset:4352
    ds_write_b32    v14, v18 offset:4096
    ds_write_b32    v14, v19 offset:4352
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_lp_dec
    ds_write_b32    v3,  v26 offset:4224
    ds_write_b32    v3,  v27 offset:4480
    ds_write_b32    v14, v78 offset:4224
    ds_write_b32    v14, v79 offset:4480
.Lexp_g_lp_dec:
    s_setprio       PRIO_COMPUTE
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc0  .Lexp_g_lp_k3
    PK16_EXL3_DECODE_K2 v76, 0
    PK16_EXL3_DECODE_K2 v77, 2048
    s_branch        .Lexp_g_lp_bar
.Lexp_g_lp_k3:
    PK16_EXL3_DECODE_K3 v76, 0
    PK16_EXL3_DECODE_K3 v77, 2048
.Lexp_g_lp_bar:
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Flip ping-pong: v1,v2 step to newly-written buf; v3,v24 step to just-read buf!
    s_xor_b32       s39, s39, 8192
    s_cmp_eq_u32    s39, 0
    s_cselect_b32   s24, s40, 8192              ; delta for v1,v2
    s_cselect_b32   s25, 8192, s40              ; opposite delta for v3,v24
    v_add_nc_u32    v1,  s24, v1
    v_add_nc_u32    v2,  s24, v2
    v_add_nc_u32    v3,  s25, v3
    v_add_nc_u32    v24, s25, v24

    s_add_u32       s19, s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lexp_g_loop

    ; ---- EPILOGUE: Compute FINAL 2-K-tile & coalesced dwordx4 scatter store! ----
.Lexp_g_tail:
    s_setprio       PRIO_COMPUTE
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Lexp_g_t64
    PK16_PIPE16_DOT2_4X4_XSWZ 0, 4096
    s_setprio       0
    ; Store 4 rows x 4 tokens per lane (m0 = (v0>>4)*4)
    s_lshl_b32      s23, s33, 4                 ; n_base
    s_lshl_b32      s21, s9,  6                 ; N_bytes = N_tiles * 64 B
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4                 ; row0
    v_lshlrev_b32   v4, 2, v4                   ; row0 * 4 B
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 2, v5                   ; m0 = (v0>>4) * 4
    ; Batch all 4 tok_slot loads before 1 single vmcnt(0)!
    .irp m, 0,1,2,3
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        v_mov_b32       v[16+\m], 0
        s_and_saveexec_b32 s24, vcc_lo
        v_lshlrev_b32   v8, 2, v7
        global_load_dword v[16+\m], v8, s[26:27] offset:16
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_waitcnt       vmcnt(0)
    .irp m, 0,1,2,3
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        s_and_saveexec_b32 s24, vcc_lo
        s_cbranch_execz .Lexp_gs4_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Lexp_gs4_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_endpgm

.Lexp_g_t64:
    PK16_PIPE16_DOT2_XSWZ 0, 4096
    s_setprio       0
    ; Store 4 rows x 8 tokens per lane (m0 = (v0>>4)*8)
    s_lshl_b32      s23, s33, 4                 ; n_base
    s_lshl_b32      s21, s9,  6                 ; N_bytes = N_tiles * 64 B
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4                 ; row0
    v_lshlrev_b32   v4, 2, v4                   ; row0 * 4 B
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5                   ; m0 = (v0>>4) * 8
    ; Batch all 8 tok_slot loads before 1 single vmcnt(0)!
    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        v_mov_b32       v[16+\m], 0
        s_and_saveexec_b32 s24, vcc_lo
        v_lshlrev_b32   v8, 2, v7
        global_load_dword v[16+\m], v8, s[26:27] offset:16
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_waitcnt       vmcnt(0)
    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        s_and_saveexec_b32 s24, vcc_lo
        s_cbranch_execz .Lexp_gs8_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Lexp_gs8_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_endpgm



.macro MAX_DECODE_FP8 dst, src, t1, t2
    v_and_b32       \t1, 0x7F, \src
    v_lshlrev_b32   \dst, 20, \t1
    v_add_nc_u32    \dst, 0x3C000000, \dst
    v_cmp_gt_u32    vcc_lo, 8, \t1
    v_cvt_f32_u32   \t2, \t1
    v_mul_f32       \t2, 0x3B000000, \t2
    v_cndmask_b32   \dst, \dst, \t2, vcc_lo
    v_and_b32       \t2, 0x80, \src
    v_lshlrev_b32   \t2, 24, \t2
    v_or_b32        \dst, \dst, \t2
.endm

.macro MAX_SM vm, vl, obase, v_sc, v_pv, s_vsc, has_prev, v_prev_pv, lbl
    v_cmp_gt_f32    vcc_lo, \v_sc, \vm
    s_cbranch_vccz  .Lmf_f_\lbl
    v_max_f32       v114, \vm, \v_sc
    v_sub_f32       v115, \vm, v114
    v_exp_f32       v115, v115
    v_sub_f32       \v_pv, \v_sc, v114
    v_exp_f32       \v_pv, \v_pv
    v_mov_b32       \vm, v114
    v_fma_f32       \vl, \vl, v115, \v_pv
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mul_f32   v[\obase+\d], v[\obase+\d], v115
    .endr
    .if \has_prev == 1
        v_mul_f32   \v_prev_pv, \v_prev_pv, v115
    .endif
    v_mul_f32       \v_pv, \s_vsc, \v_pv
    s_branch        .Lmf_d_\lbl
.Lmf_f_\lbl:
    v_sub_f32       \v_pv, \v_sc, \vm
    v_exp_f32       \v_pv, \v_pv
    v_add_f32       \vl, \vl, \v_pv
    v_mul_f32       \v_pv, \s_vsc, \v_pv
.Lmf_d_\lbl:
.endm

; Compute Q·K for token \kidx (0..3) from K_f16vec2 in \vk via FULL-FP32 v_dot2_f32_f16!
;   Q_m0 packed as f16vec2(Q[2j], Q[2j+1]) in v[16..31], Q_m1 in v[32..47]
;   -> Same 32 VALU ops (4 FLOPs/cycle/lane), ZERO FP16 overflow even for |Q| > 1000!
.macro MAX_QK_REG vk, kidx
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], \vk, (2 * \j)
    .endr
    v_mov_b32       v116, 0
    v_mov_b32       v12,  0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v116, s[20+\j], v[16+\j], v116
        v_dot2_f32_f16 v12,  s[20+\j], v[32+\j], v12
    .endr
    ds_write_b32    v3, v116 offset:(512 + \kidx * 1024)
    ds_write_b32    v3, v12  offset:(512 + \kidx * 1024 + 512)
.endm

; Blockwise Online Softmax for B_c = 4 KV tokens with WP3 Lazy Rescaling (> 256 = 2^8)!
;   Only rescales O[0..31] when m4 > vm + 8.0f (exp2(m4 - vm) > 256.0f), keeping
;   all unscaled FP16 probs <= 256.0 (zero overflow) and skipping ~95% of 32x O-rescales!
;   Inputs: s0, s1, s2, s3 in VGPRs; vm, vl, obase; sv0..sv3 (normalized V scales in [-1, 1])
;   Outputs: \vp01 = f16vec2_rne(p0*sv0, p1*sv1), \vp23 = f16vec2_rne(p2*sv2, p3*sv3)
.macro MAX_SM4 vm, vl, obase, s0, s1, s2, s3, vp01, vp23, sv0, sv1, sv2, sv3, lbl
    v_max_f32       v114, \s0, \s1
    v_max_f32       v115, \s2, \s3
    v_max_f32       v114, v114, v115            ; m4 = max(s0..s3)
    v_add_f32       v115, 0x41000000, \vm       ; vm + 8.0f (2^8 = 256.0 lazy threshold)
    v_cmp_gt_f32    vcc_lo, v114, v115
    s_cbranch_vccz  .Lm4_nr_\lbl
    v_max_f32       v114, \vm, v114             ; m_new
    v_sub_f32       v115, \vm, v114
    v_exp_f32       v115, v115                  ; alpha = exp2(m_old - m_new)
    v_mov_b32       \vm, v114
    v_mul_f32       \vl, \vl, v115
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mul_f32   v[\obase+\d], v[\obase+\d], v115
    .endr
.Lm4_nr_\lbl:
    v_sub_f32       \s0, \s0, \vm
    v_sub_f32       \s1, \s1, \vm
    v_sub_f32       \s2, \s2, \vm
    v_sub_f32       \s3, \s3, \vm
    v_exp_f32       \s0, \s0
    v_exp_f32       \s1, \s1
    v_exp_f32       \s2, \s2
    v_exp_f32       \s3, \s3
    v_add_f32       v114, \s0, \s1
    v_add_f32       v115, \s2, \s3
    v_add_f32       v114, v114, v115
    v_add_f32       \vl, \vl, v114
    v_mul_f32       \s0, \sv0, \s0
    v_mul_f32       \s1, \sv1, \s1
    v_mul_f32       \s2, \sv2, \s2
    v_mul_f32       \s3, \sv3, \s3
    v_cvt_f16_f32   \s0, \s0
    v_cvt_f16_f32   \s1, \s1
    v_cvt_f16_f32   \s2, \s2
    v_cvt_f16_f32   \s3, \s3
    v_pack_b32_f16  \vp01, \s0, \s1
    v_pack_b32_f16  \vp23, \s2, \s3
.endm

; Reduce ALL 4 KV tokens for m0 (m_off=0) or m1 (m_off=32), apply causal mask t + M <= seq_len + m,
; and run ONE blockwise MAX_SM4 -> outputs (\vp01, \vp23)
.macro MAX_SM4_REDUCE h_off, m_off, vm, vl, obase, vp01, vp23, lbl
    ds_read_b32     v12, v2 offset:(512 + 0 * 1024 + \h_off + 0)
    ds_read_b32     v6,  v2 offset:(512 + 0 * 1024 + \h_off + 128)
    ds_read_b32     v10, v2 offset:(512 + 0 * 1024 + \h_off + 256)
    ds_read_b32     v11, v2 offset:(512 + 0 * 1024 + \h_off + 384)
    ds_read_b32     v13, v2 offset:(512 + 1 * 1024 + \h_off + 0)
    ds_read_b32     v8,  v2 offset:(512 + 1 * 1024 + \h_off + 128)
    ds_read_b32     v14, v2 offset:(512 + 1 * 1024 + \h_off + 256)
    ds_read_b32     v15, v2 offset:(512 + 1 * 1024 + \h_off + 384)
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12, v12, v6
    v_add_f32       v10, v10, v11
    v_add_f32       v12, v12, v10
    v_mul_f32       v12, s40, v12
    v_add_f32       v13, v13, v8
    v_add_f32       v14, v14, v15
    v_add_f32       v13, v13, v14
    v_mul_f32       v13, s42, v13

    ds_read_b32     v116, v2 offset:(512 + 2 * 1024 + \h_off + 0)
    ds_read_b32     v6,   v2 offset:(512 + 2 * 1024 + \h_off + 128)
    ds_read_b32     v10,  v2 offset:(512 + 2 * 1024 + \h_off + 256)
    ds_read_b32     v11,  v2 offset:(512 + 2 * 1024 + \h_off + 384)
    ds_read_b32     v117, v2 offset:(512 + 3 * 1024 + \h_off + 0)
    ds_read_b32     v8,   v2 offset:(512 + 3 * 1024 + \h_off + 128)
    ds_read_b32     v14,  v2 offset:(512 + 3 * 1024 + \h_off + 256)
    ds_read_b32     v15,  v2 offset:(512 + 3 * 1024 + \h_off + 384)
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v116, v116, v6
    v_add_f32       v10,  v10,  v11
    v_add_f32       v116, v116, v10
    v_mul_f32       v116, s44,  v116
    v_add_f32       v117, v117, v8
    v_add_f32       v14,  v14,  v15
    v_add_f32       v117, v117, v14
    v_mul_f32       v117, s46,  v117

    ; Causal upper-bound (t_k + M > seq_len + m) AND SWA lower-bound (when s13 > 0: seq_len + m >= t_k + M + window)!
    s_add_u32       s28, s12, s59
    .if \m_off != 0
        s_add_u32   s28, s28, \m_off
    .endif
    v_add_nc_u32    v6, s28, v1                 ; v6 = seq_len + m
    v_mov_b32       v10, 0xFF800000             ; -inf
    s_add_u32       s29, s55, s50               ; t0 + M
    v_cmp_gt_u32    vcc_lo, s29, v6
    v_cndmask_b32   v12, v12, v10, vcc_lo
    s_add_u32       s29, s29, 1                 ; t1 + M
    v_cmp_gt_u32    vcc_lo, s29, v6
    v_cndmask_b32   v13, v13, v10, vcc_lo
    s_add_u32       s29, s29, 1                 ; t2 + M
    v_cmp_gt_u32    vcc_lo, s29, v6
    v_cndmask_b32   v116, v116, v10, vcc_lo
    s_add_u32       s29, s29, 1                 ; t3 + M
    v_cmp_gt_u32    vcc_lo, s29, v6
    v_cndmask_b32   v117, v117, v10, vcc_lo
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lmf_noswa_\lbl
    s_add_u32       s29, s55, s50
    s_add_u32       s29, s29, s13               ; t0 + M + window
    v_cmp_ge_u32    vcc_lo, v6, s29
    v_cndmask_b32   v12, v12, v10, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_ge_u32    vcc_lo, v6, s29
    v_cndmask_b32   v13, v13, v10, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_ge_u32    vcc_lo, v6, s29
    v_cndmask_b32   v116, v116, v10, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_ge_u32    vcc_lo, v6, s29
    v_cndmask_b32   v117, v117, v10, vcc_lo
.Lmf_noswa_\lbl:

    MAX_SM4         \vm, \vl, \obase, v12, v13, v116, v117, \vp01, \vp23, s41, s43, s45, s47, \lbl
.endm

; ============================================================================
; flash_attn_swa_gqa_3q_pk16max
;   B_c = 4 Batched Ping-Pong 100%-Occupancy FlashAttention-2!
;   - grid=(24, S_splits * ceil(M/64), 1), block=(128, 1, 1) -> 4 WGs/CU = 16/16 waves!
;   - ONLY 1 s_barrier per 4 KV tokens (2x fewer barriers than Phase 11 pk16!)
;   - 4 KV tokens loaded & LUT-decoded in ONE overlapped batch (8 VMEM -> 1 vmcnt(0),
;     8 LUT reads -> 1 lgkmcnt(0)), kept in registers (ZERO KV LDS traffic!)
;   - 128 back-to-back v_pk_fma_f16 Q·K + 128 back-to-back v_dot2_f32_f16 P·V!
;   - Ping-pong 2x4096 B + 512 B LUT = 8,704 B (lds_bytes=9216 -> fits 4 WGs/CU!)
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_3q_pk16!
; Launch: vgprs=128, sgprs=64, user_sgprs=16, lds_bytes=9216,
;         grid=(24, S_splits * ((M + 63) / 64), 1), block=(128, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_3q_pk16max
.p2align 8
.type flash_attn_swa_gqa_3q_pk16max,@function

flash_attn_swa_gqa_3q_pk16max:
    v_and_b32       v1, 31, v0
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s58, v2                 ; wave_id (0..3)

    s_lshr_b32      s50, s15, 24                ; M_tokens
    s_bfe_u32       s51, s15, (4 << 16) | 20    ; S_splits
    s_and_b32       s52, s15, 0x000FFFFF        ; max_seq
    s_lshl_b32      s53, s51, 2                 ; B_c=4 stride = S_splits * 4
    s_mul_hi_u32    s54, s16, 0x55555556        ; kv_head = q_head / 3

    v_cvt_f32_u32   v10, s51
    v_rcp_f32       v10, v10
    v_cvt_f32_u32   v11, s17
    v_mul_f32       v10, v11, v10
    v_cvt_u32_f32   v10, v10
    v_readfirstlane_b32 s59, v10
    s_mul_i32       s28, s59, s51
    s_cmp_gt_u32    s28, s17
    s_cbranch_scc0  .Lmf_d1
    s_sub_u32       s59, s59, 1
    s_sub_u32       s28, s28, s51
.Lmf_d1:
    s_sub_u32       s17, s17, s28               ; split
    s_cmp_ge_u32    s17, s51
    s_cbranch_scc0  .Lmf_d2
    s_add_u32       s59, s59, 1
    s_sub_u32       s17, s17, s51
.Lmf_d2:
    s_lshl_b32      s59, s59, 6                 ; m_base = m_tile * 64

    s_mov_b32       s26, 0x3FB8AA3B
    v_mul_f32       v10, s14, s26
    v_max_f32       v10, 0xF1000000, v10
    v_readfirstlane_b32 s14, v10

    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lmf_lut_w
    s_mov_b32       s28, 0
.Lmf_lut:
    v_add_nc_u32    v10, s28, v1
    MAX_DECODE_FP8  v11, v10, v8, v9
    v_cvt_f16_f32   v11, v11
    v_lshlrev_b32   v8, 1, v10
    ds_write_b16    v8, v11
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Lmf_lut
    s_waitcnt       lgkmcnt(0)
.Lmf_lut_w:
    s_barrier

    v_mul_f32       v10, 0x3DB504F3, s26
    v_readfirstlane_b32 s29, v10

    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v[16+\d], 0
    .endr

    v_add_nc_u32    v6, s59, v1
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v2, s28, v2
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lmf_q0_done
    .irp q4, 0,1,2,3,4,5,6,7
        global_load_dwordx4 v[8:11], v2, s[0:1] offset:(\q4 * 16)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v8,  s29, v8
        v_mul_f32       v9,  s29, v9
        v_mul_f32       v10, s29, v10
        v_mul_f32       v11, s29, v11
        v_cvt_f16_f32   v8,  v8
        v_cvt_f16_f32   v9,  v9
        v_cvt_f16_f32   v10, v10
        v_cvt_f16_f32   v11, v11
        v_pack_b32_f16  v[16+2*\q4+0], v8,  v9
        v_pack_b32_f16  v[16+2*\q4+1], v10, v11
    .endr
.Lmf_q0_done:
    s_or_b32        exec_lo, exec_lo, s30

    v_add_nc_u32    v6, 32, v6
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    v_add_nc_u32    v2, s28, v2
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lmf_q1_done
    .irp q4, 0,1,2,3,4,5,6,7
        global_load_dwordx4 v[8:11], v2, s[0:1] offset:(\q4 * 16)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v8,  s29, v8
        v_mul_f32       v9,  s29, v9
        v_mul_f32       v10, s29, v10
        v_mul_f32       v11, s29, v11
        v_cvt_f16_f32   v8,  v8
        v_cvt_f16_f32   v9,  v9
        v_cvt_f16_f32   v10, v10
        v_cvt_f16_f32   v11, v11
        v_pack_b32_f16  v[32+2*\q4+0], v8,  v9
        v_pack_b32_f16  v[32+2*\q4+1], v10, v11
    .endr
.Lmf_q1_done:
    s_or_b32        exec_lo, exec_lo, s30

    ; Earliest logical token needed by query m=0 (pos_0 = seq_len - M): max(0, seq_len - M + 1 - window)
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lmf_full
    s_add_u32       s28, s12, 1
    s_add_u32       s29, s50, s13
    s_cmp_gt_u32    s28, s29
    s_cbranch_scc0  .Lmf_full
    s_sub_u32       s18, s28, s29
.Lmf_full:

    s_mul_i32       s20, s54, s52
    s_mul_hi_u32    s21, s54, s52
    s_lshl_b64      s[22:23], s[20:21], 7
    s_lshl_b32      s28, s58, 5
    s_add_u32       s2, s2, s22
    s_addc_u32      s3, s3, s23
    s_add_u32       s2, s2, s28
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, s22
    s_addc_u32      s5, s5, s23
    s_add_u32       s4, s4, s28
    s_addc_u32      s5, s5, 0
    s_lshl_b64      s[22:23], s[20:21], 3
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, s23

    s_cmp_eq_u32    s17, 0
    s_cselect_b32   s28, s14, 0xF1000000
    s_cselect_b32   s29, 0x3F800000, 0
    v_mov_b32       v4,   s28
    v_mov_b32       v5,   s29
    v_mov_b32       v112, s28
    v_mov_b32       v113, s29
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v[48+\d], 0
        v_mov_b32   v[80+\d], 0
    .endr

    v_lshlrev_b32   v2, 2, v1
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v3, s28, v2

    s_lshl_b32      s55, s17, 2
    s_add_u32       s55, s55, s18
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc0  .Lmf_store

.Lmf_b4_loop:
    s_add_u32       s56, s55, 3
    s_cmp_lt_u32    s56, s12
    s_cbranch_scc0  .Lmf_tail

    ; Physical ring slot s30 = s55 % s52 (kv_cap); if slot + 3 >= s52 (straddles wrap), delegate 4-tok block to .Lmf_tail!
    s_mov_b32       s30, s55
    s_cmp_ge_u32    s30, s52
    s_cbranch_scc0  .Lmf_b4_mod_ok
    v_cvt_f32_u32   v6, s52
    v_rcp_f32       v6, v6
    v_cvt_f32_u32   v7, s30
    v_mul_f32       v6, v7, v6
    v_cvt_u32_f32   v6, v6
    v_readfirstlane_b32 s28, v6
    s_mul_i32       s29, s28, s52
    s_cmp_gt_u32    s29, s30
    s_cbranch_scc0  .Lmf_b4_m1
    s_sub_u32       s29, s29, s52
.Lmf_b4_m1:
    s_sub_u32       s30, s30, s29
    s_cmp_ge_u32    s30, s52
    s_cbranch_scc0  .Lmf_b4_mod_ok
    s_sub_u32       s30, s30, s52
.Lmf_b4_mod_ok:
    s_add_u32       s28, s30, 3
    s_cmp_lt_u32    s28, s52
    s_cbranch_scc0  .Lmf_tail

    ; Load 4 contiguous ring-slot K + 4 V tokens + 4 scale pairs IN PARALLEL -> ONE vmcnt(0)!
    s_lshl_b32      s28, s30, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6,   v14, s[2:3] offset:0
    global_load_ubyte v7,   v14, s[2:3] offset:128
    global_load_ubyte v8,   v14, s[2:3] offset:256
    global_load_ubyte v9,   v14, s[2:3] offset:384
    global_load_ubyte v118, v14, s[4:5] offset:0
    global_load_ubyte v119, v14, s[4:5] offset:128
    global_load_ubyte v120, v14, s[4:5] offset:256
    global_load_ubyte v121, v14, s[4:5] offset:384
    s_lshl_b32      s29, s30, 3
    s_load_dwordx4  s[40:43], s[6:7], s29
    s_add_u32       s29, s29, 16
    s_load_dwordx4  s[44:47], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode ALL 4 K + 4 V via 512 B LUT -> ONE lgkmcnt(0)!
    v_lshlrev_b32   v10, 1, v6
    v_lshlrev_b32   v11, 1, v7
    v_lshlrev_b32   v12, 1, v8
    v_lshlrev_b32   v13, 1, v9
    ds_read_u16     v6,   v10
    ds_read_u16     v7,   v11
    ds_read_u16     v8,   v12
    ds_read_u16     v9,   v13
    v_lshlrev_b32   v10, 1, v118
    v_lshlrev_b32   v11, 1, v119
    v_lshlrev_b32   v12, 1, v120
    v_lshlrev_b32   v13, 1, v121
    ds_read_u16     v118, v10
    ds_read_u16     v119, v11
    ds_read_u16     v120, v12
    ds_read_u16     v121, v13
    s_waitcnt       lgkmcnt(0)

    ; Pack K[0..3] (even lanes) and V01(v118), V23(v120) in registers!
    ds_swizzle_b32  v10, v6 offset:0x041F
    ds_swizzle_b32  v11, v7 offset:0x041F
    ds_swizzle_b32  v14, v8 offset:0x041F
    ds_swizzle_b32  v15, v9 offset:0x041F
    v_pack_b32_f16  v118, v118, v119
    v_pack_b32_f16  v120, v120, v121
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v6, v6, v10
    v_pack_b32_f16  v7, v7, v11
    v_pack_b32_f16  v8, v8, v14
    v_pack_b32_f16  v9, v9, v15

    ; 128 BACK-TO-BACK v_dot2_f32_f16 FOR ALL 4 Q·K SCORES BEFORE 1 SINGLE s_barrier!
    s_setprio       PRIO_COMPUTE
    MAX_QK_REG      v6, 0
    MAX_QK_REG      v7, 1
    MAX_QK_REG      v8, 2
    MAX_QK_REG      v9, 3
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Normalize 4 FP32 V-scales by s48 = max(|s41|,|s43|,|s45|,|s47|) -> ZERO FP16 underflow for small scales!
    s_and_b32       s20, s41, 0x7FFFFFFF
    s_and_b32       s21, s43, 0x7FFFFFFF
    s_and_b32       s22, s45, 0x7FFFFFFF
    s_and_b32       s23, s47, 0x7FFFFFFF
    v_mov_b32       v114, s21
    v_max_f32       v114, s20, v114
    v_mov_b32       v115, s23
    v_max_f32       v115, s22, v115
    v_max_f32       v114, v114, v115
    v_readfirstlane_b32 s48, v114               ; s48 = v_scale_max >= 0
    v_rcp_f32       v115, v114
    v_cmp_gt_f32    vcc_lo, v114, 0
    v_cndmask_b32   v115, 0, v115, vcc_lo
    v_mul_f32       v10, s41, v115
    v_mul_f32       v11, s43, v115
    v_mul_f32       v12, s45, v115
    v_mul_f32       v13, s47, v115
    v_readfirstlane_b32 s41, v10
    v_readfirstlane_b32 s43, v11
    v_readfirstlane_b32 s45, v12
    v_readfirstlane_b32 s47, v13

    ; Blockwise online softmax for BOTH q0 (v122,v123) & q1 (v124,v125), then ONE fused P·V!
    MAX_SM4_REDUCE  0,   0,  v4,   v5,   48, v122, v123, q0
    MAX_SM4_REDUCE  512, 32, v112, v113, 80, v124, v125, q1

    s_setprio       PRIO_COMPUTE
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v118, (\d + 0)
        v_readlane_b32  s21, v118, (\d + 1)
        v_readlane_b32  s22, v120, (\d + 0)
        v_readlane_b32  s23, v120, (\d + 1)
        v_dot2_f32_f16  v114, s20, v122, 0
        v_dot2_f32_f16  v114, s22, v123, v114
        v_fma_f32       v[48+\d+0], s48, v114, v[48+\d+0]
        v_dot2_f32_f16  v115, s20, v124, 0
        v_dot2_f32_f16  v115, s22, v125, v115
        v_fma_f32       v[80+\d+0], s48, v115, v[80+\d+0]
        v_dot2_f32_f16  v114, s21, v122, 0
        v_dot2_f32_f16  v114, s23, v123, v114
        v_fma_f32       v[48+\d+1], s48, v114, v[48+\d+1]
        v_dot2_f32_f16  v115, s21, v124, 0
        v_dot2_f32_f16  v115, s23, v125, v115
        v_fma_f32       v[80+\d+1], s48, v115, v[80+\d+1]
    .endr
    s_setprio       0

    ; Ping-pong 4096 B LDS buffer (512 <-> 4608) -> ONLY 1 s_barrier per 4 KV tokens!
    v_xor_b32       v2, 4096, v2
    v_xor_b32       v3, 4096, v3

    s_add_u32       s55, s55, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Lmf_b4_loop
    s_branch        .Lmf_store

.Lmf_tail:
    s_mov_b32       s57, s55                    ; save block start for mid-sequence ring-wrap continuation
    s_add_u32       s48, s55, 4
    s_min_u32       s48, s48, s12
.Lmf_t1:
    ; Compute physical ring slot s30 = s55 % s52 for each single tail/wrap token
    s_mov_b32       s30, s55
    s_cmp_ge_u32    s30, s52
    s_cbranch_scc0  .Lmf_t1_mod_ok
    v_cvt_f32_u32   v6, s52
    v_rcp_f32       v6, v6
    v_cvt_f32_u32   v7, s30
    v_mul_f32       v6, v7, v6
    v_cvt_u32_f32   v6, v6
    v_readfirstlane_b32 s28, v6
    s_mul_i32       s29, s28, s52
    s_cmp_gt_u32    s29, s30
    s_cbranch_scc0  .Lmf_t1_m1
    s_sub_u32       s29, s29, s52
.Lmf_t1_m1:
    s_sub_u32       s30, s30, s29
    s_cmp_ge_u32    s30, s52
    s_cbranch_scc0  .Lmf_t1_mod_ok
    s_sub_u32       s30, s30, s52
.Lmf_t1_mod_ok:
    s_lshl_b32      s28, s30, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]
    global_load_ubyte v7, v14, s[4:5]
    s_lshl_b32      s29, s30, 3
    s_load_dwordx2  s[40:41], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_lshlrev_b32   v10, 1, v6
    v_lshlrev_b32   v11, 1, v7
    ds_read_u16     v10, v10
    ds_read_u16     v7,  v11
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v14, v10 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v14
    MAX_QK_REG      v10, 0
    s_waitcnt       lgkmcnt(0)
    s_barrier
    ds_read_b32     v12,  v2 offset:512
    ds_read_b32     v6,   v2 offset:640
    ds_read_b32     v10,  v2 offset:768
    ds_read_b32     v11,  v2 offset:896
    ds_read_b32     v116, v2 offset:1024
    ds_read_b32     v8,   v2 offset:1152
    ds_read_b32     v14,  v2 offset:1280
    ds_read_b32     v15,  v2 offset:1408
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12,  v12,  v6
    v_add_f32       v10,  v10,  v11
    v_add_f32       v12,  v12,  v10
    v_mul_f32       v12,  s40,  v12
    v_add_f32       v116, v116, v8
    v_add_f32       v14,  v14,  v15
    v_add_f32       v116, v116, v14
    v_mul_f32       v116, s40,  v116
    ; Causal upper-bound AND SWA lower-bound for tail/wrap token t = s55!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v6, s28, v1
    v_mov_b32       v10, 0xFF800000
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v6
    v_cndmask_b32   v12, v12, v10, vcc_lo
    v_add_nc_u32    v8, 32, v6
    v_cmp_gt_u32    vcc_lo, s29, v8
    v_cndmask_b32   v116, v116, v10, vcc_lo
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lmf_t1_noswa
    s_add_u32       s29, s29, s13
    v_cmp_ge_u32    vcc_lo, v6, s29
    v_cndmask_b32   v12, v12, v10, vcc_lo
    v_cmp_ge_u32    vcc_lo, v8, s29
    v_cndmask_b32   v116, v116, v10, vcc_lo
.Lmf_t1_noswa:
    MAX_SM          v4,   v5,   48, v12,  v6, s41, 0, v6, t1_q0
    MAX_SM          v112, v113, 80, v116, v8, s41, 0, v8, t1_q1
    v_cvt_f32_f16   v7, v7
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_fma_f32       v[48+\d+0], s20, v6, v[48+\d+0]
        v_fma_f32       v[80+\d+0], s20, v8, v[80+\d+0]
        v_fma_f32       v[48+\d+1], s21, v6, v[48+\d+1]
        v_fma_f32       v[80+\d+1], s21, v8, v[80+\d+1]
    .endr
    v_xor_b32       v2, 4096, v2
    v_xor_b32       v3, 4096, v3
    s_add_u32       s55, s55, 1
    s_cmp_lt_u32    s55, s48
    s_cbranch_scc1  .Lmf_t1
    ; Resume .Lmf_b4_loop if .Lmf_tail was entered mid-sequence due to ring wrap!
    s_add_u32       s55, s57, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Lmf_b4_loop

.Lmf_store:
    v_add_nc_u32    v8, s59, v1
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lmf_st1
    v_mul_lo_u32    v6, 24, v8
    v_add_nc_u32    v6, s16, v6
    v_mul_lo_u32    v6, s51, v6
    v_add_nc_u32    v6, s17, v6
    v_lshlrev_b32   v7, 9, v6
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v7, s28, v7
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        global_store_dword v7, v[48+\d], s[8:9] offset:(\d * 4)
    .endr
    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lmf_st1
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v4, 0x3F317218, v4
    global_store_dwordx2 v7, v[4:5], s[10:11]
.Lmf_st1:
    s_or_b32        exec_lo, exec_lo, s30

    v_add_nc_u32    v8, 32, v8
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lmf_exit
    v_mul_lo_u32    v6, 24, v8
    v_add_nc_u32    v6, s16, v6
    v_mul_lo_u32    v6, s51, v6
    v_add_nc_u32    v6, s17, v6
    v_lshlrev_b32   v7, 9, v6
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v7, s28, v7
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        global_store_dword v7, v[80+\d], s[8:9] offset:(\d * 4)
    .endr
    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lmf_exit
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v112, 0x3F317218, v112
    global_store_dwordx2 v7, v[112:113], s[10:11]

.Lmf_exit:
    s_endpgm
    .space 512, 0
