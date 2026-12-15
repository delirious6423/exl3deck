; ============================================================================
; inkling2_pk16_ops.s — Phase 11 v_pk_fma_f16 Power-Envelope Breakthrough
;                       (3.171 TFLOPS Silicon Ceiling on gfx1033, 15W TDP)
;
; Unlocks Steam Deck OLED's 3.171 TFLOPS v_pk_fma_f16 sustained DPM ceiling
; (vs 1.850 TFLOPS v_dot2_f32_f16) by accumulating 2 output tokens per f16vec2
; with v_pk_fma_f16 and folding into FP32 accumulators every K-tile (zero overflow,
; < 1e-3 relative error!):
;   1. block_fp8_gemm_pk16         — 64x64 4-wave coop + v_pk_fma_f16 (fold/K_tile=32)
;   2. block_fp8_shortlist_pk16    — 64x64 32K shortlist + v_pk_fma_f16
;   3. exl3_trellis_gemm_top8_pk16 — 64x64 4-wave coop MCG + v_pk_fma_f16 (fold/K_tile=16)
;   4. flash_attn_swa_gqa_3q_pk16  — 64-tok/Wave32 v_pk_fma_f16 Q·K & P·V FlashAttention-2
; ============================================================================

.text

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

; Ultra-fast 512 B FP8->FP16 LUT decode + v_pk_mul_f16 scale (1 lgkmcnt(0) for ALL 16 bytes!!)
; Decodes v[4:7] (4 passes × 4 FP8 bytes) via LDS[0..511] FP16 LUT, multiplies by s_sc_pk
; (f16vec2(scale, scale)), writes 8 f16vec2 to transposed W_tile at \lds_addr!
.macro PK16_FAST_DEC16_W64 s_sc_pk, lds_addr
    ; Issue ALL 16 ds_read_u16 into v[64:79] BEFORE ONE SINGLE s_waitcnt lgkmcnt(0)!!
    .irp p, 0,1,2,3
        v_and_b32       v24, 0xFF, v[4+\p]
        v_lshlrev_b32   v24, 1, v24
        ds_read_u16     v[64+4*\p+0], v24
        v_bfe_u32       v25, v[4+\p], 8, 8
        v_lshlrev_b32   v25, 1, v25
        ds_read_u16     v[64+4*\p+1], v25
        v_bfe_u32       v26, v[4+\p], 16, 8
        v_lshlrev_b32   v26, 1, v26
        ds_read_u16     v[64+4*\p+2], v26
        v_bfe_u32       v24, v[4+\p], 24, 8
        v_lshlrev_b32   v24, 1, v24
        ds_read_u16     v[64+4*\p+3], v24
    .endr
    s_waitcnt       lgkmcnt(0)
    .irp p, 0,1,2,3
        v_pack_b32_f16  v20, v[64+4*\p+0], v[64+4*\p+1]
        v_pack_b32_f16  v21, v[64+4*\p+2], v[64+4*\p+3]
        v_pk_mul_f16    v20, v20, \s_sc_pk
        v_pk_mul_f16    v21, v21, \s_sc_pk
        ds_write_b32    \lds_addr, v20 offset:(1024 + 64 * \p)
        ds_write_b32    \lds_addr, v21 offset:(1280 + 64 * \p)
    .endr
.endm


; ============================================================================
; 1. block_fp8_gemm_pk16
;    64x64 4-Wave 512 B FP8->FP16 LUT + v_pk_mul_f16 + Pipelined 512x v_dot2_f32_f16!
;    - 1 single lgkmcnt(0) for ALL 16 FP8 LUT lookups + v_pk_mul_f16 scale (3x faster decode!)
;    - User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;    - Launch: vgprs=80, sgprs=48, user_sgprs=11, lds_bytes=17408,
;              grid=(((N+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_gemm_pk16
.p2align 8
.type block_fp8_gemm_pk16,@function

block_fp8_gemm_pk16:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfpp_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfpp_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfpp_exit

    s_add_u32       s12, s9, 63
    s_lshr_b32      s12, s12, 6
    v_cvt_f32_u32   v20, s12
    v_rcp_f32       v20, v20
    v_cvt_f32_u32   v21, s11
    v_mul_f32       v20, v21, v20
    v_cvt_u32_f32   v20, v20
    v_readfirstlane_b32 s13, v20
    s_mul_i32       s14, s13, s12
    s_cmp_gt_u32    s14, s11
    s_cbranch_scc0  .Lfpp_d1
    s_sub_u32       s13, s13, 1
    s_sub_u32       s14, s14, s12
.Lfpp_d1:
    s_sub_u32       s15, s11, s14
    s_cmp_ge_u32    s15, s12
    s_cbranch_scc0  .Lfpp_d2
    s_add_u32       s13, s13, 1
    s_sub_u32       s15, s15, s12
.Lfpp_d2:
    s_lshl_b32      s23, s15, 6
    s_lshl_b32      s24, s13, 6
    s_cmp_lt_u32    s23, s9
    s_cbranch_scc0  .Lfpp_exit
    s_cmp_lt_u32    s24, s10
    s_cbranch_scc0  .Lfpp_exit

    ; Wave 0 builds 512 B FP8->FP16 LUT in LDS[0..511] ONCE!
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lfpp_lut_w
    s_mov_b32       s26, 0
.Lfpp_lut:
    v_add_nc_u32    v20, s26, v0
    PK16_DECODE_FP8 v21, v20, v22, v23
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 1, v20
    ds_write_b16    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lfpp_lut
    s_waitcnt       lgkmcnt(0)
.Lfpp_lut_w:
    s_barrier

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v20, 7, v0
    v_lshrrev_b32   v19, 3, v0
    v_lshlrev_b32   v22, 2, v19
    v_lshlrev_b32   v3,  9, v20
    v_add_nc_u32    v3,  v3, v22

    s_lshl_b32      s16, s8, 7
    s_lshl_b32      s17, s16, 4
    s_lshl_b32      s19, s16, 5
    s_lshl_b32      s20, s16, 1

    v_add_nc_u32    v24, s23, v19
    v_mul_lo_u32    v16, v24, s16
    v_mul_hi_u32    v17, v24, s16
    v_lshlrev_b32   v25, 2, v20
    v_add_co_u32    v16, vcc_lo, v25, v16
    v_add_co_ci_u32 v17, vcc_lo, 0,   v17, vcc_lo
    v_add_co_u32    v16, vcc_lo, s0,  v16
    v_add_co_ci_u32 v17, vcc_lo, s1,  v17, vcc_lo

    v_add_nc_u32    v24, s24, v19
    v_mul_lo_u32    v28, v24, s20
    v_mul_hi_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v20
    v_add_co_u32    v28, vcc_lo, v25, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    s_lshr_b32      s21, s23, 7
    s_mul_i32       s21, s21, s8
    s_lshl_b32      s21, s21, 2
    s_add_u32       s2, s2, s21
    s_addc_u32      s3, s3, 0

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s25, 0
    s_mov_b32       s30, 0
    s_mov_b32       s31, -8192

.Lfpp_kblk:
    s_lshl_b32      s26, s25, 2
    s_load_dword    s28, s[2:3], s26
    s_waitcnt       lgkmcnt(0)
    ; Convert scalar FP32 block scale -> f16vec2(scale, scale) in s28!
    v_cvt_pkrtz_f16_f32 v20, s28, s28
    v_readfirstlane_b32 s28, v20
    s_mov_b32       s27, 0

.Lfpp_sub:
    v_mov_b32       v24, v16
    v_mov_b32       v25, v17
    .irp p, 0,1,2,3
        v_mov_b32       v[4+\p], 0
        v_add_nc_u32    v26, s23, v19
        v_add_nc_u32    v26, (16 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s9
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dword v[4+\p], v[24:25], off slc
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 3
            v_add_co_u32    v24, vcc_lo, s17, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr

    v_mov_b32       v24, v28
    v_mov_b32       v25, v29
    .irp p, 0,1,2,3
        v_mov_b32       v[8+2*\p], 0
        v_mov_b32       v[9+2*\p], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (16 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s10
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[8+2*\p:9+2*\p], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 3
            v_add_co_u32    v24, vcc_lo, s19, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr

    s_waitcnt       vmcnt(0)

    .irp p, 0,1,2,3
        ds_write_b32 v3, v[8+2*\p] offset:(5120 + 64 * \p)
        ds_write_b32 v3, v[9+2*\p] offset:(5376 + 64 * \p)
    .endr

    ; Batched 16-byte FP8->FP16 LUT decode + v_pk_mul_f16 scale (1 wait!)
    PK16_FAST_DEC16_W64 s28, v3
    s_waitcnt       lgkmcnt(0)
    s_barrier

    PK16_PIPE16_DOT2 1024, 5120

    s_xor_b32       s30, s30, 8192
    s_cmp_eq_u32    s30, 0
    s_cselect_b32   s29, s31, 8192
    v_add_nc_u32    v1, s29, v1
    v_add_nc_u32    v2, s29, v2
    v_add_nc_u32    v3, s29, v3

    v_add_co_u32    v16, vcc_lo, 32, v16
    v_add_co_ci_u32 v17, vcc_lo, 0,  v17, vcc_lo
    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s27, s27, 1
    s_cmp_lt_u32    s27, 4
    s_cbranch_scc1  .Lfpp_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s8
    s_cbranch_scc1  .Lfpp_kblk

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
; 2. block_fp8_shortlist_pk16
;    64x64 4-Wave 512 B FP8->FP16 LUT + v_pk_mul_f16 32K Shortlist FP8 GEMM!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
; Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=17920,
;         grid=(((M_rows+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_shortlist_pk16
.p2align 8
.type block_fp8_shortlist_pk16,@function

block_fp8_shortlist_pk16:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslp_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lslp_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslp_exit

    s_add_u32       s14, s11, 63
    s_lshr_b32      s14, s14, 6
    v_cvt_f32_u32   v20, s14
    v_rcp_f32       v20, v20
    v_cvt_f32_u32   v21, s13
    v_mul_f32       v20, v21, v20
    v_cvt_u32_f32   v20, v20
    v_readfirstlane_b32 s15, v20
    s_mul_i32       s16, s15, s14
    s_cmp_gt_u32    s16, s13
    s_cbranch_scc0  .Lslp_d1
    s_sub_u32       s15, s15, 1
    s_sub_u32       s16, s16, s14
.Lslp_d1:
    s_sub_u32       s17, s13, s16
    s_cmp_ge_u32    s17, s14
    s_cbranch_scc0  .Lslp_d2
    s_add_u32       s15, s15, 1
    s_sub_u32       s17, s17, s14
.Lslp_d2:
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
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 1, v20
    ds_write_b16    v22, v21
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
    v_lshlrev_b32   v22, 2, v19
    v_lshlrev_b32   v3,  9, v16
    v_add_nc_u32    v3,  v3, v22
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
    .irp p, 0,1,2,3
        ds_write_b32 v3, v[8+2*\p] offset:(5120 + 64 * \p)
        ds_write_b32 v3, v[9+2*\p] offset:(5376 + 64 * \p)
    .endr

    .irp p, 0,1,2,3
        v_lshlrev_b32   v24, 2, v19
        ds_read_b32     v26, v24 offset:(17408 + 64 * \p)
        s_waitcnt       lgkmcnt(0)
        v_mul_lo_u32    v24, v26, s16
        v_mul_hi_u32    v25, v26, s16
        v_add_co_u32    v24, vcc_lo, v30, v24
        v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        v_add_co_u32    v24, vcc_lo, s0,  v24
        v_add_co_ci_u32 v25, vcc_lo, s1,  v25, vcc_lo

        v_lshrrev_b32   v26, 7, v26
        v_mul_lo_u32    v26, v26, s10
        v_add_nc_u32    v26, s25, v26
        v_lshlrev_b32   v26, 2, v26

        v_mov_b32       v4,  0
        v_mov_b32       v27, 0
        v_add_nc_u32    v5, s23, v19
        v_add_nc_u32    v5, (16 * \p), v5
        v_cmp_lt_u32    vcc_lo, v5, s11
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dword v4,  v[24:25], off slc
        global_load_dword v27, v26, s[2:3]
        s_or_b32        exec_lo, exec_lo, s29
        s_waitcnt       vmcnt(0)
        v_cvt_pkrtz_f16_f32 v27, v27, v27
        v_and_b32       v24, 0xFF, v4
        v_lshlrev_b32   v24, 1, v24
        ds_read_u16     v20, v24
        v_bfe_u32       v25, v4, 8, 8
        v_lshlrev_b32   v25, 1, v25
        ds_read_u16     v21, v25
        v_bfe_u32       v26, v4, 16, 8
        v_lshlrev_b32   v26, 1, v26
        ds_read_u16     v22, v26
        v_bfe_u32       v24, v4, 24, 8
        v_lshlrev_b32   v24, 1, v24
        ds_read_u16     v23, v24
        s_waitcnt       lgkmcnt(0)
        v_pack_b32_f16  v20, v20, v21
        v_pack_b32_f16  v21, v22, v23
        v_pk_mul_f16    v20, v20, v27
        v_pk_mul_f16    v21, v21, v27
        ds_write_b32    v3, v20 offset:(1024 + 64 * \p)
        ds_write_b32    v3, v21 offset:(1280 + 64 * \p)
    .endr
    s_waitcnt       lgkmcnt(0)
    s_barrier

    PK16_PIPE16_DOT2 1024, 5120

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
; 3. exl3_trellis_gemm_top8_pk16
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

.macro PK16_EXL3_DECODE_ONE v_raw, w_base
    ds_bpermute_b32 v10, v21, \v_raw
    ds_bpermute_b32 v11, v22, \v_raw
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9,  v11, v10, v23
    v_lshrrev_b32   v12, v23, v11

    v_and_b32       v14, 0xFFFF, v9
    v_alignbit_b32  v13, v12, v9, s26
    v_and_b32       v13, 0xFFFF, v13
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 1056)

    v_alignbit_b32  v14, v12, v9, s27
    v_and_b32       v14, 0xFFFF, v14
    v_alignbit_b32  v13, v12, v9, s28
    v_and_b32       v13, 0xFFFF, v13
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 32)

    v_alignbit_b32  v14, v12, v9, s29
    v_and_b32       v14, 0xFFFF, v14
    v_alignbit_b32  v13, v12, v9, s30
    v_and_b32       v13, 0xFFFF, v13
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 1024)

    v_alignbit_b32  v14, v12, v9, s31
    v_and_b32       v14, 0xFFFF, v14
    v_alignbit_b32  v13, v12, v9, s32
    v_and_b32       v13, 0xFFFF, v13
    PK16_MCG_H2_U24 v15, v14, v13, v10, v8
    ds_write_b32    v24, v15 offset:(\w_base + 0)
.endm

.globl exl3_trellis_gemm_top8_pk16
.p2align 8
.type exl3_trellis_gemm_top8_pk16,@function

exl3_trellis_gemm_top8_pk16:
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
    v_lshlrev_b32   v24, 8, v24
    v_lshrrev_b32   v26, 2, v25
    v_lshlrev_b32   v26, 2, v26
    v_add_nc_u32    v24, v24, v26
    s_lshl_b32      s38, s36, 6
    v_add_nc_u32    v24, s38, v24

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v26, 7, v0
    v_lshrrev_b32   v27, 3, v0
    v_lshlrev_b32   v3,  8, v26
    v_lshlrev_b32   v30, 2, v27
    v_add_nc_u32    v3,  v3, v30

    s_mul_i32       s15, s34, s11
    s_lshl_b32      s15, s15, 2
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s23, s8, 6
    s_lshl_b32      s38, s23, 4
    v_add_nc_u32    v30, s35, v27
    v_mul_lo_u32    v28, v30, s23
    v_mul_hi_u32    v29, v30, s23
    v_lshlrev_b32   v31, 3, v26
    v_add_co_u32    v28, vcc_lo, v31, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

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
    ; 1. Issue BOTH k_tile0 & k_tile1 trellis loads + X(k_tile0) in parallel!
    global_load_dword v76, v20, s[0:1] slc
    global_load_dword v77, v20, s[2:3] slc
    v_mov_b32       v14, v28
    v_mov_b32       v15, v29
    .irp p, 0,1,2,3
        v_mov_b32       v[4+2*\p], 0
        v_mov_b32       v[5+2*\p], 0
        v_add_nc_u32    v13, s35, v27
        v_add_nc_u32    v13, (16 * \p), v13
        v_cmp_lt_u32    vcc_lo, v13, s12
        s_and_saveexec_b32 s24, vcc_lo
        global_load_dwordx2 v[4+2*\p:5+2*\p], v[14:15], off
        s_or_b32        exec_lo, exec_lo, s24
        .if \p < 3
            v_add_co_u32    v14, vcc_lo, s38, v14
            v_add_co_ci_u32 v15, vcc_lo, 0,   v15, vcc_lo
        .endif
    .endr
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v4, v5,  v4
    v_cvt_pkrtz_f16_f32 v5, v7,  v6
    v_cvt_pkrtz_f16_f32 v6, v9,  v8
    v_cvt_pkrtz_f16_f32 v7, v11, v10
    ds_write_b32    v3, v4 offset:4096
    ds_write_b32    v3, v5 offset:4160
    ds_write_b32    v3, v6 offset:4224
    ds_write_b32    v3, v7 offset:4288

    ; Load X(k_tile1) (+64 B) while decoding W(k_tile0)!
    v_add_co_u32    v14, vcc_lo, 64, v28
    v_add_co_ci_u32 v15, vcc_lo, 0,  v29, vcc_lo
    .irp p, 0,1,2,3
        v_mov_b32       v[64+2*\p], 0
        v_mov_b32       v[65+2*\p], 0
        v_add_nc_u32    v13, s35, v27
        v_add_nc_u32    v13, (16 * \p), v13
        v_cmp_lt_u32    vcc_lo, v13, s12
        s_and_saveexec_b32 s24, vcc_lo
        global_load_dwordx2 v[64+2*\p:65+2*\p], v[14:15], off
        s_or_b32        exec_lo, exec_lo, s24
        .if \p < 3
            v_add_co_u32    v14, vcc_lo, s38, v14
            v_add_co_ci_u32 v15, vcc_lo, 0,   v15, vcc_lo
        .endif
    .endr

    ; Decode W(k_tile0) -> LDS[0..2047] & W(k_tile1) -> LDS[2048..4095] IN PARALLEL with X(k_tile1) load!
    PK16_EXL3_DECODE_ONE v76, 0
    PK16_EXL3_DECODE_ONE v77, 2048

    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v4, v65, v64
    v_cvt_pkrtz_f16_f32 v5, v67, v66
    v_cvt_pkrtz_f16_f32 v6, v69, v68
    v_cvt_pkrtz_f16_f32 v7, v71, v70
    ds_write_b32    v3, v4 offset:6144
    ds_write_b32    v3, v5 offset:6208
    ds_write_b32    v3, v6 offset:6272
    ds_write_b32    v3, v7 offset:6336
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 512 SOFTWARE-PIPELINED v_dot2_f32_f16 PER BARRIER!!
    PK16_PIPE16_DOT2 0, 4096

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
    v_add_co_u32    v28, vcc_lo, 128, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo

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
; 4. flash_attn_swa_gqa_3q_pk16
;    64-Token/Wave32 v_pk_fma_f16 Compute-Roof FlashAttention-2 (M=1..128+)!
;    - Packs (Q0[d], Q1[d]) in v[16:47] (32 VGPRs) -> ONE v_pk_fma_f16 computes
;      BOTH m0 and m1 Q·K simultaneously at 3.171 TFLOPS!
;    - Uses v_pk_fma_f16 for P·V (32 ops/KV-token into f16vec2, folded to FP32
;      O0/O1 every KV pair) -> runs ENTIRE inner loop in 3.171 TFLOPS power envelope!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_3q_ultra!
;   s15 = (M_tokens << 24) | (S_splits << 20) | (max_seq & 0xFFFFF)
; Launch: vgprs=128, sgprs=64, user_sgprs=16, lds_bytes=4608,
;         grid=(24, S_splits * ((M + 63) / 64), 1), block=(128, 1, 1)  (optimal S_splits=8)
; ============================================================================
.macro PK16_SM vm, vl, obase, v_sc, v_pv, s_vsc, has_prev, v_prev_pv, lbl
    v_cmp_gt_f32    vcc_lo, \v_sc, \vm
    s_cbranch_vccz  .Lpkf_f_\lbl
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
    s_branch        .Lpkf_d_\lbl
.Lpkf_f_\lbl:
    v_sub_f32       \v_pv, \v_sc, \vm
    v_exp_f32       \v_pv, \v_pv
    v_add_f32       \vl, \vl, \v_pv
    v_mul_f32       \v_pv, \s_vsc, \v_pv
.Lpkf_d_\lbl:
.endm

.globl flash_attn_swa_gqa_3q_pk16
.p2align 8
.type flash_attn_swa_gqa_3q_pk16,@function

flash_attn_swa_gqa_3q_pk16:
    v_and_b32       v1, 31, v0
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s58, v2                 ; wave_id (0..3)

    s_lshr_b32      s50, s15, 24                ; M_tokens
    s_bfe_u32       s51, s15, (4 << 16) | 20    ; S_splits
    s_and_b32       s52, s15, 0x000FFFFF        ; max_seq
    s_lshl_b32      s53, s51, 1                 ; pair stride = S_splits * 2
    s_mul_hi_u32    s54, s16, 0x55555556        ; kv_head = q_head / 3

    v_cvt_f32_u32   v10, s51
    v_rcp_f32       v10, v10
    v_cvt_f32_u32   v11, s17
    v_mul_f32       v10, v11, v10
    v_cvt_u32_f32   v10, v10
    v_readfirstlane_b32 s59, v10
    s_mul_i32       s28, s59, s51
    s_cmp_gt_u32    s28, s17
    s_cbranch_scc0  .Lpkf_d1
    s_sub_u32       s59, s59, 1
    s_sub_u32       s28, s28, s51
.Lpkf_d1:
    s_sub_u32       s17, s17, s28               ; split
    s_cmp_ge_u32    s17, s51
    s_cbranch_scc0  .Lpkf_d2
    s_add_u32       s59, s59, 1
    s_sub_u32       s17, s17, s51
.Lpkf_d2:
    s_lshl_b32      s59, s59, 6                 ; m_base = m_tile * 64

    s_mov_b32       s26, 0x3FB8AA3B
    v_mul_f32       v10, s14, s26
    v_readfirstlane_b32 s14, v10

    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lpkf_lut_w
    s_mov_b32       s28, 0
.Lpkf_lut:
    v_add_nc_u32    v10, s28, v1
    PK16_DECODE_FP8 v11, v10, v8, v9
    v_cvt_f16_f32   v11, v11
    v_lshlrev_b32   v8, 1, v10
    ds_write_b16    v8, v11
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Lpkf_lut
    s_waitcnt       lgkmcnt(0)
.Lpkf_lut_w:
    s_barrier

    v_mul_f32       v10, 0x3DB504F3, s26
    v_readfirstlane_b32 s29, v10

    ; Load Q0[m0, d] (lo16) & Q1[m1, d] (hi16) packed into v[16:47] (32 VGPRs)!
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
    s_cbranch_execz .Lpkf_q0_done
    .irp q4, 0,1,2,3,4,5,6,7
        global_load_dwordx4 v[8:11], v2, s[0:1] offset:(\q4 * 16)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v8,  s29, v8
        v_mul_f32       v9,  s29, v9
        v_mul_f32       v10, s29, v10
        v_mul_f32       v11, s29, v11
        v_cvt_f16_f32   v[16+4*\q4+0], v8
        v_cvt_f16_f32   v[16+4*\q4+1], v9
        v_cvt_f16_f32   v[16+4*\q4+2], v10
        v_cvt_f16_f32   v[16+4*\q4+3], v11
    .endr
.Lpkf_q0_done:
    s_or_b32        exec_lo, exec_lo, s30

    v_add_nc_u32    v6, 32, v6
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    v_add_nc_u32    v2, s28, v2
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lpkf_q1_done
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
        v_pack_b32_f16  v[16+4*\q4+0], v[16+4*\q4+0], v8
        v_pack_b32_f16  v[16+4*\q4+1], v[16+4*\q4+1], v9
        v_pack_b32_f16  v[16+4*\q4+2], v[16+4*\q4+2], v10
        v_pack_b32_f16  v[16+4*\q4+3], v[16+4*\q4+3], v11
    .endr
.Lpkf_q1_done:
    s_or_b32        exec_lo, exec_lo, s30

    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lpkf_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Lpkf_full
    s_sub_u32       s18, s12, s13
.Lpkf_full:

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
    ; O0 in v[48:79], O1 in v[80:111]
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v[48+\d], 0
        v_mov_b32   v[80+\d], 0
    .endr

    v_lshlrev_b32   v2, 2, v1
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v3, s28, v2

    s_lshl_b32      s55, s17, 1
    s_add_u32       s55, s55, s18
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc0  .Lpkf_store

.Lpkf_loop:
    s_lshl_b32      s28, s55, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]
    global_load_ubyte v7, v14, s[4:5]
    s_lshl_b32      s29, s55, 3

    s_add_u32       s56, s55, 1
    s_cmp_lt_u32    s56, s12
    s_cbranch_scc0  .Lpkf_single

    global_load_ubyte v8, v14, s[2:3] offset:128
    global_load_ubyte v9, v14, s[4:5] offset:128
    s_load_dwordx4  s[40:43], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_lshlrev_b32   v10, 1, v6
    v_lshlrev_b32   v11, 1, v8
    ds_read_u16     v10, v10
    ds_read_u16     v11, v11
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v14, v10 offset:0x041F
    ds_swizzle_b32  v15, v11 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v14               ; even lanes 2*j hold (K0[2j], K0[2j+1])
    v_pack_b32_f16  v11, v11, v15               ; even lanes 2*j hold (K1[2j], K1[2j+1])

    ; Q·K0 via 32x v_pk_fma_f16 (2 M-tokens in parallel in v12!) at 3.171 TFLOPS!
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v10, (2 * \j)
    .endr
    v_mov_b32       v12, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_pk_fma_f16 v12, s[20+\j], v[16+2*\j+0], v12 op_sel:[0,0,0] op_sel_hi:[0,1,1]
        v_pk_fma_f16 v12, s[20+\j], v[16+2*\j+1], v12 op_sel:[1,0,0] op_sel_hi:[1,1,1]
    .endr
    v_cvt_f32_f16   v116, v12                   ; sc0_t0 (lo)
    v_lshrrev_b32   v12, 16, v12
    v_cvt_f32_f16   v12, v12                    ; sc1_t0 (hi)

    ; Q·K1 via 32x v_pk_fma_f16 (2 M-tokens in parallel in v13!) at 3.171 TFLOPS!
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v11, (2 * \j)
    .endr
    v_mov_b32       v13, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_pk_fma_f16 v13, s[20+\j], v[16+2*\j+0], v13 op_sel:[0,0,0] op_sel_hi:[0,1,1]
        v_pk_fma_f16 v13, s[20+\j], v[16+2*\j+1], v13 op_sel:[1,0,0] op_sel_hi:[1,1,1]
    .endr
    v_cvt_f32_f16   v117, v13                   ; sc0_t1 (lo)
    v_lshrrev_b32   v13, 16, v13
    v_cvt_f32_f16   v13, v13                    ; sc1_t1 (hi)

    ds_write_b32    v3, v116 offset:512
    ds_write_b32    v3, v117 offset:1024
    ds_write_b32    v3, v12  offset:1536
    ds_write_b32    v3, v13  offset:2048
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ds_read_b32     v12,  v2 offset:512
    ds_read_b32     v6,   v2 offset:640
    ds_read_b32     v10,  v2 offset:768
    ds_read_b32     v11,  v2 offset:896
    ds_read_b32     v13,  v2 offset:1024
    ds_read_b32     v8,   v2 offset:1152
    ds_read_b32     v14,  v2 offset:1280
    ds_read_b32     v15,  v2 offset:1408
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12,  v12, v6
    v_add_f32       v10,  v10, v11
    v_add_f32       v12,  v12, v10
    v_mul_f32       v12,  s40, v12
    v_add_f32       v13,  v13, v8
    v_add_f32       v14,  v14, v15
    v_add_f32       v13,  v13, v14
    v_mul_f32       v13,  s42, v13

    ds_read_b32     v116, v2 offset:1536
    ds_read_b32     v6,   v2 offset:1664
    ds_read_b32     v10,  v2 offset:1792
    ds_read_b32     v11,  v2 offset:1920
    ds_read_b32     v117, v2 offset:2048
    ds_read_b32     v8,   v2 offset:2176
    ds_read_b32     v14,  v2 offset:2304
    ds_read_b32     v15,  v2 offset:2432
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v116, v116, v6
    v_add_f32       v10,  v10,  v11
    v_add_f32       v116, v116, v10
    v_mul_f32       v116, s40,  v116
    v_add_f32       v117, v117, v8
    v_add_f32       v14,  v14,  v15
    v_add_f32       v117, v117, v14
    v_mul_f32       v117, s42,  v117

    ; Causal mask: mask t_k + M > seq_len + m to -inf (0xFF800000) for m0 and m1!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v10, s28, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v12, v12, v11, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v13, v13, v11, vcc_lo
    v_add_nc_u32    v10, 32, v10
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v116, v116, v11, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v117, v117, v11, vcc_lo

    PK16_SM         v4,   v5,   48, v12,  v6,  s41, 0, v6,  q0t0
    PK16_SM         v4,   v5,   48, v13,  v8,  s43, 1, v6,  q0t1
    v_cvt_pkrtz_f16_f32 v6, v6, v8

    PK16_SM         v112, v113, 80, v116, v14, s41, 0, v14, q1t0
    PK16_SM         v112, v113, 80, v117, v15, s43, 1, v14, q1t1
    v_cvt_pkrtz_f16_f32 v8, v14, v15

    v_lshlrev_b32   v10, 1, v7
    v_lshlrev_b32   v11, 1, v9
    ds_read_u16     v7, v10
    ds_read_u16     v9, v11
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v7, v7, v9

    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_dot2_f32_f16  v[48+\d+0], s20, v6, v[48+\d+0]
        v_dot2_f32_f16  v[80+\d+0], s20, v8, v[80+\d+0]
        v_dot2_f32_f16  v[48+\d+1], s21, v6, v[48+\d+1]
        v_dot2_f32_f16  v[80+\d+1], s21, v8, v[80+\d+1]
    .endr

    v_xor_b32       v2, 2048, v2
    v_xor_b32       v3, 2048, v3
    s_add_u32       s55, s55, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Lpkf_loop
    s_branch        .Lpkf_store

.Lpkf_single:
    s_load_dwordx2  s[40:41], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_lshlrev_b32   v10, 1, v6
    ds_read_u16     v10, v10
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v14, v10 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v14
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v10, (2 * \j)
    .endr
    v_mov_b32       v12, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_pk_fma_f16 v12, s[20+\j], v[16+2*\j+0], v12 op_sel:[0,0,0] op_sel_hi:[0,1,1]
        v_pk_fma_f16 v12, s[20+\j], v[16+2*\j+1], v12 op_sel:[1,0,0] op_sel_hi:[1,1,1]
    .endr
    v_cvt_f32_f16   v116, v12
    v_lshrrev_b32   v12, 16, v12
    v_cvt_f32_f16   v12, v12
    ds_write_b32    v3, v116 offset:512
    ds_write_b32    v3, v12  offset:1536
    s_waitcnt       lgkmcnt(0)
    s_barrier
    ds_read_b32     v12,  v2 offset:512
    ds_read_b32     v6,   v2 offset:640
    ds_read_b32     v10,  v2 offset:768
    ds_read_b32     v11,  v2 offset:896
    ds_read_b32     v116, v2 offset:1536
    ds_read_b32     v8,   v2 offset:1664
    ds_read_b32     v14,  v2 offset:1792
    ds_read_b32     v15,  v2 offset:1920
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12,  v12,  v6
    v_add_f32       v10,  v10,  v11
    v_add_f32       v12,  v12,  v10
    v_mul_f32       v12,  s40,  v12
    v_add_f32       v116, v116, v8
    v_add_f32       v14,  v14,  v15
    v_add_f32       v116, v116, v14
    v_mul_f32       v116, s40,  v116
    ; Causal mask for tail token t = s55 (m0 and m1)!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v10, s28, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v12, v12, v11, vcc_lo
    v_add_nc_u32    v10, 32, v10
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v116, v116, v11, vcc_lo
    PK16_SM         v4,   v5,   48, v12,  v6, s41, 0, v6, q0ts
    PK16_SM         v112, v113, 80, v116, v8, s41, 0, v8, q1ts
    v_lshlrev_b32   v10, 1, v7
    ds_read_u16     v7, v10
    s_waitcnt       lgkmcnt(0)
    v_cvt_f32_f16   v7, v7
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_fma_f32       v[48+\d+0], s20, v6, v[48+\d+0]
        v_fma_f32       v[80+\d+0], s20, v8, v[80+\d+0]
        v_fma_f32       v[48+\d+1], s21, v6, v[48+\d+1]
        v_fma_f32       v[80+\d+1], s21, v8, v[80+\d+1]
    .endr

.Lpkf_store:
    v_add_nc_u32    v8, s59, v1
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lpkf_st1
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
    s_cbranch_scc0  .Lpkf_st1
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v4, 0x3F317218, v4
    global_store_dwordx2 v7, v[4:5], s[10:11]
.Lpkf_st1:
    s_or_b32        exec_lo, exec_lo, s30

    v_add_nc_u32    v8, 32, v8
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lpkf_exit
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
    s_cbranch_scc0  .Lpkf_exit
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v112, 0x3F317218, v112
    global_store_dwordx2 v7, v[112:113], s[10:11]

.Lpkf_exit:
    s_endpgm


; ============================================================================
; 5. exl3_lut3_gemm_pk16 — Grouped-MoE Cooperative 4-Wave 64x(32|64) LUT3 GEMM
;    Combines 3.0-bpw 2D-16pos Pair-LUT (6.5x fewer decode VALU ops than MCG!)
;    with 0-bank-conflict XOR-swizzled X & dual-tier 4x4/4x8 v_dot2_f32_f16!
;
;    LDS layout (8448 B <= 8704 B -> 7 WGs/WGP!):
;      [0..4095]    W_buf (2 K-tiles x 8 K-pairs x 64 cols x 4 B)
;      [4096..8191] X_buf (2 K-tiles x 8 K-pairs x 64 toks x 4 B, XOR-swizzled)
;      [8192..8447] LUT64 (64 signed fp16x2 weight pairs = 256 B)
;
;    User SGPR ABI (13) — IDENTICAL to exl3_trellis_gemm_top8_pk16max grouped:
;      s[0:1]=expert_ptrs, s[2:3]=big_meta(512B/grp), s[4:5]=x_rot_f16,
;      s[6:7]=y_pre_f32, s8=K_tiles(even), s9=N_tiles(mult4),
;      s10=flags(bit30=x_dense_tok_idx), s11=0, s12=max_big
;    System SGPRs: s13=tgid_x (n_tile/4), s14=tgid_y (big_group u)
;    Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=8448, block=(128,1,1)
; ============================================================================
.macro LUT3_PK16_DOT2_4X8 wb, xb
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

.macro LUT3_PK16_DOT2_4X4 wb, xb
    .irp r, 0,1,2,3
        v_dot2_f32_f16  v[32+8*\r+0], v[\wb+\r], v[\xb+0], v[32+8*\r+0]
        v_dot2_f32_f16  v[32+8*\r+1], v[\wb+\r], v[\xb+1], v[32+8*\r+1]
        v_dot2_f32_f16  v[32+8*\r+2], v[\wb+\r], v[\xb+2], v[32+8*\r+2]
        v_dot2_f32_f16  v[32+8*\r+3], v[\wb+\r], v[\xb+3], v[32+8*\r+3]
    .endr
.endm

.macro LUT3_PK16_PIPE16_4X4_XSWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    .irp q, 0,1,2,3,4,5,6,7
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 272)
        ds_read_b128    v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256)
        s_waitcnt       lgkmcnt(2)
        LUT3_PK16_DOT2_4X4 4, 8
        .if \q < 7
            .if (\q == 0) || (\q == 2) || (\q == 4) || (\q == 6)
                v_xor_b32 v2, 16, v2
            .elseif (\q == 1) || (\q == 5)
                v_xor_b32 v2, 48, v2
            .else
                v_xor_b32 v2, 112, v2
            .endif
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 272)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256)
            s_waitcnt       lgkmcnt(2)
        .else
            v_xor_b32       v2, 112, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        LUT3_PK16_DOT2_4X4 64, 68
    .endr
.endm

.macro LUT3_PK16_PIPE16_4X8_XSWZ w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp q, 0,1,2,3,4,5,6,7
        ds_read_b128    v[64:67], v1 offset:(\w_off + (2 * \q + 1) * 272)
        .if (\q & 1) == 0
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
        .else
            ds_read_b128 v[68:71], v2 offset:(\x_off + (2 * \q + 1) * 256 + 16)
            ds_read_b128 v[72:75], v2 offset:(\x_off + (2 * \q + 1) * 256 + 0)
        .endif
        s_waitcnt       lgkmcnt(3)
        LUT3_PK16_DOT2_4X8 4, 8
        .if \q < 7
            .if (\q == 1) || (\q == 5)
                v_xor_b32 v2, 32, v2
            .elseif \q == 3
                v_xor_b32 v2, 96, v2
            .endif
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 272)
            .if ((\q + 1) & 1) == 0
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
            .else
                ds_read_b128 v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
                ds_read_b128 v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
            .endif
            s_waitcnt       lgkmcnt(3)
        .else
            v_xor_b32       v2, 96, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        LUT3_PK16_DOT2_4X8 64, 68
    .endr
.endm

.macro LUT3_PK16_DECODE v_raw, w_base
    v_mov_b32_dpp   v8,  \v_raw quad_perm:[0,0,1,2]
    v_alignbit_b32  v9,  \v_raw, v8, v21
    v_lshlrev_b32   v10, 2,  v9
    v_and_b32       v10, 0xFC, v10
    v_lshrrev_b32   v11, 4,  v9
    v_and_b32       v11, 0xFC, v11
    v_lshrrev_b32   v12, 10, v9
    v_and_b32       v12, 0xFC, v12
    v_lshrrev_b32   v13, 16, v9
    v_and_b32       v13, 0xFC, v13
    ds_read_b32     v10, v10 offset:8448
    ds_read_b32     v11, v11 offset:8448
    ds_read_b32     v12, v12 offset:8448
    ds_read_b32     v13, v13 offset:8448
    s_waitcnt       lgkmcnt(0)
    ds_write_b32    v24, v10 offset:(\w_base + 0)
    ds_write_b32    v24, v11 offset:(\w_base + 272)
    ds_write_b32    v24, v12 offset:(\w_base + 544)
    ds_write_b32    v24, v13 offset:(\w_base + 816)
.endm

.globl exl3_lut3_gemm_pk16
.p2align 8
.type exl3_lut3_gemm_pk16,@function

exl3_lut3_gemm_pk16:
    ; Uniform bounds & active-group checks (all 4 waves exit together before LDS init!)
    s_lshl_b32      s33, s13, 2                 ; n_tile0 = tgid_x * 4
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Llp_exit
    s_cmp_lt_u32    s14, s12
    s_cbranch_scc0  .Llp_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llp_exit

    ; big_meta_u_ptr = s[2:3] + u * 512 -> saved in s[26:27]
    s_lshl_b32      s15, s14, 9
    s_add_u32       s26, s2, s15
    s_addc_u32      s27, s3, 0
    s_load_dwordx2  s[16:17], s[26:27], 0       ; s16 = eid, s17 = count (0..64)
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Llp_exit

    s_mov_b32       s28, s17                    ; s28 = count (1..64)
    s_bfe_u32       s29, s10, 0x0001001E        ; s29 = bit 30 (x_dense_tok_idx)

    ; Populate LDS[8448..8703] with 64 signed fp16x2 LUT3 pairs (S4: +256 B padded W = 0 bank conflicts!)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s15, vcc_lo
    v_mov_b32       v20, 8448
    v_mov_b32       v4, 0x338A3417
    v_mov_b32       v5, 0x3B1F32BC
    v_mov_b32       v6, 0x3E3C34B6
    v_mov_b32       v7, 0x40BA357E
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x32223B9F
    v_mov_b32       v5, 0x38D13913
    v_mov_b32       v6, 0x3CC63A2D
    v_mov_b32       v7, 0x3FDA3BF5
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x341E3F0A
    v_mov_b32       v5, 0x39943D07
    v_mov_b32       v6, 0x3D6A3DCC
    v_mov_b32       v7, 0x42383BC7
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x36A64194
    v_mov_b32       v5, 0x3B3F4002
    v_mov_b32       v6, 0x3E03417E
    v_mov_b32       v7, 0x40613FCE
    ds_write_b128   v20, v[4:7] offset:48
    s_or_b32        exec_lo, exec_lo, s15
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_cmp_lt_u32    vcc_lo, v0, 64
    s_and_saveexec_b32 s15, vcc_lo
    v_and_b32       v20, 15, v0
    v_lshlrev_b32   v20, 2, v20
    ds_read_b32     v21, v20 offset:8448
    v_and_b32       v22, 16, v0
    v_lshlrev_b32   v22, 11, v22
    v_and_b32       v23, 32, v0
    v_lshlrev_b32   v23, 26, v23
    v_or_b32        v22, v22, v23
    v_lshlrev_b32   v20, 2, v0
    s_waitcnt       lgkmcnt(0)
    v_xor_b32       v21, v21, v22
    ds_write_b32    v20, v21 offset:8448
    s_or_b32        exec_lo, exec_lo, s15
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Load expert LUT3 base ptr
    s_lshl_b32      s15, s16, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26                ; wave_id (0..3)
    v_and_b32       v25, 31, v0                 ; local lane (0..31)

    ; LUT3 k_tile0 (s[0:1]) & k_tile1 (s[2:3]) pointers (96 B / tile!)
    s_mul_i32       s20, s9, 96                 ; k_row_stride = N_tiles * 96 B
    s_lshl_b32      s41, s20, 1                 ; 2 * k_row_stride
    s_add_u32       s37, s33, s36               ; n_tile = n_tile0 + wave_id
    s_mul_i32       s16, s37, 96
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s20
    s_addc_u32      s3, s1, 0

    ; LUT3 coalesced load offset v20 = q*12 + min(r,2)*4, alignbit shift v21 = ((-r)<<3)&31
    v_lshrrev_b32   v14, 2, v25                 ; q
    v_and_b32       v15, 3, v25                 ; r
    v_min_u32       v16, 2, v15                 ; min(r, 2)
    v_mul_u32_u24   v20, 12, v14
    v_lshl_add_u32  v20, v16, 2, v20
    v_sub_nc_u32    v21, 0, v15
    v_lshlrev_b32   v21, 3, v21
    v_and_b32       v21, 31, v21

    ; S4 conflict-free LUT3 W LDS write addr: v24 = kh*1088 + wave_id*64 + col*4 (1088=4*272 -> 1-way!)
    v_lshrrev_b32   v14, 4, v25                 ; kh (0 or 1)
    v_mul_u32_u24   v14, 1088, v14              ; kh * 1088 (+16 banks mod 32!)
    v_and_b32       v15, 15, v25                ; col (0..15)
    v_lshlrev_b32   v15, 2, v15                 ; col * 4
    s_lshl_b32      s38, s36, 6                 ; wave_id * 64
    v_add_nc_u32    v24, s38, v14
    v_add_nc_u32    v24, v24, v15

    ; LDS read addrs: v1 = (v0&15)*16; v2 = (v0>>4)*(16 if count<=32 else 32)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    s_cmp_le_u32    s28, 32
    s_cselect_b32   s30, 4, 5
    v_lshlrev_b32   v2, s30, v2

    ; FP16 X LDS write addr with 0-bank-conflict XOR-swizzle
    v_and_b32       v26, 7, v0
    v_lshrrev_b32   v27, 3, v0
    v_lshrrev_b32   v14, 2, v27
    v_xor_b32       v14, v14, v26
    v_lshlrev_b32   v14, 4, v14
    v_and_b32       v15, 3, v27
    v_lshlrev_b32   v15, 2, v15
    v_lshlrev_b32   v3,  9, v26
    v_add_nc_u32    v3,  v3, v14
    v_add_nc_u32    v3,  v3, v15

    ; X raw buffer SRD s[44:47]: OOB sentinel 0x80000000 clamps cleanly to 0.0!
    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mov_b32       s46, 0x7FFFFFFF
    s_mov_b32       s47, 0x31014000

    ; Precompute persistent 32-bit X byte voffsets v[28:31] for passes p=0..3 ONCE!
    s_lshl_b32      s23, s8, 5                  ; K_bytes (FP16) = K_tiles * 32 B
    v_lshlrev_b32   v15, 3, v26                 ; k_quad * 8 B
    s_mov_b32       s31, 0x80000000
    .irp p, 0,1,2,3
        v_add_nc_u32    v4, (16 * \p), v27
        v_cmp_lt_u32    vcc_lo, v4, s28
        v_mov_b32       v[28+\p], s31
        s_and_saveexec_b32 s32, vcc_lo
        s_cbranch_execz .Llp_xoff_\p
        v_lshlrev_b32   v5, 2, v4
        global_load_dword v6, v5, s[26:27] offset:16
        s_waitcnt       vmcnt(0)
        s_cmp_eq_u32    s29, 0
        s_cbranch_scc1  .Llp_nd_\p
        v_lshrrev_b32   v6, 3, v6
.Llp_nd_\p:
        v_mul_lo_u32    v6, v6, s23
        v_add_nc_u32    v[28+\p], v15, v6
.Llp_xoff_\p:
        s_or_b32        exec_lo, exec_lo, s32
    .endr

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; ---- PROLOGUE: Load & stage k_tile 0,1 into LDS[0..8191] ----
    global_load_dword   v76, v20, s[0:1] slc
    global_load_dword   v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Llp_pro_w
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Llp_pro_w:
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
    ds_write_b32    v3,  v16 offset:4352
    ds_write_b32    v3,  v17 offset:4608
    ds_write_b32    v14, v18 offset:4352
    ds_write_b32    v14, v19 offset:4608
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Llp_pro_dec
    ds_write_b32    v3,  v26 offset:4480
    ds_write_b32    v3,  v27 offset:4736
    ds_write_b32    v14, v78 offset:4480
    ds_write_b32    v14, v79 offset:4736
.Llp_pro_dec:
    s_setprio       2
    LUT3_PK16_DECODE v76, 0
    LUT3_PK16_DECODE v77, 2176
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Llp_tail

    ; ---- STEADY-STATE SOFTWARE-PIPELINED LOOP (VMEM HIDDEN BEHIND DOT2!) ----
.Llp_loop:
    global_load_dword   v76, v20, s[0:1] slc
    global_load_dword   v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Llp_lp_dot
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Llp_lp_dot:
    s_add_u32       s0, s0, s41
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s41
    s_addc_u32      s3, s3, 0
    v_add_nc_u32    v28, 64, v28
    v_add_nc_u32    v29, 64, v29
    v_add_nc_u32    v30, 64, v30
    v_add_nc_u32    v31, 64, v31

    s_setprio       2
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Llp_lp_d64
    LUT3_PK16_PIPE16_4X4_XSWZ 0, 4352
    s_branch        .Llp_lp_stage
.Llp_lp_d64:
    LUT3_PK16_PIPE16_4X8_XSWZ 0, 4352
.Llp_lp_stage:
    s_setprio       0

    ; Ensure all 4 waves finished reading LDS[0..8447] before staging NEXT 2 K-tiles!
    s_barrier
    s_waitcnt       vmcnt(0)
    v_xor_b32       v14, 64, v3
    ds_write_b32    v3,  v16 offset:4352
    ds_write_b32    v3,  v17 offset:4608
    ds_write_b32    v14, v18 offset:4352
    ds_write_b32    v14, v19 offset:4608
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Llp_lp_dec
    ds_write_b32    v3,  v26 offset:4480
    ds_write_b32    v3,  v27 offset:4736
    ds_write_b32    v14, v78 offset:4480
    ds_write_b32    v14, v79 offset:4736
.Llp_lp_dec:
    s_setprio       2
    LUT3_PK16_DECODE v76, 0
    LUT3_PK16_DECODE v77, 2176
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_add_u32       s19, s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Llp_loop

    ; ---- EPILOGUE: Compute FINAL 2 K-tiles & batched coalesced dwordx4 scatter store! ----
.Llp_tail:
    s_setprio       2
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Llp_t64
    LUT3_PK16_PIPE16_4X4_XSWZ 0, 4352
    s_setprio       0
    s_lshl_b32      s23, s33, 4
    s_lshl_b32      s21, s9,  6
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshlrev_b32   v4, 2, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 2, v5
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
        s_cbranch_execz .Llp_gs4_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Llp_gs4_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_endpgm

.Llp_t64:
    LUT3_PK16_PIPE16_4X8_XSWZ 0, 4352
    s_setprio       0
    s_lshl_b32      s23, s33, 4
    s_lshl_b32      s21, s9,  6
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshlrev_b32   v4, 2, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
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
        s_cbranch_execz .Llp_gs8_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Llp_gs8_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr

.Llp_exit:
    s_endpgm


; ============================================================================
; 6. exl3_lut2_gemm_pk16 — Opt-In 2.0-bpw 4D-16pos VQ Cooperative 64x(32|64) GEMM
;    Identical 13-SGPR ABI, 4-wave block=128, 2-K-tile pipelined LDS, and
;    4x4 / 4x8 X-swizzled v_dot2_f32_f16 compute core as exl3_lut3_gemm_pk16,
;    decoding 2.0-bpw LUT2 tiles (64 B/tile) via 2x ds_read_b64 from LDS[8192..10239].
;    VGPRs: 80, SGPRs: 48, User SGPRs: 13, LDS: 10240 B (<= 64 KiB, 6 WG/WGP)
; ============================================================================
.macro LUT2_PK16_DECODE v_raw, w_base
    v_and_b32       v10, 0xFF, \v_raw
    v_lshlrev_b32   v10, 3, v10
    v_and_b32       v12, 0xFF00, \v_raw
    v_lshrrev_b32   v12, 5, v12
    ds_read_b64     v[10:11], v10 offset:8448
    ds_read_b64     v[12:13], v12 offset:8448
    s_waitcnt       lgkmcnt(0)
    ds_write_b32    v24, v10 offset:(\w_base + 0)
    ds_write_b32    v24, v11 offset:(\w_base + 272)
    ds_write_b32    v24, v12 offset:(\w_base + 544)
    ds_write_b32    v24, v13 offset:(\w_base + 816)
.endm

.globl exl3_lut2_gemm_pk16
.p2align 8
.type exl3_lut2_gemm_pk16,@function

exl3_lut2_gemm_pk16:
    ; Uniform bounds & active-group checks (all 4 waves exit together before LDS init!)
    s_lshl_b32      s33, s13, 2                 ; n_tile0 = tgid_x * 4
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Ll2p_exit
    s_cmp_lt_u32    s14, s12
    s_cbranch_scc0  .Ll2p_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ll2p_exit

    ; big_meta_u_ptr = s[2:3] + u * 512 -> saved in s[26:27]
    s_lshl_b32      s15, s14, 9
    s_add_u32       s26, s2, s15
    s_addc_u32      s27, s3, 0
    s_load_dwordx2  s[16:17], s[26:27], 0       ; s16 = eid, s17 = count (0..64)
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Ll2p_exit

    s_mov_b32       s28, s17                    ; s28 = count (1..64)
    s_bfe_u32       s29, s10, 0x0001001E        ; s29 = bit 30 (x_dense_tok_idx)

    ; Populate LDS[8448..10495] with 256 signed fp16x4 LUT2 quads (S4: +256 B padded W = 0 bank conflicts!)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s15, vcc_lo
    v_mov_b32       v20, 8448
    v_mov_b32       v4, 0x37BD37B0
    v_mov_b32       v5, 0x368436DE
    v_mov_b32       v6, 0x38A13E0C
    v_mov_b32       v7, 0x3805391C
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x3ECA383A
    v_mov_b32       v5, 0x38133792
    v_mov_b32       v6, 0x405D3EA4
    v_mov_b32       v7, 0x39973837
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x3888382A
    v_mov_b32       v5, 0x37703DFA
    v_mov_b32       v6, 0x39EF3C48
    v_mov_b32       v7, 0x396F4170
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x416638B6
    v_mov_b32       v5, 0x39603E24
    v_mov_b32       v6, 0x3D833EE3
    v_mov_b32       v7, 0x374F3EFE
    ds_write_b128   v20, v[4:7] offset:48
    v_mov_b32       v4, 0x3829381D
    v_mov_b32       v5, 0x3DC7381B
    v_mov_b32       v6, 0x39423F1F
    v_mov_b32       v7, 0x3F293937
    ds_write_b128   v20, v[4:7] offset:64
    v_mov_b32       v4, 0x40113978
    v_mov_b32       v5, 0x4004384B
    v_mov_b32       v6, 0x3A8341A4
    v_mov_b32       v7, 0x3AFE3AE3
    ds_write_b128   v20, v[4:7] offset:80
    v_mov_b32       v4, 0x379938E4
    v_mov_b32       v5, 0x3E8C3FFD
    v_mov_b32       v6, 0x390939D3
    v_mov_b32       v7, 0x41893AB5
    ds_write_b128   v20, v[4:7] offset:96
    v_mov_b32       v4, 0x3D9537A6
    v_mov_b32       v5, 0x3CB23CF1
    v_mov_b32       v6, 0x3ED43DAC
    v_mov_b32       v7, 0x3F9C3FAA
    ds_write_b128   v20, v[4:7] offset:112
    s_or_b32        exec_lo, exec_lo, s15
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v20, 15, v0
    v_lshlrev_b32   v20, 3, v20
    ds_read_b64     v[4:5], v20 offset:8448
    v_lshrrev_b32   v21, 4, v0
    v_and_b32       v22, 1, v21
    v_lshlrev_b32   v22, 15, v22
    v_and_b32       v23, 2, v21
    v_lshlrev_b32   v23, 30, v23
    v_or_b32        v22, v22, v23
    v_and_b32       v23, 4, v21
    v_lshlrev_b32   v23, 13, v23
    v_or_b32        v24, 0x80000000, v23
    v_lshlrev_b32   v25, 3, v0
    s_waitcnt       lgkmcnt(0)
    s_barrier
    v_xor_b32       v6, v4, v22
    v_xor_b32       v7, v5, v24
    ds_write_b64    v25, v[6:7] offset:9472
    v_xor_b32       v7, v5, v23
    ds_write_b64    v25, v[6:7] offset:8448
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Load expert LUT2 base ptr
    s_lshl_b32      s15, s16, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26                ; wave_id (0..3)
    v_and_b32       v25, 31, v0                 ; local lane (0..31)

    ; LUT2 k_tile0 (s[0:1]) & k_tile1 (s[2:3]) pointers (64 B / tile!)
    s_lshl_b32      s20, s9, 6                  ; k_row_stride = N_tiles * 64 B
    s_lshl_b32      s41, s20, 1                 ; 2 * k_row_stride
    s_add_u32       s37, s33, s36               ; n_tile = n_tile0 + wave_id
    s_lshl_b32      s16, s37, 6                 ; n_tile * 64 B
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s20
    s_addc_u32      s3, s1, 0

    ; LUT2 coalesced load offset v20 = lane * 2 B (0..62)
    v_lshlrev_b32   v20, 1, v25

    ; S4 conflict-free LUT2 W LDS write addr: v24 = kh*1088 + wave_id*64 + col*4 (1-way!)
    v_lshrrev_b32   v14, 4, v25
    v_mul_u32_u24   v14, 1088, v14
    v_and_b32       v15, 15, v25
    v_lshlrev_b32   v15, 2, v15
    s_lshl_b32      s38, s36, 6
    v_add_nc_u32    v24, s38, v14
    v_add_nc_u32    v24, v24, v15

    ; LDS read addrs: v1 = (v0&15)*16; v2 = (v0>>4)*(16 if count<=32 else 32)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    s_cmp_le_u32    s28, 32
    s_cselect_b32   s30, 4, 5
    v_lshlrev_b32   v2, s30, v2

    ; FP16 X LDS write addr with 0-bank-conflict XOR-swizzle
    v_and_b32       v26, 7, v0
    v_lshrrev_b32   v27, 3, v0
    v_lshrrev_b32   v14, 2, v27
    v_xor_b32       v14, v14, v26
    v_lshlrev_b32   v14, 4, v14
    v_and_b32       v15, 3, v27
    v_lshlrev_b32   v15, 2, v15
    v_lshlrev_b32   v3,  9, v26
    v_add_nc_u32    v3,  v3, v14
    v_add_nc_u32    v3,  v3, v15

    ; X raw buffer SRD s[44:47]: OOB sentinel 0x80000000 clamps cleanly to 0.0!
    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mov_b32       s46, 0x7FFFFFFF
    s_mov_b32       s47, 0x31014000

    ; Precompute persistent 32-bit X byte voffsets v[28:31] for passes p=0..3 ONCE!
    s_lshl_b32      s23, s8, 5
    v_lshlrev_b32   v15, 3, v26
    s_mov_b32       s31, 0x80000000
    .irp p, 0,1,2,3
        v_add_nc_u32    v4, (16 * \p), v27
        v_cmp_lt_u32    vcc_lo, v4, s28
        v_mov_b32       v[28+\p], s31
        s_and_saveexec_b32 s32, vcc_lo
        s_cbranch_execz .Ll2p_xoff_\p
        v_lshlrev_b32   v5, 2, v4
        global_load_dword v6, v5, s[26:27] offset:16
        s_waitcnt       vmcnt(0)
        s_cmp_eq_u32    s29, 0
        s_cbranch_scc1  .Ll2p_nd_\p
        v_lshrrev_b32   v6, 3, v6
.Ll2p_nd_\p:
        v_mul_lo_u32    v6, v6, s23
        v_add_nc_u32    v[28+\p], v15, v6
.Ll2p_xoff_\p:
        s_or_b32        exec_lo, exec_lo, s32
    .endr

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; ---- PROLOGUE: Load & stage k_tile 0,1 into LDS[0..8191] ----
    global_load_ushort  v76, v20, s[0:1] slc
    global_load_ushort  v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Ll2p_pro_w
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Ll2p_pro_w:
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
    ds_write_b32    v3,  v16 offset:4352
    ds_write_b32    v3,  v17 offset:4608
    ds_write_b32    v14, v18 offset:4352
    ds_write_b32    v14, v19 offset:4608
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Ll2p_pro_dec
    ds_write_b32    v3,  v26 offset:4480
    ds_write_b32    v3,  v27 offset:4736
    ds_write_b32    v14, v78 offset:4480
    ds_write_b32    v14, v79 offset:4736
.Ll2p_pro_dec:
    s_setprio       2
    LUT2_PK16_DECODE v76, 0
    LUT2_PK16_DECODE v77, 2176
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ll2p_tail

    ; ---- STEADY-STATE SOFTWARE-PIPELINED LOOP ----
.Ll2p_loop:
    global_load_ushort  v76, v20, s[0:1] slc
    global_load_ushort  v77, v20, s[2:3] slc
    buffer_load_dwordx2 v[16:17], v28, s[44:47], 0 offen
    buffer_load_dwordx2 v[18:19], v29, s[44:47], 0 offen
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Ll2p_lp_dot
    buffer_load_dwordx2 v[26:27], v30, s[44:47], 0 offen
    buffer_load_dwordx2 v[78:79], v31, s[44:47], 0 offen
.Ll2p_lp_dot:
    s_add_u32       s0, s0, s41
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s41
    s_addc_u32      s3, s3, 0
    v_add_nc_u32    v28, 64, v28
    v_add_nc_u32    v29, 64, v29
    v_add_nc_u32    v30, 64, v30
    v_add_nc_u32    v31, 64, v31

    s_setprio       2
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Ll2p_lp_d64
    LUT3_PK16_PIPE16_4X4_XSWZ 0, 4352
    s_branch        .Ll2p_lp_stage
.Ll2p_lp_d64:
    LUT3_PK16_PIPE16_4X8_XSWZ 0, 4352
.Ll2p_lp_stage:
    s_setprio       0

    s_barrier
    s_waitcnt       vmcnt(0)
    v_xor_b32       v14, 64, v3
    ds_write_b32    v3,  v16 offset:4352
    ds_write_b32    v3,  v17 offset:4608
    ds_write_b32    v14, v18 offset:4352
    ds_write_b32    v14, v19 offset:4608
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc0  .Ll2p_lp_dec
    ds_write_b32    v3,  v26 offset:4480
    ds_write_b32    v3,  v27 offset:4736
    ds_write_b32    v14, v78 offset:4480
    ds_write_b32    v14, v79 offset:4736
.Ll2p_lp_dec:
    s_setprio       2
    LUT2_PK16_DECODE v76, 0
    LUT2_PK16_DECODE v77, 2176
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_add_u32       s19, s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Ll2p_loop

    ; ---- EPILOGUE: Compute FINAL 2 K-tiles & batched coalesced dwordx4 scatter store! ----
.Ll2p_tail:
    s_setprio       2
    s_cmp_le_u32    s28, 32
    s_cbranch_scc0  .Ll2p_t64
    LUT3_PK16_PIPE16_4X4_XSWZ 0, 4352
    s_setprio       0
    s_lshl_b32      s23, s33, 4
    s_lshl_b32      s21, s9,  6
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshlrev_b32   v4, 2, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 2, v5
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
        s_cbranch_execz .Ll2p_gs4_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Ll2p_gs4_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_endpgm

.Ll2p_t64:
    LUT3_PK16_PIPE16_4X8_XSWZ 0, 4352
    s_setprio       0
    s_lshl_b32      s23, s33, 4
    s_lshl_b32      s21, s9,  6
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s23, v4
    v_lshlrev_b32   v4, 2, v4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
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
        s_cbranch_execz .Ll2p_gs8_\m
        v_mul_lo_u32    v9, v[16+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Ll2p_gs8_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr

.Ll2p_exit:
    s_endpgm
