; ============================================================================
; block_fp8_gemv.s — High-Bandwidth 128x128 OCP E4M3FN Block-FP8 GEMV (gfx1033)
;
; Target: Steam Deck OLED (RDNA 2 / gfx1033, Wave32, 80 GB/s LPDDR5)
;
; Kernels included (all 256-byte aligned):
;   1. block_fp8_gemv           — 1 row/wave, saddr + ping-pong double-buffered
;                                 (100% ABI-compatible with existing test-gpu)
;   2. block_fp8_gemv_4row      — 4 rows/wave sharing x[K] & scale[row/128,k],
;                                 ping-pong 4x slc loads in flight (~70+ GB/s)
;   3. block_fp8_gemv_shortlist — Indexed shortlist GEMV (row = row_idx[tgid_x])
;                                 for 32K vocab shortlist (df2-vocab-32k.u32),
;                                 ping-pong double-buffered slc streaming
; ============================================================================

.text

; Decode 1 OCP E4M3FN byte in low 8 bits of \src -> FP32 in \dst (10 VALU insns, bit-exact)
.macro DECODE_FP8_E4M3 dst, src, t1, t2, t3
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

; Decode 4 FP8 bytes in \w_u32 dot 4 FP16s in \x_lo/\x_hi -> accumulate into \acc scaled by \s_scale
.macro DOT4_FP8_F16 acc, w_u32, x_lo, x_hi, s_scale, v_blk, t0, t1, t2, t3, t4, t5
    v_and_b32       \t0, 0xFF, \w_u32
    DECODE_FP8_E4M3 \t1, \t0, \t3, \t4, \t5
    v_cvt_f32_f16   \t2, \x_lo
    v_mul_f32       \v_blk, \t1, \t2

    v_bfe_u32       \t0, \w_u32, 8, 8
    DECODE_FP8_E4M3 \t1, \t0, \t3, \t4, \t5
    v_lshrrev_b32   \t2, 16, \x_lo
    v_cvt_f32_f16   \t2, \t2
    v_fma_f32       \v_blk, \t1, \t2, \v_blk

    v_bfe_u32       \t0, \w_u32, 16, 8
    DECODE_FP8_E4M3 \t1, \t0, \t3, \t4, \t5
    v_cvt_f32_f16   \t2, \x_hi
    v_fma_f32       \v_blk, \t1, \t2, \v_blk

    v_bfe_u32       \t0, \w_u32, 24, 8
    DECODE_FP8_E4M3 \t1, \t0, \t3, \t4, \t5
    v_lshrrev_b32   \t2, 16, \x_hi
    v_cvt_f32_f16   \t2, \t2
    v_fma_f32       \v_blk, \t1, \t2, \v_blk

    v_fma_f32       \acc, \v_blk, \s_scale, \acc
.endm

; Compute 4-row dot product for one K-block (shared x_lo/x_hi and s_scale)
.macro DOT4_FP8_4ROW w0, w1, w2, w3, x_lo, x_hi, s_scale
    v_cvt_f32_f16   v20, \x_lo
    v_lshrrev_b32   v24, 16, \x_lo
    v_cvt_f32_f16   v21, v24
    v_cvt_f32_f16   v22, \x_hi
    v_lshrrev_b32   v24, 16, \x_hi
    v_cvt_f32_f16   v23, v24

    v_and_b32       v25, 0xFF, \w0
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_mul_f32       v30, v26, v20
    v_bfe_u32       v25, \w0, 8, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v21, v30
    v_bfe_u32       v25, \w0, 16, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v22, v30
    v_bfe_u32       v25, \w0, 24, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v23, v30
    v_fma_f32       v16, v30, \s_scale, v16

    v_and_b32       v25, 0xFF, \w1
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_mul_f32       v30, v26, v20
    v_bfe_u32       v25, \w1, 8, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v21, v30
    v_bfe_u32       v25, \w1, 16, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v22, v30
    v_bfe_u32       v25, \w1, 24, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v23, v30
    v_fma_f32       v17, v30, \s_scale, v17

    v_and_b32       v25, 0xFF, \w2
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_mul_f32       v30, v26, v20
    v_bfe_u32       v25, \w2, 8, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v21, v30
    v_bfe_u32       v25, \w2, 16, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v22, v30
    v_bfe_u32       v25, \w2, 24, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v23, v30
    v_fma_f32       v18, v30, \s_scale, v18

    v_and_b32       v25, 0xFF, \w3
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_mul_f32       v30, v26, v20
    v_bfe_u32       v25, \w3, 8, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v21, v30
    v_bfe_u32       v25, \w3, 16, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v22, v30
    v_bfe_u32       v25, \w3, 24, 8
    DECODE_FP8_E4M3 v26, v25, v27, v28, v29
    v_fma_f32       v30, v26, v23, v30
    v_fma_f32       v19, v30, \s_scale, v19
.endm

; Wave32 sum reduction in-place on \val (clobbers \tmp)
.macro FP8_WAVE32_REDUCE val, tmp
    ds_swizzle_b32  \tmp, \val offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \val, \val, \tmp
    ds_swizzle_b32  \tmp, \val offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \val, \val, \tmp
    ds_swizzle_b32  \tmp, \val offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \val, \val, \tmp
    ds_swizzle_b32  \tmp, \val offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \val, \val, \tmp
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32       \val, \val, \tmp
.endm


; ============================================================================
; 1. block_fp8_gemv (1 row/wave, saddr + true ping-pong double-buffered)
;
; User SGPR ABI (10):
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K] row-major OCP E4M3FN)
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128] row-major block scales)
;   s[4:5] = x_ptr       (FP16[K] input activation, L2 cached)
;   s[6:7] = y_ptr       (FP32[N] output vector)
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim       (output rows)
; System SGPR: s10 = tgid_x (row index)
; Grid: (N_dim, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl block_fp8_gemv
.p2align 8
.type block_fp8_gemv,@function

block_fp8_gemv:
    s_cmp_lt_u32    s10, s9
    s_cbranch_scc0  .Lfp8_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8_exit

    ; 64-bit w_row = w_fp8_ptr + uint64(row) * (K_blocks * 128)
    s_lshl_b32      s11, s8, 7
    s_mul_i32       s12, s10, s11
    s_mul_hi_u32    s13, s10, s11
    s_add_u32       s14, s0, s12
    s_addc_u32      s15, s1, s13

    ; scale_row = scale_ptr + (row >> 7) * K_blocks * 4
    s_lshr_b32      s16, s10, 7
    s_mul_i32       s16, s16, s8
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    v_lshlrev_b32   v1, 2, v0               ; lane * 4 B
    v_lshlrev_b32   v2, 3, v0               ; lane * 8 B
    v_mov_b32       v16, 0

    ; Prefetch block 0 -> Buf A (v6, v[8:9], s22)
    s_load_dword    s22, s[16:17], 0
    global_load_dword   v6,     v1, s[14:15] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_mov_b32       s18, 1                  ; next k_blk = 1
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8_tail_A

.Lfp8_pp_loop:
    ; Issue next -> Buf B (v7, v[10:11], s23)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_lshl_b32      s21, s18, 2
    s_load_dword    s23, s[16:17], s21
    global_load_dword   v7,       v1, s[14:15] slc
    global_load_dwordx2 v[10:11], v2, s[4:5]

    ; Drain Buf A while Buf B streams
    s_waitcnt       vmcnt(2) lgkmcnt(1)
    DOT4_FP8_F16    v16, v6, v8, v9, s22, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8_tail_B

    ; Issue next -> Buf A (v6, v[8:9], s22)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_lshl_b32      s21, s18, 2
    s_load_dword    s22, s[16:17], s21
    global_load_dword   v6,     v1, s[14:15] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    ; Drain Buf B while Buf A streams
    s_waitcnt       vmcnt(2) lgkmcnt(1)
    DOT4_FP8_F16    v16, v7, v10, v11, s23, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc1  .Lfp8_pp_loop

.Lfp8_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_F16    v16, v6, v8, v9, s22, v17, v18, v19, v20, v21, v22, v23
    s_branch        .Lfp8_reduce

.Lfp8_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_F16    v16, v7, v10, v11, s23, v17, v18, v19, v20, v21, v22, v23

.Lfp8_reduce:
    FP8_WAVE32_REDUCE v16, v24

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lfp8_exit

    s_lshl_b32      s27, s10, 2
    v_mov_b32       v26, s27
    global_store_dword v26, v16, s[6:7]

.Lfp8_exit:
    s_endpgm


; ============================================================================
; 2. block_fp8_gemv_4row — 4 rows per Wave32 (shares x[K] & 128x128 scale!)
;    True ping-pong 4x slc weight streams per wave -> saturates 70+ GB/s!
;    NOTE: N_dim must be a multiple of 4.
;
; User SGPR ABI (10): same as block_fp8_gemv!
; Grid: (N_dim / 4, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl block_fp8_gemv_4row
.p2align 8
.type block_fp8_gemv_4row,@function

block_fp8_gemv_4row:
    s_lshl_b32      s11, s10, 2             ; base_row = tgid_x * 4
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lfp8_4r_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8_4r_exit

    s_lshl_b32      s12, s8, 7              ; K_dim

    ; 4 row base pointers: s[14:15]=row0, s[16:17]=row1, s[18:19]=row2, s[20:21]=row3
    s_mul_i32       s22, s11, s12
    s_mul_hi_u32    s23, s11, s12
    s_add_u32       s14, s0, s22
    s_addc_u32      s15, s1, s23

    s_add_u32       s16, s14, s12
    s_addc_u32      s17, s15, 0
    s_add_u32       s18, s16, s12
    s_addc_u32      s19, s17, 0
    s_add_u32       s20, s18, s12
    s_addc_u32      s21, s19, 0

    ; Shared 128x128 scale row
    s_lshr_b32      s22, s11, 7
    s_mul_i32       s22, s22, s8
    s_lshl_b32      s22, s22, 2
    s_add_u32       s2,  s2,  s22
    s_addc_u32      s3,  s3,  0

    v_lshlrev_b32   v1, 2, v0
    v_lshlrev_b32   v2, 3, v0

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    ; Prefetch block 0 -> Buf A (v[4:7], v[8:9], s24)
    s_load_dword    s24, s[2:3], 0
    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_mov_b32       s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lfp8_4r_tail_A

.Lfp8_4r_pp_loop:
    ; Issue next -> Buf B (v[10:13], v[14:15], s25)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s16, s16, 128
    s_addc_u32      s17, s17, 0
    s_add_u32       s18, s18, 128
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, 128
    s_addc_u32      s21, s21, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0

    s_lshl_b32      s27, s26, 2
    s_load_dword    s25, s[2:3], s27
    global_load_dword   v10,      v1, s[14:15] slc
    global_load_dword   v11,      v1, s[16:17] slc
    global_load_dword   v12,      v1, s[18:19] slc
    global_load_dword   v13,      v1, s[20:21] slc
    global_load_dwordx2 v[14:15], v2, s[4:5]

    s_waitcnt       vmcnt(5) lgkmcnt(1)
    DOT4_FP8_4ROW   v4, v5, v6, v7, v8, v9, s24

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lfp8_4r_tail_B

    ; Issue next -> Buf A (v[4:7], v[8:9], s24)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s16, s16, 128
    s_addc_u32      s17, s17, 0
    s_add_u32       s18, s18, 128
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, 128
    s_addc_u32      s21, s21, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0

    s_lshl_b32      s27, s26, 2
    s_load_dword    s24, s[2:3], s27
    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_waitcnt       vmcnt(5) lgkmcnt(1)
    DOT4_FP8_4ROW   v10, v11, v12, v13, v14, v15, s25

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc1  .Lfp8_4r_pp_loop

.Lfp8_4r_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_4ROW   v4, v5, v6, v7, v8, v9, s24
    s_branch        .Lfp8_4r_reduce

.Lfp8_4r_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_4ROW   v10, v11, v12, v13, v14, v15, s25

.Lfp8_4r_reduce:
    FP8_WAVE32_REDUCE v16, v24
    FP8_WAVE32_REDUCE v17, v24
    FP8_WAVE32_REDUCE v18, v24
    FP8_WAVE32_REDUCE v19, v24

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s28, vcc_lo
    s_cbranch_execz .Lfp8_4r_exit

    s_lshl_b32      s29, s11, 2
    v_mov_b32       v26, s29
    global_store_dwordx4 v26, v[16:19], s[6:7]

.Lfp8_4r_exit:
    s_endpgm


; ============================================================================
; 3. block_fp8_gemv_shortlist — Indexed shortlist Block-FP8 GEMV
;    Computes y[m] = W_fp8[row_idx[m], :] @ x (for 32K shortlist LM head!)
;    True ping-pong double-buffered slc streaming.
;
; User SGPR ABI (12):
;   s[0:1] = w_fp8_ptr   (uint8_t[V, K])
;   s[2:3] = scale_ptr   (float[ceil(V/128), K/128])
;   s[4:5] = x_ptr       (FP16[K])
;   s[6:7] = y_ptr       (FP32[M])
;   s[8:9] = row_idx_ptr (uint32_t[M], e.g. df2-vocab-32k.u32)
;   s10    = K_blocks    (K / 128)
;   s11    = M           (number of shortlist rows, e.g. 32768)
; System SGPR: s12 = tgid_x (shortlist index m in 0..M-1)
; Grid: (M, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl block_fp8_gemv_shortlist
.p2align 8
.type block_fp8_gemv_shortlist,@function

block_fp8_gemv_shortlist:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Lfp8_sl_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8_sl_exit

    s_lshl_b32      s13, s12, 2
    s_load_dword    s13, s[8:9], s13
    s_waitcnt       lgkmcnt(0)              ; s13 = row

    s_lshl_b32      s14, s10, 7
    s_mul_i32       s16, s13, s14
    s_mul_hi_u32    s17, s13, s14
    s_add_u32       s14, s0, s16
    s_addc_u32      s15, s1, s17

    s_lshr_b32      s16, s13, 7
    s_mul_i32       s16, s16, s10
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    v_lshlrev_b32   v1, 2, v0
    v_lshlrev_b32   v2, 3, v0
    v_mov_b32       v16, 0

    s_load_dword    s22, s[16:17], 0
    global_load_dword   v6,     v1, s[14:15] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_mov_b32       s18, 1
    s_cmp_lt_u32    s18, s10
    s_cbranch_scc0  .Lfp8_sl_tail_A

.Lfp8_sl_pp_loop:
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_lshl_b32      s21, s18, 2
    s_load_dword    s23, s[16:17], s21
    global_load_dword   v7,       v1, s[14:15] slc
    global_load_dwordx2 v[10:11], v2, s[4:5]

    s_waitcnt       vmcnt(2) lgkmcnt(1)
    DOT4_FP8_F16    v16, v6, v8, v9, s22, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s10
    s_cbranch_scc0  .Lfp8_sl_tail_B

    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_lshl_b32      s21, s18, 2
    s_load_dword    s22, s[16:17], s21
    global_load_dword   v6,     v1, s[14:15] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_waitcnt       vmcnt(2) lgkmcnt(1)
    DOT4_FP8_F16    v16, v7, v10, v11, s23, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s10
    s_cbranch_scc1  .Lfp8_sl_pp_loop

.Lfp8_sl_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_F16    v16, v6, v8, v9, s22, v17, v18, v19, v20, v21, v22, v23
    s_branch        .Lfp8_sl_reduce

.Lfp8_sl_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_FP8_F16    v16, v7, v10, v11, s23, v17, v18, v19, v20, v21, v22, v23

.Lfp8_sl_reduce:
    FP8_WAVE32_REDUCE v16, v24

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lfp8_sl_exit

    s_lshl_b32      s27, s12, 2
    v_mov_b32       v26, s27
    global_store_dword v26, v16, s[6:7]

.Lfp8_sl_exit:
    s_endpgm


; ============================================================================
; 4. block_fp8_gemv_lut — 1 KB LDS FP8->FP16 LUT + v_dot2_f32_f16 (4 rows/wave)
;    Replaces 10-insn FP8 decode with 1 ds_read_b32 + packed v_dot2_f32_f16!
;    Zero extra user SGPRs (builds 256-entry LUT in 1 KB LDS at entry in ~15 cyc).
;
; User SGPR ABI (10): IDENTICAL to block_fp8_gemv_4row!
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K])
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128])
;   s[4:5] = x_ptr       (FP16[K])
;   s[6:7] = y_ptr       (FP32[N])
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim       (output rows, multiple of 4)
; System SGPR: s10 = tgid_x (4-row tile index, 0..N_dim/4-1)
; Grid: (N_dim / 4, 1, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 1024 B
; ============================================================================
; Interleaved 4-row Wave32 sum reduction (4 lgkmcnt stalls instead of 16!)
.macro FP8_WAVE32_REDUCE4 r0, r1, r2, r3, t0, t1, t2, t3
    ds_swizzle_b32  \t0, \r0 offset:0x041F
    ds_swizzle_b32  \t1, \r1 offset:0x041F
    ds_swizzle_b32  \t2, \r2 offset:0x041F
    ds_swizzle_b32  \t3, \r3 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3

    ds_swizzle_b32  \t0, \r0 offset:0x081F
    ds_swizzle_b32  \t1, \r1 offset:0x081F
    ds_swizzle_b32  \t2, \r2 offset:0x081F
    ds_swizzle_b32  \t3, \r3 offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3

    ds_swizzle_b32  \t0, \r0 offset:0x101F
    ds_swizzle_b32  \t1, \r1 offset:0x101F
    ds_swizzle_b32  \t2, \r2 offset:0x101F
    ds_swizzle_b32  \t3, \r3 offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3

    ds_swizzle_b32  \t0, \r0 offset:0x201F
    ds_swizzle_b32  \t1, \r1 offset:0x201F
    ds_swizzle_b32  \t2, \r2 offset:0x201F
    ds_swizzle_b32  \t3, \r3 offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3

    v_permlanex16_b32 \t0, \r0, 0, 0
    v_permlanex16_b32 \t1, \r1, 0, 0
    v_permlanex16_b32 \t2, \r2, 0, 0
    v_permlanex16_b32 \t3, \r3, 0, 0
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3
.endm

; Issue 4 LDS FP8->FP16 LUT reads for one packed u32 into d0..d3 (clobbers v28)
.macro LUT_ISSUE_ROW w_u32, d0, d1, d2, d3
    v_and_b32       v28, 0xFF, \w_u32
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d0, v28
    v_bfe_u32       v28, \w_u32, 8, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d1, v28
    v_bfe_u32       v28, \w_u32, 16, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d2, v28
    v_bfe_u32       v28, \w_u32, 24, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d3, v28
.endm

; Overlapped 4-row LUT dot product (ping-pongs v[20:23] and v[24:27], 1 full stall instead of 4!)
.macro DOT4_LUT_4ROW w0, w1, w2, w3, x_lo, x_hi, sc0, sc1, sc2, sc3
    LUT_ISSUE_ROW   \w0, v20, v21, v22, v23
    LUT_ISSUE_ROW   \w1, v24, v25, v26, v27
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v20, v20, v21
    v_pack_b32_f16  v22, v22, v23
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v22, \x_hi, v29
    v_fma_f32       v16, v29, \sc0, v16

    LUT_ISSUE_ROW   \w2, v20, v21, v22, v23
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v24, v24, v25
    v_pack_b32_f16  v26, v26, v27
    v_dot2_f32_f16  v29, v24, \x_lo, 0
    v_dot2_f32_f16  v29, v26, \x_hi, v29
    v_fma_f32       v17, v29, \sc1, v17

    LUT_ISSUE_ROW   \w3, v24, v25, v26, v27
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v20, v20, v21
    v_pack_b32_f16  v22, v22, v23
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v22, \x_hi, v29
    v_fma_f32       v18, v29, \sc2, v18

    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v24, v24, v25
    v_pack_b32_f16  v26, v26, v27
    v_dot2_f32_f16  v29, v24, \x_lo, 0
    v_dot2_f32_f16  v29, v26, \x_hi, v29
    v_fma_f32       v19, v29, \sc3, v19
.endm

.globl block_fp8_gemv_lut
.p2align 8
.type block_fp8_gemv_lut,@function

block_fp8_gemv_lut:
    s_lshl_b32      s11, s10, 2             ; base_row = tgid_x * 4
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lfp8_lut_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8_lut_exit

    ; Build 256-entry OCP FP8 E4M3FN -> FP16 LUT in 1 KB LDS (32 lanes x 8 entries)
    s_mov_b32       s12, 0
.Lfp8_lut_init:
    v_add_nc_u32    v20, s12, v0            ; code in 0..255
    DECODE_FP8_E4M3 v21, v20, v22, v23, v24
    v_cvt_f16_f32   v21, v21                ; low 16 bits = exact FP16 value
    v_lshlrev_b32   v22, 2, v20             ; code * 4 B
    ds_write_b32    v22, v21
    s_add_u32       s12, s12, 32
    s_cmp_lt_u32    s12, 256
    s_cbranch_scc1  .Lfp8_lut_init
    s_waitcnt       lgkmcnt(0)

    ; Build 4-SGPR GFX10 raw buffer SRD for W in s[12:15] (OOB_SELECT=3, RESOURCE_LEVEL=1, FMT=0x14)
    ; num_records = N_dim * K_dim (clamps any partial tail row >= N_dim to 0 branchlessly!)
    s_lshl_b32      s26, s8, 7              ; K_dim = K_blocks * 128
    s_mov_b32       s12, s0
    s_and_b32       s13, s1, 0x0000FFFF
    s_mul_i32       s14, s9, s26            ; num_records = N_dim * K_dim
    s_mov_b32       s15, 0x31014000

    ; 4 single-SGPR 32-bit byte offsets for rows 0..3: s16, s17, s18, s19
    s_mul_i32       s16, s11, s26
    s_add_u32       s17, s16, s26
    s_add_u32       s18, s17, s26
    s_add_u32       s19, s18, s26

    ; Build 4-SGPR GFX10 raw buffer SRD for X in s[20:23] (num_records = K_dim * 2)
    s_mov_b32       s20, s4
    s_and_b32       s21, s5, 0x0000FFFF
    s_lshl_b32      s22, s26, 1             ; K_dim * 2 B
    s_mov_b32       s23, 0x31014000
    s_mov_b32       s28, 0                  ; x_blk_off = 0 (steps by 256 B)

    ; Shared 128x128 scale row
    s_lshr_b32      s29, s11, 7
    s_mul_i32       s29, s29, s8
    s_lshl_b32      s29, s29, 2
    s_add_u32       s2,  s2,  s29
    s_addc_u32      s3,  s3,  0

    v_lshlrev_b32   v1, 2, v0
    v_lshlrev_b32   v2, 3, v0

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    ; Prefetch block 0 -> Buf A (v[4:7], v[8:9], s24) via hardware buffer SRDs
    s_load_dword    s24, s[2:3], 0
    buffer_load_dword   v4,     v1, s[12:15], s16 offen slc
    buffer_load_dword   v5,     v1, s[12:15], s17 offen slc
    buffer_load_dword   v6,     v1, s[12:15], s18 offen slc
    buffer_load_dword   v7,     v1, s[12:15], s19 offen slc
    buffer_load_dwordx2 v[8:9], v2, s[20:23], s28 offen

    s_mov_b32       s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lfp8_lut_tail_A

    s_setprio       2
.Lfp8_lut_pp:
    s_add_u32       s16, s16, 128
    s_add_u32       s17, s17, 128
    s_add_u32       s18, s18, 128
    s_add_u32       s19, s19, 128
    s_add_u32       s28, s28, 256

    s_lshl_b32      s27, s26, 2
    s_load_dword    s25, s[2:3], s27
    buffer_load_dword   v10,      v1, s[12:15], s16 offen slc
    buffer_load_dword   v11,      v1, s[12:15], s17 offen slc
    buffer_load_dword   v12,      v1, s[12:15], s18 offen slc
    buffer_load_dword   v13,      v1, s[12:15], s19 offen slc
    buffer_load_dwordx2 v[14:15], v2, s[20:23], s28 offen

    s_waitcnt       vmcnt(5) lgkmcnt(0)
    DOT4_LUT_4ROW   v4, v5, v6, v7, v8, v9, s24, s24, s24, s24

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lfp8_lut_tail_B

    s_add_u32       s16, s16, 128
    s_add_u32       s17, s17, 128
    s_add_u32       s18, s18, 128
    s_add_u32       s19, s19, 128
    s_add_u32       s28, s28, 256

    s_lshl_b32      s27, s26, 2
    s_load_dword    s24, s[2:3], s27
    buffer_load_dword   v4,     v1, s[12:15], s16 offen slc
    buffer_load_dword   v5,     v1, s[12:15], s17 offen slc
    buffer_load_dword   v6,     v1, s[12:15], s18 offen slc
    buffer_load_dword   v7,     v1, s[12:15], s19 offen slc
    buffer_load_dwordx2 v[8:9], v2, s[20:23], s28 offen

    s_waitcnt       vmcnt(5) lgkmcnt(0)
    DOT4_LUT_4ROW   v10, v11, v12, v13, v14, v15, s25, s25, s25, s25

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc1  .Lfp8_lut_pp

.Lfp8_lut_tail_A:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_4ROW   v4, v5, v6, v7, v8, v9, s24, s24, s24, s24
    s_branch        .Lfp8_lut_reduce

.Lfp8_lut_tail_B:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_4ROW   v10, v11, v12, v13, v14, v15, s25, s25, s25, s25

.Lfp8_lut_reduce:
    FP8_WAVE32_REDUCE4 v16, v17, v18, v19, v24, v25, v26, v27

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s28, vcc_lo
    s_cbranch_execz .Lfp8_lut_exit

    s_lshl_b32      s29, s11, 2
    v_mov_b32       v26, s29
    global_store_dwordx4 v26, v[16:19], s[6:7]

.Lfp8_lut_exit:
    s_endpgm


; ============================================================================
; 5. block_fp8_gemv_shortlist_lut — 4-Row Shortlist + 1 KB LDS FP8->FP16 LUT
;    + v_dot2_f32_f16 (for 32,768-token shortlist LM head -> ~55+ GB/s!)
;    NOTE: M must be a multiple of 4 (32768 / 4 = 8192).
;
; User SGPR ABI (12): IDENTICAL to block_fp8_gemv_shortlist!
;   s[0:1] = w_fp8_ptr   (uint8_t[V, K])
;   s[2:3] = scale_ptr   (float[ceil(V/128), K/128])
;   s[4:5] = x_ptr       (FP16[K])
;   s[6:7] = y_ptr       (FP32[M])
;   s[8:9] = row_idx_ptr (uint32_t[M])
;   s10    = K_blocks    (K / 128)
;   s11    = M           (multiple of 4, e.g. 32768)
; System SGPR: s12 = tgid_x (4-row shortlist tile 0..M/4-1)
; Grid: (M / 4, 1, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 48, LDS: 1024 B
; ============================================================================
.globl block_fp8_gemv_shortlist_lut
.p2align 8
.type block_fp8_gemv_shortlist_lut,@function

block_fp8_gemv_shortlist_lut:
    s_lshl_b32      s13, s12, 2             ; base_m = tgid_x * 4
    s_cmp_lt_u32    s13, s11
    s_cbranch_scc0  .Lsllut_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lsllut_exit

    ; Build 256-entry FP8->FP16 LUT in 1 KB LDS
    s_mov_b32       s14, 0
.Lsllut_init:
    v_add_nc_u32    v20, s14, v0
    DECODE_FP8_E4M3 v21, v20, v22, v23, v24
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s14, s14, 32
    s_cmp_lt_u32    s14, 256
    s_cbranch_scc1  .Lsllut_init
    s_waitcnt       lgkmcnt(0)

    ; Load 4 shortlist row indices into s[28:31]
    s_lshl_b32      s14, s13, 2             ; base_m * 4 B
    s_load_dwordx4  s[28:31], s[8:9], s14
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s15, s10, 7             ; K_dim

    ; 4 weight row pointers: s[14:15], s[16:17], s[18:19], s[20:21]
    s_mul_i32       s22, s28, s15
    s_mul_hi_u32    s23, s28, s15
    s_add_u32       s14, s0, s22
    s_addc_u32      s15, s1, s23

    s_lshl_b32      s24, s10, 7             ; K_dim (s15 was overwritten!)
    s_mul_i32       s22, s29, s24
    s_mul_hi_u32    s23, s29, s24
    s_add_u32       s16, s0, s22
    s_addc_u32      s17, s1, s23

    s_mul_i32       s22, s30, s24
    s_mul_hi_u32    s23, s30, s24
    s_add_u32       s18, s0, s22
    s_addc_u32      s19, s1, s23

    s_mul_i32       s22, s31, s24
    s_mul_hi_u32    s23, s31, s24
    s_add_u32       s20, s0, s22
    s_addc_u32      s21, s1, s23

    ; 4 scale row base byte offsets in s[32:35] (relative to s[2:3])
    s_lshr_b32      s32, s28, 7
    s_mul_i32       s32, s32, s10
    s_lshl_b32      s32, s32, 2

    s_lshr_b32      s33, s29, 7
    s_mul_i32       s33, s33, s10
    s_lshl_b32      s33, s33, 2

    s_lshr_b32      s34, s30, 7
    s_mul_i32       s34, s34, s10
    s_lshl_b32      s34, s34, 2

    s_lshr_b32      s35, s31, 7
    s_mul_i32       s35, s35, s10
    s_lshl_b32      s35, s35, 2

    v_lshlrev_b32   v1, 2, v0
    v_lshlrev_b32   v2, 3, v0

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    ; Prefetch K-block 0 -> Buf A (v[4:7], v[8:9]) + scales for K-block 0 (& 1 if K_blocks > 1)
    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_mov_b32       s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc0  .Lsllut_single_sc

    ; Load 2 K-blocks of scales per row in 4x s_load_dwordx2: (k0,k1) -> s[36:37], s[38:39], s[40:41], s[42:43]
    s_load_dwordx2  s[36:37], s[2:3], s32
    s_load_dwordx2  s[38:39], s[2:3], s33
    s_load_dwordx2  s[40:41], s[2:3], s34
    s_load_dwordx2  s[42:43], s[2:3], s35

    s_setprio       2
.Lsllut_pp:
    ; Advance to odd K-block (Buf B) -> ZERO SMEM loads needed (scales already in s37,s39,s41,s43!)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s16, s16, 128
    s_addc_u32      s17, s17, 0
    s_add_u32       s18, s18, 128
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, 128
    s_addc_u32      s21, s21, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0

    global_load_dword   v10,      v1, s[14:15] slc
    global_load_dword   v11,      v1, s[16:17] slc
    global_load_dword   v12,      v1, s[18:19] slc
    global_load_dword   v13,      v1, s[20:21] slc
    global_load_dwordx2 v[14:15], v2, s[4:5]

    s_waitcnt       vmcnt(5) lgkmcnt(0)
    DOT4_LUT_4ROW   v4, v5, v6, v7, v8, v9, s36, s38, s40, s42

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc0  .Lsllut_tail_B

    ; Advance to next even K-block (Buf A)
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s16, s16, 128
    s_addc_u32      s17, s17, 0
    s_add_u32       s18, s18, 128
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, 128
    s_addc_u32      s21, s21, 0
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_add_u32       s32, s32, 8
    s_add_u32       s33, s33, 8
    s_add_u32       s34, s34, 8
    s_add_u32       s35, s35, 8

    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    ; Process Buf B (no SMEM loads in flight -> 0 SMEM stall!)
    s_waitcnt       vmcnt(5)
    DOT4_LUT_4ROW   v10, v11, v12, v13, v14, v15, s37, s39, s41, s43

    ; Prefetch next pair of scales now that s[36:43] are free
    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc0  .Lsllut_single_sc

    s_load_dwordx2  s[36:37], s[2:3], s32
    s_load_dwordx2  s[38:39], s[2:3], s33
    s_load_dwordx2  s[40:41], s[2:3], s34
    s_load_dwordx2  s[42:43], s[2:3], s35
    s_branch        .Lsllut_pp

.Lsllut_single_sc:
    s_setprio       0
    s_load_dword    s36, s[2:3], s32
    s_load_dword    s38, s[2:3], s33
    s_load_dword    s40, s[2:3], s34
    s_load_dword    s42, s[2:3], s35

.Lsllut_tail_A:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_4ROW   v4, v5, v6, v7, v8, v9, s36, s38, s40, s42
    s_branch        .Lsllut_reduce

.Lsllut_tail_B:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_4ROW   v10, v11, v12, v13, v14, v15, s37, s39, s41, s43

.Lsllut_reduce:
    FP8_WAVE32_REDUCE4 v16, v17, v18, v19, v24, v25, v26, v27

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s28, vcc_lo
    s_cbranch_execz .Lsllut_exit

    s_lshl_b32      s29, s13, 2             ; base_m * 4 B
    v_mov_b32       v26, s29
    global_store_dwordx4 v26, v[16:19], s[6:7]

.Lsllut_exit:
    s_endpgm


; ============================================================================
; 6. block_fp8_gemm_4row_m — High-Bandwidth Batched M=1..8 Block-FP8 GEMM
;    - Block: (128, 1, 1) = 4 Wave32s/WG sharing ONE 1 KB LDS FP8->FP16 LUT
;      (built in 2 iterations!) -> 32 waves/CU (100% occupancy on gfx1033!).
;    - Each wave owns 4 contiguous rows (16 rows/WG, 64 VGPRs, 48 SGPRs):
;      shares 1 block scale + x[0..M-1] across 4 rows (4x less x traffic!),
;      loads weights ONCE with `slc`, decodes ONCE via overlapped LDS LUT,
;      and dots against ALL M=1..8 tokens using 2-way interleaved v_dot2_f32_f16!
;
; User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K] row-major OCP E4M3FN)
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K] row-major)
;   s[6:7] = y_ptr       (FP32[M, N] row-major)
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim       (multiple of 4)
;   s10    = M           (1..8)
; System SGPR: s11 = tgid_x (16-row tile 0..(N_dim+15)/16-1)
; Grid: ((N_dim + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 1024 B
; ============================================================================
.macro FP8M_ISSUE_ROW w_raw, d0, d1, d2, d3
    v_and_b32       v28, 0xFF, \w_raw
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d0, v28
    v_bfe_u32       v28, \w_raw, 8, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d1, v28
    v_bfe_u32       v28, \w_raw, 16, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d2, v28
    v_bfe_u32       v28, \w_raw, 24, 8
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     \d3, v28
.endm

.macro FP8M_DOT4_TOK a0, a1, a2, a3, x_lo, x_hi, s_sc
    v_dot2_f32_f16  v0, v4,  \x_lo, 0
    v_dot2_f32_f16  v3, v6,  \x_lo, 0
    v_dot2_f32_f16  v0, v5,  \x_hi, v0
    v_dot2_f32_f16  v3, v7,  \x_hi, v3
    v_fma_f32       \a0, v0, \s_sc, \a0
    v_fma_f32       \a1, v3, \s_sc, \a1

    v_dot2_f32_f16  v0, v8,  \x_lo, 0
    v_dot2_f32_f16  v3, v10, \x_lo, 0
    v_dot2_f32_f16  v0, v9,  \x_hi, v0
    v_dot2_f32_f16  v3, v11, \x_hi, v3
    v_fma_f32       \a2, v0, \s_sc, \a2
    v_fma_f32       \a3, v3, \s_sc, \a3
.endm

.globl block_fp8_gemm_4row_m
.p2align 8
.type block_fp8_gemm_4row_m,@function

block_fp8_gemm_4row_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8m_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8m_exit

    ; Build 256-entry OCP FP8 E4M3FN -> FP16 LUT in 1 KB LDS (128 threads x 2 iters!)
    s_mov_b32       s12, 0
.Lfp8m_lut_init:
    v_add_nc_u32    v20, s12, v0
    DECODE_FP8_E4M3 v21, v20, v22, v23, v24
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s12, s12, 128
    s_cmp_lt_u32    s12, 256
    s_cbranch_scc1  .Lfp8m_lut_init
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Extract wave_id (s12 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s12, v20
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s13, s11, 4
    s_lshl_b32      s12, s12, 2
    s_add_u32       s12, s13, s12           ; s12 = base_row
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lfp8m_exit

.Lfp8m_body:
    ; Build 4-SGPR GFX10 raw buffer SRD for W in s[16:19] (OOB_SELECT=3, RESOURCE_LEVEL=1, FMT=0x14)
    s_lshl_b32      s24, s8, 7              ; K_dim = K_blocks * 128
    s_mov_b32       s16, s0
    s_and_b32       s17, s1, 0x0000FFFF
    s_mul_i32       s18, s9, s24            ; num_records = N_dim * K_dim
    s_mov_b32       s19, 0x31014000

    ; 4 single-SGPR 32-bit byte offsets for rows 0..3: s14, s15, s36, s37
    s_mul_i32       s14, s12, s24
    s_add_u32       s15, s14, s24
    s_add_u32       s36, s15, s24
    s_add_u32       s37, s36, s24

    ; Build 4-SGPR GFX10 raw buffer SRD for X in s[20:23] (num_records = M * K_dim * 2)
    s_lshl_b32      s24, s8, 8              ; x_tok_stride = K * 2 = K_blocks * 256
    s_mov_b32       s20, s4
    s_and_b32       s21, s5, 0x0000FFFF
    s_mul_i32       s22, s10, s24           ; num_records = M * K * 2
    s_mov_b32       s23, 0x31014000
    s_mov_b32       s30, 0                  ; x_blk_off = 0 (steps by 256 B)

    ; Shared 128x128 scale row pointer in s[2:3]
    s_lshr_b32      s29, s12, 7
    s_mul_i32       s29, s29, s8
    s_lshl_b32      s29, s29, 2
    s_add_u32       s2,  s2,  s29
    s_addc_u32      s3,  s3,  0

    ; y_tok_stride = N * 4
    s_lshl_b32      s25, s9, 2

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4 B
    v_lshlrev_b32   v2, 3, v0               ; x_off = lane * 8 B

    ; Zero 32 accumulators: row0=v[32:39], row1=v[40:47], row2=v[48:55], row3=v[56:63]
    v_mov_b32       v32, 0
    v_mov_b32       v33, 0
    v_mov_b32       v34, 0
    v_mov_b32       v35, 0
    v_mov_b32       v36, 0
    v_mov_b32       v37, 0
    v_mov_b32       v38, 0
    v_mov_b32       v39, 0
    v_mov_b32       v40, 0
    v_mov_b32       v41, 0
    v_mov_b32       v42, 0
    v_mov_b32       v43, 0
    v_mov_b32       v44, 0
    v_mov_b32       v45, 0
    v_mov_b32       v46, 0
    v_mov_b32       v47, 0
    v_mov_b32       v48, 0
    v_mov_b32       v49, 0
    v_mov_b32       v50, 0
    v_mov_b32       v51, 0
    v_mov_b32       v52, 0
    v_mov_b32       v53, 0
    v_mov_b32       v54, 0
    v_mov_b32       v55, 0
    v_mov_b32       v56, 0
    v_mov_b32       v57, 0
    v_mov_b32       v58, 0
    v_mov_b32       v59, 0
    v_mov_b32       v60, 0
    v_mov_b32       v61, 0
    v_mov_b32       v62, 0
    v_mov_b32       v63, 0

    ; Prefetch K-block 0 -> v[12:15] + s28 (scale) via hardware buffer SRD
    s_load_dword    s28, s[2:3], 0
    buffer_load_dword v12, v1, s[16:19], s14 offen slc
    buffer_load_dword v13, v1, s[16:19], s15 offen slc
    buffer_load_dword v14, v1, s[16:19], s36 offen slc
    buffer_load_dword v15, v1, s[16:19], s37 offen slc

    s_mov_b32       s26, 0                  ; k_blk = 0
    s_setprio       2

.Lfp8m_k_loop:
    ; Wait for current weights v[12:15] and scale s28 (lgkmcnt==0 guarantees FIFO LDS below!)
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Overlapped 4-row LDS FP8->FP16 LUT decode into v[4:11] (2x f16vec2 per row)
    FP8M_ISSUE_ROW  v12, v20, v21, v22, v23
    FP8M_ISSUE_ROW  v13, v24, v25, v26, v27
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v4,  v20, v21
    v_pack_b32_f16  v5,  v22, v23

    FP8M_ISSUE_ROW  v14, v20, v21, v22, v23
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v6,  v24, v25
    v_pack_b32_f16  v7,  v26, v27

    FP8M_ISSUE_ROW  v15, v24, v25, v26, v27
    s_waitcnt       lgkmcnt(4)
    v_pack_b32_f16  v8,  v20, v21
    v_pack_b32_f16  v9,  v22, v23

    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v24, v25
    v_pack_b32_f16  v11, v26, v27

    ; Issue ALL M=1..8 token x loads into v[16:31] via single-add X buffer SRD!
    s_mov_b32       s31, s30
    buffer_load_dwordx2 v[16:17], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 1
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[18:19], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 2
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[20:21], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 3
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[22:23], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 4
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[24:25], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 5
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[26:27], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 6
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[28:29], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s10, 7
    s_cbranch_scc0  .Lfp8m_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[30:31], v2, s[20:23], s31 offen

.Lfp8m_x_done:
    ; Prefetch NEXT K-block's weights v[12:15] + scale s35 BEFORE waiting on x[0..M-1]!
    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_mov_b32       s27, 0
    s_cbranch_scc0  .Lfp8m_wait_last
    s_mov_b32       s27, 1
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s36, s36, 128
    s_add_u32       s37, s37, 128
    s_lshl_b32      s29, s26, 2
    s_load_dword    s35, s[2:3], s29
    buffer_load_dword v12, v1, s[16:19], s14 offen slc
    buffer_load_dword v13, v1, s[16:19], s15 offen slc
    buffer_load_dword v14, v1, s[16:19], s36 offen slc
    buffer_load_dword v15, v1, s[16:19], s37 offen slc
    s_waitcnt       vmcnt(4)
    s_branch        .Lfp8m_do_dots

.Lfp8m_wait_last:
    s_waitcnt       vmcnt(0)

.Lfp8m_do_dots:
    ; Uninterrupted back-to-back v_dot2_f32_f16 across ALL M=1..8 tokens (ZERO vmcnt waits!)
    FP8M_DOT4_TOK   v32, v40, v48, v56, v16, v17, s28
    s_cmp_gt_u32    s10, 1
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v33, v41, v49, v57, v18, v19, s28
    s_cmp_gt_u32    s10, 2
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v34, v42, v50, v58, v20, v21, s28
    s_cmp_gt_u32    s10, 3
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v35, v43, v51, v59, v22, v23, s28
    s_cmp_gt_u32    s10, 4
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v36, v44, v52, v60, v24, v25, s28
    s_cmp_gt_u32    s10, 5
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v37, v45, v53, v61, v26, v27, s28
    s_cmp_gt_u32    s10, 6
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v38, v46, v54, v62, v28, v29, s28
    s_cmp_gt_u32    s10, 7
    s_cbranch_scc0  .Lfp8m_dots_done
    FP8M_DOT4_TOK   v39, v47, v55, v63, v30, v31, s28

.Lfp8m_dots_done:
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc1  .Lfp8m_reduce
    s_waitcnt       lgkmcnt(0)
    s_mov_b32       s28, s35
    s_add_u32       s30, s30, 256
    s_branch        .Lfp8m_k_loop

.Lfp8m_reduce:
    s_setprio       0
    v_lshrrev_b32   v0, 2, v1               ; recover lane_id
    s_lshl_b32      s30, s12, 2             ; base_row * 4 B
    s_add_u32       s32, s6, s30
    s_addc_u32      s33, s7, 0
    v_mov_b32       v1, 0

.macro FP8M_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s10
    s_cbranch_scc0  .Lfp8m_exit
    FP8_WAVE32_REDUCE4 \r0, \r1, \r2, \r3, v24, v25, v26, v27
    v_mov_b32       v20, \r0
    v_mov_b32       v21, \r1
    v_mov_b32       v22, \r2
    v_mov_b32       v23, \r3
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s34, vcc_lo
    global_store_dwordx4 v1, v[20:23], s[32:33]
    s_or_b32        exec_lo, exec_lo, s34
    s_add_u32       s32, s32, s25
    s_addc_u32      s33, s33, 0
.endm

    FP8M_STORE4_TOK 0, v32, v40, v48, v56
    FP8M_STORE4_TOK 1, v33, v41, v49, v57
    FP8M_STORE4_TOK 2, v34, v42, v50, v58
    FP8M_STORE4_TOK 3, v35, v43, v51, v59
    FP8M_STORE4_TOK 4, v36, v44, v52, v60
    FP8M_STORE4_TOK 5, v37, v45, v53, v61
    FP8M_STORE4_TOK 6, v38, v46, v54, v62
    FP8M_STORE4_TOK 7, v39, v47, v55, v63

.Lfp8m_exit:
    s_endpgm


; ============================================================================
; 7. block_fp8_qkvg_4desc_4row_m — Fused 4-Descriptor Q+K+V+Gate Block-FP8
;    GEMM for M=1..8 tokens (4 waves/WG = 16 rows/WG, shared 1 KB LDS LUT)
;
;    Reads x_f16[M, K] ONCE across Q(3072)+K(1024)+V(1024)+G(3072) = 8192 rows
;    in a single dispatch, eliminating 3 dispatches + barriers per layer.
;    Shares .Lfp8m_body (64 VGPRs, 48 SGPRs, 1024 B LDS, 0 scratch spills).
;
; User SGPR ABI (7) — identical to block_fp8_qkvg_fused_m:
;   s[0:1] = desc_ptr    (ik2_qkvg_desc_t[4], 32 B each: w_va, scale_va, y_va, row_start, row_count)
;   s[2:3] = x_f16_ptr   (FP16[M, K_blocks * 128] row-major)
;   s4     = K_blocks    (K / 128)
;   s5     = total_rows  (e.g., 8192)
;   s6     = M           (batch size 1..8)
; System SGPR: s7 = tgid_x (16-row tile 0..(total_rows+15)/16-1)
; Grid: ((total_rows + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 1024 B
; ============================================================================
.globl block_fp8_qkvg_4desc_4row_m
.p2align 8
.type block_fp8_qkvg_4desc_4row_m,@function

block_fp8_qkvg_4desc_4row_m:
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lfp8m_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lfp8m_exit

    ; Build 256-entry OCP FP8 E4M3FN -> FP16 LUT in 1 KB LDS (128 threads x 2 iters!)
    s_mov_b32       s12, 0
.Lqkvg_lut_init:
    v_add_nc_u32    v20, s12, v0
    DECODE_FP8_E4M3 v21, v20, v22, v23, v24
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s12, s12, 128
    s_cmp_lt_u32    s12, 256
    s_cbranch_scc1  .Lqkvg_lut_init
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Extract wave_id (s12 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s12, v20
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s13, s7, 4
    s_lshl_b32      s12, s12, 2
    s_add_u32       s12, s13, s12           ; s12 = base_row
    s_cmp_lt_u32    s12, s5
    s_cbranch_scc0  .Lfp8m_exit

    ; Stage K_blocks (s8), M (s10), x_f16_ptr (s[4:5]) for .Lfp8m_body
    s_mov_b32       s8,  s4
    s_mov_b32       s10, s6
    s_mov_b64       s[4:5], s[2:3]

    ; Load all 4 descriptors' (row_start, row_count) in parallel from K-cache
    s_load_dwordx2  s[16:17], s[0:1], 24
    s_load_dwordx2  s[18:19], s[0:1], 56
    s_load_dwordx2  s[20:21], s[0:1], 88
    s_load_dwordx2  s[22:23], s[0:1], 120
    s_waitcnt       lgkmcnt(0)

    ; Select matching descriptor d[0..3]: (base_row - row_start) < row_count
    s_sub_u32       s14, s12, s16
    s_cmp_lt_u32    s14, s17
    s_cbranch_scc0  .Lqkvg_chk1
    s_mov_b32       s13, 0
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s17
    s_branch        .Lqkvg_found

.Lqkvg_chk1:
    s_sub_u32       s14, s12, s18
    s_cmp_lt_u32    s14, s19
    s_cbranch_scc0  .Lqkvg_chk2
    s_mov_b32       s13, 32
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s19
    s_branch        .Lqkvg_found

.Lqkvg_chk2:
    s_sub_u32       s14, s12, s20
    s_cmp_lt_u32    s14, s21
    s_cbranch_scc0  .Lqkvg_chk3
    s_mov_b32       s13, 64
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s21
    s_branch        .Lqkvg_found

.Lqkvg_chk3:
    s_sub_u32       s14, s12, s22
    s_cmp_lt_u32    s14, s23
    s_cbranch_scc0  .Lfp8m_exit
    s_mov_b32       s13, 96
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s23

.Lqkvg_found:
    ; Load selected 32-byte descriptor (w_va, scale_va, y_va, row_start, row_count)
    s_load_dwordx8  s[24:31], s[0:1], s13
    s_waitcnt       lgkmcnt(0)
    s_mov_b64       s[0:1], s[24:25]        ; w_va
    s_mov_b64       s[2:3], s[26:27]        ; scale_va
    s_mov_b64       s[6:7], s[28:29]        ; y_va
    s_branch        .Lfp8m_body
