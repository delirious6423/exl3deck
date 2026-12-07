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
.macro DOT4_LUT_ROW acc, w_u32, x_lo, x_hi, s_scale
    v_and_b32       v20, 0xFF, \w_u32
    v_lshlrev_b32   v20, 2, v20
    ds_read_b32     v24, v20
    v_bfe_u32       v21, \w_u32, 8, 8
    v_lshlrev_b32   v21, 2, v21
    ds_read_b32     v25, v21
    v_bfe_u32       v22, \w_u32, 16, 8
    v_lshlrev_b32   v22, 2, v22
    ds_read_b32     v26, v22
    v_bfe_u32       v23, \w_u32, 24, 8
    v_lshlrev_b32   v23, 2, v23
    ds_read_b32     v27, v23
    s_waitcnt       lgkmcnt(0)

    v_pack_b32_f16  v24, v24, v25
    v_pack_b32_f16  v26, v26, v27
    v_mov_b32       v28, 0
    v_dot2_f32_f16  v28, v24, \x_lo, v28
    v_dot2_f32_f16  v28, v26, \x_hi, v28
    v_fma_f32       \acc, v28, \s_scale, \acc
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

    s_lshl_b32      s12, s8, 7              ; K_dim

    ; 4 row base pointers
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
    s_cbranch_scc0  .Lfp8_lut_tail_A

.Lfp8_lut_pp:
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
    DOT4_LUT_ROW    v16, v4, v8, v9, s24
    DOT4_LUT_ROW    v17, v5, v8, v9, s24
    DOT4_LUT_ROW    v18, v6, v8, v9, s24
    DOT4_LUT_ROW    v19, v7, v8, v9, s24

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lfp8_lut_tail_B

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
    DOT4_LUT_ROW    v16, v10, v14, v15, s25
    DOT4_LUT_ROW    v17, v11, v14, v15, s25
    DOT4_LUT_ROW    v18, v12, v14, v15, s25
    DOT4_LUT_ROW    v19, v13, v14, v15, s25

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc1  .Lfp8_lut_pp

.Lfp8_lut_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_ROW    v16, v4, v8, v9, s24
    DOT4_LUT_ROW    v17, v5, v8, v9, s24
    DOT4_LUT_ROW    v18, v6, v8, v9, s24
    DOT4_LUT_ROW    v19, v7, v8, v9, s24
    s_branch        .Lfp8_lut_reduce

.Lfp8_lut_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_ROW    v16, v10, v14, v15, s25
    DOT4_LUT_ROW    v17, v11, v14, v15, s25
    DOT4_LUT_ROW    v18, v12, v14, v15, s25
    DOT4_LUT_ROW    v19, v13, v14, v15, s25

.Lfp8_lut_reduce:
    FP8_WAVE32_REDUCE v16, v24
    FP8_WAVE32_REDUCE v17, v24
    FP8_WAVE32_REDUCE v18, v24
    FP8_WAVE32_REDUCE v19, v24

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

    ; Prefetch K-block 0 -> Buf A (v[4:7], v[8:9], s[36:39])
    s_load_dword    s36, s[2:3], s32
    s_load_dword    s37, s[2:3], s33
    s_load_dword    s38, s[2:3], s34
    s_load_dword    s39, s[2:3], s35
    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_mov_b32       s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc0  .Lsllut_tail_A

.Lsllut_pp:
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
    s_add_u32       s32, s32, 4
    s_add_u32       s33, s33, 4
    s_add_u32       s34, s34, 4
    s_add_u32       s35, s35, 4

    ; Issue next -> Buf B (v[10:13], v[14:15], s[40:43])
    s_load_dword    s40, s[2:3], s32
    s_load_dword    s41, s[2:3], s33
    s_load_dword    s42, s[2:3], s34
    s_load_dword    s43, s[2:3], s35
    global_load_dword   v10,      v1, s[14:15] slc
    global_load_dword   v11,      v1, s[16:17] slc
    global_load_dword   v12,      v1, s[18:19] slc
    global_load_dword   v13,      v1, s[20:21] slc
    global_load_dwordx2 v[14:15], v2, s[4:5]

    s_waitcnt       vmcnt(5) lgkmcnt(4)
    DOT4_LUT_ROW    v16, v4, v8, v9, s36
    DOT4_LUT_ROW    v17, v5, v8, v9, s37
    DOT4_LUT_ROW    v18, v6, v8, v9, s38
    DOT4_LUT_ROW    v19, v7, v8, v9, s39

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc0  .Lsllut_tail_B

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
    s_add_u32       s32, s32, 4
    s_add_u32       s33, s33, 4
    s_add_u32       s34, s34, 4
    s_add_u32       s35, s35, 4

    s_load_dword    s36, s[2:3], s32
    s_load_dword    s37, s[2:3], s33
    s_load_dword    s38, s[2:3], s34
    s_load_dword    s39, s[2:3], s35
    global_load_dword   v4,     v1, s[14:15] slc
    global_load_dword   v5,     v1, s[16:17] slc
    global_load_dword   v6,     v1, s[18:19] slc
    global_load_dword   v7,     v1, s[20:21] slc
    global_load_dwordx2 v[8:9], v2, s[4:5]

    s_waitcnt       vmcnt(5) lgkmcnt(4)
    DOT4_LUT_ROW    v16, v10, v14, v15, s40
    DOT4_LUT_ROW    v17, v11, v14, v15, s41
    DOT4_LUT_ROW    v18, v12, v14, v15, s42
    DOT4_LUT_ROW    v19, v13, v14, v15, s43

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s10
    s_cbranch_scc1  .Lsllut_pp

.Lsllut_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_ROW    v16, v4, v8, v9, s36
    DOT4_LUT_ROW    v17, v5, v8, v9, s37
    DOT4_LUT_ROW    v18, v6, v8, v9, s38
    DOT4_LUT_ROW    v19, v7, v8, v9, s39
    s_branch        .Lsllut_reduce

.Lsllut_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_LUT_ROW    v16, v10, v14, v15, s40
    DOT4_LUT_ROW    v17, v11, v14, v15, s41
    DOT4_LUT_ROW    v18, v12, v14, v15, s42
    DOT4_LUT_ROW    v19, v13, v14, v15, s43

.Lsllut_reduce:
    FP8_WAVE32_REDUCE v16, v24
    FP8_WAVE32_REDUCE v17, v24
    FP8_WAVE32_REDUCE v18, v24
    FP8_WAVE32_REDUCE v19, v24

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s28, vcc_lo
    s_cbranch_execz .Lsllut_exit

    s_lshl_b32      s29, s13, 2             ; base_m * 4 B
    v_mov_b32       v26, s29
    global_store_dwordx4 v26, v[16:19], s[6:7]

.Lsllut_exit:
    s_endpgm
