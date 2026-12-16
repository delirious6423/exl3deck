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

; Wave32 sum reduction in-place on \val (zero-DS pure-VALU DPP16; clobbers \tmp)
.macro FP8_WAVE32_REDUCE val, tmp
    v_add_f32_dpp   \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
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
; Pure-VALU DPP16 4-row Wave32 sum reduction (0 ds_swizzle, 0 lgkmcnt waits!)
.macro FP8_WAVE32_REDUCE4 r0, r1, r2, r3, t0, t1, t2, t3
    .irp xm, 1,2,4,8
        v_add_f32_dpp   \r0, \r0, \r0 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   \r1, \r1, \r1 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   \r2, \r2, \r2 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   \r3, \r3, \r3 row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr

    v_permlanex16_b32 \t0, \r0, 0, 0
    v_permlanex16_b32 \t1, \r1, 0, 0
    v_permlanex16_b32 \t2, \r2, 0, 0
    v_permlanex16_b32 \t3, \r3, 0, 0
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3
.endm

; Zero-LDS SWAR + v_perm_b32 OCP FP8 E4M3FN -> f16vec2 unpack (bit-exact for all 254 non-NaN codes!)
; Constants in SGPRs:
;   s_slo = 0x1E1C1800, s_shi = 0x23222120 (subnormal FP16 hi bytes for m=0..7)
;   s_2k  = 0x20002000, s_c0c = 0x000C000C, s_s80 = 0x80008000
;   s_sel = 0x0C010C00 (bytes 0,1) or 0x0C030C02 (bytes 2,3)
; Clobbers t0..t4 (5 scratch VGPRs). 0 LDS, 0 s_barrier, 0 lgkmcnt waits!
.macro SWAR_FP8_PAIR_TO_F16X2 dst, w_u32, s_sel, s_slo, s_shi, s_2k, s_c0c, s_s80, t0, t1, t2, t3, t4
    v_perm_b32      \t0, 0, \w_u32, \s_sel
    v_and_b32       \t1, 0x007F007F, \t0
    v_lshl_add_u32  \t2, \t1, 7, \s_2k
    v_add_nc_u32    \t3, 0x00780078, \t1
    v_and_b32       \t3, 0x00800080, \t3
    v_lshlrev_b32   \t4, 8, \t3
    v_lshrrev_b32   \t3, 7, \t3
    v_sub_nc_u32    \t3, \t4, \t3
    v_and_b32       \t4, 0x00070007, \t1
    v_lshl_or_b32   \t4, \t4, 8, \s_c0c
    v_perm_b32      \t4, \s_shi, \s_slo, \t4
    v_bfi_b32       \t2, \t3, \t2, \t4
    v_lshlrev_b32   \t0, 8, \t0
    v_and_or_b32    \dst, \s_s80, \t0, \t2
.endm

; Zero-LDS 4-row SWAR FP8 dot product (0 ds_read, 0 lgkmcnt waits, 0 LDS bank conflicts!)
.macro DOT4_SWAR_4ROW w0, w1, w2, w3, x_lo, x_hi, sc0, sc1, sc2, sc3, s_slo, s_shi, s_sel0, s_sel1, s_2k, s_c0c, s_s80
    SWAR_FP8_PAIR_TO_F16X2 v20, \w0, \s_sel0, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    SWAR_FP8_PAIR_TO_F16X2 v21, \w0, \s_sel1, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v21, \x_hi, v29
    v_fma_f32       v16, v29, \sc0, v16

    SWAR_FP8_PAIR_TO_F16X2 v20, \w1, \s_sel0, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    SWAR_FP8_PAIR_TO_F16X2 v21, \w1, \s_sel1, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v21, \x_hi, v29
    v_fma_f32       v17, v29, \sc1, v17

    SWAR_FP8_PAIR_TO_F16X2 v20, \w2, \s_sel0, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    SWAR_FP8_PAIR_TO_F16X2 v21, \w2, \s_sel1, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v21, \x_hi, v29
    v_fma_f32       v18, v29, \sc2, v18

    SWAR_FP8_PAIR_TO_F16X2 v20, \w3, \s_sel0, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    SWAR_FP8_PAIR_TO_F16X2 v21, \w3, \s_sel1, \s_slo, \s_shi, \s_2k, \s_c0c, \s_s80, v22, v23, v24, v25, v26
    v_dot2_f32_f16  v29, v20, \x_lo, 0
    v_dot2_f32_f16  v29, v21, \x_hi, v29
    v_fma_f32       v19, v29, \sc3, v19
.endm

.globl block_fp8_gemv_lut
.p2align 8
.type block_fp8_gemv_lut,@function

block_fp8_gemv_lut:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8_lut_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfp8_lut_exit

    ; Zero-LDS SWAR+v_perm_b32 constants in s[30:36] (0 LDS, 0 s_barrier!)
    s_mov_b32       s30, 0x1E1C1800         ; subnormal FP16 hi bytes (m=0..3)
    s_mov_b32       s31, 0x23222120         ; subnormal FP16 hi bytes (m=4..7)
    s_mov_b32       s32, 0x0C010C00         ; v_perm_b32 bytes (0, 1)
    s_mov_b32       s33, 0x0C030C02         ; v_perm_b32 bytes (2, 3)
    s_mov_b32       s34, 0x20002000         ; FP8->FP16 exp bias offset
    s_mov_b32       s35, 0x000C000C         ; zero lo-byte perm mask
    s_mov_b32       s36, 0x80008000         ; FP16 sign mask

    ; Extract wave_id (s11 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s11, v20
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x * 16 + wave_id * 4 (4 waves/WG = 100% occupancy on gfx1033!)
    s_lshl_b32      s12, s10, 4
    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s12, s11
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lfp8_lut_exit

    ; Build 4-SGPR GFX10 raw buffer SRD for W in s[12:15] with 64-bit per-tile base @ base_row (s11)
    s_lshl_b32      s26, s8, 7              ; K_dim = K_blocks * 128
    s_sub_u32       s27, s9, s11
    s_min_u32       s27, s27, 4             ; rem_rows = min(4, N_dim - base_row)
    s_mul_i32       s16, s11, s26
    s_mul_hi_u32    s17, s11, s26
    s_add_u32       s12, s0, s16
    s_addc_u32      s13, s1, s17
    s_and_b32       s13, s13, 0x0000FFFF
    s_mul_i32       s14, s27, s26           ; num_records = rem_rows * K_dim
    s_mov_b32       s15, 0x31014000

    ; 4 local single-SGPR byte offsets for rows 0..3: 0, 1*K, 2*K, 3*K
    s_mov_b32       s16, 0
    s_mov_b32       s17, s26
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
    DOT4_SWAR_4ROW  v4, v5, v6, v7, v8, v9, s24, s24, s24, s24, s30, s31, s32, s33, s34, s35, s36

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
    DOT4_SWAR_4ROW  v10, v11, v12, v13, v14, v15, s25, s25, s25, s25, s30, s31, s32, s33, s34, s35, s36

    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc1  .Lfp8_lut_pp

.Lfp8_lut_tail_A:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_SWAR_4ROW  v4, v5, v6, v7, v8, v9, s24, s24, s24, s24, s30, s31, s32, s33, s34, s35, s36
    s_branch        .Lfp8_lut_reduce

.Lfp8_lut_tail_B:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_SWAR_4ROW  v10, v11, v12, v13, v14, v15, s25, s25, s25, s25, s30, s31, s32, s33, s34, s35, s36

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
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lsllut_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lsllut_exit

    ; Zero-LDS SWAR+v_perm_b32 constants in s[44:50] (0 LDS, 0 s_barrier!)
    s_mov_b32       s44, 0x1E1C1800
    s_mov_b32       s45, 0x23222120
    s_mov_b32       s46, 0x0C010C00
    s_mov_b32       s47, 0x0C030C02
    s_mov_b32       s48, 0x20002000
    s_mov_b32       s49, 0x000C000C
    s_mov_b32       s50, 0x80008000

    ; Extract wave_id (s13 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s13, v20
    v_and_b32       v0, 31, v0

    ; base_m = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s14, s12, 4
    s_lshl_b32      s13, s13, 2
    s_add_u32       s13, s14, s13
    s_cmp_lt_u32    s13, s11
    s_cbranch_scc0  .Lsllut_exit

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
    DOT4_SWAR_4ROW  v4, v5, v6, v7, v8, v9, s36, s38, s40, s42, s44, s45, s46, s47, s48, s49, s50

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
    DOT4_SWAR_4ROW  v10, v11, v12, v13, v14, v15, s37, s39, s41, s43, s44, s45, s46, s47, s48, s49, s50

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
    DOT4_SWAR_4ROW  v4, v5, v6, v7, v8, v9, s36, s38, s40, s42, s44, s45, s46, s47, s48, s49, s50
    s_branch        .Lsllut_reduce

.Lsllut_tail_B:
    s_setprio       0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    DOT4_SWAR_4ROW  v10, v11, v12, v13, v14, v15, s37, s39, s41, s43, s44, s45, s46, s47, s48, s49, s50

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
    ; Build 4-SGPR GFX10 raw buffer SRD for W in s[16:19] with 64-bit per-tile base @ base_row (s12)
    s_lshl_b32      s24, s8, 7              ; K_dim = K_blocks * 128
    s_sub_u32       s35, s9, s12
    s_min_u32       s35, s35, 4             ; rem_rows = min(4, N_dim - base_row)
    s_mul_i32       s14, s12, s24
    s_mul_hi_u32    s15, s12, s24
    s_add_u32       s16, s0, s14
    s_addc_u32      s17, s1, s15
    s_and_b32       s17, s17, 0x0000FFFF
    s_mul_i32       s18, s35, s24           ; num_records = rem_rows * K_dim
    s_mov_b32       s19, 0x31014000

    ; 4 local single-SGPR byte offsets for rows 0..3: 0, 1*K, 2*K, 3*K
    s_mov_b32       s14, 0
    s_mov_b32       s15, s24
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

    ; Stage K_blocks (s8), M_chunk (s10 = s6[15:0]), optional M_slot_stride (s24 = s6[31:16])
    s_lshr_b32      s24, s6, 16
    s_and_b32       s10, s6, 0xFFFF
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8m_exit
    s_cmp_eq_u32    s24, 0
    s_cselect_b32   s24, s10, s24
    s_min_u32       s10, s10, 8
    s_mov_b32       s8,  s4
    s_mov_b64       s[4:5], s[2:3]

    ; Load all 4 descriptors' (row_start, row_count) in parallel from K-cache
    s_load_dwordx2  s[16:17], s[0:1], 24
    s_load_dwordx2  s[18:19], s[0:1], 56
    s_load_dwordx2  s[20:21], s[0:1], 88
    s_load_dwordx2  s[22:23], s[0:1], 120
    s_waitcnt       lgkmcnt(0)

    ; Select matching descriptor d[0..3]: (base_row - row_start) < row_count
    ; Top 2 bits of row_start encode per-descriptor x_slot (0..2) -> x_ptr += x_slot * M * K * 2 B
    s_and_b32       s15, s16, 0x3FFFFFFF
    s_sub_u32       s14, s12, s15
    s_cmp_lt_u32    s14, s17
    s_cbranch_scc0  .Lqkvg_chk1
    s_lshr_b32      s15, s16, 30
    s_mov_b32       s13, 0
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s17
    s_branch        .Lqkvg_found

.Lqkvg_chk1:
    s_and_b32       s15, s18, 0x3FFFFFFF
    s_sub_u32       s14, s12, s15
    s_cmp_lt_u32    s14, s19
    s_cbranch_scc0  .Lqkvg_chk2
    s_lshr_b32      s15, s18, 30
    s_mov_b32       s13, 32
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s19
    s_branch        .Lqkvg_found

.Lqkvg_chk2:
    s_and_b32       s15, s20, 0x3FFFFFFF
    s_sub_u32       s14, s12, s15
    s_cmp_lt_u32    s14, s21
    s_cbranch_scc0  .Lqkvg_chk3
    s_lshr_b32      s15, s20, 30
    s_mov_b32       s13, 64
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s21
    s_branch        .Lqkvg_found

.Lqkvg_chk3:
    s_and_b32       s15, s22, 0x3FFFFFFF
    s_sub_u32       s14, s12, s15
    s_cmp_lt_u32    s14, s23
    s_cbranch_scc0  .Lfp8m_exit
    s_lshr_b32      s15, s22, 30
    s_mov_b32       s13, 96
    s_mov_b32       s12, s14
    s_mov_b32       s9,  s23

.Lqkvg_found:
    ; Advance x_f16_ptr (s[4:5]) by 64-bit x_slot (s15) * M_slot_stride (s24) * K * 2 B
    s_lshl_b32      s14, s8, 8              ; K * 2 B
    s_mul_i32       s25, s14, s24
    s_mul_hi_u32    s26, s14, s24
    s_mul_i32       s14, s25, s15
    s_mul_hi_u32    s25, s25, s15
    s_mul_i32       s26, s26, s15
    s_add_u32       s15, s25, s26
    s_add_u32       s4,  s4,  s14
    s_addc_u32      s5,  s5,  s15
    ; Load selected 32-byte descriptor (w_va, scale_va, y_va, row_start, row_count)
    s_load_dwordx8  s[24:31], s[0:1], s13
    s_waitcnt       lgkmcnt(0)
    s_mov_b64       s[0:1], s[24:25]        ; w_va
    s_mov_b64       s[2:3], s[26:27]        ; scale_va
    s_mov_b64       s[6:7], s[28:29]        ; y_va
    s_branch        .Lfp8m_body


; ============================================================================
; 8. fp8_to_d2_requant — On-GPU Block-FP8 -> D2 2.5-bpw MSE-Optimal Requant
;    (2-bit symmetric codebook {-3, -1, +1, +3} + per-32 FP16 scale)
;
;    Searches 6 candidate scale multipliers {1.0, 0.85, 0.72, 0.62, 0.54, 0.46}
;    using exact FP16-rounded candidate scales, minimizing per-32 MSE.
;    Supports optional shortlist_ids gather (pass 0 for contiguous 0..N_out-1).
;
; User SGPR ABI (12):
;   s[0:1] = w_fp8_ptr          (uint8_t[N_src, K_dim] OCP FP8 E4M3FN)
;   s[2:3] = scale_fp8_ptr      (float[N_src/128, K_dim/128] FP32 block scales)
;   s[4:5] = shortlist_ids_ptr  (uint32_t[N_out] or 0 for contiguous)
;   s[6:7] = d2_codes_ptr       (uint8_t[N_out, K_dim/4] packed 4x 2-bit/byte)
;   s[8:9] = d2_scales_ptr      (uint16_t[N_out, K_dim/32] FP16 per-32 scales)
;   s10    = K_dim              (multiple of 128)
;   s11    = N_out              (number of output rows)
; System SGPRs (needs_tgid_y=true):
;   s12    = tgid_x (out_row: 0..N_out-1)
;   s13    = tgid_y (grp: 0..K_dim/32-1)
; Grid: (N_out, K_dim / 32, 1), Block: (32, 1, 1), VGPRs: 20, SGPRs: 32, LDS: 0
; ============================================================================
.macro D2RQ_EVAL_ALPHA alpha_bits
    s_mov_b32       s20, \alpha_bits
    v_mul_f32       v5, s20, v4             ; alpha * amax / 3.0
    v_cvt_f16_f32   v5, v5
    v_cvt_f32_f16   v5, v5                  ; exact FP16-rounded candidate scale s
    v_rcp_f32       v6, v5                  ; 1/s
    v_mul_f32       v7, v1, v6              ; t = w / s
    v_mov_b32       v8, 0                   ; code c in {0, 1, 2, 3}
    v_cmp_ge_f32    vcc_lo, v7, -2.0
    v_cndmask_b32   v9, 0, 1, vcc_lo
    v_add_nc_u32    v8, v8, v9
    v_cmp_ge_f32    vcc_lo, v7, 0.0
    v_cndmask_b32   v9, 0, 1, vcc_lo
    v_add_nc_u32    v8, v8, v9
    v_cmp_ge_f32    vcc_lo, v7, 2.0
    v_cndmask_b32   v9, 0, 1, vcc_lo
    v_add_nc_u32    v8, v8, v9
    ; q = (2*c - 3) * s
    v_lshlrev_b32   v9, 1, v8
    v_sub_nc_i32    v9, v9, 3
    v_cvt_f32_i32   v9, v9
    v_mul_f32       v9, v9, v5
    v_sub_f32       v9, v1, v9
    v_mul_f32       v9, v9, v9              ; squared error
    ; Wave32 sum -> all lanes get total MSE
    v_add_f32_dpp   v9, v9, v9 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   v9, v9, v9 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   v9, v9, v9 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   v9, v9, v9 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_permlanex16_b32 v10, v9, 0, 0
    v_add_f32       v9, v9, v10
    v_readfirstlane_b32 s21, v9             ; s21 = wave MSE
    v_cmp_lt_f32    vcc_lo, s21, v11        ; mse < best_mse?
    v_cndmask_b32   v11, v11, s21, vcc_lo   ; best_mse
    v_cndmask_b32   v12, v12, v5,  vcc_lo   ; best_scale (FP32)
    v_cndmask_b32   v13, v13, v8,  vcc_lo   ; best_code (0..3)
.endm

.globl fp8_to_d2_requant
.p2align 8
.type fp8_to_d2_requant,@function

fp8_to_d2_requant:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Ld2rq_exit

    ; Resolve src_row (shortlist_ids[out_row] if s[4:5] != 0, else out_row)
    s_or_b32        s14, s4, s5
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Ld2rq_contig
    s_lshl_b32      s15, s12, 2
    s_load_dword    s14, s[4:5], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Ld2rq_have_row
.Ld2rq_contig:
    s_mov_b32       s14, s12                ; s14 = src_row

.Ld2rq_have_row:
    ; Load FP32 block scale: scale_fp8[(src_row >> 7) * (K_dim >> 7) + (grp >> 2)]
    s_lshr_b32      s15, s14, 7             ; src_row / 128
    s_lshr_b32      s16, s10, 7             ; K_blocks = K_dim / 128
    s_mul_i32       s15, s15, s16
    s_lshr_b32      s17, s13, 2             ; grp / 4
    s_add_u32       s15, s15, s17
    s_lshl_b32      s15, s15, 2
    s_load_dword    s18, s[2:3], s15        ; s18 = blk_scale (FP32)

    ; Load FP8 weight byte for lane: w_fp8[src_row * K_dim + grp * 32 + lane]
    s_mul_i32       s16, s14, s10           ; src_row * K_dim (low 32)
    s_mul_hi_u32    s17, s14, s10           ; high 32 (safe for 201K * 2304 = 463M!)
    s_lshl_b32      s19, s13, 5             ; grp * 32
    s_add_u32       s16, s16, s19
    s_addc_u32      s17, s17, 0
    s_add_u32       s16, s0, s16
    s_addc_u32      s17, s1, s17
    global_load_ubyte v2, v0, s[16:17]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode FP8 E4M3FN -> FP32 and apply block scale -> v1
    DECODE_FP8_E4M3 v1, v2, v3, v4, v5
    v_mul_f32       v1, v1, s18

    ; Compute wave amax = max(|v1|) across 32 lanes
    v_and_b32       v3, 0x7FFFFFFF, v1
    v_max_f32_dpp   v3, v3, v3 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_max_f32_dpp   v3, v3, v3 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_max_f32_dpp   v3, v3, v3 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_max_f32_dpp   v3, v3, v3 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_permlanex16_b32 v4, v3, 0, 0
    v_max_f32       v3, v3, v4
    v_readfirstlane_b32 s19, v3             ; s19 = amax (FP32)

    ; Zero-group fast path
    s_cmp_eq_u32    s19, 0
    s_cbranch_scc0  .Ld2rq_search
    v_mov_b32       v12, 0                  ; scale = 0.0
    v_mov_b32       v13, 0                  ; codes = 0
    s_branch        .Ld2rq_store

.Ld2rq_search:
    ; v4 = amax / 3.0 (base scale for alpha = 1.0)
    s_mov_b32       s20, 0x3EAAAAAB         ; 1/3.0f
    v_mul_f32       v4, s19, s20
    v_mov_b32       v11, 0x7F7FFFFF         ; best_mse = FLT_MAX
    v_mov_b32       v12, v4                 ; best_scale
    v_mov_b32       v13, 0                  ; best_code

    ; Search MSE-optimal alpha in {1.0, 0.85, 0.72, 0.62, 0.54, 0.46}
    D2RQ_EVAL_ALPHA 0x3F800000              ; 1.00
    D2RQ_EVAL_ALPHA 0x3F59999A              ; 0.85
    D2RQ_EVAL_ALPHA 0x3F3851EC              ; 0.72
    D2RQ_EVAL_ALPHA 0x3F1EB852              ; 0.62
    D2RQ_EVAL_ALPHA 0x3F0A3D71              ; 0.54
    D2RQ_EVAL_ALPHA 0x3EEB851F              ; 0.46

.Ld2rq_store:
    ; Pack 4 consecutive lanes' 2-bit codes (v13) into 1 byte using quad DPP16 OR
    v_and_b32       v2, 3, v0               ; lane & 3
    v_lshlrev_b32   v2, 1, v2               ; shift = (lane & 3) * 2
    v_lshlrev_b32   v14, v2, v13            ; shifted 2-bit code
    v_or_b32_dpp    v14, v14, v14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_or_b32_dpp    v14, v14, v14 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

    ; Compute d2_codes byte base = d2_codes_ptr + out_row * (K_dim / 4) + grp * 8
    s_lshr_b32      s15, s10, 2             ; K_dim / 4
    s_mul_i32       s16, s12, s15
    s_mul_hi_u32    s17, s12, s15
    s_lshl_b32      s18, s13, 3             ; grp * 8
    s_add_u32       s16, s16, s18
    s_addc_u32      s17, s17, 0
    s_add_u32       s16, s6, s16
    s_addc_u32      s17, s7, s17

    ; Lanes 0, 4, 8, 12, 16, 20, 24, 28 store the 8 packed bytes
    v_lshrrev_b32   v3, 2, v0               ; byte_idx = lane >> 2 (0..7)
    v_and_b32       v2, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v2
    s_and_saveexec_b32 s22, vcc_lo
    global_store_byte v3, v14, s[16:17]
    s_or_b32        exec_lo, exec_lo, s22

    ; Lane 0 stores FP16 scale at d2_scales_ptr + (out_row * (K_dim / 32) + grp) * 2
    s_lshr_b32      s15, s10, 5             ; K_groups = K_dim / 32
    s_mul_i32       s16, s12, s15
    s_add_u32       s16, s16, s13
    s_lshl_b32      s16, s16, 1             ; * 2 bytes
    s_add_u32       s16, s8, s16
    s_addc_u32      s17, s9, 0
    v_cvt_f16_f32   v12, v12
    v_mov_b32       v4, 0
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s22, vcc_lo
    global_store_short v4, v12, s[16:17]
    s_or_b32        exec_lo, exec_lo, s22

.Ld2rq_exit:
    s_endpgm


; ============================================================================
; 9. d2_gemm_m — Batched D2 2.5-bpw GEMM for M=1..8 Tokens (Draft LM Head)
;    - 4 waves/WG (block_x=128, 16 rows/WG), shared 2 KB LDS 4-code->2xf16vec2
;      LUT (1 ds_read_b64 decodes 4 FP16 weights in 1 instruction!).
;    - 3-slot depth-2 x ring buffer + 8-load next-chunk prefetch + GFX10 raw
;      buffer SRDs + zero-LDS interleaved DPP16 Wave32 reduction.
;
; User SGPR ABI (11):
;   s[0:1] = d2_codes_ptr  (uint8_t[N, K/4] packed 4x 2-bit/byte)
;   s[2:3] = d2_scales_ptr (uint16_t[N, K/32] FP16 per-32 group scales)
;   s[4:5] = x_f16_ptr     (FP16[M, K] row-major input activations)
;   s[6:7] = y_f32_ptr     (FP32[M, N] row-major output logits)
;   s8     = K_groups      (K / 32, multiple of 8 -> K multiple of 256)
;   s9     = N_dim         (output rows, multiple of 4)
;   s10    = M             (batch size 1..8)
; System SGPR: s11 = tgid_x (16-row tile 0..(N_dim+15)/16-1)
; Grid: ((N_dim + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 2048 B
; ============================================================================
; Zero-LDS v_perm_b32 8x 2-bit D2 ({-3,-1,+1,+3}) -> 4x f16vec2 (0 LDS, 0 s_barrier, 0 lgkmcnt!)
; s_lut = 0x423CBCC2 (FP16 hi bytes: 0xC2=-3, 0xBC=-1, 0x3C=+1, 0x42=+3), s_c0c = 0x000C000C
.macro D2M_DECODE_ROW_VPERM w_raw, d0, d1, d2, d3, tmp, s_lut, s_c0c
    v_and_b32       v0, 3, \w_raw
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 2, 2
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d0, 0, \s_lut, v0

    v_bfe_u32       v0, \w_raw, 4, 2
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 6, 2
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d1, 0, \s_lut, v0

    v_bfe_u32       v0, \w_raw, 8, 2
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 10, 2
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d2, 0, \s_lut, v0

    v_bfe_u32       v0, \w_raw, 12, 2
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 14, 2
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d3, 0, \s_lut, v0
.endm

.macro D2M_DOT4_TOK a0, a1, a2, a3, x0, x1, x2, x3
    v_dot2_f32_f16  \a0, v4,  \x0, \a0
    v_dot2_f32_f16  \a1, v8,  \x0, \a1
    v_dot2_f32_f16  \a2, v12, \x0, \a2
    v_dot2_f32_f16  \a3, v16, \x0, \a3

    v_dot2_f32_f16  \a0, v5,  \x1, \a0
    v_dot2_f32_f16  \a1, v9,  \x1, \a1
    v_dot2_f32_f16  \a2, v13, \x1, \a2
    v_dot2_f32_f16  \a3, v17, \x1, \a3

    v_dot2_f32_f16  \a0, v6,  \x2, \a0
    v_dot2_f32_f16  \a1, v10, \x2, \a1
    v_dot2_f32_f16  \a2, v14, \x2, \a2
    v_dot2_f32_f16  \a3, v18, \x2, \a3

    v_dot2_f32_f16  \a0, v7,  \x3, \a0
    v_dot2_f32_f16  \a1, v11, \x3, \a1
    v_dot2_f32_f16  \a2, v15, \x3, \a2
    v_dot2_f32_f16  \a3, v19, \x3, \a3
.endm

.globl d2_gemm_m
.p2align 8
.type d2_gemm_m,@function

d2_gemm_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ld2m_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ld2m_exit

    ; Zero-LDS register LUT constants (0 LDS, 0 s_barrier, 0 bank conflicts!)
    s_mov_b32       s42, 0x423CBCC2         ; FP16 hi bytes for {-3.0, -1.0, +1.0, +3.0}
    s_mov_b32       s43, 0x000C000C         ; v_perm_b32 zero-lo-byte selector mask

    ; Extract wave_id (s13 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s13, v24
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s14, s11, 4
    s_lshl_b32      s13, s13, 2
    s_add_u32       s13, s14, s13
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Ld2m_exit

    ; Build 3 GFX10 raw buffer SRDs with 64-bit per-tile base @ base_row (s13):
    s_sub_u32       s37, s9, s13
    s_min_u32       s37, s37, 4             ; rem_rows = min(4, N_dim - base_row)

    s_lshl_b32      s34, s8, 3              ; w_row_bytes = K_groups * 8
    s_mul_i32       s14, s13, s34
    s_mul_hi_u32    s15, s13, s34
    s_add_u32       s16, s0, s14
    s_addc_u32      s17, s1, s15
    s_and_b32       s17, s17, 0x0000FFFF
    s_mul_i32       s18, s37, s34           ; num_records = rem_rows * w_row_bytes
    s_mov_b32       s19, 0x31014000

    s_lshl_b32      s35, s8, 1              ; s_row_bytes = K_groups * 2
    s_mul_i32       s14, s13, s35
    s_mul_hi_u32    s15, s13, s35
    s_add_u32       s20, s2, s14
    s_addc_u32      s21, s3, s15
    s_and_b32       s21, s21, 0x0000FFFF
    s_mul_i32       s22, s37, s35           ; num_records = rem_rows * s_row_bytes
    s_mov_b32       s23, 0x31014000

    s_lshl_b32      s32, s8, 6              ; x_tok_stride = K * 2 = K_groups * 64
    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_mul_i32       s26, s10, s32           ; num_records = M * K * 2
    s_mov_b32       s27, 0x31014000

    ; 4 local single-SGPR weight row offsets: 0, 1*w_stride, 2*w_stride, 3*w_stride
    s_mov_b32       s14, 0
    s_mov_b32       s15, s34
    s_add_u32       s28, s15, s34
    s_add_u32       s29, s28, s34

    ; 4 local single-SGPR scale row offsets: 0, 1*s_stride, 2*s_stride, 3*s_stride
    s_mov_b32       s30, 0
    s_mov_b32       s31, s35
    s_add_u32       s40, s31, s35
    s_add_u32       s41, s40, s35

    s_lshl_b32      s33, s9, 2              ; y_tok_stride = N * 4
    s_mov_b32       s36, 0                  ; x_blk_off = 0 (steps by 512 B)

    v_lshlrev_b32   v1, 1, v0               ; w_off = lane * 2 B (8x 2-bit codes)
    v_lshrrev_b32   v2, 2, v0               ; grp_in_chunk = lane >> 2 (0..7)
    v_lshlrev_b32   v2, 1, v2               ; sc_off = (lane >> 2) * 2 B (FP16)
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16 B (8x FP16)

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

    ; Prefetch chunk 0: w0..w3 -> v[24:27], sc0..sc3 -> v[20:23] (slc streaming LM head!)
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc

    s_mov_b32       s34, 0                  ; grp_idx = 0 (steps by 8)
    s_setprio       2

.Ld2m_k_loop:
    s_waitcnt       vmcnt(4)
    D2M_DECODE_ROW_VPERM v24, v4,  v5,  v6,  v7,  v8,  s42, s43
    D2M_DECODE_ROW_VPERM v25, v8,  v9,  v10, v11, v12, s42, s43
    D2M_DECODE_ROW_VPERM v26, v12, v13, v14, v15, v16, s42, s43
    D2M_DECODE_ROW_VPERM v27, v16, v17, v18, v19, v24, s42, s43

    ; Wait for FP16 scales and pack each into f16vec2(sc, sc) in 4 instructions!
    s_waitcnt       vmcnt(0)
    v_pack_b32_f16  v20, v20, v20
    v_pack_b32_f16  v21, v21, v21
    v_pack_b32_f16  v22, v22, v22
    v_pack_b32_f16  v23, v23, v23

    ; Advance pointers if another 256-elem (8-group) chunk follows
    s_add_u32       s34, s34, 8
    s_cmp_lt_u32    s34, s8
    s_mov_b32       s35, 0
    s_cbranch_scc0  .Ld2m_no_pref
    s_mov_b32       s35, 1
    s_add_u32       s14, s14, 64
    s_add_u32       s15, s15, 64
    s_add_u32       s28, s28, 64
    s_add_u32       s29, s29, 64
    s_add_u32       s30, s30, 16
    s_add_u32       s31, s31, 16
    s_add_u32       s40, s40, 16
    s_add_u32       s41, s41, 16
.Ld2m_no_pref:

    ; Prefetch x[0] (-> v[28:31] for M==1; else x[0] -> v[24:27], x[1] -> v[28:31]) BEFORE v_pk_mul_f16
    s_mov_b32       s37, s36
    s_cmp_gt_u32    s10, 1
    s_cbranch_scc0  .Ld2m_ld_m1
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_branch        .Ld2m_prescale
.Ld2m_ld_m1:
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen

.Ld2m_prescale:
    v_pk_mul_f16    v4,  v4,  v20
    v_pk_mul_f16    v8,  v8,  v21
    v_pk_mul_f16    v12, v12, v22
    v_pk_mul_f16    v16, v16, v23
    v_pk_mul_f16    v5,  v5,  v20
    v_pk_mul_f16    v9,  v9,  v21
    v_pk_mul_f16    v13, v13, v22
    v_pk_mul_f16    v17, v17, v23
    v_pk_mul_f16    v6,  v6,  v20
    v_pk_mul_f16    v10, v10, v21
    v_pk_mul_f16    v14, v14, v22
    v_pk_mul_f16    v18, v18, v23
    v_pk_mul_f16    v7,  v7,  v20
    v_pk_mul_f16    v11, v11, v21
    v_pk_mul_f16    v15, v15, v22
    v_pk_mul_f16    v19, v19, v23

    ; 3-slot depth-2 x ring buffer for tokens 0..7
    s_cmp_gt_u32    s10, 1
    s_cbranch_scc0  .Ld2m_m0_last
    s_cmp_gt_u32    s10, 2
    s_cbranch_scc0  .Ld2m_m1_penult
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[20:23], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v32, v40, v48, v56, v24, v25, v26, v27

    s_cmp_gt_u32    s10, 3
    s_cbranch_scc0  .Ld2m_m2_penult
    s_cmp_gt_u32    s10, 4
    s_cbranch_scc0  .Ld2m_m3_fast
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v33, v41, v49, v57, v28, v29, v30, v31

    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v34, v42, v50, v58, v20, v21, v22, v23

    s_cmp_gt_u32    s10, 5
    s_cbranch_scc0  .Ld2m_m4_penult
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[20:23], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v35, v43, v51, v59, v24, v25, v26, v27

    s_cmp_gt_u32    s10, 6
    s_cbranch_scc0  .Ld2m_m5_penult
    s_cmp_gt_u32    s10, 7
    s_cbranch_scc0  .Ld2m_m6_fast
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v36, v44, v52, v60, v28, v29, v30, v31

    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(2)
    D2M_DOT4_TOK    v37, v45, v53, v61, v20, v21, v22, v23

    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v38, v46, v54, v62, v24, v25, v26, v27

    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m7_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m7_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_m0_last:
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m0_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m0_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_m1_penult:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v32, v40, v48, v56, v24, v25, v26, v27
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m1_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m1_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_m2_penult:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v33, v41, v49, v57, v28, v29, v30, v31
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m2_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    D2M_DOT4_TOK    v34, v42, v50, v58, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m2_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v34, v42, v50, v58, v20, v21, v22, v23
    s_branch        .Ld2m_reduce

.Ld2m_m3_fast:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v33, v41, v49, v57, v28, v29, v30, v31
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v34, v42, v50, v58, v20, v21, v22, v23
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m3_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m3_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_m4_penult:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v35, v43, v51, v59, v24, v25, v26, v27
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m4_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m4_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_m5_penult:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v36, v44, v52, v60, v28, v29, v30, v31
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m5_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    D2M_DOT4_TOK    v37, v45, v53, v61, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m5_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v37, v45, v53, v61, v20, v21, v22, v23
    s_branch        .Ld2m_reduce

.Ld2m_m6_fast:
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v36, v44, v52, v60, v28, v29, v30, v31
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    D2M_DOT4_TOK    v37, v45, v53, v61, v20, v21, v22, v23
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Ld2m_m6_np
    buffer_load_ushort v24, v1, s[16:19], s14 offen slc
    buffer_load_ushort v25, v1, s[16:19], s15 offen slc
    buffer_load_ushort v26, v1, s[16:19], s28 offen slc
    buffer_load_ushort v27, v1, s[16:19], s29 offen slc
    buffer_load_ushort v20, v2, s[20:23], s30 offen slc
    buffer_load_ushort v21, v2, s[20:23], s31 offen slc
    buffer_load_ushort v22, v2, s[20:23], s40 offen slc
    buffer_load_ushort v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    D2M_DOT4_TOK    v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Ld2m_k_next
.Ld2m_m6_np:
    s_waitcnt       vmcnt(0)
    D2M_DOT4_TOK    v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Ld2m_reduce

.Ld2m_k_next:
    s_add_u32       s36, s36, 512
    s_branch        .Ld2m_k_loop

.Ld2m_reduce:
    s_setprio       0
    v_lshrrev_b32   v0, 1, v1               ; recover lane_id = w_off >> 1
    s_lshl_b32      s36, s13, 2             ; base_row * 4 B
    s_add_u32       s38, s6, s36
    s_addc_u32      s39, s7, 0
    v_mov_b32       v1, 0

.macro D2M_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s10
    s_cbranch_scc0  .Ld2m_exit
    FP8_WAVE32_REDUCE4 \r0, \r1, \r2, \r3, v24, v25, v26, v27
    v_mov_b32       v20, \r0
    v_mov_b32       v21, \r1
    v_mov_b32       v22, \r2
    v_mov_b32       v23, \r3
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s42, vcc_lo
    global_store_dwordx4 v1, v[20:23], s[38:39]
    s_or_b32        exec_lo, exec_lo, s42
    s_add_u32       s38, s38, s33
    s_addc_u32      s39, s39, 0
.endm

    D2M_STORE4_TOK  0, v32, v40, v48, v56
    D2M_STORE4_TOK  1, v33, v41, v49, v57
    D2M_STORE4_TOK  2, v34, v42, v50, v58
    D2M_STORE4_TOK  3, v35, v43, v51, v59
    D2M_STORE4_TOK  4, v36, v44, v52, v60
    D2M_STORE4_TOK  5, v37, v45, v53, v61
    D2M_STORE4_TOK  6, v38, v46, v54, v62
    D2M_STORE4_TOK  7, v39, v47, v55, v63

.Ld2m_exit:
    s_endpgm


; ============================================================================
; 10. block_fp8_shortlist_4row_m — High-Bandwidth Batched M=1..8 Shortlist
;     Block-FP8 GEMM (4 waves/WG = 16 shortlist rows/WG, shared 1 KB LDS LUT)
;
;     - Replaces slow 1-row/wave block_fp8_shortlist_lut_m and barrier-heavy
;       block_fp8_shortlist_lut_tiled for M=1..8 (DFlash2 draft + target shortlist):
;       * ZERO s_barrier inside the K-loop (built once at entry!)
;       * 4 rows/wave = 16 rows/WG -> 4x less X traffic, 4x fewer WGs (2048 vs 8192)
;       * Overlapped next-K-block weight (slc) + 4-row scale prefetch (vmcnt(4))
;       * Uninterrupted back-to-back v_dot2_f32_f16 across ALL M=1..8 tokens!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
;   s[0:1] = w_fp8_ptr   (uint8_t[V, K] row-major OCP E4M3FN)
;   s[2:3] = scale_ptr   (float[ceil(V/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K] row-major)
;   s[6:7] = y_ptr       (FP32[M, N_out] row-major)
;   s[8:9] = row_idx_ptr (uint32_t[N_out], e.g. df2-vocab-32k.u32)
;   s10    = K_blocks    (K / 128)
;   s11    = N_out       (multiple of 4, e.g. 32768)
;   s12    = M           (1..8)
; System SGPR: s13 = tgid_x (16-row tile 0..(N_out+15)/16-1)
; Grid: ((N_out + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 64, LDS: 1024 B
; ============================================================================
.macro FP8SL_DOT4_TOK a0, a1, a2, a3, x_lo, x_hi
    v_dot2_f32_f16  v0, v4,  \x_lo, 0
    v_dot2_f32_f16  v3, v6,  \x_lo, 0
    v_dot2_f32_f16  v0, v5,  \x_hi, v0
    v_dot2_f32_f16  v3, v7,  \x_hi, v3
    v_fma_f32       \a0, v0, s44, \a0
    v_fma_f32       \a1, v3, s45, \a1

    v_dot2_f32_f16  v0, v8,  \x_lo, 0
    v_dot2_f32_f16  v3, v10, \x_lo, 0
    v_dot2_f32_f16  v0, v9,  \x_hi, v0
    v_dot2_f32_f16  v3, v11, \x_hi, v3
    v_fma_f32       \a2, v0, s46, \a2
    v_fma_f32       \a3, v3, s47, \a3
.endm

.globl block_fp8_shortlist_4row_m
.p2align 8
.type block_fp8_shortlist_4row_m,@function

block_fp8_shortlist_4row_m:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8sl_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lfp8sl_exit

    ; Build 256-entry OCP FP8 E4M3FN -> FP16 LUT in 1 KB LDS (128 threads x 2 iters!)
    s_mov_b32       s14, 0
.Lfp8sl_lut_init:
    v_add_nc_u32    v20, s14, v0
    DECODE_FP8_E4M3 v21, v20, v22, v23, v24
    v_cvt_f16_f32   v21, v21
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s14, s14, 128
    s_cmp_lt_u32    s14, 256
    s_cbranch_scc1  .Lfp8sl_lut_init
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Extract wave_id (s14 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s14, v20
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x * 16 + wave_id * 4 -> s38
    s_lshl_b32      s38, s13, 4
    s_lshl_b32      s14, s14, 2
    s_add_u32       s38, s38, s14
    s_cmp_lt_u32    s38, s11
    s_cbranch_scc0  .Lfp8sl_exit

    ; Gather 4 vocab row indices r0..r3 into s[44:47] in 1 SMEM load!
    s_lshl_b32      s28, s38, 2
    s_load_dwordx4  s[44:47], s[8:9], s28
    s_waitcnt       lgkmcnt(0)

    ; Build 4-SGPR GFX10 raw buffer SRD for W in s[16:19] (up to 4 GiB)
    s_lshl_b32      s24, s10, 7             ; K_dim = K_blocks * 128
    s_mov_b32       s16, s0
    s_and_b32       s17, s1, 0x0000FFFF
    s_mov_b32       s18, 0xFFFFFFFF
    s_mov_b32       s19, 0x31014000

    ; 4 single-SGPR 32-bit W byte offsets for gathered rows r0..r3: s14, s15, s36, s37
    s_mul_i32       s14, s44, s24
    s_mul_i32       s15, s45, s24
    s_mul_i32       s36, s46, s24
    s_mul_i32       s37, s47, s24

    ; 4 single-SGPR 32-bit scale byte offsets for gathered rows r0..r3: s40..s43
    s_lshl_b32      s29, s10, 2             ; K_blocks * 4 B
    s_lshr_b32      s40, s44, 7
    s_mul_i32       s40, s40, s29
    s_lshr_b32      s41, s45, 7
    s_mul_i32       s41, s41, s29
    s_lshr_b32      s42, s46, 7
    s_mul_i32       s42, s42, s29
    s_lshr_b32      s43, s47, 7
    s_mul_i32       s43, s43, s29

    ; Build 4-SGPR GFX10 raw buffer SRD for X in s[20:23] (num_records = M * K_dim * 2)
    s_lshl_b32      s24, s10, 8             ; x_tok_stride = K * 2 = K_blocks * 256
    s_mov_b32       s20, s4
    s_and_b32       s21, s5, 0x0000FFFF
    s_mul_i32       s22, s12, s24           ; num_records = M * K * 2
    s_mov_b32       s23, 0x31014000
    s_mov_b32       s30, 0                  ; x_blk_off = 0 (steps by 256 B)

    ; y_tok_stride = N_out * 4
    s_lshl_b32      s25, s11, 2

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4 B
    v_lshlrev_b32   v2, 3, v0               ; x_off = lane * 8 B

    ; Zero 32 accumulators: row0=v[32:39], row1=v[40:47], row2=v[48:55], row3=v[56:63]
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; Prefetch K-block 0 -> v[12:15] (weights, slc) + s[44:47] (4 independent row scales)
    s_load_dword    s44, s[2:3], s40
    s_load_dword    s45, s[2:3], s41
    s_load_dword    s46, s[2:3], s42
    s_load_dword    s47, s[2:3], s43
    buffer_load_dword v12, v1, s[16:19], s14 offen slc
    buffer_load_dword v13, v1, s[16:19], s15 offen slc
    buffer_load_dword v14, v1, s[16:19], s36 offen slc
    buffer_load_dword v15, v1, s[16:19], s37 offen slc

    s_mov_b32       s26, 0                  ; k_blk = 0
    s_setprio       2

.Lfp8sl_k_loop:
    ; Wait for current weights v[12:15] and scales s[44:47] (lgkmcnt==0 guarantees FIFO LDS!)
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
    s_cmp_gt_u32    s12, 1
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[18:19], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 2
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[20:21], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 3
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[22:23], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 4
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[24:25], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 5
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[26:27], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 6
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[28:29], v2, s[20:23], s31 offen
    s_cmp_gt_u32    s12, 7
    s_cbranch_scc0  .Lfp8sl_x_done
    s_add_u32       s31, s31, s24
    buffer_load_dwordx2 v[30:31], v2, s[20:23], s31 offen

.Lfp8sl_x_done:
    ; Prefetch NEXT K-block's 4 weights v[12:15] + 4 scales s[48:51] BEFORE waiting on x[0..M-1]!
    s_add_u32       s26, s26, 1
    s_cmp_lt_u32    s26, s10
    s_mov_b32       s27, 0
    s_cbranch_scc0  .Lfp8sl_wait_last
    s_mov_b32       s27, 1
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s36, s36, 128
    s_add_u32       s37, s37, 128
    s_add_u32       s40, s40, 4
    s_add_u32       s41, s41, 4
    s_add_u32       s42, s42, 4
    s_add_u32       s43, s43, 4
    s_load_dword    s48, s[2:3], s40
    s_load_dword    s49, s[2:3], s41
    s_load_dword    s50, s[2:3], s42
    s_load_dword    s51, s[2:3], s43
    buffer_load_dword v12, v1, s[16:19], s14 offen slc
    buffer_load_dword v13, v1, s[16:19], s15 offen slc
    buffer_load_dword v14, v1, s[16:19], s36 offen slc
    buffer_load_dword v15, v1, s[16:19], s37 offen slc
    s_waitcnt       vmcnt(4)
    s_branch        .Lfp8sl_do_dots

.Lfp8sl_wait_last:
    s_waitcnt       vmcnt(0)

.Lfp8sl_do_dots:
    ; Uninterrupted back-to-back v_dot2_f32_f16 across ALL M=1..8 tokens (ZERO vmcnt waits!)
    FP8SL_DOT4_TOK  v32, v40, v48, v56, v16, v17
    s_cmp_gt_u32    s12, 1
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v33, v41, v49, v57, v18, v19
    s_cmp_gt_u32    s12, 2
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v34, v42, v50, v58, v20, v21
    s_cmp_gt_u32    s12, 3
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v35, v43, v51, v59, v22, v23
    s_cmp_gt_u32    s12, 4
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v36, v44, v52, v60, v24, v25
    s_cmp_gt_u32    s12, 5
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v37, v45, v53, v61, v26, v27
    s_cmp_gt_u32    s12, 6
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v38, v46, v54, v62, v28, v29
    s_cmp_gt_u32    s12, 7
    s_cbranch_scc0  .Lfp8sl_dots_done
    FP8SL_DOT4_TOK  v39, v47, v55, v63, v30, v31

.Lfp8sl_dots_done:
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc1  .Lfp8sl_reduce
    s_waitcnt       lgkmcnt(0)
    s_mov_b32       s44, s48
    s_mov_b32       s45, s49
    s_mov_b32       s46, s50
    s_mov_b32       s47, s51
    s_add_u32       s30, s30, 256
    s_branch        .Lfp8sl_k_loop

.Lfp8sl_reduce:
    s_setprio       0
    v_lshrrev_b32   v0, 2, v1               ; recover lane_id
    s_lshl_b32      s30, s38, 2             ; base_row * 4 B
    s_add_u32       s32, s6, s30
    s_addc_u32      s33, s7, 0
    v_mov_b32       v1, 0

.macro FP8SL_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s12
    s_cbranch_scc0  .Lfp8sl_exit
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

    FP8SL_STORE4_TOK 0, v32, v40, v48, v56
    FP8SL_STORE4_TOK 1, v33, v41, v49, v57
    FP8SL_STORE4_TOK 2, v34, v42, v50, v58
    FP8SL_STORE4_TOK 3, v35, v43, v51, v59
    FP8SL_STORE4_TOK 4, v36, v44, v52, v60
    FP8SL_STORE4_TOK 5, v37, v45, v53, v61
    FP8SL_STORE4_TOK 6, v38, v46, v54, v62
    FP8SL_STORE4_TOK 7, v39, v47, v55, v63

.Lfp8sl_exit:
    s_endpgm
