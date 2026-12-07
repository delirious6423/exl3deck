; ============================================================================
; inkling2_roof_ops.s — Phase 9 Coalesced 2D Register Outer-Product (4x8)
;                       Compute-Roof Kernels for Steam Deck OLED (gfx1033)
;
; Pushes 8-CU RDNA 2 toward its 3.2 TFLOPS FP16 v_dot2_f32_f16 compute roof:
;   1. block_fp8_gemm_roof         — 64x32 tile, block=(64,1,1), K_tile=32,
;                                    100% coalesced 8-lane loads -> 512x v_dot2/barrier!
;   2. block_fp8_shortlist_roof    — 64x32 32K shortlist GEMM, same 512x v_dot2 engine!
;   3. exl3_trellis_gemm_top8_roof — 64x32 (4 N-tiles), block=(64,1,1), 2x coop MCG +
;                                    100% coalesced X loads -> 256x v_dot2/k_tile!
;   4. flash_attn_swa_gqa_3q_roof  — Token-Parallel M=1..64 FlashAttention-2,
;                                    block=(128,1,1), 4-KV batch + KV prefetch!
; ============================================================================

.text

; WP5: 1D Workgroup Swizzle in groups of 8 along N for 8-CU L2 tile sharing!
.macro ROOF_SWIZZLE_8N_2D s_tgid, s_nt, s_mt, s_nout, s_mout, s_t0, s_t1, s_t2, v_t0, v_t1, lbl
    s_cmp_eq_u32    \s_mt, 1
    s_cbranch_scc0  .Lrswz_2d_\lbl
    s_mov_b32       \s_mout, 0
    s_mov_b32       \s_nout, \s_tgid
    s_branch        .Lrswz_done_\lbl
.Lrswz_2d_\lbl:
    s_and_b32       \s_t0, \s_nt, -8
    s_mul_i32       \s_t1, \s_t0, \s_mt
    s_cmp_lt_u32    \s_tgid, \s_t1
    s_cbranch_scc0  .Lrswz_tail_\lbl
    s_lshl_b32      \s_t2, \s_mt, 3
    v_cvt_f32_u32   \v_t0, \s_t2
    v_rcp_f32       \v_t0, \v_t0
    v_cvt_f32_u32   \v_t1, \s_tgid
    v_mul_f32       \v_t0, \v_t1, \v_t0
    v_cvt_u32_f32   \v_t0, \v_t0
    v_readfirstlane_b32 \s_t0, \v_t0
    s_mul_i32       \s_t1, \s_t0, \s_t2
    s_cmp_gt_u32    \s_t1, \s_tgid
    s_cbranch_scc0  .Lrswz_f1_\lbl
    s_sub_u32       \s_t0, \s_t0, 1
    s_sub_u32       \s_t1, \s_t1, \s_t2
.Lrswz_f1_\lbl:
    s_sub_u32       \s_t1, \s_tgid, \s_t1
    s_cmp_ge_u32    \s_t1, \s_t2
    s_cbranch_scc0  .Lrswz_f2_\lbl
    s_add_u32       \s_t0, \s_t0, 1
    s_sub_u32       \s_t1, \s_t1, \s_t2
.Lrswz_f2_\lbl:
    s_lshr_b32      \s_mout, \s_t1, 3
    s_and_b32       \s_t1, \s_t1, 7
    s_lshl_b32      \s_t0, \s_t0, 3
    s_add_u32       \s_nout, \s_t0, \s_t1
    s_branch        .Lrswz_done_\lbl
.Lrswz_tail_\lbl:
    s_sub_u32       \s_t1, \s_tgid, \s_t1
    s_and_b32       \s_t2, \s_nt, 7
    v_cvt_f32_u32   \v_t0, \s_t2
    v_rcp_f32       \v_t0, \v_t0
    v_cvt_f32_u32   \v_t1, \s_t1
    v_mul_f32       \v_t0, \v_t1, \v_t0
    v_cvt_u32_f32   \v_t0, \v_t0
    v_readfirstlane_b32 \s_mout, \v_t0
    s_mul_i32       \s_nout, \s_mout, \s_t2
    s_cmp_gt_u32    \s_nout, \s_t1
    s_cbranch_scc0  .Lrswz_t1_\lbl
    s_sub_u32       \s_mout, \s_mout, 1
    s_sub_u32       \s_nout, \s_nout, \s_t2
.Lrswz_t1_\lbl:
    s_sub_u32       \s_nout, \s_t1, \s_nout
    s_cmp_ge_u32    \s_nout, \s_t2
    s_cbranch_scc0  .Lrswz_t2_\lbl
    s_add_u32       \s_mout, \s_mout, 1
    s_sub_u32       \s_nout, \s_nout, \s_t2
.Lrswz_t2_\lbl:
    s_add_u32       \s_nout, \s_t0, \s_nout
.Lrswz_done_\lbl:
.endm

; --- Shared helper macros ---

.macro ROOF_DECODE_FP8 dst, src, t1, t2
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

.macro ROOF_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw
    v_mul_u32_u24   \dst, \s_hi16, \cw
    v_lshl_add_u32  \dst, \dst, 16, \tmp
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; 4x8 Register Outer-Product: W in v[4:7] (4 rows), X in v[8:15] (8 tokens)
.macro ROOF_OUTER_4X8
    .irp r, 0,1,2,3
        v_dot2_f32_f16  v[32+8*\r+0], v[4+\r], v8,  v[32+8*\r+0]
        v_dot2_f32_f16  v[32+8*\r+1], v[4+\r], v9,  v[32+8*\r+1]
        v_dot2_f32_f16  v[32+8*\r+2], v[4+\r], v10, v[32+8*\r+2]
        v_dot2_f32_f16  v[32+8*\r+3], v[4+\r], v11, v[32+8*\r+3]
        v_dot2_f32_f16  v[32+8*\r+4], v[4+\r], v12, v[32+8*\r+4]
        v_dot2_f32_f16  v[32+8*\r+5], v[4+\r], v13, v[32+8*\r+5]
        v_dot2_f32_f16  v[32+8*\r+6], v[4+\r], v14, v[32+8*\r+6]
        v_dot2_f32_f16  v[32+8*\r+7], v[4+\r], v15, v[32+8*\r+7]
    .endr
.endm

; Decode 4 FP8 bytes in \v_raw via 1 KB FP8->FP32 LUT (LDS[0..1023]), multiply by
; FP32 scale \v_sc (scalar or VGPR), pack into 2 f16vec2, write to transposed W_tile
; at \lds_addr + \off0 and \lds_addr + \off0 + 256!
; Scratch: v[20:23], v[24:26] (NEVER clobbers v27!)
.macro ROOF_DEC4_W64 v_raw, v_sc, lds_addr, off0
    v_and_b32       v24, 0xFF, \v_raw
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v20, v24
    v_bfe_u32       v25, \v_raw, 8, 8
    v_lshlrev_b32   v25, 2, v25
    ds_read_b32     v21, v25
    v_bfe_u32       v26, \v_raw, 16, 8
    v_lshlrev_b32   v26, 2, v26
    ds_read_b32     v22, v26
    v_bfe_u32       v24, \v_raw, 24, 8
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v23, v24
    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v20, v20, \v_sc
    v_mul_f32       v21, v21, \v_sc
    v_mul_f32       v22, v22, \v_sc
    v_mul_f32       v23, v23, \v_sc
    v_cvt_pkrtz_f16_f32 v20, v20, v21
    v_cvt_pkrtz_f16_f32 v21, v22, v23
    ds_write_b32    \lds_addr, v20 offset:(\off0)
    ds_write_b32    \lds_addr, v21 offset:(\off0 + 256)
.endm


; ============================================================================
; 1. block_fp8_gemm_roof
;    Coalesced 64x32 4x8 Outer-Product OCP FP8 GEMM (block=(64,1,1), K_tile=32)!
;    - 100% coalesced 8-lane-per-row W loads & 8-lane-per-token X loads!
;    - 512 back-to-back v_dot2_f32_f16 per barrier!
;    - 1D grid: grid = (((N + 63) / 64) * ((M + 31) / 32), 1, 1), block = (64, 1, 1)
;
; User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;   s[0:1]=w_fp8, s[2:3]=scales, s[4:5]=x_f16, s[6:7]=y_f32,
;   s8=K_blocks, s9=N_dim, s10=M_tokens (1..64+)
; System SGPR: s11 = tgid_x
; Launch: vgprs=64, sgprs=48, user_sgprs=11, lds_bytes=7168,
;         grid=(((N+63)/64)*((M+31)/32), 1, 1), block=(64, 1, 1)
; ============================================================================
.globl block_fp8_gemm_roof
.p2align 8
.type block_fp8_gemm_roof,@function

block_fp8_gemm_roof:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfpr_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfpr_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfpr_exit

    ; WP5: Swizzled 1D tgid_x (s11) -> (n_tile, m_tile) in groups of 8 along N
    s_add_u32       s12, s9, 63
    s_lshr_b32      s12, s12, 6                 ; n_tiles
    s_add_u32       s14, s10, 31
    s_lshr_b32      s14, s14, 5                 ; m_tiles (ceil(M / 32))
    ROOF_SWIZZLE_8N_2D s11, s12, s14, s15, s13, s16, s17, s18, v20, v21, fpr
    s_lshl_b32      s23, s15, 6                 ; row_base = n_tile * 64
    s_lshl_b32      s24, s13, 5                 ; m_base   = m_tile * 32
    s_cmp_lt_u32    s23, s9
    s_cbranch_scc0  .Lfpr_exit
    s_cmp_lt_u32    s24, s10
    s_cbranch_scc0  .Lfpr_exit

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023]
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20                ; wave_id (0 or 1)
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lfpr_lut_w
    s_mov_b32       s26, 0
.Lfpr_lut:
    v_add_nc_u32    v20, s26, v0
    ROOF_DECODE_FP8 v21, v20, v22, v23
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lfpr_lut
    s_waitcnt       lgkmcnt(0)
.Lfpr_lut_w:
    s_barrier

    ; Thread compute indices (16 x 4 grid):
    ;   v1 = (tid & 15) * 16 (W_tile ds_read_b128 offset, stride 256 B/kp)
    ;   v2 = (tid >> 4) * 32 (X_tile ds_read_b128 offset, stride 128 B/kp)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    ; Coalesced load indices (8 lanes per row/token -> ld_k = tid & 7, ld_i = tid >> 3 (0..7)):
    ;   v3  = (ld_k * 512) + (ld_i * 4)  (W_tile write base: kp0 = 2*ld_k -> *256 = ld_k*512!)
    ;   v18 = (ld_k * 256) + (ld_i * 4)  (X_tile write base: kp0 = 2*ld_k -> *128 = ld_k*256!)
    v_and_b32       v20, 7, v0                  ; ld_k (0..7)
    v_lshrrev_b32   v21, 3, v0                  ; ld_i (0..7)
    v_lshrrev_b32   v22, 2, v21                 ; w = ld_i >> 2 (0..1)
    v_xor_b32       v22, v22, v20               ; w ^ ld_k (0..7)
    v_lshlrev_b32   v22, 4, v22                 ; << 4
    v_and_b32       v23, 3, v21                 ; ld_i & 3
    v_lshlrev_b32   v23, 2, v23                 ; << 2
    v_add_nc_u32    v22, v22, v23
    v_lshlrev_b32   v3,  9, v20                 ; ld_k * 512
    v_add_nc_u32    v3,  v3, v22
    v_lshlrev_b32   v18, 8, v20                 ; ld_k * 256
    v_add_nc_u32    v18, v18, v22

    ; K_dim (s16), W row stride*8 (s17 = 8*K_dim), X tok stride*8 (s19 = 16*K_dim)
    s_lshl_b32      s16, s8, 7                  ; K_dim
    s_lshl_b32      s17, s16, 3                 ; 8 * K_dim B
    s_lshl_b32      s19, s16, 4                 ; 8 * K_dim * 2 B

    ; Base 64-bit w_ptr for (row_base + ld_i, k = ld_k * 4) in v[16:17]
    v_add_nc_u32    v24, s23, v21               ; row0 = row_base + ld_i
    v_mul_lo_u32    v16, v24, s16
    v_mul_hi_u32    v17, v24, s16
    v_lshlrev_b32   v25, 2, v20                 ; ld_k * 4 B
    v_add_co_u32    v16, vcc_lo, v25, v16
    v_add_co_ci_u32 v17, vcc_lo, 0,   v17, vcc_lo
    v_add_co_u32    v16, vcc_lo, s0,  v16
    v_add_co_ci_u32 v17, vcc_lo, s1,  v17, vcc_lo

    ; Base 64-bit x_ptr for (m_base + ld_i, k = ld_k * 4) in v[28:29]
    v_add_nc_u32    v24, s24, v21               ; tok0 = m_base + ld_i
    s_lshl_b32      s20, s16, 1                 ; K_dim * 2 B
    v_mul_lo_u32    v28, v24, s20
    v_mul_hi_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v20                 ; ld_k * 8 B
    v_add_co_u32    v28, vcc_lo, v25, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    ; All 64 rows in [row_base..row_base+63] share ONE scale row (row_base >> 7) since 64 | 128!
    s_lshr_b32      s21, s23, 7
    s_mul_i32       s21, s21, s8
    s_lshl_b32      s21, s21, 2
    s_add_u32       s2, s2, s21
    s_addc_u32      s3, s3, 0

    ; Save ld_i in v19 for OOB checks during loads
    v_mov_b32       v19, v21

    ; Zero all 32 FP32 accumulators in v[32:63]
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s25, 0                      ; k_blk = 0..K_blocks-1

.Lfpr_kblk:
    s_lshl_b32      s26, s25, 2
    s_load_dword    s28, s[2:3], s26            ; ONE scalar block scale for all 64 rows!
    s_mov_b32       s27, 0                      ; sub = 0..3 (4 × K_tile=32 = 128!)

.Lfpr_sub:
    ; 1. Coalesced load of 64 rows × 32 FP8 bytes (8 rows/pass × 8 passes -> v[4:11])!
    v_mov_b32       v24, v16
    v_mov_b32       v25, v17
    .irp p, 0,1,2,3,4,5,6,7
        v_mov_b32       v[4+\p], 0
        v_add_nc_u32    v26, s23, v19
        v_add_nc_u32    v26, (8 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s9
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dword v[4+\p], v[24:25], off slc
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 7
            v_add_co_u32    v24, vcc_lo, s17, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr

    ; 2. Coalesced load of 32 tokens × 32 FP16 (8 tok/pass × 4 passes -> v[12:15], v[20:23])!
    v_mov_b32       v24, v28
    v_mov_b32       v25, v29
    .irp p, 0,1
        v_mov_b32       v[12+2*\p], 0
        v_mov_b32       v[13+2*\p], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (8 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s10
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[12+2*\p:13+2*\p], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        v_add_co_u32    v24, vcc_lo, s19, v24
        v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
    .endr
    .irp p, 2,3
        v_mov_b32       v[20+2*(\p-2)], 0
        v_mov_b32       v[21+2*(\p-2)], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (8 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s10
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[20+2*(\p-2):21+2*(\p-2)], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 3
            v_add_co_u32    v24, vcc_lo, s19, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr

    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; 3. Write 0-bank-conflict XOR-swizzled X_tile[16 kp × 32 tok] to LDS[5120..7167]
    ds_write_b32    v18, v12 offset:5120
    ds_write_b32    v18, v13 offset:5248
    v_xor_b32       v24, 32, v18
    ds_write_b32    v24, v14 offset:5120
    ds_write_b32    v24, v15 offset:5248
    v_xor_b32       v25, 64, v18
    ds_write_b32    v25, v20 offset:5120
    ds_write_b32    v25, v21 offset:5248
    v_xor_b32       v26, 96, v18
    ds_write_b32    v26, v22 offset:5120
    ds_write_b32    v26, v23 offset:5248

    ; 4. Decode 8 passes of 4 FP8 weights -> 0-conflict XOR-swizzled W_tile LDS[1024..5119]
    ROOF_DEC4_W64   v4,  s28, v3,  1024
    v_xor_b32       v27, 32, v3
    ROOF_DEC4_W64   v5,  s28, v27, 1024
    v_xor_b32       v27, 64, v3
    ROOF_DEC4_W64   v6,  s28, v27, 1024
    v_xor_b32       v27, 96, v3
    ROOF_DEC4_W64   v7,  s28, v27, 1024
    ROOF_DEC4_W64   v8,  s28, v3,  1152
    v_xor_b32       v27, 32, v3
    ROOF_DEC4_W64   v9,  s28, v27, 1152
    v_xor_b32       v27, 64, v3
    ROOF_DEC4_W64   v10, s28, v27, 1152
    v_xor_b32       v27, 96, v3
    ROOF_DEC4_W64   v11, s28, v27, 1152
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 5. PURE COMPUTE ROOF: 16 K-pairs × 32 v_dot2_f32_f16 (0 bank conflicts!)
    .irp kp, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if ((\kp >> 1) == 0)
            ds_read_b128 v[4:7], v1 offset:(1024 + \kp * 256)
        .else
            v_xor_b32    v24, ((\kp >> 1) * 16), v1
            ds_read_b128 v[4:7], v24 offset:(1024 + \kp * 256)
        .endif
        .if (((\kp >> 1) & 6) == 0)
            v_mov_b32    v25, v2
        .else
            v_xor_b32    v25, (((\kp >> 1) & 6) * 16), v2
        .endif
        .if (((\kp >> 1) & 1) == 0)
            ds_read_b128 v[8:11],  v25 offset:(5120 + \kp * 128 + 0)
            ds_read_b128 v[12:15], v25 offset:(5120 + \kp * 128 + 16)
        .else
            ds_read_b128 v[8:11],  v25 offset:(5120 + \kp * 128 + 16)
            ds_read_b128 v[12:15], v25 offset:(5120 + \kp * 128 + 0)
        .endif
        s_waitcnt       lgkmcnt(0)
        ROOF_OUTER_4X8
    .endr
    s_barrier

    ; Advance w_ptr (+32 B) and x_ptr (+64 B)
    v_add_co_u32    v16, vcc_lo, 32, v16
    v_add_co_ci_u32 v17, vcc_lo, 0,  v17, vcc_lo
    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s27, s27, 1
    s_cmp_lt_u32    s27, 4
    s_cbranch_scc1  .Lfpr_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s8
    s_cbranch_scc1  .Lfpr_kblk

    ; 6. Store 4x8 output sub-tile: y[(m_base + (tid>>4)*8 + m), (row_base + (tid&15)*4 + r)]
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4                   ; r_off (0..60)
    v_add_nc_u32    v4, s23, v4                 ; row0
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5                   ; m_off (0..24)
    v_add_nc_u32    v5, s24, v5                 ; tok0

    v_mul_lo_u32    v6, s9, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6
    s_lshl_b32      s28, s9, 2                  ; N * 4 B

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s10
        s_and_saveexec_b32 s26, vcc_lo
        s_cbranch_execz .Lfpr_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s9
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lfpr_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lfpr_exit:
    s_endpgm


; ============================================================================
; 2. block_fp8_shortlist_roof
;    Coalesced 64x32 4x8 Outer-Product 32K Shortlist FP8 GEMM (block=(64,1,1))!
;    - Loads 64 indirect vocab row indices ONCE into LDS[7168..7423], then runs
;      the SAME 100% coalesced 8-lane-per-row/token 512x v_dot2_f32_f16 engine!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
;   s[0:1]=w_fp8, s[2:3]=scales, s[4:5]=x_f16, s[6:7]=y_f32,
;   s[8:9]=row_idx, s10=K_blocks, s11=M_rows, s12=M_tokens (1..64+)
; System SGPR: s13 = tgid_x
; Launch: vgprs=64, sgprs=48, user_sgprs=13, lds_bytes=7680,
;         grid=(((M_rows+63)/64)*((M+31)/32), 1, 1), block=(64, 1, 1)
; ============================================================================
.globl block_fp8_shortlist_roof
.p2align 8
.type block_fp8_shortlist_roof,@function

block_fp8_shortlist_roof:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslr_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lslr_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslr_exit

    ; WP5: Swizzled 1D tgid_x (s13) -> (n_tile, m_tile) in groups of 8 along N
    s_add_u32       s14, s11, 63
    s_lshr_b32      s14, s14, 6                 ; n_tiles
    s_add_u32       s16, s12, 31
    s_lshr_b32      s16, s16, 5                 ; m_tiles (ceil(M / 32))
    ROOF_SWIZZLE_8N_2D s13, s14, s16, s17, s15, s18, s19, s20, v20, v21, slr
    s_lshl_b32      s23, s17, 6                 ; row_base
    s_lshl_b32      s24, s15, 5                 ; m_base
    s_cmp_lt_u32    s23, s11
    s_cbranch_scc0  .Lslr_exit
    s_cmp_lt_u32    s24, s12
    s_cbranch_scc0  .Lslr_exit

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023]
    ; All 64 threads load 64 vocab row indices into LDS[7168..7423]
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20
    v_add_nc_u32    v21, s23, v0
    v_mov_b32       v22, 0
    v_cmp_lt_u32    vcc_lo, v21, s11
    s_and_saveexec_b32 s29, vcc_lo
    v_lshlrev_b32   v23, 2, v21
    global_load_dword v22, v23, s[8:9]
    s_waitcnt       vmcnt(0)
    s_or_b32        exec_lo, exec_lo, s29
    v_lshlrev_b32   v23, 2, v0
    ds_write_b32    v23, v22 offset:7168

    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lslr_lut_w
    s_mov_b32       s26, 0
.Lslr_lut:
    v_add_nc_u32    v20, s26, v0
    ROOF_DECODE_FP8 v21, v20, v22, v23
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lslr_lut
.Lslr_lut_w:
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v16, 7, v0                  ; ld_k (0..7)
    v_lshrrev_b32   v19, 3, v0                  ; ld_i (0..7)
    v_lshrrev_b32   v22, 2, v19                 ; w = ld_i >> 2 (0..1)
    v_xor_b32       v22, v22, v16               ; w ^ ld_k (0..7)
    v_lshlrev_b32   v22, 4, v22
    v_and_b32       v23, 3, v19                 ; ld_i & 3
    v_lshlrev_b32   v23, 2, v23
    v_add_nc_u32    v22, v22, v23
    v_lshlrev_b32   v3,  9, v16
    v_add_nc_u32    v3,  v3, v22
    v_lshlrev_b32   v18, 8, v16
    v_add_nc_u32    v18, v18, v22
    v_lshlrev_b32   v17, 2, v16                 ; ld_k * 4 B (W intra-subtile offset)

    s_lshl_b32      s16, s10, 7                 ; K_dim
    s_lshl_b32      s19, s16, 4                 ; 8 * K_dim * 2 B
    s_lshl_b32      s20, s16, 1                 ; K_dim * 2 B

    ; Base 64-bit x_ptr in v[28:29]
    v_add_nc_u32    v24, s24, v19
    v_mul_lo_u32    v28, v24, s20
    v_mul_hi_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v16                 ; ld_k * 8 B
    v_add_co_u32    v28, vcc_lo, v25, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s25, 0                      ; k_blk = 0..K_blocks-1

.Lslr_kblk:
    s_mov_b32       s27, 0                      ; sub = 0..3

.Lslr_sub:
    ; k_byte_off = k_blk * 128 + sub * 32 + ld_k * 4
    s_lshl_b32      s26, s25, 7
    s_lshl_b32      s28, s27, 5
    s_add_u32       s26, s26, s28
    v_add_nc_u32    v30, s26, v17               ; k_byte_off for W!

    ; Load X_tile (4 coalesced passes -> v[12:15], v[20:23])
    v_mov_b32       v24, v28
    v_mov_b32       v25, v29
    .irp p, 0,1
        v_mov_b32       v[12+2*\p], 0
        v_mov_b32       v[13+2*\p], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (8 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s12
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[12+2*\p:13+2*\p], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        v_add_co_u32    v24, vcc_lo, s19, v24
        v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
    .endr
    .irp p, 2,3
        v_mov_b32       v[20+2*(\p-2)], 0
        v_mov_b32       v[21+2*(\p-2)], 0
        v_add_nc_u32    v26, s24, v19
        v_add_nc_u32    v26, (8 * \p), v26
        v_cmp_lt_u32    vcc_lo, v26, s12
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dwordx2 v[20+2*(\p-2):21+2*(\p-2)], v[24:25], off
        s_or_b32        exec_lo, exec_lo, s29
        .if \p < 3
            v_add_co_u32    v24, vcc_lo, s19, v24
            v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        .endif
    .endr
    s_waitcnt       vmcnt(0)
    ds_write_b32    v18, v12 offset:5120
    ds_write_b32    v18, v13 offset:5248
    v_xor_b32       v24, 32, v18
    ds_write_b32    v24, v14 offset:5120
    ds_write_b32    v24, v15 offset:5248
    v_xor_b32       v25, 64, v18
    ds_write_b32    v25, v20 offset:5120
    ds_write_b32    v25, v21 offset:5248
    v_xor_b32       v26, 96, v18
    ds_write_b32    v26, v22 offset:5120
    ds_write_b32    v26, v23 offset:5248

    ; Load & decode 8 passes of 8 indirect vocab rows (coalesced 8 lanes/row!)
    .irp p, 0,1,2,3,4,5,6,7
        v_lshlrev_b32   v24, 2, v19
        ds_read_b32     v26, v24 offset:(7168 + 32 * \p)
        s_waitcnt       lgkmcnt(0)              ; v26 = vocab_row!
        v_mul_lo_u32    v24, v26, s16
        v_mul_hi_u32    v25, v26, s16
        v_add_co_u32    v24, vcc_lo, v30, v24
        v_add_co_ci_u32 v25, vcc_lo, 0,   v25, vcc_lo
        v_add_co_u32    v24, vcc_lo, s0,  v24
        v_add_co_ci_u32 v25, vcc_lo, s1,  v25, vcc_lo

        v_lshrrev_b32   v26, 7, v26
        v_mul_lo_u32    v26, v26, s10
        v_add_nc_u32    v26, s25, v26
        v_lshlrev_b32   v26, 2, v26             ; scale byte offset

        v_mov_b32       v4,  0
        v_mov_b32       v27, 0
        v_add_nc_u32    v5, s23, v19
        v_add_nc_u32    v5, (8 * \p), v5
        v_cmp_lt_u32    vcc_lo, v5, s11
        s_and_saveexec_b32 s29, vcc_lo
        global_load_dword v4,  v[24:25], off slc
        global_load_dword v27, v26, s[2:3]
        s_or_b32        exec_lo, exec_lo, s29
        s_waitcnt       vmcnt(0)
        .if ((\p & 3) == 0)
            ROOF_DEC4_W64 v4, v27, v3, (1024 + ((\p & 4) * 32))
        .else
            v_xor_b32     v16, ((\p & 3) * 32), v3
            ROOF_DEC4_W64 v4, v27, v16, (1024 + ((\p & 4) * 32))
        .endif
    .endr
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 512 BACK-TO-BACK v_dot2_f32_f16 (0 bank conflicts!)
    .irp kp, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if ((\kp >> 1) == 0)
            ds_read_b128 v[4:7], v1 offset:(1024 + \kp * 256)
        .else
            v_xor_b32    v24, ((\kp >> 1) * 16), v1
            ds_read_b128 v[4:7], v24 offset:(1024 + \kp * 256)
        .endif
        .if (((\kp >> 1) & 6) == 0)
            v_mov_b32    v25, v2
        .else
            v_xor_b32    v25, (((\kp >> 1) & 6) * 16), v2
        .endif
        .if (((\kp >> 1) & 1) == 0)
            ds_read_b128 v[8:11],  v25 offset:(5120 + \kp * 128 + 0)
            ds_read_b128 v[12:15], v25 offset:(5120 + \kp * 128 + 16)
        .else
            ds_read_b128 v[8:11],  v25 offset:(5120 + \kp * 128 + 16)
            ds_read_b128 v[12:15], v25 offset:(5120 + \kp * 128 + 0)
        .endif
        s_waitcnt       lgkmcnt(0)
        ROOF_OUTER_4X8
    .endr
    s_barrier

    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s27, s27, 1
    s_cmp_lt_u32    s27, 4
    s_cbranch_scc1  .Lslr_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Lslr_kblk

    ; Store 4x8 output sub-tile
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
        s_cbranch_execz .Lslr_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s11
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lslr_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lslr_exit:
    s_endpgm


; ============================================================================
; 3. exl3_trellis_gemm_top8_roof
;    Coalesced 64x32 (4 N-tiles) 4x8 Outer-Product EXL3 MoE GEMM (block=(64,1,1))!
;    - 2 waves cooperatively decode 4 adjacent 16x16 EXL3 tiles (2 tiles/wave -> 2 KB LDS)
;      AND load 32 tokens × 16 FP32 x_rot with 100% COALESCED 8-lane-per-token loads!
;    - Runs 256 back-to-back v_dot2_f32_f16 per k_tile!
;    - Ping-pong 2x3 KB = 6 KB LDS eliminates second s_barrier!
;
; User SGPR ABI (13): IDENTICAL to exl3_trellis_gemm_top8_m!
;   s[0:1]=expert_ptrs, s[2:3]=router_idx, s[4:5]=x_rot, s[6:7]=y_pre,
;   s8=K_tiles, s9=N_tiles (divisible by 4: 72 & 144 both are!), s10=k_bits (2/3),
;   s11=x_slot_stride, s12=M_tokens (1..64+)
; System SGPRs (grid_y = 8 * ceil(M/32) >= 8): s13 = tgid_x (0..N_tiles/4-1), s14 = tgid_y
; Launch: vgprs=64, sgprs=48, user_sgprs=13, lds_bytes=6144,
;         grid=(N_tiles / 4, 8 * ((M + 31) / 32), 1), block=(64, 1, 1)
; ============================================================================
; Decode 16x16 EXL3 tile at s[\p0:\p1] into transposed 2 KB W_tile[8 kp × 64 rows]
; at row byte offset \r_off (0, 64, 128, or 192 B); v24 = (l&3)*256 + (l>>2)*4 + buf_off
.macro ROOF_EXL3_TILE64 p0, p1, r_off
    global_load_dword v8, v20, s[\p0:\p1] slc
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v21, v8
    ds_bpermute_b32 v11, v22, v8
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9,  v11, v10, v23
    v_lshrrev_b32   v12, v23, v11

    v_and_b32       v14, 0xFFFF, v9
    ROOF_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s26
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    v_xor_b32       v14, (32 + \r_off), v24
    ds_write_b32    v14, v15 offset:1024

    v_alignbit_b32  v14, v12, v9, s27
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s28
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    v_xor_b32       v14, (32 + \r_off), v24
    ds_write_b32    v14, v15 offset:0

    v_alignbit_b32  v14, v12, v9, s29
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s30
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    .if \r_off == 0
        ds_write_b32 v24, v15 offset:1024
    .else
        v_xor_b32    v14, \r_off, v24
        ds_write_b32 v14, v15 offset:1024
    .endif

    v_alignbit_b32  v14, v12, v9, s31
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s32
    v_and_b32       v14, 0xFFFF, v14
    ROOF_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    .if \r_off == 0
        ds_write_b32 v24, v15 offset:0
    .else
        v_xor_b32    v14, \r_off, v24
        ds_write_b32 v14, v15 offset:0
    .endif
.endm

.globl exl3_trellis_gemm_top8_roof
.p2align 8
.type exl3_trellis_gemm_top8_roof,@function

exl3_trellis_gemm_top8_roof:
    s_lshl_b32      s33, s13, 2                 ; n_tile0 = tgid_x * 4
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Lexr_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lexr_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lexr_exit

    s_and_b32       s34, s14, 7                 ; slot (0..7)
    s_lshr_b32      s35, s14, 3                 ; m_tile
    s_lshl_b32      s35, s35, 5                 ; m_base = m_tile * 32
    s_cmp_lt_u32    s35, s12
    s_cbranch_scc0  .Lexr_exit

    ; wave_id (s36 = 0 or 1), lane (v25 = 0..31)
    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26
    v_and_b32       v25, 31, v0

    ; Indirect or direct expert pointer lookup
    s_or_b32        s15, s2, s3
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lexr_direct
    s_lshl_b32      s15, s34, 2
    s_load_dword    s15, s[2:3], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lexr_lptr
.Lexr_direct:
    s_mov_b32       s15, s34
.Lexr_lptr:
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    ; tile_bytes = 32*k_bits (s25), tile_dwords = 8*k_bits (s21), k_row_stride = N_tiles * tile_bytes (s20)
    s_lshl_b32      s25, s10, 5
    s_mul_i32       s20, s9, s25
    s_lshl_b32      s21, s10, 3

    ; Wave 0 decodes n_tile0+0, n_tile0+1; Wave 1 decodes n_tile0+2, n_tile0+3!
    s_lshl_b32      s37, s36, 1                 ; wave_id * 2
    s_add_u32       s37, s33, s37
    s_mul_i32       s16, s37, s25
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s25
    s_addc_u32      s3, s1, 0

    s_mov_b32       s26, s10
    s_add_u32       s27, s26, s10
    s_add_u32       s28, s27, s10
    s_add_u32       s29, s28, s10
    s_add_u32       s30, s29, s10
    s_add_u32       s31, s30, s10
    s_add_u32       s32, s31, s10

    ; Coalesced trellis load offset (v20) & bpermute addrs (v21, v22, v23) using lane v25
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

    ; 0-bank-conflict W_tile LDS write offset: v24 = (lane&3)*256 + (((wave_id*128) + (lane>>2)*4) ^ ((lane&3)*32))
    v_and_b32       v24, 3, v25
    v_lshlrev_b32   v27, 5, v24
    v_lshlrev_b32   v24, 8, v24
    v_lshrrev_b32   v26, 2, v25
    v_lshlrev_b32   v26, 2, v26
    s_lshl_b32      s38, s36, 7                 ; wave_id * 128 B
    v_add_nc_u32    v26, s38, v26
    v_xor_b32       v26, v26, v27
    v_add_nc_u32    v24, v24, v26

    ; Compute LDS read offsets: v1 = (tid & 15)*16, v2 = (tid >> 4)*32
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    ; Coalesced X load (8 lanes/token, 8 tokens/pass × 4 passes = 32 tokens!):
    ;   ld_k = tid & 7 (0..7 -> 2 FP32 = global_load_dwordx2 -> 1 f16vec2 kp = ld_k!)
    ;   ld_m = tid >> 3 (0..7)
    ;   v3 = ld_k * 128 + ld_m * 4 (X_tile write base at offset 2048!)
    v_and_b32       v26, 7, v0                  ; ld_k = kp (0..7)
    v_lshrrev_b32   v27, 3, v0                  ; ld_m (0..7)
    v_lshrrev_b32   v30, 2, v27                 ; w (0..1)
    v_xor_b32       v30, v30, v26               ; w ^ kp (0..7)
    v_lshlrev_b32   v30, 4, v30
    v_and_b32       v31, 3, v27
    v_lshlrev_b32   v31, 2, v31
    v_lshlrev_b32   v3,  7, v26                 ; kp * 128
    v_add_nc_u32    v3,  v3, v30
    v_add_nc_u32    v3,  v3, v31

    ; Base 64-bit x_ptr in v[28:29] for (slot, m_base + ld_m, k = ld_k * 2)
    s_mul_i32       s15, s34, s11
    s_lshl_b32      s15, s15, 2
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s23, s8, 6                  ; K * 4 B (token stride)
    s_lshl_b32      s38, s23, 3                 ; 8 * K * 4 B (8-token pass stride)
    v_add_nc_u32    v30, s35, v27               ; tok0 = m_base + ld_m
    v_mul_lo_u32    v28, v30, s23
    v_mul_hi_u32    v29, v30, s23
    v_lshlrev_b32   v31, 3, v26                 ; ld_k * 8 B (2 FP32)
    v_add_co_u32    v28, vcc_lo, v31, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    ; Advance y_pre_va by slot * M * N * 4 B
    s_mul_i32       s15, s34, s12
    s_mul_i32       s15, s15, s9
    s_lshl_b32      s15, s15, 6
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s19, 0                      ; k_tile = 0..K_tiles-1
    s_mov_b32       s39, 0                      ; ping-pong LDS offset (0 or 3072)

.Lexr_kloop:
    ; 1. Coalesced 8-lane-per-token load of 32 tokens × 16 FP32 (4 passes -> v[4:11])!
    v_mov_b32       v14, v28
    v_mov_b32       v15, v29
    .irp p, 0,1,2,3
        v_mov_b32       v[4+2*\p], 0
        v_mov_b32       v[5+2*\p], 0
        v_add_nc_u32    v13, s35, v27
        v_add_nc_u32    v13, (8 * \p), v13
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
    ; Pack in (hi, lo) order matching EXL3 MCG (r1, r0) = (v5, v4)!
    v_cvt_pkrtz_f16_f32 v4, v5,  v4
    v_cvt_pkrtz_f16_f32 v5, v7,  v6
    v_cvt_pkrtz_f16_f32 v6, v9,  v8
    v_cvt_pkrtz_f16_f32 v7, v11, v10
    ds_write_b32    v3,  v4 offset:2048
    v_xor_b32       v14, 32, v3
    ds_write_b32    v14, v5 offset:2048
    v_xor_b32       v14, 64, v3
    ds_write_b32    v14, v6 offset:2048
    v_xor_b32       v14, 96, v3
    ds_write_b32    v14, v7 offset:2048

    ; 2. Cooperative 2-wave decode of 4 EXL3 tiles (2 tiles/wave -> 2 KB W_tile)
    ROOF_EXL3_TILE64 0, 1, 0
    ROOF_EXL3_TILE64 2, 3, 64
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 3. PURE COMPUTE ROOF: 8 K-pairs × 32 v_dot2_f32_f16 (0 X bank conflicts!)
    .irp kp, 0,1,2,3,4,5,6,7
        .if ((\kp & 3) == 0)
            ds_read_b128 v[4:7], v1 offset:(\kp * 256)
        .else
            v_xor_b32    v15, ((\kp & 3) * 32), v1
            ds_read_b128 v[4:7], v15 offset:(\kp * 256)
        .endif
        .if ((\kp & 6) == 0)
            v_mov_b32   v14, v2
        .else
            v_xor_b32   v14, ((\kp & 6) * 16), v2
        .endif
        .if ((\kp & 1) == 0)
            ds_read_b128 v[8:11],  v14 offset:(2048 + \kp * 128 + 0)
            ds_read_b128 v[12:15], v14 offset:(2048 + \kp * 128 + 16)
        .else
            ds_read_b128 v[8:11],  v14 offset:(2048 + \kp * 128 + 16)
            ds_read_b128 v[12:15], v14 offset:(2048 + \kp * 128 + 0)
        .endif
        s_waitcnt       lgkmcnt(0)
        ROOF_OUTER_4X8
    .endr

    ; Ping-pong 3 KB LDS buffers (0 <-> 3072) -> eliminates second s_barrier!
    s_xor_b32       s39, s39, 3072
    s_cmp_eq_u32    s39, 0
    s_mov_b32       s40, -3072
    s_cselect_b32   s24, s40, 3072
    v_add_nc_u32    v1,  s24, v1
    v_add_nc_u32    v2,  s24, v2
    v_add_nc_u32    v3,  s24, v3
    v_add_nc_u32    v24, s24, v24

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s20
    s_addc_u32      s3, s3, 0
    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lexr_kloop

    ; 4. Store 4x8 output sub-tile: y_pre[slot, m_base + (tid>>4)*8 + m, n_tile0*16 + (tid&15)*4 + r]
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
        s_cbranch_execz .Lexr_sm_\m
        global_store_dword v6, v[32+8*0+\m], s[6:7] offset:0
        global_store_dword v6, v[32+8*1+\m], s[6:7] offset:4
        global_store_dword v6, v[32+8*2+\m], s[6:7] offset:8
        global_store_dword v6, v[32+8*3+\m], s[6:7] offset:12
.Lexr_sm_\m:
        s_or_b32        exec_lo, exec_lo, s24
        v_add_nc_u32    v6, s28, v6
    .endr

.Lexr_exit:
    s_endpgm


; ============================================================================
; 4. flash_attn_swa_gqa_3q_roof
;    Token-Parallel 4-KV-Batched Prefetched FlashAttention-2 for M=1..64!
;    - grid = (24, S_splits * ceil(M/32), 1), block = (128, 1, 1) (4 waves = MAX occupancy!)
;    - Processes 4 KV tokens (2 pairs) per 4-wave s_barrier (2x fewer barriers!)
;    - Ping-pong 2 KB score LDS eliminates second s_barrier!
;    - Outputs partial_out[M, 24, S, 128] & partial_ml[M, 24, S, 2] directly
;      consumed by flash_attn_merge_splitk_m!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_3q_tiled_m, with s15:
;   s15 = (M_tokens << 25) | (S_splits << 20) | (max_seq & 0xFFFFF)
; System SGPRs (grid_y = S_splits * ceil(M/32) > 1):
;   s16 = tgid_x (q_head 0..23), s17 = tgid_y (m_tile * S_splits + split)
; Launch: vgprs=64, sgprs=64, user_sgprs=16, lds_bytes=4608,
;         grid=(24, S_splits * ((M + 31) / 32), 1), block=(128, 1, 1)  (optimal S_splits=8)
; ============================================================================
.macro RF4_SOFTMAX v_sc, v_pv, s_vsc, has_prev, v_prev_pv, lbl
    v_cmp_gt_f32    vcc_lo, \v_sc, v4
    s_cbranch_vccz  .Lrf4_f_\lbl
    v_max_f32       v10, v4, \v_sc
    v_sub_f32       v11, v4, v10
    v_exp_f32       v11, v11
    v_sub_f32       \v_pv, \v_sc, v10
    v_exp_f32       \v_pv, \v_pv
    v_mov_b32       v4,  v10
    v_fma_f32       v5,  v5, v11, \v_pv
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mul_f32   v\r, v\r, v11
    .endr
    .if \has_prev == 1
        v_mul_f32   \v_prev_pv, \v_prev_pv, v11
    .endif
    v_mul_f32       \v_pv, \s_vsc, \v_pv
    s_branch        .Lrf4_d_\lbl
.Lrf4_f_\lbl:
    v_sub_f32       \v_pv, \v_sc, v4
    v_exp_f32       \v_pv, \v_pv
    v_add_f32       v5, v5, \v_pv
    v_mul_f32       \v_pv, \s_vsc, \v_pv
.Lrf4_d_\lbl:
.endm

.globl flash_attn_swa_gqa_3q_roof
.p2align 8
.type flash_attn_swa_gqa_3q_roof,@function

flash_attn_swa_gqa_3q_roof:
    v_and_b32       v1, 31, v0                  ; v1 = lane = m_loc (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s58, v2                 ; s58 = wave_id (0..3, preserved across loop!)

    ; Unpack M_tokens (bits 31:25), S_splits (bits 24:20), max_seq (bits 19:0)
    s_lshr_b32      s50, s15, 25
    s_bfe_u32       s51, s15, (5 << 16) | 20
    s_and_b32       s52, s15, 0x000FFFFF
    s_lshl_b32      s53, s51, 2                 ; 4-token stride = S_splits * 4
    s_mul_hi_u32    s54, s16, 0x55555556        ; kv_head = q_head / 3

    ; Unpack (m_tile, split) from s17 = m_tile * S_splits + split
    v_cvt_f32_u32   v10, s51
    v_rcp_f32       v10, v10
    v_cvt_f32_u32   v11, s17
    v_mul_f32       v10, v11, v10
    v_cvt_u32_f32   v10, v10
    v_readfirstlane_b32 s59, v10
    s_mul_i32       s28, s59, s51
    s_cmp_gt_u32    s28, s17
    s_cbranch_scc0  .Lrf4_d1
    s_sub_u32       s59, s59, 1
    s_sub_u32       s28, s28, s51
.Lrf4_d1:
    s_sub_u32       s17, s17, s28               ; split
    s_cmp_ge_u32    s17, s51
    s_cbranch_scc0  .Lrf4_d2
    s_add_u32       s59, s59, 1
    s_sub_u32       s17, s17, s51
.Lrf4_d2:
    s_lshl_b32      s59, s59, 5                 ; m_base = m_tile * 32

    s_mov_b32       s26, 0x3FB8AA3B
    v_mul_f32       v10, s14, s26
    v_readfirstlane_b32 s14, v10

    ; Wave 0 builds 512 B FP8->FP16 LUT in LDS[0..511]
    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lrf4_lut_w
    s_mov_b32       s28, 0
.Lrf4_lut:
    v_add_nc_u32    v10, s28, v1
    ROOF_DECODE_FP8 v11, v10, v8, v9
    v_cvt_f16_f32   v11, v11
    v_lshlrev_b32   v8, 1, v10
    ds_write_b16    v8, v11
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Lrf4_lut
    s_waitcnt       lgkmcnt(0)
.Lrf4_lut_w:
    s_barrier

    ; Load Q[m_base + lane, q_head, w*32..+31] into v[16:31]
    v_add_nc_u32    v6, s59, v1
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v2, s28, v2

    v_mul_f32       v10, 0x3DB504F3, s26
    v_readfirstlane_b32 s29, v10
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mov_b32   v[16+\j], 0
    .endr
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lrf4_q_done
    .irp q4, 0,1,2,3,4,5,6,7
        global_load_dwordx4 v[8:11], v2, s[0:1] offset:(\q4 * 16)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v8,  s29, v8
        v_mul_f32       v9,  s29, v9
        v_mul_f32       v10, s29, v10
        v_mul_f32       v11, s29, v11
        v_cvt_pkrtz_f16_f32 v[16+2*\q4+0], v8,  v9
        v_cvt_pkrtz_f16_f32 v[16+2*\q4+1], v10, v11
    .endr
.Lrf4_q_done:
    s_or_b32        exec_lo, exec_lo, s30

    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lrf4_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Lrf4_full
    s_sub_u32       s18, s12, s13
.Lrf4_full:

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
    v_mov_b32       v4, s28
    v_mov_b32       v5, s29
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; Ping-pong 2 KB score LDS (LDS[512..2559] <-> LDS[2560..4607], 4 scores × 512 B = 2048 B!)
    v_lshlrev_b32   v2, 2, v1
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v3, s28, v2

    ; t = start_pos + split * 4 (s55), stride = S_splits * 4 (s53)
    s_lshl_b32      s55, s17, 2
    s_add_u32       s55, s55, s18
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc0  .Lrf4_store

.Lrf4_loop:
    s_add_u32       s56, s55, 3
    s_cmp_lt_u32    s56, s12
    s_cbranch_scc0  .Lrf4_tail

    ; FAST 4-KV-TOKEN BATCH (1 s_barrier for ALL 4 KV tokens!!):
    ; Load K[t0..t3] & scales[t0..t3] in 1 shot!
    s_lshl_b32      s28, s55, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]
    global_load_ubyte v7, v14, s[2:3] offset:128
    global_load_ubyte v8, v14, s[2:3] offset:256
    global_load_ubyte v9, v14, s[2:3] offset:384
    s_lshl_b32      s29, s55, 3
    s_load_dwordx8  s[40:47], s[6:7], s29       ; ALL 4 (k, v) scale pairs in 1 SMEM load!
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Batched LUT decode + swizzle for ALL 4 K tokens (2 LDS waits instead of 8!)
    v_lshlrev_b32   v6, 1, v6
    v_lshlrev_b32   v7, 1, v7
    v_lshlrev_b32   v8, 1, v8
    v_lshlrev_b32   v9, 1, v9
    ds_read_u16     v6, v6
    ds_read_u16     v7, v7
    ds_read_u16     v8, v8
    ds_read_u16     v9, v9
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v10, v6 offset:0x041F
    ds_swizzle_b32  v11, v7 offset:0x041F
    ds_swizzle_b32  v12, v8 offset:0x041F
    ds_swizzle_b32  v13, v9 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v6, v6, v10
    v_pack_b32_f16  v7, v7, v11
    v_pack_b32_f16  v8, v8, v12
    v_pack_b32_f16  v9, v9, v13

    ; Prefetch V[t0..t3] NOW while computing 4x Q·K!
    global_load_ubyte v10, v14, s[4:5]
    global_load_ubyte v11, v14, s[4:5] offset:128
    global_load_ubyte v12, v14, s[4:5] offset:256
    global_load_ubyte v13, v14, s[4:5] offset:384

    ; Compute all 4 Q·K partial scores & write to ping-pong 2 KB LDS
    .irp qk, 0,1,2,3
        .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
            v_readlane_b32 s[20+\j], v[6+\qk], (2 * \j)
        .endr
        v_mov_b32       v15, 0
        .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
            v_dot2_f32_f16 v15, s[20+\j], v[16+\j], v15
        .endr
        ds_write_b32    v3, v15 offset:(512 + \qk * 512)
    .endr
    s_waitcnt       lgkmcnt(0)
    s_barrier                                   ; ONE barrier for ALL 4 KV tokens!

    ; Sum Pair 0 (t0, t1) + softmax + P·V
    ds_read_b32     v6,  v2 offset:512
    ds_read_b32     v7,  v2 offset:640
    ds_read_b32     v8,  v2 offset:768
    ds_read_b32     v9,  v2 offset:896
    ds_read_b32     v14, v2 offset:1024
    ds_read_b32     v15, v2 offset:1152
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v6,  v6,  v7
    v_add_f32       v8,  v8,  v9
    v_add_f32       v6,  v6,  v8
    v_mul_f32       v6,  s40, v6
    ds_read_b32     v8,  v2 offset:1280
    ds_read_b32     v9,  v2 offset:1408
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v14, v14, v15
    v_add_f32       v8,  v8,  v9
    v_add_f32       v14, v14, v8
    v_mul_f32       v14, s42, v14

    ; Save V[t0..t3] in wait -> decode V[t0], V[t1]
    s_waitcnt       vmcnt(0)
    ; Note: v10=V0, v11=V1, v12=V2, v13=V3 -> save v10,v11 BEFORE RF4_SOFTMAX clobbers v10,v11!
    ; Pack raw bytes V0|V1|V2|V3 into ONE VGPR v0 (free!) so v10,v11 are free for RF4_SOFTMAX!
    v_lshl_or_b32   v0,  v11, 8,  v10
    v_lshl_or_b32   v0,  v12, 16, v0
    v_lshl_or_b32   v0,  v13, 24, v0

    ; Causal mask for Pair 0 (t0=s55, t1=s55+1): mask t + M > seq_len + m to -inf!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v10, s28, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v6,  v6,  v11, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v14, v14, v11, vcc_lo

    RF4_SOFTMAX     v6,  v7, s41, 0, v7, b0
    RF4_SOFTMAX     v14, v8, s43, 1, v7, b1
    v_cvt_pkrtz_f16_f32 v6, v7, v8

    v_and_b32       v10, 0xFF, v0
    v_lshlrev_b32   v10, 1, v10
    v_bfe_u32       v11, v0, 8, 8
    v_lshlrev_b32   v11, 1, v11
    ds_read_u16     v7, v10
    ds_read_u16     v9, v11
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v7, v7, v9
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_dot2_f32_f16  v[32+\d+0], s20, v6, v[32+\d+0]
        v_dot2_f32_f16  v[32+\d+1], s21, v6, v[32+\d+1]
    .endr

    ; Sum Pair 1 (t2, t3) + softmax + P·V
    ds_read_b32     v6,  v2 offset:1536
    ds_read_b32     v7,  v2 offset:1664
    ds_read_b32     v8,  v2 offset:1792
    ds_read_b32     v9,  v2 offset:1920
    ds_read_b32     v14, v2 offset:2048
    ds_read_b32     v15, v2 offset:2176
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v6,  v6,  v7
    v_add_f32       v8,  v8,  v9
    v_add_f32       v6,  v6,  v8
    v_mul_f32       v6,  s44, v6
    ds_read_b32     v8,  v2 offset:2304
    ds_read_b32     v9,  v2 offset:2432
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v14, v14, v15
    v_add_f32       v8,  v8,  v9
    v_add_f32       v14, v14, v8
    v_mul_f32       v14, s46, v14

    ; Causal mask for Pair 1 (t2=s55+2, t3=s55+3): mask t + M > seq_len + m to -inf!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v10, s28, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s29, s55, s50
    s_add_u32       s29, s29, 2
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v6,  v6,  v11, vcc_lo
    s_add_u32       s29, s29, 1
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v14, v14, v11, vcc_lo

    RF4_SOFTMAX     v6,  v7, s45, 0, v7, b2
    RF4_SOFTMAX     v14, v8, s47, 1, v7, b3
    v_cvt_pkrtz_f16_f32 v6, v7, v8

    v_bfe_u32       v10, v0, 16, 8
    v_lshlrev_b32   v10, 1, v10
    v_bfe_u32       v11, v0, 24, 8
    v_lshlrev_b32   v11, 1, v11
    ds_read_u16     v7, v10
    ds_read_u16     v9, v11
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v7, v7, v9
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_dot2_f32_f16  v[32+\d+0], s20, v6, v[32+\d+0]
        v_dot2_f32_f16  v[32+\d+1], s21, v6, v[32+\d+1]
    .endr

    ; Ping-pong 2 KB score LDS (0 <-> 2048) -> ZERO second barrier!
    v_xor_b32       v2, 2048, v2
    v_xor_b32       v3, 2048, v3
    s_add_u32       s55, s55, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Lrf4_loop
    s_branch        .Lrf4_store

.Lrf4_tail:
    ; Handle 1..3 remaining tail KV tokens one by one
    s_lshl_b32      s28, s55, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]
    global_load_ubyte v7, v14, s[4:5]
    s_lshl_b32      s29, s55, 3
    s_load_dwordx2  s[40:41], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_lshlrev_b32   v10, 1, v6
    ds_read_u16     v10, v10
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v11, v10 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v11
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v10, (2 * \j)
    .endr
    v_mov_b32       v12, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v12, s[20+\j], v[16+\j], v12
    .endr
    ds_write_b32    v3, v12 offset:512
    s_waitcnt       lgkmcnt(0)
    s_barrier
    ds_read_b32     v12, v2 offset:512
    ds_read_b32     v6,  v2 offset:640
    ds_read_b32     v10, v2 offset:768
    ds_read_b32     v11, v2 offset:896
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12, v12, v6
    v_add_f32       v10, v10, v11
    v_add_f32       v12, v12, v10
    v_mul_f32       v12, s40, v12
    ; Causal mask for tail token t = s55: mask t + M > seq_len + m to -inf!
    s_add_u32       s28, s12, s59
    v_add_nc_u32    v10, s28, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s29, s55, s50
    v_cmp_gt_u32    vcc_lo, s29, v10
    v_cndmask_b32   v12, v12, v11, vcc_lo
    RF4_SOFTMAX     v12, v6, s41, 0, v6, bt
    v_lshlrev_b32   v10, 1, v7
    ds_read_u16     v7, v10
    s_waitcnt       lgkmcnt(0)
    v_cvt_f32_f16   v7, v7
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_fma_f32       v[32+\d+0], s20, v6, v[32+\d+0]
        v_fma_f32       v[32+\d+1], s21, v6, v[32+\d+1]
    .endr
    v_xor_b32       v2, 2048, v2
    v_xor_b32       v3, 2048, v3
    s_add_u32       s55, s55, 1
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Lrf4_tail

.Lrf4_store:
    v_add_nc_u32    v8, s59, v1
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Lrf4_exit

    v_mul_lo_u32    v6, 24, v8
    v_add_nc_u32    v6, s16, v6
    v_mul_lo_u32    v6, s51, v6
    v_add_nc_u32    v6, s17, v6

    v_lshlrev_b32   v7, 9, v6
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v7, s28, v7
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        global_store_dword v7, v[32+\d], s[8:9] offset:(\d * 4)
    .endr

    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Lrf4_exit
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v4, 0x3F317218, v4
    global_store_dwordx2 v7, v[4:5], s[10:11]

.Lrf4_exit:
    s_endpgm
