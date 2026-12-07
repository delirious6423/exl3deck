; ============================================================================
; inkling2_ultra_ops.s — Phase 10 Ultra Compute-Roof Kernels (M=32, 64, 128)
;                        for Steam Deck OLED (gfx1033, 8 CUs, 15W TDP)
;
; Live Silicon Peak Calibration (peak_tflops_bench.s):
;   - v_fma_f32:       0.823–0.944 TFLOPS (1x FP32 rate)
;   - v_dot2_f32_f16:  1.850–1.883 TFLOPS (2x FP32 rate, full FP32 accum!)
;   - v_pk_fma_f16:    1.938–2.380 TFLOPS (2x FP32 rate, FP16 accum)
;
; Ultra Kernels (all 256-byte aligned, keeping all 53 existing kernels intact):
;   1. block_fp8_gemm_ultra         — 64x64 tile, block=(128,1,1), 4-wave coop decode,
;                                     ping-pong 17 KB LDS + software-pipelined ds_read_b128!
;   2. block_fp8_shortlist_ultra    — 64x64 32K shortlist GEMM, same pipelined engine!
;   3. exl3_trellis_gemm_top8_ultra — 64x64 (4 N-tiles), block=(128,1,1), 4-wave 1-tile/wave
;                                     MCG decode + ping-pong 8 KB LDS + pipelined ds_read_b128!
;   4. flash_attn_swa_gqa_3q_ultra  — 2-Token-Per-Lane (64 tokens/Wave32!) FlashAttention-2
;                                     (2x fewer v_readlane, 2x fewer KV loads & barriers!)
; ============================================================================

.text

; --- Shared helper macros ---

.macro ULTRA_DECODE_FP8 dst, src, t1, t2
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

.macro ULTRA_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw
    v_mul_u32_u24   \dst, \s_hi16, \cw
    v_lshl_add_u32  \dst, \dst, 16, \tmp
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; 4x8 Register Outer-Product using W in v[\wb..\wb+3] and X in v[\xb..\xb+7]
.macro ULTRA_OUTER_4X8 wb, xb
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

; Software-pipelined 16-K-pair (512x v_dot2_f32_f16) 0-bank-conflict XOR-swizzled compute loop!
.macro ULTRA_PIPE16_64X64 w_off, x_off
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
        ULTRA_OUTER_4X8 4, 8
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
        ULTRA_OUTER_4X8 64, 68
    .endr
.endm

; Software-pipelined 8-K-pair (256x v_dot2_f32_f16) 0-bank-conflict EXL3 compute loop!
;   W chunk swizzle: c_n ^ ((kp & 3) << 1) -> v1 ^ ((kp & 3) << 5)
;   X chunk swizzle: c_m ^ kp              -> v2 ^ ((kp >> 1) << 5), odd kp swaps +0/+16
.macro ULTRA_PIPE8_64X64 w_off, x_off
    ds_read_b128    v[4:7],   v1 offset:(\w_off + 0)
    ds_read_b128    v[8:11],  v2 offset:(\x_off + 0)
    ds_read_b128    v[12:15], v2 offset:(\x_off + 16)
    .irp q, 0,1,2,3
        v_xor_b32       v77, 32, v1
        ds_read_b128    v[64:67], v77 offset:(\w_off + (2 * \q + 1) * 256)
        ds_read_b128    v[68:71], v2  offset:(\x_off + (2 * \q + 1) * 256 + 16)
        ds_read_b128    v[72:75], v2  offset:(\x_off + (2 * \q + 1) * 256 + 0)
        s_waitcnt       lgkmcnt(3)
        ULTRA_OUTER_4X8 4, 8
        .if \q < 3
            .if (\q == 0) || (\q == 2)
                v_xor_b32 v1, 64, v1
                v_xor_b32 v2, 32, v2
            .else
                v_xor_b32 v1, 64, v1
                v_xor_b32 v2, 96, v2
            .endif
            ds_read_b128    v[4:7],   v1 offset:(\w_off + (2 * \q + 2) * 256)
            ds_read_b128    v[8:11],  v2 offset:(\x_off + (2 * \q + 2) * 256 + 0)
            ds_read_b128    v[12:15], v2 offset:(\x_off + (2 * \q + 2) * 256 + 16)
            s_waitcnt       lgkmcnt(3)
        .else
            v_xor_b32       v1, 64, v1
            v_xor_b32       v2, 96, v2
            s_waitcnt       lgkmcnt(0)
        .endif
        ULTRA_OUTER_4X8 64, 68
    .endr
.endm

.macro ULTRA_DEC4_W64 v_raw, v_sc, lds_addr, off0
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
; 1. block_fp8_gemm_ultra
;    64x64 Coalesced 4-Wave Software-Pipelined 4x8 Outer-Product FP8 GEMM!
;    - block = (128, 1, 1) (4 waves, 16x8 thread grid -> 64 rows × 64 tokens!)
;    - 4 waves cooperatively load & decode 64 rows (ONLY 4 passes/wave = 2x less decode!)
;      and 64 tokens (4 passes/wave, 100% coalesced 8 lanes/tok!)
;    - Ping-pong 2x8 KB LDS + 1 KB LUT = 17408 B -> ZERO second s_barrier!
;    - Software-pipelined ds_read_b128 (lgkmcnt(3)) -> 512x back-to-back v_dot2_f32_f16!
;
; User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;   s[0:1]=w_fp8, s[2:3]=scales, s[4:5]=x_f16, s[6:7]=y_f32,
;   s8=K_blocks, s9=N_dim, s10=M_tokens (1..128+)
; System SGPR: s11 = tgid_x (1D: m_tile * ceil(N/64) + n_tile)
; Launch: vgprs=80, sgprs=48, user_sgprs=11, lds_bytes=17408,
;         grid=(((N+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_gemm_ultra
.p2align 8
.type block_fp8_gemm_ultra,@function

block_fp8_gemm_ultra:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfpu_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfpu_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfpu_exit

    ; Unpack 1D tgid_x (s11) -> (n_tile, m_tile)
    s_add_u32       s12, s9, 63
    s_lshr_b32      s12, s12, 6                 ; n_tiles = ceil(N / 64)
    v_cvt_f32_u32   v20, s12
    v_rcp_f32       v20, v20
    v_cvt_f32_u32   v21, s11
    v_mul_f32       v20, v21, v20
    v_cvt_u32_f32   v20, v20
    v_readfirstlane_b32 s13, v20
    s_mul_i32       s14, s13, s12
    s_cmp_gt_u32    s14, s11
    s_cbranch_scc0  .Lfpu_d1
    s_sub_u32       s13, s13, 1
    s_sub_u32       s14, s14, s12
.Lfpu_d1:
    s_sub_u32       s15, s11, s14               ; n_tile
    s_cmp_ge_u32    s15, s12
    s_cbranch_scc0  .Lfpu_d2
    s_add_u32       s13, s13, 1
    s_sub_u32       s15, s15, s12
.Lfpu_d2:
    s_lshl_b32      s23, s15, 6                 ; row_base = n_tile * 64
    s_lshl_b32      s24, s13, 6                 ; m_base   = m_tile * 64
    s_cmp_lt_u32    s23, s9
    s_cbranch_scc0  .Lfpu_exit
    s_cmp_lt_u32    s24, s10
    s_cbranch_scc0  .Lfpu_exit

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023]
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lfpu_lut_w
    s_mov_b32       s26, 0
.Lfpu_lut:
    v_add_nc_u32    v20, s26, v0
    ULTRA_DECODE_FP8 v21, v20, v22, v23
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lfpu_lut
    s_waitcnt       lgkmcnt(0)
.Lfpu_lut_w:
    s_barrier

    ; Thread compute indices (16 x 8 grid -> 64 rows × 64 tokens):
    ;   v1 = (tid & 15) * 16 (W_tile read offset)
    ;   v2 = (tid >> 4) * 32 (X_tile read offset, 0..224!)
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    ; Coalesced 4-wave load indices (8 lanes per row/token, 16 rows/toks per pass × 4 passes = 64!):
    ;   ld_k = tid & 7 (0..7), ld_i = tid >> 3 (0..15)
    ;   v3 = ld_k * 512 + ld_i * 4 (BOTH W_tile & X_tile have 256 B/kp stride!)
    v_and_b32       v20, 7, v0
    v_lshrrev_b32   v19, 3, v0                  ; ld_i (0..15)
    v_lshrrev_b32   v22, 2, v19
    v_xor_b32       v22, v22, v20
    v_lshlrev_b32   v22, 4, v22
    v_and_b32       v24, 3, v19
    v_lshlrev_b32   v24, 2, v24
    v_lshlrev_b32   v3,  9, v20                 ; ld_k * 512
    v_add_nc_u32    v3,  v3, v22
    v_add_nc_u32    v3,  v3, v24

    s_lshl_b32      s16, s8, 7                  ; K_dim
    s_lshl_b32      s17, s16, 4                 ; 16 * K_dim B (W 16-row pass stride)
    s_lshl_b32      s19, s16, 5                 ; 16 * K_dim * 2 B (X 16-tok pass stride)
    s_lshl_b32      s20, s16, 1                 ; K_dim * 2 B

    ; Base 64-bit w_ptr in v[16:17]
    v_add_nc_u32    v24, s23, v19
    v_mul_lo_u32    v16, v24, s16
    v_mul_hi_u32    v17, v24, s16
    v_lshlrev_b32   v25, 2, v20                 ; ld_k * 4 B
    v_add_co_u32    v16, vcc_lo, v25, v16
    v_add_co_ci_u32 v17, vcc_lo, 0,   v17, vcc_lo
    v_add_co_u32    v16, vcc_lo, s0,  v16
    v_add_co_ci_u32 v17, vcc_lo, s1,  v17, vcc_lo

    ; Base 64-bit x_ptr in v[28:29]
    v_add_nc_u32    v24, s24, v19
    v_mul_lo_u32    v28, v24, s20
    v_mul_hi_u32    v29, v24, s20
    v_lshlrev_b32   v25, 3, v20                 ; ld_k * 8 B
    v_add_co_u32    v28, vcc_lo, v25, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,   v29, vcc_lo
    v_add_co_u32    v28, vcc_lo, s4,  v28
    v_add_co_ci_u32 v29, vcc_lo, s5,  v29, vcc_lo

    ; All 64 rows share ONE scale row (row_base >> 7)
    s_lshr_b32      s21, s23, 7
    s_mul_i32       s21, s21, s8
    s_lshl_b32      s21, s21, 2
    s_add_u32       s2, s2, s21
    s_addc_u32      s3, s3, 0

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s25, 0                      ; k_blk = 0..K_blocks-1
    s_mov_b32       s30, 0                      ; ping-pong LDS buf (0 or 8192)
    s_mov_b32       s31, -8192

.Lfpu_kblk:
    s_lshl_b32      s26, s25, 2
    s_load_dword    s28, s[2:3], s26
    s_mov_b32       s27, 0                      ; sub = 0..3

.Lfpu_sub:
    ; 1. Coalesced load of 64 rows × 32 FP8 (ONLY 4 passes/wave -> v[4:7]!)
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

    ; 2. Coalesced load of 64 tokens × 32 FP16 (4 passes/wave -> v[8:15]!)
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

    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; 3. Write transposed 0-bank-conflict XOR-swizzled X_tile to LDS[5120..9215] (+ buf)
    v_xor_b32       v66, 64, v3
    ds_write_b32    v3,  v8  offset:5120
    ds_write_b32    v3,  v9  offset:5376
    ds_write_b32    v66, v10 offset:5120
    ds_write_b32    v66, v11 offset:5376
    ds_write_b32    v3,  v12 offset:5248
    ds_write_b32    v3,  v13 offset:5504
    ds_write_b32    v66, v14 offset:5248
    ds_write_b32    v66, v15 offset:5504

    ; 4. Decode ONLY 4 passes of 4 FP8 weights -> 0-conflict W_tile LDS[1024..5119] (+ buf)
    ULTRA_DEC4_W64  v4, s28, v3,  1024
    ULTRA_DEC4_W64  v5, s28, v66, 1024
    ULTRA_DEC4_W64  v6, s28, v3,  1152
    ULTRA_DEC4_W64  v7, s28, v66, 1152
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 5. SOFTWARE-PIPELINED 512x v_dot2_f32_f16 (ZERO lgkmcnt stalls, ZERO second barrier!)
    ULTRA_PIPE16_64X64 1024, 5120

    ; Ping-pong 8 KB LDS buffers (0 <-> 8192)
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
    s_cbranch_scc1  .Lfpu_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s8
    s_cbranch_scc1  .Lfpu_kblk

    ; 6. Store 4x8 output sub-tile: y[(m_base + (tid>>4)*8 + m), (row_base + (tid&15)*4 + r)]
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
        s_cbranch_execz .Lfpu_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s9
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lfpu_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lfpu_exit:
    s_endpgm


; ============================================================================
; 2. block_fp8_shortlist_ultra
;    64x64 Coalesced 4-Wave Software-Pipelined 32K Shortlist FP8 GEMM!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
; Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=17920,
;         grid=(((M_rows+63)/64)*((M+63)/64), 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_shortlist_ultra
.p2align 8
.type block_fp8_shortlist_ultra,@function

block_fp8_shortlist_ultra:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslu_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lslu_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslu_exit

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
    s_cbranch_scc0  .Lslu_d1
    s_sub_u32       s15, s15, 1
    s_sub_u32       s16, s16, s14
.Lslu_d1:
    s_sub_u32       s17, s13, s16
    s_cmp_ge_u32    s17, s14
    s_cbranch_scc0  .Lslu_d2
    s_add_u32       s15, s15, 1
    s_sub_u32       s17, s17, s14
.Lslu_d2:
    s_lshl_b32      s23, s17, 6                 ; row_base
    s_lshl_b32      s24, s15, 6                 ; m_base
    s_cmp_lt_u32    s23, s11
    s_cbranch_scc0  .Lslu_exit
    s_cmp_lt_u32    s24, s12
    s_cbranch_scc0  .Lslu_exit

    ; Threads 0..63 load 64 vocab row indices into LDS[17408..17663]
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

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023]
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s25, v20
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lslu_lut_w
    s_mov_b32       s26, 0
.Lslu_lut:
    v_add_nc_u32    v20, s26, v0
    ULTRA_DECODE_FP8 v21, v20, v22, v23
    v_lshlrev_b32   v22, 2, v20
    ds_write_b32    v22, v21
    s_add_u32       s26, s26, 32
    s_cmp_lt_u32    s26, 256
    s_cbranch_scc1  .Lslu_lut
.Lslu_lut_w:
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    v_and_b32       v16, 7, v0
    v_lshrrev_b32   v19, 3, v0                  ; ld_i (0..15)
    v_lshrrev_b32   v22, 2, v19
    v_xor_b32       v22, v22, v16
    v_lshlrev_b32   v22, 4, v22
    v_and_b32       v24, 3, v19
    v_lshlrev_b32   v24, 2, v24
    v_lshlrev_b32   v3,  9, v16
    v_add_nc_u32    v3,  v3, v22
    v_add_nc_u32    v3,  v3, v24
    v_lshlrev_b32   v17, 2, v16                 ; ld_k * 4 B

    s_lshl_b32      s16, s10, 7                 ; K_dim
    s_lshl_b32      s19, s16, 5                 ; 16 * K_dim * 2 B
    s_lshl_b32      s20, s16, 1                 ; K_dim * 2 B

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

.Lslu_kblk:
    s_mov_b32       s27, 0

.Lslu_sub:
    s_lshl_b32      s26, s25, 7
    s_lshl_b32      s28, s27, 5
    s_add_u32       s26, s26, s28
    v_add_nc_u32    v30, s26, v17

    ; Coalesced X load (4 passes -> v[8:15])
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

    ; Coalesced indirect W load & decode (ONLY 4 passes/wave!)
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
        .if \p == 0
            ULTRA_DEC4_W64 v4, v27, v3,  1024
        .elseif \p == 1
            ULTRA_DEC4_W64 v4, v27, v66, 1024
        .elseif \p == 2
            ULTRA_DEC4_W64 v4, v27, v3,  1152
        .else
            ULTRA_DEC4_W64 v4, v27, v66, 1152
        .endif
    .endr
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ULTRA_PIPE16_64X64 1024, 5120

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
    s_cbranch_scc1  .Lslu_sub

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Lslu_kblk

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
        s_cbranch_execz .Lslu_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s11
            s_and_saveexec_b32 s27, vcc_lo
            global_store_dword v6, v[32+8*\r+\m], s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s27
        .endr
.Lslu_sm_\m:
        s_or_b32        exec_lo, exec_lo, s26
        v_add_nc_u32    v6, s28, v6
    .endr

.Lslu_exit:
    s_endpgm


; ============================================================================
; 3. exl3_trellis_gemm_top8_ultra
;    64x64 (4 N-tiles) Cooperative 4-Wave Software-Pipelined EXL3 MoE GEMM!
;    - block = (128, 1, 1) (4 waves): EACH wave decodes ONLY 1 EXL3 16x16 tile
;      (2x less MCG decode than Phase 9!) + 4 coalesced X passes (64 tokens)!
;    - Ping-pong 2x4 KB = 8192 B LDS (ZERO second s_barrier!)
;    - Software-pipelined ds_read_b128 (lgkmcnt(3)) -> 256x back-to-back v_dot2_f32_f16!
;
; User SGPR ABI (13): IDENTICAL to exl3_trellis_gemm_top8_m!
; System SGPRs (grid_y = 8 * ceil(M/64) >= 8): s13 = tgid_x (0..N_tiles/4-1), s14 = tgid_y
; Launch: vgprs=80, sgprs=48, user_sgprs=13, lds_bytes=8192,
;         grid=(N_tiles / 4, 8 * ((M + 63) / 64), 1), block=(128, 1, 1)
; ============================================================================
.globl exl3_trellis_gemm_top8_ultra
.p2align 8
.type exl3_trellis_gemm_top8_ultra,@function

exl3_trellis_gemm_top8_ultra:
    s_lshl_b32      s33, s13, 2                 ; n_tile0 = tgid_x * 4
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  .Lexu_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lexu_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lexu_exit

    s_and_b32       s34, s14, 7                 ; slot (0..7)
    s_lshr_b32      s35, s14, 3                 ; m_tile
    s_lshl_b32      s35, s35, 6                 ; m_base = m_tile * 64
    s_cmp_lt_u32    s35, s12
    s_cbranch_scc0  .Lexu_exit

    ; wave_id (s36 = 0..3), lane (v25 = 0..31)
    v_lshrrev_b32   v26, 5, v0
    v_readfirstlane_b32 s36, v26
    v_and_b32       v25, 31, v0

    s_or_b32        s15, s2, s3
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lexu_direct
    s_lshl_b32      s15, s34, 2
    s_load_dword    s15, s[2:3], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lexu_lptr
.Lexu_direct:
    s_mov_b32       s15, s34
.Lexu_lptr:
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    ; tile_bytes = 32*k_bits (s25), tile_dwords = 8*k_bits (s21), k_row_stride (s20)
    s_lshl_b32      s25, s10, 5
    s_mul_i32       s20, s9, s25
    s_lshl_b32      s21, s10, 3

    ; Wave w (0..3) decodes ONLY 1 EXL3 tile: n_tile0 + w!
    s_add_u32       s37, s33, s36
    s_mul_i32       s16, s37, s25
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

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

    ; 0-bank-conflict W_tile LDS write offset: c_n_phys = (w*4 + (grp>>2)) ^ ((lane&3)<<1)
    v_and_b32       v24, 3, v25                 ; c_col (0..3)
    v_lshrrev_b32   v26, 4, v25                 ; g2 = (lane >> 2) >> 2 (0..1)
    s_lshl_b32      s38, s36, 2                 ; w * 4
    v_add_nc_u32    v26, s38, v26               ; c_n = w * 4 + g2
    v_lshlrev_b32   v27, 1, v24                 ; c_col << 1
    v_xor_b32       v26, v26, v27               ; c_n_phys
    v_lshlrev_b32   v26, 4, v26                 ; c_n_phys * 16 B
    v_lshrrev_b32   v27, 2, v25
    v_and_b32       v27, 3, v27                 ; g10 (0..3)
    v_lshlrev_b32   v27, 2, v27
    v_lshlrev_b32   v24, 8, v24                 ; c_col * 256 B
    v_add_nc_u32    v24, v24, v26
    v_add_nc_u32    v24, v24, v27

    ; Compute LDS read offsets: v1 = (tid & 15)*16, v2 = (tid >> 4)*32
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    ; Coalesced X load (8 lanes/token, 16 tokens/pass × 4 passes = 64 tokens!):
    ;   ld_k = tid & 7 (0..7), ld_m = tid >> 3 (0..15)
    ;   v3 = ld_k * 256 + ld_m * 4 (X_tile stride = 256 B/kp!)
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
    s_lshl_b32      s23, s8, 6                  ; K * 4 B
    s_lshl_b32      s38, s23, 4                 ; 16 * K * 4 B (16-tok pass stride)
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

    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s19, 0
    s_mov_b32       s39, 0                      ; ping-pong LDS buf (0 or 4096)
    s_mov_b32       s40, -4096

.Lexu_kloop:
    ; 1. Overlap EXL3 trellis load (1 tile/wave!) with 4 coalesced X loads!
    global_load_dword v76, v20, s[0:1] slc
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
    v_xor_b32       v66, 64, v3
    ds_write_b32    v3,  v4 offset:2048
    ds_write_b32    v66, v5 offset:2048
    ds_write_b32    v3,  v6 offset:2176
    ds_write_b32    v66, v7 offset:2176

    ; 2. Cooperative 4-wave EXL3 decode (ONLY 1 tile/wave -> 2x less MCG decode!)
    ds_bpermute_b32 v10, v21, v76
    ds_bpermute_b32 v11, v22, v76
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9,  v11, v10, v23
    v_lshrrev_b32   v12, v23, v11

    v_and_b32       v14, 0xFFFF, v9
    ULTRA_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s26
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    v_xor_b32       v67, 32, v24
    ds_write_b32    v67, v15 offset:1024

    v_alignbit_b32  v14, v12, v9, s27
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s28
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    ds_write_b32    v67, v15 offset:0

    v_alignbit_b32  v14, v12, v9, s29
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s30
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    ds_write_b32    v24, v15 offset:1024

    v_alignbit_b32  v14, v12, v9, s31
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v9, s32
    v_and_b32       v14, 0xFFFF, v14
    ULTRA_MCG_F16_U24 v8,  v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v8
    ds_write_b32    v24, v15 offset:0

    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 3. SOFTWARE-PIPELINED 256x v_dot2_f32_f16 (ZERO lgkmcnt stalls, ZERO second barrier!)
    ULTRA_PIPE8_64X64 0, 2048

    ; Ping-pong 4 KB LDS buffers (0 <-> 4096)
    s_xor_b32       s39, s39, 4096
    s_cmp_eq_u32    s39, 0
    s_cselect_b32   s24, s40, 4096
    v_add_nc_u32    v1,  s24, v1
    v_add_nc_u32    v2,  s24, v2
    v_add_nc_u32    v3,  s24, v3
    v_add_nc_u32    v24, s24, v24

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    v_add_co_u32    v28, vcc_lo, 64, v28
    v_add_co_ci_u32 v29, vcc_lo, 0,  v29, vcc_lo

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lexu_kloop

    ; 4. Store 4x8 output sub-tile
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
        s_cbranch_execz .Lexu_sm_\m
        global_store_dword v6, v[32+8*0+\m], s[6:7] offset:0
        global_store_dword v6, v[32+8*1+\m], s[6:7] offset:4
        global_store_dword v6, v[32+8*2+\m], s[6:7] offset:8
        global_store_dword v6, v[32+8*3+\m], s[6:7] offset:12
.Lexu_sm_\m:
        s_or_b32        exec_lo, exec_lo, s24
        v_add_nc_u32    v6, s28, v6
    .endr

.Lexu_exit:
    s_endpgm


; ============================================================================
; 4. flash_attn_swa_gqa_3q_ultra
;    2-Token-Per-Lane (64 Tokens/Wave32!) Compute-Roof FlashAttention-2 (M=1..128)!
;    - Lane l (0..31) owns TWO tokens: m0 = m_base + l AND m1 = m_base + 32 + l!
;      * Q0 in v[16:31], O0 in v[32:63], (m0, l0) in (v4, v5)
;      * Q1 in v[64:79], O1 in v[80:111], (m1, l1) in (v112, v113)
;      * ONE v_readlane_b32 feeds TWO v_dot2_f32_f16 -> 2x less readlane overhead!
;      * 2x fewer KV loads, 2x fewer LUT decodes, 2x fewer s_barriers!
;    - Outputs partial_out[M, 24, S, 128] & partial_ml[M, 24, S, 2] directly
;      consumed by flash_attn_merge_splitk_m!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_3q_roof, with s15:
;   s15 = (M_tokens << 25) | (S_splits << 20) | (max_seq & 0xFFFFF)
;         (supports M=1..127 — NOTE: for M=128 pass M_enc in bits 31:24 = 8 bits!
;          Wait: 8 bits M (1..255) + 4 bits S (1..15) + 20 bits max_seq = 32 bits!
;          -> s15 = (M_tokens << 24) | (S_splits << 20) | (max_seq & 0xFFFFF)!!)
; System SGPRs (grid_y = S_splits * ceil(M/64) >= 2):
;   s16 = tgid_x (q_head 0..23), s17 = tgid_y (m_tile * S_splits + split)
; Launch: vgprs=128, sgprs=64, user_sgprs=16, lds_bytes=4608,
;         grid=(24, S_splits * ((M + 63) / 64), 1), block=(128, 1, 1)  (optimal S_splits=8)
; ============================================================================
.macro ULTRA_SM vm, vl, obase, v_sc, v_pv, s_vsc, has_prev, v_prev_pv, lbl
    v_cmp_gt_f32    vcc_lo, \v_sc, \vm
    s_cbranch_vccz  .Luf_f_\lbl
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
    s_branch        .Luf_d_\lbl
.Luf_f_\lbl:
    v_sub_f32       \v_pv, \v_sc, \vm
    v_exp_f32       \v_pv, \v_pv
    v_add_f32       \vl, \vl, \v_pv
    v_mul_f32       \v_pv, \s_vsc, \v_pv
.Luf_d_\lbl:
.endm

.globl flash_attn_swa_gqa_3q_ultra
.p2align 8
.type flash_attn_swa_gqa_3q_ultra,@function

flash_attn_swa_gqa_3q_ultra:
    v_and_b32       v1, 31, v0                  ; v1 = lane = l (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s58, v2                 ; s58 = wave_id (0..3)

    ; Unpack M_tokens (bits 31:24, 1..255), S_splits (bits 23:20, 1..15), max_seq (bits 19:0)
    s_lshr_b32      s50, s15, 24                ; M_tokens (supports M=128!)
    s_bfe_u32       s51, s15, (4 << 16) | 20    ; S_splits (1..15, optimal 8)
    s_and_b32       s52, s15, 0x000FFFFF        ; max_seq
    s_lshl_b32      s53, s51, 1                 ; pair stride = S_splits * 2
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
    s_cbranch_scc0  .Luf_d1
    s_sub_u32       s59, s59, 1
    s_sub_u32       s28, s28, s51
.Luf_d1:
    s_sub_u32       s17, s17, s28               ; split
    s_cmp_ge_u32    s17, s51
    s_cbranch_scc0  .Luf_d2
    s_add_u32       s59, s59, 1
    s_sub_u32       s17, s17, s51
.Luf_d2:
    s_lshl_b32      s59, s59, 6                 ; m_base = m_tile * 64!

    s_mov_b32       s26, 0x3FB8AA3B
    v_mul_f32       v10, s14, s26
    v_readfirstlane_b32 s14, v10

    ; Wave 0 builds 512 B FP8->FP16 LUT in LDS[0..511]
    s_cmp_eq_u32    s58, 0
    s_cbranch_scc0  .Luf_lut_w
    s_mov_b32       s28, 0
.Luf_lut:
    v_add_nc_u32    v10, s28, v1
    ULTRA_DECODE_FP8 v11, v10, v8, v9
    v_cvt_f16_f32   v11, v11
    v_lshlrev_b32   v8, 1, v10
    ds_write_b16    v8, v11
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Luf_lut
    s_waitcnt       lgkmcnt(0)
.Luf_lut_w:
    s_barrier

    v_mul_f32       v10, 0x3DB504F3, s26
    v_readfirstlane_b32 s29, v10

    ; Load Q0[m_base + l] -> v[16:31] AND Q1[m_base + 32 + l] -> v[64:79]!
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mov_b32   v[16+\j], 0
        v_mov_b32   v[64+\j], 0
    .endr

    ; Q0 load
    v_add_nc_u32    v6, s59, v1
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v2, s28, v2
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Luf_q0_done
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
.Luf_q0_done:
    s_or_b32        exec_lo, exec_lo, s30

    ; Q1 load (m1 = m0 + 32)
    v_add_nc_u32    v6, 32, v6
    v_mul_lo_u32    v2, 24, v6
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2
    v_add_nc_u32    v2, s28, v2
    v_cmp_lt_u32    vcc_lo, v6, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Luf_q1_done
    .irp q4, 0,1,2,3,4,5,6,7
        global_load_dwordx4 v[8:11], v2, s[0:1] offset:(\q4 * 16)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v8,  s29, v8
        v_mul_f32       v9,  s29, v9
        v_mul_f32       v10, s29, v10
        v_mul_f32       v11, s29, v11
        v_cvt_pkrtz_f16_f32 v[64+2*\q4+0], v8,  v9
        v_cvt_pkrtz_f16_f32 v[64+2*\q4+1], v10, v11
    .endr
.Luf_q1_done:
    s_or_b32        exec_lo, exec_lo, s30

    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Luf_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Luf_full
    s_sub_u32       s18, s12, s13
.Luf_full:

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
        v_mov_b32   v[32+\d], 0
        v_mov_b32   v[80+\d], 0
    .endr

    ; Ping-pong 2 KB score LDS (LDS[512..2559] <-> LDS[2560..4607], 4 scores × 512 B: sc0_t0, sc0_t1, sc1_t0, sc1_t1)
    v_lshlrev_b32   v2, 2, v1
    s_lshl_b32      s28, s58, 7
    v_add_nc_u32    v3, s28, v2

    ; t = start_pos + split * 2 (s55), stride = S_splits * 2 (s53)
    s_lshl_b32      s55, s17, 1
    s_add_u32       s55, s55, s18
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc0  .Luf_store

.Luf_loop:
    s_lshl_b32      s28, s55, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]
    global_load_ubyte v7, v14, s[4:5]
    s_lshl_b32      s29, s55, 3

    s_add_u32       s56, s55, 1
    s_cmp_lt_u32    s56, s12
    s_cbranch_scc0  .Luf_single

    global_load_ubyte v8, v14, s[2:3] offset:128
    global_load_ubyte v9, v14, s[4:5] offset:128
    s_load_dwordx4  s[40:43], s[6:7], s29       ; (k0, v0, k1, v1)
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Batched K[t0] & K[t1] LUT decode + swizzle (amortized across 64 tokens!!)
    v_lshlrev_b32   v10, 1, v6
    v_lshlrev_b32   v11, 1, v8
    ds_read_u16     v10, v10
    ds_read_u16     v11, v11
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v14, v10 offset:0x041F
    ds_swizzle_b32  v15, v11 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v14
    v_pack_b32_f16  v11, v11, v15

    ; Q0·K0 (v12) & Q1·K0 (v116): ONE v_readlane feeds TWO v_dot2_f32_f16!
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v10, (2 * \j)
    .endr
    v_mov_b32       v12,  0
    v_mov_b32       v116, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v12,  s[20+\j], v[16+\j], v12
        v_dot2_f32_f16 v116, s[20+\j], v[64+\j], v116
    .endr

    ; Q0·K1 (v13) & Q1·K1 (v117): ONE v_readlane feeds TWO v_dot2_f32_f16!
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[20+\j], v11, (2 * \j)
    .endr
    v_mov_b32       v13,  0
    v_mov_b32       v117, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v13,  s[20+\j], v[16+\j], v13
        v_dot2_f32_f16 v117, s[20+\j], v[64+\j], v117
    .endr

    ; Write all 4 partial scores to ping-pong 2 KB LDS -> ONE barrier for 64 tokens × 2 KV!
    ds_write_b32    v3, v12  offset:512
    ds_write_b32    v3, v13  offset:1024
    ds_write_b32    v3, v116 offset:1536
    ds_write_b32    v3, v117 offset:2048
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Sum 4 dim-slices for Q0 (t0->v12, t1->v13) & Q1 (t0->v116, t1->v117)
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

    ; Online softmax for ALL 64 TOKENS!
    ULTRA_SM        v4,   v5,   32, v12,  v6,  s41, 0, v6,  q0t0
    ULTRA_SM        v4,   v5,   32, v13,  v8,  s43, 1, v6,  q0t1
    v_cvt_pkrtz_f16_f32 v6, v6, v8              ; pv0 for m0!

    ULTRA_SM        v112, v113, 80, v116, v14, s41, 0, v14, q1t0
    ULTRA_SM        v112, v113, 80, v117, v15, s43, 1, v14, q1t1
    v_cvt_pkrtz_f16_f32 v8, v14, v15            ; pv1 for m1!

    ; Decode V[t0] (v7) & V[t1] (v9) ONCE -> ONE v_readlane feeds TWO v_dot2_f32_f16!!
    v_lshlrev_b32   v10, 1, v7
    v_lshlrev_b32   v11, 1, v9
    ds_read_u16     v7, v10
    ds_read_u16     v9, v11
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v7, v7, v9

    ; 64x v_dot2_f32_f16 with ONLY 32x v_readlane_b32 (2x higher compute density!)
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_dot2_f32_f16  v[32+\d+0], s20, v6, v[32+\d+0]
        v_dot2_f32_f16  v[80+\d+0], s20, v8, v[80+\d+0]
        v_dot2_f32_f16  v[32+\d+1], s21, v6, v[32+\d+1]
        v_dot2_f32_f16  v[80+\d+1], s21, v8, v[80+\d+1]
    .endr

    v_xor_b32       v2, 2048, v2
    v_xor_b32       v3, 2048, v3
    s_add_u32       s55, s55, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Luf_loop
    s_branch        .Luf_store

.Luf_single:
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
    v_mov_b32       v12,  0
    v_mov_b32       v116, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v12,  s[20+\j], v[16+\j], v12
        v_dot2_f32_f16 v116, s[20+\j], v[64+\j], v116
    .endr
    ds_write_b32    v3, v12  offset:512
    ds_write_b32    v3, v116 offset:1536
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
    ULTRA_SM        v4,   v5,   32, v12,  v6, s41, 0, v6, q0ts
    ULTRA_SM        v112, v113, 80, v116, v8, s41, 0, v8, q1ts
    v_lshlrev_b32   v10, 1, v7
    ds_read_u16     v7, v10
    s_waitcnt       lgkmcnt(0)
    v_cvt_f32_f16   v7, v7
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s20, v7, (\d + 0)
        v_readlane_b32  s21, v7, (\d + 1)
        v_fma_f32       v[32+\d+0], s20, v6, v[32+\d+0]
        v_fma_f32       v[80+\d+0], s20, v8, v[80+\d+0]
        v_fma_f32       v[32+\d+1], s21, v6, v[32+\d+1]
        v_fma_f32       v[80+\d+1], s21, v8, v[80+\d+1]
    .endr

.Luf_store:
    ; Store O0 & ml0 for m0 = m_base + l < M_tokens
    v_add_nc_u32    v8, s59, v1
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Luf_st1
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
    s_cbranch_scc0  .Luf_st1
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v4, 0x3F317218, v4
    global_store_dwordx2 v7, v[4:5], s[10:11]
.Luf_st1:
    s_or_b32        exec_lo, exec_lo, s30

    ; Store O1 & ml1 for m1 = m_base + 32 + l < M_tokens
    v_add_nc_u32    v8, 32, v8
    v_cmp_lt_u32    vcc_lo, v8, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Luf_exit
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
    s_cbranch_scc0  .Luf_exit
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v112, 0x3F317218, v112
    global_store_dwordx2 v7, v[112:113], s[10:11]

.Luf_exit:
    s_endpgm
