; ============================================================================
; inkling2_tiled_ops.s — Phase 8 LDS-Tiled M=16/32 Compute-Roof Kernels
;                        for Steam Deck OLED (gfx1033, Wave32, 8 CUs)
;
; Pushes 8-CU RDNA 2 toward its 3.2 TFLOPS FP16 (v_dot2_f32_f16) compute roof
; via cooperative multi-wave LDS weight/KV tiling across M=16 and M=32 tokens!
;
; Kernels included (all 256-byte aligned for PM4 COMPUTE_PGM_LO):
;   1. exl3_trellis_gemm_top8_tiled   — Cooperative 4-wave MCG decode -> 512 B LDS
;                                       (4x less MCG decode/wave, M=1..32)
;   2. block_fp8_gemm_lut_tiled       — Cooperative 4-wave FP8-LUT decode -> 1 KB LDS
;                                       (4 rows × 8 tok/wave = 64x v_dot2_f32_f16!)
;   3. block_fp8_shortlist_lut_tiled  — Cooperative 4-wave 32K Shortlist FP8-LUT GEMM
;                                       (4 rows × 8 tok/wave = 64x v_dot2_f32_f16!)
;   4. flash_attn_swa_gqa_3q_tiled_m  — Cooperative 8-wave KV-tiled 32K FlashAttention
;                                       (1 SINGLE pass over 32K KV for ALL M=1..32!)
; ============================================================================

.text

; --- Shared helper macros ---

.macro TILED_DECODE_FP8 dst, src, t1, t2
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

.macro TILED_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw
    v_mul_u32_u24   \dst, \s_hi16, \cw
    v_lshl_add_u32  \dst, \dst, 16, \tmp
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

.macro TILED_DOT8 abase, xbase, w_pk
    v_dot2_f32_f16  v[\abase+0], \w_pk, v[\xbase+0], v[\abase+0]
    v_dot2_f32_f16  v[\abase+1], \w_pk, v[\xbase+1], v[\abase+1]
    v_dot2_f32_f16  v[\abase+2], \w_pk, v[\xbase+2], v[\abase+2]
    v_dot2_f32_f16  v[\abase+3], \w_pk, v[\xbase+3], v[\abase+3]
    v_dot2_f32_f16  v[\abase+4], \w_pk, v[\xbase+4], v[\abase+4]
    v_dot2_f32_f16  v[\abase+5], \w_pk, v[\xbase+5], v[\abase+5]
    v_dot2_f32_f16  v[\abase+6], \w_pk, v[\xbase+6], v[\abase+6]
    v_dot2_f32_f16  v[\abase+7], \w_pk, v[\xbase+7], v[\abase+7]
.endm

.macro TILED_WAVE32_SUM3 a, b, c, t0, t1, t2
    ds_swizzle_b32    \t0, \a offset:0x041F
    ds_swizzle_b32    \t1, \b offset:0x041F
    ds_swizzle_b32    \t2, \c offset:0x041F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    ds_swizzle_b32    \t0, \a offset:0x081F
    ds_swizzle_b32    \t1, \b offset:0x081F
    ds_swizzle_b32    \t2, \c offset:0x081F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    ds_swizzle_b32    \t0, \a offset:0x101F
    ds_swizzle_b32    \t1, \b offset:0x101F
    ds_swizzle_b32    \t2, \c offset:0x101F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    ds_swizzle_b32    \t0, \a offset:0x201F
    ds_swizzle_b32    \t1, \b offset:0x201F
    ds_swizzle_b32    \t2, \c offset:0x201F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_permlanex16_b32 \t0, \a, 0, 0
    v_permlanex16_b32 \t1, \b, 0, 0
    v_permlanex16_b32 \t2, \c, 0, 0
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
.endm

.macro TILED_WAVE32_SUM4 a, b, c, d, t0, t1, t2, t3
    ds_swizzle_b32    \t0, \a offset:0x041F
    ds_swizzle_b32    \t1, \b offset:0x041F
    ds_swizzle_b32    \t2, \c offset:0x041F
    ds_swizzle_b32    \t3, \d offset:0x041F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_add_f32         \d, \d, \t3
    ds_swizzle_b32    \t0, \a offset:0x081F
    ds_swizzle_b32    \t1, \b offset:0x081F
    ds_swizzle_b32    \t2, \c offset:0x081F
    ds_swizzle_b32    \t3, \d offset:0x081F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_add_f32         \d, \d, \t3
    ds_swizzle_b32    \t0, \a offset:0x101F
    ds_swizzle_b32    \t1, \b offset:0x101F
    ds_swizzle_b32    \t2, \c offset:0x101F
    ds_swizzle_b32    \t3, \d offset:0x101F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_add_f32         \d, \d, \t3
    ds_swizzle_b32    \t0, \a offset:0x201F
    ds_swizzle_b32    \t1, \b offset:0x201F
    ds_swizzle_b32    \t2, \c offset:0x201F
    ds_swizzle_b32    \t3, \d offset:0x201F
    s_waitcnt         lgkmcnt(0)
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_add_f32         \d, \d, \t3
    v_permlanex16_b32 \t0, \a, 0, 0
    v_permlanex16_b32 \t1, \b, 0, 0
    v_permlanex16_b32 \t2, \c, 0, 0
    v_permlanex16_b32 \t3, \d, 0, 0
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
    v_add_f32         \d, \d, \t3
.endm

; Load up to 8 tokens (s24 = m_cnt, 0..8) from s[4:5] (stride s23) into v[32:47]
; Batches 4 tokens (8 global_load_dwordx2) per s_waitcnt vmcnt(0) -> 2x fewer stalls!
.macro TILED_LOAD_X_PACK8
    s_cmp_eq_u32    s24, 0
    s_cbranch_scc1  91f
    s_mov_b32       s26, s4
    s_mov_b32       s27, s5
    ; Batch 0: tokens 0..3 (up to 8 dwordx2 loads in flight -> 1 wait!)
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    1, s24
    s_cbranch_scc0  80f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_cmp_lt_u32    2, s24
    s_cbranch_scc0  81f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[56:57], v5, s[26:27]
    global_load_dwordx2 v[58:59], v6, s[26:27]
    s_cmp_lt_u32    3, s24
    s_cbranch_scc0  82f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[60:61], v5, s[26:27]
    global_load_dwordx2 v[62:63], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_cvt_pkrtz_f16_f32 v33, v55, v54
    v_cvt_pkrtz_f16_f32 v41, v53, v52
    v_cvt_pkrtz_f16_f32 v34, v59, v58
    v_cvt_pkrtz_f16_f32 v42, v57, v56
    v_cvt_pkrtz_f16_f32 v35, v63, v62
    v_cvt_pkrtz_f16_f32 v43, v61, v60
    s_branch        83f
80: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_mov_b32       v33, 0
    v_mov_b32       v41, 0
    s_branch        99f
81: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_cvt_pkrtz_f16_f32 v33, v55, v54
    v_cvt_pkrtz_f16_f32 v41, v53, v52
    s_branch        99f
82: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_cvt_pkrtz_f16_f32 v33, v55, v54
    v_cvt_pkrtz_f16_f32 v41, v53, v52
    v_cvt_pkrtz_f16_f32 v34, v59, v58
    v_cvt_pkrtz_f16_f32 v42, v57, v56
    s_branch        98f
83:
    ; Batch 1: tokens 4..7 (up to 8 dwordx2 loads in flight -> 1 wait!)
    s_cmp_lt_u32    4, s24
    s_cbranch_scc0  97f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    5, s24
    s_cbranch_scc0  84f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_cmp_lt_u32    6, s24
    s_cbranch_scc0  85f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[56:57], v5, s[26:27]
    global_load_dwordx2 v[58:59], v6, s[26:27]
    s_cmp_lt_u32    7, s24
    s_cbranch_scc0  86f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[60:61], v5, s[26:27]
    global_load_dwordx2 v[62:63], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    v_cvt_pkrtz_f16_f32 v37, v55, v54
    v_cvt_pkrtz_f16_f32 v45, v53, v52
    v_cvt_pkrtz_f16_f32 v38, v59, v58
    v_cvt_pkrtz_f16_f32 v46, v57, v56
    v_cvt_pkrtz_f16_f32 v39, v63, v62
    v_cvt_pkrtz_f16_f32 v47, v61, v60
    s_branch        91f
84: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    s_branch        96f
85: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    v_cvt_pkrtz_f16_f32 v37, v55, v54
    v_cvt_pkrtz_f16_f32 v45, v53, v52
    s_branch        95f
86: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    v_cvt_pkrtz_f16_f32 v37, v55, v54
    v_cvt_pkrtz_f16_f32 v45, v53, v52
    v_cvt_pkrtz_f16_f32 v38, v59, v58
    v_cvt_pkrtz_f16_f32 v46, v57, v56
    s_branch        94f
99: v_mov_b32 v34, 0
    v_mov_b32 v42, 0
98: v_mov_b32 v35, 0
    v_mov_b32 v43, 0
97: v_mov_b32 v36, 0
    v_mov_b32 v44, 0
96: v_mov_b32 v37, 0
    v_mov_b32 v45, 0
95: v_mov_b32 v38, 0
    v_mov_b32 v46, 0
94: v_mov_b32 v39, 0
    v_mov_b32 v47, 0
91:
.endm


; ============================================================================
; 1. exl3_trellis_gemm_top8_tiled
;    Cooperative 4-Wave LDS-Tiled EXL3 MoE GEMM for M=1..32 tokens!
;    - block = (128, 1, 1) (4 waves), grid = (N_tiles, 8, 1), LDS = 512 B.
;    - Each of the 4 waves decodes ONLY 1/4 of the 16×16 EXL3 weight tile
;      (2× u24-MCG instead of 8× -> 4× less MCG decode!) into 512 B LDS.
;    - All 4 waves share that 512 B LDS tile and each computes up to 8 tokens
;      (4 tok/wave for M=16, 8 tok/wave for M=32) via 32× v_dot2_f32_f16!
;
; User SGPR ABI (13): IDENTICAL to exl3_trellis_gemm_top8_m!
;   s[0:1] = expert_ptrs_va (u64[128] if router_idx!=0, else u64[8])
;   s[2:3] = router_idx_va  (u32[8], or 0 for direct slot indexing)
;   s[4:5] = x_rot_va       (FP32[M, K] or FP32[8, M, K])
;   s[6:7] = y_pre_va       (FP32[8, M, N])
;   s8     = K_tiles        (K / 16)
;   s9     = N_tiles        (N / 16)
;   s10    = k_bits         (2 or 3)
;   s11    = x_slot_stride  (0 for gate/up, M*K for down)
;   s12    = M_tokens       (1..32)
; System SGPRs (grid_y=8 > 1): s13 = tgid_x (n_tile), s14 = tgid_y (slot 0..7)
; Launch: vgprs=64, sgprs=40, user_sgprs=13, lds_bytes=1024,
;         grid=(N_tiles, 8, 1), block=(128, 1, 1)
; ============================================================================
.globl exl3_trellis_gemm_top8_tiled
.p2align 8
.type exl3_trellis_gemm_top8_tiled,@function

exl3_trellis_gemm_top8_tiled:
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Lext_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lext_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lext_exit

    ; Extract wave_id (s28 = 0..3) and lane (v0 = 0..31)
    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s28, v1                 ; wave_id (0..3)
    v_and_b32       v0, 31, v0                  ; lane (0..31)

    ; Partition M_tokens across 4 waves: m_per_wave = (M + 3) >> 2 (1..8)
    s_add_u32       s29, s12, 3
    s_lshr_b32      s29, s29, 2                 ; m_per_wave (4 for M=16, 8 for M=32)
    s_mul_i32       s30, s28, s29               ; m_base = wave_id * m_per_wave
    s_sub_u32       s24, s12, s30
    s_cmp_lt_u32    s30, s12
    s_cselect_b32   s24, s24, 0
    s_min_u32       s24, s24, s29               ; s24 = m_cnt (0..8) for this wave!

    ; Indirect or direct expert pointer lookup
    s_or_b32        s15, s2, s3
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lext_direct
    s_lshl_b32      s15, s14, 2
    s_load_dword    s15, s[2:3], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lext_load_ptr
.Lext_direct:
    s_mov_b32       s15, s14
.Lext_load_ptr:
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    ; Token stride in x_rot = K_tiles * 64 B (s23)
    s_lshl_b32      s23, s8, 6

    ; Advance x_rot_va by (slot * x_slot_stride) * 4 B + m_base * K * 4 B
    s_mul_i32       s15, s14, s11
    s_lshl_b32      s15, s15, 2
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
    s_mul_i32       s15, s30, s23
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0

    ; Advance y_pre_va by (slot * M + m_base) * N_tiles * 64 B
    s_mul_i32       s15, s14, s12
    s_add_u32       s15, s15, s30
    s_mul_i32       s15, s15, s9
    s_lshl_b32      s15, s15, 6
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    ; tile_bytes = 32*k_bits, tile_dwords = 8*k_bits, k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s15, s10, 5
    s_mul_i32       s20, s9, s15
    s_lshl_b32      s21, s10, 3

    ; Advance trellis_ptr to n_tile = s13
    s_mul_i32       s16, s13, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Per-wave bit offsets for cooperative 1/4 MCG decode:
    ;   s31 = wave_id * 2 * k_bits (0, 2k, 4k, 6k)
    ;   s32 = s31 + k_bits         (k, 3k, 5k, 7k)
    s_mul_i32       s31, s28, s10
    s_lshl_b32      s31, s31, 1
    s_add_u32       s32, s31, s10

    ; Coalesced dword load offset (v7)
    s_sub_u32       s15, s21, 1
    v_min_u32       v7, s15, v0
    v_lshlrev_b32   v7, 2, v7

    ; Official exl3_dq.cuh bpermute addresses: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    v_add_nc_u32    v5, 1, v0
    v_mul_lo_u32    v5, v5, s21
    v_sub_nc_u32    v2, 0, v5
    v_and_b32       v2, 31, v2
    v_sub_nc_u32    v3, v5, 1
    v_lshrrev_b32   v3, 5, v3
    v_lshlrev_b32   v4, 3, v0
    v_add_nc_u32    v4, 1, v4
    v_mul_lo_u32    v4, v4, s10
    v_lshlrev_b32   v5, 5, s21
    v_sub_nc_u32    v5, v5, 16
    v_add_nc_u32    v4, v4, v5
    v_lshrrev_b32   v4, 5, v4
    v_cmp_le_u32    vcc_lo, s21, v4
    v_sub_nc_u32    v5, v4, s21
    v_cndmask_b32   v4, v4, v5, vcc_lo
    v_lshlrev_b32   v3, 2, v3
    v_lshlrev_b32   v4, 2, v4

    ; x_rot dwordx2 offsets: v5=(r0,r1), v6=(r2,r3)
    v_and_b32       v5, 3, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v6, 32, v5

    ; LDS offsets: v9 = lane*4 (read base), v10 = wave_id*128 + lane*4 (write)
    v_lshlrev_b32   v9, 2, v0
    s_lshl_b32      s15, s28, 7
    v_add_nc_u32    v10, s15, v9

    ; Full-rate u24 MCG constants
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60

    ; Zero all 16 FP32 accumulators (8 tokens × c0, 8 tokens × c1)
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s19, 0                      ; k_tile = 0

.Lext_k_loop:
    ; 1. Coalesced trellis load (L1-shared across all 4 waves on same CU!)
    global_load_dword v8, v7, s[0:1] slc
    ; 2. Overlap wave's x_rot loads with trellis fetch!
    TILED_LOAD_X_PACK8
    s_waitcnt       vmcnt(0)

    ; 3. Cooperative 1/4 MCG decode: each wave decodes ONLY 1 pair (2× u24-MCG!) -> 512 B LDS
    ds_bpermute_b32 v11, v3, v8
    ds_bpermute_b32 v12, v4, v8
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v1,  v12, v11, v2           ; bits [0..31]
    v_lshrrev_b32   v12, v2,  v12               ; bits [32..63]

    v_alignbit_b32  v14, v12, v1, s31
    v_and_b32       v14, 0xFFFF, v14
    TILED_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v1, s32
    v_and_b32       v14, 0xFFFF, v14
    TILED_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    ds_write_b32    v10, v15
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 4. All 4 waves read ALL 4 decoded weight pairs from 512 B LDS -> 1 wait!
    ds_read_b32     v12, v9 offset:0            ; (r3,r2,c1)
    ds_read_b32     v13, v9 offset:128          ; (r1,r0,c1)
    ds_read_b32     v14, v9 offset:256          ; (r3,r2,c0)
    ds_read_b32     v15, v9 offset:384          ; (r1,r0,c0)
    s_waitcnt       lgkmcnt(0)

    ; 5. 32 back-to-back v_dot2_f32_f16!
    TILED_DOT8      24, 32, v12
    TILED_DOT8      24, 40, v13
    TILED_DOT8      16, 32, v14
    TILED_DOT8      16, 40, v15

    ; Ping-pong 512 B LDS buffers (0 <-> 512) -> eliminates second s_barrier!
    v_xor_b32       v9,  512, v9
    v_xor_b32       v10, 512, v10
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lext_k_loop

    ; 6. Batched 4-lane reduce & store wave's m_cnt tokens
    s_cmp_eq_u32    s24, 0
    s_cbranch_scc1  .Lext_exit
    .irp b, 16,20,24,28
        ds_swizzle_b32  v48, v[\b+0] offset:0x041F
        ds_swizzle_b32  v49, v[\b+1] offset:0x041F
        ds_swizzle_b32  v50, v[\b+2] offset:0x041F
        ds_swizzle_b32  v51, v[\b+3] offset:0x041F
        s_waitcnt       lgkmcnt(0)
        v_add_f32       v[\b+0], v[\b+0], v48
        v_add_f32       v[\b+1], v[\b+1], v49
        v_add_f32       v[\b+2], v[\b+2], v50
        v_add_f32       v[\b+3], v[\b+3], v51
        ds_swizzle_b32  v48, v[\b+0] offset:0x081F
        ds_swizzle_b32  v49, v[\b+1] offset:0x081F
        ds_swizzle_b32  v50, v[\b+2] offset:0x081F
        ds_swizzle_b32  v51, v[\b+3] offset:0x081F
        s_waitcnt       lgkmcnt(0)
        v_add_f32       v[\b+0], v[\b+0], v48
        v_add_f32       v[\b+1], v[\b+1], v49
        v_add_f32       v[\b+2], v[\b+2], v50
        v_add_f32       v[\b+3], v[\b+3], v51
    .endr

    v_and_b32       v48, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v48
    s_and_saveexec_b32 s25, vcc_lo
    s_cbranch_execz .Lext_exit

    s_lshl_b32      s26, s13, 6                 ; n_tile * 64 B
    s_add_u32       s6, s6, s26
    s_addc_u32      s7, s7, 0
    s_lshl_b32      s27, s9, 6                  ; N * 4 B (token stride in y_pre)

    v_lshrrev_b32   v48, 2, v0                  ; c0
    v_lshlrev_b32   v48, 2, v48                 ; c0 * 4 B
    v_add_nc_u32    v49, 32, v48                ; (c0 + 8) * 4 B

    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s24
        s_cbranch_scc0  .Lext_exit
        global_store_dword v48, v[16+\m], s[6:7]
        global_store_dword v49, v[24+\m], s[6:7]
        s_add_u32       s6, s6, s27
        s_addc_u32      s7, s7, 0
    .endr

.Lext_exit:
    s_endpgm


; ============================================================================
; Helper macro for Cooperative 4-Wave FP8-LUT GEMM inner loop & store
; Used by both block_fp8_gemm_lut_tiled and block_fp8_shortlist_lut_tiled!
;
; Preconditions:
;   v0 = lane (0..31), v1 = lane*4, v2 = lane*8, v3 = wave_id*256 + lane*8
;   s[14:15] = w_row_ptr for this wave's assigned row (or 0 if OOB)
;   s[16:17] = scale_row_ptr for this wave's assigned row (or 0 if OOB)
;   s[4:5]   = x_ptr advanced to wave's m_base
;   s[6:7]   = y_ptr advanced to (m_base * N + row_base) * 4 B
;   s13      = x token stride (K_dim * 2 B)
;   s28      = wave_id (0..3)
;   s29      = row_valid (1 if row_base + wave_id < N, else 0)
;   s30      = m_cnt (0..8 tokens owned by this wave)
;   s31      = n_cnt (1..4 valid rows in this WG)
;   s32      = K_blocks
;   s33      = y token stride (N * 4 B)
; LDS layout (2560 B):
;   [0..1023]    = 1 KB FP8->FP16 LUT (256 × u32)
;   [1024..2047] = 1 KB decoded 4-row × 128-K FP16 weight tile (4 × 32 × 8 B)
;   [2048..2063] = 16 B block scales (4 × f32)
; ============================================================================
.macro TILED_FP8_CORE lbl
    ; Wave 0 builds 1 KB FP8->FP16 LUT in LDS[0..1023] ONCE
    s_cmp_eq_u32    s28, 0
    s_cbranch_scc0  .L\lbl\()_lut_w
    s_mov_b32       s18, 0
.L\lbl\()_lut:
    v_add_nc_u32    v12, s18, v0
    TILED_DECODE_FP8 v13, v12, v14, v15
    v_cvt_f16_f32   v13, v13
    v_lshlrev_b32   v14, 2, v12
    ds_write_b32    v14, v13
    s_add_u32       s18, s18, 32
    s_cmp_lt_u32    s18, 256
    s_cbranch_scc1  .L\lbl\()_lut
    s_waitcnt       lgkmcnt(0)
.L\lbl\()_lut_w:
    s_barrier

    ; Zero all 32 FP32 accumulators (4 rows × 8 tokens in v[16:47])
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s18, 0                      ; k_blk = 0

.L\lbl\()_kloop:
    ; 1. Cooperative 4-wave FP8 weight load + scale load (1 row per wave!)
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc1  .L\lbl\()_w_oob
    s_lshl_b32      s19, s18, 2
    s_load_dword    s20, s[16:17], s19          ; block scale for this wave's row
    global_load_dword v4, v1, s[14:15] slc      ; 4 FP8 weights for this wave's row
    s_branch        .L\lbl\()_xload
.L\lbl\()_w_oob:
    s_mov_b32       s20, 0
    v_mov_b32       v4, 0

.L\lbl\()_xload:
    ; 2. Overlap wave's m_cnt (0..8) FP16 x loads into v[48:63] (batched 4 loads/wait!)
    s_cmp_eq_u32    s30, 0
    s_cbranch_scc1  .L\lbl\()_w_dec
    s_mov_b32       s22, s4
    s_mov_b32       s23, s5
    global_load_dwordx2 v[48:49], v2, s[22:23]
    s_cmp_lt_u32    1, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[50:51], v2, s[22:23]
    s_cmp_lt_u32    2, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[52:53], v2, s[22:23]
    s_cmp_lt_u32    3, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[54:55], v2, s[22:23]
    s_cmp_lt_u32    4, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[56:57], v2, s[22:23]
    s_cmp_lt_u32    5, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[58:59], v2, s[22:23]
    s_cmp_lt_u32    6, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[60:61], v2, s[22:23]
    s_cmp_lt_u32    7, s30
    s_cbranch_scc0  .L\lbl\()_w_dec
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[62:63], v2, s[22:23]

.L\lbl\()_w_dec:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    ; 3. Decode 4 FP8 weights via 1 KB LDS LUT -> pack into v[6:7] -> write to LDS[1024 + w*256 + lane*8]
    v_and_b32       v12, 0xFF, v4
    v_lshlrev_b32   v12, 2, v12
    ds_read_b32     v6,  v12
    v_bfe_u32       v13, v4, 8, 8
    v_lshlrev_b32   v13, 2, v13
    ds_read_b32     v7,  v13
    v_bfe_u32       v14, v4, 16, 8
    v_lshlrev_b32   v14, 2, v14
    ds_read_b32     v8,  v14
    v_bfe_u32       v15, v4, 24, 8
    v_lshlrev_b32   v15, 2, v15
    ds_read_b32     v9,  v15
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v6,  v6, v7
    v_pack_b32_f16  v7,  v8, v9
    ds_write_b64    v3,  v[6:7] offset:1024

    ; Lane 0 writes this wave's block scale to LDS[2048 + wave_id*4]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s21, vcc_lo
    s_lshl_b32      s19, s28, 2
    v_mov_b32       v12, s19
    v_mov_b32       v13, s20
    ds_write_b32    v12, v13 offset:2048
    s_or_b32        exec_lo, exec_lo, s21

    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 4. All 4 waves read ALL 4 decoded rows + ALL 4 scales from LDS -> 1 wait!
    ds_read_b64     v[4:5],   v2 offset:1024    ; row 0 (w01, w23)
    ds_read_b64     v[6:7],   v2 offset:1280    ; row 1
    ds_read_b64     v[8:9],   v2 offset:1536    ; row 2
    ds_read_b64     v[10:11], v2 offset:1792    ; row 3
    v_mov_b32       v12, 0
    ds_read_b128    v[12:15], v12 offset:2048   ; scale[0..3]
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s24, v12                ; scale[0]
    v_readfirstlane_b32 s25, v13                ; scale[1]
    v_readfirstlane_b32 s26, v14                ; scale[2]
    v_readfirstlane_b32 s27, v15                ; scale[3]

    ; 5. COMPUTE STORM: 4 rows × m_cnt (up to 8) tokens = 64× v_dot2_f32_f16 + 32× v_fma_f32!
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s30
        s_cbranch_scc0  .L\lbl\()_knext
        v_dot2_f32_f16  v12, v4,  v[48+2*\m], 0
        v_dot2_f32_f16  v13, v6,  v[48+2*\m], 0
        v_dot2_f32_f16  v14, v8,  v[48+2*\m], 0
        v_dot2_f32_f16  v15, v10, v[48+2*\m], 0
        v_dot2_f32_f16  v12, v5,  v[49+2*\m], v12
        v_dot2_f32_f16  v13, v7,  v[49+2*\m], v13
        v_dot2_f32_f16  v14, v9,  v[49+2*\m], v14
        v_dot2_f32_f16  v15, v11, v[49+2*\m], v15
        v_fma_f32       v[16+\m], v12, s24, v[16+\m]
        v_fma_f32       v[24+\m], v13, s25, v[24+\m]
        v_fma_f32       v[32+\m], v14, s26, v[32+\m]
        v_fma_f32       v[40+\m], v15, s27, v[40+\m]
    .endr

.L\lbl\()_knext:
    s_barrier                                   ; protect 1 KB weight LDS before next k_blk!
    s_add_u32       s14, s14, 128               ; w_row += 128 B
    s_addc_u32      s15, s15, 0
    s_add_u32       s4, s4, 256                 ; x_ptr += 256 B (128 FP16)
    s_addc_u32      s5, s5, 0
    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s32
    s_cbranch_scc1  .L\lbl\()_kloop

    ; 6. Batched Wave32 reduce (4 rows at a time!) & lane 0 store y[m_base + m, row_base + 0..n_cnt-1]
    s_cmp_eq_u32    s30, 0
    s_cbranch_scc1  .L\lbl\()_exit
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s30
        s_cbranch_scc0  .L\lbl\()_st
        TILED_WAVE32_SUM4 v[16+\m], v[24+\m], v[32+\m], v[40+\m], v12, v13, v14, v15
    .endr

.L\lbl\()_st:
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s21, vcc_lo
    s_cbranch_execz .L\lbl\()_exit

    v_mov_b32       v12, 0
    v_mov_b32       v13, 4
    v_mov_b32       v14, 8
    v_mov_b32       v15, 12
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s30
        s_cbranch_scc0  .L\lbl\()_exit
        global_store_dword v12, v[16+\m], s[6:7]
        s_cmp_lt_u32    1, s31
        s_cbranch_scc0  .L\lbl\()_sn_\m
        global_store_dword v13, v[24+\m], s[6:7]
        s_cmp_lt_u32    2, s31
        s_cbranch_scc0  .L\lbl\()_sn_\m
        global_store_dword v14, v[32+\m], s[6:7]
        s_cmp_lt_u32    3, s31
        s_cbranch_scc0  .L\lbl\()_sn_\m
        global_store_dword v15, v[40+\m], s[6:7]
.L\lbl\()_sn_\m:
        s_add_u32       s6, s6, s33
        s_addc_u32      s7, s7, 0
    .endr

.L\lbl\()_exit:
    s_endpgm
.endm


; ============================================================================
; 2. block_fp8_gemm_lut_tiled
;    Cooperative 4-Wave Dense 128x128 OCP FP8-LUT GEMM for M=1..32 tokens!
;
; User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K])
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K])
;   s[6:7] = y_ptr       (FP32[M, N])
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim
;   s10    = M_tokens    (1..32)
; System SGPR: s11 = tgid_x (row_group 0..ceil(N/4)-1, row_base = tgid_x * 4)
; Launch: vgprs=64, sgprs=40, user_sgprs=11, lds_bytes=2560,
;         grid=((N+3)/4, 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_gemm_lut_tiled
.p2align 8
.type block_fp8_gemm_lut_tiled,@function

block_fp8_gemm_lut_tiled:
    s_lshl_b32      s12, s11, 2                 ; row_base = tgid_x * 4
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lftd_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lftd_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lftd_exit

    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s28, v1                 ; wave_id (0..3)
    v_and_b32       v0, 31, v0                  ; lane (0..31)
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B
    s_lshl_b32      s19, s28, 8                 ; wave_id * 256 B
    v_add_nc_u32    v3, s19, v2                 ; wave_id * 256 + lane * 8

    ; n_cnt = min(4, N - row_base) (s31), row = row_base + wave_id
    s_sub_u32       s31, s9, s12
    s_min_u32       s31, s31, 4
    s_add_u32       s19, s12, s28               ; this wave's row
    s_cmp_lt_u32    s19, s9
    s_cselect_b32   s29, 1, 0                   ; row_valid

    ; Partition M_tokens across 4 waves: m_per_wave = (M + 3) >> 2
    s_add_u32       s20, s10, 3
    s_lshr_b32      s20, s20, 2
    s_mul_i32       s21, s28, s20               ; m_base
    s_sub_u32       s30, s10, s21
    s_cmp_lt_u32    s21, s10
    s_cselect_b32   s30, s30, 0
    s_min_u32       s30, s30, s20               ; m_cnt (0..8)

    ; K_dim, x token stride (s13), y token stride (s33), K_blocks (s32)
    s_mov_b32       s32, s8
    s_lshl_b32      s22, s8, 7                  ; K_dim
    s_lshl_b32      s13, s22, 1                 ; K_dim * 2 B
    s_lshl_b32      s33, s9, 2                  ; N_dim * 4 B

    ; w_row_ptr = w_fp8_ptr + row * K_dim (64-bit)
    s_mul_i32       s14, s19, s22
    s_mul_hi_u32    s15, s19, s22
    s_add_u32       s14, s0, s14
    s_addc_u32      s15, s1, s15

    ; scale_row_ptr = scale_ptr + (row >> 7) * K_blocks * 4
    s_lshr_b32      s16, s19, 7
    s_mul_i32       s16, s16, s8
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    ; Advance x_ptr by m_base * K_dim * 2 B
    s_mul_i32       s20, s21, s13
    s_add_u32       s4, s4, s20
    s_addc_u32      s5, s5, 0

    ; Advance y_ptr by (m_base * N + row_base) * 4 B
    s_mul_i32       s20, s21, s9
    s_add_u32       s20, s20, s12
    s_lshl_b32      s20, s20, 2
    s_add_u32       s6, s6, s20
    s_addc_u32      s7, s7, 0

    TILED_FP8_CORE  ftd


; ============================================================================
; 3. block_fp8_shortlist_lut_tiled
;    Cooperative 4-Wave 32K Shortlist OCP FP8-LUT GEMM for M=1..32 tokens!
;
; User SGPR ABI (13): IDENTICAL to block_fp8_shortlist_lut_m!
;   s[0:1] = w_fp8_ptr   (uint8_t[V, K])
;   s[2:3] = scale_ptr   (float[ceil(V/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K])
;   s[6:7] = y_ptr       (FP32[M, M_rows])
;   s[8:9] = row_idx_ptr (uint32_t[M_rows], e.g. df2-vocab-32k.u32)
;   s10    = K_blocks    (K / 128)
;   s11    = M_rows      (32768)
;   s12    = M_tokens    (1..32)
; System SGPR: s13 = tgid_x (row_group 0..ceil(M_rows/4)-1)
; Launch: vgprs=64, sgprs=40, user_sgprs=13, lds_bytes=2560,
;         grid=((M_rows+3)/4, 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_shortlist_lut_tiled
.p2align 8
.type block_fp8_shortlist_lut_tiled,@function

block_fp8_shortlist_lut_tiled:
    s_lshl_b32      s34, s13, 2                 ; row_base = tgid_x * 4
    s_cmp_lt_u32    s34, s11
    s_cbranch_scc0  .Lslt_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslt_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslt_exit

    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s28, v1                 ; wave_id (0..3)
    v_and_b32       v0, 31, v0                  ; lane (0..31)
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B
    s_lshl_b32      s19, s28, 8                 ; wave_id * 256 B
    v_add_nc_u32    v3, s19, v2                 ; wave_id * 256 + lane * 8

    s_sub_u32       s31, s11, s34
    s_min_u32       s31, s31, 4                 ; n_cnt (1..4)
    s_add_u32       s19, s34, s28               ; shortlist slot = row_base + wave_id
    s_cmp_lt_u32    s19, s11
    s_cselect_b32   s29, 1, 0                   ; row_valid

    ; Indirect vocab row lookup for this wave's shortlist slot
    s_mov_b32       s35, 0
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc1  .Lslt_got_row
    s_lshl_b32      s20, s19, 2
    s_load_dword    s35, s[8:9], s20            ; actual vocab row index!
    s_waitcnt       lgkmcnt(0)
.Lslt_got_row:

    ; Partition M_tokens across 4 waves: m_per_wave = (M + 3) >> 2
    s_add_u32       s20, s12, 3
    s_lshr_b32      s20, s20, 2
    s_mul_i32       s21, s28, s20               ; m_base
    s_sub_u32       s30, s12, s21
    s_cmp_lt_u32    s21, s12
    s_cselect_b32   s30, s30, 0
    s_min_u32       s30, s30, s20               ; m_cnt (0..8)

    s_mov_b32       s32, s10                    ; K_blocks
    s_lshl_b32      s22, s10, 7                 ; K_dim
    s_lshl_b32      s13, s22, 1                 ; x token stride = K_dim * 2 B
    s_lshl_b32      s33, s11, 2                 ; y token stride = M_rows * 4 B

    ; 64-bit w_row_ptr = w_fp8_ptr + vocab_row * K_dim
    s_mul_i32       s14, s35, s22
    s_mul_hi_u32    s15, s35, s22
    s_add_u32       s14, s0, s14
    s_addc_u32      s15, s1, s15

    ; scale_row_ptr = scale_ptr + (vocab_row >> 7) * K_blocks * 4
    s_lshr_b32      s16, s35, 7
    s_mul_i32       s16, s16, s32
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    ; Advance x_ptr by m_base * K_dim * 2 B
    s_mul_i32       s20, s21, s13
    s_add_u32       s4, s4, s20
    s_addc_u32      s5, s5, 0

    ; Advance y_ptr by (m_base * M_rows + row_base) * 4 B
    s_mul_i32       s20, s21, s11
    s_add_u32       s20, s20, s34
    s_lshl_b32      s20, s20, 2
    s_add_u32       s6, s6, s20
    s_addc_u32      s7, s7, 0

    TILED_FP8_CORE  slt


; ============================================================================
; 4. flash_attn_swa_gqa_3q_tiled_m
;    Token-Parallel 3.2-TFLOPS Compute-Roof FlashAttention-2 for M=1..32!
;    - Lane m (0..31) owns TOKEN m (ALL 32 tokens processed in parallel in 1 Wave32!):
;      * ZERO ds_swizzle cross-lane reductions (eliminates 100M swizzles!)
;      * 32x higher v_exp_f32 utilization (1 v_exp_f32 serves all 32 tokens!)
;      * Q[m, w*32..w*32+31] stays IN REGISTERS v[16:31] (ZERO Q LDS reads!)
;      * O[m, w*32..w*32+31] stays IN REGISTERS v[32:63]!
;      * K & V are UNIFORM across lanes m=0..31 -> broadcast via v_readlane_b32
;        into SGPRs -> pure back-to-back v_dot2_f32_f16 for BOTH Q·K AND P·V!
;      * ONLY 1536 B LDS (512 B FP8->FP16 LUT + 1 KB 4-wave score sum) -> MAX occupancy!
;    - Outputs partial_out[M, 24, S, 128] & partial_ml[M, 24, S, 2] directly
;      consumed by flash_attn_merge_splitk_m!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_3q_splitk_m, with s15:
;   s15 = (M_tokens << 26) | (S_splits << 20) | (max_seq & 0xFFFFF)
; System SGPRs (grid_y = S_splits > 1):
;   s16 = tgid_x (q_head 0..23), s17 = tgid_y (split 0..S_splits-1)
; Launch: vgprs=64, sgprs=64, user_sgprs=16, lds_bytes=2560,
;         grid=(24, S_splits, 1), block=(128, 1, 1)  (optimal S_splits=8)
; ============================================================================
; Decode 32 FP8 bytes (1/lane in \v_raw) via 512 B LDS[0..511] LUT, pack even/odd
; pairs into 16 f16vec2 in s[32:47], and dot against Q in v[16:31] -> \v_dst!
.macro TP_DECODE_K_DOT v_raw, v_dst
    v_lshlrev_b32   v10, 1, \v_raw
    ds_read_u16     v10, v10
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v11, v10 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v11               ; even lanes 2*j hold (K[2j], K[2j+1])
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[32+\j], v10, (2 * \j)
    .endr
    v_mov_b32       \v_dst, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 \v_dst, s[32+\j], v[16+\j], \v_dst
    .endr
.endm

; Online softmax for all 32 tokens in parallel (v4=m_old, v5=l_old, \v_sc=score)
; Produces pv in \v_pv; fast-skips O rescale if NO lane has sc > m_old!
; If \has_prev==1, on slow path also rescales \v_prev_pv *= alpha!
.macro TP_SOFTMAX v_sc, v_pv, s_vsc, has_prev, v_prev_pv, lbl
    v_cmp_gt_f32    vcc_lo, \v_sc, v4
    s_cbranch_vccz  .Ltp_f_\lbl
    ; Slow path (any of 32 tokens has sc > m_old): exact branchless per-lane update!
    v_max_f32       v10, v4, \v_sc              ; m_new
    v_sub_f32       v11, v4, v10
    v_exp_f32       v11, v11                    ; alpha
    v_sub_f32       \v_pv, \v_sc, v10
    v_exp_f32       \v_pv, \v_pv                ; p
    v_mov_b32       v4,  v10                    ; m = m_new
    v_fma_f32       v5,  v5, v11, \v_pv         ; l = l*alpha + p
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mul_f32   v\r, v\r, v11
    .endr
    .if \has_prev == 1
        v_mul_f32   \v_prev_pv, \v_prev_pv, v11
    .endif
    v_mul_f32       \v_pv, \s_vsc, \v_pv
    s_branch        .Ltp_d_\lbl
.Ltp_f_\lbl:
    ; Fast path (ALL 32 tokens have sc <= m_old -> alpha=1.0, 1 v_exp, 0 O-rescales!):
    v_sub_f32       \v_pv, \v_sc, v4
    v_exp_f32       \v_pv, \v_pv
    v_add_f32       v5, v5, \v_pv
    v_mul_f32       \v_pv, \s_vsc, \v_pv
.Ltp_d_\lbl:
.endm

.globl flash_attn_swa_gqa_3q_tiled_m
.p2align 8
.type flash_attn_swa_gqa_3q_tiled_m,@function

flash_attn_swa_gqa_3q_tiled_m:
    v_and_b32       v1, 31, v0                  ; v1 = lane = token m (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s27, v2                 ; s27 = wave_id (0..3, owns dims w*32..w*32+31)

    ; Unpack M_tokens (bits 31:26), S_splits (bits 25:20), max_seq (bits 19:0) from s15
    s_lshr_b32      s50, s15, 26                ; M_tokens (1..32)
    s_bfe_u32       s51, s15, (6 << 16) | 20    ; S_splits (1..63)
    s_and_b32       s52, s15, 0x000FFFFF        ; max_seq
    s_lshl_b32      s53, s51, 1                 ; pair stride = S_splits * 2
    s_mul_hi_u32    s54, s16, 0x55555556        ; kv_head = q_head / 3

    ; Pre-scale sink_bias (s14) by log2(e) -> base-2 log units
    s_mov_b32       s26, 0x3FB8AA3B             ; log2(e)
    v_mul_f32       v10, s14, s26
    v_readfirstlane_b32 s14, v10

    ; Wave 0 builds 512 B FP8->FP16 LUT in LDS[0..511] ONCE!
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Ltp_lut_w
    s_mov_b32       s28, 0
.Ltp_lut:
    v_add_nc_u32    v10, s28, v1
    TILED_DECODE_FP8 v11, v10, v8, v9
    v_cvt_f16_f32   v11, v11
    v_lshlrev_b32   v8, 1, v10
    ds_write_b16    v8, v11
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Ltp_lut
    s_waitcnt       lgkmcnt(0)
.Ltp_lut_w:
    s_barrier

    ; Load Q[m, q_head, w*32..w*32+31] -> pre-scale by (1/sqrt(128))*log2(e) -> pack FP16 into v[16:31]!
    ; Q base for (m=v1, q_head=s16, slice=s27): (m * 24 + q_head) * 512 + w * 128
    v_mul_lo_u32    v2, 24, v1
    v_add_nc_u32    v2, s16, v2
    v_lshlrev_b32   v2, 9, v2                   ; (m * 24 + q_head) * 512 B
    s_lshl_b32      s28, s27, 7                 ; w * 128 B
    v_add_nc_u32    v2, s28, v2                 ; lane m's Q slice byte offset!

    v_mul_f32       v10, 0x3DB504F3, s26        ; (1/sqrt(128)) * log2(e)
    v_readfirstlane_b32 s29, v10

    ; Zero Q for lanes m >= M_tokens
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mov_b32   v[16+\j], 0
    .endr
    v_cmp_lt_u32    vcc_lo, v1, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Ltp_q_done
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
.Ltp_q_done:
    s_or_b32        exec_lo, exec_lo, s30

    ; start_pos (s18)
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Ltp_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Ltp_full
    s_sub_u32       s18, s12, s13
.Ltp_full:

    ; 64-bit KV cache base for kv_head = s54, PLUS wave's 32-byte dim slice (w * 32)!
    s_mul_i32       s20, s54, s52
    s_mul_hi_u32    s21, s54, s52
    s_lshl_b64      s[22:23], s[20:21], 7
    s_lshl_b32      s28, s27, 5                 ; w * 32 B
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

    ; Initialize m (v4), l (v5), and O[m, w*32..w*32+31] (v[32:63])
    s_cmp_eq_u32    s17, 0
    s_cselect_b32   s28, s14, 0xF1000000
    s_cselect_b32   s29, 0x3F800000, 0
    v_mov_b32       v4, s28                     ; m_old (per-token!)
    v_mov_b32       v5, s29                     ; l_old (per-token!)
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; LDS score offsets: v2 = lane*4 (read), v3 = wave_id*128 + lane*4 (write)
    v_lshlrev_b32   v2, 2, v1
    s_lshl_b32      s28, s27, 7
    v_add_nc_u32    v3, s28, v2

    ; t = start_pos + split * 2 (s55), stride = S_splits * 2 (s53)
    s_lshl_b32      s55, s17, 1
    s_add_u32       s55, s55, s18
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc0  .Ltp_store

.Ltp_loop:
    ; Load K[t0], V[t0] (1 byte/lane = 32 B/wave!)
    s_lshl_b32      s28, s55, 7
    v_add_nc_u32    v14, s28, v1
    global_load_ubyte v6, v14, s[2:3]           ; K[t0, w*32 + lane]
    global_load_ubyte v7, v14, s[4:5]           ; V[t0, w*32 + lane]
    s_lshl_b32      s29, s55, 3

    ; Check if t1 = t0 + 1 < seq_len
    s_add_u32       s56, s55, 1
    s_cmp_lt_u32    s56, s12
    s_cbranch_scc0  .Ltp_single

    ; Load K[t1], V[t1] + BOTH pairs of scales via 1x 4-aligned s_load_dwordx4!
    global_load_ubyte v8, v14, s[2:3] offset:128
    global_load_ubyte v9, v14, s[4:5] offset:128
    s_load_dwordx4  s[20:23], s[6:7], s29       ; (k0, v0, k1, v1) in 1 SMEM load!
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Batched K[t0] & K[t1] LUT decode + swizzle (2 LDS waits instead of 4!)
    v_lshlrev_b32   v10, 1, v6
    v_lshlrev_b32   v11, 1, v8
    ds_read_u16     v10, v10
    ds_read_u16     v11, v11
    s_waitcnt       lgkmcnt(0)
    ds_swizzle_b32  v14, v10 offset:0x041F
    ds_swizzle_b32  v15, v11 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v10, v10, v14               ; even lanes 2*j hold K[t0, 2j:2j+1]
    v_pack_b32_f16  v11, v11, v15               ; even lanes 2*j hold K[t1, 2j:2j+1]

    ; Q·K for t0 -> v12
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[32+\j], v10, (2 * \j)
    .endr
    v_mov_b32       v12, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v12, s[32+\j], v[16+\j], v12
    .endr

    ; Q·K for t1 -> v13
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_readlane_b32 s[32+\j], v11, (2 * \j)
    .endr
    v_mov_b32       v13, 0
    .irp j, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v13, s[32+\j], v[16+\j], v13
    .endr

    ; Cooperative 4-wave sum of partial scores via ping-pong 2 KB LDS[512..2559] (1 barrier/pair!)
    ds_write_b32    v3, v12 offset:512
    ds_write_b32    v3, v13 offset:1024
    s_waitcnt       lgkmcnt(0)
    s_barrier
    ds_read_b32     v12, v2 offset:512
    ds_read_b32     v6,  v2 offset:640
    ds_read_b32     v10, v2 offset:768
    ds_read_b32     v11, v2 offset:896
    ds_read_b32     v13, v2 offset:1024
    ds_read_b32     v8,  v2 offset:1152
    ds_read_b32     v14, v2 offset:1280
    ds_read_b32     v15, v2 offset:1408
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v12, v12, v6
    v_add_f32       v10, v10, v11
    v_add_f32       v12, v12, v10
    v_mul_f32       v12, s20, v12               ; full score[m, t0] for all 32 tokens!
    v_add_f32       v13, v13, v8
    v_add_f32       v14, v14, v15
    v_add_f32       v13, v13, v14
    v_mul_f32       v13, s22, v13               ; full score[m, t1] for all 32 tokens!

    ; Causal mask: mask t_k + M > seq_len + m to -inf (0xFF800000)!
    v_add_nc_u32    v10, s12, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s28, s55, s50
    v_cmp_gt_u32    vcc_lo, s28, v10
    v_cndmask_b32   v12, v12, v11, vcc_lo
    s_add_u32       s28, s28, 1
    v_cmp_gt_u32    vcc_lo, s28, v10
    v_cndmask_b32   v13, v13, v11, vcc_lo

    ; Online softmax for ALL 32 TOKENS IN PARALLEL (t0 -> v6, t1 -> v8)!
    TP_SOFTMAX      v12, v6, s21, 0, v6, t0
    TP_SOFTMAX      v13, v8, s23, 1, v6, t1
    v_cvt_pkrtz_f16_f32 v6, v6, v8              ; v6 = (pv0[m], pv1[m]) f16vec2!

    ; Decode V[t0] (v7) & V[t1] (v9) via 512 B LUT -> pack (V0[d], V1[d]) in lane d!
    v_lshlrev_b32   v10, 1, v7
    v_lshlrev_b32   v11, 1, v9
    ds_read_u16     v7, v10
    ds_read_u16     v9, v11
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v7, v7, v9                  ; lane d holds (V0[w*32+d], V1[w*32+d])!

    ; 32x v_dot2_f32_f16 (ping-pong s32/s33 broadcast -> 4,096 FLOPs in ~64 cycles!)
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s32, v7, (\d + 0)
        v_readlane_b32  s33, v7, (\d + 1)
        v_dot2_f32_f16  v[32+\d+0], s32, v6, v[32+\d+0]
        v_dot2_f32_f16  v[32+\d+1], s33, v6, v[32+\d+1]
    .endr

    ; Ping-pong score LDS buffers (0 <-> 1024) -> eliminates second s_barrier!
    v_xor_b32       v2, 1024, v2
    v_xor_b32       v3, 1024, v3
    s_add_u32       s55, s55, s53
    s_cmp_lt_u32    s55, s12
    s_cbranch_scc1  .Ltp_loop
    s_branch        .Ltp_store

.Ltp_single:
    s_load_dwordx2  s[22:23], s[6:7], s29
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    TP_DECODE_K_DOT v6, v12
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
    v_mul_f32       v12, s22, v12
    ; Causal mask for tail token t = s55: mask t + M > seq_len + m to -inf!
    v_add_nc_u32    v10, s12, v1
    v_mov_b32       v11, 0xFF800000
    s_add_u32       s28, s55, s50
    v_cmp_gt_u32    vcc_lo, s28, v10
    v_cndmask_b32   v12, v12, v11, vcc_lo
    TP_SOFTMAX      v12, v6, s23, 0, v6, ts
    v_lshlrev_b32   v10, 1, v7
    ds_read_u16     v7, v10
    s_waitcnt       lgkmcnt(0)
    v_cvt_f32_f16   v7, v7
    .irp d, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
        v_readlane_b32  s32, v7, (\d + 0)
        v_readlane_b32  s33, v7, (\d + 1)
        v_fma_f32       v[32+\d+0], s32, v6, v[32+\d+0]
        v_fma_f32       v[32+\d+1], s33, v6, v[32+\d+1]
    .endr

.Ltp_store:
    ; Mask lanes m < M_tokens
    v_cmp_lt_u32    vcc_lo, v1, s50
    s_and_saveexec_b32 s30, vcc_lo
    s_cbranch_execz .Ltp_exit

    ; slot(m) = (m * 24 + q_head) * S_splits + split
    v_mul_lo_u32    v6, 24, v1
    v_add_nc_u32    v6, s16, v6
    v_mul_lo_u32    v6, s51, v6
    v_add_nc_u32    v6, s17, v6                 ; slot(m)

    ; Store O[m, w*32..w*32+31] -> partial_out + slot*512 + w*128 + d*4
    v_lshlrev_b32   v7, 9, v6
    s_lshl_b32      s28, s27, 7                 ; w * 128 B
    v_add_nc_u32    v7, s28, v7
    .irp d, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        global_store_dword v7, v[32+\d], s[8:9] offset:(\d * 4)
    .endr

    ; Wave 0 stores (m_split * ln(2), l_split) -> partial_ml + slot*8
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Ltp_exit
    v_lshlrev_b32   v7, 3, v6
    v_mul_f32       v4, 0x3F317218, v4          ; m_split * ln(2) -> natural log!
    global_store_dwordx2 v7, v[4:5], s[10:11]

.Ltp_exit:
    s_endpgm
