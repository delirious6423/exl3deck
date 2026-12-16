; ============================================================================
; inkling2_dp4a_ops.s — P2 Wave-8 Dual-Rate INT8 v_dot4_i32_i8 (dp4a) Prefill GEMMs
;                       (6.34 TOPS Silicon Ceiling on gfx1033, 2.0x FP16 v_dot2!)
;
; Implements:
;   1. exl3_trellis_gemm_dp4a_64x128       — 64x128x64 8-wave coop EXL3 MoE dp4a GEMM
;      (13 User SGPRs, 100% ABI drop-in for exl3_trellis_gemm_top8_pk16max big_meta;
;       S4 576B/288B conflict-free LDS stride = 14,080 B < 16 KiB -> 4 WGs/WGP!)
;   2. exl3_trellis_gemm_dp4a_h128_64x128  — S2 fused in-epilogue WHT128 * svh
;      (15 User SGPRs; reuses dead 14 KiB W_lds/X_lds arena for 0-roundtrip H128*svh!)
;
; Hardware Invariants (gfx1033 Wave32):
;   - 0 scratch spills (SCRATCH_EN=0), <= 120 VGPRs (<= 128 roof cap), <= 64 SGPRs
;   - 0 32-bank LDS bank conflicts on every write & read
;   - 100% pure-VALU DPP16 reductions (0 ds_swizzle_b32)
; ============================================================================

.text
.equ DP4A_PRIO_COMPUTE, 2

; --- Helper: EXL3 MCG u24 decode -> f16vec2(w0, w1) ---
.macro DP4A_MCG_H2_U24 dst, cw0, cw1, t0, t1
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

; --- Helper: 2-op IEEE-1024 FP16 magic-bias f16vec2(w0, w1) -> u8x2(round(32*w)+128) in low 16 bits! ---
; Proven exact across ALL 65,536 EXL3 MCG codewords (min=-3.94922, max=+3.94922 -> u16 in [0x6402..0x64FE], 0 clamping!).
; Uses: s52 = f16vec2(32.0, 32.0), s53 = f16vec2(1152.0, 1152.0), s55 = 0x0C0C0200. Preserves vcc_lo!
.macro DP4A_F16X2_TO_U8X2 dst, src_pk, t0
    v_pk_fma_f16    \t0, \src_pk, s52, s53      ; [0x64, u8(w1), 0x64, u8(w0)]
    v_perm_b32      \dst, \t0, \t0, s55         ; [0x00, 0x00, u8(w1), u8(w0)]
.endm

; --- Helper: Pack (col=c, col=c+8) u8x2 across even/odd lane pairs + XOR 0x80808080 -> signed int8x4! ---
; Requires caller to have pre-computed vcc_lo = ((v0 & 1) == 0). Preserves vcc_lo!
; Output: ds_write_b32 to W_lds[kq][w*16 + c + 8*(lane&1)] (ALL 32 lanes hit banks 0..31!)
.macro DP4A_PACK_STORE_W b16_lo, b16_hi, t0, t1, lds_off
    v_mov_b32_dpp   \t0, \b16_lo row_xmask:1 row_mask:0xf bank_mask:0xf
    v_mov_b32_dpp   \t1, \b16_hi row_xmask:1 row_mask:0xf bank_mask:0xf
    v_cndmask_b32   v28, \t1, \b16_lo, vcc_lo   ; lo16 = u8(k+0, k+1)
    v_cndmask_b32   v29, \b16_hi, \t0, vcc_lo   ; hi16 = u8(k+2, k+3)
    v_lshl_or_b32   v28, v29, 16, v28           ; u8x4(k0, k1, k2, k3)
    v_xor_b32       v28, 0x80808080, v28        ; exact signed int8x4!
    ds_write_b32    v113, v28 offset:(\lds_off)
.endm

; --- Decode 1 EXL3 K2 16x16 tile (from pre-bpermuted b_lo, b_hi) -> 4 K-quads of int8x4 in W_lds ---
.macro DP4A_EXL3_DECODE_K2 b_lo, b_hi, w_base
    v_alignbit_b32  v9,  \b_hi, \b_lo, v112

    ; Half 1 (k = 8..15 -> +1152 B): pair0 = col+8, pair2 = col+0
    v_and_b32       v14, 0xFFFF, v9
    v_bfe_u32       v13, v9, 2, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v114, v15, v10           ; b16_hi (col+8, half 1)

    v_bfe_u32       v14, v9, 8, 16
    v_bfe_u32       v13, v9, 10, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v115, v15, v10           ; b16_lo (col+0, half 1)
    DP4A_PACK_STORE_W v115, v114, v10, v8, (\w_base + 1152)

    ; Half 0 (k = 0..7 -> +0 B): pair1 = col+8, pair3 = col+0
    v_bfe_u32       v14, v9, 4, 16
    v_bfe_u32       v13, v9, 6, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v114, v15, v10           ; b16_hi (col+8, half 0)

    v_bfe_u32       v14, v9, 12, 16
    v_bfe_u32       v13, v9, 14, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v115, v15, v10           ; b16_lo (col+0, half 0)
    DP4A_PACK_STORE_W v115, v114, v10, v8, (\w_base + 0)
.endm

; --- Decode 1 EXL3 K3 16x16 tile (from pre-bpermuted b_lo, b_hi) -> 4 K-quads of int8x4 in W_lds ---
.macro DP4A_EXL3_DECODE_K3 b_lo, b_hi, w_base
    v_alignbit_b32  v9,  \b_hi, \b_lo, v112
    v_lshrrev_b32   v12, v112, \b_hi

    ; Half 1 (k = 8..15 -> +1152 B): pair0 = col+8, pair2 = col+0
    v_and_b32       v14, 0xFFFF, v9
    v_bfe_u32       v13, v9, 3, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v114, v15, v10

    v_bfe_u32       v14, v9, 12, 16
    v_bfe_u32       v13, v9, 15, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v115, v15, v10
    DP4A_PACK_STORE_W v115, v114, v10, v8, (\w_base + 1152)

    ; Half 0 (k = 0..7 -> +0 B): pair1 = col+8, pair3 = col+0
    v_bfe_u32       v14, v9, 6, 16
    v_bfe_u32       v13, v9, 9, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v114, v15, v10

    v_alignbit_b32  v14, v12, v9, 18
    v_and_b32       v14, 0xFFFF, v14
    v_alignbit_b32  v13, v12, v9, 21
    v_and_b32       v13, 0xFFFF, v13
    DP4A_MCG_H2_U24 v15, v14, v13, v10, v8
    DP4A_F16X2_TO_U8X2 v115, v15, v10
    DP4A_PACK_STORE_W v115, v114, v10, v8, (\w_base + 0)
.endm

; --- Packed 16-op IEEE-1024 FP16->INT8 quantization of 16 FP16 X elems (v[100:107]) into X_lds ---
; Skips entirely on wm==1 when count <= 32! Also drains pre-issued 8x W ds_bpermute behind X max/rcp!
; Uses 0-bank-conflict pi(4*g + j) = j*4 + g bijection with 288 B (72-dword S4) stride!
.macro DP4A_QUANT_STAGE_X lbl
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .Lqx_go_\lbl
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc1  .Lqx_go_\lbl
    s_waitcnt       lgkmcnt(0)                  ; drain 8x W ds_bpermute on skipped wm==1 waves
    s_branch        .Lqx_done_\lbl
.Lqx_go_\lbl:
    ; 1. Max-abs across 8 f16vec2 dwords in 7 v_pk_max_f16!
    v_and_b32       v28, 0x7FFF7FFF, v100
    .irp idx, 1,2,3,4,5,6,7
        v_and_b32   v29, 0x7FFF7FFF, v[100+\idx]
        v_pk_max_f16 v28, v28, v29
    .endr
    v_cvt_f32_f16   v29, v28
    v_lshrrev_b32   v28, 16, v28
    v_cvt_f32_f16   v28, v28
    v_max_f32       v28, v28, v29
    ; Reduce across 4 lanes g=0..3 of the same token m (pure VALU DPP16!)
    v_max_f32_dpp   v28, v28, v28 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v28, v28, v28 row_xmask:2 row_mask:0xf bank_mask:0xf

    ; 2. Safe max_abs >= 0.002f so inv_s = 126.5/max_abs <= 63250 < 65504 (guaranteed finite FP16!)
    v_cmp_lt_f32    vcc_lo, 0x2B8CBCCC, v28     ; raw max_abs > 1e-12f?
    v_max_f32       v28, 0x3B03126F, v28        ; clamp >= 0.002f
    v_mul_f32       v29, s57, v28               ; s_m = max_safe / 126.5f
    v_rcp_f32       v30, v28
    v_mul_f32       v30, s58, v30               ; inv_s = 126.5f / max_safe
    v_cndmask_b32   v29, 0, v29, vcc_lo
    v_cndmask_b32   v30, 0, v30, vcc_lo
    v_cvt_f16_f32   v30, v30
    v_and_b32       v30, 0xFFFF, v30            ; GFX10 v_cvt_f16_f32 preserves dst[31:16]!
    v_lshl_or_b32   v30, v30, 16, v30           ; f16vec2(inv_s, inv_s)

    ; Drain the 8 pre-issued W ds_bpermute_b32 NOW (hidden behind X vmcnt + max/rcp!) before X ds_writes
    s_waitcnt       lgkmcnt(0)

    ; Lane g==0 writes s_m * (1/32.0) to SX_lds[m] at offset 13824!
    v_and_b32       v31, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v31
    s_and_saveexec_b32 s32, vcc_lo
    v_mul_f32       v29, s56, v29               ; pre-multiply scale_w = 1/32.0!
    v_lshrrev_b32   v31, 2, v0                  ; m_in_wave (0..7)
    s_lshl_b32      s34, s36, 3                 ; wave_id * 8
    v_add_nc_u32    v31, s34, v31               ; m (0..63)
    v_lshlrev_b32   v31, 2, v31                 ; m * 4 B
    ds_write_b32    v31, v29 offset:13824
    s_or_b32        exec_lo, exec_lo, s32

    ; 3. Packed IEEE-1024 quantize 4 K-quads (j=0..3) -> int8x4 in 16 VALU ops (8x fewer ops!)
    .irp j, 0,1,2,3
        v_pk_fma_f16    v114, v[100+\j*2+0], v30, s53
        v_pk_fma_f16    v115, v[100+\j*2+1], v30, s53
        v_perm_b32      v28,  v115, v114, s54   ; s54=0x06040200 -> [u8(q3), u8(q2), u8(q1), u8(q0)]
        v_xor_b32       v28,  0x80808080, v28   ; -> exact signed int8x4!
        ds_write_b32    v3, v28 offset:(9216 + \j * 1152)
    .endr
.Lqx_done_\lbl:
.endm

; --- Issue all 8 W ds_bpermute_b32 in parallel for 4 consecutive K-tiles (v96..v99 -> v[64:71]) ---
.macro DP4A_PRE_BPERMUTE_4W
    ds_bpermute_b32 v64, v110, v96
    ds_bpermute_b32 v65, v111, v96
    ds_bpermute_b32 v66, v110, v97
    ds_bpermute_b32 v67, v111, v97
    ds_bpermute_b32 v68, v110, v98
    ds_bpermute_b32 v69, v111, v98
    ds_bpermute_b32 v70, v110, v99
    ds_bpermute_b32 v71, v111, v99
.endm

; --- 4x8 Outer-Product via full-rate v_dot4_i32_i8 (32 ops = 128 MACs = 256 OPS/lane!) ---
.macro DP4A_DOT4_4X8 wb, xb
    .irp r, 0,1,2,3
        v_dot4_i32_i8   v[64+8*\r+0], v[\wb+\r], v[\xb+0], v[64+8*\r+0]
        v_dot4_i32_i8   v[64+8*\r+1], v[\wb+\r], v[\xb+1], v[64+8*\r+1]
        v_dot4_i32_i8   v[64+8*\r+2], v[\wb+\r], v[\xb+2], v[64+8*\r+2]
        v_dot4_i32_i8   v[64+8*\r+3], v[\wb+\r], v[\xb+3], v[64+8*\r+3]
        v_dot4_i32_i8   v[64+8*\r+4], v[\wb+\r], v[\xb+4], v[64+8*\r+4]
        v_dot4_i32_i8   v[64+8*\r+5], v[\wb+\r], v[\xb+5], v[64+8*\r+5]
        v_dot4_i32_i8   v[64+8*\r+6], v[\wb+\r], v[\xb+6], v[64+8*\r+6]
        v_dot4_i32_i8   v[64+8*\r+7], v[\wb+\r], v[\xb+7], v[64+8*\r+7]
    .endr
.endm

; --- Software-pipelined 16-K-quad (K=64, 512x v_dot4_i32_i8 = 4096 OPS/lane) + FP32 scale fold! ---
; Uses pi(kq) = (kq & 3)*4 + (kq >> 2) for 0-bank-conflict X reads!
.macro DP4A_PIPE16_COMPUTE_FOLD lbl
    ; Zero 32 INT32 K-tile accumulators v[64:95]
    .irp a, 64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95
        v_mov_b32   v\a, 0
    .endr

    ; Prologue LDS load for kq = 0 (pi(0) = 0)
    ds_read_b128    v[4:7],   v1 offset:0
    ds_read_b128    v[8:11],  v2 offset:9216
    ds_read_b128    v[12:15], v2 offset:(9216 + 16)

    .irp kq, 0,2,4,6,8,10,12,14
        ; Issue kq+1 into Buf B (v[16:27]) while Buf A computes!
        ds_read_b128    v[16:19], v1 offset:((\kq + 1) * 576)
        ds_read_b128    v[20:23], v2 offset:(9216 + ((((\kq + 1) & 3) * 4) + ((\kq + 1) >> 2)) * 288)
        ds_read_b128    v[24:27], v2 offset:(9216 + ((((\kq + 1) & 3) * 4) + ((\kq + 1) >> 2)) * 288 + 16)
        s_waitcnt       lgkmcnt(3)
        DP4A_DOT4_4X8   4, 8

        .if \kq < 14
            ds_read_b128    v[4:7],   v1 offset:((\kq + 2) * 576)
            ds_read_b128    v[8:11],  v2 offset:(9216 + ((((\kq + 2) & 3) * 4) + ((\kq + 2) >> 2)) * 288)
            ds_read_b128    v[12:15], v2 offset:(9216 + ((((\kq + 2) & 3) * 4) + ((\kq + 2) >> 2)) * 288 + 16)
            s_waitcnt       lgkmcnt(3)
        .else
            ; Overlap loading 8 token scales SX_lds[wm*32 + lm*8 .. +7] into v[8:15]!
            ds_read_b128    v[8:11],  v2 offset:13824
            ds_read_b128    v[12:15], v2 offset:(13824 + 16)
            s_waitcnt       lgkmcnt(2)
        .endif
        DP4A_DOT4_4X8   16, 20
    .endr

    ; Fold INT32 v[64:95] -> FP32 v[32:63] using pre-multiplied (s_m * 1/32.0) in v[8:15]!
    s_waitcnt       lgkmcnt(0)
    .irp r, 0,1,2,3
        .irp m, 0,1,2,3,4,5,6,7
            v_cvt_f32_i32   v28, v[64+8*\r+\m]
            v_fma_f32       v[32+8*\r+\m], v28, v[8+\m], v[32+8*\r+\m]
        .endr
    .endr
.endm

; --- Pure-VALU DPP16 128-point WHT (4 floats/lane x 32 lanes = 128 cols, ZERO DS ops!) ---
.macro DP4A_WHT128_B4 va, vb, vc, vd, t0, t1, t2, t3, s_p0, s_p1
    ; Stage 0 & 1: local 4-pt butterfly across (va, vb, vc, vd)
    v_add_f32       \t0, \va, \vb
    v_sub_f32       \t1, \va, \vb
    v_add_f32       \t2, \vc, \vd
    v_sub_f32       \t3, \vc, \vd
    v_add_f32       \va, \t0, \t2
    v_sub_f32       \vc, \t0, \t2
    v_add_f32       \vb, \t1, \t3
    v_sub_f32       \vd, \t1, \t3

    ; Stages 2..5: DPP16 row_xmask:1,2,4,8 butterflies across 16-lane half-waves
    ; (src0 = unnegated peer via DPP, src1 = t1 = self*(-1)^bit -> even: x0+x1, odd: x0-x1!)
    .irp st, 0,1,2,3
        v_and_b32       \t0, (1 << \st), v0
        v_cmp_ne_u32    vcc_lo, 0, \t0
        v_cndmask_b32   \t0, 0, 0x80000000, vcc_lo
        v_xor_b32       \t1, \va, \t0
        v_add_f32_dpp   \va, \va, \t1 row_xmask:(1 << \st) row_mask:0xf bank_mask:0xf
        v_xor_b32       \t1, \vb, \t0
        v_add_f32_dpp   \vb, \vb, \t1 row_xmask:(1 << \st) row_mask:0xf bank_mask:0xf
        v_xor_b32       \t1, \vc, \t0
        v_add_f32_dpp   \vc, \vc, \t1 row_xmask:(1 << \st) row_mask:0xf bank_mask:0xf
        v_xor_b32       \t1, \vd, \t0
        v_add_f32_dpp   \vd, \vd, \t1 row_xmask:(1 << \st) row_mask:0xf bank_mask:0xf
    .endr

    ; Stage 6: cross-half-wave butterfly via v_permlanex16_b32 (lanes 0..15 <-> 16..31)
    v_and_b32       \t0, 16, v0
    v_cmp_ne_u32    vcc_lo, 0, \t0
    v_cndmask_b32   \t0, 0, 0x80000000, vcc_lo
    v_permlanex16_b32 \t1, \va, \s_p0, \s_p1
    v_xor_b32       \va, \va, \t0
    v_add_f32       \va, \va, \t1
    v_permlanex16_b32 \t1, \vb, \s_p0, \s_p1
    v_xor_b32       \vb, \vb, \t0
    v_add_f32       \vb, \vb, \t1
    v_permlanex16_b32 \t1, \vc, \s_p0, \s_p1
    v_xor_b32       \vc, \vc, \t0
    v_add_f32       \vc, \vc, \t1
    v_permlanex16_b32 \t1, \vd, \s_p0, \s_p1
    v_xor_b32       \vd, \vd, \t0
    v_add_f32       \vd, \vd, \t1
.endm

; --- Shared K-loop body for both exl3_trellis_gemm_dp4a_64x128 & _h128_64x128 ---
.macro DP4A_EXL3_SETUP_AND_KLOOP s_tgx, s_tgy, exit_lbl, pfx
    s_lshl_b32      s33, \s_tgx, 3              ; n_tile0 = tgid_x * 8 (128 cols!)
    s_cmp_lt_u32    s33, s9
    s_cbranch_scc0  \exit_lbl
    s_cmp_lt_u32    \s_tgy, s12
    s_cbranch_scc0  \exit_lbl
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  \exit_lbl

    ; big_meta_u_ptr = s[2:3] + u * 512 -> s[26:27]
    s_lshl_b32      s15, \s_tgy, 9
    s_add_u32       s26, s2, s15
    s_addc_u32      s27, s3, 0
    s_load_dwordx2  s[16:17], s[26:27], 0       ; s16 = eid, s17 = count (0..64)
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  \exit_lbl

    s_mov_b32       s28, s17                    ; count (1..64)
    s_bfe_u32       s29, s10, 0x0001001E        ; bit 30: x_dense_tok_idx
    s_and_b32       s10, s10, 3                 ; k_bits (2 or 3)
    s_mov_b32       s59, s16                    ; preserve eid for optional svh lookup!

    ; Load expert trellis_ptr -> s[0:1]
    s_lshl_b32      s15, s16, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    ; Split flat tid v0 (0..255) -> wave_id (s36 in 0..7), local lane (v0 in 0..31)
    v_lshrrev_b32   v28, 5, v0
    v_readfirstlane_b32 s36, v28                ; wave_id (0..7)
    v_and_b32       v0, 31, v0                  ; local lane (0..31)
    s_and_b32       s37, s36, 3                 ; wn = wave_id & 3 (0..3)
    s_lshr_b32      s38, s36, 2                 ; wm = wave_id >> 2 (0..1)

    ; Trellis pointers for 4 consecutive k_tiles (s[0:1], s[2:3], s[48:49], s[50:51])
    s_lshl_b32      s25, s10, 5                 ; tile_bytes = 32 * k_bits
    s_mul_i32       s20, s9, s25                ; k_row_stride (1 k_tile)
    s_lshl_b32      s41, s20, 2                 ; 4 * k_row_stride
    s_lshl_b32      s21, s10, 3                 ; tile_dwords = 8 * k_bits
    s_add_u32       s15, s33, s36               ; n_tile = n_tile0 + wave_id (0..7)
    s_mul_i32       s16, s15, s25
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s0, s20
    s_addc_u32      s3, s1, 0
    s_add_u32       s48, s2, s20
    s_addc_u32      s49, s3, 0
    s_add_u32       s50, s48, s20
    s_addc_u32      s51, s49, 0

    ; Persistent EXL3 coalesced load offset (v109) + bpermute offsets (v110, v111, v112)
    s_sub_u32       s15, s21, 1
    v_min_u32       v109, s15, v0
    v_lshlrev_b32   v109, 2, v109

    v_add_nc_u32    v28, 1, v0
    v_mul_lo_u32    v28, v28, s21
    v_sub_nc_u32    v112, 0, v28
    v_and_b32       v112, 31, v112              ; s2
    v_sub_nc_u32    v110, v28, 1
    v_lshrrev_b32   v110, 5, v110               ; i2
    v_lshlrev_b32   v111, 3, v0
    v_add_nc_u32    v111, 1, v111
    v_mul_lo_u32    v111, v111, s10
    v_lshlrev_b32   v28, 5, s21
    v_sub_nc_u32    v28, v28, 16
    v_add_nc_u32    v111, v111, v28
    v_lshrrev_b32   v111, 5, v111
    v_cmp_le_u32    vcc_lo, s21, v111
    v_sub_nc_u32    v28, v111, s21
    v_cndmask_b32   v111, v111, v28, vcc_lo     ; i0
    v_lshlrev_b32   v110, 2, v110
    v_lshlrev_b32   v111, 2, v111

    ; W_lds write addr v113 = ((lane>>1)&1)*576 + wave_id*64 + ((lane>>2) + 8*(lane&1))*4 (1-way!)
    v_lshrrev_b32   v28, 1, v0
    v_and_b32       v28, 1, v28                 ; q (0 or 1)
    v_mul_u32_u24   v113, 576, v28
    s_lshl_b32      s15, s36, 6                 ; wave_id * 64
    v_add_nc_u32    v113, s15, v113
    v_lshrrev_b32   v28, 2, v0                  ; c (0..7)
    v_and_b32       v29, 1, v0                  ; is_hi (0 or 1)
    v_lshl_add_u32  v28, v29, 3, v28            ; col_in_16 (0..15)
    v_lshl_add_u32  v113, v28, 2, v113          ; + col_in_16 * 4

    ; Consumer LDS read addrs: v1 = wn*128 + (lane&7)*16, v2 = wm*128 + (lane>>3)*32
    s_lshl_b32      s15, s37, 7                 ; wn * 128
    v_and_b32       v1, 7, v0
    v_lshl_add_u32  v1, v1, 4, s15
    s_lshl_b32      s15, s38, 7                 ; wm * 128
    v_lshrrev_b32   v2, 3, v0
    v_lshl_add_u32  v2, v2, 5, s15

    ; Producer X_lds write addr: v3 = (lane&3)*288 + (wave_id*8 + (lane>>2))*4
    v_and_b32       v28, 3, v0                  ; g (0..3)
    v_mul_u32_u24   v3, 288, v28
    v_lshrrev_b32   v29, 2, v0                  ; m_in_wave (0..7)
    s_lshl_b32      s15, s36, 3                 ; wave_id * 8
    v_add_nc_u32    v29, s15, v29               ; m (0..63)
    v_lshl_add_u32  v3, v29, 2, v3              ; + m * 4

    ; X raw buffer SRD s[44:47] + persistent 32-bit voffset v108 (0x80000000 OOB sentinel!)
    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mov_b32       s46, 0x7FFFFFFF
    s_mov_b32       s47, 0x31014000

    s_lshl_b32      s23, s8, 5                  ; K_bytes (FP16) = K_tiles * 32 B
    v_lshlrev_b32   v28, 5, v28                 ; g * 32 B (16 FP16s!)
    v_mov_b32       v108, 0x80000000
    v_cmp_lt_u32    vcc_lo, v29, s28            ; m < count?
    s_and_saveexec_b32 s32, vcc_lo
    s_cbranch_execz .L\pfx\()_xoff_dn
    v_lshlrev_b32   v30, 2, v29
    global_load_dword v31, v30, s[26:27] offset:16
    s_waitcnt       vmcnt(0)
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc1  .L\pfx\()_xoff_nd
    v_lshrrev_b32   v31, 3, v31                 ; dense tok_m = ts >> 3
.L\pfx\()_xoff_nd:
    v_mul_lo_u32    v31, v31, s23
    v_add_nc_u32    v108, v28, v31
.L\pfx\()_xoff_dn:
    s_or_b32        exec_lo, exec_lo, s32

    ; Constants
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60
    s_mov_b32       s42, 0x01000504
    s_mov_b32       s43, 0x03020706
    s_mov_b32       s52, 0x50005000             ; f16vec2(32.0, 32.0)
    s_mov_b32       s53, 0x64806480             ; f16vec2(1152.0, 1152.0) IEEE-1024 magic bias!
    s_mov_b32       s54, 0x06040200             ; v_perm_b32 pack 4 low bytes from 2x f16vec2
    s_mov_b32       s55, 0x0C0C0200             ; v_perm_b32 pack 2 low bytes from 1x f16vec2
    s_mov_b32       s56, 0x3D000000             ; 1.0f / 32.0f
    s_mov_b32       s57, 0x3C01848E             ; 1.0f / 126.5f
    s_mov_b32       s58, 0x42FD0000             ; 126.5f

    ; Zero 32 FP32 output accumulators v[32:63]
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; ---- PROLOGUE: Load & stage first 4 K-tiles (K = 0..63) ----
    global_load_dword   v96, v109, s[0:1] slc
    global_load_dword   v97, v109, s[2:3] slc
    global_load_dword   v98, v109, s[48:49] slc
    global_load_dword   v99, v109, s[50:51] slc
    buffer_load_dwordx4 v[100:103], v108, s[44:47], 0 offen offset:0
    buffer_load_dwordx4 v[104:107], v108, s[44:47], 0 offen offset:16
    s_add_u32       s0,  s0,  s41
    s_addc_u32      s1,  s1,  0
    s_add_u32       s2,  s2,  s41
    s_addc_u32      s3,  s3,  0
    s_add_u32       s48, s48, s41
    s_addc_u32      s49, s49, 0
    s_add_u32       s50, s50, s41
    s_addc_u32      s51, s51, 0
    v_add_nc_u32    v108, 128, v108

    s_waitcnt       vmcnt(0)                    ; RDNA2 VMEM can return OOO (L2 X overtakes slc W)
    DP4A_PRE_BPERMUTE_4W
    DP4A_QUANT_STAGE_X \pfx\()_pro
    s_setprio       DP4A_PRIO_COMPUTE
    v_and_b32       v28, 1, v0
    v_cmp_eq_u32    vcc_lo, 0, v28              ; precompute even-lane mask once for all 8 W packs!
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc0  .L\pfx\()_pro_k3
    DP4A_EXL3_DECODE_K2 v64, v65, 0
    DP4A_EXL3_DECODE_K2 v66, v67, 2304
    DP4A_EXL3_DECODE_K2 v68, v69, 4608
    DP4A_EXL3_DECODE_K2 v70, v71, 6912
    s_branch        .L\pfx\()_pro_bar
.L\pfx\()_pro_k3:
    DP4A_EXL3_DECODE_K3 v64, v65, 0
    DP4A_EXL3_DECODE_K3 v66, v67, 2304
    DP4A_EXL3_DECODE_K3 v68, v69, 4608
    DP4A_EXL3_DECODE_K3 v70, v71, 6912
.L\pfx\()_pro_bar:
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s19, 4
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .L\pfx\()_tail

    ; ---- STEADY-STATE SOFTWARE-PIPELINED K=64 LOOP (VMEM HIDDEN BEHIND 512x v_dot4!) ----
.L\pfx\()_loop:
    global_load_dword   v96, v109, s[0:1] slc
    global_load_dword   v97, v109, s[2:3] slc
    global_load_dword   v98, v109, s[48:49] slc
    global_load_dword   v99, v109, s[50:51] slc
    buffer_load_dwordx4 v[100:103], v108, s[44:47], 0 offen offset:0
    buffer_load_dwordx4 v[104:107], v108, s[44:47], 0 offen offset:16
    s_add_u32       s0,  s0,  s41
    s_addc_u32      s1,  s1,  0
    s_add_u32       s2,  s2,  s41
    s_addc_u32      s3,  s3,  0
    s_add_u32       s48, s48, s41
    s_addc_u32      s49, s49, 0
    s_add_u32       s50, s50, s41
    s_addc_u32      s51, s51, 0
    v_add_nc_u32    v108, 128, v108

    ; Compute CURRENT K=64 tile in parallel with NEXT VMEM loads (skip wm==1 when count<=32!)
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .L\pfx\()_lp_go
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .L\pfx\()_lp_skip
.L\pfx\()_lp_go:
    s_setprio       DP4A_PRIO_COMPUTE
    DP4A_PIPE16_COMPUTE_FOLD \pfx\()_lp
    s_setprio       0
.L\pfx\()_lp_skip:
    s_barrier                                   ; ensure all 8 waves finished reading LDS!

    s_waitcnt       vmcnt(0)                    ; all 6 VMEM loads already hid behind 512x dp4a loop!
    DP4A_PRE_BPERMUTE_4W
    DP4A_QUANT_STAGE_X \pfx\()_lp
    s_setprio       DP4A_PRIO_COMPUTE
    v_and_b32       v28, 1, v0
    v_cmp_eq_u32    vcc_lo, 0, v28
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc0  .L\pfx\()_lp_k3
    DP4A_EXL3_DECODE_K2 v64, v65, 0
    DP4A_EXL3_DECODE_K2 v66, v67, 2304
    DP4A_EXL3_DECODE_K2 v68, v69, 4608
    DP4A_EXL3_DECODE_K2 v70, v71, 6912
    s_branch        .L\pfx\()_lp_bar
.L\pfx\()_lp_k3:
    DP4A_EXL3_DECODE_K3 v64, v65, 0
    DP4A_EXL3_DECODE_K3 v66, v67, 2304
    DP4A_EXL3_DECODE_K3 v68, v69, 4608
    DP4A_EXL3_DECODE_K3 v70, v71, 6912
.L\pfx\()_lp_bar:
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_add_u32       s19, s19, 4
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .L\pfx\()_loop

    ; ---- FINAL K=64 TILE ----
.L\pfx\()_tail:
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .L\pfx\()_tl_go
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .L\pfx\()_tl_dn
.L\pfx\()_tl_go:
    s_setprio       DP4A_PRIO_COMPUTE
    DP4A_PIPE16_COMPUTE_FOLD \pfx\()_tl
    s_setprio       0
.L\pfx\()_tl_dn:
.endm


; ============================================================================
; 1. exl3_trellis_gemm_dp4a_64x128
;    Launch: vgprs=120, sgprs=64, user_sgprs=13, lds_bytes=14080, needs_tgid_y=true,
;            grid=(N_tiles / 8, hyb_max_big, 1), block=(256, 1, 1)
; ============================================================================
.globl exl3_trellis_gemm_dp4a_64x128
.p2align 8
.type exl3_trellis_gemm_dp4a_64x128,@function

exl3_trellis_gemm_dp4a_64x128:
    DP4A_EXL3_SETUP_AND_KLOOP s13, s14, .Ldp4a_exit, dp4a

    ; Batched scatter epilogue: preload all 8 tok_slot[m0..m0+7] BEFORE 1 single vmcnt(0)!
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .Ldp4a_epi
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Ldp4a_exit
.Ldp4a_epi:
    s_lshl_b32      s23, s33, 4                 ; n_base = n_tile0 * 16
    s_lshl_b32      s21, s9,  6                 ; N_bytes = N_tiles * 64 B
    s_lshl_b32      s15, s37, 5                 ; wn * 32
    v_and_b32       v4, 7, v0                   ; ln (0..7)
    v_lshl_add_u32  v4, v4, 2, s15              ; wn*32 + ln*4
    v_add_nc_u32    v4, s23, v4                 ; col0
    v_lshlrev_b32   v4, 2, v4                   ; col0 * 4 B

    s_lshl_b32      s15, s38, 5                 ; wm * 32
    v_lshrrev_b32   v5, 3, v0                   ; lm (0..3)
    v_lshl_add_u32  v5, v5, 3, s15              ; m0 = wm*32 + lm*8

    ; Batch all 8 tok_slot loads -> v[64:71] with ONE single vmcnt(0)!
    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        v_mov_b32       v[64+\m], 0
        s_and_saveexec_b32 s24, vcc_lo
        v_lshlrev_b32   v8, 2, v7
        global_load_dword v[64+\m], v8, s[26:27] offset:16
        s_or_b32        exec_lo, exec_lo, s24
    .endr
    s_waitcnt       vmcnt(0)

    ; Stream coalesced global_store_dwordx4 for all valid m < count!
    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s28
        s_and_saveexec_b32 s24, vcc_lo
        s_cbranch_execz .Ldp4a_st_\m
        v_mul_lo_u32    v9, v[64+\m], s21
        v_add_nc_u32    v9, v4, v9
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        global_store_dwordx4 v9, v[12:15], s[6:7]
.Ldp4a_st_\m:
        s_or_b32        exec_lo, exec_lo, s24
    .endr

.Ldp4a_exit:
    s_endpgm


; ============================================================================
; 2. exl3_trellis_gemm_dp4a_h128_64x128 (S2: Fused In-Epilogue WHT128 * svh!)
;    Reuses the dead 14,080 B W_lds/X_lds arena to transpose 8 tokens x 128 cols
;    (8 * 528 = 4,224 B, 0 bank conflicts!), runs pure-VALU DPP16 WHT128 * svh,
;    and scatters post-H128 FP32 outputs directly to DRAM!
;    User SGPRs (15):
;      s[0:12]  = identical to exl3_trellis_gemm_dp4a_64x128
;      s[13:14] = svh_ptrs_va (uint64_t[128] pointers to FP16[N] svh vectors)
;    System SGPRs: s15 = tgid_x (n_tile / 8), s16 = tgid_y (big_group u)
;    Launch: vgprs=120, sgprs=64, user_sgprs=15, lds_bytes=14080, needs_tgid_y=true,
;            grid=(N_tiles / 8, hyb_max_big, 1), block=(256, 1, 1)
; ============================================================================
.globl exl3_trellis_gemm_dp4a_h128_64x128
.p2align 8
.type exl3_trellis_gemm_dp4a_h128_64x128,@function

exl3_trellis_gemm_dp4a_h128_64x128:
    ; Save svh_ptrs_va -> s[60:61] (not touched by DP4A_EXL3_SETUP_AND_KLOOP) before setup!
    s_mov_b32       s60, s13
    s_mov_b32       s61, s14
    s_mov_b32       s62, s15                    ; tgid_x
    s_mov_b32       s63, s16                    ; tgid_y
    DP4A_EXL3_SETUP_AND_KLOOP s62, s63, .Ldp4h_exit, dp4h

    ; Load expert svh pointer: s[60:61] = svh_ptrs[eid] + n_base * 2 B
    s_lshl_b32      s15, s59, 3                 ; eid * 8
    s_load_dwordx2  s[60:61], s[60:61], s15
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s23, s33, 4                 ; n_base = n_tile0 * 16 (multiple of 128!)
    s_lshl_b32      s15, s23, 1                 ; n_base * 2 B
    s_add_u32       s60, s60, s15
    s_addc_u32      s61, s61, 0

    ; Preload 4 FP16 svh values for (lane, lane+32, lane+64, lane+96) * 1/sqrt(128) -> v[96:99]!
    ; NOTE: WHT128_B4 maps (va,vb,vc,vd) to indices (4*lane + 0,1,2,3) -> load 4 contiguous FP16s!
    v_lshlrev_b32   v28, 3, v0                  ; lane * 8 B (4 FP16s!)
    global_load_dwordx2 v[96:97], v28, s[60:61]
    s_waitcnt       vmcnt(0)
    s_mov_b32       s52, 0x3DB504F3             ; 1 / sqrt(128)
    v_cvt_f32_f16   v98, v97
    v_lshrrev_b32   v99, 16, v97
    v_cvt_f32_f16   v99, v99
    v_lshrrev_b32   v97, 16, v96
    v_cvt_f32_f16   v97, v97
    v_cvt_f32_f16   v96, v96
    v_mul_f32       v96, s52, v96
    v_mul_f32       v97, s52, v97
    v_mul_f32       v98, s52, v98
    v_mul_f32       v99, s52, v99

    ; LDS epilogue transpose in 8 passes of 8 tokens each (8 * 528 B = 4,224 B < 14,080 B!):
    ;   Stage A: Each wave writes 1 token (m_in_pass = (lm*2 + sub)?) -> easier:
    ;   Process m_blk = 0, 8, 16, ..., 56 (while m_blk < count):
    ;     Each consumer lane (wn, wm, ln, lm) owns m_owned = wm*32 + lm*8 + (0..7).
    ;     Notice (wm*4 + lm) in 0..7 is EXACTLY the 8-token block index m_blk_idx (0..7)!!
    ;     WAIT A SECOND! Every single 8-token block m_blk_idx = 0..7 belongs to ONE exact (wm, lm)!
    ;     All 4 wn waves (32 lanes with that lm = 4*8 = 32 lanes * 4 cols = 128 cols!) hold ALL 8 tokens
    ;     of block m_blk_idx!
    s_lshl_b32      s21, s9, 6                  ; N_bytes = N_tiles * 64 B
    s_lshl_b32      s23, s23, 2                 ; n_base * 4 B
    ; Compute this lane's owned 8-token block id: v108 = wm * 4 + lm (0..7)
    s_lshl_b32      s15, s38, 2                 ; wm * 4
    v_lshrrev_b32   v28, 3, v0                  ; lm (0..3)
    v_add_nc_u32    v108, s15, v28              ; own_blk (0..7)
    ; Writer LDS base for 128 cols: v109 = (wn * 32 + (lane & 7) * 4) * 4 B (0..496, step 16)
    s_lshl_b32      s15, s37, 7                 ; wn * 128 B
    v_and_b32       v28, 7, v0
    v_lshl_add_u32  v109, v28, 4, s15           ; col0 * 4 B (16-byte aligned!)
    ; Reader LDS base for wave_id (owns token tok_in_8 = wave_id): v110 = wave_id * 528 + lane * 16 B
    s_mul_i32       s15, s36, 528
    v_lshl_add_u32  v110, v0, 4, s15            ; 1-way bank-conflict-free ds_read_b128!

    s_mov_b32       s53, 0x76543210             ; v_permlanex16_b32 cross-half swap lo
    s_mov_b32       s54, 0xFEDCBA98             ; v_permlanex16_b32 cross-half swap hi
    s_mov_b32       s19, 0                      ; blk_idx = 0..7
.Ldp4h_blk:
    s_lshl_b32      s34, s19, 3                 ; m_blk = blk_idx * 8
    s_cmp_lt_u32    s34, s28                    ; m_blk < count?
    s_cbranch_scc0  .Ldp4h_exit

    s_barrier                                   ; ensure LDS free from prior block/K-loop!
    ; Active lanes (own_blk == blk_idx) write all 8 tokens x 4 cols -> LDS[m*528 + col0*4]
    v_cmp_eq_u32    vcc_lo, s19, v108
    s_and_saveexec_b32 s32, vcc_lo
    s_cbranch_execz .Ldp4h_wr_dn
    .irp m, 0,1,2,3,4,5,6,7
        v_mov_b32       v12, v[32+8*0+\m]
        v_mov_b32       v13, v[32+8*1+\m]
        v_mov_b32       v14, v[32+8*2+\m]
        v_mov_b32       v15, v[32+8*3+\m]
        ds_write_b128   v109, v[12:15] offset:(\m * 528)
    .endr
.Ldp4h_wr_dn:
    s_or_b32        exec_lo, exec_lo, s32
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Wave wave_id (0..7) handles token m_tok = m_blk + wave_id (if < count)!
    s_add_u32       s35, s34, s36               ; m_tok
    s_cmp_lt_u32    s35, s28
    s_cbranch_scc0  .Ldp4h_blk_next

    ; Load 4 contiguous cols (4*lane + 0..3) from LDS + tok_slot[m_tok] from big_meta!
    ds_read_b128    v[4:7], v110
    s_lshl_b32      s15, s35, 2
    s_add_u32       s15, s15, 16
    s_load_dword    s24, s[26:27], s15          ; tok_slot[m_tok]
    s_waitcnt       lgkmcnt(0)

    ; Pure-VALU DPP16 WHT128 * (svh / sqrt(128))!
    DP4A_WHT128_B4  v4, v5, v6, v7, v8, v9, v10, v11, s53, s54
    v_mul_f32       v4, v4, v96
    v_mul_f32       v5, v5, v97
    v_mul_f32       v6, v6, v98
    v_mul_f32       v7, v7, v99

    ; Coalesced global_store_dwordx4 directly to y_out[tok_slot, n_base + lane*4 .. +3]!
    s_mul_i32       s24, s24, s21               ; tok_slot * N_bytes
    s_add_u32       s24, s24, s23               ; + n_base * 4 B
    v_lshl_add_u32  v28, v0, 4, s24             ; + lane * 16 B
    global_store_dwordx4 v28, v[4:7], s[6:7]

.Ldp4h_blk_next:
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, 8
    s_cbranch_scc1  .Ldp4h_blk

.Ldp4h_exit:
    s_endpgm


; ============================================================================
; 3. nvfp4_gemm_tiled_m — Tiled 64x64x32 Cooperative NVFP4 Prefill GEMM!
;    Eliminates --fast-dense-nvfp4's 64-chunk M=512 prefill cliff (8x less DRAM
;    weight reads!) while remaining 100% FP16-matched with nvfp4_gemm_m!
;    - Zero-LDS v_perm_b32 E2M1 + OCP FP8 scale decode
;    - S4 320 B (80-dword) 1-way bank-conflict-free LDS layout = 10,240 B (< 16 KiB!)
;    - Software-pipelined 512x v_dot2_f32_f16 per K=32 tile (V-prefetch overlapped!)
;
;    User SGPRs (12, identical to nvfp4_gemm_m):
;      s[0:1] = w_fp4_ptr   (uint8_t[N, K/2])
;      s[2:3] = scale_ptr   (uint8_t[N, K/16])
;      s[4:5] = x_f16_ptr   (FP16[M, K])
;      s[6:7] = y_f32_ptr   (FP32[M, N])
;      s8     = K_groups    (K / 16, even)
;      s9     = N_dim
;      s10    = tensor_scale (FP32 bits)
;      s11    = M_dim
;    System SGPRs: s12 = tgid_x ((N+63)/64), s13 = tgid_y ((M+63)/64)
;    Launch: vgprs=88, sgprs=64, user_sgprs=12, lds_bytes=10240, needs_tgid_y=true,
;            grid=((N+63)/64, (M+63)/64, 1), block=(128, 1, 1)
; ============================================================================
.macro NV4T_DECODE_DW w_raw, d0, d1, d2, d3, t0, t1
    v_and_b32       \t0, 7, \w_raw
    v_lshl_or_b32   \t0, \t0, 8, s48
    v_bfe_u32       \t1, \w_raw, 4, 3
    v_lshl_or_b32   \t0, \t1, 24, \t0
    v_perm_b32      \d0, s44, s45, \t0
    v_and_b32       \t0, 8, \w_raw
    v_lshl_or_b32   \d0, \t0, 12, \d0
    v_bfe_u32       \t1, \w_raw, 7, 1
    v_lshl_or_b32   \d0, \t1, 31, \d0

    v_bfe_u32       \t0, \w_raw, 8, 3
    v_lshl_or_b32   \t0, \t0, 8, s48
    v_bfe_u32       \t1, \w_raw, 12, 3
    v_lshl_or_b32   \t0, \t1, 24, \t0
    v_perm_b32      \d1, s44, s45, \t0
    v_bfe_u32       \t0, \w_raw, 11, 1
    v_lshl_or_b32   \d1, \t0, 15, \d1
    v_bfe_u32       \t1, \w_raw, 15, 1
    v_lshl_or_b32   \d1, \t1, 31, \d1

    v_bfe_u32       \t0, \w_raw, 16, 3
    v_lshl_or_b32   \t0, \t0, 8, s48
    v_bfe_u32       \t1, \w_raw, 20, 3
    v_lshl_or_b32   \t0, \t1, 24, \t0
    v_perm_b32      \d2, s44, s45, \t0
    v_bfe_u32       \t0, \w_raw, 19, 1
    v_lshl_or_b32   \d2, \t0, 15, \d2
    v_bfe_u32       \t1, \w_raw, 23, 1
    v_lshl_or_b32   \d2, \t1, 31, \d2

    v_bfe_u32       \t0, \w_raw, 24, 3
    v_lshl_or_b32   \t0, \t0, 8, s48
    v_bfe_u32       \t1, \w_raw, 28, 3
    v_lshl_or_b32   \t0, \t1, 24, \t0
    v_perm_b32      \d3, s44, s45, \t0
    v_bfe_u32       \t0, \w_raw, 27, 1
    v_lshl_or_b32   \d3, \t0, 15, \d3
    v_bfe_u32       \t1, \w_raw, 31, 1
    v_lshl_or_b32   \d3, \t1, 31, \d3
.endm

.macro NV4T_DECODE_SC sc, t0, t1, t2
    v_bfe_u32       \t0, \sc, 0, 7
    v_lshl_add_u32  \t1, \t0, 7, s50
    v_lshl_or_b32   \t2, \t0, 8, s49
    v_perm_b32      \t2, s46, s47, \t2
    v_cmp_gt_u32    vcc_lo, 8, \t0
    v_cndmask_b32   \t1, \t1, \t2, vcc_lo
    v_bfe_u32       \t0, \sc, 7, 1
    v_lshl_or_b32   \sc, \t0, 15, \t1
    v_pack_b32_f16  \sc, \sc, \sc
.endm

.macro NV4T_DOT2_4X8 wb, xb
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

.macro NV4T_PIPE16_DOT2
    ds_read_b128    v[4:7],   v1 offset:0
    ds_read_b128    v[8:11],  v2 offset:5120
    ds_read_b128    v[12:15], v2 offset:(5120 + 16)
    .irp kp, 0,2,4,6,8,10,12,14
        ds_read_b128    v[16:19], v1 offset:((\kp + 1) * 320)
        ds_read_b128    v[20:23], v2 offset:(5120 + (\kp + 1) * 320)
        ds_read_b128    v[24:27], v2 offset:(5120 + (\kp + 1) * 320 + 16)
        s_waitcnt       lgkmcnt(3)
        NV4T_DOT2_4X8   4, 8
        .if \kp < 14
            ds_read_b128    v[4:7],   v1 offset:((\kp + 2) * 320)
            ds_read_b128    v[8:11],  v2 offset:(5120 + (\kp + 2) * 320)
            ds_read_b128    v[12:15], v2 offset:(5120 + (\kp + 2) * 320 + 16)
            s_waitcnt       lgkmcnt(3)
        .else
            s_waitcnt       lgkmcnt(0)
        .endif
        NV4T_DOT2_4X8   16, 20
    .endr
.endm

.macro NV4T_STAGE_WX
    ; Write prefetched X (v[76:83]) -> X_lds[5120..10239] (1-way 0 bank conflicts!)
    .irp j, 0,1,2,3,4,5,6,7
        ds_write_b32    v3, v[76+\j] offset:(5120 + \j * 640)
    .endr
    ; Decode prefetched W (v[64:65]) + scale (v66) via zero-LDS v_perm_b32 -> W_lds[0..5119]
    NV4T_DECODE_SC  v66, v28, v29, v30
    NV4T_DECODE_DW  v64, v68, v69, v70, v71, v28, v29
    NV4T_DECODE_DW  v65, v72, v73, v74, v75, v28, v29
    .irp j, 0,1,2,3,4,5,6,7
        v_pk_mul_f16    v[68+\j], v[68+\j], v66
        ds_write_b32    v3, v[68+\j] offset:(\j * 640)
    .endr
.endm

.globl nvfp4_gemm_tiled_m
.p2align 8
.type nvfp4_gemm_tiled_m,@function

nvfp4_gemm_tiled_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lnv4t_exit
    s_lshl_b32      s14, s12, 6                 ; n0 = tgid_x * 64
    s_lshl_b32      s15, s13, 6                 ; m0 = tgid_y * 64
    s_cmp_lt_u32    s14, s9
    s_cbranch_scc0  .Lnv4t_exit
    s_cmp_lt_u32    s15, s11
    s_cbranch_scc0  .Lnv4t_exit

    ; Build 3 raw buffer SRDs: W (s[16:19]), SC (s[20:23]), X (s[24:27])
    ; Shift W/SC bases to row n0 & X base to token m0 so 32-bit voffsets never overflow!
    s_lshl_b32      s28, s8, 3                  ; w_row_bytes = K_groups * 8
    s_mul_i32       s30, s14, s28
    s_mul_hi_u32    s31, s14, s28
    s_add_u32       s16, s0, s30
    s_addc_u32      s17, s1, s31
    s_and_b32       s17, s17, 0xFFFF
    s_mov_b32       s18, 0x7FFFFFFF
    s_mov_b32       s19, 0x31014000

    s_mul_i32       s30, s14, s8
    s_mul_hi_u32    s31, s14, s8
    s_add_u32       s20, s2, s30
    s_addc_u32      s21, s3, s31
    s_and_b32       s21, s21, 0xFFFF
    s_mov_b32       s22, 0x7FFFFFFF
    s_mov_b32       s23, 0x31014000

    s_lshl_b32      s29, s8, 5                  ; x_tok_bytes = K_groups * 32 (FP16)
    s_mul_i32       s30, s15, s29
    s_mul_hi_u32    s31, s15, s29
    s_add_u32       s24, s4, s30
    s_addc_u32      s25, s5, s31
    s_and_b32       s25, s25, 0xFFFF
    s_mov_b32       s26, 0x7FFFFFFF
    s_mov_b32       s27, 0x31014000

    ; Zero-LDS v_perm_b32 LUT constants
    s_mov_b32       s44, 0x46444240             ; FP4 hi
    s_mov_b32       s45, 0x3E3C3800             ; FP4 lo
    s_mov_b32       s46, 0x23222120             ; FP8 sub hi
    s_mov_b32       s47, 0x1E1C1800             ; FP8 sub lo
    s_mov_b32       s48, 0x000C000C             ; FP4 perm base
    s_mov_b32       s49, 0x0C0C000C             ; FP8 sub perm base
    s_mov_b32       s50, 0x00002000             ; FP8 normal exp bias

    ; Consumer LDS read addrs: v1 = (tid&15)*16, v2 = (tid>>4)*32
    v_and_b32       v1, 15, v0
    v_lshlrev_b32   v1, 4, v1
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v2, 5, v2

    ; Producer LDS write addr: row_loc = tid>>1 (0..63), g = tid&1 (0..1) -> v3 = g*320 + row_loc*4
    v_lshrrev_b32   v28, 1, v0                  ; row_loc / m_loc (0..63)
    v_and_b32       v29, 1, v0                  ; g (0 or 1)
    v_mul_u32_u24   v3, 320, v29
    v_lshl_add_u32  v3, v28, 2, v3

    ; Persistent 32-bit buffer voffsets: v84=w_off, v85=sc_off, v86=x_off (0x80000000 OOB sentinel!)
    s_mov_b32       s32, 0x80000000
    v_add_nc_u32    v30, s14, v28               ; n = n0 + row_loc
    v_cmp_lt_u32    vcc_lo, v30, s9
    v_mul_lo_u32    v84, v28, s28
    v_lshl_add_u32  v84, v29, 3, v84            ; row_loc * w_row_bytes + g * 8
    v_cndmask_b32   v84, s32, v84, vcc_lo
    v_mul_lo_u32    v85, v28, s8
    v_add_nc_u32    v85, v29, v85               ; row_loc * K_groups + g
    v_cndmask_b32   v85, s32, v85, vcc_lo

    v_add_nc_u32    v30, s15, v28               ; m = m0 + m_loc
    v_cmp_lt_u32    vcc_lo, v30, s11
    v_mul_lo_u32    v86, v28, s29
    v_lshl_add_u32  v86, v29, 5, v86            ; m_loc * x_tok_bytes + g * 32
    v_cndmask_b32   v86, s32, v86, vcc_lo

    ; Zero 32 FP32 output accumulators v[32:63]
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; ---- PROLOGUE: Load first 2 groups (K = 0..31) ----
    buffer_load_dwordx2 v[64:65], v84, s[16:19], 0 offen slc
    buffer_load_ubyte   v66,      v85, s[20:23], 0 offen slc
    buffer_load_dwordx4 v[76:79], v86, s[24:27], 0 offen offset:0
    buffer_load_dwordx4 v[80:83], v86, s[24:27], 0 offen offset:16
    v_add_nc_u32    v84, 16, v84
    v_add_nc_u32    v85, 2,  v85
    v_add_nc_u32    v86, 64, v86
    s_waitcnt       vmcnt(0)
    NV4T_STAGE_WX
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s34, 2                      ; grp_idx = 2
    s_cmp_lt_u32    s34, s8
    s_cbranch_scc0  .Lnv4t_tail

    ; ---- STEADY-STATE PIPELINED K=32 LOOP ----
.Lnv4t_loop:
    buffer_load_dwordx2 v[64:65], v84, s[16:19], 0 offen slc
    buffer_load_ubyte   v66,      v85, s[20:23], 0 offen slc
    buffer_load_dwordx4 v[76:79], v86, s[24:27], 0 offen offset:0
    buffer_load_dwordx4 v[80:83], v86, s[24:27], 0 offen offset:16
    v_add_nc_u32    v84, 16, v84
    v_add_nc_u32    v85, 2,  v85
    v_add_nc_u32    v86, 64, v86

    s_setprio       DP4A_PRIO_COMPUTE
    NV4T_PIPE16_DOT2
    s_setprio       0
    s_barrier

    s_waitcnt       vmcnt(0)
    NV4T_STAGE_WX
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_add_u32       s34, s34, 2
    s_cmp_lt_u32    s34, s8
    s_cbranch_scc1  .Lnv4t_loop

    ; ---- FINAL K=32 TILE & EPILOGUE STORE ----
.Lnv4t_tail:
    s_setprio       DP4A_PRIO_COMPUTE
    NV4T_PIPE16_DOT2
    s_setprio       0

    ; Multiply by global tensor_scale (s10) and store Y[m, n]
    v_and_b32       v4, 15, v0
    v_lshlrev_b32   v4, 2, v4
    v_add_nc_u32    v4, s14, v4                 ; n = n0 + ln*4
    v_lshrrev_b32   v5, 4, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v5, s15, v5                 ; m = m0 + lm*8

    v_mul_lo_u32    v6, s9, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6
    s_lshl_b32      s34, s9, 2                  ; N * 4 B

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s11
        s_and_saveexec_b32 s35, vcc_lo
        s_cbranch_execz .Lnv4t_sm_\m
        .irp r, 0,1,2,3
            v_add_nc_u32    v8, \r, v4
            v_cmp_lt_u32    vcc_lo, v8, s9
            s_and_saveexec_b32 s36, vcc_lo
            v_mul_f32       v9, s10, v[32+8*\r+\m]
            global_store_dword v6, v9, s[6:7] offset:(\r * 4)
            s_or_b32        exec_lo, exec_lo, s36
        .endr
.Lnv4t_sm_\m:
        s_or_b32        exec_lo, exec_lo, s35
        v_add_nc_u32    v6, s34, v6
    .endr

.Lnv4t_exit:
    s_endpgm


; ============================================================================
; 4. block_fp8_gemm_dp4a_64x128 — S1 Direct-INT8 v_dot4_i32_i8 Dense FP8 Prefill GEMM!
;    64x128x64 8-wave cooperative GEMM targeting Van Gogh's 6.34 TOPS INT8 ceiling:
;    - 14-op branchless zero-LDS OCP FP8 E4M3FN -> exact signed int8(round(w/4))
;      (bit-exact across all 254 finite FP8 values; cos=0.999975-0.999981 on real Inkling-2 QKVG+O!)
;    - 16-op packed IEEE-1024 FP16 -> INT8 X quantization (reuses DP4A_QUANT_STAGE_X)
;    - 1-way 0-bank-conflict parity-swizzled W_lds (9216 B) + X_lds (4608 B) + SX_lds (256 B) = 14,080 B
;      (< 16 KiB -> 4 WGs/WGP = 16 waves/CU, 100% max occupancy!)
;    - 100% VMEM + SMEM prefetch overlapped behind 512x v_dot4_i32_i8 compute loop!
;
;    User SGPRs (11, identical to block_fp8_gemm_pk16max):
;      s[0:1] = w_fp8_ptr   (uint8_t[N, K])
;      s[2:3] = w_scale_ptr (float[N/128, K/128])
;      s[4:5] = x_f16_ptr   (FP16[M, K])
;      s[6:7] = y_f32_ptr   (FP32[M, N])
;      s8     = K_blocks    (K / 128, >= 1)
;      s9     = N           (multiple of 128)
;      s10    = M
;    System SGPRs: s11 = tgid_x (N/128), s12 = tgid_y ((M+63)/64)
;    Launch: vgprs=120, sgprs=64, user_sgprs=11, lds_bytes=14080, needs_tgid_y=true,
;            grid=(N/128, (M+63)/64, 1), block=(256, 1, 1)
; ============================================================================
.macro FP8_DEC4_DIV4 dst, src_w, t0, t1, a0, a1
    v_perm_b32      \t0, 0, \src_w, s16
    v_perm_b32      \t1, 0, \src_w, s17
    v_and_b32       \a0, s18, \t0
    v_and_b32       \a1, s18, \t1
    v_lshl_add_u32  \a0, \a0, 7, s22
    v_lshl_add_u32  \a1, \a1, 7, s22
    v_and_b32       \t0, s23, \t0
    v_and_b32       \t1, s23, \t1
    v_lshl_or_b32   \a0, \t0, 8, \a0
    v_lshl_or_b32   \a1, \t1, 8, \a1
    v_pk_fma_f16    \a0, \a0, s52, s53
    v_pk_fma_f16    \a1, \a1, s52, s53
    v_perm_b32      \dst, \a1, \a0, s54
    v_xor_b32       \dst, 0x80808080, \dst
.endm

.macro FP8_DP4A_STAGE_W
    v_and_b32       v28, 1, v0
    v_cmp_eq_u32    vcc_lo, 0, v28
    ; Pair 0: d=0 (v96), d=1 (v97)
    FP8_DEC4_DIV4   v28, v96,  v4, v5, v6, v7
    FP8_DEC4_DIV4   v29, v97,  v4, v5, v6, v7
    v_cndmask_b32   v30, v29, v28, vcc_lo
    ds_write_b32    v116, v30 offset:0
    v_cndmask_b32   v30, v28, v29, vcc_lo
    ds_write_b32    v117, v30 offset:0
    ; Pair 1: d=2 (v98), d=3 (v99)
    FP8_DEC4_DIV4   v28, v98,  v4, v5, v6, v7
    FP8_DEC4_DIV4   v29, v99,  v4, v5, v6, v7
    v_cndmask_b32   v30, v29, v28, vcc_lo
    ds_write_b32    v116, v30 offset:1152
    v_cndmask_b32   v30, v28, v29, vcc_lo
    ds_write_b32    v117, v30 offset:1152
    ; Pair 2: d=4 (v108), d=5 (v109)
    FP8_DEC4_DIV4   v28, v108, v4, v5, v6, v7
    FP8_DEC4_DIV4   v29, v109, v4, v5, v6, v7
    v_cndmask_b32   v30, v29, v28, vcc_lo
    ds_write_b32    v116, v30 offset:2304
    v_cndmask_b32   v30, v28, v29, vcc_lo
    ds_write_b32    v117, v30 offset:2304
    ; Pair 3: d=6 (v110), d=7 (v111)
    FP8_DEC4_DIV4   v28, v110, v4, v5, v6, v7
    FP8_DEC4_DIV4   v29, v111, v4, v5, v6, v7
    v_cndmask_b32   v30, v29, v28, vcc_lo
    ds_write_b32    v116, v30 offset:3456
    v_cndmask_b32   v30, v28, v29, vcc_lo
    ds_write_b32    v117, v30 offset:3456
.endm

.globl block_fp8_gemm_dp4a_64x128
.p2align 8
.type block_fp8_gemm_dp4a_64x128,@function

block_fp8_gemm_dp4a_64x128:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8d_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lfp8d_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8d_exit

    s_lshl_b32      s13, s11, 7                 ; n_base = tgid_x * 128
    s_lshl_b32      s14, s12, 6                 ; m_base = tgid_y * 64
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Lfp8d_exit
    s_cmp_lt_u32    s14, s10
    s_cbranch_scc0  .Lfp8d_exit

    ; m_rem = min(64, M - m_base) -> s28 (drives wm==1 skip when <= 32!)
    s_sub_u32       s28, s10, s14
    s_min_u32       s28, s28, 64

    ; Split flat tid v0 (0..255) -> wave_id (s36 in 0..7), local lane (v0 in 0..31)
    v_lshrrev_b32   v28, 5, v0
    v_readfirstlane_b32 s36, v28
    v_and_b32       v0, 31, v0
    s_and_b32       s37, s36, 3                 ; wn = wave_id & 3 (0..3)
    s_lshr_b32      s38, s36, 2                 ; wm = wave_id >> 2 (0..1)

    ; Advance W_scale row pointer s[2:3] += (tgid_x * K_blocks) * 4
    s_mul_i32       s15, s11, s8
    s_lshl_b32      s15, s15, 2
    s_add_u32       s2, s2, s15
    s_addc_u32      s3, s3, 0

    ; Buffer SRDs for W_fp8 (s[40:43]) and X_f16 (s[44:47])
    s_lshl_b32      s25, s8, 7                  ; K_dim = K_blocks * 128
    s_lshl_b32      s26, s25, 1                 ; K_bytes_f16 = K_dim * 2
    s_mov_b32       s40, s0
    s_and_b32       s41, s1, 0xFFFF
    s_mul_i32       s42, s9, s25                ; N * K_dim bytes
    s_mov_b32       s43, 0x31014000

    s_mov_b32       s44, s4
    s_and_b32       s45, s5, 0xFFFF
    s_mul_i32       s46, s10, s26               ; M * K_dim * 2 bytes
    s_mov_b32       s47, 0x31014000

    ; Persistent W_fp8 voffset v112 = (n_base + wave_id*16 + (lane>>1)) * K_dim + (lane&1)*32
    v_lshrrev_b32   v28, 1, v0                  ; r_in_w (0..15)
    s_lshl_b32      s15, s36, 4                 ; wave_id * 16
    v_add_nc_u32    v29, s15, v28               ; n_local (0..127)
    v_add_nc_u32    v30, s13, v29               ; n_global
    v_mul_lo_u32    v112, v30, s25
    v_and_b32       v31, 1, v0                  ; half_k (0 or 1)
    v_lshl_add_u32  v112, v31, 5, v112          ; + half_k * 32 B

    ; 1-way 0-bank-conflict W_lds write addrs:
    ;   v116 = half_k * (9*576) + n_local * 4
    ;   v117 = (576 + half_k * (7*576)) + n_local * 4
    v_mul_u32_u24   v116, 5184, v31
    v_lshl_add_u32  v116, v29, 2, v116
    v_mul_u32_u24   v117, 4032, v31
    v_add_nc_u32    v117, 576, v117
    v_lshl_add_u32  v117, v29, 2, v117

    ; Consumer LDS read addrs: v1 = wn*128 + (lane&7)*16, v2 = wm*128 + (lane>>3)*32
    s_lshl_b32      s15, s37, 7
    v_and_b32       v1, 7, v0
    v_lshl_add_u32  v1, v1, 4, s15
    s_lshl_b32      s15, s38, 7
    v_lshrrev_b32   v2, 3, v0
    v_lshl_add_u32  v2, v2, 5, s15

    ; Producer X_lds write addr v3 = (lane&3)*288 + (wave_id*8 + (lane>>2))*4
    v_and_b32       v28, 3, v0                  ; g (0..3)
    v_mul_u32_u24   v3, 288, v28
    v_lshrrev_b32   v29, 2, v0                  ; m_in_wave (0..7)
    s_lshl_b32      s15, s36, 3                 ; wave_id * 8
    v_add_nc_u32    v29, s15, v29               ; m_local (0..63)
    v_lshl_add_u32  v3, v29, 2, v3

    ; Persistent X_f16 voffset v113 = (m_base + m_local) * K_bytes_f16 + g*32 (0x80000000 if OOB)
    v_add_nc_u32    v30, s14, v29               ; m_global
    v_mul_lo_u32    v113, v30, s26
    v_lshl_add_u32  v113, v28, 5, v113
    v_cmp_lt_u32    vcc_lo, v30, s10
    v_cndmask_b32   v113, 0x80000000, v113, vcc_lo

    ; Constants
    s_mov_b32       s16, 0x0C010C00
    s_mov_b32       s17, 0x0C030C02
    s_mov_b32       s18, 0x007F007F
    s_mov_b32       s22, 0x08000800
    s_mov_b32       s23, 0x00800080
    s_mov_b32       s52, 0x4C004C00             ; f16vec2(16.0, 16.0)
    s_mov_b32       s53, 0x64806480             ; f16vec2(1152.0, 1152.0)
    s_mov_b32       s54, 0x06040200             ; v_perm_b32 pack 4 low bytes
    s_mov_b32       s57, 0x3C01848E             ; 1.0f / 126.5f
    s_mov_b32       s58, 0x42FD0000             ; 126.5f
    s_mov_b32       s59, 0x40800000             ; 4.0f (cancels FP8 div4!)

    ; Zero 32 FP32 output accumulators v[32:63]
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    s_lshl_b32      s21, s8, 1                  ; total_sub = K_blocks * 2 (>= 2)

    ; ---- PROLOGUE: Load sub-tile 0 (W_fp8, X_f16, W_scale[0]) ----
    s_load_dword    s24, s[2:3], 0
    buffer_load_dwordx4 v[96:99],   v112, s[40:43], 0 offen offset:0  slc
    buffer_load_dwordx4 v[108:111], v112, s[40:43], 0 offen offset:16 slc
    buffer_load_dwordx4 v[100:103], v113, s[44:47], 0 offen offset:0
    buffer_load_dwordx4 v[104:107], v113, s[44:47], 0 offen offset:16
    v_add_nc_u32    v112, 64, v112
    v_add_nc_u32    v113, 128, v113

    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v28, s59, s24
    v_readfirstlane_b32 s56, v28                ; s56 = 4.0f * scale[0]
    s_waitcnt       vmcnt(0)
    DP4A_QUANT_STAGE_X fp8d_pro
    s_setprio       DP4A_PRIO_COMPUTE
    FP8_DP4A_STAGE_W
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s20, 1                      ; sub = 1
    s_cmp_lt_u32    s20, s21
    s_cbranch_scc0  .Lfp8d_tail

    ; ---- STEADY-STATE SOFTWARE-PIPELINED K=64 LOOP (VMEM+SMEM HIDDEN BEHIND 512x dp4a!) ----
.Lfp8d_loop:
    s_lshr_b32      s15, s20, 1                 ; kb = sub >> 1
    s_lshl_b32      s15, s15, 2
    s_load_dword    s24, s[2:3], s15            ; prefetch scale[kb]
    buffer_load_dwordx4 v[96:99],   v112, s[40:43], 0 offen offset:0  slc
    buffer_load_dwordx4 v[108:111], v112, s[40:43], 0 offen offset:16 slc
    buffer_load_dwordx4 v[100:103], v113, s[44:47], 0 offen offset:0
    buffer_load_dwordx4 v[104:107], v113, s[44:47], 0 offen offset:16
    v_add_nc_u32    v112, 64, v112
    v_add_nc_u32    v113, 128, v113

    ; Compute CURRENT K=64 tile in parallel with NEXT VMEM+SMEM loads!
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .Lfp8d_lp_go
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lfp8d_lp_skip
.Lfp8d_lp_go:
    s_setprio       DP4A_PRIO_COMPUTE
    DP4A_PIPE16_COMPUTE_FOLD fp8d_lp
    s_setprio       0
.Lfp8d_lp_skip:
    s_barrier

    ; Wait for next sub-tile scale + VMEM, stage into LDS
    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v28, s59, s24
    v_readfirstlane_b32 s56, v28                ; s56 = 4.0f * scale[kb]
    s_waitcnt       vmcnt(0)
    DP4A_QUANT_STAGE_X fp8d_lp
    s_setprio       DP4A_PRIO_COMPUTE
    FP8_DP4A_STAGE_W
    s_setprio       0
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_add_u32       s20, s20, 1
    s_cmp_lt_u32    s20, s21
    s_cbranch_scc1  .Lfp8d_loop

    ; ---- FINAL K=64 TILE & EPILOGUE STORE ----
.Lfp8d_tail:
    s_cmp_gt_u32    s28, 32
    s_cbranch_scc1  .Lfp8d_tl_go
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lfp8d_exit
.Lfp8d_tl_go:
    s_setprio       DP4A_PRIO_COMPUTE
    DP4A_PIPE16_COMPUTE_FOLD fp8d_tl
    s_setprio       0

    ; Store Y[m_base + wm*32 + lm*8 + m, n_base + wn*32 + ln*4 + r]
    v_and_b32       v4, 7, v0                   ; ln (0..7)
    v_lshlrev_b32   v4, 2, v4                   ; ln * 4
    s_lshl_b32      s15, s37, 5                 ; wn * 32
    v_add_nc_u32    v4, s15, v4
    v_add_nc_u32    v4, s13, v4                 ; n_global (guaranteed < N for N mult 128!)

    v_lshrrev_b32   v5, 3, v0                   ; lm (0..3)
    v_lshlrev_b32   v5, 3, v5                   ; lm * 8
    s_lshl_b32      s15, s38, 5                 ; wm * 32
    v_add_nc_u32    v5, s15, v5
    v_add_nc_u32    v5, s14, v5                 ; m_global

    v_mul_lo_u32    v6, s9, v5
    v_add_nc_u32    v6, v4, v6
    v_lshlrev_b32   v6, 2, v6
    s_lshl_b32      s25, s9, 2                  ; N * 4 B

    .irp m, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v7, \m, v5
        v_cmp_lt_u32    vcc_lo, v7, s10
        s_and_saveexec_b32 s32, vcc_lo
        s_cbranch_execz .Lfp8d_sm_\m
        global_store_dword v6, v[32+8*0+\m], s[6:7] offset:0
        global_store_dword v6, v[32+8*1+\m], s[6:7] offset:4
        global_store_dword v6, v[32+8*2+\m], s[6:7] offset:8
        global_store_dword v6, v[32+8*3+\m], s[6:7] offset:12
.Lfp8d_sm_\m:
        s_or_b32        exec_lo, exec_lo, s32
        v_add_nc_u32    v6, s25, v6
    .endr

.Lfp8d_exit:
    s_endpgm


; ============================================================================
; 5. U09: exl3_trellis_gate_up_dp4a_top8 & exl3_trellis_down_dp4a_top8
;    M=1..8 Decode/Verify Direct-INT8 v_dot4_i32_i8 (dp4a) EXL3 MoE GEMM!
;    - <= 64 VGPRs, <= 64 SGPRs, 0 B LDS (0 bank conflicts, 0 s_barrier!)
;    - 2-op IEEE-1024 FP16 magic-bias MCG->INT8 + in-lane (k_lo, k_hi) pack
;      (0 cross-lane DPP shuffle during decode, 2x v_dot4_i32_i8 per token!)
;    - Input x_i8[M, K] + x_sc[M, K/128] (per-128 block scale from dual_i8)
;    - ABI (14 User SGPRs):
;        s[0:1]  = trellis_ptrs_va (uint64_t[128]; gate_up uses +3072 for up)
;        s[2:3]  = router_idx_va   (int32_t[TOP_K], or 0 for direct slot)
;        s[4:5]  = x_i8_ptr        (int8_t[M, K] or per-slot)
;        s[6:7]  = x_sc_ptr        (float[M, K/128])
;        s[8:9]  = y_f32_ptr       (float[M, slots, N])
;        s10     = K_tiles         (K / 16, multiple of 8)
;        s11     = N_tiles         (N / 16)
;        s12     = k_bits_flags    (bits[7:0]=k_bits in {2,3}, bits[15:8]=M in 1..8,
;                                   bit30=is_gate_up, bit29=x_per_slot)
;        s13     = y_slot_stride   (bytes between slots in y_f32_ptr, e.g. N*4)
;      System SGPRs: s14 = tgid_x (n_tile), s15 = tgid_y (slot 0..7 or 0..15)
;      Grid: (N_tiles, TOP_K [or 2*TOP_K], 1), Block: (32, 1, 1)
; ============================================================================
.macro DP4A_T8_DECODE_K3 b_lo, b_hi
    v_alignbit_b32  v11, \b_hi, \b_lo, v2
    v_lshrrev_b32   v12, v2, \b_hi

    ; Half 1 (k_hi): cw1=k+0 (lo), cw0=k+1 (hi)! col+8 -> v30, col+0 -> v31
    v_and_b32       v13, 0xFFFF, v11
    v_bfe_u32       v14, v11, 3, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v30, v15, v28

    v_bfe_u32       v13, v11, 12, 16
    v_bfe_u32       v14, v11, 15, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v31, v15, v28

    ; Half 0 (k_lo): cw1=k+0 (lo), cw0=k+1 (hi)! col+8 -> v17, col+0 -> v16
    v_bfe_u32       v13, v11, 6, 16
    v_bfe_u32       v14, v11, 9, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v17, v15, v28
    v_lshl_or_b32   v17, v30, 16, v17
    v_xor_b32       v17, 0x80808080, v17

    v_alignbit_b32  v13, v12, v11, 18
    v_and_b32       v13, 0xFFFF, v13
    v_alignbit_b32  v14, v12, v11, 21
    v_and_b32       v14, 0xFFFF, v14
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v16, v15, v28
    v_lshl_or_b32   v16, v31, 16, v16
    v_xor_b32       v16, 0x80808080, v16
.endm

.macro DP4A_T8_DECODE_K2 b_lo, b_hi
    v_alignbit_b32  v11, \b_hi, \b_lo, v2

    ; Half 1 (k_hi): cw1=k+0 (lo), cw0=k+1 (hi)! col+8 -> v30, col+0 -> v31
    v_and_b32       v13, 0xFFFF, v11
    v_bfe_u32       v14, v11, 2, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v30, v15, v28

    v_bfe_u32       v13, v11, 8, 16
    v_bfe_u32       v14, v11, 10, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v31, v15, v28

    ; Half 0 (k_lo): cw1=k+0 (lo), cw0=k+1 (hi)! col+8 -> v17, col+0 -> v16
    v_bfe_u32       v13, v11, 4, 16
    v_bfe_u32       v14, v11, 6, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v17, v15, v28
    v_lshl_or_b32   v17, v30, 16, v17
    v_xor_b32       v17, 0x80808080, v17

    v_bfe_u32       v13, v11, 12, 16
    v_bfe_u32       v14, v11, 14, 16
    DP4A_MCG_H2_U24 v15, v14, v13, v28, v29
    DP4A_F16X2_TO_U8X2 v16, v15, v28
    v_lshl_or_b32   v16, v31, 16, v16
    v_xor_b32       v16, 0x80808080, v16
.endm

.macro DP4A_T8_BODY lbl
    s_cmp_lt_u32    s14, s11
    s_cbranch_scc0  .Ldt8_exit_\lbl
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldt8_exit_\lbl

    ; Unpack k_bits (s24), M (s25), flags (s26)
    s_mov_b32       s26, s12
    s_and_b32       s24, s12, 0xFF              ; k_bits (2 or 3)
    s_bfe_u32       s25, s12, 0x00080008        ; M (1..8)
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Ldt8_exit_\lbl
    s_min_u32       s25, s25, 8

    ; Decode slot (s27) and is_up (s28)
    s_bitcmp1_b32   s26, 30
    s_cbranch_scc0  .Ldt8_no_gu_\lbl
    s_and_b32       s27, s15, 7                 ; slot = tgid_y & 7
    s_lshr_b32      s28, s15, 3                 ; is_up = tgid_y >> 3
    s_branch        .Ldt8_slot_ok_\lbl
.Ldt8_no_gu_\lbl:
    s_mov_b32       s27, s15
    s_mov_b32       s28, 0
.Ldt8_slot_ok_\lbl:

    ; Resolve expert_id (s29) from router_idx_va (s[2:3]) or direct slot
    s_or_b32        s29, s2, s3
    s_cmp_eq_u32    s29, 0
    s_cbranch_scc1  .Ldt8_direct_eid_\lbl
    s_lshl_b32      s29, s27, 2
    s_load_dword    s29, s[2:3], s29
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s29, -1
    s_cbranch_scc1  .Ldt8_exit_\lbl
    s_branch        .Ldt8_load_wptr_\lbl
.Ldt8_direct_eid_\lbl:
    s_mov_b32       s29, s27
.Ldt8_load_wptr_\lbl:
    s_lshl_b32      s29, s29, 3                 ; eid * 8 B
    s_cmp_eq_u32    s28, 0
    s_cbranch_scc1  .Ldt8_wptr_gate_\lbl
    s_add_u32       s29, s29, 3072              ; +3072 B for up_trellis_ptrs
.Ldt8_wptr_gate_\lbl:
    s_load_dwordx2  s[0:1], s[0:1], s29
    s_waitcnt       lgkmcnt(0)

    ; Advance y_f32_ptr (s[8:9]) by tgid_y * y_slot_stride (s13)
    s_mul_i32       s30, s15, s13
    s_mul_hi_u32    s31, s15, s13
    s_add_u32       s8, s8, s30
    s_addc_u32      s9, s9, s31

    ; If x_per_slot (bit 29), advance x_i8_ptr by slot * K_dim, x_sc_ptr by slot * (K_tiles/8)*4
    s_lshl_b32      s32, s10, 4                 ; K_dim = K_tiles * 16 B (int8 stride per token)
    s_lshr_b32      s33, s10, 3                 ; K_blocks = K_tiles / 8
    s_lshl_b32      s34, s33, 2                 ; sc_tok_stride = K_blocks * 4 B
    s_bitcmp1_b32   s26, 29
    s_cbranch_scc0  .Ldt8_x_shared_\lbl
    s_mul_i32       s30, s27, s32
    s_add_u32       s4, s4, s30
    s_addc_u32      s5, s5, 0
    s_mul_i32       s30, s27, s34
    s_add_u32       s6, s6, s30
    s_addc_u32      s7, s7, 0
.Ldt8_x_shared_\lbl:

    ; Trellis tile geometry
    s_lshl_b32      s35, s24, 5                 ; tile_bytes = 32 * k_bits
    s_mul_i32       s20, s11, s35               ; k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s21, s24, 3                 ; tile_dwords = 8 * k_bits
    s_mul_i32       s30, s14, s35               ; n_tile * tile_bytes
    s_add_u32       s0, s0, s30
    s_addc_u32      s1, s1, 0

    ; Clamped coalesced weight dword offset (v1)
    s_sub_u32       s30, s21, 1
    v_min_u32       v1, s30, v0
    v_lshlrev_b32   v1, 2, v1

    ; Official EXL3_DQ_OFFSETS: v3 = i2*4 (LO), v4 = i0*4 (HI), v2 = s2
    v_add_nc_u32    v15, 1, v0
    v_mul_lo_u32    v15, v15, s21
    v_sub_nc_u32    v2, 0, v15
    v_and_b32       v2, 31, v2
    v_sub_nc_u32    v3, v15, 1
    v_lshrrev_b32   v3, 5, v3
    v_lshlrev_b32   v4, 3, v0
    v_add_nc_u32    v4, 1, v4
    v_mul_lo_u32    v4, v4, s24
    v_lshlrev_b32   v15, 5, s21
    v_sub_nc_u32    v15, v15, 16
    v_add_nc_u32    v4, v4, v15
    v_lshrrev_b32   v4, 5, v4
    v_cmp_le_u32    vcc_lo, s21, v4
    v_sub_nc_u32    v15, v4, s21
    v_cndmask_b32   v4, v4, v15, vcc_lo
    v_lshlrev_b32   v3, 2, v3
    v_lshlrev_b32   v4, 2, v4

    ; x_i8 lane offsets: v5 = (lane & 3) * 2, v6 = v5 + 8
    v_and_b32       v5, 3, v0
    v_lshlrev_b32   v5, 1, v5
    v_add_nc_u32    v6, 8, v5

    ; MCG u24 & IEEE-1024 magic-bias constants
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60
    s_mov_b32       s42, 0x07060302
    s_mov_b32       s43, 0x05040100
    s_mov_b32       s52, 0x50005000             ; f16vec2(32.0, 32.0)
    s_mov_b32       s53, 0x64806480             ; f16vec2(1152.0, 1152.0)
    s_mov_b32       s55, 0x0C0C0200             ; extract u8x2(w0, w1)
    s_mov_b32       s56, 0x3D000000             ; 1.0f / 32.0f

    ; Zero FP32 accumulators (v[32:47]) and INT32 block accumulators (v[48:63])
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; Prefetch kt=0 trellis dword -> v7
    global_load_dword v7, v1, s[0:1] slc
    s_mov_b32       s19, 0                      ; kt = 0
    s_mov_b32       s36, 0                      ; kb = 0 (128-elem block index)
    s_setprio       2

.Ldt8_kt_loop_\lbl:
    ; Load x_i8 for m = 0..M-1 (2x ushort -> pack into v[18+m]); also drains v7!
    s_mov_b32       s38, s4
    s_mov_b32       s39, s5
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s25
        s_cbranch_scc0  .Ldt8_xld_done_\lbl\()_\m
        global_load_ushort v26, v5, s[38:39]
        global_load_ushort v27, v6, s[38:39]
        s_waitcnt       vmcnt(0)
        v_lshl_or_b32   v[18+\m], v27, 16, v26
        s_add_u32       s38, s38, s32
        s_addc_u32      s39, s39, 0
.Ldt8_xld_done_\lbl\()_\m:
    .endr

    ; Ensure current trellis dword v7 is ready, then issue next prefetch v8 BEFORE decode+dp4a!
    ds_bpermute_b32 v9,  v3, v7
    ds_bpermute_b32 v10, v4, v7
    s_add_u32       s37, s19, 1
    s_cmp_lt_u32    s37, s10
    s_cbranch_scc0  .Ldt8_no_pref_\lbl
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    global_load_dword v8, v1, s[0:1] slc
.Ldt8_no_pref_\lbl:
    s_waitcnt       lgkmcnt(0)

    s_cmp_eq_u32    s24, 2
    s_cbranch_scc1  .Ldt8_dec_k2_\lbl
    DP4A_T8_DECODE_K3 v9, v10
    s_branch        .Ldt8_dot_\lbl
.Ldt8_dec_k2_\lbl:
    DP4A_T8_DECODE_K2 v9, v10

.Ldt8_dot_\lbl:
    ; 2x v_dot4_i32_i8 per active token (c0 -> v[48+m], c8 -> v[56+m]) while v8 is in flight!
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s25
        s_cbranch_scc0  .Ldt8_dot_done_\lbl\()_\m
        v_dot4_i32_i8   v[48+\m], v16, v[18+\m], v[48+\m]
        v_dot4_i32_i8   v[56+\m], v17, v[18+\m], v[56+\m]
.Ldt8_dot_done_\lbl\()_\m:
    .endr

    ; Wait for prefetched v8 (if issued) and move v8 -> v7
    s_waitcnt       vmcnt(0)
    v_mov_b32       v7, v8
    s_add_u32       s4, s4, 16
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1

    ; Every 8 K-tiles (= 128 elements), fold INT32 block accs into FP32 with x_sc[m, kb] * (1/32)!
    s_and_b32       s37, s19, 7
    s_cmp_eq_u32    s37, 0
    s_cbranch_scc0  .Ldt8_kt_next_\lbl

    s_lshl_b32      s37, s36, 2                 ; kb * 4 B
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s25
        s_cbranch_scc0  .Ldt8_fold_done_\lbl\()_\m
        s_mul_i32       s38, \m, s34
        s_add_u32       s38, s38, s37
        s_load_dword    s39, s[6:7], s38
        s_waitcnt       lgkmcnt(0)
        v_mul_f32       v26, s56, s39
        v_cvt_f32_i32   v27, v[48+\m]
        v_fma_f32       v[32+\m], v27, v26, v[32+\m]
        v_cvt_f32_i32   v27, v[56+\m]
        v_fma_f32       v[40+\m], v27, v26, v[40+\m]
        v_mov_b32       v[48+\m], 0
        v_mov_b32       v[56+\m], 0
.Ldt8_fold_done_\lbl\()_\m:
    .endr
    s_add_u32       s36, s36, 1

.Ldt8_kt_next_\lbl:
    s_cmp_lt_u32    s19, s10
    s_cbranch_scc1  .Ldt8_kt_loop_\lbl

    s_setprio       0

    s_lshl_b32      s38, s13, 3                 ; 8 * y_slot_stride
    s_bitcmp1_b32   s26, 30
    s_cbranch_scc0  .Ldt8_ystr_ok_\lbl
    s_lshl_b32      s38, s13, 4                 ; 16 * y_slot_stride for gate_up
.Ldt8_ystr_ok_\lbl:
    v_lshrrev_b32   v1, 2, v0                   ; col = lane >> 2 (0..7)
    s_lshl_b32      s30, s14, 4                 ; n_tile * 16
    v_add_nc_u32    v1, s30, v1                 ; col0 = n_tile * 16 + col
    v_lshlrev_b32   v1, 2, v1                   ; col0 * 4 B
    v_and_b32       v2, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v2

    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s25
        s_cbranch_scc0  .Ldt8_st_done_\lbl\()_\m
        v_add_f32_dpp   v[32+\m], v[32+\m], v[32+\m] row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[32+\m], v[32+\m], v[32+\m] row_xmask:2 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[40+\m], v[40+\m], v[40+\m] row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[40+\m], v[40+\m], v[40+\m] row_xmask:2 row_mask:0xf bank_mask:0xf
        s_and_saveexec_b32 s39, vcc_lo
        global_store_dword v1, v[32+\m], s[8:9] offset:0
        global_store_dword v1, v[40+\m], s[8:9] offset:32
        s_or_b32        exec_lo, exec_lo, s39
        s_add_u32       s8, s8, s38
        s_addc_u32      s9, s9, 0
.Ldt8_st_done_\lbl\()_\m:
    .endr

.Ldt8_exit_\lbl:
    s_endpgm
.endm

.globl exl3_trellis_gate_up_dp4a_top8
.p2align 8
.type exl3_trellis_gate_up_dp4a_top8,@function
exl3_trellis_gate_up_dp4a_top8:
    DP4A_T8_BODY gu

.globl exl3_trellis_down_dp4a_top8
.p2align 8
.type exl3_trellis_down_dp4a_top8,@function
exl3_trellis_down_dp4a_top8:
    DP4A_T8_BODY dn
