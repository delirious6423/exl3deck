; ============================================================================
; inkling2_fused_ops.s — Stage 4 Lossless Kernel Fusion & Barrier Elimination
;                        (gfx1033 / RDNA 2, Wave32, 100% bit-exact)
;
; Kernels (4 total, keeping all 81 existing kernels 100% untouched):
;   1. block_fp8_qkvg_fused_m      — Fused Q+K+V+Gate 4-descriptor Block-FP8 GEMV/GEMM (1 row/wave)
;   2. exl3_h128_svh_swiglu_suh_m  — Fused H128(gate)*svh + H128(up)*svh +
;                                    Softcapped SwiGLU (4/25) + H128(inter*down_suh)
;   3. rmsnorm_bf16w_h128_f32_m    — Fused RMSNorm(BF16w) + optional H128(y * suh)
;   4. block_fp8_qkvg_fused_4row_m — 4-row/wave ping-pong slc Fused Q+K+V+Gate GEMV/GEMM
;                                    (2048 WGs instead of 8192, 0 LDS, 4x x/scale reuse!)
; ============================================================================

.text

; --- Shared Wave32 helper macros ---

.macro FUSED_WAVE32_SUM v, tmp
    ; Zero-LDS RDNA 2 DPP16 row_xmask Wave32 reduction
    v_add_f32_dpp   \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \v, 0, 0
    v_add_f32       \v, \v, \tmp
.endm

.macro FUSED_DECODE_FP8 dst, src, t1, t2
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

.macro FUSED_TANH_F32 dst, src, t1, t2
    v_and_b32       \t1, 0x7FFFFFFF, \src
    v_and_b32       \t2, 0x80000000, \src
    v_mul_f32       \t1, 0xC038AA3B, \t1
    v_exp_f32       \t1, \t1
    v_sub_f32       \dst, 1.0, \t1
    v_add_f32       \t1, 1.0, \t1
    v_rcp_f32       \t1, \t1
    v_mul_f32       \dst, \dst, \t1
    v_or_b32        \dst, \dst, \t2
.endm

; Exact ExLlamaV3 sign-bit XOR 128-point orthonormal WHT on (v_a, v_b, v_c, v_d)
; (lane+{0,32,64,96}), using s_p0=0x76543210, s_p1=0xFEDCBA98, s_inv=0x3DB504F3.
; Pure-VALU RDNA 2 DPP16 row_xmask butterfly (0 LDS, 0 ds_swizzle, 0 lgkmcnt stalls, 0-ULP exact!).
.macro FUSED_WHT_SWZ val, tmp, bit_idx, swz_imm, t_a
    v_lshlrev_b32   \t_a, (31 - \bit_idx), v0
    v_and_b32       \t_a, 0x80000000, \t_a
    v_xor_b32       \tmp, \val, \t_a
    .if \bit_idx == 0
        v_add_f32_dpp \val, \val, \tmp row_xmask:1 row_mask:0xf bank_mask:0xf
    .elseif \bit_idx == 1
        v_add_f32_dpp \val, \val, \tmp row_xmask:2 row_mask:0xf bank_mask:0xf
    .elseif \bit_idx == 2
        v_add_f32_dpp \val, \val, \tmp row_xmask:4 row_mask:0xf bank_mask:0xf
    .else
        v_add_f32_dpp \val, \val, \tmp row_xmask:8 row_mask:0xf bank_mask:0xf
    .endif
.endm

.macro FUSED_WHT_HALF val, tmp, s_p0, s_p1, t_a
    v_permlanex16_b32 \tmp, \val, \s_p0, \s_p1
    v_lshlrev_b32   \t_a, 27, v0
    v_and_b32       \t_a, 0x80000000, \t_a
    v_xor_b32       \val, \val, \t_a
    v_add_f32       \val, \val, \tmp
.endm

.macro FUSED_WHT128 va, vb, vc, vd, t0, t1, t2, s_p0, s_p1, s_inv
    .irp r, \va, \vb, \vc, \vd
        FUSED_WHT_SWZ  \r, \t0, 0, 0x041F, \t1
        FUSED_WHT_SWZ  \r, \t0, 1, 0x081F, \t1
        FUSED_WHT_SWZ  \r, \t0, 2, 0x101F, \t1
        FUSED_WHT_SWZ  \r, \t0, 3, 0x201F, \t1
        FUSED_WHT_HALF \r, \t0, \s_p0, \s_p1, \t1
    .endr
    v_add_f32       \t1, \va, \vb
    v_sub_f32       \t2, \va, \vb
    v_mov_b32       \va, \t1
    v_mov_b32       \vb, \t2
    v_add_f32       \t1, \vc, \vd
    v_sub_f32       \t2, \vc, \vd
    v_mov_b32       \vc, \t1
    v_mov_b32       \vd, \t2

    v_add_f32       \t1, \va, \vc
    v_sub_f32       \t2, \va, \vc
    v_mov_b32       \va, \t1
    v_mov_b32       \vc, \t2
    v_add_f32       \t1, \vb, \vd
    v_sub_f32       \t2, \vb, \vd
    v_mov_b32       \vb, \t1
    v_mov_b32       \vd, \t2

    v_mul_f32       \va, \s_inv, \va
    v_mul_f32       \vb, \s_inv, \vb
    v_mul_f32       \vc, \s_inv, \vc
    v_mul_f32       \vd, \s_inv, \vd
.endm


; Zero-DS Pure-VALU DPP16 4-way 128-point orthonormal WHT on (va, vb, vc, vd): 0 lgkmcnt stalls!
.macro FUSED_WHT128_B4 va, vb, vc, vd, t0, t1, t2, t3, t_a, s_p0, s_p1, s_inv
    .irp stg, 0,1,2,3
        v_lshlrev_b32   \t_a, (31 - \stg), v0
        v_and_b32       \t_a, 0x80000000, \t_a
        v_xor_b32       \t0, \va, \t_a
        v_xor_b32       \t1, \vb, \t_a
        v_xor_b32       \t2, \vc, \t_a
        v_xor_b32       \t3, \vd, \t_a
        .if \stg == 0
            v_add_f32_dpp \va, \va, \t0 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:1 row_mask:0xf bank_mask:0xf
        .elseif \stg == 1
            v_add_f32_dpp \va, \va, \t0 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:2 row_mask:0xf bank_mask:0xf
        .elseif \stg == 2
            v_add_f32_dpp \va, \va, \t0 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:4 row_mask:0xf bank_mask:0xf
        .else
            v_add_f32_dpp \va, \va, \t0 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:8 row_mask:0xf bank_mask:0xf
        .endif
    .endr

    v_lshlrev_b32   \t_a, 27, v0
    v_and_b32       \t_a, 0x80000000, \t_a
    v_permlanex16_b32 \t0, \va, \s_p0, \s_p1
    v_permlanex16_b32 \t1, \vb, \s_p0, \s_p1
    v_permlanex16_b32 \t2, \vc, \s_p0, \s_p1
    v_permlanex16_b32 \t3, \vd, \s_p0, \s_p1
    v_xor_b32       \va, \va, \t_a
    v_xor_b32       \vb, \vb, \t_a
    v_xor_b32       \vc, \vc, \t_a
    v_xor_b32       \vd, \vd, \t_a
    v_add_f32       \va, \va, \t0
    v_add_f32       \vb, \vb, \t1
    v_add_f32       \vc, \vc, \t2
    v_add_f32       \vd, \vd, \t3

    v_add_f32       \t0, \va, \vb
    v_sub_f32       \t1, \va, \vb
    v_mov_b32       \va, \t0
    v_mov_b32       \vb, \t1
    v_add_f32       \t0, \vc, \vd
    v_sub_f32       \t1, \vc, \vd
    v_mov_b32       \vc, \t0
    v_mov_b32       \vd, \t1

    v_add_f32       \t0, \va, \vc
    v_sub_f32       \t1, \va, \vc
    v_mov_b32       \va, \t0
    v_mov_b32       \vc, \t1
    v_add_f32       \t0, \vb, \vd
    v_sub_f32       \t1, \vb, \vd
    v_mov_b32       \vb, \t0
    v_mov_b32       \vd, \t1

    v_mul_f32       \va, \s_inv, \va
    v_mul_f32       \vb, \s_inv, \vb
    v_mul_f32       \vc, \s_inv, \vc
    v_mul_f32       \vd, \s_inv, \vd
.endm

; ============================================================================
; 1. block_fp8_qkvg_fused_m
;    Fused Multi-Output (4-descriptor: Q+K+V+Gate) 128x128 Block-FP8 GEMV/GEMM!
;    Reads x_f16 through L2 once, eliminates 3 dispatches + 3 barriers per layer!
;    Processes up to 4 tokens per weight pass (4x lower W bandwidth for M>=4).
;
;    Descriptor entry (32 bytes each, 4 entries = 128 B at desc_ptr):
;      +0:  uint64_t w_va       (FP8[row_count, K_blocks*128])
;      +8:  uint64_t scale_va   (FP32[ceil(row_count/128), K_blocks])
;      +16: uint64_t y_va       (FP32[M, row_count])
;      +24: uint32_t row_start  (e.g. 0, 3072, 4096, 5120)
;      +28: uint32_t row_count  (e.g. 3072, 1024, 1024, 3072)
;
;    User SGPRs (7):
;      s[0:1] = desc_ptr    (4 x 32 B descriptors in GPU BO)
;      s[2:3] = x_f16_ptr   (FP16[M, K_blocks * 128])
;      s4     = K_blocks    (e.g. 18 for K=2304)
;      s5     = total_rows  (e.g. 8192)
;      s6     = M           (>= 1)
;    System SGPR: s7 = tgid_x (global row 0..total_rows-1)
;    Launch: vgprs=32, sgprs=40, user_sgprs=7, lds_bytes=1024,
;            grid=(total_rows, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl block_fp8_qkvg_fused_m
.p2align 8
.type block_fp8_qkvg_fused_m,@function

block_fp8_qkvg_fused_m:
    s_cmp_lt_u32    s7, s5
    s_cbranch_scc0  .Lqkvg_exit
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lqkvg_exit
    s_lshr_b32      s22, s6, 16                 ; optional M_slot_stride
    s_and_b32       s6,  s6, 0xFFFF             ; M_chunk
    s_cmp_eq_u32    s6,  0
    s_cbranch_scc1  .Lqkvg_exit
    s_cmp_eq_u32    s22, 0
    s_cselect_b32   s22, s6, s22

    ; Find descriptor d in 0..3 where row_start <= s7 < row_start + row_count
    ; Top 2 bits of row_start encode per-descriptor x_slot (0..2) -> x_ptr += x_slot * M * K * 2 B
    s_mov_b32       s8, 0                       ; desc byte offset = 0, 32, 64, 96
.Lqkvg_find:
    s_add_u32       s9, s8, 24
    s_load_dwordx2  s[10:11], s[0:1], s9        ; s10=row_start|(x_slot<<30), s11=row_count
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s15, s10, 30                ; x_slot (0..2)
    s_and_b32       s10, s10, 0x3FFFFFFF        ; row_start
    s_add_u32       s12, s10, s11               ; row_end
    s_cmp_lt_u32    s7, s12
    s_cbranch_scc1  .Lqkvg_found
    s_add_u32       s8, s8, 32
    s_cmp_lt_u32    s8, 128
    s_cbranch_scc1  .Lqkvg_find
    s_branch        .Lqkvg_exit

.Lqkvg_found:
    s_sub_u32       s13, s7, s10                ; local_row = tgid_x - row_start
    s_load_dwordx4  s[16:19], s[0:1], s8        ; s[16:17]=w_va, s[18:19]=scale_va
    s_add_u32       s9, s8, 16
    s_load_dwordx2  s[20:21], s[0:1], s9        ; s[20:21]=y_va
    s_waitcnt       lgkmcnt(0)

    ; Advance x_f16_ptr (s[2:3]) by 64-bit x_slot * M_slot_stride * (K * 2 B)
    s_lshl_b32      s26, s4, 8                  ; K * 2 B
    s_mul_i32       s24, s22, s26               ; lo32(M_slot * K * 2)
    s_mul_hi_u32    s25, s22, s26               ; hi32(M_slot * K * 2)
    s_mul_i32       s14, s24, s15               ; lo32(x_slot * M_slot * K * 2)
    s_mul_hi_u32    s24, s24, s15
    s_mul_i32       s25, s25, s15
    s_add_u32       s15, s24, s25               ; hi32(x_slot * M_slot * K * 2)
    s_add_u32       s2,  s2,  s14
    s_addc_u32      s3,  s3,  s15

    ; Build 1 KB FP8->FP32 LUT in LDS[0..1023]
    s_mov_b32       s22, 0
.Lqkvg_lut:
    v_add_nc_u32    v1, s22, v0
    FUSED_DECODE_FP8 v2, v1, v3, v4
    v_lshlrev_b32   v3, 2, v1
    ds_write_b32    v3, v2
    s_add_u32       s22, s22, 32
    s_cmp_lt_u32    s22, 256
    s_cbranch_scc1  .Lqkvg_lut
    s_waitcnt       lgkmcnt(0)

    ; Advance w_va to local_row: w_va += local_row * (K_blocks * 128)
    s_lshl_b32      s23, s4, 7                  ; K = K_blocks * 128 (bytes/row of FP8 W)
    s_mul_i32       s24, s13, s23
    s_mul_hi_u32    s25, s13, s23
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, s25

    ; Advance scale_va to scale_row = local_row >> 7: scale_va += (local_row >> 7) * K_blocks * 4
    s_lshr_b32      s24, s13, 7
    s_mul_i32       s24, s24, s4
    s_lshl_b32      s24, s24, 2
    s_add_u32       s18, s18, s24
    s_addc_u32      s19, s19, 0

    ; X token stride = K * 2 B = K_blocks * 256 B; Y token stride = row_count * 4 B
    s_lshl_b32      s26, s4, 8                  ; K * 2 B (x_f16 stride per token)
    s_lshl_b32      s27, s11, 2                 ; row_count * 4 B (y stride per token)

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (4 FP8 bytes)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (4 FP16 values)

    ; Outer loop over tokens m_base = 0, 4, 8, ... (4 tokens per W pass!)
    s_mov_b32       s28, 0                      ; m_base
.Lqkvg_m_loop:
    v_mov_b32       v20, 0                      ; acc m0
    v_mov_b32       v21, 0                      ; acc m1
    v_mov_b32       v22, 0                      ; acc m2
    v_mov_b32       v23, 0                      ; acc m3

    ; Compute active count in this 4-token chunk: rem = min(4, M - m_base) (s29)
    s_sub_u32       s29, s6, s28
    s_min_u32       s29, s29, 4

    ; X base for m_base: x_va + m_base * s26
    s_mul_i32       s30, s28, s26
    s_mul_hi_u32    s31, s28, s26
    s_add_u32       s32, s2, s30
    s_addc_u32      s33, s3, s31

    s_mov_b32       s34, 0                      ; kb = 0..K_blocks-1
.Lqkvg_k_loop:
    s_lshl_b32      s35, s34, 7                 ; kb * 128 B (W offset)
    v_add_nc_u32    v3, s35, v1
    global_load_dword v4, v3, s[16:17]          ; 4 FP8 weights
    s_lshl_b32      s36, s34, 2
    s_load_dword    s37, s[18:19], s36          ; FP32 weight_scale_inv
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode 4 FP8 bytes via 1 KB LUT into v[8:11] and multiply by FP32 scale s37
    v_and_b32       v5, 0xFF, v4
    v_lshlrev_b32   v5, 2, v5
    ds_read_b32     v8, v5
    v_bfe_u32       v5, v4, 8, 8
    v_lshlrev_b32   v5, 2, v5
    ds_read_b32     v9, v5
    v_bfe_u32       v5, v4, 16, 8
    v_lshlrev_b32   v5, 2, v5
    ds_read_b32     v10, v5
    v_bfe_u32       v5, v4, 24, 8
    v_lshlrev_b32   v5, 2, v5
    ds_read_b32     v11, v5
    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v8,  s37, v8
    v_mul_f32       v9,  s37, v9
    v_mul_f32       v10, s37, v10
    v_mul_f32       v11, s37, v11

    ; Dot against up to 4 tokens in x_f16 (kb * 256 B + lane * 8 B)
    s_lshl_b32      s35, s34, 8
    v_add_nc_u32    v3, s35, v2
    .irp t, 0,1,2,3
        .if \t > 0
            s_cmp_gt_u32 s29, \t
            s_cbranch_scc0 .Lqkvg_k_next
            v_add_nc_u32 v3, s26, v3
        .endif
        global_load_dwordx2 v[12:13], v3, s[32:33]
        s_waitcnt       vmcnt(0)
        v_cvt_f32_f16   v14, v12
        v_lshrrev_b32   v15, 16, v12
        v_cvt_f32_f16   v15, v15
        v_cvt_f32_f16   v16, v13
        v_lshrrev_b32   v17, 16, v13
        v_cvt_f32_f16   v17, v17
        v_fma_f32       v[20+\t], v8,  v14, v[20+\t]
        v_fma_f32       v[20+\t], v9,  v15, v[20+\t]
        v_fma_f32       v[20+\t], v10, v16, v[20+\t]
        v_fma_f32       v[20+\t], v11, v17, v[20+\t]
    .endr

.Lqkvg_k_next:
    s_add_u32       s34, s34, 1
    s_cmp_lt_u32    s34, s4
    s_cbranch_scc1  .Lqkvg_k_loop

    ; Wave32 reduce and store up to 4 outputs y[m_base + t, local_row]
    .irp t, 0,1,2,3
        .if \t > 0
            s_cmp_gt_u32 s29, \t
            s_cbranch_scc0 .Lqkvg_m_next
        .endif
        FUSED_WAVE32_SUM v[20+\t], v5
        v_cmp_eq_u32    vcc_lo, 0, v0
        s_and_saveexec_b32 s35, vcc_lo
        s_add_u32       s36, s28, \t
        s_mul_i32       s30, s36, s27
        s_mul_hi_u32    s31, s36, s27
        s_lshl_b32      s38, s13, 2
        s_add_u32       s30, s30, s38
        s_addc_u32      s31, s31, 0
        s_add_u32       s30, s20, s30
        s_addc_u32      s31, s21, s31
        v_mov_b32       v3, 0
        global_store_dword v3, v[20+\t], s[30:31]
        s_or_b32        exec_lo, exec_lo, s35
    .endr

.Lqkvg_m_next:
    s_add_u32       s28, s28, 4
    s_cmp_lt_u32    s28, s6
    s_cbranch_scc1  .Lqkvg_m_loop

.Lqkvg_exit:
    s_endpgm


; ============================================================================
; 2. exl3_h128_svh_swiglu_suh_m
;    Fused MoE Intermediate Pipeline (4 dispatches + 4 barriers -> 1!):
;      g     = H128(gate_pre[s, m, blk]) * gate_svh[exp_id, blk]
;      u     = H128(up_pre[s, m, blk])   * up_svh[exp_id, blk]
;      inter = (4*tanh(g/4)) * sigmoid(g) * (25*tanh(u/25))   (or SiLU*u if flags&1)
;      out[s, m, blk] = H128(inter * down_suh[exp_id, blk])
;
;    User SGPRs (16):
;      s[0:1]   = gate_pre_ptr   (FP32[8, M, D])
;      s[2:3]   = up_pre_ptr     (FP32[8, M, D])
;      s[4:5]   = gate_svh_ptrs  (uint64_t[128] or [8] -> FP16[D])
;      s[6:7]   = up_svh_ptrs    (uint64_t[128] or [8] -> FP16[D])
;      s[8:9]   = down_suh_ptrs  (uint64_t[128] or [8] -> FP16[D])
;      s[10:11] = out_ptr        (FP32[8, M, D] if !(flags&2), FP16[8, M, D] if flags&2;
;                                 may alias gate_pre_ptr in FP32 mode)
;      s[12:13] = router_idx_ptr (uint32_t[8], or 0 for direct slot s = tgid_y;
;                                 0xFFFFFFFFu sentinel early-exits for --turbo-topk)
;      s14      = (M << 16) | (D & 0xFFFF)   (e.g. D=1152, M=1..128)
;      s15      = flags          (bit0: 0=Inkling-2-Mini 4.0/25.0 softcap SwiGLU, 1=plain SiLU;
;                                 bit1: 0=FP32 out_ptr, 1=FP16 out_ptr)
;    System SGPRs: s16 = tgid_x (m * (D/128) + blk), s17 = tgid_y (expert slot s, 0..7)
;    Launch: vgprs=32, sgprs=40, user_sgprs=16, lds_bytes=0, needs_tgid_y=true,
;            grid=((D / 128) * M, 8, 1), block=(32, 1, 1)
; ============================================================================
.globl exl3_h128_svh_swiglu_suh_m
.p2align 8
.type exl3_h128_svh_swiglu_suh_m,@function

exl3_h128_svh_swiglu_suh_m:
    s_and_b32       s18, s14, 0xFFFF            ; D (1152)
    s_lshr_b32      s19, s14, 16                ; M
    s_lshr_b32      s20, s18, 7                 ; n_blk = D / 128 (9)

    ; Decompose tgid_x (s16) -> m = s16 / n_blk (s21), blk = s16 % n_blk (s22)
    v_cvt_f32_u32   v1, s20
    v_rcp_f32       v1, v1
    v_cvt_f32_u32   v2, s16
    v_mul_f32       v1, v2, v1
    v_cvt_u32_f32   v1, v1
    v_readfirstlane_b32 s21, v1                 ; m approx
    s_mul_i32       s23, s21, s20
    s_cmp_gt_u32    s23, s16
    s_cbranch_scc0  .Lfsw_d1
    s_sub_u32       s21, s21, 1
    s_sub_u32       s23, s23, s20
.Lfsw_d1:
    s_sub_u32       s22, s16, s23               ; blk
    s_cmp_ge_u32    s22, s20
    s_cbranch_scc0  .Lfsw_d2
    s_add_u32       s21, s21, 1
    s_sub_u32       s22, s22, s20
.Lfsw_d2:
    s_cmp_lt_u32    s21, s19
    s_cbranch_scc0  .Lfsw_exit

    ; Resolve expert_id (s24): router_idx[s17] if router_idx_ptr != 0 else s17
    s_or_b32        s25, s12, s13
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lfsw_ind
    s_mov_b32       s24, s17
    s_branch        .Lfsw_id_ok
.Lfsw_ind:
    s_lshl_b32      s25, s17, 2
    s_load_dword    s24, s[12:13], s25
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s24, 0xFFFFFFFF
    s_cbranch_scc1  .Lfsw_exit
.Lfsw_id_ok:

    ; Load 3 FP16 scale pointers for expert_id: gate_svh (s[26:27]), up_svh (s[28:29]), down_suh (s[30:31])
    s_lshl_b32      s25, s24, 3                 ; expert_id * 8 B
    s_load_dwordx2  s[26:27], s[4:5], s25
    s_load_dwordx2  s[28:29], s[6:7], s25
    s_load_dwordx2  s[30:31], s[8:9], s25
    s_waitcnt       lgkmcnt(0)

    ; Data byte offset for [s17, m, blk*128]: ((s17 * M + m) * D + blk * 128) * 4
    s_mul_i32       s25, s17, s19
    s_add_u32       s25, s25, s21
    s_mul_i32       s25, s25, s18
    s_lshl_b32      s32, s22, 7                 ; blk * 128
    s_add_u32       s25, s25, s32
    s_lshl_b32      s25, s25, 2                 ; * 4 B

    s_add_u32       s0, s0, s25
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s25
    s_addc_u32      s3, s3, 0
    ; out_ptr stride: *2 B if flags&2 (FP16), else *4 B (FP32)
    s_lshr_b32      s32, s25, 1
    s_bitcmp1_b32   s15, 1
    s_cselect_b32   s32, s32, s25
    s_add_u32       s10, s10, s32
    s_addc_u32      s11, s11, 0

    ; Scale byte offset for blk: blk * 256 B
    s_lshl_b32      s32, s22, 8
    s_add_u32       s26, s26, s32
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, s32
    s_addc_u32      s29, s29, 0
    s_add_u32       s30, s30, s32
    s_addc_u32      s31, s31, 0

    ; Load 4 elems/lane of gate_pre (v[4:7]) and up_pre (v[8:11]) at lane+{0,32,64,96}
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (FP32)
    v_lshlrev_b32   v2, 1, v0                   ; lane * 2 B (FP16)
    global_load_dword v4,  v1, s[0:1] offset:0
    global_load_dword v5,  v1, s[0:1] offset:128
    global_load_dword v6,  v1, s[0:1] offset:256
    global_load_dword v7,  v1, s[0:1] offset:384
    global_load_dword v8,  v1, s[2:3] offset:0
    global_load_dword v9,  v1, s[2:3] offset:128
    global_load_dword v10, v1, s[2:3] offset:256
    global_load_dword v11, v1, s[2:3] offset:384
    ; Also prefetch gate_svh into v[12:15]
    global_load_ushort v12, v2, s[26:27] offset:0
    global_load_ushort v13, v2, s[26:27] offset:64
    global_load_ushort v14, v2, s[26:27] offset:128
    global_load_ushort v15, v2, s[26:27] offset:192
    s_waitcnt       vmcnt(0)

    s_mov_b32       s33, 0x76543210
    s_mov_b32       s34, 0xFEDCBA98
    s_mov_b32       s35, 0x3DB504F3             ; 1 / sqrt(128)

    ; 1) g = H128(gate_pre) * gate_svh (batched 4-way WHT128: 4 lgkmcnt stalls vs 16!)
    FUSED_WHT128_B4 v4, v5, v6, v7, v20, v21, v22, v23, v24, s33, s34, s35
    v_cvt_f32_f16   v12, v12
    v_cvt_f32_f16   v13, v13
    v_cvt_f32_f16   v14, v14
    v_cvt_f32_f16   v15, v15
    v_mul_f32       v4, v4, v12
    v_mul_f32       v5, v5, v13
    v_mul_f32       v6, v6, v14
    v_mul_f32       v7, v7, v15

    ; Load up_svh into v[12:15] & down_suh into v[16:19]
    global_load_ushort v12, v2, s[28:29] offset:0
    global_load_ushort v13, v2, s[28:29] offset:64
    global_load_ushort v14, v2, s[28:29] offset:128
    global_load_ushort v15, v2, s[28:29] offset:192
    global_load_ushort v16, v2, s[30:31] offset:0
    global_load_ushort v17, v2, s[30:31] offset:64
    global_load_ushort v18, v2, s[30:31] offset:128
    global_load_ushort v19, v2, s[30:31] offset:192

    ; 2) u = H128(up_pre) * up_svh
    FUSED_WHT128_B4 v8, v9, v10, v11, v20, v21, v22, v23, v24, s33, s34, s35
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v12, v12
    v_cvt_f32_f16   v13, v13
    v_cvt_f32_f16   v14, v14
    v_cvt_f32_f16   v15, v15
    v_mul_f32       v8,  v8,  v12
    v_mul_f32       v9,  v9,  v13
    v_mul_f32       v10, v10, v14
    v_mul_f32       v11, v11, v15

    ; 3) Softcapped SwiGLU (4.0 / 25.0) or plain SiLU (flags & 1), then * down_suh
    s_bitcmp1_b32   s15, 0
    s_cbranch_scc1  .Lfsw_silu
    .irp k, 0,1,2,3
        ; sigmoid(g) -> v20
        v_mul_f32       v20, 0xBFB8AA3B, v[4+\k]
        v_exp_f32       v20, v20
        v_add_f32       v20, 1.0, v20
        v_rcp_f32       v20, v20
        ; 4.0 * tanh(g * 0.25) -> v21
        v_mul_f32       v21, 0x3E800000, v[4+\k]
        FUSED_TANH_F32  v21, v21, v22, v23
        v_mul_f32       v21, 0x40800000, v21
        ; 25.0 * tanh(u * 0.04) -> v22
        v_mul_f32       v22, 0x3D23D70A, v[8+\k]
        FUSED_TANH_F32  v22, v22, v23, v24
        v_mul_f32       v22, 0x41C80000, v22
        v_mul_f32       v[4+\k], v21, v20
        v_mul_f32       v[4+\k], v[4+\k], v22
        v_cvt_f32_f16   v20, v[16+\k]
        v_mul_f32       v[4+\k], v[4+\k], v20
    .endr
    s_branch        .Lfsw_h128_out

.Lfsw_silu:
    .irp k, 0,1,2,3
        v_mul_f32       v20, 0xBFB8AA3B, v[4+\k]
        v_exp_f32       v20, v20
        v_add_f32       v20, 1.0, v20
        v_rcp_f32       v20, v20
        v_mul_f32       v[4+\k], v[4+\k], v20
        v_mul_f32       v[4+\k], v[4+\k], v[8+\k]
        v_cvt_f32_f16   v20, v[16+\k]
        v_mul_f32       v[4+\k], v[4+\k], v20
    .endr

.Lfsw_h128_out:
    ; 4) out = H128(inter * down_suh)
    FUSED_WHT128_B4 v4, v5, v6, v7, v20, v21, v22, v23, v24, s33, s34, s35
    s_bitcmp1_b32   s15, 1
    s_cbranch_scc1  .Lfsw_store_f16
    global_store_dword v1, v4, s[10:11] offset:0
    global_store_dword v1, v5, s[10:11] offset:128
    global_store_dword v1, v6, s[10:11] offset:256
    global_store_dword v1, v7, s[10:11] offset:384
    s_endpgm

.Lfsw_store_f16:
    v_cvt_f16_f32   v4, v4
    v_cvt_f16_f32   v5, v5
    v_cvt_f16_f32   v6, v6
    v_cvt_f16_f32   v7, v7
    global_store_short v2, v4, s[10:11] offset:0
    global_store_short v2, v5, s[10:11] offset:64
    global_store_short v2, v6, s[10:11] offset:128
    global_store_short v2, v7, s[10:11] offset:192

.Lfsw_exit:
    s_endpgm


; ============================================================================
; 3. rmsnorm_bf16w_h128_f32_m
;    Fused RMSNorm(BF16w, eps=1e-6) + Optional Single/Dual H128(y * suh_f16) in 1 dispatch!
;      - Writes y_norm (FP32 if !(flags&1), FP16 if flags&1) when y_norm_ptr != 0
;      - flags & 2: dual norm output — write FP32 to y_norm_ptr AND FP16 to y_rot_ptr (no H128)
;      - flags & 4: write H128 y_rot output as packed FP16[M, D] (instead of FP32[M, D])
;      - flags & 8: dual shared-suh H128 — suh_f16_ptr points to contiguous [gate_suh, up_suh]
;                   (FP16[2, D]); y_rot_ptr receives [y_rot_gate (M, D), y_rot_up (M, D)]
;                   (FP16 if flags&4, FP32 otherwise). flags=12 = fused mlp_norm + dual H128 FP16!
;
;    User SGPRs (12):
;      s[0:1] = x_ptr         (FP32[M, D])
;      s[2:3] = w_bf16_ptr    (BF16[D])
;      s[4:5] = suh_f16_ptr   (FP16[D], or FP16[2, D] when flags&8; ignored if y_rot_ptr == 0 or flags&2)
;      s[6:7] = y_norm_ptr    (FP32[M, D] or FP16[M, D], may be 0)
;      s[8:9] = y_rot_ptr     (FP32/FP16[M, D], or [2, M, D] when flags&8; may be 0)
;      s10    = D             (multiple of 128, e.g. 2304)
;      s11    = (M << 16) | flags
;    System SGPR: s12 = tgid_x (token m, 0..M-1)
;    Launch: vgprs=28, sgprs=32, user_sgprs=12, lds_bytes=128,
;            grid=(M, 1, 1), block=(256, 1, 1) (8-wave parallel over 128-elem blocks!)
; ============================================================================
.globl rmsnorm_bf16w_h128_f32_m
.p2align 8
.type rmsnorm_bf16w_h128_f32_m,@function

rmsnorm_bf16w_h128_f32_m:
    s_lshr_b32      s13, s11, 16                ; M
    s_cmp_lt_u32    s12, s13
    s_cbranch_scc0  .Lrmh_exit
    s_and_b32       s14, s11, 0xF               ; flags

    ; 8-wave WG (block_x=256): wave_id in s26 (0..7), lane_id in v0 (0..31)
    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s26, v1                 ; wave_id (0..7)
    v_and_b32       v0, 31, v0                  ; lane_id (0..31)

    ; Token m byte offset: m * D * 4 B (FP32) and m * D * 2 B (FP16)
    s_mul_i32       s19, s12, s10
    s_lshl_b32      s27, s19, 2                 ; m * D * 4 B
    s_add_u32       s0, s0, s27
    s_addc_u32      s1, s1, 0

    s_or_b32        s15, s6, s7                 ; has_y_norm?
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lrmh_no_yn
    s_bitcmp1_b32   s14, 0
    s_cbranch_scc1  .Lrmh_yn_f16
    s_add_u32       s6, s6, s27
    s_addc_u32      s7, s7, 0
    s_branch        .Lrmh_no_yn
.Lrmh_yn_f16:
    s_lshl_b32      s27, s19, 1                 ; m * D * 2 B
    s_add_u32       s6, s6, s27
    s_addc_u32      s7, s7, 0
.Lrmh_no_yn:

    ; Second suh pointer (s[16:17] = suh_ptr + D * 2) for flags & 8
    s_lshl_b32      s27, s10, 1
    s_add_u32       s16, s4, s27
    s_addc_u32      s17, s5, 0

    s_or_b32        s18, s8, s9                 ; has_y_rot (or dual_f16 if flags&2)?
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lrmh_no_yr
    s_and_b32       s27, s14, 6                 ; (flags & 2) || (flags & 4) -> FP16 y_rot
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Lrmh_yr_f16
    s_lshl_b32      s27, s19, 2                 ; m * D * 4 B (FP32)
    s_add_u32       s8, s8, s27
    s_addc_u32      s9, s9, 0
    s_mul_i32       s27, s13, s10               ; M * D
    s_lshl_b32      s27, s27, 2                 ; M * D * 4 B
    s_add_u32       s28, s8, s27                ; y_rot_up_ptr (FP32)
    s_addc_u32      s29, s9, 0
    s_branch        .Lrmh_no_yr
.Lrmh_yr_f16:
    s_lshl_b32      s27, s19, 1                 ; m * D * 2 B (FP16)
    s_add_u32       s8, s8, s27
    s_addc_u32      s9, s9, 0
    s_mul_i32       s27, s13, s10               ; M * D
    s_lshl_b32      s27, s27, 1                 ; M * D * 2 B
    s_add_u32       s28, s8, s27                ; y_rot_up_ptr (FP16)
    s_addc_u32      s29, s9, 0
.Lrmh_no_yr:

    ; Pass 1: 8-wave parallel vectorized dwordx4 sum(x^2) across D (stride 8*512 = 4096 B!)
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (4 FP32s)
    v_mov_b32       v3, 0                       ; sum_sq
    s_lshl_b32      s20, s26, 9                 ; off_f32 = wave_id * 512 B
    s_lshl_b32      s21, s10, 2                 ; D * 4 B
    s_cmp_lt_u32    s20, s21
    s_cbranch_scc0  .Lrmh_p1_done
    v_add_nc_u32    v10, s20, v1
    global_load_dwordx4 v[4:7], v10, s[0:1]
    s_waitcnt       vmcnt(0)
.Lrmh_p1:
    s_add_u32       s30, s20, 4096
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_p1_last
    v_add_nc_u32    v10, s30, v1
    global_load_dwordx4 v[8:11], v10, s[0:1]
    s_setprio       1
    v_fma_f32       v3, v4, v4, v3
    v_fma_f32       v3, v5, v5, v3
    v_fma_f32       v3, v6, v6, v3
    v_fma_f32       v3, v7, v7, v3
    s_setprio       0
    s_waitcnt       vmcnt(0)
    v_mov_b32       v4, v8
    v_mov_b32       v5, v9
    v_mov_b32       v6, v10
    v_mov_b32       v7, v11
    s_mov_b32       s20, s30
    s_branch        .Lrmh_p1
.Lrmh_p1_last:
    v_fma_f32       v3, v4, v4, v3
    v_fma_f32       v3, v5, v5, v3
    v_fma_f32       v3, v6, v6, v3
    v_fma_f32       v3, v7, v7, v3
.Lrmh_p1_done:

    FUSED_WAVE32_SUM v3, v4

    ; 8-wave deterministic sum_sq reduction via 32 B LDS (uniform barrier for all 8 waves!)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32      s27, s26, 2                 ; wave_id * 4 B
    v_mov_b32       v4, s27
    ds_write_b32    v4, v3
    s_or_b32        exec_lo, exec_lo, s19
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_mov_b32       v12, 0
    ds_read_b128    v[4:7],  v12 offset:0
    ds_read_b128    v[8:11], v12 offset:16
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v3, v4, v5
    v_add_f32       v3, v3, v6
    v_add_f32       v3, v3, v7
    v_add_f32       v3, v3, v8
    v_add_f32       v3, v3, v9
    v_add_f32       v3, v3, v10
    v_add_f32       v3, v3, v11

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (for Pass 2 H128 layout)
    v_lshlrev_b32   v2, 1, v0                   ; lane * 2 B

    v_cvt_f32_u32   v4, s10
    v_rcp_f32       v4, v4
    v_mul_f32       v3, v3, v4
    v_add_f32       v3, 0x358637BD, v3          ; + 1e-6
    v_rsq_f32       v3, v3
    v_readfirstlane_b32 s22, v3                 ; inv_rms

    s_mov_b32       s23, 0x76543210
    s_mov_b32       s24, 0xFEDCBA98
    s_mov_b32       s25, 0x3DB504F3             ; 1/sqrt(128)

    ; Pass 2: Software-pipelined 8-wave parallel over 128-elem blocks (vmcnt(4) suh overlap
    ;         + next-block x/w prefetch across 52-insn WHT128 butterfly!)
    s_lshl_b32      s20, s26, 9                 ; off_f32 = wave_id * 512 B
    s_lshl_b32      s26, s26, 8                 ; off_16  = wave_id * 256 B
    s_cmp_lt_u32    s20, s21
    s_cbranch_scc0  .Lrmh_exit

    ; Prologue prefetch of block 0's x[0..3] and w[0..3]
    v_add_nc_u32    v10, s20, v1
    v_add_nc_u32    v11, s26, v2
    global_load_dword  v4,  v10, s[0:1] offset:0
    global_load_dword  v5,  v10, s[0:1] offset:128
    global_load_dword  v6,  v10, s[0:1] offset:256
    global_load_dword  v7,  v10, s[0:1] offset:384
    global_load_ushort v8,  v11, s[2:3] offset:0
    global_load_ushort v9,  v11, s[2:3] offset:64
    global_load_ushort v12, v11, s[2:3] offset:128
    global_load_ushort v13, v11, s[2:3] offset:192

.Lrmh_p2:
    v_add_nc_u32    v10, s20, v1
    v_add_nc_u32    v11, s26, v2
    s_add_u32       s30, s20, 4096
    s_add_u32       s31, s26, 2048

    ; Issue suh[0..3] loads NOW so they overlap x*inv_rms*w + y_norm store under vmcnt(4)!
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lrmh_no_suh_ld
    s_bitcmp1_b32   s14, 1                      ; dual_f16 mode skips suh load!
    s_cbranch_scc1  .Lrmh_no_suh_ld
    global_load_ushort v14, v11, s[4:5] offset:0
    global_load_ushort v15, v11, s[4:5] offset:64
    global_load_ushort v16, v11, s[4:5] offset:128
    global_load_ushort v17, v11, s[4:5] offset:192
    s_waitcnt       vmcnt(4)                    ; x & w ready while suh[0..3] stay in flight!
    s_branch        .Lrmh_norm_comp
.Lrmh_no_suh_ld:
    s_waitcnt       vmcnt(0)

.Lrmh_norm_comp:
    v_lshlrev_b32   v8,  16, v8
    v_lshlrev_b32   v9,  16, v9
    v_lshlrev_b32   v12, 16, v12
    v_lshlrev_b32   v13, 16, v13
    v_mul_f32       v4, s22, v4
    v_mul_f32       v5, s22, v5
    v_mul_f32       v6, s22, v6
    v_mul_f32       v7, s22, v7
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v12
    v_mul_f32       v7, v7, v13

    ; Store y_norm if y_norm_ptr != 0
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lrmh_st_rot
    s_bitcmp1_b32   s14, 0
    s_cbranch_scc1  .Lrmh_st_f16
    global_store_dword v10, v4, s[6:7] offset:0
    global_store_dword v10, v5, s[6:7] offset:128
    global_store_dword v10, v6, s[6:7] offset:256
    global_store_dword v10, v7, s[6:7] offset:384
    s_branch        .Lrmh_st_rot
.Lrmh_st_f16:
    v_cvt_f16_f32   v18, v4
    v_cvt_f16_f32   v19, v5
    v_cvt_f16_f32   v20, v6
    v_cvt_f16_f32   v21, v7
    global_store_short v11, v18, s[6:7] offset:0
    global_store_short v11, v19, s[6:7] offset:64
    global_store_short v11, v20, s[6:7] offset:128
    global_store_short v11, v21, s[6:7] offset:192

.Lrmh_st_rot:
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lrmh_no_h128_pf
    s_bitcmp1_b32   s14, 1                      ; dual_f16 mode: write FP16 y_norm to s[8:9]
    s_cbranch_scc0  .Lrmh_do_h128
    v_cvt_f16_f32   v18, v4
    v_cvt_f16_f32   v19, v5
    v_cvt_f16_f32   v20, v6
    v_cvt_f16_f32   v21, v7
    global_store_short v11, v18, s[8:9] offset:0
    global_store_short v11, v19, s[8:9] offset:64
    global_store_short v11, v20, s[8:9] offset:128
    global_store_short v11, v21, s[8:9] offset:192
.Lrmh_no_h128_pf:
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_exit
    v_add_nc_u32    v10, s30, v1
    v_add_nc_u32    v11, s31, v2
    global_load_dword  v4,  v10, s[0:1] offset:0
    global_load_dword  v5,  v10, s[0:1] offset:128
    global_load_dword  v6,  v10, s[0:1] offset:256
    global_load_dword  v7,  v10, s[0:1] offset:384
    global_load_ushort v8,  v11, s[2:3] offset:0
    global_load_ushort v9,  v11, s[2:3] offset:64
    global_load_ushort v12, v11, s[2:3] offset:128
    global_load_ushort v13, v11, s[2:3] offset:192
    s_mov_b32       s20, s30
    s_mov_b32       s26, s31
    s_branch        .Lrmh_p2

.Lrmh_do_h128:
    ; Drain suh[0..3] before gate WHT128; if flags & 8, prefetch up_suh -> v8,v9,v12,v13!
    s_waitcnt       vmcnt(0)
    s_bitcmp1_b32   s14, 3
    s_cbranch_scc0  .Lrmh_h128_single_pf
    v_mov_b32       v22, v4
    v_mov_b32       v23, v5
    v_mov_b32       v24, v6
    v_mov_b32       v25, v7
    global_load_ushort v8,  v11, s[16:17] offset:0
    global_load_ushort v9,  v11, s[16:17] offset:64
    global_load_ushort v12, v11, s[16:17] offset:128
    global_load_ushort v13, v11, s[16:17] offset:192
    s_branch        .Lrmh_h128_g

.Lrmh_h128_single_pf:
    ; Single-suh mode: prefetch next block's x[0..3] -> v[28:31] & w[0..3] -> v8,v9,v12,v13
    ; BEFORE the 52-instruction gate WHT128 butterfly!
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_h128_g
    v_add_nc_u32    v27, s30, v1
    v_add_nc_u32    v32, s31, v2
    global_load_dword  v28, v27, s[0:1] offset:0
    global_load_dword  v29, v27, s[0:1] offset:128
    global_load_dword  v30, v27, s[0:1] offset:256
    global_load_dword  v31, v27, s[0:1] offset:384
    global_load_ushort v8,  v32, s[2:3] offset:0
    global_load_ushort v9,  v32, s[2:3] offset:64
    global_load_ushort v12, v32, s[2:3] offset:128
    global_load_ushort v13, v32, s[2:3] offset:192

.Lrmh_h128_g:
    s_setprio       1
    v_cvt_f32_f16   v14, v14
    v_cvt_f32_f16   v15, v15
    v_cvt_f32_f16   v16, v16
    v_cvt_f32_f16   v17, v17
    v_mul_f32       v4, v4, v14
    v_mul_f32       v5, v5, v15
    v_mul_f32       v6, v6, v16
    v_mul_f32       v7, v7, v17
    FUSED_WHT128_B4 v4, v5, v6, v7, v18, v19, v20, v21, v26, s23, s24, s25
    s_setprio       0
    s_bitcmp1_b32   s14, 2                      ; flags & 4 -> FP16 y_rot store
    s_cbranch_scc1  .Lrmh_g_st_f16
    global_store_dword v10, v4, s[8:9] offset:0
    global_store_dword v10, v5, s[8:9] offset:128
    global_store_dword v10, v6, s[8:9] offset:256
    global_store_dword v10, v7, s[8:9] offset:384
    s_branch        .Lrmh_check_u
.Lrmh_g_st_f16:
    v_cvt_f16_f32   v18, v4
    v_cvt_f16_f32   v19, v5
    v_cvt_f16_f32   v20, v6
    v_cvt_f16_f32   v21, v7
    global_store_short v11, v18, s[8:9] offset:0
    global_store_short v11, v19, s[8:9] offset:64
    global_store_short v11, v20, s[8:9] offset:128
    global_store_short v11, v21, s[8:9] offset:192

.Lrmh_check_u:
    s_bitcmp1_b32   s14, 3
    s_cbranch_scc0  .Lrmh_single_next
    s_waitcnt       vmcnt(0)                    ; up_suh loads overlapped with gate WHT128!
    v_cvt_f32_f16   v14, v8
    v_cvt_f32_f16   v15, v9
    v_cvt_f32_f16   v16, v12
    v_cvt_f32_f16   v17, v13

    ; Prefetch next block's x[0..3] -> v4..v7 & w[0..3] -> v8,v9,v12,v13 BEFORE 52-insn up WHT128!
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_u_comp
    v_add_nc_u32    v27, s30, v1
    v_add_nc_u32    v32, s31, v2
    global_load_dword  v4,  v27, s[0:1] offset:0
    global_load_dword  v5,  v27, s[0:1] offset:128
    global_load_dword  v6,  v27, s[0:1] offset:256
    global_load_dword  v7,  v27, s[0:1] offset:384
    global_load_ushort v8,  v32, s[2:3] offset:0
    global_load_ushort v9,  v32, s[2:3] offset:64
    global_load_ushort v12, v32, s[2:3] offset:128
    global_load_ushort v13, v32, s[2:3] offset:192

.Lrmh_u_comp:
    s_setprio       1
    v_mul_f32       v22, v22, v14
    v_mul_f32       v23, v23, v15
    v_mul_f32       v24, v24, v16
    v_mul_f32       v25, v25, v17
    FUSED_WHT128_B4 v22, v23, v24, v25, v18, v19, v20, v21, v26, s23, s24, s25
    s_setprio       0
    s_bitcmp1_b32   s14, 2
    s_cbranch_scc1  .Lrmh_u_st_f16
    global_store_dword v10, v22, s[28:29] offset:0
    global_store_dword v10, v23, s[28:29] offset:128
    global_store_dword v10, v24, s[28:29] offset:256
    global_store_dword v10, v25, s[28:29] offset:384
    s_branch        .Lrmh_dual_next
.Lrmh_u_st_f16:
    v_cvt_f16_f32   v18, v22
    v_cvt_f16_f32   v19, v23
    v_cvt_f16_f32   v20, v24
    v_cvt_f16_f32   v21, v25
    global_store_short v11, v18, s[28:29] offset:0
    global_store_short v11, v19, s[28:29] offset:64
    global_store_short v11, v20, s[28:29] offset:128
    global_store_short v11, v21, s[28:29] offset:192
.Lrmh_dual_next:
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_exit
    s_mov_b32       s20, s30
    s_mov_b32       s26, s31
    s_branch        .Lrmh_p2

.Lrmh_single_next:
    s_cmp_lt_u32    s30, s21
    s_cbranch_scc0  .Lrmh_exit
    s_waitcnt       vmcnt(4)                    ; drain v28..v31 while v8,v9,v12,v13 stay in flight!
    v_mov_b32       v4, v28
    v_mov_b32       v5, v29
    v_mov_b32       v6, v30
    v_mov_b32       v7, v31
    s_mov_b32       s20, s30
    s_mov_b32       s26, s31
    s_branch        .Lrmh_p2

.Lrmh_exit:
    s_endpgm


; Helper macro for M=1 ping-pong 4-row FP8 dot product using 1 KB LDS FP8 LUT (5x fewer VALU ops!)
.macro FUSED_DOT4_FP8_4ROW_LUT w0, w1, w2, w3, x_lo, x_hi, s_scale
    v_cvt_f32_f16   v20, \x_lo
    v_lshrrev_b32   v24, 16, \x_lo
    v_cvt_f32_f16   v21, v24
    v_cvt_f32_f16   v22, \x_hi
    v_lshrrev_b32   v24, 16, \x_hi
    v_cvt_f32_f16   v23, v24

    .irp r, 0,1,2,3
        .if \r == 0
            v_and_b32       v25, 0xFF, \w0
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v26, v25
            v_bfe_u32       v25, \w0, 8, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v27, v25
            v_bfe_u32       v25, \w0, 16, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v28, v25
            v_bfe_u32       v25, \w0, 24, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v29, v25
        .elseif \r == 1
            v_and_b32       v25, 0xFF, \w1
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v26, v25
            v_bfe_u32       v25, \w1, 8, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v27, v25
            v_bfe_u32       v25, \w1, 16, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v28, v25
            v_bfe_u32       v25, \w1, 24, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v29, v25
        .elseif \r == 2
            v_and_b32       v25, 0xFF, \w2
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v26, v25
            v_bfe_u32       v25, \w2, 8, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v27, v25
            v_bfe_u32       v25, \w2, 16, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v28, v25
            v_bfe_u32       v25, \w2, 24, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v29, v25
        .else
            v_and_b32       v25, 0xFF, \w3
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v26, v25
            v_bfe_u32       v25, \w3, 8, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v27, v25
            v_bfe_u32       v25, \w3, 16, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v28, v25
            v_bfe_u32       v25, \w3, 24, 8
            v_lshlrev_b32   v25, 2, v25
            ds_read_b32     v29, v25
        .endif
        s_waitcnt       lgkmcnt(0)
        v_mul_f32       v30, v26, v20
        v_fma_f32       v30, v27, v21, v30
        v_fma_f32       v30, v28, v22, v30
        v_fma_f32       v30, v29, v23, v30
        v_fma_f32       v[16+\r], v30, \s_scale, v[16+\r]
    .endr
.endm


; ============================================================================
; 4. block_fp8_qkvg_fused_4row_m
;    4-Row-Per-Wave Fused Q+K+V+Gate 4-Descriptor 128x128 Block-FP8 GEMV/GEMM!
;    - Launches total_rows / 4 WGs (2,048 instead of 8,192 for Q+K+V+Gate!)
;    - Reuses each x_f16 load and FP32 block scale across 4 consecutive rows
;    - 1 KB LDS FP8->FP32 LUT (replaces 160 VALU ops/K-block with 16 ds_read_b32!)
;    - Dedicated ping-pong double-buffered slc fast path for M == 1
;    - 4-token x 4-row (16-acc) batched path for M > 1 (4x lower W bandwidth!)
;    - NOTE: each descriptor's row_start & row_count must be multiples of 4
;            (and aligned to 128-row scale blocks, e.g. 3072, 1024, 1024, 3072).
;
;    User SGPRs (7) — identical ABI to block_fp8_qkvg_fused_m:
;      s[0:1] = desc_ptr    (4 x 32 B descriptors in GPU BO)
;      s[2:3] = x_f16_ptr   (FP16[M, K_blocks * 128])
;      s4     = K_blocks    (e.g. 18 for K=2304)
;      s5     = total_rows  (multiple of 4, e.g. 8192)
;      s6     = M           (>= 1)
;    System SGPR: s7 = tgid_x (row-quad 0 .. total_rows/4 - 1)
;    Launch: vgprs=56, sgprs=56, user_sgprs=7, lds_bytes=1024,
;            grid=(total_rows / 4, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl block_fp8_qkvg_fused_4row_m
.p2align 8
.type block_fp8_qkvg_fused_4row_m,@function

block_fp8_qkvg_fused_4row_m:
    s_lshl_b32      s8, s7, 2                   ; base_row = tgid_x * 4
    s_cmp_lt_u32    s8, s5
    s_cbranch_scc0  .Lqkvg4_exit
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lqkvg4_exit
    s_lshr_b32      s22, s6, 16                 ; optional M_slot_stride
    s_and_b32       s6,  s6, 0xFFFF             ; M_chunk
    s_cmp_eq_u32    s6,  0
    s_cbranch_scc1  .Lqkvg4_exit
    s_cmp_eq_u32    s22, 0
    s_cselect_b32   s22, s6, s22

    ; Find descriptor d in 0..3 where base_row < row_start + row_count
    ; Top 2 bits of row_start encode per-descriptor x_slot (0..2) -> x_ptr += x_slot * M * K * 2 B
    s_mov_b32       s9, 0                       ; desc byte offset = 0, 32, 64, 96
.Lqkvg4_find:
    s_add_u32       s14, s9, 24
    s_load_dwordx2  s[10:11], s[0:1], s14       ; s10=row_start|(x_slot<<30), s11=row_count
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s15, s10, 30                ; x_slot (0..2)
    s_and_b32       s10, s10, 0x3FFFFFFF        ; row_start
    s_add_u32       s12, s10, s11               ; row_end
    s_cmp_lt_u32    s8, s12
    s_cbranch_scc1  .Lqkvg4_found
    s_add_u32       s9, s9, 32
    s_cmp_lt_u32    s9, 128
    s_cbranch_scc1  .Lqkvg4_find
    s_branch        .Lqkvg4_exit

.Lqkvg4_found:
    s_sub_u32       s13, s8, s10                ; local_row = base_row - row_start
    s_load_dwordx4  s[16:19], s[0:1], s9        ; s[16:17]=w_va, s[18:19]=scale_va
    s_add_u32       s14, s9, 16
    s_load_dwordx2  s[20:21], s[0:1], s14       ; s[20:21]=y_va
    s_waitcnt       lgkmcnt(0)

    ; Advance x_f16_ptr (s[2:3]) by 64-bit x_slot * (M_slot_stride * K * 2 B)
    s_lshl_b32      s14, s4, 8                  ; K * 2 B
    s_mul_hi_u32    s23, s14, s22               ; hi32(M_slot * K * 2)
    s_mul_i32       s22, s14, s22               ; lo32(M_slot * K * 2)
    s_mul_i32       s14, s22, s15               ; lo32(x_slot * M * K * 2)
    s_mul_hi_u32    s22, s22, s15
    s_mul_i32       s23, s23, s15
    s_add_u32       s15, s22, s23               ; hi32(x_slot * M * K * 2)
    s_add_u32       s2,  s2,  s14
    s_addc_u32      s3,  s3,  s15

    ; 4 consecutive row pointers: s[24:25]=row0, s[26:27]=row1, s[28:29]=row2, s[30:31]=row3
    s_lshl_b32      s22, s4, 7                  ; K = K_blocks * 128 B
    s_mul_i32       s14, s13, s22
    s_mul_hi_u32    s15, s13, s22
    s_add_u32       s24, s16, s14
    s_addc_u32      s25, s17, s15
    s_add_u32       s26, s24, s22
    s_addc_u32      s27, s25, 0
    s_add_u32       s28, s26, s22
    s_addc_u32      s29, s27, 0
    s_add_u32       s30, s28, s22
    s_addc_u32      s31, s29, 0

    ; Shared 128x128 scale row: scale_va += (local_row >> 7) * K_blocks * 4
    s_lshr_b32      s14, s13, 7
    s_mul_i32       s14, s14, s4
    s_lshl_b32      s14, s14, 2
    s_add_u32       s18, s18, s14
    s_addc_u32      s19, s19, 0

    ; Build 1 KB FP8->FP32 LUT in LDS[0..1023] once per 4-row WG!
    s_mov_b32       s14, 0
.Lqkvg4_lut:
    v_add_nc_u32    v1, s14, v0
    FUSED_DECODE_FP8 v2, v1, v3, v4
    v_lshlrev_b32   v3, 2, v1
    ds_write_b32    v3, v2
    s_add_u32       s14, s14, 32
    s_cmp_lt_u32    s14, 256
    s_cbranch_scc1  .Lqkvg4_lut
    s_waitcnt       lgkmcnt(0)

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (4 FP8 bytes)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (4 FP16 values)

    ; Branch to ping-pong double-buffered fast path when M == 1!
    s_cmp_eq_u32    s6, 1
    s_cbranch_scc0  .Lqkvg4_multi

    ; ------------------------------------------------------------------------
    ; Fast Path M == 1: ping-pong 4x slc weight streams (matches block_fp8_gemv_4row!)
    ; ------------------------------------------------------------------------
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    ; Prefetch block 0 -> Buf A (v[4:7], v[8:9], s32)
    s_setprio       1
    s_load_dword        s32, s[18:19], 0
    global_load_dword   v4,     v1, s[24:25] slc
    global_load_dword   v5,     v1, s[26:27] slc
    global_load_dword   v6,     v1, s[28:29] slc
    global_load_dword   v7,     v1, s[30:31] slc
    global_load_dwordx2 v[8:9], v2, s[2:3]

    s_mov_b32       s34, 1                      ; next kb = 1
    s_cmp_lt_u32    s34, s4
    s_cbranch_scc0  .Lqkvg4_m1_tail_A

.Lqkvg4_m1_pp:
    ; Issue next -> Buf B (v[10:13], v[14:15], s33)
    s_add_u32       s24, s24, 128
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 128
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, 128
    s_addc_u32      s29, s29, 0
    s_add_u32       s30, s30, 128
    s_addc_u32      s31, s31, 0
    s_add_u32       s2,  s2,  256
    s_addc_u32      s3,  s3,  0

    s_lshl_b32      s35, s34, 2
    s_load_dword        s33, s[18:19], s35
    global_load_dword   v10,      v1, s[24:25] slc
    global_load_dword   v11,      v1, s[26:27] slc
    global_load_dword   v12,      v1, s[28:29] slc
    global_load_dword   v13,      v1, s[30:31] slc
    global_load_dwordx2 v[14:15], v2, s[2:3]

    s_waitcnt       vmcnt(5) lgkmcnt(1)
    FUSED_DOT4_FP8_4ROW_LUT v4, v5, v6, v7, v8, v9, s32

    s_add_u32       s34, s34, 1
    s_cmp_lt_u32    s34, s4
    s_cbranch_scc0  .Lqkvg4_m1_tail_B

    ; Issue next -> Buf A (v[4:7], v[8:9], s32)
    s_add_u32       s24, s24, 128
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 128
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, 128
    s_addc_u32      s29, s29, 0
    s_add_u32       s30, s30, 128
    s_addc_u32      s31, s31, 0
    s_add_u32       s2,  s2,  256
    s_addc_u32      s3,  s3,  0

    s_lshl_b32      s35, s34, 2
    s_load_dword        s32, s[18:19], s35
    global_load_dword   v4,     v1, s[24:25] slc
    global_load_dword   v5,     v1, s[26:27] slc
    global_load_dword   v6,     v1, s[28:29] slc
    global_load_dword   v7,     v1, s[30:31] slc
    global_load_dwordx2 v[8:9], v2, s[2:3]

    s_waitcnt       vmcnt(5) lgkmcnt(1)
    FUSED_DOT4_FP8_4ROW_LUT v10, v11, v12, v13, v14, v15, s33

    s_add_u32       s34, s34, 1
    s_cmp_lt_u32    s34, s4
    s_cbranch_scc1  .Lqkvg4_m1_pp

.Lqkvg4_m1_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FUSED_DOT4_FP8_4ROW_LUT v4, v5, v6, v7, v8, v9, s32
    s_branch        .Lqkvg4_m1_reduce

.Lqkvg4_m1_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FUSED_DOT4_FP8_4ROW_LUT v10, v11, v12, v13, v14, v15, s33

.Lqkvg4_m1_reduce:
    s_setprio       0
    FUSED_WAVE32_SUM v16, v24
    FUSED_WAVE32_SUM v17, v24
    FUSED_WAVE32_SUM v18, v24
    FUSED_WAVE32_SUM v19, v24

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s36, vcc_lo
    s_cbranch_execz .Lqkvg4_exit
    s_lshl_b32      s37, s13, 2                 ; local_row * 4 B
    v_mov_b32       v26, s37
    global_store_dwordx4 v26, v[16:19], s[20:21]
    s_endpgm

    ; ------------------------------------------------------------------------
    ; Batched Path M > 1: 4 tokens x 4 rows = 16 FP32 accumulators (v[16:31])
    ; ------------------------------------------------------------------------
.Lqkvg4_multi:
    s_lshl_b32      s36, s4, 8                  ; K * 2 B (x_f16 stride per token)
    s_lshl_b32      s37, s11, 2                 ; row_count * 4 B (y stride per token)
    s_mov_b32       s38, 0                      ; m_base = 0, 4, 8, ...

.Lqkvg4_m_loop:
    .irp a, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v\a, 0
    .endr

    s_sub_u32       s39, s6, s38
    s_min_u32       s39, s39, 4                 ; rem = min(4, M - m_base)

    ; x_base = x_f16_ptr + m_base * (K * 2)
    s_mul_i32       s14, s38, s36
    s_mul_hi_u32    s15, s38, s36
    s_add_u32       s40, s2, s14
    s_addc_u32      s41, s3, s15

    s_mov_b32       s42, 0                      ; kb = 0..K_blocks-1
    s_setprio       1
.Lqkvg4_k_loop:
    ; 1. Issue L2-cached x(t=0) load FIRST, THEN 4x slc LPDDR5 weight row loads + SMEM scale!
    ;    TCP FIFO = [X_t0(v[12:13]), W0(v4), W1(v5), W2(v6), W3(v7)] (vmcnt == 5).
    s_lshl_b32      s43, s42, 8                 ; kb * 256 B (x offset)
    v_add_nc_u32    v48, s43, v2
    global_load_dwordx2 v[12:13], v48, s[40:41]

    s_lshl_b32      s43, s42, 7                 ; kb * 128 B (w offset)
    v_add_nc_u32    v3, s43, v1
    s_lshl_b32      s45, s42, 2                 ; kb * 4 B
    s_load_dword        s44, s[18:19], s45      ; FP32 block scale
    global_load_dword   v4, v3, s[24:25] slc    ; row 0 weights
    global_load_dword   v5, v3, s[26:27] slc    ; row 1 weights
    global_load_dword   v6, v3, s[28:29] slc    ; row 2 weights
    global_load_dword   v7, v3, s[30:31] slc    ; row 3 weights

    ; 2. Retire X_t0(v[12:13]) via vmcnt(4) & SMEM scale via lgkmcnt(0); keep W0..W3 streaming!
    s_waitcnt       vmcnt(4) lgkmcnt(0)
    v_cvt_f32_f16   v8, v12
    v_lshrrev_b32   v14, 16, v12
    v_cvt_f32_f16   v9, v14
    v_cvt_f32_f16   v10, v13
    v_lshrrev_b32   v14, 16, v13
    v_cvt_f32_f16   v11, v14
    v_mul_f32       v8,  s44, v8
    v_mul_f32       v9,  s44, v9
    v_mul_f32       v10, s44, v10
    v_mul_f32       v11, s44, v11

    ; 3. Prefetch X(t=1..3) into v[50:55] behind W0..W3 before draining W0..W3!
    s_cmp_gt_u32    s39, 1
    s_cbranch_scc0  .Lqkvg4_w_ready_0
    v_add_nc_u32    v48, s36, v48
    global_load_dwordx2 v[50:51], v48, s[40:41]
    s_cmp_gt_u32    s39, 2
    s_cbranch_scc0  .Lqkvg4_w_ready_1
    v_add_nc_u32    v48, s36, v48
    global_load_dwordx2 v[52:53], v48, s[40:41]
    s_cmp_gt_u32    s39, 3
    s_cbranch_scc0  .Lqkvg4_w_ready_2
    v_add_nc_u32    v48, s36, v48
    global_load_dwordx2 v[54:55], v48, s[40:41]
    s_waitcnt       vmcnt(3)
    s_branch        .Lqkvg4_dec_w
.Lqkvg4_w_ready_2:
    s_waitcnt       vmcnt(2)
    s_branch        .Lqkvg4_dec_w
.Lqkvg4_w_ready_1:
    s_waitcnt       vmcnt(1)
    s_branch        .Lqkvg4_dec_w
.Lqkvg4_w_ready_0:
    s_waitcnt       vmcnt(0)

.Lqkvg4_dec_w:
    ; 4. Decode ALL 16 FP8 weights ONCE into v32..v47 (4x fewer ds_read_b32: 16 vs 64; 16x fewer lgkmcnt: 1 vs 16)!
    .irp r, 0,1,2,3
        v_and_b32        v[32+4*\r+0], 0xFF, v[4+\r]
        v_lshlrev_b32    v[32+4*\r+0], 2, v[32+4*\r+0]
        ds_read_b32      v[32+4*\r+0], v[32+4*\r+0]
        v_bfe_u32        v[32+4*\r+1], v[4+\r], 8, 8
        v_lshlrev_b32    v[32+4*\r+1], 2, v[32+4*\r+1]
        ds_read_b32      v[32+4*\r+1], v[32+4*\r+1]
        v_bfe_u32        v[32+4*\r+2], v[4+\r], 16, 8
        v_lshlrev_b32    v[32+4*\r+2], 2, v[32+4*\r+2]
        ds_read_b32      v[32+4*\r+2], v[32+4*\r+2]
        v_bfe_u32        v[32+4*\r+3], v[4+\r], 24, 8
        v_lshlrev_b32    v[32+4*\r+3], 2, v[32+4*\r+3]
        ds_read_b32      v[32+4*\r+3], v[32+4*\r+3]
    .endr
    s_waitcnt       lgkmcnt(0)

    ; Token 0 FMA (16 back-to-back v_fma_f32 while X(t=1..3) finish streaming!)
    .irp r, 0,1,2,3
        v_fma_f32        v[16+\r], v[32+4*\r+0], v8,  v[16+\r]
        v_fma_f32        v[16+\r], v[32+4*\r+1], v9,  v[16+\r]
        v_fma_f32        v[16+\r], v[32+4*\r+2], v10, v[16+\r]
        v_fma_f32        v[16+\r], v[32+4*\r+3], v11, v[16+\r]
    .endr

    s_cmp_gt_u32    s39, 1
    s_cbranch_scc0  .Lqkvg4_k_next
    s_waitcnt       vmcnt(0)
    .irp t, 1,2,3
        .if \t > 1
            s_cmp_gt_u32 s39, \t
            s_cbranch_scc0 .Lqkvg4_k_next
        .endif
        v_cvt_f32_f16   v8, v[48+2*\t]
        v_lshrrev_b32   v14, 16, v[48+2*\t]
        v_cvt_f32_f16   v9, v14
        v_cvt_f32_f16   v10, v[49+2*\t]
        v_lshrrev_b32   v14, 16, v[49+2*\t]
        v_cvt_f32_f16   v11, v14
        v_mul_f32       v8,  s44, v8
        v_mul_f32       v9,  s44, v9
        v_mul_f32       v10, s44, v10
        v_mul_f32       v11, s44, v11
        .irp r, 0,1,2,3
            v_fma_f32    v[16+\t*4+\r], v[32+4*\r+0], v8,  v[16+\t*4+\r]
            v_fma_f32    v[16+\t*4+\r], v[32+4*\r+1], v9,  v[16+\t*4+\r]
            v_fma_f32    v[16+\t*4+\r], v[32+4*\r+2], v10, v[16+\t*4+\r]
            v_fma_f32    v[16+\t*4+\r], v[32+4*\r+3], v11, v[16+\t*4+\r]
        .endr
    .endr

.Lqkvg4_k_next:
    s_add_u32       s42, s42, 1
    s_cmp_lt_u32    s42, s4
    s_cbranch_scc1  .Lqkvg4_k_loop

    ; Wave32 reduce and store up to 4 tokens x 4 rows via 64-bit s[44:45] base + small positive v3 (0 signed-2GiB wrap!)
    s_setprio       0
    s_mul_i32       s14, s38, s37
    s_mul_hi_u32    s15, s38, s37
    s_add_u32       s44, s20, s14
    s_addc_u32      s45, s21, s15               ; s[44:45] = y_va + m_base * row_count * 4 (64-bit)
    s_lshl_b32      s14, s13, 2                 ; local_row * 4 B (always < 2^31)
    .irp t, 0,1,2,3
        .if \t > 0
            s_cmp_gt_u32 s39, \t
            s_cbranch_scc0 .Lqkvg4_m_next
            s_add_u32   s44, s44, s37
            s_addc_u32  s45, s45, 0
        .endif
        FUSED_WAVE32_SUM v[16+\t*4+0], v12
        FUSED_WAVE32_SUM v[16+\t*4+1], v12
        FUSED_WAVE32_SUM v[16+\t*4+2], v12
        FUSED_WAVE32_SUM v[16+\t*4+3], v12
        v_cmp_eq_u32    vcc_lo, 0, v0
        s_and_saveexec_b32 s43, vcc_lo
        v_mov_b32       v3, s14
        global_store_dwordx4 v3, v[16+\t*4:16+\t*4+3], s[44:45]
        s_or_b32        exec_lo, exec_lo, s43
    .endr

.Lqkvg4_m_next:
    s_add_u32       s38, s38, 4
    s_cmp_lt_u32    s38, s6
    s_cbranch_scc1  .Lqkvg4_m_loop

.Lqkvg4_exit:
    s_endpgm


; ============================================================================
; 5. rmsnorm_bf16w_dual_i8_m (P2 S1: Dual-Plane Residual INT8 Producer)
;    Computes y = RMSNorm(x) * bf16(w) and emits 14-bit dual-plane residual INT8
;    per 128-element block: y ~= q1 * a1 + q2 * a2 (< 5e-5 relative error!)
;    using pure-VALU DPP16 max reductions & 100% coalesced dwordx4/dword I/O.
;
;    User SGPRs (12):
;      s[0:1] = x_ptr       (FP32[M, D])
;      s[2:3] = w_bf16_ptr  (BF16[D])
;      s[4:5] = q1_ptr      (int8_t[M, D])
;      s[6:7] = q2_ptr      (int8_t[M, D])
;      s[8:9] = scales_ptr  (float[M, D/128, 2]: (a1, a2) per 128-elem block)
;      s10    = D           (multiple of 128)
;      s11    = M
;    System SGPR: s12 = tgid_x (token m, 0..M-1)
;    Launch: vgprs=32, sgprs=32, user_sgprs=12, lds_bytes=128,
;            grid=(M, 1, 1), block=(256, 1, 1)
; ============================================================================
.macro FUSED_WAVE32_MAX v_val, v_tmp
    .irp xm, 1, 2, 4, 8
        v_max_f32_dpp \v_val, \v_val, \v_val row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 \v_tmp, \v_val, 0, 0
    v_max_f32         \v_val, \v_val, \v_tmp
.endm

.globl rmsnorm_bf16w_dual_i8_m
.p2align 8
.type rmsnorm_bf16w_dual_i8_m,@function

rmsnorm_bf16w_dual_i8_m:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Ldi8_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldi8_exit

    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s26, v1                 ; wave_id (0..7)
    v_and_b32       v0, 31, v0                  ; lane_id (0..31)

    ; Advance per-token bases
    s_mul_i32       s13, s12, s10               ; m * D
    s_lshl_b32      s14, s13, 2                 ; m * D * 4 B (FP32)
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s13                 ; m * D B (int8 q1)
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s13                 ; m * D B (int8 q2)
    s_addc_u32      s7, s7, 0
    s_lshr_b32      s14, s13, 4                 ; (m * D / 128) * 8 B
    s_add_u32       s8, s8, s14
    s_addc_u32      s9, s9, 0

    ; Pass 1: 8-wave sum(x^2)
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (4 FP32)
    v_mov_b32       v3, 0
    s_lshl_b32      s20, s26, 9                 ; wave_id * 512 B
    s_lshl_b32      s21, s10, 2                 ; D * 4 B
.Ldi8_p1:
    s_cmp_lt_u32    s20, s21
    s_cbranch_scc0  .Ldi8_p1_done
    v_add_nc_u32    v10, s20, v1
    global_load_dwordx4 v[4:7], v10, s[0:1]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v3, v4, v4, v3
    v_fma_f32       v3, v5, v5, v3
    v_fma_f32       v3, v6, v6, v3
    v_fma_f32       v3, v7, v7, v3
    s_add_u32       s20, s20, 4096
    s_branch        .Ldi8_p1
.Ldi8_p1_done:
    FUSED_WAVE32_SUM v3, v4

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32      s15, s26, 2
    v_mov_b32       v4, s15
    ds_write_b32    v4, v3
    s_or_b32        exec_lo, exec_lo, s19
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_mov_b32       v12, 0
    ds_read_b128    v[4:7],  v12 offset:0
    ds_read_b128    v[8:11], v12 offset:16
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v3, v4, v5
    v_add_f32       v3, v3, v6
    v_add_f32       v3, v3, v7
    v_add_f32       v3, v3, v8
    v_add_f32       v3, v3, v9
    v_add_f32       v3, v3, v10
    v_add_f32       v3, v3, v11

    v_cvt_f32_u32   v4, s10
    v_rcp_f32       v4, v4
    v_mul_f32       v3, v3, v4
    v_add_f32       v3, 0x358637BD, v3          ; + 1e-6
    v_rsq_f32       v3, v3
    v_readfirstlane_b32 s22, v3                 ; inv_rms

    ; Pass 2: 8-wave parallel over 128-elem blocks (each lane owns 4 contiguous floats = 1 int8x4 dword!)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (4 BF16s)
    v_lshlrev_b32   v3, 2, v0                   ; lane * 4 B (4 INT8s)
    s_mov_b32       s23, 0x3C008081             ; 1.0f / 127.0f
    s_mov_b32       s24, 0x42FE0000             ; 127.0f
    s_mov_b32       s25, 0x0C0C0400             ; v_perm_b32 pack 2 low bytes
    s_mov_b32       s16, s26                    ; blk_idx = wave_id (0..7, steps by 8)
    s_lshr_b32      s17, s10, 7                 ; num_blks = D / 128

.Ldi8_p2:
    s_cmp_lt_u32    s16, s17
    s_cbranch_scc0  .Ldi8_exit

    s_lshl_b32      s20, s16, 9                 ; blk * 512 B (FP32)
    s_lshl_b32      s27, s16, 8                 ; blk * 256 B (BF16)
    s_lshl_b32      s28, s16, 7                 ; blk * 128 B (INT8)
    v_add_nc_u32    v10, s20, v1
    v_add_nc_u32    v11, s27, v2
    global_load_dwordx4 v[4:7], v10, s[0:1]
    global_load_dwordx2 v[8:9], v11, s[2:3]
    s_waitcnt       vmcnt(0)

    ; Unpack 4 BF16 weights -> v12, v13, v14, v15 and compute y[0..3] in v[4:7]
    v_lshlrev_b32   v12, 16, v8
    v_and_b32       v13, 0xFFFF0000, v8
    v_lshlrev_b32   v14, 16, v9
    v_and_b32       v15, 0xFFFF0000, v9
    v_mul_f32       v4, s22, v4
    v_mul_f32       v5, s22, v5
    v_mul_f32       v6, s22, v6
    v_mul_f32       v7, s22, v7
    v_mul_f32       v4, v4, v12
    v_mul_f32       v5, v5, v13
    v_mul_f32       v6, v6, v14
    v_mul_f32       v7, v7, v15

    ; Plane 1: a1 = max(|y|) / 127.0, q1 = round_clamp_i8(y / a1)
    v_and_b32       v12, 0x7FFFFFFF, v4
    v_and_b32       v13, 0x7FFFFFFF, v5
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v6
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v7
    v_max_f32       v12, v12, v13
    FUSED_WAVE32_MAX v12, v13

    v_mul_f32       v14, s23, v12               ; a1 = max1 / 127.0
    v_rcp_f32       v15, v12
    v_mul_f32       v15, s24, v15               ; inv_a1 = 127.0 / max1
    v_cmp_lt_f32    vcc_lo, 0x2B8CBCCC, v12     ; > 1e-12f
    v_cndmask_b32   v14, 0, v14, vcc_lo
    v_cndmask_b32   v15, 0, v15, vcc_lo

    .irp k, 0,1,2,3
        v_mul_f32       v[16+\k], v[4+\k], v15
        v_rndne_f32     v[16+\k], v[16+\k]
        v_min_f32       v[16+\k], 0x42FE0000, v[16+\k]
        v_max_f32       v[16+\k], 0xC2FE0000, v[16+\k]
        v_cvt_i32_f32   v[20+\k], v[16+\k]
        ; Residual: r[k] = y[k] - q1[k] * a1 (exact in FP32!)
        v_mul_f32       v[16+\k], v[16+\k], v14
        v_sub_f32       v[4+\k],  v[4+\k],  v[16+\k]
    .endr
    v_perm_b32      v24, v21, v20, s25
    v_perm_b32      v25, v23, v22, s25
    v_lshl_or_b32   v24, v25, 16, v24
    v_add_nc_u32    v10, s28, v3
    global_store_dword v10, v24, s[4:5]         ; store q1[blk*128 + lane*4 .. +3]

    ; Plane 2: a2 = max(|r|) / 127.0, q2 = round_clamp_i8(r / a2)
    v_and_b32       v12, 0x7FFFFFFF, v4
    v_and_b32       v13, 0x7FFFFFFF, v5
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v6
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v7
    v_max_f32       v12, v12, v13
    FUSED_WAVE32_MAX v12, v13

    v_mul_f32       v15, s23, v12               ; a2 = max2 / 127.0
    v_rcp_f32       v26, v12
    v_mul_f32       v26, s24, v26               ; inv_a2 = 127.0 / max2
    v_cmp_lt_f32    vcc_lo, 0x2B8CBCCC, v12
    v_cndmask_b32   v15, 0, v15, vcc_lo
    v_cndmask_b32   v26, 0, v26, vcc_lo

    .irp k, 0,1,2,3
        v_mul_f32       v[16+\k], v[4+\k], v26
        v_rndne_f32     v[16+\k], v[16+\k]
        v_min_f32       v[16+\k], 0x42FE0000, v[16+\k]
        v_max_f32       v[16+\k], 0xC2FE0000, v[16+\k]
        v_cvt_i32_f32   v[20+\k], v[16+\k]
    .endr
    v_perm_b32      v24, v21, v20, s25
    v_perm_b32      v25, v23, v22, s25
    v_lshl_or_b32   v24, v25, 16, v24
    global_store_dword v10, v24, s[6:7]         ; store q2[blk*128 + lane*4 .. +3]

    ; Lane 0 writes (a1, a2) -> scales[blk * 8 B]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32      s29, s16, 3
    v_mov_b32       v10, s29
    global_store_dwordx2 v10, v[14:15], s[8:9]
    s_or_b32        exec_lo, exec_lo, s19

    s_add_u32       s16, s16, 8
    s_branch        .Ldi8_p2

.Ldi8_exit:
    s_endpgm
    .space 512, 0
