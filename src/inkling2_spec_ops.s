; ============================================================================
; inkling2_spec_ops.s — Phase 6 M-Batched (M=1..8) Register-Reused Speculative
;                       Verification Kernels for Steam Deck OLED (gfx1033)
;
; Amortizes every weight load & EXL3/FP8 decode across M=4..8 draft tokens in
; registers/LDS to break 30+ effective tok/s at 32K context with DFlash2!
;
; Kernels included (all 256-byte aligned for PM4 COMPUTE_PGM_LO):
;   1. exl3_trellis_gemm_top8_m       — Batched 8-expert × M-token EXL3 GEMM
;                                       (1x u24-MCG decode -> M× v_dot2_f32_f16)
;   2. block_fp8_gemm_lut_m           — Dense 128x128 FP8 LUT GEMM (1 KB LDS,
;                                       1x weight load -> M× v_dot2_f32_f16)
;   3. block_fp8_shortlist_lut_m      — 32K Shortlist FP8 LUT GEMM (1 KB LDS,
;                                       1x weight load -> M× v_dot2_f32_f16)
;   4. flash_attn_swa_gqa_splitk_m    — 32K Split-K Attention for M=1..8 tokens
;                                       (1x KV load + 1 KB LDS FP8 LUT -> M Qs!)
;   5. flash_attn_merge_splitk_m      — Merge S_splits partials for M tokens
;   6. rmsnorm_bf16w_m                — Batched M-token RMSNorm (grid_x=M)
;   7. exl3_hadamard128_scale_top8_m  — Batched 8-expert × M-token WHT128
;   8. moe_weighted_reduce8_m         — Batched M-token Top-8 weighted reduce
;   9. bf16_gemm_f32_m                — Batched M-token BF16 router GEMM
; ============================================================================

.text
.equ PRIO_COMPUTE, 2

; --- Shared helper macros ---

.macro SPEC_DECODE_FP8 dst, src, t1, t2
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

.macro SPEC_WAVE32_SUM val, tmp
    v_add_f32_dpp   \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32       \val, \val, \tmp
.endm

.macro SPEC_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw
    v_mul_u32_u24   \dst, \s_hi16, \cw
    v_lshl_add_u32  \dst, \dst, 16, \tmp
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; Dot packed weight pair \w_pk against all 8 tokens' packed x in v[\xbase..\xbase+7]
; and accumulate into v[\abase..\abase+7]! (8 cycles for all 8 tokens!)
.macro DOT8_TOKENS abase, xbase, w_pk
    v_dot2_f32_f16  v[\abase+0], \w_pk, v[\xbase+0], v[\abase+0]
    v_dot2_f32_f16  v[\abase+1], \w_pk, v[\xbase+1], v[\abase+1]
    v_dot2_f32_f16  v[\abase+2], \w_pk, v[\xbase+2], v[\abase+2]
    v_dot2_f32_f16  v[\abase+3], \w_pk, v[\xbase+3], v[\abase+3]
    v_dot2_f32_f16  v[\abase+4], \w_pk, v[\xbase+4], v[\abase+4]
    v_dot2_f32_f16  v[\abase+5], \w_pk, v[\xbase+5], v[\abase+5]
    v_dot2_f32_f16  v[\abase+6], \w_pk, v[\xbase+6], v[\abase+6]
    v_dot2_f32_f16  v[\abase+7], \w_pk, v[\xbase+7], v[\abase+7]
.endm

; Load M tokens' x_rot[r0..r3] into packed FP16 v[32:39] (r3,r2) and v[40:47] (r1,r0)
; Fast M==8 path batches 4 tokens (8 dwordx2 loads) per wait -> ONLY 2 waits!
.macro LOAD_X_PACK8_M
    s_mov_b32       s26, s4
    s_mov_b32       s27, s5
    s_cmp_eq_u32    s24, 8
    s_cbranch_scc0  70f

    ; Fast M==8 path: Batch 0 (tokens 0,1 -> v[48:55]; tokens 2,3 -> v[36:39,44:47])
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[44:45], v5, s[26:27]
    global_load_dwordx2 v[46:47], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_cvt_pkrtz_f16_f32 v33, v55, v54
    v_cvt_pkrtz_f16_f32 v41, v53, v52
    v_cvt_pkrtz_f16_f32 v34, v39, v38
    v_cvt_pkrtz_f16_f32 v42, v37, v36
    v_cvt_pkrtz_f16_f32 v35, v47, v46
    v_cvt_pkrtz_f16_f32 v43, v45, v44

    ; Batch 1 (tokens 4,5 -> v[48:55]; tokens 6,7 -> v[36:39,44:47])
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[44:45], v5, s[26:27]
    global_load_dwordx2 v[46:47], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v38, v39, v38
    v_cvt_pkrtz_f16_f32 v39, v47, v46
    v_cvt_pkrtz_f16_f32 v46, v37, v36
    v_cvt_pkrtz_f16_f32 v47, v45, v44
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    v_cvt_pkrtz_f16_f32 v37, v55, v54
    v_cvt_pkrtz_f16_f32 v45, v53, v52
    s_branch        93f

70:
    ; Batch 0: tokens 0 & 1 (4 loads in flight -> 1 wait!)
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    v_mov_b32       v33, 0
    v_mov_b32       v41, 0
    s_cmp_lt_u32    1, s24
    s_cbranch_scc0  91f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    v_cvt_pkrtz_f16_f32 v33, v55, v54
    v_cvt_pkrtz_f16_f32 v41, v53, v52
    s_branch        92f
91: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v32, v51, v50
    v_cvt_pkrtz_f16_f32 v40, v49, v48
    s_branch        99f
92:
    ; Batch 1: tokens 2 & 3
    v_mov_b32       v34, 0
    v_mov_b32       v42, 0
    v_mov_b32       v35, 0
    v_mov_b32       v43, 0
    s_cmp_lt_u32    2, s24
    s_cbranch_scc0  98f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    3, s24
    s_cbranch_scc0  90f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v34, v51, v50
    v_cvt_pkrtz_f16_f32 v42, v49, v48
    v_cvt_pkrtz_f16_f32 v35, v55, v54
    v_cvt_pkrtz_f16_f32 v43, v53, v52
    s_branch        89f
90: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v34, v51, v50
    v_cvt_pkrtz_f16_f32 v42, v49, v48
    s_branch        97f
89:
    ; Batch 2: tokens 4 & 5
    v_mov_b32       v36, 0
    v_mov_b32       v44, 0
    v_mov_b32       v37, 0
    v_mov_b32       v45, 0
    s_cmp_lt_u32    4, s24
    s_cbranch_scc0  96f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    5, s24
    s_cbranch_scc0  88f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    v_cvt_pkrtz_f16_f32 v37, v55, v54
    v_cvt_pkrtz_f16_f32 v45, v53, v52
    s_branch        87f
88: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v51, v50
    v_cvt_pkrtz_f16_f32 v44, v49, v48
    s_branch        95f
87:
    ; Batch 3: tokens 6 & 7
    v_mov_b32       v38, 0
    v_mov_b32       v46, 0
    v_mov_b32       v39, 0
    v_mov_b32       v47, 0
    s_cmp_lt_u32    6, s24
    s_cbranch_scc0  94f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    7, s24
    s_cbranch_scc0  86f
    s_add_u32       s26, s26, s23
    s_addc_u32      s27, s27, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v38, v51, v50
    v_cvt_pkrtz_f16_f32 v46, v49, v48
    v_cvt_pkrtz_f16_f32 v39, v55, v54
    v_cvt_pkrtz_f16_f32 v47, v53, v52
    s_branch        93f
86: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v38, v51, v50
    v_cvt_pkrtz_f16_f32 v46, v49, v48
    s_branch        93f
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
93:
.endm


; ============================================================================
; 1. exl3_trellis_gemm_top8_m
;    Batched 8-expert × M-token (M=1..8) EXL3 GEMM!
;    Decodes every 16x16 EXL3 weight tile ONCE (u24-MCG + ds_bpermute, 0 LDS)
;    and accumulates against all M tokens in registers via M× v_dot2_f32_f16!
;
; Layout:
;   x_rot: FP32[M, K] (when x_slot_stride==0, gate/up) or FP32[8, M, K] (down)
;   y_pre: FP32[8, M, N] (expert slot, token m at y_pre + (slot*M + m)*N*4)
;
; User SGPRs (13):
;   s[0:1] = expert_ptrs_va (u64[128] if router_idx!=0, else u64[8])
;   s[2:3] = router_idx_va  (u32[8], or 0 for direct slot indexing)
;   s[4:5] = x_rot_va       (FP32[M, K] or FP32[8, M, K])
;   s[6:7] = y_pre_va       (FP32[8, M, N])
;   s8     = K_tiles        (K / 16)
;   s9     = N_tiles        (N / 16)
;   s10    = k_bits         (2 or 3)
;   s11    = x_slot_stride  (0 for gate/up, M*K for down)
;   s12    = M_tokens       (1..8, e.g. 5 or 8)
; System SGPRs (grid_y=8 > 1):
;   s13    = tgid_x         (n_tile 0..N_tiles-1)
;   s14    = tgid_y         (slot 0..7)
; Grid: (N_tiles, 8, 1), Block: (32, 1, 1), VGPRs: 56, SGPRs: 32, LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemm_top8_m
.p2align 8
.type exl3_trellis_gemm_top8_m,@function

exl3_trellis_gemm_top8_m:
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Lgm_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lgm_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lgm_exit

    s_mov_b32       s24, s12                    ; s24 = M_tokens (1..8)

    ; Indirect or direct expert pointer lookup
    s_or_b32        s15, s2, s3
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lgm_direct
    s_lshl_b32      s15, s14, 2
    s_load_dword    s15, s[2:3], s15
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lgm_load_ptr
.Lgm_direct:
    s_mov_b32       s15, s14
.Lgm_load_ptr:
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[0:1], s[0:1], s15
    s_waitcnt       lgkmcnt(0)

    ; Advance x_rot_va by slot * x_slot_stride * 4 B
    s_mul_i32       s15, s14, s11
    s_lshl_b32      s15, s15, 2
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0

    ; Advance y_pre_va by slot * M * (N_tiles * 16) * 4 B = slot * M * N_tiles * 64 B
    s_mul_i32       s15, s14, s24
    s_mul_i32       s15, s15, s9
    s_lshl_b32      s15, s15, 6
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    ; Token stride in x_rot = K_tiles * 64 B (s23)
    s_lshl_b32      s23, s8, 6

    ; tile_bytes = 32*k_bits, tile_dwords = 8*k_bits, k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s15, s10, 5
    s_mul_i32       s20, s9, s15
    s_lshl_b32      s21, s10, 3

    ; Advance trellis_ptr to n_tile = s13
    s_mul_i32       s16, s13, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Coalesced dword load offset
    s_sub_u32       s15, s21, 1
    v_min_u32       v7, s15, v0
    v_lshlrev_b32   v7, 2, v7

    ; Official exl3_dq.cuh bpermute addresses: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    v_add_nc_u32    v5, 1, v0
    v_mul_lo_u32    v5, v5, s21                 ; (lane + 1) * 8 * k_bits
    v_sub_nc_u32    v2, 0, v5
    v_and_b32       v2, 31, v2                  ; s2 = (-b2_sub) & 31
    v_sub_nc_u32    v3, v5, 1
    v_lshrrev_b32   v3, 5, v3                   ; i2
    v_lshlrev_b32   v4, 3, v0
    v_add_nc_u32    v4, 1, v4
    v_mul_lo_u32    v4, v4, s10
    v_lshlrev_b32   v5, 5, s21
    v_sub_nc_u32    v5, v5, 16
    v_add_nc_u32    v4, v4, v5
    v_lshrrev_b32   v4, 5, v4
    v_cmp_le_u32    vcc_lo, s21, v4
    v_sub_nc_u32    v5, v4, s21
    v_cndmask_b32   v4, v4, v5, vcc_lo          ; i0
    v_lshlrev_b32   v3, 2, v3                   ; i2 * 4 (b/LO)
    v_lshlrev_b32   v4, 2, v4                   ; i0 * 4 (a/HI)

    ; x_rot dwordx2 offsets: v5=(r0,r1), v6=(r2,r3)
    v_and_b32       v5, 3, v0
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v6, 32, v5

    ; Full-rate u24 MCG constants
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60

    ; Zero all 16 FP32 accumulators (8 tokens × c0, 8 tokens × c1)
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    v_mov_b32       v24, 0
    v_mov_b32       v25, 0
    v_mov_b32       v26, 0
    v_mov_b32       v27, 0
    v_mov_b32       v28, 0
    v_mov_b32       v29, 0
    v_mov_b32       v30, 0
    v_mov_b32       v31, 0

    ; Prefetch k_tile = 0 into v8 (L2 cached, no slc!)
    global_load_dword v8, v7, s[0:1]

    s_mov_b32       s19, 0                      ; k_tile = 0
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgm_k2_loop

    ; ===================== SPECIALIZED K=3 M-TOKEN LOOP (PIPELINED) =====================
.Lgm_k3_loop:
    LOAD_X_PACK8_M                              ; waits vmcnt(0), so v8 is ready!
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8

    ; Advance pointers & prefetch NEXT k_tile into v8 during 92-cycle VALU compute!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgm_k3_nopref
    s_waitcnt       lgkmcnt(0)                  ; ensure bpermute read v8 before overwriting v8
    global_load_dword v8, v7, s[0:1]
    s_branch        .Lgm_k3_comp
.Lgm_k3_nopref:
    s_waitcnt       lgkmcnt(0)
.Lgm_k3_comp:
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11

    ; (r3, r2, c1) -> DOT8 into v[24:31]
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     24, 32, v15

    ; (r1, r0, c1) -> DOT8 into v[24:31]
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     24, 40, v15

    ; (r3, r2, c0) -> DOT8 into v[16:23]
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     16, 32, v15

    ; (r1, r0, c0) -> DOT8 into v[16:23]
    v_alignbit_b32  v14, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v14
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_alignbit_b32  v14, v12, v1, 21
    v_and_b32       v14, 0xFFFF, v14
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     16, 40, v15
    s_setprio       0

    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgm_k3_loop
    s_branch        .Lgm_reduce

    ; ===================== SPECIALIZED K=2 M-TOKEN LOOP (PIPELINED) =====================
.Lgm_k2_loop:
    LOAD_X_PACK8_M                              ; waits vmcnt(0), so v8 is ready!
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8

    ; Advance pointers & prefetch NEXT k_tile into v8 during 90-cycle VALU compute!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgm_k2_nopref
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1]
    s_branch        .Lgm_k2_comp
.Lgm_k2_nopref:
    s_waitcnt       lgkmcnt(0)
.Lgm_k2_comp:
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2

    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     24, 32, v15

    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     24, 40, v15

    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     16, 32, v15

    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v48, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v15, v48
    DOT8_TOKENS     16, 40, v15
    s_setprio       0

    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgm_k2_loop

    ; ===================== 4-LANE REDUCE & STORE M TOKENS =====================
.Lgm_reduce:
    ; Pure-VALU DPP16 4-lane reduction (0 ds_swizzle, 0 lgkmcnt waits!)
    .irp grp, 16,24
        .irp i, 0,1,2,3,4,5,6,7
            v_add_f32_dpp   v[\grp+\i], v[\grp+\i], v[\grp+\i] row_xmask:1 row_mask:0xf bank_mask:0xf
        .endr
        .irp i, 0,1,2,3,4,5,6,7
            v_add_f32_dpp   v[\grp+\i], v[\grp+\i], v[\grp+\i] row_xmask:2 row_mask:0xf bank_mask:0xf
        .endr
    .endr

    v_and_b32       v48, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v48
    s_and_saveexec_b32 s25, vcc_lo
    s_cbranch_execz .Lgm_exit

    ; n_tile base offset = n_tile * 64 B; token stride in y_pre = N_tiles * 64 B
    s_lshl_b32      s26, s13, 6
    s_add_u32       s6, s6, s26
    s_addc_u32      s7, s7, 0
    s_lshl_b32      s27, s9, 6                  ; N * 4 B

    v_lshrrev_b32   v48, 2, v0                  ; c0
    v_lshlrev_b32   v48, 2, v48                 ; c0 * 4 B
    v_add_nc_u32    v49, 32, v48                ; (c0 + 8) * 4 B

    ; Store m = 0..M-1
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s24
        s_cbranch_scc0  .Lgm_exit
        global_store_dword v48, v[16+\m], s[6:7]
        global_store_dword v49, v[24+\m], s[6:7]
        s_add_u32       s6, s6, s27
        s_addc_u32      s7, s7, 0
    .endr

.Lgm_exit:
    s_endpgm


; ============================================================================
; 2. block_fp8_gemm_lut_m
;    Dense 128x128 OCP FP8 E4M3FN GEMM for M=1..8 tokens (1 KB LDS FP8->FP16 LUT)!
;    1 row/wave, loads W_fp8 & scale ONCE -> M× v_dot2_f32_f16 across all M tokens!
;
; User SGPR ABI (11):
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K])
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K])
;   s[6:7] = y_ptr       (FP32[M, N])
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim
;   s10    = M_tokens    (1..8)
; System SGPR: s11 = tgid_x (row 0..N-1)
; Grid: (N_dim, 1, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 1024 B
; ============================================================================
.globl block_fp8_gemm_lut_m
.p2align 8
.type block_fp8_gemm_lut_m,@function

block_fp8_gemm_lut_m:
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lfp8m_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8m_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8m_exit

    ; Compute pointers FIRST so k_blk=0 w_fp8 & scale prefetch DURING 1 KB LDS LUT build!
    s_lshl_b32      s12, s8, 7                  ; K_dim
    s_mul_i32       s14, s11, s12
    s_mul_hi_u32    s15, s11, s12
    s_add_u32       s14, s0, s14
    s_addc_u32      s15, s1, s15

    s_lshr_b32      s16, s11, 7
    s_mul_i32       s16, s16, s8
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    s_lshl_b32      s13, s12, 1                 ; x token stride = K_dim * 2 B
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (4 FP8)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (4 FP16)

    ; Prefetch k_blk = 0 w_fp8 (v4) & scale (s20) BEFORE building LDS LUT!
    s_load_dword    s20, s[16:17], 0
    global_load_dword v4, v1, s[14:15] slc

    ; Build 256-entry FP8->FP16 LUT in 1 KB LDS (hides k_blk=0 LPDDR5 latency!)
    s_mov_b32       s19, 0
.Lfp8m_lut_init:
    v_add_nc_u32    v24, s19, v0
    SPEC_DECODE_FP8 v25, v24, v26, v27
    v_cvt_f16_f32   v25, v25
    v_lshlrev_b32   v26, 2, v24
    ds_write_b32    v26, v25
    s_add_u32       s19, s19, 32
    s_cmp_lt_u32    s19, 256
    s_cbranch_scc1  .Lfp8m_lut_init

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0

    s_mov_b32       s18, 0                      ; k_blk = 0
    s_waitcnt       vmcnt(0) lgkmcnt(0)         ; drains LUT writes + k_blk=0 w_fp8 & scale

.Lfp8m_k_loop:
    ; Lookup 4 FP16 weights in 1 KB LDS -> packed w01 (v6), w23 (v7)
    ; Issue Group 0 x loads (tokens 0..3) IN PARALLEL with LDS LUT reads!
    v_and_b32       v24, 0xFF, v4
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v6, v24
    v_bfe_u32       v25, v4, 8, 8
    v_lshlrev_b32   v25, 2, v25
    ds_read_b32     v7, v25
    v_bfe_u32       v26, v4, 16, 8
    v_lshlrev_b32   v26, 2, v26
    ds_read_b32     v28, v26
    v_bfe_u32       v27, v4, 24, 8
    v_lshlrev_b32   v27, 2, v27
    ds_read_b32     v29, v27

    s_mov_b32       s22, s4
    s_mov_b32       s23, s5
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    1, s10
    s_cbranch_scc0  .Lfp8m_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    2, s10
    s_cbranch_scc0  .Lfp8m_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    3, s10
    s_cbranch_scc0  .Lfp8m_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lfp8m_g0w:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_pack_b32_f16  v6, v6, v7                  ; w01
    v_pack_b32_f16  v7, v28, v29                ; w23

    ; Prefetch NEXT k_blk w_fp8 (v3) & scale (s21) BEFORE Group 0/1 compute!
    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8m_g0_dot
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_lshl_b32      s19, s18, 2
    s_load_dword    s21, s[16:17], s19
    global_load_dword v3, v1, s[14:15] slc

.Lfp8m_g0_dot:
    s_setprio       PRIO_COMPUTE
    .irp m, 0,1,2,3
        s_cmp_lt_u32    \m, s10
        s_cbranch_scc0  .Lfp8m_g0_end
        v_dot2_f32_f16  v24, v6, v[8+2*\m], 0
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[16+\m], v24, s20, v[16+\m]
    .endr
.Lfp8m_g0_end:
    s_setprio       0

    ; Group 1: tokens 4..7 (all in flight -> 1 wait!)
    s_cmp_lt_u32    4, s10
    s_cbranch_scc0  .Lfp8m_k_next
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    5, s10
    s_cbranch_scc0  .Lfp8m_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    6, s10
    s_cbranch_scc0  .Lfp8m_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    7, s10
    s_cbranch_scc0  .Lfp8m_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lfp8m_g1w:
    s_waitcnt       vmcnt(0)
    s_setprio       PRIO_COMPUTE
    .irp m, 0,1,2,3
        s_cmp_lt_u32    (4+\m), s10
        s_cbranch_scc0  .Lfp8m_g1_end
        v_dot2_f32_f16  v24, v6, v[8+2*\m], 0
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[20+\m], v24, s20, v[20+\m]
    .endr
.Lfp8m_g1_end:
    s_setprio       0

.Lfp8m_k_next:
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8m_reduce
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_mov_b32       v4, v3
    s_mov_b32       s20, s21
    s_branch        .Lfp8m_k_loop

.Lfp8m_reduce:
    ; Batched 8-way Wave32 reduction (4 lgkmcnt(0) waits instead of 32!)
    .irp xm, 1,2,4,8
        .irp m, 0,1,2,3,4,5,6,7
            v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] row_xmask:\xm row_mask:0xf bank_mask:0xf
        .endr
    .endr
    .irp m, 0,1,2,3,4,5,6,7
        v_permlanex16_b32 v[24+\m], v[16+\m], 0, 0
        v_add_f32         v[16+\m], v[16+\m], v[24+\m]
    .endr

.Lfp8m_store:
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s24, vcc_lo
    s_cbranch_execz .Lfp8m_exit

    s_lshl_b32      s25, s11, 2                 ; row * 4 B
    s_lshl_b32      s26, s9,  2                 ; N * 4 B (token stride in y)
    v_mov_b32       v24, s25
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s10
        s_cbranch_scc0  .Lfp8m_exit
        global_store_dword v24, v[16+\m], s[6:7]
        s_add_u32       s6, s6, s26
        s_addc_u32      s7, s7, 0
    .endr

.Lfp8m_exit:
    s_endpgm


; ============================================================================
; 3. block_fp8_shortlist_lut_m
;    32K Shortlist OCP FP8 LUT GEMM for M=1..8 tokens (1 KB LDS FP8->FP16 LUT)!
;    1x weight load -> M× v_dot2_f32_f16 across all M draft tokens!
;
; User SGPR ABI (13):
;   s[0:1] = w_fp8_ptr   (uint8_t[V, K])
;   s[2:3] = scale_ptr   (float[ceil(V/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K])
;   s[6:7] = y_ptr       (FP32[M, M_rows])
;   s[8:9] = row_idx_ptr (uint32_t[M_rows], e.g. df2-vocab-32k.u32)
;   s10    = K_blocks    (K / 128)
;   s11    = M_rows      (32768)
;   s12    = M_tokens    (1..8)
; System SGPR: s13 = tgid_x (shortlist index 0..M_rows-1)
; Grid: (M_rows, 1, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 1024 B
; ============================================================================
.globl block_fp8_shortlist_lut_m
.p2align 8
.type block_fp8_shortlist_lut_m,@function

block_fp8_shortlist_lut_m:
    s_cmp_lt_u32    s13, s11
    s_cbranch_scc0  .Lslm_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lslm_exit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lslm_exit

    ; Build 256-entry FP8->FP16 LUT in 1 KB LDS
    s_mov_b32       s14, 0
.Lslm_lut_init:
    v_add_nc_u32    v24, s14, v0
    SPEC_DECODE_FP8 v25, v24, v26, v27
    v_cvt_f16_f32   v25, v25
    v_lshlrev_b32   v26, 2, v24
    ds_write_b32    v26, v25
    s_add_u32       s14, s14, 32
    s_cmp_lt_u32    s14, 256
    s_cbranch_scc1  .Lslm_lut_init
    s_waitcnt       lgkmcnt(0)

    ; Load row = row_idx_ptr[tgid_x]
    s_lshl_b32      s14, s13, 2
    s_load_dword    s14, s[8:9], s14
    s_waitcnt       lgkmcnt(0)                  ; s14 = row

    ; 64-bit w_row = w_fp8_ptr + uint64(row) * K_dim
    s_lshl_b32      s15, s10, 7                 ; K_dim
    s_mul_i32       s16, s14, s15
    s_mul_hi_u32    s17, s14, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, s17

    ; scale_row = scale_ptr + (row >> 7) * K_blocks * 4
    s_lshr_b32      s16, s14, 7
    s_mul_i32       s16, s16, s10
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    s_lshl_b32      s15, s15, 1                 ; x token stride = K_dim * 2 B

    v_lshlrev_b32   v1, 2, v0
    v_lshlrev_b32   v2, 3, v0

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0

    s_mov_b32       s18, 0

.Lslm_k_loop:
    s_lshl_b32      s19, s18, 2
    s_load_dword    s20, s[16:17], s19
    global_load_dword v4, v1, s[0:1] slc
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_and_b32       v24, 0xFF, v4
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v6, v24
    v_bfe_u32       v25, v4, 8, 8
    v_lshlrev_b32   v25, 2, v25
    ds_read_b32     v7, v25
    v_bfe_u32       v26, v4, 16, 8
    v_lshlrev_b32   v26, 2, v26
    ds_read_b32     v8, v26
    v_bfe_u32       v27, v4, 24, 8
    v_lshlrev_b32   v27, 2, v27
    ds_read_b32     v9, v27
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v6, v6, v7
    v_pack_b32_f16  v7, v8, v9

    s_mov_b32       s22, s4
    s_mov_b32       s23, s5
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    1, s12
    s_cbranch_scc0  .Lslm_g0w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    2, s12
    s_cbranch_scc0  .Lslm_g0w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    3, s12
    s_cbranch_scc0  .Lslm_g0w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lslm_g0w:
    s_waitcnt       vmcnt(0)
    .irp m, 0,1,2,3
        s_cmp_lt_u32    \m, s12
        s_cbranch_scc0  .Lslm_k_next
        v_mov_b32       v24, 0
        v_dot2_f32_f16  v24, v6, v[8+2*\m], v24
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[16+\m], v24, s20, v[16+\m]
    .endr

    s_cmp_lt_u32    4, s12
    s_cbranch_scc0  .Lslm_k_next
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    5, s12
    s_cbranch_scc0  .Lslm_g1w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    6, s12
    s_cbranch_scc0  .Lslm_g1w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    7, s12
    s_cbranch_scc0  .Lslm_g1w
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lslm_g1w:
    s_waitcnt       vmcnt(0)
    .irp m, 0,1,2,3
        s_cmp_lt_u32    (4+\m), s12
        s_cbranch_scc0  .Lslm_k_next
        v_mov_b32       v24, 0
        v_dot2_f32_f16  v24, v6, v[8+2*\m], v24
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[20+\m], v24, s20, v[20+\m]
    .endr

.Lslm_k_next:
    s_add_u32       s0, s0, 128
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 256
    s_addc_u32      s5, s5, 0
    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s10
    s_cbranch_scc1  .Lslm_k_loop

    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s12
        s_cbranch_scc0  .Lslm_store
        SPEC_WAVE32_SUM v[16+\m], v24
    .endr

.Lslm_store:
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s24, vcc_lo
    s_cbranch_execz .Lslm_exit

    s_lshl_b32      s25, s13, 2                 ; shortlist_idx * 4 B
    s_lshl_b32      s26, s11, 2                 ; M_rows * 4 B
    v_mov_b32       v24, s25
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s12
        s_cbranch_scc0  .Lslm_exit
        global_store_dword v24, v[16+\m], s[6:7]
        s_add_u32       s6, s6, s26
        s_addc_u32      s7, s7, 0
    .endr

.Lslm_exit:
    s_endpgm


; ============================================================================
; 4. flash_attn_swa_gqa_splitk_m
;    32K Split-K Flash-Attention for M=1..8 draft tokens simultaneously!
;    - grid = (24, S_splits, 1) (1 WG per Q head × S_splits splits, e.g. S=4 ->
;      96 WGs × 8 waves = 768 waves!), block = (256, 1, 1).
;    - 1 KB LDS[0..1023] = FP8->FP32 LUT; 4 KB LDS[1024..5119] = Q[0..7, 128]
;      (reused after token loop for 8-wave partial merge!).
;    - Reads K & V ONCE per token (L2-shared across 3 GQA Q heads), decodes
;      FP8 ONCE via LDS LUT, and updates all M=1..8 tokens' (m, l, O[0..3])
;      in registers (v[16:47] = O[0..7], s[32:47] = m/l[0..7])!
;
; User SGPR ABI (16):
;   s[0:1]  = q_ptr           (FP32[M, 24, 128])
;   s[2:3]  = k_cache_ptr     (uint8_t[8, max_seq, 128])
;   s[4:5]  = v_cache_ptr     (uint8_t[8, max_seq, 128])
;   s[6:7]  = kv_scale_ptr    (FP32[8, max_seq, 2])
;   s[8:9]  = partial_out_ptr (FP32[M, 24, S_splits, 128])
;   s[10:11]= partial_ml_ptr  (FP32[M, 24, S_splits, 2])
;   s12     = seq_len
;   s13     = swa_window
;   s14     = sink_logit      (FP32 bits; applied only on split==0)
;   s15     = (M_tokens << 28) | (S_splits << 20) | (max_seq & 0xFFFFF)
; System SGPRs (grid_y = S_splits > 1):
;   s16     = tgid_x          (q_head 0..23)
;   s17     = tgid_y          (split 0..S_splits-1)
; Grid: (24, S_splits, 1), Block: (256, 1, 1), VGPRs: 64, SGPRs: 64, LDS: 5632 B
; ============================================================================
.globl flash_attn_swa_gqa_splitk_m
.p2align 8
.type flash_attn_swa_gqa_splitk_m,@function

flash_attn_swa_gqa_splitk_m:
    v_and_b32       v3, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v50, 5, v0
    v_readfirstlane_b32 s27, v50                ; wave_id (0..7)
    v_lshlrev_b32   v1, 4, v3                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v3                   ; lane * 4 B

    ; Unpack M_tokens (s48), S_splits (s49), max_seq (s50) from s15
    s_lshr_b32      s48, s15, 28                ; M_tokens (1..8)
    s_bfe_u32       s49, s15, (8 << 16) | 20    ; S_splits (bits 27:20)
    s_and_b32       s50, s15, 0x000FFFFF        ; max_seq (up to 1M)
    s_lshl_b32      s51, s49, 3                 ; token stride = S_splits * 8

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023] AND loads Q[0..M-1, q_head, 128] into LDS[1024..5119]
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Latm_init_wait
    s_mov_b32       s28, 0
.Latm_lut_loop:
    v_add_nc_u32    v50, s28, v3
    SPEC_DECODE_FP8 v51, v50, v52, v53
    v_lshlrev_b32   v52, 2, v50
    ds_write_b32    v52, v51
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Latm_lut_loop

    ; Load Q[m, q_head, 128] * (1/sqrt(128)) into LDS[1024 + m*512 + lane*16]
    s_lshl_b32      s19, s16, 9                 ; q_head * 512 B
    s_mov_b32       s29, 0x3DB504F3             ; 1/sqrt(128)
    s_mov_b32       s28, 0                      ; m = 0..M-1
.Latm_q_load:
    s_mul_i32       s30, s28, 12288             ; m * 24 * 512 B
    s_add_u32       s30, s30, s19
    s_add_u32       s20, s0, s30
    s_addc_u32      s21, s1, 0
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_waitcnt       vmcnt(0)
    v_mul_f32       v4, s29, v4
    v_mul_f32       v5, s29, v5
    v_mul_f32       v6, s29, v6
    v_mul_f32       v7, s29, v7
    s_lshl_b32      s30, s28, 9                 ; m * 512 B
    v_add_nc_u32    v50, s30, v1
    ds_write_b128   v50, v[4:7] offset:1024
    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, s48
    s_cbranch_scc1  .Latm_q_load
    s_waitcnt       lgkmcnt(0)
.Latm_init_wait:
    s_barrier

    ; kv_head = q_head / 3
    s_mul_hi_u32    s52, s16, 0x55555556

    ; start_pos
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Latm_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Latm_full
    s_sub_u32       s18, s12, s13
.Latm_full:

    ; 64-bit KV cache base for kv_head = s52
    s_mul_i32       s20, s52, s50
    s_mul_hi_u32    s21, s52, s50
    s_lshl_b64      s[22:23], s[20:21], 7
    s_add_u32       s2, s2, s22
    s_addc_u32      s3, s3, s23
    s_add_u32       s4, s4, s22
    s_addc_u32      s5, s5, s23
    s_lshl_b64      s[22:23], s[20:21], 3
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, s23

    ; Initialize (m[0..7], l[0..7]) in s[32:47] and O[0..7] in v[16:47]
    s_or_b32        s29, s17, s27
    s_cmp_eq_u32    s29, 0
    s_cselect_b32   s32, s14, 0xF1000000
    s_cselect_b32   s33, 0x3F800000, 0
    .irp m, 1,2,3,4,5,6,7
        s_mov_b32   s[32+2*\m], s32
        s_mov_b32   s[33+2*\m], s33
    .endr
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_mov_b32   v\r, 0
    .endr

    s_mov_b32       s26, 0x3FB8AA3B             ; log2(e)

    ; t = start_pos + split * 8 + wave_id, stride = S_splits * 8 (s51)
    s_lshl_b32      s28, s17, 3
    s_add_u32       s28, s28, s27
    s_add_u32       s28, s28, s18
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Latm_merge

.Latm_seq_loop:
    ; Load K & V ONCE for all M tokens (L2-shared across 3 GQA Q heads!)
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v50, s29, v2
    global_load_dword v48, v50, s[2:3]
    global_load_dword v49, v50, s[4:5]
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode 4 K bytes ONCE via 1 KB LDS[0..1023] LUT into v[4:7]
    v_and_b32       v50, 0xFF, v48
    v_lshlrev_b32   v50, 2, v50
    ds_read_b32     v4, v50
    v_bfe_u32       v51, v48, 8, 8
    v_lshlrev_b32   v51, 2, v51
    ds_read_b32     v5, v51
    v_bfe_u32       v52, v48, 16, 8
    v_lshlrev_b32   v52, 2, v52
    ds_read_b32     v6, v52
    v_bfe_u32       v53, v48, 24, 8
    v_lshlrev_b32   v53, 2, v53
    ds_read_b32     v7, v53
    ; Decode 4 V bytes ONCE via 1 KB LDS[0..1023] LUT into v[8:11]
    v_and_b32       v50, 0xFF, v49
    v_lshlrev_b32   v50, 2, v50
    ds_read_b32     v8, v50
    v_bfe_u32       v51, v49, 8, 8
    v_lshlrev_b32   v51, 2, v51
    ds_read_b32     v9, v51
    v_bfe_u32       v52, v49, 16, 8
    v_lshlrev_b32   v52, 2, v52
    ds_read_b32     v10, v52
    v_bfe_u32       v53, v49, 24, 8
    v_lshlrev_b32   v53, 2, v53
    ds_read_b32     v11, v53
    s_waitcnt       lgkmcnt(0)

    ; Update all M tokens (m = 0..M-1) against K_dec (v[4:7]) & V_dec (v[8:11])!
    ; Causal mask: t <= (seq_len - M) + m  <=>  t + M <= seq_len + m
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s48
        s_cbranch_scc0  .Latm_next_t
        s_add_u32       s29, s28, s48
        s_add_u32       s30, s12, \m
        s_cmp_le_u32    s29, s30
        s_cbranch_scc0  .Latm_m_skip_\m
        v_add_nc_u32    v50, (1024 + \m * 512), v1
        ds_read_b128    v[12:15], v50           ; Q[m] from LDS
        s_waitcnt       lgkmcnt(0)

        v_mul_f32       v50, v12, v4
        v_fma_f32       v50, v13, v5, v50
        v_fma_f32       v50, v14, v6, v50
        v_fma_f32       v50, v15, v7, v50
        v_mul_f32       v50, s22, v50           ; * k_scale
        SPEC_WAVE32_SUM v50, v51                ; score

        v_max_f32       v51, s[32+2*\m], v50    ; m_new
        v_sub_f32       v52, s[32+2*\m], v51
        v_mul_f32       v52, s26, v52
        v_exp_f32       v52, v52                ; alpha
        v_sub_f32       v50, v50, v51
        v_mul_f32       v50, s26, v50
        v_exp_f32       v50, v50                ; p
        v_fma_f32       v53, s[33+2*\m], v52, v50
        v_readfirstlane_b32 s[32+2*\m], v51
        v_readfirstlane_b32 s[33+2*\m], v53

        v_mul_f32       v[16+4*\m], v[16+4*\m], v52
        v_mul_f32       v[17+4*\m], v[17+4*\m], v52
        v_mul_f32       v[18+4*\m], v[18+4*\m], v52
        v_mul_f32       v[19+4*\m], v[19+4*\m], v52

        v_mul_f32       v50, s23, v50           ; p * v_scale
        v_fma_f32       v[16+4*\m], v50, v8,  v[16+4*\m]
        v_fma_f32       v[17+4*\m], v50, v9,  v[17+4*\m]
        v_fma_f32       v[18+4*\m], v50, v10, v[18+4*\m]
        v_fma_f32       v[19+4*\m], v50, v11, v[19+4*\m]
.Latm_m_skip_\m:
    .endr

.Latm_next_t:
    s_add_u32       s28, s28, s51
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .Latm_seq_loop

.Latm_merge:
    ; Reuse LDS[1024..5183] to merge the 8 waves for each token m = 0..M-1!
    s_barrier
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s48
        s_cbranch_scc0  .Latm_exit

        s_lshl_b32      s29, s27, 9
        v_add_nc_u32    v50, s29, v1
        ds_write_b128   v50, v[16+4*\m:19+4*\m] offset:1024

        v_cmp_eq_u32    vcc_lo, 0, v3
        s_and_saveexec_b32 s30, vcc_lo
        s_lshl_b32      s31, s27, 2
        v_mov_b32       v51, s31
        v_mov_b32       v52, s[32+2*\m]
        v_mov_b32       v53, s[33+2*\m]
        ds_write_b32    v51, v52 offset:5120
        ds_write_b32    v51, v53 offset:5152
        s_or_b32        exec_lo, exec_lo, s30

        s_waitcnt       lgkmcnt(0)
        s_barrier

        s_cmp_eq_u32    s27, 0
        s_cbranch_scc0  .Latm_m_bar_\m

        ; Wave 0 merges 8 waves in LDS
        v_mov_b32       v50, 0xF1000000
        s_mov_b32       s28, 0
.Latm_ml_\m:
        s_lshl_b32      s29, s28, 2
        v_mov_b32       v51, s29
        ds_read_b32     v52, v51 offset:5120
        s_waitcnt       lgkmcnt(0)
        v_max_f32       v50, v50, v52
        s_add_u32       s28, s28, 1
        s_cmp_lt_u32    s28, 8
        s_cbranch_scc1  .Latm_ml_\m
        v_readfirstlane_b32 s31, v50            ; m_split

        v_mov_b32       v50, 0                  ; l_split
        v_mov_b32       v4, 0
        v_mov_b32       v5, 0
        v_mov_b32       v6, 0
        v_mov_b32       v7, 0
        s_mov_b32       s28, 0
.Latm_mg_\m:
        s_lshl_b32      s29, s28, 2
        v_mov_b32       v51, s29
        ds_read_b32     v52, v51 offset:5120
        ds_read_b32     v53, v51 offset:5152
        s_lshl_b32      s30, s28, 9
        v_add_nc_u32    v54, s30, v1
        ds_read_b128    v[8:11], v54 offset:1024
        s_waitcnt       lgkmcnt(0)

        v_sub_f32       v52, v52, s31
        v_mul_f32       v52, s26, v52
        v_exp_f32       v52, v52
        v_fma_f32       v50, v53, v52, v50
        v_fma_f32       v4,  v8,  v52, v4
        v_fma_f32       v5,  v9,  v52, v5
        v_fma_f32       v6,  v10, v52, v6
        v_fma_f32       v7,  v11, v52, v7

        s_add_u32       s28, s28, 1
        s_cmp_lt_u32    s28, 8
        s_cbranch_scc1  .Latm_mg_\m

        ; slot = ((m * 24 + q_head) * S_splits) + split
        s_mov_b32       s29, (\m * 24)
        s_add_u32       s29, s29, s16
        s_mul_i32       s29, s29, s49
        s_add_u32       s29, s29, s17
        s_lshl_b32      s30, s29, 9
        s_add_u32       s20, s8, s30
        s_addc_u32      s21, s9, 0
        global_store_dwordx4 v1, v[4:7], s[20:21]

        v_cmp_eq_u32    vcc_lo, 0, v3
        s_and_saveexec_b32 s30, vcc_lo
        s_lshl_b32      s29, s29, 3
        s_add_u32       s20, s10, s29
        s_addc_u32      s21, s11, 0
        v_mov_b32       v51, 0
        v_mov_b32       v52, s31
        v_mov_b32       v53, v50
        global_store_dwordx2 v51, v[52:53], s[20:21]
        s_or_b32        exec_lo, exec_lo, s30

.Latm_m_bar_\m:
        s_barrier
    .endr

.Latm_exit:
    s_endpgm


; ============================================================================
; 5. flash_attn_merge_splitk_m
;    Final merge of S_splits partials for all M tokens × 24 Q heads in 1 call!
;    grid = (24 * M_tokens, 1, 1), block = (32, 1, 1), LDS = 0 B.
;
; User SGPR ABI (9):
;   s[0:1] = partial_out_ptr (FP32[M, 24, S_splits, 128])
;   s[2:3] = partial_ml_ptr  (FP32[M, 24, S_splits, 2])
;   s[4:5] = gate_ptr        (FP32[M, 24, 128])
;   s[6:7] = out_ptr         (FP32[M, 24, 128])
;   s8     = S_splits
; System SGPR: s9 = tgid_x (flat index mq = m * 24 + q_head, 0..24*M-1)
; ============================================================================
.globl flash_attn_merge_splitk_m
.p2align 8
.type flash_attn_merge_splitk_m,@function

flash_attn_merge_splitk_m:
    s_mul_i32       s10, s9, s8
    s_lshl_b32      s11, s10, 9
    s_add_u32       s0, s0, s11
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s11, s10, 3
    s_add_u32       s2, s2, s11
    s_addc_u32      s3, s3, 0

    v_mov_b32       v14, 0xF1000000
    s_mov_b32       s12, 0
.Lmgm_mloop:
    s_lshl_b32      s13, s12, 3
    s_load_dword    s14, s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v14, s14, v14
    s_add_u32       s12, s12, 1
    s_cmp_lt_u32    s12, s8
    s_cbranch_scc1  .Lmgm_mloop
    v_readfirstlane_b32 s15, v14

    v_lshlrev_b32   v1, 4, v0
    v_mov_b32       v15, 0
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    s_mov_b32       s16, 0x3FB8AA3B
    s_mov_b32       s12, 0
.Lmgm_aloop:
    s_lshl_b32      s13, s12, 3
    s_load_dwordx2  s[18:19], s[2:3], s13
    s_lshl_b32      s14, s12, 9
    v_add_nc_u32    v2, s14, v1
    global_load_dwordx4 v[4:7], v2, s[0:1]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_mov_b32       v8, s18
    v_sub_f32       v8, v8, s15
    v_mul_f32       v8, s16, v8
    v_exp_f32       v8, v8

    v_fma_f32       v15, s19, v8, v15
    v_fma_f32       v16, v4,  v8, v16
    v_fma_f32       v17, v5,  v8, v17
    v_fma_f32       v18, v6,  v8, v18
    v_fma_f32       v19, v7,  v8, v19

    s_add_u32       s12, s12, 1
    s_cmp_lt_u32    s12, s8
    s_cbranch_scc1  .Lmgm_aloop

    v_rcp_f32       v15, v15
    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15

    s_lshl_b32      s11, s9, 9
    s_add_u32       s4, s4, s11
    s_addc_u32      s5, s5, 0
    global_load_dwordx4 v[4:7], v1, s[4:5]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s17, 0xBFB8AA3B
    .irp r, 4,5,6,7
        v_mul_f32   v\r, s17, v\r
        v_exp_f32   v\r, v\r
        v_add_f32   v\r, 1.0, v\r
        v_rcp_f32   v\r, v\r
        v_mul_f32   v[12+\r], v[12+\r], v\r
    .endr

    s_add_u32       s6, s6, s11
    s_addc_u32      s7, s7, 0
    global_store_dwordx4 v1, v[16:19], s[6:7]
    s_endpgm


; ============================================================================
; 6. rmsnorm_bf16w_m — Batched M-token RMSNorm (grid=(M, 1, 1), block=(32,1,1))
; User SGPRs (9):
;   s[0:1]=x(f32[M,D]), s[2:3]=w(bf16[D]), s[4:5]=y(f16 or f32[M,D]),
;   s6=D, s7=eps_bits, s8=out_f32(0=f16, 1=f32)
; System SGPR: s9 = tgid_x (token index m = 0..M-1)
; ============================================================================
.globl rmsnorm_bf16w_m
.p2align 8
.type rmsnorm_bf16w_m,@function

rmsnorm_bf16w_m:
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lrmsm_exit
    s_cmp_eq_u32    s8, 2
    s_cbranch_scc1  .Lrmsm_mg_concat
    s_cmp_eq_u32    s8, 3
    s_cbranch_scc1  .Lrmsm_mg_gate

    s_mul_i32       s10, s9, s6
    s_lshl_b32      s11, s10, 2                 ; m * D * 4 B
    s_add_u32       s0, s0, s11
    s_addc_u32      s1, s1, 0

    s_cmp_eq_u32    s8, 0
    s_cbranch_scc0  .Lrmsm_y32
    s_lshl_b32      s11, s10, 1                 ; m * D * 2 B (FP16)
.Lrmsm_y32:
    s_add_u32       s4, s4, s11
    s_addc_u32      s5, s5, 0

    v_mov_b32       v4, 0
    s_mov_b32       s10, 0
.Lrmsm_sq:
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrmsm_sqn
    v_lshlrev_b32   v2, 2, v1
    global_load_dword v5, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v5, v5, v4
.Lrmsm_sqn:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrmsm_sq

    SPEC_WAVE32_SUM v4, v6
    v_cvt_f32_u32   v6, s6
    v_rcp_f32       v6, v6
    v_fma_f32       v4, v4, v6, s7
    v_rsq_f32       v4, v4

    s_mov_b32       s10, 0
.Lrmsm_out:
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrmsm_outn
    v_lshlrev_b32   v2, 2, v1
    v_lshlrev_b32   v3, 1, v1
    global_load_dword  v5, v2, s[0:1]
    global_load_ushort v6, v3, s[2:3]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v6, 16, v6
    v_mul_f32       v5, v5, v4
    v_mul_f32       v5, v5, v6
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc0  .Lrmsm_st32
    v_cvt_f16_f32   v5, v5
    global_store_short v3, v5, s[4:5]
    s_branch        .Lrmsm_outn
.Lrmsm_st32:
    global_store_dword v2, v5, s[4:5]
.Lrmsm_outn:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrmsm_out
.Lrmsm_exit:
    s_endpgm

; ---- Mode s8==2: Dual unweighted RMSNorm + Concat [h_norm, m_norm] -> concat[M, 2*D] ----
;   s[0:1]=h[M,D], s[2:3]=msg[M,D], s[4:5]=concat[M,2*D], s6=D (mult of 4), s7=eps_bits, s9=m
.Lrmsm_mg_concat:
    s_mul_i32       s10, s9, s6
    s_mul_hi_u32    s11, s9, s6
    s_lshl_b64      s[10:11], s[10:11], 2       ; m * D * 4 B
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, s11                 ; h[m]
    s_add_u32       s2, s2, s10
    s_addc_u32      s3, s3, s11                 ; msg[m]
    s_lshl_b64      s[10:11], s[10:11], 1       ; m * 2 * D * 4 B
    s_add_u32       s4, s4, s10
    s_addc_u32      s5, s5, s11                 ; concat_h[m]
    s_lshl_b32      s14, s6, 2                  ; D * 4 B
    s_add_u32       s12, s4, s14
    s_addc_u32      s13, s5, 0                  ; concat_m[m]

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 (elements)
    v_mov_b32       v12, 0                      ; sum_h2
    v_mov_b32       v13, 0                      ; sum_m2
    s_mov_b32       s15, 0                      ; d_base = 0, 128, ...
.Lmgc_rms:
    v_add_nc_u32    v2, s15, v1
    v_cmp_lt_u32    vcc_lo, v2, s6
    s_and_saveexec_b32 s16, vcc_lo
    s_cbranch_execz .Lmgc_rms_n
    v_lshlrev_b32   v3, 2, v2
    global_load_dwordx4 v[4:7],  v3, s[0:1]
    global_load_dwordx4 v[8:11], v3, s[2:3]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v12, v4,  v4,  v12
    v_fma_f32       v12, v5,  v5,  v12
    v_fma_f32       v12, v6,  v6,  v12
    v_fma_f32       v12, v7,  v7,  v12
    v_fma_f32       v13, v8,  v8,  v13
    v_fma_f32       v13, v9,  v9,  v13
    v_fma_f32       v13, v10, v10, v13
    v_fma_f32       v13, v11, v11, v13
.Lmgc_rms_n:
    s_or_b32        exec_lo, exec_lo, s16
    s_add_u32       s15, s15, 128
    s_cmp_lt_u32    s15, s6
    s_cbranch_scc1  .Lmgc_rms

    ; Zero-LDS DPP16 Wave32 sum for sum_h2 & sum_m2
    .irp rv, 12, 13
        v_add_f32_dpp   v\rv, v\rv, v\rv quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v\rv, v\rv, v\rv quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v\rv, v\rv, v\rv row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v\rv, v\rv, v\rv row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v14, v\rv, 0, 0
        v_add_f32       v\rv, v\rv, v14
    .endr
    v_cvt_f32_u32   v14, s6
    v_rcp_f32       v14, v14
    v_fma_f32       v12, v12, v14, s7
    v_rsq_f32       v12, v12                    ; inv_rms_h
    v_fma_f32       v13, v13, v14, s7
    v_rsq_f32       v13, v13                    ; inv_rms_m

    s_mov_b32       s15, 0
.Lmgc_out:
    v_add_nc_u32    v2, s15, v1
    v_cmp_lt_u32    vcc_lo, v2, s6
    s_and_saveexec_b32 s16, vcc_lo
    s_cbranch_execz .Lmgc_out_n
    v_lshlrev_b32   v3, 2, v2
    global_load_dwordx4 v[4:7],  v3, s[0:1]
    global_load_dwordx4 v[8:11], v3, s[2:3]
    s_waitcnt       vmcnt(0)
    .irp i, 0,1,2,3
        v_mul_f32   v[4+\i], v[4+\i], v12
        v_mul_f32   v[8+\i], v[8+\i], v13
    .endr
    global_store_dwordx4 v3, v[4:7],  s[4:5]
    global_store_dwordx4 v3, v[8:11], s[12:13]
.Lmgc_out_n:
    s_or_b32        exec_lo, exec_lo, s16
    s_add_u32       s15, s15, 128
    s_cmp_lt_u32    s15, s6
    s_cbranch_scc1  .Lmgc_out
    s_endpgm

; ---- Mode s8==3: Coalesced Vec4 Fused tanh Forget/Gain Gate (h = (1-tanh(f))*h + tanh(g)*msg) ----
;   s[0:1]=h[total] (in-place out), s[2:3]=msg[total], s[4:5]=fg[2, total] (f at +0, g at +total*4),
;   s6=total=M*D (mult of 4), s9=tgid_x (grid=((total+127)/128,1,1), block=(32,1,1))
.Lrmsm_mg_gate:
    s_lshl_b32      s10, s9, 7                  ; tgid_x * 128 elements
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 elements
    v_add_nc_u32    v1, s10, v1
    v_cmp_lt_u32    vcc_lo, v1, s6
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrmsm_exit

    s_mov_b32       s12, s6
    s_mov_b32       s13, 0
    s_lshl_b64      s[12:13], s[12:13], 2       ; total * 4 B
    s_add_u32       s12, s4, s12
    s_addc_u32      s13, s5, s13                ; g_ptr

    v_lshlrev_b32   v2, 2, v1                   ; byte offset
    global_load_dwordx4 v[4:7],   v2, s[0:1]    ; h
    global_load_dwordx4 v[8:11],  v2, s[2:3]    ; msg
    global_load_dwordx4 v[12:15], v2, s[4:5]    ; f
    global_load_dwordx4 v[16:19], v2, s[12:13]  ; g
    s_waitcnt       vmcnt(0)

    s_mov_b32       s14, 0x7FFFFFFF
    s_mov_b32       s15, 0x80000000
    s_mov_b32       s16, 0xC038AA3B             ; -2 * log2(e)
    .irp i, 0,1,2,3
        ; tf = exact NaN-free tanh(f[i])
        v_and_b32   v20, s14, v[12+\i]
        v_and_b32   v21, s15, v[12+\i]
        v_mul_f32   v20, s16, v20
        v_exp_f32   v20, v20
        v_sub_f32   v22, 1.0, v20
        v_add_f32   v20, 1.0, v20
        v_rcp_f32   v20, v20
        v_mul_f32   v22, v22, v20
        v_or_b32    v22, v22, v21               ; tf
        ; tg = exact NaN-free tanh(g[i])
        v_and_b32   v20, s14, v[16+\i]
        v_and_b32   v21, s15, v[16+\i]
        v_mul_f32   v20, s16, v20
        v_exp_f32   v20, v20
        v_sub_f32   v23, 1.0, v20
        v_add_f32   v20, 1.0, v20
        v_rcp_f32   v20, v20
        v_mul_f32   v23, v23, v20
        v_or_b32    v23, v23, v21               ; tg
        ; out = (1.0 - tf) * h + tg * msg
        v_sub_f32   v22, 1.0, v22
        v_mul_f32   v[4+\i], v22, v[4+\i]
        v_fma_f32   v[4+\i], v23, v[8+\i], v[4+\i]
    .endr
    global_store_dwordx4 v2, v[4:7], s[0:1]
    s_endpgm


; ============================================================================
; 7. moe_weighted_reduce8_m — Batched M-token Top-8 weighted reduce!
;    exp_outs: FP32[8, M, D], router_w: FP32[8] (shared or per-token), acc: FP32[M, D]
;    grid = ((D + 31) / 32, M, 1), block = (32, 1, 1), LDS = 0 B.
;
; User SGPRs (9):
;   s[0:1]=acc(f32[M,D]), s[2:3]=exp_outs(f32[8,M,D]), s[4:5]=router_w(f32[8]),
;   s6=D, s7=add_to_acc(0/1), s8=M_tokens
; System SGPRs (grid_y = M > 1): s9 = tgid_x, s10 = tgid_y (token m)
; ============================================================================
.globl moe_weighted_reduce8_m
.p2align 8
.type moe_weighted_reduce8_m,@function

moe_weighted_reduce8_m:
    s_lshl_b32      s11, s9, 5
    v_add_nc_u32    v1, s11, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lred8m_exit

    s_load_dwordx4  s[16:19], s[4:5], 0
    s_load_dwordx4  s[20:23], s[4:5], 16

    ; acc += m * D * 4 B; exp_outs += m * D * 4 B; expert stride = M * D * 4 B
    ; Guard M <= 1 (s8 <= 1): TGID_Y_EN may be 0 -> treat tgid_y (s10) as 0!
    s_cmp_le_u32    s8, 1
    s_cselect_b32   s13, 0, s10
    s_mul_i32       s13, s13, s6
    s_lshl_b32      s13, s13, 2
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s13
    s_addc_u32      s3, s3, 0

    s_mul_i32       s14, s8, s6
    s_lshl_b32      s14, s14, 2                 ; M * D * 4 B

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[2:3]
    v_add_nc_u32    v3, s14, v2
    global_load_dword v5, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v6, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v7, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v8, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v9, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v10, v3, s[2:3]
    v_add_nc_u32    v3, s14, v3
    global_load_dword v11, v3, s[2:3]

    v_mov_b32       v12, 0
    s_cmp_eq_u32    s7, 0
    s_cbranch_scc1  .Lred8m_wait
    global_load_dword v12, v2, s[0:1]

.Lred8m_wait:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_fma_f32       v12, s16, v4,  v12
    v_fma_f32       v12, s17, v5,  v12
    v_fma_f32       v12, s18, v6,  v12
    v_fma_f32       v12, s19, v7,  v12
    v_fma_f32       v12, s20, v8,  v12
    v_fma_f32       v12, s21, v9,  v12
    v_fma_f32       v12, s22, v10, v12
    v_fma_f32       v12, s23, v11, v12
    global_store_dword v2, v12, s[0:1]

.Lred8m_exit:
    s_endpgm


; ============================================================================
; 8. exl3_hadamard128_scale_top8_m
;    Batched 8-expert × M-token WHT128 + FP16 suh/svh scale!
;    Loads scale[128] ONCE, loops m = 0..M-1!
;    grid = (D / 128, 8, 1), block = (32, 1, 1), LDS = 0 B.
;
; User SGPRs (12):
;   s[0:1]=x(f32[M,D] or f32[8,M,D]), s[2:3]=scale_ptrs(u64[128] or u64[8]),
;   s[4:5]=y(f32[8,M,D]), s[6:7]=router_idx(u32[8] or 0),
;   s8=D, s9=pre_scale(1=suh,0=svh), s10=x_slot_stride(0 or M*D), s11=M_tokens
; System SGPRs (grid_y=8 > 1): s12 = tgid_x (0..D/128-1), s13 = tgid_y (slot 0..7)
; ============================================================================
.macro SPEC_WHT_SWZ val, tmp, lane, bit_idx, swz_imm, t_a, t_b
    v_lshlrev_b32   \t_a, (31 - \bit_idx), \lane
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

.macro SPEC_WHT_HALF val, tmp, lane, s_p0, s_p1, t_a, t_b
    v_permlanex16_b32 \tmp, \val, \s_p0, \s_p1
    v_lshlrev_b32   \t_a, 27, \lane
    v_and_b32       \t_a, 0x80000000, \t_a
    v_xor_b32       \val, \val, \t_a
    v_add_f32       \val, \val, \tmp
.endm

.globl exl3_hadamard128_scale_top8_m
.p2align 8
.type exl3_hadamard128_scale_top8_m,@function

exl3_hadamard128_scale_top8_m:
    s_lshr_b32      s14, s8, 7
    s_cmp_lt_u32    s12, s14
    s_cbranch_scc0  .Lwht8m_exit

    s_or_b32        s14, s6, s7
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Lwht8m_direct
    s_lshl_b32      s14, s13, 2
    s_load_dword    s14, s[6:7], s14
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lwht8m_lsc
.Lwht8m_direct:
    s_mov_b32       s14, s13
.Lwht8m_lsc:
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[2:3], s[2:3], s14
    s_waitcnt       lgkmcnt(0)

    ; Advance x by slot * x_slot_stride * 4 B; y by slot * M * D * 4 B
    s_mul_i32       s14, s13, s10
    s_lshl_b32      s14, s14, 2
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0

    s_mul_i32       s14, s13, s11
    s_mul_i32       s14, s14, s8
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    ; Block offsets
    s_lshl_b32      s14, s12, 9
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s14, s12, 8
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, 0

    ; Load scale[128] ONCE into v[8:11]
    v_lshlrev_b32   v13, 1, v0
    v_add_nc_u32    v14, 64,  v13
    v_add_nc_u32    v15, 128, v13
    v_add_nc_u32    v16, 192, v13
    global_load_ushort v8,  v13, s[2:3]
    global_load_ushort v9,  v14, s[2:3]
    global_load_ushort v10, v15, s[2:3]
    global_load_ushort v11, v16, s[2:3]
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v8,  v8
    v_cvt_f32_f16   v9,  v9
    v_cvt_f32_f16   v10, v10
    v_cvt_f32_f16   v11, v11

    v_lshlrev_b32   v1, 2, v0
    v_add_nc_u32    v2, 128, v1
    v_add_nc_u32    v3, 256, v1
    v_add_nc_u32    v12, 384, v1

    s_mov_b32       s15, 0x76543210
    s_mov_b32       s16, 0xFEDCBA98
    s_mov_b32       s17, 0x3DB504F3
    s_lshl_b32      s18, s8, 2                  ; D * 4 B (token stride)
    s_mov_b32       s19, 0                      ; m = 0..M-1

.Lwht8m_mloop:
    global_load_dword v4, v1,  s[0:1]
    global_load_dword v5, v2,  s[0:1]
    global_load_dword v6, v3,  s[0:1]
    global_load_dword v7, v12, s[0:1]
    s_waitcnt       vmcnt(0)

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lwht8m_tr
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11
.Lwht8m_tr:
    .irp r, 4,5,6,7
        SPEC_WHT_SWZ  v\r, v17, v0, 0, 0x041F, v18, v19
        SPEC_WHT_SWZ  v\r, v17, v0, 1, 0x081F, v18, v19
        SPEC_WHT_SWZ  v\r, v17, v0, 2, 0x101F, v18, v19
        SPEC_WHT_SWZ  v\r, v17, v0, 3, 0x201F, v18, v19
        SPEC_WHT_HALF v\r, v17, v0, s15, s16, v18, v19
    .endr
    v_add_f32       v18, v4, v5
    v_sub_f32       v19, v4, v5
    v_mov_b32       v4,  v18
    v_mov_b32       v5,  v19
    v_add_f32       v18, v6, v7
    v_sub_f32       v19, v6, v7
    v_mov_b32       v6,  v18
    v_mov_b32       v7,  v19
    v_add_f32       v18, v4, v6
    v_sub_f32       v19, v4, v6
    v_mov_b32       v4,  v18
    v_mov_b32       v6,  v19
    v_add_f32       v18, v5, v7
    v_sub_f32       v19, v5, v7
    v_mov_b32       v5,  v18
    v_mov_b32       v7,  v19

    v_mul_f32       v4, s17, v4
    v_mul_f32       v5, s17, v5
    v_mul_f32       v6, s17, v6
    v_mul_f32       v7, s17, v7

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc0  .Lwht8m_st
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11
.Lwht8m_st:
    global_store_dword v1,  v4, s[4:5]
    global_store_dword v2,  v5, s[4:5]
    global_store_dword v3,  v6, s[4:5]
    global_store_dword v12, v7, s[4:5]

    s_add_u32       s0, s0, s18
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s18
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s11
    s_cbranch_scc1  .Lwht8m_mloop

.Lwht8m_exit:
    s_endpgm


; ============================================================================
; 9. flash_attn_swa_gqa_3q_splitk_m
;    GQA-3 Shared-KV Split-K Flash-Attention for M=1..8 draft tokens!
;    - grid = (8, S_splits, 1) (1 WG per KV head × S_splits=8 -> 64 WGs!),
;      block = (256, 1, 1), vgprs = 64, sgprs = 80, lds_bytes = 7168.
;    - Processes 4 tokens × 3 GQA Q heads = 12 Q heads per pass in registers
;      (v[16:63] = O[0..11], s[32:55] = m/l[0..11], s[56:67] = pv[0..11])!
;      -> 1 pass for M<=4, 2 passes for M=5..8 (3x fewer KV reads than 24-WG!).
;    - Exact FP32 fast paths:
;      * Pre-scales Q & sink_bias by log2(e) once (0 log2(e) muls in loop)
;      * Batched SPEC_WAVE32_SUM3 (3x fewer LDS swizzle waits)
;      * Exact sc <= m_old fast path (1 v_exp_f32 + 0 O-rescales on 99.8% tokens)
;      * Next-KV global load prefetched in parallel with 48 V-accum FMAs!
;    - Outputs partial_out[M, 24, S, 128] & partial_ml[M, 24, S, 2] directly
;      consumed by flash_attn_merge_splitk_m!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa_splitk_m!
; System SGPRs (grid_y = S_splits > 1):
;   s16 = tgid_x (kv_head 0..7), s17 = tgid_y (split 0..S_splits-1)
; ============================================================================
.macro SPEC_WAVE32_SUM3 a, b, c, t0, t1, t2
    .irp xm, 1,2,4,8
        v_add_f32_dpp \a, \a, \a row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \b, \b, \b row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \c, \c, \c row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 \t0, \a, 0, 0
    v_permlanex16_b32 \t1, \b, 0, 0
    v_permlanex16_b32 \t2, \c, 0, 0
    v_add_f32         \a, \a, \t0
    v_add_f32         \b, \b, \t1
    v_add_f32         \c, \c, \t2
.endm

.macro SPEC_SOFTMAX_FAST g, d, v_sc
    v_cmp_gt_f32    vcc_lo, \v_sc, s[32+2*(\g+\d)]
    s_cbranch_vccz  .L3qm_sf_\g\()_\d
    ; Slow path (~0.2%): sc > m_old -> m_new = sc, p = 1.0, alpha = exp2(m_old - sc)
    v_sub_f32       v9, s[32+2*(\g+\d)], \v_sc
    v_exp_f32       v9, v9
    v_fma_f32       v11, s[33+2*(\g+\d)], v9, 1.0
    v_readfirstlane_b32 s[32+2*(\g+\d)], \v_sc
    v_readfirstlane_b32 s[33+2*(\g+\d)], v11
    v_mul_f32       v[16+4*(\g+\d)], v[16+4*(\g+\d)], v9
    v_mul_f32       v[17+4*(\g+\d)], v[17+4*(\g+\d)], v9
    v_mul_f32       v[18+4*(\g+\d)], v[18+4*(\g+\d)], v9
    v_mul_f32       v[19+4*(\g+\d)], v[19+4*(\g+\d)], v9
    s_mov_b32       s[56+\g+\d], s23
    s_branch        .L3qm_sd_\g\()_\d
.L3qm_sf_\g\()_\d:
    ; Fast path (~99.8%): sc <= m_old -> alpha = 1.0, p = exp2(sc - m_old)
    v_sub_f32       v10, \v_sc, s[32+2*(\g+\d)]
    v_exp_f32       v10, v10
    v_add_f32       v11, s[33+2*(\g+\d)], v10
    v_readfirstlane_b32 s[33+2*(\g+\d)], v11
    v_mul_f32       v10, s23, v10
    v_readfirstlane_b32 s[56+\g+\d], v10
.L3qm_sd_\g\()_\d:
.endm

.globl flash_attn_swa_gqa_3q_splitk_m
.p2align 8
.type flash_attn_swa_gqa_3q_splitk_m,@function

flash_attn_swa_gqa_3q_splitk_m:
    v_and_b32       v3, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v14, 5, v0
    v_readfirstlane_b32 s27, v14                ; wave_id (0..7)
    v_lshlrev_b32   v1, 4, v3                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v3                   ; lane * 4 B

    ; Unpack M_tokens (s68), S_splits (s69), max_seq (s70) from s15
    s_lshr_b32      s68, s15, 28                ; M_tokens (1..8)
    s_bfe_u32       s69, s15, (8 << 16) | 20    ; S_splits (bits 27:20)
    s_and_b32       s70, s15, 0x000FFFFF        ; max_seq
    s_lshl_b32      s71, s69, 3                 ; token stride = S_splits * 8
    s_mul_i32       s72, s16, 3                 ; q_base_head = kv_head * 3

    ; Pre-scale sink_bias (s14) by log2(e) -> base-2 log units!
    s_mov_b32       s26, 0x3FB8AA3B             ; log2(e)
    v_mul_f32       v14, s14, s26
    v_readfirstlane_b32 s14, v14

    ; Wave 0 builds 1 KB FP8->FP32 LUT in LDS[0..1023] AND 512 B FP8->FP16 LUT in LDS[1024..1535] ONCE
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .L3qm_lut_wait
    s_mov_b32       s28, 0
.L3qm_lut_loop:
    v_add_nc_u32    v14, s28, v3
    SPEC_DECODE_FP8 v15, v14, v8, v9
    v_lshlrev_b32   v8, 2, v14
    ds_write_b32    v8, v15
    v_cvt_f16_f32   v9, v15
    v_lshlrev_b32   v8, 1, v14
    ds_write_b16    v8, v9 offset:1024
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .L3qm_lut_loop
    s_waitcnt       lgkmcnt(0)
.L3qm_lut_wait:
    s_barrier

    ; start_pos (s18)
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .L3qm_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .L3qm_full
    s_sub_u32       s18, s12, s13
.L3qm_full:

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s20, s16, s70
    s_mul_hi_u32    s21, s16, s70
    s_lshl_b64      s[22:23], s[20:21], 7
    s_add_u32       s2, s2, s22
    s_addc_u32      s3, s3, s23
    s_add_u32       s4, s4, s22
    s_addc_u32      s5, s5, s23
    s_lshl_b64      s[22:23], s[20:21], 3
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, s23

    s_mov_b32       s73, 0                      ; m_base = 0, 4

.L3qm_pass_loop:
    ; n_tok = min(4, M_tokens - m_base) (s74), active_h = n_tok * 3 (s75)
    s_sub_u32       s74, s68, s73
    s_min_u32       s74, s74, 4
    s_mul_i32       s75, s74, 3                 ; active Q heads in this pass (3, 6, 9, or 12)

    ; Wave 0 loads up to 12 Q heads as packed FP16 into LDS[2048 + h*256 + lane*8]
    ; Pre-multiplied by (1/sqrt(128)) * log2(e) -> scores directly in base-2 log units!
    v_lshlrev_b32   v1, 4, v3                   ; lane * 16 B for global Q load
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .L3qm_q_wait
    v_mul_f32       v14, 0x3DB504F3, s26        ; (1/sqrt(128)) * log2(e)
    v_readfirstlane_b32 s29, v14
    s_mov_b32       s28, 0                      ; h = 0..active_h-1
.L3qm_q_load:
    s_mul_hi_u32    s30, s28, 0x55555556        ; m_loc (0..3)
    s_mul_i32       s31, s30, 3
    s_sub_u32       s31, s28, s31               ; q_loc (0..2)
    s_add_u32       s30, s30, s73               ; m_abs = m_base + m_loc
    s_mul_i32       s30, s30, 24
    s_add_u32       s30, s30, s72
    s_add_u32       s30, s30, s31               ; flat_q = m_abs * 24 + q_base + q_loc
    s_lshl_b32      s30, s30, 9                 ; * 512 B
    s_add_u32       s20, s0, s30
    s_addc_u32      s21, s1, 0
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_waitcnt       vmcnt(0)
    v_mul_f32       v4, s29, v4
    v_mul_f32       v5, s29, v5
    v_mul_f32       v6, s29, v6
    v_mul_f32       v7, s29, v7
    v_cvt_f16_f32   v4, v4
    v_cvt_f16_f32   v5, v5
    v_cvt_f16_f32   v6, v6
    v_cvt_f16_f32   v7, v7
    v_pack_b32_f16  v4, v4, v5
    v_pack_b32_f16  v5, v6, v7
    s_lshl_b32      s30, s28, 8                 ; h * 256 B
    v_lshlrev_b32   v14, 3, v3                  ; lane * 8 B
    v_add_nc_u32    v14, s30, v14
    ds_write_b64    v14, v[4:5] offset:2048
    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, s75
    s_cbranch_scc1  .L3qm_q_load
    s_waitcnt       lgkmcnt(0)
.L3qm_q_wait:
    s_barrier
    v_lshlrev_b32   v1, 3, v3                   ; lane * 8 B for ds_read_b64 in loop!

    ; Initialize (m[0..11], l[0..11]) in s[32:55] and O[0..11] in v[16:63]
    s_or_b32        s29, s17, s27
    s_cmp_eq_u32    s29, 0
    s_cselect_b32   s32, s14, 0xF1000000
    s_cselect_b32   s33, 0x3F800000, 0
    .irp h, 1,2,3,4,5,6,7,8,9,10,11
        s_mov_b32   s[32+2*\h], s32
        s_mov_b32   s[33+2*\h], s33
    .endr
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
        v_mov_b32   v\r, 0
    .endr

    ; t = start_pos + split * 8 + wave_id, stride = S_splits * 8 (s71)
    s_lshl_b32      s28, s17, 3
    s_add_u32       s28, s28, s27
    s_add_u32       s28, s28, s18
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3qm_merge

    ; Prefetch first KV token (t = s28) before entering loop
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v14, s29, v2
    global_load_dword v12, v14, s[2:3]
    global_load_dword v13, v14, s[4:5]
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

.L3qm_seq_loop:
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode 4 K bytes ONCE via 512 B FP8->FP16 LUT (LDS[1024..1535]) into packed v[4:5]!
    v_and_b32       v8,  0xFF, v12
    v_lshlrev_b32   v8,  1, v8
    ds_read_u16     v4,  v8  offset:1024
    v_bfe_u32       v9,  v12, 8, 8
    v_lshlrev_b32   v9,  1, v9
    ds_read_u16     v5,  v9  offset:1024
    v_bfe_u32       v10, v12, 16, 8
    v_lshlrev_b32   v10, 1, v10
    ds_read_u16     v6,  v10 offset:1024
    v_bfe_u32       v11, v12, 24, 8
    v_lshlrev_b32   v11, 1, v11
    ds_read_u16     v7,  v11 offset:1024
    s_waitcnt       lgkmcnt(0)
    v_pack_b32_f16  v4,  v4, v5
    v_pack_b32_f16  v5,  v6, v7

    ; Phase A: Process 3 GQA Q heads per group (g = 0, 3, 6, 9):
    ;   3x parallel ds_read_b64 (1 wait!) -> 6x v_dot2_f32_f16 -> SUM3 -> interleaved fast-softmax!
    ;   Causal mask: t <= (seq_len - M) + m_abs  <=>  t + M <= seq_len + m_base + (g / 3)
    .irp g, 0,3,6,9
        s_cmp_lt_u32    \g, s75
        s_cbranch_scc0  .L3qm_v_phase
        s_add_u32       s29, s28, s68
        s_add_u32       s30, s12, s73
        .if \g > 0
            s_add_u32   s30, s30, (\g / 3)
        .endif
        s_cmp_le_u32    s29, s30
        s_cbranch_scc1  .L3qm_g_ok_\g
        s_mov_b32       s[56+\g+0], 0
        s_mov_b32       s[56+\g+1], 0
        s_mov_b32       s[56+\g+2], 0
        s_branch        .L3qm_gd_\g
.L3qm_g_ok_\g:

        v_add_nc_u32    v12, (2048 + (\g+0) * 256), v1
        v_add_nc_u32    v14, (2048 + (\g+1) * 256), v1
        v_add_nc_u32    v15, (2048 + (\g+2) * 256), v1
        ds_read_b64     v[6:7],   v12
        ds_read_b64     v[8:9],   v14
        ds_read_b64     v[10:11], v15
        s_waitcnt       lgkmcnt(0)

        v_dot2_f32_f16  v12, v6,  v4, 0
        v_dot2_f32_f16  v14, v8,  v4, 0
        v_dot2_f32_f16  v15, v10, v4, 0
        v_dot2_f32_f16  v12, v7,  v5, v12
        v_dot2_f32_f16  v14, v9,  v5, v14
        v_dot2_f32_f16  v15, v11, v5, v15

        ; Batched Wave32 reduction for all 3 scores (4 waits instead of 12!)
        SPEC_WAVE32_SUM3 v12, v14, v15, v8, v9, v10
        v_mul_f32       v12, s22, v12
        v_mul_f32       v14, s22, v14
        v_mul_f32       v15, s22, v15

        ; Ultra-fast interleaved 3-head path when all 3 sc <= m_old (99.4% of tokens!)
        v_cmp_gt_f32    vcc_lo, v12, s[32+2*(\g+0)]
        s_cbranch_vccnz .L3qm_slow_\g
        v_cmp_gt_f32    vcc_lo, v14, s[32+2*(\g+1)]
        s_cbranch_vccnz .L3qm_slow_\g
        v_cmp_gt_f32    vcc_lo, v15, s[32+2*(\g+2)]
        s_cbranch_vccnz .L3qm_slow_\g

        v_sub_f32       v12, v12, s[32+2*(\g+0)]
        v_sub_f32       v14, v14, s[32+2*(\g+1)]
        v_sub_f32       v15, v15, s[32+2*(\g+2)]
        v_exp_f32       v12, v12
        v_exp_f32       v14, v14
        v_exp_f32       v15, v15
        v_add_f32       v8,  s[33+2*(\g+0)], v12
        v_add_f32       v9,  s[33+2*(\g+1)], v14
        v_add_f32       v10, s[33+2*(\g+2)], v15
        v_mul_f32       v12, s23, v12
        v_mul_f32       v14, s23, v14
        v_mul_f32       v15, s23, v15
        v_readfirstlane_b32 s[33+2*(\g+0)], v8
        v_readfirstlane_b32 s[33+2*(\g+1)], v9
        v_readfirstlane_b32 s[33+2*(\g+2)], v10
        v_readfirstlane_b32 s[56+\g+0], v12
        v_readfirstlane_b32 s[56+\g+1], v14
        v_readfirstlane_b32 s[56+\g+2], v15
        s_branch        .L3qm_gd_\g
.L3qm_slow_\g:
        SPEC_SOFTMAX_FAST \g, 0, v12
        SPEC_SOFTMAX_FAST \g, 1, v14
        SPEC_SOFTMAX_FAST \g, 2, v15
.L3qm_gd_\g:
    .endr

.L3qm_v_phase:
    ; Phase B: Decode 4 V bytes ONCE via 1 KB LDS[0..1023] FP32 LUT into v[4:7]
    v_and_b32       v8,  0xFF, v13
    v_lshlrev_b32   v8,  2, v8
    ds_read_b32     v4,  v8
    v_bfe_u32       v9,  v13, 8, 8
    v_lshlrev_b32   v9,  2, v9
    ds_read_b32     v5,  v9
    v_bfe_u32       v10, v13, 16, 8
    v_lshlrev_b32   v10, 2, v10
    ds_read_b32     v6,  v10
    v_bfe_u32       v11, v13, 24, 8
    v_lshlrev_b32   v11, 2, v11
    ds_read_b32     v7,  v11
    s_waitcnt       lgkmcnt(0)

    ; Prefetch NEXT KV token (v12, v13, s[22:23] are all dead!) in parallel with 48 V-accum FMAs!
    s_add_u32       s28, s28, s71
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3qm_v_accum
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v14, s29, v2
    global_load_dword v12, v14, s[2:3]
    global_load_dword v13, v14, s[4:5]
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

.L3qm_v_accum:
    ; Accumulate pv[h] * V_dec into all active_h O accumulators (check once per 3-head group!)
    s_setprio       PRIO_COMPUTE
    .irp g, 0,3,6,9
        s_cmp_lt_u32    \g, s75
        s_cbranch_scc0  .L3qm_next_t
        .irp d, 0,1,2
            v_fma_f32   v[16+4*(\g+\d)], s[56+\g+\d], v4, v[16+4*(\g+\d)]
            v_fma_f32   v[17+4*(\g+\d)], s[56+\g+\d], v5, v[17+4*(\g+\d)]
            v_fma_f32   v[18+4*(\g+\d)], s[56+\g+\d], v6, v[18+4*(\g+\d)]
            v_fma_f32   v[19+4*(\g+\d)], s[56+\g+\d], v7, v[19+4*(\g+\d)]
        .endr
    .endr

.L3qm_next_t:
    s_setprio       0
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .L3qm_seq_loop

.L3qm_merge:
    ; Reuse LDS[1536..5695] (preserving BOTH LUTs in LDS[0..1535] for Pass 1!)
    v_lshlrev_b32   v1, 4, v3                   ; restore lane * 16 B
    s_barrier
    .irp h, 0,1,2,3,4,5,6,7,8,9,10,11
        s_cmp_lt_u32    \h, s75
        s_cbranch_scc0  .L3qm_next_pass

        s_lshl_b32      s29, s27, 9
        v_add_nc_u32    v14, s29, v1
        ds_write_b128   v14, v[16+4*\h:19+4*\h] offset:1536

        v_cmp_eq_u32    vcc_lo, 0, v3
        s_and_saveexec_b32 s30, vcc_lo
        s_lshl_b32      s31, s27, 2
        v_mov_b32       v8, s31
        v_mov_b32       v9, s[32+2*\h]
        v_mov_b32       v10, s[33+2*\h]
        ds_write_b32    v8, v9  offset:5632
        ds_write_b32    v8, v10 offset:5664
        s_or_b32        exec_lo, exec_lo, s30

        s_waitcnt       lgkmcnt(0)
        s_barrier

        s_cmp_eq_u32    s27, 0
        s_cbranch_scc0  .L3qm_hb_\h

        v_mov_b32       v14, 0xF1000000
        s_mov_b32       s28, 0
.L3qm_ml_\h:
        s_lshl_b32      s29, s28, 2
        v_mov_b32       v8, s29
        ds_read_b32     v9, v8 offset:5632
        s_waitcnt       lgkmcnt(0)
        v_max_f32       v14, v14, v9
        s_add_u32       s28, s28, 1
        s_cmp_lt_u32    s28, 8
        s_cbranch_scc1  .L3qm_ml_\h
        v_readfirstlane_b32 s31, v14            ; m_split (base-2 log units)

        v_mov_b32       v14, 0                  ; l_split
        v_mov_b32       v4, 0
        v_mov_b32       v5, 0
        v_mov_b32       v6, 0
        v_mov_b32       v7, 0
        s_mov_b32       s28, 0
.L3qm_mg_\h:
        s_lshl_b32      s30, s28, 9
        v_add_nc_u32    v15, s30, v1
        ds_read_b128    v[8:11], v15 offset:1536
        s_lshl_b32      s29, s28, 2
        v_mov_b32       v15, s29
        ds_read_b32     v12, v15 offset:5632    ; m_w (base-2)
        ds_read_b32     v13, v15 offset:5664    ; l_w
        s_waitcnt       lgkmcnt(0)

        v_sub_f32       v12, v12, s31
        v_exp_f32       v12, v12                ; alpha_w = exp2(m_w - m_split)
        v_fma_f32       v14, v13, v12, v14      ; l_split
        v_fma_f32       v4,  v8,  v12, v4
        v_fma_f32       v5,  v9,  v12, v5
        v_fma_f32       v6,  v10, v12, v6
        v_fma_f32       v7,  v11, v12, v7

        s_add_u32       s28, s28, 1
        s_cmp_lt_u32    s28, 8
        s_cbranch_scc1  .L3qm_mg_\h

        ; Store partial_out[((m_abs * 24 + q_base + q_loc) * S_splits) + split]
        s_add_u32       s29, s73, (\h / 3)      ; m_abs
        s_mul_i32       s29, s29, 24
        s_add_u32       s29, s29, s72
        s_add_u32       s29, s29, (\h % 3)      ; flat_q
        s_mul_i32       s29, s29, s69           ; flat_q * S_splits
        s_add_u32       s29, s29, s17           ; slot
        s_lshl_b32      s30, s29, 9             ; slot * 512 B
        s_add_u32       s20, s8, s30
        s_addc_u32      s21, s9, 0
        global_store_dwordx4 v1, v[4:7], s[20:21]

        v_cmp_eq_u32    vcc_lo, 0, v3
        s_and_saveexec_b32 s30, vcc_lo
        s_lshl_b32      s29, s29, 3             ; slot * 8 B
        s_add_u32       s20, s10, s29
        s_addc_u32      s21, s11, 0
        v_mov_b32       v8, 0
        v_mul_f32       v9, 0x3F317218, s31     ; m_split * ln(2) -> natural log!
        v_mov_b32       v10, v14                ; l_split
        global_store_dwordx2 v8, v[9:10], s[20:21]
        s_or_b32        exec_lo, exec_lo, s30
.L3qm_hb_\h:
        s_barrier
    .endr

.L3qm_next_pass:
    s_add_u32       s73, s73, 4
    s_cmp_lt_u32    s73, s68
    s_cbranch_scc1  .L3qm_pass_loop

    s_endpgm


; ============================================================================
; 10. moe_group_route_m
;     Wave32-Parallel Zero-Sync GPU-side expert deduplicator for M=1..16 MoE!
;     Reads router_idx[M * 8] (eids in 0..127, -1 sentinel skipped) and emits
;     compacted groups in group_meta[M * 8, 16] (64 bytes/group, max 8/group):
;       group_meta[u*16 + 0]     = eid (0..127)
;       group_meta[u*16 + 1]     = count (0..8; 0 = unused group -> early exit)
;       group_meta[u*16 + 4..11] = tok_slot[0..count-1] (each = m*8 + slot)
;
;     P2 Upgrade: Replaces Lane-0 serial loop (~500 serial mem/LDS roundtrips)
;     with 32-lane parallel VMEM load + ds_add_rtn_u32 count/rank + DPP16
;     inclusive prefix sum + parallel header/slot scatter in 1024 B LDS!
;
; User SGPRs (5):
;   s[0:1] = router_idx_va (uint32_t[M * 8])
;   s[2:3] = group_meta_va (uint32_t[M * 8, 16], 64 B/group, <= 8 KB for M<=16)
;   s4     = M             (1..16; bit 30 = emit PKT3_COND_EXEC flag @ +0x24080)
; System SGPR: s5 = tgid_x (unused)
; Launch: vgprs=32, sgprs=32, user_sgprs=5, lds_bytes=1024,
;         grid=(1, 1, 1), block=(32, 1, 1)
; ============================================================================
.macro MGR_COUNT_PASS p
    .if \p > 0
        s_cmp_gt_u32    s6, (\p * 32)
        s_cbranch_scc0  .Lmgr_cnt_done
    .endif
    v_cmp_ne_u32    vcc_lo, -1, v[16+\p]
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz .Lmgr_cnt_next_\p
    v_and_b32       v[16+\p], 127, v[16+\p]
    v_lshlrev_b32   v[16+\p], 2, v[16+\p]       ; eid * 4 B (0..508)
    ds_add_rtn_u32  v[20+\p], v[16+\p], v3 offset:0 ; rank = eid_cnt[eid]++
.Lmgr_cnt_next_\p:
    s_or_b32        exec_lo, exec_lo, s10
.endm

.macro MGR_SCATTER_PASS p
    .if \p > 0
        s_cmp_gt_u32    s6, (\p * 32)
        s_cbranch_scc0  .Lmgr_sc_done
    .endif
    v_cmp_ne_u32    vcc_lo, -1, v[16+\p]
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz .Lmgr_sc_next_\p
    ds_read_b32     v4, v[16+\p] offset:512     ; grp_base[eid]
    s_waitcnt       lgkmcnt(0)
    v_lshrrev_b32   v5, 3, v[20+\p]             ; rank >> 3
    v_add_nc_u32    v4, v4, v5                  ; u = grp_base + (rank >> 3)
    v_and_b32       v5, 7, v[20+\p]             ; slot = rank & 7
    v_lshlrev_b32   v4, 6, v4                   ; u * 64 B
    v_lshl_add_u32  v4, v5, 2, v4               ; u * 64 + slot * 4
    .if \p == 0
        v_mov_b32   v6, v0                      ; ts = lane
    .else
        v_add_nc_u32 v6, (\p * 32), v0          ; ts = p*32 + lane
    .endif
    global_store_dword v4, v6, s[2:3] offset:16
.Lmgr_sc_next_\p:
    s_or_b32        exec_lo, exec_lo, s10
.endm

.globl moe_group_route_m
.p2align 8
.type moe_group_route_m,@function

moe_group_route_m:
    s_and_b32       s20, s4, 0x40000000         ; Wave-3: emit PKT3_COND_EXEC flag @ +0x24080 if bit 30 set
    s_and_b32       s4,  s4, 0x3FFFFFFF
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lmgr_exit
    s_lshl_b32      s6, s4, 3                   ; total = M * 8 (<= 128)

    ; Phase 1: All 32 lanes zero LDS[0..511] (eid_cnt[128]) & batch-load router_idx[0..total-1]
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (0..124)
    v_mov_b32       v2, 0
    v_mov_b32       v3, 1
    ds_write_b32    v1, v2 offset:0
    ds_write_b32    v1, v2 offset:128
    ds_write_b32    v1, v2 offset:256
    ds_write_b32    v1, v2 offset:384

    v_mov_b32       v16, -1
    v_mov_b32       v17, -1
    v_mov_b32       v18, -1
    v_mov_b32       v19, -1

    v_cmp_lt_u32    vcc_lo, v0, s6
    s_and_saveexec_b32 s10, vcc_lo
    global_load_dword v16, v1, s[0:1] offset:0
    s_or_b32        exec_lo, exec_lo, s10

    s_cmp_gt_u32    s6, 32
    s_cbranch_scc0  .Lmgr_ld_done
    v_add_nc_u32    v4, 32, v0
    v_cmp_lt_u32    vcc_lo, v4, s6
    s_and_saveexec_b32 s10, vcc_lo
    global_load_dword v17, v1, s[0:1] offset:128
    s_or_b32        exec_lo, exec_lo, s10

    s_cmp_gt_u32    s6, 64
    s_cbranch_scc0  .Lmgr_ld_done
    v_add_nc_u32    v4, 64, v0
    v_cmp_lt_u32    vcc_lo, v4, s6
    s_and_saveexec_b32 s10, vcc_lo
    global_load_dword v18, v1, s[0:1] offset:256
    s_or_b32        exec_lo, exec_lo, s10

    s_cmp_gt_u32    s6, 96
    s_cbranch_scc0  .Lmgr_ld_done
    v_add_nc_u32    v4, 96, v0
    v_cmp_lt_u32    vcc_lo, v4, s6
    s_and_saveexec_b32 s10, vcc_lo
    global_load_dword v19, v1, s[0:1] offset:384
    s_or_b32        exec_lo, exec_lo, s10

.Lmgr_ld_done:
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Phase 2: Parallel atomic count & rank per expert (v[16:19]=eid*4 or -1, v[20:23]=rank)
    MGR_COUNT_PASS  0
    MGR_COUNT_PASS  1
    MGR_COUNT_PASS  2
    MGR_COUNT_PASS  3
.Lmgr_cnt_done:
    s_waitcnt       lgkmcnt(0)

    ; Phase 3: Parallel DPP16 prefix sum over eid=0..127 -> grp_base[eid] in LDS[512..1023]
    ;          and parallel global_store_dwordx2 of group headers (eid, count)
    s_mov_b32       s7, 0                       ; num_groups = 0
    s_mov_b32       s12, 0                      ; chunk_base = 0, 32, 64, 96
.Lmgr_scan:
    v_add_nc_u32    v4, s12, v0                 ; eid
    v_lshlrev_b32   v5, 2, v4                   ; eid * 4 B
    ds_read_b32     v6, v5 offset:0             ; cnt = eid_cnt[eid]
    s_waitcnt       lgkmcnt(0)

    v_add_nc_u32    v7, 7, v6
    v_lshrrev_b32   v7, 3, v7                   ; ng = (cnt + 7) >> 3 (0 if cnt==0)

    ; DPP16 inclusive prefix sum of ng across 32 lanes
    v_mov_b32       v8, v7
    v_add_nc_u32_dpp v8, v8, v8 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v8, v8, v8 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v8, v8, v8 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v8, v8, v8 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_readlane_b32  s13, v8, 15
    v_cmp_ge_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v8, s13, v8
    s_or_b32        exec_lo, exec_lo, s10

    v_sub_nc_u32    v9, v8, v7                  ; exclusive local offset
    v_add_nc_u32    v9, s7, v9                  ; grp_base[eid]
    ds_write_b32    v5, v9 offset:512           ; LDS[512..1023]

    v_readlane_b32  s14, v8, 31
    s_add_u32       s7, s7, s14                 ; num_groups += chunk_total

    ; Emit group headers (eid, min(8, cnt - g*8)) for g = 0..ng-1
    v_mov_b32       v10, 0
.Lmgr_hdr_loop:
    v_cmp_lt_u32    vcc_lo, v10, v7
    s_cbranch_vccz  .Lmgr_hdr_done
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v11, v9, v10                ; u = grp_base + g
    v_lshlrev_b32   v12, 3, v10                 ; g * 8
    v_sub_nc_u32    v12, v6, v12                ; rem = cnt - g * 8
    v_min_u32       v13, 8, v12                 ; count = min(8, rem)
    v_mov_b32       v12, v4                     ; eid
    v_lshlrev_b32   v11, 6, v11                 ; u * 64 B
    global_store_dwordx2 v11, v[12:13], s[2:3]  ; [0]=eid, [1]=count
    s_or_b32        exec_lo, exec_lo, s10
    v_add_nc_u32    v10, 1, v10
    s_branch        .Lmgr_hdr_loop
.Lmgr_hdr_done:
    s_add_u32       s12, s12, 32
    s_cmp_lt_u32    s12, 128
    s_cbranch_scc1  .Lmgr_scan
    s_waitcnt       lgkmcnt(0)

    ; Phase 4: Parallel scatter of tok_slot from VGPR-cached (eid*4, rank)
    MGR_SCATTER_PASS 0
    MGR_SCATTER_PASS 1
    MGR_SCATTER_PASS 2
    MGR_SCATTER_PASS 3
.Lmgr_sc_done:

    ; Phase 5: Optional PKT3_COND_EXEC flag @ +0x24080 + parallel unused-group zeroing
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc1  .Lmgr_no_cond
    s_lshl_b32      s15, s4, 2                  ; half = M * 4
    s_cmp_gt_u32    s7, s15                     ; num_groups > M * 4 ?
    s_cselect_b32   s15, 1, 0
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v4, 0x24080                 ; 64B-aligned cond[2] offset = 147,584 B
    v_mov_b32       v5, s15
    global_store_dword v4, v5, s[2:3]
    s_or_b32        exec_lo, exec_lo, s18
.Lmgr_no_cond:
    v_mov_b32       v3, 0
.Lmgr_zloop:
    s_cmp_lt_u32    s7, s6
    s_cbranch_scc0  .Lmgr_exit
    v_add_nc_u32    v4, s7, v0                  ; u = base + lane
    v_cmp_lt_u32    vcc_lo, v4, s6
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v5, 6, v4                   ; u * 64
    global_store_dword v5, v3, s[2:3] offset:4  ; count = 0
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s7, s7, 32
    s_branch        .Lmgr_zloop

.Lmgr_exit:
    s_endpgm


; Helper macros for exl3_trellis_gemm_grouped_m / grouped16_m
.macro GRP_DOT1_TOKENS abase, xbase, w_pk
    v_dot2_f32_f16  v[\abase+0], \w_pk, v[\xbase+0], v[\abase+0]
.endm

.macro GRP_DOT2_TOKENS abase, xbase, w_pk
    v_dot2_f32_f16  v[\abase+0], \w_pk, v[\xbase+0], v[\abase+0]
    v_dot2_f32_f16  v[\abase+1], \w_pk, v[\xbase+1], v[\abase+1]
.endm

.macro GRP_DOT4_TOKENS abase, xbase, w_pk
    v_dot2_f32_f16  v[\abase+0], \w_pk, v[\xbase+0], v[\abase+0]
    v_dot2_f32_f16  v[\abase+1], \w_pk, v[\xbase+1], v[\abase+1]
    v_dot2_f32_f16  v[\abase+2], \w_pk, v[\xbase+2], v[\abase+2]
    v_dot2_f32_f16  v[\abase+3], \w_pk, v[\xbase+3], v[\abase+3]
.endm

.macro GRP_MCG_DOT_U24 acc, cw, xdup, t0, t1, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \t0, \s_lo16, \cw
    v_mul_u32_u24   \t1, \s_hi16, \cw
    v_lshl_add_u32  \t1, \t1, 16, \t0
    v_and_b32       \t1, \s_mask, \t1
    v_xor_b32       \t1, \s_xor,  \t1
    v_dot2_f32_f16  \acc, \t1, \xdup, \acc
.endm

; ---- Tier 1.5 (count == 2): Single-copy 100% overlapped trellis + both X tokens! ----
.macro GRP_C2_PREFETCH_X
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
.endm

.macro GRP_C2_COMPUTE_K3
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 24, 32, v15
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 24, 40, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 16, 32, v15
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 16, 40, v15
    s_setprio       0
.endm

.macro GRP_C2_COMPUTE_K2
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 24, 32, v15
    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 24, 40, v15
    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 16, 32, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT2_TOKENS 16, 40, v15
    s_setprio       0
.endm

; ---- Tier 2 (count == 3..4): Single-copy 100% overlapped trellis + all 3..4 X tokens! ----
.macro GRP_C4_PREFETCH_X
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
    s_cmp_eq_u32    s15, 4
    s_cbranch_scc0  64f
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[44:45], v5, s[26:27]
    global_load_dwordx2 v[46:47], v6, s[26:27]
64:
.endm

.macro GRP_C4_COMPUTE_K3
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 24, 32, v15
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 24, 40, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 16, 32, v15
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 16, 40, v15
    s_setprio       0
.endm

.macro GRP_C4_COMPUTE_K2
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 24, 32, v15
    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 24, 40, v15
    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 16, 32, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    GRP_DOT4_TOKENS 16, 40, v15
    s_setprio       0
.endm

; ---- Tier 3 (count == 5..8): Single-copy overlapped trellis + 3-stage X pipeline! ----
; Entry invariant: v8 (trellis) + tok 0..1 (v[48:55]) + tok 2..3 (v[32:39]) are in flight (5 + 4 VMEM ops).
.macro GRP_C8_PREP_AND_PREFETCH
    s_waitcnt       vmcnt(4)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_cvt_pkrtz_f16_f32 v40, v48, v49
    v_cvt_pkrtz_f16_f32 v46, v50, v51
    v_cvt_pkrtz_f16_f32 v41, v52, v53
    v_cvt_pkrtz_f16_f32 v47, v54, v55

    ; Issue tok 4 (+ tok 5 if count >= 6) into freed v[48:55] BEFORE waiting for tok 2..3!
    s_add_u32       s26, s4, s44
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_cmp_lt_u32    5, s15
    s_cbranch_scc0  71f
    s_add_u32       s26, s4, s45
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_waitcnt       vmcnt(4)
    s_branch        72f
71: s_waitcnt       vmcnt(2)
72:
    ; Convert tok 2..3 (v[32:39]) and place tok 0..1 hi (v46, v47 -> v32, v33)
    v_cvt_pkrtz_f16_f32 v42, v32, v33
    v_cvt_pkrtz_f16_f32 v43, v36, v37
    v_cvt_pkrtz_f16_f32 v34, v34, v35
    v_cvt_pkrtz_f16_f32 v35, v38, v39
    v_mov_b32       v32, v46
    v_mov_b32       v33, v47

    ; Issue optional tok 6 (v[36:39]) & tok 7 (v[44:47]), wait vmcnt(0), convert tok 4..7
    s_cmp_lt_u32    6, s15
    s_cbranch_scc0  73f
    s_add_u32       s26, s4, s46
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
    s_cmp_lt_u32    7, s15
    s_cbranch_scc0  74f
    s_add_u32       s26, s4, s47
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[44:45], v5, s[26:27]
    global_load_dwordx2 v[46:47], v6, s[26:27]
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v38, v38, v39
    v_cvt_pkrtz_f16_f32 v39, v46, v47
    v_cvt_pkrtz_f16_f32 v46, v36, v37
    v_cvt_pkrtz_f16_f32 v47, v44, v45
    v_cvt_pkrtz_f16_f32 v36, v50, v51
    v_cvt_pkrtz_f16_f32 v44, v48, v49
    v_cvt_pkrtz_f16_f32 v37, v54, v55
    v_cvt_pkrtz_f16_f32 v45, v52, v53
    s_branch        76f
74: s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v38, v38, v39
    v_cvt_pkrtz_f16_f32 v46, v36, v37
    v_mov_b32       v39, 0
    v_mov_b32       v47, 0
    v_cvt_pkrtz_f16_f32 v36, v50, v51
    v_cvt_pkrtz_f16_f32 v44, v48, v49
    v_cvt_pkrtz_f16_f32 v37, v54, v55
    v_cvt_pkrtz_f16_f32 v45, v52, v53
    s_branch        76f
73: v_mov_b32       v38, 0
    v_mov_b32       v46, 0
    v_mov_b32       v39, 0
    v_mov_b32       v47, 0
    s_cmp_lt_u32    5, s15
    s_cbranch_scc0  75f
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v50, v51
    v_cvt_pkrtz_f16_f32 v44, v48, v49
    v_cvt_pkrtz_f16_f32 v37, v54, v55
    v_cvt_pkrtz_f16_f32 v45, v52, v53
    s_branch        76f
75: v_mov_b32       v37, 0
    v_mov_b32       v45, 0
    s_waitcnt       vmcnt(0)
    v_cvt_pkrtz_f16_f32 v36, v50, v51
    v_cvt_pkrtz_f16_f32 v44, v48, v49
76:
    ; ds_bpermute finished long ago -> 0-cycle lgkmcnt(0), then prefetch next trellis (v8) + tok 0..1!
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  77f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1]
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
77:
.endm

.macro GRP_C8_COMPUTE_K3
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 32, v15
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 40, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 32, v15
    ; v[32:39] is now DEAD -> prefetch next tok 2..3 into v[32:39] in parallel with Pair 3!
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  78f
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[32:33], v5, s[26:27]
    global_load_dwordx2 v[34:35], v6, s[26:27]
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
78:
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 40, v15
    s_setprio       0
.endm

.macro GRP_C8_COMPUTE_K2
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 32, v15
    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 40, v15
    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 32, v15
    ; v[32:39] is now DEAD -> prefetch next tok 2..3 into v[32:39] in parallel with Pair 3!
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  79f
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[32:33], v5, s[26:27]
    global_load_dwordx2 v[34:35], v6, s[26:27]
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
79:
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 40, v15
    s_setprio       0
.endm


; ---- FP16 x_rot prefetch macros (2x smaller GL2, ZERO v_cvt_pkrtz_f16_f32!) ----
.macro GRP_C2_PREFETCH_X_F16
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dword v48, v5, s[26:27]
    global_load_dword v49, v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dword v50, v5, s[26:27]
    global_load_dword v51, v6, s[26:27]
.endm

.macro GRP_C4_PREFETCH_X_F16
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dword v48, v5, s[26:27]
    global_load_dword v49, v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dword v50, v5, s[26:27]
    global_load_dword v51, v6, s[26:27]
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dword v52, v5, s[26:27]
    global_load_dword v53, v6, s[26:27]
    s_cmp_eq_u32    s15, 4
    s_cbranch_scc0  65f
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dword v54, v5, s[26:27]
    global_load_dword v55, v6, s[26:27]
65:
.endm

.macro GRP_C8_PREFETCH_0_3_F16
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dword v48, v5, s[26:27]
    global_load_dword v49, v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dword v50, v5, s[26:27]
    global_load_dword v51, v6, s[26:27]
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dword v52, v5, s[26:27]
    global_load_dword v53, v6, s[26:27]
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dword v54, v5, s[26:27]
    global_load_dword v55, v6, s[26:27]
.endm

.macro GRP_C8_PREFETCH_4_7_F16
    s_add_u32       s26, s4, s44
    s_addc_u32      s27, s5, 0
    global_load_dword v32, v5, s[26:27]
    global_load_dword v33, v6, s[26:27]
    s_cmp_lt_u32    5, s15
    s_cbranch_scc0  66f
    s_add_u32       s26, s4, s45
    s_addc_u32      s27, s5, 0
    global_load_dword v34, v5, s[26:27]
    global_load_dword v35, v6, s[26:27]
    s_cmp_lt_u32    6, s15
    s_cbranch_scc0  67f
    s_add_u32       s26, s4, s46
    s_addc_u32      s27, s5, 0
    global_load_dword v36, v5, s[26:27]
    global_load_dword v37, v6, s[26:27]
    s_cmp_lt_u32    7, s15
    s_cbranch_scc0  68f
    s_add_u32       s26, s4, s47
    s_addc_u32      s27, s5, 0
    global_load_dword v38, v5, s[26:27]
    global_load_dword v39, v6, s[26:27]
    s_branch        69f
66: v_mov_b32       v34, 0
    v_mov_b32       v35, 0
67: v_mov_b32       v36, 0
    v_mov_b32       v37, 0
68: v_mov_b32       v38, 0
    v_mov_b32       v39, 0
69:
.endm

.macro GRP_C8_COMPUTE_K3_F16
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 32, v15
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 40, v15
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 32, v15
    ; v[32:39] is DEAD -> prefetch ALL remaining tok 4..7 (FP16) in parallel with Pair 3!
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  91f
    GRP_C8_PREFETCH_4_7_F16
91:
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 40, v15
    s_setprio       0
.endm

.macro GRP_C8_COMPUTE_K2_F16
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 32, v15
    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     24, 40, v15
    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 32, v15
    ; v[32:39] is DEAD -> prefetch ALL remaining tok 4..7 (FP16) in parallel with Pair 3!
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  92f
    GRP_C8_PREFETCH_4_7_F16
92:
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    DOT8_TOKENS     16, 40, v15
    s_setprio       0
.endm

.macro GRP_C1_STEP_K3_F16 tdw, xlo, xhi
    ds_bpermute_b32 v10, v3, \tdw
    ds_bpermute_b32 v11, v4, \tdw
    v_pack_b32_f16  v32, \xlo, \xlo op_sel:[0,0]
    v_pack_b32_f16  v33, \xlo, \xlo op_sel:[1,1]
    v_pack_b32_f16  v34, \xhi, \xhi op_sel:[0,0]
    v_pack_b32_f16  v35, \xhi, \xhi op_sel:[1,1]
    s_waitcnt       lgkmcnt(0)
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    GRP_MCG_DOT_U24 v24, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    GRP_MCG_DOT_U24 v24, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    GRP_MCG_DOT_U24 v24, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    GRP_MCG_DOT_U24 v24, v14, v32, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 12, 16
    GRP_MCG_DOT_U24 v16, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    GRP_MCG_DOT_U24 v16, v14, v34, v10, v15, s16, s17, s18, s22
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    GRP_MCG_DOT_U24 v16, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    GRP_MCG_DOT_U24 v16, v14, v32, v10, v15, s16, s17, s18, s22
    s_setprio       0
.endm

.macro GRP_C1_STEP_K2_F16 tdw, xlo, xhi
    ds_bpermute_b32 v10, v3, \tdw
    ds_bpermute_b32 v11, v4, \tdw
    v_pack_b32_f16  v32, \xlo, \xlo op_sel:[0,0]
    v_pack_b32_f16  v33, \xlo, \xlo op_sel:[1,1]
    v_pack_b32_f16  v34, \xhi, \xhi op_sel:[0,0]
    v_pack_b32_f16  v35, \xhi, \xhi op_sel:[1,1]
    s_waitcnt       lgkmcnt(0)
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    GRP_MCG_DOT_U24 v24, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    GRP_MCG_DOT_U24 v24, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 4, 16
    GRP_MCG_DOT_U24 v24, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    GRP_MCG_DOT_U24 v24, v14, v32, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 8, 16
    GRP_MCG_DOT_U24 v16, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    GRP_MCG_DOT_U24 v16, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 12, 16
    GRP_MCG_DOT_U24 v16, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    GRP_MCG_DOT_U24 v16, v14, v32, v10, v15, s16, s17, s18, s22
    s_setprio       0
.endm

; Zero-copy 3-buffer software-pipelined FP16 X+trellis phase for grouped_m (count=5..8)!
; Eliminates ALL 15 redundant v_mov_b32/K-tile and hides trellis + x_hi + x_lo behind MCG + DOT8!
.macro GRP_C8_LOAD_F16_HALF base_v, voff
    .irp t, 0,1,2,3,4,5,6,7
        .if \t >= 5
            s_cmp_lt_u32    \t, s15
            s_cbranch_scc0  61f
        .endif
        s_add_u32       s26, s4, s[40+\t]
        s_addc_u32      s27, s5, 0
        global_load_dword v[\base_v+\t], \voff, s[26:27]
    .endr
61:
.endm

.macro GRP_C8_PIPE_PHASE kbits, hi_v, lo_v, free_v
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  62f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP_C8_LOAD_F16_HALF \free_v, v6
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        63f
62: s_waitcnt       lgkmcnt(0)
63:
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    .if \kbits == 3
        v_lshrrev_b32 v12, v2, v11
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 24, \hi_v, v15
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 9, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 24, \lo_v, v15
        v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 15, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 16, \hi_v, v15
        ; \hi_v is now DEAD -> prefetch NEXT x_lo directly into \hi_v behind Pair 3!
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 64f
        GRP_C8_LOAD_F16_HALF \hi_v, v5
64:     v_alignbit_b32 v12, v12, v1, 18
        v_and_b32   v14, 0xFFFF, v12
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v12, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 16, \lo_v, v15
    .else
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 2, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 24, \hi_v, v15
        v_bfe_u32   v14, v1, 4, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 24, \lo_v, v15
        v_bfe_u32   v14, v1, 8, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 10, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 16, \hi_v, v15
        ; \hi_v is now DEAD -> prefetch NEXT x_lo directly into \hi_v behind Pair 3!
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 65f
        GRP_C8_LOAD_F16_HALF \hi_v, v5
65:     v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 14, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        DOT8_TOKENS 16, \lo_v, v15
    .endif
    s_setprio       0
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc0  .Lgg_reduce8
.endm

; ============================================================================
; 11. exl3_trellis_gemm_grouped_m (v2: 4-Wave block=128, slc, zero-copy 3-buf, bit-30 dense X)
;     GPU-side Grouped/Deduplicated M-Token EXL3 MoE GEMM (100% bit-exact!)
;     Reads group_meta[u] emitted by moe_group_route_m:
;       - If count == 0: immediate s_endpgm!
;       - Loads expert trellis ONCE and multiplies all count (1..8) routed
;         (m, slot) tokens in registers!
;       - Specialized 3-tier dispatch: count==1 (M=1 v3 speed), count==2..4
;         (4x dot2/pair), count==5..8 (8x dot2/pair)!
;     Works identically for gate_proj, up_proj, and down_proj using flat
;     [M*8, K] -> [M*8, N] buffers indexed by tok_slot = m*8 + slot!
;
; User SGPRs (11):
;   s[0:1] = expert_ptrs_va (uint64_t[128])
;   s[2:3] = group_meta_va  (uint32_t[M*8, 16], from moe_group_route_m)
;   s[4:5] = x_rot_va       (FP32[M*8, K])
;   s[6:7] = y_pre_va       (FP32[M*8, N])
;   s8     = K_tiles        (K / 16)
;   s9     = N_tiles        (N / 16)
;   s10    = k_bits         (2 or 3)
; System SGPRs (needs_tgid_y=true):
;   s11    = tgid_x         (n_tile 0..N_tiles-1)
;   s12    = tgid_y         (group u 0..M*8-1)
; Launch: vgprs=56, sgprs=48, user_sgprs=11, lds_bytes=0, needs_tgid_y=true,
;         grid=(N_tiles, M*8, 1), block=(32, 1, 1)
; ============================================================================
.globl exl3_trellis_gemm_grouped_m
.p2align 8
.type exl3_trellis_gemm_grouped_m,@function

exl3_trellis_gemm_grouped_m:
    ; 4-wave block=(128,1,1): 4 consecutive N-tiles/WG (2x occupancy + 4x L1 X sharing!)
    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s13, v1                 ; wave_id (0..3)
    v_and_b32       v0, 31, v0                  ; local lane (0..31)
    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s11, s13               ; n_tile = tgid_x * 4 + wave_id
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lgg_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lgg_exit

    ; Load group header: s14 = eid, s15 = count (0..8)
    s_lshl_b32      s13, s12, 6                 ; u * 64 B
    s_load_dwordx2  s[14:15], s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lgg_exit                   ; unused group -> instant exit!

    ; Load expert trellis_ptr and tok_slot[0..7] into s[32:39]
    s_lshl_b32      s14, s14, 3                 ; eid * 8 B
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_waitcnt       lgkmcnt(0)

    ; Decode flags in k_bits (s10): bit 31 = x_is_f16, bit 30 = x_dense_tok_idx (tok_m = ts >> 3)
    s_lshr_b32      s25, s10, 31
    s_bfe_u32       s28, s10, 0x0001001E        ; bit 30: x_dense_tok_idx
    s_and_b32       s10, s10, 0x3FFFFFFF

    ; Tile strides & n_tile base
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_kbytes_f16
    s_lshl_b32      s23, s8, 6                  ; K_bytes = K_tiles * 64 (FP32)
    s_branch        .Lgg_kbytes_done
.Lgg_kbytes_f16:
    s_lshl_b32      s23, s8, 5                  ; K_bytes = K_tiles * 32 (FP16)
.Lgg_kbytes_done:
    s_lshl_b32      s24, s10, 5                 ; tile_bytes = 32 * k_bits
    s_mul_i32       s20, s9, s24                ; k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s21, s10, 3                 ; tile_dwords = 8 * k_bits
    s_mul_i32       s16, s11, s24
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Coalesced tile dword offset + EXL3_DQ_OFFSETS (v3=i2*4, v4=i0*4, v2=s2)
    s_sub_u32       s24, s21, 1
    v_min_u32       v7, s24, v0
    v_lshlrev_b32   v7, 2, v7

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

    ; x_rot offsets: FP32 = (lane&3)*8 / +32; FP16 = (lane&3)*4 / +16
    v_and_b32       v5, 3, v0
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_xoff_f16
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v6, 32, v5
    s_branch        .Lgg_xoff_done
.Lgg_xoff_f16:
    v_lshlrev_b32   v5, 2, v5
    v_add_nc_u32    v6, 16, v5
.Lgg_xoff_done:

    ; Full-rate u24 MCG constants
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60

    ; Dispatch on count: 1 -> ultra-fast M=1 path; 2..4 -> 4-tok path; 5..8 -> 8-tok path
    s_cmp_eq_u32    s15, 1
    s_cbranch_scc1  .Lgg_c1_entry

    ; Precompute x byte offsets s[40:47] = (dense ? tok_slot>>3 : tok_slot) * K_bytes
    s_cmp_eq_u32    s28, 0
    s_cbranch_scc0  .Lgg_xoff_dense
    .irp i, 0,1,2,3,4,5,6,7
        s_mul_i32   s[40+\i], s[32+\i], s23
    .endr
    s_branch        .Lgg_xoff_m_done
.Lgg_xoff_dense:
    .irp i, 0,1,2,3,4,5,6,7
        s_lshr_b32  s29, s[32+\i], 3
        s_mul_i32   s[40+\i], s29, s23
    .endr
.Lgg_xoff_m_done:

    s_cmp_eq_u32    s15, 2
    s_cbranch_scc1  .Lgg_c2_entry
    s_cmp_le_u32    s15, 4
    s_cbranch_scc1  .Lgg_c4_entry

    ; ==================== TIER 3: count == 5..8 (ping-pong trellis + 3-stage overlapped X!) ====================
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v\r, 0
    .endr
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_c8_f16_entry
    ; Prologue: issue tile 0 trellis (v8) + tok 0..1 (v[48:55]) + tok 2..3 (v[32:39])
    global_load_dword v8, v7, s[0:1]
    s_add_u32       s26, s4, s40
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[48:49], v5, s[26:27]
    global_load_dwordx2 v[50:51], v6, s[26:27]
    s_add_u32       s26, s4, s41
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[52:53], v5, s[26:27]
    global_load_dwordx2 v[54:55], v6, s[26:27]
    s_add_u32       s26, s4, s42
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[32:33], v5, s[26:27]
    global_load_dwordx2 v[34:35], v6, s[26:27]
    s_add_u32       s26, s4, s43
    s_addc_u32      s27, s5, 0
    global_load_dwordx2 v[36:37], v5, s[26:27]
    global_load_dwordx2 v[38:39], v6, s[26:27]
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c8_k2

.Lgg_c8_k3:
    GRP_C8_PREP_AND_PREFETCH
    GRP_C8_COMPUTE_K3
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c8_k3
    s_branch        .Lgg_reduce8

.Lgg_c8_k2:
    GRP_C8_PREP_AND_PREFETCH
    GRP_C8_COMPUTE_K2
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c8_k2
    s_branch        .Lgg_reduce8

    ; ---- TIER 3 FP16 x_rot: ZERO v_mov_b32, 3-buffer zero-copy rotation + slc trellis! ----
.Lgg_c8_f16_entry:
    .irp r, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55
        v_mov_b32   v\r, 0
    .endr
    global_load_dword v8, v7, s[0:1] slc
    GRP_C8_LOAD_F16_HALF 32, v6                 ; tile 0 x_hi -> A (v[32:39])
    GRP_C8_LOAD_F16_HALF 40, v5                 ; tile 0 x_lo -> B (v[40:47])
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c8_f16_k2

.Lgg_c8_f16_k3:
    GRP_C8_PIPE_PHASE 3, 32, 40, 48
    GRP_C8_PIPE_PHASE 3, 48, 32, 40
    GRP_C8_PIPE_PHASE 3, 40, 48, 32
    s_branch        .Lgg_c8_f16_k3

.Lgg_c8_f16_k2:
    GRP_C8_PIPE_PHASE 2, 32, 40, 48
    GRP_C8_PIPE_PHASE 2, 48, 32, 40
    GRP_C8_PIPE_PHASE 2, 40, 48, 32
    s_branch        .Lgg_c8_f16_k2

    ; ==================== TIER 1.5: count == 2 (single-copy 100% overlapped trellis + X!) ====================
.Lgg_c2_entry:
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v24, 0
    v_mov_b32       v25, 0
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_c2_f16_entry
    global_load_dword v8, v7, s[0:1]
    GRP_C2_PREFETCH_X
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c2_k2

.Lgg_c2_k3:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_cvt_pkrtz_f16_f32 v32, v50, v51
    v_cvt_pkrtz_f16_f32 v40, v48, v49
    v_cvt_pkrtz_f16_f32 v33, v54, v55
    v_cvt_pkrtz_f16_f32 v41, v52, v53
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  81f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    GRP_C2_PREFETCH_X
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1]
    s_branch        82f
81: s_waitcnt       lgkmcnt(0)
82: GRP_C2_COMPUTE_K3
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c2_k3
    s_branch        .Lgg_reduce2

.Lgg_c2_k2:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_cvt_pkrtz_f16_f32 v32, v50, v51
    v_cvt_pkrtz_f16_f32 v40, v48, v49
    v_cvt_pkrtz_f16_f32 v33, v54, v55
    v_cvt_pkrtz_f16_f32 v41, v52, v53
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  83f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    GRP_C2_PREFETCH_X
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1]
    s_branch        84f
83: s_waitcnt       lgkmcnt(0)
84: GRP_C2_COMPUTE_K2
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c2_k2
    s_branch        .Lgg_reduce2

.Lgg_c2_f16_entry:
    global_load_dword v8, v7, s[0:1] slc
    GRP_C2_PREFETCH_X_F16
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c2_f16_k2

.Lgg_c2_f16_k3:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_mov_b32       v40, v48
    v_mov_b32       v32, v49
    v_mov_b32       v41, v50
    v_mov_b32       v33, v51
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  97f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP_C2_PREFETCH_X_F16
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        98f
97: s_waitcnt       lgkmcnt(0)
98: GRP_C2_COMPUTE_K3
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c2_f16_k3
    s_branch        .Lgg_reduce2

.Lgg_c2_f16_k2:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_mov_b32       v40, v48
    v_mov_b32       v32, v49
    v_mov_b32       v41, v50
    v_mov_b32       v33, v51
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  99f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP_C2_PREFETCH_X_F16
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        100f
99: s_waitcnt       lgkmcnt(0)
100: GRP_C2_COMPUTE_K2
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c2_f16_k2
    s_branch        .Lgg_reduce2

    ; ==================== TIER 2: count == 3..4 (single-copy 100% overlapped trellis + all 3..4 X!) ====================
.Lgg_c4_entry:
    .irp r, 16,17,18,19,24,25,26,27,44,45,46,47,54,55
        v_mov_b32   v\r, 0
    .endr
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_c4_f16_entry
    global_load_dword v8, v7, s[0:1]
    GRP_C4_PREFETCH_X
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c4_k2

.Lgg_c4_k3:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_cvt_pkrtz_f16_f32 v32, v50, v51
    v_cvt_pkrtz_f16_f32 v40, v48, v49
    v_cvt_pkrtz_f16_f32 v33, v54, v55
    v_cvt_pkrtz_f16_f32 v41, v52, v53
    v_cvt_pkrtz_f16_f32 v34, v38, v39
    v_cvt_pkrtz_f16_f32 v42, v36, v37
    v_cvt_pkrtz_f16_f32 v35, v46, v47
    v_cvt_pkrtz_f16_f32 v43, v44, v45
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  85f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    GRP_C4_PREFETCH_X
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1]
    s_branch        86f
85: s_waitcnt       lgkmcnt(0)
86: GRP_C4_COMPUTE_K3
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c4_k3
    s_branch        .Lgg_reduce4

.Lgg_c4_k2:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_cvt_pkrtz_f16_f32 v32, v50, v51
    v_cvt_pkrtz_f16_f32 v40, v48, v49
    v_cvt_pkrtz_f16_f32 v33, v54, v55
    v_cvt_pkrtz_f16_f32 v41, v52, v53
    v_cvt_pkrtz_f16_f32 v34, v38, v39
    v_cvt_pkrtz_f16_f32 v42, v36, v37
    v_cvt_pkrtz_f16_f32 v35, v46, v47
    v_cvt_pkrtz_f16_f32 v43, v44, v45
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  87f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    GRP_C4_PREFETCH_X
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1]
    s_branch        88f
87: s_waitcnt       lgkmcnt(0)
88: GRP_C4_COMPUTE_K2
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c4_k2
    s_branch        .Lgg_reduce4

.Lgg_c4_f16_entry:
    global_load_dword v8, v7, s[0:1] slc
    GRP_C4_PREFETCH_X_F16
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c4_f16_k2

.Lgg_c4_f16_k3:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_mov_b32       v40, v48
    v_mov_b32       v32, v49
    v_mov_b32       v41, v50
    v_mov_b32       v33, v51
    v_mov_b32       v42, v52
    v_mov_b32       v34, v53
    v_mov_b32       v43, v54
    v_mov_b32       v35, v55
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  101f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP_C4_PREFETCH_X_F16
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        102f
101: s_waitcnt      lgkmcnt(0)
102: GRP_C4_COMPUTE_K3
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c4_f16_k3
    s_branch        .Lgg_reduce4

.Lgg_c4_f16_k2:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    v_mov_b32       v40, v48
    v_mov_b32       v32, v49
    v_mov_b32       v41, v50
    v_mov_b32       v33, v51
    v_mov_b32       v42, v52
    v_mov_b32       v34, v53
    v_mov_b32       v43, v54
    v_mov_b32       v35, v55
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  103f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP_C4_PREFETCH_X_F16
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        104f
103: s_waitcnt      lgkmcnt(0)
104: GRP_C4_COMPUTE_K2
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lgg_c4_f16_k2
    s_branch        .Lgg_reduce4

    ; ==================== TIER 1: count == 1 (ultra-fast M=1 v3 ping-pong!) ====================
.macro GRP_C1_STEP_K3 tdw, xr0, xr1, xr2, xr3
    ds_bpermute_b32 v10, v3, \tdw
    ds_bpermute_b32 v11, v4, \tdw
    v_cvt_pkrtz_f16_f32 v32, \xr0, \xr0
    v_cvt_pkrtz_f16_f32 v33, \xr1, \xr1
    v_cvt_pkrtz_f16_f32 v34, \xr2, \xr2
    v_cvt_pkrtz_f16_f32 v35, \xr3, \xr3
    s_waitcnt       lgkmcnt(0)
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    GRP_MCG_DOT_U24 v24, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    GRP_MCG_DOT_U24 v24, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    GRP_MCG_DOT_U24 v24, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    GRP_MCG_DOT_U24 v24, v14, v32, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 12, 16
    GRP_MCG_DOT_U24 v16, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    GRP_MCG_DOT_U24 v16, v14, v34, v10, v15, s16, s17, s18, s22
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    GRP_MCG_DOT_U24 v16, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    GRP_MCG_DOT_U24 v16, v14, v32, v10, v15, s16, s17, s18, s22
    s_setprio       0
.endm

.macro GRP_C1_STEP_K2 tdw, xr0, xr1, xr2, xr3
    ds_bpermute_b32 v10, v3, \tdw
    ds_bpermute_b32 v11, v4, \tdw
    v_cvt_pkrtz_f16_f32 v32, \xr0, \xr0
    v_cvt_pkrtz_f16_f32 v33, \xr1, \xr1
    v_cvt_pkrtz_f16_f32 v34, \xr2, \xr2
    v_cvt_pkrtz_f16_f32 v35, \xr3, \xr3
    s_waitcnt       lgkmcnt(0)
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    GRP_MCG_DOT_U24 v24, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    GRP_MCG_DOT_U24 v24, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 4, 16
    GRP_MCG_DOT_U24 v24, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    GRP_MCG_DOT_U24 v24, v14, v32, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 8, 16
    GRP_MCG_DOT_U24 v16, v14, v35, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    GRP_MCG_DOT_U24 v16, v14, v34, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 12, 16
    GRP_MCG_DOT_U24 v16, v14, v33, v10, v15, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    GRP_MCG_DOT_U24 v16, v14, v32, v10, v15, s16, s17, s18, s22
    s_setprio       0
.endm

.Lgg_c1_entry:
    s_lshr_b32      s29, s32, 3
    s_cmp_eq_u32    s28, 0
    s_cselect_b32   s29, s32, s29
    s_mul_i32       s40, s29, s23               ; (dense ? tok_slot>>3 : tok_slot) * K_bytes
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, 0
    v_mov_b32       v16, 0                      ; acc_c0
    v_mov_b32       v24, 0                      ; acc_c1
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lgg_c1_f16_entry
    global_load_dword   v8,       v7, s[0:1]
    global_load_dwordx2 v[18:19], v5, s[4:5]
    global_load_dwordx2 v[20:21], v6, s[4:5]
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c1_k2_entry

    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_k3_tA
.Lgg_c1_k3_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v9,       v7, s[0:1]
    global_load_dwordx2 v[28:29], v5, s[4:5]
    global_load_dwordx2 v[30:31], v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K3  v8, v18, v19, v20, v21
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_k3_tB
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v8,       v7, s[0:1]
    global_load_dwordx2 v[18:19], v5, s[4:5]
    global_load_dwordx2 v[20:21], v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K3  v9, v28, v29, v30, v31
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgg_c1_k3_pp
.Lgg_c1_k3_tA:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K3  v8, v18, v19, v20, v21
    s_branch        .Lgg_reduce1
.Lgg_c1_k3_tB:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K3  v9, v28, v29, v30, v31
    s_branch        .Lgg_reduce1

.Lgg_c1_k2_entry:
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_k2_tA
.Lgg_c1_k2_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v9,       v7, s[0:1]
    global_load_dwordx2 v[28:29], v5, s[4:5]
    global_load_dwordx2 v[30:31], v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K2  v8, v18, v19, v20, v21
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_k2_tB
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v8,       v7, s[0:1]
    global_load_dwordx2 v[18:19], v5, s[4:5]
    global_load_dwordx2 v[20:21], v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K2  v9, v28, v29, v30, v31
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgg_c1_k2_pp
.Lgg_c1_k2_tA:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K2  v8, v18, v19, v20, v21
    s_branch        .Lgg_reduce1
.Lgg_c1_k2_tB:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K2  v9, v28, v29, v30, v31
    s_branch        .Lgg_reduce1

.Lgg_c1_f16_entry:
    global_load_dword v8,  v7, s[0:1] slc
    global_load_dword v18, v5, s[4:5]
    global_load_dword v19, v6, s[4:5]
    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lgg_c1_f16_k2_entry

    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_f16_k3_tA
.Lgg_c1_f16_k3_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v9,  v7, s[0:1] slc
    global_load_dword v28, v5, s[4:5]
    global_load_dword v29, v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K3_F16 v8, v18, v19
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_f16_k3_tB
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v8,  v7, s[0:1] slc
    global_load_dword v18, v5, s[4:5]
    global_load_dword v19, v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K3_F16 v9, v28, v29
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgg_c1_f16_k3_pp
.Lgg_c1_f16_k3_tA:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K3_F16 v8, v18, v19
    s_branch        .Lgg_reduce1
.Lgg_c1_f16_k3_tB:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K3_F16 v9, v28, v29
    s_branch        .Lgg_reduce1

.Lgg_c1_f16_k2_entry:
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_f16_k2_tA
.Lgg_c1_f16_k2_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v9,  v7, s[0:1] slc
    global_load_dword v28, v5, s[4:5]
    global_load_dword v29, v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K2_F16 v8, v18, v19
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lgg_c1_f16_k2_tB
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v8,  v7, s[0:1] slc
    global_load_dword v18, v5, s[4:5]
    global_load_dword v19, v6, s[4:5]
    s_waitcnt       vmcnt(3)
    GRP_C1_STEP_K2_F16 v9, v28, v29
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lgg_c1_f16_k2_pp
.Lgg_c1_f16_k2_tA:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K2_F16 v8, v18, v19
    s_branch        .Lgg_reduce1
.Lgg_c1_f16_k2_tB:
    s_waitcnt       vmcnt(0)
    GRP_C1_STEP_K2_F16 v9, v28, v29

    ; ==================== REDUCE (Zero-LDS RDNA 2 DPP16) & SCATTER STORE ====================
.Lgg_reduce1:
    v_add_f32_dpp   v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v24, v24, v24 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v24, v24, v24 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    s_branch        .Lgg_store

.Lgg_reduce2:
    .irp r, 16,17,24,25
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,24,25
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lgg_store

.Lgg_reduce4:
    .irp r, 16,17,18,19,24,25,26,27
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,18,19,24,25,26,27
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lgg_store

.Lgg_reduce8:
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_add_f32_dpp   v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr

.Lgg_store:
    v_and_b32       v48, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v48
    s_and_saveexec_b32 s25, vcc_lo
    s_cbranch_execz .Lgg_exit

    s_lshl_b32      s26, s11, 6                 ; n_tile * 64 B
    s_add_u32       s6, s6, s26
    s_addc_u32      s7, s7, 0
    s_lshl_b32      s27, s9, 6                  ; N_bytes = N_tiles * 64 B

    v_lshrrev_b32   v48, 2, v0                  ; c0
    v_lshlrev_b32   v48, 2, v48                 ; c0 * 4 B
    v_add_nc_u32    v49, 32, v48                ; (c0 + 8) * 4 B

    ; Scatter-store c = 0..count-1 to y_pre + tok_slot[c] * N_bytes + n_tile*64 + c0/c1
    .irp c, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \c, s15
        s_cbranch_scc0  .Lgg_exit
        s_mul_i32       s30, s[32+\c], s27
        s_add_u32       s28, s6, s30
        s_addc_u32      s29, s7, 0
        global_store_dword v48, v[16+\c], s[28:29]
        global_store_dword v49, v[24+\c], s[28:29]
    .endr

.Lgg_exit:
    s_endpgm


; ============================================================================
; 12. bf16_gemm_f32_m
;     Batched M-token (M=1..8) BF16[N, K] @ FP32[M, K] + optional FP32 bias!
;     Reads each BF16 weight row ONCE (dwordx4 = 8 BF16s/lane = 256 elems/iter)
;     and reuses across all M tokens with double-buffered x loads!
;
; User SGPRs (12):
;   s[0:1] = w_bf16_ptr (BF16[N, K])
;   s[2:3] = x_f32_ptr  (FP32[M, K], row-major)
;   s[4:5] = bias_ptr   (FP32[N], ignored if has_bias == 0)
;   s[6:7] = y_f32_ptr  (FP32[M, N], row-major)
;   s8     = K
;   s9     = N
;   s10    = has_bias   (1 = add bias[row], 0 = no bias)
;   s11    = M          (1..8)
; System SGPR: s12 = tgid_x (row 0..N-1)
; Launch: vgprs=40, sgprs=32, user_sgprs=12, lds_bytes=0, needs_tgid_y=false,
;         grid=(N, 1, 1), block=(32, 1, 1)
; ============================================================================
; ============================================================================
; 12. bf16_gemm_f32_m (v2: Uncapped M, 16-Token Register Reuse + Zero-LDS DPP16!)
;     Batched BF16[N, K] @ FP32[M, K]^T + optional bias for ANY M >= 1!
;     - 16 tokens/wave register reuse (2x fewer W loads vs c<=8)
;     - 1D grid = (N * ceil(M / 16), 1, 1): row outer, m_chunk inner so all
;       m_chunks of a row share W in L1/L2 (16x fewer PM4 dispatches @ M=128!)
;     - Backward-compatible: when M <= 16, ceil(M/16) == 1 -> grid=(N, 1, 1)!
;     - Zero-LDS DPP16 Wave32 reductions, <=40 VGPRs, <=32 SGPRs, 0 spills!
;
; User SGPR ABI (12):
;   s[0:1] = w_bf16_ptr (uint16[N, K])
;   s[2:3] = x_f32_ptr  (FP32[M, K])
;   s[4:5] = bias_ptr   (FP32[N] or 0)
;   s[6:7] = y_f32_ptr  (FP32[M, N])
;   s8     = K
;   s9     = N
;   s10    = has_bias   (0 or 1)
;   s11    = M          (ANY M >= 1!)
; System SGPR: s12 = tgid_x (0 .. N * ceil(M / 16) - 1)
; Launch: vgprs=40, sgprs=32, user_sgprs=12, lds_bytes=0, needs_tgid_y=false,
;         grid=(N * ((M + 15) / 16), 1, 1), block=(32, 1, 1)
; ============================================================================
.globl bf16_gemm_f32_m
.p2align 8
.type bf16_gemm_f32_m,@function

bf16_gemm_f32_m:
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lbfm_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lbfm_exit

    ; Decode (row, m_chunk) from tgid_x = row * n_mchunks + m_chunk
    s_add_u32       s14, s11, 15
    s_lshr_b32      s14, s14, 4                 ; n_mchunks = ceil(M / 16)
    s_cmp_eq_u32    s14, 1
    s_cbranch_scc0  .Lbfm_multi_m
    ; Fast path M <= 16: row = tgid_x, m_base = 0, m_cnt = M
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lbfm_exit
    s_branch        .Lbfm_have_tile

.Lbfm_multi_m:
    ; Exact row = tgid_x / n_mchunks, m_chunk = tgid_x % n_mchunks
    v_cvt_f32_u32   v4, s14
    v_rcp_f32       v4, v4
    v_cvt_f32_u32   v5, s12
    v_mul_f32       v4, v5, v4
    v_cvt_u32_f32   v4, v4
    v_readfirstlane_b32 s15, v4                 ; row_est
    s_mul_i32       s16, s15, s14
    s_cmp_gt_u32    s16, s12
    s_cbranch_scc0  .Lbfm_div1
    s_sub_u32       s15, s15, 1
    s_sub_u32       s16, s16, s14
.Lbfm_div1:
    s_sub_u32       s16, s12, s16               ; m_chunk = rem
    s_cmp_ge_u32    s16, s14
    s_cbranch_scc0  .Lbfm_div2
    s_add_u32       s15, s15, 1
    s_sub_u32       s16, s16, s14
.Lbfm_div2:
    s_mov_b32       s12, s15                    ; s12 = row
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lbfm_exit
    s_lshl_b32      s16, s16, 4                 ; m_base = m_chunk * 16
    s_cmp_lt_u32    s16, s11
    s_cbranch_scc0  .Lbfm_exit
    ; Advance x_f32_ptr += m_base * K * 4, y_f32_ptr += m_base * N * 4
    s_mul_i32       s18, s16, s8
    s_mul_hi_u32    s19, s16, s8
    s_lshl_b64      s[18:19], s[18:19], 2
    s_add_u32       s2, s2, s18
    s_addc_u32      s3, s3, s19
    s_mul_i32       s18, s16, s9
    s_mul_hi_u32    s19, s16, s9
    s_lshl_b64      s[18:19], s[18:19], 2
    s_add_u32       s6, s6, s18
    s_addc_u32      s7, s7, s19
    ; m_cnt = min(16, M - m_base) -> s11
    s_sub_u32       s11, s11, s16
    s_min_u32       s11, s11, 16

.Lbfm_have_tile:
    ; w_row = w_bf16_ptr + uint64(row) * K * 2
    s_mul_i32       s14, s12, s8
    s_mul_hi_u32    s15, s12, s8
    s_lshl_b64      s[14:15], s[14:15], 1
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15

    ; Zero 16 token accumulators v[16:31]
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mov_b32   v[16+\m], 0
    .endr

    s_lshl_b32      s13, s8, 2                  ; x_tok_stride = K * 4 B
    s_cmp_eq_u32    s8, 64
    s_cbranch_scc1  .Lbfm_k64                   ; Fast vectorized K==64 path (message_gate up!)
    s_mov_b32       s16, 0                      ; k_base = 0
    s_and_b32       s17, s8, -256               ; k_main = K & ~255
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Lbfm_tail_chk

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (8 BF16)
    v_lshlrev_b32   v2, 5, v0                   ; lane * 32 B (first 4 FP32)
    v_add_nc_u32    v3, 16, v2                  ; lane * 32 + 16 B (next 4 FP32)
    s_mov_b32       s20, 0xFFFF0000

    ; Save base pointers for tail loop
    s_mov_b32       s22, s0
    s_mov_b32       s23, s1
    s_mov_b32       s24, s2
    s_mov_b32       s25, s3

.Lbfm_vec_loop:
    ; Load 8 BF16 weights ONCE + token 0's 8 FP32 inputs in parallel!
    global_load_dwordx4 v[4:7],   v1, s[22:23]
    global_load_dwordx4 v[32:35], v2, s[24:25]
    global_load_dwordx4 v[36:39], v3, s[24:25]
    s_waitcnt       vmcnt(0)

    ; Unpack 8 BF16 -> 8 FP32 in v[8:15] (v[4:7] is now FREE for X prefetch!)
    v_lshlrev_b32   v8,  16, v4
    v_and_b32       v9,  s20, v4
    v_lshlrev_b32   v10, 16, v5
    v_and_b32       v11, s20, v5
    v_lshlrev_b32   v12, 16, v6
    v_and_b32       v13, s20, v6
    v_lshlrev_b32   v14, 16, v7
    v_and_b32       v15, s20, v7

    ; Reuse w[0..7] across m = 0..m_cnt-1 (up to 16 tokens!) with overlapped lo4 prefetch in v[4:7]!
    s_mov_b32       s26, s24
    s_mov_b32       s27, s25
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \m == 0
            ; Token 0 already in v[32:39]; prefetch tok 1 lo4 -> v[4:7] BEFORE FMAs!
            s_cmp_lt_u32    1, s11
            s_cbranch_scc0  .Lbfm_f0_\m
            s_add_u32       s26, s26, s13
            s_addc_u32      s27, s27, 0
            global_load_dwordx4 v[4:7], v2, s[26:27]
.Lbfm_f0_\m:
            v_fma_f32       v16, v8,  v32, v16
            v_fma_f32       v16, v9,  v33, v16
            v_fma_f32       v16, v10, v34, v16
            v_fma_f32       v16, v11, v35, v16
            v_fma_f32       v16, v12, v36, v16
            v_fma_f32       v16, v13, v37, v16
            v_fma_f32       v16, v14, v38, v16
            v_fma_f32       v16, v15, v39, v16
        .else
            s_cmp_lt_u32    \m, s11
            s_cbranch_scc0  .Lbfm_vec_next
            .if (\m & 1) == 1
                ; lo4 in flight in v[4:7]; issue hi4 -> v[36:39], wait vmcnt(1) for lo4!
                global_load_dwordx4 v[36:39], v3, s[26:27]
                s_waitcnt       vmcnt(1)
                v_fma_f32       v[16+\m], v8,  v4, v[16+\m]
                v_fma_f32       v[16+\m], v9,  v5, v[16+\m]
                v_fma_f32       v[16+\m], v10, v6, v[16+\m]
                v_fma_f32       v[16+\m], v11, v7, v[16+\m]
                ; Prefetch next token lo4 -> v[32:35] BEFORE waiting on hi4!
                .if \m < 15
                    s_cmp_lt_u32    (\m + 1), s11
                    s_cbranch_scc0  .Lbfm_w1_\m
                    s_add_u32       s26, s26, s13
                    s_addc_u32      s27, s27, 0
                    global_load_dwordx4 v[32:35], v2, s[26:27]
                    s_waitcnt       vmcnt(1)
                    s_branch        .Lbfm_h1_\m
.Lbfm_w1_\m:        s_waitcnt       vmcnt(0)
.Lbfm_h1_\m:
                .else
                    s_waitcnt       vmcnt(0)
                .endif
                v_fma_f32       v[16+\m], v12, v36, v[16+\m]
                v_fma_f32       v[16+\m], v13, v37, v[16+\m]
                v_fma_f32       v[16+\m], v14, v38, v[16+\m]
                v_fma_f32       v[16+\m], v15, v39, v[16+\m]
            .else
                ; lo4 in flight in v[32:35]; issue hi4 -> v[36:39], wait vmcnt(1) for lo4!
                global_load_dwordx4 v[36:39], v3, s[26:27]
                s_waitcnt       vmcnt(1)
                v_fma_f32       v[16+\m], v8,  v32, v[16+\m]
                v_fma_f32       v[16+\m], v9,  v33, v[16+\m]
                v_fma_f32       v[16+\m], v10, v34, v[16+\m]
                v_fma_f32       v[16+\m], v11, v35, v[16+\m]
                ; Prefetch next token lo4 -> v[4:7] BEFORE waiting on hi4!
                s_cmp_lt_u32    (\m + 1), s11
                s_cbranch_scc0  .Lbfm_w2_\m
                s_add_u32       s26, s26, s13
                s_addc_u32      s27, s27, 0
                global_load_dwordx4 v[4:7], v2, s[26:27]
                s_waitcnt       vmcnt(1)
                s_branch        .Lbfm_h2_\m
.Lbfm_w2_\m:    s_waitcnt       vmcnt(0)
.Lbfm_h2_\m:
                v_fma_f32       v[16+\m], v12, v36, v[16+\m]
                v_fma_f32       v[16+\m], v13, v37, v[16+\m]
                v_fma_f32       v[16+\m], v14, v38, v[16+\m]
                v_fma_f32       v[16+\m], v15, v39, v[16+\m]
            .endif
        .endif
    .endr

.Lbfm_vec_next:
    s_add_u32       s22, s22, 512
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s24, 1024
    s_addc_u32      s25, s25, 0
    s_add_u32       s16, s16, 256
    s_cmp_lt_u32    s16, s17
    s_cbranch_scc1  .Lbfm_vec_loop

.Lbfm_tail_chk:
    s_cmp_lt_u32    s16, s8
    s_cbranch_scc0  .Lbfm_reduce
    s_branch        .Lbfm_tail_setup

; Fast vectorized K==64 path (32 lanes x 2 BF16 = 1 dword W + overlapped dwordx2 X per token!)
.Lbfm_k64:
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (2 BF16)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (2 FP32)
    s_mov_b32       s20, 0xFFFF0000
    global_load_dword   v4, v1, s[0:1]          ; ALL 64 BF16 weights in 1 load!
    global_load_dwordx2 v[6:7], v2, s[2:3]      ; token 0
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v8, 16, v4
    v_and_b32       v9, s20, v4
    s_mov_b32       s26, s2
    s_mov_b32       s27, s3
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \m > 0
            s_cmp_lt_u32    \m, s11
            s_cbranch_scc0  .Lbfm_reduce
        .endif
        .if (\m & 1) == 0
            .if \m < 15
                s_cmp_lt_u32    (\m + 1), s11
                s_cbranch_scc0  .Lbfm_k64_e_\m
                s_add_u32       s26, s26, s13
                s_addc_u32      s27, s27, 0
                global_load_dwordx2 v[10:11], v2, s[26:27]
.Lbfm_k64_e_\m:
            .endif
            v_fma_f32       v[16+\m], v8, v6, v[16+\m]
            v_fma_f32       v[16+\m], v9, v7, v[16+\m]
            .if \m < 15
                s_waitcnt   vmcnt(0)
            .endif
        .else
            .if \m < 15
                s_cmp_lt_u32    (\m + 1), s11
                s_cbranch_scc0  .Lbfm_k64_o_\m
                s_add_u32       s26, s26, s13
                s_addc_u32      s27, s27, 0
                global_load_dwordx2 v[6:7], v2, s[26:27]
.Lbfm_k64_o_\m:
            .endif
            v_fma_f32       v[16+\m], v8, v10, v[16+\m]
            v_fma_f32       v[16+\m], v9, v11, v[16+\m]
            .if \m < 15
                s_waitcnt   vmcnt(0)
            .endif
        .endif
    .endr
    s_branch        .Lbfm_reduce

.Lbfm_tail_setup:

    ; Hardware OOB buffer SRDs for strict per-token branchless tail (K not multiple of 256)
    s_mov_b32       s20, s0
    s_and_b32       s21, s1, 0xFFFF
    s_lshl_b32      s22, s8, 1                  ; K * 2 B
    s_mov_b32       s23, 0x31014000
    s_mov_b32       s30, s13                    ; K * 4 B (strict per-token OOB!)
    s_mov_b32       s31, 0x31014000

.Lbfm_tail_loop:
    v_add_nc_u32    v1, s16, v0
    v_lshlrev_b32   v2, 1, v1
    v_lshlrev_b32   v3, 2, v1
    buffer_load_ushort v4, v2, s[20:23], 0 offen
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v4, 16, v4
    s_mov_b32       s28, s2
    s_and_b32       s29, s3, 0xFFFF
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_cmp_lt_u32    \m, s11
        s_cbranch_scc0  .Lbfm_tail_next
        buffer_load_dword v5, v3, s[28:31], 0 offen
        s_waitcnt       vmcnt(0)
        v_fma_f32       v[16+\m], v4, v5, v[16+\m]
        s_add_u32       s28, s28, s13
        s_addc_u32      s29, s29, 0
    .endr
.Lbfm_tail_next:
    s_add_u32       s16, s16, 32
    s_cmp_lt_u32    s16, s8
    s_cbranch_scc1  .Lbfm_tail_loop

.Lbfm_reduce:
    ; Zero-LDS RDNA 2 DPP16 Wave32 reduction for active tokens 0..m_cnt-1
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_cmp_lt_u32    \m, s11
        s_cbranch_scc0  .Lbfm_red_done
        v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] row_xmask:4 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] row_xmask:8 row_mask:0xf bank_mask:0xf
        v_permlanex16_b32 v4, v[16+\m], 0, 0
        v_add_f32       v[16+\m], v[16+\m], v4
    .endr
.Lbfm_red_done:

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz .Lbfm_exit

    s_lshl_b32      s19, s12, 2                 ; row * 4 B
    s_mov_b32       s21, 0                      ; bias = 0.0f
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lbfm_store
    s_load_dword    s21, s[4:5], s19
    s_waitcnt       lgkmcnt(0)

.Lbfm_store:
    s_lshl_b32      s20, s9, 2                  ; N * 4 B
    v_mov_b32       v1, s19
    .irp m, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_cmp_lt_u32    \m, s11
        s_cbranch_scc0  .Lbfm_exit
        v_add_f32       v[16+\m], s21, v[16+\m]
        global_store_dword v1, v[16+\m], s[6:7]
        s_add_u32       s6, s6, s20
        s_addc_u32      s7, s7, 0
    .endr

.Lbfm_exit:
    s_endpgm


; ============================================================================
; 13. block_fp8_gemm_lut4_m
;     4-Wave (4-Row/WG) Shared 1 KB LDS LUT OCP FP8 GEMM for M=1..8 tokens!
;     4x fewer LDS LUT builds (128 threads build 256-entry LUT in 2 iters!),
;     double-buffered w_fp8 & scale prefetch, overlapped LDS+x loads, batched reduce!
;
; User SGPR ABI (11): IDENTICAL to block_fp8_gemm_lut_m!
;   s[0:1] = w_fp8_ptr   (uint8_t[N, K])
;   s[2:3] = scale_ptr   (float[ceil(N/128), K/128])
;   s[4:5] = x_ptr       (FP16[M, K])
;   s[6:7] = y_ptr       (FP32[M, N])
;   s8     = K_blocks    (K / 128)
;   s9     = N_dim
;   s10    = M_tokens    (1..8)
; System SGPR: s11 = tgid_x (4-row block 0..(N+3)/4 - 1)
; Launch: vgprs=32, sgprs=32, user_sgprs=11, lds_bytes=1024, needs_tgid_y=false,
;         grid=((N + 3) / 4, 1, 1), block=(128, 1, 1)
; ============================================================================
.globl block_fp8_gemm_lut4_m
.p2align 8
.type block_fp8_gemm_lut4_m,@function

block_fp8_gemm_lut4_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lfp8m4_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfp8m4_exit

    ; All 128 threads cooperatively build 256-entry FP8->FP16 LUT in ONLY 2 iters!
    v_mov_b32       v24, v0
    SPEC_DECODE_FP8 v25, v24, v26, v27
    v_cvt_f16_f32   v25, v25
    v_lshlrev_b32   v26, 2, v24
    ds_write_b32    v26, v25
    v_add_nc_u32    v24, 128, v0
    SPEC_DECODE_FP8 v25, v24, v26, v27
    v_cvt_f16_f32   v25, v25
    v_lshlrev_b32   v26, 2, v24
    ds_write_b32    v26, v25
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Per-wave row = tgid_x * 4 + wave_id; lane = v0 & 31
    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s27, v24                ; wave_id (0..3)
    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s11, s27               ; s11 = row
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lfp8m4_exit

    v_and_b32       v0, 31, v0                  ; local lane (0..31)

    ; 64-bit w_row = w_fp8_ptr + row * K_dim
    s_lshl_b32      s12, s8, 7                  ; K_dim
    s_mul_i32       s14, s11, s12
    s_mul_hi_u32    s15, s11, s12
    s_add_u32       s14, s0, s14
    s_addc_u32      s15, s1, s15

    ; scale_row = scale_ptr + (row >> 7) * K_blocks * 4
    s_lshr_b32      s16, s11, 7
    s_mul_i32       s16, s16, s8
    s_lshl_b32      s16, s16, 2
    s_add_u32       s16, s2, s16
    s_addc_u32      s17, s3, 0

    s_lshl_b32      s13, s12, 1                 ; x token stride = K_dim * 2 B
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (4 FP8)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B (4 FP16)

    ; Prefetch k_blk = 0 w_fp8 (v4) & scale (s20)
    s_load_dword    s20, s[16:17], 0
    global_load_dword v4, v1, s[14:15] slc

    .irp m, 0,1,2,3,4,5,6,7
        v_mov_b32   v[16+\m], 0
    .endr

    s_mov_b32       s18, 0
    s_waitcnt       vmcnt(0) lgkmcnt(0)

.Lfp8m4_k_loop:
    v_and_b32       v24, 0xFF, v4
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v6, v24
    v_bfe_u32       v25, v4, 8, 8
    v_lshlrev_b32   v25, 2, v25
    ds_read_b32     v7, v25
    v_bfe_u32       v26, v4, 16, 8
    v_lshlrev_b32   v26, 2, v26
    ds_read_b32     v28, v26
    v_bfe_u32       v27, v4, 24, 8
    v_lshlrev_b32   v27, 2, v27
    ds_read_b32     v29, v27

    s_mov_b32       s22, s4
    s_mov_b32       s23, s5
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    1, s10
    s_cbranch_scc0  .Lfp8m4_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    2, s10
    s_cbranch_scc0  .Lfp8m4_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    3, s10
    s_cbranch_scc0  .Lfp8m4_g0w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lfp8m4_g0w:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_pack_b32_f16  v6, v6, v7
    v_pack_b32_f16  v7, v28, v29

    ; Prefetch NEXT k_blk w_fp8 (v3) & scale (s21) BEFORE Group 0/1 compute!
    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8m4_g0_dot
    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_lshl_b32      s19, s18, 2
    s_load_dword    s21, s[16:17], s19
    global_load_dword v3, v1, s[14:15] slc

.Lfp8m4_g0_dot:
    .irp m, 0,1,2,3
        s_cmp_lt_u32    \m, s10
        s_cbranch_scc0  .Lfp8m4_k_next
        v_dot2_f32_f16  v24, v6, v[8+2*\m], 0
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[16+\m], v24, s20, v[16+\m]
    .endr

    s_cmp_lt_u32    4, s10
    s_cbranch_scc0  .Lfp8m4_k_next
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[8:9], v2, s[22:23]
    s_cmp_lt_u32    5, s10
    s_cbranch_scc0  .Lfp8m4_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[10:11], v2, s[22:23]
    s_cmp_lt_u32    6, s10
    s_cbranch_scc0  .Lfp8m4_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[12:13], v2, s[22:23]
    s_cmp_lt_u32    7, s10
    s_cbranch_scc0  .Lfp8m4_g1w
    s_add_u32       s22, s22, s13
    s_addc_u32      s23, s23, 0
    global_load_dwordx2 v[14:15], v2, s[22:23]
.Lfp8m4_g1w:
    s_waitcnt       vmcnt(0)
    .irp m, 0,1,2,3
        s_cmp_lt_u32    (4+\m), s10
        s_cbranch_scc0  .Lfp8m4_k_next
        v_dot2_f32_f16  v24, v6, v[8+2*\m], 0
        v_dot2_f32_f16  v24, v7, v[9+2*\m], v24
        v_fma_f32       v[20+\m], v24, s20, v[20+\m]
    .endr

.Lfp8m4_k_next:
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lfp8m4_reduce
    s_add_u32       s4,  s4,  256
    s_addc_u32      s5,  s5,  0
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_mov_b32       v4, v3
    s_mov_b32       s20, s21
    s_branch        .Lfp8m4_k_loop

.Lfp8m4_reduce:
    .irp xm, 1,2,4,8
        .irp m, 0,1,2,3,4,5,6,7
            v_add_f32_dpp   v[16+\m], v[16+\m], v[16+\m] row_xmask:\xm row_mask:0xf bank_mask:0xf
        .endr
    .endr
    .irp m, 0,1,2,3,4,5,6,7
        v_permlanex16_b32 v[24+\m], v[16+\m], 0, 0
        v_add_f32         v[16+\m], v[16+\m], v[24+\m]
    .endr

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s24, vcc_lo
    s_cbranch_execz .Lfp8m4_exit

    s_lshl_b32      s25, s11, 2
    s_lshl_b32      s26, s9,  2
    v_mov_b32       v24, s25
    .irp m, 0,1,2,3,4,5,6,7
        s_cmp_lt_u32    \m, s10
        s_cbranch_scc0  .Lfp8m4_exit
        global_store_dword v24, v[16+\m], s[6:7]
        s_add_u32       s6, s6, s26
        s_addc_u32      s7, s7, 0
    .endr

.Lfp8m4_exit:
    s_endpgm


; ============================================================================
; 14. l2clip_kv_append_fp8_m
;     Fused batched L2Clip(K, D=128) + RMSNorm(V, D=128) + FP8-E4M3 KV append
;     across all M tokens in 1 dispatch! Zero-LDS RDNA 2 DPP16 reductions.
;
; User SGPRs (15):
;   s[0:1]  = k_in_ptr     (FP32[M, num_kv_heads, 128])
;   s[2:3]  = v_in_ptr     (FP32[M, num_kv_heads, 128])
;   s[4:5]  = k_cache_ptr  (uint8_t[num_kv_heads, max_seq, 128])
;   s[6:7]  = v_cache_ptr  (uint8_t[num_kv_heads, max_seq, 128])
;   s[8:9]  = kv_scale_ptr (FP32[num_kv_heads, max_seq, 2])
;   s10     = seq_pos      (base position for m=0)
;   s11     = max_seq      (kv_cap)
;   s12     = num_kv_heads (e.g. 8)
;   s13     = clip_bits    (FP32 bits for K L2-clip; 0 = skip K L2-clip)
;   s14     = flags        (bit 0: is_full_attn [1=no wrap, 0=wrap % max_seq];
;                           bit 1: do_v_rmsnorm [1=apply V RMSNorm, 0=skip])
; System SGPRs (needs_tgid_y=true):
;   s15     = tgid_x       (kv_head 0..num_kv_heads-1)
;   s16     = tgid_y       (token m 0..M-1)
; Launch: vgprs=32, sgprs=32, user_sgprs=15, lds_bytes=0, needs_tgid_y=true,
;         grid=(num_kv_heads, M, 1), block=(32, 1, 1)
; ============================================================================
.macro SPEC_ENCODE_FP8_E4M3 dst, src, t1, t2, t3
    v_min_f32       \t1, 0x43E00000, \src
    v_max_f32       \t1, 0xC3E00000, \t1
    v_and_b32       \t2, 0x80000000, \t1
    v_lshrrev_b32   \t2, 24, \t2
    v_and_b32       \t1, 0x7FFFFFFF, \t1
    v_add_nc_u32    \dst, 0x00080000, \t1
    v_lshrrev_b32   \dst, 20, \dst
    v_sub_nc_u32    \dst, \dst, 960
    v_mul_f32       \t3, 0x44000000, \t1
    v_rndne_f32     \t3, \t3
    v_cvt_u32_f32   \t3, \t3
    v_cmp_gt_u32    vcc_lo, 0x3C800000, \t1
    v_cndmask_b32   \dst, \dst, \t3, vcc_lo
    v_or_b32        \dst, \dst, \t2
.endm

.macro SPEC_DPP_WAVE32_SUM val, tmp
    v_add_f32_dpp   \val, \val, \val quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32       \val, \val, \tmp
.endm

.macro SPEC_DPP_WAVE32_MAX val, tmp
    v_max_f32_dpp   \val, \val, \val quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_max_f32       \val, \val, \tmp
.endm

.globl l2clip_kv_append_fp8_m
.p2align 8
.type l2clip_kv_append_fp8_m,@function

l2clip_kv_append_fp8_m:
    s_cmp_lt_u32    s15, s12
    s_cbranch_scc0  .Llkv_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Llkv_exit

    ; Compute p_m = seq_pos + m (wrap mod max_seq if !(flags & 1))
    s_add_u32       s18, s10, s16
    s_bitcmp1_b32   s14, 0
    s_cbranch_scc1  .Llkv_full_chk
    ; Power-of-2 fast wrap, else subtract loop
    s_sub_u32       s19, s11, 1
    s_and_b32       s20, s11, s19
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc0  .Llkv_mod_loop
    s_and_b32       s18, s18, s19
    s_branch        .Llkv_pos_ok
.Llkv_mod_loop:
    s_cmp_lt_u32    s18, s11
    s_cbranch_scc1  .Llkv_pos_ok
    s_sub_u32       s18, s18, s11
    s_branch        .Llkv_mod_loop
.Llkv_full_chk:
    s_cmp_lt_u32    s18, s11
    s_cbranch_scc0  .Llkv_exit

.Llkv_pos_ok:
    ; Input byte offset = (m * num_kv_heads + kv_head) * 512 B
    s_mul_i32       s17, s16, s12
    s_add_u32       s17, s17, s15
    s_lshl_b32      s17, s17, 9
    s_add_u32       s0, s0, s17
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s17
    s_addc_u32      s3, s3, 0

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (4 FP32s)
    global_load_dwordx4 v[4:7],  v1, s[0:1]     ; K[lane*4..+3]
    global_load_dwordx4 v[8:11], v1, s[2:3]     ; V[lane*4..+3]
    s_waitcnt       vmcnt(0)

    ; --- Optional K L2-Clip (clip_bits != 0) ---
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Llkv_v_norm
    v_mul_f32       v12, v4, v4
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    SPEC_DPP_WAVE32_SUM v12, v13
    v_sqrt_f32      v12, v12
    v_add_f32       v12, 0x358637BD, v12        ; + 1e-6f
    v_rcp_f32       v12, v12
    v_mul_f32       v12, s13, v12
    v_min_f32       v12, 1.0, v12
    v_mul_f32       v4, v4, v12
    v_mul_f32       v5, v5, v12
    v_mul_f32       v6, v6, v12
    v_mul_f32       v7, v7, v12

.Llkv_v_norm:
    ; --- Optional V RMSNorm (flags & 2) ---
    s_bitcmp1_b32   s14, 1
    s_cbranch_scc0  .Llkv_quant
    v_mul_f32       v13, v8, v8
    v_fma_f32       v13, v9, v9, v13
    v_fma_f32       v13, v10, v10, v13
    v_fma_f32       v13, v11, v11, v13
    SPEC_DPP_WAVE32_SUM v13, v14
    v_mul_f32       v13, 0x3C000000, v13        ; * (1 / 128.0)
    v_add_f32       v13, 0x358637BD, v13        ; + 1e-6f
    v_rsq_f32       v13, v13
    v_mul_f32       v8,  v8,  v13
    v_mul_f32       v9,  v9,  v13
    v_mul_f32       v10, v10, v13
    v_mul_f32       v11, v11, v13

.Llkv_quant:
    ; --- Compute K & V amax and scales ---
    v_and_b32       v12, 0x7FFFFFFF, v4
    v_and_b32       v13, 0x7FFFFFFF, v5
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v6
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v7
    v_max_f32       v12, v12, v13
    SPEC_DPP_WAVE32_MAX v12, v13

    s_mov_b32       s21, 0x3B124925             ; 1.0f / 448.0f
    s_mov_b32       s22, 0x2B8CBCCC             ; 1e-12f floor
    v_mul_f32       v12, s21, v12
    v_max_f32       v12, s22, v12               ; v12 = k_scale
    v_rcp_f32       v14, v12                    ; v14 = inv_k_scale

    v_and_b32       v13, 0x7FFFFFFF, v8
    v_and_b32       v15, 0x7FFFFFFF, v9
    v_max_f32       v13, v13, v15
    v_and_b32       v15, 0x7FFFFFFF, v10
    v_max_f32       v13, v13, v15
    v_and_b32       v15, 0x7FFFFFFF, v11
    v_max_f32       v13, v13, v15
    SPEC_DPP_WAVE32_MAX v13, v15

    v_mul_f32       v13, s21, v13
    v_max_f32       v13, s22, v13               ; v13 = v_scale
    v_rcp_f32       v15, v13                    ; v15 = inv_v_scale

    ; --- Quantize 4 K floats -> packed uint32 in v16 ---
    v_mul_f32       v4, v4, v14
    v_mul_f32       v5, v5, v14
    v_mul_f32       v6, v6, v14
    v_mul_f32       v7, v7, v14
    SPEC_ENCODE_FP8_E4M3 v16, v4, v20, v21, v22
    SPEC_ENCODE_FP8_E4M3 v17, v5, v20, v21, v22
    v_lshlrev_b32   v17, 8, v17
    v_or_b32        v16, v16, v17
    SPEC_ENCODE_FP8_E4M3 v17, v6, v20, v21, v22
    v_lshlrev_b32   v17, 16, v17
    v_or_b32        v16, v16, v17
    SPEC_ENCODE_FP8_E4M3 v17, v7, v20, v21, v22
    v_lshlrev_b32   v17, 24, v17
    v_or_b32        v16, v16, v17

    ; --- Quantize 4 V floats -> packed uint32 in v18 ---
    v_mul_f32       v8,  v8,  v15
    v_mul_f32       v9,  v9,  v15
    v_mul_f32       v10, v10, v15
    v_mul_f32       v11, v11, v15
    SPEC_ENCODE_FP8_E4M3 v18, v8,  v20, v21, v22
    SPEC_ENCODE_FP8_E4M3 v19, v9,  v20, v21, v22
    v_lshlrev_b32   v19, 8, v19
    v_or_b32        v18, v18, v19
    SPEC_ENCODE_FP8_E4M3 v19, v10, v20, v21, v22
    v_lshlrev_b32   v19, 16, v19
    v_or_b32        v18, v18, v19
    SPEC_ENCODE_FP8_E4M3 v19, v11, v20, v21, v22
    v_lshlrev_b32   v19, 24, v19
    v_or_b32        v18, v18, v19

    ; --- Store 4 K bytes and 4 V bytes at (kv_head * max_seq + p_m) * 128 + lane * 4 ---
    s_mul_i32       s17, s15, s11               ; kv_head * max_seq
    s_add_u32       s17, s17, s18               ; token_slot = kv_head * max_seq + p_m
    s_lshl_b32      s19, s17, 7                 ; token_slot * 128 B
    s_add_u32       s4, s4, s19
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s19
    s_addc_u32      s7, s7, 0

    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B
    global_store_dword v2, v16, s[4:5]
    global_store_dword v2, v18, s[6:7]

    ; --- Lane 0 stores (k_scale, v_scale) at kv_scale[token_slot * 8 B] ---
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s23, vcc_lo
    s_lshl_b32      s19, s17, 3                 ; token_slot * 8 B
    s_add_u32       s8, s8, s19
    s_addc_u32      s9, s9, 0
    v_mov_b32       v2, 0
    global_store_dwordx2 v2, v[12:13], s[8:9]
    s_or_b32        exec_lo, exec_lo, s23

.Llkv_exit:
    s_endpgm


; ============================================================================
; 15. moe_group_route_128_m
;     P2 128-Bin Expert Histogram Grouper for M <= 128 Streaming Linear Prefill!
;     Reads router_idx[M * 8] (eids in 0..127, skips 0xFFFFFFFF sentinels) and
;     emits compacted 16-token groups in group_meta16[max_groups, 32] (128 B/group):
;       group_meta16[u*32 + 0]      = eid (0..127)
;       group_meta16[u*32 + 1]      = count (0..16; 0 = unused group -> instant exit)
;       group_meta16[u*32 + 4..19]  = tok_slot[0..count-1] (each = m*8 + slot)
;     Max groups for M<=128 (<=1024 pairs, 128 experts, <=16/group):
;       max_groups = min(M*8, 128 + (M*8)/16) <= 192 (pass max_groups in s5!)
;
; User SGPRs (6):
;   s[0:1] = router_idx_va    (uint32_t[M * 8])
;   s[2:3] = group_meta16_va  (uint32_t[max_groups, 32], 128 B/group)
;   s4     = M                (1..128)
;   s5     = max_groups       (<= 256, e.g. min(M*8, 128 + M/2))
; System SGPR: s6 = tgid_x (unused)
; Launch: vgprs=32, sgprs=32, user_sgprs=6, lds_bytes=1536,
;         grid=(1, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl moe_group_route_128_m
.p2align 8
.type moe_group_route_128_m,@function

; ============================================================================
; moe_group_route_128_m (v2: Wave32 Parallel LDS Histogram + DPP16 Prefix Sum)
;   Eliminates the 1024-iteration single-lane serial loop (~20-30x faster!):
;   LDS (1536 B exact):
;     [0..511]     exp_cnt[128]      (uint32_t, atomic histogram)
;     [512..1023]  exp_grp_base[128] (uint32_t, exclusive prefix sum of ceil(cnt/16))
;     [1024..1535] exp_pos[128]      (uint32_t, atomic scatter cursor)
;   Output: IDENTICAL group_meta16[max_groups, 32] (128 B/group: [0]=eid, [1]=count,
;           [4..19]=tok_slot[0..15]), packed contiguously by expert with minimal groups!
;   Launch: vgprs<=32, sgprs<=32, user_sgprs=6, lds_bytes=1536, grid=(1,1,1), block=(32,1,1)
; ============================================================================
moe_group_route_128_m:
    s_and_b32       s22, s4, 0x40000000         ; Wave-3: emit PKT3_COND_EXEC flags @ +0x24000/+0x24040 if bit 30 set
    s_and_b32       s4,  s4, 0x3FFFFFFF
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lmgr128_exit
    s_lshl_b32      s7, s4, 3                   ; total = M * 8

    ; Phase 1: Zero LDS exp_cnt[0..127] (0..511) & exp_pos[0..127] (1024..1535) in parallel
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (0..124)
    v_mov_b32       v2, 0
    .irp off, 0,128,256,384,1024,1152,1280,1408
        ds_write_b32 v1, v2 offset:\off
    .endr
    s_waitcnt       lgkmcnt(0)

    ; Phase 2: Wave32 parallel LDS histogram over router_idx[0..total-1] (32 slots/iter!)
    v_mov_b32       v2, 1                       ; atomic add operand = 1
    s_mov_b32       s8, 0                       ; base = 0
.Lmgr128_hist:
    v_add_nc_u32    v3, s8, v0                  ; ts = base + lane
    v_cmp_lt_u32    vcc_lo, v3, s7
    s_and_saveexec_b32 s10, vcc_lo
    v_lshlrev_b32   v4, 2, v3
    global_load_dword v5, v4, s[0:1]
    s_waitcnt       vmcnt(0)
    v_cmp_ne_u32    vcc_lo, -1, v5              ; skip P3 --turbo-topk sentinel (-1)
    s_and_saveexec_b32 s11, vcc_lo
    v_and_b32       v5, 127, v5
    v_lshlrev_b32   v5, 2, v5
    ds_add_u32      v5, v2 offset:0             ; exp_cnt[eid]++
    s_or_b32        exec_lo, exec_lo, s11
    s_or_b32        exec_lo, exec_lo, s10
    s_add_u32       s8, s8, 32
    s_cmp_lt_u32    s8, s7
    s_cbranch_scc1  .Lmgr128_hist
    s_waitcnt       lgkmcnt(0)

    ; Check bit 31 of s5: 1 = Hybrid 16/64 routing (small[0..127] @ +0, big[0..max_big-1] @ +16384)
    s_bitcmp1_b32   s5, 31
    s_cbranch_scc1  .Lmgr128_hybrid

    ; Phase 3: Wave32 parallel DPP16 prefix sum over 4 chunks of 32 experts + emit headers!
    s_mov_b32       s9, 0                       ; num_groups = 0 (running prefix)
    s_mov_b32       s12, 0                      ; chunk_base = 0, 32, 64, 96
.Lmgr128_scan:
    v_add_nc_u32    v12, s12, v0                ; eid = chunk_base + lane
    v_lshlrev_b32   v3, 2, v12                  ; eid * 4 B
    ds_read_b32     v4, v3 offset:0             ; cnt = exp_cnt[eid]
    s_waitcnt       lgkmcnt(0)

    ; n_grps = (cnt + 15) >> 4 (0 if cnt==0, 1 if 1..16, 2 if 17..32, ...)
    v_add_nc_u32    v5, 15, v4
    v_lshrrev_b32   v5, 4, v5                   ; v5 = n_grps

    ; Inclusive prefix sum of v5 across 32 lanes via DPP16 row_shr + lane-15 broadcast!
    v_mov_b32       v6, v5
    v_add_nc_u32_dpp v6, v6, v6 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_readlane_b32  s13, v6, 15                 ; sum of lanes 0..15
    v_cmp_ge_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v6, s13, v6
    s_or_b32        exec_lo, exec_lo, s10

    ; Exclusive base for each expert: g_base = running_num_groups + (v6 - v5)
    v_sub_nc_u32    v7, v6, v5
    v_add_nc_u32    v7, s9, v7                  ; v7 = exp_grp_base[eid]
    ds_write_b32    v3, v7 offset:512

    ; Advance running_num_groups += sum of all 32 experts in this chunk (lane 31 of v6)
    v_readlane_b32  s14, v6, 31
    s_add_u32       s9, s9, s14

    ; Emit headers (eid, count) in parallel for g = 0, 1, ... while any lane has g < n_grps
    v_mov_b32       v8, 0                       ; g = 0
.Lmgr128_hdr:
    v_cmp_lt_u32    vcc_lo, v8, v5
    s_cbranch_vccz  .Lmgr128_hdr_done
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v9, v7, v8                  ; u = g_base + g
    v_cmp_lt_u32    vcc_lo, v9, s5              ; safety guard: u < max_groups
    s_and_saveexec_b32 s11, vcc_lo
    v_lshlrev_b32   v10, 4, v8                  ; g * 16
    v_sub_nc_u32    v10, v4, v10                ; rem = cnt - g * 16
    v_min_u32       v13, 16, v10                ; count = min(16, rem)
    v_lshlrev_b32   v9, 7, v9                   ; u * 128 B
    ; global_store_dwordx2 expects contiguous v[12:13] = (eid, count)!
    global_store_dwordx2 v9, v[12:13], s[2:3]
    s_or_b32        exec_lo, exec_lo, s11
    s_or_b32        exec_lo, exec_lo, s10
    v_add_nc_u32    v8, 1, v8
    s_branch        .Lmgr128_hdr

.Lmgr128_hdr_done:
    s_add_u32       s12, s12, 32
    s_cmp_lt_u32    s12, 128
    s_cbranch_scc1  .Lmgr128_scan
    s_waitcnt       lgkmcnt(0)

    ; Phase 4: Wave32 parallel scatter of ts into group_meta16[u].tok_slot[pos & 15]
    s_mov_b32       s8, 0
.Lmgr128_scat:
    v_add_nc_u32    v3, s8, v0                  ; ts = base + lane
    v_cmp_lt_u32    vcc_lo, v3, s7
    s_and_saveexec_b32 s10, vcc_lo
    v_lshlrev_b32   v4, 2, v3
    global_load_dword v5, v4, s[0:1]
    s_waitcnt       vmcnt(0)
    v_cmp_ne_u32    vcc_lo, -1, v5
    s_and_saveexec_b32 s11, vcc_lo
    v_and_b32       v5, 127, v5
    v_lshlrev_b32   v5, 2, v5
    ds_add_rtn_u32  v6, v5, v2 offset:1024      ; pos = exp_pos[eid]++
    ds_read_b32     v7, v5 offset:512           ; g_base = exp_grp_base[eid]
    s_waitcnt       lgkmcnt(0)
    v_lshrrev_b32   v8, 4, v6                   ; pos >> 4
    v_add_nc_u32    v7, v7, v8                  ; u = g_base + (pos >> 4)
    v_cmp_lt_u32    vcc_lo, v7, s5              ; u < max_groups
    s_and_saveexec_b32 s15, vcc_lo
    v_and_b32       v6, 15, v6                  ; c = pos & 15
    v_lshlrev_b32   v7, 7, v7                   ; u * 128
    v_lshlrev_b32   v6, 2, v6                   ; c * 4
    v_add_nc_u32    v7, v7, v6
    global_store_dword v7, v3, s[2:3] offset:16 ; group_meta16[u].tok_slot[c] = ts
    s_or_b32        exec_lo, exec_lo, s15
    s_or_b32        exec_lo, exec_lo, s11
    s_or_b32        exec_lo, exec_lo, s10
    s_add_u32       s8, s8, 32
    s_cmp_lt_u32    s8, s7
    s_cbranch_scc1  .Lmgr128_scat

    ; Phase 5: Emit optional PKT3_COND_EXEC flag + zero-count tail for unused groups
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc1  .Lmgr128_no_cond_std
    s_lshr_b32      s23, s5, 1                  ; half = max_groups / 2
    s_cmp_gt_u32    s9, s23
    s_cselect_b32   s23, 1, 0
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v4, 0x24000
    v_mov_b32       v5, 0
    global_store_dword v4, v5, s[2:3]           ; cond_has_big = 0
    v_mov_b32       v4, 0x24040
    v_mov_b32       v5, s23
    global_store_dword v4, v5, s[2:3]           ; cond_has_upper = (num_groups > max_groups/2)
    s_or_b32        exec_lo, exec_lo, s18
.Lmgr128_no_cond_std:
    v_mov_b32       v3, 0
.Lmgr128_zloop:
    s_cmp_lt_u32    s9, s5
    s_cbranch_scc0  .Lmgr128_exit
    v_add_nc_u32    v4, s9, v0
    v_cmp_lt_u32    vcc_lo, v4, s5
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v5, 7, v4
    global_store_dword v5, v3, s[2:3] offset:4  ; count = 0
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s9, s9, 32
    s_branch        .Lmgr128_zloop

.Lmgr128_exit:
    s_endpgm

; ---- Hybrid 16/64 Routing Mode (s5 & 0x80000000):
;   small_meta[0..127]     @ s[2:3] + 0     (128 B/group, experts with 1 <= cnt <= 16)
;   big_meta[0..max_big-1] @ s[2:3] + 16384 (512 B/group, experts with cnt >= 17, chunks <= 64)
;   LDS[512..1023] exp_grp_base[eid] = small_u (bit 31 = 0) or (big_u | 0x80000000) (bit 31 = 1) ----
.Lmgr128_hybrid:
    s_and_b32       s5, s5, 0x7FFFFFFF          ; max_big (32 for M<=64, 64 for M<=128)
    s_add_u32       s20, s2, 16384
    s_addc_u32      s21, s3, 0                  ; s[20:21] = big_meta_va
    s_mov_b32       s9, 0                       ; num_small
    s_mov_b32       s16, 0                      ; num_big
    s_mov_b32       s12, 0                      ; chunk_base = 0, 32, 64, 96
.Lmgr128_hyb_scan:
    v_add_nc_u32    v12, s12, v0                ; eid
    v_lshlrev_b32   v3, 2, v12                  ; eid * 4 B
    ds_read_b32     v4, v3 offset:0             ; cnt = exp_cnt[eid]
    s_waitcnt       lgkmcnt(0)

    ; Small indicator: (cnt >= 1 && cnt <= 16) ? 1 : 0 -> v5
    v_cmp_gt_u32    vcc_lo, v4, 0
    v_cmp_le_u32    s10, v4, 16
    s_and_b32       vcc_lo, vcc_lo, s10
    v_cndmask_b32   v5, 0, 1, vcc_lo            ; v5 = is_small (0 or 1)

    ; Big group count: (cnt >= 17) ? ((cnt + 63) >> 6) : 0 -> v14
    v_add_nc_u32    v14, 63, v4
    v_lshrrev_b32   v14, 6, v14
    v_cmp_gt_u32    vcc_lo, v4, 16
    v_cndmask_b32   v14, 0, v14, vcc_lo         ; v14 = n_big_grps

    ; DPP16 inclusive prefix sum of v5 (small) -> v6
    v_mov_b32       v6, v5
    v_add_nc_u32_dpp v6, v6, v6 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v6, v6, v6 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_readlane_b32  s13, v6, 15
    v_cmp_ge_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v6, s13, v6
    s_or_b32        exec_lo, exec_lo, s10

    ; DPP16 inclusive prefix sum of v14 (big) -> v15
    v_mov_b32       v15, v14
    v_add_nc_u32_dpp v15, v15, v15 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v15, v15, v15 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v15, v15, v15 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_nc_u32_dpp v15, v15, v15 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_readlane_b32  s13, v15, 15
    v_cmp_ge_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v15, s13, v15
    s_or_b32        exec_lo, exec_lo, s10

    ; Exclusive bases: v7 = small_base, v16 = big_base
    v_sub_nc_u32    v7, v6, v5
    v_add_nc_u32    v7, s9, v7                  ; small_u
    v_sub_nc_u32    v16, v15, v14
    v_add_nc_u32    v16, s16, v16               ; big_u_base
    v_or_b32        v17, 0x80000000, v16        ; tagged big_u_base
    v_cmp_gt_u32    vcc_lo, v4, 16
    v_cndmask_b32   v17, v7, v17, vcc_lo
    ds_write_b32    v3, v17 offset:512          ; exp_grp_base[eid]

    ; Advance num_small & num_big
    v_readlane_b32  s14, v6, 31
    s_add_u32       s9, s9, s14
    v_readlane_b32  s14, v15, 31
    s_add_u32       s16, s16, s14

    ; Emit small headers (eid=v12, count=v4) for lanes with v5 == 1
    v_cmp_ne_u32    vcc_lo, 0, v5
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz .Lmgr128_hyb_sm_done
    v_mov_b32       v13, v4
    v_lshlrev_b32   v9, 7, v7                   ; small_u * 128 B
    global_store_dwordx2 v9, v[12:13], s[2:3]
.Lmgr128_hyb_sm_done:
    s_or_b32        exec_lo, exec_lo, s10

    ; Emit big headers (eid=v12, count=min(64, cnt - g*64)) for g < v14
    v_mov_b32       v8, 0
.Lmgr128_hyb_bhdr:
    v_cmp_lt_u32    vcc_lo, v8, v14
    s_cbranch_vccz  .Lmgr128_hyb_bhdr_done
    s_and_saveexec_b32 s10, vcc_lo
    v_add_nc_u32    v9, v16, v8                 ; u_bg = big_u_base + g
    v_cmp_lt_u32    vcc_lo, v9, s5              ; u_bg < max_big
    s_and_saveexec_b32 s11, vcc_lo
    v_lshlrev_b32   v10, 6, v8                  ; g * 64
    v_sub_nc_u32    v10, v4, v10                ; rem
    v_min_u32       v13, 64, v10                ; count = min(64, rem)
    v_lshlrev_b32   v9, 9, v9                   ; u_bg * 512 B
    global_store_dwordx2 v9, v[12:13], s[20:21]
    s_or_b32        exec_lo, exec_lo, s11
    s_or_b32        exec_lo, exec_lo, s10
    v_add_nc_u32    v8, 1, v8
    s_branch        .Lmgr128_hyb_bhdr

.Lmgr128_hyb_bhdr_done:
    s_add_u32       s12, s12, 32
    s_cmp_lt_u32    s12, 128
    s_cbranch_scc1  .Lmgr128_hyb_scan
    s_waitcnt       lgkmcnt(0)

    ; Phase 4 (Hybrid): Parallel scatter into small_meta (bit31==0) or big_meta (bit31==1)
    s_mov_b32       s8, 0
.Lmgr128_hyb_scat:
    v_add_nc_u32    v3, s8, v0                  ; ts
    v_cmp_lt_u32    vcc_lo, v3, s7
    s_and_saveexec_b32 s10, vcc_lo
    v_lshlrev_b32   v4, 2, v3
    global_load_dword v5, v4, s[0:1]
    s_waitcnt       vmcnt(0)
    v_cmp_ne_u32    vcc_lo, -1, v5
    s_and_saveexec_b32 s11, vcc_lo
    v_and_b32       v5, 127, v5
    v_lshlrev_b32   v5, 2, v5
    ds_add_rtn_u32  v6, v5, v2 offset:1024      ; pos = exp_pos[eid]++
    ds_read_b32     v7, v5 offset:512           ; gb = exp_grp_base[eid]
    s_waitcnt       lgkmcnt(0)
    ; Branchless split: small lanes (bit 31 == 0) vs big lanes (bit 31 == 1)
    v_and_b32       v8, 0x80000000, v7
    v_cmp_eq_u32    vcc_lo, 0, v8               ; small lanes
    s_and_saveexec_b32 s15, vcc_lo
    s_cbranch_execz .Lmgr128_hyb_sc_bg
    v_lshlrev_b32   v9, 7, v7                   ; small_u * 128
    v_lshlrev_b32   v10, 2, v6                  ; pos * 4 (pos < 16)
    v_add_nc_u32    v9, v9, v10
    global_store_dword v9, v3, s[2:3] offset:16
.Lmgr128_hyb_sc_bg:
    ; Flip exec to big lanes: exec = s15 & ~exec
    s_andn2_b32     exec_lo, s15, exec_lo
    s_cbranch_execz .Lmgr128_hyb_sc_done
    v_and_b32       v7, 0x7FFFFFFF, v7          ; big_u_base
    v_lshrrev_b32   v8, 6, v6                   ; pos >> 6
    v_add_nc_u32    v7, v7, v8                  ; u_bg
    v_cmp_lt_u32    vcc_lo, v7, s5
    s_and_saveexec_b32 s17, vcc_lo
    v_and_b32       v6, 63, v6                  ; c = pos & 63
    v_lshlrev_b32   v7, 9, v7                   ; u_bg * 512
    v_lshlrev_b32   v6, 2, v6                   ; c * 4
    v_add_nc_u32    v7, v7, v6
    global_store_dword v7, v3, s[20:21] offset:16
    s_or_b32        exec_lo, exec_lo, s17
.Lmgr128_hyb_sc_done:
    s_or_b32        exec_lo, exec_lo, s15
    s_or_b32        exec_lo, exec_lo, s11
    s_or_b32        exec_lo, exec_lo, s10
    s_add_u32       s8, s8, 32
    s_cmp_lt_u32    s8, s7
    s_cbranch_scc1  .Lmgr128_hyb_scat

    ; Phase 5 (Hybrid): Emit optional PKT3_COND_EXEC flags + zero-count tails
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc1  .Lmgr128_no_cond_hyb
    s_cmp_gt_u32    s16, 0                      ; num_big > 0 ?
    s_cselect_b32   s23, 1, 0
    s_cmp_gt_u32    s9, 64                      ; num_small > 64 ?
    s_cselect_b32   s17, 1, 0
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v4, 0x24000
    v_mov_b32       v5, s23
    global_store_dword v4, v5, s[2:3]           ; cond_has_big @ +0x24000
    v_mov_b32       v4, 0x24040
    v_mov_b32       v5, s17
    global_store_dword v4, v5, s[2:3]           ; cond_has_small_hi @ +0x24040
    s_or_b32        exec_lo, exec_lo, s18
.Lmgr128_no_cond_hyb:
    v_mov_b32       v3, 0
.Lmgr128_hyb_zsm:
    s_cmp_lt_u32    s9, 128
    s_cbranch_scc0  .Lmgr128_hyb_zbg
    v_add_nc_u32    v4, s9, v0
    v_cmp_lt_u32    vcc_lo, v4, 128
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v5, 7, v4
    global_store_dword v5, v3, s[2:3] offset:4
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s9, s9, 32
    s_branch        .Lmgr128_hyb_zsm

.Lmgr128_hyb_zbg:
    s_cmp_lt_u32    s16, s5
    s_cbranch_scc0  .Lmgr128_exit
    v_add_nc_u32    v4, s16, v0
    v_cmp_lt_u32    vcc_lo, v4, s5
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v5, 9, v4
    global_store_dword v5, v3, s[20:21] offset:4
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s16, s16, 32
    s_branch        .Lmgr128_hyb_zbg


; ============================================================================
; 16. exl3_trellis_gemm_grouped16_m
;     P2 Bucketed 16-Token Grouped EXL3 MoE GEMM for M=32..128 Streaming Prefill!
;     Reads group_meta16[u] emitted by moe_group_route_128_m (128 B/group):
;       - count == 0: instant s_endpgm
;       - count == 1..4:  4-token register reuse
;       - count == 5..8:  8-token register reuse
;       - count == 9..16: 16-token register reuse (decodes EXL3 trellis ONCE
;         and multiplies ALL 16 tokens in registers -> 2x fewer MCG decodes!)
;     Supports BOTH FP32 x_rot (default) and packed FP16 x_rot (s10 | 0x80000000)!
;
; User SGPRs (11):
;   s[0:1] = expert_ptrs_va   (uint64_t[128])
;   s[2:3] = group_meta16_va  (uint32_t[max_groups, 32], from moe_group_route_128_m)
;   s[4:5] = x_rot_va         (FP32 or FP16 [M*8, K])
;   s[6:7] = y_pre_va         (FP32[M*8, N])
;   s8     = K_tiles          (K / 16)
;   s9     = N_tiles          (N / 16)
;   s10    = k_bits           (2 or 3; bit 31 = x_is_f16)
; System SGPRs (needs_tgid_y=true):
;   s11    = tgid_x           (n_tile 0..N_tiles-1)
;   s12    = tgid_y           (group u 0..max_groups-1)
; Launch: vgprs=96, sgprs=64, user_sgprs=11, lds_bytes=0, needs_tgid_y=true,
;         grid=(N_tiles, max_groups, 1), block=(32, 1, 1)
; ============================================================================
.macro DOT16_TOKENS abase, xbase, w_pk
    .irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_dot2_f32_f16 v[\abase+\i], \w_pk, v[\xbase+\i], v[\abase+\i]
    .endr
.endm

; Load count (1..16) tokens' x_rot into v[48:63] (hi = r3,r2) & v[64:79] (lo = r1,r0)
; Works for both FP16 (1 burst, 0 cvt!) and FP32 (2 batches of 4, cvt_pkrtz).
.macro GRP16_LOAD_X_RANGE t_start, t_end
    .if \t_start == 0
        s_cmp_eq_u32    s25, 0
        s_cbranch_scc1  111f
        ; FP16 path: load all tokens in [0..t_end-1] directly into v[64..] (lo) & v[48..] (hi)!
        .irp t, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
            .if \t < \t_end
                .if \t >= 1
                    s_cmp_lt_u32 \t, s15
                    s_cbranch_scc0 112f
                .endif
                s_add_u32       s26, s4, s[48+\t]
                s_addc_u32      s27, s5, 0
                global_load_dword v[64+\t], v5, s[26:27]
                global_load_dword v[48+\t], v6, s[26:27]
            .endif
        .endr
112:    s_waitcnt       vmcnt(0)
        s_branch        119f
111:
        ; FP32 fallback path: load 1 token at a time into scratch v[12:15] (keeps max VGPR <= 80!)
        .irp blk, 0,4,8,12
            .if \blk < \t_end
                s_cmp_lt_u32    \blk, s15
                s_cbranch_scc0  119f
                .irp j, 0,1,2,3
                    s_cmp_lt_u32 (\blk+\j), s15
                    s_cbranch_scc0 119f
                    s_add_u32       s26, s4, s[48+\blk+\j]
                    s_addc_u32      s27, s5, 0
                    global_load_dwordx2 v[12:13], v5, s[26:27]
                    global_load_dwordx2 v[14:15], v6, s[26:27]
                    s_waitcnt       vmcnt(0)
                    v_cvt_pkrtz_f16_f32 v[64+\blk+\j], v12, v13
                    v_cvt_pkrtz_f16_f32 v[48+\blk+\j], v14, v15
                .endr
            .endif
        .endr
119:
    .endif
.endm

.macro GRP16_COMPUTE_K3 ntok
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1,  v11, v10, v2
    v_lshrrev_b32   v12, v2,  v11
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    32, 48, v15
    .elseif \ntok == 8
        DOT8_TOKENS     32, 48, v15
    .else
        GRP_DOT4_TOKENS 32, 48, v15
    .endif
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 9, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    32, 64, v15
    .elseif \ntok == 8
        DOT8_TOKENS     32, 64, v15
    .else
        GRP_DOT4_TOKENS 32, 64, v15
    .endif
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 15, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    16, 48, v15
    .elseif \ntok == 8
        DOT8_TOKENS     16, 48, v15
    .else
        GRP_DOT4_TOKENS 16, 48, v15
    .endif
    v_alignbit_b32  v12, v12, v1, 18
    v_and_b32       v14, 0xFFFF, v12
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v12, 3, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    16, 64, v15
    .elseif \ntok == 8
        DOT8_TOKENS     16, 64, v15
    .else
        GRP_DOT4_TOKENS 16, 64, v15
    .endif
    s_setprio       0
.endm

.macro GRP16_COMPUTE_K2 ntok
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    v_and_b32       v14, 0xFFFF, v1
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 2, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    32, 48, v15
    .elseif \ntok == 8
        DOT8_TOKENS     32, 48, v15
    .else
        GRP_DOT4_TOKENS 32, 48, v15
    .endif
    v_bfe_u32       v14, v1, 4, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 6, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    32, 64, v15
    .elseif \ntok == 8
        DOT8_TOKENS     32, 64, v15
    .else
        GRP_DOT4_TOKENS 32, 64, v15
    .endif
    v_bfe_u32       v14, v1, 8, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 10, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    16, 48, v15
    .elseif \ntok == 8
        DOT8_TOKENS     16, 48, v15
    .else
        GRP_DOT4_TOKENS 16, 48, v15
    .endif
    v_bfe_u32       v14, v1, 12, 16
    SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
    v_bfe_u32       v14, v1, 14, 16
    SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
    v_pack_b32_f16  v15, v10, v15
    .if \ntok == 16
        DOT16_TOKENS    16, 64, v15
    .elseif \ntok == 8
        DOT8_TOKENS     16, 64, v15
    .else
        GRP_DOT4_TOKENS 16, 64, v15
    .endif
    s_setprio       0
.endm

; Zero-copy 3-buffer software-pipelined FP16 X+trellis macros for grouped16_m (buckets 16/8/4/2/1)!
.macro GRP16_LOAD_F16_HALF base_v, voff, ntok
    .irp t, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        .if \t < \ntok
            .if (\t >= 1) && (\ntok > 2)
                s_cmp_lt_u32 \t, s15
                s_cbranch_scc0 131f
            .endif
            s_add_u32       s26, s4, s[48+\t]
            s_addc_u32      s27, s5, 0
            global_load_dword v[\base_v+\t], \voff, s[26:27]
        .endif
    .endr
131:
.endm

.macro GRP16_DOT_N ntok, abase, xbase, w_pk
    .if \ntok == 16
        DOT16_TOKENS    \abase, \xbase, \w_pk
    .elseif \ntok == 8
        DOT8_TOKENS     \abase, \xbase, \w_pk
    .elseif \ntok == 4
        GRP_DOT4_TOKENS \abase, \xbase, \w_pk
    .elseif \ntok == 2
        GRP_DOT2_TOKENS \abase, \xbase, \w_pk
    .else
        GRP_DOT1_TOKENS \abase, \xbase, \w_pk
    .endif
.endm

.macro GRP16_PIPE_PHASE kbits, ntok, hi_v, lo_v, free_v, red_lbl
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  132f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    GRP16_LOAD_F16_HALF \free_v, v6, \ntok
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        133f
132: s_waitcnt      lgkmcnt(0)
133:
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    .if \kbits == 3
        v_lshrrev_b32 v12, v2, v11
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \hi_v, v15
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 9, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \lo_v, v15
        v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 15, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \hi_v, v15
        ; \hi_v is now DEAD -> prefetch NEXT x_lo directly into \hi_v behind Pair 3!
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 134f
        GRP16_LOAD_F16_HALF \hi_v, v5, \ntok
134:    v_alignbit_b32 v12, v12, v1, 18
        v_and_b32   v14, 0xFFFF, v12
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v12, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \lo_v, v15
    .else
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 2, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \hi_v, v15
        v_bfe_u32   v14, v1, 4, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \lo_v, v15
        v_bfe_u32   v14, v1, 8, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 10, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \hi_v, v15
        ; \hi_v is now DEAD -> prefetch NEXT x_lo directly into \hi_v behind Pair 3!
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 135f
        GRP16_LOAD_F16_HALF \hi_v, v5, \ntok
135:    v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 14, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \lo_v, v15
    .endif
    s_setprio       0
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc0  \red_lbl
.endm

.macro GRP16_PIPE_PHASE_2BUF kbits, ntok, hi_v, lo_v, red_lbl
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  142f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    s_waitcnt       lgkmcnt(0)
    global_load_dword v8, v7, s[0:1] slc
    s_branch        143f
142: s_waitcnt      lgkmcnt(0)
143:
    s_setprio       PRIO_COMPUTE
    v_alignbit_b32  v1, v11, v10, v2
    .if \kbits == 3
        v_lshrrev_b32 v12, v2, v11
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \hi_v, v15
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 9, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \lo_v, v15
        v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 15, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \hi_v, v15
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 144f
        GRP16_LOAD_F16_HALF \hi_v, v6, \ntok
144:    v_alignbit_b32 v12, v12, v1, 18
        v_and_b32   v14, 0xFFFF, v12
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v12, 3, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \lo_v, v15
    .else
        v_and_b32   v14, 0xFFFF, v1
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 2, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \hi_v, v15
        v_bfe_u32   v14, v1, 4, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 6, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 32, \lo_v, v15
        v_bfe_u32   v14, v1, 8, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 10, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \hi_v, v15
        s_cmp_lt_u32 s19, s8
        s_cbranch_scc0 145f
        GRP16_LOAD_F16_HALF \hi_v, v6, \ntok
145:    v_bfe_u32   v14, v1, 12, 16
        SPEC_MCG_F16_U24 v15, v14, v13, s16, s17, s18, s22
        v_bfe_u32   v14, v1, 14, 16
        SPEC_MCG_F16_U24 v10, v14, v13, s16, s17, s18, s22
        v_pack_b32_f16 v15, v10, v15
        GRP16_DOT_N \ntok, 16, \lo_v, v15
    .endif
    s_setprio       0
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  \red_lbl
    GRP16_LOAD_F16_HALF \lo_v, v5, \ntok
    s_add_u32       s19, s19, 1
.endm

.globl exl3_trellis_gemm_grouped16_m
.p2align 8
.type exl3_trellis_gemm_grouped16_m,@function

exl3_trellis_gemm_grouped16_m:
    ; 4-wave block=(128,1,1): 4 consecutive N-tiles/WG (2x occupancy + 4x L1 X sharing!)
    v_lshrrev_b32   v1, 5, v0
    v_readfirstlane_b32 s13, v1                 ; wave_id (0..3)
    v_and_b32       v0, 31, v0                  ; local lane (0..31)
    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s11, s13               ; n_tile = tgid_x * 4 + wave_id
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lg16_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lg16_exit

    ; Load group header: s14 = eid, s15 = count (0..16)
    s_lshl_b32      s13, s12, 7                 ; u * 128 B
    s_load_dwordx2  s[14:15], s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lg16_exit

    ; Load expert trellis_ptr and only the needed tok_slot[0..count-1] into s[32:47]
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_cmp_gt_u32    s15, 4
    s_cbranch_scc0  .Lg16_ts_wait
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_cmp_gt_u32    s15, 8
    s_cbranch_scc0  .Lg16_ts_wait
    s_add_u32       s24, s13, 48
    s_load_dwordx4  s[40:43], s[2:3], s24
    s_add_u32       s24, s13, 64
    s_load_dwordx4  s[44:47], s[2:3], s24
.Lg16_ts_wait:
    s_waitcnt       lgkmcnt(0)

    ; Decode flags in k_bits (s10): bit 31 = x_is_f16, bit 30 = x_dense_tok_idx (tok_m = ts >> 3)
    s_lshr_b32      s25, s10, 31
    s_bfe_u32       s28, s10, 0x0001001E        ; bit 30: x_dense_tok_idx
    s_and_b32       s10, s10, 0x3FFFFFFF

    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lg16_kb_f16
    s_lshl_b32      s23, s8, 6                  ; K_bytes = K_tiles * 64 (FP32)
    s_mov_b32       s31, 64                     ; k_step_x = 64 B
    s_branch        .Lg16_kb_done
.Lg16_kb_f16:
    s_lshl_b32      s23, s8, 5                  ; K_bytes = K_tiles * 32 (FP16)
    s_mov_b32       s31, 32                     ; k_step_x = 32 B
.Lg16_kb_done:
    s_lshl_b32      s24, s10, 5                 ; tile_bytes = 32 * k_bits
    s_mul_i32       s20, s9, s24                ; k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s21, s10, 3                 ; tile_dwords = 8 * k_bits
    s_mul_i32       s16, s11, s24
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Coalesced tile dword offset + EXL3_DQ_OFFSETS (v3=i2*4, v4=i0*4, v2=s2)
    s_sub_u32       s24, s21, 1
    v_min_u32       v7, s24, v0
    v_lshlrev_b32   v7, 2, v7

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

    ; x_rot offsets
    v_and_b32       v5, 3, v0
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lg16_xoff_f16
    v_lshlrev_b32   v5, 3, v5
    v_add_nc_u32    v6, 32, v5
    s_branch        .Lg16_xoff_done
.Lg16_xoff_f16:
    v_lshlrev_b32   v5, 2, v5
    v_add_nc_u32    v6, 16, v5
.Lg16_xoff_done:

    ; Full-rate u24 MCG constants + early prefetch of kt=0 trellis dword
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60
    global_load_dword v8, v7, s[0:1] slc
    s_mov_b32       s19, 1

    ; P2 L2 Fast Path: FP16 count==1 and count==2 skip 80 zero-moves, 14-15 offset muls,
    ;                  and run exact 1x/2x v_dot2_f32_f16 per decode instead of 4x!
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Lg16_general_setup
    s_cmp_le_u32    s15, 2
    s_cbranch_scc0  .Lg16_general_setup

    s_cmp_eq_u32    s28, 0
    s_cbranch_scc0  .Lg16_c12_dense
    s_mul_i32       s48, s32, s23
    s_mul_i32       s49, s33, s23
    s_branch        .Lg16_c12_go
.Lg16_c12_dense:
    s_lshr_b32      s29, s32, 3
    s_mul_i32       s48, s29, s23
    s_lshr_b32      s29, s33, 3
    s_mul_i32       s49, s29, s23
.Lg16_c12_go:
    v_mov_b32       v16, 0
    v_mov_b32       v32, 0
    s_cmp_eq_u32    s15, 1
    s_cbranch_scc1  .Lg16_f16_b1
    v_mov_b32       v17, 0
    v_mov_b32       v33, 0
    s_branch        .Lg16_f16_b2

.Lg16_general_setup:
    ; Precompute x byte offsets s[48:63] = (dense ? tok_slot>>3 : tok_slot) * K_bytes
    s_cmp_eq_u32    s28, 0
    s_cbranch_scc0  .Lg16_xoff_dense
    .irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_mul_i32   s[48+\i], s[32+\i], s23
    .endr
    s_branch        .Lg16_xoff_m_done
.Lg16_xoff_dense:
    .irp i, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_lshr_b32  s29, s[32+\i], 3
        s_mul_i32   s[48+\i], s29, s23
    .endr
.Lg16_xoff_m_done:

    ; Zero accumulators v[16:47] and 2-buffer X slots v[48:79] (U12: 96->80 VGPRs, +20% occupancy!)
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_mov_b32   v\r, 0
    .endr
    .irp r, 48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79
        v_mov_b32   v\r, 0
    .endr

    ; Fast 3-buffer software-pipelined FP16 path (zero X vmcnt stalls, zero v_mov_b32!)
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lg16_f16_dispatch

    ; ---- Legacy FP32 fallback (with slc) ----
    s_cmp_le_u32    s15, 4
    s_cbranch_scc1  .Lg16_b4
    s_cmp_le_u32    s15, 8
    s_cbranch_scc1  .Lg16_b8

    ; ---- BUCKET 16 FP32 ----
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_b16_k2
.Lg16_b16_k3:
    GRP16_LOAD_X_RANGE 0, 16
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  121f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
121: GRP16_COMPUTE_K3 16
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b16_k3
    s_branch        .Lg16_reduce16

.Lg16_b16_k2:
    GRP16_LOAD_X_RANGE 0, 16
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  122f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
122: GRP16_COMPUTE_K2 16
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b16_k2
    s_branch        .Lg16_reduce16

.Lg16_b8:
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_b8_k2
.Lg16_b8_k3:
    GRP16_LOAD_X_RANGE 0, 8
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  123f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
123: GRP16_COMPUTE_K3 8
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b8_k3
    s_branch        .Lg16_reduce8

.Lg16_b8_k2:
    GRP16_LOAD_X_RANGE 0, 8
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  124f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
124: GRP16_COMPUTE_K2 8
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b8_k2
    s_branch        .Lg16_reduce8

.Lg16_b4:
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_b4_k2
.Lg16_b4_k3:
    GRP16_LOAD_X_RANGE 0, 4
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  125f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
125: GRP16_COMPUTE_K3 4
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b4_k3
    s_branch        .Lg16_reduce4

.Lg16_b4_k2:
    GRP16_LOAD_X_RANGE 0, 4
    ds_bpermute_b32 v10, v3, v8
    ds_bpermute_b32 v11, v4, v8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  126f
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s31
    s_addc_u32      s5, s5, 0
    global_load_dword v8, v7, s[0:1] slc
126: GRP16_COMPUTE_K2 4
    s_add_u32       s19, s19, 1
    s_cmp_le_u32    s19, s8
    s_cbranch_scc1  .Lg16_b4_k2
    s_branch        .Lg16_reduce4

    ; ==== FAST 3-BUFFER SOFTWARE-PIPELINED FP16 PATHS (ALL 3 BUCKETS!) ====
.Lg16_f16_dispatch:
    s_cmp_le_u32    s15, 4
    s_cbranch_scc1  .Lg16_f16_b4
    s_cmp_le_u32    s15, 8
    s_cbranch_scc1  .Lg16_f16_b8

    ; Bucket 16 (count 9..16) — U12 2-buffer 80-VGPR loop (+20% occupancy!)
    GRP16_LOAD_F16_HALF 48, v6, 16
    GRP16_LOAD_F16_HALF 64, v5, 16
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_f16_b16_k2
.Lg16_f16_b16_k3:
    GRP16_PIPE_PHASE_2BUF 3, 16, 48, 64, .Lg16_reduce16
    s_branch        .Lg16_f16_b16_k3
.Lg16_f16_b16_k2:
    GRP16_PIPE_PHASE_2BUF 2, 16, 48, 64, .Lg16_reduce16
    s_branch        .Lg16_f16_b16_k2

    ; Bucket 8 (count 5..8) — packed into v[48:71] (<= 80 VGPRs!)
.Lg16_f16_b8:
    GRP16_LOAD_F16_HALF 48, v6, 8
    GRP16_LOAD_F16_HALF 56, v5, 8
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_f16_b8_k2
.Lg16_f16_b8_k3:
    GRP16_PIPE_PHASE 3, 8, 48, 56, 64, .Lg16_reduce8
    GRP16_PIPE_PHASE 3, 8, 64, 48, 56, .Lg16_reduce8
    GRP16_PIPE_PHASE 3, 8, 56, 64, 48, .Lg16_reduce8
    s_branch        .Lg16_f16_b8_k3
.Lg16_f16_b8_k2:
    GRP16_PIPE_PHASE 2, 8, 48, 56, 64, .Lg16_reduce8
    GRP16_PIPE_PHASE 2, 8, 64, 48, 56, .Lg16_reduce8
    GRP16_PIPE_PHASE 2, 8, 56, 64, 48, .Lg16_reduce8
    s_branch        .Lg16_f16_b8_k2

    ; Bucket 4 (count 3..4) — packed into v[48:59]
.Lg16_f16_b4:
    GRP16_LOAD_F16_HALF 48, v6, 4
    GRP16_LOAD_F16_HALF 52, v5, 4
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_f16_b4_k2
.Lg16_f16_b4_k3:
    GRP16_PIPE_PHASE 3, 4, 48, 52, 56, .Lg16_reduce4
    GRP16_PIPE_PHASE 3, 4, 56, 48, 52, .Lg16_reduce4
    GRP16_PIPE_PHASE 3, 4, 52, 56, 48, .Lg16_reduce4
    s_branch        .Lg16_f16_b4_k3
.Lg16_f16_b4_k2:
    GRP16_PIPE_PHASE 2, 4, 48, 52, 56, .Lg16_reduce4
    GRP16_PIPE_PHASE 2, 4, 56, 48, 52, .Lg16_reduce4
    GRP16_PIPE_PHASE 2, 4, 52, 56, 48, .Lg16_reduce4
    s_branch        .Lg16_f16_b4_k2

    ; Bucket 2 (exact count == 2) — packed into v[48:53]
.Lg16_f16_b2:
    GRP16_LOAD_F16_HALF 48, v6, 2
    GRP16_LOAD_F16_HALF 50, v5, 2
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_f16_b2_k2
.Lg16_f16_b2_k3:
    GRP16_PIPE_PHASE 3, 2, 48, 50, 52, .Lg16_reduce2
    GRP16_PIPE_PHASE 3, 2, 52, 48, 50, .Lg16_reduce2
    GRP16_PIPE_PHASE 3, 2, 50, 52, 48, .Lg16_reduce2
    s_branch        .Lg16_f16_b2_k3
.Lg16_f16_b2_k2:
    GRP16_PIPE_PHASE 2, 2, 48, 50, 52, .Lg16_reduce2
    GRP16_PIPE_PHASE 2, 2, 52, 48, 50, .Lg16_reduce2
    GRP16_PIPE_PHASE 2, 2, 50, 52, 48, .Lg16_reduce2
    s_branch        .Lg16_f16_b2_k2

    ; Bucket 1 (exact count == 1) — packed into v[48:50]
.Lg16_f16_b1:
    GRP16_LOAD_F16_HALF 48, v6, 1
    GRP16_LOAD_F16_HALF 49, v5, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lg16_f16_b1_k2
.Lg16_f16_b1_k3:
    GRP16_PIPE_PHASE 3, 1, 48, 49, 50, .Lg16_reduce1
    GRP16_PIPE_PHASE 3, 1, 50, 48, 49, .Lg16_reduce1
    GRP16_PIPE_PHASE 3, 1, 49, 50, 48, .Lg16_reduce1
    s_branch        .Lg16_f16_b1_k3
.Lg16_f16_b1_k2:
    GRP16_PIPE_PHASE 2, 1, 48, 49, 50, .Lg16_reduce1
    GRP16_PIPE_PHASE 2, 1, 50, 48, 49, .Lg16_reduce1
    GRP16_PIPE_PHASE 2, 1, 49, 50, 48, .Lg16_reduce1
    s_branch        .Lg16_f16_b1_k2

.Lg16_reduce1:
    .irp r, 16,32
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,32
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lg16_store

.Lg16_reduce2:
    .irp r, 16,17,32,33
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,32,33
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lg16_store

.Lg16_reduce4:
    .irp r, 16,17,18,19,32,33,34,35
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,18,19,32,33,34,35
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lg16_store

.Lg16_reduce8:
    .irp r, 16,17,18,19,20,21,22,23,32,33,34,35,36,37,38,39
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,18,19,20,21,22,23,32,33,34,35,36,37,38,39
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr
    s_branch        .Lg16_store

.Lg16_reduce16:
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    .endr
    .irp r, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_add_f32_dpp v\r, v\r, v\r quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    .endr

.Lg16_store:
    v_and_b32       v48, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v48
    s_and_saveexec_b32 s25, vcc_lo
    s_cbranch_execz .Lg16_exit

    s_lshl_b32      s26, s11, 6                 ; n_tile * 64 B
    s_add_u32       s6, s6, s26
    s_addc_u32      s7, s7, 0
    s_lshl_b32      s27, s9, 6                  ; N_bytes = N_tiles * 64 B

    v_lshrrev_b32   v48, 2, v0                  ; c0
    v_lshlrev_b32   v48, 2, v48                 ; c0 * 4 B
    v_add_nc_u32    v49, 32, v48                ; (c0 + 8) * 4 B

    .irp c, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        s_cmp_lt_u32    \c, s15
        s_cbranch_scc0  .Lg16_exit
        s_mul_i32       s30, s[32+\c], s27
        s_add_u32       s28, s6, s30
        s_addc_u32      s29, s7, 0
        global_store_dword v48, v[16+\c], s[28:29]
        global_store_dword v49, v[32+\c], s[28:29]
    .endr

.Lg16_exit:
    s_endpgm


; ============================================================================
; 14. bf16_gemm_tiled_m
;     Wave 3 4-Wave 64x64x16 Double-Buffered Ping-Pong LDS BF16 GEMM (v_dot2_f32_f16)!
;       Y[m, n] = sum_{k=0..K-1} X[m, k] * W[n, k] + (has_bias ? bias[n] : 0)
;       - BF16[N, K] (7-bit mantissa -> 100% exact FP16 on all 296 Inkling-2 tensors,
;         max_rel_err=3.32e-8!) x FP32[M, K] -> FP32[M, N] (full FP32 accumulators!).
;       - 64x64 output tile per WG (4 waves = 2x2 of 32x32; 4x8 register tile/lane).
;       - 100% 1-way bank-conflict-free R/W ping-pong LDS (8192 B = 8 WGs/WGP) and
;         <= 64 VGPRs (16 waves/SIMD = MAX RDNA2 occupancy, zero spills!).
;       - Eliminates 64x redundant X DRAM reads on router/mg_down/sink/sconv and
;         256x WG launch overhead + 160-op DPP reductions on K=64 mg_forget/gain!
;
; User SGPRs (12 — IDENTICAL ABI to bf16_gemm_f32_m):
;   s[0:1] = w_bf16_ptr (BF16[N, K])
;   s[2:3] = x_f32_ptr  (FP32[M, K])
;   s[4:5] = bias_ptr   (FP32[N] or 0)
;   s[6:7] = y_f32_ptr  (FP32[M, N])
;   s8     = K          (>= 16, multiple of 16)
;   s9     = N          (>= 1)
;   s10    = has_bias   (0 or 1)
;   s11    = M          (>= 1)
; System SGPRs: s12 = tgid_x (n0 = tgid_x*64), s13 = tgid_y (m0 = tgid_y*64)
; Launch: vgprs=64, sgprs=48, user_sgprs=12, lds_bytes=8192, needs_tgid_y=true,
;         grid=((N + 63) / 64, (M + 63) / 64, 1), block=(128, 1, 1)
; ============================================================================
.macro BFG_PACK_WRITE_LDS s_buf_wr
    ; Convert W_raw v[4:7] (8 BF16 -> 4 f16vec2 in-place) & X_raw v[8:15] (8 FP32 -> 4 f16vec2 in v[8:11])
    .irp p, 0,1,2,3
        v_lshlrev_b32       v62, 16, v[4+\p]
        v_and_b32           v63, s20, v[4+\p]
        v_cvt_pkrtz_f16_f32 v[4+\p], v62, v63
    .endr
    v_cvt_pkrtz_f16_f32 v8,  v8,  v9
    v_cvt_pkrtz_f16_f32 v9,  v10, v11
    v_cvt_pkrtz_f16_f32 v10, v12, v13
    v_cvt_pkrtz_f16_f32 v11, v14, v15
    ; Write 1-way bank-conflict-free to X_lds (offset 0..1023) & W_lds (offset 2048..3071)
    v_add_nc_u32    v62, \s_buf_wr, v3
    ds_write_b32    v62, v8  offset:0
    ds_write_b32    v62, v9  offset:256
    ds_write_b32    v62, v10 offset:512
    ds_write_b32    v62, v11 offset:768
    ds_write_b32    v62, v4  offset:2048
    ds_write_b32    v62, v5  offset:2304
    ds_write_b32    v62, v6  offset:2560
    ds_write_b32    v62, v7  offset:2816
.endm

.macro BFG_COMPUTE_TILE s_buf_rd
    v_add_nc_u32    v62, \s_buf_rd, v1          ; X_lds read base
    v_add_nc_u32    v63, \s_buf_rd, v2          ; W_lds read base
    .irp kp, 0,1,2,3,4,5,6,7
        ds_read_b128    v[48:51], v62 offset:(\kp * 256)
        ds_read_b128    v[52:55], v63 offset:(\kp * 256)
        ds_read_b128    v[56:59], v63 offset:(\kp * 256 + 16)
        s_waitcnt       lgkmcnt(0)
        .irp r, 0,1,2,3
            .irp c, 0,1,2,3,4,5,6,7
                v_dot2_f32_f16  v[16+\r*8+\c], v[48+\r], v[52+\c], v[16+\r*8+\c]
            .endr
        .endr
    .endr
.endm

.globl bf16_gemm_tiled_m
.p2align 8
.type bf16_gemm_tiled_m,@function

bf16_gemm_tiled_m:
    s_lshl_b32      s14, s12, 6                 ; n0 = tgid_x * 64
    s_lshl_b32      s15, s13, 6                 ; m0 = tgid_y * 64
    s_cmp_lt_u32    s14, s9
    s_cbranch_scc0  .Lbft_exit
    s_cmp_lt_u32    s15, s11
    s_cbranch_scc0  .Lbft_exit
    s_cmp_ge_u32    s8, 16
    s_cbranch_scc0  .Lbft_exit

    ; Wave & lane decomposition (keep v0 = tid 0..127 intact for epilogue!)
    v_lshrrev_b32   v62, 5, v0
    v_readfirstlane_b32 s16, v62                ; wave_id (0..3)
    s_lshr_b32      s17, s16, 1                 ; wm (0..1)
    s_and_b32       s18, s16, 1                 ; wn (0..1)
    v_and_b32       v62, 31, v0                 ; lane (0..31)
    v_lshrrev_b32   v63, 2, v62                 ; lm (0..7)
    v_and_b32       v62, 3, v62                 ; ln (0..3)

    ; Consumer 1-way bank-conflict-free LDS read offsets (buf 0):
    ;   v1 = (wm * 32 + lm * 4) * 4
    ;   v2 = 2048 + (wn * 32 + ln * 8) * 4
    s_lshl_b32      s30, s17, 7                 ; wm * 128 B
    v_lshlrev_b32   v1, 4, v63                  ; lm * 16 B
    v_add_nc_u32    v1, s30, v1
    s_lshl_b32      s30, s18, 7                 ; wn * 128 B
    s_add_u32       s30, s30, 2048
    v_lshlrev_b32   v2, 5, v62                  ; ln * 32 B
    v_add_nc_u32    v2, s30, v2

    ; Producer 1-way bank-conflict-free LDS write offset (buf 0):
    ;   ld_m = tid & 63 (0..63), ld_k8 = tid >> 6 (0..1)
    ;   v3 = ld_k8 * 1024 + ld_m * 4
    v_and_b32       v62, 63, v0                 ; ld_m / ld_n (0..63)
    v_lshrrev_b32   v63, 6, v0                  ; ld_k8 (0..1)
    v_lshlrev_b32   v3, 2, v62
    v_lshl_or_b32   v3, v63, 10, v3

    ; Clamped producer global offsets (zero OOB reads for any M, N!)
    s_lshl_b32      s19, s8, 1                  ; K * 2 B (BF16 row stride)
    s_lshl_b32      s21, s8, 2                  ; K * 4 B (FP32 row stride)
    s_mov_b32       s20, 0xFFFF0000

    s_sub_u32       s30, s9, 1
    s_sub_u32       s30, s30, s14
    s_min_u32       s30, s30, 63                ; n_max_local = min(63, N - 1 - n0)
    v_min_u32       v60, s30, v62               ; ld_n_safe
    v_mul_lo_u32    v60, v60, s19
    v_lshl_add_u32  v60, v63, 4, v60            ; v60 = ld_n_safe * (K*2) + ld_k8 * 16 B

    s_sub_u32       s31, s11, 1
    s_sub_u32       s31, s31, s15
    s_min_u32       s31, s31, 63                ; m_max_local = min(63, M - 1 - m0)
    v_min_u32       v61, s31, v62               ; ld_m_safe
    v_mul_lo_u32    v61, v61, s21
    v_lshl_add_u32  v61, v63, 5, v61            ; v61 = ld_m_safe * (K*4) + ld_k8 * 32 B

    ; 64-bit tile base pointers: s[22:23] = W + n0*K*2, s[24:25] = X + m0*K*4
    s_mul_i32       s30, s14, s8
    s_mul_hi_u32    s31, s14, s8
    s_lshl_b64      s[30:31], s[30:31], 1
    s_add_u32       s22, s0, s30
    s_addc_u32      s23, s1, s31

    s_mul_i32       s30, s15, s8
    s_mul_hi_u32    s31, s15, s8
    s_lshl_b64      s[30:31], s[30:31], 2
    s_add_u32       s24, s2, s30
    s_addc_u32      s25, s3, s31

    ; Zero 32 FP32 accumulators v[16:47]
    .irp a, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_mov_b32   v\a, 0
    .endr

    ; Prologue: load k = 0 tile -> LDS buf 0
    global_load_dwordx4 v[4:7],   v60, s[22:23]
    global_load_dwordx4 v[8:11],  v61, s[24:25]
    global_load_dwordx4 v[12:15], v61, s[24:25] offset:16
    s_mov_b32       s27, 0                      ; buf_rd = 0
    s_waitcnt       vmcnt(0)
    BFG_PACK_WRITE_LDS s27
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_mov_b32       s26, 16                     ; k = 16..K-16
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc0  .Lbft_last_tile

    s_setprio       1
.Lbft_k_loop:
    ; Issue NEXT K=16 tile global loads BEFORE computing current tile (100% VMEM hidden!)
    s_add_u32       s22, s22, 32                ; +16 BF16 = +32 B
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s24, 64                ; +16 FP32 = +64 B
    s_addc_u32      s25, s25, 0
    global_load_dwordx4 v[4:7],   v60, s[22:23]
    global_load_dwordx4 v[8:11],  v61, s[24:25]
    global_load_dwordx4 v[12:15], v61, s[24:25] offset:16

    BFG_COMPUTE_TILE s27

    s_waitcnt       vmcnt(0)
    s_xor_b32       s28, s27, 4096
    BFG_PACK_WRITE_LDS s28
    s_waitcnt       lgkmcnt(0)
    s_barrier
    s_mov_b32       s27, s28
    s_add_u32       s26, s26, 16
    s_cmp_lt_u32    s26, s8
    s_cbranch_scc1  .Lbft_k_loop
    s_setprio       0

.Lbft_last_tile:
    BFG_COMPUTE_TILE s27

    ; Epilogue: recompute lane, lm, ln -> m_base (v48), n_base (v49)
    v_and_b32       v62, 31, v0                 ; lane
    v_lshrrev_b32   v63, 2, v62                 ; lm (0..7)
    v_and_b32       v62, 3, v62                 ; ln (0..3)

    s_lshl_b32      s30, s17, 5                 ; wm * 32
    s_add_u32       s30, s15, s30               ; m0 + wm * 32
    v_lshl_add_u32  v48, v63, 2, s30            ; m_base = m0 + wm * 32 + lm * 4

    s_lshl_b32      s31, s18, 5                 ; wn * 32
    s_add_u32       s31, s14, s31               ; n0 + wn * 32
    v_lshl_add_u32  v49, v62, 3, s31            ; n_base = n0 + wn * 32 + ln * 8

    ; Optional bias add (has_bias != 0)
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lbft_store
    s_add_u32       s32, s31, 32
    s_cmp_le_u32    s32, s9
    s_cbranch_scc0  .Lbft_bias_tail
    v_lshlrev_b32   v60, 2, v49
    global_load_dwordx4 v[52:55], v60, s[4:5]
    global_load_dwordx4 v[56:59], v60, s[4:5] offset:16
    s_waitcnt       vmcnt(0)
    s_branch        .Lbft_bias_add
.Lbft_bias_tail:
    s_sub_u32       s32, s9, 1
    .irp c, 0,1,2,3,4,5,6,7
        v_add_nc_u32    v60, \c, v49
        v_min_u32       v60, s32, v60
        v_lshlrev_b32   v60, 2, v60
        global_load_dword v[52+\c], v60, s[4:5]
    .endr
    s_waitcnt       vmcnt(0)
.Lbft_bias_add:
    .irp r, 0,1,2,3
        .irp c, 0,1,2,3,4,5,6,7
            v_add_f32   v[16+\r*8+\c], v[16+\r*8+\c], v[52+\c]
        .endr
    .endr

.Lbft_store:
    ; 64-bit Y base for this wave: y_ptr + uint64(m0 + wm*32) * N * 4 + (n0 + wn*32) * 4
    s_mul_i32       s32, s30, s9
    s_mul_hi_u32    s33, s30, s9
    s_add_u32       s32, s32, s31
    s_addc_u32      s33, s33, 0
    s_lshl_b64      s[32:33], s[32:33], 2
    s_add_u32       s6, s6, s32
    s_addc_u32      s7, s7, s33

    s_lshl_b32      s29, s9, 2                  ; N * 4 B (row stride)
    v_lshlrev_b32   v50, 2, v63                 ; lm * 4
    v_mul_lo_u32    v50, v50, s29               ; lm * 4 * N * 4 B
    v_lshl_add_u32  v50, v62, 5, v50            ; + ln * 32 B (8 floats)

    ; Fast coalesced global_store_dwordx4 path when all 32 cols of this wave fit in N!
    s_add_u32       s32, s31, 32
    s_cmp_le_u32    s32, s9
    s_cbranch_scc0  .Lbft_store_tail

    .irp r, 0,1,2,3
        v_add_nc_u32    v60, \r, v48            ; m_base + r
        v_cmp_gt_u32    vcc_lo, s11, v60
        s_and_saveexec_b32 s34, vcc_lo
        s_cbranch_execz .Lbft_sf_\r
        global_store_dwordx4 v50, v[16+\r*8:16+\r*8+3], s[6:7]
        global_store_dwordx4 v50, v[16+\r*8+4:16+\r*8+7], s[6:7] offset:16
.Lbft_sf_\r:
        s_or_b32        exec_lo, exec_lo, s34
        .if \r < 3
            v_add_nc_u32 v50, s29, v50
        .endif
    .endr
    s_endpgm

.Lbft_store_tail:
    .irp r, 0,1,2,3
        v_add_nc_u32    v60, \r, v48            ; m_base + r
        v_cmp_gt_u32    vcc_lo, s11, v60
        s_and_saveexec_b32 s34, vcc_lo
        s_cbranch_execz .Lbft_st_\r
        .irp c, 0,1,2,3,4,5,6,7
            v_add_nc_u32    v61, \c, v49
            v_cmp_gt_u32    vcc_lo, s9, v61
            s_and_saveexec_b32 s35, vcc_lo
            global_store_dword v50, v[16+\r*8+\c], s[6:7] offset:(\c * 4)
            s_or_b32        exec_lo, exec_lo, s35
        .endr
.Lbft_st_\r:
        s_or_b32        exec_lo, exec_lo, s34
        .if \r < 3
            v_add_nc_u32 v50, s29, v50
        .endif
    .endr

.Lbft_exit:
    s_endpgm
    .space 512, 0


; ============================================================================
; Wave-5.5 / 6A: spec_conf_gate_cond (Parallel 8-Lane Wave32 DPP Product)
;   Evaluates prod = peaks[0] * ... * peaks[step] in 1 coalesced VMEM load +
;   3 DPP row_shr shifts (zero serial loop!) and writes 1u/0u with glc to
;   cond_out_ptr[0] for pm4_cs_partial_flush_gl2_wb + nested PKT3_COND_EXEC.
;
;   User SGPRs (8):
;     s[0:1] = peaks_ptr       (float[8])
;     s[2:3] = cond_out_ptr    (uint32_t*, 64B-aligned condition dword)
;     s4     = step            (0..7)
;     s5     = thr_bits        (FP32 threshold bits)
;     s6     = adaptive_enable (0 = always 1u, 1 = gate by prod >= thr)
;     s7     = reserved        (0)
;   Launch: vgprs=16, sgprs=24, user_sgprs=8, lds_bytes=0, grid=(1,1,1), block=(32,1,1)
; ============================================================================
.globl spec_conf_gate_cond
.p2align 8
.type spec_conf_gate_cond,@function

spec_conf_gate_cond:
    s_min_u32       s8, s4, 7                   ; clamp step to 0..7
    v_mov_b32       v2, 0x3F800000              ; 1.0f identity for lanes > step

    v_cmp_le_u32    vcc_lo, v0, s8
    s_and_saveexec_b32 s9, vcc_lo
    v_lshlrev_b32   v1, 2, v0
    global_load_dword v2, v1, s[0:1]
    s_waitcnt       vmcnt(0)
    s_or_b32        exec_lo, exec_lo, s9

    ; Parallel 8-lane prefix product across lanes 0..7 in 3 DPP row shifts!
    v_mov_b32_dpp   v3, v2 row_shr:1 row_mask:0xf bank_mask:0xf
    v_cmp_ge_u32    vcc_lo, v0, 1
    v_cndmask_b32   v3, 0x3F800000, v3, vcc_lo
    v_mul_f32       v2, v2, v3

    v_mov_b32_dpp   v3, v2 row_shr:2 row_mask:0xf bank_mask:0xf
    v_cmp_ge_u32    vcc_lo, v0, 2
    v_cndmask_b32   v3, 0x3F800000, v3, vcc_lo
    v_mul_f32       v2, v2, v3

    v_mov_b32_dpp   v3, v2 row_shr:4 row_mask:0xf bank_mask:0xf
    v_cmp_ge_u32    vcc_lo, v0, 4
    v_cndmask_b32   v3, 0x3F800000, v3, vcc_lo
    v_mul_f32       v2, v2, v3

    ; Lane `step` (s8) holds exact prod(peaks[0..step])!
    v_cmp_eq_u32    vcc_lo, s8, v0
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz .Lscg_exit

    v_mov_b32       v4, 1                       ; default cond = 1 (continue)
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lscg_store
    v_cmp_ge_f32    vcc_lo, v2, s5
    v_cndmask_b32   v4, 0, 1, vcc_lo

.Lscg_store:
    v_mov_b32       v1, 0
    global_store_dword v1, v4, s[2:3] glc
.Lscg_exit:
    s_endpgm
    .space 512, 0


; ============================================================================
; Wave-5.5: sconv4_dynamic_kv_fp8_append_m (v2 — Scalar-Cache dyn_w + 8-Tok FIR Tiling)
;   Fuses 4-tap dynamic KV ShortConv + K L2-clip (or V RMSNorm) + FP8 E4M3FN
;   quantization + direct KV cache & scale write + race-free 3-tap state update.
;   Uses Scalar Data Cache (s_load_dwordx4) for uniform dyn_w and supports 8-token
;   causal FIR parallel tiling across tgid_y so prefill saturates all 16 SIMD32s.
;
;   User SGPRs (16):
;     s[0:1]   = x_ptr        (FP32[M, num_kv_heads * 128])
;     s[2:3]   = static_w_ptr (BF16[4, num_kv_heads * 128], lag-major: row0=lag0..row3=lag3)
;     s[4:5]   = dyn_w_ptr    (FP32[M, num_kv_heads, 4])
;     s[6:7]   = state_ptr    (FP32[3, num_kv_heads * 128])
;     s[8:9]   = kv_cache_ptr (uint8_t[num_kv_heads, max_seq, 128])
;     s[10:11] = kv_scale_ptr (float[num_kv_heads, max_seq, 2])
;     s12      = seq_pos      (PATCHABLE in Retained-IB at ud[12]!)
;     s13      = max_seq
;     s14      = packed: (M & 0xFFFF) | ((num_kv_heads & 0xFF) << 16) | ((flags & 0xFF) << 24)
;                flags bit0: 1=full_attn (bounds check), 0=SWA wrap
;                flags bit1: 0=K mode (L2-clip + kv_scale[0]), 1=V mode (RMSNorm + kv_scale[1])
;                flags bit2: 1=read-only state (skip state_ptr writeback)
;     s15      = clip_bits (K: FP32 clip threshold bits, 0=off; V: non-zero=enable RMSNorm)
;   System SGPRs (needs_tgid_y=1):
;     s16 = tgid_x (kv_head = 0..num_kv_heads-1)
;     s17 = tgid_y (tile = 0..ceil(M/8)-1; m0 = tgid_y * 8)
;   Launch: vgprs=48, sgprs=48, user_sgprs=16, lds_bytes=0,
;           grid=(num_kv_heads, (M + 7) / 8, 1), block=(32, 1, 1)
; ============================================================================
.macro SCONV_FUSED_CH j, yreg, creg, r2reg, r1reg, r0reg, sw0, sw1, sw2, sw3, is_hi
    .if \is_hi
        v_and_b32   v38, 0xFFFF0000, \sw0
        v_and_b32   v39, 0xFFFF0000, \sw1
        v_and_b32   v40, 0xFFFF0000, \sw2
        v_and_b32   v41, 0xFFFF0000, \sw3
    .else
        v_lshlrev_b32 v38, 16, \sw0
        v_lshlrev_b32 v39, 16, \sw1
        v_lshlrev_b32 v40, 16, \sw2
        v_lshlrev_b32 v41, 16, \sw3
    .endif
    v_add_f32       v38, v38, v32
    v_add_f32       v39, v39, v33
    v_add_f32       v40, v40, v34
    v_add_f32       v41, v41, v35
    v_mul_f32       \yreg, v38, \creg
    v_fma_f32       \yreg, v39, \r2reg, \yreg
    v_fma_f32       \yreg, v40, \r1reg, \yreg
    v_fma_f32       \yreg, v41, \r0reg, \yreg
    v_add_f32       \yreg, \yreg, \creg
    v_mul_f32       \yreg, s28, \yreg
.endm

.globl sconv4_dynamic_kv_fp8_append_m
.p2align 8
.type sconv4_dynamic_kv_fp8_append_m,@function

sconv4_dynamic_kv_fp8_append_m:
    s_and_b32       s18, s14, 0xFFFF            ; M
    s_bfe_u32       s19, s14, (16 | (8 << 16))  ; num_kv_heads
    s_lshr_b32      s20, s14, 24                ; flags
    s_lshl_b32      s21, s17, 3                 ; m0 = tgid_y * 8

    s_cmp_lt_u32    s16, s19
    s_cbranch_scc0  .Lscfa_exit
    s_cmp_lt_u32    s21, s18
    s_cbranch_scc0  .Lscfa_exit
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lscfa_exit

    s_lshl_b32      s40, s19, 7                 ; D = num_kv_heads * 128
    s_lshl_b32      s24, s40, 1                 ; D * 2 B (BF16 lag stride)
    s_lshl_b32      s25, s40, 2                 ; D * 4 B (FP32 token/state stride)

    s_lshl_b32      s41, s16, 7                 ; kv_head * 128
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4
    v_add_nc_u32    v1, s41, v1                 ; c0 = kv_head * 128 + lane * 4
    v_lshlrev_b32   v2, 1, v1                   ; c0 * 2 B (static_w offset)
    v_lshlrev_b32   v3, 2, v1                   ; c0 * 4 B (x & state offset)

    ; flags bit3 (0x08): race-free tail-3 state commit for M >= 3 (after M > 8 parallel FIR!)
    s_bitcmp1_b32   s20, 3
    s_cbranch_scc0  .Lscfa_normal
    s_cmp_ge_u32    s18, 3
    s_cbranch_scc0  .Lscfa_exit
    s_sub_u32       s40, s18, 3
    s_mul_i32       s40, s40, s25               ; (M - 3) * D * 4 B
    v_add_nc_u32    v36, s40, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v3,  v[4:7],   s[6:7]
    v_add_nc_u32    v36, s25, v3
    global_store_dwordx4 v36, v[8:11],  s[6:7]
    v_add_nc_u32    v36, s25, v36
    global_store_dwordx4 v36, v[12:15], s[6:7]
    s_endpgm

.Lscfa_normal:
    s_add_u32       s22, s21, 8
    s_min_u32       s22, s22, s18               ; m_end = min(m0 + 8, M)

    ; Load 4 static BF16 lags (4 BF16s = 8 B each)
    global_load_dwordx2 v[16:17], v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_dwordx2 v[18:19], v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_dwordx2 v[20:21], v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_dwordx2 v[22:23], v2, s[2:3]

    ; Causal 4-tap FIR history init: m0 == 0 loads state_ptr[0..2]; m0 >= 8 loads x_ptr[m0-3..m0-1]!
    s_cmp_eq_u32    s21, 0
    s_cbranch_scc0  .Lscfa_fir_from_x
    global_load_dwordx4 v[4:7],   v3, s[6:7]    ; r0 (t-3)
    v_add_nc_u32    v36, s25, v3
    global_load_dwordx4 v[8:11],  v36, s[6:7]   ; r1 (t-2)
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[6:7]   ; r2 (t-1)
    s_branch        .Lscfa_init_wait

.Lscfa_fir_from_x:
    s_sub_u32       s40, s21, 3
    s_mul_i32       s40, s40, s25               ; (m0 - 3) * D * 4 B
    v_add_nc_u32    v36, s40, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]   ; r0 = x[m0 - 3]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]   ; r1 = x[m0 - 2]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]   ; r2 = x[m0 - 1]

.Lscfa_init_wait:
    s_waitcnt       vmcnt(0)

    s_mov_b32       s28, 0x3EAAAAAB             ; 1.0f / 3.0f
    s_mov_b32       s29, 0x3B124925             ; 1.0f / 448.0f
    s_mov_b32       s30, 0x2B8CBCCC             ; 1e-12f floor
    s_lshl_b32      s27, s19, 4                 ; num_kv_heads * 16 B (dyn_w token stride)
    s_mul_i32       s26, s21, s27               ; m0 * dyn_w_stride
    s_lshl_b32      s40, s16, 4                 ; kv_head * 16 B
    s_add_u32       s26, s26, s40               ; running dyn_w offset at (m0, kv_head)
    s_mul_i32       s40, s21, s25               ; m0 * D * 4 B
    v_add_nc_u32    v36, s40, v3                ; running x byte offset at m0
    s_mov_b32       s23, s21                    ; m = m0 .. m_end - 1

.Lscfa_loop:
    ; Uniform dyn_w via Scalar Data Cache (K$), x via VMEM!
    s_load_dwordx4  s[36:39], s[4:5], s26
    global_load_dwordx4 v[24:27], v36, s[0:1]   ; cur = x[m, c0..c0+3]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_mov_b32       v32, s36
    v_mov_b32       v33, s37
    v_mov_b32       v34, s38
    v_mov_b32       v35, s39

    SCONV_FUSED_CH 0, v28, v24, v12, v8,  v4, v16, v18, v20, v22, 0
    SCONV_FUSED_CH 1, v29, v25, v13, v9,  v5, v16, v18, v20, v22, 1
    SCONV_FUSED_CH 2, v30, v26, v14, v10, v6, v17, v19, v21, v23, 0
    SCONV_FUSED_CH 3, v31, v27, v15, v11, v7, v17, v19, v21, v23, 1

    ; Shift 3-tap history ring in registers
    v_mov_b32       v4,  v8
    v_mov_b32       v5,  v9
    v_mov_b32       v6,  v10
    v_mov_b32       v7,  v11
    v_mov_b32       v8,  v12
    v_mov_b32       v9,  v13
    v_mov_b32       v10, v14
    v_mov_b32       v11, v15
    v_mov_b32       v12, v24
    v_mov_b32       v13, v25
    v_mov_b32       v14, v26
    v_mov_b32       v15, v27

    ; Compute destination slot p_m = seq_pos + m
    s_add_u32       s31, s12, s23
    s_bitcmp1_b32   s20, 0
    s_cbranch_scc1  .Lscfa_full_chk
    s_sub_u32       s32, s13, 1
    s_and_b32       s33, s13, s32
    s_cmp_eq_u32    s33, 0
    s_cbranch_scc0  .Lscfa_mod_loop
    s_and_b32       s31, s31, s32
    s_branch        .Lscfa_pos_ok
.Lscfa_mod_loop:
    s_cmp_lt_u32    s31, s13
    s_cbranch_scc1  .Lscfa_pos_ok
    s_sub_u32       s31, s31, s13
    s_branch        .Lscfa_mod_loop
.Lscfa_full_chk:
    s_cmp_lt_u32    s31, s13
    s_cbranch_scc0  .Lscfa_next

.Lscfa_pos_ok:
    ; Post-op: K L2-clip (flags bit1 == 0) or V RMSNorm (flags bit1 == 1)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lscfa_quant
    v_mul_f32       v38, v28, v28
    v_fma_f32       v38, v29, v29, v38
    v_fma_f32       v38, v30, v30, v38
    v_fma_f32       v38, v31, v31, v38
    SPEC_DPP_WAVE32_SUM v38, v39
    s_bitcmp1_b32   s20, 1
    s_cbranch_scc1  .Lscfa_v_rmsnorm
    v_sqrt_f32      v38, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rcp_f32       v38, v38
    v_mul_f32       v38, s15, v38
    v_min_f32       v38, 1.0, v38
    s_branch        .Lscfa_apply_post
.Lscfa_v_rmsnorm:
    v_mul_f32       v38, 0x3C000000, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rsq_f32       v38, v38
.Lscfa_apply_post:
    v_mul_f32       v28, v28, v38
    v_mul_f32       v29, v29, v38
    v_mul_f32       v30, v30, v38
    v_mul_f32       v31, v31, v38

.Lscfa_quant:
    v_and_b32       v38, 0x7FFFFFFF, v28
    v_and_b32       v39, 0x7FFFFFFF, v29
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v30
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v31
    v_max_f32       v38, v38, v39
    SPEC_DPP_WAVE32_MAX v38, v39

    v_mul_f32       v38, s29, v38
    v_max_f32       v38, s30, v38
    v_rcp_f32       v39, v38

    v_mul_f32       v28, v28, v39
    v_mul_f32       v29, v29, v39
    v_mul_f32       v30, v30, v39
    v_mul_f32       v31, v31, v39
    SPEC_ENCODE_FP8_E4M3 v40, v28, v42, v43, v44
    SPEC_ENCODE_FP8_E4M3 v41, v29, v42, v43, v44
    v_lshlrev_b32   v41, 8, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v30, v42, v43, v44
    v_lshlrev_b32   v41, 16, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v31, v42, v43, v44
    v_lshlrev_b32   v41, 24, v41
    v_or_b32        v40, v40, v41

    s_mul_i32       s33, s16, s13
    s_add_u32       s33, s33, s31               ; slot = kv_head * max_seq + p_m
    s_lshl_b32      s34, s33, 7                 ; slot * 128 B
    v_lshlrev_b32   v41, 2, v0
    v_add_nc_u32    v41, s34, v41
    global_store_dword v41, v40, s[8:9]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s35, vcc_lo
    s_lshl_b32      s34, s33, 3
    s_bitcmp1_b32   s20, 1
    s_cbranch_scc0  .Lscfa_sc_st
    s_add_u32       s34, s34, 4
.Lscfa_sc_st:
    v_mov_b32       v41, s34
    global_store_dword v41, v38, s[10:11]
    s_or_b32        exec_lo, exec_lo, s35

.Lscfa_next:
    v_add_nc_u32    v36, s25, v36               ; next token x offset
    s_add_u32       s26, s26, s27               ; next token dyn_w offset
    s_add_u32       s23, s23, 1
    s_cmp_lt_u32    s23, s22
    s_cbranch_scc1  .Lscfa_loop

    ; Write back 3-tap history only when not read-only AND final tile (race-free for M <= 8;
    ; caller sets flags bit2=1 for M > 8 parallel FIR tiling and commits tail state separately)
    s_bitcmp1_b32   s20, 2
    s_cbranch_scc1  .Lscfa_exit
    s_cmp_eq_u32    s22, s18
    s_cbranch_scc0  .Lscfa_exit
    global_store_dwordx4 v3,  v[4:7],   s[6:7]
    v_add_nc_u32    v36, s25, v3
    global_store_dwordx4 v36, v[8:11],  s[6:7]
    v_add_nc_u32    v36, s25, v36
    global_store_dwordx4 v36, v[12:15], s[6:7]

.Lscfa_exit:
    s_endpgm
    .space 512, 0


; ============================================================================
; Wave-5.5 Bonus: sconv4_static_kv_fp8_append_m (All 40 SWA Layers Fused!)
;   Fuses 4-tap static KV ShortConv (BF16[D, 4] PyTorch Conv1d order, / sqrt(5))
;   + K L2-clip (or V RMSNorm) + FP8 E4M3FN quantization + direct KV cache &
;   scale write + 8-token causal FIR parallel tiling (tgid_y).
;   Eliminates 40 l2clip_kv_append_fp8_m dispatches + 40 barriers + k/v_buf DRAM!
;
;   User SGPRs (14):
;     s[0:1]   = x_ptr        (FP32[M, num_kv_heads * 128])
;     s[2:3]   = w_ptr        (BF16[D, 4]: w[c,0]=lag3, w[c,1]=lag2, w[c,2]=lag1, w[c,3]=lag0)
;     s[4:5]   = state_ptr    (FP32[3, num_kv_heads * 128])
;     s[6:7]   = kv_cache_ptr (uint8_t[num_kv_heads, max_seq, 128])
;     s[8:9]   = kv_scale_ptr (float[num_kv_heads, max_seq, 2])
;     s10      = seq_pos      (PATCHABLE in Retained-IB at ud[10]!)
;     s11      = max_seq
;     s12      = packed: (M & 0xFFFF) | ((num_kv_heads & 0xFF) << 16) | ((flags & 0xFF) << 24)
;                flags bit0: 1=full_attn, 0=SWA wrap
;                flags bit1: 0=K mode (L2-clip + scale[0]), 1=V mode (RMSNorm + scale[1])
;                flags bit2: 1=read-only state (skip state_ptr writeback)
;     s13      = clip_bits    (K: FP32 clip threshold bits, 0=off; V: non-zero=RMSNorm)
;   System SGPRs (needs_tgid_y=1):
;     s14 = tgid_x (kv_head = 0..num_kv_heads-1)
;     s15 = tgid_y (tile = 0..ceil(M/8)-1; m0 = tgid_y * 8)
;   Launch: vgprs=48, sgprs=48, user_sgprs=14, lds_bytes=0,
;           grid=(num_kv_heads, (M + 7) / 8, 1), block=(32, 1, 1)
; ============================================================================
.macro SCONV_STATIC_FUSED_CH yreg, creg, r2reg, r1reg, r0reg, wlo, whi
    v_lshlrev_b32   v38, 16, \wlo               ; w0 (lag3)
    v_and_b32       v39, 0xFFFF0000, \wlo       ; w1 (lag2)
    v_lshlrev_b32   v40, 16, \whi               ; w2 (lag1)
    v_and_b32       v41, 0xFFFF0000, \whi       ; w3 (lag0)
    v_mul_f32       \yreg, v38, \r0reg
    v_fma_f32       \yreg, v39, \r1reg, \yreg
    v_fma_f32       \yreg, v40, \r2reg, \yreg
    v_fma_f32       \yreg, v41, \creg,  \yreg
    v_add_f32       \yreg, \yreg, \creg
    v_mul_f32       \yreg, s24, \yreg           ; * (1 / sqrt(5))
.endm

.globl sconv4_static_kv_fp8_append_m
.p2align 8
.type sconv4_static_kv_fp8_append_m,@function

sconv4_static_kv_fp8_append_m:
    s_and_b32       s16, s12, 0xFFFF            ; M
    s_bfe_u32       s17, s12, (16 | (8 << 16))  ; num_kv_heads
    s_lshr_b32      s18, s12, 24                ; flags
    s_lshl_b32      s19, s15, 3                 ; m0 = tgid_y * 8

    s_cmp_lt_u32    s14, s17
    s_cbranch_scc0  .Lscsfa_exit
    s_cmp_lt_u32    s19, s16
    s_cbranch_scc0  .Lscsfa_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lscsfa_exit

    s_lshl_b32      s22, s17, 7                 ; D = num_kv_heads * 128
    s_lshl_b32      s23, s22, 2                 ; D * 4 B (FP32 token/state stride)

    s_lshl_b32      s27, s14, 7                 ; kv_head * 128
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4
    v_add_nc_u32    v1, s27, v1                 ; c0 = kv_head * 128 + lane * 4
    v_lshlrev_b32   v2, 3, v1                   ; c0 * 8 B (BF16[D, 4] offset)
    v_lshlrev_b32   v3, 2, v1                   ; c0 * 4 B (x & state offset)

    ; flags bit3 (0x08): race-free tail-3 state commit for M >= 3 (after M > 8 parallel FIR!)
    s_bitcmp1_b32   s18, 3
    s_cbranch_scc0  .Lscsfa_normal
    s_cmp_ge_u32    s16, 3
    s_cbranch_scc0  .Lscsfa_exit
    s_sub_u32       s27, s16, 3
    s_mul_i32       s27, s27, s23               ; (M - 3) * D * 4 B
    v_add_nc_u32    v36, s27, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]
    v_add_nc_u32    v36, s23, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]
    v_add_nc_u32    v36, s23, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v3,  v[4:7],   s[4:5]
    v_add_nc_u32    v36, s23, v3
    global_store_dwordx4 v36, v[8:11],  s[4:5]
    v_add_nc_u32    v36, s23, v36
    global_store_dwordx4 v36, v[12:15], s[4:5]
    s_endpgm

.Lscsfa_normal:
    s_add_u32       s20, s19, 8
    s_min_u32       s20, s20, s16               ; m_end = min(m0 + 8, M)

    ; Load 4 channels * 4 BF16 weights = 32 B via two dwordx4 loads
    global_load_dwordx4 v[16:19], v2, s[2:3]
    global_load_dwordx4 v[20:23], v2, s[2:3] offset:16

    ; Causal FIR history init
    s_cmp_eq_u32    s19, 0
    s_cbranch_scc0  .Lscsfa_fir_from_x
    global_load_dwordx4 v[4:7],   v3, s[4:5]    ; r0 (t-3)
    v_add_nc_u32    v36, s23, v3
    global_load_dwordx4 v[8:11],  v36, s[4:5]   ; r1 (t-2)
    v_add_nc_u32    v36, s23, v36
    global_load_dwordx4 v[12:15], v36, s[4:5]   ; r2 (t-1)
    s_branch        .Lscsfa_init_wait

.Lscsfa_fir_from_x:
    s_sub_u32       s27, s19, 3
    s_mul_i32       s27, s27, s23               ; (m0 - 3) * D * 4 B
    v_add_nc_u32    v36, s27, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]   ; r0 = x[m0 - 3]
    v_add_nc_u32    v36, s23, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]   ; r1 = x[m0 - 2]
    v_add_nc_u32    v36, s23, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]   ; r2 = x[m0 - 1]

.Lscsfa_init_wait:
    s_waitcnt       vmcnt(0)

    s_mov_b32       s24, 0x3EE4F92E             ; 1.0f / sqrt(5.0f)
    s_mov_b32       s25, 0x3B124925             ; 1.0f / 448.0f
    s_mov_b32       s26, 0x2B8CBCCC             ; 1e-12f floor
    s_mul_i32       s27, s19, s23               ; m0 * D * 4 B
    v_add_nc_u32    v36, s27, v3                ; running x offset at m0
    s_mov_b32       s21, s19                    ; m = m0 .. m_end - 1

.Lscsfa_loop:
    global_load_dwordx4 v[24:27], v36, s[0:1]   ; cur = x[m, c0..c0+3]
    s_waitcnt       vmcnt(0)

    SCONV_STATIC_FUSED_CH v28, v24, v12, v8,  v4, v16, v17
    SCONV_STATIC_FUSED_CH v29, v25, v13, v9,  v5, v18, v19
    SCONV_STATIC_FUSED_CH v30, v26, v14, v10, v6, v20, v21
    SCONV_STATIC_FUSED_CH v31, v27, v15, v11, v7, v22, v23

    ; Shift 3-tap history ring in registers
    v_mov_b32       v4,  v8
    v_mov_b32       v5,  v9
    v_mov_b32       v6,  v10
    v_mov_b32       v7,  v11
    v_mov_b32       v8,  v12
    v_mov_b32       v9,  v13
    v_mov_b32       v10, v14
    v_mov_b32       v11, v15
    v_mov_b32       v12, v24
    v_mov_b32       v13, v25
    v_mov_b32       v14, v26
    v_mov_b32       v15, v27

    ; Compute destination slot p_m = seq_pos + m
    s_add_u32       s28, s10, s21
    s_bitcmp1_b32   s18, 0
    s_cbranch_scc1  .Lscsfa_full_chk
    s_sub_u32       s29, s11, 1
    s_and_b32       s30, s11, s29
    s_cmp_eq_u32    s30, 0
    s_cbranch_scc0  .Lscsfa_mod_loop
    s_and_b32       s28, s28, s29
    s_branch        .Lscsfa_pos_ok
.Lscsfa_mod_loop:
    s_cmp_lt_u32    s28, s11
    s_cbranch_scc1  .Lscsfa_pos_ok
    s_sub_u32       s28, s28, s11
    s_branch        .Lscsfa_mod_loop
.Lscsfa_full_chk:
    s_cmp_lt_u32    s28, s11
    s_cbranch_scc0  .Lscsfa_next

.Lscsfa_pos_ok:
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lscsfa_quant
    v_mul_f32       v38, v28, v28
    v_fma_f32       v38, v29, v29, v38
    v_fma_f32       v38, v30, v30, v38
    v_fma_f32       v38, v31, v31, v38
    SPEC_DPP_WAVE32_SUM v38, v39
    s_bitcmp1_b32   s18, 1
    s_cbranch_scc1  .Lscsfa_v_rmsnorm
    v_sqrt_f32      v38, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rcp_f32       v38, v38
    v_mul_f32       v38, s13, v38
    v_min_f32       v38, 1.0, v38
    s_branch        .Lscsfa_apply_post
.Lscsfa_v_rmsnorm:
    v_mul_f32       v38, 0x3C000000, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rsq_f32       v38, v38
.Lscsfa_apply_post:
    v_mul_f32       v28, v28, v38
    v_mul_f32       v29, v29, v38
    v_mul_f32       v30, v30, v38
    v_mul_f32       v31, v31, v38

.Lscsfa_quant:
    v_and_b32       v38, 0x7FFFFFFF, v28
    v_and_b32       v39, 0x7FFFFFFF, v29
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v30
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v31
    v_max_f32       v38, v38, v39
    SPEC_DPP_WAVE32_MAX v38, v39

    v_mul_f32       v38, s25, v38
    v_max_f32       v38, s26, v38
    v_rcp_f32       v39, v38

    v_mul_f32       v28, v28, v39
    v_mul_f32       v29, v29, v39
    v_mul_f32       v30, v30, v39
    v_mul_f32       v31, v31, v39
    SPEC_ENCODE_FP8_E4M3 v40, v28, v42, v43, v44
    SPEC_ENCODE_FP8_E4M3 v41, v29, v42, v43, v44
    v_lshlrev_b32   v41, 8, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v30, v42, v43, v44
    v_lshlrev_b32   v41, 16, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v31, v42, v43, v44
    v_lshlrev_b32   v41, 24, v41
    v_or_b32        v40, v40, v41

    s_mul_i32       s31, s14, s11
    s_add_u32       s31, s31, s28               ; slot = kv_head * max_seq + p_m
    s_lshl_b32      s32, s31, 7                 ; slot * 128 B
    v_lshlrev_b32   v41, 2, v0
    v_add_nc_u32    v41, s32, v41
    global_store_dword v41, v40, s[6:7]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s33, vcc_lo
    s_lshl_b32      s32, s31, 3
    s_bitcmp1_b32   s18, 1
    s_cbranch_scc0  .Lscsfa_sc_st
    s_add_u32       s32, s32, 4
.Lscsfa_sc_st:
    v_mov_b32       v41, s32
    global_store_dword v41, v38, s[8:9]
    s_or_b32        exec_lo, exec_lo, s33

.Lscsfa_next:
    v_add_nc_u32    v36, s23, v36
    s_add_u32       s21, s21, 1
    s_cmp_lt_u32    s21, s20
    s_cbranch_scc1  .Lscsfa_loop

    s_bitcmp1_b32   s18, 2
    s_cbranch_scc1  .Lscsfa_exit
    s_cmp_eq_u32    s20, s16
    s_cbranch_scc0  .Lscsfa_exit
    global_store_dwordx4 v3,  v[4:7],   s[4:5]
    v_add_nc_u32    v36, s23, v3
    global_store_dwordx4 v36, v[8:11],  s[4:5]
    v_add_nc_u32    v36, s23, v36
    global_store_dwordx4 v36, v[12:15], s[4:5]

.Lscsfa_exit:
    s_endpgm
    .space 512, 0


; ============================================================================
; Wave-7 Pillar 1A: sconv4_kv_dual_fp8_append_m (All 48 Virtual Layers, 1 Dispatch!)
;   Fuses BOTH K (tgid_x = 0..H_kv-1) and V (tgid_x = H_kv..2*H_kv-1) into ONE
;   single PM4 dispatch per virtual layer (eliminating 48 dispatches & 1,200+
;   SH_REG writes per token across all 40 SWA static + 8 Full-Attn dynamic layers!).
;
;   128-byte dual descriptor at desc_va (bytes 0..63 = K side, 64..127 = V side):
;     +0x00: uint64_t x_ptr        (FP32[M, H_kv * 128])
;     +0x08: uint64_t static_w_ptr (static: BF16[D, 4]; dynamic: BF16[4, D])
;     +0x10: uint64_t dyn_w_ptr    (dynamic: FP32[M, H_kv, 4]; static: 0)
;     +0x18: uint64_t state_ptr    (FP32[3, H_kv * 128])
;     +0x20: uint64_t kv_cache_ptr (uint8_t[H_kv, max_seq, 128])
;     +0x28: uint64_t kv_scale_ptr (float[H_kv, max_seq, 2])
;     +0x30: uint32_t side_flags   (bit0=is_full, bit1=is_v, bit4=is_dynamic)
;     +0x34: uint32_t clip_bits    (K: FP32 clip bits, 0=off; V: non-zero=RMSNorm)
;
;   User SGPRs (7):
;     s[0:1] = desc_va
;     s2     = seq_pos      (PATCHABLE in Retained-IB at ud[2] — 1 patch/layer!)
;     s3     = max_seq
;     s4     = M
;     s5     = num_kv_heads (8)
;     s6     = rt_flags     (bit2=read_only_state, bit3=tail3_copy)
;   System SGPRs (needs_tgid_y=1):
;     s7 = tgid_x (0 .. 2*num_kv_heads - 1)
;     s8 = tgid_y (0 .. ceil(M/8) - 1)
;   Launch: vgprs=48, sgprs=48, user_sgprs=7, lds_bytes=0,
;           grid=(2 * num_kv_heads, (M + 7) / 8, 1), block=(32, 1, 1)
; ============================================================================
.macro SCONV_STATIC_DUAL_CH yreg, creg, r2reg, r1reg, r0reg, wlo, whi
    v_lshlrev_b32   v38, 16, \wlo               ; w0 (lag3)
    v_and_b32       v39, 0xFFFF0000, \wlo       ; w1 (lag2)
    v_lshlrev_b32   v40, 16, \whi               ; w2 (lag1)
    v_and_b32       v41, 0xFFFF0000, \whi       ; w3 (lag0)
    v_mul_f32       \yreg, v38, \r0reg
    v_fma_f32       \yreg, v39, \r1reg, \yreg
    v_fma_f32       \yreg, v40, \r2reg, \yreg
    v_fma_f32       \yreg, v41, \creg,  \yreg
    v_add_f32       \yreg, \yreg, \creg
    v_mul_f32       \yreg, s28, \yreg           ; * (1 / sqrt(5))
.endm

.macro SCDU_LOAD_ANCESTOR areg, vbase, lbl
    s_cmp_lt_i32    \areg, 0
    s_cbranch_scc1  .Lscdu_anc_st_\lbl
    s_mul_i32       s32, \areg, s25
    v_add_nc_u32    v37, s32, v3
    global_load_dwordx4 v[\vbase:\vbase+3], v37, s[0:1]
    s_branch        .Lscdu_anc_dn_\lbl
.Lscdu_anc_st_\lbl:
    s_add_i32       s32, \areg, 3
    s_mul_i32       s32, s32, s25
    v_add_nc_u32    v37, s32, v3
    global_load_dwordx4 v[\vbase:\vbase+3], v37, s[6:7]
.Lscdu_anc_dn_\lbl:
.endm

.globl sconv4_kv_dual_fp8_append_m
.p2align 8
.type sconv4_kv_dual_fp8_append_m,@function

sconv4_kv_dual_fp8_append_m:
    s_mov_b32       s42, s0
    s_mov_b32       s43, s1
    s_cmp_lt_u32    s7, s5
    s_cbranch_scc1  .Lscdu_side_k
    s_sub_u32       s16, s7, s5                 ; kv_head = tgid_x - num_kv_heads
    s_cmp_lt_u32    s16, s5
    s_cbranch_scc0  .Lscdu_exit
    s_add_u32       s42, s42, 64                ; V side descriptor at +64 B
    s_addc_u32      s43, s43, 0
    s_branch        .Lscdu_desc_load
.Lscdu_side_k:
    s_mov_b32       s16, s7                     ; K side kv_head = tgid_x

.Lscdu_desc_load:
    s_mov_b32       s12, s2                     ; seq_pos
    s_mov_b32       s13, s3                     ; max_seq
    s_mov_b32       s18, s4                     ; M
    s_mov_b32       s19, s5                     ; num_kv_heads
    s_mov_b32       s20, s6                     ; rt_flags
    s_mov_b32       s17, s8                     ; tgid_y
    s_lshl_b32      s21, s17, 3                 ; m0 = tgid_y * 8

    s_cmp_lt_u32    s21, s18
    s_cbranch_scc0  .Lscdu_exit
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lscdu_exit

    ; Fetch 64-byte side descriptor via Scalar Data Cache (K$)
    s_load_dwordx4  s[0:3],   s[42:43], 0x00    ; s[0:1]=x_ptr, s[2:3]=static_w_ptr
    s_load_dwordx4  s[4:7],   s[42:43], 0x10    ; s[4:5]=dyn_w_ptr, s[6:7]=state_ptr
    s_load_dwordx4  s[8:11],  s[42:43], 0x20    ; s[8:9]=kv_cache_ptr, s[10:11]=kv_scale_ptr
    s_load_dwordx2  s[14:15], s[42:43], 0x30    ; s14=side_flags, s15=clip_bits
    s_load_dwordx2  s[44:45], s[42:43], 0x38    ; s[44:45]=tree_parent_ptr (0 = linear)
    s_waitcnt       lgkmcnt(0)
    s_or_b32        s20, s20, s14               ; flags: bit0=full, bit1=is_v, bit2=ro, bit3=tail3, bit4=is_dyn

    s_lshl_b32      s24, s19, 7                 ; D = num_kv_heads * 128
    s_lshl_b32      s25, s24, 2                 ; D * 4 B (FP32 token/state stride)

    s_lshl_b32      s27, s16, 7                 ; kv_head * 128
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4
    v_add_nc_u32    v1, s27, v1                 ; c0 = kv_head * 128 + lane * 4
    v_lshlrev_b32   v3, 2, v1                   ; c0 * 4 B (FP32 x/state offset)

    ; flags bit3 (0x08): race-free tail-3 state commit for M >= 3 (after M > 8 parallel FIR!)
    s_bitcmp1_b32   s20, 3
    s_cbranch_scc0  .Lscdu_normal
    s_cmp_ge_u32    s18, 3
    s_cbranch_scc0  .Lscdu_exit
    s_sub_u32       s27, s18, 3
    s_mul_i32       s27, s27, s25               ; (M - 3) * D * 4 B
    v_add_nc_u32    v36, s27, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v3,  v[4:7],   s[6:7]
    v_add_nc_u32    v36, s25, v3
    global_store_dwordx4 v36, v[8:11],  s[6:7]
    v_add_nc_u32    v36, s25, v36
    global_store_dwordx4 v36, v[12:15], s[6:7]
    s_endpgm

.Lscdu_normal:
    s_add_u32       s22, s21, 8
    s_min_u32       s22, s22, s18               ; m_end = min(m0 + 8, M)

    ; Load static tap weights (layout differs: dynamic=BF16[4,D], static=BF16[D,4])
    s_bitcmp1_b32   s20, 4
    s_cbranch_scc0  .Lscdu_w_static
    s_lshl_b32      s26, s24, 1                 ; D * 2 B (BF16 row stride)
    v_lshlrev_b32   v2, 1, v1                   ; c0 * 2 B
    global_load_dwordx2 v[16:17], v2, s[2:3]    ; lag0
    v_add_nc_u32    v37, s26, v2
    global_load_dwordx2 v[18:19], v37, s[2:3]   ; lag1
    v_add_nc_u32    v37, s26, v37
    global_load_dwordx2 v[20:21], v37, s[2:3]   ; lag2
    v_add_nc_u32    v37, s26, v37
    global_load_dwordx2 v[22:23], v37, s[2:3]   ; lag3
    s_mov_b32       s28, 0x3EAAAAAB             ; 1.0f / 3.0f
    s_branch        .Lscdu_fir_init

.Lscdu_w_static:
    v_lshlrev_b32   v2, 3, v1                   ; c0 * 8 B (BF16[D, 4])
    global_load_dwordx4 v[16:19], v2, s[2:3]
    global_load_dwordx4 v[20:23], v2, s[2:3] offset:16
    s_mov_b32       s28, 0x3EE4F92E             ; 1.0f / sqrt(5.0f)

.Lscdu_fir_init:
    s_or_b32        s32, s44, s45
    s_cmp_eq_u32    s32, 0
    s_cbranch_scc0  .Lscdu_init_wait
    s_cmp_eq_u32    s21, 0
    s_cbranch_scc0  .Lscdu_fir_from_x
    global_load_dwordx4 v[4:7],   v3, s[6:7]    ; r0 (t-3)
    v_add_nc_u32    v36, s25, v3
    global_load_dwordx4 v[8:11],  v36, s[6:7]   ; r1 (t-2)
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[6:7]   ; r2 (t-1)
    s_branch        .Lscdu_init_wait

.Lscdu_fir_from_x:
    s_sub_u32       s27, s21, 3
    s_mul_i32       s27, s27, s25               ; (m0 - 3) * D * 4 B
    v_add_nc_u32    v36, s27, v3
    global_load_dwordx4 v[4:7],   v36, s[0:1]   ; r0 = x[m0 - 3]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[8:11],  v36, s[0:1]   ; r1 = x[m0 - 2]
    v_add_nc_u32    v36, s25, v36
    global_load_dwordx4 v[12:15], v36, s[0:1]   ; r2 = x[m0 - 1]

.Lscdu_init_wait:
    s_waitcnt       vmcnt(0)

    s_mov_b32       s29, 0x3B124925             ; 1.0f / 448.0f
    s_mov_b32       s30, 0x2B8CBCCC             ; 1e-12f floor
    s_lshl_b32      s27, s19, 4                 ; num_kv_heads * 16 B (dyn_w token stride)
    s_mul_i32       s26, s21, s27               ; m0 * dyn_w_stride
    s_lshl_b32      s40, s16, 4                 ; kv_head * 16 B
    s_add_u32       s26, s26, s40               ; running dyn_w offset at (m0, kv_head)
    s_mul_i32       s40, s21, s25               ; m0 * D * 4 B
    v_add_nc_u32    v36, s40, v3                ; running x byte offset at m0
    s_mov_b32       s23, s21                    ; m = m0 .. m_end - 1

.Lscdu_loop:
    s_or_b32        s32, s44, s45
    s_cmp_eq_u32    s32, 0
    s_cbranch_scc1  .Lscdu_do_step
    ; S1 U04: Branching-tree 3-hop ancestor walk (read-only state)
    s_lshl_b32      s32, s23, 2
    s_load_dword    s33, s[44:45], s32
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s33, 0
    s_cbranch_scc0  .Lscdu_tw2
    s_mov_b32       s33, -1
    s_mov_b32       s34, -2
    s_mov_b32       s35, -3
    s_branch        .Lscdu_tw_ok
.Lscdu_tw2:
    s_lshl_b32      s32, s33, 2
    s_load_dword    s34, s[44:45], s32
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s34, 0
    s_cbranch_scc0  .Lscdu_tw3
    s_mov_b32       s34, -1
    s_mov_b32       s35, -2
    s_branch        .Lscdu_tw_ok
.Lscdu_tw3:
    s_lshl_b32      s32, s34, 2
    s_load_dword    s35, s[44:45], s32
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s35, 0
    s_cbranch_scc0  .Lscdu_tw_ok
    s_mov_b32       s35, -1
.Lscdu_tw_ok:
    SCDU_LOAD_ANCESTOR s33, 12, a1
    SCDU_LOAD_ANCESTOR s34, 8,  a2
    SCDU_LOAD_ANCESTOR s35, 4,  a3

.Lscdu_do_step:
    s_bitcmp1_b32   s20, 4
    s_cbranch_scc0  .Lscdu_step_static
    s_load_dwordx4  s[36:39], s[4:5], s26
    global_load_dwordx4 v[24:27], v36, s[0:1]
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_mov_b32       v32, s36
    v_mov_b32       v33, s37
    v_mov_b32       v34, s38
    v_mov_b32       v35, s39
    SCONV_FUSED_CH 0, v28, v24, v12, v8,  v4, v16, v18, v20, v22, 0
    SCONV_FUSED_CH 1, v29, v25, v13, v9,  v5, v16, v18, v20, v22, 1
    SCONV_FUSED_CH 2, v30, v26, v14, v10, v6, v17, v19, v21, v23, 0
    SCONV_FUSED_CH 3, v31, v27, v15, v11, v7, v17, v19, v21, v23, 1
    s_branch        .Lscdu_shift

.Lscdu_step_static:
    global_load_dwordx4 v[24:27], v36, s[0:1]
    s_waitcnt       vmcnt(0)
    SCONV_STATIC_DUAL_CH v28, v24, v12, v8,  v4, v16, v17
    SCONV_STATIC_DUAL_CH v29, v25, v13, v9,  v5, v18, v19
    SCONV_STATIC_DUAL_CH v30, v26, v14, v10, v6, v20, v21
    SCONV_STATIC_DUAL_CH v31, v27, v15, v11, v7, v22, v23

.Lscdu_shift:
    s_or_b32        s32, s44, s45
    s_cmp_eq_u32    s32, 0
    s_cbranch_scc0  .Lscdu_after_shift
    v_mov_b32       v4,  v8
    v_mov_b32       v5,  v9
    v_mov_b32       v6,  v10
    v_mov_b32       v7,  v11
    v_mov_b32       v8,  v12
    v_mov_b32       v9,  v13
    v_mov_b32       v10, v14
    v_mov_b32       v11, v15
    v_mov_b32       v12, v24
    v_mov_b32       v13, v25
    v_mov_b32       v14, v26
    v_mov_b32       v15, v27
.Lscdu_after_shift:

    s_add_u32       s31, s12, s23
    s_bitcmp1_b32   s20, 0
    s_cbranch_scc1  .Lscdu_full_chk
    s_sub_u32       s32, s13, 1
    s_and_b32       s33, s13, s32
    s_cmp_eq_u32    s33, 0
    s_cbranch_scc0  .Lscdu_mod_loop
    s_and_b32       s31, s31, s32
    s_branch        .Lscdu_pos_ok
.Lscdu_mod_loop:
    s_cmp_lt_u32    s31, s13
    s_cbranch_scc1  .Lscdu_pos_ok
    s_sub_u32       s31, s31, s13
    s_branch        .Lscdu_mod_loop
.Lscdu_full_chk:
    s_cmp_lt_u32    s31, s13
    s_cbranch_scc0  .Lscdu_next

.Lscdu_pos_ok:
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lscdu_quant
    v_mul_f32       v38, v28, v28
    v_fma_f32       v38, v29, v29, v38
    v_fma_f32       v38, v30, v30, v38
    v_fma_f32       v38, v31, v31, v38
    SPEC_DPP_WAVE32_SUM v38, v39
    s_bitcmp1_b32   s20, 1
    s_cbranch_scc1  .Lscdu_v_rmsnorm
    v_sqrt_f32      v38, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rcp_f32       v38, v38
    v_mul_f32       v38, s15, v38
    v_min_f32       v38, 1.0, v38
    s_branch        .Lscdu_apply_post
.Lscdu_v_rmsnorm:
    v_mul_f32       v38, 0x3C000000, v38
    v_add_f32       v38, 0x358637BD, v38
    v_rsq_f32       v38, v38
.Lscdu_apply_post:
    v_mul_f32       v28, v28, v38
    v_mul_f32       v29, v29, v38
    v_mul_f32       v30, v30, v38
    v_mul_f32       v31, v31, v38

.Lscdu_quant:
    v_and_b32       v38, 0x7FFFFFFF, v28
    v_and_b32       v39, 0x7FFFFFFF, v29
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v30
    v_max_f32       v38, v38, v39
    v_and_b32       v39, 0x7FFFFFFF, v31
    v_max_f32       v38, v38, v39
    SPEC_DPP_WAVE32_MAX v38, v39

    v_mul_f32       v38, s29, v38
    v_max_f32       v38, s30, v38
    v_rcp_f32       v39, v38

    v_mul_f32       v28, v28, v39
    v_mul_f32       v29, v29, v39
    v_mul_f32       v30, v30, v39
    v_mul_f32       v31, v31, v39
    SPEC_ENCODE_FP8_E4M3 v40, v28, v42, v43, v44
    SPEC_ENCODE_FP8_E4M3 v41, v29, v42, v43, v44
    v_lshlrev_b32   v41, 8, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v30, v42, v43, v44
    v_lshlrev_b32   v41, 16, v41
    v_or_b32        v40, v40, v41
    SPEC_ENCODE_FP8_E4M3 v41, v31, v42, v43, v44
    v_lshlrev_b32   v41, 24, v41
    v_or_b32        v40, v40, v41

    s_mul_i32       s33, s16, s13
    s_add_u32       s33, s33, s31               ; slot = kv_head * max_seq + p_m
    s_lshl_b32      s34, s33, 7                 ; slot * 128 B
    v_lshlrev_b32   v41, 2, v0
    v_add_nc_u32    v41, s34, v41
    global_store_dword v41, v40, s[8:9]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s35, vcc_lo
    s_lshl_b32      s34, s33, 3
    s_bitcmp1_b32   s20, 1
    s_cbranch_scc0  .Lscdu_sc_st
    s_add_u32       s34, s34, 4
.Lscdu_sc_st:
    v_mov_b32       v41, s34
    global_store_dword v41, v38, s[10:11]
    s_or_b32        exec_lo, exec_lo, s35

.Lscdu_next:
    v_add_nc_u32    v36, s25, v36
    s_add_u32       s26, s26, s27
    s_add_u32       s23, s23, 1
    s_cmp_lt_u32    s23, s22
    s_cbranch_scc1  .Lscdu_loop

    s_bitcmp1_b32   s20, 2
    s_cbranch_scc1  .Lscdu_exit
    s_cmp_eq_u32    s22, s18
    s_cbranch_scc0  .Lscdu_exit
    global_store_dwordx4 v3,  v[4:7],   s[6:7]
    v_add_nc_u32    v36, s25, v3
    global_store_dwordx4 v36, v[8:11],  s[6:7]
    v_add_nc_u32    v36, s25, v36
    global_store_dwordx4 v36, v[12:15], s[6:7]

.Lscdu_exit:
    s_endpgm
    .space 512, 0





