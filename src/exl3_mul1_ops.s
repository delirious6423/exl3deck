; ============================================================================
; exl3_mul1_ops.s — P3 Zero-LUT EXL3 `mul1` (K=2..8) & QSA Sparse Flash-Attention
;
; Target: AMD Van Gogh / Steam Deck OLED (RDNA 2, gfx1033, Wave32)
;   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033
;
; Hard Kernel Gates:
;   - 0 scratch / VGPR spills (SCRATCH_EN=0)
;   - All kernels <= 64 VGPRs, <= 106 effective SGPRs, 0 B LDS, 0 DS bank conflicts
;
; Kernels (all 256-byte aligned for PM4 COMPUTE_PGM_LO):
;   1. exl3_mul1_gemv_k          — Exact ExLlamaV3 `mul1` zero-LUT GEMV (K=2..8)
;                                  h = cw16 * 0x83DCD12D
;                                  t16 = v_dot4_u32_u8(h, 0x01010101, 0x6400)  [= fp16(1024+t)]
;                                  w16 = v_pk_fma_f16(pair, 0x1EEE1EEE, 0xC931C931)
;                                  + v_dot2_f32_f16 accumulation, 0 B LDS!
;   2. exl3_mul1_gemm_m          — Multi-token (4-token tiled) `mul1` EXL3 GEMM (K=2..8)
;                                  4x weight & decode amortization, <= 56 VGPRs, 0 B LDS!
;   3. qsa_sparse_flash_attn_f16 — Wave32 non-WMMA Qwen4 QSA Top-K Sparse Flash-Attention
;                                  (head_dim=128, GQA, arbitrary block gather, L10 reverse
;                                   block/token traversal + deferred attention sink, 0 B LDS)
; ============================================================================

.text

; ----------------------------------------------------------------------------
; Macro: MUL1_DECODE_PAIR
;   Decodes two 16-bit EXL3 `mul1` codewords (\cw_lo -> f16 lo, \cw_hi -> f16 hi)
;   into packed f16x2 in \dst using exact ExLlamaV3 procedural math:
;     h   = (cw16 * 0x83DCD12D) mod 2^32
;     t16 = v_dot4_u32_u8(h, 0x01010101, 0x00006400)  // exact fp16(1024 + sum_bytes(h))
;     w   = v_pk_fma_f16(pack(t16_hi, t16_lo), 0x1EEE1EEE, 0xC931C931)
;   Operands: \v_ones=0x01010101 (VGPR), \s_6400=0x6400 (SGPR),
;             \v_a=0x1EEE1EEE (VGPR), \s_b=0xC931C931 (SGPR), \s_mult=0x83DCD12D (SGPR).
; ----------------------------------------------------------------------------
.macro MUL1_DECODE_PAIR dst, cw_lo, cw_hi, s_mult, v_ones, s_6400, v_a, s_b, t0, t1
    v_mul_lo_u32    \t0, \cw_lo, \s_mult
    v_mul_lo_u32    \t1, \cw_hi, \s_mult
    v_dot4_u32_u8   \t0, \t0, \v_ones, \s_6400
    v_dot4_u32_u8   \t1, \t1, \v_ones, \s_6400
    v_lshl_or_b32   \dst, \t1, 16, \t0
    v_pk_fma_f16    \dst, \dst, \v_a, \s_b
.endm

; ----------------------------------------------------------------------------
; Macro: EXL3_DQ_OFFSETS_3DW
;   Computes cyclic 3-dword byte offsets (v_i2=d0, v_i1=d1, v_i0=d2) and bit
;   shift v_s2 for ANY EXL3 trellis bitwidth K in [2..8] (D = 8 * K dwords):
;     v_end = (lane + 1) * D
;     s2    = (-v_end) & 31
;     i2    = (v_end - 1) >> 5
;     i1    = (i2 - 1) mod D
;     i0    = (i1 - 1) mod D
; ----------------------------------------------------------------------------
.macro EXL3_DQ_OFFSETS_3DW v_i0, v_i1, v_i2, v_s2, v_tmp, s_dwords, s_dm1
    v_add_nc_u32    \v_tmp, 1, v0
    v_mul_lo_u32    \v_tmp, \v_tmp, \s_dwords   ; v_end = (lane + 1) * 8 * k_bits
    v_sub_nc_u32    \v_s2, 0, \v_tmp
    v_and_b32       \v_s2, 31, \v_s2            ; s2 = (-v_end) & 31
    v_sub_nc_u32    \v_i2, \v_tmp, 1
    v_lshrrev_b32   \v_i2, 5, \v_i2             ; i2 in [0..D-1]
    ; i1 = (i2 == 0) ? (D - 1) : (i2 - 1)
    v_sub_nc_u32    \v_i1, \v_i2, 1
    v_cmp_eq_u32    vcc_lo, 0, \v_i2
    v_cndmask_b32   \v_i1, \v_i1, \s_dm1, vcc_lo
    ; i0 = (i1 == 0) ? (D - 1) : (i1 - 1)
    v_sub_nc_u32    \v_i0, \v_i1, 1
    v_cmp_eq_u32    vcc_lo, 0, \v_i1
    v_cndmask_b32   \v_i0, \v_i0, \s_dm1, vcc_lo
    ; Convert dword indices -> byte offsets
    v_lshlrev_b32   \v_i2, 2, \v_i2
    v_lshlrev_b32   \v_i1, 2, \v_i1
    v_lshlrev_b32   \v_i0, 2, \v_i0
.endm

; ----------------------------------------------------------------------------
; Macro: WAVE32_REDUCE_ADD_MUL1 (pure-VALU DPP16 + v_permlanex16_b32, 0 DS)
; ----------------------------------------------------------------------------
.macro WAVE32_REDUCE_ADD_MUL1 val, tmp
    v_add_f32_dpp     \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32         \val, \val, \tmp
.endm


; ============================================================================
; 1. exl3_mul1_gemv_k
;    Zero-LUT ExLlamaV3 `mul1` EXL3 GEMV for arbitrary K in [2..8].
;    Computes y_pre[N] = x_rot_f16[K] @ Q_mul1[K, N] (1 Wave32 per 16-col tile).
;
; User SGPRs (10):
;   s[0:1] = trellis_ptr    (uint16[K_tiles, N_tiles, 16 * k_bits])
;   s[2:3] = x_rot_f16_ptr  (FP16[K_dim])
;   s[4:5] = y_pre_ptr      (FP32[N_dim])
;   s6     = K_tiles        (K_dim / 16)
;   s7     = N_tiles        (N_dim / 16)
;   s8     = k_bits         (2..8)
;   s9     = mul1_mult      (0 => default 0x83DCD12D)
; System SGPR: s10 = tgid_x (n_tile 0..N_tiles-1)
; Launch: grid=(N_tiles, 1, 1), block=(32, 1, 1), vgprs=36, sgprs=40, lds=0
; ============================================================================
.globl exl3_mul1_gemv_k
.p2align 8
.type exl3_mul1_gemv_k,@function

exl3_mul1_gemv_k:
    s_cmp_lt_u32    s10, s7
    s_cbranch_scc0  .Lmul1g_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lmul1g_exit
    s_cmp_lt_u32    s8, 2
    s_cbranch_scc1  .Lmul1g_exit
    s_cmp_gt_u32    s8, 8
    s_cbranch_scc1  .Lmul1g_exit

    ; Default mul1 multiplier = 0x83DCD12D when s9 == 0
    s_mov_b32       s15, 0x83DCD12D
    s_cmp_eq_u32    s9, 0
    s_cselect_b32   s15, s15, s9

    ; tile_dwords = 8 * k_bits; tile_bytes = 32 * k_bits; k_row_stride = N_tiles * tile_bytes
    s_lshl_b32      s11, s8, 3                  ; D = tile_dwords
    s_sub_u32       s12, s11, 1                 ; D - 1
    s_lshl_b32      s13, s8, 5                  ; tile_bytes
    s_mul_i32       s14, s7, s13                ; k_row_stride_bytes (low)
    s_mul_hi_u32    s24, s7, s13                ; k_row_stride_bytes (hi)

    ; Advance trellis_ptr to (kt=0, nt=s10): + s10 * tile_bytes (64-bit)
    s_mul_i32       s22, s10, s13
    s_mul_hi_u32    s23, s10, s13
    s_add_u32       s0, s0, s22
    s_addc_u32      s1, s1, s23

    ; Cyclic 3-dword offsets: v3=d0_off, v4=d1_off, v5=d2_off, v2=s2
    EXL3_DQ_OFFSETS_3DW v5, v4, v3, v2, v6, s11, s12

    ; Per-lane FP16 pair byte offsets in x_rot_f16 (r0 = (lane & 3) * 2):
    ;   v6 = r0 * 2 B     -> loads (x[r0], x[r1]) packed f16x2
    ;   v7 = (r0 + 8) * 2 -> loads (x[r2], x[r3]) packed f16x2
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 2, v6                   ; r0 * 2 B = (lane & 3) * 4 B
    v_add_nc_u32    v7, 16, v6                  ; (r0 + 8) * 2 B

    ; Precomputed bit-shift scalars: s18=k, s19=2k, s20=3k, s21=4k
    s_mov_b32       s18, s8
    s_lshl_b32      s19, s8, 1
    s_add_u32       s20, s19, s8
    s_lshl_b32      s21, s8, 2

    ; MUL1 procedural constants
    s_mov_b32       s16, 0x00006400             ; fp16(1024.0) base
    s_mov_b32       s17, 0xC931C931             ; packed fp16 B
    v_mov_b32       v24, 0x01010101             ; byte-sum dot4 mask
    v_mov_b32       v25, 0x1EEE1EEE             ; packed fp16 A

    ; Accumulators for col c0 = lane>>2 and c1 = (lane>>2) + 8
    v_mov_b32       v16, 0                      ; acc_c0
    v_mov_b32       v17, 0                      ; acc_c1

.macro MUL1_COMPUTE_TILE d0, d1, d2, xr01, xr23
    ; Right-align 96-bit (d2, d1, d0) by s2 -> (d2=hi, d1=mid, d0=lo)
    v_alignbit_b32  \d0, \d1, \d0, v2           ; lo
    v_alignbit_b32  \d1, \d2, \d1, v2           ; mid
    v_lshrrev_b32   \d2, v2,  \d2               ; hi

    ; --- Column c1: m=0 (r3), m=1 (r2) -> dot with xr23 ---
    v_and_b32       v13, 0xFFFF, \d0            ; cw_m0 (r3 -> hi f16)
    v_alignbit_b32  v14, \d1, \d0, s18          ; cw_m1 (r2 -> lo f16)
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v17, v15, \xr23, v17

    ; --- Column c1: m=2 (r1), m=3 (r0) -> dot with xr01 ---
    v_alignbit_b32  v13, \d1, \d0, s19          ; cw_m2 (r1 -> hi f16)
    v_and_b32       v13, 0xFFFF, v13
    v_alignbit_b32  v14, \d1, \d0, s20          ; cw_m3 (r0 -> lo f16)
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v17, v15, \xr01, v17

    ; Shift (hi, mid, lo) right by 4 * k_bits (<= 32)
    s_cmp_eq_u32    s21, 32
    s_cbranch_scc1  1f
    v_alignbit_b32  \d0, \d1, \d0, s21
    v_alignbit_b32  \d1, \d2, \d1, s21
    s_branch        2f
1:
    v_mov_b32       \d0, \d1
    v_mov_b32       \d1, \d2
2:
    ; --- Column c0: m=4 (r3), m=5 (r2) -> dot with xr23 ---
    v_and_b32       v13, 0xFFFF, \d0            ; cw_m4 (r3 -> hi f16)
    v_alignbit_b32  v14, \d1, \d0, s18          ; cw_m5 (r2 -> lo f16)
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v16, v15, \xr23, v16

    ; --- Column c0: m=6 (r1), m=7 (r0) -> dot with xr01 ---
    v_alignbit_b32  v13, \d1, \d0, s19          ; cw_m6 (r1 -> hi f16)
    v_and_b32       v13, 0xFFFF, v13
    v_alignbit_b32  v14, \d1, \d0, s20          ; cw_m7 (r0 -> lo f16)
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v16, v15, \xr01, v16
.endm

.macro MUL1_LOAD_TILE d0, d1, d2, xr01, xr23
    global_load_dword \d0, v3, s[0:1] slc
    global_load_dword \d1, v4, s[0:1] slc
    v_mov_b32         \d2, 0
    s_cmp_gt_u32      s8, 4
    s_cbranch_scc0    1f
    global_load_dword \d2, v5, s[0:1] slc
1:
    global_load_dword \xr01, v6, s[2:3]
    global_load_dword \xr23, v7, s[2:3]
    s_add_u32         s0, s0, s14
    s_addc_u32        s1, s1, s24
    s_add_u32         s2, s2, 32
    s_addc_u32        s3, s3, 0
.endm

.macro MUL1_WAIT_PREFETCH
    s_cmp_gt_u32    s8, 4
    s_cbranch_scc1  1f
    s_waitcnt       vmcnt(4)
    s_branch        2f
1:
    s_waitcnt       vmcnt(5)
2:
.endm

    ; Depth-2 ping-pong software pipeline (Buf A: v10,v11,v12,v18,v19 | Buf B: v26,v27,v28,v29,v30)
    MUL1_LOAD_TILE v10, v11, v12, v18, v19
    s_mov_b32       s25, 1                      ; next_kt = 1

.Lmul1g_k_loop:
    ; Phase A: prefetch next tile into Buf B while computing Buf A
    s_cmp_lt_u32    s25, s6
    s_cbranch_scc0  .Lmul1g_tail_a
    MUL1_LOAD_TILE v26, v27, v28, v29, v30
    s_add_u32       s25, s25, 1
    MUL1_WAIT_PREFETCH
    MUL1_COMPUTE_TILE v10, v11, v12, v18, v19

    ; Phase B: prefetch next tile into Buf A while computing Buf B
    s_cmp_lt_u32    s25, s6
    s_cbranch_scc0  .Lmul1g_tail_b
    MUL1_LOAD_TILE v10, v11, v12, v18, v19
    s_add_u32       s25, s25, 1
    MUL1_WAIT_PREFETCH
    MUL1_COMPUTE_TILE v26, v27, v28, v29, v30
    s_branch        .Lmul1g_k_loop

.Lmul1g_tail_a:
    s_waitcnt       vmcnt(0)
    MUL1_COMPUTE_TILE v10, v11, v12, v18, v19
    s_branch        .Lmul1g_k_done

.Lmul1g_tail_b:
    s_waitcnt       vmcnt(0)
    MUL1_COMPUTE_TILE v26, v27, v28, v29, v30

.Lmul1g_k_done:

    ; Pure-VALU 4-lane reduction across (lane & 3) = 0..3
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    ; Lanes (lane & 3) == 0 store y_pre[n_tile*16 + c0] and y_pre[n_tile*16 + c1]
    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lmul1g_exit

    s_lshl_b32      s27, s10, 6                 ; n_tile * 16 * 4 B
    s_add_u32       s4, s4, s27
    s_addc_u32      s5, s5, 0

    v_lshrrev_b32   v22, 2, v0                  ; c0 = lane >> 2 (0..7)
    v_lshlrev_b32   v22, 2, v22                 ; c0 * 4 B
    v_add_nc_u32    v23, 32, v22                ; (c0 + 8) * 4 B

    global_store_dword v22, v16, s[4:5]
    global_store_dword v23, v17, s[4:5]

.Lmul1g_exit:
    s_endpgm


; ============================================================================
; 2. exl3_mul1_gemm_m
;    Multi-token (4-token register-tiled) Zero-LUT `mul1` EXL3 GEMM (K=2..8).
;    Amortizes weight fetch & procedural `mul1` decode across up to 4 tokens/WG!
;
; User SGPRs (11):
;   s[0:1] = trellis_ptr    (uint16[K_tiles, N_tiles, 16 * k_bits])
;   s[2:3] = x_rot_f16_ptr  (FP16[M, K_dim])
;   s[4:5] = y_pre_ptr      (FP32[M, N_dim])
;   s6     = K_tiles        (K_dim / 16)
;   s7     = N_tiles        (N_dim / 16)
;   s8     = k_bits         (2..8)
;   s9     = M              (total tokens >= 1)
;   s10    = mul1_mult      (0 => default 0x83DCD12D)
; System SGPRs (needs_tgid_y=true):
;   s11 = tgid_x (n_tile 0..N_tiles-1)
;   s12 = tgid_y (m_tile 0..ceil(M/4)-1, handles tokens m0..m0+3)
; Launch: grid=(N_tiles, (M+3)/4, 1), block=(32, 1, 1), vgprs=52, sgprs=48, lds=0
; ============================================================================
.globl exl3_mul1_gemm_m
.p2align 8
.type exl3_mul1_gemm_m,@function

exl3_mul1_gemm_m:
    s_cmp_lt_u32    s11, s7
    s_cbranch_scc0  .Lmul1m_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lmul1m_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lmul1m_exit
    s_cmp_lt_u32    s8, 2
    s_cbranch_scc1  .Lmul1m_exit
    s_cmp_gt_u32    s8, 8
    s_cbranch_scc1  .Lmul1m_exit

    s_lshl_b32      s26, s12, 2                 ; m0 = tgid_y * 4
    s_cmp_lt_u32    s26, s9
    s_cbranch_scc0  .Lmul1m_exit
    s_sub_u32       s27, s9, s26                ; m_rem = min(4, M - m0)
    s_min_u32       s27, s27, 4

    s_mov_b32       s15, 0x83DCD12D
    s_cmp_eq_u32    s10, 0
    s_cselect_b32   s15, s15, s10

    ; tile_dwords, tile_bytes, k_row_stride
    s_lshl_b32      s13, s8, 3                  ; D
    s_sub_u32       s14, s13, 1                 ; D - 1
    s_lshl_b32      s22, s8, 5                  ; tile_bytes
    s_mul_i32       s23, s7, s22                ; k_row_stride_lo
    s_mul_hi_u32    s24, s7, s22                ; k_row_stride_hi

    ; Advance trellis_ptr to (kt=0, nt=s11)
    s_mul_i32       s28, s11, s22
    s_mul_hi_u32    s29, s11, s22
    s_add_u32       s0, s0, s28
    s_addc_u32      s1, s1, s29

    ; x_tok_stride = K_tiles * 32 B; advance x_ptr to token m0 (64-bit)
    s_lshl_b32      s30, s6, 5                  ; K_dim * 2 B
    s_mul_i32       s28, s26, s30
    s_mul_hi_u32    s29, s26, s30
    s_add_u32       s2, s2, s28
    s_addc_u32      s3, s3, s29

    ; Clamped per-token X row base offsets (s31=tok1, s32=tok2, s33=tok3)
    s_mov_b32       s31, 0
    s_cmp_gt_u32    s27, 1
    s_cselect_b32   s31, s30, s31
    s_lshl_b32      s34, s30, 1
    s_mov_b32       s32, 0
    s_cmp_gt_u32    s27, 2
    s_cselect_b32   s32, s34, s32
    s_add_u32       s35, s34, s30
    s_mov_b32       s33, 0
    s_cmp_gt_u32    s27, 3
    s_cselect_b32   s33, s35, s33

    EXL3_DQ_OFFSETS_3DW v5, v4, v3, v2, v6, s13, s14

    ; Per-lane X byte offsets for all 4 tokens
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 2, v6                   ; tok0 r01
    v_add_nc_u32    v7, 16, v6                  ; tok0 r23
    v_add_nc_u32    v8,  s31, v6                ; tok1 r01
    v_add_nc_u32    v9,  s31, v7                ; tok1 r23
    v_add_nc_u32    v40, s32, v6                ; tok2 r01
    v_add_nc_u32    v41, s32, v7                ; tok2 r23
    v_add_nc_u32    v42, s33, v6                ; tok3 r01
    v_add_nc_u32    v43, s33, v7                ; tok3 r23

    ; Bit-shift scalars & MUL1 constants
    s_mov_b32       s18, s8
    s_lshl_b32      s19, s8, 1
    s_add_u32       s20, s19, s8
    s_lshl_b32      s21, s8, 2
    s_mov_b32       s16, 0x00006400
    s_mov_b32       s17, 0xC931C931
    v_mov_b32       v24, 0x01010101
    v_mov_b32       v25, 0x1EEE1EEE

    ; 8 FP32 accumulators: 4 tokens x (c0, c1)
    v_mov_b32       v26, 0                      ; t0 c0
    v_mov_b32       v27, 0                      ; t0 c1
    v_mov_b32       v28, 0                      ; t1 c0
    v_mov_b32       v29, 0                      ; t1 c1
    v_mov_b32       v30, 0                      ; t2 c0
    v_mov_b32       v31, 0                      ; t2 c1
    v_mov_b32       v32, 0                      ; t3 c0
    v_mov_b32       v33, 0                      ; t3 c1

    s_mov_b32       s25, 0                      ; kt = 0

.Lmul1m_k_loop:
    global_load_dword v10, v3, s[0:1] slc
    global_load_dword v11, v4, s[0:1] slc
    v_mov_b32         v12, 0
    s_cmp_gt_u32      s8, 4
    s_cbranch_scc0    .Lmul1m_skip_d2
    global_load_dword v12, v5, s[0:1] slc
.Lmul1m_skip_d2:
    global_load_dword v16, v6,  s[2:3]          ; t0 r01
    global_load_dword v17, v7,  s[2:3]          ; t0 r23
    global_load_dword v18, v8,  s[2:3]          ; t1 r01
    global_load_dword v19, v9,  s[2:3]          ; t1 r23
    global_load_dword v34, v40, s[2:3]          ; t2 r01
    global_load_dword v35, v41, s[2:3]          ; t2 r23
    global_load_dword v36, v42, s[2:3]          ; t3 r01
    global_load_dword v37, v43, s[2:3]          ; t3 r23
    s_waitcnt         vmcnt(0)

    v_alignbit_b32  v10, v11, v10, v2
    v_alignbit_b32  v11, v12, v11, v2
    v_lshrrev_b32   v12, v2,  v12

    ; Pair (m=0, m=1) -> c1 x r23 across all 4 tokens
    v_and_b32       v13, 0xFFFF, v10
    v_alignbit_b32  v14, v11, v10, s18
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v27, v15, v17, v27
    v_dot2_f32_f16  v29, v15, v19, v29
    v_dot2_f32_f16  v31, v15, v35, v31
    v_dot2_f32_f16  v33, v15, v37, v33

    ; Pair (m=2, m=3) -> c1 x r01 across all 4 tokens
    v_alignbit_b32  v13, v11, v10, s19
    v_and_b32       v13, 0xFFFF, v13
    v_alignbit_b32  v14, v11, v10, s20
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v27, v15, v16, v27
    v_dot2_f32_f16  v29, v15, v18, v29
    v_dot2_f32_f16  v31, v15, v34, v31
    v_dot2_f32_f16  v33, v15, v36, v33

    ; Shift 96-bit window right by 4 * k_bits
    s_cmp_eq_u32    s21, 32
    s_cbranch_scc1  .Lmul1m_sh32
    v_alignbit_b32  v10, v11, v10, s21
    v_alignbit_b32  v11, v12, v11, s21
    s_branch        .Lmul1m_c0
.Lmul1m_sh32:
    v_mov_b32       v10, v11
    v_mov_b32       v11, v12

.Lmul1m_c0:
    ; Pair (m=4, m=5) -> c0 x r23 across all 4 tokens
    v_and_b32       v13, 0xFFFF, v10
    v_alignbit_b32  v14, v11, v10, s18
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v26, v15, v17, v26
    v_dot2_f32_f16  v28, v15, v19, v28
    v_dot2_f32_f16  v30, v15, v35, v30
    v_dot2_f32_f16  v32, v15, v37, v32

    ; Pair (m=6, m=7) -> c0 x r01 across all 4 tokens
    v_alignbit_b32  v13, v11, v10, s19
    v_and_b32       v13, 0xFFFF, v13
    v_alignbit_b32  v14, v11, v10, s20
    v_and_b32       v14, 0xFFFF, v14
    MUL1_DECODE_PAIR v15, v14, v13, s15, v24, s16, v25, s17, v20, v21
    v_dot2_f32_f16  v26, v15, v16, v26
    v_dot2_f32_f16  v28, v15, v18, v28
    v_dot2_f32_f16  v30, v15, v34, v30
    v_dot2_f32_f16  v32, v15, v36, v32

    s_add_u32       s0, s0, s23
    s_addc_u32      s1, s1, s24
    s_add_u32       s2, s2, 32
    s_addc_u32      s3, s3, 0

    s_add_u32       s25, s25, 1
    s_cmp_lt_u32    s25, s6
    s_cbranch_scc1  .Lmul1m_k_loop

    ; 4-lane DPP16 reductions for all 8 accumulators
    .irp acc, v26, v27, v28, v29, v30, v31, v32, v33
        v_add_f32_dpp \acc, \acc, \acc row_xmask:1 row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \acc, \acc, \acc row_xmask:2 row_mask:0xf bank_mask:0xf
    .endr

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s36, vcc_lo
    s_cbranch_execz .Lmul1m_exit

    ; y_row_stride = N_tiles * 64 B; base_y = y_ptr + m0 * y_row_stride + n_tile * 64 B
    s_lshl_b32      s34, s7, 6                  ; N_dim * 4 B
    s_mul_i32       s28, s26, s34
    s_mul_hi_u32    s29, s26, s34
    s_lshl_b32      s35, s11, 6                 ; n_tile * 64 B
    s_add_u32       s28, s28, s35
    s_addc_u32      s29, s29, 0
    s_add_u32       s4, s4, s28
    s_addc_u32      s5, s5, s29

    v_lshrrev_b32   v22, 2, v0
    v_lshlrev_b32   v22, 2, v22                 ; c0 * 4 B
    v_add_nc_u32    v23, 32, v22                ; (c0 + 8) * 4 B

    global_store_dword v22, v26, s[4:5]
    global_store_dword v23, v27, s[4:5]

    s_cmp_gt_u32    s27, 1
    s_cbranch_scc0  .Lmul1m_exit
    s_add_u32       s4, s4, s34
    s_addc_u32      s5, s5, 0
    global_store_dword v22, v28, s[4:5]
    global_store_dword v23, v29, s[4:5]

    s_cmp_gt_u32    s27, 2
    s_cbranch_scc0  .Lmul1m_exit
    s_add_u32       s4, s4, s34
    s_addc_u32      s5, s5, 0
    global_store_dword v22, v30, s[4:5]
    global_store_dword v23, v31, s[4:5]

    s_cmp_gt_u32    s27, 3
    s_cbranch_scc0  .Lmul1m_exit
    s_add_u32       s4, s4, s34
    s_addc_u32      s5, s5, 0
    global_store_dword v22, v32, s[4:5]
    global_store_dword v23, v33, s[4:5]

.Lmul1m_exit:
    s_endpgm


; ============================================================================
; 3. qsa_sparse_flash_attn_f16
;    Wave32 Non-WMMA QSA Top-K Sparse Flash-Attention for Qwen4-35B-A3B
;      - head_dim = 128 (4 consecutive dims/lane via coalesced dwordx2 FP16 loads)
;      - GQA: hkv = (hq * H_kv) / H_q (exact integer group_size = H_q / H_kv)
;      - Gathers K_sel sparse KV blocks from topk_idx[m, hkv, 0..K_sel-1]
;      - L10 Reverse block & token traversal + deferred attention sink (0 FP16 RTZ!)
;      - Pure-VALU DPP16 reduction, 0 B LDS, <= 36 VGPRs, 0 spills!
;
; User SGPRs (15):
;   s[0:1] = q_ptr         (FP32[M, H_q, 128])
;   s[2:3] = k_cache_ptr   (FP16[max_seq, H_kv, 128])
;   s[4:5] = v_cache_ptr   (FP16[max_seq, H_kv, 128])
;   s[6:7] = topk_idx_ptr  (uint32_t[M, H_kv, K_sel])
;   s[8:9] = out_ptr       (FP32[M, H_q, 128])
;   s10    = seq_len       (valid KV tokens)
;   s11    = packed_heads  ((H_q & 0xFFFF) | ((H_kv & 0xFFFF) << 16))
;   s12    = packed_sparse ((K_sel & 0xFFFF) | ((block_size & 0xFFFF) << 16))
;   s13    = scale_bits    (FP32 1/sqrt(128) = 0x3DB504F3)
;   s14    = sink_bits     (FP32 sink logit, or 0xFF800000 = -inf for no sink)
; System SGPRs (needs_tgid_y=true):
;   s15 = tgid_x (hq: 0..H_q-1)
;   s16 = tgid_y (m:  0..M-1)
; Launch: grid=(H_q, M, 1), block=(32, 1, 1), vgprs=36, sgprs=48, lds=0
; ============================================================================
.globl qsa_sparse_flash_attn_f16
.p2align 8
.type qsa_sparse_flash_attn_f16,@function

qsa_sparse_flash_attn_f16:
    ; Unpack H_q (s17), H_kv (s18), K_sel (s19), block_size (s20)
    s_and_b32       s17, s11, 0xFFFF            ; H_q
    s_lshr_b32      s18, s11, 16                ; H_kv
    s_and_b32       s19, s12, 0xFFFF            ; K_sel
    s_lshr_b32      s20, s12, 16                ; block_size

    s_cmp_lt_u32    s15, s17
    s_cbranch_scc0  .Lqsa_exit
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lqsa_exit
    s_cmp_eq_u32    s19, 0
    s_cbranch_scc1  .Lqsa_exit
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc1  .Lqsa_exit

    ; Compute hkv = floor(hq * H_kv / H_q) via exact scalar division loop (H_kv <= 64)
    s_mul_i32       s21, s15, s18               ; num = hq * H_kv
    s_mov_b32       s22, 0                      ; hkv = 0
.Lqsa_hkv_div:
    s_cmp_ge_u32    s21, s17
    s_cbranch_scc0  .Lqsa_hkv_done
    s_sub_u32       s21, s21, s17
    s_add_u32       s22, s22, 1
    s_branch        .Lqsa_hkv_div
.Lqsa_hkv_done:
    ; s22 = hkv (0..H_kv-1)

    ; Load Q[m, hq, lane*4 .. lane*4+3] (FP32x4 -> convert to 2x packed FP16 for v_dot2_f32_f16!)
    s_mul_i32       s23, s16, s17               ; m * H_q
    s_add_u32       s23, s23, s15               ; m * H_q + hq
    s_lshl_b32      s24, s23, 9                 ; * 512 B (128 * 4 B)
    s_lshr_b32      s25, s23, 23                ; hi32
    s_add_u32       s0, s0, s24
    s_addc_u32      s1, s1, s25
    s_add_u32       s8, s8, s24
    s_addc_u32      s9, s9, s25

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (4 FP32)
    v_lshlrev_b32   v2, 3, v0                   ; lane * 8 B  (4 FP16)
    global_load_dwordx4 v[4:7], v1, s[0:1]
    s_waitcnt       vmcnt(0)

    ; Pre-scale Q by scale_bits (s13) and pack into f16x2 pairs (v4=q01, v5=q23)
    v_mul_f32       v4, v4, s13
    v_mul_f32       v5, v5, s13
    v_mul_f32       v6, v6, s13
    v_mul_f32       v7, v7, s13
    v_cvt_pkrtz_f16_f32 v4, v4, v5              ; q01 (f16x2)
    v_cvt_pkrtz_f16_f32 v5, v6, v7              ; q23 (f16x2)

    ; Advance topk_idx_ptr to topk_idx[(m * H_kv + hkv) * K_sel]
    s_mul_i32       s23, s16, s18
    s_add_u32       s23, s23, s22
    s_mul_i32       s23, s23, s19
    s_lshl_b32      s24, s23, 2
    s_add_u32       s6, s6, s24
    s_addc_u32      s7, s7, 0

    ; KV token stride = H_kv * 256 B (128 * 2 B); head offset = hkv * 256 B
    s_lshl_b32      s26, s18, 8                 ; kv_tok_stride_bytes
    s_lshl_b32      s27, s22, 8                 ; hkv_byte_off
    s_add_u32       s2, s2, s27
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, s27
    s_addc_u32      s5, s5, 0

    ; Online softmax state: m_max = -inf (deferred sink!), l_sum = 0, acc[0..3] = 0
    v_mov_b32       v8,  0
    v_mov_b32       v9,  0
    v_mov_b32       v10, 0
    v_mov_b32       v11, 0
    v_mov_b32       v12, 0xFF800000             ; m_max = -inf
    v_mov_b32       v13, 0                      ; l_sum = 0.0f

    s_mov_b32       s34, 0x3FB8AA3B             ; LOG2E = 1.44269504f

    ; L10 Reverse block loop: b = K_sel - 1 down to 0
    s_sub_u32       s28, s19, 1

.Lqsa_blk_loop:
    s_lshl_b32      s29, s28, 2
    s_load_dword    s30, s[6:7], s29            ; blk_id = topk_idx[b]
    s_waitcnt       lgkmcnt(0)

    s_mul_i32       s31, s30, s20               ; p_start = blk_id * block_size
    s_cmp_lt_u32    s31, s10                    ; skip block if p_start >= seq_len
    s_cbranch_scc0  .Lqsa_blk_next
    s_add_u32       s32, s31, s20               ; p_end = min(p_start + block_size, seq_len)
    s_min_u32       s32, s32, s10
    s_cmp_lt_u32    s31, s32
    s_cbranch_scc0  .Lqsa_blk_next

    ; L10 Reverse token loop inside block: pos = p_end - 1 down to p_start
    s_sub_u32       s33, s32, 1                 ; pos
    ; Compute initial 64-bit KV pointer for pos: base + pos * kv_tok_stride_bytes
    s_mul_i32       s35, s33, s26
    s_mul_hi_u32    s36, s33, s26
    s_add_u32       s38, s2, s35
    s_addc_u32      s39, s3, s36
    s_add_u32       s40, s4, s35
    s_addc_u32      s41, s5, s36

.Lqsa_tok_loop:
    global_load_dwordx2 v[14:15], v2, s[38:39] slc  ; K[pos, hkv, lane*4..+3] (4 FP16)
    global_load_dwordx2 v[16:17], v2, s[40:41] slc  ; V[pos, hkv, lane*4..+3] (4 FP16)
    s_waitcnt           vmcnt(0)

    ; score = sum_d Q[d] * K[d] via 2x v_dot2_f32_f16 + pure-VALU DPP16 reduction
    v_mov_b32       v18, 0
    v_dot2_f32_f16  v18, v4, v14, v18
    v_dot2_f32_f16  v18, v5, v15, v18
    WAVE32_REDUCE_ADD_MUL1 v18, v19             ; v18 = score (uniform across wave)

    ; Online softmax: m_new = max(m_max, score), alpha = exp2((m_max - m_new)*LOG2E), p = exp2((score - m_new)*LOG2E)
    v_max_f32       v19, v12, v18               ; m_new
    v_sub_f32       v20, v12, v19
    v_mul_f32       v20, v20, s34
    v_exp_f32       v20, v20                    ; alpha (0.0 when m_max == -inf)
    v_sub_f32       v21, v18, v19
    v_mul_f32       v21, v21, s34
    v_exp_f32       v21, v21                    ; p

    ; Unpack 4 FP16 V values -> FP32 and update acc = acc * alpha + p * V
    v_cvt_f32_f16   v22, v16                    ; V0
    v_lshrrev_b32   v23, 16, v16
    v_cvt_f32_f16   v23, v23                    ; V1
    v_cvt_f32_f16   v24, v17                    ; V2
    v_lshrrev_b32   v25, 16, v17
    v_cvt_f32_f16   v25, v25                    ; V3

    v_mul_f32       v8,  v8,  v20
    v_fma_f32       v8,  v21, v22, v8
    v_mul_f32       v9,  v9,  v20
    v_fma_f32       v9,  v21, v23, v9
    v_mul_f32       v10, v10, v20
    v_fma_f32       v10, v21, v24, v10
    v_mul_f32       v11, v11, v20
    v_fma_f32       v11, v21, v25, v11

    v_fma_f32       v13, v13, v20, v21          ; l_sum = l_sum * alpha + p
    v_mov_b32       v12, v19                    ; m_max = m_new

    ; Step backward by kv_tok_stride_bytes
    s_cmp_eq_u32    s33, s31
    s_cbranch_scc1  .Lqsa_blk_next
    s_sub_u32       s33, s33, 1
    s_sub_u32       s38, s38, s26
    s_subb_u32      s39, s39, 0
    s_sub_u32       s40, s40, s26
    s_subb_u32      s41, s41, 0
    s_branch        .Lqsa_tok_loop

.Lqsa_blk_next:
    s_cmp_eq_u32    s28, 0
    s_cbranch_scc1  .Lqsa_epilogue
    s_sub_u32       s28, s28, 1
    s_branch        .Lqsa_blk_loop

.Lqsa_epilogue:
    ; L10 Deferred attention sink merge (skipped when sink_bits == -inf = 0xFF800000)
    s_cmp_eq_u32    s14, 0xFF800000
    s_cbranch_scc1  .Lqsa_norm
    v_mov_b32       v18, s14                    ; sink_logit
    v_max_f32       v19, v12, v18               ; m_final = max(m_max, sink)
    v_sub_f32       v20, v12, v19
    v_mul_f32       v20, v20, s34
    v_exp_f32       v20, v20                    ; alpha_acc
    v_sub_f32       v21, v18, v19
    v_mul_f32       v21, v21, s34
    v_exp_f32       v21, v21                    ; p_sink (zero value contribution)
    v_mul_f32       v8,  v8,  v20
    v_mul_f32       v9,  v9,  v20
    v_mul_f32       v10, v10, v20
    v_mul_f32       v11, v11, v20
    v_fma_f32       v13, v13, v20, v21

.Lqsa_norm:
    v_cmp_gt_f32    vcc_lo, v13, 0
    v_rcp_f32       v20, v13
    v_cndmask_b32   v20, 0, v20, vcc_lo         ; inv_l = (l_sum > 0) ? 1/l_sum : 0
    v_mul_f32       v8,  v8,  v20
    v_mul_f32       v9,  v9,  v20
    v_mul_f32       v10, v10, v20
    v_mul_f32       v11, v11, v20

    global_store_dwordx4 v1, v[8:11], s[8:9]

.Lqsa_exit:
    s_endpgm
