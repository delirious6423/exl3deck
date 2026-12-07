; ============================================================================
; nvfp4_gemv.s — Phase 2 NVFP4 (E2M1 + per-16 FP8 E4M3 scale) GEMV for gfx1033
;
; Target: Steam Deck OLED (RDNA 2 / gfx1033, Wave32)
; Covers:
;   - Bundled QAT DFlash2 r4 speculative drafter (0.30 GB in dflash2/)
;   - Vision encoder ViT linears (0.18 GB in dense-00002.safetensors)
;
; Cache Policy:
;   DFlash2 weights are small enough to benefit from L2 residency across
;   speculative draft steps, so weight loads intentionally OMIT `slc`.
;
; Layout:
;   - 1 Wave32 (32 lanes) computes 1 output row `row = tgid_x`.
;   - Each step processes 256 K-elements = 16 groups of 16 elements:
;       each lane processes 8 consecutive FP4 elements (1 packed uint32 dword)
;       and shares the per-16-element FP8 E4M3 group scale with its adjacent lane.
;   - FP4 E2M1 nibbles (sign:1, exp:2, mant:1):
;       mag LUT = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 }
;
; User SGPR ABI (COMPUTE_USER_DATA_0..10):
;   s[0:1] = w_fp4_ptr   (uint8_t[N, K/2] packed 2x E2M1 per byte)
;   s[2:3] = scale_ptr   (uint8_t[N, K/16] OCP FP8 E4M3 group scales)
;   s[4:5] = x_ptr       (FP16[K] input activation)
;   s[6:7] = y_ptr       (FP32[N] output vector)
;   s8     = K_groups    (K / 16, must be multiple of 16 -> K multiple of 256)
;   s9     = N_dim       (output rows)
;   s10    = tensor_scale (FP32 global tensor scale)
;
; System SGPRs (RSRC2 tgid_x=1):
;   s11    = workgroup_id_x (row index)
;
; VGPRs:
;   v0     = lane_id (0..31)
; ============================================================================

.text
.globl nvfp4_gemv
.p2align 8
.type nvfp4_gemv,@function

; Decode 4-bit E2M1 nibble in low 4 bits of \nib -> FP32 in \dst
; Uses branchless integer decode:
;   sign = (nib & 8) << 28
;   mag3 = nib & 7:
;     0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
;   Compact algebraic form for mag3 in 0..7:
;     exp2 = mag3 >> 1 (0..3), m1 = mag3 & 1
;     exp2 == 0 -> m1 * 0.5f
;     exp2 > 0  -> (1.0f + 0.5f * m1) * 2^(exp2 - 1)
.macro DECODE_FP4_E2M1 dst, nib, t1, t2, t3
    v_and_b32       \t1, 0x08, \nib
    v_lshlrev_b32   \t1, 28, \t1            ; sign << 31

    v_bfe_u32       \t2, \nib, 1, 2         ; exp2 (0..3)
    v_and_b32       \t3, 0x01, \nib         ; m1 (0..1)

    ; Normal path (exp2 >= 1): ((exp2 + 126) << 23) | (m1 << 22) | sign
    v_add_nc_u32    \dst, 126, \t2
    v_lshlrev_b32   \dst, 23, \dst
    v_lshlrev_b32   \t3, 22, \t3
    v_or_b32        \dst, \dst, \t3
    v_or_b32        \dst, \dst, \t1

    ; Subnormal / zero path (exp2 == 0): sign | (m1 ? 0.5f : 0.0f)
    v_cmp_eq_u32    vcc_lo, 0, \t2
    v_and_b32       \t3, 0x01, \nib
    v_cvt_f32_u32   \t3, \t3
    v_mul_f32       \t3, \t3, 0x3F000000    ; 0.5f
    v_or_b32        \t3, \t3, \t1
    v_cndmask_b32   \dst, \dst, \t3, vcc_lo
.endm

; Decode FP8 E4M3FN group scale byte -> FP32
.macro DECODE_FP8_SCALE dst, src, t1, t2, t3
    v_and_b32       \t1, 0x80, \src
    v_lshlrev_b32   \t1, 24, \t1
    v_bfe_u32       \t2, \src, 3, 4
    v_and_b32       \t3, 0x07, \src
    v_add_nc_u32    \dst, 120, \t2
    v_lshlrev_b32   \dst, 23, \dst
    v_lshlrev_b32   \t3, 20, \t3
    v_or_b32        \dst, \dst, \t3
    v_or_b32        \dst, \dst, \t1
    v_cmp_eq_u32    vcc_lo, 0, \t2
    v_and_b32       \t3, 0x07, \src
    v_cvt_f32_u32   \t3, \t3
    v_mul_f32       \t3, \t3, 0x3B000000    ; 2^-9
    v_or_b32        \t3, \t3, \t1
    v_cndmask_b32   \dst, \dst, \t3, vcc_lo
.endm

nvfp4_gemv:
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lexit

    ; Row strides:
    ;   w_row_bytes     = K_groups * 8   (16 FP4 = 8 bytes per group)
    ;   scale_row_bytes = K_groups       (1 FP8 byte per group)
    s_lshl_b32      s12, s8, 3
    s_mul_i32       s13, s11, s12
    s_add_u32       s14, s0, s13
    s_addc_u32      s15, s1, 0

    s_mul_i32       s13, s11, s8
    s_add_u32       s16, s2, s13
    s_addc_u32      s17, s3, 0

    ; Per-lane offsets inside a 256-element (16-group) chunk:
    ;   w_off     = lane * 4  (8 FP4 nibbles = 4 bytes)
    ;   scale_off = lane >> 1 (each pair of lanes shares 1 group of 16)
    ;   x_off     = lane * 16 (8 FP16 activations = 16 bytes)
    v_lshlrev_b32   v1, 2, v0
    v_lshrrev_b32   v2, 1, v0
    v_lshlrev_b32   v3, 4, v0

    v_mov_b32       v16, 0                  ; FP32 row accumulator
    s_mov_b32       s18, 0                  ; grp_idx = 0 (steps by 16)
    s_mov_b32       s19, 0                  ; w_chunk_off = 0 (steps by 128 B)
    s_mov_b32       s20, 0                  ; x_chunk_off = 0 (steps by 512 B)

.Lchunk_loop:
    ; Load 8 packed FP4 weights (L2 cached — no slc for DFlash2 residency)
    v_add_co_u32    v4, vcc_lo, s14, v1
    v_add_co_ci_u32 v5, vcc_lo, s15, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s19, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_dword v6, v[4:5], off

    ; Load per-16-element FP8 E4M3 group scale
    v_add_co_u32    v4, vcc_lo, s16, v2
    v_add_co_ci_u32 v5, vcc_lo, s17, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s18, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_ubyte v7, v[4:5], off

    ; Load 8 FP16 activations (16 bytes = dwordx4)
    v_add_co_u32    v4, vcc_lo, s4, v3
    v_add_co_ci_u32 v5, vcc_lo, s5, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s20, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_dwordx4 v[8:11], v[4:5], off

    s_waitcnt       vmcnt(0)

    DECODE_FP8_SCALE v12, v7, v20, v21, v22
    v_mov_b32       v17, 0                  ; 8-element partial dot product

    ; Unroll 8 nibbles across v[8:11] (4 dwords = 8 FP16s)
    ; Pair 0 (v8)
    v_and_b32       v13, 0xF, v6
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_cvt_f32_f16   v15, v8
    v_fma_f32       v17, v14, v15, v17

    v_bfe_u32       v13, v6, 4, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_lshrrev_b32   v18, 16, v8
    v_cvt_f32_f16   v15, v18
    v_fma_f32       v17, v14, v15, v17

    ; Pair 1 (v9)
    v_bfe_u32       v13, v6, 8, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_cvt_f32_f16   v15, v9
    v_fma_f32       v17, v14, v15, v17

    v_bfe_u32       v13, v6, 12, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_lshrrev_b32   v18, 16, v9
    v_cvt_f32_f16   v15, v18
    v_fma_f32       v17, v14, v15, v17

    ; Pair 2 (v10)
    v_bfe_u32       v13, v6, 16, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_cvt_f32_f16   v15, v10
    v_fma_f32       v17, v14, v15, v17

    v_bfe_u32       v13, v6, 20, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_lshrrev_b32   v18, 16, v10
    v_cvt_f32_f16   v15, v18
    v_fma_f32       v17, v14, v15, v17

    ; Pair 3 (v11)
    v_bfe_u32       v13, v6, 24, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_cvt_f32_f16   v15, v11
    v_fma_f32       v17, v14, v15, v17

    v_bfe_u32       v13, v6, 28, 4
    DECODE_FP4_E2M1 v14, v13, v20, v21, v22
    v_lshrrev_b32   v18, 16, v11
    v_cvt_f32_f16   v15, v18
    v_fma_f32       v17, v14, v15, v17

    ; Multiply by per-16 group scale and accumulate
    v_fma_f32       v16, v17, v12, v16

    s_add_u32       s18, s18, 16
    s_add_u32       s19, s19, 128
    s_add_u32       s20, s20, 512
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc1  .Lchunk_loop

    ; Wave32 reduction + global tensor_scale
    ds_swizzle_b32  v24, v16 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v16, v16, v24

    ds_swizzle_b32  v24, v16 offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v16, v16, v24

    ds_swizzle_b32  v24, v16 offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v16, v16, v24

    ds_swizzle_b32  v24, v16 offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v16, v16, v24

    v_permlanex16_b32 v24, v16, 0, 0
    v_add_f32       v16, v16, v24

    v_mul_f32       v16, v16, s10           ; apply tensor_scale

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lexit

    s_lshl_b32      s27, s11, 2
    v_mov_b32       v26, s27
    v_add_co_u32    v26, vcc_lo, s6, v26
    v_add_co_ci_u32 v27, vcc_lo, s7, 0, vcc_lo
    global_store_dword v[26:27], v16, off

.Lexit:
    s_endpgm


; ============================================================================
; 2. nvfp4_gemv_4row — High-Bandwidth 4-Row NVFP4 GEMV (1 KB LDS Pair-FP4 LUT
;    + v_dot2_f32_f16, 14x fewer VALU insns than nvfp4_gemv!)
;    - Builds 256-entry byte -> f16vec2 LUT in 1 KB LDS at entry (~15 cycles):
;        LUT[b] = pack_f16(decode_fp4(b & 0xF), decode_fp4(b >> 4))
;    - 4 rows/wave share x[K] loads (4x fewer x loads, saddr addressing).
;    - NOTE: N_dim must be a multiple of 4 (all DFlash2 & Vision linears are).
;
; User SGPR ABI (11): IDENTICAL to nvfp4_gemv!
;   s[0:1] = w_fp4_ptr   (uint8_t[N, K/2])
;   s[2:3] = scale_ptr   (uint8_t[N, K/16] OCP FP8 E4M3FN)
;   s[4:5] = x_ptr       (FP16[K])
;   s[6:7] = y_ptr       (FP32[N])
;   s8     = K_groups    (K / 16, multiple of 16)
;   s9     = N_dim       (multiple of 4)
;   s10    = tensor_scale (FP32 bits)
; System SGPR: s11 = tgid_x (4-row tile 0..N_dim/4-1)
; Grid: (N_dim / 4, 1, 1), Block: (32, 1, 1), VGPRs: 40, SGPRs: 40, LDS: 1024 B
; ============================================================================
.macro NVFP4_DECODE_FP8_FAST dst, src, t1, t2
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

.macro NVFP4_DOT8_LUT acc, w_u32, sc_u8
    v_and_b32       v28, 0xFF, \w_u32
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v24, v28
    v_bfe_u32       v29, \w_u32, 8, 8
    v_lshlrev_b32   v29, 2, v29
    ds_read_b32     v25, v29
    v_bfe_u32       v30, \w_u32, 16, 8
    v_lshlrev_b32   v30, 2, v30
    ds_read_b32     v26, v30
    v_bfe_u32       v31, \w_u32, 24, 8
    v_lshlrev_b32   v31, 2, v31
    ds_read_b32     v27, v31
    NVFP4_DECODE_FP8_FAST v32, \sc_u8, v33, v34
    s_waitcnt       lgkmcnt(0)

    v_mov_b32       v33, 0
    v_dot2_f32_f16  v33, v24, v8,  v33
    v_dot2_f32_f16  v33, v25, v9,  v33
    v_dot2_f32_f16  v33, v26, v10, v33
    v_dot2_f32_f16  v33, v27, v11, v33
    v_fma_f32       \acc, v33, v32, \acc
.endm

.macro NVFP4_WAVE32_SUM val, tmp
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

.globl nvfp4_gemv_4row
.p2align 8
.type nvfp4_gemv_4row,@function

nvfp4_gemv_4row:
    s_lshl_b32      s12, s11, 2             ; base_row = tgid_x * 4
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lnv4_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lnv4_exit

    ; Build 256-entry pair-of-FP4 -> f16vec2 LUT in 1 KB LDS
    s_mov_b32       s13, 0
.Lnv4_lut_init:
    v_add_nc_u32    v24, s13, v0            ; byte in 0..255
    v_and_b32       v25, 0x0F, v24          ; lo nibble
    DECODE_FP4_E2M1 v26, v25, v28, v29, v30
    v_lshrrev_b32   v25, 4, v24             ; hi nibble
    DECODE_FP4_E2M1 v27, v25, v28, v29, v30
    v_cvt_pkrtz_f16_f32 v26, v26, v27       ; f16vec2(lo, hi)
    v_lshlrev_b32   v25, 2, v24             ; byte * 4 B
    ds_write_b32    v25, v26
    s_add_u32       s13, s13, 32
    s_cmp_lt_u32    s13, 256
    s_cbranch_scc1  .Lnv4_lut_init
    s_waitcnt       lgkmcnt(0)

    ; w_row_bytes = K_groups * 8; scale_row_bytes = K_groups
    s_lshl_b32      s13, s8, 3              ; w_row_bytes

    ; 4 weight row pointers: s[14:15], s[16:17], s[18:19], s[20:21]
    s_mul_i32       s22, s12, s13
    s_mul_hi_u32    s23, s12, s13
    s_add_u32       s14, s0, s22
    s_addc_u32      s15, s1, s23
    s_add_u32       s16, s14, s13
    s_addc_u32      s17, s15, 0
    s_add_u32       s18, s16, s13
    s_addc_u32      s19, s17, 0
    s_add_u32       s20, s18, s13
    s_addc_u32      s21, s19, 0

    ; 4 scale row pointers: s[22:23], s[24:25], s[26:27], s[28:29]
    s_mul_i32       s30, s12, s8
    s_mul_hi_u32    s31, s12, s8
    s_add_u32       s22, s2, s30
    s_addc_u32      s23, s3, s31
    s_add_u32       s24, s22, s8
    s_addc_u32      s25, s23, 0
    s_add_u32       s26, s24, s8
    s_addc_u32      s27, s25, 0
    s_add_u32       s28, s26, s8
    s_addc_u32      s29, s27, 0

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; sc_off = lane >> 1
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    s_mov_b32       s30, 0                  ; grp_idx = 0 (steps by 16)

.Lnv4_loop:
    ; Issue all 4 rows' FP4 weights + 4 FP8 scales + shared x[8 FP16] in parallel!
    global_load_dword   v4,      v1, s[14:15]
    global_load_dword   v5,      v1, s[16:17]
    global_load_dword   v6,      v1, s[18:19]
    global_load_dword   v7,      v1, s[20:21]
    global_load_ubyte   v12,     v2, s[22:23]
    global_load_ubyte   v13,     v2, s[24:25]
    global_load_ubyte   v14,     v2, s[26:27]
    global_load_ubyte   v15,     v2, s[28:29]
    global_load_dwordx4 v[8:11], v3, s[4:5]
    s_waitcnt           vmcnt(0)

    NVFP4_DOT8_LUT  v16, v4, v12
    NVFP4_DOT8_LUT  v17, v5, v13
    NVFP4_DOT8_LUT  v18, v6, v14
    NVFP4_DOT8_LUT  v19, v7, v15

    s_add_u32       s14, s14, 128
    s_addc_u32      s15, s15, 0
    s_add_u32       s16, s16, 128
    s_addc_u32      s17, s17, 0
    s_add_u32       s18, s18, 128
    s_addc_u32      s19, s19, 0
    s_add_u32       s20, s20, 128
    s_addc_u32      s21, s21, 0
    s_add_u32       s22, s22, 16
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s24, 16
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 16
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, 16
    s_addc_u32      s29, s29, 0
    s_add_u32       s4,  s4,  512
    s_addc_u32      s5,  s5,  0

    s_add_u32       s30, s30, 16
    s_cmp_lt_u32    s30, s8
    s_cbranch_scc1  .Lnv4_loop

    NVFP4_WAVE32_SUM v16, v24
    NVFP4_WAVE32_SUM v17, v24
    NVFP4_WAVE32_SUM v18, v24
    NVFP4_WAVE32_SUM v19, v24

    v_mul_f32       v16, s10, v16
    v_mul_f32       v17, s10, v17
    v_mul_f32       v18, s10, v18
    v_mul_f32       v19, s10, v19

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s32, vcc_lo
    s_cbranch_execz .Lnv4_exit

    s_lshl_b32      s33, s12, 2
    v_mov_b32       v24, s33
    global_store_dwordx4 v24, v[16:19], s[6:7]

.Lnv4_exit:
    s_endpgm
