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
    s_mul_hi_u32    s21, s11, s12
    s_add_u32       s14, s0, s13
    s_addc_u32      s15, s1, s21

    s_mul_i32       s13, s11, s8
    s_mul_hi_u32    s21, s11, s8
    s_add_u32       s16, s2, s13
    s_addc_u32      s17, s3, s21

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
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lchunk_done

    ; Prologue: zero prefetch regs & mask lanes (grp_idx + (lane >> 1) < K_groups) so K_groups%16!=0 never reads OOB!
    v_mov_b32       v25, 0
    v_mov_b32       v26, 0
    v_mov_b32       v28, 0
    v_mov_b32       v29, 0
    v_mov_b32       v30, 0
    v_mov_b32       v31, 0
    v_cmp_gt_u32    vcc_lo, s8, v2
    s_and_saveexec_b32 s22, vcc_lo
    v_add_co_u32    v4, vcc_lo, s14, v1
    v_add_co_ci_u32 v5, vcc_lo, s15, 0, vcc_lo
    global_load_dword v25, v[4:5], off
    v_add_co_u32    v4, vcc_lo, s16, v2
    v_add_co_ci_u32 v5, vcc_lo, s17, 0, vcc_lo
    global_load_ubyte v26, v[4:5], off
    v_add_co_u32    v4, vcc_lo, s4, v3
    v_add_co_ci_u32 v5, vcc_lo, s5, 0, vcc_lo
    global_load_dwordx4 v[28:31], v[4:5], off
    s_mov_b32       exec_lo, s22

.Lchunk_loop:
    ; Retire current chunk (v25, v26, v[28:31]) first, move to active (v6, v7, v[8:11]), then prefetch NEXT chunk!
    s_waitcnt       vmcnt(0)
    v_mov_b32       v6,  v25
    v_mov_b32       v7,  v26
    v_mov_b32       v8,  v28
    v_mov_b32       v9,  v29
    v_mov_b32       v10, v30
    v_mov_b32       v11, v31

    s_add_u32       s18, s18, 16
    s_add_u32       s19, s19, 128
    s_add_u32       s20, s20, 512
    s_cmp_lt_u32    s18, s8
    s_cbranch_scc0  .Lchunk_compute_only

    v_mov_b32       v25, 0
    v_mov_b32       v26, 0
    v_mov_b32       v28, 0
    v_mov_b32       v29, 0
    v_mov_b32       v30, 0
    v_mov_b32       v31, 0
    v_add_nc_u32    v4, s18, v2
    v_cmp_gt_u32    vcc_lo, s8, v4
    s_and_saveexec_b32 s22, vcc_lo
    v_add_co_u32    v4, vcc_lo, s14, v1
    v_add_co_ci_u32 v5, vcc_lo, s15, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s19, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_dword v25, v[4:5], off

    v_add_co_u32    v4, vcc_lo, s16, v2
    v_add_co_ci_u32 v5, vcc_lo, s17, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s18, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_ubyte v26, v[4:5], off

    v_add_co_u32    v4, vcc_lo, s4, v3
    v_add_co_ci_u32 v5, vcc_lo, s5, 0, vcc_lo
    v_add_co_u32    v4, vcc_lo, s20, v4
    v_add_co_ci_u32 v5, vcc_lo, 0, v5, vcc_lo
    global_load_dwordx4 v[28:31], v[4:5], off
    s_mov_b32       exec_lo, s22
    ; Keep all 3 next-chunk loads in flight (vmcnt(3)) across all 45+ VALU ops below!
    s_waitcnt       vmcnt(3)

.Lchunk_compute_only:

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

    s_cmp_lt_u32    s18, s8
    s_cbranch_scc1  .Lchunk_loop

.Lchunk_done:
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

.macro NVFP4_DOT8_LUT_PP acc, w_u32, sc_u8, x0, x1, x2, x3
    v_and_b32       v36, 0xFF, \w_u32
    v_lshlrev_b32   v36, 2, v36
    ds_read_b32     v32, v36
    v_bfe_u32       v37, \w_u32, 8, 8
    v_lshlrev_b32   v37, 2, v37
    ds_read_b32     v33, v37
    v_bfe_u32       v38, \w_u32, 16, 8
    v_lshlrev_b32   v38, 2, v38
    ds_read_b32     v34, v38
    v_bfe_u32       v39, \w_u32, 24, 8
    v_lshlrev_b32   v39, 2, v39
    ds_read_b32     v35, v39
    NVFP4_DECODE_FP8_FAST v36, \sc_u8, v37, v38
    s_waitcnt       lgkmcnt(0)

    v_mov_b32       v37, 0
    v_dot2_f32_f16  v37, v32, \x0, v37
    v_dot2_f32_f16  v37, v33, \x1, v37
    v_dot2_f32_f16  v37, v34, \x2, v37
    v_dot2_f32_f16  v37, v35, \x3, v37
    v_fma_f32       \acc, v37, v36, \acc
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

    ; Build 4-SGPR GFX10 raw buffer SRDs (OOB_SELECT=3, RESOURCE_LEVEL=1, FMT=0x14):
    ;   W SRD in s[16:19] (num_records = N_dim * K_groups * 8)
    ;   S SRD in s[20:23] (num_records = N_dim * K_groups)
    ;   X SRD in s[24:27] (num_records = K_groups * 32)
    s_lshl_b32      s34, s8, 3              ; w_row_bytes = K_groups * 8
    s_sub_u32       s33, s9, s12
    s_min_u32       s33, s33, 4             ; rem_rows = min(4, N_dim - base_row)
    s_mul_i32       s14, s12, s34
    s_mul_hi_u32    s15, s12, s34
    s_add_u32       s16, s0, s14
    s_addc_u32      s17, s1, s15            ; 64-bit W base @ base_row
    s_and_b32       s17, s17, 0x0000FFFF
    s_mul_i32       s18, s33, s34           ; num_records = rem_rows * w_row_bytes (<= 4 rows!)
    s_mov_b32       s19, 0x31014000

    s_mul_i32       s14, s12, s8
    s_mul_hi_u32    s15, s12, s8
    s_add_u32       s20, s2, s14
    s_addc_u32      s21, s3, s15            ; 64-bit S base @ base_row
    s_and_b32       s21, s21, 0x0000FFFF
    s_mul_i32       s22, s33, s8
    s_mov_b32       s23, 0x31014000

    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_lshl_b32      s26, s8, 5              ; K * 2 B = K_groups * 32 (OOB_SELECT=3 zeroes tail lanes!)
    s_mov_b32       s27, 0x31014000

    ; 4 local single-SGPR weight row offsets from base_row: 0, 1*stride, 2*stride, 3*stride
    s_mov_b32       s13, 0
    s_mov_b32       s14, s34
    s_add_u32       s15, s14, s34
    s_add_u32       s28, s15, s34

    ; 4 local single-SGPR scale row offsets from base_row: 0, 1*s8, 2*s8, 3*s8
    s_mov_b32       s29, 0
    s_mov_b32       s30, s8
    s_add_u32       s31, s30, s8
    s_add_u32       s32, s31, s8
    s_mov_b32       s33, 0                  ; x_blk_off = 0 (steps by 512 B)

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; sc_off = lane >> 1
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    ; Prefetch chunk 0 -> Buf A (v[4:7]=w, v[12:15]=sc, v[8:11]=x) via hardware buffer SRDs
    buffer_load_dword   v4,      v1, s[16:19], s13 offen slc
    buffer_load_dword   v5,      v1, s[16:19], s14 offen slc
    buffer_load_dword   v6,      v1, s[16:19], s15 offen slc
    buffer_load_dword   v7,      v1, s[16:19], s28 offen slc
    buffer_load_ubyte   v12,     v2, s[20:23], s29 offen slc
    buffer_load_ubyte   v13,     v2, s[20:23], s30 offen slc
    buffer_load_ubyte   v14,     v2, s[20:23], s31 offen slc
    buffer_load_ubyte   v15,     v2, s[20:23], s32 offen slc
    buffer_load_dwordx4 v[8:11], v3, s[24:27], s33 offen

    s_mov_b32       s34, 16                 ; next grp_idx
    s_cmp_lt_u32    s34, s8
    s_cbranch_scc0  .Lnv4_tail_A

    s_setprio       1
.Lnv4_pp_loop:
    ; Single-add pointer stepping -> Buf B (v[20:23]=w, v[28:31]=sc, v[24:27]=x)
    s_add_u32       s13, s13, 128
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s28, s28, 128
    s_add_u32       s29, s29, 16
    s_add_u32       s30, s30, 16
    s_add_u32       s31, s31, 16
    s_add_u32       s32, s32, 16
    s_add_u32       s33, s33, 512

    buffer_load_dword   v20,       v1, s[16:19], s13 offen slc
    buffer_load_dword   v21,       v1, s[16:19], s14 offen slc
    buffer_load_dword   v22,       v1, s[16:19], s15 offen slc
    buffer_load_dword   v23,       v1, s[16:19], s28 offen slc
    buffer_load_ubyte   v28,       v2, s[20:23], s29 offen slc
    buffer_load_ubyte   v29,       v2, s[20:23], s30 offen slc
    buffer_load_ubyte   v30,       v2, s[20:23], s31 offen slc
    buffer_load_ubyte   v31,       v2, s[20:23], s32 offen slc
    buffer_load_dwordx4 v[24:27],  v3, s[24:27], s33 offen

    ; Wait for Buf A (9 loads of Buf B remain in flight)
    s_waitcnt           vmcnt(9)
    NVFP4_DOT8_LUT_PP   v16, v4, v12, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v17, v5, v13, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v18, v6, v14, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v19, v7, v15, v8, v9, v10, v11

    s_add_u32       s34, s34, 16
    s_cmp_lt_u32    s34, s8
    s_cbranch_scc0  .Lnv4_tail_B

    ; Single-add pointer stepping -> Buf A
    s_add_u32       s13, s13, 128
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s28, s28, 128
    s_add_u32       s29, s29, 16
    s_add_u32       s30, s30, 16
    s_add_u32       s31, s31, 16
    s_add_u32       s32, s32, 16
    s_add_u32       s33, s33, 512

    buffer_load_dword   v4,      v1, s[16:19], s13 offen slc
    buffer_load_dword   v5,      v1, s[16:19], s14 offen slc
    buffer_load_dword   v6,      v1, s[16:19], s15 offen slc
    buffer_load_dword   v7,      v1, s[16:19], s28 offen slc
    buffer_load_ubyte   v12,     v2, s[20:23], s29 offen slc
    buffer_load_ubyte   v13,     v2, s[20:23], s30 offen slc
    buffer_load_ubyte   v14,     v2, s[20:23], s31 offen slc
    buffer_load_ubyte   v15,     v2, s[20:23], s32 offen slc
    buffer_load_dwordx4 v[8:11], v3, s[24:27], s33 offen

    ; Wait for Buf B (9 loads of Buf A remain in flight)
    s_waitcnt           vmcnt(9)
    NVFP4_DOT8_LUT_PP   v16, v20, v28, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v17, v21, v29, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v18, v22, v30, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v19, v23, v31, v24, v25, v26, v27

    s_add_u32       s34, s34, 16
    s_cmp_lt_u32    s34, s8
    s_cbranch_scc1  .Lnv4_pp_loop

.Lnv4_tail_A:
    s_setprio       0
    s_waitcnt           vmcnt(0)
    s_sub_u32           s34, s34, 16
    v_add_nc_u32        v36, s34, v2
    v_cmp_gt_u32        vcc_lo, s8, v36
    v_cndmask_b32       v4,  0, v4,  vcc_lo
    v_cndmask_b32       v5,  0, v5,  vcc_lo
    v_cndmask_b32       v6,  0, v6,  vcc_lo
    v_cndmask_b32       v7,  0, v7,  vcc_lo
    v_cndmask_b32       v12, 0, v12, vcc_lo
    v_cndmask_b32       v13, 0, v13, vcc_lo
    v_cndmask_b32       v14, 0, v14, vcc_lo
    v_cndmask_b32       v15, 0, v15, vcc_lo
    NVFP4_DOT8_LUT_PP   v16, v4, v12, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v17, v5, v13, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v18, v6, v14, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v19, v7, v15, v8, v9, v10, v11
    s_branch            .Lnv4_reduce

.Lnv4_tail_B:
    s_setprio       0
    s_waitcnt           vmcnt(0)
    s_sub_u32           s34, s34, 16
    v_add_nc_u32        v36, s34, v2
    v_cmp_gt_u32        vcc_lo, s8, v36
    v_cndmask_b32       v20, 0, v20, vcc_lo
    v_cndmask_b32       v21, 0, v21, vcc_lo
    v_cndmask_b32       v22, 0, v22, vcc_lo
    v_cndmask_b32       v23, 0, v23, vcc_lo
    v_cndmask_b32       v28, 0, v28, vcc_lo
    v_cndmask_b32       v29, 0, v29, vcc_lo
    v_cndmask_b32       v30, 0, v30, vcc_lo
    v_cndmask_b32       v31, 0, v31, vcc_lo
    NVFP4_DOT8_LUT_PP   v16, v20, v28, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v17, v21, v29, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v18, v22, v30, v24, v25, v26, v27
    NVFP4_DOT8_LUT_PP   v19, v23, v31, v24, v25, v26, v27

.Lnv4_reduce:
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


; ============================================================================
; 3. nvfp4_gemm_m — Batched Multi-Token NVFP4 GEMM (M = 1..8, 4 waves/WG = 16 rows/WG)
;    - Block: (128, 1, 1) = 4 Wave32s/WG sharing ONE 1 KB LDS pair-FP4 LUT
;      (built in 2 iterations!) -> 32 waves/CU (100% occupancy on gfx1033!).
;    - Each wave owns 4 rows (64 VGPRs, 48 SGPRs): loads weights & scales ONCE,
;      decodes ALL 4 rows ONCE, and dots against ALL M=1..8 tokens!
;    - Cuts x[M, K] L1/L2 traffic 4x vs 1-row and eliminates 8x redundant weight
;      reads in DFlash2 block drafting!
;
; User SGPR ABI (12):
;   s[0:1] = w_fp4_ptr    (uint8_t[N, K/2] packed 2x E2M1 per byte)
;   s[2:3] = scale_ptr    (uint8_t[N, K/16] OCP FP8 E4M3FN group scales)
;   s[4:5] = x_ptr        (FP16[M, K] row-major input activations)
;   s[6:7] = y_ptr        (FP32[M, N] or FP16[M, N] when bit 31 of s11 is set)
;   s8     = K_groups     (K / 16, multiple of 16)
;   s9     = N_dim        (output rows, multiple of 4)
;   s10    = tensor_scale (FP32 bits)
;   s11    = M_flags      (bits 0..30 = M in 1..8; bit 31 = 1 -> direct FP16 output!)
; System SGPR: s12 = tgid_x (16-row tile 0..(N_dim+15)/16-1)
; Grid: ((N_dim + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 1024 B
; ============================================================================
.macro NVFP4_WAVE32_REDUCE4 r0, r1, r2, r3, t0, t1, t2, t3
    v_add_f32_dpp   \r0, \r0, \r0 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r1, \r1, \r1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r2, \r2, \r2 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r3, \r3, \r3 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1

    v_add_f32_dpp   \r0, \r0, \r0 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r1, \r1, \r1 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r2, \r2, \r2 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r3, \r3, \r3 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1

    v_add_f32_dpp   \r0, \r0, \r0 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r1, \r1, \r1 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r2, \r2, \r2 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r3, \r3, \r3 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1

    v_add_f32_dpp   \r0, \r0, \r0 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r1, \r1, \r1 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r2, \r2, \r2 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
    v_add_f32_dpp   \r3, \r3, \r3 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1

    v_permlanex16_b32 \t0, \r0, 0, 0
    v_permlanex16_b32 \t1, \r1, 0, 0
    v_permlanex16_b32 \t2, \r2, 0, 0
    v_permlanex16_b32 \t3, \r3, 0, 0
    v_add_f32       \r0, \r0, \t0
    v_add_f32       \r1, \r1, \t1
    v_add_f32       \r2, \r2, \t2
    v_add_f32       \r3, \r3, \t3
.endm

; Zero-LDS v_perm_b32 8x FP4 E2M1 -> 4x f16vec2 (0 LDS, 0 s_barrier, 0 lgkmcnt, 0-ULP exact!)
; s_hi=0x46444240, s_lo=0x3E3C3800, s_c0c=0x000C000C
.macro NVFP4M_DECODE_ROW_VPERM w_raw, d0, d1, d2, d3, tmp, s_hi, s_lo, s_c0c
    v_and_b32       v0, 7, \w_raw
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 4, 3
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d0, \s_hi, \s_lo, v0
    v_and_b32       v0, 8, \w_raw
    v_lshl_or_b32   \d0, v0, 12, \d0
    v_bfe_u32       \tmp, \w_raw, 7, 1
    v_lshl_or_b32   \d0, \tmp, 31, \d0

    v_bfe_u32       v0, \w_raw, 8, 3
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 12, 3
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d1, \s_hi, \s_lo, v0
    v_bfe_u32       v0, \w_raw, 11, 1
    v_lshl_or_b32   \d1, v0, 15, \d1
    v_bfe_u32       \tmp, \w_raw, 15, 1
    v_lshl_or_b32   \d1, \tmp, 31, \d1

    v_bfe_u32       v0, \w_raw, 16, 3
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 20, 3
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d2, \s_hi, \s_lo, v0
    v_bfe_u32       v0, \w_raw, 19, 1
    v_lshl_or_b32   \d2, v0, 15, \d2
    v_bfe_u32       \tmp, \w_raw, 23, 1
    v_lshl_or_b32   \d2, \tmp, 31, \d2

    v_bfe_u32       v0, \w_raw, 24, 3
    v_lshl_or_b32   v0, v0, 8, \s_c0c
    v_bfe_u32       \tmp, \w_raw, 28, 3
    v_lshl_or_b32   v0, \tmp, 24, v0
    v_perm_b32      \d3, \s_hi, \s_lo, v0
    v_bfe_u32       v0, \w_raw, 27, 1
    v_lshl_or_b32   \d3, v0, 15, \d3
    v_bfe_u32       \tmp, \w_raw, 31, 1
    v_lshl_or_b32   \d3, \tmp, 31, \d3
.endm

; Zero-LDS v_perm_b32 OCP FP8 E4M3FN byte -> f16vec2(sc, sc) in-place on \sc (0-ULP exact!)
; s_sub_hi=0x23222120, s_sub_lo=0x1E1C1800, s_sub_sel=0x0C0C000C, s_bias=0x00002000
.macro NVFP4M_DECODE_SCALE_F16X2 sc, t0, t1, s_sub_hi, s_sub_lo, s_sub_sel, s_bias
    v_bfe_u32       \t0, \sc, 0, 7
    v_lshl_add_u32  \t1, \t0, 7, \s_bias
    v_lshl_or_b32   v0, \t0, 8, \s_sub_sel
    v_perm_b32      v0, \s_sub_hi, \s_sub_lo, v0
    v_cmp_gt_u32    vcc_lo, 8, \t0
    v_cndmask_b32   \t1, \t1, v0, vcc_lo
    v_bfe_u32       \t0, \sc, 7, 1
    v_lshl_or_b32   \sc, \t0, 15, \t1
    v_pack_b32_f16  \sc, \sc, \sc
.endm

.macro NVFP4M_DOT4_TOK a0, a1, a2, a3, x0, x1, x2, x3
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

.globl nvfp4_gemm_m
.p2align 8
.type nvfp4_gemm_m,@function

nvfp4_gemm_m:
    s_lshr_b32      s43, s11, 31            ; s43 = fp16_out flag (bit 31)
    s_and_b32       s11, s11, 0x7FFFFFFF    ; s11 = M (1..8)
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lnvm_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lnvm_exit

    ; Zero-LDS v_perm_b32 decode: no 2 KB LDS LUT build, no s_barrier!
    ; Extract wave_id (s13 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s13, v24            ; wave_id (0..3)
    v_and_b32       v0, 31, v0              ; lane_id (0..31)

    ; base_row = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s14, s12, 4
    s_lshl_b32      s13, s13, 2
    s_add_u32       s13, s14, s13
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Lnvm_exit

.Lnvm_body:
    ; Load zero-LDS v_perm_b32 LUT constants into s44..s50 (shared by nvfp4_gemm_m & nvfp4_qkvg_4desc_4row_m!)
    s_mov_b32       s44, 0x46444240         ; FP4 E2M1 hi mag bytes {2.0, 3.0, 4.0, 6.0}
    s_mov_b32       s45, 0x3E3C3800         ; FP4 E2M1 lo mag bytes {0.0, 0.5, 1.0, 1.5}
    s_mov_b32       s46, 0x23222120         ; FP8 E4M3FN subnormal hi bytes {4..7 * 2^-9}
    s_mov_b32       s47, 0x1E1C1800         ; FP8 E4M3FN subnormal lo bytes {0..3 * 2^-9}
    s_mov_b32       s48, 0x000C000C         ; FP4 pair zero-byte selector
    s_mov_b32       s49, 0x0C0C000C         ; FP8 subnormal zero-byte selector
    s_mov_b32       s50, 0x00002000         ; FP8 normal FP16 exponent bias (+8 << 10)

    ; Build 4-SGPR GFX10 raw buffer SRDs (OOB_SELECT=3, RESOURCE_LEVEL=1, FMT=0x14):
    ;   W SRD in s[16:19] (num_records = N_dim * K_groups * 8)
    ;   S SRD in s[20:23] (num_records = N_dim * K_groups)
    ;   X SRD in s[24:27] (num_records = M * K_groups * 32)
    s_lshl_b32      s34, s8, 3              ; w_row_bytes = K_groups * 8
    s_sub_u32       s35, s9, s13
    s_min_u32       s35, s35, 4             ; rem_rows = min(4, N_dim - base_row)
    s_mul_i32       s14, s13, s34
    s_mul_hi_u32    s15, s13, s34
    s_add_u32       s16, s0, s14
    s_addc_u32      s17, s1, s15            ; 64-bit W base @ base_row
    s_and_b32       s17, s17, 0x0000FFFF
    s_mul_i32       s18, s35, s34
    s_mov_b32       s19, 0x31014000

    s_mul_i32       s14, s13, s8
    s_mul_hi_u32    s15, s13, s8
    s_add_u32       s20, s2, s14
    s_addc_u32      s21, s3, s15            ; 64-bit S base @ base_row
    s_and_b32       s21, s21, 0x0000FFFF
    s_mul_i32       s22, s35, s8
    s_mov_b32       s23, 0x31014000

    s_lshl_b32      s32, s8, 5              ; x_tok_stride = K * 2 = K_groups * 32
    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_mul_i32       s26, s11, s32           ; num_records = M * K * 2
    s_mov_b32       s27, 0x31014000

    ; 4 local single-SGPR weight row offsets from base_row: 0, 1*stride, 2*stride, 3*stride
    s_mov_b32       s14, 0
    s_mov_b32       s15, s34
    s_add_u32       s28, s15, s34
    s_add_u32       s29, s28, s34

    ; 4 local single-SGPR scale row offsets from base_row: 0, 1*s8, 2*s8, 3*s8
    s_mov_b32       s30, 0
    s_mov_b32       s31, s8
    s_add_u32       s40, s31, s8
    s_add_u32       s41, s40, s8

    s_lshl_b32      s33, s9, 2              ; y_tok_stride = N * 4
    s_mov_b32       s36, 0                  ; x_blk_off = 0 (steps by 512 B)

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; sc_off = lane >> 1
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16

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

    ; Prefetch chunk 0: w0..w3 -> v[24:27], sc0..sc3 -> v[20:23] via hardware buffer SRDs
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc

    s_mov_b32       s34, 0                  ; grp_idx = 0
    s_setprio       1

.Lnvm_k_loop:
    ; Wait ONLY for w0..w3; mask tail lanes >= K_groups when K_groups % 16 != 0!
    s_waitcnt       vmcnt(4)
    v_add_nc_u32    v4, s34, v2
    v_cmp_gt_u32    vcc_lo, s8, v4
    v_cndmask_b32   v24, 0, v24, vcc_lo
    v_cndmask_b32   v25, 0, v25, vcc_lo
    v_cndmask_b32   v26, 0, v26, vcc_lo
    v_cndmask_b32   v27, 0, v27, vcc_lo

    ; Decode all 4 rows' weights via zero-LDS v_perm_b32 -> v[4:19] (0 ds_read, 0 bank conflicts!)
    NVFP4M_DECODE_ROW_VPERM v24, v4,  v5,  v6,  v7,  v8,  s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v25, v8,  v9,  v10, v11, v12, s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v26, v12, v13, v14, v15, v16, s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v27, v16, v17, v18, v19, v24, s44, s45, s48

    ; Now wait for sc0..sc3 (masking tail lanes >= K_groups against adjacent FP8 0x7F NaN) and decode f16vec2(sc, sc) via v_perm_b32!
    s_waitcnt       vmcnt(0)
    v_cndmask_b32   v20, 0, v20, vcc_lo
    v_cndmask_b32   v21, 0, v21, vcc_lo
    v_cndmask_b32   v22, 0, v22, vcc_lo
    v_cndmask_b32   v23, 0, v23, vcc_lo
    NVFP4M_DECODE_SCALE_F16X2 v20, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v21, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v22, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v23, v24, v25, s46, s47, s49, s50

    ; Single-add pointer stepping if another chunk follows
    s_add_u32       s34, s34, 16
    s_cmp_lt_u32    s34, s8
    s_mov_b32       s35, 0
    s_cbranch_scc0  .Lnvm_no_pref
    s_mov_b32       s35, 1
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s28, s28, 128
    s_add_u32       s29, s29, 128
    s_add_u32       s30, s30, 16
    s_add_u32       s31, s31, 16
    s_add_u32       s40, s40, 16
    s_add_u32       s41, s41, 16
.Lnvm_no_pref:

    ; Prefetch x[0] (-> v[28:31] for M==1 so v[24:27]+v[20:23] are free for 8-load overlap;
    ; else x[0] -> v[24:27] and x[1] -> v[28:31]) BEFORE v_pk_mul_f16!
    s_mov_b32       s37, s36
    s_cmp_gt_u32    s11, 1
    s_cbranch_scc0  .Lnvm_ld_m1
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_branch        .Lnvm_prescale
.Lnvm_ld_m1:
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen

.Lnvm_prescale:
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
    ; v[20:23] are now FREE -> 3-slot depth-2 x ring buffer: v[24:27], v[28:31], v[20:23]!

    ; Token 0 (x[0] in v[24:27]; x[1] already in flight in v[28:31] if M > 1)
    s_cmp_gt_u32    s11, 1
    s_cbranch_scc0  .Lnvm_m0_last
    s_cmp_gt_u32    s11, 2
    s_cbranch_scc0  .Lnvm_m1_penult
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[20:23], v3, s[24:27], s37 offen   ; x[2]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v24, v25, v26, v27

    ; Token 1 (x[1] in v[28:31]; x[2] in flight in v[20:23])
    s_cmp_gt_u32    s11, 3
    s_cbranch_scc0  .Lnvm_m2_penult
    s_cmp_gt_u32    s11, 4
    s_cbranch_scc0  .Lnvm_m3_fast
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen   ; x[3] (M >= 5)
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31

    ; Token 2 (x[2] in v[20:23]; x[3] in flight in v[24:27])
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen   ; x[4]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23

    ; Token 3 (x[3] in v[24:27]; x[4] in flight in v[28:31])
    s_cmp_gt_u32    s11, 5
    s_cbranch_scc0  .Lnvm_m4_penult
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[20:23], v3, s[24:27], s37 offen   ; x[5]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v24, v25, v26, v27

    ; Token 4 (x[4] in v[28:31]; x[5] in flight in v[20:23])
    s_cmp_gt_u32    s11, 6
    s_cbranch_scc0  .Lnvm_m5_penult
    s_cmp_gt_u32    s11, 7
    s_cbranch_scc0  .Lnvm_m6_fast
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen   ; x[6] (M==8)
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31

    ; Token 5 (x[5] in v[20:23]; x[6] in flight in v[24:27])
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen   ; x[7]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23

    ; Token 6 (x[6] in v[24:27]; x[7] already in flight in v[28:31])
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v24, v25, v26, v27

    ; Token 7 (x[7] in v[28:31]): prefetch ALL 8 next loads into v[24:27] + v[20:23] BEFORE waiting on x[7]!
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m7_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m7_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

; Tail handlers for M = 1..7 (ALL achieve full 8-load next-chunk DRAM overlap!)
.Lnvm_m0_last:
    ; M==1: x[0] loaded in v[28:31]; v[24:27] and v[20:23] are BOTH free!
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m0_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m0_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.Lnvm_m1_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v24, v25, v26, v27
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m1_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m1_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.Lnvm_m2_penult:
    ; M==3: x[1] in v[28:31], x[2] in flight in v[20:23], v[24:27] FREE!
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m2_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m2_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23
    s_branch        .Lnvm_reduce

.Lnvm_m3_fast:
    ; M==4 (primary DFlash2 block): redirect x[3] -> v[28:31] for full 8-load overlap!
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m3_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m3_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.Lnvm_m4_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v24, v25, v26, v27
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m4_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m4_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.Lnvm_m5_penult:
    ; M==6: x[4] in v[28:31], x[5] in flight in v[20:23], v[24:27] FREE!
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m5_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m5_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23
    s_branch        .Lnvm_reduce

.Lnvm_m6_fast:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m6_np
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m6_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.Lnvm_k_next:
    s_add_u32       s36, s36, 512
    s_branch        .Lnvm_k_loop

.Lnvm_reduce:
    s_setprio       0
    ; Recover lane_id = w_off >> 2 into v0
    v_lshrrev_b32   v0, 2, v1
    v_mov_b32       v1, 0
    s_cmp_eq_u32    s43, 0
    s_cbranch_scc0  .Lnvm_reduce_f16

    ; FP32 output path (s43 == 0): stride = N * 4 B, store dwordx4
    s_lshl_b32      s36, s13, 2             ; base_row * 4 B
    s_add_u32       s38, s6, s36
    s_addc_u32      s39, s7, 0              ; y_row_ptr for m=0

.macro NVFP4M_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s11
    s_cbranch_scc0  .Lnvm_exit
    NVFP4_WAVE32_REDUCE4 \r0, \r1, \r2, \r3, v28, v29, v30, v31
    v_mul_f32       v24, s10, \r0
    v_mul_f32       v25, s10, \r1
    v_mul_f32       v26, s10, \r2
    v_mul_f32       v27, s10, \r3
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s42, vcc_lo
    global_store_dwordx4 v1, v[24:27], s[38:39]
    s_or_b32        exec_lo, exec_lo, s42
    s_add_u32       s38, s38, s33
    s_addc_u32      s39, s39, 0
.endm

    NVFP4M_STORE4_TOK 0, v32, v40, v48, v56
    NVFP4M_STORE4_TOK 1, v33, v41, v49, v57
    NVFP4M_STORE4_TOK 2, v34, v42, v50, v58
    NVFP4M_STORE4_TOK 3, v35, v43, v51, v59
    NVFP4M_STORE4_TOK 4, v36, v44, v52, v60
    NVFP4M_STORE4_TOK 5, v37, v45, v53, v61
    NVFP4M_STORE4_TOK 6, v38, v46, v54, v62
    NVFP4M_STORE4_TOK 7, v39, v47, v55, v63
    s_branch        .Lnvm_exit

.Lnvm_reduce_f16:
    ; Direct FP16 output path (s43 == 1): stride = N * 2 B, store dwordx2 (4x FP16)
    s_lshl_b32      s33, s9, 1              ; y_tok_stride = N * 2
    s_lshl_b32      s36, s13, 1             ; base_row * 2 B
    s_add_u32       s38, s6, s36
    s_addc_u32      s39, s7, 0              ; y_row_ptr for m=0

.macro NVFP4M_STORE4_F16_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s11
    s_cbranch_scc0  .Lnvm_exit
    NVFP4_WAVE32_REDUCE4 \r0, \r1, \r2, \r3, v28, v29, v30, v31
    v_mul_f32       v24, s10, \r0
    v_mul_f32       v25, s10, \r1
    v_mul_f32       v26, s10, \r2
    v_mul_f32       v27, s10, \r3
    v_cvt_pkrtz_f16_f32 v24, v24, v25
    v_cvt_pkrtz_f16_f32 v25, v26, v27
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s42, vcc_lo
    global_store_dwordx2 v1, v[24:25], s[38:39]
    s_or_b32        exec_lo, exec_lo, s42
    s_add_u32       s38, s38, s33
    s_addc_u32      s39, s39, 0
.endm

    NVFP4M_STORE4_F16_TOK 0, v32, v40, v48, v56
    NVFP4M_STORE4_F16_TOK 1, v33, v41, v49, v57
    NVFP4M_STORE4_F16_TOK 2, v34, v42, v50, v58
    NVFP4M_STORE4_F16_TOK 3, v35, v43, v51, v59
    NVFP4M_STORE4_F16_TOK 4, v36, v44, v52, v60
    NVFP4M_STORE4_F16_TOK 5, v37, v45, v53, v61
    NVFP4M_STORE4_F16_TOK 6, v38, v46, v54, v62
    NVFP4M_STORE4_F16_TOK 7, v39, v47, v55, v63

.Lnvm_exit:
    s_endpgm


; ============================================================================
; 4. nvfp4_gate_up_swiglu_f16_m — Fused NVFP4 Gate + Up + SiLU*Up -> FP16
;    for M=1..8 tokens (DFlash2 MLP fusion: 1 dispatch vs 3!)
;
;    - 4 waves/WG (block_x=128), each wave computes 2 gate rows + 2 up rows
;      (8 output rows/WG), sharing 1 KB LDS pair-FP4 LUT & reading x[M, K] ONCE!
;    - Eliminates gate_f32/up_f32 intermediate buffers and k_swiglu_mul dispatch.
;    - Uses 3-slot depth-2 x ring buffer, 8-load next-chunk prefetch, zero-LDS
;      DPP16 Wave32 reduction, and direct FP16 packed stores.
;
; User SGPR ABI (16):
;   s[0:1]   = w_gate_ptr       (uint8_t[N, K/2] packed NVFP4)
;   s[2:3]   = s_gate_ptr       (uint8_t[N, K/16] OCP FP8 E4M3FN scales)
;   s[4:5]   = w_up_ptr         (uint8_t[N, K/2] packed NVFP4)
;   s[6:7]   = s_up_ptr         (uint8_t[N, K/16] OCP FP8 E4M3FN scales)
;   s[8:9]   = x_f16_ptr        (FP16[M, K] row-major input activations)
;   s[10:11] = y_f16_ptr        (FP16[M, N] row-major output activations)
;   s12      = K_groups_M       (bits 0..15 = K/16 [mult of 16]; bits 24..31 = M [1..8])
;   s13      = N_dim            (output rows, multiple of 2)
;   s14      = scale2_gate_bits (FP32 global tensor scale for gate_proj)
;   s15      = scale2_up_bits   (FP32 global tensor scale for up_proj)
; System SGPR: s16 = tgid_x (8-row tile 0..(N_dim+7)/8-1)
; Grid: ((N_dim + 7) / 8, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 1024 B
; ============================================================================
.globl nvfp4_gate_up_swiglu_f16_m
.p2align 8
.type nvfp4_gate_up_swiglu_f16_m,@function

nvfp4_gate_up_swiglu_f16_m:
    s_mov_b32       s41, s16                ; save tgid_x before building SRDs
    s_lshr_b32      s40, s12, 24            ; s40 = M (1..8)
    s_and_b32       s12, s12, 0xFFFF        ; s12 = K_groups (K / 16)
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lnvs_exit
    s_cmp_eq_u32    s40, 0
    s_cbranch_scc1  .Lnvs_exit

    ; Zero-LDS v_perm_b32 LUT constants in s48..s54 (0 LDS, 0 s_barrier!)
    s_mov_b32       s48, 0x46444240         ; FP4 E2M1 hi mag bytes
    s_mov_b32       s49, 0x3E3C3800         ; FP4 E2M1 lo mag bytes
    s_mov_b32       s50, 0x23222120         ; FP8 subnormal hi bytes
    s_mov_b32       s51, 0x1E1C1800         ; FP8 subnormal lo bytes
    s_mov_b32       s52, 0x000C000C         ; FP4 pair zero-byte selector
    s_mov_b32       s53, 0x0C0C000C         ; FP8 subnormal zero-byte selector
    s_mov_b32       s54, 0x00002000         ; FP8 normal FP16 bias (+8 << 10)

    ; Extract wave_id (s42 = v0 >> 5) and lane_id (v0 = v0 & 31)
    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s42, v24            ; wave_id (0..3)
    v_and_b32       v0, 31, v0              ; lane_id (0..31)

    ; base_row = tgid_x * 8 + wave_id * 2
    s_lshl_b32      s41, s41, 3
    s_lshl_b32      s42, s42, 1
    s_add_u32       s41, s41, s42           ; s41 = base_row
    s_cmp_lt_u32    s41, s13
    s_cbranch_scc0  .Lnvs_exit

    ; Build 5 raw buffer SRDs in s[16:35] with 64-bit per-WG base @ base_row (s41)
    s_lshl_b32      s42, s12, 3             ; w_row_bytes = K_groups * 8
    s_sub_u32       s45, s13, s41
    s_min_u32       s45, s45, 2             ; rem_rows = min(2, N_dim - base_row)
    s_mul_i32       s43, s45, s42           ; w_num_records = rem_rows * w_row_bytes
    s_mul_i32       s44, s45, s12           ; s_num_records = rem_rows * K_groups

    s_mul_i32       s36, s41, s42
    s_mul_hi_u32    s37, s41, s42           ; 64-bit byte offset for W_gate & W_up
    s_mul_i32       s38, s41, s12
    s_mul_hi_u32    s39, s41, s12           ; 64-bit byte offset for S_gate & S_up

    ; W_gate SRD -> s[16:19]
    s_add_u32       s16, s0, s36
    s_addc_u32      s17, s1, s37
    s_and_b32       s17, s17, 0x0000FFFF
    s_mov_b32       s18, s43
    s_mov_b32       s19, 0x31014000

    ; S_gate SRD -> s[20:23]
    s_add_u32       s20, s2, s38
    s_addc_u32      s21, s3, s39
    s_and_b32       s21, s21, 0x0000FFFF
    s_mov_b32       s22, s44
    s_mov_b32       s23, 0x31014000

    ; W_up SRD -> s[24:27]
    s_add_u32       s24, s4, s36
    s_addc_u32      s25, s5, s37
    s_and_b32       s25, s25, 0x0000FFFF
    s_mov_b32       s26, s43
    s_mov_b32       s27, 0x31014000

    ; S_up SRD -> s[28:31]
    s_add_u32       s28, s6, s38
    s_addc_u32      s29, s7, s39
    s_and_b32       s29, s29, 0x0000FFFF
    s_mov_b32       s30, s44
    s_mov_b32       s31, 0x31014000

    ; Shared local 2-row offsets from base_row: 0, 1*stride
    s_mov_b32       s36, 0
    s_mov_b32       s37, s42
    s_mov_b32       s38, 0
    s_mov_b32       s39, s12

    ; X SRD -> s[32:35]
    s_lshl_b32      s42, s12, 5             ; x_tok_stride = K_groups * 32 = K * 2
    s_mov_b32       s32, s8
    s_and_b32       s33, s9, 0x0000FFFF
    s_mul_i32       s34, s40, s42           ; num_records = M * K * 2
    s_mov_b32       s35, 0x31014000

    s_mov_b32       s43, 0                  ; x_blk_off = 0 (steps by 512 B)
    s_lshl_b32      s47, s13, 1             ; y_tok_stride = N_dim * 2 (FP16)

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; sc_off = lane >> 1
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16

    ; Zero 32 accumulators: g0=v[32:39], g1=v[40:47], u0=v[48:55], u1=v[56:63]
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

    ; Prefetch chunk 0: wg0, wg1, wu0, wu1 -> v[24:27]; sg0, sg1, su0, su1 -> v[20:23]
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc

    s_mov_b32       s45, 0                  ; grp_idx = 0
    s_setprio       1

.Lnvs_k_loop:
    s_waitcnt       vmcnt(4)
    v_add_nc_u32    v4, s45, v2
    v_cmp_gt_u32    vcc_lo, s12, v4
    v_cndmask_b32   v24, 0, v24, vcc_lo
    v_cndmask_b32   v25, 0, v25, vcc_lo
    v_cndmask_b32   v26, 0, v26, vcc_lo
    v_cndmask_b32   v27, 0, v27, vcc_lo
    NVFP4M_DECODE_ROW_VPERM v24, v4,  v5,  v6,  v7,  v8,  s48, s49, s52
    NVFP4M_DECODE_ROW_VPERM v25, v8,  v9,  v10, v11, v12, s48, s49, s52
    NVFP4M_DECODE_ROW_VPERM v26, v12, v13, v14, v15, v16, s48, s49, s52
    NVFP4M_DECODE_ROW_VPERM v27, v16, v17, v18, v19, v24, s48, s49, s52

    s_waitcnt       vmcnt(0)
    v_cndmask_b32   v20, 0, v20, vcc_lo
    v_cndmask_b32   v21, 0, v21, vcc_lo
    v_cndmask_b32   v22, 0, v22, vcc_lo
    v_cndmask_b32   v23, 0, v23, vcc_lo
    NVFP4M_DECODE_SCALE_F16X2 v20, v24, v25, s50, s51, s53, s54
    NVFP4M_DECODE_SCALE_F16X2 v21, v24, v25, s50, s51, s53, s54
    NVFP4M_DECODE_SCALE_F16X2 v22, v24, v25, s50, s51, s53, s54
    NVFP4M_DECODE_SCALE_F16X2 v23, v24, v25, s50, s51, s53, s54

    ; Advance shared weight/scale offsets if another chunk follows
    s_add_u32       s45, s45, 16
    s_cmp_lt_u32    s45, s12
    s_mov_b32       s46, 0
    s_cbranch_scc0  .Lnvs_no_pref
    s_mov_b32       s46, 1
    s_add_u32       s36, s36, 128
    s_add_u32       s37, s37, 128
    s_add_u32       s38, s38, 16
    s_add_u32       s39, s39, 16
.Lnvs_no_pref:

    ; Prefetch x[0] (-> v[28:31] for M==1; else x[0] -> v[24:27], x[1] -> v[28:31]) BEFORE v_pk_mul_f16
    s_mov_b32       s44, s43
    s_cmp_gt_u32    s40, 1
    s_cbranch_scc0  .Lnvs_ld_m1
    buffer_load_dwordx4 v[24:27], v3, s[32:35], s44 offen
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen
    s_branch        .Lnvs_prescale
.Lnvs_ld_m1:
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen

.Lnvs_prescale:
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

    ; Token 0..7 with 3-slot depth-2 x ring buffer
    s_cmp_gt_u32    s40, 1
    s_cbranch_scc0  .Lnvs_m0_last
    s_cmp_gt_u32    s40, 2
    s_cbranch_scc0  .Lnvs_m1_penult
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[20:23], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v24, v25, v26, v27

    s_cmp_gt_u32    s40, 3
    s_cbranch_scc0  .Lnvs_m2_penult
    s_cmp_gt_u32    s40, 4
    s_cbranch_scc0  .Lnvs_m3_fast
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[24:27], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31

    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23

    s_cmp_gt_u32    s40, 5
    s_cbranch_scc0  .Lnvs_m4_penult
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[20:23], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v24, v25, v26, v27

    s_cmp_gt_u32    s40, 6
    s_cbranch_scc0  .Lnvs_m5_penult
    s_cmp_gt_u32    s40, 7
    s_cbranch_scc0  .Lnvs_m6_fast
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[24:27], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31

    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23

    ; Token 6
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v24, v25, v26, v27

    ; Token 7: overlap ALL 8 next-chunk loads before waiting on x[7]
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m7_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m7_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_m0_last:
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m0_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m0_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_m1_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v24, v25, v26, v27
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m1_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m1_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_m2_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m2_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m2_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23
    s_branch        .Lnvs_reduce

.Lnvs_m3_fast:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v20, v21, v22, v23
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m3_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m3_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_m4_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v24, v25, v26, v27
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m4_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m4_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_m5_penult:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m5_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    s_waitcnt       vmcnt(4)
    v_mov_b32       v28, v20
    v_mov_b32       v29, v21
    v_mov_b32       v30, v22
    v_mov_b32       v31, v23
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m5_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23
    s_branch        .Lnvs_reduce

.Lnvs_m6_fast:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v28, v29, v30, v31
    s_add_u32       s44, s44, s42
    buffer_load_dwordx4 v[28:31], v3, s[32:35], s44 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v20, v21, v22, v23
    s_cmp_eq_u32    s46, 0
    s_cbranch_scc1  .Lnvs_m6_np
    buffer_load_dword v24, v1, s[16:19], s36 offen slc
    buffer_load_dword v25, v1, s[16:19], s37 offen slc
    buffer_load_dword v26, v1, s[24:27], s36 offen slc
    buffer_load_dword v27, v1, s[24:27], s37 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s38 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s39 offen slc
    buffer_load_ubyte v22, v2, s[28:31], s38 offen slc
    buffer_load_ubyte v23, v2, s[28:31], s39 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Lnvs_k_next
.Lnvs_m6_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v28, v29, v30, v31
    s_branch        .Lnvs_reduce

.Lnvs_k_next:
    s_add_u32       s43, s43, 512
    s_branch        .Lnvs_k_loop

.Lnvs_reduce:
    s_setprio       0
    v_lshrrev_b32   v0, 2, v1               ; lane_id
    s_lshl_b32      s0, s41, 1              ; base_row * 2 B (FP16)
    s_add_u32       s0, s10, s0
    s_addc_u32      s1, s11, 0              ; y_row_ptr for m=0
    s_mov_b32       s2, 0xBFB8AA3B          ; -log2(e)
    v_mov_b32       v1, 0

.macro NVFP4S_STORE2_SWIGLU_TOK idx, g0, g1, u0, u1
    s_cmp_lt_u32    \idx, s40
    s_cbranch_scc0  .Lnvs_exit
    NVFP4_WAVE32_REDUCE4 \g0, \g1, \u0, \u1, v28, v29, v30, v31
    v_mul_f32       v24, s14, \g0           ; gate[row0]
    v_mul_f32       v25, s14, \g1           ; gate[row1]
    v_mul_f32       v26, s15, \u0           ; up[row0]
    v_mul_f32       v27, s15, \u1           ; up[row1]
    v_mul_f32       v28, s2,  v24
    v_mul_f32       v29, s2,  v25
    v_exp_f32       v28, v28
    v_exp_f32       v29, v29
    v_add_f32       v28, 1.0, v28
    v_add_f32       v29, 1.0, v29
    v_rcp_f32       v28, v28
    v_rcp_f32       v29, v29
    v_mul_f32       v28, v24, v28           ; silu(gate[row0])
    v_mul_f32       v29, v25, v29           ; silu(gate[row1])
    v_mul_f32       v24, v28, v26           ; silu(g0) * u0
    v_mul_f32       v25, v29, v27           ; silu(g1) * u1
    v_cvt_pkrtz_f16_f32 v24, v24, v25       ; pack 2x FP16
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s3, vcc_lo
    global_store_dword v1, v24, s[0:1]
    s_or_b32        exec_lo, exec_lo, s3
    s_add_u32       s0, s0, s47
    s_addc_u32      s1, s1, 0
.endm

    NVFP4S_STORE2_SWIGLU_TOK 0, v32, v40, v48, v56
    NVFP4S_STORE2_SWIGLU_TOK 1, v33, v41, v49, v57
    NVFP4S_STORE2_SWIGLU_TOK 2, v34, v42, v50, v58
    NVFP4S_STORE2_SWIGLU_TOK 3, v35, v43, v51, v59
    NVFP4S_STORE2_SWIGLU_TOK 4, v36, v44, v52, v60
    NVFP4S_STORE2_SWIGLU_TOK 5, v37, v45, v53, v61
    NVFP4S_STORE2_SWIGLU_TOK 6, v38, v46, v54, v62
    NVFP4S_STORE2_SWIGLU_TOK 7, v39, v47, v55, v63

.Lnvs_exit:
    s_endpgm


; ============================================================================
; 5. nvfp4_qkvg_4desc_4row_m — Fused 4-Descriptor Q+K+V+Gate NVFP4 GEMM
;    for M=1..8 tokens (4 waves/WG = 16 rows/WG, shared 2 KB FP4+FP8 LDS LUT)
;    Supports per-descriptor x_slot (row_start >> 30) across all 48 layers!
;    Shares .Lnvm_body (64 VGPRs, 48 SGPRs, 2048 B LDS, 0 scratch spills).
;
; User SGPR ABI (8):
;   s[0:1] = desc_ptr    (ik2_qkvg_desc_t[4]: w_fp4_va, scale_fp8_va, y_va, row_start|(slot<<30), row_count)
;   s[2:3] = x_f16_ptr   (FP16[*, K] row-major)
;   s4     = K_groups    (K / 16)
;   s5     = total_rows  (e.g. 8192)
;   s6     = M           (1..8)
;   s7     = global_scale (FP32 bits, e.g. 0x3B800000 = 1/256)
; System SGPR: s8 = tgid_x (16-row tile)
; Grid: ((total_rows + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 2048 B
; ============================================================================
.globl nvfp4_qkvg_4desc_4row_m
.p2align 8
.type nvfp4_qkvg_4desc_4row_m,@function

nvfp4_qkvg_4desc_4row_m:
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Lnvm_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lnvm_exit

    ; Zero-LDS v_perm_b32 decode: no 2 KB LDS LUT build, no s_barrier!
    ; wave_id (s13) & lane_id (v0)
    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s13, v24
    v_and_b32       v0, 31, v0

    ; base_row = tgid_x (s8) * 16 + wave_id * 4
    s_lshl_b32      s14, s8, 4
    s_lshl_b32      s13, s13, 2
    s_add_u32       s13, s14, s13
    s_cmp_lt_u32    s13, s5
    s_cbranch_scc0  .Lnvm_exit

    ; Stage K_groups (s8), global_scale (s10), M_chunk (s11 = s6[15:0]), M_slot_stride (s24)
    s_lshr_b32      s24, s6, 16
    s_and_b32       s11, s6, 0xFFFF
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lnvm_exit
    s_cmp_eq_u32    s24, 0
    s_cselect_b32   s24, s11, s24
    s_min_u32       s11, s11, 8
    s_mov_b32       s8,  s4
    s_mov_b32       s10, s7
    s_mov_b32       s43, 0
    s_mov_b64       s[4:5], s[2:3]

    ; Load all 4 descriptors' (row_start|(x_slot<<30), row_count) in parallel
    s_load_dwordx2  s[16:17], s[0:1], 24
    s_load_dwordx2  s[18:19], s[0:1], 56
    s_load_dwordx2  s[20:21], s[0:1], 88
    s_load_dwordx2  s[22:23], s[0:1], 120
    s_waitcnt       lgkmcnt(0)

    s_and_b32       s15, s16, 0x3FFFFFFF
    s_sub_u32       s14, s13, s15
    s_cmp_lt_u32    s14, s17
    s_cbranch_scc0  .Lnvq_chk1
    s_lshr_b32      s15, s16, 30
    s_mov_b32       s12, 0
    s_mov_b32       s13, s14
    s_mov_b32       s9,  s17
    s_branch        .Lnvq_found

.Lnvq_chk1:
    s_and_b32       s15, s18, 0x3FFFFFFF
    s_sub_u32       s14, s13, s15
    s_cmp_lt_u32    s14, s19
    s_cbranch_scc0  .Lnvq_chk2
    s_lshr_b32      s15, s18, 30
    s_mov_b32       s12, 32
    s_mov_b32       s13, s14
    s_mov_b32       s9,  s19
    s_branch        .Lnvq_found

.Lnvq_chk2:
    s_and_b32       s15, s20, 0x3FFFFFFF
    s_sub_u32       s14, s13, s15
    s_cmp_lt_u32    s14, s21
    s_cbranch_scc0  .Lnvq_chk3
    s_lshr_b32      s15, s20, 30
    s_mov_b32       s12, 64
    s_mov_b32       s13, s14
    s_mov_b32       s9,  s21
    s_branch        .Lnvq_found

.Lnvq_chk3:
    s_and_b32       s15, s22, 0x3FFFFFFF
    s_sub_u32       s14, s13, s15
    s_cmp_lt_u32    s14, s23
    s_cbranch_scc0  .Lnvm_exit
    s_lshr_b32      s15, s22, 30
    s_mov_b32       s12, 96
    s_mov_b32       s13, s14
    s_mov_b32       s9,  s23

.Lnvq_found:
    ; Advance x_f16_ptr (s[4:5]) by 64-bit x_slot (s15) * M_slot_stride (s24) * (K_groups * 32 B)
    s_lshl_b32      s14, s8, 5              ; K * 2 B
    s_mul_i32       s25, s14, s24
    s_mul_hi_u32    s26, s14, s24
    s_mul_i32       s14, s25, s15
    s_mul_hi_u32    s25, s25, s15
    s_mul_i32       s26, s26, s15
    s_add_u32       s15, s25, s26
    s_add_u32       s4,  s4,  s14
    s_addc_u32      s5,  s5,  s15
    s_load_dwordx8  s[24:31], s[0:1], s12
    s_waitcnt       lgkmcnt(0)
    s_mov_b64       s[0:1], s[24:25]        ; w_fp4_va
    s_mov_b64       s[2:3], s[26:27]        ; scale_fp8_va
    s_mov_b64       s[6:7], s[28:29]        ; y_f32_va
    s_branch        .Lnvm_body


; ============================================================================
; 6. fp8_to_nvfp4_repack — On-GPU Block-FP8 -> NVFP4 (Block-16 E2M1 + FP8 scale)
;    Quantizes each 128-weight FP8 block (8 x 16-weight NVFP4 groups) in 1 Wave32:
;      - scale_mul = 256.0f (global_scale = 1/256 = 0x3B800000) -> >20.5 dB SQNR!
;      - Zero LDS, zero barriers, 2-cycle DPP quad-max reduction, 100% coalesced!
;
; User SGPR ABI (10):
;   s[0:1] = w_fp8_ptr      (uint8_t[N, K] OCP FP8 E4M3FN)
;   s[2:3] = scale_fp8_ptr  (float[N/128, K/128] FP32 block scales)
;   s[4:5] = fp4_out_ptr    (uint8_t[N, K/2] packed 2x E2M1/byte)
;   s[6:7] = scale_out_ptr  (uint8_t[N, K/16] OCP FP8 E4M3FN scales * 256)
;   s8     = K_blocks       (K / 128)
;   s9     = N_dim          (N)
; System SGPRs: s10 = tgid_x (row 0..N-1), s11 = tgid_y (k_blk 0..K_blocks-1)
; Grid: (N, K/128, 1), Block: (32, 1, 1), VGPRs: 28, SGPRs: 32, LDS: 0 B
; ============================================================================
.macro FP32_TO_FP4_E2M1 dst, w_f32, inv_s, t0, t1
    v_lshrrev_b32   \t0, 31, \w_f32
    v_lshlrev_b32   \t0, 3, \t0             ; sign << 3
    v_and_b32       \t1, 0x7FFFFFFF, \w_f32
    v_mul_f32       \t1, \t1, \inv_s        ; |w| / s_eff
    v_mov_b32       \dst, 0
    v_cmp_gt_f32    vcc_lo, \t1, 0x3E800000 ; > 0.25
    v_cndmask_b32   \dst, \dst, 1, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x3F400000 ; > 0.75
    v_cndmask_b32   \dst, \dst, 2, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x3FA00000 ; > 1.25
    v_cndmask_b32   \dst, \dst, 3, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x3FE00000 ; > 1.75
    v_cndmask_b32   \dst, \dst, 4, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x40200000 ; > 2.5
    v_cndmask_b32   \dst, \dst, 5, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x40600000 ; > 3.5
    v_cndmask_b32   \dst, \dst, 6, vcc_lo
    v_cmp_gt_f32    vcc_lo, \t1, 0x40A00000 ; > 5.0
    v_cndmask_b32   \dst, \dst, 7, vcc_lo
    v_or_b32        \dst, \dst, \t0
.endm

.globl fp8_to_nvfp4_repack
.p2align 8
.type fp8_to_nvfp4_repack,@function

fp8_to_nvfp4_repack:
    ; Default compatibility entry (10 user SGPRs: s10=tgid_x, s11=tgid_y; gs=1/256, clip_alpha=1.0)
    s_mov_b32       s12, s10
    s_mov_b32       s13, s11
    s_mov_b32       s10, 0x3B800000             ; global_scale = 1/256.0f
    s_mov_b32       s11, 0x3F800000             ; clip_alpha   = 1.0f
    s_branch        .Lfn_calib_body

; ============================================================================
; 6b. fp8_to_nvfp4_repack_calib — P3 Calibrated Block-FP8 -> NVFP4 (IK2LH01)
;     Accepts per-matrix calibrated global_scale (s10, 0=>1/256) and Hessian
;     clip_alpha (s11, 0=>1.0f), eliminating hardcoded 1/256 |w|>10.5 clipping!
;
; User SGPR ABI (12):
;   s[0:1] = w_fp8_ptr, s[2:3] = scale_fp8_ptr, s[4:5] = fp4_out_ptr,
;   s[6:7] = scale_out_ptr, s8 = K_blocks, s9 = N_dim,
;   s10 = global_scale_bits (FP32, 0=>1/256.0f),
;   s11 = clip_alpha_bits   (FP32, 0=>1.0f)
; System SGPRs (needs_tgid_y=true): s12 = tgid_x (row), s13 = tgid_y (k_blk)
; Launch: grid=(N, K/128, 1), block=(32, 1, 1), vgprs=28, sgprs=36, lds=0
; ============================================================================
.globl fp8_to_nvfp4_repack_calib
.p2align 8
.type fp8_to_nvfp4_repack_calib,@function

fp8_to_nvfp4_repack_calib:
    s_mov_b32       s14, 0x3B800000
    s_cmp_eq_u32    s10, 0
    s_cselect_b32   s10, s14, s10
    s_mov_b32       s14, 0x3F800000
    s_cmp_eq_u32    s11, 0
    s_cselect_b32   s11, s14, s11

.Lfn_calib_body:
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lfn_exit
    s_cmp_lt_u32    s13, s8
    s_cbranch_scc0  .Lfn_exit

    ; Load FP32 block scale s14 = scale_fp8[(row >> 7) * K_blocks + k_blk]
    s_lshr_b32      s15, s12, 7
    s_mul_i32       s15, s15, s8
    s_add_u32       s15, s15, s13
    s_lshl_b32      s15, s15, 2
    s_load_dword    s14, s[2:3], s15

    ; w_in_ptr = w_fp8_va + row * (K_blocks * 128) + k_blk * 128 (64-bit)
    s_lshl_b32      s16, s8, 7              ; K
    s_mul_i32       s17, s12, s16
    s_mul_hi_u32    s18, s12, s16
    s_lshl_b32      s19, s13, 7
    s_add_u32       s17, s17, s19
    s_addc_u32      s18, s18, 0
    s_add_u32       s16, s0, s17
    s_addc_u32      s17, s1, s18

    v_lshlrev_b32   v1, 2, v0               ; lane * 4 B
    global_load_dword v4, v1, s[16:17]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode 4 FP8 bytes -> FP32 v[5:8] scaled by s14
    v_and_b32       v14, 0xFF, v4
    NVFP4_DECODE_FP8_FAST v5, v14, v15, v16
    v_mul_f32       v5, v5, s14

    v_bfe_u32       v14, v4, 8, 8
    NVFP4_DECODE_FP8_FAST v6, v14, v15, v16
    v_mul_f32       v6, v6, s14

    v_bfe_u32       v14, v4, 16, 8
    NVFP4_DECODE_FP8_FAST v7, v14, v15, v16
    v_mul_f32       v7, v7, s14

    v_lshrrev_b32   v14, 24, v4
    NVFP4_DECODE_FP8_FAST v8, v14, v15, v16
    v_mul_f32       v8, v8, s14

    ; Quad-max reduction over 4 lanes (= 16 consecutive weights) in 2 DPP ops!
    v_and_b32       v9,  0x7FFFFFFF, v5
    v_and_b32       v10, 0x7FFFFFFF, v6
    v_max_f32       v9,  v9, v10
    v_and_b32       v10, 0x7FFFFFFF, v7
    v_max_f32       v9,  v9, v10
    v_and_b32       v10, 0x7FFFFFFF, v8
    v_max_f32       v9,  v9, v10
    v_max_f32_dpp   v10, v9, v9 quad_perm:[1,0,3,2]
    v_max_f32       v9,  v9, v10
    v_max_f32_dpp   v10, v9, v9 quad_perm:[2,3,0,1]
    v_max_f32       v9,  v9, v10            ; v9 = max(|blk16|)

    ; Encode s_raw = clamp(max * clip_alpha / (6.0 * global_scale), 0.0, 448.0) -> FP8 E4M3FN byte v11
    v_mov_b32       v10, s10
    v_mul_f32       v10, 0x40C00000, v10    ; 6.0f * global_scale
    v_rcp_f32       v10, v10                ; 1 / (6.0f * global_scale)
    v_mul_f32       v9,  v9, s11            ; max * clip_alpha
    v_mul_f32       v9,  v9, v10
    v_max_f32       v9,  0,  v9
    v_min_f32       v9,  0x43E00000, v9     ; 448.0f

    ; Normal path (v9 >= 0.015625f): round bit 19, e8 = (u>>23)-120, m8 = (u>>20)&7
    v_add_nc_u32    v10, 0x00080000, v9
    v_lshrrev_b32   v11, 23, v10
    v_sub_nc_u32    v11, v11, 120
    v_lshlrev_b32   v11, 3, v11
    v_bfe_u32       v12, v10, 20, 3
    v_or_b32        v11, v11, v12
    v_min_u32       v11, 126, v11           ; never emit NaN (127)

    ; Subnormal path (v9 < 0.015625f): floor(v9 * 512.0 + 0.5) -> [0..8]
    v_fma_f32       v12, v9, 0x44000000, 0.5
    v_cvt_u32_f32   v12, v12
    v_cmp_lt_f32    vcc_lo, v9, 0x3C800000  ; < 2^-6
    v_cndmask_b32   v11, v11, v12, vcc_lo   ; v11 = exact nearest FP8 E4M3FN byte (0..126)

    ; Reconstruct exact effective scale s_eff = decode_fp8(v11) * global_scale & inv_s
    NVFP4_DECODE_FP8_FAST v12, v11, v15, v16
    v_mul_f32       v12, v12, s10           ; * global_scale
    v_cmp_gt_f32    vcc_lo, v12, 0
    v_rcp_f32       v13, v12
    v_cndmask_b32   v12, 0, v13, vcc_lo     ; inv_s = (s_eff > 0) ? 1/s_eff : 0

    ; Quantize 4 weights -> 4 E2M1 nibbles packed into uint16 v13
    FP32_TO_FP4_E2M1 v14, v5, v12, v15, v16
    FP32_TO_FP4_E2M1 v17, v6, v12, v15, v16
    v_lshl_or_b32    v13, v17, 4, v14
    FP32_TO_FP4_E2M1 v14, v7, v12, v15, v16
    v_lshl_or_b32    v13, v14, 8, v13
    FP32_TO_FP4_E2M1 v17, v8, v12, v15, v16
    v_lshl_or_b32    v13, v17, 12, v13

    ; Store 64 B packed FP4 row chunk: fp4_out_va + row*(K_blocks*64) + k_blk*64 + lane*2
    s_lshl_b32      s16, s8, 6              ; K / 2
    s_mul_i32       s17, s12, s16
    s_mul_hi_u32    s18, s12, s16
    s_lshl_b32      s19, s13, 6
    s_add_u32       s17, s17, s19
    s_addc_u32      s18, s18, 0
    s_add_u32       s16, s4, s17
    s_addc_u32      s17, s5, s18
    v_lshlrev_b32   v2, 1, v0               ; lane * 2 B
    global_store_short v2, v13, s[16:17]

    ; Store 8 B FP8 block-16 scales (lanes r==0): scale_out_va + row*(K_blocks*8) + k_blk*8 + q
    s_lshl_b32      s16, s8, 3              ; K / 16
    s_mul_i32       s17, s12, s16
    s_mul_hi_u32    s18, s12, s16
    s_lshl_b32      s19, s13, 3
    s_add_u32       s17, s17, s19
    s_addc_u32      s18, s18, 0
    s_add_u32       s16, s6, s17
    s_addc_u32      s17, s7, s18
    v_and_b32       v3, 3, v0               ; r = lane & 3
    v_lshrrev_b32   v2, 2, v0               ; q = lane >> 2 (0..7)
    v_cmp_eq_u32    vcc_lo, 0, v3
    s_and_saveexec_b32 s20, vcc_lo
    global_store_byte v2, v11, s[16:17]
    s_or_b32        exec_lo, exec_lo, s20

.Lfn_exit:
    s_endpgm
    .space 512, 0

; ============================================================================
; 7. nvfp4_shortlist_4row_m (Stage 1 U01)
;    Zero-LDS indexed shortlist NVFP4 GEMV/GEMM for M = 1..4 tokens!
;    Unblocks Pillar 2A dynamic grammar shortlist & 32K/49K DFlash2 shortlist
;    under --fast-dense-nvfp4 1 (<= 48 VGPRs, 0 LDS, slc weight streaming).
;
; User SGPR ABI (14):
;   s[0:1] = W_ptr       (uint8_t[V, K/2] packed NVFP4)
;   s[2:3] = S_ptr       (uint8_t[V, K/16] OCP FP8 E4M3FN scales)
;   s[4:5] = X_ptr       (FP16[M, K] row-major input activations)
;   s[6:7] = Y_ptr       (FP32[M, N_sl] row-major output logits)
;   s[8:9] = ids_ptr     (uint32_t[N_sl] vocab row indices)
;   s10    = K_groups    (K / 16, e.g. 144 for K=2304)
;   s11    = N_sl        (shortlist size >= 1; tail-safe for N_sl % 4 != 0)
;   s12    = scale2_bits (FP32 global tensor scale bits)
;   s13    = M           (1..4; host loops in chunks of 4 for M > 4)
; System SGPR: s14 = tgid_x (16-row tile: 4 waves x 4 rows/wave)
; Grid: ((N_sl + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 48, SGPRs: 64, LDS: 0
; ============================================================================
.globl nvfp4_shortlist_4row_m
.p2align 8
.type nvfp4_shortlist_4row_m,@function

nvfp4_shortlist_4row_m:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lnvsl_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lnvsl_exit
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lnvsl_exit

    v_lshrrev_b32   v24, 5, v0
    v_readfirstlane_b32 s15, v24            ; wave_id (0..3)
    v_and_b32       v0, 31, v0              ; lane_id (0..31)

    ; base_row = tgid_x * 16 + wave_id * 4
    s_lshl_b32      s38, s14, 4
    s_lshl_b32      s15, s15, 2
    s_add_u32       s38, s38, s15           ; s38 = base_row
    s_cmp_lt_u32    s38, s11
    s_cbranch_scc0  .Lnvsl_exit

    s_sub_u32       s39, s11, s38
    s_min_u32       s39, s39, 4             ; s39 = rem_rows (1..4)

    ; Load 1..4 shortlist vocab IDs into s52..s55 (tail lanes duplicate id0)
    s_lshl_b32      s56, s38, 2             ; base_row * 4 B
    s_load_dword    s52, s[8:9], s56
    s_waitcnt       lgkmcnt(0)
    s_mov_b32       s53, s52
    s_mov_b32       s54, s52
    s_mov_b32       s55, s52
    s_cmp_gt_u32    s39, 1
    s_cbranch_scc0  .Lnvsl_ids_done
    s_add_u32       s56, s56, 4
    s_load_dword    s53, s[8:9], s56
    s_cmp_gt_u32    s39, 2
    s_cbranch_scc0  .Lnvsl_ids_wait
    s_add_u32       s56, s56, 4
    s_load_dword    s54, s[8:9], s56
    s_cmp_gt_u32    s39, 3
    s_cbranch_scc0  .Lnvsl_ids_wait
    s_add_u32       s56, s56, 4
    s_load_dword    s55, s[8:9], s56
.Lnvsl_ids_wait:
    s_waitcnt       lgkmcnt(0)
.Lnvsl_ids_done:

    ; Zero-LDS v_perm_b32 LUT constants into s44..s50
    s_mov_b32       s44, 0x46444240         ; FP4 E2M1 hi mag bytes {2.0, 3.0, 4.0, 6.0}
    s_mov_b32       s45, 0x3E3C3800         ; FP4 E2M1 lo mag bytes {0.0, 0.5, 1.0, 1.5}
    s_mov_b32       s46, 0x23222120         ; FP8 E4M3FN subnormal hi bytes
    s_mov_b32       s47, 0x1E1C1800         ; FP8 E4M3FN subnormal lo bytes
    s_mov_b32       s48, 0x000C000C         ; FP4 pair zero-byte selector
    s_mov_b32       s49, 0x0C0C000C         ; FP8 subnormal zero-byte selector
    s_mov_b32       s50, 0x00002000         ; FP8 normal FP16 exponent bias (+8 << 10)

    ; Build 4-SGPR GFX10 raw buffer SRDs (W in s[16:19], S in s[20:23], X in s[24:27])
    s_mov_b32       s16, s0
    s_and_b32       s17, s1, 0x0000FFFF
    s_mov_b32       s18, 0x7FFFFFFF         ; 2 GiB range covers full 201K NVFP4 LM head (~231 MB)
    s_mov_b32       s19, 0x31014000

    s_mov_b32       s20, s2
    s_and_b32       s21, s3, 0x0000FFFF
    s_mov_b32       s22, 0x7FFFFFFF
    s_mov_b32       s23, 0x31014000

    s_lshl_b32      s32, s10, 5             ; x_tok_stride = K * 2 = K_groups * 32
    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_mul_i32       s26, s13, s32           ; num_records = M * K * 2
    s_mov_b32       s27, 0x31014000

    ; 4 indexed 32-bit weight row offsets (id_r * w_row_bytes) -> s14, s15, s28, s29
    s_lshl_b32      s34, s10, 3             ; w_row_bytes = K_groups * 8
    s_mul_i32       s14, s52, s34
    s_mul_i32       s15, s53, s34
    s_mul_i32       s28, s54, s34
    s_mul_i32       s29, s55, s34

    ; 4 indexed 32-bit scale row offsets (id_r * K_groups) -> s30, s31, s40, s41
    s_mul_i32       s30, s52, s10
    s_mul_i32       s31, s53, s10
    s_mul_i32       s40, s54, s10
    s_mul_i32       s41, s55, s10

    s_lshl_b32      s33, s11, 2             ; y_tok_stride = N_sl * 4
    s_mov_b32       s36, 0                  ; x_blk_off = 0 (steps by 512 B)

    v_lshlrev_b32   v1, 2, v0               ; w_off = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; sc_off = lane >> 1
    v_lshlrev_b32   v3, 4, v0               ; x_off = lane * 16

    ; Zero 16 accumulators (4 rows x 4 tokens): row0=v[32:35], row1=v[36:39], row2=v[40:43], row3=v[44:47]
    .irp acc, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47
        v_mov_b32   v\acc, 0
    .endr

    ; Prefetch chunk 0: w0..w3 -> v[24:27], sc0..sc3 -> v[20:23]
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc

    s_mov_b32       s34, 0                  ; grp_idx = 0
    s_setprio       1

.Lnvsl_k_loop:
    s_waitcnt       vmcnt(4)
    v_add_nc_u32    v4, s34, v2
    v_cmp_gt_u32    vcc_lo, s10, v4
    v_cndmask_b32   v24, 0, v24, vcc_lo
    v_cndmask_b32   v25, 0, v25, vcc_lo
    v_cndmask_b32   v26, 0, v26, vcc_lo
    v_cndmask_b32   v27, 0, v27, vcc_lo

    NVFP4M_DECODE_ROW_VPERM v24, v4,  v5,  v6,  v7,  v8,  s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v25, v8,  v9,  v10, v11, v12, s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v26, v12, v13, v14, v15, v16, s44, s45, s48
    NVFP4M_DECODE_ROW_VPERM v27, v16, v17, v18, v19, v24, s44, s45, s48

    s_waitcnt       vmcnt(0)
    v_cndmask_b32   v20, 0, v20, vcc_lo
    v_cndmask_b32   v21, 0, v21, vcc_lo
    v_cndmask_b32   v22, 0, v22, vcc_lo
    v_cndmask_b32   v23, 0, v23, vcc_lo
    NVFP4M_DECODE_SCALE_F16X2 v20, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v21, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v22, v24, v25, s46, s47, s49, s50
    NVFP4M_DECODE_SCALE_F16X2 v23, v24, v25, s46, s47, s49, s50

    s_add_u32       s34, s34, 16
    s_cmp_lt_u32    s34, s10
    s_mov_b32       s35, 0
    s_cbranch_scc0  .Lnvsl_no_pref
    s_mov_b32       s35, 1
    s_add_u32       s14, s14, 128
    s_add_u32       s15, s15, 128
    s_add_u32       s28, s28, 128
    s_add_u32       s29, s29, 128
    s_add_u32       s30, s30, 16
    s_add_u32       s31, s31, 16
    s_add_u32       s40, s40, 16
    s_add_u32       s41, s41, 16
.Lnvsl_no_pref:

    s_mov_b32       s37, s36
    s_cmp_gt_u32    s13, 1
    s_cbranch_scc0  .Lnvsl_ld_m1
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_branch        .Lnvsl_prescale
.Lnvsl_ld_m1:
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen

.Lnvsl_prescale:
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

    s_cmp_gt_u32    s13, 1
    s_cbranch_scc0  .Lnvsl_m1_dot

    ; M = 2..4 path
    s_cmp_gt_u32    s13, 2
    s_cbranch_scc0  .Lnvsl_m2_t0
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[20:23], v3, s[24:27], s37 offen   ; x[2]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v32, v36, v40, v44, v24, v25, v26, v27
    s_cmp_gt_u32    s13, 3
    s_cbranch_scc0  .Lnvsl_m3_t1
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen   ; x[3]
    s_waitcnt       vmcnt(2)
    NVFP4M_DOT4_TOK v33, v37, v41, v45, v28, v29, v30, v31
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v34, v38, v42, v46, v20, v21, v22, v23
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v35, v39, v43, v47, v24, v25, v26, v27
    s_branch        .Lnvsl_next_pref

.Lnvsl_m3_t1:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v37, v41, v45, v28, v29, v30, v31
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v34, v38, v42, v46, v20, v21, v22, v23
    s_branch        .Lnvsl_next_pref

.Lnvsl_m2_t0:
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v32, v36, v40, v44, v24, v25, v26, v27
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v33, v37, v41, v45, v28, v29, v30, v31
    s_branch        .Lnvsl_next_pref

.Lnvsl_m1_dot:
    ; M == 1: overlap next chunk's 8 weight/scale loads with x[0] dot via vmcnt(8)!
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvsl_m1_tail
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v32, v36, v40, v44, v28, v29, v30, v31
    s_add_u32       s36, s36, 512
    s_branch        .Lnvsl_k_loop

.Lnvsl_m1_tail:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v32, v36, v40, v44, v28, v29, v30, v31
    s_branch        .Lnvsl_reduce

.Lnvsl_next_pref:
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvsl_reduce
    buffer_load_dword v24, v1, s[16:19], s14 offen slc
    buffer_load_dword v25, v1, s[16:19], s15 offen slc
    buffer_load_dword v26, v1, s[16:19], s28 offen slc
    buffer_load_dword v27, v1, s[16:19], s29 offen slc
    buffer_load_ubyte v20, v2, s[20:23], s30 offen slc
    buffer_load_ubyte v21, v2, s[20:23], s31 offen slc
    buffer_load_ubyte v22, v2, s[20:23], s40 offen slc
    buffer_load_ubyte v23, v2, s[20:23], s41 offen slc
    s_add_u32       s36, s36, 512
    s_branch        .Lnvsl_k_loop

.Lnvsl_reduce:
    s_setprio       0
    s_lshl_b32      s36, s38, 2             ; base_row * 4 B
    s_add_u32       s42, s6, s36
    s_addc_u32      s43, s7, 0              ; s[42:43] = y_row_ptr for m=0; s39 = rem_rows (1..4)
    v_cmp_eq_u32    vcc_lo, 0, v1           ; v1 = lane * 4 (0 ONLY for lane 0; v0 was clobbered by VPERM!)
    s_mov_b32       s50, vcc_lo             ; s50 = lane-0 exec mask
    v_mov_b32       v1, 0                   ; store byte offset 0 for lane 0

.macro NVFP4SL_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s13
    s_cbranch_scc0  .Lnvsl_exit
    NVFP4_WAVE32_REDUCE4 \r0, \r1, \r2, \r3, v28, v29, v30, v31
    v_mul_f32       v24, s12, \r0
    v_mul_f32       v25, s12, \r1
    v_mul_f32       v26, s12, \r2
    v_mul_f32       v27, s12, \r3
    s_and_saveexec_b32 s51, s50
    s_cmp_eq_u32    s39, 4
    s_cbranch_scc0  .Lnvsl_st_tail_\idx
    global_store_dwordx4 v1, v[24:27], s[42:43]
    s_branch        .Lnvsl_st_done_\idx
.Lnvsl_st_tail_\idx:
    global_store_dword v1, v24, s[42:43]
    s_cmp_gt_u32    s39, 1
    s_cbranch_scc0  .Lnvsl_st_done_\idx
    global_store_dword v1, v25, s[42:43] offset:4
    s_cmp_gt_u32    s39, 2
    s_cbranch_scc0  .Lnvsl_st_done_\idx
    global_store_dword v1, v26, s[42:43] offset:8
.Lnvsl_st_done_\idx:
    s_or_b32        exec_lo, exec_lo, s51
    s_add_u32       s42, s42, s33
    s_addc_u32      s43, s43, 0
.endm

    NVFP4SL_STORE4_TOK 0, v32, v36, v40, v44
    NVFP4SL_STORE4_TOK 1, v33, v37, v41, v45
    NVFP4SL_STORE4_TOK 2, v34, v38, v42, v46
    NVFP4SL_STORE4_TOK 3, v35, v39, v43, v47

.Lnvsl_exit:
    s_endpgm
    .space 512, 0

; ============================================================================
; 8. df2_selector_top16_m (Stage 1 U02)
;    GPU DFlash2 rank-256 bilinear candidate_selector + 30*tanh(x/30) + top-16
;    chaining across m = 0..m_cnt-1 draft steps in 1 Wave32 (0 LDS, 32 VGPRs).
;    Writes per-step top-16 (toks, scores), peaks[m] (for spec_conf_gate_cond),
;    and chain_toks[m] (for GPU-chained Block 1 prefix embedding).
;
; User SGPR ABI (10):
;   s[0:1] = desc_va        (64B ik2_df2_sel_desc_t*)
;   s[2:3] = out_va         (IK2_DF2_OFF_SEL_OUT: [m*128]=toks[16]+scores[16],
;                            +1024=peaks[8], +1152=chain_toks[8])
;   s4     = init_prev_tok  (cur_tok for m=0)
;   s5     = m_cnt          (1..7 draft steps)
;   s6     = scan_vocab     (logits row stride in floats)
;   s7     = selector_vocab (codebook vocab size, e.g. 201088)
;   s8     = sc2_comb_bits  (FP32 bits of pred_cb_sc2 * succ_cb_sc2)
;   s9     = flags          (bit0 = use_shortlist)
; Grid: (1, 1, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 60, LDS: 0
; ============================================================================
.globl df2_selector_top16_m
.p2align 8
.type df2_selector_top16_m,@function

df2_selector_top16_m:
    s_cmp_eq_u32    s5, 0
    s_cbranch_scc1  .Ldfs_exit
    s_min_u32       s5, s5, 8               ; clamp m_cnt <= 8

    ; Load 64-byte descriptor via K$
    s_load_dwordx4  s[16:19], s[0:1], 0x00  ; s[16:17]=pred_q, s[18:19]=pred_sc
    s_load_dwordx4  s[20:23], s[0:1], 0x10  ; s[20:21]=succ_q, s[22:23]=succ_sc
    s_load_dwordx4  s[24:27], s[0:1], 0x20  ; s[24:25]=sel_h,  s[26:27]=stats
    s_load_dwordx4  s[28:31], s[0:1], 0x30  ; s[28:29]=logits, s[30:31]=shortlist_ids
    s_waitcnt       lgkmcnt(0)

    ; Zero-LDS v_perm_b32 LUT constants into s44..s50
    s_mov_b32       s44, 0x46444240
    s_mov_b32       s45, 0x3E3C3800
    s_mov_b32       s46, 0x23222120
    s_mov_b32       s47, 0x1E1C1800
    s_mov_b32       s48, 0x000C000C
    s_mov_b32       s49, 0x0C0C000C
    s_mov_b32       s50, 0x00002000

    v_and_b32       v0, 31, v0              ; lane 0..31
    v_lshlrev_b32   v1, 2, v0               ; FP4 dword byte offset = lane * 4
    v_lshrrev_b32   v2, 1, v0               ; FP8 scale byte offset = lane >> 1
    v_lshlrev_b32   v3, 5, v0               ; sel_h byte offset = lane * 32 (8 FP32s)

    s_mov_b32       s32, s4                 ; prev_tok = init_prev_tok
    s_mov_b32       s33, 0                  ; m = 0
    s_lshl_b32      s39, s6, 2              ; logits row stride = scan_vocab * 4
    s_mov_b32       s52, s2                 ; out_step_va lo
    s_mov_b32       s53, s3                 ; out_step_va hi

.Ldfs_m_loop:
    ; 1. Load sel_h[m, lane*8 .. lane*8+7] -> v[12:19]
    global_load_dwordx4 v[12:15], v3, s[24:25]
    global_load_dwordx4 v[16:19], v3, s[24:25] offset:16

    ; Load pred_cb[prev_tok] if prev_tok < selector_vocab
    s_cmp_lt_u32    s32, s7
    s_cbranch_scc0  .Ldfs_pred_zero
    s_lshl_b32      s36, s32, 7             ; (prev_tok * 128) lo
    s_lshr_b32      s37, s32, 25            ; (prev_tok * 128) hi
    s_add_u32       s40, s16, s36
    s_addc_u32      s41, s17, s37
    s_lshl_b32      s36, s32, 4             ; (prev_tok * 16) lo
    s_lshr_b32      s37, s32, 28            ; (prev_tok * 16) hi
    s_add_u32       s42, s18, s36
    s_addc_u32      s43, s19, s37
    global_load_dword v24, v1, s[40:41]
    global_load_ubyte v20, v2, s[42:43]
    s_waitcnt       vmcnt(0)
    NVFP4M_DECODE_ROW_VPERM v24, v4, v5, v6, v7, v8, s44, s45, s48
    NVFP4M_DECODE_SCALE_F16X2 v20, v8, v9, s46, s47, s49, s50
    v_pk_mul_f16    v4, v4, v20
    v_pk_mul_f16    v5, v5, v20
    v_pk_mul_f16    v6, v6, v20
    v_pk_mul_f16    v7, v7, v20
    ; Unpack 4x f16x2 -> 8x f32, multiply by sel_h and sc2_comb (s8) -> a_vec in v[12:19]
    .irp idx, 0,1,2,3
        v_cvt_f32_f16   v8,  v[4+\idx]
        v_lshrrev_b32   v9,  16, v[4+\idx]
        v_cvt_f32_f16   v9,  v9
        v_mul_f32       v8,  v8, s8
        v_mul_f32       v9,  v9, s8
        v_mul_f32       v[12+\idx*2],   v[12+\idx*2],   v8
        v_mul_f32       v[12+\idx*2+1], v[12+\idx*2+1], v9
    .endr
    s_branch        .Ldfs_k_init

.Ldfs_pred_zero:
    s_waitcnt       vmcnt(0)
    .irp r, 12,13,14,15,16,17,18,19
        v_mov_b32   v\r, 0
    .endr

.Ldfs_k_init:
    v_mov_b32       v30, 0                  ; out_tok[lane]
    v_mov_b32       v31, 0xF189705F         ; -1e30f out_score[lane]
    s_mov_b32       s34, 0                  ; k = 0..15

.Ldfs_k_loop:
    s_lshl_b32      s35, s34, 2
    s_add_u32       s35, s35, 16            ; offsetof(ik2_logits_stats_t, topk_ids) + k*4
    s_load_dword    s36, s[26:27], s35      ; s36 = v_idx
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s36, s6                 ; v_idx < scan_vocab? (also catches 0xFFFFFFFF)
    s_cbranch_scc0  .Ldfs_k_next

    ; Load raw unary logit U_t[v_idx] (64-bit safe) and map v_idx -> tok_k (s38)
    s_lshl_b32      s35, s36, 2
    s_load_dword    s37, s[28:29], s35      ; s37 = raw_logit
    s_mov_b32       s38, s36
    s_bitcmp1_b32   s9, 0
    s_cbranch_scc0  .Ldfs_tok_ready
    s_or_b32        s54, s30, s31
    s_cmp_eq_u32    s54, 0
    s_cbranch_scc1  .Ldfs_tok_ready
    s_load_dword    s38, s[30:31], s35      ; s38 = shortlist_ids[v_idx]
.Ldfs_tok_ready:
    s_waitcnt       lgkmcnt(0)

    ; Compute bilinear correction corr = <a_vec, succ_cb[tok_k]> if tok_k < selector_vocab
    v_mov_b32       v25, 0
    s_cmp_lt_u32    s38, s7
    s_cbranch_scc0  .Ldfs_softcap
    s_lshl_b32      s35, s38, 7             ; (tok_k * 128) lo
    s_lshr_b32      s54, s38, 25            ; (tok_k * 128) hi
    s_add_u32       s40, s20, s35
    s_addc_u32      s41, s21, s54
    s_lshl_b32      s35, s38, 4             ; (tok_k * 16) lo
    s_lshr_b32      s54, s38, 28            ; (tok_k * 16) hi
    s_add_u32       s42, s22, s35
    s_addc_u32      s43, s23, s54
    global_load_dword v24, v1, s[40:41]
    global_load_ubyte v20, v2, s[42:43]
    s_waitcnt       vmcnt(0)
    NVFP4M_DECODE_ROW_VPERM v24, v4, v5, v6, v7, v8, s44, s45, s48
    NVFP4M_DECODE_SCALE_F16X2 v20, v8, v9, s46, s47, s49, s50
    v_pk_mul_f16    v4, v4, v20
    v_pk_mul_f16    v5, v5, v20
    v_pk_mul_f16    v6, v6, v20
    v_pk_mul_f16    v7, v7, v20
    .irp idx, 0,1,2,3
        v_cvt_f32_f16   v8,  v[4+\idx]
        v_lshrrev_b32   v9,  16, v[4+\idx]
        v_cvt_f32_f16   v9,  v9
        v_fma_f32       v25, v8, v[12+\idx*2],   v25
        v_fma_f32       v25, v9, v[12+\idx*2+1], v25
    .endr
    ; Wave32 DPP reduction of v25 -> lane 0 holds full sum; broadcast lane 0 to all lanes!
    NVFP4_WAVE32_SUM v25, v28
    v_readfirstlane_b32 s35, v25
    v_mov_b32       v25, s35

.Ldfs_softcap:
    ; raw_s = raw_logit + corr; score_k = 30.0f * tanh(raw_s / 30.0f)
    v_add_f32       v25, s37, v25
    v_and_b32       v21, 0x80000000, v25    ; sign bit
    v_and_b32       v22, 0x7FFFFFFF, v25    ; |raw_s|
    v_mul_f32       v22, 0xBDC4F9D9, v22    ; -2 * log2(e) / 30.0f * |raw_s| = -0.09617967 * |raw_s|
    v_exp_f32       v22, v22                ; e = exp(-2 * |raw_s| / 30) in (0, 1]
    v_sub_f32       v23, 1.0, v22           ; 1 - e
    v_add_f32       v22, 1.0, v22           ; 1 + e
    v_rcp_f32       v22, v22
    v_mul_f32       v25, v23, v22           ; tanh(|raw_s|/30)
    v_mul_f32       v25, 0x41F00000, v25    ; * 30.0f
    v_or_b32        v25, v25, v21           ; restore sign

    ; Deposit (s38, v25) into lane k of (v30, v31); restore v0 = v1 >> 2 (clobbered by VPERM!)
    v_lshrrev_b32   v0, 2, v1
    v_cmp_eq_u32    vcc_lo, s34, v0
    v_cndmask_b32   v30, v30, s38, vcc_lo
    v_cndmask_b32   v31, v31, v25, vcc_lo

.Ldfs_k_next:
    s_add_u32       s34, s34, 1
    s_cmp_lt_u32    s34, 16
    s_cbranch_scc1  .Ldfs_k_loop

    ; Restore v0 = lane_id in case all k skipped .Ldfs_softcap
    v_lshrrev_b32   v0, 2, v1
    ; Compute max_s, argmax best_tok (for next step's prev_tok!), and top-1 p1 across lanes 0..15!
    v_cmp_lt_u32    vcc_lo, v0, 16
    v_cndmask_b32   v26, 0xF189705F, v31, vcc_lo
    v_max_f32_dpp   v26, v26, v26 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v26, v26, v26 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v26, v26, v26 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v26, v26, v26 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_readfirstlane_b32 s35, v26            ; s35 = max_s

    ; Find first lane in 0..15 with score == max_s -> best_tok in s32
    v_cmp_eq_f32    vcc_lo, v31, s35
    s_and_b32       s36, vcc_lo, 0x0000FFFF
    s_ff1_i32_b32   s36, s36
    s_cmp_lt_u32    s36, 16
    s_cselect_b32   s36, s36, 0
    v_readlane_b32  s32, v30, s36           ; s32 = best_tok (chains to m+1!)

    ; Softmax denominator z = sum_{k=0..15} exp(score_k - max_s); p1 = 1.0f / z
    v_sub_f32       v27, v31, s35
    v_mul_f32       v27, 0x3FB8AA3B, v27    ; * log2(e)
    v_exp_f32       v27, v27
    v_cmp_lt_u32    vcc_lo, v0, 16
    v_cndmask_b32   v27, 0, v27, vcc_lo
    v_add_f32_dpp   v27, v27, v27 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v27, v27, v27 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v27, v27, v27 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v27, v27, v27 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_max_f32       v27, 0x2B8CBCCC, v27    ; floor 1e-12
    v_rcp_f32       v27, v27                ; p1 = 1 / z

    ; Store 16 toks (+0) and 16 scores (+64) to out_step_va
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s51, vcc_lo
    global_store_dword v1, v30, s[52:53]
    global_store_dword v1, v31, s[52:53] offset:64
    s_or_b32        exec_lo, exec_lo, s51

    ; Lane 0 stores peaks[m] (+1024 + m*4) and chain_toks[m] (+1152 + m*4)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s51, vcc_lo
    s_lshl_b32      s54, s33, 2
    v_mov_b32       v28, s54
    v_mov_b32       v29, s32
    global_store_dword v28, v27, s[2:3] offset:1024
    global_store_dword v28, v29, s[2:3] offset:1152
    s_or_b32        exec_lo, exec_lo, s51

    ; Advance pointers for next step m+1
    s_add_u32       s24, s24, 1024          ; sel_h += 256 * 4 B
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 144           ; stats += sizeof(ik2_logits_stats_t)
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, s39           ; logits += scan_vocab * 4 B
    s_addc_u32      s29, s29, 0
    s_add_u32       s52, s52, 128           ; out_step_va += 128 B
    s_addc_u32      s53, s53, 0
    s_add_u32       s33, s33, 1
    s_cmp_lt_u32    s33, s5
    s_cbranch_scc1  .Ldfs_m_loop

.Ldfs_exit:
    s_endpgm
    .space 512, 0
