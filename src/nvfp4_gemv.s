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
    s_mov_b32       s16, s0
    s_and_b32       s17, s1, 0x0000FFFF
    s_mul_i32       s18, s9, s34
    s_mov_b32       s19, 0x31014000

    s_mov_b32       s20, s2
    s_and_b32       s21, s3, 0x0000FFFF
    s_mul_i32       s22, s9, s8
    s_mov_b32       s23, 0x31014000

    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_lshl_b32      s26, s8, 5              ; K * 2 B = K_groups * 32
    s_mov_b32       s27, 0x31014000

    ; 4 single-SGPR weight row offsets: s13, s14, s15, s28
    s_mul_i32       s13, s12, s34
    s_add_u32       s14, s13, s34
    s_add_u32       s15, s14, s34
    s_add_u32       s28, s15, s34

    ; 4 single-SGPR scale row offsets: s29, s30, s31, s32
    s_mul_i32       s29, s12, s8
    s_add_u32       s30, s29, s8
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
    buffer_load_dword   v4,      v1, s[16:19], s13 offen
    buffer_load_dword   v5,      v1, s[16:19], s14 offen
    buffer_load_dword   v6,      v1, s[16:19], s15 offen
    buffer_load_dword   v7,      v1, s[16:19], s28 offen
    buffer_load_ubyte   v12,     v2, s[20:23], s29 offen
    buffer_load_ubyte   v13,     v2, s[20:23], s30 offen
    buffer_load_ubyte   v14,     v2, s[20:23], s31 offen
    buffer_load_ubyte   v15,     v2, s[20:23], s32 offen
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

    buffer_load_dword   v20,       v1, s[16:19], s13 offen
    buffer_load_dword   v21,       v1, s[16:19], s14 offen
    buffer_load_dword   v22,       v1, s[16:19], s15 offen
    buffer_load_dword   v23,       v1, s[16:19], s28 offen
    buffer_load_ubyte   v28,       v2, s[20:23], s29 offen
    buffer_load_ubyte   v29,       v2, s[20:23], s30 offen
    buffer_load_ubyte   v30,       v2, s[20:23], s31 offen
    buffer_load_ubyte   v31,       v2, s[20:23], s32 offen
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

    buffer_load_dword   v4,      v1, s[16:19], s13 offen
    buffer_load_dword   v5,      v1, s[16:19], s14 offen
    buffer_load_dword   v6,      v1, s[16:19], s15 offen
    buffer_load_dword   v7,      v1, s[16:19], s28 offen
    buffer_load_ubyte   v12,     v2, s[20:23], s29 offen
    buffer_load_ubyte   v13,     v2, s[20:23], s30 offen
    buffer_load_ubyte   v14,     v2, s[20:23], s31 offen
    buffer_load_ubyte   v15,     v2, s[20:23], s32 offen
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
    NVFP4_DOT8_LUT_PP   v16, v4, v12, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v17, v5, v13, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v18, v6, v14, v8, v9, v10, v11
    NVFP4_DOT8_LUT_PP   v19, v7, v15, v8, v9, v10, v11
    s_branch            .Lnv4_reduce

.Lnv4_tail_B:
    s_setprio       0
    s_waitcnt           vmcnt(0)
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
;   s[6:7] = y_ptr        (FP32[M, N] row-major output matrix)
;   s8     = K_groups     (K / 16, multiple of 16)
;   s9     = N_dim        (output rows, multiple of 4)
;   s10    = tensor_scale (FP32 bits)
;   s11    = M            (batch size 1..8)
; System SGPR: s12 = tgid_x (16-row tile 0..(N_dim+15)/16-1)
; Grid: ((N_dim + 15) / 16, 1, 1), Block: (128, 1, 1), VGPRs: 64, SGPRs: 48, LDS: 1024 B
; ============================================================================
.macro NVFP4M_DECODE_ROW w_raw, d0, d1, d2, d3
    v_and_b32       v0, 0xFF, \w_raw
    v_lshlrev_b32   v0, 2, v0
    ds_read_b32     \d0, v0
    v_bfe_u32       v0, \w_raw, 8, 8
    v_lshlrev_b32   v0, 2, v0
    ds_read_b32     \d1, v0
    v_bfe_u32       v0, \w_raw, 16, 8
    v_lshlrev_b32   v0, 2, v0
    ds_read_b32     \d2, v0
    v_bfe_u32       v0, \w_raw, 24, 8
    v_lshlrev_b32   v0, 2, v0
    ds_read_b32     \d3, v0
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
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lnvm_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lnvm_exit

    ; Build 256-entry pair-of-FP4 -> f16vec2 LUT in 1 KB LDS (128 threads x 2 iters!)
    s_mov_b32       s14, 0
.Lnvm_lut_init:
    v_add_nc_u32    v24, s14, v0
    v_and_b32       v25, 0x0F, v24
    DECODE_FP4_E2M1 v26, v25, v28, v29, v30
    v_lshrrev_b32   v25, 4, v24
    DECODE_FP4_E2M1 v27, v25, v28, v29, v30
    v_cvt_pkrtz_f16_f32 v26, v26, v27
    v_lshlrev_b32   v25, 2, v24
    ds_write_b32    v25, v26
    s_add_u32       s14, s14, 128
    s_cmp_lt_u32    s14, 256
    s_cbranch_scc1  .Lnvm_lut_init
    s_waitcnt       lgkmcnt(0)
    s_barrier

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

    ; Build 4-SGPR GFX10 raw buffer SRDs (OOB_SELECT=3, RESOURCE_LEVEL=1, FMT=0x14):
    ;   W SRD in s[16:19] (num_records = N_dim * K_groups * 8)
    ;   S SRD in s[20:23] (num_records = N_dim * K_groups)
    ;   X SRD in s[24:27] (num_records = M * K_groups * 32)
    s_lshl_b32      s34, s8, 3              ; w_row_bytes = K_groups * 8
    s_mov_b32       s16, s0
    s_and_b32       s17, s1, 0x0000FFFF
    s_mul_i32       s18, s9, s34
    s_mov_b32       s19, 0x31014000

    s_mov_b32       s20, s2
    s_and_b32       s21, s3, 0x0000FFFF
    s_mul_i32       s22, s9, s8
    s_mov_b32       s23, 0x31014000

    s_lshl_b32      s32, s8, 5              ; x_tok_stride = K * 2 = K_groups * 32
    s_mov_b32       s24, s4
    s_and_b32       s25, s5, 0x0000FFFF
    s_mul_i32       s26, s11, s32           ; num_records = M * K * 2
    s_mov_b32       s27, 0x31014000

    ; 4 single-SGPR 32-bit weight row offsets: s14, s15, s28, s29
    s_mul_i32       s14, s13, s34
    s_add_u32       s15, s14, s34
    s_add_u32       s28, s15, s34
    s_add_u32       s29, s28, s34

    ; 4 single-SGPR 32-bit scale row offsets: s30, s31, s40, s41
    s_mul_i32       s30, s13, s8
    s_add_u32       s31, s30, s8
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
    buffer_load_dword v24, v1, s[16:19], s14 offen
    buffer_load_dword v25, v1, s[16:19], s15 offen
    buffer_load_dword v26, v1, s[16:19], s28 offen
    buffer_load_dword v27, v1, s[16:19], s29 offen
    buffer_load_ubyte v20, v2, s[20:23], s30 offen
    buffer_load_ubyte v21, v2, s[20:23], s31 offen
    buffer_load_ubyte v22, v2, s[20:23], s40 offen
    buffer_load_ubyte v23, v2, s[20:23], s41 offen

    s_mov_b32       s34, 0                  ; grp_idx = 0
    s_setprio       1

.Lnvm_k_loop:
    ; Wait ONLY for w0..w3 (sc0..sc3 remain in flight during all 16 LDS reads!)
    s_waitcnt       vmcnt(4)

    ; Decode all 4 rows' weights via 1 KB LDS LUT -> v[4:19]
    NVFP4M_DECODE_ROW v24, v4,  v5,  v6,  v7
    NVFP4M_DECODE_ROW v25, v8,  v9,  v10, v11
    NVFP4M_DECODE_ROW v26, v12, v13, v14, v15
    NVFP4M_DECODE_ROW v27, v16, v17, v18, v19

    ; Now wait for sc0..sc3 and decode to packed f16vec2(sc, sc) in v[20:23] while LDS reads finish!
    s_waitcnt       vmcnt(0)
    NVFP4_DECODE_FP8_FAST v25, v20, v0, v24
    v_cvt_pkrtz_f16_f32   v20, v25, v25
    NVFP4_DECODE_FP8_FAST v25, v21, v0, v24
    v_cvt_pkrtz_f16_f32   v21, v25, v25
    NVFP4_DECODE_FP8_FAST v25, v22, v0, v24
    v_cvt_pkrtz_f16_f32   v22, v25, v25
    NVFP4_DECODE_FP8_FAST v25, v23, v0, v24
    v_cvt_pkrtz_f16_f32   v23, v25, v25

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

    ; Load x[0] into v[24:27] via X buffer SRD while LDS reads finish, then pre-scale all 4 rows!
    s_mov_b32       s37, s36
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       lgkmcnt(0)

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

    ; Token 0
    s_cmp_gt_u32    s11, 1
    s_cbranch_scc0  .Lnvm_m0_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v32, v40, v48, v56, v24, v25, v26, v27

    ; Token 1
    s_cmp_gt_u32    s11, 2
    s_cbranch_scc0  .Lnvm_m1_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v33, v41, v49, v57, v28, v29, v30, v31

    ; Token 2
    s_cmp_gt_u32    s11, 3
    s_cbranch_scc0  .Lnvm_m2_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v34, v42, v50, v58, v24, v25, v26, v27

    ; Token 3
    s_cmp_gt_u32    s11, 4
    s_cbranch_scc0  .Lnvm_m3_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v35, v43, v51, v59, v28, v29, v30, v31

    ; Token 4
    s_cmp_gt_u32    s11, 5
    s_cbranch_scc0  .Lnvm_m4_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v36, v44, v52, v60, v24, v25, v26, v27

    ; Token 5
    s_cmp_gt_u32    s11, 6
    s_cbranch_scc0  .Lnvm_m5_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[24:27], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v37, v45, v53, v61, v28, v29, v30, v31

    ; Token 6
    s_cmp_gt_u32    s11, 7
    s_cbranch_scc0  .Lnvm_m6_last
    s_add_u32       s37, s37, s32
    buffer_load_dwordx4 v[28:31], v3, s[24:27], s37 offen
    s_waitcnt       vmcnt(1)
    NVFP4M_DOT4_TOK v38, v46, v54, v62, v24, v25, v26, v27

    ; Token 7 (in v[28:31]): prefetch ALL 8 next loads BEFORE waiting on x[7]!
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_m7_np
    buffer_load_dword v24, v1, s[16:19], s14 offen
    buffer_load_dword v25, v1, s[16:19], s15 offen
    buffer_load_dword v26, v1, s[16:19], s28 offen
    buffer_load_dword v27, v1, s[16:19], s29 offen
    buffer_load_ubyte v20, v2, s[20:23], s30 offen
    buffer_load_ubyte v21, v2, s[20:23], s31 offen
    buffer_load_ubyte v22, v2, s[20:23], s40 offen
    buffer_load_ubyte v23, v2, s[20:23], s41 offen
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
.Lnvm_m7_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK v39, v47, v55, v63, v28, v29, v30, v31
    s_branch        .Lnvm_reduce

.macro NVFP4M_LAST_EVEN lbl, a0, a1, a2, a3
\lbl:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK \a0, \a1, \a2, \a3, v24, v25, v26, v27
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  .Lnvm_reduce
    buffer_load_dword v24, v1, s[16:19], s14 offen
    buffer_load_dword v25, v1, s[16:19], s15 offen
    buffer_load_dword v26, v1, s[16:19], s28 offen
    buffer_load_dword v27, v1, s[16:19], s29 offen
    buffer_load_ubyte v20, v2, s[20:23], s30 offen
    buffer_load_ubyte v21, v2, s[20:23], s31 offen
    buffer_load_ubyte v22, v2, s[20:23], s40 offen
    buffer_load_ubyte v23, v2, s[20:23], s41 offen
    s_branch        .Lnvm_k_next
.endm

.macro NVFP4M_LAST_ODD lbl, a0, a1, a2, a3
\lbl:
    s_cmp_eq_u32    s35, 0
    s_cbranch_scc1  \lbl\()_np
    buffer_load_dword v24, v1, s[16:19], s14 offen
    buffer_load_dword v25, v1, s[16:19], s15 offen
    buffer_load_dword v26, v1, s[16:19], s28 offen
    buffer_load_dword v27, v1, s[16:19], s29 offen
    buffer_load_ubyte v20, v2, s[20:23], s30 offen
    buffer_load_ubyte v21, v2, s[20:23], s31 offen
    buffer_load_ubyte v22, v2, s[20:23], s40 offen
    buffer_load_ubyte v23, v2, s[20:23], s41 offen
    s_waitcnt       vmcnt(8)
    NVFP4M_DOT4_TOK \a0, \a1, \a2, \a3, v28, v29, v30, v31
    s_branch        .Lnvm_k_next
\lbl\()_np:
    s_waitcnt       vmcnt(0)
    NVFP4M_DOT4_TOK \a0, \a1, \a2, \a3, v28, v29, v30, v31
    s_branch        .Lnvm_reduce
.endm

    NVFP4M_LAST_EVEN .Lnvm_m0_last, v32, v40, v48, v56
    NVFP4M_LAST_ODD  .Lnvm_m1_last, v33, v41, v49, v57
    NVFP4M_LAST_EVEN .Lnvm_m2_last, v34, v42, v50, v58
    NVFP4M_LAST_ODD  .Lnvm_m3_last, v35, v43, v51, v59
    NVFP4M_LAST_EVEN .Lnvm_m4_last, v36, v44, v52, v60
    NVFP4M_LAST_ODD  .Lnvm_m5_last, v37, v45, v53, v61
    NVFP4M_LAST_EVEN .Lnvm_m6_last, v38, v46, v54, v62

.Lnvm_k_next:
    s_add_u32       s36, s36, 512
    s_branch        .Lnvm_k_loop

.Lnvm_reduce:
    s_setprio       0
    ; Recover lane_id = w_off >> 2 into v0
    v_lshrrev_b32   v0, 2, v1
    s_lshl_b32      s36, s13, 2             ; base_row * 4 B
    s_add_u32       s38, s6, s36
    s_addc_u32      s39, s7, 0              ; y_row_ptr for m=0
    v_mov_b32       v1, 0

.macro NVFP4M_STORE4_TOK idx, r0, r1, r2, r3
    s_cmp_lt_u32    \idx, s11
    s_cbranch_scc0  .Lnvm_exit
    NVFP4_WAVE32_SUM \r0, v28
    NVFP4_WAVE32_SUM \r1, v28
    NVFP4_WAVE32_SUM \r2, v28
    NVFP4_WAVE32_SUM \r3, v28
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

.Lnvm_exit:
    s_endpgm
