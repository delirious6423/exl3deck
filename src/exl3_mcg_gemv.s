; ============================================================================
; exl3_mcg_gemv.s — Milestone 3 Rev 3: Full EXL3 mcg (K=2/K=3) + Gaussian LUT
;                   + Dual suh/svh 16-pt WHT GEMV for RDNA 2 (gfx1033)
;
; Upgrades over Rev 2:
;   1. Exact 256-entry Gaussian codebook LUT (1 KB in LDS, loaded cooperatively
;      by Wave32 at kernel entry from gauss_lut_ptr) replacing uniform 2^-15.
;   2. Full dual Hadamard rotation:
;        y_tile = svh * WHT16( W_mcg_decoded @ WHT16(suh * x_tile) )
;      Each Wave32 computes 16 output rows (1 output row per half-wave lane?
;      No: Wave32 computes 16 consecutive output rows in a single 16-row block:
;        - Accumulates 16 rows in v16 (1 row per lane 0..15 across 2 K-splits
;          in lanes 0..15 and 16..31),
;        - Reduces across the two half-waves via v_permlanex16_b32,
;        - Runs the output 16-point WHT in-register across lanes 0..15 via
;          ds_swizzle_b32 (BitMode 0x041F..0x201F) and multiplies by svh[row]!
;   3. Fixed ds_swizzle_b32 BitMode offsets (0x041F, 0x081F, 0x101F, 0x201F).
;   4. Fixed v_alignbit_b32 >= 32 wraparound + K=2/K=3 upper-byte masking.
;   5. Non-temporal `slc` streaming loads on trellis weights; L2-cached `x`,
;      `suh`, `svh`, and `gauss_lut`.
;
; User SGPR ABI (COMPUTE_USER_DATA_0..15):
;   s[0:1]  = w_trellis_ptr (packed K-bit mcg trellis tiles, 16-row blocks)
;   s[2:3]  = suh_ptr       (FP16[K_dim] input Hadamard sign/scales, L2 cached)
;   s[4:5]  = svh_ptr       (FP16[N_dim] output Hadamard sign/scales, L2 cached)
;   s[6:7]  = gauss_lut_ptr (FP32[256] exact Gaussian quantile LUT -> 1 KB LDS)
;   s[8:9]  = x_ptr         (FP16[K_dim] input activation, L2 cached)
;   s[10:11]= y_ptr         (FP32[N_dim] output vector)
;   s12     = K_tiles       (K_dim / 16)
;   s13     = N_tiles       (N_dim / 16; 1 Wave32 = 16 output rows)
;   s14     = k_bits        (2 or 3)
;   s15     = mcg_mult      (0xCBAC1FED)
;
; System SGPR: s16 = tgid_x (output 16-row tile index, 0..N_tiles-1)
; LDS required: 1024 bytes (256 * 4 B Gaussian LUT)
; Grid: (N_tiles, 1, 1), Block: (32, 1, 1) (Wave32)
; ============================================================================

.text
.globl exl3_mcg_gemv
.p2align 8
.type exl3_mcg_gemv,@function

; In-register 16-point orthonormal WHT across each 16-lane half-wave (BitMode XOR)
.macro WHT16_STAGE val, tmp, lane, bit_idx, swz_imm
    ds_swizzle_b32  \tmp, \val offset:\swz_imm
    s_waitcnt       lgkmcnt(0)
    v_and_b32       v28, (1 << \bit_idx), \lane
    v_cmp_ne_u32    vcc_lo, 0, v28
    v_add_f32       v29, \val, \tmp
    v_sub_f32       v30, \tmp, \val
    v_cndmask_b32   \val, v29, v30, vcc_lo
.endm

exl3_mcg_gemv:
    ; Bounds check tgid_x < N_tiles and K_tiles > 0
    s_cmp_lt_u32    s16, s13
    s_cbranch_scc0  .Lexit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lexit

    ; ------------------------------------------------------------------------
    ; Prologue: Cooperatively load 256-entry FP32 Gaussian LUT (1 KB) into LDS
    ;           32 lanes x 8 floats (2x dwordx4) = 256 floats
    ; ------------------------------------------------------------------------
    v_lshlrev_b32   v2, 4, v0               ; lane * 16 B (0..511)
    global_load_dwordx4 v[4:7], v2, s[6:7]
    v_add_nc_u32    v3, 512, v2             ; lane * 16 B + 512 (512..1023)
    global_load_dwordx4 v[8:11], v3, s[6:7]
    s_waitcnt       vmcnt(0)
    ds_write_b128   v2, v[4:7]
    ds_write_b128   v3, v[8:11]
    s_waitcnt       lgkmcnt(0)

    ; Split Wave32 into two 16-lane half-waves:
    ;   v1 = local_lane (0..15) -> output row offset within this 16-row tile
    ;   v2 = half_id    (0 or 1) -> splits K_tiles into even (half 0) / odd (half 1)
    v_and_b32       v1, 15, v0
    v_lshrrev_b32   v2, 4, v0

    ; Output row = tgid_x * 16 + local_lane
    s_lshl_b32      s17, s16, 4             ; base_row = tgid_x * 16
    v_add_nc_u32    v3, s17, v1             ; v3 = row_idx (0..N_dim-1)

    ; Constants in SGPRs
    s_mov_b32       s18, 0x3E800000         ; 0.25f (1/sqrt(16))
    s_lshl_b32      s19, s14, 1             ; tile_bytes = 2 * k_bits (4 for K=2, 6 for K=3)
    s_mul_i32       s20, s12, s19           ; row_stride_bytes = K_tiles * tile_bytes
    s_cmp_eq_u32    s14, 2
    s_cselect_b32   s21, 0x00000000, 0x0000FFFF ; upper dword mask for 4B vs 6B tile

    ; Base pointer for this lane's output row in w_trellis_ptr
    v_mul_lo_u32    v4, v3, s20
    v_add_co_u32    v6, vcc_lo, s0, v4
    v_mov_b32       v7, 0
    v_add_co_ci_u32 v7, vcc_lo, s1, v7, vcc_lo

    ; Zero FP32 output-row accumulator
    v_mov_b32       v16, 0

    ; Each half-wave processes alternating K-tiles: k_tile = half_id, half_id+2, ...
    ; (Using v_readfirstlane or per-half loop; here both halves step by 2 in sync)
    s_mov_b32       s22, 0                  ; k_pair = 0, 2, 4, ...

.Lk_tile_loop:
    ; k_tile for this half-wave = s22 + half_id (v2)
    v_add_nc_u32    v5, s22, v2             ; v5 = k_tile
    v_cmp_gt_u32    vcc_lo, s12, v5
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Lk_tile_next

    ; ------------------------------------------------------------------------
    ; Step 1: Load 16 FP16 activations + 16 FP16 suh scales (1 element/lane)
    ;         k_elem = k_tile * 16 + local_lane -> byte_off = k_elem * 2
    ; ------------------------------------------------------------------------
    v_lshlrev_b32   v8, 4, v5
    v_add_nc_u32    v8, v8, v1
    v_lshlrev_b32   v8, 1, v8               ; byte_off = k_elem * 2

    global_load_ushort v12, v8, s[8:9]      ; x[k_elem] (FP16, L2 cached)
    global_load_ushort v13, v8, s[2:3]      ; suh[k_elem] (FP16, L2 cached)

    ; Load packed trellis 16-weight tile for (row=v3, k_tile=v5) with SLC bypass
    v_mul_lo_u32    v9, v5, s19             ; k_tile * tile_bytes
    v_add_co_u32    v10, vcc_lo, v6, v9
    v_add_co_ci_u32 v11, vcc_lo, 0, v7, vcc_lo
    global_load_dwordx2 v[18:19], v[10:11], off slc

    s_waitcnt       vmcnt(0)

    ; Mask upper bytes beyond tile_bytes (4 B for K=2, 6 B for K=3)
    v_and_b32       v19, s21, v19

    ; Pre-scale and run 16-point input WHT across the half-wave
    v_cvt_f32_f16   v12, v12
    v_cvt_f32_f16   v13, v13
    v_mul_f32       v12, v12, v13
    WHT16_STAGE     v12, v24, v1, 0, 0x041F
    WHT16_STAGE     v12, v24, v1, 1, 0x081F
    WHT16_STAGE     v12, v24, v1, 2, 0x101F
    WHT16_STAGE     v12, v24, v1, 3, 0x201F
    v_mul_f32       v12, s18, v12           ; x_wht[local_lane]

    ; ------------------------------------------------------------------------
    ; Step 2: Inner 16-element dot product for this lane's row against x_wht[0..15]
    ;         Broadcast x_wht[j] from lane j via v_readlane_b32? Each half-wave
    ;         has its own x_wht, so use ds_swizzle/bpermute or 16-step loop via
    ;         v_permlane16_b32 / ds_bpermute_b32!
    ; ------------------------------------------------------------------------
    s_mov_b32       s24, 0                  ; j = 0..15
    s_mov_b32       s25, 0                  ; bit_pos = j * k_bits

.Lj_loop:
    ; Fetch x_wht[j] from lane (half_id * 16 + j) via ds_bpermute_b32
    v_lshlrev_b32   v20, 4, v2              ; half_id * 16
    v_add_nc_u32    v20, s24, v20           ; src_lane = half_id*16 + j
    v_lshlrev_b32   v20, 2, v20             ; byte addr = src_lane * 4
    ds_bpermute_b32 v21, v20, v12           ; v21 = x_wht[j]

    ; Extract 16-bit trellis state window at bit_pos = s25 (handles >= 32 safely)
    v_alignbit_b32  v22, v19, v18, s25
    v_lshrrev_b32   v23, s25, v19
    s_cmp_ge_u32    s25, 32
    s_cselect_b32   vcc_lo, -1, 0
    v_cndmask_b32   v22, v22, v23, vcc_lo
    v_and_b32       v22, 0xFFFF, v22        ; 16-bit trellis state

    ; EXL3 mcg hash -> top 8 bits index into 256-entry Gaussian LUT in LDS
    v_mul_lo_u32    v22, v22, s15           ; state * 0xCBAC1FED
    v_lshrrev_b32   v22, 24, v22            ; lut_idx (0..255)
    v_lshlrev_b32   v22, 2, v22             ; byte offset in LDS (0..1020)
    ds_read_b32     v23, v22                ; w_gauss = gauss_lut[lut_idx]
    s_waitcnt       lgkmcnt(0)

    v_fma_f32       v16, v23, v21, v16      ; acc[row] += w_gauss * x_wht[j]

    s_add_u32       s24, s24, 1
    s_add_u32       s25, s25, s14
    s_cmp_lt_u32    s24, 16
    s_cbranch_scc1  .Lj_loop

.Lk_tile_next:
    s_or_b32        exec_lo, exec_lo, s23   ; restore full Wave32 exec mask
    s_add_u32       s22, s22, 2
    s_cmp_lt_u32    s22, s12
    s_cbranch_scc1  .Lk_tile_loop

    ; ------------------------------------------------------------------------
    ; Step 3: Reduce even-K (lanes 0..15) + odd-K (lanes 16..31) via cross-half
    ;         v_permlanex16_b32, then apply output 16-point WHT + svh[row]!
    ; ------------------------------------------------------------------------
    s_mov_b32       s27, 0x76543210
    s_mov_b32       s28, 0xFEDCBA98
    v_permlanex16_b32 v24, v16, s27, s28    ; lane i gets lane (i^16)'s partial sum
    v_add_f32       v16, v16, v24           ; lanes 0..15 hold full 16-row pre-WHT sums

    ; Output 16-point orthonormal WHT across lanes 0..15
    WHT16_STAGE     v16, v24, v1, 0, 0x041F
    WHT16_STAGE     v16, v24, v1, 1, 0x081F
    WHT16_STAGE     v16, v24, v1, 2, 0x101F
    WHT16_STAGE     v16, v24, v1, 3, 0x201F
    v_mul_f32       v16, s18, v16           ; normalize by 1/4

    ; Only half-wave 0 (lanes 0..15) applies svh[row] and writes y[row]
    v_cmp_eq_u32    vcc_lo, 0, v2
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lexit

    v_lshlrev_b32   v25, 1, v3              ; row * 2 B (FP16 svh)
    global_load_ushort v26, v25, s[4:5]     ; svh[row] (FP16, L2 cached)
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v26, v26
    v_mul_f32       v16, v16, v26           ; y[row] = svh[row] * y_wht[row]

    v_lshlrev_b32   v27, 2, v3              ; row * 4 B (FP32 y)
    global_store_dword v27, v16, s[10:11]

.Lexit:
    s_endpgm
