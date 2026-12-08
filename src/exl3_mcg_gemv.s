; ============================================================================
; exl3_mcg_gemv.s — Milestone 3 Rev 4: Software-Pipelined VMEM + 4x Unrolled
;                   lgkmcnt(4) EXL3 mcg (K=2/K=3) + Gaussian LUT + Dual WHT16
;
; Software-Pipelining & RDNA 2 (gfx1033) Wave32 Invariants:
;   1. Prologue + Steady-State K-pair VMEM Prefetch (vmcnt(1) & vmcnt(2)):
;      - Each Wave32 splits into two 16-lane half-waves (half_id = lane >> 4):
;        half 0 processes even k_tile = k_pair + 0; half 1 processes odd k_tile = k_pair + 1.
;      - Entry invariant to .Lk_tile_loop: VM_CNT == 3 with FIFO =
;          [x_cur (v26), suh_cur (v27), trellis_cur (v[32:33])].
;      - s_waitcnt vmcnt(1) retires (x_cur, suh_cur) immediately while keeping
;        trellis_cur (slc LPDDR5 load) in flight across the 4-stage input WHT16;
;        if k_pair + 2 < K_tiles, (x_next, suh_next) are issued under per-lane
;        EXEC mask (next_k_tile < K_tiles) BEFORE input WHT16 -> VM_CNT == 3:
;          [trellis_cur (v[32:33]), x_next (v26), suh_next (v27)].
;      - After input WHT16, s_waitcnt vmcnt(2) retires trellis_cur into (v18, v19)
;        and immediately issues trellis_next (v[32:33], slc) under the exact same
;        per-lane EXEC mask (next_k_tile < K_tiles) BEFORE .Lj_loop -> all 3 next-tile
;        loads hide behind 16-weight MCG decode + LDS LUT + FMA (~150+ cycles)!
;      - Final iteration (k_pair + 2 >= K_tiles) skips prefetch and waits vmcnt(0)
;        after input WHT16 -> VM_CNT == 0 guaranteed on loop exit for ALL K_tiles >= 1
;        (including K_tiles = 1, 2, odd, even).
;   2. 4-Way Unrolled Ping-Pong lgkmcnt(4) .Lj_loop:
;      - Eliminates 15 of 16 serial lgkmcnt(0) pipeline drains per K-tile by
;        overlapping pair B's 14 VALU hash ops + 4 DS issues (ds_bpermute_b32 +
;        ds_read_b32) behind pair A's LDS turnaround via s_waitcnt lgkmcnt(4).
;      - Hoists loop-invariant (half_id * 64) ds_bpermute base address into v17.
;   3. Register Footprint:
;      - Max VGPR = v41 (42 VGPRs <= 48 declared <= 64 decode cap -> 20/20 Wave32/SIMD).
;      - Max SGPR = s31 (32 SGPRs <= 48 declared). Zero scratch spills, 1024 B LDS.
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

; Issue 1 step (j) of x_wht ds_bpermute_b32 (-> \v_bp) + EXL3 mcg hash + Gaussian LUT ds_read_b32 (-> \v_lut)
; Advances scalar bit_pos s25 += s14 (k_bits). Pure DS ops only (no SMEM in flight -> strict FIFO lgkmcnt!).
.macro MCG_ISSUE_ONE v_bp, v_lut, bp_byte_off
    v_add_nc_u32    v20, \bp_byte_off, v17      ; (half_id * 16 + j) * 4
    ds_bpermute_b32 \v_bp, v20, v12             ; lgkmcnt += 1

    v_alignbit_b32  v22, v19, v18, s25
    v_lshrrev_b32   v23, s25, v19
    s_cmp_ge_u32    s25, 32
    s_cselect_b32   vcc_lo, -1, 0
    v_cndmask_b32   v22, v22, v23, vcc_lo
    v_and_b32       v22, 0xFFFF, v22

    v_mul_lo_u32    v22, v22, s15               ; state * 0xCBAC1FED
    v_lshrrev_b32   v22, 24, v22                ; top-8-bit lut_idx (0..255)
    v_lshlrev_b32   v22, 2, v22                 ; byte offset in 1 KB LDS (0..1020)
    ds_read_b32     \v_lut, v22                 ; lgkmcnt += 1
    s_add_u32       s25, s25, s14               ; bit_pos += k_bits
.endm

exl3_mcg_gemv:
    ; Bounds check tgid_x < N_tiles and K_tiles > 0
    s_cmp_lt_u32    s16, s13
    s_cbranch_scc0  .Lexit
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lexit

    ; ------------------------------------------------------------------------
    ; Cooperatively load 256-entry FP32 Gaussian LUT (1 KB) into LDS[0..1023]
    ; ------------------------------------------------------------------------
    v_lshlrev_b32   v2, 4, v0                   ; lane * 16 B (0..511)
    global_load_dwordx4 v[4:7], v2, s[6:7]
    v_add_nc_u32    v3, 512, v2                 ; lane * 16 B + 512 (512..1023)
    global_load_dwordx4 v[8:11], v3, s[6:7]
    s_waitcnt       vmcnt(0)
    ds_write_b128   v2, v[4:7]
    ds_write_b128   v3, v[8:11]
    s_waitcnt       lgkmcnt(0)

    ; Split Wave32 into two 16-lane half-waves:
    ;   v1  = local_lane (0..15) -> output row offset within 16-row tile
    ;   v2  = half_id    (0 or 1) -> even K_tiles (half 0) / odd K_tiles (half 1)
    ;   v17 = half_id * 64       -> hoisted ds_bpermute byte base for half-wave!
    v_and_b32       v1, 15, v0
    v_lshrrev_b32   v2, 4, v0
    v_lshlrev_b32   v17, 6, v2

    ; Output row = tgid_x * 16 + local_lane
    s_lshl_b32      s17, s16, 4
    v_add_nc_u32    v3, s17, v1                 ; v3 = row_idx (0..N_dim-1)

    ; Constants in SGPRs
    s_mov_b32       s18, 0x3E800000             ; 0.25f (1/sqrt(16))
    s_lshl_b32      s19, s14, 1                 ; tile_bytes = 2 * k_bits (4 or 6)
    s_mul_i32       s20, s12, s19               ; row_stride_bytes = K_tiles * tile_bytes
    s_cmp_eq_u32    s14, 2
    s_cselect_b32   s21, 0x00000000, 0x0000FFFF ; upper dword mask (4B vs 6B tile)

    ; Base pointer v[6:7] for this lane's output row in w_trellis_ptr (full 64-bit product!)
    v_mul_lo_u32    v4, v3, s20
    v_mul_hi_u32    v7, v3, s20
    v_add_co_u32    v6, vcc_lo, s0, v4
    v_add_co_ci_u32 v7, vcc_lo, s1, v7, vcc_lo

    ; Zero FP32 output-row accumulator
    v_mov_b32       v16, 0

    ; ------------------------------------------------------------------------
    ; VMEM Software-Pipeline Prologue: Prefetch K-pair 0 (k_tile = half_id)
    ; Since s12 >= 1, half 0 (k_tile=0) is ALWAYS valid; half 1 (k_tile=1) is
    ; masked off when s12 == 1 so out-of-bounds lanes never fault!
    ; ------------------------------------------------------------------------
    s_mov_b32       s22, 0                      ; k_pair = 0, 2, 4, ...
    v_mov_b32       v5, v2                      ; k_tile0 = 0 + half_id
    v_lshlrev_b32   v8, 4, v5
    v_add_nc_u32    v8, v8, v1
    v_lshlrev_b32   v8, 1, v8                   ; byte_off = (k_tile0 * 16 + local_lane) * 2
    v_mul_lo_u32    v9, v5, s19
    v_add_co_u32    v10, vcc_lo, v6, v9
    v_add_co_ci_u32 v11, vcc_lo, 0, v7, vcc_lo

    v_mov_b32       v33, 0
    v_cmp_gt_u32    vcc_lo, s12, v5             ; k_tile0 < K_tiles (exec != 0 since s12 >= 1)
    s_and_saveexec_b32 s23, vcc_lo
    global_load_ushort  v26, v8, s[8:9]         ; x[k_pair=0]
    global_load_ushort  v27, v8, s[2:3]         ; suh[k_pair=0]
    global_load_dword   v32, v[10:11], off slc  ; trellis[0..3] (exact 4B!)
    s_cmp_eq_u32    s14, 2
    s_cbranch_scc1  .Lk_pro_done
    global_load_ushort  v33, v[10:11], off offset:4 slc ; trellis[4..5] (exact +2B = 6B total, 0 page-cross!)
.Lk_pro_done:
    s_mov_b32       exec_lo, s23

    ; ========================================================================
    ; Steady-State Software-Pipelined K-Pair Loop
    ; Loop Entry Invariant: VM_CNT == 2 + T (T=1 for K=2, T=2 for K=3)
    ; ========================================================================
.Lk_tile_loop:
    v_add_nc_u32    v5, s22, v2                 ; v5 = k_tile_cur (s22 < s12 => half 0 always active)
    v_cmp_gt_u32    vcc_lo, s12, v5
    s_and_saveexec_b32 s23, vcc_lo              ; mask off half 1 on final odd tile (exec != 0!)

    ; 1. Retire x_cur (v26) & suh_cur (v27); keep T trellis_cur load(s) in flight!
    s_cmp_eq_u32    s14, 2
    s_cbranch_scc0  .Lk_wait_k3
    s_waitcnt       vmcnt(1)
    s_branch        .Lk_cvt_x
.Lk_wait_k3:
    s_waitcnt       vmcnt(2)
.Lk_cvt_x:
    v_cvt_f32_f16   v12, v26
    v_cvt_f32_f16   v13, v27

    ; 2. If next K-pair (s26 = s22 + 2) < K_tiles, compute next addresses & prefetch (x_next, suh_next)
    ;    under strict per-lane bounds mask (v25 < s12) BEFORE input WHT16!
    s_add_u32       s26, s22, 2
    s_cmp_lt_u32    s26, s12
    s_cbranch_scc0  .Lk_wht_no_pf

    v_add_nc_u32    v25, 2, v5                  ; v25 = next_k_tile = k_tile_cur + 2
    v_lshlrev_b32   v8, 4, v25
    v_add_nc_u32    v8, v8, v1
    v_lshlrev_b32   v8, 1, v8                   ; next x/suh byte_off
    v_mul_lo_u32    v9, v25, s19
    v_add_co_u32    v10, vcc_lo, v6, v9
    v_add_co_ci_u32 v11, vcc_lo, 0, v7, vcc_lo  ; next trellis 64-bit addr (computed BEFORE v_cmp!)

    v_cmp_gt_u32    vcc_lo, s12, v25            ; next_k_tile < K_tiles (half 0 active since s26 < s12!)
    s_mov_b32       s30, vcc_lo                 ; save next_valid mask for trellis_next prefetch
    s_and_saveexec_b32 s31, s30
    global_load_ushort v26, v8, s[8:9]          ; x_next   (FIFO: [tr_cur, x_next] -> vmcnt=2)
    global_load_ushort v27, v8, s[2:3]          ; suh_next (FIFO: [tr_cur, x_next, suh_next] -> vmcnt=3)
    s_mov_b32       exec_lo, s31

    ; 3a. Input 16-point WHT across active half-waves while [tr_cur, x_next, suh_next] are in flight!
    v_mul_f32       v12, v12, v13
    WHT16_STAGE     v12, v24, v1, 0, 0x041F
    WHT16_STAGE     v12, v24, v1, 1, 0x081F
    WHT16_STAGE     v12, v24, v1, 2, 0x101F
    WHT16_STAGE     v12, v24, v1, 3, 0x201F
    v_mul_f32       v12, s18, v12

    ; 4a. Retire tr_cur(T) via vmcnt(2) ([x_next, suh_next] remain in flight for BOTH T=1 and T=2!), then issue exact 4B/6B tr_next!
    s_waitcnt       vmcnt(2)
    v_mov_b32       v18, v32
    v_and_b32       v19, s21, v33
    s_and_saveexec_b32 s31, s30
    global_load_dword   v32, v[10:11], off slc
    s_cmp_eq_u32    s14, 2
    s_cbranch_scc1  .Lk_pf_tr_done
    global_load_ushort  v33, v[10:11], off offset:4 slc
.Lk_pf_tr_done:
    s_mov_b32       exec_lo, s31
    s_branch        .Lk_j_entry

.Lk_wht_no_pf:
    ; 3b. Final K-pair: run input WHT16 while tr_cur (vmcnt == 1) finishes arriving from LPDDR5!
    v_mul_f32       v12, v12, v13
    WHT16_STAGE     v12, v24, v1, 0, 0x041F
    WHT16_STAGE     v12, v24, v1, 1, 0x081F
    WHT16_STAGE     v12, v24, v1, 2, 0x101F
    WHT16_STAGE     v12, v24, v1, 3, 0x201F
    v_mul_f32       v12, s18, v12

    ; 4b. Drain final tr_cur -> VM_CNT == 0 on loop exit!
    s_waitcnt       vmcnt(0)
    v_mov_b32       v18, v32
    v_and_b32       v19, s21, v33

.Lk_j_entry:
    ; ------------------------------------------------------------------------
    ; Step 5: 4-Way Unrolled Ping-Pong lgkmcnt(4) Inner Dot-Product (.Lj_loop)
    ;         Buf A = (v34, v35, v36, v37), Buf B = (v38, v39, v40, v41)
    ;         Overlaps 14 VALU ops + 4 DS issues per pair -> ZERO intermediate lgkmcnt(0) stalls!
    ; ------------------------------------------------------------------------
    s_mov_b32       s24, 0                      ; byte_j = 4 * j (0, 16, 32, 48)
    s_mov_b32       s25, 0                      ; bit_pos = j * k_bits

    ; Prime Buf A with pair (j=0, j=1) -> 4 DS ops in flight (lgkmcnt == 4)
    MCG_ISSUE_ONE   v34, v36, 0
    MCG_ISSUE_ONE   v35, v37, 4

.Lj_loop:
    ; Issue pair (j+2, j+3) into Buf B -> 8 DS ops in flight (lgkmcnt == 8)
    s_add_u32       s29, s24, 8
    MCG_ISSUE_ONE   v38, v40, s29
    s_add_u32       s29, s24, 12
    MCG_ISSUE_ONE   v39, v41, s29

    ; Retire Buf A (lgkmcnt(4)) and accumulate while Buf B finishes in LDS!
    s_waitcnt       lgkmcnt(4)
    v_fma_f32       v16, v36, v34, v16
    v_fma_f32       v16, v37, v35, v16

    s_add_u32       s24, s24, 16                ; next 4-weight group (16, 32, 48, 64)
    s_cmp_lt_u32    s24, 64
    s_cbranch_scc0  .Lj_loop_tail

    ; Issue next group's pair (j+4, j+5) into Buf A -> 8 DS ops in flight (lgkmcnt == 8)
    MCG_ISSUE_ONE   v34, v36, s24
    s_add_u32       s29, s24, 4
    MCG_ISSUE_ONE   v35, v37, s29

    ; Retire Buf B (lgkmcnt(4)) and accumulate while Buf A finishes in LDS!
    s_waitcnt       lgkmcnt(4)
    v_fma_f32       v16, v40, v38, v16
    v_fma_f32       v16, v41, v39, v16
    s_branch        .Lj_loop

.Lj_loop_tail:
    ; Drain final pair (j=14, j=15) in Buf B -> LGKM_CNT == 0!
    s_waitcnt       lgkmcnt(0)
    v_fma_f32       v16, v40, v38, v16
    v_fma_f32       v16, v41, v39, v16

    s_mov_b32       exec_lo, s23                ; restore full Wave32 exec mask
    s_mov_b32       s22, s26                    ; k_pair += 2
    s_cmp_lt_u32    s22, s12
    s_cbranch_scc1  .Lk_tile_loop

    ; ------------------------------------------------------------------------
    ; Step 6: Cross-half reduction + Output 16-point WHT + svh[row] store
    ; ------------------------------------------------------------------------
    s_mov_b32       s27, 0x76543210
    s_mov_b32       s28, 0xFEDCBA98
    v_permlanex16_b32 v24, v16, s27, s28
    v_add_f32       v16, v16, v24

    WHT16_STAGE     v16, v24, v1, 0, 0x041F
    WHT16_STAGE     v16, v24, v1, 1, 0x081F
    WHT16_STAGE     v16, v24, v1, 2, 0x101F
    WHT16_STAGE     v16, v24, v1, 3, 0x201F
    v_mul_f32       v16, s18, v16

    v_cmp_eq_u32    vcc_lo, 0, v2
    s_and_saveexec_b32 s29, vcc_lo
    s_cbranch_execz .Lexit

    v_lshlrev_b32   v25, 1, v3
    global_load_ushort v26, v25, s[4:5]
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v26, v26
    v_mul_f32       v16, v16, v26

    v_lshlrev_b32   v27, 2, v3
    global_store_dword v27, v16, s[10:11]

.Lexit:
    s_endpgm
