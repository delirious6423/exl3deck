; ============================================================================
; bw_slc_bench.s — Phase 0 Rev 3: 2x Double-Buffered slc Bandwidth Bench
;
; Target: Steam Deck OLED (RDNA 2 / gfx1033, Wave32)
; Upgrades over Rev 2:
;   - 2x unrolled double-buffered `global_load_dwordx4 ... slc` with
;     `s_waitcnt vmcnt(1)` to hide LPDDR5-6400 latency across 8 CUs.
;   - Uses `saddr` addressing mode (SALU base increment) instead of 4x VALU
;     64-bit carries inside the hot loop.
;   - Guards `iters == 0` and `n_vec4 == 0`.
;
; User SGPR ABI (COMPUTE_USER_DATA_0..5):
;   s[0:1] = src_ptr  (64-bit GPU VA, 16-byte aligned; multiple of 8 MB)
;   s[2:3] = dst_ptr  (64-bit GPU VA, per-workgroup 4-byte sink)
;   s4     = n_vec4   (total 16-byte elements; must be multiple of 524288 = 8 MB)
;   s5     = iters    (repeat count)
;
; System SGPR: s6 = tgid_x; Grid: (1024, 1, 1), Block: (256, 1, 1)
; ============================================================================

.text
.globl bw_slc_bench
.p2align 8
.type bw_slc_bench,@function

bw_slc_bench:
    ; Guard zero iterations or zero size
    s_cmp_eq_u32    s5, 0
    s_cbranch_scc1  .Ldone
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Ldone

    ; Global thread byte offset: v2 = (tgid_x * 256 + tid_x) * 16
    s_lshl_b32      s7, s6, 8
    v_add_nc_u32    v1, s7, v0
    v_lshlrev_b32   v2, 4, v1               ; 32-bit lane offset within 4 MB chunk

    ; 4 MB per half-step (262144 threads * 16 B)
    s_mov_b32       s8, 0x00400000
    ; Count 4 MB chunks (n_vec4 >> 18) -> supports up to 64 GB without 32-bit overflow
    s_lshr_b32      s9, s4, 18              ; total 4 MB chunks
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Ldone

    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0

    s_mov_b32       s10, s5                 ; outer repeat counter

.Louter_loop:
    s_mov_b32       s14, s0                 ; cur_base_lo = src_ptr_lo
    s_mov_b32       s15, s1                 ; cur_base_hi = src_ptr_hi
    s_mov_b32       s11, 0                  ; bytes_done = 0

    ; Prime pipeline: issue first 4 MB slc load into v[8:11]
    global_load_dwordx4 v[8:11], v2, s[14:15] slc
    s_add_u32       s14, s14, s8
    s_addc_u32      s15, s15, 0
    s_add_u32       s11, s11, 1
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Ltail_drain

.Linner_loop:
    ; Issue next 4 MB slc load into v[16:19] while folding v[8:11]
    global_load_dwordx4 v[16:19], v2, s[14:15] slc
    s_add_u32       s14, s14, s8
    s_addc_u32      s15, s15, 0
    s_add_u32       s11, s11, 1

    s_waitcnt       vmcnt(1)                ; wait only for older v[8:11]
    v_xor_b32       v12, v12, v8
    v_xor_b32       v13, v13, v9
    v_xor_b32       v14, v14, v10
    v_xor_b32       v15, v15, v11

    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Ldrain_second

    ; Issue next 4 MB slc load into v[8:11] while folding v[16:19]
    global_load_dwordx4 v[8:11], v2, s[14:15] slc
    s_add_u32       s14, s14, s8
    s_addc_u32      s15, s15, 0
    s_add_u32       s11, s11, 1

    s_waitcnt       vmcnt(1)                ; wait only for older v[16:19]
    v_xor_b32       v12, v12, v16
    v_xor_b32       v13, v13, v17
    v_xor_b32       v14, v14, v18
    v_xor_b32       v15, v15, v19

    s_cmp_lt_u32    s11, s9
    s_cbranch_scc1  .Linner_loop

.Ltail_drain:
    s_waitcnt       vmcnt(0)
    v_xor_b32       v12, v12, v8
    v_xor_b32       v13, v13, v9
    v_xor_b32       v14, v14, v10
    v_xor_b32       v15, v15, v11
    s_branch        .Louter_next

.Ldrain_second:
    s_waitcnt       vmcnt(0)
    v_xor_b32       v12, v12, v16
    v_xor_b32       v13, v13, v17
    v_xor_b32       v14, v14, v18
    v_xor_b32       v15, v15, v19

.Louter_next:
    s_sub_u32       s10, s10, 1
    s_cmp_gt_u32    s10, 0
    s_cbranch_scc1  .Louter_loop

    ; Fold 4 lanes and write per-workgroup sink
    v_xor_b32       v12, v12, v13
    v_xor_b32       v14, v14, v15
    v_xor_b32       v12, v12, v14

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Ldone

    s_lshl_b32      s13, s6, 2
    v_mov_b32       v6, s13
    global_store_dword v6, v12, s[2:3]

.Ldone:
    s_endpgm
