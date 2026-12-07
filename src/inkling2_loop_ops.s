; ============================================================================
; inkling2_loop_ops.s — Final Audited RDNA 2 (gfx1033) Looped-Transformer Ops
;
; All RDNA 2 ISA audit fixes applied:
;   - BitMode XOR offsets (0x041F..0x201F, bit 15 = 0)
;   - Strict VOP2/VOPC operand placement (SGPRs in src0, VGPRs in src1)
;   - saddr addressing (`global_load/store_* v_off, s[base]`)
;   - LDS offset:512 / offset:544 (total LDS required for moe_router_top8 = 576 B)
;   - Explicit [-10.0, +10.0] clamp before exp(-2g) in cross_pass_gate_r64
; ============================================================================

.text

; ============================================================================
; 1. moe_router_top8 (LDS required: 576 bytes -> 1024 B in RSRC2)
; User SGPRs: s[0:1]=logits(FP32[128]), s[2:3]=out_idx(u32[8]), s[4:5]=out_w(FP32[8])
; Grid: (1,1,1), Block: (32,1,1) (Wave32)
; ============================================================================
.globl moe_router_top8
.p2align 8
.type moe_router_top8,@function

moe_router_top8:
    v_lshlrev_b32   v1, 4, v0               ; lane * 16 B (4 FP32s)
    global_load_dwordx4 v[4:7], v1, s[0:1]
    s_waitcnt       vmcnt(0)

    v_max_f32       v8, v4, v5
    v_max_f32       v9, v6, v7
    v_max_f32       v8, v8, v9

    ds_swizzle_b32  v9, v8 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v8, v8, v9
    ds_swizzle_b32  v9, v8 offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v8, v8, v9
    ds_swizzle_b32  v9, v8 offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v8, v8, v9
    ds_swizzle_b32  v9, v8 offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v8, v8, v9
    v_permlanex16_b32 v9, v8, 0, 0
    v_max_f32       v8, v8, v9              ; global_max

    s_mov_b32       s8, 0x3FB8AA3B          ; log2(e)
    v_sub_f32       v4, v4, v8
    v_mul_f32       v4, s8, v4
    v_exp_f32       v4, v4
    v_sub_f32       v5, v5, v8
    v_mul_f32       v5, s8, v5
    v_exp_f32       v5, v5
    v_sub_f32       v6, v6, v8
    v_mul_f32       v6, s8, v6
    v_exp_f32       v6, v6
    v_sub_f32       v7, v7, v8
    v_mul_f32       v7, s8, v7
    v_exp_f32       v7, v7

    v_add_f32       v10, v4, v5
    v_add_f32       v11, v6, v7
    v_add_f32       v10, v10, v11

    ds_swizzle_b32  v11, v10 offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v10, v10, v11
    ds_swizzle_b32  v11, v10 offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v10, v10, v11
    ds_swizzle_b32  v11, v10 offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v10, v10, v11
    ds_swizzle_b32  v11, v10 offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v10, v10, v11
    v_permlanex16_b32 v11, v10, 0, 0
    v_add_f32       v10, v10, v11
    v_rcp_f32       v10, v10

    v_mul_f32       v4, v4, v10
    v_mul_f32       v5, v5, v10
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v10

    ds_write_b128   v1, v[4:7]
    s_waitcnt       lgkmcnt(0)

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz .Lrouter_done

    s_mov_b32       s10, 0                  ; k = 0..7
    v_mov_b32       v20, 0                  ; top8_sum
    s_mov_b32       s11, 0xFF800000         ; -inf

.Ltop8_outer:
    v_mov_b32       v12, s11                ; best_val = -inf
    v_mov_b32       v13, 0                  ; best_idx = 0
    s_mov_b32       s12, 0                  ; i = 0..127

.Ltop8_scan:
    s_lshl_b32      s13, s12, 2
    v_mov_b32       v14, s13
    ds_read_b32     v15, v14
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_f32    vcc_lo, v15, v12
    v_cndmask_b32   v12, v12, v15, vcc_lo
    v_mov_b32       v16, s12
    v_cndmask_b32   v13, v13, v16, vcc_lo
    s_add_u32       s12, s12, 1
    s_cmp_lt_u32    s12, 128
    s_cbranch_scc1  .Ltop8_scan

    v_lshlrev_b32   v14, 2, v13
    v_mov_b32       v15, s11
    ds_write_b32    v14, v15
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s13, s10, 2
    v_mov_b32       v16, s13
    ds_write_b32    v16, v13 offset:512     ; idx[k]
    ds_write_b32    v16, v12 offset:544     ; raw_prob[k]
    s_waitcnt       lgkmcnt(0)

    v_add_f32       v20, v20, v12

    s_add_u32       s10, s10, 1
    s_cmp_lt_u32    s10, 8
    s_cbranch_scc1  .Ltop8_outer

    v_rcp_f32       v20, v20
    s_mov_b32       s14, 0x41000000         ; 8.0f
    v_mul_f32       v20, s14, v20

    s_mov_b32       s10, 0
.Ltop8_store:
    s_lshl_b32      s13, s10, 2
    v_mov_b32       v16, s13
    ds_read_b32     v13, v16 offset:512
    ds_read_b32     v12, v16 offset:544
    s_waitcnt       lgkmcnt(0)

    v_mul_f32       v12, v12, v20
    global_store_dword v16, v13, s[2:3]
    global_store_dword v16, v12, s[4:5]

    s_add_u32       s10, s10, 1
    s_cmp_lt_u32    s10, 8
    s_cbranch_scc1  .Ltop8_store

.Lrouter_done:
    s_endpgm


; ============================================================================
; 2. short_conv4_kv
; User SGPRs: s[0:1]=x, s[2:3]=state(3xD), s[4:5]=w(Dx4), s[6:7]=y, s8=D, s9=res_scale
; System SGPR: s10 = tgid_x; Block: 32
; ============================================================================
.globl short_conv4_kv
.p2align 8
.type short_conv4_kv,@function

short_conv4_kv:
    s_lshl_b32      s11, s10, 5
    v_add_nc_u32    v1, s11, v0
    v_cmp_gt_u32    vcc_lo, s8, v1
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lconv_done

    v_lshlrev_b32   v2, 2, v1               ; c * 4 B
    s_lshl_b32      s13, s8, 2              ; D * 4 B
    v_add_nc_u32    v8, s13, v2             ; (D + c) * 4 B
    v_add_nc_u32    v9, s13, v8             ; (2*D + c) * 4 B
    v_lshlrev_b32   v3, 4, v1               ; c * 16 B

    global_load_dword   v6,  v2, s[0:1]     ; x[c]
    global_load_dword   v10, v2, s[2:3]     ; h0
    global_load_dword   v11, v8, s[2:3]     ; h1
    global_load_dword   v16, v9, s[2:3]     ; h2
    global_load_dwordx4 v[20:23], v3, s[4:5]
    s_waitcnt       vmcnt(0)

    v_mul_f32       v24, v20, v10
    v_fma_f32       v24, v21, v11, v24
    v_fma_f32       v24, v22, v16, v24
    v_fma_f32       v24, v23, v6,  v24
    v_fma_f32       v24, v24, s9,  v6

    global_store_dword v2, v24, s[6:7]
    global_store_dword v2, v11, s[2:3]
    global_store_dword v8, v16, s[2:3]
    global_store_dword v9, v6,  s[2:3]

.Lconv_done:
    s_endpgm


; ============================================================================
; 3. cross_pass_gate_r64
; User SGPRs: s[0:1]=x, s[2:3]=gate, s[4:5]=msg, s[6:7]=y, s8=D
; System SGPR: s9 = tgid_x; Block: 32
; ============================================================================
.globl cross_pass_gate_r64
.p2align 8
.type cross_pass_gate_r64,@function

cross_pass_gate_r64:
    s_lshl_b32      s10, s9, 5
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s8, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lgate_done

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v6, v2, s[0:1]        ; x[i]
    global_load_dword v7, v2, s[2:3]        ; g
    global_load_dword v8, v2, s[4:5]        ; msg[i]
    s_waitcnt       vmcnt(0)

    ; Clamp g to [-10.0, +10.0] before exp(-2g)
    s_mov_b32       s13, 0x41200000         ; +10.0f
    s_mov_b32       s14, 0xC1200000         ; -10.0f
    v_min_f32       v7, s13, v7
    v_max_f32       v7, s14, v7

    s_mov_b32       s12, 0xC038AA3B         ; -2 * log2(e)
    v_mul_f32       v9, s12, v7
    v_exp_f32       v9, v9                  ; e = exp(-2g)
    v_sub_f32       v10, 1.0, v9
    v_add_f32       v11, 1.0, v9
    v_rcp_f32       v11, v11
    v_mul_f32       v10, v10, v11           ; tanh(g)

    v_fma_f32       v6, v10, v8, v6
    global_store_dword v2, v6, s[6:7]

.Lgate_done:
    s_endpgm
