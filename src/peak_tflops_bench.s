; ============================================================================
; peak_tflops_bench.s — Live Silicon Compute Ceiling Calibration for gfx1033
;
; Measures the EXACT physical TFLOPS ceiling of this Steam Deck OLED APU:
;   1. peak_dot2_f32_f16 — 8 independent FP32 accs × 4,096 unrolled v_dot2_f32_f16
;   2. peak_pk_fma_f16   — 8 independent f16vec2 accs × 4,096 unrolled v_pk_fma_f16
;   3. peak_fma_f32      — 8 independent FP32 accs × 4,096 unrolled v_fma_f32
;
; User SGPR ABI (3):
;   s[0:1] = out_ptr (float[grid_x * block_x], 1 store at end to prevent DCE)
;   s2     = outer_iters (each outer iter = 4,096 instructions/thread!)
; System SGPR: s3 = tgid_x
; Launch: vgprs=32, sgprs=16, user_sgprs=3, lds_bytes=0,
;         grid=(64, 1, 1), block=(256, 1, 1)
; ============================================================================

.text

.globl peak_dot2_f32_f16
.p2align 8
.type peak_dot2_f32_f16,@function
peak_dot2_f32_f16:
    v_mov_b32       v1, 0x3C003C00              ; (1.0h, 1.0h)
    v_mov_b32       v2, 0x3800BC00              ; (0.5h, -1.0h)
    .irp r, 4,5,6,7,8,9,10,11
        v_mov_b32   v\r, 0
    .endr
    s_mov_b32       s4, 0
.Lpd2_outer:
    s_mov_b32       s5, 0
.Lpd2_inner:
    ; 64 unrolled v_dot2_f32_f16 per inner iter × 64 inner iters = 4,096 ops/outer!
    .rept 8
        v_dot2_f32_f16 v4,  v1, v2, v4
        v_dot2_f32_f16 v5,  v1, v2, v5
        v_dot2_f32_f16 v6,  v1, v2, v6
        v_dot2_f32_f16 v7,  v1, v2, v7
        v_dot2_f32_f16 v8,  v1, v2, v8
        v_dot2_f32_f16 v9,  v1, v2, v9
        v_dot2_f32_f16 v10, v1, v2, v10
        v_dot2_f32_f16 v11, v1, v2, v11
    .endr
    s_add_u32       s5, s5, 1
    s_cmp_lt_u32    s5, 64
    s_cbranch_scc1  .Lpd2_inner
    s_add_u32       s4, s4, 1
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc1  .Lpd2_outer

    v_add_f32       v4, v4, v5
    v_add_f32       v6, v6, v7
    v_add_f32       v8, v8, v9
    v_add_f32       v10, v10, v11
    v_add_f32       v4, v4, v6
    v_add_f32       v8, v8, v10
    v_add_f32       v4, v4, v8
    s_lshl_b32      s6, s3, 8
    v_add_nc_u32    v3, s6, v0
    v_lshlrev_b32   v3, 2, v3
    global_store_dword v3, v4, s[0:1]
    s_endpgm


.globl peak_pk_fma_f16
.p2align 8
.type peak_pk_fma_f16,@function
peak_pk_fma_f16:
    v_mov_b32       v1, 0x3C003C00
    v_mov_b32       v2, 0x3800BC00
    .irp r, 4,5,6,7,8,9,10,11
        v_mov_b32   v\r, 0
    .endr
    s_mov_b32       s4, 0
.Lppk_outer:
    s_mov_b32       s5, 0
.Lppk_inner:
    .rept 8
        v_pk_fma_f16 v4,  v1, v2, v4
        v_pk_fma_f16 v5,  v1, v2, v5
        v_pk_fma_f16 v6,  v1, v2, v6
        v_pk_fma_f16 v7,  v1, v2, v7
        v_pk_fma_f16 v8,  v1, v2, v8
        v_pk_fma_f16 v9,  v1, v2, v9
        v_pk_fma_f16 v10, v1, v2, v10
        v_pk_fma_f16 v11, v1, v2, v11
    .endr
    s_add_u32       s5, s5, 1
    s_cmp_lt_u32    s5, 64
    s_cbranch_scc1  .Lppk_inner
    s_add_u32       s4, s4, 1
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc1  .Lppk_outer

    v_pk_add_f16    v4, v4, v5
    v_pk_add_f16    v6, v6, v7
    v_pk_add_f16    v8, v8, v9
    v_pk_add_f16    v10, v10, v11
    v_pk_add_f16    v4, v4, v6
    v_pk_add_f16    v8, v8, v10
    v_pk_add_f16    v4, v4, v8
    s_lshl_b32      s6, s3, 8
    v_add_nc_u32    v3, s6, v0
    v_lshlrev_b32   v3, 2, v3
    global_store_dword v3, v4, s[0:1]
    s_endpgm


.globl peak_fma_f32
.p2align 8
.type peak_fma_f32,@function
peak_fma_f32:
    v_mov_b32       v1, 0x3F800000
    v_mov_b32       v2, 0x3F000000
    .irp r, 4,5,6,7,8,9,10,11
        v_mov_b32   v\r, 0
    .endr
    s_mov_b32       s4, 0
.Lpf32_outer:
    s_mov_b32       s5, 0
.Lpf32_inner:
    .rept 8
        v_fma_f32   v4,  v1, v2, v4
        v_fma_f32   v5,  v1, v2, v5
        v_fma_f32   v6,  v1, v2, v6
        v_fma_f32   v7,  v1, v2, v7
        v_fma_f32   v8,  v1, v2, v8
        v_fma_f32   v9,  v1, v2, v9
        v_fma_f32   v10, v1, v2, v10
        v_fma_f32   v11, v1, v2, v11
    .endr
    s_add_u32       s5, s5, 1
    s_cmp_lt_u32    s5, 64
    s_cbranch_scc1  .Lpf32_inner
    s_add_u32       s4, s4, 1
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc1  .Lpf32_outer

    v_add_f32       v4, v4, v5
    v_add_f32       v6, v6, v7
    v_add_f32       v8, v8, v9
    v_add_f32       v10, v10, v11
    v_add_f32       v4, v4, v6
    v_add_f32       v8, v8, v10
    v_add_f32       v4, v4, v8
    s_lshl_b32      s6, s3, 8
    v_add_nc_u32    v3, s6, v0
    v_lshlrev_b32   v3, 2, v3
    global_store_dword v3, v4, s[0:1]
    s_endpgm
