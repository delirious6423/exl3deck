; ============================================================================
; inkling2_decode_ops.s — RDNA 2 (gfx1033, Wave32) M=1 Decode Primitives
;
; Target: Steam Deck OLED (-triple=amdgcn-amd-amdhsa -mcpu=gfx1033)
;
; Kernels included (all 256-byte aligned for PM4 COMPUTE_PGM_LO):
;   1. rmsnorm_f32_to_f16        — RMSNorm FP32[D] * w(FP32[D]) -> FP16[D]
;   2. rmsnorm_heads_f32         — Per-head RMSNorm FP32[H, D] -> FP32[H, D]
;   3. cast_f32_to_f16           — FP32[N] -> FP16[N]
;   4. residual_add_f32          — dst[i] = a[i] + scale * b[i] (FP32)
;   5. moe_weighted_accum_f32    — acc[i] (+)= router_w[slot] * expert_out[i]
;   6. kv_cache_append_fp8       — Quantize K/V FP32[H, 128] -> OCP FP8 E4M3FN
;                                  + per-token (k_scale, v_scale) at seq_pos
;   7. rope_apply_f32            — In-place NeoX half-split RoPE on FP32[H, D]
;   8. embed_lookup_f16_to_f32   — FP16[V, D] row lookup -> FP32[D]
;   9. embed_lookup_bf16_to_f32  — BF16[V, D] row lookup -> FP32[D]
;  10. exl3_hadamard128_scale_f32— In-register 128-pt WHT + FP16 suh/svh scale
;  11. exl3_trellis_gemv         — Real EXL3 [K_tiles, N_tiles, 16*K] K=2/3/4
;                                  tiled GEMV with exact MCG codebook (0 LDS)
;  12. exl3_k4_embed_lookup      — Real EXL3 K=4 embed row lookup -> FP32[D]
;  13. bf16_gemv_f32             — BF16[N, K] @ FP32[K] + optional FP32 bias
;  14. rmsnorm_bf16w_to_f16      — RMSNorm FP32[D] * w(BF16[D]) -> FP16[D]
;  15. swiglu_softcap_f32        — Softcapped SwiGLU (gate_cap, up_cap) -> FP32
;  16. logit_softcap_f32         — In-place cap * tanh(x / cap) on FP32[N]
; ============================================================================

.text
.equ PRIO_COMPUTE, 1

; ----------------------------------------------------------------------------
; Macro: WAVE32_REDUCE_ADD (reduces FP32 in \val across all 32 lanes)
; Clobbers \tmp. Result is uniform across all 32 lanes.
; ----------------------------------------------------------------------------
.macro WAVE32_REDUCE_ADD val, tmp
    v_add_f32_dpp   \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32       \val, \val, \tmp
.endm

; ----------------------------------------------------------------------------
; Macro: WAVE32_REDUCE_MAX (reduces FP32 max in \val across all 32 lanes)
; Clobbers \tmp. Result is uniform across all 32 lanes.
; ----------------------------------------------------------------------------
.macro WAVE32_REDUCE_MAX val, tmp
    v_max_f32_dpp   \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_max_f32       \val, \val, \tmp
.endm

; ----------------------------------------------------------------------------
; Macro: ENCODE_FP8_E4M3 (FP32 \src -> OCP FP8 E4M3FN byte in low 8 bits \dst)
; Clamps to [-448.0, +448.0]; handles normal, subnormal, and zero; never NaN.
; Clobbers \t1, \t2, \t3.
; ----------------------------------------------------------------------------
.macro ENCODE_FP8_E4M3 dst, src, t1, t2, t3
    ; Clamp src to [-448.0, +448.0]
    v_min_f32       \t1, 0x43E00000, \src       ; +448.0f
    v_max_f32       \t1, 0xC3E00000, \t1        ; -448.0f

    ; Extract sign bit -> bit 7 of byte
    v_and_b32       \t2, 0x80000000, \t1
    v_lshrrev_b32   \t2, 24, \t2                ; sign << 7

    ; Magnitude ax = |clamped| (bit pattern in \t1)
    v_and_b32       \t1, 0x7FFFFFFF, \t1

    ; Normal path (ax >= 2^-6 = 0x3C800000):
    ;   rounded = ax_bits + 0x80000 (half-ULP of mant bit 20)
    ;   norm_u8 = (rounded >> 20) - 960
    v_add_nc_u32    \dst, 0x00080000, \t1
    v_lshrrev_b32   \dst, 20, \dst
    v_sub_nc_u32    \dst, \dst, 960

    ; Subnormal / zero path (ax < 2^-6):
    ;   sub_u8 = uint32(rint(ax * 512.0f)) in [0..8]
    v_mul_f32       \t3, 0x44000000, \t1        ; ax * 512.0f
    v_rndne_f32     \t3, \t3
    v_cvt_u32_f32   \t3, \t3

    ; Select subnormal when ax_bits < 0x3C800000
    v_cmp_gt_u32    vcc_lo, 0x3C800000, \t1
    v_cndmask_b32   \dst, \dst, \t3, vcc_lo

    ; Attach sign bit
    v_or_b32        \dst, \dst, \t2
.endm


; ============================================================================
; 1. rmsnorm_f32_to_f16
;    y_f16[i] = fp16(x[i] * rsqrt(mean(x^2) + eps) * w[i])
;
; User SGPRs (8):
;   s[0:1] = x_ptr    (FP32[D])
;   s[2:3] = w_ptr    (FP32[D])
;   s[4:5] = y_ptr    (FP16[D])
;   s6     = D        (vector length)
;   s7     = eps_bits (FP32 bits, e.g. 0x358637BD for 1e-6f)
; System SGPR: s8 = tgid_x (unused)
; Grid: (1, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl rmsnorm_f32_to_f16
.p2align 8
.type rmsnorm_f32_to_f16,@function

rmsnorm_f32_to_f16:
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lrms16_exit

    ; Pass 1: accumulate sum(x[i]^2) across strided Wave32 loop
    v_mov_b32       v4, 0                       ; sum_sq = 0.0f
    s_mov_b32       s10, 0                      ; base = 0

.Lrms16_sq_loop:
    v_add_nc_u32    v1, s10, v0                 ; idx = base + lane
    v_cmp_gt_u32    vcc_lo, s6, v1              ; idx < D
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrms16_sq_next

    v_lshlrev_b32   v2, 2, v1                   ; idx * 4 B
    global_load_dword v5, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v5, v5, v4

.Lrms16_sq_next:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrms16_sq_loop

    ; Wave32 reduction -> total sum_sq in v4
    WAVE32_REDUCE_ADD v4, v6

    ; inv_rms = rsqrt(sum_sq / float(D) + eps)
    v_cvt_f32_u32   v6, s6
    v_rcp_f32       v6, v6
    v_fma_f32       v4, v4, v6, s7              ; mean_sq + eps
    v_rsq_f32       v4, v4                      ; inv_rms

    ; Pass 2: normalize, scale by w[i], convert to FP16, store y_f16[i]
    s_mov_b32       s10, 0

.Lrms16_out_loop:
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrms16_out_next

    v_lshlrev_b32   v2, 2, v1                   ; idx * 4 B
    global_load_dword v5, v2, s[0:1]            ; x[idx]
    global_load_dword v6, v2, s[2:3]            ; w[idx]
    s_waitcnt       vmcnt(0)

    v_mul_f32       v5, v5, v4                  ; x * inv_rms
    v_mul_f32       v5, v5, v6                  ; * w
    v_cvt_f16_f32   v5, v5

    v_lshlrev_b32   v3, 1, v1                   ; idx * 2 B
    global_store_short v3, v5, s[4:5]

.Lrms16_out_next:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrms16_out_loop

.Lrms16_exit:
    s_endpgm


; ============================================================================
; 2. rmsnorm_heads_f32
;    Per-head (or full-vector when num_heads=1) RMSNorm FP32 -> FP32.
;    y[h, i] = x[h, i] * rsqrt(mean(x[h]^2) + eps) * w[i]
;    Safe for in-place (y_ptr == x_ptr).
;
; User SGPRs (9):
;   s[0:1] = x_ptr     (FP32[num_heads, head_dim])
;   s[2:3] = w_ptr     (FP32[head_dim])
;   s[4:5] = y_ptr     (FP32[num_heads, head_dim])
;   s6     = head_dim  (e.g. 128 or 2304)
;   s7     = eps_bits  (FP32 bits)
;   s8     = num_heads (bounds check)
; System SGPR: s9 = tgid_x (head index 0..num_heads-1)
; Grid: (num_heads, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl rmsnorm_heads_f32
.p2align 8
.type rmsnorm_heads_f32,@function

rmsnorm_heads_f32:
    s_cmp_lt_u32    s9, s8
    s_cbranch_scc0  .Lrmsh_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lrmsh_exit

    ; Advance x_ptr and y_ptr by head_idx * head_dim * 4 B
    s_mul_i32       s10, s9, s6
    s_lshl_b32      s10, s10, 2
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s10
    s_addc_u32      s5, s5, 0

    ; Pass 1: sum(x[h, i]^2)
    v_mov_b32       v4, 0
    s_mov_b32       s11, 0

.Lrmsh_sq_loop:
    v_add_nc_u32    v1, s11, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lrmsh_sq_next

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v5, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v5, v5, v4

.Lrmsh_sq_next:
    s_or_b32        exec_lo, exec_lo, s12
    s_add_u32       s11, s11, 32
    s_cmp_lt_u32    s11, s6
    s_cbranch_scc1  .Lrmsh_sq_loop

    WAVE32_REDUCE_ADD v4, v6

    v_cvt_f32_u32   v6, s6
    v_rcp_f32       v6, v6
    v_fma_f32       v4, v4, v6, s7
    v_rsq_f32       v4, v4                      ; inv_rms

    ; Pass 2: y[h, i] = x[h, i] * inv_rms * w[i]
    s_mov_b32       s11, 0

.Lrmsh_out_loop:
    v_add_nc_u32    v1, s11, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lrmsh_out_next

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v5, v2, s[0:1]
    global_load_dword v6, v2, s[2:3]
    s_waitcnt       vmcnt(0)

    v_mul_f32       v5, v5, v4
    v_mul_f32       v5, v5, v6
    global_store_dword v2, v5, s[4:5]

.Lrmsh_out_next:
    s_or_b32        exec_lo, exec_lo, s12
    s_add_u32       s11, s11, 32
    s_cmp_lt_u32    s11, s6
    s_cbranch_scc1  .Lrmsh_out_loop

.Lrmsh_exit:
    s_endpgm


; ============================================================================
; 3. cast_f32_to_f16
;    dst_f16[i] = fp16(src_f32[i])
;
; User SGPRs (5):
;   s[0:1] = src_ptr (FP32[N])
;   s[2:3] = dst_ptr (FP16[N])
;   s4     = N
; System SGPR: s5 = tgid_x
; Grid: ((N + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl cast_f32_to_f16
.p2align 8
.type cast_f32_to_f16,@function

cast_f32_to_f16:
    s_lshl_b32      s6, s5, 5
    v_add_nc_u32    v1, s6, v0
    v_cmp_gt_u32    vcc_lo, s4, v1
    s_and_saveexec_b32 s7, vcc_lo
    s_cbranch_execz .Lcast_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_cvt_f16_f32   v4, v4
    v_lshlrev_b32   v3, 1, v1
    global_store_short v3, v4, s[2:3]

.Lcast_exit:
    s_endpgm


; ============================================================================
; 4. residual_add_f32
;    dst[i] = a[i] + scale * b[i]  (safe if dst == a or dst == b)
;
; User SGPRs (8):
;   s[0:1] = a_ptr      (FP32[N])
;   s[2:3] = b_ptr      (FP32[N])
;   s[4:5] = dst_ptr    (FP32[N])
;   s6     = N
;   s7     = scale_bits (FP32 bits, e.g. 0x3F800000 for 1.0f)
; System SGPR: s8 = tgid_x
; Grid: ((N + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl residual_add_f32
.p2align 8
.type residual_add_f32,@function

residual_add_f32:
    s_lshl_b32      s9, s8, 5
    v_add_nc_u32    v1, s9, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz .Lresadd_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[0:1]            ; a[i]
    global_load_dword v5, v2, s[2:3]            ; b[i]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, s7, v5, v4              ; a[i] + scale * b[i]
    global_store_dword v2, v4, s[4:5]

.Lresadd_exit:
    s_endpgm


; ============================================================================
; 5. moe_weighted_accum_f32
;    Accumulates a routed MoE expert output into acc[D] using router_w[slot]:
;      if (zero_init != 0): acc[i] = router_w[slot] * expert_out[i]
;      else:                acc[i] = acc[i] + router_w[slot] * expert_out[i]
;
; User SGPRs (9):
;   s[0:1] = acc_ptr        (FP32[D], read-modify-write)
;   s[2:3] = expert_out_ptr (FP32[D])
;   s[4:5] = router_w_ptr   (FP32[8])
;   s6     = D
;   s7     = slot_idx       (0..7)
;   s8     = zero_init      (1 = overwrite, 0 = accumulate)
; System SGPR: s9 = tgid_x
; Grid: ((D + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl moe_weighted_accum_f32
.p2align 8
.type moe_weighted_accum_f32,@function

moe_weighted_accum_f32:
    s_lshl_b32      s10, s9, 5
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lmoeacc_exit

    ; Load scalar routing weight router_w[slot_idx] via SMEM
    s_lshl_b32      s12, s7, 2
    s_load_dword    s13, s[4:5], s12

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v5, v2, s[2:3]            ; expert_out[i]

    s_cmp_eq_u32    s8, 0
    s_cbranch_scc0  .Lmoeacc_overwrite

    global_load_dword v4, v2, s[0:1]            ; acc[i]
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_fma_f32       v4, s13, v5, v4
    global_store_dword v2, v4, s[0:1]
    s_endpgm

.Lmoeacc_overwrite:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_mul_f32       v4, s13, v5
    global_store_dword v2, v4, s[0:1]

.Lmoeacc_exit:
    s_endpgm


; ============================================================================
; 6. kv_cache_append_fp8
;    Quantizes K_new[num_kv_heads, 128] and V_new[num_kv_heads, 128] (FP32)
;    to OCP FP8 E4M3FN and writes at position seq_pos in:
;      k_cache[num_kv_heads, max_seq, 128]  (uint8_t)
;      v_cache[num_kv_heads, max_seq, 128]  (uint8_t)
;      kv_scale[num_kv_heads, max_seq, 2]   (FP32: [0]=k_scale, [1]=v_scale)
;
; User SGPRs (13):
;   s[0:1]  = k_in_ptr     (FP32[num_kv_heads, 128])
;   s[2:3]  = v_in_ptr     (FP32[num_kv_heads, 128])
;   s[4:5]  = k_cache_ptr  (uint8_t[num_kv_heads, max_seq, 128])
;   s[6:7]  = v_cache_ptr  (uint8_t[num_kv_heads, max_seq, 128])
;   s[8:9]  = kv_scale_ptr (FP32[num_kv_heads, max_seq, 2])
;   s10     = seq_pos      (0..max_seq-1)
;   s11     = max_seq
;   s12     = num_kv_heads (e.g. 8)
; System SGPR: s13 = tgid_x (kv_head 0..num_kv_heads-1)
; Grid: (num_kv_heads, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl kv_cache_append_fp8
.p2align 8
.type kv_cache_append_fp8,@function

kv_cache_append_fp8:
    s_cmp_lt_u32    s13, s12
    s_cbranch_scc0  .Lkvapp_exit
    s_cmp_lt_u32    s10, s11
    s_cbranch_scc0  .Lkvapp_exit

    ; Input head offset = kv_head * 128 * 4 B = kv_head * 512 B
    s_lshl_b32      s14, s13, 9
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, 0

    ; Load 4 K floats and 4 V floats per lane (32 * 4 = 128)
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B
    global_load_dwordx4 v[4:7], v1, s[0:1]      ; K[lane*4..+3]
    global_load_dwordx4 v[8:11], v1, s[2:3]     ; V[lane*4..+3]
    s_waitcnt       vmcnt(0)

    ; --- Compute K amax and k_scale = max(amax / 448.0f, 1e-12f) ---
    v_and_b32       v12, 0x7FFFFFFF, v4
    v_and_b32       v13, 0x7FFFFFFF, v5
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v6
    v_max_f32       v12, v12, v13
    v_and_b32       v13, 0x7FFFFFFF, v7
    v_max_f32       v12, v12, v13
    WAVE32_REDUCE_MAX v12, v13                  ; v12 = k_amax

    s_mov_b32       s15, 0x3B124925             ; 1.0f / 448.0f = 0.0022321429f
    s_mov_b32       s16, 0x2B8CBCCC             ; 1e-12f floor
    v_mul_f32       v12, s15, v12               ; k_amax / 448.0f
    v_max_f32       v12, s16, v12               ; v12 = k_scale
    v_rcp_f32       v14, v12                    ; v14 = inv_k_scale

    ; --- Compute V amax and v_scale = max(amax / 448.0f, 1e-12f) ---
    v_and_b32       v13, 0x7FFFFFFF, v8
    v_and_b32       v15, 0x7FFFFFFF, v9
    v_max_f32       v13, v13, v15
    v_and_b32       v15, 0x7FFFFFFF, v10
    v_max_f32       v13, v13, v15
    v_and_b32       v15, 0x7FFFFFFF, v11
    v_max_f32       v13, v13, v15
    WAVE32_REDUCE_MAX v13, v15                  ; v13 = v_amax

    v_mul_f32       v13, s15, v13
    v_max_f32       v13, s16, v13               ; v13 = v_scale
    v_rcp_f32       v15, v13                    ; v15 = inv_v_scale

    ; --- Quantize 4 K floats -> packed uint32 in v16 ---
    v_mul_f32       v4, v4, v14
    v_mul_f32       v5, v5, v14
    v_mul_f32       v6, v6, v14
    v_mul_f32       v7, v7, v14

    ENCODE_FP8_E4M3 v16, v4, v20, v21, v22
    ENCODE_FP8_E4M3 v17, v5, v20, v21, v22
    v_lshlrev_b32   v17, 8, v17
    v_or_b32        v16, v16, v17
    ENCODE_FP8_E4M3 v17, v6, v20, v21, v22
    v_lshlrev_b32   v17, 16, v17
    v_or_b32        v16, v16, v17
    ENCODE_FP8_E4M3 v17, v7, v20, v21, v22
    v_lshlrev_b32   v17, 24, v17
    v_or_b32        v16, v16, v17

    ; --- Quantize 4 V floats -> packed uint32 in v18 ---
    v_mul_f32       v8,  v8,  v15
    v_mul_f32       v9,  v9,  v15
    v_mul_f32       v10, v10, v15
    v_mul_f32       v11, v11, v15

    ENCODE_FP8_E4M3 v18, v8, v20, v21, v22
    ENCODE_FP8_E4M3 v19, v9, v20, v21, v22
    v_lshlrev_b32   v19, 8, v19
    v_or_b32        v18, v18, v19
    ENCODE_FP8_E4M3 v19, v10, v20, v21, v22
    v_lshlrev_b32   v19, 16, v19
    v_or_b32        v18, v18, v19
    ENCODE_FP8_E4M3 v19, v11, v20, v21, v22
    v_lshlrev_b32   v19, 24, v19
    v_or_b32        v18, v18, v19

    ; --- Store 4 K bytes and 4 V bytes at (kv_head * max_seq + seq_pos) * 128 + lane * 4 ---
    s_mul_i32       s17, s13, s11               ; kv_head * max_seq
    s_add_u32       s17, s17, s10               ; token_slot = kv_head * max_seq + seq_pos
    s_lshl_b32      s18, s17, 7                 ; token_slot * 128 B
    s_add_u32       s4, s4, s18
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s18
    s_addc_u32      s7, s7, 0

    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B
    global_store_dword v2, v16, s[4:5]
    global_store_dword v2, v18, s[6:7]

    ; --- Lane 0 stores (k_scale, v_scale) at kv_scale[token_slot * 8 B] ---
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    s_cbranch_execz .Lkvapp_exit

    s_lshl_b32      s18, s17, 3                 ; token_slot * 8 B
    s_add_u32       s8, s8, s18
    s_addc_u32      s9, s9, 0
    v_mov_b32       v2, 0
    global_store_dwordx2 v2, v[12:13], s[8:9]

.Lkvapp_exit:
    s_endpgm


; ============================================================================
; 7. rope_apply_f32
;    In-place NeoX half-split RoPE on FP32[num_heads, head_dim]:
;      for i in 0 .. rotary_dim/2 - 1:
;        theta = seq_pos * inv_freq[i]
;        x[h, i]            = x0 * cos(theta) - x1 * sin(theta)
;        x[h, i + half_rot] = x1 * cos(theta) + x0 * sin(theta)
;
; User SGPRs (8):
;   s[0:1] = x_ptr        (FP32[num_heads, head_dim], in-place)
;   s[2:3] = inv_freq_ptr (FP32[rotary_dim / 2])
;   s4     = head_dim     (e.g. 128)
;   s5     = rotary_dim   (even, <= head_dim, e.g. 128 or 64)
;   s6     = seq_pos      (uint32)
;   s7     = num_heads    (bounds check)
; System SGPR: s8 = tgid_x (head index)
; Grid: (num_heads, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl rope_apply_f32
.p2align 8
.type rope_apply_f32,@function

rope_apply_f32:
    s_cmp_lt_u32    s8, s7
    s_cbranch_scc0  .Lrope_exit
    s_lshr_b32      s9, s5, 1                   ; half_rot = rotary_dim / 2
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lrope_exit

    ; Advance x_ptr to head s8: offset = s8 * head_dim * 4 B
    s_mul_i32       s10, s8, s4
    s_lshl_b32      s10, s10, 2
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, 0

    ; half_rot_bytes = half_rot * 4
    s_lshl_b32      s11, s9, 2

    ; pos_over_2pi = float(seq_pos) * (1 / (2*pi))
    v_cvt_f32_u32   v10, s6
    s_mov_b32       s12, 0x3E22F983             ; 1.0f / (2*pi) = 0.15915494f
    v_mul_f32       v10, s12, v10               ; seq_pos / (2*pi)

    s_mov_b32       s13, 0                      ; base = 0

.Lrope_loop:
    v_add_nc_u32    v1, s13, v0                 ; i = base + lane
    v_cmp_gt_u32    vcc_lo, s9, v1              ; i < half_rot
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz .Lrope_next

    v_lshlrev_b32   v2, 2, v1                   ; i * 4 B
    v_add_nc_u32    v3, s11, v2                 ; (i + half_rot) * 4 B

    global_load_dword v4, v2, s[0:1]            ; x0 = x[h, i]
    global_load_dword v5, v3, s[0:1]            ; x1 = x[h, i + half_rot]
    global_load_dword v6, v2, s[2:3]            ; inv_freq[i]
    s_waitcnt       vmcnt(0)

    ; turns = fract(inv_freq[i] * seq_pos / (2*pi)) in [0, 1)
    v_mul_f32       v6, v6, v10
    v_fract_f32     v6, v6
    v_cos_f32       v7, v6                      ; cos(theta)
    v_sin_f32       v8, v6                      ; sin(theta)

    ; new_x0 = x0 * cos - x1 * sin
    ; new_x1 = x1 * cos + x0 * sin
    v_mul_f32       v9, v4, v7
    v_fma_f32       v9, -v5, v8, v9             ; new_x0
    v_mul_f32       v11, v5, v7
    v_fma_f32       v11, v4, v8, v11            ; new_x1

    global_store_dword v2, v9, s[0:1]
    global_store_dword v3, v11, s[0:1]

.Lrope_next:
    s_or_b32        exec_lo, exec_lo, s14
    s_add_u32       s13, s13, 32
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc1  .Lrope_loop

.Lrope_exit:
    s_endpgm


; ============================================================================
; 8. embed_lookup_f16_to_f32
;    out_f32[i] = float(embed_f16[token_id, i])
;
; User SGPRs (6):
;   s[0:1] = embed_ptr (FP16[vocab_size, D])
;   s[2:3] = out_ptr   (FP32[D])
;   s4     = D
;   s5     = token_id
; System SGPR: s6 = tgid_x
; Grid: ((D + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl embed_lookup_f16_to_f32
.p2align 8
.type embed_lookup_f16_to_f32,@function

embed_lookup_f16_to_f32:
    s_lshl_b32      s7, s6, 5
    v_add_nc_u32    v1, s7, v0
    v_cmp_gt_u32    vcc_lo, s4, v1
    s_and_saveexec_b32 s8, vcc_lo
    s_cbranch_execz .Lembf16_exit

    ; 64-bit byte offset = uint64(token_id) * uint64(D) * 2
    s_mul_i32       s10, s5, s4                 ; low32(token_id * D)
    s_mul_hi_u32    s11, s5, s4                 ; hi32(token_id * D)
    s_lshl_b64      s[10:11], s[10:11], 1       ; * 2 bytes
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, s11

    v_lshlrev_b32   v2, 1, v1                   ; i * 2 B
    global_load_ushort v4, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_cvt_f32_f16   v4, v4

    v_lshlrev_b32   v3, 2, v1                   ; i * 4 B
    global_store_dword v3, v4, s[2:3]

.Lembf16_exit:
    s_endpgm


; ============================================================================
; 9. embed_lookup_bf16_to_f32
;    out_f32[i] = float(embed_bf16[token_id, i])
;
; User SGPRs (6):
;   s[0:1] = embed_ptr (BF16[vocab_size, D])
;   s[2:3] = out_ptr   (FP32[D])
;   s4     = D
;   s5     = token_id
; System SGPR: s6 = tgid_x
; Grid: ((D + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl embed_lookup_bf16_to_f32
.p2align 8
.type embed_lookup_bf16_to_f32,@function

embed_lookup_bf16_to_f32:
    s_lshl_b32      s7, s6, 5
    v_add_nc_u32    v1, s7, v0
    v_cmp_gt_u32    vcc_lo, s4, v1
    s_and_saveexec_b32 s8, vcc_lo
    s_cbranch_execz .Lembbf16_exit

    ; 64-bit byte offset = uint64(token_id) * uint64(D) * 2
    s_mul_i32       s10, s5, s4
    s_mul_hi_u32    s11, s5, s4
    s_lshl_b64      s[10:11], s[10:11], 1
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, s11

    v_lshlrev_b32   v2, 1, v1                   ; i * 2 B
    global_load_ushort v4, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v4, 16, v4                  ; BF16 -> FP32

    v_lshlrev_b32   v3, 2, v1                   ; i * 4 B
    global_store_dword v3, v4, s[2:3]

.Lembbf16_exit:
    s_endpgm


; ----------------------------------------------------------------------------
; Macros for real-checkpoint EXL3 (128-pt WHT + exact official exl3_dq.cuh)
; ----------------------------------------------------------------------------
; Sign-bit XOR WHT butterfly (inspired by ExLlamaV3 shuffle_had_h2x32):
;   bit == 0 -> val + tmp; bit == 1 -> (-val) + tmp = tmp - val (0 vcc, 2.5x fewer ops!)
.macro WHT_SWZ_STAGE val, tmp, lane, bit_idx, swz_imm, t_a, t_b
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

.macro WHT_HALF_STAGE val, tmp, lane, s_p0, s_p1, t_a, t_b
    v_permlanex16_b32 \tmp, \val, \s_p0, \s_p1
    v_lshlrev_b32   \t_a, 27, \lane
    v_and_b32       \t_a, 0x80000000, \t_a
    v_xor_b32       \val, \val, \t_a
    v_add_f32       \val, \val, \tmp
.endm

; Official ExLlamaV3 exl3_dq.cuh 2-dword backward-wrap address setup (K=2,3,4):
;   Outputs: v_i0 = i0*4 (byte off of a/HI), v_i2 = i2*4 (byte off of b/LO), v_s2 = s2 (0..24)
.macro EXL3_DQ_OFFSETS v_i0, v_i2, v_s2, v_tmp, s_kbits, s_dwords
    v_add_nc_u32    \v_tmp, 1, v0
    v_mul_lo_u32    \v_tmp, \v_tmp, \s_dwords   ; b2_sub = (lane + 1) * 8 * k_bits
    v_sub_nc_u32    \v_s2, 0, \v_tmp
    v_and_b32       \v_s2, 31, \v_s2            ; s2 = (-b2_sub) & 31
    v_sub_nc_u32    \v_i2, \v_tmp, 1
    v_lshrrev_b32   \v_i2, 5, \v_i2             ; i2 in [0..s_dwords-1]
    v_lshlrev_b32   \v_i0, 3, v0
    v_add_nc_u32    \v_i0, 1, \v_i0
    v_mul_lo_u32    \v_i0, \v_i0, \s_kbits      ; (lane * 8 + 1) * k_bits
    v_lshlrev_b32   \v_tmp, 5, \s_dwords
    v_sub_nc_u32    \v_tmp, \v_tmp, 16
    v_add_nc_u32    \v_i0, \v_i0, \v_tmp
    v_lshrrev_b32   \v_i0, 5, \v_i0
    v_cmp_le_u32    vcc_lo, \s_dwords, \v_i0
    v_sub_nc_u32    \v_tmp, \v_i0, \s_dwords
    v_cndmask_b32   \v_i0, \v_i0, \v_tmp, vcc_lo
    v_lshlrev_b32   \v_i0, 2, \v_i0             ; i0 * 4 B (HI dword a)
    v_lshlrev_b32   \v_i2, 2, \v_i2             ; i2 * 4 B (LO dword b)
.endm

.macro DECODE_EXL3_MCG dst, cw, s_mult, s_mask, s_xor, t1
    v_mul_lo_u32    \t1, \cw, \s_mult           ; cw * 0xCBAC1FED
    v_and_b32       \t1, \s_mask, \t1           ; & 0x8FFF8FFF
    v_xor_b32       \t1, \s_xor, \t1            ; ^ 0x3B603B60
    v_cvt_f32_f16   \dst, \t1                   ; f16(lo)
    v_lshrrev_b32   \t1, 16, \t1
    v_cvt_f32_f16   \t1, \t1                    ; f16(hi)
    v_add_f32       \dst, \dst, \t1             ; lo + hi
.endm


; ============================================================================
; 10. exl3_hadamard128_scale_f32
;     In-register 128-point orthonormal Walsh-Hadamard Transform + FP16 scale
;     (ZERO LDS, 1 Wave32 = 128 elements, 4 elements/lane at lane+{0,32,64,96}):
;       pre_scale != 0 (input suh):  y = H128(x * scale_f16)
;       pre_scale == 0 (output svh): y = H128(x) * scale_f16
;     Safe for in-place (y_ptr == x_ptr).
;
; User SGPRs (8):
;   s[0:1] = x_ptr      (FP32[D])
;   s[2:3] = scale_ptr  (FP16[D], suh or svh)
;   s[4:5] = y_ptr      (FP32[D])
;   s6     = D          (multiple of 128)
;   s7     = pre_scale  (1 = multiply before H128, 0 = multiply after H128)
; System SGPR: s8 = tgid_x (128-element block index, 0..D/128-1)
; Grid: (D / 128, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_hadamard128_scale_f32
.p2align 8
.type exl3_hadamard128_scale_f32,@function

exl3_hadamard128_scale_f32:
.Lwht128_body:
    s_lshr_b32      s9, s6, 7                   ; num_blocks = D / 128
    s_cmp_lt_u32    s8, s9
    s_cbranch_scc0  .Lwht128_exit

    ; Block base offsets: x/y = block * 128 * 4 B = block * 512 B; scale = block * 256 B
    s_lshl_b32      s10, s8, 9
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s10
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s11, s8, 8
    s_add_u32       s2, s2, s11
    s_addc_u32      s3, s3, 0

    ; Offsets for lane, lane+32, lane+64, lane+96
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (FP32)
    v_add_nc_u32    v2, 128, v1                 ; (lane+32) * 4 B
    v_add_nc_u32    v3, 256, v1                 ; (lane+64) * 4 B
    v_add_nc_u32    v12, 384, v1                ; (lane+96) * 4 B

    global_load_dword v4, v1,  s[0:1]
    global_load_dword v5, v2,  s[0:1]
    global_load_dword v6, v3,  s[0:1]
    global_load_dword v7, v12, s[0:1]

    v_lshlrev_b32   v13, 1, v0                  ; lane * 2 B (FP16)
    v_add_nc_u32    v14, 64,  v13               ; (lane+32) * 2 B
    v_add_nc_u32    v15, 128, v13               ; (lane+64) * 2 B
    v_add_nc_u32    v16, 192, v13               ; (lane+96) * 2 B

    global_load_ushort v8,  v13, s[2:3]
    global_load_ushort v9,  v14, s[2:3]
    global_load_ushort v10, v15, s[2:3]
    global_load_ushort v11, v16, s[2:3]
    s_waitcnt       vmcnt(0)

    v_cvt_f32_f16   v8,  v8
    v_cvt_f32_f16   v9,  v9
    v_cvt_f32_f16   v10, v10
    v_cvt_f32_f16   v11, v11

    ; If pre_scale != 0, multiply by scale_f16 BEFORE H128
    s_cmp_eq_u32    s7, 0
    s_cbranch_scc1  .Lwht128_transform
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwht128_transform:
    s_mov_b32       s12, 0x76543210
    s_mov_b32       s13, 0xFEDCBA98

    ; Stages 1, 2, 4, 8, 16 on each of v4, v5, v6, v7
    WHT_SWZ_STAGE   v4, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v4, v17, v0, s12, s13, v18, v19

    WHT_SWZ_STAGE   v5, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v5, v17, v0, s12, s13, v18, v19

    WHT_SWZ_STAGE   v6, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v6, v17, v0, s12, s13, v18, v19

    WHT_SWZ_STAGE   v7, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v7, v17, v0, s12, s13, v18, v19

    ; Stage 32: (v4 <-> v5) and (v6 <-> v7)
    v_add_f32       v18, v4, v5
    v_sub_f32       v19, v4, v5
    v_mov_b32       v4,  v18
    v_mov_b32       v5,  v19
    v_add_f32       v18, v6, v7
    v_sub_f32       v19, v6, v7
    v_mov_b32       v6,  v18
    v_mov_b32       v7,  v19

    ; Stage 64: (v4 <-> v6) and (v5 <-> v7)
    v_add_f32       v18, v4, v6
    v_sub_f32       v19, v4, v6
    v_mov_b32       v4,  v18
    v_mov_b32       v6,  v19
    v_add_f32       v18, v5, v7
    v_sub_f32       v19, v5, v7
    v_mov_b32       v5,  v18
    v_mov_b32       v7,  v19

    ; Normalize by 1/sqrt(128) = 0.0883883476f (0x3DB504F3)
    s_mov_b32       s14, 0x3DB504F3
    v_mul_f32       v4, s14, v4
    v_mul_f32       v5, s14, v5
    v_mul_f32       v6, s14, v6
    v_mul_f32       v7, s14, v7

    ; If pre_scale == 0, multiply by scale_f16 AFTER H128
    s_cmp_eq_u32    s7, 0
    s_cbranch_scc0  .Lwht128_store
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwht128_store:
    global_store_dword v1,  v4, s[4:5]
    global_store_dword v2,  v5, s[4:5]
    global_store_dword v3,  v6, s[4:5]
    global_store_dword v12, v7, s[4:5]

.Lwht128_exit:
    s_endpgm


; ============================================================================
; 10b. exl3_hadamard128_scale_f32_m
;      P2 M-Batched In-Register 128-pt WHT + FP16 suh/svh Scale (grid_y = M)
;      Eliminates M-1 dispatches during M-token prefill/tree embedding!
;      Identical 8-SGPR ABI to exl3_hadamard128_scale_f32, with needs_tgid_y=true.
; User SGPRs (8): s[0:1]=x[M,D], s[2:3]=scale[D], s[4:5]=y[M,D], s6=D, s7=pre_scale
; System SGPRs: s8=tgid_x (block 0..D/128-1), s9=tgid_y (token m 0..M-1)
; Launch: vgprs=24, sgprs=24, user_sgprs=8, lds_bytes=0, needs_tgid_y=true,
;         grid=(D/128, M, 1), block=(32, 1, 1)
; ============================================================================
.globl exl3_hadamard128_scale_f32_m
.p2align 8
.type exl3_hadamard128_scale_f32_m,@function

exl3_hadamard128_scale_f32_m:
    s_mul_i32       s10, s9, s6                 ; m * D
    s_lshl_b32      s10, s10, 2                 ; m * D * 4 B
    s_add_u32       s0, s0, s10
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s10
    s_addc_u32      s5, s5, 0
    s_branch        .Lwht128_body


; ============================================================================
; 11. exl3_trellis_gemv
;     Real ExLlamaV3 [K_tiles, N_tiles, 16 * k_bits] uint16 tiled GEMV
;     (K=2, K=3, K=4) with exact procedural MCG codebook (0xCBAC1FED,
;     0x8FFF8FFF, 0x3B603B60) and zero LDS!
;     Computes y_pre = x_rot @ Q_trellis.
;     Full EXL3 linear:
;       1. exl3_hadamard128_scale_f32(x, suh, x_rot, K_dim, pre_scale=1)
;       2. exl3_trellis_gemv(trellis, x_rot, y_pre, K_tiles, N_tiles, k_bits)
;       3. exl3_hadamard128_scale_f32(y_pre, svh, y, N_dim, pre_scale=0)
;
; User SGPRs (9):
;   s[0:1] = trellis_ptr (uint16[K_tiles, N_tiles, 16 * k_bits])
;   s[2:3] = x_rot_ptr   (FP32[K_dim])
;   s[4:5] = y_pre_ptr   (FP32[N_dim])
;   s6     = K_tiles     (K_dim / 16)
;   s7     = N_tiles     (N_dim / 16)
;   s8     = k_bits      (2, 3, or 4)
; System SGPR: s9 = tgid_x (n_tile 0..N_tiles-1)
; Grid: (N_tiles, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemv
.p2align 8
.type exl3_trellis_gemv,@function

exl3_trellis_gemv:
    s_cmp_lt_u32    s9, s7
    s_cbranch_scc0  .Ltrellis_exit
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Ltrellis_exit

    ; tile_dwords = 8 * k_bits (16, 24, 32); tile_bytes = 32 * k_bits (64, 96, 128)
    s_lshl_b32      s10, s8, 3                  ; tile_dwords
    s_lshl_b32      s11, s8, 5                  ; tile_bytes
    ; k_row_stride_bytes = N_tiles * tile_bytes
    s_mul_i32       s12, s7, s11

    ; Base pointer for n_tile = s9 at k_tile = 0: trellis_ptr + n_tile * tile_bytes
    s_mul_i32       s13, s9, s11
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0

    ; Official exl3_dq.cuh 2-dword offsets: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    EXL3_DQ_OFFSETS v4, v3, v2, v5, s8, s10

    ; Per-lane row offsets in x_rot (r0 = (lane & 3) * 2):
    ;   r3 = r0 + 9, r2 = r0 + 8, r1 = r0 + 1, r0 = r0
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 1, v6                   ; r0
    v_lshlrev_b32   v6, 2, v6                   ; r0 * 4 B
    v_add_nc_u32    v7, 4,  v6                  ; (r0 + 1) * 4 B
    v_add_nc_u32    v8, 32, v6                  ; (r0 + 8) * 4 B
    v_add_nc_u32    v9, 36, v6                  ; (r0 + 9) * 4 B

    ; MCG constants in SGPRs
    s_mov_b32       s14, 0xCBAC1FED
    s_mov_b32       s15, 0x8FFF8FFF
    s_mov_b32       s16, 0x3B603B60

    ; Accumulators for col c0 = lane>>2 and c1 = (lane>>2)+8
    v_mov_b32       v16, 0                      ; acc_c0
    v_mov_b32       v17, 0                      ; acc_c1

    s_mov_b32       s17, 0                      ; k_tile = 0

.Ltrellis_k_loop:
    ; Load 2 uint32s of this lane's trellis slice (b=v10 LO, a=v11 HI)
    global_load_dword v10, v3, s[0:1] slc       ; b = ptr[i2] (LO)
    global_load_dword v11, v4, s[0:1] slc       ; a = ptr[i0] (HI)

    ; Load 4 x_rot values for (r0, r1, r2, r3) (L1/L2 cached)
    global_load_dword v18, v6, s[2:3]           ; x[r0]
    global_load_dword v19, v7, s[2:3]           ; x[r1]
    global_load_dword v20, v8, s[2:3]           ; x[r2]
    global_load_dword v21, v9, s[2:3]           ; x[r3]
    s_waitcnt       vmcnt(0)

    ; Pre-align (a, b) right by s2: lo32 in v10, hi32 in v12
    v_alignbit_b32  v10, v11, v10, v2           ; lo32 = ((a<<32)|b) >> s2
    v_lshrrev_b32   v12, v2,  v11               ; hi32 = a >> s2

    ; Running bit offset b = m * k_bits (0..28, always < 32!)
    v_mov_b32       v13, 0

    ; m=0 (w7): (r3, c1) -> v17
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v17, v15, v21, v17
    v_add_nc_u32    v13, s8, v13

    ; m=1 (w6): (r2, c1) -> v17
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v17, v15, v20, v17
    v_add_nc_u32    v13, s8, v13

    ; m=2 (w5): (r1, c1) -> v17
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v17, v15, v19, v17
    v_add_nc_u32    v13, s8, v13

    ; m=3 (w4): (r0, c1) -> v17
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v17, v15, v18, v17
    v_add_nc_u32    v13, s8, v13

    ; m=4 (w3): (r3, c0) -> v16
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v16, v15, v21, v16
    v_add_nc_u32    v13, s8, v13

    ; m=5 (w2): (r2, c0) -> v16
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v16, v15, v20, v16
    v_add_nc_u32    v13, s8, v13

    ; m=6 (w1): (r1, c0) -> v16
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v16, v15, v19, v16
    v_add_nc_u32    v13, s8, v13

    ; m=7 (w0): (r0, c0) -> v16
    v_alignbit_b32  v14, v12, v10, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, s14, s15, s16, v22
    v_fma_f32       v16, v15, v18, v16

    ; Advance trellis_ptr by k_row_stride_bytes, x_rot_ptr by 64 B (16 floats)
    s_add_u32       s0, s0, s12
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, 64
    s_addc_u32      s3, s3, 0

    s_add_u32       s17, s17, 1
    s_cmp_lt_u32    s17, s6
    s_cbranch_scc1  .Ltrellis_k_loop

    ; Reduce acc_c0 and acc_c1 across each 4-lane group (t%4 = 0..3)
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    ; Lanes with (v0 & 3) == 0 write y_pre[n_tile*16 + c0] and y_pre[n_tile*16 + c1]
    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz .Ltrellis_exit

    s_lshl_b32      s19, s9, 6                  ; n_tile * 16 * 4 B = n_tile * 64 B
    s_add_u32       s4, s4, s19
    s_addc_u32      s5, s5, 0

    v_lshrrev_b32   v22, 2, v0                  ; c0 = lane >> 2 (0..7)
    v_lshlrev_b32   v22, 2, v22                 ; c0 * 4 B
    v_add_nc_u32    v23, 32, v22                ; (c0 + 8) * 4 B

    global_store_dword v22, v16, s[4:5]
    global_store_dword v23, v17, s[4:5]

.Ltrellis_exit:
    s_endpgm


; ============================================================================
; 12. exl3_k4_embed_lookup
;     Real model.llm.embed EXL3 K=4 row lookup -> pre-WHT FP32[D]
;     (Follow with exl3_hadamard128_scale_f32(..., embed.svh, ..., pre_scale=0)
;      to complete the 128-pt column Hadamard + svh scaling!)
;
; User SGPRs (8):
;   s[0:1] = trellis_ptr (uint16[V_tiles, D_tiles, 64])
;   s[2:3] = suh_ptr     (FP16[vocab_size])
;   s[4:5] = out_pre_ptr (FP32[D])
;   s6     = D_tiles     (D / 16, e.g. 144)
;   s7     = token_id
; System SGPR: s8 = tgid_x (d_tile 0..D_tiles-1)
; Grid: (D_tiles, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_k4_embed_lookup
.p2align 8
.type exl3_k4_embed_lookup,@function

exl3_k4_embed_lookup:
    s_cmp_lt_u32    s8, s6
    s_cbranch_scc0  .Lembk4_exit

.Lembk4_body:
    ; v_tile = token_id >> 4, v_sub = token_id & 15
    s_lshr_b32      s9, s7, 4                   ; v_tile
    s_and_b32       s10, s7, 15                 ; v_sub

    ; Which t%4 owns v_sub? target_t4 = (v_sub & 7) >> 1 (0..3)
    s_and_b32       s11, s10, 7
    s_lshr_b32      s11, s11, 1                 ; target_t4

    ; Which e_row in {0,1,2,3} corresponds to v_sub?
    ;   ro = (9, 8, 1, 0):
    ;     bit3=1, bit0=1 (9) -> e=0
    ;     bit3=1, bit0=0 (8) -> e=1
    ;     bit3=0, bit0=1 (1) -> e=2
    ;     bit3=0, bit0=0 (0) -> e=3
    ;   So e_row = 3 - (((v_sub >> 3) << 1) | (v_sub & 1))
    s_lshr_b32      s12, s10, 3
    s_lshl_b32      s12, s12, 1
    s_and_b32       s13, s10, 1
    s_or_b32        s12, s12, s13
    s_sub_u32       s12, 3, s12                 ; e_row (0..3)

    ; Only the 8 lanes with (lane & 3) == target_t4 do work
    v_and_b32       v1, 3, v0
    v_cmp_eq_u32    vcc_lo, s11, v1
    s_and_saveexec_b32 s13, vcc_lo
    s_cbranch_execz .Lembk4_exit

    ; Load suh[token_id] (FP16 -> FP32)
    s_lshl_b32      s14, s7, 1                  ; token_id * 2 B
    v_mov_b32       v2, s14
    global_load_ushort v3, v2, s[2:3]

    ; 64-bit byte offset of tile (v_tile, d_tile):
    ;   tile_idx = v_tile * D_tiles + d_tile; byte_off = tile_idx * 128
    s_mul_i32       s14, s9, s6                 ; low32(v_tile * D_tiles)
    s_mul_hi_u32    s15, s9, s6                 ; hi32
    s_add_u32       s14, s14, s8
    s_addc_u32      s15, s15, 0
    s_lshl_b64      s[14:15], s[14:15], 7       ; * 128 bytes
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15

    ; Official exl3_dq.cuh K=4: b = ptr_u32[lane] (LO), a = ptr_u32[(lane+31)&31] (HI), s2 = 0
    v_lshlrev_b32   v4, 2, v0                   ; lane * 4 B (b/LO)
    v_add_nc_u32    v5, 31, v0
    v_and_b32       v5, 31, v5
    v_lshlrev_b32   v5, 2, v5                   ; ((lane + 31) & 31) * 4 B (a/HI)

    global_load_dword v7, v4, s[0:1]            ; b (LO)
    global_load_dword v9, v5, s[0:1]            ; a (HI)
    s_waitcnt       vmcnt(0)

    v_cvt_f32_f16   v3, v3                      ; suh_val

    s_mov_b32       s16, 0xCBAC1FED
    s_mov_b32       s17, 0x8FFF8FFF
    s_mov_b32       s18, 0x3B603B60

    ; c1 element (w7..w4): bit_off = e_row * 4
    s_lshl_b32      s19, s12, 2
    v_alignbit_b32  v10, v9, v7, s19
    v_and_b32       v10, 0xFFFF, v10
    DECODE_EXL3_MCG v12, v10, s16, s17, s18, v14
    v_mul_f32       v12, v12, v3                ; * suh[token_id] -> c1

    ; c0 element (w3..w0): bit_off = (e_row + 4) * 4 = e_row * 4 + 16
    s_add_u32       s19, s19, 16
    v_alignbit_b32  v10, v9, v7, s19
    v_and_b32       v10, 0xFFFF, v10
    DECODE_EXL3_MCG v11, v10, s16, s17, s18, v14
    v_mul_f32       v11, v11, v3                ; * suh[token_id] -> c0

    ; Store at out_pre[d_tile * 16 + c0] and out_pre[d_tile * 16 + c0 + 8]
    s_lshl_b32      s20, s8, 6                  ; d_tile * 64 B
    s_add_u32       s4, s4, s20
    s_addc_u32      s5, s5, 0

    v_lshrrev_b32   v13, 2, v0                  ; c0 = lane >> 2
    v_lshlrev_b32   v13, 2, v13                 ; c0 * 4 B
    v_add_nc_u32    v14, 32, v13                ; (c0 + 8) * 4 B

    global_store_dword v13, v11, s[4:5]
    global_store_dword v14, v12, s[4:5]

.Lembk4_exit:
    s_endpgm


; ============================================================================
; 12b. exl3_k4_embed_lookup_m
;      P2 M-Batched EXL3 K=4 Embedding Lookup (grid=(D_tiles, M, 1))!
;      Replaces M separate exl3_k4_embed_lookup dispatches with 1 single dispatch.
; User SGPRs (9):
;   s[0:1] = trellis_ptr   (uint16[V_tiles, D_tiles, 64])
;   s[2:3] = suh_ptr       (FP16[vocab_size])
;   s[4:5] = out_pre_ptr   (FP32[M, D])
;   s[6:7] = token_ids_ptr (uint32_t[M])
;   s8     = D_tiles       (D / 16, e.g. 144)
; System SGPRs (needs_tgid_y=true): s9 = tgid_x (d_tile), s10 = tgid_y (m)
; Launch: vgprs=24, sgprs=32, user_sgprs=9, lds_bytes=0, needs_tgid_y=true,
;         grid=(D_tiles, M, 1), block=(32, 1, 1)
; ============================================================================
.globl exl3_k4_embed_lookup_m
.p2align 8
.type exl3_k4_embed_lookup_m,@function

exl3_k4_embed_lookup_m:
    s_cmp_lt_u32    s9, s8
    s_cbranch_scc0  .Lembk4_exit
    s_lshl_b32      s11, s10, 2                 ; m * 4 B
    s_load_dword    s12, s[6:7], s11            ; token_id = token_ids[m]
    s_mul_i32       s11, s10, s8                ; m * D_tiles
    s_lshl_b32      s11, s11, 6                 ; m * D_tiles * 64 B (= m * D * 4 B)
    s_add_u32       s4, s4, s11
    s_addc_u32      s5, s5, 0
    s_waitcnt       lgkmcnt(0)
    s_mov_b32       s6, s8                      ; s6 = D_tiles
    s_mov_b32       s7, s12                     ; s7 = token_id
    s_mov_b32       s8, s9                      ; s8 = d_tile
    s_branch        .Lembk4_body


; ============================================================================
; 13. bf16_gemv_f32
;     y[row] = sum_k bf16(W[row, k]) * x[k] + (has_bias ? bias[row] : 0)
;     Used for MoE router (mlp.gate BF16[128, 2304] + F32[128] bias),
;     attn_sink_proj (BF16[24, 2304]), and cross-pass controllers.
;
; User SGPRs (11):
;   s[0:1] = w_bf16_ptr (BF16[N, K])
;   s[2:3] = x_f32_ptr  (FP32[K])
;   s[4:5] = bias_ptr   (FP32[N], ignored if s10 == 0)
;   s[6:7] = y_f32_ptr  (FP32[N])
;   s8     = K
;   s9     = N
;   s10    = has_bias   (1 = add bias[row], 0 = no bias)
; System SGPR: s11 = tgid_x (row 0..N-1)
; Grid: (N, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl bf16_gemv_f32
.p2align 8
.type bf16_gemv_f32,@function

bf16_gemv_f32:
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lbf16g_exit

    ; w_row_ptr = w_bf16_ptr + uint64(row) * K * 2
    s_mul_i32       s12, s11, s8
    s_mul_hi_u32    s13, s11, s8
    s_lshl_b64      s[12:13], s[12:13], 1
    s_add_u32       s0, s0, s12
    s_addc_u32      s1, s1, s13

    v_mov_b32       v4, 0                       ; acc
    s_mov_b32       s14, 0                      ; k_base = 0
    s_and_b32       s15, s8, -256               ; k_main = K & ~255
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lbf16g_tail_chk

    ; Vectorized 256-elem/iter (8 elems/lane) double-buffered dwordx4 loop!
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (8 BF16)
    v_lshlrev_b32   v2, 5, v0                   ; lane * 32 B (first 4 FP32)
    v_add_nc_u32    v3, 16, v2                  ; lane * 32 + 16 B (next 4 FP32)
    s_mov_b32       s20, 0xFFFF0000

    ; Save base pointers for tail
    s_mov_b32       s22, s0
    s_mov_b32       s23, s1
    s_mov_b32       s24, s2
    s_mov_b32       s25, s3

    ; Prefetch block 0 -> Buf A (v[8:11]=w, v[12:19]=x)
    global_load_dwordx4 v[8:11],  v1, s[22:23]
    global_load_dwordx4 v[12:15], v2, s[24:25]
    global_load_dwordx4 v[16:19], v3, s[24:25]
    s_add_u32       s14, s14, 256
    s_cmp_lt_u32    s14, s15
    s_cbranch_scc0  .Lbf16g_vec_tail_A

.Lbf16g_vec_pp:
    ; Prefetch next block -> Buf B (v[20:23]=w, v[24:31]=x)
    s_add_u32       s22, s22, 512
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s24, 1024
    s_addc_u32      s25, s25, 0
    global_load_dwordx4 v[20:23], v1, s[22:23]
    global_load_dwordx4 v[24:27], v2, s[24:25]
    global_load_dwordx4 v[28:31], v3, s[24:25]

    s_waitcnt       vmcnt(3)
    v_lshlrev_b32   v5, 16, v8
    v_and_b32       v6, s20, v8
    v_fma_f32       v4, v5, v12, v4
    v_fma_f32       v4, v6, v13, v4
    v_lshlrev_b32   v5, 16, v9
    v_and_b32       v6, s20, v9
    v_fma_f32       v4, v5, v14, v4
    v_fma_f32       v4, v6, v15, v4
    v_lshlrev_b32   v5, 16, v10
    v_and_b32       v6, s20, v10
    v_fma_f32       v4, v5, v16, v4
    v_fma_f32       v4, v6, v17, v4
    v_lshlrev_b32   v5, 16, v11
    v_and_b32       v6, s20, v11
    v_fma_f32       v4, v5, v18, v4
    v_fma_f32       v4, v6, v19, v4

    s_add_u32       s14, s14, 256
    s_cmp_lt_u32    s14, s15
    s_cbranch_scc0  .Lbf16g_vec_tail_B

    ; Prefetch next block -> Buf A (v[8:11]=w, v[12:19]=x)
    s_add_u32       s22, s22, 512
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s24, 1024
    s_addc_u32      s25, s25, 0
    global_load_dwordx4 v[8:11],  v1, s[22:23]
    global_load_dwordx4 v[12:15], v2, s[24:25]
    global_load_dwordx4 v[16:19], v3, s[24:25]

    s_waitcnt       vmcnt(3)
    v_lshlrev_b32   v5, 16, v20
    v_and_b32       v6, s20, v20
    v_fma_f32       v4, v5, v24, v4
    v_fma_f32       v4, v6, v25, v4
    v_lshlrev_b32   v5, 16, v21
    v_and_b32       v6, s20, v21
    v_fma_f32       v4, v5, v26, v4
    v_fma_f32       v4, v6, v27, v4
    v_lshlrev_b32   v5, 16, v22
    v_and_b32       v6, s20, v22
    v_fma_f32       v4, v5, v28, v4
    v_fma_f32       v4, v6, v29, v4
    v_lshlrev_b32   v5, 16, v23
    v_and_b32       v6, s20, v23
    v_fma_f32       v4, v5, v30, v4
    v_fma_f32       v4, v6, v31, v4

    s_add_u32       s14, s14, 256
    s_cmp_lt_u32    s14, s15
    s_cbranch_scc1  .Lbf16g_vec_pp

.Lbf16g_vec_tail_A:
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v5, 16, v8
    v_and_b32       v6, s20, v8
    v_fma_f32       v4, v5, v12, v4
    v_fma_f32       v4, v6, v13, v4
    v_lshlrev_b32   v5, 16, v9
    v_and_b32       v6, s20, v9
    v_fma_f32       v4, v5, v14, v4
    v_fma_f32       v4, v6, v15, v4
    v_lshlrev_b32   v5, 16, v10
    v_and_b32       v6, s20, v10
    v_fma_f32       v4, v5, v16, v4
    v_fma_f32       v4, v6, v17, v4
    v_lshlrev_b32   v5, 16, v11
    v_and_b32       v6, s20, v11
    v_fma_f32       v4, v5, v18, v4
    v_fma_f32       v4, v6, v19, v4
    s_branch        .Lbf16g_tail_chk

.Lbf16g_vec_tail_B:
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v5, 16, v20
    v_and_b32       v6, s20, v20
    v_fma_f32       v4, v5, v24, v4
    v_fma_f32       v4, v6, v25, v4
    v_lshlrev_b32   v5, 16, v21
    v_and_b32       v6, s20, v21
    v_fma_f32       v4, v5, v26, v4
    v_fma_f32       v4, v6, v27, v4
    v_lshlrev_b32   v5, 16, v22
    v_and_b32       v6, s20, v22
    v_fma_f32       v4, v5, v28, v4
    v_fma_f32       v4, v6, v29, v4
    v_lshlrev_b32   v5, 16, v23
    v_and_b32       v6, s20, v23
    v_fma_f32       v4, v5, v30, v4
    v_fma_f32       v4, v6, v31, v4

.Lbf16g_tail_chk:
    s_cmp_lt_u32    s14, s8
    s_cbranch_scc0  .Lbf16g_reduce

    ; WP4: GFX10 raw untyped buffer SRDs for branchless OOB_SELECT=3 tail loads!
    s_mov_b32       s20, s0
    s_and_b32       s21, s1, 0xFFFF
    s_lshl_b32      s22, s8, 1                  ; K * 2 B (BF16)
    s_mov_b32       s23, 0x31014000
    s_mov_b32       s24, s2
    s_and_b32       s25, s3, 0xFFFF
    s_lshl_b32      s26, s8, 2                  ; K * 4 B (FP32)
    s_mov_b32       s27, 0x31014000

.Lbf16g_loop:
    v_add_nc_u32    v1, s14, v0
    v_lshlrev_b32   v2, 1, v1                   ; k * 2 B (BF16)
    v_lshlrev_b32   v3, 2, v1                   ; k * 4 B (FP32)
    buffer_load_ushort v5, v2, s[20:23], 0 offen
    buffer_load_dword  v6, v3, s[24:27], 0 offen
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v5, 16, v5                  ; BF16 -> FP32 (OOB=0 -> 0.0f!)
    v_fma_f32       v4, v5, v6, v4
    s_add_u32       s14, s14, 32
    s_cmp_lt_u32    s14, s8
    s_cbranch_scc1  .Lbf16g_loop

.Lbf16g_reduce:
    WAVE32_REDUCE_ADD v4, v5

    ; Lane 0 adds optional bias[row] and stores y[row]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s16, vcc_lo
    s_cbranch_execz .Lbf16g_exit

    s_lshl_b32      s17, s11, 2                 ; row * 4 B
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lbf16g_store
    s_load_dword    s18, s[4:5], s17
    s_waitcnt       lgkmcnt(0)
    v_add_f32       v4, s18, v4

.Lbf16g_store:
    v_mov_b32       v1, s17
    global_store_dword v1, v4, s[6:7]

.Lbf16g_exit:
    s_endpgm


; ============================================================================
; 14. rmsnorm_bf16w_to_f16
;     RMSNorm with native BF16[D] weights (directly from dense-00001.safetensors):
;       y_f16[i] = fp16(x[i] * rsqrt(mean(x^2) + eps) * bf16_to_f32(w[i]))
;     Also supports outputting FP32 when out_f32 != 0 (e.g. for EXL3 input)!
;
; User SGPRs (9):
;   s[0:1] = x_ptr    (FP32[D])
;   s[2:3] = w_ptr    (BF16[D])
;   s[4:5] = y_ptr    (FP16[D] if out_f32==0, else FP32[D])
;   s6     = D
;   s7     = eps_bits (FP32 bits, e.g. 0x358637BD = 1e-6f)
;   s8     = out_f32  (0 = store FP16, 1 = store FP32)
; System SGPR: s9 = tgid_x (unused)
; Grid: (1, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl rmsnorm_bf16w_to_f16
.p2align 8
.type rmsnorm_bf16w_to_f16,@function

rmsnorm_bf16w_to_f16:
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lrmsbf_exit

    v_mov_b32       v4, 0
    s_mov_b32       s10, 0

.Lrmsbf_sq_loop:
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrmsbf_sq_next

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v5, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v5, v5, v4

.Lrmsbf_sq_next:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrmsbf_sq_loop

    WAVE32_REDUCE_ADD v4, v6

    v_cvt_f32_u32   v6, s6
    v_rcp_f32       v6, v6
    v_fma_f32       v4, v4, v6, s7
    v_rsq_f32       v4, v4                      ; inv_rms

    s_mov_b32       s10, 0

.Lrmsbf_out_loop:
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrmsbf_out_next

    v_lshlrev_b32   v2, 2, v1                   ; idx * 4 B
    v_lshlrev_b32   v3, 1, v1                   ; idx * 2 B
    global_load_dword  v5, v2, s[0:1]
    global_load_ushort v6, v3, s[2:3]
    s_waitcnt       vmcnt(0)

    v_lshlrev_b32   v6, 16, v6                  ; BF16 -> FP32
    v_mul_f32       v5, v5, v4
    v_mul_f32       v5, v5, v6

    s_cmp_eq_u32    s8, 0
    s_cbranch_scc0  .Lrmsbf_st32
    v_cvt_f16_f32   v5, v5
    global_store_short v3, v5, s[4:5]
    s_branch        .Lrmsbf_out_next

.Lrmsbf_st32:
    global_store_dword v2, v5, s[4:5]

.Lrmsbf_out_next:
    s_or_b32        exec_lo, exec_lo, s11
    s_add_u32       s10, s10, 32
    s_cmp_lt_u32    s10, s6
    s_cbranch_scc1  .Lrmsbf_out_loop

.Lrmsbf_exit:
    s_endpgm


; ============================================================================
; 15. swiglu_softcap_f32
;     g = gate_cap * tanh(gate / gate_cap)   [if gate_cap > 0]
;     u = up_cap   * tanh(up   / up_cap)     [if up_cap > 0]
;     y_f32[i] = silu(g) * u
;     Matches Inkling-2-Mini config: mlp_gate_softcap=4.0, mlp_up_softcap=25.0.
;
; User SGPRs (9):
;   s[0:1] = gate_ptr      (FP32[N])
;   s[2:3] = up_ptr        (FP32[N])
;   s[4:5] = y_ptr         (FP32[N])
;   s6     = N
;   s7     = gate_cap_bits (FP32, e.g. 0x40800000 = 4.0f, or 0 to disable)
;   s8     = up_cap_bits   (FP32, e.g. 0x41C80000 = 25.0f, or 0 to disable)
; System SGPR: s9 = tgid_x
; Grid: ((N + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl swiglu_softcap_f32
.p2align 8
.type swiglu_softcap_f32,@function

swiglu_softcap_f32:
    s_lshl_b32      s10, s9, 5
    v_add_nc_u32    v1, s10, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lswisc_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[0:1]            ; gate
    global_load_dword v5, v2, s[2:3]            ; up
    s_waitcnt       vmcnt(0)

    s_mov_b32       s12, 0xC038AA3B             ; -2 * log2(e)
    s_mov_b32       s13, 0x41200000             ; +10.0f
    s_mov_b32       s14, 0xC1200000             ; -10.0f

    ; Optional gate softcap: g = gate_cap * tanh(gate / gate_cap)
    s_cmp_eq_u32    s7, 0
    s_cbranch_scc1  .Lswisc_upcap
    v_rcp_f32       v6, s7
    v_mul_f32       v6, v4, v6
    v_med3_f32      v6, s14, s13, v6
    v_mul_f32       v6, s12, v6
    v_exp_f32       v6, v6
    v_sub_f32       v7, 1.0, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v6, v7, v6
    v_mul_f32       v4, s7, v6

.Lswisc_upcap:
    ; Optional up softcap: u = up_cap * tanh(up / up_cap)
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lswisc_silu
    v_rcp_f32       v6, s8
    v_mul_f32       v6, v5, v6
    v_med3_f32      v6, s14, s13, v6
    v_mul_f32       v6, s12, v6
    v_exp_f32       v6, v6
    v_sub_f32       v7, 1.0, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v6, v7, v6
    v_mul_f32       v5, s8, v6

.Lswisc_silu:
    s_mov_b32       s15, 0xBFB8AA3B             ; -log2(e)
    v_mul_f32       v6, s15, v4
    v_exp_f32       v6, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v6, v4, v6                  ; silu(g)
    v_mul_f32       v6, v6, v5                  ; silu(g) * u
    global_store_dword v2, v6, s[4:5]

.Lswisc_exit:
    s_endpgm


; ============================================================================
; 16. logit_softcap_f32
;     In-place softcapping: x[i] = cap * tanh(x[i] / cap)
;     Matches Inkling-2-Mini config: final_logit_softcapping = 30.0 (0x41F00000).
;
; User SGPRs (4):
;   s[0:1] = x_ptr    (FP32[N], in-place)
;   s2     = N
;   s3     = cap_bits (FP32, e.g. 0x41F00000 = 30.0f)
; System SGPR: s4 = tgid_x
; Grid: ((N + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl logit_softcap_f32
.p2align 8
.type logit_softcap_f32,@function

logit_softcap_f32:
    s_lshl_b32      s5, s4, 5
    v_add_nc_u32    v1, s5, v0
    v_cmp_gt_u32    vcc_lo, s2, v1
    s_and_saveexec_b32 s6, vcc_lo
    s_cbranch_execz .Llogcap_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[0:1]
    s_waitcnt       vmcnt(0)

    v_rcp_f32       v5, s3
    v_mul_f32       v5, v4, v5
    s_mov_b32       s7, 0x41200000              ; +10.0f
    s_mov_b32       s8, 0xC1200000              ; -10.0f
    v_med3_f32      v5, s8, s7, v5
    s_mov_b32       s9, 0xC038AA3B              ; -2 * log2(e)
    v_mul_f32       v5, s9, v5
    v_exp_f32       v5, v5
    v_sub_f32       v6, 1.0, v5
    v_add_f32       v5, 1.0, v5
    v_rcp_f32       v5, v5
    v_mul_f32       v5, v6, v5
    v_mul_f32       v5, s3, v5

    global_store_dword v2, v5, s[0:1]

.Llogcap_exit:
    s_endpgm


; ----------------------------------------------------------------------------
; Macro: EXL3_TRELLIS_STEP8 — Official exl3_dq.cuh 2-dword (b=LO, a=HI) decode
;        and FMA with x[r0..r3] into acc_c1 (v17) and acc_c0 (v16).
;        Clobbers v1, v12, v13, v14, v15, v22 (NEVER touches b/a / Buf A/B!).
; ----------------------------------------------------------------------------
.macro EXL3_TRELLIS_STEP8 dw_b, dw_a, xr0, xr1, xr2, xr3, s2_v, s_kbits, s_mult, s_mask, s_xor
    v_alignbit_b32  v1,  \dw_a, \dw_b, \s2_v    ; lo32 = ((a<<32)|b) >> s2
    v_lshrrev_b32   v12, \s2_v, \dw_a           ; hi32 = a >> s2
    v_mov_b32       v13, 0

    ; m=0 (w7): (r3, c1) -> v17
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v17, v15, \xr3, v17
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=1 (w6): (r2, c1) -> v17
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v17, v15, \xr2, v17
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=2 (w5): (r1, c1) -> v17
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v17, v15, \xr1, v17
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=3 (w4): (r0, c1) -> v17
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v17, v15, \xr0, v17
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=4 (w3): (r3, c0) -> v16
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v16, v15, \xr3, v16
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=5 (w2): (r2, c0) -> v16
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v16, v15, \xr2, v16
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=6 (w1): (r1, c0) -> v16
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v16, v15, \xr1, v16
    v_add_nc_u32    v13, \s_kbits, v13

    ; m=7 (w0): (r0, c0) -> v16
    v_alignbit_b32  v14, v12, v1, v13
    v_and_b32       v14, 0xFFFF, v14
    DECODE_EXL3_MCG v15, v14, \s_mult, \s_mask, \s_xor, v22
    v_fma_f32       v16, v15, \xr0, v16
.endm


; ============================================================================
; 17. exl3_trellis_gemv_indirect
;     Indirect Top-8 MoE EXL3 GEMV with 2x double-buffered slc streaming!
;     Reads eid = router_idx[slot] and trellis_ptr = expert_ptrs[eid] on GPU
;     so all 48 virtual layers can be submitted in ONE single PM4 IB!
;     Uses <= 32 VGPRs for max Wave32 occupancy on gfx1033.
;
; User SGPRs (12):
;   s[0:1] = expert_ptrs_va (uint64_t[128] GPU VAs to each expert's trellis)
;   s[2:3] = router_idx_va  (uint32_t[8] selected expert IDs)
;   s[4:5] = x_rot_va       (FP32[K_dim])
;   s[6:7] = y_pre_va       (FP32[N_dim])
;   s8     = K_tiles        (K_dim / 16)
;   s9     = N_tiles        (N_dim / 16)
;   s10    = k_bits         (2, 3, or 4)
;   s11    = slot           (0..7)
; System SGPR: s12 = tgid_x (n_tile 0..N_tiles-1)
; Grid: (N_tiles, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemv_indirect
.p2align 8
.type exl3_trellis_gemv_indirect,@function

exl3_trellis_gemv_indirect:
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Ltind_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ltind_exit

    ; Indirect lookup: eid = router_idx[slot]; trellis_ptr = expert_ptrs[eid]
    s_lshl_b32      s13, s11, 2
    s_load_dword    s14, s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s14, s14, 3                 ; eid * 8 B
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_waitcnt       lgkmcnt(0)                  ; s[0:1] = trellis_ptr

    ; tile_dwords = 8 * k_bits; tile_bytes = 32 * k_bits
    s_lshl_b32      s13, s10, 3                 ; tile_dwords
    s_lshl_b32      s14, s10, 5                 ; tile_bytes
    s_mul_i32       s15, s9, s14                ; k_row_stride_bytes = N_tiles * tile_bytes

    ; Advance trellis_ptr to n_tile = s12
    s_mul_i32       s16, s12, s14
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Official exl3_dq.cuh 2-dword offsets: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    EXL3_DQ_OFFSETS v4, v3, v2, v5, s10, s13

    ; Per-lane x_rot offsets (r0 = (lane & 3) * 2)
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 3, v6                   ; r0 * 4 B = (lane & 3) * 8 B
    v_add_nc_u32    v7, 4,  v6                  ; (r0 + 1) * 4 B
    v_add_nc_u32    v8, 32, v6                  ; (r0 + 8) * 4 B
    v_add_nc_u32    v9, 36, v6                  ; (r0 + 9) * 4 B

    s_mov_b32       s16, 0xCBAC1FED
    s_mov_b32       s17, 0x8FFF8FFF
    s_mov_b32       s18, 0x3B603B60

    v_mov_b32       v16, 0                      ; acc_c0
    v_mov_b32       v17, 0                      ; acc_c1

    ; Prologue: prefetch k_tile = 0 into Buf A (v10=b, v11=a, v18..v21) — 6 VMEM loads!
    global_load_dword v10, v3, s[0:1] slc
    global_load_dword v11, v4, s[0:1] slc
    global_load_dword v18, v6, s[4:5]
    global_load_dword v19, v7, s[4:5]
    global_load_dword v20, v8, s[4:5]
    global_load_dword v21, v9, s[4:5]

    s_mov_b32       s19, 1                      ; next k_tile = 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltind_tail_A

.Ltind_pp_loop:
    ; Issue next k_tile -> Buf B (v24=b, v25=a, v27..v30)
    s_add_u32       s0, s0, s15
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword v24, v3, s[0:1] slc
    global_load_dword v25, v4, s[0:1] slc
    global_load_dword v27, v6, s[4:5]
    global_load_dword v28, v7, s[4:5]
    global_load_dword v29, v8, s[4:5]
    global_load_dword v30, v9, s[4:5]

    ; Drain Buf A while Buf B streams
    s_waitcnt       vmcnt(6)
    EXL3_TRELLIS_STEP8 v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltind_tail_B

    ; Issue next k_tile -> Buf A (v10=b, v11=a, v18..v21)
    s_add_u32       s0, s0, s15
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword v10, v3, s[0:1] slc
    global_load_dword v11, v4, s[0:1] slc
    global_load_dword v18, v6, s[4:5]
    global_load_dword v19, v7, s[4:5]
    global_load_dword v20, v8, s[4:5]
    global_load_dword v21, v9, s[4:5]

    ; Drain Buf B while Buf A streams
    s_waitcnt       vmcnt(6)
    EXL3_TRELLIS_STEP8 v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Ltind_pp_loop

.Ltind_tail_A:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8 v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18
    s_branch        .Ltind_reduce

.Ltind_tail_B:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8 v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

.Ltind_reduce:

    ; 4-lane reduction across t%4 = 0..3
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s20, vcc_lo
    s_cbranch_execz .Ltind_exit

    s_lshl_b32      s21, s12, 6                 ; n_tile * 64 B
    s_add_u32       s6, s6, s21
    s_addc_u32      s7, s7, 0

    v_lshrrev_b32   v22, 2, v0                  ; c0 = lane >> 2
    v_lshlrev_b32   v22, 2, v22                 ; c0 * 4 B
    v_add_nc_u32    v23, 32, v22                ; (c0 + 8) * 4 B

    global_store_dword v22, v16, s[6:7]
    global_store_dword v23, v17, s[6:7]

.Ltind_exit:
    s_endpgm


; ============================================================================
; 18. exl3_hadamard128_scale_indirect
;     Indirect in-register 128-pt WHT + per-expert FP16 suh/svh scale!
;     Reads eid = router_idx[slot] and scale_ptr = scale_ptrs[eid] on GPU.
;
; User SGPRs (11):
;   s[0:1] = x_ptr          (FP32[D])
;   s[2:3] = scale_ptrs_va  (uint64_t[128] GPU VAs to each expert's suh/svh)
;   s[4:5] = y_ptr          (FP32[D], may alias x_ptr)
;   s[6:7] = router_idx_va  (uint32_t[8])
;   s8     = D              (multiple of 128)
;   s9     = pre_scale      (1 = input H128(x*suh), 0 = output H128(x)*svh)
;   s10    = slot           (0..7)
; System SGPR: s11 = tgid_x (128-element block index, 0..D/128-1)
; Grid: (D / 128, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_hadamard128_scale_indirect
.p2align 8
.type exl3_hadamard128_scale_indirect,@function

exl3_hadamard128_scale_indirect:
    s_lshr_b32      s12, s8, 7
    s_cmp_lt_u32    s11, s12
    s_cbranch_scc0  .Lwhtind_exit

    ; Indirect lookup: eid = router_idx[slot]; scale_ptr = scale_ptrs[eid]
    s_lshl_b32      s13, s10, 2
    s_load_dword    s14, s[6:7], s13
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[2:3], s[2:3], s14
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s13, s11, 9                 ; block * 512 B
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s13
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s14, s11, 8                 ; block * 256 B
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, 0

    v_lshlrev_b32   v1, 2, v0
    v_add_nc_u32    v2, 128, v1
    v_add_nc_u32    v3, 256, v1
    v_add_nc_u32    v12, 384, v1

    global_load_dword v4, v1,  s[0:1]
    global_load_dword v5, v2,  s[0:1]
    global_load_dword v6, v3,  s[0:1]
    global_load_dword v7, v12, s[0:1]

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

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lwhtind_transform
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwhtind_transform:
    s_mov_b32       s15, 0x76543210
    s_mov_b32       s16, 0xFEDCBA98

    WHT_SWZ_STAGE   v4, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v4, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v4, v17, v0, s15, s16, v18, v19

    WHT_SWZ_STAGE   v5, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v5, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v5, v17, v0, s15, s16, v18, v19

    WHT_SWZ_STAGE   v6, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v6, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v6, v17, v0, s15, s16, v18, v19

    WHT_SWZ_STAGE   v7, v17, v0, 0, 0x041F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 1, 0x081F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 2, 0x101F, v18, v19
    WHT_SWZ_STAGE   v7, v17, v0, 3, 0x201F, v18, v19
    WHT_HALF_STAGE  v7, v17, v0, s15, s16, v18, v19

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

    s_mov_b32       s17, 0x3DB504F3
    v_mul_f32       v4, s17, v4
    v_mul_f32       v5, s17, v5
    v_mul_f32       v6, s17, v6
    v_mul_f32       v7, s17, v7

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc0  .Lwhtind_store
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwhtind_store:
    global_store_dword v1,  v4, s[4:5]
    global_store_dword v2,  v5, s[4:5]
    global_store_dword v3,  v6, s[4:5]
    global_store_dword v12, v7, s[4:5]

.Lwhtind_exit:
    s_endpgm


; ============================================================================
; 19. exl3_trellis_gemv_top8
;     Batched ALL-8-EXPERTS EXL3 GEMV in ONE dispatch: grid=(N_tiles, 8, 1)!
;     - tgid_y (s13) = slot (0..7), launching 8x waves simultaneously across
;       all 8 CUs (576 waves for N=1152, 1152 waves for N=2304) and eliminating
;       8x separate dispatches + 8x CS_PARTIAL_FLUSH/ACQUIRE_MEM barriers!
;     - Supports BOTH indirect router_idx[slot] -> expert_ptrs[eid] (when
;       router_idx_va != 0) AND direct expert_ptrs[slot] (when router_idx_va == 0,
;       e.g. LRU-staged 8-slot pointer table!).
;     - Uses dwordx2 x_rot loads (5 VMEM loads/K-tile instead of 7) + true
;       ping-pong double-buffering (vmcnt(5)), <= 32 VGPRs!
;
; User SGPRs (12):
;   s[0:1] = expert_ptrs_va (uint64_t[128] if router_idx!=0, else uint64_t[8])
;   s[2:3] = router_idx_va  (uint32_t[8], or 0 for direct slot indexing)
;   s[4:5] = x_rot_va       (FP32[K] if x_stride==0, else FP32[8, K])
;   s[6:7] = y_pre_va       (FP32[8, N], slot writes at y_pre + slot*N*4)
;   s8     = K_tiles        (K_dim / 16)
;   s9     = N_tiles        (N_dim / 16)
;   s10    = k_bits         (2, 3, or 4)
;   s11    = x_stride_elems (0 for broadcast gate/up, K_dim for down_proj)
; System SGPRs (grid_y=8 > 1):
;   s12    = tgid_x         (n_tile 0..N_tiles-1)
;   s13    = tgid_y         (slot 0..7)
; Grid: (N_tiles, 8, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemv_top8
.p2align 8
.type exl3_trellis_gemv_top8,@function

exl3_trellis_gemv_top8:
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Ltop8_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ltop8_exit

    ; Determine expert index: eid = (router_idx_va != 0) ? router_idx[slot] : slot
    s_or_b32        s14, s2, s3
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Ltop8_direct_slot

    s_lshl_b32      s14, s13, 2                 ; slot * 4 B
    s_load_dword    s14, s[2:3], s14            ; eid = router_idx[slot]
    s_waitcnt       lgkmcnt(0)
    s_branch        .Ltop8_load_ptr

.Ltop8_direct_slot:
    s_mov_b32       s14, s13                    ; eid = slot

.Ltop8_load_ptr:
    s_lshl_b32      s14, s14, 3                 ; eid * 8 B
    s_load_dwordx2  s[0:1], s[0:1], s14         ; s[0:1] = trellis_ptr
    s_waitcnt       lgkmcnt(0)

    ; Advance x_rot_va by slot * x_stride_elems * 4 B
    s_mul_i32       s14, s13, s11
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    ; Advance y_pre_va by slot * (N_tiles * 16) * 4 B = slot * N_tiles * 64 B
    s_mul_i32       s14, s13, s9
    s_lshl_b32      s14, s14, 6
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0

    ; tile_dwords = 8 * k_bits; tile_bytes = 32 * k_bits; k_stride = N_tiles * tile_bytes
    s_lshl_b32      s14, s10, 3                 ; tile_dwords
    s_lshl_b32      s15, s10, 5                 ; tile_bytes
    s_mul_i32       s20, s9, s15                ; k_row_stride_bytes

    ; Advance trellis_ptr to n_tile = s12
    s_mul_i32       s16, s12, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Official exl3_dq.cuh 2-dword offsets: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    EXL3_DQ_OFFSETS v4, v3, v2, v5, s10, s14

    ; Per-lane dwordx2 x_rot offsets: (r0, r1) at (lane&3)*8 B, (r2, r3) at +32 B
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 3, v6                   ; r0 * 4 B (8-byte aligned!)
    v_add_nc_u32    v8, 32, v6                  ; (r0 + 8) * 4 B (8-byte aligned!)

    s_mov_b32       s16, 0xCBAC1FED
    s_mov_b32       s17, 0x8FFF8FFF
    s_mov_b32       s18, 0x3B603B60

    v_mov_b32       v16, 0                      ; acc_c0
    v_mov_b32       v17, 0                      ; acc_c1

    ; Prologue: prefetch k_tile = 0 into Buf A (v10=b, v11=a, v18..v21) — 4 VMEM loads!
    global_load_dword   v10,      v3, s[0:1] slc
    global_load_dword   v11,      v4, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_mov_b32       s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltop8_tail_A

.Ltop8_pp_loop:
    ; Issue next k_tile -> Buf B (v24=b, v25=a, v27..v30) — 4 VMEM loads!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v24,      v3, s[0:1] slc
    global_load_dword   v25,      v4, s[0:1] slc
    global_load_dwordx2 v[27:28], v6, s[4:5]
    global_load_dwordx2 v[29:30], v8, s[4:5]

    ; Drain Buf A while Buf B streams
    s_waitcnt       vmcnt(4)
    EXL3_TRELLIS_STEP8 v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltop8_tail_B

    ; Issue next k_tile -> Buf A (v10=b, v11=a, v18..v21)
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v10,      v3, s[0:1] slc
    global_load_dword   v11,      v4, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    ; Drain Buf B while Buf A streams
    s_waitcnt       vmcnt(4)
    EXL3_TRELLIS_STEP8 v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Ltop8_pp_loop

.Ltop8_tail_A:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8 v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18
    s_branch        .Ltop8_reduce

.Ltop8_tail_B:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8 v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

.Ltop8_reduce:
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s21, vcc_lo
    s_cbranch_execz .Ltop8_exit

    s_lshl_b32      s22, s12, 6                 ; n_tile * 64 B
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, 0

    v_lshrrev_b32   v22, 2, v0                  ; c0 = lane >> 2
    v_lshlrev_b32   v22, 2, v22
    v_add_nc_u32    v23, 32, v22

    global_store_dword v22, v16, s[6:7]
    global_store_dword v23, v17, s[6:7]

.Ltop8_exit:
    s_endpgm


; ============================================================================
; 20. exl3_hadamard128_scale_top8
;     Batched ALL-8-EXPERTS in-register 128-pt WHT + FP16 suh/svh scale!
;     grid = (D / 128, 8, 1), block = (32, 1, 1), LDS = 0 B.
;
; User SGPRs (11):
;   s[0:1] = x_ptr          (FP32[D] if x_stride==0, else FP32[8, D])
;   s[2:3] = scale_ptrs_va  (uint64_t[128] if router_idx!=0, else uint64_t[8])
;   s[4:5] = y_ptr          (FP32[8, D], slot writes at y_ptr + slot*D*4)
;   s[6:7] = router_idx_va  (uint32_t[8], or 0 for direct slot indexing)
;   s8     = D              (multiple of 128)
;   s9     = pre_scale      (1 = input H128(x*suh), 0 = output H128(x)*svh)
;   s10    = x_stride_elems (0 = broadcast, D = [8, D])
; System SGPRs (grid_y=8 > 1):
;   s11    = tgid_x         (128-element block 0..D/128-1)
;   s12    = tgid_y         (slot 0..7)
; Grid: (D / 128, 8, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl exl3_hadamard128_scale_top8
.p2align 8
.type exl3_hadamard128_scale_top8,@function

exl3_hadamard128_scale_top8:
    s_lshr_b32      s13, s8, 7
    s_cmp_lt_u32    s11, s13
    s_cbranch_scc0  .Lwht8_exit

    ; Decode flags in s9: bit 0 = pre_scale, bit 30 = batch_m (tgid_y = m*8+slot), bit 31 = out_f16
    s_lshr_b32      s18, s9, 31                 ; out_f16 (0 or 1)
    s_bfe_u32       s19, s9, 0x0001001E         ; batch_m (bit 30, 0 or 1)
    s_and_b32       s9,  s9, 1                  ; pre_scale (0 or 1)

    s_or_b32        s14, s6, s7
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Lwht8_direct
    s_lshl_b32      s14, s12, 2
    s_load_dword    s14, s[6:7], s14
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s14, -1                     ; P3 --turbo-topk sentinel -> instant exit!
    s_cbranch_scc1  .Lwht8_exit
    s_branch        .Lwht8_load_sc
.Lwht8_direct:
    s_mov_b32       s14, s12
.Lwht8_load_sc:
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[2:3], s[2:3], s14
    s_waitcnt       lgkmcnt(0)

    ; Advance x_ptr: if batch_m && x_stride==0 -> (tgid_y >> 3) * D * 4; else tgid_y * x_stride * 4
    s_cmp_eq_u32    s19, 0
    s_cbranch_scc1  .Lwht8_x_normal
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc0  .Lwht8_x_normal
    s_lshr_b32      s14, s12, 3                 ; m = tgid_y / 8
    s_mul_i32       s14, s14, s8                ; m * D
    s_lshl_b32      s14, s14, 2                 ; m * D * 4 B
    s_branch        .Lwht8_x_add
.Lwht8_x_normal:
    s_mul_i32       s14, s12, s10
    s_lshl_b32      s14, s14, 2
.Lwht8_x_add:
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0

    ; Advance y_ptr: tgid_y * D * (out_f16 ? 2 : 4) + block * (out_f16 ? 256 : 512)
    s_mul_i32       s14, s12, s8
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc0  .Lwht8_y_f16
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s13, s11, 9                 ; block * 512 B (FP32)
    s_add_u32       s4, s4, s13
    s_addc_u32      s5, s5, 0
    s_branch        .Lwht8_blk_x
.Lwht8_y_f16:
    s_lshl_b32      s14, s14, 1
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s13, s11, 8                 ; block * 256 B (FP16)
    s_add_u32       s4, s4, s13
    s_addc_u32      s5, s5, 0
.Lwht8_blk_x:
    ; Block offsets for x (FP32) and scale (FP16)
    s_lshl_b32      s13, s11, 9                 ; block * 512 B
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s14, s11, 8                 ; block * 256 B
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, 0

    v_lshlrev_b32   v1, 2, v0
    v_add_nc_u32    v2, 128, v1
    v_add_nc_u32    v3, 256, v1
    v_add_nc_u32    v12, 384, v1

    global_load_dword v4, v1,  s[0:1]
    global_load_dword v5, v2,  s[0:1]
    global_load_dword v6, v3,  s[0:1]
    global_load_dword v7, v12, s[0:1]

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

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lwht8_transform
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwht8_transform:
    s_mov_b32       s15, 0x76543210
    s_mov_b32       s16, 0xFEDCBA98

    ; Batched 4-way WHT stages (4x fewer lgkmcnt(0) stalls!)
    .irp stg, 0,1,2,3
        v_lshlrev_b32   v21, (31 - \stg), v0
        v_and_b32       v21, 0x80000000, v21
        v_xor_b32       v17, v4, v21
        v_xor_b32       v18, v5, v21
        v_xor_b32       v19, v6, v21
        v_xor_b32       v20, v7, v21
        .if \stg == 0
            v_add_f32_dpp v4, v4, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        .elseif \stg == 1
            v_add_f32_dpp v4, v4, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        .elseif \stg == 2
            v_add_f32_dpp v4, v4, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        .else
            v_add_f32_dpp v4, v4, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        .endif
    .endr

    v_lshlrev_b32   v21, 27, v0
    v_and_b32       v21, 0x80000000, v21
    v_permlanex16_b32 v17, v4, s15, s16
    v_permlanex16_b32 v18, v5, s15, s16
    v_permlanex16_b32 v19, v6, s15, s16
    v_permlanex16_b32 v20, v7, s15, s16
    v_xor_b32       v4, v4, v21
    v_xor_b32       v5, v5, v21
    v_xor_b32       v6, v6, v21
    v_xor_b32       v7, v7, v21
    v_add_f32       v4, v4, v17
    v_add_f32       v5, v5, v18
    v_add_f32       v6, v6, v19
    v_add_f32       v7, v7, v20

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

    s_mov_b32       s17, 0x3DB504F3
    v_mul_f32       v4, s17, v4
    v_mul_f32       v5, s17, v5
    v_mul_f32       v6, s17, v6
    v_mul_f32       v7, s17, v7

    s_cmp_eq_u32    s9, 0
    s_cbranch_scc0  .Lwht8_store
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

.Lwht8_store:
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc0  .Lwht8_store_f16
    global_store_dword v1,  v4, s[4:5]
    global_store_dword v2,  v5, s[4:5]
    global_store_dword v3,  v6, s[4:5]
    global_store_dword v12, v7, s[4:5]
    s_endpgm
.Lwht8_store_f16:
    v_cvt_f16_f32   v4, v4
    v_cvt_f16_f32   v5, v5
    v_cvt_f16_f32   v6, v6
    v_cvt_f16_f32   v7, v7
    global_store_short v13, v4, s[4:5]
    global_store_short v14, v5, s[4:5]
    global_store_short v15, v6, s[4:5]
    global_store_short v16, v7, s[4:5]

.Lwht8_exit:
    s_endpgm


; ============================================================================
; 21. moe_weighted_reduce8_f32
;     Reduces all 8 expert outputs exp_outs[8, D] weighted by router_w[8]
;     into acc[D] in ONE single dispatch!
;       acc[i] = (add_to_acc ? acc[i] : 0) + sum_{s=0}^{7} router_w[s] * exp_outs[s, i]
;
; User SGPRs (8):
;   s[0:1] = acc_ptr      (FP32[D])
;   s[2:3] = exp_outs_ptr (FP32[8, D])
;   s[4:5] = router_w_ptr (FP32[8])
;   s6     = D            (2304)
;   s7     = add_to_acc   (1 = acc += sum, 0 = acc = sum)
; System SGPR: s8 = tgid_x
; Grid: ((D + 31) / 32, 1, 1), Block: (32, 1, 1), LDS: 0 B
; ============================================================================
.globl moe_weighted_reduce8_f32
.p2align 8
.type moe_weighted_reduce8_f32,@function

moe_weighted_reduce8_f32:
    s_lshl_b32      s9, s8, 5
    v_add_nc_u32    v1, s9, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s10, vcc_lo
    s_cbranch_execz .Lred8_exit

    ; Load all 8 router weights via SMEM into s[12:15] and s[16:19]
    s_load_dwordx4  s[12:15], s[4:5], 0
    s_load_dwordx4  s[16:19], s[4:5], 16

    s_lshl_b32      s11, s6, 2                  ; stride = D * 4 B
    v_lshlrev_b32   v2, 2, v1                   ; i * 4 B

    ; Issue all 8 expert element loads in parallel
    global_load_dword v4, v2, s[2:3]            ; slot 0
    v_add_nc_u32    v3, s11, v2
    global_load_dword v5, v3, s[2:3]            ; slot 1
    v_add_nc_u32    v3, s11, v3
    global_load_dword v6, v3, s[2:3]            ; slot 2
    v_add_nc_u32    v3, s11, v3
    global_load_dword v7, v3, s[2:3]            ; slot 3
    v_add_nc_u32    v3, s11, v3
    global_load_dword v8, v3, s[2:3]            ; slot 4
    v_add_nc_u32    v3, s11, v3
    global_load_dword v9, v3, s[2:3]            ; slot 5
    v_add_nc_u32    v3, s11, v3
    global_load_dword v10, v3, s[2:3]           ; slot 6
    v_add_nc_u32    v3, s11, v3
    global_load_dword v11, v3, s[2:3]           ; slot 7

    v_mov_b32       v12, 0
    s_cmp_eq_u32    s7, 0
    s_cbranch_scc1  .Lred8_wait
    global_load_dword v12, v2, s[0:1]           ; existing acc[i]

.Lred8_wait:
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_fma_f32       v12, s12, v4,  v12
    v_fma_f32       v12, s13, v5,  v12
    v_fma_f32       v12, s14, v6,  v12
    v_fma_f32       v12, s15, v7,  v12
    v_fma_f32       v12, s16, v8,  v12
    v_fma_f32       v12, s17, v9,  v12
    v_fma_f32       v12, s18, v10, v12
    v_fma_f32       v12, s19, v11, v12

    global_store_dword v2, v12, s[0:1]

.Lred8_exit:
    s_endpgm


; ----------------------------------------------------------------------------
; Macro: DECODE_EXL3_MCG_F16 — Exact MCG codebook directly into FP16 (4 VALU!)
;   dst.lo = f16(lo) + f16(hi) via native RDNA 2 op_sel:[0,1,0]
; ----------------------------------------------------------------------------
.macro DECODE_EXL3_MCG_F16 dst, cw, s_mult, s_mask, s_xor
    v_mul_lo_u32    \dst, \cw, \s_mult
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; ----------------------------------------------------------------------------
; Macro: EXL3_TRELLIS_STEP8_PK — Official exl3_dq.cuh 2-dword (b=LO, a=HI) +
;        Packed FP16 MCG + v_dot2_f32_f16 (<=32 VGPRs)
;   Clobbers v1, v12, v13, v14, v15, v22, v23, v31 (NEVER touches Buf A/B!).
; ----------------------------------------------------------------------------
.macro EXL3_TRELLIS_STEP8_PK dw_b, dw_a, xr0, xr1, xr2, xr3, s2_v, s_kbits, s_mult, s_mask, s_xor
    v_alignbit_b32      v1,  \dw_a, \dw_b, \s2_v    ; lo32 = ((a<<32)|b) >> s2
    v_lshrrev_b32       v12, \s2_v, \dw_a           ; hi32 = a >> s2
    v_cvt_pkrtz_f16_f32 v31, \xr3, \xr2             ; lo=xr3, hi=xr2
    v_cvt_pkrtz_f16_f32 v22, \xr1, \xr0             ; lo=xr1, hi=xr0
    v_mov_b32           v13, 0

    ; m=0 (r3, c1) & m=1 (r2, c1) -> v_dot2_f32_f16 into v17
    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v15, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v23, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_pack_b32_f16      v15, v15, v23
    v_dot2_f32_f16      v17, v15, v31, v17

    ; m=2 (r1, c1) & m=3 (r0, c1) -> v_dot2_f32_f16 into v17
    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v15, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v23, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_pack_b32_f16      v15, v15, v23
    v_dot2_f32_f16      v17, v15, v22, v17

    ; m=4 (r3, c0) & m=5 (r2, c0) -> v_dot2_f32_f16 into v16
    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v15, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v23, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_pack_b32_f16      v15, v15, v23
    v_dot2_f32_f16      v16, v15, v31, v16

    ; m=6 (r1, c0) & m=7 (r0, c0) -> v_dot2_f32_f16 into v16
    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v15, v14, \s_mult, \s_mask, \s_xor
    v_add_nc_u32        v13, \s_kbits, v13

    v_alignbit_b32      v14, v12, v1, v13
    v_and_b32           v14, 0xFFFF, v14
    DECODE_EXL3_MCG_F16 v23, v14, \s_mult, \s_mask, \s_xor

    v_pack_b32_f16      v15, v15, v23
    v_dot2_f32_f16      v16, v15, v22, v16
.endm


; ============================================================================
; 22. exl3_trellis_gemv_top8_pk
;     Packed FP16 v_add_f16_e64 + v_dot2_f32_f16 Batched Top-8 EXL3 GEMV!
;     IDENTICAL 12-dword ABI to exl3_trellis_gemv_top8 (drop-in replacement!).
;     Grid: (N_tiles, 8, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemv_top8_pk
.p2align 8
.type exl3_trellis_gemv_top8_pk,@function

exl3_trellis_gemv_top8_pk:
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Ltop8pk_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ltop8pk_exit

    s_or_b32        s14, s2, s3
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Ltop8pk_direct

    s_lshl_b32      s14, s13, 2
    s_load_dword    s14, s[2:3], s14
    s_waitcnt       lgkmcnt(0)
    s_branch        .Ltop8pk_load_ptr

.Ltop8pk_direct:
    s_mov_b32       s14, s13

.Ltop8pk_load_ptr:
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_waitcnt       lgkmcnt(0)

    s_mul_i32       s14, s13, s11
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    s_mul_i32       s14, s13, s9
    s_lshl_b32      s14, s14, 6
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0

    s_lshl_b32      s14, s10, 3                 ; tile_dwords
    s_lshl_b32      s15, s10, 5                 ; tile_bytes
    s_mul_i32       s20, s9, s15

    s_mul_i32       s16, s12, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    EXL3_DQ_OFFSETS v4, v3, v2, v5, s10, s14

    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 3, v6
    v_add_nc_u32    v8, 32, v6

    s_mov_b32       s16, 0xCBAC1FED
    s_mov_b32       s17, 0x8FFF8FFF
    s_mov_b32       s18, 0x3B603B60

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0

    global_load_dword   v10,      v3, s[0:1] slc
    global_load_dword   v11,      v4, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_mov_b32       s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltop8pk_tail_A

.Ltop8pk_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v24,      v3, s[0:1] slc
    global_load_dword   v25,      v4, s[0:1] slc
    global_load_dwordx2 v[27:28], v6, s[4:5]
    global_load_dwordx2 v[29:30], v8, s[4:5]

    s_waitcnt       vmcnt(4)
    EXL3_TRELLIS_STEP8_PK v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Ltop8pk_tail_B

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v10,      v3, s[0:1] slc
    global_load_dword   v11,      v4, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_waitcnt       vmcnt(4)
    EXL3_TRELLIS_STEP8_PK v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Ltop8pk_pp

.Ltop8pk_tail_A:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8_PK v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18
    s_branch        .Ltop8pk_reduce

.Ltop8pk_tail_B:
    s_waitcnt       vmcnt(0)
    EXL3_TRELLIS_STEP8_PK v24, v25, v27, v28, v29, v30, v2, s10, s16, s17, s18

.Ltop8pk_reduce:
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s21, vcc_lo
    s_cbranch_execz .Ltop8pk_exit

    s_lshl_b32      s22, s12, 6
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, 0

    v_lshrrev_b32   v22, 2, v0
    v_lshlrev_b32   v22, 2, v22
    v_add_nc_u32    v23, 32, v22

    global_store_dword v22, v16, s[6:7]
    global_store_dword v23, v17, s[6:7]

.Ltop8pk_exit:
    s_endpgm


; ============================================================================
; 23. exl3_trellis_gemv_top8_v2
;     Coalesced 1-dword/lane Tile Load -> 256 B LDS + Packed FP16 v_dot2_f32_f16!
;     Eliminates 3x redundant unaligned global_load_ushort per K-tile:
;       - 16/24/32 lanes load the ENTIRE 64B/96B/128B 16x16 tile in ONE
;         128-byte coalesced global_load_dword ... slc!
;       - Ping-pong 2 tiles in 256 B LDS (Buf A at 0..127, Buf B at 128..255)
;         with 3 VMEM loads/K-tile (1 tile dword + 2 x_rot dwordx2 -> vmcnt(3))!
;       - Drop-in ABI replacement for exl3_trellis_gemv_top8_pk (lds_bytes=512).
;
; User SGPRs (12): IDENTICAL to exl3_trellis_gemv_top8_pk!
; Grid: (N_tiles, 8, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 512 B
; ============================================================================
.globl exl3_trellis_gemv_top8_v2
.p2align 8
.type exl3_trellis_gemv_top8_v2,@function

exl3_trellis_gemv_top8_v2:
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lv2_exit
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lv2_exit

    s_or_b32        s14, s2, s3
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Lv2_direct
    s_lshl_b32      s14, s13, 2
    s_load_dword    s14, s[2:3], s14
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lv2_load_ptr
.Lv2_direct:
    s_mov_b32       s14, s13
.Lv2_load_ptr:
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_waitcnt       lgkmcnt(0)

    s_mul_i32       s14, s13, s11
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    s_mul_i32       s14, s13, s9
    s_lshl_b32      s14, s14, 6
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0

    ; tile_words = 16*k_bits, tile_bytes = 32*k_bits, tile_dwords = 8*k_bits (16,24,32)
    s_lshl_b32      s14, s10, 4                 ; tile_words
    s_lshl_b32      s15, s10, 5                 ; tile_bytes
    s_mul_i32       s20, s9, s15                ; k_row_stride_bytes
    s_lshl_b32      s21, s10, 3                 ; tile_dwords (16, 24, or 32)

    s_mul_i32       s16, s12, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Clamped coalesced dword byte offset per lane: min(lane, tile_dwords-1) * 4
    s_sub_u32       s22, s21, 1
    v_min_u32       v7, s22, v0
    v_lshlrev_b32   v7, 2, v7                   ; safe coalesced load & LDS write off (0..124)

    ; Per-lane official exl3_dq.cuh LDS dword read offsets: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    EXL3_DQ_OFFSETS v4, v3, v2, v5, s10, s21

    ; x_rot dwordx2 offsets
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 3, v6
    v_add_nc_u32    v8, 32, v6

    s_mov_b32       s16, 0xCBAC1FED
    s_mov_b32       s17, 0x8FFF8FFF
    s_mov_b32       s18, 0x3B603B60

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0

    ; Prefetch k_tile 0 -> Buf A (v9 = 1 coalesced dword, v[18:21] = x_rot) — ONLY 3 VMEM OPS!
    global_load_dword   v9,       v7, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_mov_b32       s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv2_tail_A

.Lv2_pp:
    ; Issue next k_tile -> Buf B (v24 = 1 coalesced dword, v[27:30] = x_rot) — 3 VMEM OPS!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v24,      v7, s[0:1] slc
    global_load_dwordx2 v[27:28], v6, s[4:5]
    global_load_dwordx2 v[29:30], v8, s[4:5]

    ; Drain Buf A (vmcnt(3)) -> write Buf A tile to LDS[0..127] -> read b,a -> STEP8_PK!
    s_waitcnt       vmcnt(3)
    ds_write_b32    v7, v9
    s_waitcnt       lgkmcnt(0)
    ds_read_b32     v10, v3
    ds_read_b32     v11, v4
    s_waitcnt       lgkmcnt(0)
    EXL3_TRELLIS_STEP8_PK v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv2_tail_B

    ; Issue next k_tile -> Buf A (v9, v[18:21])
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0

    global_load_dword   v9,       v7, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    ; Drain Buf B (vmcnt(3)) -> write Buf B tile to LDS[128..255] -> read b,a -> STEP8_PK!
    s_waitcnt       vmcnt(3)
    ds_write_b32    v7, v24 offset:128
    s_waitcnt       lgkmcnt(0)
    ds_read_b32     v10, v3 offset:128
    ds_read_b32     v11, v4 offset:128
    s_waitcnt       lgkmcnt(0)
    EXL3_TRELLIS_STEP8_PK v10, v11, v27, v28, v29, v30, v2, s10, s16, s17, s18

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lv2_pp

.Lv2_tail_A:
    s_waitcnt       vmcnt(0)
    ds_write_b32    v7, v9
    s_waitcnt       lgkmcnt(0)
    ds_read_b32     v10, v3
    ds_read_b32     v11, v4
    s_waitcnt       lgkmcnt(0)
    EXL3_TRELLIS_STEP8_PK v10, v11, v18, v19, v20, v21, v2, s10, s16, s17, s18
    s_branch        .Lv2_reduce

.Lv2_tail_B:
    s_waitcnt       vmcnt(0)
    ds_write_b32    v7, v24 offset:128
    s_waitcnt       lgkmcnt(0)
    ds_read_b32     v10, v3 offset:128
    ds_read_b32     v11, v4 offset:128
    s_waitcnt       lgkmcnt(0)
    EXL3_TRELLIS_STEP8_PK v10, v11, v27, v28, v29, v30, v2, s10, s16, s17, s18

.Lv2_reduce:
    v_add_f32_dpp   v16, v16, v16 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 row_xmask:2 row_mask:0xf bank_mask:0xf

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Lv2_exit

    s_lshl_b32      s24, s12, 6
    s_add_u32       s6, s6, s24
    s_addc_u32      s7, s7, 0

    v_lshrrev_b32   v22, 2, v0
    v_lshlrev_b32   v22, 2, v22
    v_add_nc_u32    v23, 32, v22

    global_store_dword v22, v16, s[6:7]
    global_store_dword v23, v17, s[6:7]

.Lv2_exit:
    s_endpgm


; ----------------------------------------------------------------------------
; Macro: DECODE_EXL3_MCG_F16_U24 — Full-rate RDNA 2 MCG decode (NO quarter-rate
;        v_mul_lo_u32!): uses 2x full-rate v_mul_u32_u24 + v_lshl_add_u32!
;        Exact: (cw * 0x1FED) + ((cw * 0xCBAC) << 16) == cw * 0xCBAC1FED (mod 2^32)
; ----------------------------------------------------------------------------
.macro DECODE_EXL3_MCG_F16_U24 dst, cw, tmp, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \tmp, \s_lo16, \cw          ; cw * 0x1FED (full-rate 1 cyc)
    v_mul_u32_u24   \dst, \s_hi16, \cw          ; cw * 0xCBAC (full-rate 1 cyc)
    v_lshl_add_u32  \dst, \dst, 16, \tmp        ; exact 32-bit cw * 0xCBAC1FED
    v_and_b32       \dst, \s_mask, \dst
    v_xor_b32       \dst, \s_xor, \dst
    v_pk_add_f16    \dst, \dst, \dst op_sel:[0,1]
.endm

; ----------------------------------------------------------------------------
; Macro: DECODE_EXL3_MCG_H2_U24 — ExLlamaV3 codebook.cuh decode_mcg_product_2
;        + full-rate u24 mul: decodes (cw0, cw1) -> half2(d0, d1) directly via
;        2x v_perm_b32 + 1x v_pk_add_f16!
; ----------------------------------------------------------------------------
.macro DECODE_EXL3_MCG_H2_U24 dst, cw0, cw1, t0, t1, s_lo16, s_hi16, s_mask, s_xor, s_plo, s_phi
    v_mul_u32_u24   \t0,  \s_lo16, \cw0
    v_mul_u32_u24   \dst, \s_hi16, \cw0
    v_lshl_add_u32  \dst, \dst, 16, \t0
    v_mul_u32_u24   \t0,  \s_lo16, \cw1
    v_mul_u32_u24   \t1,  \s_hi16, \cw1
    v_lshl_add_u32  \t1,  \t1, 16, \t0
    v_and_b32       \dst, \s_mask, \dst
    v_and_b32       \t1,  \s_mask, \t1
    v_xor_b32       \dst, \s_xor,  \dst
    v_xor_b32       \t1,  \s_xor,  \t1
    v_perm_b32      \t0,  \t1, \dst, \s_plo
    v_perm_b32      \dst, \t1, \dst, \s_phi
    v_pk_add_f16    \dst, \t0, \dst
.endm

; ----------------------------------------------------------------------------
; Macro: MCG_DOT_U24 — Direct distributed f16vec2 MCG dot (6 VALU ops/weight!)
;        Computes acc += f16(h_lo)*x + f16(h_hi)*x directly via v_dot2_f32_f16
;        using xdup = f16vec2(x, x), eliminating v_perm_b32 & v_pk_add_f16!
; ----------------------------------------------------------------------------
.macro MCG_DOT_U24 acc, cw, xdup, t0, t1, s_lo16, s_hi16, s_mask, s_xor
    v_mul_u32_u24   \t0, \s_lo16, \cw
    v_mul_u32_u24   \t1, \s_hi16, \cw
    v_lshl_add_u32  \t1, \t1, 16, \t0
    v_and_b32       \t1, \s_mask, \t1
    v_xor_b32       \t1, \s_xor,  \t1
    v_dot2_f32_f16  \acc, \t1, \xdup, \acc
.endm

; ----------------------------------------------------------------------------
; Macro: EXL3_STEP8_K2 — Official exl3_dq.cuh zero-LDS K=2 + MCG_DOT_U24
;        Clobbers v1, v10, v11, v13, v14, v15, v22, v23, v25, v31 (<=32 VGPRs!)
; ----------------------------------------------------------------------------
.macro EXL3_STEP8_K2 tdw, xr0, xr1, xr2, xr3
    ds_bpermute_b32     v10, v3, \tdw           ; b = ptr[i2] (LO)
    ds_bpermute_b32     v11, v4, \tdw           ; a = ptr[i0] (HI)
    v_cvt_pkrtz_f16_f32 v22, \xr0, \xr0         ; f16vec2(xr0, xr0)
    v_cvt_pkrtz_f16_f32 v23, \xr1, \xr1         ; f16vec2(xr1, xr1)
    v_cvt_pkrtz_f16_f32 v25, \xr2, \xr2         ; f16vec2(xr2, xr2)
    v_cvt_pkrtz_f16_f32 v31, \xr3, \xr3         ; f16vec2(xr3, xr3)
    s_waitcnt           lgkmcnt(0)
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1, v11, v10, v2        ; lo32 = ((a<<32)|b) >> s2

    v_and_b32           v14, 0xFFFF, v1
    MCG_DOT_U24         v17, v14, v31, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 2, 16
    MCG_DOT_U24         v17, v14, v25, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 4, 16
    MCG_DOT_U24         v17, v14, v23, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 6, 16
    MCG_DOT_U24         v17, v14, v22, v10, v15, s16, s17, s18, s22

    v_bfe_u32           v14, v1, 8, 16
    MCG_DOT_U24         v16, v14, v31, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 10, 16
    MCG_DOT_U24         v16, v14, v25, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 12, 16
    MCG_DOT_U24         v16, v14, v23, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 14, 16
    MCG_DOT_U24         v16, v14, v22, v10, v15, s16, s17, s18, s22
    s_setprio           0
.endm

; ----------------------------------------------------------------------------
; Macro: EXL3_STEP8_K3 — Official exl3_dq.cuh zero-LDS K=3 + MCG_DOT_U24
;        Clobbers v1, v10, v11, v12, v14, v15, v22, v23, v25, v31 (<=32 VGPRs!)
; ----------------------------------------------------------------------------
.macro EXL3_STEP8_K3 tdw, xr0, xr1, xr2, xr3
    ds_bpermute_b32     v10, v3, \tdw           ; b = ptr[i2] (LO)
    ds_bpermute_b32     v11, v4, \tdw           ; a = ptr[i0] (HI)
    v_cvt_pkrtz_f16_f32 v22, \xr0, \xr0
    v_cvt_pkrtz_f16_f32 v23, \xr1, \xr1
    v_cvt_pkrtz_f16_f32 v25, \xr2, \xr2
    v_cvt_pkrtz_f16_f32 v31, \xr3, \xr3
    s_waitcnt           lgkmcnt(0)
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1,  v11, v10, v2       ; lo32 = ((a<<32)|b) >> s2
    v_lshrrev_b32       v12, v2,  v11           ; hi32 = a >> s2

    v_and_b32           v14, 0xFFFF, v1
    MCG_DOT_U24         v17, v14, v31, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 3, 16
    MCG_DOT_U24         v17, v14, v25, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 6, 16
    MCG_DOT_U24         v17, v14, v23, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 9, 16
    MCG_DOT_U24         v17, v14, v22, v10, v15, s16, s17, s18, s22

    v_bfe_u32           v14, v1, 12, 16
    MCG_DOT_U24         v16, v14, v31, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v1, 15, 16
    MCG_DOT_U24         v16, v14, v25, v10, v15, s16, s17, s18, s22
    v_alignbit_b32      v12, v12, v1, 18
    v_and_b32           v14, 0xFFFF, v12
    MCG_DOT_U24         v16, v14, v23, v10, v15, s16, s17, s18, s22
    v_bfe_u32           v14, v12, 3, 16
    MCG_DOT_U24         v16, v14, v22, v10, v15, s16, s17, s18, s22
    s_setprio           0
.endm


.macro EXL3_STEP8_K2_F16_H1 xhi
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1,  v11, v10, v2

    v_and_b32           v13, 0xFFFF, v1
    v_bfe_u32           v29, v1, 2, 16
    v_bfe_u32           v30, v1, 8, 16
    v_bfe_u32           v32, v1, 10, 16
    v_mul_u32_u24       v5, s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      v17, v15, \xhi, v17 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v16, v37, \xhi, v16 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v17, v36, \xhi, v17 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      v16, v38, \xhi, v16 op_sel:[0,0,0] op_sel_hi:[1,0,0]
.endm

.macro EXL3_STEP8_K2_F16_H2 xlo
    v_bfe_u32           v13, v1, 4, 16
    v_bfe_u32           v29, v1, 6, 16
    v_bfe_u32           v30, v1, 12, 16
    v_bfe_u32           v32, v1, 14, 16
    v_mul_u32_u24       v5, s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      v17, v15, \xlo, v17 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v16, v37, \xlo, v16 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v17, v36, \xlo, v17 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      v16, v38, \xlo, v16 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    s_setprio           0
.endm

.macro EXL3_STEP8_K3_F16_H1 xhi
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1,  v11, v10, v2
    v_lshrrev_b32       v12, v2,  v11
    v_alignbit_b32      v12, v12, v1, 18

    v_and_b32           v13, 0xFFFF, v1
    v_bfe_u32           v29, v1, 3, 16
    v_bfe_u32           v30, v1, 12, 16
    v_bfe_u32           v32, v1, 15, 16
    v_mul_u32_u24       v5, s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      v17, v15, \xhi, v17 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v16, v37, \xhi, v16 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v17, v36, \xhi, v17 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      v16, v38, \xhi, v16 op_sel:[0,0,0] op_sel_hi:[1,0,0]
.endm

.macro EXL3_STEP8_K3_F16_H2 xlo
    v_bfe_u32           v13, v1, 6, 16
    v_bfe_u32           v29, v1, 9, 16
    v_and_b32           v30, 0xFFFF, v12
    v_bfe_u32           v32, v12, 3, 16
    v_mul_u32_u24       v5, s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      v17, v15, \xlo, v17 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v16, v37, \xlo, v16 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      v17, v36, \xlo, v17 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      v16, v38, \xlo, v16 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    s_setprio           0
.endm

; ============================================================================
; 24. exl3_trellis_gemv_top8_v3
;     4-Wave/WG (100% Occupancy!) Zero-LDS ds_bpermute + Full-Rate u24 MCG +
;     3-Slot Depth-2 Ring Buffer + Overlapped ds_bpermute (0 lgkmcnt stall!) + slc!
;     - Bit 31 of s10 (k_bits | 0x80000000): x_rot is packed FP16 (2x smaller GL2!)
;     - Supports P3 --turbo-topk sentinel (router_idx[slot] == 0xFFFFFFFF -> exit)
;     - Zero-LDS RDNA 2 DPP16 quad reduction!
;
; User SGPRs (12): IDENTICAL to exl3_trellis_gemv_top8_v2!
; Grid: ((N_tiles + 3) / 4, 8, 1), Block: (128, 1, 1), VGPRs: 40, SGPRs: 32, LDS: 0 B
; ============================================================================
.globl exl3_trellis_gemv_top8_v3
.p2align 8
.type exl3_trellis_gemv_top8_v3,@function

exl3_trellis_gemv_top8_v3:
.Lv3_body:
    ; 4 waves/WG (block_x=128): wave_id = v0 >> 5, lane_id = v0 & 31, n_tile = tgid_x * 4 + wave_id
    v_lshrrev_b32       v1, 5, v0
    v_readfirstlane_b32 s26, v1
    v_and_b32           v0, 31, v0
    s_lshl_b32          s12, s12, 2
    s_add_u32           s12, s12, s26
    s_cmp_lt_u32        s12, s9
    s_cbranch_scc0      .Lv3_exit
    s_cmp_eq_u32        s8, 0
    s_cbranch_scc1      .Lv3_exit

    ; Decode flags in k_bits (s10):
    ;   bit 31 (0x80000000): x_rot is packed FP16 (2x smaller GL2!)
    ;   bit 30 (0x40000000): shared x_rot across all 8 expert slots (x_stride_elems = 0)
    s_lshr_b32      s27, s10, 31
    s_bitcmp1_b32   s10, 30
    s_cselect_b32   s11, 0, s11
    s_and_b32       s10, s10, 0x3FFFFFFF

    s_or_b32        s14, s2, s3
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Lv3_direct
    s_lshl_b32      s14, s13, 2
    s_load_dword    s14, s[2:3], s14
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s14, -1                     ; P3 --turbo-topk sentinel -> instant exit!
    s_cbranch_scc1  .Lv3_exit
    s_branch        .Lv3_load_ptr
.Lv3_direct:
    s_mov_b32       s14, s13
.Lv3_load_ptr:
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[0:1], s[0:1], s14
    s_waitcnt       lgkmcnt(0)

    s_mul_i32       s14, s13, s11
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Lv3_xptr_f16
    s_lshl_b32      s14, s14, 2                 ; FP32 stride * 4
    s_branch        .Lv3_xptr_add
.Lv3_xptr_f16:
    s_lshl_b32      s14, s14, 1                 ; FP16 stride * 2
.Lv3_xptr_add:
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    s_mul_i32       s14, s13, s9
    s_lshl_b32      s14, s14, 6
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0

    ; tile_bytes = 32*k_bits, tile_dwords = 8*k_bits (16 for K=2, 24 for K=3)
    s_lshl_b32      s15, s10, 5                 ; tile_bytes
    s_mul_i32       s20, s9, s15                ; k_row_stride_bytes
    s_lshl_b32      s21, s10, 3                 ; tile_dwords (16 or 24)

    s_mul_i32       s16, s12, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; Clamped coalesced dword byte offset per lane: min(lane, tile_dwords-1) * 4
    s_sub_u32       s14, s21, 1
    v_min_u32       v7, s14, v0
    v_lshlrev_b32   v7, 2, v7

    ; Official exl3_dq.cuh bpermute byte addresses: v3=i2*4 (b/LO), v4=i0*4 (a/HI), v2=s2
    EXL3_DQ_OFFSETS v4, v3, v2, v5, s10, s21

    ; Full-rate u24 MCG constants in SGPRs
    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s22, 0x3B603B60

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0

    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Lv3_f16_entry

    ; x_rot FP32 dwordx2 offsets
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 3, v6
    v_add_nc_u32    v8, 32, v6

    ; Prefetch k_tile 0 -> Buf A (v9, v[18:21]) with slc
    global_load_dword   v9,       v7, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_mov_b32       s19, 1
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lv3_k2_entry

    ; ======================== SPECIALIZED K=3 LOOP ========================
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_k3_tail_A
.Lv3_k3_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v24,      v7, s[0:1] slc
    global_load_dwordx2 v[27:28], v6, s[4:5]
    global_load_dwordx2 v[29:30], v8, s[4:5]

    s_waitcnt       vmcnt(3)
    EXL3_STEP8_K3   v9, v18, v19, v20, v21

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_k3_tail_B

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v9,       v7, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_waitcnt       vmcnt(3)
    EXL3_STEP8_K3   v24, v27, v28, v29, v30

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lv3_k3_pp

.Lv3_k3_tail_A:
    s_waitcnt       vmcnt(0)
    EXL3_STEP8_K3   v9, v18, v19, v20, v21
    s_branch        .Lv3_reduce

.Lv3_k3_tail_B:
    s_waitcnt       vmcnt(0)
    EXL3_STEP8_K3   v24, v27, v28, v29, v30
    s_branch        .Lv3_reduce

    ; ======================== SPECIALIZED K=2 LOOP ========================
.Lv3_k2_entry:
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_k2_tail_A
.Lv3_k2_pp:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v24,      v7, s[0:1] slc
    global_load_dwordx2 v[27:28], v6, s[4:5]
    global_load_dwordx2 v[29:30], v8, s[4:5]

    s_waitcnt       vmcnt(3)
    EXL3_STEP8_K2   v9, v18, v19, v20, v21

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_k2_tail_B

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 64
    s_addc_u32      s5, s5, 0
    global_load_dword   v9,       v7, s[0:1] slc
    global_load_dwordx2 v[18:19], v6, s[4:5]
    global_load_dwordx2 v[20:21], v8, s[4:5]

    s_waitcnt       vmcnt(3)
    EXL3_STEP8_K2   v24, v27, v28, v29, v30

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lv3_k2_pp

.Lv3_k2_tail_A:
    s_waitcnt       vmcnt(0)
    EXL3_STEP8_K2   v9, v18, v19, v20, v21
    s_branch        .Lv3_reduce

.Lv3_k2_tail_B:
    s_waitcnt       vmcnt(0)
    EXL3_STEP8_K2   v24, v27, v28, v29, v30
    s_branch        .Lv3_reduce

    ; ==================== PACKED FP16 x_rot FAST PATH (3-Slot Depth-2 Ring + Zero-Stall bpermute!) ====================
.Lv3_f16_entry:
    v_and_b32       v6, 3, v0
    v_lshlrev_b32   v6, 2, v6                   ; (lane & 3) * 4 B (2 FP16s = r0,r1)
    v_add_nc_u32    v8, 16, v6                  ; 16 + (lane & 3) * 4 B (r2,r3)
    ; Prefetch Tile 0 -> Slot A (v9, v18, v19)
    global_load_dword v9,  v7, s[0:1] slc
    global_load_dword v18, v6, s[4:5]
    global_load_dword v19, v8, s[4:5]
    s_cmp_eq_u32    s10, 2
    s_cbranch_scc1  .Lv3_f16_k2_entry

    ; ---- K=3 FP16 Depth-2 Ring (Slot A=v9/18/19, B=v24/27/28, C=v22/23/25) ----
    s_cmp_gt_u32    s8, 1
    s_cbranch_scc0  .Lv3_f16_k3_only1
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v24, v7, s[0:1] slc
    global_load_dword v27, v6, s[4:5]
    global_load_dword v28, v8, s[4:5]
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    s_mov_b32       s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k3_tail2_AB

.Lv3_f16_k3_ring:
    ; Step A: prefetch next -> Slot C (overlaps bperm A!), compute A, overlap bperm B w/ H2!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v22, v7, s[0:1] slc
    global_load_dword v23, v6, s[4:5]
    global_load_dword v25, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v19
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v24
    ds_bpermute_b32 v11, v4, v24
    EXL3_STEP8_K3_F16_H2 v18
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k3_tail2_BC

    ; Step B: prefetch next -> Slot A, compute B, overlap bperm C w/ H2!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v9,  v7, s[0:1] slc
    global_load_dword v18, v6, s[4:5]
    global_load_dword v19, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v28
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v22
    ds_bpermute_b32 v11, v4, v22
    EXL3_STEP8_K3_F16_H2 v27
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k3_tail2_CA

    ; Step C: prefetch next -> Slot B, compute C, overlap bperm A w/ H2!
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v24, v7, s[0:1] slc
    global_load_dword v27, v6, s[4:5]
    global_load_dword v28, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v25
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    EXL3_STEP8_K3_F16_H2 v23
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lv3_f16_k3_ring

.Lv3_f16_k3_tail2_AB:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v19
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v24
    ds_bpermute_b32 v11, v4, v24
    EXL3_STEP8_K3_F16_H2 v18
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v28
    EXL3_STEP8_K3_F16_H2 v27
    s_branch        .Lv3_reduce

.Lv3_f16_k3_tail2_BC:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v28
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v22
    ds_bpermute_b32 v11, v4, v22
    EXL3_STEP8_K3_F16_H2 v27
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v25
    EXL3_STEP8_K3_F16_H2 v23
    s_branch        .Lv3_reduce

.Lv3_f16_k3_tail2_CA:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v25
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    EXL3_STEP8_K3_F16_H2 v23
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v19
    EXL3_STEP8_K3_F16_H2 v18
    s_branch        .Lv3_reduce

.Lv3_f16_k3_only1:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K3_F16_H1 v19
    EXL3_STEP8_K3_F16_H2 v18
    s_branch        .Lv3_reduce

    ; ---- K=2 FP16 Depth-2 Ring (Slot A=v9/18/19, B=v24/27/28, C=v22/23/25) ----
.Lv3_f16_k2_entry:
    s_cmp_gt_u32    s8, 1
    s_cbranch_scc0  .Lv3_f16_k2_only1
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v24, v7, s[0:1] slc
    global_load_dword v27, v6, s[4:5]
    global_load_dword v28, v8, s[4:5]
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    s_mov_b32       s19, 2
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k2_tail2_AB

.Lv3_f16_k2_ring:
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v22, v7, s[0:1] slc
    global_load_dword v23, v6, s[4:5]
    global_load_dword v25, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v19
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v24
    ds_bpermute_b32 v11, v4, v24
    EXL3_STEP8_K2_F16_H2 v18
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k2_tail2_BC

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v9,  v7, s[0:1] slc
    global_load_dword v18, v6, s[4:5]
    global_load_dword v19, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v28
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v22
    ds_bpermute_b32 v11, v4, v22
    EXL3_STEP8_K2_F16_H2 v27
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Lv3_f16_k2_tail2_CA

    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, 32
    s_addc_u32      s5, s5, 0
    global_load_dword v24, v7, s[0:1] slc
    global_load_dword v27, v6, s[4:5]
    global_load_dword v28, v8, s[4:5]
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v25
    s_waitcnt       vmcnt(3)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    EXL3_STEP8_K2_F16_H2 v23
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc1  .Lv3_f16_k2_ring

.Lv3_f16_k2_tail2_AB:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v19
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v24
    ds_bpermute_b32 v11, v4, v24
    EXL3_STEP8_K2_F16_H2 v18
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v28
    EXL3_STEP8_K2_F16_H2 v27
    s_branch        .Lv3_reduce

.Lv3_f16_k2_tail2_BC:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v28
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v22
    ds_bpermute_b32 v11, v4, v22
    EXL3_STEP8_K2_F16_H2 v27
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v25
    EXL3_STEP8_K2_F16_H2 v23
    s_branch        .Lv3_reduce

.Lv3_f16_k2_tail2_CA:
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v25
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    EXL3_STEP8_K2_F16_H2 v23
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v19
    EXL3_STEP8_K2_F16_H2 v18
    s_branch        .Lv3_reduce

.Lv3_f16_k2_only1:
    s_waitcnt       vmcnt(0)
    ds_bpermute_b32 v10, v3, v9
    ds_bpermute_b32 v11, v4, v9
    s_waitcnt       lgkmcnt(0)
    EXL3_STEP8_K2_F16_H1 v19
    EXL3_STEP8_K2_F16_H2 v18

.Lv3_reduce:
    v_add_f32_dpp   v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

    v_and_b32       v22, 3, v0
    v_cmp_eq_u32    vcc_lo, 0, v22
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Lv3_exit

    s_lshl_b32      s24, s12, 6
    s_add_u32       s6, s6, s24
    s_addc_u32      s7, s7, 0

    v_lshrrev_b32   v22, 2, v0
    v_lshlrev_b32   v22, 2, v22
    v_add_nc_u32    v23, 32, v22

    global_store_dword v22, v16, s[6:7]
    global_store_dword v23, v17, s[6:7]

.Lv3_exit:
    s_endpgm


; ============================================================================
; 25. exl3_h128_svh_reduce8_m
;     Fused Down-Proj Output WHT128 + FP16 svh + Weighted Top-8 Reduce!
;     Replaces exl3_hadamard128_scale_top8 (pre_scale=0) + moe_weighted_reduce8_f32
;     with ONE dispatch and ZERO intermediate 73.7 KB/tok DRAM round-trip!
;       acc[m, i] = (add_to_acc ? acc[m, i] : 0)
;                 + sum_{s=0}^{7} router_w[m, s] * (H128(exp_pre[m, s])[i] * svh[eid(m,s), i])
;
; User SGPRs (12):
;   s[0:1] = exp_pre_va    (FP32[M, 8, D], output of down_proj)
;   s[2:3] = svh_ptrs_va   (uint64_t[128] if router_idx!=0, else uint64_t[8])
;   s[4:5] = router_idx_va (uint32_t[M, 8], or 0 for direct slot indexing)
;   s[6:7] = router_w_va   (FP32[M, 8])
;   s[8:9] = acc_va        (FP32[M, D], output or read-modify-write)
;   s10    = D             (multiple of 128, e.g. 2304)
;   s11    = add_to_acc    (1 = acc += sum, 0 = acc = sum)
; System SGPRs (needs_tgid_y=true):
;   s12    = tgid_x        (128-element block 0..D/128-1)
;   s13    = tgid_y        (token m 0..M-1)
; Launch: vgprs=32, sgprs=32, user_sgprs=12, lds_bytes=0, needs_tgid_y=true,
;         grid=(D / 128, M, 1), block=(32, 1, 1)
; ============================================================================
.globl exl3_h128_svh_reduce8_m
.p2align 8
.type exl3_h128_svh_reduce8_m,@function

exl3_h128_svh_reduce8_m:
    s_lshr_b32      s14, s10, 7                 ; num_blocks = D / 128
    s_cmp_lt_u32    s12, s14
    s_cbranch_scc0  .Lhred_exit

    ; 8-wave parallel WG (block_x=256): wave_id (s22 = 0..7) owns expert slot 0..7!
    v_lshrrev_b32   v21, 5, v0
    v_readfirstlane_b32 s22, v21                ; slot = wave_id (0..7)
    v_and_b32       v0, 31, v0                  ; lane_id (0..31)

    ; Advance pointers for token m = s13 and block = s12
    s_mul_i32       s14, s13, s10
    s_lshl_b32      s15, s14, 5                 ; m * D * 32 B
    s_add_u32       s0, s0, s15
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s15, s14, 2                 ; m * D * 4 B
    s_lshl_b32      s16, s12, 9                 ; block * 512 B
    s_add_u32       s15, s15, s16
    s_add_u32       s8, s8, s15
    s_addc_u32      s9, s9, 0
    ; exp_pre += block * 512 B + slot * (D * 4 B)
    s_lshl_b32      s17, s10, 2                 ; D * 4 B
    s_mul_i32       s15, s22, s17
    s_add_u32       s16, s16, s15
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0

    ; router_idx/w += m * 32 B
    s_lshl_b32      s15, s13, 5
    s_or_b32        s16, s4, s5
    s_cmp_eq_u32    s16, 0
    s_cbranch_scc1  .Lhred_rw_adv
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
.Lhred_rw_adv:
    s_add_u32       s6, s6, s15
    s_addc_u32      s7, s7, 0

    ; Offsets for lane+{0,32,64,96}
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B
    v_add_nc_u32    v2, 128, v1
    v_add_nc_u32    v3, 256, v1
    v_add_nc_u32    v12, 384, v1

    v_lshlrev_b32   v13, 1, v0                  ; lane * 2 B (FP16 svh)
    v_add_nc_u32    v14, 64,  v13
    v_add_nc_u32    v15, 128, v13
    v_add_nc_u32    v16, 192, v13

    s_lshl_b32      s18, s12, 8                 ; svh_block_off = block * 256 B
    s_mov_b32       s19, 0x76543210
    s_mov_b32       s20, 0xFEDCBA98
    s_mov_b32       s21, 0x3DB504F3             ; 1/sqrt(128)

    ; Load router_w[slot] into s23 and eid into s26
    s_lshl_b32      s26, s22, 2
    s_load_dword    s23, s[6:7], s26            ; router_w[slot]
    s_or_b32        s27, s4, s5
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc1  .Lhred_direct_eid
    s_load_dword    s26, s[4:5], s26            ; eid = router_idx[slot]
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s26, -1                     ; P3 --turbo-topk sentinel -> write 0 to LDS!
    s_cbranch_scc1  .Lhred_slot_zero
    s_branch        .Lhred_load_svh
.Lhred_direct_eid:
    s_mov_b32       s26, s22
.Lhred_load_svh:
    s_lshl_b32      s26, s26, 3                 ; eid * 8 B
    s_load_dwordx2  s[24:25], s[2:3], s26
    ; Issue exp_pre[slot] loads in parallel with svh_ptr SMEM load!
    global_load_dword v4, v1,  s[0:1]
    global_load_dword v5, v2,  s[0:1]
    global_load_dword v6, v3,  s[0:1]
    global_load_dword v7, v12, s[0:1]
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s24, s24, s18               ; svh_ptr + block * 256 B
    s_addc_u32      s25, s25, 0
    global_load_ushort v8,  v13, s[24:25]
    global_load_ushort v9,  v14, s[24:25]
    global_load_ushort v10, v15, s[24:25]
    global_load_ushort v11, v16, s[24:25]
    s_waitcnt       vmcnt(0)

    ; Batched 4-way WHT128 on v4..v7
    .irp stg, 0,1,2,3
        v_lshlrev_b32   v21, (31 - \stg), v0
        v_and_b32       v21, 0x80000000, v21
        v_xor_b32       v17, v4, v21
        v_xor_b32       v18, v5, v21
        v_xor_b32       v19, v6, v21
        v_xor_b32       v20, v7, v21
        .if \stg == 0
            v_add_f32_dpp v4, v4, v17 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:1 row_mask:0xf bank_mask:0xf
        .elseif \stg == 1
            v_add_f32_dpp v4, v4, v17 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:2 row_mask:0xf bank_mask:0xf
        .elseif \stg == 2
            v_add_f32_dpp v4, v4, v17 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:4 row_mask:0xf bank_mask:0xf
        .else
            v_add_f32_dpp v4, v4, v17 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v5, v5, v18 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v6, v6, v19 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp v7, v7, v20 row_xmask:8 row_mask:0xf bank_mask:0xf
        .endif
    .endr

    v_lshlrev_b32   v21, 27, v0
    v_and_b32       v21, 0x80000000, v21
    v_permlanex16_b32 v17, v4, s19, s20
    v_permlanex16_b32 v18, v5, s19, s20
    v_permlanex16_b32 v19, v6, s19, s20
    v_permlanex16_b32 v20, v7, s19, s20
    v_xor_b32       v4, v4, v21
    v_xor_b32       v5, v5, v21
    v_xor_b32       v6, v6, v21
    v_xor_b32       v7, v7, v21
    v_add_f32       v4, v4, v17
    v_add_f32       v5, v5, v18
    v_add_f32       v6, v6, v19
    v_add_f32       v7, v7, v20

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

    ; Scale by (1/sqrt(128)) * svh * router_w[slot]
    v_cvt_f32_f16   v8,  v8
    v_cvt_f32_f16   v9,  v9
    v_cvt_f32_f16   v10, v10
    v_cvt_f32_f16   v11, v11
    v_mul_f32       v4, s21, v4
    v_mul_f32       v5, s21, v5
    v_mul_f32       v6, s21, v6
    v_mul_f32       v7, s21, v7
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11
    v_mul_f32       v4, s23, v4
    v_mul_f32       v5, s23, v5
    v_mul_f32       v6, s23, v6
    v_mul_f32       v7, s23, v7
    s_branch        .Lhred_lds_wr

.Lhred_slot_zero:
    v_mov_b32       v4, 0
    v_mov_b32       v5, 0
    v_mov_b32       v6, 0
    v_mov_b32       v7, 0

.Lhred_lds_wr:
    ; Write 128 floats for this slot into LDS[slot * 512 + {0,128,256,384} + lane*4]
    s_lshl_b32      s15, s22, 9                 ; slot * 512 B
    v_add_nc_u32    v22, s15, v1
    ds_write_b32    v22, v4 offset:0
    ds_write_b32    v22, v5 offset:128
    ds_write_b32    v22, v6 offset:256
    ds_write_b32    v22, v7 offset:384
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Waves 0..3 each reduce 1 quarter (32 elems) across all 8 slots in parallel!
    s_cmp_lt_u32    s22, 4
    s_cbranch_scc0  .Lhred_exit
    s_lshl_b32      s15, s22, 7                 ; q * 128 B
    v_add_nc_u32    v21, s15, v1                ; q * 128 + lane * 4 B

    ; Issue optional acc read in parallel with 8 conflict-free LDS slot reads!
    v_mov_b32       v24, 0
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lhred_lds_rd
    global_load_dword v24, v21, s[8:9]
.Lhred_lds_rd:
    ds_read_b32     v4,  v21 offset:0
    ds_read_b32     v5,  v21 offset:512
    ds_read_b32     v6,  v21 offset:1024
    ds_read_b32     v7,  v21 offset:1536
    ds_read_b32     v8,  v21 offset:2048
    ds_read_b32     v9,  v21 offset:2560
    ds_read_b32     v10, v21 offset:3072
    ds_read_b32     v11, v21 offset:3584
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_add_f32       v24, v24, v4
    v_add_f32       v24, v24, v5
    v_add_f32       v24, v24, v6
    v_add_f32       v24, v24, v7
    v_add_f32       v24, v24, v8
    v_add_f32       v24, v24, v9
    v_add_f32       v24, v24, v10
    v_add_f32       v24, v24, v11

    global_store_dword v21, v24, s[8:9]

.Lhred_exit:
    s_endpgm


; ============================================================================
; 13. LUT3 2D-16pos Pair-LUT Shared LDS Initializer Macro (256 B LDS!)
;     Populates LDS[0..255] with 64 signed fp16x2 weight pairs:
;       idx = (s1 << 5) | (s0 << 4) | c  (c in 0..15, s0/s1 in 0..1)
;       lds[idx*4] = cb_fp16x2[c] ^ (s0 << 15) ^ (s1 << 31)
;     Requires: block_x == 128 (4 waves), v0 = flat tid (0..127), lds >= 256 B.
;     All 4 waves MUST enter uniformly (runs two s_barriers).
;     Clobbers: v4..v7, v20..v23, s14.
; ============================================================================
.macro LUT3_INIT_LDS_64
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    v_mov_b32       v20, 0
    v_mov_b32       v4, 0x338A3417              ; [0] (0.2556, 0.2356)
    v_mov_b32       v5, 0x3B1F32BC              ; [1] (0.2104, 0.8901)
    v_mov_b32       v6, 0x3E3C34B6              ; [2] (0.2944, 1.5586)
    v_mov_b32       v7, 0x40BA357E              ; [3] (0.3433, 2.3633)
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x32223B9F              ; [4] (0.9526, 0.1917)
    v_mov_b32       v5, 0x38D13913              ; [5] (0.6343, 0.6021)
    v_mov_b32       v6, 0x3CC63A2D              ; [6] (0.7720, 1.1934)
    v_mov_b32       v7, 0x3FDA3BF5              ; [7] (0.9946, 1.9629)
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x341E3F0A              ; [8] (1.7598, 0.2573)
    v_mov_b32       v5, 0x39943D07              ; [9] (1.2568, 0.6973)
    v_mov_b32       v6, 0x3D6A3DCC              ; [10] (1.4492, 1.3535)
    v_mov_b32       v7, 0x42383BC7              ; [11] (0.9722, 3.1094)
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x36A64194              ; [12] (2.7891, 0.4155)
    v_mov_b32       v5, 0x3B3F4002              ; [13] (2.0039, 0.9058)
    v_mov_b32       v6, 0x3E03417E              ; [14] (2.7461, 1.5029)
    v_mov_b32       v7, 0x40613FCE              ; [15] (1.9512, 2.1895)
    ds_write_b128   v20, v[4:7] offset:48
    s_or_b32        exec_lo, exec_lo, s14
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Expand 16 positive pairs -> 64 signed pairs in LDS[0..255] (threads 16..63)
    v_cmp_lt_u32    vcc_lo, v0, 64
    s_and_saveexec_b32 s14, vcc_lo
    v_and_b32       v20, 15, v0
    v_lshlrev_b32   v20, 2, v20                 ; (tid & 15) * 4
    ds_read_b32     v21, v20
    v_and_b32       v22, 16, v0
    v_lshlrev_b32   v22, 11, v22                ; s0 << 15 (0x00008000)
    v_and_b32       v23, 32, v0
    v_lshlrev_b32   v23, 26, v23                ; s1 << 31 (0x80000000)
    v_or_b32        v22, v22, v23
    v_lshlrev_b32   v20, 2, v0                  ; tid * 4
    s_waitcnt       lgkmcnt(0)
    v_xor_b32       v21, v21, v22
    ds_write_b32    v20, v21
    s_or_b32        exec_lo, exec_lo, s14
    s_waitcnt       lgkmcnt(0)
    s_barrier
.endm


; ============================================================================
; 14. exl3_k3_repack_lut3_inplace — On-GPU In-Place K=3 EXL3 -> 3.0-bpw LUT3
;     Repacks every 96-byte 16x16 K=3 tile IN-PLACE (+0 B RAM!) into 32 lanes
;     x 24 bits (4x 6-bit 2D-16pos pair indices along K per lane).
;
; User SGPR ABI (4):
;   s[0:1] = trellis_ptrs_va (uint64_t[num_experts] in writable GTT!)
;   s2     = n_tiles_total   (K_tiles * N_tiles)
;   s3     = num_experts     (e.g. 128)
; System SGPRs: s4 = tgid_x (tile_idx), s5 = tgid_y (expert_id)
; Grid: (n_tiles_total, num_experts, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 1280 B
; ============================================================================
.globl exl3_k3_repack_lut3_inplace
.p2align 8
.type exl3_k3_repack_lut3_inplace,@function

.macro LUT3_REPACK_DECODE_STORE cw_reg, row_add, col_add
    v_mul_u32_u24   v14, s16, \cw_reg
    v_mul_u32_u24   v15, s17, \cw_reg
    v_lshl_add_u32  v15, v15, 16, v14
    v_and_b32       v15, s18, v15
    v_xor_b32       v15, s19, v15
    v_and_b32       v14, 0xFFFF, v15
    v_lshrrev_b32   v15, 16, v15
    v_cvt_f32_f16   v14, v14
    v_cvt_f32_f16   v15, v15
    v_add_f32       v14, v14, v15
    ; r = (t & 3)*2 + row_add, c = (t >> 2) + col_add
    ; lds_off = 128 + (r * 16 + c) * 4 = 128 + r * 64 + c * 4
    v_add_nc_u32    v15, \row_add, v2           ; r
    v_lshlrev_b32   v15, 6, v15                 ; r * 64
    v_add_nc_u32    v15, v15, v3                ; + (t >> 2) * 4
    ds_write_b32    v15, v14 offset:(128 + \col_add * 4)
.endm

exl3_k3_repack_lut3_inplace:
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc0  .Lrp_exit
    s_cmp_lt_u32    s5, s3
    s_cbranch_scc0  .Lrp_exit

    s_lshl_b32      s8, s5, 3
    s_load_dwordx2  s[6:7], s[0:1], s8          ; expert trellis base ptr
    s_waitcnt       lgkmcnt(0)
    s_or_b32        s8, s6, s7
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lrp_exit

    ; tile_va = base + tile_idx * 96 (64-bit)
    s_mov_b32       s8, 96
    s_mul_i32       s9,  s4, s8
    s_mul_hi_u32    s10, s4, s8
    s_add_u32       s6,  s6, s9
    s_addc_u32      s7,  s7, s10

    ; Step A: Read 24 original K=3 dwords into LDS[0..95] (lanes 0..23)
    v_lshlrev_b32   v1, 2, v0
    v_cmp_lt_u32    vcc_lo, v0, 24
    s_and_saveexec_b32 s11, vcc_lo
    global_load_dword v4, v1, s[6:7]
    s_waitcnt       vmcnt(0)
    ds_write_b32    v1, v4
    s_or_b32        exec_lo, exec_lo, s11
    s_waitcnt       lgkmcnt(0)

    ; Step B: Decode 256 EXL3 K=3 weights -> LDS[128..1151] as w_f32[16][16]
    ; Exact K=3 indices: b0 = t*24 + 755, b2 = t*24 + 792
    v_mul_u32_u24   v5, 24, v0
    v_add_nc_u32    v6, 755, v5                 ; b0
    v_lshrrev_b32   v6, 5, v6                   ; b0 >> 5 in [23..46]
    v_sub_nc_u32    v7, v6, 24
    v_cmp_ge_u32    vcc_lo, v6, 24
    v_cndmask_b32   v6, v6, v7, vcc_lo          ; i0 = (b0 >> 5) % 24
    v_lshlrev_b32   v6, 2, v6                   ; i0 * 4

    v_add_nc_u32    v7, 791, v5                 ; b2 - 1
    v_lshrrev_b32   v7, 5, v7                   ; (b2 - 1) >> 5 in [24..47]
    v_sub_nc_u32    v7, v7, 24                  ; i2 in [0..23]
    v_lshlrev_b32   v7, 2, v7                   ; i2 * 4

    v_add_nc_u32    v8, 792, v5                 ; b2
    v_sub_nc_u32    v8, 0, v8
    v_and_b32       v8, 31, v8                  ; s2 = (-b2) & 31

    ds_read_b32     v10, v7                     ; b = raw[i2]
    ds_read_b32     v11, v6                     ; a = raw[i0]
    s_waitcnt       lgkmcnt(0)

    v_alignbit_b32  v9,  v11, v10, v8           ; lo32
    v_lshrrev_b32   v12, v8,  v11               ; hi32
    v_alignbit_b32  v12, v12, v9, 18            ; hi18

    ; Precompute v2 = (t & 3) * 2, v3 = (t >> 2) * 4
    v_and_b32       v2, 3, v0
    v_lshlrev_b32   v2, 1, v2
    v_lshrrev_b32   v3, 2, v0
    v_lshlrev_b32   v3, 2, v3

    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s19, 0x3B603B60

    ; di=0 (col_add=8): m=0..3 -> drs={9, 8, 1, 0}
    v_and_b32       v13, 0xFFFF, v9
    LUT3_REPACK_DECODE_STORE v13, 9, 8
    v_bfe_u32       v13, v9, 3, 16
    LUT3_REPACK_DECODE_STORE v13, 8, 8
    v_bfe_u32       v13, v9, 6, 16
    LUT3_REPACK_DECODE_STORE v13, 1, 8
    v_bfe_u32       v13, v9, 9, 16
    LUT3_REPACK_DECODE_STORE v13, 0, 8

    ; di=1 (col_add=0): m=4..7 -> drs={9, 8, 1, 0}
    v_bfe_u32       v13, v9, 12, 16
    LUT3_REPACK_DECODE_STORE v13, 9, 0
    v_bfe_u32       v13, v9, 15, 16
    LUT3_REPACK_DECODE_STORE v13, 8, 0
    v_and_b32       v13, 0xFFFF, v12
    LUT3_REPACK_DECODE_STORE v13, 1, 0
    v_bfe_u32       v13, v12, 3, 16
    LUT3_REPACK_DECODE_STORE v13, 0, 0
    s_waitcnt       lgkmcnt(0)

    ; Step C: Write 16 positive-quadrant FP32 centroids into LDS[1152..1279]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s11, vcc_lo
    v_mov_b32       v20, 1152
    v_mov_b32       v4, 0x3E82E000              ; [0] x
    v_mov_b32       v5, 0x3E714000              ; [0] y
    v_mov_b32       v6, 0x3E578000              ; [1] x
    v_mov_b32       v7, 0x3F63E000              ; [1] y
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x3E96C000              ; [2] x
    v_mov_b32       v5, 0x3FC78000              ; [2] y
    v_mov_b32       v6, 0x3EAFC000              ; [3] x
    v_mov_b32       v7, 0x40174000              ; [3] y
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x3F73E000              ; [4] x
    v_mov_b32       v5, 0x3E444000              ; [4] y
    v_mov_b32       v6, 0x3F226000              ; [5] x
    v_mov_b32       v7, 0x3F1A2000              ; [5] y
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x3F45A000              ; [6] x
    v_mov_b32       v5, 0x3F98C000              ; [6] y
    v_mov_b32       v6, 0x3F7EA000              ; [7] x
    v_mov_b32       v7, 0x3FFB4000              ; [7] y
    ds_write_b128   v20, v[4:7] offset:48
    v_mov_b32       v4, 0x3FE14000              ; [8] x
    v_mov_b32       v5, 0x3E83C000              ; [8] y
    v_mov_b32       v6, 0x3FA0E000              ; [9] x
    v_mov_b32       v7, 0x3F328000              ; [9] y
    ds_write_b128   v20, v[4:7] offset:64
    v_mov_b32       v4, 0x3FB98000              ; [10] x
    v_mov_b32       v5, 0x3FAD4000              ; [10] y
    v_mov_b32       v6, 0x3F78E000              ; [11] x
    v_mov_b32       v7, 0x40470000              ; [11] y
    ds_write_b128   v20, v[4:7] offset:80
    v_mov_b32       v4, 0x40328000              ; [12] x
    v_mov_b32       v5, 0x3ED4C000              ; [12] y
    v_mov_b32       v6, 0x40004000              ; [13] x
    v_mov_b32       v7, 0x3F67E000              ; [13] y
    ds_write_b128   v20, v[4:7] offset:96
    v_mov_b32       v4, 0x402FC000              ; [14] x
    v_mov_b32       v5, 0x3FC06000              ; [14] y
    v_mov_b32       v6, 0x3FF9C000              ; [15] x
    v_mov_b32       v7, 0x400C2000              ; [15] y
    ds_write_b128   v20, v[4:7] offset:112
    s_or_b32        exec_lo, exec_lo, s11
    s_waitcnt       lgkmcnt(0)

    ; Step D: Lane t -> cn = t & 15, kh = t >> 4 (k_base = kh * 8)
    ; Quantize 4 K-pairs p=0..3 -> 24-bit v20 (4 x 6-bit indices)
    v_and_b32       v2, 15, v0                  ; cn
    v_lshrrev_b32   v3, 4, v0                   ; kh (0 or 1)
    v_lshlrev_b32   v3, 9, v3                   ; kh * 8 * 64 B (512 B)
    v_lshlrev_b32   v2, 2, v2                   ; cn * 4 B
    v_add_nc_u32    v2, v2, v3                  ; base offset into w_f32 (without +128)

    v_mov_b32       v20, 0                      ; packed 24-bit v_bits
    s_mov_b32       s12, 0                      ; p_shift = 0, 6, 12, 18
.Lrp_pair_loop:
    ds_read_b32     v4, v2 offset:128           ; w0 = w[2p, cn]
    ds_read_b32     v5, v2 offset:192           ; w1 = w[2p+1, cn]
    s_waitcnt       lgkmcnt(0)

    ; Sign bits: ((w0 >> 31) << 4) | ((w1 >> 31) << 5)
    v_lshrrev_b32   v6, 31, v4
    v_lshlrev_b32   v6, 4, v6
    v_lshrrev_b32   v7, 31, v5
    v_lshlrev_b32   v7, 5, v7
    v_or_b32        v21, v6, v7                 ; sign_bits in [4..5]

    v_and_b32       v4, 0x7FFFFFFF, v4          ; |w0|
    v_and_b32       v5, 0x7FFFFFFF, v5          ; |w1|

    v_mov_b32       v22, 0x7F7FFFFF             ; best_d = FLT_MAX
    v_mov_b32       v23, 0                      ; best_c = 0
    s_mov_b32       s13, 0                      ; ci = 0..15
.Lrp_cb_loop:
    s_lshl_b32      s14, s13, 3                 ; ci * 8 B
    s_add_u32       s14, s14, 1152
    v_mov_b32       v8, s14
    ds_read_b64     v[10:11], v8
    s_waitcnt       lgkmcnt(0)
    v_sub_f32       v10, v4, v10
    v_sub_f32       v11, v5, v11
    v_mul_f32       v10, v10, v10
    v_fma_f32       v10, v11, v11, v10          ; d = dx^2 + dy^2
    v_cmp_lt_f32    vcc_lo, v10, v22
    v_cndmask_b32   v22, v22, v10, vcc_lo
    v_mov_b32       v12, s13
    v_cndmask_b32   v23, v23, v12, vcc_lo
    s_add_u32       s13, s13, 1
    s_cmp_lt_u32    s13, 16
    s_cbranch_scc1  .Lrp_cb_loop

    v_or_b32        v23, v23, v21               ; 6-bit idx
    v_lshlrev_b32   v23, s12, v23
    v_or_b32        v20, v20, v23

    v_add_nc_u32    v2, 128, v2                 ; next K pair (+2 rows * 64 B)
    s_add_u32       s12, s12, 6
    s_cmp_lt_u32    s12, 24
    s_cbranch_scc1  .Lrp_pair_loop

    ; Step E: Pack 32 x 24 bits -> 24 dwords via LDS[0..127] and store IN-PLACE!
    ds_write_b32    v1, v20
    s_waitcnt       lgkmcnt(0)

    v_lshrrev_b32   v2, 2, v0                   ; q = lane >> 2 (0..7)
    v_and_b32       v3, 3, v0                   ; r = lane & 3 (0..3)
    v_lshlrev_b32   v4, 4, v2                   ; q * 16 B
    ds_read_b128    v[8:11], v4                 ; b0=v8, b1=v9, b2=v10, b3=v11
    s_waitcnt       lgkmcnt(0)

    ; r==0: (b0 & 0xFFFFFF) | (b1 << 24)
    v_and_b32       v12, 0x00FFFFFF, v8
    v_lshlrev_b32   v13, 24, v9
    v_or_b32        v12, v12, v13               ; dw0
    ; r==1: ((b1 >> 8) & 0xFFFF) | (b2 << 16)
    v_lshrrev_b32   v14, 8, v9
    v_and_b32       v14, 0x0000FFFF, v14
    v_lshlrev_b32   v15, 16, v10
    v_or_b32        v14, v14, v15               ; dw1
    ; r==2: ((b2 >> 16) & 0xFF) | (b3 << 8)
    v_lshrrev_b32   v16, 16, v10
    v_and_b32       v16, 0x000000FF, v16
    v_lshlrev_b32   v17, 8, v11
    v_or_b32        v16, v16, v17               ; dw2

    v_cmp_eq_u32    vcc_lo, 1, v3
    v_cndmask_b32   v12, v12, v14, vcc_lo
    v_cmp_eq_u32    vcc_lo, 2, v3
    v_cndmask_b32   v12, v12, v16, vcc_lo

    ; out_off = (q * 3 + r) * 4 = q * 12 + r * 4 (only lanes with r < 3 store!)
    v_mul_u32_u24   v5, 12, v2
    v_lshlrev_b32   v6, 2, v3
    v_add_nc_u32    v5, v5, v6
    v_cmp_lt_u32    vcc_lo, v3, 3
    s_and_saveexec_b32 s11, vcc_lo
    global_store_dword v5, v12, s[6:7]
    s_or_b32        exec_lo, exec_lo, s11

.Lrp_exit:
    s_endpgm


; ============================================================================
; 15. exl3_lut3_gemv_top8 — Ultra-Fast M=1 3.0-bpw 2D Pair-LUT Top-8 MoE GEMV
;     4-wave WG (block=128, 4 N-tiles/WG), 256 B LDS 64-entry fp16x2 LUT,
;     3-slot depth-2 pipelined ring with slc, ONLY 14 VALU cycles/tile (4.1x
;     fewer VALU ops than exact EXL3 MCG -> 100% LPDDR5 memory-BW bound!).
;     IDENTICAL 12-SGPR ABI to exl3_trellis_gemv_top8_v3 (bit30 shared x_rot).
;
; User SGPR ABI (12):
;   s[0:1] = trellis_ptrs_va (uint64_t[128] repacked LUT3 pointers)
;   s[2:3] = router_idx_va   (uint32_t[8], sentinel 0xFFFFFFFF -> exit)
;   s[4:5] = x_f16_ptr       (FP16[8, x_stride] or shared FP16[1, K] if bit30)
;   s[6:7] = y_f32_ptr       (FP32[8, N])
;   s8     = K_tiles         (K / 16)
;   s9     = N_tiles         (N / 16)
;   s10    = flags           (bit30=shared x_rot, bit31=FP16 X)
;   s11    = x_stride        (ignored when bit30 set)
; System SGPRs: s12 = tgid_x, s13 = tgid_y (slot 0..7)
; Grid: ((N_tiles+3)/4, 8, 1), Block: (128, 1, 1), VGPRs: 32, SGPRs: 40, LDS: 256 B
; ============================================================================
.globl exl3_lut3_gemv_top8
.p2align 8
.type exl3_lut3_gemv_top8,@function

.macro LUT3_ISSUE_LOAD w_dst, x_dst
    global_load_dword   \w_dst, v1, s[16:17] slc
    global_load_dwordx4 \x_dst, v3, s[18:19]
    s_add_u32           s16, s16, s24
    s_addc_u32          s17, s17, 0
    s_add_u32           s18, s18, 32
    s_addc_u32          s19, s19, 0
.endm

.macro LUT3_STEP w_reg, x0, x1, x2, x3
    v_mov_b32_dpp       v20, \w_reg quad_perm:[0,0,1,2]
    v_alignbit_b32      v21, \w_reg, v20, v2
    v_lshlrev_b32       v22, 2,  v21
    v_and_b32           v22, 0xFC, v22
    v_lshrrev_b32       v23, 4,  v21
    v_and_b32           v23, 0xFC, v23
    v_lshrrev_b32       v24, 10, v21
    v_and_b32           v24, 0xFC, v24
    v_lshrrev_b32       v25, 16, v21
    v_and_b32           v25, 0xFC, v25
    ds_read_b32         v22, v22
    ds_read_b32         v23, v23
    ds_read_b32         v24, v24
    ds_read_b32         v25, v25
    s_waitcnt           lgkmcnt(2)
    v_dot2_f32_f16      v4, v22, \x0, v4
    v_dot2_f32_f16      v4, v23, \x1, v4
    s_waitcnt           lgkmcnt(0)
    v_dot2_f32_f16      v4, v24, \x2, v4
    v_dot2_f32_f16      v4, v25, \x3, v4
.endm

exl3_lut3_gemv_top8:
.Llut3v_body:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llut3v_exit

    ; Uniform sentinel slot check (tgid_y is uniform across all 4 waves!)
    s_lshl_b32      s14, s13, 2
    s_load_dword    s15, s[2:3], s14            ; expert_id = router_idx[slot]
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0xFFFFFFFF
    s_cbranch_scc1  .Llut3v_exit

    ; Populate 256 B LDS 64-entry signed fp16x2 LUT (all 4 waves participate!)
    LUT3_INIT_LDS_64

    ; Extract wave_id (s20) and local lane_id (v0)
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s20, v20
    v_and_b32       v0, 31, v0

    ; nt = tgid_x * 4 + wave_id
    s_lshl_b32      s21, s12, 2
    s_add_u32       s21, s21, s20
    s_cmp_lt_u32    s21, s9
    s_cbranch_scc0  .Llut3v_exit

    ; Load expert weight base ptr + advance to nt * 96 B
    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[16:17], s[0:1], s15
    s_waitcnt       lgkmcnt(0)
    s_mul_i32       s22, s21, 96
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0

    ; stride_k = N_tiles * 96 B
    s_mul_i32       s24, s9, 96

    ; x_ptr = x_f16_ptr + (bit30 ? 0 : slot * x_stride * 2 B)
    s_mov_b64       s[18:19], s[4:5]
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc1  .Llut3v_x_shared
    s_mul_i32       s22, s13, s11
    s_lshl_b32      s22, s22, 1
    s_add_u32       s18, s18, s22
    s_addc_u32      s19, s19, 0
.Llut3v_x_shared:

    ; y_ptr = y_f32_ptr + (slot * N + nt * 16) * 4 B
    s_lshl_b32      s22, s9, 4                  ; N = N_tiles * 16
    s_mul_i32       s22, s13, s22               ; slot * N
    s_lshl_b32      s23, s21, 4                 ; nt * 16
    s_add_u32       s22, s22, s23
    s_lshl_b32      s22, s22, 2
    s_add_u32       s6,  s6,  s22
    s_addc_u32      s7,  s7,  0

    ; Per-lane address & shift constants:
    ;   v1 = q*12 + min(r, 2)*4  (aligned 96-B load offsets)
    ;   v2 = ((-r) << 3) & 31    (0, 24, 16, 8)
    ;   v3 = (lane >> 4) * 16    (0 for lanes 0..15, 16 for lanes 16..31)
    v_lshrrev_b32   v20, 2, v0                  ; q
    v_and_b32       v21, 3, v0                  ; r
    v_min_u32       v22, 2, v21                 ; min(r, 2)
    v_mul_u32_u24   v1, 12, v20
    v_lshl_add_u32  v1, v22, 2, v1
    v_sub_nc_u32    v2, 0, v21
    v_lshlrev_b32   v2, 3, v2
    v_and_b32       v2, 31, v2
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3
    v_mov_b32       v4, 0                       ; FP32 accumulator

    s_cmp_lt_u32    s8, 3
    s_cbranch_scc1  .Llut3v_small_k

    ; 3-slot depth-2 pipelined ring prologue (6 VMEM loads in flight!)
    LUT3_ISSUE_LOAD v5, v[8:11]
    LUT3_ISSUE_LOAD v6, v[12:15]
    LUT3_ISSUE_LOAD v7, v[16:19]
    s_sub_u32       s25, s8, 3                  ; remaining loads to issue

    s_cmp_lt_u32    s25, 3
    s_cbranch_scc1  .Llut3v_rem
.Llut3v_ring3:
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v5, v8,  v9,  v10, v11
    LUT3_ISSUE_LOAD v5, v[8:11]

    s_waitcnt       vmcnt(4)
    LUT3_STEP       v6, v12, v13, v14, v15
    LUT3_ISSUE_LOAD v6, v[12:15]

    s_waitcnt       vmcnt(4)
    LUT3_STEP       v7, v16, v17, v18, v19
    LUT3_ISSUE_LOAD v7, v[16:19]

    s_sub_u32       s25, s25, 3
    s_cmp_ge_u32    s25, 3
    s_cbranch_scc1  .Llut3v_ring3

.Llut3v_rem:
    ; Handle s25 in {0, 1, 2} then drain final 3 in-flight slots
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Llut3v_drain012
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v5, v8,  v9,  v10, v11
    LUT3_ISSUE_LOAD v5, v[8:11]
    s_cmp_eq_u32    s25, 1
    s_cbranch_scc1  .Llut3v_drain120
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v6, v12, v13, v14, v15
    LUT3_ISSUE_LOAD v6, v[12:15]
    ; Drain 2 -> 0 -> 1
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v7, v16, v17, v18, v19
    s_waitcnt       vmcnt(2)
    LUT3_STEP       v5, v8,  v9,  v10, v11
    s_waitcnt       vmcnt(0)
    LUT3_STEP       v6, v12, v13, v14, v15
    s_branch        .Llut3v_epilogue

.Llut3v_drain120:
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v6, v12, v13, v14, v15
    s_waitcnt       vmcnt(2)
    LUT3_STEP       v7, v16, v17, v18, v19
    s_waitcnt       vmcnt(0)
    LUT3_STEP       v5, v8,  v9,  v10, v11
    s_branch        .Llut3v_epilogue

.Llut3v_drain012:
    s_waitcnt       vmcnt(4)
    LUT3_STEP       v5, v8,  v9,  v10, v11
    s_waitcnt       vmcnt(2)
    LUT3_STEP       v6, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT3_STEP       v7, v16, v17, v18, v19
    s_branch        .Llut3v_epilogue

.Llut3v_small_k:
    s_mov_b32       s25, s8
.Llut3v_sk_loop:
    LUT3_ISSUE_LOAD v5, v[8:11]
    s_waitcnt       vmcnt(0)
    LUT3_STEP       v5, v8, v9, v10, v11
    s_sub_u32       s25, s25, 1
    s_cmp_gt_u32    s25, 0
    s_cbranch_scc1  .Llut3v_sk_loop

.Llut3v_epilogue:
    ; Reduce kh=0 (lanes 0..15) + kh=1 (lanes 16..31) in 1 shuffle!
    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    v_permlanex16_b32 v20, v4, s26, s27
    v_add_f32       v4, v4, v20
    v_lshlrev_b32   v21, 2, v0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v4, s[6:7]
    s_or_b32        exec_lo, exec_lo, s14

.Llut3v_exit:
    s_endpgm


; ============================================================================
; 16. exl3_lut3_gemm_grouped16_m — Grouped MoE 3.0-bpw LUT3 GEMM (M=2..512)
;     4-wave WG (block=128, 4 N-tiles/WG), 256 B LDS 64-entry fp16x2 LUT,
;     decodes each 16x16 LUT3 tile ONCE (10 VALU ops!) and dots across up to
;     16 tokens/group (double-buffered weight prefetch + 2-token X overlap!).
;     IDENTICAL 11-SGPR ABI to exl3_trellis_gemm_grouped16_m (incl. bit30!).
;
; User SGPR ABI (11):
;   s[0:1] = trellis_ptrs_va (uint64_t[128] repacked LUT3 pointers)
;   s[2:3] = group_meta_va   (128 B/group: eid, count, pad, pad, tok_slot[16])
;   s[4:5] = x_f16_ptr       (FP16[*, K])
;   s[6:7] = y_f32_ptr       (FP32[M*8, N])
;   s8     = K_tiles         (K / 16)
;   s9     = N_tiles         (N / 16)
;   s10    = flags           (bit31=FP16 X, bit30=x_dense_tok_idx)
; System SGPRs: s11 = tgid_x, s12 = tgid_y (group_idx)
; Grid: ((N_tiles+3)/4, max_groups, 1), Block: (128, 1, 1), VGPRs: 52, SGPRs: 56, LDS: 256 B
; ============================================================================
.globl exl3_lut3_gemm_grouped16_m
.p2align 8
.type exl3_lut3_gemm_grouped16_m,@function

.macro LUT3_G16_DECODE w_reg
    v_mov_b32_dpp   v20, \w_reg quad_perm:[0,0,1,2]
    v_alignbit_b32  v21, \w_reg, v20, v2
    v_lshlrev_b32   v8,  2,  v21
    v_and_b32       v8,  0xFC, v8
    v_lshrrev_b32   v9,  4,  v21
    v_and_b32       v9,  0xFC, v9
    v_lshrrev_b32   v10, 10, v21
    v_and_b32       v10, 0xFC, v10
    v_lshrrev_b32   v11, 16, v21
    v_and_b32       v11, 0xFC, v11
    ds_read_b32     v8,  v8
    ds_read_b32     v9,  v9
    ds_read_b32     v10, v10
    ds_read_b32     v11, v11
.endm

.macro LUT3_G16_XLOAD x_dst, ts_sgpr
    s_add_u32       s28, \ts_sgpr, s25          ; x_byte_off[m] + kt * 32
    v_add_nc_u32    v22, s28, v3
    global_load_dwordx4 \x_dst, v22, s[4:5]
.endm

.macro LUT3_G16_DOT acc_v, x0, x1, x2, x3
    v_dot2_f32_f16  \acc_v, v8,  \x0, \acc_v
    v_dot2_f32_f16  \acc_v, v9,  \x1, \acc_v
    v_dot2_f32_f16  \acc_v, v10, \x2, \acc_v
    v_dot2_f32_f16  \acc_v, v11, \x3, \acc_v
.endm

.macro LUT3_G16_PAIR m0, s0, a0, m1, s1, a1
    s_cmp_lt_u32    \m0, s15
    s_cbranch_scc0  .Llg16_knext
    LUT3_G16_XLOAD  v[12:15], \s0
    s_cmp_lt_u32    \m1, s15
    s_cbranch_scc0  .Llg16_s1_\m0
    LUT3_G16_XLOAD  v[16:19], \s1
    ; Check if this is the final active pair (m1 + 1 >= count or m1 == 15):
    ; issue kt+1 weight prefetch AFTER X1 so vmcnt(2)/vmcnt(1) keeps v5 strictly in flight!
    .if \m1 < 15
    s_cmp_lt_u32    (\m1 + 1), s15
    s_cbranch_scc1  .Llg16_mid_\m0
    .endif
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg16_end2_np_\m0
    global_load_dword v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(1)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg16_knext
.Llg16_end2_np_\m0:
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg16_knext
    .if \m1 < 15
.Llg16_mid_\m0:
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg16_p_\m0
    .endif
.Llg16_s1_\m0:
    ; Final odd token (m0 == count - 1): prefetch kt+1 weight AFTER X0 -> vmcnt(1) keeps v5 in flight!
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg16_s1_np_\m0
    global_load_dword v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_branch        .Llg16_knext
.Llg16_s1_np_\m0:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_branch        .Llg16_knext
.Llg16_p_\m0:
.endm

.macro LUT3_G16_STORE m_idx, ts_sgpr, acc_v
    s_cmp_lt_u32    \m_idx, s15
    s_cbranch_scc0  .Llg16_exit
    v_permlanex16_b32 v20, \acc_v, s26, s27
    v_add_f32       v20, \acc_v, v20
    s_mul_i32       s28, \ts_sgpr, s29          ; ts * N * 4 B
    s_add_u32       s28, s28, s30               ; + nt * 64 B
    s_add_u32       s22, s6, s28
    s_addc_u32      s23, s7, 0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v20, s[22:23]
    s_or_b32        exec_lo, exec_lo, s14
.endm

exl3_lut3_gemm_grouped16_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llg16_exit

    ; Uniform group header load (tgid_y is uniform across all 4 waves!)
    ; bit 29 of s10: 1 -> 64 B group stride (M=2..16, count<=8); 0 -> 128 B stride (count<=16)
    s_lshl_b32      s13, s12, 7                 ; default 128 B
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc0  .Llg16_s128
    s_lshl_b32      s13, s12, 6                 ; 64 B stride
.Llg16_s128:
    s_load_dwordx2  s[14:15], s[2:3], s13       ; s14 = eid, s15 = count (0..16)
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Llg16_exit

    ; Populate 256 B LDS 64-entry signed fp16x2 LUT (all 4 waves participate!)
    LUT3_INIT_LDS_64

    ; Wave id & lane id
    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s20, v20
    v_and_b32       v0, 31, v0

    ; nt = tgid_x * 4 + wave_id
    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s11, s20
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Llg16_exit

    ; P2 L2 Fast Path: exact count == 1 skips 15 SMEM loads, 30 SALU shifts/muls,
    ;                  15 accumulator zeroes, per-K-tile count checks, and epilogue reload!
    s_cmp_eq_u32    s15, 1
    s_cbranch_scc1  .Llg16_c1

    ; Re-load eid (s14 was clobbered by LUT3_INIT_LDS_64!) + tok_slot[0..15] -> s[32:47]
    s_load_dword    s14, s[2:3], s13
    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc1  .Llg16_ts_wait
    s_add_u32       s24, s13, 48
    s_load_dwordx4  s[40:43], s[2:3], s24
    s_add_u32       s24, s13, 64
    s_load_dwordx4  s[44:47], s[2:3], s24
.Llg16_ts_wait:
    s_waitcnt       lgkmcnt(0)

    ; Load expert weight base ptr + advance to nt * 96 B
    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[16:17], s[0:1], s14
    s_waitcnt       lgkmcnt(0)
    s_mul_i32       s22, s11, 96
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0

    ; Convert s[32:47] into x_byte_off[0..15] = (bit30 ? (ts >> 3) : ts) * K * 2 B
    s_lshl_b32      s22, s8, 5                  ; K_bytes = K_tiles * 32 B (FP16)
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc0  .Llg16_xmul
    s_lshr_b32      s32, s32, 3
    s_lshr_b32      s33, s33, 3
    s_lshr_b32      s34, s34, 3
    s_lshr_b32      s35, s35, 3
    s_lshr_b32      s36, s36, 3
    s_lshr_b32      s37, s37, 3
    s_lshr_b32      s38, s38, 3
    s_lshr_b32      s39, s39, 3
    s_lshr_b32      s40, s40, 3
    s_lshr_b32      s41, s41, 3
    s_lshr_b32      s42, s42, 3
    s_lshr_b32      s43, s43, 3
    s_lshr_b32      s44, s44, 3
    s_lshr_b32      s45, s45, 3
    s_lshr_b32      s46, s46, 3
    s_lshr_b32      s47, s47, 3
.Llg16_xmul:
    s_mul_i32       s32, s32, s22
    s_mul_i32       s33, s33, s22
    s_mul_i32       s34, s34, s22
    s_mul_i32       s35, s35, s22
    s_mul_i32       s36, s36, s22
    s_mul_i32       s37, s37, s22
    s_mul_i32       s38, s38, s22
    s_mul_i32       s39, s39, s22
    s_mul_i32       s40, s40, s22
    s_mul_i32       s41, s41, s22
    s_mul_i32       s42, s42, s22
    s_mul_i32       s43, s43, s22
    s_mul_i32       s44, s44, s22
    s_mul_i32       s45, s45, s22
    s_mul_i32       s46, s46, s22
    s_mul_i32       s47, s47, s22

    ; Per-lane offsets & zero 16 FP32 accumulators v[32:47]
    v_lshrrev_b32   v20, 2, v0
    v_and_b32       v21, 3, v0
    v_min_u32       v22, 2, v21
    v_mul_u32_u24   v1, 12, v20
    v_lshl_add_u32  v1, v22, 2, v1
    v_sub_nc_u32    v2, 0, v21
    v_lshlrev_b32   v2, 3, v2
    v_and_b32       v2, 31, v2
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3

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

    s_mul_i32       s24, s9, 96                 ; stride_k = N_tiles * 96 B
    s_mov_b32       s25, 0                      ; kt * 32 B
    s_mov_b32       s26, s8                     ; kt_rem = K_tiles

    ; Prefetch kt=0 weight dword into v4
    global_load_dword v4, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(0)

.Llg16_kloop:
    LUT3_G16_DECODE v4

    LUT3_G16_PAIR  0, s32, v32,  1, s33, v33
    LUT3_G16_PAIR  2, s34, v34,  3, s35, v35
    LUT3_G16_PAIR  4, s36, v36,  5, s37, v37
    LUT3_G16_PAIR  6, s38, v38,  7, s39, v39
    LUT3_G16_PAIR  8, s40, v40,  9, s41, v41
    LUT3_G16_PAIR 10, s42, v42, 11, s43, v43
    LUT3_G16_PAIR 12, s44, v44, 13, s45, v45
    LUT3_G16_PAIR 14, s46, v46, 15, s47, v47

.Llg16_knext:
    s_add_u32       s25, s25, 32
    s_sub_u32       s26, s26, 1
    s_cmp_gt_u32    s26, 0
    s_cbranch_scc0  .Llg16_kdone
    s_waitcnt       vmcnt(0)
    v_mov_b32       v4, v5
    s_branch        .Llg16_kloop
.Llg16_kdone:

    ; Reload original tok_slot[0..15] from K-cache for stores!
    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc1  .Llg16_ts2_wait
    s_add_u32       s24, s13, 48
    s_load_dwordx4  s[40:43], s[2:3], s24
    s_add_u32       s24, s13, 64
    s_load_dwordx4  s[44:47], s[2:3], s24
.Llg16_ts2_wait:
    s_waitcnt       lgkmcnt(0)

    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    s_lshl_b32      s29, s9, 6                  ; N * 4 B = N_tiles * 64 B
    s_lshl_b32      s30, s11, 6                 ; nt * 64 B
    v_lshlrev_b32   v21, 2, v0                  ; lane * 4 B

    LUT3_G16_STORE  0, s32, v32
    LUT3_G16_STORE  1, s33, v33
    LUT3_G16_STORE  2, s34, v34
    LUT3_G16_STORE  3, s35, v35
    LUT3_G16_STORE  4, s36, v36
    LUT3_G16_STORE  5, s37, v37
    LUT3_G16_STORE  6, s38, v38
    LUT3_G16_STORE  7, s39, v39
    LUT3_G16_STORE  8, s40, v40
    LUT3_G16_STORE  9, s41, v41
    LUT3_G16_STORE 10, s42, v42
    LUT3_G16_STORE 11, s43, v43
    LUT3_G16_STORE 12, s44, v44
    LUT3_G16_STORE 13, s45, v45
    LUT3_G16_STORE 14, s46, v46
    LUT3_G16_STORE 15, s47, v47
    s_branch        .Llg16_exit

.Llg16_c1:
    s_load_dword    s14, s[2:3], s13
    s_add_u32       s24, s13, 16
    s_load_dword    s33, s[2:3], s24            ; keep original tok_slot[0] in s33 for store!
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[16:17], s[0:1], s14
    s_waitcnt       lgkmcnt(0)
    s_mul_i32       s22, s11, 96
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0

    s_lshl_b32      s22, s8, 5                  ; K_bytes (FP16)
    s_mov_b32       s32, s33
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc0  .Llg16_c1_xm
    s_lshr_b32      s32, s32, 3
.Llg16_c1_xm:
    s_mul_i32       s32, s32, s22

    v_lshrrev_b32   v20, 2, v0
    v_and_b32       v21, 3, v0
    v_min_u32       v22, 2, v21
    v_mul_u32_u24   v1, 12, v20
    v_lshl_add_u32  v1, v22, 2, v1
    v_sub_nc_u32    v2, 0, v21
    v_lshlrev_b32   v2, 3, v2
    v_and_b32       v2, 31, v2
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3
    v_mov_b32       v32, 0

    s_mul_i32       s24, s9, 96
    s_mov_b32       s25, 0
    s_mov_b32       s26, s8
    global_load_dword v4, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(0)

.Llg16_c1_kloop:
    LUT3_G16_DECODE v4
    LUT3_G16_XLOAD  v[12:15], s32
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg16_c1_last
    global_load_dword v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    v32, v12, v13, v14, v15
    s_add_u32       s25, s25, 32
    s_sub_u32       s26, s26, 1
    s_waitcnt       vmcnt(0)
    v_mov_b32       v4, v5
    s_branch        .Llg16_c1_kloop
.Llg16_c1_last:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    LUT3_G16_DOT    v32, v12, v13, v14, v15

    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    s_lshl_b32      s29, s9, 6
    s_lshl_b32      s30, s11, 6
    v_lshlrev_b32   v21, 2, v0
    v_permlanex16_b32 v20, v32, s26, s27
    v_add_f32       v20, v32, v20
    s_mul_i32       s28, s33, s29
    s_add_u32       s28, s28, s30
    s_add_u32       s22, s6, s28
    s_addc_u32      s23, s7, 0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v20, s[22:23]

.Llg16_exit:
    s_endpgm


; ============================================================================
; 17. LUT2 4D-16pos VQ Shared LDS Initializer Macro (2048 B LDS!)
;     Populates LDS[0..2047] with 256 signed fp16x4 weight quads (8 B/entry):
;       idx = (s3<<7) | (s2<<6) | (s1<<5) | (s0<<4) | c  (c in 0..15)
;       lds[idx*8 + 0] = cb_lo[c] ^ (s0 << 15) ^ (s1 << 31)
;       lds[idx*8 + 4] = cb_hi[c] ^ (s2 << 15) ^ (s3 << 31)
;     Requires: block_x == 128 (4 waves), v0 = flat tid (0..127), lds >= 2048 B.
;     All 4 waves MUST enter uniformly (runs two s_barriers).
;     Clobbers: v4..v7, v20..v25, s14.
; ============================================================================
.macro LUT2_INIT_LDS_256
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    v_mov_b32       v20, 0
    v_mov_b32       v4, 0x37BD37B0              ; [0] lo
    v_mov_b32       v5, 0x368436DE              ; [0] hi
    v_mov_b32       v6, 0x38A13E0C              ; [1] lo
    v_mov_b32       v7, 0x3805391C              ; [1] hi
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x3ECA383A              ; [2] lo
    v_mov_b32       v5, 0x38133792              ; [2] hi
    v_mov_b32       v6, 0x405D3EA4              ; [3] lo
    v_mov_b32       v7, 0x39973837              ; [3] hi
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x3888382A              ; [4] lo
    v_mov_b32       v5, 0x37703DFA              ; [4] hi
    v_mov_b32       v6, 0x39EF3C48              ; [5] lo
    v_mov_b32       v7, 0x396F4170              ; [5] hi
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x416638B6              ; [6] lo
    v_mov_b32       v5, 0x39603E24              ; [6] hi
    v_mov_b32       v6, 0x3D833EE3              ; [7] lo
    v_mov_b32       v7, 0x374F3EFE              ; [7] hi
    ds_write_b128   v20, v[4:7] offset:48
    v_mov_b32       v4, 0x3829381D              ; [8] lo
    v_mov_b32       v5, 0x3DC7381B              ; [8] hi
    v_mov_b32       v6, 0x39423F1F              ; [9] lo
    v_mov_b32       v7, 0x3F293937              ; [9] hi
    ds_write_b128   v20, v[4:7] offset:64
    v_mov_b32       v4, 0x40113978              ; [10] lo
    v_mov_b32       v5, 0x4004384B              ; [10] hi
    v_mov_b32       v6, 0x3A8341A4              ; [11] lo
    v_mov_b32       v7, 0x3AFE3AE3              ; [11] hi
    ds_write_b128   v20, v[4:7] offset:80
    v_mov_b32       v4, 0x379938E4              ; [12] lo
    v_mov_b32       v5, 0x3E8C3FFD              ; [12] hi
    v_mov_b32       v6, 0x390939D3              ; [13] lo
    v_mov_b32       v7, 0x41893AB5              ; [13] hi
    ds_write_b128   v20, v[4:7] offset:96
    v_mov_b32       v4, 0x3D9537A6              ; [14] lo
    v_mov_b32       v5, 0x3CB23CF1              ; [14] hi
    v_mov_b32       v6, 0x3ED43DAC              ; [15] lo
    v_mov_b32       v7, 0x3F9C3FAA              ; [15] hi
    ds_write_b128   v20, v[4:7] offset:112
    s_or_b32        exec_lo, exec_lo, s14
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; All 128 threads expand 16 positive quads -> 256 signed quads in 2 passes (idx=v0 & v0+128)
    ; Pass 1 (idx = v0 + 128, s3=1) written BEFORE Pass 0 (idx = v0) so LDS[0..127] stays intact!
    v_and_b32       v20, 15, v0
    v_lshlrev_b32   v20, 3, v20                 ; (tid & 15) * 8 B
    ds_read_b64     v[4:5], v20                 ; base positive (lo, hi)
    v_lshrrev_b32   v21, 4, v0                  ; s_bits = tid >> 4 (0..7, s3=0)
    v_and_b32       v22, 1, v21
    v_lshlrev_b32   v22, 15, v22                ; s0 << 15
    v_and_b32       v23, 2, v21
    v_lshlrev_b32   v23, 30, v23                ; s1 << 31
    v_or_b32        v22, v22, v23               ; xor_lo
    v_and_b32       v23, 4, v21
    v_lshlrev_b32   v23, 13, v23                ; s2 << 15 (s3=0)
    v_or_b32        v24, 0x80000000, v23        ; xor_hi for s3=1 (idx = tid + 128)
    v_lshlrev_b32   v25, 3, v0                  ; tid * 8 B
    s_waitcnt       lgkmcnt(0)
    s_barrier
    v_xor_b32       v6, v4, v22                 ; lo (same for both)
    v_xor_b32       v7, v5, v24                 ; hi (s3=1)
    ds_write_b64    v25, v[6:7] offset:1024     ; idx = tid + 128
    v_xor_b32       v7, v5, v23                 ; hi (s3=0)
    ds_write_b64    v25, v[6:7] offset:0        ; idx = tid (0..127)
    s_waitcnt       lgkmcnt(0)
    s_barrier
.endm


; ============================================================================
; 18. exl3_k2_repack_lut2_inplace — On-GPU In-Place K=2 EXL3 -> 2.0-bpw LUT2
;     Repacks every 64-byte 16x16 K=2 tile IN-PLACE (+0 B RAM!) into 32 lanes
;     x 16 bits (2x 8-bit 4D-16pos quad indices along K per lane).
;
; User SGPR ABI (4):
;   s[0:1] = trellis_ptrs_va (uint64_t[num_experts] in writable GTT!)
;   s2     = n_tiles_total   (K_tiles * N_tiles)
;   s3     = num_experts     (e.g. 128)
; System SGPRs: s4 = tgid_x (tile_idx), s5 = tgid_y (expert_id)
; Grid: (n_tiles_total, num_experts, 1), Block: (32, 1, 1), VGPRs: 32, SGPRs: 32, LDS: 1408 B
; ============================================================================
.globl exl3_k2_repack_lut2_inplace
.p2align 8
.type exl3_k2_repack_lut2_inplace,@function

exl3_k2_repack_lut2_inplace:
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc0  .Lrp2_exit
    s_cmp_lt_u32    s5, s3
    s_cbranch_scc0  .Lrp2_exit

    s_lshl_b32      s8, s5, 3
    s_load_dwordx2  s[6:7], s[0:1], s8
    s_waitcnt       lgkmcnt(0)
    s_or_b32        s8, s6, s7
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lrp2_exit

    ; tile_va = base + tile_idx * 64 (64-bit)
    s_mov_b32       s8, 64
    s_mul_i32       s9,  s4, s8
    s_mul_hi_u32    s10, s4, s8
    s_add_u32       s6,  s6, s9
    s_addc_u32      s7,  s7, s10

    ; Step A: Read 16 original K=2 dwords into LDS[0..63] (lanes 0..15)
    v_lshlrev_b32   v1, 2, v0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s11, vcc_lo
    global_load_dword v4, v1, s[6:7]
    s_waitcnt       vmcnt(0)
    ds_write_b32    v1, v4
    s_or_b32        exec_lo, exec_lo, s11
    s_waitcnt       lgkmcnt(0)

    ; Step B: Decode 256 EXL3 K=2 weights -> LDS[128..1151] as w_f32[16][16]
    ; Exact K=2 indices (words=16): b0=16*t+498, b2=16*t+528 -> i0=(b0>>5)&15, i2=((b2-1)>>5)&15
    v_lshlrev_b32   v5, 4, v0                   ; 16 * t
    v_add_nc_u32    v6, 498, v5
    v_lshrrev_b32   v6, 5, v6
    v_and_b32       v6, 15, v6
    v_lshlrev_b32   v6, 2, v6                   ; i0 * 4

    v_add_nc_u32    v7, 527, v5
    v_lshrrev_b32   v7, 5, v7
    v_and_b32       v7, 15, v7
    v_lshlrev_b32   v7, 2, v7                   ; i2 * 4

    v_add_nc_u32    v8, 528, v5
    v_sub_nc_u32    v8, 0, v8
    v_and_b32       v8, 31, v8                  ; s2 = (-b2) & 31

    ds_read_b32     v10, v7
    ds_read_b32     v11, v6
    s_waitcnt       lgkmcnt(0)
    v_alignbit_b32  v9, v11, v10, v8            ; lo32 holds all 8 K=2 codewords!

    v_and_b32       v2, 3, v0
    v_lshlrev_b32   v2, 1, v2
    v_lshrrev_b32   v3, 2, v0
    v_lshlrev_b32   v3, 2, v3

    s_mov_b32       s16, 0x00001FED
    s_mov_b32       s17, 0x0000CBAC
    s_mov_b32       s18, 0x8FFF8FFF
    s_mov_b32       s19, 0x3B603B60

    v_and_b32       v13, 0xFFFF, v9
    LUT3_REPACK_DECODE_STORE v13, 9, 8
    v_bfe_u32       v13, v9, 2, 16
    LUT3_REPACK_DECODE_STORE v13, 8, 8
    v_bfe_u32       v13, v9, 4, 16
    LUT3_REPACK_DECODE_STORE v13, 1, 8
    v_bfe_u32       v13, v9, 6, 16
    LUT3_REPACK_DECODE_STORE v13, 0, 8
    v_bfe_u32       v13, v9, 8, 16
    LUT3_REPACK_DECODE_STORE v13, 9, 0
    v_bfe_u32       v13, v9, 10, 16
    LUT3_REPACK_DECODE_STORE v13, 8, 0
    v_bfe_u32       v13, v9, 12, 16
    LUT3_REPACK_DECODE_STORE v13, 1, 0
    v_bfe_u32       v13, v9, 14, 16
    LUT3_REPACK_DECODE_STORE v13, 0, 0
    s_waitcnt       lgkmcnt(0)

    ; Step C: Write 16 positive-orthant 4D FP32 centroids into LDS[1152..1407] (256 B!)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s11, vcc_lo
    v_mov_b32       v20, 1152
    v_mov_b32       v4, 0x3EF60000
    v_mov_b32       v5, 0x3EF7A000
    v_mov_b32       v6, 0x3EDBC000
    v_mov_b32       v7, 0x3ED08000
    ds_write_b128   v20, v[4:7] offset:0
    v_mov_b32       v4, 0x3FC18000
    v_mov_b32       v5, 0x3F142000
    v_mov_b32       v6, 0x3F238000
    v_mov_b32       v7, 0x3F00A000
    ds_write_b128   v20, v[4:7] offset:16
    v_mov_b32       v4, 0x3F074000
    v_mov_b32       v5, 0x3FD94000
    v_mov_b32       v6, 0x3EF24000
    v_mov_b32       v7, 0x3F026000
    ds_write_b128   v20, v[4:7] offset:32
    v_mov_b32       v4, 0x3FD48000
    v_mov_b32       v5, 0x400BA000
    v_mov_b32       v6, 0x3F06E000
    v_mov_b32       v7, 0x3F32E000
    ds_write_b128   v20, v[4:7] offset:48
    v_mov_b32       v4, 0x3F054000
    v_mov_b32       v5, 0x3F110000
    v_mov_b32       v6, 0x3FBF4000
    v_mov_b32       v7, 0x3EEE0000
    ds_write_b128   v20, v[4:7] offset:64
    v_mov_b32       v4, 0x3F890000
    v_mov_b32       v5, 0x3F3DE000
    v_mov_b32       v6, 0x402E0000
    v_mov_b32       v7, 0x3F2DE000
    ds_write_b128   v20, v[4:7] offset:80
    v_mov_b32       v4, 0x3F16C000
    v_mov_b32       v5, 0x402CC000
    v_mov_b32       v6, 0x3FC48000
    v_mov_b32       v7, 0x3F2C0000
    ds_write_b128   v20, v[4:7] offset:96
    v_mov_b32       v4, 0x3FDC6000
    v_mov_b32       v5, 0x3FB06000
    v_mov_b32       v6, 0x3FDFC000
    v_mov_b32       v7, 0x3EE9E000
    ds_write_b128   v20, v[4:7] offset:112
    v_mov_b32       v4, 0x3F03A000
    v_mov_b32       v5, 0x3F052000
    v_mov_b32       v6, 0x3F036000
    v_mov_b32       v7, 0x3FB8E000
    ds_write_b128   v20, v[4:7] offset:128
    v_mov_b32       v4, 0x3FE3E000
    v_mov_b32       v5, 0x3F284000
    v_mov_b32       v6, 0x3F26E000
    v_mov_b32       v7, 0x3FE52000
    ds_write_b128   v20, v[4:7] offset:144
    v_mov_b32       v4, 0x3F2F0000
    v_mov_b32       v5, 0x40022000
    v_mov_b32       v6, 0x3F096000
    v_mov_b32       v7, 0x40008000
    ds_write_b128   v20, v[4:7] offset:160
    v_mov_b32       v4, 0x40348000
    v_mov_b32       v5, 0x3F506000
    v_mov_b32       v6, 0x3F5C6000
    v_mov_b32       v7, 0x3F5FC000
    ds_write_b128   v20, v[4:7] offset:176
    v_mov_b32       v4, 0x3F1C8000
    v_mov_b32       v5, 0x3EF32000
    v_mov_b32       v6, 0x3FFFA000
    v_mov_b32       v7, 0x3FD18000
    ds_write_b128   v20, v[4:7] offset:192
    v_mov_b32       v4, 0x3F3A6000
    v_mov_b32       v5, 0x3F212000
    v_mov_b32       v6, 0x3F56A000
    v_mov_b32       v7, 0x40312000
    ds_write_b128   v20, v[4:7] offset:208
    v_mov_b32       v4, 0x3EF4C000
    v_mov_b32       v5, 0x3FB2A000
    v_mov_b32       v6, 0x3F9E2000
    v_mov_b32       v7, 0x3F964000
    ds_write_b128   v20, v[4:7] offset:224
    v_mov_b32       v4, 0x3FB58000
    v_mov_b32       v5, 0x3FDA8000
    v_mov_b32       v6, 0x3FF54000
    v_mov_b32       v7, 0x3FF38000
    ds_write_b128   v20, v[4:7] offset:240
    s_or_b32        exec_lo, exec_lo, s11
    s_waitcnt       lgkmcnt(0)

    ; Step D: Lane t -> cn = t & 15, kh = t >> 4; quantize 2 K-quads -> uint16 v20 = idx0 | (idx1 << 8)
    v_and_b32       v2, 15, v0
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 9, v3                   ; kh * 512 B
    v_lshlrev_b32   v2, 2, v2
    v_add_nc_u32    v2, v2, v3

    v_mov_b32       v20, 0
    s_mov_b32       s12, 0                      ; q_shift = 0, 8
.Lrp2_quad_loop:
    ds_read_b32     v4, v2 offset:128           ; w0
    ds_read_b32     v5, v2 offset:192           ; w1
    ds_read_b32     v6, v2 offset:256           ; w2
    ds_read_b32     v7, v2 offset:320           ; w3
    s_waitcnt       lgkmcnt(0)

    v_lshrrev_b32   v8,  31, v4
    v_lshlrev_b32   v8,  4,  v8
    v_lshrrev_b32   v9,  31, v5
    v_lshlrev_b32   v9,  5,  v9
    v_or_b32        v21, v8, v9
    v_lshrrev_b32   v8,  31, v6
    v_lshlrev_b32   v8,  6,  v8
    v_or_b32        v21, v21, v8
    v_lshrrev_b32   v9,  31, v7
    v_lshlrev_b32   v9,  7,  v9
    v_or_b32        v21, v21, v9                ; sign_bits in [4..7]

    v_and_b32       v4, 0x7FFFFFFF, v4
    v_and_b32       v5, 0x7FFFFFFF, v5
    v_and_b32       v6, 0x7FFFFFFF, v6
    v_and_b32       v7, 0x7FFFFFFF, v7

    v_mov_b32       v22, 0x7F7FFFFF
    v_mov_b32       v23, 0
    s_mov_b32       s13, 0
.Lrp2_cb_loop:
    s_lshl_b32      s14, s13, 4                 ; ci * 16 B
    s_add_u32       s14, s14, 1152
    v_mov_b32       v8, s14
    ds_read_b128    v[12:15], v8
    s_waitcnt       lgkmcnt(0)
    v_sub_f32       v12, v4, v12
    v_sub_f32       v13, v5, v13
    v_sub_f32       v14, v6, v14
    v_sub_f32       v15, v7, v15
    v_mul_f32       v12, v12, v12
    v_fma_f32       v12, v13, v13, v12
    v_fma_f32       v12, v14, v14, v12
    v_fma_f32       v12, v15, v15, v12
    v_cmp_lt_f32    vcc_lo, v12, v22
    v_cndmask_b32   v22, v22, v12, vcc_lo
    v_mov_b32       v9, s13
    v_cndmask_b32   v23, v23, v9, vcc_lo
    s_add_u32       s13, s13, 1
    s_cmp_lt_u32    s13, 16
    s_cbranch_scc1  .Lrp2_cb_loop

    v_or_b32        v23, v23, v21               ; 8-bit idx
    v_lshlrev_b32   v23, s12, v23
    v_or_b32        v20, v20, v23

    v_add_nc_u32    v2, 256, v2                 ; +4 rows * 64 B
    s_add_u32       s12, s12, 8
    s_cmp_lt_u32    s12, 16
    s_cbranch_scc1  .Lrp2_quad_loop

    ; Step E: Store 64 B coalesced IN-PLACE (2 B / lane, ZERO repack LDS needed!)
    v_lshlrev_b32   v1, 1, v0
    global_store_short v1, v20, s[6:7]

.Lrp2_exit:
    s_endpgm


; ============================================================================
; 19. exl3_lut2_gemv_top8 — Ultra-Fast M=1 2.0-bpw 4D-16pos VQ Top-8 MoE GEMV
;     4-wave WG (block=128), 2048 B LDS 256-entry fp16x4 LUT, 3-slot depth-2
;     ring + slc, ONLY 8 VALU cycles/tile (7.1x fewer VALU ops than K=2 MCG!).
;     IDENTICAL 12-SGPR ABI to exl3_trellis_gemv_top8_v3 (bit30 shared x_rot).
; Grid: ((N_tiles+3)/4, 8, 1), Block: (128, 1, 1), VGPRs: 32, SGPRs: 40, LDS: 2048 B
; ============================================================================
.globl exl3_lut2_gemv_top8
.p2align 8
.type exl3_lut2_gemv_top8,@function

.macro LUT2_ISSUE_LOAD w_dst, x_dst
    global_load_ushort  \w_dst, v1, s[16:17] slc
    global_load_dwordx4 \x_dst, v3, s[18:19]
    s_add_u32           s16, s16, s24
    s_addc_u32          s17, s17, 0
    s_add_u32           s18, s18, 32
    s_addc_u32          s19, s19, 0
.endm

.macro LUT2_STEP w_reg, x0, x1, x2, x3
    v_and_b32           v20, 0xFF, \w_reg
    v_lshlrev_b32       v20, 3, v20
    v_bfe_u32           v21, \w_reg, 8, 8
    v_lshlrev_b32       v21, 3, v21
    ds_read_b64         v[22:23], v20
    ds_read_b64         v[24:25], v21
    s_waitcnt           lgkmcnt(1)
    v_dot2_f32_f16      v4, v22, \x0, v4
    v_dot2_f32_f16      v4, v23, \x1, v4
    s_waitcnt           lgkmcnt(0)
    v_dot2_f32_f16      v4, v24, \x2, v4
    v_dot2_f32_f16      v4, v25, \x3, v4
.endm

exl3_lut2_gemv_top8:
.Llut2v_body:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llut2v_exit

    s_lshl_b32      s14, s13, 2
    s_load_dword    s15, s[2:3], s14
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0xFFFFFFFF
    s_cbranch_scc1  .Llut2v_exit

    LUT2_INIT_LDS_256

    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s20, v20
    v_and_b32       v0, 31, v0

    s_lshl_b32      s21, s12, 2
    s_add_u32       s21, s21, s20
    s_cmp_lt_u32    s21, s9
    s_cbranch_scc0  .Llut2v_exit

    s_lshl_b32      s15, s15, 3
    s_load_dwordx2  s[16:17], s[0:1], s15
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s22, s21, 6                 ; nt * 64 B
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0
    s_lshl_b32      s24, s9, 6                  ; stride_k = N_tiles * 64 B

    s_mov_b64       s[18:19], s[4:5]
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc1  .Llut2v_x_shared
    s_mul_i32       s22, s13, s11
    s_lshl_b32      s22, s22, 1
    s_add_u32       s18, s18, s22
    s_addc_u32      s19, s19, 0
.Llut2v_x_shared:

    s_lshl_b32      s22, s9, 4
    s_mul_i32       s22, s13, s22
    s_lshl_b32      s23, s21, 4
    s_add_u32       s22, s22, s23
    s_lshl_b32      s22, s22, 2
    s_add_u32       s6,  s6,  s22
    s_addc_u32      s7,  s7,  0

    v_lshlrev_b32   v1, 1, v0                   ; lane * 2 B
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3                   ; kh * 16 B
    v_mov_b32       v4, 0

    s_cmp_lt_u32    s8, 3
    s_cbranch_scc1  .Llut2v_small_k

    LUT2_ISSUE_LOAD v5, v[8:11]
    LUT2_ISSUE_LOAD v6, v[12:15]
    LUT2_ISSUE_LOAD v7, v[16:19]
    s_sub_u32       s25, s8, 3

    s_cmp_lt_u32    s25, 3
    s_cbranch_scc1  .Llut2v_rem
.Llut2v_ring3:
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v5, v8,  v9,  v10, v11
    LUT2_ISSUE_LOAD v5, v[8:11]

    s_waitcnt       vmcnt(4)
    LUT2_STEP       v6, v12, v13, v14, v15
    LUT2_ISSUE_LOAD v6, v[12:15]

    s_waitcnt       vmcnt(4)
    LUT2_STEP       v7, v16, v17, v18, v19
    LUT2_ISSUE_LOAD v7, v[16:19]

    s_sub_u32       s25, s25, 3
    s_cmp_ge_u32    s25, 3
    s_cbranch_scc1  .Llut2v_ring3

.Llut2v_rem:
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Llut2v_drain012
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v5, v8,  v9,  v10, v11
    LUT2_ISSUE_LOAD v5, v[8:11]
    s_cmp_eq_u32    s25, 1
    s_cbranch_scc1  .Llut2v_drain120
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v6, v12, v13, v14, v15
    LUT2_ISSUE_LOAD v6, v[12:15]
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v7, v16, v17, v18, v19
    s_waitcnt       vmcnt(2)
    LUT2_STEP       v5, v8,  v9,  v10, v11
    s_waitcnt       vmcnt(0)
    LUT2_STEP       v6, v12, v13, v14, v15
    s_branch        .Llut2v_epilogue

.Llut2v_drain120:
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v6, v12, v13, v14, v15
    s_waitcnt       vmcnt(2)
    LUT2_STEP       v7, v16, v17, v18, v19
    s_waitcnt       vmcnt(0)
    LUT2_STEP       v5, v8,  v9,  v10, v11
    s_branch        .Llut2v_epilogue

.Llut2v_drain012:
    s_waitcnt       vmcnt(4)
    LUT2_STEP       v5, v8,  v9,  v10, v11
    s_waitcnt       vmcnt(2)
    LUT2_STEP       v6, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT2_STEP       v7, v16, v17, v18, v19
    s_branch        .Llut2v_epilogue

.Llut2v_small_k:
    s_mov_b32       s25, s8
.Llut2v_sk_loop:
    LUT2_ISSUE_LOAD v5, v[8:11]
    s_waitcnt       vmcnt(0)
    LUT2_STEP       v5, v8, v9, v10, v11
    s_sub_u32       s25, s25, 1
    s_cmp_gt_u32    s25, 0
    s_cbranch_scc1  .Llut2v_sk_loop

.Llut2v_epilogue:
    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    v_permlanex16_b32 v20, v4, s26, s27
    v_add_f32       v4, v4, v20
    v_lshlrev_b32   v21, 2, v0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v4, s[6:7]
    s_or_b32        exec_lo, exec_lo, s14

.Llut2v_exit:
    s_endpgm


; ============================================================================
; 20. exl3_lut2_gemm_grouped16_m — Grouped MoE 2.0-bpw LUT2 GEMM (M=2..512)
;     IDENTICAL 11-SGPR ABI to exl3_lut3_gemm_grouped16_m (bit29=64B, bit30=dense_x)
; Grid: ((N_tiles+3)/4, max_groups, 1), Block: (128, 1, 1), VGPRs: 52, SGPRs: 56, LDS: 2048 B
; ============================================================================
.globl exl3_lut2_gemm_grouped16_m
.p2align 8
.type exl3_lut2_gemm_grouped16_m,@function

.macro LUT2_G16_DECODE w_reg
    v_and_b32       v20, 0xFF, \w_reg
    v_lshlrev_b32   v20, 3, v20
    v_bfe_u32       v21, \w_reg, 8, 8
    v_lshlrev_b32   v21, 3, v21
    ds_read_b64     v[8:9],   v20
    ds_read_b64     v[10:11], v21
.endm

.macro LUT2_G16_PAIR m0, s0, a0, m1, s1, a1
    s_cmp_lt_u32    \m0, s15
    s_cbranch_scc0  .Llg2_knext
    LUT3_G16_XLOAD  v[12:15], \s0
    s_cmp_lt_u32    \m1, s15
    s_cbranch_scc0  .Llg2_s1_\m0
    LUT3_G16_XLOAD  v[16:19], \s1
    .if \m1 < 15
    s_cmp_lt_u32    (\m1 + 1), s15
    s_cbranch_scc1  .Llg2_mid_\m0
    .endif
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg2_end2_np_\m0
    global_load_ushort v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(1)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg2_knext
.Llg2_end2_np_\m0:
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg2_knext
    .if \m1 < 15
.Llg2_mid_\m0:
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_waitcnt       vmcnt(0)
    LUT3_G16_DOT    \a1, v16, v17, v18, v19
    s_branch        .Llg2_p_\m0
    .endif
.Llg2_s1_\m0:
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg2_s1_np_\m0
    global_load_ushort v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_branch        .Llg2_knext
.Llg2_s1_np_\m0:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    LUT3_G16_DOT    \a0, v12, v13, v14, v15
    s_branch        .Llg2_knext
.Llg2_p_\m0:
.endm

.macro LUT2_G16_STORE m_idx, ts_sgpr, acc_v
    s_cmp_lt_u32    \m_idx, s15
    s_cbranch_scc0  .Llg2_exit
    v_permlanex16_b32 v20, \acc_v, s26, s27
    v_add_f32       v20, \acc_v, v20
    s_mul_i32       s28, \ts_sgpr, s29
    s_add_u32       s28, s28, s30
    s_add_u32       s22, s6, s28
    s_addc_u32      s23, s7, 0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v20, s[22:23]
    s_or_b32        exec_lo, exec_lo, s14
.endm

exl3_lut2_gemm_grouped16_m:
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llg2_exit

    s_lshl_b32      s13, s12, 7
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc0  .Llg2_s128
    s_lshl_b32      s13, s12, 6
.Llg2_s128:
    s_load_dwordx2  s[14:15], s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Llg2_exit

    LUT2_INIT_LDS_256

    v_lshrrev_b32   v20, 5, v0
    v_readfirstlane_b32 s20, v20
    v_and_b32       v0, 31, v0

    s_lshl_b32      s11, s11, 2
    s_add_u32       s11, s11, s20
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Llg2_exit

    ; P2 L2 Fast Path: exact count == 1 skips 15 SMEM loads, 30 SALU shifts/muls,
    ;                  15 accumulator zeroes, per-K-tile count checks, and epilogue reload!
    s_cmp_eq_u32    s15, 1
    s_cbranch_scc1  .Llg2_c1

    s_load_dword    s14, s[2:3], s13
    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc1  .Llg2_ts_wait
    s_add_u32       s24, s13, 48
    s_load_dwordx4  s[40:43], s[2:3], s24
    s_add_u32       s24, s13, 64
    s_load_dwordx4  s[44:47], s[2:3], s24
.Llg2_ts_wait:
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[16:17], s[0:1], s14
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s22, s11, 6                 ; nt * 64 B
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0

    s_lshl_b32      s22, s8, 5                  ; K_bytes (FP16)
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc0  .Llg2_xmul
    s_lshr_b32      s32, s32, 3
    s_lshr_b32      s33, s33, 3
    s_lshr_b32      s34, s34, 3
    s_lshr_b32      s35, s35, 3
    s_lshr_b32      s36, s36, 3
    s_lshr_b32      s37, s37, 3
    s_lshr_b32      s38, s38, 3
    s_lshr_b32      s39, s39, 3
    s_lshr_b32      s40, s40, 3
    s_lshr_b32      s41, s41, 3
    s_lshr_b32      s42, s42, 3
    s_lshr_b32      s43, s43, 3
    s_lshr_b32      s44, s44, 3
    s_lshr_b32      s45, s45, 3
    s_lshr_b32      s46, s46, 3
    s_lshr_b32      s47, s47, 3
.Llg2_xmul:
    s_mul_i32       s32, s32, s22
    s_mul_i32       s33, s33, s22
    s_mul_i32       s34, s34, s22
    s_mul_i32       s35, s35, s22
    s_mul_i32       s36, s36, s22
    s_mul_i32       s37, s37, s22
    s_mul_i32       s38, s38, s22
    s_mul_i32       s39, s39, s22
    s_mul_i32       s40, s40, s22
    s_mul_i32       s41, s41, s22
    s_mul_i32       s42, s42, s22
    s_mul_i32       s43, s43, s22
    s_mul_i32       s44, s44, s22
    s_mul_i32       s45, s45, s22
    s_mul_i32       s46, s46, s22
    s_mul_i32       s47, s47, s22

    v_lshlrev_b32   v1, 1, v0                   ; lane * 2 B
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3                   ; kh * 16 B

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

    s_lshl_b32      s24, s9, 6                  ; stride_k = N_tiles * 64 B
    s_mov_b32       s25, 0
    s_mov_b32       s26, s8

    global_load_ushort v4, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(0)

.Llg2_kloop:
    LUT2_G16_DECODE v4

    LUT2_G16_PAIR  0, s32, v32,  1, s33, v33
    LUT2_G16_PAIR  2, s34, v34,  3, s35, v35
    LUT2_G16_PAIR  4, s36, v36,  5, s37, v37
    LUT2_G16_PAIR  6, s38, v38,  7, s39, v39
    LUT2_G16_PAIR  8, s40, v40,  9, s41, v41
    LUT2_G16_PAIR 10, s42, v42, 11, s43, v43
    LUT2_G16_PAIR 12, s44, v44, 13, s45, v45
    LUT2_G16_PAIR 14, s46, v46, 15, s47, v47

.Llg2_knext:
    s_add_u32       s25, s25, 32
    s_sub_u32       s26, s26, 1
    s_cmp_gt_u32    s26, 0
    s_cbranch_scc0  .Llg2_kdone
    s_waitcnt       vmcnt(0)
    v_mov_b32       v4, v5
    s_branch        .Llg2_kloop
.Llg2_kdone:

    s_add_u32       s24, s13, 16
    s_load_dwordx4  s[32:35], s[2:3], s24
    s_add_u32       s24, s13, 32
    s_load_dwordx4  s[36:39], s[2:3], s24
    s_bitcmp1_b32   s10, 29
    s_cbranch_scc1  .Llg2_ts2_wait
    s_add_u32       s24, s13, 48
    s_load_dwordx4  s[40:43], s[2:3], s24
    s_add_u32       s24, s13, 64
    s_load_dwordx4  s[44:47], s[2:3], s24
.Llg2_ts2_wait:
    s_waitcnt       lgkmcnt(0)

    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    s_lshl_b32      s29, s9, 6
    s_lshl_b32      s30, s11, 6
    v_lshlrev_b32   v21, 2, v0

    LUT2_G16_STORE  0, s32, v32
    LUT2_G16_STORE  1, s33, v33
    LUT2_G16_STORE  2, s34, v34
    LUT2_G16_STORE  3, s35, v35
    LUT2_G16_STORE  4, s36, v36
    LUT2_G16_STORE  5, s37, v37
    LUT2_G16_STORE  6, s38, v38
    LUT2_G16_STORE  7, s39, v39
    LUT2_G16_STORE  8, s40, v40
    LUT2_G16_STORE  9, s41, v41
    LUT2_G16_STORE 10, s42, v42
    LUT2_G16_STORE 11, s43, v43
    LUT2_G16_STORE 12, s44, v44
    LUT2_G16_STORE 13, s45, v45
    LUT2_G16_STORE 14, s46, v46
    LUT2_G16_STORE 15, s47, v47
    s_branch        .Llg2_exit

.Llg2_c1:
    s_load_dword    s14, s[2:3], s13
    s_add_u32       s24, s13, 16
    s_load_dword    s33, s[2:3], s24            ; keep original tok_slot[0] in s33 for store!
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s14, s14, 3
    s_load_dwordx2  s[16:17], s[0:1], s14
    s_waitcnt       lgkmcnt(0)
    s_lshl_b32      s22, s11, 6                 ; nt * 64 B
    s_add_u32       s16, s16, s22
    s_addc_u32      s17, s17, 0

    s_lshl_b32      s22, s8, 5                  ; K_bytes (FP16)
    s_mov_b32       s32, s33
    s_bitcmp1_b32   s10, 30
    s_cbranch_scc0  .Llg2_c1_xm
    s_lshr_b32      s32, s32, 3
.Llg2_c1_xm:
    s_mul_i32       s32, s32, s22

    v_lshlrev_b32   v1, 1, v0                   ; lane * 2 B
    v_lshrrev_b32   v3, 4, v0
    v_lshlrev_b32   v3, 4, v3                   ; kh * 16 B
    v_mov_b32       v32, 0

    s_lshl_b32      s24, s9, 6                  ; stride_k = N_tiles * 64 B
    s_mov_b32       s25, 0
    s_mov_b32       s26, s8
    global_load_ushort v4, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(0)

.Llg2_c1_kloop:
    LUT2_G16_DECODE v4
    LUT3_G16_XLOAD  v[12:15], s32
    s_cmp_gt_u32    s26, 1
    s_cbranch_scc0  .Llg2_c1_last
    global_load_ushort v5, v1, s[16:17] slc
    s_add_u32       s16, s16, s24
    s_addc_u32      s17, s17, 0
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    LUT3_G16_DOT    v32, v12, v13, v14, v15
    s_add_u32       s25, s25, 32
    s_sub_u32       s26, s26, 1
    s_waitcnt       vmcnt(0)
    v_mov_b32       v4, v5
    s_branch        .Llg2_c1_kloop
.Llg2_c1_last:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    LUT3_G16_DOT    v32, v12, v13, v14, v15

    s_mov_b32       s26, 0x76543210
    s_mov_b32       s27, 0xFEDCBA98
    s_lshl_b32      s29, s9, 6
    s_lshl_b32      s30, s11, 6
    v_lshlrev_b32   v21, 2, v0
    v_permlanex16_b32 v20, v32, s26, s27
    v_add_f32       v20, v32, v20
    s_mul_i32       s28, s33, s29
    s_add_u32       s28, s28, s30
    s_add_u32       s22, s6, s28
    s_addc_u32      s23, s7, 0
    v_cmp_lt_u32    vcc_lo, v0, 16
    s_and_saveexec_b32 s14, vcc_lo
    global_store_dword v21, v20, s[22:23]

.Llg2_exit:
    s_endpgm


; ============================================================================
; Wave-7 Pillar 3A: Fused Gate+Up Top-8 MoE GEMV Trampolines (grid_y = 16!)
;   Merges gate_proj (tgid_y = 0..7) and up_proj (tgid_y = 8..15) into ONE single
;   PM4 dispatch per virtual layer across all 48 layers (-48 dispatches/tok!).
;   Zero extra VGPRs, zero extra LDS, 0-ULP bit-exact jump into v3/lut3/lut2.
;
;   User SGPRs (16):
;     s[0:1]   = gate_ptrs_va (uint64_t[128])
;     s[2:3]   = router_idx_va (uint32_t[8])
;     s[4:5]   = x_rot_g_va (shared FP16[2, K]: gate at +0, up at +K*2)
;     s[6:7]   = y_gate_va (FP32[8, N])
;     s8       = K_tiles
;     s9       = N_tiles
;     s10      = k_bits | flags (bit31=f16, bit30=shared_gu)
;     s11      = x_stride_elems (0 when shared)
;     s[12:13] = up_ptrs_va (uint64_t[128])
;     s[14:15] = y_up_va (FP32[8, N])
;   System SGPRs (needs_tgid_y=1): s16=tgid_x, s17=tgid_y (0..15)
; ============================================================================
.macro EXL3_GU16_TRAMPOLINE target_sym
    s_cmp_lt_u32    s17, 8
    s_cbranch_scc1  1f
    s_mov_b32       s0, s12
    s_mov_b32       s1, s13
    s_mov_b32       s6, s14
    s_mov_b32       s7, s15
    s_sub_u32       s17, s17, 8
    s_lshl_b32      s18, s8, 5                  ; K_tiles * 16 * 2 B = K * 2 B
    s_add_u32       s4, s4, s18
    s_addc_u32      s5, s5, 0
1:
    s_mov_b32       s12, s16
    s_mov_b32       s13, s17
    s_branch        \target_sym
.endm

.globl exl3_trellis_gate_up_top8_v4
.p2align 8
.type exl3_trellis_gate_up_top8_v4,@function
exl3_trellis_gate_up_top8_v4:
    EXL3_GU16_TRAMPOLINE .Lv3_body
    .space 64, 0

.globl exl3_lut3_gate_up_top8
.p2align 8
.type exl3_lut3_gate_up_top8,@function
exl3_lut3_gate_up_top8:
    EXL3_GU16_TRAMPOLINE .Llut3v_body
    .space 64, 0

.globl exl3_lut2_gate_up_top8
.p2align 8
.type exl3_lut2_gate_up_top8,@function
exl3_lut2_gate_up_top8:
    EXL3_GU16_TRAMPOLINE .Llut2v_body
    .space 64, 0


; ============================================================================
; 30. exl3_trellis_gate_up_swiglu_top8 (P4 Lossless Dual-Acc Fused M=1 MoE)
;     True Dual-Accumulator Fused Gate+Up EXL3 GEMV + H128(gate)*gate_svh +
;     H128(up)*up_svh + Softcapped(4/25) SwiGLU + *down_suh + H128 -> FP16!
;     - 8 Wave32s/WG (block_x=256) compute 8*16 = 128 cols = 1 exact H128 block!
;     - Eliminates -48 dispatches, -48 full GPU barriers, and -14.16 MB/tok
;       of ffn_gate/ffn_up DRAM write+read roundtrips with 0-ULP bit-exact parity!
;     - 48 VGPRs (<= 64 -> 16 waves/SIMD = 100% max occupancy), 48 SGPRs, 1024 B LDS
;       (0 bank conflicts), 100% hidden 2-slot VMEM+bpermute pipeline!
;
; User SGPRs (12):
;   s[0:1] = layer_ptrs_va (base of contiguous 9x128x8 layer ptr table:
;                           +0=gate_tr, +2048=gate_svh, +3072=up_tr,
;                           +5120=up_svh, +7168=down_suh)
;   s[2:3] = router_idx_va (uint32_t[8], or 0 for direct slot s = tgid_y;
;                           0xFFFFFFFF sentinel early-exits all 8 waves)
;   s[4:5] = xrot_g_va     (FP16[K] gate x_rot; up x_rot at +K*2 unless bit 29)
;   s[6:7] = out_inter_va  (FP16[8, N] if bit 28, else FP32[8, N])
;   s8     = K_tiles       (K / 16, e.g. 144)
;   s9     = N_tiles       (N / 16, multiple of 8, e.g. 72)
;   s10    = k_bits_flags  (bits 0..7=k_bits(2|3), bit27=plain_silu,
;                           bit28=out_f16, bit29=same_xrot_gu,
;                           bit30=shared_xrot, bit31=xrot_f16)
;   s11    = x_stride_elems (0 when shared_xrot)
; System SGPRs (needs_tgid_y=true):
;   s12    = tgid_x        (H128 block 0 .. N_tiles/8 - 1, e.g. 0..8)
;   s13    = tgid_y        (expert slot s, 0..7)
; Grid: (N_tiles / 8, 8, 1), Block: (256, 1, 1), VGPRs: 48, SGPRs: 48, LDS: 1024 B
; ============================================================================
.macro EXL3_GU_STEP8_K2_F16_H1 xhi, a0, a1
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1,  v11, v10, v2

    v_and_b32           v13, 0xFFFF, v1
    v_bfe_u32           v29, v1, 2, 16
    v_bfe_u32           v30, v1, 8, 16
    v_bfe_u32           v32, v1, 10, 16
    v_mul_u32_u24       v5,  s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      \a1, v15, \xhi, \a1 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a0, v37, \xhi, \a0 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a1, v36, \xhi, \a1 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      \a0, v38, \xhi, \a0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
.endm

.macro EXL3_GU_STEP8_K2_F16_H2 xlo, a0, a1
    v_bfe_u32           v13, v1, 4, 16
    v_bfe_u32           v29, v1, 6, 16
    v_bfe_u32           v30, v1, 12, 16
    v_bfe_u32           v32, v1, 14, 16
    v_mul_u32_u24       v5,  s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      \a1, v15, \xlo, \a1 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a0, v37, \xlo, \a0 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a1, v36, \xlo, \a1 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      \a0, v38, \xlo, \a0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    s_setprio           0
.endm

.macro EXL3_GU_STEP8_K3_F16_H1 xhi, a0, a1
    s_setprio           PRIO_COMPUTE
    v_alignbit_b32      v1,  v11, v10, v2
    v_lshrrev_b32       v12, v2,  v11
    v_alignbit_b32      v12, v12, v1, 18

    v_and_b32           v13, 0xFFFF, v1
    v_bfe_u32           v29, v1, 3, 16
    v_bfe_u32           v30, v1, 12, 16
    v_bfe_u32           v32, v1, 15, 16
    v_mul_u32_u24       v5,  s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      \a1, v15, \xhi, \a1 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a0, v37, \xhi, \a0 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a1, v36, \xhi, \a1 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      \a0, v38, \xhi, \a0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
.endm

.macro EXL3_GU_STEP8_K3_F16_H2 xlo, a0, a1
    v_bfe_u32           v13, v1, 6, 16
    v_bfe_u32           v29, v1, 9, 16
    v_and_b32           v30, 0xFFFF, v12
    v_bfe_u32           v32, v12, 3, 16
    v_mul_u32_u24       v5,  s16, v13
    v_mul_u32_u24       v33, s16, v29
    v_mul_u32_u24       v34, s16, v30
    v_mul_u32_u24       v35, s16, v32
    v_mul_u32_u24       v15, s17, v13
    v_mul_u32_u24       v36, s17, v29
    v_mul_u32_u24       v37, s17, v30
    v_mul_u32_u24       v38, s17, v32
    v_lshl_add_u32      v15, v15, 16, v5
    v_lshl_add_u32      v36, v36, 16, v33
    v_lshl_add_u32      v37, v37, 16, v34
    v_lshl_add_u32      v38, v38, 16, v35
    v_and_b32           v15, s18, v15
    v_and_b32           v36, s18, v36
    v_and_b32           v37, s18, v37
    v_and_b32           v38, s18, v38
    v_xor_b32           v15, s22, v15
    v_xor_b32           v36, s22, v36
    v_xor_b32           v37, s22, v37
    v_xor_b32           v38, s22, v38
    v_dot2_f32_f16      \a1, v15, \xlo, \a1 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a0, v37, \xlo, \a0 op_sel:[0,1,0] op_sel_hi:[1,1,0]
    v_dot2_f32_f16      \a1, v36, \xlo, \a1 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    v_dot2_f32_f16      \a0, v38, \xlo, \a0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
    s_setprio           0
.endm

.macro GU_TANH_F32 dst, src, t1, t2
    v_and_b32       \t1, 0x7FFFFFFF, \src
    v_and_b32       \t2, 0x80000000, \src
    v_mul_f32       \t1, 0xC038AA3B, \t1
    v_exp_f32       \t1, \t1
    v_sub_f32       \dst, 1.0, \t1
    v_add_f32       \t1, 1.0, \t1
    v_rcp_f32       \t1, \t1
    v_mul_f32       \dst, \dst, \t1
    v_or_b32        \dst, \dst, \t2
.endm

.macro GU_WHT128_B4 va, vb, vc, vd, t0, t1, t2, t3, t_a, s_p0, s_p1, s_inv
    .irp stg, 0,1,2,3
        v_lshlrev_b32   \t_a, (31 - \stg), v0
        v_and_b32       \t_a, 0x80000000, \t_a
        v_xor_b32       \t0, \va, \t_a
        v_xor_b32       \t1, \vb, \t_a
        v_xor_b32       \t2, \vc, \t_a
        v_xor_b32       \t3, \vd, \t_a
        .if \stg == 0
            v_add_f32_dpp \va, \va, \t0 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:1 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:1 row_mask:0xf bank_mask:0xf
        .elseif \stg == 1
            v_add_f32_dpp \va, \va, \t0 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:2 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:2 row_mask:0xf bank_mask:0xf
        .elseif \stg == 2
            v_add_f32_dpp \va, \va, \t0 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:4 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:4 row_mask:0xf bank_mask:0xf
        .else
            v_add_f32_dpp \va, \va, \t0 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vb, \vb, \t1 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vc, \vc, \t2 row_xmask:8 row_mask:0xf bank_mask:0xf
            v_add_f32_dpp \vd, \vd, \t3 row_xmask:8 row_mask:0xf bank_mask:0xf
        .endif
    .endr

    v_lshlrev_b32   \t_a, 27, v0
    v_and_b32       \t_a, 0x80000000, \t_a
    v_permlanex16_b32 \t0, \va, \s_p0, \s_p1
    v_permlanex16_b32 \t1, \vb, \s_p0, \s_p1
    v_permlanex16_b32 \t2, \vc, \s_p0, \s_p1
    v_permlanex16_b32 \t3, \vd, \s_p0, \s_p1
    v_xor_b32       \va, \va, \t_a
    v_xor_b32       \vb, \vb, \t_a
    v_xor_b32       \vc, \vc, \t_a
    v_xor_b32       \vd, \vd, \t_a
    v_add_f32       \va, \va, \t0
    v_add_f32       \vb, \vb, \t1
    v_add_f32       \vc, \vc, \t2
    v_add_f32       \vd, \vd, \t3

    v_add_f32       \t0, \va, \vb
    v_sub_f32       \t1, \va, \vb
    v_mov_b32       \va, \t0
    v_mov_b32       \vb, \t1
    v_add_f32       \t0, \vc, \vd
    v_sub_f32       \t1, \vc, \vd
    v_mov_b32       \vc, \t0
    v_mov_b32       \vd, \t1

    v_add_f32       \t0, \va, \vc
    v_sub_f32       \t1, \va, \vc
    v_mov_b32       \va, \t0
    v_mov_b32       \vc, \t1
    v_add_f32       \t0, \vb, \vd
    v_sub_f32       \t1, \vb, \vd
    v_mov_b32       \vb, \t0
    v_mov_b32       \vd, \t1

    v_mul_f32       \va, \s_inv, \va
    v_mul_f32       \vb, \s_inv, \vb
    v_mul_f32       \vc, \s_inv, \vc
    v_mul_f32       \vd, \s_inv, \vd
.endm

.globl exl3_trellis_gate_up_swiglu_top8
.p2align 8
.type exl3_trellis_gate_up_swiglu_top8,@function
exl3_trellis_gate_up_swiglu_top8:
    ; 8 waves/WG (block_x=256): wave_id = v0 >> 5 (s26 in 0..7), lane_id = v0 & 31
    v_lshrrev_b32       v1, 5, v0
    v_readfirstlane_b32 s26, v1
    v_and_b32           v0, 31, v0

    ; Uniform WG-level bounds checks BEFORE any s_barrier (all 8 waves agree!)
    s_lshl_b32          s27, s12, 3             ; blk * 8
    s_cmp_lt_u32        s27, s9                 ; (blk * 8) < N_tiles?
    s_cbranch_scc0      .Lgu_exit
    s_cmp_eq_u32        s8, 0
    s_cbranch_scc1      .Lgu_exit
    s_add_u32           s27, s27, s26           ; n_tile = blk * 8 + wave_id

    ; Save flags (s25) and mask k_bits (s10 in {2, 3})
    s_mov_b32           s25, s10
    s_bitcmp1_b32       s25, 30                 ; shared_xrot?
    s_cselect_b32       s11, 0, s11
    s_and_b32           s10, s10, 0xFF

    ; Resolve expert_id (s14): router_idx[s13] if router_idx_va != 0 else s13
    s_or_b32            s14, s2, s3
    s_cmp_eq_u32        s14, 0
    s_cbranch_scc1      .Lgu_direct
    s_lshl_b32          s14, s13, 2
    s_load_dword        s14, s[2:3], s14
    s_waitcnt           lgkmcnt(0)
    s_cmp_eq_u32        s14, -1                 ; --turbo-topk sentinel -> all 8 waves exit!
    s_cbranch_scc1      .Lgu_exit
    s_branch            .Lgu_load_ptrs
.Lgu_direct:
    s_mov_b32           s14, s13
.Lgu_load_ptrs:
    ; Preserve layer_ptrs_va in s[2:3] for Wave 0 scale pointer loads!
    s_mov_b32           s2, s0
    s_mov_b32           s3, s1
    s_lshl_b32          s24, s14, 3             ; eid * 8 B
    s_add_u32           s23, s24, 3072          ; + 3 * 1024 B (up_trellis_ptrs)
    s_load_dwordx2      s[0:1],   s[2:3], s24   ; gate_trellis_va
    s_load_dwordx2      s[28:29], s[2:3], s23   ; up_trellis_va
    s_waitcnt           lgkmcnt(0)

    ; xrot_g_ptr (s[4:5]) + xrot_u_ptr (s[30:31] = s[4:5] + (same_xrot_gu ? 0 : K_tiles*32))
    s_mul_i32           s23, s13, s11
    s_lshl_b32          s23, s23, 1             ; FP16 stride * 2 B
    s_add_u32           s4, s4, s23
    s_addc_u32          s5, s5, 0
    s_lshl_b32          s24, s8, 5              ; K_tiles * 16 * 2 B = K * 2 B
    s_bitcmp1_b32       s25, 29                 ; bit 29: same_xrot_gu?
    s_cselect_b32       s24, 0, s24
    s_add_u32           s30, s4, s24
    s_addc_u32          s31, s5, 0

    ; Trellis tile geometry: tile_bytes = 32*k_bits, k_row_stride = N_tiles*tile_bytes
    s_lshl_b32          s15, s10, 5             ; tile_bytes
    s_mul_i32           s20, s9, s15            ; k_row_stride_bytes
    s_lshl_b32          s21, s10, 3             ; tile_dwords (16 or 24)
    s_mul_i32           s16, s27, s15           ; n_tile * tile_bytes
    s_add_u32           s0, s0, s16
    s_addc_u32          s1, s1, 0
    s_add_u32           s28, s28, s16
    s_addc_u32          s29, s29, 0

    ; Clamped coalesced weight dword offset: min(lane, tile_dwords - 1) * 4
    s_sub_u32           s23, s21, 1
    v_min_u32           v7, s23, v0
    v_lshlrev_b32       v7, 2, v7

    ; Official exl3_dq.cuh bpermute addresses: v3=i2*4 (LO), v4=i0*4 (HI), v2=s2
    EXL3_DQ_OFFSETS     v4, v3, v2, v5, s10, s21

    ; Full-rate u24 MCG constants
    s_mov_b32           s16, 0x00001FED
    s_mov_b32           s17, 0x0000CBAC
    s_mov_b32           s18, 0x8FFF8FFF
    s_mov_b32           s22, 0x3B603B60

    ; Zero gate (v16, v17) and up (v39, v40) accumulators
    v_mov_b32           v16, 0
    v_mov_b32           v17, 0
    v_mov_b32           v39, 0
    v_mov_b32           v40, 0

    ; FP16 x_rot lane offsets: (lane & 3) * 4 B (lo) and +16 B (hi)
    v_and_b32           v6, 3, v0
    v_lshlrev_b32       v6, 2, v6
    v_add_nc_u32        v8, 16, v6

    ; U11 Depth-3 3-Slot Prefetch Pipeline (Slot A: v9/v20/v18/v19/v41/v42,
    ;   Slot B: v24/v25/v27/v28/v43/v44, Slot C: v45/v46/v47/v48/v49/v50)
    ; Prologue: issue Slot A (kt=0) and, if K_tiles > 1, Slot B (kt=1) -> 12 VMEM loads in flight!
    global_load_dword   v9,  v7, s[0:1]   slc
    global_load_dword   v20, v7, s[28:29] slc
    global_load_dword   v18, v6, s[4:5]
    global_load_dword   v19, v8, s[4:5]
    global_load_dword   v41, v6, s[30:31]
    global_load_dword   v42, v8, s[30:31]

    s_mov_b32           s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_single_tile

    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v24, v7, s[0:1]   slc
    global_load_dword   v25, v7, s[28:29] slc
    global_load_dword   v27, v6, s[4:5]
    global_load_dword   v28, v8, s[4:5]
    global_load_dword   v43, v6, s[30:31]
    global_load_dword   v44, v8, s[30:31]
    s_mov_b32           s19, 2

    s_cmp_eq_u32        s10, 2
    s_cbranch_scc1      .Lgu_k2_entry

    ; ======================== K=3 DEPTH-3 3-SLOT PIPELINE ========================
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k3_tail_AB
.Lgu_k3_pp:
    ; Step A: issue Slot C (kt) -> wait vmcnt(12) for Slot A (B & C stay in flight!) -> compute A
    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v45, v7, s[0:1]   slc
    global_load_dword   v46, v7, s[28:29] slc
    global_load_dword   v47, v6, s[4:5]
    global_load_dword   v48, v8, s[4:5]
    global_load_dword   v49, v6, s[30:31]
    global_load_dword   v50, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K3_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v41, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k3_tail_BC

    ; Step B: issue Slot A (kt) -> wait vmcnt(12) for Slot B (C & A stay in flight!) -> compute B
    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v9,  v7, s[0:1]   slc
    global_load_dword   v20, v7, s[28:29] slc
    global_load_dword   v18, v6, s[4:5]
    global_load_dword   v19, v8, s[4:5]
    global_load_dword   v41, v6, s[30:31]
    global_load_dword   v42, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K3_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v43, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k3_tail_CA

    ; Step C: issue Slot B (kt) -> wait vmcnt(12) for Slot C (A & B stay in flight!) -> compute C
    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v24, v7, s[0:1]   slc
    global_load_dword   v25, v7, s[28:29] slc
    global_load_dword   v27, v6, s[4:5]
    global_load_dword   v28, v8, s[4:5]
    global_load_dword   v43, v6, s[30:31]
    global_load_dword   v44, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K3_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v49, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc1      .Lgu_k3_pp

.Lgu_k3_tail_AB:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K3_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v41, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K3_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v43, v39, v40
    s_branch            .Lgu_reduce

.Lgu_k3_tail_BC:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K3_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v43, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K3_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v49, v39, v40
    s_branch            .Lgu_reduce

.Lgu_k3_tail_CA:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K3_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v49, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K3_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v41, v39, v40
    s_branch            .Lgu_reduce

    ; ======================== K=2 DEPTH-3 3-SLOT PIPELINE ========================
.Lgu_k2_entry:
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k2_tail_AB
.Lgu_k2_pp:
    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v45, v7, s[0:1]   slc
    global_load_dword   v46, v7, s[28:29] slc
    global_load_dword   v47, v6, s[4:5]
    global_load_dword   v48, v8, s[4:5]
    global_load_dword   v49, v6, s[30:31]
    global_load_dword   v50, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K2_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v41, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k2_tail_BC

    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v9,  v7, s[0:1]   slc
    global_load_dword   v20, v7, s[28:29] slc
    global_load_dword   v18, v6, s[4:5]
    global_load_dword   v19, v8, s[4:5]
    global_load_dword   v41, v6, s[30:31]
    global_load_dword   v42, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K2_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v43, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc0      .Lgu_k2_tail_CA

    s_add_u32           s0,  s0,  s20
    s_addc_u32          s1,  s1,  0
    s_add_u32           s28, s28, s20
    s_addc_u32          s29, s29, 0
    s_add_u32           s4,  s4,  32
    s_addc_u32          s5,  s5,  0
    s_add_u32           s30, s30, 32
    s_addc_u32          s31, s31, 0
    global_load_dword   v24, v7, s[0:1]   slc
    global_load_dword   v25, v7, s[28:29] slc
    global_load_dword   v27, v6, s[4:5]
    global_load_dword   v28, v8, s[4:5]
    global_load_dword   v43, v6, s[30:31]
    global_load_dword   v44, v8, s[30:31]

    s_waitcnt           vmcnt(12)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K2_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v49, v39, v40

    s_add_u32           s19, s19, 1
    s_cmp_lt_u32        s19, s8
    s_cbranch_scc1      .Lgu_k2_pp

.Lgu_k2_tail_AB:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K2_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v41, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K2_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v43, v39, v40
    s_branch            .Lgu_reduce

.Lgu_k2_tail_BC:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v24
    ds_bpermute_b32     v11, v4, v24
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v28, v16, v17
    ds_bpermute_b32     v10, v3, v25
    ds_bpermute_b32     v11, v4, v25
    EXL3_GU_STEP8_K2_F16_H2 v27, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v44, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v43, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K2_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v49, v39, v40
    s_branch            .Lgu_reduce

.Lgu_k2_tail_CA:
    s_waitcnt           vmcnt(6)
    ds_bpermute_b32     v10, v3, v45
    ds_bpermute_b32     v11, v4, v45
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v48, v16, v17
    ds_bpermute_b32     v10, v3, v46
    ds_bpermute_b32     v11, v4, v46
    EXL3_GU_STEP8_K2_F16_H2 v47, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v50, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v49, v39, v40
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K2_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v41, v39, v40
    s_branch            .Lgu_reduce

.Lgu_single_tile:
    s_waitcnt           vmcnt(0)
    ds_bpermute_b32     v10, v3, v9
    ds_bpermute_b32     v11, v4, v9
    s_waitcnt           lgkmcnt(0)
    s_cmp_eq_u32        s10, 2
    s_cbranch_scc1      .Lgu_s1_k2
    EXL3_GU_STEP8_K3_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K3_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K3_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K3_F16_H2 v41, v39, v40
    s_branch            .Lgu_reduce
.Lgu_s1_k2:
    EXL3_GU_STEP8_K2_F16_H1 v19, v16, v17
    ds_bpermute_b32     v10, v3, v20
    ds_bpermute_b32     v11, v4, v20
    EXL3_GU_STEP8_K2_F16_H2 v18, v16, v17
    s_waitcnt           lgkmcnt(0)
    EXL3_GU_STEP8_K2_F16_H1 v42, v39, v40
    EXL3_GU_STEP8_K2_F16_H2 v41, v39, v40

    ; ======================== 8-WAVE LDS HANDOFF -> WAVE 0 WHT128+SWIGLU+H128 ========================
.Lgu_reduce:
    ; Exact DPP16 4-lane quad reduction for gate (v16, v17) and up (v39, v40)
    v_add_f32_dpp       v16, v16, v16 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v17, v17, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v39, v39, v39 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v40, v40, v40 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v16, v16, v16 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v17, v17, v17 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v39, v39, v39 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
    v_add_f32_dpp       v40, v40, v40 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf

    ; Only lanes (lane & 3) == 0 write 16 gate floats to LDS[wave*64..] and 16 up floats to LDS[512+wave*64..]
    ; 0 bank conflicts: 8 active lanes hit 8 distinct banks!
    v_and_b32           v22, 3, v0
    v_cmp_eq_u32        vcc_lo, 0, v22
    s_and_saveexec_b32  s23, vcc_lo
    v_and_b32           v22, -4, v0             ; (lane >> 2) * 4 B (0..28)
    s_lshl_b32          s24, s26, 6             ; wave_id * 64 B
    v_add_nc_u32        v22, s24, v22           ; wave_id * 64 + col0 * 4 B
    ds_write_b32        v22, v16 offset:0       ; gate[wave*16 + col0]
    ds_write_b32        v22, v17 offset:32      ; gate[wave*16 + col0 + 8]
    ds_write_b32        v22, v39 offset:512     ; up[wave*16 + col0]
    ds_write_b32        v22, v40 offset:544     ; up[wave*16 + col0 + 8]
    s_mov_b32           exec_lo, s23            ; restore full Wave32 mask before barrier!
    s_waitcnt           lgkmcnt(0)
    s_barrier

    ; Waves 1..7 exit immediately; Wave 0 performs exact FUSED WHT128*svh + SwiGLU + *down_suh + WHT128!
    s_cmp_eq_u32        s26, 0
    s_cbranch_scc0      .Lgu_exit

    ; Load gate_svh (+2048), up_svh (+5120), down_suh (+7168) pointers from layer_ptrs_va (s[2:3])
    s_lshl_b32          s24, s14, 3             ; eid * 8 B
    s_add_u32           s23, s24, 2048
    s_load_dwordx2      s[32:33], s[2:3], s23   ; gate_svh_va
    s_add_u32           s23, s24, 5120
    s_load_dwordx2      s[34:35], s[2:3], s23   ; up_svh_va
    s_add_u32           s23, s24, 7168
    s_load_dwordx2      s[36:37], s[2:3], s23   ; down_suh_va

    ; Overlap 0-conflict LDS reads of all 128 gate (v[4:7]) & 128 up (v[8:11]) floats!
    v_lshlrev_b32       v1, 2, v0               ; lane * 4 B
    v_lshlrev_b32       v2, 1, v0               ; lane * 2 B
    ds_read_b32         v4,  v1 offset:0
    ds_read_b32         v5,  v1 offset:128
    ds_read_b32         v6,  v1 offset:256
    ds_read_b32         v7,  v1 offset:384
    ds_read_b32         v8,  v1 offset:512
    ds_read_b32         v9,  v1 offset:640
    ds_read_b32         v10, v1 offset:768
    ds_read_b32         v11, v1 offset:896
    s_waitcnt           lgkmcnt(0)

    ; Add blk * 256 B to scale pointers and fire all 12 FP16 scale loads BEFORE WHT128(gate)!
    s_lshl_b32          s23, s12, 8             ; blk * 256 B
    s_add_u32           s32, s32, s23
    s_addc_u32          s33, s33, 0
    s_add_u32           s34, s34, s23
    s_addc_u32          s35, s35, 0
    s_add_u32           s36, s36, s23
    s_addc_u32          s37, s37, 0

    global_load_ushort  v12, v2, s[32:33] offset:0
    global_load_ushort  v13, v2, s[32:33] offset:64
    global_load_ushort  v14, v2, s[32:33] offset:128
    global_load_ushort  v15, v2, s[32:33] offset:192
    global_load_ushort  v16, v2, s[34:35] offset:0
    global_load_ushort  v17, v2, s[34:35] offset:64
    global_load_ushort  v18, v2, s[34:35] offset:128
    global_load_ushort  v19, v2, s[34:35] offset:192
    global_load_ushort  v20, v2, s[36:37] offset:0
    global_load_ushort  v21, v2, s[36:37] offset:64
    global_load_ushort  v22, v2, s[36:37] offset:128
    global_load_ushort  v23, v2, s[36:37] offset:192

    s_mov_b32           s38, 0x76543210
    s_mov_b32           s39, 0xFEDCBA98
    s_mov_b32           s40, 0x3DB504F3         ; 1 / sqrt(128)

    ; 1) g = H128(gate) * gate_svh (hides all 12 scale loads!)
    GU_WHT128_B4        v4, v5, v6, v7, v24, v25, v26, v27, v28, s38, s39, s40
    s_waitcnt           vmcnt(0)
    v_cvt_f32_f16       v12, v12
    v_cvt_f32_f16       v13, v13
    v_cvt_f32_f16       v14, v14
    v_cvt_f32_f16       v15, v15
    v_mul_f32           v4, v4, v12
    v_mul_f32           v5, v5, v13
    v_mul_f32           v6, v6, v14
    v_mul_f32           v7, v7, v15

    ; 2) u = H128(up) * up_svh
    GU_WHT128_B4        v8, v9, v10, v11, v24, v25, v26, v27, v28, s38, s39, s40
    v_cvt_f32_f16       v16, v16
    v_cvt_f32_f16       v17, v17
    v_cvt_f32_f16       v18, v18
    v_cvt_f32_f16       v19, v19
    v_mul_f32           v8,  v8,  v16
    v_mul_f32           v9,  v9,  v17
    v_mul_f32           v10, v10, v18
    v_mul_f32           v11, v11, v19

    ; 3) Softcapped SwiGLU (4.0 / 25.0) or plain SiLU (bit 27), then * down_suh (v[20:23])
    s_bitcmp1_b32       s25, 27
    s_cbranch_scc1      .Lgu_silu
    .irp k, 0,1,2,3
        v_mul_f32       v24, 0xBFB8AA3B, v[4+\k]
        v_exp_f32       v24, v24
        v_add_f32       v24, 1.0, v24
        v_rcp_f32       v24, v24
        v_mul_f32       v25, 0x3E800000, v[4+\k]
        GU_TANH_F32     v25, v25, v26, v27
        v_mul_f32       v25, 0x40800000, v25
        v_mul_f32       v26, 0x3D23D70A, v[8+\k]
        GU_TANH_F32     v26, v26, v27, v28
        v_mul_f32       v26, 0x41C80000, v26
        v_mul_f32       v[4+\k], v25, v24
        v_mul_f32       v[4+\k], v[4+\k], v26
        v_cvt_f32_f16   v24, v[20+\k]
        v_mul_f32       v[4+\k], v[4+\k], v24
    .endr
    s_branch            .Lgu_h128_out

.Lgu_silu:
    .irp k, 0,1,2,3
        v_mul_f32       v24, 0xBFB8AA3B, v[4+\k]
        v_exp_f32       v24, v24
        v_add_f32       v24, 1.0, v24
        v_rcp_f32       v24, v24
        v_mul_f32       v[4+\k], v[4+\k], v24
        v_mul_f32       v[4+\k], v[4+\k], v[8+\k]
        v_cvt_f32_f16   v24, v[20+\k]
        v_mul_f32       v[4+\k], v[4+\k], v24
    .endr

.Lgu_h128_out:
    ; 4) out = H128(inter * down_suh)
    GU_WHT128_B4        v4, v5, v6, v7, v24, v25, v26, v27, v28, s38, s39, s40

    ; Output base: (slot * N + blk * 128) * (out_f16 ? 2 : 4)
    s_lshl_b32          s23, s9, 4              ; N = N_tiles * 16
    s_mul_i32           s23, s13, s23           ; slot * N
    s_lshl_b32          s24, s12, 7             ; blk * 128
    s_add_u32           s23, s23, s24           ; elem_off
    s_bitcmp1_b32       s25, 28                 ; bit 28: out_is_f16?
    s_cbranch_scc1      .Lgu_store_f16

    s_lshl_b32          s23, s23, 2             ; * 4 B (FP32)
    s_add_u32           s6, s6, s23
    s_addc_u32          s7, s7, 0
    global_store_dword  v1, v4, s[6:7] offset:0
    global_store_dword  v1, v5, s[6:7] offset:128
    global_store_dword  v1, v6, s[6:7] offset:256
    global_store_dword  v1, v7, s[6:7] offset:384
    s_endpgm

.Lgu_store_f16:
    s_lshl_b32          s23, s23, 1             ; * 2 B (FP16)
    s_add_u32           s6, s6, s23
    s_addc_u32          s7, s7, 0
    v_cvt_f16_f32       v4, v4
    v_cvt_f16_f32       v5, v5
    v_cvt_f16_f32       v6, v6
    v_cvt_f16_f32       v7, v7
    global_store_short  v2, v4, s[6:7] offset:0
    global_store_short  v2, v5, s[6:7] offset:64
    global_store_short  v2, v6, s[6:7] offset:128
    global_store_short  v2, v7, s[6:7] offset:192

.Lgu_exit:
    s_endpgm
    .space 64, 0
