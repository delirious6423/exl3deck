; ============================================================================
; inkling2_aux_ops.s — Stage 1 Inkling-2-Mini & DFlash2 Exact Aux Kernels
;                      (gfx1033 / RDNA 2, Wave32, 100% verified vs upstream
;                       modeling_inkling2_loop.py & inkling2.cpp)
;
; Kernels (11 total, ALL support both M=1 and M-batched, ZERO ABI changes to
; existing 65 kernels):
;   1. l2_clip_logscale_m           — Q/K/R Scaled/Unscaled L2Clip + LogScale + V RMSNorm
;   2. sconv4_static_m              — Inkling2LoopShortConvolution (conv + x) / sqrt(5)
;   3. sconv4_dynamic_kv_m          — Inkling2LoopDynamicShortConvolution (conv + x) / 3
;   4. attn_res_mix_m               — Inkling2LoopBlockAttentionResidual & Cross-Pass Msg
;   5. message_gate_r64_m           — Inkling2LoopMessageGate (rank-64 forget/gain tanh)
;   6. swiglu_softcap_mul           — Inkling2LoopSoftcappedSwiGLU (4.0 / 25.0 softcap)
;   7. logit_softcap_f32            — Final logit softcapping 30 * tanh(x / 30)
;   8. moe_router_top8_sigmoid_bias — Inkling2LoopTopKRouter (sigmoid + bias + scale=8)
;   9. rel_bias_proj_m              — rel_q[M,24,16] @ proj[16,1024] -> rel_bias[M,24,1024]
;  10. flash_attn_swa_gqa_rel       — Causal GQA-3 FP8 KV attn + rel_bias + dynamic sinks
;  11. qwen3_qknorm_rope_m          — DFlash2 Qwen3 per-head RMSNorm + half-split RoPE
;  12. dflash2_bidir_attn           — DFlash2 bidirectional (is_causal=false) 4:1 GQA attn
;  13. flash_attn_swa_gqa_rel_tree  — Stage 2 16-bit tree-mask GQA-3 attn + exact tree rel_bias
;  14. sconv4_static_tree_m         — Stage 2 tree-ancestor static SConv4 (read-only state)
;  15. sconv4_dynamic_kv_tree_m     — Stage 2 tree-ancestor dynamic KV SConv4 (read-only state)
;  16. kv_compact_branch_fp8        — Stage 2 in-place topological KV cache branch compaction
;  17. flash_attn_swa_gqa_rel_splitk — Split-K M=1 GQA-3 FP8 KV attn + rel_bias (partials)
;  18. flash_attn_rel_merge_splitk   — Merge Split-K partials + dynamic sinks + sigmoid(gate)
;  19. df2_conv2_m                   — DFlash2 GroupedDynamicCausalConv prepare (FP16) & finish_add (FP32)
;  20. message_gate_r64_down_m       — Parallel 64-WG/tok MessageGate down-proj + RMSNorm -> z[M,64]
;  21. message_gate_r64_up_m         — Parallel (D/4)-WG/tok MessageGate forget/gain + tanh -> out[M,D]
;  22. attn_res_mix_scores_m         — Parallel (B+1)-WG/tok Block/Msg AttnRes inv_rms + scores
;  23. attn_res_mix_apply_m          — Parallel (D/128)-WG/tok Block/Msg AttnRes softmax + weighted mix
; ============================================================================

.text

; --- Shared Wave32 helper macros ---

.macro AUX_WAVE32_SUM v, tmp
    ; Zero-LDS RDNA 2 DPP16 row_xmask Wave32 reduction (eliminates 4 ds_swizzle + 4 lgkmcnt stalls!)
    v_add_f32_dpp   \v, \v, \v row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   \v, \v, \v row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \v, 0, 0
    v_add_f32       \v, \v, \tmp
.endm

; NaN-free tanh(x) for all finite floats:
;   t = (1 - exp2(-2*log2(e)*|x|)) / (1 + exp2(-2*log2(e)*|x|)) * sign(x)
.macro AUX_TANH_F32 dst, src, t1, t2
    v_and_b32       \t1, 0x7FFFFFFF, \src       ; |x|
    v_and_b32       \t2, 0x80000000, \src       ; sign bit
    v_mul_f32       \t1, 0xC038AA3B, \t1        ; -2 * log2(e) * |x| <= 0
    v_exp_f32       \t1, \t1                    ; e in [0, 1]
    v_sub_f32       \dst, 1.0, \t1              ; 1 - e
    v_add_f32       \t1, 1.0, \t1               ; 1 + e
    v_rcp_f32       \t1, \t1
    v_mul_f32       \dst, \dst, \t1
    v_or_b32        \dst, \dst, \t2
.endm

; FP8 E4M3FN -> FP32 decode (exact, matches inkling2_decode_ops.s)
.macro AUX_DECODE_FP8 dst, src, t1, t2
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

; Exact scalar unsigned modulo: s_dst = s_val % s_mod (valid for s_val < 2^24, any s_mod >= 1)
.macro AUX_MOD_U32 s_dst, s_val, s_mod, s_tmp, v_t1, v_t2, lbl
    v_cvt_f32_u32   \v_t1, \s_mod
    v_rcp_f32       \v_t1, \v_t1
    v_cvt_f32_u32   \v_t2, \s_val
    v_mul_f32       \v_t1, \v_t2, \v_t1
    v_cvt_u32_f32   \v_t1, \v_t1
    v_readfirstlane_b32 \s_tmp, \v_t1
    s_mul_i32       \s_tmp, \s_tmp, \s_mod
    s_cmp_gt_u32    \s_tmp, \s_val
    s_cbranch_scc0  .Lmod_c1_\lbl
    s_sub_u32       \s_tmp, \s_tmp, \s_mod
.Lmod_c1_\lbl:
    s_sub_u32       \s_dst, \s_val, \s_tmp
    s_cmp_ge_u32    \s_dst, \s_mod
    s_cbranch_scc0  .Lmod_c2_\lbl
    s_sub_u32       \s_dst, \s_dst, \s_mod
.Lmod_c2_\lbl:
.endm

; Exact scalar unsigned integer division: s_dst = s_val / s_div (valid for s_val < 2^23, s_div >= 1)
.macro AUX_DIV_U32 s_dst, s_val, s_div, s_tmp, v_t1, v_t2, lbl
    v_cvt_f32_u32   \v_t1, \s_div
    v_rcp_f32       \v_t1, \v_t1
    v_cvt_f32_u32   \v_t2, \s_val
    v_mul_f32       \v_t1, \v_t2, \v_t1
    v_cvt_u32_f32   \v_t1, \v_t1
    v_readfirstlane_b32 \s_dst, \v_t1
    s_mul_i32       \s_tmp, \s_dst, \s_div
    s_cmp_gt_u32    \s_tmp, \s_val
    s_cbranch_scc0  .Ldiv_c1_\lbl
    s_sub_u32       \s_dst, \s_dst, 1
    s_sub_u32       \s_tmp, \s_tmp, \s_div
.Ldiv_c1_\lbl:
    s_sub_u32       \s_tmp, \s_val, \s_tmp
    s_cmp_ge_u32    \s_tmp, \s_div
    s_cbranch_scc0  .Ldiv_c2_\lbl
    s_add_u32       \s_dst, \s_dst, 1
.Ldiv_c2_\lbl:
.endm


; ============================================================================
; 1. l2_clip_logscale_m
;    Per-head Scaled/Unscaled L2Clip + optional LogScale + V UnweightedRMSNorm!
;
;    User SGPRs (11):
;      s[0:1] = x_ptr         (FP32[M, H, D])
;      s[2:3] = scale_ptr     (BF16[H, D], ignored if !(flags & 1))
;      s[4:5] = y_ptr         (FP32[M, H, D], may alias x_ptr)
;      s6     = D             (16 or 128, any D <= 128)
;      s7     = H             (num_heads: 24 or 8)
;      s8     = threshold_bits (FP32 bits: 22.627417=0x41B504F3, 8.0=0x41000000)
;      s9     = pos0          (starting token pos for m=0)
;      s10    = flags_M       (bits[3:0]=flags: 1=has_scale, 2=v_rmsnorm, 4=log_scale;
;                              bits[31:16]=M_tokens; if M<=1 guards tgid_y=0!)
;    System SGPRs: s11 = tgid_x (head h), s12 = tgid_y (token m)
;    Launch: vgprs=24, sgprs=32, user_sgprs=11, lds_bytes=0, needs_tgid_y=true,
;            grid=(H, M, 1), block=(32, 1, 1)
; ============================================================================
.globl l2_clip_logscale_m
.p2align 8
.type l2_clip_logscale_m,@function

l2_clip_logscale_m:
    s_lshr_b32      s13, s10, 16                ; M_tokens
    s_cmp_le_u32    s13, 1
    s_cselect_b32   s14, 0, s12                 ; m (guarded if M <= 1)
    s_and_b32       s15, s10, 0xF               ; flags

    ; Base byte offset for (m, h): ((m * H) + h) * D * 4
    s_mul_i32       s16, s14, s7
    s_add_u32       s16, s16, s11
    s_mul_i32       s16, s16, s6
    s_lshl_b32      s16, s16, 2
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s4, s4, s16
    s_addc_u32      s5, s5, 0

    ; Scale byte offset for head h: h * D * 2 (BF16)
    s_mul_i32       s17, s11, s6
    s_lshl_b32      s17, s17, 1
    s_add_u32       s2, s2, s17
    s_addc_u32      s3, s3, 0

    ; Fast vectorized path when D == 128 (Q, K, V): single dwordx4 load + optional dwordx2 BF16 scale!
    s_cmp_eq_u32    s6, 128
    s_cbranch_scc0  .Ll2c_generic

    v_lshlrev_b32   v2, 4, v0                   ; lane * 16 B (4 FP32s)
    global_load_dwordx4 v[4:7], v2, s[0:1]
    s_bitcmp1_b32   s15, 0                      ; has_scale?
    s_cbranch_scc0  .Ll2c_128_ns
    v_lshlrev_b32   v3, 3, v0                   ; lane * 8 B (4 BF16s)
    global_load_dwordx2 v[12:13], v3, s[2:3]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v14, 16, v12
    v_and_b32       v15, 0xFFFF0000, v12
    v_mul_f32       v4, v4, v14
    v_mul_f32       v5, v5, v15
    v_lshlrev_b32   v14, 16, v13
    v_and_b32       v15, 0xFFFF0000, v13
    v_mul_f32       v6, v6, v14
    v_mul_f32       v7, v7, v15
    s_branch        .Ll2c_128_sq
.Ll2c_128_ns:
    s_waitcnt       vmcnt(0)
.Ll2c_128_sq:
    v_mul_f32       v8, v4, v4
    v_fma_f32       v8, v5, v5, v8
    v_fma_f32       v8, v6, v6, v8
    v_fma_f32       v8, v7, v7, v8
    AUX_WAVE32_SUM  v8, v9

    s_bitcmp1_b32   s15, 1
    s_cbranch_scc0  .Ll2c_128_clip
    v_mul_f32       v8, 0x3C000000, v8          ; * (1 / 128.0)
    v_add_f32       v8, 0x358637BD, v8          ; + 1e-6
    v_rsq_f32       v10, v8
    s_branch        .Ll2c_128_log
.Ll2c_128_clip:
    v_sqrt_f32      v8, v8
    v_add_f32       v8, 0x358637BD, v8
    v_rcp_f32       v8, v8
    v_mul_f32       v10, s8, v8
    v_min_f32       v10, 1.0, v10
.Ll2c_128_log:
    s_bitcmp1_b32   s15, 2
    s_cbranch_scc0  .Ll2c_128_st
    s_add_u32       s18, s9, s14
    s_add_u32       s18, s18, 1
    v_cvt_f32_u32   v9, s18
    v_mul_f32       v9, 0x39000000, v9
    v_max_f32       v9, 1.0, v9
    v_log_f32       v9, v9
    v_mul_f32       v9, 0x3F317218, v9
    v_fma_f32       v9, 0x3DCCCCCD, v9, 1.0
    v_mul_f32       v10, v10, v9
.Ll2c_128_st:
    v_mul_f32       v4, v4, v10
    v_mul_f32       v5, v5, v10
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v10
    global_store_dwordx4 v2, v[4:7], s[4:5]
    s_endpgm

.Ll2c_generic:
    ; Pass 1: load up to 4 elems per lane (D <= 128), apply optional BF16 scale, sum x^2
    v_mov_b32       v4, 0
    v_mov_b32       v5, 0
    v_mov_b32       v6, 0
    v_mov_b32       v7, 0
    v_mov_b32       v8, 0                       ; sum_sq

    .irp k, 0,1,2,3
        v_add_nc_u32    v1, (\k * 32), v0
        v_cmp_lt_u32    vcc_lo, v1, s6
        s_and_saveexec_b32 s18, vcc_lo
        s_cbranch_execz .Ll2c_p1_\k
        v_lshlrev_b32   v2, 2, v1
        global_load_dword v[4+\k], v2, s[0:1]
        s_bitcmp1_b32   s15, 0                  ; has_scale?
        s_cbranch_scc0  .Ll2c_ns_\k
        v_lshlrev_b32   v3, 1, v1
        global_load_ushort v9, v3, s[2:3]
        s_waitcnt       vmcnt(0)
        v_lshlrev_b32   v9, 16, v9
        v_mul_f32       v[4+\k], v[4+\k], v9
        s_branch        .Ll2c_sq_\k
.Ll2c_ns_\k:
        s_waitcnt       vmcnt(0)
.Ll2c_sq_\k:
        v_fma_f32       v8, v[4+\k], v[4+\k], v8
.Ll2c_p1_\k:
        s_or_b32        exec_lo, exec_lo, s18
    .endr

    AUX_WAVE32_SUM  v8, v9                      ; v8 = sum(x^2)

    ; Compute multiplier v10:
    ;   if (flags & 2): v_rmsnorm -> rsqrt(sum_sq / D + 1e-6)
    ;   else:           l2_clip   -> min(1.0, threshold / (sqrt(sum_sq) + 1e-6))
    s_bitcmp1_b32   s15, 1
    s_cbranch_scc0  .Ll2c_clip
    v_cvt_f32_u32   v9, s6
    v_rcp_f32       v9, v9
    v_mul_f32       v8, v8, v9                  ; mean(x^2)
    v_add_f32       v8, 0x358637BD, v8          ; + 1e-6
    v_rsq_f32       v10, v8
    s_branch        .Ll2c_log
.Ll2c_clip:
    v_sqrt_f32      v8, v8                      ; ||x||_2
    v_add_f32       v8, 0x358637BD, v8          ; + 1e-6
    v_rcp_f32       v8, v8
    v_mul_f32       v10, s8, v8                 ; threshold / (norm + 1e-6)
    v_min_f32       v10, 1.0, v10               ; clamp(max=1.0)

.Ll2c_log:
    ; Optional LogScale (flags & 4): tau = 1.0 + 0.1 * ln(max(1.0, (pos0 + m + 1) / 8192.0))
    s_bitcmp1_b32   s15, 2
    s_cbranch_scc0  .Ll2c_store
    s_add_u32       s18, s9, s14
    s_add_u32       s18, s18, 1                 ; pos + 1
    v_cvt_f32_u32   v9, s18
    v_mul_f32       v9, 0x39000000, v9          ; * (1 / 8192.0 = 2^-13 = 0x39000000)
    v_max_f32       v9, 1.0, v9
    v_log_f32       v9, v9                      ; log2(...)
    v_mul_f32       v9, 0x3F317218, v9          ; * ln(2)
    v_fma_f32       v9, 0x3DCCCCCD, v9, 1.0     ; 1.0 + 0.1 * ln(...)
    v_mul_f32       v10, v10, v9

.Ll2c_store:
    .irp k, 0,1,2,3
        v_add_nc_u32    v1, (\k * 32), v0
        v_cmp_lt_u32    vcc_lo, v1, s6
        s_and_saveexec_b32 s18, vcc_lo
        s_cbranch_execz .Ll2c_st_\k
        v_mul_f32       v[4+\k], v[4+\k], v10
        v_lshlrev_b32   v2, 2, v1
        global_store_dword v2, v[4+\k], s[4:5]
.Ll2c_st_\k:
        s_or_b32        exec_lo, exec_lo, s18
    .endr

    s_endpgm


; ============================================================================
; 2. sconv4_static_m
;    Exact Inkling2LoopShortConvolution (attn_sconv, mlp_sconv, local k/v_sconv):
;      conv[m, c] = w[c,0]*x[m-3,c] + w[c,1]*x[m-2,c] + w[c,2]*x[m-1,c] + w[c,3]*x[m,c]
;      y[m, c]    = (conv[m, c] + x[m, c]) / sqrt(5)
;      state[0..2, c] updated in-place to [x_{M-3}, x_{M-2}, x_{M-1}]!
;
;    User SGPRs (10):
;      s[0:1] = x_ptr     (FP32[M, D])
;      s[2:3] = w_ptr     (BF16[D, 4], PyTorch Conv1d order: w[3]=lag0, w[0]=lag3)
;      s[4:5] = state_ptr (FP32[3, D], [lag3=t-3, lag2=t-2, lag1=t-1], updated in-place)
;      s[6:7] = y_ptr     (FP32[M, D], may alias x_ptr)
;      s8     = D         (2304 or 1024)
;      s9     = M         (>= 1)
;    System SGPR: s10 = tgid_x
;    Launch: vgprs=24, sgprs=32, user_sgprs=10, lds_bytes=0,
;            grid=((D + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl sconv4_static_m
.p2align 8
.type sconv4_static_m,@function

sconv4_static_m:
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lsc4_exit
    s_lshl_b32      s11, s10, 5
    v_add_nc_u32    v1, s11, v0                 ; channel c
    v_cmp_lt_u32    vcc_lo, v1, s8
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lsc4_exit

    ; Load 4 BF16 weights w[c, 0..3] (8 bytes = dwordx2)
    v_lshlrev_b32   v2, 3, v1
    global_load_dwordx2 v[4:5], v2, s[2:3]

    ; Load 3-tap history state[0..2, c] + prefetch x[0, c] in the SAME vmcnt wait!
    s_lshl_b32      s13, s8, 2                  ; D * 4 B
    v_lshlrev_b32   v3, 2, v1                   ; c * 4 B
    global_load_dword v8,  v3, s[4:5]           ; s0 = x[t-3]
    v_add_nc_u32    v2, s13, v3
    global_load_dword v9,  v2, s[4:5]           ; s1 = x[t-2]
    v_add_nc_u32    v2, s13, v2
    global_load_dword v10, v2, s[4:5]           ; s2 = x[t-1]
    global_load_dword v13, v3, s[0:1]           ; prefetch x[0, c]
    s_waitcnt       vmcnt(0)

    ; Unpack BF16 weights into v4=w0(lag3), v5=w1(lag2), v6=w2(lag1), v7=w3(lag0)
    v_and_b32       v7, 0xFFFF0000, v5          ; w3 (hi16 of v5)
    v_lshlrev_b32   v6, 16, v5                  ; w2 (lo16 of v5)
    v_and_b32       v5, 0xFFFF0000, v4          ; w1 (hi16 of v4)
    v_lshlrev_b32   v4, 16, v4                  ; w0 (lo16 of v4)

    s_mov_b32       s14, 0x3EE4F92E             ; 1 / sqrt(5) = 0.4472135955f
    s_mov_b32       s15, 0                      ; m = 0..M-1
    v_mov_b32       v12, v3                     ; byte offset for token m
    s_branch        .Lsc4_comp

.Lsc4_loop:
    global_load_dword v13, v12, s[0:1]          ; x[m, c]
    s_waitcnt       vmcnt(0)
.Lsc4_comp:
    v_mul_f32       v14, v4, v8                 ; w0 * x[m-3]
    v_fma_f32       v14, v5, v9,  v14           ; + w1 * x[m-2]
    v_fma_f32       v14, v6, v10, v14           ; + w2 * x[m-1]
    v_fma_f32       v14, v7, v13, v14           ; + w3 * x[m]
    v_add_f32       v14, v14, v13               ; + residual x[m]
    v_mul_f32       v14, s14, v14               ; / sqrt(5)
    global_store_dword v12, v14, s[6:7]
    ; Shift history: s0=s1, s1=s2, s2=x[m]
    v_mov_b32       v8,  v9
    v_mov_b32       v9,  v10
    v_mov_b32       v10, v13
    v_add_nc_u32    v12, s13, v12
    s_add_u32       s15, s15, 1
    s_cmp_lt_u32    s15, s9
    s_cbranch_scc1  .Lsc4_loop

    ; Write back updated 3-tap history state[0..2, c]
    global_store_dword v3, v8, s[4:5]
    v_add_nc_u32    v2, s13, v3
    global_store_dword v2, v9, s[4:5]
    v_add_nc_u32    v2, s13, v2
    global_store_dword v2, v10, s[4:5]

.Lsc4_exit:
    s_endpgm


; ============================================================================
; 3. sconv4_dynamic_kv_m
;    Exact Inkling2LoopDynamicShortConvolution (global layer k_sconv, v_sconv):
;      w[m, c, lag] = static_w[lag, c] + dyn_w[m, c >> 7, lag]   (lag=0 is current!)
;      conv[m, c]   = sum_{lag=0..3} w[m, c, lag] * x[m - lag, c]
;      y[m, c]      = (conv[m, c] + x[m, c]) / 3.0               (1 / sqrt(2*4 + 1))
;      state[0..2, c] updated in-place to [x_{M-3}, x_{M-2}, x_{M-1}]!
;
;    User SGPRs (12):
;      s[0:1] = x_ptr        (FP32[M, D], D=1024)
;      s[2:3] = static_w_ptr (BF16[4, D], row 0=lag0(curr), row 3=lag3(t-3))
;      s[4:5] = dyn_w_ptr    (FP32[M, 8, 4], [m, kv_head, lag])
;      s[6:7] = state_ptr    (FP32[3, D], [t-3, t-2, t-1], updated in-place)
;      s[8:9] = y_ptr        (FP32[M, D], may alias x_ptr)
;      s10    = D            (1024)
;      s11    = M            (>= 1)
;    System SGPR: s12 = tgid_x
;    Launch: vgprs=32, sgprs=32, user_sgprs=12, lds_bytes=0,
;            grid=((D + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl sconv4_dynamic_kv_m
.p2align 8
.type sconv4_dynamic_kv_m,@function

sconv4_dynamic_kv_m:
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Lscd_exit
    s_lshl_b32      s13, s12, 5
    v_add_nc_u32    v1, s13, v0                 ; channel c
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz .Lscd_exit

    ; Load 4 static BF16 weights: static_w[lag, c] (stride D * 2 B)
    s_lshl_b32      s15, s10, 1                 ; D * 2 B
    v_lshlrev_b32   v2, 1, v1                   ; c * 2 B
    global_load_ushort v4, v2, s[2:3]           ; static_w[0, c] (lag 0 = curr)
    v_add_nc_u32    v2, s15, v2
    global_load_ushort v5, v2, s[2:3]           ; static_w[1, c] (lag 1 = t-1)
    v_add_nc_u32    v2, s15, v2
    global_load_ushort v6, v2, s[2:3]           ; static_w[2, c] (lag 2 = t-2)
    v_add_nc_u32    v2, s15, v2
    global_load_ushort v7, v2, s[2:3]           ; static_w[3, c] (lag 3 = t-3)

    ; Load 3-tap history state[0..2, c] + prefetch x[0, c] and dyn_w[0, kv_head, 0..3] in ONE wait!
    s_lshl_b32      s16, s10, 2                 ; D * 4 B
    v_lshlrev_b32   v3, 2, v1
    v_lshrrev_b32   v11, 7, v1
    v_lshlrev_b32   v11, 4, v11                 ; kv_head * 16 B
    global_load_dword   v8,  v3, s[6:7]         ; t-3
    v_add_nc_u32    v2, s16, v3
    global_load_dword   v9,  v2, s[6:7]         ; t-2
    v_add_nc_u32    v2, s16, v2
    global_load_dword   v10, v2, s[6:7]         ; t-1
    global_load_dword   v13, v3, s[0:1]         ; prefetch x[0, c]
    global_load_dwordx4 v[16:19], v11, s[4:5]   ; prefetch dyn_w[0, kv_head, 0..3]
    s_cmp_gt_u32    s11, 1
    s_cbranch_scc0  .Lscd_p0_wait0
    v_add_nc_u32    v30, s16, v3
    v_add_nc_u32    v31, 128, v11
    global_load_dword   v20, v30, s[0:1]        ; stage-1 prefetch x[1, c]
    global_load_dwordx4 v[21:24], v31, s[4:5]   ; stage-1 prefetch dyn_w[1]
    s_waitcnt       vmcnt(2)
    s_branch        .Lscd_p0_ready
.Lscd_p0_wait0:
    s_waitcnt       vmcnt(0)
.Lscd_p0_ready:
    v_lshlrev_b32   v4, 16, v4                  ; sw0 (lag0)
    v_lshlrev_b32   v5, 16, v5                  ; sw1 (lag1)
    v_lshlrev_b32   v6, 16, v6                  ; sw2 (lag2)
    v_lshlrev_b32   v7, 16, v7                  ; sw3 (lag3)

    v_mov_b32       v12, v3                     ; x/y byte offset for token m
    s_mov_b32       s17, 0x3EAAAAAB             ; 1.0 / 3.0 = 0.33333334f
    s_mov_b32       s18, 0                      ; m = 0..M-1

.Lscd_loop:
    s_setprio       1
    v_add_f32       v16, v4, v16                ; w_lag0
    v_add_f32       v17, v5, v17                ; w_lag1
    v_add_f32       v18, v6, v18                ; w_lag2
    v_add_f32       v19, v7, v19                ; w_lag3

    v_mul_f32       v14, v16, v13               ; w0 * x[m]
    v_fma_f32       v14, v17, v10, v14          ; + w1 * x[m-1]
    v_fma_f32       v14, v18, v9,  v14          ; + w2 * x[m-2]
    v_fma_f32       v14, v19, v8,  v14          ; + w3 * x[m-3]
    v_add_f32       v14, v14, v13               ; + residual x[m]
    v_mul_f32       v14, s17, v14               ; / 3.0
    v_mov_b32       v8,  v9
    v_mov_b32       v9,  v10
    v_mov_b32       v10, v13
    s_setprio       0
    global_store_dword v12, v14, s[8:9]

    v_add_nc_u32    v12, s16, v12
    v_add_nc_u32    v11, 128, v11               ; next token: 8 * 4 * 4 = 128 B
    s_add_u32       s18, s18, 1
    s_cmp_lt_u32    s18, s11
    s_cbranch_scc0  .Lscd_done

    s_add_u32       s19, s18, 1
    s_cmp_lt_u32    s19, s11
    s_cbranch_scc0  .Lscd_last
    v_add_nc_u32    v30, s16, v12
    v_add_nc_u32    v31, 128, v11
    s_bitcmp1_b32   s18, 0                      ; s18 odd -> stage A (v20..24) ready, prefetch into B (v25..29)
    s_cbranch_scc0  .Lscd_even_pf
    global_load_dword   v25, v30, s[0:1]
    global_load_dwordx4 v[26:29], v31, s[4:5]
    s_waitcnt       vmcnt(2)
    v_mov_b32       v13, v20
    v_mov_b32       v16, v21
    v_mov_b32       v17, v22
    v_mov_b32       v18, v23
    v_mov_b32       v19, v24
    s_branch        .Lscd_loop
.Lscd_even_pf:
    global_load_dword   v20, v30, s[0:1]
    global_load_dwordx4 v[21:24], v31, s[4:5]
    s_waitcnt       vmcnt(2)
    v_mov_b32       v13, v25
    v_mov_b32       v16, v26
    v_mov_b32       v17, v27
    v_mov_b32       v18, v28
    v_mov_b32       v19, v29
    s_branch        .Lscd_loop
.Lscd_last:
    s_waitcnt       vmcnt(0)
    s_bitcmp1_b32   s18, 0
    s_cbranch_scc0  .Lscd_last_even
    v_mov_b32       v13, v20
    v_mov_b32       v16, v21
    v_mov_b32       v17, v22
    v_mov_b32       v18, v23
    v_mov_b32       v19, v24
    s_branch        .Lscd_loop
.Lscd_last_even:
    v_mov_b32       v13, v25
    v_mov_b32       v16, v26
    v_mov_b32       v17, v27
    v_mov_b32       v18, v28
    v_mov_b32       v19, v29
    s_branch        .Lscd_loop
.Lscd_done:

    global_store_dword v3, v8, s[6:7]
    v_add_nc_u32    v2, s16, v3
    global_store_dword v2, v9, s[6:7]
    v_add_nc_u32    v2, s16, v2
    global_store_dword v2, v10, s[6:7]

.Lscd_exit:
    s_endpgm


; ============================================================================
; 4. attn_res_mix_m
;    Exact Inkling2LoopBlockAttentionResidual & Inkling2LoopMessageAttentionResidual:
;      V[b] = UnweightedRMSNorm(state[b], eps=1e-6)  for b = 0..B (B completed + 1 partial)
;      score[q, b] = (queries[q] · V[b]) / sqrt(D)
;      out[q, m] = sum_{b=0..B} softmax_b(score[q, b]) * V[b]
;
;    User SGPRs (12):
;      s[0:1] = blocks_ptr  (FP32[B, M, D], may be 0 when B == 0)
;      s[2:3] = partial_ptr (FP32[M, D])
;      s[4:5] = queries_ptr (FP32[Q, D])
;      s[6:7] = out_ptr     (FP32[Q, M, D])
;      s8     = B           (num_completed_blocks: 0..8)
;      s9     = Q           (num_queries: 1..4)
;      s10    = D           (2304)
;      s11    = M           (>= 1)
;    System SGPR: s12 = tgid_x (token m, 0..M-1)
;    Launch: vgprs=40, sgprs=48, user_sgprs=12, lds_bytes=384,
;            grid=(M, 1, 1), block=(32, 1, 1)
;    (LDS[0..63]=inv_rms[0..15], LDS[64..319]=score/w[q=0..3, b=0..15] -> 320 B used!)
; ============================================================================
.globl attn_res_mix_m
.p2align 8
.type attn_res_mix_m,@function

attn_res_mix_m:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Larm_exit

    ; Token byte offset in [M, D]: m * D * 4
    s_mul_i32       s13, s12, s10
    s_lshl_b32      s13, s13, 2                 ; m * D * 4 B
    s_mul_i32       s14, s11, s10
    s_lshl_b32      s14, s14, 2                 ; M * D * 4 B (stride between blocks/queries)
    s_lshl_b32      s15, s10, 2                 ; D * 4 B (stride between queries in queries_ptr)

    ; inv_sqrt_D = rsqrt(D)
    v_cvt_f32_u32   v1, s10
    v_rsq_f32       v1, v1
    v_readfirstlane_b32 s16, v1                 ; 1 / sqrt(D)
    v_cvt_f32_u32   v1, s10
    v_rcp_f32       v1, v1
    v_readfirstlane_b32 s17, v1                 ; 1 / D

    s_add_u32       s18, s8, 1                  ; total states N_s = B + 1

    ; Pass 1: For each state b = 0..B, compute inv_rms[b] (LDS[b*4]) and score[q, b] (LDS[64 + (q*16 + b)*4])
    s_mov_b32       s20, 0                      ; b = 0..B
.Larm_b_loop:
    ; Select base pointer s[22:23] for state b
    s_cmp_lt_u32    s20, s8
    s_cbranch_scc0  .Larm_use_part
    s_mul_i32       s24, s20, s14
    s_add_u32       s24, s24, s13
    s_add_u32       s22, s0, s24
    s_addc_u32      s23, s1, 0
    s_branch        .Larm_ptr_ok
.Larm_use_part:
    s_add_u32       s22, s2, s13
    s_addc_u32      s23, s3, 0
.Larm_ptr_ok:

    ; Compute sum_sq and dot(query[q], state[b]) in ONE pass over D!
    v_mov_b32       v4, 0                       ; sum_sq
    v_mov_b32       v5, 0                       ; dot q0
    v_mov_b32       v6, 0                       ; dot q1
    v_mov_b32       v7, 0                       ; dot q2
    v_mov_b32       v8, 0                       ; dot q3

    s_mov_b32       s25, 0                      ; d_base = 0, 32, ...
.Larm_d1:
    v_add_nc_u32    v1, s25, v0
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Larm_d1_end
    v_lshlrev_b32   v2, 2, v1
    global_load_dword v9, v2, s[22:23]          ; state[b, d]
    global_load_dword v10, v2, s[4:5]           ; q0[d]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larm_q1w
    v_add_nc_u32    v3, s15, v2
    global_load_dword v11, v3, s[4:5]           ; q1[d]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larm_q1w
    v_add_nc_u32    v3, s15, v3
    global_load_dword v12, v3, s[4:5]           ; q2[d]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larm_q1w
    v_add_nc_u32    v3, s15, v3
    global_load_dword v13, v3, s[4:5]           ; q3[d]
.Larm_q1w:
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v9, v9, v4
    v_fma_f32       v5, v10, v9, v5
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larm_d1_end
    v_fma_f32       v6, v11, v9, v6
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larm_d1_end
    v_fma_f32       v7, v12, v9, v7
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larm_d1_end
    v_fma_f32       v8, v13, v9, v8
.Larm_d1_end:
    s_or_b32        exec_lo, exec_lo, s26
    s_add_u32       s25, s25, 32
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Larm_d1

    AUX_WAVE32_SUM  v4, v14                     ; sum_sq
    v_mul_f32       v4, s17, v4                 ; mean(x^2)
    v_add_f32       v4, 0x358637BD, v4          ; + 1e-6
    v_rsq_f32       v4, v4                      ; inv_rms[b]
    v_mul_f32       v15, v4, s16                ; inv_rms[b] / sqrt(D)

    AUX_WAVE32_SUM  v5, v14
    v_mul_f32       v5, v5, v15                 ; score[0, b]
    AUX_WAVE32_SUM  v6, v14
    v_mul_f32       v6, v6, v15                 ; score[1, b]
    AUX_WAVE32_SUM  v7, v14
    v_mul_f32       v7, v7, v15                 ; score[2, b]
    AUX_WAVE32_SUM  v8, v14
    v_mul_f32       v8, v8, v15                 ; score[3, b]

    ; Lane 0 writes inv_rms[b] -> LDS[b*4] and score[q,b] -> LDS[64 + (q*16 + b)*4]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_lshl_b32      s27, s20, 2
    v_mov_b32       v1, s27
    ds_write_b32    v1, v4
    ds_write_b32    v1, v5 offset:64
    ds_write_b32    v1, v6 offset:128
    ds_write_b32    v1, v7 offset:192
    ds_write_b32    v1, v8 offset:256
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s20, s20, 1
    s_cmp_lt_u32    s20, s18
    s_cbranch_scc1  .Larm_b_loop

    ; Pass 2: Softmax over b=0..B for each q=0..Q-1, fold inv_rms[b] into w[q,b] -> LDS[64 + (q*16+b)*4]!
    ; Lane b (0..B) owns state b!
    v_lshlrev_b32   v1, 2, v0
    v_mov_b32       v4, 0
    v_cmp_lt_u32    vcc_lo, v0, s18
    s_and_saveexec_b32 s26, vcc_lo
    ds_read_b32     v4, v1                      ; inv_rms[b]
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s26

    s_mov_b32       s20, 0                      ; q = 0..Q-1
.Larm_sm_q:
    s_lshl_b32      s27, s20, 6                 ; q * 64 B
    s_add_u32       s27, s27, 64
    v_add_nc_u32    v2, s27, v1
    v_mov_b32       v5, 0xFF800000              ; -inf for lanes >= N_s
    v_cmp_lt_u32    vcc_lo, v0, s18
    s_and_saveexec_b32 s26, vcc_lo
    ds_read_b32     v5, v2
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s26

    ; Wave32 max of v5 -> v6 (zero-LDS pure-VALU DPP16)
    v_mov_b32       v6, v5
    v_max_f32_dpp   v6, v6, v6 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v6, v6, v6 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v6, v6, v6 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v6, v6, v6 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v7, v6, 0, 0
    v_max_f32       v6, v6, v7

    v_sub_f32       v5, v5, v6
    v_mul_f32       v5, 0x3FB8AA3B, v5          ; * log2(e)
    v_exp_f32       v5, v5                      ; exp(score - max), 0 for lanes >= N_s
    v_mov_b32       v7, v5
    AUX_WAVE32_SUM  v7, v8
    v_rcp_f32       v7, v7
    v_mul_f32       v5, v5, v7                  ; softmax weight w[q, b]
    v_mul_f32       v5, v5, v4                  ; w[q, b] * inv_rms[b]!!
    v_cmp_lt_u32    vcc_lo, v0, s18
    s_and_saveexec_b32 s26, vcc_lo
    ds_write_b32    v2, v5
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s20, s20, 1
    s_cmp_lt_u32    s20, s9
    s_cbranch_scc1  .Larm_sm_q

    ; Pass 3: Accumulate out[q, m, d] = sum_{b=0..B} (w[q,b]*inv_rms[b]) * state[b, m, d]!
    s_mov_b32       s25, 0                      ; d_base = 0, 32, ...
.Larm_d3:
    v_add_nc_u32    v1, s25, v0
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Larm_d3_next
    v_lshlrev_b32   v2, 2, v1
    v_mov_b32       v5, 0
    v_mov_b32       v6, 0
    v_mov_b32       v7, 0
    v_mov_b32       v8, 0

    s_mov_b32       s20, 0                      ; b = 0..B
.Larm_d3_b:
    s_cmp_lt_u32    s20, s8
    s_cbranch_scc0  .Larm_d3_part
    s_mul_i32       s24, s20, s14
    s_add_u32       s24, s24, s13
    s_add_u32       s22, s0, s24
    s_addc_u32      s23, s1, 0
    s_branch        .Larm_d3_ld
.Larm_d3_part:
    s_add_u32       s22, s2, s13
    s_addc_u32      s23, s3, 0
.Larm_d3_ld:
    global_load_dword v9, v2, s[22:23]
    s_lshl_b32      s27, s20, 2
    v_mov_b32       v3, s27
    ds_read_b32     v10, v3 offset:64
    ds_read_b32     v11, v3 offset:128
    ds_read_b32     v12, v3 offset:192
    ds_read_b32     v13, v3 offset:256
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    v_fma_f32       v5, v10, v9, v5
    v_fma_f32       v6, v11, v9, v6
    v_fma_f32       v7, v12, v9, v7
    v_fma_f32       v8, v13, v9, v8
    s_add_u32       s20, s20, 1
    s_cmp_lt_u32    s20, s18
    s_cbranch_scc1  .Larm_d3_b

    ; Store out[q, m, d] for q = 0..Q-1
    s_add_u32       s22, s6, s13
    s_addc_u32      s23, s7, 0
    global_store_dword v2, v5, s[22:23]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larm_d3_next
    s_add_u32       s22, s22, s14
    s_addc_u32      s23, s23, 0
    global_store_dword v2, v6, s[22:23]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larm_d3_next
    s_add_u32       s22, s22, s14
    s_addc_u32      s23, s23, 0
    global_store_dword v2, v7, s[22:23]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larm_d3_next
    s_add_u32       s22, s22, s14
    s_addc_u32      s23, s23, 0
    global_store_dword v2, v8, s[22:23]
.Larm_d3_next:
    s_or_b32        exec_lo, exec_lo, s26
    s_add_u32       s25, s25, 32
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Larm_d3

.Larm_exit:
    s_endpgm


; ============================================================================
; 5. message_gate_r64_m
;    Exact Inkling2LoopMessageGate (controllers.{attn,k,v,mlp}, rank=64):
;      h_n = UnweightedRMSNorm(h), m_n = UnweightedRMSNorm(msg)
;      z[r] = down_w[r, 0..D-1] · h_n + down_w[r, D..2D-1] · m_n  (r=0..63)
;      fg[d] = tanh(forget_w[d, 0..63] · z)
;      mg[d] = tanh(gain_w[d, 0..63] · z)
;      out[d] = (1.0 - fg[d]) * h[d] + mg[d] * msg[d]
;
;    User SGPRs (14):
;      s[0:1]   = h_ptr        (FP32[M, D])
;      s[2:3]   = msg_ptr      (FP32[M, D])
;      s[4:5]   = down_w_ptr   (BF16[64, 2*D])
;      s[6:7]   = forget_w_ptr (BF16[D, 64])
;      s[8:9]   = gain_w_ptr   (BF16[D, 64])
;      s[10:11] = out_ptr      (FP32[M, D], may alias h_ptr)
;      s12      = D            (2304)
;      s13      = M            (>= 1)
;    System SGPR: s14 = tgid_x (token m, 0..M-1)
;    Launch: vgprs=32, sgprs=32, user_sgprs=14, lds_bytes=512,
;            grid=(M, 1, 1), block=(64, 1, 1)
; ============================================================================
.globl message_gate_r64_m
.p2align 8
.type message_gate_r64_m,@function

message_gate_r64_m:
    s_cmp_lt_u32    s14, s13
    s_cbranch_scc0  .Lmg_exit

    v_and_b32       v1, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s15, v2                 ; wave_id (0 or 1)

    ; Token m offset: m * D * 4
    s_mul_i32       s16, s14, s12
    s_lshl_b32      s16, s16, 2
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s16
    s_addc_u32      s3, s3, 0
    s_add_u32       s10, s10, s16
    s_addc_u32      s11, s11, 0

    ; Step 1: Wave 0 computes inv_rms(h) -> LDS[256], Wave 1 computes inv_rms(msg) -> LDS[260]
    s_cmp_eq_u32    s15, 0
    s_cselect_b32   s18, s0, s2
    s_cselect_b32   s19, s1, s3
    v_mov_b32       v4, 0
    s_mov_b32       s17, 0
.Lmg_rms:
    v_add_nc_u32    v3, s17, v1
    v_cmp_lt_u32    vcc_lo, v3, s12
    s_and_saveexec_b32 s20, vcc_lo
    s_cbranch_execz .Lmg_rms_n
    v_lshlrev_b32   v5, 2, v3
    global_load_dword v6, v5, s[18:19]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v4, v6, v6, v4
.Lmg_rms_n:
    s_or_b32        exec_lo, exec_lo, s20
    s_add_u32       s17, s17, 32
    s_cmp_lt_u32    s17, s12
    s_cbranch_scc1  .Lmg_rms

    AUX_WAVE32_SUM  v4, v5
    v_cvt_f32_u32   v5, s12
    v_rcp_f32       v5, v5
    v_mul_f32       v4, v4, v5
    v_add_f32       v4, 0x358637BD, v4
    v_rsq_f32       v4, v4                      ; inv_rms
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s20, vcc_lo
    s_lshl_b32      s21, s15, 2
    v_mov_b32       v5, s21
    ds_write_b32    v5, v4 offset:256
    s_or_b32        exec_lo, exec_lo, s20
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Read inv_rms_h (s22) and inv_rms_m (s23)
    v_mov_b32       v5, 0
    ds_read_b32     v6, v5 offset:256
    ds_read_b32     v7, v5 offset:260
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s22, v6                 ; inv_rms(h)
    v_readfirstlane_b32 s23, v7                 ; inv_rms(msg)

    ; Step 2: Thread r = v0 (0..63) computes z[r] = down_w[r, 0..2D-1] · [h*inv_rms_h, msg*inv_rms_m] -> LDS[r*4]
    ; Row stride of down_w = 2 * D * 2 B = D * 4 B!
    s_lshl_b32      s24, s12, 2                 ; 4 * D B = row stride of BF16[64, 2*D]
    s_lshl_b32      s25, s12, 1                 ; 2 * D B = offset to second half (msg)
    v_mul_lo_u32    v10, v0, s24
    v_mul_hi_u32    v11, v0, s24
    v_add_co_u32    v10, vcc_lo, s4, v10
    v_add_co_ci_u32 v11, vcc_lo, s5, v11, vcc_lo ; ptr to down_w[r, 0]
    v_add_co_u32    v12, vcc_lo, s25, v10
    v_add_co_ci_u32 v13, vcc_lo, 0,   v11, vcc_lo ; ptr to down_w[r, D]

    v_mov_b32       v8, 0                       ; acc_h
    v_mov_b32       v9, 0                       ; acc_m
    s_mov_b32       s19, 0                      ; d = 0..D-1 (step 2 -> load 2 BF16 = dword!)
.Lmg_z_loop:
    s_lshl_b32      s26, s19, 2                 ; d * 4 B
    s_load_dwordx2  s[28:29], s[0:1], s26       ; h[d], h[d+1]
    s_load_dwordx2  s[30:31], s[2:3], s26       ; msg[d], msg[d+1]
    global_load_dword v14, v[10:11], off        ; down_w[r, d..d+1]
    global_load_dword v15, v[12:13], off        ; down_w[r, D+d..D+d+1]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_lshlrev_b32   v16, 16, v14                ; w_h0
    v_and_b32       v17, 0xFFFF0000, v14        ; w_h1
    v_fma_f32       v8, v16, s28, v8
    v_fma_f32       v8, v17, s29, v8

    v_lshlrev_b32   v16, 16, v15                ; w_m0
    v_and_b32       v17, 0xFFFF0000, v15        ; w_m1
    v_fma_f32       v9, v16, s30, v9
    v_fma_f32       v9, v17, s31, v9

    v_add_co_u32    v10, vcc_lo, 4, v10
    v_add_co_ci_u32 v11, vcc_lo, 0, v11, vcc_lo
    v_add_co_u32    v12, vcc_lo, 4, v12
    v_add_co_ci_u32 v13, vcc_lo, 0, v13, vcc_lo

    s_add_u32       s19, s19, 2
    s_cmp_lt_u32    s19, s12
    s_cbranch_scc1  .Lmg_z_loop

    v_mul_f32       v8, s22, v8
    v_fma_f32       v8, s23, v9, v8             ; z[r]
    v_lshlrev_b32   v5, 2, v0
    ds_write_b32    v5, v8                      ; LDS[r*4] = z[r]
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Step 3: Each of 64 threads computes D/64 dims of fg, mg, out!
    s_mov_b32       s19, 0                      ; d_base = 0, 64, ...
.Lmg_out_loop:
    v_add_nc_u32    v3, s19, v0                 ; dim d
    v_cmp_lt_u32    vcc_lo, v3, s12
    s_and_saveexec_b32 s20, vcc_lo
    s_cbranch_execz .Lmg_out_n

    ; Row offset for forget_w[d, 0..63] and gain_w[d, 0..63]: d * 64 * 2 = d * 128 B
    v_lshlrev_b32   v10, 7, v3
    v_mov_b32       v8, 0                       ; acc_fg
    v_mov_b32       v9, 0                       ; acc_mg

    s_mov_b32       s21, 0                      ; r = 0..63 step 2
.Lmg_r_loop:
    s_lshl_b32      s26, s21, 2
    v_mov_b32       v5, s26
    ds_read_b64     v[16:17], v5                ; z[r], z[r+1]
    s_lshl_b32      s27, s21, 1                 ; r * 2 B
    v_add_nc_u32    v11, s27, v10
    global_load_dword v14, v11, s[6:7]          ; forget_w[d, r..r+1]
    global_load_dword v15, v11, s[8:9]          ; gain_w[d, r..r+1]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_lshlrev_b32   v18, 16, v14
    v_and_b32       v19, 0xFFFF0000, v14
    v_fma_f32       v8, v18, v16, v8
    v_fma_f32       v8, v19, v17, v8

    v_lshlrev_b32   v18, 16, v15
    v_and_b32       v19, 0xFFFF0000, v15
    v_fma_f32       v9, v18, v16, v9
    v_fma_f32       v9, v19, v17, v9

    s_add_u32       s21, s21, 2
    s_cmp_lt_u32    s21, 64
    s_cbranch_scc1  .Lmg_r_loop

    AUX_TANH_F32    v14, v8, v18, v19           ; fg = tanh(...)
    AUX_TANH_F32    v15, v9, v18, v19           ; mg = tanh(...)

    v_lshlrev_b32   v11, 2, v3
    global_load_dword v16, v11, s[0:1]          ; h[d]
    global_load_dword v17, v11, s[2:3]          ; msg[d]
    s_waitcnt       vmcnt(0)

    v_sub_f32       v14, 1.0, v14               ; 1 - fg
    v_mul_f32       v14, v14, v16               ; (1 - fg) * h
    v_fma_f32       v14, v15, v17, v14          ; + mg * msg
    global_store_dword v11, v14, s[10:11]

.Lmg_out_n:
    s_or_b32        exec_lo, exec_lo, s20
    s_add_u32       s19, s19, 64
    s_cmp_lt_u32    s19, s12
    s_cbranch_scc1  .Lmg_out_loop

.Lmg_exit:
    s_endpgm


; ============================================================================
; 6. swiglu_softcap_mul
;    Exact Inkling2LoopSoftcappedSwiGLU:
;      out[i] = (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
;
;    User SGPRs (9):
;      s[0:1] = gate_ptr (FP32[N])
;      s[2:3] = up_ptr   (FP32[N])
;      s[4:5] = out_ptr  (FP32[N], may alias gate_ptr)
;      s6     = N        (total elements)
;      s7     = gate_cap_bits (FP32 4.0 = 0x40800000)
;      s8     = up_cap_bits   (FP32 25.0 = 0x41C80000)
;    System SGPR: s9 = tgid_x
;    Launch: vgprs=16, sgprs=24, user_sgprs=9, lds_bytes=0,
;            grid=((N + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl swiglu_softcap_mul
.p2align 8
.type swiglu_softcap_mul,@function

swiglu_softcap_mul:
    s_lshl_b32      s10, s9, 5
    v_add_nc_u32    v1, s10, v0
    v_cmp_lt_u32    vcc_lo, v1, s6
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lssc_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v3, v2, s[0:1]            ; gate g
    global_load_dword v4, v2, s[2:3]            ; up u
    s_waitcnt       vmcnt(0)

    ; sigmoid(g) = 1 / (1 + exp2(-log2(e) * g)) -> v5
    v_mul_f32       v5, 0xBFB8AA3B, v3
    v_exp_f32       v5, v5
    v_add_f32       v5, 1.0, v5
    v_rcp_f32       v5, v5

    ; gate_cap * tanh(g / gate_cap) -> v6
    v_rcp_f32       v7, s7
    v_mul_f32       v6, v3, v7
    AUX_TANH_F32    v6, v6, v8, v9
    v_mul_f32       v6, s7, v6

    ; up_cap * tanh(u / up_cap) -> v7
    v_rcp_f32       v8, s8
    v_mul_f32       v7, v4, v8
    AUX_TANH_F32    v7, v7, v8, v9
    v_mul_f32       v7, s8, v7

    v_mul_f32       v6, v6, v5
    v_mul_f32       v6, v6, v7
    global_store_dword v2, v6, s[4:5]

.Lssc_exit:
    s_endpgm


; ============================================================================
; 7. logit_softcap_f32
;    Exact final logit softcapping: x[i] = cap * tanh(x[i] / cap) (cap = 30.0)
;
;    User SGPRs (4):
;      s[0:1] = x_ptr    (FP32[N], in-place)
;      s2     = N
;      s3     = cap_bits (FP32 30.0 = 0x41F00000)
;    System SGPR: s4 = tgid_x
;    Launch: vgprs=12, sgprs=16, user_sgprs=4, lds_bytes=0,
;            grid=((N + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl logit_softcap_f32
.p2align 8
.type logit_softcap_f32,@function

logit_softcap_f32:
    s_lshl_b32      s5, s4, 5
    v_add_nc_u32    v1, s5, v0
    v_cmp_lt_u32    vcc_lo, v1, s2
    s_and_saveexec_b32 s6, vcc_lo
    s_cbranch_execz .Llsc_exit

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v3, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_rcp_f32       v4, s3
    v_mul_f32       v3, v3, v4
    AUX_TANH_F32    v3, v3, v5, v6
    v_mul_f32       v3, s3, v3
    global_store_dword v2, v3, s[0:1]

.Llsc_exit:
    s_endpgm


; ============================================================================
; 8. moe_router_top8_sigmoid_bias
;    Exact Inkling2LoopTopKRouter (M-batched, 128 experts -> Top-8):
;      scores[e] = sigmoid(logits[m, e])
;      select Top-8 by (scores[e] + bias[e])
;      weights[k] = scores[idx[k]] / (sum_k scores[idx[k]] + 1e-20) * route_scale
;
;    User SGPRs (10):
;      s[0:1] = logits_ptr       (FP32[M, 128])
;      s[2:3] = bias_ptr         (FP32[128], may be 0 if no bias!)
;      s[4:5] = out_idx_ptr      (U32[M, 8])
;      s[6:7] = out_w_ptr        (FP32[M, 8])
;      s8     = route_scale_bits (FP32 8.0 = 0x41000000)
;      s9     = M                (>= 1)
;    System SGPR: s10 = tgid_x (token m, 0..M-1)
;    Launch: vgprs=24, sgprs=24, user_sgprs=10, lds_bytes=1024,
;            grid=(M, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl moe_router_top8_sigmoid_bias
.p2align 8
.type moe_router_top8_sigmoid_bias,@function

moe_router_top8_sigmoid_bias:
    ; P3 --turbo-topk & --expert-top-p: s9 = (top_p_u8 << 20) | (K_eff << 16) | M
    ; top_p_u8 == 0 && (K_eff == 0 or >= 8) => 100% bit-exact Top-8!
    s_lshr_b32      s18, s9, 20
    s_and_b32       s18, s18, 0xFF              ; top_p_u8 (0 => OFF; s18 unclobbered by tie-break!)
    s_lshr_b32      s15, s9, 16
    s_and_b32       s15, s15, 0x0F              ; K_eff (0 => 8)
    s_and_b32       s9, s9, 0xFFFF              ; M
    s_cmp_eq_u32    s15, 0
    s_cselect_b32   s15, 8, s15
    s_min_u32       s15, s15, 8
    s_cmp_lt_u32    s10, s9
    s_cbranch_scc0  .Lrtb_exit

    s_lshl_b32      s11, s10, 9                 ; m * 128 * 4 B
    s_add_u32       s0, s0, s11
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s12, s10, 5                 ; m * 8 * 4 B
    s_add_u32       s4, s4, s12
    s_addc_u32      s5, s5, 0
    s_add_u32       s6, s6, s12
    s_addc_u32      s7, s7, 0

    s_or_b32        s13, s2, s3                 ; has_bias?

    ; Vectorized load of all 128 logits (and optional 128 biases): 4 experts/lane = 1 dwordx4!
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 (base expert idx)
    global_load_dwordx4 v[4:7], v1, s[0:1]
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lrtb_no_bias
    global_load_dwordx4 v[8:11], v1, s[2:3]
    s_waitcnt       vmcnt(0)
    s_branch        .Lrtb_sig
.Lrtb_no_bias:
    v_mov_b32       v8, 0
    v_mov_b32       v9, 0
    v_mov_b32       v10, 0
    v_mov_b32       v11, 0
    s_waitcnt       vmcnt(0)

.Lrtb_sig:
    ; score[e] = sigmoid(logit[e]) -> v[4:7], biased[e] = score[e] + bias[e] -> v[8:11]
    .irp k, 0,1,2,3
        v_mul_f32   v[4+\k], 0xBFB8AA3B, v[4+\k]
        v_exp_f32   v[4+\k], v[4+\k]
        v_add_f32   v[4+\k], 1.0, v[4+\k]
        v_rcp_f32   v[4+\k], v[4+\k]
        v_add_f32   v[8+\k], v[4+\k], v[8+\k]
    .endr
    ds_write_b128   v1, v[4:7]                  ; LDS[0..511] = raw scores
    s_waitcnt       lgkmcnt(0)

    ; Parallel Wave32 register Top-8 selection (exact smallest-index tie-breaking!)
    ; Winning raw scores collected in lane 0's v[16..23]
    .irp k, 0,1,2,3,4,5,6,7
        ; Local max over this lane's 4 experts (v8..v11)
        v_mov_b32       v12, v8
        v_mov_b32       v13, v2
        .irp s, 1,2,3
            v_cmp_gt_f32    vcc_lo, v[8+\s], v12
            v_cndmask_b32   v12, v12, v[8+\s], vcc_lo
            v_add_nc_u32    v3, \s, v2
            v_cndmask_b32   v13, v13, v3, vcc_lo
        .endr
        ; Wave32 argmax reduction with exact smallest-index tie-break (zero-DS DPP16!)
        .irp xm, 1, 2, 4, 8
            v_mov_b32_dpp   v14, v12 row_xmask:\xm row_mask:0xf bank_mask:0xf
            v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
            v_cmp_gt_f32    vcc_lo, v14, v12
            v_cmp_eq_f32    s16, v14, v12
            v_cmp_lt_u32    s17, v15, v13
            s_and_b32       s16, s16, s17
            s_or_b32        vcc_lo, vcc_lo, s16
            v_cndmask_b32   v12, v12, v14, vcc_lo
            v_cndmask_b32   v13, v13, v15, vcc_lo
        .endr
        v_permlanex16_b32 v14, v12, 0, 0
        v_permlanex16_b32 v15, v13, 0, 0
        v_cmp_gt_f32    vcc_lo, v14, v12
        v_cmp_eq_f32    s16, v14, v12
        v_cmp_lt_u32    s17, v15, v13
        s_and_b32       s16, s16, s17
        s_or_b32        vcc_lo, vcc_lo, s16
        v_cndmask_b32   v12, v12, v14, vcc_lo
        v_cndmask_b32   v13, v13, v15, vcc_lo

        ; Mask out winning expert in the owning lane's register
        v_mov_b32       v5, 0xFF800000
        .irp s, 0,1,2,3
            v_add_nc_u32    v6, \s, v2
            v_cmp_eq_u32    vcc_lo, v6, v13
            v_cndmask_b32   v[8+\s], v[8+\s], v5, vcc_lo
        .endr

        ; Lane 0 stores best_idx (or 0xFFFFFFFFu sentinel if k >= K_eff) -> out_idx[k] and loads raw_score -> v[16+k]
        v_cmp_eq_u32    vcc_lo, 0, v0
        s_and_saveexec_b32 s14, vcc_lo
        s_cmp_lt_u32    \k, s15
        s_cbranch_scc0  .Lrtb_prune_\k
        v_lshlrev_b32   v6, 2, v13
        ds_read_b32     v[16+\k], v6
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v13, s[4:5]
        s_branch        .Lrtb_kdn_\k
.Lrtb_prune_\k:
        v_mov_b32       v[16+\k], 0
        v_mov_b32       v6, 0xFFFFFFFF
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v6, s[4:5]
.Lrtb_kdn_\k:
        s_or_b32        exec_lo, exec_lo, s14
    .endr

    ; Lane 0 normalizes all 8 raw scores and stores out_w[0..7] via 2x dwordx4!
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s14, vcc_lo
    s_cbranch_execz .Lrtb_exit
    s_waitcnt       lgkmcnt(0)

    v_add_f32       v4, v16, v17
    v_add_f32       v5, v18, v19
    v_add_f32       v6, v20, v21
    v_add_f32       v7, v22, v23
    v_add_f32       v4, v4, v5
    v_add_f32       v6, v6, v7
    v_add_f32       v4, v4, v6

    ; Optional --expert-top-p dynamic confidence pruning in RAW probability order (min 2..max K_eff; OFF when s18==0!)
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lrtb_norm
    v_cvt_f32_u32   v5, s18
    v_mul_f32       v5, 0x3B800000, v5          ; top_p_u8 / 256.0f
    v_mul_f32       v5, v5, v4                  ; target = p * total_sum
    v_mov_b32       v6, 0                       ; cum = 0.0f
    v_mov_b32       v9, 0                       ; keep_mask = 0 (bits 0..7)
    v_mov_b32       v11, 1
    s_mov_b32       s16, 0                      ; kept_count = 0
.Lrtb_tp_loop:
    v_mov_b32       v7, 0xBF800000              ; best_val = -1.0f
    v_mov_b32       v8, 8                       ; best_slot = 8
    .irp k, 0,1,2,3,4,5,6,7
        v_cmp_gt_f32    vcc_lo, v[16+\k], v7
        v_cndmask_b32   v7, v7, v[16+\k], vcc_lo
        v_mov_b32       v10, \k
        v_cndmask_b32   v8, v8, v10, vcc_lo
    .endr
    v_cmp_lt_f32    vcc_lo, 0, v7               ; best_val > 0.0f?
    s_cbranch_vccz  .Lrtb_tp_done
    v_add_f32       v6, v6, v7                  ; cum += best_val
    v_lshlrev_b32   v10, v8, v11                ; 1 << best_slot
    v_or_b32        v9, v9, v10
    .irp k, 0,1,2,3,4,5,6,7
        v_cmp_eq_u32    vcc_lo, \k, v8
        v_or_b32        v10, 0x80000000, v[16+\k]
        v_cndmask_b32   v[16+\k], v[16+\k], v10, vcc_lo
    .endr
    s_add_u32       s16, s16, 1
    s_cmp_lt_u32    s16, 2
    s_cbranch_scc1  .Lrtb_tp_loop               ; always keep min 2 active experts
    s_cmp_ge_u32    s16, 8
    s_cbranch_scc1  .Lrtb_tp_done
    v_cmp_ge_f32    vcc_lo, v6, v5
    s_cbranch_vccz  .Lrtb_tp_loop
.Lrtb_tp_done:
    v_mov_b32       v8, 0xFFFFFFFF
    .irp k, 0,1,2,3,4,5,6,7
        v_and_b32       v10, (1 << \k), v9
        v_cmp_ne_u32    vcc_lo, 0, v10
        s_cbranch_vccz  .Lrtb_tp_drop_\k
        v_and_b32       v[16+\k], 0x7FFFFFFF, v[16+\k]
        s_branch        .Lrtb_tp_dn_\k
.Lrtb_tp_drop_\k:
        v_mov_b32       v[16+\k], 0
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v8, s[4:5]
.Lrtb_tp_dn_\k:
    .endr
    v_mov_b32       v4, v6                      ; surviving sum!

.Lrtb_norm:
    v_add_f32       v4, 0x1E3CE508, v4          ; + 1e-20
    v_rcp_f32       v4, v4
    v_mul_f32       v4, s8, v4                  ; route_scale / (sum + 1e-20)
    .irp k, 0,1,2,3,4,5,6,7
        v_mul_f32   v[16+\k], v[16+\k], v4
    .endr
    v_mov_b32       v5, 0
    global_store_dwordx4 v5, v[16:19], s[6:7]
    global_store_dwordx4 v5, v[20:23], s[6:7] offset:16

.Lrtb_exit:
    s_endpgm


; ============================================================================
; 9. rel_bias_proj_m
;    Exact rel_bias[m, h, d] = sum_{k=0..15} rel_q[m, h, k] * proj[k, d]
;    where rel_q is FP32[M, 24, 16], proj is BF16[16, 1024], out is FP32[M, 24, 1024]!
;
;    User SGPRs (8):
;      s[0:1] = rel_q_ptr (FP32[M, 24, 16])
;      s[2:3] = proj_ptr  (BF16[16, 1024])
;      s[4:5] = out_ptr   (FP32[M, 24, 1024])
;      s6     = M         (>= 1)
;      s7     = rel_extent (1024)
;    System SGPRs: s8 = tgid_x (0..24*M-1 -> flat (m, h)), s9 = tgid_y (d_tile 0..31 -> 32 distances)
;    Launch: vgprs=28, sgprs=40, user_sgprs=8, lds_bytes=0, needs_tgid_y=true,
;            grid=(24 * M, (rel_extent + 31) / 32, 1), block=(32, 1, 1)
; ============================================================================
.globl rel_bias_proj_m
.p2align 8
.type rel_bias_proj_m,@function

rel_bias_proj_m:
    s_lshl_b32      s10, s9, 5                  ; d_base = tgid_y * 32
    v_add_nc_u32    v1, s10, v0                 ; dist d (0..1023)
    v_cmp_lt_u32    vcc_lo, v1, s7
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lrbp_exit

    ; Load all 16 FP32 rel_q[mh, 0..15] into s[16:31] via 4x s_load_dwordx4!
    s_lshl_b32      s12, s8, 6                  ; mh * 16 * 4 B
    s_load_dwordx4  s[16:19], s[0:1], s12
    s_add_u32       s12, s12, 16
    s_load_dwordx4  s[20:23], s[0:1], s12
    s_add_u32       s12, s12, 16
    s_load_dwordx4  s[24:27], s[0:1], s12
    s_add_u32       s12, s12, 16
    s_load_dwordx4  s[28:31], s[0:1], s12
    s_waitcnt       lgkmcnt(0)

    s_lshl_b32      s13, s7, 1                  ; row stride of BF16[16, rel_extent] = 2048 B
    v_lshlrev_b32   v2, 1, v1                   ; d * 2 B
    v_mov_b32       v4, 0

    ; Issue 8 BF16 loads at once (2 memory waits instead of 16!)
    .irp k, 0,1,2,3,4,5,6,7
        global_load_ushort v[5+\k], v2, s[2:3]
        v_add_nc_u32 v2, s13, v2
    .endr
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3,4,5,6,7
        v_lshlrev_b32   v[5+\k], 16, v[5+\k]
        v_fma_f32       v4, s[16+\k], v[5+\k], v4
    .endr

    .irp k, 0,1,2,3,4,5,6,7
        global_load_ushort v[5+\k], v2, s[2:3]
        .if \k < 7
            v_add_nc_u32 v2, s13, v2
        .endif
    .endr
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3,4,5,6,7
        v_lshlrev_b32   v[5+\k], 16, v[5+\k]
        v_fma_f32       v4, s[24+\k], v[5+\k], v4
    .endr

    ; Store out[mh, d]
    s_mul_i32       s14, s8, s7
    s_lshl_b32      s14, s14, 2
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0
    v_lshlrev_b32   v2, 2, v1
    global_store_dword v2, v4, s[4:5]

.Lrbp_exit:
    s_endpgm


; ============================================================================
; 10. flash_attn_swa_gqa_rel
;     Exact Inkling-2-Mini Causal GQA-3 FP8 KV Attention with:
;       - Per-token, per-head dynamic sink_logits[m, q_head]
;       - Relative position bias rel_bias[m, q_head, dist] for 0 <= dist < 1024
;       - Exact causal mask t <= (seq_len - M) + m
;       - SWA (window > 0) and Full (window == 0)
;       - Fused sigmoid output gate
;
;     User SGPRs (16):
;       s[0:1]   = Q_ptr        (FP32[M, 24, 128])
;       s[2:3]   = K_cache_ptr  (FP8[8, max_seq, 128])
;       s[4:5]   = V_cache_ptr  (FP8[8, max_seq, 128])
;       s[6:7]   = KV_sc_ptr    (FP32[8, max_seq, 2])
;       s[8:9]   = rel_bias_ptr (FP32[M, 24, 1024], may be 0 if none)
;       s[10:11] = gate_ptr     (FP32[M, 24, 128])
;       s[12:13] = out_ptr      (FP32[M, 24, 128])
;       s[14:15] = extra_ptr    (pointer to struct { uint64_t sink_ptr; uint32_t seq_len;
;                                uint32_t window; uint32_t max_seq; uint32_t M; } — 24 B in GPU BO!)
;     System SGPRs: s16 = tgid_x (q_head 0..23), s17 = tgid_y (token m 0..M-1)
;     Launch: vgprs=32, sgprs=48, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(24, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel
.p2align 8
.type flash_attn_swa_gqa_rel,@function

flash_attn_swa_gqa_rel:
    ; Load extra params from s[14:15]: s[20:21]=sink_ptr, s22=seq_len, s23=window, s24=max_seq, s25=M|(out_f16<<31)
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s51, s25, 31                ; out_is_f16 (bit 31 of M)
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M

    ; Guard M <= 1 -> treat tgid_y (s17) as 0!
    s_cmp_le_u32    s25, 1
    s_cselect_b32   s26, 0, s17                 ; m (0..M-1)
    s_cmp_lt_u32    s26, s25
    s_cbranch_scc0  .Lfar_exit

    ; Build 1 KB FP8->FP32 LUT in LDS[0..1023]
    s_mov_b32       s27, 0
.Lfar_lut:
    v_add_nc_u32    v1, s27, v0
    AUX_DECODE_FP8  v2, v1, v3, v4
    v_lshlrev_b32   v3, 2, v1
    ds_write_b32    v3, v2
    s_add_u32       s27, s27, 32
    s_cmp_lt_u32    s27, 256
    s_cbranch_scc1  .Lfar_lut
    s_waitcnt       lgkmcnt(0)

    ; flat_q = m * 24 + q_head
    s_mul_i32       s28, s26, 24
    s_add_u32       s28, s28, s16
    s_lshl_b32      s29, s28, 9                 ; flat_q * 512 B

    ; Load Q[m, q_head, 0..127] * (1/sqrt(128)) into v[8:11]
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B
    s_add_u32       s30, s0, s29
    s_addc_u32      s31, s1, 0
    global_load_dwordx4 v[8:11], v1, s[30:31]

    ; Load dynamic sink logit sink[m, q_head] -> s32 (m_old), s33 = 1.0 (l_old)
    s_lshl_b32      s30, s28, 2                 ; flat_q * 4 B
    s_load_dword    s32, s[20:21], s30
    s_mov_b32       s33, 0x3F800000             ; l_old = 1.0
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    s_mov_b32       s34, 0x3DB504F3             ; 1 / sqrt(128)
    v_mul_f32       v8,  s34, v8
    v_mul_f32       v9,  s34, v9
    v_mul_f32       v10, s34, v10
    v_mul_f32       v11, s34, v11

    ; Output accumulators O[0..3] in v[12:15] = 0
    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0

    ; Causal upper bound: t_max = (seq_len - M) + m (guarded: if seq_len + m < M, no valid tokens!)
    s_add_u32       s35, s22, s26               ; seq_len + m
    s_cmp_lt_u32    s35, s25
    s_cbranch_scc1  .Lfar_fin
    s_sub_u32       s35, s35, s25               ; t_max = seq_len - M + m (>= 0)

    ; start_pos = (window > 0 && t_max + 1 > window) ? (t_max + 1 - window) : 0
    ; Note: matches SWA per-token window [t_max - window + 1 .. t_max]!
    s_mov_b32       s36, 0
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfar_full
    s_add_u32       s37, s35, 1
    s_cmp_gt_u32    s37, s23
    s_cbranch_scc0  .Lfar_full
    s_sub_u32       s36, s37, s23
.Lfar_full:

    ; 64-bit KV cache base for kv_head = q_head / 3
    s_mul_hi_u32    s37, s16, 0x55555556
    s_mul_i32       s38, s37, s24
    s_mul_hi_u32    s39, s37, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    ; rel_bias base for (m, q_head): flat_q * 1024 * 4 = flat_q << 12
    s_or_b32        s42, s8, s9                 ; has_rel_bias?
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8, s8, s40
    s_addc_u32      s9, s9, 0

    s_mov_b32       s43, 0x3FB8AA3B             ; log2(e)
    s_mov_b32       s37, s36                    ; logical t = start_pos .. t_max (inclusive)
    ; Physical ring slot s47 = start_pos % max_seq (preserves exact logical dist = t_max - t!)
    AUX_MOD_U32     s47, s36, s24, s38, v24, v25, far_start

    ; Ping-pong double-buffered KV prefetch helpers (hides K/V load latency behind LUT+softmax!)
.macro FAR_PREFETCH kv_k, kv_v, s_sc0, s_sc1, s_rb, lbl
    s_lshl_b32      s38, s47, 7                 ; t_slot * 128 B
    v_add_nc_u32    v3, s38, v2
    global_load_dword \kv_k, v3, s[2:3]         ; 4 K bytes
    global_load_dword \kv_v, v3, s[4:5]         ; 4 V bytes
    s_lshl_b32      s39, s47, 3                 ; t_slot * 8 B
    s_load_dwordx2  s[\s_sc0:\s_sc1], s[6:7], s39
    s_mov_b32       \s_rb, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfar_nb_\lbl
    s_sub_u32       s40, s35, s37               ; dist = t_max - t
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfar_nb_\lbl
    s_lshl_b32      s40, s40, 2
    s_load_dword    \s_rb, s[8:9], s40
.Lfar_nb_\lbl:
.endm

.macro FAR_COMPUTE kv_k, kv_v, s_ksc, s_vsc, s_rb
    ; Decode 4 K bytes via 1 KB LUT -> v[16:19], 4 V bytes -> v[20:23]
    v_and_b32       v16, 0xFF, \kv_k
    v_lshlrev_b32   v16, 2, v16
    ds_read_b32     v16, v16
    v_bfe_u32       v17, \kv_k, 8, 8
    v_lshlrev_b32   v17, 2, v17
    ds_read_b32     v17, v17
    v_bfe_u32       v18, \kv_k, 16, 8
    v_lshlrev_b32   v18, 2, v18
    ds_read_b32     v18, v18
    v_bfe_u32       v19, \kv_k, 24, 8
    v_lshlrev_b32   v19, 2, v19
    ds_read_b32     v19, v19

    v_and_b32       v20, 0xFF, \kv_v
    v_lshlrev_b32   v20, 2, v20
    ds_read_b32     v20, v20
    v_bfe_u32       v21, \kv_v, 8, 8
    v_lshlrev_b32   v21, 2, v21
    ds_read_b32     v21, v21
    v_bfe_u32       v22, \kv_v, 16, 8
    v_lshlrev_b32   v22, 2, v22
    ds_read_b32     v22, v22
    v_bfe_u32       v23, \kv_v, 24, 8
    v_lshlrev_b32   v23, 2, v23
    ds_read_b32     v23, v23

    ; Start Q·K dot as soon as K's 4 LDS reads finish (V's 4 LDS reads finish during AUX_WAVE32_SUM!)
    s_waitcnt       lgkmcnt(4)
    v_mul_f32       v24, v8,  v16
    v_fma_f32       v24, v9,  v17, v24
    v_fma_f32       v24, v10, v18, v24
    v_fma_f32       v24, v11, v19, v24
    v_mul_f32       v24, \s_ksc, v24
    AUX_WAVE32_SUM  v24, v25
    v_add_f32       v24, \s_rb, v24             ; score = Q·K/sqrt(128) + rel_bias

    ; Online softmax update
    v_max_f32       v25, s32, v24               ; m_new
    v_sub_f32       v26, s32, v25
    v_mul_f32       v26, s43, v26
    v_exp_f32       v26, v26                    ; alpha
    v_sub_f32       v24, v24, v25
    v_mul_f32       v24, s43, v24
    v_exp_f32       v24, v24                    ; p
    v_fma_f32       v27, s33, v26, v24          ; l_new
    v_readfirstlane_b32 s32, v25
    v_readfirstlane_b32 s33, v27

    v_cmp_neq_f32   vcc_lo, 1.0, v26
    s_cbranch_vccz  .Lfar_skip_rs_\@
    v_mul_f32       v12, v12, v26
    v_mul_f32       v13, v13, v26
    v_mul_f32       v14, v14, v26
    v_mul_f32       v15, v15, v26
.Lfar_skip_rs_\@:

    v_mul_f32       v24, \s_vsc, v24            ; p * v_scale
    s_waitcnt       lgkmcnt(0)                  ; ensure overlapped V LDS reads (v[20:23]) are ready!
    v_fma_f32       v12, v24, v20, v12
    v_fma_f32       v13, v24, v21, v13
    v_fma_f32       v14, v24, v22, v14
    v_fma_f32       v15, v24, v23, v15
.endm

    ; Prefetch first token -> Buf A (v4, v5, s[44:45], s46)
    s_setprio       1
    FAR_PREFETCH    v4, v5, 44, 45, s46, p0
    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_le_u32    s37, s35
    s_cbranch_scc0  .Lfar_tail_A

.Lfar_loop:
    ; Prefetch next -> Buf B (v6, v7, s[48:49], s50), compute Buf A while Buf B loads!
    FAR_PREFETCH    v6, v7, 48, 49, s50, pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR_COMPUTE     v4, v5, s44, s45, s46

    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_le_u32    s37, s35
    s_cbranch_scc0  .Lfar_tail_B

    ; Prefetch next -> Buf A (v4, v5, s[44:45], s46), compute Buf B while Buf A loads!
    FAR_PREFETCH    v4, v5, 44, 45, s46, pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR_COMPUTE     v6, v7, s48, s49, s50

    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_le_u32    s37, s35
    s_cbranch_scc1  .Lfar_loop

.Lfar_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR_COMPUTE     v4, v5, s44, s45, s46
    s_branch        .Lfar_fin

.Lfar_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR_COMPUTE     v6, v7, s48, s49, s50

.Lfar_fin:
    s_setprio       0
    ; Normalize by l_old (s33) and apply sigmoid(gate)
    v_rcp_f32       v24, s33
    v_mul_f32       v12, v12, v24
    v_mul_f32       v13, v13, v24
    v_mul_f32       v14, v14, v24
    v_mul_f32       v15, v15, v24

    s_add_u32       s30, s10, s29
    s_addc_u32      s31, s11, 0
    global_load_dwordx4 v[16:19], v1, s[30:31]
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3
        v_mul_f32   v[16+\k], 0xBFB8AA3B, v[16+\k]
        v_exp_f32   v[16+\k], v[16+\k]
        v_add_f32   v[16+\k], 1.0, v[16+\k]
        v_rcp_f32   v[16+\k], v[16+\k]
        v_mul_f32   v[12+\k], v[12+\k], v[16+\k]
    .endr

    s_cmp_eq_u32    s51, 0
    s_cbranch_scc0  .Lfar_store_f16
    s_add_u32       s30, s12, s29
    s_addc_u32      s31, s13, 0
    global_store_dwordx4 v1, v[12:15], s[30:31]
    s_endpgm
.Lfar_store_f16:
    ; Bit-exact FP16 output mode (eliminates cast_f32_to_f16 dispatch + barrier!)
    s_lshl_b32      s30, s28, 8                 ; flat_q * 256 B (128 * 2 B)
    s_add_u32       s30, s12, s30
    s_addc_u32      s31, s13, 0
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_and_b32       v12, 0xFFFF, v12
    v_lshl_or_b32   v12, v13, 16, v12
    v_and_b32       v14, 0xFFFF, v14
    v_lshl_or_b32   v13, v15, 16, v14
    v_lshlrev_b32   v1, 3, v0                   ; lane * 8 B (4 FP16s)
    global_store_dwordx2 v1, v[12:13], s[30:31]

.Lfar_exit:
    s_endpgm


; ============================================================================
; 11. qwen3_qknorm_rope_m
;     DFlash2 Qwen3 per-head RMSNorm (BF16 weight[128]) + half-split RoPE (theta=10000)!
;     Processes Q[M, 32, 128] or K[M, 8, 128] in-place!
;
;     User SGPRs (8):
;       s[0:1] = x_ptr       (FP32[M, H, 128], in-place)
;       s[2:3] = norm_w_ptr  (BF16[128])
;       s4     = H           (32 for Q, 8 for K)
;       s5     = pos0        (starting position for m=0; token m has pos = pos0 + m)
;       s6     = theta_bits  (FP32 10000.0 = 0x461C4000)
;       s7     = M           (>= 1)
;     System SGPRs: s8 = tgid_x (head h), s9 = tgid_y (token m)
;     Launch: vgprs=24, sgprs=24, user_sgprs=8, lds_bytes=0, needs_tgid_y=true,
;             grid=(H, M, 1), block=(32, 1, 1)
; ============================================================================
.globl qwen3_qknorm_rope_m
.p2align 8
.type qwen3_qknorm_rope_m,@function

qwen3_qknorm_rope_m:
    s_cmp_le_u32    s7, 1
    s_cselect_b32   s10, 0, s9                  ; m (guarded if M <= 1)
    s_cmp_lt_u32    s10, s7
    s_cbranch_scc0  .Lqr_exit

    ; Base ptr for (m, h): ((m * H) + h) * 512 B
    s_mul_i32       s11, s10, s4
    s_add_u32       s11, s11, s8
    s_lshl_b32      s11, s11, 9
    s_add_u32       s0, s0, s11
    s_addc_u32      s1, s1, 0

    ; Lane i (0..31) loads 2 half-split pairs: (i, i+64) and (i+32, i+96)!
    v_lshlrev_b32   v1, 2, v0                   ; i * 4
    v_lshlrev_b32   v2, 1, v0                   ; i * 2 (BF16)
    global_load_dword v4, v1, s[0:1] offset:0   ; x[i]
    global_load_dword v5, v1, s[0:1] offset:128 ; x[i+32]
    global_load_dword v6, v1, s[0:1] offset:256 ; x[i+64]
    global_load_dword v7, v1, s[0:1] offset:384 ; x[i+96]
    global_load_ushort v8,  v2, s[2:3] offset:0
    global_load_ushort v9,  v2, s[2:3] offset:64
    global_load_ushort v10, v2, s[2:3] offset:128
    global_load_ushort v11, v2, s[2:3] offset:192
    s_waitcnt       vmcnt(0)

    ; RMSNorm over 128 dims
    v_mul_f32       v12, v4, v4
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    AUX_WAVE32_SUM  v12, v13
    v_mul_f32       v12, 0x3C000000, v12        ; / 128.0
    v_add_f32       v12, 0x358637BD, v12        ; + 1e-6
    v_rsq_f32       v12, v12

    v_lshlrev_b32   v8,  16, v8
    v_lshlrev_b32   v9,  16, v9
    v_lshlrev_b32   v10, 16, v10
    v_lshlrev_b32   v11, 16, v11
    v_mul_f32       v4, v4, v12
    v_mul_f32       v5, v5, v12
    v_mul_f32       v6, v6, v12
    v_mul_f32       v7, v7, v12
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

    ; Half-split RoPE: angle(j) = pos * theta^(-2*j/128) = pos * 2^(-log2(theta) * j / 64)
    ; Note: v_sin_f32 / v_cos_f32 on RDNA2 take turns (angle / (2*pi))!
    s_add_u32       s12, s5, s10                ; pos = pos0 + m
    v_cvt_f32_u32   v13, s12
    v_mul_f32       v13, 0x3E22F983, v13        ; pos / (2 * pi) = pos * 0.15915494f
    v_log_f32       v14, s6                     ; log2(theta)
    v_mul_f32       v14, 0xBC800000, v14        ; -log2(theta) / 64.0

    ; Pair 0: j = i (0..31)
    v_cvt_f32_u32   v15, v0
    v_mul_f32       v15, v15, v14
    v_exp_f32       v15, v15                    ; inv_freq[i]
    v_mul_f32       v15, v13, v15               ; turns[i]
    v_cos_f32       v16, v15
    v_sin_f32       v17, v15
    v_mul_f32       v18, v4, v16
    v_fma_f32       v18, -v6, v17, v18          ; x'[i] = x[i]*cos - x[i+64]*sin
    v_mul_f32       v19, v6, v16
    v_fma_f32       v19, v4, v17, v19           ; x'[i+64] = x[i+64]*cos + x[i]*sin

    ; Pair 1: j = i + 32 (32..63)
    v_add_nc_u32    v15, 32, v0
    v_cvt_f32_u32   v15, v15
    v_mul_f32       v15, v15, v14
    v_exp_f32       v15, v15
    v_mul_f32       v15, v13, v15
    v_cos_f32       v16, v15
    v_sin_f32       v17, v15
    v_mul_f32       v20, v5, v16
    v_fma_f32       v20, -v7, v17, v20          ; x'[i+32]
    v_mul_f32       v21, v7, v16
    v_fma_f32       v21, v5, v17, v21           ; x'[i+96]

    global_store_dword v1, v18, s[0:1] offset:0
    global_store_dword v1, v20, s[0:1] offset:128
    global_store_dword v1, v19, s[0:1] offset:256
    global_store_dword v1, v21, s[0:1] offset:384

.Lqr_exit:
    s_endpgm


; ============================================================================
; 12. dflash2_bidir_attn
;     Exact DFlash2DraftModel Bidirectional (is_causal=false) 4:1 GQA Attention!
;       - 32 Q heads, 8 KV heads (kv_head = q_head >> 2), head_dim = 128
;       - Full FP32 Q, K, V, O; attends over ALL t = 0..kv_len-1 (no causal mask, no sink)
;
;     User SGPRs (10):
;       s[0:1] = Q_ptr  (FP32[q_len, 32, 128])
;       s[2:3] = K_ptr  (FP32[kv_len, 8, 128])
;       s[4:5] = V_ptr  (FP32[kv_len, 8, 128])
;       s[6:7] = O_ptr  (FP32[q_len, 32, 128])
;       s8     = q_len  (e.g. block_size=8)
;       s9     = kv_len (e.g. ctx_len + block_size)
;     System SGPRs: s10 = tgid_x (q_head 0..31), s11 = tgid_y (q_tok m 0..q_len-1)
;     Launch: vgprs=32, sgprs=32, user_sgprs=10, lds_bytes=0, needs_tgid_y=true,
;             grid=(32, q_len, 1), block=(32, 1, 1)
; ============================================================================
.globl dflash2_bidir_attn
.p2align 8
.type dflash2_bidir_attn,@function

dflash2_bidir_attn:
    s_lshr_b32      s22, s9, 31                 ; kv_is_f16 (bit 31 of kv_len)
    s_and_b32       s9, s9, 0x7FFFFFFF          ; kv_len
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Ldf2a_exit
    s_lshr_b32      s20, s8, 31                 ; out_is_f16 (bit 31 of q_len)
    s_and_b32       s8, s8, 0x7FFFFFFF          ; q_len
    s_cmp_le_u32    s8, 1
    s_cselect_b32   s12, 0, s11                 ; m (guarded if q_len <= 1)
    s_cmp_lt_u32    s12, s8
    s_cbranch_scc0  .Ldf2a_exit

    ; Q offset for (m, q_head): (m * 32 + q_head) * 512 B (O offset computed at store for FP32 vs FP16!)
    s_lshl_b32      s21, s12, 5
    s_add_u32       s21, s21, s10               ; flat_q = m * 32 + q_head
    s_lshl_b32      s13, s21, 9                 ; flat_q * 512 B
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0

    ; Load Q[m, q_head, 0..127] * (1/sqrt(128)) into v[8:11]
    v_lshlrev_b32   v1, 4, v0
    global_load_dwordx4 v[8:11], v1, s[0:1]
    s_waitcnt       vmcnt(0)
    s_mov_b32       s14, 0x3DB504F3             ; 1/sqrt(128)
    v_mul_f32       v8,  s14, v8
    v_mul_f32       v9,  s14, v9
    v_mul_f32       v10, s14, v10
    v_mul_f32       v11, s14, v11

    s_mov_b32       s16, 0xF1000000             ; m_old = -6.34e29
    s_mov_b32       s17, 0                      ; l_old = 0.0
    s_mov_b32       s18, 0x3FB8AA3B             ; log2(e)
    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0

    ; Branch to FP16 KV path when kv_is_f16 (bit 31 of kv_len) is set!
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc0  .Ldf2a_f16_kv

    ; KV base for kv_head = q_head >> 2: kv_head * 512 B; token stride = 8 * 512 = 4096 B!
    s_lshr_b32      s15, s10, 2
    s_lshl_b32      s15, s15, 9
    s_add_u32       s2, s2, s15
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0

    ; Ping-pong double-buffered KV loop: Buf A = (v[16:19], v[20:23]), Buf B = (v[2:5], v[28:31])
.macro DF2A_COMPUTE k0, k1, k2, k3, w0, w1, w2, w3
    v_mul_f32       v24, v8,  \k0
    v_fma_f32       v24, v9,  \k1, v24
    v_fma_f32       v24, v10, \k2, v24
    v_fma_f32       v24, v11, \k3, v24
    AUX_WAVE32_SUM  v24, v25

    v_max_f32       v25, s16, v24               ; m_new
    v_sub_f32       v26, s16, v25
    v_mul_f32       v26, s18, v26
    v_exp_f32       v26, v26                    ; alpha
    v_sub_f32       v24, v24, v25
    v_mul_f32       v24, s18, v24
    v_exp_f32       v24, v24                    ; p
    v_fma_f32       v27, s17, v26, v24          ; l_new
    v_readfirstlane_b32 s16, v25
    v_readfirstlane_b32 s17, v27

    v_cmp_neq_f32   vcc_lo, 1.0, v26
    s_cbranch_vccz  .Ldf2_skip_rs_\@
    v_mul_f32       v12, v12, v26
    v_mul_f32       v13, v13, v26
    v_mul_f32       v14, v14, v26
    v_mul_f32       v15, v15, v26
.Ldf2_skip_rs_\@:
    v_fma_f32       v12, v24, \w0, v12
    v_fma_f32       v13, v24, \w1, v13
    v_fma_f32       v14, v24, \w2, v14
    v_fma_f32       v15, v24, \w3, v15
.endm

    ; Prefetch t = 0 -> Buf A
    global_load_dwordx4 v[16:19], v1, s[2:3]
    global_load_dwordx4 v[20:23], v1, s[4:5]
    s_add_u32       s2, s2, 4096
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 4096
    s_addc_u32      s5, s5, 0
    s_mov_b32       s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc0  .Ldf2a_tail_A

.Ldf2a_loop:
    ; Prefetch next -> Buf B, compute Buf A while Buf B loads!
    global_load_dwordx4 v[2:5],   v1, s[2:3]
    global_load_dwordx4 v[28:31], v1, s[4:5]
    s_waitcnt       vmcnt(2)
    DF2A_COMPUTE    v16, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s2, s2, 4096
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 4096
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc0  .Ldf2a_tail_B

    ; Prefetch next -> Buf A, compute Buf B while Buf A loads!
    global_load_dwordx4 v[16:19], v1, s[2:3]
    global_load_dwordx4 v[20:23], v1, s[4:5]
    s_waitcnt       vmcnt(2)
    DF2A_COMPUTE    v2, v3, v4, v5, v28, v29, v30, v31

    s_add_u32       s2, s2, 4096
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 4096
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc1  .Ldf2a_loop

.Ldf2a_tail_A:
    s_waitcnt       vmcnt(0)
    DF2A_COMPUTE    v16, v17, v18, v19, v20, v21, v22, v23
    s_branch        .Ldf2a_fin

.Ldf2a_tail_B:
    s_waitcnt       vmcnt(0)
    DF2A_COMPUTE    v2, v3, v4, v5, v28, v29, v30, v31
    s_branch        .Ldf2a_fin

    ; --- WP6 FP16 Context KV Path (2x smaller KV footprint, strictly FP32 attention math!) ---
.macro DF2A_UNPACK_COMPUTE_F16 k0, k1, k2, k3, w0, w1, w2, w3
    ; Unpack 4 FP16s from (k0, k1) -> FP32 (k0, k1, k2, k3), and (w0, w1) -> FP32 (w0, w1, w2, w3)
    v_lshrrev_b32   \k3, 16, \k1
    v_cvt_f32_f16   \k2, \k1
    v_cvt_f32_f16   \k3, \k3
    v_lshrrev_b32   \k1, 16, \k0
    v_cvt_f32_f16   \k0, \k0
    v_cvt_f32_f16   \k1, \k1

    v_lshrrev_b32   \w3, 16, \w1
    v_cvt_f32_f16   \w2, \w1
    v_cvt_f32_f16   \w3, \w3
    v_lshrrev_b32   \w1, 16, \w0
    v_cvt_f32_f16   \w0, \w0
    v_cvt_f32_f16   \w1, \w1

    DF2A_COMPUTE    \k0, \k1, \k2, \k3, \w0, \w1, \w2, \w3
.endm

.Ldf2a_f16_kv:
    ; FP16 KV base for kv_head = q_head >> 2: kv_head * 256 B; token stride = 8 * 256 = 2048 B!
    s_lshr_b32      s15, s10, 2
    s_lshl_b32      s15, s15, 8
    s_add_u32       s2, s2, s15
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, s15
    s_addc_u32      s5, s5, 0
    v_lshlrev_b32   v6, 3, v0                   ; lane * 8 B (4 FP16s)

    s_setprio       1
    global_load_dwordx2 v[16:17], v6, s[2:3]
    global_load_dwordx2 v[20:21], v6, s[4:5]
    s_add_u32       s2, s2, 2048
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 2048
    s_addc_u32      s5, s5, 0
    s_mov_b32       s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc0  .Ldf2a_f16_tail_A

.Ldf2a_f16_loop:
    global_load_dwordx2 v[2:3],   v6, s[2:3]
    global_load_dwordx2 v[28:29], v6, s[4:5]
    s_waitcnt       vmcnt(2)
    DF2A_UNPACK_COMPUTE_F16 v16, v17, v18, v19, v20, v21, v22, v23

    s_add_u32       s2, s2, 2048
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 2048
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc0  .Ldf2a_f16_tail_B

    global_load_dwordx2 v[16:17], v6, s[2:3]
    global_load_dwordx2 v[20:21], v6, s[4:5]
    s_waitcnt       vmcnt(2)
    DF2A_UNPACK_COMPUTE_F16 v2, v3, v4, v5, v28, v29, v30, v31

    s_add_u32       s2, s2, 2048
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 2048
    s_addc_u32      s5, s5, 0
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc1  .Ldf2a_f16_loop

.Ldf2a_f16_tail_A:
    s_waitcnt       vmcnt(0)
    DF2A_UNPACK_COMPUTE_F16 v16, v17, v18, v19, v20, v21, v22, v23
    s_branch        .Ldf2a_fin

.Ldf2a_f16_tail_B:
    s_waitcnt       vmcnt(0)
    DF2A_UNPACK_COMPUTE_F16 v2, v3, v4, v5, v28, v29, v30, v31

.Ldf2a_fin:
    s_setprio       0
    v_rcp_f32       v24, s17
    v_mul_f32       v12, v12, v24
    v_mul_f32       v13, v13, v24
    v_mul_f32       v14, v14, v24
    v_mul_f32       v15, v15, v24
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc0  .Ldf2a_store_f16
    s_add_u32       s6, s6, s13
    s_addc_u32      s7, s7, 0
    global_store_dwordx4 v1, v[12:15], s[6:7]
    s_endpgm
.Ldf2a_store_f16:
    s_lshl_b32      s13, s21, 8                 ; flat_q * 256 B (128 * 2 B)
    s_add_u32       s6, s6, s13
    s_addc_u32      s7, s7, 0
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_and_b32       v12, 0xFFFF, v12
    v_lshl_or_b32   v12, v13, 16, v12
    v_and_b32       v14, 0xFFFF, v14
    v_lshl_or_b32   v13, v15, 16, v14
    v_lshlrev_b32   v1, 3, v0                   ; lane * 8 B
    global_store_dwordx2 v1, v[12:13], s[6:7]

.Ldf2a_exit:
    s_endpgm

; ============================================================================
; 12b. dflash2_bidir_attn_gqa4_f16
;      GQA-4 shared-KV + cooperative 8-token LDS tiled + packed-FP16 v_dot2
;      DFlash2 bidirectional attention (FP16 KV cache, FP32 O accumulation).
;      - 1 WG per kv_head (8 WGs = 1 WG/CU), 8 waves/WG (1 wave per token m)
;      - Each wave holds all 4 Q heads (kv_head*4 + 0..3) in packed FP16 VGPRs
;      - All 8 waves cooperatively double-buffer Bc=8 KV tokens into 8 KiB LDS
;        (32x less KV DRAM bandwidth vs 32x8 unshared WGs!)
;      - Unpacks each FP16 V once and reuses across all 4 Q heads (FP32 accum)
;
;      User SGPRs (10, identical ABI to dflash2_bidir_attn):
;        s[0:1] = q_ptr       (FP32[q_len, 32, 128])
;        s[2:3] = k_ptr       (FP16[kv_len, 8, 128])
;        s[4:5] = v_ptr       (FP16[kv_len, 8, 128])
;        s[6:7] = o_ptr       (FP32 or FP16[q_len, 32, 128])
;        s8     = q_len | (out_is_f16 << 31)
;        s9     = kv_len | (kv_is_f16 << 31)
;      System SGPRs: s10 = tgid_x (kv_head 0..7), s11 = tgid_y (m_tile 0..)
;      Launch: vgprs=48, sgprs=48, user_sgprs=10, lds_bytes=8192,
;              needs_tgid_y=true, grid=(8, (q_len+7)/8, 1), block=(256, 1, 1)
; ============================================================================
.macro DF2G4_WAVE32_SUM4 va, vb, vc, vd, t0, t1, t2, t3
    .irp xm, 1, 2, 4, 8
        v_add_f32_dpp \va, \va, \va row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \vb, \vb, \vb row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \vc, \vc, \vc row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \vd, \vd, \vd row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 \t0, \va, 0, 0
    v_permlanex16_b32 \t1, \vb, 0, 0
    v_permlanex16_b32 \t2, \vc, 0, 0
    v_permlanex16_b32 \t3, \vd, 0, 0
    v_add_f32       \va, \va, \t0
    v_add_f32       \vb, \vb, \t1
    v_add_f32       \vc, \vc, \t2
    v_add_f32       \vd, \vd, \t3
.endm

.macro DF2G4_UPDATE_HEAD dotv, ms, ls, o0, o1, o2, o3
    v_max_f32       v44, \ms, \dotv             ; m_new
    v_sub_f32       v45, \ms, v44
    v_mul_f32       v45, s16, v45
    v_exp_f32       v45, v45                    ; alpha
    v_sub_f32       v46, \dotv, v44
    v_mul_f32       v46, s16, v46
    v_exp_f32       v46, v46                    ; p
    v_fma_f32       v47, \ls, v45, v46          ; l_new
    v_readfirstlane_b32 \ms, v44
    v_readfirstlane_b32 \ls, v47
    v_cmp_neq_f32   vcc_lo, 1.0, v45
    s_cbranch_vccz  .Ldf2g4_nors_\@
    v_mul_f32       \o0, \o0, v45
    v_mul_f32       \o1, \o1, v45
    v_mul_f32       \o2, \o2, v45
    v_mul_f32       \o3, \o3, v45
.Ldf2g4_nors_\@:
    v_fma_f32       \o0, v46, v36, \o0
    v_fma_f32       \o1, v46, v37, \o1
    v_fma_f32       \o2, v46, v38, \o2
    v_fma_f32       \o3, v46, v39, \o3
.endm

.globl dflash2_bidir_attn_gqa4_f16
.p2align 8
.type dflash2_bidir_attn_gqa4_f16,@function

dflash2_bidir_attn_gqa4_f16:
    s_and_b32       s9, s9, 0x7FFFFFFF          ; kv_len
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Ldf2g4_exit
    s_lshr_b32      s12, s8, 31                 ; out_is_f16
    s_and_b32       s8, s8, 0x7FFFFFFF          ; q_len
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Ldf2g4_exit

    v_and_b32       v1, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v2, 5, v0                   ; wave_id (0..7)
    v_readfirstlane_b32 s13, v2                 ; uniform wave_id (0..7)
    v_lshlrev_b32   v2, 3, v1                   ; lane * 8 B (FP16 dwordx2 / LDS)
    v_lshlrev_b32   v3, 4, v1                   ; lane * 16 B (FP32 dwordx4)

    ; Guard tgid_y when q_len <= 8 (single tile)
    s_cmp_le_u32    s8, 8
    s_cselect_b32   s11, 0, s11
    s_lshl_b32      s14, s11, 3
    s_add_u32       s14, s14, s13               ; m = m_tile * 8 + wave_id
    s_cmp_lt_u32    s14, s8
    s_cselect_b32   s15, 1, 0                   ; active_wave = (m < q_len)

    ; Load & pack 4 Q heads for (m, kv_head*4 + 0..3) into v[4:11] if active_wave
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldf2g4_q_done

    s_lshl_b32      s22, s14, 5                 ; m * 32
    s_lshl_b32      s23, s10, 2                 ; kv_head * 4
    s_add_u32       s22, s22, s23               ; flat_q0 = m * 32 + kv_head * 4
    s_lshl_b32      s22, s22, 9                 ; flat_q0 * 512 B
    s_add_u32       s22, s0, s22
    s_addc_u32      s23, s1, 0
    s_mov_b32       s16, 0x3DB504F3             ; 1/sqrt(128)

    .irp h, 0, 1, 2, 3
        global_load_dwordx4 v[28:31], v3, s[22:23] offset:(\h * 512)
        s_waitcnt       vmcnt(0)
        v_mul_f32       v28, s16, v28
        v_mul_f32       v29, s16, v29
        v_mul_f32       v30, s16, v30
        v_mul_f32       v31, s16, v31
        v_cvt_f16_f32   v28, v28
        v_cvt_f16_f32   v29, v29
        v_cvt_f16_f32   v30, v30
        v_cvt_f16_f32   v31, v31
        v_and_b32       v28, 0xFFFF, v28
        v_lshl_or_b32   v[4 + \h * 2], v29, 16, v28
        v_and_b32       v30, 0xFFFF, v30
        v_lshl_or_b32   v[5 + \h * 2], v31, 16, v30
    .endr

.Ldf2g4_q_done:
    ; Init softmax state & FP32 O accumulators for 4 heads
    s_mov_b32       s16, 0x3FB8AA3B             ; log2(e)
    s_mov_b32       s28, 0xF1000000             ; m0
    s_mov_b32       s29, 0xF1000000             ; m1
    s_mov_b32       s30, 0xF1000000             ; m2
    s_mov_b32       s31, 0xF1000000             ; m3
    s_mov_b32       s32, 0                      ; l0
    s_mov_b32       s33, 0                      ; l1
    s_mov_b32       s34, 0                      ; l2
    s_mov_b32       s35, 0                      ; l3
    .irp r, 12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27
        v_mov_b32   v\r, 0
    .endr

    ; Advance K/V pointers to (kv_head * 256 B + wave_id * 2048 B)
    ; Token stride = 8 * 128 * 2 = 2048 B; 8-token tile stride = 16384 B
    s_lshl_b32      s36, s10, 8                 ; kv_head * 256
    s_lshl_b32      s37, s13, 11                ; wave_id * 2048
    s_add_u32       s36, s36, s37
    s_add_u32       s2, s2, s36
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, s36
    s_addc_u32      s5, s5, 0

    s_lshl_b32      s27, s13, 9                 ; wave_id * 512 B (LDS slot)
    s_mov_b32       s17, 0                      ; t_base = 0
    s_mov_b32       s18, 0                      ; cur_lds_buf = 0 (toggles 0 / 4096)

    ; Prologue: Load tile 0 (t = wave_id) -> LDS[0 + wave_id*512]
    s_cmp_lt_u32    s13, s9
    s_cbranch_scc0  .Ldf2g4_pro_skip
    global_load_dwordx2 v[28:29], v2, s[2:3]
    global_load_dwordx2 v[30:31], v2, s[4:5]
    s_waitcnt       vmcnt(0)
    v_add_nc_u32    v47, s27, v2
    ds_write_b64    v47, v[28:29]
    ds_write_b64    v47, v[30:31] offset:256
    s_waitcnt       lgkmcnt(0)
.Ldf2g4_pro_skip:
    s_add_u32       s2, s2, 16384
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 16384
    s_addc_u32      s5, s5, 0
    s_barrier

    s_setprio       1

.Ldf2g4_tile_loop:
    ; Issue next tile prefetch into v[28:31] while computing cur_lds_buf!
    s_add_u32       s26, s17, 8                 ; next_t_base = t_base + 8
    s_cmp_lt_u32    s26, s9
    s_cselect_b32   s24, 1, 0                   ; has_next
    s_add_u32       s26, s26, s13               ; next_t = t_base + 8 + wave_id
    s_cmp_lt_u32    s26, s9
    s_cselect_b32   s25, 1, 0                   ; load_valid
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Ldf2g4_no_pref
    global_load_dwordx2 v[28:29], v2, s[2:3]
    global_load_dwordx2 v[30:31], v2, s[4:5]
.Ldf2g4_no_pref:

    ; Compute n_tok = min(8, kv_len - t_base) tokens from LDS[cur_lds_buf] if active_wave
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldf2g4_comp_done

    s_sub_u32       s19, s9, s17
    s_min_u32       s19, s19, 8
    s_mov_b32       s20, 0
    s_mov_b32       s21, s18                    ; lds_read_base = cur_lds_buf

.Ldf2g4_tok_loop:
    v_add_nc_u32    v47, s21, v2
    ds_read_b64     v[32:33], v47
    ds_read_b64     v[34:35], v47 offset:256
    s_waitcnt       lgkmcnt(0)

    ; 4 Q-head dots via packed FP16 v_dot2_f32_f16 (8 VALU total!)
    v_dot2_f32_f16  v40, v4,  v32, 0
    v_dot2_f32_f16  v40, v5,  v33, v40
    v_dot2_f32_f16  v41, v6,  v32, 0
    v_dot2_f32_f16  v41, v7,  v33, v41
    v_dot2_f32_f16  v42, v8,  v32, 0
    v_dot2_f32_f16  v42, v9,  v33, v42
    v_dot2_f32_f16  v43, v10, v32, 0
    v_dot2_f32_f16  v43, v11, v33, v43

    ; Unpack shared FP16 V once -> FP32 v[36:39] (reused across all 4 Q heads!)
    v_lshrrev_b32   v39, 16, v35
    v_cvt_f32_f16   v38, v35
    v_cvt_f32_f16   v39, v39
    v_lshrrev_b32   v37, 16, v34
    v_cvt_f32_f16   v36, v34
    v_cvt_f32_f16   v37, v37

    ; Zero-LDS interleaved 4-head Wave32 DPP reduction
    DF2G4_WAVE32_SUM4 v40, v41, v42, v43, v44, v45, v46, v47

    ; Online softmax + FP32 V accumulation for heads 0..3
    DF2G4_UPDATE_HEAD v40, s28, s32, v12, v13, v14, v15
    DF2G4_UPDATE_HEAD v41, s29, s33, v16, v17, v18, v19
    DF2G4_UPDATE_HEAD v42, s30, s34, v20, v21, v22, v23
    DF2G4_UPDATE_HEAD v43, s31, s35, v24, v25, v26, v27

    s_add_u32       s21, s21, 512
    s_add_u32       s20, s20, 1
    s_cmp_lt_u32    s20, s19
    s_cbranch_scc1  .Ldf2g4_tok_loop

.Ldf2g4_comp_done:
    s_cmp_eq_u32    s24, 0
    s_cbranch_scc1  .Ldf2g4_fin

    ; Commit prefetched next tile -> LDS[cur_lds_buf ^ 4096 + wave_id*512]
    s_xor_b32       s18, s18, 4096
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Ldf2g4_wr_skip
    s_waitcnt       vmcnt(0)
    s_add_u32       s26, s18, s27
    v_add_nc_u32    v47, s26, v2
    ds_write_b64    v47, v[28:29]
    ds_write_b64    v47, v[30:31] offset:256
    s_waitcnt       lgkmcnt(0)
.Ldf2g4_wr_skip:
    s_add_u32       s2, s2, 16384
    s_addc_u32      s3, s3, 0
    s_add_u32       s4, s4, 16384
    s_addc_u32      s5, s5, 0
    s_add_u32       s17, s17, 8
    s_barrier
    s_branch        .Ldf2g4_tile_loop

.Ldf2g4_fin:
    s_setprio       0
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldf2g4_exit

    ; Normalize O_h /= l_h and store 4 Q heads (FP16 or FP32)
    s_lshl_b32      s36, s14, 5                 ; m * 32
    s_lshl_b32      s37, s10, 2                 ; kv_head * 4
    s_add_u32       s36, s36, s37               ; flat_q0

    s_cmp_eq_u32    s12, 0
    s_cbranch_scc0  .Ldf2g4_store_f16

    s_lshl_b32      s36, s36, 9                 ; flat_q0 * 512 B
    s_add_u32       s22, s6, s36
    s_addc_u32      s23, s7, 0
    .irp h, 0, 1, 2, 3
        v_rcp_f32   v44, s[32 + \h]
        v_mul_f32   v[12 + \h*4], v[12 + \h*4], v44
        v_mul_f32   v[13 + \h*4], v[13 + \h*4], v44
        v_mul_f32   v[14 + \h*4], v[14 + \h*4], v44
        v_mul_f32   v[15 + \h*4], v[15 + \h*4], v44
        global_store_dwordx4 v3, v[12 + \h*4 : 15 + \h*4], s[22:23] offset:(\h * 512)
    .endr
    s_endpgm

.Ldf2g4_store_f16:
    s_lshl_b32      s36, s36, 8                 ; flat_q0 * 256 B
    s_add_u32       s22, s6, s36
    s_addc_u32      s23, s7, 0
    .irp h, 0, 1, 2, 3
        v_rcp_f32       v44, s[32 + \h]
        v_mul_f32       v40, v[12 + \h*4], v44
        v_mul_f32       v41, v[13 + \h*4], v44
        v_mul_f32       v42, v[14 + \h*4], v44
        v_mul_f32       v43, v[15 + \h*4], v44
        v_cvt_f16_f32   v40, v40
        v_cvt_f16_f32   v41, v41
        v_cvt_f16_f32   v42, v42
        v_cvt_f16_f32   v43, v43
        v_and_b32       v40, 0xFFFF, v40
        v_lshl_or_b32   v40, v41, 16, v40
        v_and_b32       v42, 0xFFFF, v42
        v_lshl_or_b32   v41, v43, 16, v42
        global_store_dwordx2 v2, v[40:41], s[22:23] offset:(\h * 256)
    .endr

.Ldf2g4_exit:
    s_endpgm


; ============================================================================
; 13. flash_attn_swa_gqa_rel_tree
;     Stage 2 Dynamic Tree-Attention (M <= 16) with 16-bit Ancestor Bitmask,
;     Exact Tree Relative Position Bias, Dynamic Sinks, and SWA/Full Support!
;
;     User SGPRs (16): IDENTICAL to flash_attn_swa_gqa_rel, with 40-byte extra_ptr:
;       s[0:1]   = Q_ptr        (FP32[M, 24, 128])
;       s[2:3]   = K_cache_ptr  (FP8[8, max_seq, 128])
;       s[4:5]   = V_cache_ptr  (FP8[8, max_seq, 128])
;       s[6:7]   = KV_sc_ptr    (FP32[8, max_seq, 2])
;       s[8:9]   = rel_bias_ptr (FP32[M, 24, 1024], may be 0)
;       s[10:11] = gate_ptr     (FP32[M, 24, 128])
;       s[12:13] = out_ptr      (FP32[M, 24, 128])
;       s[14:15] = extra_ptr -> struct {
;                    uint64_t sink_ptr;       // [0..7]   FP32[M, 24]
;                    uint32_t seq_len;        // [8..11]  base_seq + M
;                    uint32_t window;         // [12..15] 1024 (SWA) or 0 (Full)
;                    uint32_t max_seq;        // [16..19] KV cache stride
;                    uint32_t M;              // [20..23] tree node count (1..16)
;                    uint64_t tree_mask_ptr;  // [24..31] uint16_t[M] bitmask (0 => causal)
;                    uint64_t tree_depth_ptr; // [32..39] uint16_t[M] node depth (0 => depth=m)
;                  } (40 B in GPU BO)
;     System SGPRs: s16 = tgid_x (q_head 0..23), s17 = tgid_y (node m 0..M-1)
;     Launch: vgprs=32, sgprs=64, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(24, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_tree
.p2align 8
.type flash_attn_swa_gqa_rel_tree,@function

flash_attn_swa_gqa_rel_tree:
    ; Load 40 B extra struct:
    ;   s[20:21]=sink_ptr, s22=seq_len, s23=window, s24=max_seq, s25=M,
    ;   s[48:49]=tree_mask_ptr, s[50:51]=tree_depth_ptr
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_load_dwordx4  s[48:51], s[14:15], 24
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s63, s25, 31                ; out_is_f16 (bit 31 of M)
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M

    s_cmp_le_u32    s25, 1
    s_cselect_b32   s26, 0, s17                 ; m (0..M-1)
    s_cmp_lt_u32    s26, s25
    s_cbranch_scc0  .Lfat_exit

    ; Build 1 KB FP8->FP32 LUT in LDS[0..1023]
    s_mov_b32       s27, 0
.Lfat_lut:
    v_add_nc_u32    v1, s27, v0
    AUX_DECODE_FP8  v2, v1, v3, v4
    v_lshlrev_b32   v3, 2, v1
    ds_write_b32    v3, v2
    s_add_u32       s27, s27, 32
    s_cmp_lt_u32    s27, 256
    s_cbranch_scc1  .Lfat_lut
    s_waitcnt       lgkmcnt(0)

    ; flat_q = m * 24 + q_head
    s_mul_i32       s28, s26, 24
    s_add_u32       s28, s28, s16
    s_lshl_b32      s29, s28, 9                 ; flat_q * 512 B

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B
    s_add_u32       s30, s0, s29
    s_addc_u32      s31, s1, 0
    global_load_dwordx4 v[8:11], v1, s[30:31]

    s_lshl_b32      s30, s28, 2
    s_load_dword    s32, s[20:21], s30          ; m_old = sink[m, q_head]
    s_mov_b32       s33, 0x3F800000             ; l_old = 1.0
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    s_mov_b32       s34, 0x3DB504F3             ; 1 / sqrt(128)
    v_mul_f32       v8,  s34, v8
    v_mul_f32       v9,  s34, v9
    v_mul_f32       v10, s34, v10
    v_mul_f32       v11, s34, v11

    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0

    ; Load tree_mask[m] (s52) and depth[m] (s53)
    s_or_b32        s54, s48, s49               ; has_tree_mask?
    s_cmp_eq_u32    s54, 0
    s_cbranch_scc0  .Lfat_ld_mask
    ; Standard causal mask: bits 0..m set (safe for m == 31 where 2 << 31 wraps in 32-bit!)
    s_mov_b32       s52, 1
    s_lshl_b32      s52, s52, s26
    s_sub_u32       s54, s52, 1
    s_or_b32        s52, s52, s54
    s_branch        .Lfat_mask_ok
.Lfat_ld_mask:
    s_lshl_b32      s30, s26, 1                 ; m * 2 B
    s_and_b32       s31, s30, 0xFFFFFFFC        ; 4-byte aligned offset
    s_load_dword    s52, s[48:49], s31
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s30, s26, 1
    s_lshl_b32      s30, s30, 4                 ; 0 or 16
    s_lshr_b32      s52, s52, s30
    s_and_b32       s52, s52, 0xFFFF
.Lfat_mask_ok:

    s_or_b32        s55, s50, s51               ; has_tree_depth?
    s_cmp_eq_u32    s55, 0
    s_cbranch_scc0  .Lfat_ld_depth
    s_mov_b32       s53, s26                    ; depth[m] = m
    s_branch        .Lfat_depth_ok
.Lfat_ld_depth:
    s_lshl_b32      s30, s26, 1
    s_and_b32       s31, s30, 0xFFFFFFFC
    s_load_dword    s53, s[50:51], s31
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s30, s26, 1
    s_lshl_b32      s30, s30, 4
    s_lshr_b32      s53, s53, s30
    s_and_b32       s53, s53, 0xFFFF
.Lfat_depth_ok:

    ; base_seq (s56) = (seq_len >= M) ? (seq_len - M) : 0
    s_cmp_ge_u32    s22, s25
    s_cbranch_scc0  .Lfat_fin
    s_sub_u32       s56, s22, s25               ; base_seq
    s_add_u32       s35, s56, s53               ; pos_m = base_seq + depth[m]

    ; start_pos = (window > 0 && pos_m + 1 > window) ? (pos_m + 1 - window) : 0
    s_mov_b32       s36, 0
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfat_full
    s_add_u32       s37, s35, 1
    s_cmp_gt_u32    s37, s23
    s_cbranch_scc0  .Lfat_full
    s_sub_u32       s36, s37, s23
.Lfat_full:

    ; 64-bit KV cache base for kv_head = q_head / 3
    s_mul_hi_u32    s37, s16, 0x55555556
    s_mul_i32       s38, s37, s24
    s_mul_hi_u32    s39, s37, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    s_or_b32        s42, s8, s9                 ; has_rel_bias?
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8, s8, s40
    s_addc_u32      s9, s9, 0

    s_mov_b32       s43, 0x3FB8AA3B             ; log2(e)

    ; --- Phase 1: Committed prefix KV tokens t in [start_pos .. base_seq - 1] ---
    ; Physical ring slots: s47 = start_pos % max_seq, s59 = base_seq % max_seq!
    AUX_MOD_U32     s47, s36, s24, s38, v24, v25, fat_start
    AUX_MOD_U32     s59, s56, s24, s38, v24, v25, fat_base

    s_mov_b32       s37, s36
    s_cmp_lt_u32    s37, s56
    s_cbranch_scc0  .Lfat_tree_phase

    ; Ping-pong double-buffered prefix KV loop (Buf A: v4,v5,s[44:45],s46; Buf B: v6,v7,s[60:61],s62)
    s_setprio       1
    FAR_PREFETCH    v4, v5, 44, 45, s46, fat_p0
    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s56
    s_cbranch_scc0  .Lfat_pfx_tail_A

.Lfat_pfx_loop:
    FAR_PREFETCH    v6, v7, 60, 61, s62, fat_pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR_COMPUTE     v4, v5, s44, s45, s46

    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s56
    s_cbranch_scc0  .Lfat_pfx_tail_B

    FAR_PREFETCH    v4, v5, 44, 45, s46, fat_pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR_COMPUTE     v6, v7, s60, s61, s62

    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s24
    s_cselect_b32   s47, 0, s47
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s56
    s_cbranch_scc1  .Lfat_pfx_loop

.Lfat_pfx_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR_COMPUTE     v4, v5, s44, s45, s46
    s_branch        .Lfat_tree_phase

.Lfat_pfx_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR_COMPUTE     v6, v7, s60, s61, s62

    ; --- Phase 2: Draft tree tokens via s_ff1_i32_b32 active-bit iterator + vmcnt(1) K_next/V_cur pipeline ---
    .macro FAT_POP_VALID s_j, s_dist, s_slot, lbl_none, tag
    .Lfat_pop_\tag:
        s_cmp_eq_u32    s52, 0
        s_cbranch_scc1  \lbl_none
        s_ff1_i32_b32   \s_j, s52               ; lowest active ancestor bit j in 0..15
        s_sub_u32       s38, s52, 1
        s_and_b32       s52, s52, s38           ; s52 &= (s52 - 1) clears bit j
        s_cmp_eq_u32    s55, 0
        s_cbranch_scc0  .Lfat_ldd_\tag
        s_mov_b32       s58, \s_j
        s_branch        .Lfat_dok_\tag
    .Lfat_ldd_\tag:
        s_lshl_b32      s30, \s_j, 1
        s_and_b32       s31, s30, 0xFFFFFFFC
        s_load_dword    s58, s[50:51], s31
        s_waitcnt       lgkmcnt(0)
        s_and_b32       s30, \s_j, 1
        s_lshl_b32      s30, s30, 4
        s_lshr_b32      s58, s58, s30
        s_and_b32       s58, s58, 0xFFFF
    .Lfat_dok_\tag:
        s_sub_u32       \s_dist, s53, s58       ; dist = depth[m] - depth[j]
        s_cmp_gt_u32    s23, 0
        s_cbranch_scc0  .Lfat_wok_\tag
        s_cmp_lt_u32    \s_dist, s23            ; SWA guard: dist < window
        s_cbranch_scc0  .Lfat_pop_\tag
    .Lfat_wok_\tag:
        s_add_u32       \s_slot, s59, \s_j
        s_sub_u32       s38, \s_slot, s24
        s_cmp_ge_u32    \s_slot, s24
        s_cselect_b32   \s_slot, s38, \s_slot   ; physical ring slot = (base_slot + j) % max_seq
    .endm

.Lfat_tree_phase:
    ; Mask tree_mask[m] (s52) to valid range [0 .. M-1] (safe for M in 1..32!)
    s_cmp_ge_u32    s25, 32
    s_cbranch_scc1  .Lfat_mask32_ok
    s_mov_b32       s38, 1
    s_lshl_b32      s38, s38, s25
    s_sub_u32       s38, s38, 1
    s_and_b32       s52, s52, s38
.Lfat_mask32_ok:

    ; Prologue: Pop first valid ancestor j_0 -> issue K(j_0) (v4), scales(j_0) (s[44:45]), rel_bias(j_0) (s46)
    FAT_POP_VALID   s57, s40, s37, .Lfat_fin, pro
    s_lshl_b32      s38, s37, 7
    v_add_nc_u32    v3, s38, v2
    global_load_dword v4, v3, s[2:3]            ; K(j_0) -> v4 (vmcnt == 1)
    s_lshl_b32      s39, s37, 3
    s_load_dwordx2  s[44:45], s[6:7], s39
    s_mov_b32       s46, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfat_pro_nb
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfat_pro_nb
    s_lshl_b32      s40, s40, 2
    s_load_dword    s46, s[8:9], s40
.Lfat_pro_nb:

.Lfat_tree_loop:
    ; 1. Issue V(j_cur) (v5) behind K(j_cur) (v4) -> FIFO: [K_cur(v4), V_cur(v5)] (vmcnt == 2)
    global_load_dword v5, v3, s[4:5]

    ; 2. Retire K(j_cur) (v4) & SMEM (s[44:45], s46); KEEP V(j_cur) (v5) IN FLIGHT (vmcnt == 1)!
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    v_mov_b32       v28, v4                     ; save retired K_cur in v28 (max_v = v28 <= 31!)
    s_mov_b32       s60, s44                    ; k_sc_cur
    s_mov_b32       s61, s45                    ; v_sc_cur
    s_mov_b32       s62, s46                    ; rb_cur

    ; 3. Pop next valid ancestor j_next (if any) and prefetch K(j_next) into v4!
    s_mov_b32       s54, 1                      ; has_next = 1
    FAT_POP_VALID   s57, s40, s37, .Lfat_no_jnext, step
    s_lshl_b32      s38, s37, 7
    v_add_nc_u32    v3, s38, v2
    global_load_dword v4, v3, s[2:3]            ; K(j_next) -> FIFO: [V_cur(v5), K_next(v4)] (vmcnt == 2)
    s_branch        .Lfat_k_dec
.Lfat_no_jnext:
    s_mov_b32       s54, 0                      ; has_next = 0 (FIFO: [V_cur(v5)], vmcnt == 1)

.Lfat_k_dec:
    ; 4. Decode K(j_cur) (v28) via 1 KB LDS LUT & compute Q·K + rel_bias while V_cur (+ K_next) stream!
    v_and_b32       v16, 0xFF, v28
    v_lshlrev_b32   v16, 2, v16
    ds_read_b32     v16, v16
    v_bfe_u32       v17, v28, 8, 8
    v_lshlrev_b32   v17, 2, v17
    ds_read_b32     v17, v17
    v_bfe_u32       v18, v28, 16, 8
    v_lshlrev_b32   v18, 2, v18
    ds_read_b32     v18, v18
    v_bfe_u32       v19, v28, 24, 8
    v_lshlrev_b32   v19, 2, v19
    ds_read_b32     v19, v19
    s_waitcnt       lgkmcnt(0)

    v_mul_f32       v24, v8,  v16
    v_fma_f32       v24, v9,  v17, v24
    v_fma_f32       v24, v10, v18, v24
    v_fma_f32       v24, v11, v19, v24
    v_mul_f32       v24, s60, v24
    AUX_WAVE32_SUM  v24, v25
    v_add_f32       v24, s62, v24               ; score = Q·K/sqrt(128) + rel_bias

    ; 5. Retire V(j_cur) (v5) via vmcnt(1) (keeping K(j_next) in flight!) & issue V_cur's 4 LDS LUT reads
    ;    BEFORE online softmax so LDS LUT latency hides 100% behind 2x v_exp_f32 + O rescale!
    s_cmp_eq_u32    s54, 0
    s_cbranch_scc1  .Lfat_v_drain_last
    s_waitcnt       vmcnt(1)
    s_branch        .Lfat_v_dec
.Lfat_v_drain_last:
    s_waitcnt       vmcnt(0)
.Lfat_v_dec:
    v_and_b32       v20, 0xFF, v5
    v_lshlrev_b32   v20, 2, v20
    ds_read_b32     v20, v20
    v_bfe_u32       v21, v5, 8, 8
    v_lshlrev_b32   v21, 2, v21
    ds_read_b32     v21, v21
    v_bfe_u32       v22, v5, 16, 8
    v_lshlrev_b32   v22, 2, v22
    ds_read_b32     v22, v22
    v_bfe_u32       v23, v5, 24, 8
    v_lshlrev_b32   v23, 2, v23
    ds_read_b32     v23, v23

    ; 6. Online softmax update overlapped with V(j_cur) LDS LUT reads (+ K(j_next) VMEM)!
    v_max_f32       v25, s32, v24
    v_sub_f32       v26, s32, v25
    v_mul_f32       v26, s43, v26
    v_exp_f32       v26, v26                    ; alpha
    v_sub_f32       v24, v24, v25
    v_mul_f32       v24, s43, v24
    v_exp_f32       v24, v24                    ; p
    v_fma_f32       v27, s33, v26, v24
    v_readfirstlane_b32 s32, v25
    v_readfirstlane_b32 s33, v27

    v_cmp_neq_f32   vcc_lo, 1.0, v26
    s_cbranch_vccz  .Lfat_skip_rs
    v_mul_f32       v12, v12, v26
    v_mul_f32       v13, v13, v26
    v_mul_f32       v14, v14, v26
    v_mul_f32       v15, v15, v26
.Lfat_skip_rs:
    v_mul_f32       v24, s61, v24               ; pv = p * v_sc_cur
    s_waitcnt       lgkmcnt(0)                  ; 0-cycle stall: V_cur LUT reads already completed!

    ; 7. Issue SMEM scales(j_next) & rel_bias(j_next) AFTER V_cur LDS LUT reads complete!
    s_cmp_eq_u32    s54, 0
    s_cbranch_scc1  .Lfat_v_fma
    s_lshl_b32      s39, s37, 3
    s_load_dwordx2  s[44:45], s[6:7], s39
    s_mov_b32       s46, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfat_v_fma
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfat_v_fma
    s_lshl_b32      s40, s40, 2
    s_load_dword    s46, s[8:9], s40

.Lfat_v_fma:
    v_fma_f32       v12, v24, v20, v12
    v_fma_f32       v13, v24, v21, v13
    v_fma_f32       v14, v24, v22, v14
    v_fma_f32       v15, v24, v23, v15

    s_cmp_lg_u32    s54, 0
    s_cbranch_scc1  .Lfat_tree_loop

.Lfat_fin:
    s_setprio       0
    v_rcp_f32       v24, s33
    v_mul_f32       v12, v12, v24
    v_mul_f32       v13, v13, v24
    v_mul_f32       v14, v14, v24
    v_mul_f32       v15, v15, v24

    s_add_u32       s30, s10, s29
    s_addc_u32      s31, s11, 0
    global_load_dwordx4 v[16:19], v1, s[30:31]
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3
        v_mul_f32   v[16+\k], 0xBFB8AA3B, v[16+\k]
        v_exp_f32   v[16+\k], v[16+\k]
        v_add_f32   v[16+\k], 1.0, v[16+\k]
        v_rcp_f32   v[16+\k], v[16+\k]
        v_mul_f32   v[12+\k], v[12+\k], v[16+\k]
    .endr

    s_cmp_eq_u32    s63, 0
    s_cbranch_scc0  .Lfat_store_f16
    s_add_u32       s30, s12, s29
    s_addc_u32      s31, s13, 0
    global_store_dwordx4 v1, v[12:15], s[30:31]
    s_endpgm
.Lfat_store_f16:
    s_lshl_b32      s30, s28, 8                 ; flat_q * 256 B (128 * 2 B)
    s_add_u32       s30, s12, s30
    s_addc_u32      s31, s13, 0
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_and_b32       v12, 0xFFFF, v12
    v_lshl_or_b32   v12, v13, 16, v12
    v_and_b32       v14, 0xFFFF, v14
    v_lshl_or_b32   v13, v15, 16, v14
    v_lshlrev_b32   v1, 3, v0                   ; lane * 8 B (4 FP16s)
    global_store_dwordx2 v1, v[12:13], s[30:31]

.Lfat_exit:
    s_endpgm


; ============================================================================
; 14. sconv4_static_tree_m
;     Stage 2 Tree-Aware Inkling2LoopShortConvolution (READ-ONLY state_ptr!):
;       Walks parent[m] up 3 hops to fetch exact tree ancestors (falling back
;       to committed state[2]=t-1, state[1]=t-2, state[0]=t-3 once parent < 0).
;       100% bit-exact match to sequential M=1 on every branching tree path!
;
;     User SGPRs (12):
;       s[0:1] = x_ptr      (FP32[M, D], MUST NOT alias y_ptr!)
;       s[2:3] = w_ptr      (BF16[D, 4], w[3]=lag0, w[0]=lag3)
;       s[4:5] = state_ptr  (FP32[3, D], READ-ONLY [t-3, t-2, t-1])
;       s[6:7] = y_ptr      (FP32[M, D])
;       s[8:9] = parent_ptr (int32_t[M], parent[m] in {-1, 0..m-1}, or 0 for linear)
;       s10    = D          (2304 or 1024)
;       s11    = M          (1..16)
;     System SGPRs: s12 = tgid_x, s13 = tgid_y (node m)
;     Launch: vgprs=24, sgprs=32, user_sgprs=12, lds_bytes=0, needs_tgid_y=true,
;             grid=((D + 31) / 32, M, 1), block=(32, 1, 1)
; ============================================================================
.globl sconv4_static_tree_m
.p2align 8
.type sconv4_static_tree_m,@function

sconv4_static_tree_m:
    s_cmp_le_u32    s11, 1
    s_cselect_b32   s14, 0, s13                 ; m (guarded if M <= 1)
    s_cmp_lt_u32    s14, s11
    s_cbranch_scc0  .Lsct_exit

    s_lshl_b32      s15, s12, 5
    v_add_nc_u32    v1, s15, v0                 ; channel c
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s16, vcc_lo
    s_cbranch_execz .Lsct_exit

    ; Walk 3 ancestor hops: s17=a1 (lag1), s18=a2 (lag2), s19=a3 (lag3)
    ; Encoding: >= 0 -> node index in x_ptr; -1 -> state[2](t-1), -2 -> state[1](t-2), -3 -> state[0](t-3)
    s_or_b32        s20, s8, s9                 ; has_parent?
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc0  .Lsct_walk
    ; Linear fallback: a1 = m - 1, a2 = m - 2, a3 = m - 3
    s_sub_i32       s17, s14, 1
    s_sub_i32       s18, s14, 2
    s_sub_i32       s19, s14, 3
    s_branch        .Lsct_walk_ok

.Lsct_walk:
    s_lshl_b32      s21, s14, 2
    s_load_dword    s17, s[8:9], s21            ; a1 = parent[m]
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s17, 0
    s_cbranch_scc0  .Lsct_w2
    s_mov_b32       s17, -1
    s_mov_b32       s18, -2
    s_mov_b32       s19, -3
    s_branch        .Lsct_walk_ok
.Lsct_w2:
    s_lshl_b32      s21, s17, 2
    s_load_dword    s18, s[8:9], s21            ; a2 = parent[a1]
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s18, 0
    s_cbranch_scc0  .Lsct_w3
    s_mov_b32       s18, -1
    s_mov_b32       s19, -2
    s_branch        .Lsct_walk_ok
.Lsct_w3:
    s_lshl_b32      s21, s18, 2
    s_load_dword    s19, s[8:9], s21            ; a3 = parent[a2]
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s19, 0
    s_cbranch_scc0  .Lsct_walk_ok
    s_mov_b32       s19, -1

.Lsct_walk_ok:
    ; Load 4 BF16 weights w[c, 0..3]
    v_lshlrev_b32   v2, 3, v1
    global_load_dwordx2 v[4:5], v2, s[2:3]

    ; Load x[m, c] (lag 0 -> v13)
    s_lshl_b32      s22, s10, 2                 ; D * 4 B
    v_lshlrev_b32   v3, 2, v1                   ; c * 4 B
    s_mul_i32       s23, s14, s22
    v_add_nc_u32    v12, s23, v3
    global_load_dword v13, v12, s[0:1]

    ; Helper inline loads for a1(s17)->v10, a2(s18)->v9, a3(s19)->v8
    .irp pair, 17, 18, 19
        .if \pair == 17
            s_mov_b32 s24, s17
        .elseif \pair == 18
            s_mov_b32 s24, s18
        .else
            s_mov_b32 s24, s19
        .endif
        s_cmp_ge_i32    s24, 0
        s_cbranch_scc0  .Lsct_st_\pair
        s_mul_i32       s25, s24, s22
        v_add_nc_u32    v2, s25, v3
        .if \pair == 17
            global_load_dword v10, v2, s[0:1]
        .elseif \pair == 18
            global_load_dword v9,  v2, s[0:1]
        .else
            global_load_dword v8,  v2, s[0:1]
        .endif
        s_branch        .Lsct_ld_\pair
.Lsct_st_\pair:
        ; state index = 3 + s24 (-1 -> 2, -2 -> 1, -3 -> 0)
        s_add_i32       s25, s24, 3
        s_mul_i32       s25, s25, s22
        v_add_nc_u32    v2, s25, v3
        .if \pair == 17
            global_load_dword v10, v2, s[4:5]
        .elseif \pair == 18
            global_load_dword v9,  v2, s[4:5]
        .else
            global_load_dword v8,  v2, s[4:5]
        .endif
.Lsct_ld_\pair:
    .endr

    s_waitcnt       vmcnt(0)

    ; Unpack BF16 weights: v4=w0(lag3), v5=w1(lag2), v6=w2(lag1), v7=w3(lag0)
    v_and_b32       v7, 0xFFFF0000, v5
    v_lshlrev_b32   v6, 16, v5
    v_and_b32       v5, 0xFFFF0000, v4
    v_lshlrev_b32   v4, 16, v4

    v_mul_f32       v14, v4, v8                 ; w0 * lag3
    v_fma_f32       v14, v5, v9,  v14           ; + w1 * lag2
    v_fma_f32       v14, v6, v10, v14           ; + w2 * lag1
    v_fma_f32       v14, v7, v13, v14           ; + w3 * lag0
    v_add_f32       v14, v14, v13               ; + residual
    v_mul_f32       v14, 0x3EE4F92E, v14        ; / sqrt(5)
    global_store_dword v12, v14, s[6:7]

.Lsct_exit:
    s_endpgm


; ============================================================================
; 15. sconv4_dynamic_kv_tree_m
;     Stage 2 Tree-Aware Inkling2LoopDynamicShortConvolution (READ-ONLY state_ptr!):
;
;     User SGPRs (14):
;       s[0:1]   = x_ptr        (FP32[M, D], MUST NOT alias y_ptr!)
;       s[2:3]   = static_w_ptr (BF16[4, D], row 0=lag0)
;       s[4:5]   = dyn_w_ptr    (FP32[M, 8, 4])
;       s[6:7]   = state_ptr    (FP32[3, D], READ-ONLY [t-3, t-2, t-1])
;       s[8:9]   = y_ptr        (FP32[M, D])
;       s[10:11] = parent_ptr   (int32_t[M], or 0 for linear)
;       s12      = D            (1024)
;       s13      = M            (1..16)
;     System SGPRs: s14 = tgid_x, s15 = tgid_y (node m)
;     Launch: vgprs=32, sgprs=40, user_sgprs=14, lds_bytes=0, needs_tgid_y=true,
;             grid=((D + 31) / 32, M, 1), block=(32, 1, 1)
; ============================================================================
.globl sconv4_dynamic_kv_tree_m
.p2align 8
.type sconv4_dynamic_kv_tree_m,@function

sconv4_dynamic_kv_tree_m:
    s_cmp_le_u32    s13, 1
    s_cselect_b32   s16, 0, s15                 ; m (guarded if M <= 1)
    s_cmp_lt_u32    s16, s13
    s_cbranch_scc0  .Lscdt_exit

    s_lshl_b32      s17, s14, 5
    v_add_nc_u32    v1, s17, v0                 ; channel c
    v_cmp_lt_u32    vcc_lo, v1, s12
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz .Lscdt_exit

    ; Walk 3 ancestor hops into s19=a1, s20=a2, s21=a3
    s_or_b32        s22, s10, s11
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc0  .Lscdt_walk
    s_sub_i32       s19, s16, 1
    s_sub_i32       s20, s16, 2
    s_sub_i32       s21, s16, 3
    s_branch        .Lscdt_walk_ok

.Lscdt_walk:
    s_lshl_b32      s23, s16, 2
    s_load_dword    s19, s[10:11], s23
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s19, 0
    s_cbranch_scc0  .Lscdt_w2
    s_mov_b32       s19, -1
    s_mov_b32       s20, -2
    s_mov_b32       s21, -3
    s_branch        .Lscdt_walk_ok
.Lscdt_w2:
    s_lshl_b32      s23, s19, 2
    s_load_dword    s20, s[10:11], s23
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s20, 0
    s_cbranch_scc0  .Lscdt_w3
    s_mov_b32       s20, -1
    s_mov_b32       s21, -2
    s_branch        .Lscdt_walk_ok
.Lscdt_w3:
    s_lshl_b32      s23, s20, 2
    s_load_dword    s21, s[10:11], s23
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_i32    s21, 0
    s_cbranch_scc0  .Lscdt_walk_ok
    s_mov_b32       s21, -1

.Lscdt_walk_ok:
    ; Load 4 static BF16 weights
    s_lshl_b32      s24, s12, 1                 ; D * 2 B
    v_lshlrev_b32   v2, 1, v1
    global_load_ushort v4, v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_ushort v5, v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_ushort v6, v2, s[2:3]
    v_add_nc_u32    v2, s24, v2
    global_load_ushort v7, v2, s[2:3]

    ; Load dyn_w[m, c>>7, 0..3]
    s_lshl_b32      s25, s16, 7                 ; m * 128 B
    v_lshrrev_b32   v11, 7, v1
    v_lshlrev_b32   v11, 4, v11
    v_add_nc_u32    v11, s25, v11
    global_load_dwordx4 v[16:19], v11, s[4:5]

    ; Load x[m, c] (lag0 -> v13) and a1->v10, a2->v9, a3->v8
    s_lshl_b32      s26, s12, 2                 ; D * 4 B
    v_lshlrev_b32   v3, 2, v1
    s_mul_i32       s27, s16, s26
    v_add_nc_u32    v12, s27, v3
    global_load_dword v13, v12, s[0:1]

    .irp pair, 19, 20, 21
        .if \pair == 19
            s_mov_b32 s28, s19
        .elseif \pair == 20
            s_mov_b32 s28, s20
        .else
            s_mov_b32 s28, s21
        .endif
        s_cmp_ge_i32    s28, 0
        s_cbranch_scc0  .Lscdt_st_\pair
        s_mul_i32       s29, s28, s26
        v_add_nc_u32    v2, s29, v3
        .if \pair == 19
            global_load_dword v10, v2, s[0:1]
        .elseif \pair == 20
            global_load_dword v9,  v2, s[0:1]
        .else
            global_load_dword v8,  v2, s[0:1]
        .endif
        s_branch        .Lscdt_ld_\pair
.Lscdt_st_\pair:
        s_add_i32       s29, s28, 3
        s_mul_i32       s29, s29, s26
        v_add_nc_u32    v2, s29, v3
        .if \pair == 19
            global_load_dword v10, v2, s[6:7]
        .elseif \pair == 20
            global_load_dword v9,  v2, s[6:7]
        .else
            global_load_dword v8,  v2, s[6:7]
        .endif
.Lscdt_ld_\pair:
    .endr

    s_waitcnt       vmcnt(0)

    v_lshlrev_b32   v4, 16, v4
    v_lshlrev_b32   v5, 16, v5
    v_lshlrev_b32   v6, 16, v6
    v_lshlrev_b32   v7, 16, v7
    v_add_f32       v16, v4, v16
    v_add_f32       v17, v5, v17
    v_add_f32       v18, v6, v18
    v_add_f32       v19, v7, v19

    v_mul_f32       v14, v16, v13               ; w0 * lag0
    v_fma_f32       v14, v17, v10, v14          ; + w1 * lag1
    v_fma_f32       v14, v18, v9,  v14          ; + w2 * lag2
    v_fma_f32       v14, v19, v8,  v14          ; + w3 * lag3
    v_add_f32       v14, v14, v13               ; + residual
    v_mul_f32       v14, 0x3EAAAAAB, v14        ; / 3.0
    global_store_dword v12, v14, s[8:9]

.Lscdt_exit:
    s_endpgm


; ============================================================================
; 16. kv_compact_branch_fp8
;     Stage 2 In-Place Topological KV Cache Compaction:
;       For i = 0 .. n_acc - 1 (branch_slots[i] >= i):
;         copy K_fp8[kv_head, base_seq + branch_slots[i]] -> K_fp8[kv_head, base_seq + i]
;         copy V_fp8[kv_head, base_seq + branch_slots[i]] -> V_fp8[kv_head, base_seq + i]
;         copy KV_sc[kv_head, base_seq + branch_slots[i]] -> KV_sc[kv_head, base_seq + i]
;
;     User SGPRs (11):
;       s[0:1] = K_cache_ptr      (FP8[8, max_seq, 128])
;       s[2:3] = V_cache_ptr      (FP8[8, max_seq, 128])
;       s[4:5] = KV_sc_ptr        (FP32[8, max_seq, 2])
;       s[6:7] = branch_slots_ptr (uint32_t[n_acc], topological branch_slots[i] >= i)
;       s8     = base_seq
;       s9     = max_seq
;       s10    = n_acc            (0..16)
;     System SGPR: s11 = tgid_x (kv_head 0..7)
;     Launch: vgprs=16, sgprs=32, user_sgprs=11, lds_bytes=0,
;             grid=(8, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl kv_compact_branch_fp8
.p2align 8
.type kv_compact_branch_fp8,@function

kv_compact_branch_fp8:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lkvc_exit

    ; 64-bit KV base for kv_head = s11
    s_mul_i32       s12, s11, s9
    s_mul_hi_u32    s13, s11, s9
    s_lshl_b64      s[14:15], s[12:13], 7
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, s15
    s_lshl_b64      s[14:15], s[12:13], 3
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, s15

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (32 lanes = 128 B!)
    ; Physical ring base s27 = base_seq % max_seq (handles SWA ring wrap safely!)
    AUX_MOD_U32     s27, s8, s9, s16, v2, v3, kvc_base
    s_mov_b32       s16, 0                      ; i = 0..n_acc-1

.Lkvc_loop:
    s_lshl_b32      s17, s16, 2
    s_load_dword    s18, s[6:7], s17            ; slot = branch_slots[i]
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s18, s16                    ; slot == i -> already in place!
    s_cbranch_scc1  .Lkvc_next

    ; src_t = (base_mod + slot) % max_seq, dst_t = (base_mod + i) % max_seq
    s_add_u32       s19, s27, s18
    s_sub_u32       s28, s19, s9
    s_cmp_ge_u32    s19, s9
    s_cselect_b32   s19, s28, s19
    s_add_u32       s20, s27, s16
    s_sub_u32       s28, s20, s9
    s_cmp_ge_u32    s20, s9
    s_cselect_b32   s20, s28, s20

    s_lshl_b32      s21, s19, 7                 ; src_t * 128 B
    s_lshl_b32      s22, s20, 7                 ; dst_t * 128 B
    v_add_nc_u32    v2, s21, v1
    v_add_nc_u32    v3, s22, v1
    global_load_dword v4, v2, s[0:1]            ; K[src_t]
    global_load_dword v5, v2, s[2:3]            ; V[src_t]
    s_lshl_b32      s23, s19, 3                 ; src_t * 8 B
    s_load_dwordx2  s[24:25], s[4:5], s23       ; KV_sc[src_t]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    global_store_dword v3, v4, s[0:1]           ; K[dst_t]
    global_store_dword v3, v5, s[2:3]           ; V[dst_t]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_lshl_b32      s23, s20, 3                 ; dst_t * 8 B
    v_mov_b32       v6, s23
    v_mov_b32       v7, s24
    v_mov_b32       v8, s25
    global_store_dwordx2 v6, v[7:8], s[4:5]     ; KV_sc[dst_t]
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt_vscnt null, 0

.Lkvc_next:
    s_add_u32       s16, s16, 1
    s_cmp_lt_u32    s16, s10
    s_cbranch_scc1  .Lkvc_loop

.Lkvc_exit:
    s_endpgm


; ============================================================================
; 17. flash_attn_swa_gqa_rel_splitk
;     Split-K M=1 GQA-3 FP8 KV Attention (Phase 1: per-split online softmax):
;       Splits logical KV range [start_pos, seq_len) evenly across S_splits WGs
;       along tgid_y, computing exact unnormalized FP32 partials:
;         partial_out[q_head, split_id, 0..127] = sum_{t in split} exp(s_t - m_s) * V_t
;         partial_ml[q_head, split_id, 0..1]    = (m_s, l_s)
;       Empty splits (t_lo >= t_hi) write m_s = -1e30f (0xF1000000), l_s = 0.0f, O_s = 0.
;       Supports both Full (window=0) and SWA ring-buffer (window>0, AUX_MOD_U32),
;       and exact relative position bias rel_bias[q_head, dist] for dist < 1024.
;
;     User SGPRs (16):
;       s[0:1]   = Q_ptr           (FP32[24, 128])
;       s[2:3]   = K_cache_ptr     (FP8[8, max_seq, 128])
;       s[4:5]   = V_cache_ptr     (FP8[8, max_seq, 128])
;       s[6:7]   = KV_sc_ptr       (FP32[8, max_seq, 2])
;       s[8:9]   = rel_bias_ptr    (FP32[24, 1024], may be 0 if none)
;       s[10:11] = partial_out_ptr (FP32[24, S_splits, 128])
;       s[12:13] = partial_ml_ptr  (FP32[24, S_splits, 2])
;       s[14:15] = extra_ptr       (pointer to struct { uint32_t seq_len; uint32_t window;
;                                   uint32_t max_seq; uint32_t S_splits; } — 16 B in GPU BO!)
;     System SGPRs: s16 = tgid_x (q_head 0..23), s17 = tgid_y (split_id 0..S_splits-1)
;     Launch: vgprs=32, sgprs=48, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(24, S_splits, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_splitk
.p2align 8
.type flash_attn_swa_gqa_rel_splitk,@function

flash_attn_swa_gqa_rel_splitk:
    ; Load extra params: s20=seq_len, s21=window, s22=max_seq, s23=S_splits
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_waitcnt       lgkmcnt(0)

    s_cmp_lt_u32    s16, 24
    s_cbranch_scc0  .Lfask_exit
    s_cmp_lt_u32    s17, s23
    s_cbranch_scc0  .Lfask_exit
    s_cmp_eq_u32    s23, 0
    s_cbranch_scc1  .Lfask_exit

    ; Compute flat_split = q_head * S_splits + split_id -> s24
    s_mul_i32       s24, s16, s23
    s_add_u32       s24, s24, s17

    ; Output accumulators O_s[0..3] = 0, m_s = -1e30f (0xF1000000), l_s = 0.0f
    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0
    s_mov_b32       s32, 0xF1000000             ; m_s = -1e30f
    s_mov_b32       s33, 0                      ; l_s = 0.0f

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B

    ; Guard seq_len == 0 -> empty split
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc1  .Lfask_store

    ; start_pos = (window > 0 && seq_len > window) ? (seq_len - window) : 0 -> s25
    s_mov_b32       s25, 0
    s_cmp_gt_u32    s21, 0
    s_cbranch_scc0  .Lfask_full
    s_cmp_gt_u32    s20, s21
    s_cbranch_scc0  .Lfask_full
    s_sub_u32       s25, s20, s21
.Lfask_full:
    ; total_len = seq_len - start_pos -> s26
    s_sub_u32       s26, s20, s25
    ; chunk = (total_len + S_splits - 1) / S_splits -> s27
    s_add_u32       s28, s26, s23
    s_sub_u32       s28, s28, 1
    AUX_DIV_U32     s27, s28, s23, s29, v24, v25, fask_chunk

    ; t_lo = start_pos + split_id * chunk -> s30
    ; t_hi = min(seq_len, t_lo + chunk)   -> s31 (exclusive!)
    s_mul_i32       s28, s17, s27
    s_add_u32       s30, s25, s28
    s_cmp_lt_u32    s30, s20
    s_cbranch_scc0  .Lfask_store                ; empty split -> store (m=-1e30, l=0, O=0)
    s_add_u32       s31, s30, s27
    s_min_u32       s31, s31, s20
    s_cmp_lt_u32    s30, s31
    s_cbranch_scc0  .Lfask_store

    ; Build 1 KB FP8->FP32 LUT in LDS[0..1023]
    s_mov_b32       s28, 0
.Lfask_lut:
    v_add_nc_u32    v3, s28, v0
    AUX_DECODE_FP8  v4, v3, v5, v6
    v_lshlrev_b32   v5, 2, v3
    ds_write_b32    v5, v4
    s_add_u32       s28, s28, 32
    s_cmp_lt_u32    s28, 256
    s_cbranch_scc1  .Lfask_lut
    s_waitcnt       lgkmcnt(0)

    ; Load Q[q_head, 0..127] * (1/sqrt(128)) into v[8:11]
    s_lshl_b32      s28, s16, 9                 ; q_head * 512 B
    s_add_u32       s0, s0, s28
    s_addc_u32      s1, s1, 0
    global_load_dwordx4 v[8:11], v1, s[0:1]
    s_waitcnt       vmcnt(0)
    s_mov_b32       s34, 0x3DB504F3             ; 1 / sqrt(128)
    v_mul_f32       v8,  s34, v8
    v_mul_f32       v9,  s34, v9
    v_mul_f32       v10, s34, v10
    v_mul_f32       v11, s34, v11

    ; 64-bit KV cache base for kv_head = q_head / 3
    s_mul_hi_u32    s35, s16, 0x55555556
    s_mul_i32       s36, s35, s22
    s_mul_hi_u32    s37, s35, s22
    s_lshl_b64      s[38:39], s[36:37], 7
    s_add_u32       s2, s2, s38
    s_addc_u32      s3, s3, s39
    s_add_u32       s4, s4, s38
    s_addc_u32      s5, s5, s39
    s_lshl_b64      s[38:39], s[36:37], 3
    s_add_u32       s6, s6, s38
    s_addc_u32      s7, s7, s39

    ; rel_bias base for q_head: q_head * 1024 * 4 = q_head << 12
    s_or_b32        s40, s8, s9                 ; has_rel_bias?
    s_lshl_b32      s38, s16, 12
    s_add_u32       s8, s8, s38
    s_addc_u32      s9, s9, 0

    s_sub_u32       s35, s20, 1                 ; t_max = seq_len - 1 (for dist = t_max - t)
    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    ; Physical ring slot s47 = t_lo % max_seq
    AUX_MOD_U32     s47, s30, s22, s38, v24, v25, fask_start

.Lfask_loop:
    s_lshl_b32      s38, s47, 7                 ; t_slot * 128 B
    v_add_nc_u32    v3, s38, v2
    global_load_dword v4, v3, s[2:3]            ; 4 K bytes
    global_load_dword v5, v3, s[4:5]            ; 4 V bytes
    s_lshl_b32      s39, s47, 3                 ; t_slot * 8 B
    s_load_dwordx2  s[44:45], s[6:7], s39       ; (k_scale, v_scale)

    ; Optional relative position bias: dist = t_max - t; if (has_rel && dist < 1024) load rel_bias[dist]
    s_mov_b32       s46, 0                      ; rel_b = 0.0
    s_cmp_eq_u32    s40, 0
    s_cbranch_scc1  .Lfask_nb
    s_sub_u32       s42, s35, s30               ; dist = t_max - t
    s_cmp_lt_u32    s42, 1024
    s_cbranch_scc0  .Lfask_nb
    s_lshl_b32      s42, s42, 2
    s_load_dword    s46, s[8:9], s42
.Lfask_nb:
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode 4 K bytes via 1 KB LUT
    v_and_b32       v16, 0xFF, v4
    v_lshlrev_b32   v16, 2, v16
    ds_read_b32     v16, v16
    v_bfe_u32       v17, v4, 8, 8
    v_lshlrev_b32   v17, 2, v17
    ds_read_b32     v17, v17
    v_bfe_u32       v18, v4, 16, 8
    v_lshlrev_b32   v18, 2, v18
    ds_read_b32     v18, v18
    v_bfe_u32       v19, v4, 24, 8
    v_lshlrev_b32   v19, 2, v19
    ds_read_b32     v19, v19
    ; Decode 4 V bytes via 1 KB LUT
    v_and_b32       v20, 0xFF, v5
    v_lshlrev_b32   v20, 2, v20
    ds_read_b32     v20, v20
    v_bfe_u32       v21, v5, 8, 8
    v_lshlrev_b32   v21, 2, v21
    ds_read_b32     v21, v21
    v_bfe_u32       v22, v5, 16, 8
    v_lshlrev_b32   v22, 2, v22
    ds_read_b32     v22, v22
    v_bfe_u32       v23, v5, 24, 8
    v_lshlrev_b32   v23, 2, v23
    ds_read_b32     v23, v23
    s_waitcnt       lgkmcnt(0)

    ; Q·K * k_scale + rel_bias
    v_mul_f32       v24, v8,  v16
    v_fma_f32       v24, v9,  v17, v24
    v_fma_f32       v24, v10, v18, v24
    v_fma_f32       v24, v11, v19, v24
    v_mul_f32       v24, s44, v24
    AUX_WAVE32_SUM  v24, v25
    v_add_f32       v24, s46, v24               ; score = Q·K/sqrt(128) + rel_bias

    ; Online softmax update
    v_max_f32       v25, s32, v24               ; m_new
    v_sub_f32       v26, s32, v25
    v_mul_f32       v26, s41, v26
    v_exp_f32       v26, v26                    ; alpha
    v_sub_f32       v24, v24, v25
    v_mul_f32       v24, s41, v24
    v_exp_f32       v24, v24                    ; p
    v_fma_f32       v27, s33, v26, v24          ; l_new
    v_readfirstlane_b32 s32, v25
    v_readfirstlane_b32 s33, v27

    v_cmp_neq_f32   vcc_lo, 1.0, v26
    s_cbranch_vccz  .Lfask_skip_rs
    v_mul_f32       v12, v12, v26
    v_mul_f32       v13, v13, v26
    v_mul_f32       v14, v14, v26
    v_mul_f32       v15, v15, v26
.Lfask_skip_rs:

    v_mul_f32       v24, s45, v24               ; p * v_scale
    v_fma_f32       v12, v24, v20, v12
    v_fma_f32       v13, v24, v21, v13
    v_fma_f32       v14, v24, v22, v14
    v_fma_f32       v15, v24, v23, v15

    s_add_u32       s47, s47, 1
    s_cmp_ge_u32    s47, s22
    s_cselect_b32   s47, 0, s47
    s_add_u32       s30, s30, 1
    s_cmp_lt_u32    s30, s31
    s_cbranch_scc1  .Lfask_loop

.Lfask_store:
    ; Store partial_out[q_head, split_id, 0..127] (flat_split * 512 B)
    s_lshl_b32      s38, s24, 9
    s_add_u32       s10, s10, s38
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v1, v[12:15], s[10:11]

    ; Lane 0 stores partial_ml[q_head, split_id, 0..1] = (m_s, l_s) (flat_split * 8 B)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s39, vcc_lo
    s_cbranch_execz .Lfask_exit
    s_lshl_b32      s38, s24, 3
    v_mov_b32       v24, s38
    v_mov_b32       v25, s32
    v_mov_b32       v26, s33
    global_store_dwordx2 v24, v[25:26], s[12:13]

.Lfask_exit:
    s_endpgm


; ============================================================================
; 18. flash_attn_rel_merge_splitk
;     Split-K M=1 GQA-3 Attention (Phase 2: exact merge + dynamic sink + sigmoid gate):
;       Initializes (m_acc = sink[q_head], l_acc = 1.0, O_acc = 0.0),
;       merges all S_splits partials (skipping empty splits where l_s == 0),
;       normalizes O_acc / l_acc, multiplies by sigmoid(gate[q_head, 0..127]),
;       and writes out[q_head, 0..127].
;
;     User SGPRs (11):
;       s[0:1] = partial_out_ptr (FP32[24, S_splits, 128])
;       s[2:3] = partial_ml_ptr  (FP32[24, S_splits, 2])
;       s[4:5] = sink_ptr        (FP32[24])
;       s[6:7] = gate_ptr        (FP32[24, 128])
;       s[8:9] = out_ptr         (FP32[24, 128])
;       s10    = S_splits        (>= 1, e.g. 4 or 16)
;     System SGPR: s11 = tgid_x (q_head 0..23)
;     Launch: vgprs=24, sgprs=32, user_sgprs=11, lds_bytes=0, needs_tgid_y=false,
;             grid=(24, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_rel_merge_splitk
.p2align 8
.type flash_attn_rel_merge_splitk,@function

flash_attn_rel_merge_splitk:
    s_cmp_lt_u32    s11, 24
    s_cbranch_scc0  .Lfam_exit
    s_lshr_b32      s24, s10, 31                ; out_is_f16 (bit 31 of s10)
    s_bfe_u32       s25, s10, (15 << 16) | 16   ; M_batch (bits [30:16]; 0 or 1 => M=1)
    s_and_b32       s10, s10, 0xFFFF            ; S_splits (bits [15:0])
    s_cmp_gt_u32    s25, 1
    s_cbranch_scc0  .Lfam_m0
    s_cmp_lt_u32    s12, s25                    ; s12 = tgid_y (auto-enabled when grid_y > 1)
    s_cbranch_scc0  .Lfam_exit
    s_mul_i32       s14, s12, 24
    s_add_u32       s11, s11, s14               ; flat_q = m * 24 + q_head
.Lfam_m0:

    ; Load dynamic sink logit sink[q_head] -> s12 (m_acc), s13 = 1.0 (l_acc)
    s_lshl_b32      s14, s11, 2                 ; q_head * 4 B
    s_load_dword    s12, s[4:5], s14
    s_mov_b32       s13, 0x3F800000             ; l_acc = 1.0f
    s_waitcnt       lgkmcnt(0)

    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B

    ; Base pointers for q_head:
    ;   partial_out += (q_head * S_splits) * 512 B
    ;   partial_ml  += (q_head * S_splits) * 8 B
    s_mul_i32       s15, s11, s10
    s_lshl_b32      s16, s15, 9
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s16, s15, 3
    s_add_u32       s2, s2, s16
    s_addc_u32      s3, s3, 0

    s_mov_b32       s18, 0x3FB8AA3B             ; log2(e)
    s_mov_b32       s19, 0                      ; sp = 0..S_splits-1
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lfam_fin

.Lfam_loop:
    s_lshl_b32      s20, s19, 3                 ; sp * 8 B
    s_load_dwordx2  s[22:23], s[2:3], s20       ; s22 = m_s, s23 = l_s
    s_waitcnt       lgkmcnt(0)

    ; Skip empty split (l_s == 0.0f)
    s_cmp_eq_u32    s23, 0
    s_cbranch_scc1  .Lfam_next

    s_lshl_b32      s21, s19, 9                 ; sp * 512 B
    v_add_nc_u32    v2, s21, v1
    global_load_dwordx4 v[16:19], v2, s[0:1]
    s_waitcnt       vmcnt(0)

    ; m_new = max(m_acc, m_s) — move s22 to VGPR first to respect constant bus limit!
    v_mov_b32       v4, s22
    v_max_f32       v5, s12, v4                 ; m_new
    v_sub_f32       v6, s12, v5                 ; m_acc - m_new
    v_mul_f32       v6, s18, v6
    v_exp_f32       v6, v6                      ; alpha
    v_sub_f32       v7, v4, v5                  ; m_s - m_new
    v_mul_f32       v7, s18, v7
    v_exp_f32       v7, v7                      ; beta

    ; l_acc = l_acc * alpha + l_s * beta
    v_mul_f32       v8, s13, v6
    v_fma_f32       v8, s23, v7, v8
    v_readfirstlane_b32 s12, v5
    v_readfirstlane_b32 s13, v8

    ; O_acc = O_acc * alpha + O_s * beta
    v_mul_f32       v12, v12, v6
    v_mul_f32       v13, v13, v6
    v_mul_f32       v14, v14, v6
    v_mul_f32       v15, v15, v6
    v_fma_f32       v12, v16, v7, v12
    v_fma_f32       v13, v17, v7, v13
    v_fma_f32       v14, v18, v7, v14
    v_fma_f32       v15, v19, v7, v15

.Lfam_next:
    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s10
    s_cbranch_scc1  .Lfam_loop

.Lfam_fin:
    ; Normalize O_acc / l_acc and apply sigmoid(gate[q_head, 0..127])
    v_rcp_f32       v4, s13
    v_mul_f32       v12, v12, v4
    v_mul_f32       v13, v13, v4
    v_mul_f32       v14, v14, v4
    v_mul_f32       v15, v15, v4

    s_lshl_b32      s14, s11, 9                 ; q_head * 512 B
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0
    global_load_dwordx4 v[16:19], v1, s[6:7]
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3
        v_mul_f32   v[16+\k], 0xBFB8AA3B, v[16+\k]
        v_exp_f32   v[16+\k], v[16+\k]
        v_add_f32   v[16+\k], 1.0, v[16+\k]
        v_rcp_f32   v[16+\k], v[16+\k]
        v_mul_f32   v[12+\k], v[12+\k], v[16+\k]
    .endr

    s_cmp_eq_u32    s24, 0
    s_cbranch_scc0  .Lfam_store_f16
    s_add_u32       s8, s8, s14
    s_addc_u32      s9, s9, 0
    global_store_dwordx4 v1, v[12:15], s[8:9]
    s_endpgm
.Lfam_store_f16:
    s_lshl_b32      s14, s11, 8                 ; q_head * 256 B (128 * 2 B)
    s_add_u32       s8, s8, s14
    s_addc_u32      s9, s9, 0
    v_cvt_f16_f32   v12, v12
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14
    v_cvt_f16_f32   v15, v15
    v_and_b32       v12, 0xFFFF, v12
    v_lshl_or_b32   v12, v13, 16, v12
    v_and_b32       v14, 0xFFFF, v14
    v_lshl_or_b32   v13, v15, 16, v14
    v_lshlrev_b32   v1, 3, v0                   ; lane * 8 B (4 FP16s)
    global_store_dwordx2 v1, v[12:13], s[8:9]

.Lfam_exit:
    s_endpgm


; ============================================================================
; 19. df2_conv2_m
;     Exact DFlash2 GroupedDynamicCausalConv (group_size = 16, kernel_size = 2):
;       g = c >> 4, G = D >> 4
;       flags == 0 (prepare):
;         w0 = (base_k ? bf16(base_k[0, c]) : 1.0) + (delta ? delta[t, 0*G + g] : 0.0)
;         w1 = (base_k ? bf16(base_k[1, c]) : 0.0) + (delta ? delta[t, 1*G + g] : 0.0)
;         out_f16[t, c] = fp16(w0 * x[t, c] + (t > 0 ? w1 * x[t-1, c] : 0.0))
;       flags == 1 (finish_add):
;         w0 = (base_k ? bf16(base_k[2, c]) : 1.0) + (delta ? delta[t, 2*G + g] : 0.0)
;         w1 = (base_k ? bf16(base_k[3, c]) : 0.0) + (delta ? delta[t, 3*G + g] : 0.0)
;         out_f32[t, c] += w0 * x[t, c] + (t > 0 ? w1 * x[t-1, c] : 0.0)
;
;     User SGPRs (11):
;       s[0:1] = x_ptr      (FP32[blk, D])
;       s[2:3] = delta_ptr  (FP32[blk, 4 * (D >> 4)], may be 0)
;       s[4:5] = base_k_ptr (BF16[4, D], may be 0)
;       s[6:7] = out_ptr    (FP16[blk, D] if flags==0; FP32[blk, D] in-place += if flags==1)
;       s8     = D          (2304, multiple of 16)
;       s9     = blk        (>= 1)
;       s10    = flags      (0 = prepare -> FP16 store; 1 = finish_add -> FP32 +=)
;     System SGPR: s11 = tgid_x (0 .. (D + 31) / 32 - 1)
;     Launch: vgprs=24, sgprs=32, user_sgprs=11, lds_bytes=0, needs_tgid_y=false,
;             grid=((D + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl df2_conv2_m
.p2align 8
.type df2_conv2_m,@function

df2_conv2_m:
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Ldfc_exit
    s_lshl_b32      s12, s11, 5
    v_add_nc_u32    v1, s12, v0                 ; channel c
    v_cmp_lt_u32    vcc_lo, v1, s8
    s_and_saveexec_b32 s13, vcc_lo
    s_cbranch_execz .Ldfc_exit

    s_lshl_b32      s16, s8, 2                  ; D * 4 B (FP32 row stride)
    s_lshl_b32      s17, s8, 1                  ; D * 2 B (FP16 / BF16 row stride)

    ; Load static base_k weights w0_base (v4) and w1_base (v5)
    v_mov_b32       v4, 1.0
    v_mov_b32       v5, 0
    s_or_b32        s14, s4, s5                 ; has_base_k?
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Ldfc_no_bk
    v_lshlrev_b32   v2, 1, v1                   ; c * 2 B
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldfc_bk_ld
    s_lshl_b32      s15, s8, 2                  ; 2 * D * 2 B = D * 4 B (rows 2 & 3)
    v_add_nc_u32    v2, s15, v2
.Ldfc_bk_ld:
    global_load_ushort v4, v2, s[4:5]
    v_add_nc_u32    v2, s17, v2
    global_load_ushort v5, v2, s[4:5]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v4, 16, v4
    v_lshlrev_b32   v5, 16, v5
.Ldfc_no_bk:

    ; Delta offsets: G = D >> 4, stride per token = 4 * G * 4 B (s19)
    s_or_b32        s15, s2, s3                 ; has_delta?
    s_lshr_b32      s18, s8, 4                  ; G = D >> 4 (144)
    s_lshl_b32      s19, s18, 4                 ; 4 * G * 4 B (delta token stride)
    s_lshl_b32      s20, s18, 2                 ; G * 4 B
    v_lshrrev_b32   v2, 4, v1                   ; g = c >> 4
    v_lshlrev_b32   v6, 2, v2                   ; dt0 byte offset = g * 4
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldfc_dt_ready
    s_lshl_b32      s21, s18, 3                 ; 2 * G * 4 B (for finish_add)
    v_add_nc_u32    v6, s21, v6
.Ldfc_dt_ready:
    v_add_nc_u32    v7, s20, v6                 ; dt1 byte offset = dt0 + G * 4

    v_mov_b32       v8, 0                       ; x_prev = 0.0f
    v_lshlrev_b32   v9, 2, v1                   ; x / out_f32 byte offset = c * 4
    v_lshlrev_b32   v10, 1, v1                  ; out_f16 byte offset = c * 2
    s_mov_b32       s21, 0                      ; t = 0..blk-1

    ; Prefetch t = 0 (x[0], optional dt0/dt1[0], optional out_f32[0]) in ONE batch!
    global_load_dword v11, v9, s[0:1]
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldfc_p0_nodt
    global_load_dword v14, v6, s[2:3]
    global_load_dword v15, v7, s[2:3]
.Ldfc_p0_nodt:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldfc_p0_noout
    global_load_dword v16, v9, s[6:7]
.Ldfc_p0_noout:
    s_waitcnt       vmcnt(0)

.Ldfc_loop:
    ; Issue prefetch for t + 1 (if s21 + 1 < s9) BEFORE t's VALU & store!
    s_add_u32       s22, s21, 1
    s_cmp_lt_u32    s22, s9
    s_cbranch_scc0  .Ldfc_no_pf
    v_add_nc_u32    v21, s16, v9
    global_load_dword v17, v21, s[0:1]          ; x[t+1, c]
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldfc_pf_nodt
    v_add_nc_u32    v6, s19, v6
    v_add_nc_u32    v7, s19, v7
    global_load_dword v18, v6, s[2:3]           ; dt0[t+1]
    global_load_dword v19, v7, s[2:3]           ; dt1[t+1]
.Ldfc_pf_nodt:
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Ldfc_no_pf
    global_load_dword v20, v21, s[6:7]          ; out_f32[t+1, c]
.Ldfc_no_pf:

    s_setprio       1
    v_mov_b32       v12, v4                     ; w0 = w0_base
    v_mov_b32       v13, v5                     ; w1 = w1_base
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Ldfc_comp
    v_add_f32       v12, v12, v14
    v_add_f32       v13, v13, v15
.Ldfc_comp:
    v_mul_f32       v14, v12, v11               ; w0 * x[t, c]
    s_cmp_gt_u32    s21, 0
    s_cbranch_scc0  .Ldfc_store
    v_fma_f32       v14, v13, v8, v14           ; + w1 * x[t-1, c]

.Ldfc_store:
    v_mov_b32       v8, v11                     ; x_prev = x[t, c]
    s_setprio       0
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc0  .Ldfc_add
    v_cvt_f16_f32   v14, v14
    global_store_short v10, v14, s[6:7]
    v_add_nc_u32    v10, s17, v10
    s_branch        .Ldfc_next
.Ldfc_add:
    v_add_f32       v16, v16, v14
    global_store_dword v9, v16, s[6:7]

.Ldfc_next:
    s_cmp_lt_u32    s22, s9
    s_cbranch_scc0  .Ldfc_exit
    v_mov_b32       v9, v21
    s_mov_b32       s21, s22
    s_waitcnt       vmcnt(0)
    v_mov_b32       v11, v17
    v_mov_b32       v14, v18
    v_mov_b32       v15, v19
    v_mov_b32       v16, v20
    s_branch        .Ldfc_loop

.Ldfc_exit:
    s_endpgm


; ============================================================================
; 20. message_gate_r64_down_m
;     Parallel multi-CU Phase 1 of Inkling2LoopMessageGate (64 WGs per token!):
;       For m = tgid_x >> 6, r = tgid_x & 63:
;         z[m, r] = inv_rms(h[m]) * (down_w[r, 0..D-1] · h[m])
;                 + inv_rms(msg[m]) * (down_w[r, D..2D-1] · msg[m])
;       100% coalesced 128 B/256 B loads, 1 single pass over D (36 iters for D=2304)!
;
;     User SGPRs (10):
;       s[0:1] = h_ptr      (FP32[M, D])
;       s[2:3] = msg_ptr    (FP32[M, D])
;       s[4:5] = down_w_ptr (BF16[64, 2*D])
;       s[6:7] = z_ptr      (FP32[M, 64])
;       s8     = D          (2304, even)
;       s9     = M          (>= 1)
;     System SGPR: s10 = tgid_x (0 .. 64*M - 1)
;     Launch: vgprs=24, sgprs=32, user_sgprs=10, lds_bytes=0, needs_tgid_y=false,
;             grid=(64 * M, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl message_gate_r64_down_m
.p2align 8
.type message_gate_r64_down_m,@function

message_gate_r64_down_m:
    s_lshr_b32      s11, s10, 6                 ; m = tgid_x >> 6
    s_and_b32       s12, s10, 63                ; r = tgid_x & 63
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lmgd_exit

    ; Token m offset: m * D * 4 B -> advance h_ptr (s[0:1]), msg_ptr (s[2:3])
    s_mul_i32       s13, s11, s8
    s_lshl_b32      s13, s13, 2
    s_add_u32       s0, s0, s13
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s13
    s_addc_u32      s3, s3, 0

    ; Row r of down_w[64, 2*D]: row stride = 2*D*2 = D*4 B; second half offset = D*2 B
    s_lshl_b32      s14, s8, 2                  ; D * 4 B
    s_lshl_b32      s15, s8, 1                  ; D * 2 B
    s_mul_i32       s16, s12, s14
    s_mul_hi_u32    s17, s12, s14
    s_add_u32       s18, s4, s16
    s_addc_u32      s19, s5, s17                ; s[18:19] = down_w[r, 0]
    s_add_u32       s20, s18, s15
    s_addc_u32      s21, s19, 0                 ; s[20:21] = down_w[r, D]

    v_mov_b32       v18, 0                      ; sum_h2
    v_mov_b32       v19, 0                      ; sum_m2
    v_mov_b32       v20, 0                      ; acc_h
    v_mov_b32       v21, 0                      ; acc_m
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 (elements)

    ; Fast software-pipelined vmcnt(2) path when D >= 128 & D % 128 == 0 (true for D=1024, 2304!)
    s_and_b32       s25, s8, 127
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc0  .Lmgd_tail_init
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Lmgd_after_loop

    v_lshlrev_b32   v3, 2, v1                   ; d * 4 B
    v_lshlrev_b32   v4, 1, v1                   ; d * 2 B
    global_load_dwordx4 v[6:9],   v3, s[0:1]    ; h[0]
    global_load_dwordx4 v[10:13], v3, s[2:3]    ; msg[0]
    global_load_dwordx2 v[14:15], v4, s[18:19]  ; w_h[0]
    global_load_dwordx2 v[16:17], v4, s[20:21]  ; w_m[0]
    s_mov_b32       s22, 0
    s_setprio       1
.Lmgd_pipe_loop:
    s_waitcnt       vmcnt(2)                    ; h & msg ready while w_h, w_m remain in flight!
    s_add_u32       s25, s22, 128
    s_cmp_lt_u32    s25, s8
    s_cbranch_scc0  .Lmgd_pipe_last
    v_add_nc_u32    v3, 512, v3
    v_add_nc_u32    v4, 256, v4
    global_load_dwordx4 v[24:27], v3, s[0:1]    ; prefetch next h
    global_load_dwordx4 v[28:31], v3, s[2:3]    ; prefetch next msg

    v_fma_f32       v18, v6,  v6,  v18
    v_fma_f32       v18, v7,  v7,  v18
    v_fma_f32       v18, v8,  v8,  v18
    v_fma_f32       v18, v9,  v9,  v18
    v_fma_f32       v19, v10, v10, v19
    v_fma_f32       v19, v11, v11, v19
    v_fma_f32       v19, v12, v12, v19
    v_fma_f32       v19, v13, v13, v19

    s_waitcnt       vmcnt(2)                    ; w_h, w_m ready while next h, msg remain in flight!
    v_lshlrev_b32   v22, 16, v14
    v_and_b32       v23, 0xFFFF0000, v14
    v_fma_f32       v20, v22, v6, v20
    v_fma_f32       v20, v23, v7, v20
    v_lshlrev_b32   v22, 16, v15
    v_and_b32       v23, 0xFFFF0000, v15
    v_fma_f32       v20, v22, v8, v20
    v_fma_f32       v20, v23, v9, v20

    v_lshlrev_b32   v22, 16, v16
    v_and_b32       v23, 0xFFFF0000, v16
    v_fma_f32       v21, v22, v10, v21
    v_fma_f32       v21, v23, v11, v21
    v_lshlrev_b32   v22, 16, v17
    v_and_b32       v23, 0xFFFF0000, v17
    v_fma_f32       v21, v22, v12, v21
    v_fma_f32       v21, v23, v13, v21

    global_load_dwordx2 v[14:15], v4, s[18:19]  ; prefetch next w_h
    global_load_dwordx2 v[16:17], v4, s[20:21]  ; prefetch next w_m
    s_waitcnt       vmcnt(2)                    ; drain v[24:31] while next w_h, w_m stay in flight!
    v_mov_b32       v6,  v24
    v_mov_b32       v7,  v25
    v_mov_b32       v8,  v26
    v_mov_b32       v9,  v27
    v_mov_b32       v10, v28
    v_mov_b32       v11, v29
    v_mov_b32       v12, v30
    v_mov_b32       v13, v31
    s_mov_b32       s22, s25
    s_branch        .Lmgd_pipe_loop

.Lmgd_pipe_last:
    v_fma_f32       v18, v6,  v6,  v18
    v_fma_f32       v18, v7,  v7,  v18
    v_fma_f32       v18, v8,  v8,  v18
    v_fma_f32       v18, v9,  v9,  v18
    v_fma_f32       v19, v10, v10, v19
    v_fma_f32       v19, v11, v11, v19
    v_fma_f32       v19, v12, v12, v19
    v_fma_f32       v19, v13, v13, v19
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v22, 16, v14
    v_and_b32       v23, 0xFFFF0000, v14
    v_fma_f32       v20, v22, v6, v20
    v_fma_f32       v20, v23, v7, v20
    v_lshlrev_b32   v22, 16, v15
    v_and_b32       v23, 0xFFFF0000, v15
    v_fma_f32       v20, v22, v8, v20
    v_fma_f32       v20, v23, v9, v20
    v_lshlrev_b32   v22, 16, v16
    v_and_b32       v23, 0xFFFF0000, v16
    v_fma_f32       v21, v22, v10, v21
    v_fma_f32       v21, v23, v11, v21
    v_lshlrev_b32   v22, 16, v17
    v_and_b32       v23, 0xFFFF0000, v17
    v_fma_f32       v21, v22, v12, v21
    v_fma_f32       v21, v23, v13, v21
    s_setprio       0
    s_branch        .Lmgd_after_loop

.Lmgd_tail_init:
    s_setprio       1
    s_mov_b32       s22, 0
.Lmgd_loop:
    v_add_nc_u32    v2, s22, v1
    v_cmp_lt_u32    vcc_lo, v2, s8
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Lmgd_next
    v_lshlrev_b32   v3, 2, v2
    v_lshlrev_b32   v4, 1, v2
    global_load_dwordx4 v[6:9],   v3, s[0:1]
    global_load_dwordx4 v[10:13], v3, s[2:3]
    global_load_dwordx2 v[14:15], v4, s[18:19]
    global_load_dwordx2 v[16:17], v4, s[20:21]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v18, v6,  v6,  v18
    v_fma_f32       v18, v7,  v7,  v18
    v_fma_f32       v18, v8,  v8,  v18
    v_fma_f32       v18, v9,  v9,  v18
    v_fma_f32       v19, v10, v10, v19
    v_fma_f32       v19, v11, v11, v19
    v_fma_f32       v19, v12, v12, v19
    v_fma_f32       v19, v13, v13, v19
    v_lshlrev_b32   v22, 16, v14
    v_and_b32       v23, 0xFFFF0000, v14
    v_fma_f32       v20, v22, v6, v20
    v_fma_f32       v20, v23, v7, v20
    v_lshlrev_b32   v22, 16, v15
    v_and_b32       v23, 0xFFFF0000, v15
    v_fma_f32       v20, v22, v8, v20
    v_fma_f32       v20, v23, v9, v20
    v_lshlrev_b32   v22, 16, v16
    v_and_b32       v23, 0xFFFF0000, v16
    v_fma_f32       v21, v22, v10, v21
    v_fma_f32       v21, v23, v11, v21
    v_lshlrev_b32   v22, 16, v17
    v_and_b32       v23, 0xFFFF0000, v17
    v_fma_f32       v21, v22, v12, v21
    v_fma_f32       v21, v23, v13, v21
.Lmgd_next:
    s_or_b32        exec_lo, exec_lo, s23
    s_add_u32       s22, s22, 128
    s_cmp_lt_u32    s22, s8
    s_cbranch_scc1  .Lmgd_loop
    s_setprio       0
.Lmgd_after_loop:

    AUX_WAVE32_SUM  v18, v22
    AUX_WAVE32_SUM  v19, v22
    AUX_WAVE32_SUM  v20, v22
    AUX_WAVE32_SUM  v21, v22

    v_cvt_f32_u32   v22, s8
    v_rcp_f32       v22, v22                    ; 1.0 / D
    v_mul_f32       v18, v18, v22
    v_add_f32       v18, 0x358637BD, v18        ; + 1e-6
    v_rsq_f32       v18, v18                    ; inv_rms_h
    v_mul_f32       v19, v19, v22
    v_add_f32       v19, 0x358637BD, v19        ; + 1e-6
    v_rsq_f32       v19, v19                    ; inv_rms_m

    v_mul_f32       v20, v20, v18
    v_fma_f32       v20, v21, v19, v20          ; z[m, r]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Lmgd_exit
    s_lshl_b32      s24, s10, 2                 ; (m * 64 + r) * 4 B = tgid_x * 4 B!
    v_mov_b32       v3, s24
    global_store_dword v3, v20, s[6:7]

.Lmgd_exit:
    s_endpgm


; ============================================================================
; 21. message_gate_r64_up_m
;     Parallel multi-CU Phase 2 of Inkling2LoopMessageGate ((D/4) WGs per token!):
;       Each Wave32 computes 4 consecutive output dims d = d_base .. d_base+3
;       with ZERO loops and 100% coalesced 128 B cacheline loads:
;         fg[k] = tanh(forget_w[d_base+k, 0..63] · z[m, 0..63])
;         mg[k] = tanh(gain_w[d_base+k,   0..63] · z[m, 0..63])
;         out[m, d_base+k] = (1.0 - fg[k]) * h[m, d_base+k] + mg[k] * msg[m, d_base+k]
;
;     User SGPRs (14):
;       s[0:1]   = h_ptr        (FP32[M, D])
;       s[2:3]   = msg_ptr      (FP32[M, D])
;       s[4:5]   = z_ptr        (FP32[M, 64])
;       s[6:7]   = forget_w_ptr (BF16[D, 64])
;       s[8:9]   = gain_w_ptr   (BF16[D, 64])
;       s[10:11] = out_ptr      (FP32[M, D], may alias h_ptr)
;       s12      = D            (2304, multiple of 4)
;       s13      = M            (>= 1)
;     System SGPR: s14 = tgid_x (0 .. (D/4)*M - 1)
;     Launch: vgprs=32, sgprs=32, user_sgprs=14, lds_bytes=0, needs_tgid_y=false,
;             grid=((D / 4) * M, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl message_gate_r64_up_m
.p2align 8
.type message_gate_r64_up_m,@function

message_gate_r64_up_m:
    s_lshr_b32      s15, s12, 2                 ; n_q = D / 4 (576)
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lmgu_exit
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lmgu_exit

    ; Decompose tgid_x (s14) -> m = tgid_x / n_q (s16), q = tgid_x % n_q (s17)
    s_cmp_eq_u32    s13, 1
    s_cbranch_scc0  .Lmgu_div
    s_mov_b32       s16, 0
    s_mov_b32       s17, s14
    s_branch        .Lmgu_decomposed
.Lmgu_div:
    AUX_DIV_U32     s16, s14, s15, s18, v1, v2, mgu_div
    s_mul_i32       s18, s16, s15
    s_sub_u32       s17, s14, s18
.Lmgu_decomposed:
    s_cmp_lt_u32    s16, s13
    s_cbranch_scc0  .Lmgu_exit
    s_cmp_lt_u32    s17, s15
    s_cbranch_scc0  .Lmgu_exit

    s_lshl_b32      s18, s17, 2                 ; d_base = q * 4

    ; Advance z_ptr by m * 256 B
    s_lshl_b32      s19, s16, 8
    s_add_u32       s4, s4, s19
    s_addc_u32      s5, s5, 0

    ; Advance forget_w & gain_w by d_base * 128 B (= q * 512 B)
    s_lshl_b32      s20, s17, 9
    s_add_u32       s6, s6, s20
    s_addc_u32      s7, s7, 0
    s_add_u32       s8, s8, s20
    s_addc_u32      s9, s9, 0

    ; Load z[m, lane*2 .. lane*2+1] (256 B L2 hit) + 4 rows of forget_w & gain_w (128 B each, coalesced!)
    v_lshlrev_b32   v1, 3, v0                   ; lane * 8 B (2 FP32s)
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B (2 BF16s)
    global_load_dwordx2 v[4:5], v1, s[4:5]      ; z[r0], z[r1]
    global_load_dword   v6,  v2, s[6:7] offset:0
    global_load_dword   v7,  v2, s[6:7] offset:128
    global_load_dword   v8,  v2, s[6:7] offset:256
    global_load_dword   v9,  v2, s[6:7] offset:384
    global_load_dword   v10, v2, s[8:9] offset:0
    global_load_dword   v11, v2, s[8:9] offset:128
    global_load_dword   v12, v2, s[8:9] offset:256
    global_load_dword   v13, v2, s[8:9] offset:384
    s_waitcnt       vmcnt(0)

    ; 4x forget dot products -> v[16:19], 4x gain dot products -> v[20:23]
    .irp k, 0,1,2,3
        v_lshlrev_b32 v24, 16, v[6+\k]
        v_and_b32     v25, 0xFFFF0000, v[6+\k]
        v_mul_f32     v[16+\k], v24, v4
        v_fma_f32     v[16+\k], v25, v5, v[16+\k]

        v_lshlrev_b32 v24, 16, v[10+\k]
        v_and_b32     v25, 0xFFFF0000, v[10+\k]
        v_mul_f32     v[20+\k], v24, v4
        v_fma_f32     v[20+\k], v25, v5, v[20+\k]
    .endr

    ; Prefetch h[d_base + (lane&3)] & msg[d_base + (lane&3)] BEFORE 72-insn reduction + tanh!
    s_mul_i32       s22, s16, s12
    s_add_u32       s22, s22, s18               ; m * D + d_base
    s_lshl_b32      s22, s22, 2                 ; byte offset
    v_and_b32       v3, 3, v0
    v_lshlrev_b32   v3, 2, v3
    v_add_nc_u32    v3, s22, v3
    global_load_dword v6, v3, s[0:1]            ; h[d_base + (lane&3)]
    global_load_dword v7, v3, s[2:3]            ; msg[d_base + (lane&3)]

    s_setprio       1
    .irp r, 16,17,18,19,20,21,22,23
        AUX_WAVE32_SUM v\r, v24
    .endr

    ; Parallel 8-lane tanh (lanes 0..3 = fg[0..3], lanes 4..7 = mg[0..3]) + zero-LDS DPP row_xmask:4!
    v_mov_b32       v24, v16
    v_cmp_eq_u32    vcc_lo, 1, v0
    v_cndmask_b32   v24, v24, v17, vcc_lo
    v_cmp_eq_u32    vcc_lo, 2, v0
    v_cndmask_b32   v24, v24, v18, vcc_lo
    v_cmp_eq_u32    vcc_lo, 3, v0
    v_cndmask_b32   v24, v24, v19, vcc_lo
    v_cmp_eq_u32    vcc_lo, 4, v0
    v_cndmask_b32   v24, v24, v20, vcc_lo
    v_cmp_eq_u32    vcc_lo, 5, v0
    v_cndmask_b32   v24, v24, v21, vcc_lo
    v_cmp_eq_u32    vcc_lo, 6, v0
    v_cndmask_b32   v24, v24, v22, vcc_lo
    v_cmp_eq_u32    vcc_lo, 7, v0
    v_cndmask_b32   v24, v24, v23, vcc_lo

    AUX_TANH_F32    v24, v24, v25, v26
    v_mov_b32_dpp   v25, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
    s_setprio       0

    s_waitcnt       vmcnt(0)
    v_cmp_gt_u32    vcc_lo, 4, v0
    s_and_saveexec_b32 s21, vcc_lo
    s_cbranch_execz .Lmgu_exit
    v_sub_f32       v24, 1.0, v24
    v_mul_f32       v24, v24, v6
    v_fma_f32       v24, v25, v7, v24
    global_store_dword v3, v24, s[10:11]

.Lmgu_exit:
    s_endpgm


; ============================================================================
; 22. attn_res_mix_scores_m
;     Parallel multi-CU Phase 1 of Inkling2LoopBlockAttentionResidual / MsgAttnRes:
;       Each Wave32 handles one (m, b) state (b in 0..B) in ONE vectorized
;       dwordx4 pass over D (18 iters for D=2304!), writing:
;         scores_ptr[m, b, 0..4] = (inv_rms[m, b], score_q0, score_q1, score_q2, score_q3)
;       Stride: 32 bytes per (m, b), 512 bytes per token m (FP32[M, 16, 8]).
;
;     User SGPRs (12):
;       s[0:1] = blocks_ptr  (FP32[B, M, D], may be 0 when B == 0)
;       s[2:3] = partial_ptr (FP32[M, D])
;       s[4:5] = queries_ptr (FP32[Q, D])
;       s[6:7] = scores_ptr  (FP32[M, 16, 8], 512 B per token)
;       s8     = B           (0..8)
;       s9     = Q           (1..4)
;       s10    = D           (2304, multiple of 4)
;       s11    = M           (>= 1)
;     System SGPR: s12 = tgid_x (0 .. (B + 1) * M - 1)
;     Launch: vgprs=24, sgprs=32, user_sgprs=12, lds_bytes=0, needs_tgid_y=false,
;             grid=((B + 1) * M, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl attn_res_mix_scores_m
.p2align 8
.type attn_res_mix_scores_m,@function

attn_res_mix_scores_m:
    s_add_u32       s13, s8, 1                  ; N_s = B + 1
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Larms_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Larms_exit

    ; Decompose tgid_x (s12) -> m = tgid_x / N_s (s14), b = tgid_x % N_s (s15)
    s_cmp_eq_u32    s11, 1
    s_cbranch_scc0  .Larms_div
    s_mov_b32       s14, 0
    s_mov_b32       s15, s12
    s_branch        .Larms_dec
.Larms_div:
    AUX_DIV_U32     s14, s12, s13, s16, v1, v2, arms_div
    s_mul_i32       s16, s14, s13
    s_sub_u32       s15, s12, s16
.Larms_dec:
    s_cmp_lt_u32    s14, s11
    s_cbranch_scc0  .Larms_exit
    s_cmp_lt_u32    s15, s13
    s_cbranch_scc0  .Larms_exit

    ; Compute state_ptr (s[18:19]) for (b, m)
    s_mul_i32       s16, s14, s10
    s_lshl_b32      s16, s16, 2                 ; m * D * 4 B
    s_cmp_lt_u32    s15, s8
    s_cbranch_scc0  .Larms_part
    s_mul_i32       s17, s11, s10
    s_lshl_b32      s17, s17, 2                 ; M * D * 4 B
    s_mul_i32       s20, s15, s17
    s_add_u32       s20, s20, s16
    s_add_u32       s18, s0, s20
    s_addc_u32      s19, s1, 0
    s_branch        .Larms_ptr_ok
.Larms_part:
    s_add_u32       s18, s2, s16
    s_addc_u32      s19, s3, 0
.Larms_ptr_ok:

    s_lshl_b32      s21, s10, 2                 ; D * 4 B (query row stride)
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 (elements)
    v_mov_b32       v12, 0                      ; sum_sq
    v_mov_b32       v13, 0                      ; dot q=0
    v_mov_b32       v14, 0                      ; dot q=1
    v_mov_b32       v15, 0                      ; dot q=2
    v_mov_b32       v16, 0                      ; dot q=3

    s_mov_b32       s22, 0                      ; d_base = 0, 128, 256, ...
.Larms_loop:
    v_add_nc_u32    v2, s22, v1                 ; d = d_base + lane*4
    v_cmp_lt_u32    vcc_lo, v2, s10
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Larms_next

    v_lshlrev_b32   v3, 2, v2                   ; d * 4 B
    ; Overlap state and query[0] loads in ONE vmcnt wait!
    global_load_dwordx4 v[4:7],  v3, s[18:19]   ; state[b, m, d..d+3]
    global_load_dwordx4 v[8:11], v3, s[4:5]     ; query[0, d..d+3]
    s_waitcnt       vmcnt(0)

    v_fma_f32       v12, v4, v4, v12
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    v_fma_f32       v13, v4, v8,  v13
    v_fma_f32       v13, v5, v9,  v13
    v_fma_f32       v13, v6, v10, v13
    v_fma_f32       v13, v7, v11, v13

    ; Optional queries 1..Q-1
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larms_next
    s_mov_b32       s24, s4
    s_mov_b32       s25, s5
    .irp q, 1,2,3
        .if \q > 1
            s_cmp_gt_u32 s9, \q
            s_cbranch_scc0 .Larms_next
        .endif
        s_add_u32       s24, s24, s21
        s_addc_u32      s25, s25, 0
        global_load_dwordx4 v[8:11], v3, s[24:25]
        s_waitcnt       vmcnt(0)
        v_fma_f32       v[13+\q], v4, v8,  v[13+\q]
        v_fma_f32       v[13+\q], v5, v9,  v[13+\q]
        v_fma_f32       v[13+\q], v6, v10, v[13+\q]
        v_fma_f32       v[13+\q], v7, v11, v[13+\q]
    .endr

.Larms_next:
    s_or_b32        exec_lo, exec_lo, s23
    s_add_u32       s22, s22, 128
    s_cmp_lt_u32    s22, s10
    s_cbranch_scc1  .Larms_loop

    ; Wave32 reduce sum_sq and dot[0..3]
    AUX_WAVE32_SUM  v12, v17
    AUX_WAVE32_SUM  v13, v17
    AUX_WAVE32_SUM  v14, v17
    AUX_WAVE32_SUM  v15, v17
    AUX_WAVE32_SUM  v16, v17

    v_cvt_f32_u32   v17, s10
    v_rcp_f32       v18, v17                    ; 1.0 / D
    v_rsq_f32       v17, v17                    ; 1.0 / sqrt(D)
    v_mul_f32       v12, v12, v18
    v_add_f32       v12, 0x358637BD, v12        ; + 1e-6
    v_rsq_f32       v12, v12                    ; inv_rms[m, b]
    v_mul_f32       v17, v12, v17               ; inv_rms / sqrt(D)
    v_mul_f32       v13, v13, v17               ; score_q0
    v_mul_f32       v14, v14, v17               ; score_q1
    v_mul_f32       v15, v15, v17               ; score_q2
    v_mul_f32       v16, v16, v17               ; score_q3

    ; Lane 0 writes [inv_rms, score_q0, score_q1, score_q2, score_q3] at (m*16 + b)*32
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s23, vcc_lo
    s_cbranch_execz .Larms_exit
    s_lshl_b32      s26, s14, 9                 ; m * 512 B
    s_lshl_b32      s27, s15, 5                 ; b * 32 B
    s_add_u32       s26, s26, s27
    v_mov_b32       v3, s26
    global_store_dwordx4 v3, v[12:15], s[6:7]
    global_store_dword   v3, v16,      s[6:7] offset:16

.Larms_exit:
    s_endpgm


; ============================================================================
; 23. attn_res_mix_apply_m
;     Parallel multi-CU Phase 2 of Inkling2LoopBlockAttentionResidual / MsgAttnRes:
;       Each Wave32 handles 128 consecutive dims (blk128 = 0..17 for D=2304)
;       with ZERO loop over D:
;         1. Computes softmax weights w[q, b] * inv_rms[b] -> LDS[q*64 + b*4]
;         2. Loads each state[b, m, d..d+3] ONCE (dwordx4), accumulates all Q
;            outputs in v[12:27], stores out[q, m, d..d+3] (dwordx4)!
;
;     User SGPRs (12):
;       s[0:1] = blocks_ptr  (FP32[B, M, D], may be 0 when B == 0)
;       s[2:3] = partial_ptr (FP32[M, D])
;       s[4:5] = scores_ptr  (FP32[M, 16, 8] from attn_res_mix_scores_m)
;       s[6:7] = out_ptr     (FP32[Q, M, D])
;       s8     = B           (0..8)
;       s9     = Q           (1..4)
;       s10    = D           (2304, multiple of 4)
;       s11    = M           (>= 1)
;     System SGPR: s12 = tgid_x (0 .. ((D + 127) / 128) * M - 1)
;     Launch: vgprs=32, sgprs=32, user_sgprs=12, lds_bytes=256, needs_tgid_y=false,
;             grid=(((D + 127) / 128) * M, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl attn_res_mix_apply_m
.p2align 8
.type attn_res_mix_apply_m,@function

attn_res_mix_apply_m:
    s_add_u32       s13, s10, 127
    s_lshr_b32      s13, s13, 7                 ; n_blk = (D + 127) / 128 (18)
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Larma_exit
    s_cmp_eq_u32    s11, 0
    s_cbranch_scc1  .Larma_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Larma_exit

    ; Decompose tgid_x (s12) -> m (s14), blk128 (s15)
    s_cmp_eq_u32    s11, 1
    s_cbranch_scc0  .Larma_div
    s_mov_b32       s14, 0
    s_mov_b32       s15, s12
    s_branch        .Larma_dec
.Larma_div:
    AUX_DIV_U32     s14, s12, s13, s16, v1, v2, arma_div
    s_mul_i32       s16, s14, s13
    s_sub_u32       s15, s12, s16
.Larma_dec:
    s_cmp_lt_u32    s14, s11
    s_cbranch_scc0  .Larma_exit
    s_cmp_lt_u32    s15, s13
    s_cbranch_scc0  .Larma_exit

    ; Step 1: Softmax over b = 0..B (N_s = B + 1) -> LDS[q * 64 + b * 4] = w[q, b] * inv_rms[b]
    s_add_u32       s16, s8, 1                  ; N_s = B + 1
    s_lshl_b32      s17, s14, 9                 ; m * 512 B
    s_add_u32       s4, s4, s17
    s_addc_u32      s5, s5, 0

    v_lshlrev_b32   v1, 5, v0                   ; b * 32 B (lane b)
    v_mov_b32       v4, 0                       ; inv_rms[b]
    v_cmp_lt_u32    vcc_lo, v0, s16
    s_and_saveexec_b32 s18, vcc_lo
    global_load_dword v4, v1, s[4:5]            ; inv_rms[b]
    s_waitcnt       vmcnt(0)
    s_or_b32        exec_lo, exec_lo, s18

    s_mov_b32       s19, 0                      ; q = 0..Q-1
.Larma_sm_q:
    v_mov_b32       v5, 0xFF800000              ; -inf for lanes >= N_s
    v_cmp_lt_u32    vcc_lo, v0, s16
    s_and_saveexec_b32 s18, vcc_lo
    s_add_u32       s20, s19, 1
    s_lshl_b32      s20, s20, 2                 ; (1 + q) * 4 B
    v_add_nc_u32    v2, s20, v1
    global_load_dword v5, v2, s[4:5]
    s_waitcnt       vmcnt(0)
    s_or_b32        exec_lo, exec_lo, s18

    ; Wave32 max of v5 -> v6 (zero-DS DPP16!)
    v_mov_b32       v6, v5
    .irp xm, 1, 2, 4, 8
        v_max_f32_dpp  v6, v6, v6 row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 v7, v6, 0, 0
    v_max_f32       v6, v6, v7

    v_sub_f32       v5, v5, v6
    v_mul_f32       v5, 0x3FB8AA3B, v5
    v_exp_f32       v5, v5
    v_mov_b32       v7, v5
    AUX_WAVE32_SUM  v7, v8
    v_rcp_f32       v7, v7
    v_mul_f32       v5, v5, v7
    v_mul_f32       v5, v5, v4                  ; w[q, b] * inv_rms[b]

    v_cmp_lt_u32    vcc_lo, v0, s16
    s_and_saveexec_b32 s18, vcc_lo
    s_lshl_b32      s20, s19, 6                 ; q * 64 B
    v_lshlrev_b32   v2, 2, v0
    v_add_nc_u32    v2, s20, v2
    ds_write_b32    v2, v5
    s_or_b32        exec_lo, exec_lo, s18
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s9
    s_cbranch_scc1  .Larma_sm_q

    ; Step 2: Weighted sum over b = 0..B for d = blk128*128 + lane*4 .. +3 (ZERO loop over D!)
    s_lshl_b32      s20, s15, 7                 ; blk128 * 128
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4
    v_add_nc_u32    v1, s20, v1                 ; d
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s18, vcc_lo
    s_cbranch_execz .Larma_exit
    v_lshlrev_b32   v2, 2, v1                   ; d * 4 B

    .irp a, 12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27
        v_mov_b32   v\a, 0
    .endr

    s_mul_i32       s21, s14, s10
    s_lshl_b32      s21, s21, 2                 ; m * D * 4 B
    s_mul_i32       s22, s11, s10
    s_lshl_b32      s22, s22, 2                 ; M * D * 4 B

    s_mov_b32       s19, 0                      ; b = 0..B
.Larma_b_loop:
    s_cmp_lt_u32    s19, s8
    s_cbranch_scc0  .Larma_b_part
    s_mul_i32       s23, s19, s22
    s_add_u32       s23, s23, s21
    s_add_u32       s24, s0, s23
    s_addc_u32      s25, s1, 0
    s_branch        .Larma_b_ld
.Larma_b_part:
    s_add_u32       s24, s2, s21
    s_addc_u32      s25, s3, 0
.Larma_b_ld:
    global_load_dwordx4 v[4:7], v2, s[24:25]
    s_lshl_b32      s26, s19, 2                 ; b * 4 B
    v_mov_b32       v3, s26
    ds_read_b32     v8,  v3 offset:0
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larma_b_q1
    ds_read_b32     v9,  v3 offset:64
    ds_read_b32     v10, v3 offset:128
    ds_read_b32     v11, v3 offset:192
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[4+\k], v[12+\k]
        v_fma_f32 v[16+\k], v9,  v[4+\k], v[16+\k]
        v_fma_f32 v[20+\k], v10, v[4+\k], v[20+\k]
        v_fma_f32 v[24+\k], v11, v[4+\k], v[24+\k]
    .endr
    s_branch        .Larma_b_next
.Larma_b_q1:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[4+\k], v[12+\k]
    .endr
.Larma_b_next:

    s_add_u32       s19, s19, 1
    s_cmp_lt_u32    s19, s16
    s_cbranch_scc1  .Larma_b_loop

    ; Store out[q, m, d..d+3] for q = 0..Q-1
    s_add_u32       s24, s6, s21
    s_addc_u32      s25, s7, 0
    global_store_dwordx4 v2, v[12:15], s[24:25]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larma_exit
    s_add_u32       s24, s24, s22
    s_addc_u32      s25, s25, 0
    global_store_dwordx4 v2, v[16:19], s[24:25]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larma_exit
    s_add_u32       s24, s24, s22
    s_addc_u32      s25, s25, 0
    global_store_dwordx4 v2, v[20:23], s[24:25]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larma_exit
    s_add_u32       s24, s24, s22
    s_addc_u32      s25, s25, 0
    global_store_dwordx4 v2, v[24:27], s[24:25]

.Larma_exit:
    s_endpgm


; ============================================================================
; 24. attn_res_mix_1wg_m
;     Single-WG 4-Wave (128-thread) Fused Block/Msg AttnRes:
;       Computes inv_rms + scores, softmax, AND weighted mix in ONE dispatch!
;       Eliminates inter-dispatch barrier between scores & apply (~190 barriers/tok).
;
;     User SGPRs (12) — identical ABI to attn_res_mix_m:
;       s[0:1] = blocks_ptr  (FP32[B, M, D], may be 0 when B == 0)
;       s[2:3] = partial_ptr (FP32[M, D])
;       s[4:5] = queries_ptr (FP32[Q, D])
;       s[6:7] = out_ptr     (FP32[Q, M, D])
;       s8     = B           (0..8)
;       s9     = Q           (1..4)
;       s10    = D           (2304, multiple of 4)
;       s11    = M           (>= 1)
;     System SGPR: s12 = tgid_x (token m, 0..M-1)
;     Launch: vgprs=32, sgprs=48, user_sgprs=12, lds_bytes=1024, needs_tgid_y=false,
;             grid=(M, 1, 1), block=(128, 1, 1)
; ============================================================================
.globl attn_res_mix_1wg_m
.p2align 8
.type attn_res_mix_1wg_m,@function

attn_res_mix_1wg_m:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Lar1_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lar1_exit

    v_and_b32       v1, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s13, v2                 ; wave (0..3)

    s_mul_i32       s14, s12, s10
    s_lshl_b32      s14, s14, 2                 ; m * D * 4 B
    s_mul_i32       s15, s11, s10
    s_lshl_b32      s15, s15, 2                 ; M * D * 4 B
    s_lshl_b32      s16, s10, 2                 ; D * 4 B (query stride)
    s_add_u32       s17, s8, 1                  ; N_s = B + 1

    v_cvt_f32_u32   v2, s10
    v_rsq_f32       v3, v2
    v_readfirstlane_b32 s18, v3                 ; 1 / sqrt(D)
    v_rcp_f32       v3, v2
    v_readfirstlane_b32 s19, v3                 ; 1 / D

    ; Per-lane element offset within 512-float chunk: wave*128 + lane*4
    s_lshl_b32      s20, s13, 7
    v_lshlrev_b32   v2, 2, v1
    v_add_nc_u32    v2, s20, v2                 ; v2 = wave*128 + lane*4

    ; Pass 1: For each state b = 0..B, 4 waves cooperatively compute inv_rms[b] and score[0..Q-1, b]
    s_mov_b32       s21, 0                      ; b = 0..B
.Lar1_b_loop:
    s_cmp_lt_u32    s21, s8
    s_cbranch_scc0  .Lar1_use_part
    s_mul_i32       s24, s21, s15
    s_add_u32       s24, s24, s14
    s_add_u32       s22, s0, s24
    s_addc_u32      s23, s1, 0
    s_branch        .Lar1_ptr_ok
.Lar1_use_part:
    s_add_u32       s22, s2, s14
    s_addc_u32      s23, s3, 0
.Lar1_ptr_ok:

    v_mov_b32       v12, 0                      ; sum_sq
    v_mov_b32       v13, 0                      ; dot q0
    v_mov_b32       v14, 0                      ; dot q1
    v_mov_b32       v15, 0                      ; dot q2
    v_mov_b32       v16, 0                      ; dot q3

    s_mov_b32       s25, 0                      ; d_base = 0, 512, 1024, ...
.Lar1_d1:
    v_add_nc_u32    v3, s25, v2
    v_cmp_lt_u32    vcc_lo, v3, s10
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lar1_d1_next

    v_lshlrev_b32   v3, 2, v3                   ; d * 4 B
    global_load_dwordx4 v[4:7],  v3, s[22:23]   ; state[b, m, d..d+3]
    global_load_dwordx4 v[8:11], v3, s[4:5]     ; query[0, d..d+3]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc1  .Lar1_d1_mq
    s_waitcnt       vmcnt(0)
    v_fma_f32       v12, v4, v4, v12
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    v_fma_f32       v13, v4, v8,  v13
    v_fma_f32       v13, v5, v9,  v13
    v_fma_f32       v13, v6, v10, v13
    v_fma_f32       v13, v7, v11, v13
    s_branch        .Lar1_d1_next

.Lar1_d1_mq:
    s_add_u32       s28, s4, s16
    s_addc_u32      s29, s5, 0
    global_load_dwordx4 v[28:31], v3, s[28:29]  ; prefetch query[1]
    s_waitcnt       vmcnt(1)                    ; state & query[0] ready while query[1] flies!
    v_fma_f32       v12, v4, v4, v12
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    v_fma_f32       v13, v4, v8,  v13
    v_fma_f32       v13, v5, v9,  v13
    v_fma_f32       v13, v6, v10, v13
    v_fma_f32       v13, v7, v11, v13

    s_cmp_gt_u32    s9, 2
    s_cbranch_scc1  .Lar1_d1_pf2
    s_waitcnt       vmcnt(0)
    v_fma_f32       v14, v4, v28, v14
    v_fma_f32       v14, v5, v29, v14
    v_fma_f32       v14, v6, v30, v14
    v_fma_f32       v14, v7, v31, v14
    s_branch        .Lar1_d1_next

.Lar1_d1_pf2:
    s_add_u32       s28, s28, s16
    s_addc_u32      s29, s29, 0
    global_load_dwordx4 v[8:11], v3, s[28:29]   ; prefetch query[2]
    s_waitcnt       vmcnt(1)                    ; query[1] ready while query[2] flies!
    v_fma_f32       v14, v4, v28, v14
    v_fma_f32       v14, v5, v29, v14
    v_fma_f32       v14, v6, v30, v14
    v_fma_f32       v14, v7, v31, v14

    s_cmp_gt_u32    s9, 3
    s_cbranch_scc1  .Lar1_d1_pf3
    s_waitcnt       vmcnt(0)
    v_fma_f32       v15, v4, v8,  v15
    v_fma_f32       v15, v5, v9,  v15
    v_fma_f32       v15, v6, v10, v15
    v_fma_f32       v15, v7, v11, v15
    s_branch        .Lar1_d1_next

.Lar1_d1_pf3:
    s_add_u32       s28, s28, s16
    s_addc_u32      s29, s29, 0
    global_load_dwordx4 v[28:31], v3, s[28:29]  ; prefetch query[3]
    s_waitcnt       vmcnt(1)                    ; query[2] ready while query[3] flies!
    v_fma_f32       v15, v4, v8,  v15
    v_fma_f32       v15, v5, v9,  v15
    v_fma_f32       v15, v6, v10, v15
    v_fma_f32       v15, v7, v11, v15
    s_waitcnt       vmcnt(0)
    v_fma_f32       v16, v4, v28, v16
    v_fma_f32       v16, v5, v29, v16
    v_fma_f32       v16, v6, v30, v16
    v_fma_f32       v16, v7, v31, v16

.Lar1_d1_next:
    s_or_b32        exec_lo, exec_lo, s26
    s_add_u32       s25, s25, 512
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Lar1_d1

    AUX_WAVE32_SUM  v12, v17
    AUX_WAVE32_SUM  v13, v17
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lar1_w_st
    AUX_WAVE32_SUM  v14, v17
    AUX_WAVE32_SUM  v15, v17
    AUX_WAVE32_SUM  v16, v17
.Lar1_w_st:
    ; Lane 0 of each wave writes 5 partials -> LDS[512 + wave*32]
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s26, vcc_lo
    s_lshl_b32      s27, s13, 5                 ; wave * 32 B
    v_mov_b32       v3, s27
    ds_write_b128   v3, v[12:15] offset:512
    ds_write_b32    v3, v16      offset:528
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Wave 0 lane 0 reduces 4 waves -> LDS[b*4]=inv_rms[b], LDS[64 + q*64 + b*4]=score[q,b]
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc0  .Lar1_b_sync
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s26, vcc_lo
    v_mov_b32       v3, 0
    ds_read_b128    v[4:7],   v3 offset:512     ; wave 0: sum_sq, d0, d1, d2
    ds_read_b32     v8,       v3 offset:528     ; wave 0: d3
    ds_read_b128    v[12:15], v3 offset:544     ; wave 1
    ds_read_b32     v16,      v3 offset:560
    ds_read_b128    v[17:20], v3 offset:576     ; wave 2
    ds_read_b32     v21,      v3 offset:592
    ds_read_b128    v[22:25], v3 offset:608     ; wave 3
    ds_read_b32     v26,      v3 offset:624
    s_waitcnt       lgkmcnt(0)

    v_add_f32       v4, v4, v12
    v_add_f32       v5, v5, v13
    v_add_f32       v6, v6, v14
    v_add_f32       v7, v7, v15
    v_add_f32       v8, v8, v16
    v_add_f32       v17, v17, v22
    v_add_f32       v18, v18, v23
    v_add_f32       v19, v19, v24
    v_add_f32       v20, v20, v25
    v_add_f32       v21, v21, v26
    v_add_f32       v4, v4, v17                 ; total sum_sq
    v_add_f32       v5, v5, v18                 ; total d0
    v_add_f32       v6, v6, v19                 ; total d1
    v_add_f32       v7, v7, v20                 ; total d2
    v_add_f32       v8, v8, v21                 ; total d3

    v_mul_f32       v4, s19, v4                 ; mean(x^2)
    v_add_f32       v4, 0x358637BD, v4          ; + 1e-6
    v_rsq_f32       v4, v4                      ; inv_rms[b]
    v_mul_f32       v12, v4, s18                ; inv_rms[b] / sqrt(D)
    v_mul_f32       v5, v5, v12
    v_mul_f32       v6, v6, v12
    v_mul_f32       v7, v7, v12
    v_mul_f32       v8, v8, v12

    s_lshl_b32      s27, s21, 2                 ; b * 4 B
    v_mov_b32       v3, s27
    ds_write_b32    v3, v4                      ; inv_rms[b]
    ds_write_b32    v3, v5 offset:64            ; score[0, b]
    ds_write_b32    v3, v6 offset:128           ; score[1, b]
    ds_write_b32    v3, v7 offset:192           ; score[2, b]
    ds_write_b32    v3, v8 offset:256           ; score[3, b]
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt       lgkmcnt(0)
.Lar1_b_sync:
    s_barrier

    s_add_u32       s21, s21, 1
    s_cmp_lt_u32    s21, s17
    s_cbranch_scc1  .Lar1_b_loop

    ; Pass 2: Wave 0 computes softmax w[q,b]*inv_rms[b] -> LDS[64 + q*64 + b*4]
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc0  .Lar1_sm_done
    v_lshlrev_b32   v3, 2, v1                   ; lane * 4 B
    v_mov_b32       v4, 0
    v_cmp_lt_u32    vcc_lo, v1, s17
    s_and_saveexec_b32 s26, vcc_lo
    ds_read_b32     v4, v3                      ; inv_rms[b]
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s26

    s_mov_b32       s21, 0                      ; q = 0..Q-1
.Lar1_sm_q:
    s_lshl_b32      s27, s21, 6
    s_add_u32       s27, s27, 64
    v_add_nc_u32    v5, s27, v3
    v_mov_b32       v6, 0xFF800000
    v_cmp_lt_u32    vcc_lo, v1, s17
    s_and_saveexec_b32 s26, vcc_lo
    ds_read_b32     v6, v5
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s26

    v_mov_b32       v7, v6
    .irp xm, 1, 2, 4, 8
        v_max_f32_dpp  v7, v7, v7 row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 v8, v7, 0, 0
    v_max_f32       v7, v7, v8

    v_sub_f32       v6, v6, v7
    v_mul_f32       v6, 0x3FB8AA3B, v6
    v_exp_f32       v6, v6
    v_mov_b32       v8, v6
    AUX_WAVE32_SUM  v8, v9
    v_rcp_f32       v8, v8
    v_mul_f32       v6, v6, v8
    v_mul_f32       v6, v6, v4                  ; w[q,b] * inv_rms[b]
    v_cmp_lt_u32    vcc_lo, v1, s17
    s_and_saveexec_b32 s26, vcc_lo
    ds_write_b32    v5, v6
    s_or_b32        exec_lo, exec_lo, s26
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s21, s21, 1
    s_cmp_lt_u32    s21, s9
    s_cbranch_scc1  .Lar1_sm_q
.Lar1_sm_done:
    s_barrier

    ; Pass 3: All 4 waves cooperatively compute out[q, m, d..d+3] in 5 iterations!
    s_mov_b32       s25, 0                      ; d_base = 0, 512, ...
.Lar1_d3:
    v_add_nc_u32    v3, s25, v2
    v_cmp_lt_u32    vcc_lo, v3, s10
    s_and_saveexec_b32 s26, vcc_lo
    s_cbranch_execz .Lar1_d3_next
    v_lshlrev_b32   v3, 2, v3                   ; d * 4 B

    .irp a, 12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27
        v_mov_b32   v\a, 0
    .endr

    ; Prefetch state[b=0] into v[4:7] before entering pipelined .Lar1_d3_b loop!
    s_cmp_gt_u32    s8, 0
    s_cbranch_scc0  .Lar1_d3_p0_part
    s_add_u32       s22, s0, s14
    s_addc_u32      s23, s1, 0
    s_branch        .Lar1_d3_p0_ld
.Lar1_d3_p0_part:
    s_add_u32       s22, s2, s14
    s_addc_u32      s23, s3, 0
.Lar1_d3_p0_ld:
    global_load_dwordx4 v[4:7], v3, s[22:23]
    s_mov_b32       s21, 0                      ; b = 0..B

.Lar1_d3_b:
    s_lshl_b32      s27, s21, 2
    v_mov_b32       v8, s27
    ds_read_b32     v8, v8 offset:64
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lar1_d3_lds_done
    v_mov_b32       v9, s27
    ds_read_b32     v10, v9 offset:192
    ds_read_b32     v11, v9 offset:256
    ds_read_b32     v9,  v9 offset:128
.Lar1_d3_lds_done:
    ; Prefetch state[b+1] into v[28:31] if b + 1 < s17, then wait vmcnt(1)!
    s_add_u32       s30, s21, 1
    s_cmp_lt_u32    s30, s17
    s_cbranch_scc0  .Lar1_d3_wait0
    s_cmp_lt_u32    s30, s8
    s_cbranch_scc0  .Lar1_d3_pf_part
    s_mul_i32       s24, s30, s15
    s_add_u32       s24, s24, s14
    s_add_u32       s28, s0, s24
    s_addc_u32      s29, s1, 0
    s_branch        .Lar1_d3_pf_ld
.Lar1_d3_pf_part:
    s_add_u32       s28, s2, s14
    s_addc_u32      s29, s3, 0
.Lar1_d3_pf_ld:
    s_bitcmp1_b32   s21, 0                      ; b odd -> cur in v[28:31], prefetch next into v[4:7]
    s_cbranch_scc1  .Lar1_d3_pf_into_a
    global_load_dwordx4 v[28:31], v3, s[28:29]
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    s_branch        .Lar1_d3_fma_a
.Lar1_d3_pf_into_a:
    global_load_dwordx4 v[4:7], v3, s[28:29]
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    s_branch        .Lar1_d3_fma_b
.Lar1_d3_wait0:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    s_bitcmp1_b32   s21, 0
    s_cbranch_scc1  .Lar1_d3_fma_b
.Lar1_d3_fma_a:
    s_setprio       1
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lar1_d3_q1_a
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[4+\k], v[12+\k]
        v_fma_f32 v[16+\k], v9,  v[4+\k], v[16+\k]
        v_fma_f32 v[20+\k], v10, v[4+\k], v[20+\k]
        v_fma_f32 v[24+\k], v11, v[4+\k], v[24+\k]
    .endr
    s_branch        .Lar1_d3_bn
.Lar1_d3_q1_a:
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[4+\k], v[12+\k]
    .endr
    s_branch        .Lar1_d3_bn
.Lar1_d3_fma_b:
    s_setprio       1
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lar1_d3_q1_b
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[28+\k], v[12+\k]
        v_fma_f32 v[16+\k], v9,  v[28+\k], v[16+\k]
        v_fma_f32 v[20+\k], v10, v[28+\k], v[20+\k]
        v_fma_f32 v[24+\k], v11, v[28+\k], v[24+\k]
    .endr
    s_branch        .Lar1_d3_bn
.Lar1_d3_q1_b:
    .irp k, 0,1,2,3
        v_fma_f32 v[12+\k], v8,  v[28+\k], v[12+\k]
    .endr
.Lar1_d3_bn:
    s_setprio       0
    s_cmp_lt_u32    s30, s17
    s_cbranch_scc0  .Lar1_d3_st
    s_mov_b32       s21, s30
    s_branch        .Lar1_d3_b
.Lar1_d3_st:

    s_add_u32       s22, s6, s14
    s_addc_u32      s23, s7, 0
    global_store_dwordx4 v3, v[12:15], s[22:23]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lar1_d3_next
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_store_dwordx4 v3, v[16:19], s[22:23]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Lar1_d3_next
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_store_dwordx4 v3, v[20:23], s[22:23]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Lar1_d3_next
    s_add_u32       s22, s22, s15
    s_addc_u32      s23, s23, 0
    global_store_dwordx4 v3, v[24:27], s[22:23]

.Lar1_d3_next:
    s_or_b32        exec_lo, exec_lo, s26
    s_add_u32       s25, s25, 512
    s_cmp_lt_u32    s25, s10
    s_cbranch_scc1  .Lar1_d3

.Lar1_exit:
    s_endpgm


; ============================================================================
; 25. message_gate_r64_1wg_m
;     Single-WG 8-Wave (256-thread) Fused Inkling2LoopMessageGate (rank=64):
;       Computes inv_rms(h, msg), 64-dim down-proj into LDS, AND up-proj +
;       forget/gain tanh gate in ONE dispatch (eliminates 96 barriers/tok!).
;
;     User SGPRs (14) — identical ABI to message_gate_r64_m:
;       s[0:1]   = h_ptr        (FP32[M, D])
;       s[2:3]   = msg_ptr      (FP32[M, D])
;       s[4:5]   = down_w_ptr   (BF16[64, 2*D])
;       s[6:7]   = forget_w_ptr (BF16[D, 64])
;       s[8:9]   = gain_w_ptr   (BF16[D, 64])
;       s[10:11] = out_ptr      (FP32[M, D], may alias h_ptr)
;       s12      = D            (2304, multiple of 4)
;       s13      = M            (>= 1)
;     System SGPR: s14 = tgid_x (token m, 0..M-1)
;     Launch: vgprs=32, sgprs=48, user_sgprs=14, lds_bytes=512, needs_tgid_y=false,
;             grid=(M, 1, 1), block=(256, 1, 1)
; ============================================================================
.globl message_gate_r64_1wg_m
.p2align 8
.type message_gate_r64_1wg_m,@function

message_gate_r64_1wg_m:
    s_cmp_lt_u32    s14, s13
    s_cbranch_scc0  .Lmg1_exit

    v_and_b32       v1, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s15, v2                 ; wave (0..7)

    ; Advance h, msg, out to token m: m * D * 4 B
    s_mul_i32       s16, s14, s12
    s_lshl_b32      s16, s16, 2
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, 0
    s_add_u32       s2, s2, s16
    s_addc_u32      s3, s3, 0
    s_add_u32       s10, s10, s16
    s_addc_u32      s11, s11, 0

    ; Step 1: 8 waves cooperatively compute sum_h2 & sum_m2 (3 iters for D=2304!)
    s_lshl_b32      s17, s15, 7                 ; wave * 128
    v_lshlrev_b32   v2, 2, v1                   ; lane * 4
    v_add_nc_u32    v2, s17, v2                 ; wave*128 + lane*4
    v_mov_b32       v12, 0                      ; sum_h2
    v_mov_b32       v13, 0                      ; sum_m2
    s_mov_b32       s18, 0                      ; d_base = 0, 1024, 2048, ...
.Lmg1_rms:
    v_add_nc_u32    v3, s18, v2
    v_cmp_lt_u32    vcc_lo, v3, s12
    s_and_saveexec_b32 s19, vcc_lo
    s_cbranch_execz .Lmg1_rms_n
    v_lshlrev_b32   v3, 2, v3
    global_load_dwordx4 v[4:7],  v3, s[0:1]
    global_load_dwordx4 v[8:11], v3, s[2:3]
    s_waitcnt       vmcnt(0)
    v_fma_f32       v12, v4,  v4,  v12
    v_fma_f32       v12, v5,  v5,  v12
    v_fma_f32       v12, v6,  v6,  v12
    v_fma_f32       v12, v7,  v7,  v12
    v_fma_f32       v13, v8,  v8,  v13
    v_fma_f32       v13, v9,  v9,  v13
    v_fma_f32       v13, v10, v10, v13
    v_fma_f32       v13, v11, v11, v13
.Lmg1_rms_n:
    s_or_b32        exec_lo, exec_lo, s19
    s_add_u32       s18, s18, 1024
    s_cmp_lt_u32    s18, s12
    s_cbranch_scc1  .Lmg1_rms

    AUX_WAVE32_SUM  v12, v14
    AUX_WAVE32_SUM  v13, v14
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32      s20, s15, 3                 ; wave * 8 B
    v_mov_b32       v3, s20
    ds_write_b64    v3, v[12:13] offset:256
    s_or_b32        exec_lo, exec_lo, s19
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; All waves reduce the 8 wave pairs in parallel (lanes 0..7)
    v_mov_b32       v12, 0
    v_mov_b32       v13, 0
    v_cmp_gt_u32    vcc_lo, 8, v1
    s_and_saveexec_b32 s19, vcc_lo
    v_lshlrev_b32   v3, 3, v1
    ds_read_b64     v[12:13], v3 offset:256
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s19

    AUX_WAVE32_SUM  v12, v14
    AUX_WAVE32_SUM  v13, v14
    v_cvt_f32_u32   v14, s12
    v_rcp_f32       v14, v14
    v_mul_f32       v12, v12, v14
    v_add_f32       v12, 0x358637BD, v12
    v_rsq_f32       v12, v12
    v_mul_f32       v13, v13, v14
    v_add_f32       v13, 0x358637BD, v13
    v_rsq_f32       v13, v13
    v_readfirstlane_b32 s22, v12                ; inv_rms_h
    v_readfirstlane_b32 s23, v13                ; inv_rms_m

    ; Step 2: 8 waves compute 64 down_proj rows in 2 batched 4-row passes (4x fewer h/m global loads
    ;         + vmcnt(2) overlapped weight streaming -> 0-ULP bit-exact!)
    s_lshl_b32      s24, s12, 2                 ; D * 4 B (row stride of down_w[64, 2*D])
    s_lshl_b32      s25, s12, 1                 ; D * 2 B (second half offset)
    s_lshl_b32      s26, s15, 3                 ; r_start = wave * 8
    s_add_u32       s27, s26, 8                 ; r_end   = wave * 8 + 8
    v_lshlrev_b32   v2, 2, v1                   ; lane * 4 (elements)

.Lmg1_r_loop:
    s_mul_i32       s28, s26, s24
    s_mul_hi_u32    s29, s26, s24
    s_add_u32       s30, s4, s28
    s_addc_u32      s31, s5, s29                ; down_w[r+0, 0]
    s_add_u32       s32, s30, s25
    s_addc_u32      s33, s31, 0                 ; down_w[r+0, D]

    v_mov_b32       v24, 0                      ; acc_h0
    v_mov_b32       v25, 0                      ; acc_m0
    v_mov_b32       v26, 0                      ; acc_h1
    v_mov_b32       v27, 0                      ; acc_m1
    v_mov_b32       v28, 0                      ; acc_h2
    v_mov_b32       v29, 0                      ; acc_m2
    v_mov_b32       v30, 0                      ; acc_h3
    v_mov_b32       v31, 0                      ; acc_m3

    s_mov_b32       s18, 0                      ; d_base = 0, 128, ...
.Lmg1_d_loop:
    v_add_nc_u32    v3, s18, v2
    v_cmp_lt_u32    vcc_lo, v3, s12
    s_and_saveexec_b32 s19, vcc_lo
    s_cbranch_execz .Lmg1_d_next
    v_lshlrev_b32   v20, 2, v3                  ; d * 4 B
    v_lshlrev_b32   v21, 1, v3                  ; d * 2 B

    ; Load h & m ONCE for all 4 rows, plus row 0 and row 1 weights!
    global_load_dwordx4 v[6:9],   v20, s[0:1]
    global_load_dwordx4 v[10:13], v20, s[2:3]
    global_load_dwordx2 v[14:15], v21, s[30:31]
    global_load_dwordx2 v[16:17], v21, s[32:33]
    s_add_u32       s34, s30, s24
    s_addc_u32      s35, s31, 0                 ; down_w[r+1, 0]
    s_add_u32       s36, s32, s24
    s_addc_u32      s37, s33, 0                 ; down_w[r+1, D]
    global_load_dwordx2 v[32:33], v21, s[34:35]
    global_load_dwordx2 v[34:35], v21, s[36:37]
    s_waitcnt       vmcnt(2)                    ; h, m & row 0 ready while row 1 flies!

    ; Prefetch row 2 while computing row 0 FMAs!
    s_add_u32       s34, s34, s24
    s_addc_u32      s35, s35, 0                 ; down_w[r+2, 0]
    s_add_u32       s36, s36, s24
    s_addc_u32      s37, s37, 0                 ; down_w[r+2, D]
    global_load_dwordx2 v[36:37], v21, s[34:35]
    global_load_dwordx2 v[38:39], v21, s[36:37]

    s_setprio       1
    v_lshlrev_b32   v22, 16, v14
    v_and_b32       v23, 0xFFFF0000, v14
    v_fma_f32       v24, v22, v6, v24
    v_fma_f32       v24, v23, v7, v24
    v_lshlrev_b32   v22, 16, v15
    v_and_b32       v23, 0xFFFF0000, v15
    v_fma_f32       v24, v22, v8, v24
    v_fma_f32       v24, v23, v9, v24
    v_lshlrev_b32   v22, 16, v16
    v_and_b32       v23, 0xFFFF0000, v16
    v_fma_f32       v25, v22, v10, v25
    v_fma_f32       v25, v23, v11, v25
    v_lshlrev_b32   v22, 16, v17
    v_and_b32       v23, 0xFFFF0000, v17
    v_fma_f32       v25, v22, v12, v25
    v_fma_f32       v25, v23, v13, v25
    s_setprio       0

    ; Wait for row 1 while row 2 stays in flight, then prefetch row 3 into v[14:17]!
    s_waitcnt       vmcnt(2)
    s_add_u32       s34, s34, s24
    s_addc_u32      s35, s35, 0                 ; down_w[r+3, 0]
    s_add_u32       s36, s36, s24
    s_addc_u32      s37, s37, 0                 ; down_w[r+3, D]
    global_load_dwordx2 v[14:15], v21, s[34:35]
    global_load_dwordx2 v[16:17], v21, s[36:37]

    s_setprio       1
    v_lshlrev_b32   v22, 16, v32
    v_and_b32       v23, 0xFFFF0000, v32
    v_fma_f32       v26, v22, v6, v26
    v_fma_f32       v26, v23, v7, v26
    v_lshlrev_b32   v22, 16, v33
    v_and_b32       v23, 0xFFFF0000, v33
    v_fma_f32       v26, v22, v8, v26
    v_fma_f32       v26, v23, v9, v26
    v_lshlrev_b32   v22, 16, v34
    v_and_b32       v23, 0xFFFF0000, v34
    v_fma_f32       v27, v22, v10, v27
    v_fma_f32       v27, v23, v11, v27
    v_lshlrev_b32   v22, 16, v35
    v_and_b32       v23, 0xFFFF0000, v35
    v_fma_f32       v27, v22, v12, v27
    v_fma_f32       v27, v23, v13, v27

    ; Wait for row 2 while row 3 stays in flight!
    s_waitcnt       vmcnt(2)
    v_lshlrev_b32   v22, 16, v36
    v_and_b32       v23, 0xFFFF0000, v36
    v_fma_f32       v28, v22, v6, v28
    v_fma_f32       v28, v23, v7, v28
    v_lshlrev_b32   v22, 16, v37
    v_and_b32       v23, 0xFFFF0000, v37
    v_fma_f32       v28, v22, v8, v28
    v_fma_f32       v28, v23, v9, v28
    v_lshlrev_b32   v22, 16, v38
    v_and_b32       v23, 0xFFFF0000, v38
    v_fma_f32       v29, v22, v10, v29
    v_fma_f32       v29, v23, v11, v29
    v_lshlrev_b32   v22, 16, v39
    v_and_b32       v23, 0xFFFF0000, v39
    v_fma_f32       v29, v22, v12, v29
    v_fma_f32       v29, v23, v13, v29

    ; Drain row 3 and compute row 3 FMAs!
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v22, 16, v14
    v_and_b32       v23, 0xFFFF0000, v14
    v_fma_f32       v30, v22, v6, v30
    v_fma_f32       v30, v23, v7, v30
    v_lshlrev_b32   v22, 16, v15
    v_and_b32       v23, 0xFFFF0000, v15
    v_fma_f32       v30, v22, v8, v30
    v_fma_f32       v30, v23, v9, v30
    v_lshlrev_b32   v22, 16, v16
    v_and_b32       v23, 0xFFFF0000, v16
    v_fma_f32       v31, v22, v10, v31
    v_fma_f32       v31, v23, v11, v31
    v_lshlrev_b32   v22, 16, v17
    v_and_b32       v23, 0xFFFF0000, v17
    v_fma_f32       v31, v22, v12, v31
    v_fma_f32       v31, v23, v13, v31
    s_setprio       0
.Lmg1_d_next:
    s_or_b32        exec_lo, exec_lo, s19
    s_add_u32       s18, s18, 128
    s_cmp_lt_u32    s18, s12
    s_cbranch_scc1  .Lmg1_d_loop

    .irp r, 24,25,26,27,28,29,30,31
        AUX_WAVE32_SUM v\r, v22
    .endr
    v_mul_f32       v24, s22, v24
    v_fma_f32       v24, s23, v25, v24
    v_mul_f32       v26, s22, v26
    v_fma_f32       v26, s23, v27, v26
    v_mul_f32       v28, s22, v28
    v_fma_f32       v28, s23, v29, v28
    v_mul_f32       v30, s22, v30
    v_fma_f32       v30, s23, v31, v30

    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s19, vcc_lo
    s_lshl_b32      s28, s26, 2                 ; r * 4 B
    v_mov_b32       v3, s28
    v_mov_b32       v25, v26
    v_mov_b32       v26, v28
    v_mov_b32       v27, v30
    ds_write_b128   v3, v[24:27]                ; LDS[r*4 .. (r+3)*4] = z[r..r+3]
    s_or_b32        exec_lo, exec_lo, s19

    s_add_u32       s26, s26, 4
    s_cmp_lt_u32    s26, s27
    s_cbranch_scc1  .Lmg1_r_loop

    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Step 3: Software-pipelined vmcnt(8) across q = wave, wave+8, ... < D/4!
    v_lshlrev_b32   v2, 3, v1                   ; lane * 8 B
    ds_read_b64     v[4:5], v2                  ; z[lane*2], z[lane*2+1]
    s_waitcnt       lgkmcnt(0)
    v_lshlrev_b32   v2, 2, v1                   ; lane * 4 B (2 BF16s)

    s_lshr_b32      s24, s12, 2                 ; n_q = D / 4
    s_mov_b32       s26, s15                    ; q = wave
    s_cmp_lt_u32    s26, s24
    s_cbranch_scc0  .Lmg1_exit

    ; Prologue prefetch for initial q = wave
    s_lshl_b32      s28, s26, 9
    s_add_u32       s30, s6, s28
    s_addc_u32      s31, s7, 0
    s_add_u32       s32, s8, s28
    s_addc_u32      s33, s9, 0
    global_load_dword   v6,  v2, s[30:31] offset:0
    global_load_dword   v7,  v2, s[30:31] offset:128
    global_load_dword   v8,  v2, s[30:31] offset:256
    global_load_dword   v9,  v2, s[30:31] offset:384
    global_load_dword   v10, v2, s[32:33] offset:0
    global_load_dword   v11, v2, s[32:33] offset:128
    global_load_dword   v12, v2, s[32:33] offset:256
    global_load_dword   v13, v2, s[32:33] offset:384
    s_waitcnt       vmcnt(0)

.Lmg1_q_loop:
    .irp k, 0,1,2,3
        v_lshlrev_b32 v24, 16, v[6+\k]
        v_and_b32     v25, 0xFFFF0000, v[6+\k]
        v_mul_f32     v[16+\k], v24, v4
        v_fma_f32     v[16+\k], v25, v5, v[16+\k]

        v_lshlrev_b32 v24, 16, v[10+\k]
        v_and_b32     v25, 0xFFFF0000, v[10+\k]
        v_mul_f32     v[20+\k], v24, v4
        v_fma_f32     v[20+\k], v25, v5, v[20+\k]
    .endr

    ; Issue current q's h & m loads (2 loads, clamped in-bounds across all 32 lanes)
    ; AND next (q+8)'s 8 forget_w/gain_w loads directly into v[6:13] BEFORE 72-insn reduction+tanh!
    s_lshl_b32      s28, s26, 4                 ; q * 16 B
    v_and_b32       v3, 3, v1
    v_lshlrev_b32   v3, 2, v3
    v_add_nc_u32    v3, s28, v3
    global_load_dword v34, v3, s[0:1]           ; h[q*4 + (lane&3)]
    global_load_dword v35, v3, s[2:3]           ; m[q*4 + (lane&3)]

    s_add_u32       s27, s26, 8                 ; next_q = q + 8
    s_cmp_lt_u32    s27, s24
    s_cbranch_scc0  .Lmg1_q_nopf
    s_lshl_b32      s29, s27, 9                 ; next_q * 512 B
    s_add_u32       s30, s6, s29
    s_addc_u32      s31, s7, 0
    s_add_u32       s32, s8, s29
    s_addc_u32      s33, s9, 0
    global_load_dword   v6,  v2, s[30:31] offset:0
    global_load_dword   v7,  v2, s[30:31] offset:128
    global_load_dword   v8,  v2, s[30:31] offset:256
    global_load_dword   v9,  v2, s[30:31] offset:384
    global_load_dword   v10, v2, s[32:33] offset:0
    global_load_dword   v11, v2, s[32:33] offset:128
    global_load_dword   v12, v2, s[32:33] offset:256
    global_load_dword   v13, v2, s[32:33] offset:384
.Lmg1_q_nopf:

    s_setprio       1
    .irp r, 16,17,18,19,20,21,22,23
        AUX_WAVE32_SUM v\r, v24
    .endr

    ; Parallel 8-lane tanh + zero-LDS DPP row_xmask:4 (8x fewer exp/rcp!)
    v_mov_b32       v24, v16
    v_cmp_eq_u32    vcc_lo, 1, v1
    v_cndmask_b32   v24, v24, v17, vcc_lo
    v_cmp_eq_u32    vcc_lo, 2, v1
    v_cndmask_b32   v24, v24, v18, vcc_lo
    v_cmp_eq_u32    vcc_lo, 3, v1
    v_cndmask_b32   v24, v24, v19, vcc_lo
    v_cmp_eq_u32    vcc_lo, 4, v1
    v_cndmask_b32   v24, v24, v20, vcc_lo
    v_cmp_eq_u32    vcc_lo, 5, v1
    v_cndmask_b32   v24, v24, v21, vcc_lo
    v_cmp_eq_u32    vcc_lo, 6, v1
    v_cndmask_b32   v24, v24, v22, vcc_lo
    v_cmp_eq_u32    vcc_lo, 7, v1
    v_cndmask_b32   v24, v24, v23, vcc_lo

    AUX_TANH_F32    v24, v24, v25, v26
    v_mov_b32_dpp   v25, v24 row_xmask:4 row_mask:0xf bank_mask:0xf
    s_setprio       0

    ; Drain v34, v35 while keeping next_q's 8 weight loads in flight (vmcnt(8))!
    s_cmp_lt_u32    s27, s24
    s_cbranch_scc0  .Lmg1_q_w0
    s_waitcnt       vmcnt(8)
    s_branch        .Lmg1_q_st
.Lmg1_q_w0:
    s_waitcnt       vmcnt(0)
.Lmg1_q_st:
    v_cmp_gt_u32    vcc_lo, 4, v1
    s_and_saveexec_b32 s19, vcc_lo
    v_sub_f32       v24, 1.0, v24
    v_mul_f32       v24, v24, v34
    v_fma_f32       v24, v25, v35, v24
    global_store_dword v3, v24, s[10:11]
    s_or_b32        exec_lo, exec_lo, s19

    s_cmp_lt_u32    s27, s24
    s_cbranch_scc0  .Lmg1_exit
    s_mov_b32       s26, s27
    s_waitcnt       vmcnt(0)
    s_branch        .Lmg1_q_loop

.Lmg1_exit:
    s_endpgm


; ============================================================================
; WP3 Shared Macros for GQA-3 Shared-KV Packed-FP16 Lazy-Softmax Rel-Attn
;   - 3 Q heads (q0=kv*3, q1=kv*3+1, q2=kv*3+2) share 1 KV load (3x less KV BW!)
;   - Packed f16vec2 Q & K with native v_dot2_f32_f16 (2x faster Q·K dot!)
;   - Interleaved 3-head Wave32 reduction (4 lgkmcnt waits vs 12!)
;   - Lazy Softmax Rescaling (> 256 / 2^8 threshold: skips 3 exp + 12 mul on 99%+ tokens!)
; ============================================================================

.macro AUX_WAVE32_SUM3 va, vb, vc, t0, t1, t2
    ; Zero-LDS interleaved 3-head RDNA 2 DPP16 row_xmask reduction (eliminates 12 ds_swizzle + 4 lgkmcnt stalls!)
    .irp xm, 1, 2, 4, 8
        v_add_f32_dpp \va, \va, \va row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \vb, \vb, \vb row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp \vc, \vc, \vc row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_permlanex16_b32 \t0, \va, 0, 0
    v_permlanex16_b32 \t1, \vb, 0, 0
    v_permlanex16_b32 \t2, \vc, 0, 0
    v_add_f32         \va, \va, \t0
    v_add_f32         \vb, \vb, \t1
    v_add_f32         \vc, \vc, \t2
.endm

.macro FAR3Q_SOFTMAX_HEAD v_sc, s_m, s_l, o0, o1, o2, o3, s_vsc, t0, t1, lbl
    v_sub_f32       \t0, \v_sc, \s_m
    v_mul_f32       \t0, s41, \t0
    v_cmp_lt_f32    vcc_lo, 0x41000000, \t0     ; diff > 8.0 (2^8 = 256.0)?
    s_cbranch_vccnz .Lfar3q_rs_\lbl

    v_exp_f32       \t0, \t0
    v_add_f32       \t1, \s_l, \t0
    v_readfirstlane_b32 \s_l, \t1
    v_mul_f32       \t0, \s_vsc, \t0
    v_fma_f32       \o0, \t0, v28, \o0
    v_fma_f32       \o1, \t0, v29, \o1
    v_fma_f32       \o2, \t0, v30, \o2
    v_fma_f32       \o3, \t0, v31, \o3
    s_branch        .Lfar3q_dn_\lbl

.Lfar3q_rs_\lbl:
    v_sub_f32       \t0, 0, \t0
    v_exp_f32       \t0, \t0                    ; alpha = exp2(-diff) in [0, 1/256)
    v_fma_f32       \t1, \s_l, \t0, 1.0
    v_readfirstlane_b32 \s_m, \v_sc
    v_readfirstlane_b32 \s_l, \t1
    v_cmp_neq_f32   vcc_lo, 1.0, \t0
    s_cbranch_vccz  .Lfar3q_skip_rs_\lbl
    v_mul_f32       \o0, \o0, \t0
    v_mul_f32       \o1, \o1, \t0
    v_mul_f32       \o2, \o2, \t0
    v_mul_f32       \o3, \o3, \t0
.Lfar3q_skip_rs_\lbl:
    v_fma_f32       \o0, \s_vsc, v28, \o0
    v_fma_f32       \o1, \s_vsc, v29, \o1
    v_fma_f32       \o2, \s_vsc, v30, \o2
    v_fma_f32       \o3, \s_vsc, v31, \o3
.Lfar3q_dn_\lbl:
.endm

.macro FAR3Q_PREFETCH kv_k, kv_v, s_sc0, s_sc1, s_rb0, s_rb1, s_rb2, s_pos_ref, lbl
    s_lshl_b32      s38, s43, 7                 ; t_slot * 128 B
    v_add_nc_u32    v35, s38, v1
    global_load_dword \kv_k, v35, s[2:3]        ; 4 K bytes
    global_load_dword \kv_v, v35, s[4:5]        ; 4 V bytes
    s_lshl_b32      s39, s43, 3                 ; t_slot * 8 B
    s_load_dwordx2  s[\s_sc0:\s_sc1], s[6:7], s39
    s_mov_b32       \s_rb0, 0
    s_mov_b32       \s_rb1, 0
    s_mov_b32       \s_rb2, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfar3q_nb_\lbl
    s_sub_u32       s40, \s_pos_ref, s37        ; dist = pos_ref - t
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfar3q_nb_\lbl
    s_lshl_b32      s40, s40, 2
    s_load_dword    \s_rb0, s[8:9],   s40
    s_load_dword    \s_rb1, s[56:57], s40
    s_load_dword    \s_rb2, s[58:59], s40
.Lfar3q_nb_\lbl:
.endm

.macro FAR3Q_COMPUTE kv_k, kv_v, s_ksc, s_vsc, s_rb0, s_rb1, s_rb2, lbl
    ; Decode 4 K FP16s -> v[24:27], 4 V FP16s -> v[28:31] via 1 KB LDS LUT
    v_and_b32       v24, 0xFF, \kv_k
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, \kv_k
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, \kv_k
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, \kv_k
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    v_and_b32       v28, 0xFF, \kv_v
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, \kv_v
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, \kv_v
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, \kv_v
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    ; Overlap V LDS reads behind packed f16vec2 Q·K dot + 3-head Wave32 reduction!
    s_waitcnt       lgkmcnt(4)
    v_lshl_or_b32   v24, v25, 16, v24
    v_lshl_or_b32   v25, v27, 16, v26
    v_dot2_f32_f16  v32, v6,  v24, 0
    v_dot2_f32_f16  v32, v7,  v25, v32
    v_dot2_f32_f16  v33, v8,  v24, 0
    v_dot2_f32_f16  v33, v9,  v25, v33
    v_dot2_f32_f16  v34, v10, v24, 0
    v_dot2_f32_f16  v34, v11, v25, v34
    v_mul_f32       v32, \s_ksc, v32
    v_mul_f32       v33, \s_ksc, v33
    v_mul_f32       v34, \s_ksc, v34

    AUX_WAVE32_SUM3 v32, v33, v34, v35, v36, v37
    v_add_f32       v32, \s_rb0, v32
    v_add_f32       v33, \s_rb1, v33
    v_add_f32       v34, \s_rb2, v34

    s_waitcnt       lgkmcnt(0)                  ; ensure overlapped V LDS reads (v[28:31]) are ready!
    v_cvt_f32_f16   v28, v28
    v_cvt_f32_f16   v29, v29
    v_cvt_f32_f16   v30, v30
    v_cvt_f32_f16   v31, v31

    FAR3Q_SOFTMAX_HEAD v32, s30, s31, v12, v13, v14, v15, \s_vsc, v35, v36, \lbl\()_0
    FAR3Q_SOFTMAX_HEAD v33, s32, s33, v16, v17, v18, v19, \s_vsc, v35, v36, \lbl\()_1
    FAR3Q_SOFTMAX_HEAD v34, s34, s35, v20, v21, v22, v23, \s_vsc, v35, v36, \lbl\()_2
.endm

.macro FAR3Q_BUILD_FP16_LUT lbl
    s_mov_b32       s38, 0
.Lfar3q_lut_\lbl:
    v_add_nc_u32    v35, s38, v0
    AUX_DECODE_FP8  v36, v35, v37, v28
    v_cvt_f16_f32   v36, v36
    v_and_b32       v36, 0xFFFF, v36
    v_lshlrev_b32   v37, 2, v35
    ds_write_b32    v37, v36
    s_add_u32       s38, s38, 32
    s_cmp_lt_u32    s38, 256
    s_cbranch_scc1  .Lfar3q_lut_\lbl
    s_waitcnt       lgkmcnt(0)
.endm

.macro FAR3Q_LOAD_PACK_Q3 s_base0, s_base1
    v_lshlrev_b32   v35, 4, v0                  ; lane * 16 B
    global_load_dwordx4 v[12:15], v35, s[\s_base0:\s_base1] offset:0
    global_load_dwordx4 v[16:19], v35, s[\s_base0:\s_base1] offset:512
    global_load_dwordx4 v[20:23], v35, s[\s_base0:\s_base1] offset:1024
    s_waitcnt       vmcnt(0)
    s_mov_b32       s38, 0x3DB504F3             ; 1 / sqrt(128)
    .irp h, 0,1,2
        v_mul_f32       v[12+\h*4+0], s38, v[12+\h*4+0]
        v_mul_f32       v[12+\h*4+1], s38, v[12+\h*4+1]
        v_mul_f32       v[12+\h*4+2], s38, v[12+\h*4+2]
        v_mul_f32       v[12+\h*4+3], s38, v[12+\h*4+3]
        v_cvt_f16_f32   v35, v[12+\h*4+0]
        v_cvt_f16_f32   v36, v[12+\h*4+1]
        v_and_b32       v35, 0xFFFF, v35
        v_lshl_or_b32   v[6+\h*2+0], v36, 16, v35
        v_cvt_f16_f32   v35, v[12+\h*4+2]
        v_cvt_f16_f32   v36, v[12+\h*4+3]
        v_and_b32       v35, 0xFFFF, v35
        v_lshl_or_b32   v[6+\h*2+1], v36, 16, v35
    .endr
    .irp a, 12,13,14,15,16,17,18,19,20,21,22,23
        v_mov_b32   v\a, 0
    .endr
.endm

.macro FAR3Q_EPILOGUE_STORE lbl
    ; L10: Deferred attention sink merge in exact FP32 across all 3 Q heads (eliminates sink-induced underflow!)
    s_lshl_b32      s38, s28, 2
    s_load_dword    s44, s[20:21], s38          ; sink0
    s_add_u32       s38, s38, 4
    s_load_dword    s45, s[20:21], s38          ; sink1
    s_add_u32       s38, s38, 4
    s_load_dword    s46, s[20:21], s38          ; sink2
    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    s_waitcnt       lgkmcnt(0)

    ; Head 0: scale0 = alpha0 / (l_acc0 * alpha0 + p_sink0) -> v32
    v_max_f32       v35, s30, s44
    v_sub_f32       v36, s30, v35
    v_mul_f32       v36, s41, v36
    v_exp_f32       v36, v36                    ; alpha0
    v_sub_f32       v37, s44, v35
    v_mul_f32       v37, s41, v37
    v_exp_f32       v37, v37                    ; p_sink0
    v_fma_f32       v32, s31, v36, v37          ; l_new0
    v_rcp_f32       v32, v32
    v_mul_f32       v32, v36, v32               ; scale0

    ; Head 1 -> v33
    v_max_f32       v35, s32, s45
    v_sub_f32       v36, s32, v35
    v_mul_f32       v36, s41, v36
    v_exp_f32       v36, v36
    v_sub_f32       v37, s45, v35
    v_mul_f32       v37, s41, v37
    v_exp_f32       v37, v37
    v_fma_f32       v33, s33, v36, v37
    v_rcp_f32       v33, v33
    v_mul_f32       v33, v36, v33

    ; Head 2 -> v34
    v_max_f32       v35, s34, s46
    v_sub_f32       v36, s34, v35
    v_mul_f32       v36, s41, v36
    v_exp_f32       v36, v36
    v_sub_f32       v37, s46, v35
    v_mul_f32       v37, s41, v37
    v_exp_f32       v37, v37
    v_fma_f32       v34, s35, v36, v37
    v_rcp_f32       v34, v34
    v_mul_f32       v34, v36, v34

    .irp k, 0,1,2,3
        v_mul_f32   v[12+\k], v[12+\k], v32
        v_mul_f32   v[16+\k], v[16+\k], v33
        v_mul_f32   v[20+\k], v[20+\k], v34
    .endr

    v_lshlrev_b32   v35, 4, v0                  ; lane * 16 B
    s_add_u32       s38, s10, s29
    s_addc_u32      s39, s11, 0
    global_load_dwordx4 v[24:27], v35, s[38:39] offset:0
    global_load_dwordx4 v[28:31], v35, s[38:39] offset:512
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3
        v_mul_f32   v[24+\k], 0xBFB8AA3B, v[24+\k]
        v_exp_f32   v[24+\k], v[24+\k]
        v_add_f32   v[24+\k], 1.0, v[24+\k]
        v_rcp_f32   v[24+\k], v[24+\k]
        v_mul_f32   v[12+\k], v[12+\k], v[24+\k]
        v_mul_f32   v[28+\k], 0xBFB8AA3B, v[28+\k]
        v_exp_f32   v[28+\k], v[28+\k]
        v_add_f32   v[28+\k], 1.0, v[28+\k]
        v_rcp_f32   v[28+\k], v[28+\k]
        v_mul_f32   v[16+\k], v[16+\k], v[28+\k]
    .endr
    global_load_dwordx4 v[24:27], v35, s[38:39] offset:1024
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3
        v_mul_f32   v[24+\k], 0xBFB8AA3B, v[24+\k]
        v_exp_f32   v[24+\k], v[24+\k]
        v_add_f32   v[24+\k], 1.0, v[24+\k]
        v_rcp_f32   v[24+\k], v[24+\k]
        v_mul_f32   v[20+\k], v[20+\k], v[24+\k]
    .endr

    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Lfar3q_st16_\lbl
    s_add_u32       s38, s12, s29
    s_addc_u32      s39, s13, 0
    global_store_dwordx4 v35, v[12:15], s[38:39] offset:0
    global_store_dwordx4 v35, v[16:19], s[38:39] offset:512
    global_store_dwordx4 v35, v[20:23], s[38:39] offset:1024
    s_endpgm
.Lfar3q_st16_\lbl:
    s_lshl_b32      s38, s28, 8                 ; flat_q0 * 256 B
    s_add_u32       s38, s12, s38
    s_addc_u32      s39, s13, 0
    v_lshlrev_b32   v35, 3, v0                  ; lane * 8 B
    .irp h, 0,1,2
        v_cvt_f16_f32 v24, v[12+\h*4+0]
        v_cvt_f16_f32 v25, v[12+\h*4+1]
        v_cvt_f16_f32 v26, v[12+\h*4+2]
        v_cvt_f16_f32 v27, v[12+\h*4+3]
        v_and_b32     v24, 0xFFFF, v24
        v_lshl_or_b32 v24, v25, 16, v24
        v_and_b32     v26, 0xFFFF, v26
        v_lshl_or_b32 v25, v27, 16, v26
        global_store_dwordx2 v35, v[24:25], s[38:39] offset:(\h * 256)
    .endr
.endm


; ============================================================================
; 26. flash_attn_swa_gqa_rel_3q
;     WP3 GQA-3 Shared-KV Packed-FP16 Lazy-Softmax Causal Rel-Attn!
;     IDENTICAL 16 User SGPRs to flash_attn_swa_gqa_rel, dispatched with grid=(8, M, 1)!
;     Supports bit-31 FP16 output mode (extra->M | 0x80000000u).
;     Launch: vgprs=40, sgprs=64, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(8, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_3q
.p2align 8
.type flash_attn_swa_gqa_rel_3q,@function

flash_attn_swa_gqa_rel_3q:
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s27, s25, 31                ; out_is_f16
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M

    s_cmp_le_u32    s25, 1
    s_cselect_b32   s26, 0, s17                 ; m
    s_cmp_lt_u32    s26, s25
    s_cbranch_scc0  .Lfar3q_exit

    FAR3Q_BUILD_FP16_LUT main

    ; flat_q0 = m * 24 + kv_head * 3
    s_mul_i32       s28, s26, 24
    s_mul_i32       s38, s16, 3
    s_add_u32       s28, s28, s38
    s_lshl_b32      s29, s28, 9                 ; flat_q0 * 512 B

    ; L10: Defer attention sink merge to FAR3Q_EPILOGUE_STORE (init m=-6.34e29, l=0)
    s_mov_b32       s30, 0xF1000000
    s_mov_b32       s32, 0xF1000000
    s_mov_b32       s34, 0xF1000000
    s_mov_b32       s31, 0
    s_mov_b32       s33, 0
    s_mov_b32       s35, 0

    s_add_u32       s38, s0, s29
    s_addc_u32      s39, s1, 0
    FAR3Q_LOAD_PACK_Q3 38, 39

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B (4 FP8 bytes)

    ; Causal upper bound: t_max (s36) = seq_len - M + m
    s_add_u32       s36, s22, s26
    s_cmp_lt_u32    s36, s25
    s_cbranch_scc1  .Lfar3q_fin
    s_sub_u32       s36, s36, s25

    ; start_pos (s37) = (window > 0 && t_max + 1 > window) ? (t_max + 1 - window) : 0
    s_mov_b32       s37, 0
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfar3q_full
    s_add_u32       s38, s36, 1
    s_cmp_gt_u32    s38, s23
    s_cbranch_scc0  .Lfar3q_full
    s_sub_u32       s37, s38, s23
.Lfar3q_full:

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s38, s16, s24
    s_mul_hi_u32    s39, s16, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    ; rel_bias bases for q0 (s[8:9]), q1 (s[56:57]), q2 (s[58:59])
    s_or_b32        s42, s8, s9
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8,  s8, s40
    s_addc_u32      s9,  s9, 0
    s_add_u32       s56, s8, 4096
    s_addc_u32      s57, s9, 0
    s_add_u32       s58, s56, 4096
    s_addc_u32      s59, s57, 0

    ; L10: Reverse K-order (t_max -> start_pos) so recent/highest-logit keys anchor m_ref first!
    s_mov_b32       s25, s37                    ; s25 = start_pos (M no longer needed!)
    s_mov_b32       s37, s36                    ; t = t_max
    s_sub_u32       s55, s24, 1                 ; max_seq - 1
    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, far3q_start

    s_setprio       1
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, m_p0
    s_cmp_gt_u32    s37, s25
    s_cbranch_scc0  .Lfar3q_tail_A
    s_sub_u32       s37, s37, 1
    s_cmp_eq_u32    s43, 0
    s_sub_u32       s38, s43, 1
    s_cselect_b32   s43, s55, s38

.Lfar3q_loop:
    FAR3Q_PREFETCH  v4, v5, 50, 51, s52, s53, s54, s36, m_pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, m_a

    s_cmp_gt_u32    s37, s25
    s_cbranch_scc0  .Lfar3q_tail_B
    s_sub_u32       s37, s37, 1
    s_cmp_eq_u32    s43, 0
    s_sub_u32       s38, s43, 1
    s_cselect_b32   s43, s55, s38

    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, m_pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, m_b

    s_cmp_gt_u32    s37, s25
    s_cbranch_scc0  .Lfar3q_tail_A
    s_sub_u32       s37, s37, 1
    s_cmp_eq_u32    s43, 0
    s_sub_u32       s38, s43, 1
    s_cselect_b32   s43, s55, s38
    s_branch        .Lfar3q_loop

.Lfar3q_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, m_ta
    s_branch        .Lfar3q_fin

.Lfar3q_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, m_tb

.Lfar3q_fin:
    s_setprio       0
    FAR3Q_EPILOGUE_STORE main

.Lfar3q_exit:
    s_endpgm


; ============================================================================
; 27. flash_attn_swa_gqa_rel_3q_splitk
;     WP3 GQA-3 Shared-KV Split-K M=1 Packed-FP16 Lazy-Softmax Rel-Attn!
;     IDENTICAL 16 User SGPRs & output layout to flash_attn_swa_gqa_rel_splitk
;     (works directly with existing flash_attn_rel_merge_splitk!), dispatched
;     with grid=(8, S_splits, 1) instead of (24, S_splits, 1)! (3x less 32K KV BW!)
;     Launch: vgprs=40, sgprs=64, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(8, S_splits, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_3q_splitk
.p2align 8
.type flash_attn_swa_gqa_rel_3q_splitk,@function

flash_attn_swa_gqa_rel_3q_splitk:
    ; extra_ptr (s[14:15]): s22=seq_len, s23=window, s24=max_seq, s25=S_splits
    s_load_dwordx2  s[22:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 8
    s_waitcnt       lgkmcnt(0)
    s_cmp_lt_u32    s16, 8
    s_cbranch_scc0  .Lfask3_exit
    s_cmp_lt_u32    s17, s25
    s_cbranch_scc0  .Lfask3_exit

    FAR3Q_BUILD_FP16_LUT sk

    ; q0 = kv_head * 3
    s_mul_i32       s28, s16, 3
    s_lshl_b32      s29, s28, 9                 ; q0 * 512 B
    s_add_u32       s38, s0, s29
    s_addc_u32      s39, s1, 0
    FAR3Q_LOAD_PACK_Q3 38, 39

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B

    s_mov_b32       s30, 0xF1000000             ; m_ref0 = -6.34e29
    s_mov_b32       s31, 0                      ; l_acc0 = 0.0
    s_mov_b32       s32, 0xF1000000
    s_mov_b32       s33, 0
    s_mov_b32       s34, 0xF1000000
    s_mov_b32       s35, 0

    s_cmp_eq_u32    s22, 0
    s_cbranch_scc1  .Lfask3_store

    ; Compute [start_pos .. seq_len) and split range [t_begin .. t_end)
    s_mov_b32       s60, 0                      ; start_pos
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfask3_full
    s_cmp_gt_u32    s22, s23
    s_cbranch_scc0  .Lfask3_full
    s_sub_u32       s60, s22, s23
.Lfask3_full:
    s_sub_u32       s61, s22, s60               ; total_len
    s_add_u32       s62, s61, s25
    s_sub_u32       s62, s62, 1
    AUX_DIV_U32     s63, s62, s25, s38, v35, v36, fask3_chunk
    s_mul_i32       s38, s17, s63
    s_add_u32       s37, s60, s38               ; t_begin
    s_add_u32       s36, s37, s63               ; t_end (exclusive)
    s_min_u32       s36, s36, s22
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc0  .Lfask3_store

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s38, s16, s24
    s_mul_hi_u32    s39, s16, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    ; rel_bias bases for q0, q1, q2
    s_or_b32        s42, s8, s9
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8,  s8, s40
    s_addc_u32      s9,  s9, 0
    s_add_u32       s56, s8, 4096
    s_addc_u32      s57, s9, 0
    s_add_u32       s58, s56, 4096
    s_addc_u32      s59, s57, 0

    s_sub_u32       s60, s22, 1                 ; t_max = seq_len - 1 (for rel_bias dist = t_max - t)
    ; If this entire split has dist >= 1024 (t_max - (t_end - 1) >= 1024), disable rel_bias check for all tokens!
    s_sub_u32       s38, s22, s36               ; seq_len - t_end = t_max - (t_end - 1)
    s_cmp_ge_u32    s38, 1024
    s_cselect_b32   s42, 0, s42
    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, fask3_slot

    ; --- ROI #3 Fast 2-Token KV Unroll + s_load_dwordx4 + Packed FP16 v_dot2_f32_f16 V-Accum ---
    ; Active for all splits with no rel_bias (94% of 32K KV tokens!) while t+1 < t_end and t_slot+1 < max_seq
.macro FAR3Q_SOFTMAX_HEAD_2T v_sc0, v_sc1, s_m, s_l, o0, o1, o2, o3, lbl
    v_sub_f32       v24, \v_sc0, \s_m
    v_sub_f32       v25, \v_sc1, \s_m
    v_mul_f32       v24, s41, v24
    v_mul_f32       v25, s41, v25
    v_max_f32       v26, v24, v25
    v_cmp_lt_f32    vcc_lo, 0x41000000, v26     ; max(diff0, diff1) > 8.0 (2^8 = 256.0)?
    s_cbranch_vccnz .Lf3q2_rs_\lbl

    v_exp_f32       v24, v24                    ; p0 in [0, 256]
    v_exp_f32       v25, v25                    ; p1 in [0, 256]
    v_add_f32       v26, v24, v25
    v_add_f32       v26, \s_l, v26
    v_readfirstlane_b32 \s_l, v26
    s_branch        .Lf3q2_acc_\lbl

.Lf3q2_rs_\lbl:
    v_max_f32       v26, \v_sc0, \v_sc1         ; m_new = max(sc0, sc1)
    v_sub_f32       v27, \s_m, v26
    v_mul_f32       v27, s41, v27
    v_exp_f32       v27, v27                    ; alpha = exp2((m_ref - m_new) * log2(e))
    v_cmp_neq_f32   vcc_lo, 1.0, v27
    s_cbranch_vccz  .Lf3q2_skip_rs_\lbl
    v_mul_f32       \o0, \o0, v27
    v_mul_f32       \o1, \o1, v27
    v_mul_f32       \o2, \o2, v27
    v_mul_f32       \o3, \o3, v27
.Lf3q2_skip_rs_\lbl:
    v_mul_f32       v27, \s_l, v27              ; l_old * alpha
    v_sub_f32       v24, \v_sc0, v26
    v_sub_f32       v25, \v_sc1, v26
    v_mul_f32       v24, s41, v24
    v_mul_f32       v25, s41, v25
    v_exp_f32       v24, v24                    ; p0 in [0, 1]
    v_exp_f32       v25, v25                    ; p1 in [0, 1]
    v_add_f32       v27, v27, v24
    v_add_f32       v27, v27, v25
    v_readfirstlane_b32 \s_m, v26
    v_readfirstlane_b32 \s_l, v27

.Lf3q2_acc_\lbl:
    v_mul_f32       v24, s45, v24               ; w0 = p0 * v_sc0
    v_mul_f32       v25, s47, v25               ; w1 = p1 * v_sc1
    v_cvt_f16_f32   v24, v24
    v_cvt_f16_f32   v25, v25
    v_and_b32       v24, 0xFFFF, v24
    v_lshl_or_b32   v24, v25, 16, v24           ; f16vec2(w0, w1)
    v_dot2_f32_f16  \o0, v24, v28, \o0
    v_dot2_f32_f16  \o1, v24, v29, \o1
    v_dot2_f32_f16  \o2, v24, v30, \o2
    v_dot2_f32_f16  \o3, v24, v31, \o3
.endm

    s_add_u32       s38, s37, 1
    s_cmp_lt_u32    s38, s36
    s_cbranch_scc0  .Lfask3_1t_entry
    s_add_u32       s38, s43, 1
    s_cmp_lt_u32    s38, s24
    s_cbranch_scc0  .Lfask3_1t_entry
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfask3_2t_norb_entry
    ; rel_bias active: if dist0 = t_max - t_begin < 1024, ALL tokens in [t_begin..t_end) have dist < 1024!
    s_sub_u32       s38, s60, s37
    s_cmp_lt_u32    s38, 1024
    s_cbranch_scc0  .Lfask3_1t_entry

    s_setprio       1
.Lfask3_2t_rb_loop:
    ; Load 2 tokens of K, V + (k_sc0,v_sc0,k_sc1,v_sc1) + 6x rel_bias[dist1/dist0] (all hidden in VMEM!)
    s_lshl_b32      s38, s43, 7                 ; t_slot * 128 B
    v_add_nc_u32    v38, s38, v1
    global_load_dword v2, v38, s[2:3]           ; K0
    global_load_dword v4, v38, s[2:3] offset:128 ; K1
    global_load_dword v3, v38, s[4:5]           ; V0
    global_load_dword v5, v38, s[4:5] offset:128 ; V1
    s_lshl_b32      s39, s43, 3                 ; t_slot * 8 B
    s_load_dwordx4  s[44:47], s[6:7], s39       ; (k_sc0, v_sc0, k_sc1, v_sc1)
    s_sub_u32       s54, s60, s37               ; dist0 = t_max - t (>= 1, < 1024)
    s_sub_u32       s54, s54, 1                 ; dist1 = dist0 - 1 (>= 0)
    s_lshl_b32      s54, s54, 2                 ; dist1 * 4 B
    s_add_u32       s55, s54, 4                 ; dist0 * 4 B
    s_load_dword    s48, s[8:9],   s54          ; rb0[dist1] (tok 1)
    s_load_dword    s49, s[8:9],   s55          ; rb0[dist0] (tok 0)
    s_load_dword    s50, s[56:57], s54          ; rb1[dist1] (tok 1)
    s_load_dword    s51, s[56:57], s55          ; rb1[dist0] (tok 0)
    s_load_dword    s52, s[58:59], s54          ; rb2[dist1] (tok 1)
    s_load_dword    s53, s[58:59], s55          ; rb2[dist0] (tok 0)
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode K0 -> v[24:27], K1 -> v[28:31] via 1 KB FP16 LDS LUT
    v_and_b32       v24, 0xFF, v2
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, v2
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, v2
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, v2
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    v_and_b32       v28, 0xFF, v4
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, v4
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, v4
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, v4
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    ; Q·K0 dot while K1 LDS reads finish
    s_waitcnt       lgkmcnt(4)
    v_lshl_or_b32   v24, v25, 16, v24
    v_lshl_or_b32   v25, v27, 16, v26
    v_dot2_f32_f16  v32, v6,  v24, 0
    v_dot2_f32_f16  v32, v7,  v25, v32
    v_dot2_f32_f16  v33, v8,  v24, 0
    v_dot2_f32_f16  v33, v9,  v25, v33
    v_dot2_f32_f16  v34, v10, v24, 0
    v_dot2_f32_f16  v34, v11, v25, v34
    v_mul_f32       v32, s44, v32
    v_mul_f32       v33, s44, v33
    v_mul_f32       v34, s44, v34

    ; Q·K1 dot
    s_waitcnt       lgkmcnt(0)
    v_lshl_or_b32   v28, v29, 16, v28
    v_lshl_or_b32   v29, v31, 16, v30
    v_dot2_f32_f16  v35, v6,  v28, 0
    v_dot2_f32_f16  v35, v7,  v29, v35
    v_dot2_f32_f16  v36, v8,  v28, 0
    v_dot2_f32_f16  v36, v9,  v29, v36
    v_dot2_f32_f16  v37, v10, v28, 0
    v_dot2_f32_f16  v37, v11, v29, v37
    v_mul_f32       v35, s46, v35
    v_mul_f32       v36, s46, v36
    v_mul_f32       v37, s46, v37

    ; Issue ALL 8 V0/V1 LDS reads BEFORE the 6-head zero-LDS DPP reduction
    v_and_b32       v28, 0xFF, v3
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, v3
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, v3
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, v3
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    v_and_b32       v24, 0xFF, v5
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, v5
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, v5
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, v5
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    AUX_WAVE32_SUM3 v32, v33, v34, v38, v39, v2
    AUX_WAVE32_SUM3 v35, v36, v37, v38, v39, v2
    v_add_f32       v32, s49, v32
    v_add_f32       v33, s51, v33
    v_add_f32       v34, s53, v34
    v_add_f32       v35, s48, v35
    v_add_f32       v36, s50, v36
    v_add_f32       v37, s52, v37

    ; Pack (V0[k], V1[k]) into 4 f16vec2 in v[28:31]
    s_waitcnt       lgkmcnt(0)
    v_lshl_or_b32   v28, v24, 16, v28
    v_lshl_or_b32   v29, v25, 16, v29
    v_lshl_or_b32   v30, v26, 16, v30
    v_lshl_or_b32   v31, v27, 16, v31

    FAR3Q_SOFTMAX_HEAD_2T v32, v35, s30, s31, v12, v13, v14, v15, rbh0
    FAR3Q_SOFTMAX_HEAD_2T v33, v36, s32, s33, v16, v17, v18, v19, rbh1
    FAR3Q_SOFTMAX_HEAD_2T v34, v37, s34, s35, v20, v21, v22, v23, rbh2

    s_add_u32       s43, s43, 2
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 2
    s_add_u32       s38, s37, 1
    s_cmp_lt_u32    s38, s36
    s_cbranch_scc0  .Lfask3_2t_done
    s_add_u32       s38, s43, 1
    s_cmp_lt_u32    s38, s24
    s_cbranch_scc1  .Lfask3_2t_rb_loop
    s_branch        .Lfask3_2t_done

.Lfask3_2t_norb_entry:
    s_setprio       1
.Lfask3_2t_loop:
    ; Load 2 tokens of K, V + 1x s_load_dwordx4 for BOTH tokens' (k_sc, v_sc)!
    s_lshl_b32      s38, s43, 7                 ; t_slot * 128 B
    v_add_nc_u32    v38, s38, v1
    global_load_dword v2, v38, s[2:3]           ; K0
    global_load_dword v4, v38, s[2:3] offset:128 ; K1
    global_load_dword v3, v38, s[4:5]           ; V0
    global_load_dword v5, v38, s[4:5] offset:128 ; V1
    s_lshl_b32      s39, s43, 3                 ; t_slot * 8 B
    s_load_dwordx4  s[44:47], s[6:7], s39       ; (k_sc0, v_sc0, k_sc1, v_sc1)
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    ; Decode K0 -> v[24:27], K1 -> v[28:31] via 1 KB FP16 LDS LUT
    v_and_b32       v24, 0xFF, v2
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, v2
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, v2
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, v2
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    v_and_b32       v28, 0xFF, v4
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, v4
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, v4
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, v4
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    ; Q·K0 dot while K1 LDS reads finish!
    s_waitcnt       lgkmcnt(4)
    v_lshl_or_b32   v24, v25, 16, v24
    v_lshl_or_b32   v25, v27, 16, v26
    v_dot2_f32_f16  v32, v6,  v24, 0
    v_dot2_f32_f16  v32, v7,  v25, v32
    v_dot2_f32_f16  v33, v8,  v24, 0
    v_dot2_f32_f16  v33, v9,  v25, v33
    v_dot2_f32_f16  v34, v10, v24, 0
    v_dot2_f32_f16  v34, v11, v25, v34
    v_mul_f32       v32, s44, v32
    v_mul_f32       v33, s44, v33
    v_mul_f32       v34, s44, v34

    ; Q·K1 dot
    s_waitcnt       lgkmcnt(0)
    v_lshl_or_b32   v28, v29, 16, v28
    v_lshl_or_b32   v29, v31, 16, v30
    v_dot2_f32_f16  v35, v6,  v28, 0
    v_dot2_f32_f16  v35, v7,  v29, v35
    v_dot2_f32_f16  v36, v8,  v28, 0
    v_dot2_f32_f16  v36, v9,  v29, v36
    v_dot2_f32_f16  v37, v10, v28, 0
    v_dot2_f32_f16  v37, v11, v29, v37
    v_mul_f32       v35, s46, v35
    v_mul_f32       v36, s46, v36
    v_mul_f32       v37, s46, v37

    ; Issue ALL 8 V0/V1 LDS reads BEFORE the 6-head zero-LDS DPP reduction (100% latency hidden!)
    v_and_b32       v28, 0xFF, v3
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, v3
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, v3
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, v3
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    v_and_b32       v24, 0xFF, v5
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, v5
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, v5
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, v5
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    AUX_WAVE32_SUM3 v32, v33, v34, v38, v39, v2
    AUX_WAVE32_SUM3 v35, v36, v37, v38, v39, v2

    ; Pack (V0[k], V1[k]) into 4 f16vec2 in v[28:31] (ZERO v_cvt_f32_f16!)
    s_waitcnt       lgkmcnt(0)
    v_lshl_or_b32   v28, v24, 16, v28
    v_lshl_or_b32   v29, v25, 16, v29
    v_lshl_or_b32   v30, v26, 16, v30
    v_lshl_or_b32   v31, v27, 16, v31

    FAR3Q_SOFTMAX_HEAD_2T v32, v35, s30, s31, v12, v13, v14, v15, h0
    FAR3Q_SOFTMAX_HEAD_2T v33, v36, s32, s33, v16, v17, v18, v19, h1
    FAR3Q_SOFTMAX_HEAD_2T v34, v37, s34, s35, v20, v21, v22, v23, h2

    s_add_u32       s43, s43, 2
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 2
    s_add_u32       s38, s37, 1
    s_cmp_lt_u32    s38, s36
    s_cbranch_scc0  .Lfask3_2t_done
    s_add_u32       s38, s43, 1
    s_cmp_lt_u32    s38, s24
    s_cbranch_scc1  .Lfask3_2t_loop

.Lfask3_2t_done:
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc0  .Lfask3_store

.Lfask3_1t_entry:
    s_setprio       1
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s60, sk_p0
    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc0  .Lfask3_tail_A

.Lfask3_loop:
    FAR3Q_PREFETCH  v4, v5, 50, 51, s52, s53, s54, s60, sk_pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, sk_a

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc0  .Lfask3_tail_B

    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s60, sk_pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, sk_b

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc1  .Lfask3_loop

.Lfask3_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, sk_ta
    s_branch        .Lfask3_store

.Lfask3_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, sk_tb

.Lfask3_store:
    s_setprio       0
    ; Store partial_out[q0+h, split_id, 0..127] and partial_ml[q0+h, split_id, 0..1] for h = 0,1,2!
    v_lshlrev_b32   v35, 4, v0                  ; lane * 16 B
    s_mul_i32       s38, s28, s25
    s_add_u32       s38, s38, s17               ; flat_split0 = q0 * S_splits + split_id
    s_lshl_b32      s39, s25, 9                 ; head stride in partial_out = S_splits * 512 B
    s_lshl_b32      s40, s38, 9                 ; flat_split0 * 512 B
    s_add_u32       s10, s10, s40
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[12:15], s[10:11]
    s_add_u32       s10, s10, s39
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[16:19], s[10:11]
    s_add_u32       s10, s10, s39
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[20:23], s[10:11]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lfask3_exit
    s_lshl_b32      s39, s25, 3                 ; head stride in partial_ml = S_splits * 8 B
    s_lshl_b32      s40, s38, 3                 ; flat_split0 * 8 B
    s_add_u32       s12, s12, s40
    s_addc_u32      s13, s13, 0
    v_mov_b32       v35, 0
    v_mov_b32       v24, s30
    v_mov_b32       v25, s31
    global_store_dwordx2 v35, v[24:25], s[12:13]
    s_add_u32       s12, s12, s39
    s_addc_u32      s13, s13, 0
    v_mov_b32       v24, s32
    v_mov_b32       v25, s33
    global_store_dwordx2 v35, v[24:25], s[12:13]
    s_add_u32       s12, s12, s39
    s_addc_u32      s13, s13, 0
    v_mov_b32       v24, s34
    v_mov_b32       v25, s35
    global_store_dwordx2 v35, v[24:25], s[12:13]

.Lfask3_exit:
    s_endpgm


; ============================================================================
; 28. flash_attn_swa_gqa_rel_3q_tree
;     WP3 GQA-3 Shared-KV Packed-FP16 Lazy-Softmax Tree-Attention (M <= 16)!
;     IDENTICAL 16 User SGPRs & 40-byte extra_ptr to flash_attn_swa_gqa_rel_tree,
;     dispatched with grid=(8, M, 1) instead of (24, M, 1)!
;     Supports bit-31 FP16 output mode (extra->M | 0x80000000u).
;     Launch: vgprs=40, sgprs=72, user_sgprs=16, lds_bytes=1024, needs_tgid_y=true,
;             grid=(8, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_3q_tree
.p2align 8
.type flash_attn_swa_gqa_rel_3q_tree,@function

flash_attn_swa_gqa_rel_3q_tree:
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_load_dwordx4  s[60:63], s[14:15], 24      ; s[60:61]=tree_mask_ptr, s[62:63]=tree_depth_ptr
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s27, s25, 31                ; out_is_f16
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M

    s_cmp_le_u32    s25, 1
    s_cselect_b32   s26, 0, s17                 ; m
    s_cmp_lt_u32    s26, s25
    s_cbranch_scc0  .Lfat3_exit

    FAR3Q_BUILD_FP16_LUT tr

    ; flat_q0 = m * 24 + kv_head * 3
    s_mul_i32       s28, s26, 24
    s_mul_i32       s38, s16, 3
    s_add_u32       s28, s28, s38
    s_lshl_b32      s29, s28, 9

    ; L10: Defer attention sink merge to FAR3Q_EPILOGUE_STORE (init m=-6.34e29, l=0)
    s_mov_b32       s30, 0xF1000000
    s_mov_b32       s32, 0xF1000000
    s_mov_b32       s34, 0xF1000000
    s_mov_b32       s31, 0
    s_mov_b32       s33, 0
    s_mov_b32       s35, 0

    s_add_u32       s38, s0, s29
    s_addc_u32      s39, s1, 0
    FAR3Q_LOAD_PACK_Q3 38, 39

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B

    ; Load tree_mask[m] (s64) and depth[m] (s65)
    s_or_b32        s38, s60, s61
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lfat3_ld_mask
    s_mov_b32       s64, 2
    s_lshl_b32      s64, s64, s26
    s_sub_u32       s64, s64, 1
    s_branch        .Lfat3_mask_ok
.Lfat3_ld_mask:
    s_lshl_b32      s38, s26, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s64, s[60:61], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s64, s64, s38
    s_and_b32       s64, s64, 0xFFFF
.Lfat3_mask_ok:

    s_or_b32        s66, s62, s63               ; has_tree_depth?
    s_cmp_eq_u32    s66, 0
    s_cbranch_scc0  .Lfat3_ld_depth
    s_mov_b32       s65, s26
    s_branch        .Lfat3_depth_ok
.Lfat3_ld_depth:
    s_lshl_b32      s38, s26, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s65, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s65, s65, s38
    s_and_b32       s65, s65, 0xFFFF
.Lfat3_depth_ok:

    s_cmp_ge_u32    s22, s25
    s_cbranch_scc0  .Lfat3_fin
    s_sub_u32       s67, s22, s25               ; base_seq
    s_add_u32       s36, s67, s65               ; pos_m = base_seq + depth[m]

    s_mov_b32       s37, 0                      ; start_pos
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfat3_full
    s_add_u32       s38, s36, 1
    s_cmp_gt_u32    s38, s23
    s_cbranch_scc0  .Lfat3_full
    s_sub_u32       s37, s38, s23
.Lfat3_full:

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s38, s16, s24
    s_mul_hi_u32    s39, s16, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    s_or_b32        s42, s8, s9
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8,  s8, s40
    s_addc_u32      s9,  s9, 0
    s_add_u32       s56, s8, 4096
    s_addc_u32      s57, s9, 0
    s_add_u32       s58, s56, 4096
    s_addc_u32      s59, s57, 0

    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, fat3_start
    AUX_MOD_U32     s68, s67, s24, s38, v35, v36, fat3_base

    ; Phase 1: Ping-pong prefix KV tokens t in [start_pos .. base_seq - 1]
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat3_tree_phase

    s_setprio       1
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, tr_p0
    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat3_pfx_tail_A

.Lfat3_pfx_loop:
    FAR3Q_PREFETCH  v4, v5, 50, 51, s52, s53, s54, s36, tr_pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tr_a

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat3_pfx_tail_B

    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, tr_pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, tr_b

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc1  .Lfat3_pfx_loop

.Lfat3_pfx_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tr_ta
    s_branch        .Lfat3_tree_phase

.Lfat3_pfx_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, tr_tb

    ; Phase 2: Draft tree tokens j in 0..M-1
.Lfat3_tree_phase:
    s_mov_b32       s69, 0                      ; j = 0..M-1
.Lfat3_tree_loop:
    s_lshr_b32      s38, s64, s69
    s_and_b32       s38, s38, 1
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc1  .Lfat3_tree_next

    s_cmp_eq_u32    s66, 0
    s_cbranch_scc0  .Lfat3_ld_dj
    s_mov_b32       s70, s69
    s_branch        .Lfat3_dj_ok
.Lfat3_ld_dj:
    s_lshl_b32      s38, s69, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s70, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s69, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s70, s70, s38
    s_and_b32       s70, s70, 0xFFFF
.Lfat3_dj_ok:
    s_sub_u32       s40, s65, s70               ; dist = depth[m] - depth[j]
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfat3_tw_ok
    s_cmp_lt_u32    s40, s23
    s_cbranch_scc0  .Lfat3_tree_next
.Lfat3_tw_ok:

    s_add_u32       s37, s68, s69
    s_sub_u32       s38, s37, s24
    s_cmp_ge_u32    s37, s24
    s_cselect_b32   s37, s38, s37
    s_lshl_b32      s38, s37, 7
    v_add_nc_u32    v35, s38, v1
    global_load_dword v2, v35, s[2:3]
    global_load_dword v3, v35, s[4:5]
    s_lshl_b32      s39, s37, 3
    s_load_dwordx2  s[44:45], s[6:7], s39

    s_mov_b32       s46, 0
    s_mov_b32       s47, 0
    s_mov_b32       s48, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfat3_tree_nb
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfat3_tree_nb
    s_lshl_b32      s40, s40, 2
    s_load_dword    s46, s[8:9],   s40
    s_load_dword    s47, s[56:57], s40
    s_load_dword    s48, s[58:59], s40
.Lfat3_tree_nb:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tr_2

.Lfat3_tree_next:
    s_add_u32       s69, s69, 1
    s_cmp_lt_u32    s69, s25
    s_cbranch_scc1  .Lfat3_tree_loop

.Lfat3_fin:
    s_setprio       0
    FAR3Q_EPILOGUE_STORE tr

.Lfat3_exit:
    s_endpgm


; ============================================================================
; 29. qwen3_qknorm_rope_f16_m
;     WP6 DFlash2 Qwen3 per-head FP32 RMSNorm + FP32 half-split RoPE -> FP16 out!
;     Reads FP32[M, H, 128] from in_f32_ptr, computes exact FP32 RMSNorm + RoPE,
;     and writes FP16[M, H, 128] to out_f16_ptr (separate ptr => race-free for any M!).
;
;     User SGPRs (10):
;       s[0:1] = in_f32_ptr  (FP32[M, H, 128])
;       s[2:3] = norm_w_ptr  (BF16[128])
;       s[4:5] = out_f16_ptr (FP16[M, H, 128])
;       s6     = H           (8 for K, 32 for Q)
;       s7     = pos0        (starting position for m=0)
;       s8     = theta_bits  (FP32 10000.0 = 0x461C4000)
;       s9     = M           (>= 1)
;     System SGPRs: s10 = tgid_x (head h), s11 = tgid_y (token m)
;     Launch: vgprs=24, sgprs=24, user_sgprs=10, lds_bytes=0, needs_tgid_y=true,
;             grid=(H, M, 1), block=(32, 1, 1)
; ============================================================================
.globl qwen3_qknorm_rope_f16_m
.p2align 8
.type qwen3_qknorm_rope_f16_m,@function

qwen3_qknorm_rope_f16_m:
    s_cmp_le_u32    s9, 1
    s_cselect_b32   s12, 0, s11                 ; m
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lqr16_exit

    ; Base ptrs for (m, h): in += ((m*H)+h)*512 B, out += ((m*H)+h)*256 B
    s_mul_i32       s13, s12, s6
    s_add_u32       s13, s13, s10
    s_lshl_b32      s14, s13, 9
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s14, s13, 8
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0

    v_lshlrev_b32   v1, 2, v0                   ; i * 4 B (FP32)
    v_lshlrev_b32   v2, 1, v0                   ; i * 2 B (BF16/FP16)
    global_load_dword  v4,  v1, s[0:1] offset:0
    global_load_dword  v5,  v1, s[0:1] offset:128
    global_load_dword  v6,  v1, s[0:1] offset:256
    global_load_dword  v7,  v1, s[0:1] offset:384
    global_load_ushort v8,  v2, s[2:3] offset:0
    global_load_ushort v9,  v2, s[2:3] offset:64
    global_load_ushort v10, v2, s[2:3] offset:128
    global_load_ushort v11, v2, s[2:3] offset:192
    s_waitcnt       vmcnt(0)

    v_mul_f32       v12, v4, v4
    v_fma_f32       v12, v5, v5, v12
    v_fma_f32       v12, v6, v6, v12
    v_fma_f32       v12, v7, v7, v12
    AUX_WAVE32_SUM  v12, v13
    v_mul_f32       v12, 0x3C000000, v12        ; / 128.0
    v_add_f32       v12, 0x358637BD, v12        ; + 1e-6
    v_rsq_f32       v12, v12

    v_lshlrev_b32   v8,  16, v8
    v_lshlrev_b32   v9,  16, v9
    v_lshlrev_b32   v10, 16, v10
    v_lshlrev_b32   v11, 16, v11
    v_mul_f32       v4, v4, v12
    v_mul_f32       v5, v5, v12
    v_mul_f32       v6, v6, v12
    v_mul_f32       v7, v7, v12
    v_mul_f32       v4, v4, v8
    v_mul_f32       v5, v5, v9
    v_mul_f32       v6, v6, v10
    v_mul_f32       v7, v7, v11

    s_add_u32       s15, s7, s12                ; pos = pos0 + m
    v_cvt_f32_u32   v13, s15
    v_mul_f32       v13, 0x3E22F983, v13        ; pos / (2*pi)
    v_log_f32       v14, s8                     ; log2(theta)
    v_mul_f32       v14, 0xBC800000, v14        ; -log2(theta) / 64.0

    ; Pair 0: j = i (0..31)
    v_cvt_f32_u32   v15, v0
    v_mul_f32       v15, v15, v14
    v_exp_f32       v15, v15
    v_mul_f32       v15, v13, v15
    v_cos_f32       v16, v15
    v_sin_f32       v17, v15
    v_mul_f32       v18, v4, v16
    v_fma_f32       v18, -v6, v17, v18
    v_mul_f32       v19, v6, v16
    v_fma_f32       v19, v4, v17, v19

    ; Pair 1: j = i + 32 (32..63)
    v_add_nc_u32    v15, 32, v0
    v_cvt_f32_u32   v15, v15
    v_mul_f32       v15, v15, v14
    v_exp_f32       v15, v15
    v_mul_f32       v15, v13, v15
    v_cos_f32       v16, v15
    v_sin_f32       v17, v15
    v_mul_f32       v20, v5, v16
    v_fma_f32       v20, -v7, v17, v20
    v_mul_f32       v21, v7, v16
    v_fma_f32       v21, v5, v17, v21

    ; Convert exact FP32 outputs -> FP16 and store to out_f16_ptr!
    v_cvt_f16_f32   v18, v18
    v_cvt_f16_f32   v20, v20
    v_cvt_f16_f32   v19, v19
    v_cvt_f16_f32   v21, v21
    global_store_short v2, v18, s[4:5] offset:0
    global_store_short v2, v20, s[4:5] offset:64
    global_store_short v2, v19, s[4:5] offset:128
    global_store_short v2, v21, s[4:5] offset:192

.Lqr16_exit:
    s_endpgm


; ============================================================================
; 30. l2clip_rel_bias_proj_m
;     4-Wave 8-Row/Wave Ping-Pong Fused L2Clip(8.0) + LogScale + RelBias Proj:
;       - 4 waves/WG (block=128) x 8 rows/wave = 32 rows (mh0..mh0+31) x 32 cols/WG!
;       - 32x fewer WGs (3,072 vs 98,304 @ M=128), 8x weight reuse in registers +
;         4x L1D reuse across WG = 32x total reuse of 32 KB BF16[16, 1024] proj!
;       - Ping-pong 4x4 VMEM overlap (zero mid-loop vmcnt(0) stalls!), 1x div &
;         log_scale per 8 rows (24*M is always a multiple of 8).
;       - Keeps EXACT grid_y = (rel_len + 31) / 32 (Retained-IB compatible!).
;
;     User SGPRs (12):
;       s[0:1] = rel_q_ptr  (FP32[M, 24, 16], read-only!)
;       s[2:3] = scale_ptr  (BF16[24, 16], ignored if !(flags & 1))
;       s[4:5] = proj_ptr   (BF16[16, 1024])
;       s[6:7] = out_ptr    (FP32[M, 24, 1024])
;       s8     = M          (>= 1)
;       s9     = rel_extent (1024)
;       s10    = pos0       (starting position for m=0)
;       s11    = flags      (1=has_scale, 4=log_scale)
;     System SGPRs: s12 = tgid_x (0..(24*M+31)/32 - 1), s13 = tgid_y (d_tile 0..31)
;     Launch: vgprs=28, sgprs=48, user_sgprs=12, lds_bytes=0, needs_tgid_y=true,
;             grid=((24 * M + 31) / 32, (rel_extent + 31) / 32, 1), block=(128, 1, 1)
; ============================================================================
.macro CRB_COMPUTE4 vbase, k0
    .irp kk, 0,1,2,3
        v_lshlrev_b32   v[\vbase+\kk], 16, v[\vbase+\kk]
        .irp r, 0,1,2,3,4,5,6,7
            v_readlane_b32 s[16+\r], v[20+\r], (\k0 + \kk)
        .endr
        .irp r, 0,1,2,3,4,5,6,7
            v_fma_f32   v[12+\r], s[16+\r], v[\vbase+\kk], v[12+\r]
        .endr
    .endr
.endm

.globl l2clip_rel_bias_proj_m
.p2align 8
.type l2clip_rel_bias_proj_m,@function

l2clip_rel_bias_proj_m:
    ; S1 U05: user_sgprs=14 (s[12:13]=tree_depth_ptr, s14=tgid_x, s15=tgid_y), 4x32-col loop per WG!
    ; Split thread id (0..127) -> wave_id (s34 in 0..3) & lane (v0 in 0..31)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s34, v2
    v_and_b32       v0, 31, v0

    ; mh_base = (tgid_x * 4 + wave_id) * 8; since 24*M is a multiple of 8, all 8 rows share token m!
    s_lshl_b32      s32, s14, 2
    s_add_u32       s32, s32, s34
    s_lshl_b32      s32, s32, 3                 ; mh_base
    s_mul_i32       s33, s8, 24                 ; total_mh = 24 * M
    s_cmp_lt_u32    s32, s33
    s_cbranch_scc0  .Lcrb_exit

    ; Decompose mh_base -> m (s34), h0 (s35 in {0, 8, 16})
    s_cmp_le_u32    s8, 1
    s_cbranch_scc0  .Lcrb_div
    s_mov_b32       s34, 0
    s_mov_b32       s35, s32
    s_branch        .Lcrb_dec
.Lcrb_div:
    s_mov_b32       s36, 24
    AUX_DIV_U32     s34, s32, s36, s37, v2, v3, crb_div
    s_mul_i32       s37, s34, 24
    s_sub_u32       s35, s32, s37
.Lcrb_dec:

    ; Compute shared log_scale (s36) once for all 8 rows of token m (supports tree_depth_ptr in s[12:13]!)
    s_mov_b32       s36, 0x3F800000             ; 1.0f
    s_bitcmp1_b32   s11, 2
    s_cbranch_scc0  .Lcrb_nolog
    s_or_b32        s37, s12, s13
    s_cmp_eq_u32    s37, 0
    s_cbranch_scc1  .Lcrb_lin_pos
    ; tree_depth_ptr is uint16_t[M]: aligned 32-bit scalar load + extract lo/hi 16 bits
    s_lshr_b32      s37, s34, 1
    s_lshl_b32      s37, s37, 2
    s_load_dword    s37, s[12:13], s37
    s_waitcnt       lgkmcnt(0)
    s_bitcmp1_b32   s34, 0
    s_cbranch_scc0  .Lcrb_td_lo
    s_lshr_b32      s37, s37, 16
    s_branch        .Lcrb_td_add
.Lcrb_td_lo:
    s_and_b32       s37, s37, 0xFFFF
.Lcrb_td_add:
    s_add_u32       s37, s10, s37
    s_branch        .Lcrb_pos_done
.Lcrb_lin_pos:
    s_add_u32       s37, s10, s34
.Lcrb_pos_done:
    s_add_u32       s37, s37, 1
    v_cvt_f32_u32   v2, s37
    v_mul_f32       v2, 0x39000000, v2          ; * (1 / 8192)
    v_max_f32       v2, 1.0, v2
    v_log_f32       v2, v2
    v_mul_f32       v2, 0x3F317218, v2          ; * ln(2)
    v_fma_f32       v2, 0x3DCCCCCD, v2, 1.0     ; 1.0 + 0.1 * ln(...)
    v_readfirstlane_b32 s36, v2
.Lcrb_nolog:

    ; Step 1: Load 8 rows of rel_q[mh_base+0..7, 0..15] into v[20:27] (+ scale into v[12:19])
    .irp r, 0,1,2,3,4,5,6,7
        v_mov_b32   v[20+\r], 0
    .endr
    s_lshl_b32      s37, s32, 6                 ; mh_base * 64 B
    s_add_u32       s0, s0, s37
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s37, s35, 5                 ; h0 * 32 B
    s_add_u32       s2, s2, s37
    s_addc_u32      s3, s3, 0

    v_cmp_gt_u32    vcc_lo, 16, v0
    s_and_saveexec_b32 s37, vcc_lo
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 B
    .irp r, 0,1,2,3,4,5,6,7
        global_load_dword v[20+\r], v2, s[0:1] offset:(\r * 64)
    .endr
    s_bitcmp1_b32   s11, 0
    s_cbranch_scc0  .Lcrb_ns
    v_lshlrev_b32   v3, 1, v0                   ; lane * 2 B
    .irp r, 0,1,2,3,4,5,6,7
        global_load_ushort v[12+\r], v3, s[2:3] offset:(\r * 32)
    .endr
    s_waitcnt       vmcnt(0)
    .irp r, 0,1,2,3,4,5,6,7
        v_lshlrev_b32 v[12+\r], 16, v[12+\r]
        v_mul_f32     v[20+\r], v[20+\r], v[12+\r]
    .endr
    s_branch        .Lcrb_sq
.Lcrb_ns:
    s_waitcnt       vmcnt(0)
.Lcrb_sq:
    s_or_b32        exec_lo, exec_lo, s37

    ; L2Clip(8.0) * log_sc for all 8 rows in parallel (lanes 16..31 hold 0.0f)
    .irp r, 0,1,2,3,4,5,6,7
        v_mul_f32       v2, v[20+\r], v[20+\r]
        AUX_WAVE32_SUM  v2, v3
        v_sqrt_f32      v2, v2
        v_add_f32       v2, 0x358637BD, v2      ; + 1e-6
        v_rcp_f32       v2, v2
        v_mul_f32       v2, 0x41000000, v2      ; 8.0 / (norm + 1e-6)
        v_min_f32       v2, 1.0, v2
        v_mul_f32       v2, s36, v2             ; * log_sc
        v_mul_f32       v[20+\r], v[20+\r], v2
    .endr

    ; Step 2: Loop up to 4 x 32-col tiles per WG (d_chunk = tgid_y * 128 .. min(+128, rel_extent))
    s_mul_i32       s36, s32, s9
    s_mul_hi_u32    s37, s32, s9
    s_lshl_b64      s[36:37], s[36:37], 2       ; mh_base * rel_extent * 4 B (64-bit safe)
    s_add_u32       s6, s6, s36
    s_addc_u32      s7, s7, s37
    s_lshl_b32      s38, s9, 1                  ; proj row stride = rel_extent * 2 B
    s_lshl_b32      s39, s9, 2                  ; out  row stride = rel_extent * 4 B

    s_lshl_b32      s40, s15, 7                 ; d_base = tgid_y * 128
    s_add_u32       s41, s40, 128
    s_min_u32       s41, s41, s9                ; d_end  = min(d_base + 128, rel_extent)
    s_cmp_lt_u32    s40, s41
    s_cbranch_scc0  .Lcrb_exit

.Lcrb_col_loop:
    v_add_nc_u32    v1, s40, v0                 ; dist d
    v_cmp_lt_u32    vcc_lo, v1, s41
    s_and_saveexec_b32 s42, vcc_lo
    s_cbranch_execz .Lcrb_col_next

    .irp r, 0,1,2,3,4,5,6,7
        v_mov_b32   v[12+\r], 0
    .endr

    ; Ping-pong 4x4 BF16 projection across 8 rows (ZERO mid-loop vmcnt(0) stalls!)
    v_lshlrev_b32   v2, 1, v1                   ; d * 2 B

    .irp kk, 0,1,2,3
        global_load_ushort v[4+\kk], v2, s[4:5]
        v_add_nc_u32 v2, s38, v2
    .endr
    .irp kk, 0,1,2,3
        global_load_ushort v[8+\kk], v2, s[4:5]
        v_add_nc_u32 v2, s38, v2
    .endr
    s_waitcnt       vmcnt(4)
    CRB_COMPUTE4    4, 0

    .irp kk, 0,1,2,3
        global_load_ushort v[4+\kk], v2, s[4:5]
        v_add_nc_u32 v2, s38, v2
    .endr
    s_waitcnt       vmcnt(4)
    CRB_COMPUTE4    8, 4

    .irp kk, 0,1,2,3
        global_load_ushort v[8+\kk], v2, s[4:5]
        .if \kk < 3
            v_add_nc_u32 v2, s38, v2
        .endif
    .endr
    s_waitcnt       vmcnt(4)
    CRB_COMPUTE4    4, 8

    s_waitcnt       vmcnt(0)
    CRB_COMPUTE4    8, 12

    ; Step 3: Coalesced store of all 8 rows to out[(mh_base + 0..7) * rel_extent + d]
    s_mov_b32       s44, s6
    s_mov_b32       s45, s7
    v_lshlrev_b32   v2, 2, v1                   ; d * 4 B
    .irp r, 0,1,2,3,4,5,6,7
        global_store_dword v2, v[12+\r], s[44:45]
        .if \r < 7
            s_add_u32  s44, s44, s39
            s_addc_u32 s45, s45, 0
        .endif
    .endr

.Lcrb_col_next:
    s_or_b32        exec_lo, exec_lo, s42
    s_add_u32       s40, s40, 32
    s_cmp_lt_u32    s40, s41
    s_cbranch_scc1  .Lcrb_col_loop

.Lcrb_exit:
    s_endpgm


; ============================================================================
; 31. sconv4_static_res_m
;     P1 Micro-Fusion: sconv4_static_m + fused in-place residual_add_f32!
;       res_io[m, c] += (conv[m, c] + x[m, c]) / sqrt(5)
;       state[0..2, c] updated in-place to [x_{M-3}, x_{M-2}, x_{M-1}].
;     Eliminates ~80 residual_add_f32 dispatches + barriers per token!
;
;     User SGPRs (10) — identical ABI to sconv4_static_m:
;       s[0:1] = x_ptr      (FP32[M, D], MUST NOT alias res_io_ptr!)
;       s[2:3] = w_ptr      (BF16[D, 4])
;       s[4:5] = state_ptr  (FP32[3, D], updated in-place)
;       s[6:7] = res_io_ptr (FP32[M, D], read-modify-write +=)
;       s8     = D          (2304)
;       s9     = M          (>= 1)
;     System SGPR: s10 = tgid_x
;     Launch: vgprs=24, sgprs=32, user_sgprs=10, lds_bytes=0, needs_tgid_y=false,
;             grid=((D + 31) / 32, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl sconv4_static_res_m
.p2align 8
.type sconv4_static_res_m,@function

sconv4_static_res_m:
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lsc4r_exit
    s_lshl_b32      s11, s10, 5
    v_add_nc_u32    v1, s11, v0
    v_cmp_lt_u32    vcc_lo, v1, s8
    s_and_saveexec_b32 s12, vcc_lo
    s_cbranch_execz .Lsc4r_exit

    v_lshlrev_b32   v2, 3, v1
    global_load_dwordx2 v[4:5], v2, s[2:3]

    s_lshl_b32      s13, s8, 2                  ; D * 4 B
    v_lshlrev_b32   v3, 2, v1                   ; c * 4 B
    global_load_dword v8,  v3, s[4:5]
    v_add_nc_u32    v2, s13, v3
    global_load_dword v9,  v2, s[4:5]
    v_add_nc_u32    v2, s13, v2
    global_load_dword v10, v2, s[4:5]
    global_load_dword v13, v3, s[0:1]           ; prefetch x[0, c]
    global_load_dword v15, v3, s[6:7]           ; prefetch res_io[0, c]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Lsc4r_p0_wait0
    v_add_nc_u32    v20, s13, v3
    global_load_dword v16, v20, s[0:1]          ; stage-1 prefetch x[1, c]
    global_load_dword v17, v20, s[6:7]          ; stage-1 prefetch res_io[1, c]
    s_waitcnt       vmcnt(2)
    s_branch        .Lsc4r_p0_ready
.Lsc4r_p0_wait0:
    s_waitcnt       vmcnt(0)
.Lsc4r_p0_ready:
    v_and_b32       v7, 0xFFFF0000, v5
    v_lshlrev_b32   v6, 16, v5
    v_and_b32       v5, 0xFFFF0000, v4
    v_lshlrev_b32   v4, 16, v4

    s_mov_b32       s14, 0x3EE4F92E             ; 1 / sqrt(5)
    s_mov_b32       s15, 0                      ; m = 0..M-1
    v_mov_b32       v12, v3

.Lsc4r_loop:
    s_setprio       1
    v_mul_f32       v14, v4, v8
    v_fma_f32       v14, v5, v9,  v14
    v_fma_f32       v14, v6, v10, v14
    v_fma_f32       v14, v7, v13, v14
    v_add_f32       v14, v14, v13
    v_fma_f32       v14, s14, v14, v15          ; res_io + (conv + x) / sqrt(5)
    v_mov_b32       v8,  v9
    v_mov_b32       v9,  v10
    v_mov_b32       v10, v13
    s_setprio       0
    global_store_dword v12, v14, s[6:7]
    v_add_nc_u32    v12, s13, v12
    s_add_u32       s15, s15, 1
    s_cmp_lt_u32    s15, s9
    s_cbranch_scc0  .Lsc4r_done

    s_add_u32       s16, s15, 1
    s_cmp_lt_u32    s16, s9
    s_cbranch_scc0  .Lsc4r_last
    v_add_nc_u32    v20, s13, v12
    s_bitcmp1_b32   s15, 0                      ; s15 odd -> A (v16,v17) ready, prefetch B (v18,v19)
    s_cbranch_scc0  .Lsc4r_even_pf
    global_load_dword v18, v20, s[0:1]
    global_load_dword v19, v20, s[6:7]
    s_waitcnt       vmcnt(2)
    v_mov_b32       v13, v16
    v_mov_b32       v15, v17
    s_branch        .Lsc4r_loop
.Lsc4r_even_pf:
    global_load_dword v16, v20, s[0:1]
    global_load_dword v17, v20, s[6:7]
    s_waitcnt       vmcnt(2)
    v_mov_b32       v13, v18
    v_mov_b32       v15, v19
    s_branch        .Lsc4r_loop
.Lsc4r_last:
    s_waitcnt       vmcnt(0)
    s_bitcmp1_b32   s15, 0
    s_cbranch_scc0  .Lsc4r_last_even
    v_mov_b32       v13, v16
    v_mov_b32       v15, v17
    s_branch        .Lsc4r_loop
.Lsc4r_last_even:
    v_mov_b32       v13, v18
    v_mov_b32       v15, v19
    s_branch        .Lsc4r_loop
.Lsc4r_done:

    global_store_dword v3, v8, s[4:5]
    v_add_nc_u32    v2, s13, v3
    global_store_dword v2, v9, s[4:5]
    v_add_nc_u32    v2, s13, v2
    global_store_dword v2, v10, s[4:5]

.Lsc4r_exit:
    s_endpgm


; ============================================================================
; Cooperative 8-Wave Bc=8 LDS-Tiled KV Decode & Attention Macro (lds_bytes=5632)
;   LDS layout:
;     [0 .. 1023]    : 256-entry FP8->FP16 LUT (32-bit zero-extended slots, matches FAR3Q_COMPUTE)
;     [1024 .. 3071] : K_tile[8][128] packed f16vec2 x2 (256 B/tok, 8 B/lane, conflict-free)
;     [3072 .. 5119] : V_tile[8][128] packed f16vec2 x2 (256 B/tok, 8 B/lane, conflict-free)
;     [5120 .. 5183] : scales[8] = (k_sc, v_sc) FP32 pairs (64 B)
;   All 8 waves cooperate on KV load/decode + barriers; active waves compute 4 pairs (b=0,2,4,6)
;   using conflict-free ds_read_b64 + v_perm_b32 + v_dot2_f32_f16 + overlapped rel_bias!
; ============================================================================
.macro FAR3Q_COOP8_PREFETCH s_wid, s_slot_blk
    s_add_u32       s38, \s_slot_blk, \s_wid
    s_sub_u32       s39, s38, s24
    s_cmp_ge_u32    s38, s24
    s_cselect_b32   s38, s39, s38
    s_lshl_b32      s39, s38, 7
    v_lshlrev_b32   v38, 2, v0
    v_add_nc_u32    v38, s39, v38
    global_load_dword v1,  v38, s[2:3]          ; prefetch K[w] into v1
    global_load_dword v39, v38, s[4:5]          ; prefetch V[w] into v39
.endm

.macro FAR3Q_COOP8_TILE s_wid, s_active, s_tblk, s_tbegin, s_slot_blk, s_pos_m, s_b, s_perm_lo, s_perm_hi, lbl
    ; 1. Issue current tile's (k_sc[w], v_sc[w]) SMEM load + wait for already-prefetched (v1=K[w], v39=V[w])!
    s_add_u32       s38, \s_slot_blk, \s_wid
    s_sub_u32       s39, s38, s24
    s_cmp_ge_u32    s38, s24
    s_cselect_b32   s38, s39, s38               ; slot_w in [0, max_seq)
    s_lshl_b32      s39, s38, 3                 ; slot_w * 8 B
    s_load_dwordx2  s[44:45], s[6:7], s39       ; (k_sc[w], v_sc[w]) — overlapped with LUT decode!
    s_waitcnt       vmcnt(0)                    ; 0-cycle hit on tiles 1..N (overlapped behind prev tile!)

    ; Decode 4 K FP8 bytes (v1) -> v[24:27] and 4 V FP8 bytes (v39) -> v[28:31] via LDS[0..1023]
    v_and_b32       v24, 0xFF, v1
    v_lshlrev_b32   v24, 2, v24
    ds_read_b32     v24, v24
    v_lshrrev_b32   v25, 6, v1
    v_and_b32       v25, 0x3FC, v25
    ds_read_b32     v25, v25
    v_lshrrev_b32   v26, 14, v1
    v_and_b32       v26, 0x3FC, v26
    ds_read_b32     v26, v26
    v_lshrrev_b32   v27, 22, v1
    v_and_b32       v27, 0x3FC, v27
    ds_read_b32     v27, v27

    v_and_b32       v28, 0xFF, v39
    v_lshlrev_b32   v28, 2, v28
    ds_read_b32     v28, v28
    v_lshrrev_b32   v29, 6, v39
    v_and_b32       v29, 0x3FC, v29
    ds_read_b32     v29, v29
    v_lshrrev_b32   v30, 14, v39
    v_and_b32       v30, 0x3FC, v30
    ds_read_b32     v30, v30
    v_lshrrev_b32   v31, 22, v39
    v_and_b32       v31, 0x3FC, v31
    ds_read_b32     v31, v31

    s_waitcnt       lgkmcnt(4)
    v_lshl_or_b32   v24, v25, 16, v24
    v_lshl_or_b32   v25, v27, 16, v26
    s_lshl_b32      s38, \s_wid, 8              ; w * 256 B
    v_lshlrev_b32   v38, 3, v0                  ; lane * 8 B
    v_add_nc_u32    v38, s38, v38               ; w * 256 + lane * 8
    ds_write_b64    v38, v[24:25] offset:1024

    s_waitcnt       lgkmcnt(0)
    v_lshl_or_b32   v28, v29, 16, v28
    v_lshl_or_b32   v29, v31, 16, v30
    ds_write_b64    v38, v[28:29] offset:3072

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s38, vcc_lo
    s_lshl_b32      s39, \s_wid, 3              ; w * 8 B
    v_mov_b32       v38, s39
    v_mov_b32       v24, s44
    v_mov_b32       v25, s45
    ds_write_b64    v38, v[24:25] offset:5120
    s_mov_b32       exec_lo, s38
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 1b. P2 L10: Software-pipelined VMEM prefetch of PREVIOUS 8-token tile (reverse K-order) BEFORE compute!
    s_sub_u32       s38, \s_tblk, \s_tbegin
    s_cmp_ge_u32    s38, 8
    s_cbranch_scc0  .Lcoop8_nopf_\lbl
    s_sub_u32       s38, \s_slot_blk, 8
    s_add_u32       s39, s38, s24
    s_cmp_ge_u32    \s_slot_blk, 8
    s_cselect_b32   s38, s38, s39               ; prev_slot_blk in [0, max_seq)
    s_add_u32       s38, s38, \s_wid
    s_sub_u32       s39, s38, s24
    s_cmp_ge_u32    s38, s24
    s_cselect_b32   s38, s39, s38               ; prev_slot_w in [0, max_seq)
    s_lshl_b32      s39, s38, 7
    v_lshlrev_b32   v38, 2, v0
    v_add_nc_u32    v38, s39, v38
    global_load_dword v1,  v38, s[2:3]          ; overlapped prev K[w]
    global_load_dword v39, v38, s[4:5]          ; overlapped prev V[w]
.Lcoop8_nopf_\lbl:

    ; 2. Active waves consume all 4 pairs (b = 0, 2, 4, 6) from conflict-free LDS
    s_cmp_eq_u32    \s_active, 0
    s_cbranch_scc1  .Lcoop8_end_\lbl

    s_mov_b32       \s_b, 0
.Lcoop8_pair_\lbl:
    ; Broadcast (k_sc0, v_sc0, k_sc1, v_sc1) from LDS[5120 + b*8]
    s_lshl_b32      s38, \s_b, 3
    v_mov_b32       v38, s38
    ds_read_b128    v[24:27], v38 offset:5120

    ; Load K[b] -> v[2:3] and K[b+1] -> v[4:5] (conflict-free ds_read_b64)
    s_lshl_b32      s38, \s_b, 8                ; b * 256 B
    v_lshlrev_b32   v38, 3, v0                  ; lane * 8 B
    v_add_nc_u32    v38, s38, v38               ; b * 256 + lane * 8
    ds_read_b64     v[2:3], v38 offset:1024
    ds_read_b64     v[4:5], v38 offset:1280

    ; Overlapped rel_bias loads (when s42 != 0)
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lcoop8_norb_ld_\lbl
    s_add_u32       s39, \s_tblk, \s_b          ; t0 = t_blk + b
    s_sub_u32       s54, \s_pos_m, s39          ; dist0 = pos_m - t0 (>= 1)
    s_cmp_lt_u32    s54, 1024
    s_cbranch_scc0  .Lcoop8_rb_hi_\lbl
    s_sub_u32       s54, s54, 1                 ; dist1 = dist0 - 1
    s_lshl_b32      s54, s54, 2                 ; dist1 * 4 B
    s_add_u32       s55, s54, 4                 ; dist0 * 4 B
    s_load_dword    s48, s[8:9],   s54          ; rb0[dist1]
    s_load_dword    s49, s[8:9],   s55          ; rb0[dist0]
    s_load_dword    s50, s[56:57], s54          ; rb1[dist1]
    s_load_dword    s51, s[56:57], s55          ; rb1[dist0]
    s_load_dword    s52, s[58:59], s54          ; rb2[dist1]
    s_load_dword    s53, s[58:59], s55          ; rb2[dist0]
    s_branch        .Lcoop8_norb_ld_\lbl
.Lcoop8_rb_hi_\lbl:
    s_mov_b32       s48, 0
    s_mov_b32       s49, 0
    s_mov_b32       s50, 0
    s_mov_b32       s51, 0
    s_mov_b32       s52, 0
    s_mov_b32       s53, 0
    s_cmp_eq_u32    s54, 1024                   ; rare boundary: dist0==1024, dist1==1023
    s_cbranch_scc0  .Lcoop8_norb_ld_\lbl
    s_mov_b32       s54, 4092                   ; 1023 * 4 B
    s_load_dword    s48, s[8:9],   s54
    s_load_dword    s50, s[56:57], s54
    s_load_dword    s52, s[58:59], s54
.Lcoop8_norb_ld_\lbl:
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s44, v24
    v_readfirstlane_b32 s45, v25
    v_readfirstlane_b32 s46, v26
    v_readfirstlane_b32 s47, v27

    ; Q·K[b] and Q·K[b+1] via packed FP16 v_dot2_f32_f16
    v_dot2_f32_f16  v32, v6,  v2, 0
    v_dot2_f32_f16  v32, v7,  v3, v32
    v_dot2_f32_f16  v33, v8,  v2, 0
    v_dot2_f32_f16  v33, v9,  v3, v33
    v_dot2_f32_f16  v34, v10, v2, 0
    v_dot2_f32_f16  v34, v11, v3, v34
    v_mul_f32       v32, s44, v32
    v_mul_f32       v33, s44, v33
    v_mul_f32       v34, s44, v34

    v_dot2_f32_f16  v35, v6,  v4, 0
    v_dot2_f32_f16  v35, v7,  v5, v35
    v_dot2_f32_f16  v36, v8,  v4, 0
    v_dot2_f32_f16  v36, v9,  v5, v36
    v_dot2_f32_f16  v37, v10, v4, 0
    v_dot2_f32_f16  v37, v11, v5, v37
    v_mul_f32       v35, s46, v35
    v_mul_f32       v36, s46, v36
    v_mul_f32       v37, s46, v37

    ; Issue V[b] & V[b+1] LDS reads BEFORE 6-head DPP reduction (100% latency hidden!)
    ds_read_b64     v[2:3], v38 offset:3072
    ds_read_b64     v[4:5], v38 offset:3328

    AUX_WAVE32_SUM3 v32, v33, v34, v24, v25, v26
    AUX_WAVE32_SUM3 v35, v36, v37, v24, v25, v26
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lcoop8_norb_add_\lbl
    v_add_f32       v32, s49, v32
    v_add_f32       v33, s51, v33
    v_add_f32       v34, s53, v34
    v_add_f32       v35, s48, v35
    v_add_f32       v36, s50, v36
    v_add_f32       v37, s52, v37
.Lcoop8_norb_add_\lbl:
    s_waitcnt       lgkmcnt(0)
    ; Transpose V[b] (v[2:3]) & V[b+1] (v[4:5]) into 4 f16vec2 pairs (V0[k], V1[k]) in v[28:31]
    v_perm_b32      v28, v4, v2, \s_perm_lo
    v_perm_b32      v29, v4, v2, \s_perm_hi
    v_perm_b32      v30, v5, v3, \s_perm_lo
    v_perm_b32      v31, v5, v3, \s_perm_hi

    FAR3Q_SOFTMAX_HEAD_2T v32, v35, s30, s31, v12, v13, v14, v15, \lbl\()_h0
    FAR3Q_SOFTMAX_HEAD_2T v33, v36, s32, s33, v16, v17, v18, v19, \lbl\()_h1
    FAR3Q_SOFTMAX_HEAD_2T v34, v37, s34, s35, v20, v21, v22, v23, \lbl\()_h2

    s_add_u32       \s_b, \s_b, 2
    s_cmp_lt_u32    \s_b, 8
    s_cbranch_scc1  .Lcoop8_pair_\lbl

.Lcoop8_end_\lbl:
    s_barrier
.endm


.macro FTSK_TREE_NEXT_PREFETCH kv_k, kv_v, s_sc0, s_sc1, s_rb0, s_rb1, s_rb2, done_lbl, lbl
.Lftsk_nxt_\lbl:
    s_ff1_i32_b64   s75, s[76:77]               ; lowest set bit (0..63), or -1 if empty
    s_cmp_lt_u32    s75, s25                    ; j < M? (also false when s75 == -1!)
    s_cbranch_scc0  \done_lbl
    s_sub_u32       s38, s76, 1
    s_subb_u32      s39, s77, 0
    s_and_b32       s76, s76, s38
    s_and_b32       s77, s77, s39

    ; depth[j] -> s73
    s_or_b32        s38, s62, s63
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lftsk_ld_dj_\lbl
    s_mov_b32       s73, s75
    s_branch        .Lftsk_dj_ok_\lbl
.Lftsk_ld_dj_\lbl:
    s_lshl_b32      s38, s75, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s73, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s75, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s73, s73, s38
    s_and_b32       s73, s73, 0xFFFF
.Lftsk_dj_ok_\lbl:
    s_sub_u32       s40, s65, s73               ; dist = depth[m] - depth[j]
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lftsk_tw_ok_\lbl
    s_cmp_lt_u32    s40, s23
    s_cbranch_scc0  .Lftsk_nxt_\lbl             ; out of SWA window -> skip to next set bit!
.Lftsk_tw_ok_\lbl:
    s_add_u32       s37, s68, s75
    s_sub_u32       s38, s37, s24
    s_cmp_ge_u32    s37, s24
    s_cselect_b32   s37, s38, s37
    s_lshl_b32      s38, s37, 7
    v_add_nc_u32    v35, s38, v1
    global_load_dword \kv_k, v35, s[2:3]
    global_load_dword \kv_v, v35, s[4:5]
    s_lshl_b32      s39, s37, 3
    s_load_dwordx2  s[\s_sc0:\s_sc1], s[6:7], s39
    s_mov_b32       \s_rb0, 0
    s_mov_b32       \s_rb1, 0
    s_mov_b32       \s_rb2, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lftsk_nb_\lbl
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lftsk_nb_\lbl
    s_lshl_b32      s40, s40, 2
    s_load_dword    \s_rb0, s[8:9],   s40
    s_load_dword    \s_rb1, s[56:57], s40
    s_load_dword    \s_rb2, s[58:59], s40
.Lftsk_nb_\lbl:
.endm


; ============================================================================
; 32. flash_attn_swa_gqa_rel_3q_tree_splitk
;     Shared-Prefix 8-Wave Bc=8 Cooperative LDS Split-K GQA-3 Tree-Attention!
;     Handles BOTH SWA (window=1024) AND Full-Attn (window=0) for M=1..16:
;       - 8 waves/WG = 8 tree nodes (m0..m0+7) sharing ONE cooperative Bc=8 decoded
;         packed-FP16 KV tile in LDS -> 4-8x less prefix KV DRAM bandwidth!
;       - Split 0 also finishes each node's tiny SWA left fringe (< M tokens) and
;         Phase 2 intra-tree ancestors/self (tree_mask + tree_depth + rel_bias).
;       - Writes partial_out[m, q_head, split_id, 128] & partial_ml[m, q_head, split_id, 2]
;         for batched flash_attn_rel_merge_splitk (grid=(24, M, 1))!
;     Launch: vgprs=40, sgprs=80, user_sgprs=16, lds_bytes=5632, needs_tgid_y=true,
;             grid=(8, S_splits, (M + 7) / 8), block=(256, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_3q_tree_splitk
.p2align 8
.type flash_attn_swa_gqa_rel_3q_tree_splitk,@function

flash_attn_swa_gqa_rel_3q_tree_splitk:
    ; Load extra: s[20:21]=sink_ptr, s22=seq_len, s23=window, s24=max_seq, s25=M,
    ;             s[60:61]=tree_mask_ptr, s[62:63]=tree_depth_ptr, s64=S_splits (+40)
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_load_dwordx4  s[60:63], s[14:15], 24
    s_load_dword    s64,      s[14:15], 40
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M
    s_cmp_lt_u32    s16, 8
    s_cbranch_scc0  .Lftsk_exit
    s_cmp_lt_u32    s17, s64
    s_cbranch_scc0  .Lftsk_exit

    ; 256 threads build 1 KB FP8->FP16 LUT in LDS[0..1023] in 1 single iteration!
    v_mov_b32       v35, v0
    AUX_DECODE_FP8  v36, v35, v37, v28
    v_cvt_f16_f32   v36, v36
    v_and_b32       v36, 0xFFFF, v36
    v_lshlrev_b32   v37, 2, v35
    ds_write_b32    v37, v36
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Split thread id -> wave_id (s69 in 0..7) & lane (v0 in 0..31)
    v_lshrrev_b32   v35, 5, v0
    v_readfirstlane_b32 s69, v35                ; wave_id (0..7)
    v_and_b32       v0, 31, v0                  ; lane (0..31)
    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B

    ; m_blk = (M <= 8) ? 0 : tgid_z (grid_z > 1 auto-enables s18!)
    s_cmp_le_u32    s25, 8
    s_cselect_b32   s38, 0, s18
    s_lshl_b32      s38, s38, 3
    s_add_u32       s26, s38, s69               ; m = m_blk * 8 + wave_id
    s_cmp_lt_u32    s26, s25
    s_cselect_b32   s70, 1, 0                   ; active = (m < M) ? 1 : 0

    ; Initialize online-softmax state
    s_mov_b32       s30, 0xF1000000
    s_mov_b32       s31, 0
    s_mov_b32       s32, 0xF1000000
    s_mov_b32       s33, 0
    s_mov_b32       s34, 0xF1000000
    s_mov_b32       s35, 0
    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    s_mov_b32       s76, 0x05040100             ; v_perm_b32 lo
    s_mov_b32       s77, 0x07060302             ; v_perm_b32 hi

    ; 64-bit KV cache base for kv_head = s16 (all waves need this for cooperative loads!)
    s_mul_i32       s38, s16, s24
    s_mul_hi_u32    s39, s16, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41
    s_mov_b32       s41, 0x3FB8AA3B             ; restore log2(e)

    ; Active waves load Q[m], depth[m], and rel_bias bases
    s_mov_b32       s42, 0
    s_mov_b32       s65, 0
    s_mov_b32       s67, 0
    s_mov_b32       s68, 0
    s_cmp_eq_u32    s70, 0
    s_cbranch_scc1  .Lftsk_q_done

    s_mul_i32       s28, s26, 24
    s_mul_i32       s38, s16, 3
    s_add_u32       s28, s28, s38               ; flat_q0 = m * 24 + kv_head * 3
    s_lshl_b32      s29, s28, 9
    s_add_u32       s38, s0, s29
    s_addc_u32      s39, s1, 0
    FAR3Q_LOAD_PACK_Q3 38, 39

    s_or_b32        s42, s8, s9
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8,  s8, s40
    s_addc_u32      s9,  s9, 0
    s_add_u32       s56, s8, 4096
    s_addc_u32      s57, s9, 0
    s_add_u32       s58, s56, 4096
    s_addc_u32      s59, s57, 0

    ; Load depth[m] -> s65
    s_or_b32        s38, s62, s63
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lftsk_ld_d
    s_mov_b32       s65, s26
    s_branch        .Lftsk_q_done
.Lftsk_ld_d:
    s_lshl_b32      s38, s26, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s65, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s65, s65, s38
    s_and_b32       s65, s65, 0xFFFF

.Lftsk_q_done:
    s_cmp_ge_u32    s22, s25
    s_cbranch_scc0  .Lftsk_store_chk
    s_sub_u32       s66, s22, s25               ; base_seq (WG-uniform)
    s_add_u32       s67, s66, s65               ; pos_m = base_seq + depth[m]

    ; Per-wave exact start_pos_m (s68) & WG-uniform common prefix start (s71)
    ; Stage 5 (U22/U24): bit31 of window (s23) => hard floor = s23 & 0x7FFFFFFF (0 left fringe!)
    s_mov_b32       s68, 0
    s_mov_b32       s71, 0
    s_bitcmp1_b32   s23, 31
    s_cbranch_scc0  .Lftsk_norm_win
    s_and_b32       s68, s23, 0x7FFFFFFF
    s_min_u32       s68, s68, s66
    s_mov_b32       s71, s68
    s_mov_b32       s23, 0
    s_branch        .Lftsk_split_calc
.Lftsk_norm_win:
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lftsk_wg_start
    s_add_u32       s38, s67, 1
    s_cmp_gt_u32    s38, s23
    s_cbranch_scc0  .Lftsk_wg_start
    s_sub_u32       s68, s38, s23

.Lftsk_wg_start:
    ; WG-uniform common prefix start: wg_start (s71) = min(base_seq, max(0, base_seq + M - window))
    ; Guaranteed >= start_pos_m for ALL tree nodes (depth[m] <= M - 1)!
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lftsk_split_calc
    s_add_u32       s38, s66, s25               ; base_seq + M = seq_len
    s_cmp_gt_u32    s38, s23
    s_cbranch_scc0  .Lftsk_split_calc
    s_sub_u32       s71, s38, s23
    s_min_u32       s71, s71, s66

.Lftsk_split_calc:
    ; Partition WG-uniform common prefix [wg_start .. base_seq) across S_splits -> [s78 .. s79)
    s_mov_b32       s78, s71
    s_mov_b32       s79, s71
    s_cmp_lt_u32    s71, s66
    s_cbranch_scc0  .Lftsk_post_coop
    s_sub_u32       s38, s66, s71               ; common_len
    s_add_u32       s39, s38, s64
    s_sub_u32       s39, s39, 1
    AUX_DIV_U32     s40, s39, s64, s73, v35, v36, ftsk_chunk
    s_mul_i32       s38, s17, s40
    s_add_u32       s78, s71, s38               ; split_begin (WG-uniform)
    s_add_u32       s79, s78, s40               ; split_end (WG-uniform, exclusive)
    s_min_u32       s79, s79, s66
    s_cmp_lt_u32    s78, s79
    s_cbranch_scc0  .Lftsk_post_coop

    ; P2 L10: Reverse cooperative Bc=8 LDS tile loop over [s78 .. s79) (last full 8-tok tile -> s78)
    s_mov_b32       s72, s78                    ; tail start default = split_begin
    s_cmp_ge_u32    s24, 8
    s_cbranch_scc0  .Lftsk_post_coop
    s_sub_u32       s38, s79, s78
    s_and_b32       s38, s38, 0xFFFFFFF8        ; n_full = (split_end - split_begin) & ~7
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc1  .Lftsk_post_coop
    s_add_u32       s72, s78, s38               ; s72 = t_coop_end (tail = [s72 .. s79))
    s_sub_u32       s73, s72, 8                 ; t_blk = t_coop_end - 8 (last full block)

    AUX_MOD_U32     s74, s73, s24, s38, v35, v36, ftsk_cslot
    FAR3Q_COOP8_PREFETCH s69, s74
    s_setprio       1
.Lftsk_coop_loop:
    FAR3Q_COOP8_TILE s69, s70, s73, s78, s74, s67, s75, s76, s77, tsk8
    s_cmp_gt_u32    s73, s78
    s_cbranch_scc0  .Lftsk_coop_done
    s_sub_u32       s73, s73, 8
    s_sub_u32       s38, s74, 8
    s_add_u32       s39, s38, s24
    s_cmp_ge_u32    s74, 8
    s_cselect_b32   s74, s38, s39
    s_branch        .Lftsk_coop_loop
.Lftsk_coop_done:
    v_lshlrev_b32   v1, 2, v0                   ; restore v1 = lane * 4 B for fringes!

.Lftsk_post_coop:
    ; No more WG barriers below! Inactive waves (m >= M) exit immediately.
    s_cmp_eq_u32    s70, 0
    s_cbranch_scc1  .Lftsk_exit

    ; 1. Finish remaining < 8 tail tokens [s72 .. s79) of this split (if any)
    s_cmp_lt_u32    s78, s79
    s_cbranch_scc0  .Lftsk_left_fringe
    s_cmp_lt_u32    s72, s79
    s_cbranch_scc0  .Lftsk_left_fringe
    s_mov_b32       s37, s72
    s_mov_b32       s36, s79
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, ftsk_tslot
.Lftsk_tail_loop:
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s67, tsk_t1
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tsk_tc
    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc1  .Lftsk_tail_loop

    ; 2. Split 0 only: finish tiny per-node SWA left fringe [start_pos_m .. wg_start) (<= M-1 tokens!)
.Lftsk_left_fringe:
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc0  .Lftsk_store
    s_cmp_lt_u32    s68, s71
    s_cbranch_scc0  .Lftsk_tree
    s_mov_b32       s37, s68
    s_mov_b32       s36, s71
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, ftsk_lfslot
.Lftsk_lf_loop:
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s67, tsk_lf1
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tsk_lfc
    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s36
    s_cbranch_scc1  .Lftsk_lf_loop

; Phase 2 (split 0 only): intra-batch / draft-tree ancestors / self.
.Lftsk_tree:
    ; 64-bit tree_mask[m] -> s[76:77] (uint16_t[M] for M<=16, uint64_t[M] for M=17..64)
    s_or_b32        s38, s60, s61
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lftsk_ld_mask
    s_mov_b64       s[76:77], 2
    s_lshl_b64      s[76:77], s[76:77], s26
    s_sub_u32       s76, s76, 1
    s_subb_u32      s77, s77, 0
    s_branch        .Lftsk_mask_ok
.Lftsk_ld_mask:
    s_cmp_gt_u32    s25, 16
    s_cbranch_scc1  .Lftsk_ld_mask64
    s_lshl_b32      s38, s26, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s76, s[60:61], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s76, s76, s38
    s_and_b32       s76, s76, 0xFFFF
    s_mov_b32       s77, 0
    s_branch        .Lftsk_mask_ok
.Lftsk_ld_mask64:
    s_lshl_b32      s38, s26, 3
    s_load_dwordx2  s[76:77], s[60:61], s38
    s_waitcnt       lgkmcnt(0)
.Lftsk_mask_ok:
    ; P2 L11: Bit-scan (s_ff1_i32_b64) + double-buffered ping-pong VMEM/SMEM prefetch across ancestors!
    AUX_MOD_U32     s68, s66, s24, s38, v35, v36, ftsk_bm
    FTSK_TREE_NEXT_PREFETCH v2, v3, 44, 45, s46, s47, s48, .Lftsk_store, p0
.Lftsk_tree_pp:
    FTSK_TREE_NEXT_PREFETCH v4, v5, 50, 51, s52, s53, s54, .Lftsk_tree_tail_a, pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tsk_2a
    FTSK_TREE_NEXT_PREFETCH v2, v3, 44, 45, s46, s47, s48, .Lftsk_tree_tail_b, pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, tsk_2b
    s_branch        .Lftsk_tree_pp
.Lftsk_tree_tail_a:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, tsk_2ta
    s_branch        .Lftsk_store
.Lftsk_tree_tail_b:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, tsk_2tb
    s_branch        .Lftsk_store

.Lftsk_store_chk:
    s_cmp_eq_u32    s70, 0
    s_cbranch_scc1  .Lftsk_exit

.Lftsk_store:
    s_setprio       0
    v_lshlrev_b32   v35, 4, v0
    ; flat_split0 = flat_q0 * S_splits + split_id
    s_mul_i32       s38, s28, s64
    s_add_u32       s38, s38, s17
    s_lshl_b32      s39, s64, 9                 ; S_splits * 512 B
    s_lshl_b32      s40, s38, 9
    s_add_u32       s10, s10, s40
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[12:15], s[10:11]
    s_add_u32       s10, s10, s39
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[16:19], s[10:11]
    s_add_u32       s10, s10, s39
    s_addc_u32      s11, s11, 0
    global_store_dwordx4 v35, v[20:23], s[10:11]

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s40, vcc_lo
    s_cbranch_execz .Lftsk_exit
    s_lshl_b32      s39, s64, 3                 ; S_splits * 8 B
    s_lshl_b32      s40, s38, 3
    s_add_u32       s12, s12, s40
    s_addc_u32      s13, s13, 0
    v_mov_b32       v35, 0
    v_mov_b32       v24, s30
    v_mov_b32       v25, s31
    global_store_dwordx2 v35, v[24:25], s[12:13]
    s_add_u32       s12, s12, s39
    s_addc_u32      s13, s13, 0
    v_mov_b32       v24, s32
    v_mov_b32       v25, s33
    global_store_dwordx2 v35, v[24:25], s[12:13]
    s_add_u32       s12, s12, s39
    s_addc_u32      s13, s13, 0
    v_mov_b32       v24, s34
    v_mov_b32       v25, s35
    global_store_dwordx2 v35, v[24:25], s[12:13]

.Lftsk_exit:
    s_endpgm


; ============================================================================
; 33. flash_attn_swa_gqa_rel_3q_prefill (Wave 3: Sub-Wave 8-Lane Bc=12 FlashAttn-2!)
;     - 6 waves/WG (block=192) = 24 sub-waves of 8 lanes = 8 Q tokens (m0..m0+7) x 3 Q heads!
;     - Each 8-lane sub-wave owns 1 (m, q_head) row (16 dims/lane):
;         * 8x higher dot-to-reduction ratio (8 v_dot2 per 3 DPP16 ops; ZERO v_permlanex16!)
;         * 6 waves cooperatively decode Bc=12 KV tokens (2 toks/wave) into 1-way bank-
;           conflict-free LDS with PRE-TRANSPOSED V_pair (ZERO v_perm_b32 in compute loop!)
;         * Coalesced 3x global_load_dwordx4 rel_bias prefetch once per 12-token tile!
;         * Overlapped next-tile KV VMEM prefetch into dead rel_bias regs v[56:59] after p=1!
;         * <= 64 VGPRs (16 waves/SIMD = MAX RDNA2 occupancy!), <= 48 SGPRs, 7680 B LDS!
;     - IDENTICAL 16 User SGPRs & grid=(8, (M+7)/8, 1) (supports bit-31 FP16 output!).
;     Launch: vgprs=64, sgprs=48, user_sgprs=16, lds_bytes=7680, needs_tgid_y=true,
;             grid=(8, (M + 7) / 8, 1), block=(192, 1, 1)
; ============================================================================
.macro PF2_PREFETCH_KV12 s_slot_blk
    ; Wave w (s28 in 0..5) prefetches K[2w], K[2w+1], V[2w], V[2w+1] into v[56:59]
    s_lshl_b32      s38, s28, 1                 ; 2 * w
    s_add_u32       s38, \s_slot_blk, s38
    s_sub_u32       s39, s38, s24
    s_cmp_ge_u32    s38, s24
    s_cselect_b32   s38, s39, s38               ; slot0 in [0, max_seq)
    s_add_u32       s39, s38, 1
    s_cmp_ge_u32    s39, s24
    s_cselect_b32   s39, 0, s39                 ; slot1 in [0, max_seq)
    v_and_b32       v62, 31, v0                 ; lane (0..31)
    v_lshlrev_b32   v62, 2, v62                 ; lane * 4 B
    s_lshl_b32      s34, s38, 7                 ; slot0 * 128 B
    s_lshl_b32      s35, s39, 7                 ; slot1 * 128 B
    v_add_nc_u32    v63, s34, v62
    global_load_dword v56, v63, s[2:3]          ; K[2w]
    global_load_dword v58, v63, s[4:5]          ; V[2w]
    v_add_nc_u32    v63, s35, v62
    global_load_dword v57, v63, s[2:3]          ; K[2w+1]
    global_load_dword v59, v63, s[4:5]          ; V[2w+1]
.endm

.macro PF2_PAIR_COMPUTE p, lbl
    ; 1. Load scales[p] (7168 + p*16) + 1-way bank-conflict-free K[2p] & K[2p+1]
    v_mov_b32       v62, 0
    ds_read_b128    v[60:63], v62 offset:(7168 + \p * 16)
    ds_read_b128    v[32:35], v3  offset:(1024 + \p * 512)
    ds_read_b128    v[36:39], v3  offset:(1024 + \p * 512 + 128)
    ds_read_b128    v[40:43], v3  offset:(1024 + \p * 512 + 256)
    ds_read_b128    v[44:47], v3  offset:(1024 + \p * 512 + 384)
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s40, v60                ; k_sc0
    v_readfirstlane_b32 s41, v61                ; v_sc0
    v_readfirstlane_b32 s42, v62                ; k_sc1
    v_readfirstlane_b32 s43, v63                ; v_sc1

    ; 2. Q·K[2p] -> v60 and Q·K[2p+1] -> v61 (16 v_dot2_f32_f16)
    v_dot2_f32_f16  v60, v8,  v32, 0
    v_dot2_f32_f16  v61, v8,  v40, 0
    .irp k, 1,2,3,4,5,6,7
        v_dot2_f32_f16  v60, v[8+\k], v[32+\k], v60
        v_dot2_f32_f16  v61, v[8+\k], v[40+\k], v61
    .endr

    ; 3. Issue ALL 4 1-way bank-conflict-free V_pair[p] ds_read_b128 BEFORE reduction+softmax!
    ds_read_b128    v[32:35], v3 offset:(4096 + \p * 512)
    ds_read_b128    v[36:39], v3 offset:(4096 + \p * 512 + 128)
    ds_read_b128    v[40:43], v3 offset:(4096 + \p * 512 + 256)
    ds_read_b128    v[44:47], v3 offset:(4096 + \p * 512 + 384)

    ; 4. Scale + 8-lane sub-wave DPP16 reduction (ONLY 3 ops/score, ZERO v_permlanex16!)
    v_mul_f32       v60, s40, v60
    v_mul_f32       v61, s42, v61
    .irp xm, 1, 2, 4
        v_add_f32_dpp   v60, v60, v60 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_add_f32_dpp   v61, v61, v61 row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lpf2_nrb_\lbl\()_\p
    v_add_f32       v60, v60, v[59 - \p * 2]
    v_add_f32       v61, v61, v[58 - \p * 2]
.Lpf2_nrb_\lbl\()_\p:

    ; 5. Per-sub-wave lazy online softmax (v1=m_ref, v2=l_acc) -> f16vec2(w0,w1) in v62
    v_sub_f32       v62, v60, v1
    v_sub_f32       v63, v61, v1
    v_mul_f32       v62, s37, v62
    v_mul_f32       v63, s37, v63
    v_cmp_lt_f32    vcc_lo, 0x41000000, v62
    v_cmp_lt_f32    s38,    0x41000000, v63
    s_or_b32        vcc_lo, vcc_lo, s38
    s_cbranch_vccnz .Lpf2_rs_\lbl\()_\p

    v_exp_f32       v62, v62
    v_exp_f32       v63, v63
    v_add_f32       v2,  v2,  v62
    v_add_f32       v2,  v2,  v63
    s_branch        .Lpf2_pv_\lbl\()_\p

.Lpf2_rs_\lbl\()_\p:
    v_max_f32       v62, v60, v61
    v_max_f32       v62, v1,  v62               ; m_new >= m_ref (exact for ALL 4 sub-waves!)
    v_sub_f32       v63, v1,  v62               ; <= 0
    v_mul_f32       v63, s37, v63
    v_exp_f32       v63, v63                    ; alpha in (0, 1]
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mul_f32   v[16+\k], v[16+\k], v63
    .endr
    v_mul_f32       v2,  v2,  v63
    v_mov_b32       v1,  v62                    ; m_ref = m_new
    v_sub_f32       v62, v60, v1
    v_sub_f32       v63, v61, v1
    v_mul_f32       v62, s37, v62
    v_mul_f32       v63, s37, v63
    v_exp_f32       v62, v62
    v_exp_f32       v63, v63
    v_add_f32       v2,  v2,  v62
    v_add_f32       v2,  v2,  v63

.Lpf2_pv_\lbl\()_\p:
    v_mul_f32       v62, s41, v62               ; w0 = p0 * v_sc0
    v_mul_f32       v63, s43, v63               ; w1 = p1 * v_sc1
    v_cvt_pkrtz_f16_f32 v62, v62, v63           ; f16vec2(w0, w1) in 1 cycle!
    s_waitcnt       lgkmcnt(0)
    ; 6. P·V directly into O[0..15] with ZERO v_perm_b32 (V_pair already pre-transposed!)
    .irp k, 0,1,2,3,4,5,6,7
        v_dot2_f32_f16  v[16+\k], v62, v[32+\k], v[16+\k]
        v_dot2_f32_f16  v[24+\k], v62, v[40+\k], v[24+\k]
    .endr
.endm

.macro PF2_SCALAR_RANGE v_t, v_tend, lbl
    ; Per-sub-wave exact scalar fringe over [v_t .. v_tend) using 16-byte coalesced K/V loads!
    ; All 8 lanes in each sub-wave share m -> exec_lo is 100% uniform within every 8-lane sub-wave!
    v_cmp_lt_u32    vcc_lo, \v_t, \v_tend
    s_cbranch_vccz  .Lpf2_sr_done_\lbl
    ; Compute initial v_slot (v50) = v_t % max_seq (s24)
    v_cvt_f32_u32   v62, s24
    v_rcp_f32       v62, v62
    v_cvt_f32_u32   v63, \v_t
    v_mul_f32       v62, v63, v62
    v_cvt_u32_f32   v62, v62
    v_mul_lo_u32    v63, v62, s24
    v_cmp_gt_u32    vcc_lo, v63, \v_t
    v_subrev_nc_u32 v50, s24, v63
    v_cndmask_b32   v63, v63, v50, vcc_lo
    v_sub_nc_u32    v50, \v_t, v63
    v_cmp_le_u32    vcc_lo, s24, v50
    v_subrev_nc_u32 v63, s24, v50
    v_cndmask_b32   v50, v50, v63, vcc_lo       ; v50 = v_t % max_seq (exact!)

.Lpf2_sr_loop_\lbl:
    v_cmp_lt_u32    vcc_lo, \v_t, \v_tend
    s_and_saveexec_b32 s34, vcc_lo
    s_cbranch_execz .Lpf2_sr_exit_\lbl

    ; Load 16 FP8 K bytes -> v[56:59], 16 FP8 V bytes -> v[44:47], (k_sc,v_sc) -> v[60:61]
    v_lshl_add_u32  v62, v50, 7, v3             ; v_slot * 128 + lane8 * 16
    global_load_dwordx4 v[56:59], v62, s[2:3]
    global_load_dwordx4 v[44:47], v62, s[4:5]
    v_lshlrev_b32   v63, 3, v50                 ; v_slot * 8
    global_load_dwordx2 v[60:61], v63, s[6:7]
    v_mov_b32       v55, 0
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lpf2_sr_nrb_\lbl
    v_sub_nc_u32    v62, v6, \v_t               ; dist = pos_m - v_t
    v_cmp_gt_u32    vcc_lo, 1024, v62
    s_and_saveexec_b32 s35, vcc_lo
    v_lshl_add_u32  v62, v62, 2, v7             ; flat_q * 4096 + dist * 4
    global_load_dword v55, v62, s[8:9]
    s_or_b32        exec_lo, exec_lo, s35
.Lpf2_sr_nrb_\lbl:
    s_waitcnt       vmcnt(0)

    ; Decode 16 FP8 K bytes (v[56:59]) -> 8 f16vec2 via LDS[0..1023] & compute Q·K -> v63
    v_mov_b32       v63, 0
    .irp w, 0,1,2,3
        v_and_b32       v32, 0xFF, v[56+\w]
        v_lshlrev_b32   v32, 2, v32
        ds_read_b32     v32, v32
        v_lshrrev_b32   v33, 6, v[56+\w]
        v_and_b32       v33, 0x3FC, v33
        ds_read_b32     v33, v33
        v_lshrrev_b32   v34, 14, v[56+\w]
        v_and_b32       v34, 0x3FC, v34
        ds_read_b32     v34, v34
        v_lshrrev_b32   v35, 22, v[56+\w]
        v_and_b32       v35, 0x3FC, v35
        ds_read_b32     v35, v35
        s_waitcnt       lgkmcnt(0)
        v_lshl_or_b32   v32, v33, 16, v32
        v_lshl_or_b32   v34, v35, 16, v34
        v_dot2_f32_f16  v63, v[8+\w*2+0], v32, v63
        v_dot2_f32_f16  v63, v[8+\w*2+1], v34, v63
    .endr

    v_mul_f32       v63, v60, v63               ; * k_sc
    .irp xm, 1, 2, 4
        v_add_f32_dpp   v63, v63, v63 row_xmask:\xm row_mask:0xf bank_mask:0xf
    .endr
    v_add_f32       v63, v63, v55               ; + rel_bias

    ; Single-token exact online softmax (v1=m_ref, v2=l_acc) -> weight w = p * v_sc in v62
    v_max_f32       v60, v1, v63                ; m_new = max(m_ref, score)
    v_sub_f32       v62, v1, v60                ; m_ref - m_new (<= 0)
    v_mul_f32       v62, s37, v62
    v_exp_f32       v62, v62                    ; alpha in (0, 1]
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mul_f32   v[16+\k], v[16+\k], v62
    .endr
    v_mul_f32       v2,  v2,  v62
    v_mov_b32       v1,  v60
    v_sub_f32       v62, v63, v1
    v_mul_f32       v62, s37, v62
    v_exp_f32       v62, v62                    ; p in (0, 1]
    v_add_f32       v2,  v2,  v62
    v_mul_f32       v62, v61, v62               ; w = p * v_sc

    ; Decode 16 FP8 V bytes (v[44:47]) -> 16 FP32 & accumulate O += w * V
    .irp w, 0,1,2,3
        v_and_b32       v32, 0xFF, v[44+\w]
        v_lshlrev_b32   v32, 2, v32
        ds_read_b32     v32, v32
        v_lshrrev_b32   v33, 6, v[44+\w]
        v_and_b32       v33, 0x3FC, v33
        ds_read_b32     v33, v33
        v_lshrrev_b32   v34, 14, v[44+\w]
        v_and_b32       v34, 0x3FC, v34
        ds_read_b32     v34, v34
        v_lshrrev_b32   v35, 22, v[44+\w]
        v_and_b32       v35, 0x3FC, v35
        ds_read_b32     v35, v35
        s_waitcnt       lgkmcnt(0)
        v_cvt_f32_f16   v32, v32
        v_cvt_f32_f16   v33, v33
        v_cvt_f32_f16   v34, v34
        v_cvt_f32_f16   v35, v35
        v_fma_f32       v[16+\w*4+0], v62, v32, v[16+\w*4+0]
        v_fma_f32       v[16+\w*4+1], v62, v33, v[16+\w*4+1]
        v_fma_f32       v[16+\w*4+2], v62, v34, v[16+\w*4+2]
        v_fma_f32       v[16+\w*4+3], v62, v35, v[16+\w*4+3]
    .endr

    ; Advance v_t += 1, v_slot = (v_slot + 1 >= max_seq) ? 0 : (v_slot + 1)
    v_add_nc_u32    \v_t, 1, \v_t
    v_add_nc_u32    v50,  1, v50
    v_cmp_le_u32    vcc_lo, s24, v50
    v_mov_b32       v62, 0
    v_cndmask_b32   v50, v50, v62, vcc_lo
    s_or_b32        exec_lo, exec_lo, s34
    s_branch        .Lpf2_sr_loop_\lbl

.Lpf2_sr_exit_\lbl:
    s_or_b32        exec_lo, exec_lo, s34
.Lpf2_sr_done_\lbl:
.endm

.globl flash_attn_swa_gqa_rel_3q_prefill
.p2align 8
.type flash_attn_swa_gqa_rel_3q_prefill,@function

flash_attn_swa_gqa_rel_3q_prefill:
    s_load_dwordx4  s[20:23], s[14:15], 0       ; sink_ptr, seq_len, window
    s_load_dwordx2  s[24:25], s[14:15], 16      ; max_seq, M | (out_is_f16 << 31)
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s27, s25, 31                ; out_is_f16
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M
    s_or_b32        s26, s8, s9                 ; has_rel_bias
    ; S5: LPT reverse causal Q-tile scheduling (heaviest deepest causal Q-tiles launch first!)
    s_cmp_eq_u32    s25, 0
    s_cbranch_scc1  .Lpf2_exit
    s_sub_u32       s34, s25, 1                 ; M - 1
    s_lshr_b32      s34, s34, 3                 ; n_q_tiles_m1 = (M - 1) >> 3
    s_cmp_le_u32    s17, s34
    s_cbranch_scc0  .Lpf2_exit
    s_sub_u32       s17, s34, s17               ; rev_ty = n_q_tiles_m1 - tgid_y

    ; 192 threads build shared 1 KB FP8->FP16 LUT in LDS[0..1023]
    v_mov_b32       v60, v0
    AUX_DECODE_FP8  v61, v60, v62, v63
    v_cvt_f16_f32   v61, v61
    v_and_b32       v61, 0xFFFF, v61
    v_lshlrev_b32   v62, 2, v60
    ds_write_b32    v62, v61
    v_cmp_gt_u32    vcc_lo, 64, v0
    s_and_saveexec_b32 s34, vcc_lo
    v_add_nc_u32    v60, 192, v0
    AUX_DECODE_FP8  v61, v60, v62, v63
    v_cvt_f16_f32   v61, v61
    v_and_b32       v61, 0xFFFF, v61
    v_lshlrev_b32   v62, 2, v60
    ds_write_b32    v62, v61
    s_or_b32        exec_lo, exec_lo, s34
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Wave id (s28 in 0..5), consumer 1-way LDS read base (v3 = lane8 * 16),
    ; producer 1-way LDS write bases (v4 = K write, v5 = V_pair write)
    v_lshrrev_b32   v60, 5, v0
    v_readfirstlane_b32 s28, v60                ; wave_id (0..5)
    v_and_b32       v60, 7, v0                  ; lane8 (0..7)
    v_lshlrev_b32   v3,  4, v60                 ; v3 = lane8 * 16 B

    v_and_b32       v60, 31, v0                 ; lane (0..31)
    v_lshrrev_b32   v61, 2, v60                 ; l >> 2 (0..7)
    v_and_b32       v62, 2, v60                 ; l & 2
    v_and_b32       v63, 1, v60                 ; l & 1
    s_lshl_b32      s34, s28, 9                 ; wave_id * 512 B
    s_add_u32       s35, s34, 1024
    v_lshl_add_u32  v4, v62, 6, s35             ; 1024 + w*512 + ((l&2)<<6)
    v_lshl_add_u32  v4, v61, 4, v4              ; + ((l>>2)<<4)
    v_lshl_add_u32  v4, v63, 3, v4              ; + ((l&1)<<3)

    v_and_b32       v62, 3, v60                 ; l & 3 (stripe 0..3)
    s_add_u32       s35, s34, 4096
    v_lshl_add_u32  v5, v62, 7, s35             ; 4096 + w*512 + ((l&3)<<7)
    v_lshl_add_u32  v5, v61, 4, v5              ; + ((l>>2)<<4)

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s34, s16, s24
    s_mul_hi_u32    s35, s16, s24
    s_lshl_b64      s[38:39], s[34:35], 7
    s_add_u32       s2, s2, s38
    s_addc_u32      s3, s3, s39
    s_add_u32       s4, s4, s38
    s_addc_u32      s5, s5, s39
    s_lshl_b64      s[38:39], s[34:35], 3
    s_add_u32       s6, s6, s38
    s_addc_u32      s7, s7, s39
    s_mov_b32       s37, 0x3FB8AA3B             ; log2(e)

    ; Map subwave = tid >> 3 (0..23) -> m_local = (sw*11)>>5 (0..7), h_local = sw - m_local*3 (0..2)
    v_lshrrev_b32   v60, 3, v0                  ; sw (0..23)
    v_mul_lo_u32    v61, v60, 11
    v_lshrrev_b32   v61, 5, v61                 ; m_local (0..7)
    v_mul_lo_u32    v62, v61, 3
    v_sub_nc_u32    v62, v60, v62               ; h_local (0..2)
    s_lshl_b32      s34, s17, 3                 ; m0 = tgid_y * 8
    v_add_nc_u32    v61, s34, v61               ; m = m0 + m_local
    s_sub_u32       s35, s25, 1                 ; M - 1
    v_min_u32       v60, s35, v61               ; m_safe = min(m, M - 1) (clamped for safe loads!)

    ; flat_q_safe = m_safe * 24 + kv_head * 3 + h_local
    s_mul_i32       s36, s16, 3                 ; kv_head * 3
    v_mul_lo_u32    v63, v60, 24
    v_add_nc_u32    v63, s36, v63
    v_add_nc_u32    v63, v62, v63               ; flat_q_safe
    v_lshlrev_b32   v7,  12, v63                ; v7 = flat_q_safe * 4096 B (rel_bias row offset!)

    ; L10: Defer attention sink merge to epilogue (prevents FP16 RTZ flush-to-zero when sink > early keys!)
    v_mov_b32       v1, 0xF1000000              ; m_ref = -6.34e29
    v_mov_b32       v2, 0                       ; l_acc = 0.0f

    ; Load Q[flat_q_safe, lane8*16 + 0..15] -> scale by 1/sqrt(128) -> pack 8 f16vec2 in v[8:15]
    v_lshlrev_b32   v62, 9, v63                 ; flat_q_safe * 512 B
    v_and_b32       v63, 7, v0                  ; lane8
    v_lshl_add_u32  v62, v63, 6, v62            ; + lane8 * 64 B
    global_load_dwordx4 v[16:19], v62, s[0:1] offset:0
    global_load_dwordx4 v[20:23], v62, s[0:1] offset:16
    global_load_dwordx4 v[24:27], v62, s[0:1] offset:32
    global_load_dwordx4 v[28:31], v62, s[0:1] offset:48
    s_waitcnt       vmcnt(0)
    s_mov_b32       s38, 0x3DB504F3             ; 1 / sqrt(128)
    .irp k, 0,1,2,3,4,5,6,7
        v_mul_f32           v[16+\k*2+0], s38, v[16+\k*2+0]
        v_mul_f32           v[16+\k*2+1], s38, v[16+\k*2+1]
        v_cvt_pkrtz_f16_f32 v[8+\k], v[16+\k*2+0], v[16+\k*2+1]
    .endr
    .irp a, 16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        v_mov_b32   v\a, 0
    .endr

    ; Compute per-sub-wave pos_m (v6) = (seq_len - M) + m_safe
    s_cmp_lt_u32    s22, s25
    s_cbranch_scc1  .Lpf2_fin
    s_sub_u32       s38, s22, s25               ; base_seq = seq_len - M
    v_add_nc_u32    v6,  s38, v60               ; pos_m = base_seq + m_safe

    ; Compute WG-uniform common interior [t_coop_begin (s29) .. t_coop_end (s30))
    ;   t_max0 = base_seq + m0; t_coop_end = t_max0 + 1
    ;   m_hi = min(m0 + 7, M - 1); t_max_hi = base_seq + m_hi
    ;   t_coop_begin = (window > 0 && t_max_hi + 1 > window) ? (t_max_hi + 1 - window) : 0
    s_add_u32       s30, s38, s34               ; t_max0
    s_add_u32       s30, s30, 1                 ; t_coop_end (exclusive)
    s_add_u32       s39, s34, 7
    s_min_u32       s39, s39, s35               ; m_hi = min(m0 + 7, M - 1)
    s_add_u32       s39, s38, s39               ; t_max_hi
    s_mov_b32       s29, 0                      ; t_coop_begin = 0
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lpf2_coop_chk
    s_add_u32       s39, s39, 1
    s_cmp_gt_u32    s39, s23
    s_cbranch_scc0  .Lpf2_coop_chk
    s_sub_u32       s29, s39, s23               ; t_coop_begin = t_max_hi + 1 - window

.Lpf2_coop_chk:
    ; L10: Reverse K-tile order [t_coop_end - 12 .. t_coop_begin) so recent local tokens anchor m_ref first!
    s_mov_b32       s31, s30                    ; s31 == s30 means 0 coop tiles executed
    s_cmp_ge_u32    s24, 12
    s_cbranch_scc0  .Lpf2_fringes
    s_add_u32       s38, s29, 12
    s_cmp_le_u32    s38, s30
    s_cbranch_scc0  .Lpf2_fringes

    s_sub_u32       s31, s30, 12                ; start at MOST RECENT 12-token cooperative tile!
    AUX_MOD_U32     s32, s31, s24, s38, v62, v63, pf2_cslot
    PF2_PREFETCH_KV12 s32
    s_setprio       1

.Lpf2_coop_loop:
    ; 1. Issue current wave's 2 scale pairs (k_sc0,v_sc0,k_sc1,v_sc1) + wait for prefetched v[56:59]
    s_lshl_b32      s38, s28, 1
    s_add_u32       s38, s32, s38
    s_sub_u32       s39, s38, s24
    s_cmp_ge_u32    s38, s24
    s_cselect_b32   s38, s39, s38               ; slot0
    s_add_u32       s39, s38, 1
    s_cmp_ge_u32    s39, s24
    s_cselect_b32   s39, 0, s39                 ; slot1
    s_lshl_b32      s38, s38, 3
    s_lshl_b32      s39, s39, 3
    s_load_dwordx2  s[40:41], s[6:7], s38
    s_load_dwordx2  s[42:43], s[6:7], s39
    s_waitcnt       vmcnt(0)                    ; 0-cycle hit on tiles 1..N!

    ; Decode K0 (v56) -> v[32:35] & K1 (v57) -> v[36:39] via LDS[0..1023]
    .irp t, 0, 1
        v_and_b32       v[32+\t*4+0], 0xFF, v[56+\t]
        v_lshlrev_b32   v[32+\t*4+0], 2, v[32+\t*4+0]
        ds_read_b32     v[32+\t*4+0], v[32+\t*4+0]
        v_lshrrev_b32   v[32+\t*4+1], 6, v[56+\t]
        v_and_b32       v[32+\t*4+1], 0x3FC, v[32+\t*4+1]
        ds_read_b32     v[32+\t*4+1], v[32+\t*4+1]
        v_lshrrev_b32   v[32+\t*4+2], 14, v[56+\t]
        v_and_b32       v[32+\t*4+2], 0x3FC, v[32+\t*4+2]
        ds_read_b32     v[32+\t*4+2], v[32+\t*4+2]
        v_lshrrev_b32   v[32+\t*4+3], 22, v[56+\t]
        v_and_b32       v[32+\t*4+3], 0x3FC, v[32+\t*4+3]
        ds_read_b32     v[32+\t*4+3], v[32+\t*4+3]
    .endr

    ; Decode V0 (v58) -> v[40:43] & V1 (v59) -> v[44:47] via LDS[0..1023]
    .irp t, 0, 1
        v_and_b32       v[40+\t*4+0], 0xFF, v[58+\t]
        v_lshlrev_b32   v[40+\t*4+0], 2, v[40+\t*4+0]
        ds_read_b32     v[40+\t*4+0], v[40+\t*4+0]
        v_lshrrev_b32   v[40+\t*4+1], 6, v[58+\t]
        v_and_b32       v[40+\t*4+1], 0x3FC, v[40+\t*4+1]
        ds_read_b32     v[40+\t*4+1], v[40+\t*4+1]
        v_lshrrev_b32   v[40+\t*4+2], 14, v[58+\t]
        v_and_b32       v[40+\t*4+2], 0x3FC, v[40+\t*4+2]
        ds_read_b32     v[40+\t*4+2], v[40+\t*4+2]
        v_lshrrev_b32   v[40+\t*4+3], 22, v[58+\t]
        v_and_b32       v[40+\t*4+3], 0x3FC, v[40+\t*4+3]
        ds_read_b32     v[40+\t*4+3], v[40+\t*4+3]
    .endr

    s_waitcnt       lgkmcnt(8)                  ; K0 & K1 ready!
    v_lshl_or_b32   v32, v33, 16, v32
    v_lshl_or_b32   v33, v35, 16, v34
    v_lshl_or_b32   v36, v37, 16, v36
    v_lshl_or_b32   v37, v39, 16, v38
    ds_write_b64    v4, v[32:33] offset:0
    ds_write_b64    v4, v[36:37] offset:256

    s_waitcnt       lgkmcnt(0)                  ; V0, V1 & scales s[40:43] all ready!
    ; Pack PRE-TRANSPOSED f16vec2(V0[k], V1[k]) -> 1 single ds_write_b128!
    v_lshl_or_b32   v40, v44, 16, v40
    v_lshl_or_b32   v41, v45, 16, v41
    v_lshl_or_b32   v42, v46, 16, v42
    v_lshl_or_b32   v43, v47, 16, v43
    ds_write_b128   v5, v[40:43]

    ; Lane 0 of wave w writes scales[2w..2w+1] to LDS[7168 + w*16]
    v_and_b32       v62, 31, v0
    v_cmp_eq_u32    vcc_lo, 0, v62
    s_and_saveexec_b32 s34, vcc_lo
    s_lshl_b32      s38, s28, 4
    v_mov_b32       v62, s38
    v_mov_b32       v32, s40
    v_mov_b32       v33, s41
    v_mov_b32       v34, s42
    v_mov_b32       v35, s43
    ds_write_b128   v62, v[32:35] offset:7168
    s_mov_b32       exec_lo, s34
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; 2. Coalesced 3x global_load_dwordx4 rel_bias[pos_m - (t_blk+11 .. t_blk+0)] into v[48:59]!
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lpf2_rb_ready
    v_subrev_nc_u32 v62, s31, v6                ; dist_hi = pos_m - t_blk
    v_cmp_le_u32    vcc_lo, 1024, v62
    s_cbranch_vccnz .Lpf2_rb_slow
    ; Fast path (99.8% of tiles): ALL 12 distances in [0..1023] -> 3x global_load_dwordx4!
    v_add_nc_u32    v63, -11, v62               ; dist_lo = dist_hi - 11
    v_lshl_add_u32  v63, v63, 2, v7             ; flat_q * 4096 + dist_lo * 4
    global_load_dwordx4 v[48:51], v63, s[8:9] offset:0
    global_load_dwordx4 v[52:55], v63, s[8:9] offset:16
    global_load_dwordx4 v[56:59], v63, s[8:9] offset:32
    s_waitcnt       vmcnt(0)
    s_branch        .Lpf2_rb_ready

.Lpf2_rb_slow:
    .irp b, 0,1,2,3,4,5,6,7,8,9,10,11
        v_mov_b32   v[48+\b], 0
    .endr
    v_add_nc_u32    v63, -11, v62               ; dist_lo
    v_cmp_gt_u32    vcc_lo, 1024, v63
    s_cbranch_vccz  .Lpf2_rb_ready              ; Far Full-Attn past: all dist >= 1024!
    ; Rare boundary tile (dist_lo < 1024 <= dist_hi): masked load per offset
    .irp b, 0,1,2,3,4,5,6,7,8,9,10,11
        v_add_nc_u32    v60, \b, v63
        v_cmp_gt_u32    vcc_lo, 1024, v60
        s_and_saveexec_b32 s34, vcc_lo
        v_lshl_add_u32  v61, v60, 2, v7
        global_load_dword v[48+\b], v61, s[8:9]
        s_or_b32        exec_lo, exec_lo, s34
    .endr
    s_waitcnt       vmcnt(0)

.Lpf2_rb_ready:
    ; 3. Consume pairs 0..1 (consumes v[56:59]), then prefetch PREVIOUS (older) tile's KV into dead v[56:59]!
    PF2_PAIR_COMPUTE 0, cp
    PF2_PAIR_COMPUTE 1, cp

    s_sub_u32       s38, s31, s29
    s_cmp_ge_u32    s38, 12
    s_cbranch_scc0  .Lpf2_nopf
    s_add_u32       s39, s32, s24
    s_sub_u32       s39, s39, 12
    s_sub_u32       s36, s32, 12
    s_cmp_ge_u32    s32, 12
    s_cselect_b32   s36, s36, s39               ; prev_slot_blk in [0, max_seq) (since max_seq >= 12)
    PF2_PREFETCH_KV12 s36
.Lpf2_nopf:

    ; 4. Consume pairs 2..5 (240 VALU cycles completely hiding prev-tile KV VMEM loads!)
    PF2_PAIR_COMPUTE 2, cp
    PF2_PAIR_COMPUTE 3, cp
    PF2_PAIR_COMPUTE 4, cp
    PF2_PAIR_COMPUTE 5, cp

    s_barrier
    s_sub_u32       s38, s31, s29
    s_cmp_ge_u32    s38, 12
    s_cbranch_scc0  .Lpf2_coop_done
    s_sub_u32       s31, s31, 12
    s_add_u32       s39, s32, s24
    s_sub_u32       s39, s39, 12
    s_sub_u32       s36, s32, 12
    s_cmp_ge_u32    s32, 12
    s_cselect_b32   s32, s36, s39
    s_branch        .Lpf2_coop_loop
.Lpf2_coop_done:
    s_setprio       0

.Lpf2_fringes:
    ; No more WG barriers below! Mask out inactive sub-waves (m >= M) before fringes & store!
    v_lshrrev_b32   v60, 3, v0                  ; sw (0..23)
    v_mul_lo_u32    v61, v60, 11
    v_lshrrev_b32   v61, 5, v61                 ; m_local (0..7)
    s_lshl_b32      s34, s17, 3                 ; m0
    v_add_nc_u32    v61, s34, v61               ; m
    v_cmp_gt_u32    vcc_lo, s25, v61            ; m < M?
    s_and_saveexec_b32 s36, vcc_lo
    s_cbranch_execz .Lpf2_exit

    ; Per-sub-wave start_pos_m (v51) & t_max_m_excl (v52 = pos_m + 1)
    v_add_nc_u32    v52, 1, v6                  ; pos_m + 1 (exclusive upper bound!)
    v_mov_b32       v51, 0
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lpf2_fr_go
    v_cmp_lt_u32    vcc_lo, s23, v52
    v_subrev_nc_u32 v60, s23, v52
    v_cndmask_b32   v51, v51, v60, vcc_lo       ; start_pos_m = max(0, pos_m + 1 - window)

.Lpf2_fr_go:
    ; Did cooperative loop run at least 1 tile (covered [s31 .. s30), so s31 < s30)?
    s_cmp_lt_u32    s31, s30
    s_cbranch_scc0  .Lpf2_fr_full

    ; 1. Right fringe FIRST (causal diagonal, <= 7 tokens): [s30 .. pos_m + 1 (v52))
    v_mov_b32       v48, s30
    v_mov_b32       v49, v52
    PF2_SCALAR_RANGE v48, v49, rf

    ; 2. Left SWA + head-remainder fringe: [start_pos_m (v51) .. s31)
    v_mov_b32       v48, v51
    v_mov_b32       v49, s31
    PF2_SCALAR_RANGE v48, v49, lf
    s_branch        .Lpf2_fin

.Lpf2_fr_full:
    ; Small seq (< 12 common tokens): full scalar range [start_pos_m (v51) .. pos_m + 1 (v52))
    v_mov_b32       v48, v51
    v_mov_b32       v49, v52
    PF2_SCALAR_RANGE v48, v49, full

.Lpf2_fin:
    s_setprio       0
    ; Guard m < M again in case we branched from s22 < s25
    v_lshrrev_b32   v60, 3, v0
    v_mul_lo_u32    v61, v60, 11
    v_lshrrev_b32   v61, 5, v61
    s_lshl_b32      s34, s17, 3
    v_add_nc_u32    v61, s34, v61
    v_cmp_gt_u32    vcc_lo, s25, v61
    s_and_saveexec_b32 s36, vcc_lo
    s_cbranch_execz .Lpf2_exit

    ; L10: Deferred attention sink merge in exact FP32 + normalize O[0..15]
    v_lshrrev_b32   v61, 12, v7                 ; flat_q
    v_lshlrev_b32   v62, 2, v61                 ; flat_q * 4 B
    global_load_dword v60, v62, s[20:21]        ; sink_logits[flat_q]
    s_waitcnt       vmcnt(0)
    v_max_f32       v62, v1, v60                ; m_new = max(m_ref, sink)
    v_sub_f32       v63, v1, v62                ; m_ref - m_new (<= 0)
    v_mul_f32       v63, s37, v63
    v_exp_f32       v63, v63                    ; alpha in [0, 1]
    v_sub_f32       v60, v60, v62               ; sink - m_new (<= 0)
    v_mul_f32       v60, s37, v60
    v_exp_f32       v60, v60                    ; p_sink in (0, 1]
    v_fma_f32       v2,  v2, v63, v60           ; l_new = l_acc * alpha + p_sink
    v_rcp_f32       v60, v2                     ; 1 / l_new
    v_mul_f32       v60, v63, v60               ; scale_O = alpha / l_new
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mul_f32   v[16+\k], v[16+\k], v60
    .endr

    ; Load gate[flat_q, lane8*16 + 0..15] via 4x coalesced global_load_dwordx4
    v_and_b32       v62, 7, v0                  ; lane8
    v_lshlrev_b32   v63, 9, v61                 ; flat_q * 512 B
    v_lshl_add_u32  v63, v62, 6, v63            ; + lane8 * 64 B
    global_load_dwordx4 v[32:35], v63, s[10:11] offset:0
    global_load_dwordx4 v[36:39], v63, s[10:11] offset:16
    global_load_dwordx4 v[40:43], v63, s[10:11] offset:32
    global_load_dwordx4 v[44:47], v63, s[10:11] offset:48
    s_waitcnt       vmcnt(0)
    .irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        v_mul_f32   v[32+\k], 0xBFB8AA3B, v[32+\k]
        v_exp_f32   v[32+\k], v[32+\k]
        v_add_f32   v[32+\k], 1.0, v[32+\k]
        v_rcp_f32   v[32+\k], v[32+\k]
        v_mul_f32   v[16+\k], v[16+\k], v[32+\k]
    .endr

    ; Store FP32 (s27 == 0) or FP16 (s27 != 0) via coalesced global_store_dwordx4!
    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .Lpf2_store_f16
    global_store_dwordx4 v63, v[16:19], s[12:13] offset:0
    global_store_dwordx4 v63, v[20:23], s[12:13] offset:16
    global_store_dwordx4 v63, v[24:27], s[12:13] offset:32
    global_store_dwordx4 v63, v[28:31], s[12:13] offset:48
    s_endpgm

.Lpf2_store_f16:
    .irp k, 0,1,2,3,4,5,6,7
        v_cvt_pkrtz_f16_f32 v[32+\k], v[16+\k*2+0], v[16+\k*2+1]
    .endr
    v_lshlrev_b32   v63, 8, v61                 ; flat_q * 256 B
    v_lshl_add_u32  v63, v62, 5, v63            ; + lane8 * 32 B
    global_store_dwordx4 v63, v[32:35], s[12:13] offset:0
    global_store_dwordx4 v63, v[36:39], s[12:13] offset:16

.Lpf2_exit:
    s_endpgm


; ============================================================================
; 21. moe_router_fused_bf16_top8 (Stage 1 v1.2a Task 3A)
;     Fuses bf16_gemv_f32 (128 x K) + moe_router_top8_sigmoid_bias into ONE
;     dispatch via cross-WG GL2 atomic last-WG handoff — eliminates 48 full-chip
;     PM4 barriers/tok on M=1 decode!
;
;     User SGPRs (16):
;       s[0:1]   = w_bf16_ptr       (BF16[128, K])
;       s[2:3]   = x_f32_ptr        (FP32[K])
;       s[4:5]   = bias_ptr         (FP32[128], may be 0)
;       s[6:7]   = logits_tmp_ptr   (FP32[128], GTT scratch)
;       s[8:9]   = out_idx_ptr      (U32[8])
;       s[10:11] = out_w_ptr        (FP32[8])
;       s[12:13] = counter_ptr      (U32[1], 4B aligned, init 0; auto-reset to 0)
;       s14      = route_scale_bits (FP32 8.0 = 0x41000000)
;       s15      = (K_eff << 16) | (K & 0xFFFF)  (K_eff==0 or >=8 => 8; K mult of 32)
;     System SGPR: s16 = tgid_x (0..63; 2 rows/WG = 128 experts, 4 waves/SIMD32)
;     Launch: vgprs=32, sgprs=40, user_sgprs=16, lds_bytes=1024, needs_tgid_y=false,
;             grid=(64, 1, 1), block=(32, 1, 1)
; ============================================================================
.globl moe_router_fused_bf16_top8
.p2align 8
.type moe_router_fused_bf16_top8,@function

moe_router_fused_bf16_top8:
    s_cmp_lt_u32    s16, 64
    s_cbranch_scc0  .Lrfb_exit

    ; Unpack top_p_u8 (s37), K_eff (s17), and K (s18)
    s_lshr_b32      s37, s15, 20
    s_and_b32       s37, s37, 0xFF              ; top_p_u8 (0 => OFF)
    s_lshr_b32      s17, s15, 16
    s_and_b32       s17, s17, 0x0F              ; K_eff (0 => 8)
    s_and_b32       s18, s15, 0xFFFF
    s_cmp_eq_u32    s17, 0
    s_cselect_b32   s17, 8, s17
    s_min_u32       s17, s17, 8

    s_lshl_b32      s19, s18, 1                 ; row_stride_bytes = K * 2
    s_mov_b32       s20, 0xFFFF0000             ; BF16 hi-half mask
    s_and_b32       s22, s18, -256              ; k_main = K & ~255

    ; Base row = tgid_x * 2 -> w0_ptr (s[24:25]), w1_ptr (s[26:27])
    s_lshl_b32      s32, s16, 1                 ; row_idx = tgid_x * 2
    s_mul_i32       s24, s32, s19
    s_mul_hi_u32    s25, s32, s19
    s_add_u32       s24, s0, s24
    s_addc_u32      s25, s1, s25
    s_add_u32       s26, s24, s19               ; w1_ptr = w0_ptr + K * 2
    s_addc_u32      s27, s25, 0
    s_mov_b32       s28, s2                     ; x_cur_ptr
    s_mov_b32       s29, s3

    ; Lane byte offsets for 256-elem vectorized loop
    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (8 BF16)
    v_lshlrev_b32   v2, 5, v0                   ; lane * 32 B (first 4 FP32)
    v_add_nc_u32    v3, 16, v2                  ; lane * 32 + 16 B (next 4 FP32)

    v_mov_b32       v4, 0                       ; acc0
    v_mov_b32       v5, 0                       ; acc1
    s_mov_b32       s23, 0                      ; k_cur = 0
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc1  .Lrfb_tail_chk

    ; U12 Depth-2 Ping-Pong Prefetch (Buf A: w0=v[16:19], w1=v[20:23]; Buf B: w0=v[24:27], w1=v[28:31]; 32 VGPRs!)
    global_load_dwordx4 v[16:19], v1, s[24:25]
    global_load_dwordx4 v[20:23], v1, s[26:27]
    s_add_u32       s24, s24, 512
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 512
    s_addc_u32      s27, s27, 0

.Lrfb_k256_loop:
    ; Step A: load x[k], prefetch w[k+256] -> Buf B if another chunk follows, then compute Buf A!
    global_load_dwordx4 v[8:11],  v2, s[28:29]
    global_load_dwordx4 v[12:15], v3, s[28:29]
    s_add_u32       s28, s28, 1024
    s_addc_u32      s29, s29, 0
    s_add_u32       s23, s23, 256
    s_cmp_lt_u32    s23, s22
    s_cbranch_scc0  .Lrfb_tail_A

    global_load_dwordx4 v[24:27], v1, s[24:25]
    global_load_dwordx4 v[28:31], v1, s[26:27]
    s_add_u32       s24, s24, 512
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 512
    s_addc_u32      s27, s27, 0

    s_waitcnt       vmcnt(2)
    .irp j, 0,1,2,3
        v_lshlrev_b32 v6, 16, v[16+\j]
        v_and_b32     v7, s20, v[16+\j]
        v_fma_f32     v4, v6, v[8+\j*2],   v4
        v_fma_f32     v4, v7, v[8+\j*2+1], v4
        v_lshlrev_b32 v6, 16, v[20+\j]
        v_and_b32     v7, s20, v[20+\j]
        v_fma_f32     v5, v6, v[8+\j*2],   v5
        v_fma_f32     v5, v7, v[8+\j*2+1], v5
    .endr

    ; Step B: load x[k], prefetch w[k+256] -> Buf A if another chunk follows, then compute Buf B!
    global_load_dwordx4 v[8:11],  v2, s[28:29]
    global_load_dwordx4 v[12:15], v3, s[28:29]
    s_add_u32       s28, s28, 1024
    s_addc_u32      s29, s29, 0
    s_add_u32       s23, s23, 256
    s_cmp_lt_u32    s23, s22
    s_cbranch_scc0  .Lrfb_tail_B

    global_load_dwordx4 v[16:19], v1, s[24:25]
    global_load_dwordx4 v[20:23], v1, s[26:27]
    s_add_u32       s24, s24, 512
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 512
    s_addc_u32      s27, s27, 0

    s_waitcnt       vmcnt(2)
    .irp j, 0,1,2,3
        v_lshlrev_b32 v6, 16, v[24+\j]
        v_and_b32     v7, s20, v[24+\j]
        v_fma_f32     v4, v6, v[8+\j*2],   v4
        v_fma_f32     v4, v7, v[8+\j*2+1], v4
        v_lshlrev_b32 v6, 16, v[28+\j]
        v_and_b32     v7, s20, v[28+\j]
        v_fma_f32     v5, v6, v[8+\j*2],   v5
        v_fma_f32     v5, v7, v[8+\j*2+1], v5
    .endr
    s_branch        .Lrfb_k256_loop

.Lrfb_tail_A:
    s_waitcnt       vmcnt(0)
    .irp j, 0,1,2,3
        v_lshlrev_b32 v6, 16, v[16+\j]
        v_and_b32     v7, s20, v[16+\j]
        v_fma_f32     v4, v6, v[8+\j*2],   v4
        v_fma_f32     v4, v7, v[8+\j*2+1], v4
        v_lshlrev_b32 v6, 16, v[20+\j]
        v_and_b32     v7, s20, v[20+\j]
        v_fma_f32     v5, v6, v[8+\j*2],   v5
        v_fma_f32     v5, v7, v[8+\j*2+1], v5
    .endr
    s_branch        .Lrfb_tail_chk

.Lrfb_tail_B:
    s_waitcnt       vmcnt(0)
    .irp j, 0,1,2,3
        v_lshlrev_b32 v6, 16, v[24+\j]
        v_and_b32     v7, s20, v[24+\j]
        v_fma_f32     v4, v6, v[8+\j*2],   v4
        v_fma_f32     v4, v7, v[8+\j*2+1], v4
        v_lshlrev_b32 v6, 16, v[28+\j]
        v_and_b32     v7, s20, v[28+\j]
        v_fma_f32     v5, v6, v[8+\j*2],   v5
        v_fma_f32     v5, v7, v[8+\j*2+1], v5
    .endr

.Lrfb_tail_chk:
    s_cmp_lt_u32    s23, s18
    s_cbranch_scc0  .Lrfb_reduce
    v_lshlrev_b32   v16, 1, v0                  ; lane * 2 B (1 BF16)
    v_lshlrev_b32   v17, 2, v0                  ; lane * 4 B (1 FP32)
.Lrfb_k32_loop:
    global_load_dword  v8,  v17, s[28:29]
    global_load_ushort v9,  v16, s[24:25]
    global_load_ushort v10, v16, s[26:27]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v9,  16, v9
    v_lshlrev_b32   v10, 16, v10
    v_fma_f32       v4, v9,  v8, v4
    v_fma_f32       v5, v10, v8, v5
    s_add_u32       s24, s24, 64
    s_addc_u32      s25, s25, 0
    s_add_u32       s26, s26, 64
    s_addc_u32      s27, s27, 0
    s_add_u32       s28, s28, 128
    s_addc_u32      s29, s29, 0
    s_add_u32       s23, s23, 32
    s_cmp_lt_u32    s23, s18
    s_cbranch_scc1  .Lrfb_k32_loop

.Lrfb_reduce:
    AUX_WAVE32_SUM  v4, v6
    AUX_WAVE32_SUM  v5, v6

    ; Lane 0 stores both logits with glc (write-through L0/L1 straight to GL2!)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s33, vcc_lo
    v_lshlrev_b32   v6, 2, s32                  ; row_idx * 4 B
    global_store_dword v6, v4, s[6:7] glc dlc
    global_store_dword v6, v5, s[6:7] offset:4 glc dlc
    s_or_b32        exec_lo, exec_lo, s33

    ; Phase 2: Ensure both logit stores are visible in GL2 before atomic handoff!
    s_waitcnt_vscnt null, 0

    ; Lane 0 increments *counter_ptr; last WG (old == 63) resets counter & runs Top-8!
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s33, vcc_lo
    v_mov_b32       v6, 0
    v_mov_b32       v7, 1
    global_atomic_add v8, v6, v7, s[12:13] glc
    s_waitcnt       vmcnt(0)
    v_readfirstlane_b32 s34, v8                 ; old counter (0..63)
    s_or_b32        exec_lo, exec_lo, s33

    s_cmp_eq_u32    s34, 63
    s_cbranch_scc0  .Lrfb_exit

    ; Last WG: atomically subtract 64 from *counter_ptr (resets to 0 for next vlayer)
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s33, vcc_lo
    v_mov_b32       v6, 0
    v_mov_b32       v7, 64
    global_atomic_sub v6, v7, s[12:13]
    s_or_b32        exec_lo, exec_lo, s33

    ; Phase 3: Wave32 sigmoid + bias + exact register Top-8 + --turbo-topk + normalize
    ; Load all 128 logits directly from GL2 (glc dlc bypasses stale L0/L1 lines!)
    v_lshlrev_b32   v2, 2, v0                   ; lane * 4 (base expert idx; v1 already = lane * 16 B)
    global_load_dwordx4 v[4:7], v1, s[6:7] glc dlc
    s_or_b32        s33, s4, s5                 ; has_bias?
    s_cmp_eq_u32    s33, 0
    s_cbranch_scc1  .Lrfb_no_bias
    global_load_dwordx4 v[8:11], v1, s[4:5]
    s_waitcnt       vmcnt(0)
    s_branch        .Lrfb_sig
.Lrfb_no_bias:
    v_mov_b32       v8,  0
    v_mov_b32       v9,  0
    v_mov_b32       v10, 0
    v_mov_b32       v11, 0
    s_waitcnt       vmcnt(0)

.Lrfb_sig:
    .irp k, 0,1,2,3
        v_mul_f32   v[4+\k], 0xBFB8AA3B, v[4+\k]
        v_exp_f32   v[4+\k], v[4+\k]
        v_add_f32   v[4+\k], 1.0, v[4+\k]
        v_rcp_f32   v[4+\k], v[4+\k]
        v_add_f32   v[8+\k], v[4+\k], v[8+\k]
    .endr
    ds_write_b128   v1, v[4:7]                  ; LDS[0..511] = raw scores
    s_waitcnt       lgkmcnt(0)

    .irp k, 0,1,2,3,4,5,6,7
        v_mov_b32       v12, v8
        v_mov_b32       v13, v2
        .irp s, 1,2,3
            v_cmp_gt_f32    vcc_lo, v[8+\s], v12
            v_cndmask_b32   v12, v12, v[8+\s], vcc_lo
            v_add_nc_u32    v3, \s, v2
            v_cndmask_b32   v13, v13, v3, vcc_lo
        .endr
        .irp xm, 1, 2, 4, 8
            v_mov_b32_dpp   v14, v12 row_xmask:\xm row_mask:0xf bank_mask:0xf
            v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
            v_cmp_gt_f32    vcc_lo, v14, v12
            v_cmp_eq_f32    s35, v14, v12
            v_cmp_lt_u32    s36, v15, v13
            s_and_b32       s35, s35, s36
            s_or_b32        vcc_lo, vcc_lo, s35
            v_cndmask_b32   v12, v12, v14, vcc_lo
            v_cndmask_b32   v13, v13, v15, vcc_lo
        .endr
        v_permlanex16_b32 v14, v12, 0, 0
        v_permlanex16_b32 v15, v13, 0, 0
        v_cmp_gt_f32    vcc_lo, v14, v12
        v_cmp_eq_f32    s35, v14, v12
        v_cmp_lt_u32    s36, v15, v13
        s_and_b32       s35, s35, s36
        s_or_b32        vcc_lo, vcc_lo, s35
        v_cndmask_b32   v12, v12, v14, vcc_lo
        v_cndmask_b32   v13, v13, v15, vcc_lo

        v_mov_b32       v5, 0xFF800000
        .irp s, 0,1,2,3
            v_add_nc_u32    v6, \s, v2
            v_cmp_eq_u32    vcc_lo, v6, v13
            v_cndmask_b32   v[8+\s], v[8+\s], v5, vcc_lo
        .endr

        v_cmp_eq_u32    vcc_lo, 0, v0
        s_and_saveexec_b32 s33, vcc_lo
        s_cmp_lt_u32    \k, s17
        s_cbranch_scc0  .Lrfb_prune_\k
        v_lshlrev_b32   v6, 2, v13
        ds_read_b32     v[16+\k], v6
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v13, s[8:9]
        s_branch        .Lrfb_kdn_\k
.Lrfb_prune_\k:
        v_mov_b32       v[16+\k], 0
        v_mov_b32       v6, 0xFFFFFFFF
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v6, s[8:9]
.Lrfb_kdn_\k:
        s_or_b32        exec_lo, exec_lo, s33
    .endr

    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s33, vcc_lo
    s_cbranch_execz .Lrfb_exit
    s_waitcnt       lgkmcnt(0)

    v_add_f32       v4, v16, v17
    v_add_f32       v5, v18, v19
    v_add_f32       v6, v20, v21
    v_add_f32       v7, v22, v23
    v_add_f32       v4, v4, v5
    v_add_f32       v6, v6, v7
    v_add_f32       v4, v4, v6

    ; Optional --expert-top-p dynamic confidence pruning in RAW probability order (min 2..max K_eff; OFF when s37==0!)
    s_cmp_eq_u32    s37, 0
    s_cbranch_scc1  .Lrfb_norm
    v_cvt_f32_u32   v5, s37
    v_mul_f32       v5, 0x3B800000, v5          ; top_p_u8 / 256.0f
    v_mul_f32       v5, v5, v4                  ; target = p * total_sum
    v_mov_b32       v6, 0                       ; cum = 0.0f
    v_mov_b32       v9, 0                       ; keep_mask = 0 (bits 0..7)
    v_mov_b32       v11, 1
    s_mov_b32       s35, 0                      ; kept_count = 0
.Lrfb_tp_loop:
    v_mov_b32       v7, 0xBF800000              ; best_val = -1.0f
    v_mov_b32       v8, 8                       ; best_slot = 8
    .irp k, 0,1,2,3,4,5,6,7
        v_cmp_gt_f32    vcc_lo, v[16+\k], v7
        v_cndmask_b32   v7, v7, v[16+\k], vcc_lo
        v_mov_b32       v10, \k
        v_cndmask_b32   v8, v8, v10, vcc_lo
    .endr
    v_cmp_lt_f32    vcc_lo, 0, v7               ; best_val > 0.0f?
    s_cbranch_vccz  .Lrfb_tp_done
    v_add_f32       v6, v6, v7                  ; cum += best_val
    v_lshlrev_b32   v10, v8, v11                ; 1 << best_slot
    v_or_b32        v9, v9, v10
    .irp k, 0,1,2,3,4,5,6,7
        v_cmp_eq_u32    vcc_lo, \k, v8
        v_or_b32        v10, 0x80000000, v[16+\k]
        v_cndmask_b32   v[16+\k], v[16+\k], v10, vcc_lo
    .endr
    s_add_u32       s35, s35, 1
    s_cmp_lt_u32    s35, 2
    s_cbranch_scc1  .Lrfb_tp_loop               ; always keep min 2 active experts
    s_cmp_ge_u32    s35, 8
    s_cbranch_scc1  .Lrfb_tp_done
    v_cmp_ge_f32    vcc_lo, v6, v5
    s_cbranch_vccz  .Lrfb_tp_loop
.Lrfb_tp_done:
    v_mov_b32       v8, 0xFFFFFFFF
    .irp k, 0,1,2,3,4,5,6,7
        v_and_b32       v10, (1 << \k), v9
        v_cmp_ne_u32    vcc_lo, 0, v10
        s_cbranch_vccz  .Lrfb_tp_drop_\k
        v_and_b32       v[16+\k], 0x7FFFFFFF, v[16+\k]
        s_branch        .Lrfb_tp_dn_\k
.Lrfb_tp_drop_\k:
        v_mov_b32       v[16+\k], 0
        v_mov_b32       v7, (\k * 4)
        global_store_dword v7, v8, s[8:9]
.Lrfb_tp_dn_\k:
    .endr
    v_mov_b32       v4, v6                      ; surviving sum!

.Lrfb_norm:
    v_add_f32       v4, 0x1E3CE508, v4          ; + 1e-20
    v_rcp_f32       v4, v4
    v_mul_f32       v4, s14, v4                 ; route_scale / (sum + 1e-20)
    .irp k, 0,1,2,3,4,5,6,7
        v_mul_f32   v[16+\k], v[16+\k], v4
    .endr
    v_mov_b32       v5, 0
    global_store_dwordx4 v5, v[16:19], s[10:11]
    global_store_dwordx4 v5, v[20:23], s[10:11] offset:16

.Lrfb_exit:
    s_waitcnt_vscnt null, 0
    s_endpgm


; ============================================================================
; 22. sconv4_bulk_copy_vec4 (Stage 2 v1.2b Task 6A)
;     Descriptor-driven 16-byte (dwordx4) vectorized GPU bulk copy.
;     Replaces CPU-side commit_sconv_branch with a single zero-sync GPU dispatch.
;
;     Descriptor layout (ik2_copy_desc_t, 32 bytes each):
;       +0 : uint64_t dst_va     (16-byte aligned)
;       +8 : uint64_t src_va     (16-byte aligned)
;       +16: uint32_t num_vec4   (number of 16-byte vectors to copy)
;       +20: uint32_t pad[3]
;
;     User SGPRs (4):
;       s[0:1] = descs_ptr (ik2_copy_desc_t[num_descs])
;       s2     = num_descs
;       s3     = flags     (0 = default)
;     System SGPR: s4 = tgid_x (0..num_descs-1)
;     Launch: vgprs=16, sgprs=24, user_sgprs=4, lds_bytes=0, needs_tgid_y=false,
;             grid=(num_descs, 1, 1), block=(64, 1, 1)
; ============================================================================
.globl sconv4_bulk_copy_vec4
.p2align 8
.type sconv4_bulk_copy_vec4,@function

sconv4_bulk_copy_vec4:
    s_cmp_lt_u32    s4, s2
    s_cbranch_scc0  .Lsbc_exit

    s_lshl_b32      s5, s4, 5                   ; tgid_x * 32 B
    s_add_u32       s6, s0, s5
    s_addc_u32      s7, s1, 0
    s_load_dwordx4  s[8:11], s[6:7], 0x0        ; s[8:9]=dst_va, s[10:11]=src_va
    s_load_dword    s12,     s[6:7], 0x10       ; s12=num_vec4
    s_waitcnt       lgkmcnt(0)
    s_cmp_eq_u32    s12, 0
    s_cbranch_scc1  .Lsbc_exit

    v_lshlrev_b32   v1, 4, v0                   ; tid * 16 B
    s_and_b32       s13, s12, -64               ; n_main = num_vec4 & ~63
    s_mov_b32       s14, 0
    s_cmp_eq_u32    s13, 0
    s_cbranch_scc1  .Lsbc_tail

.Lsbc_main:
    global_load_dwordx4 v[4:7], v1, s[10:11]
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v1, v[4:7], s[8:9]
    s_add_u32       s10, s10, 1024
    s_addc_u32      s11, s11, 0
    s_add_u32       s8,  s8,  1024
    s_addc_u32      s9,  s9,  0
    s_add_u32       s14, s14, 64
    s_cmp_lt_u32    s14, s13
    s_cbranch_scc1  .Lsbc_main

.Lsbc_tail:
    s_sub_u32       s15, s12, s14               ; rem = 0..63
    s_cmp_eq_u32    s15, 0
    s_cbranch_scc1  .Lsbc_exit
    v_cmp_gt_u32    vcc_lo, s15, v0             ; tid < rem
    s_and_saveexec_b32 s16, vcc_lo
    s_cbranch_execz .Lsbc_exit
    global_load_dwordx4 v[4:7], v1, s[10:11]
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v1, v[4:7], s[8:9]

.Lsbc_exit:
    s_endpgm


; ============================================================================
; 23. logits_topk_stats_m (Stage 2 v1.2b Task 6A)
;     Exact GPU argmax, max_val, p1, sum_exp, and Top-K (K=1..16) ids + probs
;     over FP32[M, V] logits in 1 WG/row (block=256) — eliminates CPU scans!
;
;     Output struct per row m (ik2_logit_stats_t, 144 bytes):
;       +0  : uint32_t argmax_id
;       +4  : float    max_val
;       +8  : float    p1          (1.0f / sum_exp)
;       +12 : float    sum_exp     (sum_i exp(logit[i] - max_val))
;       +16 : uint32_t topk_ids[16]    (K..15 = 0xFFFFFFFFu)
;       +80 : float    topk_probs[16]  (K..15 = 0.0f)
;
;     User SGPRs (7):
;       s[0:1] = logits_ptr     (FP32[M, V])
;       s[2:3] = out_stats_ptr  (ik2_logit_stats_t[M], 144 B/row)
;       s4     = V              (vocab size, >= 1, e.g. 32768)
;       s5     = M              (>= 1)
;       s6     = K              (1..16; 0 or >16 clamped to 16)
;     System SGPR: s7 = tgid_x (row m, 0..M-1)
;     Launch: vgprs=32, sgprs=32, user_sgprs=7, lds_bytes=3072, needs_tgid_y=false,
;             grid=(M, 1, 1), block=(256, 1, 1)
; ============================================================================
.globl logits_topk_stats_m
.p2align 8
.type logits_topk_stats_m,@function

logits_topk_stats_m:
    s_cmp_lt_u32    s7, s5
    s_cbranch_scc0  .Llts_exit
    s_cmp_eq_u32    s4, 0
    s_cbranch_scc1  .Llts_exit

    ; Bit 31 of s6 = 1-pass argmax + finiteness-only mode (skips Pass 1.5 Top-K & Pass 2!)
    s_lshr_b32      s23, s6, 31                 ; argmax_only flag
    s_and_b32       s6, s6, 0x7FFFFFFF
    ; Clamp K (s6) to [1, 16] (0 => 16)
    s_cmp_eq_u32    s6, 0
    s_cselect_b32   s6, 16, s6
    s_min_u32       s6, s6, 16

    ; Advance logits_ptr += m * V * 4, out_stats_ptr += m * 144
    s_mul_i32       s8, s7, s4
    s_mul_hi_u32    s9, s7, s4
    s_lshl_b64      s[8:9], s[8:9], 2
    s_add_u32       s0, s0, s8
    s_addc_u32      s1, s1, s9
    s_mul_i32       s8, s7, 144
    s_add_u32       s2, s2, s8
    s_addc_u32      s3, s3, 0

    v_and_b32       v1, 31, v0                  ; lane (0..31)
    v_lshrrev_b32   v2, 5, v0                   ; wave (0..7)
    v_lshlrev_b32   v3, 4, v0                   ; tid * 16 B (dwordx4 offset)

    ; ------------------------------------------------------------------
    ; Pass 1: Parallel max + argmax + finiteness check over V -> local Top-1 (v4=val, v5=idx)
    ; ------------------------------------------------------------------
    v_mov_b32       v4, 0xFF800000              ; -inf
    v_mov_b32       v5, 0xFFFFFFFF              ; invalid idx
    s_mov_b32       s22, 0                      ; non-finite lane mask (NaN or Inf)
    s_and_b32       s8, s4, -1024               ; v_main = V & ~1023
    s_mov_b32       s9, 0                       ; i_base = 0
    s_mov_b32       s10, s0
    s_mov_b32       s11, s1
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llts_p1_tail

.Llts_p1_vec:
    global_load_dwordx4 v[8:11], v3, s[10:11]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v7, 2, v0                   ; tid * 4
    v_add_nc_u32    v7, s9, v7                  ; i_base + tid * 4
    .irp c, 0,1,2,3
        v_and_b32       v12, 0x7F800000, v[8+\c]
        v_cmp_eq_u32    vcc_lo, 0x7F800000, v12
        s_or_b32        s22, s22, vcc_lo
        v_cmp_gt_f32    vcc_lo, v[8+\c], v4
        v_cndmask_b32   v4, v4, v[8+\c], vcc_lo
        v_add_nc_u32    v12, \c, v7
        v_cndmask_b32   v5, v5, v12, vcc_lo
    .endr
    s_add_u32       s10, s10, 4096
    s_addc_u32      s11, s11, 0
    s_add_u32       s9,  s9,  1024
    s_cmp_lt_u32    s9,  s8
    s_cbranch_scc1  .Llts_p1_vec

.Llts_p1_tail:
    s_cmp_lt_u32    s9, s4
    s_cbranch_scc0  .Llts_p1_reduce
.Llts_p1_tloop:
    v_add_nc_u32    v7, s9, v0                  ; idx = i_base + tid
    v_cmp_gt_u32    vcc_lo, s4, v7              ; idx < V
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 2, v7
    global_load_dword v8, v12, s[0:1]
    s_waitcnt       vmcnt(0)
    v_and_b32       v12, 0x7F800000, v8
    v_cmp_eq_u32    vcc_lo, 0x7F800000, v12
    s_or_b32        s22, s22, vcc_lo
    v_cmp_gt_f32    vcc_lo, v8, v4
    v_cndmask_b32   v4, v4, v8, vcc_lo
    v_cndmask_b32   v5, v5, v7, vcc_lo
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s9, s9, 256
    s_cmp_lt_u32    s9, s4
    s_cbranch_scc1  .Llts_p1_tloop

.Llts_p1_reduce:
    ; Save every thread's local Top-1 (v4, v5) to LDS[128 + tid*8] (skip when argmax_only)
    s_cmp_lg_u32    s23, 0
    s_cbranch_scc1  .Llts_p1_skip_lds
    v_lshlrev_b32   v12, 3, v0
    v_add_nc_u32    v12, 128, v12
    ds_write_b32    v12, v4
    ds_write_b32    v12, v5 offset:4
.Llts_p1_skip_lds:

    ; Wave32 argmax reduction -> v13 (val), v14 (idx) (zero-DS DPP16!)
    v_mov_b32       v13, v4
    v_mov_b32       v14, v5
    .irp xm, 1, 2, 4, 8
        v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v16, v14 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_cmp_gt_f32    vcc_lo, v15, v13
        v_cmp_eq_f32    s18, v15, v13
        v_cmp_lt_u32    s19, v16, v14
        s_and_b32       s18, s18, s19
        s_or_b32        vcc_lo, vcc_lo, s18
        v_cndmask_b32   v13, v13, v15, vcc_lo
        v_cndmask_b32   v14, v14, v16, vcc_lo
    .endr
    v_permlanex16_b32 v15, v13, 0, 0
    v_permlanex16_b32 v16, v14, 0, 0
    v_cmp_gt_f32    vcc_lo, v15, v13
    v_cmp_eq_f32    s18, v15, v13
    v_cmp_lt_u32    s19, v16, v14
    s_and_b32       s18, s18, s19
    s_or_b32        vcc_lo, vcc_lo, s18
    v_cndmask_b32   v13, v13, v15, vcc_lo
    v_cndmask_b32   v14, v14, v16, vcc_lo

    ; Lane 0 of each wave writes wave max/argmax to LDS[wave * 8] and non-finite flag to LDS[80 + wave * 4]
    s_cmp_lg_u32    s22, 0
    s_cselect_b32   s22, 1, 0
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 3, v2
    ds_write_b32    v12, v13
    ds_write_b32    v12, v14 offset:4
    v_lshlrev_b32   v12, 2, v2
    v_add_nc_u32    v12, 80, v12
    v_mov_b32       v15, s22
    ds_write_b32    v12, v15
    s_or_b32        exec_lo, exec_lo, s18
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; ------------------------------------------------------------------
    ; Pass 1.5 (Wave 0 only):
    ;   1) Reduce 8 wave maxima -> LDS[64]=global_max, LDS[68]=global_argmax
    ;   2) If argmax_only (s23 != 0): write header (sum_exp=NaN if any non-finite, else 1.0) & EXIT!
    ;   3) Otherwise run K parallel argmaxes over LDS[128..2175] -> T_K
    ; ------------------------------------------------------------------
    v_readfirstlane_b32 s18, v2                 ; wave_id
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Llts_w0_p15
    s_cmp_lg_u32    s23, 0
    s_cbranch_scc1  .Llts_exit
    s_branch        .Llts_p15_done

.Llts_w0_p15:
    ; Reduce 8 waves (lanes 0..7 load LDS[lane*8] and LDS[80 + lane*4], lanes 8..31 use -inf / 0)
    v_mov_b32       v13, 0xFF800000
    v_mov_b32       v14, 0xFFFFFFFF
    v_mov_b32       v17, 0
    v_cmp_gt_u32    vcc_lo, 8, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 3, v1
    ds_read_b32     v13, v12
    ds_read_b32     v14, v12 offset:4
    v_lshlrev_b32   v12, 2, v1
    v_add_nc_u32    v12, 80, v12
    ds_read_b32     v17, v12
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s18
    .irp xm, 1, 2, 4
        v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v16, v14 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v18, v17 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_or_b32        v17, v17, v18
        v_cmp_gt_f32    vcc_lo, v15, v13
        v_cmp_eq_f32    s18, v15, v13
        v_cmp_lt_u32    s19, v16, v14
        s_and_b32       s18, s18, s19
        s_or_b32        vcc_lo, vcc_lo, s18
        v_cndmask_b32   v13, v13, v15, vcc_lo
        v_cndmask_b32   v14, v14, v16, vcc_lo
    .endr

    ; Fast 1-pass exit for greedy T==0 verification (zero Pass 2 VMEM re-read!)
    s_cmp_lg_u32    s23, 0
    s_cbranch_scc0  .Llts_w0_full
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_cmp_ne_u32    vcc_lo, 0, v17
    v_mov_b32       v8,  v14                    ; argmax_id
    v_mov_b32       v9,  v13                    ; max_val (un-softcapped; monotonic argmax!)
    v_mov_b32       v10, 0x3F800000             ; p1 = 1.0f
    v_mov_b32       v15, 0x7FC00000             ; NaN
    v_cndmask_b32   v11, 0x3F800000, v15, vcc_lo ; sum_exp = 1.0f (all finite) or NaN!
    v_mov_b32       v12, 0
    global_store_dwordx4 v12, v[8:11], s[2:3]
    s_or_b32        exec_lo, exec_lo, s18
    s_branch        .Llts_exit

.Llts_w0_full:
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v12, 64
    ds_write_b32    v12, v13                    ; LDS[64] = global_max
    ds_write_b32    v12, v14 offset:4           ; LDS[68] = global_argmax
    v_mov_b32       v15, 0
    ds_write_b32    v12, v15 offset:12          ; LDS[76] = overflow_cnt = 0
    ds_write_b32    v12, v17 offset:16          ; LDS[80] = non_finite_mask
    s_or_b32        exec_lo, exec_lo, s18

    ; Find K-th largest among the 256 thread maxima in LDS[128..2175] -> T_K (LDS[72])
    s_mov_b32       s17, 0                      ; k = 0..K-1
.Llts_tk_loop:
    v_mov_b32       v13, 0xFF800000             ; lane best val
    v_mov_b32       v14, 0xFFFFFFFF             ; lane best idx
    v_mov_b32       v17, 0xFFFFFFFF             ; lane best slot
    s_mov_b32       s20, 0                      ; base = 0, 32, ..., 224
.Llts_tk_scan:
    v_add_nc_u32    v18, s20, v1                ; slot = base + lane
    v_lshlrev_b32   v12, 3, v18
    v_add_nc_u32    v12, 128, v12
    ds_read_b32     v15, v12
    ds_read_b32     v16, v12 offset:4
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_f32    vcc_lo, v15, v13
    v_cmp_eq_f32    s18, v15, v13
    v_cmp_lt_u32    s19, v16, v14
    s_and_b32       s18, s18, s19
    s_or_b32        vcc_lo, vcc_lo, s18
    v_cndmask_b32   v13, v13, v15, vcc_lo
    v_cndmask_b32   v14, v14, v16, vcc_lo
    v_cndmask_b32   v17, v17, v18, vcc_lo
    s_add_u32       s20, s20, 32
    s_cmp_lt_u32    s20, 256
    s_cbranch_scc1  .Llts_tk_scan

    ; Wave32 argmax of (v13, v14, v17)
    .irp xm, 1, 2, 4, 8
        v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v16, v14 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v18, v17 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_cmp_gt_f32    vcc_lo, v15, v13
        v_cmp_eq_f32    s18, v15, v13
        v_cmp_lt_u32    s19, v16, v14
        s_and_b32       s18, s18, s19
        s_or_b32        vcc_lo, vcc_lo, s18
        v_cndmask_b32   v13, v13, v15, vcc_lo
        v_cndmask_b32   v14, v14, v16, vcc_lo
        v_cndmask_b32   v17, v17, v18, vcc_lo
    .endr
    v_permlanex16_b32 v15, v13, 0, 0
    v_permlanex16_b32 v16, v14, 0, 0
    v_permlanex16_b32 v18, v17, 0, 0
    v_cmp_gt_f32    vcc_lo, v15, v13
    v_cmp_eq_f32    s18, v15, v13
    v_cmp_lt_u32    s19, v16, v14
    s_and_b32       s18, s18, s19
    s_or_b32        vcc_lo, vcc_lo, s18
    v_cndmask_b32   v13, v13, v15, vcc_lo
    v_cndmask_b32   v14, v14, v16, vcc_lo
    v_cndmask_b32   v17, v17, v18, vcc_lo

    ; Lane 0 masks winning slot in LDS[128 + v17*8] to -inf and updates LDS[72]=T_K
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 3, v17
    v_add_nc_u32    v12, 128, v12
    v_mov_b32       v15, 0xFF800000
    ds_write_b32    v12, v15
    v_mov_b32       v12, 72
    ds_write_b32    v12, v13                    ; LDS[72] = T_K (updated each k, final is k=K-1)
    s_or_b32        exec_lo, exec_lo, s18
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s17, s17, 1
    s_cmp_lt_u32    s17, s6
    s_cbranch_scc1  .Llts_tk_loop

.Llts_p15_done:
    s_barrier

    ; Restore all 256 threads' (v4, v5) into LDS[128 + tid*8] and load global_max (s13), T_K (s14)
    v_lshlrev_b32   v12, 3, v0
    v_add_nc_u32    v12, 128, v12
    ds_write_b32    v12, v4
    ds_write_b32    v12, v5 offset:4
    v_mov_b32       v12, 64
    ds_read_b32     v13, v12                    ; global_max
    ds_read_b32     v14, v12 offset:8           ; T_K
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s13, v13                ; global_max
    v_readfirstlane_b32 s14, v14                ; T_K
    s_barrier

    ; ------------------------------------------------------------------
    ; Pass 2: sum_exp + exact overflow harvesting (x >= T_K && idx != v5)
    ; ------------------------------------------------------------------
    s_mov_b32       s12, 0x3FB8AA3B             ; log2(e)
    v_mov_b32       v6, 0                       ; sum_exp
    s_mov_b32       s9, 0
    s_mov_b32       s10, s0
    s_mov_b32       s11, s1
    s_cmp_eq_u32    s8, 0
    s_cbranch_scc1  .Llts_p2_tail

.Llts_p2_vec:
    global_load_dwordx4 v[8:11], v3, s[10:11]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v7, 2, v0
    v_add_nc_u32    v7, s9, v7
    .irp c, 0,1,2,3
        v_sub_f32       v15, v[8+\c], s13
        v_mul_f32       v15, s12, v15
        v_exp_f32       v15, v15
        v_add_f32       v6,  v6,  v15
        ; Harvest if x >= T_K && idx != local_max_idx (v5)
        v_add_nc_u32    v16, \c, v7
        v_cmp_le_f32    vcc_lo, s14, v[8+\c]    ; T_K <= x
        v_cmp_ne_u32    s18, v16, v5
        s_and_b32       vcc_lo, vcc_lo, s18
        s_cbranch_vccz  .Llts_p2_noov_\c
        s_and_saveexec_b32 s19, vcc_lo
        v_mov_b32       v17, 76
        v_mov_b32       v18, 1
        ds_add_rtn_u32  v19, v17, v18           ; old overflow_cnt
        s_waitcnt       lgkmcnt(0)
        v_cmp_gt_u32    vcc_lo, 64, v19         ; slot < 64
        s_and_b32       exec_lo, exec_lo, vcc_lo
        v_lshlrev_b32   v17, 3, v19
        v_add_nc_u32    v17, 2176, v17
        ds_write_b32    v17, v[8+\c]
        ds_write_b32    v17, v16 offset:4
        s_or_b32        exec_lo, exec_lo, s19
.Llts_p2_noov_\c:
    .endr
    s_add_u32       s10, s10, 4096
    s_addc_u32      s11, s11, 0
    s_add_u32       s9,  s9,  1024
    s_cmp_lt_u32    s9,  s8
    s_cbranch_scc1  .Llts_p2_vec

.Llts_p2_tail:
    s_cmp_lt_u32    s9, s4
    s_cbranch_scc0  .Llts_p2_reduce
.Llts_p2_tloop:
    v_add_nc_u32    v7, s9, v0
    v_cmp_gt_u32    vcc_lo, s4, v7
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 2, v7
    global_load_dword v8, v12, s[0:1]
    s_waitcnt       vmcnt(0)
    v_sub_f32       v15, v8, s13
    v_mul_f32       v15, s12, v15
    v_exp_f32       v15, v15
    v_add_f32       v6,  v6,  v15
    v_cmp_le_f32    vcc_lo, s14, v8
    v_cmp_ne_u32    s19, v7, v5
    s_and_b32       vcc_lo, vcc_lo, s19
    s_cbranch_vccz  .Llts_p2_tnoov
    s_and_saveexec_b32 s20, vcc_lo
    v_mov_b32       v17, 76
    v_mov_b32       v18, 1
    ds_add_rtn_u32  v19, v17, v18
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_u32    vcc_lo, 64, v19
    s_and_b32       exec_lo, exec_lo, vcc_lo
    v_lshlrev_b32   v17, 3, v19
    v_add_nc_u32    v17, 2176, v17
    ds_write_b32    v17, v8
    ds_write_b32    v17, v7 offset:4
    s_or_b32        exec_lo, exec_lo, s20
.Llts_p2_tnoov:
    s_or_b32        exec_lo, exec_lo, s18
    s_add_u32       s9, s9, 256
    s_cmp_lt_u32    s9, s4
    s_cbranch_scc1  .Llts_p2_tloop

.Llts_p2_reduce:
    ; Reduce sum_exp across Wave32 -> LDS[wave * 4]
    AUX_WAVE32_SUM  v6, v15
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 2, v2
    ds_write_b32    v12, v6
    s_or_b32        exec_lo, exec_lo, s18
    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; ------------------------------------------------------------------
    ; Final Stage (Wave 0 only):
    ;   1) Sum all 8 waves' sum_exp -> inv_sum_exp (s15)
    ;   2) Write header { argmax_id, max_val, p1, sum_exp }
    ;   3) Exact Top-K over 256 + min(overflow_cnt, 64) candidates in LDS!
    ; ------------------------------------------------------------------
    v_readfirstlane_b32 s18, v2
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc0  .Llts_exit

    v_mov_b32       v6, 0
    v_cmp_gt_u32    vcc_lo, 8, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 2, v1
    ds_read_b32     v6, v12
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s18
    AUX_WAVE32_SUM  v6, v15                     ; v6 = total sum_exp (in all lanes!)
    v_rcp_f32       v15, v6                     ; inv_sum_exp = p1
    v_readfirstlane_b32 s15, v15                ; s15 = inv_sum_exp

    ; Read global_argmax (LDS[68]), overflow_cnt (LDS[76]), and non_finite_mask (LDS[80])
    v_mov_b32       v12, 68
    ds_read_b32     v16, v12                    ; global_argmax
    ds_read_b32     v17, v12 offset:8           ; overflow_cnt
    ds_read_b32     v19, v12 offset:12          ; non_finite_mask
    s_waitcnt       lgkmcnt(0)
    v_readfirstlane_b32 s16, v17                ; overflow_cnt
    s_cmp_gt_u32    s16, 64
    s_cselect_b32   s22, 1, 0                   ; s22 = 1 iff 64-slot Top-K overflowed
    s_min_u32       s16, s16, 64
    s_add_u32       s16, s16, 256               ; total_cands (256..320)

    ; Lane 0 writes header: [argmax_id, max_val, p1, sum_exp (NaN if any non-finite logit!)]
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_cmp_ne_u32    vcc_lo, 0, v19
    v_mov_b32       v8,  v16                    ; argmax_id
    v_mov_b32       v9,  s13                    ; max_val
    v_mov_b32       v10, s15                    ; p1 = 1.0 / sum_exp
    v_mov_b32       v15, 0x7FC00000             ; NaN
    v_cndmask_b32   v11, v6, v15, vcc_lo        ; poison sum_exp if any +-Inf or NaN
    v_mov_b32       v12, 0
    global_store_dwordx4 v12, v[8:11], s[2:3]
    s_or_b32        exec_lo, exec_lo, s18

    ; Exact Top-K extraction over LDS[128 .. 128 + total_cands*8]
    s_mov_b32       s17, 0                      ; k = 0..K-1
.Llts_fk_loop:
    v_mov_b32       v13, 0xFF800000
    v_mov_b32       v14, 0xFFFFFFFF
    v_mov_b32       v17, 0xFFFFFFFF
    s_mov_b32       s20, 0
.Llts_fk_scan:
    v_add_nc_u32    v18, s20, v1                ; slot
    v_cmp_gt_u32    vcc_lo, s16, v18            ; slot < total_cands
    s_and_saveexec_b32 s21, vcc_lo
    v_lshlrev_b32   v12, 3, v18
    v_add_nc_u32    v12, 128, v12
    ds_read_b32     v15, v12
    ds_read_b32     v16, v12 offset:4
    s_waitcnt       lgkmcnt(0)
    v_cmp_gt_f32    vcc_lo, v15, v13
    v_cmp_eq_f32    s18, v15, v13
    v_cmp_lt_u32    s19, v16, v14
    s_and_b32       s18, s18, s19
    s_or_b32        vcc_lo, vcc_lo, s18
    v_cndmask_b32   v13, v13, v15, vcc_lo
    v_cndmask_b32   v14, v14, v16, vcc_lo
    v_cndmask_b32   v17, v17, v18, vcc_lo
    s_or_b32        exec_lo, exec_lo, s21
    s_add_u32       s20, s20, 32
    s_cmp_lt_u32    s20, s16
    s_cbranch_scc1  .Llts_fk_scan

    .irp xm, 1, 2, 4, 8
        v_mov_b32_dpp   v15, v13 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v16, v14 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_mov_b32_dpp   v18, v17 row_xmask:\xm row_mask:0xf bank_mask:0xf
        v_cmp_gt_f32    vcc_lo, v15, v13
        v_cmp_eq_f32    s18, v15, v13
        v_cmp_lt_u32    s19, v16, v14
        s_and_b32       s18, s18, s19
        s_or_b32        vcc_lo, vcc_lo, s18
        v_cndmask_b32   v13, v13, v15, vcc_lo
        v_cndmask_b32   v14, v14, v16, vcc_lo
        v_cndmask_b32   v17, v17, v18, vcc_lo
    .endr
    v_permlanex16_b32 v15, v13, 0, 0
    v_permlanex16_b32 v16, v14, 0, 0
    v_permlanex16_b32 v18, v17, 0, 0
    v_cmp_gt_f32    vcc_lo, v15, v13
    v_cmp_eq_f32    s18, v15, v13
    v_cmp_lt_u32    s19, v16, v14
    s_and_b32       s18, s18, s19
    s_or_b32        vcc_lo, vcc_lo, s18
    v_cndmask_b32   v13, v13, v15, vcc_lo
    v_cndmask_b32   v14, v14, v16, vcc_lo
    v_cndmask_b32   v17, v17, v18, vcc_lo

    ; Lane 0 masks winning slot in LDS, computes prob, and writes topk_ids[k] & topk_probs[k]
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_lshlrev_b32   v12, 3, v17
    v_add_nc_u32    v12, 128, v12
    v_mov_b32       v15, 0xFF800000
    ds_write_b32    v12, v15
    v_sub_f32       v15, v13, s13
    v_mul_f32       v15, s12, v15
    v_exp_f32       v15, v15
    v_mul_f32       v15, s15, v15               ; prob = exp(val - max) / sum_exp
    v_lshlrev_b32   v12, 2, s17                 ; k * 4 B
    global_store_dword v12, v14, s[2:3] offset:16
    global_store_dword v12, v15, s[2:3] offset:80
    s_or_b32        exec_lo, exec_lo, s18
    s_waitcnt       lgkmcnt(0)

    s_add_u32       s17, s17, 1
    s_cmp_lt_u32    s17, s6
    s_cbranch_scc1  .Llts_fk_loop

    ; If 64-slot overflow buffer saturated, mark topk_ids[15] = UINT32_MAX so CPU fast-path falls back!
    s_cmp_eq_u32    s22, 0
    s_cbranch_scc1  .Llts_pad_chk
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v12, 0
    v_mov_b32       v14, 0xFFFFFFFF
    global_store_dword v12, v14, s[2:3] offset:76
    s_or_b32        exec_lo, exec_lo, s18
.Llts_pad_chk:
    ; Pad unused slots K..15 with 0xFFFFFFFFu and 0.0f
    s_cmp_lt_u32    s6, 16
    s_cbranch_scc0  .Llts_exit
    v_cmp_eq_u32    vcc_lo, 0, v1
    s_and_saveexec_b32 s18, vcc_lo
    v_mov_b32       v14, 0xFFFFFFFF
    v_mov_b32       v15, 0
.Llts_pad_loop:
    v_lshlrev_b32   v12, 2, s17
    global_store_dword v12, v14, s[2:3] offset:16
    global_store_dword v12, v15, s[2:3] offset:80
    s_add_u32       s17, s17, 1
    s_cmp_lt_u32    s17, 16
    s_cbranch_scc1  .Llts_pad_loop

.Llts_exit:
    s_endpgm

; ============================================================================
; 30. flash_attn_swa_gqa_rel_3q_tree64
;     64-node (M <= 64) GQA-3 Shared-KV Packed-FP16 Tree-Verify Attention!
;     Identical ABI to flash_attn_swa_gqa_rel_3q_tree except tree_mask_ptr
;     points to uint64_t[M] (64-bit ancestor bitmask per node, M = 1..64).
;     Launch: vgprs=40, sgprs=80, user_sgprs=16, lds_bytes=1024,
;             needs_tgid_y=true, grid=(8, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_swa_gqa_rel_3q_tree64
.p2align 8
.type flash_attn_swa_gqa_rel_3q_tree64,@function

flash_attn_swa_gqa_rel_3q_tree64:
    s_load_dwordx4  s[20:23], s[14:15], 0
    s_load_dwordx2  s[24:25], s[14:15], 16
    s_load_dwordx4  s[60:63], s[14:15], 24      ; s[60:61]=tree_mask64_ptr, s[62:63]=tree_depth_ptr
    s_waitcnt       lgkmcnt(0)
    s_lshr_b32      s27, s25, 31                ; out_is_f16
    s_and_b32       s25, s25, 0x7FFFFFFF        ; M (1..64)

    s_cmp_le_u32    s25, 1
    s_cselect_b32   s26, 0, s17                 ; m
    s_cmp_lt_u32    s26, s25
    s_cbranch_scc0  .Lfat64_exit

    FAR3Q_BUILD_FP16_LUT t64

    ; flat_q0 = m * 24 + kv_head * 3
    s_mul_i32       s28, s26, 24
    s_mul_i32       s38, s16, 3
    s_add_u32       s28, s28, s38
    s_lshl_b32      s29, s28, 9

    ; L10: Defer attention sink merge to FAR3Q_EPILOGUE_STORE (init m=-6.34e29, l=0)
    s_mov_b32       s30, 0xF1000000
    s_mov_b32       s32, 0xF1000000
    s_mov_b32       s34, 0xF1000000
    s_mov_b32       s31, 0
    s_mov_b32       s33, 0
    s_mov_b32       s35, 0

    s_add_u32       s38, s0, s29
    s_addc_u32      s39, s1, 0
    FAR3Q_LOAD_PACK_Q3 38, 39

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B

    ; Load 64-bit tree_mask64[m] -> s[72:73] and depth[m] -> s65
    s_or_b32        s38, s60, s61
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .Lfat64_ld_mask
    s_mov_b64       s[72:73], 2
    s_lshl_b64      s[72:73], s[72:73], s26
    s_sub_u32       s72, s72, 1
    s_subb_u32      s73, s73, 0
    s_branch        .Lfat64_mask_ok
.Lfat64_ld_mask:
    s_cmp_gt_u32    s25, 16
    s_cbranch_scc0  .Lfat64_ld_mask16
    s_lshl_b32      s38, s26, 3                 ; M > 16: uint64_t[M] (m * 8 B)
    s_load_dwordx2  s[72:73], s[60:61], s38
    s_waitcnt       lgkmcnt(0)
    s_branch        .Lfat64_mask_ok
.Lfat64_ld_mask16:
    s_lshl_b32      s38, s26, 1                 ; M <= 16: uint16_t[M] (m * 2 B)
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s72, s[60:61], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s72, s72, s38
    s_and_b32       s72, s72, 0xFFFF
    s_mov_b32       s73, 0
.Lfat64_mask_ok:

    s_or_b32        s66, s62, s63               ; has_tree_depth?
    s_cmp_eq_u32    s66, 0
    s_cbranch_scc0  .Lfat64_ld_depth
    s_mov_b32       s65, s26
    s_branch        .Lfat64_depth_ok
.Lfat64_ld_depth:
    s_lshl_b32      s38, s26, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s65, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s26, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s65, s65, s38
    s_and_b32       s65, s65, 0xFFFF
.Lfat64_depth_ok:

    s_cmp_ge_u32    s22, s25
    s_cbranch_scc0  .Lfat64_fin
    s_sub_u32       s67, s22, s25               ; base_seq
    s_add_u32       s36, s67, s65               ; pos_m = base_seq + depth[m]

    s_mov_b32       s37, 0                      ; start_pos
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfat64_full
    s_add_u32       s38, s36, 1
    s_cmp_gt_u32    s38, s23
    s_cbranch_scc0  .Lfat64_full
    s_sub_u32       s37, s38, s23
.Lfat64_full:

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s38, s16, s24
    s_mul_hi_u32    s39, s16, s24
    s_lshl_b64      s[40:41], s[38:39], 7
    s_add_u32       s2, s2, s40
    s_addc_u32      s3, s3, s41
    s_add_u32       s4, s4, s40
    s_addc_u32      s5, s5, s41
    s_lshl_b64      s[40:41], s[38:39], 3
    s_add_u32       s6, s6, s40
    s_addc_u32      s7, s7, s41

    s_or_b32        s42, s8, s9
    s_lshl_b32      s40, s28, 12
    s_add_u32       s8,  s8, s40
    s_addc_u32      s9,  s9, 0
    s_add_u32       s56, s8, 4096
    s_addc_u32      s57, s9, 0
    s_add_u32       s58, s56, 4096
    s_addc_u32      s59, s57, 0

    s_mov_b32       s41, 0x3FB8AA3B             ; log2(e)
    AUX_MOD_U32     s43, s37, s24, s38, v35, v36, fat64_start
    AUX_MOD_U32     s68, s67, s24, s38, v35, v36, fat64_base

    ; Phase 1: Ping-pong prefix KV tokens t in [start_pos .. base_seq - 1]
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat64_tree_phase

    s_setprio       1
    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, t64_p0
    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat64_pfx_tail_A

.Lfat64_pfx_loop:
    FAR3Q_PREFETCH  v4, v5, 50, 51, s52, s53, s54, s36, t64_pb
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, t64_a

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc0  .Lfat64_pfx_tail_B

    FAR3Q_PREFETCH  v2, v3, 44, 45, s46, s47, s48, s36, t64_pa
    s_waitcnt       vmcnt(2) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, t64_b

    s_add_u32       s43, s43, 1
    s_cmp_ge_u32    s43, s24
    s_cselect_b32   s43, 0, s43
    s_add_u32       s37, s37, 1
    s_cmp_lt_u32    s37, s67
    s_cbranch_scc1  .Lfat64_pfx_loop

.Lfat64_pfx_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, t64_ta
    s_branch        .Lfat64_tree_phase

.Lfat64_pfx_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v4, v5, s50, s51, s52, s53, s54, t64_tb

    ; Phase 2: Draft tree tokens j in 0..M-1 (64-bit mask check via s_bitcmp1_b64!)
.Lfat64_tree_phase:
    s_mov_b32       s69, 0                      ; j = 0..M-1
.Lfat64_tree_loop:
    s_bitcmp1_b64   s[72:73], s69
    s_cbranch_scc0  .Lfat64_tree_next

    s_cmp_eq_u32    s66, 0
    s_cbranch_scc0  .Lfat64_ld_dj
    s_mov_b32       s70, s69
    s_branch        .Lfat64_dj_ok
.Lfat64_ld_dj:
    s_lshl_b32      s38, s69, 1
    s_and_b32       s39, s38, 0xFFFFFFFC
    s_load_dword    s70, s[62:63], s39
    s_waitcnt       lgkmcnt(0)
    s_and_b32       s38, s69, 1
    s_lshl_b32      s38, s38, 4
    s_lshr_b32      s70, s70, s38
    s_and_b32       s70, s70, 0xFFFF
.Lfat64_dj_ok:
    s_sub_u32       s40, s65, s70               ; dist = depth[m] - depth[j]
    s_cmp_gt_u32    s23, 0
    s_cbranch_scc0  .Lfat64_tw_ok
    s_cmp_lt_u32    s40, s23
    s_cbranch_scc0  .Lfat64_tree_next
.Lfat64_tw_ok:

    s_add_u32       s37, s68, s69
    s_sub_u32       s38, s37, s24
    s_cmp_ge_u32    s37, s24
    s_cselect_b32   s37, s38, s37
    s_lshl_b32      s38, s37, 7
    v_add_nc_u32    v35, s38, v1
    global_load_dword v2, v35, s[2:3]
    global_load_dword v3, v35, s[4:5]
    s_lshl_b32      s39, s37, 3
    s_load_dwordx2  s[44:45], s[6:7], s39

    s_mov_b32       s46, 0
    s_mov_b32       s47, 0
    s_mov_b32       s48, 0
    s_cmp_eq_u32    s42, 0
    s_cbranch_scc1  .Lfat64_tree_nb
    s_cmp_lt_u32    s40, 1024
    s_cbranch_scc0  .Lfat64_tree_nb
    s_lshl_b32      s40, s40, 2
    s_load_dword    s46, s[8:9],   s40
    s_load_dword    s47, s[56:57], s40
    s_load_dword    s48, s[58:59], s40
.Lfat64_tree_nb:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    FAR3Q_COMPUTE   v2, v3, s44, s45, s46, s47, s48, t64_2

.Lfat64_tree_next:
    s_add_u32       s69, s69, 1
    s_cmp_lt_u32    s69, s25
    s_cbranch_scc1  .Lfat64_tree_loop

.Lfat64_fin:
    s_setprio       0
    FAR3Q_EPILOGUE_STORE t64

.Lfat64_exit:
    s_endpgm
    .space 512, 0


; ============================================================================
; Wave-5.5: attn_res_mix_regcache_m (v2 — Full 48-vLayer B <= 8 Coverage,
; Single-Burst Pipelined VMEM, Zero-LDS-Read Butterfly Wave32 DPP Softmax)
;
; User SGPRs (12) — 100% drop-in ABI with attn_res_mix_1wg_m:
;   s[0:1] = blocks_ptr  (FP32[B, M, D], may be 0 when B == 0)
;   s[2:3] = partial_ptr (FP32[M, D])
;   s[4:5] = queries_ptr (FP32[Q, D])
;   s[6:7] = out_ptr     (FP32[Q, M, D])
;   s8     = B           (0..8, N_s = B + 1 <= 9 states)
;   s9     = Q           (1..4)
;   s10    = D           (<= 2304, multiple of 4)
;   s11    = M           (>= 1)
; System SGPR: s12 = tgid_x (m = 0..M-1)
; Launch: vgprs=64, sgprs=48, user_sgprs=12, lds_bytes=3584,
;         grid=(M, 1, 1), block=(576, 1, 1)
;
; LDS Layout (3584 B total):
;   [0   .. 227] : fused weights w[q, b] = softmax_b(score[q,b]) * inv_rms[b] (4 * 64 B aligned rows)
;   [256 .. 3495]: wave partials [b=0..8][k=0..4][wave=0..17] (9 * 5 * 72 = 3240 B)
; ============================================================================
.macro ARRC2_ISSUE_LOAD bidx, r0, r1, r2, r3
    v_mov_b32       v\r0, 0
    v_mov_b32       v\r1, 0
    v_mov_b32       v\r2, 0
    v_mov_b32       v\r3, 0
    s_cmp_le_u32    \bidx, s8
    s_cbranch_scc0  .Larrc2_ld_skip_\bidx
    s_cmp_lt_u32    \bidx, s8
    s_cbranch_scc0  .Larrc2_part_\bidx
    s_mul_i32       s24, \bidx, s15
    s_add_u32       s24, s24, s14
    s_add_u32       s22, s0, s24
    s_addc_u32      s23, s1, 0
    s_branch        .Larrc2_issue_\bidx
.Larrc2_part_\bidx:
    s_add_u32       s22, s2, s14
    s_addc_u32      s23, s3, 0
.Larrc2_issue_\bidx:
    s_and_saveexec_b32 s26, s30
    global_load_dwordx4 v[\r0:\r3], v1, s[22:23]
    s_or_b32        exec_lo, exec_lo, s26
.Larrc2_ld_skip_\bidx:
.endm

.macro ARRC2_REDUCE_STATE bidx, r0, r1, r2, r3
    s_cmp_le_u32    \bidx, s8
    s_cbranch_scc0  .Larrc2_red_skip_\bidx

    v_mul_f32       v54, v\r0, v\r0
    v_fma_f32       v54, v\r1, v\r1, v54
    v_fma_f32       v54, v\r2, v\r2, v54
    v_fma_f32       v54, v\r3, v\r3, v54
    AUX_WAVE32_SUM  v54, v59

    v_mul_f32       v55, v\r0, v38
    v_fma_f32       v55, v\r1, v39, v55
    v_fma_f32       v55, v\r2, v40, v55
    v_fma_f32       v55, v\r3, v41, v55
    AUX_WAVE32_SUM  v55, v59

    v_mov_b32       v56, 0
    v_mov_b32       v57, 0
    v_mov_b32       v58, 0
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larrc2_wr_\bidx
    v_mul_f32       v56, v\r0, v42
    v_fma_f32       v56, v\r1, v43, v56
    v_fma_f32       v56, v\r2, v44, v56
    v_fma_f32       v56, v\r3, v45, v56
    AUX_WAVE32_SUM  v56, v59

    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larrc2_wr_\bidx
    v_mul_f32       v57, v\r0, v46
    v_fma_f32       v57, v\r1, v47, v57
    v_fma_f32       v57, v\r2, v48, v57
    v_fma_f32       v57, v\r3, v49, v57
    AUX_WAVE32_SUM  v57, v59

    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larrc2_wr_\bidx
    v_mul_f32       v58, v\r0, v50
    v_fma_f32       v58, v\r1, v51, v58
    v_fma_f32       v58, v\r2, v52, v58
    v_fma_f32       v58, v\r3, v53, v58
    AUX_WAVE32_SUM  v58, v59

.Larrc2_wr_\bidx:
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s26, vcc_lo
    s_lshl_b32      s27, s13, 2
    v_mov_b32       v60, s27
    ds_write_b32    v60, v54 offset:(256 + (\bidx * 5 + 0) * 72)
    ds_write_b32    v60, v55 offset:(256 + (\bidx * 5 + 1) * 72)
    ds_write_b32    v60, v56 offset:(256 + (\bidx * 5 + 2) * 72)
    ds_write_b32    v60, v57 offset:(256 + (\bidx * 5 + 3) * 72)
    ds_write_b32    v60, v58 offset:(256 + (\bidx * 5 + 4) * 72)
    s_or_b32        exec_lo, exec_lo, s26
.Larrc2_red_skip_\bidx:
.endm

.macro ARRC2_SOFTMAX_ROW qidx, sreg
    ; Butterfly row_xmask max across lanes 0..15 (puts exact max(score[0..B]) in lane 0..15!)
    v_mov_b32       v44, \sreg
    v_max_f32_dpp   v44, v44, v44 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v44, v44, v44 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v44, v44, v44 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v44, v44, v44 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_readfirstlane_b32 s22, v44

    v_sub_f32       v45, \sreg, s22
    v_mul_f32       v45, s20, v45
    v_exp_f32       v45, v45
    v_cmp_lt_u32    vcc_lo, v0, s17
    v_cndmask_b32   v45, 0, v45, vcc_lo

    v_mov_b32       v46, v45
    AUX_WAVE32_SUM  v46, v47
    v_readfirstlane_b32 s22, v46
    v_mov_b32       v46, s22
    v_rcp_f32       v46, v46
    v_mul_f32       v45, v45, v46
    v_mul_f32       v45, v45, v38

    v_cmp_lt_u32    vcc_lo, v0, s17
    s_and_saveexec_b32 s26, vcc_lo
    v_lshlrev_b32   v60, 2, v0
    ds_write_b32    v60, v45 offset:(\qidx * 64)
    s_or_b32        exec_lo, exec_lo, s26
.endm

.macro ARRC2_ACCUM_Q qidx, a0, a1, a2, a3
    ; Burst-preload all 9 fused weights w[qidx, 0..8] in 3 uniform-broadcast LDS reads + ONE wait!
    ds_read_b128    v[54:57], v63 offset:(\qidx * 64 + 0)
    ds_read_b128    v[58:61], v63 offset:(\qidx * 64 + 16)
    ds_read_b32     v62,      v63 offset:(\qidx * 64 + 32)
    s_waitcnt       lgkmcnt(0)
    v_mul_f32       v\a0, v54, v2
    v_mul_f32       v\a1, v54, v3
    v_mul_f32       v\a2, v54, v4
    v_mul_f32       v\a3, v54, v5
    s_cmp_ge_u32    s8, 1
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v55, v6,  v\a0
    v_fma_f32       v\a1, v55, v7,  v\a1
    v_fma_f32       v\a2, v55, v8,  v\a2
    v_fma_f32       v\a3, v55, v9,  v\a3
    s_cmp_ge_u32    s8, 2
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v56, v10, v\a0
    v_fma_f32       v\a1, v56, v11, v\a1
    v_fma_f32       v\a2, v56, v12, v\a2
    v_fma_f32       v\a3, v56, v13, v\a3
    s_cmp_ge_u32    s8, 3
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v57, v14, v\a0
    v_fma_f32       v\a1, v57, v15, v\a1
    v_fma_f32       v\a2, v57, v16, v\a2
    v_fma_f32       v\a3, v57, v17, v\a3
    s_cmp_ge_u32    s8, 4
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v58, v18, v\a0
    v_fma_f32       v\a1, v58, v19, v\a1
    v_fma_f32       v\a2, v58, v20, v\a2
    v_fma_f32       v\a3, v58, v21, v\a3
    s_cmp_ge_u32    s8, 5
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v59, v22, v\a0
    v_fma_f32       v\a1, v59, v23, v\a1
    v_fma_f32       v\a2, v59, v24, v\a2
    v_fma_f32       v\a3, v59, v25, v\a3
    s_cmp_ge_u32    s8, 6
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v60, v26, v\a0
    v_fma_f32       v\a1, v60, v27, v\a1
    v_fma_f32       v\a2, v60, v28, v\a2
    v_fma_f32       v\a3, v60, v29, v\a3
    s_cmp_ge_u32    s8, 7
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v61, v30, v\a0
    v_fma_f32       v\a1, v61, v31, v\a1
    v_fma_f32       v\a2, v61, v32, v\a2
    v_fma_f32       v\a3, v61, v33, v\a3
    s_cmp_ge_u32    s8, 8
    s_cbranch_scc0  .Larrc2_aq_done_\qidx
    v_fma_f32       v\a0, v62, v34, v\a0
    v_fma_f32       v\a1, v62, v35, v\a1
    v_fma_f32       v\a2, v62, v36, v\a2
    v_fma_f32       v\a3, v62, v37, v\a3
.Larrc2_aq_done_\qidx:
.endm

.globl attn_res_mix_regcache_m
.p2align 8
.type attn_res_mix_regcache_m,@function

attn_res_mix_regcache_m:
    s_cmp_lt_u32    s12, s11
    s_cbranch_scc0  .Larrc2_exit
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Larrc2_exit
    s_cmp_le_u32    s9, 4
    s_cbranch_scc0  .Larrc2_exit
    s_cmp_le_u32    s8, 8
    s_cbranch_scc0  .Larrc2_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Larrc2_exit
    s_cmp_le_u32    s10, 2304
    s_cbranch_scc0  .Larrc2_exit
    s_and_b32       s24, s10, 3
    s_cmp_eq_u32    s24, 0
    s_cbranch_scc0  .Larrc2_exit

    v_lshlrev_b32   v1, 4, v0                   ; d_byte = tid * 16
    v_lshlrev_b32   v2, 2, v0                   ; d_elem = tid * 4
    v_cmp_lt_u32    vcc_lo, v2, s10
    s_mov_b32       s30, vcc_lo                 ; per-wave bounds mask saved in s30 (frees v2!)
    v_lshrrev_b32   v2, 5, v0
    v_readfirstlane_b32 s13, v2                 ; wave = 0..17
    v_and_b32       v0, 31, v0                  ; lane = 0..31

    s_mul_i32       s14, s12, s10
    s_lshl_b32      s14, s14, 2                 ; m * D * 4 B
    s_mul_i32       s15, s11, s10
    s_lshl_b32      s15, s15, 2                 ; M * D * 4 B
    s_lshl_b32      s16, s10, 2                 ; D * 4 B
    s_add_u32       s17, s8, 1                  ; N_s = B + 1 (1..9)

    v_cvt_f32_u32   v54, s10
    v_rsq_f32       v55, v54
    v_readfirstlane_b32 s18, v55                ; 1 / sqrt(D)
    v_rcp_f32       v55, v54
    v_readfirstlane_b32 s19, v55                ; 1 / D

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

    ; Single pipelined VMEM burst: issue ALL Q + (B + 1) loads before ONE vmcnt(0)!
    s_and_saveexec_b32 s26, s30
    global_load_dwordx4 v[38:41], v1, s[4:5]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larrc2_q_done
    s_add_u32       s28, s4, s16
    s_addc_u32      s29, s5, 0
    global_load_dwordx4 v[42:45], v1, s[28:29]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larrc2_q_done
    s_add_u32       s28, s28, s16
    s_addc_u32      s29, s29, 0
    global_load_dwordx4 v[46:49], v1, s[28:29]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larrc2_q_done
    s_add_u32       s28, s28, s16
    s_addc_u32      s29, s29, 0
    global_load_dwordx4 v[50:53], v1, s[28:29]
.Larrc2_q_done:
    s_or_b32        exec_lo, exec_lo, s26

    ARRC2_ISSUE_LOAD 0, 2,  3,  4,  5
    ARRC2_ISSUE_LOAD 1, 6,  7,  8,  9
    ARRC2_ISSUE_LOAD 2, 10, 11, 12, 13
    ARRC2_ISSUE_LOAD 3, 14, 15, 16, 17
    ARRC2_ISSUE_LOAD 4, 18, 19, 20, 21
    ARRC2_ISSUE_LOAD 5, 22, 23, 24, 25
    ARRC2_ISSUE_LOAD 6, 26, 27, 28, 29
    ARRC2_ISSUE_LOAD 7, 30, 31, 32, 33
    ARRC2_ISSUE_LOAD 8, 34, 35, 36, 37

    s_waitcnt       vmcnt(0)

    ARRC2_REDUCE_STATE 0, 2,  3,  4,  5
    ARRC2_REDUCE_STATE 1, 6,  7,  8,  9
    ARRC2_REDUCE_STATE 2, 10, 11, 12, 13
    ARRC2_REDUCE_STATE 3, 14, 15, 16, 17
    ARRC2_REDUCE_STATE 4, 18, 19, 20, 21
    ARRC2_REDUCE_STATE 5, 22, 23, 24, 25
    ARRC2_REDUCE_STATE 6, 26, 27, 28, 29
    ARRC2_REDUCE_STATE 7, 30, 31, 32, 33
    ARRC2_REDUCE_STATE 8, 34, 35, 36, 37

    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_cmp_eq_u32    s13, 0
    s_cbranch_scc0  .Larrc2_b2_sync

    v_mov_b32       v38, 0
    v_mov_b32       v39, 0xFF7FFFFF
    v_mov_b32       v40, 0xFF7FFFFF
    v_mov_b32       v41, 0xFF7FFFFF
    v_mov_b32       v42, 0xFF7FFFFF

    s_mov_b32       s21, 0
.Larrc2_w0_b:
    s_mul_i32       s24, s21, 360
    s_add_u32       s24, s24, 256
    v_lshlrev_b32   v60, 2, v0
    v_add_nc_u32    v60, s24, v60

    v_mov_b32       v54, 0
    v_mov_b32       v55, 0
    v_mov_b32       v56, 0
    v_mov_b32       v57, 0
    v_mov_b32       v58, 0
    v_cmp_lt_u32    vcc_lo, v0, 18
    s_and_saveexec_b32 s26, vcc_lo
    ds_read_b32     v54, v60 offset:0
    ds_read_b32     v55, v60 offset:72
    ds_read_b32     v56, v60 offset:144
    ds_read_b32     v57, v60 offset:216
    ds_read_b32     v58, v60 offset:288
    s_waitcnt       lgkmcnt(0)
    s_or_b32        exec_lo, exec_lo, s26

    AUX_WAVE32_SUM  v54, v59
    AUX_WAVE32_SUM  v55, v59
    AUX_WAVE32_SUM  v56, v59
    AUX_WAVE32_SUM  v57, v59
    AUX_WAVE32_SUM  v58, v59

    v_mul_f32       v54, s19, v54
    v_add_f32       v54, 0x358637BD, v54
    v_rsq_f32       v54, v54
    v_mul_f32       v59, s18, v54
    v_mul_f32       v55, v55, v59
    v_mul_f32       v56, v56, v59
    v_mul_f32       v57, v57, v59
    v_mul_f32       v58, v58, v59

    v_readfirstlane_b32 s22, v54
    v_readfirstlane_b32 s23, v55
    v_readfirstlane_b32 s24, v56
    v_readfirstlane_b32 s25, v57
    v_readfirstlane_b32 s27, v58
    v_mov_b32       v54, s22
    v_mov_b32       v55, s23
    v_mov_b32       v56, s24
    v_mov_b32       v57, s25
    v_mov_b32       v58, s27

    v_cmp_eq_u32    vcc_lo, s21, v0
    v_cndmask_b32   v38, v38, v54, vcc_lo
    v_cndmask_b32   v39, v39, v55, vcc_lo
    v_cndmask_b32   v40, v40, v56, vcc_lo
    v_cndmask_b32   v41, v41, v57, vcc_lo
    v_cndmask_b32   v42, v42, v58, vcc_lo

    s_add_u32       s21, s21, 1
    s_cmp_lt_u32    s21, s17
    s_cbranch_scc1  .Larrc2_w0_b

    s_mov_b32       s20, 0x3FB8AA3B             ; log2(e)
    ARRC2_SOFTMAX_ROW 0, v39
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larrc2_b2_sync
    ARRC2_SOFTMAX_ROW 1, v40
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larrc2_b2_sync
    ARRC2_SOFTMAX_ROW 2, v41
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larrc2_b2_sync
    ARRC2_SOFTMAX_ROW 3, v42

.Larrc2_b2_sync:
    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_and_saveexec_b32 s26, s30
    s_cbranch_execz .Larrc2_exit

    v_mov_b32       v63, 0

    ARRC2_ACCUM_Q   0, 38, 39, 40, 41
    s_add_u32       s28, s6, s14
    s_addc_u32      s29, s7, 0
    global_store_dwordx4 v1, v[38:41], s[28:29]
    s_cmp_gt_u32    s9, 1
    s_cbranch_scc0  .Larrc2_exit
    ARRC2_ACCUM_Q   1, 42, 43, 44, 45
    s_add_u32       s28, s28, s15
    s_addc_u32      s29, s29, 0
    global_store_dwordx4 v1, v[42:45], s[28:29]
    s_cmp_gt_u32    s9, 2
    s_cbranch_scc0  .Larrc2_exit
    ARRC2_ACCUM_Q   2, 46, 47, 48, 49
    s_add_u32       s28, s28, s15
    s_addc_u32      s29, s29, 0
    global_store_dwordx4 v1, v[46:49], s[28:29]
    s_cmp_gt_u32    s9, 3
    s_cbranch_scc0  .Larrc2_exit
    ARRC2_ACCUM_Q   3, 50, 51, 52, 53
    s_add_u32       s28, s28, s15
    s_addc_u32      s29, s29, 0
    global_store_dwordx4 v1, v[50:53], s[28:29]

.Larrc2_exit:
    s_endpgm
    .space 512, 0

; ============================================================================
; 31. apply_sparse_penalties_m (P1 Step 2: GPU Sparse CSR Penalty Kernel)
;     Applies repetition / frequency / presence penalties in-place on FP32[M, V]
;     right AFTER logit_softcap_f32 and BEFORE logits_topk_stats_m so penalized
;     decode (--turbo, agent calls) keeps GPU argmax / Top-16 stats with ZERO
;     804 KiB USWC CPU memcpy and ZERO 201K linear scan!
;
;     Buffer layout (ik2_sparse_pen_buf_t, 256-byte aligned in scratch_bo):
;       +0   : uint32_t flags      (bit0=active, bit1=apply_rep, bit2=per_row_mode)
;       +4   : uint32_t shared_cnt (0..256, used when per_row_mode == 0)
;       +8   : float    rep_p      (repetition penalty > 0.0f)
;       +12  : float    inv_rep_p  ((float)(1.0 / (double)rep_p))
;       +32  : uint32_t row_cnt[64]              (used when per_row_mode == 1)
;       +288 : { uint32_t col; float add_pen; }[64][256]  (2048 B/row)
;
;     User SGPRs (6):
;       s[0:1] = logits_ptr  (FP32[M, V], in-place read-modify-write)
;       s[2:3] = pen_buf_ptr (ik2_sparse_pen_buf_t*)
;       s4     = V           (vocab size / row stride in floats)
;       s5     = M           (number of rows, >= 1)
;     System SGPR: s6 = tgid_x (row m, 0..M-1)
;     Launch: vgprs=16, sgprs=24, user_sgprs=6, lds_bytes=0, needs_tgid_y=false,
;             grid=(M, 1, 1), block=(64, 1, 1)
; ============================================================================
.globl apply_sparse_penalties_m
.p2align 8
.type apply_sparse_penalties_m,@function

apply_sparse_penalties_m:
    s_cmp_lt_u32    s6, s5                      ; m < M?
    s_cbranch_scc0  .Lasp_exit
    s_cmp_eq_u32    s4, 0                       ; V == 0?
    s_cbranch_scc1  .Lasp_exit

    ; Load 16-byte header { flags, shared_cnt, rep_p, inv_rep_p } via VMEM (GLK-independent!)
    v_mov_b32       v1, 0
    global_load_dwordx4 v[2:5], v1, s[2:3]
    s_waitcnt       vmcnt(0)
    v_readfirstlane_b32 s8,  v2                 ; flags
    v_readfirstlane_b32 s9,  v3                 ; shared_cnt
    v_readfirstlane_b32 s10, v4                 ; rep_p
    v_readfirstlane_b32 s11, v5                 ; inv_rep_p

    s_bitcmp1_b32   s8, 0                       ; bit0 = active
    s_cbranch_scc0  .Lasp_exit

    ; entries_ptr = pen_buf_ptr + 288
    s_add_u32       s12, s2, 288
    s_addc_u32      s13, s3, 0

    s_bitcmp1_b32   s8, 2                       ; bit2 = per_row_mode
    s_cbranch_scc0  .Lasp_have_row

    s_cmp_lt_u32    s6, 64
    s_cbranch_scc0  .Lasp_exit
    s_lshl_b32      s14, s6, 2
    s_add_u32       s14, s14, 32                ; offsetof(row_cnt[m])
    v_mov_b32       v1, s14
    global_load_dword v2, v1, s[2:3]
    s_waitcnt       vmcnt(0)
    v_readfirstlane_b32 s9, v2                  ; row_cnt[m]
    s_lshl_b32      s14, s6, 11                 ; m * 2048 B (256 * 8 B)
    s_add_u32       s12, s12, s14
    s_addc_u32      s13, s13, 0

.Lasp_have_row:
    s_min_u32       s9, s9, 256
    s_cmp_eq_u32    s9, 0
    s_cbranch_scc1  .Lasp_exit

    ; Advance logits_ptr += m * V * 4 (64-bit safe)
    s_mul_i32       s14, s6, s4
    s_mul_hi_u32    s15, s6, s4
    s_lshl_b64      s[14:15], s[14:15], 2
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15

    ; s16 = (flags >> 1) & 1  (apply_rep)
    s_lshr_b32      s16, s8, 1
    s_and_b32       s16, s16, 1

    s_mov_b32       s14, 0                      ; base = 0, 64, 128, 192
.Lasp_loop:
    v_add_nc_u32    v1, s14, v0                 ; idx = base + tid
    v_cmp_gt_u32    vcc_lo, s9, v1              ; idx < cnt
    s_and_saveexec_b32 s17, vcc_lo
    s_cbranch_execz .Lasp_next

    v_lshlrev_b32   v4, 3, v1                   ; idx * 8 B
    global_load_dwordx2 v[2:3], v4, s[12:13]    ; v2 = col, v3 = add_pen
    s_waitcnt       vmcnt(0)

    v_cmp_gt_u32    vcc_lo, s4, v2              ; col < V
    s_and_b32       exec_lo, exec_lo, vcc_lo
    s_cbranch_execz .Lasp_next

    v_lshlrev_b32   v4, 2, v2                   ; col * 4 B
    global_load_dword v5, v4, s[0:1]            ; lv = logits[m, col]
    s_waitcnt       vmcnt(0)

    ; Leave NaN/Inf intact so downstream finiteness check still flags non-finite rows
    v_and_b32       v6, 0x7F800000, v5
    v_cmp_ne_u32    vcc_lo, 0x7F800000, v6
    s_and_b32       exec_lo, exec_lo, vcc_lo
    s_cbranch_execz .Lasp_next

    s_cmp_eq_u32    s16, 0
    s_cbranch_scc1  .Lasp_no_rep
    v_mul_f32       v6, s11, v5                 ; q0 = lv * inv_rep_p
    v_mul_f32       v7, s10, v5                 ; mul_lv = lv * rep_p
    v_fma_f32       v8, -v6, s10, v5            ; rem = fma(-q0, rep_p, lv)
    v_fma_f32       v6, v8, s11, v6             ; div_lv = fma(rem, inv_rep_p, q0)
    v_cmp_lt_f32    vcc_lo, 0, v5               ; 0.0f < lv  <=>  lv > 0.0f
    v_cndmask_b32   v5, v7, v6, vcc_lo

.Lasp_no_rep:
    v_sub_f32       v5, v5, v3                  ; lv -= add_pen
    global_store_dword v4, v5, s[0:1]

.Lasp_next:
    s_mov_b32       exec_lo, s17
    s_add_u32       s14, s14, 64
    s_cmp_lt_u32    s14, s9
    s_cbranch_scc1  .Lasp_loop

.Lasp_exit:
    s_endpgm


; ============================================================================
; 38. P2 L7: 3.125-bpe Endpoint-Orthogonal Hadamard-Lloyd-Max Aged KV Kernels
;     kv_compress_aged_3bpe & kv_dequant_aged_3bpe
;     - Compresses 128-dim KV head vectors via orthogonal WHT128 + 8-level
;       optimal Gaussian Lloyd-Max 3-bit quantization (48 B codes + 2 B FP16
;       RMS scale = 50 B/head/tok = 3.125 bpe, 2.64x smaller than FP8+scale!).
;     - Pure-VALU DPP16 WHT128 (0 spills, <=32 VGPRs, 128 B LDS, 0 conflicts).
; ============================================================================
.macro KV3_WHT32_DPP val, tmp, sm1, sm2, sm4, sm8, sm16, s_p0, s_p1
    v_xor_b32       \tmp, \sm1, \val
    v_add_f32_dpp   \val, \val, \tmp row_xmask:1 row_mask:0xf bank_mask:0xf
    v_xor_b32       \tmp, \sm2, \val
    v_add_f32_dpp   \val, \val, \tmp row_xmask:2 row_mask:0xf bank_mask:0xf
    v_xor_b32       \tmp, \sm4, \val
    v_add_f32_dpp   \val, \val, \tmp row_xmask:4 row_mask:0xf bank_mask:0xf
    v_xor_b32       \tmp, \sm8, \val
    v_add_f32_dpp   \val, \val, \tmp row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, \s_p0, \s_p1
    v_xor_b32       \val, \sm16, \val
    v_add_f32       \val, \tmp, \val
.endm

.macro KV3_WHT128_F32 v_a, v_b, v_c, v_d, tmp, tmp2, sm1, sm2, sm4, sm8, sm16, s_inv_s128, s_p0, s_p1
    KV3_WHT32_DPP   \v_a, \tmp, \sm1, \sm2, \sm4, \sm8, \sm16, \s_p0, \s_p1
    KV3_WHT32_DPP   \v_b, \tmp, \sm1, \sm2, \sm4, \sm8, \sm16, \s_p0, \s_p1
    KV3_WHT32_DPP   \v_c, \tmp, \sm1, \sm2, \sm4, \sm8, \sm16, \s_p0, \s_p1
    KV3_WHT32_DPP   \v_d, \tmp, \sm1, \sm2, \sm4, \sm8, \sm16, \s_p0, \s_p1
    ; Stage 32: (a <-> b), (c <-> d)
    v_add_f32       \tmp,  \v_a, \v_b
    v_sub_f32       \tmp2, \v_a, \v_b
    v_mov_b32       \v_a,  \tmp
    v_mov_b32       \v_b,  \tmp2
    v_add_f32       \tmp,  \v_c, \v_d
    v_sub_f32       \tmp2, \v_c, \v_d
    v_mov_b32       \v_c,  \tmp
    v_mov_b32       \v_d,  \tmp2
    ; Stage 64: (a <-> c), (b <-> d)
    v_add_f32       \tmp,  \v_a, \v_c
    v_sub_f32       \tmp2, \v_a, \v_c
    v_mov_b32       \v_a,  \tmp
    v_mov_b32       \v_c,  \tmp2
    v_add_f32       \tmp,  \v_b, \v_d
    v_sub_f32       \tmp2, \v_b, \v_d
    v_mov_b32       \v_b,  \tmp
    v_mov_b32       \v_d,  \tmp2
    ; Normalize by 1 / sqrt(128)
    v_mul_f32       \v_a, \s_inv_s128, \v_a
    v_mul_f32       \v_b, \s_inv_s128, \v_b
    v_mul_f32       \v_c, \s_inv_s128, \v_c
    v_mul_f32       \v_d, \s_inv_s128, \v_d
.endm

.macro KV3_INIT_SIGN_MASKS sm1, sm2, sm4, sm8, sm16
    v_and_b32       \sm1,  1, v0
    v_lshlrev_b32   \sm1,  31, \sm1
    v_and_b32       \sm2,  2, v0
    v_lshlrev_b32   \sm2,  30, \sm2
    v_and_b32       \sm4,  4, v0
    v_lshlrev_b32   \sm4,  29, \sm4
    v_and_b32       \sm8,  8, v0
    v_lshlrev_b32   \sm8,  28, \sm8
    v_and_b32       \sm16, 16, v0
    v_lshlrev_b32   \sm16, 27, \sm16
.endm

.macro KV3_QUANT_ELEM dst_q, val_f32, inv_sc, s_t0, s_t1, s_t2, t0, t1
    v_mul_f32       \t0, \val_f32, \inv_sc
    v_and_b32       \t1, 0x7FFFFFFF, \t0
    v_mov_b32       \dst_q, 0
    v_cmp_lt_f32    vcc_lo, \s_t0, \t1
    v_cndmask_b32   \dst_q, \dst_q, 1, vcc_lo
    v_cmp_lt_f32    vcc_lo, \s_t1, \t1
    v_cndmask_b32   \dst_q, \dst_q, 2, vcc_lo
    v_cmp_lt_f32    vcc_lo, \s_t2, \t1
    v_cndmask_b32   \dst_q, \dst_q, 3, vcc_lo
    v_add_nc_u32    \t1, 4, \dst_q
    v_sub_nc_u32    \dst_q, 3, \dst_q
    v_cmp_ge_f32    vcc_lo, \t0, 0
    v_cndmask_b32   \dst_q, \dst_q, \t1, vcc_lo
.endm

.macro KV3_DEQUANT_ELEM dst_f32, code_u32, s_sc, s_c0, s_c1, s_c2, s_c3, t0, t1
    ; q in 0..7: if q >= 4 -> pos, idx = q - 4; else neg, idx = 3 - q
    v_sub_nc_u32    \t0, \code_u32, 4
    v_sub_nc_u32    \t1, 3, \code_u32
    v_cmp_ge_u32    vcc_lo, \code_u32, 4
    v_cndmask_b32   \t0, \t1, \t0, vcc_lo       ; idx in 0..3
    v_mov_b32       \dst_f32, \s_c0
    v_cmp_eq_u32    vcc_lo, 1, \t0
    v_cndmask_b32   \dst_f32, \dst_f32, \s_c1, vcc_lo
    v_cmp_eq_u32    vcc_lo, 2, \t0
    v_cndmask_b32   \dst_f32, \dst_f32, \s_c2, vcc_lo
    v_cmp_eq_u32    vcc_lo, 3, \t0
    v_cndmask_b32   \dst_f32, \dst_f32, \s_c3, vcc_lo
    v_xor_b32       \t1, 0x80000000, \dst_f32
    v_cmp_lt_u32    vcc_lo, \code_u32, 4
    v_cndmask_b32   \dst_f32, \dst_f32, \t1, vcc_lo
    v_mul_f32       \dst_f32, \s_sc, \dst_f32
.endm

; User SGPRs (11):
;   s[0:1] = src_va        (FP8[num_heads, kv_cap, 128] if scale_va!=0, else FP32[M, num_heads, 128])
;   s[2:3] = scale_va      (FP32[num_heads, kv_cap, 2] or 0 for direct FP32 input)
;   s[4:5] = dst_codes_va  (uint32_t[M, num_heads, 12], 48 B/head/tok)
;   s[6:7] = dst_scales_va (uint16_t[M, num_heads], FP16 RMS scale)
;   s8     = start_pos
;   s9     = kv_cap
;   s10    = packed: bit0=is_v, [15:8]=num_heads, [31:16]=M
; System SGPRs (needs_tgid_y=true): s11 = tgid_x (h), s12 = tgid_y (m)
; Launch: vgprs=32, sgprs=32, user_sgprs=11, lds_bytes=128, needs_tgid_y=true,
;         grid=(num_heads, M, 1), block=(32, 1, 1)
.globl kv_compress_aged_3bpe
.p2align 8
.type kv_compress_aged_3bpe,@function

kv_compress_aged_3bpe:
    s_bfe_u32       s13, s10, 0x00080008        ; num_heads = (s10 >> 8) & 0xFF
    s_lshr_b32      s14, s10, 16                ; M = s10 >> 16
    s_cmp_lt_u32    s11, s13
    s_cbranch_scc0  .Lkv3c_exit
    s_cmp_lt_u32    s12, s14
    s_cbranch_scc0  .Lkv3c_exit

    ; Output index flat = m * num_heads + h -> s15
    s_mul_i32       s15, s12, s13
    s_add_u32       s15, s15, s11

    ; Check FP8 KV cache mode (scale_va != 0) vs direct FP32 mode (scale_va == 0)
    s_or_b32        s16, s2, s3
    s_cmp_eq_u32    s16, 0
    s_cbranch_scc1  .Lkv3c_load_f32

    ; FP8 KV cache input: slot = (start_pos + m) % kv_cap
    s_add_u32       s16, s8, s12
    AUX_MOD_U32     s17, s16, s9, s18, v1, v2, kv3c_slot
    ; head_slot = h * kv_cap + slot -> 64-bit byte offset * 128 for FP8, * 8 for scale
    s_mul_i32       s18, s11, s9
    s_mul_hi_u32    s19, s11, s9
    s_add_u32       s18, s18, s17
    s_addc_u32      s19, s19, 0
    s_lshl_b64      s[20:21], s[18:19], 7       ; * 128 B
    s_add_u32       s0, s0, s20
    s_addc_u32      s1, s1, s21
    s_lshl_b64      s[20:21], s[18:19], 3       ; * 8 B
    s_and_b32       s22, s10, 1                 ; is_v
    s_lshl_b32      s22, s22, 2                 ; +4 B if V
    s_add_u32       s20, s20, s22
    s_addc_u32      s21, s21, 0
    s_add_u32       s2, s2, s20
    s_addc_u32      s3, s3, s21
    s_load_dword    s23, s[2:3], 0              ; kv_scale (FP32)

    global_load_ubyte v8,  v0, s[0:1] offset:0
    global_load_ubyte v9,  v0, s[0:1] offset:32
    global_load_ubyte v10, v0, s[0:1] offset:64
    global_load_ubyte v11, v0, s[0:1] offset:96
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    AUX_DECODE_FP8  v4, v8,  v1, v2
    AUX_DECODE_FP8  v5, v9,  v1, v2
    AUX_DECODE_FP8  v6, v10, v1, v2
    AUX_DECODE_FP8  v7, v11, v1, v2
    v_mul_f32       v4, s23, v4
    v_mul_f32       v5, s23, v5
    v_mul_f32       v6, s23, v6
    v_mul_f32       v7, s23, v7
    s_branch        .Lkv3c_wht

.Lkv3c_load_f32:
    s_mul_i32       s16, s15, 512
    s_mul_hi_u32    s17, s15, 512
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, s17
    v_lshlrev_b32   v1, 2, v0
    global_load_dword v4, v1, s[0:1] offset:0
    global_load_dword v5, v1, s[0:1] offset:128
    global_load_dword v6, v1, s[0:1] offset:256
    global_load_dword v7, v1, s[0:1] offset:384
    s_waitcnt       vmcnt(0)

.Lkv3c_wht:
    KV3_INIT_SIGN_MASKS v16, v17, v18, v19, v20
    s_mov_b32       s20, 0x3DB504F3             ; 1 / sqrt(128)
    s_mov_b32       s21, 0x76543210             ; v_permlanex16_b32 cross-half swap lo
    s_mov_b32       s22, 0xFEDCBA98             ; v_permlanex16_b32 cross-half swap hi
    KV3_WHT128_F32  v4, v5, v6, v7, v1, v2, v16, v17, v18, v19, v20, s20, s21, s22

    ; RMS scale: sigma = sqrt(sum(y^2) / 128 + 1e-12), quantized to FP16 first
    v_mul_f32       v8, v4, v4
    v_fma_f32       v8, v5, v5, v8
    v_fma_f32       v8, v6, v6, v8
    v_fma_f32       v8, v7, v7, v8
    AUX_WAVE32_SUM  v8, v9
    s_mov_b32       s20, 0x2B8CBCCC             ; 1e-12f
    v_fma_f32       v8, 0x3C000000, v8, s20     ; mean_sq + 1e-12
    v_sqrt_f32      v8, v8
    v_cvt_f16_f32   v9, v8                      ; FP16 scale bits
    v_cvt_f32_f16   v10, v9                     ; exact dequantized FP16 scale
    v_max_f32       v10, s20, v10               ; guard zero vector against 1/0 NaN
    v_rcp_f32       v10, v10                    ; inv_sigma

    ; Lane 0 stores FP16 scale to dst_scales_va[flat]
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s24, vcc_lo
    s_lshl_b32      s16, s15, 1                 ; flat * 2 B
    v_mov_b32       v1, s16
    global_store_short v1, v9, s[6:7]
    s_or_b32        exec_lo, exec_lo, s24

    ; 8-level optimal Gaussian Lloyd-Max 3-bit quantization (pack 4 x 3-bit -> 12-bit v12)
    s_mov_b32       s21, 0x3F00240B             ; 0.500550f
    s_mov_b32       s22, 0x3F8664FE             ; 1.049957f
    s_mov_b32       s23, 0x3FDFBCDC             ; 1.747951f
    KV3_QUANT_ELEM  v12, v4, v10, s21, s22, s23, v1, v2
    KV3_QUANT_ELEM  v13, v5, v10, s21, s22, s23, v1, v2
    KV3_QUANT_ELEM  v14, v6, v10, s21, s22, s23, v1, v2
    KV3_QUANT_ELEM  v15, v7, v10, s21, s22, s23, v1, v2
    v_lshl_or_b32   v12, v13, 3, v12
    v_lshl_or_b32   v12, v14, 6, v12
    v_lshl_or_b32   v12, v15, 9, v12            ; 12-bit code c_l

    ; Stage 32 x 12-bit codes in LDS[0..127] (0 bank conflicts) -> pack into 12 uint32s (48 B)
    v_lshlrev_b32   v1, 2, v0
    ds_write_b32    v1, v12
    s_waitcnt       lgkmcnt(0)

    v_cmp_lt_u32    vcc_lo, v0, 4               ; lanes 0..3 each pack 8 lanes -> 3 uint32s (12 B)
    s_and_saveexec_b32 s24, vcc_lo
    s_cbranch_execz .Lkv3c_exit

    v_and_b32       v2, 3, v0                   ; clamp to 0..3 -> 4 distinct banks {0,8,16,24} (1-way broadcast!)
    v_lshlrev_b32   v2, 5, v2                   ; g * 32 B (8 dwords)
    ds_read_b32     v4,  v2 offset:0            ; c0
    ds_read_b32     v5,  v2 offset:4            ; c1
    ds_read_b32     v6,  v2 offset:8            ; c2
    ds_read_b32     v7,  v2 offset:12           ; c3
    ds_read_b32     v8,  v2 offset:16           ; c4
    ds_read_b32     v9,  v2 offset:20           ; c5
    ds_read_b32     v10, v2 offset:24           ; c6
    ds_read_b32     v11, v2 offset:28           ; c7
    s_waitcnt       lgkmcnt(0)

    ; w0 = c0 | (c1 << 12) | ((c2 & 0xFF) << 24)
    v_lshl_or_b32   v12, v5, 12, v4
    v_lshl_or_b32   v12, v6, 24, v12
    ; w1 = (c2 >> 8) | (c3 << 4) | (c4 << 16) | ((c5 & 0xF) << 28)
    v_lshrrev_b32   v13, 8, v6
    v_lshl_or_b32   v13, v7, 4, v13
    v_lshl_or_b32   v13, v8, 16, v13
    v_lshl_or_b32   v13, v9, 28, v13
    ; w2 = (c5 >> 4) | (c6 << 8) | (c7 << 20)
    v_lshrrev_b32   v14, 4, v9
    v_lshl_or_b32   v14, v10, 8, v14
    v_lshl_or_b32   v14, v11, 20, v14

    ; Store to dst_codes_va + flat * 48 + g * 12
    s_mul_i32       s16, s15, 48
    s_mul_hi_u32    s17, s15, 48
    s_add_u32       s4, s4, s16
    s_addc_u32      s5, s5, s17
    v_mul_u32_u24   v3, 12, v0
    global_store_dword v3, v12, s[4:5] offset:0
    global_store_dword v3, v13, s[4:5] offset:4
    global_store_dword v3, v14, s[4:5] offset:8

.Lkv3c_exit:
    s_endpgm


; User SGPRs (8):
;   s[0:1] = src_codes_va  (uint32_t[M, num_heads, 12], 48 B/head/tok)
;   s[2:3] = src_scales_va (uint16_t[M, num_heads], FP16 RMS scale)
;   s[4:5] = dst_f32_va    (FP32[M, num_heads, 128])
;   s6     = num_heads
;   s7     = M
; System SGPRs (needs_tgid_y=true): s8 = tgid_x (h), s9 = tgid_y (m)
; Launch: vgprs=32, sgprs=32, user_sgprs=8, lds_bytes=128, needs_tgid_y=true,
;         grid=(num_heads, M, 1), block=(32, 1, 1)
.globl kv_dequant_aged_3bpe
.p2align 8
.type kv_dequant_aged_3bpe,@function

kv_dequant_aged_3bpe:
    s_cmp_lt_u32    s8, s6
    s_cbranch_scc0  .Lkv3d_exit
    s_cmp_lt_u32    s9, s7
    s_cbranch_scc0  .Lkv3d_exit

    s_mul_i32       s10, s9, s6
    s_add_u32       s10, s10, s8                ; flat = m * num_heads + h

    ; Load 12 uint32s (lanes 0..11) + FP16 scale (lane 0)
    s_mul_i32       s12, s10, 48
    s_mul_hi_u32    s13, s10, 48
    s_add_u32       s0, s0, s12
    s_addc_u32      s1, s1, s13

    s_lshl_b32      s14, s10, 1                 ; flat * 2 B
    v_mov_b32       v3, s14
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s15, vcc_lo
    global_load_ushort v3, v3, s[2:3]
    s_or_b32        exec_lo, exec_lo, s15

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B
    v_cmp_lt_u32    vcc_lo, v0, 12
    s_and_saveexec_b32 s15, vcc_lo
    global_load_dword v2, v1, s[0:1]
    s_waitcnt       vmcnt(0)
    ds_write_b32    v1, v2
    s_or_b32        exec_lo, exec_lo, s15
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_cvt_f32_f16   v3, v3
    v_readfirstlane_b32 s16, v3                 ; sigma_f16 (FP32)

    ; Every lane l extracts its 12-bit code from LDS[0..47]:
    ;   g = l >> 3 (0..3), r = l & 7 (0..7), bit_off = r * 12
    ;   dw_idx = bit_off >> 5 (0..2), bit_sh = bit_off & 31
    v_lshrrev_b32   v8, 3, v0                   ; g
    v_and_b32       v9, 7, v0                   ; r
    v_mul_u32_u24   v9, 12, v9                  ; bit_off = r * 12
    v_lshrrev_b32   v10, 5, v9                  ; dw_idx (0..2)
    v_and_b32       v11, 31, v9                 ; bit_sh
    v_mul_u32_u24   v8, 3, v8                   ; g * 3
    v_add_nc_u32    v12, v8, v10                ; dw0 = g*3 + dw_idx
    v_add_nc_u32    v13, 1, v10
    v_min_u32       v13, 2, v13
    v_add_nc_u32    v13, v8, v13                ; dw1 = g*3 + min(dw_idx+1, 2)
    v_lshlrev_b32   v12, 2, v12
    v_lshlrev_b32   v13, 2, v13
    ds_read_b32     v14, v12                    ; lo_dw
    ds_read_b32     v15, v13                    ; hi_dw
    s_waitcnt       lgkmcnt(0)

    v_alignbit_b32  v12, v15, v14, v11          ; 12-bit code in low bits
    v_and_b32       v8,  7, v12                 ; q0
    v_bfe_u32       v9,  v12, 3, 3              ; q1
    v_bfe_u32       v10, v12, 6, 3              ; q2
    v_bfe_u32       v11, v12, 9, 3              ; q3

    ; Dequantize 4 x 3-bit codes via 8-level optimal Gaussian Lloyd-Max centroids * sigma
    s_mov_b32       s20, 0x3E7AF9EC             ; 0.245094f
    s_mov_b32       s21, 0x3F41898B             ; 0.756005f
    s_mov_b32       s22, 0x3FAC0536             ; 1.343909f
    s_mov_b32       s23, 0x4009BA41             ; 2.151993f
    KV3_DEQUANT_ELEM v4, v8,  s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v5, v9,  s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v6, v10, s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v7, v11, s16, s20, s21, s22, s23, v2, v3

    ; Inverse WHT128 (orthogonal -> identical to forward WHT128!)
    KV3_INIT_SIGN_MASKS v16, v17, v18, v19, v20
    s_mov_b32       s24, 0x3DB504F3             ; 1 / sqrt(128)
    s_mov_b32       s25, 0x76543210             ; v_permlanex16_b32 cross-half swap lo
    s_mov_b32       s26, 0xFEDCBA98             ; v_permlanex16_b32 cross-half swap hi
    KV3_WHT128_F32  v4, v5, v6, v7, v2, v3, v16, v17, v18, v19, v20, s24, s25, s26

    ; Store reconstructed FP32[128] to dst_f32_va[flat]
    s_mul_i32       s12, s10, 512
    s_mul_hi_u32    s13, s10, 512
    s_add_u32       s4, s4, s12
    s_addc_u32      s5, s5, s13
    global_store_dword v1, v4, s[4:5] offset:0
    global_store_dword v1, v5, s[4:5] offset:128
    global_store_dword v1, v6, s[4:5] offset:256
    global_store_dword v1, v7, s[4:5] offset:384

.Lkv3d_exit:
    s_endpgm

; ============================================================================
; 39. Stage 5 (U22/U24): kv_dequant_aged_3bpe_fp8
;     Dequantizes 3.125-bpe WHT128+Lloyd-Max KV slabs directly to FP8 E4M3FN
;     [num_heads, kv_cap, 128] + FP32 scale [num_heads, kv_cap, 2].
;     Used by both U22 live aged-KV attention staging and U24 IK2MOD01 hydration.
;
;     User SGPRs (11):
;       s[0:1] = src_codes_va  (uint32_t[M, num_heads, 12], 48 B/head/tok)
;       s[2:3] = src_scales_va (uint16_t[M, num_heads], FP16 RMS scale)
;       s[4:5] = dst_fp8_va    (uint8_t[num_heads, kv_cap, 128])
;       s[6:7] = dst_scales_va (float[num_heads, kv_cap, 2])
;       s8     = start_pos
;       s9     = kv_cap
;       s10    = packed: bit0=is_v, [15:8]=num_heads, [31:16]=M
;     System SGPRs (needs_tgid_y=true): s11 = tgid_x (h), s12 = tgid_y (m)
;     Launch: vgprs=32, sgprs=32, user_sgprs=11, lds_bytes=128, needs_tgid_y=true,
;             grid=(num_heads, M, 1), block=(32, 1, 1)
; ============================================================================
.macro AUX_ENCODE_FP8_E4M3 dst, src, t1, t2, t3
    v_min_f32       \t1, 0x43E00000, \src       ; +448.0f
    v_max_f32       \t1, 0xC3E00000, \t1        ; -448.0f
    v_and_b32       \t2, 0x80000000, \t1
    v_lshrrev_b32   \t2, 24, \t2                ; sign << 7
    v_and_b32       \t1, 0x7FFFFFFF, \t1        ; |clamped|
    v_add_nc_u32    \dst, 0x00080000, \t1
    v_lshrrev_b32   \dst, 20, \dst
    v_sub_nc_u32    \dst, \dst, 960
    v_mul_f32       \t3, 0x44000000, \t1        ; ax * 512.0f
    v_rndne_f32     \t3, \t3
    v_cvt_u32_f32   \t3, \t3
    v_cmp_gt_u32    vcc_lo, 0x3C800000, \t1
    v_cndmask_b32   \dst, \dst, \t3, vcc_lo
    v_or_b32        \dst, \dst, \t2
.endm

.globl kv_dequant_aged_3bpe_fp8
.p2align 8
.type kv_dequant_aged_3bpe_fp8,@function

kv_dequant_aged_3bpe_fp8:
    s_bfe_u32       s13, s10, 0x00080008        ; num_heads = (s10 >> 8) & 0xFF
    s_lshr_b32      s14, s10, 16                ; M = s10 >> 16
    s_cmp_lt_u32    s11, s13
    s_cbranch_scc0  .Lkv3df_exit
    s_cmp_lt_u32    s12, s14
    s_cbranch_scc0  .Lkv3df_exit

    s_mul_i32       s15, s12, s13
    s_add_u32       s15, s15, s11               ; flat = m * num_heads + h

    ; Load 12 uint32s (lanes 0..11) + FP16 scale (lane 0)
    s_mul_i32       s16, s15, 48
    s_mul_hi_u32    s17, s15, 48
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, s17

    s_lshl_b32      s18, s15, 1                 ; flat * 2 B
    v_mov_b32       v3, s18
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    global_load_ushort v3, v3, s[2:3]
    s_or_b32        exec_lo, exec_lo, s19

    v_lshlrev_b32   v1, 2, v0                   ; lane * 4 B
    v_cmp_lt_u32    vcc_lo, v0, 12
    s_and_saveexec_b32 s19, vcc_lo
    global_load_dword v2, v1, s[0:1]
    s_waitcnt       vmcnt(0)
    ds_write_b32    v1, v2
    s_or_b32        exec_lo, exec_lo, s19
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_cvt_f32_f16   v3, v3
    v_readfirstlane_b32 s16, v3                 ; sigma_f16 (FP32)

    ; Extract 12-bit code per lane from LDS[0..47]
    v_lshrrev_b32   v8, 3, v0
    v_and_b32       v9, 7, v0
    v_mul_u32_u24   v9, 12, v9
    v_lshrrev_b32   v10, 5, v9
    v_and_b32       v11, 31, v9
    v_mul_u32_u24   v8, 3, v8
    v_add_nc_u32    v12, v8, v10
    v_add_nc_u32    v13, 1, v10
    v_min_u32       v13, 2, v13
    v_add_nc_u32    v13, v8, v13
    v_lshlrev_b32   v12, 2, v12
    v_lshlrev_b32   v13, 2, v13
    ds_read_b32     v14, v12
    ds_read_b32     v15, v13
    s_waitcnt       lgkmcnt(0)

    v_alignbit_b32  v12, v15, v14, v11
    v_and_b32       v8,  7, v12
    v_bfe_u32       v9,  v12, 3, 3
    v_bfe_u32       v10, v12, 6, 3
    v_bfe_u32       v11, v12, 9, 3

    s_mov_b32       s20, 0x3E7AF9EC             ; 0.245094f
    s_mov_b32       s21, 0x3F41898B             ; 0.756005f
    s_mov_b32       s22, 0x3FAC0536             ; 1.343909f
    s_mov_b32       s23, 0x4009BA41             ; 2.151993f
    KV3_DEQUANT_ELEM v4, v8,  s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v5, v9,  s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v6, v10, s16, s20, s21, s22, s23, v2, v3
    KV3_DEQUANT_ELEM v7, v11, s16, s20, s21, s22, s23, v2, v3

    ; Inverse WHT128 -> reconstructed FP32[128] in v4, v5, v6, v7 (dims l, l+32, l+64, l+96)
    KV3_INIT_SIGN_MASKS v16, v17, v18, v19, v20
    s_mov_b32       s24, 0x3DB504F3             ; 1 / sqrt(128)
    s_mov_b32       s25, 0x76543210
    s_mov_b32       s26, 0xFEDCBA98
    KV3_WHT128_F32  v4, v5, v6, v7, v2, v3, v16, v17, v18, v19, v20, s24, s25, s26

    ; Wave32 amax across v4, v5, v6, v7 -> scale = max(amax / 448.0f, 1e-12f)
    v_and_b32       v8,  0x7FFFFFFF, v4
    v_and_b32       v9,  0x7FFFFFFF, v5
    v_and_b32       v10, 0x7FFFFFFF, v6
    v_and_b32       v11, 0x7FFFFFFF, v7
    v_max_f32       v8,  v8,  v9
    v_max_f32       v10, v10, v11
    v_max_f32       v8,  v8,  v10
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v9, v8, s25, s26
    v_max_f32       v8,  v8,  v9
    v_mul_f32       v8,  0x3B124925, v8         ; amax / 448.0f
    v_max_f32       v8,  0x2B8CBCCC, v8         ; max(..., 1e-12f)
    v_rcp_f32       v9,  v8                     ; inv_scale
    v_readfirstlane_b32 s27, v8                 ; scale (FP32)
    v_readfirstlane_b32 s28, v9                 ; inv_scale (FP32)

    v_mul_f32       v4, s28, v4
    v_mul_f32       v5, s28, v5
    v_mul_f32       v6, s28, v6
    v_mul_f32       v7, s28, v7
    AUX_ENCODE_FP8_E4M3 v12, v4, v2, v3, v16
    AUX_ENCODE_FP8_E4M3 v13, v5, v2, v3, v16
    AUX_ENCODE_FP8_E4M3 v14, v6, v2, v3, v16
    AUX_ENCODE_FP8_E4M3 v15, v7, v2, v3, v16

    ; Destination slot = (start_pos + m) % kv_cap
    s_add_u32       s16, s8, s12
    AUX_MOD_U32     s17, s16, s9, s18, v2, v3, kv3df_slot
    s_mul_i32       s18, s11, s9
    s_mul_hi_u32    s19, s11, s9
    s_add_u32       s18, s18, s17
    s_addc_u32      s19, s19, 0
    s_lshl_b64      s[20:21], s[18:19], 7       ; * 128 B
    s_add_u32       s4, s4, s20
    s_addc_u32      s5, s5, s21

    global_store_byte v0, v12, s[4:5] offset:0
    global_store_byte v0, v13, s[4:5] offset:32
    global_store_byte v0, v14, s[4:5] offset:64
    global_store_byte v0, v15, s[4:5] offset:96

    ; Lane 0 writes FP32 scale to dst_scales_va[h, slot, is_v]
    s_lshl_b64      s[20:21], s[18:19], 3       ; * 8 B
    s_and_b32       s22, s10, 1                 ; is_v
    s_lshl_b32      s22, s22, 2                 ; +4 B if V
    s_add_u32       s20, s20, s22
    s_addc_u32      s21, s21, 0
    s_add_u32       s6, s6, s20
    s_addc_u32      s7, s7, s21
    v_mov_b32       v2, 0
    v_mov_b32       v3, s27
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s19, vcc_lo
    global_store_dword v2, v3, s[6:7]
    s_or_b32        exec_lo, exec_lo, s19

.Lkv3df_exit:
    s_endpgm

; ============================================================================
; 40. Stage 5 (U22): flash_attn_partial_accum
;     Online-softmax merges a single-split partial (src_pout/src_pml, stride=1)
;     into split 0 of dst_pout/dst_pml (stride=dst_splits) for all q_head & M.
;
;     User SGPRs (11):
;       s[0:1] = dst_pout_va  (FP32[M, 24, dst_splits, 128])
;       s[2:3] = dst_pml_va   (FP32[M, 24, dst_splits, 2])
;       s[4:5] = src_pout_va  (FP32[M, 24, 1, 128])
;       s[6:7] = src_pml_va   (FP32[M, 24, 1, 2])
;       s8     = dst_splits
;       s9     = M
;       s10    = reserved (0)
;     System SGPRs (needs_tgid_y=true): s11 = tgid_x (q_head 0..23), s12 = tgid_y (m)
;     Launch: vgprs=24, sgprs=32, user_sgprs=11, lds_bytes=0, needs_tgid_y=true,
;             grid=(24, M, 1), block=(32, 1, 1)
; ============================================================================
.globl flash_attn_partial_accum
.p2align 8
.type flash_attn_partial_accum,@function

flash_attn_partial_accum:
    s_cmp_lt_u32    s11, 24
    s_cbranch_scc0  .Lfapa_exit
    s_cmp_lt_u32    s12, s9
    s_cbranch_scc0  .Lfapa_exit

    s_mul_i32       s13, s12, 24
    s_add_u32       s13, s13, s11               ; flat_q = m * 24 + q_head

    ; src offsets (stride = 1): pout = flat_q * 512, pml = flat_q * 8
    s_lshl_b32      s14, s13, 3
    s_add_u32       s6, s6, s14
    s_addc_u32      s7, s7, 0
    s_load_dwordx2  s[16:17], s[6:7], 0         ; s16 = m_s, s17 = l_s

    ; dst offsets (stride = dst_splits): idx = flat_q * dst_splits
    s_mul_i32       s15, s13, s8
    s_lshl_b32      s14, s15, 3
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, 0
    s_load_dwordx2  s[18:19], s[2:3], 0         ; s18 = m_d, s19 = l_d
    s_waitcnt       lgkmcnt(0)

    ; If l_s == 0.0f -> nothing to merge
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Lfapa_exit

    s_lshl_b32      s14, s13, 9
    s_add_u32       s4, s4, s14
    s_addc_u32      s5, s5, 0
    s_lshl_b32      s14, s15, 9
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, 0

    v_lshlrev_b32   v1, 4, v0                   ; lane * 16 B (dwordx4)
    global_load_dwordx4 v[4:7], v1, s[4:5]      ; O_s

    ; If l_d == 0.0f -> overwrite dst with src
    s_cmp_eq_u32    s19, 0
    s_cbranch_scc0  .Lfapa_merge
    s_waitcnt       vmcnt(0)
    global_store_dwordx4 v1, v[4:7], s[0:1]
    v_mov_b32       v2, 0
    v_mov_b32       v8, s16
    v_mov_b32       v9, s17
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s20, vcc_lo
    global_store_dwordx2 v2, v[8:9], s[2:3]
    s_or_b32        exec_lo, exec_lo, s20
    s_endpgm

.Lfapa_merge:
    global_load_dwordx4 v[8:11], v1, s[0:1]     ; O_d
    ; m_new = max(m_d, m_s), w_d = exp2((m_d - m_new) * log2e), w_s = exp2((m_s - m_new) * log2e)
    v_mov_b32       v12, s18                    ; m_d
    v_mov_b32       v13, s16                    ; m_s
    v_max_f32       v14, v12, v13               ; m_new
    v_sub_f32       v15, v12, v14               ; m_d - m_new
    v_mul_f32       v15, 0x3FB8AA3B, v15        ; * log2(e)
    v_exp_f32       v15, v15                    ; w_d
    v_sub_f32       v16, v13, v14               ; m_s - m_new
    v_mul_f32       v16, 0x3FB8AA3B, v16        ; * log2(e)
    v_exp_f32       v16, v16                    ; w_s

    v_mul_f32       v17, s19, v15               ; l_d * w_d
    v_fma_f32       v17, s17, v16, v17          ; l_new = l_d*w_d + l_s*w_s

    s_waitcnt       vmcnt(0)
    v_mul_f32       v8,  v8,  v15
    v_fma_f32       v8,  v4,  v16, v8
    v_mul_f32       v9,  v9,  v15
    v_fma_f32       v9,  v5,  v16, v9
    v_mul_f32       v10, v10, v15
    v_fma_f32       v10, v6,  v16, v10
    v_mul_f32       v11, v11, v15
    v_fma_f32       v11, v7,  v16, v11

    global_store_dwordx4 v1, v[8:11], s[0:1]
    v_mov_b32       v2, 0
    v_mov_b32       v18, v14                    ; m_new
    v_mov_b32       v19, v17                    ; l_new
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s20, vcc_lo
    global_store_dwordx2 v2, v[18:19], s[2:3]
    s_or_b32        exec_lo, exec_lo, s20

.Lfapa_exit:
    s_endpgm

; ============================================================================
; 41. Stage 5 (U24): rope_shift_fp8_slab
;     In-place half-split RoPE phase shift by signed delta_pos on an FP8 E4M3FN
;     K slab [num_heads, kv_cap, 128] + FP32 scale [num_heads, kv_cap, 2].
;     Each lane l (0..31) owns pairs (l, l+64) and (l+32, l+96) -> 0 LDS, 0 shuffles!
;
;     User SGPRs (10):
;       s[0:1] = k_fp8_va    (uint8_t[num_heads, kv_cap, 128])
;       s[2:3] = kv_scale_va (float[num_heads, kv_cap, 2])
;       s4     = start_pos
;       s5     = kv_cap
;       s6     = delta_pos   (signed int32: new_pos - orig_pos)
;       s7     = theta_bits  (FP32 bits, e.g. 10000.0f = 0x461C4000)
;       s8     = num_heads
;       s9     = M
;     System SGPRs (needs_tgid_y=true): s10 = tgid_x (h), s11 = tgid_y (m)
;     Launch: vgprs=32, sgprs=32, user_sgprs=10, lds_bytes=0, needs_tgid_y=true,
;             grid=(num_heads, M, 1), block=(32, 1, 1)
; ============================================================================
.globl rope_shift_fp8_slab
.p2align 8
.type rope_shift_fp8_slab,@function

rope_shift_fp8_slab:
    s_cmp_eq_u32    s6, 0
    s_cbranch_scc1  .Lrsf_exit
    s_cmp_lt_u32    s10, s8
    s_cbranch_scc0  .Lrsf_exit
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lrsf_exit

    s_add_u32       s12, s4, s11
    AUX_MOD_U32     s13, s12, s5, s14, v1, v2, rsf_slot
    s_mul_i32       s14, s10, s5
    s_mul_hi_u32    s15, s10, s5
    s_add_u32       s14, s14, s13
    s_addc_u32      s15, s15, 0
    s_lshl_b64      s[16:17], s[14:15], 7       ; * 128 B
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, s17
    s_lshl_b64      s[16:17], s[14:15], 3       ; * 8 B (k_scale at +0)
    s_add_u32       s2, s2, s16
    s_addc_u32      s3, s3, s17

    s_load_dword    s18, s[2:3], 0              ; k_scale
    global_load_ubyte v8,  v0, s[0:1] offset:0
    global_load_ubyte v9,  v0, s[0:1] offset:32
    global_load_ubyte v10, v0, s[0:1] offset:64
    global_load_ubyte v11, v0, s[0:1] offset:96
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    AUX_DECODE_FP8  v4, v8,  v1, v2
    AUX_DECODE_FP8  v5, v9,  v1, v2
    AUX_DECODE_FP8  v6, v10, v1, v2
    AUX_DECODE_FP8  v7, v11, v1, v2
    v_mul_f32       v4, s18, v4                 ; x[l]
    v_mul_f32       v5, s18, v5                 ; x[l+32]
    v_mul_f32       v6, s18, v6                 ; x[l+64]
    v_mul_f32       v7, s18, v7                 ; x[l+96]

    ; Half-split RoPE: inv_freq(j) = 2^(-log2(theta) * j / 64.0)
    v_log_f32       v14, s7                     ; log2(theta)
    v_mul_f32       v14, 0xBC800000, v14        ; -log2(theta) / 64.0
    v_cvt_f32_i32   v15, s6                     ; float(delta_pos)
    v_mul_f32       v15, 0x3E22F983, v15        ; delta_pos / (2*pi)

    ; Pair 0: j0 = lane (0..31) -> rotates (v4, v6)
    v_cvt_f32_u32   v16, v0
    v_mul_f32       v16, v14, v16
    v_exp_f32       v16, v16                    ; inv_freq(j0)
    v_mul_f32       v16, v15, v16               ; turns0
    v_cos_f32       v17, v16                    ; cos0
    v_sin_f32       v18, v16                    ; sin0
    v_mul_f32       v19, v4, v17
    v_fma_f32       v19, -v6, v18, v19          ; new_v4 = v4*c0 - v6*s0
    v_mul_f32       v20, v4, v18
    v_fma_f32       v20, v6, v17, v20           ; new_v6 = v4*s0 + v6*c0
    v_mov_b32       v4, v19
    v_mov_b32       v6, v20

    ; Pair 1: j1 = lane + 32 (32..63) -> rotates (v5, v7)
    v_add_nc_u32    v16, 32, v0
    v_cvt_f32_u32   v16, v16
    v_mul_f32       v16, v14, v16
    v_exp_f32       v16, v16                    ; inv_freq(j1)
    v_mul_f32       v16, v15, v16               ; turns1
    v_cos_f32       v17, v16                    ; cos1
    v_sin_f32       v18, v16                    ; sin1
    v_mul_f32       v19, v5, v17
    v_fma_f32       v19, -v7, v18, v19          ; new_v5 = v5*c1 - v7*s1
    v_mul_f32       v20, v5, v18
    v_fma_f32       v20, v7, v17, v20           ; new_v7 = v5*s1 + v7*c1
    v_mov_b32       v5, v19
    v_mov_b32       v7, v20

    ; Recompute wave32 amax & re-encode FP8 E4M3FN + updated k_scale
    s_mov_b32       s20, 0x76543210
    s_mov_b32       s21, 0xFEDCBA98
    v_and_b32       v8,  0x7FFFFFFF, v4
    v_and_b32       v9,  0x7FFFFFFF, v5
    v_and_b32       v10, 0x7FFFFFFF, v6
    v_and_b32       v11, 0x7FFFFFFF, v7
    v_max_f32       v8,  v8,  v9
    v_max_f32       v10, v10, v11
    v_max_f32       v8,  v8,  v10
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:1 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:2 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:4 row_mask:0xf bank_mask:0xf
    v_max_f32_dpp   v8,  v8,  v8  row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v9, v8, s20, s21
    v_max_f32       v8,  v8,  v9
    v_mul_f32       v8,  0x3B124925, v8         ; amax / 448.0f
    v_max_f32       v8,  0x2B8CBCCC, v8         ; max(..., 1e-12f)
    v_rcp_f32       v9,  v8                     ; inv_scale
    v_readfirstlane_b32 s22, v8
    v_readfirstlane_b32 s23, v9

    v_mul_f32       v4, s23, v4
    v_mul_f32       v5, s23, v5
    v_mul_f32       v6, s23, v6
    v_mul_f32       v7, s23, v7
    AUX_ENCODE_FP8_E4M3 v12, v4, v1, v2, v3
    AUX_ENCODE_FP8_E4M3 v13, v5, v1, v2, v3
    AUX_ENCODE_FP8_E4M3 v14, v6, v1, v2, v3
    AUX_ENCODE_FP8_E4M3 v15, v7, v1, v2, v3

    global_store_byte v0, v12, s[0:1] offset:0
    global_store_byte v0, v13, s[0:1] offset:32
    global_store_byte v0, v14, s[0:1] offset:64
    global_store_byte v0, v15, s[0:1] offset:96

    v_mov_b32       v1, 0
    v_mov_b32       v2, s22
    v_cmp_eq_u32    vcc_lo, 0, v0
    s_and_saveexec_b32 s24, vcc_lo
    global_store_dword v1, v2, s[2:3]
    s_or_b32        exec_lo, exec_lo, s24

.Lrsf_exit:
    s_endpgm
    .space 512, 0
