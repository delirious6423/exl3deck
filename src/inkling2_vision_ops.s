; ============================================================================
; inkling2_vision_ops.s — P3 On-Demand NVFP4 ViT Encoder Primitives (gfx1033)
;
; Target: Valve Steam Deck OLED (RDNA 2, gfx1033, Wave32)
;   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033
;
; Architecture: Inkling-2-Mini `dense-00002.safetensors` ViT
;   hidden=1024, 23 layers, 16 heads (head_dim=64), mlp=4096, ln_eps=1e-5,
;   BF16 norms/biases/LayerScale gammas, 140 NVFP4 linears (reusing nvfp4_gemm*).
;
; Hard Kernel Gates:
;   - 0 scratch/VGPR spills, all kernels <= 40 VGPRs (<= 64 cap), <= 48 SGPRs,
;     0 B LDS, 0 DS bank conflicts, pure-VALU DPP16 reductions.
;
; Kernels (all 256-byte aligned for PM4 COMPUTE_PGM_LO):
;   1. vit_layernorm_bf16_f16   — LayerNorm FP32[M,D] * BF16 w + BF16 b -> FP16[M,D] (+ opt FP32)
;   2. vit_bias_layerscale_add  — x[m,d] += BF16 gamma[d] * (y[m,d] + BF16 bias[d])
;   3. vit_bias_gelu_f16        — y_f16[m,d] = fp16(GELU(y_f32[m,d] + opt BF16 bias[d]))
;   4. vit_mhsa_f16             — Bidirectional 16-head head_dim=64 MHSA -> FP16[M, 1024]
; ============================================================================

.text

.macro VIT_WAVE32_ADD val, tmp
    v_add_f32_dpp     \val, \val, \val row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp     \val, \val, \val row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 \tmp, \val, 0, 0
    v_add_f32         \val, \val, \tmp
.endm


; ============================================================================
; 1. vit_layernorm_bf16_f16
;    Computes exact LayerNorm per token row `m = tgid_x`:
;      mu    = mean(x[m, 0..D-1])
;      rstd  = rsqrt(mean((x - mu)^2) + eps)
;      y     = (x - mu) * rstd * bf16(w[d]) + bf16(b[d])
;      Stores FP16 to out_f16[m, d], and if out_f32_ptr != 0 also stores FP32!
;
; User SGPRs (13):
;   s[0:1]   = x_f32_ptr    (FP32[M, D])
;   s[2:3]   = w_bf16_ptr   (BF16[D])
;   s[4:5]   = b_bf16_ptr   (BF16[D])
;   s[6:7]   = out_f16_ptr  (FP16[M, D])
;   s[8:9]   = out_f32_ptr  (optional FP32[M, D], 0 = skip)
;   s10      = D            (e.g. 1024, multiple of 32)
;   s11      = M            (number of visual tokens)
;   s12      = eps_bits     (FP32 bits, e.g. 0x3727C5AC for 1e-5f)
; System SGPR: s13 = tgid_x (token row m: 0..M-1)
; Launch: grid=(M, 1, 1), block=(32, 1, 1), vgprs=24, sgprs=36, lds=0
; ============================================================================
.globl vit_layernorm_bf16_f16
.p2align 8
.type vit_layernorm_bf16_f16,@function

vit_layernorm_bf16_f16:
    s_cmp_lt_u32    s13, s11
    s_cbranch_scc0  .Lvln_exit
    s_cmp_eq_u32    s10, 0
    s_cbranch_scc1  .Lvln_exit

    ; Advance row pointers by m * D * (4 B or 2 B)
    s_mul_i32       s14, s13, s10
    s_mul_hi_u32    s15, s13, s10
    s_lshl_b64      s[16:17], s[14:15], 2       ; m * D * 4 B
    s_lshl_b64      s[18:19], s[14:15], 1       ; m * D * 2 B
    s_add_u32       s0, s0, s16
    s_addc_u32      s1, s1, s17
    s_add_u32       s6, s6, s18
    s_addc_u32      s7, s7, s19
    s_or_b32        s20, s8, s9
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc1  .Lvln_pass1_init
    s_add_u32       s8, s8, s16
    s_addc_u32      s9, s9, s17

.Lvln_pass1_init:
    ; Pass 1: accumulate sum(x) and sum(x^2) in one pass!
    v_mov_b32       v4, 0                       ; sum_x
    v_mov_b32       v5, 0                       ; sum_x2
    s_mov_b32       s21, 0                      ; d_base

.Lvln_p1_loop:
    v_add_nc_u32    v1, s21, v0                 ; d = d_base + lane
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s22, vcc_lo
    s_cbranch_execz .Lvln_p1_next
    v_lshlrev_b32   v2, 2, v1
    global_load_dword v6, v2, s[0:1]
    s_waitcnt       vmcnt(0)
    v_add_f32       v4, v4, v6
    v_fma_f32       v5, v6, v6, v5
.Lvln_p1_next:
    s_or_b32        exec_lo, exec_lo, s22
    s_add_u32       s21, s21, 32
    s_cmp_lt_u32    s21, s10
    s_cbranch_scc1  .Lvln_p1_loop

    VIT_WAVE32_ADD  v4, v7                      ; sum_x across wave
    VIT_WAVE32_ADD  v5, v7                      ; sum_x2 across wave

    ; mu = sum_x / D; var = max(sum_x2 / D - mu^2, 0.0); rstd = rsqrt(var + eps)
    v_cvt_f32_u32   v8, s10
    v_rcp_f32       v8, v8                      ; 1 / D
    v_mul_f32       v4, v4, v8                  ; mu
    v_mul_f32       v5, v5, v8                  ; E[x^2]
    v_fma_f32       v5, -v4, v4, v5             ; var = E[x^2] - mu^2
    v_max_f32       v5, 0, v5
    v_add_f32       v5, v5, s12                 ; var + eps
    v_rsq_f32       v5, v5                      ; rstd

    ; Pass 2: normalize, scale by BF16 weight + BF16 bias, store FP16 (+ optional FP32)
    s_mov_b32       s21, 0
.Lvln_p2_loop:
    v_add_nc_u32    v1, s21, v0
    v_cmp_lt_u32    vcc_lo, v1, s10
    s_and_saveexec_b32 s22, vcc_lo
    s_cbranch_execz .Lvln_p2_next
    v_lshlrev_b32   v2, 2, v1                   ; d * 4 B
    v_lshlrev_b32   v3, 1, v1                   ; d * 2 B
    global_load_dword  v6, v2, s[0:1]           ; x[d]
    global_load_ushort v7, v3, s[2:3]           ; w_bf16[d]
    global_load_ushort v9, v3, s[4:5]           ; b_bf16[d]
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v7, 16, v7                  ; BF16 -> FP32
    v_lshlrev_b32   v9, 16, v9                  ; BF16 -> FP32
    v_sub_f32       v6, v6, v4                  ; x - mu
    v_mul_f32       v6, v6, v5                  ; (x - mu) * rstd
    v_fma_f32       v6, v6, v7, v9              ; * w + b
    v_cvt_f16_f32   v10, v6
    global_store_short v3, v10, s[6:7]
    s_cmp_eq_u32    s20, 0
    s_cbranch_scc1  .Lvln_p2_next
    global_store_dword v2, v6, s[8:9]
.Lvln_p2_next:
    s_or_b32        exec_lo, exec_lo, s22
    s_add_u32       s21, s21, 32
    s_cmp_lt_u32    s21, s10
    s_cbranch_scc1  .Lvln_p2_loop

.Lvln_exit:
    s_endpgm


; ============================================================================
; 2. vit_bias_layerscale_add
;    Computes x[m, d] += bf16(gamma[d]) * (y[m, d] + bf16(bias[d]))
;    Handles gamma_ptr == 0 (gamma=1.0) and bias_ptr == 0 (bias=0.0).
;
; User SGPRs (10):
;   s[0:1] = x_f32_ptr     (in/out FP32[M, D])
;   s[2:3] = y_f32_ptr     (in FP32[M, D])
;   s[4:5] = bias_bf16_ptr (optional BF16[D], 0 = none)
;   s[6:7] = gamma_bf16_ptr(optional BF16[D], 0 = 1.0f)
;   s8     = D             (e.g. 1024, multiple of 32)
;   s9     = M             (number of tokens)
; System SGPRs (needs_tgid_y=true): s10 = tgid_x (d_tile 0..D/32-1), s11 = tgid_y (m 0..M-1)
; Launch: grid=(D/32, M, 1), block=(32, 1, 1), vgprs=16, sgprs=28, lds=0
; ============================================================================
.globl vit_bias_layerscale_add
.p2align 8
.type vit_bias_layerscale_add,@function

vit_bias_layerscale_add:
    s_cmp_lt_u32    s11, s9
    s_cbranch_scc0  .Lvbls_exit
    s_lshl_b32      s12, s10, 5                 ; d0 = tgid_x * 32
    v_add_nc_u32    v1, s12, v0                 ; d = d0 + lane
    v_cmp_lt_u32    vcc_lo, v1, s8
    s_and_saveexec_b32 s13, vcc_lo
    s_cbranch_execz .Lvbls_exit

    ; Advance x and y pointers to row m (64-bit)
    s_mul_i32       s14, s11, s8
    s_mul_hi_u32    s15, s11, s8
    s_lshl_b64      s[14:15], s[14:15], 2
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15
    s_add_u32       s2, s2, s14
    s_addc_u32      s3, s3, s15

    v_lshlrev_b32   v2, 2, v1                   ; d * 4 B
    v_lshlrev_b32   v3, 1, v1                   ; d * 2 B
    global_load_dword v4, v2, s[0:1]            ; x
    global_load_dword v5, v2, s[2:3]            ; y

    v_mov_b32       v6, 0                       ; bias = 0.0f
    s_or_b32        s16, s4, s5
    s_cmp_eq_u32    s16, 0
    s_cbranch_scc1  .Lvbls_no_bias
    global_load_ushort v6, v3, s[4:5]
.Lvbls_no_bias:
    v_mov_b32       v7, 0x3F80                  ; gamma_bf16 = 1.0f (top 16 bits)
    s_or_b32        s17, s6, s7
    s_cmp_eq_u32    s17, 0
    s_cbranch_scc1  .Lvbls_no_gamma
    global_load_ushort v7, v3, s[6:7]
.Lvbls_no_gamma:
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v6, 16, v6
    v_lshlrev_b32   v7, 16, v7
    v_add_f32       v5, v5, v6                  ; y + bias
    v_fma_f32       v4, v7, v5, v4              ; x + gamma * (y + bias)
    global_store_dword v2, v4, s[0:1]

.Lvbls_exit:
    s_endpgm


; ============================================================================
; 3. vit_bias_gelu_f16
;    Computes out_f16[m, d] = fp16(GELU(x_f32[m, d] + opt bf16(bias[d])))
;    Uses accurate fast GELU: x * sigmoid(1.702 * x) = x / (1 + exp2(-1.702*LOG2E*x)).
;
; User SGPRs (8):
;   s[0:1] = x_f32_ptr     (FP32[M, D])
;   s[2:3] = bias_bf16_ptr (optional BF16[D], 0 = none)
;   s[4:5] = out_f16_ptr   (FP16[M, D])
;   s6     = D
;   s7     = M
; System SGPRs (needs_tgid_y=true): s8 = tgid_x (d_tile), s9 = tgid_y (m)
; Launch: grid=((D+31)/32, M, 1), block=(32, 1, 1), vgprs=16, sgprs=24, lds=0
; ============================================================================
.globl vit_bias_gelu_f16
.p2align 8
.type vit_bias_gelu_f16,@function

vit_bias_gelu_f16:
    s_cmp_lt_u32    s9, s7
    s_cbranch_scc0  .Lvgelu_exit
    s_lshl_b32      s10, s8, 5
    v_add_nc_u32    v1, s10, v0
    v_cmp_lt_u32    vcc_lo, v1, s6
    s_and_saveexec_b32 s11, vcc_lo
    s_cbranch_execz .Lvgelu_exit

    s_mul_i32       s12, s9, s6
    s_mul_hi_u32    s13, s9, s6
    s_lshl_b64      s[14:15], s[12:13], 2       ; m * D * 4 B
    s_lshl_b64      s[16:17], s[12:13], 1       ; m * D * 2 B
    s_add_u32       s0, s0, s14
    s_addc_u32      s1, s1, s15
    s_add_u32       s4, s4, s16
    s_addc_u32      s5, s5, s17

    v_lshlrev_b32   v2, 2, v1
    v_lshlrev_b32   v3, 1, v1
    global_load_dword v4, v2, s[0:1]
    v_mov_b32       v5, 0
    s_or_b32        s18, s2, s3
    s_cmp_eq_u32    s18, 0
    s_cbranch_scc1  .Lvgelu_nobias
    global_load_ushort v5, v3, s[2:3]
.Lvgelu_nobias:
    s_waitcnt       vmcnt(0)
    v_lshlrev_b32   v5, 16, v5
    v_add_f32       v4, v4, v5                  ; z = x + bias
    ; GELU(z) ~= z / (1 + exp2(-1.702 * LOG2E * z)), -1.702 * 1.44269504 = -2.45546696 = 0xC01D266F
    v_mul_f32       v6, v4, 0xC01D266F
    v_max_f32       v6, v6, 0xC2B00000          ; clamp >= -88.0
    v_min_f32       v6, v6, 0x42B00000          ; clamp <= +88.0
    v_exp_f32       v6, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v4, v4, v6
    v_cvt_f16_f32   v7, v4
    global_store_short v3, v7, s[4:5]

.Lvgelu_exit:
    s_endpgm


; ============================================================================
; 4. vit_mhsa_f16
;    Bidirectional Multi-Head Self-Attention for Inkling-2 ViT
;      H = 16 heads, head_dim = 64 (2 dims/lane across Wave32: d0=lane, d1=lane+32)
;      Adds optional BF16 q/k/v biases on-the-fly, traverses keys in L10 reverse
;      order (N_tok - 1 down to 0), writes FP16[N_tok, H * 64] directly for out_proj!
;
; User SGPRs (16):
;   s[0:1]   = q_f32_ptr    (FP32[N_tok, H * 64])
;   s[2:3]   = k_f32_ptr    (FP32[N_tok, H * 64])
;   s[4:5]   = v_f32_ptr    (FP32[N_tok, H * 64])
;   s[6:7]   = bq_bf16_ptr  (BF16[H * 64], 0 = none)
;   s[8:9]   = bk_bf16_ptr  (BF16[H * 64], 0 = none)
;   s[10:11] = bv_bf16_ptr  (BF16[H * 64], 0 = none)
;   s[12:13] = out_f16_ptr  (FP16[N_tok, H * 64])
;   s14      = N_tok        (1 + grid_h * grid_w)
;   s15      = H            (16)
; System SGPRs (needs_tgid_y=true): s16 = tgid_x (head h: 0..H-1), s17 = tgid_y (query tok m: 0..N_tok-1)
; Launch: grid=(H, N_tok, 1), block=(32, 1, 1), vgprs=32, sgprs=44, lds=0
; ============================================================================
.globl vit_mhsa_f16
.p2align 8
.type vit_mhsa_f16,@function

vit_mhsa_f16:
    s_cmp_lt_u32    s16, s15
    s_cbranch_scc0  .Lvmhsa_exit
    s_cmp_lt_u32    s17, s14
    s_cbranch_scc0  .Lvmhsa_exit
    s_cmp_eq_u32    s14, 0
    s_cbranch_scc1  .Lvmhsa_exit

    ; D = H * 64; row_stride_f32 = D * 4 B = H * 256 B; head_off_f32 = h * 256 B; head_off_f16 = h * 128 B
    s_lshl_b32      s18, s15, 8                 ; row_stride_f32 = H * 256 B
    s_lshl_b32      s19, s16, 8                 ; head_off_f32   = h * 256 B
    s_lshl_b32      s20, s16, 7                 ; head_off_f16   = h * 128 B
    s_lshl_b32      s21, s15, 7                 ; row_stride_f16 = H * 128 B

    ; Per-lane offsets within head (d0=lane, d1=lane+32)
    v_lshlrev_b32   v1, 2, v0                   ; d0 * 4 B
    v_add_nc_u32    v2, 128, v1                 ; d1 * 4 B
    v_lshlrev_b32   v3, 1, v0                   ; d0 * 2 B
    v_add_nc_u32    v4, 64, v3                  ; d1 * 2 B

    ; Load Q[m, h, d0..d1] and optional BF16 biases bq/bk/bv
    s_mul_i32       s22, s17, s18
    s_mul_hi_u32    s23, s17, s18
    s_add_u32       s22, s22, s19
    s_addc_u32      s23, s23, 0
    s_add_u32       s24, s0, s22
    s_addc_u32      s25, s1, s23
    global_load_dword v5, v1, s[24:25]          ; Q0
    global_load_dword v6, v2, s[24:25]          ; Q1

    v_mov_b32       v7, 0                       ; bq0
    v_mov_b32       v8, 0                       ; bq1
    v_mov_b32       v9, 0                       ; bk0
    v_mov_b32       v10, 0                      ; bk1
    v_mov_b32       v11, 0                      ; bv0
    v_mov_b32       v12, 0                      ; bv1

    s_or_b32        s26, s6, s7
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lvmhsa_nbq
    s_add_u32       s24, s6, s20
    s_addc_u32      s25, s7, 0
    global_load_ushort v7, v3, s[24:25]
    global_load_ushort v8, v4, s[24:25]
.Lvmhsa_nbq:
    s_or_b32        s26, s8, s9
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lvmhsa_nbk
    s_add_u32       s24, s8, s20
    s_addc_u32      s25, s9, 0
    global_load_ushort v9,  v3, s[24:25]
    global_load_ushort v10, v4, s[24:25]
.Lvmhsa_nbk:
    s_or_b32        s26, s10, s11
    s_cmp_eq_u32    s26, 0
    s_cbranch_scc1  .Lvmhsa_nbv
    s_add_u32       s24, s10, s20
    s_addc_u32      s25, s11, 0
    global_load_ushort v11, v3, s[24:25]
    global_load_ushort v12, v4, s[24:25]
.Lvmhsa_nbv:
    s_waitcnt       vmcnt(0)

    v_lshlrev_b32   v7,  16, v7
    v_lshlrev_b32   v8,  16, v8
    v_lshlrev_b32   v9,  16, v9
    v_lshlrev_b32   v10, 16, v10
    v_lshlrev_b32   v11, 16, v11
    v_lshlrev_b32   v12, 16, v12

    ; Pre-scale Q by 1/sqrt(64) = 0.125f = 0x3E000000
    v_add_f32       v5, v5, v7
    v_add_f32       v6, v6, v8
    v_mul_f32       v5, v5, 0x3E000000
    v_mul_f32       v6, v6, 0x3E000000

    ; Online softmax state: acc0=v13, acc1=v14, m_max=v15=-inf, l_sum=v16=0
    v_mov_b32       v13, 0
    v_mov_b32       v14, 0
    v_mov_b32       v15, 0xFF800000
    v_mov_b32       v16, 0

    ; Start at k = N_tok - 1 down to 0 (L10 reverse order)
    s_sub_u32       s27, s14, 1                 ; k
    s_mul_i32       s22, s27, s18
    s_mul_hi_u32    s23, s27, s18
    s_add_u32       s22, s22, s19
    s_addc_u32      s23, s23, 0
    s_add_u32       s28, s2, s22                ; k_ptr
    s_addc_u32      s29, s3, s23
    s_add_u32       s30, s4, s22                ; v_ptr
    s_addc_u32      s31, s5, s23
    s_mov_b32       s32, 0x3FB8AA3B             ; LOG2E

.Lvmhsa_k_loop:
    global_load_dword v17, v1, s[28:29]         ; K0
    global_load_dword v18, v2, s[28:29]         ; K1
    global_load_dword v19, v1, s[30:31]         ; V0
    global_load_dword v20, v2, s[30:31]         ; V1
    s_waitcnt       vmcnt(0)

    v_add_f32       v17, v17, v9
    v_add_f32       v18, v18, v10
    v_add_f32       v19, v19, v11
    v_add_f32       v20, v20, v12

    v_mul_f32       v21, v5, v17
    v_fma_f32       v21, v6, v18, v21
    VIT_WAVE32_ADD  v21, v22                    ; score

    v_max_f32       v22, v15, v21               ; m_new
    v_sub_f32       v23, v15, v22
    v_mul_f32       v23, v23, s32
    v_exp_f32       v23, v23                    ; alpha
    v_sub_f32       v24, v21, v22
    v_mul_f32       v24, v24, s32
    v_exp_f32       v24, v24                    ; p

    v_mul_f32       v13, v13, v23
    v_fma_f32       v13, v24, v19, v13
    v_mul_f32       v14, v14, v23
    v_fma_f32       v14, v24, v20, v14
    v_fma_f32       v16, v16, v23, v24          ; l_sum
    v_mov_b32       v15, v22

    s_cmp_eq_u32    s27, 0
    s_cbranch_scc1  .Lvmhsa_store
    s_sub_u32       s27, s27, 1
    s_sub_u32       s28, s28, s18
    s_subb_u32      s29, s29, 0
    s_sub_u32       s30, s30, s18
    s_subb_u32      s31, s31, 0
    s_branch        .Lvmhsa_k_loop

.Lvmhsa_store:
    v_rcp_f32       v16, v16
    v_mul_f32       v13, v13, v16
    v_mul_f32       v14, v14, v16
    v_cvt_f16_f32   v13, v13
    v_cvt_f16_f32   v14, v14

    s_mul_i32       s22, s17, s21
    s_mul_hi_u32    s23, s17, s21
    s_add_u32       s22, s22, s20
    s_addc_u32      s23, s23, 0
    s_add_u32       s12, s12, s22
    s_addc_u32      s13, s13, s23

    global_store_short v3, v13, s[12:13]
    global_store_short v4, v14, s[12:13]

.Lvmhsa_exit:
    s_endpgm
