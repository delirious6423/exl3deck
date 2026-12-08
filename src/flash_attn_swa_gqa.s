; ============================================================================
; flash_attn_swa_gqa.s — Milestone 3 Fused GQA Flash-Attention + RMSNorm + SwiGLU
;
; Target: Steam Deck OLED (RDNA 2 / gfx1033, Wave32)
; Model:  thinkingmachines/Inkling-2-Mini (24 Q heads, 8 KV heads, head_dim=128,
;         5:1 sliding-window 1024 / full attention, FP8 E4M3FN KV cache,
;         learned relative-position bias, learned attention sink, output gate)
;
; Kernels included:
;   1. flash_attn_swa_gqa — M=1 decode online-softmax Flash-Attention over FP8
;                           KV cache (1 Wave32 per Q head; 4 dims/lane = 128)
;   2. swiglu_mul         — Fused SwiGLU: y[i] = silu(gate[i]) * up[i]
; ============================================================================

.text

; OCP FP8 E4M3FN byte -> FP32 decode (10 VALU insns, bit-exact on all finite codes)
.macro DECODE_FP8_KV dst, src, t1, t2, t3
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

; ============================================================================
; 1. flash_attn_swa_gqa
;    1 Wave32 computes 1 Q head (grid_x = 24 Q heads, block_x = 32 lanes).
;    Each lane holds 4 elements of head_dim=128 (32 * 4 = 128).
;    KV head index = q_head / 3 (24 Q heads -> 8 KV heads, GQA group size = 3).
;
; User SGPR ABI (COMPUTE_USER_DATA_0..15):
;   s[0:1]  = q_ptr        (FP32[24, 128] query vector)
;   s[2:3]  = k_cache_ptr  (uint8_t[8, max_seq, 128] FP8 E4M3FN K cache)
;   s[4:5]  = v_cache_ptr  (uint8_t[8, max_seq, 128] FP8 E4M3FN V cache)
;   s[6:7]  = kv_scale_ptr (FP32[8, max_seq, 2] per-token K/V scales)
;   s[8:9]  = out_ptr      (FP32[24, 128] output)
;   s[10:11]= gate_ptr     (FP32[24, 128] output gate pre-activation)
;   s12     = seq_len      (active tokens 1..max_seq)
;   s13     = swa_window   (1024 for SWA layers, 0 for full-attention layers)
;   s14     = sink_logit   (FP32 learned attention sink logit for this layer)
;   s15     = max_seq      (KV cache stride in tokens)
;
; System SGPR: s16 = tgid_x (q_head 0..23)
; ============================================================================
.globl flash_attn_swa_gqa
.p2align 8
.type flash_attn_swa_gqa,@function

flash_attn_swa_gqa:
    ; Compute kv_head = q_head / 3 using magic multiply (q_head in 0..23)
    ; (q_head * 0x55555556) >> 32 == q_head / 3 for small unsigned ints
    s_mul_hi_u32    s17, s16, 0x55555556    ; s17 = kv_head (0..7)

    ; Determine start_pos = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0
    s_mov_b32       s18, 0                  ; start_pos = 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lfull_attn
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Lfull_attn
    s_sub_u32       s18, s12, s13
.Lfull_attn:

    ; Load Q[q_head, lane*4 .. lane*4+3] into v[4:7]
    s_lshl_b32      s19, s16, 9             ; q_head * 128 * 4 B = q_head * 512 B
    s_add_u32       s20, s0, s19
    s_addc_u32      s21, s1, 0
    v_lshlrev_b32   v1, 4, v0               ; lane * 16 B
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    ; Scale Q by 1/sqrt(128) = 0.0883883476f (0x3DB504F3)
    s_mov_b32       s22, 0x3DB504F3
    v_mul_f32       v4, s22, v4
    v_mul_f32       v5, s22, v5
    v_mul_f32       v6, s22, v6
    v_mul_f32       v7, s22, v7

    ; Base pointers for K/V cache of kv_head: 64-bit offset = kv_head * max_seq * 128
    s_mul_i32       s22, s17, s15
    s_mul_hi_u32    s23, s17, s15
    s_lshl_b64      s[24:25], s[22:23], 7   ; * 128 bytes (full 64-bit)
    s_add_u32       s2, s2, s24
    s_addc_u32      s3, s3, s25
    s_add_u32       s4, s4, s24
    s_addc_u32      s5, s5, s25

    ; Base pointer for kv_scale[kv_head, 0, 0]: 64-bit offset = kv_head * max_seq * 8 B
    s_lshl_b64      s[24:25], s[22:23], 3
    s_add_u32       s6, s6, s24
    s_addc_u32      s7, s7, s25

    ; Initialize online softmax state with learned attention sink (clamped >= -2^99 against -Inf):
    ;   m = max(sink_logit, -2^99), l = (sink_logit == -Inf ? 0.0f : 1.0f), out_acc[0..3] = 0.0f
    s_cmp_eq_u32    s14, 0xFF800000
    s_cselect_b32   s25, 0xF1000000, s14
    s_mov_b32       s26, 0x3F800000         ; l = 1.0f (exp(sink - sink))
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    s_mov_b32       s27, 0x3FB8AA3B         ; log2(e)
    v_lshlrev_b32   v2, 2, v0               ; lane * 4 B (4 FP8 bytes per token)

    s_mov_b32       s28, s18                ; t = start_pos
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lpost_seq_loop

    ; Prologue: Prefetch K[start_pos] (v8) & scales[start_pos] (s[22:23])
    ; Loop Entry Invariant: VM_CNT == 1 ([K_cur -> v8]), LGKM_CNT == 1 ([scales_cur -> s[22:23]])
    s_lshl_b32      s29, s28, 7             ; t0 * 128 B
    v_add_nc_u32    v3, s29, v2
    global_load_dword v8, v3, s[2:3]        ; K_fp8[t0] (vmcnt -> 1)
    s_lshl_b32      s30, s28, 3             ; t0 * 8 B
    s_load_dwordx2  s[22:23], s[6:7], s30   ; (k_scale[t0], v_scale[t0]) (lgkmcnt -> 1)

.Lseq_loop:
    ; 1. Issue V[t_cur] (v9) right behind K[t_cur] (v8) -> FIFO: [K_cur(v8), V_cur(v9)] (vmcnt == 2)
    global_load_dword v9, v3, s[4:5]

    ; 2. Retire K[t_cur] (v8) & scales[t_cur] (s[22:23]); KEEP V[t_cur] (v9) IN FLIGHT (vmcnt == 1)!
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    v_mov_b32       v29, v8                 ; capture retired K_cur in v29 so v8 is free for K_next
    s_mov_b32       s24, s23                ; preserve v_scale[t_cur] across scales[t_next] prefetch

    ; 3. Guard seq_len == 1 / final sequence step: only prefetch K[t_next] when t_cur + 1 < seq_len!
    s_add_u32       s28, s28, 1             ; s28 = t_next = t_cur + 1
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lseq_no_knext
    v_add_nc_u32    v3, 128, v3             ; v3 = t_next * 128 + lane * 4
    global_load_dword v8, v3, s[2:3]        ; K[t_next] -> FIFO: [V_cur(v9), K_next(v8)] (vmcnt == 2)
.Lseq_no_knext:

    ; 4. Decode K[t_cur] (v29) & compute Q·K while V[t_cur] (+ K[t_next]) stream from memory!
    v_and_b32       v10, 0xFF, v29
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_mul_f32       v12, v4, v11

    v_bfe_u32       v10, v29, 8, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v5, v11, v12

    v_bfe_u32       v10, v29, 16, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v6, v11, v12

    v_bfe_u32       v10, v29, 24, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v7, v11, v12

    v_mul_f32       v12, s22, v12

    ; Wave32 reduction of Q·K (no SMEM pending -> ds_swizzle lgkmcnt(0) never stalls on SMEM!)
    v_add_f32_dpp   v12, v12, v12 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v13, v12, 0, 0
    v_add_f32       v12, v12, v13           ; v12 = score

    ; 5. Prefetch scales[t_next] via SMEM now (after ds_swizzle, overlaps softmax + V decode!)
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lseq_no_snext
    s_lshl_b32      s30, s28, 3             ; t_next * 8 B
    s_load_dwordx2  s[22:23], s[6:7], s30
.Lseq_no_snext:

    ; 6. Online softmax exp2(score - m_new) while V[t_cur] (+ K[t_next]) finish arriving!
    v_max_f32       v14, s25, v12           ; m_new
    v_sub_f32       v15, s25, v14           ; m - m_new
    v_mul_f32       v15, s27, v15
    v_exp_f32       v15, v15                ; alpha

    v_sub_f32       v13, v12, v14           ; score - m_new
    v_mul_f32       v13, s27, v13
    v_exp_f32       v13, v13                ; p

    v_fma_f32       v25, s26, v15, v13      ; l_new = l * alpha + p
    v_readfirstlane_b32 s25, v14
    v_readfirstlane_b32 s26, v25

    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15
    v_mul_f32       v13, s24, v13           ; pv = p * v_scale[t_cur]

    ; 7. Retire V[t_cur] (v9): vmcnt(1) keeps K[t_next] (v8) in flight; vmcnt(0) drains final step!
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lseq_drain_last
    s_waitcnt       vmcnt(1)
    s_branch        .Lseq_v_acc
.Lseq_drain_last:
    s_waitcnt       vmcnt(0)
.Lseq_v_acc:
    v_and_b32       v10, 0xFF, v9
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v16, v13, v11, v16

    v_bfe_u32       v10, v9, 8, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v17, v13, v11, v17

    v_bfe_u32       v10, v9, 16, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v18, v13, v11, v18

    v_bfe_u32       v10, v9, 24, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v19, v13, v11, v19

    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .Lseq_loop

.Lpost_seq_loop:
    ; Normalize by 1 / l and apply sigmoid output gate
    v_rcp_f32       v15, s26
    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15

    ; Load gate[q_head, lane*4..+3] and apply sigmoid(g) = 1 / (1 + exp(-g))
    s_add_u32       s20, s10, s19
    s_addc_u32      s21, s11, 0
    global_load_dwordx4 v[24:27], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s24, 0xBFB8AA3B         ; -log2(e)
    v_mul_f32       v24, s24, v24
    v_exp_f32       v24, v24
    v_add_f32       v24, 1.0, v24
    v_rcp_f32       v24, v24
    v_mul_f32       v16, v16, v24

    v_mul_f32       v25, s24, v25
    v_exp_f32       v25, v25
    v_add_f32       v25, 1.0, v25
    v_rcp_f32       v25, v25
    v_mul_f32       v17, v17, v25

    v_mul_f32       v26, s24, v26
    v_exp_f32       v26, v26
    v_add_f32       v26, 1.0, v26
    v_rcp_f32       v26, v26
    v_mul_f32       v18, v18, v26

    v_mul_f32       v27, s24, v27
    v_exp_f32       v27, v27
    v_add_f32       v27, 1.0, v27
    v_rcp_f32       v27, v27
    v_mul_f32       v19, v19, v27

    ; Store out[q_head, lane*4..+3]
    s_add_u32       s20, s8, s19
    s_addc_u32      s21, s9, 0
    global_store_dwordx4 v1, v[16:19], s[20:21]
    s_endpgm


; ============================================================================
; 2. swiglu_mul — Fused SwiGLU: y[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
;
; User SGPRs: s[0:1]=gate_ptr (FP32), s[2:3]=up_ptr (FP32), s[4:5]=y_ptr (FP16), s6=N
; System SGPR: s7 = tgid_x; Block: 32
; ============================================================================
.globl swiglu_mul
.p2align 8
.type swiglu_mul,@function

swiglu_mul:
    s_lshl_b32      s8, s7, 5
    v_add_nc_u32    v1, s8, v0
    v_cmp_gt_u32    vcc_lo, s6, v1
    s_and_saveexec_b32 s9, vcc_lo
    s_cbranch_execz .Lswiglu_done

    v_lshlrev_b32   v2, 2, v1
    global_load_dword v4, v2, s[0:1]        ; gate
    global_load_dword v5, v2, s[2:3]        ; up
    s_waitcnt       vmcnt(0)

    s_mov_b32       s10, 0xBFB8AA3B         ; -log2(e)
    v_mul_f32       v6, s10, v4
    v_exp_f32       v6, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v6, v4, v6              ; silu(gate)
    v_mul_f32       v6, v6, v5              ; silu(gate) * up
    v_cvt_f16_f32   v6, v6                  ; store FP16 for down_proj GEMV input

    v_lshlrev_b32   v3, 1, v1
    global_store_short v3, v6, s[4:5]

.Lswiglu_done:
    s_endpgm


; ============================================================================
; 3. flash_attn_swa_gqa_splitk — 32K-Context 8-Wave Split-K Flash-Attention
;    8 Wave32s per Q head (grid_x = 24, block_x = 256 -> 192 active waves on
;    8 CUs = 24 waves/CU!) with non-temporal `slc` KV streaming + exact
;    online-softmax merge in LDS (4160 B used -> lds_bytes = 4608 in RSRC2).
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa!
;   s[0:1]  = q_ptr        (FP32[24, 128])
;   s[2:3]  = k_cache_ptr  (uint8_t[8, max_seq, 128] FP8 E4M3FN)
;   s[4:5]  = v_cache_ptr  (uint8_t[8, max_seq, 128] FP8 E4M3FN)
;   s[6:7]  = kv_scale_ptr (FP32[8, max_seq, 2])
;   s[8:9]  = out_ptr      (FP32[24, 128])
;   s[10:11]= gate_ptr     (FP32[24, 128])
;   s12     = seq_len
;   s13     = swa_window   (1024 for SWA, 0 for full-attention)
;   s14     = sink_logit   (FP32 bits)
;   s15     = max_seq
; System SGPR: s16 = tgid_x (q_head 0..23)
; Grid: (24, 1, 1), Block: (256, 1, 1), LDS: 4608 B
; ============================================================================
.globl flash_attn_swa_gqa_splitk
.p2align 8
.type flash_attn_swa_gqa_splitk,@function

flash_attn_swa_gqa_splitk:
    ; lane = v0 & 31 (v30), wave_id = v0 >> 5 (s31, 0..7)
    v_and_b32       v30, 31, v0
    v_lshrrev_b32   v31, 5, v0
    v_readfirstlane_b32 s31, v31            ; s31 = wave_id (0..7)

    ; kv_head = q_head / 3
    s_mul_hi_u32    s17, s16, 0x55555556

    ; start_pos = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .Lsk_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .Lsk_full
    s_sub_u32       s18, s12, s13
.Lsk_full:

    ; Load Q[q_head, lane*4..+3] into v[4:7] and scale by 1/sqrt(128)
    s_lshl_b32      s19, s16, 9             ; q_head * 512 B
    s_add_u32       s20, s0, s19
    s_addc_u32      s21, s1, 0
    v_lshlrev_b32   v1, 4, v30              ; lane * 16 B
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s22, 0x3DB504F3         ; 1/sqrt(128)
    v_mul_f32       v4, s22, v4
    v_mul_f32       v5, s22, v5
    v_mul_f32       v6, s22, v6
    v_mul_f32       v7, s22, v7

    ; Base pointers for K/V cache of kv_head (64-bit safe for 32K+ context!)
    s_mul_i32       s22, s17, s15
    s_mul_hi_u32    s23, s17, s15
    s_lshl_b64      s[24:25], s[22:23], 7   ; * 128 B
    s_add_u32       s2, s2, s24
    s_addc_u32      s3, s3, s25
    s_add_u32       s4, s4, s24
    s_addc_u32      s5, s5, s25

    s_lshl_b64      s[24:25], s[22:23], 3   ; * 8 B for kv_scale
    s_add_u32       s6, s6, s24
    s_addc_u32      s7, s7, s25

    ; Wave 0 starts with (m = max(sink_logit, -2^99), l = 1.0f); waves 1..7 with (m = -2^99, l = 0.0f)
    s_cmp_eq_u32    s14, 0xFF800000
    s_cselect_b32   s24, 0xF1000000, s14
    s_cmp_eq_u32    s31, 0
    s_cselect_b32   s25, s24, 0xF1000000    ; m (-2^99 = -6.34e29f)
    s_cselect_b32   s26, 0x3F800000, 0      ; l

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0

    s_mov_b32       s27, 0x3FB8AA3B         ; log2(e)
    v_lshlrev_b32   v2, 2, v30              ; lane * 4 B

    ; t = start_pos + wave_id, stride 8 (max VGPR = v31 = 32 VGPRs exact!)
    s_add_u32       s28, s18, s31
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lsk_post_loop

    ; Prologue: Prefetch K[t0] (v8) & scales[t0] (s[22:23])
    s_lshl_b32      s29, s28, 7             ; t0 * 128 B
    v_add_nc_u32    v3, s29, v2
    global_load_dword v8, v3, s[2:3]        ; K[t0] (vmcnt -> 1)
    s_lshl_b32      s30, s28, 3             ; t0 * 8 B
    s_load_dwordx2  s[22:23], s[6:7], s30   ; scales[t0] (lgkmcnt -> 1)

.Lsk_seq_loop:
    ; 1. Issue V[t_cur] (v9) behind K[t_cur] (v8) -> FIFO: [K_cur(v8), V_cur(v9)] (vmcnt == 2)
    global_load_dword v9, v3, s[4:5]

    ; 2. Retire K[t_cur] (v8) & scales[t_cur] (s[22:23]); KEEP V[t_cur] (v9) IN FLIGHT (vmcnt == 1)!
    s_waitcnt       vmcnt(1) lgkmcnt(0)
    v_mov_b32       v29, v8                 ; save retired K_cur in v29 (<= v31!)
    s_mov_b32       s24, s23                ; save v_scale[t_cur]

    ; 3. Guard single-step / final stride-8 token: prefetch K[t_cur + 8] only if t_cur + 8 < seq_len!
    s_add_u32       s28, s28, 8             ; s28 = t_next = t_cur + 8
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lsk_no_knext
    v_add_nc_u32    v3, 1024, v3            ; +8 * 128 B = +1024 B
    global_load_dword v8, v3, s[2:3]        ; K[t_next] -> FIFO: [V_cur(v9), K_next(v8)] (vmcnt == 2)
.Lsk_no_knext:

    ; 4. Decode 4 K bytes (v29) & dot with Q while V[t_cur] (+ K[t_next]) stream!
    v_and_b32       v10, 0xFF, v29
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_mul_f32       v12, v4, v11

    v_bfe_u32       v10, v29, 8, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v5, v11, v12

    v_bfe_u32       v10, v29, 16, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v6, v11, v12

    v_bfe_u32       v10, v29, 24, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v12, v7, v11, v12

    v_mul_f32       v12, s22, v12

    ; Wave32 reduction of Q·K
    v_add_f32_dpp   v12, v12, v12 row_xmask:1 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:2 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:4 row_mask:0xf bank_mask:0xf
    v_add_f32_dpp   v12, v12, v12 row_xmask:8 row_mask:0xf bank_mask:0xf
    v_permlanex16_b32 v13, v12, 0, 0
    v_add_f32       v12, v12, v13           ; score

    ; 5. Prefetch scales[t_next] after ds_swizzle
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lsk_no_snext
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30
.Lsk_no_snext:

    ; 6. Online softmax update
    v_max_f32       v14, s25, v12
    v_sub_f32       v15, s25, v14
    v_mul_f32       v15, s27, v15
    v_exp_f32       v15, v15                ; alpha

    v_sub_f32       v13, v12, v14
    v_mul_f32       v13, s27, v13
    v_exp_f32       v13, v13                ; p

    v_fma_f32       v25, s26, v15, v13
    v_readfirstlane_b32 s25, v14
    v_readfirstlane_b32 s26, v25

    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15
    v_mul_f32       v13, s24, v13           ; p * v_scale[t_cur]

    ; 7. Retire V[t_cur] (v9) via vmcnt(1) (or vmcnt(0) on final step)
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .Lsk_drain_last
    s_waitcnt       vmcnt(1)
    s_branch        .Lsk_v_acc
.Lsk_drain_last:
    s_waitcnt       vmcnt(0)
.Lsk_v_acc:
    v_and_b32       v10, 0xFF, v9
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v16, v13, v11, v16

    v_bfe_u32       v10, v9, 8, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v17, v13, v11, v17

    v_bfe_u32       v10, v9, 16, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v18, v13, v11, v18

    v_bfe_u32       v10, v9, 24, 8
    DECODE_FP8_KV   v11, v10, v20, v21, v22
    v_fma_f32       v19, v13, v11, v19

    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .Lsk_seq_loop

.Lsk_post_loop:
    ; Write each wave's partial acc[0..3] to LDS[wave_id * 512 + lane * 16]
    s_lshl_b32      s29, s31, 9             ; wave_id * 512 B
    v_add_nc_u32    v3, s29, v1             ; wave_id * 512 + lane * 16
    ds_write_b128   v3, v[16:19]

    ; Lane 0 of each wave writes m_w to LDS[4096 + wave_id*4] and l_w to LDS[4128 + wave_id*4]
    v_cmp_eq_u32    vcc_lo, 0, v30
    s_and_saveexec_b32 s24, vcc_lo
    s_lshl_b32      s30, s31, 2             ; wave_id * 4 B
    v_mov_b32       v20, s30
    v_mov_b32       v21, s25                ; m_w
    v_mov_b32       v22, s26                ; l_w
    ds_write_b32    v20, v21 offset:4096
    ds_write_b32    v20, v22 offset:4128
    s_or_b32        exec_lo, exec_lo, s24

    s_waitcnt       lgkmcnt(0)
    s_barrier

    ; Only Wave 0 merges all 8 partial states in LDS and writes final output
    s_cmp_eq_u32    s31, 0
    s_cbranch_scc0  .Lsk_exit

    ; Pass 1: find m_global = max(m[0..7])
    v_mov_b32       v14, 0xF1000000         ; m_global = -2^99
    s_mov_b32       s28, 0                  ; w = 0..7
.Lsk_m_loop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v20, s29
    ds_read_b32     v21, v20 offset:4096
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v14, v14, v21
    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .Lsk_m_loop
    v_readfirstlane_b32 s25, v14            ; s25 = m_global

    ; Pass 2: merge l_global and acc[0..3] across w = 0..7
    v_mov_b32       v15, 0                  ; l_global
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    s_mov_b32       s28, 0
.Lsk_merge_loop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v20, s29
    ds_read_b32     v21, v20 offset:4096    ; m_w
    ds_read_b32     v22, v20 offset:4128    ; l_w
    s_lshl_b32      s30, s28, 9             ; w * 512 B
    v_add_nc_u32    v3, s30, v1
    ds_read_b128    v[24:27], v3            ; acc_w[0..3]
    s_waitcnt       lgkmcnt(0)

    v_sub_f32       v21, v21, s25           ; m_w - m_global
    v_mul_f32       v21, s27, v21
    v_exp_f32       v21, v21                ; alpha_w

    v_fma_f32       v15, v22, v21, v15      ; l_global += l_w * alpha_w
    v_fma_f32       v16, v24, v21, v16
    v_fma_f32       v17, v25, v21, v17
    v_fma_f32       v18, v26, v21, v18
    v_fma_f32       v19, v27, v21, v19

    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .Lsk_merge_loop

    ; Normalize by 1 / l_global
    v_rcp_f32       v15, v15
    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15

    ; Load gate[q_head, lane*4..+3] and apply sigmoid(g)
    s_add_u32       s20, s10, s19
    s_addc_u32      s21, s11, 0
    global_load_dwordx4 v[24:27], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s24, 0xBFB8AA3B         ; -log2(e)
    v_mul_f32       v24, s24, v24
    v_exp_f32       v24, v24
    v_add_f32       v24, 1.0, v24
    v_rcp_f32       v24, v24
    v_mul_f32       v16, v16, v24

    v_mul_f32       v25, s24, v25
    v_exp_f32       v25, v25
    v_add_f32       v25, 1.0, v25
    v_rcp_f32       v25, v25
    v_mul_f32       v17, v17, v25

    v_mul_f32       v26, s24, v26
    v_exp_f32       v26, v26
    v_add_f32       v26, 1.0, v26
    v_rcp_f32       v26, v26
    v_mul_f32       v18, v18, v26

    v_mul_f32       v27, s24, v27
    v_exp_f32       v27, v27
    v_add_f32       v27, 1.0, v27
    v_rcp_f32       v27, v27
    v_mul_f32       v19, v19, v27

    ; Store out[q_head, lane*4..+3]
    s_add_u32       s20, s8, s19
    s_addc_u32      s21, s9, 0
    global_store_dwordx4 v1, v[16:19], s[20:21]

.Lsk_exit:
    s_endpgm


; ----------------------------------------------------------------------------
; Macros for flash_attn_swa_gqa_3q (GQA-3 shared-KV, 1x FP8 decode for 3 Qs!)
; ----------------------------------------------------------------------------
.macro ATTN3Q_WAVE32_SUM val, tmp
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

; Process 1 KV token (k_raw, v_raw, s_ks, s_vs) against ALL 3 Q heads!
; Clobbers v32..v43.
.macro ATTN3Q_STEP k_raw, v_raw, s_ks, s_vs
    ; Decode 4 K bytes ONCE into v[32:35]
    v_and_b32       v39, 0xFF, \k_raw
    DECODE_FP8_KV   v32, v39, v40, v41, v42
    v_bfe_u32       v39, \k_raw, 8, 8
    DECODE_FP8_KV   v33, v39, v40, v41, v42
    v_bfe_u32       v39, \k_raw, 16, 8
    DECODE_FP8_KV   v34, v39, v40, v41, v42
    v_bfe_u32       v39, \k_raw, 24, 8
    DECODE_FP8_KV   v35, v39, v40, v41, v42

    ; Dot K with Q0 (v[4:7]), Q1 (v[8:11]), Q2 (v[12:15]) simultaneously!
    v_mul_f32       v36, v4,  v32
    v_mul_f32       v37, v8,  v32
    v_mul_f32       v38, v12, v32
    v_fma_f32       v36, v5,  v33, v36
    v_fma_f32       v37, v9,  v33, v37
    v_fma_f32       v38, v13, v33, v38
    v_fma_f32       v36, v6,  v34, v36
    v_fma_f32       v37, v10, v34, v37
    v_fma_f32       v38, v14, v34, v38
    v_fma_f32       v36, v7,  v35, v36
    v_fma_f32       v37, v11, v35, v37
    v_fma_f32       v38, v15, v35, v38

    v_mul_f32       v36, \s_ks, v36
    v_mul_f32       v37, \s_ks, v37
    v_mul_f32       v38, \s_ks, v38

    ATTN3Q_WAVE32_SUM v36, v39
    ATTN3Q_WAVE32_SUM v37, v39
    ATTN3Q_WAVE32_SUM v38, v39

    ; Online softmax update for Q0 (s32=m0, s33=l0, v[16:19]=O0)
    v_max_f32       v39, s32, v36           ; m_new
    v_sub_f32       v40, s32, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40                ; alpha0
    v_sub_f32       v36, v36, v39
    v_mul_f32       v36, s26, v36
    v_exp_f32       v36, v36                ; p0
    v_fma_f32       v41, s33, v40, v36
    v_readfirstlane_b32 s32, v39
    v_readfirstlane_b32 s33, v41
    v_mul_f32       v16, v16, v40
    v_mul_f32       v17, v17, v40
    v_mul_f32       v18, v18, v40
    v_mul_f32       v19, v19, v40
    v_mul_f32       v36, \s_vs, v36         ; p0 * v_scale

    ; Online softmax update for Q1 (s34=m1, s35=l1, v[20:23]=O1)
    v_max_f32       v39, s34, v37
    v_sub_f32       v40, s34, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40                ; alpha1
    v_sub_f32       v37, v37, v39
    v_mul_f32       v37, s26, v37
    v_exp_f32       v37, v37                ; p1
    v_fma_f32       v41, s35, v40, v37
    v_readfirstlane_b32 s34, v39
    v_readfirstlane_b32 s35, v41
    v_mul_f32       v20, v20, v40
    v_mul_f32       v21, v21, v40
    v_mul_f32       v22, v22, v40
    v_mul_f32       v23, v23, v40
    v_mul_f32       v37, \s_vs, v37         ; p1 * v_scale

    ; Online softmax update for Q2 (s36=m2, s37=l2, v[24:27]=O2)
    v_max_f32       v39, s36, v38
    v_sub_f32       v40, s36, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40                ; alpha2
    v_sub_f32       v38, v38, v39
    v_mul_f32       v38, s26, v38
    v_exp_f32       v38, v38                ; p2
    v_fma_f32       v41, s37, v40, v38
    v_readfirstlane_b32 s36, v39
    v_readfirstlane_b32 s37, v41
    v_mul_f32       v24, v24, v40
    v_mul_f32       v25, v25, v40
    v_mul_f32       v26, v26, v40
    v_mul_f32       v27, v27, v40
    v_mul_f32       v38, \s_vs, v38         ; p2 * v_scale

    ; Decode 4 V bytes ONCE into v[32:35] and accumulate into O0, O1, O2!
    v_and_b32       v39, 0xFF, \v_raw
    DECODE_FP8_KV   v32, v39, v40, v41, v42
    v_bfe_u32       v39, \v_raw, 8, 8
    DECODE_FP8_KV   v33, v39, v40, v41, v42
    v_bfe_u32       v39, \v_raw, 16, 8
    DECODE_FP8_KV   v34, v39, v40, v41, v42
    v_bfe_u32       v39, \v_raw, 24, 8
    DECODE_FP8_KV   v35, v39, v40, v41, v42

    v_fma_f32       v16, v36, v32, v16
    v_fma_f32       v17, v36, v33, v17
    v_fma_f32       v18, v36, v34, v18
    v_fma_f32       v19, v36, v35, v19

    v_fma_f32       v20, v37, v32, v20
    v_fma_f32       v21, v37, v33, v21
    v_fma_f32       v22, v37, v34, v22
    v_fma_f32       v23, v37, v35, v23

    v_fma_f32       v24, v38, v32, v24
    v_fma_f32       v25, v38, v33, v25
    v_fma_f32       v26, v38, v34, v26
    v_fma_f32       v27, v38, v35, v27
.endm



; ============================================================================
; 4. flash_attn_swa_gqa_3q — GQA-3 Shared-KV 8-Wave Ping-Pong Flash-Attention
;    1 WG per KV head (grid_x=8, block_x=256 = 64 active waves), reads K & V
;    EXACTLY ONCE with non-temporal `slc` + 2x ping-pong double-buffering,
;    decodes FP8 ONCE, and updates all 3 Q heads in registers simultaneously!
;
; User SGPR ABI (16): IDENTICAL to flash_attn_swa_gqa!
; System SGPR: s16 = tgid_x (kv_head 0..7)
; Grid: (8, 1, 1), Block: (256, 1, 1), VGPRs: 48, SGPRs: 48, LDS: 4608 B
; ============================================================================
.globl flash_attn_swa_gqa_3q
.p2align 8
.type flash_attn_swa_gqa_3q,@function

; Interleaved 3-head Wave32 sum reduction (4 lgkmcnt stalls instead of 12!)
.macro ATTN3Q_WAVE32_SUM3 a, b, c, t0, t1, t2
    ds_swizzle_b32  \t0, \a offset:0x041F
    ds_swizzle_b32  \t1, \b offset:0x041F
    ds_swizzle_b32  \t2, \c offset:0x041F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \a, \a, \t0
    v_add_f32       \b, \b, \t1
    v_add_f32       \c, \c, \t2

    ds_swizzle_b32  \t0, \a offset:0x081F
    ds_swizzle_b32  \t1, \b offset:0x081F
    ds_swizzle_b32  \t2, \c offset:0x081F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \a, \a, \t0
    v_add_f32       \b, \b, \t1
    v_add_f32       \c, \c, \t2

    ds_swizzle_b32  \t0, \a offset:0x101F
    ds_swizzle_b32  \t1, \b offset:0x101F
    ds_swizzle_b32  \t2, \c offset:0x101F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \a, \a, \t0
    v_add_f32       \b, \b, \t1
    v_add_f32       \c, \c, \t2

    ds_swizzle_b32  \t0, \a offset:0x201F
    ds_swizzle_b32  \t1, \b offset:0x201F
    ds_swizzle_b32  \t2, \c offset:0x201F
    s_waitcnt       lgkmcnt(0)
    v_add_f32       \a, \a, \t0
    v_add_f32       \b, \b, \t1
    v_add_f32       \c, \c, \t2

    v_permlanex16_b32 \t0, \a, 0, 0
    v_permlanex16_b32 \t1, \b, 0, 0
    v_permlanex16_b32 \t2, \c, 0, 0
    v_add_f32       \a, \a, \t0
    v_add_f32       \b, \b, \t1
    v_add_f32       \c, \c, \t2
.endm

; ----------------------------------------------------------------------------
; Macro: ATTN3Q_STEP_LUT — Uses 1 KB LDS[0..1023] FP8->FP32 LUT across all 3
;        GQA Q heads + interleaved 3-way Wave32 reduction + overlapped V LUT
;        reads hidden behind 3x online-softmax exp/mul!
; ----------------------------------------------------------------------------
.macro ATTN3Q_STEP_LUT k_raw, v_raw, s_ks, s_vs
    ; Decode 4 K bytes via 1 KB LDS[0..1023] LUT
    v_and_b32       v39, 0xFF, \k_raw
    v_lshlrev_b32   v39, 2, v39
    ds_read_b32     v32, v39
    v_bfe_u32       v40, \k_raw, 8, 8
    v_lshlrev_b32   v40, 2, v40
    ds_read_b32     v33, v40
    v_bfe_u32       v41, \k_raw, 16, 8
    v_lshlrev_b32   v41, 2, v41
    ds_read_b32     v34, v41
    v_bfe_u32       v42, \k_raw, 24, 8
    v_lshlrev_b32   v42, 2, v42
    ds_read_b32     v35, v42
    s_waitcnt       lgkmcnt(0)

    v_mul_f32       v36, v4,  v32
    v_mul_f32       v37, v8,  v32
    v_mul_f32       v38, v12, v32
    v_fma_f32       v36, v5,  v33, v36
    v_fma_f32       v37, v9,  v33, v37
    v_fma_f32       v38, v13, v33, v38
    v_fma_f32       v36, v6,  v34, v36
    v_fma_f32       v37, v10, v34, v37
    v_fma_f32       v38, v14, v34, v38
    v_fma_f32       v36, v7,  v35, v36
    v_fma_f32       v37, v11, v35, v37
    v_fma_f32       v38, v15, v35, v38

    v_mul_f32       v36, \s_ks, v36
    v_mul_f32       v37, \s_ks, v37
    v_mul_f32       v38, \s_ks, v38

    ; Interleaved 3-head Wave32 reduction (4 stalls instead of 12!)
    ATTN3Q_WAVE32_SUM3 v36, v37, v38, v39, v40, v41

    ; Issue 4 V LUT reads NOW so they overlap with 3x online softmax (45 insns)!
    v_and_b32       v39, 0xFF, \v_raw
    v_lshlrev_b32   v39, 2, v39
    ds_read_b32     v32, v39
    v_bfe_u32       v40, \v_raw, 8, 8
    v_lshlrev_b32   v40, 2, v40
    ds_read_b32     v33, v40
    v_bfe_u32       v41, \v_raw, 16, 8
    v_lshlrev_b32   v41, 2, v41
    ds_read_b32     v34, v41
    v_bfe_u32       v42, \v_raw, 24, 8
    v_lshlrev_b32   v42, 2, v42
    ds_read_b32     v35, v42

    ; Online softmax update Q0
    v_max_f32       v39, s32, v36
    v_sub_f32       v40, s32, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40
    v_sub_f32       v36, v36, v39
    v_mul_f32       v36, s26, v36
    v_exp_f32       v36, v36
    v_fma_f32       v41, s33, v40, v36
    v_readfirstlane_b32 s32, v39
    v_readfirstlane_b32 s33, v41
    v_mul_f32       v16, v16, v40
    v_mul_f32       v17, v17, v40
    v_mul_f32       v18, v18, v40
    v_mul_f32       v19, v19, v40
    v_mul_f32       v36, \s_vs, v36

    ; Online softmax update Q1
    v_max_f32       v39, s34, v37
    v_sub_f32       v40, s34, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40
    v_sub_f32       v37, v37, v39
    v_mul_f32       v37, s26, v37
    v_exp_f32       v37, v37
    v_fma_f32       v41, s35, v40, v37
    v_readfirstlane_b32 s34, v39
    v_readfirstlane_b32 s35, v41
    v_mul_f32       v20, v20, v40
    v_mul_f32       v21, v21, v40
    v_mul_f32       v22, v22, v40
    v_mul_f32       v23, v23, v40
    v_mul_f32       v37, \s_vs, v37

    ; Online softmax update Q2
    v_max_f32       v39, s36, v38
    v_sub_f32       v40, s36, v39
    v_mul_f32       v40, s26, v40
    v_exp_f32       v40, v40
    v_sub_f32       v38, v38, v39
    v_mul_f32       v38, s26, v38
    v_exp_f32       v38, v38
    v_fma_f32       v41, s37, v40, v38
    v_readfirstlane_b32 s36, v39
    v_readfirstlane_b32 s37, v41
    v_mul_f32       v24, v24, v40
    v_mul_f32       v25, v25, v40
    v_mul_f32       v26, v26, v40
    v_mul_f32       v27, v27, v40
    v_mul_f32       v38, \s_vs, v38

    ; V LUT reads already completed during softmax!
    s_waitcnt       lgkmcnt(0)

    v_fma_f32       v16, v36, v32, v16
    v_fma_f32       v17, v36, v33, v17
    v_fma_f32       v18, v36, v34, v18
    v_fma_f32       v19, v36, v35, v19

    v_fma_f32       v20, v37, v32, v20
    v_fma_f32       v21, v37, v33, v21
    v_fma_f32       v22, v37, v34, v22
    v_fma_f32       v23, v37, v35, v23

    v_fma_f32       v24, v38, v32, v24
    v_fma_f32       v25, v38, v33, v25
    v_fma_f32       v26, v38, v34, v26
    v_fma_f32       v27, v38, v35, v27
.endm

flash_attn_swa_gqa_3q:
    ; All 256 threads build 256-entry FP8->FP32 LUT in LDS[0..1023] in 1 step!
    DECODE_FP8_KV   v40, v0, v41, v42, v43
    v_lshlrev_b32   v41, 2, v0
    ds_write_b32    v41, v40
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v3, 31, v0              ; lane (0..31)
    v_lshrrev_b32   v40, 5, v0
    v_readfirstlane_b32 s27, v40            ; s27 = wave_id (0..7)

    ; q_base_head = kv_head * 3; q_base_bytes = q_base_head * 512
    s_mul_i32       s17, s16, 3
    s_lshl_b32      s19, s17, 9

    ; start_pos = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .L3q_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .L3q_full
    s_sub_u32       s18, s12, s13
.L3q_full:

    ; Load Q0, Q1, Q2 for this KV head into v[4:7], v[8:11], v[12:15]
    v_lshlrev_b32   v1, 4, v3               ; lane * 16 B
    v_lshlrev_b32   v2, 2, v3               ; lane * 4 B

    s_add_u32       s20, s0, s19
    s_addc_u32      s21, s1, 0
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_add_u32       s20, s20, 512
    s_addc_u32      s21, s21, 0
    global_load_dwordx4 v[8:11], v1, s[20:21]
    s_add_u32       s20, s20, 512
    s_addc_u32      s21, s21, 0
    global_load_dwordx4 v[12:15], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s29, 0x3DB504F3         ; 1/sqrt(128)
    v_mul_f32       v4,  s29, v4
    v_mul_f32       v5,  s29, v5
    v_mul_f32       v6,  s29, v6
    v_mul_f32       v7,  s29, v7
    v_mul_f32       v8,  s29, v8
    v_mul_f32       v9,  s29, v9
    v_mul_f32       v10, s29, v10
    v_mul_f32       v11, s29, v11
    v_mul_f32       v12, s29, v12
    v_mul_f32       v13, s29, v13
    v_mul_f32       v14, s29, v14
    v_mul_f32       v15, s29, v15

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s20, s16, s15
    s_mul_hi_u32    s21, s16, s15
    s_lshl_b64      s[22:23], s[20:21], 7   ; * 128 B
    s_add_u32       s2, s2, s22
    s_addc_u32      s3, s3, s23
    s_add_u32       s4, s4, s22
    s_addc_u32      s5, s5, s23

    s_lshl_b64      s[22:23], s[20:21], 3   ; * 8 B
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, s23

    ; Initialize (m0,l0), (m1,l1), (m2,l2) and O0, O1, O2
    s_cmp_eq_u32    s27, 0
    s_cselect_b32   s32, s14, 0xF1000000
    s_cselect_b32   s33, 0x3F800000, 0
    s_mov_b32       s34, s32
    s_mov_b32       s35, s33
    s_mov_b32       s36, s32
    s_mov_b32       s37, s33

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    v_mov_b32       v24, 0
    v_mov_b32       v25, 0
    v_mov_b32       v26, 0
    v_mov_b32       v27, 0

    s_mov_b32       s26, 0x3FB8AA3B         ; log2(e)

    ; t = start_pos + wave_id, stride 8, 2x ping-pong double-buffered!
    s_add_u32       s28, s18, s27
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3q_merge

    ; Prefetch token 0 -> Buf A (v28, v29, s[22:23])
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v28, v43, s[2:3] slc
    global_load_dword v29, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

    s_add_u32       s28, s28, 8
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3q_tail_A

.L3q_pp_loop:
    ; Issue next token -> Buf B (v30, v31, s[24:25])
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v30, v43, s[2:3] slc
    global_load_dword v31, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[24:25], s[6:7], s30

    ; Drain Buf A while Buf B streams from LPDDR5
    s_waitcnt       vmcnt(2) lgkmcnt(1)
    ATTN3Q_STEP_LUT v28, v29, s22, s23

    s_add_u32       s28, s28, 8
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3q_tail_B

    ; Issue next token -> Buf A (v28, v29, s[22:23])
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v28, v43, s[2:3] slc
    global_load_dword v29, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

    ; Drain Buf B while Buf A streams from LPDDR5
    s_waitcnt       vmcnt(2) lgkmcnt(1)
    ATTN3Q_STEP_LUT v30, v31, s24, s25

    s_add_u32       s28, s28, 8
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .L3q_pp_loop

.L3q_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    ATTN3Q_STEP_LUT v28, v29, s22, s23
    s_branch        .L3q_merge

.L3q_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    ATTN3Q_STEP_LUT v30, v31, s24, s25

.L3q_merge:
    ; Ensure all 8 waves are done reading LDS[0..1023] LUT before reusing LDS for merge!
    s_barrier
    ; Sequential 3-head LDS merge using the same 4160 B LDS buffer!
    ; Loop q_local = 0, 1, 2 (s38)
    s_mov_b32       s38, 0

.L3q_q_merge_loop:
    ; Copy selected head's (O[0..3], m, l) into v[4:7], s22, s23 (Q0..Q2 no longer needed!)
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .L3q_sel_1
    v_mov_b32       v4, v16
    v_mov_b32       v5, v17
    v_mov_b32       v6, v18
    v_mov_b32       v7, v19
    s_mov_b32       s22, s32
    s_mov_b32       s23, s33
    s_branch        .L3q_do_lds
.L3q_sel_1:
    s_cmp_eq_u32    s38, 1
    s_cbranch_scc0  .L3q_sel_2
    v_mov_b32       v4, v20
    v_mov_b32       v5, v21
    v_mov_b32       v6, v22
    v_mov_b32       v7, v23
    s_mov_b32       s22, s34
    s_mov_b32       s23, s35
    s_branch        .L3q_do_lds
.L3q_sel_2:
    v_mov_b32       v4, v24
    v_mov_b32       v5, v25
    v_mov_b32       v6, v26
    v_mov_b32       v7, v27
    s_mov_b32       s22, s36
    s_mov_b32       s23, s37

.L3q_do_lds:
    s_lshl_b32      s29, s27, 9
    v_add_nc_u32    v43, s29, v1
    ds_write_b128   v43, v[4:7]

    v_cmp_eq_u32    vcc_lo, 0, v3
    s_and_saveexec_b32 s30, vcc_lo
    s_lshl_b32      s31, s27, 2
    v_mov_b32       v40, s31
    v_mov_b32       v41, s22
    v_mov_b32       v42, s23
    ds_write_b32    v40, v41 offset:4096
    ds_write_b32    v40, v42 offset:4128
    s_or_b32        exec_lo, exec_lo, s30

    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .L3q_next_q

    ; Wave 0: Pass 1 find m_global
    v_mov_b32       v39, 0xF1000000
    s_mov_b32       s28, 0
.L3q_m_loop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v40, s29
    ds_read_b32     v41, v40 offset:4096
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v39, v39, v41
    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .L3q_m_loop
    v_readfirstlane_b32 s31, v39            ; m_global

    ; Wave 0: Pass 2 merge l_global (v39) and out (v[4:7])
    v_mov_b32       v39, 0
    v_mov_b32       v4,  0
    v_mov_b32       v5,  0
    v_mov_b32       v6,  0
    v_mov_b32       v7,  0
    s_mov_b32       s28, 0
.L3q_mg_loop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v40, s29
    ds_read_b32     v41, v40 offset:4096    ; m_w
    ds_read_b32     v42, v40 offset:4128    ; l_w
    s_lshl_b32      s30, s28, 9
    v_add_nc_u32    v43, s30, v1
    ds_read_b128    v[32:35], v43           ; acc_w[0..3]
    s_waitcnt       lgkmcnt(0)

    v_sub_f32       v41, v41, s31
    v_mul_f32       v41, s26, v41
    v_exp_f32       v41, v41                ; alpha_w

    v_fma_f32       v39, v42, v41, v39      ; l_global
    v_fma_f32       v4,  v32, v41, v4
    v_fma_f32       v5,  v33, v41, v5
    v_fma_f32       v6,  v34, v41, v6
    v_fma_f32       v7,  v35, v41, v7

    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .L3q_mg_loop

    v_rcp_f32       v39, v39
    v_mul_f32       v4,  v4,  v39
    v_mul_f32       v5,  v5,  v39
    v_mul_f32       v6,  v6,  v39
    v_mul_f32       v7,  v7,  v39

    ; Load gate[q_base + q_local] and apply sigmoid
    s_lshl_b32      s29, s38, 9             ; q_local * 512 B
    s_add_u32       s29, s19, s29           ; (q_base + q_local) * 512 B
    s_add_u32       s20, s10, s29
    s_addc_u32      s21, s11, 0
    global_load_dwordx4 v[32:35], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s30, 0xBFB8AA3B         ; -log2(e)
    v_mul_f32       v32, s30, v32
    v_exp_f32       v32, v32
    v_add_f32       v32, 1.0, v32
    v_rcp_f32       v32, v32
    v_mul_f32       v4,  v4,  v32

    v_mul_f32       v33, s30, v33
    v_exp_f32       v33, v33
    v_add_f32       v33, 1.0, v33
    v_rcp_f32       v33, v33
    v_mul_f32       v5,  v5,  v33

    v_mul_f32       v34, s30, v34
    v_exp_f32       v34, v34
    v_add_f32       v34, 1.0, v34
    v_rcp_f32       v34, v34
    v_mul_f32       v6,  v6,  v34

    v_mul_f32       v35, s30, v35
    v_exp_f32       v35, v35
    v_add_f32       v35, 1.0, v35
    v_rcp_f32       v35, v35
    v_mul_f32       v7,  v7,  v35

    s_add_u32       s20, s8, s29
    s_addc_u32      s21, s9, 0
    global_store_dwordx4 v1, v[4:7], s[20:21]

.L3q_next_q:
    s_barrier
    s_add_u32       s38, s38, 1
    s_cmp_lt_u32    s38, 3
    s_cbranch_scc1  .L3q_q_merge_loop

    s_endpgm


; (ATTN3Q_STEP_LUT defined above before flash_attn_swa_gqa_3q)


; ============================================================================
; 5. flash_attn_swa_gqa_3q_splitk — 1 KB LDS FP8 LUT + Multi-WG Split-K GQA-3
;    grid = (8, S_splits, 1) (e.g. S_splits=4 -> 32 WGs x 8 waves = 256 waves!)
;    block = (256, 1, 1), vgprs = 48, sgprs = 48, lds_bytes = 5632 (5184 B used).
;    Follow with flash_attn_merge_splitk to combine splits + apply sigmoid gate.
;
; User SGPR ABI (16):
;   s[0:1]  = q_ptr           (FP32[24, 128])
;   s[2:3]  = k_cache_ptr     (uint8_t[8, max_seq, 128])
;   s[4:5]  = v_cache_ptr     (uint8_t[8, max_seq, 128])
;   s[6:7]  = kv_scale_ptr    (FP32[8, max_seq, 2])
;   s[8:9]  = partial_out_ptr (FP32[24, S_splits, 128])
;   s[10:11]= partial_ml_ptr  (FP32[24, S_splits, 2])
;   s12     = seq_len
;   s13     = swa_window
;   s14     = sink_logit      (FP32 bits; applied only on split==0)
;   s15     = (S_splits << 24) | (max_seq & 0x00FFFFFF)
; System SGPRs (grid_y = S_splits > 1):
;   s16     = tgid_x          (kv_head 0..7)
;   s17     = tgid_y          (split 0..S_splits-1)
; ============================================================================
.globl flash_attn_swa_gqa_3q_splitk
.p2align 8
.type flash_attn_swa_gqa_3q_splitk,@function

flash_attn_swa_gqa_3q_splitk:
    ; All 256 threads build 256-entry FP8->FP32 LUT in LDS[0..1023] in 1 step!
    DECODE_FP8_KV   v40, v0, v41, v42, v43
    v_lshlrev_b32   v41, 2, v0
    ds_write_b32    v41, v40
    s_waitcnt       lgkmcnt(0)
    s_barrier

    v_and_b32       v3, 31, v0              ; lane (0..31)
    v_lshrrev_b32   v40, 5, v0
    v_readfirstlane_b32 s27, v40            ; wave_id (0..7)

    ; Unpack S_splits (s39) and max_seq (s40) from s15
    s_lshr_b32      s39, s15, 24            ; S_splits
    s_and_b32       s40, s15, 0x00FFFFFF    ; max_seq
    s_lshl_b32      s41, s39, 3             ; token stride = S_splits * 8

    ; q_base_head = kv_head * 3 (s42); q_base_bytes = q_base_head * 512 (s19)
    s_mul_i32       s42, s16, 3
    s_lshl_b32      s19, s42, 9

    ; start_pos
    s_mov_b32       s18, 0
    s_cmp_gt_u32    s13, 0
    s_cbranch_scc0  .L3qsk_full
    s_cmp_gt_u32    s12, s13
    s_cbranch_scc0  .L3qsk_full
    s_sub_u32       s18, s12, s13
.L3qsk_full:

    ; Load Q0, Q1, Q2 and scale by 1/sqrt(128)
    v_lshlrev_b32   v1, 4, v3               ; lane * 16 B
    v_lshlrev_b32   v2, 2, v3               ; lane * 4 B
    s_add_u32       s20, s0, s19
    s_addc_u32      s21, s1, 0
    global_load_dwordx4 v[4:7], v1, s[20:21]
    s_add_u32       s20, s20, 512
    s_addc_u32      s21, s21, 0
    global_load_dwordx4 v[8:11], v1, s[20:21]
    s_add_u32       s20, s20, 512
    s_addc_u32      s21, s21, 0
    global_load_dwordx4 v[12:15], v1, s[20:21]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s29, 0x3DB504F3
    v_mul_f32       v4,  s29, v4
    v_mul_f32       v5,  s29, v5
    v_mul_f32       v6,  s29, v6
    v_mul_f32       v7,  s29, v7
    v_mul_f32       v8,  s29, v8
    v_mul_f32       v9,  s29, v9
    v_mul_f32       v10, s29, v10
    v_mul_f32       v11, s29, v11
    v_mul_f32       v12, s29, v12
    v_mul_f32       v13, s29, v13
    v_mul_f32       v14, s29, v14
    v_mul_f32       v15, s29, v15

    ; 64-bit KV cache base for kv_head = s16
    s_mul_i32       s20, s16, s40
    s_mul_hi_u32    s21, s16, s40
    s_lshl_b64      s[22:23], s[20:21], 7
    s_add_u32       s2, s2, s22
    s_addc_u32      s3, s3, s23
    s_add_u32       s4, s4, s22
    s_addc_u32      s5, s5, s23
    s_lshl_b64      s[22:23], s[20:21], 3
    s_add_u32       s6, s6, s22
    s_addc_u32      s7, s7, s23

    ; Sink applied ONLY on (split == 0 && wave_id == 0)
    s_or_b32        s29, s17, s27
    s_cmp_eq_u32    s29, 0
    s_cselect_b32   s32, s14, 0xF1000000
    s_cselect_b32   s33, 0x3F800000, 0
    s_mov_b32       s34, s32
    s_mov_b32       s35, s33
    s_mov_b32       s36, s32
    s_mov_b32       s37, s33

    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    v_mov_b32       v20, 0
    v_mov_b32       v21, 0
    v_mov_b32       v22, 0
    v_mov_b32       v23, 0
    v_mov_b32       v24, 0
    v_mov_b32       v25, 0
    v_mov_b32       v26, 0
    v_mov_b32       v27, 0

    s_mov_b32       s26, 0x3FB8AA3B         ; log2(e)

    ; t = start_pos + split * 8 + wave_id, stride = S_splits * 8 (s41)
    s_lshl_b32      s28, s17, 3
    s_add_u32       s28, s28, s27
    s_add_u32       s28, s28, s18
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3qsk_merge

    ; Prefetch first token -> Buf A (v28, v29, s[22:23])
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v28, v43, s[2:3] slc
    global_load_dword v29, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

    s_add_u32       s28, s28, s41
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3qsk_tail_A

.L3qsk_pp:
    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v30, v43, s[2:3] slc
    global_load_dword v31, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[24:25], s[6:7], s30

    s_waitcnt       vmcnt(2) lgkmcnt(1)
    ATTN3Q_STEP_LUT v28, v29, s22, s23

    s_add_u32       s28, s28, s41
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc0  .L3qsk_tail_B

    s_lshl_b32      s29, s28, 7
    v_add_nc_u32    v43, s29, v2
    global_load_dword v28, v43, s[2:3] slc
    global_load_dword v29, v43, s[4:5] slc
    s_lshl_b32      s30, s28, 3
    s_load_dwordx2  s[22:23], s[6:7], s30

    s_waitcnt       vmcnt(2) lgkmcnt(1)
    ATTN3Q_STEP_LUT v30, v31, s24, s25

    s_add_u32       s28, s28, s41
    s_cmp_lt_u32    s28, s12
    s_cbranch_scc1  .L3qsk_pp

.L3qsk_tail_A:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    ATTN3Q_STEP_LUT v28, v29, s22, s23
    s_branch        .L3qsk_merge

.L3qsk_tail_B:
    s_waitcnt       vmcnt(0) lgkmcnt(0)
    ATTN3Q_STEP_LUT v30, v31, s24, s25

.L3qsk_merge:
    ; Merge 8 waves per Q head in LDS[1024..5183], store partial (m, l, acc[128])
    s_mov_b32       s38, 0
.L3qsk_q_loop:
    s_cmp_eq_u32    s38, 0
    s_cbranch_scc0  .L3qsk_sel1
    v_mov_b32       v4, v16
    v_mov_b32       v5, v17
    v_mov_b32       v6, v18
    v_mov_b32       v7, v19
    s_mov_b32       s22, s32
    s_mov_b32       s23, s33
    s_branch        .L3qsk_lds
.L3qsk_sel1:
    s_cmp_eq_u32    s38, 1
    s_cbranch_scc0  .L3qsk_sel2
    v_mov_b32       v4, v20
    v_mov_b32       v5, v21
    v_mov_b32       v6, v22
    v_mov_b32       v7, v23
    s_mov_b32       s22, s34
    s_mov_b32       s23, s35
    s_branch        .L3qsk_lds
.L3qsk_sel2:
    v_mov_b32       v4, v24
    v_mov_b32       v5, v25
    v_mov_b32       v6, v26
    v_mov_b32       v7, v27
    s_mov_b32       s22, s36
    s_mov_b32       s23, s37

.L3qsk_lds:
    s_lshl_b32      s29, s27, 9
    v_add_nc_u32    v43, s29, v1
    ds_write_b128   v43, v[4:7] offset:1024

    v_cmp_eq_u32    vcc_lo, 0, v3
    s_and_saveexec_b32 s30, vcc_lo
    s_lshl_b32      s31, s27, 2
    v_mov_b32       v40, s31
    v_mov_b32       v41, s22
    v_mov_b32       v42, s23
    ds_write_b32    v40, v41 offset:5120
    ds_write_b32    v40, v42 offset:5152
    s_or_b32        exec_lo, exec_lo, s30

    s_waitcnt       lgkmcnt(0)
    s_barrier

    s_cmp_eq_u32    s27, 0
    s_cbranch_scc0  .L3qsk_next_q

    v_mov_b32       v39, 0xF1000000
    s_mov_b32       s28, 0
.L3qsk_mloop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v40, s29
    ds_read_b32     v41, v40 offset:5120
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v39, v39, v41
    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .L3qsk_mloop
    v_readfirstlane_b32 s31, v39            ; m_split

    v_mov_b32       v39, 0                  ; l_split
    v_mov_b32       v4,  0
    v_mov_b32       v5,  0
    v_mov_b32       v6,  0
    v_mov_b32       v7,  0
    s_mov_b32       s28, 0
.L3qsk_mgloop:
    s_lshl_b32      s29, s28, 2
    v_mov_b32       v40, s29
    ds_read_b32     v41, v40 offset:5120
    ds_read_b32     v42, v40 offset:5152
    s_lshl_b32      s30, s28, 9
    v_add_nc_u32    v43, s30, v1
    ds_read_b128    v[32:35], v43 offset:1024
    s_waitcnt       lgkmcnt(0)

    v_sub_f32       v41, v41, s31
    v_mul_f32       v41, s26, v41
    v_exp_f32       v41, v41

    v_fma_f32       v39, v42, v41, v39
    v_fma_f32       v4,  v32, v41, v4
    v_fma_f32       v5,  v33, v41, v5
    v_fma_f32       v6,  v34, v41, v6
    v_fma_f32       v7,  v35, v41, v7

    s_add_u32       s28, s28, 1
    s_cmp_lt_u32    s28, 8
    s_cbranch_scc1  .L3qsk_mgloop

    ; Store unnormalized partial_out[(q_base+q_local)*S_splits + split, lane*4..+3]
    s_add_u32       s29, s42, s38           ; qh = q_base + q_local
    s_mul_i32       s29, s29, s39           ; qh * S_splits
    s_add_u32       s29, s29, s17           ; slot = qh * S_splits + split
    s_lshl_b32      s30, s29, 9             ; slot * 512 B
    s_add_u32       s20, s8, s30
    s_addc_u32      s21, s9, 0
    global_store_dwordx4 v1, v[4:7], s[20:21]

    ; Lane 0 stores (m_split, l_split) at partial_ml[slot * 8 B]
    v_cmp_eq_u32    vcc_lo, 0, v3
    s_and_saveexec_b32 s30, vcc_lo
    s_lshl_b32      s29, s29, 3             ; slot * 8 B
    s_add_u32       s20, s10, s29
    s_addc_u32      s21, s11, 0
    v_mov_b32       v40, 0
    v_mov_b32       v41, s31                ; m_split
    v_mov_b32       v42, v39                ; l_split
    global_store_dwordx2 v40, v[41:42], s[20:21]
    s_or_b32        exec_lo, exec_lo, s30

.L3qsk_next_q:
    s_barrier
    s_add_u32       s38, s38, 1
    s_cmp_lt_u32    s38, 3
    s_cbranch_scc1  .L3qsk_q_loop

    s_endpgm


; ============================================================================
; 6. flash_attn_merge_splitk — Final merge of S_splits partials + sigmoid gate
;    grid = (24, 1, 1), block = (32, 1, 1), vgprs = 32, sgprs = 32, lds = 0 B.
;
; User SGPR ABI (9):
;   s[0:1] = partial_out_ptr (FP32[24, S_splits, 128])
;   s[2:3] = partial_ml_ptr  (FP32[24, S_splits, 2])
;   s[4:5] = gate_ptr        (FP32[24, 128])
;   s[6:7] = out_ptr         (FP32[24, 128])
;   s8     = S_splits
; System SGPR: s9 = tgid_x (q_head 0..23)
; ============================================================================
.globl flash_attn_merge_splitk
.p2align 8
.type flash_attn_merge_splitk,@function

flash_attn_merge_splitk:
    ; Base slot for q_head = s9: base_slot = q_head * S_splits
    s_mul_i32       s10, s9, s8
    s_lshl_b32      s11, s10, 9             ; partial_out offset (512 B/slot)
    s_add_u32       s0, s0, s11
    s_addc_u32      s1, s1, 0
    s_lshl_b32      s11, s10, 3             ; partial_ml offset (8 B/slot)
    s_add_u32       s2, s2, s11
    s_addc_u32      s3, s3, 0

    ; Pass 1: find m_global across S_splits
    v_mov_b32       v14, 0xF1000000
    s_mov_b32       s12, 0
.Lmgsk_m_loop:
    s_lshl_b32      s13, s12, 3
    s_load_dword    s14, s[2:3], s13
    s_waitcnt       lgkmcnt(0)
    v_max_f32       v14, s14, v14
    s_add_u32       s12, s12, 1
    s_cmp_lt_u32    s12, s8
    s_cbranch_scc1  .Lmgsk_m_loop
    v_readfirstlane_b32 s15, v14            ; m_global

    ; Pass 2: merge l_global (v15) and out (v[16:19])
    v_lshlrev_b32   v1, 4, v0               ; lane * 16 B
    v_mov_b32       v15, 0
    v_mov_b32       v16, 0
    v_mov_b32       v17, 0
    v_mov_b32       v18, 0
    v_mov_b32       v19, 0
    s_mov_b32       s16, 0x3FB8AA3B         ; log2(e)
    s_mov_b32       s12, 0

.Lmgsk_acc_loop:
    s_lshl_b32      s13, s12, 3
    s_load_dwordx2  s[18:19], s[2:3], s13   ; (m_s, l_s)
    s_lshl_b32      s14, s12, 9             ; split * 512 B
    v_add_nc_u32    v2, s14, v1
    global_load_dwordx4 v[4:7], v2, s[0:1]
    s_waitcnt       vmcnt(0) lgkmcnt(0)

    v_mov_b32       v8, s18
    v_sub_f32       v8, v8, s15             ; m_s - m_global
    v_mul_f32       v8, s16, v8
    v_exp_f32       v8, v8                  ; alpha_s

    v_fma_f32       v15, s19, v8, v15
    v_fma_f32       v16, v4,  v8, v16
    v_fma_f32       v17, v5,  v8, v17
    v_fma_f32       v18, v6,  v8, v18
    v_fma_f32       v19, v7,  v8, v19

    s_add_u32       s12, s12, 1
    s_cmp_lt_u32    s12, s8
    s_cbranch_scc1  .Lmgsk_acc_loop

    v_rcp_f32       v15, v15
    v_mul_f32       v16, v16, v15
    v_mul_f32       v17, v17, v15
    v_mul_f32       v18, v18, v15
    v_mul_f32       v19, v19, v15

    ; Apply sigmoid(gate[q_head, lane*4..+3]) and store out
    s_lshl_b32      s11, s9, 9              ; q_head * 512 B
    s_add_u32       s4, s4, s11
    s_addc_u32      s5, s5, 0
    global_load_dwordx4 v[4:7], v1, s[4:5]
    s_waitcnt       vmcnt(0)

    s_mov_b32       s17, 0xBFB8AA3B         ; -log2(e)
    v_mul_f32       v4, s17, v4
    v_exp_f32       v4, v4
    v_add_f32       v4, 1.0, v4
    v_rcp_f32       v4, v4
    v_mul_f32       v16, v16, v4

    v_mul_f32       v5, s17, v5
    v_exp_f32       v5, v5
    v_add_f32       v5, 1.0, v5
    v_rcp_f32       v5, v5
    v_mul_f32       v17, v17, v5

    v_mul_f32       v6, s17, v6
    v_exp_f32       v6, v6
    v_add_f32       v6, 1.0, v6
    v_rcp_f32       v6, v6
    v_mul_f32       v18, v18, v6

    v_mul_f32       v7, s17, v7
    v_exp_f32       v7, v7
    v_add_f32       v7, 1.0, v7
    v_rcp_f32       v7, v7
    v_mul_f32       v19, v19, v7

    s_add_u32       s6, s6, s11
    s_addc_u32      s7, s7, 0
    global_store_dwordx4 v1, v[16:19], s[6:7]
    s_endpgm
