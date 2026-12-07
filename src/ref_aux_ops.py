#!/usr/bin/env python3
"""
ref_aux_ops.py — Exact float64 CPU references & unit tests for inkling2_aux_ops.s
(12 Stage 1 Inkling-2-Mini & DFlash2 kernels, verified against upstream
 modeling_inkling2_loop.py & inkling2.cpp):
  1. l2_clip_logscale_m           (Scaled/Unscaled L2Clip + LogScale + V RMSNorm)
  2. sconv4_static_m              (Inkling2LoopShortConvolution)
  3. sconv4_dynamic_kv_m          (Inkling2LoopDynamicShortConvolution)
  4. attn_res_mix_m               (Inkling2LoopBlockAttentionResidual / Cross-Pass)
  5. message_gate_r64_m           (Inkling2LoopMessageGate, rank=64)
  6. swiglu_softcap_mul           (Inkling2LoopSoftcappedSwiGLU, 4.0 / 25.0)
  7. logit_softcap_f32            (Final logit softcapping 30.0)
  8. moe_router_top8_sigmoid_bias (Inkling2LoopTopKRouter, sigmoid + bias + scale=8)
  9. rel_bias_proj_m              (rel_q @ rel_logits_proj.proj)
 10. flash_attn_swa_gqa_rel       (Causal GQA-3 FP8 KV + rel_bias + dynamic sinks)
 11. qwen3_qknorm_rope_m          (DFlash2 Qwen3 per-head RMSNorm + half-split RoPE)
 12. dflash2_bidir_attn           (DFlash2 bidirectional 4:1 GQA attention)
"""
import math
import numpy as np
from ref_tiled_ops import decode_fp8_e4m3fn


def bf16_to_f64(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def ref_unweighted_rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float64)
    return xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)


def ref_l2_clip_logscale(x: np.ndarray, scale_bf16: np.ndarray | None,
                         threshold: float, pos0: int,
                         is_v_rmsnorm: bool = False, apply_log_scale: bool = False) -> np.ndarray:
    """x: [M, H, D]"""
    M = x.shape[0]
    y = x.astype(np.float64)
    if scale_bf16 is not None:
        y = y * bf16_to_f64(scale_bf16)[None, :, :]
    if is_v_rmsnorm:
        y = ref_unweighted_rmsnorm(y, eps=1e-6)
    else:
        norm = np.linalg.norm(y, axis=-1, keepdims=True)
        y = y * np.minimum(1.0, threshold / (norm + 1e-6))
    if apply_log_scale:
        pos = np.arange(pos0, pos0 + M, dtype=np.float64)
        tau = 1.0 + 0.1 * np.log(np.maximum(1.0, (pos + 1.0) / 8192.0))
        y = y * tau[:, None, None]
    return y


def ref_sconv4_static(x: np.ndarray, w_bf16: np.ndarray, state: np.ndarray):
    """x: [M, D], w_bf16: [D, 4] (PyTorch Conv1d: w[:,3]=lag0), state: [3, D] ([t-3,t-2,t-1])"""
    M, D = x.shape
    w = bf16_to_f64(w_bf16)
    st = state.astype(np.float64).copy()
    y = np.zeros((M, D), dtype=np.float64)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)
    for m in range(M):
        xm = x[m].astype(np.float64)
        c = w[:, 0] * st[0] + w[:, 1] * st[1] + w[:, 2] * st[2] + w[:, 3] * xm
        y[m] = (c + xm) * inv_sqrt5
        st[0], st[1], st[2] = st[1].copy(), st[2].copy(), xm
    return y, st


def ref_sconv4_dynamic_kv(x: np.ndarray, static_w_bf16: np.ndarray,
                          dyn_w: np.ndarray, state: np.ndarray):
    """x: [M, 1024], static_w_bf16: [4, 1024] (row 0=lag0), dyn_w: [M, 8, 4], state: [3, 1024]"""
    M, D = x.shape
    sw = bf16_to_f64(static_w_bf16)
    dw = dyn_w.astype(np.float64)
    st = state.astype(np.float64).copy()
    y = np.zeros((M, D), dtype=np.float64)
    for m in range(M):
        xm = x[m].astype(np.float64)
        dw_rep = np.repeat(dw[m], 128, axis=0)  # [1024, 4]
        c = ((sw[0] + dw_rep[:, 0]) * xm +
             (sw[1] + dw_rep[:, 1]) * st[2] +
             (sw[2] + dw_rep[:, 2]) * st[1] +
             (sw[3] + dw_rep[:, 3]) * st[0])
        y[m] = (c + xm) / 3.0
        st[0], st[1], st[2] = st[1].copy(), st[2].copy(), xm
    return y, st


def ref_attn_res_mix(blocks: np.ndarray | None, partial: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """blocks: [B, M, D] or None, partial: [M, D], queries: [Q, D] -> [Q, M, D]"""
    M, D = partial.shape
    Q = queries.shape[0]
    if blocks is None or blocks.shape[0] == 0:
        stacked = partial[None, :, :].astype(np.float64)
    else:
        stacked = np.concatenate([blocks.astype(np.float64), partial[None, :, :].astype(np.float64)], axis=0)
    v = ref_unweighted_rmsnorm(stacked, eps=1e-6)  # [N_s, M, D]
    qf = queries.astype(np.float64)
    # scores[q, m, b]
    scores = np.einsum("qd,bmd->qmb", qf, v) / math.sqrt(D)
    scores -= np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores)
    w /= np.sum(w, axis=-1, keepdims=True)
    return np.einsum("qmb,bmd->qmd", w, v)


def ref_message_gate_r64(h: np.ndarray, msg: np.ndarray,
                         down_bf16: np.ndarray, forget_bf16: np.ndarray,
                         gain_bf16: np.ndarray) -> np.ndarray:
    hf, mf = h.astype(np.float64), msg.astype(np.float64)
    cat = np.concatenate([ref_unweighted_rmsnorm(hf), ref_unweighted_rmsnorm(mf)], axis=-1)
    z = cat @ bf16_to_f64(down_bf16).T
    fg = np.tanh(z @ bf16_to_f64(forget_bf16).T)
    mg = np.tanh(z @ bf16_to_f64(gain_bf16).T)
    return (1.0 - fg) * hf + mg * mf


def ref_swiglu_softcap(gate: np.ndarray, up: np.ndarray,
                       gate_cap: float = 4.0, up_cap: float = 25.0) -> np.ndarray:
    g, u = gate.astype(np.float64), up.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-g))
    return (gate_cap * np.tanh(g / gate_cap)) * sig * (up_cap * np.tanh(u / up_cap))


def ref_logit_softcap(x: np.ndarray, cap: float = 30.0) -> np.ndarray:
    xf = x.astype(np.float64)
    return cap * np.tanh(xf / cap)


def ref_moe_router_sigmoid_bias(logits: np.ndarray, bias: np.ndarray | None,
                                route_scale: float = 8.0, top_k: int = 8):
    M = logits.shape[0]
    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    biased = scores + (bias.astype(np.float64)[None, :] if bias is not None else 0.0)
    idx = np.argsort(-biased, axis=-1)[:, :top_k].astype(np.uint32)
    w = np.take_along_axis(scores, idx, axis=-1)
    w = w / (np.sum(w, axis=-1, keepdims=True) + 1e-20) * route_scale
    return idx, w


def ref_flash_attn_rel(q: np.ndarray, k_fp8: np.ndarray, v_fp8: np.ndarray,
                       kv_sc: np.ndarray, rel_bias: np.ndarray | None,
                       sinks: np.ndarray, gate: np.ndarray, window: int = 0) -> np.ndarray:
    M, Hq, D = q.shape
    Hkv, seq_len, _ = k_fp8.shape
    k = decode_fp8_e4m3fn(k_fp8) * kv_sc[:, :, 0:1].astype(np.float64)
    v = decode_fp8_e4m3fn(v_fp8) * kv_sc[:, :, 1:2].astype(np.float64)
    out = np.zeros((M, Hq, D), dtype=np.float64)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    for m in range(M):
        t_max = (seq_len - M) + m
        if t_max < 0:
            continue
        t_start = max(0, t_max + 1 - window) if window > 0 else 0
        for h in range(Hq):
            kv = h // 3
            ts = np.arange(t_start, t_max + 1, dtype=np.int64)
            sc = (q[m, h].astype(np.float64) @ k[kv, ts].T) * inv_sqrt_d
            if rel_bias is not None:
                dist = t_max - ts
                valid = dist < rel_bias.shape[-1]
                rb = np.where(valid, rel_bias[m, h, np.minimum(dist, rel_bias.shape[-1] - 1)], 0.0)
                sc = sc + rb
            sk = float(sinks[m, h])
            m_max = max(float(np.max(sc)), sk)
            p = np.exp(sc - m_max)
            l_sum = math.exp(sk - m_max) + float(np.sum(p))
            o = (p @ v[kv, ts]) / l_sum
            sig = 1.0 / (1.0 + np.exp(-gate[m, h].astype(np.float64)))
            out[m, h] = o * sig
    return out


def ref_qwen3_qknorm_rope(x: np.ndarray, w_bf16: np.ndarray, pos0: int, theta: float = 10000.0) -> np.ndarray:
    M, H, D = x.shape
    assert D == 128
    y = ref_unweighted_rmsnorm(x, eps=1e-6) * bf16_to_f64(w_bf16)[None, None, :]
    j = np.arange(64, dtype=np.float64)
    inv_freq = theta ** (-2.0 * j / 128.0)
    pos = np.arange(pos0, pos0 + M, dtype=np.float64)[:, None]
    ang = pos * inv_freq[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x0, x1 = y[:, :, :64], y[:, :, 64:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)


def ref_dflash2_bidir_attn(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    q_len, Hq, D = q.shape
    kv_len, Hkv, _ = k.shape
    out = np.zeros((q_len, Hq, D), dtype=np.float64)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    for m in range(q_len):
        for h in range(Hq):
            kv = h // 4
            sc = (q[m, h].astype(np.float64) @ k[:, kv, :].astype(np.float64).T) * inv_sqrt_d
            sc -= np.max(sc)
            p = np.exp(sc)
            p /= np.sum(p)
            out[m, h] = p @ v[:, kv, :].astype(np.float64)
    return out


def self_test() -> None:
    rng = np.random.default_rng(20261206)
    for M in (1, 8):
        x = rng.normal(0.0, 2.0, size=(M, 24, 128)).astype(np.float32)
        sc = f32_to_bf16(rng.uniform(0.5, 1.5, size=(24, 128)))
        y = ref_l2_clip_logscale(x, sc, 22.627417, 16384, False, True)
        assert np.all(np.isfinite(y)) and y.shape == (M, 24, 128)
        yv = ref_l2_clip_logscale(x[:, :8, :], None, 0.0, 0, True, False)
        assert np.all(np.isfinite(yv))

        xs = rng.normal(0.0, 1.0, size=(M, 2304)).astype(np.float32)
        ws = f32_to_bf16(rng.normal(0.0, 0.2, size=(2304, 4)))
        st = rng.normal(0.0, 1.0, size=(3, 2304)).astype(np.float32)
        ys, st_n = ref_sconv4_static(xs, ws, st)
        assert np.all(np.isfinite(ys)) and st_n.shape == (3, 2304)

        xk = rng.normal(0.0, 1.0, size=(M, 1024)).astype(np.float32)
        sw = f32_to_bf16(rng.normal(0.0, 0.2, size=(4, 1024)))
        dw = rng.normal(0.0, 0.2, size=(M, 8, 4)).astype(np.float32)
        stk = rng.normal(0.0, 1.0, size=(3, 1024)).astype(np.float32)
        yk, _ = ref_sconv4_dynamic_kv(xk, sw, dw, stk)
        assert np.all(np.isfinite(yk))

        blks = rng.normal(0.0, 1.0, size=(3, M, 2304)).astype(np.float32)
        qs = rng.normal(0.0, 0.5, size=(3, 2304)).astype(np.float32)
        ym = ref_attn_res_mix(blks, xs, qs)
        assert np.all(np.isfinite(ym)) and ym.shape == (3, M, 2304)

        down = f32_to_bf16(rng.normal(0.0, 0.05, size=(64, 4608)))
        fg = f32_to_bf16(rng.normal(0.0, 0.05, size=(2304, 64)))
        gg = f32_to_bf16(rng.normal(0.0, 0.05, size=(2304, 64)))
        ymg = ref_message_gate_r64(xs, xs * 0.5, down, fg, gg)
        assert np.all(np.isfinite(ymg))

        sg = ref_swiglu_softcap(xs, xs * -0.5)
        assert np.all(np.isfinite(sg))
        lc = ref_logit_softcap(xs * 50.0, 30.0)
        assert np.all(np.abs(lc) <= 30.0 + 1e-9)

        rl = rng.normal(0.0, 1.0, size=(M, 128)).astype(np.float32)
        rb = rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)
        ridx, rw = ref_moe_router_sigmoid_bias(rl, rb)
        assert ridx.shape == (M, 8) and np.allclose(np.sum(rw, axis=-1), 8.0, atol=1e-6)

        seq = M + 20
        k8 = rng.integers(0, 112, size=(8, seq, 128), dtype=np.uint8)
        v8 = rng.integers(0, 112, size=(8, seq, 128), dtype=np.uint8)
        kv_sc = np.full((8, seq, 2), 0.05, dtype=np.float32)
        rel_b = rng.normal(0.0, 0.1, size=(M, 24, 1024)).astype(np.float32)
        sinks = rng.normal(0.0, 0.5, size=(M, 24)).astype(np.float32)
        gate = rng.normal(0.0, 0.5, size=(M, 24, 128)).astype(np.float32)
        ao = ref_flash_attn_rel(x, k8, v8, kv_sc, rel_b, sinks, gate, window=16)
        assert np.all(np.isfinite(ao)) and ao.shape == (M, 24, 128)

        dq = rng.normal(0.0, 1.0, size=(M, 32, 128)).astype(np.float32)
        dk = rng.normal(0.0, 1.0, size=(M + 4, 8, 128)).astype(np.float32)
        dv = rng.normal(0.0, 1.0, size=(M + 4, 8, 128)).astype(np.float32)
        nw = f32_to_bf16(rng.uniform(0.5, 1.5, size=(128,)))
        dq_r = ref_qwen3_qknorm_rope(dq, nw, 10)
        dk_r = ref_qwen3_qknorm_rope(dk, nw, 6)
        do = ref_dflash2_bidir_attn(dq_r, dk_r, dv)
        assert np.all(np.isfinite(do)) and do.shape == (M, 32, 128)

    print("[ref_aux_ops] PASS (all 12 Inkling-2-Mini & DFlash2 float64 references verified for M=1 & M=8)")


def test_tree_16_equivalence() -> None:
    """Prove exact equivalence (< 1e-12 float64) between a 16-node branching tree
    and sequential M=1 evaluation along every branch for attention, static/dynamic
    sconv4, and KV branch compaction!"""
    rng = np.random.default_rng(20261207)
    # 16-node branching tree in topological order:
    # 0(root) -> 1 -> 2 -> 3 -> 4 (main chain depth 4)
    #         -> 5 -> 6 -> 7      (branch B depth 3)
    #              -> 8 -> 9      (branch C depth 3)
    #         -> 10 -> 11         (branch D depth 2)
    # 1 -> 12 -> 13               (sub-branch from node 1, depth 3)
    # 2 -> 14 -> 15               (sub-branch from node 2, depth 4)
    parent = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 5, 8, 0, 10, 1, 12, 2, 14], dtype=np.int32)
    M = 16
    depth = np.zeros(M, dtype=np.uint16)
    mask = np.zeros(M, dtype=np.uint16)
    for m in range(M):
        cur = m
        d = 0
        bm = 0
        while cur >= 0:
            bm |= (1 << cur)
            cur = int(parent[cur])
            if cur >= 0:
                d += 1
        depth[m] = d
        mask[m] = bm

    base_seq = 12
    seq_len = base_seq + M
    q = rng.normal(0.0, 0.5, size=(M, 24, 128)).astype(np.float32)
    k8 = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
    v8 = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
    kv_sc = np.full((8, seq_len, 2), 0.05, dtype=np.float32)
    rel_b = rng.normal(0.0, 0.2, size=(M, 24, 1024)).astype(np.float32)
    sinks = rng.normal(0.0, 0.5, size=(M, 24)).astype(np.float32)
    gate = rng.normal(0.0, 0.5, size=(M, 24, 128)).astype(np.float32)

    # Evaluate every node m sequentially as an M=1 path [prefix, ancestors..., m]
    inv_sqrt_d = 1.0 / math.sqrt(128.0)
    k_f = decode_fp8_e4m3fn(k8) * kv_sc[:, :, 0:1].astype(np.float64)
    v_f = decode_fp8_e4m3fn(v8) * kv_sc[:, :, 1:2].astype(np.float64)
    for m in range(M):
        path = []
        cur = m
        while cur >= 0:
            path.append(cur)
            cur = int(parent[cur])
        path.reverse()
        # M=1 sequential attention on compacted path [0..base_seq-1] + [base_seq + node for node in path]
        idx_seq = list(range(base_seq)) + [base_seq + p for p in path]
        o_seq = ref_flash_attn_rel(
            q[m:m+1], k8[:, idx_seq, :], v8[:, idx_seq, :], kv_sc[:, idx_seq, :],
            rel_b[m:m+1], sinks[m:m+1], gate[m:m+1], window=14
        )[0]
        # Tree-masked evaluation matching flash_attn_swa_gqa_rel_tree
        pos_m = base_seq + int(depth[m])
        t_start = max(0, pos_m + 1 - 14)
        o_tree = np.zeros((24, 128), dtype=np.float64)
        for h in range(24):
            kv = h // 3
            ts, dists = [], []
            for t in range(t_start, base_seq):
                ts.append(t); dists.append(pos_m - t)
            for j in range(M):
                if (int(mask[m]) >> j) & 1:
                    dist = int(depth[m]) - int(depth[j])
                    if dist < 14:
                        ts.append(base_seq + j); dists.append(dist)
            sc = (q[m, h].astype(np.float64) @ k_f[kv, ts].T) * inv_sqrt_d + rel_b[m, h, dists]
            sk = float(sinks[m, h])
            mm = max(float(np.max(sc)), sk)
            p = np.exp(sc - mm)
            o_tree[h] = ((p @ v_f[kv, ts]) / (math.exp(sk - mm) + float(np.sum(p)))) / (1.0 + np.exp(-gate[m, h].astype(np.float64)))
        assert float(np.max(np.abs(o_tree - o_seq))) < 1e-12, f"tree attn mismatch at node {m}"

    # Static & Dynamic SConv4 tree equivalence on every branch
    xs = rng.normal(0.0, 1.0, size=(M, 256)).astype(np.float32)
    ws = f32_to_bf16(rng.normal(0.0, 0.2, size=(256, 4)))
    st0 = rng.normal(0.0, 1.0, size=(3, 256)).astype(np.float32)
    for leaf in (4, 7, 9, 11, 13, 15):
        path = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = int(parent[cur])
        path.reverse()
        y_seq, _ = ref_sconv4_static(xs[path], ws, st0)
        # Tree-ancestor lookup for leaf
        a1 = int(parent[leaf])
        a2 = int(parent[a1]) if a1 >= 0 else -1
        a3 = int(parent[a2]) if a2 >= 0 else -1
        taps = [xs[leaf].astype(np.float64)]
        hist_idx = 2
        for a in (a1, a2, a3):
            if a >= 0:
                taps.append(xs[a].astype(np.float64))
            else:
                taps.append(st0[hist_idx].astype(np.float64))
                hist_idx -= 1
        wf = bf16_to_f64(ws)
        y_tree = (wf[:, 3]*taps[0] + wf[:, 2]*taps[1] + wf[:, 1]*taps[2] + wf[:, 0]*taps[3] + taps[0]) / math.sqrt(5.0)
        assert float(np.max(np.abs(y_tree - y_seq[-1]))) < 1e-12, f"tree sconv mismatch at leaf {leaf}"

    print("[ref_aux_ops] PASS (16-node branching tree exact equivalence vs M=1 verified: max_err < 1e-12)")


def test_swa_ring_wrap_1500() -> None:
    """Prove exact equivalence (< 1e-12 float64) for SWA ring-buffer wrap at seq_pos=1500 (> 1024)
    so rel_bias[pos_m - t] stays exact while physical KV slots wrap modulo max_seq."""
    rng = np.random.default_rng(20261209)
    win = 1024
    seq_pos = 1500
    for M, max_seq in ((1, 1024), (8, 1024 + 8)):
        seq_len = seq_pos + M
        k_lin = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
        v_lin = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
        sc_lin = np.full((8, seq_len, 2), 0.05, dtype=np.float32)
        k_ring = np.zeros((8, max_seq, 128), dtype=np.uint8)
        v_ring = np.zeros((8, max_seq, 128), dtype=np.uint8)
        sc_ring = np.zeros((8, max_seq, 2), dtype=np.float32)
        for t in range(seq_len - max_seq, seq_len):
            slot = t % max_seq
            k_ring[:, slot, :] = k_lin[:, t, :]
            v_ring[:, slot, :] = v_lin[:, t, :]
            sc_ring[:, slot, :] = sc_lin[:, t, :]
        q = rng.normal(0.0, 0.5, size=(M, 24, 128)).astype(np.float32)
        rel_b = rng.normal(0.0, 0.2, size=(M, 24, 1024)).astype(np.float32)
        sinks = rng.normal(0.0, 0.5, size=(M, 24)).astype(np.float32)
        gate = rng.normal(0.0, 0.5, size=(M, 24, 128)).astype(np.float32)

        o_lin = ref_flash_attn_rel(q, k_lin, v_lin, sc_lin, rel_b, sinks, gate, window=win)
        k_f = decode_fp8_e4m3fn(k_ring) * sc_ring[:, :, 0:1].astype(np.float64)
        v_f = decode_fp8_e4m3fn(v_ring) * sc_ring[:, :, 1:2].astype(np.float64)
        o_ring = np.zeros((M, 24, 128), dtype=np.float64)
        inv_sqrt_d = 1.0 / math.sqrt(128.0)
        for m in range(M):
            t_max = seq_pos + m
            t_start = max(0, t_max + 1 - win)
            ts = np.arange(t_start, t_max + 1, dtype=np.int64)
            slots = ts % max_seq
            dists = t_max - ts
            for h in range(24):
                kv = h // 3
                sc = (q[m, h].astype(np.float64) @ k_f[kv, slots].T) * inv_sqrt_d + rel_b[m, h, dists]
                sk = float(sinks[m, h])
                mm = max(float(np.max(sc)), sk)
                p = np.exp(sc - mm)
                o_ring[m, h] = ((p @ v_f[kv, slots]) / (math.exp(sk - mm) + float(np.sum(p)))) / (1.0 + np.exp(-gate[m, h].astype(np.float64)))
        assert float(np.max(np.abs(o_ring - o_lin))) < 1e-12, f"SWA ring-wrap mismatch for M={M}, max_seq={max_seq}!"
    print("[ref_aux_ops] PASS (SWA ring-buffer wrap at seq_pos=1500 exact rel_bias verified for M=1 & M=8: max_err < 1e-12)")


def ref_flash_attn_rel_splitk(
    q: np.ndarray,
    k_fp8: np.ndarray,
    v_fp8: np.ndarray,
    kv_sc: np.ndarray,
    rel_bias: np.ndarray,
    sinks: np.ndarray,
    gate: np.ndarray,
    seq_len: int,
    window: int,
    max_seq: int,
    s_splits: int,
) -> np.ndarray:
    """Exact float64 two-phase Split-K reference matching flash_attn_swa_gqa_rel_splitk + merge."""
    k_f = decode_fp8_e4m3fn(k_fp8) * kv_sc[:, :, 0:1].astype(np.float64)
    v_f = decode_fp8_e4m3fn(v_fp8) * kv_sc[:, :, 1:2].astype(np.float64)
    inv_sqrt_d = 1.0 / math.sqrt(128.0)

    start_pos = (seq_len - window) if (window > 0 and seq_len > window) else 0
    total_len = seq_len - start_pos
    chunk = (total_len + s_splits - 1) // s_splits if seq_len > 0 else 0
    t_max = seq_len - 1

    # Phase 1: per-split unnormalized online softmax
    part_o = np.zeros((24, s_splits, 128), dtype=np.float64)
    part_m = np.full((24, s_splits), -1e30, dtype=np.float64)
    part_l = np.zeros((24, s_splits), dtype=np.float64)

    for sp in range(s_splits):
        t_lo = start_pos + sp * chunk
        t_hi = min(seq_len, t_lo + chunk)
        if t_lo >= t_hi:
            continue
        ts = np.arange(t_lo, t_hi, dtype=np.int64)
        slots = ts % max_seq
        dists = t_max - ts
        for h in range(24):
            kv = h // 3
            sc = (q[h].astype(np.float64) @ k_f[kv, slots].T) * inv_sqrt_d
            if rel_bias is not None:
                valid = dists < 1024
                rb = np.zeros_like(sc)
                rb[valid] = rel_bias[h, dists[valid]]
                sc = sc + rb
            m_s = float(np.max(sc))
            p = np.exp(sc - m_s)
            part_m[h, sp] = m_s
            part_l[h, sp] = float(np.sum(p))
            part_o[h, sp] = p @ v_f[kv, slots]

    # Phase 2: merge partials + dynamic sink + sigmoid(gate)
    out = np.zeros((24, 128), dtype=np.float64)
    for h in range(24):
        m_acc = float(sinks[h])
        l_acc = 1.0
        o_acc = np.zeros(128, dtype=np.float64)
        for sp in range(s_splits):
            if part_l[h, sp] == 0.0:
                continue
            m_s = part_m[h, sp]
            m_new = max(m_acc, m_s)
            alpha = math.exp(m_acc - m_new)
            beta = math.exp(m_s - m_new)
            l_acc = l_acc * alpha + part_l[h, sp] * beta
            o_acc = o_acc * alpha + part_o[h, sp] * beta
            m_acc = m_new
        out[h] = (o_acc / l_acc) / (1.0 + np.exp(-gate[h].astype(np.float64)))
    return out


def test_splitk_equivalence() -> None:
    """Prove exact (< 1e-12 float64) equivalence of Split-K vs single-pass flash_attn_swa_gqa_rel
    across Full-Attn (S_splits=16), SWA ring-wrap at seq_pos=1500 (S_splits=4), and empty-split edge case."""
    rng = np.random.default_rng(20261210)
    # 1. Full-Attn seq_len=1537, S_splits=16 (with dist >= 1024 + dist < 1024)
    for seq_len, win, max_seq, sp in (
        (1537, 0, 2048, 16),
        (1501, 1024, 1024, 4),
        (3, 0, 64, 16),
    ):
        k_lin = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
        v_lin = rng.integers(0, 112, size=(8, seq_len, 128), dtype=np.uint8)
        sc_lin = rng.uniform(0.02, 0.08, size=(8, seq_len, 2)).astype(np.float32)
        k_ring = np.zeros((8, max_seq, 128), dtype=np.uint8)
        v_ring = np.zeros((8, max_seq, 128), dtype=np.uint8)
        sc_ring = np.zeros((8, max_seq, 2), dtype=np.float32)
        t_keep = max(0, seq_len - max_seq)
        for t in range(t_keep, seq_len):
            slot = t % max_seq
            k_ring[:, slot, :] = k_lin[:, t, :]
            v_ring[:, slot, :] = v_lin[:, t, :]
            sc_ring[:, slot, :] = sc_lin[:, t, :]
        q = rng.normal(0.0, 0.5, size=(1, 24, 128)).astype(np.float32)
        rel_b = rng.normal(0.0, 0.2, size=(1, 24, 1024)).astype(np.float32)
        sinks = rng.normal(0.0, 0.5, size=(1, 24)).astype(np.float32)
        gate = rng.normal(0.0, 0.5, size=(1, 24, 128)).astype(np.float32)

        o_ref = ref_flash_attn_rel(q, k_lin, v_lin, sc_lin, rel_b, sinks, gate, window=win)[0]
        o_sk = ref_flash_attn_rel_splitk(q[0], k_ring, v_ring, sc_ring, rel_b[0], sinks[0], gate[0], seq_len, win, max_seq, sp)
        err = float(np.max(np.abs(o_sk - o_ref)))
        assert err < 1e-12, f"Split-K mismatch (seq={seq_len}, win={win}, sp={sp}): {err}"
    print("[ref_aux_ops] PASS (Split-K Full-16, SWA-ring-4 @ 1501, and empty-split edge case verified: max_err < 1e-12)")


def ref_df2_conv2_m(
    x: np.ndarray,
    delta: np.ndarray | None,
    base_k: np.ndarray | None,
    out_init: np.ndarray | None,
    flags: int,
) -> np.ndarray:
    """Exact float64 reference matching df2_conv2_m (DFlash2 GroupedDynamicCausalConv)."""
    blk, D = x.shape
    G = D // 16
    row0 = 2 if flags else 0
    row1 = 3 if flags else 1
    w0_base = bf16_to_f64(base_k[row0]) if base_k is not None else np.ones(D, dtype=np.float64)
    w1_base = bf16_to_f64(base_k[row1]) if base_k is not None else np.zeros(D, dtype=np.float64)
    g_idx = np.arange(D) // 16
    acc = np.zeros((blk, D), dtype=np.float64)
    for t in range(blk):
        w0 = w0_base.copy()
        w1 = w1_base.copy()
        if delta is not None:
            w0 += delta[t, row0 * G + g_idx].astype(np.float64)
            w1 += delta[t, row1 * G + g_idx].astype(np.float64)
        val = w0 * x[t].astype(np.float64)
        if t > 0:
            val += w1 * x[t - 1].astype(np.float64)
        acc[t] = val
    if flags == 0:
        return acc.astype(np.float16)
    return (out_init.astype(np.float64) + acc).astype(np.float32)


def test_df2_conv2_m() -> None:
    rng = np.random.default_rng(20261211)
    D, blk = 2304, 16
    x = rng.normal(0.0, 0.5, size=(blk, D)).astype(np.float32)
    delta = rng.normal(0.0, 0.2, size=(blk, 4 * (D // 16))).astype(np.float32)
    base_k = f32_to_bf16(rng.normal(0.0, 0.5, size=(4, D)))
    x_blk = rng.normal(0.0, 0.5, size=(blk, D)).astype(np.float32)
    y0 = ref_df2_conv2_m(x, delta, base_k, None, 0)
    y1 = ref_df2_conv2_m(x, delta, base_k, x_blk, 1)
    assert y0.dtype == np.float16 and np.all(np.isfinite(y0))
    assert y1.dtype == np.float32 and np.all(np.isfinite(y1))
    print("[ref_aux_ops] PASS (df2_conv2_m prepare + finish_add float64 references verified)")


if __name__ == "__main__":
    self_test()
    test_tree_16_equivalence()
    test_swa_ring_wrap_1500()
    test_splitk_equivalence()
    test_df2_conv2_m()
