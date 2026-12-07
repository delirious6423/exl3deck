#!/usr/bin/env python3
"""
ref_loop_ops.py — CPU float64 reference & tests for inkling2_loop_ops.s
"""

import numpy as np


def ref_moe_router_top8(logits: np.ndarray):
    """Softmax over 128 experts -> top-8 -> normalize -> scale by 8.0."""
    z = logits.astype(np.float64)
    z = z - np.max(z)
    p = np.exp(z)
    p /= np.sum(p)
    top8_idx = np.argsort(-p)[:8]
    top8_p = p[top8_idx]
    top8_w = (top8_p / np.sum(top8_p)) * 8.0
    return top8_idx.astype(np.uint32), top8_w.astype(np.float32)


def ref_short_conv4_kv(x: np.ndarray, state: np.ndarray, w: np.ndarray, res_scale: float):
    """4-tap depthwise conv + residual + state shift."""
    conv = w[:, 0] * state[0] + w[:, 1] * state[1] + w[:, 2] * state[2] + w[:, 3] * x
    y = res_scale * conv + x
    new_state = np.stack([state[1], state[2], x], axis=0)
    return y.astype(np.float32), new_state.astype(np.float32)


def ref_cross_pass_gate(x: np.ndarray, gate: np.ndarray, msg: np.ndarray):
    return (x + np.tanh(gate) * msg).astype(np.float32)


def ref_virt_to_phys_check():
    """Verify 48 virtual layer visits map cleanly to 24 physical layers."""
    visits = []
    for vl in range(48):
        if vl < 6:
            pl, ps = vl, 0
        elif vl < 42:
            rel = vl - 6
            pl, ps = 6 + (rel % 12), rel // 12
        else:
            pl, ps = 18 + (vl - 42), 0
        visits.append((pl, ps))
    assert len(visits) == 48
    assert visits[0] == (0, 0) and visits[5] == (5, 0)
    assert visits[6] == (6, 0) and visits[17] == (17, 0)
    assert visits[18] == (6, 1) and visits[30] == (6, 2) and visits[41] == (17, 2)
    assert visits[42] == (18, 0) and visits[47] == (23, 0)


def run_tests():
    rng = np.random.default_rng(123)
    ref_virt_to_phys_check()

    # 1. Router top-8 sum == 8.0
    logits = rng.standard_normal(128).astype(np.float32)
    idx, w = ref_moe_router_top8(logits)
    assert len(idx) == 8 and abs(float(np.sum(w)) - 8.0) < 1e-5

    # 2. Short-conv 4-tap + ring shift
    D = 1024
    x = rng.standard_normal(D).astype(np.float32)
    st = rng.standard_normal((3, D)).astype(np.float32)
    cw = rng.standard_normal((D, 4)).astype(np.float32) * 0.1
    y, st2 = ref_short_conv4_kv(x, st, cw, 1.0)
    assert y.shape == (D,) and np.allclose(st2[2], x) and np.allclose(st2[0], st[1])

    # 3. Cross-pass gate
    gx = rng.standard_normal(2304).astype(np.float32)
    gg = rng.standard_normal(2304).astype(np.float32)
    gm = rng.standard_normal(2304).astype(np.float32)
    gy = ref_cross_pass_gate(gx, gg, gm)
    assert gy.shape == (2304,) and np.all(np.isfinite(gy))

    print("[ref_loop_ops] All looped-transformer primitive self-tests passed.")


if __name__ == "__main__":
    run_tests()
