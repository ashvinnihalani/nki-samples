"""Simulator parity tests: each NKI kernel vs a NumPy reference.

Run with:  pytest contributed/glm5_moe_nki/tests/test_kernels.py
(no Neuron hardware needed — uses nki.simulate)
"""

import numpy as np
import nki
import pytest

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from glm5_moe_nki.kernels import (add_kernel, gated_mlp_kernel, linear_kernel,
                                  mla_attention_kernel, moe_router_kernel,
                                  rmsnorm_kernel, rope_halfsplit_kernel)

RNG = np.random.default_rng(0)


def randn(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def test_linear_odd_shapes():
    # deliberately non-multiples of 128/512 to exercise edge tiles
    x, w = randn(200, 320), randn(320, 700)
    got = nki.simulate(linear_kernel)(x, w)
    np.testing.assert_allclose(got, x @ w, rtol=2e-4, atol=2e-4)


def test_rmsnorm():
    x, w = randn(150, 96), randn(1, 96)
    got = nki.simulate(rmsnorm_kernel)(x, w, eps=1e-6)
    ref = x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * w
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_add():
    a, b = randn(130, 40), randn(130, 40)
    np.testing.assert_allclose(nki.simulate(add_kernel)(a, b), a + b, rtol=1e-6)


def test_gated_mlp():
    x, wg, wu, wd = randn(70, 64), randn(64, 160), randn(64, 160), randn(160, 64)
    got = nki.simulate(gated_mlp_kernel)(x, wg, wu, wd)
    ref = (silu(x @ wg) * (x @ wu)) @ wd
    np.testing.assert_allclose(got, ref, rtol=3e-4, atol=3e-4)


def test_rope_halfsplit_multihead():
    T, H, R = 40, 3, 16
    x = randn(T, H * R)
    cos, sin = randn(T, R // 2), randn(T, R // 2)
    got = nki.simulate(rope_halfsplit_kernel)(x, cos, sin, n_heads=H)
    xh = x.reshape(T, H, R)
    x1, x2 = xh[..., :R // 2], xh[..., R // 2:]
    ref = np.concatenate([x1 * cos[:, None] - x2 * sin[:, None],
                          x2 * cos[:, None] + x1 * sin[:, None]], -1)
    np.testing.assert_allclose(got, ref.reshape(T, H * R), rtol=1e-4, atol=1e-4)


def ref_mla_attention(q, kv, scale, q_offset, v_dim, causal=True):
    H, T, Dk = q.shape
    S = kv.shape[0]
    scores = np.einsum("htd,sd->hts", q, kv) * scale
    if causal:
        t_pos = q_offset + np.arange(T)[:, None]
        mask = np.arange(S)[None, :] > t_pos
        scores = np.where(mask[None], -30000.0, scores)
    scores -= scores.max(-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hts,sd->htd", p, kv[:, :v_dim])


@pytest.mark.parametrize("H,T,S,Dk,Dv,off", [
    (2, 24, 24, 96, 64, 0),      # prefill from empty cache
    (2, 8, 40, 96, 64, 32),      # chunked prefill w/ existing cache
    (3, 1, 33, 160, 128, 32),    # decode: one query over 33 cached tokens
    (1, 130, 200, 576, 512, 70), # GLM-5-sized latent dim, multi-tile T and S
])
def test_mla_attention(H, T, S, Dk, Dv, off):
    q, kv = randn(H, T, Dk), randn(H * 0 + S, Dk)
    scale = Dk ** -0.5
    got = nki.simulate(mla_attention_kernel)(
        q, kv, scale=scale, q_offset=off, v_dim=Dv)
    ref = ref_mla_attention(q, kv, scale, off, Dv)
    np.testing.assert_allclose(got, ref, rtol=3e-4, atol=3e-4)


def test_moe_router():
    T, D, E = 33, 48, 32
    x, wg = randn(T, D), randn(D, E)
    bias = randn(1, E)
    scores, top_ids = nki.simulate(moe_router_kernel)(x, wg, bias)

    ref_scores = 1.0 / (1.0 + np.exp(-(x @ wg)))
    np.testing.assert_allclose(scores, ref_scores, rtol=2e-4, atol=2e-4)

    ref_ids = np.argsort(-(ref_scores + bias), axis=1, kind="stable")[:, :8]
    assert (top_ids == ref_ids).all()
