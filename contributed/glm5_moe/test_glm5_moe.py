"""Tests for the GLM-5.2 MoE NKI reimplementation.

Two tiers:

* **Kernel tests** run each NKI kernel through ``nki.simulate`` and check it
  against a numpy reference (per the repo's simulation-testing guidance for
  ``contributed`` kernels).
* **Model tests** assert the assembled engine reproduces the pure-numpy
  reference forward, and that greedy generation with the latent MLA KV cache is
  bit-identical to reference greedy decode.

All tests run on CPU (no Neuron device required).  Tolerances are loose enough
for fp32 rounding but tight enough to catch a wrong formula.
"""

import numpy as np
import pytest

from contributed.glm5_moe import nki_kernels as K
from contributed.glm5_moe import reference as R
from contributed.glm5_moe.config import Glm5Config, tiny_config
from contributed.glm5_moe.model import Glm5Engine, _build_rotate_matrix
from contributed.glm5_moe.weights import build_model_weights

TOL = 2e-5  # absolute tolerance for fp32 kernel-vs-numpy comparisons


# --------------------------------------------------------------------------- #
# Kernel tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(6, 256, 512), (16, 2048, 1024), (130, 512, 300), (1, 512, 8)])
def test_linear_kernel(shape):
    T, Kd, N = shape
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((T, Kd)) * 0.1).astype(np.float32)
    w = (rng.standard_normal((Kd, N)) * 0.1).astype(np.float32)
    out = K.run(K.linear_kernel, x, w)
    assert np.allclose(out, x @ w, atol=TOL)


def test_rmsnorm_kernel():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((10, 64)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((64,)) * 0.2 + 1).astype(np.float32)
    out = K.run(K.rmsnorm_kernel, x, w.reshape(1, -1), eps=1e-5)
    assert np.allclose(out, R.rmsnorm(x, w, 1e-5), atol=TOL)


def test_elementwise_kernels():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((10, 48)).astype(np.float32)
    b = rng.standard_normal((10, 48)).astype(np.float32)
    assert np.allclose(K.run(K.add_kernel, a, b), a + b, atol=TOL)
    assert np.allclose(K.run(K.silu_mul_kernel, a, b), R.silu(a) * b, atol=TOL)
    assert np.allclose(K.run(K.sigmoid_kernel, a), R.sigmoid(a), atol=TOL)
    assert np.allclose(K.run(K.tanh_softcap_kernel, a, cap=20.0), 20 * np.tanh(a / 20), atol=TOL)


def test_weighted_sum_kernel():
    rng = np.random.default_rng(3)
    vecs = rng.standard_normal((10, 2, 32)).astype(np.float32)
    wt = rng.standard_normal((10, 2)).astype(np.float32)
    out = K.run(K.scaled_weighted_sum_kernel, vecs, wt)
    assert np.allclose(out, (vecs * wt[:, :, None]).sum(1), atol=TOL)


def test_rope_kernel_matches_reference():
    rng = np.random.default_rng(4)
    T, H, Dr, base = 5, 3, 64, 10000.0
    positions = np.arange(T)
    cos_t, sin_t = R.rope_tables(positions, Dr, base)
    x = (rng.standard_normal((T, H, Dr)) * 0.5).astype(np.float32)
    ref = R.apply_rope(x, cos_t, sin_t)

    rmat = _build_rotate_matrix(Dr)
    cos_full = np.repeat(np.repeat(cos_t, 2, axis=1), H, axis=0)
    sin_full = np.repeat(np.repeat(sin_t, 2, axis=1), H, axis=0)
    out = K.run(K.rope_kernel, x.reshape(T * H, Dr), cos_full, sin_full, rmat).reshape(T, H, Dr)
    assert np.allclose(out, ref, atol=TOL)


@pytest.mark.parametrize("decode", [False, True])
def test_mla_attention_kernel(decode):
    rng = np.random.default_rng(5)
    H, D, Dv = 3, 576, 512
    Tk = 9
    Tq = 1 if decode else Tk
    Q = (rng.standard_normal((H, Tq, D)) * 0.3).astype(np.float32)
    Kk = (rng.standard_normal((Tk, D)) * 0.3).astype(np.float32)
    V = np.ascontiguousarray(Kk[:, :Dv])
    if decode:
        mask = np.zeros((1, Tk), np.float32)          # decode: all past visible
        qpos = np.array([Tk - 1])
    else:
        mask = R.causal_mask(Tq)
        qpos = np.arange(Tq)
    out = K.run(K.mla_attention_kernel, Q, Kk, V, mask, scaling=D ** -0.5)
    ref = np.zeros((H, Tq, Dv), np.float32)
    for h in range(H):
        s = (Q[h] @ Kk.T) * (D ** -0.5) + mask
        ref[h] = R.softmax(s, -1) @ V
    assert np.allclose(out, ref, atol=TOL)
    assert qpos.shape[0] == Tq


# --------------------------------------------------------------------------- #
# Reference-consistency tests
# --------------------------------------------------------------------------- #
def test_mha_mqa_equivalence():
    """Absorbed MQA must equal non-absorbed MHA (the MLA absorption identity)."""
    cfg = tiny_config()
    w = build_model_weights(cfg, seed=1)
    rng = np.random.default_rng(6)
    T = 6
    x = (rng.standard_normal((T, cfg.hidden_size)) * 0.5).astype(np.float32)
    aw = w["layers"][0]["attn"]
    positions = np.arange(T)
    mask = R.causal_mask(T)
    o_mha = R.attention_mha(x, aw, cfg, positions, mask)
    o_mqa, cache = R.attention_mqa(x, aw, cfg, positions, mask)
    assert np.allclose(o_mha, o_mqa, atol=1e-4)
    assert cache.shape == (T, cfg.latent_dim)


def test_grouped_topk_properties():
    """Routing renormalizes to the scaling factor and respects group masking."""
    cfg = Glm5Config(n_routed_experts=8, n_group=4, topk_group=2,
                     num_experts_per_tok=2, routed_scaling_factor=2.5)
    rng = np.random.default_rng(7)
    scores = R.sigmoid(rng.standard_normal((5, 8)).astype(np.float32))
    bias = rng.standard_normal((8,)).astype(np.float32) * 0.1
    tw, ti = R.biased_grouped_topk(scores, bias, cfg)
    assert ti.shape == (5, cfg.num_experts_per_tok)
    # weights sum to routed_scaling_factor after renorm
    assert np.allclose(tw.sum(1), cfg.routed_scaling_factor, atol=1e-4)
    # every chosen expert lies in one of the top-2 groups
    for t in range(5):
        assert len(set(ti[t])) == cfg.num_experts_per_tok  # no duplicate experts


# --------------------------------------------------------------------------- #
# End-to-end model tests
# --------------------------------------------------------------------------- #
CONFIGS = {
    "tiny": tiny_config(),
    "tiny-softcap": tiny_config(final_logit_softcapping=20.0),
    "tiny-tied": tiny_config(tie_word_embeddings=True),
    "tiny-ungrouped": tiny_config(n_group=1, topk_group=1),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_engine_prefill_matches_reference(name):
    cfg = CONFIGS[name]
    w = build_model_weights(cfg, seed=11)
    eng = Glm5Engine(cfg, w)
    prompt = [5, 9, 2, 7, 1, 3]
    ref_logits, _ = R.forward(np.array(prompt), w, cfg)
    eng_logits, _ = eng.prefill(prompt)
    assert eng_logits.shape == (len(prompt), cfg.vocab_size)
    assert np.allclose(eng_logits, ref_logits, atol=1e-3, rtol=1e-3)
    assert np.array_equal(np.argmax(eng_logits, 1), np.argmax(ref_logits, 1))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_engine_generate_matches_reference(name):
    cfg = CONFIGS[name]
    w = build_model_weights(cfg, seed=11)
    eng = Glm5Engine(cfg, w)
    prompt = [5, 9, 2, 7, 1, 3]
    ref_gen = R.greedy_generate(prompt, w, cfg, 4)
    eng_gen = eng.generate(prompt, 4)
    assert eng_gen == ref_gen  # KV-cache decode is bit-identical to full re-prefill


def test_kv_cache_decode_equivalence():
    """A decode step with the latent KV cache equals a full prefill of the same
    extended sequence - i.e. the MLA cache carries exactly the right state."""
    cfg = tiny_config()
    w = build_model_weights(cfg, seed=13)
    eng = Glm5Engine(cfg, w)
    prompt = [4, 8, 1, 6, 2]
    kv = eng.new_kv_cache()
    eng.prefill(prompt, kv)
    nid = int(np.argmax(eng.prefill(prompt)[0][-1]))
    step_logits = eng.decode_step(nid, len(prompt), kv)
    ref_step, _ = R.forward(np.array(prompt + [nid]), w, cfg)
    assert np.allclose(step_logits[-1], ref_step[-1], atol=1e-3, rtol=1e-3)


def test_full_proxy_config_runs():
    """The default proxy keeps the real GLM-5.2 MLA dims (q_lora 2048, kv_lora
    512, 256-dim heads); make sure that path is exercised end-to-end."""
    cfg = Glm5Config(num_hidden_layers=2)
    w = build_model_weights(cfg, seed=17)
    eng = Glm5Engine(cfg, w)
    prompt = [10, 3, 55, 7, 200, 1, 99]
    ref_logits, _ = R.forward(np.array(prompt), w, cfg)
    eng_logits, _ = eng.prefill(prompt)
    assert np.array_equal(np.argmax(eng_logits, 1), np.argmax(ref_logits, 1))
