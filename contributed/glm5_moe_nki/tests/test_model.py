"""End-to-end tests for the NKI GLM-5.2 runner (tiny config, simulator).

Three properties are checked, in increasing order of strictness:

1. **Prefill parity** — NKI-kernel model (absorbed MQA + folded half-split
   RoPE + latent cache) produces the same logits as the independent NumPy
   reference (unabsorbed MHA + interleaved RoPE + no cache).  This
   validates weight absorption, the RoPE lane fold, the router, the expert
   dispatch, and every kernel jointly.

2. **Decode == prefill** — feeding tokens one at a time through the KV
   cache must give the same logits as prefilling the whole sequence.  This
   is *the* KV-cache correctness invariant.

3. **generate() runs** — greedy loop smoke test.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from glm5_moe_nki.model.config import tiny
from glm5_moe_nki.model.model import Glm5MoeNki
from glm5_moe_nki.model.reference import reference_forward
from glm5_moe_nki.model.weights import absorb_and_fold, init_random_weights

CFG = tiny()
HF_W = init_random_weights(CFG, seed=7)
RT_W = absorb_and_fold(CFG, HF_W)
RNG = np.random.default_rng(3)
PROMPT = RNG.integers(0, CFG.vocab_size, size=12).tolist()


def test_prefill_matches_reference():
    model = Glm5MoeNki(CFG, RT_W)
    got = model.prefill(PROMPT)
    ref = reference_forward(CFG, HF_W, np.asarray(PROMPT))
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)


def test_decode_matches_prefill():
    tokens = PROMPT + RNG.integers(0, CFG.vocab_size, size=4).tolist()

    full = Glm5MoeNki(CFG, RT_W)
    ref_logits = full.prefill(tokens)          # logits for every position

    inc = Glm5MoeNki(CFG, RT_W)
    inc.prefill(tokens[:8])                    # chunk 1
    for i, tok in enumerate(tokens[8:]):       # then strictly one-by-one
        step = inc.decode(tok)
        np.testing.assert_allclose(step, ref_logits[8 + i],
                                   rtol=2e-3, atol=2e-3)


def test_indexer_path_runs_and_is_inert():
    """With use_indexer=True the DSA indexer stub runs (and, matching the
    sglang-jax snapshot, must not change the logits)."""
    import dataclasses
    cfg = dataclasses.replace(CFG, use_indexer=True)
    hf_w = init_random_weights(cfg, seed=7)
    model = Glm5MoeNki(cfg, absorb_and_fold(cfg, hf_w))
    got = model.prefill(PROMPT)
    # reference never runs the indexer; parity proves the stub is inert
    ref = reference_forward(cfg, hf_w, np.asarray(PROMPT))
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3)


def test_generate_greedy():
    model = Glm5MoeNki(CFG, RT_W)
    out = model.generate(PROMPT, max_new_tokens=3)
    assert len(out) == 3
    assert all(0 <= t < CFG.vocab_size for t in out)
