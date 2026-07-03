"""Minimal end-to-end demo: prefill a prompt, greedy-decode a few tokens.

Runs entirely in the NKI CPU simulator with random tiny-config weights:

    python contributed/glm5_moe_nki/demo.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glm5_moe_nki.model.config import tiny
from glm5_moe_nki.model.model import Glm5MoeNki
from glm5_moe_nki.model.weights import absorb_and_fold, init_random_weights


def main():
    cfg = tiny()
    model = Glm5MoeNki(cfg, absorb_and_fold(cfg, init_random_weights(cfg)))

    prompt = np.random.default_rng(0).integers(
        0, cfg.vocab_size, size=16).tolist()

    t0 = time.perf_counter()
    logits = model.prefill(prompt)
    t_prefill = time.perf_counter() - t0
    print(f"prefill: {len(prompt)} tokens in {t_prefill:.2f}s "
          f"(simulated), last-token logits shape {logits[-1].shape}")

    tok = int(logits[-1].argmax())
    out = [tok]
    for _ in range(7):
        t0 = time.perf_counter()
        tok = int(model.decode(tok).argmax())
        print(f"decode step: {time.perf_counter() - t0:.2f}s -> token {tok} "
              f"(cache now {model.cache.seq_len} tokens)")
        out.append(tok)

    print("generated token ids:", out)


if __name__ == "__main__":
    main()
