"""Runnable demo: build a random-weight GLM-5.2 proxy and generate tokens.

    python -m contributed.glm5_moe.demo

Everything runs on CPU through the NKI simulator - no Neuron device needed.  It
prefills a prompt, decodes a few tokens with the latent MLA KV cache, and checks
the engine's logits against the pure-numpy reference so you can see the whole
path is numerically faithful.
"""

import time

import numpy as np

from .config import Glm5Config
from .model import Glm5Engine
from .reference import forward as ref_forward
from .reference import greedy_generate as ref_generate
from .weights import build_model_weights


def main():
    cfg = Glm5Config(num_hidden_layers=3)  # full MLA dims, scaled depth
    print("GLM-5.2 MoE proxy config:")
    print(f"  hidden={cfg.hidden_size} heads={cfg.num_attention_heads} layers={cfg.num_hidden_layers}")
    print(f"  MLA: qk_nope={cfg.qk_nope_head_dim} qk_rope={cfg.qk_rope_head_dim} "
          f"v={cfg.v_head_dim} kv_lora={cfg.kv_lora_rank} q_lora={cfg.q_lora_rank}")
    print(f"  MoE: experts={cfg.n_routed_experts} top_k={cfg.num_experts_per_tok} "
          f"groups={cfg.n_group}/{cfg.topk_group} shared={cfg.n_shared_experts}")
    print(f"  KV-cache width per token/layer: {cfg.latent_dim} "
          f"(vs {cfg.num_attention_heads * cfg.qk_head_dim * 2} for uncompressed MHA K+V)\n")

    weights = build_model_weights(cfg, seed=0)
    engine = Glm5Engine(cfg, weights)

    prompt = [7, 42, 3, 19, 88, 5]
    n_new = 6

    t0 = time.time()
    generated = engine.generate(prompt, n_new)
    dt = time.time() - t0
    print(f"prompt    : {prompt}")
    print(f"generated : {generated[len(prompt):]}")
    print(f"full seq  : {generated}")
    print(f"(prefill {len(prompt)} + decode {n_new} tokens in {dt:.2f}s on the simulator)\n")

    # numerical fidelity check vs the numpy reference
    ref_logits, _ = ref_forward(np.array(prompt), weights, cfg)
    eng_logits, _ = engine.prefill(prompt)
    max_err = np.abs(eng_logits - ref_logits).max()
    ref_seq = ref_generate(prompt, weights, cfg, n_new)
    print(f"prefill logits max abs err vs numpy reference: {max_err:.2e}")
    print(f"greedy generation matches reference exactly:   {ref_seq == generated}")


if __name__ == "__main__":
    main()
