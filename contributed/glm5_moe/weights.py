"""Random weight construction and MLA weight absorption for the GLM-5.2 proxy.

Weights are plain numpy arrays stored in a nested dict.  Linear weights follow
the sglang-jax ``LinearBase`` convention of ``[in_features, out_features]`` so a
forward projection is simply ``x @ W``.  Both the numpy reference and the NKI
engine consume the exact same weight dict, which is what lets us assert
bit-for-bit-ish numerical equivalence between them.

``build_layer_weights`` mirrors the two load-time fusions the real model does in
``post_load_weights``:

* MLA absorption - split ``kv_b_proj`` into ``w_uk`` / ``w_uv`` so attention can
  run as single-KV-head MQA over the compressed latent (the cache-shrinking
  trick).
* (We keep ``kv_b_proj`` around too, so the non-absorbed MHA reference path can
  be checked against the absorbed one.)
"""

from __future__ import annotations

import numpy as np

from .config import Glm5Config


def _init(rng, shape, scale):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def build_attention_weights(cfg: Glm5Config, rng) -> dict:
    H = cfg.num_attention_heads
    w = {
        "q_a_proj": _init(rng, (cfg.hidden_size, cfg.q_lora_rank), 0.04),
        "q_a_layernorm": np.ones((cfg.q_lora_rank,), np.float32),
        "q_b_proj": _init(rng, (cfg.q_lora_rank, H * cfg.qk_head_dim), 0.04),
        "kv_a_proj_with_mqa": _init(
            rng, (cfg.hidden_size, cfg.kv_lora_rank + cfg.qk_rope_head_dim), 0.04
        ),
        "kv_a_layernorm": np.ones((cfg.kv_lora_rank,), np.float32),
        "kv_b_proj": _init(
            rng, (cfg.kv_lora_rank, H * (cfg.qk_nope_head_dim + cfg.v_head_dim)), 0.04
        ),
        "o_proj": _init(rng, (H * cfg.v_head_dim, cfg.hidden_size), 0.04),
    }
    # jitter the norm scales a little so a bug that drops them is visible
    w["q_a_layernorm"] += _init(rng, (cfg.q_lora_rank,), 0.02)
    w["kv_a_layernorm"] += _init(rng, (cfg.kv_lora_rank,), 0.02)

    # --- MLA absorption: w_uk / w_uv from kv_b_proj (see post_load_weights) ---
    w_kv = w["kv_b_proj"].reshape(
        cfg.kv_lora_rank, H, cfg.qk_nope_head_dim + cfg.v_head_dim
    )
    w["w_uk"] = np.ascontiguousarray(w_kv[:, :, : cfg.qk_nope_head_dim])  # [r,H,192]
    w["w_uv"] = np.ascontiguousarray(w_kv[:, :, cfg.qk_nope_head_dim :])  # [r,H,256]
    return w


def build_mlp_weights(cfg: Glm5Config, rng, inter: int) -> dict:
    return {
        "gate_proj": _init(rng, (cfg.hidden_size, inter), 0.05),
        "up_proj": _init(rng, (cfg.hidden_size, inter), 0.05),
        "down_proj": _init(rng, (inter, cfg.hidden_size), 0.05),
    }


def build_moe_weights(cfg: Glm5Config, rng) -> dict:
    experts = []
    for _ in range(cfg.n_routed_experts):
        experts.append(build_mlp_weights(cfg, rng, cfg.moe_intermediate_size))
    moe = {
        "gate_kernel": _init(rng, (cfg.hidden_size, cfg.n_routed_experts), 0.05),
        "gate_bias": _init(rng, (cfg.n_routed_experts,), 0.1),
        "experts": experts,
    }
    if cfg.n_shared_experts > 0:
        moe["shared"] = build_mlp_weights(
            cfg, rng, cfg.moe_intermediate_size * cfg.n_shared_experts
        )
    return moe


def build_layer_weights(cfg: Glm5Config, rng, layer_id: int) -> dict:
    lw = {
        "input_layernorm": np.ones((cfg.hidden_size,), np.float32)
        + _init(rng, (cfg.hidden_size,), 0.02),
        "post_attention_layernorm": np.ones((cfg.hidden_size,), np.float32)
        + _init(rng, (cfg.hidden_size,), 0.02),
        "attn": build_attention_weights(cfg, rng),
    }
    if cfg.is_moe_layer(layer_id):
        lw["moe"] = build_moe_weights(cfg, rng)
        lw["is_moe"] = True
    else:
        lw["mlp"] = build_mlp_weights(cfg, rng, cfg.intermediate_size)
        lw["is_moe"] = False
    return lw


def build_model_weights(cfg: Glm5Config, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    weights = {
        "embed_tokens": _init(rng, (cfg.vocab_size, cfg.hidden_size), 0.05),
        "layers": [build_layer_weights(cfg, rng, i) for i in range(cfg.num_hidden_layers)],
        "norm": np.ones((cfg.hidden_size,), np.float32) + _init(rng, (cfg.hidden_size,), 0.02),
    }
    if cfg.tie_word_embeddings:
        weights["lm_head"] = weights["embed_tokens"]
    else:
        weights["lm_head"] = _init(rng, (cfg.vocab_size, cfg.hidden_size), 0.05)
    return weights
