"""
Weight containers, random initialization, and the two load-time
transformations GLM-5 inference needs:

1. **MLA weight absorption** — split ``kv_b_proj`` into per-head ``w_uk``
   (query -> latent) and ``w_uv`` (latent -> value) matrices, mirroring
   ``Glm5Attention.post_load_weights`` in sglang-jax.  After absorption the
   decode path never materializes per-head K/V.

2. **RoPE lane folding** — GLM-5 uses *interleaved* rotary pairs
   ((0,1), (2,3), ...).  Our NKI RoPE kernel rotates in half-split layout
   ((0, R/2), (1, R/2+1), ...), which needs no strided on-chip access.
   Permuting the RoPE-producing weight *columns* at load time makes the two
   exactly equivalent: attention scores only see q_rope . k_rope dot
   products, which are invariant to any permutation applied consistently
   to both sides.  ``fold_rope_permutation`` applies that permutation to
   the rope columns of ``q_b_proj`` and ``kv_a_proj``.

Weight layout convention: every linear stores ``[in_features, out_features]``
(the transpose of HuggingFace's ``[out, in]``), matching what the NKI
matmul kernel consumes directly.
"""

import numpy as np

from .config import Glm5Config


def rope_fold_perm(rope_dim: int) -> np.ndarray:
    """Permutation taking interleaved lanes to half-split lanes.

    half-split lane j reads original lane 2j (first half) or 2(j-R/2)+1.
    """
    half = rope_dim // 2
    return np.concatenate([np.arange(0, rope_dim, 2),
                           np.arange(1, rope_dim, 2)])


def init_random_weights(cfg: Glm5Config, seed: int = 0, scale: float = 0.5):
    """Random HF-convention weights (interleaved RoPE, unabsorbed kv_b).

    Returns a nested dict shaped like a checkpoint.  ``scale`` keeps
    activations in a well-conditioned range for fp32 parity tests.
    """
    rng = np.random.default_rng(seed)

    def lin(din, dout, s=None):
        std = (s if s is not None else scale) / np.sqrt(din)
        return (rng.standard_normal((din, dout)) * std).astype(np.float32)

    H = cfg.num_attention_heads
    w = {
        "embed": (rng.standard_normal((cfg.vocab_size, cfg.hidden_size))
                  * 0.02).astype(np.float32),
        "final_norm": np.ones((1, cfg.hidden_size), np.float32),
        "lm_head": lin(cfg.hidden_size, cfg.vocab_size),
        "layers": [],
    }

    for li in range(cfg.num_hidden_layers):
        layer = {
            "input_layernorm": np.ones((1, cfg.hidden_size), np.float32),
            "post_attention_layernorm": np.ones((1, cfg.hidden_size),
                                                np.float32),
            "q_a_proj": lin(cfg.hidden_size, cfg.q_lora_rank),
            "q_a_layernorm": np.ones((1, cfg.q_lora_rank), np.float32),
            "q_b_proj": lin(cfg.q_lora_rank, H * cfg.qk_head_dim),
            "kv_a_proj": lin(cfg.hidden_size, cfg.latent_dim),
            "kv_a_layernorm": np.ones((1, cfg.kv_lora_rank), np.float32),
            "kv_b_proj": lin(cfg.kv_lora_rank,
                             H * (cfg.qk_nope_head_dim + cfg.v_head_dim)),
            "o_proj": lin(H * cfg.v_head_dim, cfg.hidden_size),
        }
        if cfg.use_indexer:
            from .indexer import init_indexer_weights
            layer["indexer"] = init_indexer_weights(cfg, rng, scale)
        if cfg.moe_layer(li):
            E = cfg.n_routed_experts
            layer["moe_gate"] = lin(cfg.hidden_size, E, s=1.0)
            layer["moe_gate_bias"] = (rng.standard_normal((1, E)) *
                                      0.1).astype(np.float32)
            layer["experts"] = [{
                "gate_proj": lin(cfg.hidden_size, cfg.moe_intermediate_size),
                "up_proj": lin(cfg.hidden_size, cfg.moe_intermediate_size),
                "down_proj": lin(cfg.moe_intermediate_size, cfg.hidden_size),
            } for _ in range(E)]
            shared_i = cfg.moe_intermediate_size * cfg.n_shared_experts
            layer["shared_expert"] = {
                "gate_proj": lin(cfg.hidden_size, shared_i),
                "up_proj": lin(cfg.hidden_size, shared_i),
                "down_proj": lin(shared_i, cfg.hidden_size),
            }
        else:
            layer["mlp"] = {
                "gate_proj": lin(cfg.hidden_size, cfg.intermediate_size),
                "up_proj": lin(cfg.hidden_size, cfg.intermediate_size),
                "down_proj": lin(cfg.intermediate_size, cfg.hidden_size),
            }
        w["layers"].append(layer)
    return w


def absorb_and_fold(cfg: Glm5Config, hf_weights):
    """Produce the runtime weight set the NKI model consumes.

    * splits kv_b_proj -> w_uk [H, nope, latent], w_uv [H, latent, v_dim]
    * permutes rope columns of q_b_proj (per head) and kv_a_proj so the
      half-split RoPE kernel reproduces interleaved semantics
    """
    H = cfg.num_attention_heads
    nope, rope = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
    perm = rope_fold_perm(rope)

    out = {k: hf_weights[k] for k in ("embed", "final_norm", "lm_head")}
    out["layers"] = []

    for layer in hf_weights["layers"]:
        rl = dict(layer)  # shallow copy; we replace what changes

        # --- fold interleaved->half-split perm into q_b_proj rope columns
        qb = layer["q_b_proj"].copy()
        qb3 = qb.reshape(qb.shape[0], H, cfg.qk_head_dim)
        qb3[:, :, nope:] = qb3[:, :, nope:][:, :, perm]
        rl["q_b_proj"] = qb3.reshape(qb.shape)

        # --- same for the k_rope tail of kv_a_proj
        kva = layer["kv_a_proj"].copy()
        kva[:, cfg.kv_lora_rank:] = kva[:, cfg.kv_lora_rank:][:, perm]
        rl["kv_a_proj"] = kva

        # --- absorption: kv_b [latent, H*(nope+v)] -> w_uk / w_uv
        kvb = layer["kv_b_proj"].reshape(cfg.kv_lora_rank, H,
                                         nope + cfg.v_head_dim)
        # w_uk[h]: [nope, latent] so q_nope[h] @ w_uk[h] -> latent
        rl["w_uk"] = np.ascontiguousarray(
            kvb[:, :, :nope].transpose(1, 2, 0))
        # w_uv[h]: [latent, v_dim]
        rl["w_uv"] = np.ascontiguousarray(
            kvb[:, :, nope:].transpose(1, 0, 2))
        del rl["kv_b_proj"]

        out["layers"].append(rl)
    return out


def rope_tables(cfg: Glm5Config, positions: np.ndarray):
    """cos/sin tables [len(positions), rope_dim/2] shared by q and k.

    Pair i rotates by angle pos * theta^(-2i/rope_dim) — identical for
    interleaved and half-split layouts; only lane pairing differs.
    """
    half = cfg.qk_rope_head_dim // 2
    inv_freq = cfg.rope_theta ** (-np.arange(half, dtype=np.float64)
                                  * 2.0 / cfg.qk_rope_head_dim)
    ang = positions[:, None].astype(np.float64) * inv_freq[None, :]
    return (np.cos(ang).astype(np.float32),
            np.sin(ang).astype(np.float32))
