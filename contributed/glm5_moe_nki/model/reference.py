"""
Pure-NumPy reference for GLM-5.2 forward semantics.

Deliberately written the *other* way around from the NKI runner so the
end-to-end parity test is meaningful:

  * interleaved RoPE applied directly (no lane folding),
  * attention in the UNabsorbed MHA form: kv_b_proj materializes per-head
    K_nope and V, queries stay in head space (this is the `_forward_mha`
    branch of sglang-jax, used there for prefill; `_forward_mqa` is the
    absorbed decode form — both compute the same function),
  * no KV cache: every call recomputes full attention over the entire
    prefix (fine for tests, hopeless for serving — that gap is the entire
    motivation for the cache; see README).

Also includes the DSA indexer stub exactly as the sglang-jax snapshot has
it: computable, output discarded.
"""

import numpy as np

from .config import Glm5Config
from .weights import rope_tables


def _rmsnorm(x, w, eps):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _rope_interleaved(x, cos, sin):
    """x: [..., R]; pairs (0,1),(2,3),... rotated by angle i."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y = np.empty_like(x)
    y[..., 0::2] = x1 * cos - x2 * sin
    y[..., 1::2] = x1 * sin + x2 * cos
    return y


def reference_forward(cfg: Glm5Config, w, token_ids: np.ndarray):
    """Full-sequence forward; returns logits [T, vocab]."""
    H = cfg.num_attention_heads
    nope, rope_d = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim
    T = len(token_ids)
    positions = np.arange(T)
    cos, sin = rope_tables(cfg, positions)
    cos, sin = cos[:, None, :], sin[:, None, :]     # broadcast over heads

    h = w["embed"][token_ids].astype(np.float32)

    for li in range(cfg.num_hidden_layers):
        lw = w["layers"][li]
        x = _rmsnorm(h, lw["input_layernorm"], cfg.rms_norm_eps)

        # ---- MLA attention, unabsorbed form -------------------------
        q_a = _rmsnorm(x @ lw["q_a_proj"], lw["q_a_layernorm"],
                       cfg.rms_norm_eps)
        q = (q_a @ lw["q_b_proj"]).reshape(T, H, cfg.qk_head_dim)
        q_nope, q_rope = q[:, :, :nope], q[:, :, nope:]
        q_rope = _rope_interleaved(q_rope, cos, sin)

        latent = x @ lw["kv_a_proj"]
        c_kv = _rmsnorm(latent[:, :cfg.kv_lora_rank], lw["kv_a_layernorm"],
                        cfg.rms_norm_eps)
        k_rope = _rope_interleaved(latent[:, None, cfg.kv_lora_rank:],
                                   cos, sin)          # [T, 1, rope]

        kv = (c_kv @ lw["kv_b_proj"]).reshape(T, H, nope + cfg.v_head_dim)
        k_nope, v = kv[:, :, :nope], kv[:, :, nope:]

        qh = np.concatenate([q_nope, q_rope], -1)               # [T, H, 256]
        kh = np.concatenate([k_nope,
                             np.broadcast_to(k_rope, (T, H, rope_d))], -1)

        scores = np.einsum("thd,shd->hts", qh, kh) * cfg.attn_scale
        mask = np.arange(T)[None, :] > np.arange(T)[:, None]
        scores = np.where(mask[None], -np.inf, scores)
        scores -= scores.max(-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(-1, keepdims=True)
        attn = np.einsum("hts,shd->thd", p, v).reshape(T, H * cfg.v_head_dim)

        h = h + attn @ lw["o_proj"]

        # ---- FFN ----------------------------------------------------
        x = _rmsnorm(h, lw["post_attention_layernorm"], cfg.rms_norm_eps)
        if cfg.moe_layer(li):
            scores = 1.0 / (1.0 + np.exp(-(x @ lw["moe_gate"])))
            biased = scores + lw["moe_gate_bias"]
            top = np.argsort(-biased, 1)[:, :cfg.num_experts_per_tok]
            tw = np.take_along_axis(scores, top, 1)
            if cfg.norm_topk_prob:
                tw /= tw.sum(-1, keepdims=True)
            tw *= cfg.routed_scaling_factor

            ff = np.zeros_like(x)
            for t in range(T):
                for j, e in enumerate(top[t]):
                    ew = lw["experts"][e]
                    g = _silu(x[t] @ ew["gate_proj"]) * (x[t] @ ew["up_proj"])
                    ff[t] += tw[t, j] * (g @ ew["down_proj"])
            sw = lw["shared_expert"]
            ff += (_silu(x @ sw["gate_proj"]) * (x @ sw["up_proj"])) \
                @ sw["down_proj"]
        else:
            m = lw["mlp"]
            ff = (_silu(x @ m["gate_proj"]) * (x @ m["up_proj"])) \
                @ m["down_proj"]
        h = h + ff

    h = _rmsnorm(h, w["final_norm"], cfg.rms_norm_eps)
    return h @ w["lm_head"]
