"""Pure-numpy reference implementation of the GLM-5.2 MoE inference path.

This is the "model & correctness" reference from the project plan.  It encodes
exactly the same math as the sglang-jax ``glm5_moe.py`` forward, but in plain
numpy so it is trivially inspectable and serves as the ground truth every NKI
kernel is validated against.  Both the absorbed MQA path and the non-absorbed
MHA path are implemented and are numerically equivalent (see
``test_glm5_moe.py::test_mha_mqa_equivalence``).

Everything runs in float32.  The real model executes in bf16 with an fp32
router; we keep fp32 throughout the reference so it is an unambiguous oracle,
and compare the (bf16-ish) NKI kernels against it with appropriate tolerances.
"""

from __future__ import annotations

import numpy as np

from .config import Glm5Config

# --------------------------------------------------------------------------- #
# Primitive ops
# --------------------------------------------------------------------------- #


def rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x = x.astype(np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * weight.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope_tables(positions: np.ndarray, rotary_dim: int, base: float):
    """cos/sin tables for GPT-J (non-neox) partial RoPE. Shapes [T, rotary_dim/2]."""
    inv_freq = 1.0 / (base ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    freqs = positions.astype(np.float32)[:, None] * inv_freq[None, :]  # [T, rd/2]
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply GPT-J-style interleaved RoPE.

    x:   [T, H, rotary_dim]
    cos: [T, rotary_dim/2], sin: [T, rotary_dim/2]
    Pairs are the interleaved (even, odd) lanes, matching sglang-jax
    ``apply_rotary_emb(is_neox_style=False)``.
    """
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[:, None, :]
    s = sin[:, None, :]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    out = np.stack([o1, o2], axis=-1)  # [T, H, rd/2, 2]
    return out.reshape(*x.shape)


# --------------------------------------------------------------------------- #
# MLP / MoE
# --------------------------------------------------------------------------- #


def swiglu_mlp(x: np.ndarray, w: dict) -> np.ndarray:
    gate = x @ w["gate_proj"]
    up = x @ w["up_proj"]
    return (silu(gate) * up) @ w["down_proj"]


def biased_grouped_topk(router_logits, correction_bias, cfg: Glm5Config):
    """DeepSeek-style sigmoid + correction-bias grouped top-k.

    Mirrors ``TopK._biased_grouped_topk`` followed by renormalize + scaling in
    sglang-jax ``gate.py``.  ``router_logits`` here are already the sigmoid
    *scores* (GateLogit applies sigmoid), shape [T, E], float32.
    """
    T, E = router_logits.shape
    ng, tg = cfg.n_group, cfg.topk_group
    k = cfg.num_experts_per_tok
    epg = E // ng

    scores_for_choice = router_logits + correction_bias[None, :]  # [T, E]

    grouped = scores_for_choice.reshape(T, ng, epg)
    # group score = sum of top-2 within group
    top2 = np.sort(grouped, axis=-1)[:, :, -2:]
    group_scores = top2.sum(axis=-1)  # [T, ng]

    group_idx = np.argsort(-group_scores, axis=-1)[:, :tg]  # top groups
    group_mask = np.zeros((T, ng), dtype=bool)
    np.put_along_axis(group_mask, group_idx, True, axis=1)

    score_mask = np.repeat(group_mask, epg, axis=1)  # [T, E]
    tmp = np.where(score_mask, scores_for_choice, -np.inf)

    topk_ids = np.argsort(-tmp, axis=-1)[:, :k]  # [T, k]
    topk_weights = np.take_along_axis(router_logits, topk_ids, axis=1)  # sigmoid scores (no bias)

    if cfg.norm_topk_prob:
        topk_weights = topk_weights / np.sum(topk_weights, axis=-1, keepdims=True)
    topk_weights = topk_weights * cfg.routed_scaling_factor
    return topk_weights.astype(np.float32), topk_ids.astype(np.int32)


def moe_forward(x: np.ndarray, moe: dict, cfg: Glm5Config):
    """Router + routed experts + shared expert (matches Glm5DecoderLayer)."""
    router_scores = sigmoid((x.astype(np.float32) @ moe["gate_kernel"]).astype(np.float32))
    topk_weights, topk_ids = biased_grouped_topk(router_scores, moe["gate_bias"], cfg)

    T = x.shape[0]
    out = np.zeros((T, cfg.hidden_size), dtype=np.float32)
    for t in range(T):
        for j in range(cfg.num_experts_per_tok):
            e = int(topk_ids[t, j])
            y = swiglu_mlp(x[t : t + 1], moe["experts"][e])
            out[t] += topk_weights[t, j] * y[0]

    if "shared" in moe:
        out = out + swiglu_mlp(x, moe["shared"])
    return out, topk_weights, topk_ids


# --------------------------------------------------------------------------- #
# MLA attention
# --------------------------------------------------------------------------- #


def _project_qkv(x, aw, cfg, positions):
    """Shared front-end for both attention paths.

    Returns q_nope [T,H,192], q_rope [T,H,64] (RoPE applied),
    compressed [T,512], k_rope [T,64] (RoPE applied).
    """
    H = cfg.num_attention_heads
    q_c = rmsnorm(x @ aw["q_a_proj"], aw["q_a_layernorm"], cfg.rms_norm_eps)  # [T, q_lora]
    q = (q_c @ aw["q_b_proj"]).reshape(-1, H, cfg.qk_head_dim)  # [T,H,256]
    q_nope = q[:, :, : cfg.qk_nope_head_dim]
    q_rope = q[:, :, cfg.qk_nope_head_dim :]

    latent = x @ aw["kv_a_proj_with_mqa"]  # [T, 576]
    compressed = rmsnorm(latent[:, : cfg.kv_lora_rank], aw["kv_a_layernorm"], cfg.rms_norm_eps)
    k_rope = latent[:, cfg.kv_lora_rank :].reshape(-1, 1, cfg.qk_rope_head_dim)  # [T,1,64]

    cos, sin = rope_tables(positions, cfg.qk_rope_head_dim, cfg.rope_theta)
    q_rope = apply_rope(q_rope, cos, sin)  # [T,H,64]
    k_rope = apply_rope(k_rope, cos, sin)[:, 0, :]  # [T,64]
    return q_nope, q_rope, compressed, k_rope


def attention_mha(x, aw, cfg, positions, mask):
    """Non-absorbed reference: decompress full per-head K/V then standard MHA."""
    H = cfg.num_attention_heads
    q_nope, q_rope, compressed, k_rope = _project_qkv(x, aw, cfg, positions)

    kv = (compressed @ aw["kv_b_proj"]).reshape(-1, H, cfg.qk_nope_head_dim + cfg.v_head_dim)
    k_nope = kv[:, :, : cfg.qk_nope_head_dim]
    v = kv[:, :, cfg.qk_nope_head_dim :]  # [T,H,256]

    q = np.concatenate([q_nope, q_rope], axis=-1)  # [T,H,256]
    k = np.concatenate([k_nope, np.broadcast_to(k_rope[:, None, :], k_nope.shape[:2] + (cfg.qk_rope_head_dim,))], axis=-1)

    out = np.zeros((x.shape[0], H, cfg.v_head_dim), dtype=np.float32)
    for h in range(H):
        scores = (q[:, h] @ k[:, h].T) * cfg.scaling + mask
        p = softmax(scores, axis=-1)
        out[:, h] = p @ v[:, h]
    attn = out.reshape(x.shape[0], H * cfg.v_head_dim)
    return attn @ aw["o_proj"]


def attention_mqa(x, aw, cfg, positions, mask):
    """Absorbed reference: MQA over the compressed latent (the cache-shrink path).

    Also returns the per-token cache entries [T, 576] = concat(compressed, k_rope)
    so the engine can validate its KV cache writes.
    """
    H = cfg.num_attention_heads
    q_nope, q_rope, compressed, k_rope = _project_qkv(x, aw, cfg, positions)

    # ql_nope = einsum('thd,rhd->thr', q_nope, w_uk) : project into latent space
    ql_nope = np.einsum("thd,rhd->thr", q_nope, aw["w_uk"])  # [T,H,512]

    out_latent = np.zeros((x.shape[0], H, cfg.kv_lora_rank), dtype=np.float32)
    for h in range(H):
        q_full = np.concatenate([ql_nope[:, h], q_rope[:, h]], axis=-1)  # [T,576]
        k_full = np.concatenate([compressed, k_rope], axis=-1)  # [T,576]
        scores = (q_full @ k_full.T) * cfg.scaling + mask
        p = softmax(scores, axis=-1)
        out_latent[:, h] = p @ compressed  # value == latent

    # o_v = einsum('thr,rhd->thd', out_latent, w_uv)
    out = np.einsum("thr,rhd->thd", out_latent, aw["w_uv"])  # [T,H,256]
    attn = out.reshape(x.shape[0], H * cfg.v_head_dim)
    cache = np.concatenate([compressed, k_rope], axis=-1)  # [T,576]
    return attn @ aw["o_proj"], cache


# --------------------------------------------------------------------------- #
# Full model
# --------------------------------------------------------------------------- #


def causal_mask(T: int) -> np.ndarray:
    m = np.zeros((T, T), dtype=np.float32)
    m[np.triu_indices(T, k=1)] = -np.inf
    return m


def decoder_layer(x, lw, cfg, positions, mask, use_absorbed=True):
    residual = x
    h = rmsnorm(x, lw["input_layernorm"], cfg.rms_norm_eps)
    if use_absorbed:
        attn, cache = attention_mqa(h, lw["attn"], cfg, positions, mask)
    else:
        attn = attention_mha(h, lw["attn"], cfg, positions, mask)
        cache = None
    h = residual + attn

    residual = h
    hn = rmsnorm(h, lw["post_attention_layernorm"], cfg.rms_norm_eps)
    if lw["is_moe"]:
        mlp_out, _, _ = moe_forward(hn, lw["moe"], cfg)
    else:
        mlp_out = swiglu_mlp(hn, lw["mlp"])
    h = residual + mlp_out
    return h, cache


def forward(input_ids, weights, cfg: Glm5Config, positions=None, use_absorbed=True):
    """Full prefill forward. Returns (logits [T, vocab], list of per-layer cache)."""
    input_ids = np.asarray(input_ids, dtype=np.int64)
    T = input_ids.shape[0]
    if positions is None:
        positions = np.arange(T)
    mask = causal_mask(T)

    h = weights["embed_tokens"][input_ids]  # [T, hidden]
    caches = []
    for lw in weights["layers"]:
        h, cache = decoder_layer(h, lw, cfg, positions, mask, use_absorbed=use_absorbed)
        caches.append(cache)

    h = rmsnorm(h, weights["norm"], cfg.rms_norm_eps)
    logits = h @ weights["lm_head"].T  # [T, vocab]
    if cfg.final_logit_softcapping is not None:
        cap = cfg.final_logit_softcapping
        logits = cap * np.tanh(logits / cap)
    return logits.astype(np.float32), caches


def greedy_generate(prompt_ids, weights, cfg: Glm5Config, max_new_tokens: int):
    """Reference greedy decode via repeated full prefill (simple + obviously correct)."""
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits, _ = forward(np.array(ids), weights, cfg)
        ids.append(int(np.argmax(logits[-1])))
    return ids
