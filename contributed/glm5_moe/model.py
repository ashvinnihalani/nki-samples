"""GLM-5.2 MoE inference engine assembled from NKI kernels.

This ties the kernels in ``nki_kernels.py`` into the full model: embeddings ->
N decoder layers (MLA attention + dense/MoE MLP) -> final norm -> logits, with a
latent MLA KV cache and separate prefill / decode paths.  It is the
"vertical slice" the project plan asks for - a thin, correct, end-to-end path
that actually generates tokens.

The attention uses the absorbed MLA formulation, so the KV cache stores only the
576-wide latent (kv_lora_rank 512 + rope key 64) with a single KV head, instead
of ``num_heads * 256`` K and V.  That cache shrink is the whole point of MLA and
is preserved here exactly.

Control-flow-heavy, non-tensor steps (embedding gather, grouped-top-k argsort,
token/expert grouping, RoPE table construction) run on the host in numpy, which
is where the real serving stack keeps them too; the tensor math runs in NKI
kernels via the simulator.
"""

from __future__ import annotations

import numpy as np

from . import nki_kernels as K
from . import reference as R
from .config import Glm5Config
from .weights import build_model_weights


def _build_rotate_matrix(dr: int) -> np.ndarray:
    """Fixed matrix M with (x @ M)[2i] = -x[2i+1], (x @ M)[2i+1] = x[2i]."""
    m = np.zeros((dr, dr), dtype=np.float32)
    for i in range(dr // 2):
        m[2 * i + 1, 2 * i] = -1.0
        m[2 * i, 2 * i + 1] = 1.0
    return m


class Glm5Engine:
    def __init__(self, cfg: Glm5Config, weights: dict):
        self.cfg = cfg
        self.w = weights
        self.H = cfg.num_attention_heads
        self.rmat = _build_rotate_matrix(cfg.qk_rope_head_dim)

        # Pre-transpose the absorbed per-head matrices so each head's projection
        # is a plain ``x @ W`` we can hand to linear_kernel.
        #   w_uk[:, h, :] is [kv_lora_rank, qk_nope_head_dim]; ql_nope_h = q_nope_h @ w_uk[:,h,:].T
        #   w_uv[:, h, :] is [kv_lora_rank, v_head_dim];       o_h       = O_latent_h @ w_uv[:,h,:]
        for lw in weights["layers"]:
            aw = lw["attn"]
            aw["w_ukT"] = [np.ascontiguousarray(aw["w_uk"][:, h, :].T) for h in range(self.H)]
            aw["w_uv_h"] = [np.ascontiguousarray(aw["w_uv"][:, h, :]) for h in range(self.H)]
        # logits weight as [hidden, vocab] for x @ W
        self._lm_headT = np.ascontiguousarray(weights["lm_head"].T)

    # ------------------------------------------------------------------ #
    # small kernel-composition helpers
    # ------------------------------------------------------------------ #
    def _rms(self, x, weight):
        return K.run(K.rmsnorm_kernel, x, weight.reshape(1, -1), eps=self.cfg.rms_norm_eps)

    def _linear(self, x, w):
        return K.run(K.linear_kernel, x, w)

    def _swiglu(self, x, mlp):
        gate = self._linear(x, mlp["gate_proj"])
        up = self._linear(x, mlp["up_proj"])
        act = K.run(K.silu_mul_kernel, gate, up)
        return self._linear(act, mlp["down_proj"])

    def _rope_rows(self, x_rows, positions_per_row):
        """x_rows: [N, 64]; positions_per_row: [N]. Returns rotated [N, 64]."""
        cfg = self.cfg
        cos_t, sin_t = R.rope_tables(positions_per_row, cfg.qk_rope_head_dim, cfg.rope_theta)
        cos_full = np.repeat(cos_t, 2, axis=1).astype(np.float32)  # [N, 64]
        sin_full = np.repeat(sin_t, 2, axis=1).astype(np.float32)
        return K.run(K.rope_kernel, np.ascontiguousarray(x_rows), cos_full, sin_full, self.rmat)

    # ------------------------------------------------------------------ #
    # attention (absorbed MLA + KV cache)
    # ------------------------------------------------------------------ #
    def _attention(self, hn, aw, positions, kv_cache):
        cfg = self.cfg
        H = self.H
        Tnew = hn.shape[0]

        # --- query path ---
        q_c = self._rms(self._linear(hn, aw["q_a_proj"]), aw["q_a_layernorm"])  # [T, q_lora]
        q = self._linear(q_c, aw["q_b_proj"]).reshape(Tnew, H, cfg.qk_head_dim)
        q_nope = q[:, :, : cfg.qk_nope_head_dim]      # [T,H,192]
        q_rope = q[:, :, cfg.qk_nope_head_dim :]      # [T,H,64]

        # --- kv path ---
        latent = self._linear(hn, aw["kv_a_proj_with_mqa"])         # [T, 576]
        compressed = self._rms(latent[:, : cfg.kv_lora_rank], aw["kv_a_layernorm"])  # [T,512]
        k_rope = latent[:, cfg.kv_lora_rank :]                       # [T,64]

        # --- RoPE (interleaved, partial) ---
        q_rope_rows = q_rope.reshape(Tnew * H, cfg.qk_rope_head_dim)
        pos_q = np.repeat(positions, H)
        q_rope = self._rope_rows(q_rope_rows, pos_q).reshape(Tnew, H, cfg.qk_rope_head_dim)
        k_rope = self._rope_rows(k_rope, positions)                  # [T,64]

        # --- new cache entry = concat(compressed, k_rope) ---
        cache_new = np.concatenate([compressed, k_rope], axis=1).astype(np.float32)  # [T,576]

        # --- ql_nope = q_nope projected into latent space, per head ---
        ql = np.stack(
            [self._linear(np.ascontiguousarray(q_nope[:, h, :]), aw["w_ukT"][h]) for h in range(H)],
            axis=1,
        )  # [T,H,512]

        # --- assemble per-head query [H, T, 576] ---
        Q = np.concatenate([ql, q_rope], axis=2).transpose(1, 0, 2).astype(np.float32)  # [H,T,576]

        # --- grow KV cache ---
        if kv_cache["k"] is None:
            k_full = cache_new
            key_positions = positions
        else:
            k_full = np.concatenate([kv_cache["k"], cache_new], axis=0)
            key_positions = np.concatenate([kv_cache["pos"], positions])
        kv_cache["k"] = k_full
        kv_cache["pos"] = key_positions
        v_full = np.ascontiguousarray(k_full[:, : cfg.kv_lora_rank])  # value == latent

        # --- additive mask [T, S]: keep key j for query i iff pos_q_i >= pos_k_j ---
        S = k_full.shape[0]
        mask = np.where(positions[:, None] >= key_positions[None, :], 0.0, -np.inf).astype(np.float32)

        # --- attention over latent ---
        o_latent = K.run(K.mla_attention_kernel, Q, np.ascontiguousarray(k_full),
                         v_full, mask, scaling=cfg.scaling)  # [H,T,512]

        # --- per-head w_uv projection then concat + o_proj ---
        o_heads = [self._linear(np.ascontiguousarray(o_latent[h]), aw["w_uv_h"][h]) for h in range(H)]
        attn = np.concatenate(o_heads, axis=1).astype(np.float32)   # [T, H*256]
        return self._linear(attn, aw["o_proj"])                     # [T, hidden]

    # ------------------------------------------------------------------ #
    # MoE
    # ------------------------------------------------------------------ #
    def _moe(self, hn, moe):
        cfg = self.cfg
        T = hn.shape[0]
        k = cfg.num_experts_per_tok

        # router: fp32 GEMM + sigmoid, then grouped top-k on host
        router_scores = K.run(K.sigmoid_kernel, self._linear(hn, moe["gate_kernel"]))
        topk_weights, topk_ids = R.biased_grouped_topk(router_scores, moe["gate_bias"], cfg)

        # expert compute, grouped by expert to batch tokens
        vecs = np.zeros((T, k, cfg.hidden_size), dtype=np.float32)
        for e in range(cfg.n_routed_experts):
            # (token, slot) pairs routed to expert e
            hits = np.argwhere(topk_ids == e)
            if hits.shape[0] == 0:
                continue
            rows = hits[:, 0]
            y = self._swiglu(np.ascontiguousarray(hn[rows]), moe["experts"][e])  # [len,hidden]
            for r, (t, j) in enumerate(hits):
                vecs[t, j] = y[r]

        out = K.run(K.scaled_weighted_sum_kernel, vecs, topk_weights)  # [T,hidden]
        if "shared" in moe:
            out = K.run(K.add_kernel, out, self._swiglu(hn, moe["shared"]))
        return out

    # ------------------------------------------------------------------ #
    # decoder layer / model
    # ------------------------------------------------------------------ #
    def _layer(self, h, lw, positions, kv_cache):
        res = h
        hn = self._rms(h, lw["input_layernorm"])
        attn = self._attention(hn, lw["attn"], positions, kv_cache)
        h = K.run(K.add_kernel, res, attn)

        res = h
        hn = self._rms(h, lw["post_attention_layernorm"])
        mlp = self._moe(hn, lw["moe"]) if lw["is_moe"] else self._swiglu(hn, lw["mlp"])
        return K.run(K.add_kernel, res, mlp)

    def _forward(self, input_ids, positions, kv_caches):
        h = self.w["embed_tokens"][np.asarray(input_ids)]  # embedding gather (host)
        for li, lw in enumerate(self.w["layers"]):
            h = self._layer(h, lw, positions, kv_caches[li])
        h = self._rms(h, self.w["norm"])
        logits = self._linear(h, self._lm_headT)  # [T, vocab]
        if self.cfg.final_logit_softcapping is not None:
            logits = K.run(K.tanh_softcap_kernel, logits, cap=float(self.cfg.final_logit_softcapping))
        return logits

    def new_kv_cache(self):
        return [{"k": None, "pos": None} for _ in range(self.cfg.num_hidden_layers)]

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def prefill(self, input_ids, kv_caches=None):
        """Run prefill over a prompt. Returns (logits [T, vocab], kv_caches)."""
        input_ids = np.asarray(input_ids, dtype=np.int64)
        positions = np.arange(input_ids.shape[0])
        if kv_caches is None:
            kv_caches = self.new_kv_cache()
        logits = self._forward(input_ids, positions, kv_caches)
        return logits, kv_caches

    def decode_step(self, token_id, position, kv_caches):
        """One decode step for a single new token. Returns logits [1, vocab]."""
        logits = self._forward(
            np.array([token_id], dtype=np.int64), np.array([position]), kv_caches
        )
        return logits

    def generate(self, prompt_ids, max_new_tokens: int):
        """Greedy generation: prefill the prompt, then decode with the KV cache."""
        ids = list(prompt_ids)
        logits, kv = self.prefill(ids)
        next_id = int(np.argmax(logits[-1]))
        ids.append(next_id)
        for _ in range(max_new_tokens - 1):
            pos = len(ids) - 1
            logits = self.decode_step(next_id, pos, kv)
            next_id = int(np.argmax(logits[-1]))
            ids.append(next_id)
        return ids


def build_engine(cfg: Glm5Config | None = None, seed: int = 0):
    cfg = cfg or Glm5Config()
    weights = build_model_weights(cfg, seed=seed)
    return Glm5Engine(cfg, weights), weights
