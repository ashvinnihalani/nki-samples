"""
GLM-5.2 MoE inference runner on NKI kernels.

The division of labor mirrors a real serving stack:

  * device (NKI kernels): every FLOP-heavy op — projections, RMSNorm,
    RoPE, MLA attention, router scoring + top-8, expert FFNs, LM head.
  * host (this file):     control flow — layer loop, residual stream,
    KV-cache bookkeeping, expert grouping (the "dispatch"), the [T, k]
    routing-weight normalization, embedding lookup, and sampling.

Kernels run through ``nki.simulate`` by default so everything works on a
CPU dev box; on a Trainium instance the same ``@nki.jit`` kernels can be
invoked through the compiler path instead.

Both entry points share one code path, exactly like the JAX reference:

  * ``prefill(ids)``  — T tokens, writes T cache rows/layer, causal masked
  * ``decode(id)``    — T=1 token at q_offset = seq_len-1

The forward math follows sglang-jax ``glm5_moe.py`` (absorbed-MQA MLA,
sigmoid noaux-tc router, shared expert, first-k dense layers).  The DSA
indexer is reproduced faithfully to that snapshot: computed (optionally)
and *discarded* — dense attention is what actually runs there today.
"""

import numpy as np
import nki

from ..kernels import (add_kernel, gated_mlp_kernel, linear_kernel,
                       mla_attention_kernel, moe_router_kernel,
                       rmsnorm_kernel, rope_halfsplit_kernel)
from .config import Glm5Config
from .kv_cache import LatentKVCache
from .weights import rope_tables


def _sim(kernel):
    return nki.simulate(kernel)


class Glm5MoeNki:
    def __init__(self, cfg: Glm5Config, weights, max_seq: int = 256):
        """``weights`` must be the runtime set from ``absorb_and_fold``."""
        self.cfg = cfg
        self.w = weights
        self.cache = LatentKVCache(cfg.num_hidden_layers, max_seq,
                                   cfg.latent_dim)

        self.linear = _sim(linear_kernel)
        self.rmsnorm = _sim(rmsnorm_kernel)
        self.add = _sim(add_kernel)
        self.gated_mlp = _sim(gated_mlp_kernel)
        self.rope = _sim(rope_halfsplit_kernel)
        self.attention = _sim(mla_attention_kernel)
        self.router = _sim(moe_router_kernel)

    # ------------------------------------------------------------------ #
    # attention                                                          #
    # ------------------------------------------------------------------ #
    def _attn(self, li: int, x: np.ndarray, positions: np.ndarray):
        cfg, lw = self.cfg, self.w["layers"][li]
        T = x.shape[0]
        H = cfg.num_attention_heads
        nope, rope_d = cfg.qk_nope_head_dim, cfg.qk_rope_head_dim

        # --- query low-rank path: q_a -> norm -> q_b -> [T, H, 256]
        q_a = self.linear(x, lw["q_a_proj"])
        q_a = self.rmsnorm(q_a, lw["q_a_layernorm"], eps=cfg.rms_norm_eps)
        q = self.linear(q_a, lw["q_b_proj"]).reshape(T, H, cfg.qk_head_dim)

        # --- DSA indexer: faithful to the sglang-jax snapshot, which
        #     computes candidate token ids and DISCARDS them (attention
        #     below is dense).  See model/indexer.py for status.
        if cfg.use_indexer and "indexer" in lw:
            from .indexer import indexer_topk
            _ = indexer_topk(cfg, lw["indexer"], x, q_a, positions)

        # --- fused latent KV path: one projection yields [c_kv | k_rope]
        latent = self.linear(x, lw["kv_a_proj"])
        c_kv = self.rmsnorm(
            np.ascontiguousarray(latent[:, :cfg.kv_lora_rank]),
            lw["kv_a_layernorm"], eps=cfg.rms_norm_eps)
        k_rope = np.ascontiguousarray(latent[:, cfg.kv_lora_rank:])

        # --- rotary on the rope slices (half-split kernel; interleaved
        #     semantics recovered via the load-time weight fold)
        cos, sin = rope_tables(cfg, positions)
        q_rope = np.ascontiguousarray(q[:, :, nope:]).reshape(T, H * rope_d)
        q_rope = self.rope(q_rope, cos, sin, n_heads=H).reshape(T, H, rope_d)
        k_rope = self.rope(k_rope, cos, sin, n_heads=1)

        # --- absorb: q_nope -> latent space, per head (w_uk[h]: [nope, L])
        q_full = np.empty((H, T, cfg.latent_dim), np.float32)
        for h in range(H):
            q_full[h, :, :cfg.kv_lora_rank] = self.linear(
                np.ascontiguousarray(q[:, h, :nope]), lw["w_uk"][h])
            q_full[h, :, cfg.kv_lora_rank:] = q_rope[:, h]

        # --- append this step's latents, run MQA over the whole cache
        kv_view = self.cache.append(li, np.concatenate([c_kv, k_rope], 1))
        S = kv_view.shape[0]
        attn = self.attention(q_full, np.ascontiguousarray(kv_view),
                              scale=cfg.attn_scale, q_offset=S - T,
                              v_dim=cfg.kv_lora_rank)

        # --- un-absorb values per head and merge heads
        o = np.empty((T, H * cfg.v_head_dim), np.float32)
        for h in range(H):
            o[:, h * cfg.v_head_dim:(h + 1) * cfg.v_head_dim] = \
                self.linear(np.ascontiguousarray(attn[h]), lw["w_uv"][h])

        return self.linear(o, lw["o_proj"])

    # ------------------------------------------------------------------ #
    # MoE                                                                #
    # ------------------------------------------------------------------ #
    def _moe(self, li: int, x: np.ndarray):
        cfg, lw = self.cfg, self.w["layers"][li]
        T = x.shape[0]
        k = cfg.num_experts_per_tok

        # device: sigmoid scores + biased top-8 ids
        scores, top8 = self.router(x, lw["moe_gate"], lw["moe_gate_bias"])
        top_ids = top8[:, :k].astype(np.int64)               # [T, k]

        # host: weights from UNbiased scores, renorm, scale (noaux_tc)
        tw = np.take_along_axis(scores, top_ids, axis=1)      # [T, k]
        if cfg.norm_topk_prob:
            tw = tw / tw.sum(-1, keepdims=True)
        tw = tw * cfg.routed_scaling_factor

        # host dispatch: group token rows by expert, one FFN kernel call
        # per active expert (an EP-style "grouped GEMM" would batch these)
        out = np.zeros_like(x)
        flat_e = top_ids.ravel()
        flat_t = np.repeat(np.arange(T), k)
        flat_w = tw.ravel()
        for e in np.unique(flat_e):
            sel = flat_e == e
            rows = flat_t[sel]
            ew = lw["experts"][e]
            y = self.gated_mlp(np.ascontiguousarray(x[rows]),
                               ew["gate_proj"], ew["up_proj"],
                               ew["down_proj"])
            np.add.at(out, rows, y * flat_w[sel][:, None])

        sw = lw["shared_expert"]
        shared = self.gated_mlp(x, sw["gate_proj"], sw["up_proj"],
                                sw["down_proj"])
        return self.add(out, shared)

    # ------------------------------------------------------------------ #
    # transformer                                                        #
    # ------------------------------------------------------------------ #
    def _forward(self, token_ids: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        T = len(token_ids)
        positions = self.cache.seq_len + np.arange(T)

        h = self.w["embed"][token_ids].astype(np.float32)     # host gather

        for li in range(cfg.num_hidden_layers):
            lw = self.w["layers"][li]
            hn = self.rmsnorm(h, lw["input_layernorm"], eps=cfg.rms_norm_eps)
            h = self.add(h, self._attn(li, hn, positions))

            hn = self.rmsnorm(h, lw["post_attention_layernorm"],
                              eps=cfg.rms_norm_eps)
            if cfg.moe_layer(li):
                ff = self._moe(li, hn)
            else:
                m = lw["mlp"]
                ff = self.gated_mlp(hn, m["gate_proj"], m["up_proj"],
                                    m["down_proj"])
            h = self.add(h, ff)

        self.cache.commit(T)
        h = self.rmsnorm(h, self.w["final_norm"], eps=cfg.rms_norm_eps)
        return self.linear(h, self.w["lm_head"])              # [T, vocab]

    # ------------------------------------------------------------------ #
    # serving entry points                                               #
    # ------------------------------------------------------------------ #
    def prefill(self, prompt_ids) -> np.ndarray:
        """Process the whole prompt; return logits for every position."""
        return self._forward(np.asarray(prompt_ids, np.int64))

    def decode(self, token_id: int) -> np.ndarray:
        """Process one new token against the cache; return its logits."""
        return self._forward(np.asarray([token_id], np.int64))[0]

    def generate(self, prompt_ids, max_new_tokens: int):
        """Greedy decoding loop: one prefill, then decode steps."""
        logits = self.prefill(prompt_ids)
        out = [int(logits[-1].argmax())]
        for _ in range(max_new_tokens - 1):
            out.append(int(self.decode(out[-1]).argmax()))
        return out
