"""
DSA (DeepSeek-style Sparse Attention) indexer — reproduced at the same
fidelity as the sglang-jax snapshot this project mirrors.

Status in the reference implementation (important context):
  * The GLM-5.2 checkpoint ships indexer weights and config
    (index_topk=2048, 32 index heads of dim 128, "full" indexer layers
    every 4th layer with "shared" layers reusing the previous selection).
  * The sglang-jax snapshot *builds and calls* the indexer, but takes
    top-1 as a placeholder and **discards the result** — attention itself
    is still dense MLA.  The indexer becomes load-bearing only once the
    attention kernel consumes the selected token set.

So this module is host-side NumPy, wired behind ``cfg.use_indexer``
(default off), and its output is likewise discarded by the runner.  It
exists so the full computation graph of the reference file is present and
testable; kernelizing it (Hadamard = one small matmul; scoring = one MQA
matmul; selection = iterated max8) is listed in the README roadmap.

Math per token t (mirroring GlmDsaIndexer.__call__):
  q = (q_lora @ wq_b)          -> [T, n_heads, index_head_dim]
  k = layernorm(x @ wk)        -> [T, index_head_dim]
  RoPE on the first rope_dim lanes of q and k (interleaved)
  q, k <- q @ H, k @ H         (scaled Hadamard mixing, H: [dim, dim])
  logits[t, h, s] = q[t,h] . k[s]
  gate = x @ weights_proj      -> [T, n_heads]
  scored = logits * head_dim^-0.5 * gate[:, :, None]
  ids = top-k over s           (reference: top-1 placeholder)
"""

import numpy as np

from .config import Glm5Config
from .reference import _rope_interleaved
from .weights import rope_tables


def hadamard(n: int) -> np.ndarray:
    if n == 1:
        return np.array([[1.0]], np.float32)
    h = hadamard(n // 2)
    return np.block([[h, h], [h, -h]]).astype(np.float32)


def init_indexer_weights(cfg: Glm5Config, rng, scale: float = 0.5):
    def lin(din, dout):
        return (rng.standard_normal((din, dout)) * scale
                / np.sqrt(din)).astype(np.float32)
    d = cfg.index_head_dim
    return {
        "wq_b": lin(cfg.q_lora_rank, cfg.index_n_heads * d),
        "wk": lin(cfg.hidden_size, d),
        "k_norm_w": np.ones((d,), np.float32),
        "k_norm_b": np.zeros((d,), np.float32),
        "weights_proj": lin(cfg.hidden_size, cfg.index_n_heads),
    }


def indexer_topk(cfg: Glm5Config, iw, hidden, q_lora, positions, topk=1):
    """Return [T, n_heads, topk] candidate token indices (then discarded
    by the caller, faithfully to the reference snapshot)."""
    T = hidden.shape[0]
    nh, d = cfg.index_n_heads, cfg.index_head_dim

    q = (q_lora @ iw["wq_b"]).reshape(T, nh, d)
    k = hidden @ iw["wk"]
    # GlmNorm: mean/var layernorm with bias (not RMSNorm)
    k = (k - k.mean(-1, keepdims=True)) / np.sqrt(
        k.var(-1, keepdims=True) + 1e-5)
    k = k * iw["k_norm_w"] + iw["k_norm_b"]

    rope_d = min(cfg.qk_rope_head_dim, d)  # 64 lanes at full size
    cos, sin = rope_tables(cfg, positions)
    cos, sin = cos[:, : rope_d // 2], sin[:, : rope_d // 2]
    q[:, :, :rope_d] = _rope_interleaved(q[:, :, :rope_d],
                                         cos[:, None], sin[:, None])
    k[:, :rope_d] = _rope_interleaved(k[:, :rope_d], cos, sin)

    hm = hadamard(d) * d ** -0.5
    q, k = q @ hm, k @ hm

    gate = hidden @ iw["weights_proj"]                     # [T, nh]
    logits = np.einsum("thd,sd->ths", q, k) * d ** -0.5
    logits = logits * gate[:, :, None]

    return np.argsort(-logits, axis=-1)[..., :topk]
