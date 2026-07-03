"""
Latent KV cache for MLA decode.

The whole point of MLA: instead of per-head K and V
(2 * H * head_dim floats/token/layer — 32 KB/token/layer in bf16 for
GLM-5.2), each token caches ONE fused latent vector

    [ c_kv (kv_lora_rank=512) | rotated k_rope (64) ]  = 576 values

shared by all 64 heads (~1.1 KB/token/layer in bf16): a ~28x reduction,
which is what makes million-token contexts and large decode batches fit
in HBM.

This educational cache is a contiguous [layers, max_seq, latent] buffer
for a single sequence.  Production servers replace "contiguous per
sequence" with a paged/token pool (sglang's token_to_kv_pool +
radix-tree prefix sharing); the indexing logic there changes, the cached
*contents* do not.  See the README.
"""

import numpy as np


class LatentKVCache:
    def __init__(self, num_layers: int, max_seq: int, latent_dim: int):
        self.buf = np.zeros((num_layers, max_seq, latent_dim), np.float32)
        self.seq_len = 0  # tokens fully appended across all layers

    def append(self, layer_idx: int, latent: np.ndarray) -> np.ndarray:
        """Write new tokens' latents for one layer; return the view of the
        whole valid cache for that layer (the attention kernel's K/V input).
        """
        t = latent.shape[0]
        start = self.seq_len
        self.buf[layer_idx, start:start + t] = latent
        return self.buf[layer_idx, :start + t]

    def commit(self, t: int):
        """Advance the sequence pointer after all layers processed t tokens."""
        self.seq_len += t
