"""Configuration for the GLM-5.2 MoE inference reimplementation.

The architecture (MLA attention dims, sigmoid grouped-top-k routing, SwiGLU
experts, dense-then-MoE layer schedule) mirrors the public sglang-jax model at
``python/sgl_jax/srt/models/glm5_moe.py`` (commit ada34734).  The *shape* of the
model - number of layers, experts, hidden size, vocab - is deliberately scaled
down so the whole thing fits in the NKI CPU simulator and iterates quickly,
while every architecture-defining constant (the MLA head dims, the LoRA ranks,
the routing math) is kept faithful.  This is the "scaled proxy" strategy from
the project plan: architecture fidelity, not parameter count, is what we learn.

Nothing here is Neuron-specific; it is a plain dataclass shared by the numpy
reference (``reference.py``) and the NKI engine (``model.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Glm5Config:
    """GLM-5.2-style model configuration.

    The MLA block dims below are the ones hardcoded in the sglang-jax
    ``Glm5Attention``.  They are the load-bearing part of the architecture and
    are kept exactly; treat them as fixed unless you are matching a different
    released checkpoint.
    """

    # ---- MLA attention dims (kept faithful to GLM-5.2) --------------------
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    kv_lora_rank: int = 512
    q_lora_rank: int = 2048

    # ---- scaled-proxy model shape ----------------------------------------
    hidden_size: int = 512
    num_attention_heads: int = 4
    num_hidden_layers: int = 4
    vocab_size: int = 1024
    max_position_embeddings: int = 512

    # dense (SwiGLU) MLP used by the first ``first_k_dense_replace`` layers
    intermediate_size: int = 1024
    first_k_dense_replace: int = 1

    # ---- MoE routing ------------------------------------------------------
    n_routed_experts: int = 8
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 384
    n_shared_experts: int = 1
    n_group: int = 4
    topk_group: int = 2
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"  # GLM-5.2 uses sigmoid + correction bias

    # ---- norms / rope / logits -------------------------------------------
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    final_logit_softcapping: float | None = None
    tie_word_embeddings: bool = False

    # ---- derived ----------------------------------------------------------
    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim  # 256

    @property
    def latent_dim(self) -> int:
        """Per-token cached width in the absorbed path: latent + rope key."""
        return self.kv_lora_rank + self.qk_rope_head_dim  # 576

    @property
    def scaling(self) -> float:
        # sglang-jax: self.scaling = 256 ** -0.5  (== qk_head_dim ** -0.5)
        return self.qk_head_dim ** -0.5

    def is_moe_layer(self, layer_id: int) -> bool:
        return layer_id >= self.first_k_dense_replace

    def __post_init__(self):
        assert self.qk_head_dim == 256, "GLM-5.2 MLA uses a 256-dim qk head"
        assert self.n_routed_experts % self.n_group == 0, (
            "experts must divide evenly into groups"
        )
        assert self.topk_group <= self.n_group
        assert self.num_experts_per_tok <= self.n_routed_experts
        assert self.qk_rope_head_dim % 2 == 0, "RoPE needs an even rotary dim"


def tiny_config(**overrides) -> Glm5Config:
    """An extra-small config for fast simulator tests."""
    base = dict(
        hidden_size=256,
        num_attention_heads=2,
        num_hidden_layers=2,
        vocab_size=256,
        intermediate_size=512,
        first_k_dense_replace=1,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=192,
        n_shared_experts=1,
        n_group=2,
        topk_group=1,
        max_position_embeddings=128,
    )
    base.update(overrides)
    return Glm5Config(**base)
