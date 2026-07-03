"""
GLM-5.2 model configuration.

The ``glm5_2`` preset mirrors the public checkpoint config
(https://huggingface.co/zai-org/GLM-5.2, config.json, model_type
"glm_moe_dsa") and the constants hard-coded in sglang-jax's
``glm5_moe.py``.  The ``tiny`` preset keeps every architectural feature
(MLA, dense-then-MoE layers, sigmoid router with correction bias, shared
expert) at sizes small enough to run end-to-end in the NKI simulator.
"""

from dataclasses import dataclass, field


@dataclass
class Glm5Config:
    # transformer
    vocab_size: int = 154880
    hidden_size: int = 6144
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False

    # MLA attention (values baked into sglang-jax Glm5Attention)
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256

    # rotary
    rope_theta: float = 8_000_000.0
    max_position_embeddings: int = 1_048_576

    # dense layers (first_k_dense_replace) use this FFN width
    intermediate_size: int = 12288
    first_k_dense_replace: int = 3

    # MoE
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 2048
    n_shared_experts: int = 1
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    scoring_func: str = "sigmoid"      # noaux_tc selection w/ correction bias
    n_group: int = 1                   # GLM-5.2 does not use grouped routing
    topk_group: int = 1

    # DSA sparse-attention indexer (present in the checkpoint; the
    # sglang-jax snapshot computes a stub and discards its output, so it is
    # modeled but disabled by default here — see README).
    index_head_dim: int = 128
    index_n_heads: int = 32
    index_topk: int = 2048
    use_indexer: bool = False

    # Not modeled: num_nextn_predict_layers=1 (MTP speculative head).

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def latent_dim(self) -> int:
        """Per-token KV-cache width: compressed KV + rotary key."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def attn_scale(self) -> float:
        # sglang-jax hardcodes 256 ** -0.5 == qk_head_dim ** -0.5
        return self.qk_head_dim ** -0.5

    def moe_layer(self, layer_idx: int) -> bool:
        return layer_idx >= self.first_k_dense_replace


def glm5_2() -> Glm5Config:
    """Full-size GLM-5.2 (for shape math / cost modeling, not simulation)."""
    return Glm5Config()


def tiny(seed_features: bool = True) -> Glm5Config:
    """Simulator-friendly config with every architectural feature intact."""
    return Glm5Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,          # layer 0 dense, layer 1 MoE
        num_attention_heads=2,
        q_lora_rank=48,
        kv_lora_rank=32,
        qk_nope_head_dim=24,
        qk_rope_head_dim=16,
        v_head_dim=24,
        rope_theta=10_000.0,
        max_position_embeddings=256,
        intermediate_size=96,
        first_k_dense_replace=1,
        n_routed_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        n_shared_experts=1,
        index_head_dim=16,
        index_n_heads=2,
        index_topk=4,
    )
