# GLM-5.2 MoE inference in NKI

A from-scratch, correctness-first reimplementation of the **GLM-5.2 MoE inference
path** using the [Neuron Kernel Interface (NKI)](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/nki/).
It reproduces the architecture of the public sglang-jax model
[`glm5_moe.py`](https://github.com/sgl-project/sglang-jax/blob/ada34734adb62810abb9d065a2787ba2bddbcbc0/python/sgl_jax/srt/models/glm5_moe.py)
— Multi-head Latent Attention (MLA) with weight absorption, sigmoid grouped
top-k MoE routing, SwiGLU experts, and a dense-then-MoE layer schedule — on a
**scaled proxy** small enough to run and validate entirely on CPU through the
NKI simulator.

The guiding principle is *architecture fidelity, not parameter count*: every
load-bearing constant (the MLA head dims, the LoRA ranks, the routing math, the
RoPE convention) matches GLM-5.2; only the model *size* (layers / experts /
hidden / vocab) is scaled down so it fits on a laptop and iterates in seconds.

## What's here

| File | Role |
|------|------|
| `config.py`      | `Glm5Config` — faithful MLA dims + scaled-proxy shape |
| `weights.py`     | Random weight construction + the two load-time fusions (MLA absorption, per-head projections) |
| `reference.py`   | Pure-numpy reference for **every** component and the full model — the correctness oracle |
| `nki_kernels.py` | The NKI kernels (linear, RMSNorm, RoPE, MLA attention, SwiGLU pieces, router, softcap) |
| `model.py`       | `Glm5Engine` — assembles the kernels into decoder layers, a latent KV cache, and prefill/decode/generate |
| `test_glm5_moe.py` | Kernel-vs-numpy tests + end-to-end model/equivalence tests |
| `demo.py`        | Runnable end-to-end generation demo |

## Quick start

```bash
# from the repo root
python -m contributed.glm5_moe.demo            # prefill + KV-cache decode, on the simulator
python -m pytest contributed/glm5_moe -q       # 22 tests, ~5s, CPU only
```

No Neuron device is required: kernels run through `nki.simulate`. On a
Trainium/Inferentia instance the same `@nki.jit` kernels run natively — swap the
`run()` helper in `nki_kernels.py` from `nki.simulate(kernel)` to a direct call
(or `nki.baremetal`).

## Architecture, and how it maps to the kernels

Each decoder layer is pre-norm:
`x → RMSNorm → MLA attention → +residual → RMSNorm → MLP/MoE → +residual`.

### MLA attention (the interesting part)

GLM-5.2 uses DeepSeek-V3-style **Multi-head Latent Attention**, not GQA. Dims are
fixed: `qk_nope=192`, `qk_rope=64` (so `qk_head=256`), `v=256`,
`kv_lora_rank=512`, `q_lora_rank=2048`.

* **Query path**: `q_a_proj` compresses hidden→2048, RMSNorm, `q_b_proj` expands
  to per-head 256-dim queries, split into a 192-dim "nope" part and a 64-dim
  RoPE part.
* **KV path**: `kv_a_proj_with_mqa` produces a 512-dim compressed latent + a
  64-dim rope key; the latent is RMSNorm'd.
* **Weight absorption** (`use_absorbed=True`, the default): `kv_b_proj` is split
  at load time into `w_uk` and `w_uv`. At runtime `q_nope` is projected through
  `w_uk` into the 512-dim latent space and attention runs as **MQA with a single
  KV head** over the `(512 latent + 64 rope) = 576`-wide vector; the output is
  projected back through `w_uv`. This is why the **KV cache stores only 576
  values per token per layer** with one KV head, instead of `num_heads × 256` K
  and V — the single most important thing to preserve, and it is preserved here
  exactly (`Glm5Engine._attention`).

The non-absorbed MHA form is also implemented in `reference.py`
(`attention_mha`) and `test_mha_mqa_equivalence` proves the two are numerically
identical — the absorption is a refactor, not an approximation.

RoPE is **partial** (only the 64-dim rope slice) and **GPT-J / non-neox**
(interleaved even/odd lanes), matching sglang-jax
`apply_rotary_emb(is_neox_style=False)`. The `rope_kernel` implements the
interleaved rotation as `x*cos + (x @ rotate)*sin` where `rotate` is a fixed
permutation-with-sign matrix, so it needs no strided slicing.

> The DSA sparse-attention indexer in the reference model is computed and
> discarded in that snapshot (it runs dense MLA), so it is intentionally omitted
> here — see the "IndexShare / indexer" note in the source model.

### MoE routing and experts

* **Router**: fp32 GEMM + **sigmoid** scoring (`GateLogit`) with an expert
  correction bias.
* **Grouped top-k** (`biased_grouped_topk`): add the correction bias, score each
  expert group by the sum of its top-2 experts, keep the `topk_group` best
  groups, then take the global top-k *among the surviving experts*. The routing
  weights are the **sigmoid scores without the bias**, renormalized and scaled by
  `routed_scaling_factor`. This matches DeepSeek-style node-limited routing in
  sglang-jax `gate.py`.
* **Experts**: each is a SwiGLU MLP (`down(silu(gate(x)) · up(x))`). The engine
  groups tokens by expert to batch the GEMMs, then combines with the routing
  weights (`scaled_weighted_sum_kernel`).
* **Shared expert**: an always-on SwiGLU MLP added to the routed output.

The first `first_k_dense_replace` layers use a plain dense SwiGLU MLP instead of
MoE.

### Component → kernel map

| GLM-5.2 component | NKI kernel(s) |
|---|---|
| all projections (q/kv a·b, o_proj, gate/up/down, lm_head) | `linear_kernel` (tiled `nc_matmul`, internal activation transpose) |
| RMSNorm (input/post-attn/final, q_a/kv_a norms) | `rmsnorm_kernel` |
| partial interleaved RoPE | `rope_kernel` |
| absorbed MLA attention (prefill causal + decode) | `mla_attention_kernel` |
| SwiGLU (dense MLP, experts, shared expert) | `linear_kernel` ×3 + `silu_mul_kernel` |
| router | `linear_kernel` + `sigmoid_kernel` (grouped top-k on host) |
| routed-expert combine | `scaled_weighted_sum_kernel` |
| residual adds | `add_kernel` |
| logit soft-cap | `tanh_softcap_kernel` |
| embedding gather | host (numpy) — a DMA gather, not a compute kernel |

## Prefill vs decode

The engine exposes both paths against the same latent KV cache:

* **Prefill** (`prefill`): `T` prompt tokens at once, causal mask; the latent for
  every token is written to the pool. Compute-bound (big matmuls dominate).
* **Decode** (`decode_step`): one new token per step; its query attends to the
  full cached latent for the sequence (all-visible mask). Memory-bandwidth-bound
  in production (streaming the cache + weights).

`test_kv_cache_decode_equivalence` checks that a decode step with the cache
equals a full prefill of the extended sequence, and
`test_engine_generate_matches_reference` checks that greedy generation is
bit-identical to reference greedy decode.

## Correctness

Every NKI kernel is validated against a numpy reference, and the assembled engine
reproduces the pure-numpy full-model forward to ~1e-5 (fp32 rounding), with
identical argmax/token sequences. Run `python -m pytest contributed/glm5_moe -q`.

## Scope and next steps

This is the "vertical slice": a thin, correct, end-to-end path. Deliberately left
as follow-ups (and good exercises):

* **Kernel fusion** — fuse gate+up+down into one MLP kernel, RMSNorm into the
  following GEMM, and a single flash-style attention CTE/TKG kernel (this version
  materializes the full score matrix, so attention is capped at `Tk ≤ 512`).
* **Paged KV cache** and continuous batching in a host scheduler.
* **Expert / tensor parallelism** via `nki.collectives` across NeuronCores.
* **bf16 execution** (the reference and kernels run fp32 for an unambiguous
  oracle; production runs bf16 with an fp32 router).
* The **DSA sparse indexer** and quantized (FP8) checkpoints.
