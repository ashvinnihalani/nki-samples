# GLM-5.2 MoE Inference on AWS Neuron / NKI — an Educational Reimplementation

A graduate-systems-class reimplementation of the **GLM-5.2 MoE inference
path** for AWS Neuron, built from two public sources only:

* the sglang-jax model file
  [`glm5_moe.py` @ ada34734](https://github.com/sgl-project/sglang-jax/blob/ada34734adb62810abb9d065a2787ba2bddbcbc0/python/sgl_jax/srt/models/glm5_moe.py)
* the public checkpoint config
  [`zai-org/GLM-5.2` config.json](https://huggingface.co/zai-org/GLM-5.2)
* the [NKI API reference](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/index.html)

Everything numerically heavy runs as **NKI kernels** (verified in the NKI
CPU simulator, no hardware required); a thin NumPy host layer plays the
role of the serving engine (layer loop, KV-cache bookkeeping, expert
dispatch, sampling).

```
kernels/               NKI kernels (@nki.jit, run via nki.simulate or compile)
  common.py            reusable trace-time tile helpers (tiled GEMM, RMSNorm, ...)
  basic.py             linear, rmsnorm, residual add, gated-SiLU MLP, RoPE
  mla_attention.py     absorbed-MQA MLA attention (prefill + decode, causal)
  moe.py               sigmoid router + correction bias + hardware top-8
model/
  config.py            GLM-5.2 full config + simulator-sized `tiny` preset
  weights.py           init, MLA weight absorption, RoPE lane folding
  kv_cache.py          latent KV cache (the 576-float/token/layer trick)
  model.py             the runner: prefill / decode / generate
  reference.py         independent pure-NumPy reference (for parity tests)
  indexer.py           DSA sparse-attention indexer stub (see §1.6)
tests/
  test_kernels.py      per-kernel parity vs NumPy
  test_model.py        end-to-end: NKI model == reference; decode == prefill
```

Run the tests (CPU only):

```bash
pip install --extra-index-url https://pip.repos.neuron.amazonaws.com "nki==0.3.0*" pytest
python -m pytest contributed/glm5_moe_nki/tests -q
```

---

## 1. Technical rundown of the sglang-jax implementation

### 1.1 What GLM-5.2 actually is

From the public config (facts, not guesses): a 78-layer decoder,
hidden size 6144, vocab 154,880. Layers 0–2 are **dense** FFN layers
(`first_k_dense_replace=3`); layers 3–77 are **MoE** layers with 256
routed experts (top-8 per token, sigmoid scoring, `noaux_tc` selection,
`routed_scaling_factor=2.5`) plus **1 shared expert** that every token
uses. Attention is **MLA** (Multi-head Latent Attention, DeepSeek-V3
style) with 64 heads and asymmetric dims: per-head query/key = 192
"nope" + 64 rotary = 256; value = 256; queries are low-rank
(`q_lora_rank=2048`), K/V are compressed to a **512-dim latent** per
token (`kv_lora_rank=512`). RoPE is interleaved-pair style with
θ = 8,000,000 and a 1M-token max context. The checkpoint also ships a
**DSA sparse-attention indexer** (32 index heads × 128 dims,
`index_topk=2048`) and **1 MTP layer** (`num_nextn_predict_layers=1`)
for speculative decoding.

### 1.2 Model architecture flow (as the code executes it)

```
input_ids ─► Embed (vocab-parallel gather)
   │
   ▼   × 78 decoder layers
┌────────────────────────────────────────────────────────────────┐
│ residual = h;   h = RMSNorm(h)                 input_layernorm │
│                                                                │
│ MLA attention:                                                 │
│   q_a = h @ W_qa (6144→2048); RMSNorm                          │
│   q   = q_a @ W_qb (2048→64·256) → per head [192 nope|64 rope] │
│   lat = h @ W_kva (6144→512+64) = [c_kv | k_rope]              │
│   c_kv = RMSNorm(c_kv);  RoPE(q_rope, k_rope)                  │
│   (DSA indexer computed from q_a & h — output DISCARDED)       │
│   absorbed path: ql[h] = q_nope[h] @ W_uk[h]  (192→512)        │
│   MQA over latent cache: softmax(q_full·latᵀ·256^-½)·lat[:512] │
│   out[h] = attn[h] @ W_uv[h] (512→256);  o_proj (64·256→6144)  │
│                                                                │
│ h += residual;  residual = h;  h = RMSNorm(h)   post_attn_norm │
│                                                                │
│ FFN:                                                           │
│   layer < 3:  dense SwiGLU MLP (6144→12288→6144)               │
│   layer ≥ 3:  sigmoid router (fp32) + e_score_correction_bias  │
│               → top-8 of 256 experts (noaux_tc)                │
│               weights = unbiased scores, renormalized, × 2.5   │
│               routed experts: SwiGLU 6144→2048→6144 each       │
│               + shared expert (always on) → sum                │
│ h += residual                                                  │
└────────────────────────────────────────────────────────────────┘
   ▼
final RMSNorm ─► LM head (154,880-way logits, fp32, not tied)
```

Notes pinned to the source:

* **Residual handling**: the JAX code threads `residual` through layers
  and adds lazily (`hidden += residual` at the top of the next layer).
  That's an artifact of fused add+norm kernels; it is numerically the
  standard pre-norm `h = h + attn(norm(h)); h = h + ffn(norm(h))`, which
  is what this repo implements directly.
* **Two attention forms, one function**: `_forward_mha` materializes
  per-head K/V via `kv_b_proj` (the "unabsorbed" form); `_forward_mqa`
  uses absorbed `w_uk`/`w_uv` (created from `kv_b_proj` in
  `post_load_weights`, after which `kv_b_proj` is deleted). GLM-5 runs
  with `use_absorbed=True`. Our tests exploit the equivalence: the NKI
  model runs absorbed, the NumPy reference runs unabsorbed, and logits
  must match.
* **`q_norm`/`k_norm` are constructed but never applied** in this
  snapshot's `__call__` — dead code as of that commit. We follow the
  executed path (no qk-norm).
* **Router precision**: the gate runs in fp32 (`moe_router_dtype:
  float32`) while the trunk is bf16 — routing decisions are
  discreteness-sensitive, so this is worth preserving on Neuron too.

### 1.3 Prefill vs decode

Both phases execute *the same layer code*; only the batch geometry
changes (`ForwardBatch` carries the mode):

* **Prefill** processes all T prompt tokens at once: every matmul has a
  large M dimension, attention is causal T×T (plus any cached prefix),
  and each layer appends T latent rows to the KV cache. Compute-bound:
  the 6144×2048-per-expert GEMMs and the attention score matrix dominate.
  Arithmetic intensity is high; the systolic array stays busy.
* **Decode** processes 1 token per sequence per step: every projection
  is a matrix–*vector* product and attention is one query row against S
  cached latents. Memory-bandwidth-bound: each step must stream all
  active expert weights (top-8 of 256 + shared, per layer) and the whole
  latent cache past the compute units to produce one token. This is why
  MoE serving lives or dies on batching — with B concurrent sequences the
  same weight traffic serves B tokens.
* In this repo: `prefill(ids)` and `decode(id)` call one `_forward`;
  the attention kernel takes `q_offset` so a decode step is literally a
  T=1 prefill against the existing cache. Chunked prefill falls out for
  free (tested: prefill 8 tokens, then decode one-by-one, logits match a
  full prefill bit-for-bit within fp32 tolerance).

### 1.4 KV cache: what MLA changes

In sglang-jax, `RadixAttention` + `token_to_kv_pool` implement a paged,
radix-tree-shared token pool; the model returns per-layer `kv_fused`
tensors that the engine writes into the pool. Because GLM-5.2 is MLA,
what's cached per token per layer is **one 576-wide fused latent**
`[c_kv(512) | rotated k_rope(64)]` with `num_kv_heads=1` — not 64 heads
× (256 K + 256 V). That's ~28× less cache than an equivalent MHA model:
1.15 KB vs 32 KB per token-layer in bf16. Over 78 layers, a 128K-token
context costs ~11.5 GB — large but feasible; the MHA equivalent (~320 GB)
would be impossible. This is the single most important architectural
fact for a serving implementation.

Also note *what is not cached*: V is never stored separately — the value
vectors are the first 512 lanes of the same latent, un-projected per head
only after attention (`w_uv`). And the rope part is cached *already
rotated*, so cache entries are position-committed (fine, since a token's
position never changes; radix prefix sharing still works because shared
prefixes share positions).

This repo's `LatentKVCache` is the same idea minus paging: a contiguous
`[layers, max_seq, 576]` buffer with an append pointer. The invariant
that matters (decode-over-cache ≡ full recompute) is what
`test_decode_matches_prefill` pins down.

### 1.5 JAX/XLA-specific vs model-architecture-specific

You are reimplementing the *architecture*, not the framework. Sorting the
reference file into those two buckets:

| Architecture (must reproduce) | JAX/XLA machinery (replace with Neuron equivalents) |
|---|---|
| MLA dims (2048/512/192/64/256), absorption math, 256^-½ scale | `nnx.Module`/`flax` parameter plumbing |
| Fused latent KV layout `[c_kv \| k_rope]`, 1 KV head | `jax.sharding`, `PartitionSpec`, mesh axes (`"tensor"`, `"expert"`, `"data"`) |
| Interleaved RoPE, θ=8e6, applied to 64 of 256 lanes | `jax.lax.dot_general` dimension-number gymnastics |
| RMSNorm everywhere (+fp32 router) | `Glm5MLP.post_load_weights` fused/padded `w_gu` weight repacking (a TPU-kernel-shape hack; `b_inter`/`b_seq` block-size selection) |
| Sigmoid router + bias-corrected top-8, weights from unbiased scores, renorm, ×2.5 | `EPMoE`/`FusedEPMoE` backends, `ExpertLocationMetadata` (EPLB expert re-placement) |
| Shared expert added to routed output | `jax.lax.reshape` with `out_sharding` (SPMD-safe reshapes) |
| First-3-dense-layer schedule | `LogitsProcessor`/`LogitsMetadata` batching details |
| DSA indexer graph (see §1.6) | weight-mapping/safetensors loader scaffolding, FP8 block-scale handling |

The sharding annotations *do* carry architectural information worth
reading once: attention heads shard on the tensor axis (MLA absorbed
weights `w_uk`/`w_uv` are `(None, "tensor", None)`), experts shard on an
expert axis (EP), and the latent cache is replicated per head (it's MQA).
Your Neuron mapping will make the same choices with different tools
(replica groups / collectives), but the *decisions* transfer.

### 1.6 The DSA indexer — inference vs speculation

Facts: the checkpoint ships indexer weights; config says `index_topk=2048`
with "full" indexer layers every 4th layer and "shared" layers reusing
the previous full layer's selection (`indexer_types`); the sglang-jax
snapshot builds the indexer, computes a **top-1 placeholder**, and
**discards the output** — attention is dense MLA. So as of that commit
the indexer is scaffolding for future sparse attention, not a working
feature. We reproduce exactly that: `model/indexer.py` implements the
math (LN'd key, partial interleaved RoPE, scaled Hadamard mixing,
gate-weighted dot-product scores, top-k), the runner calls it behind
`use_indexer` and throws the result away, and a test proves it's inert.
Speculation (flagged as such): production GLM-5.2 serving presumably uses
the indexer to cut the 1M-context attention to 2048 selected tokens per
query; wiring that in would replace the dense score pass with a
gather-then-attend over selected cache rows.

### 1.7 What to reproduce first (ordered by leverage)

1. **Tiled GEMM** (`emit_linear`) — everything is this.
2. **RMSNorm** — cheap, used 4×/layer, teaches free-axis reductions.
3. **MLA attention with the latent cache** — the architectural heart;
   absorbed decode form + causal prefill in one kernel.
4. **Gated-SiLU MLP** — dense layers, shared expert, and (on gathered
   rows) every routed expert: one kernel, three uses.
5. **Router top-8** — small FLOPs, big correctness surface (bias used
   for selection but not weighting; renorm; ×2.5).
6. RoPE, embedding gather, LM head — straightforward once 1–5 work.
7. Only then: paging, batching, EP/TP distribution, indexer, MTP.

---

## 2. NKI in one page

NKI (Neuron Kernel Interface) is a Python-embedded, tile-based kernel
language — Neuron's analogue of Triton — that compiles to bare-metal
NeuronCore instructions. You write a Python function over **tiles**,
decorate it `@nki.jit`, and either simulate it on CPU (`nki.simulate`)
or run it on device inside PyTorch/JAX programs.

A NeuronCore (v2/v3) has four compute engines fed from an on-chip
scratchpad:

* **Tensor engine** — 128×128 systolic array: `nc_matmul`
  (`stationary.T @ moving`, contraction on the partition axis, results
  accumulate in fp32 into PSUM), also transposes.
* **Vector engine** — elementwise + free-axis reductions
  (`tensor_tensor`, `tensor_reduce`, `max8`, shuffles).
* **Scalar engine** — activations (`nisa.activation`: `op(scale·x+b)`
  fused on a PSUM read: exp, silu, sigmoid, rsqrt, ...).
* **GpSimd engine** — the odd stuff (iota, custom ops, gathers).

Memory levels:

* **HBM** (`nl.hbm` / `nl.shared_hbm` for kernel I/O, `nl.private_hbm`
  for scratch) — big, slow; all kernel inputs/outputs live here.
* **SBUF** (`nl.sbuf`) — ~24 MB software-managed scratchpad, organized as
  **128 partitions** × free bytes. *Every* on-chip tile's first dim is
  the partition dim, ≤ 128.
* **PSUM** (`nl.psum`) — small matmul accumulator (8 banks × 2 KB per
  partition; one bank = 512 fp32 lanes). `nc_matmul` writes/accumulates
  here in fp32; you drain it to SBUF (ideally through the scalar engine's
  fused activation) and DMA out.

The mental model: **choose which logical axis lands on the 128
partitions**, tile everything else along the free axis, and keep the
tensor engine fed while DMA (HBM↔SBUF) overlaps.

## 3. NKI cheatsheet (as used in this project, NKI 0.3.x API)

```python
import nki, nki.language as nl, nki.isa as nisa

@nki.jit
def kernel(x, w):                                   # args = HBM tensors
    out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)  # output
    ...
    return out                                      # tuples allowed

run = nki.simulate(kernel)                          # CPU numerical sim
y = run(np_x, np_w)                                 # numpy in/out
```

**Tiles & memory**
```python
t  = nl.ndarray((p, f), dtype=nl.float32, buffer=nl.sbuf)   # p ≤ 128
ps = nl.ndarray((p, f), dtype=nl.float32, buffer=nl.psum)   # f ≤ 512 fp32
nisa.dma_copy(dst=t, src=x[a:b, c:d])       # HBM slice ↔ SBUF (or nl.load/store)
nisa.memset(dst=t, value=0.0)
nisa.tensor_copy(dst=sbuf_t, src=ps)        # PSUM → SBUF drain (casts)
```

**Matmul (tensor engine)** — contraction along the *partition* axis:
```python
# out[M,N] += stationary[K,M].T @ moving[K,N];  K≤128, M≤128, N≤512
nisa.nc_matmul(dst=psum_tile, stationary=xT_tile, moving=w_tile)
# activations arrive [tokens, features] → transpose tiles on chip:
nisa.nc_transpose(dst=psum_kt, data=x_tile)   # [t,k] → [k,t], ≤128×128
```
Loop structure for `x[T,K] @ W[K,N]`: tile T by 128 (→ PSUM partitions),
N by 512 (→ one PSUM bank), K by 128 (→ accumulate in PSUM). See
`kernels/common.py::emit_linear`.

**Elementwise / reductions / activations**
```python
nisa.tensor_tensor(dst, data1=a, data2=b, op=nl.add)          # a ⊕ b
nisa.tensor_scalar(dst, data=a, op0=nl.multiply, operand0=s,  # s: scalar
                   op1=nl.add, operand1=c)                    # or [p,1] vector
nisa.tensor_reduce(dst, op=nl.add, data=t, axis=1, keepdims=True)  # free axis
# NB: reduce takes the *elementwise* op: nl.add / nl.maximum (not nl.max)
nisa.activation(dst, op=nl.exp, data=psum, scale=s)   # op(s·x+b), fused drain
y = nl.exp(t); nl.rsqrt(t); nl.softmax(t, axis=1)     # sugar versions
```

**The ops that made GLM-5 easy**
```python
nisa.max8(dst=v8, src=scores)                  # top-8 values per partition
nisa.nc_find_index8(dst=i8, data=scores, vals=v8)   # ...and their indices
nisa.affine_select(dst, pattern=[[-1, S]], channel_multiplier=1,
                   offset=q_off, cmp_op=nl.greater_equal,
                   on_true_tile=scores, on_false_value=-30000.0)
# keeps element (i, j) where q_off + i - j ≥ 0  → causal mask, no mask tensor
```

**Loops & grids**
```python
for i in range(n):            # static Python loop → fully unrolled at trace
for i in nl.affine_range(n):  # parallel-safe loop (no cross-iter deps)
for i in nl.sequential_range(n):  # keep order (e.g. K-accumulation phases)
nl.program_id(axis=0)         # SPMD grid coordinate when launching a grid
```
Rule of thumb: shapes must be known at trace time; Python `min()` against
loop bounds handles ragged edge tiles (this repo does that everywhere).

**Performance constraints to respect**
* partition dim ≤ 128 everywhere; PSUM tile ≤ 512 fp32 per partition.
* `nc_matmul` peaks when stationary is ~128×128 and moving free dim ~512;
  small decode matvecs underutilize the array → batch requests.
* PSUM banks are precious (8/partition): drain promptly, fuse the
  activation into the drain (`nisa.activation` on the scalar engine).
* DMA is the usual bottleneck: coalesce (load [128, big-free] slabs, not
  slivers), hoist reused tiles out of inner loops (weights, KV blocks),
  and let different engines' work overlap (the compiler schedules; avoid
  false dependencies).
* bf16/fp8 double/quadruple effective matmul throughput; accumulate fp32
  in PSUM (automatic).

## 4. GLM-5.2 component → NKI strategy map

| GLM-5.2 component | This repo | Production strategy on Neuron |
|---|---|---|
| Embedding lookup | host gather | DMA gather (`gather_flattened` / descriptor DMA); vocab-shard + all-gather under TP |
| RMSNorm (×4/layer + final) | `rmsnorm_kernel` | fuse residual-add + norm; keep stats fp32 (`nl.rms_norm` exists too) |
| All projections (q_a, q_b, kv_a, o, lm_head) | `linear_kernel` (tiled GEMM) | same loop nest + bf16/fp8, weight-stationary blocking, DMA prefetch |
| Interleaved RoPE | `rope_halfsplit_kernel` + load-time lane fold into `q_b/kv_a` weights | identical trick; or strided on-chip access if profitable |
| MLA absorption (w_uk/w_uv) | per-head `linear_kernel` | batched per-head GEMM in one kernel; done once per step, it's small |
| MLA attention + latent cache | `mla_attention_kernel` (naive-but-tiled, causal, offset) | FlashAttention-style online softmax (see `src/nki_samples/tutorials/attention_fwd_performance`), paged KV via dynamic DMA descriptors, one KV head shared by all query heads |
| Router (sigmoid+bias top-8) | `moe_router_kernel` (`max8`+`nc_find_index8`) | identical — the hardware instruction *is* top-8; keep fp32 |
| Expert FFNs (256×) | host groups tokens by expert → `gated_mlp_kernel` per active expert | grouped GEMM over expert-sorted tokens; EP across cores with all-to-all dispatch/combine collectives; capacity/padding policy |
| Shared expert | `gated_mlp_kernel` | fuse with routed combine (it's just one more expert with weight 1) |
| Dense first-3 layers | `gated_mlp_kernel` | fuse gate+up into one `w_gu` GEMM (what sglang-jax's `post_load_weights` repack does) |
| LM head + sampling | `linear_kernel` + host argmax | vocab-tiled GEMM only for needed rows (last token per seq); fused top-k/top-p |
| DSA indexer | NumPy stub (discarded, as reference) | Hadamard = one 128×128 matmul; scores = MQA matmul; selection = `max8` cascade; then sparse-gather attention |
| MTP layer | not modeled | extra transformer layer + draft-verify loop in the engine |
| TP/EP sharding | single-core | `nki.isa.sendrecv`/collectives or framework-level sharding across NeuronCores; TRN3 grant: size TP to fit 6144-hidden GEMMs, EP for 256 experts |

## 5. Is this a reasonable graduate systems project?

**Yes, with staging discipline.** The educational core — tile-level
thinking, roofline reasoning about prefill vs decode, KV-cache and MoE
systems design — is exactly what a systems/ML class should produce, and
this repo demonstrates the single-core correctness milestone is very
tractable (every kernel above verifies in the CPU simulator; no hardware
needed until the performance phase). The honest warning: "production-like
high-throughput serving of the *full 78-layer model*" is a multi-quarter,
multi-student goal that requires multi-chip execution (the weights alone
are hundreds of GB in bf16 — far beyond one NeuronCore's HBM), continuous
batching, and paged caching. Treat full-scale serving as the stretch
milestone, and define success per stage:

1. **Intuition (weeks 1–2).** Run a 1B dense model with plain HF
   `generate`; instrument time-to-first-token vs time-per-output-token;
   read the KV-cache and roofline literature. Deliverable: a one-page
   cost model — for GLM-5.2 geometry, FLOPs/token, bytes/token of weights
   (top-8×2048×6144×3 + shared + attention ≈ ~2.1 GB/token/step in bf16
   before batching!) and cache bytes/token (~1.15 KB×78).
2. **Toy transformer loop (weeks 2–4).** NumPy-only GPT-2-ish forward,
   greedy decoding, no cache — like `model/reference.py` here. Verify
   against a framework implementation. You cannot debug kernels without a
   trusted reference; this stage *is* the test harness.
3. **KV cache (weeks 4–6).** Add incremental decode; prove
   `decode == prefill` logits (this repo's `test_decode_matches_prefill`
   is the template). Then swap contiguous → paged block tables.
4. **Prefill vs decode performance (weeks 6–8).** First NKI contact:
   matmul tutorial, then attention tutorial (both in this repo's
   `src/nki_samples/tutorials/`); `nki.benchmark` your GEMM at prefill
   shapes (128×6144×2048) vs decode shapes (1×6144×2048); watch the
   systolic array starve at batch 1 and recover with batching. This is
   where the class's roofline theory becomes measurement.
5. **MoE routing + experts (weeks 8–11).** Router kernel (top-8 is a
   native instruction — see `kernels/moe.py`), expert grouping, grouped
   GEMM; study load imbalance with real token distributions; then EP:
   all-to-all dispatch across cores, capacity factors, and why the
   correction *bias* exists at all (aux-loss-free load balancing).
6. **GLM-5.2 specifics (weeks 11+).** MLA absorption + folded RoPE
   (this repo, §1.2 notes), fp32 router, shared expert, first-3-dense,
   576-wide fused latent cache; the discarded-indexer trap (§1.6); MTP
   as stretch. Scale down honestly (fewer layers/experts, same shapes
   per tile) rather than shrinking tile-relevant dims when benchmarking.

**GLM-5.2-specific gotchas we hit** (so you don't): selection uses
*biased* scores but weights use *unbiased* sigmoid scores; renormalize
top-8 *then* multiply by 2.5; `tensor_reduce` wants `nl.maximum` not
`nl.max`; interleaved RoPE is cheapest as a load-time weight-column
permutation (dot products are permutation-invariant — fold it, don't
stride); the latent cache stores k_rope *post-rotation*; `q_norm/k_norm`
exist in the checkpoint but are unused in the reference's forward; scale
is 256^-½ (= qk_head_dim), not 192^-½.

### Uncertainty ledger

Stated facts about GLM-5.2 come from the public config.json and the
referenced sglang-jax commit. Uncertain/inferred: how production serving
uses the DSA indexer (the snapshot discards it); MTP serving policy;
Zhipu's training-time details (irrelevant to inference). TRN3-specific
tile geometry beyond the public NKI docs (developed against NKI 0.3's
documented 128-partition/PSUM model and the CPU simulator; re-validate
constants like `nl.tile_size.*` on real hardware). Nothing here uses
non-public implementation knowledge.
