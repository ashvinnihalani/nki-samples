"""
MLA (Multi-head Latent Attention) kernel in the *absorbed / MQA* form.

GLM-5 (like DeepSeek-V3) never materializes full per-head K/V during
decode.  Instead each token stores one fused latent vector

    kv_latent[t] = [ c_kv (kv_lora_rank)  |  k_rope (qk_rope_head_dim) ]

and the per-head queries are pre-multiplied ("absorbed") into the latent
space:

    ql[h] = q_nope[h] @ w_uk[h]        # [T, kv_lora_rank]
    q_full[h] = [ ql[h] | q_rope[h] ]  # [T, kv_lora_rank + rope]

so attention for every head is an MQA over the *shared* latent cache:

    scores[h] = softmax( (q_full[h] @ kv_latent.T) * scale  + causal mask )
    out[h]    = scores[h] @ kv_latent[:, :kv_lora_rank]     # latent-space V

The caller then maps out[h] back to v_head_dim with w_uv[h] (a plain
linear, see the model runner).

One kernel serves both phases:
  * prefill:  T = new tokens, q_offset = number of tokens already cached
  * decode:   T = 1,          q_offset = seq_len - 1

Shapes:
  q_full:    [H, T, Dk]   Dk = kv_lora_rank + rope dim (576 for GLM-5)
  kv_latent: [S, Dk]      the KV cache pool slice for this sequence
  out:       [H, T, Dv]   Dv = kv_lora_rank (512 for GLM-5)

The score matrix for a row-block is materialized at full length S in SBUF
(a [128, S] fp32 slab), i.e. this is the "naive but tiled" formulation.
A FlashAttention-style online-softmax variant that never materializes
[128, S] is the natural next optimization; see the README roadmap.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .common import FP32, MM_MOVING, PMAX, load_tile, transpose_tile, ts

NEG_INF = -30000.0  # large negative that survives bf16/fp32 exp() as ~0


@nki.jit
def mla_attention_kernel(q_full, kv_latent, scale=1.0, q_offset=0,
                         v_dim=0, causal=True):
    """Absorbed-MQA attention over the latent KV cache. See module docs."""
    H, T, Dk = q_full.shape
    S, Dk2 = kv_latent.shape
    assert Dk == Dk2
    Dv = v_dim if v_dim > 0 else Dk
    out = nl.ndarray((H, T, Dv), dtype=q_full.dtype, buffer=nl.shared_hbm)

    # ------------------------------------------------------------------
    # Stage the cache once per call, shared by all heads (this is the MQA
    # win: one head's worth of K/V traffic feeds all H heads).
    #
    #   kT_tiles[di][si] : [dm, sm]  — K transposed, contraction (d) on the
    #                                  partition axis for the QK^T matmul
    #   v_tiles[si]      : [sm, Dv]  — V in natural layout, contraction (s)
    #                                  on the partition axis for the PV matmul
    # ------------------------------------------------------------------
    kT_tiles = []
    for d0 in range(0, Dk, PMAX):
        dm = min(PMAX, Dk - d0)
        row = []
        for s0 in range(0, S, PMAX):
            sm = min(PMAX, S - s0)
            kv_sb = load_tile(kv_latent[ts(s0, sm), ts(d0, dm)], sm, dm)
            row.append(transpose_tile(kv_sb, sm, dm))  # [dm, sm]
        kT_tiles.append(row)

    v_tiles = []
    for s0 in range(0, S, PMAX):
        sm = min(PMAX, S - s0)
        v_tiles.append(load_tile(kv_latent[ts(s0, sm), ts(0, Dv)], sm, Dv))

    n_s_tiles = len(v_tiles)

    for h in range(H):
        for t0 in range(0, T, PMAX):
            tm = min(PMAX, T - t0)

            # Q row-block, transposed per d-chunk: [dm, tm] (stationary).
            qT_tiles = []
            for d0 in range(0, Dk, PMAX):
                dm = min(PMAX, Dk - d0)
                q_sb = load_tile(q_full[h, ts(t0, tm), ts(d0, dm)], tm, dm)
                qT_tiles.append(transpose_tile(q_sb, tm, dm))

            # ---- scores = scale * Q @ K^T, materialized [tm, S] in SBUF
            scores = nl.ndarray((tm, S), dtype=FP32, buffer=nl.sbuf)
            for si in range(n_s_tiles):
                sm = min(PMAX, S - si * PMAX)
                ps = nl.ndarray((tm, sm), dtype=FP32, buffer=nl.psum)
                for di in range(len(qT_tiles)):
                    nisa.nc_matmul(dst=ps, stationary=qT_tiles[di],
                                   moving=kT_tiles[di][si])
                nisa.tensor_scalar(dst=scores[:, ts(si * PMAX, sm)], data=ps,
                                   op0=nl.multiply, operand0=scale)

            # ---- causal mask: keep key position s <= q_offset + t0 + row
            if causal:
                masked = nl.ndarray((tm, S), dtype=FP32, buffer=nl.sbuf)
                nisa.affine_select(dst=masked, pattern=[[-1, S]],
                                   channel_multiplier=1,
                                   on_true_tile=scores,
                                   on_false_value=NEG_INF,
                                   cmp_op=nl.greater_equal,
                                   offset=q_offset + t0)
                scores = masked

            # ---- row softmax over the full key axis
            row_max = nl.ndarray((tm, 1), dtype=FP32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=row_max, op=nl.maximum, data=scores, axis=1,
                               keepdims=True)
            shifted = nl.ndarray((tm, S), dtype=FP32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=shifted, data=scores, op0=nl.subtract,
                               operand0=row_max)
            probs = nl.exp(shifted)
            row_sum = nl.ndarray((tm, 1), dtype=FP32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=row_sum, op=nl.add, data=probs, axis=1,
                               keepdims=True)
            inv_sum = nl.reciprocal(row_sum)
            nisa.tensor_scalar(dst=probs, data=probs, op0=nl.multiply,
                               operand0=inv_sum)

            # ---- out = probs @ V, accumulating over key tiles in PSUM
            for dv0 in range(0, Dv, MM_MOVING):
                dvm = min(MM_MOVING, Dv - dv0)
                acc = nl.ndarray((tm, dvm), dtype=FP32, buffer=nl.psum)
                for si in range(n_s_tiles):
                    sm = min(PMAX, S - si * PMAX)
                    # probs tile [tm, sm] -> [sm, tm] (stationary)
                    pT = transpose_tile(probs[:, ts(si * PMAX, sm)], tm, sm)
                    nisa.nc_matmul(dst=acc, stationary=pT,
                                   moving=v_tiles[si][:, ts(dv0, dvm)])
                o_sb = nl.ndarray((tm, dvm), dtype=out.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=o_sb, src=acc)
                nisa.dma_copy(dst=out[h, ts(t0, tm), ts(dv0, dvm)], src=o_sb)

    return out
