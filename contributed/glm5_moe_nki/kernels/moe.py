"""
MoE routing kernel for GLM-5's sigmoid router with expert-score
correction bias (the DeepSeek-V3 "noaux-tc" load-balancing scheme).

Router semantics reproduced from sglang-jax (GateLogit + TopK):

  1. scores  = sigmoid(hidden @ W_gate)          # score_func = "sigmoid"
  2. biased  = scores + e_score_correction_bias  # bias used for *selection*
  3. topk_ids = top-k over `biased`
  4. topk_weights = scores[topk_ids]             # weights from *unbiased*
  5. if norm_topk_prob: weights /= sum(weights)
  6. weights *= routed_scaling_factor

Steps 1–3 run on-device here.  Trainium's vector engine has a native
top-8-per-partition pair (`max8` + `nc_find_index8`), which is exactly the
right shape for GLM/DeepSeek-style k<=8 routing: each token occupies one
partition and its expert scores lie along the free axis.

Steps 4–6 are cheap [T, k] gathers/normalizations done by the host runner
(model/model.py), which also owns the token->expert grouping.  Expert FFNs
themselves reuse `gated_mlp_kernel` on the gathered token groups.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .common import FP32, PMAX, emit_linear, load_tile, ts


@nki.jit
def moe_router_kernel(x, w_gate, bias):
    """Compute routing scores and top-8 expert ids.

    x:      [T, D] hidden states
    w_gate: [D, E] router weight (fp32 in the reference implementation)
    bias:   [1, E] e_score_correction_bias

    Returns:
      scores:  [T, E] sigmoid gate scores (bias NOT included)
      top_ids: [T, 8] expert ids by descending biased score (uint32).
               Callers using k < 8 take the first k columns.
    """
    T, D = x.shape
    _, E = w_gate.shape
    assert E >= 8, "max8 needs at least 8 elements per partition"

    scores = nl.ndarray((T, E), dtype=FP32, buffer=nl.shared_hbm)
    top_ids = nl.ndarray((T, 8), dtype=nl.uint32, buffer=nl.shared_hbm)

    # scores = sigmoid(x @ w_gate), fused activation on the PSUM drain.
    emit_linear(x, w_gate, scores, act=nl.sigmoid)

    bias_sb = load_tile(bias, 1, E)
    for t0 in range(0, T, PMAX):
        tm = min(PMAX, T - t0)
        s_sb = load_tile(scores[ts(t0, tm), :], tm, E)

        biased = nl.ndarray((tm, E), dtype=FP32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=biased, data1=s_sb,
                           data2=nl.broadcast_to(bias_sb, (tm, E)),
                           op=nl.add)

        top_vals = nl.ndarray((tm, 8), dtype=FP32, buffer=nl.sbuf)
        nisa.max8(dst=top_vals, src=biased)

        ids = nl.ndarray((tm, 8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=ids, data=biased, vals=top_vals)

        nisa.dma_copy(dst=top_ids[ts(t0, tm), :], src=ids)

    return scores, top_ids
