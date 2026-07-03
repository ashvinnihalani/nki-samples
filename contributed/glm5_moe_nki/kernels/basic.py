"""
Basic GLM-5 building-block kernels: linear projection, RMSNorm, residual
add, gated (SiLU) MLP, and half-split rotary embedding.

Every kernel is a pure function from HBM tensors to HBM tensors so the
host-side model runner can compose them like NumPy calls.  See
``kernels/common.py`` for the tiling conventions.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from .common import (FP32, MM_MOVING, PMAX, emit_elementwise2, emit_linear,
                     emit_rmsnorm, load_tile, ts)


@nki.jit
def linear_kernel(x, w):
    """out[T, N] = x[T, K] @ w[K, N].  Weights are stored input-major."""
    T, _ = x.shape
    _, N = w.shape
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    emit_linear(x, w, out)
    return out


@nki.jit
def rmsnorm_kernel(x, w, eps=1e-6):
    """Row-wise RMSNorm: out = x / sqrt(mean(x^2, -1) + eps) * w."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    emit_rmsnorm(x, w, out, eps)
    return out


@nki.jit
def add_kernel(a, b):
    """Residual add: out = a + b."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    emit_elementwise2(a, b, out, nl.add)
    return out


@nki.jit
def gated_mlp_kernel(x, w_gate, w_up, w_down):
    """SwiGLU-style MLP: out = (silu(x @ w_gate) * (x @ w_up)) @ w_down.

    Used for the dense (``first_k_dense_replace``) layers, the shared
    experts, and — on gathered token groups — every routed expert.

    The intermediate activations are staged in private HBM for clarity.
    A production kernel would keep the [tile, I] slabs resident in SBUF and
    fuse all three GEMMs per row block; the README discusses that step.
    """
    T, D = x.shape
    _, I = w_gate.shape
    out = nl.ndarray((T, D), dtype=x.dtype, buffer=nl.shared_hbm)

    g = nl.ndarray((T, I), dtype=FP32, buffer=nl.private_hbm)
    u = nl.ndarray((T, I), dtype=FP32, buffer=nl.private_hbm)
    h = nl.ndarray((T, I), dtype=FP32, buffer=nl.private_hbm)

    emit_linear(x, w_gate, g, act=nl.silu)   # silu fused into PSUM drain
    emit_linear(x, w_up, u)
    emit_elementwise2(g, u, h, nl.multiply)
    emit_linear(h, w_down, out)
    return out


@nki.jit
def rope_halfsplit_kernel(x, cos, sin, n_heads=1):
    """Rotary embedding in half-split ("Neox") layout, multi-head.

    x:   [T, n_heads * R]  — R rotary dims per head, first R/2 entries of a
                             head are the "first half" lanes.
    cos: [T, R/2], sin: [T, R/2]  — per-position tables (shared by heads).

    out per head:  y1 = x1*cos - x2*sin ;  y2 = x2*cos + x1*sin

    GLM-5 uses *interleaved* (non-Neox) RoPE: lanes (0,1), (2,3), ... form
    the rotation pairs.  Rather than doing strided even/odd access on chip,
    the host folds a lane permutation into the RoPE-producing weight
    columns (q_b_proj / kv_a_proj) at load time, which makes half-split
    rotation exactly equivalent — see model/weights.py and the README.
    """
    T, HR = x.shape
    R = HR // n_heads
    half = R // 2
    out = nl.ndarray((T, HR), dtype=x.dtype, buffer=nl.shared_hbm)

    for t0 in range(0, T, PMAX):
        tm = min(PMAX, T - t0)
        cos_sb = load_tile(cos[ts(t0, tm), :], tm, half)
        sin_sb = load_tile(sin[ts(t0, tm), :], tm, half)

        for h in range(n_heads):
            base = h * R
            x1 = load_tile(x[ts(t0, tm), ts(base, half)], tm, half)
            x2 = load_tile(x[ts(t0, tm), ts(base + half, half)], tm, half)

            def rot(a, b, sign_op):
                """a*cos (sign_op) b*sin"""
                ac = nl.ndarray((tm, half), dtype=FP32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ac, data1=a, data2=cos_sb, op=nl.multiply)
                bs = nl.ndarray((tm, half), dtype=FP32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=bs, data1=b, data2=sin_sb, op=nl.multiply)
                r = nl.ndarray((tm, half), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r, data1=ac, data2=bs, op=sign_op)
                return r

            y1 = rot(x1, x2, nl.subtract)
            y2 = rot(x2, x1, nl.add)
            nisa.dma_copy(dst=out[ts(t0, tm), ts(base, half)], src=y1)
            nisa.dma_copy(dst=out[ts(t0, tm), ts(base + half, half)], src=y2)
    return out
