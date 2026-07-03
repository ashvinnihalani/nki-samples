"""NKI kernels for GLM-5.2 MoE inference.

These are correctness-first NKI kernels for the compute-heavy parts of the
model.  They are written against the ``nki`` tile API and validated on CPU with
``nki.simulate`` (see ``test_glm5_moe.py``); on a Trainium/Inferentia device the
same ``@nki.jit`` functions run natively.

Design conventions
------------------
* Activations are laid out ``[tokens, features]`` - tokens on the partition
  axis, features on the free axis.  This is the friendly layout for RMSNorm,
  RoPE, softmax and elementwise ops (reductions run along the free axis).
* Linear layers store weights ``[in, out]`` (the sglang-jax ``LinearBase``
  convention) so a projection is ``x @ W``.  ``linear_kernel`` transposes the
  activation tile internally so the Tensor Engine sees the contraction on the
  partition axis (``nc_matmul`` computes ``stationary.T @ moving``).
* Everything tiles to the hardware limits: partition / contraction <= 128,
  matmul moving free <= 512.

The kernels are intentionally small and composable.  Fusing them (e.g. a single
attention CTE kernel, or gate+up+down into one MLP kernel) is the natural next
performance step and is called out in the README.
"""

from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

# Hardware tile limits (Trn generations documented in the NKI guides).
P_MAX = 128       # partition / contraction tile
FREE_MAX = 512    # matmul moving free-dim tile


def _ceil_div(a, b):
    return (a + b - 1) // b


def _transpose_to_sbuf(tile, rows, cols):
    """Transpose an SBUF tile [rows, cols] -> [cols, rows] landing in SBUF.

    ``nl.transpose`` writes to PSUM (it runs on the Tensor Engine), and the
    Tensor Engine cannot consume a PSUM operand as ``stationary``/``moving``, so
    we copy the result back to SBUF.  Requires rows <= 128 and cols <= 128.
    """
    t_ps = nl.transpose(tile)                 # [cols, rows] in PSUM
    t_sb = nl.ndarray((cols, rows), dtype=tile.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=t_sb, src=t_ps)
    return t_sb


# --------------------------------------------------------------------------- #
# Linear  (out[T, N] = x[T, K] @ w[K, N])
# --------------------------------------------------------------------------- #
@nki.jit
def linear_kernel(x, w):
    T, K = x.shape
    K2, N = w.shape
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)

    n_m = _ceil_div(T, P_MAX)
    n_k = _ceil_div(K, P_MAX)
    n_n = _ceil_div(N, FREE_MAX)

    for mi in range(n_m):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        for ni in range(n_n):
            n0 = ni * FREE_MAX
            Nn = min(FREE_MAX, N - n0)
            ps = nl.ndarray((Tm, Nn), dtype=nl.float32, buffer=nl.psum)
            for ki in range(n_k):
                k0 = ki * P_MAX
                Kk = min(P_MAX, K - k0)
                xt = nl.load(x[m0:m0 + Tm, k0:k0 + Kk])   # [Tm, Kk]
                xT = _transpose_to_sbuf(xt, Tm, Kk)        # [Kk, Tm]
                wt = nl.load(w[k0:k0 + Kk, n0:n0 + Nn])    # [Kk, Nn]
                nisa.nc_matmul(ps, xT, wt)                 # accumulate -> [Tm, Nn]
            sb = nl.ndarray((Tm, Nn), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=sb, src=ps)
            nl.store(out[m0:m0 + Tm, n0:n0 + Nn], sb)
    return out


# --------------------------------------------------------------------------- #
# RMSNorm  (out = x / sqrt(mean(x^2) + eps) * weight)
# --------------------------------------------------------------------------- #
@nki.jit
def rmsnorm_kernel(x, weight, eps=1e-5):
    """x: [T, H]; weight: [1, H] (pass reshaped); returns [T, H]."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    w = nl.load(weight)  # [1, H]
    inv_h = 1.0 / float(H)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        xt = nl.load(x[m0:m0 + Tm, :])                       # [Tm, H]
        sq = nl.multiply(xt, xt)                             # [Tm, H]
        ms = nl.sum(sq, axis=1, keepdims=True)               # [Tm, 1]
        ms = nl.multiply(ms, inv_h)
        inv = nl.rsqrt(nl.add(ms, eps))                      # [Tm, 1]
        normed = nl.multiply(xt, inv)                        # broadcast over free
        scaled = nl.multiply(normed, w)                      # broadcast over partition
        nl.store(out[m0:m0 + Tm, :], scaled)
    return out


# --------------------------------------------------------------------------- #
# Elementwise helpers
# --------------------------------------------------------------------------- #
@nki.jit
def add_kernel(a, b):
    """Residual add. a, b: [T, H]."""
    T, H = a.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        at = nl.load(a[m0:m0 + Tm, :])
        bt = nl.load(b[m0:m0 + Tm, :])
        nl.store(out[m0:m0 + Tm, :], nl.add(at, bt))
    return out


@nki.jit
def silu_mul_kernel(gate, up):
    """SwiGLU activation: silu(gate) * up. Both [T, I]."""
    T, I = gate.shape
    out = nl.ndarray((T, I), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        g = nl.load(gate[m0:m0 + Tm, :])
        u = nl.load(up[m0:m0 + Tm, :])
        nl.store(out[m0:m0 + Tm, :], nl.multiply(nl.silu(g), u))
    return out


@nki.jit
def sigmoid_kernel(x):
    """Elementwise sigmoid, fp32 (used by the router)."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        xt = nl.load(x[m0:m0 + Tm, :])
        nl.store(out[m0:m0 + Tm, :], nl.sigmoid(xt))
    return out


@nki.jit
def scaled_weighted_sum_kernel(vecs, weights):
    """Weighted sum of expert outputs.

    vecs:    [T, k, H]  (k expert outputs per token)
    weights: [T, k]     (routing weights)
    returns: [T, H]
    """
    T, k, H = vecs.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        acc = nl.zeros((Tm, H), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(k):
            v = nl.load(vecs[m0:m0 + Tm, j, :])          # [Tm, H]
            wj = nl.load(weights[m0:m0 + Tm, j:j + 1])   # [Tm, 1]
            acc = nl.add(acc, nl.multiply(v, wj))
        nl.store(out[m0:m0 + Tm, :], acc)
    return out


@nki.jit
def tanh_softcap_kernel(x, cap=30.0):
    """logits softcap: cap * tanh(x / cap)."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    inv = 1.0 / float(cap)
    for mi in range(_ceil_div(T, P_MAX)):
        m0 = mi * P_MAX
        Tm = min(P_MAX, T - m0)
        xt = nl.load(x[m0:m0 + Tm, :])
        nl.store(out[m0:m0 + Tm, :], nl.multiply(nl.tanh(nl.multiply(xt, inv)), float(cap)))
    return out


# --------------------------------------------------------------------------- #
# RoPE  (GPT-J / non-neox interleaved partial rotary)
# --------------------------------------------------------------------------- #
@nki.jit
def rope_kernel(x, cos, sin, rmat):
    """Apply interleaved RoPE to rows of ``x``.

    x:    [N, Dr]   rows to rotate (Dr = qk_rope_head_dim = 64)
    cos:  [N, Dr]   per-row cos, with cos_i duplicated on lanes (2i, 2i+1)
    sin:  [N, Dr]   per-row sin, likewise
    rmat: [Dr, Dr]  fixed "rotate" matrix: (x @ rmat)[2i] = -x[2i+1],
                    (x @ rmat)[2i+1] = x[2i].  Then out = x*cos + (x@rmat)*sin,
                    which is exactly the GPT-J interleaved rotation.
    """
    N, Dr = x.shape
    out = nl.ndarray((N, Dr), dtype=nl.float32, buffer=nl.shared_hbm)
    rm = nl.load(rmat)  # [Dr, Dr]
    for mi in range(_ceil_div(N, P_MAX)):
        m0 = mi * P_MAX
        Nb = min(P_MAX, N - m0)
        xt = nl.load(x[m0:m0 + Nb, :])              # [Nb, Dr]
        xT = _transpose_to_sbuf(xt, Nb, Dr)          # [Dr, Nb]
        ps = nl.ndarray((Nb, Dr), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps, xT, rm)                   # [Nb, Dr] = xt @ rmat
        xr = nl.ndarray((Nb, Dr), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xr, src=ps)
        c = nl.load(cos[m0:m0 + Nb, :])
        s = nl.load(sin[m0:m0 + Nb, :])
        res = nl.add(nl.multiply(xt, c), nl.multiply(xr, s))
        nl.store(out[m0:m0 + Nb, :], res)
    return out


# --------------------------------------------------------------------------- #
# MLA attention  (per-head SDPA over the compressed latent)
# --------------------------------------------------------------------------- #
@nki.jit
def mla_attention_kernel(Q, K, V, mask, scaling=1.0):
    """Scaled dot-product attention, single KV head shared across query heads.

    Q:    [H, Tq, D]   query per head (D = kv_lora_rank + qk_rope_head_dim = 576)
    K:    [Tk, D]      key   (compressed latent concat rope key), shared (MQA)
    V:    [Tk, Dv]     value (== compressed latent, Dv = kv_lora_rank = 512)
    mask: [Tq, Tk]     additive mask (0 keep / -inf drop)
    returns O: [H, Tq, Dv]  attention output in latent space (pre w_uv)

    Constraints (checked): Tq <= 128, Tk <= 512, plus the usual tile limits.
    Prefill uses a causal mask; decode passes a single query row (Tq == 1) and an
    all-zero mask (every cached position is visible).
    """
    H, Tq, D = Q.shape
    Tk, D2 = K.shape
    Tk2, Dv = V.shape
    assert Tq <= P_MAX, "query block must fit one partition tile (<=128)"
    assert Tk <= FREE_MAX, "key length must fit one moving tile (<=512)"

    out = nl.ndarray((H, Tq, Dv), dtype=nl.float32, buffer=nl.shared_hbm)
    n_d = _ceil_div(D, P_MAX)      # contraction tiles for scores
    n_tk = _ceil_div(Tk, P_MAX)    # contraction tiles for A@V
    n_dv = _ceil_div(Dv, FREE_MAX)

    m = nl.load(mask)  # [Tq, Tk]

    for h in range(H):
        # ---- scores[Tq, Tk] = (Q[h] @ K.T) * scaling + mask ----
        sc_ps = nl.ndarray((Tq, Tk), dtype=nl.float32, buffer=nl.psum)
        for di in range(n_d):
            d0 = di * P_MAX
            Dd = min(P_MAX, D - d0)
            qh = nl.load(Q[h, :, d0:d0 + Dd])          # [Tq, Dd]
            qT = _transpose_to_sbuf(qh, Tq, Dd)         # [Dd, Tq]
            kh = nl.load(K[:, d0:d0 + Dd])              # [Tk, Dd]
            kT = _transpose_to_sbuf(kh, Tk, Dd)         # [Dd, Tk]
            nisa.nc_matmul(sc_ps, qT, kT)               # -> [Tq, Tk]
        scores = nl.ndarray((Tq, Tk), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=scores, src=sc_ps)
        scores = nl.add(nl.multiply(scores, scaling), m)

        # ---- softmax over Tk (free axis) ----
        row_max = nl.max(scores, axis=1, keepdims=True)     # [Tq, 1]
        e = nl.exp(nl.subtract(scores, row_max))            # [Tq, Tk]
        denom = nl.sum(e, axis=1, keepdims=True)            # [Tq, 1]
        p = nl.divide(e, denom)                             # [Tq, Tk]

        # ---- O[Tq, Dv] = P @ V ----
        for vi in range(n_dv):
            v0 = vi * FREE_MAX
            Dvn = min(FREE_MAX, Dv - v0)
            o_ps = nl.ndarray((Tq, Dvn), dtype=nl.float32, buffer=nl.psum)
            for ti in range(n_tk):
                t0 = ti * P_MAX
                Tkk = min(P_MAX, Tk - t0)
                p_blk = nl.ndarray((Tq, Tkk), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=p_blk, src=p[:, t0:t0 + Tkk])
                pT = _transpose_to_sbuf(p_blk, Tq, Tkk)      # [Tkk, Tq]
                vblk = nl.load(V[t0:t0 + Tkk, v0:v0 + Dvn])  # [Tkk, Dvn]
                nisa.nc_matmul(o_ps, pT, vblk)               # -> [Tq, Dvn]
            o_sb = nl.ndarray((Tq, Dvn), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o_sb, src=o_ps)
            nl.store(out[h, :, v0:v0 + Dvn], o_sb)
    return out


# --------------------------------------------------------------------------- #
# Simulation runner
# --------------------------------------------------------------------------- #
_SIM_CACHE = {}


def run(kernel, *args, **kwargs):
    """Execute a kernel through the NKI CPU simulator (cached per kernel).

    On real hardware you would call ``kernel(*args)`` directly (or via
    ``nki.baremetal``); routing through the simulator here lets the whole model
    run and be validated without a Neuron device.
    """
    key = id(kernel)
    sim = _SIM_CACHE.get(key)
    if sim is None:
        sim = nki.simulate(kernel)
        _SIM_CACHE[key] = sim
    return sim(*args, **kwargs)
