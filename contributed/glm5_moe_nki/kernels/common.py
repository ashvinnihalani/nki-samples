"""
Shared trace-time helpers for the GLM-5 MoE NKI kernels.

These are *not* kernels themselves.  They are plain Python functions that are
called while a ``@nki.jit`` kernel is being traced, and they emit NKI
instructions into whatever kernel is currently being built.  This is the
NKI analogue of writing a reusable "tile op" library: because NKI kernels
are traced Python, ordinary functions compose freely as long as every shape
they see is static at trace time.

Hardware tile limits used throughout (Trainium tensor engine):

  * partition dimension of any on-chip tile:            <= 128
  * ``nc_matmul`` stationary operand [K, M]:            K <= 128, M <= 128
  * ``nc_matmul`` moving operand     [K, N]:            K <= 128, N <= 512
  * one PSUM bank per partition:                        2 KiB (= 512 fp32)

``nc_matmul(dst, stationary, moving)`` computes ``stationary.T @ moving``
with the *contraction* running along the partition axis of both operands,
accumulating fp32 into PSUM.  Every matmul-shaped helper below is written
around that contract.
"""

import nki.isa as nisa
import nki.language as nl

# Tensor-engine tile limits.
PMAX = 128          # partition-dim max (contraction dim of nc_matmul)
MM_STATIONARY = 128  # stationary free-dim max
MM_MOVING = 512      # moving free-dim max (also 512 fp32 = one PSUM bank)

FP32 = nl.float32


def ts(start, size):
    """Slice helper: a `slice` covering [start, start+size)."""
    return slice(start, start + size)


def load_tile(src_view, rows, cols, dtype=FP32):
    """DMA an HBM view of shape (rows, cols) into a fresh SBUF tile."""
    tile = nl.ndarray((rows, cols), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=src_view)
    return tile


def transpose_tile(sb_tile, rows, cols):
    """Transpose an SBUF tile (<=128 x <=128) via the tensor engine.

    Returns a new SBUF tile of shape (cols, rows).  ``nc_transpose`` writes
    to PSUM, so the result is copied back out to SBUF.
    """
    assert rows <= PMAX and cols <= PMAX, (rows, cols)
    ps = nl.ndarray((cols, rows), dtype=FP32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=sb_tile)
    sb = nl.ndarray((cols, rows), dtype=FP32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sb, src=ps)
    return sb


def emit_linear(x_hbm, w_hbm, out_hbm, act=None, scale=1.0):
    """Emit ``out = act(scale * (x @ w))`` with x:[T,K], w:[K,N], out:[T,N].

    Fully tiled GEMM:
      * T is tiled in chunks of <=128 (rows land on PSUM partitions),
      * N is tiled in chunks of <=512 (one PSUM bank),
      * K is tiled in chunks of <=128 and accumulated in PSUM.

    ``x`` arrives activation-major [T, K], but the tensor engine contracts
    along the partition axis, so each x tile is transposed on chip
    ([t, k] -> [k, t]) to serve as the *stationary* operand.  The weight
    tile [k, n] is already contraction-major and is used as *moving*.

    ``act`` is an optional nl activation op fused into the PSUM->SBUF copy.
    """
    T, K = x_hbm.shape
    K2, N = w_hbm.shape
    assert K == K2, (x_hbm.shape, w_hbm.shape)
    assert out_hbm.shape == (T, N), (out_hbm.shape, (T, N))

    for t0 in range(0, T, PMAX):
        tm = min(PMAX, T - t0)

        # Hoist: transpose all K-chunks of this row block once, reuse for
        # every N tile.
        xT_tiles = []
        for k0 in range(0, K, PMAX):
            km = min(PMAX, K - k0)
            x_sb = load_tile(x_hbm[ts(t0, tm), ts(k0, km)], tm, km)
            xT_tiles.append(transpose_tile(x_sb, tm, km))  # [km, tm]

        for n0 in range(0, N, MM_MOVING):
            nm = min(MM_MOVING, N - n0)
            acc = nl.ndarray((tm, nm), dtype=FP32, buffer=nl.psum)
            for ki, k0 in enumerate(range(0, K, PMAX)):
                km = min(PMAX, K - k0)
                w_sb = load_tile(w_hbm[ts(k0, km), ts(n0, nm)], km, nm)
                nisa.nc_matmul(dst=acc, stationary=xT_tiles[ki], moving=w_sb)

            out_sb = nl.ndarray((tm, nm), dtype=out_hbm.dtype, buffer=nl.sbuf)
            if act is not None:
                nisa.activation(dst=out_sb, op=act, data=acc, scale=scale)
            elif scale != 1.0:
                nisa.tensor_scalar(dst=out_sb, data=acc, op0=nl.multiply,
                                   operand0=scale)
            else:
                nisa.tensor_copy(dst=out_sb, src=acc)
            nisa.dma_copy(dst=out_hbm[ts(t0, tm), ts(n0, nm)], src=out_sb)


def emit_rmsnorm(x_hbm, w_hbm, out_hbm, eps):
    """Emit ``out = x / sqrt(mean(x^2) + eps) * w`` row-wise.

    x:[T,D] (rows on partitions, feature reduction along the free axis),
    w:[1,D] broadcast to every row.
    """
    T, D = x_hbm.shape
    w_sb = load_tile(w_hbm, 1, D)

    for t0 in range(0, T, PMAX):
        tm = min(PMAX, T - t0)
        x_sb = load_tile(x_hbm[ts(t0, tm), :], tm, D)

        sq = nl.ndarray((tm, D), dtype=FP32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=x_sb, data2=x_sb, op=nl.multiply)

        ssum = nl.ndarray((tm, 1), dtype=FP32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ssum, op=nl.add, data=sq, axis=1, keepdims=True)

        # mean + eps, then rsqrt
        mean_eps = nl.ndarray((tm, 1), dtype=FP32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mean_eps, data=ssum, op0=nl.multiply,
                           operand0=1.0 / D, op1=nl.add, operand1=eps)
        inv = nl.rsqrt(mean_eps)

        xn = nl.ndarray((tm, D), dtype=FP32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn, data=x_sb, op0=nl.multiply, operand0=inv)

        w_b = nl.broadcast_to(w_sb, (tm, D))
        out_sb = nl.ndarray((tm, D), dtype=out_hbm.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=out_sb, data1=xn, data2=w_b, op=nl.multiply)
        nisa.dma_copy(dst=out_hbm[ts(t0, tm), :], src=out_sb)


def emit_elementwise2(a_hbm, b_hbm, out_hbm, op):
    """Emit ``out = op(a, b)`` tile by tile for equal-shape 2-D tensors."""
    T, D = a_hbm.shape
    for t0 in range(0, T, PMAX):
        tm = min(PMAX, T - t0)
        for d0 in range(0, D, MM_MOVING):
            dm = min(MM_MOVING, D - d0)
            a_sb = load_tile(a_hbm[ts(t0, tm), ts(d0, dm)], tm, dm)
            b_sb = load_tile(b_hbm[ts(t0, tm), ts(d0, dm)], tm, dm)
            o_sb = nl.ndarray((tm, dm), dtype=out_hbm.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=o_sb, data1=a_sb, data2=b_sb, op=op)
            nisa.dma_copy(dst=out_hbm[ts(t0, tm), ts(d0, dm)], src=o_sb)
