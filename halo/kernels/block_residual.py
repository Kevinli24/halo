"""Inkling 2's block attention residual as fused Triton kernels: each position's queries attend over its block states
(the finished blocks and the partial one), every state RMS-normalized without a weight, in fp32. One program per
position streams its states twice forward (the norms and scores, then the weighted sum) and twice backward (the
gradients' dots, then the states' gradients); a third kernel reduces the queries' gradient over positions, in a fixed
order. Nothing per state is saved: the forward keeps each state's reciprocal RMS and each query's weights over them."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Columns per load: the widest of these that divides the hidden size (512 for Inkling-2-Small's 4608, 256 for
# Inkling-2-Mini's 2304). A hidden size off a multiple of the narrowest runs the matmul path.
_LOAD_WIDTHS = (512, 256, 128)
BLOCK_RESIDUAL_WIDTH = _LOAD_WIDTHS[-1]
# One warp per program: a program streams its states one load after another, so more threads only split each load
# thinner. On an H200, 16,384 positions of Inkling-2-Mini's width over four blocks: one call takes 0.36 ms forward
# and 0.58 ms backward against 1.04 and 2.44 ms on four warps, and Inkling-2-Small's width gains as well.
_WARPS = 1


def _load_width(hidden: int) -> int:
    return next(width for width in _LOAD_WIDTHS if hidden % width == 0)


# Positions per program of the queries' gradient, and the columns it spans.
_DQ_ROWS = 64
_DQ_COLS = 256


@triton.jit
def _state_dots(ptr, q_ptr, d_ptr, H: tl.constexpr, QP: tl.constexpr, Q: tl.constexpr, BLOCK_H: tl.constexpr):
    """One state's sum of squares, and its dot with each query and with each output gradient (``d_ptr``)."""
    q_rows = tl.arange(0, QP)
    q_live = q_rows < Q
    square = 0.0
    with_query = tl.zeros([QP], dtype=tl.float32)
    with_grad = tl.zeros([QP], dtype=tl.float32)
    for h0 in tl.static_range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        x = tl.load(ptr + cols).to(tl.float32)
        square += tl.sum(x * x)
        query = tl.load(q_ptr + q_rows[:, None] * H + cols[None, :], mask=q_live[:, None], other=0.0)
        with_query += tl.sum(query * x[None, :], axis=1)
        if d_ptr is not None:
            grad = tl.load(d_ptr + q_rows[:, None] * H + cols[None, :], mask=q_live[:, None], other=0.0)
            with_grad += tl.sum(grad * x[None, :], axis=1)
    return square, with_query, with_grad


@triton.jit
def _column(matrix, states, n):
    """Column ``n`` of a ``[QP, NBP]`` matrix."""
    return tl.sum(tl.where(states[None, :] == n, matrix, 0.0), axis=1)


@triton.jit
def _fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weight_ptr,
    n_blocks,
    stride_blocks_row,
    stride_partial_row,
    eps,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NBP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    states = tl.arange(0, NBP)
    q_rows = tl.arange(0, QP)
    q_live = q_rows < Q
    rstd = tl.zeros([NBP], dtype=tl.float32)
    scores = tl.full([QP, NBP], float("-inf"), dtype=tl.float32)
    for n in range(n_blocks + 1):
        if n < n_blocks:
            square, with_query, _ = _state_dots(
                blocks_ptr + row * stride_blocks_row + n * H, query_ptr, None, H, QP, Q, BLOCK_H
            )
        else:
            square, with_query, _ = _state_dots(
                partial_ptr + row * stride_partial_row, query_ptr, None, H, QP, Q, BLOCK_H
            )
        r = 1.0 / tl.sqrt(square / H + eps)
        rstd = tl.where(states == n, r, rstd)
        scores = tl.where(states[None, :] == n, (with_query * r * scale)[:, None], scores)
    weights = tl.exp(scores - tl.max(scores, axis=1)[:, None])
    weights = weights / tl.sum(weights, axis=1)[:, None]
    tl.store(rstd_ptr + row * NBP + states, rstd)
    tl.store(weight_ptr + row * QP * NBP + q_rows[:, None] * NBP + states[None, :], weights)
    coefficient = weights * rstd[None, :]
    for h0 in tl.static_range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        acc = tl.zeros([QP, BLOCK_H], dtype=tl.float32)
        for n in range(n_blocks):
            x = tl.load(blocks_ptr + row * stride_blocks_row + n * H + cols).to(tl.float32)
            acc += _column(coefficient, states, n)[:, None] * x[None, :]
        x = tl.load(partial_ptr + row * stride_partial_row + cols).to(tl.float32)
        acc += _column(coefficient, states, n_blocks)[:, None] * x[None, :]
        tl.store(out_ptr + row * Q * H + q_rows[:, None] * H + cols[None, :], acc, mask=q_live[:, None])


@triton.jit
def _bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    dout_ptr,
    rstd_ptr,
    weight_ptr,
    dblocks_ptr,
    dpartial_ptr,
    coef_ptr,
    n_blocks,
    stride_blocks_row,
    stride_partial_row,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NBP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per position: ``dw = dout . y`` and the softmax's ``ds``; then ``dy_n = sum_q w dout_q + ds scale query_q`` and
    ``dx_n = r (dy_n - y_n (dy_n . y_n) / H)``, where ``dy_n . y_n = sum_q w dw + ds s`` needs no second dot. Writes each
    state's ``ds r scale`` for the queries' gradient."""
    row = tl.program_id(0).to(tl.int64)
    states = tl.arange(0, NBP)
    q_rows = tl.arange(0, QP)
    q_live = q_rows < Q
    rstd = tl.load(rstd_ptr + row * NBP + states)
    weights = tl.load(weight_ptr + row * QP * NBP + q_rows[:, None] * NBP + states[None, :])
    dout_row = dout_ptr + row * Q * H
    grad_dots = tl.zeros([QP, NBP], dtype=tl.float32)
    query_dots = tl.zeros([QP, NBP], dtype=tl.float32)
    for n in range(n_blocks + 1):
        if n < n_blocks:
            _, with_query, with_grad = _state_dots(
                blocks_ptr + row * stride_blocks_row + n * H, query_ptr, dout_row, H, QP, Q, BLOCK_H
            )
        else:
            _, with_query, with_grad = _state_dots(
                partial_ptr + row * stride_partial_row, query_ptr, dout_row, H, QP, Q, BLOCK_H
            )
        grad_dots = tl.where(states[None, :] == n, with_grad[:, None], grad_dots)
        query_dots = tl.where(states[None, :] == n, with_query[:, None], query_dots)
    dw = grad_dots * rstd[None, :]
    scores = query_dots * rstd[None, :] * scale
    ds = weights * (dw - tl.sum(weights * dw, axis=1)[:, None])
    ds = tl.where(q_live[:, None] & (states[None, :] <= n_blocks), ds, 0.0)
    dy_dot_y = tl.sum(weights * dw + ds * scores, axis=0)
    tl.store(coef_ptr + row * QP * NBP + q_rows[:, None] * NBP + states[None, :], ds * rstd[None, :] * scale)
    for h0 in tl.static_range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        dout = tl.load(dout_row + q_rows[:, None] * H + cols[None, :], mask=q_live[:, None], other=0.0)
        query = tl.load(query_ptr + q_rows[:, None] * H + cols[None, :], mask=q_live[:, None], other=0.0)
        for n in range(n_blocks + 1):
            w_n, ds_n = _column(weights, states, n), _column(ds, states, n)
            dy = tl.sum(w_n[:, None] * dout + (ds_n * scale)[:, None] * query, axis=0)
            r = tl.sum(tl.where(states == n, rstd, 0.0))
            yy = tl.sum(tl.where(states == n, dy_dot_y, 0.0))
            if n < n_blocks:
                x = tl.load(blocks_ptr + row * stride_blocks_row + n * H + cols).to(tl.float32)
                dx = r * dy - r * r * x * (yy / H)
                tl.store(dblocks_ptr + row * stride_blocks_row + n * H + cols, dx.to(dblocks_ptr.dtype.element_ty))
            else:
                x = tl.load(partial_ptr + row * stride_partial_row + cols).to(tl.float32)
                dx = r * dy - r * r * x * (yy / H)
                tl.store(dpartial_ptr + row * stride_partial_row + cols, dx.to(dpartial_ptr.dtype.element_ty))


# Triton compiles one more binary where an integer argument is 1 or a multiple of 16. The row count changes from batch
# to batch, so it keys none. The block count and the strides are the model's: the warm-up launches their binary, and
# a stride's key is what lets a row load as whole vectors.
@triton.jit(do_not_specialize=["n_rows"])
def _dquery_kernel(
    blocks_ptr,
    partial_ptr,
    coef_ptr,
    part_ptr,
    n_rows,
    n_blocks,
    stride_blocks_row,
    stride_partial_row,
    H: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NBP: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """``sum over positions and states of (ds r scale) x`` for ``ROWS`` positions and ``COLS`` columns, into its own
    slot of ``part``: the slots sum afterwards in a fixed order."""
    split = tl.program_id(0)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    states = tl.arange(0, NBP)
    q_rows = tl.arange(0, QP)
    acc = tl.zeros([QP, COLS], dtype=tl.float32)
    for i in range(ROWS):
        row = (split * ROWS + i).to(tl.int64)
        if row < n_rows:
            coef = tl.load(coef_ptr + row * QP * NBP + q_rows[:, None] * NBP + states[None, :])
            for n in range(n_blocks):
                x = tl.load(blocks_ptr + row * stride_blocks_row + n * H + cols).to(tl.float32)
                acc += _column(coef, states, n)[:, None] * x[None, :]
            x = tl.load(partial_ptr + row * stride_partial_row + cols).to(tl.float32)
            acc += _column(coef, states, n_blocks)[:, None] * x[None, :]
    tl.store(part_ptr + split * QP * H + q_rows[:, None] * H + cols[None, :], acc)


def _shapes(block_states: torch.Tensor, partial: torch.Tensor | None, query: torch.Tensor):
    hidden = block_states.shape[-1]
    n_blocks = block_states.shape[-2] - (partial is None)
    queries = query.numel() // hidden
    return hidden, n_blocks, queries, max(triton.next_power_of_2(queries), 2), triton.next_power_of_2(n_blocks + 1)


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, query, eps):
        hidden, n_blocks, queries, qp, nbp = _shapes(block_states, partial, query)
        lead = block_states.shape[:-2]
        if partial is None:
            # One stack, its last state the partial one: both are read where they lie, a whole stack apart per row.
            blocks = block_states.reshape(-1, (n_blocks + 1) * hidden).contiguous()
            part = blocks[:, n_blocks * hidden :]
        else:
            part = partial.reshape(-1, hidden).contiguous()
            blocks = block_states.reshape(part.shape[0], n_blocks * hidden).contiguous()
        rows = part.shape[0]
        q = query.float().reshape(queries, hidden).contiguous()
        out = torch.empty((rows, queries, hidden), device=part.device, dtype=torch.float32)
        rstd = torch.empty((rows, nbp), device=part.device, dtype=torch.float32)
        weights = torch.empty((rows, qp, nbp), device=part.device, dtype=torch.float32)
        scale = hidden**-0.5
        if rows:
            _fwd_kernel[(rows,)](
                blocks,
                part,
                q,
                out,
                rstd,
                weights,
                n_blocks,
                blocks.stride(0),
                part.stride(0),
                eps,
                scale,
                H=hidden,
                Q=queries,
                QP=qp,
                NBP=nbp,
                BLOCK_H=_load_width(hidden),
                num_warps=_WARPS,
            )
        ctx.save_for_backward(blocks, part, q, rstd, weights)
        ctx.meta = (
            hidden,
            n_blocks,
            queries,
            qp,
            nbp,
            scale,
            lead,
            block_states.shape,
            block_states.dtype,
            None if partial is None else partial.dtype,
            query.shape,
            query.dtype,
        )
        return out.view(*lead, queries, hidden)

    @staticmethod
    def backward(ctx, grad_out):
        blocks, part, q, rstd, weights = ctx.saved_tensors
        (
            hidden,
            n_blocks,
            queries,
            qp,
            nbp,
            scale,
            lead,
            blocks_shape,
            blocks_dtype,
            partial_dtype,
            query_shape,
            query_dtype,
        ) = ctx.meta
        rows = part.shape[0]
        dout = grad_out.float().reshape(rows, queries, hidden).contiguous()
        if partial_dtype is None:  # one stack: its gradient is written whole, the partial state's as its last
            dblocks = torch.empty((rows, (n_blocks + 1) * hidden), device=part.device, dtype=blocks_dtype)
            dpartial = dblocks[:, n_blocks * hidden :]
        else:
            dblocks = torch.empty((rows, n_blocks * hidden), device=part.device, dtype=blocks_dtype)
            dpartial = torch.empty((rows, hidden), device=part.device, dtype=partial_dtype)
        coef = torch.empty((rows, qp, nbp), device=part.device, dtype=torch.float32)
        if rows:
            _bwd_kernel[(rows,)](
                blocks,
                part,
                q,
                dout,
                rstd,
                weights,
                dblocks,
                dpartial,
                coef,
                n_blocks,
                blocks.stride(0),
                part.stride(0),
                scale,
                H=hidden,
                Q=queries,
                QP=qp,
                NBP=nbp,
                BLOCK_H=_load_width(hidden),
                num_warps=_WARPS,
            )
        dquery = None
        if ctx.needs_input_grad[2] and n_blocks == 0:
            # One state: the softmax over it is constant, so the queries take no gradient.
            dquery = torch.zeros(query_shape, device=part.device, dtype=query_dtype)
        elif ctx.needs_input_grad[2]:
            splits = max(triton.cdiv(rows, _DQ_ROWS), 1)
            # Columns per program: a width that divides the hidden size, as the kernel stores unmasked.
            dq_cols = min(_DQ_COLS, _load_width(hidden))
            parts = torch.zeros((splits, qp, hidden), device=part.device, dtype=torch.float32)
            if rows:
                _dquery_kernel[(splits, hidden // dq_cols)](
                    blocks,
                    part,
                    coef,
                    parts,
                    rows,
                    n_blocks,
                    blocks.stride(0),
                    part.stride(0),
                    H=hidden,
                    Q=queries,
                    QP=qp,
                    NBP=nbp,
                    ROWS=_DQ_ROWS,
                    COLS=dq_cols,
                    num_warps=_WARPS,
                )
            dquery = parts.sum(0)[:queries].reshape(query_shape).to(query_dtype)
        if partial_dtype is None:
            return dblocks.view(blocks_shape), None, dquery, None
        return dblocks.view(blocks_shape), dpartial.view(*lead, hidden), dquery, None


def block_attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor | None, query: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32: each position's queries over its ``[..., blocks, hidden]`` finished states and
    its ``[..., hidden]`` partial one, every state RMS-normalized (no weight), scores scaled by ``hidden ** -0.5`` and
    softmaxed over the states. With ``partial`` None the partial state is the last of ``block_states``: the stack is
    read in place and takes its gradient whole. CUDA only, at ``hidden`` a multiple of 128."""
    return _BlockAttentionResidual.apply(block_states, partial, query, eps)
