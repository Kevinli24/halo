"""Inkling-2-Mini's message gate around its three projections, fused: the unweighted RMS norms of the hidden state
and the message, concatenated in the down projection's dtype (one kernel each way), and the combine ``(1 - tanh(f))
h + tanh(s) m`` of the two gate projections (one kernel each way). The projections stay module calls, so FSDP2's hooks
and adapters see them. All arithmetic in fp32, as the eager gate's."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh


@triton.jit
def _norm_pair_fwd(h_ptr, m_ptr, out_ptr, rstd_ptr, eps, h_stride, m_stride, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    h = tl.load(h_ptr + row * h_stride + cols, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * m_stride + cols, mask=live, other=0.0).to(tl.float32)
    rh = 1.0 / tl.sqrt(tl.sum(h * h) / H + eps)
    rm = 1.0 / tl.sqrt(tl.sum(m * m) / H + eps)
    tl.store(rstd_ptr + row * 2, rh)
    tl.store(rstd_ptr + row * 2 + 1, rm)
    tl.store(out_ptr + row * 2 * H + cols, (h * rh).to(out_ptr.dtype.element_ty), mask=live)
    tl.store(out_ptr + row * 2 * H + H + cols, (m * rm).to(out_ptr.dtype.element_ty), mask=live)


@triton.jit
def _norm_pair_bwd(
    h_ptr, m_ptr, rstd_ptr, dout_ptr, dh_ptr, dm_ptr, h_stride, m_stride, H: tl.constexpr, BLOCK: tl.constexpr
):
    """``dx = r (dy - x_hat mean(dy x_hat))`` per half, ``x_hat = x r``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    for half in tl.static_range(2):
        x_ptr = h_ptr if half == 0 else m_ptr
        x_stride = h_stride if half == 0 else m_stride
        dx_ptr = dh_ptr if half == 0 else dm_ptr
        x = tl.load(x_ptr + row * x_stride + cols, mask=live, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row * 2 + half)
        dy = tl.load(dout_ptr + row * 2 * H + half * H + cols, mask=live, other=0.0).to(tl.float32)
        x_hat = x * r
        dx = r * (dy - x_hat * (tl.sum(dy * x_hat) / H))
        tl.store(dx_ptr + row * H + cols, dx.to(dx_ptr.dtype.element_ty), mask=live)


@triton.jit
def _combine_fwd(f_ptr, s_ptr, h_ptr, m_ptr, out_ptr, h_stride, m_stride, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    f = tanh(tl.load(f_ptr + row * H + cols, mask=live, other=0.0).to(tl.float32))
    s = tanh(tl.load(s_ptr + row * H + cols, mask=live, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + row * h_stride + cols, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * m_stride + cols, mask=live, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * H + cols, (1 - f) * h + s * m, mask=live)


@triton.jit
def _combine_bwd(
    f_ptr,
    s_ptr,
    h_ptr,
    m_ptr,
    dout_ptr,
    df_ptr,
    ds_ptr,
    dh_ptr,
    dm_ptr,
    h_stride,
    m_stride,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    offs = row * H + cols
    f = tanh(tl.load(f_ptr + offs, mask=live, other=0.0).to(tl.float32))
    s = tanh(tl.load(s_ptr + offs, mask=live, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + row * h_stride + cols, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * m_stride + cols, mask=live, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(df_ptr + offs, (-dy * h * (1 - f * f)).to(df_ptr.dtype.element_ty), mask=live)
    tl.store(ds_ptr + offs, (dy * m * (1 - s * s)).to(ds_ptr.dtype.element_ty), mask=live)
    tl.store(dh_ptr + offs, (dy * (1 - f)).to(dh_ptr.dtype.element_ty), mask=live)
    tl.store(dm_ptr + offs, (dy * s).to(dm_ptr.dtype.element_ty), mask=live)


def _rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as ``[rows, width]`` with unit column stride and any row stride, copied only where no such view
    exists. Both kernels read the hidden state and the message at their own row stride, so a message that is one of
    four in a ``[..., 4, hidden]`` tensor is not copied first."""
    rows = tensor.reshape(-1, width)
    return rows if rows.stride(1) == 1 else rows.contiguous()


class _NormPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        width = hidden.shape[-1]
        h, m = _rows(hidden, width), _rows(message, width)
        rows = h.shape[0]
        out = torch.empty((rows, 2 * width), device=h.device, dtype=out_dtype)
        rstd = torch.empty((rows, 2), device=h.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _norm_pair_fwd[(rows,)](h, m, out, rstd, eps, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        ctx.save_for_backward(h, m, rstd)
        ctx.shape, ctx.dtypes = hidden.shape, (hidden.dtype, message.dtype)
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out):
        h, m, rstd = ctx.saved_tensors
        rows, width = h.shape
        dout = grad_out.reshape(-1, 2 * width).contiguous()
        dh = torch.empty((rows, width), device=h.device, dtype=ctx.dtypes[0])
        dm = torch.empty((rows, width), device=m.device, dtype=ctx.dtypes[1])
        block = triton.next_power_of_2(width)
        _norm_pair_bwd[(rows,)](h, m, rstd, dout, dh, dm, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        return dh.view(ctx.shape), dm.view(ctx.shape), None, None


class _GateCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_pre, message_pre, hidden, message):
        width = hidden.shape[-1]
        f, s = forget_pre.reshape(-1, width).contiguous(), message_pre.reshape(-1, width).contiguous()
        h, m = _rows(hidden, width), _rows(message, width)
        rows = h.shape[0]
        out = torch.empty((rows, width), device=hidden.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _combine_fwd[(rows,)](f, s, h, m, out, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        ctx.save_for_backward(f, s, h, m)
        ctx.shapes = (forget_pre.shape, message_pre.shape, hidden.shape, message.shape)
        return out.view(hidden.shape)

    @staticmethod
    def backward(ctx, grad_out):
        f, s, h, m = ctx.saved_tensors
        rows, width = h.shape
        grads = [torch.empty((rows, width), device=t.device, dtype=t.dtype) for t in (f, s, h, m)]
        dout = grad_out.reshape(-1, width).contiguous()
        block = triton.next_power_of_2(width)
        _combine_bwd[(rows,)](f, s, h, m, dout, *grads, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        return tuple(grad.view(shape) for grad, shape in zip(grads, ctx.shapes, strict=True))


def _gate_logits(gate_hidden, forget_weight, message_weight) -> tuple[torch.Tensor, torch.Tensor]:
    """The two gate projections of the gate's hidden state, each at its weight's dtype."""
    return (
        F.linear(gate_hidden, forget_weight),
        F.linear(gate_hidden.to(message_weight.dtype), message_weight),
    )


class _ProjectedGateCombine(torch.autograd.Function):
    """:class:`_GateCombine` with the two gate projections inside it. The backward projects the gate's hidden state
    again, where :class:`_GateCombine` kept both logits: ``[rows, rank]`` kept for two ``[rows, hidden]``. The same
    two ``F.linear`` calls on the same values, forward and backward, and torch's own gradient of them."""

    @staticmethod
    def forward(ctx, gate_hidden, forget_weight, message_weight, hidden, message):
        width = hidden.shape[-1]
        f, s = (logits.reshape(-1, width) for logits in _gate_logits(gate_hidden, forget_weight, message_weight))
        h, m = _rows(hidden, width), _rows(message, width)
        rows = h.shape[0]
        out = torch.empty((rows, width), device=hidden.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _combine_fwd[(rows,)](f, s, h, m, out, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        ctx.save_for_backward(gate_hidden, forget_weight, message_weight, h, m)
        ctx.shapes = (hidden.shape, message.shape)
        return out.view(hidden.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        gate_hidden, forget_weight, message_weight, h, m = ctx.saved_tensors
        rows, width = h.shape
        weights = (forget_weight, message_weight)
        trained = [weight for weight, needed in zip(weights, ctx.needs_input_grad[1:3], strict=True) if needed]
        with torch.enable_grad():
            gate_hidden = gate_hidden.detach().requires_grad_()
            logits = _gate_logits(
                gate_hidden,
                forget_weight if ctx.needs_input_grad[1] else forget_weight.detach(),
                message_weight if ctx.needs_input_grad[2] else message_weight.detach(),
            )
        f, s = (pre.detach().reshape(-1, width) for pre in logits)
        grads = [torch.empty((rows, width), device=t.device, dtype=t.dtype) for t in (f, s, h, m)]
        dout = grad_out.reshape(-1, width).contiguous()
        block = triton.next_power_of_2(width)
        _combine_bwd[(rows,)](f, s, h, m, dout, *grads, h.stride(0), m.stride(0), H=width, BLOCK=block, num_warps=8)
        d_logits = [grad.view(pre.shape) for grad, pre in zip(grads[:2], logits, strict=True)]
        d_hidden, *d_weights = torch.autograd.grad(logits, [gate_hidden, *trained], d_logits)
        d_weights = iter(d_weights)
        return (
            d_hidden,
            next(d_weights) if ctx.needs_input_grad[1] else None,
            next(d_weights) if ctx.needs_input_grad[2] else None,
            grads[2].view(ctx.shapes[0]),
            grads[3].view(ctx.shapes[1]),
        )


def norm_pair(hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([rms(hidden), rms(message)], -1)`` in ``out_dtype``, each normalized in fp32 without a weight."""
    return _NormPair.apply(hidden, message, eps, out_dtype)


def gate_combine(forget_pre, message_pre, hidden, message) -> torch.Tensor:
    """``(1 - tanh(forget_pre)) hidden + tanh(message_pre) message`` in fp32, the gate logits at any float dtype."""
    return _GateCombine.apply(forget_pre, message_pre, hidden, message)


def gate_project_combine(gate_hidden, forget_weight, message_weight, hidden, message) -> torch.Tensor:
    """:func:`gate_combine` of the two bias-free projections of ``gate_hidden`` (at the forget weight's dtype), which
    it keeps for the backward in place of both logits. The values and every gradient are those of two ``F.linear``
    calls into :func:`gate_combine`."""
    return _ProjectedGateCombine.apply(gate_hidden, forget_weight, message_weight, hidden, message)
