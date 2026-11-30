"""Inkling-2-Mini's message gate around its three projections, fused: the unweighted RMS norms of the hidden state
and the message, concatenated in the down projection's dtype (one kernel each way), and the combine ``(1 - tanh(f))
h + tanh(s) m`` of the two gate projections (one kernel each way). The projections stay module calls, so FSDP2's hooks
and adapters see them. All arithmetic in fp32, as the eager gate's."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh


@triton.jit
def _norm_pair_fwd(h_ptr, m_ptr, out_ptr, rstd_ptr, eps, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    h = tl.load(h_ptr + row * H + cols, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + row * H + cols, mask=live, other=0.0).to(tl.float32)
    rh = 1.0 / tl.sqrt(tl.sum(h * h) / H + eps)
    rm = 1.0 / tl.sqrt(tl.sum(m * m) / H + eps)
    tl.store(rstd_ptr + row * 2, rh)
    tl.store(rstd_ptr + row * 2 + 1, rm)
    tl.store(out_ptr + row * 2 * H + cols, (h * rh).to(out_ptr.dtype.element_ty), mask=live)
    tl.store(out_ptr + row * 2 * H + H + cols, (m * rm).to(out_ptr.dtype.element_ty), mask=live)


@triton.jit
def _norm_pair_bwd(h_ptr, m_ptr, rstd_ptr, dout_ptr, dh_ptr, dm_ptr, H: tl.constexpr, BLOCK: tl.constexpr):
    """``dx = r (dy - x_hat mean(dy x_hat))`` per half, ``x_hat = x r``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    live = cols < H
    for half in tl.static_range(2):
        x_ptr = h_ptr if half == 0 else m_ptr
        dx_ptr = dh_ptr if half == 0 else dm_ptr
        x = tl.load(x_ptr + row * H + cols, mask=live, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row * 2 + half)
        dy = tl.load(dout_ptr + row * 2 * H + half * H + cols, mask=live, other=0.0).to(tl.float32)
        x_hat = x * r
        dx = r * (dy - x_hat * (tl.sum(dy * x_hat) / H))
        tl.store(dx_ptr + row * H + cols, dx.to(dx_ptr.dtype.element_ty), mask=live)


@triton.jit
def _combine_fwd(f_ptr, s_ptr, h_ptr, m_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    f = tanh(tl.load(f_ptr + offs, mask=live, other=0.0).to(tl.float32))
    s = tanh(tl.load(s_ptr + offs, mask=live, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + offs, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (1 - f) * h + s * m, mask=live)


@triton.jit
def _combine_bwd(f_ptr, s_ptr, h_ptr, m_ptr, dout_ptr, df_ptr, ds_ptr, dh_ptr, dm_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    f = tanh(tl.load(f_ptr + offs, mask=live, other=0.0).to(tl.float32))
    s = tanh(tl.load(s_ptr + offs, mask=live, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + offs, mask=live, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=live, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(df_ptr + offs, (-dy * h * (1 - f * f)).to(df_ptr.dtype.element_ty), mask=live)
    tl.store(ds_ptr + offs, (dy * m * (1 - s * s)).to(ds_ptr.dtype.element_ty), mask=live)
    tl.store(dh_ptr + offs, (dy * (1 - f)).to(dh_ptr.dtype.element_ty), mask=live)
    tl.store(dm_ptr + offs, (dy * s).to(dm_ptr.dtype.element_ty), mask=live)


_ELEMENTS = 4096


class _NormPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        width = hidden.shape[-1]
        h, m = hidden.reshape(-1, width).contiguous(), message.reshape(-1, width).contiguous()
        rows = h.shape[0]
        out = torch.empty((rows, 2 * width), device=h.device, dtype=out_dtype)
        rstd = torch.empty((rows, 2), device=h.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _norm_pair_fwd[(rows,)](h, m, out, rstd, eps, H=width, BLOCK=block, num_warps=8)
        ctx.save_for_backward(h, m, rstd)
        ctx.shape, ctx.dtypes = hidden.shape, (hidden.dtype, message.dtype)
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out):
        h, m, rstd = ctx.saved_tensors
        width = h.shape[-1]
        dout = grad_out.reshape(-1, 2 * width).contiguous()
        dh = torch.empty(h.shape, device=h.device, dtype=ctx.dtypes[0])
        dm = torch.empty(m.shape, device=m.device, dtype=ctx.dtypes[1])
        _norm_pair_bwd[(h.shape[0],)](
            h, m, rstd, dout, dh, dm, H=width, BLOCK=triton.next_power_of_2(width), num_warps=8
        )
        return dh.view(ctx.shape), dm.view(ctx.shape), None, None


class _GateCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_pre, message_pre, hidden, message):
        tensors = [t.contiguous() for t in (forget_pre, message_pre, hidden, message)]
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        n = out.numel()
        _combine_fwd[(triton.cdiv(n, _ELEMENTS),)](*tensors, out, n, BLOCK=_ELEMENTS, num_warps=8)
        ctx.save_for_backward(*tensors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        f, s, h, m = ctx.saved_tensors
        grads = [torch.empty_like(t) for t in (f, s, h, m)]
        n = h.numel()
        _combine_bwd[(triton.cdiv(n, _ELEMENTS),)](
            f, s, h, m, grad_out.contiguous(), *grads, n, BLOCK=_ELEMENTS, num_warps=8
        )
        return tuple(grads)


def norm_pair(hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([rms(hidden), rms(message)], -1)`` in ``out_dtype``, each normalized in fp32 without a weight."""
    return _NormPair.apply(hidden, message, eps, out_dtype)


def gate_combine(forget_pre, message_pre, hidden, message) -> torch.Tensor:
    """``(1 - tanh(forget_pre)) hidden + tanh(message_pre) message`` in fp32."""
    return _GateCombine.apply(forget_pre, message_pre, hidden, message)
