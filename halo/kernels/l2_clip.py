"""Inkling 2's per-head L2 clip, fused: ``x * scale`` shortened to ``threshold`` where its norm is larger, then, with
``positions``, multiplied by the log-position scale ``1 + alpha * log(max((position + 1) / n_floor, 1))``. One kernel
each way, fp32 arithmetic rounded once, only the inputs saved for the backward; the scale's gradient as per-program
partial sums."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TOKENS = 32


@triton.jit
def _load(
    x_ptr,
    scale_ptr,
    pos_ptr,
    t,
    h,
    d,
    N,
    H,
    D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    alpha,
    n_floor,
):
    live = t < N
    offs = ((t * H + h).to(tl.int64) * D)[:, None] + d[None, :]
    x = tl.load(x_ptr + offs, mask=live[:, None], other=0.0).to(tl.float32)
    v = x
    if HAS_SCALE:
        v = x * tl.load(scale_ptr + h * D + d).to(tl.float32)[None, :]
    tau = tl.full((t.shape[0],), 1.0, tl.float32)
    if HAS_POS:
        pos = tl.load(pos_ptr + t, mask=live, other=0).to(tl.float32)
        tau = 1.0 + alpha * tl.log(tl.maximum((pos + 1.0) / n_floor, 1.0))
    return x, v, tau, offs, live


# Triton compiles one more binary where an integer argument is 1 or a multiple of 16. The token count changes from
# batch to batch, and neither it nor the head count reaches a row's offset but times the constant head width, so
# they key none.
_UNKEYED = ["N", "H"]


@triton.jit(do_not_specialize=_UNKEYED)
def _fwd(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    N,
    H,
    threshold,
    alpha,
    n_floor,
    D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    BT: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    x, v, tau, offs, live = _load(x_ptr, scale_ptr, pos_ptr, t, h, d, N, H, D, HAS_SCALE, HAS_POS, alpha, n_floor)
    n = tl.sqrt(tl.sum(v * v, axis=1))
    out = v * (tl.minimum(threshold / (n + 1e-6), 1.0) * tau)[:, None]
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=live[:, None])


@triton.jit(do_not_specialize=_UNKEYED)
def _bwd(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    dscale_ptr,
    N,
    H,
    threshold,
    alpha,
    n_floor,
    D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    NEED_SCALE: tl.constexpr,
    BT: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    x, v, tau, offs, live = _load(x_ptr, scale_ptr, pos_ptr, t, h, d, N, H, D, HAS_SCALE, HAS_POS, alpha, n_floor)
    g = tl.load(dout_ptr + offs, mask=live[:, None], other=0.0).to(tl.float32) * tau[:, None]
    n = tl.sqrt(tl.sum(v * v, axis=1))
    factor = threshold / (n + 1e-6)
    dot = tl.sum(g * v, axis=1)
    clipped = g * factor[:, None] - v * (dot * factor / ((n + 1e-6) * tl.maximum(n, 1e-30)))[:, None]
    dv = tl.where((factor < 1.0)[:, None], clipped, g)
    dx = dv
    if HAS_SCALE:
        dx = dv * tl.load(scale_ptr + h * D + d).to(tl.float32)[None, :]
    tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=live[:, None])
    if NEED_SCALE:
        tl.store(dscale_ptr + (tl.program_id(0) * H + h).to(tl.int64) * D + d, tl.sum(dv * x, axis=0))


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, positions, threshold, alpha, n_floor):
        heads, width = x.shape[-2:]
        x = x.contiguous()
        tokens = x.numel() // (heads * width)
        pos = positions.expand(x.shape[:-2]).contiguous() if positions is not None else x
        scale_arg = scale.contiguous() if scale is not None else x
        out = torch.empty_like(x)
        grid = (triton.cdiv(tokens, _TOKENS), heads)
        args = (tokens, heads, threshold, alpha, n_floor)
        flags = {"D": width, "HAS_SCALE": scale is not None, "HAS_POS": positions is not None, "BT": _TOKENS}
        _fwd[grid](x, scale_arg, pos, out, *args, **flags, num_warps=4)
        ctx.save_for_backward(x, scale_arg, pos)
        ctx.config = (args, flags, scale is not None, positions is not None)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, scale_arg, pos = ctx.saved_tensors
        args, flags, has_scale, _ = ctx.config
        tokens, heads = args[:2]
        need_scale = has_scale and ctx.needs_input_grad[1]
        programs = triton.cdiv(tokens, _TOKENS)
        dx = torch.empty_like(x)
        dscale = torch.empty((programs, heads, x.shape[-1]), device=x.device, dtype=torch.float32) if need_scale else x
        _bwd[(programs, heads)](
            x, scale_arg, pos, grad_out.contiguous(), dx, dscale, *args, **flags, NEED_SCALE=need_scale, num_warps=4
        )
        return dx, dscale.sum(0).to(scale_arg.dtype) if need_scale else None, None, None, None, None


def supports_l2_clip(x: torch.Tensor) -> bool:
    """CUDA, and a power-of-two head width."""
    return x.is_cuda and x.dim() >= 3 and x.shape[-1] == triton.next_power_of_2(x.shape[-1]) and x.shape[-1] >= 16


def l2_clip(
    x: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    alpha: float = 0.0,
    n_floor: float = 1.0,
) -> torch.Tensor:
    """``x`` is ``[..., heads, head_width]``, ``scale`` ``[heads, head_width]``, ``positions`` the leading shape (or
    broadcast to it); the result at ``x``'s dtype."""
    return _L2Clip.apply(x, scale, positions, float(threshold), float(alpha), float(n_floor))
