"""Inkling 2's short convolution, fused: ``(conv(x * mask) + x) * out_scale``, the causal depthwise convolution plus
the token itself, its taps static or (the full layers' keys and values) static plus a per-token, per-head weight, then
optionally a per-head norm (the keys' L2 clip, the values' unweighted RMS norm). One kernel each way, fp32 arithmetic
rounded once to the input's dtype, only the inputs saved for the backward. On a packed row, ``positions`` stops the taps at document starts:
the tap ``lag`` tokens back is live while ``lag <= position``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

NORM_NONE, NORM_L2_CLIP, NORM_RMS = 0, 1, 2
# Channels per program without a norm or per-head taps; with either, a program holds one head.
_CHANNELS = 128
_TOKENS_FWD = 32
_TOKENS_BWD = 16


@triton.jit
def _conv_at(
    x_ptr,
    w_ptr,
    dyn_ptr,
    pos_ptr,
    mask_ptr,
    b,
    t,
    c,
    h,
    T,
    C,
    H,
    K: tl.constexpr,
    HAS_DYN: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    """``conv(x * mask)[t] + x[t]`` in fp32, zero for tokens outside the row."""
    live = (t >= 0) & (t < T)
    row = (b * T + t).to(tl.int64)
    acc = tl.load(x_ptr + row[:, None] * C + c[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    if HAS_POS:
        pos = tl.load(pos_ptr + row, mask=live, other=0)
    for lag in tl.static_range(K):
        ok = live & (t >= lag)
        if HAS_POS:
            ok = ok & (pos >= lag)
        src = (b * T + t - lag).to(tl.int64)
        xs = tl.load(x_ptr + src[:, None] * C + c[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        if HAS_MASK:
            xs = xs * tl.load(mask_ptr + src, mask=ok, other=0.0)[:, None]
        w = tl.load(w_ptr + c * K + (K - 1 - lag)).to(tl.float32)[None, :]
        if HAS_DYN:
            w = w + tl.load(dyn_ptr + (row * H + h) * K + lag, mask=live, other=0.0).to(tl.float32)[:, None]
        acc += xs * w
    return acc


@triton.jit
def _norm_fwd(y, param, width: tl.constexpr, NORM: tl.constexpr):
    if NORM == 1:
        n = tl.sqrt(tl.sum(y * y, axis=1))
        y = y * tl.minimum(param / (n + 1e-6), 1.0)[:, None]
    elif NORM == 2:
        y = y * (1.0 / tl.sqrt(tl.sum(y * y, axis=1) / width + param))[:, None]
    return y


@triton.jit
def _norm_bwd(y, d, param, width: tl.constexpr, NORM: tl.constexpr):
    """The gradient at the norm's input ``y`` from the gradient ``d`` at its output."""
    if NORM == 1:
        n = tl.sqrt(tl.sum(y * y, axis=1))
        factor = param / (n + 1e-6)
        dot = tl.sum(d * y, axis=1)
        clipped = d * factor[:, None] - y * (dot * factor / ((n + 1e-6) * tl.maximum(n, 1e-30)))[:, None]
        d = tl.where((factor < 1.0)[:, None], clipped, d)
    elif NORM == 2:
        r = 1.0 / tl.sqrt(tl.sum(y * y, axis=1) / width + param)
        dot = tl.sum(d * y, axis=1)
        d = d * r[:, None] - y * (r * r * r * dot / width)[:, None]
    return d


# Triton compiles one more binary where an integer argument is 1 or a multiple of 16. The length changes from batch to
# batch, so it keys none. The width and the head count are the model's: the warm-up launches their binary, and the
# width's key is what lets a row load as whole vectors.
_UNKEYED = ["T"]


@triton.jit(do_not_specialize=_UNKEYED)
def _fwd(
    x_ptr,
    w_ptr,
    dyn_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    T,
    C,
    H,
    out_scale,
    param,
    K: tl.constexpr,
    NORM: tl.constexpr,
    HAS_DYN: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    b = tl.program_id(2)
    h = tl.program_id(1)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = h * BC + tl.arange(0, BC)
    y = _conv_at(x_ptr, w_ptr, dyn_ptr, pos_ptr, mask_ptr, b, t, c, h, T, C, H, K, HAS_DYN, HAS_POS, HAS_MASK)
    y = _norm_fwd(y * out_scale, param, BC, NORM)
    row = (b * T + t).to(tl.int64)
    # Rounded to the input's dtype whatever dtype the output holds it in.
    y = y.to(x_ptr.dtype.element_ty).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row[:, None] * C + c[None, :], y, mask=(t < T)[:, None])


@triton.jit
def _grad_at(
    x_ptr,
    w_ptr,
    dyn_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    b,
    t,
    c,
    h,
    T,
    C,
    H,
    out_scale,
    param,
    K: tl.constexpr,
    NORM: tl.constexpr,
    HAS_DYN: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BC: tl.constexpr,
):
    """The gradient at ``conv(x * mask)[t] + x[t]``, zero past the row's end. The incoming gradient is rounded to
    the input's dtype, as the cast of a wider output back to it would round it."""
    row = (b * T + t).to(tl.int64)
    d = tl.load(dout_ptr + row[:, None] * C + c[None, :], mask=(t < T)[:, None], other=0.0)
    d = d.to(x_ptr.dtype.element_ty).to(tl.float32)
    if NORM != 0:
        y = _conv_at(x_ptr, w_ptr, dyn_ptr, pos_ptr, mask_ptr, b, t, c, h, T, C, H, K, HAS_DYN, HAS_POS, HAS_MASK)
        d = _norm_bwd(y * out_scale, d, param, BC, NORM)
    return d * out_scale


@triton.jit(do_not_specialize=_UNKEYED)
def _bwd(
    x_ptr,
    w_ptr,
    dyn_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    dx_ptr,
    dw_ptr,
    ddyn_ptr,
    T,
    C,
    H,
    out_scale,
    param,
    K: tl.constexpr,
    NORM: tl.constexpr,
    HAS_DYN: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NEED_W: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    """``dx[s] = g[s] + mask[s] sum_lag live(s + lag, lag) w[s + lag, lag] g[s + lag]``, ``g`` the gradient at the
    convolution's output; with ``NEED_W`` this program's sums ``g[t] x[t - lag] mask[t - lag]`` per channel and tap,
    and with per-head taps their sums over the head per token and tap."""
    b = tl.program_id(2)
    h = tl.program_id(1)
    pid_t = tl.program_id(0)
    s = pid_t * BT + tl.arange(0, BT)
    c = h * BC + tl.arange(0, BC)
    g = _grad_at(
        x_ptr,
        w_ptr,
        dyn_ptr,
        pos_ptr,
        mask_ptr,
        dout_ptr,
        b,
        s,
        c,
        h,
        T,
        C,
        H,
        out_scale,
        param,
        K,
        NORM,
        HAS_DYN,
        HAS_POS,
        HAS_MASK,
        BC,
    )
    conv = tl.zeros((BT, BC), dtype=tl.float32)
    for lag in tl.static_range(K):
        t = s + lag
        ok = t < T
        trow = (b * T + t).to(tl.int64)
        if HAS_POS:
            ok = ok & (tl.load(pos_ptr + trow, mask=ok, other=0) >= lag)
        if lag == 0:
            g_t = g
        else:
            g_t = _grad_at(
                x_ptr,
                w_ptr,
                dyn_ptr,
                pos_ptr,
                mask_ptr,
                dout_ptr,
                b,
                t,
                c,
                h,
                T,
                C,
                H,
                out_scale,
                param,
                K,
                NORM,
                HAS_DYN,
                HAS_POS,
                HAS_MASK,
                BC,
            )
        w = tl.load(w_ptr + c * K + (K - 1 - lag)).to(tl.float32)[None, :]
        if HAS_DYN:
            w = w + tl.load(dyn_ptr + (trow * H + h) * K + lag, mask=ok, other=0.0).to(tl.float32)[:, None]
        conv += tl.where(ok[:, None], g_t, 0.0) * w
    row = (b * T + s).to(tl.int64)
    if HAS_MASK:
        conv = conv * tl.load(mask_ptr + row, mask=s < T, other=0.0)[:, None]
    tl.store(dx_ptr + row[:, None] * C + c[None, :], (g + conv).to(dx_ptr.dtype.element_ty), mask=(s < T)[:, None])
    if NEED_W or HAS_DYN:
        part = (b * tl.num_programs(0) + pid_t).to(tl.int64)
        for lag in tl.static_range(K):
            ok = (s < T) & (s >= lag)
            if HAS_POS:
                ok = ok & (tl.load(pos_ptr + row, mask=s < T, other=0) >= lag)
            src = (b * T + s - lag).to(tl.int64)
            xs = tl.load(x_ptr + src[:, None] * C + c[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            if HAS_MASK:
                xs = xs * tl.load(mask_ptr + src, mask=ok, other=0.0)[:, None]
            if NEED_W:
                tl.store(dw_ptr + (part * C + c) * K + (K - 1 - lag), tl.sum(g * xs, axis=0))
            if HAS_DYN:
                ddyn = tl.sum(g * xs, axis=1)
                tl.store(ddyn_ptr + (row * H + h) * K + lag, ddyn.to(ddyn_ptr.dtype.element_ty), mask=s < T)


def _block(norm: int, head_width: int | None, dynamic: bool) -> int | None:
    return head_width if norm != NORM_NONE or dynamic else _CHANNELS


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, dynamic, positions, mask, norm, param, head_width, out_dtype):
        batch, length, width = x.shape
        x, weight = x.contiguous(), weight.contiguous()
        block = _block(norm, head_width, dynamic is not None)
        kernel = weight.shape[-1]
        dyn = dynamic.contiguous() if dynamic is not None else x
        pos = positions.expand(batch, length).contiguous() if positions is not None else x
        mask_f = mask.to(torch.float32).expand(batch, length).contiguous() if mask is not None else x
        flags = {
            "K": kernel,
            "NORM": norm,
            "HAS_DYN": dynamic is not None,
            "HAS_POS": positions is not None,
            "HAS_MASK": mask is not None,
        }
        scale = ((2 if dynamic is not None else 1) * kernel + 1) ** -0.5
        args = (length, width, width // block, scale, param)
        out = torch.empty_like(x, dtype=out_dtype)
        grid = (triton.cdiv(length, _TOKENS_FWD), width // block, batch)
        _fwd[grid](x, weight, dyn, pos, mask_f, out, *args, **flags, BT=_TOKENS_FWD, BC=block, num_warps=4)
        ctx.save_for_backward(x, weight, dyn, pos, mask_f)
        ctx.config = (args, flags, block)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, dyn, pos, mask_f = ctx.saved_tensors
        args, flags, block = ctx.config
        batch, length, width = x.shape
        need_w = ctx.needs_input_grad[1]
        programs = triton.cdiv(length, _TOKENS_BWD)
        dx = torch.empty_like(x)
        dw = torch.empty((batch * programs, width, flags["K"]), device=x.device, dtype=torch.float32) if need_w else x
        ddyn = torch.empty_like(dyn) if flags["HAS_DYN"] else x
        grid = (programs, width // block, batch)
        _bwd[grid](
            x,
            weight,
            dyn,
            pos,
            mask_f,
            grad_out.contiguous(),
            dx,
            dw,
            ddyn,
            *args,
            **flags,
            NEED_W=need_w,
            BT=_TOKENS_BWD,
            BC=block,
            num_warps=4,
        )
        dweight = dw.sum(0).to(weight.dtype) if need_w else None
        return dx, dweight, ddyn if flags["HAS_DYN"] else None, None, None, None, None, None, None


def supports_short_convolution(
    x: torch.Tensor, norm: int = NORM_NONE, head_width: int | None = None, dynamic: bool = False
) -> bool:
    """CUDA, and channels in whole tiles: one power-of-two head with a norm or per-head taps, 128 otherwise."""
    if not x.is_cuda or x.dim() != 3:
        return False
    block = _block(norm, head_width, dynamic)
    return block is not None and block == triton.next_power_of_2(block) and x.shape[-1] % block == 0


def short_convolution(
    x: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    norm: int = NORM_NONE,
    param: float = 0.0,
    head_width: int | None = None,
    dynamic: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``norm((conv(x * mask) + x) * out_scale)`` at ``x``'s dtype. ``x`` is ``[batch, tokens, channels]``, ``weight``
    ``[channels, K]`` (``conv1d.weight[:, 0]``, tap ``K - 1`` on the token itself), ``positions`` and ``mask``
    ``[batch or 1, tokens]``. ``dynamic`` (``[batch, tokens, heads, K]``, tap ``lag`` at index ``lag``) adds a
    per-token tap shared by each ``head_width`` channels, and ``out_scale`` is then ``1 / sqrt(2K + 1)``, else
    ``1 / sqrt(K + 1)``. ``param`` is the L2 clip's threshold or the RMS norm's eps, applied per ``head_width``.
    ``out_dtype`` returns the same values, rounded to ``x``'s dtype, held in a wider dtype: what a caller that
    widens the result next would get, without its cast either way."""
    return _ShortConvolution.apply(x, weight, dynamic, positions, mask, norm, float(param), head_width, out_dtype)
