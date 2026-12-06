"""``x * sigmoid(gate)`` at ``x``'s dtype, fused: one kernel each way, fp32 arithmetic rounded once, only the two inputs
saved for the backward (eager keeps the fp32 sigmoid and an fp32 copy of ``x``). Inkling 2's attention output gate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ELEMENTS = 4096
# Triton compiles one more binary where an integer argument is 1 or a multiple of 16. A size or a stride would
# then select a binary no warm-up launched, mid-run, so none of them keys one.


@triton.jit(do_not_specialize=["n"])
def _fwd(x_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    x = tl.load(x_ptr + offs, mask=live, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.load(g_ptr + offs, mask=live, other=0.0).to(tl.float32))
    tl.store(out_ptr + offs, (x * g).to(out_ptr.dtype.element_ty), mask=live)


@triton.jit(do_not_specialize=["n"])
def _bwd(x_ptr, g_ptr, dout_ptr, dx_ptr, dg_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    x = tl.load(x_ptr + offs, mask=live, other=0.0).to(tl.float32)
    g = tl.sigmoid(tl.load(g_ptr + offs, mask=live, other=0.0).to(tl.float32))
    d = tl.load(dout_ptr + offs, mask=live, other=0.0).to(tl.float32)
    tl.store(dx_ptr + offs, (d * g).to(dx_ptr.dtype.element_ty), mask=live)
    tl.store(dg_ptr + offs, (d * x * g * (1.0 - g)).to(dg_ptr.dtype.element_ty), mask=live)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        x, gate = x.contiguous(), gate.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        _fwd[(triton.cdiv(n, _ELEMENTS),)](x, gate, out, n, BLOCK=_ELEMENTS, num_warps=8)
        ctx.save_for_backward(x, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate = ctx.saved_tensors
        dx, dgate = torch.empty_like(x), torch.empty_like(gate)
        n = x.numel()
        _bwd[(triton.cdiv(n, _ELEMENTS),)](x, gate, grad_out.contiguous(), dx, dgate, n, BLOCK=_ELEMENTS, num_warps=8)
        return dx, dgate


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x.float() * sigmoid(gate.float())).to(x.dtype)`` for CUDA tensors of one shape."""
    return _SigmoidGate.apply(x, gate)
