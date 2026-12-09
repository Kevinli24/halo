"""PEFT's LoRA ``Linear`` forward for the plain case, in three matmuls. Every other case (dropout, DoRA and other
variants, several or mixed adapters, hooks on a projection, autocast, another base than ``nn.Linear``) runs
upstream's forward and logs why, once. A merged or disabled adapter has no adapter arithmetic and logs nothing."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear
from torch.autograd.function import once_differentiable

from halo.log import warn_once
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

UPSTREAM_LORA_LINEAR_FORWARD = Linear.forward
_warned_fallbacks: set[str] = set()

LeanProjections = tuple[torch.nn.Linear, torch.nn.Linear, torch.nn.Linear, float]


def _plain(module: torch.nn.Module) -> bool:
    """An ``nn.Linear`` nothing wraps or hooks: its call is its matmul (an FSDP2 unshard or a profiler hook is not)."""
    return type(module) is torch.nn.Linear and not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _lean_projections(layer: Linear, x: torch.Tensor) -> LeanProjections | str | None:
    """The base and the one active adapter's ``A`` and ``B`` with its scaling. Where upstream's forward does more than
    ``base(x) + scaling * B(A(x))``, or a matmul here would not see what the modules' calls do: the reason, or None
    for an adapter that is merged or disabled."""
    if layer.disable_adapters or layer.merged:
        return None
    adapters = layer.active_adapters
    if type(layer) is not Linear or len(adapters) != 1:
        return "a LoRA subclass, or not exactly one active adapter"
    adapter = adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant:
        return "a LoRA variant such as DoRA"
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    if type(layer.lora_dropout[adapter]) is not torch.nn.Identity:
        return "lora_dropout above 0"
    if not (_plain(base) and _plain(lora_a) and _plain(lora_b)) or lora_a.bias is not None or lora_b.bias is not None:
        return "a projection that is hooked, biased or not an nn.Linear"
    dtype = x.dtype
    if x.dim() < 2 or not dtype.is_floating_point or torch.is_autocast_enabled(x.device.type):
        return "an input that is one-dimensional, not floating point or under autocast"
    if base.weight.dtype != dtype or lora_a.weight.dtype != dtype or lora_b.weight.dtype != dtype:
        return "an input and weights of different dtypes"
    return base, lora_a, lora_b, layer.scaling[adapter]


class _LoraLinear(torch.autograd.Function):
    """``x W^T + bias + scaling (x A^T) B^T`` on 2-D ``x`` as one node. Its backward folds the scaling into the two
    adapter matmuls and the input's two gradients into one ``addmm``, where autograd's own nodes scale each adapter
    gradient and sum the input's two gradients in three more passes."""

    @staticmethod
    def forward(ctx, x, weight, bias, a, b, scaling):
        down = F.linear(x, a)
        ctx.save_for_backward(x, weight, a, b, down)
        ctx.scaling = scaling
        # A fresh 2-D result, so the in-place addmm rewrites no view.
        return F.linear(x, weight, bias).addmm_(down, b.t(), alpha=scaling)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, a, b, down = ctx.saved_tensors
        need_x, need_weight, need_bias, need_a, need_b, _ = ctx.needs_input_grad
        back = grad @ b if need_x or need_a else None
        return (
            torch.addmm(grad @ weight, back, a, alpha=ctx.scaling) if need_x else None,
            grad.t() @ x if need_weight else None,
            grad.sum(0) if need_bias else None,
            # At beta 0 the first argument only shapes the result.
            torch.addmm(a, back.t(), x, beta=0, alpha=ctx.scaling) if need_a else None,
            torch.addmm(b, grad.t(), down, beta=0, alpha=ctx.scaling) if need_b else None,
            None,
        )


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``x W^T``, ``x A^T`` and one in-place ``addmm`` that adds ``scaling (x A^T) B^T``, five matmuls on the way
    back (``_LoraLinear``). Upstream runs the base, the dropout and the two adapter projections as module calls, then
    scales the adapter output and adds it: two more passes over the output and several times the host work per
    call."""
    projections = "arguments beyond the input" if args or kwargs else _lean_projections(self, x)
    if not isinstance(projections, tuple):
        if projections is not None and is_global_main_process():
            message = "A LoRA Linear runs PEFT's own forward: %s."
            warn_once(logger, _warned_fallbacks, projections, message, projections)
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    base, lora_a, lora_b, scaling = projections
    rows = x.reshape(-1, x.shape[-1])
    result = _LoraLinear.apply(rows, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling)
    return result.view(*x.shape[:-1], -1)


def apply_lean_lora_linear() -> None:
    """Install the forward on PEFT's LoRA ``Linear``, once."""
    if Linear.forward is _lora_linear_forward:
        return
    verify_upstream_parameters(Linear.forward, ("self", "x", "args", "kwargs"), "_lora_linear_forward")
    patch_layer_forward(Linear, _lora_linear_forward)
