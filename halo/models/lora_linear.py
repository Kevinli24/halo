"""PEFT's LoRA ``Linear`` forward for the plain case, in three matmuls. Every other case (dropout, DoRA and other
variants, several or mixed adapters, a merged or disabled adapter, hooks on a projection, autocast, another base
than ``nn.Linear``) runs upstream's forward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

UPSTREAM_LORA_LINEAR_FORWARD = Linear.forward


def _plain(module: torch.nn.Module) -> bool:
    """An ``nn.Linear`` nothing wraps or hooks: its call is its matmul (an FSDP2 unshard or a profiler hook is not)."""
    return type(module) is torch.nn.Linear and not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _lean_projections(
    layer: Linear, x: torch.Tensor
) -> tuple[torch.nn.Linear, torch.nn.Linear, torch.nn.Linear, float] | None:
    """The base and the one active adapter's ``A`` and ``B`` with its scaling, or None where upstream's forward does
    more than ``base(x) + scaling * B(A(x))`` or a matmul here would not see what the modules' calls do."""
    if type(layer) is not Linear or layer.disable_adapters or layer.merged:
        return None
    adapters = layer.active_adapters
    if len(adapters) != 1:
        return None
    adapter = adapters[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant:
        return None
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[adapter], layer.lora_B[adapter]
    if type(layer.lora_dropout[adapter]) is not torch.nn.Identity:
        return None
    if not (_plain(base) and _plain(lora_a) and _plain(lora_b)) or lora_a.bias is not None or lora_b.bias is not None:
        return None
    dtype = x.dtype
    if x.dim() < 2 or not dtype.is_floating_point or torch.is_autocast_enabled(x.device.type):
        return None
    if base.weight.dtype != dtype or lora_a.weight.dtype != dtype or lora_b.weight.dtype != dtype:
        return None
    return base, lora_a, lora_b, layer.scaling[adapter]


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``x W^T``, ``x A^T`` and one in-place ``addmm`` that adds ``scaling (x A^T) B^T``. Upstream runs the base,
    the dropout and the two adapter projections as module calls, then scales the adapter output and adds it: two
    more passes over the output and several times the host work per call."""
    projections = None if args or kwargs else _lean_projections(self, x)
    if projections is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    base, lora_a, lora_b, scaling = projections
    rows = x.reshape(-1, x.shape[-1])
    # A fresh 2-D result, so the in-place addmm rewrites no view and no tensor a backward reads.
    result = F.linear(rows, base.weight, base.bias)
    result.addmm_(F.linear(rows, lora_a.weight), lora_b.weight.t(), alpha=scaling)
    return result.view(*x.shape[:-1], -1)


def apply_lean_lora_linear() -> None:
    """Install the forward on PEFT's LoRA ``Linear``, once."""
    if Linear.forward is _lora_linear_forward:
        return
    verify_upstream_parameters(Linear.forward, ("self", "x", "args", "kwargs"), "_lora_linear_forward")
    patch_layer_forward(Linear, _lora_linear_forward)
