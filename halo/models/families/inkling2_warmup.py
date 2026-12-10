"""Load-time warm-up of the fused kernels Inkling 2's patched forwards run (``halo/models/families/inkling2.py``): one
launch, forward and backward, of every binary the model's own modules can select, so no step compiles one."""

from __future__ import annotations

import itertools
import logging

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch import nn

from halo.kernels.block_residual import BLOCK_RESIDUAL_WIDTH, block_attention_residual
from halo.kernels.l2_clip import l2_clip, supports_l2_clip
from halo.kernels.message_gate import gate_combine, norm_pair
from halo.kernels.short_convolution import (
    NORM_L2_CLIP,
    NORM_NONE,
    NORM_RMS,
    short_convolution,
    supports_short_convolution,
)
from halo.kernels.sigmoid_gate import sigmoid_gate
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)


def _classes(name: str) -> tuple[type, ...]:
    return (getattr(inkling2_modeling, f"Inkling2{name}"), getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"))


def _zeros(device: torch.device, dtype: torch.dtype, *shape: int, trained: bool = True) -> torch.Tensor:
    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=trained)


def _warm_block_residual(device, dtype, partial_dtype, hidden: int, queries: int, n_blocks: int) -> None:
    if hidden % BLOCK_RESIDUAL_WIDTH:
        return
    stacked = partial_dtype is None  # the messages' launch: the partial state is the last of one stack
    blocks = _zeros(device, dtype, 1, n_blocks + stacked, hidden)
    partial = None if stacked else _zeros(device, partial_dtype, 1, hidden)
    query = _zeros(device, torch.float32, queries, hidden)
    block_attention_residual(blocks, partial, query, 1e-6).sum().backward()


def _warm_message_gate(device, hidden: int, down_dtype, forget_dtype, message_dtype) -> None:
    hidden_states, message = (_zeros(device, torch.float32, 1, hidden) for _ in range(2))
    gate_input = norm_pair(hidden_states, message, 1e-6, down_dtype)
    logits = (_zeros(device, dtype, 1, hidden) for dtype in (forget_dtype, message_dtype))
    (gate_input.sum().float() + gate_combine(*logits, hidden_states, message).sum()).backward()


def _warm_sigmoid_gate(device, dtype, gate_dtype, width: int) -> None:
    # The kernel keys a binary on an element count that is a multiple of 16: one row of the layer's width, and 16
    # rows for a width that is no such multiple.
    for rows in (1, 16):
        sigmoid_gate(_zeros(device, dtype, rows, width), _zeros(device, gate_dtype, rows, width)).sum().backward()


def _warm_l2_clip(device, dtype, scale_dtype, width: int, positioned: bool) -> None:
    states = _zeros(device, dtype, 1, 1, 1, width)
    if not supports_l2_clip(states):
        return
    positions = torch.zeros(1, 1, dtype=torch.long, device=device) if positioned else None
    for trained in (True, False):
        scale = None if scale_dtype is None else _zeros(device, scale_dtype, 1, width, trained=trained)
        l2_clip(states, 1.0, scale, positions, 0.1, 1.0).sum().backward()


def _warm_short_convolution(
    device, dtype, weight_dtype, dynamic_dtype, width: int, taps: int, norm: int, head: int | None, out_dtype=None
) -> None:
    """With and without document positions and a padding mask, which a packed or a padded step brings, on a trained and
    on a frozen weight, which an adapter decides after the load. ``out_dtype`` is the dtype a layer has it write."""
    states = _zeros(device, dtype, 1, taps, width)
    if not supports_short_convolution(states, norm, head, dynamic_dtype is not None):
        return
    dynamic = None if dynamic_dtype is None else _zeros(device, dynamic_dtype, 1, taps, width // head, taps)
    for positioned, masked, trained in itertools.product((False, True), repeat=3):
        positions = torch.zeros(1, taps, dtype=torch.long, device=device) if positioned else None
        mask = torch.ones(1, taps, device=device) if masked else None
        weight = _zeros(device, weight_dtype, width, taps, trained=trained)
        short_convolution(states, weight, positions, mask, norm, 1.0, head, dynamic, out_dtype).sum().backward()


def _layer_layouts(layer: nn.Module) -> set[tuple]:
    """The kernel launches of one decoder layer's modules, at the dtype its attention's output projection runs in."""
    weight = layer.self_attn.o_proj.linear.weight
    device, dtype = weight.device, weight.dtype
    static, clip = _classes("ShortConvolution"), _classes("L2Clip")
    layouts = set()
    for module in layer.modules():
        if isinstance(module, _classes("KeyValueProjection")):
            convolution, keyed = module.sconv, isinstance(module.norm, clip)
            fixed = isinstance(convolution, static)
            taps_weight = convolution.conv1d.weight if fixed else convolution.static_weight
            dynamic_dtype = None if fixed else convolution.weight_proj.weight.dtype
            norm = NORM_L2_CLIP if keyed else NORM_RMS
            layouts.add(
                (
                    _warm_short_convolution,
                    device,
                    dtype,
                    taps_weight.dtype,
                    dynamic_dtype,
                    taps_weight.shape[0] if fixed else convolution.num_heads * module.head_dim,
                    convolution.conv_kernel_size,
                    norm,
                    module.head_dim,
                )
            )
            if keyed:  # the clip a key runs on its own where its convolution cannot run fused
                layouts.add((_warm_l2_clip, device, dtype, None, module.head_dim, False))
        elif isinstance(module, static) and module.conv1d.bias is None:
            weight = module.conv1d.weight
            # The layer's own two write fp32 for its residual (``_decoder_layer_forward``).
            layer_level = module in (layer.post_attention_convolution, layer.post_mlp_convolution)
            layouts.add(
                (
                    _warm_short_convolution,
                    device,
                    dtype,
                    weight.dtype,
                    None,
                    weight.shape[0],
                    module.conv_kernel_size,
                    NORM_NONE,
                    None,
                    torch.float32 if layer_level else None,
                )
            )
        elif isinstance(module, (*_classes("ScaledL2Clip"), *_classes("LogScaledL2Clip"))):
            positioned = isinstance(module, _classes("LogScaledL2Clip"))
            layouts.add((_warm_l2_clip, device, dtype, module.scale.dtype, module.scale.shape[-1], positioned))
        elif isinstance(module, _classes("GatedOutputProjection")):
            gate_weight = module.gate_proj.weight
            layouts.add((_warm_sigmoid_gate, device, dtype, gate_weight.dtype, gate_weight.shape[0]))
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            dtypes = (m.weight.dtype for m in (module.down_proj, module.forget_gate_proj, module.message_gate_proj))
            layouts.add((_warm_message_gate, device, module.forget_gate_proj.weight.shape[0], *dtypes))
    return layouts


def _residual_layout(
    residual: nn.Module, weight: torch.Tensor, partial_dtype: torch.dtype | None, n_blocks: int
) -> tuple:
    """A residual's launch over ``n_blocks`` finished states at the dtype of ``weight``, its queries one ``[hidden]``
    row, ``[queries, hidden]`` or, for the messages, ``[loop layers, 4, hidden]``. The messages read their partial
    state from the stack of the finished ones, and name no dtype for it."""
    query = residual.query
    queries = query.shape[-2] if query.dim() > 1 else 1
    return (_warm_block_residual, weight.device, weight.dtype, partial_dtype, query.shape[-1], queries, n_blocks)


def inkling2_kernel_layouts(model: nn.Module) -> set[tuple]:
    """``(warm-up, device, ...)`` per kernel launch the Inkling 2 modules of ``model`` can select. A residual
    attends over the block states finished before its call, which the layers' block boundaries count: a looped pass
    restarts from the count before the loop, so the layers in order see every count."""
    layouts = set()
    for text_model in model.modules():
        if not isinstance(getattr(text_model, "final_input", None), _classes("BlockAttentionResidual")):
            continue
        blocks, loop_blocks, weight = 0, 0, None
        config = text_model.config
        loop = range(getattr(config, "loop_layer_index_start", 0), getattr(config, "loop_layer_index_end", 0))
        for index, layer in enumerate(text_model.layers):
            blocks_before = blocks
            blocks += layer.is_block_boundary
            loop_blocks += layer.is_block_boundary and index in loop
            weight = layer.self_attn.o_proj.linear.weight
            layouts |= _layer_layouts(layer)
            if layer.attention_input is not None:
                layouts.add(_residual_layout(layer.attention_input, weight, weight.dtype, blocks_before))
            # The layer hands its MLP's residual an fp32 state.
            layouts.add(_residual_layout(layer.mlp_input, weight, torch.float32, blocks))
        if weight is not None:
            layouts.add(_residual_layout(text_model.final_input, weight, weight.dtype, blocks))
            if hasattr(text_model, "message_input"):  # over the previous pass's loop blocks, less its first
                layouts.add(_residual_layout(text_model.message_input, weight, None, max(loop_blocks - 1, 0)))
    return layouts


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Launch every binary the fused kernels of ``model``'s Inkling 2 modules on CUDA can select. Rank-local, no
    collective. A run of one process skips it: nothing waits on its first step, so its kernels compile there at first
    use, as its attention kernels do (``warm_attention_kernels``)."""
    if get_global_world_size() < 2:
        return
    layouts = [layout for layout in inkling2_kernel_layouts(model) if layout[1].type == "cuda"]
    for warm, *layout in sorted(layouts, key=lambda layout: (layout[0].__name__, str(layout[1:]))):
        warm(*layout)
    if layouts:
        logger.info(f"Compiled Inkling 2's fused kernels at {len(layouts)} layout(s)")
