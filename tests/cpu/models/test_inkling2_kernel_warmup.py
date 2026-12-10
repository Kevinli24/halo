#!/usr/bin/env python
"""Inkling 2's load-time kernel warm-up: the family patches register it, the block-residual layouts it reads off a
model are the calls a forward makes (blocks, queries and dtypes, for Inkling 2 and for Inkling-2-Mini's loop), it
launches the CUDA layouts only, and a run of one process launches none. The kernels run in ``tests/gpu/models``."""

import pytest
import torch

from halo.models import kernel_warmups
from halo.models.families import inkling2_warmup
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_warmup import inkling2_kernel_layouts, warm_inkling2_kernels
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

CUDA = torch.device("cuda", 0)


def test_the_family_patches_register_the_warm_up_once(monkeypatch):
    monkeypatch.setattr(kernel_warmups, "_warmups", [])
    apply_inkling2_patches()
    apply_inkling2_patches()
    assert kernel_warmups._warmups == [warm_inkling2_kernels]


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_residual_layouts_are_the_calls_of_a_forward(family):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).eval()
    residuals = inkling2_warmup._classes("BlockAttentionResidual")
    called = set()

    def record(module, arguments):
        blocks, partial, *loop_layer = arguments
        if loop_layer and partial is not None:
            return  # the decoder's call, which reads nothing: it hands back the stack a layer then reads
        if loop_layer:  # a looped layer's read of the stack, whose last state is the partial one
            called.add((blocks.dtype, None, blocks.shape[-1], 4, blocks.shape[-2] - 1))
            return
        queries = module.query.numel() // partial.shape[-1]
        called.add((blocks.dtype, partial.dtype, partial.shape[-1], queries, blocks.shape[-2]))

    for module in model.modules():
        if isinstance(module, residuals) or type(module).__name__.endswith("MessageAttentionResidual"):
            module.register_forward_pre_hook(record)
    with torch.no_grad():
        model(input_ids=torch.randint(3, model.config.vocab_size, (1, 24)), use_cache=False)
    listed = {
        layout[2:] for layout in inkling2_kernel_layouts(model) if layout[0] is inkling2_warmup._warm_block_residual
    }
    assert called and listed == called, (sorted(listed - called, key=str), sorted(called - listed, key=str))


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_every_fused_module_of_a_layer_has_a_layout(family):
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    warmed = {layout[0] for layout in inkling2_kernel_layouts(model)}
    expected = {"_warm_block_residual", "_warm_l2_clip", "_warm_short_convolution", "_warm_sigmoid_gate"}
    assert {warm.__name__ for warm in warmed} == expected | ({"_warm_message_gate"} if "loop" in family else set())
    assert {layout[1] for layout in inkling2_kernel_layouts(model)} == {torch.device("cpu")}
    assert inkling2_kernel_layouts(torch.nn.Linear(2, 2)) == set()


@pytest.mark.parametrize(("world_size", "launched"), [(1, []), (2, [(CUDA, 1)])])
def test_it_launches_the_cuda_layouts_of_a_run_of_several_processes(monkeypatch, world_size, launched):
    calls = []

    def probe(*layout):
        calls.append(layout)

    layouts = {(probe, CUDA, 1), (probe, torch.device("cpu"), 2)}
    monkeypatch.setattr(inkling2_warmup, "inkling2_kernel_layouts", lambda model: layouts)
    monkeypatch.setattr(inkling2_warmup, "get_global_world_size", lambda: world_size)
    warm_inkling2_kernels(torch.nn.Linear(2, 2))
    assert calls == launched


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
