"""The grouped expert path with the routing weight taken inside the GLU combine (``_ROUTING_WEIGHTS_IN_GLU``) against
the weighted unpermute it replaces: the same output and gradients, and nothing of the expert outputs kept."""

import pytest
import torch

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.families.roster import ep_layer_classes
from halo.kernels import moe_permute
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive

# Qwen3.5 stores the fused ``[gate | up]`` pair and has no expert bias, as Inkling-2-Mini.
FAMILY = "qwen3_5_moe"
CASES = (("ep1", "defaults"), ("ep2", "defaults"), ("ep1", "expert_lora"), ("ep2", "fp32_experts"))


def _receive(layer, generator):
    tokens, experts, weights, counts = routed_receive(layer, rows_per_expert=7)
    tokens = torch.randn(tokens.shape, generator=generator).requires_grad_(True)
    weights = torch.rand(weights.shape, generator=generator).requires_grad_(True)
    return tokens, experts, weights, counts


def _run(layer, in_glu: bool):
    """Output and gradients of one compute, and the names of the permute functions it ran. Expert-LoRA dropout draws,
    so the generator is seeded per run."""
    layer._ROUTING_WEIGHTS_IN_GLU = in_glu
    assert layer._weights_in_glu is in_glu
    tokens, experts, weights, counts = _receive(layer, torch.Generator().manual_seed(1))
    torch.manual_seed(2)
    out = layer._compute_experts(tokens, experts, weights, torch.float32, recv_counts=counts)
    functions, node = set(), [out.grad_fn]
    while node:
        fn = node.pop()
        functions.add(type(fn).__name__.removesuffix("Backward"))
        node.extend(parent for parent, _ in fn.next_functions if parent is not None)
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(3))
    out.backward(grad)
    return out.detach(), tokens.grad, weights.grad, functions


@pytest.mark.parametrize(("layout", "variant"), CASES, ids=["-".join(case) for case in CASES])
def test_the_weight_inside_the_combine_matches_the_weighted_unpermute(layout, variant):
    """In fp32, the grouped GEMM's widest type, where the two orders of the multiply agree to rounding."""
    layer = gemm_layer(FAMILY, layout, variant).float()
    out, token_grad, weight_grad, functions = _run(layer, in_glu=True)
    want_out, want_token_grad, want_weight_grad, want_functions = _run(layer, in_glu=False)
    assert "MoEUnpermute" in functions and "MoEWeightedUnpermute" not in functions, functions
    assert "MoEWeightedUnpermute" in want_functions and "MoEUnpermute" not in want_functions, want_functions
    assert weight_grad.abs().max() > 0
    for name, got, want in (
        ("output", out, want_out),
        ("token gradient", token_grad, want_token_grad),
        ("weight gradient", weight_grad, want_weight_grad),
    ):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-7, msg=lambda text, name=name: f"{name}: {text}")


def test_lowp_compute_keeps_the_weighted_unpermute():
    """It quantizes the down projection's input, which the weight would rescale."""
    layer = gemm_layer(FAMILY, "ep2", "mxfp8")
    layer._ROUTING_WEIGHTS_IN_GLU = True
    assert not layer._weights_in_glu


def test_expert_tp_keeps_the_weighted_unpermute():
    """It stores the GLU halves apart, which the packed kernel does not read."""
    layer = gemm_layer(FAMILY, "etp2", "defaults")
    layer._ROUTING_WEIGHTS_IN_GLU = True
    assert not layer._weights_in_glu


def test_an_eager_combine_keeps_the_weighted_unpermute():
    layer = gemm_layer(FAMILY, "ep1", "defaults")
    layer._ROUTING_WEIGHTS_IN_GLU = True
    assert layer._weights_in_glu
    layer._fused_glu_mul = lambda gate, up: torch.nn.functional.silu(gate) * up
    assert not layer._weights_in_glu


def test_only_inkling_2_minis_layer_declares_it():
    """Its experts have no bias, and it is the family the change was measured on."""
    declaring = [cls for cls in ep_layer_classes() if cls._ROUTING_WEIGHTS_IN_GLU]
    assert declaring == [EPInkling2LoopMoELayer]
    assert all("bias" not in root for root in EPInkling2LoopMoELayer.FAMILY.expert_weight_roots)


def test_the_warm_up_runs_the_path_the_compute_takes(monkeypatch):
    """The weighted FFN and the plain unpermute's backward, so neither first launches in a step."""
    ran = []
    backward = moe_permute.MoEUnpermute.backward
    monkeypatch.setattr(
        moe_permute.MoEUnpermute,
        "backward",
        staticmethod(lambda ctx, *grads: ran.append("unpermute") or backward(ctx, *grads)),
    )
    layer = gemm_layer(FAMILY, "ep1", "defaults")
    layer._ROUTING_WEIGHTS_IN_GLU = True
    weighted_ffn = layer._weighted_expert_ffn
    layer._weighted_expert_ffn = lambda *args: ran.append("weighted ffn") or weighted_ffn(*args)
    layer._grouped_expert_ffn = lambda *args: ran.append("unweighted ffn")
    layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, layer.hidden_dim, layer.top_k)
    assert "unpermute" in ran and "weighted ffn" in ran and "unweighted ffn" not in ran, ran


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
