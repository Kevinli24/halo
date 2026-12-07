"""The lean LoRA ``Linear`` forward computes upstream's ``base(x) + scaling * B(A(x))`` with its gradients, and every
case upstream's forward does more than that runs upstream's forward and says why once."""

import inspect
import logging

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear

from halo.model_loading.parallel import peft_setup
from halo.models import lora_linear
from halo.models.lora_linear import UPSTREAM_LORA_LINEAR_FORWARD, _lean_projections, apply_lean_lora_linear


class _Net(nn.Module):
    def __init__(self, bias: bool):
        super().__init__()
        self.proj = nn.Linear(24, 40, bias=bias)

    def forward(self, x):
        return self.proj(x)


def _layer(*, bias: bool = False, dtype=torch.float32, **config) -> LoraLinear:
    torch.manual_seed(0)
    model = get_peft_model(_Net(bias), LoraConfig(r=4, lora_alpha=12, target_modules=["proj"], **config))
    layer = model.base_model.model.proj
    assert type(layer) is LoraLinear
    torch.nn.init.normal_(layer.lora_B["default"].weight, std=0.3)  # PEFT starts B at zero
    return layer.to(dtype)


@pytest.fixture(autouse=True)
def _installed(monkeypatch):
    apply_lean_lora_linear()
    assert LoraLinear.forward is lora_linear._lora_linear_forward
    monkeypatch.setattr(lora_linear, "_warned_fallbacks", set())


def _both(layer: LoraLinear, x: torch.Tensor):
    results = []
    for forward in (LoraLinear.forward, UPSTREAM_LORA_LINEAR_FORWARD):
        layer.zero_grad(set_to_none=True)
        inputs = x.clone().requires_grad_(True)
        out = forward(layer, inputs)
        out.square().sum().backward()
        grads = [inputs.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]
        results.append([out.detach(), *(g.clone() for g in grads)])
    return results


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("shape", [(5, 24), (2, 7, 24), (2, 3, 4, 24)])
def test_matches_upstream_output_and_gradients(bias, shape):
    layer = _layer(bias=bias)
    x = torch.randn(*shape)
    assert isinstance(_lean_projections(layer, x), tuple)
    lean, upstream = _both(layer, x)
    for got, want in zip(lean, upstream, strict=True):
        assert got.shape == want.shape
        # fp32 on both paths, summed in another order.
        assert (got - want).norm() <= 1e-5 * want.norm()


def test_bf16_rounds_once_where_upstream_rounds_three_times():
    layer = _layer(dtype=torch.bfloat16)
    x = torch.randn(3, 9, 24).bfloat16()
    lean, upstream = _both(layer, x)
    exact = _both(_layer(dtype=torch.float64), x.double())[1][0]
    lean_error = (lean[0].double() - exact).norm()
    upstream_error = (upstream[0].double() - exact).norm()
    assert lean_error <= 1.05 * upstream_error, (lean_error, upstream_error)
    torch.testing.assert_close(lean[0].float(), upstream[0].float(), rtol=5e-2, atol=5e-2)


def test_a_frozen_input_still_trains_the_adapter():
    layer = _layer()
    out = LoraLinear.forward(layer, torch.randn(4, 24))
    out.sum().backward()
    assert layer.lora_A["default"].weight.grad is not None and layer.lora_B["default"].weight.grad is not None


@pytest.mark.parametrize(
    "change",
    ["dropout", "dora", "merged", "disabled", "hook", "second_adapter", "autocast", "dtype", "one_dim"],
)
def test_every_other_case_runs_upstream_and_says_why_once(change, monkeypatch, caplog):
    layer = _layer(
        **({"lora_dropout": 0.1} if change == "dropout" else {"use_dora": True} if change == "dora" else {})
    )
    x = torch.randn(3, 24)
    if change == "merged":
        layer.merge()
    elif change == "disabled":
        layer.enable_adapters(False)
    elif change == "hook":
        layer.base_layer.register_forward_hook(lambda module, args, output: None)
    elif change == "second_adapter":
        monkeypatch.setattr(LoraLinear, "active_adapters", property(lambda self: ["default", "other"]))
    elif change == "dtype":
        x = x.double()
    elif change == "one_dim":
        x = x[0]
    calls = []
    monkeypatch.setattr(
        lora_linear, "UPSTREAM_LORA_LINEAR_FORWARD", lambda self, x, *a, **k: calls.append(1) or x.new_zeros(())
    )
    with caplog.at_level(logging.WARNING, logger=lora_linear.__name__):
        for _ in range(2):
            if change == "autocast":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    LoraLinear.forward(layer, x)
            else:
                LoraLinear.forward(layer, x)
    assert calls == [1, 1], change
    logged = [record for record in caplog.records if "PEFT's own forward" in record.getMessage()]
    # A merged or a disabled adapter has no adapter arithmetic to speed up.
    assert len(logged) == (0 if change in ("merged", "disabled") else 1), change


def test_a_keyword_argument_runs_upstream(monkeypatch):
    layer = _layer()
    calls = []
    monkeypatch.setattr(
        lora_linear, "UPSTREAM_LORA_LINEAR_FORWARD", lambda self, x, *a, **k: calls.append(k) or x.new_zeros(())
    )
    LoraLinear.forward(layer, torch.randn(2, 24), adapter_names=["default", "default"])
    assert calls == [{"adapter_names": ["default", "default"]}]


def test_the_adapter_config_installs_it():
    """Every training script builds its adapter config through ``build_peft_config``, whoever wraps the model after."""
    assert "apply_lean_lora_linear()" in inspect.getsource(peft_setup.build_peft_config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
