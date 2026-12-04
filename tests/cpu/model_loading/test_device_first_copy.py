"""The device-first checkpoint copy returns what transformers' own copy returns, replaces it only inside its scope,
and is the copy a verified load runs."""

import pytest
import torch
from transformers import AutoModelForCausalLM, core_model_loading
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.model_loading import device_first_copy
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from tests.common.models import TINY_QWEN3_CONFIG

_UPSTREAM = core_model_loading._materialize_copy


def _stored(dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    if dtype == torch.uint8:
        return torch.arange(256, dtype=torch.uint8).repeat(3)
    if dtype == torch.float8_e4m3fn:
        return torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return torch.randn(4, 64).to(dtype)


@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        (torch.uint8, torch.bfloat16),
        (torch.float8_e4m3fn, torch.bfloat16),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, None),
    ],
)
def test_copy_matches_transformers(stored, asked):
    tensor = _stored(stored)
    ours = device_first_copy._device_first_copy(tensor, "cpu", asked)
    theirs = _UPSTREAM(tensor, "cpu", asked)
    assert ours.dtype == theirs.dtype
    assert ours.device == theirs.device
    assert torch.equal(ours.float().nan_to_num(), theirs.float().nan_to_num())
    assert torch.equal(ours.float().isnan(), theirs.float().isnan())


def test_scope_replaces_then_restores():
    with device_first_copy.cast_on_target_device():
        assert core_model_loading._materialize_copy is device_first_copy._device_first_copy
    assert core_model_loading._materialize_copy is _UPSTREAM


def test_scope_restores_after_a_failed_load():
    with pytest.raises(RuntimeError, match="load failed"), device_first_copy.cast_on_target_device():
        raise RuntimeError("load failed")
    assert core_model_loading._materialize_copy is _UPSTREAM


def test_a_verified_load_copies_device_first(tmp_path, monkeypatch):
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(CONFIG_MAPPING["qwen3"](**TINY_QWEN3_CONFIG)).save_pretrained(tmp_path)
    calls = []
    inner = device_first_copy._device_first_copy

    def counted(tensor, device=None, dtype=None):
        calls.append(dtype)
        return inner(tensor, device, dtype)

    monkeypatch.setattr(device_first_copy, "_device_first_copy", counted)
    control = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert not calls
    model = from_pretrained_verified(AutoModelForCausalLM, str(tmp_path), dtype=torch.bfloat16)
    assert len(calls) >= len(list(model.parameters()))
    assert core_model_loading._materialize_copy is _UPSTREAM
    for (name, ours), (_, theirs) in zip(model.named_parameters(), control.named_parameters(), strict=True):
        assert torch.equal(ours, theirs), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
