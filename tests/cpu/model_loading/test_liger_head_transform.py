#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``: a logit scale, a
softcap, a vocabulary cut. The kernel is Triton-only, so torch computes the same contraction here."""

import types

import pytest
import torch
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.kernels.logprobs import LOGIT_CHUNK_ELEMENTS
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kwargs
):
    """``LigerForCausalLMLoss``'s contraction on any device: the softcap on fp32 logits, as its kernel applies it."""
    logits = hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T
    logits = logits.view(*hidden_states.shape[:-1], -1)
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits.float() / final_logit_softcapping) * final_logit_softcapping
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


# Of ``_batch``'s 2 x 12 positions, those whose next token carries a label.
_SUPERVISED_ROWS = 2 * 9


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


# Small enough that the tiny head's logits saturate it.
SOFTCAP = 0.05


def test_fused_loss_trains_a_softcapped_head(monkeypatch):
    """The softcap reaches the loss and the unfused logits alike, as the family's own forward applies it."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=SOFTCAP)
    input_ids, labels = _batch(model)
    with torch.no_grad():
        uncapped = type(model).forward(model, input_ids=input_ids, labels=labels)
        model.config.final_logit_softcapping = SOFTCAP
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    expected = torch.tanh(uncapped.logits.float() / SOFTCAP) * SOFTCAP
    torch.testing.assert_close(unfused.logits.float(), expected)
    expected_loss = ForCausalLMLoss(expected, labels, vocab_size=expected.shape[-1])
    torch.testing.assert_close(fused.loss, expected_loss)
    torch.testing.assert_close(unfused.loss, expected_loss)
    assert not torch.isclose(fused.loss, uncapped.loss), "the softcap moved nothing, so the test shows nothing"


def test_fused_loss_trains_a_vocabulary_cut(monkeypatch):
    """The fused loss scores the head's first rows, the columns the unfused logits keep."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept = model.config.vocab_size // 2
    truncating = types.SimpleNamespace(transform=lambda config: HeadTransform(vocab_size=kept))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: truncating)
    input_ids, labels = _batch(model)
    labels = torch.where(labels >= 0, labels % kept, labels)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    assert unfused.logits.shape[-1] == kept
    torch.testing.assert_close(unfused.logits, native.logits[..., :kept])
    expected_loss = ForCausalLMLoss(native.logits[..., :kept], labels, vocab_size=kept)
    torch.testing.assert_close(fused.loss, expected_loss)
    torch.testing.assert_close(unfused.loss, expected_loss)


@pytest.mark.parametrize(
    "family",
    ["inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop"],
    ids=["text_tower", "composite", "mini_text_tower", "mini_composite"],
)
def test_inkling2s_fused_loss_is_its_heads_loss(monkeypatch, family):
    """Both heads, Inkling 2's and Inkling-2-Mini's: fp32 logits under the softcap, over the unpadded vocabulary; the
    composite's backbone names its cache ``cache``, which the fused forward hands it under that name."""
    torch.manual_seed(0)
    model = tiny_family_model({**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[family]).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    assert type(model).__name__ in spec.causal_lm
    native_forward = type(model).forward
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    text = getattr(model.config, "text_config", model.config)
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, text.unpadded_vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    with torch.no_grad():
        native = native_forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    assert unfused.logits.dtype == native.logits.dtype == torch.float32
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_the_fused_loss_sizes_its_chunks_by_the_logits_budget(monkeypatch):
    """Liger's default chunk holds as many logits as there are hidden-state elements, so a narrow hidden size over a
    large vocabulary runs many chunks, each reading the whole head weight. The fused forward asks for chunks of about
    ``LOGIT_CHUNK_ELEMENTS`` logits instead."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    seen = []

    def recording_loss(*args, chunk_mem_const=1, **kwargs):
        seen.append(chunk_mem_const)
        return _torch_fused_loss(*args, **kwargs)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recording_loss)
    input_ids, labels = _batch(model)
    with torch.no_grad():
        model(input_ids=input_ids, labels=labels)
    rows_by_hidden = _SUPERVISED_ROWS * model.config.hidden_size
    assert seen == [LOGIT_CHUNK_ELEMENTS // rows_by_hidden]
    # Inkling-2-Mini's head at 8,192 tokens: 8 chunks of 1,024 rows, where Liger's default runs 64 of 128.
    assert cross_entropy.fused_chunk_mem_const(torch.empty(8192, 2304, device="meta")) == 7


def test_the_fused_loss_projects_the_supervised_rows_alone(monkeypatch):
    """A completions-only batch leaves the prompt's rows unlabeled. The fused forward hands Liger the rows that carry
    a loss and no others, and the loss and every gradient stay those of the whole projection."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    seen = []

    def recording_loss(hidden_states, *args, labels, shift_labels, **kwargs):
        seen.append((tuple(hidden_states.shape[:-1]), labels, shift_labels.tolist()))
        return _torch_fused_loss(hidden_states, *args, labels=labels, shift_labels=shift_labels, **kwargs)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", recording_loss)
    input_ids, labels = _batch(model)
    params = [param for param in model.parameters() if param.requires_grad]
    fused = model(input_ids=input_ids, labels=labels)
    fused_grads = torch.autograd.grad(fused.loss, params, allow_unused=True)
    unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    unfused_grads = torch.autograd.grad(unfused.loss, params, allow_unused=True)
    # Position i scores label i + 1: the three unlabeled tokens leave two positions a row without a loss, the shift a
    # third.
    assert seen == [((_SUPERVISED_ROWS,), None, labels[:, 3:].flatten().tolist())]
    torch.testing.assert_close(fused.loss, unfused.loss)
    for fused_grad, unfused_grad in zip(fused_grads, unfused_grads, strict=True):
        assert (fused_grad is None) == (unfused_grad is None)
        if fused_grad is not None:
            torch.testing.assert_close(fused_grad, unfused_grad, rtol=1e-4, atol=1e-6)

    shift_labels = torch.arange(6).view(2, 3)
    assert cross_entropy.supervised_rows(None, shift_labels, -100) is None, "every row carries a loss"
    assert cross_entropy.supervised_rows(None, torch.full((2, 3), -100), -100) is None, "no row carries a loss"
    rows, kept = cross_entropy.supervised_rows(torch.tensor([[7, -100, 5, 9]]), None, -100)
    assert rows.tolist() == [1, 2] and kept.tolist() == [5, 9]


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
