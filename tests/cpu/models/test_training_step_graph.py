"""The training step graph's switch and its refusals: ``HALO_TRAINING_STEP_GRAPH`` takes ``auto`` or ``off`` alone, a
run of several ranks, a parallel axis or an accumulated window stays eager with the reason named, and a call is
compared with the captured one by content, containers included."""

import os
import types
from unittest.mock import patch

import pytest
import torch

from halo.env import training_step_graph_env
from halo.models import training_step_graph
from halo.models.training_step_graph import (
    TrainingStepGraph,
    _only_marks,
    _same,
    _shape_of,
    _snapshot,
    step_graph_refusal,
)


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("", None), ("auto", "auto"), ("off", "off")])
def test_the_switch_takes_auto_or_off(value, expected):
    with patch.dict(os.environ, {} if value is None else {"HALO_TRAINING_STEP_GRAPH": value}):
        os.environ.pop("HALO_TRAINING_STEP_GRAPH", None) if value is None else None
        assert training_step_graph_env() == expected
    with patch.dict(os.environ, {"HALO_TRAINING_STEP_GRAPH": "on"}), pytest.raises(ValueError, match="auto"):
        training_step_graph_env()


def _run(accumulation=1, axes=()):
    return types.SimpleNamespace(gradient_accumulation_steps=accumulation), types.SimpleNamespace(
        active_axes=set(axes)
    )


def test_a_run_of_several_ranks_an_axis_or_an_accumulated_window_is_refused():
    model = torch.nn.Linear(2, 2)
    config, parallelism = _run()
    with patch.object(training_step_graph, "get_global_world_size", return_value=2):
        assert step_graph_refusal(config, model, parallelism) == "the run has 2 ranks"
    config, parallelism = _run(axes=("ep",))
    assert step_graph_refusal(config, model, parallelism) == "the run is parallel over ep"
    config, parallelism = _run(accumulation=4)
    assert step_graph_refusal(config, model, parallelism) == "gradient_accumulation_steps is 4"
    # A model with no text decoder (or a machine with no CUDA device) is refused too, whichever comes first.
    assert step_graph_refusal(*_run()[:1], model, _run()[1]) is not None


def test_a_call_is_compared_with_the_capture_by_content():
    mask = torch.ones(1, 4)
    held = _snapshot({"mask": {"full": mask}, "flags": [True, 3], "name": "x"})
    assert held["mask"]["full"] is not mask
    assert _same({"mask": {"full": torch.ones(1, 4)}, "flags": [True, 3], "name": "x"}, held)
    mask[0, 0] = 0  # the caller edits its own tensor: the capture's copy does not move
    assert not _same({"mask": {"full": mask}, "flags": [True, 3], "name": "x"}, held)
    assert not _same({"mask": {"full": torch.ones(1, 5)}, "flags": [True, 3], "name": "x"}, held)
    assert not _same({"mask": {"full": torch.ones(1, 4)}, "flags": [True, 4], "name": "x"}, held)
    assert not _same(None, torch.ones(1)) and _same(None, None) and not _same(1, True)


def test_only_the_transformers_marking_forward_hook_is_let_through():
    def make_inputs_require_grads(module, input, output):
        output.requires_grad_(True)

    assert not _only_marks("_forward_hooks", make_inputs_require_grads)  # the name alone, from another module
    make_inputs_require_grads.__module__ = "transformers.modeling_utils"
    assert _only_marks("_forward_hooks", make_inputs_require_grads)
    assert not _only_marks("_forward_pre_hooks", make_inputs_require_grads)
    assert not _only_marks("_forward_hooks", lambda *_: None)


class _Backbone(torch.nn.Module):
    _halo_host_read_free_kwargs = staticmethod(lambda backbone, kwargs: kwargs)

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(self, input_ids=None, use_cache=None):
        return self.linear(input_ids)


def test_each_reason_a_training_step_runs_eagerly_is_logged_once(caplog):
    backbone = _Backbone().train()
    step = TrainingStepGraph(backbone, lambda: False)
    step.install()
    caplog.set_level("INFO", logger="halo.models.training_step_graph")
    with torch.no_grad():
        backbone(input_ids=torch.ones(1, 2))  # inference: not a training step, so no reason
    assert step.eager_reasons == set()
    for _ in range(3):
        backbone(input_ids=torch.ones(1, 2))  # a CPU input
        backbone(torch.ones(1, 2))  # a positional input
    assert step.eager_reasons == {"the call does not pass one CUDA input by name"}
    assert step.calls == 0 and step.captured is None
    said = [record.getMessage() for record in caplog.records if "runs eagerly" in record.getMessage()]
    assert len(said) == 1, said


def test_two_calls_share_a_shape_by_names_shapes_and_dtypes():
    a = {"input_ids": torch.zeros(1, 8, dtype=torch.long), "use_cache": False}
    assert _shape_of(a) == _shape_of({"use_cache": False, "input_ids": torch.ones(1, 8, dtype=torch.long)})
    assert _shape_of(a) != _shape_of({"input_ids": torch.zeros(1, 9, dtype=torch.long), "use_cache": False})
    assert _shape_of(a) != _shape_of({"input_ids": torch.zeros(1, 8, dtype=torch.long)})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
