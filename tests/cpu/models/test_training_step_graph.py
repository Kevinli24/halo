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
from halo.models.training_step_graph import _same, _shape_of, _snapshot, step_graph_refusal


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("auto", "auto"), ("off", "off")])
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


def test_two_calls_share_a_shape_by_names_shapes_and_dtypes():
    a = {"input_ids": torch.zeros(1, 8, dtype=torch.long), "use_cache": False}
    assert _shape_of(a) == _shape_of({"use_cache": False, "input_ids": torch.ones(1, 8, dtype=torch.long)})
    assert _shape_of(a) != _shape_of({"input_ids": torch.zeros(1, 9, dtype=torch.long), "use_cache": False})
    assert _shape_of(a) != _shape_of({"input_ids": torch.zeros(1, 8, dtype=torch.long)})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
