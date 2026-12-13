"""A training step's backbone forward and backward as two CUDA graphs, replayed while the step's shape repeats.

At a short sequence a looped decoder launches some ten thousand kernels a step, and the GPU waits on the host between
them. A CUDA graph holds a recorded run of launches and replays it in one call, so the host's share of the step goes.
The loss stays outside the graphs: it reads the hidden states the forward graph wrote and hands their gradient to the
backward graph, which writes the trainable parameters' gradients. A replay launches the eager step's kernels with the
eager step's arguments, so losses and gradients are the eager ones bit for bit.

A replay runs launches alone: nothing the forward decides on the host runs again. So the family names the forward
without its device reads (:data:`HOST_READ_FREE_KWARGS_ATTR`), every input but the token ids is compared with the
captured one at each call, and a call that differs in anything runs eagerly."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)
# Eligible calls that run eagerly before the capture, so lazy compiles and allocator growth stay out of the graphs.
WARMUP_CALLS = 1
# A backbone class sets this to ``fn(backbone, kwargs) -> kwargs``: the same forward with everything it would read
# back from the device (masks, positions) passed in, built from the tensors in ``kwargs``.
HOST_READ_FREE_KWARGS_ATTR = "_halo_host_read_free_kwargs"
# The inputs whose values only kernels read, of which a call brings one: a composite model embeds the tokens itself.
# Every other tensor input must equal the captured one.
REPLAYED_INPUTS = ("input_ids", "inputs_embeds")
_EAGER_ONLY_KWARGS = ("cache", "past_key_values")


def _feeds_trainable(tensor: torch.Tensor) -> bool:
    """Whether a gradient sent into ``tensor`` would reach a trainable leaf (trained embeddings, a vision tower): the
    backward graph stops at the backbone's inputs."""
    pending, seen = [tensor.grad_fn], set()
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if getattr(node, "variable", None) is not None:
            return True
        pending.extend(parent for parent, _ in node.next_functions)
    return False


class _GraphBoundary(torch.autograd.Function):
    """The forward graph's hidden states as a node of the eager autograd graph; its backward replays the backward
    graph on the gradient the loss sends."""

    @staticmethod
    def forward(ctx, anchor, hidden, step):
        ctx.step = step
        return hidden.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.step.replay_backward(grad)
        return None, None, None


@dataclass
class _Captured:
    forward_graph: torch.cuda.CUDAGraph
    backward_graph: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    others: dict[str, Any]
    # What the graphs' kernels read beside ``inputs``: the masks and positions the family built outside the capture.
    prepared: dict[str, Any]
    hidden: torch.Tensor
    seed: torch.Tensor
    output_type: type
    parameters: list[torch.nn.Parameter]
    gradients: tuple[torch.Tensor | None, ...]


class TrainingStepGraph:
    """``backbone.forward`` once :meth:`install` has run. ``eligible`` is asked at every call (no layer may be
    checkpointed: a recompute is host-driven)."""

    def __init__(self, backbone: torch.nn.Module, eligible: Callable[[], bool]):
        self.backbone = backbone
        self.upstream = backbone.forward
        self.host_read_free = getattr(type(backbone), HOST_READ_FREE_KWARGS_ATTR)
        self.eligible = eligible
        self.calls = 0
        self.replays = 0
        self.captured: _Captured | None = None
        self.refused: str | None = None
        self._anchor: torch.Tensor | None = None

    def install(self) -> None:
        @functools.wraps(self.upstream)
        def forward(*args, **kwargs):
            return self(*args, **kwargs)

        self.backbone.forward = forward

    def __call__(self, *args, **kwargs):
        if self.refused is not None or args or not self._takes(kwargs):
            return self.upstream(*args, **kwargs)
        if self.captured is None:
            self.calls += 1
            if self.calls <= WARMUP_CALLS:
                return self.upstream(**kwargs)
            try:
                self.captured = self._capture(kwargs)
            except Exception as error:  # noqa: BLE001  a capture that fails for any reason leaves the eager step
                self.refused = f"{type(error).__name__}: {error}".splitlines()[0]
                logger.warning(
                    f"Training step graph: the capture failed, so steps stay eager ({self.refused}).", exc_info=True
                )
                return self.upstream(**kwargs)
        elif not self._matches(kwargs):
            return self.upstream(**kwargs)
        return self._replay(kwargs)

    def _takes(self, kwargs: dict[str, Any]) -> bool:
        replayed = [kwargs[name] for name in REPLAYED_INPUTS if kwargs.get(name) is not None]
        return (
            self.backbone.training
            and torch.is_grad_enabled()
            and len(replayed) == 1
            and torch.is_tensor(replayed[0])
            and replayed[0].is_cuda
            and not kwargs.get("use_cache")
            and all(kwargs.get(name) is None for name in _EAGER_ONLY_KWARGS)
            and self.eligible()
            and not _feeds_trainable(replayed[0])
        )

    def _capture(self, kwargs: dict[str, Any]) -> _Captured:
        inputs = {name: value.detach().clone() for name, value in kwargs.items() if torch.is_tensor(value)}
        others = {name: value for name, value in kwargs.items() if not torch.is_tensor(value)}
        prepared = self.host_read_free(self.backbone, {**others, **inputs})
        slots = [
            (module, name)
            for module in self.backbone.modules()
            for name, parameter in module._parameters.items()
            if parameter is not None and parameter.requires_grad
        ]
        parameters = [module._parameters[name] for module, name in slots]
        # Once eagerly on the captured tensors: caches keyed on them fill here, where a device read is allowed, and
        # the eager backward names the parameters a gradient reaches.
        output = self.upstream(**prepared)
        if extra := [name for name, value in output.items() if value is not None and name != "last_hidden_state"]:
            raise RuntimeError(f"the forward returns {extra} beside its hidden states")
        output_type, hidden = type(output), output.last_hidden_state
        reached = [
            gradient is not None
            for gradient in torch.autograd.grad(hidden, parameters, torch.zeros_like(hidden), allow_unused=True)
        ]
        del output, hidden
        # A leaf's gradient is summed on the stream its accumulator was made on, and one a live graph still holds was
        # made on the default stream, which no capture may wait on. A fresh leaf over the same memory gets its own
        # inside the capture.
        leaves = {id(parameter): parameter.detach().requires_grad_(True) for parameter in parameters}
        try:
            for (module, name), parameter in zip(slots, parameters, strict=True):
                module._parameters[name] = leaves[id(parameter)]
            forward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(forward_graph):
                hidden = self.upstream(**prepared).last_hidden_state
            seed = torch.zeros_like(hidden)
            backward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(backward_graph, pool=forward_graph.pool()):
                gradients = torch.autograd.grad(
                    hidden, [leaves[id(parameter)] for parameter in parameters], seed, allow_unused=True
                )
        finally:
            for (module, name), parameter in zip(slots, parameters, strict=True):
                module._parameters[name] = parameter
        if [gradient is not None for gradient in gradients] != reached:
            raise RuntimeError("the captured backward reaches other parameters than the eager one")
        logger.info(
            f"Training step graph: captured at call {self.calls} for inputs "
            f"{ {name: tuple(value.shape) for name, value in inputs.items()} }, {sum(reached)} gradients."
        )
        return _Captured(
            forward_graph,
            backward_graph,
            inputs,
            others,
            prepared,
            hidden.detach(),
            seed,
            output_type,
            parameters,
            gradients,
        )

    def _matches(self, kwargs: dict[str, Any]) -> bool:
        captured = self.captured
        if kwargs.keys() != captured.inputs.keys() | captured.others.keys():
            return False
        for name, value in kwargs.items():
            if not torch.is_tensor(value):
                held = captured.others.get(name, self)
                if not (value is held or (type(value) is type(held) and value == held)):
                    return False
                continue
            held = captured.inputs.get(name)
            if held is None or value.shape != held.shape or value.dtype != held.dtype or value.device != held.device:
                return False
            if name not in REPLAYED_INPUTS and not torch.equal(value, held):
                return False
        return True

    def _replay(self, kwargs: dict[str, Any]):
        captured = self.captured
        for name in REPLAYED_INPUTS:
            if name in captured.inputs:
                captured.inputs[name].copy_(kwargs[name])
        captured.forward_graph.replay()
        self.replays += 1
        if self._anchor is None:
            self._anchor = torch.zeros((), device=captured.hidden.device, requires_grad=True)
        return captured.output_type(last_hidden_state=_GraphBoundary.apply(self._anchor, captured.hidden, self))

    def replay_backward(self, grad: torch.Tensor) -> None:
        captured = self.captured
        captured.seed.copy_(grad)
        captured.backward_graph.replay()
        for parameter, gradient in zip(captured.parameters, captured.gradients, strict=True):
            if gradient is not None:
                parameter.grad = gradient


def step_graph_refusal(training_config, model: torch.nn.Module, parallelism_config) -> str | None:
    """Why this run's steps stay eager, or None. A replay overwrites the gradients it wrote, so an accumulated window
    cannot hold them; a dropout mask is drawn on the host; and every rank of a parallel run would have to replay."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if axes := sorted(parallelism_config.active_axes):
        return f"the run is parallel over {', '.join(axes)}"
    if training_config.gradient_accumulation_steps != 1:
        return f"gradient_accumulation_steps is {training_config.gradient_accumulation_steps}"
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None or not plan_layers(model):
        return "the model has no text decoder whose layers can be checked for checkpointing"
    if not hasattr(type(backbone), HOST_READ_FREE_KWARGS_ATTR):
        return f"{type(backbone).__name__} names no forward free of device reads"
    if any(isinstance(module, torch.nn.Dropout) and module.p > 0 for module in backbone.modules()):
        return "the backbone holds an active dropout"
    return None


def install_training_step_graph(
    training_config, model: torch.nn.Module, parallelism_config
) -> TrainingStepGraph | None:
    """``HALO_TRAINING_STEP_GRAPH=auto``: the graph on the model's backbone, or a logged reason and None."""
    if reason := step_graph_refusal(training_config, model, parallelism_config):
        logger.warning(f"Training step graph: steps stay eager, as {reason}.")
        return None
    layers = plan_layers(model)
    step = TrainingStepGraph(
        backbone_with_layers(base_transformers_model(model)),
        lambda: not any(layer.gradient_checkpointing for layer in layers),
    )
    step.install()
    return step
