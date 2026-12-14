"""A training step's backbone forward and backward as two CUDA graphs, replayed while the step's shape repeats: the
host's share of a short step goes, and losses and gradients stay the eager step's bit for bit. The loss stays outside
the graphs. A replay runs launches alone, so the family names its forward free of device reads
(:data:`HOST_READ_FREE_KWARGS_ATTR`) and a call that differs from the captured one in anything runs eagerly."""

from __future__ import annotations

import functools
import logging
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)
# Eligible calls of one shape in a row that run eagerly before the capture, so lazy compiles and allocator growth
# stay out of the graphs and a shape that never repeats is never captured.
WARMUP_CALLS = 1
# Eligible calls in a row unlike the capture before its graphs, and the step of activations they hold, are freed.
RELEASE_AFTER_MISSES = 2
# A backbone class sets this to ``fn(backbone, kwargs) -> kwargs``: the same forward with everything it would read
# back from the device (masks, positions) passed in, built from the tensors in ``kwargs``.
HOST_READ_FREE_KWARGS_ATTR = "_halo_host_read_free_kwargs"
# The inputs whose values only kernels read, of which a call brings one: a composite model embeds the tokens itself.
# Every other tensor input must equal the captured one.
REPLAYED_INPUTS = ("input_ids", "inputs_embeds")
_EAGER_ONLY_KWARGS = ("cache", "past_key_values")
_HOOK_TABLES = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
# transformers' ``enable_input_require_grads`` forward hook on the input embeddings, by module and name: it marks their
# output and computes nothing.
_MARKING_HOOK = ("transformers.modeling_utils", "make_inputs_require_grads")


def _only_marks(table: str, hook: Any) -> bool:
    return table == "_forward_hooks" and (getattr(hook, "__module__", None), getattr(hook, "__name__", None)) == (
        _MARKING_HOOK
    )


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


def _snapshot(value: Any) -> Any:
    """``value`` with every tensor in it cloned, so a caller that edits its own tensors cannot move the capture."""
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_snapshot(item) for item in value)
    return value


def _same(value: Any, held: Any) -> bool:
    """Whether ``value`` is the captured ``held``: tensors by shape, dtype, device and content, containers by item."""
    if torch.is_tensor(value) or torch.is_tensor(held):
        return (
            torch.is_tensor(value)
            and torch.is_tensor(held)
            and value.shape == held.shape
            and value.dtype == held.dtype
            and value.device == held.device
            and torch.equal(value, held)
        )
    if type(value) is not type(held):
        return False
    if isinstance(value, dict):
        return value.keys() == held.keys() and all(_same(item, held[key]) for key, item in value.items())
    if isinstance(value, list | tuple):
        return len(value) == len(held) and all(_same(a, b) for a, b in zip(value, held, strict=True))
    try:
        return bool(value == held)
    except (TypeError, ValueError, RuntimeError):  # an array-like whose equality is not one truth value
        return False


def _shape_of(kwargs: dict[str, Any]) -> tuple:
    """What two calls must share to count as one shape: the names, and each tensor's shape and dtype."""
    return tuple(
        (name, tuple(value.shape), value.dtype) if torch.is_tensor(value) else (name, type(value))
        for name, value in sorted(kwargs.items())
    )


class _Awaited:
    """Lives as long as the autograd node of one replayed forward: while it does, a backward may still be sent."""

    __slots__ = ("__weakref__",)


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
    slots: list[tuple[torch.nn.Module, str]]
    parameters: list[torch.nn.Parameter]
    storage: list[int]
    gradients: tuple[torch.Tensor | None, ...]
    # The backbone's parameters that were not trained at the capture, and torch's hook handle count then.
    frozen: list[torch.nn.Parameter]
    handles: int
    # The replay whose activations the graphs hold, and the node that may still send its backward.
    replay: int = 0
    awaited: Callable[[], _Awaited | None] | None = None

    def backward(self, replay: int, grad: torch.Tensor) -> None:
        """Replays the backward graph on the gradient the loss sends and hands each parameter its gradient. One that
        already holds a gradient (an eager forward of the same step, or an earlier replay's that was not cleared) gets
        the sum, as autograd gives. The gradient handed out is the graphs' own memory until the next replay."""
        if replay != self.replay or self.awaited is None:
            raise RuntimeError(
                "Training step graph: a replayed forward was sent a backward after its activations were used or "
                "replaced (a second backward through one forward, or two forwards before one backward). "
                "Set HALO_TRAINING_STEP_GRAPH=off for this run."
            )
        self.awaited = None
        self.seed.copy_(grad)
        self.backward_graph.replay()
        for parameter, gradient in zip(self.parameters, self.gradients, strict=True):
            if gradient is None:
                continue
            held = parameter.grad
            parameter.grad = gradient if held is None else held + gradient

    def keep_held_gradients(self) -> None:
        """A gradient an earlier replay handed out and that is still held lives in the graphs' memory, which the next
        replay writes over: it moves to memory of its own first."""
        for parameter, gradient in zip(self.parameters, self.gradients, strict=True):
            if gradient is not None and parameter.grad is gradient:
                parameter.grad = gradient.clone()

    def awaits_backward(self) -> bool:
        return self.awaited is not None and self.awaited() is not None

    def intact(self) -> bool:
        """Whether the trained parameters are still the captured ones, in the captured memory and still trained, and
        no parameter that was frozen at the capture is trained now."""
        return all(
            module._parameters.get(name) is parameter and parameter.requires_grad and parameter.data_ptr() == pointer
            for (module, name), parameter, pointer in zip(self.slots, self.parameters, self.storage, strict=True)
        ) and not any(parameter.requires_grad for parameter in self.frozen)


class _GraphBoundary(torch.autograd.Function):
    """The forward graph's hidden states as a node of the eager autograd graph; its backward replays the backward
    graph of the capture it came from."""

    @staticmethod
    def forward(ctx, anchor, hidden, captured, awaited):
        ctx.captured, ctx.replay, ctx.awaited = captured, captured.replay, awaited
        return hidden.clone()

    @staticmethod
    def backward(ctx, grad):
        ctx.captured.backward(ctx.replay, grad)
        return None, None, None, None


class TrainingStepGraph:
    """``backbone.forward`` once :meth:`install` has run. ``eligible`` is asked at every call (no layer may be
    checkpointed: a recompute is host-driven). The graphs hold one step of activations: a second forward before the
    first one's backward runs eagerly, and module hooks inside the backbone would run at the capture only, so a
    backbone that carries one is refused."""

    def __init__(self, backbone: torch.nn.Module, eligible: Callable[[], bool]):
        self.backbone = backbone
        self.upstream = backbone.forward
        self.host_read_free = getattr(type(backbone), HOST_READ_FREE_KWARGS_ATTR)
        self.eligible = eligible
        self.calls = 0
        self.replays = 0
        self.captured: _Captured | None = None
        self.refused: str | None = None
        self.eager_reasons: set[str] = set()
        self._shape: tuple | None = None
        self._streak = 0
        self._misses = 0
        self._anchor: torch.Tensor | None = None

    def install(self) -> None:
        @functools.wraps(self.upstream)
        def forward(*args, **kwargs):
            return self(*args, **kwargs)

        backbone = self.backbone
        backbone.forward = forward

    def __call__(self, *args, **kwargs):
        if self.refused is not None or not self._takes(args, kwargs):
            return self.upstream(*args, **kwargs)
        self.calls += 1
        if self.captured is None:
            shape = _shape_of(kwargs)
            if self._shape is not None and shape != self._shape:
                self._eager("its shape differs from the step before it")
            self._streak = self._streak + 1 if shape == self._shape else 1
            self._shape = shape
            if self._streak <= WARMUP_CALLS:
                return self.upstream(**kwargs)
            if reason := self._capture_refusal():
                self._refuse(reason)
                return self.upstream(**kwargs)
            capture = self._capture(kwargs)
            if isinstance(capture, str):
                self._refuse(capture)
                return self.upstream(**kwargs)
            self.captured = capture
        elif not self.captured.intact():
            self._release("the trained parameters changed")
            return self.upstream(**kwargs)
        elif self._hooked_since_capture():
            return self.upstream(**kwargs)
        elif not self._matches(kwargs):
            self._eager("its inputs differ from the captured step's")
            self._misses += 1
            if self._misses >= RELEASE_AFTER_MISSES:
                self._release(f"{self._misses} steps in a row were unlike the captured one")
            return self.upstream(**kwargs)
        if self.captured.awaits_backward():
            # The graphs hold the activations of a forward whose backward is still to come.
            self._eager("the graphs still hold a forward whose backward has not run")
            return self.upstream(**kwargs)
        self._misses = 0
        return self._replay(kwargs)

    def _refuse(self, reason: str) -> None:
        self.refused = reason
        logger.warning(f"Training step graph: steps stay eager, as {reason}.")

    def _release(self, reason: str) -> None:
        """Drops the capture and the memory its graphs hold; a shape that repeats again is captured again."""
        logger.info(f"Training step graph: the capture is dropped, as {reason}.")
        self.captured, self._shape, self._streak, self._misses = None, None, 0, 0

    def _eager(self, reason: str) -> None:
        """Says once per reason why a training step was not served from the graphs."""
        if reason not in self.eager_reasons:
            self.eager_reasons.add(reason)
            logger.info(f"Training step graph: a training step runs eagerly, as {reason} (said once per reason).")

    def _hooked_since_capture(self) -> bool:
        """A hook registered anywhere since the capture moves torch's handle count: the backbone is read again, and
        one that now carries a hook or an active dropout leaves the graphs for good."""
        if self.captured.handles == RemovableHandle.next_id:
            return False
        self.captured.handles = RemovableHandle.next_id
        if reason := self._capture_refusal():
            self.captured = None
            self._refuse(reason)
            return True
        return False

    def _takes(self, args: tuple, kwargs: dict[str, Any]) -> bool:
        """Whether the call is a training step the graphs can serve. Inference is not one and is not logged."""
        if not (self.backbone.training and torch.is_grad_enabled()):
            return False
        replayed = [kwargs[name] for name in REPLAYED_INPUTS if kwargs.get(name) is not None]
        if args or len(replayed) != 1 or not torch.is_tensor(replayed[0]) or not replayed[0].is_cuda:
            reason = "the call does not pass one CUDA input by name"
        elif kwargs.get("use_cache") or any(kwargs.get(name) is not None for name in _EAGER_ONLY_KWARGS):
            reason = "the call asks for a cache"
        elif not self.eligible():
            reason = "a layer is checkpointed"
        elif _feeds_trainable(replayed[0]):
            reason = "a gradient through the backbone's input reaches trained weights outside it"
        else:
            return True
        self._eager(reason)
        return False

    def _capture_refusal(self) -> str | None:
        """What the backbone holds, now that adapters are in place, that a replay would not run again."""
        for module in self.backbone.modules():
            if isinstance(module, torch.nn.modules.dropout._DropoutNd) and module.p > 0:
                return "the backbone holds an active dropout, whose mask is drawn on the host"
            if module is self.backbone:  # its own hooks run around the replaced forward, at every call
                continue
            hooked = [
                table
                for table in _HOOK_TABLES
                if any(not _only_marks(table, hook) for hook in getattr(module, table).values())
            ]
            if hooked:
                return f"{type(module).__name__} in the backbone carries module hooks ({', '.join(hooked)})"
        for parameter in self.backbone.parameters():
            if parameter.requires_grad and (
                parameter._backward_hooks or getattr(parameter, "_post_accumulate_grad_hooks", None)
            ):
                return "a trained parameter of the backbone carries a tensor hook, which a replayed backward skips"
        return None

    def _capture(self, kwargs: dict[str, Any]) -> _Captured | str:
        """The capture, or the reason the forward cannot be one. An error once a graph has begun stops the run: a
        capture that fails part-way can leave the CUDA context unusable."""
        inputs = {name: value.detach().clone() for name, value in kwargs.items() if torch.is_tensor(value)}
        others = {name: _snapshot(value) for name, value in kwargs.items() if not torch.is_tensor(value)}
        prepared = self.host_read_free(self.backbone, {**others, **inputs})
        slots = [
            (module, name)
            for module in self.backbone.modules()
            for name, parameter in module._parameters.items()
            if parameter is not None and parameter.requires_grad
        ]
        parameters = [module._parameters[name] for module, name in slots]
        if not parameters:
            return "the backbone has no trained parameter"
        if len({id(parameter) for parameter in parameters}) != len(parameters):
            return "a trained parameter of the backbone is held by two modules"
        frozen = [parameter for parameter in self.backbone.parameters() if not parameter.requires_grad]
        # Once eagerly on the captured tensors: caches keyed on them fill here, where a device read is allowed, and
        # the eager backward names the parameters a gradient reaches.
        output = self.upstream(**prepared)
        if extra := [name for name, value in output.items() if value is not None and name != "last_hidden_state"]:
            return f"the forward returns {extra} beside its hidden states"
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
            if [gradient is not None for gradient in gradients] != reached:
                raise RuntimeError("the captured backward reaches other parameters than the eager one")
        except Exception as error:
            raise RuntimeError(
                "Training step graph: the capture failed part-way, which can leave the CUDA context unusable, so the "
                "run stops here. Set HALO_TRAINING_STEP_GRAPH=off to train this run eagerly."
            ) from error
        finally:
            for (module, name), parameter in zip(slots, parameters, strict=True):
                module._parameters[name] = parameter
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
            slots,
            parameters,
            [parameter.data_ptr() for parameter in parameters],
            gradients,
            frozen,
            RemovableHandle.next_id,
        )

    def _matches(self, kwargs: dict[str, Any]) -> bool:
        captured = self.captured
        if kwargs.keys() != captured.inputs.keys() | captured.others.keys():
            return False
        for name, value in kwargs.items():
            if name in captured.others:
                if torch.is_tensor(value) or not _same(value, captured.others[name]):
                    return False
                continue
            held = captured.inputs[name]
            if not torch.is_tensor(value):
                return False
            if value.shape != held.shape or value.dtype != held.dtype or value.device != held.device:
                return False
            if name not in REPLAYED_INPUTS and not torch.equal(value, held):
                return False
        return True

    def _replay(self, kwargs: dict[str, Any]):
        captured = self.captured
        captured.keep_held_gradients()
        with torch.no_grad():  # a marked input would chain every step's copy to the captured tensor
            for name in REPLAYED_INPUTS:
                if name in captured.inputs:
                    captured.inputs[name].copy_(kwargs[name])
        captured.forward_graph.replay()
        self.replays += 1
        captured.replay += 1
        awaited = _Awaited()
        captured.awaited = weakref.ref(awaited)
        if self._anchor is None:
            self._anchor = torch.zeros((), device=captured.hidden.device, requires_grad=True)
        hidden = _GraphBoundary.apply(self._anchor, captured.hidden, captured, awaited)
        return captured.output_type(last_hidden_state=hidden)


def step_graph_refusal(training_config, model: torch.nn.Module, parallelism_config) -> str | None:
    """Why this run's steps stay eager, or None. A replay launches one rank's recorded kernels and writes the
    gradients itself, so it serves a single process with one backward per optimizer step."""
    if (ranks := get_global_world_size()) > 1:
        return f"the run has {ranks} ranks"
    if axes := sorted(parallelism_config.active_axes):
        return f"the run is parallel over {', '.join(axes)}"
    if training_config.gradient_accumulation_steps != 1:
        return f"gradient_accumulation_steps is {training_config.gradient_accumulation_steps}"
    if not torch.cuda.is_available():
        return "no CUDA device"
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None or not plan_layers(model):
        return "the model has no text decoder whose layers can be checked for checkpointing"
    if not hasattr(type(backbone), HOST_READ_FREE_KWARGS_ATTR):
        return f"{type(backbone).__name__} names no forward free of device reads"
    return None


def install_training_step_graph(
    training_config, model: torch.nn.Module, parallelism_config
) -> TrainingStepGraph | None:
    """``HALO_TRAINING_STEP_GRAPH=auto``: the graph on the model's backbone, or a logged reason and None."""
    if reason := step_graph_refusal(training_config, model, parallelism_config):
        logger.warning(f"Training step graph: steps stay eager, as {reason}.")
        return None
    layers = plan_layers(model)
    backbone = backbone_with_layers(base_transformers_model(model))
    step = TrainingStepGraph(backbone, lambda: not any(layer.gradient_checkpointing for layer in layers))
    step.install()
    logger.info(
        f"Training step graph: on for {type(backbone).__name__}. A step is captured once {WARMUP_CALLS + 1} in a row "
        "have one shape and no layer is checkpointed. Every other reason a step runs eagerly is logged once."
    )
    return step
