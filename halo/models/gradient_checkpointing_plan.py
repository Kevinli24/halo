"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.introspection.loops import layer_passes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers).
    ``pass_recompute_bytes`` holds the largest recompute among each pass's calls, by pass: one entry, the same as
    ``layer_recompute_bytes``, unless a decoder runs layers several times a forward (Inkling-2-Mini, whose later passes
    hold their message gates' activations too). A pass with no entry is priced at ``layer_recompute_bytes``."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    pass_recompute_bytes: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules and the prediction read, and the fingerprint a recorded plan is valid
    for. ``layer_calls`` holds each plan layer's calls per forward (:func:`plan_layer_calls`)."""

    layer_calls: tuple[int, ...]
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    # ``(rows, tokens)`` of the largest micro-batch unpacked rows can form, or None where none is known: the plan
    # then relaxes only from a measured step of that shape, which no later step exceeds.
    full_step_shape: tuple[int, int] | None = None
    fingerprint: dict[str, Any] = field(default_factory=dict)

    @property
    def num_layers(self) -> int:
        return len(self.layer_calls)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    # Layers the policy would checkpoint and the plan's fill left unchecked (:func:`fill_policy`).
    unchecked_layers: tuple[int, ...] = ()


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows and ctx.full_step_shape is None:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed, and "
            "plans unpacked rows from a measured step of per_device_train_batch_size rows of max_length tokens)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpoints_layer(index: int, every_n_layers: int, unchecked_layers: tuple[int, ...] = ()) -> bool:
    """transformers' ``index % k == 0`` rule for a positive policy. A negative one is its complement, every layer but
    those of ``index % -k == 0``, which fills the steps between every second layer and every layer; 0 is off. A layer
    in ``unchecked_layers`` is checkpointed under no policy."""
    if index in unchecked_layers:
        return False
    if every_n_layers > 0:
        return index % every_n_layers == 0
    return every_n_layers < 0 and index % -every_n_layers != 0


def checkpointed_layer_count(num_layers: int, every_n_layers: int, unchecked_layers: tuple[int, ...] = ()) -> int:
    """The layers a policy checkpoints (:func:`checkpoints_layer`); 0 for off."""
    return sum(checkpoints_layer(index, every_n_layers, unchecked_layers) for index in range(num_layers))


def unchecked_bytes(
    step: StepMemory, layer_calls: tuple[int, ...], every_n_layers: int, unchecked_layers: tuple[int, ...] = ()
) -> int:
    """What the layers a policy leaves unchecked hold more than their checkpoints did: for each of their calls, a
    looped layer's every pass, that pass's recompute less the checkpoint's input."""
    passes = step.pass_recompute_bytes
    held = [
        (passes[index] if index < len(passes) else step.layer_recompute_bytes) - step.layer_input_bytes
        for index in range(max(layer_calls, default=0))
    ]
    return sum(
        sum(held[:calls])
        for index, calls in enumerate(layer_calls)
        if not checkpoints_layer(index, every_n_layers, unchecked_layers)
    )


def predict_peak(
    step: StepMemory, layer_calls: tuple[int, ...], every_n_layers: int, unchecked_layers: tuple[int, ...] = ()
) -> int:
    """A layer call that stops being checkpointed holds its recompute less its checkpoint's input more through the
    forward and the backward (:func:`unchecked_bytes`), and with no layer checkpointed the backward loses its
    recompute; the optimizer phase, after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(len(layer_calls), every_n_layers, unchecked_layers)
    extra = unchecked_bytes(step, layer_calls, every_n_layers, unchecked_layers)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute: off, every 8th, 4th, 3rd and 2nd layer, then every layer but each 3rd, 4th, 8th,
    12th and 24th (the negative policies), then every layer. Every step checkpoints more layers than the last, so a
    restart whose floor rises one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2, -3, -4, -8, -12, -24):
        count = checkpointed_layer_count(num_layers, k)
        if abs(k) <= num_layers and checkpointed < count < num_layers:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(
    step: StepMemory, total_device_bytes: int, ep_group_size: int, dense_fraction: float | None = None
) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included. ``dense_fraction`` is the run's own
    share where no EP group moves the peak (``HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET``)."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else dense_fraction or DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory, layer_calls: tuple[int, ...], budget_bytes: int, floor_index: int = 0
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(len(layer_calls))[floor_index:]:
        predicted = predict_peak(step, layer_calls, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fill_policy(
    step: StepMemory, layer_calls: tuple[int, ...], budget_bytes: int, floor_index: int = 0
) -> tuple[int, tuple[int, ...], int]:
    """:func:`resolve_policy` with the rest of the budget spent. A ladder step moves whole layers by position, so it
    strands what its next step overshoots, most on a looped decoder, whose layers hold one or three calls. On every
    step that fits, more layers stay unchecked, those of the fewest calls first, each while the prediction still
    fits; the step that ends with the fewest calls in recompute wins, the lighter one on a tie. Returns the step, the
    layers unchecked on top of it and the prediction. A floored run takes its ladder step alone, so a restart after
    an unfinished plan never fills back to the peak that plan had."""
    by_calls = sorted(range(len(layer_calls)), key=lambda index: (layer_calls[index], index))
    best = None
    for k in () if floor_index else candidate_policies(len(layer_calls)):
        if predict_peak(step, layer_calls, k) > budget_bytes:
            continue
        unchecked: tuple[int, ...] = ()
        for index in by_calls:
            more = (*unchecked, index)
            if checkpoints_layer(index, k) and predict_peak(step, layer_calls, k, more) <= budget_bytes:
                unchecked = more
        recomputed = sum(calls for index, calls in enumerate(layer_calls) if checkpoints_layer(index, k, unchecked))
        if best is None or recomputed < best[0]:
            best = (recomputed, k, unchecked, predict_peak(step, layer_calls, k, unchecked))
    if best is None:
        k, predicted = resolve_policy(step, layer_calls, budget_bytes, floor_index)
        return k, (), predicted
    return best[1:]


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def plan_layer_calls(model: torch.nn.Module) -> tuple[int, ...]:
    """Each plan layer's calls per forward: one, or a looped decoder layer's pass count (Inkling-2-Mini), whose every
    pass keeps an activation set once the layer is unchecked."""
    num_layers = len(plan_layers(model))
    calls = layer_passes(model.config)
    if len(calls) == num_layers:
        return calls
    if num_layers and any(count > 1 for count in calls):
        raise ValueError(
            f"{type(model).__name__} loops some of its {len(calls)} decoder layers, but the plan holds {num_layers} "
            f"layers, so their calls per forward cannot be priced. {PLAN_OFF_REMEDY}."
        )
    return (1,) * num_layers


def apply_checkpointing_policy(
    model: torch.nn.Module, every_n_layers: int, unchecked_layers: tuple[int, ...] = ()
) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = checkpoints_layer(index, every_n_layers, unchecked_layers)
    return sum(layer.gradient_checkpointing for layer in layers)
