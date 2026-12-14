#!/usr/bin/env python
"""The training step graph on the tiny Inkling-2-Mini (bf16, CUDA kernels, EP layers at EP 1): from the same weights
and the same batches, steps replayed from the two graphs give the eager steps' losses and gradients bit for bit, the
weights after them included; a batch of another length and a batch with other positions run eagerly and match too.
One step holds one replay, gradients sum until cleared, a shape that stops repeating frees the capture, and a changed
trainable set, a hook, a shared parameter or an active dropout in the backbone leaves the graph."""

import copy

import torch

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import CHECKPOINTING_OFF, apply_checkpointing_policy, plan_layers
from halo.models.training_step_graph import WARMUP_CALLS, TrainingStepGraph
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
TOKENS, STEPS, LEARNING_RATE = 96, 8, 0.05


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    attn = register_inkling2_relative_flex()
    apply_family_patches(model.config, attn)
    model.config._attn_implementation = attn
    model = apply_ep_layers(model.to(DEV, torch.bfloat16).train(), ParallelismConfig().ep_config())
    # The LoRA recipe's shape: the experts frozen, the attention projections trained.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("self_attn" in name)
    # As a planned run that fits without recompute: checkpointing wired, no layer checkpointed.
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    apply_checkpointing_policy(model, CHECKPOINTING_OFF)
    return model


def _batches(model, lengths):
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(3, model.config.unpadded_vocab_size, (1, n), generator=generator).to(DEV) for n in lengths]


def _train(model, batches, positions=None):
    """Plain SGD steps; each step's loss, gradients and the weights after it."""
    parameters = [p for p in model.parameters() if p.requires_grad]
    history = []
    for index, ids in enumerate(batches):
        model.zero_grad(set_to_none=True)
        extra = {} if positions is None or positions[index] is None else {"position_ids": positions[index]}
        loss = model(input_ids=ids, labels=ids, use_cache=False, **extra).loss
        loss.backward()
        grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        with torch.no_grad():
            for p in parameters:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-LEARNING_RATE)
        history.append((loss.item(), grads, [p.detach().clone() for p in parameters]))
    return history


def _same(eager, graphed) -> None:
    for step, ((loss_a, grads_a, weights_a), (loss_b, grads_b, weights_b)) in enumerate(
        zip(eager, graphed, strict=True)
    ):
        assert loss_a == loss_b, f"step {step + 1}: loss {loss_b!r} against the eager {loss_a!r}"
        for a, b in zip(grads_a, grads_b, strict=True):
            assert (a is None) == (b is None) and (a is None or torch.equal(a, b)), (
                f"step {step + 1}: a gradient moved"
            )
        assert all(torch.equal(a, b) for a, b in zip(weights_a, weights_b, strict=True)), f"step {step + 1}: weights"


def _pair():
    eager = _model()
    graphed = copy.deepcopy(eager)
    layers = plan_layers(graphed)
    step = TrainingStepGraph(graphed.model, lambda: not any(layer.gradient_checkpointing for layer in layers))
    step.install()
    return eager, graphed, step


def check_replayed_steps_match_eager() -> None:
    eager, graphed, step = _pair()
    batches = _batches(eager, [TOKENS] * STEPS)
    _same(_train(eager, batches), _train(graphed, batches))
    assert step.refused is None, step.refused
    assert step.replays == STEPS - WARMUP_CALLS, f"{step.replays} replays of {STEPS} steps"
    log(f"  {step.replays} replayed steps of {STEPS}: losses, gradients and weights bit for bit")


def check_a_marked_input_is_copied_not_chained() -> None:
    """Embeddings marked for gradients, as a run with trained adapters and frozen embeddings sends them."""
    eager, graphed, step = _pair()
    batches = _batches(eager, [TOKENS] * 5)
    for index, ids in enumerate(batches):
        steps = []
        for model in (eager, graphed):
            model.zero_grad(set_to_none=True)
            embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            loss = model(inputs_embeds=embeds, labels=ids, use_cache=False).loss
            loss.backward()
            steps.append((loss.item(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
        (loss_a, grads_a), (loss_b, grads_b) = steps
        assert loss_a == loss_b, f"step {index + 1}: loss {loss_b!r} against the eager {loss_a!r}"
        assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b, strict=True)), f"step {index + 1}: a gradient"
    assert step.replays == len(batches) - WARMUP_CALLS, f"{step.replays} replays of {len(batches)} steps"
    held = step.captured.inputs["inputs_embeds"]
    assert held.grad_fn is None and not held.requires_grad, "a replay chained its input to the captured tensor"
    log(f"  {step.replays} replays on marked embeddings: bit for bit, the captured input left out of autograd")


def check_other_shapes_and_positions_run_eagerly() -> None:
    eager, graphed, step = _pair()
    lengths = [TOKENS] * 4 + [TOKENS // 2, TOKENS, TOKENS, TOKENS]
    batches = _batches(eager, lengths)
    # Step 7 holds two packed documents: its positions restart, so its convolution taps differ from the captured ones.
    packed = torch.cat([torch.arange(TOKENS // 3), torch.arange(TOKENS - TOKENS // 3)])[None].to(DEV)
    positions = [None] * 6 + [packed, None]
    _same(_train(eager, batches, positions), _train(graphed, batches, positions))
    assert step.refused is None, step.refused
    # After the warm-up every step replays but 5 (shorter) and 7 (positions given), which are eager.
    assert step.replays == len(lengths) - WARMUP_CALLS - 2, f"{step.replays} replays"
    log(f"  a shorter batch and a packed batch ran eagerly between {step.replays} replays, all bit for bit")


def check_inference_and_checkpointed_calls_stay_eager() -> None:
    _, graphed, step = _pair()
    ids = _batches(graphed, [TOKENS])[0]
    with torch.no_grad():
        for _ in range(WARMUP_CALLS + 2):
            graphed(input_ids=ids, use_cache=False)
    graphed.eval()
    graphed(input_ids=ids, use_cache=False)
    graphed.train()
    assert step.calls == 0 and step.captured is None, "a call without gradients or in eval mode was counted"
    layers = plan_layers(graphed)
    layers[0].gradient_checkpointing = True
    for _ in range(WARMUP_CALLS + 2):
        graphed(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    assert step.calls == 0 and step.captured is None, "a step with a checkpointed layer was captured"
    log("  no-grad, eval and checkpointed calls: eager")


def _step(model, forwards):
    """One optimizer step's loss and gradients over ``forwards`` batches, without the update."""
    model.zero_grad(set_to_none=True)
    loss = sum(model(input_ids=ids, labels=ids, use_cache=False).loss for ids in forwards)
    loss.backward()
    return loss, [None if p.grad is None else p.grad.detach().clone() for p in model.parameters() if p.requires_grad]


def check_one_step_holds_one_replay() -> None:
    eager, graphed, step = _pair()
    batches = _batches(eager, [TOKENS] * 9)
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    # Two forwards before one backward: the graphs hold the first one's activations, so the second runs eagerly.
    before = step.replays
    (loss_a, grads_a), (loss_b, grads_b) = _step(eager, batches[3:5]), _step(graphed, batches[3:5])
    assert step.replays == before + 1, f"{step.replays - before} of two forwards in one step replayed"
    assert torch.allclose(loss_a, loss_b, rtol=1e-5), f"two-forward loss {loss_b.item()} against {loss_a.item()}"
    for a, b in zip(grads_a, grads_b, strict=True):
        # The two forwards' gradients are summed in another order than autograd's, so equal to rounding only.
        assert (a is None) == (b is None) and (a is None or torch.allclose(a.float(), b.float(), rtol=2e-2, atol=1e-4))
    # A second backward through one replayed forward is refused: its activations were used.
    graphed.zero_grad(set_to_none=True)
    loss = graphed(input_ids=batches[5], labels=batches[5], use_cache=False).loss
    loss.backward(retain_graph=True)
    try:
        loss.backward()
    except RuntimeError as error:
        assert "Training step graph" in str(error), error
    else:
        raise AssertionError("a second backward through one replayed forward was not refused")
    # A replayed forward whose loss is dropped does not hold up the next step.
    before = step.replays
    del loss
    dropped = graphed(input_ids=batches[5], labels=batches[5], use_cache=False).loss
    del dropped
    eager.zero_grad(set_to_none=True)
    graphed.zero_grad(set_to_none=True)
    _same(_train(eager, batches[6:]), _train(graphed, batches[6:]))
    assert step.replays == before + 1 + len(batches[6:]), "a dropped loss held up the replays after it"
    log("  two forwards in one step, a second backward and a dropped loss: eager, refused and not held up")


def _two_backwards(model, first, second):
    """Two forward and backward pairs before the gradients are cleared: each parameter holds the sum."""
    model.zero_grad(set_to_none=True)
    for ids in (first, second):
        model(input_ids=ids, labels=ids, use_cache=False).loss.backward()
    return [None if p.grad is None else p.grad.detach().clone() for p in model.parameters() if p.requires_grad]


def check_gradients_sum_until_cleared() -> None:
    eager, graphed, step = _pair()
    batches = _batches(eager, [TOKENS] * 8)
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    before = step.replays
    grads_a, grads_b = _two_backwards(eager, *batches[3:5]), _two_backwards(graphed, *batches[3:5])
    assert step.replays == before + 2, f"{step.replays - before} of two forward and backward pairs replayed"
    for a, b in zip(grads_a, grads_b, strict=True):
        assert (a is None) == (b is None) and (a is None or torch.equal(a, b)), "two replays did not sum"
    # Gradients zeroed in place, as zero_grad(set_to_none=False) leaves them: what is zeroed is the gradient the
    # replay before handed out, in the graphs' memory, and the next replay adds to a copy of it.
    for model in (eager, graphed):
        model.zero_grad(set_to_none=True)
        model(input_ids=batches[5], labels=batches[5], use_cache=False).loss.backward()
        model.zero_grad(set_to_none=False)
        model(input_ids=batches[6], labels=batches[6], use_cache=False).loss.backward()
    for a, b in zip(eager.parameters(), graphed.parameters(), strict=True):
        assert (a.grad is None) == (b.grad is None) and (a.grad is None or torch.equal(a.grad, b.grad))
    for model in (eager, graphed):
        model.zero_grad(set_to_none=True)
    _same(_train(eager, batches[7:]), _train(graphed, batches[7:]))
    log("  two replayed backwards before a clear, and gradients zeroed in place: the eager sums bit for bit")


def check_a_shape_that_stops_repeating_frees_the_capture() -> None:
    eager, graphed, step = _pair()
    lengths = [TOKENS] * 3 + [TOKENS // 2] * 5
    batches = _batches(eager, lengths)
    _same(_train(eager, batches[:5]), _train(graphed, batches[:5]))
    assert step.captured is None, "two steps unlike the capture in a row kept it"
    before = step.replays
    _same(_train(eager, batches[5:]), _train(graphed, batches[5:]))
    assert step.captured is not None and step.replays == before + 2, (
        f"{step.replays - before} replays at the new shape"
    )
    assert "its inputs differ from the captured step's" in step.eager_reasons, step.eager_reasons
    # Shapes that never repeat: nothing is captured, and the log says why.
    eager, graphed, step = _pair()
    mixed = _batches(eager, [TOKENS, TOKENS // 2] * 2)
    _same(_train(eager, mixed), _train(graphed, mixed))
    assert step.captured is None and step.replays == 0, f"{step.replays} replays of steps whose shape never repeats"
    assert "its shape differs from the step before it" in step.eager_reasons, step.eager_reasons
    # An active dropout inside the backbone draws its mask on the host: such a backbone is never captured.
    eager, graphed, step = _pair()
    next(iter(plan_layers(graphed))).spare_dropout = torch.nn.Dropout(0.1)
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    assert step.captured is None and step.refused and "dropout" in step.refused, step.refused
    log("  a shape that stopped repeating: freed, the new shape captured; an active dropout: eager, as refused")


def check_changed_parameters_and_hooks_leave_the_graph() -> None:
    eager, graphed, step = _pair()
    batches = _batches(eager, [TOKENS] * 8)
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    captured = step.captured
    assert captured is not None
    # A parameter frozen after the capture: the capture is dropped and the next repeated shape is captured afresh.
    for model in (eager, graphed):
        next(p for p in model.parameters() if p.requires_grad).requires_grad_(False)
    _same(_train(eager, batches[3:6]), _train(graphed, batches[3:6]))
    assert step.captured is not None and step.captured is not captured, "a frozen parameter kept the old capture"
    # A parameter trained after the capture: the old capture would leave it without a gradient.
    eager, graphed, step = _pair()
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    captured = step.captured
    for model in (eager, graphed):
        next(p for name, p in model.model.named_parameters() if "self_attn" in name).requires_grad_(False)
    _same(_train(eager, batches[3:6]), _train(graphed, batches[3:6]))
    captured = step.captured
    for model in (eager, graphed):
        next(p for name, p in model.model.named_parameters() if "self_attn" in name).requires_grad_(True)
    _same(_train(eager, batches[6:]), _train(graphed, batches[6:]))
    assert step.captured is None or step.captured is not captured, "a parameter trained after the capture kept it"
    # A hook registered inside the backbone after the capture turns the graphs off.
    eager, graphed, step = _pair()
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    assert step.captured is not None
    late = []
    late_handle = next(iter(plan_layers(graphed))).register_forward_hook(lambda *_: late.append(1))
    _same(_train(eager, batches[3:6]), _train(graphed, batches[3:6]))
    late_handle.remove()
    assert step.captured is None and step.refused and "hooks" in step.refused, step.refused
    assert len(late) == 3, f"a hook registered after the capture ran {len(late)} times in 3 steps"
    # A module hook inside the backbone would run at the capture only, so a backbone with one is never captured.
    eager, graphed, step = _pair()
    seen = []
    handle = next(iter(plan_layers(graphed))).register_forward_hook(lambda *_: seen.append(1))
    _same(_train(eager, batches[:4]), _train(graphed, batches[:4]))
    handle.remove()
    assert step.captured is None and step.refused and "hooks" in step.refused, step.refused
    assert len(seen) >= 4, "the hook did not run at every step"
    # A tensor hook on a trained parameter runs where autograd accumulates, which a replay does not go through.
    for late in (False, True):
        eager, graphed, step = _pair()
        if late:
            _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
        for model in (eager, graphed):
            next(p for name, p in model.model.named_parameters() if "self_attn" in name).register_hook(lambda g: g * 2)
        _same(_train(eager, batches[3:6]), _train(graphed, batches[3:6]))
        assert step.captured is None and step.refused and "tensor hook" in step.refused, (late, step.refused)
    # One trained parameter held by two modules would be handed its gradient once for each.
    eager, graphed, step = _pair()
    for model in (eager, graphed):
        slots = [
            (module, name)
            for module in model.model.modules()
            for name, parameter in module._parameters.items()
            if parameter is not None and parameter.requires_grad
        ]
        shared = slots[0][0]._parameters[slots[0][1]]
        module, name = next(slot for slot in slots[1:] if slot[0]._parameters[slot[1]].shape == shared.shape)
        module._parameters[name] = shared
    _same(_train(eager, batches[:3]), _train(graphed, batches[:3]))
    assert step.captured is None and step.refused and "two modules" in step.refused, step.refused
    log("  a frozen parameter: captured afresh; a newly trained one: the capture dropped")
    log("  a module hook, early or late, a tensor hook, early or late, and a shared parameter: eager, as refused")


@gpu_test_main(exact_world_size=1, prefix="inkling2_training_step_graph", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "replayed_steps_match_eager", check_replayed_steps_match_eager)
    record_check(checks, "a_marked_input_is_copied_not_chained", check_a_marked_input_is_copied_not_chained)
    record_check(checks, "other_shapes_and_positions_run_eagerly", check_other_shapes_and_positions_run_eagerly)
    record_check(
        checks, "inference_and_checkpointed_calls_stay_eager", check_inference_and_checkpointed_calls_stay_eager
    )
    record_check(checks, "one_step_holds_one_replay", check_one_step_holds_one_replay)
    record_check(checks, "gradients_sum_until_cleared", check_gradients_sum_until_cleared)
    record_check(
        checks, "a_shape_that_stops_repeating_frees_the_capture", check_a_shape_that_stops_repeating_frees_the_capture
    )
    record_check(
        checks, "changed_parameters_and_hooks_leave_the_graph", check_changed_parameters_and_hooks_leave_the_graph
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
