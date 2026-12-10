#!/usr/bin/env python
"""``gradient_checkpointing_plan`` on a looped decoder, on the CUDA kernels: a 12-layer Inkling-2-Mini at the release
widths (layers 6-11 run three times, 24 layer calls; EP layers at EP 1, the LoRA recipe's frozen step shape, one packed
row). From one fully checkpointed step the plan's prediction covers every policy's measured peak and stays near it,
where one activation set per layer reads under it; the unchecked step is faster than the fully checkpointed one; and
on the tiny Mini in fp32 every policy gives full checkpointing's loss bitwise and its gradients to rounding."""

import dataclasses
import time

import torch
from transformers import AutoModelForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, StepMemoryProbe
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    apply_checkpointing_policy,
    candidate_policies,
    checkpoints_layer,
    plan_layer_calls,
    predict_peak,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.memory import cleanup_memory
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
TOKENS = 512
GIB = 2**30
# The prediction holds every unchecked set through the backward's first recompute and one layer's forward transient
# at the head phase, about a set and a half over what a step holds: measured 7 to 9% at this size.
PREDICTION_HEADROOM = 1.15
# fp32 sums of the gradients several layers send one block state, in an order the policy moves.
GRADIENT_RTOL = 1e-5
DOCUMENTS = (120, 77, 59)


def _positions(tokens: int) -> torch.Tensor:
    lengths = (tokens // 2, tokens // 4, tokens - tokens // 2 - tokens // 4)
    return torch.cat([torch.arange(n) for n in lengths])[None].to(DEV)


def _release_width_model():
    """Every weight frozen and a gradient through every layer, as LoRA on the release trains it."""
    text = Inkling2LoopTextConfig(num_hidden_layers=12, loop_layer_index_end=12, n_routed_experts=8, use_cache=False)
    attn = register_inkling2_relative_flex()
    apply_family_patches(text, attn)
    text._attn_implementation = attn
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(text, torch_dtype=torch.bfloat16).to(DEV).train()
    model = apply_ep_layers(model, ParallelismConfig().ep_config())
    model.requires_grad_(False)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model, text


def check_prediction_covers_every_policy() -> None:
    model, text = _release_width_model()
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, text.unpadded_vocab_size, (1, TOKENS), generator=generator).to(DEV)
    positions = _positions(TOKENS)

    def step(after_backward=None) -> None:
        embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        hidden = model.model(inputs_embeds=embeds, position_ids=positions, use_cache=False).last_hidden_state
        hidden.float().square().mean().backward()
        if after_backward is not None:
            after_backward()

    for _ in range(2):
        step()
    probe = StepMemoryProbe(model, CUDA_MEMORY)
    step(probe.mark_backward_end)
    reading = probe.close()
    calls = plan_layer_calls(model)
    assert calls == (1,) * 6 + (3,) * 6, calls
    first, *later = reading.pass_recompute_bytes
    log(
        f"  fully checkpointed peak {reading.peak / GIB:.3f} GiB; a call's activations by pass "
        + " / ".join(f"{held / 2**20:.0f}" for held in reading.pass_recompute_bytes)
        + f" MiB at {TOKENS} tokens"
    )
    assert len(later) == 2 and min(later) > 1.4 * first, reading.pass_recompute_bytes
    one_per_layer = dataclasses.replace(reading, pass_recompute_bytes=())
    times = {}
    for k in candidate_policies(len(calls))[::-1]:
        apply_checkpointing_policy(model, k)
        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        times[k] = (time.perf_counter() - start) / 3 * 1e3
        measured = torch.cuda.max_memory_allocated()
        predicted = predict_peak(reading, calls, k)
        old = predict_peak(one_per_layer, (1,) * len(calls), k)
        log(
            f"  every_n_layers {k}: measured {measured / GIB:.3f} GiB, predicted {predicted / GIB:.3f} "
            f"({predicted / measured:.3f}x), one set per layer {old / GIB:.3f} ({old / measured:.3f}x), "
            f"{times[k]:.0f} ms a step"
        )
        assert measured <= predicted <= PREDICTION_HEADROOM * measured, (k, measured, predicted)
        # One set per layer misses a looped layer's later passes. A policy that leaves only single-call layers
        # unchecked (every layer but each 12th: layer 0 alone) gives it nothing to miss.
        if any(count > 1 and not checkpoints_layer(index, k) for index, count in enumerate(calls)):
            assert old < measured, f"every_n_layers {k}: one set per layer covers a looped layer's passes"
    # No checkpointing drops every recompute; the policies between are logged, as a laptop's clock moves by more
    # than their steps differ.
    assert times[0] < times[1], times


def _tiny(dtype: torch.dtype = torch.float32):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    attn = register_inkling2_relative_flex()
    apply_family_patches(model.config, attn)
    model.config._attn_implementation = attn
    model = apply_ep_layers(model.to(DEV, dtype).train(), ParallelismConfig().ep_config())
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def check_gradients_do_not_move() -> None:
    model = _tiny()
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(3, model.config.unpadded_vocab_size, (1, sum(DOCUMENTS)), generator=generator).to(DEV)
    positions = torch.cat([torch.arange(n) for n in DOCUMENTS])[None].to(DEV)

    def grads():
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids, position_ids=positions, use_cache=False).loss
        loss.backward()
        return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    loss_full, full = grads()
    loss_again, again = grads()
    assert loss_again == loss_full and all(torch.equal(again[n], full[n]) for n in full), "a rerun moved the gradients"
    worst = 0.0
    for k in candidate_policies(len(plan_layer_calls(model)))[:-1]:
        apply_checkpointing_policy(model, k)
        loss, moved = grads()
        assert loss == loss_full, f"every_n_layers {k}: loss {loss!r} against {loss_full!r}"
        assert moved.keys() == full.keys()
        gap = max(((moved[n] - full[n]).norm() / full[n].norm().clamp_min(1e-30)).item() for n in full)
        worst = max(worst, gap)
        assert gap < GRADIENT_RTOL, f"every_n_layers {k}: a gradient moved by {gap:.2e}"
    log(f"  every policy: loss bitwise, worst relative gradient gap {worst:.1e} over {len(full)} tensors")


@gpu_test_main(exact_world_size=1, prefix="inkling2_loop_checkpointing_plan", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "prediction_covers_every_policy", check_prediction_covers_every_policy)
    # The release-width model's weights and activations, before the tiny one's readings.
    cleanup_memory()
    record_check(checks, "gradients_do_not_move", check_gradients_do_not_move)
    return {"checks": checks}


if __name__ == "__main__":
    run()
