#!/usr/bin/env python
"""Inkling 2's fused kernels compile at the load, not in a step (``halo/models/families/inkling2_warmup.py``): on an
Inkling-2-Mini of the release's widths in bf16, after the registered warm-up of a run of several processes and the
attention's, no step compiles a binary, on plain, padded and packed rows, at lengths and batch sizes that are and are
not multiples of 16, with every weight frozen and with every weight trained; a run of one process warms nothing and
its first step compiles; and a CUDA call a fused kernel declines says why, once."""

import time
from unittest import mock

import torch
from transformers import AutoModelForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from triton.runtime.jit import JITFunction

from halo.kernels import block_residual, l2_clip, message_gate, relative_attention, short_convolution, sigmoid_gate
from halo.model_loading.model_preparation import apply_family_patches
from halo.models import kernel_warmups
from halo.models.attention import inkling2_relative_flex as attention
from halo.models.families import inkling2, inkling2_warmup
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KERNEL_FILES = (block_residual, l2_clip, message_gate, relative_attention, short_convolution, sigmoid_gate)
KERNELS = [fn for module in KERNEL_FILES for fn in vars(module).values() if isinstance(fn, JITFunction)]
# Triton specializes an integer argument that is 1 or a multiple of 16: both kinds of batch and of length.
ROWS = ((1, 256), (3, 37), (16, 48))
DOCUMENTS = (20, 33, 11)


def _compiled_binaries() -> set[tuple[str, str]]:
    """``(kernel, key)`` per compiled binary: the key holds what Triton specialized it on."""
    device = torch.cuda.current_device()
    return {
        (f"{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}", str(key))
        for fn in KERNELS
        for key in fn.device_caches[device][0]
    }


def _clear_kernel_caches() -> None:
    for fn in KERNELS:
        fn.device_caches.clear()


def _release_width_model():
    text = Inkling2LoopTextConfig(n_routed_experts=8, use_cache=False)
    attn = attention.register_inkling2_relative_flex()
    apply_family_patches(text, attn)
    text._attn_implementation = attn
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(text, torch_dtype=torch.bfloat16).to(DEV).train()


def _step(model, batch: int, tokens: int, **kwargs) -> None:
    ids = torch.randint(3, model.config.unpadded_vocab_size, (batch, tokens), device=DEV)
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    model(inputs_embeds=embeds, use_cache=False, **kwargs).logits.float().square().mean().backward()


def _steps(model) -> None:
    """Plain rows, a left-padded batch and a packed row."""
    for batch, tokens in ROWS:
        _step(model, batch, tokens)
    attention_mask = torch.ones(2, 48, dtype=torch.long, device=DEV)
    attention_mask[1, :7] = 0
    _step(model, 2, 48, attention_mask=attention_mask)
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS])[None]
    _step(model, 1, sum(DOCUMENTS), position_ids=position_ids)


def _warm(model) -> None:
    kernel_warmups.warm_registered_kernels(model)
    attention.warm_inkling2_relative_flex_kernels(model, dtype=torch.bfloat16)


def check_no_step_compiles_after_the_warm_up() -> None:
    model = _release_width_model()
    _clear_kernel_caches()
    started = time.perf_counter()
    with mock.patch.object(inkling2_warmup, "get_global_world_size", return_value=2):
        _warm(model)
    warm = _compiled_binaries()
    log(f"  the warm-ups compiled {len(warm)} binaries in {time.perf_counter() - started:.1f} s")
    assert warm, "the warm-ups compiled nothing"
    for trained in (False, True):
        model.requires_grad_(trained)
        _steps(model)
        late = sorted(_compiled_binaries() - warm)
        for kernel, key in late:
            log(f"  compiled in a step: {kernel} {key}")
        weights = "trained" if trained else "frozen"
        assert not late, f"compiled in a step, weights {weights}: {sorted({kernel for kernel, _ in late})}"


def check_one_process_compiles_at_first_use() -> None:
    """Also the negative control of the count: with no warm-up a step compiles."""
    model = _release_width_model()
    model.requires_grad_(False)
    _clear_kernel_caches()
    kernel_warmups.warm_registered_kernels(model)
    assert not _compiled_binaries(), "a run of one process warmed its kernels at the load"
    _step(model, 1, 48)
    assert _compiled_binaries()


def check_a_declined_cuda_call_says_why_once() -> None:
    """The tiny model's relative width of 4 is under the clip kernel's 16, and its fp32 heads of 32 are not the
    attention kernels' bf16 heads of 64 or 128."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV)
    ids = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV)
    with (
        mock.patch.object(inkling2, "_warned_fallbacks", set()),
        mock.patch.object(inkling2.logger, "warning") as warning,
    ):
        model(input_ids=ids, use_cache=False)
        said = [call.args[1:] for call in warning.call_args_list]
        model(input_ids=ids, use_cache=False)
        assert len(warning.call_args_list) == len(said) == len(set(said)), "a fallback was logged twice"
    log(f"  logged once: {said}")
    assert any(kernel == "L2 clip" and "head width" in reason for kernel, reason in said), said
    heads = torch.zeros(1, 4, 48, 32, device=DEV)
    with (
        mock.patch.object(attention, "_warned_fallbacks", set()),
        mock.patch.object(attention.logger, "warning") as warning,
    ):
        assert not attention._runs_fused(heads, heads, heads) and not attention._runs_fused(heads, heads, heads)
        assert warning.call_count == 1, warning.call_count
        assert attention._runs_fused(*(torch.zeros(1, 4, 48, 64, device=DEV, dtype=torch.bfloat16),) * 3)
        assert not attention._runs_fused(heads.cpu(), heads.cpu(), heads.cpu())
        assert warning.call_count == 1, "a call on the fused kernels, or off CUDA, was logged"


@gpu_test_main(exact_world_size=1, prefix="inkling2_kernel_warmup", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "no_step_compiles_after_the_warm_up", check_no_step_compiles_after_the_warm_up)
    record_check(checks, "one_process_compiles_at_first_use", check_one_process_compiles_at_first_use)
    record_check(checks, "a_declined_cuda_call_says_why_once", check_a_declined_cuda_call_says_why_once)
    return {"checks": checks}


if __name__ == "__main__":
    run()
