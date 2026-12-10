#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager, and
on the fused kernels faster than on FlexAttention; at 2,048 tokens its bf16 gradients (fused and flex) are no further
from the fp64 eager attention's than the bf16 eager attention's; and on a batch of packed documents, a left-padded row
and a sliding window the fused kernels' output and gradients sit as close to fp64 as FlexAttention's."""

import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.kernels import relative_attention
from halo.kernels.relative_attention import RelativeLogits
from halo.models.attention import inkling2_relative_flex as kernel
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4
# Both bf16 kernels round alike, so their errors against fp64 tie to about three digits.
FUSED_OVER_FLEX = 1.05


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    num_key_value_groups = 6
    training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(1, query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(), query, key, value, causal, scaling=query.shape[-1] ** -0.5, position_bias=bias, sinks=sinks
    )
    return out


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The toolkit attention as dispatched: the fused kernels at bf16."""
    out, _ = inkling2_relative_flex_attention(
        _Layer(), query, key, value, None, scaling=query.shape[-1] ** -0.5, position_bias=relative, sinks=sinks
    )
    return out


def _on_flex(attention):
    """``attention`` with the fused kernels off, so a bf16 call runs FlexAttention."""

    def run(*args, **kwargs):
        with mock.patch.object(kernel, "_runs_fused", return_value=False):
            return attention(*args, **kwargs)

    return run


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def fused():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", _on_flex(fused)), ("fused", fused)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        "  8,192 tokens fwd+bwd: "
        + ", ".join(f"{name} {ms:.1f} ms / {peak:.1f} GiB peak" for name, (ms, peak) in times.items())
    )
    for name in ("flex", "fused"):
        assert times[name][0] < times["eager"][0], f"{name} is slower than eager"
        assert times[name][1] < times["eager"][1], f"{name} peaks above eager"
    assert times["fused"][0] < times["flex"][0], "the fused kernels are slower than FlexAttention"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_eager_attention, torch.float64)
    errors = {}
    attentions = (("eager", _eager_attention), ("flex", _on_flex(_flex_attention)), ("fused", _flex_attention))
    for label, attention in attentions:
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: " + ", ".join(f"{label} {errors[label][name]:.2e}" for label, _ in attentions))
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    gradients = [name for name in reference if name != "output"]
    eager_error = sum(errors["eager"][name] for name in gradients)
    for label in ("flex", "fused"):
        error = sum(errors[label][name] for name in gradients)
        assert error <= eager_error, (
            f"{label} gradients are further from fp64 than eager's: summed relative error {error:.2e} against "
            f"{eager_error:.2e}"
        )


def _masked_reference(query, key, value, relative, sinks, position_ids, padding_mask, window) -> torch.Tensor:
    """The attention under documents, padding and a window, dense: ``[B, Q, H, D]``."""
    batch, heads, length, _ = query.shape
    extent = relative.shape[-1]
    key, value = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (key, value))
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    first = kernel._first_keys(position_ids, window, batch, length)
    reach = (distance >= 0) & (positions[None, None, :] >= first[:, :, None]) & padding_mask.bool()[:, None, :]
    scores = (query @ key.transpose(-1, -2)) * query.shape[-1] ** -0.5 + bias
    scores = torch.cat([scores.masked_fill(~reach[:, None], float("-inf")), sinks], dim=-1)
    weights = torch.softmax(scores, dim=-1)[..., :-1]
    return (weights @ value).transpose(1, 2)


def check_fused_masks_against_fp64() -> None:
    """Two rows of 700 tokens (6 query and 2 KV heads of 128, extent 200, window 256): three packed documents in one,
    seven left-padding tokens in the other."""
    heads, kv_heads, head_dim, extent, length, window = 6, 2, 128, 200, 700, 256
    generator = torch.Generator(device=DEV).manual_seed(5)
    shapes = {
        "query": (2, heads, length, head_dim),
        "key": (2, kv_heads, length, head_dim),
        "value": (2, kv_heads, length, head_dim),
        "relative": (2, heads, length, extent),
        "sinks": (2, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }
    position_ids = torch.stack(
        [
            torch.cat([torch.arange(n, device=DEV) for n in (300, 212, 188)]),
            torch.arange(length, device=DEV),
        ]
    )
    padding_mask = torch.ones(2, length, dtype=torch.int64, device=DEV)
    padding_mask[1, :7] = 0
    probe = torch.randn(2, length, heads, head_dim, device=DEV, dtype=torch.float64, generator=generator)

    def toolkit(query, key, value, relative, sinks):
        out, _ = inkling2_relative_flex_attention(
            _Layer(),
            query,
            key,
            value,
            padding_mask,
            scaling=head_dim**-0.5,
            sliding_window=window,
            position_bias=relative,
            sinks=sinks,
            position_ids=position_ids,
        )
        return out

    def reference(query, key, value, relative, sinks):
        return _masked_reference(query, key, value, relative, sinks, position_ids, padding_mask, window)

    def output_and_gradients(attention, dtype):
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        (out.double() * probe).sum().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    truth = output_and_gradients(reference, torch.float64)
    errors = {}
    for label, attention in (("flex", _on_flex(toolkit)), ("fused", toolkit)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {name: ((got[name] - truth[name]).norm() / truth[name].norm()).item() for name in truth}
    for name in truth:
        log(f"  bf16 vs fp64, {name}: flex {errors['flex'][name]:.2e}, fused {errors['fused'][name]:.2e}")
    flex_error, fused_error = (sum(errors[label].values()) for label in ("flex", "fused"))
    assert fused_error <= FUSED_OVER_FLEX * flex_error, (
        f"the fused kernels are further from fp64 than FlexAttention: summed relative error {fused_error:.3e} "
        f"against {flex_error:.3e}"
    )


def check_layers_share_the_query_stops() -> None:
    """Three fused calls on one ``position_ids``, as the layers of a forward make them: the backward's per-block
    query stops are computed in the first and read in the others, and hold, per block of keys, the count of
    queries whose first key is at or before the block's last."""
    heads, kv_heads, head_dim, extent, length, window = 6, 2, 128, 200, 700, 256
    generator = torch.Generator(device=DEV).manual_seed(6)
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in (300, 212, 188)])[None]
    padding_mask = torch.ones(1, length, dtype=torch.int64, device=DEV)
    shapes = ((heads, head_dim), (kv_heads, head_dim), (kv_heads, head_dim), (heads, extent), (heads, 1))
    with mock.patch.object(torch, "searchsorted", wraps=torch.searchsorted) as searches:
        for _ in range(3):
            query, key, value, relative, sinks = (
                torch.randn(1, h, length, w, device=DEV, generator=generator).bfloat16().requires_grad_()
                for h, w in shapes
            )
            out, _ = inkling2_relative_flex_attention(
                _Layer(),
                query,
                key,
                value,
                padding_mask,
                scaling=head_dim**-0.5,
                sliding_window=window,
                position_bias=relative,
                sinks=sinks,
                position_ids=position_ids,
            )
            out.float().sum().backward()
            assert torch.isfinite(key.grad).all()
    assert searches.call_count == 1, f"the query stops were computed {searches.call_count} times"
    first = kernel._first_keys(position_ids, window, 1, length)
    bounds = kernel._key_bounds(position_ids, padding_mask, window, 1, length)[0]
    block, stops = getattr(bounds, relative_attention._QUERY_STOPS_ATTR)
    last = (torch.arange(-(-length // block), device=DEV) * block + block - 1).clamp(max=length - 1)
    assert torch.equal(stops, (first[:, :, None] <= last).sum(1).int())
    assert relative_attention._query_stops(first.clone(), block).equal(stops)


def check_mini_rebuilding_logits_matches_eager() -> None:
    """The tiny model's logits are far under the share of the device at which a layer hands them over unbuilt, so
    the other checks keep them built. With the share at zero every layer's attention rebuilds them."""
    with mock.patch.object(inkling2_family, "_REBUILT_LOGITS_DEVICE_SHARE", 0.0):
        calls = mock.Mock(wraps=RelativeLogits.dense)
        with mock.patch.object(RelativeLogits, "dense", lambda logits: calls(logits)):
            check_matches_eager(family="inkling2_loop_text")
    assert calls.call_count, "no attention call took the logits unbuilt"


def check_unbuilt_logits_match_built() -> None:
    """The fused kernels handed ``RelativeLogits`` (the states and the projection) against the logits built ahead:
    the same output and input gradients bit for bit, the projection's gradient within bf16 rounding (one matmul here,
    a sum of per-token products in autograd), and no tensor of the logits' size kept for the backward."""
    heads, kv_heads, head_dim, extent, rank, length, window = 6, 2, 128, 200, 16, 700, 256
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in (300, 212, 188)])[None]
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "sinks": (1, heads, length, 1),
        "states": (1, length, heads, rank),
        "proj": (rank, extent),
    }

    def output_and_gradients(unbuilt: bool):
        generator = torch.Generator(device=DEV).manual_seed(7)
        inputs = {
            name: torch.randn(*shape, device=DEV, generator=generator).bfloat16().requires_grad_()
            for name, shape in shapes.items()
        }
        logits = RelativeLogits(inputs["states"], inputs["proj"])
        out, _ = inkling2_relative_flex_attention(
            _Layer(),
            inputs["query"],
            inputs["key"],
            inputs["value"],
            None,
            scaling=head_dim**-0.5,
            sliding_window=window,
            position_bias=logits if unbuilt else logits.dense(),
            sinks=inputs["sinks"],
            position_ids=position_ids,
        )
        node = out.grad_fn
        while type(node).__name__ != "_RelativeAttentionBackward":
            node = node.next_functions[0][0]
        kept = max(tensor.numel() for tensor in node.saved_tensors if tensor is not None)
        out.float().square().sum().backward()
        return {"output": out.detach(), **{name: tensor.grad for name, tensor in inputs.items()}}, kept

    built, kept_built = output_and_gradients(False)
    unbuilt, kept_unbuilt = output_and_gradients(True)
    for name in built:
        if name != "proj":
            assert torch.equal(built[name], unbuilt[name]), f"{name} differs between built and unbuilt logits"
    gap = ((built["proj"].float() - unbuilt["proj"].float()).norm() / built["proj"].float().norm()).item()
    assert gap < 2e-2, f"the projection's gradient is {gap:.2e} apart"
    logits_size = heads * length * extent
    assert kept_built >= logits_size > kept_unbuilt, (kept_built, kept_unbuilt, logits_size)
    log(f"  largest tensor kept for the backward: {kept_built:,} values built, {kept_unbuilt:,} unbuilt")


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "fused_masks_against_fp64", check_fused_masks_against_fp64)
    record_check(checks, "layers_share_the_query_stops", check_layers_share_the_query_stops)
    record_check(checks, "unbuilt_logits_match_built", check_unbuilt_logits_match_built)
    record_check(checks, "mini_matches_eager_rebuilding_logits", check_mini_rebuilding_logits_matches_eager)
    return {"checks": checks}


if __name__ == "__main__":
    run()
