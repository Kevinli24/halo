#!/usr/bin/env python
"""Inkling 2's fused short convolution, L2 clip and output gate (``halo/kernels/short_convolution.py``, ``l2_clip.py``,
``sigmoid_gate.py``): on bf16 inputs their output and gradients (inputs, convolution weight, learned scale) sit no
further from the same
function in fp64 than torch's bf16 arithmetic does, with each norm, a packed row's document positions and a padding
mask; the tiny Inkling 2 and Inkling-2-Mini (fp32) give the unfused path's logits and parameter gradients on a
left-padded batch and on a packed row; an fp32 output on bf16 inputs holds the bf16 output's values and gives its
gradients bit for bit, in the kernel and through a bf16 Inkling-2-Mini whose layers ask for it; and at Mini's width, 8,192 tokens, the convolution, the key projections (static
and per-token taps), the query projection and the gated output projection run forward and backward faster."""

import time
from contextlib import nullcontext
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels.l2_clip import l2_clip
from halo.kernels.short_convolution import NORM_L2_CLIP, NORM_NONE, NORM_RMS, short_convolution
from halo.kernels.sigmoid_gate import sigmoid_gate
from halo.models.families import inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
KERNEL = 4
TOKENS = 4096
# Rounded once against torch's two roundings: no further from fp64, up to reordered sums.
KERNEL_RATIO = 1.05
FLOOR = 1e-5
# fp32 on both paths, reordered reductions.
TOLERANCE = 2e-4
DOCUMENTS = (20, 33, 11)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()


def _grads(fn, inputs, probe):
    inputs = [t.detach().clone().requires_grad_(True) for t in inputs]
    out = fn(*inputs)
    out.backward(probe.to(out.dtype))
    return [out.detach()] + [t.grad for t in inputs]


def _reference_convolution(x, weight, positions, mask, norm, param, head_width, round_to=None, dynamic=None):
    """Upstream's arithmetic at x's dtype widened to fp32 (fp64 for fp64), the convolution output rounded to
    ``round_to`` before the norm as upstream rounds it. ``dynamic`` ``[batch, tokens, heads, K]`` adds per-token taps."""
    wide = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(wide)
    masked = xf if mask is None else xf * mask[..., None].to(wide)
    out = xf.clone()
    for lag in range(KERNEL):
        source = torch.zeros_like(masked)
        source[:, lag:] = masked[:, : x.shape[1] - lag]
        if positions is not None:
            source = source * (positions[..., None] >= lag)
        tap = weight[:, KERNEL - 1 - lag].to(wide)
        if dynamic is not None:
            tap = tap + dynamic[..., lag].to(wide).repeat_interleave(head_width, dim=-1)
        out = out + source * tap
    y = out / ((2 if dynamic is not None else 1) * KERNEL + 1) ** 0.5
    if round_to is not None:
        y = y.to(round_to).to(wide)
    if norm == NORM_NONE:
        return y
    y = y.view(*y.shape[:-1], -1, head_width)
    if norm == NORM_L2_CLIP:
        y = y * (param / (torch.linalg.vector_norm(y, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    else:
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + param)
    return y.flatten(-2)


def _reference_clip(x, scale, positions, threshold, alpha, n_floor, round_to=None):
    wide = torch.float64 if x.dtype == torch.float64 else torch.float32
    v = x.to(wide) * scale.to(wide)
    out = v * (threshold / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    if positions is None:
        return out
    if round_to is not None:
        out = out.to(round_to).to(wide)
    tau = 1.0 + alpha * torch.log(((positions + 1).to(wide) / n_floor).clamp(min=1.0))
    return out * tau[..., None, None]


def _packed_positions(tokens: int) -> torch.Tensor:
    return torch.cat([torch.arange(n) for n in (tokens // 2, 3, tokens // 4, tokens - tokens // 2 - tokens // 4 - 3)])


def check_kernels_against_fp64() -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    positions = _packed_positions(TOKENS)[None].to(DEV)
    mask = torch.ones(1, TOKENS, device=DEV)
    mask[0, 100:140] = 0
    worst = 0.0
    cases = [
        (2304, NORM_NONE, 0.0, None, False),
        (1024, NORM_L2_CLIP, 3.0, 128, False),
        (1024, NORM_RMS, 1e-6, 128, False),
        (1024, NORM_L2_CLIP, 3.0, 128, True),
        (1024, NORM_RMS, 1e-6, 128, True),
    ]
    for width, norm, param, head_width, dynamic in cases:
        for pos, msk in ((None, None), (positions, mask)):
            x = torch.randn(1, TOKENS, width, device=DEV, generator=generator).to(torch.bfloat16) * 2
            weight = torch.randn(width, KERNEL, device=DEV, generator=generator) * 0.5
            inputs = [x, weight]
            if dynamic:
                heads = width // head_width
                inputs.append(
                    (torch.randn(1, TOKENS, heads, KERNEL, device=DEV, generator=generator) * 0.5).bfloat16()
                )
            probe = torch.randn(1, TOKENS, width, device=DEV, generator=generator)
            exact = _grads(
                lambda a, w, *d: _reference_convolution(
                    a.double(), w.double(), pos, msk, norm, param, head_width, None, d[0].double() if d else None
                ),
                inputs,
                probe,
            )
            fused = _grads(
                lambda a, w, *d: short_convolution(a, w, pos, msk, norm, param, head_width, d[0] if d else None),
                inputs,
                probe,
            )
            bf16 = _grads(
                lambda a, w, *d: _reference_convolution(
                    a, w, pos, msk, norm, param, head_width, torch.bfloat16, d[0] if d else None
                ).to(torch.bfloat16),
                inputs,
                probe,
            )
            errors = [(_rel(f, e), _rel(b, e)) for f, b, e in zip(fused, bf16, exact, strict=True)]
            ratio = max(f / max(b, FLOOR) for f, b in errors)
            worst = max(worst, ratio)
            names = ("out", "dx", "dw", "ddynamic")
            log(
                f"  convolution {width} norm {norm} dynamic {dynamic} packed {pos is not None}: "
                + ", ".join(f"{n} {f:.1e}/{b:.1e}" for n, (f, b) in zip(names, errors, strict=False))
            )
    for heads, head_width, log_scaled in ((24, 128, False), (24, 128, True), (24, 16, True)):
        x = torch.randn(2, TOKENS // 2, heads, head_width, device=DEV, generator=generator).to(torch.bfloat16) * 0.5
        scale = (1 + 0.3 * torch.randn(heads, head_width, device=DEV, generator=generator)).to(torch.bfloat16)
        pos = positions.view(2, TOKENS // 2) if log_scaled else None
        probe = torch.randn(x.shape, device=DEV, generator=generator)
        args = (8.0, 0.1, 64.0)
        exact = _grads(lambda a, s: _reference_clip(a.double(), s.double(), pos, *args), [x, scale], probe)
        fused = _grads(lambda a, s: l2_clip(a, args[0], s, pos, args[1], args[2]), [x, scale], probe)
        bf16 = _grads(
            lambda a, s: _reference_clip(a, s, pos, *args, torch.bfloat16).to(torch.bfloat16), [x, scale], probe
        )
        errors = [(_rel(f, e), _rel(b, e)) for f, b, e in zip(fused, bf16, exact, strict=True)]
        worst = max(worst, max(f / max(b, FLOOR) for f, b in errors))
        log(
            f"  l2 clip {heads}x{head_width} log {log_scaled}: "
            + ", ".join(f"{n} {f:.1e}/{b:.1e}" for n, (f, b) in zip(("out", "dx", "dscale"), errors, strict=True))
        )
    x, gate = (torch.randn(2, TOKENS, 3072, device=DEV, generator=generator).to(torch.bfloat16) for _ in range(2))
    probe = torch.randn(x.shape, device=DEV, generator=generator)
    exact = _grads(lambda a, g: a.double() * torch.sigmoid(g.double()), [x, gate], probe)
    fused = _grads(sigmoid_gate, [x, gate], probe)
    bf16 = _grads(_eager_gate, [x, gate], probe)
    errors = [(_rel(f, e), _rel(b, e)) for f, b, e in zip(fused, bf16, exact, strict=True)]
    worst = max(worst, max(f / max(b, FLOOR) for f, b in errors))
    log(
        "  sigmoid gate: "
        + ", ".join(f"{n} {f:.1e}/{b:.1e}" for n, (f, b) in zip(("out", "dx", "dgate"), errors, strict=False))
    )
    log(f"  worst fused/bf16 error ratio {worst:.3f}")
    assert worst <= KERNEL_RATIO, f"a fused kernel sits {worst:.3f}x further from fp64 than bf16 torch"


def _eager_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Upstream's gate: the fp32 sigmoid times the fp32 attention output, rounded to its dtype."""
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def _unfused():
    """The toolkit forwards with the kernels declined and the gate eager, so every module runs its unfused path."""
    return mock.patch.multiple(
        inkling2,
        supports_short_convolution=lambda *a, **k: False,
        supports_l2_clip=lambda *a, **k: False,
        sigmoid_gate=_eager_gate,
    )


def _forward_backward(model, input_ids, fused: bool, **kwargs):
    model.zero_grad(set_to_none=True)
    with nullcontext() if fused else _unfused():
        logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
        mask = kwargs.get("attention_mask")
        weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
        (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def check_tiny_models_match_unfused() -> None:
    apply_inkling2_patches()
    for family in ("inkling2_text", "inkling2_loop_text"):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_FAMILIES[family])
        excite_messages(model)
        model.to(DEV)
        generator = torch.Generator(device=DEV).manual_seed(1)
        padded = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV, generator=generator)
        attention_mask = torch.ones_like(padded)
        attention_mask[1, :7] = 0
        packed = torch.randint(3, model.config.vocab_size, (1, sum(DOCUMENTS)), device=DEV, generator=generator)
        position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS])[None]
        for name, ids, kwargs in (
            ("padded", padded, {"attention_mask": attention_mask}),
            ("packed", packed, {"position_ids": position_ids}),
        ):
            fused_logits, fused_grads = _forward_backward(model, ids, True, **kwargs)
            plain_logits, plain_grads = _forward_backward(model, ids, False, **kwargs)
            gap = ((fused_logits - plain_logits).abs().max() / plain_logits.abs().max()).item()
            assert fused_grads.keys() == plain_grads.keys()
            grad_gaps = {
                key: (
                    (fused_grads[key] - plain_grads[key]).abs().max() / plain_grads[key].abs().max().clamp(min=1e-6)
                ).item()
                for key in plain_grads
            }
            worst = max(grad_gaps, key=grad_gaps.get)
            log(f"  {family} {name}: logits gap {gap:.1e}, worst gradient gap {grad_gaps[worst]:.1e} ({worst})")
            assert gap < TOLERANCE, f"{family} {name}: logits differ from unfused by {gap:.2e}"
            assert grad_gaps[worst] < TOLERANCE, f"{family} {name}: {worst} differs by {grad_gaps[worst]:.2e}"


def check_a_wider_output_holds_the_same_values() -> None:
    """``out_dtype`` fp32 on bf16 inputs, with document positions and a padding mask: the bf16 output's values and,
    from the same probe, its gradients, bit for bit. Then a bf16 Inkling-2-Mini, whose layers have their own two
    convolutions write fp32: the logits and parameter gradients of the convolutions writing bf16."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    width = 2304
    positions = _packed_positions(TOKENS)[None].to(DEV)
    mask = torch.ones(1, TOKENS, device=DEV)
    mask[0, 100:140] = 0
    x = torch.randn(1, TOKENS, width, device=DEV, generator=generator).to(torch.bfloat16) * 2
    weight = torch.randn(width, KERNEL, device=DEV, generator=generator) * 0.5
    probe = torch.randn(1, TOKENS, width, device=DEV, generator=generator)
    narrow = _grads(lambda a, w: short_convolution(a, w, positions, mask), [x, weight], probe)
    wide = _grads(lambda a, w: short_convolution(a, w, positions, mask, out_dtype=torch.float32), [x, weight], probe)
    assert (narrow[0].dtype, wide[0].dtype) == (torch.bfloat16, torch.float32)
    for name, n, w in zip(("out", "dx", "dw"), narrow, wide, strict=True):
        assert torch.equal(n.float(), w.float()), f"the fp32 output's {name} differs from the bf16 output's"

    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.to(DEV, torch.bfloat16)
    ids = torch.randint(3, model.config.vocab_size, (2, 48), device=DEV, generator=generator)
    asked = []

    def writes_bf16(*args, out_dtype=None, **kwargs):
        asked.append(out_dtype)
        return short_convolution(*args, **kwargs)

    wide_logits, wide_grads = _forward_backward(model, ids, True)
    with mock.patch.object(inkling2, "short_convolution", writes_bf16):
        narrow_logits, narrow_grads = _forward_backward(model, ids, True)
    assert torch.float32 in asked, "premise: no layer asked its convolutions for fp32"
    assert torch.equal(wide_logits, narrow_logits), "the logits differ"
    differing = [key for key in narrow_grads if not torch.equal(wide_grads[key], narrow_grads[key])]
    log(f"  fp32 output: {len(narrow_grads)} parameter gradients, {asked.count(torch.float32)} fp32 calls")
    assert not differing, f"gradients differ: {differing[:4]}"


def _timed(fn) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(9):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[4]


def check_faster() -> None:
    """Mini's release shapes: a 2304-wide convolution, the 8x128 key and value projections, 24x128 queries."""
    apply_inkling2_patches()
    config = loop_modeling.Inkling2LoopTextConfig()
    tokens = 8192
    positions = _packed_positions(tokens)[None].to(DEV)
    x = torch.randn(1, tokens, config.hidden_size, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    convolution = loop_modeling.Inkling2LoopShortConvolution(config.hidden_size, KERNEL, 0, 2).to(DEV)
    key = loop_modeling.Inkling2LoopKeyValueProjection(config, 8, 128, 0, 0, is_key=True).to(DEV)
    key.linear.to(torch.bfloat16)
    full_key = loop_modeling.Inkling2LoopKeyValueProjection(config, 8, 128, 5, 0, is_key=True, dynamic=True).to(DEV)
    full_key.to(torch.bfloat16)
    query = loop_modeling.Inkling2LoopQueryProjection(config, 24, 128, log_scaling=True).to(DEV)
    query.linear.to(torch.bfloat16)
    output = loop_modeling.Inkling2LoopGatedOutputProjection(config, 24, 128).to(DEV, torch.bfloat16)
    attn_output = torch.randn(1, tokens, 3072, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    for module in (convolution, key.sconv, full_key.sconv):
        module.document_positions = positions
    modules = {
        "convolution": lambda: convolution(x),
        "key projection": lambda: key(x),
        "full layer's key projection": lambda: full_key(x),
        "query projection": lambda: query(x, positions),
        "gated output projection": lambda: output(attn_output, x),
    }
    for name, call in modules.items():

        def step(call=call):
            out = call()
            out.backward(torch.ones_like(out))

        # Interleaved rounds, each side's best: a GPU ramping its clock up slows whichever runs first.
        fused, plain = float("inf"), float("inf")
        for _ in range(3):
            fused = min(fused, _timed(step))
            with _unfused():
                plain = min(plain, _timed(step))
        log(f"  {name}, {tokens:,} tokens fwd+bwd: unfused {plain:.2f} ms, fused {fused:.2f} ms")
        assert fused < plain, f"the fused {name} is slower than unfused"


@gpu_test_main(exact_world_size=1, prefix="inkling2_projections", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "kernels_against_fp64", check_kernels_against_fp64)
    record_check(checks, "tiny_models_match_unfused", check_tiny_models_match_unfused)
    record_check(checks, "a_wider_output_holds_the_same_values", check_a_wider_output_holds_the_same_values)
    record_check(checks, "faster", check_faster)
    return {"checks": checks}


if __name__ == "__main__":
    run()
