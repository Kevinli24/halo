#!/usr/bin/env python
"""Inkling-2-Mini's message gate at the release's width (2304, rank 64), 8,192 tokens: the fused norms and combine
(the CUDA path of the toolkit forward) match the eager gate, output and the gradients of the hidden state, the message
and the three projections, and run faster forward and backward. The down projection's bf16 input rounds alike on both
paths, so its gradient differs by flipped bf16 roundings, not by the kernels' fp32 arithmetic."""

import time
from types import SimpleNamespace

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families import inkling2
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, RANK, TOKENS = 2304, 64, 8192
# fp32 arithmetic on both paths, reordered reductions.
FP32_REL = 2e-4
# The down projection reads bf16, where a reordered norm flips roundings.
BF16_REL = 2e-3


def _gate():
    config = SimpleNamespace(hidden_size=HIDDEN, loop_gate_rank=RANK, rms_norm_eps=1e-6)
    gate = loop_modeling.Inkling2LoopMessageGate(config).to(DEV)
    gate.down_proj.to(torch.bfloat16)
    generator = torch.Generator(device=DEV).manual_seed(0)
    for projection in (gate.forget_gate_proj, gate.message_gate_proj):
        torch.nn.init.normal_(projection.weight, std=0.05, generator=generator)
    return gate


def _eager(gate, hidden, message):
    """The toolkit forward's CPU path."""
    hidden, message = hidden.float(), message.float()
    gate_input = torch.cat([gate.norm(hidden), gate.norm(message)], dim=-1)
    gate_hidden = gate.down_proj(gate_input.to(gate.down_proj.weight.dtype)).float()
    forget = torch.tanh(inkling2._gate_projection(gate.forget_gate_proj, gate_hidden))
    message_gate = torch.tanh(inkling2._gate_projection(gate.message_gate_proj, gate_hidden))
    return (1 - forget) * hidden + message_gate * message


def _run(fn, gate, hidden, message, probe):
    hidden, message = hidden.clone().requires_grad_(True), message.clone().requires_grad_(True)
    gate.zero_grad(set_to_none=True)
    out = fn(gate, hidden, message)
    (out * probe).sum().backward()
    projections = (gate.down_proj, gate.forget_gate_proj, gate.message_gate_proj)
    return [out.detach(), hidden.grad, message.grad, *(p.weight.grad.float().clone() for p in projections)]


def _inputs():
    generator = torch.Generator(device=DEV).manual_seed(1)
    return [torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator) for _ in range(3)]


def check_matches_eager() -> None:
    gate, (hidden, message, probe) = _gate(), _inputs()
    fused = _run(inkling2._message_gate_forward, gate, hidden, message, probe)
    eager = _run(_eager, gate, hidden, message, probe)
    names = ("output", "d_hidden", "d_message", "d_down_proj", "d_forget_gate_proj", "d_message_gate_proj")
    errors = {
        name: ((a.double() - b.double()).norm() / b.double().norm()).item()
        for name, a, b in zip(names, fused, eager, strict=True)
    }
    log("  " + ", ".join(f"{name} {error:.1e}" for name, error in errors.items()))
    for name, error in errors.items():
        assert error <= (BF16_REL if name == "d_down_proj" else FP32_REL), (name, error)


def check_faster() -> None:
    gate, (hidden, message, probe) = _gate(), _inputs()

    def timed(fn):
        for _ in range(3):
            _run(fn, gate, hidden, message, probe)
        times = []
        for _ in range(7):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _run(fn, gate, hidden, message, probe)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
        return sorted(times)[3]

    fused, eager = timed(inkling2._message_gate_forward), timed(_eager)
    log(f"  {TOKENS:,} tokens fwd+bwd: eager {eager:.2f} ms, fused {fused:.2f} ms")
    assert fused < eager, "the fused gate is slower than eager"


@gpu_test_main(exact_world_size=1, prefix="inkling2_loop_message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "faster", check_faster)
    return {"checks": checks}


if __name__ == "__main__":
    run()
