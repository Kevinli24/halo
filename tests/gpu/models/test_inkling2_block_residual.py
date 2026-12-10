#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's forward (the fused kernel on CUDA) matches upstream's
residual, which transformers 5.24 runs as the eager attention, in every gradient the query's included, and peaks no
higher in its forward and backward; and the fused kernel and the matmul path stay within fp32 rounding of each other,
down to a residual over no finished block, whose query takes no gradient."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_residual import block_attention_residual
from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
MINI_HIDDEN = 2304


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward; the gradients
    are the block states', the partial state's and the query's."""
    block_states.grad = partial.grad = module.query.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return (
        outputs.detach(),
        (block_states.grad.float(), partial.grad.clone(), module.query.grad.clone()),
        seconds,
        peak,
    )


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(toolkit[1][2], upstream[1][2], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def _matmul_path(module, block_states, partial):
    """The toolkit forward's matmul path, which CPU runs."""
    hidden = partial.shape[-1]
    stacked = module.norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float())
    queries = module.query.float().view(-1, hidden)
    weights = (stacked @ queries.T * hidden**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked).unbind(-2)


# The two fp32 paths sum in different orders; the block states' gradient lands in bf16.
FUSED_REL = 2e-6
FUSED_BF16_REL = 1e-2


def check_fused_matches_the_matmul_path(num_queries: int, blocks: int, hidden: int = HIDDEN) -> None:
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(10 * num_queries + blocks)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    tokens = 1024
    block_states = torch.randn(
        1, tokens, blocks, hidden, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, tokens, hidden, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, tokens, hidden, device=DEV, generator=generator)
    fused = _scored(_block_attention_residual_forward, module, block_states, partial, probe)
    matmul = _scored(_matmul_path, module, block_states, partial, probe)

    def rel(a, b):
        return ((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)).item()

    errors = [rel(fused[0], matmul[0]), *(rel(a, b) for a, b in zip(fused[1], matmul[1], strict=True))]
    log(
        f"  {num_queries} queries, {blocks} blocks: output, d_blocks, d_partial, d_query {[f'{e:.1e}' for e in errors]}"
    )
    assert errors[0] <= FUSED_REL and errors[2] <= FUSED_REL, errors
    if blocks:
        assert errors[1] <= FUSED_BF16_REL and errors[3] <= FUSED_REL, errors
    else:
        assert torch.equal(fused[1][2], torch.zeros_like(fused[1][2])), "one state's softmax is constant"


def check_one_stack_matches_separate_states(num_queries: int, blocks: int) -> None:
    """The messages' call: the partial state as the last of one stack, read in place. The same launches on the same
    values, so the output and every gradient are the separate call's bit for bit, and the stack's gradient comes back
    whole."""
    generator = torch.Generator(device=DEV).manual_seed(100 + 10 * num_queries + blocks)
    tokens = 1024
    stack = torch.randn(2, tokens, blocks + 1, MINI_HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator)
    query = torch.randn(num_queries, MINI_HIDDEN, device=DEV, generator=generator)
    probe = torch.randn(2, tokens, num_queries, MINI_HIDDEN, device=DEV, generator=generator)

    def scored(*states):
        leaves = [state.clone().requires_grad_() for state in (*states, query)]
        out = block_attention_residual(*leaves[:-1], *((None,) * (3 - len(leaves))), leaves[-1], 1e-6)
        (out * probe).sum().backward()
        return out.detach(), [leaf.grad for leaf in leaves]

    separate, (d_blocks, d_partial, d_query) = scored(stack[..., :-1, :], stack[..., -1, :])
    stacked, (d_stack, d_stack_query) = scored(stack)
    assert torch.equal(stacked, separate)
    assert d_stack.shape == stack.shape and d_stack.dtype == stack.dtype
    assert torch.equal(d_stack[..., :-1, :], d_blocks) and torch.equal(d_stack[..., -1, :], d_partial)
    assert torch.equal(d_stack_query, d_query)


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    for num_queries in (1, 3):
        for blocks in (0, 1, 8):
            record_check(
                checks,
                f"fused_matches_the_matmul_path[{num_queries}q-{blocks}b]",
                lambda: check_fused_matches_the_matmul_path(num_queries, blocks),
            )
    # 128 columns, the tiny models' width: every kernel steps by a width that divides it.
    record_check(
        checks, "fused_matches_the_matmul_path[128-3q-5b]", lambda: check_fused_matches_the_matmul_path(3, 5, 128)
    )
    # Inkling-2-Mini's width loads 256 columns at a time.
    record_check(
        checks,
        "fused_matches_the_matmul_path[mini-1q-8b]",
        lambda: check_fused_matches_the_matmul_path(1, 8, MINI_HIDDEN),
    )
    for blocks in (0, 2):
        record_check(
            checks,
            f"one_stack_matches_separate_states[{blocks}b]",
            lambda: check_one_stack_matches_separate_states(4, blocks),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
