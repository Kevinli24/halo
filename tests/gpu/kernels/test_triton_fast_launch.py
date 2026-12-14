#!/usr/bin/env python
"""A kernel launched through halo.kernels.fast_launch writes the same bytes as Triton's own path on every
specialization the two can disagree on (an integer equal to 1, one divisible by 16, a pointer off a 16-byte boundary,
a constexpr value, a keyword argument and a default); Triton's kernel cache stays the owner, so a cleared cache
compiles again; and a global that moved since a kernel compiled is refused as Triton refuses it."""

import torch
import triton
import triton.language as tl
from triton.runtime.jit import JITFunction

from halo.kernels.fast_launch import _getitem, launched_kernels, patch_triton_launch
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

_OFFSET = tl.constexpr(2)


@triton.jit
def _scale_add(x_ptr, out_ptr, n, step, scale, BLOCK: tl.constexpr, SHIFT: tl.constexpr = 0):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets * step, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x * scale + SHIFT, mask=mask)


@triton.jit
def _add_offset(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask, other=0.0) + _OFFSET, mask=mask)


def _compiled(kernel) -> int:
    return sum(len(caches[0]) for caches in kernel.device_caches.values())


def _reference(x, n, step, scale, block, shift):
    out = torch.zeros(n, device=x.device, dtype=x.dtype)
    _scale_add.run(x, out, n, step, scale, BLOCK=block, SHIFT=shift, grid=(triton.cdiv(n, block),), warmup=False)
    return out


def check_launches_match_triton() -> None:
    assert JITFunction.__getitem__ is _getitem, "patch_triton_launch did not install the launch path"
    torch.manual_seed(0)
    base = torch.randn(4096 + 8, device="cuda", dtype=torch.float32)
    cases, triton_runs = 0, []
    upstream = JITFunction.run

    def counted(self, *args, **kwargs):
        triton_runs.append(self)
        return upstream(self, *args, **kwargs)

    for repeat in range(3):  # the first pass compiles, the later ones launch kernels the path has seen
        for offset in (0, 1):  # a pointer on and off a 16-byte boundary
            for n, step in ((1, 1), (16, 1), (33, 1), (48, 2), (1000, 1), (1024, 4)):
                for block, shift in ((16, 0), (64, 0), (64, 3)):
                    x = base[offset:]
                    out = torch.zeros(n, device="cuda", dtype=torch.float32)
                    grid = (triton.cdiv(n, block),)
                    JITFunction.run = counted
                    try:
                        if shift:
                            _scale_add[grid](x, out, n, step, 1.5, BLOCK=block, SHIFT=shift)
                        else:
                            _scale_add[grid](x, out, n, step, scale=1.5, BLOCK=block)
                    finally:
                        JITFunction.run = upstream
                    assert torch.equal(out, _reference(x, n, step, 1.5, block, shift)), (
                        f"repeat {repeat} offset {offset} n {n} step {step} block {block} shift {shift}"
                    )
                    cases += 1
    assert launched_kernels(_scale_add) == _compiled(_scale_add), (
        f"the direct path holds {launched_kernels(_scale_add)} kernels, Triton compiled {_compiled(_scale_add)}"
    )
    # Only a kernel the path had not seen goes through Triton's ``run``: every later launch is the direct one.
    assert len(triton_runs) == _compiled(_scale_add), (
        f"{len(triton_runs)} launches took Triton's run for {_compiled(_scale_add)} compiled kernels"
    )
    log(
        f"  {cases} launches bit for bit, {_compiled(_scale_add)} specializations on both paths, "
        f"{cases - len(triton_runs)} launched directly"
    )


def check_a_cleared_cache_compiles_again() -> None:
    x = torch.randn(64, device="cuda")
    out = torch.zeros(64, device="cuda")
    for _ in range(2):
        _scale_add[(1,)](x, out, 64, 1, 1.5, BLOCK=64)
    assert launched_kernels(_scale_add) > 0
    _scale_add.device_caches.clear()
    for _ in range(2):
        _scale_add[(1,)](x, out, 64, 1, 1.5, BLOCK=64)
    assert _compiled(_scale_add) == 1, (
        f"Triton's cache holds {_compiled(_scale_add)} kernels after a clear and a launch"
    )
    assert launched_kernels(_scale_add) == 1, "the direct path kept kernels of a cleared cache"
    log("  a cleared kernel cache: one compile at the next launch, counted by Triton")


def check_a_moved_global_is_refused() -> None:
    global _OFFSET
    x = torch.randn(64, device="cuda")
    out = torch.zeros(64, device="cuda")
    for _ in range(2):
        _add_offset[(1,)](x, out, 64, BLOCK=64)
    assert torch.equal(out, x + 2)
    _OFFSET = tl.constexpr(5)
    try:
        _add_offset[(1,)](x, out, 64, BLOCK=64)
    except RuntimeError as error:
        assert "has changed since we compiled" in str(error), error
    else:
        raise AssertionError("a kernel launched with a global that moved since it compiled")
    finally:
        _OFFSET = tl.constexpr(2)
    _add_offset[(1,)](x, out, 64, BLOCK=64)
    assert torch.equal(out, x + 2)
    log("  a moved global: refused, and launched again once restored")


@gpu_test_main(exact_world_size=1, prefix="triton_fast_launch", partial_state=False)
def run(ctx) -> dict:
    patch_triton_launch()
    checks: dict[str, bool] = {}
    record_check(checks, "launches_match_triton", check_launches_match_triton)
    record_check(checks, "a_cleared_cache_compiles_again", check_a_cleared_cache_compiles_again)
    record_check(checks, "a_moved_global_is_refused", check_a_moved_global_is_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
