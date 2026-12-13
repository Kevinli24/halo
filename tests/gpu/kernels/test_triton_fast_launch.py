"""A kernel launched through halo.kernels.fast_launch writes the same bytes as Triton's own path, on every
specialization the two can disagree on: an integer equal to 1, one divisible by 16, a pointer off a 16-byte boundary,
a constexpr value, a keyword argument and a default.

Run directly: ``python tests/gpu/kernels/test_triton_fast_launch.py``.
"""

import sys

import torch
import triton
import triton.language as tl
from triton.runtime.jit import JITFunction

import halo.kernels  # noqa: F401  installs the launch path
from halo.kernels.fast_launch import _getitem


@triton.jit
def _scale_add(x_ptr, out_ptr, n, step, scale, BLOCK: tl.constexpr, SHIFT: tl.constexpr = 0):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets * step, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x * scale + SHIFT, mask=mask)


def _reference(x, n, step, scale, block, shift):
    out = torch.zeros(n, device=x.device, dtype=x.dtype)
    _scale_add.run(x, out, n, step, scale, BLOCK=block, SHIFT=shift, grid=(triton.cdiv(n, block),), warmup=False)
    return out


def main() -> int:
    assert JITFunction.__getitem__ is _getitem, "halo.kernels did not install the launch path"
    torch.manual_seed(0)
    base = torch.randn(4096 + 8, device="cuda", dtype=torch.float32)
    failures, cases = 0, 0
    for repeat in range(3):  # the first pass compiles, the later ones launch kernels the path has seen
        for offset in (0, 1):  # a pointer on and off a 16-byte boundary
            for n, step in ((1, 1), (16, 1), (33, 1), (48, 2), (1000, 1), (1024, 4)):
                for block, shift in ((16, 0), (64, 0), (64, 3)):
                    x = base[offset:]
                    out = torch.zeros(n, device="cuda", dtype=torch.float32)
                    grid = (triton.cdiv(n, block),)
                    if shift:
                        _scale_add[grid](x, out, n, step, 1.5, BLOCK=block, SHIFT=shift)
                    else:
                        _scale_add[grid](x, out, n, step, scale=1.5, BLOCK=block)
                    want = _reference(x, n, step, 1.5, block, shift)
                    cases += 1
                    if not torch.equal(out, want):
                        failures += 1
                        print(f"repeat {repeat} offset {offset} n {n} step {step} block {block} shift {shift}: FAIL")
    seen = len(_scale_add.__dict__.get("_halo_launched", {}))
    compiled = sum(len(cache[0]) for cache in _scale_add.device_caches.values())
    print(f"fast path holds {seen} kernels, Triton compiled {compiled}")
    if seen != compiled:
        failures += 1
        print("the fast path and Triton disagree on the number of specializations: FAIL")
    print(f"{cases} launches compared bit for bit: {'PASS' if not failures else 'FAIL'}")
    print(f"RESULT {'PASS' if not failures else 'FAIL'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
