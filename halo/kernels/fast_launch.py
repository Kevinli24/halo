"""Launches an already compiled Triton kernel without most of Triton's per-call front end.

``kernel[grid](*args)`` reads its knobs, runs its hooks, binds and specializes the arguments, renders its options to a
string for the cache key, checks every global the kernel uses and only then launches: tens of microseconds of Python a
call. A looped decoder at a short sequence launches close to two thousand kernels a step, and at that size the GPU
waits on the CPU, so the front end is step time. :func:`install` keeps Triton's own binder and specialization, so a
call maps to the same compiled kernel as before, and launches a kernel it has already seen directly. A call with a
callable grid, a pre-run hook, a pipeline inspection hook or a key it cannot hash takes Triton's path unchanged. A
global a kernel was compiled against is not checked again once that kernel has launched."""

from triton import knobs
from triton.runtime import driver
from triton.runtime.jit import JITFunction

# The binder's place in ``JITFunction.device_caches[device]``: kernel cache, key cache, target, backend, binder.
BINDER = 4


def _launch(function: JITFunction, grid, args: tuple, kwargs: dict):
    if callable(grid) or function.pre_run_hooks or knobs.runtime.add_stages_inspection_hook is not None:
        return function.run(*args, grid=grid, warmup=False, **kwargs)
    device = driver.active.get_current_device()
    # The two options Triton's ``run`` adds before it binds, so the options, and with them the key, are its own.
    debug = kwargs.get("debug", function.debug) or knobs.runtime.debug
    mode = knobs.compilation.instrumentation_mode
    bound, specialization, options = function.device_caches[device][BINDER](
        *args, **{**kwargs, "debug": debug, "instrumentation_mode": mode}
    )
    compiled = function.__dict__.setdefault("_halo_launched", {})
    try:
        key = (device, tuple(specialization), tuple(options.items()))
        kernel = compiled.get(key)
    except TypeError:  # an unhashable constexpr or option
        return function.run(*args, grid=grid, warmup=False, **kwargs)
    if kernel is None:
        kernel = function.run(*args, grid=grid, warmup=False, **kwargs)
        if kernel is not None:
            compiled[key] = kernel
        return kernel
    stream = driver.active.get_current_stream(device)
    size = len(grid)
    values = bound.values()
    kernel.run(
        grid[0],
        grid[1] if size > 1 else 1,
        grid[2] if size > 2 else 1,
        stream,
        kernel.function,
        kernel.packed_metadata,
        kernel.launch_metadata(grid, stream, *values),
        knobs.runtime.launch_enter_hook,
        knobs.runtime.launch_exit_hook,
        *values,
    )
    return kernel


def _getitem(self: JITFunction, grid):
    def launch(*args, **kwargs):
        return _launch(self, grid, args, kwargs)

    return launch


def install() -> None:
    """Idempotent: ``kernel[grid]`` of every Triton kernel in this process launches through :func:`_launch`."""
    JITFunction.__getitem__ = _getitem
