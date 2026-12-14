"""The direct launch of an already compiled Triton kernel: ``kernel[grid](*args)`` without rendering the options to a
string for Triton's cache key at every call, which is step time where a looped decoder launches some two thousand
kernels a step. Triton's own binder and specialization pick the kernel, so a call maps to the same compiled kernel as
before, and Triton's kernel cache stays the owner of every kernel launched."""

import logging

import triton
from triton import knobs
from triton.runtime import driver
from triton.runtime.jit import JITFunction

logger = logging.getLogger(__name__)
# The launch below follows ``JITFunction.run`` of this Triton series: its cache layout, its binder and its kernel key.
TRITON_SERIES = "3.6."
# Places in ``JITFunction.device_caches[device]``: kernel cache, key cache, target, backend, binder.
KERNEL_CACHE, BINDER = 0, 4
# On a JITFunction: per device, Triton's kernel cache the launched kernels came from, and those kernels by key.
_LAUNCHED = "_halo_launched"
_MISSING = object()


def launched_kernels(function: JITFunction) -> int:
    """How many compiled kernels of ``function`` the direct path holds, over all devices."""
    return sum(len(table) for _, table in function.__dict__.get(_LAUNCHED, {}).values())


def _launch(function: JITFunction, grid, args: tuple, kwargs: dict):
    """One launch. A callable grid, a pre-run hook, a pipeline inspection hook, a key that cannot be hashed and a
    kernel not launched before take Triton's path unchanged; so does a kernel one of whose globals moved since it
    compiled, which Triton refuses."""
    if callable(grid) or function.pre_run_hooks or knobs.runtime.add_stages_inspection_hook is not None:
        return function.run(*args, grid=grid, warmup=False, **kwargs)
    device = driver.active.get_current_device()
    caches = function.device_caches[device]
    # The two options Triton's ``run`` adds before it binds, so the options, and with them the key, are its own.
    debug = kwargs.get("debug", function.debug) or knobs.runtime.debug
    mode = knobs.compilation.instrumentation_mode
    bound, specialization, options = caches[BINDER](*args, **{**kwargs, "debug": debug, "instrumentation_mode": mode})
    launched = function.__dict__.setdefault(_LAUNCHED, {})
    owner, table = launched.get(device, (None, None))
    if owner is not caches[KERNEL_CACHE]:  # cleared or rebuilt: Triton compiles again, and so its count stays true
        table = {}
        launched[device] = (caches[KERNEL_CACHE], table)
    try:
        key = (tuple(specialization), tuple(options.items()))
        kernel = table.get(key)
    except TypeError:  # an unhashable constexpr or option
        return function.run(*args, grid=grid, warmup=False, **kwargs)
    moved = any(scope.get(name, _MISSING) != value for (name, _), (value, scope) in function.used_global_vals.items())
    if kernel is None or moved:
        kernel = function.run(*args, grid=grid, warmup=False, **kwargs)
        if kernel is not None:
            table[key] = kernel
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


def patch_triton_launch() -> None:
    """Idempotent: ``kernel[grid]`` of every Triton ``JITFunction`` in this process launches through :func:`_launch`. On
    another Triton series the launch stays Triton's own, with a warning."""
    if not triton.__version__.startswith(TRITON_SERIES):
        logger.warning(
            f"Direct Triton launch: left out, as it follows Triton {TRITON_SERIES}x and this is {triton.__version__}."
        )
        return
    JITFunction.__getitem__ = _getitem
