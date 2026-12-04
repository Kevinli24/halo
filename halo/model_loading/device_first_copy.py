"""A checkpoint tensor's dtype cast, run on the device it loads to. transformers casts on the host first, where the
toolkit keeps torch on one thread, so a release stored packed (Inkling-2-Mini's experts and their scales, 16 G
one-byte elements cast to bf16) spends most of its load in that cast."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from transformers import core_model_loading

from halo.models.upstream.upstream_guard import verify_upstream_parameters


def _device_first_copy(tensor: torch.Tensor, device=None, dtype=None) -> torch.Tensor:
    """transformers' ``_materialize_copy`` with the move ahead of the cast, so the stored bytes cross to the device
    and the cast runs there. On the host this is the same two steps transformers takes."""
    tensor = tensor[...]  # the read of a safetensors slice
    if device is not None:
        tensor = tensor.to(device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


@contextmanager
def cast_on_target_device() -> Iterator[None]:
    """transformers' loader copying each checkpoint tensor through :func:`_device_first_copy` for the scope."""
    upstream = core_model_loading._materialize_copy
    verify_upstream_parameters(upstream, ("tensor", "device", "dtype"), "device-first checkpoint copy")
    core_model_loading._materialize_copy = _device_first_copy
    try:
        yield
    finally:
        core_model_loading._materialize_copy = upstream
