"""The module-tree walks a train step repeats. transformers' loop calls ``model.train()``, ``model.parameters()`` (for
the gradient clip) and ``model.zero_grad()`` once a step each, and each one visits every module: three walks of
Inkling-2-Mini's 2,700 modules take 11 ms of a 300 ms step at 1,024 tokens. Inside :func:`kept_module_walk` the model
answers all three from one walk."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch
from torch.nn.modules.module import (
    register_module_module_registration_hook,
    register_module_parameter_registration_hook,
)

# Counts every module and parameter torch registers, on any model: a kept walk is good while the count stands.
_registrations = 0


def _count_registration(*_) -> None:
    global _registrations
    _registrations += 1


register_module_module_registration_hook(_count_registration)
register_module_parameter_registration_hook(_count_registration)


class _KeptWalk:
    """A model's modules and parameters as torch's own walks list them, walked again after any registration. A module
    or parameter taken out of the tree registers nothing and stays listed until the next walk: its mode is still
    read and its gradient still cleared, neither of which the tree sees."""

    def __init__(self, model: torch.nn.Module):
        self._model = model
        self._walked_at = -1

    def _walk(self) -> None:
        if self._walked_at != _registrations:
            self._modules = list(torch.nn.Module.modules(self._model))
            self._parameters = list(torch.nn.Module.parameters(self._model))
            self._walked_at = _registrations

    def train(self, mode: bool = True) -> torch.nn.Module:
        """``Module.train``, which only writes ``training`` on each module, skipped when none would change."""
        self._walk()
        if not isinstance(mode, bool) or any(module.training is not mode for module in self._modules):
            torch.nn.Module.train(self._model, mode)
        return self._model

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]:
        if not recurse:
            return torch.nn.Module.parameters(self._model, recurse=False)
        self._walk()
        return iter(self._parameters)


@contextlib.contextmanager
def kept_module_walk(model: torch.nn.Module):
    """Inside, ``model.train()``, ``model.parameters()`` and so ``model.zero_grad()`` read one kept walk of the
    module tree. They are set on this one object: a wrapper around it walks as before."""
    walk = _KeptWalk(model)
    model.train, model.parameters = walk.train, walk.parameters
    try:
        yield
    finally:
        del model.train, model.parameters
