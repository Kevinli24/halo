#!/usr/bin/env python
"""Inside ``kept_module_walk`` a model's ``train()``, ``parameters()`` and ``zero_grad()`` do what torch's do, from
one walk of the module tree: no walk on a repeated ``train()``, a new walk after a registration, and torch's own
methods back on the way out."""

from unittest import mock

import pytest
import torch

from halo.trainers.loop.module_walks import kept_module_walk


def _model() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(4, 4), torch.nn.Sequential(torch.nn.Dropout(0.5), torch.nn.Linear(4, 2, bias=False))
    )


def _modes(model: torch.nn.Module) -> list[bool]:
    return [module.training for module in torch.nn.Module.modules(model)]


def _same(kept, stock) -> bool:
    kept, stock = list(kept), list(stock)
    return len(kept) == len(stock) and all(a is b for a, b in zip(kept, stock, strict=True))


def test_a_repeated_train_walks_nothing():
    model = _model()
    with kept_module_walk(model):
        assert model.train() is model
        with mock.patch.object(torch.nn.Module, "named_modules", side_effect=AssertionError("walked")):
            for _ in range(3):
                assert model.train() is model
                list(model.parameters())
                model.zero_grad()
    assert all(_modes(model))


def test_a_container_outside_the_tree_leaves_the_walk_standing():
    """A decoder that slices its ``ModuleList`` builds a new one per slice, which registers the layers on itself."""
    model = torch.nn.Sequential(torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(4)]))
    stock = list(torch.nn.Module.parameters(model))
    with kept_module_walk(model):
        model.train()
        with mock.patch.object(torch.nn.Module, "named_modules", side_effect=AssertionError("walked")):
            for _ in range(3):
                assert len(model[0][1:3]) == 2
                model.train()
                assert _same(model.parameters(), stock)


def test_train_and_eval_reach_every_module():
    model = _model()
    with kept_module_walk(model):
        model.eval()
        assert not any(_modes(model))
        model.train()
        assert all(_modes(model))
        # One module put in eval mode behind the model's back is found by the next train().
        model[1][0].eval()
        model.train()
        assert all(_modes(model))


def test_parameters_and_zero_grad_match_torch():
    model = _model()
    with kept_module_walk(model):
        assert _same(model.parameters(), torch.nn.Module.parameters(model))
        assert _same(model.parameters(recurse=False), torch.nn.Module.parameters(model, recurse=False))
        model(torch.randn(3, 4)).sum().backward()
        assert all(parameter.grad is not None for parameter in model.parameters())
        model.zero_grad()
        assert all(parameter.grad is None for parameter in torch.nn.Module.parameters(model))


def test_a_registration_is_walked_again():
    model = _model()
    with kept_module_walk(model):
        model.train()
        before = len(list(model.parameters()))
        model[1].add_module("late", torch.nn.Linear(2, 2))
        model[1].late.eval()
        model[0].scale = torch.nn.Parameter(torch.ones(1))
        assert _same(model.parameters(), torch.nn.Module.parameters(model))
        assert len(list(model.parameters())) == before + 3
        model.train()
        assert model[1].late.training


def test_torch_methods_return_on_exit():
    model = _model()
    try:
        with kept_module_walk(model):
            assert {"train", "parameters"} <= vars(model).keys()
            raise RuntimeError("loop failed")
    except RuntimeError:
        pass
    assert not {"train", "parameters"} & vars(model).keys()
    assert model.train.__func__ is torch.nn.Module.train


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
