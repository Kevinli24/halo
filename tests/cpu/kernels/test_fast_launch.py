"""The direct Triton launch installs on the Triton series it follows and is left out on any other."""

import pytest
import triton
from triton.runtime.jit import JITFunction

from halo.kernels import fast_launch


def test_the_direct_launch_installs_on_its_own_triton_series_alone(monkeypatch):
    upstream = lambda self, grid: None  # noqa: E731
    monkeypatch.setattr(JITFunction, "__getitem__", upstream)
    monkeypatch.setattr(triton, "__version__", "3.7.0")
    fast_launch.patch_triton_launch()
    assert JITFunction.__getitem__ is upstream, "the launch path was installed on a Triton it does not follow"
    monkeypatch.setattr(triton, "__version__", fast_launch.TRITON_SERIES + "0")
    fast_launch.patch_triton_launch()
    assert JITFunction.__getitem__ is fast_launch._getitem


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
