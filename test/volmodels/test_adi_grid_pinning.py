"""Pinning a grid node onto a target must not depend on the last digit of the arithmetic.

With ``v0 == theta`` the path-focused variance grid is symmetric about them, so the state can sit exactly halfway
between two nodes. Which node moved onto it used to be decided by rounding: macOS moved the lower one, Linux the upper
one, and the Heston Snowball pinned in ``test_n1_consumers.py`` differed by 8.6e-7 relative between them.
"""
import numpy as np
import pytest

from quantark.volmodels import adi_core
from quantark.volmodels.adi_core import _path_focused_variance_grid, _pin_grid_targets

STATE = 0.22 ** 2


def _nearest_interior(grid, target):
    """The previous rule, for a target with one clearly nearest node."""
    out = np.array(grid, dtype=float)
    order = [i for i in np.argsort(np.abs(out - target)) if 0 < i < out.size - 1]
    out[order[0]] = target
    return out


@pytest.mark.parametrize("offset", [-4, -1, 0, 1, 4])
def test_a_tie_takes_the_lower_node_whatever_the_rounding(offset):
    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    target = 1.5 + offset * np.spacing(1.5)
    assert _pin_grid_targets(grid, [target]).tolist() == [0.0, target, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("target", [0.2, 1.0, 1.3, 1.49, 1.51, 1.8, 2.0, 3.7])
def test_a_nearest_node_still_moves(target):
    grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(_pin_grid_targets(grid, [target]), _nearest_interior(grid, target))


def test_two_targets_in_one_gap_take_both_nodes():
    assert _pin_grid_targets(np.array([0.0, 1.0, 2.0, 3.0]), [1.4, 1.5]).tolist() == [0.0, 1.4, 1.5, 3.0]


def test_the_variance_grid_is_the_same_under_one_ulp_noise(monkeypatch):
    """The grid of the pinned Heston Snowball; noise in ``linspace`` stands for another platform's rounding."""
    arguments = dict(v_max=0.5, theta=STATE, v0=STATE, kappa=1.0, sigma=0.01, maturity=1.0, points=12)
    reference = _path_focused_variance_grid(**arguments)
    assert STATE in reference
    rng = np.random.default_rng(0)

    class Noisy:
        def __getattr__(self, name):
            return getattr(np, name)

        def linspace(self, *args, **kwargs):
            nodes = np.linspace(*args, **kwargs)
            return nodes + rng.integers(-1, 2, size=nodes.shape) * np.spacing(nodes) * (nodes > 0.0)

    monkeypatch.setattr(adi_core, "np", Noisy())
    for _ in range(50):
        np.testing.assert_allclose(_path_focused_variance_grid(**arguments), reference, rtol=1e-14, atol=0.0)
