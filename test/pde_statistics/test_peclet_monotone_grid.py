"""The PDE 1D grid and a convection-dominated market (low volatility, high carry).

The built-in operator differences the drift centrally: on a mesh cell ``h`` its off-diagonals stay non-negative (the
step's generator is an M-matrix) only while ``|mu| h <= sigma^2``, ``mu = r - q - sigma^2 / 2``. Beyond that bound
the march's discrete transition carries negative mass: the price oscillates around the knock-in front, and the
forward adjoint pass reads it back as negative first knock-in mass.

- the knock-in statistics refuse such a march through the forward pass's own guard (``knock_in`` fields named
  unavailable, the price and the outcome rows still served), never by a raw validation error of the table;
- an outcome row the march reads negative beyond the contract's slack raises a ``NumericalError`` naming the grid;
- the accuracy profiles size the mesh to the bound (an explicit ``GridConfig(points=...)`` is kept as given).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import GridConfig, SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.util.exceptions import NumericalError
from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball

warnings.filterwarnings("ignore")

#: sigma 2 %, q -26 %, r 2 %: mu = 0.2798, the bound needs h <= 1.43e-3 (the 400-point profile mesh has ~3e-3)
REVERSE = dict(times=(1.0, 2.0), continuous=True, ki=140.0, reverse=True, ko=97.0)


def _reverse_market():
    return environment(vol=0.02, q=-0.26, r=0.02)


def test_knock_in_statistics_refuse_a_non_monotone_march():
    """Each knock-in row is inside the slack (-3.9e-7) but their running sum is not (survival -3.6e-6): the forward
    pass refuses the knock-in stream; the price and the outcome rows are served."""
    solver = SnowballPDESolver(params=PDEParams(grid=GridConfig(points=400)))
    p, e = snowball(**REVERSE), _reverse_market()
    stats = solver.calculate_event_stats(p, e)
    assert stats.pv == solver.price(p, e)
    assert stats.knock_in.probability is None and stats.ki_table is None
    for key in ("knock_in.probability", "knock_in.expected_time", "ki_table"):
        assert "not monotone" in stats.unavailable[key]


def test_a_negative_outcome_row_raises_a_numerical_error():
    """The 200-point mesh reads the never-knocked-in maturity unit at -7e-6: an outcome row is a required field, so
    the statistics raise, typed and naming the grid (never clipped)."""
    solver = SnowballPDESolver(params=PDEParams(grid=GridConfig(points=200)))
    with pytest.raises(NumericalError, match="not monotone"):
        solver.calculate_event_stats(snowball(**REVERSE), _reverse_market())


def test_a_negative_knock_out_row_raises_a_numerical_error():
    """The knock-out table's rows are outcomes too: a unit read negative beyond the slack is refused, typed."""
    from types import SimpleNamespace

    from quantark.asset.equity.engine.pde.core.statistics.event_statistics import observation_table

    env = environment(vol=0.2, q=0.0, r=0.0)
    records = [SimpleNamespace(observation_time=t, settlement_time=None, payoff=1.0, barrier=100.0,
                               observation_date=None, settlement_date=None) for t in (0.5, 1.0)]
    observation_table(env, records, np.array([0.25, -5e-7]))      # inside the slack
    with pytest.raises(NumericalError, match="not monotone"):
        observation_table(env, records, np.array([0.25, -4.4e-6]))
