"""American put lower far-field row: the exercise envelope, not the S -> 0 limit K.

The 1D mesh's lower edge sits near spot * exp(-num_std * sigma * sqrt(T)) (about 0.78 x spot on a one-month
note), far from S = 0. A row of K there sat about S_min above the exercise value and leaked into the solution up
to ~0.95 x spot (2.7e-3 to 5.0e-3 at spot on one-month puts). The row is now the best deterministic exercise
from the remaining eligible nodes (spec 2026-10-01 pde-1d numerical policy, section 5.10).
"""
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import AmericanPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType

SPOT, VOL = 100.0, 0.22
VALUATION = datetime(2026, 1, 5)


def _env(r, q):
    return PricingEnvironment(spot_quote=SpotQuote(spot=SPOT, asset_name="X"), vol_surface=FlatVolSurface(VOL),
                              rate_curve=FlatRateCurve(rate=r), div_yield=FlatDividendYield(q),
                              valuation_date=VALUATION)


def _option(kind, strike, maturity):
    return AmericanOption(strike=strike, maturity=maturity, option_type=kind)


def _crr(kind, strike, maturity, r, q, steps):
    """Independent Cox-Ross-Rubinstein American price (no quantark code)."""
    dt = maturity / steps
    u = np.exp(VOL * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    s = SPOT * u ** np.arange(steps, -steps - 1, -2, dtype=float)
    sign = 1.0 if kind is OptionType.CALL else -1.0
    v = np.maximum(sign * (s - strike), 0.0)
    for _ in range(steps):
        s = s[:-1] * d
        v = np.maximum(disc * (p * v[:-1] + (1.0 - p) * v[1:]), sign * (s - strike))
    return float(v[0])


def _reference(kind, strike, maturity, r, q):
    return 0.5 * (_crr(kind, strike, maturity, r, q, 6000) + _crr(kind, strike, maturity, r, q, 6001))


@pytest.mark.parametrize("maturity", [1.0, 1 / 12])
def test_atm_put_matches_extrapolated_crr(maturity):
    """Average adjacent even/odd trees, then remove the leading error in inverse step count."""
    cell = (OptionType.PUT, 100.0, maturity, 0.03, 0.0)
    coarse = 0.5 * (_crr(*cell, 3000) + _crr(*cell, 3001))
    reference = 2.0 * _reference(*cell) - coarse
    value = AmericanPDESolver().price(_option(*cell[:3]), _env(*cell[3:]))
    assert abs(value - reference) < 2e-5


# the cells where the S -> 0 row was 2.7e-3 .. 5.0e-3 off at spot (measured 2026-12-11)
@pytest.mark.parametrize("r, q, strike, maturity", [
    (0.03, 0.00, 100.0, 1 / 12), (0.03, 0.02, 100.0, 1 / 12), (-0.01, 0.00, 100.0, 1 / 12),
    (-0.01, 0.00, 115.0, 1 / 12), (-0.01, 0.00, 100.0, 1.0), (-0.01, 0.00, 115.0, 1.0),
])
def test_put_at_spot_matches_an_independent_tree(r, q, strike, maturity):
    pde = AmericanPDESolver(PDEParams()).price(_option(OptionType.PUT, strike, maturity), _env(r, q))
    assert pde == pytest.approx(_reference(OptionType.PUT, strike, maturity, r, q), abs=5e-4)


def test_put_lower_edge_carries_the_exercise_value(monkeypatch):
    """At t = 0 the deep in-the-money edge of a one-month K=115 put is exercise value K - S, not ~K."""
    seen = {}
    original = AmericanPDESolver._apply_step_modifications

    def spy(self, grid, x_vec, s_vec, t_idx, tau, product, env):
        original(self, grid, x_vec, s_vec, t_idx, tau, product, env)
        if t_idx == 0:
            seen["s"], seen["v"] = np.array(s_vec), np.array(grid[:, 0])

    monkeypatch.setattr(AmericanPDESolver, "_apply_step_modifications", spy)
    AmericanPDESolver(PDEParams()).price(_option(OptionType.PUT, 115.0, 1 / 12), _env(0.03, 0.0))
    s, v = seen["s"], seen["v"]
    deep = s < 0.9 * SPOT
    assert deep.sum() >= 5
    np.testing.assert_allclose(v[deep], 115.0 - s[deep], rtol=0.0, atol=1e-6)
