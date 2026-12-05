"""The risk reports build every scenario market from ``quantark.param`` types (spec D11; 0.19.0 params form).

No invented market type: a scaled vol is the surface's own params class (``scaled`` natively on flat / term vols,
the ``iv_scale`` field via ``adjusted(scale=...)`` on every other surface); a parallel q shift is the carry object's
own ``adjusted`` (its ``q_shift`` field), with the report's |q| <= 1 policy checked when the scenario is built.
Numbers are bitwise the plain arithmetic (vol * s, q + shift) where the class stores them so.
"""
import math
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.base_engine import BaseEngine
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.asset.equity.report import autocallable_risk_report as report
from quantark.asset.equity.report import snowball_risk_comparison_report as comparison
from quantark.param import DividendCurve, FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote, TermVolSurface
from quantark.param.vol.vol_surface import GridVolSurface
from quantark.priceenv import PricingEnvironment
from quantark.util.exceptions import ValidationError

TERM = TermVolSurface(times=[0.25, 0.5, 1.0, 2.0], vols=[0.18, 0.2, 0.21, 0.22])
GRID = GridVolSurface(strikes=[80.0, 100.0, 120.0], maturities=[0.5, 1.0],
                      iv_grid=np.array([[0.25, 0.2, 0.22], [0.24, 0.21, 0.2]]))
TENORS = [0.01, 0.25, 0.3, 0.5, 0.77, 1.0, 1.5, 2.0, 3.0]
STRIKES = [70.0, 90.0, 100.0, 113.0, 130.0]
RATE = FlatRateCurve(0.02)


def _is_params_type(obj) -> bool:
    return type(obj).__module__.startswith("quantark.param.")


# --------------------------------------------------------------------------- scaled vol


def test_a_scaled_flat_vol_is_a_flat_vol_bitwise():
    scaled = report._scale_vol_surface(FlatVolSurface(0.2), 1.1)
    assert type(scaled) is FlatVolSurface
    assert scaled.volatility == 0.2 * 1.1 and scaled.iv_scale == 1.0 and scaled.iv_shift == 0.0


def test_a_scaled_term_structure_is_a_term_structure_with_scaled_pillars():
    """Total-variance interpolation is linear and the endpoints are flat in vol, so scaling every pillar by s scales
    every interpolated vol by s exactly (to round-off)."""
    scaled = report._scale_vol_surface(TERM, 1.3)
    assert type(scaled) is TermVolSurface
    assert scaled.times == TERM.times and scaled.vols == [v * 1.3 for v in TERM.vols]
    for t in TENORS:
        assert scaled.get_vol(100.0, t, 100.0) == pytest.approx(1.3 * TERM.get_vol(100.0, t, 100.0), rel=4e-16)


def test_a_scaled_grid_is_the_same_grid_with_the_iv_scale_field():
    scaled = report._scale_vol_surface(GRID, 0.9)
    assert type(scaled) is GridVolSurface and scaled.iv_scale == 0.9 and scaled.iv_shift == 0.0
    np.testing.assert_array_equal(scaled.iv_grid, GRID.iv_grid)
    for t in TENORS:
        for k in STRIKES:
            assert scaled.get_vol(k, t, 100.0) == 0.9 * GRID.get_vol(k, t, 100.0)


def test_a_scaled_shifted_term_vol_composes_onto_its_adjustment_fields():
    base = TERM.adjusted(shift=0.01)
    scaled = report._scale_vol_surface(base, 1.2)
    assert type(scaled) is TermVolSurface and scaled.vols == TERM.vols
    assert scaled.iv_scale == 1.2 and scaled.iv_shift == 0.01 * 1.2
    for t in TENORS:
        assert scaled.get_vol(100.0, t, 100.0) == pytest.approx(1.2 * base.get_vol(100.0, t, 100.0), rel=4e-16)


class _Recorder(BaseEngine):
    """Prices nothing; records the vol / dividend objects every scenario hands the engine."""

    def __init__(self):
        super().__init__()
        self.envs = []

    def price(self, product, pricing_env):
        self.envs.append(pricing_env)
        return float(pricing_env.spot) * 0.01


def _product():
    return create_standard_snowball(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.15,
                                    ki_barrier=75.0, num_observations=4, include_principal=False)


def _env(vol=None, div=None):
    return PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=vol or FlatVolSurface(0.2),
                              rate_curve=RATE, div_yield=div or FlatDividendYield(0.01),
                              valuation_date=datetime(2024, 1, 1))


@pytest.mark.parametrize("vol, kind", [(FlatVolSurface(0.2), FlatVolSurface), (TERM, TermVolSurface)])
def test_every_vol_scenario_of_the_report_is_a_params_type(vol, kind):
    engine, env = _Recorder(), _env(vol)
    grid = np.array([0.18, 0.2, 0.22])
    report._compute_pv_surface_sv(product=_product(), pricing_env=env, engine=engine, spot_grid=np.array([99.0, 101.0]),
                                  vol_grid=grid, q=0.01, base_vol=0.2, base_div_yield=env.div_yield, base_q=0.01)
    report._compute_scenario_ladder(_product(), env, engine, [-0.05, 0.0], [-0.1, 0.0, 0.1])
    report._compute_barrier_zoom_surfaces(product=_product(), pricing_env=env, engine=engine, barrier_level=103.0,
                                          vol_grid=grid, base_vol=0.2, base_div_yield=env.div_yield, spot_nodes=3)
    assert engine.envs and {type(e.vol_surface) for e in engine.envs} == {kind}
    assert {type(e.div_yield) for e in engine.envs} == {FlatDividendYield}
    assert all(_is_params_type(e.vol_surface) and _is_params_type(e.div_yield) for e in engine.envs)


def test_the_comparison_reports_vol_stress_is_a_params_type():
    engine, env = _Recorder(), _env(TERM)
    comparison._compute_stress_curve(base_product=_product(), pricing_env=env, engine=engine, shocks=(-0.05, 0.05),
                                     kind="vol")
    assert {type(e.vol_surface) for e in engine.envs} == {TermVolSurface}


# --------------------------------------------------------------------------- parallel q shift


@pytest.mark.parametrize("base", [FlatDividendYield(0.01), FlatDividendYield(0.0),
                                  DividendCurve(times=[0.5, 1.0], yields=[0.01, 0.03])])
def test_a_parallel_q_shift_is_the_carry_objects_own_q_shift(base):
    shifted = report._shifted_div(base, -0.03)
    assert type(shifted) is type(base) and shifted.q_shift == -0.03
    for t in TENORS:
        # bitwise: the same addition
        assert shifted.dividend_yield(t, RATE) == base.dividend_yield(t, RATE) - 0.03


def test_a_zero_shift_of_the_spot_q_grid_is_still_a_params_type():
    shifted = report._shifted_div(FlatDividendYield(0.01), 0.0)
    assert type(shifted) is FlatDividendYield and shifted.dividend_yield(1.0, RATE) == 0.01


@pytest.mark.parametrize("base, shift", [
    (FlatDividendYield(0.99), 0.05),
    (FlatDividendYield(0.0), -1.5),
    (FlatDividendYield(0.0), math.nan),
    (DividendCurve(times=[0.5, 1.0], yields=[0.01, 0.97]), 0.05),
    (FlatDividendYield(0.6).adjusted(0.3), 0.2),
])
def test_the_carry_policy_is_checked_when_the_scenario_is_built(base, shift):
    with pytest.raises(ValidationError, match="1.0"):
        report._shifted_div(base, shift)


def test_a_clock_wrapped_yield_shifts_its_calendar_quoted_inner():
    from quantark.param.carry.trading_clock import TradingClockDividendYield

    inner = FlatDividendYield(0.02)
    time_map = _business_time_map()
    base = TradingClockDividendYield(inner, time_map)
    shifted = report._shifted_div(base, 0.01)
    assert type(shifted) is TradingClockDividendYield and shifted.time_map is time_map
    assert type(shifted.inner) is FlatDividendYield and shifted.inner.q_shift == 0.01
    assert shifted.inner.div_yield == inner.div_yield


def _business_time_map():
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

    clock = TradingClock(create_calendar(CalendarType.CHINA, year_range=(2023, 2026)), 244)
    return BusinessTimeMap(clock, datetime(2024, 1, 2), datetime(2026, 1, 2))
