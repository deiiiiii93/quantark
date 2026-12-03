"""The two reports' ad hoc shifted-yield / shifted-vol wrappers delegate to the
``parallel_shifted`` primitives.

- ``greek_conventions_report``: its private ``_ShiftedVolSurface`` forwarded every
  unknown attribute to the base, so on a TradingClockVolSurface it advertised the
  exact total-variance protocol of the UNSHIFTED inner; the primitive shifts the
  trading-quoted inner there (the sigma_td bump unit, desk decision 2026-09-07)
  and keeps the shape everywhere else.
- ``autocallable_risk_report._shift_dividend_yield``: kept a ``max(0.0, .)`` zero
  floor on continuous/term yields that b410a30f removed library-wide (signed
  carry), while its own fallback and the report's three direct shifted-yield
  wrapper uses never floored. One bounded, signed path now (0.19.0: ``_shifted_div``,
  the params ``adjusted`` operation under the report's |q| <= 1 policy).
"""
from datetime import datetime

import pytest

from quantark.asset.equity.report.autocallable_risk_report import _shift_dividend_yield, _shifted_div
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import DividendCurve, FlatDividendYield
from quantark.param import CurveInterpolation, ZeroCurve
from quantark.param.extrapolation import RateExtrapolation
from quantark.priceenv import PricingEnvironment
from quantark.priceenv import CurveQuotingBasis
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock
from quantark.util.exceptions import ValidationError

from dcn_fixtures import DCN_A, FLAT, SSE, flat_env, make_dcn, term_env


# --- autocallable risk report -------------------------------------------------------------

def test_risk_report_shift_is_signed_for_a_continuous_yield():
    q = _shift_dividend_yield(FlatDividendYield(0.01), -0.03)
    assert q.dividend_yield(1.0) == pytest.approx(-0.02)          # no zero floor (b410a30f)


def test_risk_report_shift_is_signed_for_a_term_yield():
    base = DividendCurve(times=[0.5, 1.0, 2.0], yields=[0.01, 0.015, 0.02])
    q = _shift_dividend_yield(base, -0.03)
    assert q.dividend_yield(1.0) == pytest.approx(-0.015)
    assert q.dividend_yield(0.5) == pytest.approx(-0.02)


def test_risk_report_zero_shift_returns_the_base_object():
    base = FlatDividendYield(0.01)
    assert _shift_dividend_yield(base, 0.0) is base


def test_report_shifted_yield_is_the_primitive_with_the_carry_bound():
    base = FlatDividendYield(0.01)
    q = _shifted_div(base, 0.02)
    assert q == base.adjusted(0.02)                           # the params operation (0.19.0)
    assert q.dividend_yield(1.0) == pytest.approx(0.03)
    with pytest.raises(ValidationError):                      # |q| <= 1 policy kept (checked when the shift is built)
        _shifted_div(FlatDividendYield(0.99), 0.05)
    with pytest.raises(ValidationError):                      # shift validation kept
        _shifted_div(FlatDividendYield(0.0), -1.5)


# --- greek conventions report ------------------------------------------------------------

def test_cash_greeks_vega_on_a_clock_wrapped_surface_bumps_the_trading_vol():
    """The report's vega on a clock-wrapped surface is per sigma_td point: the
    wrapper survives the shift and the inner moves by the bump."""
    from copy import deepcopy

    from quantark.asset.equity.engine.mc.dcn_mc_engine import DCNMCEngine
    from quantark.asset.equity.riskmeasures.greek_conventions_report import _reprice_vol
    from quantark.param.vol.trading_clock_surface import TradingClockVolSurface

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2023, 2026))
    m = BusinessTimeMap(TradingClock(cal, 244), datetime(2023, 1, 3), datetime(2025, 6, 30))
    env = PricingEnvironment(
        rate_curve=FlatRateCurve(FLAT["r"]), valuation_date=datetime(2023, 1, 3),
        spot_quote=SpotQuote(6000.0), vol_surface=TradingClockVolSurface(FlatVolSurface(0.2), m),
        div_yield=FlatDividendYield(FLAT["q"]),
        day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244, calendar=cal,
        rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR, div_yield_quoting=CurveQuotingBasis.TRADING_YEAR,
    )
    p, e = make_dcn(DCN_A), DCNMCEngine(num_paths=2 ** 10, seed=42)
    up = deepcopy(env)
    up.vol_surface = TradingClockVolSurface(FlatVolSurface(0.21), up.vol_surface.time_map)
    assert _reprice_vol(p, env, e, 0.01) == pytest.approx(e.price(p, up), rel=1e-12)


def test_cash_greeks_rho_and_rhoq_on_term_structures_are_parallel_shifts():
    """Regression guard for the delegation: the report's rate/div reprices equal
    a manual parallel shift of the (term) curve and the (term) yield."""
    from quantark.asset.equity.engine.mc.dcn_mc_engine import DCNMCEngine
    from quantark.asset.equity.riskmeasures.greek_conventions_report import (
        _reprice_div, _reprice_rate,
    )
    from copy import deepcopy

    env = term_env(**FLAT)
    env.rate_curve = ZeroCurve([(0.5, 0.01), (1.0, 0.03), (2.0, 0.05)],
                               CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)
    p, e = make_dcn(DCN_A), DCNMCEngine(num_paths=2 ** 11, seed=42)
    up_r = deepcopy(env); up_r.rate_curve = env.rate_curve.parallel_shifted(1e-4)
    up_q = deepcopy(env); up_q.div_yield = env.div_yield.parallel_shifted(1e-4)
    assert _reprice_rate(p, env, e, 1e-4) == pytest.approx(e.price(p, up_r), rel=1e-12)
    assert _reprice_div(p, env, e, 1e-4) == pytest.approx(e.price(p, up_q), rel=1e-12)


def test_cash_greeks_report_still_builds_on_flat_env():
    from quantark.asset.equity.engine.mc.dcn_mc_engine import DCNMCEngine
    from quantark.asset.equity.riskmeasures.greek_conventions_report import build_cash_greeks_report

    rep = build_cash_greeks_report(make_dcn(DCN_A), flat_env(**FLAT),
                                   DCNMCEngine(num_paths=2 ** 11, seed=42), calendar=SSE)
    assert rep.rhoq_1pct < 0.0 and rep.vega_1pct != 0.0
