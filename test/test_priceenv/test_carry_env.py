"""PricingEnvironment holds ONE carry object (params redesign 0.19.0, AC7; D5, D6, D18, A2, A18).

* no ``basis_yield`` / ``basis_yield_quoting`` field; the carry view is derived from the env's own rate curve:
  ``get_basis_yield(T) == div_yield.carry_yield(T, rate_curve)`` (``r(T) - 0`` with no carry object);
* a rate bump holds q for a dividend-input object and the forward for a carry-input object;
* non-family market fields raise ``ValidationError``, on construction and on assignment (D18, ``__setattr__``);
* under a trading-clock dividend wrapper a carry-input object reads the calendar inner of the env's rate wrapper on
  the same map, or refuses (A2);
* a carry curve and a rate curve anchored at different valuation dates never combine (A18).
"""
import copy
import dataclasses
import math
import pickle
from datetime import datetime

import numpy as np
import pytest

from quantark.param import (
    CarryCurve,
    DividendCurve,
    FlatCarryYield,
    FlatDividendYield,
    FlatRateCurve,
    FlatVolSurface,
    SpotQuote,
    TradingClockDividendYield,
    ZeroCurve,
)
from quantark.param.rrf import TradingClockRateCurve
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.svi.svi_surface import SVIVolSurface
from quantark.priceenv import CurveQuotingBasis, PricingEnvironment
from quantark.util.calendar import CalendarType, DayCountConvention, create_calendar
from quantark.util.exceptions import MarketDataError, ValidationError

VAL = datetime(2026, 2, 9)
HORIZON = datetime(2027, 6, 9)
CAL = create_calendar(CalendarType.CHINA_SSE, year_range=(2025, 2029))
TIMES = np.array([0.1, 0.25, 0.5, 0.9, 1.0, 1.7, 2.5, 4.0])


def _rate():
    return ZeroCurve([(0.25, 0.018), (1.0, 0.021), (2.0, 0.024), (3.0, 0.026)])


def _carries():
    return {
        "flat_dividend": FlatDividendYield(0.013),
        "dividend_curve": DividendCurve(times=[0.5, 1.0, 2.0], yields=[0.01, 0.015, 0.02]),
        "flat_carry": FlatCarryYield(0.007),
        "carry_curve": CarryCurve([(0.5, 0.004), (1.0, 0.009), (2.0, 0.02)]),
    }


def _env(div, rate=None, **kw):
    return PricingEnvironment(rate_curve=rate if rate is not None else _rate(), valuation_date=VAL,
                              spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.2), div_yield=div, **kw)


# --- no basis fields ----------------------------------------------------------------------------------------------

def test_env_has_no_basis_fields():
    names = {f.name for f in dataclasses.fields(PricingEnvironment)}
    assert "basis_yield" not in names and "basis_yield_quoting" not in names
    assert "div_yield" in names and "div_yield_quoting" in names


def test_basis_keyword_is_refused():
    with pytest.raises(TypeError):
        PricingEnvironment(rate_curve=_rate(), valuation_date=VAL, basis_yield=FlatCarryYield(0.01))


# --- derived views ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(_carries()))
def test_views_are_the_carry_objects_views_under_the_env_rate(name):
    div = _carries()[name]
    env = _env(div)
    rate = env.rate_curve
    for t in TIMES:
        assert env.get_basis_yield(float(t)) == div.carry_yield(float(t), rate)
        assert env.get_div_yield(float(t)) == div.dividend_yield(float(t), rate)
    np.testing.assert_array_equal(env.get_basis_yield(TIMES), div.carry_yield(TIMES, rate))
    np.testing.assert_array_equal(env.get_div_yield(TIMES), div.dividend_yield(TIMES, rate))


def test_no_carry_object_reads_zero_dividend_and_the_rate_as_carry():
    env = _env(None)
    for t in TIMES:
        assert env.get_div_yield(float(t)) == 0.0
        assert env.get_basis_yield(float(t)) == env.rate_curve.get_rate(float(t)) - 0.0
    np.testing.assert_array_equal(env.get_basis_yield(TIMES), [env.rate_curve.get_rate(float(t)) for t in TIMES])


def test_flat_dividend_scalar_read_is_the_stored_float():
    env = _env(FlatDividendYield(0.0125))
    assert env.get_div_yield(1.3) == 0.0125 and type(env.get_div_yield(1.3)) is float


# --- D6: a rate bump holds the stored input -----------------------------------------------------------------------

@pytest.mark.parametrize("name", ["flat_dividend", "dividend_curve"])
def test_rate_bump_holds_q_for_dividend_input(name):
    div = _carries()[name]
    base = _env(div)
    bumped = dataclasses.replace(base, rate_curve=base.rate_curve.parallel_shifted(0.001))
    for t in TIMES:
        t = float(t)
        assert bumped.get_div_yield(t) == base.get_div_yield(t)
        assert math.isclose(bumped.get_basis_yield(t) - base.get_basis_yield(t), 0.001, rel_tol=0.0, abs_tol=1e-15)


@pytest.mark.parametrize("name", ["flat_carry", "carry_curve"])
def test_rate_bump_holds_the_forward_for_carry_input(name):
    div = _carries()[name]
    base = _env(div)
    bumped = dataclasses.replace(base, rate_curve=base.rate_curve.parallel_shifted(0.001))
    for t in TIMES:
        t = float(t)
        assert bumped.get_basis_yield(t) == base.get_basis_yield(t)  # ln F / S / T unchanged
        assert math.isclose(bumped.get_div_yield(t) - base.get_div_yield(t), 0.001, rel_tol=0.0, abs_tol=1e-14)


# --- D18: family types only, on construction and on assignment ----------------------------------------------------

class _DuckDividend:
    def get_yield(self, t):
        return 0.01


class _DuckRate:
    def get_rate(self, t):
        return 0.02

    def get_discount_factor(self, t):
        return math.exp(-0.02 * t)


class _DuckVol:
    def get_vol(self, k, t, s):
        return 0.2


class _DuckSpot:
    spot = 100.0


DUCKS = {"div_yield": _DuckDividend(), "rate_curve": _DuckRate(), "vol_surface": _DuckVol(),
         "spot_quote": _DuckSpot()}


@pytest.mark.parametrize("field", list(DUCKS))
def test_duck_typed_market_field_is_refused_on_construction(field):
    kw = dict(rate_curve=_rate(), valuation_date=VAL, spot_quote=SpotQuote(100.0),
              vol_surface=FlatVolSurface(0.2), div_yield=FlatDividendYield(0.01))
    kw[field] = DUCKS[field]
    with pytest.raises(ValidationError) as err:
        PricingEnvironment(**kw)
    assert field in str(err.value)


@pytest.mark.parametrize("field", list(DUCKS))
def test_duck_typed_market_field_is_refused_on_assignment(field):
    env = _env(FlatDividendYield(0.01))
    before = getattr(env, field)
    with pytest.raises(ValidationError) as err:
        setattr(env, field, DUCKS[field])
    assert field in str(err.value)
    assert getattr(env, field) is before


def test_optional_market_fields_accept_none_and_rate_none_is_refused():
    env = PricingEnvironment(rate_curve=FlatRateCurve(0.02), valuation_date=VAL)
    env.div_yield = None
    env.vol_surface = None
    env.spot_quote = None
    with pytest.raises(MarketDataError):
        PricingEnvironment(rate_curve=None, valuation_date=VAL)
    with pytest.raises(MarketDataError):
        env.rate_curve = None


def test_accepted_vol_types_include_svi_and_the_sticky_view():
    from dcn_fixtures import synthetic_svi_slices

    svi = SVIVolSurface(synthetic_svi_slices(), forward_provider=lambda t: 5800.0)
    env = _env(FlatDividendYield(0.01))
    env.vol_surface = svi
    env.vol_surface = _StickyMoneynessView(FlatVolSurface(0.2), 100.0, 101.0)
    assert isinstance(env.vol_surface, _StickyMoneynessView)


def test_replace_deepcopy_and_pickle_round_trip():
    env = _env(CarryCurve([(0.5, 0.004), (1.0, 0.009)]))
    twin = dataclasses.replace(env, div_yield=FlatDividendYield(0.02))
    assert twin.get_div_yield(1.0) == 0.02
    for clone in (copy.deepcopy(env), pickle.loads(pickle.dumps(env))):
        assert clone.get_basis_yield(0.75) == env.get_basis_yield(0.75)
        with pytest.raises(ValidationError):
            clone.div_yield = _DuckDividend()


# --- A18: one anchor per run --------------------------------------------------------------------------------------

def test_carry_and_rate_anchored_on_different_dates_never_combine():
    rate = ZeroCurve([(0.5, 0.02), (1.0, 0.021)], valuation_date=VAL)
    carry = CarryCurve([(0.5, 0.004), (1.0, 0.009)], valuation_date=datetime(2026, 2, 10))
    with pytest.raises(ValidationError, match="one clock"):
        _env(carry, rate=rate)
    env = _env(CarryCurve([(0.5, 0.004), (1.0, 0.009)], valuation_date=VAL), rate=rate)
    with pytest.raises(ValidationError, match="one clock"):
        env.div_yield = carry


# --- A2: carry input on the trading clock -------------------------------------------------------------------------

def _business(div, rate=None, **kw):
    base = dict(rate_curve=rate if rate is not None else FlatRateCurve(0.02), valuation_date=VAL,
                spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.2), div_yield=div,
                day_count_convention=DayCountConvention.BUSINESS_DAYS, bus_days_in_year=244, calendar=CAL,
                trading_clock_horizon=HORIZON)
    base.update(kw)
    return PricingEnvironment(**base)


def test_carry_input_under_the_clock_reads_the_calendar_inner_of_the_rate_wrapper():
    carry = CarryCurve([(0.5, 0.004), (1.0, 0.009), (1.5, 0.015)])
    inner_rate = FlatRateCurve(0.02)
    env = _business(carry, rate=inner_rate, rate_curve_quoting=CurveQuotingBasis.CALENDAR_YEAR,
                    div_yield_quoting=CurveQuotingBasis.CALENDAR_YEAR)
    assert isinstance(env.div_yield, TradingClockDividendYield)
    assert isinstance(env.rate_curve, TradingClockRateCurve)
    tm = env.div_yield.time_map
    for u in (0.1, 0.4, 0.8, 1.2):
        c = float(tm.to_calendar(u))
        assert env.get_div_yield(u) == float(carry.dividend_yield(c, inner_rate)) * c / u
        assert env.get_basis_yield(u) == float(carry.carry_yield(c, inner_rate)) * c / u
    assert env.get_div_yield(0.0) == 0.0


def test_carry_input_under_the_clock_next_to_a_native_rate_refuses():
    carry = CarryCurve([(0.5, 0.004), (1.0, 0.009)])
    env = _business(carry, rate=FlatRateCurve(0.02), rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
                    div_yield_quoting=CurveQuotingBasis.CALENDAR_YEAR)
    with pytest.raises(ValidationError, match="TradingClockRateCurve"):
        env.get_div_yield(0.5)


def test_dividend_input_under_the_clock_needs_no_rate_wrapper():
    div = FlatDividendYield(0.013)
    env = _business(div, rate=FlatRateCurve(0.02), rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR,
                    div_yield_quoting=CurveQuotingBasis.CALENDAR_YEAR)
    tm = env.div_yield.time_map
    u = 0.6
    c = float(tm.to_calendar(u))
    assert env.get_div_yield(u) == 0.013 * c / u
