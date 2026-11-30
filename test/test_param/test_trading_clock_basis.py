"""The carry (basis) view on the trading axis: cumulative-preserving (0.15.0 spec D11, AC9).

0.19.0 (C4 / A2): the trading-clock basis wrapper is removed; the basis is the carry view of the one trading-clock
carry wrapper, ``TradingClockDividendYield(inner).carry_yield(u, r) = inner.carry_yield(c, r_cal) * c / u`` with
``r_cal`` the calendar curve inside the environment's rate wrapper on the same map -- the removed wrapper's formula.
"""
from datetime import datetime

import pytest

from quantark.param import FlatRateCurve
from quantark.param.carry import CarryCurve, FlatCarryYield, FlatDividendYield, TradingClockDividendYield
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock
from quantark.util.exceptions import ValidationError

ANCHOR = datetime(2026, 2, 9)


def _map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return BusinessTimeMap(TradingClock(cal, 244), ANCHOR, datetime(2027, 6, 9))


def _rate(m):
    return TradingClockRateCurve(FlatRateCurve(0.03), m)


@pytest.mark.parametrize("inner", [
    FlatCarryYield(0.013),
    CarryCurve.from_yields(times=[0.25, 1.0], yields=[0.01, 0.02]),
])
def test_definition_is_bitwise(inner):
    m = _map()
    b = TradingClockDividendYield(inner, m)
    rate = _rate(m)
    for u in (1 / 244.0, 5 / 244.0, 30 / 244.0, 130 / 244.0, 0.9):
        c = float(m.to_calendar(u))
        assert b.carry_yield(u, rate) == inner.carry_yield(c, rate.inner) * c / u


def test_cumulative_identity_within_ulps():
    m = _map()
    b = TradingClockDividendYield(FlatCarryYield(0.013), m)
    for u in (5 / 244.0, 30 / 244.0, 130 / 244.0):
        c = float(m.to_calendar(u))
        assert b.carry_yield(u, _rate(m)) * u == pytest.approx(0.013 * c, rel=1e-14)


def test_zero_time_is_zero():
    m = _map()
    assert TradingClockDividendYield(FlatCarryYield(0.013), m).carry_yield(0.0, _rate(m)) == 0.0


def test_exposes_clock_and_rewraps():
    m = _map()
    inner = FlatCarryYield(0.013)
    b = TradingClockDividendYield(inner, m)
    assert b.inner is inner and b.time_map is m and b.clock is m.clock
    m2 = m.re_anchored(datetime(2026, 3, 2))
    b2 = b.with_time_map(m2)
    assert isinstance(b2, TradingClockDividendYield) and b2.inner is inner and b2.time_map is m2
    assert b.to_inner_time(30 / 244.0) == float(m.to_calendar(30 / 244.0))


def test_rejects_non_carry_inner():
    with pytest.raises(ValidationError):
        TradingClockDividendYield(0.01, _map())


def test_carry_view_needs_the_rate_wrapper_on_the_same_map():
    m = _map()
    b = TradingClockDividendYield(FlatCarryYield(0.013), m)
    with pytest.raises(ValidationError):
        b.carry_yield(0.5, FlatRateCurve(0.03))            # an unwrapped rate next to a wrapped carry (A2)


def test_is_identically_zero_flags():
    # 0.19.0: the flag is about the DIVIDEND view; a zero carry yield's dividend view is the rate
    assert FlatDividendYield(0.0).is_identically_zero()
    assert not FlatCarryYield(0.0).is_identically_zero()
    assert not FlatDividendYield(0.001).is_identically_zero()
    assert not TradingClockDividendYield(FlatDividendYield(0.0), _map()).is_identically_zero()
