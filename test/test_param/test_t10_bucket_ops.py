"""Params operations the bucketed greeks (T10, spec 0.19.0 C7 / D10 / A6 / A9) read instead of testing classes:
the grid / carry-curve predicates, ``with_inner`` on the clock wrappers, the flat conversions' scheme arguments and
the futures-built carry-invariant object's knot operations."""
from datetime import datetime

import numpy as np
import pytest

from quantark.param import CurveInterpolation, FlatRateCurve
from quantark.param.carry import (
    CarryCurve,
    DividendCurve,
    FlatCarryYield,
    FlatDividendYield,
    TradingClockDividendYield,
)
from quantark.param.carry.carry_curve import is_carry_curve, is_flat_carry_yield
from quantark.param.extrapolation import CarryExtrapolation, VolExtrapolation
from quantark.param.vol import CalendarQuotedVolSurface, FlatVolSurface, TradingClockVolSurface
from quantark.param.vol.vol_surface import GridVolSurface, TermVolSurface, is_grid_vol_surface
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, DateKnotTimeMap, TradingClock
from quantark.util.exceptions import ValidationError

CAL = create_calendar(CalendarType.CHINA_SSE, year_range=(2025, 2029))
VAL, HORIZON = datetime(2026, 1, 16), datetime(2027, 6, 30)
GRID = GridVolSurface(strikes=[90.0, 110.0], maturities=[0.5, 1.0], iv_grid=np.full((2, 2), 0.2))
TIMES = [0.25, 0.5, 1.0]


def test_predicates_answer_by_family_member():
    assert is_grid_vol_surface(GRID)
    assert not is_grid_vol_surface(FlatVolSurface(0.2))
    assert not is_grid_vol_surface(None)
    assert is_carry_curve(CarryCurve([(0.5, 0.01), (1.0, 0.02)]))
    assert not is_carry_curve(DividendCurve(TIMES, [0.01] * 3))
    assert not is_carry_curve(None)
    assert is_flat_carry_yield(FlatCarryYield(0.02))
    assert not is_flat_carry_yield(FlatDividendYield(0.02))
    assert not is_flat_carry_yield(None)


def test_with_inner_keeps_the_wrapper_and_its_map():
    bmap = BusinessTimeMap(TradingClock(CAL, 244), VAL, HORIZON)
    dmap = DateKnotTimeMap(TradingClock(CAL, 244), VAL, HORIZON)
    vol = TradingClockVolSurface(FlatVolSurface(0.2), bmap)
    new = vol.with_inner(FlatVolSurface(0.25))
    assert type(new) is TradingClockVolSurface and new.time_map is bmap and new.inner.volatility == 0.25
    cq = CalendarQuotedVolSurface(FlatVolSurface(0.2), dmap)
    new = cq.with_inner(TermVolSurface([0.5, 1.0], [0.2, 0.21]))
    assert type(new) is CalendarQuotedVolSurface and new.time_map is dmap and new.inner.times == [0.5, 1.0]
    div = TradingClockDividendYield(FlatDividendYield(0.01), dmap)
    new = div.with_inner(DividendCurve(TIMES, [0.02] * 3))
    assert type(new) is TradingClockDividendYield and new.time_map is dmap and list(new.inner.times) == TIMES


def test_flat_dividend_with_knots_scheme_arguments():
    flat = FlatDividendYield(0.013)
    default = flat.with_knots(TIMES)
    assert default.interpolation is CurveInterpolation.LINEAR_ZERO
    assert default.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD
    cum = flat.with_knots(TIMES, CurveInterpolation.LOG_LINEAR_DF, CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert cum.interpolation is CurveInterpolation.LOG_LINEAR_DF
    assert cum.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY
    assert list(cum.yields) == [0.013] * 3
    # the forward-bucket conversion IS this representation (bitwise)
    via_op = flat.forward_bucket_bumped(0.25, 0.5, 0.001, horizon=1.0)
    by_hand = cum.forward_bucket_bumped(0.25, 0.5, 0.001)
    assert list(via_op.times) == list(by_hand.times) and list(via_op.yields) == list(by_hand.yields)


def test_flat_carry_with_knots_scheme_arguments():
    flat = FlatCarryYield(0.02)
    default = flat.with_knots(TIMES)
    assert default.interpolation is CurveInterpolation.LINEAR_ZERO
    cum = flat.with_knots(TIMES, CurveInterpolation.LOG_LINEAR_DF, CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert cum.interpolation is CurveInterpolation.LOG_LINEAR_DF
    assert cum.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY
    assert cum.nodes == [(t, 0.02 * t) for t in TIMES]
    via_op = flat.forward_bucket_bumped(0.25, 0.5, 0.001, horizon=1.0)
    by_hand = cum.forward_bucket_bumped(0.25, 0.5, 0.001)
    assert via_op.nodes == by_hand.nodes
    with pytest.raises(ValidationError):
        flat.with_knots([0.5])


def test_carry_invariant_knot_operations_act_on_the_base():
    r = FlatRateCurve(0.03)
    base = DividendCurve(TIMES, [0.01, 0.012, 0.011], CurveInterpolation.LOG_LINEAR_DF,
                         CarryExtrapolation.FLAT_FORWARD_CARRY)
    held = base.carry_invariant(r, futures_built=True)
    knotted = held.with_knots([0.75])
    assert knotted.futures_built and knotted.base_rate_curve is r
    assert list(knotted.times) == list(base.with_knots([0.75]).times)
    fb = held.forward_bucket_bumped(0.25, 0.5, 0.001)
    assert fb.futures_built and list(fb.yields) == list(base.forward_bucket_bumped(0.25, 0.5, 0.001).yields)
    # D11: the default (linear-in-q) futures q curve refuses, naming the scheme
    linear = DividendCurve(TIMES, [0.01, 0.012, 0.011]).carry_invariant(r, futures_built=True)
    with pytest.raises(ValidationError, match="linear_zero"):
        linear.forward_bucket_bumped(0.25, 0.5, 0.001)


def test_flat_vol_with_knots_flat_forward_long_end():
    tv = FlatVolSurface(0.2).with_knots([0.25, 1.0], extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    assert tv.extrapolation is VolExtrapolation.FLAT_FORWARD_VOL
