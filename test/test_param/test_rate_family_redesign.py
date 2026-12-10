"""Rate family redesign (0.19.0 T1): spec AC3 / AC4 / AC5 for rates.

* AC3 (D17 / A4 / A12): ``ZeroCurve(..., FLAT_ZERO_RATE)`` with LINEAR_ZERO / LOG_LINEAR_DF / CUBIC_ZERO
  reproduces the 0.18 ``LinearRateCurve`` / ``LogLinearRateCurve`` / ``CubicSplineRateCurve`` BITWISE, incl. a T = 0
  pillar; every other configuration still rejects T <= 0.
* AC4 (A1 / A10 / A11 / A13): ``zero_shift`` / ``adjusted`` reproduce the 0.18 ``ParallelShiftRateCurve``;
  ``parallel_shifted`` keeps today's per-class result; ``pillar_bumped`` == ``key_rate_bumped_zero_curve``;
  ``with_knots`` (the spec's ``with_pillars(tenors)``), node ops; ``rolled`` == the 0.18 intraday ``ShiftedRateCurve``.
* AC5 (A3): ``knots()`` and ``log_discount_law()`` pinned per class, equal to today's exactness sets.

Bitwise checks use exact equality (``==`` / ``np.array_equal``).
"""
from __future__ import annotations

import dataclasses
import math
from datetime import datetime

import numpy as np
import pytest

from quantark.param import CurveInterpolation, ZeroCurve
from quantark.param.capabilities import CumulativeLaw
from test_param._legacy_rate_vol import AnchoredParallelShiftRateCurve
from quantark.param.extrapolation import RateExtrapolation
from quantark.param.node_roles import NodeRole
from quantark.param.rrf.key_rate import key_rate_bumped_zero_curve
from quantark.param.rrf.rate_curve import FlatRateCurve, RateCurve
from test_param._legacy_rate_vol import CubicSplineRateCurve, LinearRateCurve, LogLinearRateCurve, ParallelShiftRateCurve
from quantark.param.rrf.rolled_curve import RolledRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.util.exceptions import ValidationError

LIN, LOGLIN, CUB = CurveInterpolation.LINEAR_ZERO, CurveInterpolation.LOG_LINEAR_DF, CurveInterpolation.CUBIC_ZERO
LOGCUB, MC = CurveInterpolation.LOG_CUBIC_DF, CurveInterpolation.MONOTONE_CONVEX
FZR, FFR = RateExtrapolation.FLAT_ZERO_RATE, RateExtrapolation.FLAT_FORWARD_RATE

LEGACY = [(LinearRateCurve, LIN), (LogLinearRateCurve, LOGLIN), (CubicSplineRateCurve, CUB)]
LEGACY_CONFIGS = {(LIN, FZR), (LOGLIN, FZR), (CUB, FZR)}
ALL_CONFIGS = [(s, e) for s in CurveInterpolation for e in RateExtrapolation]
OTHER_CONFIGS = [c for c in ALL_CONFIGS if c not in LEGACY_CONFIGS]

PILLARS = [(0.25, 0.030), (0.5, 0.031), (1.0, 0.033), (2.0, 0.0345), (5.0, 0.036), (10.0, 0.035)]
PILLARS_T0 = [(0.0, 0.028)] + PILLARS
PILLAR_SETS = {
    "plain": PILLARS,
    "t0": PILLARS_T0,
    "single": [(1.5, 0.027)],
    "single_t0": [(0.0, 0.021)],
    "two_t0": [(0.0, 0.021), (3.0, 0.04)],
    "unsorted_ints": [(5, 0.036), (1, 0.033), (2, 0.0345)],
}


def _grid(pillars):
    ts = sorted({float(t) for t, _ in pillars})
    pts = {0.0, 1e-12, 1e-9, 1.0 / (365.0 * 86400.0), 0.01, 0.1, 0.3, 0.75, 1.234, 3.3, 7.7, 9.999999, 10.0,
           10.000001, 12.0, 30.0, 100.0}
    pts.update(ts)
    pts.update(t * (1 + 1e-15) for t in ts)
    pts.update(0.5 * (a + b) for a, b in zip(ts[:-1], ts[1:]))
    pts.update(t + 1.0 for t in ts)
    if ts[0] > 0:
        pts.add(0.5 * ts[0])
    return sorted(pts)


# =========================================================================== AC3: legacy configs bitwise


@pytest.mark.parametrize("legacy_cls,scheme", LEGACY)
@pytest.mark.parametrize("name", sorted(PILLAR_SETS))
def test_zero_curve_reproduces_legacy_class_bitwise(legacy_cls, scheme, name):
    pillars = PILLAR_SETS[name]
    old = legacy_cls(pillars)
    new = ZeroCurve(pillars, interpolation=scheme, extrapolation=FZR)
    grid = _grid(pillars)
    for t in grid:
        assert new.get_rate(t) == old.get_rate(t), (t, "rate")
        assert new.get_discount_factor(t) == old.get_discount_factor(t), (t, "df")
        assert isinstance(new.get_rate(t), float) and isinstance(new.get_discount_factor(t), float)
    for t1, t2 in [(0.0, 0.1), (0.3, 1.234), (1.0, 2.0), (9.0, 12.0), (12.0, 30.0)]:
        assert new.get_forward_rate(t1, t2) == old.get_forward_rate(t1, t2)
    arr = np.array(grid)
    assert np.array_equal(new.get_rate(arr), np.array([old.get_rate(t) for t in grid]))
    assert np.array_equal(new.get_discount_factor(arr), np.array([old.get_discount_factor(t) for t in grid]))
    assert new.get_rate(arr.reshape(1, -1)).shape == (1, arr.size)
    assert new.pillars == sorted([(float(t), float(z)) for t, z in pillars])


@pytest.mark.parametrize("legacy_cls,scheme", LEGACY)
def test_legacy_negative_time_behaviour_kept(legacy_cls, scheme):
    old = legacy_cls(PILLARS)
    new = ZeroCurve(PILLARS, interpolation=scheme, extrapolation=FZR)
    for method in ("get_rate", "get_discount_factor"):
        try:
            expected = getattr(old, method)(-0.5)
        except ValidationError:
            with pytest.raises(ValidationError):
                getattr(new, method)(-0.5)
        else:
            assert getattr(new, method)(-0.5) == expected


@pytest.mark.parametrize("legacy_cls,scheme", LEGACY)
def test_legacy_config_instantaneous_forward_is_the_right_derivative(legacy_cls, scheme):
    for pillars in (PILLARS, PILLARS_T0):
        zc = ZeroCurve(pillars, interpolation=scheme, extrapolation=FZR)
        h = 1e-7
        for t in [0.05, 0.3, 0.75, 1.0, 3.3, 10.0, 12.0]:
            numeric = (zc.get_rate(t + h) * (t + h) - zc.get_rate(t) * t) / h
            assert zc.instantaneous_forward(t) == pytest.approx(numeric, abs=2e-6)
        arr = np.array([0.05, 0.3, 1.0, 12.0])
        assert np.array_equal(zc.instantaneous_forward(arr),
                              np.array([zc.instantaneous_forward(float(t)) for t in arr]))


@pytest.mark.parametrize("scheme,extrap", sorted(LEGACY_CONFIGS, key=str))
def test_t0_pillar_accepted_for_legacy_configs(scheme, extrap):
    zc = ZeroCurve(PILLARS_T0, interpolation=scheme, extrapolation=extrap)
    assert zc.pillars[0] == (0.0, 0.028)
    assert zc.get_rate(0.0) == 0.028
    with pytest.raises(ValidationError):
        ZeroCurve([(-0.1, 0.02), (1.0, 0.03)], interpolation=scheme, extrapolation=extrap)


@pytest.mark.parametrize("scheme,extrap", OTHER_CONFIGS)
def test_t0_pillar_rejected_for_every_other_config(scheme, extrap):
    with pytest.raises(ValidationError):
        ZeroCurve(PILLARS_T0, interpolation=scheme, extrapolation=extrap)


# =========================================================================== AC4: zero_shift / adjusted


def _assert_same_curve(a, b, grid):
    for t in grid:
        assert a.get_rate(t) == b.get_rate(t), (t, "rate")
        assert a.get_discount_factor(t) == b.get_discount_factor(t), (t, "df")


def test_flat_zero_shift_default_is_identity_and_a_field():
    c = FlatRateCurve(0.03)
    assert c.zero_shift == 0.0
    assert "zero_shift" in {f.name for f in dataclasses.fields(FlatRateCurve)}
    assert c.get_rate(1.0) == 0.03 and c.get_discount_factor(2.0) == math.exp(-0.03 * 2.0)
    assert repr(c) == "FlatRateCurve(rate=3.00%)"
    assert FlatRateCurve(0.0).is_identically_zero()
    assert not FlatRateCurve(0.0, zero_shift=1e-4).is_identically_zero()
    with pytest.raises(ValidationError):
        FlatRateCurve(0.03, zero_shift=float("nan"))


@pytest.mark.parametrize("s", [1e-4, -0.0025, 0.01])
def test_flat_adjusted_is_the_plain_wrapper_bitwise(s):
    base = FlatRateCurve(0.031)
    grid = [0.0, 1e-9, 0.3, 1.0, 7.7, 30.0]
    adj = base.adjusted(s)
    assert type(adj) is FlatRateCurve and adj.rate == 0.031 and adj.zero_shift == s
    _assert_same_curve(adj, ParallelShiftRateCurve(base, s), grid)
    _assert_same_curve(FlatRateCurve(0.031, zero_shift=s), ParallelShiftRateCurve(base, s), grid)
    with pytest.raises(ValidationError):
        adj.get_discount_factor(-0.1)
    assert adj.adjusted(2e-4).zero_shift == s + 2e-4
    assert base.zero_shift == 0.0  # not mutated
    # parallel_shifted on a flat curve is unchanged (rate moves, field kept)
    assert base.parallel_shifted(s) == FlatRateCurve(0.031 + s)
    assert adj.parallel_shifted(1e-4) == FlatRateCurve(0.031 + 1e-4, zero_shift=s)


@pytest.mark.parametrize("scheme,extrap", ALL_CONFIGS)
def test_zero_curve_adjusted_is_the_plain_wrapper_bitwise(scheme, extrap):
    pillars = PILLARS_T0 if (scheme, extrap) in LEGACY_CONFIGS else PILLARS
    base = ZeroCurve(pillars, interpolation=scheme, extrapolation=extrap, valuation_date=datetime(2026, 11, 5))
    assert base.zero_shift == 0.0
    s = 0.0025
    adj = base.adjusted(s)
    assert type(adj) is ZeroCurve and adj.zero_shift == s and adj.pillars == base.pillars
    assert adj.valuation_date == base.valuation_date
    assert adj.interpolation is scheme and adj.extrapolation is extrap
    grid = _grid(pillars)
    _assert_same_curve(adj, ParallelShiftRateCurve(base, s), grid)
    arr = np.array(grid)
    assert np.array_equal(adj.get_rate(arr), np.array([adj.get_rate(t) for t in grid]))
    assert np.array_equal(adj.get_discount_factor(arr), np.array([adj.get_discount_factor(t) for t in grid]))
    with pytest.raises(ValidationError):
        adj.get_discount_factor(-0.1)
    assert adj.adjusted(-1e-3).zero_shift == s - 1e-3
    assert base.zero_shift == 0.0
    # with_pillars keeps the shift
    moved = adj.with_pillars([(t, z + 1e-4) for t, z in pillars])
    _assert_same_curve(moved, ParallelShiftRateCurve(base.with_pillars([(t, z + 1e-4) for t, z in pillars]), s),
                       grid)
    assert ZeroCurve(pillars, interpolation=scheme, extrapolation=extrap, zero_shift=s).zero_shift == s


@pytest.mark.parametrize("legacy_cls,scheme", LEGACY)
def test_legacy_config_parallel_shifted_is_the_legacy_inherited_wrapper(legacy_cls, scheme):
    for pillars in (PILLARS, PILLARS_T0):
        old = legacy_cls(pillars).parallel_shifted(0.002)
        assert type(old) is ParallelShiftRateCurve
        new = ZeroCurve(pillars, interpolation=scheme, extrapolation=FZR).parallel_shifted(0.002)
        assert type(new) is ZeroCurve and new.zero_shift == 0.002
        assert new.rates == [z for _, z in sorted(pillars)]
        _assert_same_curve(new, old, _grid(pillars))


@pytest.mark.parametrize("scheme,extrap", [c for c in OTHER_CONFIGS if c[0] is not MC])
def test_linear_operator_parallel_shifted_still_shifts_pillars(scheme, extrap):
    base = ZeroCurve(PILLARS, interpolation=scheme, extrapolation=extrap)
    up = base.parallel_shifted(0.0025)
    assert type(up) is ZeroCurve and up.zero_shift == 0.0
    assert up.pillars == base.with_pillars([(t, z + 0.0025) for t, z in PILLARS]).pillars


@pytest.mark.parametrize("extrap", list(RateExtrapolation))
def test_monotone_convex_parallel_shifted_is_the_anchored_wrapper_bitwise(extrap):
    vd = datetime(2026, 11, 5)
    base = ZeroCurve(PILLARS, interpolation=MC, extrapolation=extrap, valuation_date=vd)
    up = base.parallel_shifted(1e-4)
    ref = AnchoredParallelShiftRateCurve(base, 1e-4, vd)
    assert type(up) is ZeroCurve and up.zero_shift == 1e-4 and up.valuation_date == vd
    grid = _grid(PILLARS)
    _assert_same_curve(up, ref, grid)
    arr = np.array(grid)
    assert np.array_equal(up.get_rate(arr), ref.get_rate(arr))
    assert np.array_equal(up.get_discount_factor(arr), ref.get_discount_factor(arr))
    twice, ref2 = up.parallel_shifted(-3e-4), ref.parallel_shifted(-3e-4)
    _assert_same_curve(twice, ref2, grid)
    assert np.array_equal(twice.get_rate(arr), ref2.get_rate(arr))
    assert ZeroCurve(PILLARS, interpolation=MC).parallel_shifted(1e-4).valuation_date is None


# =========================================================================== AC4: pillar ops


@pytest.mark.parametrize("scheme,extrap", ALL_CONFIGS)
def test_pillar_bumped_equals_key_rate_bump_bitwise(scheme, extrap):
    pillars = PILLARS_T0 if (scheme, extrap) in LEGACY_CONFIGS else PILLARS
    base = ZeroCurve(pillars, interpolation=scheme, extrapolation=extrap, valuation_date=datetime(2026, 11, 5))
    for tenor in [t for t, _ in pillars]:
        a = base.pillar_bumped(tenor, 1e-4)
        b = key_rate_bumped_zero_curve(base, tenor, 1e-4)
        assert type(a) is ZeroCurve and a.pillars == b.pillars
        _assert_same_curve(a, b, _grid(pillars))
    assert base.pillar_bumped(2.0 + 5e-13, 1e-4).pillars == base.pillar_bumped(2.0, 1e-4).pillars
    with pytest.raises(ValidationError):
        base.pillar_bumped(2.5, 1e-4)
    shifted = base.adjusted(0.001).pillar_bumped(2.0, 1e-4)
    assert shifted.zero_shift == 0.001


def test_node_ops():
    roles = (NodeRole.CALIBRATED,) * len(PILLARS)
    base = ZeroCurve(PILLARS, interpolation=LIN, extrapolation=FZR, node_roles=roles, last_observable_tenor=5.0)
    assert base.node_values == tuple(z for _, z in PILLARS)
    vals = tuple(z * 1.5 for _, z in PILLARS)
    moved = base.with_node_values(vals)
    assert type(moved) is ZeroCurve and moved.node_values == vals and moved.tenors == base.tenors
    assert moved.node_roles == roles and moved.last_observable_tenor == 5.0
    assert moved.interpolation is LIN and moved.extrapolation is FZR
    with pytest.raises(ValidationError):
        base.with_node_values(vals[:-1])
    ins = base.with_pillar_inserted(3.0, 0.04)
    assert ins.tenors == [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0] and ins.get_rate(3.0) == 0.04
    assert ins.node_roles is None
    with pytest.raises(ValidationError):
        base.with_pillar_inserted(2.0, 0.04)
    with pytest.raises(ValidationError):
        base.with_pillar_inserted(2.0 + 1e-13, 0.04)


@pytest.mark.parametrize("scheme,extrap", [(s, e) for s in (LIN, LOGLIN) for e in RateExtrapolation])
def test_with_knots_preserves_level_and_cumulative_linear_curves(scheme, extrap):
    for pillars in ([PILLARS_T0, PILLARS] if (scheme, extrap) in LEGACY_CONFIGS else [PILLARS]):
        base = ZeroCurve(pillars, interpolation=scheme, extrapolation=extrap)
        tenors = [0.1, 0.75, 1.0, 3.0]
        if not (scheme is LIN and extrap is FFR):
            tenors += [7.0, 12.0, 40.0]   # the last interval and beyond the last pillar
        new = base.with_knots(tenors)
        assert type(new) is ZeroCurve and new.interpolation is scheme and new.extrapolation is extrap
        assert set(new.tenors) == {float(t) for t, _ in pillars} | set(tenors)
        for t in _grid(pillars) + tenors:
            if scheme is LIN:   # level-linear: the inserted knot sits on the line, so the curve is bitwise kept
                assert new.get_rate(t) == base.get_rate(t), t
                assert new.get_discount_factor(t) == base.get_discount_factor(t), t
                continue
            # log-linear: preserved up to rounding of -ln DF (measured max 2.2e-16 on this grid, 2 ulp allowed)
            db, dn = base.get_discount_factor(t), new.get_discount_factor(t)
            assert abs(math.log(dn) - math.log(db)) <= 4.5e-16, t
            if t > 0.0:
                assert abs(new.get_rate(t) - base.get_rate(t)) <= 4.5e-16 / t, t
        assert base.with_knots([2.0, 5.0 + 1e-13]).pillars == base.pillars  # existing pillars are not new knots


def test_with_knots_linear_zero_flat_forward_refuses_where_it_would_move_the_long_end():
    base = ZeroCurve(PILLARS, interpolation=LIN, extrapolation=FFR)
    for t in (7.0, 12.0):
        with pytest.raises(ValidationError):
            base.with_knots([t])
    assert base.with_knots([4.0]).tenors[-3:] == [4.0, 5.0, 10.0]


@pytest.mark.parametrize("scheme", [CUB, LOGCUB, MC])
@pytest.mark.parametrize("extrap", list(RateExtrapolation))
def test_with_knots_refuses_cubic_and_monotone(scheme, extrap):
    base = ZeroCurve(PILLARS, interpolation=scheme, extrapolation=extrap)
    with pytest.raises(ValidationError, match=scheme.value):
        base.with_knots([3.0])
    assert base.with_knots([2.0]).pillars == base.pillars


def test_with_knots_validation():
    base = ZeroCurve(PILLARS, interpolation=LIN, extrapolation=FZR)
    for bad in ([0.0], [-1.0], [float("nan")]):
        with pytest.raises(ValidationError):
            base.with_knots(bad)
    with pytest.raises(ValidationError):
        FlatRateCurve(0.03).with_knots([])


@pytest.mark.parametrize("s", [0.0, 2e-4])
def test_flat_with_knots_is_bitwise_flat(s):
    flat = FlatRateCurve(0.0315, zero_shift=s)
    zc = flat.with_knots([0.5, 1.0, 2.0])
    assert type(zc) is ZeroCurve and zc.interpolation is LIN and zc.extrapolation is FZR
    assert zc.pillars == [(0.5, 0.0315), (1.0, 0.0315), (2.0, 0.0315)] and zc.zero_shift == s
    grid = _grid(zc.pillars)
    _assert_same_curve(zc, flat, grid)
    arr = np.array(grid)
    assert np.array_equal(zc.get_rate(arr), np.array([flat.get_rate(t) for t in grid]))
    # the bumped leg (D10) is a pillar bump of the converted curve
    assert zc.pillar_bumped(1.0, 1e-4).get_rate(1.0) == pytest.approx(0.0316 + s, abs=1e-15)


# =========================================================================== AC4: roll (A13)


def _rollable_curves():
    vd = datetime(2026, 11, 5)
    yield FlatRateCurve(0.03)
    yield FlatRateCurve(0.03, zero_shift=1e-3)
    for scheme, extrap in ALL_CONFIGS:
        yield ZeroCurve(PILLARS, interpolation=scheme, extrapolation=extrap, valuation_date=vd)
    yield ZeroCurve(PILLARS_T0, interpolation=LIN, extrapolation=FZR)
    yield ZeroCurve(PILLARS, interpolation=MC).parallel_shifted(1e-4)
    yield ZeroCurve(PILLARS, interpolation=LOGLIN).adjusted(1e-4)
    yield LogLinearRateCurve(PILLARS)


def _same_or_both_raise(a, b, t):
    """Bitwise-equal values, or ValidationError from both (a negative roll reaching before the inner's T = 0)."""
    try:
        expected = b(t)
    except ValidationError:
        with pytest.raises(ValidationError):
            a(t)
        return
    assert a(t) == expected, t


@pytest.mark.parametrize("dt", [0.0, -0.01, 1.0 / 365.0, 0.3, 2.0, 12.0])
def test_rolled_matches_intraday_shifted_rate_curve_bitwise(dt):
    from test_param._legacy_rate_vol import ShiftedRateCurve

    grid = [0.0, 1e-9, 0.01, 0.1, 0.25 - dt if 0.25 - dt > 0 else 0.2, 1.0, 3.3, 9.99, 25.0]
    safe = [t for t in grid if t + dt >= 0.0 and (t > 0.0 or dt >= 0.0)]
    assert len(safe) >= 7
    for curve in _rollable_curves():
        rolled = curve.rolled(dt)
        assert isinstance(rolled, RolledRateCurve) and isinstance(rolled, RateCurve)
        ref = ShiftedRateCurve(curve, dt)
        up, ref_up = rolled.parallel_shifted(1e-4), ref.parallel_shifted(1e-4)
        assert isinstance(up, RolledRateCurve)
        adj = rolled.adjusted(2e-4)
        assert isinstance(adj, RolledRateCurve) and adj.zero_shift == 2e-4
        assert adj.adjusted(1e-4).zero_shift == 2e-4 + 1e-4
        ref_adj = ParallelShiftRateCurve(ref, 2e-4)
        for t in grid:
            for mine, theirs in ((rolled, ref), (up, ref_up), (adj, ref_adj)):
                _same_or_both_raise(mine.get_rate, theirs.get_rate, t)
                _same_or_both_raise(mine.get_discount_factor, theirs.get_discount_factor, t)
        for t in safe:   # the formula itself
            denom = curve.get_discount_factor(dt) if dt > 0 else 1.0
            assert rolled.get_discount_factor(t) == float(curve.get_discount_factor(t + dt)) / denom
        arr = np.array(safe)
        assert np.array_equal(rolled.get_rate(arr), np.array([ref.get_rate(t) for t in safe]))
        assert np.array_equal(rolled.get_discount_factor(arr), np.array([ref.get_discount_factor(t) for t in safe]))


def test_rolled_instant_is_intraday_one_second():
    # 0.19.0 (T7): intraday's roll (and its _INSTANT) is the params roll; the frozen 0.18 value is the reference
    from quantark.intraday.timestamp import SECONDS_PER_YEAR
    from quantark.param.rrf.rolled_curve import _INSTANT as PARAM_INSTANT
    from test_param._legacy_rate_vol import _INSTANT

    assert PARAM_INSTANT == 1.0 / SECONDS_PER_YEAR == _INSTANT


def test_rolled_knots_and_law():
    lin = ZeroCurve(PILLARS, interpolation=LIN, extrapolation=FZR)
    r = lin.rolled(0.5)
    assert r.knots() == (0.5, 1.5, 4.5, 9.5)
    assert r.log_discount_law() == CumulativeLaw((0.5, 1.5, 4.5, 9.5), 2)
    assert FlatRateCurve(0.03).rolled(0.2).log_discount_law() == CumulativeLaw((), 1)
    assert ZeroCurve(PILLARS, interpolation=CUB, extrapolation=FZR).rolled(0.5).log_discount_law() is None
    assert ZeroCurve(PILLARS, interpolation=CUB, extrapolation=FZR).rolled(0.5).knots() == (0.5, 1.5, 4.5, 9.5)
    assert lin.rolled(0.5).adjusted(1e-4).log_discount_law() == r.log_discount_law()
    assert lin.rolled(-0.5).knots() == (0.75, 1.0, 1.5, 2.5, 5.5, 10.5)

    class Sub(RolledRateCurve):
        pass

    assert Sub(lin, 0.5).log_discount_law() is None


# =========================================================================== AC5: capabilities (A3)


def test_cumulative_law_is_frozen():
    law = CumulativeLaw((1.0, 2.0), 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        law.degree = 2  # type: ignore[misc]
    assert law == CumulativeLaw((1.0, 2.0), 1)


def test_flat_capabilities():
    assert FlatRateCurve(0.03).knots() == ()
    assert FlatRateCurve(0.03).log_discount_law() == CumulativeLaw((), 1)
    assert FlatRateCurve(0.03, zero_shift=1e-3).log_discount_law() == CumulativeLaw((), 1)

    class SubFlat(FlatRateCurve):
        pass

    assert SubFlat(0.03).log_discount_law() is None


@pytest.mark.parametrize("scheme,extrap", ALL_CONFIGS)
def test_zero_curve_capabilities(scheme, extrap):
    pillars = PILLARS_T0 if (scheme, extrap) in LEGACY_CONFIGS else PILLARS
    zc = ZeroCurve(pillars, interpolation=scheme, extrapolation=extrap)
    times = tuple(float(t) for t, _ in pillars)
    assert zc.knots() == times
    # LOG_LINEAR_DF declares degree 1 under BOTH long-end rules (the default FLAT_FORWARD_RATE since the external
    # pricer cross-check; exactness pinned in test_log_linear_df_law_is_exact_inside_and_beyond_the_pillars)
    expected = {(LOGLIN, FZR): CumulativeLaw(times, 1), (LOGLIN, FFR): CumulativeLaw(times, 1),
                (LIN, FZR): CumulativeLaw(times, 2)}.get((scheme, extrap))
    assert zc.log_discount_law() == expected
    assert zc.adjusted(1e-3).log_discount_law() == expected
    assert zc.parallel_shifted(1e-3).log_discount_law() == expected

    class SubZero(ZeroCurve):
        pass

    assert SubZero(pillars, interpolation=scheme, extrapolation=extrap).log_discount_law() is None


def _chord_gap(curve, knots, beyond=3.0):
    """Max |-ln DF - chord| over every piece between ``0``, the ``knots`` and ``beyond`` x the last knot."""
    edges = [0.0] + sorted(float(t) for t in knots if t > 0.0)
    edges.append(beyond * edges[-1] + 1.0)
    gap = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        ts = np.linspace(a, b, 17)
        y = -np.log(np.array([float(curve.get_discount_factor(t)) for t in ts]))
        gap = max(gap, float(np.max(np.abs(y - (y[0] + (y[-1] - y[0]) * (ts - a) / (b - a))))))
    return gap


def _declared_degree_one_curves():
    zc = ZeroCurve(PILLARS)  # the default: LOG_LINEAR_DF + FLAT_FORWARD_RATE
    return {
        "default": zc,
        "default_zero_shift": ZeroCurve(PILLARS, zero_shift=-0.01),
        "adjusted": zc.adjusted(0.003),
        "parallel_shifted": zc.parallel_shifted(0.002),
        "with_knots": zc.with_knots([0.75, 3.0, 7.0]),
        "single_pillar": ZeroCurve([(1.5, 0.027)]),
        "inverted_negative": ZeroCurve([(0.5, -0.004), (1.0, 0.01), (3.0, -0.002)]),
        "rolled": zc.rolled(0.3),
        "rolled_past_a_pillar": zc.rolled(0.6),
        "legacy_t0": ZeroCurve(PILLARS_T0, LOGLIN, FZR),
    }


@pytest.mark.parametrize("name", list(_declared_degree_one_curves()))
def test_log_linear_df_law_is_exact_inside_and_beyond_the_pillars(name):
    """The declared degree-1 law is the curve: -ln DF is the chord between consecutive declared knots (``0``
    implicit) and one straight line beyond the last one (FLAT_FORWARD_RATE continues the last discrete forward)."""
    curve = _declared_degree_one_curves()[name]
    law = curve.log_discount_law()
    assert law is not None and law.degree == 1 and tuple(law.knots) == curve.knots()
    assert _chord_gap(curve, law.knots) < 1e-14
    # the same check sees a curve that is NOT piecewise linear on its pillars
    assert _chord_gap(ZeroCurve(PILLARS, CUB, FFR), [t for t, _ in PILLARS]) > 1e-4


def test_with_knots_keeps_the_default_curve_and_its_law_on_the_old_knots():
    zc = ZeroCurve(PILLARS)
    knotted = zc.with_knots([0.75, 3.0, 7.0])
    assert knotted.log_discount_law() == CumulativeLaw(knotted.knots(), 1)
    assert _chord_gap(knotted, zc.knots()) < 1e-14        # the added knots are no change of forward


def test_linear_zero_flat_forward_is_not_declared():
    """Exactly degree 2 (quadratic inside, linear beyond) but left undeclared: only intraday reads degree 2."""
    assert ZeroCurve(PILLARS, LIN, FFR).log_discount_law() is None


def test_old_classes_answer_like_their_zero_curve_equivalents():
    times = tuple(float(t) for t, _ in PILLARS_T0)
    assert LogLinearRateCurve(PILLARS_T0).log_discount_law() == CumulativeLaw(times, 1)
    assert LinearRateCurve(PILLARS_T0).log_discount_law() == CumulativeLaw(times, 2)
    assert CubicSplineRateCurve(PILLARS_T0).log_discount_law() is None
    for cls in (LinearRateCurve, LogLinearRateCurve, CubicSplineRateCurve):
        assert cls(PILLARS_T0).knots() == times
    assert ParallelShiftRateCurve(LogLinearRateCurve(PILLARS), 1e-4).log_discount_law() == \
        CumulativeLaw(tuple(t for t, _ in PILLARS), 1)
    assert ParallelShiftRateCurve(LogLinearRateCurve(PILLARS), 1e-4).knots() == tuple(t for t, _ in PILLARS)
    assert ParallelShiftRateCurve(CubicSplineRateCurve(PILLARS), 1e-4).log_discount_law() is None
    anchored = AnchoredParallelShiftRateCurve(LogLinearRateCurve(PILLARS), 1e-4, None)
    assert anchored.log_discount_law() is None and anchored.knots() == ()

    class SubLog(LogLinearRateCurve):
        pass

    assert SubLog(PILLARS).log_discount_law() is None


def test_laws_agree_with_intraday_rate_law_for_old_classes():
    """The declared law of each 0.19.0 rate object equals what intraday answers for it now AND what intraday's
    frozen 0.18 class-name table answered for the removed object it replaces (T7: the classes are ZeroCurve
    configurations, the intraday roll is the params roll)."""
    from quantark.intraday.coefficients import _rate_law
    from test_param import _legacy_consumers as legacy
    from test_param._legacy_rate_vol import ShiftedRateCurve

    def as_law(answer):
        return None if answer is None else CumulativeLaw(answer[0], answer[1])

    mc = ZeroCurve(PILLARS, interpolation=MC)
    pairs = [
        (FlatRateCurve(0.03), FlatRateCurve(0.03)),
        (ZeroCurve(PILLARS_T0, LOGLIN, FZR), LogLinearRateCurve(PILLARS_T0)),
        (ZeroCurve(PILLARS, LIN, FZR), LinearRateCurve(PILLARS)),
        (ZeroCurve(PILLARS, CUB, FZR), CubicSplineRateCurve(PILLARS)),
        (ZeroCurve(PILLARS, LIN, FZR).adjusted(1e-4), ParallelShiftRateCurve(LinearRateCurve(PILLARS), 1e-4)),
        (mc, mc),
        (mc.parallel_shifted(1e-4), AnchoredParallelShiftRateCurve(mc, 1e-4, None)),
    ]
    for new, old in pairs:
        assert as_law(_rate_law(new)) == new.log_discount_law() == as_law(legacy.rate_law(old)), new
        # the roll: intraday's frozen 0.18 ShiftedRateCurve law == the params composite's law
        rolled = new.rolled(0.5)
        assert as_law(_rate_law(rolled)) == rolled.log_discount_law() == as_law(
            legacy.rate_law(ShiftedRateCurve(old, 0.5))), new


def test_trading_clock_wrapper_declares_no_law():
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    tmap = BusinessTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2027, 11, 5))
    wrapped = TradingClockRateCurve(LogLinearRateCurve(PILLARS), tmap)
    assert wrapped.log_discount_law() is None and wrapped.knots() == ()


# ---- controller follow-ups to T1 concerns 1 and 2 (behaviour of the removed wrappers kept)

def test_shifted_curve_is_not_a_pillar_curve():
    from quantark.param.rrf.rate_curve import is_pillar_curve
    from quantark.param.curve.interpolation import CurveInterpolation
    from quantark.param.curve.zero_curve import ZeroCurve
    pillars = [(0.5, 0.02), (1.0, 0.025), (2.0, 0.03)]
    zc = ZeroCurve(pillars)
    assert is_pillar_curve(zc)
    assert not is_pillar_curve(zc.adjusted(1e-4))
    mc = ZeroCurve(pillars, interpolation=CurveInterpolation.MONOTONE_CONVEX)
    assert is_pillar_curve(mc) and not is_pillar_curve(mc.parallel_shifted(1e-4))


def test_anchored_shift_hides_knots_like_the_removed_wrapper():
    from quantark.param.curve.interpolation import CurveInterpolation
    from quantark.param.curve.zero_curve import ZeroCurve
    mc = ZeroCurve([(0.5, 0.02), (1.0, 0.025), (2.0, 0.03)], interpolation=CurveInterpolation.MONOTONE_CONVEX)
    assert mc.knots() == (0.5, 1.0, 2.0)
    assert mc.parallel_shifted(1e-4).knots() == ()
