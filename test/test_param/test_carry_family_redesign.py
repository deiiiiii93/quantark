"""Carry family (params redesign 0.19.0, task T3): spec C4 / C3 / C6, amendments A1-A7, A9-A11, A13.

Every new constructor default is pinned bitwise against the class it replaces (AC3), every carry
operation against the arithmetic it replaces or its defining identity (AC4), and every capability
answer per class (AC5). The carry switch (T5) removed the old classes from ``quantark``; their code is kept
verbatim in ``test_param/_legacy_carry.py`` and stays the bitwise reference here.
"""
from __future__ import annotations

import dataclasses
import math
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.market.index_futures_curve import (
    IndexFuturesCurve,
    IndexFuturesQuote,
)
from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry import (
    Carry,
    CarryCurve,
    CarryInput,
    DividendCurve,
    FlatCarryYield,
    FlatDividendYield,
    TradingClockDividendYield,
)
from quantark.param.curve.bootstrap import build_carry_curve
from quantark.param.curve.interpolation import CurveInterpolation, TermInterpolator, long_end_rule
from quantark.param.curve.quotes import FuturesQuote
from quantark.param.curve.zero_curve import ZeroCurve
from test_param._legacy_carry import (
    CarryImpliedDividendYield,
    CarryInvariantDividendYield,
    ContinuousDividendYield,
    FlatBasisYield,
    ForwardCarryCurve,
    NoDividend,
    ParallelShiftDividendYield,
    ShapeStressedDividendYield,
    ShiftedDividendYield,
    TailStressedDividendYield,
    TermStructureBasisYield,
    TermStructureDividendYield,
    ZeroBasis,
    _CarryImpliedDividendYield,
    bump_term_yield_node,
    carry_curve_view,
    futures_dividend_curve,
)
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation
from quantark.param.rrf.rate_curve import FlatRateCurve
from test_param._legacy_rate_vol import LinearRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock
from quantark.util.exceptions import ValidationError

RATE_PILLARS = [(0.25, 0.020), (1.0, 0.022), (2.0, 0.025), (5.0, 0.027), (10.0, 0.028)]
NODES = [(0.25, -0.0030), (0.5, -0.0050), (1.0, -0.0080), (2.0, -0.0120), (5.0, -0.0150)]
Q_TIMES = [0.25, 0.5, 1.0, 2.0, 5.0]
Q_YIELDS = [0.031, 0.028, 0.025, 0.027, 0.022]
#: 0, below the first node, at nodes, between nodes, beyond the last node
GRID = [0.0, 1e-9, 0.1, 0.25, 0.3, 0.5, 0.77, 1.0, 1.5, 2.0, 3.3, 5.0, 5.5, 8.0, 20.0]
POS = [t for t in GRID if t > 0.0]
SCHEMES = [s for s in CurveInterpolation if s is not CurveInterpolation.MONOTONE_CONVEX]
TAILS = list(CarryExtrapolation)
LEGACY_TAILS = [CarryExtrapolation.FLAT_FORWARD_CARRY, CarryExtrapolation.ZERO_FORWARD_CARRY]


def _rates():
    # the third is the 0.18 LogLinearRateCurve's ZeroCurve configuration (C5)
    return [FlatRateCurve(0.03), ZeroCurve(RATE_PILLARS),
            ZeroCurve(RATE_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)]


def _same(a, b):
    """Bitwise equality of two scalars or two arrays (same shape)."""
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        return float(a) == float(b)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a, b)


def _legacy_config(scheme, tail):
    return scheme is CurveInterpolation.LOG_LINEAR_DF and tail in LEGACY_TAILS


# =========================================================================== AC3: FlatDividendYield


@pytest.mark.parametrize("q", [0.0, 0.02, -0.15, 1.0, -1.0, 0.3333333333333333])
def test_flat_dividend_reproduces_continuous_dividend_bitwise(q):
    new, old = FlatDividendYield(q), ContinuousDividendYield(q)
    assert new.input_kind is CarryInput.DIVIDEND and isinstance(new, Carry)
    for t in GRID:
        assert _same(new.dividend_yield(t, None), old.get_yield(t))
    arr = np.array(GRID).reshape(3, 5)
    out = new.dividend_yield(arr, None)
    assert isinstance(out, np.ndarray) and out.shape == arr.shape
    assert np.array_equal(out, np.full(arr.shape, old.get_yield(arr)))
    assert new.div_yield == q


def test_flat_dividend_zero_reproduces_no_dividend():
    new, old = FlatDividendYield(0.0), NoDividend()
    for t in GRID:
        assert _same(new.dividend_yield(t), old.get_yield(t))
    assert new.is_identically_zero() and old.is_identically_zero()
    assert not FlatDividendYield(0.01).is_identically_zero()
    assert not FlatDividendYield(0.0).adjusted(0.01).is_identically_zero()

    class _Sub(FlatDividendYield):
        pass

    assert not _Sub(0.0).is_identically_zero()


def test_flat_dividend_bound_a7():
    for q in (1.5, -1.0000001):
        with pytest.raises(ValidationError) as new_err:
            FlatDividendYield(q)
        with pytest.raises(ValidationError) as old_err:
            ContinuousDividendYield(q)
        assert str(new_err.value) == str(old_err.value)
    for q in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            FlatDividendYield(q)
        with pytest.raises(ValidationError):
            FlatDividendYield(q, bound=None)
    # bound=None: finiteness only (the removed replay SignedDividendYield / ClockSignedDividendYield rule)
    for q in (1.5, -7.0, 30.0):
        assert FlatDividendYield(q, bound=None).dividend_yield(0.4) == q
    with pytest.raises(ValidationError):
        FlatDividendYield(0.6, bound=0.5)
    assert FlatDividendYield(0.5, bound=0.5).div_yield == 0.5
    for bad in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            FlatDividendYield(0.1, bound=bad)


def test_flat_dividend_is_frozen_since_the_t9_op_migration():
    # 0.19.0 T9: the VaR / stress sites that assigned ``env.div_yield.div_yield`` hand their numbers back through
    # ``with_node_values``; the yield is immutable market data (it was left assignable only for them)
    q = FlatDividendYield(0.02)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.div_yield = 0.03
    assert q.with_node_values([0.03]).dividend_yield(1.0) == 0.03 and q.dividend_yield(1.0) == 0.02


@pytest.mark.parametrize("q,s", [(0.02, 0.001), (0.0, -0.004), (-0.3, 0.25)])
def test_flat_dividend_parallel_shifted_is_the_legacy_float(q, s):
    new = FlatDividendYield(q).parallel_shifted(s)
    old = (ContinuousDividendYield(q) if q != 0.0 else NoDividend()).parallel_shifted(s)
    assert type(new) is FlatDividendYield and new.div_yield == old.div_yield and new.q_shift == 0.0
    assert FlatDividendYield(q, bound=None).parallel_shifted(s).bound is None
    with pytest.raises(ValidationError):
        FlatDividendYield(0.99).parallel_shifted(0.02)


def test_flat_dividend_carry_view_is_rate_minus_q():
    for r in _rates():
        new = FlatDividendYield(0.017)
        for t in POS:
            assert new.carry_yield(t, r) == float(r.get_rate(t)) - 0.017
        arr = np.array(POS)
        assert np.array_equal(new.carry_yield(arr, r), np.array([float(r.get_rate(t)) - 0.017 for t in POS]))
    with pytest.raises(ValidationError):
        FlatDividendYield(0.01).carry_yield(1.0, None)


# =========================================================================== AC3: DividendCurve


def test_dividend_curve_defaults_reproduce_term_structure_bitwise():
    new, old = DividendCurve(Q_TIMES, Q_YIELDS), TermStructureDividendYield(Q_TIMES, Q_YIELDS)
    assert new.input_kind is CarryInput.DIVIDEND
    assert new.interpolation is CurveInterpolation.LINEAR_ZERO
    assert new.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD
    assert list(new.times) == Q_TIMES and list(new.yields) == Q_YIELDS
    for t in GRID + [-0.5]:
        a, b = new.dividend_yield(t), old.get_yield(t)
        assert type(a) is float and a == b
    for arr in (np.array(GRID), np.array(GRID).reshape(5, 3)):
        assert _same(new.dividend_yield(arr), old.get_yield(arr))


@pytest.mark.parametrize(
    "times,yields",
    [
        ([1.0], [0.01]),
        ([1.0, 2.0], [0.01]),
        ([0.0, 1.0], [0.01, 0.02]),
        ([-1.0, 1.0], [0.01, 0.02]),
        ([1.0, 1.0], [0.01, 0.02]),
        ([2.0, 1.0], [0.01, 0.02]),
        ([1.0, 2.0], [0.01, float("nan")]),
        ([1.0, 2.0], [0.01, 1.2]),
    ],
)
def test_dividend_curve_validation_matches_term_structure(times, yields):
    with pytest.raises(ValidationError) as new_err:
        DividendCurve(times, yields)
    with pytest.raises(ValidationError) as old_err:
        TermStructureDividendYield(times, yields)
    assert str(new_err.value) == str(old_err.value)


def test_dividend_curve_menu_validation():
    with pytest.raises(ValidationError, match="monotone_convex"):
        DividendCurve(Q_TIMES, Q_YIELDS, interpolation=CurveInterpolation.MONOTONE_CONVEX)
    with pytest.raises(ValidationError):
        DividendCurve(Q_TIMES, Q_YIELDS, interpolation="linear_zero")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DividendCurve(Q_TIMES, Q_YIELDS, extrapolation=RateExtrapolation.FLAT_ZERO_RATE)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        DividendCurve(Q_TIMES, Q_YIELDS, q_shift=float("nan"))


def test_dividend_curve_parallel_shifted_is_the_legacy_node_shift():
    new = DividendCurve(Q_TIMES, Q_YIELDS, node_roles=("a",) * 5, last_observable_tenor=2.0)
    old = TermStructureDividendYield(Q_TIMES, Q_YIELDS).parallel_shifted(0.0037)
    sh = new.parallel_shifted(0.0037)
    assert type(sh) is DividendCurve and list(sh.yields) == list(old.yields) and sh.q_shift == 0.0
    assert sh.node_roles == ("a",) * 5 and sh.last_observable_tenor == 2.0
    for t in GRID:
        assert sh.dividend_yield(t) == old.get_yield(t)


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_dividend_curve_menu_semantics(scheme, tail):
    dc = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=scheme, extrapolation=tail)
    ref = TermStructureDividendYield(Q_TIMES, Q_YIELDS)
    kernel = TermInterpolator(Q_TIMES, Q_YIELDS, scheme, long_end_rule(tail))
    t_n, q_n = Q_TIMES[-1], Q_YIELDS[-1]
    c_n, c_p = q_n * t_n, Q_YIELDS[-2] * Q_TIMES[-2]
    f_n = (c_n - c_p) / (t_n - Q_TIMES[-2])
    for t, q in zip(Q_TIMES, Q_YIELDS):
        assert dc.dividend_yield(t) == pytest.approx(q, abs=1e-15)
    for t in POS:
        got = dc.dividend_yield(t)
        if scheme is CurveInterpolation.LINEAR_ZERO and (t <= t_n or tail is CarryExtrapolation.FLAT_CARRY_YIELD):
            assert got == ref.get_yield(t)  # the legacy np.interp port
        elif scheme is CurveInterpolation.LINEAR_ZERO:
            assert got == kernel.level(t)
            expected_cum = c_n + f_n * (t - t_n) if tail is CarryExtrapolation.FLAT_FORWARD_CARRY else c_n
            assert got * t == pytest.approx(expected_cum, abs=1e-15)
        else:
            assert got == kernel.level(t)
        if t > t_n and tail is CarryExtrapolation.FLAT_CARRY_YIELD:
            assert got == pytest.approx(q_n, abs=1e-15)
    arr = np.array(POS)
    assert _same(dc.dividend_yield(arr), np.array([dc.dividend_yield(t) for t in POS]))
    r = FlatRateCurve(0.03)
    assert _same(dc.carry_yield(arr, r), 0.03 - dc.dividend_yield(arr))


# =========================================================================== AC3: FlatCarryYield


@pytest.mark.parametrize("b", [0.0, 0.012, -0.2, 0.5, -0.5])
def test_flat_carry_yield_reproduces_flat_basis_bitwise(b):
    new, old = FlatCarryYield(b), FlatBasisYield(b)
    assert new.input_kind is CarryInput.CARRY
    for t in GRID:
        assert new.carry_yield(t) == old.get_basis_yield(t)
        assert new.carry_yield(t, FlatRateCurve(0.4)) == old.get_basis_yield(t)  # the rate is not read
    arr = np.array(GRID)
    assert np.array_equal(new.carry_yield(arr), np.full(arr.shape, b))
    for r in _rates():
        for t in POS:
            assert new.dividend_yield(t, r) == float(r.get_rate(t)) - b
        assert _same(new.dividend_yield(np.array(POS), r), np.array([float(r.get_rate(t)) - b for t in POS]))
    with pytest.raises(ValidationError):
        new.dividend_yield(1.0, None)


def test_flat_carry_yield_validation_and_zero():
    for b in (0.51, -0.6, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            FlatCarryYield(b)
        with pytest.raises(ValidationError):
            FlatBasisYield(b)
    zero = FlatCarryYield(0.0)
    assert zero.carry_yield(1.0) == ZeroBasis().get_basis_yield(1.0)
    assert zero.is_identically_zero() is False  # the DIVIDEND view r - 0 is not zero
    assert FlatCarryYield(carry_yield=0.01).level == 0.01


def test_flat_carry_yield_parallel_shift_moves_carry_by_minus_shift():
    sh = FlatCarryYield(0.02).parallel_shifted(0.005)
    assert type(sh) is FlatCarryYield and sh.level == 0.02 - 0.005
    r = FlatRateCurve(0.03)
    assert sh.dividend_yield(1.3, r) == pytest.approx(FlatCarryYield(0.02).dividend_yield(1.3, r) + 0.005, abs=1e-16)


# =========================================================================== AC3: CarryCurve legacy configs


def _fcc(nodes=NODES, tail=CarryExtrapolation.FLAT_FORWARD_CARRY):
    return ForwardCarryCurve(nodes, extrapolation=tail)


@pytest.mark.parametrize("nodes", [NODES, [(0.5, 0.01)], [(0.3, 0.004), (1.7, -0.02)]])
@pytest.mark.parametrize("tail", LEGACY_TAILS)
def test_carry_curve_legacy_configs_reproduce_forward_carry_curve_bitwise(nodes, tail):
    cc = CarryCurve(nodes, extrapolation=tail)
    ref = _fcc(nodes, tail)
    assert cc.interpolation is CurveInterpolation.LOG_LINEAR_DF and cc.input_kind is CarryInput.CARRY
    for t in GRID:
        got = cc.carry(t)
        assert type(got) is float and got == ref.carry(t)
        assert cc.forward(100.0, t) == ref.forward(100.0, t)
    arr = np.array(GRID)
    assert _same(cc.carry(arr), np.array([ref.carry(t) for t in GRID]))
    assert _same(cc.carry(arr.reshape(3, 5)), np.array([ref.carry(t) for t in GRID]).reshape(3, 5))
    t_n = nodes[-1][0]
    for t0, t1 in [(0.0, 0.2), (0.1, 0.4), (0.3, 4.0), (2.0, 9.0)]:
        assert cc.interval_carry(t0, t1) == ref.interval_carry(t0, t1)
    for t in [0.0, 0.1, 0.25, 0.4, 1.0, t_n - 1e-9]:
        if t < t_n:
            assert cc.interval_carry(t, t) == ref.interval_carry(t, t)
            assert cc.forward_carry(t) == ref.interval_carry(t, t)
    if tail is CarryExtrapolation.FLAT_FORWARD_CARRY:
        for t in [t_n, t_n + 1.0]:
            assert cc.forward_carry(t) == ref.interval_carry(t, t)
    else:
        assert cc.forward_carry(t_n + 1.0) == 0.0  # the zero forward beyond the last node (FCC's slope is a bug)


@pytest.mark.parametrize("tail", LEGACY_TAILS)
def test_carry_curve_legacy_dividend_view_reproduces_forward_carry_view_bitwise(tail):
    cc = CarryCurve(NODES, extrapolation=tail)
    for r in _rates():
        old = _CarryImpliedDividendYield(_fcc(NODES, tail), r)
        for t in POS:
            got = cc.dividend_yield(t, r)
            assert type(got) is float and got == old.get_yield(t)
        for t in (0.0, -1.0):
            with pytest.raises(ValidationError):
                cc.dividend_yield(t, r)
        arr = np.array([-0.5, 0.0] + POS)
        assert _same(cc.dividend_yield(arr, r), old.get_yield(arr))
        assert _same(cc.dividend_yield(arr.reshape(1, -1), r), old.get_yield(arr.reshape(1, -1)))
    with pytest.raises(ValidationError):
        cc.dividend_yield(1.0, None)


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_carry_curve_other_configs_dividend_view_is_todays_view_bitwise(scheme, tail):
    if _legacy_config(scheme, tail):
        pytest.skip("legacy config: pinned against the 0.18 ForwardCarryCurve")
    cc = CarryCurve(NODES, interpolation=scheme, extrapolation=tail)
    for r in _rates():
        old = CarryImpliedDividendYield(cc, r)
        for t in POS:
            assert cc.dividend_yield(t, r) == old.get_yield(t)
        arr = np.array([0.0] + POS)
        assert _same(cc.dividend_yield(arr, r), old.get_yield(arr))


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_carry_curve_carry_view(scheme, tail):
    cc = CarryCurve(NODES, interpolation=scheme, extrapolation=tail)
    for t in POS:
        assert cc.carry_yield(t) == pytest.approx(cc.carry(t) / t, rel=1e-13, abs=1e-15)
    assert cc.carry_yield(0.0) == pytest.approx(cc.forward_carry(0.0), abs=1e-15)
    arr = np.array(GRID)
    assert _same(cc.carry_yield(arr), np.array([cc.carry_yield(t) for t in GRID]))
    with pytest.raises(ValidationError):
        cc.carry_yield(-0.1)
    r = ZeroCurve(RATE_PILLARS)
    for t in POS:
        assert cc.dividend_yield(t, r) + cc.carry_yield(t) == pytest.approx(float(r.get_rate(t)), abs=1e-14)


def test_carry_curve_from_yields_reproduces_term_structure_basis_bitwise():
    times, ys = [0.25, 0.5, 1.0, 3.0], [0.011, 0.009, -0.004, 0.002]
    cc = CarryCurve.from_yields(times, ys)
    old = TermStructureBasisYield(times, ys)
    assert cc.interpolation is CurveInterpolation.LINEAR_ZERO
    assert cc.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD
    assert cc.nodes == [(t, y * t) for t, y in zip(times, ys)]
    for t in GRID:
        assert cc.carry_yield(t) == old.get_basis_yield(t)
    arr = np.array(GRID)
    assert _same(cc.carry_yield(arr), np.array([old.get_basis_yield(t) for t in GRID]))
    for t in POS:
        assert cc.carry(t) == pytest.approx(old.get_basis_yield(t) * t, abs=1e-16)
    for bad_t, bad_y in [([1.0], [0.0]), ([1.0, 2.0], [0.0]), ([0.0, 1.0], [0.0, 0.0]), ([2.0, 1.0], [0.0, 0.0]),
                         ([1.0, 2.0], [0.0, float("nan")])]:
        with pytest.raises(ValidationError):
            CarryCurve.from_yields(bad_t, bad_y)
        with pytest.raises(ValidationError):
            TermStructureBasisYield(bad_t, bad_y)


def _futures_curve():
    quotes = [
        IndexFuturesQuote("IF01", 0.08, 3990.0, 300.0),
        IndexFuturesQuote("IF02", 0.25, 3975.0, 300.0),
        IndexFuturesQuote("IF03", 0.5, 3950.0, 300.0),
        IndexFuturesQuote("IF04", 0.75, 3931.0, 300.0),
    ]
    return IndexFuturesCurve("IF", 4000.0, quotes)


def test_carry_curve_constructors_reproduce_forward_carry_curve_bitwise():
    for r in _rates():
        new = CarryCurve.from_index_futures(_futures_curve(), r)
        old = ForwardCarryCurve.from_index_futures(_futures_curve(), r)
        assert new.nodes == old.nodes and new.interpolation is CurveInterpolation.LOG_LINEAR_DF
        assert new.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY
        for t in GRID:
            assert new.carry(t) == old.carry(t)
    fwd = [(0.1, 4010.0), (0.3, 3998.0), (0.6, 4005.5)]
    new, old = CarryCurve.from_forward_nodes(4000.0, fwd), ForwardCarryCurve.from_forward_nodes(4000.0, fwd)
    assert new.nodes == old.nodes
    with pytest.raises(ValidationError):
        CarryCurve.from_forward_nodes(0.0, fwd)
    tail_nodes = [(0.5, 0.004), (1.0, 0.002), (2.0, -0.01)]
    for tail_new, tail_old in [(CarryCurve(tail_nodes), ForwardCarryCurve(tail_nodes)),
                               (ForwardCarryCurve(tail_nodes), ForwardCarryCurve(tail_nodes))]:
        ext_new, ext_old = new.extended_with(tail_new), old.extended_with(tail_old)
        assert ext_new.nodes == ext_old.nodes
        assert ext_new.last_observable_tenor == ext_old.last_observable_tenor
        assert ext_new.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY
        for t in GRID:
            assert ext_new.carry(t) == ext_old.carry(t)
        for r in _rates():
            old_view = ext_old.to_dividend_yield(r)
            for t in POS:
                assert ext_new.dividend_yield(t, r) == old_view.get_yield(t)
    short = CarryCurve([(0.2, 0.001)])
    assert short.extended_with(CarryCurve([(0.1, 0.0)])).nodes == short.nodes


def test_carry_curve_from_futures_quotes_is_build_carry_curve():
    quotes = [FuturesQuote(price=4010.0, tenor_years=0.1), FuturesQuote(price=4001.0, tenor_years=0.6)]
    r = FlatRateCurve(0.02)
    new = CarryCurve.from_futures_quotes(4000.0, quotes, r, extrapolation=CarryExtrapolation.FLAT_CARRY_YIELD)
    old = build_carry_curve(4000.0, quotes, r, extrapolation=CarryExtrapolation.FLAT_CARRY_YIELD)
    assert type(new) is CarryCurve and new.nodes == old.nodes and new.extrapolation is old.extrapolation
    assert new.node_roles == old.node_roles


def test_carry_curve_home_moved_and_the_curve_is_its_own_dividend_view():
    from quantark.param import CarryCurve as top
    from quantark.param.curve import CarryCurve as cur
    from quantark.param.curve.carry_curve import CarryCurve as legacy_path

    assert top is CarryCurve and cur is CarryCurve and legacy_path is CarryCurve
    cc = CarryCurve(NODES)
    assert not hasattr(cc, "to_dividend_yield")  # T5 / A18: the curve itself goes into div_yield
    view = carry_curve_view(cc, FlatRateCurve(0.03))  # the removed bridge, frozen
    assert cc.dividend_yield(1.3, FlatRateCurve(0.03)) == view.get_yield(1.3)
    assert cc.is_identically_zero() is False
    shifted = cc.adjusted(0.002)
    assert shifted.dividend_yield(1.3, FlatRateCurve(0.03)) == view.get_yield(1.3) + 0.002
    assert carry_curve_view(shifted, FlatRateCurve(0.03)).get_yield(1.3) == view.get_yield(1.3) + 0.002


# =========================================================================== AC4: adjusted / q_shift (A1)


def _dividend_cases():
    """(new carry object, rate curve, old 0.18 DividendYield with the same dividend view)."""
    r = ZeroCurve(RATE_PILLARS)
    cases = [
        (FlatDividendYield(0.021), r, ContinuousDividendYield(0.021)),
        (FlatDividendYield(0.0), r, NoDividend()),
        (DividendCurve(Q_TIMES, Q_YIELDS), r, TermStructureDividendYield(Q_TIMES, Q_YIELDS)),
    ]
    for rate in _rates():
        for tail in LEGACY_TAILS:
            cases.append((CarryCurve(NODES, extrapolation=tail), rate, _CarryImpliedDividendYield(_fcc(NODES, tail), rate)))
        cc = CarryCurve(NODES, interpolation=CurveInterpolation.CUBIC_ZERO)
        cases.append((cc, rate, CarryImpliedDividendYield(cc, rate)))
    return cases


@pytest.mark.parametrize("s", [0.0013, -0.02])
def test_adjusted_is_the_parallel_shift_wrapper_bitwise(s):
    for new, r, old in _dividend_cases():
        adj = new.adjusted(s)
        assert type(adj) is type(new) and adj.q_shift == s
        wrapped = ParallelShiftDividendYield(old, s)
        for t in POS:
            assert adj.dividend_yield(t, r) == wrapped.get_yield(t)
            expected_carry = (
                float(r.get_rate(t)) - wrapped.get_yield(t)
                if new.input_kind is CarryInput.DIVIDEND
                else new.carry_yield(t, r) - s
            )
            assert adj.carry_yield(t, r) == expected_carry
        arr = np.array(POS)
        assert _same(adj.dividend_yield(arr, r), np.array([wrapped.get_yield(t) for t in POS]))
        assert new.adjusted(0.0).dividend_yield(1.1, r) == new.dividend_yield(1.1, r)
        assert new.adjusted(s).adjusted(0.001).q_shift == s + 0.001
    fc = FlatCarryYield(0.01).adjusted(s)
    assert fc.carry_yield(2.0) == 0.01 - s and fc.dividend_yield(2.0, FlatRateCurve(0.03)) == (0.03 - 0.01) + s
    with pytest.raises(ValidationError):
        FlatDividendYield(0.01).adjusted(float("nan"))


@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_carry_curve_parallel_shifted_per_config(scheme, tail):
    cc = CarryCurve(NODES, interpolation=scheme, extrapolation=tail, valuation_date=datetime(2026, 11, 30))
    s = 0.004
    sh = cc.parallel_shifted(s)
    assert type(sh) is CarryCurve and sh.valuation_date == cc.valuation_date
    for r in _rates():
        if _legacy_config(scheme, tail):
            # the 0.18 ForwardCarryCurve view inherited the ParallelShiftDividendYield wrapper (A4: it wins)
            assert sh.q_shift == s and sh.nodes == cc.nodes
            ref = ParallelShiftDividendYield(_CarryImpliedDividendYield(_fcc(NODES, tail), r), s)
        else:
            ref = CarryImpliedDividendYield(cc, r).parallel_shifted(s)
            if tail is CarryExtrapolation.ZERO_FORWARD_CARRY:
                assert sh.q_shift == s and sh.nodes == cc.nodes
            else:
                assert sh.q_shift == 0.0 and sh.nodes == ref.carry_curve.nodes
        for t in POS:
            assert sh.dividend_yield(t, r) == ref.get_yield(t)


# =========================================================================== AC4: pillar / node ops (A10/A11)


def test_dividend_curve_pillar_bumped_is_the_node_bump_bitwise():
    dc = DividendCurve(Q_TIMES, Q_YIELDS)
    old = TermStructureDividendYield(Q_TIMES, Q_YIELDS)
    for i, t_i in enumerate(Q_TIMES):
        for h in (0.0001, -0.003):
            new = dc.pillar_bumped(t_i, h)
            ref = bump_term_yield_node(old, i, h)
            assert list(new.yields) == list(ref.yields)
            for t in GRID:
                assert new.dividend_yield(t) == ref.get_yield(t)
    with pytest.raises(ValidationError):
        dc.pillar_bumped(0.3, 0.001)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_carry_curve_pillar_bumped_is_the_rho_q_node_bump_bitwise(scheme):
    cc = CarryCurve(NODES, interpolation=scheme)
    for i, (t_i, b_i) in enumerate(NODES):
        for h in (0.0001, -0.0001):
            new = cc.pillar_bumped(t_i, h)
            moved = list(NODES)
            moved[i] = (t_i, b_i - h * t_i)  # carry_curve_buckets.curve_with(i, b_i -/+ q_bump * t_i)
            assert new.nodes == cc.with_nodes(moved).nodes
    with pytest.raises(ValidationError):
        cc.pillar_bumped(0.3, 0.001)


def test_flat_classes_have_no_pillars():
    for flat in (FlatDividendYield(0.01), FlatCarryYield(0.01)):
        with pytest.raises(ValidationError, match="with_knots"):
            flat.pillar_bumped(1.0, 0.001)


def test_node_ops():
    dc = DividendCurve(Q_TIMES, Q_YIELDS, extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert dc.node_values == tuple(Q_YIELDS)
    new = dc.with_node_values([0.0] * 5)
    assert new.node_values == (0.0,) * 5 and new.extrapolation is dc.extrapolation
    with pytest.raises(ValidationError):
        dc.with_node_values([0.0] * 4)
    ins = dc.with_pillar_inserted(0.75, 0.026)
    assert list(ins.times) == [0.25, 0.5, 0.75, 1.0, 2.0, 5.0] and ins.yields[2] == 0.026
    with pytest.raises(ValidationError):
        dc.with_pillar_inserted(1.0, 0.0)
    cc = CarryCurve(NODES)
    assert cc.node_values == tuple(b for _, b in NODES)
    assert cc.with_node_values([0.0] * 5).nodes == [(t, 0.0) for t, _ in NODES]
    assert cc.with_pillar_inserted(3.0, -0.013).tenors == [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    with pytest.raises(ValidationError):
        cc.with_pillar_inserted(0.5, 0.0)
    with pytest.raises(ValidationError):
        cc.with_node_values([0.0])


KNOT_SETS = [[0.1], [0.75, 1.5], [3.0], [7.0], [0.1, 0.75, 3.0, 7.0], [0.5, 1.0]]


def _knot_allowed(scheme, tail, knots, last, penultimate):
    if scheme is CurveInterpolation.LINEAR_ZERO:
        if tail is CarryExtrapolation.FLAT_FORWARD_CARRY and max(knots) > penultimate:
            return False
        if tail is CarryExtrapolation.ZERO_FORWARD_CARRY and max(knots) > last:
            return False
    return True


@pytest.mark.parametrize("knots", KNOT_SETS)
@pytest.mark.parametrize("tail", TAILS)
@pytest.mark.parametrize("scheme", [CurveInterpolation.LINEAR_ZERO, CurveInterpolation.LOG_LINEAR_DF])
def test_with_knots_preserves_level_and_cumulative_linear_curves(scheme, tail, knots):
    dc = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=scheme, extrapolation=tail)
    cc = CarryCurve(NODES, interpolation=scheme, extrapolation=tail)
    grid = np.linspace(0.01, 12.0, 400)
    for curve, last, pen in [(dc, Q_TIMES[-1], Q_TIMES[-2]), (cc, NODES[-1][0], NODES[-2][0])]:
        if not _knot_allowed(scheme, tail, knots, last, pen):
            with pytest.raises(ValidationError):
                curve.with_knots(knots)
            continue
        new = curve.with_knots(knots)
        assert type(new) is type(curve) and new.interpolation is scheme and new.extrapolation is tail
        if curve is dc:
            diff = np.max(np.abs((new.dividend_yield(grid) - dc.dividend_yield(grid)) * grid))
        else:
            diff = np.max(np.abs(new.carry(grid) - cc.carry(grid)))
        assert diff <= 2.0e-16, diff  # measured max 7.5e-17 (T3 report, T3-measure.py)
    assert dc.with_knots(Q_TIMES[:2]) is dc


@pytest.mark.parametrize("scheme", [CurveInterpolation.CUBIC_ZERO, CurveInterpolation.LOG_CUBIC_DF])
def test_with_knots_refuses_cubic(scheme):
    with pytest.raises(ValidationError, match=scheme.value):
        DividendCurve(Q_TIMES, Q_YIELDS, interpolation=scheme).with_knots([0.75])
    with pytest.raises(ValidationError, match=scheme.value):
        CarryCurve(NODES, interpolation=scheme).with_knots([0.75])


@pytest.mark.parametrize("q", [0.02, -0.013, 0.3333333333333333, 0.0])
def test_flat_with_knots(q):
    flat = FlatDividendYield(q).adjusted(0.001)
    dc = flat.with_knots([0.5, 2.0, 1.0])
    assert type(dc) is DividendCurve and list(dc.times) == [0.5, 1.0, 2.0] and dc.q_shift == 0.001
    assert dc.interpolation is CurveInterpolation.LINEAR_ZERO
    for t in GRID:
        assert dc.dividend_yield(t) == flat.dividend_yield(t)  # bitwise flat (default config)
    with pytest.raises(ValidationError):
        FlatDividendYield(q).with_knots([1.0])  # a DividendCurve needs two pillars
    fc = FlatCarryYield(q)
    cc = fc.with_knots([0.5, 2.0])
    assert type(cc) is CarryCurve and cc.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD
    r = ZeroCurve(RATE_PILLARS)
    for t in GRID:
        assert cc.carry_yield(t) == fc.carry_yield(t)  # carry view bitwise
    for t in POS:
        assert cc.dividend_yield(t, r) == pytest.approx(fc.dividend_yield(t, r), abs=1e-16)


# =========================================================================== AC4: forward-bucket bump (A9 / D11)

BUCKETS = [(0.0, 0.5), (0.5, 1.5), (1.0, 2.0), (0.3, 0.4), (3.0, 7.0)]


def _cum_dividend(curve, t, r=None):
    return curve.dividend_yield(t, r) * t


@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("bump", [0.01, -0.025])
def test_forward_bucket_bump_adds_bump_inside_and_nothing_outside(bucket, bump):
    start, end = bucket
    r = ZeroCurve(RATE_PILLARS)
    for tail in TAILS:
        dc = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=CurveInterpolation.LOG_LINEAR_DF, extrapolation=tail)
        cc = CarryCurve(NODES, extrapolation=tail)
        for curve, rate in [(dc, None), (cc, r)]:
            new = curve.forward_bucket_bumped(start, end, bump)
            last = max(new.times[-1] if curve is dc else new.tenors[-1], end)
            grid = np.linspace(1e-3, last, 300)
            delta = _cum_dividend(new, grid, rate) - _cum_dividend(curve, grid, rate)
            expected = bump * np.clip(grid - start, 0.0, end - start)
            assert np.max(np.abs(delta - expected)) <= 5e-16  # measured max 5.9e-17 (T3-measure.py)
            if curve is cc:
                db = new.carry(grid) - cc.carry(grid)
                assert np.max(np.abs(db + expected)) <= 5e-16


def test_forward_bucket_bump_refuses_non_cumulative_linear_schemes():
    with pytest.raises(ValidationError, match="linear_zero"):
        DividendCurve(Q_TIMES, Q_YIELDS).forward_bucket_bumped(0.5, 1.0, 0.01)
    with pytest.raises(ValidationError, match="cubic_zero"):
        CarryCurve(NODES, interpolation=CurveInterpolation.CUBIC_ZERO).forward_bucket_bumped(0.5, 1.0, 0.01)
    dc = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=CurveInterpolation.LOG_LINEAR_DF)
    for start, end in [(-0.1, 1.0), (1.0, 1.0), (2.0, 1.0)]:
        with pytest.raises(ValidationError):
            dc.forward_bucket_bumped(start, end, 0.01)
    with pytest.raises(ValidationError):
        dc.forward_bucket_bumped(0.5, 1.0, float("inf"))


@pytest.mark.parametrize("bucket", [(0.5, 1.0), (0.0, 0.75), (2.0, 3.0)])
def test_flat_forward_bucket_bump(bucket):
    start, end = bucket
    q, h = 0.018, 0.007
    new = FlatDividendYield(q).forward_bucket_bumped(start, end, h, horizon=4.0)
    assert type(new) is DividendCurve and new.interpolation is CurveInterpolation.LOG_LINEAR_DF
    assert new.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY
    grid = np.linspace(1e-3, 4.0, 200)
    expected = q * grid + h * np.clip(grid - start, 0.0, end - start)
    assert np.max(np.abs(new.dividend_yield(grid) * grid - expected)) <= 2e-16  # measured 1.4e-17
    fc = FlatCarryYield(0.01).forward_bucket_bumped(start, end, h, horizon=4.0)
    assert type(fc) is CarryCurve
    assert np.max(np.abs(fc.carry(grid) - (0.01 * grid - h * np.clip(grid - start, 0.0, end - start)))) <= 2e-16
    with pytest.raises(ValidationError, match="horizon"):
        FlatDividendYield(q).forward_bucket_bumped(0.0, 1.0, h)


# =========================================================================== AC4: rolled (A13)

DTS = [0.0, 1.0 / 365.0, 0.1, 0.6, -0.05]


@pytest.mark.parametrize("dt", DTS)
def test_rolled_dividend_input_is_intraday_shifted_dividend_bitwise(dt):
    pairs = [
        (FlatDividendYield(0.021), ContinuousDividendYield(0.021)),
        (DividendCurve(Q_TIMES, Q_YIELDS), TermStructureDividendYield(Q_TIMES, Q_YIELDS)),
        (FlatDividendYield(0.021).adjusted(0.002), ParallelShiftDividendYield(ContinuousDividendYield(0.021), 0.002)),
    ]
    for new, old in pairs:
        rolled, ref = new.rolled(dt), ShiftedDividendYield(old, dt)
        assert isinstance(rolled, Carry) and rolled.input_kind is CarryInput.DIVIDEND
        for t in GRID + [-0.2]:
            assert rolled.dividend_yield(t) == ref.get_yield(t)
        arr = np.array(GRID)
        assert _same(rolled.dividend_yield(arr), np.array([ref.get_yield(t) for t in GRID]))
        sh, ref_sh = rolled.parallel_shifted(0.003), ref.parallel_shifted(0.003)
        for t in GRID:
            if new.q_shift == 0.0:
                assert sh.dividend_yield(t) == ref_sh.get_yield(t)
            else:
                # one accumulated q_shift vs two nested wrappers: rounding (T1 concern 2, same rule)
                assert sh.dividend_yield(t) == pytest.approx(ref_sh.get_yield(t), abs=1e-15 / max(t, 1e-6))


@pytest.mark.parametrize("dt", [1.0 / 365.0, 0.1, 0.6])
def test_rolled_carry_input_rolls_rate_and_carry_consistently(dt):
    """Identity: with the env's rate rolled too (r' = r.rolled(dt)), q'(t) t = C(t + dt) - C(dt) where
    C(x) = q(x) x is the unrolled dividend cumulative, and b'(t) t = K(t + dt) - K(dt) with K(x) = b(x) x."""
    r = ZeroCurve(RATE_PILLARS)
    for base in (CarryCurve(NODES), CarryCurve(NODES, interpolation=CurveInterpolation.CUBIC_ZERO), FlatCarryYield(0.01)):
        rolled = base.rolled(dt)
        assert rolled.input_kind is CarryInput.CARRY
        rr = r.rolled(dt)
        for t in [0.05, 0.3, 1.0, 2.5, 7.0]:
            c = base.dividend_yield(t + dt, r) * (t + dt) - base.dividend_yield(dt, r) * dt
            assert rolled.dividend_yield(t, rr) * t == pytest.approx(c, abs=2e-15)
            k = base.carry_yield(t + dt) * (t + dt) - base.carry_yield(dt) * dt
            assert rolled.carry_yield(t) * t == pytest.approx(k, abs=1e-15)


# =========================================================================== AC4: carry stresses


@pytest.mark.parametrize(
    "op,old_cls,args",
    [
        ("tail_stressed", TailStressedDividendYield, (5.0, 0.012)),
        ("tail_stressed", TailStressedDividendYield, (0.5, -0.03)),
        ("shape_stressed", ShapeStressedDividendYield, (0.0, 0.5, 0.002)),
        ("shape_stressed", ShapeStressedDividendYield, (1.0, 2.0, -0.004)),
    ],
)
def test_carry_stresses_are_the_replay_formulas_bitwise(op, old_cls, args):
    for new_base, r, old_base in _dividend_cases():
        new = getattr(new_base, op)(*args)
        old = old_cls(old_base, *args)
        assert new.input_kind is new_base.input_kind and isinstance(new, Carry)
        scalars = POS if new_base.input_kind is CarryInput.CARRY else GRID
        for t in scalars:
            assert _same(new.dividend_yield(t, r), old.get_yield(t))
        arr = np.array(GRID).reshape(3, 5)
        assert _same(new.dividend_yield(arr, r), old.get_yield(arr))
        sh = new.parallel_shifted(0.001)
        assert sh.q_shift == 0.001
        for t in POS:
            assert sh.dividend_yield(t, r) == ParallelShiftDividendYield(old, 0.001).get_yield(t)
            assert new.carry_yield(t, r) == pytest.approx(float(r.get_rate(t)) - new.dividend_yield(t, r), abs=1e-15)


def test_carry_stress_validation_matches_replay():
    base, old_base = FlatDividendYield(0.01), ContinuousDividendYield(0.01)
    for op, old_cls, args in [
        ("tail_stressed", TailStressedDividendYield, (0.0, 0.01)),
        ("tail_stressed", TailStressedDividendYield, (1.0, float("nan"))),
        ("shape_stressed", ShapeStressedDividendYield, (-0.1, 1.0, 0.01)),
        ("shape_stressed", ShapeStressedDividendYield, (1.0, 1.0, 0.01)),
        ("shape_stressed", ShapeStressedDividendYield, (0.0, 1.0, float("inf"))),
    ]:
        with pytest.raises(ValidationError) as new_err:
            getattr(base, op)(*args)
        with pytest.raises(ValidationError) as old_err:
            old_cls(old_base, *args)
        assert str(new_err.value) == str(old_err.value)


# =========================================================================== AC4 / A5: dividend_held and carry_invariant


def test_dividend_held_and_carry_invariant():
    r_base = ZeroCurve(RATE_PILLARS)
    # the frozen 0.18 LinearRateCurve stays here as a scalar-only rate double (the branch below)
    r_bumps = [r_base.pillar_bumped(1.0, 0.0001), FlatRateCurve(0.05), LinearRateCurve(RATE_PILLARS),
               ZeroCurve(RATE_PILLARS, CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)]
    for new_base, r, old_base in _dividend_cases():
        held = new_base.dividend_held(r_base)
        inv = new_base.carry_invariant(r_base)
        assert held.input_kind is CarryInput.DIVIDEND and inv.input_kind is CarryInput.CARRY
        for rb in r_bumps:
            for t in POS:
                assert held.dividend_yield(t, rb) == new_base.dividend_yield(t, r_base)
                expected = new_base.dividend_yield(t, r_base) + (rb.get_rate(t) - r_base.get_rate(t))
                assert inv.dividend_yield(t, rb) == expected
                assert inv.carry_yield(t, rb) == new_base.carry_yield(t, r_base)
            if new_base.input_kind is CarryInput.DIVIDEND:
                ref = CarryInvariantDividendYield(old_base, r_base, rb)
                for t in POS:
                    assert inv.dividend_yield(t, rb) == ref.get_yield(t)
                arr = np.array(POS)
                if isinstance(rb, LinearRateCurve):
                    # the legacy pillar class is scalar-only: the 0.18 class raised ValueError on an array (callers
                    # then looped per point); since the T5 ruling the composite loops itself -- the same values
                    with pytest.raises(ValueError):
                        ref.get_yield(arr)
                    assert _same(inv.dividend_yield(arr, rb), np.array([ref.get_yield(t) for t in POS]))
                else:
                    assert _same(inv.dividend_yield(arr, rb), ref.get_yield(arr))
    with pytest.raises(ValidationError):
        FlatDividendYield(0.01).carry_invariant(r_base).dividend_yield(1.0, None)


# =========================================================================== A2: trading clock


ANCHOR = datetime(2026, 2, 9)


def _maps():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    m = BusinessTimeMap(TradingClock(cal, 244), ANCHOR, datetime(2027, 6, 9))
    return m, m.re_anchored(ANCHOR), m.re_anchored(datetime(2026, 2, 10))


U_GRID = [0.0, 1.0 / 244.0, 0.05, 0.3, 0.77, 1.1]


def _legacy_clock_yield(old, time_map, u: float) -> float:
    """The pre-0.19.0 wrapper's ``get_yield`` over an old dividend class: ``q_cal(c) c / u``, 0 at ``u <= 0``."""
    u = float(u)
    if u <= 0.0:
        return 0.0
    c = float(time_map.to_calendar(u))
    return old.get_yield(c) * c / u


def test_trading_clock_dividend_input_inner_is_todays_wrapper_bitwise():
    m, _, _ = _maps()
    for new, old in [(FlatDividendYield(0.017), ContinuousDividendYield(0.017)),
                     (DividendCurve(Q_TIMES, Q_YIELDS), TermStructureDividendYield(Q_TIMES, Q_YIELDS))]:
        w_new = TradingClockDividendYield(new, m)
        assert w_new.input_kind is CarryInput.DIVIDEND and isinstance(w_new, Carry)
        assert not hasattr(w_new, "get_yield")  # T5: no rate-free reader on the carry family
        for u in U_GRID:
            assert w_new.dividend_yield(u, None) == _legacy_clock_yield(old, m, u)
        assert w_new.parallel_shifted(0.001).inner == new.parallel_shifted(0.001)


def test_trading_clock_carry_input_reads_the_calendar_rate_under_the_same_map():
    m, same, other = _maps()
    r_cal = ZeroCurve(RATE_PILLARS)
    cc = CarryCurve(NODES)
    w = TradingClockDividendYield(cc, m)
    assert w.input_kind is CarryInput.CARRY
    for rate_wrapper in (TradingClockRateCurve(r_cal, m), TradingClockRateCurve(r_cal, same)):
        for u in U_GRID:
            if u <= 0.0:
                assert w.dividend_yield(u, rate_wrapper) == 0.0
                continue
            c = float(m.to_calendar(u))
            assert w.dividend_yield(u, rate_wrapper) == cc.dividend_yield(c, r_cal) * c / u
            assert w.carry_yield(u, rate_wrapper) == cc.carry_yield(c) * c / u
    with pytest.raises(ValidationError, match="trading-clock rate"):
        w.dividend_yield(0.3, r_cal)  # an unwrapped rate next to a wrapped carry (A2)
    with pytest.raises(ValidationError, match="same time map"):
        w.dividend_yield(0.3, TradingClockRateCurve(r_cal, other))
    with pytest.raises(ValidationError):
        w.dividend_yield(0.3)  # a carry-input inner needs the rate wrapper
    with pytest.raises(ValidationError):
        TradingClockDividendYield(object(), m)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TradingClockDividendYield(ContinuousDividendYield(0.01), m)  # type: ignore[arg-type]  # not a Carry
    wd = TradingClockDividendYield(FlatDividendYield(0.01), m)
    # CP2: a dividend-input inner next to a native rate (legal on BUSINESS_DAYS: TRADING_YEAR or exact zero) has
    # the carry view r(u) - q_td(u); the A2 refusal is for a carry-input inner only
    assert wd.carry_yield(0.3, r_cal) == r_cal.get_rate(0.3) - wd.dividend_yield(0.3)
    assert wd.carry_yield(0.3, TradingClockRateCurve(r_cal, m)) == pytest.approx(
        TradingClockRateCurve(r_cal, m).get_rate(0.3) - wd.dividend_yield(0.3), abs=1e-15)


# =========================================================================== AC5: capabilities per class (A3)


def test_capabilities_per_class():
    # 0.19.0 (T7): the 0.18 LogLinear / Linear rate classes are their ZeroCurve FLAT_ZERO_RATE configurations (C5)
    z_ll = ZeroCurve(RATE_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)
    flat_r, ll = FlatRateCurve(0.02), z_ll
    lin = ZeroCurve(RATE_PILLARS, CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE)
    pillar_t = tuple(t for t, _ in RATE_PILLARS)
    node_t = tuple(t for t, _ in NODES)

    assert FlatDividendYield(0.01).dividend_law(None) == CumulativeLaw((), 1)
    assert FlatDividendYield(0.01).adjusted(0.002).dividend_law(None) == CumulativeLaw((), 1)
    assert FlatDividendYield(0.01).knots() == ()

    class _Sub(FlatDividendYield):
        pass

    assert _Sub(0.01).dividend_law(None) is None
    dc = DividendCurve(Q_TIMES, Q_YIELDS)
    assert dc.dividend_law(None) == CumulativeLaw(tuple(Q_TIMES), 2) and dc.knots() == tuple(Q_TIMES)
    assert dc.adjusted(0.01).dividend_law(None) == CumulativeLaw(tuple(Q_TIMES), 2)
    # LOG_LINEAR_DF (piecewise-constant forward dividend) declares degree 1 under every tail (owner's option A after
    # the external pricer cross-check); LINEAR_ZERO off the default tail is degree 2 and the splines 3 / 4: none
    for tail in CarryExtrapolation:
        dll = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=CurveInterpolation.LOG_LINEAR_DF, extrapolation=tail)
        assert dll.dividend_law(None) == CumulativeLaw(tuple(Q_TIMES), 1) and dll.knots() == tuple(Q_TIMES)
        assert dll.adjusted(0.01).dividend_law(None) == CumulativeLaw(tuple(Q_TIMES), 1)
    for scheme in SCHEMES:
        for tail in CarryExtrapolation:
            if scheme is not CurveInterpolation.LOG_LINEAR_DF and (scheme, tail) != (
                    CurveInterpolation.LINEAR_ZERO, CarryExtrapolation.FLAT_CARRY_YIELD):
                assert DividendCurve(Q_TIMES, Q_YIELDS, interpolation=scheme,
                                     extrapolation=tail).dividend_law(None) is None, (scheme, tail)

    fc = FlatCarryYield(0.01)
    assert fc.dividend_law(flat_r) == CumulativeLaw((), 1)
    assert fc.dividend_law(ll) == CumulativeLaw(pillar_t, 1)
    assert fc.dividend_law(lin) is None and fc.dividend_law(None) is None and fc.knots() == ()

    for tail in LEGACY_TAILS:
        cc = CarryCurve(NODES, extrapolation=tail)
        assert cc.knots() == node_t
        assert cc.dividend_law(flat_r) == CumulativeLaw(node_t, 1)
        union = tuple(sorted(set(node_t) | set(pillar_t)))
        assert cc.dividend_law(ll) == CumulativeLaw(union, 1)
        assert cc.dividend_law(ll.adjusted(0.001)) == CumulativeLaw(union, 1)   # was the 0.18 shift wrapper
        assert cc.dividend_law(z_ll) == CumulativeLaw(union, 1)
        assert cc.dividend_law(lin) is None
        # the default ZeroCurve (LOG_LINEAR_DF + FLAT_FORWARD_RATE) declares degree 1 too; a spline does not
        assert cc.dividend_law(ZeroCurve(RATE_PILLARS)) == CumulativeLaw(union, 1)
        assert cc.dividend_law(ZeroCurve(RATE_PILLARS, CurveInterpolation.CUBIC_ZERO)) is None
        assert cc.dividend_law(ll.rolled(0.1)) is None
        assert cc.adjusted(0.001).dividend_law(flat_r) == CumulativeLaw(node_t, 1)
    for scheme in SCHEMES:
        cc = CarryCurve(NODES, interpolation=scheme, extrapolation=CarryExtrapolation.FLAT_CARRY_YIELD)
        assert cc.knots() == node_t
        if scheme is CurveInterpolation.LOG_LINEAR_DF:
            # B = b_n T beyond the last node: degree 1 too (owner's option A); read under a degree-1 rate only
            assert cc._carry_law() == CumulativeLaw(node_t, 1)
            assert cc.dividend_law(flat_r) == CumulativeLaw(node_t, 1)
            assert cc.dividend_law(ll) == CumulativeLaw(tuple(sorted(set(node_t) | set(pillar_t))), 1)
            assert cc.dividend_law(lin) is None
        else:
            assert cc.dividend_law(flat_r) is None   # LINEAR_ZERO: degree 2; the splines 3 / 4

    rolled = dc.rolled(0.3)
    assert rolled.dividend_law(None) == CumulativeLaw(tuple(t - 0.3 for t in Q_TIMES if t > 0.3), 2)
    assert rolled.knots() == tuple(t - 0.3 for t in Q_TIMES if t > 0.3)
    assert CarryCurve(NODES).rolled(0.3).dividend_law(flat_r) == CumulativeLaw(
        tuple(t - 0.3 for t in node_t if t > 0.3), 1)
    for stressed in (dc.tail_stressed(5.0, 0.01), dc.shape_stressed(0.0, 1.0, 0.001)):
        assert stressed.dividend_law(None) is None and stressed.knots() == ()
    held = CarryCurve(NODES).dividend_held(ll)
    assert held.dividend_law(lin) == CarryCurve(NODES).dividend_law(ll)
    assert FlatDividendYield(0.01).dividend_held(ll).dividend_law(None) == CumulativeLaw((), 1)
    inv = FlatDividendYield(0.01).carry_invariant(ll)
    # T5 ruling: under its base rate it IS the base's view (the base's law); under any other rate none (0.18)
    assert inv.dividend_law(ll) == CumulativeLaw((), 1) and inv.knots() == ()
    assert inv.dividend_law(lin) is None
    m, _, _ = _maps()
    w = TradingClockDividendYield(FlatDividendYield(0.01), m)
    assert w.dividend_law(None) is None and w.knots() == ()


def _chord_gap(cumulative, knots, beyond=3.0):
    """Max |C - chord| over every piece between ``0``, the ``knots`` and ``beyond`` x the last knot."""
    edges = [0.0] + sorted(float(t) for t in knots if t > 0.0)
    edges.append(beyond * edges[-1] + 1.0)
    gap = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        ts = np.linspace(a, b, 17)
        y = np.array([cumulative(t) for t in ts])
        gap = max(gap, float(np.max(np.abs(y - (y[0] + (y[-1] - y[0]) * (ts - a) / (b - a))))))
    return gap


def _dividend_cumulative(div):
    return lambda t: float(div.dividend_yield(t, None)) * t if t > 0.0 else 0.0


def _carry_cumulative(curve):
    return lambda t: float(curve.carry_yield(t, None)) * t if t > 0.0 else 0.0


def _declared_degree_one_carries():
    """(object, its cumulative) for every LOG_LINEAR_DF configuration and what the bump operations return."""
    ll = CurveInterpolation.LOG_LINEAR_DF
    out = {}
    for tail in CarryExtrapolation:
        dc = DividendCurve(Q_TIMES, Q_YIELDS, interpolation=ll, extrapolation=tail)
        cc = CarryCurve(NODES, ll, tail)
        out[f"dividend_{tail.value}"] = (dc, _dividend_cumulative)
        out[f"dividend_{tail.value}_q_shift"] = (dc.adjusted(0.003), _dividend_cumulative)
        out[f"dividend_{tail.value}_with_knots"] = (dc.with_knots([0.75, 3.0]), _dividend_cumulative)
        out[f"dividend_{tail.value}_forward_bucket"] = (dc.forward_bucket_bumped(0.3, 0.8, 1e-4), _dividend_cumulative)
        out[f"dividend_{tail.value}_pillar_bumped"] = (dc.pillar_bumped(0.5, 1e-4), _dividend_cumulative)
        out[f"dividend_{tail.value}_rolled"] = (dc.rolled(0.6), _dividend_cumulative)
        out[f"carry_{tail.value}"] = (cc, _carry_cumulative)
        out[f"carry_{tail.value}_forward_bucket"] = (cc.forward_bucket_bumped(0.3, 0.8, 1e-4), _carry_cumulative)
        out[f"carry_{tail.value}_rolled"] = (cc.rolled(0.3), _carry_cumulative)
    # the forward-bucket rho-q form of a flat dividend, and its bumped legs (both legs price on it)
    form = FlatDividendYield(0.01).with_knots([1 / 12, 0.25, 0.5, 1.0], CurveInterpolation.LOG_LINEAR_DF,
                                              CarryExtrapolation.FLAT_FORWARD_CARRY)
    out["flat_forward_bucket_form"] = (form, _dividend_cumulative)
    out["flat_forward_bucket_bumped"] = (form.forward_bucket_bumped(0.5, 1.0, 1e-4), _dividend_cumulative)
    out["flat_forward_bucket_bumped_horizon"] = (
        FlatDividendYield(0.01).forward_bucket_bumped(0.25, 0.5, 1e-4, horizon=1.0), _dividend_cumulative)
    return out


@pytest.mark.parametrize("name", list(_declared_degree_one_carries()))
def test_log_linear_carry_laws_are_exact_inside_and_beyond_the_pillars(name):
    """Every LOG_LINEAR_DF dividend / carry curve declares degree 1 on its pillars and IS that law: the cumulative
    (q T, resp. B) is the chord between consecutive knots (``0`` implicit) and one straight line beyond the last."""
    obj, cumulative = _declared_degree_one_carries()[name]
    law = obj.dividend_law(None) if name.startswith(("dividend", "flat")) else obj._carry_law()
    assert law is not None and law.degree == 1 and tuple(law.knots) == tuple(obj.knots())
    assert _chord_gap(cumulative(obj), law.knots) < 1e-14
    # the same check sees a law that is NOT linear between the pillars (LINEAR_ZERO: q T quadratic)
    control = DividendCurve(Q_TIMES, Q_YIELDS, extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)
    assert control.dividend_law(None) is None and _chord_gap(_dividend_cumulative(control), Q_TIMES) > 1e-5


def test_operations_return_params_carry_objects():
    r = FlatRateCurve(0.02)
    objs = [FlatDividendYield(0.01), DividendCurve(Q_TIMES, Q_YIELDS), FlatCarryYield(0.01), CarryCurve(NODES)]
    for obj in objs:
        for out in (obj.parallel_shifted(0.001), obj.adjusted(0.001), obj.rolled(0.1),
                    obj.tail_stressed(5.0, 0.01), obj.shape_stressed(0.0, 1.0, 0.001),
                    obj.dividend_held(r), obj.carry_invariant(r)):
            assert isinstance(out, Carry)
            assert type(out).__module__.startswith("quantark.param.carry")
            for t in (0.5, 2.0):
                assert math.isfinite(out.dividend_yield(t, r)) and math.isfinite(out.carry_yield(t, r))
        assert dataclasses.is_dataclass(obj) or isinstance(obj, (CarryCurve, FlatCarryYield))


# =========================================================================== T5 ruling: futures builders


def _futures_rates():
    # the third is the 0.18 LogLinearRateCurve's ZeroCurve configuration (C5)
    return [FlatRateCurve(0.03), ZeroCurve(RATE_PILLARS),
            ZeroCurve(RATE_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE)]


def test_futures_builder_is_the_0_18_q_curve_bitwise_at_its_build_rate():
    # between pillars, at pillars, before the first and beyond the last contract; scalar and array
    grid = [0.01, 0.08, 0.1, 0.25, 0.3, 0.5, 0.6, 0.75, 1.0, 2.5]
    for r in _futures_rates():
        new = _futures_curve().to_dividend_yield_curve(r)
        old = futures_dividend_curve(_futures_curve(), r)
        assert new.input_kind is CarryInput.CARRY
        for t in grid:
            assert new.dividend_yield(t, r) == old.get_yield(t)
        assert _same(new.dividend_yield(np.array(grid), r), old.get_yield(np.array(grid)))


def test_futures_builder_holds_the_forward_under_a_rate_bump():
    for r in _futures_rates():
        new = _futures_curve().to_dividend_yield_curve(r)
        bumped = r.parallel_shifted(1e-4)
        for t in (0.08, 0.3, 0.75, 2.5):
            # q(T) moves by r'(T) - r(T): (r - q) T, the log-forward, is held
            assert new.dividend_yield(t, bumped) == new.dividend_yield(t, r) + (bumped.get_rate(t) - r.get_rate(t))
            assert new.carry_yield(t, bumped) == new.carry_yield(t, r)


def test_futures_node_bump_is_the_0_18_node_bump_bitwise():
    from quantark.asset.equity.market.index_futures_curve import bump_term_yield_node as live_bump

    for r in _futures_rates():
        new = _futures_curve().to_dividend_yield_curve(r)
        old = futures_dividend_curve(_futures_curve(), r)
        for i in range(4):
            for h in (1e-3, -1e-3):
                b_new, b_old = live_bump(new, i, h), bump_term_yield_node(old, i, h)
                assert b_new.base_rate_curve is r and b_new.input_kind is CarryInput.CARRY
                for t in (0.05, 0.08, 0.2, 0.5, 0.75, 1.5):
                    assert b_new.dividend_yield(t, r) == b_old.get_yield(t)


def test_futures_built_curve_exposes_its_q_nodes_and_rewraps_node_edits():
    r = ZeroCurve(RATE_PILLARS)
    new = _futures_curve().to_dividend_yield_curve(r)
    old = futures_dividend_curve(_futures_curve(), r)
    assert list(new.times) == list(old.times) and list(new.yields) == list(old.yields)
    moved = new.with_node_values([max(0.0, y - 0.01) for y in new.yields])
    ref = TermStructureDividendYield(list(old.times), [max(0.0, y - 0.01) for y in old.yields])
    assert moved.base_rate_curve is r
    for t in (0.05, 0.3, 0.9):
        assert moved.dividend_yield(t, r) == ref.get_yield(t)
    with pytest.raises(AttributeError):
        FlatDividendYield(0.01).carry_invariant(r).times  # a flat base has no pillars to expose


def test_carry_invariant_capabilities_follow_the_base_at_the_build_rate_only():
    import copy

    from quantark.param import capabilities as cap

    r = ZeroCurve(RATE_PILLARS)
    q = DividendCurve(Q_TIMES, Q_YIELDS)
    held = q.carry_invariant(r)
    # at the build rate (the same object, or a deep copy of it): the q curve's own answers
    for rate in (r, copy.deepcopy(r)):
        assert cap.dividend_law(held, rate) == q.dividend_law(r) == CumulativeLaw(tuple(Q_TIMES), 2)
        assert cap.dividend_knots(held, rate) == tuple(Q_TIMES)
    flat_held = FlatDividendYield(0.02).carry_invariant(FlatRateCurve(0.03))
    assert cap.dividend_law(flat_held, FlatRateCurve(0.03)) == CumulativeLaw((), 1)
    # under any other rate: the 0.18 carry-invariant answer (no law, no own knots; the rate's knots)
    bumped = r.parallel_shifted(1e-4)
    assert cap.dividend_law(held, bumped) is None
    assert cap.dividend_knots(held, bumped) == tuple(sorted(cap.rate_knots(bumped)))
    assert held.knots() == ()
