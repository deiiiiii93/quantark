"""``quantark.param.capabilities`` functions reproduce today's consumers on the old classes (T3, spec A3 / A14).

The engines move to these functions in T4. For every market configuration that
``continuous_ki_support.continuous_coefficient_model``, intraday's coefficient laws
(``_rate_law`` / ``_div_law`` / ``_vol_pillars_in_trading_time``) and QUAD V2's ``_validate_market``
see today, the expected answer is computed by CALLING that consumer code on the same input, so the
test proves equivalence rather than restating a table.

Where two consumers disagree today, one function cannot match both. Those configurations are listed in
``DIVERGENT`` with the side the function follows; the test pins the divergence itself, so it cannot grow
silently.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from quantark.asset.equity.engine.continuous_ki_support import continuous_coefficient_model
from quantark.asset.equity.engine.quad.v2.engine import AutocallableQuadEngineV2
from quantark.asset.equity.report.term_structure import BucketedDividendYield
from quantark.asset.equity.report.term_structure import ShiftedDividendYield as ReportShiftedDividendYield
from quantark.backtest.replay.carry_stress import ShapeStressedDividendYield, TailStressedDividendYield
from quantark.intraday.coefficients import _div_law, _rate_law, _vol_pillars_in_trading_time
from quantark.intraday.roll import ShiftedDividendYield, ShiftedRateCurve, ShiftedTradingVolSurface
from quantark.param import capabilities as cap
from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry import CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield
from quantark.param.curve.carry_curve import CarryImpliedDividendYield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.curve.zero_curve import AnchoredParallelShiftRateCurve, ZeroCurve
from quantark.param.div.dividend_yield import (
    CarryInvariantDividendYield,
    ContinuousDividendYield,
    NoDividend,
    ParallelShiftDividendYield,
    TermStructureDividendYield,
)
from quantark.param.div.forward_carry_curve import ForwardCarryCurve
from quantark.param.div.trading_clock_yield import TradingClockDividendYield
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation
from quantark.param.rrf.rate_curve import (
    CubicSplineRateCurve,
    FlatRateCurve,
    LinearRateCurve,
    LogLinearRateCurve,
    ParallelShiftRateCurve,
)
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.trading_clock_surface import TradingClockVolSurface
from quantark.param.vol.vol_surface import (
    FlatVolSurface,
    GridVolSurface,
    ParallelShiftVolSurface,
    TermStructureVolSurface,
)
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

P = [(0.25, 0.020), (1.0, 0.022), (2.0, 0.025), (5.0, 0.027), (10.0, 0.028)]
NODES = [(0.25, -0.0030), (0.5, -0.0050), (1.0, -0.0080), (2.0, -0.0120), (5.0, -0.0150)]
QT, QY = [0.25, 0.5, 1.0, 2.0, 5.0], [0.031, 0.028, 0.025, 0.027, 0.022]


def _map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return BusinessTimeMap(TradingClock(cal, 244), datetime(2026, 2, 9), datetime(2027, 6, 9))


MAP = _map()
FLAT_R = FlatRateCurve(0.02)
FLAT_V = FlatVolSurface(0.2)
TS_V = TermStructureVolSurface([0.5, 1.0, 2.0], [0.2, 0.22, 0.21])


def _rates():
    mono = ZeroCurve(P, CurveInterpolation.MONOTONE_CONVEX)
    return {
        "flat": FLAT_R,
        "flat_zero_shift": FLAT_R.adjusted(0.001),
        "loglinear": LogLinearRateCurve(P),
        "linear": LinearRateCurve(P),
        "cubic": CubicSplineRateCurve(P),
        "ps_loglinear": ParallelShiftRateCurve(LogLinearRateCurve(P), 0.001),
        "ps_ps_flat": ParallelShiftRateCurve(ParallelShiftRateCurve(FLAT_R, 0.001), -0.002),
        "ps_linear": ParallelShiftRateCurve(LinearRateCurve(P), 0.001),
        "zero_default": ZeroCurve(P),
        "zero_ll_fzr": ZeroCurve(P, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE),
        "zero_mono_shifted": mono.parallel_shifted(0.001),
        "anchored": AnchoredParallelShiftRateCurve(mono, 0.001, None),
        "trading_clock": TradingClockRateCurve(FLAT_R, MAP),
        "intraday_shifted_flat": ShiftedRateCurve(FLAT_R, 0.1),
        "intraday_shifted_loglinear": ShiftedRateCurve(LogLinearRateCurve(P), 0.3),
        "intraday_shifted_cubic": ShiftedRateCurve(CubicSplineRateCurve(P), 0.3),
    }


def _legacy_view(rate, tail=CarryExtrapolation.FLAT_FORWARD_CARRY):
    return ForwardCarryCurve(NODES, extrapolation=tail).to_dividend_yield(rate)


def _dividends():
    cont = ContinuousDividendYield(0.02)
    tsdy = TermStructureDividendYield(QT, QY)
    return {
        "none": None,
        "continuous": cont,
        "no_dividend": NoDividend(),
        "term_structure": tsdy,
        "ps_term_structure": ParallelShiftDividendYield(tsdy, 0.001),
        "ps_ps_continuous": ParallelShiftDividendYield(ParallelShiftDividendYield(cont, 0.001), 0.002),
        "legacy_view_flat": _legacy_view(FLAT_R),
        "legacy_view_flat_zfc": _legacy_view(FLAT_R, CarryExtrapolation.ZERO_FORWARD_CARRY),
        "legacy_view_loglinear": _legacy_view(LogLinearRateCurve(P)),
        "legacy_view_linear": _legacy_view(LinearRateCurve(P)),
        "legacy_view_ps_loglinear": _legacy_view(ParallelShiftRateCurve(LogLinearRateCurve(P), 0.001)),
        "legacy_view_zero_default": _legacy_view(ZeroCurve(P)),
        "legacy_view_cubic": _legacy_view(CubicSplineRateCurve(P)),
        "legacy_view_trading_clock": _legacy_view(TradingClockRateCurve(FLAT_R, MAP)),
        "ps_legacy_view_loglinear": ParallelShiftDividendYield(_legacy_view(LogLinearRateCurve(P)), 0.001),
        "carry_curve_view": CarryImpliedDividendYield(CarryCurve(NODES, CurveInterpolation.LINEAR_ZERO), FLAT_R),
        "carry_curve_view_default": CarryCurve(NODES).to_dividend_yield(FLAT_R),
        "carry_invariant": CarryInvariantDividendYield(cont, FLAT_R, FlatRateCurve(0.03)),
        "tail_stressed": TailStressedDividendYield(cont, 1.0, 0.01),
        "shape_stressed": ShapeStressedDividendYield(tsdy, 0.0, 1.0, 0.001),
        "trading_clock": TradingClockDividendYield(cont, MAP),
        "intraday_shifted_continuous": ShiftedDividendYield(cont, 0.1),
        "intraday_shifted_term_structure": ShiftedDividendYield(tsdy, 0.2),
        "report_shifted": ReportShiftedDividendYield(cont, 0.01),
        "report_bucketed": BucketedDividendYield(cont, 0.5, 1.0, 0.001),
    }


class _DeclaredDeterministic:
    """A non-family test double carrying the legacy QUAD V2 declaration."""

    quad_v2_deterministic_variance = True
    is_smile = False

    def get_vol(self, strike, time_to_maturity, spot=None):
        return 0.2


def _vols():
    grid = GridVolSurface([80.0, 100.0, 120.0], [0.5, 1.0], [[0.25, 0.2, 0.22], [0.24, 0.21, 0.23]])
    return {
        "flat": FLAT_V,
        "term_structure": TS_V,
        "ps_flat": ParallelShiftVolSurface(FLAT_V, 0.01),
        "ps_term_structure": ParallelShiftVolSurface(TS_V, 0.01),
        "ps_ps_flat": ParallelShiftVolSurface(ParallelShiftVolSurface(FLAT_V, 0.01), -0.02),
        "grid": grid,
        "trading_clock_flat": TradingClockVolSurface(FLAT_V, MAP),
        "trading_clock_term_structure": TradingClockVolSurface(TS_V, MAP),
        "intraday_shifted_flat": ShiftedTradingVolSurface(FLAT_V, 0.1),
        "intraday_shifted_term_structure": ShiftedTradingVolSurface(TS_V, 0.1),
        "intraday_shifted_grid": ShiftedTradingVolSurface(grid, 0.1),
        "sticky_flat": _StickyMoneynessView(FLAT_V, 100.0, 105.0),
        "sticky_term_structure": _StickyMoneynessView(TS_V, 100.0, 105.0),
        "declared_double": _DeclaredDeterministic(),
    }


#: (consumer, family, name) -> why the capability function cannot match that consumer today.
DIVERGENT = {
    # intraday's roll classes: intraday admits them with the translated inner law (the function follows
    # intraday, as T1/T2's rolled composites do); continuous-KI treats them as inexact with no knots.
    ("continuous_ki", "rate", "intraday_shifted_flat"): "roll: translated law (intraday)",
    ("continuous_ki", "rate", "intraday_shifted_loglinear"): "roll: translated law (intraday)",
    ("continuous_ki", "rate", "intraday_shifted_cubic"): "roll: translated knots (intraday)",
    # T1: an anchored-shifted MONOTONE_CONVEX ZeroCurve hides its pillars (0.18.1's Anchored wrapper had none);
    # continuous-KI on the branch reads ``.pillars`` directly (T1 concern 4, T4 switches it to rate_knots)
    ("continuous_ki", "rate", "zero_mono_shifted"): "T1: anchored shift exposes no knots (0.18.1 grid)",
    ("continuous_ki", "dividend", "intraday_shifted_continuous"): "roll: translated law (intraday)",
    ("continuous_ki", "dividend", "intraday_shifted_term_structure"): "roll: translated knots (intraday)",
    ("continuous_ki", "vol", "intraday_shifted_flat"): "roll: translated law (intraday)",
    ("continuous_ki", "vol", "intraday_shifted_term_structure"): "roll: translated knots (intraday)",
    # A3: ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE) is the merged LogLinearRateCurve and declares its law (T1)
    ("continuous_ki", "rate", "zero_ll_fzr"): "A3 merge: LogLinear law declared on ZeroCurve (T1)",
    ("intraday", "rate", "zero_ll_fzr"): "A3 merge: LogLinear law declared on ZeroCurve (T1)",
    # A3: the ForwardCarryCurve view is exact for continuous-KI; intraday never admitted it
    ("intraday", "dividend", "legacy_view_flat"): "A3: legacy carry view law (continuous-KI)",
    ("intraday", "dividend", "legacy_view_flat_zfc"): "A3: legacy carry view law (continuous-KI)",
    ("intraday", "dividend", "legacy_view_loglinear"): "A3: legacy carry view law (continuous-KI)",
    ("intraday", "dividend", "legacy_view_ps_loglinear"): "A3: legacy carry view law (continuous-KI)",
    ("intraday", "dividend", "ps_legacy_view_loglinear"): "A3: legacy carry view law (continuous-KI)",
}


def _ki_env(rate=FLAT_R, div=None, vol=FLAT_V):
    return SimpleNamespace(rate_curve=rate, div_yield=div, vol_surface=vol)


def _exact(*laws):
    return all(law is not None and law.degree <= 1 for law in laws)


def _as_intraday(law):
    return None if law is None else (tuple(float(t) for t in law.knots), int(law.degree))


def _check(consumer, family, name, today, function):
    if (consumer, family, name) in DIVERGENT:
        assert today != function, f"{consumer}/{family}/{name} no longer diverges: drop it from DIVERGENT"
    else:
        assert today == function, f"{consumer}/{family}/{name}: today {today!r} vs function {function!r}"


# --------------------------------------------------------------------------- rate


@pytest.mark.parametrize("name", list(_rates()))
def test_rate_functions_reproduce_continuous_ki_and_intraday(name):
    curve = _rates()[name]
    exact, knots = continuous_coefficient_model(_ki_env(rate=curve))
    law = cap.log_discount_law(curve)
    _check("continuous_ki", "rate", name, (exact, knots), (_exact(law), set(cap.rate_knots(curve))))
    _check("intraday", "rate", name, _rate_law(curve), _as_intraday(law))


# --------------------------------------------------------------------------- dividend


@pytest.mark.parametrize("name", list(_dividends()))
def test_dividend_functions_reproduce_continuous_ki_and_intraday(name):
    div = _dividends()[name]
    exact, knots = continuous_coefficient_model(_ki_env(div=div))
    law = cap.dividend_law(div, FLAT_R)
    function_knots = set(cap.dividend_knots(div, FLAT_R)) | set(cap.rate_knots(FLAT_R))
    _check("continuous_ki", "dividend", name, (exact, knots), (_exact(law), function_knots))
    _check("intraday", "dividend", name, _div_law(div), _as_intraday(law))


def test_legacy_carry_view_law_uses_its_own_bound_rate():
    # the env's rate is NOT what the legacy view reads: continuous-KI uses the view's bound rate
    view = _legacy_view(LinearRateCurve(P))
    exact, knots = continuous_coefficient_model(_ki_env(rate=LogLinearRateCurve(P), div=view))
    assert exact is False and cap.dividend_law(view, LogLinearRateCurve(P)) is None
    assert set(cap.dividend_knots(view, LogLinearRateCurve(P))) | set(cap.rate_knots(LogLinearRateCurve(P))) == knots


# --------------------------------------------------------------------------- vol


def _v2_deterministic(surface) -> bool:
    """QUAD V2's predicate today: whether ``_validate_market`` refuses the surface as non-deterministic."""
    product = SimpleNamespace(strike=100.0)
    env = SimpleNamespace(vol_surface=surface, get_vol=lambda strike, t: 0.2)
    contract = SimpleNamespace(events=[SimpleNamespace(time=1.0)])
    try:
        AutocallableQuadEngineV2._validate_market(product, env, contract)
    except NotImplementedError as err:
        assert "declared deterministic" in str(err)
        return False
    return True


@pytest.mark.parametrize("name", list(_vols()))
def test_vol_functions_reproduce_v2_continuous_ki_and_intraday(name):
    surface = _vols()[name]
    assert cap.deterministic_variance(surface) is _v2_deterministic(surface)
    law = cap.total_variance_law(surface)
    if name != "declared_double":
        exact, knots = continuous_coefficient_model(_ki_env(vol=surface))
        _check("continuous_ki", "vol", name, (exact, knots), (_exact(law), set(cap.vol_knots(surface))))
    pillars = _vol_pillars_in_trading_time(surface)
    _check("intraday", "vol", name, pillars, None if law is None else tuple(law.knots))


# --------------------------------------------------------------------------- new classes and None


def test_functions_answer_for_new_classes_by_delegation():
    assert cap.deterministic_variance(None) is False
    assert cap.vol_knots(None) == () and cap.total_variance_law(None) is None
    assert cap.rate_knots(None) == () and cap.log_discount_law(None) is None
    assert cap.dividend_knots(None) == () and cap.dividend_law(None) == CumulativeLaw((), 1)
    assert cap.deterministic_variance(object()) is False and cap.vol_knots(object()) == ()
    for div, rate in [(FlatDividendYield(0.01), None), (DividendCurve(QT, QY), None),
                      (FlatCarryYield(0.01), LogLinearRateCurve(P)), (CarryCurve(NODES), LogLinearRateCurve(P))]:
        assert cap.dividend_law(div, rate) == div.dividend_law(rate)
    # a carry-input object's dividend view depends on the rate, so the rate's knots are breaks of q too
    assert cap.dividend_knots(CarryCurve(NODES), LogLinearRateCurve(P)) == tuple(
        sorted({t for t, _ in NODES} | {t for t, _ in P}))
    assert cap.dividend_knots(DividendCurve(QT, QY), LogLinearRateCurve(P)) == tuple(QT)
    # the merged CarryCurve legacy config answers what the ForwardCarryCurve view answered (A3 / A4)
    for rate in _rates().values():
        old = _legacy_view(rate)
        assert cap.dividend_law(CarryCurve(NODES), rate) == cap.dividend_law(old, FLAT_R)
        assert set(cap.dividend_knots(CarryCurve(NODES), rate)) == set(cap.dividend_knots(old, FLAT_R)) | set(
            cap.rate_knots(rate))
