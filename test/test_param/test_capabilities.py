"""``quantark.param.capabilities`` functions reproduce today's consumers on the old classes (T3, spec A3 / A14).

For every market configuration that ``continuous_ki_support.continuous_coefficient_model``, intraday's
coefficient laws (``_rate_law`` / ``_div_law`` / ``_vol_pillars_in_trading_time``) and QUAD V2's
``_validate_market`` saw before T4, the expected answer is computed by CALLING that consumer code on the same
input, so the test proves equivalence rather than restating a table. Since T4 those consumers ask these very
functions, so the consumer code called here is its frozen pre-T4 copy (``test_param/_legacy_consumers.py``).

Since the carry switch (T5) the functions no longer answer for the removed carry classes: each dividend
configuration is the params object that replaces the old one (``_dividends``), compared against the frozen consumer
code run on the old object (``_legacy_dividends``, frozen copies in ``test_param/_legacy_carry.py``), read under the
rate the new object derives from (``DIV_RATE``; the old carry-curve views carried that rate bound inside them).

Where two consumers disagree today, one function cannot match both. Those configurations are listed in
``DIVERGENT`` with the side the function follows; the test pins the divergence itself, so it cannot grow
silently.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from test_param._legacy_rate_vol import ShiftedRateCurve, ShiftedTradingVolSurface
from quantark.param import capabilities as cap
from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry import (
    CarryCurve,
    DividendCurve,
    FlatCarryYield,
    FlatDividendYield,
    TradingClockDividendYield,
)
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.curve.zero_curve import ZeroCurve
from test_param._legacy_rate_vol import AnchoredParallelShiftRateCurve
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation
from quantark.param.rrf.rate_curve import FlatRateCurve
from test_param._legacy_rate_vol import CubicSplineRateCurve, LinearRateCurve, LogLinearRateCurve, ParallelShiftRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.trading_clock_surface import TradingClockVolSurface
from quantark.param.vol.vol_surface import FlatVolSurface, GridVolSurface, TermVolSurface
from test_param._legacy_rate_vol import ParallelShiftVolSurface, TermStructureVolSurface
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock
from test_param import _legacy_carry as old
from test_param._legacy_consumers import continuous_coefficient_model
from test_param._legacy_consumers import div_law as _div_law
from test_param._legacy_consumers import rate_law as _rate_law
from test_param._legacy_consumers import v2_deterministic
from test_param._legacy_consumers import vol_pillars_in_trading_time as _vol_pillars_in_trading_time

P = [(0.25, 0.020), (1.0, 0.022), (2.0, 0.025), (5.0, 0.027), (10.0, 0.028)]
NODES = [(0.25, -0.0030), (0.5, -0.0050), (1.0, -0.0080), (2.0, -0.0120), (5.0, -0.0150)]
QT, QY = [0.25, 0.5, 1.0, 2.0, 5.0], [0.031, 0.028, 0.025, 0.027, 0.022]


def _map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return BusinessTimeMap(TradingClock(cal, 244), datetime(2026, 2, 9), datetime(2027, 6, 9))


MAP = _map()
FLAT_R = FlatRateCurve(0.02)
FLAT_V = FlatVolSurface(0.2)
TS_V_OLD = TermStructureVolSurface([0.5, 1.0, 2.0], [0.2, 0.22, 0.21])
TS_V = TermVolSurface([0.5, 1.0, 2.0], [0.2, 0.22, 0.21])


def _zero(scheme):
    """The ZeroCurve configuration a removed 0.18 rate class is since T7 (C5)."""
    return ZeroCurve(P, scheme, RateExtrapolation.FLAT_ZERO_RATE)


LL = _zero(CurveInterpolation.LOG_LINEAR_DF)
LIN = _zero(CurveInterpolation.LINEAR_ZERO)
CUB = _zero(CurveInterpolation.CUBIC_ZERO)


def _rates():
    """The params object each rate configuration is since the rate switch (what the consumers see now)."""
    mono = ZeroCurve(P, CurveInterpolation.MONOTONE_CONVEX)
    return {
        "flat": FLAT_R,
        "flat_zero_shift": FLAT_R.adjusted(0.001),
        "loglinear": LL,
        "linear": LIN,
        "cubic": CUB,
        "ps_loglinear": LL.adjusted(0.001),
        "ps_ps_flat": FLAT_R.adjusted(0.001).adjusted(-0.002),
        "ps_linear": LIN.adjusted(0.001),
        "zero_default": ZeroCurve(P),
        "zero_ll_fzr": LL,
        "zero_mono_shifted": mono.parallel_shifted(0.001),
        "anchored": mono.parallel_shifted(0.001),
        "trading_clock": TradingClockRateCurve(FLAT_R, MAP),
        "intraday_shifted_flat": FLAT_R.rolled(0.1),
        "intraday_shifted_loglinear": LL.rolled(0.3),
        "intraday_shifted_cubic": CUB.rolled(0.3),
    }


def _legacy_rates():
    """The removed object each rate configuration was (frozen copies), as the pre-T4 consumers saw it."""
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
        "zero_ll_fzr": LL,   # the ZeroCurve configuration itself (DIVERGENT: A3 merge)
        "zero_mono_shifted": mono.parallel_shifted(0.001),
        "anchored": AnchoredParallelShiftRateCurve(mono, 0.001, None),
        "trading_clock": TradingClockRateCurve(FLAT_R, MAP),
        "intraday_shifted_flat": ShiftedRateCurve(FLAT_R, 0.1),
        "intraday_shifted_loglinear": ShiftedRateCurve(LogLinearRateCurve(P), 0.3),
        "intraday_shifted_cubic": ShiftedRateCurve(CubicSplineRateCurve(P), 0.3),
    }


def _legacy_view(rate, tail=CarryExtrapolation.FLAT_FORWARD_CARRY):
    return old.ForwardCarryCurve(NODES, extrapolation=tail).to_dividend_yield(rate)


#: The rate each carry-curve configuration is read under: the env's rate for the new object, the rate bound
#: inside the old view (``_legacy_dividends``). Every other configuration is read under ``FLAT_R``.
DIV_RATE = {
    "legacy_view_flat": FLAT_R,
    "legacy_view_flat_zfc": FLAT_R,
    "legacy_view_loglinear": LL,
    "legacy_view_linear": LIN,
    "legacy_view_ps_loglinear": LL.adjusted(0.001),
    "legacy_view_zero_default": ZeroCurve(P),
    "legacy_view_cubic": CUB,
    "legacy_view_trading_clock": TradingClockRateCurve(FLAT_R, MAP),
    "ps_legacy_view_loglinear": LL,
    # the old class carried the bumped rate bound inside; the new object reads it from the env
    "carry_invariant": FlatRateCurve(0.03),
}


def div_rate(name):
    return DIV_RATE.get(name, FLAT_R)


def _dividends():
    """The params object each configuration is since the carry switch (what the consumers see now)."""
    cont = FlatDividendYield(0.02)
    tsdy = DividendCurve(QT, QY)
    zfc = CarryExtrapolation.ZERO_FORWARD_CARRY
    return {
        "none": None,
        "continuous": cont,
        "no_dividend": FlatDividendYield(0.0),
        "term_structure": tsdy,
        "ps_term_structure": tsdy.adjusted(0.001),
        "ps_ps_continuous": cont.adjusted(0.001).adjusted(0.002),
        "legacy_view_flat": CarryCurve(NODES),
        "legacy_view_flat_zfc": CarryCurve(NODES, extrapolation=zfc),
        "legacy_view_loglinear": CarryCurve(NODES),
        "legacy_view_linear": CarryCurve(NODES),
        "legacy_view_ps_loglinear": CarryCurve(NODES),
        "legacy_view_zero_default": CarryCurve(NODES),
        "legacy_view_cubic": CarryCurve(NODES),
        "legacy_view_trading_clock": CarryCurve(NODES),
        "ps_legacy_view_loglinear": CarryCurve(NODES).adjusted(0.001),
        "carry_curve_view": CarryCurve(NODES, CurveInterpolation.LINEAR_ZERO),
        "carry_curve_view_default": CarryCurve(NODES),
        "carry_invariant": cont.carry_invariant(FLAT_R),
        # T5 ruling: futures builders return the q curve held as carry_invariant(build rate); at that rate it
        # answers what the 0.18 q curve answered
        "futures_built": tsdy.carry_invariant(FLAT_R, futures_built=True),
        "tail_stressed": cont.tail_stressed(1.0, 0.01),
        "shape_stressed": tsdy.shape_stressed(0.0, 1.0, 0.001),
        "trading_clock": TradingClockDividendYield(cont, MAP),
        "intraday_shifted_continuous": cont.rolled(0.1),
        "intraday_shifted_term_structure": tsdy.rolled(0.2),
        "report_shifted": cont.adjusted(0.01),
    }


def _legacy_dividends():
    """The removed object each configuration was (frozen copies), as the pre-T5 consumers saw it."""
    cont = old.ContinuousDividendYield(0.02)
    tsdy = old.TermStructureDividendYield(QT, QY)
    return {
        "none": None,
        "continuous": cont,
        "no_dividend": old.NoDividend(),
        "term_structure": tsdy,
        "ps_term_structure": old.ParallelShiftDividendYield(tsdy, 0.001),
        "ps_ps_continuous": old.ParallelShiftDividendYield(old.ParallelShiftDividendYield(cont, 0.001), 0.002),
        "legacy_view_flat": _legacy_view(FLAT_R),
        "legacy_view_flat_zfc": _legacy_view(FLAT_R, CarryExtrapolation.ZERO_FORWARD_CARRY),
        "legacy_view_loglinear": _legacy_view(LogLinearRateCurve(P)),
        "legacy_view_linear": _legacy_view(LinearRateCurve(P)),
        "legacy_view_ps_loglinear": _legacy_view(ParallelShiftRateCurve(LogLinearRateCurve(P), 0.001)),
        "legacy_view_zero_default": _legacy_view(ZeroCurve(P)),
        "legacy_view_cubic": _legacy_view(CubicSplineRateCurve(P)),
        "legacy_view_trading_clock": _legacy_view(TradingClockRateCurve(FLAT_R, MAP)),
        "ps_legacy_view_loglinear": old.ParallelShiftDividendYield(_legacy_view(LogLinearRateCurve(P)), 0.001),
        "carry_curve_view": old.CarryImpliedDividendYield(CarryCurve(NODES, CurveInterpolation.LINEAR_ZERO), FLAT_R),
        "carry_curve_view_default": old.carry_curve_view(CarryCurve(NODES), FLAT_R),
        "carry_invariant": old.CarryInvariantDividendYield(cont, FLAT_R, FlatRateCurve(0.03)),
        "futures_built": tsdy,  # the 0.18 futures q curve (IndexFuturesCurve.to_dividend_yield_curve)
        "tail_stressed": old.TailStressedDividendYield(cont, 1.0, 0.01),
        "shape_stressed": old.ShapeStressedDividendYield(tsdy, 0.0, 1.0, 0.001),
        "trading_clock": None,  # the old wrapper over an old inner is gone; its answer was the wrapper's own
        "intraday_shifted_continuous": old.ShiftedDividendYield(cont, 0.1),
        "intraday_shifted_term_structure": old.ShiftedDividendYield(tsdy, 0.2),
        "report_shifted": old.ReportShiftedDividendYield(cont, 0.01),
    }


#: Old configurations with no frozen object: their pre-T5 continuous-KI / intraday answers, stated.
LEGACY_ANSWERS = {
    "trading_clock": ((False, set()), None),
}


class _DeclaredDeterministic:
    """A non-family test double carrying the legacy QUAD V2 declaration."""

    quad_v2_deterministic_variance = True
    is_smile = False

    def get_vol(self, strike, time_to_maturity, spot=None):
        return 0.2


GRID = GridVolSurface([80.0, 100.0, 120.0], [0.5, 1.0], [[0.25, 0.2, 0.22], [0.24, 0.21, 0.23]])


def _vols():
    """The params object each vol configuration is since the vol switch (what the consumers see now)."""
    return {
        "flat": FLAT_V,
        "term_structure": TS_V,
        "ps_flat": FLAT_V.adjusted(shift=0.01),
        "ps_term_structure": TS_V.adjusted(shift=0.01),
        "ps_ps_flat": FLAT_V.adjusted(shift=0.01).adjusted(shift=-0.02),
        "grid": GRID,
        "trading_clock_flat": TradingClockVolSurface(FLAT_V, MAP),
        "trading_clock_term_structure": TradingClockVolSurface(TS_V, MAP),
        "intraday_shifted_flat": FLAT_V.rolled(0.1),
        "intraday_shifted_term_structure": TS_V.rolled(0.1),
        "intraday_shifted_grid": GRID.rolled(0.1),
        "sticky_flat": _StickyMoneynessView(FLAT_V, 100.0, 105.0),
        "sticky_term_structure": _StickyMoneynessView(TS_V, 100.0, 105.0),
        "declared_double": _DeclaredDeterministic(),
    }


def _legacy_vols():
    """The removed object each vol configuration was (frozen copies), as the pre-T4 consumers saw it."""
    legacy = dict(_vols())
    legacy.update({
        "term_structure": TS_V_OLD,
        "ps_flat": ParallelShiftVolSurface(FLAT_V, 0.01),
        "ps_term_structure": ParallelShiftVolSurface(TS_V_OLD, 0.01),
        "ps_ps_flat": ParallelShiftVolSurface(ParallelShiftVolSurface(FLAT_V, 0.01), -0.02),
        "trading_clock_term_structure": TradingClockVolSurface(TS_V_OLD, MAP),
        "intraday_shifted_flat": ShiftedTradingVolSurface(FLAT_V, 0.1),
        "intraday_shifted_term_structure": ShiftedTradingVolSurface(TS_V_OLD, 0.1),
        "intraday_shifted_grid": ShiftedTradingVolSurface(GRID, 0.1),
        "sticky_term_structure": _StickyMoneynessView(TS_V_OLD, 100.0, 105.0),
    })
    return legacy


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
    # A3: ZeroCurve(LOG_LINEAR_DF, FLAT_ZERO_RATE) is the merged 0.18 LogLinearRateCurve and declares its law (T1)
    ("continuous_ki", "rate", "zero_ll_fzr"): "A3 merge: LogLinear law declared on ZeroCurve (T1)",
    ("intraday", "rate", "zero_ll_fzr"): "A3 merge: LogLinear law declared on ZeroCurve (T1)",
    # 0.19.x (external pricer cross-check): the DEFAULT ZeroCurve (LOG_LINEAR_DF + FLAT_FORWARD_RATE, the
    # bootstrappers' output) declares its exact degree-1 law. The 0.18 consumers recognised the log-linear CLASS
    # only, so they answered "inexact" for it (and for a carry curve read under it); -ln DF IS the chord through
    # the pillars and continues the last discrete forward beyond them (test_rate_family_redesign pins linearity).
    ("continuous_ki", "rate", "zero_default"): "default ZeroCurve declares its degree-1 law",
    ("intraday", "rate", "zero_default"): "default ZeroCurve declares its degree-1 law",
    ("continuous_ki", "dividend", "legacy_view_zero_default"): "default ZeroCurve declares its degree-1 law",
    ("intraday", "dividend", "legacy_view_zero_default"): "default ZeroCurve declares its degree-1 law",
    # T5 (A3 / A18, sanctioned move 5): the carry curve itself goes into div_yield, so its node times are knots
    # and the merged legacy configuration declares its law; the old CarryCurve bridge view answered inexact/none
    ("continuous_ki", "dividend", "carry_curve_view"): "T5: CarryCurve in div_yield exposes its node knots",
    ("continuous_ki", "dividend", "carry_curve_view_default"): "T5: CarryCurve legacy config declares its law",
    ("intraday", "dividend", "carry_curve_view_default"): "T5: CarryCurve legacy config declares its law",
    # T5 (A1, sanctioned move 5): the report's shift is the q_shift field of the flat yield, which keeps the flat
    # law; the report's 0.18 ShiftedDividendYield subclass escaped the exact-class rule (inexact, no knots)
    ("continuous_ki", "dividend", "report_shifted"): "T5: report shift is q_shift on a flat (flat law)",
    ("intraday", "dividend", "report_shifted"): "T5: report shift is q_shift on a flat (flat law)",
    # A3: the 0.18 ForwardCarryCurve view is exact for continuous-KI; intraday never admitted it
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
    curve, legacy = _rates()[name], _legacy_rates()[name]
    exact, knots = continuous_coefficient_model(_ki_env(rate=legacy))
    law = cap.log_discount_law(curve)
    _check("continuous_ki", "rate", name, (exact, knots), (_exact(law), set(cap.rate_knots(curve))))
    _check("intraday", "rate", name, _rate_law(legacy), _as_intraday(law))


# --------------------------------------------------------------------------- dividend


def legacy_dividend_answers(name):
    """(continuous-KI (exact, knots), intraday law) of the pre-T5 consumers on the old object of ``name``."""
    if name in LEGACY_ANSWERS:
        return LEGACY_ANSWERS[name]
    old_div = _legacy_dividends()[name]
    return continuous_coefficient_model(_ki_env(div=old_div)), _div_law(old_div)


@pytest.mark.parametrize("name", list(_dividends()))
def test_dividend_functions_reproduce_continuous_ki_and_intraday(name):
    div, rate = _dividends()[name], div_rate(name)
    (exact, knots), intraday = legacy_dividend_answers(name)
    law = cap.dividend_law(div, rate)
    function_knots = set(cap.dividend_knots(div, rate)) | set(cap.rate_knots(rate))
    _check("continuous_ki", "dividend", name, (exact, knots), (_exact(law), function_knots))
    _check("intraday", "dividend", name, intraday, _as_intraday(law))


def test_carry_curve_law_is_read_under_the_environment_rate():
    # T5 (D6): there is no bound view any more -- the carry curve's dividend law combines its nodes with the
    # environment's rate (the old view read the rate bound inside it, the pre-T5 consumer answer here)
    view = _legacy_view(LinearRateCurve(P))
    exact, knots = continuous_coefficient_model(_ki_env(rate=LogLinearRateCurve(P), div=view))
    assert exact is False
    law = cap.dividend_law(CarryCurve(NODES), LL)
    assert law is not None and law.degree == 1
    assert cap.dividend_law(CarryCurve(NODES), LIN) is None


# --------------------------------------------------------------------------- vol


def _v2_deterministic(surface) -> bool:
    """QUAD V2's pre-T4 predicate: whether ``_validate_market`` refused the surface as non-deterministic."""
    return v2_deterministic(surface)


@pytest.mark.parametrize("name", list(_vols()))
def test_vol_functions_reproduce_v2_continuous_ki_and_intraday(name):
    surface, legacy = _vols()[name], _legacy_vols()[name]
    assert cap.deterministic_variance(surface) is _v2_deterministic(legacy)
    law = cap.total_variance_law(surface)
    if name != "declared_double":
        exact, knots = continuous_coefficient_model(_ki_env(vol=legacy))
        _check("continuous_ki", "vol", name, (exact, knots), (_exact(law), set(cap.vol_knots(surface))))
    pillars = _vol_pillars_in_trading_time(legacy)
    _check("intraday", "vol", name, pillars, None if law is None else tuple(law.knots))


# --------------------------------------------------------------------------- new classes and None


def test_functions_answer_for_new_classes_by_delegation():
    assert cap.deterministic_variance(None) is False
    assert cap.vol_knots(None) == () and cap.total_variance_law(None) is None
    assert cap.rate_knots(None) == () and cap.log_discount_law(None) is None
    assert cap.dividend_knots(None) == () and cap.dividend_law(None) == CumulativeLaw((), 1)
    assert cap.deterministic_variance(object()) is False and cap.vol_knots(object()) == ()
    for div, rate in [(FlatDividendYield(0.01), None), (DividendCurve(QT, QY), None),
                      (FlatCarryYield(0.01), LL), (CarryCurve(NODES), LL)]:
        assert cap.dividend_law(div, rate) == div.dividend_law(rate)
    # a carry-input object's dividend view depends on the rate, so the rate's knots are breaks of q too
    assert cap.dividend_knots(CarryCurve(NODES), LL) == tuple(
        sorted({t for t, _ in NODES} | {t for t, _ in P}))
    assert cap.dividend_knots(DividendCurve(QT, QY), LL) == tuple(QT)
    # the merged CarryCurve legacy config answers what the 0.18 ForwardCarryCurve view answered under the same rate
    # (A3 / A4): the frozen pre-T5 continuous-KI consumer on the old view bound to that rate
    for name in [n for n in DIV_RATE if n.startswith("legacy_view")]:
        (exact, _), _ = legacy_dividend_answers(name)
        moved = ("continuous_ki", "dividend", name) in DIVERGENT   # the default ZeroCurve's law: inexact -> exact
        assert _exact(cap.dividend_law(_dividends()[name], div_rate(name))) is (exact or moved)
