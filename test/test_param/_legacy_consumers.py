"""Verbatim copies of the consumer decisions T4 moved onto ``quantark.param.capabilities`` (0.18.1 / branch base).

The live consumers now ASK the capability functions, so they can no longer serve as the independent "today"
reference that ``test_capabilities.py`` compares the functions against. These frozen copies are that reference:
the code is copied unchanged from the modules at 5a0252dd (the T3/CP1 head) and must not be edited -- they go away
with the old classes in the switch tasks. Since the carry switch (T5) the old carry classes they test against are the
frozen copies in ``test_param/_legacy_carry.py`` (only these import lines changed).

``carry_extremes`` is ``_carry_extremes`` of ``quantark/asset/equity/report/autocallable_risk_report.py`` on the
unlanded followups branch (326e0116), the reference for ``capabilities.dividend_extremes``.
"""
from __future__ import annotations

from typing import Optional, Tuple

from quantark.param import FlatRateCurve, FlatVolSurface
from test_param._legacy_carry import (
    ContinuousDividendYield,
    NoDividend,
    ParallelShiftDividendYield,
    TermStructureDividendYield,
    _CarryImpliedDividendYield,
)
from test_param._legacy_rate_vol import LinearRateCurve, LogLinearRateCurve, ParallelShiftRateCurve
from quantark.param.vol.trading_clock_surface import CalendarQuotedVolSurface, TradingClockVolSurface
from test_param._legacy_rate_vol import ParallelShiftVolSurface, TermStructureVolSurface


# --------------------------------------------------- quantark/asset/equity/engine/continuous_ki_support.py


def continuous_coefficient_model(env):
    rate, div, vol = env.rate_curve, env.div_yield, env.vol_surface
    while type(rate) is ParallelShiftRateCurve:
        rate = rate.base_curve
    while type(div) is ParallelShiftDividendYield:
        div = div.base
    base_vol = vol
    while type(base_vol) is ParallelShiftVolSurface:
        base_vol = base_vol.base
    exact_vol = type(vol) in {FlatVolSurface, TermStructureVolSurface} or type(base_vol) is FlatVolSurface
    exact_rate = type(rate) in {FlatRateCurve, LogLinearRateCurve}
    carry = div._carry if type(div) is _CarryImpliedDividendYield else None
    carry_rate = div._rate if carry is not None else None
    while type(carry_rate) is ParallelShiftRateCurve:
        carry_rate = carry_rate.base_curve
    exact_div = div is None or type(div) in {ContinuousDividendYield, NoDividend} or (
        carry is not None and type(carry_rate) in {FlatRateCurve, LogLinearRateCurve}
    )
    curves = [rate, div, base_vol]
    if carry is not None:
        curves.extend([carry, carry_rate])
    knots = set()
    for curve in curves:
        knots.update(float(t) for t in getattr(curve, 'times', ()))
        knots.update(float(p[0]) for p in getattr(curve, 'pillars', ()))
        if carry is not None and curve is carry:
            knots.update(float(p[0]) for p in carry.nodes)
    return exact_rate and exact_div and exact_vol, knots


# --------------------------------------------------- quantark/intraday/coefficients.py


def _translated(pillars: Tuple[float, ...], shift: float) -> Tuple[float, ...]:
    return tuple(float(t) - float(shift) for t in pillars if float(t) - float(shift) > 0.0)


def vol_pillars_in_trading_time(surface) -> Optional[Tuple[float, ...]]:
    from test_param._legacy_rate_vol import ShiftedTradingVolSurface

    kind = type(surface)
    if kind is FlatVolSurface:
        return ()
    if kind is TermStructureVolSurface:
        return tuple(float(t) for t in surface.times)
    if kind is ParallelShiftVolSurface:
        base = vol_pillars_in_trading_time(surface.base)
        return () if base == () else None
    if kind is ShiftedTradingVolSurface:
        base = vol_pillars_in_trading_time(surface.inner)
        return None if base is None else _translated(base, surface.delta_u)
    return None


def rate_law(curve) -> Optional[Tuple[Tuple[float, ...], int]]:
    from test_param._legacy_rate_vol import ShiftedRateCurve

    kind = type(curve)
    if kind is FlatRateCurve:
        return (), 1
    if kind is LogLinearRateCurve:
        return tuple(float(t) for t, _ in curve.pillars), 1
    if kind is LinearRateCurve:
        return tuple(float(t) for t, _ in curve.pillars), 2
    if kind is ParallelShiftRateCurve:
        return rate_law(curve.base_curve)
    if kind is ShiftedRateCurve:
        base = rate_law(curve.inner)
        return None if base is None else (_translated(base[0], curve.shift), base[1])
    return None


def div_law(div) -> Optional[Tuple[Tuple[float, ...], int]]:
    from test_param._legacy_carry import ShiftedDividendYield

    kind = type(div)
    if div is None or kind in (NoDividend, ContinuousDividendYield):
        return (), 1
    if kind is TermStructureDividendYield:
        return tuple(float(t) for t in div.times), 2
    if kind is ParallelShiftDividendYield:
        return div_law(div.base)
    if kind is ShiftedDividendYield:
        base = div_law(div.inner)
        return None if base is None else (_translated(base[0], div.shift), base[1])
    return None


def coefficient_inner_surface(surface):
    """``coefficient_breaks``' unwrap of the numerical env's vol surface."""
    return surface.inner if isinstance(surface, TradingClockVolSurface) else surface


# --------------------------------------------------- quantark/asset/equity/engine/quad/v2/engine.py


def v2_deterministic(surface) -> bool:
    if type(surface) in {FlatVolSurface, TermStructureVolSurface}:
        return True
    if type(surface) is ParallelShiftVolSurface:
        return v2_deterministic(surface.base)
    if type(surface) in {TradingClockVolSurface, CalendarQuotedVolSurface}:
        return v2_deterministic(surface.inner)
    return getattr(surface, "quad_v2_deterministic_variance", False) is True


# --------------------------------------------------- quantark/modelvalidation/builders/intraday_gaussian.py


def time_homogeneous(env) -> bool:
    return (type(env.rate_curve) is FlatRateCurve and type(env.vol_surface) is FlatVolSurface
            and (env.div_yield is None or type(env.div_yield) in (NoDividend, ContinuousDividendYield)))


def unclocked_surface(surface):
    return surface.inner if type(surface) is TradingClockVolSurface else surface


# --------------------------------------------------- quantark/priceenv/clock_validation.py


def refuses_calendar_quoted_vol(surface) -> bool:
    """Whether ``_refuse_calendar_quoted_vol_off_business`` tests the surface as calendar-quoted."""
    return isinstance(surface, CalendarQuotedVolSurface)


# --------------------------------------------------- followups 326e0116 autocallable_risk_report._carry_extremes


def carry_extremes(div_yield, shift: float) -> Optional[Tuple[float, ...]]:
    kind = type(div_yield)
    if kind is ContinuousDividendYield:
        return (float(div_yield.div_yield) + shift,)
    if kind is NoDividend:
        return (0.0 + shift,)
    if kind is TermStructureDividendYield:
        return tuple(float(y) + shift for y in div_yield.yields)
    if kind is ParallelShiftDividendYield:
        return carry_extremes(div_yield.base, shift + float(div_yield.shift))
    return None
