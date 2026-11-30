"""What a params market object declares about itself, so engines ask instead of testing class names.

Spec 0.19.0 §C6 / amendment A3. A *law* is declared only where it is exactly known for the declaring
class (``type(obj) is`` that class); ``None`` means "no declared law", not "not polynomial".

The module functions (A14) are what engines call (T4). Until the switch tasks delete the old classes they
answer for the new params classes (by delegating to the capability methods) AND for the old ones, reproducing
what ``continuous_ki_support``, intraday's coefficient laws and QUAD V2's ``_validate_market`` decide today.
Where two of those consumers disagree today (intraday's roll classes, the ForwardCarryCurve view) one answer is
chosen and pinned in ``test/test_param/test_capabilities.py``. The old-class branches go away with the classes.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class CumulativeLaw:
    """The cumulative quantity is a polynomial of ``degree`` in T between consecutive ``knots``.

    For a rate curve the cumulative quantity is ``-ln DF(T)``; knot 0 is implicit. ``knots`` are the raw
    pillar times the declaring curve carries (a ``T = 0`` pillar included); consumers clip to their window.
    """

    knots: Tuple[float, ...]
    degree: int


_FLAT = CumulativeLaw((), 1)


def _intraday_roll_class(name: str):
    """intraday's frozen-market roll class ``name`` if ``quantark.intraday.roll`` is loaded (no instance can
    exist otherwise); params never imports intraday."""
    module = sys.modules.get("quantark.intraday.roll")
    return getattr(module, name, None) if module is not None else None


def _translated(knots, dt: float) -> Tuple[float, ...]:
    return tuple(float(t) - float(dt) for t in knots if float(t) - float(dt) > 0.0)


def _translated_law(law: Optional[CumulativeLaw], dt: float) -> Optional[CumulativeLaw]:
    return None if law is None else CumulativeLaw(_translated(law.knots, dt), law.degree)


def _probe(obj, name: str):
    probe = getattr(obj, name, None)
    return probe if callable(probe) else None


# ------------------------------------------------------------------------------- vol


def deterministic_variance(surface) -> bool:
    """Strike-independent and deterministic in time (QUAD V2's admission); False for ``None``.

    Delegates to ``surface.deterministic_variance()``; an object without the method answers its legacy
    ``quad_v2_deterministic_variance is True`` declaration, as V2 reads it today.
    """
    if surface is None:
        return False
    probe = _probe(surface, "deterministic_variance")
    if probe is not None:
        return bool(probe())
    return getattr(surface, "quad_v2_deterministic_variance", False) is True


def vol_knots(surface) -> Tuple[float, ...]:
    """Maturities where the surface's total-variance law may change (refinement knots); ``()`` if undeclared."""
    if surface is None:
        return ()
    rolled = _intraday_roll_class("ShiftedTradingVolSurface")
    if rolled is not None and type(surface) is rolled:
        return _translated(vol_knots(surface.inner), surface.delta_u)
    probe = _probe(surface, "knots")
    return tuple(probe()) if probe is not None else ()


def total_variance_law(surface) -> Optional[CumulativeLaw]:
    """The declared law of ``w(T) = sigma(T)^2 T``; ``None`` when none is declared (or no surface)."""
    if surface is None:
        return None
    rolled = _intraday_roll_class("ShiftedTradingVolSurface")
    if rolled is not None and type(surface) is rolled:
        # intraday admits its roll wrapper with the inner law translated by the roll
        return _translated_law(total_variance_law(surface.inner), surface.delta_u)
    probe = _probe(surface, "total_variance_law")
    return probe() if probe is not None else None


# ------------------------------------------------------------------------------- rate


def rate_knots(curve) -> Tuple[float, ...]:
    """Times where the rate curve's law may change (its pillar times); ``()`` if undeclared or no curve."""
    if curve is None:
        return ()
    rolled = _intraday_roll_class("ShiftedRateCurve")
    if rolled is not None and type(curve) is rolled:
        return _translated(rate_knots(curve.inner), curve.shift)
    probe = _probe(curve, "knots")
    return tuple(probe()) if probe is not None else ()


def log_discount_law(curve) -> Optional[CumulativeLaw]:
    """The declared law of ``-ln DF(T)``; ``None`` when none is declared (or no curve)."""
    if curve is None:
        return None
    rolled = _intraday_roll_class("ShiftedRateCurve")
    if rolled is not None and type(curve) is rolled:
        return _translated_law(log_discount_law(curve.inner), curve.shift)
    probe = _probe(curve, "log_discount_law")
    return probe() if probe is not None else None


# ------------------------------------------------------------------------------- dividend / carry


def _collected_times(obj) -> Tuple[float, ...]:
    """What continuous-KI collects from an unrecognised object today: its ``times`` and pillar times."""
    out = {float(t) for t in getattr(obj, "times", ())}
    out.update(float(p[0]) for p in getattr(obj, "pillars", ()))
    return tuple(sorted(out))


def _unwrapped_rate(rate):
    from quantark.param.rrf.rate_curve import ParallelShiftRateCurve

    while type(rate) is ParallelShiftRateCurve:
        rate = rate.base_curve
    return rate


def dividend_knots(div, rate_curve=None) -> Tuple[float, ...]:
    """Times where the dividend view's law may change, sorted; ``()`` for ``None``.

    A params ``Carry``: its own knots, plus ``rate_curve``'s when it is carry input (its dividend view reads
    that rate). The removed ForwardCarryCurve view: its node times plus its OWN bound rate's knots. Otherwise
    the old classes' answers as continuous-KI collects them (``times`` / pillars; ``ParallelShiftDividendYield``
    unwrapped), and intraday's roll class translated.
    """
    if div is None:
        return ()
    from quantark.param.carry.base import Carry, CarryInput
    from quantark.param.div.dividend_yield import ParallelShiftDividendYield
    from quantark.param.div.forward_carry_curve import _CarryImpliedDividendYield
    from quantark.param.div.trading_clock_yield import TradingClockDividendYield

    kind = type(div)
    if kind is TradingClockDividendYield:
        return ()
    if isinstance(div, Carry):
        knots = {float(t) for t in div.knots()}
        if div.input_kind is CarryInput.CARRY:
            knots.update(float(t) for t in rate_knots(rate_curve))
        return tuple(sorted(knots))
    if kind is ParallelShiftDividendYield:
        return dividend_knots(div.base, rate_curve)
    if kind is _CarryImpliedDividendYield:
        knots = {float(n[0]) for n in div._carry.nodes}
        knots.update(float(t) for t in rate_knots(_unwrapped_rate(div._rate)))
        return tuple(sorted(knots))
    rolled = _intraday_roll_class("ShiftedDividendYield")
    if rolled is not None and kind is rolled:
        return _translated(dividend_knots(div.inner, rate_curve), div.shift)
    return _collected_times(div)


def dividend_law(div, rate_curve=None) -> Optional[CumulativeLaw]:
    """The declared law of the cumulative dividend ``q(T) T`` under ``rate_curve``; ``((), 1)`` for ``None``.

    A params ``Carry`` answers ``div.dividend_law(rate_curve)``. Old classes (today's exactness sets, A3):
    ``ContinuousDividendYield`` / ``NoDividend`` -> ``((), 1)``; ``TermStructureDividendYield`` ->
    ``(times, 2)``; ``ParallelShiftDividendYield`` -> its base's; the ForwardCarryCurve view -> its node law
    combined with its OWN bound rate (exact iff that rate, unwrapped, is Flat / log-linear: continuous-KI's
    rule); intraday's roll class -> the inner law translated (intraday's rule); the trading-clock wrapper ->
    ``None``. Everything else -> ``None``.
    """
    if div is None:
        return _FLAT
    from quantark.param.carry.base import Carry, combined_carry_law
    from quantark.param.div.dividend_yield import (
        ContinuousDividendYield,
        NoDividend,
        ParallelShiftDividendYield,
        TermStructureDividendYield,
    )
    from quantark.param.div.forward_carry_curve import _CarryImpliedDividendYield
    from quantark.param.div.trading_clock_yield import TradingClockDividendYield

    kind = type(div)
    if kind is TradingClockDividendYield:
        return None
    if isinstance(div, Carry):
        return div.dividend_law(rate_curve)
    if kind in (ContinuousDividendYield, NoDividend):
        return _FLAT
    if kind is TermStructureDividendYield:
        return CumulativeLaw(tuple(float(t) for t in div.times), 2)
    if kind is ParallelShiftDividendYield:
        return dividend_law(div.base, rate_curve)
    if kind is _CarryImpliedDividendYield:
        node_law = CumulativeLaw(tuple(float(n[0]) for n in div._carry.nodes), 1)
        return combined_carry_law(node_law, div._rate)
    rolled = _intraday_roll_class("ShiftedDividendYield")
    if rolled is not None and kind is rolled:
        return _translated_law(dividend_law(div.inner, rate_curve), div.shift)
    return None


# ------------------------------------------------------------------------------- stated constants / value sets


def _identity_adjustment(obj) -> bool:
    """No post-interpolation adjustment (spec A1 fields at identity) on ``obj``."""
    return (getattr(obj, "zero_shift", 0.0) == 0.0 and getattr(obj, "q_shift", 0.0) == 0.0
            and getattr(obj, "iv_shift", 0.0) == 0.0 and getattr(obj, "iv_scale", 1.0) == 1.0)


def is_plain_constant(obj) -> bool:
    """True iff ``obj`` is stated directly as ONE constant level: a flat family member itself (``type(obj) is``
    ``FlatRateCurve`` / ``FlatVolSurface`` / ``FlatDividendYield``, or the old ``ContinuousDividendYield`` /
    ``NoDividend``) with its adjustment fields at identity. ``False`` for ``None``.

    Narrower than "the declared law is flat": a wrapper, a composite (rolled, shifted, clock-wrapped) or an
    adjusted flat answers ``False`` even where its law is ``((), 1)``, and so does a carry-input flat (its dividend
    view reads the rate). That is the time-homogeneity gate of the intraday Gaussian reference (a cache key), which
    names these classes exactly today; the adjusted flats are what the explicit ``ParallelShift*`` wrappers become
    in the switch tasks, so they answer as those wrappers do.
    """
    if obj is None:
        return False
    from quantark.param.carry.dividend import FlatDividendYield
    from quantark.param.div.dividend_yield import ContinuousDividendYield, NoDividend
    from quantark.param.rrf.rate_curve import FlatRateCurve
    from quantark.param.vol.vol_surface import FlatVolSurface

    return type(obj) in (FlatRateCurve, FlatVolSurface, FlatDividendYield, ContinuousDividendYield, NoDividend) \
        and _identity_adjustment(obj)


def dividend_extremes(div, shift: float = 0.0) -> Optional[Tuple[float, ...]]:
    """Every value ``div``'s dividend yield plus ``shift`` can take, for the yields with a finite exact description;
    ``None`` otherwise (and for ``None``).

    A flat yield is one value; a term yield linear in q between its nodes and held flat beyond them takes its
    extremes at the node values; a parallel shift (the removed ``ParallelShiftDividendYield``, or the A1
    ``q_shift`` field) adds to its base. Anything else -- another interpolation or tail, a dividend view that
    reads the rate (carry input), a composite, a clock wrapper -- has no finite description here. This is the
    risk report's ``|q| <= 1`` scenario policy (``_carry_extremes`` of the 0.18.2 report), answered by params.
    """
    if div is None:
        return None
    from quantark.param.carry.dividend import DividendCurve, FlatDividendYield
    from quantark.param.curve.interpolation import CurveInterpolation
    from quantark.param.div.dividend_yield import (
        ContinuousDividendYield,
        NoDividend,
        ParallelShiftDividendYield,
        TermStructureDividendYield,
    )
    from quantark.param.extrapolation import CarryExtrapolation

    kind = type(div)
    if kind is ContinuousDividendYield:
        return (float(div.div_yield) + shift,)
    if kind is NoDividend:
        return (0.0 + shift,)
    if kind is TermStructureDividendYield:
        return tuple(float(y) + shift for y in div.yields)
    if kind is ParallelShiftDividendYield:
        return dividend_extremes(div.base, shift + float(div.shift))
    if kind is FlatDividendYield:
        return (float(div.div_yield) + (shift + float(div.q_shift)),)
    if (kind is DividendCurve and div.interpolation is CurveInterpolation.LINEAR_ZERO
            and div.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD):
        total = shift + float(div.q_shift)
        return tuple(float(y) + total for y in div.yields)
    return None
