"""The carry family's base class (spec 0.19.0 C4, D4, D6; amendments A1, A3, A5, A13).

A ``Carry`` object is ONE stored primitive -- a dividend yield or a futures carry -- and derives its other view
from a rate curve passed in at call time:

* dividend input (``CarryInput.DIVIDEND``): stores ``q(T)``; ``dividend_yield(T, rate_curve)`` ignores the rate
  (it may be ``None``) and ``carry_yield(T, r) = r(T) - q(T)``. A rate bump therefore holds the dividend.
* carry input (``CarryInput.CARRY``): stores the carry ``b(T)`` (cumulative ``B(T) = b(T) T = ln F(0,T)/S0``);
  ``carry_yield`` ignores the rate and ``dividend_yield(T, r) = (r(T) T - B(T)) / T``. A rate bump holds the forward.

There is deliberately no rate-free dividend reader: a dividend reader asks for ``dividend_yield(T, rate_curve)``.
Scalar times return ``float``; ``ndarray`` times return an array of the same shape, the same formula per element.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.util.exceptions import ValidationError

ArrayLike = Union[float, np.ndarray]

#: Width of the forward used for a zero-time query on a rolled carry: one calendar second (identical to
#: the 0.18 intraday roll width, 1 / ``quantark.intraday.timestamp.SECONDS_PER_YEAR``; params does not import intraday).
_INSTANT = 1.0 / (365.0 * 86400.0)
#: Pillar lookup is exact by construction (the key-rate / vol-pillar convention).
_PILLAR_MATCH_ATOL = 1e-12


class CarryInput(Enum):
    """Which view a ``Carry`` object stores (the other one is derived from a rate curve)."""

    DIVIDEND = "dividend"
    CARRY = "carry"


def require_rate(rate_curve, what: str):
    """``rate_curve`` or a ``ValidationError`` saying which view needs it."""
    if rate_curve is None:
        raise ValidationError(f"{what} needs a rate curve (the other view is derived from rrf)")
    return rate_curve


def rate_values(rate_curve, times: np.ndarray) -> np.ndarray:
    """``r(T)`` for every entry of ``times``, through the curve's own array path when it has one.

    Only a dispatch failure (a scalar-only ``get_rate`` choking on the array: ``TypeError`` / ``ValueError``,
    or a scalar answer for an array query) falls back to per-element scalar calls -- the rule of the
    the 0.18 carry-curve dividend view; any other exception propagates.
    """
    try:
        out = np.asarray(rate_curve.get_rate(times), dtype=float)
    except (TypeError, ValueError):
        out = None
    if out is not None and out.shape == times.shape:
        return out
    return np.array([float(rate_curve.get_rate(float(t))) for t in times.reshape(-1)]).reshape(times.shape)


def elementwise(time_to_maturity, fn) -> ArrayLike:
    """Scalar in -> ``float``; array in -> the scalar ``fn`` applied element-wise (same shape)."""
    if np.ndim(time_to_maturity) == 0:
        return float(fn(float(time_to_maturity)))
    arr = np.asarray(time_to_maturity, dtype=float)
    out = np.array([fn(float(x)) for x in arr.reshape(-1)], dtype=float)
    return out.reshape(arr.shape)


def finite(value: float, name: str) -> float:
    """``float(value)``; ``ValidationError`` if it is not finite."""
    v = float(value)
    if not math.isfinite(v):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    return v


def validated_tenors(tenors: Sequence[float]) -> List[float]:
    """Sorted distinct finite tenors ``> 0`` (the rate family's knot rule)."""
    from quantark.param.rrf.rate_curve import validated_knot_tenors

    return validated_knot_tenors(tenors)


def pillar_index(pillars: Sequence[float], tenor: float, what: str) -> int:
    """Index of the pillar matching ``tenor`` (atol 1e-12); otherwise ``ValidationError``."""
    hits = np.where(np.isclose(np.asarray(pillars, dtype=float), float(tenor), rtol=0.0,
                               atol=_PILLAR_MATCH_ATOL))[0]
    if hits.size == 0:
        raise ValidationError(f"{tenor} is not a pillar of the {what} (pillars: {list(pillars)})")
    return int(hits[0])


def new_knots(existing: Sequence[float], tenors: Sequence[float]) -> List[float]:
    """The validated ``tenors`` that are not already (atol 1e-12) in ``existing``."""
    pillars = np.asarray(existing, dtype=float)
    return [t for t in validated_tenors(tenors)
            if not np.any(np.isclose(pillars, t, rtol=0.0, atol=_PILLAR_MATCH_ATOL))]


def check_knot_insertion(interpolation, extrapolation, knots: Sequence[float], times: Sequence[float], what: str):
    """Refuse a knot insertion that would move the curve (spec A10).

    Curve-preserving only for the schemes linear in the level (``LINEAR_ZERO``) or in the cumulative
    (``LOG_LINEAR_DF``). Under ``LINEAR_ZERO`` the long end also constrains where a knot may go:
    ``FLAT_FORWARD_CARRY`` continues the forward of the last two pillars (no knot after the second-to-last),
    ``ZERO_FORWARD_CARRY`` holds the cumulative, which a level-linear segment cannot (no knot after the last).
    """
    from quantark.param.curve.interpolation import CurveInterpolation
    from quantark.param.extrapolation import CarryExtrapolation

    if interpolation not in (CurveInterpolation.LINEAR_ZERO, CurveInterpolation.LOG_LINEAR_DF):
        raise ValidationError(
            f"with_knots would move a {interpolation.value} {what} between pillars; knot insertion is "
            "curve-preserving only for linear_zero and log_linear_df"
        )
    if not knots or interpolation is not CurveInterpolation.LINEAR_ZERO:
        return
    if extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY and len(times) >= 2 and max(knots) > times[-2]:
        raise ValidationError(
            f"linear_zero + flat_forward_carry: a knot after the second-to-last pillar ({times[-2]}) changes the "
            f"extrapolated forward; got {list(knots)}"
        )
    if extrapolation is CarryExtrapolation.ZERO_FORWARD_CARRY and max(knots) > times[-1]:
        raise ValidationError(
            f"linear_zero + zero_forward_carry: a knot after the last pillar ({times[-1]}) cannot hold the "
            f"cumulative; got {list(knots)}"
        )


def check_bucket(start: float, end: float, bump: float) -> Tuple[float, float, float]:
    """Validated ``(start, end, bump)`` of a forward bucket ``(start, end]``."""
    start, end, bump = float(start), float(end), float(bump)
    if not math.isfinite(start) or start < 0.0:
        raise ValidationError(f"bucket start must be finite and >= 0, got {start}")
    if not math.isfinite(end) or end <= start:
        raise ValidationError(f"bucket end must be finite and > start, got [{start}, {end}]")
    if not math.isfinite(bump):
        raise ValidationError(f"bump must be finite, got {bump}")
    return start, end, bump


def require_cumulative_linear(interpolation, what: str) -> None:
    """D11: a forward-bucket bump is exact only where the scheme is linear in the cumulative."""
    from quantark.param.curve.interpolation import CurveInterpolation

    if interpolation is not CurveInterpolation.LOG_LINEAR_DF:
        raise ValidationError(
            f"forward_bucket_bumped is exact only for log_linear_df (linear in the cumulative carry); this {what} "
            f"is {interpolation.value}"
        )


def bucket_increment(t: float, start: float, end: float, bump: float) -> float:
    """The cumulative added by a forward raised by ``bump`` on ``(start, end]``, at time ``t``."""
    if t <= start:
        return 0.0
    return bump * (min(t, end) - start)


def flat_bucket_pillars(start: float, end: float, horizon: Optional[float], minimum: int) -> List[float]:
    """Pillars a flat curve converts to for a forward-bucket bump (A9): the bucket ends plus ``horizon``."""
    pillars = {end}
    if start > 0.0:
        pillars.add(start)
    if horizon is not None:
        h = float(horizon)
        if not math.isfinite(h) or h <= 0.0:
            raise ValidationError(f"horizon must be finite and > 0, got {horizon}")
        pillars.add(h)
    if len(pillars) < minimum:
        raise ValidationError(
            f"a flat curve needs {minimum} pillars for this bucket; pass horizon= (the product maturity) to "
            f"place the long end, got bucket [{start}, {end}]"
        )
    return sorted(pillars)


def translated(knots: Sequence[float], dt: float) -> Tuple[float, ...]:
    """Knots seen ``dt`` later: moved back by ``dt``, those at or before the roll date dropped."""
    return tuple(float(t) - float(dt) for t in knots if float(t) - float(dt) > 0.0)


class Carry(ABC):
    """Dividend / futures carry: one stored primitive, two views (see the module docstring).

    Every member carries a post-interpolation ``q_shift`` (spec A1), identity by default: the dividend view
    is ``q(T) + q_shift`` exactly as the removed 0.18 dividend shift wrapper computed it, and the carry
    view moves by ``-q_shift``. Operations return params ``Carry`` objects and never mutate.
    """

    #: overridden per class (a dataclass field on the concrete classes)
    q_shift: float = 0.0

    # ----------------------------------------------------------------- what the object stores

    @property
    @abstractmethod
    def input_kind(self) -> CarryInput:
        """Which view this object stores (``DIVIDEND`` or ``CARRY``)."""

    @abstractmethod
    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        """The dividend view before ``q_shift``."""

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        """The carry view before ``q_shift`` (carry-input classes override)."""
        raise NotImplementedError  # pragma: no cover - only reached for carry input

    # ----------------------------------------------------------------- the two views

    def dividend_yield(self, time_to_maturity: ArrayLike, rate_curve=None) -> ArrayLike:
        """Continuously compounded dividend yield ``q(T)``; a carry-input object needs ``rate_curve``."""
        out = self._dividend_view(time_to_maturity, rate_curve)
        s = self.q_shift
        if s == 0.0:
            return out
        return out + float(s)

    def carry_yield(self, time_to_maturity: ArrayLike, rate_curve=None) -> ArrayLike:
        """Carry yield ``b(T) = r(T) - q(T)`` (``ln F/S / T``); a dividend-input object needs ``rate_curve``."""
        if self.input_kind is CarryInput.DIVIDEND:
            rate = require_rate(rate_curve, "the carry view of a dividend-input object")
            q = self.dividend_yield(time_to_maturity, rate_curve)
            if np.ndim(time_to_maturity) == 0:
                return float(rate.get_rate(float(time_to_maturity))) - q
            arr = np.asarray(time_to_maturity, dtype=float)
            return rate_values(rate, arr) - q
        out = self._carry_view(time_to_maturity, rate_curve)
        s = self.q_shift
        if s == 0.0:
            return out
        return out - float(s)

    def is_identically_zero(self) -> bool:
        """True only when the DIVIDEND view is exactly zero at every tenor (an exact ``== 0.0`` test,
        declared only by the class itself); False by default."""
        return False

    # ----------------------------------------------------------------- operations (spec C3)

    def adjusted(self, shift: float = 0.0) -> "Carry":
        """This object with ``shift`` added to ``q_shift`` (shifts accumulate); dividend view ``+ shift``."""
        s = finite(shift, "shift")
        return self._with_q_shift(self.q_shift + s)

    def parallel_shifted(self, shift: float) -> "Carry":
        """The dividend yield moved by ``shift`` at every tenor (a carry-input object's carry by ``-shift``).

        Classes that expressed the shift in their own parameters before 0.19.0 keep doing so; the default is
        the ``q_shift`` field (what the removed 0.18 dividend shift wrapper computed)."""
        return self.adjusted(shift)

    def rolled(self, dt: float) -> "Carry":
        """This carry seen ``dt`` years later: the cumulative re-based at ``dt`` (see ``RolledCarry``)."""
        from quantark.param.carry.composites import RolledCarry

        return RolledCarry(self, dt)

    def tail_stressed(self, last_tenor: float, rate_shift: float) -> "Carry":
        """Extra instantaneous dividend ``rate_shift`` beyond ``last_tenor`` (replay's tail stress)."""
        from quantark.param.carry.composites import TailStressedCarry

        return TailStressedCarry(self, last_tenor, rate_shift)

    def shape_stressed(self, start: float, end: float, log_forward_shift: float) -> "Carry":
        """A log-forward bump on ``[start, end]`` vanishing at both anchors (replay's shape stress)."""
        from quantark.param.carry.composites import ShapeStressedCarry

        return ShapeStressedCarry(self, start, end, log_forward_shift)

    def dividend_held(self, base_rate_curve) -> "Carry":
        """The object whose dividend view under ANY rate is this one's under ``base_rate_curve`` (A5)."""
        from quantark.param.carry.composites import DividendHeldCarry

        return DividendHeldCarry(self, base_rate_curve)

    def carry_invariant(self, base_rate_curve, *, futures_built: bool = False) -> "Carry":
        """The object whose dividend view under rate ``r`` is ``q_base(T) + (r(T) - r_base(T))`` (A5 / D8).

        ``futures_built=True`` is for the futures builders only: the result keeps declaring this object's law
        under any rate (see ``CarryInvariantCarry``)."""
        from quantark.param.carry.composites import CarryInvariantCarry

        return CarryInvariantCarry(self, base_rate_curve, futures_built=futures_built)

    def flattened(self, tenor: float, rate_curve=None) -> "Carry":
        """The flat dividend yield at this object's dividend view at ``tenor`` under ``rate_curve``:
        ``FlatDividendYield(q(tenor))`` (a ``q_shift`` folded into the level; the default ``|q| <= 1`` bound).

        What the risk stack's dividend stress replaces a carry object with no dividend nodes by (the 0.18 flat
        rebuild), so the stress hands its number back through ``with_node_values`` instead of constructing a
        market from this one's data (spec A11). A flat dividend yield overrides it (itself, or its folded level).
        """
        from quantark.param.carry.dividend import FlatDividendYield

        return FlatDividendYield(float(self.dividend_yield(tenor, rate_curve)))

    def describe(self):
        """The carry object's fingerprintable VALUE identity (what execution fingerprints); the object itself by
        default (a fingerprinter canonicalises a value dataclass, else reports it unfingerprintable). A flat
        dividend yield is its constant and a default-menu dividend curve its nodes (the values the pre-0.19.0
        classes summarised to)."""
        return self

    def _with_q_shift(self, q_shift: float) -> "Carry":
        import dataclasses

        return dataclasses.replace(self, q_shift=q_shift)

    # ----------------------------------------------------------------- capabilities (C6 / A3)

    def knots(self) -> Tuple[float, ...]:
        """Times where this object's own law may change (its pillars); ``()`` by default."""
        return ()

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """The declared law of the cumulative dividend ``q(T) T`` under ``rate_curve``; ``None`` = not declared."""
        return None

    def _carry_law(self) -> Optional[CumulativeLaw]:
        """The declared law of the cumulative carry ``B(T)`` (carry-input classes); ``None`` = not declared."""
        return None


def combined_carry_law(carry_law: Optional[CumulativeLaw], rate_curve) -> Optional[CumulativeLaw]:
    """Law of ``q T = R(T) - B(T)`` from a carry law and the rate it is read against (spec C6 / A3).

    Declared only for today's exact set (the removed 0.18 forward-carry-curve dividend view as continuous-KI read it,
    plus the default ``ZeroCurve`` and every ``LOG_LINEAR_DF`` carry law): the rate must be a ``FlatRateCurve`` or a ``ZeroCurve`` with a declared degree-1
    law -- ``LOG_LINEAR_DF`` under either long-end rule (the 0.18 log-linear rate class is its ``FLAT_ZERO_RATE``
    configuration; ``FLAT_FORWARD_RATE`` is the default); a ``zero_shift`` (the removed 0.18 parallel-shift wrapper,
    which continuous-KI unwrapped) keeps the law. Knots are the union, the degree the maximum.
    """
    if carry_law is None or rate_curve is None:
        return None
    from quantark.param.curve.zero_curve import ZeroCurve
    from quantark.param.rrf.rate_curve import FlatRateCurve

    rate = rate_curve
    if type(rate) not in (FlatRateCurve, ZeroCurve):
        return None
    rate_law = rate.log_discount_law()
    if rate_law is None or rate_law.degree != 1:
        return None
    knots = tuple(sorted({float(t) for t in carry_law.knots} | {float(t) for t in rate_law.knots}))
    return CumulativeLaw(knots, max(carry_law.degree, rate_law.degree))
