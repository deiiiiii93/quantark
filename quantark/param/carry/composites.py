"""Carry composites with no native pillar form (spec 0.19.0 C3 / D14; amendments A1, A3, A5, A13).

Returned only by the ``Carry`` operations; each declares its own capabilities and carries the A1 ``q_shift``.
The arithmetic is exactly the one of the class each replaces, so the T5 migration is bitwise:

* :class:`RolledCarry` -- intraday's 0.18 shifted dividend (``quantark/intraday/roll.py``);
* :class:`TailStressedCarry` / :class:`ShapeStressedCarry` -- replay's 0.18 displaced-dividend family
  (``quantark/backtest/replay/carry_stress.py``), on the dividend view of ANY carry base;
* :class:`DividendHeldCarry` / :class:`CarryInvariantCarry` -- RATE_KEYRATE's two conventions; the second is the
  removed 0.18 carry-invariant dividend class expression, and also what the futures builders return (a q curve
  built at a rate, holding the forward under any other rate).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry.base import (
    _INSTANT,
    ArrayLike,
    Carry,
    CarryInput,
    combined_carry_law,
    elementwise,
    finite,
    require_rate,
    translated,
)
from quantark.util.exceptions import ValidationError


def same_rate(a, b) -> bool:
    """``a`` and ``b`` are the same rate curve: the same object, or equal VALUES of the same class (a deep copy of
    the environment keeps its rate's value). Classes with their own ``__eq__`` compare with it; others compare
    their attributes (arrays element-wise, nested curves recursively). Undecidable -> ``False``."""
    return _same_value(a, b, depth=10)


def _same_value(a, b, depth: int) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, (int, float, str, bool, bytes, type(None))):
        return a == b
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and depth > 0 and all(_same_value(x, y, depth - 1) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and depth > 0 and all(_same_value(a[k], b[k], depth - 1) for k in a)
    if type(a).__eq__ is not object.__eq__:
        try:
            return bool(a == b)
        except Exception:  # noqa: BLE001 - an undecidable comparison is "not the same curve"
            return False
    if depth <= 0:
        return False
    try:
        va, vb = vars(a), vars(b)
    except TypeError:
        return False
    return _same_value(va, vb, depth - 1)


def _require_carry(base, name: str = "base") -> None:
    if not isinstance(base, Carry):
        raise ValidationError(f"{name} must be a params Carry object, got {type(base).__name__}")


# --------------------------------------------------------------------------- roll


@dataclass(frozen=True)
class RolledCarry(Carry):
    """``base`` seen ``dt`` years later, cumulative preserving.

    Dividend-input base -- exactly intraday's 0.18 shifted dividend::

        q'(t) = (C(t + dt) - C(dt)) / t,   C(x) = q(x) x for x > 0 else 0,   t <= 0 read at one second.

    Carry-input base -- the carry is rolled the same way, ``b'(t) t = K(t + dt) - K(dt)`` with ``K(x) = b(x) x``,
    and the dividend view reads the rate it is given: ``q'(t) = (r'(t) t - (K(t + dt) - K(dt))) / t``. With
    the environment's rate rolled too (``r' = r.rolled(dt)``) this is ``q' t = C(t + dt) - C(dt)`` for
    ``C = R - K``: the roll of the rate and of the carry agree.
    """

    base: Carry
    dt: float
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_carry(self.base)
        finite(self.dt, "dt")
        finite(self.q_shift, "q_shift")

    @property
    def input_kind(self) -> CarryInput:
        return self.base.input_kind

    def _base_cumulative(self, x: float) -> float:
        if x <= 0.0:
            return 0.0
        if self.base.input_kind is CarryInput.DIVIDEND:
            return float(self.base.dividend_yield(x, None)) * x
        return float(self.base.carry_yield(x, None)) * x

    def _rolled(self, t: float) -> float:
        t = float(t)
        if t <= 0.0:
            t = _INSTANT
        return (self._base_cumulative(t + self.dt) - self._base_cumulative(self.dt)) / t

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        if self.base.input_kind is CarryInput.DIVIDEND:
            return elementwise(time_to_maturity, self._rolled)
        rate = require_rate(rate_curve, "the dividend view of a rolled carry-input object")

        def q(t: float) -> float:
            t = float(t)
            if t <= 0.0:
                t = _INSTANT
            k = self._base_cumulative(t + self.dt) - self._base_cumulative(self.dt)
            return (float(rate.get_rate(t)) * t - k) / t

        return elementwise(time_to_maturity, q)

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        return elementwise(time_to_maturity, self._rolled)

    def parallel_shifted(self, shift: float) -> "RolledCarry":
        """The base moved by ``shift`` and rolled again (intraday's rule): the rolled dividend moves by ``shift``."""
        return RolledCarry(self.base.parallel_shifted(shift), self.dt, self.q_shift)

    def knots(self) -> Tuple[float, ...]:
        """The base's knots moved back by ``dt``; those at or before the roll date dropped."""
        return translated(self.base.knots(), self.dt)

    def _carry_law(self) -> Optional[CumulativeLaw]:
        if type(self) is not RolledCarry:
            return None
        base = self.base._carry_law()
        return None if base is None else CumulativeLaw(translated(base.knots, self.dt), base.degree)

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """Dividend input: the base's law translated (intraday's view). Carry input: the translated carry law
        combined with the (rolled) rate's law, declared only as ``combined_carry_law`` allows."""
        if type(self) is not RolledCarry:
            return None
        if self.base.input_kind is CarryInput.DIVIDEND:
            base = self.base.dividend_law(None)
            return None if base is None else CumulativeLaw(translated(base.knots, self.dt), base.degree)
        return combined_carry_law(self._carry_law(), rate_curve)


# --------------------------------------------------------------------------- carry stresses


def _displacement_increment(t: np.ndarray, displacement: np.ndarray, limit: float) -> np.ndarray:
    """``-L(t)/t`` for ``t > 0`` and the zero-limit rule (replay's the 0.18 replay displaced-dividend)."""
    increment = np.zeros_like(t)
    np.divide(-displacement, t, out=increment, where=t > 0.0)
    if limit != 0.0:
        increment = np.where(t > 0.0, increment, limit)
    return increment


class _DisplacedCarry(Carry):
    """``q(t) = q_base(t) - L(t)/t`` for a log-forward displacement ``L`` (input kind of the base).

    The dividend view is exactly replay's ``displaced-dividend arithmetic of 0.18`` with ``q_base`` the base's
    dividend view; a carry-input base's carry view is ``b_base(t) + L(t)/t`` (the forward displaced, so a rate
    bump still holds it).
    """

    base: Carry
    q_shift: float

    def _displacement(self, t: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def _limit_at_zero(self) -> float:
        return 0.0

    @property
    def input_kind(self) -> CarryInput:
        return self.base.input_kind

    def _increment(self, t: np.ndarray) -> np.ndarray:
        return _displacement_increment(t, self._displacement(t), self._limit_at_zero())

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        t = np.asarray(time_to_maturity, dtype=float)
        increment = self._increment(t)
        base = self.base.dividend_yield(t if t.ndim else float(t), rate_curve)
        out = np.asarray(base, dtype=float) + increment
        if t.ndim == 0:
            return float(out)
        return out

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        t = np.asarray(time_to_maturity, dtype=float)
        increment = self._increment(t)
        base = self.base.carry_yield(t if t.ndim else float(t), rate_curve)
        out = np.asarray(base, dtype=float) - increment
        if t.ndim == 0:
            return float(out)
        return out

    # capabilities (A3): today's stress adapters declare no law and expose no knots
    def knots(self) -> Tuple[float, ...]:
        return ()

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        return None


@dataclass(frozen=True)
class TailStressedCarry(_DisplacedCarry):
    """Extra instantaneous dividend ``rate_shift`` beyond ``last_tenor``: ``L(t) = -rate_shift (t - T_n)^+``."""

    base: Carry
    last_tenor: float
    rate_shift: float
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_carry(self.base)
        if not math.isfinite(float(self.last_tenor)) or float(self.last_tenor) <= 0.0:
            raise ValidationError("last_tenor must be finite and positive")
        if not math.isfinite(float(self.rate_shift)):
            raise ValidationError("rate_shift must be finite")
        object.__setattr__(self, "last_tenor", float(self.last_tenor))
        object.__setattr__(self, "rate_shift", float(self.rate_shift))
        finite(self.q_shift, "q_shift")

    def _displacement(self, t: np.ndarray) -> np.ndarray:
        return -self.rate_shift * np.maximum(t - self.last_tenor, 0.0)


@dataclass(frozen=True)
class ShapeStressedCarry(_DisplacedCarry):
    """Log-forward bump ``L(t) = eps 4u(1-u)`` on ``[start, end]`` (``u = (t - start)/(end - start)``), zero
    outside; at ``t = 0`` with ``start = 0`` the dividend increment is the limit ``-4 eps / end``."""

    base: Carry
    start: float
    end: float
    log_forward_shift: float
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_carry(self.base)
        start, end = float(self.start), float(self.end)
        if not math.isfinite(start) or start < 0.0:
            raise ValidationError("shape interval start must be finite and >= 0")
        if not math.isfinite(end) or end <= start:
            raise ValidationError("shape interval must have positive width")
        if not math.isfinite(float(self.log_forward_shift)):
            raise ValidationError("log_forward_shift must be finite")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "log_forward_shift", float(self.log_forward_shift))
        finite(self.q_shift, "q_shift")

    def _displacement(self, t: np.ndarray) -> np.ndarray:
        u = np.zeros_like(t)
        inside = (t > self.start) & (t < self.end)
        np.divide(t - self.start, self.end - self.start, out=u, where=inside)
        return np.where(inside, self.log_forward_shift * 4.0 * u * (1.0 - u), 0.0)

    def _limit_at_zero(self) -> float:
        if self.start != 0.0:
            return 0.0
        return -4.0 * self.log_forward_shift / self.end


# --------------------------------------------------------------------------- RATE_KEYRATE conventions (A5)


@dataclass(frozen=True)
class DividendHeldCarry(Carry):
    """Dividend view under ANY rate = ``base.dividend_yield(T, base_rate_curve)`` (dividend input): a rate bump
    moves only the discounting and the forward (RATE_KEYRATE ``DIVIDEND_HELD``)."""

    base: Carry
    base_rate_curve: object
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_carry(self.base)
        if self.base_rate_curve is None:
            raise ValidationError("base_rate_curve is required")
        finite(self.q_shift, "q_shift")

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.DIVIDEND

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        return self.base.dividend_yield(time_to_maturity, self.base_rate_curve)

    def knots(self) -> Tuple[float, ...]:
        """The base's knots, plus the base rate's when the base is carry input (its q depends on that rate)."""
        from quantark.param.capabilities import dividend_knots

        return dividend_knots(self.base, self.base_rate_curve)

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """The base's law under ``base_rate_curve`` (whatever rate is passed)."""
        if type(self) is not DividendHeldCarry:
            return None
        return self.base.dividend_law(self.base_rate_curve)


@dataclass(frozen=True)
class CarryInvariantCarry(Carry):
    """Dividend view under rate ``r``: ``q_base(T) + (r(T) - r_base(T))`` with ``q_base`` the base's view under
    ``base_rate_curve`` -- exactly the removed 0.18 carry-invariant dividend class (incl. its array fallback). The
    carry ``r - q`` is held (carry input): a rate bump is pure discounting (RATE_KEYRATE ``CARRY_INVARIANT``).

    The futures builders return it over the q curve they build at their rate (T5 ruling): under that rate the
    dividend view is ``q_base(T) + 0.0`` (the 0.18 futures q curve, bitwise), under any other the forward is held.

    Capabilities: under the base rate (``same_rate``) the object IS its base's dividend view there, so it answers
    the base's knots and law; under any other rate it declares no law and no knots of its own (the 0.18 class).
    The base's pillar data and node operations are exposed through the wrapper (re-wrapped on the same base rate),
    so node-aligned risk and node stresses act on the q curve the builder made.
    """

    base: Carry
    base_rate_curve: object
    q_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_carry(self.base)
        if self.base_rate_curve is None:
            raise ValidationError("base_rate_curve is required")
        finite(self.q_shift, "q_shift")

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.CARRY

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        bumped = require_rate(rate_curve, "the dividend view of a carry-invariant object")
        t = time_to_maturity
        base_q = self.base.dividend_yield(t, self.base_rate_curve)
        try:
            return base_q + (bumped.get_rate(t) - self.base_rate_curve.get_rate(t))
        except (TypeError, ValueError):
            # array input on a scalar-only rate curve: evaluate the rate difference pointwise (the 0.18 class
            # caught TypeError only, so scalar-only pillar curves raised ValueError and callers looped per point;
            # the values are the same, T5 ruling: the futures builders' arrays must work)
            if np.ndim(t) == 0:
                raise
            arr = np.asarray(t, dtype=float)
            delta = np.array(
                [bumped.get_rate(float(x)) - self.base_rate_curve.get_rate(float(x)) for x in arr.ravel()]
            ).reshape(arr.shape)
            return base_q + delta

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        return self.base.carry_yield(time_to_maturity, self.base_rate_curve)

    # ----------------------------------------------------------------- the base's pillar data and node ops

    def _base_attr(self, name: str):
        try:
            return getattr(self.base, name)
        except AttributeError:
            raise AttributeError(f"the base of this carry-invariant object has no {name!r}") from None

    @property
    def times(self):
        return self._base_attr("times")

    @property
    def yields(self):
        return self._base_attr("yields")

    @property
    def node_roles(self):
        return self._base_attr("node_roles")

    @property
    def last_observable_tenor(self):
        return self._base_attr("last_observable_tenor")

    @property
    def node_values(self):
        return self._base_attr("node_values")

    def _rewrapped(self, base: Carry) -> "CarryInvariantCarry":
        return CarryInvariantCarry(base, self.base_rate_curve, self.q_shift)

    def with_node_values(self, values) -> "CarryInvariantCarry":
        """The base's ``with_node_values``, re-wrapped on the same base rate."""
        return self._rewrapped(self._base_attr("with_node_values")(values))

    def pillar_bumped(self, tenor: float, bump: float) -> "CarryInvariantCarry":
        """The base's ``pillar_bumped`` (the q node under the base rate), re-wrapped on the same base rate."""
        return self._rewrapped(self._base_attr("pillar_bumped")(tenor, bump))

    # ----------------------------------------------------------------- capabilities (A3)

    def knots(self) -> Tuple[float, ...]:
        # the removed 0.18 carry-invariant dividend class exposed none; under the base rate see dividend_knots_under
        return ()

    def dividend_knots_under(self, rate_curve) -> Tuple[float, ...]:
        """Knots of the dividend view under ``rate_curve``: the base's (with its base rate) when ``rate_curve`` is
        the base rate, else the 0.18 answer (no own knots; the rate's, as for any carry input)."""
        from quantark.param.capabilities import dividend_knots, rate_knots

        if same_rate(rate_curve, self.base_rate_curve):
            return dividend_knots(self.base, self.base_rate_curve)
        return tuple(sorted({float(t) for t in rate_knots(rate_curve)}))

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """The base's law under the base rate (the view IS the base's there); none under any other rate."""
        if same_rate(rate_curve, self.base_rate_curve):
            return self.base.dividend_law(self.base_rate_curve)
        return None
