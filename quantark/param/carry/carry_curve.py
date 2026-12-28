"""Carry-input objects (spec 0.19.0 C4; amendments A1, A3, A4, A9-A11, A16, A18).

``FlatCarryYield`` replaces the 0.18 flat basis class / the 0.18 zero basis class; ``CarryCurve`` (moved here from
``quantark.param.curve.carry_curve``) absorbs the 0.18 forward carry curve and the 0.18 term basis class. Both store
the futures carry and derive the dividend view from the rate curve passed in, so a rate bump holds the forward.

``CarryCurve`` stores nodes ``(T_i, B_i)`` with ``B = ln F(0,T)/S0`` (``B(0) = 0`` implicit) and reads the
``CurveInterpolation`` schemes in carry space (level = zero carry yield ``b = B/T``, cumulative = ``B``):

* ``LOG_LINEAR_DF`` (the default) is linear in ``B`` through ``(0, 0)``. Up to the last node it runs the removed
  the 0.18 forward carry curve arithmetic verbatim (``np.interp`` on the raw ``B`` with ``B(0) = 0`` prepended); its
  long end is 0.18 forward carry curve's (``FLAT_FORWARD_CARRY``: ``B_n + slope (T - T_n)`` with the raw last-segment
  slope; ``ZERO_FORWARD_CARRY``: ``B_n``) and the kernel's ``b_n T`` for ``FLAT_CARRY_YIELD``. Spec A4: where
  the shared kernel and 0.18 forward carry curve differed by rounding, 0.18 forward carry curve wins (sanctioned move 5).
* ``LINEAR_ZERO`` / ``CUBIC_ZERO`` / ``LOG_CUBIC_DF`` run the shared ``TermInterpolator`` unchanged.
* ``MONOTONE_CONVEX`` raises (its positivity step assumes positive forwards; forward carry is signed).

Dividend view ``q(T) = (r(T) T - B(T)) / T``: for the two 0.18 forward carry curve configurations
(``LOG_LINEAR_DF`` + ``FLAT_FORWARD_CARRY`` / ``ZERO_FORWARD_CARRY``) exactly the removed
the 0.18 carry-curve dividend view (scalar formula; arrays element by element through it); for every other
configuration exactly the 0.18 carry-curve dividend view (vectorised). Scalar ``T <= 0`` raises; array
entries at ``T <= 0`` are ``0.0`` (grid samplers weight by ``q T``).
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

import numpy as np

from quantark.param.capabilities import CumulativeLaw
from quantark.param.carry.base import (
    ArrayLike,
    Carry,
    CarryInput,
    bucket_increment,
    check_bucket,
    check_knot_insertion,
    combined_carry_law,
    finite,
    flat_bucket_pillars,
    new_knots,
    pillar_index,
    rate_values,
    require_cumulative_linear,
    require_rate,
    validated_tenors,
)
from quantark.param.curve.interpolation import CurveInterpolation, TermInterpolator, long_end_rule
from quantark.param.extrapolation import CarryExtrapolation
from quantark.param.node_roles import NodeRole
from quantark.util.exceptions import ValidationError

#: The removed 0.18 forward carry curve's two long-end rules: under LOG_LINEAR_DF these configurations ARE that class.
_LEGACY_TAILS = frozenset({CarryExtrapolation.FLAT_FORWARD_CARRY, CarryExtrapolation.ZERO_FORWARD_CARRY})
#: Long-end rules under which shifting every node yield by ``s`` is the exact ``q + s`` everywhere.
_NODE_SHIFT_EXACT_TAILS = frozenset({CarryExtrapolation.FLAT_FORWARD_CARRY, CarryExtrapolation.FLAT_CARRY_YIELD})
_FLAT_LAW = CumulativeLaw((), 1)


class FlatCarryYield(Carry):
    """Constant futures carry yield ``b`` (carry input): ``F(0,T) = S0 exp(b T)``.

    Args:
        carry_yield: the yield ``b``; ``|b| <= 0.5`` (the removed 0.18 flat basis class's sanity bound).
        q_shift: post-interpolation dividend shift (A1): the carry view is ``b - q_shift``.

    The dividend view is ``r(T) - b`` (new arithmetic: nothing priced off a basis object before 0.19.0).
    Immutable; the value is read as :attr:`level`.
    """

    def __init__(self, carry_yield: float, q_shift: float = 0.0) -> None:
        if not np.isfinite(carry_yield):
            raise ValidationError(f"Carry yield must be finite, got {carry_yield}")
        if abs(carry_yield) > 0.50:
            raise ValidationError(f"Carry yield seems unreasonably high: {carry_yield:.2%}")
        object.__setattr__(self, "_level", carry_yield)
        object.__setattr__(self, "_q_shift", finite(q_shift, "q_shift"))

    def __setattr__(self, name, value):
        raise AttributeError("FlatCarryYield is immutable")

    def __reduce__(self):
        return (type(self), (self._level, self._q_shift))

    def __eq__(self, other) -> bool:
        return type(other) is type(self) and other._level == self._level and other._q_shift == self._q_shift

    def __hash__(self) -> int:
        return hash((type(self), self._level, self._q_shift))

    @property
    def level(self) -> float:
        """The carry yield ``b`` (before ``q_shift``)."""
        return self._level

    @property
    def q_shift(self) -> float:  # type: ignore[override]
        return self._q_shift

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.CARRY

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        # scalar: the stored value itself (exactly 0.18 flat basis reader); array: the value per entry
        if np.ndim(time_to_maturity) == 0:
            return self._level
        return np.full(np.shape(time_to_maturity), float(self._level))

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        rate = require_rate(rate_curve, "the dividend view of a carry-input object")
        if np.ndim(time_to_maturity) == 0:
            return float(rate.get_rate(float(time_to_maturity))) - self._level
        arr = np.asarray(time_to_maturity, dtype=float)
        return rate_values(rate, arr) - self._level

    def _with_q_shift(self, q_shift: float) -> "FlatCarryYield":
        return FlatCarryYield(self._level, q_shift)

    # ----------------------------------------------------------------- operations

    def parallel_shifted(self, shift: float) -> "FlatCarryYield":
        """The dividend moved by ``shift``: the carry moved by ``-shift`` (``FlatCarryYield(b - shift)``)."""
        return FlatCarryYield(self._level - shift, self._q_shift)

    def pillar_bumped(self, tenor: float, bump: float):
        raise ValidationError("a flat carry yield has no pillars: convert it with with_knots(tenors) first (spec D10)")

    def with_knots(
        self,
        tenors: Sequence[float],
        interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
        extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_CARRY_YIELD,
    ) -> "CarryCurve":
        """This flat carry as a carry curve with nodes at ``tenors`` (at least 2), ``q_shift`` kept (spec D10 / A10).

        The default scheme is ``CarryCurve.from_yields(tenors, [b] * n)`` (``LINEAR_ZERO`` + ``FLAT_CARRY_YIELD``):
        the carry view is bitwise flat; the dividend view ``(r T - B) / T`` equals ``r - b`` up to rounding. Any
        other scheme is ``CarryCurve([(T_i, b T_i)], interpolation, extrapolation)`` -- with ``LOG_LINEAR_DF`` +
        ``FLAT_FORWARD_CARRY`` the cumulative-linear form :meth:`forward_bucket_bumped` converts to (A9).
        """
        times = validated_tenors(tenors)
        if len(times) < 2:
            raise ValidationError("with_knots needs at least 2 tenors (a carry-yield curve has >= 2 points)")
        if (interpolation is CurveInterpolation.LINEAR_ZERO
                and extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD):
            return CarryCurve.from_yields(times, [float(self._level)] * len(times))._with_q_shift(self._q_shift)
        return CarryCurve([(t, float(self._level) * t) for t in times], interpolation=interpolation,
                          extrapolation=extrapolation)._with_q_shift(self._q_shift)

    def forward_bucket_bumped(self, start: float, end: float, bump: float,
                              horizon: Optional[float] = None) -> "CarryCurve":
        """Forward dividend raised by ``bump`` on ``(start, end]`` (A9): converts to a default
        ``CarryCurve`` (``LOG_LINEAR_DF`` + ``FLAT_FORWARD_CARRY``) with nodes ``B = b T`` at the bucket ends and
        ``horizon``, then bumps (the carry falls by ``bump`` over the bucket)."""
        start, end, bump = check_bucket(start, end, bump)
        pillars = flat_bucket_pillars(start, end, horizon, minimum=2)
        curve = self.with_knots(pillars, CurveInterpolation.LOG_LINEAR_DF, CarryExtrapolation.FLAT_FORWARD_CARRY)
        return curve.forward_bucket_bumped(start, end, bump)

    # ----------------------------------------------------------------- capabilities

    def _carry_law(self) -> Optional[CumulativeLaw]:
        return _FLAT_LAW if type(self) is FlatCarryYield else None

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """``q T = R(T) - b T``: the rate's law with degree >= 1 (see ``combined_carry_law``)."""
        return combined_carry_law(self._carry_law(), rate_curve)

    def __repr__(self) -> str:
        shift = f", q_shift={self._q_shift!r}" if self._q_shift != 0.0 else ""
        return f"FlatCarryYield(carry={self._level:.4f}{shift})"


class CarryCurve(Carry):
    """Cumulative log-carry curve on nodes ``(T_i, B_i)`` (carry input); schemes in the module docstring.

    Args:
        nodes: ``(time, B)`` pairs with ``B = log(F(0, T)/S0)``, any order; times ``> 0`` (``B(0) = 0`` is
            implicit) and distinct.
        interpolation: the scheme read in carry space (default ``LOG_LINEAR_DF``).
        extrapolation: ``FLAT_FORWARD_CARRY`` (default: the last segment's ``dB/dt`` continues),
            ``ZERO_FORWARD_CARRY`` (``B`` flat beyond the last node) or ``FLAT_CARRY_YIELD`` (``B/T`` held).
        node_roles: optional per-node provenance metadata (aligned with the SORTED nodes).
        last_observable_tenor: last market-observable tenor; defaults to the last node.
        valuation_date: clock anchor of the time axis (``None`` = numeric axis).
        q_shift: post-interpolation dividend shift (A1), identity by default.

    Constructors: from ``B`` nodes (this one), :meth:`from_yields` (carry yields, replaces
    the 0.18 term basis class), :meth:`from_forward_nodes`, :meth:`from_index_futures` and
    :meth:`from_futures_quotes`. The curve is immutable: edits go through the operations.
    """

    def __init__(
        self,
        nodes: Sequence[Tuple[float, float]],
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
        extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_FORWARD_CARRY,
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
        valuation_date: Optional[datetime] = None,
        q_shift: float = 0.0,
        _levels: Optional[Sequence[float]] = None,
        dropped_quotes: Sequence = (),
    ) -> None:
        if not isinstance(interpolation, CurveInterpolation):
            raise ValidationError(f"interpolation must be a CurveInterpolation, got {interpolation!r}")
        if interpolation is CurveInterpolation.MONOTONE_CONVEX:
            raise ValidationError(
                "MONOTONE_CONVEX is not defined for carry curves: its positivity step "
                "assumes positive forwards, and forward carry is signed"
            )
        if not isinstance(extrapolation, CarryExtrapolation):
            raise ValidationError(f"extrapolation must be a CarryExtrapolation, got {extrapolation!r}")
        pairs = [(float(t), float(b)) for t, b in nodes]
        if not pairs:
            raise ValidationError("CarryCurve needs at least one node")
        pairs.sort(key=lambda p: p[0])
        times = np.array([p[0] for p in pairs])
        carries = np.array([p[1] for p in pairs])
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(carries)):
            raise ValidationError("node times and carries must be finite")
        if np.any(times <= 0.0):
            raise ValidationError("node times must be > 0 (B(0) = 0 is implicit)")
        if times.size > 1 and np.any(np.diff(times) <= 0.0):
            dup = times[1:][np.diff(times) <= 0.0][0]
            raise ValidationError(f"duplicate node time {dup}")

        self._nodes: Tuple[Tuple[float, float], ...] = tuple(pairs)
        self.interpolation = interpolation
        self.extrapolation = extrapolation
        self.node_roles = node_roles
        self.last_observable_tenor = (
            float(last_observable_tenor) if last_observable_tenor is not None else float(times[-1])
        )
        self.valuation_date = valuation_date
        #: futures quotes the builder left out (``DroppedFuturesQuote``); a record only
        self.dropped_quotes = tuple(dropped_quotes)
        self._q_shift = finite(q_shift, "q_shift")
        levels = carries / times if _levels is None else np.asarray(list(_levels), dtype=float)
        # ``_levels``: the carry yields a from_yields curve was quoted in, kept exactly (its carry view is the
        # removed 0.18 term basis class's np.interp on them); otherwise the kernel's B_i / T_i
        self._levels = levels
        self._times = times
        self._interp = TermInterpolator(times, levels, interpolation, long_end_rule(extrapolation))
        # the 0.18 forward carry curve arithmetic: raw B with B(0) = 0 prepended
        self._tk = np.concatenate([[0.0], times])
        self._bk = np.concatenate([[0.0], carries])

    # ----------------------------------------------------------------- constructors

    @classmethod
    def from_yields(
        cls,
        times: Sequence[float],
        yields: Sequence[float],
        interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
        extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_CARRY_YIELD,
        node_roles=None,
        last_observable_tenor: Optional[float] = None,
        valuation_date: Optional[datetime] = None,
    ) -> "CarryCurve":
        """A carry curve quoted in carry yields ``b_i`` at ``times`` (replaces the 0.18 term basis class).

        The removed class's validation (>= 2 points, times > 0 strictly increasing, finite yields). With the
        defaults the carry view is exactly its ``np.interp`` on ``b`` with flat ends; nodes are ``B_i = b_i T_i``.
        """
        if len(times) != len(yields):
            raise ValidationError("times and yields must have the same length.")
        if len(times) < 2:
            raise ValidationError("times must have at least 2 points.")
        if any(t <= 0 for t in times):
            raise ValidationError("times must be positive.")
        if any(times[i] >= times[i + 1] for i in range(len(times) - 1)):
            raise ValidationError("times must be strictly increasing.")
        if any(not np.isfinite(y) for y in yields):
            raise ValidationError("basis yields must be finite.")
        ts = [float(t) for t in times]
        ys = [float(y) for y in yields]
        return cls(
            [(t, y * t) for t, y in zip(ts, ys)],
            interpolation=interpolation,
            extrapolation=extrapolation,
            node_roles=node_roles,
            last_observable_tenor=last_observable_tenor,
            valuation_date=valuation_date,
            _levels=ys,
        )

    @classmethod
    def from_forward_nodes(cls, s0: float, nodes: Sequence[Tuple[float, float]]) -> "CarryCurve":
        """Nodes ``B_i = ln(F_i / s0)`` from ``(T_i, F_i)`` (0.18 forward carry curve's constructor, default config)."""
        if float(s0) <= 0.0:
            raise ValidationError("s0 must be positive")
        return cls([(float(T), float(np.log(float(F) / float(s0)))) for T, F in nodes])

    @classmethod
    def from_dividend_yields(cls, times: Sequence[float], yields: Sequence[float], rate: float) -> "CarryCurve":
        """Nodes ``B_i = (r - q_i) T_i`` from dividend yields ``q_i`` quoted against the flat rate level ``rate``
        (default config). Replay's option-forward tail: its pillars come back as ``q_i = r - ln(F_i/S)/T_i`` for
        the rate they were asked at, so the nodes are the parity carries whatever the rate."""
        r = float(rate)
        return cls([(float(t), (r - float(q)) * float(t)) for t, q in zip(times, yields)])

    @classmethod
    def from_index_futures(cls, futures_curve, rate_curve) -> "CarryCurve":
        """``B(T_i) = (r(T_i) - q_i) T_i`` from an ``IndexFuturesCurve``'s implied yields (0.18 forward carry curve's).
        Quotes beyond 100 % are left out and recorded in ``dropped_quotes`` (``IndexFuturesCurve.admitted``)."""
        futures_curve = futures_curve.admitted(rate_curve)
        qs = futures_curve.implied_yields(rate_curve)
        nodes = [
            (float(quote.maturity), (float(rate_curve.get_rate(quote.maturity)) - float(q)) * float(quote.maturity))
            for quote, q in zip(futures_curve.quotes, qs)
        ]
        return cls(nodes, dropped_quotes=futures_curve.dropped_quotes)

    @classmethod
    def from_futures_quotes(
        cls,
        spot: float,
        quotes: Sequence,
        rate_curve,
        interpolation: CurveInterpolation = CurveInterpolation.LOG_LINEAR_DF,
        extrapolation: CarryExtrapolation = CarryExtrapolation.FLAT_FORWARD_CARRY,
        valuation_date: Optional[datetime] = None,
    ) -> "CarryCurve":
        """Nodes ``B = ln(F/S)`` from ``FuturesQuote`` / ``OptionPairQuote`` (``build_carry_curve``)."""
        from quantark.param.curve.bootstrap import build_carry_curve

        return build_carry_curve(spot, quotes, rate_curve, interpolation=interpolation,
                                 extrapolation=extrapolation, valuation_date=valuation_date)

    # ----------------------------------------------------------------- nodes

    @property
    def nodes(self) -> List[Tuple[float, float]]:
        """Sorted ``(time, B)`` nodes (a copy)."""
        return list(self._nodes)

    @property
    def tenors(self) -> List[float]:
        """Node times (sorted)."""
        return [n[0] for n in self._nodes]

    @property
    def carries(self) -> List[float]:
        """Node cumulative carries ``B_i`` (sorted by time)."""
        return [n[1] for n in self._nodes]

    @property
    def node_values(self) -> Tuple[float, ...]:
        """The stored primitive at the nodes: the cumulative carries ``B_i``."""
        return tuple(n[1] for n in self._nodes)

    @property
    def q_shift(self) -> float:  # type: ignore[override]
        return self._q_shift

    @property
    def input_kind(self) -> CarryInput:
        return CarryInput.CARRY

    @property
    def _legacy(self) -> bool:
        """The two 0.18 forward carry curve configurations (LOG_LINEAR_DF + FLAT_FORWARD / ZERO_FORWARD carry)."""
        return self.interpolation is CurveInterpolation.LOG_LINEAR_DF and self.extrapolation in _LEGACY_TAILS

    # ----------------------------------------------------------------- evaluation

    def carry(self, T: ArrayLike) -> ArrayLike:
        """``B(T)``; ``B(0) = 0``; ``T < 0`` raises ``ValidationError``."""
        if self.interpolation is not CurveInterpolation.LOG_LINEAR_DF:
            return self._interp.cumulative(T)
        arr = np.asarray(T, dtype=float)
        flat = arr.reshape(-1)
        if not np.all(np.isfinite(flat)):
            raise ValidationError("times must be finite")
        if np.any(flat < 0.0):
            raise ValidationError("times must be non-negative")
        t_n = self._tk[-1]
        if arr.ndim == 0:
            t = float(arr)
            if t <= t_n:
                return float(np.interp(t, self._tk, self._bk))
            return float(self._long_carry(np.array([t]))[0])
        out = np.empty_like(flat)
        inside = flat <= t_n
        if np.any(inside):
            out[inside] = np.interp(flat[inside], self._tk, self._bk)
        if np.any(~inside):
            out[~inside] = self._long_carry(flat[~inside])
        return out.reshape(arr.shape)

    def _long_carry(self, t: np.ndarray) -> np.ndarray:
        if self.extrapolation is CarryExtrapolation.ZERO_FORWARD_CARRY:
            return np.full_like(t, self._bk[-1])
        if self.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY:
            # 0.18 forward carry curve: the raw last-segment slope continues (continuous at the last node)
            slope = (self._bk[-1] - self._bk[-2]) / (self._tk[-1] - self._tk[-2])
            return self._bk[-1] + slope * (t - self._tk[-1])
        return np.asarray(self._interp.cumulative(t), dtype=float)  # FLAT_CARRY_YIELD: the kernel's b_n T

    def forward(self, s0: float, T: ArrayLike) -> ArrayLike:
        """``F(0, T) = S0 · exp(B(T))``."""
        b = self.carry(T)
        if isinstance(b, np.ndarray):
            return float(s0) * np.exp(b)
        return float(s0) * float(np.exp(b))

    def forward_carry(self, T: ArrayLike) -> ArrayLike:
        """Right-continuous instantaneous forward carry ``dB/dt+``."""
        if self.interpolation is not CurveInterpolation.LOG_LINEAR_DF:
            return self._interp.forward(T)
        arr = np.asarray(T, dtype=float)
        flat = arr.reshape(-1)
        if not np.all(np.isfinite(flat)) or np.any(flat < 0.0):
            raise ValidationError("times must be finite and non-negative")
        slopes = np.diff(self._bk) / np.diff(self._tk)
        t_n = self._tk[-1]
        out = np.empty_like(flat)
        inside = flat < t_n
        if np.any(inside):
            idx = np.searchsorted(self._tk, flat[inside], side="right")
            out[inside] = slopes[idx - 1]
        if np.any(~inside):
            if self.extrapolation is CarryExtrapolation.FLAT_FORWARD_CARRY:
                out[~inside] = slopes[-1]
            elif self.extrapolation is CarryExtrapolation.ZERO_FORWARD_CARRY:
                out[~inside] = 0.0
            else:
                out[~inside] = np.asarray(self._interp.forward(flat[~inside]), dtype=float)
        if arr.ndim == 0:
            return float(out[0])
        return out.reshape(arr.shape)

    def interval_carry(self, t0: float, t1: float) -> float:
        """``(B(t1) - B(t0)) / (t1 - t0)``; for ``t1 == t0`` the forward carry ``dB/dt+(t0)``."""
        t0, t1 = float(t0), float(t1)
        if t1 < t0:
            raise ValidationError("t1 must be >= t0")
        if t1 == t0:
            return float(self.forward_carry(t0))
        return (float(self.carry(t1)) - float(self.carry(t0))) / (t1 - t0)

    def _carry_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        """``b(T) = B(T) / T``; at ``T = 0`` the right limit ``dB/dt+(0)``. Under ``LINEAR_ZERO`` the level is
        ``np.interp`` on the node yields up to the last node (and beyond it under ``FLAT_CARRY_YIELD``)."""
        arr = np.asarray(time_to_maturity, dtype=float)
        flat = arr.reshape(-1)
        if not np.all(np.isfinite(flat)) or np.any(flat < 0.0):
            raise ValidationError("times must be finite and non-negative")
        out = np.empty_like(flat)
        if self.interpolation is CurveInterpolation.LINEAR_ZERO:
            level = flat <= self._times[-1]
            if self.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD:
                level = np.ones_like(flat, dtype=bool)
            out[level] = np.interp(flat[level], self._times, self._levels)
            rest = ~level
        else:
            zero = flat == 0.0
            if np.any(zero):
                out[zero] = np.asarray(self.forward_carry(flat[zero]), dtype=float)
            rest = ~zero
        if np.any(rest):
            tr = flat[rest]
            out[rest] = np.asarray(self.carry(tr), dtype=float) / tr
        if arr.ndim == 0:
            return float(out[0])
        return out.reshape(arr.shape)

    def _dividend_view(self, time_to_maturity, rate_curve) -> ArrayLike:
        rate = require_rate(rate_curve, "the dividend view of a carry-input object")
        if self._legacy:
            return self._legacy_view(time_to_maturity, rate)
        arr = np.asarray(time_to_maturity, dtype=float)
        if arr.ndim == 0:
            t = float(arr)
            if t <= 0.0:
                raise ValidationError(f"carry-implied yield needs T > 0, got {t}")
            r = float(rate.get_rate(t))
            return (r * t - float(self.carry(t))) / t
        flat = arr.reshape(-1)
        out = np.zeros_like(flat)
        pos = flat > 0.0
        if np.any(pos):
            tp = flat[pos]
            r = rate_values(rate, tp)
            b = np.asarray(self.carry(tp), dtype=float)
            out[pos] = (r * tp - b) / tp
        return out.reshape(arr.shape)

    def _legacy_view(self, time_to_maturity, rate) -> ArrayLike:
        """Exactly the removed ``carry-curve dividend view of 0.18``."""
        t = time_to_maturity
        if np.ndim(t) == 0:
            t = float(t)
            if t <= 0.0:
                raise ValidationError(f"carry-implied yield needs T > 0, got {t}")
            return (float(rate.get_rate(t)) * t - self.carry(t)) / t
        arr = np.asarray(t, dtype=float)
        out = np.zeros_like(arr)
        pos = arr > 0.0
        for idx in np.flatnonzero(pos):
            ti = float(arr.flat[idx])
            out.flat[idx] = (float(rate.get_rate(ti)) * ti - self.carry(ti)) / ti
        return out

    # ----------------------------------------------------------------- derived curves

    def _plain_rebuilt(self, nodes, *, q_shift: Optional[float] = None, node_roles="keep", interpolation=None,
                       extrapolation=None) -> "CarryCurve":
        """A plain ``CarryCurve`` on ``nodes`` with this curve's configuration (overrides as given)."""
        return CarryCurve(
            nodes,
            interpolation=self.interpolation if interpolation is None else interpolation,
            extrapolation=self.extrapolation if extrapolation is None else extrapolation,
            node_roles=self.node_roles if node_roles == "keep" else node_roles,
            last_observable_tenor=self.last_observable_tenor,
            valuation_date=self.valuation_date,
            q_shift=self._q_shift if q_shift is None else q_shift,
            dropped_quotes=self.dropped_quotes,
        )

    def _rebuilt(self, nodes, **overrides) -> "CarryCurve":
        """``_plain_rebuilt``; a subclass keeps its type and its own attributes: a shallow copy of it takes the
        rebuilt curve's state (written through ``vars``, so a frozen / setattr-guarded subclass works too)."""
        plain = self._plain_rebuilt(nodes, **overrides)
        if type(self) is CarryCurve:
            return plain
        new = copy.copy(self)
        vars(new).update(vars(plain))
        return new

    def _with_new_nodes(self, nodes, *, node_roles="keep") -> "CarryCurve":
        """The same curve on ``nodes`` through :meth:`with_nodes` -- the hook a subclass whose state derives from the
        nodes overrides (the 2Y study's converging tail) -- with ``node_roles`` replaced when given."""
        if type(self) is CarryCurve:
            return self._rebuilt(nodes, node_roles=node_roles)
        new = self.with_nodes(nodes)
        if node_roles != "keep":
            vars(new)["node_roles"] = node_roles
        return new

    def with_nodes(self, nodes: Sequence[Tuple[float, float]]) -> "CarryCurve":
        """A new curve on ``nodes`` with this curve's configuration, metadata and ``q_shift``.

        Every node operation (``shifted_yield``, ``pillar_bumped``, ``with_node_values``, ``with_knots``,
        ``with_pillar_inserted``, ``forward_bucket_bumped``) goes through here, and a subclass keeps its type and
        attributes by default; a subclass with state DERIVED from the nodes overrides this method to rebuild it.
        ``extended_with`` returns a plain ``CarryCurve`` (see there)."""
        return self._rebuilt(nodes)

    def shifted_yield(self, shift: float) -> "CarryCurve":
        """Nodes ``(T_i, B_i - shift·T_i)``: the implied yield ``q`` moved by ``+shift``.

        Exact at every ``T`` for the four linear-operator schemes under ``FLAT_FORWARD_CARRY`` and
        ``FLAT_CARRY_YIELD``; under ``ZERO_FORWARD_CARRY`` the flat tail cannot represent ``q + shift``.
        """
        s = float(shift)
        return self.with_nodes([(t, b - s * t) for t, b in self._nodes])

    def _with_q_shift(self, q_shift: float) -> "CarryCurve":
        # a shallow copy with the new shift: the same nodes and levels (a from_yields curve's carry view stays its
        # exact np.interp), and a subclass keeps its own type and state (e.g. a study's converging tail beyond the
        # last node) -- the removed 0.18 shift wrapper read the subclass's carry, so the shift field must too
        new = copy.copy(self)
        object.__setattr__(new, "_q_shift", finite(q_shift, "q_shift"))
        return new

    def parallel_shifted(self, shift: float) -> "CarryCurve":
        """The dividend moved by ``shift`` at every tenor.

        The 0.18 forward carry curve configurations set ``q_shift`` (that class's view inherited the
        the 0.18 dividend shift wrapper; A4: it wins). Every other configuration keeps today's
        the 0.18 carry-curve dividend view.parallel_shifted: node-shifted (:meth:`shifted_yield`) under
        ``FLAT_FORWARD_CARRY`` / ``FLAT_CARRY_YIELD``, else ``q_shift``.
        """
        if not self._legacy and self.extrapolation in _NODE_SHIFT_EXACT_TAILS:
            return self.shifted_yield(shift)
        return self.adjusted(shift)

    def pillar_bumped(self, tenor: float, bump: float) -> "CarryCurve":
        """The dividend at node ``tenor`` (atol 1e-12) raised by ``bump``: ``B_i - bump·T_i`` (the rho-q node
        bump of ``carry_curve_buckets``); anything but a node raises."""
        i = pillar_index(self.tenors, tenor, "carry curve")
        moved = list(self._nodes)
        t_i, b_i = moved[i]
        moved[i] = (t_i, b_i - bump * t_i)
        return self.with_nodes(moved)

    def with_node_values(self, values: Sequence[float]) -> "CarryCurve":
        """The same node times with new cumulative carries ``B_i``."""
        vals = [float(v) for v in values]
        if len(vals) != len(self._nodes):
            raise ValidationError(f"with_node_values needs {len(self._nodes)} values, got {len(vals)}")
        return self.with_nodes([(t, v) for (t, _), v in zip(self._nodes, vals)])

    def with_pillar_inserted(self, tenor: float, value: float) -> "CarryCurve":
        """A new node ``(tenor, B = value)``; an existing tenor raises. ``node_roles`` are dropped."""
        if np.any(np.isclose(self._times, float(tenor), rtol=0.0, atol=1e-12)):
            raise ValidationError(f"{tenor} is already a node of the carry curve (nodes: {self.tenors})")
        return self._with_new_nodes(list(self._nodes) + [(float(tenor), float(value))], node_roles=None)

    def with_knots(self, tenors: Sequence[float]) -> "CarryCurve":
        """The same curve re-expressed with extra nodes at ``tenors`` (``B`` read from the curve).

        Curve-preserving for ``LINEAR_ZERO`` and ``LOG_LINEAR_DF`` (refusals as for ``DividendCurve``); cubic
        schemes raise. Existing nodes add nothing; with nothing to add the curve itself is returned.
        """
        added = new_knots(self.tenors, tenors)
        if not added:
            return self
        check_knot_insertion(self.interpolation, self.extrapolation, added, self.tenors, "carry curve")
        return self._with_new_nodes(list(self._nodes) + [(t, float(self.carry(t))) for t in added], node_roles=None)

    def forward_bucket_bumped(self, start: float, end: float, bump: float) -> "CarryCurve":
        """Forward DIVIDEND raised by ``bump`` on ``(start, end]``: ``B_i -= bump * (min(T_i, end) - start)^+``
        after knots at ``start`` (if > 0) and ``end`` (A9 / D11). ``LOG_LINEAR_DF`` only; exact on
        ``[0, last node]``, beyond it the curve's own long-end rule applies to the bumped curve."""
        start, end, bump = check_bucket(start, end, bump)
        require_cumulative_linear(self.interpolation, "carry curve")
        knotted = self.with_knots([t for t in (start, end) if t > 0.0])
        nodes = [(t, b - bucket_increment(t, start, end, bump)) for t, b in knotted.nodes]
        return knotted.with_nodes(nodes)

    def extended_with(self, tail) -> "CarryCurve":
        """Continue this curve past its last node with ``tail``'s FORWARD carry (0.18 forward carry curve's rule).

        For every node of ``tail`` beyond this curve's last tenor ``T_n`` a node ``B(T_n) + B_tail(T_j) -
        B_tail(T_n)`` is appended: the level stays this curve's, only the calendar-spread slope is borrowed.
        The result continues the last borrowed forward (``FLAT_FORWARD_CARRY``); ``last_observable_tenor``,
        ``node_roles`` and the interpolation stay this curve's. A ``tail`` ending at or before ``T_n`` leaves
        the nodes unchanged.

        The result is a plain ``CarryCurve`` even for a subclass: the borrowed tail REPLACES the long end, which is
        what a subclass customises (the 2Y study's converging tail) -- keeping its type would let its own rule shadow
        the borrowed forward.
        """
        t_n, b_n = self._nodes[-1]
        base = tail.carry(t_n)
        nodes = list(self._nodes)
        for t_j, b_j in tail.nodes:
            if t_j > t_n:
                nodes.append((float(t_j), b_n + float(b_j) - base))
        return self._plain_rebuilt(nodes, extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)

    def with_long_slope_tail(self, start: float) -> "CarryCurve":
        """Beyond the last node ``T_n``, continue with the average forward carry between ``start`` and ``T_n``,
        ``(B(T_n) - B(start)) / (T_n - start)``, instead of the last segment's alone. Up to ``T_n`` nothing moves.

        ``start`` at the last-but-one node gives the last segment's slope, i.e. plain ``FLAT_FORWARD_CARRY``. A plain
        ``CarryCurve`` comes back even for a subclass, as with :meth:`extended_with`.
        """
        start, (t_n, b_n) = finite(start, "start"), self._nodes[-1]
        if not 0.0 <= start < t_n:
            raise ValidationError(f"the tail slope must start in [0, {t_n}), before the last node, got {start}")
        slope = (b_n - float(self.carry(start))) / (t_n - start)
        return self.with_tail_slope(slope)

    def with_tail_slope(self, slope: float) -> "CarryCurve":
        """Beyond the last node, continue with the given forward carry ``dB/dt = slope``; the nodes do not move.
        The slope is held by one node a year past the last under ``FLAT_FORWARD_CARRY`` (so it runs on beyond that node
        too); it is no market point, and ``last_observable_tenor`` stays this curve's."""
        (t_n, b_n), slope = self._nodes[-1], finite(slope, "slope")
        roles = None if self.node_roles is None else (*self.node_roles, NodeRole.EXTRAPOLATED)
        return self._plain_rebuilt([*self._nodes, (t_n + 1.0, b_n + slope)], node_roles=roles,
                                   extrapolation=CarryExtrapolation.FLAT_FORWARD_CARRY)

    # ----------------------------------------------------------------- capabilities

    def knots(self) -> Tuple[float, ...]:
        """The node times."""
        return tuple(self.tenors)

    def _carry_law(self) -> Optional[CumulativeLaw]:
        """``LOG_LINEAR_DF`` under every long-end rule -> ``(node times, 1)`` (this exact class only). ``B`` is the
        chord through ``(0, 0)`` and the nodes; beyond the last node it continues the last slope
        (``FLAT_FORWARD_CARRY``, the 0.18 forward carry curve), holds ``B_n`` (``ZERO_FORWARD_CARRY``, the other 0.18
        configuration) or holds the carry yield, ``B = b_n T`` (``FLAT_CARRY_YIELD``) -- linear each.
        ``LINEAR_ZERO`` is exactly degree 2 and the splines degree 3 / 4 between nodes: not declared."""
        if type(self) is CarryCurve and self.interpolation is CurveInterpolation.LOG_LINEAR_DF:
            return CumulativeLaw(self.knots(), 1)
        return None

    def dividend_law(self, rate_curve) -> Optional[CumulativeLaw]:
        """Declared for the ``LOG_LINEAR_DF`` configurations over a rate declaring degree 1 (A3): the union of the
        node times and the rate's pillars, degree 1 (see ``combined_carry_law``)."""
        return combined_carry_law(self._carry_law(), rate_curve)

    def __repr__(self) -> str:
        shift = f", q_shift={self._q_shift!r}" if self._q_shift != 0.0 else ""
        return (
            f"CarryCurve(nodes={len(self._nodes)}, interpolation={self.interpolation.value}, "
            f"extrapolation={self.extrapolation.value}{shift})"
        )


def is_carry_curve(div) -> bool:
    """True for a ``CarryCurve`` (carry input on cumulative-carry nodes ``B_i``; any subclass): its pillars are its
    node tenors and its pillar bump moves the dividend in input space, ``B_i - h T_i`` (spec A6). ``None`` is not
    one. Consumers ask this instead of testing the class (spec A15)."""
    return isinstance(div, CarryCurve)


def is_flat_carry_yield(div) -> bool:
    """True for a ``FlatCarryYield`` (with or without ``q_shift``): a carry-input object with no pillars, converted
    to a carry curve by ``with_knots`` for bucketed rho-q (spec D10). ``None`` is not one (spec A15)."""
    return isinstance(div, FlatCarryYield)
