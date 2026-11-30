"""Cumulative-yield-preserving dividend wrapper for the trading axis.

Spec: docs/superpowers/specs/2026-09-01-trading-clock-vol-design.md §4.3
(review iter-1 P1). ``forward_carry_on_grid`` differences q(t)*t, so an
argument-only remap would accrue q_cal(c)*u instead of the true q_cal(c)*c.
Define q_td(u) = q_cal(c)*c/u so that q_td(u)*u == q_cal(c)*c for u > 0;
0 at u = 0 (the forward_carry_on_grid convention at t = 0). The rate-curve
wrapper needs no such correction because it is DF-based — cumulative by
construction.

Params redesign 0.19.0 (C4, amendment A2): the wrapper takes any params
``Carry`` as its inner (and, until the carry switch T5, the old
``DividendYield``). For a ``Carry`` inner the views on the trading axis are

    q_td(u) = inner.dividend_yield(c, r_cal) * c / u,   b_td(u) = inner.carry_yield(c, r_cal) * c / u,

c = time_map.to_calendar(u), 0 at u <= 0. ``r_cal`` is the calendar curve
inside the environment's trading-clock RATE wrapper, which must be on the SAME
time map: a carry-input inner (and any carry view) next to an unwrapped rate,
or a rate wrapper on another map, raises ``ValidationError``. A dividend-input
inner's dividend view needs no rate.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from quantark.param.carry.base import Carry, CarryInput
from quantark.param.div.dividend_yield import DividendYield
from quantark.util.calendar.trading_clock import BusinessTimeMap
from quantark.util.exceptions import ValidationError


def _same_time_map(a, b) -> bool:
    """Two maps describe the same clock: the same object, or the same clock, anchor, horizon and extension
    (the environment re-anchors each wrapper's map separately, so equal maps are distinct objects)."""
    if a is b:
        return True
    try:
        return (
            (a.clock is b.clock or a.clock == b.clock)
            and a.anchor_date == b.anchor_date
            and a.horizon_date == b.horizon_date
            and a.extend_weekdays == b.extend_weekdays
        )
    except AttributeError:
        return False


class TradingClockDividendYield(DividendYield, Carry):
    """Expose a calendar-quoted dividend (a params ``Carry`` or an old ``DividendYield``) on the trading axis."""

    def __init__(self, inner, time_map: BusinessTimeMap) -> None:
        if not isinstance(inner, (DividendYield, Carry)):
            raise ValidationError("inner must be a Carry (or a DividendYield)")
        self.inner = inner
        self.time_map = time_map
        self.clock = time_map.clock

    # ----------------------------------------------------------------- the old DividendYield API

    def get_yield(self, time_to_maturity: float) -> float:
        """``q_td(u)``; a carry-input ``Carry`` inner needs the rate: use :meth:`dividend_yield`."""
        u = float(time_to_maturity)
        if u <= 0.0:
            return 0.0
        c = float(self.time_map.to_calendar(u))
        if isinstance(self.inner, Carry):
            if self.inner.input_kind is not CarryInput.DIVIDEND:
                raise ValidationError(
                    "a carry-input inner derives its dividend from the rate curve: call "
                    "dividend_yield(u, rate_curve) with the environment's trading-clock rate"
                )
            return self.inner.dividend_yield(c, None) * c / u
        return self.inner.get_yield(c) * c / u

    # ----------------------------------------------------------------- the Carry API (A2)

    @property
    def input_kind(self) -> CarryInput:
        if isinstance(self.inner, Carry):
            return self.inner.input_kind
        return CarryInput.DIVIDEND

    def _calendar_rate(self, rate_curve, what: str):
        """The calendar curve inside a trading-clock rate wrapper on this wrapper's map (A2)."""
        from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve

        if not isinstance(rate_curve, TradingClockRateCurve):
            raise ValidationError(
                f"{what} on the trading clock needs the environment's trading-clock rate wrapper "
                f"(TradingClockRateCurve), got {type(rate_curve).__name__}: an unwrapped rate next to a wrapped "
                "carry mixes clocks"
            )
        if not _same_time_map(rate_curve.time_map, self.time_map):
            raise ValidationError(
                f"{what}: the rate wrapper and the carry wrapper must share the same time map (clock, anchor, "
                "horizon)"
            )
        return rate_curve.inner

    def _trading(self, time_to_maturity, view) -> float:
        u = float(time_to_maturity)
        if u <= 0.0:
            return 0.0
        c = float(self.time_map.to_calendar(u))
        return view(c) * c / u

    def _over_times(self, time_to_maturity, view):
        if np.ndim(time_to_maturity) == 0:
            return self._trading(time_to_maturity, view)
        arr = np.asarray(time_to_maturity, dtype=float)
        return np.array([self._trading(x, view) for x in arr.reshape(-1)], dtype=float).reshape(arr.shape)

    def _dividend_view(self, time_to_maturity, rate_curve):
        inner = self.inner
        if not isinstance(inner, Carry):
            return self._over_times(time_to_maturity, lambda c: inner.get_yield(c))
        if inner.input_kind is CarryInput.DIVIDEND:
            r_cal = None
        else:
            r_cal = self._calendar_rate(rate_curve, "the dividend view of a carry-input inner")
        return self._over_times(time_to_maturity, lambda c: float(inner.dividend_yield(c, r_cal)))

    def carry_yield(self, time_to_maturity, rate_curve=None):
        """``b_td(u) = inner.carry_yield(c, r_cal) * c / u`` (0 at ``u <= 0``); always needs the env's
        trading-clock rate wrapper on the same map."""
        r_cal = self._calendar_rate(rate_curve, "the carry view")
        inner = self.inner
        if isinstance(inner, Carry):
            return self._over_times(time_to_maturity, lambda c: float(inner.carry_yield(c, r_cal)))
        return self._over_times(time_to_maturity, lambda c: float(r_cal.get_rate(c)) - inner.get_yield(c))

    def is_identically_zero(self) -> bool:
        return False

    # ----------------------------------------------------------------- operations

    def parallel_shifted(self, shift: float) -> "TradingClockDividendYield":
        """Shift the CALENDAR-quoted inner (q lives on the calendar clock) and
        re-expose it through the same map."""
        return TradingClockDividendYield(self.inner.parallel_shifted(shift), self.time_map)

    def adjusted(self, shift: float = 0.0) -> "TradingClockDividendYield":
        """``q_shift`` on the CALENDAR-quoted inner (a params ``Carry``), re-exposed through the same map."""
        if not isinstance(self.inner, Carry):
            raise ValidationError("adjusted needs a params Carry inner")
        return TradingClockDividendYield(self.inner.adjusted(shift), self.time_map)

    def to_inner_time(self, time_to_maturity: float) -> float:
        """A time on THIS yield's axis (trading) expressed on the inner's axis
        (calendar). Lets a caller read the inner at one shared coordinate
        instead of letting each wrapper's own anchor pick a different point."""
        return float(self.time_map.to_calendar(float(time_to_maturity)))

    def with_time_map(self, time_map: BusinessTimeMap) -> "TradingClockDividendYield":
        """The same inner yield re-expressed through another map (e.g. re-anchored)."""
        return TradingClockDividendYield(self.inner, time_map)

    # ----------------------------------------------------------------- capabilities (C6: wrappers declare no law)

    def knots(self) -> Tuple[float, ...]:
        return ()

    def dividend_law(self, rate_curve) -> Optional[object]:
        return None

    def __repr__(self) -> str:
        return f"TradingClockDividendYield({self.inner!r}, {self.time_map!r})"
