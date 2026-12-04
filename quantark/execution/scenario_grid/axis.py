"""Scenario-grid axes (spec D7, A7): the time columns from the session calendar and the spot axis.

Time: the build instant ("now"); the session day in force at session opens and
closes and every ``intraday_step_minutes``; then one close per later trading
day. Every session-day close is stored twice (before and after its fixings),
and so is every position event instant that is not already a close.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from typing import Iterable, Sequence, Tuple

import numpy as np

from quantark.execution.scenario_grid.contracts import ColumnSide, GridColumn
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

__all__ = ["AxisInstant", "base_instants", "expand_columns", "merge_event_instants", "session_day_in_force",
           "spot_axis"]


@dataclass(frozen=True)
class AxisInstant:
    """One instant of the time axis. ``paired`` instants are stored as a before/after column pair."""

    timestamp: datetime
    kind: str            # "now" | "intraday" | "close" | "event"
    paired: bool


def _utc(ts: datetime) -> datetime:
    from quantark.intraday.timestamp import to_utc

    return to_utc(ts, "timestamp")


def session_day_in_force(session_calendar, built_at: datetime, phase) -> date:
    """The trading day whose sessions the intraday columns cover.

    Today while its close is still ahead (or exactly now with the close's
    fixings still open, phase BEFORE); otherwise the next trading day.
    """
    from quantark.intraday.events import EventPhase

    local_day = _utc(built_at).astimezone(session_calendar.tz).date()
    if session_calendar.is_trading_day(local_day):
        close, now = _utc(session_calendar.close_at(local_day)), _utc(built_at)
        if now < close or (now == close and EventPhase.parse(phase) is EventPhase.BEFORE):
            return local_day
    return session_calendar.next_trading_day(local_day)


def base_instants(session_calendar, built_at: datetime, *, phase, intraday_step_minutes: int,
                  horizon_trading_days: int) -> Tuple[AxisInstant, ...]:
    """The axis before any position's events are merged in (spec D7).

    ``horizon_trading_days`` counts trading days after the session day in force.
    """
    now = _utc(built_at)
    if int(intraday_step_minutes) != intraday_step_minutes or intraday_step_minutes <= 0:
        raise ValidationError("intraday_step_minutes must be a positive whole number of minutes")
    if int(horizon_trading_days) != horizon_trading_days or horizon_trading_days < 0:
        raise ValidationError("horizon_trading_days must be a non-negative integer")
    day = session_day_in_force(session_calendar, built_at, phase)
    day_close = _utc(session_calendar.close_at(day))
    step = timedelta(minutes=int(intraday_step_minutes))

    instants = [AxisInstant(built_at, "now", now == day_close)]
    for opened, closed in session_calendar.session_bounds(day):
        cursor = opened
        while _utc(cursor) < _utc(closed):
            if _utc(cursor) > now:
                instants.append(AxisInstant(cursor, "intraday", False))
            cursor = cursor + step
        if _utc(closed) > now:
            is_day_close = _utc(closed) == day_close
            instants.append(AxisInstant(closed, "close" if is_day_close else "intraday", is_day_close))
    later = day
    for _ in range(int(horizon_trading_days)):
        later = session_calendar.next_trading_day(later)
        instants.append(AxisInstant(session_calendar.close_at(later), "close", True))
    return tuple(instants)


def merge_event_instants(instants: Sequence[AxisInstant], event_timestamps: Iterable[datetime]) -> Tuple[AxisInstant, ...]:
    """Add every position event instant inside the axis as a before/after pair (spec A7).

    An event at an existing instant pairs it; an event before the build or past
    the last instant is not on the axis.
    """
    merged = {_utc(i.timestamp): i for i in instants}
    first, last = _utc(instants[0].timestamp), _utc(instants[-1].timestamp)
    for ts in event_timestamps:
        key = _utc(ts)
        if key < first or key > last:
            continue
        existing = merged.get(key)
        merged[key] = AxisInstant(ts, "event", True) if existing is None else replace(existing, paired=True)
    return tuple(merged[key] for key in sorted(merged))


def expand_columns(instants: Sequence[AxisInstant], built_at: datetime) -> Tuple[GridColumn, ...]:
    """The stored columns: one per instant, two (before, after) per paired instant."""
    from quantark.intraday.timestamp import calendar_year_fraction

    columns = []
    for instant in instants:
        tau = float(calendar_year_fraction(built_at, instant.timestamp))
        sides = (ColumnSide.BEFORE, ColumnSide.AFTER) if instant.paired else (ColumnSide.AT,)
        columns.extend(GridColumn(instant.timestamp, side, tau) for side in sides)
    return tuple(columns)


def spot_axis(spot0: float, spot_range: Tuple[float, float], spot_step: float) -> np.ndarray:
    """The uniform reporting spot axis ``spot0 x (lo, lo + step, ..., hi)``; ``spot0`` itself is a node.

    ``1`` must lie on the lattice ``lo + k x step`` and ``(hi - lo) / step`` must
    be a whole number, so the axis is exactly what its three numbers say.
    """
    lo, hi = float(spot_range[0]), float(spot_range[1])
    if not np.isfinite(spot0) or spot0 <= 0.0:
        raise ValidationError(f"spot0 must be positive, got {spot0!r}")
    if not (np.isfinite(lo) and np.isfinite(hi)) or not 0.0 < lo < 1.0 < hi:
        raise ValidationError(f"spot_range must satisfy 0 < lo < 1 < hi, got {(lo, hi)!r}")
    if not np.isfinite(spot_step) or spot_step <= 0.0:
        raise ValidationError("spot_step must be positive")
    below, above = (1.0 - lo) / spot_step, (hi - 1.0) / spot_step
    n_below, n_above = int(round(below)), int(round(above))
    if not (is_close(below, n_below) and is_close(above, n_above)) or n_below < 1 or n_above < 1:
        raise ValidationError(f"spot_range {(lo, hi)!r} is not a whole number of steps {spot_step!r} on each side of 1")
    multipliers = 1.0 + spot_step * np.arange(-n_below, n_above + 1, dtype=float)
    multipliers[n_below] = 1.0
    return float(spot0) * multipliers
