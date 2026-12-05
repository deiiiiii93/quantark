"""The horizon slider over a book: which instants a trader can pin, and how each grid reads them.

Each underlying keeps its own time axis (its own build instant and event instants). The slider's **stops** are the
union of every grid's stored instants that are not in the past. They are split by local date in the book's
timezone (the ``tzinfo`` of the first grid's build instant, by name; the stored aware timestamps carry the offset):

- **1D**: the stops on today's date, offered only when every grid was built today;
- **CLOSES**: every other stop (so a grid from a previous session shows today's remaining stops here).

A stop is marked as a fixing when some position of some grid has an event there (its ``event_levels`` keys); only
then does the side switch matter, and only grids with an event at that instant are read on a side.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Dict, Optional, Tuple

from quantark.util.exceptions import ValidationError

__all__ = ["Horizon", "Stop", "book_timezone", "event_instants", "fixing_crossed", "horizon_model", "in_range",
           "instants", "side_for"]

SIDES = ("before", "after")


def _aware(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValidationError(f"{name} must be a timezone-aware datetime, got {value!r}")
    return value


@dataclass(frozen=True)
class Stop:
    """One stop of the slider: the stored instant, its opaque id (``isoformat`` of the stored stamp), a label."""

    at: datetime
    id: str
    label: str
    local_date: date
    fixing: bool


@dataclass(frozen=True)
class Horizon:
    """The slider's two sets at one moment, and why a set or NOW is unavailable."""

    one_day: Tuple[Stop, ...]
    closes: Tuple[Stop, ...]
    now_available: bool
    now_reason: Optional[str]
    one_day_available: bool
    one_day_reason: Optional[str]
    previous_session: bool
    today: date

    def stop(self, stop_id: str) -> Optional[Stop]:
        """The stop at this instant in either set, or None. Ids are ISO instants and match by aware-datetime
        equality, so the same instant written with another UTC offset still finds its stop."""
        if not isinstance(stop_id, str):
            return None
        try:
            when = datetime.fromisoformat(stop_id)
        except ValueError:
            return None
        if when.tzinfo is None:
            return None
        for s in self.one_day + self.closes:
            if s.at == when:
                return s
        return None


def instants(grid) -> Tuple[datetime, ...]:
    """The grid's distinct stored instants in time order, as stored (a before/after pair counts once)."""
    out, seen = [], set()
    for column in grid.columns:
        key = column.timestamp.astimezone(timezone.utc)
        if key not in seen:
            seen.add(key)
            out.append(column.timestamp)
    return tuple(sorted(out, key=lambda t: t.astimezone(timezone.utc)))


def event_instants(grid) -> frozenset:
    """UTC instants at which some position of ``grid`` has an event (a fixing)."""
    return frozenset(grid.columns[int(k)].timestamp.astimezone(timezone.utc)
                     for p in grid.positions for k in p.event_levels)


def book_timezone(book):
    """The timezone the book's dates are read in: that of the first grid's build instant, by name."""
    first = sorted(book.grids)[0]
    return book.grids[first].built_at.tzinfo


def in_range(grid, at: datetime) -> bool:
    """Whether ``at`` lies on the grid's time axis (no extrapolation)."""
    stamps = instants(grid)
    return stamps[0] <= _aware(at, "at") <= stamps[-1]


def side_for(grid, at: datetime, side: Optional[str]) -> Optional[str]:
    """The side to read ``grid`` on at ``at``: ``side`` where the grid has a fixing at that instant, else None."""
    if side is not None and side not in SIDES:
        raise ValidationError(f"side must be one of {list(SIDES)}, got {side!r}")
    if _aware(at, "at").astimezone(timezone.utc) in event_instants(grid):
        return side
    return None


def fixing_crossed(grid, start: datetime, end: datetime, side: Optional[str]) -> bool:
    """Whether a position of ``grid`` has an event after ``start`` and up to ``end`` (at ``end`` only on AFTER):
    cash fixed on the way that a value difference does not credit."""
    lo = _aware(start, "start").astimezone(timezone.utc)
    hi = _aware(end, "end").astimezone(timezone.utc)
    return any(lo < e < hi or (e == hi and side == "after") for e in event_instants(grid))


def _label(local: datetime, one_day: bool) -> str:
    return local.strftime("%H:%M") if one_day else local.strftime("%m-%d %H:%M")


def horizon_model(book, now: datetime) -> Horizon:
    """The slider's stops at ``now`` for ``book`` (see the module docstring for the rules)."""
    now = _aware(now, "now")
    tz = book_timezone(book)
    today = now.astimezone(tz).date()
    stamps: Dict[datetime, datetime] = {}
    fixings = set()
    covered = False
    previous = False
    for name in sorted(book.grids):
        grid = book.grids[name]
        own = instants(grid)
        covered = covered or own[0] <= now <= own[-1]
        previous = previous or grid.built_at.astimezone(tz).date() != today
        for t in own:
            stamps.setdefault(t.astimezone(timezone.utc), t)
        fixings |= event_instants(grid)
    future = [stamps[k] for k in sorted(stamps) if stamps[k] >= now]

    def stop(t: datetime, one_day: bool) -> Stop:
        local = t.astimezone(tz)
        return Stop(at=t, id=t.isoformat(), label=_label(local, one_day), local_date=local.date(),
                    fixing=t.astimezone(timezone.utc) in fixings)

    todays = [] if previous else [t for t in future if t.astimezone(tz).date() == today]
    one_day = tuple(stop(t, True) for t in todays)
    closes = tuple(stop(t, False) for t in future if t not in todays)
    if previous:
        reason = f"PREVIOUS SESSION: a grid was built before {today.isoformat()}; 1D is today's session only"
    elif not one_day:
        reason = "no stop left today"
    else:
        reason = None
    return Horizon(one_day=one_day, closes=closes, now_available=covered,
                   now_reason=None if covered else "now is outside every grid's time range",
                   one_day_available=bool(one_day), one_day_reason=reason, previous_session=previous, today=today)
