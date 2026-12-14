"""Dated schedule rules for RFQ rows.

A trader names a schedule by a rule (a tenor, an observation frequency, a lock-out) or by an explicit list of dates.
The rules here turn those into calendar dates:

- periods are added to the trade date (``trade_date + k x period``); month arithmetic clamps to the month's end;
- a date on a Saturday or Sunday rolls forward to Monday; no holiday calendar is applied;
- dates after the exercise date are dropped, and the last observation of a schedule is exactly the exercise date.

An explicit date list always wins over a rule.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta
from typing import Any, Iterable, List, Optional, Tuple

from quantark.util.exceptions import ValidationError

__all__ = [
    "FREQUENCIES",
    "add_tenor",
    "as_date",
    "parse_dates",
    "parse_tenor",
    "periodic_dates",
    "roll_weekday",
    "weekday_dates",
]

#: observation frequencies a rule column may name
FREQUENCIES = ("monthly", "quarterly", "weekly", "daily")

_TENOR = re.compile(r"^\s*(\d+)\s*([DWMYdwmy])\s*$")
_SPLIT = re.compile(r"[,;\n\r\t]+")


def as_date(value: Any) -> date:
    """A calendar date from a ``date``, a ``datetime`` (its date) or an ISO ``YYYY-MM-DD`` string.

    Raises:
        ValidationError: anything else.
    """
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text[:10]) if len(text) >= 10 else date.fromisoformat(text)
        except ValueError:
            raise ValidationError(f"{text!r} is not a date (YYYY-MM-DD)") from None
    raise ValidationError(f"{value!r} is not a date")


def roll_weekday(day: date) -> date:
    """``day``, or the Monday after it when it falls on a Saturday or Sunday."""
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def parse_tenor(text: Any) -> Tuple[int, str]:
    """``(count, unit)`` with unit ``D``, ``W`` or ``M`` (years count as 12 months): ``"2Y"`` is ``(24, "M")``.

    Raises:
        ValidationError: not a positive whole number followed by D, W, M or Y.
    """
    match = _TENOR.match(str(text)) if text is not None else None
    if match is None or int(match.group(1)) <= 0:
        raise ValidationError(f"tenor {text!r} must be a positive whole number of D, W, M or Y (e.g. 6M, 1Y)")
    count, unit = int(match.group(1)), match.group(2).upper()
    if unit == "Y":
        return count * 12, "M"
    return count, unit


def _add_months(day: date, months: int) -> date:
    total = day.month - 1 + months
    year, month = day.year + total // 12, total % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _shift(day: date, count: int, unit: str) -> date:
    if unit == "M":
        return _add_months(day, count)
    if unit == "W":
        return day + timedelta(weeks=count)
    return day + timedelta(days=count)


def add_tenor(start: date, tenor: Any) -> date:
    """``start`` plus ``tenor`` (``"6M"``, ``"1Y"``, ``"2W"``, ``"10D"``), rolled forward off a weekend."""
    count, unit = parse_tenor(tenor)
    return roll_weekday(_shift(as_date(start), count, unit))


def weekday_dates(start: date, end: date) -> List[date]:
    """Every Monday-to-Friday date after ``start`` up to and including ``end``."""
    start, end = as_date(start), as_date(end)
    out, day = [], start + timedelta(days=1)
    while day <= end:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


_PERIOD = {"monthly": (1, "M"), "quarterly": (3, "M"), "weekly": (1, "W")}


def periodic_dates(start: date, end: date, frequency: str, lockout: int = 0) -> List[date]:
    """Observation dates of a rule: ``start + k x period`` (k = 1, 2, ...), weekend-rolled, before ``end``, then
    ``end`` itself; the first ``lockout`` dates are dropped. ``daily`` is every weekday after ``start``.

    Raises:
        ValidationError: an unknown frequency, ``end`` not after ``start``, a negative lock-out, or a lock-out that
            leaves no date.
    """
    start, end = as_date(start), as_date(end)
    if end <= start:
        raise ValidationError(f"the exercise date {end} must be after the trade date {start}")
    frequency = str(frequency).strip().lower()
    if frequency not in FREQUENCIES:
        raise ValidationError(f"frequency must be one of {list(FREQUENCIES)}, got {frequency!r}")
    if isinstance(lockout, bool) or int(lockout) != lockout or lockout < 0:
        raise ValidationError(f"lock-out must be a whole number of periods >= 0, got {lockout!r}")
    if frequency == "daily":
        dates = weekday_dates(start, end)
    else:
        count, unit = _PERIOD[frequency]
        dates, k = [], 1
        while True:
            day = roll_weekday(_shift(start, k * count, unit))
            if day >= end:
                break
            if not dates or day > dates[-1]:
                dates.append(day)
            k += 1
        dates.append(end)
    dates = dates[int(lockout):]
    if not dates:
        raise ValidationError(f"a lock-out of {lockout} periods leaves no {frequency} observation before {end}")
    return dates


def parse_dates(value: Any) -> Optional[List[date]]:
    """An explicit date list from a cell: None when blank; a date; a list of dates; or text holding ISO dates
    separated by commas, semicolons or new lines. Returned sorted and without repeats.

    Raises:
        ValidationError: an entry that is not a date (the message names it).
    """
    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return [as_date(value)]
    if isinstance(value, str):
        parts: Iterable[Any] = [p for p in _SPLIT.split(value) if p.strip()]
    elif isinstance(value, (list, tuple)):
        parts = value
    else:
        raise ValidationError(f"{value!r} is not a list of dates")
    dates = sorted({as_date(p) for p in parts})
    return dates or None
