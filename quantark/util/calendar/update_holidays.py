"""Refresh the China holiday files from the exchange's published trading days.

The Shanghai Stock Exchange publishes a year's closures each December, after the State Council's holiday notice.
Sina lists the A-share trading days that result (read through akshare's ``calendar_trade_date_hist_sina``). For
every year that list covers whole, a day is closed exactly when it is not a trading day; this module writes those
closed days into ``holidayfile/china_sse.csv`` and ``holidayfile/china.csv`` (the two are kept identical), and
leaves the later years, which are estimates until their notice is out, as they are::

    python -m quantark.util.calendar.update_holidays            # show what would change
    python -m quantark.util.calendar.update_holidays --apply    # write it

``--dir`` names another folder of holiday files (an installed package's folder may not be writable), and
``--since YEAR`` also fills years before a file's first one. A calendar built after the update reads the new files;
one built before (at import, say) keeps the old days until the process starts again. akshare is not a dependency of
quantark: install it to fetch.
"""
from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from quantark.util.exceptions import MarketDataError

HOLIDAY_DIR = Path(__file__).resolve().parent / "holidayfile"
FILES: Tuple[str, ...] = ("china_sse", "china")
# the most weekdays the exchange has closed in a year is 19 (2020, Spring Festival extended); more means the source
# is missing days, and the year is refused rather than written
MAX_CLOSED_WEEKDAYS = 25
# a year counts as whole when the source trades in its first and its last ten days (no closure at either end of a
# year has been longer than a week)
EDGE_DAYS = 10


@dataclass(frozen=True)
class YearChange:
    """One year of a holiday file: the closed days the update adds and the ones it removes."""

    year: int
    added: Tuple[date, ...]
    removed: Tuple[date, ...]


@dataclass(frozen=True)
class HolidayUpdate:
    """One holiday file: where it is, the years that change, and every closed day it has after the update."""

    name: str
    path: Path
    changes: Tuple[YearChange, ...]
    days: FrozenSet[date]


def _year(year: int) -> Iterable[date]:
    day = date(year, 1, 1)
    while day.year == year:
        yield day
        day += timedelta(days=1)


def fetch_trading_days() -> Set[date]:
    """The A-share trading days Sina lists (from 1990 to the last year the exchange has published), via akshare."""
    try:
        import akshare
    except ImportError as error:
        raise MarketDataError("fetching the exchange's trading days needs akshare: pip install akshare") from error
    fetch: Optional[Callable] = (getattr(akshare, "calendar_trade_date_hist_sina", None)
                                 or getattr(akshare, "tool_trade_date_hist_sina", None))
    if fetch is None:
        raise MarketDataError("this akshare has no calendar_trade_date_hist_sina: pip install -U akshare")
    try:
        frame = fetch()
        days = {date.fromisoformat(str(value)[:10]) for value in frame.iloc[:, 0]}
    except Exception as error:  # network, Sina or a changed table: say so, never write half a calendar
        raise MarketDataError(f"the exchange's trading days could not be fetched: {error}") from error
    if not days:
        raise MarketDataError("the exchange's trading days came back empty")
    return days


def whole_years(trading_days: Iterable[date]) -> List[int]:
    """The years ``trading_days`` covers whole: trading days in both its first and its last ``EDGE_DAYS`` days."""
    days = set(trading_days)
    if not days:
        return []
    years = range(min(days).year, max(days).year + 1)
    return [y for y in years
            if any(date(y, 1, 1) + timedelta(days=i) in days for i in range(EDGE_DAYS))
            and any(date(y, 12, 31) - timedelta(days=i) in days for i in range(EDGE_DAYS))]


def closed_days(trading_days: Iterable[date], year: int) -> Set[date]:
    """The days of ``year`` that are not trading days: its weekends and the weekdays the exchange closes."""
    days = set(trading_days)
    closed = {d for d in _year(year) if d not in days}
    weekdays = sum(1 for d in closed if d.weekday() < 5)
    if weekdays > MAX_CLOSED_WEEKDAYS:
        raise MarketDataError(f"{year}: the source closes {weekdays} weekdays, more than any year has had "
                              f"({MAX_CLOSED_WEEKDAYS}); it is missing trading days, so {year} is not written")
    return closed


def read_holiday_file(path: Path) -> Set[date]:
    """The closed days of a holiday file (a ``date`` column of ``YYYY-MM-DD``); none when the file is missing."""
    path = Path(path)
    if not path.is_file():
        return set()
    with open(path, newline="", encoding="utf-8") as handle:
        return {date.fromisoformat(row["date"].strip()) for row in csv.DictReader(handle) if row.get("date")}


def write_holiday_file(path: Path, days: Iterable[date]) -> None:
    """Write ``days`` as a holiday file, sorted, one ``YYYY-MM-DD`` per line under a ``date`` header."""
    text = "date\n" + "".join(f"{d.isoformat()}\n" for d in sorted(set(days)))
    Path(path).write_text(text, encoding="utf-8")


def plan_update(trading_days: Iterable[date], folder: Path = HOLIDAY_DIR, names: Sequence[str] = FILES,
                since: Optional[int] = None) -> List[HolidayUpdate]:
    """What the update changes in each holiday file of ``folder``: every year the source covers whole, from the
    file's first year (or ``since``) on, gets the source's closed days; the other years are kept as they are."""
    source = set(trading_days)
    years = whole_years(source)
    closed = {y: closed_days(source, y) for y in years}
    updates = []
    for name in names:
        path = Path(folder) / f"{name}.csv"
        current = read_holiday_file(path)
        first = since if since is not None else min((d.year for d in current), default=min(years, default=0))
        days = set(current)
        changes = []
        for year in years:
            if year < first:
                continue
            old = {d for d in current if d.year == year}
            new = closed[year]
            if old != new:
                changes.append(YearChange(year, tuple(sorted(new - old)), tuple(sorted(old - new))))
            days = (days - old) | new
        updates.append(HolidayUpdate(name, path, tuple(changes), frozenset(days)))
    return updates


def apply_update(updates: Iterable[HolidayUpdate]) -> None:
    """Write each holiday file the update changes (the others are left untouched)."""
    for update in updates:
        if update.changes:
            write_holiday_file(update.path, update.days)


def _said(change: YearChange) -> str:
    words = [f"+{d.isoformat()}" for d in change.added if d.weekday() < 5]
    words += [f"-{d.isoformat()}" for d in change.removed if d.weekday() < 5]
    weekend = sum(1 for d in change.added + change.removed if d.weekday() >= 5)
    if weekend:
        words.append(f"(and {weekend} weekend days)")
    return f"  {change.year}: " + " ".join(words)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command: fetch, show each file's changes, and write them with ``--apply``."""
    parser = argparse.ArgumentParser(prog="python -m quantark.util.calendar.update_holidays",
                                     description="Refresh the China holiday files from the exchange's trading days.")
    parser.add_argument("--dir", type=Path, default=HOLIDAY_DIR, help="the folder of holiday files (default: quantark's)")
    parser.add_argument("--since", type=int, help="also fill the years from this one, before a file's first year")
    parser.add_argument("--apply", action="store_true", help="write the changes (without it, only show them)")
    args = parser.parse_args(argv)
    try:
        source = fetch_trading_days()
        updates = plan_update(source, folder=args.dir, since=args.since)
    except MarketDataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    years = whole_years(source)
    print(f"the exchange's trading days cover {years[0]}–{years[-1]} whole" if years else "no whole year fetched")
    for update in updates:
        if not update.changes:
            print(f"{update.path}: up to date")
            continue
        print(f"{update.path}:")
        for change in update.changes:
            print(_said(change))
    if any(u.changes for u in updates):
        if args.apply:
            apply_update(updates)
            print("written")
        else:
            print("nothing written: run again with --apply to write these changes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
