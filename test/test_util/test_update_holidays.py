"""The China holiday files refreshed from the exchange's published trading days (no network: a stand-in source)."""
from __future__ import annotations

import builtins
import csv
from datetime import date, timedelta

import pytest

from quantark.util.calendar import update_holidays as uh
from quantark.util.exceptions import MarketDataError

# a made-up exchange year: weekends closed plus these weekdays
CLOSED_2030 = {date(2030, 1, 1), date(2030, 2, 4), date(2030, 2, 5), date(2030, 10, 1)}
CLOSED_2031 = {date(2031, 1, 1), date(2031, 5, 1), date(2031, 10, 1), date(2031, 10, 2)}


def year_days(year):
    day = date(year, 1, 1)
    while day.year == year:
        yield day
        day += timedelta(days=1)


def trading(years, closed, start=None, end=None):
    """The weekdays of ``years`` not in ``closed``, cut to [start, end] when given."""
    return {d for y in years for d in year_days(y)
            if d.weekday() < 5 and d not in closed and (start is None or d >= start) and (end is None or d <= end)}


def write(path, days):
    path.write_text("date\n" + "".join(f"{d.isoformat()}\n" for d in sorted(days)), encoding="utf-8")


def weekends(year):
    return {d for d in year_days(year) if d.weekday() >= 5}


def test_a_whole_year_closes_its_weekends_and_the_weekdays_the_exchange_does_not_trade():
    source = trading([2030], CLOSED_2030)
    assert uh.closed_days(source, 2030) == weekends(2030) | CLOSED_2030


def test_only_years_the_source_covers_whole_are_used():
    # starts mid-2029, ends mid-2031: only 2030 is whole
    source = trading([2029, 2030, 2031], CLOSED_2030, start=date(2029, 6, 3), end=date(2031, 6, 30))
    assert uh.whole_years(source) == [2030]


def test_a_year_with_a_hole_in_the_source_is_refused():
    source = trading([2030], CLOSED_2030) - {d for d in year_days(2030) if d.month == 7}
    with pytest.raises(MarketDataError, match="2030"):
        uh.closed_days(source, 2030)


def test_the_plan_replaces_covered_years_appends_new_ones_and_keeps_the_estimates(tmp_path):
    estimate_2032 = weekends(2032) | {date(2032, 1, 1)}
    old_2030 = weekends(2030) | {date(2030, 1, 1), date(2030, 2, 6)}           # one wrong, two missing
    for name in uh.FILES:
        write(tmp_path / f"{name}.csv", old_2030 | estimate_2032)
    source = trading([2030, 2031], CLOSED_2030 | CLOSED_2031)
    updates = uh.plan_update(source, folder=tmp_path)
    assert [u.name for u in updates] == list(uh.FILES)
    for update in updates:
        by_year = {c.year: c for c in update.changes}
        assert sorted(by_year) == [2030, 2031]
        assert by_year[2030].added == (date(2030, 2, 4), date(2030, 2, 5), date(2030, 10, 1))
        assert by_year[2030].removed == (date(2030, 2, 6),)
        assert set(by_year[2031].added) == weekends(2031) | CLOSED_2031 and by_year[2031].removed == ()
        assert update.days == frozenset(weekends(2030) | CLOSED_2030 | weekends(2031) | CLOSED_2031 | estimate_2032)


def test_years_before_a_file_starts_are_not_added_unless_asked(tmp_path):
    for name in uh.FILES:
        write(tmp_path / f"{name}.csv", weekends(2031) | CLOSED_2031)
    source = trading([2030, 2031], CLOSED_2030 | CLOSED_2031)
    assert all(u.changes == () for u in uh.plan_update(source, folder=tmp_path))
    (update, _) = uh.plan_update(source, folder=tmp_path, since=2030)
    assert [c.year for c in update.changes] == [2030]


def test_a_file_already_right_has_no_changes_and_apply_writes_only_what_changed(tmp_path):
    right = weekends(2030) | CLOSED_2030
    write(tmp_path / "china_sse.csv", right)
    write(tmp_path / "china.csv", right - {date(2030, 10, 1)})
    before = (tmp_path / "china_sse.csv").stat().st_mtime_ns
    updates = uh.plan_update(trading([2030], CLOSED_2030), folder=tmp_path)
    assert [bool(u.changes) for u in updates] == [False, True]
    uh.apply_update(updates)
    assert (tmp_path / "china_sse.csv").stat().st_mtime_ns == before
    with open(tmp_path / "china.csv", newline="", encoding="utf-8") as handle:
        rows = [r["date"] for r in csv.DictReader(handle)]
    assert rows == sorted(d.isoformat() for d in right)


def test_without_akshare_the_fetch_says_what_to_install(monkeypatch):
    real = builtins.__import__

    def no_akshare(name, *args, **kwargs):
        if name == "akshare":
            raise ImportError("no akshare")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_akshare)
    with pytest.raises(MarketDataError, match="pip install akshare"):
        uh.fetch_trading_days()


def test_the_command_shows_the_changes_and_writes_only_with_apply(tmp_path, monkeypatch, capsys):
    for name in uh.FILES:
        write(tmp_path / f"{name}.csv", weekends(2030))
    monkeypatch.setattr(uh, "fetch_trading_days", lambda: trading([2030], CLOSED_2030))
    assert uh.main(["--dir", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "2030: +2030-01-01 +2030-02-04 +2030-02-05 +2030-10-01" in said and "--apply" in said
    assert uh.read_holiday_file(tmp_path / "china.csv") == weekends(2030)
    assert uh.main(["--dir", str(tmp_path), "--apply"]) == 0
    assert uh.read_holiday_file(tmp_path / "china.csv") == weekends(2030) | CLOSED_2030
    assert uh.main(["--dir", str(tmp_path)]) == 0
    assert "up to date" in capsys.readouterr().out
