"""Dated schedule rules for RFQ rows (spec D4/D5, AC3)."""
from datetime import date, datetime

import pytest

from quantark.rfq.schedule import (
    add_tenor,
    parse_dates,
    parse_tenor,
    periodic_dates,
    roll_weekday,
    weekday_dates,
)
from quantark.util.exceptions import ValidationError


def test_roll_weekday_moves_weekends_forward():
    assert roll_weekday(date(2026, 12, 12)) == date(2026, 12, 14)      # Saturday -> Monday
    assert roll_weekday(date(2026, 12, 13)) == date(2026, 12, 14)      # Sunday -> Monday
    assert roll_weekday(date(2026, 12, 15)) == date(2026, 12, 15)


@pytest.mark.parametrize("text,expected", [("1Y", (12, "M")), ("6m", (6, "M")), ("2y", (24, "M")),
                                           ("3M", (3, "M")), ("2W", (2, "W")), ("10D", (10, "D"))])
def test_parse_tenor(text, expected):
    assert parse_tenor(text) == expected


@pytest.mark.parametrize("bad", ["", "Y", "1X", "-1M", "0M", "1.5Y"])
def test_parse_tenor_refuses(bad):
    with pytest.raises(ValidationError):
        parse_tenor(bad)


def test_add_tenor_clamps_month_end_and_rolls():
    assert add_tenor(date(2027, 1, 31), "1M") == date(2027, 3, 1)       # Feb 28 2027 is a Sunday -> Mar 1
    assert add_tenor(date(2026, 12, 14), "1Y") == date(2027, 12, 14)
    assert add_tenor(date(2026, 12, 14), "2W") == date(2026, 12, 28)


def test_monthly_with_lockout_ends_on_exercise():
    start, end = date(2026, 12, 14), date(2027, 12, 14)
    dates = periodic_dates(start, end, "monthly", lockout=2)
    assert dates[0] == date(2027, 3, 15)            # 3rd month, 2027-03-14 is a Sunday
    assert dates[-1] == end
    assert len(dates) == 10
    assert all(a < b for a, b in zip(dates, dates[1:]))


def test_periodic_dates_drop_dates_after_an_earlier_exercise():
    start = date(2026, 12, 14)
    end = date(2027, 6, 1)                           # explicit maturity earlier than a whole number of months
    dates = periodic_dates(start, end, "monthly")
    assert dates[-1] == end
    assert all(d <= end for d in dates)
    assert date(2027, 5, 14) in dates


def test_quarterly_weekly_daily():
    start, end = date(2026, 12, 14), date(2027, 12, 14)
    assert len(periodic_dates(start, end, "quarterly")) == 4
    weekly = periodic_dates(start, end, "weekly")
    assert weekly[0] == date(2026, 12, 21) and weekly[-1] == end
    assert periodic_dates(start, end, "daily") == weekday_dates(start, end)


def test_weekday_dates_skip_trade_date_and_weekends():
    d = weekday_dates(date(2026, 12, 11), date(2026, 12, 18))        # Fri .. next Fri
    assert d == [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17),
                 date(2026, 12, 18)]


def test_lockout_skipping_everything_is_refused():
    with pytest.raises(ValidationError, match="lock"):
        periodic_dates(date(2026, 12, 14), date(2027, 3, 14), "monthly", lockout=3)


def test_parse_dates_accepts_strings_and_excel_values():
    assert parse_dates("2027-01-14; 2027-02-14,2027-03-15\n2027-04-14") == [
        date(2027, 1, 14), date(2027, 2, 14), date(2027, 3, 15), date(2027, 4, 14)]
    assert parse_dates(datetime(2027, 1, 14, 0, 0)) == [date(2027, 1, 14)]
    assert parse_dates([date(2027, 2, 1), "2027-01-01"]) == [date(2027, 1, 1), date(2027, 2, 1)]
    assert parse_dates(None) is None and parse_dates("  ") is None


def test_parse_dates_refuses_garbage():
    with pytest.raises(ValidationError, match="2027-13-01"):
        parse_dates("2027-01-01, 2027-13-01")


# --------------------------------------------------------------------------- exchange calendars

from quantark.rfq.schedule import CALENDARS, DEFAULT_CALENDAR, trading_calendar  # noqa: E402

SSE = trading_calendar("china_sse")


def test_calendar_names_and_default():
    assert DEFAULT_CALENDAR == "china_sse"
    assert set(CALENDARS) == {"china_sse", "china", "us", "uk", "target", "none"}
    with pytest.raises(ValidationError, match="calendar"):
        trading_calendar("mars")
    assert trading_calendar(" China_SSE ").name == "china_sse"


def test_sse_closes_on_spring_festival_and_national_day():
    assert not SSE.is_trading_day(date(2026, 2, 17))
    assert not SSE.is_trading_day(date(2026, 10, 1))
    assert not SSE.is_trading_day(date(2026, 12, 12))                 # a Saturday
    assert SSE.is_trading_day(date(2026, 12, 14))
    assert SSE.roll(date(2026, 10, 1)) == date(2026, 10, 8)
    assert SSE.roll(date(2026, 12, 14)) == date(2026, 12, 14)


def test_monthly_rule_rolls_past_exchange_holidays():
    dates = periodic_dates(date(2026, 1, 16), date(2027, 1, 18), "monthly", calendar=SSE)
    assert date(2026, 2, 16) not in dates and date(2026, 2, 24) in dates   # Spring Festival: next open day
    assert all(SSE.is_trading_day(d) for d in dates)
    plain = periodic_dates(date(2026, 1, 16), date(2027, 1, 18), "monthly")
    assert date(2026, 2, 16) in plain                                       # weekends-only rule is unchanged


def test_daily_rule_skips_holidays():
    days = weekday_dates(date(2026, 9, 28), date(2026, 10, 12), calendar=SSE)
    assert days == [date(2026, 9, 29), date(2026, 9, 30), date(2026, 10, 8), date(2026, 10, 9),
                    date(2026, 10, 12)]


def test_tenor_lands_on_an_open_day():
    assert add_tenor(date(2025, 10, 1), "1Y", calendar=SSE) == date(2026, 10, 8)
    assert add_tenor(date(2025, 10, 1), "1Y") == date(2026, 10, 1)          # weekends only: a Thursday


def test_a_date_past_the_holiday_file_is_refused_not_guessed():
    with pytest.raises(ValidationError, match=r"china_sse.*2019.*2030"):
        add_tenor(date(2030, 6, 3), "1Y", calendar=SSE)
    with pytest.raises(ValidationError, match="china_sse"):
        periodic_dates(date(2030, 6, 3), date(2031, 6, 3), "monthly", calendar=SSE)


def test_rule_calendars_and_none():
    us = trading_calendar("us")
    assert not us.is_trading_day(date(2026, 11, 26))                        # Thanksgiving
    assert us.is_trading_day(date(2045, 3, 1))                              # rule-generated: any year
    none = trading_calendar("none")
    assert none.is_trading_day(date(2026, 10, 1)) and not none.is_trading_day(date(2026, 10, 3))


def test_lockout_counts_periods_when_a_closure_merges_two():
    # weekly from 2027-01-29: periods 1 (02-05) and 2 (02-12) both fall in Spring Festival and roll to 02-15
    two = periodic_dates(date(2027, 1, 29), date(2027, 4, 29), "weekly", lockout=2, calendar=SSE)
    assert two[0] == date(2027, 2, 19)                                     # period 3
    one = periodic_dates(date(2027, 1, 29), date(2027, 4, 29), "weekly", lockout=1, calendar=SSE)
    assert one[0] == date(2027, 2, 15)                                     # period 2, rolled, stays
    none = periodic_dates(date(2027, 1, 29), date(2027, 4, 29), "weekly", calendar=SSE)
    assert none[:2] == [date(2027, 2, 15), date(2027, 2, 19)]               # the merged periods are one date
    assert two[-1] == one[-1] == date(2027, 4, 29)


def test_lockout_past_every_period_is_refused():
    with pytest.raises(ValidationError, match="lock-out"):
        periodic_dates(date(2026, 12, 14), date(2027, 3, 15), "monthly", lockout=3, calendar=SSE)
    assert periodic_dates(date(2026, 12, 14), date(2027, 3, 15), "monthly", lockout=2, calendar=SSE) == [
        date(2027, 3, 15)]


def test_coverage_refusal_gives_advice_that_works():
    with pytest.raises(ValidationError) as err:
        add_tenor(date(2030, 6, 3), "1Y", calendar=SSE)
    assert "calendar to none" in str(err.value) and "explicitly" not in str(err.value)
