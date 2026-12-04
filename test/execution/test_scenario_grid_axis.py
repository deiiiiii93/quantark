"""Scenario-grid axes (spec D7, A7, AC5): time columns from the session calendar, the spot axis."""
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pytest

from quantark.execution.scenario_grid.axis import (
    AxisInstant,
    base_instants,
    expand_columns,
    merge_event_instants,
    session_day_in_force,
    spot_axis,
)
from quantark.execution.scenario_grid.contracts import ColumnSide, GridGate, ScenarioGridSpec
from quantark.intraday import TradingSession, TradingSessionCalendar
from quantark.intraday.events import EventPhase
from quantark.intraday.timestamp import calendar_year_fraction
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.exceptions import ValidationError

SH = timezone(timedelta(hours=8))


@pytest.fixture(scope="module")
def sse():
    return TradingSessionCalendar(
        name="SSE", tz=SH, calendar=create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028)),
        sessions=(TradingSession(time(9, 30), time(11, 30)), TradingSession(time(13, 0), time(15, 0))))


def at(d: date, hh: int, mm: int) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=SH)


THU, FRI, SAT, MON = date(2026, 12, 3), date(2026, 12, 4), date(2026, 12, 5), date(2026, 12, 7)


def labels(instants):
    return [(i.timestamp.astimezone(SH).strftime("%m-%d %H:%M"), i.kind, i.paired) for i in instants]


def test_built_after_a_close_covers_the_next_trading_day_then_later_closes(sse):
    now = at(THU, 15, 30)
    inst = base_instants(sse, now, phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=2)
    assert labels(inst) == [
        ("12-03 15:30", "now", False),
        ("12-04 09:30", "intraday", False), ("12-04 10:00", "intraday", False), ("12-04 10:30", "intraday", False),
        ("12-04 11:00", "intraday", False), ("12-04 11:30", "intraday", False), ("12-04 13:00", "intraday", False),
        ("12-04 13:30", "intraday", False), ("12-04 14:00", "intraday", False), ("12-04 14:30", "intraday", False),
        ("12-04 15:00", "close", True),
        ("12-07 15:00", "close", True), ("12-08 15:00", "close", True),
    ]
    cols = expand_columns(inst, now)
    sides = [c.side for c in cols]
    assert sides[:10] == [ColumnSide.AT] * 10
    assert sides[10:] == [ColumnSide.BEFORE, ColumnSide.AFTER] * 3
    assert cols[0].tau == 0.0
    assert cols[10].timestamp == cols[11].timestamp == at(FRI, 15, 0)
    assert cols[10].tau == cols[11].tau == calendar_year_fraction(now, at(FRI, 15, 0))
    assert all(b.tau >= a.tau for a, b in zip(cols, cols[1:]))


def test_built_mid_session_starts_with_todays_remaining_instants(sse):
    inst = base_instants(sse, at(FRI, 10, 15), phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=1)
    assert labels(inst)[:3] == [("12-04 10:15", "now", False), ("12-04 10:30", "intraday", False),
                                ("12-04 11:00", "intraday", False)]
    assert labels(inst)[-2:] == [("12-04 15:00", "close", True), ("12-07 15:00", "close", True)]


def test_built_on_a_grid_instant_does_not_repeat_it(sse):
    inst = base_instants(sse, at(FRI, 10, 30), phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=0)
    assert labels(inst)[:2] == [("12-04 10:30", "now", False), ("12-04 11:00", "intraday", False)]


def test_weekend_holiday_and_lunch_break_builds(sse):
    assert session_day_in_force(sse, at(SAT, 12, 0), EventPhase.BEFORE) == MON
    inst = base_instants(sse, at(SAT, 12, 0), phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=0)
    assert labels(inst)[1] == ("12-07 09:30", "intraday", False)
    lunch = base_instants(sse, at(FRI, 12, 0), phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=0)
    assert labels(lunch) == [("12-04 12:00", "now", False), ("12-04 13:00", "intraday", False),
                             ("12-04 13:30", "intraday", False), ("12-04 14:00", "intraday", False),
                             ("12-04 14:30", "intraday", False), ("12-04 15:00", "close", True)]


def test_built_exactly_at_the_close_depends_on_the_phase(sse):
    close = at(FRI, 15, 0)
    assert session_day_in_force(sse, close, EventPhase.BEFORE) == FRI
    assert session_day_in_force(sse, close, EventPhase.AFTER) == MON
    before = base_instants(sse, close, phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=1)
    # the build instant IS the close in force: one instant, stored as a before/after pair
    assert labels(before) == [("12-04 15:00", "now", True), ("12-07 15:00", "close", True)]
    after = base_instants(sse, close, phase=EventPhase.AFTER, intraday_step_minutes=30, horizon_trading_days=0)
    assert labels(after)[:2] == [("12-04 15:00", "now", False), ("12-07 09:30", "intraday", False)]
    assert labels(after)[-1] == ("12-07 15:00", "close", True)


def test_horizon_counts_trading_days_after_the_session_day_in_force(sse):
    inst = base_instants(sse, at(THU, 15, 30), phase=EventPhase.BEFORE, intraday_step_minutes=60, horizon_trading_days=21)
    closes = [i for i in inst if i.kind == "close"]
    assert len(closes) == 22                      # the session day in force + 21 later trading days
    assert all(sse.is_trading_day(i.timestamp.astimezone(SH).date()) for i in closes)


def test_step_that_does_not_divide_a_session_still_ends_on_its_close(sse):
    inst = base_instants(sse, at(THU, 15, 30), phase=EventPhase.BEFORE, intraday_step_minutes=45, horizon_trading_days=0)
    assert [x[0][-5:] for x in labels(inst)[1:]] == ["09:30", "10:15", "11:00", "11:30", "13:00", "13:45", "14:30", "15:00"]


def test_event_instants_become_before_after_pairs(sse):
    now = at(THU, 15, 30)
    inst = base_instants(sse, now, phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=1)
    merged = merge_event_instants(inst, [at(FRI, 14, 45),          # a new instant
                                         at(FRI, 11, 30),          # an existing unpaired instant
                                         at(FRI, 15, 0),           # already a pair
                                         at(date(2027, 1, 4), 15, 0),   # past the horizon: ignored
                                         at(THU, 15, 0)])          # before the build: ignored
    got = {x[0]: (x[1], x[2]) for x in labels(merged)}
    assert got["12-04 14:45"] == ("event", True)
    assert got["12-04 11:30"] == ("intraday", True)
    assert got["12-04 15:00"] == ("close", True)
    assert len(merged) == len(inst) + 1
    assert [i.timestamp for i in merged] == sorted(i.timestamp for i in merged)
    # an event at the build instant pairs the now column (phase BEFORE: it is still open)
    paired_now = merge_event_instants(inst, [now])
    assert paired_now[0] == AxisInstant(now, "now", True)


def test_axis_rejects_bad_inputs(sse):
    with pytest.raises(ValidationError):
        base_instants(sse, datetime(2026, 12, 3, 15, 30), phase=EventPhase.BEFORE, intraday_step_minutes=30,
                      horizon_trading_days=1)                       # naive timestamp
    with pytest.raises(ValidationError):
        base_instants(sse, at(THU, 15, 30), phase=EventPhase.BEFORE, intraday_step_minutes=0, horizon_trading_days=1)
    with pytest.raises(ValidationError):
        base_instants(sse, at(THU, 15, 30), phase=EventPhase.BEFORE, intraday_step_minutes=30, horizon_trading_days=-1)


def test_spot_axis_is_uniform_and_carries_spot0_exactly():
    s = spot_axis(6000.0, (0.90, 1.10), 0.0025)
    assert len(s) == 81
    assert s[40] == 6000.0
    assert s[0] == pytest.approx(5400.0, rel=1e-14) and s[-1] == pytest.approx(6600.0, rel=1e-14)
    assert np.allclose(np.diff(s), 15.0, rtol=1e-10, atol=0.0)
    assert np.all(np.diff(s) > 0)
    asym = spot_axis(100.0, (0.80, 1.10), 0.05)
    assert len(asym) == 7 and 100.0 in asym
    for bad_range, bad_step in (((1.0, 1.1), 0.01), ((0.9, 1.0), 0.01), ((0.9, 1.1), 0.0), ((0.9, 1.1), 0.03),
                                ((0.0, 1.1), 0.01)):
        with pytest.raises(ValidationError):
            spot_axis(100.0, bad_range, bad_step)
    with pytest.raises(ValidationError):
        spot_axis(-1.0, (0.9, 1.1), 0.01)


def test_spec_defaults_and_validation(sse):
    spec = ScenarioGridSpec(session_calendar=sse, variance_profile=object())
    assert (spec.intraday_step_minutes, spec.horizon_trading_days, spec.spot_range, spec.spot_step, spec.vol_bump) == (
        30, 21, (0.90, 1.10), 0.0025, 0.01)
    assert spec.gate == GridGate(pv_bp=1.0, delta_rel=0.01, delta_abs_floor=1e-3)
    assert spec.event_phase is EventPhase.BEFORE and spec.shared_mesh is True and spec.min_num_std is None
    assert ScenarioGridSpec(session_calendar=sse, variance_profile=object(), event_phase="after").event_phase is EventPhase.AFTER
    for kwargs in ({"vol_bump": 0.0}, {"spot_step": -0.1}, {"intraday_step_minutes": 0}, {"horizon_trading_days": -1},
                   {"min_num_std": 0.0}):
        with pytest.raises(ValidationError):
            ScenarioGridSpec(session_calendar=sse, variance_profile=object(), **kwargs)
    with pytest.raises(ValidationError):
        ScenarioGridSpec(session_calendar=None, variance_profile=object())
    with pytest.raises(ValidationError):
        ScenarioGridSpec(session_calendar=sse, variance_profile=None)
    with pytest.raises(ValidationError):
        GridGate(pv_bp=0.0)
