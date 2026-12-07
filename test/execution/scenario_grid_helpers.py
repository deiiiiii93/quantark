"""Shared scenario-grid test helpers: the SSE clock, the build instant, positions, fixings and the spec.

Plain functions (no fixtures), so test modules and subprocess scripts build the same objects.
"""
from datetime import datetime, time

from quantark.execution import ScenarioGridSpec
from quantark.intraday import Fixing, VarianceProfile
from quantark.intraday.events import resolve_timeline
from quantark.portfolio.equity.position import EquityPosition

from intraday.conftest import SHANGHAI, flat_env

T0 = datetime(2026, 3, 16)
TS = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)            # Tuesday morning; the snowball observes on 09-16
DESK = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))


def sse_calendar():
    """The SSE business-day calendar over 2026-2028."""
    from quantark.util.calendar import CalendarType, create_calendar

    return create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))


def sse_sessions(cal):
    """The SSE session calendar (09:30-11:30, 13:00-15:00, fixed +08:00) on ``cal``."""
    from quantark.intraday import TradingSession, TradingSessionCalendar

    return TradingSessionCalendar(name="SSE", tz=SHANGHAI, calendar=cal,
                                  sessions=(TradingSession(time(9, 30), time(11, 30)),
                                            TradingSession(time(13, 0), time(15, 0))))


def _position(pid, product, quantity, engine, underlying="IDX"):
    return EquityPosition(product=product, quantity=quantity, entry_price=0.0, underlying=underlying, engine=engine,
                          entry_timestamp=TS, position_id=pid)


def _history(product, sessions, level=100.0, overrides=None):
    """A fixing at every contract instant before TS (``overrides``: instant index -> level)."""
    timeline = resolve_timeline(product, sessions, flat_env(TS))
    instants = sorted({e.timestamp for e in timeline.events if e.timestamp < TS})
    return tuple(Fixing(t, (overrides or {}).get(i, level)) for i, t in enumerate(instants))


def _spec(sessions, fixings=None, **kw):
    kw.setdefault("horizon_trading_days", 3)
    kw.setdefault("spot_step", 0.01)
    return ScenarioGridSpec(session_calendar=sessions, variance_profile=DESK, fixings=fixings, **kw)
