"""Intraday event statistics and the next-KO probability (spec .ship 2026-12-21-intraday-ko-probability)."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from quantark.intraday.capability import INTRADAY_CAPABILITIES
from quantark.intraday.events import EventPhase
from quantark.intraday.request import IntradayValuationRequest
from quantark.intraday.result import IntradayValuationResult, _jsonable
from quantark.util.exceptions import ValidationError
from intraday.conftest import SHANGHAI

_QUAD_V2_STATS = {"SnowballQuadEngineV2", "PhoenixQuadEngineV2", "KOResetSnowballQuadEngineV2",
                  "KITerminationSnowballQuadEngineV2"}


# --- T1: the public surface ---------------------------------------------------------------------------------------

def test_the_request_flag_is_off_by_default(sse_sessions):
    from intraday.conftest import flat_env
    from quantark.intraday.profile import VarianceProfile
    ts = datetime(2026, 9, 15, 14, 55, tzinfo=SHANGHAI)
    profile = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))
    req = IntradayValuationRequest(product=None, pricing_env=flat_env(ts), session_calendar=sse_sessions,
                                   variance_profile=profile)
    assert req.event_statistics is False
    on = IntradayValuationRequest(product=None, pricing_env=flat_env(ts), session_calendar=sse_sessions,
                                  variance_profile=profile, event_statistics=True)
    assert on.event_statistics is True


def test_only_the_four_quad_v2_discrete_rows_deliver_event_statistics():
    rows = [r for r in INTRADAY_CAPABILITIES if "event_statistics" in r.outputs]
    assert {r.engine_class_path.rsplit(".", 1)[-1] for r in rows} == _QUAD_V2_STATS
    assert all(r.monitoring == "discrete" and r.status == "supported" for r in rows)
    assert len(rows) == 4


def _result(**over):
    kw = dict(price=1.0, contingent_pv=1.0, pending_receivable_pv=0.0, paid_cash=0.0, units="price_per_contract",
              valuation_timestamp=datetime(2026, 9, 15, 14, 55, tzinfo=SHANGHAI), phase=EventPhase.BEFORE,
              provisional=False, assumptions=(), continuous_assumption=None, lifecycle={}, cashflows=(), greeks=(),
              profile_identity=(), session_identity=(), market_snapshot_id="m", context_identity="c", engine="e",
              method="m")
    kw.update(over)
    return IntradayValuationResult(**kw)


def test_result_defaults_carry_no_statistics():
    r = _result()
    assert r.event_statistics is None and r.next_ko_probability is None and r.next_ko_event_id is None


@pytest.mark.parametrize("p", [-1e-9, 1.0 + 1e-9, float("nan"), float("inf")])
def test_result_refuses_a_probability_outside_the_unit_interval(p):
    with pytest.raises(ValidationError):
        _result(next_ko_probability=p, next_ko_event_id="ko:1")


def test_result_needs_an_event_id_exactly_with_a_probability():
    assert _result(next_ko_probability=0.0, next_ko_event_id="ko:1").next_ko_probability == 0.0
    assert _result(next_ko_probability=np.float64(1.0), next_ko_event_id="ko:1").next_ko_probability == 1.0
    with pytest.raises(ValidationError):
        _result(next_ko_probability=0.5)
    with pytest.raises(ValidationError):
        _result(next_ko_event_id="ko:1")


def test_jsonable_turns_numpy_into_python():
    out = _jsonable({"a": np.array([0.5, 1.0]), "b": np.float64(0.25), "c": np.bool_(True), "d": np.array([True])})
    assert json.loads(json.dumps(out)) == {"a": [0.5, 1.0], "b": 0.25, "c": True, "d": [True]}


# --- T2: the snowball route -----------------------------------------------------------------------------------------

import math  # noqa: E402
from datetime import timedelta  # noqa: E402

from scipy.stats import norm  # noqa: E402

from quantark.asset.equity.engine.quad.v2 import SnowballQuadEngineV2  # noqa: E402
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule  # noqa: E402
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig  # noqa: E402
from quantark.asset.equity.product.option.snowball_option import SnowballOption  # noqa: E402
from quantark.execution.errors import CapabilityError  # noqa: E402
from quantark.intraday.context import resolve_context  # noqa: E402
from quantark.intraday.events import EventKind  # noqa: E402
from quantark.intraday.fixings import Fixing  # noqa: E402
from quantark.intraday.profile import VarianceProfile  # noqa: E402
from quantark.intraday.service import value_intraday  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402
from intraday.conftest import dated_snowball, flat_env  # noqa: E402

T0 = datetime(2026, 3, 16)
VOL, R, Q = 0.20, 0.03, 0.01
DESK = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))


def daily_snowball(cal, t0=T0, days=80, ko=103.0, ki=75.0, rate=0.12):
    """A daily-KO snowball: >= 64 KO records puts QUAD V2 on its forward KO pass."""
    dates, d = [], t0 + timedelta(days=1)
    while len(dates) < days:
        if cal.is_business_day(d):
            dates.append(d)
        d += timedelta(days=1)
    kos = ObservationSchedule(records=[ObservationRecord(observation_date=x, barrier=ko) for x in dates])
    kis = ObservationSchedule(records=[ObservationRecord(observation_date=x, barrier=ki) for x in dates])
    return SnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=t0, exercise_date=dates[-1],
        barrier_config=BarrierConfig(ko_barrier=ko, ko_rate=rate, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=kos, ki_barrier=ki,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=kis),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))



def _request(product, sse_sessions, ts, spot, *, phase="before", history=100.0, flag=True, extra=(), **kw):
    """Every event before ``ts`` fixed at ``history`` (plus ``extra`` fixings)."""
    probe = resolve_context(IntradayValuationRequest(product=product, pricing_env=flat_env(ts, spot=spot, vol=VOL, r=R, q=Q),
                                                     session_calendar=sse_sessions, variance_profile=DESK))
    past = sorted({e.timestamp for e in probe.timeline.events if e.timestamp < ts})
    fixings = tuple(Fixing(t, history) for t in past) + tuple(extra)
    return IntradayValuationRequest(product=product, pricing_env=flat_env(ts, spot=spot, vol=VOL, r=R, q=Q),
                                    session_calendar=sse_sessions, variance_profile=DESK, fixings=fixings,
                                    event_phase=phase, event_statistics=flag, **kw)


def _closes(product, sse_sessions, kind=EventKind.KO):
    ctx = resolve_context(IntradayValuationRequest(
        product=product, pricing_env=flat_env(datetime(2026, 3, 16, 9, tzinfo=SHANGHAI)), session_calendar=sse_sessions,
        variance_profile=DESK))
    return [e for e in ctx.timeline.events if e.kind is kind]


def _closed_form(spot, barrier, minutes=5.0):
    """P(S_close >= B): the desk profile puts 0.35 of a day's 1/244 in the 120-minute afternoon session."""
    w = VOL ** 2 * 0.35 * (minutes / 120.0) / 244.0
    fwd = spot * math.exp((R - Q) * minutes * 60.0 / (365.0 * 86400.0))
    return float(norm.cdf((math.log(fwd / barrier) - 0.5 * w) / math.sqrt(w)))


@pytest.mark.parametrize("build", ["daily", "monthly"])
@pytest.mark.parametrize("spot", [102.8, 102.97, 103.2])
def test_ac1_next_ko_probability_is_the_closed_form_at_1455(sse_calendar, sse_sessions, build, spot):
    product = daily_snowball(sse_calendar) if build == "daily" else dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[40 if build == "daily" else 5]
    res = value_intraday(SnowballQuadEngineV2(), _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), spot))
    assert res.next_ko_event_id == ko.event_id
    assert res.next_ko_probability == pytest.approx(_closed_form(spot, ko.barrier), abs=1e-10)
    assert res.event_statistics.pv == pytest.approx(res.price, rel=1e-12, abs=1e-12)       # AC3
    assert "event_statistics:direct" in res.records
    json.dumps(res.to_dict())                                                               # AC8


@pytest.mark.parametrize("convention,greeks", [("point", ("delta", "gamma")),
                                               ("desk_bump", ("delta", "gamma", "vega", "theta"))])
def test_ac4_the_flag_changes_no_price_greek_or_record(sse_calendar, sse_sessions, convention, greeks):
    product = daily_snowball(sse_calendar)
    ko = _closes(product, sse_sessions)[40]
    args = (product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.97)
    kw = dict(greeks=greeks, greek_convention=convention)
    off = value_intraday(SnowballQuadEngineV2(), _request(*args, flag=False, **kw))
    on = value_intraday(SnowballQuadEngineV2(), _request(*args, flag=True, **kw))
    assert (on.price, on.contingent_pv, on.pending_receivable_pv) == (off.price, off.contingent_pv, off.pending_receivable_pv)
    assert [(g.name, g.value, g.status) for g in on.greeks] == [(g.name, g.value, g.status) for g in off.greeks]
    assert [r for r in on.records if r != "event_statistics:direct"] == list(off.records)
    assert off.event_statistics is None and off.next_ko_probability is None
    assert on.event_statistics is not None and on.next_ko_probability is not None


@pytest.mark.parametrize("build", ["daily", "monthly"])
@pytest.mark.parametrize("spot,expected", [(103.5, 1.0), (102.9, 0.0), (103.0, 1.0)])
def test_ac5_a_ko_fixing_at_the_instant_is_decided_exactly(sse_calendar, sse_sessions, build, spot, expected):
    product = daily_snowball(sse_calendar) if build == "daily" else dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[40 if build == "daily" else 5]
    res = value_intraday(SnowballQuadEngineV2(), _request(product, sse_sessions, ko.timestamp, spot))
    assert res.next_ko_event_id == ko.event_id and res.next_ko_probability == expected
    assert res.event_statistics is not None


@pytest.mark.parametrize("spot,expected", [(103.5, 1.0), (102.9, 0.0)])
def test_ac5_the_maturity_close_is_decided_without_statistics(sse_calendar, sse_sessions, spot, expected):
    product = dated_snowball(sse_calendar, T0)
    last = _closes(product, sse_sessions)[-1]
    res = value_intraday(SnowballQuadEngineV2(), _request(product, sse_sessions, last.timestamp, spot))
    assert res.method == "decided_at_valuation"
    assert res.next_ko_event_id == last.event_id and res.next_ko_probability == expected
    assert res.event_statistics is None and "decided" in res.numerical["event_statistics"]


def test_ac6_a_terminated_note_has_no_statistics(sse_calendar, sse_sessions):
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    # every past event fixes at 100 except today's close, which knocks out
    req = _request(product, sse_sessions, ko.timestamp + timedelta(minutes=1), 103.5, phase="after")
    req = IntradayValuationRequest(**{**req.__dict__, "fixings": tuple(
        Fixing(f.timestamp, 104.0 if f.timestamp == ko.timestamp else f.value) for f in req.fixings)})
    res = value_intraday(SnowballQuadEngineV2(), req)
    assert res.method == "terminated"
    assert res.event_statistics is None and res.next_ko_probability is None and res.next_ko_event_id is None
    assert "terminated" in res.numerical["event_statistics"]


def test_ac7_other_routes_refuse_the_output(sse_calendar, sse_sessions):
    from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    with pytest.raises(CapabilityError, match="event_statistics"):
        value_intraday(SnowballPDESolver(), _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.0))
