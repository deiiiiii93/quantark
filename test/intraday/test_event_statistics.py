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


def test_every_autocallable_route_delivers_event_statistics_and_no_other_does():
    autocallables = {"SnowballOption", "PhoenixOption", "KnockOutResetSnowballOption", "KnockInTerminationSnowballOption",
                     "DCNOption"}
    for row in INTRADAY_CAPABILITIES:
        if row.status == "supported":
            assert ("event_statistics" in row.outputs) == (row.product_type.__name__ in autocallables), row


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


# --- T3: Phoenix, KO-reset, KI-termination -----------------------------------------------------------------------------

from quantark.asset.equity.engine.quad.v2 import (KITerminationSnowballQuadEngineV2, KOResetSnowballQuadEngineV2,  # noqa: E402
                                                   PhoenixQuadEngineV2)
from quantark.asset.equity.lifecycle import AutocallableLifecycleState, ValuationPoint  # noqa: E402
from intraday.conftest import dated_ko_reset, dated_phoenix  # noqa: E402

KO_DAY = datetime(2026, 9, 16)          # the sixth monthly date: the last pre-KI KO and a post-KI KO share it


def _at(day, hh, mm):
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=SHANGHAI)


def test_phoenix_reads_its_ko_row_not_the_coupon_row_at_the_same_instant(sse_calendar, sse_sessions):
    """Every intraday Phoenix coupon shares its KO event's instant; the coupon row must never be read as the KO."""
    product = dated_phoenix(sse_calendar, T0, coupon_barrier=80.0)
    ko = _closes(product, sse_sessions)[5]
    res = value_intraday(PhoenixQuadEngineV2(), _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.97))
    assert res.next_ko_event_id == ko.event_id
    assert res.next_ko_probability == pytest.approx(_closed_form(102.97, 103.0), abs=1e-10)
    assert res.event_statistics.pv == pytest.approx(res.price, rel=1e-12, abs=1e-12)


def _ko_reset(cal, trigger=None):
    """Without a trigger: six pre-KI and twelve post-KI monthly KO dates. With one: schedule 2 on schedule 1's six
    dates (a triggered note that never knocks in matures with schedule 1)."""
    if trigger is None:
        return dated_ko_reset(cal, T0)
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
    product = dated_ko_reset(cal, T0, post_months=6)
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=T0, exercise_date=product.exercise_date,
        barrier_config=product.barrier_config, post_barrier_config=product.post_barrier_config,
        payoff_config=product.payoff_config, reset_trigger_barrier=trigger)


def _checkpoint(knocked_in=False, triggered=False):
    state = AutocallableLifecycleState(knocked_in=knocked_in, valuation_point=ValuationPoint(date=datetime(2026, 9, 15)))
    if triggered:
        assert state.mark_triggered()
    return state


@pytest.mark.parametrize("case,regime,barrier", [("alive", "pre", 103.0), ("knocked_in", "post", 95.0),
                                                 ("triggered", "post", 95.0)])
def test_ko_reset_reads_the_schedule_in_force(sse_calendar, sse_sessions, case, regime, barrier):
    product = _ko_reset(sse_calendar, trigger=90.0 if case == "triggered" else None)
    state = _checkpoint(knocked_in=case == "knocked_in", triggered=case == "triggered")
    spot = barrier - 0.03
    req = IntradayValuationRequest(product=product, pricing_env=flat_env(_at(KO_DAY, 14, 55), spot=spot, vol=VOL, r=R, q=Q),
                                   session_calendar=sse_sessions, variance_profile=DESK, lifecycle_state=state,
                                   event_statistics=True)
    res = value_intraday(KOResetSnowballQuadEngineV2(), req)
    ctx = resolve_context(req)
    event = next(e for e in ctx.numerical.remaining_events if e.event_id == res.next_ko_event_id)
    assert event.kind is EventKind.KO and event.regime == regime and event.timestamp == _at(KO_DAY, 15, 0)
    assert res.next_ko_probability == pytest.approx(_closed_form(spot, barrier), abs=1e-10)
    assert res.event_statistics.pv == pytest.approx(res.price, rel=1e-12, abs=1e-12)


def test_ko_reset_knocking_in_at_the_instant_reads_the_post_schedule_there(sse_calendar, sse_sessions):
    """Pinned (CP1): a knock-in decided at the instant puts schedule 2 in force there (D6), so the probability belongs to
    the post-KI KO at that instant, decided on the spot. Both KOs there are 0.0 at 70, so the event id and its regime,
    not the number, are what this pins."""
    req = IntradayValuationRequest(product=_ko_reset(sse_calendar),
                                   pricing_env=flat_env(_at(KO_DAY, 15, 0), spot=70.0, vol=VOL, r=R, q=Q),
                                   session_calendar=sse_sessions, variance_profile=DESK, lifecycle_state=_checkpoint(),
                                   event_statistics=True)
    res = value_intraday(KOResetSnowballQuadEngineV2(), req)
    event = next(e for e in resolve_context(req).numerical.remaining_events if e.event_id == res.next_ko_event_id)
    assert event.regime == "post" and event.timestamp == _at(KO_DAY, 15, 0)
    assert res.next_ko_probability == 0.0


def test_ki_termination_reads_its_ko_row(sse_calendar, sse_sessions):
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    base = dated_snowball(sse_calendar, T0)
    product = KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=T0, exercise_date=base.exercise_date,
        barrier_config=base.barrier_config, payoff_config=base.payoff_config)
    ko = _closes(product, sse_sessions)[5]
    res = value_intraday(KITerminationSnowballQuadEngineV2(),
                         _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.97))
    assert res.next_ko_event_id == ko.event_id
    assert res.next_ko_probability == pytest.approx(_closed_form(102.97, 103.0), abs=1e-10)
    assert res.event_statistics.pv == pytest.approx(res.price, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("which", ["mc", "analytical"])
def test_ac7_routes_without_statistics_refuse_the_output(sse_sessions, which):
    from quantark.asset.equity.engine.analytical.digital_option_engine import DigitalOptionAnalyticalEngine
    from quantark.asset.equity.engine.mc.digital_option_mc_engine import DigitalOptionMCEngine
    from intraday.conftest import digital
    ts = _at(datetime(2026, 9, 15), 14, 55)
    req = IntradayValuationRequest(product=digital(datetime(2026, 12, 15)), pricing_env=flat_env(ts),
                                   session_calendar=sse_sessions, variance_profile=DESK, event_statistics=True)
    with pytest.raises(CapabilityError, match="event_statistics"):
        value_intraday(DigitalOptionMCEngine() if which == "mc" else DigitalOptionAnalyticalEngine(), req)


def test_spot_curve_refuses_the_event_statistics_flag(sse_calendar, sse_sessions):
    """A curve carries no statistics per spot; asking for them is refused, never silently dropped."""
    from quantark.intraday.batch import spot_curve
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    req = _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.97)
    with pytest.raises(CapabilityError, match="event_statistics"):
        spot_curve(SnowballQuadEngineV2(), req, [102.5, 103.0])
    assert len(spot_curve(SnowballQuadEngineV2(), _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5),
                                                           102.97, flag=False), [102.5, 103.0])) == 2


# --- the PDE and Monte Carlo routes -------------------------------------------------------------------------------------

from quantark.asset.equity.engine.mc.phoenix_mc_engine import PhoenixMCEngine  # noqa: E402
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine  # noqa: E402
from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver  # noqa: E402
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver  # noqa: E402
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.util.enum.engine_enums import MonteCarloMethod  # noqa: E402

PATHS = 1 << 15


def _ki_termination(cal):
    from quantark.asset.equity.product.option.ki_termination_snowball_option import KnockInTerminationSnowballOption
    base = dated_snowball(cal, T0)
    return KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=T0, exercise_date=base.exercise_date,
        barrier_config=base.barrier_config, payoff_config=base.payoff_config)


def _dcn(cal):
    from intraday.test_route_pde_dcn import _dcn as build
    return build(cal, valuation=datetime(2026, 6, 18))


def _mc(cls, method=MonteCarloMethod.QUASI):
    return cls(params=MCParams(num_paths=PATHS, seed=3, use_antithetic=False), method=method)


ROUTES = {
    "pde_snowball": (SnowballPDESolver, lambda cal: dated_snowball(cal, T0), 5, 2e-3),
    "pde_phoenix": (PhoenixPDESolver, lambda cal: dated_phoenix(cal, T0, coupon_barrier=80.0), 5, 2e-3),
    "pde_ki_termination": (KITerminationSnowballPDESolver, _ki_termination, 5, 2e-3),
    "pde_dcn": (DCNPDEEngine, _dcn, 0, 2e-3),
    "mc_snowball": (lambda: _mc(SnowballMCEngine), lambda cal: dated_snowball(cal, T0), 5, 5e-4),
    "mc_phoenix": (lambda: _mc(PhoenixMCEngine), lambda cal: dated_phoenix(cal, T0, coupon_barrier=80.0), 5, 5e-4),
    "mc_ki_termination": (lambda: _mc(SnowballMCEngine), _ki_termination, 5, 5e-4),
}


@pytest.mark.parametrize("name", list(ROUTES))
def test_pde_and_mc_next_ko_probability_against_the_closed_form(sse_calendar, sse_sessions, name):
    engine, build, i, tol = ROUTES[name]
    product = build(sse_calendar)
    ko = _closes(product, sse_sessions)[i]
    spot = ko.barrier - 0.03
    res = value_intraday(engine(), _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), spot))
    assert res.next_ko_event_id == ko.event_id
    assert res.next_ko_probability == pytest.approx(_closed_form(spot, ko.barrier), abs=tol)
    assert res.event_statistics.pv == pytest.approx(res.contingent_pv, rel=1e-12, abs=1e-12)
    json.dumps(res.to_dict())


@pytest.mark.parametrize("method", [MonteCarloMethod.PSEUDO, MonteCarloMethod.RANDOMIZED_QUASI])
def test_mc_probability_is_within_its_sampling_error(sse_calendar, sse_sessions, method):
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    res = value_intraday(_mc(SnowballMCEngine, method),
                         _request(product, sse_sessions, ko.timestamp - timedelta(minutes=5), 102.97))
    p = _closed_form(102.97, 103.0)
    assert abs(res.next_ko_probability - p) < 4 * math.sqrt(p * (1 - p) / PATHS)


@pytest.mark.parametrize("case,barrier", [("alive", 103.0), ("knocked_in", 95.0)])
def test_the_pde_ko_reset_reads_the_schedule_in_force(sse_calendar, sse_sessions, case, barrier):
    req = IntradayValuationRequest(product=_ko_reset(sse_calendar),
                                   pricing_env=flat_env(_at(KO_DAY, 14, 55), spot=barrier - 0.03, vol=VOL, r=R, q=Q),
                                   session_calendar=sse_sessions, variance_profile=DESK, event_statistics=True,
                                   lifecycle_state=_checkpoint(knocked_in=case == "knocked_in"))
    res = value_intraday(KOResetSnowballPDESolver(), req)
    assert res.next_ko_probability == pytest.approx(_closed_form(barrier - 0.03, barrier), abs=2e-3)


@pytest.mark.parametrize("engine", [SnowballPDESolver, lambda: _mc(SnowballMCEngine)], ids=["pde", "mc"])
@pytest.mark.parametrize("spot,expected", [(103.5, 1.0), (102.9, 0.0), (103.0, 1.0)])
def test_pde_and_mc_decide_a_ko_fixing_at_the_instant_exactly(sse_calendar, sse_sessions, engine, spot, expected):
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    res = value_intraday(engine(), _request(product, sse_sessions, ko.timestamp, spot))
    assert res.next_ko_event_id == ko.event_id and res.next_ko_probability == expected


@pytest.mark.parametrize("engine", [SnowballPDESolver, lambda: _mc(SnowballMCEngine)], ids=["pde", "mc"])
def test_the_flag_changes_no_price_or_greek_on_pde_and_mc(sse_calendar, sse_sessions, engine):
    product = dated_snowball(sse_calendar, T0)
    ko = _closes(product, sse_sessions)[5]
    args = (product, sse_sessions, ko.timestamp - timedelta(minutes=60), 102.0)
    off = value_intraday(engine(), _request(*args, flag=False, greeks=("delta",), greek_convention="desk_bump"))
    on = value_intraday(engine(), _request(*args, flag=True, greeks=("delta",), greek_convention="desk_bump"))
    assert on.price == off.price and on.greeks[0].value == off.greeks[0].value
    assert on.numerical == off.numerical and on.event_statistics is not None
