"""Intraday value-surface seam (scenario-grid spec D1, D5, D9, A1, A4, A6-A10, AC13; task T6).

``prepare_surface`` resolves ONE intraday context per position and prices it through the intraday PDE route, so the
plan carries the solver the route priced with (refined when the route refined). ``solve_value_surfaces`` solves that
solver's value surface with the column instants as time nodes and reads every column onto a reporting spot axis with
the solver's own readout.

The gate (spec D8): at (spot0, now) the default-state pv is within 1 bp of unit notional of ``value_intraday``'s
contingent PV and delta within max(1% |reference delta|, 1e-3 x contract_multiplier) of its point delta. Unit notional
here: initial price x multiplier (autocallables), strike x multiplier (vanilla, barrier), the rebate (one-touch), the
notional (DCN).
"""
from __future__ import annotations

import dataclasses
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
from math import exp, log, pi, sqrt

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver,
                                              KOResetSnowballPDESolver, OneTouchPDESolver, PhoenixPDESolver,
                                              SnowballPDESolver)
from quantark.asset.equity.engine.pde.base_pde_solver import bind_shared_surface_layout
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.lifecycle import BarrierLifecycleState, ValuationPoint
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.asset.equity.product.option.barrier_option import BarrierOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.one_touch_option import OneTouchOption
from quantark.intraday import (MEASURES, Fixing, IntradaySurface, IntradayValuationRequest, SurfaceEvent, SurfacePlan,
                               VarianceProfile, prepare_surface, solve_value_surfaces, value_intraday)
from quantark.intraday.events import EventKind, resolve_timeline
from quantark.param import GridVolSurface
from quantark.util.enum.option_enums import BarrierDirection, BarrierType, ObservationType, OptionType
from quantark.util.exceptions import ValidationError

from intraday.conftest import SHANGHAI, dated_ko_reset, dated_phoenix, dated_snowball, flat_env
from intraday.test_route_pde_dcn import _six_month_request, _three_month_request

T0 = datetime(2026, 3, 16)
TS = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)           # a Tuesday morning between monthly observations
EXPIRY = datetime(2026, 10, 15)
HOUR = 1.0 / (365.0 * 24.0)
DESK = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))
SPOTS = tuple(100.0 * (0.90 + 0.0025 * k) for k in range(81))


# --- builders -----------------------------------------------------------------------------------------------------

def _history(product, sessions, ts, level=100.0, overrides=None):
    """A fixing at every contract instant strictly before ``ts`` (``overrides``: instant index -> level)."""
    timeline = resolve_timeline(product, sessions, flat_env(ts))
    instants = sorted({e.timestamp for e in timeline.events if e.timestamp < ts})
    overrides = overrides or {}
    return tuple(Fixing(t, overrides.get(i, level)) for i, t in enumerate(instants))


def _req(product, sessions, ts=TS, spot=100.0, fixings=None, env=None, **kw):
    fixings = _history(product, sessions, ts) if fixings is None else fixings
    return IntradayValuationRequest(product=product, pricing_env=env or flat_env(ts, spot=spot),
                                    session_calendar=sessions, variance_profile=DESK, fixings=fixings, **kw)


def _schedule(dates, barrier):
    return ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=barrier) for d in dates])


WEEKLY = [datetime(2026, 9, 18), datetime(2026, 9, 24), datetime(2026, 10, 9), datetime(2026, 10, 15)]


def _barrier(barrier_type, barrier, observation):
    schedule = _schedule(WEEKLY, barrier) if observation is ObservationType.DISCRETE else None
    option_type = OptionType.CALL if barrier_type in (BarrierType.UP_OUT, BarrierType.UP_IN) else OptionType.PUT
    return BarrierOption(strike=100.0, option_type=option_type, barrier=barrier, barrier_type=barrier_type,
                         exercise_date=EXPIRY, observation_type=observation, observation_schedule=schedule)


def _continuous_ki_snowball(cal):
    product = dated_snowball(cal, T0)
    product.barrier_config = replace(product.barrier_config, ki_continuous=True,
                                     ki_observation_type=ObservationType.CONTINUOUS, ki_observation_schedule=None)
    return product


def _one_touch():
    return OneTouchOption(barrier=104.0, barrier_direction=BarrierDirection.UP, rebate=1.0, exercise_date=EXPIRY,
                          observation_type=ObservationType.DISCRETE, observation_schedule=_schedule(WEEKLY, 104.0))


def _knocked_in_barrier_request(sessions):
    ui = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=110.0, barrier_type=BarrierType.UP_IN,
                       exercise_date=datetime(2026, 12, 15), initial_date=datetime(2026, 6, 15), rebate=0.0,
                       pay_at_hit=True, observation_type=ObservationType.CONTINUOUS)
    cp = BarrierLifecycleState(alive=True, knocked_in=True, hit_date=datetime(2026, 9, 1),
                               valuation_point=ValuationPoint(date=TS.replace(tzinfo=None)))
    return _req(ui, sessions, lifecycle_state=cp, fixings=())


def _family(name, cal, sessions):
    """(engine, request, unit notional) per family of the T6 gate table."""
    if name == "european":
        product = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=EXPIRY)
        return EuropeanPDESolver(PDEParams()), _req(product, sessions), 100.0
    if name == "american_put":
        product = AmericanOption(strike=100.0, option_type=OptionType.PUT, exercise_date=EXPIRY)
        return AmericanPDESolver(PDEParams()), _req(product, sessions), 100.0
    if name in ("ko_discrete", "ko_continuous", "ki_discrete", "ki_continuous"):
        observation = ObservationType.DISCRETE if name.endswith("discrete") else ObservationType.CONTINUOUS
        kind = BarrierType.UP_OUT if name.startswith("ko") else BarrierType.UP_IN
        return BarrierPDESolver(PDEParams()), _req(_barrier(kind, 110.0, observation), sessions), 100.0
    if name == "knocked_in_barrier":
        return BarrierPDESolver(PDEParams()), _knocked_in_barrier_request(sessions), 100.0
    if name == "one_touch":
        return OneTouchPDESolver(PDEParams()), _req(_one_touch(), sessions), 1.0
    if name == "snowball_discrete":
        return SnowballPDESolver(PDEParams()), _req(dated_snowball(cal, T0), sessions), 100.0
    if name == "snowball_continuous":
        return SnowballPDESolver(PDEParams()), _req(_continuous_ki_snowball(cal), sessions), 100.0
    if name == "snowball_knocked_in":
        product = dated_snowball(cal, T0)
        return (SnowballPDESolver(PDEParams()),
                _req(product, sessions, fixings=_history(product, sessions, TS, overrides={2: 70.0})), 100.0)
    if name == "phoenix_plain":
        return PhoenixPDESolver(PDEParams()), _req(dated_phoenix(cal, T0, memory=False), sessions), 100.0
    if name == "phoenix_memory":
        return (PhoenixPDESolver(PDEParams()),
                _req(dated_phoenix(cal, T0, memory=True, fixed_fraction=1.0 / 12.0), sessions), 100.0)
    if name == "phoenix_arrears":
        product = dated_phoenix(cal, T0, memory=True, fixed_fraction=1.0 / 12.0)
        fixings = _history(product, sessions, TS, overrides={4: 78.0})        # the August coupon is missed
        return PhoenixPDESolver(PDEParams()), _req(product, sessions, fixings=fixings), 100.0
    if name == "ko_reset":
        # booked 2026-09-01: no fixing is due yet (a KO-reset replay needs a checkpoint covering every due fixing)
        return KOResetSnowballPDESolver(PDEParams()), _req(dated_ko_reset(cal, datetime(2026, 9, 1)), sessions), 100.0
    if name == "dcn":
        return DCNPDEEngine(PDEParams()), _three_month_request(cal, sessions, DESK), 1_000_000.0
    raise KeyError(name)


FAMILIES = ("european", "american_put", "ko_discrete", "ko_continuous", "ki_discrete", "ki_continuous",
            "knocked_in_barrier", "one_touch", "snowball_discrete", "snowball_continuous", "snowball_knocked_in",
            "phoenix_plain", "phoenix_memory", "phoenix_arrears", "ko_reset", "dcn")


def _taus(plan, extra=()):
    """now, two intraday instants, the next close and (when inside the life) the first event instant."""
    out = {0.0, 0.5 * HOUR, 3.0 * HOUR, 29.0 * HOUR}
    out |= {e.tau for e in plan.events[:1] if e.tau > 0.0}
    out |= set(extra)
    return tuple(sorted(t for t in out if t <= plan.maturity_tau))


def _at(surface, side, state, measure, k, spot):
    j = int(np.flatnonzero(np.isclose(surface.spots, spot, rtol=0.0, atol=1e-12))[0])
    return float(getattr(surface, side)[state][MEASURES.index(measure), k, j])


def _claim(surface, side, state, measure, k, j):
    """The claim in ``state`` at the build instant's arrears (a memory Phoenix adds arrears0 x its unit slab)."""
    value = float(getattr(surface, side)[state][MEASURES.index(measure), k, j])
    units = getattr(surface, f"{side}_unit")
    if units is not None:
        value += surface.arrears0 * float(units[state][MEASURES.index(measure), k, j])
    return value


# --- the gate per family ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", FAMILIES)
def test_the_surface_at_spot0_and_now_is_inside_the_gate_for_every_family(name, sse_calendar, sse_sessions):
    engine, request, notional = _family(name, sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    assert isinstance(plan, SurfacePlan) and plan.covered, plan.reason
    point = value_intraday(engine, dataclasses.replace(request, greeks=("delta", "gamma"), greek_convention="point"))
    reference = point.price - point.pending_receivable_pv
    assert reference == point.contingent_pv and plan.contingent_pv0 == point.contingent_pv
    surface = solve_value_surfaces(plan, _taus(plan), (plan.spot0,))
    assert isinstance(surface, IntradaySurface) and surface.default_state == plan.default_state
    pv = _claim(surface, "pre", plan.default_state, "pv", 0, 0)
    delta = _claim(surface, "pre", plan.default_state, "delta", 0, 0)
    gamma = _claim(surface, "pre", plan.default_state, "gamma", 0, 0)
    ref_delta, ref_gamma = point.greek("delta").value, point.greek("gamma").value
    multiplier = float(getattr(request.product, "contract_multiplier", 1.0))
    pv_gate = 1e-4 * notional
    delta_gate = max(0.01 * abs(ref_delta), 1e-3 * multiplier)
    print(f"GATE {name}: pv {pv!r} ref {reference!r} |dPV| {abs(pv - reference):.3e} (gate {pv_gate:.1e}) "
          f"= {abs(pv - reference) / notional * 1e4:.4f} bp; delta {delta!r} ref {ref_delta!r} "
          f"|dDelta| {abs(delta - ref_delta):.3e} (gate {delta_gate:.3e}); gamma {gamma!r} ref {ref_gamma!r} "
          f"rel {abs(gamma - ref_gamma) / max(abs(ref_gamma), 1e-300):.3e}; nodes {len(surface.taus)} "
          f"points {surface.mesh_points} resolution {plan.resolution.get('resolution')}")
    assert abs(pv - reference) <= pv_gate
    assert abs(delta - ref_delta) <= delta_gate


@pytest.mark.parametrize("name", FAMILIES)
def test_with_no_extra_node_the_surface_is_the_route_price(name, sse_calendar, sse_sessions):
    engine, request, _ = _family(name, sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    surface = solve_value_surfaces(plan, (0.0,), (plan.spot0,))
    pv = _claim(surface, "pre", plan.default_state, "pv", 0, 0)
    print(f"ROUTE {name}: surface {pv!r} route {plan.contingent_pv0!r} rel {abs(pv / plan.contingent_pv0 - 1.0):.2e}")
    assert pv == pytest.approx(plan.contingent_pv0, rel=1e-10, abs=0.0)


# --- the plan -------------------------------------------------------------------------------------------------------

def test_the_plan_carries_the_route_solver_context_scalars_and_events(sse_calendar, sse_sessions):
    engine, request, _ = _family("snowball_discrete", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    ctx = plan.context
    assert plan.twin is ctx.numerical.product and plan.env is ctx.pricing_env and plan.spot0 == 100.0
    assert plan.built_at == TS and plan.maturity_tau == ctx.numerical.maturity_tau
    assert type(plan.solver) is SnowballPDESolver and plan.solver is not engine
    assert plan.method.startswith("pde_") and plan.resolution["resolution"] in ("resolved", "under_resolved")
    assert plan.states == ("alive", "ki") and plan.default_state == "alive" and plan.arrears0 == 0.0
    assert not plan.has_arrears_unit and not plan.composite and not plan.hard_bounded
    assert plan.pending_receivable_pv0 == 0.0 and plan.paid_cash0 == ctx.numerical.paid_cash
    assert plan.continuous_levels == ()
    taus = [e.tau for e in plan.events]
    assert taus == sorted(taus) and all(0.0 < t <= plan.maturity_tau for t in taus)
    assert all(isinstance(e, SurfaceEvent) for e in plan.events)
    for event in plan.events:                       # the twin's own floats, not recomputed
        own = [ctx.numerical.event_taus[e.event_id] for e in ctx.numerical.remaining_events
               if e.timestamp == event.timestamp]
        assert own and all(t == event.tau for t in own)
    first = plan.events[0]
    assert first.kinds == ("ki", "ko") and first.levels == (75.0, 103.0)
    assert plan.events[-1].tau == plan.maturity_tau and "terminal" in plan.events[-1].kinds
    assert 100.0 in plan.events[-1].levels                     # the strike of the terminal payoff


def test_the_plan_of_a_refined_route_carries_the_refined_solver(sse_calendar, sse_sessions):
    product = dated_snowball(sse_calendar, T0)
    probe = prepare_surface(SnowballPDESolver(PDEParams()), _req(product, sse_sessions))
    ts = probe.events[0].timestamp - timedelta(minutes=15)
    plan = prepare_surface(SnowballPDESolver(PDEParams()), _req(product, sse_sessions, ts=ts, spot=102.5))
    assert plan.resolution["points"] > 400 and plan.solver.grid_binder.config.points == plan.resolution["points"]
    surface = solve_value_surfaces(plan, (0.0,), (102.5,))
    assert surface.mesh_points == plan.resolution["points"]
    assert _at(surface, "pre", "alive", "pv", 0, 102.5) == pytest.approx(plan.contingent_pv0, rel=1e-10, abs=0.0)


def test_intraday_columns_on_a_route_refined_time_fill_are_solved(sse_calendar, sse_sessions):
    # built after Tuesday's close, the Wednesday close is a knock-out: the route refines the time fill and lifts
    # max_steps to exactly its own fill; each intraday column adds up to a day of steps, which must not be refused
    product = dated_snowball(sse_calendar, T0)
    after_close = datetime(2026, 9, 15, 15, 30, tzinfo=SHANGHAI)
    plan = prepare_surface(SnowballPDESolver(PDEParams()), _req(product, sse_sessions, ts=after_close))
    route_max = int(plan.solver.grid_binder.config.max_steps)
    assert plan.resolution["steps_per_day"] > 4.0 and plan.resolution["actual_steps"] <= route_max
    wednesday = [datetime(2026, 9, 16, h, m, tzinfo=SHANGHAI)
                 for h, m in ((9, 30), (10, 30), (11, 30), (13, 0), (14, 0))]
    taus = ((0.0,) + tuple((t - after_close).total_seconds() / (365.0 * 86400.0) for t in wednesday)
            + (plan.events[0].tau,))
    surface = solve_value_surfaces(plan, taus, (100.0,))
    assert surface.layouts.time.actual_steps > route_max
    assert int(plan.solver.grid_binder.config.max_steps) == route_max          # the plan's solver is untouched
    reference = value_intraday(SnowballPDESolver(PDEParams()), _req(product, sse_sessions, ts=after_close))
    gap = abs(float(surface.pre["alive"][0, 0, 0]) - reference.contingent_pv)
    print(f"REFINED FILL: route max_steps {route_max} surface steps {surface.layouts.time.actual_steps} "
          f"|dPV| {gap:.3e}")
    assert gap <= 1e-2


def test_continuous_levels_are_reported_once(sse_calendar, sse_sessions):
    plan = prepare_surface(*_family("snowball_continuous", sse_calendar, sse_sessions)[:2])
    assert plan.continuous_levels == (75.0,) and all(75.0 not in e.levels or "ki" in e.kinds for e in plan.events)
    ko = prepare_surface(*_family("ko_continuous", sse_calendar, sse_sessions)[:2])
    assert ko.continuous_levels == (110.0,) and ko.hard_bounded and not ko.composite
    assert [e.kinds for e in ko.events] == [("terminal",)] and ko.events[0].levels == (100.0,)


def test_family_states_and_defaults(sse_calendar, sse_sessions):
    expected = {"european": (("alive",), "alive"), "american_put": (("alive",), "alive"),
                "ki_discrete": (("alive", "ki"), "alive"), "knocked_in_barrier": (("ki",), "ki"),
                "snowball_knocked_in": (("alive", "ki"), "ki"), "dcn": (("alive", "ki"), "alive"),
                "phoenix_memory": (("alive", "ki"), "alive")}
    for name, (states, default) in expected.items():
        plan = prepare_surface(*_family(name, sse_calendar, sse_sessions)[:2])
        assert (plan.states, plan.default_state) == (states, default), name
    assert prepare_surface(*_family("ki_discrete", sse_calendar, sse_sessions)[:2]).composite
    assert prepare_surface(*_family("phoenix_memory", sse_calendar, sse_sessions)[:2]).has_arrears_unit
    assert not prepare_surface(*_family("phoenix_plain", sse_calendar, sse_sessions)[:2]).has_arrears_unit
    # the cash of one missed period exists only when every period pays the same coupon
    equal = prepare_surface(*_family("phoenix_memory", sse_calendar, sse_sessions)[:2])
    assert equal.arrears_period_cash == pytest.approx(100.0 * 0.12 / 12.0, rel=1e-15)
    accrued = prepare_surface(PhoenixPDESolver(PDEParams()), _req(dated_phoenix(sse_calendar, T0, memory=True), sse_sessions))
    assert accrued.covered and accrued.has_arrears_unit and accrued.arrears_period_cash == 0.0
    # per-record accrual factors outrank the fixed fraction: unequal factors are unequal coupons
    factored = dated_phoenix(sse_calendar, T0, memory=True, fixed_fraction=1.0 / 12.0)
    count = len(factored.barrier_config.ko_observation_schedule.records)
    factored.accrual_config = replace(factored.accrual_config,
                                      accrual_factors=[(1.0 + 0.1 * (i % 2)) / 12.0 for i in range(count)])
    factored.validate()
    assert len({factored.coupon_period_fraction(i) for i in range(count)}) == 2
    uneven = prepare_surface(PhoenixPDESolver(PDEParams()), _req(factored, sse_sessions))
    assert uneven.has_arrears_unit and uneven.arrears_period_cash == 0.0


# --- uncovered plans ----------------------------------------------------------------------------------------------

def test_uncovered_plans_say_why_and_never_raise(sse_calendar, sse_sessions):
    snowball = dated_snowball(sse_calendar, T0)
    mc = prepare_surface(SnowballMCEngine(), _req(snowball, sse_sessions))
    assert not mc.covered and "PDE" in mc.reason
    european = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=EXPIRY)
    analytical = prepare_surface(BlackScholesEngine(), _req(european, sse_sessions))
    assert not analytical.covered and "no intraday route" in analytical.reason
    knocked_out = _req(snowball, sse_sessions, fixings=_history(snowball, sse_sessions, TS, overrides={3: 104.0}))
    terminated = prepare_surface(SnowballPDESolver(PDEParams()), knocked_out)
    assert not terminated.covered and "terminated" in terminated.reason
    assert terminated.paid_cash0 + terminated.pending_receivable_pv0 > 0.0       # the cash is still reported
    expiry_touch = OneTouchOption(barrier=104.0, barrier_direction=BarrierDirection.UP, rebate=1.0,
                                  exercise_date=EXPIRY, observation_type=ObservationType.EXPIRY)
    replicated = prepare_surface(OneTouchPDESolver(PDEParams()), _req(expiry_touch, sse_sessions))
    assert not replicated.covered and "without a grid" in replicated.reason
    last = resolve_timeline(snowball, sse_sessions, flat_env(TS)).terminal().timestamp
    at_maturity = _req(snowball, sse_sessions, ts=last, fixings=_history(snowball, sse_sessions, last))
    decided = prepare_surface(SnowballPDESolver(PDEParams()), at_maturity)
    assert not decided.covered and "decided at the valuation instant" in decided.reason
    dcn_ko = prepare_surface(DCNPDEEngine(PDEParams()),
                             _six_month_request(sse_calendar, sse_sessions, DESK, spot=104.0))
    assert not dcn_ko.covered and dcn_ko.reason
    smile = GridVolSurface(strikes=[80.0, 100.0, 120.0], maturities=[0.1, 1.0],
                           iv_grid=np.array([[0.25, 0.20, 0.22], [0.24, 0.20, 0.21]]))
    env = flat_env(TS)
    env.vol_surface = smile
    smiled = prepare_surface(SnowballPDESolver(PDEParams()), _req(snowball, sse_sessions, env=env))
    assert not smiled.covered and "strike-dependent" in smiled.reason
    for plan in (mc, analytical, terminated, replicated, decided, dcn_ko, smiled):
        print(f"UNCOVERED: {plan.reason}")
        with pytest.raises(ValidationError, match="not covered"):
            solve_value_surfaces(plan, (0.0,), (100.0,))


def test_an_invalid_request_still_raises():
    with pytest.raises(ValidationError):
        prepare_surface(SnowballPDESolver(PDEParams()), object())


# --- columns ------------------------------------------------------------------------------------------------------

def test_a_snowball_ko_observation_column(sse_calendar, sse_sessions):
    engine, request, _ = _family("snowball_discrete", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    ko = plan.events[0]
    taus = (0.0, 3.0 * HOUR, ko.tau)
    surface = solve_value_surfaces(plan, taus, SPOTS)
    k = 2
    assert surface.event_columns == {k: (75.0, 103.0)}
    pre = surface.pre["alive"][MEASURES.index("pv"), k]
    post = surface.post["alive"][MEASURES.index("pv"), k]
    s = np.asarray(SPOTS)
    # before the event the claim is continuous across the barrier: neighbouring reporting cells move by a fraction of
    # the knock-out jump; after it the value above the barrier's cell is the knock-out cash, discounted to payment
    event = next(e for e in plan.context.timeline.events if e.kind is EventKind.KO and e.timestamp == ko.timestamp)
    pay_tau = (event.payment_timestamp - TS).total_seconds() / (365.0 * 86400.0)
    cash = event.cash * exp(-0.03 * (pay_tau - ko.tau))
    above = s >= 103.0 * 1.0025
    assert np.allclose(post[above], cash, rtol=1e-12, atol=0.0)
    jump = abs(cash - float(np.interp(103.0, s, pre)))
    i = int(np.searchsorted(s, 103.0))
    assert abs(pre[i] - pre[i - 1]) < 0.2 * jump
    for col in (0, 1):                                           # non-event columns: pre is post, bit for bit
        for state in surface.states:
            assert np.array_equal(surface.pre[state][:, col], surface.post[state][:, col])


def test_a_tau_within_same_instant_of_an_event_is_solved_at_the_event_node(sse_calendar, sse_sessions):
    engine, request, _ = _family("snowball_discrete", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    ko = plan.events[0].tau
    near = ko + 1e-12
    assert near != ko
    exact = solve_value_surfaces(plan, (0.0, ko), SPOTS[::10])
    nudged = solve_value_surfaces(plan, (0.0, near), SPOTS[::10])
    assert nudged.node_taus[1] == ko and nudged.taus[1] == near and nudged.event_columns == exact.event_columns
    for state in plan.states:
        assert np.array_equal(nudged.pre[state], exact.pre[state])
        assert np.array_equal(nudged.post[state], exact.post[state])


def test_columns_after_maturity_are_not_live_and_zero_and_maturity_is_live(sse_calendar, sse_sessions):
    product = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=datetime(2026, 9, 18))
    plan = prepare_surface(EuropeanPDESolver(PDEParams()), _req(product, sse_sessions))
    taus = (0.0, 24.0 * HOUR, plan.maturity_tau, plan.maturity_tau + 24.0 * HOUR)
    spots = SPOTS[20:61:4]                                        # 95 .. 105: inside a three-day mesh
    surface = solve_value_surfaces(plan, taus, spots, vol_bump=0.01)
    assert surface.live.tolist() == [True, True, True, False]
    assert np.all(surface.pre["alive"][:, 3] == 0.0) and np.all(surface.post["alive"][:, 3] == 0.0)
    assert np.all(surface.vega_pre["alive"][3] == 0.0)
    payoff = np.maximum(np.asarray(spots) - 100.0, 0.0)
    pv = surface.post["alive"][MEASURES.index("pv"), 2]
    assert np.allclose(pv, payoff, rtol=0.0, atol=0.05)                         # the payoff column, read linearly
    assert surface.event_columns == {2: (100.0,)}


def test_unordered_or_negative_taus_and_bad_spots_are_refused(sse_calendar, sse_sessions):
    plan = prepare_surface(*_family("european", sse_calendar, sse_sessions)[:2])
    for taus in ((0.1 * HOUR, 0.0), (-HOUR,), (0.0, 0.0), ()):
        with pytest.raises(ValidationError):
            solve_value_surfaces(plan, taus, (100.0,))
    for spots in ((101.0, 100.0), (-1.0,), (), (float("nan"),)):
        with pytest.raises(ValidationError):
            solve_value_surfaces(plan, (0.0,), spots)
    # the surface's own mesh reaches past any reporting spot; a frozen layout that does not is refused, never
    # extrapolated
    narrow = solve_value_surfaces(plan, (0.0,), (100.0,)).layouts
    with pytest.raises(ValidationError, match="domain"):
        solve_value_surfaces(plan, (0.0,), (1.0,), frozen_layout=narrow)


# --- the reading method -------------------------------------------------------------------------------------------

def test_delta_and_gamma_are_the_solver_readout_at_each_reporting_spot(sse_calendar, sse_sessions):
    engine, request, _ = _family("snowball_discrete", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    taus = (0.0, 3.0 * HOUR, plan.events[0].tau)
    spots = SPOTS[::4]
    surface = solve_value_surfaces(plan, taus, spots)
    sol = deepcopy(plan.solver).solve_value_surface(plan.twin, plan.env, extra_times=surface.node_taus,
                                                    frozen_layout=surface.layouts)
    readout = plan.solver.params.readout
    for k, tau in enumerate(surface.node_taus):
        col = sol.step_of[float(tau)]
        for side in ("pre", "post"):
            for state in plan.states:
                column = getattr(sol, side)[state][:, col]
                for j, spot in enumerate(spots):
                    price = readout.price(column, spot, sol.layout)
                    delta, gamma = readout.delta_gamma(column, spot, sol.layout)
                    got = getattr(surface, side)[state][:, k, j]
                    assert got[0] == price
                    assert got[1] == pytest.approx(delta, rel=1e-12, abs=1e-14)
                    assert got[2] == pytest.approx(gamma, rel=1e-12, abs=1e-14)


# --- American (A10, AC13) -----------------------------------------------------------------------------------------

def test_an_american_column_never_falls_below_the_obstacle(sse_calendar, sse_sessions):
    # a wide domain: the American put's lower Dirichlet row is K x multiplier (the S -> 0 limit) at the mesh's lower
    # edge, so a reporting spot near a narrow mesh's edge reads that row's contamination (reported, not fixed here)
    from quantark.asset.equity.engine.pde.grid import GridConfig
    product = AmericanOption(strike=115.0, option_type=OptionType.PUT, exercise_date=EXPIRY)
    plan = prepare_surface(AmericanPDESolver(PDEParams(grid=GridConfig(num_std=8.0))), _req(product, sse_sessions))
    taus = (0.0, 0.5 * HOUR, 29.0 * HOUR, 0.05, plan.maturity_tau)
    spots = tuple(100.0 * (0.85 + 0.005 * k) for k in range(61))
    surface = solve_value_surfaces(plan, taus, spots)
    intrinsic = np.maximum(115.0 - np.asarray(spots), 0.0)
    for side in ("pre", "post"):
        pv = getattr(surface, side)["alive"][MEASURES.index("pv")]
        assert np.all(pv >= intrinsic[None, :])
    assert np.array_equal(surface.pre["alive"], surface.post["alive"])          # exercise is not an event
    delta = surface.pre["alive"][MEASURES.index("delta")]
    gamma = surface.pre["alive"][MEASURES.index("gamma")]
    deep = np.asarray(spots) <= 95.0
    for k in range(len(taus)):
        assert np.all(delta[k, deep] == -1.0) and np.all(gamma[k, deep] == 0.0), k


# --- composites (A9) ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("observation", [ObservationType.DISCRETE, ObservationType.CONTINUOUS])
def test_a_knock_in_composite_reads_alive_and_ki_against_value_intraday(observation, sse_sessions):
    product = _barrier(BarrierType.UP_IN, 110.0, observation)
    plan = prepare_surface(BarrierPDESolver(PDEParams()), _req(product, sse_sessions))
    assert plan.composite and plan.states == ("alive", "ki")
    assert plan.hard_bounded is (observation is ObservationType.CONTINUOUS)
    check = (94.0, 100.0, 106.0)
    surface = solve_value_surfaces(plan, (0.0, 3.0 * HOUR, 29.0 * HOUR), check)
    assert isinstance(surface.layouts, tuple) and len(surface.layouts) == 2
    vanilla = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, exercise_date=EXPIRY)
    for j, spot in enumerate(check):
        alive = value_intraday(BarrierPDESolver(PDEParams()), _req(product, sse_sessions, spot=spot)).contingent_pv
        ki = value_intraday(EuropeanPDESolver(PDEParams()), _req(vanilla, sse_sessions, spot=spot)).contingent_pv
        got_alive = float(surface.pre["alive"][0, 0, j])
        got_ki = float(surface.pre["ki"][0, 0, j])
        print(f"COMPOSITE {observation.name} S={spot}: alive {got_alive!r} ref {alive!r} "
              f"({abs(got_alive - alive):.2e}); ki {got_ki!r} ref {ki!r} ({abs(got_ki - ki):.2e})")
        assert abs(got_alive - alive) <= 1e-2 and abs(got_ki - ki) <= 1e-2


def test_a_continuous_knock_in_beyond_its_hard_bound_is_the_vanilla(sse_sessions):
    product = _barrier(BarrierType.UP_IN, 110.0, ObservationType.CONTINUOUS)
    plan = prepare_surface(BarrierPDESolver(PDEParams()), _req(product, sse_sessions))
    spots = (100.0, 108.0, 110.0, 112.0, 115.0)
    surface = solve_value_surfaces(plan, (0.0, 3.0 * HOUR), spots)
    beyond = np.asarray(spots) >= 110.0
    for side in ("pre", "post"):
        alive, ki = getattr(surface, side)["alive"], getattr(surface, side)["ki"]
        assert np.array_equal(alive[:, :, beyond], ki[:, :, beyond])         # rebate 0: the knock-out leg is 0 there
        assert not np.array_equal(alive[0, :, 0], ki[0, :, 0])


# --- vega (A4) ----------------------------------------------------------------------------------------------------

def _shifted(request, shift):
    env = deepcopy(request.pricing_env)
    env.vol_surface = env.vol_surface.parallel_shifted(shift)
    return dataclasses.replace(request, pricing_env=env)


@pytest.mark.parametrize("name", ["european", "snowball_discrete"])
def test_vega_is_the_central_difference_of_two_shifted_inner_surfaces(name, sse_calendar, sse_sessions):
    engine, request, notional = _family(name, sse_calendar, sse_sessions)
    b = 0.01
    plan = prepare_surface(engine, request)
    surface = solve_value_surfaces(plan, (0.0, 3.0 * HOUR), (plan.spot0,), vol_bump=b)
    up = value_intraday(engine, _shifted(request, b)).contingent_pv
    down = value_intraday(engine, _shifted(request, -b)).contingent_pv
    reference = (up - down) / (2.0 * b) * 0.01
    got = float(surface.vega_pre[plan.default_state][0, 0])
    bound = 2.0 * 1e-4 * notional / (2.0 * b) * 0.01
    print(f"VEGA {name}: surface {got!r} reference {reference!r} gap {abs(got - reference):.3e} bound {bound:.3e}")
    assert abs(got - reference) <= bound
    assert np.array_equal(surface.vega_pre[plan.default_state], surface.vega_post[plan.default_state])
    if name == "european":
        ctx = plan.context
        T = plan.maturity_tau
        tau_td = float(ctx.pricing_env.vol_surface.time_map.to_trading(T))
        sigma = 0.20
        forward = 100.0 * exp((0.03 - 0.01) * T)
        d1 = (log(forward / 100.0) + 0.5 * sigma * sigma * tau_td) / (sigma * sqrt(tau_td))
        closed = exp(-0.03 * T) * forward * exp(-0.5 * d1 * d1) / sqrt(2.0 * pi) * sqrt(tau_td) * 0.01
        print(f"VEGA european closed form {closed!r} surface {got!r} rel {abs(got / closed - 1.0):.3e}")
        assert got > 0.0 and abs(got / closed - 1.0) < 0.02


def test_vega_solves_reuse_the_base_spatial_mesh(sse_calendar, sse_sessions, monkeypatch):
    engine, request, _ = _family("snowball_discrete", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    seen = []
    original = SnowballPDESolver.solve_value_surface

    def spy(self, product, env, *, extra_times, frozen_layout=None):
        sol = original(self, product, env, extra_times=extra_times, frozen_layout=frozen_layout)
        seen.append((frozen_layout, sol.layout))
        return sol

    monkeypatch.setattr(SnowballPDESolver, "solve_value_surface", spy)
    solve_value_surfaces(plan, (0.0, 3.0 * HOUR), (100.0,), vol_bump=0.01)
    assert len(seen) == 3 and seen[0][0] is None
    base = seen[0][1]
    for frozen, layout in seen[1:]:
        assert frozen is base and layout.spatial is base.spatial


# --- shared mesh --------------------------------------------------------------------------------------------------

def test_two_positions_on_one_shared_mesh(sse_calendar, sse_sessions):
    plans = [prepare_surface(*_family(name, sse_calendar, sse_sessions)[:2])
             for name in ("european", "snowball_discrete")]
    taus = (0.0, 0.5 * HOUR, 3.0 * HOUR, 29.0 * HOUR)
    layouts = bind_shared_surface_layout([p.shared_member(taus) for p in plans])
    surfaces = [solve_value_surfaces(p, taus, (100.0,), frozen_layout=layouts[i]) for i, p in enumerate(plans)]
    assert surfaces[0].mesh_points == surfaces[1].mesh_points
    assert surfaces[0].layouts.spatial is surfaces[1].layouts.spatial
    for name, plan, surface in zip(("european", "snowball_discrete"), plans, surfaces):
        engine, request, notional = _family(name, sse_calendar, sse_sessions)
        point = value_intraday(engine, dataclasses.replace(request, greeks=("delta",), greek_convention="point"))
        pv, delta = float(surface.pre["alive"][0, 0, 0]), float(surface.pre["alive"][1, 0, 0])
        ref_delta = point.greek("delta").value
        print(f"SHARED {name}: |dPV| {abs(pv - point.contingent_pv):.3e} |dDelta| {abs(delta - ref_delta):.3e} "
              f"points {surface.mesh_points}")
        assert abs(pv - point.contingent_pv) <= 1e-4 * notional
        assert abs(delta - ref_delta) <= max(0.01 * abs(ref_delta), 1e-3)


# --- the reporting axis inside the route's reach (2026-12-12) -----------------------------------------------------

GATE_MULTIPLES = (0.90, 0.95, 1.00, 1.05, 1.10)


def _short_snowball(cal, ko=103.0):
    """8 monthly observations from 2026-03-06: matures 2026-11-06, 7 weeks after TS. The build instant's own mesh
    ends at 73.9 (the KI barrier's margin), 2.6 std under S=90, where the route at 90 puts its edge at 67.1."""
    return dated_snowball(cal, datetime(2026, 3, 6), months=8, ko=ko)


def _route_at(engine, request, spot):
    env = request.pricing_env
    quote = env.spot_quote
    env = dataclasses.replace(env, spot_quote=dataclasses.replace(quote, spot=float(spot)))
    return value_intraday(engine, dataclasses.replace(request, pricing_env=env, greeks=("delta",),
                                                      greek_convention="point"))


def _assert_column_zero_is_the_route(surface, state, engine, request, notional, multiples, label):
    for m in multiples:
        j = int(round((m - 0.90) / 0.0025))
        spot = surface.spots[j]
        ref = _route_at(engine, request, spot)
        pv, delta = _claim(surface, "pre", state, "pv", 0, j), _claim(surface, "pre", state, "delta", 0, j)
        ref_delta = ref.greek("delta").value
        tol = max(0.01 * abs(ref_delta), 1e-3 * float(getattr(request.product, "contract_multiplier", 1.0)))
        gap_bp = abs(pv - ref.contingent_pv) / notional * 1e4
        print(f"AXIS {label} S={spot:g}: |dPV| {gap_bp:.4f} bp |dDelta|/tol {abs(delta - ref_delta) / tol:.3f}")
        assert gap_bp <= 1.0, (label, spot)
        assert abs(delta - ref_delta) <= tol, (label, spot)


def test_column_zero_is_the_route_at_every_gate_spot_of_a_short_snowball(sse_calendar, sse_sessions):
    # on the build instant's own mesh: 5.73 bp and 27.5x the delta tolerance at S=90, 0.42 bp and 2.4x at S=95
    engine = SnowballPDESolver(PDEParams())
    request = _req(_short_snowball(sse_calendar), sse_sessions)
    plan = prepare_surface(engine, request)
    surface = solve_value_surfaces(plan, (0.0,), SPOTS)
    _assert_column_zero_is_the_route(surface, plan.default_state, engine, request, 100.0, GATE_MULTIPLES, "snowball")


def _route_mesh_is_kept(narrow, wide):
    """Every node of ``narrow`` (the route's own mesh) is a node of ``wide``, contiguously and bitwise, and the
    cells appended past each edge have that edge cell's size."""
    x, y = np.asarray(narrow.spatial.x), np.asarray(wide.spatial.x)
    k = int(np.searchsorted(y, x[0]))
    assert np.array_equal(y[k:k + len(x)], x) and np.array_equal(wide.spatial.s[k:k + len(x)], narrow.spatial.s)
    assert np.allclose(np.diff(y[:k + 1]), x[1] - x[0], rtol=1e-12, atol=0.0)
    assert np.allclose(np.diff(y[k + len(x) - 1:]), x[-1] - x[-2], rtol=1e-12, atol=0.0)
    return k, len(y) - k - len(x)


@pytest.mark.parametrize("name", ["european", "ko_discrete", "ki_discrete", "one_touch"])
def test_the_reaching_mesh_keeps_every_route_node_so_spot0_is_the_route(name, sse_calendar, sse_sessions):
    # the layout reaching past the axis ends is the route's own mesh with edge-sized cells appended outward: no
    # interior node moves, so spot0 reads the route's nodes and stencil, and only the far boundary is further away
    engine, request, notional = _family(name, sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    narrow = solve_value_surfaces(plan, (0.0,), (plan.spot0,))       # spot0 alone: the route's own layout(s)
    wide = solve_value_surfaces(plan, (0.0,), SPOTS)
    pairs = (zip(narrow.layouts, wide.layouts) if isinstance(wide.layouts, tuple)
             else [(narrow.layouts, wide.layouts)])
    appended = [_route_mesh_is_kept(a, b) for a, b in pairs]
    assert any(below + above > 0 for below, above in appended)
    j = SPOTS.index(100.0)
    pv = _claim(wide, "pre", plan.default_state, "pv", 0, j)
    assert abs(pv / plan.contingent_pv0 - 1.0) <= 1e-12, (name, pv, plan.contingent_pv0)


def test_the_axis_ends_of_a_three_day_dcn_are_on_its_mesh_and_match_the_route(sse_calendar, sse_sessions):
    # the build instant's own mesh was [90.65, 110.31] (the +/-10% floor): S=90 was outside it and refused
    engine, request, notional = _family("dcn", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    surface = solve_value_surfaces(plan, (0.0,), SPOTS)
    lo, hi = surface.layouts.spatial.bounds
    assert lo < 90.0 and hi > 110.0
    # spot0 too: the route's own domain now reaches past its knock-in barrier (its edge row's premise), where the
    # +/-10% floor had read delta 206.98 against 195.1
    _assert_column_zero_is_the_route(surface, plan.default_state, engine, request, notional, GATE_MULTIPLES, "dcn")


def test_a_shared_mesh_reaches_past_the_reporting_axis(sse_calendar, sse_sessions):
    from quantark.intraday import bind_shared_surface_layouts

    engine = SnowballPDESolver(PDEParams())
    requests = [_req(_short_snowball(sse_calendar, ko=ko), sse_sessions) for ko in (103.0, 104.0)]
    plans = [prepare_surface(engine, r) for r in requests]
    taus = (0.0, 0.5 * HOUR, 29.0 * HOUR)
    layouts = bind_shared_surface_layouts(plans, taus, SPOTS)
    assert layouts[0].spatial is layouts[1].spatial and layouts[0].spatial.bounds[0] < 70.0
    for k, (plan, request) in enumerate(zip(plans, requests)):
        surface = solve_value_surfaces(plan, taus, SPOTS, frozen_layout=layouts[k])
        assert surface.layouts.spatial is layouts[0].spatial
        _assert_column_zero_is_the_route(surface, plan.default_state, engine, request, 100.0, GATE_MULTIPLES,
                                         f"shared {k}")
    # an axis inside every member's anchors adds no reach: the layouts are bind_shared_surface_layout's own
    inner = bind_shared_surface_layouts(plans, taus, (100.0,))
    plain = bind_shared_surface_layout([p.shared_member(taus) for p in plans])
    assert [layout.spatial.bounds for layout in inner] == [layout.spatial.bounds for layout in plain]


def test_the_close_before_a_holiday_gap_and_an_observation_is_refined_per_trading_day(sse_calendar, sse_sessions):
    # 09-30 15:00 is the last close before the 10-08 KO observation, across the National Day holiday: one trading day
    # of variance (the folded overnight and 10-08's sessions) over 8 calendar days. Refined as 8 calendar days in
    # pieces uniform in calendar time, 10-08's sessions -- 0.70 of the interval's variance -- carried 2-3 steps, and
    # the column at S=105 missed the route by 0.19 bp and 3.9x the delta tolerance
    engine = SnowballPDESolver(PDEParams())
    product = _short_snowball(sse_calendar)
    request = _req(product, sse_sessions)
    plan = prepare_surface(engine, request)
    closes = [datetime(2026, 9, d, 15, 0, tzinfo=SHANGHAI) for d in (15, 16, 17, 18, 21, 22, 23, 24, 25, 28, 29, 30)]
    closes.append(datetime(2026, 10, 8, 15, 0, tzinfo=SHANGHAI))
    taus = (0.0, *((c - TS).total_seconds() / (365.0 * 86400.0) for c in closes))
    surface = solve_value_surfaces(plan, taus, SPOTS)
    k, j = taus.index((closes[-2] - TS).total_seconds() / (365.0 * 86400.0)), SPOTS.index(105.0)
    later = _req(product, sse_sessions, ts=closes[-2], spot=105.0)
    ref = value_intraday(engine, dataclasses.replace(later, greeks=("delta",), greek_convention="point"))
    pv, delta = _claim(surface, "pre", plan.default_state, "pv", k, j), _claim(surface, "pre", plan.default_state,
                                                                                "delta", k, j)
    ref_delta = ref.greek("delta").value
    gap_bp = abs(pv - ref.contingent_pv) / 100.0 * 1e4
    print(f"09-30 S=105: |dPV| {gap_bp:.4f} bp |dDelta|/tol {abs(delta - ref_delta) / (0.01 * abs(ref_delta)):.3f}")
    assert gap_bp <= 1.0
    assert abs(delta - ref_delta) <= max(0.01 * abs(ref_delta), 1e-3)


def test_a_hard_bounded_or_composite_position_never_joins_a_shared_mesh(sse_calendar, sse_sessions):
    for name in ("ko_continuous", "ki_discrete"):
        plan = prepare_surface(*_family(name, sse_calendar, sse_sessions)[:2])
        with pytest.raises(ValidationError, match="own mesh"):
            plan.shared_member((0.0, HOUR))


# --- Phoenix arrears ----------------------------------------------------------------------------------------------

def test_a_memory_phoenix_carries_its_arrears_through_the_unit_slab(sse_calendar, sse_sessions):
    engine, request, notional = _family("phoenix_arrears", sse_calendar, sse_sessions)
    plan = prepare_surface(engine, request)
    ctx = plan.context
    assert plan.has_arrears_unit and ctx.numerical.lifecycle_state.coupon_memory_count == 1
    assert plan.arrears0 == plan.twin.coupon_config.initial_coupon_arrears > 0.0 and plan.arrears_count0 == 1
    assert plan.arrears0 == pytest.approx(plan.arrears_period_cash, rel=1e-15)
    surface = solve_value_surfaces(plan, (0.0, 3.0 * HOUR), (plan.spot0,))
    assert surface.arrears0 == plan.arrears0
    reference = value_intraday(engine, request).contingent_pv
    zero = float(surface.pre["alive"][0, 0, 0])
    unit = float(surface.pre_unit["alive"][0, 0, 0])
    full = zero + plan.arrears0 * unit
    print(f"PHOENIX arrears: full {full!r} ref {reference!r} gap {abs(full - reference):.3e}; zero-arrears "
          f"{zero!r} gap {abs(zero - reference):.3e}")
    assert abs(full - reference) <= 1e-4 * notional
    assert abs(zero - reference) > 1e-4 * notional


# --- column 0 at an event instant (documented behaviour) ---------------------------------------------------------

@pytest.mark.parametrize("phase", ["before", "after"])
def test_column_zero_at_an_event_instant(phase, sse_calendar, sse_sessions):
    product = dated_snowball(sse_calendar, T0)
    probe = prepare_surface(SnowballPDESolver(PDEParams()), _req(product, sse_sessions))
    ts = probe.events[0].timestamp
    fixings = _history(product, sse_sessions, ts) + ((Fixing(ts, 100.0),) if phase == "after" else ())
    request = _req(product, sse_sessions, ts=ts, fixings=fixings, event_phase=phase)
    plan = prepare_surface(SnowballPDESolver(PDEParams()), request)
    assert plan.covered
    surface = solve_value_surfaces(plan, (0.0,), (100.0,))                   # the route's own layout
    pre, post = float(surface.pre["alive"][0, 0, 0]), float(surface.post["alive"][0, 0, 0])
    reference = value_intraday(SnowballPDESolver(PDEParams()), request).contingent_pv
    print(f"COLUMN0 {phase}: pre {pre!r} post {post!r} contingent {reference!r} events at 0: "
          f"{surface.event_columns.get(0)}")
    if phase == "before":
        # the instant's events are still pending: away from their levels the route's claim is the post column (pre is
        # post there); inside the knock-out level's cell the route decides the event at the exact spot (here: no
        # knock-out, the pre column) while the post column is the cell-projected average; at or beyond the level the
        # contract is knocked out at valuation and has no surface
        assert surface.event_columns.get(0) == (75.0, 103.0)
        assert post == pytest.approx(reference, rel=1e-10, abs=0.0)
        near = _req(product, sse_sessions, ts=ts, spot=102.9, fixings=fixings, event_phase=phase)
        cell = solve_value_surfaces(prepare_surface(SnowballPDESolver(PDEParams()), near), (0.0,), (102.9,))
        routed = value_intraday(SnowballPDESolver(PDEParams()), near).contingent_pv
        print(f"COLUMN0 before at S=102.9: pre {cell.pre['alive'][0, 0, 0]!r} post {cell.post['alive'][0, 0, 0]!r} "
              f"contingent {routed!r}")
        assert float(cell.pre["alive"][0, 0, 0]) == pytest.approx(routed, rel=1e-10, abs=0.0)
        assert float(cell.post["alive"][0, 0, 0]) < routed
        knocked = prepare_surface(SnowballPDESolver(PDEParams()),
                                  _req(product, sse_sessions, ts=ts, spot=103.0, fixings=fixings, event_phase=phase))
        assert not knocked.covered and "knocked out at valuation" in knocked.reason
    else:
        assert 0 not in surface.event_columns and pre == post
        assert pre == pytest.approx(reference, rel=1e-10, abs=0.0)
