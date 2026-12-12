"""Intraday PDE route for the DCN (scenario-grid spec D16 / AC4, task T5).

A dated DCN on its own environment axis cannot be valued at an intraday instant: ``env_times`` normalises both ends to
calendar dates, so 10:00 and the 15:00 close of one day price the same and every later close sits on whole days. The
route hands the solver the intraday timeline's seconds-exact event times through the opt-in ``DCNEventTimes`` override
(default off: every existing DCN number is untouched), replays the DCN's own lifecycle tracker over the intraday
fixings, and prices the remaining contract on the intraday clock.
"""
import dataclasses
from copy import deepcopy
from datetime import date, datetime, timedelta
from math import sqrt

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.asset.equity.product.option.dcn_option import DCNDirection, DCNEventTimes, DCNOption
from quantark.asset.equity.product.option.dcn_schedule import build_dcn_schedule
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.priceenv.date_axis import env_times
from quantark.util.exceptions import ValidationError

from intraday.conftest import SHANGHAI


def _dcn(cal, *, valuation=datetime(2026, 9, 14), initial=datetime(2026, 6, 18), maturity=datetime(2026, 9, 18),
         tenor=3, settlement=datetime(2026, 9, 22), direction=DCNDirection.BUYER, knocked_in=False, **kw):
    schedule = build_dcn_schedule(initial_date=initial, maturity_date=maturity, tenor_months=tenor, lock_months=1,
                                  ko_lock_months=kw.pop("ko_lock_months", 1), coupon_settlement_offset=2,
                                  ko_settlement_offset=2, valuation_date=valuation, settlement_date=settlement,
                                  calendar=cal)
    terms = dict(notional=1_000_000.0, initial_price=100.0, direction=direction, coupon_barrier_ratio=0.80,
                 ko_barrier_ratio=1.03, ki_barrier_ratio=0.75, ki_put_strike_ratio=1.00, coupon_rate=0.12,
                 ko_coupon_rate=0.15, participation=1.0, coupon_counted_days=30, coupon_days_denom=360)
    terms.update(kw)
    return DCNOption(schedule=schedule, settlement_date=settlement, knocked_in_at_valuation=knocked_in, **terms)


def _dated_env(valuation, spot=100.0, sigma=0.20, r=0.03, q=0.01):
    return PricingEnvironment(rate_curve=FlatRateCurve(r), valuation_date=valuation, spot_quote=SpotQuote(spot),
                              vol_surface=FlatVolSurface(sigma), div_yield=FlatDividendYield(q))


def _env_axis_times(product, env):
    """The explicit times that restate ``product``'s own env axis (the default path) exactly."""
    s, pay = product.schedule, product.payment_dates()
    anchor = s.valuation_date
    return DCNEventTimes(
        ki_times=tuple(float(t) for t in env_times(env, s.daily_ki_dates, anchor=anchor)),
        coupon_payment_times=tuple(float(t) for t in env_times(env, pay.coupon_payment_dates, anchor=anchor)),
        ko_payment_times=tuple(float(t) for t in env_times(env, pay.ko_payment_dates, anchor=anchor)),
        loss_payment_time=float(env_times(env, [pay.loss_payment_date], anchor=anchor)[0]))


# 0 -- the opt-in explicit-times override ------------------------------------------------------------------------
def test_explicit_times_are_off_by_default_and_restating_the_env_axis_moves_nothing(sse_calendar):
    product = _dcn(sse_calendar)
    env = _dated_env(datetime(2026, 9, 14))
    assert product.event_times is None and "event_times" not in vars(product)     # no new instance state by default
    twin = product.with_event_times(_env_axis_times(product, env))
    assert product.event_times is None and twin.event_times is not None           # a copy; the source is untouched
    a, b = build_dcn_grid_context(product, env), build_dcn_grid_context(twin, env)
    for field in dataclasses.fields(a):
        assert np.array_equal(np.asarray(getattr(a, field.name)), np.asarray(getattr(b, field.name))), field.name
    assert twin.get_maturity(env) == product.get_maturity(env)
    engine = DCNPDEEngine(PDEParams())
    assert engine.price(twin, env) == engine.price(product, env)                  # bit for bit
    greeks_a, greeks_b = engine.calculate_greeks(product, env), engine.calculate_greeks(twin, env)
    assert greeks_a == greeks_b


def test_explicit_times_place_each_date_where_they_say(sse_calendar):
    product = _dcn(sse_calendar)
    env = _dated_env(datetime(2026, 9, 14))
    base = _env_axis_times(product, env)
    shift = 5.0 / 24.0 / 365.0                         # every event five hours later
    moved = DCNEventTimes(tuple(t + shift for t in base.ki_times), tuple(t + shift for t in base.coupon_payment_times),
                          tuple(t + shift for t in base.ko_payment_times), base.loss_payment_time + shift)
    ctx = build_dcn_grid_context(product.with_event_times(moved), env)
    assert not ctx.valuation_monitored and ctx.times[0] == 0.0                     # today's close is no longer at t = 0
    assert np.array_equal(ctx.times[1:], np.asarray(moved.ki_times))
    assert product.with_event_times(moved).get_maturity(env) == moved.ki_times[-1]


def test_explicit_times_must_match_the_schedule(sse_calendar):
    product = _dcn(sse_calendar)
    base = _env_axis_times(product, _dated_env(datetime(2026, 9, 14)))
    with pytest.raises(ValidationError, match="daily-KI"):
        product.with_event_times(dataclasses.replace(base, ki_times=base.ki_times[1:]))
    with pytest.raises(ValidationError, match="monthly"):
        product.with_event_times(dataclasses.replace(base, coupon_payment_times=base.coupon_payment_times[1:]))
    with pytest.raises(ValidationError, match="finite"):
        product.with_event_times(dataclasses.replace(base, loss_payment_time=float("nan")))
    with pytest.raises(ValidationError, match="before the valuation"):
        product.with_event_times(dataclasses.replace(base, ki_times=(-1e-3,) + base.ki_times[1:]))


# 1 -- the contract timeline --------------------------------------------------------------------------------------
from quantark.execution.errors import CapabilityError                                   # noqa: E402
from quantark.intraday import VarianceProfile, value_intraday                          # noqa: E402
from quantark.intraday.context import resolve_context                                  # noqa: E402
from quantark.intraday.events import EventKind, monitoring_of, resolve_timeline        # noqa: E402
from quantark.intraday.fixings import Fixing                                           # noqa: E402
from quantark.intraday.request import IntradayValuationRequest                         # noqa: E402

from intraday.conftest import flat_env                                                  # noqa: E402
from intraday.controls import tolerances as budgets                                     # noqa: E402

MONDAY_CLOSE = datetime(2026, 9, 14, 15, 0, tzinfo=SHANGHAI)
TUESDAY_10 = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)


def _close(d):
    return datetime(d.year, d.month, d.day, 15, 0, tzinfo=SHANGHAI)


def test_the_timeline_is_the_whole_contract_from_inception_at_the_closes(sse_calendar, sse_sessions):
    product = _dcn(sse_calendar)                         # booked as of 2026-09-14: its schedule holds one row
    assert len(product.schedule.monthly) == 1
    timeline = resolve_timeline(product, sse_sessions, flat_env(TUESDAY_10))
    full = dataclasses.replace(product.schedule.spec, valuation_date=product.schedule.spec.initial_date).build(sse_calendar)
    kis = [e for e in timeline.events if e.kind is EventKind.KI]
    assert [e.timestamp for e in kis] == [_close(d) for d in full.daily_ki_dates]
    assert all(e.barrier == product.ki_barrier and e.cash is None for e in kis)
    rows = [m.observation_date for m in full.monthly]
    assert rows == [datetime(2026, 7, 20), datetime(2026, 8, 18), datetime(2026, 9, 18)]
    coupons = [e for e in timeline.events if e.kind is EventKind.COUPON]
    kos = [e for e in timeline.events if e.kind is EventKind.KO]
    assert [e.timestamp for e in coupons] == [e.timestamp for e in kos] == [_close(d) for d in rows]
    assert [e.cash for e in coupons] == [1.0 * 0.12 * (30 / 360) * 1_000_000.0] * 3          # signed: a buyer
    assert [e.cash for e in kos] == [1.0 * 0.15 * (30 / 360) * 1_000_000.0] * 3
    assert [e.payment_timestamp for e in coupons] == [_close(datetime(2026, 7, 22)), _close(datetime(2026, 8, 20)),
                                                      _close(datetime(2026, 9, 22))]
    terminal = timeline.terminal()
    assert terminal.timestamp == _close(datetime(2026, 9, 18)) and terminal.payment_timestamp == _close(datetime(2026, 9, 22))
    assert monitoring_of(timeline) == "discrete"
    seller = resolve_timeline(_dcn(sse_calendar, direction=DCNDirection.SELLER), sse_sessions, flat_env(TUESDAY_10))
    assert [e.cash for e in seller.events if e.kind is EventKind.COUPON] == [-c.cash for c in coupons]


def test_a_dcn_date_without_a_session_on_the_session_calendar_is_a_capability_error(sse_calendar, sse_sessions):
    from quantark.intraday.session import TradingSessionCalendar
    from quantark.util.calendar import CalendarType, create_calendar
    # the session calendar of another exchange: 2026-09-14 (a DCN daily-KI date on SSE) is one of its holidays here
    other = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    other.holidays.add(datetime(2026, 9, 14))
    sessions = TradingSessionCalendar(name="OTHER", tz=SHANGHAI, calendar=other, sessions=sse_sessions.sessions)
    with pytest.raises(CapabilityError, match="2026-09-14"):
        resolve_timeline(_dcn(sse_calendar), sessions, flat_env(TUESDAY_10))


# 2 -- the route ---------------------------------------------------------------------------------------------------
from quantark.asset.equity.engine.mc.dcn_mc_engine import DCNMCEngine                       # noqa: E402
from quantark.asset.equity.engine.pde.dcn_vol_pde_solvers import LocalVolDCNPDEEngine        # noqa: E402
from quantark.asset.equity.lifecycle import (DCNLifecycleState, LifecycleCashflowLedger,   # noqa: E402
                                             LifecycleEventType, RealizedCashflow, ValuationPoint)
from quantark.execution import PricingSession                                               # noqa: E402
from quantark.intraday.timestamp import calendar_year_fraction                              # noqa: E402

SIX_MONTH = dict(initial=datetime(2026, 6, 15), maturity=datetime(2026, 12, 15), tenor=6,
                 settlement=datetime(2026, 12, 17))
ROW_CLOSE = datetime(2026, 9, 15, 15, 0, tzinfo=SHANGHAI)              # a monthly row of the six-month DCN


@pytest.fixture
def desk():
    return VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))


@pytest.fixture
def uniform(sse_sessions):
    return VarianceProfile.uniform(sse_sessions, 244, reference_date=date(2026, 9, 15))


def _coupon_flow(product, observed, paid):
    unit = product.participation * product.coupon_rate * product.accrual_per_period * product.notional
    return RealizedCashflow(cashflow_id=f"dcn:coupon:{observed:%Y-%m-%d}", event_type=LifecycleEventType.COUPON,
                            amount=product.direction_sign * unit, determination_date=observed, payment_date=paid)


def _checkpoint(through, flows, knocked_in=False, ki_date=None):
    """A daily run's state after ``through``'s close (a date-only valuation point)."""
    return DCNLifecycleState(valuation_point=ValuationPoint(date=through), ledger=LifecycleCashflowLedger(list(flows)),
                             knocked_in=knocked_in, ki_date=ki_date)


def _three_month_request(cal, sessions, profile, ts=TUESDAY_10, spot=100.0, **kw):
    product = kw.pop("product", None) or _dcn(cal)
    flows = [_coupon_flow(product, datetime(2026, 7, 20), datetime(2026, 7, 22)),
             _coupon_flow(product, datetime(2026, 8, 18), datetime(2026, 8, 20))]
    cp = kw.pop("lifecycle_state", None) or _checkpoint(datetime(2026, 9, 14), flows)
    return IntradayValuationRequest(product=product, pricing_env=flat_env(ts, spot=spot), session_calendar=sessions,
                                    variance_profile=profile, lifecycle_state=cp, **kw)


def _six_month_request(cal, sessions, profile, ts=ROW_CLOSE, spot=100.0, knocked_in=False, **kw):
    product = _dcn(cal, valuation=datetime(2026, 9, 14), **SIX_MONTH)
    flows = [_coupon_flow(product, datetime(2026, 7, 15), datetime(2026, 7, 17)),
             _coupon_flow(product, datetime(2026, 8, 17), datetime(2026, 8, 19))]
    cp = _checkpoint(datetime(2026, 9, 14), [] if knocked_in else flows, knocked_in=knocked_in,
                     ki_date=datetime(2026, 9, 1) if knocked_in else None)
    return IntradayValuationRequest(product=product, pricing_env=flat_env(ts, spot=spot), session_calendar=sessions,
                                    variance_profile=profile, lifecycle_state=cp, **kw)


def _terms_of(product, **changes):
    names = ("notional", "initial_price", "direction", "coupon_barrier_ratio", "ko_barrier_ratio", "ki_barrier_ratio",
             "ki_put_strike_ratio", "coupon_rate", "ko_coupon_rate", "participation", "coupon_counted_days",
             "coupon_days_denom", "schedule", "settlement_date", "knocked_in_at_valuation", "settlement_convention")
    return dict({n: getattr(product, n) for n in names}, **changes)


def test_prices_through_value_intraday_and_the_session(sse_calendar, sse_sessions, desk):
    engine = DCNPDEEngine(PDEParams())
    request = _three_month_request(sse_calendar, sse_sessions, desk)
    res = value_intraday(engine, request)
    assert res.method.startswith("pde_") and res.numerical["resolution"] in ("resolved", "under_resolved")
    assert res.contingent_pv > 0.0 and res.pending_receivable_pv == 0.0 and not res.provisional
    coupon = 0.12 * (30 / 360) * 1_000_000.0
    assert res.paid_cash == pytest.approx(2 * coupon, rel=1e-15)                    # both coupons paid before Tuesday
    assert res.price == res.contingent_pv
    with PricingSession() as session:
        again = value_intraday(engine, request, session=session)
    assert any(r.startswith("manifest:") for r in again.records)
    assert again.price == pytest.approx(res.price, abs=1e-12, rel=0.0)


def test_the_twin_carries_the_seconds_exact_intraday_times(sse_calendar, sse_sessions, desk):
    ctx = resolve_context(_three_month_request(sse_calendar, sse_sessions, desk))
    twin = ctx.numerical.product
    days = [datetime(2026, 9, d) for d in (15, 16, 17, 18)]
    assert type(twin) is DCNOption and list(twin.schedule.daily_ki_dates) == days
    assert [m.observation_date for m in twin.schedule.monthly] == [datetime(2026, 9, 18)]
    assert twin.event_times.ki_times == tuple(calendar_year_fraction(TUESDAY_10, _close(d)) for d in days)
    assert twin.event_times.coupon_payment_times == (calendar_year_fraction(TUESDAY_10, _close(datetime(2026, 9, 22))),)
    assert twin.event_times.loss_payment_time == calendar_year_fraction(TUESDAY_10, _close(datetime(2026, 9, 22)))
    grid = build_dcn_grid_context(twin, ctx.pricing_env)
    assert not grid.valuation_monitored and grid.times[1] == 5.0 / (24.0 * 365.0)      # 10:00 -> 15:00
    assert twin.get_maturity(ctx.pricing_env) == ctx.numerical.maturity_tau
    # the dated contract on the same environment puts today's close at t = 0 and every close on whole days
    dated = build_dcn_grid_context(_dcn(sse_calendar, valuation=datetime(2026, 9, 15)), ctx.pricing_env)
    assert dated.valuation_monitored and dated.times[1] == 1.0 / 365.0


def test_ac4_daily_agreement_at_a_close_under_the_uniform_profile(sse_calendar, sse_sessions, uniform):
    # Mon close -> Fri close under the uniform profile is a constant calendar variance rate (one trading day of 244
    # per calendar day of 365, no weekend inside), so the daily engine on a flat calendar vol of 0.2 sqrt(365/244)
    # prices the same problem: Monday's post-close view on the dated axis puts every remaining close and payment on
    # the same whole days the intraday clock measures in seconds. The reference runs on the route's solved params.
    from quantark.intraday.engines import route_for
    engine = DCNPDEEngine(PDEParams())
    request = _three_month_request(sse_calendar, sse_sessions, uniform, ts=MONDAY_CLOSE, event_phase="after")
    res = value_intraday(engine, request)
    ctx = resolve_context(request)
    outcome = route_for(ctx, engine).price(ctx, engine)
    solved = type(outcome.engine_used)(deepcopy(outcome.engine_used.params))
    booked = _dcn(sse_calendar)
    daily_product = DCNOption(**_terms_of(booked, schedule=booked.schedule.without_observed_through(
        datetime(2026, 9, 14))))
    sigma = 0.20 * sqrt(365.0 / 244.0)
    daily_env = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=datetime(2026, 9, 14),
                                   spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(sigma),
                                   div_yield=FlatDividendYield(0.01), bus_days_in_year=244)
    same_grid = float(solved.price(daily_product, daily_env))
    default_grid = float(DCNPDEEngine(PDEParams()).price(daily_product, daily_env))
    twin_unrefined = float(DCNPDEEngine(PDEParams()).price(ctx.numerical.product, ctx.pricing_env))
    budget = budgets.price_budget(booked.notional)
    print(f"AC4 dcn: intraday contingent {res.contingent_pv!r} daily same grid {same_grid!r} "
          f"(diff {res.contingent_pv - same_grid:.3e}) daily default grid {default_grid!r} "
          f"(diff {res.contingent_pv - default_grid:.3e}) unrefined twin {twin_unrefined!r} "
          f"(diff to default {twin_unrefined - default_grid:.3e}) budget {budget:.1e}; {res.records[:-1]}")
    assert res.contingent_pv == pytest.approx(same_grid, abs=budget, rel=0.0)
    assert twin_unrefined == pytest.approx(default_grid, abs=budget, rel=0.0)        # the twin IS the dated contract
    assert abs(res.contingent_pv - default_grid) < 1e-3 * res.contingent_pv         # grid error of the daily default


def test_before_and_after_a_coupon_observation_reconcile(sse_calendar, sse_sessions, desk):
    engine = DCNPDEEngine(PDEParams())
    before = value_intraday(engine, _six_month_request(sse_calendar, sse_sessions, desk, event_phase="before"))
    after = value_intraday(engine, _six_month_request(sse_calendar, sse_sessions, desk, event_phase="after",
                                                      fixings=(Fixing(ROW_CLOSE, 100.0),)))
    coupon = 0.12 * (30 / 360) * 1_000_000.0
    coupon_pv = coupon * float(np.exp(-0.03 * 2.0 / 365.0))                       # paid Thursday's close
    assert not after.provisional and after.lifecycle["knocked_in"] is False
    pending = [c for c in after.cashflows if c.kind == "pending_receivable"]
    assert len(pending) == 1 and pending[0].provenance == "confirmed" and pending[0].event_id.startswith("coupon[2]")
    assert after.pending_receivable_pv == pytest.approx(coupon_pv, rel=1e-12)
    assert before.pending_receivable_pv == 0.0 and before.paid_cash == after.paid_cash
    print(f"before {before.contingent_pv!r} after {after.contingent_pv!r} + pending {after.pending_receivable_pv!r}")
    assert before.contingent_pv - after.contingent_pv == pytest.approx(coupon_pv, rel=1e-9)
    assert before.price == pytest.approx(after.price, rel=1e-12)


def test_a_knock_in_fixing_is_carried_and_matches_the_decision_at_spot(sse_calendar, sse_sessions, desk):
    engine = DCNPDEEngine(PDEParams())
    after_request = _six_month_request(sse_calendar, sse_sessions, desk, spot=70.0, event_phase="after",
                                       fixings=(Fixing(ROW_CLOSE, 70.0),))
    after = value_intraday(engine, after_request)
    before = value_intraday(engine, _six_month_request(sse_calendar, sse_sessions, desk, spot=70.0,
                                                       event_phase="before"))
    alive = value_intraday(engine, _six_month_request(sse_calendar, sse_sessions, desk, spot=76.0, event_phase="after",
                                                      fixings=(Fixing(ROW_CLOSE, 76.0),)))
    assert after.lifecycle["knocked_in"] is True and after.pending_receivable_pv == 0.0   # no coupon once knocked in
    assert resolve_context(after_request).numerical.product.knocked_in_at_valuation
    assert before.price == pytest.approx(after.price, rel=1e-12)
    assert after.price < alive.price


def test_a_knocked_in_checkpoint_is_carried_to_the_twin(sse_calendar, sse_sessions, desk):
    request = _six_month_request(sse_calendar, sse_sessions, desk, ts=TUESDAY_10, knocked_in=True)
    ctx = resolve_context(request)
    assert ctx.numerical.knocked_in and ctx.numerical.product.knocked_in_at_valuation
    flagged = value_intraday(DCNPDEEngine(PDEParams()), request)
    alive = value_intraday(DCNPDEEngine(PDEParams()), _six_month_request(sse_calendar, sse_sessions, desk,
                                                                         ts=TUESDAY_10))
    assert flagged.lifecycle["knocked_in"] is True and flagged.contingent_pv < alive.contingent_pv


def test_a_knock_out_fixing_terminates_into_the_ledger(sse_calendar, sse_sessions, desk):
    res = value_intraday(DCNPDEEngine(PDEParams()), _six_month_request(sse_calendar, sse_sessions, desk, spot=104.0,
                                                                       event_phase="after",
                                                                       fixings=(Fixing(ROW_CLOSE, 104.0),)))
    ko = 0.15 * (30 / 360) * 1_000_000.0
    assert res.lifecycle["knocked_out"] is True and res.contingent_pv == 0.0
    assert res.price == pytest.approx(ko * float(np.exp(-0.03 * 2.0 / 365.0)), rel=1e-12)


def test_a_missing_fixing_is_assumed_at_the_spot_and_flagged(sse_calendar, sse_sessions, desk):
    later = ROW_CLOSE + timedelta(seconds=30)
    res = value_intraday(DCNPDEEngine(PDEParams()), _six_month_request(sse_calendar, sse_sessions, desk, ts=later,
                                                                       event_phase="after"))
    assert res.provisional and [a.assumed_value for a in res.assumptions] == [100.0]
    pending = [c for c in res.cashflows if c.kind == "pending_receivable"]
    assert len(pending) == 1 and pending[0].provenance == "provisional"


def test_a_seller_is_the_buyer_negated(sse_calendar, sse_sessions, desk):
    engine = DCNPDEEngine(PDEParams())
    buyer = value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk))
    seller_product = _dcn(sse_calendar, direction=DCNDirection.SELLER)
    flows = [_coupon_flow(seller_product, datetime(2026, 7, 20), datetime(2026, 7, 22)),
             _coupon_flow(seller_product, datetime(2026, 8, 18), datetime(2026, 8, 20))]
    seller = value_intraday(engine, _three_month_request(
        sse_calendar, sse_sessions, desk, product=seller_product,
        lifecycle_state=_checkpoint(datetime(2026, 9, 14), flows)))
    assert seller.price == -buyer.price and seller.paid_cash == -buyer.paid_cash


@pytest.mark.parametrize("engine", [DCNMCEngine(), LocalVolDCNPDEEngine()], ids=["mc", "local_vol_pde"])
def test_an_engine_outside_the_matrix_is_a_capability_error_naming_the_pde_route(sse_calendar, sse_sessions, desk,
                                                                                    engine):
    with pytest.raises(CapabilityError, match=r"Intraday alternatives: \['DCNPDEEngine'\]"):
        value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk))


def test_point_greeks_are_ok_and_desk_bump_greeks_work(sse_calendar, sse_sessions, desk):
    engine = DCNPDEEngine(PDEParams())
    point = value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk, greeks=("delta", "gamma"),
                                                        greek_convention="point"))
    for name in ("delta", "gamma"):
        g = point.greek(name)
        assert g.status == "ok" and g.value is not None, (name, g)
    desk_greeks = value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk,
                                                              greeks=("delta", "gamma", "vega", "theta"),
                                                              greek_convention="desk_bump"))
    for name in ("delta", "gamma", "vega", "theta"):
        g = desk_greeks.greek(name)
        assert g.status == "ok" and g.value is not None, (name, g)
    assert desk_greeks.greek("delta").value == pytest.approx(point.greek("delta").value, rel=5e-2)


def test_nodal_event_masks_are_reported_under_resolved(sse_calendar, sse_sessions, desk):
    # the default cell-average projection puts each barrier's exact level into its dual cell; the legacy nodal masks
    # place it at the first node beyond it (first order in dx), which the verdict must say
    projected = value_intraday(DCNPDEEngine(PDEParams()), _three_month_request(sse_calendar, sse_sessions, desk))
    nodal = value_intraday(DCNPDEEngine(PDEParams(event_projection="nodal")),
                           _three_month_request(sse_calendar, sse_sessions, desk))
    assert projected.numerical["resolution"] == "resolved"
    assert nodal.numerical["resolution"] == "under_resolved" and "node" in nodal.numerical["resolution_reason"]


def test_the_final_row_settles_the_loss_leg_before_and_after_its_fixing(sse_calendar, sse_sessions, desk):
    # knocked in on 2026-09-01 (the checkpoint after Thursday's close carries it); Friday 15:00 is the final row
    final = datetime(2026, 9, 18, 15, 0, tzinfo=SHANGHAI)
    product = _dcn(sse_calendar)
    flows = [_coupon_flow(product, datetime(2026, 7, 20), datetime(2026, 7, 22)),
             _coupon_flow(product, datetime(2026, 8, 18), datetime(2026, 8, 20))]
    cp = _checkpoint(datetime(2026, 9, 17), flows, knocked_in=True, ki_date=datetime(2026, 9, 1))
    engine = DCNPDEEngine(PDEParams())
    before = value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk, ts=final, spot=90.0,
                                                         lifecycle_state=cp, event_phase="before"))
    after = value_intraday(engine, _three_month_request(sse_calendar, sse_sessions, desk, ts=final, spot=90.0,
                                                        lifecycle_state=cp, event_phase="after",
                                                        fixings=(Fixing(final, 90.0),)))
    loss_pv = -(1_000_000.0 / 100.0) * (100.0 - 90.0) * float(np.exp(-0.03 * 4.0 / 365.0))   # paid Tuesday's close
    assert before.numerical["resolution"] == "not_solved" and before.contingent_pv == pytest.approx(loss_pv, rel=1e-12)
    assert after.lifecycle["matured"] is True and after.contingent_pv == 0.0
    assert after.pending_receivable_pv == pytest.approx(loss_pv, rel=1e-12)
    loss = [c for c in after.cashflows if c.kind == "pending_receivable"]
    assert len(loss) == 1 and loss[0].event_id.startswith("terminal[0]") and loss[0].provenance == "confirmed"
    assert before.price == pytest.approx(after.price, rel=1e-12)


# --- the domain behind the edge rows (2026-12-12) -------------------------------------------------------------------

@pytest.mark.parametrize("valuation", [datetime(2026, 9, 11), datetime(2026, 9, 15), datetime(2026, 9, 1)])
def test_a_short_dcn_domain_reaches_past_its_knock_in_barrier(valuation, sse_calendar):
    # DCNEvents.rows writes the lower edge as a certain knock-in at the next date (the loss put), so the edge must
    # sit below the knock-in barrier. Five trading days out the +/-10% floor put it at 90.65 over a 75 barrier:
    # delta 215.60 against the exact recursion's 203.56 (+5.9%), PV -0.089 bp; a wide domain read -0.12%
    from pde_routes.dcn_reference import dcn_exact
    from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, request_geometry

    product, env = _dcn(sse_calendar, valuation=valuation), _dated_env(valuation)
    engine = DCNPDEEngine(PDEParams())
    layout = engine.grid_binder.bind(*request_geometry(engine, product, env, OutputRequest(Operation.PRICE)))
    assert layout.spatial.bounds[0] < product.ki_barrier < product.ko_barrier < layout.spatial.bounds[1]
    exact = dcn_exact(product, env, spots=[float(env.spot)])
    pv, delta = engine.price(product, env), engine.calculate_greeks(product, env)["delta"]
    assert abs(pv - exact["pv"][0]) / product.notional * 1e4 <= 0.01
    assert abs(delta / exact["delta"][0] - 1.0) <= 0.01
