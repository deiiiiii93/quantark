"""PnL explain of a DCN: two snapshots, and every day of a backtest and a replay (``dcn_run_fixtures``).

The run: a coupon on 2023-04-03 paid on 04-06, a daily knock-in on 04-11, a knock-out on 05-04 paid on 05-08. The rows
must add up to the change of the run's own book every day, the lifecycle row must appear on exactly the event days, and
the time row must be the note rolled by the calendar, not the unmoved contract.
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.engine.quad.v2.dcn import DCNQuadEngineV2
from quantark.asset.equity.lifecycle.dcn import DCNLifecycleTracker
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.dcn_option import DCNDirection
from quantark.backtest.replay import AutocallableEngineConfig
from quantark.pnlexplain import ExplainMethod, LifecycleTransition, PnLExplainConfig, ValuationSnapshot, explain
from quantark.pnlexplain.base import Factor
from quantark.pnlexplain.equity.fingerprints import check_contract_roll
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import ValidationError

from dcn_fixtures import DCN_A
from dcn_run_fixtures import (
    COUPON_PAY, COUPON_ROW, KI_DAY, KO_ROW, backtest_run, booked_dcn, flat_env_on,
    nyse_like_days, replay_run, sse_days)

BOTH = PnLExplainConfig(methods=(ExplainMethod.WATERFALL, ExplainMethod.TAYLOR))
DAYS = sse_days(datetime(2023, 3, 30), datetime(2023, 5, 9))
#: another market's calendar: the coupon row, and the knock-in's first day, are seen a day late
GAP_DAYS = [d for d in DAYS if d not in (COUPON_ROW, KI_DAY)]


def _pde():
    return DCNPDEEngine(PDEParams(accuracy="fast"))


def _run(consumer, days, config=BOTH, **kw):
    if consumer == "backtest":
        return backtest_run(_pde(), days=days, pnl_explain=config, **kw)
    engine = AutocallableEngineConfig(pricing_engine_type=EngineType.PDE, pde_params=PDEParams(accuracy="fast"))
    return replay_run(engine, days=days, pnl_explain=config, **kw)


def _tracker(product, days):
    """The tracker after observing ``days``."""
    tracker = DCNLifecycleTracker(product=product, quantity=1.0, start_date=pd.Timestamp(days[0]))
    for d in days:
        env = flat_env_on(d)
        tracker.observe(d, product, env, float(env.spot))
    return tracker


def _pair(d0, d1, engine=None, product=None, history=None):
    """Snapshots at the closes of ``d0`` and ``d1`` and the transition between them, as the recorders take them."""
    from copy import deepcopy

    product = product or booked_dcn()
    engine = engine or _pde()
    tracker = _tracker(product, history or [d for d in DAYS if d <= d0])
    e0, e1 = flat_env_on(d0), flat_env_on(d1)
    before = deepcopy(tracker.lifecycle)
    s0 = ValuationSnapshot(tracker.product_for_pricing(d0, e0), engine, e0, date=d0, lifecycle_state=before)
    alive = tracker.contract_before_events(d1, e1)
    events = tracker.observe(d1, product, e1, float(e1.spot))
    after = deepcopy(tracker.lifecycle)
    s1 = ValuationSnapshot(tracker.product_for_pricing(d1, e1), engine, e1, date=d1, lifecycle_state=after)
    return s0, s1, LifecycleTransition(alive, engine, before, after, tuple(events))


def _next(d):
    return DAYS[DAYS.index(d) + 1]


def _previous(d):
    return DAYS[DAYS.index(d) - 1]


def _row(result, factor, method=None):
    rows = [r for r in result.rows if r.factor is factor and r.kind.value == "component"
            and (method is None or r.method is method)]
    assert len(rows) == 1
    return rows[0]


# --- two snapshots ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine", [_pde, DCNQuadEngineV2])
def test_a_quiet_day_is_the_rolled_note(engine):
    d0, d1 = datetime(2023, 3, 30), datetime(2023, 3, 31)
    s0, s1, transition = _pair(d0, d1, engine())
    result = explain(s0, s1, transition=transition, config=BOTH)
    rolled = dataclasses.replace(s0.product.schedule.spec, valuation_date=d1).build(s0.product.schedule.calendar)
    note = _rebuilt(s0.product, rolled)
    # nothing moved but the date, so the day is the time row: the note rebuilt on the next day, priced directly
    direct = engine().price(note, flat_env_on(d1)) - engine().price(s0.product, flat_env_on(d0))
    assert abs(direct) > 1.0
    assert result.total_pnl == pytest.approx(direct, rel=2e-3)
    assert _row(result, Factor.TIME, ExplainMethod.WATERFALL).pnl == pytest.approx(result.total_pnl, rel=1e-9)
    assert _row(result, Factor.LIFECYCLE_EVENT).pnl == 0.0
    theta = [r for r in result.rows if r.term == "theta_contract"]
    assert theta[0].pnl == pytest.approx(result.metadata["time_pure"], rel=1e-9)      # the Greeks' own theta agrees


def _rebuilt(product, schedule):
    from copy import deepcopy

    note = deepcopy(product)
    note.schedule = schedule
    return note


@pytest.mark.parametrize("day, event", [(COUPON_ROW, "COUPON"), (KI_DAY, "KI"), (KO_ROW, "KO")])
def test_an_event_day_reconciles_and_names_its_event(day, event):
    s0, s1, transition = _pair(_previous(day), day)
    result = explain(s0, s1, transition=transition, config=BOTH)
    for method in (ExplainMethod.WATERFALL, ExplainMethod.TAYLOR):
        assert abs(result.reconcile(method)) < 1e-6
    row = _row(result, Factor.LIFECYCLE_EVENT)
    assert [e["event_type"] for e in row.metadata["events"]] == [event]
    # the alive contract is decided by the engine at the same close, so the event itself carries no jump
    assert abs(row.pnl) < 1e-3 * abs(result.pv_t1.total)


def test_the_vol_move_is_read_at_the_notes_own_tenor():
    s0, s1, transition = _pair(datetime(2023, 3, 30), datetime(2023, 3, 31))
    from quantark.param import FlatVolSurface

    shifted = flat_env_on(s1.date)
    shifted.vol_surface = FlatVolSurface(volatility=float(s0.pricing_env.get_vol(6000.0, 1.0)) + 0.01)
    s1 = dataclasses.replace(s1, pricing_env=shifted)
    result = explain(s0, s1, transition=transition, config=BOTH)
    assert result.moves.d_vol == pytest.approx(0.01)
    final = s0.product.schedule.monthly[-1].observation_date
    assert result.metadata["coordinate"][1] == pytest.approx((final - s1.date).days / 365.0)
    vega = _row(result, Factor.VOL, ExplainMethod.WATERFALL).pnl
    assert [r for r in result.rows if r.term == "vega"][0].pnl == pytest.approx(vega, rel=0.1)


def test_a_missed_row_needs_no_event():
    """A coupon row below the coupon barrier changes only the tracker's bookkeeping."""
    product = booked_dcn(coupon_barrier_ratio=0.95)
    s0, s1, transition = _pair(_previous(COUPON_ROW), COUPON_ROW, product=product)
    assert transition.events == () and not transition.changed
    assert abs(explain(s0, s1, transition=transition).reconcile(ExplainMethod.WATERFALL)) < 1e-6


# --- the roll check -----------------------------------------------------------------------------------------------

def test_a_changed_contract_is_not_a_time_step():
    s0, _, transition = _pair(datetime(2023, 3, 30), datetime(2023, 3, 31))
    alive, env = transition.product_alive_t1, flat_env_on(datetime(2023, 3, 31))
    check_contract_roll(s0.product, alive, 1, pricing_env_t1=env)
    from copy import deepcopy

    changes = {"coupon_rate": 0.5, "direction": DCNDirection.SELLER, "ko_barrier_ratio": 1.2,
               "knocked_in_at_valuation": True}
    for name, value in changes.items():
        other = deepcopy(alive)
        setattr(other, name, value)
        with pytest.raises(ValidationError, match="contract replacement"):
            check_contract_roll(s0.product, other, 1, pricing_env_t1=env)
    dropped = _rebuilt(alive, dataclasses.replace(alive.schedule, monthly=alive.schedule.monthly[1:]))
    with pytest.raises(ValidationError, match="contract replacement"):
        check_contract_roll(s0.product, dropped, 1, pricing_env_t1=env)


def test_an_unrolled_note_is_refused():
    """The unmoved contract prices the same tomorrow: accepting it would report a zero time row."""
    s0, _, _ = _pair(datetime(2023, 3, 30), datetime(2023, 3, 31))
    with pytest.raises(ValidationError, match="valued on"):
        check_contract_roll(s0.product, s0.product, 1, pricing_env_t1=flat_env_on(datetime(2023, 3, 31)))


# --- runs -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("consumer", ["backtest", "replay"])
@pytest.mark.parametrize("days, quantity", [(DAYS, 1.0), (GAP_DAYS, -3.0)], ids=["sse", "gap-short"])
def test_every_day_of_a_run_adds_up_to_its_book(consumer, days, quantity):
    results = _run(consumer, days, quantity=quantity)
    recon = results.explain_reconciliation_df
    recon = recon() if callable(recon) else recon
    assert recon["ok"].all()
    book = recon[recon["level"] == "portfolio"]
    assert len(book) == 2 * (len(days) - 1)
    assert np.abs(book["gap_states"]).max() < 1e-3 * abs(quantity) * 1e6 / 100
    rows = results.explain_df
    rows = rows() if callable(rows) else rows
    events = rows[(rows["factor"] == "lifecycle_event") & (rows["level"] != "portfolio")]
    fired = {pd.Timestamp(d).to_pydatetime() for d, pnl in zip(events["date"], events["pnl"]) if abs(pnl) > 1e-6}
    late = {COUPON_ROW: _next(COUPON_ROW), KI_DAY: _next(KI_DAY)} if days is GAP_DAYS else {}
    expected = {late.get(d, d) for d in (COUPON_ROW, KI_DAY, KO_ROW)}
    if days is GAP_DAYS:
        # the unvisited coupon row was dropped from the alive contract: its cash (paid 04-06) is the event's
        cash = events[pd.to_datetime(events["date"]) == late[COUPON_ROW]]["pnl"].sum()
        assert cash == pytest.approx(quantity * 1e4, rel=1e-3)
    assert fired <= expected | {d for d in days if d > KO_ROW}


@pytest.mark.parametrize("consumer", ["backtest", "replay"])
def test_the_explain_changes_no_run_number(consumer):
    window = [d for d in DAYS if d <= COUPON_PAY]
    with_explain, plain = _run(consumer, window), _run(consumer, window, config=None)

    def states(results):
        frame = results.states_df
        return frame() if callable(frame) else frame

    pd.testing.assert_frame_equal(states(with_explain).drop(columns=["elapsed_time"], errors="ignore"),
                                  states(plain).drop(columns=["elapsed_time"], errors="ignore"))


def test_a_note_ending_with_the_loss_leg_reconciles():
    """Knocked in, below the strike at the final observation: the loss leg is the last event, paid after it."""
    final, start = DCN_A["maturity_date"], DCN_A["maturity_date"] - timedelta(days=10)
    from dcn_fixtures import make_dcn

    product = make_dcn(DCN_A, valuation_date=start, knocked_in_at_valuation=True)
    days = [d for d in sse_days(start, final + timedelta(days=7))]
    results = backtest_run(_pde(), product=product, days=days, pnl_explain=BOTH)
    recon = results.explain_reconciliation_df
    recon = recon() if callable(recon) else recon
    assert recon["ok"].all()
