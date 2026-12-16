"""A note whose last knock-out date is behind can still knock in: every engine reports how it ends, and legs follow."""
import math
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from quantark.cashleg import (AccrualLeg, BaseAmount, BaseAmountMode, EventType, FixedPayoffLeg, FoldMode,
                              LegDirection, LegSchedule, PaymentTrigger, SurvivalBasis)
from quantark.param import SpotQuote
from quantark.portfolio import EquityPosition
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request

TODAY = datetime(2027, 6, 16)                    # both knock-out dates kept are behind
PRODUCTS = ["snowball_option", "phoenix_option", "knock_in_termination_snowball_option"]
CASES = [(p, e) for p in PRODUCTS for e in PRODUCT_SPECS[p].engines]
STREAMS = frozenset({EventType.KO, EventType.KI, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})
PATHS = 100_000


def _case(product_type, engine, *, spot=0.9):
    extra = {"engine_params": f"num_paths={PATHS}; seed=7"} if "mc" in engine else {}
    sheet = row_to_request(product_type, dict(PRODUCT_SPECS[product_type].example, rate=0.02, engine=engine, **extra),
                           today=datetime(2026, 12, 16).date()).request.termsheet_input
    product = build_product_from_termsheet(sheet)
    schedule = product.barrier_config.ko_observation_schedule
    schedule.records = schedule.records[:2]
    env = build_pricing_env_from_market_kwargs(sheet.market_kwargs)
    env = replace(env, valuation_date=TODAY, spot_quote=SpotQuote(spot=spot * env.spot))
    return product, env, build_engine_from_termsheet(sheet)


def _first_knock_in(product, env, n=1_000_000):
    """``(times, probability)`` of the first knock-in per record, on paths of its own."""
    records = product.resolve_ki_observations(env)
    times = np.array([r.observation_time for r in records])
    barriers = np.array([r.barrier for r in records])
    t = times[-1]
    r, q, vol = env.get_rate(t), env.get_div_yield(t), env.get_vol(env.spot, t)
    rng = np.random.default_rng(11)
    x, alive, out = np.zeros(n), np.ones(n, dtype=bool), []
    for dt, b in zip(np.diff(np.r_[0.0, times]), barriers):
        x += (r - q - 0.5 * vol * vol) * dt + vol * math.sqrt(dt) * rng.standard_normal(n)
        hit = alive & (env.spot * np.exp(x) <= b)
        out.append(hit.mean())
        alive &= ~hit
    return times, np.array(out)


@pytest.fixture(scope="module")
def reference():
    product, env, _ = _case(PRODUCTS[0], "snowball_quad_engine")
    return _first_knock_in(product, env)


@pytest.mark.parametrize("product_type,engine", CASES)
def test_the_knock_ins_ahead_are_reported(product_type, engine, reference):
    product, env, eng = _case(product_type, engine)
    result = eng.price_with_events(product, env, streams=STREAMS)
    p = result.event_distribution.probabilities
    assert result.npv == eng.price(product, env)
    times, expected = reference
    total = float(np.sum(p[EventType.MATURITY_WITH_KI]))
    noise = 4.0 * math.sqrt(0.25 / PATHS) if "mc" in engine else 2e-3
    assert total == pytest.approx(expected.sum(), abs=noise)
    assert p[EventType.MATURITY_NO_KO] == pytest.approx(1.0 - total, abs=1e-12)
    assert float(np.sum(p[EventType.KO])) == 0.0
    if product_type == "knock_in_termination_snowball_option":
        np.testing.assert_allclose(
            result.event_distribution.stream_times[EventType.MATURITY_WITH_KI], times, atol=1e-12)
        np.testing.assert_allclose(p[EventType.MATURITY_WITH_KI], expected, atol=noise)


@pytest.mark.parametrize("basis", list(SurvivalBasis))
@pytest.mark.parametrize("product_type,engine", CASES)
def test_interest_is_the_sum_over_the_ways_the_note_ends(product_type, engine, basis):
    product, env, eng = _case(product_type, engine)
    days = (TODAY - product.initial_date).days
    edges = np.arange(days, 366, 7) - days                                  # a period starts today
    t = (edges + days) / 365.0
    leg = AccrualLeg(LegDirection.BUYER_RECEIVES, name="funding", rate=0.03, survival_basis=basis,
                     base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE), schedule=LegSchedule(t[:-1], t[1:], t[1:]))
    dist = eng.price_with_events(product, env, streams=STREAMS).event_distribution
    end = product.get_maturity(env)
    knocked_in = np.atleast_1d(dist.probabilities[EventType.MATURITY_WITH_KI])
    at = dist.stream_times[EventType.MATURITY_WITH_KI] if dist.per_record_ki_settlement else np.array([end])
    refs = (edges[:-1] if basis is SurvivalBasis.ENTER_PERIOD else edges[1:]) / 365.0
    by_hand = 0.0
    for ref, start, stop in zip(refs, edges, edges[1:]):
        alive = dist.probabilities[EventType.MATURITY_NO_KO] + sum(
            p for when, p in zip(at, knocked_in)
            if (when > ref + 1e-9 if dist.per_record_ki_settlement else when >= ref - 1e-9))
        by_hand += 1e6 * 0.03 * (stop - start) / 365.0 * alive * math.exp(-0.02 * stop / 365.0)
    position = EquityPosition(product=product, quantity=1.0, entry_price=0.0, underlying="U", engine=eng,
                              entry_timestamp=TODAY, cash_legs=[leg])
    assert position.get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv == pytest.approx(by_hand, rel=1e-9)


@pytest.mark.parametrize("product_type,engine", [c for c in CASES if c[0] != PRODUCTS[2]])
def test_an_amount_paid_at_maturity_if_knocked_in_has_its_chance(product_type, engine, reference):
    product, env, eng = _case(product_type, engine)
    leg = FixedPayoffLeg(LegDirection.BUYER_PAYS, name="fee", amount=1e4, trigger=PaymentTrigger.AT_MATURITY_WITH_KI)
    position = EquityPosition(product=product, quantity=1.0, entry_price=0.0, underlying="U", engine=eng,
                              entry_timestamp=TODAY, cash_legs=[leg])
    pv = position.get_trade_value_breakdown(env).leg_pvs[leg.leg_id].pv
    df = math.exp(-0.02 * product.get_maturity(env))
    assert pv == pytest.approx(-1e4 * df * reference[1].sum(), abs=1e4 * 8e-3)


@pytest.mark.parametrize("product_type,engine", [c for c in CASES if c[0] != PRODUCTS[2]])
def test_folded_legs_have_the_same_value(product_type, engine):
    product, env, eng = _case(product_type, engine)
    t = np.arange(0, 366, 7) / 365.0
    legs = [AccrualLeg(LegDirection.BUYER_RECEIVES, name="funding", rate=0.03, schedule=LegSchedule(t[:-1], t[1:], t[1:]),
                       base=BaseAmount(1e6, BaseAmountMode.ABSOLUTE)),
            FixedPayoffLeg(LegDirection.BUYER_PAYS, name="fee", amount=1e4, trigger=PaymentTrigger.AT_MATURITY_WITH_KI)]
    plain, folded = (EquityPosition(product=product, quantity=1.0, entry_price=0.0, underlying="U", engine=eng,
                                    entry_timestamp=TODAY, cash_legs=legs, cash_leg_folding=mode).get_trade_value(env)
                     for mode in (None, FoldMode.TOTAL))
    assert folded == pytest.approx(plain, rel=1e-6)
