"""``DCNQuadEngineV2``: the DCN on the QUAD V2 core.

The price reference is the independent exact recursion of the contract (``pde_routes/dcn_reference.py``: no engine
code). Valuation-day rules, statistics, folded cash and lifecycle states are the DCN PDE engine's, so those checks
compare the two engines, or the engine with cash it can be handed twice.
"""
from dataclasses import replace

import numpy as np
import pytest

from dcn_fixtures import DCN_A, DCN_B, make_dcn
from pde_routes.cases import D_RATES, D_YIELDS, kinked
from pde_routes.dcn_reference import dcn_exact, dcn_exact_term
from pde_statistics.test_dcn_pde_event_statistics import DAY, FINAL, LOCK, OBS, SAT, SSE, env_on
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.engine.quad import DCNQuadEngineV2
from quantark.asset.equity.engine.quad.engine_switch import create_quad_v2_engine, quad_v2_refusal_hint
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option.dcn_option import DCNDirection
from quantark.backtest.replay.config import AutocallableEngineConfig
from quantark.backtest.replay.engine_factory import create_autocallable_engine
from quantark.execution import PricingSession
from quantark.execution.contracts import OutputKind, PricingOperation, PricingRequest
from quantark.execution.errors import CapabilityError
from quantark.util.calendar import DayCountConvention
from quantark.util.enum.engine_enums import EngineType
from quantark.util.exceptions import ValidationError
from test_asset.equity.engine_pde.test_dcn_lifecycle_state import CASH, ROW, ROW_PAY, STRADDLE, flow, state_on
from test_cashleg.test_fold_dcn import _overlay

START = DCN_A["valuation_date"]
SPOTS = [4620.0, 5400.0, 6000.0, 6300.0]
BP = 1e4 / DCN_A["notional"]
WIDTH = 0.02          # the reference's panel width: no farther from the engine than its default, at a sixth of the cost


def env_for(day, spot=6000.0, trading=False):
    kw = dict(day_count=DayCountConvention.BUSINESS_DAYS, calendar=SSE) if trading else {}
    return env_on(day, spot=spot, **kw)


def at(env, spot):
    return replace(env, spot_quote=replace(env.spot_quote, spot=float(spot)))


CASES = {
    "at_issue": (DCN_A, START, False, {}),
    "trading_clock": (DCN_A, START, True, {}),
    "knock_out_lock": (DCN_B, LOCK, False, {}),
    "seller": (DCN_A, DAY, False, dict(direction=DCNDirection.SELLER)),
    "carried_knock_in": (DCN_A, DAY, False, dict(knocked_in_at_valuation=True)),
    "closed_day": (DCN_A, SAT, False, {}),
    "participation": (DCN_A, DAY, False, dict(participation=0.6)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_price_and_point_greeks_equal_the_exact_recursion(name):
    contract, day, trading, terms = CASES[name]
    product, env = make_dcn(contract, valuation_date=day, **terms), env_for(day, trading=trading)
    exact, engine = dcn_exact(product, env, spots=SPOTS, width=WIDTH), DCNQuadEngineV2()
    for i, spot in enumerate(SPOTS):
        got = engine.calculate_point_greeks(product, at(env, spot))
        assert abs(got["price"] - exact["pv"][i]) * BP <= 1e-6                  # measured 3e-9 bp
        move = 0.01 * spot                                                      # Greeks per 1 % move
        assert abs(got["delta"] - exact["delta"][i]) * move * BP <= 1e-7        # measured 3e-10
        assert abs(got["gamma"] - exact["gamma"][i]) * move ** 2 * BP <= 1e-7


def test_term_structure_curves():
    product, env = make_dcn(DCN_A), kinked(6000.0, vol=0.184, rates=D_RATES, yields=D_YIELDS, valuation_date=START)
    exact = dcn_exact_term(product, env, width=WIDTH)["pv"][0]
    assert abs(DCNQuadEngineV2().price(product, env) - exact) * BP <= 1e-6


def test_spot_curve_and_desk_greeks_read_the_same_price():
    product, env, engine = make_dcn(DCN_A, valuation_date=DAY), env_for(DAY), DCNQuadEngineV2()
    for row in engine.calculate_spot_greeks_curve(product, env, SPOTS):
        assert row["price"] == pytest.approx(engine.price(product, at(env, row["spot"])), rel=1e-9)
    desk, point = engine.calculate_greeks(product, env), engine.calculate_point_greeks(product, env)
    assert desk["price"] == pytest.approx(engine.price(product, env), rel=1e-12)
    assert desk["delta"] == pytest.approx(point["delta"], rel=1e-2)


# --- the valuation day ----------------------------------------------------------------------------------------------

DECIDED = {
    "coupon_today": (OBS, 5500.0, {}), "knock_out_today": (OBS, 6300.0, {}), "knock_in_today": (OBS, 4400.0, {}),
    "final_loss": (FINAL, 4400.0, {}), "final_coupon": (FINAL, 5500.0, {}),
    "final_carried": (FINAL, 5500.0, dict(knocked_in_at_valuation=True)),
}


@pytest.mark.parametrize("name", list(DECIDED))
def test_the_row_observed_today_is_decided_as_the_pde_decides_it(name):
    day, spot, terms = DECIDED[name]
    product, env = make_dcn(DCN_A, valuation_date=day, **terms), env_for(day, spot)
    quad, pde = (e.calculate_greeks(product, env) for e in (DCNQuadEngineV2(), DCNPDEEngine()))
    assert abs(quad["price"] - pde["price"]) * BP <= 0.05
    assert abs(quad["delta"] - pde["delta"]) * spot * BP <= 10.0                # per unit move; measured 4.9
    parts = DCNQuadEngineV2().price_components(product, env)
    assert abs(parts["reconciliation_error"]) * BP <= 1e-9


def test_spot_curve_across_todays_barriers():
    """Each level decides today's row itself: 4400 knocks in, 5500 earns the coupon, 6300 knocks out."""
    product, env, engine = make_dcn(DCN_A, valuation_date=OBS), env_for(OBS), DCNQuadEngineV2()
    levels = [4400.0, 5500.0, 6300.0]
    prices = [row["price"] for row in engine.calculate_spot_greeks_curve(product, env, levels)]
    assert prices == pytest.approx([engine.price(product, at(env, s)) for s in levels], rel=1e-12)
    stats = engine.calculate_event_stats_at_spots(product, env, levels)
    assert [s.knock_in.probability == 1.0 for s in stats] == [True, False, False]
    assert stats[1].coupons.probability[0] == 1.0 and stats[2].observations.probability[0] == 1.0


def test_event_phase_after_is_the_post_close_schedule():
    product, env, engine = make_dcn(DCN_A, valuation_date=OBS), env_for(OBS, 5500.0), DCNQuadEngineV2()
    post = make_dcn(DCN_A, valuation_date=OBS)
    post.schedule = post.schedule.without_observed_through(OBS)
    after = engine.price(product, env, event_phase="after")
    assert after == engine.price(post, env)
    assert after == pytest.approx(engine.price(product, env) - engine.price_components(product, env)["coupon"]
                                  + engine.price_components(post, env)["coupon"], rel=1e-12)
    assert engine.calculate_event_stats(product, env, event_phase="after").pv == after


# --- event statistics -----------------------------------------------------------------------------------------------

STATS = {"at_issue": (DCN_A, START, 6000.0, {}), "coupon_today": (DCN_A, OBS, 5500.0, {}),
         "seller_lock": (DCN_B, LOCK, 5800.0, dict(direction=DCNDirection.SELLER)),
         "knock_in_today": (DCN_A, DAY, 4400.0, {}), "final_loss": (DCN_A, FINAL, 4400.0, {})}


@pytest.mark.parametrize("name", list(STATS))
def test_event_statistics(name):
    contract, day, spot, terms = STATS[name]
    product, env = make_dcn(contract, valuation_date=day, **terms), env_for(day, spot)
    engine = DCNQuadEngineV2()
    quad, pde = engine.calculate_event_stats(product, env), DCNPDEEngine().calculate_event_stats(product, env)
    assert quad.product_family == "dcn" and quad.pv == engine.price(product, env)
    assert abs(quad.probability_residual) <= 1e-10 and abs(quad.reconciliation_error) * BP <= 1e-6
    for read in (lambda s: s.observations.probability, lambda s: s.coupons.probability,
                 lambda s: s.ki_table.probability, lambda s: s.ki_table.survival,
                 lambda s: [s.knock_in.probability, s.maturity.probability, s.ki_settlement.probability]):
        np.testing.assert_allclose(read(quad), read(pde), rtol=0, atol=5e-4)   # the PDE's grid error; measured 1.4e-4
    assert quad.ki_table.dates == pde.ki_table.dates
    assert quad.expected_lifetime == pytest.approx(pde.expected_lifetime, abs=1e-3)
    assert engine.price_with_events(product, env).npv == quad.pv


# --- folded cash and lifecycle states ---------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["at_issue", "coupon_today", "seller_lock", "final_loss"])
def test_folded_cash_is_its_events_expected_cash(name):
    contract, day, spot, terms = STATS[name]
    product, env, engine = make_dcn(contract, valuation_date=day, **terms), env_for(day, spot), DCNQuadEngineV2()
    overlay, stats = _overlay(product, env, ko=900.0, no_ki=500.0, ki=-300.0), engine.calculate_event_stats(product, env)
    expected = sum(p * e.amount * env.get_discount_factor(e.payment_time)
                   for p, e in zip(stats.observations.probability, overlay.ko))
    for probability, e in ((stats.maturity.probability, overlay.maturity_no_ki),
                           (stats.ki_settlement.probability, overlay.maturity_ki)):
        expected += probability * e.amount * env.get_discount_factor(e.payment_time)
    folded = engine.price_folded(product, env, overlay) - engine.price(product, env)
    assert folded == pytest.approx(product.direction_sign * expected, abs=1e-6)


def test_lifecycle_receivables_and_termination():
    product, env, engine = make_dcn(DCN_A, valuation_date=STRADDLE), env_for(STRADDLE), DCNQuadEngineV2()
    owed = CASH * env.get_discount_factor((ROW_PAY - STRADDLE).days / 365.0)
    alive = state_on(STRADDLE, flow("coupon", ROW, ROW_PAY, CASH))
    assert engine.price(product, env, lifecycle_state=alive) == pytest.approx(engine.price(product, env) + owed, rel=1e-12)
    assert engine.calculate_event_stats(product, env, lifecycle_state=alive).receivables.size == 1
    ended = state_on(STRADDLE, flow("coupon", ROW, ROW_PAY, CASH), knocked_out=True)
    assert engine.calculate_greeks(product, env, lifecycle_state=ended) == {
        "price": pytest.approx(owed, rel=1e-12), "delta": 0.0, "gamma": 0.0}
    with pytest.raises(CapabilityError):
        engine.price_folded(product, env, _overlay(product, env, ko=1.0), lifecycle_state=ended)


def test_session_equals_the_direct_calls():
    product, env, engine = make_dcn(DCN_A, valuation_date=DAY), env_for(DAY), DCNQuadEngineV2()
    with PricingSession() as session:
        for operation, output in ((PricingOperation.PRICE, OutputKind.PV), (PricingOperation.EVENT_STATS, OutputKind.EVENT_STATS)):
            outcome = session.execute(engine, PricingRequest(product=product, pricing_env=env, operation=operation,
                                                             outputs=frozenset({OutputKind.PV, output})))
            assert dict(outcome.normalized_economics)["pv"] == engine.price(product, env)


# --- routing and refusals ---------------------------------------------------------------------------------------------

def test_routing():
    product, env = make_dcn(DCN_A, valuation_date=DAY), env_for(DAY)
    assert type(create_quad_v2_engine(product, None)) is DCNQuadEngineV2
    config = AutocallableEngineConfig(pricing_engine_type=EngineType.QUADRATURE)
    engine = create_autocallable_engine(product=product, engine_type=EngineType.QUADRATURE, config=config)
    assert type(engine) is DCNQuadEngineV2
    with pytest.raises(ValidationError, match="QUAD V1 has no DCN engine"):
        create_autocallable_engine(product=product, engine_type=EngineType.QUADRATURE,
                                   config=replace(config, quad_engine="v1"))
    with pytest.raises(ValidationError, match="QUAD V1 has no DCN engine"), quad_v2_refusal_hint(engine):
        engine.price(product, env_on(DAY, grid=True))                          # a smile: V2 takes no local volatility


def test_refusals():
    product, env = make_dcn(DCN_A, valuation_date=DAY), env_for(DAY)
    with pytest.raises(ValidationError, match="requires DCNOption"):
        DCNQuadEngineV2().price(object(), env)
    with pytest.raises(ValidationError, match="event_phase"):
        DCNQuadEngineV2().price(product, env, event_phase="later")
    with pytest.raises(ValidationError, match="event_time_tolerance"):
        DCNQuadEngineV2(QuadV2Params(event_time_tolerance=0.01)).price(product, env)
