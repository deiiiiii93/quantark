"""Core bitwise gate: greeks assembled from bump cells == the originals.

Any `!=` here is a parity bug (spec D2): diagnose with float.hex(), never
loosen the assertion.
"""
from datetime import datetime

import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.cashleg.autocallable_leg import (
    AccrualBasis,
    AutocallableCashLeg,
    AutocallableLegType,
)
from quantark.cashleg.base import LegDirection
from quantark.cashleg.event_distribution import EventType
from quantark.execution.greeks import (
    TradeState,
    assemble_product_greeks,
    assemble_trade_greeks,
    greek_bump_cells,
    greek_bump_transform,
    run_greek_bump,
)
from quantark.param import (
    FlatDividendYield,
    FlatRateCurve,
    FlatVolSurface,
    SpotQuote,
)
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType, OptionType

GREEKS7 = ["delta", "gamma", "vega", "theta", "rho", "dividend_rho"]


def _env():
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0),
        vol_surface=FlatVolSurface(volatility=0.2),
        rate_curve=FlatRateCurve(rate=0.03),
        div_yield=FlatDividendYield(div_yield=0.01),
        valuation_date=datetime(2024, 1, 1),
    )


def _snowball():
    cfg = BarrierConfig(
        ko_barrier=103.0,
        ko_rate=0.15,
        ko_observation_type=ObservationType.DISCRETE,
        ko_observation_dates=[i / 12 for i in range(1, 13)],
        ki_barrier=75.0,
        ki_observation_type=ObservationType.CONTINUOUS,
        ki_continuous=True,
    )
    return SnowballOption(
        initial_price=100.0,
        strike=100.0,
        barrier_config=cfg,
        contract_multiplier=10_000.0,
        maturity=1.0,
    )


def _terminal_leg():
    return AutocallableCashLeg(
        direction=LegDirection.BUYER_RECEIVES,
        leg_type=AutocallableLegType.REBATE,
        notional=1_000.0,
        rate=0.05,
        terminal_accrual_factor=1.0,
        terminal_settlement_time=1.0,
        accrual_basis=AccrualBasis.KO_MATURITY,
        terminal_events=frozenset({EventType.MATURITY_NO_KO}),
    )


def _cell_values(state, gc, greeks):
    values = {}
    for cell in greek_bump_cells(greeks):
        bumped = greek_bump_transform(state, {"bump_id": cell.bump_id})
        values[cell.bump_id] = run_greek_bump(cell.bump_id, state, bumped, gc)
    return values


@pytest.mark.parametrize("quantity", [1.0, -1.0])
def test_trade_greeks_bitwise_vs_get_trade_risk(quantity):
    product = _snowball()
    engine = SnowballPDESolver(PDEParams())
    env = _env()
    gc = GreeksCalculator()
    pos = EquityPosition(
        product=product,
        quantity=quantity,
        entry_price=100.0,
        underlying="TEST",
        engine=engine,
        entry_timestamp=datetime(2024, 1, 1),
        cash_legs=[_terminal_leg()],
    )
    expected = pos.get_trade_risk(env, gc, GREEKS7)

    state = TradeState(
        product=_snowball(),
        pricing_env=_env(),
        cash_legs=(_terminal_leg(),),
        engine=SnowballPDESolver(PDEParams()),
        streams=pos._required_streams(),
        quantity=quantity,
        greeks_params=gc.params,
    )
    values = _cell_values(state, gc, GREEKS7)
    got = assemble_trade_greeks(
        values["base"], values, quantity=quantity, spot=env.spot,
        bump_config=gc._bump_config, requested=set(GREEKS7),
    )
    for key in ["price"] + GREEKS7:
        assert got["product"][key] == expected.product[key], (
            key, got["product"][key].hex(), expected.product[key].hex()
        )
        assert got["total"][key] == expected.total[key], (
            key, got["total"][key].hex(), expected.total[key].hex()
        )
    (leg_pv_expected,) = expected.leg_pvs.values()
    ((leg_name, _leg_dir, leg_pv),) = got["leg_pvs"]
    assert leg_name == str(leg_pv_expected.name)
    assert leg_pv == leg_pv_expected.pv


def test_product_greeks_bitwise_vs_calculate_numerical_greeks():
    product = EuropeanVanillaOption(
        strike=100.0, option_type=OptionType.CALL, maturity=1.0
    )
    engine = BlackScholesEngine()
    env = _env()
    gc = GreeksCalculator()
    raw = float(engine.price(product, env))
    expected = gc.calculate_numerical_greeks(
        product, env, engine, base_price=raw, greeks=["price"] + GREEKS7
    )

    state = TradeState(
        product=product, pricing_env=env, cash_legs=(), engine=engine,
        streams=None, quantity=1.0, greeks_params=gc.params,
    )
    values = _cell_values(state, gc, GREEKS7)
    got = assemble_product_greeks(
        base_price=raw, bump_values=values, spot=env.spot,
        bump_config=gc._bump_config, requested=set(["price"] + GREEKS7),
    )
    for key in ["price"] + GREEKS7:
        assert got[key] == expected[key], (
            key, got[key].hex(), expected[key].hex()
        )


def test_transformer_and_runner_registered():
    import quantark.execution.greeks  # noqa: F401 - canonical registration
    from quantark.execution.scenario import registries

    reg = registries.get_transformer("greek-bump/v1")
    assert reg.allowed_tags == frozenset({"spot", "vol", "rate", "div", "time"})
    runner = registries.get_runner("greek-value/v1")
    assert runner.value_kind == "float"


# ------------------------------------ code-gate regressions (2026-07-20)
def test_linear_product_bitwise_vs_calculator_short_circuit():
    """Linear spot products must reproduce _greeks_for_linear (delta=1,
    rest 0) — never finite-difference bump arithmetic."""
    from quantark.asset.equity.engine.analytical import DeltaOneEngine
    from quantark.asset.equity.product.deltaone import SpotInstrument
    from quantark.util.enum import DeltaOneType

    product = SpotInstrument(underlying="TEST", deltaone_type=DeltaOneType.STOCK)
    engine = DeltaOneEngine()
    env = _env()
    gc = GreeksCalculator()
    raw = float(engine.price(product, env))
    expected = gc.calculate_numerical_greeks(
        product, env, engine, base_price=raw, greeks=["price"] + GREEKS7
    )

    state = TradeState(
        product=product, pricing_env=env, cash_legs=(), engine=engine,
        streams=None, quantity=1.0, greeks_params=gc.params,
    )
    values = _cell_values(state, gc, GREEKS7)
    assert all(v.get("linear") for v in values.values())
    got = assemble_product_greeks(
        base_price=raw, bump_values=values, spot=env.spot,
        bump_config=gc._bump_config, requested=set(["price"] + GREEKS7),
    )
    assert got == expected


def test_futures_product_bitwise_vs_calculator():
    """Theoretical Futures run real bump cells and MTM Futures short-circuit
    to engine.mtm_futures_greeks — both bitwise-equal to GreeksCalculator."""
    from quantark.asset.equity.engine.analytical import DeltaOneEngine
    from quantark.asset.equity.product.deltaone import Futures
    from quantark.util.enum import FuturesCarryRiskMode

    env = _env()
    gc = GreeksCalculator()

    # 1. Theoretical Futures: real bump cells, no linear/mtm short-circuit
    fut_theo = Futures(underlying="TEST", multiplier=200.0, maturity=1.0, basis=2.0)
    eng_theo = DeltaOneEngine()
    raw_theo = float(eng_theo.price(fut_theo, env))
    exp_theo = gc.calculate_numerical_greeks(
        fut_theo, env, eng_theo, base_price=raw_theo, greeks=["price"] + GREEKS7
    )
    state_theo = TradeState(
        product=fut_theo, pricing_env=env, cash_legs=(), engine=eng_theo,
        streams=None, quantity=1.0, greeks_params=gc.params,
    )
    vals_theo = _cell_values(state_theo, gc, GREEKS7)
    assert not any(v.get("linear") or v.get("mtm_futures") for v in vals_theo.values())
    got_theo = assemble_product_greeks(
        base_price=raw_theo, bump_values=vals_theo, spot=env.spot,
        bump_config=gc._bump_config, requested=set(["price"] + GREEKS7),
    )
    assert got_theo == exp_theo
    assert got_theo["rho"] != 0.0
    assert got_theo["dividend_rho"] != 0.0

    # 2. MTM Futures under both IMPLIED_FUTURES_CARRY and MARKET_PRICE
    fut_mtm = Futures(underlying="TEST", multiplier=200.0, maturity=1.0, market_price=105.0)
    for mode in (
        FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY,
        FuturesCarryRiskMode.MARKET_PRICE,
    ):
        eng_mtm = DeltaOneEngine(use_market_price=True, carry_risk_mode=mode)
        raw_mtm = float(eng_mtm.price(fut_mtm, env))
        exp_mtm = gc.calculate_numerical_greeks(
            fut_mtm, env, eng_mtm, base_price=raw_mtm, greeks=["price"] + GREEKS7
        )
        state_mtm = TradeState(
            product=fut_mtm, pricing_env=env, cash_legs=(), engine=eng_mtm,
            streams=None, quantity=1.0, greeks_params=gc.params,
        )
        vals_mtm = _cell_values(state_mtm, gc, GREEKS7)
        assert all(v.get("mtm_futures") for v in vals_mtm.values())
        got_mtm = assemble_product_greeks(
            base_price=raw_mtm, bump_values=vals_mtm, spot=env.spot,
            bump_config=gc._bump_config, requested=set(["price"] + GREEKS7),
        )
        assert got_mtm == exp_mtm

    # 3. Theoretical Futures with vol_surface=None and div_yield=None
    env_bare = PricingEnvironment(
        rate_curve=FlatRateCurve(rate=0.03),
        valuation_date=env.valuation_date,
        spot_quote=SpotQuote(spot=env.spot),
        vol_surface=None,
        div_yield=None,
    )
    raw_bare = float(eng_theo.price(fut_theo, env_bare))
    exp_bare = gc.calculate_numerical_greeks(
        fut_theo, env_bare, eng_theo, base_price=raw_bare, greeks=["price"] + GREEKS7
    )
    state_bare = TradeState(
        product=fut_theo, pricing_env=env_bare, cash_legs=(), engine=eng_theo,
        streams=None, quantity=1.0, greeks_params=gc.params,
    )
    vals_bare = _cell_values(state_bare, gc, GREEKS7)
    got_bare = assemble_product_greeks(
        base_price=raw_bare, bump_values=vals_bare, spot=env_bare.spot,
        bump_config=gc._bump_config, requested=set(["price"] + GREEKS7),
    )
    assert got_bare == exp_bare

    # 4. assemble_trade_greeks vs EquityPosition.get_trade_risk on MTM Futures
    #    both legless and with DeterministicLeg
    from quantark.cashleg import DeterministicLeg, LegDirection
    from quantark.portfolio import EquityPosition

    eng_impl = DeltaOneEngine(use_market_price=True)
    leg = DeterministicLeg(
        name="fee", direction=LegDirection.BUYER_PAYS, amount=5000.0, payment_time=0.5
    )
    for legs in ((), (leg,)):
        pos = EquityPosition(
            product=fut_mtm,
            quantity=2.0,
            entry_price=float(eng_impl.price(fut_mtm, env_bare)),
            underlying="TEST",
            engine=eng_impl,
            entry_timestamp=env_bare.valuation_date,
            cash_legs=legs,
        )
        expected_tr = pos.get_trade_risk(env_bare, gc, greeks=GREEKS7)
        state_tr = TradeState(
            product=fut_mtm, pricing_env=env_bare, cash_legs=legs, engine=eng_impl,
            streams=None, quantity=2.0, greeks_params=gc.params,
        )
        cells = _cell_values(state_tr, gc, GREEKS7)
        got_tr = assemble_trade_greeks(
            cells["base"], cells, quantity=2.0, spot=env_bare.spot,
            bump_config=gc._bump_config, requested=set(GREEKS7),
        )
        assert got_tr["product"] == expected_tr.product
        assert got_tr["total"] == expected_tr.total


def test_unknown_greek_names_fail_closed():
    from quantark.util.exceptions import ValidationError

    with pytest.raises(ValidationError, match="veag"):
        greek_bump_cells(["delta", "veag"])


def test_packed_bases_share_one_child_context():
    """Different bases with identical child budgets must share ONE child
    context (leases/caches) per worker — not one budget domain per base."""
    import execution.scenario_process_helpers  # noqa: F401 - registers toys
    from quantark.execution.context import default_context
    from quantark.execution.contracts import ScenarioSpec
    from quantark.execution.scenario import worker as worker_mod
    from quantark.execution.scenario.contracts import BaseInputsRef
    from quantark.execution.scenario.planner import plan_scenarios, resolve_base

    def build(vol):
        base = BaseInputsRef(
            factory_id="toy-inputs/v1",
            payload=(("spot", 100.0), ("vol", vol)),
        )
        spec = ScenarioSpec(
            scenario_id="probe",
            transformer_id="toy-bump/v1",
            parameters=(("ds", 1.0),),
            mutation_tags=frozenset({"spot"}),
            required_capabilities=frozenset({"runner:toy/v1"}),
        )
        _, resolved, _ = resolve_base(base)
        plan = plan_scenarios(base, [spec], "toy-engine/v1", resolved=resolved)
        worker_spec = worker_mod.build_worker_spec(
            plan, base, default_context(), workers=1
        )
        payload = worker_mod.worker_spec_to_payload(worker_spec)
        cell_payload = worker_mod._cell_payload(plan.cells[0])
        return payload, cell_payload

    worker_mod._CHILD_CONTEXTS.clear()
    for vol in (0.25, 0.30):
        payload, cell_payload = build(vol)
        result = worker_mod.run_worker_cell(payload, cell_payload,
                                            "toy-engine/v1")
        assert result["error"] is None, result["error"]
    assert len(worker_mod._CHILD_CONTEXTS) == 1


def _legless_state():
    product = EuropeanVanillaOption(
        strike=100.0, option_type=OptionType.CALL, maturity=1.0
    )
    return TradeState(
        product=product, pricing_env=_env(), cash_legs=(),
        engine=BlackScholesEngine(), streams=None, quantity=1.0,
        greeks_params=GreeksCalculator().params,
    )


@pytest.mark.parametrize("bump_id,tag", [
    ("spot_up", "spot"), ("spot_down", "spot"), ("vol_up", "vol"),
    ("rate_up", "rate"), ("div_up", "div"), ("theta", "time"),
])
def test_planner_attributes_each_bump_to_its_tag(bump_id, tag):
    """POSITIVE: each bump plans cleanly with its declared tag (component
    extractors read the real class fields). NEGATIVE: the same bump with an
    empty declared footprint is rejected — attribution really detected the
    change."""
    from quantark.execution.contracts import ScenarioSpec
    from quantark.execution.errors import ValidationGateError
    from quantark.execution.scenario.contracts import BaseInputsRef
    from quantark.execution.scenario.planner import plan_scenarios

    state = _legless_state()
    base_ref = BaseInputsRef(factory_id="unused/v1", payload=())

    def spec(tags):
        return ScenarioSpec(
            scenario_id=f"cell::{bump_id}",
            transformer_id="greek-bump/v1",
            parameters=(("bump_id", bump_id),),
            mutation_tags=frozenset(tags),
            required_capabilities=frozenset({"runner:greek-value/v1"}),
        )

    plan = plan_scenarios(base_ref, [spec({tag})], None, resolved=state)
    assert len(plan.cells) == 1

    with pytest.raises(ValidationGateError):
        plan_scenarios(base_ref, [spec(set())], None, resolved=state)
