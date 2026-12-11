"""Desk integration of the knock-in-termination snowball (N1) and the KO-reset reset trigger (spec 2026-12-10 AC7).

Each section hands the product to one in-scope desk consumer and asserts the route it takes. T13a covers the engine
layer (exports and the execution inventory/registry, the replay engine factory, the QUAD switch, settlement-support
names, the scenario-grid PDE table, the modelvalidation builders, Greeks/theta, the event distribution, the risk
report's engine choice). The desk-layer sections (lifecycle tracker, intraday twin/timeline, replay config validation,
RFQ registry, cash-leg folding) are T13b's and are marked below.
"""
import sys
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from autocall_path_reference import CONTRACTS, MARKETS  # noqa: E402
from autocall_reference_builders import env as reference_env, ki_termination, ko_reset_trigger  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.asset.equity.product.option import (KnockInTerminationSnowballOption,  # noqa: E402
                                                  KnockOutResetSnowballOption, SnowballOption)
from quantark.asset.equity.product.option.observation_schedule import (ObservationRecord,  # noqa: E402
                                                                       ObservationSchedule)
from quantark.asset.equity.product.option.snowball_config import (AccrualConfig, BarrierConfig,  # noqa: E402
                                                                  PayoffConfig)
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote  # noqa: E402
from quantark.priceenv import PricingEnvironment  # noqa: E402
from quantark.util.enum import GreeksCalculationMode, ProtectionType  # noqa: E402
from quantark.util.enum.engine_enums import EngineType  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402

VALUATION_DATE = datetime(2026, 3, 16)
N1_CONTRACT = CONTRACTS["ki_termination"]
TRIGGER_CONTRACT = CONTRACTS["conditional"]
MARKET = MARKETS["1y_flat"]


def n1_reference():
    return ki_termination(N1_CONTRACT, MARKET)


def trigger_reference():
    return ko_reset_trigger(TRIGGER_CONTRACT, MARKET)


def flat_env(spot=100.0):
    return PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=VALUATION_DATE, spot_quote=SpotQuote(spot),
                              vol_surface=FlatVolSurface(0.25), div_yield=FlatDividendYield(0.01))


def mc_engine():
    return SnowballMCEngine(MCParams(num_paths=4096, seed=7, use_qmc=False, use_antithetic=True))


def n1_engines():
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine
    from quantark.asset.equity.engine.quad.v2 import KITerminationSnowballQuadEngineV2

    return {"mc": mc_engine(), "pde": KITerminationSnowballPDESolver(), "quad_v1": KITerminationSnowballQuadEngine(),
            "quad_v2": KITerminationSnowballQuadEngineV2()}


def ko_reset_engines():
    from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver
    from quantark.asset.equity.engine.quad.v1 import KOResetSnowballQuadEngine
    from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2

    return {"mc": mc_engine(), "pde": KOResetSnowballPDESolver(), "quad_v1": KOResetSnowballQuadEngine(),
            "quad_v2": KOResetSnowballQuadEngineV2()}


# =====================================================================================================================
# T13a — exports, execution inventory and registry
# =====================================================================================================================
def test_n1_engines_are_package_exports():
    import quantark.asset.equity.engine as engine_pkg
    import quantark.asset.equity.engine.pde as pde_pkg
    import quantark.asset.equity.engine.quad as quad_pkg
    import quantark.asset.equity.engine.quad.v1 as v1_pkg
    import quantark.asset.equity.engine.quad.v2 as v2_pkg
    from quantark.asset.equity.engine.pde.ki_termination_snowball_pde_solver import KITerminationSnowballPDESolver
    from quantark.asset.equity.engine.quad.v1.ki_termination import KITerminationSnowballQuadEngine
    from quantark.asset.equity.engine.quad.v2.engine import KITerminationSnowballQuadEngineV2

    assert pde_pkg.KITerminationSnowballPDESolver is KITerminationSnowballPDESolver
    assert v1_pkg.KITerminationSnowballQuadEngine is KITerminationSnowballQuadEngine
    assert v2_pkg.KITerminationSnowballQuadEngineV2 is KITerminationSnowballQuadEngineV2
    assert "KITerminationSnowballPDESolver" in pde_pkg.__all__
    for pkg in (v1_pkg, quad_pkg, engine_pkg):
        assert "KITerminationSnowballQuadEngine" in pkg.__all__
    for pkg in (v2_pkg, quad_pkg, engine_pkg):
        assert "KITerminationSnowballQuadEngineV2" in pkg.__all__
    assert "KITerminationSnowballPDESolver" in engine_pkg.__all__


def test_inventory_classifies_the_n1_pde_solver_on_the_legacy_adapter():
    from quantark.execution.inventory import inventory_by_name
    from quantark.execution.registry import build_default_registry
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver

    record = inventory_by_name()["KITerminationSnowballPDESolver"]
    assert (record.engine_type, record.model_family, record.product_family) == ("pde", "bsm", "ki_termination_snowball")
    assert record.prepared_state == "temporary_legacy" and "SnowballPDESolver" in record.prepared_rationale
    registry = build_default_registry()
    registry.freeze()
    # the prepared autocallable adapter is registered exact on SnowballPDESolver: the subclass takes the price path
    assert registry.resolve_class(KITerminationSnowballPDESolver).capabilities().adapter_id == "legacy-price"


def test_registry_serves_the_n1_quad_v2_engine_with_the_v2_adapter():
    from quantark.execution.registry import build_default_registry
    from quantark.asset.equity.engine.quad.v2 import KITerminationSnowballQuadEngineV2

    registry = build_default_registry()
    registry.freeze()
    assert registry.resolve_class(KITerminationSnowballQuadEngineV2).capabilities().adapter_id == "quad-v2-serial"


# =====================================================================================================================
# T13a — backtest replay engine factory (MC / PDE / QUAD V1 / QUAD V2) and the QUAD switch
# =====================================================================================================================
def _factory_engine(product, engine_type, quad_engine="v2"):
    from quantark.backtest.replay.config import AutocallableEngineConfig
    from quantark.backtest.replay.engine_factory import create_autocallable_engine

    config = AutocallableEngineConfig(pricing_engine_type=engine_type, quad_engine=quad_engine)
    return create_autocallable_engine(product=product, engine_type=engine_type, config=config)


@pytest.mark.parametrize("engine_type, quad_engine, engine_name", [
    (EngineType.MONTE_CARLO, "v2", "SnowballMCEngine"),
    (EngineType.PDE, "v2", "PDEEngine"),
    (EngineType.QUADRATURE, "v1", "KITerminationSnowballQuadEngine"),
    (EngineType.QUADRATURE, "v2", "KITerminationSnowballQuadEngineV2"),
])
def test_replay_factory_builds_the_n1_engines(engine_type, quad_engine, engine_name):
    product = n1_reference()
    engine = _factory_engine(product, engine_type, quad_engine)
    assert type(engine).__name__ == engine_name
    if engine_type == EngineType.PDE:
        from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
        assert type(engine._get_solver(product)) is KITerminationSnowballPDESolver


@pytest.mark.parametrize("engine_type, quad_engine, engine_name", [
    (EngineType.MONTE_CARLO, "v2", "SnowballMCEngine"),
    (EngineType.PDE, "v2", "PDEEngine"),
    (EngineType.QUADRATURE, "v1", "KOResetSnowballQuadEngine"),
    (EngineType.QUADRATURE, "v2", "KOResetSnowballQuadEngineV2"),
])
def test_replay_factory_builds_the_ko_reset_engines_for_a_trigger(engine_type, quad_engine, engine_name):
    product = trigger_reference()
    assert product.has_reset_trigger
    engine = _factory_engine(product, engine_type, quad_engine)
    assert type(engine).__name__ == engine_name
    if engine_type == EngineType.PDE:
        from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver
        assert type(engine._get_solver(product)) is KOResetSnowballPDESolver


def test_replay_factory_n1_quad_v1_prices_the_termination_not_the_snowball():
    """The factory's QUAD V1 engine prices N1's own contract: equal to the N1 engine, apart from the plain one."""
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine, SnowballQuadEngine

    product, pricing_env = n1_reference(), reference_env(MARKET)
    built = float(_factory_engine(product, EngineType.QUADRATURE, "v1").price(product, pricing_env))
    assert built == float(KITerminationSnowballQuadEngine().price(product, pricing_env))
    assert abs(built - float(SnowballQuadEngine().price(product, pricing_env))) > 0.1


def test_quad_switch_routes_n1_and_the_trigger_by_exact_type():
    from quantark.asset.equity.engine.quad.engine_switch import create_quad_v2_engine
    from quantark.asset.equity.engine.quad.v2 import KITerminationSnowballQuadEngineV2, KOResetSnowballQuadEngineV2

    assert type(create_quad_v2_engine(n1_reference(), None)) is KITerminationSnowballQuadEngineV2
    assert type(create_quad_v2_engine(trigger_reference(), None)) is KOResetSnowballQuadEngineV2


# =====================================================================================================================
# T13a — settlement-support names
# =====================================================================================================================
def test_n1_is_an_event_settlement_product():
    from quantark.asset.equity.engine.settlement_support import SettlementSupport, requested_settlement_support

    product = n1_reference()
    state = SimpleNamespace()
    assert requested_settlement_support(product, state) is SettlementSupport.EVENT_AND_TERMINAL


# =====================================================================================================================
# T13a — scenario grid PDE table
# =====================================================================================================================
def test_scenario_grid_maps_n1_to_its_own_pde_solver():
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver, KOResetSnowballPDESolver
    from quantark.execution.scenario_grid.builder import _engine_for, pde_solver_type

    assert pde_solver_type(n1_reference()) is KITerminationSnowballPDESolver
    assert pde_solver_type(trigger_reference()) is KOResetSnowballPDESolver
    spec = SimpleNamespace(pde_params=None, min_num_std=None)
    for desk_engine in n1_engines().values():
        position = SimpleNamespace(product=n1_reference(), engine=desk_engine)
        assert type(_engine_for(position, spec)) is KITerminationSnowballPDESolver, type(desk_engine).__name__


# =====================================================================================================================
# T13a — modelvalidation builder registration
# =====================================================================================================================
_N1_SPEC = dict(initial_price=100.0, strike=100.0, ko_barrier=103.0, ki_barrier=75.0, ko_rate=0.15, rebate_rate=0.15,
                months=12, maturity=1.0, ki_monitoring="discrete", protection_type="partial", protection_rate=0.3)


def test_modelvalidation_registers_the_n1_builders():
    import quantark.modelvalidation.builders  # noqa: F401 - registers the builtin builders
    from quantark.modelvalidation.registry import get_builder, list_builders

    spec = get_builder("equity.ki_termination_snowball", "product")(dict(_N1_SPEC))
    assert spec["ki_monitoring"] == "discrete"
    candidates = list_builders()["candidate"]
    assert "equity.ki_termination_snowball.pde" in candidates
    assert "equity.ki_termination_snowball.quad" in candidates


@pytest.mark.parametrize("bad", [dict(ki_monitoring="continuous"), dict(is_reverse=True),
                                 dict(disable_ko_after_ki=True), dict(ki_monitoring=None)])
def test_modelvalidation_n1_product_spec_refuses_what_the_product_refuses(bad):
    import quantark.modelvalidation.builders  # noqa: F401
    from quantark.modelvalidation.registry import get_builder
    from quantark.util.exceptions import ValidationError

    spec = {k: v for k, v in dict(_N1_SPEC, **bad).items() if v is not None}
    with pytest.raises(ValidationError):
        get_builder("equity.ki_termination_snowball", "product")(spec)


def test_modelvalidation_n1_candidates_price_the_n1_contract():
    import quantark.modelvalidation.builders  # noqa: F401
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine
    from quantark.modelvalidation.builders.equity_ki_termination import make_ki_termination_snowball
    from quantark.modelvalidation.builders.equity_snowball import make_environment
    from quantark.modelvalidation.registry import get_builder

    environment = dict(spot=100.0, vol=0.25, rate=0.03, div_yield=0.01)
    case = SimpleNamespace(name="atm", environment_params={}, product_params={})
    product = make_ki_termination_snowball(dict(_N1_SPEC))
    assert type(product) is KnockInTerminationSnowballOption
    pde = get_builder("equity.ki_termination_snowball.pde", "candidate")(
        environment_params=environment, product_params=dict(_N1_SPEC), quantities=("pv",),
        params={"accuracy": "fast"})
    assert pde.name() == "equity.ki_termination_snowball.pde"
    assert pde.params()["engine"] == "KITerminationSnowballPDESolver"
    want = float(KITerminationSnowballPDESolver(params=pde._engine("fast").params).price(
        product, make_environment(environment)))
    assert pde.evaluate_target(case).values["pv"] == pytest.approx(want, rel=1e-12)
    quad = get_builder("equity.ki_termination_snowball.quad", "candidate")(
        environment_params=environment, product_params=dict(_N1_SPEC), quantities=("pv",), params={"grid_points": 301})
    assert quad.name() == "equity.ki_termination_snowball.quad"
    assert quad.params()["engine"] == "KITerminationSnowballQuadEngine"
    want = float(KITerminationSnowballQuadEngine(params=quad._engine_params(301)).price(
        product, make_environment(environment)))
    assert quad.evaluate(case).values["pv"] == pytest.approx(want, rel=1e-12)


# =====================================================================================================================
# T13a — GreeksCalculator (BUMP and AUTO) incl. theta with a knock-in record in the theta step
# =====================================================================================================================
def _theta_step(pricing_env):
    from quantark.asset.equity.riskmeasures.greeks import bump_envs

    bumped_date, time_bump, _ = bump_envs.advance_theta_bump(pricing_env, 1, "calendar_days")
    return bumped_date, time_bump


def _n1_small(first_ki_time, settlement_lag=0.02):
    """Knock-out 103 quarterly, knock-in 75 at ``first_ki_time`` and quarterly, each knock-in paid ``settlement_lag``
    after its observation; 30 % floor."""
    ko = ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=103.0)
                                      for t in (0.25, 0.5, 0.75, 1.0)])
    ki = ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=75.0,
                                                        settlement_time=t + settlement_lag)
                                      for t in (first_ki_time, 0.25, 0.5, 0.75, 1.0)])
    bc = BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                       ko_observation_schedule=ko, ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
                       ki_observation_schedule=ki)
    return KnockInTerminationSnowballOption(initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
                                            payoff_config=PayoffConfig(protection_type=ProtectionType.PARTIAL,
                                                                       protection_rate=0.3))


def _greeks(product, pricing_env, engine, mode, greeks=("theta", "delta")):
    from quantark.asset.equity.riskmeasures import GreeksCalculator

    return GreeksCalculator(greeks_mode=mode).calculate(product=product, pricing_env=pricing_env, engine=engine,
                                                        greeks=list(greeks))


def test_theta_shift_ends_n1_on_a_knock_in_at_the_as_of_date():
    """A knock-in record at t0 breached: the note terminated at t0, paid at the record's settlement (after t1)."""
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import shift_for_theta

    pricing_env = flat_env(70.0)
    bumped_date, time_bump = _theta_step(pricing_env)
    shift = shift_for_theta(_n1_small(0.0), pricing_env, time_bump, bumped_date)
    assert shift.terminated
    assert shift.ended_at_t0[2] == pytest.approx(0.02, abs=0.0)
    assert not getattr(shift.product, "_otc_lifecycle_knocked_in", False)


@pytest.mark.parametrize("engine_name", ["mc", "pde", "quad_v1", "quad_v2"])
@pytest.mark.parametrize("mode", [GreeksCalculationMode.BUMP, GreeksCalculationMode.AUTO])
def test_n1_theta_across_a_knock_in_at_the_as_of_date(engine_name, mode):
    """theta = the settlement carried to t1 less its value at t0: amount x (DF_t1(0.02 - dt) - DF_t0(0.02))."""
    pricing_env = flat_env(70.0)
    product = _n1_small(0.0)
    engine = n1_engines()[engine_name]
    bumped_date, time_bump = _theta_step(pricing_env)
    env_t1 = deepcopy(pricing_env)
    env_t1.valuation_date = bumped_date
    amount = product.get_knock_in_settlement(70.0)
    want = amount * (float(env_t1.get_discount_factor(0.02 - time_bump)) - float(pricing_env.get_discount_factor(0.02)))
    got = _greeks(product, pricing_env, engine, mode)
    assert got["theta"] == pytest.approx(want, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("engine_name", ["mc", "pde", "quad_v1", "quad_v2"])
@pytest.mark.parametrize("mode", [GreeksCalculationMode.BUMP, GreeksCalculationMode.AUTO])
def test_n1_theta_with_a_knock_in_record_landing_on_the_bumped_date(engine_name, mode):
    """A knock-in record on t1 is kept at the new as-of instant and decided there by the engine: breached on the
    spot, the bumped value is the settlement discounted from t1."""
    pricing_env = flat_env(70.0)
    _, time_bump = _theta_step(pricing_env)
    product = _n1_small(time_bump)
    engine = n1_engines()[engine_name]
    bumped_date, _ = _theta_step(pricing_env)
    env_t1 = deepcopy(pricing_env)
    env_t1.valuation_date = bumped_date
    bumped = product.get_knock_in_settlement(70.0) * float(env_t1.get_discount_factor(0.02))
    got = _greeks(product, pricing_env, engine, mode)
    assert got["theta"] == pytest.approx(bumped - float(engine.price(product, pricing_env)), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("engine_name", ["mc", "pde", "quad_v1", "quad_v2"])
def test_n1_greeks_bump_and_auto_on_the_reference_contract(engine_name):
    product, pricing_env = n1_reference(), reference_env(MARKET)
    engine = n1_engines()[engine_name]
    for mode in (GreeksCalculationMode.BUMP, GreeksCalculationMode.AUTO):
        greeks = _greeks(product, pricing_env, engine, mode, ("delta", "gamma", "vega", "theta"))
        assert all(np.isfinite(v) for v in greeks.values()), (mode, greeks)
        assert greeks["delta"] > 0.0, (mode, greeks)


_NOW_AND_LATER = (0.0, 0.5, 1.0)


def _sched(level, times=_NOW_AND_LATER):
    return ObservationSchedule(records=[ObservationRecord(observation_time=t, barrier=level) for t in times])


def _trigger_small(**kw):
    """Knock-out 103 (schedule 1), trigger 85, knock-in 75, schedule 2 at 98, all observed now, at 0.5 and 1."""
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_sched(103.0), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_sched(75.0)),
        post_barrier_config=BarrierConfig(ko_barrier=98.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_sched(98.0)),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True), reset_trigger_barrier=85.0, **kw)


def test_theta_shift_carries_a_trigger_decided_at_the_as_of_date():
    from quantark.asset.equity.riskmeasures.greeks.theta_shift import shift_for_theta

    pricing_env = flat_env(80.0)
    bumped_date, time_bump = _theta_step(pricing_env)
    shift = shift_for_theta(_trigger_small(), pricing_env, time_bump, bumped_date)
    assert not shift.terminated
    assert shift.product.triggered_at_valuation is True
    assert not getattr(shift.product, "_otc_lifecycle_knocked_in", False)
    untouched = shift_for_theta(_trigger_small(), flat_env(90.0), time_bump, bumped_date)
    assert untouched.product.triggered_at_valuation is False


@pytest.mark.parametrize("engine_name", ["mc", "pde", "quad_v1", "quad_v2"])
@pytest.mark.parametrize("mode", [GreeksCalculationMode.BUMP, GreeksCalculationMode.AUTO])
def test_triggered_ko_reset_theta_across_a_trigger_at_the_as_of_date(engine_name, mode):
    """The trigger decided at t0 is carried: theta equals the theta of the same note booked already triggered (both
    are triggered from t0 on), while the bumped note left untriggered would be worth something else."""
    pricing_env = flat_env(80.0)
    product = _trigger_small()
    engine = ko_reset_engines()[engine_name]
    booked_triggered = _trigger_small(triggered_at_valuation=True)
    assert float(engine.price(product, pricing_env)) == float(engine.price(booked_triggered, pricing_env))
    got = _greeks(product, pricing_env, engine, mode)
    assert got["theta"] == _greeks(booked_triggered, pricing_env, engine, mode)["theta"]
    bumped_date, time_bump = _theta_step(pricing_env)
    env_t1 = deepcopy(pricing_env)
    env_t1.valuation_date = bumped_date
    untriggered, triggered = _trigger_small(), _trigger_small(triggered_at_valuation=True)
    for p in (untriggered, triggered):
        p.time_shift(time_bump, bumped_date, env_t1, keep_landing=True)
    assert abs(float(engine.price(triggered, env_t1)) - float(engine.price(untriggered, env_t1))) > 1e-3


@pytest.mark.parametrize("engine_name", ["mc", "pde", "quad_v1", "quad_v2"])
def test_triggered_ko_reset_greeks_bump_and_auto_on_the_reference_contract(engine_name):
    product, pricing_env = trigger_reference(), reference_env(MARKET)
    engine = ko_reset_engines()[engine_name]
    for mode in (GreeksCalculationMode.BUMP, GreeksCalculationMode.AUTO):
        greeks = _greeks(product, pricing_env, engine, mode, ("delta", "gamma", "vega", "theta"))
        assert all(np.isfinite(v) for v in greeks.values()), (mode, greeks)
        assert greeks["delta"] > 0.0, (mode, greeks)


# =====================================================================================================================
# T13a — the event distribution reads REBASED from ``EventStatistics.rebased`` (N1 fills ``termination``)
# =====================================================================================================================
def _n1_stats(product=None, pricing_env=None):
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine

    product = product if product is not None else n1_reference()
    pricing_env = pricing_env if pricing_env is not None else reference_env(MARKET)
    return KITerminationSnowballQuadEngine().calculate_event_stats(product, pricing_env)


def test_event_distribution_of_n1_statistics_is_not_rebased():
    from quantark.cashleg.event_distribution import EventDistribution, EventType

    stats = _n1_stats()
    assert stats.termination is not None and not stats.rebased
    dist = EventDistribution.from_statistics(stats)
    assert not dist.rebased
    np.testing.assert_array_equal(dist.probabilities[EventType.KO], stats.observations.probability)
    assert dist.probabilities[EventType.MATURITY_WITH_KI] == float(stats.ki_settlement.probability)
    np.testing.assert_array_equal(dist.probabilities[EventType.KI], stats.ki_table.probability)
    total = (np.sum(dist.probabilities[EventType.KO]) + dist.probabilities[EventType.MATURITY_NO_KO]
             + dist.probabilities[EventType.MATURITY_WITH_KI])
    assert total == pytest.approx(1.0, abs=1e-10)


def test_event_distribution_survival_counts_each_termination_once():
    """A knock-in schedule ending before the last knock-out row: the observation table already drops each
    termination, so the distribution's survival at the later rows is the table's (never less the terminations
    again)."""
    from quantark.cashleg.event_distribution import EventDistribution

    product = n1_reference()
    records = product.barrier_config.ki_observation_schedule.records
    half = ObservationSchedule(records=[r for r in records if r.observation_time <= 0.5])
    short = KnockInTerminationSnowballOption(
        initial_price=product.initial_price, strike=product.strike, maturity=product.maturity,
        barrier_config=replace(product.barrier_config, ki_observation_schedule=half),
        payoff_config=product.payoff_config, accrual_config=product.accrual_config)
    stats = _n1_stats(short)
    dist = EventDistribution.from_statistics(stats)
    obs = stats.observations
    for t, s in zip(obs.times, obs.survival):
        if t > 0.5:
            assert dist.survival_at(float(t)) == pytest.approx(float(s), abs=1e-12)
    assert dist.survival_at(float(obs.times[-1])) >= -1e-12


# =====================================================================================================================
# T13a — the autocallable risk report builds N1's own engines
# =====================================================================================================================
@pytest.mark.parametrize("preference, quad_engine, engine_name", [
    (("pde",), "v2", "KITerminationSnowballPDESolver"),
    (("quad",), "v1", "KITerminationSnowballQuadEngine"),
    (("quad",), "v2", "KITerminationSnowballQuadEngineV2"),
    (("mc",), "v2", "SnowballMCEngine"),
])
def test_risk_report_selects_the_n1_engines(preference, quad_engine, engine_name):
    from quantark.asset.equity.report.autocallable_risk_report import _select_snowball_pricing_engine

    engine, _ = _select_snowball_pricing_engine(preference=preference, quad_params=None, pde_params=None,
                                                mc_params=None, quad_engine=quad_engine, product=n1_reference())
    assert type(engine).__name__ == engine_name


def test_risk_report_keeps_the_plain_snowball_engines_for_a_snowball():
    from quantark.asset.equity.report.autocallable_risk_report import _select_snowball_pricing_engine

    plain = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0,
                           barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_dates=[0.5, 1.0],
                                                        ki_barrier=75.0, ki_observation_dates=[0.5, 1.0]))
    for preference, quad_engine, name in ((("pde",), "v2", "SnowballPDESolver"), (("quad",), "v1", "SnowballQuadEngine")):
        engine, _ = _select_snowball_pricing_engine(preference=preference, quad_params=None, pde_params=None,
                                                    mc_params=None, quad_engine=quad_engine, product=plain)
        assert type(engine).__name__ == name


# =====================================================================================================================
# T13b — lifecycle tracker (N1 KI fixing terminates and records the settlement; trigger fixing switches schedule 2)
# =====================================================================================================================

# =====================================================================================================================
# T13b — intraday twin and timeline (capability rows for PDE, MC and QUAD_V2)
# =====================================================================================================================

# =====================================================================================================================
# T13b — backtest replay config validation
# =====================================================================================================================

# =====================================================================================================================
# T13b — RFQ registry (builder + quoteable ko_rate / ko_barrier / ki_barrier, N4's reset_trigger_barrier)
# =====================================================================================================================

# =====================================================================================================================
# T13b — cash-leg folding (N1 TOTAL, DRILLDOWN refused; a triggered KO-reset refused with CapabilityError, A14)
# =====================================================================================================================
