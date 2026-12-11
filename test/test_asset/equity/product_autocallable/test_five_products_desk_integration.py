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
    # T13b item 6: MATURITY_WITH_KI is the per-record knock-in termination split, each row at its own settlement
    assert dist.per_record_ki_settlement
    np.testing.assert_array_equal(dist.probabilities[EventType.MATURITY_WITH_KI], stats.termination.probability)
    np.testing.assert_array_equal(dist.payment_times_for(EventType.MATURITY_WITH_KI), stats.termination.payment_times)
    assert float(np.sum(dist.probabilities[EventType.MATURITY_WITH_KI])) == pytest.approx(
        float(stats.ki_settlement.probability), abs=1e-12)
    np.testing.assert_array_equal(dist.probabilities[EventType.KI], stats.ki_table.probability)
    total = (np.sum(dist.probabilities[EventType.KO]) + dist.probabilities[EventType.MATURITY_NO_KO]
             + np.sum(dist.probabilities[EventType.MATURITY_WITH_KI]))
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
import pandas as pd  # noqa: E402

from quantark.asset.equity.lifecycle import LifecycleEventType, tracker_for  # noqa: E402

DAY = 1 / 365.0
LC_START = pd.Timestamp("2026-01-05")


def _days_schedule(days, level):
    return ObservationSchedule(records=[ObservationRecord(observation_time=d * DAY, barrier=level) for d in days])


def _lc_env(spot, n):
    return PricingEnvironment(spot_quote=SpotQuote(spot), vol_surface=FlatVolSurface(0.25),
                              rate_curve=FlatRateCurve(0.03), div_yield=FlatDividendYield(0.01),
                              valuation_date=(LC_START + pd.Timedelta(days=n)).to_pydatetime())


def lc_n1(*, ki_days=(60, 91, 182), ki_level=75.0):
    """A small dated-clock N1: knock-outs at days 91 / 182 (103), knock-ins at ``ki_days``, 30% floor."""
    return KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, maturity=182 * DAY,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_days_schedule((91, 182), 103.0), ki_barrier=ki_level,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_days_schedule(ki_days, ki_level)),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True, protection_type=ProtectionType.PARTIAL,
                                   protection_rate=0.30),
        accrual_config=AccrualConfig())


def lc_trigger(*, trigger=85.0, ki_level=75.0, triggered=False):
    """A small KO-reset with a separate reset trigger: schedule 1 at days 91 / 182 (103, 15%), schedule 2 the same
    dates (95, 3%), knock-in records at days 60 / 91 / 182, post-trigger rebate 8%."""
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=182 * DAY,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_days_schedule((91, 182), 103.0), ki_barrier=ki_level,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_days_schedule((60, 91, 182), ki_level)),
        post_barrier_config=BarrierConfig(ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_days_schedule((91, 182), 95.0)),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=True), accrual_config=AccrualConfig(),
        reset_trigger_barrier=trigger, post_trigger_rebate_rate=None if trigger is None else 0.08,
        triggered_at_valuation=triggered)


def lc_run(tracker, closes):
    """closes: {day: spot}, observed as PortfolioLifecycleManager does; the events in order."""
    out = []
    for n, spot in sorted(closes.items()):
        e = _lc_env(spot, n)
        date = LC_START + pd.Timedelta(days=n)
        product = tracker.product_for_lifecycle()
        events = tracker.observe(date, product, e, spot)
        maturity = tracker.settle_maturity_if_due(date, product, e, spot)
        out += events + ([maturity] if maturity is not None else [])
        if not tracker.lifecycle.alive:
            break
    return out


def test_n1_knock_in_fixing_terminates_and_books_the_knock_in_settlement():
    product = lc_n1()
    t = tracker_for(product, quantity=2.0, start_date=LC_START)
    events = lc_run(t, {30: 90.0, 60: 70.0, 91: 104.0})
    assert [e.event_type for e in events] == [LifecycleEventType.KNOCK_IN]
    ki = events[0]
    assert ki.terminates_position and ki.observation_index == 0
    expected = product.get_knock_in_settlement(70.0, _lc_env(70.0, 60))
    assert ki.payoff == pytest.approx(expected) and ki.cashflow == pytest.approx(2.0 * expected)
    assert ki.realized_cashflow.cashflow_id == "knock-in:0"
    # numeric clock: a time-based flow, paid at the record's settlement (here its observation, D9)
    assert ki.realized_cashflow.payment_time == pytest.approx(ki.realized_cashflow.determination_time)
    assert ki.metadata["settlement_date"] == (LC_START + pd.Timedelta(days=60)).to_pydatetime()
    state = t.lifecycle
    assert not state.alive and state.terminated_at_knock_in and not state.knocked_in
    assert state.ki_date == (LC_START + pd.Timedelta(days=60)).to_pydatetime()
    assert [f.cashflow_id for f in state.ledger.cashflows] == ["knock-in:0"]


def test_n1_knock_out_wins_a_same_fixing_knock_in():
    t = tracker_for(lc_n1(ki_level=105.0), quantity=1.0, start_date=LC_START)   # 104 breaches both on day 91
    events = lc_run(t, {60: 106.0, 91: 104.0})
    assert [e.event_type for e in events] == [LifecycleEventType.KNOCK_OUT]
    assert not t.lifecycle.terminated_at_knock_in


def test_n1_lifecycle_state_without_termination_keeps_its_vars():
    t = tracker_for(lc_n1(), quantity=1.0, start_date=LC_START)
    lc_run(t, {60: 90.0})
    assert "terminated_at_knock_in" not in vars(t.lifecycle) and "triggered" not in vars(t.lifecycle)


def test_trigger_fixing_sets_triggered_and_schedule_two_from_that_fixing():
    from quantark.asset.equity.product.option.ko_reset_snowball_option import LIFECYCLE_TRIGGERED

    t = tracker_for(lc_trigger(), quantity=1.0, start_date=LC_START)
    events = lc_run(t, {60: 80.0})                      # 80 <= trigger 85, > knock-in 75
    assert [e.event_type for e in events] == [LifecycleEventType.RESET_TRIGGER]
    assert t.lifecycle.triggered and not t.lifecycle.knocked_in
    assert getattr(t.product_for_lifecycle(), LIFECYCLE_TRIGGERED) is True
    assert t.product_for_pricing(LC_START + pd.Timedelta(days=61), _lc_env(80.0, 61)).triggered_at_valuation
    # schedule 2 (95) is in force: 96 knocks out on day 91 at the post-trigger coupon
    events = lc_run(t, {91: 96.0})
    assert [e.event_type for e in events] == [LifecycleEventType.KNOCK_OUT]
    assert events[0].metadata.get("schedule") == 2


def test_trigger_fixing_tested_with_its_schedule_two_knock_out_on_the_same_close():
    t = tracker_for(lc_trigger(), quantity=1.0, start_date=LC_START)
    # day 91: 100 misses schedule 1 (103) ... and is above the trigger: nothing. Day 182 close at 84 triggers and
    # schedule 2 tests the same close (84 < 95, no knock-out): matures triggered, pays the post-trigger rebate V0
    events = lc_run(t, {91: 100.0, 182: 84.0})
    kinds = [e.event_type for e in events]
    assert kinds == [LifecycleEventType.RESET_TRIGGER, LifecycleEventType.MATURITY]
    product = lc_trigger()
    expected = product.get_maturity_payoff_v0_triggered(84.0, _lc_env(84.0, 182), contract_tenor=182 * DAY)
    assert events[-1].payoff == pytest.approx(expected)


def test_knock_in_fixing_sets_knocked_in_and_triggered():
    t = tracker_for(lc_trigger(), quantity=1.0, start_date=LC_START)
    events = lc_run(t, {60: 70.0})
    assert [e.event_type for e in events] == [LifecycleEventType.RESET_TRIGGER, LifecycleEventType.KNOCK_IN]
    assert t.lifecycle.triggered and t.lifecycle.knocked_in


def test_contract_carried_trigger_seeds_the_tracker_state():
    t = tracker_for(lc_trigger(triggered=True), quantity=1.0, start_date=LC_START)
    assert t.lifecycle.triggered


def test_untriggered_ko_reset_state_is_unchanged():
    t = tracker_for(lc_trigger(trigger=None), quantity=1.0, start_date=LC_START)
    lc_run(t, {60: 80.0})
    assert "triggered" not in vars(t.lifecycle)
    assert not hasattr(t.product_for_lifecycle(), "_otc_lifecycle_triggered") or \
        not t.product_for_lifecycle().triggered_at_valuation


def test_reset_trigger_event_snapshots_show_the_trigger():
    t = tracker_for(lc_trigger(), quantity=1.0, start_date=LC_START)
    (event,) = lc_run(t, {60: 80.0})
    assert event.state_before["triggered"] is False and event.state_after["triggered"] is True


def test_plain_ko_reset_event_snapshots_keep_their_keys():
    t = tracker_for(lc_trigger(trigger=None), quantity=1.0, start_date=LC_START)
    (event,) = lc_run(t, {60: 70.0})
    assert set(event.state_after) == {"alive", "knocked_in", "knocked_out", "matured"}


def test_pnl_explain_lifecycle_fingerprint_sees_the_trigger_and_the_ki_termination():
    """A reset trigger or a knock-in termination is a lifecycle event to P&L explain: a step across it must carry a
    transition, not be booked as market P&L (CP3)."""
    from copy import deepcopy

    from quantark.asset.equity.lifecycle.state import AutocallableLifecycleState
    from quantark.pnlexplain.equity.fingerprints import lifecycle_fingerprint

    base = AutocallableLifecycleState()
    triggered = deepcopy(base)
    assert triggered.mark_triggered()
    assert lifecycle_fingerprint(triggered) != lifecycle_fingerprint(base)
    n1 = tracker_for(lc_n1(), quantity=1.0, start_date=LC_START)
    before = deepcopy(n1.lifecycle)
    lc_run(n1, {60: 70.0})
    assert n1.lifecycle.terminated_at_knock_in
    assert lifecycle_fingerprint(n1.lifecycle) != lifecycle_fingerprint(before)


def test_pnl_explain_lifecycle_fingerprint_unchanged_for_states_without_the_new_flags():
    from quantark.asset.equity.lifecycle.state import AutocallableLifecycleState
    from quantark.pnlexplain.equity.fingerprints import LIFECYCLE_FINGERPRINT_VERSION, lifecycle_fingerprint

    fp = lifecycle_fingerprint(AutocallableLifecycleState())
    assert fp[0] == LIFECYCLE_FINGERPRINT_VERSION and len(fp) == 3
    assert all(name not in ("triggered", "terminated_at_knock_in") for name, _ in fp[2])


def test_per_record_trigger_list_is_trimmed_in_the_aged_pricing_copy():
    product = lc_trigger(trigger=[85.0, 86.0, 87.0])
    t = tracker_for(product, quantity=1.0, start_date=LC_START)
    lc_run(t, {60: 90.0, 70: 90.0})
    aged = t.product_for_pricing(LC_START + pd.Timedelta(days=70), _lc_env(90.0, 70))
    assert aged.reset_trigger_barrier == [86.0, 87.0]
    assert len(aged.resolve_reset_trigger_levels(_lc_env(90.0, 70))) == 2

# =====================================================================================================================
# T13b — intraday twin and timeline (capability rows for PDE, MC and QUAD_V2)
# =====================================================================================================================
from datetime import time as _time, timedelta, timezone  # noqa: E402

INTRADAY_T0 = datetime(2026, 3, 16)
SHANGHAI = timezone(timedelta(hours=8))


@pytest.fixture(scope="module")
def intraday_sessions():
    from quantark.intraday.session import TradingSession, TradingSessionCalendar
    from quantark.util.calendar import CalendarType, create_calendar

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return cal, TradingSessionCalendar(name="SSE", tz=SHANGHAI, calendar=cal,
                                       sessions=(TradingSession(_time(9, 30), _time(11, 30)),
                                                 TradingSession(_time(13, 0), _time(15, 0))))


def _monthly(cal, t0, months):
    out = []
    for k in range(1, months + 1):
        month = (t0.month - 1 + k) % 12 + 1
        year = t0.year + (t0.month - 1 + k) // 12
        d = datetime(year, month, min(t0.day, 28))
        while not cal.is_business_day(d):
            d += timedelta(days=1)
        out.append(d)
    return out


def dated_n1(cal, months=12, settle_days=0):
    """Monthly knock-outs (103) and knock-ins (75) on the same dates; each knock-in settles ``settle_days`` after."""
    dates = _monthly(cal, INTRADAY_T0, months)

    def settle(d):
        if not settle_days:
            return None
        out = d + timedelta(days=settle_days)
        while not cal.is_business_day(out):
            out += timedelta(days=1)
        return out

    return KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=INTRADAY_T0, exercise_date=dates[-1],
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.12, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=103.0)
                                                                 for d in dates]),
            ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(records=[
                ObservationRecord(observation_date=d, barrier=75.0, settlement_date=settle(d)) for d in dates])),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))


def dated_trigger_ko_reset(cal, months=12, trigger=85.0, triggered=False):
    from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption

    dates = _monthly(cal, INTRADAY_T0, months)
    rec = lambda d, b: ObservationRecord(observation_date=d, barrier=b)   # noqa: E731
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=INTRADAY_T0, exercise_date=dates[-1],
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[rec(d, 103.0) for d in dates]),
            ki_barrier=75.0, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(records=[rec(d, 75.0) for d in dates])),
        post_barrier_config=BarrierConfig(
            ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[rec(d, 95.0) for d in dates])),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False),
        reset_trigger_barrier=trigger, post_trigger_rebate_rate=0.08, triggered_at_valuation=triggered)


def _intraday_request(sessions, product, ts, spot=100.0, **kw):
    from quantark.intraday.profile import VarianceProfile
    from quantark.intraday.request import IntradayValuationRequest

    env = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=ts, spot_quote=SpotQuote(spot, timestamp=ts),
                             vol_surface=FlatVolSurface(0.20), div_yield=FlatDividendYield(0.01))
    return IntradayValuationRequest(product=product, pricing_env=env, session_calendar=sessions,
                                    variance_profile=VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,)),
                                    **kw)


def _n1_intraday_engines():
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
    from quantark.asset.equity.engine.quad.v2 import KITerminationSnowballQuadEngineV2

    return {"pde": KITerminationSnowballPDESolver(), "mc": mc_engine(), "quad_v2": KITerminationSnowballQuadEngineV2()}


@pytest.mark.parametrize("name", ["pde", "mc", "quad_v2"])
def test_intraday_capability_rows_route_n1_to_its_engines(name, intraday_sessions):
    from quantark.intraday.capability import require_capability

    cal, _ = intraday_sessions
    engine = _n1_intraday_engines()[name]
    row = require_capability(dated_n1(cal), engine, monitoring="discrete")
    assert row.status == "supported" and row.product_type is KnockInTerminationSnowballOption


def test_intraday_n1_is_not_served_by_the_plain_snowball_rows(intraday_sessions):
    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.engine.quad.v2 import SnowballQuadEngineV2
    from quantark.execution.errors import CapabilityError
    from quantark.intraday.capability import require_capability

    cal, _ = intraday_sessions
    for engine in (SnowballPDESolver(), SnowballQuadEngineV2()):
        with pytest.raises(CapabilityError, match="no intraday route for KnockInTerminationSnowballOption"):
            require_capability(dated_n1(cal), engine, monitoring="discrete")


def test_intraday_n1_timeline_pays_each_knock_in_at_its_settlement(intraday_sessions):
    from quantark.intraday.events import EventKind, resolve_timeline

    cal, sessions = intraday_sessions
    ts = datetime(2026, 9, 15, 14, 0, tzinfo=SHANGHAI)
    env = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=ts, spot_quote=SpotQuote(100.0),
                             vol_surface=FlatVolSurface(0.2), div_yield=FlatDividendYield(0.01))
    kis = [e for e in resolve_timeline(dated_n1(cal, settle_days=3), sessions, env).events if e.kind is EventKind.KI]
    assert len(kis) == 12
    assert all(e.payment_timestamp.date() > e.timestamp.date() for e in kis)
    same_day = [e for e in resolve_timeline(dated_n1(cal), sessions, env).events if e.kind is EventKind.KI]
    assert all(e.payment_timestamp == e.timestamp for e in same_day)


def test_intraday_n1_twin_carries_the_knock_in_settlements_and_prices_on_quad_v2(intraday_sessions):
    from quantark.asset.equity.engine.quad.v2 import KITerminationSnowballQuadEngineV2
    from quantark.intraday.context import resolve_context
    from quantark.intraday.engines import route_for
    from quantark.intraday.events import EventKind
    from quantark.intraday.fixings import Fixing

    cal, sessions = intraday_sessions
    product = dated_n1(cal, settle_days=3)
    ts = datetime(2026, 9, 15, 14, 0, tzinfo=SHANGHAI)
    probe = resolve_context(_intraday_request(sessions, product, datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    past = [e for e in probe.timeline.events if e.kind is not EventKind.TERMINAL and e.timestamp < ts]
    fixings = tuple(Fixing(t, 100.0) for t in sorted({e.timestamp for e in past}))
    ctx = resolve_context(_intraday_request(sessions, product, ts, fixings=fixings))
    twin = ctx.numerical.product
    assert type(twin) is KnockInTerminationSnowballOption and not ctx.numerical.terminated
    records = twin.barrier_config.ki_observation_schedule.records
    assert records and all(r.settlement_time > r.observation_time for r in records)
    engine = KITerminationSnowballQuadEngineV2()
    out = route_for(ctx, engine).price(ctx, engine)
    direct = KITerminationSnowballQuadEngineV2().price(twin, ctx.pricing_env,
                                                       lifecycle_state=ctx.numerical.lifecycle_state,
                                                       event_phase="before")
    assert out.contingent_pv == pytest.approx(direct, abs=1e-12)


@pytest.mark.parametrize("name", ["pde", "mc"])
def test_intraday_n1_prices_on_pde_and_mc_routes(name, intraday_sessions):
    from quantark.intraday.context import resolve_context
    from quantark.intraday.engines import route_for

    cal, sessions = intraday_sessions
    ctx = resolve_context(_intraday_request(sessions, dated_n1(cal), datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    engine = _n1_intraday_engines()[name]
    out = route_for(ctx, engine).price(ctx, engine)
    assert np.isfinite(out.contingent_pv) and out.method != "terminated"


def test_intraday_n1_knock_in_fixing_terminates_and_books_the_settlement(intraday_sessions):
    from quantark.intraday.context import resolve_context
    from quantark.intraday.events import EventKind
    from quantark.intraday.fixings import Fixing

    cal, sessions = intraday_sessions
    product = dated_n1(cal, settle_days=3)
    probe = resolve_context(_intraday_request(sessions, product, datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    first_ki = min(e.timestamp for e in probe.timeline.events if e.kind is EventKind.KI)
    ts = first_ki + timedelta(hours=1)                     # after the close, before the settlement
    ctx = resolve_context(_intraday_request(sessions, product, ts, spot=70.0, fixings=(Fixing(first_ki, 70.0),)))
    assert ctx.numerical.terminated
    expected = product.get_knock_in_settlement(70.0, None)
    assert [(cid, amount) for cid, amount, _ in ctx.numerical.pending_cashflows] == [("knock-in:0", expected)]


def test_intraday_n1_decided_at_maturity_pays_the_knock_in_settlement(intraday_sessions):
    from quantark.intraday.context import resolve_context
    from quantark.intraday.engines import route_for
    from quantark.intraday.events import EventKind
    from quantark.intraday.fixings import Fixing

    cal, sessions = intraday_sessions
    product = dated_n1(cal)
    probe = resolve_context(_intraday_request(sessions, product, datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    instants = sorted({e.timestamp for e in probe.timeline.events if e.kind is not EventKind.TERMINAL})
    last = instants[-1]
    ctx = resolve_context(_intraday_request(sessions, product, last, spot=70.0,
                                            fixings=tuple(Fixing(t, 100.0) for t in instants[:-1])))
    assert ctx.numerical.maturity_tau == 0.0
    for engine in _n1_intraday_engines().values():
        out = route_for(ctx, engine).price(ctx, engine)
        assert out.method == "decided_at_valuation"
        assert out.contingent_pv == pytest.approx(product.get_knock_in_settlement(70.0, None), abs=1e-9)


def test_intraday_n1_has_no_value_surface(intraday_sessions):
    from quantark.asset.equity.engine.pde import KITerminationSnowballPDESolver
    from quantark.intraday.surface import prepare_surface

    cal, sessions = intraday_sessions
    plan = prepare_surface(KITerminationSnowballPDESolver(),
                           _intraday_request(sessions, dated_n1(cal), datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    assert not plan.covered and "knock-in ends the note" in plan.reason


def test_intraday_triggered_ko_reset_has_no_value_surface_and_does_not_raise(intraday_sessions):
    """``prepare_surface`` never raises for an uncovered position: a KO-reset with a reset trigger has no
    value-surface state slab on the PDE engine, so the plan is uncovered with a reason (final review)."""
    from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver
    from quantark.intraday.surface import prepare_surface

    cal, sessions = intraday_sessions
    plan = prepare_surface(KOResetSnowballPDESolver(), _intraday_request(
        sessions, dated_trigger_ko_reset(cal), datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    assert not plan.covered and "trigger" in plan.reason


def test_intraday_triggered_ko_reset_twin_carries_the_trigger_state(intraday_sessions):
    from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2
    from quantark.asset.equity.lifecycle import AutocallableLifecycleState, ValuationPoint
    from quantark.intraday.context import resolve_context
    from quantark.intraday.engines import route_for

    cal, sessions = intraday_sessions
    ts = datetime(2026, 9, 15, 14, 0, tzinfo=SHANGHAI)
    product = dated_trigger_ko_reset(cal, trigger=[85.0 + 0.1 * i for i in range(12)])
    engine = KOResetSnowballQuadEngineV2()
    prices = {}
    for triggered in (False, True):
        state = AutocallableLifecycleState(valuation_point=ValuationPoint(date=datetime(2026, 9, 14)))
        if triggered:
            state.mark_triggered()
        ctx = resolve_context(_intraday_request(sessions, product, ts, lifecycle_state=state))
        twin = ctx.numerical.product
        assert twin.triggered_at_valuation is triggered
        n_ki = len(twin.barrier_config.ki_observation_schedule.records)
        assert twin.reset_trigger_barrier == product.reset_trigger_barrier[-n_ki:]
        prices[triggered] = route_for(ctx, engine).price(ctx, engine).contingent_pv
        assert prices[triggered] == pytest.approx(
            KOResetSnowballQuadEngineV2().price(twin, ctx.pricing_env, lifecycle_state=ctx.numerical.lifecycle_state),
            abs=1e-12)
    assert prices[False] != prices[True]


def test_intraday_contract_carried_trigger_seeds_the_reconstructed_state(intraday_sessions):
    from quantark.intraday.context import resolve_context

    cal, sessions = intraday_sessions
    ctx = resolve_context(_intraday_request(sessions, dated_trigger_ko_reset(cal, triggered=True),
                                            datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    assert ctx.numerical.lifecycle_state.triggered and ctx.numerical.product.triggered_at_valuation


def test_intraday_triggered_ko_reset_decided_at_maturity_pays_the_post_trigger_rebate(intraday_sessions):
    from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2
    from quantark.asset.equity.lifecycle import AutocallableLifecycleState, ValuationPoint
    from quantark.intraday.context import resolve_context
    from quantark.intraday.engines import route_for
    from quantark.intraday.events import EventKind

    cal, sessions = intraday_sessions
    product = dated_trigger_ko_reset(cal)
    probe = resolve_context(_intraday_request(sessions, product, datetime(2026, 3, 17, 10, 0, tzinfo=SHANGHAI)))
    last = max(e.timestamp for e in probe.timeline.events if e.kind is not EventKind.TERMINAL)
    state = AutocallableLifecycleState(valuation_point=ValuationPoint(date=last.replace(tzinfo=None) - timedelta(days=1)))
    state.mark_triggered()
    ctx = resolve_context(_intraday_request(sessions, product, last, spot=90.0, lifecycle_state=state))
    engine = KOResetSnowballQuadEngineV2()
    out = route_for(ctx, engine).price(ctx, engine)
    assert out.method == "decided_at_valuation"
    twin = ctx.numerical.product
    assert out.contingent_pv == pytest.approx(twin.get_maturity_payoff_v0_triggered(90.0, ctx.pricing_env), abs=1e-9)

# =====================================================================================================================
# T13b — backtest replay config validation
# =====================================================================================================================
RP_START = datetime(2026, 3, 16)
RP_KI_DAY = 40


def _replay_n1():
    return KnockInTerminationSnowballOption(
        initial_price=100.0, strike=100.0, maturity=90 * DAY, contract_multiplier=1_000.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=_days_schedule((30, 60, 90), 103.0), ki_barrier=75.0,
                                     ki_observation_type=ObservationType.DISCRETE,
                                     ki_observation_schedule=_days_schedule((20, RP_KI_DAY, 90), 75.0)),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False), accrual_config=AccrualConfig())


def _replay_config(product, legs, *, days, spots):
    from quantark.backtest.replay import (AutocallableEngineConfig, AutocallableMarketDataSet, HedgeSpec,
                                          ReplayBacktestConfig, ReplayProduct)

    dates = [pd.Timestamp(RP_START) + pd.Timedelta(days=d) for d in days]
    n = len(dates)
    futures = pd.DataFrame({"date": dates, "contract": ["FAR"] * n, "futures_price": spots,
                            "expiry_date": [pd.Timestamp("2030-01-01")] * n, "multiplier": [1.0] * n})
    market = AutocallableMarketDataSet.from_dataframes(
        spot_data=pd.DataFrame({"date": dates, "spot": spots}),
        vol_data=pd.DataFrame({"date": dates, "volatility": [0.2] * n}),
        rate_data=pd.DataFrame({"date": dates, "rate": [0.03] * n}), futures_data=futures)
    engine_kwargs = dict(pricing_engine_type=EngineType.QUADRATURE)
    return ReplayBacktestConfig(
        products=[ReplayProduct(product=product, quantity=1.0, position_id=0, has_lifecycle=True,
                                cash_legs=legs)],
        market_data=market, hedge=HedgeSpec(kind="spot"),
        engine_config=AutocallableEngineConfig(**engine_kwargs), fixed_dividend_yield=0.01,
        calculate_surfaces=False, calculate_event_probabilities=False, terminate_on_lifecycle_end=True,
        trade_value=bool(legs))


def test_replay_books_n1_cash_legs_at_the_knock_in_termination():
    """The replay accepts cash legs on N1 (a booking rule exists: ``RealizedOutcome.ki_termination``): the knock-in
    on day 40 ends the note, the knocked-in leg pays at the termination's settlement, the knock-out leg never pays,
    and the run is labelled ``ki_termination``."""
    from quantark.backtest.replay import ReplayBacktestEngine

    legs = [DeterministicLeg(direction=LegDirection.BUYER_PAYS, amount=250.0, payment_time=10 * DAY),
            FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=1_000.0,
                           trigger=PaymentTrigger.AT_MATURITY_WITH_KI),
            FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=700.0, trigger=PaymentTrigger.AT_KO)]
    days = [0, 5, 10, 20, 30, RP_KI_DAY, 45]
    spots = [100.0, 100.0, 100.0, 90.0, 100.0, 70.0, 70.0]
    engine = ReplayBacktestEngine(_replay_config(_replay_n1(), legs, days=days, spots=spots))
    results = engine.run()
    states = results.states_df().set_index("date")
    assert not states.loc[pd.Timestamp(RP_START) + pd.Timedelta(days=RP_KI_DAY), "alive"]
    assert engine.leg_paid_cash == pytest.approx(-250.0 + 1_000.0, rel=1e-13)
    assert results.get_summary()["termination_reason"] == "ki_termination"


# =====================================================================================================================
# T13b — RFQ registry (builder + quoteable ko_rate / ko_barrier / ki_barrier, N4's reset_trigger_barrier)
# =====================================================================================================================
RFQ_MARKET = {"valuation_date": datetime(2024, 1, 1), "spot": 100.0, "volatility": 0.20, "rate": 0.03, "q": 0.01}


def _rfq_n1_kwargs(ko_rate=0.10):
    return {
        "initial_price": 100.0, "strike": 100.0, "maturity": 1.0, "contract_multiplier": 1.0,
        "barrier_config": {"ko_barrier": 103.0, "ko_rate": ko_rate, "ko_observation_type": ObservationType.DISCRETE,
                           "ko_observation_dates": [0.25, 0.5, 0.75, 1.0], "ki_barrier": 75.0,
                           "ki_observation_type": ObservationType.DISCRETE,
                           "ki_observation_dates": [0.25, 0.5, 0.75, 1.0]},
        "payoff_config": {"rebate_rate": 0.0, "include_principal": True},
    }


def _rfq_trigger_kwargs(trigger=85.0):
    obs = [0.25, 0.5, 0.75, 1.0]
    return {
        "initial_price": 100.0, "strike": 100.0, "maturity": 1.0, "contract_multiplier": 1.0,
        "barrier_config": {"ko_barrier": 103.0, "ko_rate": 0.15, "ko_observation_type": ObservationType.DISCRETE,
                           "ko_observation_dates": obs, "ki_barrier": 75.0,
                           "ki_observation_type": ObservationType.DISCRETE, "ki_observation_dates": obs},
        "post_barrier_config": {"ko_barrier": 95.0, "ko_rate": 0.03, "ko_observation_type": ObservationType.DISCRETE,
                                "ko_observation_dates": obs},
        "payoff_config": {"rebate_rate": 0.05, "include_principal": True},
        "reset_trigger_barrier": trigger, "post_trigger_rebate_rate": 0.08,
    }


def test_rfq_builds_n1_and_the_triggered_ko_reset_from_term_sheets():
    from quantark.rfq.registry import PRODUCT_BUILDERS

    for name in ("KnockInTerminationSnowballOption", "knock_in_termination_snowball_option",
                 "ki_termination_snowball_option"):
        assert type(PRODUCT_BUILDERS.build(name, _rfq_n1_kwargs())) is KnockInTerminationSnowballOption
    trig = PRODUCT_BUILDERS.build("ko_reset_snowball_option", _rfq_trigger_kwargs())
    assert trig.has_reset_trigger and trig.reset_trigger_barrier == 85.0


def test_rfq_registers_the_n1_quad_engine():
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine
    from quantark.rfq import RFQEngineSpec
    from quantark.rfq.registry import ENGINE_BUILDERS

    engine = ENGINE_BUILDERS.build(RFQEngineSpec(engine_name="ki_termination_snowball_quad_engine",
                                                 params_type="quad_params", params_kwargs={"grid_points": 201}))
    assert type(engine) is KITerminationSnowballQuadEngine


@pytest.mark.parametrize("field, value", [("barrier_config.ko_rate", 0.2), ("barrier_config.ko_barrier", 104.0),
                                          ("barrier_config.ki_barrier", 70.0)])
def test_rfq_n1_quoteable_fields_keep_the_n1_type(field, value):
    from quantark.rfq import RFQUnknownSpec
    from quantark.rfq.registry import PRODUCT_BUILDERS, resolve_unknown_adapter

    product = PRODUCT_BUILDERS.build("ki_termination_snowball_option", _rfq_n1_kwargs())
    adapter = resolve_unknown_adapter(RFQUnknownSpec(field_path=field, lower_bound=0.0, upper_bound=1.0), product,
                                      flat_env())
    adapter.set_value(product, flat_env(), value)
    assert type(product) is KnockInTerminationSnowballOption
    assert adapter.get_value(product, flat_env()) == pytest.approx(value)


def test_rfq_solves_the_n1_fair_ko_rate():
    from quantark.asset.equity.engine.quad.v1 import KITerminationSnowballQuadEngine
    from quantark.asset.equity.param import QuadParams
    from quantark.rfq import (RFQEngineSpec, RFQInputMode, RFQRequest, RFQTarget, RFQTargetLabel, RFQTermsheetInput,
                              RFQUnknownSpec, quote_rfq)
    from quantark.rfq.registry import PRODUCT_BUILDERS

    env = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=datetime(2024, 1, 1),
                             spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.20),
                             div_yield=FlatDividendYield(0.01))
    target = KITerminationSnowballQuadEngine(QuadParams(grid_points=201)).price(
        PRODUCT_BUILDERS.build("ki_termination_snowball_option", _rfq_n1_kwargs(ko_rate=0.15)), env)
    quote = quote_rfq(RFQRequest(
        input_mode=RFQInputMode.TERMSHEET,
        termsheet_input=RFQTermsheetInput(
            product_type="ki_termination_snowball_option", product_kwargs=_rfq_n1_kwargs(), market_kwargs=RFQ_MARKET,
            engine_spec=RFQEngineSpec(engine_name="ki_termination_snowball_quad_engine", params_type="quad_params",
                                      params_kwargs={"grid_points": 201})),
        unknown=RFQUnknownSpec(field_path="ko_rate", lower_bound=0.05, upper_bound=0.30),
        target=RFQTarget(label=RFQTargetLabel.REOFFER, value=target)))
    assert quote.solved_value == pytest.approx(0.15, abs=1e-6)


def test_rfq_quotes_the_reset_trigger_barrier():
    from quantark.rfq import RFQUnknownSpec
    from quantark.rfq.registry import PRODUCT_BUILDERS, resolve_unknown_adapter
    from quantark.util.exceptions import ValidationError

    spec = RFQUnknownSpec(field_path="reset_trigger_barrier", lower_bound=76.0, upper_bound=100.0)
    product = PRODUCT_BUILDERS.build("ko_reset_snowball_option", _rfq_trigger_kwargs())
    adapter = resolve_unknown_adapter(spec, product, flat_env())
    assert adapter.get_value(product, flat_env()) == 85.0
    adapter.set_value(product, flat_env(), 90.0)
    assert product.reset_trigger_barrier == 90.0
    with pytest.raises(ValidationError, match="below every knock-out level"):
        adapter.set_value(product, flat_env(), 104.0)
    plain_kwargs = _rfq_trigger_kwargs(trigger=None)
    plain_kwargs.pop("post_trigger_rebate_rate")
    plain = PRODUCT_BUILDERS.build("ko_reset_snowball_option", plain_kwargs)
    with pytest.raises(ValidationError, match="books no separate reset trigger"):
        resolve_unknown_adapter(spec, plain, flat_env()).get_value(plain, flat_env())
    with pytest.raises(ValidationError, match="not supported"):
        resolve_unknown_adapter(spec, PRODUCT_BUILDERS.build("ki_termination_snowball_option", _rfq_n1_kwargs()),
                                flat_env())

# =====================================================================================================================
# T13b — cash-leg folding (N1 TOTAL, DRILLDOWN refused; a triggered KO-reset refused with CapabilityError, A14)
# =====================================================================================================================
from quantark.cashleg import (DeterministicLeg, FixedPayoffLeg, FoldMode, LegDirection,  # noqa: E402
                              PaymentTrigger)
from quantark.cashleg.event_distribution import EventType  # noqa: E402
from quantark.cashleg.folding import _event_structure, fold_cash_legs, folded_trade_value  # noqa: E402
from quantark.execution.errors import CapabilityError  # noqa: E402


def _n1_legs():
    return [DeterministicLeg(direction=LegDirection.BUYER_PAYS, amount=50.0, payment_time=0.1, name="premium"),
            FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=70.0,
                           trigger=PaymentTrigger.AT_MATURITY_WITH_KI, name="ki-cash"),
            FixedPayoffLeg(direction=LegDirection.BUYER_RECEIVES, amount=30.0, trigger=PaymentTrigger.AT_KO,
                           name="ko-cash")]


@pytest.mark.parametrize("name", ["pde", "quad_v1", "quad_v2", "mc"])
def test_n1_total_fold_is_the_engines_event_route(name):
    engine = n1_engines()[name]
    product, env = n1_reference(), reference_env(MARKET)
    legs = _n1_legs()
    value = folded_trade_value(engine, product, env, legs, quantity=3.0, unit_notional=100.0, mode=FoldMode.TOTAL)
    result = engine.price_with_events(product, env)
    expected = 3.0 * result.npv + sum(leg.value(result.event_distribution, env, 100.0) for leg in legs)
    assert value.total == pytest.approx(expected, rel=1e-12, abs=1e-12)
    # the knocked-in leg pays with each knock-in record's own settlement (item 6), not one scalar date
    dist = result.event_distribution
    pay = np.asarray(dist.payment_times_for(EventType.MATURITY_WITH_KI))
    assert pay.size > 1 and np.unique(pay).size > 1


def test_n1_drilldown_fold_is_refused_with_a_reason():
    with pytest.raises(CapabilityError, match="DRILLDOWN.*folds TOTAL only"):
        folded_trade_value(n1_engines()["quad_v1"], n1_reference(), reference_env(MARKET), _n1_legs(),
                           quantity=1.0, unit_notional=100.0, mode=FoldMode.DRILLDOWN)


def test_n1_has_no_overlay_structure():
    with pytest.raises(CapabilityError, match="knock-in termination"):
        _event_structure(n1_reference(), reference_env(MARKET))
    with pytest.raises(CapabilityError, match="knock-in termination"):
        fold_cash_legs(_n1_legs(), n1_reference(), reference_env(MARKET), quantity=1.0, unit_notional=100.0)


@pytest.mark.parametrize("mode", [FoldMode.TOTAL, FoldMode.DRILLDOWN])
@pytest.mark.parametrize("name", ["pde", "quad_v1", "quad_v2", "mc"])
def test_ko_reset_with_a_trigger_refuses_both_fold_modes(mode, name):
    with pytest.raises(CapabilityError, match="trigger"):
        folded_trade_value(ko_reset_engines()[name], trigger_reference(), reference_env(MARKET), _n1_legs(),
                           quantity=1.0, unit_notional=100.0, mode=mode)
    with pytest.raises(CapabilityError, match="trigger"):
        _event_structure(trigger_reference(), reference_env(MARKET))


def test_untriggered_ko_reset_still_folds_total():
    product = ko_reset_trigger(TRIGGER_CONTRACT, MARKET, reset_trigger_barrier=None, post_trigger_rebate_rate=None)
    env = reference_env(MARKET)
    structure = _event_structure(product, env)
    assert len(structure.ko) > 0
    value = folded_trade_value(ko_reset_engines()["quad_v1"], product, env, _n1_legs()[:1], quantity=1.0,
                               unit_notional=100.0, mode=FoldMode.TOTAL)
    assert np.isfinite(value.total)


def test_n1_cash_legs_book_the_knock_in_termination():
    """A realized knock-in termination books each leg as the event route values it on that path: the knocked-in
    amount at the termination's own settlement, nothing on the knock-out leg, accruals truncated there."""
    from quantark.cashleg.booking import OutcomeKind, RealizedOutcome, _termination_flows

    outcome = RealizedOutcome.ki_termination(0.3, 0.31, maturity_settlement_time=1.0)
    assert outcome.kind is OutcomeKind.KI_TERMINATION and outcome.knocked_in
    premium, ki_cash, ko_cash = _n1_legs()
    assert _termination_flows(ki_cash, outcome, 100.0) == [(0, ki_cash.sign() * 70.0, 0.31)]
    assert _termination_flows(ko_cash, outcome, 100.0) == []
