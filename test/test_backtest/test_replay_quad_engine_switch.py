"""Replay QUADRATURE builds QUAD V2 by default; QUAD V1 by the explicit ``quad_engine`` switch (0.18.2, #4 option B).

Spec 2026-11-30 follow-ups D2 (config shape, mismatch checked where the engine is built), D3 (route per product),
D4 (a V2 refusal fails closed naming the switch; never a silent engine swap), AC1 / AC3.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.quad.engine_switch import (
    QUAD_V1_SWITCH_HINT,
    is_quad_v2_refusal,
    quad_v2_refusal_hint,
)
from quantark.asset.equity.engine.quad.v1.european import EuropeanQuadEngine
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.engine.quad.v2 import (
    KOResetSnowballQuadEngineV2,
    PhoenixQuadEngineV2,
    SnowballQuadEngineV2,
)
from quantark.asset.equity.engine.event_stats import StatisticsRefused
from quantark.asset.equity.param import MCParams, QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig, PayoffConfig
from quantark.backtest.replay import (
    AutocallableEngineConfig,
    HedgeSpec,
    ReplayBacktestConfig,
    ReplayBacktestEngine,
    ReplayProduct,
)
from quantark.backtest.replay.engine_factory import (
    create_autocallable_engine,
    create_event_stats_engine,
    create_pricing_engine,
    create_surface_engine,
)
from quantark.backtest.simulation.pricing.repricing import engine_fingerprint
from quantark.backtest.transaction_costs import ZeroCostModel
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import EngineType
from quantark.util.enum.option_enums import OptionType
from quantark.util.exceptions import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden.replay_golden import fixtures  # noqa: E402
from lifecycle_ko_reset.test_tracker_rules import kr  # noqa: E402

HINT = "quad_engine='v1'"


def _snowball():
    return fixtures._snowball_product()


def _phoenix():
    return create_standard_phoenix(
        initial_price=100.0, strike=100.0, maturity=0.25, ko_barrier=103.0, ki_barrier=75.0, coupon_barrier=95.0,
        ko_rate=0.02, coupon_rate=0.01, num_observations=2, ko_observation_dates=[0.125, 0.25],
        ki_observation_type=ObservationType.DISCRETE, ki_continuous=False, ki_observation_dates=[0.125, 0.25])


def _european():
    return EuropeanVanillaOption(strike=100.0, maturity=0.25, option_type=OptionType.CALL)


def _quad(**kwargs):
    return AutocallableEngineConfig(pricing_engine_type=EngineType.QUADRATURE, **kwargs)


def _build(product, config):
    return create_autocallable_engine(product=product, engine_type=EngineType.QUADRATURE, config=config)


# --------------------------------------------------------------------------- AC1: the factory route (D3)


@pytest.mark.parametrize("make, v2_cls, v1_cls", [
    (_snowball, SnowballQuadEngineV2, SnowballQuadEngine),
    (_phoenix, PhoenixQuadEngineV2, PhoenixQuadEngine),
    (kr, KOResetSnowballQuadEngineV2, KOResetSnowballQuadEngine),
], ids=["snowball", "phoenix", "ko_reset"])
def test_quadrature_builds_v2_by_default_and_v1_by_the_switch(make, v2_cls, v1_cls):
    default = _build(make(), _quad())
    assert type(default) is v2_cls
    assert default.params == QuadV2Params()
    v1 = _build(make(), _quad(quad_engine="v1"))
    assert type(v1) is v1_cls
    assert v1.params == QuadParams()


def test_the_switch_carries_each_engines_own_params():
    v2_params = QuadV2Params(order=6, cells_per_sd=3.0)
    assert _build(_snowball(), _quad(quad_v2_params=v2_params)).params == v2_params
    v1_params = QuadParams(grid_points=201)
    assert _build(_snowball(), _quad(quad_engine="v1", quad_params=v1_params)).params == v1_params


@pytest.mark.parametrize("quad_engine", ["v2", "v1"])
def test_european_stays_on_the_v1_european_engine_with_quad_params(quad_engine):
    params = QuadParams(grid_points=201)
    engine = _build(_european(), _quad(quad_engine=quad_engine, quad_params=params))
    assert type(engine) is EuropeanQuadEngine
    assert engine.params == params


def test_v2_with_quad_params_refuses_naming_the_switch():
    with pytest.raises(ValidationError, match=r"quad_engine='v1'"):
        _build(_snowball(), _quad(quad_params=QuadParams()))


def test_v1_with_quad_v2_params_refuses_naming_the_switch():
    with pytest.raises(ValidationError, match=r"quad_engine='v1'.*quad_v2_params|quad_v2_params.*quad_engine='v1'"):
        _build(_snowball(), _quad(quad_engine="v1", quad_v2_params=QuadV2Params()))


def test_a_mutated_config_is_checked_where_the_engine_is_built():
    config = _quad()
    config.quad_params = QuadParams()
    with pytest.raises(ValidationError, match="quad_engine"):
        create_pricing_engine(_snowball(), config)
    config = _quad(quad_engine="v1")
    config.quad_v2_params = QuadV2Params()
    with pytest.raises(ValidationError, match="quad_engine"):
        create_pricing_engine(_snowball(), config)


@pytest.mark.parametrize("kwargs, match", [
    (dict(quad_engine="v3"), "quad_engine"),
    (dict(quad_v2_params=QuadParams()), "quad_v2_params"),
    (dict(quad_engine="v1", quad_params=QuadV2Params()), "quad_params"),
])
def test_the_config_validates_the_switch_fields(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        _quad(**kwargs)


def test_surface_and_event_stats_routes_follow_the_switch():
    mc = AutocallableEngineConfig(pricing_engine_type=EngineType.MONTE_CARLO)
    assert type(create_surface_engine(_snowball(), mc)) is SnowballQuadEngineV2
    mc_v1 = AutocallableEngineConfig(pricing_engine_type=EngineType.MONTE_CARLO, quad_engine="v1")
    assert type(create_surface_engine(_snowball(), mc_v1)) is SnowballQuadEngine
    assert type(create_event_stats_engine(_snowball(), _quad())) is SnowballQuadEngineV2
    assert type(create_event_stats_engine(_snowball(), _quad(quad_engine="v1"))) is SnowballQuadEngine
    mc_with_v1_params = AutocallableEngineConfig(pricing_engine_type=EngineType.MONTE_CARLO,
                                                 quad_params=QuadParams())
    with pytest.raises(ValidationError, match="quad_engine"):
        create_surface_engine(_snowball(), mc_with_v1_params)


def test_bump_overrides_land_on_the_v2_engine():
    engine = create_pricing_engine(_snowball(), _quad(), delta_bump_size=0.02, gamma_bump_size=0.03)
    assert type(engine) is SnowballQuadEngineV2
    bumps = engine.params.get_effective_bump_config()
    assert (bumps.spot_bump, bumps.gamma_spot_bump) == (0.02, 0.03)


def test_simulation_fingerprints_differ_between_v1_and_v2():
    v2 = engine_fingerprint(_quad(), None, None)
    v1 = engine_fingerprint(_quad(quad_engine="v1"), None, None)
    tuned = engine_fingerprint(_quad(quad_v2_params=QuadV2Params(order=6)), None, None)
    assert len({v2, v1, tuned}) == 3


# --------------------------------------------------------------------------- D4: the refusal hint


class _Refusing(SnowballQuadEngineV2):
    def price(self, product, pricing_env, **kwargs):
        raise ValidationError("outside coverage")


def test_the_hint_wraps_a_v2_validation_error_once():
    engine = _Refusing()
    with pytest.raises(ValidationError) as info:
        with quad_v2_refusal_hint(engine):
            with quad_v2_refusal_hint(engine):
                engine.price(None, None)
    message = str(info.value)
    assert message == f"outside coverage [{QUAD_V1_SWITCH_HINT}]"
    assert message.count(HINT) == 1
    assert is_quad_v2_refusal(info.value)
    assert isinstance(info.value.__cause__, ValidationError)


def test_the_hint_covers_a_v2_coverage_limit_raised_as_not_implemented():
    """D4a: V2's NotImplementedError refusals (coverage limits) get the same hint, re-raised as ValidationError."""
    with pytest.raises(ValidationError) as info:
        with quad_v2_refusal_hint(SnowballQuadEngineV2()):
            raise NotImplementedError("QUAD V2 requires strike-independent deterministic volatility")
    assert str(info.value) == f"QUAD V2 requires strike-independent deterministic volatility [{QUAD_V1_SWITCH_HINT}]"
    assert is_quad_v2_refusal(info.value) and isinstance(info.value.__cause__, NotImplementedError)


def test_the_hint_leaves_other_engines_and_other_errors_alone():
    with pytest.raises(ValidationError) as info:
        with quad_v2_refusal_hint(SnowballQuadEngine()):
            raise ValidationError("v1 refusal")
    assert HINT not in str(info.value) and not is_quad_v2_refusal(info.value)
    with pytest.raises(NotImplementedError):
        with quad_v2_refusal_hint(SnowballQuadEngine()):
            raise NotImplementedError("v1 limit")
    with pytest.raises(StatisticsRefused):
        with quad_v2_refusal_hint(SnowballQuadEngineV2()):
            raise StatisticsRefused("not natively")
    with pytest.raises(RuntimeError):
        with quad_v2_refusal_hint(SnowballQuadEngineV2()):
            raise RuntimeError("boom")


def test_a_continuous_ki_snowball_replays_on_v2_by_default():
    """With the replay's params carry (T5a) the standard continuous-KI snowball prices on QUAD V2."""
    from test_backtest.test_book_backtest import _single_config, _synthetic_market
    from quantark.backtest.replay import AutocallableBacktestEngine

    config = _single_config(_synthetic_market(end="2024-01-12"))
    engine = AutocallableBacktestEngine(config)
    assert type(engine._inner._pricing_engines[0]) is SnowballQuadEngineV2
    states = engine.run().states_df
    assert len(states) and np.isfinite(states["product_mtm"]).all()


# --------------------------------------------------------------------------- AC3: a contract V2 refuses


def _ko_pair():
    """A dated KO-reset on the replay fixture's calendar (2024-01-02 .. 06) whose schedule 1 holds two knock-out records
    on 2024-01-04 (103 at 15%, then a step-down to 100 at 10%): QUAD V2 refuses it ("multiple observations of one kind
    share a canonical time", the same-instant KO-reset pair V2 does not support), QUAD V1 prices it."""
    rec = lambda d, b, r=None: ObservationRecord(observation_date=d, barrier=b, return_rate=r)  # noqa: E731
    jan = lambda d: datetime(2024, 1, d)  # noqa: E731
    product = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=None, initial_date=jan(2), exercise_date=jan(12),
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(
                records=[rec(jan(4), 103.0), rec(jan(4), 100.0, 0.10), rec(jan(8), 103.0)]),
            ki_barrier=90.0, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ObservationSchedule(records=[rec(jan(3), 90.0), rec(jan(8), 90.0)])),
        post_barrier_config=BarrierConfig(
            ko_barrier=95.0, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ObservationSchedule(records=[rec(jan(10), 95.0), rec(jan(11), 95.0)])),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))
    product.validate()
    return product


def _replay(product, engine_config, **overrides):
    kwargs = dict(
        products=[ReplayProduct(product=product, quantity=-1.0, position_id=1, has_lifecycle=True)],
        market_data=fixtures._market_data(), hedge=HedgeSpec(kind="futures", multiplier=300.0),
        engine_config=engine_config, transaction_cost_model=ZeroCostModel(), calculate_surfaces=False,
        calculate_event_probabilities=False, terminate_on_lifecycle_end=False,
    )
    kwargs.update(overrides)
    return ReplayBacktestEngine(ReplayBacktestConfig(**kwargs))


def test_ac3_the_pair_is_a_v2_refusal_and_a_v1_price():
    product = _ko_pair()
    with pytest.raises(ValidationError, match="share a canonical time"):
        KOResetSnowballQuadEngineV2().price(product, fixtures_env())
    assert np.isfinite(KOResetSnowballQuadEngine().price(product, fixtures_env()))


def fixtures_env():
    from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment

    return PricingEnvironment(spot_quote=SpotQuote(100.0), vol_surface=FlatVolSurface(0.22),
                              rate_curve=FlatRateCurve(0.02), valuation_date=pd.Timestamp("2024-01-02").to_pydatetime())


def test_ac3_a_default_replay_of_the_pair_fails_closed_naming_the_switch():
    with pytest.raises(ValidationError, match=r"share a canonical time.*quad_engine='v1'") as info:
        _replay(_ko_pair(), _quad()).run()
    assert is_quad_v2_refusal(info.value)


def test_ac3_the_surface_grid_fails_closed_too_never_a_nan_row():
    """MC prices the pair; the surface grid runs on the QUAD surface engine (V2 by default): the V2 refusal stops the
    replay with the hint instead of becoming NaN surface rows."""
    config = AutocallableEngineConfig(pricing_engine_type=EngineType.MONTE_CARLO,
                                      mc_params=MCParams(num_paths=512, seed=3))
    engine = _replay(_ko_pair(), config, calculate_surfaces=True)
    assert isinstance(engine._pricing_engines[0], SnowballMCEngine)
    assert type(engine._replays[0].surface_engine) is KOResetSnowballQuadEngineV2
    with pytest.raises(ValidationError, match=r"quad_engine='v1'"):
        engine.run()
    assert engine._surfaces == []


def test_ac3_the_quadrature_surface_grid_fails_closed():
    with pytest.raises(ValidationError, match=r"quad_engine='v1'"):
        _replay(_ko_pair(), _quad(), calculate_surfaces=True).run()


@pytest.mark.parametrize("surfaces", [False, True])
def test_ac3_the_same_pair_replays_on_v1(surfaces):
    # event statistics stay off: QUAD V1's KO-reset statistics refuse a pair on one DATE ("ObservationTable.times has
    # duplicate rows", unchanged by 0.18.2); its price and Greeks are what the replay needs
    results = _replay(_ko_pair(), _quad(quad_engine="v1"), calculate_surfaces=surfaces).run()
    states = results.states_df() if callable(results.states_df) else results.states_df
    assert np.isfinite(states["product_mtm"]).all()
    if surfaces:
        frame = results.surfaces_df() if callable(results.surfaces_df) else results.surfaces_df
        assert len(frame) and np.isfinite(frame["price"]).all()


def test_ac3_a_clock_refusal_carries_no_hint():
    """A non-V2 ValidationError (the replay's own business-day check) is never given the V1 hint."""
    from test_backtest.test_replay_trading_clock import SSE, _book, _clock, _engine_config, _market, dated_snowball

    days = [datetime(2026, 1, 9), datetime(2026, 1, 10), datetime(2026, 1, 12)]   # Fri, SAT, Mon
    config = _engine_config("quad", _clock())
    assert config.quad_engine == "v2"
    engine = ReplayBacktestEngine(_book([(dated_snowball(SSE, days[0]), -1.0)], _market(days), config,
                                        calculate_event_probabilities=False))
    assert type(engine._pricing_engines[0]) is SnowballQuadEngineV2
    with pytest.raises(ValidationError, match="business day") as info:
        engine.run()
    assert HINT not in str(info.value) and not is_quad_v2_refusal(info.value)


# --------------------------------------------------------------------------- the dashboard snapshot loop (D4)


def _pair_mc_results():
    from quantark.backtest.replay import AutocallableBacktestConfig, AutocallableBacktestEngine

    config = AutocallableBacktestConfig(
        product=_ko_pair(), market_data=fixtures._market_data(),
        engine_config=AutocallableEngineConfig(pricing_engine_type=EngineType.MONTE_CARLO,
                                               mc_params=MCParams(num_paths=512, seed=3)),
        transaction_cost_model=ZeroCostModel(), product_quantity=-1.0, calculate_surfaces=False,
        calculate_event_probabilities=False, terminate_on_lifecycle_end=False)
    return AutocallableBacktestEngine(config).run()


def test_a_v2_refusal_in_the_dashboard_snapshots_fails_closed():
    from quantark.asset.equity.report.surfaces import GridSpec
    from quantark.backtest.replay.dashboard import AutocallableBacktestDashboard, AutocallableDashboardConfig

    results = _pair_mc_results()
    dashboard = AutocallableBacktestDashboard(results, AutocallableDashboardConfig(
        snapshot_grid_spec=GridSpec(spot_nodes=3, q_nodes=3, vol_nodes=3)))
    with pytest.raises(ValidationError, match=HINT) as info:
        dashboard._build_risk_snapshots(results.states_df)
    assert is_quad_v2_refusal(info.value)


def test_other_snapshot_failures_stay_error_entries(monkeypatch):
    from quantark.backtest.replay import dashboard as dash

    def boom(**kwargs):
        raise RuntimeError("not a V2 refusal")

    monkeypatch.setattr(dash, "build_snowball_risk_snapshot", boom)
    results = _pair_mc_results()
    snapshots, errors = dash.AutocallableBacktestDashboard(results)._build_risk_snapshots(results.states_df)
    assert snapshots == [] and errors and all(e["message"] == "not a V2 refusal" for e in errors)
