"""The autocallable risk reports build QUAD V2 by default and QUAD V1 by the ``quad_engine`` switch (0.19.1, #4 B).

Spec 2026-11-30 follow-ups D2 (same keywords and mismatch rule as the replay, checked BEFORE the preference loop so it
is never swallowed into PDE), D3 (V2 route per product type; V1 routes each product to its own QUAD V1 engine, 2026-12-11),
D4 / D4a (a V2 refusal fails closed naming the switch), AC1.
"""
from datetime import datetime

import pytest

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.quad.engine_switch import is_quad_v2_refusal
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2, PhoenixQuadEngineV2, SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadParams
from quantark.asset.equity.param.quad_v2_params import QuadV2Params
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.asset.equity.report import autocallable_risk_report as report
from quantark.asset.equity.report import snowball_risk_comparison_report as comparison
from quantark.asset.equity.report.surfaces import GridSpec
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import FlatDividendYield
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError

from test_backtest.test_replay_quad_engine_switch import _ko_pair
from lifecycle_ko_reset.test_tracker_rules import kr

HINT = "quad_engine='v1'"


def _snowball():
    return create_standard_snowball(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.15,
                                    ki_barrier=75.0, num_observations=4, include_principal=False,
                                    ki_observation_type=ObservationType.DISCRETE, ki_continuous=False,
                                    ki_observation_dates=[0.25, 0.5, 0.75, 1.0])


def _phoenix():
    return create_standard_phoenix(initial_price=100.0, strike=100.0, maturity=0.25, ko_barrier=103.0, ki_barrier=75.0,
                                   coupon_barrier=95.0, ko_rate=0.02, coupon_rate=0.01, num_observations=2,
                                   ko_observation_dates=[0.125, 0.25], ki_observation_type=ObservationType.DISCRETE,
                                   ki_continuous=False, ki_observation_dates=[0.125, 0.25])


def _select(product=None, preference=("quad",), **kwargs):
    kwargs.setdefault("quad_params", None)
    kwargs.setdefault("pde_params", None)
    kwargs.setdefault("mc_params", None)
    return report._select_snowball_pricing_engine(product=product, preference=preference, **kwargs)


@pytest.mark.parametrize("make, cls", [(_snowball, SnowballQuadEngineV2), (_phoenix, PhoenixQuadEngineV2),
                                       (kr, KOResetSnowballQuadEngineV2)], ids=["snowball", "phoenix", "ko_reset"])
def test_the_report_builds_v2_per_product_by_default(make, cls):
    engine, name = _select(make())
    assert (type(engine), name) == (cls, "quad") and engine.params == QuadV2Params()


def test_the_report_carries_quad_v2_params():
    params = QuadV2Params(order=6)
    engine, _ = _select(_snowball(), quad_v2_params=params)
    assert engine.params == params


@pytest.mark.parametrize("make, cls", [(_snowball, SnowballQuadEngine), (_phoenix, PhoenixQuadEngine),
                                       (kr, KOResetSnowballQuadEngine)], ids=["snowball", "phoenix", "ko_reset"])
def test_the_v1_switch_builds_each_products_own_quad_v1_engine(make, cls):
    """V1 used to build SnowballQuadEngine for every type: a KO-reset there ignored schedule 2, a Phoenix failed."""
    engine, name = _select(make(), quad_engine="v1")
    assert (type(engine), name) == (cls, "quad") and engine.params == QuadParams(grid_points=301)
    engine, _ = _select(make(), quad_engine="v1", quad_params=QuadParams(grid_points=101))
    assert engine.params == QuadParams(grid_points=101)


@pytest.mark.parametrize("kwargs", [dict(quad_params=QuadParams()),
                                    dict(quad_engine="v1", quad_v2_params=QuadV2Params())])
@pytest.mark.parametrize("preference", [("quad", "pde"), ("pde", "quad"), ("pde",)])
def test_a_mismatch_raises_before_the_preference_loop(kwargs, preference):
    with pytest.raises(ValidationError, match="quad_engine"):
        _select(_snowball(), preference=preference, **kwargs)


def test_pde_and_mc_preferences_are_unchanged():
    assert type(_select(_snowball(), preference=("pde",))[0]) is SnowballPDESolver
    assert type(_select(_snowball(), preference=("mc",))[0]) is SnowballMCEngine


def _env():
    return PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2),
                              rate_curve=FlatRateCurve(0.02), div_yield=FlatDividendYield(0.01),
                              valuation_date=datetime(2024, 1, 1))


def test_the_public_builder_refuses_a_mismatch_naming_the_switch(tmp_path):
    with pytest.raises(ValidationError, match="quad_engine"):
        report.generate_snowball_risk_report(product=_snowball(), pricing_env=_env(), output_dir=tmp_path,
                                             grid_spec=GridSpec(spot_nodes=3, q_nodes=3, vol_nodes=3),
                                             engine_preference=("quad", "pde"), quad_params=QuadParams())


def test_the_cli_takes_the_switch():
    assert report._parse_args(["--input", "x.py"]).quad_engine == "v2"
    assert report._parse_args(["--input", "x.py", "--quad-engine", "v1"]).quad_engine == "v1"
    with pytest.raises(SystemExit):
        report._parse_args(["--input", "x.py", "--quad-engine", "v3"])


def test_a_v2_refusal_in_the_report_fails_closed_naming_the_switch():
    pair = _ko_pair()
    env = PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.2),
                             rate_curve=FlatRateCurve(0.02), div_yield=FlatDividendYield(0.01),
                             valuation_date=datetime(2024, 1, 2))
    with pytest.raises(ValidationError, match=r"share a canonical time.*quad_engine='v1'") as info:
        report.build_snowball_risk_snapshot(product=pair, pricing_env=env, engine=KOResetSnowballQuadEngineV2(),
                                            label="x", grid_spec=GridSpec(spot_nodes=3, q_nodes=3, vol_nodes=3))
    assert is_quad_v2_refusal(info.value)


def test_a_true_smile_is_a_v2_coverage_limit_that_fails_closed():
    """The skew / smile shock reprices on a smile (no V2 model): the V2 refusal carries the hint."""
    engine = SnowballQuadEngineV2()
    with pytest.raises(ValidationError, match=HINT):
        report._skew_smile_pnl(product=_snowball(), pricing_env=_env(), engine=engine,
                               skew_smile_shock=report.SkewSmileShock(skew=0.05, smile=0.0), base_pv=0.0)


# --------------------------------------------------------------------------- the comparison report


def test_the_comparison_config_defaults_to_v2_without_v1_params():
    config = comparison.SnowballRiskComparisonConfig()
    assert (config.quad_engine, config.quad_params, config.quad_v2_params) == ("v2", None, None)
    assert type(comparison._select_stress_engine(config)[0]) is SnowballQuadEngineV2


def test_the_comparison_v1_switch_keeps_its_1001_point_grid():
    engine, _ = comparison._select_stress_engine(comparison.SnowballRiskComparisonConfig(quad_engine="v1"))
    assert type(engine) is SnowballQuadEngine and engine.params == QuadParams(grid_points=1001)


def test_the_comparison_mismatch_raises_naming_the_switch():
    config = comparison.SnowballRiskComparisonConfig(quad_params=QuadParams(grid_points=1001),
                                                     engine_preference=("quad", "pde"), pde_params=PDEParams())
    with pytest.raises(ValidationError, match="quad_engine"):
        comparison._select_stress_engine(config)


def test_the_comparison_config_validates_the_switch():
    with pytest.raises(ValidationError, match="quad_engine"):
        comparison.SnowballRiskComparisonConfig(quad_engine="v3")


def test_the_comparison_cli_takes_the_switch():
    assert comparison._parse_args([]).quad_engine is None
    assert comparison._parse_args(["--quad-engine", "v1"]).quad_engine == "v1"
