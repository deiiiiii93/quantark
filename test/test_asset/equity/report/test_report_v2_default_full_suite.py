"""The default risk report and risk snapshot run the FULL suite on QUAD V2 (0.19.1 follow-ups T9).

On 0.18.1 the V2 default failed closed for every snowball at the riskmeasures bucketed tenor bumps (invented
step-in-maturity surfaces). 0.19.0 bumps params pillars instead (``pillar_bumped`` / ``with_knots``), and T9 adds
the one capability V2 still missed: the report's vol-grid cells are ``vol_surface.adjusted(scale=s)``, which is
strike-independent and deterministic exactly when the model is (``deterministic_variance``), and a constant vol keeps
its constant-vol law under any adjustment (``(sigma * s + h)^2 T`` is linear in T).

What still fails closed (with the D4 / D4a hint naming ``quad_engine='v1'``) is pinned below with its cause; each is
a continuous-KI contract on a market whose coefficients V2's default ``continuous_term_structure='exact'`` cannot
price exactly. See the T9 report for the measurements.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from quantark.asset.equity.engine.quad.engine_switch import is_quad_v2_refusal
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
from quantark.asset.equity.engine.quad.v2 import SnowballQuadEngineV2
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.asset.equity.report import autocallable_risk_report as report
from quantark.asset.equity.report.surfaces import GridSpec
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.asset.equity.riskmeasures.bucketed_greeks import BucketedGreekCoordinate, BucketedGreeksRequest
from quantark.param import (
    CarryCurve, DividendCurve, FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote, TermVolSurface,
)
from quantark.param import capabilities as cap
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.exceptions import ValidationError

HINT = "quad_engine='v1'"
CONTINUOUS_REFUSAL = r"continuous KI with these term curves requires continuous_term_structure='piecewise_constant'"
PILLARS = [1.0 / 12.0, 0.25, 0.5, 1.0]
GRID = GridSpec(spot_nodes=5, q_nodes=3, vol_nodes=3)


def _snowball(ki: str):
    kwargs = dict(initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.15, ki_barrier=75.0,
                  num_observations=12, include_principal=False)
    if ki == "discrete":
        kwargs.update(ki_observation_type=ObservationType.DISCRETE, ki_continuous=False,
                      ki_observation_dates=[i / 12.0 for i in range(1, 13)])
    return create_standard_snowball(**kwargs)   # the helper's default: continuous KI


def _env(market: str) -> PricingEnvironment:
    """flat; the report's example input (term vol + default DividendCurve); term vol + a carry-input CarryCurve."""
    vol, div = FlatVolSurface(0.21), FlatDividendYield(0.03)
    if market != "flat":
        vol = TermVolSurface(times=PILLARS, vols=[0.23, 0.22, 0.215, 0.21])
        div = (DividendCurve(times=PILLARS, yields=[0.031, 0.030, 0.029, 0.028]) if market == "term_div"
               else CarryCurve([(t, -0.01 * t) for t in PILLARS]))
    return PricingEnvironment(spot_quote=SpotQuote(100.0), vol_surface=vol, rate_curve=FlatRateCurve(0.02),
                              div_yield=div, valuation_date=datetime(2026, 1, 5))


def _default_engine(product):
    engine, name = report._select_snowball_pricing_engine(product=product, preference=("quad",), quad_params=None,
                                                          pde_params=None, mc_params=None)
    assert (type(engine), name) == (SnowballQuadEngineV2, "quad")
    return engine


def _finite(value) -> bool:
    return value is not None and np.all(np.isfinite(np.asarray(value, dtype=float)))


def _assert_bucketed(records) -> None:
    frame = pd.DataFrame(records)
    assert len(frame) == len(PILLARS), frame
    for column in ("bucket_vega", "bucket_rho_q", "bucket_rho_b"):
        assert _finite(frame[column].to_numpy()), frame
    assert (frame["bucket_vega"] != 0.0).any() and (frame["bucket_rho_q"] != 0.0).any()


# --------------------------------------------------------------------------- what completes on V2


@pytest.mark.parametrize("market", ["flat", "term_div", "term_carry"])
def test_the_default_report_completes_on_v2_for_a_discrete_ki_snowball(market, tmp_path, monkeypatch):
    built, tables = [], []
    select, bucketed = report._select_snowball_pricing_engine, report._compute_bucketed_greeks

    def spy_select(**kwargs):
        built.append(select(**kwargs))
        return built[-1]

    def spy_bucketed(*args, **kwargs):
        tables.append(bucketed(*args, **kwargs))
        return tables[-1]

    monkeypatch.setattr(report, "_select_snowball_pricing_engine", spy_select)
    monkeypatch.setattr(report, "_compute_bucketed_greeks", spy_bucketed)
    result = report.generate_snowball_risk_report(product=_snowball("discrete"), pricing_env=_env(market),
                                                  output_dir=tmp_path, grid_spec=GRID)

    assert [(type(engine), name) for engine, name in built] == [(SnowballQuadEngineV2, "quad")]
    assert len(tables) == 1
    _assert_bucketed(tables[0].to_dict("records"))
    text = result.report_path.read_text(encoding="utf-8")
    assert "**Engine used**: `quad`" in text
    assert "nan" not in text.split("## 6.", 1)[1].split("## 7.", 1)[0].lower()


@pytest.mark.parametrize("market", ["flat", "term_div", "term_carry"])
def test_the_risk_snapshot_completes_on_v2_for_a_discrete_ki_snowball(market):
    product = _snowball("discrete")
    snapshot = report.build_snowball_risk_snapshot(product=product, pricing_env=_env(market),
                                                   engine=_default_engine(product), label="x", grid_spec=GRID)
    base = snapshot["base"]
    for key in ("pv", "delta", "gamma", "vega", "rhoq", "theta"):
        assert _finite(base[key]), (key, base[key])
    _assert_bucketed(snapshot["bucketed_greeks"])
    assert snapshot["stress_table"] and all(_finite(row["pnl"]) for row in snapshot["stress_table"])
    assert snapshot["surfaces"] and all(_finite(s["z"]) for s in snapshot["surfaces"])
    assert snapshot["barrier_surfaces"] and all(_finite(s["z"]) for s in snapshot["barrier_surfaces"])
    assert _finite(snapshot["scenario_ladder"]["z"])


# --------------------------------------------------------------------------- the capability T9 adds


def test_a_scaled_deterministic_vol_is_deterministic_and_a_scaled_flat_keeps_its_law():
    flat, term = FlatVolSurface(0.21), TermVolSurface(times=PILLARS, vols=[0.23, 0.22, 0.215, 0.21])
    for scale in (0.95, 1.05):
        assert cap.deterministic_variance(flat.adjusted(scale=scale))
        assert cap.deterministic_variance(term.adjusted(scale=scale))
        assert cap.total_variance_law(flat.adjusted(scale=scale)) == cap.CumulativeLaw((), 1)
        assert cap.total_variance_law(flat.adjusted(shift=0.01, scale=scale)) == cap.CumulativeLaw((), 1)
        # unchanged (V1 / PDE / MC continuous-KI grids stay bitwise): a scaled term vol exposes no knots, no law
        assert cap.vol_knots(term.adjusted(scale=scale)) == () and cap.total_variance_law(term.adjusted(scale=scale)) is None


@pytest.mark.parametrize("ki", ["discrete", "continuous"])
def test_v2_prices_a_scaled_flat_vol_as_the_flat_vol_it_is(ki):
    product, env = _snowball(ki), _env("flat")
    scaled = PricingEnvironment(spot_quote=env.spot_quote, vol_surface=env.vol_surface.adjusted(scale=1.05),
                                rate_curve=env.rate_curve, div_yield=env.div_yield, valuation_date=env.valuation_date)
    native = PricingEnvironment(spot_quote=env.spot_quote, vol_surface=FlatVolSurface(0.21 * 1.05),
                                rate_curve=env.rate_curve, div_yield=env.div_yield, valuation_date=env.valuation_date)
    assert scaled.get_vol(100.0, 0.5) == native.get_vol(100.0, 0.5)
    assert SnowballQuadEngineV2().price(product, scaled) == SnowballQuadEngineV2().price(product, native)


def test_v2_prices_a_scaled_term_vol_as_its_pillar_scaled_twin_for_a_discrete_ki():
    """The scaled term vol and the term vol with scaled pillars agree to rounding (total-variance interpolation is
    linear, so scaling commutes with it); V2 reads only the variance, so the prices agree to rounding too."""
    product, env = _snowball("discrete"), _env("term_carry")
    prices = []
    for vol in (env.vol_surface.adjusted(scale=1.05), env.vol_surface.scaled(1.05)):
        prices.append(SnowballQuadEngineV2().price(product, PricingEnvironment(
            spot_quote=env.spot_quote, vol_surface=vol, rate_curve=env.rate_curve, div_yield=env.div_yield,
            valuation_date=env.valuation_date)))
    assert prices[0] == pytest.approx(prices[1], rel=1e-12, abs=1e-12)


# --------------------------------------------------------------------------- what still fails closed, and why


def _refused(call):
    with pytest.raises(ValidationError, match=CONTINUOUS_REFUSAL + r".*" + HINT) as info:
        call()
    assert is_quad_v2_refusal(info.value)


@pytest.mark.parametrize("market", ["flat", "term_div", "term_carry"])
def test_a_continuous_ki_report_and_snapshot_fail_closed_naming_the_switch(market, tmp_path):
    product, env = _snowball("continuous"), _env(market)
    _refused(lambda: report.generate_snowball_risk_report(product=product, pricing_env=env, output_dir=tmp_path,
                                                          grid_spec=GRID))
    _refused(lambda: report.build_snowball_risk_snapshot(product=product, pricing_env=env,
                                                         engine=_default_engine(product), label="x", grid_spec=GRID))


def test_flat_market_cause_the_pillar_form_of_a_flat_dividend_is_a_linear_zero_dividend_curve():
    """Flat market: the base and the vol grid price; the PILLAR rho-q converts the flat q to a DividendCurve
    (LINEAR_ZERO), whose bumped pillar makes the forward dividend piecewise LINEAR -- not a piecewise-constant
    coefficient, so V2's exact continuous KI refuses it (a genuine model limit; V1 approximates it)."""
    product, env = _snowball("continuous"), _env("flat")
    calc = GreeksCalculator()
    vega = calc.calculate_bucketed_greeks(product, env, SnowballQuadEngineV2(),
                                          BucketedGreeksRequest(coordinates=(BucketedGreekCoordinate.VOL_TENOR_VEGA,)))
    assert all(point.status == "ok" for point in vega.points)
    assert cap.dividend_law(env.div_yield.with_knots(PILLARS), env.rate_curve).degree == 2
    request = BucketedGreeksRequest(coordinates=(BucketedGreekCoordinate.CARRY_RHOQ,))
    with pytest.raises(NotImplementedError, match=CONTINUOUS_REFUSAL):
        calc.calculate_bucketed_greeks(product, env, SnowballQuadEngineV2(), request)


def test_term_div_cause_the_default_dividend_curve_is_refused_at_the_base_price():
    product, env = _snowball("continuous"), _env("term_div")
    assert cap.dividend_law(env.div_yield, env.rate_curve).degree == 2
    with pytest.raises(NotImplementedError, match=CONTINUOUS_REFUSAL):
        SnowballQuadEngineV2().price(product, env)


def test_term_carry_cause_a_scaled_term_vol_declares_no_law():
    """Term vol + carry-input curve (both degree 1): the base prices; the report's vol-grid cell
    ``adjusted(scale=s)`` declares no law and no knots (declaring them would add the vol pillars to the V1 / PDE / MC
    continuous-KI grids of every scaled term vol, moving V1 numbers: left to the owner)."""
    product, env = _snowball("continuous"), _env("term_carry")
    assert np.isfinite(SnowballQuadEngineV2().price(product, env))
    scaled = PricingEnvironment(spot_quote=env.spot_quote, vol_surface=env.vol_surface.adjusted(scale=1.05),
                                rate_curve=env.rate_curve, div_yield=env.div_yield, valuation_date=env.valuation_date)
    with pytest.raises(NotImplementedError, match=CONTINUOUS_REFUSAL):
        SnowballQuadEngineV2().price(product, scaled)


def test_the_v1_switch_runs_the_continuous_ki_snapshot():
    product = _snowball("continuous")
    engine, _ = report._select_snowball_pricing_engine(product=product, preference=("quad",), quad_params=None,
                                                       pde_params=None, mc_params=None, quad_engine="v1")
    assert type(engine) is SnowballQuadEngine and engine.params == QuadParams(grid_points=301)
    snapshot = report.build_snowball_risk_snapshot(product=product, pricing_env=_env("flat"), engine=engine,
                                                   label="x", grid_spec=GRID)
    _assert_bucketed(snapshot["bucketed_greeks"])
