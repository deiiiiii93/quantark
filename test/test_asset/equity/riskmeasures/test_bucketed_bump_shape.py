"""Bucketed vega / rho-q bump shapes (spec 0.19.0 C7, D9-D11, A6, A9; AC8).

PILLAR is the default: a market with pillars bumps them (term vol / dividend curve: today's node path, bitwise;
carry curve: ``B_i - h T_i``; grid: one maturity row); a flat market, ``None`` dividend or explicit tenor buckets
convert to pillars at the bucket ends and BOTH legs price on that converted form (D10). FORWARD_BUCKET raises the
forward over each bucket (A9) and refuses schemes not linear in the cumulative (D11). Smile model surfaces refuse
VOL_TENOR_VEGA naming MARKET_IV_VEGA.
"""
from copy import deepcopy
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.engine.quad import SnowballQuadEngine
from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.asset.equity.product.option.snowball_config import BarrierConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.asset.equity.riskmeasures import (
    BucketedBumpShape,
    BucketedGreekCoordinate,
    BucketedGreekDifferenceMode,
    BucketedGreeksRequest,
    GreeksCalculator,
    TenorBucket,
    default_tenor_buckets,
)
from quantark.param import (
    CarryCurve,
    CurveInterpolation,
    DividendCurve,
    FlatDividendYield,
    FlatRateCurve,
    FlatVolSurface,
    GridVolSurface,
    SpotQuote,
    TermVolSurface,
)
from quantark.param.carry import FlatCarryYield
from quantark.param.extrapolation import CarryExtrapolation, VolExtrapolation, VolInterpolation
from quantark.param.vol import SABRVolSurface, TradingClockVolSurface
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock
from quantark.util.enum import FuturesCarryRiskMode, ObservationType, OptionType
from quantark.util.exceptions import ValidationError

VD = datetime(2026, 7, 8)
VEGA, RHOQ = BucketedGreekCoordinate.VOL_TENOR_VEGA, BucketedGreekCoordinate.CARRY_RHOQ
FB = BucketedBumpShape.FORWARD_BUCKET
BS = BlackScholesEngine()
H = 0.01
Q_H = 1e-4
CALL = EuropeanVanillaOption(100.0, OptionType.CALL, maturity=0.5)
CALL_SHORT = EuropeanVanillaOption(100.0, OptionType.CALL, maturity=0.05)


def _env(vol=None, div="flat", rate=None):
    return PricingEnvironment(
        rate_curve=rate or FlatRateCurve(0.03), valuation_date=VD, spot_quote=SpotQuote(100.0),
        vol_surface=vol or FlatVolSurface(0.2),
        div_yield=FlatDividendYield(0.01) if div == "flat" else div,
    )


def _with(env, **fields):
    out = deepcopy(env)
    for name, value in fields.items():
        setattr(out, name, value)
    return out


def _snowball(T=1.0):
    return SnowballOption(
        initial_price=100.0, strike=100.0,
        barrier_config=BarrierConfig(ko_barrier=103.0, ko_rate=0.15, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_dates=[round(i / 12.0, 6) for i in range(1, int(12 * T) + 1)],
                                     ki_barrier=75.0, ki_observation_type=ObservationType.CONTINUOUS),
        payoff_config=None, contract_multiplier=1.0, maturity=T, is_reverse=False)


def _points(product, env, engine, coordinate, **kw):
    result = GreeksCalculator().calculate_bucketed_greeks(
        product, env, engine, BucketedGreeksRequest(coordinates=(coordinate,), **kw))
    return result.by_coordinate(coordinate)


# ----------------------------------------------------------------------------------------------- request (C7)


def test_request_defaults_to_pillar_and_validates_the_shape():
    assert BucketedGreeksRequest().bump_shape is BucketedBumpShape.PILLAR
    assert BucketedGreeksRequest(bump_shape=FB).bump_shape is FB
    with pytest.raises(ValidationError, match="bump_shape"):
        BucketedGreeksRequest(bump_shape="pillar")


def test_tenor_buckets_live_in_riskmeasures_and_the_report_module_is_gone():
    assert [b.label for b in default_tenor_buckets(1.5)] == ["1M", "3M", "6M", "1Y", "1Y+"]
    assert default_tenor_buckets(0.5)[-1] == TenorBucket("6M", 0.25, 0.5)
    with pytest.raises(ModuleNotFoundError):
        __import__("quantark.asset.equity.report.term_structure")
    with pytest.raises(ValidationError, match="TenorBucket"):
        BucketedGreeksRequest(tenor_buckets=(("a", 0.0, 1.0),))


# ----------------------------------------------------------------------------------------------- vega, PILLAR


def test_flat_vol_pillars_sit_at_the_bucket_ends_and_both_legs_price_on_the_pillar_form():
    env = _env()
    pts = _points(CALL, env, BS, VEGA, vol_bump=H)
    ends = [b.end for b in default_tenor_buckets(0.5)]
    assert [p.name for p in pts] == [f"vol_tenor_vega.node_{t:g}y" for t in ends]
    assert [p.maturity for p in pts] == ends
    assert [p.bucket for p in pts] == ["1M (0-0.0833y)", "3M (0.0833-0.25y)", "6M (0.25-0.5y)"]
    pillar = FlatVolSurface(0.2).with_knots(ends)
    base = BS.price(CALL, _with(env, vol_surface=pillar))
    for p, t in zip(pts, ends):
        up = BS.price(CALL, _with(env, vol_surface=pillar.pillar_bumped(t, H)))
        down = BS.price(CALL, _with(env, vol_surface=pillar.pillar_bumped(t, -H)))
        assert (p.base_price, p.up_price, p.down_price) == (base, up, down)
        assert p.derivative == (up - down) / (2.0 * H) and p.difference_mode == "central"
        assert p.metadata["source"] == "pillar_bump"
    # a European reads sigma(T) only: the pillar at its maturity carries all the vega
    assert pts[0].derivative == pytest.approx(0.0, abs=1e-12)
    assert pts[1].derivative == pytest.approx(0.0, abs=1e-12)


def test_flat_vol_one_pillar_is_the_flat_itself():
    env = _env()
    (p,) = _points(CALL_SHORT, env, BS, VEGA, vol_bump=H)
    assert p.name == "vol_tenor_vega.node_0.05y"
    assert p.base_price == BS.price(CALL_SHORT, env)
    assert p.up_price == BS.price(CALL_SHORT, _with(env, vol_surface=FlatVolSurface(0.2 + H)))
    assert p.down_price == BS.price(CALL_SHORT, _with(env, vol_surface=FlatVolSurface(0.2 - H)))


def test_one_sided_override_is_honoured_on_converted_pillars():
    pts = _points(CALL, _env(), BS, VEGA, vol_bump=H,
                  difference_mode_overrides={VEGA: BucketedGreekDifferenceMode.ONE_SIDED_UP})
    assert all(p.difference_mode == "one_sided_up" and p.down_price is None for p in pts)


def test_pillar_vegas_sum_to_the_parallel_vega_to_first_order():
    """AC8. Measured 2026-12-04 (QUAD snowball, flat 20% vol, h = 1 vol pt): sum of pillar vegas -36.27307 vs the
    parallel central vega -36.31405, rel diff 1.13e-3 (the QUAD lattice's own noise: 2.6e-4 at h = 0.5 pt, 5.6e-4
    at 0.25 pt; the parallel vega on the pillar form equals the flat one to 1e-10). Tolerance 3x the measurement."""
    product, engine, env = _snowball(), SnowballQuadEngine(), _env()
    pts = _points(product, env, engine, VEGA, vol_bump=H)
    parallel = (engine.price(product, _with(env, vol_surface=FlatVolSurface(0.2 + H)))
                - engine.price(product, _with(env, vol_surface=FlatVolSurface(0.2 - H)))) / (2.0 * H)
    total = sum(p.derivative for p in pts)
    assert abs(total - parallel) <= 3.4e-3 * abs(parallel)


def test_term_vol_without_buckets_keeps_the_node_path_bitwise():
    surface = TermVolSurface([0.25, 0.5, 1.0], [0.22, 0.21, 0.2])
    env = _env(vol=surface)
    pts = _points(CALL, env, BS, VEGA, vol_bump=H)
    assert [p.name for p in pts] == ["vol_tenor_vega.node_0.25y", "vol_tenor_vega.node_0.5y",
                                     "vol_tenor_vega.node_1y"]
    for p, t in zip(pts, surface.times):
        assert p.base_price == BS.price(CALL, env)
        assert p.up_price == BS.price(CALL, _with(env, vol_surface=surface.pillar_bumped(t, H)))
        assert p.metadata["source"] == "node_aligned_term_vol_bump" and p.bucket is None


def test_term_vol_with_explicit_buckets_inserts_the_bucket_ends_as_pillars():
    surface = TermVolSurface([0.25, 1.0], [0.22, 0.2])
    env = _env(vol=surface)
    buckets = (TenorBucket("a", 0.0, 0.4), TenorBucket("b", 0.4, 0.5))
    pts = _points(CALL, env, BS, VEGA, vol_bump=H, tenor_buckets=buckets)
    assert [p.name for p in pts] == ["vol_tenor_vega.node_0.4y", "vol_tenor_vega.node_0.5y"]
    knotted = surface.with_knots([0.4, 0.5])
    assert pts[1].base_price == BS.price(CALL, _with(env, vol_surface=knotted))
    assert pts[1].up_price == BS.price(CALL, _with(env, vol_surface=knotted.pillar_bumped(0.5, H)))


def test_explicit_buckets_sharing_an_end_are_refused():
    from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import vol_plan

    buckets = (TenorBucket("a", 0.0, 0.5), TenorBucket("b", 0.25, 0.5))
    with pytest.raises(ValidationError, match="tenor_buckets"):     # CP5: the request refuses the overlap
        _points(CALL, _env(), BS, VEGA, tenor_buckets=buckets)
    with pytest.raises(ValidationError, match="same end"):          # and the plan its shared end
        vol_plan(FlatVolSurface(0.2), BucketedBumpShape.PILLAR, buckets, True, 0.5, H)


def _grid():
    return GridVolSurface(strikes=[80.0, 100.0, 120.0], maturities=[0.25, 0.5, 1.0],
                          iv_grid=np.array([[0.25, 0.2, 0.18], [0.24, 0.2, 0.185], [0.23, 0.2, 0.19]]))


def test_grid_pillars_are_its_maturities_one_row_at_a_time():
    grid = _grid()
    env = _env(vol=grid)
    pts = _points(CALL, env, BS, VEGA, vol_bump=H)
    assert [p.name for p in pts] == ["vol_tenor_vega.node_0.25y", "vol_tenor_vega.node_0.5y",
                                     "vol_tenor_vega.node_1y"]
    for p, t in zip(pts, grid.maturities):
        assert p.base_price == BS.price(CALL, env)
        assert p.up_price == BS.price(CALL, _with(env, vol_surface=grid.pillar_bumped(t, H)))
    ok = _points(CALL, env, BS, VEGA, vol_bump=H, tenor_buckets=(TenorBucket("x", 0.0, 0.5),))
    assert [p.name for p in ok] == ["vol_tenor_vega.node_0.5y"]
    with pytest.raises(ValidationError, match="grid maturit"):
        _points(CALL, env, BS, VEGA, tenor_buckets=(TenorBucket("x", 0.0, 0.4),))


def test_clock_wrapped_vol_bumps_the_inner_on_its_own_axis():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2025, 2029))
    tmap = BusinessTimeMap(TradingClock(cal, 244), VD, datetime(2027, 12, 31))
    surface = TradingClockVolSurface(FlatVolSurface(0.2), tmap)
    env = _env(vol=surface)
    pts = _points(CALL, env, BS, VEGA, vol_bump=H)
    ends = [b.end for b in default_tenor_buckets(0.5)]
    inner_ends = [surface.to_inner_time(t) for t in ends]
    pillar = surface.with_inner(FlatVolSurface(0.2).with_knots(inner_ends))
    assert [p.name for p in pts] == [f"vol_tenor_vega.node_{t:g}y" for t in ends]
    assert pts[-1].base_price == BS.price(CALL, _with(env, vol_surface=pillar))
    bumped = surface.with_inner(pillar.inner.pillar_bumped(inner_ends[-1], H))
    assert pts[-1].up_price == BS.price(CALL, _with(env, vol_surface=bumped))


@pytest.mark.parametrize("surface", [
    SABRVolSurface(slices={0.5: {"alpha": 0.2, "beta": 1.0, "rho": -0.3, "nu": 0.4},
                           2.0: {"alpha": 0.25, "beta": 1.0, "rho": -0.3, "nu": 0.4}}),
    _StickyMoneynessView(FlatVolSurface(0.2), 100.0, 105.0),
    FlatVolSurface(0.2).rolled(0.1),
], ids=["sabr", "sticky", "rolled"])
def test_surfaces_without_a_pillar_form_refuse_naming_market_iv_vega(surface):
    for shape in BucketedBumpShape:
        with pytest.raises(ValidationError, match="MARKET_IV_VEGA"):
            _points(CALL, _env(vol=surface), BS, VEGA, bump_shape=shape)


def test_a_scaled_surface_has_no_pillar_bump():
    with pytest.raises(ValidationError, match="iv_scale"):
        _points(CALL_SHORT, _env(vol=FlatVolSurface(0.2).adjusted(scale=1.1)), BS, VEGA)


# ----------------------------------------------------------------------------------------------- vega, FORWARD_BUCKET


def test_flat_vol_forward_bucket_raises_each_bucket_forward_on_the_converted_form():
    env = _env()
    buckets = default_tenor_buckets(0.5)
    pts = _points(CALL, env, BS, VEGA, vol_bump=H, bump_shape=FB)
    assert [p.name for p in pts] == [f"vol_tenor_vega.{b.label}" for b in buckets]
    knots = sorted({b.end for b in buckets} | {b.start for b in buckets if b.start > 0} | {0.5})
    form = FlatVolSurface(0.2).with_knots(knots, extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    base = BS.price(CALL, _with(env, vol_surface=form))
    for p, b in zip(pts, buckets):
        up = BS.price(CALL, _with(env, vol_surface=form.forward_bucket_bumped(b.start, b.end, H)))
        down = BS.price(CALL, _with(env, vol_surface=form.forward_bucket_bumped(b.start, b.end, -H)))
        assert (p.base_price, p.up_price, p.down_price) == (base, up, down)
        assert p.metadata["source"] == "forward_bucket_bump"


def test_forward_bucket_vegas_sum_to_the_parallel_vega_to_first_order():
    """AC8 for the explicit mode. Measured 2026-12-04 (QUAD snowball, flat 20% vol, h = 1 vol pt): sum of
    forward-bucket vegas -36.34075 vs parallel -36.31405, rel diff 7.35e-4. Tolerance 3x the measurement."""
    product, engine, env = _snowball(), SnowballQuadEngine(), _env()
    pts = _points(product, env, engine, VEGA, vol_bump=H, bump_shape=FB)
    parallel = (engine.price(product, _with(env, vol_surface=FlatVolSurface(0.2 + H)))
                - engine.price(product, _with(env, vol_surface=FlatVolSurface(0.2 - H)))) / (2.0 * H)
    assert abs(sum(p.derivative for p in pts) - parallel) <= 2.2e-3 * abs(parallel)


def test_forward_bucket_refuses_where_the_scheme_is_not_cumulative_linear():
    linear_vol = TermVolSurface([0.25, 1.0], [0.22, 0.2], interpolation=VolInterpolation.LINEAR_VOL)
    with pytest.raises(ValidationError, match="linear_total_variance"):
        _points(CALL, _env(vol=linear_vol), BS, VEGA, bump_shape=FB)
    with pytest.raises(ValidationError, match="forward"):
        _points(CALL, _env(vol=_grid()), BS, VEGA, bump_shape=FB)


# ----------------------------------------------------------------------------------------------- rho-q, PILLAR


@pytest.mark.parametrize("div", [FlatDividendYield(0.01), None], ids=["flat", "none"])
def test_flat_dividend_pillars_at_the_bucket_ends(div):
    env = _env(div=div)
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H)
    ends = [b.end for b in default_tenor_buckets(0.5)]
    assert [p.name for p in pts] == [f"carry_rhoq.node_{t:g}y" for t in ends]
    flat = div if div is not None else FlatDividendYield(0.0)
    pillar = flat.with_knots(ends)
    base = BS.price(CALL, _with(env, div_yield=pillar))
    for p, t in zip(pts, ends):
        assert p.base_price == base
        assert p.up_price == BS.price(CALL, _with(env, div_yield=pillar.pillar_bumped(t, Q_H)))
        assert p.difference_mode == "one_sided_up"   # CARRY_RHOQ's coordinate default


def test_dividend_curve_without_buckets_keeps_the_node_path_bitwise():
    curve = DividendCurve([0.25, 0.5, 1.0], [0.012, 0.011, 0.01])
    env = _env(div=curve)
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H)
    assert [p.name for p in pts] == ["carry_rhoq.node_0.25y", "carry_rhoq.node_0.5y", "carry_rhoq.node_1y"]
    for p, t in zip(pts, curve.times):
        assert p.up_price == BS.price(CALL, _with(env, div_yield=curve.pillar_bumped(t, Q_H)))
        assert p.metadata["source"] == "node_aligned_term_yield_bump"


def test_carry_curve_pillars_bump_the_dividend_in_input_space():
    curve = CarryCurve([(0.25, 0.004), (0.5, 0.008), (1.0, 0.015)])
    env = _env(div=curve)
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H)
    assert [p.name for p in pts] == ["carry_rhoq.node_0.25y", "carry_rhoq.node_0.5y", "carry_rhoq.node_1y"]
    for p, t in zip(pts, curve.tenors):
        assert p.base_price == BS.price(CALL, env)
        assert p.up_price == BS.price(CALL, _with(env, div_yield=curve.pillar_bumped(t, Q_H)))
        assert p.down_price == BS.price(CALL, _with(env, div_yield=curve.pillar_bumped(t, -Q_H)))
        assert p.metadata["source"] == "node_aligned_carry_curve_bump"


def test_flat_carry_yield_converts_to_a_carry_curve():
    env = _env(div=FlatCarryYield(0.02))
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H)
    ends = [b.end for b in default_tenor_buckets(0.5)]
    pillar = FlatCarryYield(0.02).with_knots(ends)
    assert pts[-1].base_price == BS.price(CALL, _with(env, div_yield=pillar))
    assert pts[-1].up_price == BS.price(CALL, _with(env, div_yield=pillar.pillar_bumped(0.5, Q_H)))


def test_pillar_rho_q_sums_to_the_parallel_rho_q():
    """AC8 for rho-q. Measured 2026-12-04 (QUAD snowball, flat q 1%, h = 1 bp, central): sum of pillar rho-q
    -30.1565923 vs parallel -30.1565926, rel diff 1.05e-8 (PDE: 4.8e-7). Tolerance 3x the QUAD measurement."""
    product, engine, env = _snowball(), SnowballQuadEngine(), _env()
    pts = _points(product, env, engine, RHOQ, carry_bump=Q_H,
                  difference_mode_overrides={RHOQ: BucketedGreekDifferenceMode.CENTRAL})
    parallel = (engine.price(product, _with(env, div_yield=FlatDividendYield(0.01 + Q_H)))
                - engine.price(product, _with(env, div_yield=FlatDividendYield(0.01 - Q_H)))) / (2.0 * Q_H)
    assert abs(sum(p.derivative for p in pts) - parallel) <= 3.2e-8 * abs(parallel)


# ----------------------------------------------------------------------------------------------- rho-q, FORWARD_BUCKET


def test_flat_dividend_forward_bucket_on_the_cumulative_linear_form():
    env = _env()
    buckets = default_tenor_buckets(0.5)
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H, bump_shape=FB)
    assert [p.name for p in pts] == [f"carry_rhoq.{b.label}" for b in buckets]
    knots = sorted({b.end for b in buckets} | {b.start for b in buckets if b.start > 0} | {0.5})
    form = FlatDividendYield(0.01).with_knots(knots, CurveInterpolation.LOG_LINEAR_DF,
                                              CarryExtrapolation.FLAT_FORWARD_CARRY)
    for p, b in zip(pts, buckets):
        assert p.base_price == BS.price(CALL, _with(env, div_yield=form))
        assert p.up_price == BS.price(CALL, _with(env, div_yield=form.forward_bucket_bumped(b.start, b.end, Q_H)))


def test_forward_bucket_rho_q_refuses_a_linear_in_q_curve():
    with pytest.raises(ValidationError, match="linear_zero"):
        _points(CALL, _env(div=DividendCurve([0.25, 1.0], [0.01, 0.012])), BS, RHOQ, bump_shape=FB)


def test_forward_bucket_rho_q_on_a_log_linear_carry_curve():
    curve = CarryCurve([(0.25, 0.004), (1.0, 0.015)])
    env = _env(div=curve)
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H, bump_shape=FB)
    edges = sorted({b.end for b in default_tenor_buckets(0.5)} | {b.start for b in default_tenor_buckets(0.5)} - {0.0})
    form = curve.with_knots(edges)
    assert pts[-1].base_price == BS.price(CALL, _with(env, div_yield=form))
    assert pts[-1].up_price == BS.price(CALL, _with(env, div_yield=form.forward_bucket_bumped(0.25, 0.5, Q_H)))


# ----------------------------------------------------------------------------------------------- futures rho-q


def _futures():
    return IndexFuturesCurve(underlying="IC", spot=100.0, quotes=[
        IndexFuturesQuote("IC00", maturity=0.25, price=100.2, multiplier=200.0),
        IndexFuturesQuote("IC01", maturity=0.50, price=100.7, multiplier=200.0)])


def test_theoretical_futures_rho_q_pillars_at_the_contract_maturities():
    env, curve = _env(), _futures()
    product = EuropeanVanillaOption(100.0, OptionType.CALL, maturity=0.75)
    calc = GreeksCalculator()
    rows = calc.calculate_futures_rhoq_buckets(product, env, BS, curve, div_bump=Q_H,
                                               mode=FuturesCarryRiskMode.THEORETICAL_CARRY)
    pillar = FlatDividendYield(0.01).with_knots([0.25, 0.75])   # the tail edge is the product maturity
    base = BS.price(product, _with(env, div_yield=pillar))
    up = BS.price(product, _with(env, div_yield=pillar.pillar_bumped(0.75, Q_H)))
    assert rows[-1]["rhoq_bucket"] == (up - base) * (0.01 / Q_H)
    fb_rows = calc.calculate_futures_rhoq_buckets(product, env, BS, curve, div_bump=Q_H,
                                                  mode=FuturesCarryRiskMode.THEORETICAL_CARRY, bump_shape=FB)
    form = FlatDividendYield(0.01).with_knots([0.25, 0.75], CurveInterpolation.LOG_LINEAR_DF,
                                              CarryExtrapolation.FLAT_FORWARD_CARRY)
    fb_up = BS.price(product, _with(env, div_yield=form.forward_bucket_bumped(0.25, 0.75, Q_H)))
    fb_base = BS.price(product, _with(env, div_yield=form))
    assert fb_rows[-1]["rhoq_bucket"] == (fb_up - fb_base) * (0.01 / Q_H)
    pts = _points(product, env, BS, RHOQ, futures_curve=curve, carry_bump=Q_H,
                  futures_carry_mode=FuturesCarryRiskMode.THEORETICAL_CARRY)
    assert [p.name for p in pts] == ["carry_rhoq.IC00", "carry_rhoq.IC01"]
    assert pts[-1].reported == rows[-1]["rhoq_bucket"]


def test_implied_futures_rho_q_is_a_pillar_bump_and_refuses_forward_bucket():
    with pytest.raises(ValidationError, match="linear_zero"):
        _points(CALL, _env(), BS, RHOQ, futures_curve=_futures(), carry_bump=Q_H, bump_shape=FB)


# ----------------------------------------------------------------------------------------------- report table


def test_report_bucket_table_pairs_vega_and_rho_q_by_pillar():
    """The risk report's bucket table joins VOL_TENOR_VEGA and CARRY_RHOQ by pillar (the point name's
    ``node_<tenor>y``): a term vol's own nodes next to a flat dividend's bucket-end pillars give one row per
    pillar, the absent side NaN (before T10 a node-path coordinate next to a window-path one raised KeyError)."""
    from quantark.asset.equity.report.autocallable_risk_report import _compute_bucketed_greeks

    env = _env(vol=TermVolSurface([0.25, 0.5, 1.0, 2.0], [0.22, 0.21, 0.2, 0.19]))
    df = _compute_bucketed_greeks(_snowball(), env, SnowballQuadEngine(), vol_bump=H, div_bump=Q_H)
    assert list(df["bucket"]) == ["1M (0-0.0833y)", "3M (0.0833-0.25y)", "6M (0.25-0.5y)", "1Y (0.5-1y)",
                                  "node_2y"]
    assert np.isnan(df["bucket_rho_q"].iloc[-1]) and np.isnan(df["bucket_vega"].iloc[0])
    assert df["bucket_vega"].iloc[1:].notna().all() and df["bucket_rho_q"].iloc[:-1].notna().all()


# ----------------------------------------------------------------------------------------------- explicit buckets


def test_explicit_buckets_partition_a_term_vols_pillars_and_sum_to_the_parallel_vega():
    """Controller ruling (CP5 prep): a bucket (start, end] bumps its inserted end knot AND every pre-existing pillar
    inside it, so explicit buckets partition the pillars and their vegas sum to the parallel vega to first order
    (AC8). Measured 2026-12-04 (QUAD snowball, term vol with pillars inside each bucket, h = 1 vol pt): sum of
    bucket vegas -36.89821 vs parallel -37.01816, rel diff 3.24e-3 (PDE 3.14e-3; QUAD at h = 0.25 pt 2.74e-3, the
    lattice noise). Tolerance 3x the QUAD measurement."""
    surface = TermVolSurface([0.1, 0.2, 0.45, 0.6, 0.8, 1.0], [0.23, 0.22, 0.21, 0.205, 0.2, 0.195])
    product, engine, env = _snowball(), SnowballQuadEngine(), _env(vol=surface)
    buckets = (TenorBucket("a", 0.0, 0.3), TenorBucket("b", 0.3, 0.7), TenorBucket("c", 0.7, 1.0))
    pts = _points(product, env, engine, VEGA, vol_bump=H, tenor_buckets=buckets)
    knotted = surface.with_knots([0.3, 0.7])
    # the facade prices every leg through the bump context resolved on the (converted) base env
    bump_engine = GreeksCalculator()._resolve_bump_engine(product, _with(env, vol_surface=knotted), engine)
    assert pts[0].up_price == bump_engine.price(product, _with(
        env, vol_surface=knotted.pillar_bumped(0.1, H).pillar_bumped(0.2, H).pillar_bumped(0.3, H)))
    parallel = (engine.price(product, _with(env, vol_surface=knotted.parallel_shifted(H)))
                - engine.price(product, _with(env, vol_surface=knotted.parallel_shifted(-H)))) / (2.0 * H)
    assert abs(sum(p.derivative for p in pts) - parallel) <= 9.7e-3 * abs(parallel)


def test_explicit_buckets_partition_carry_pillars():
    curve = DividendCurve([0.1, 0.2, 0.45, 1.0], [0.012, 0.011, 0.01, 0.009])
    env = _env(div=curve)
    buckets = (TenorBucket("a", 0.0, 0.3), TenorBucket("b", 0.3, 0.5))
    pts = _points(CALL, env, BS, RHOQ, carry_bump=Q_H, tenor_buckets=buckets)
    knotted = curve.with_knots([0.3, 0.5])
    assert pts[0].up_price == BS.price(CALL, _with(
        env, div_yield=knotted.pillar_bumped(0.1, Q_H).pillar_bumped(0.2, Q_H).pillar_bumped(0.3, Q_H)))
    # the 1.0 pillar lies beyond the last bucket end: never bumped
    assert pts[1].up_price == BS.price(CALL, _with(
        env, div_yield=knotted.pillar_bumped(0.45, Q_H).pillar_bumped(0.5, Q_H)))


def test_explicit_buckets_partition_a_pillar_within_tolerance_of_a_bucket_start_lands_once():
    """CP5: a pillar within the pillar-match tolerance above a bucket START belongs to the bucket whose END matches
    it (the tolerant end match), never also to the next bucket's interior: every pillar is bumped in exactly one
    slot."""
    from quantark.asset.equity.riskmeasures.bucketed_coordinates.bump_plans import _vol_core, vol_plan

    near = 0.1 + 0.2                      # 0.30000000000000004, within 1e-12 of the 0.3 edge
    surface = TermVolSurface([0.1, near, 0.5, 1.0], [0.2, 0.21, 0.22, 0.23])
    buckets = (TenorBucket("a", 0.0, 0.3), TenorBucket("b", 0.3, 1.0))

    def moves(plan):
        return [[u - v for u, v in zip(s.up.vols, plan.base.vols)] for s in plan.slots]

    for plan in (vol_plan(surface, BucketedBumpShape.PILLAR, buckets, True, 1.0, H),
                 # a mapped edge landing within tolerance of a pillar (a clock map's rounding)
                 _vol_core(surface, BucketedBumpShape.PILLAR, buckets, True, 1.0, H, lambda t: t + 1e-13,
                           wrapped=False)):
        assert plan.base.times == surface.times          # no knot within tolerance of an existing pillar
        per_pillar = np.sum(np.abs(np.array(moves(plan))) > 0.0, axis=0)
        assert per_pillar.tolist() == [1, 1, 1, 1]       # each pillar in exactly one bucket
        assert [m > 0.0 for m in moves(plan)[0]] == [True, True, False, False]


@pytest.mark.parametrize("buckets", [
    (TenorBucket("a", 0.5, 1.0), TenorBucket("b", 0.0, 0.5)),     # unordered
    (TenorBucket("a", 0.0, 0.6), TenorBucket("b", 0.5, 1.0)),     # overlapping
    (TenorBucket("a", 0.0, 0.5), TenorBucket("b", 0.7, 0.7)),     # end <= start
    (TenorBucket("a", 0.4, 0.2),),                                 # end <= start
], ids=["unordered", "overlapping", "empty", "reversed"])
def test_pillar_refuses_buckets_that_do_not_partition(buckets):
    with pytest.raises(ValidationError, match="tenor_buckets"):
        BucketedGreeksRequest(tenor_buckets=buckets)
    if all(b.end > b.start for b in buckets):
        # FORWARD_BUCKET bumps each window on its own: an unordered or overlapping set is a valid request there
        BucketedGreeksRequest(tenor_buckets=buckets, bump_shape=FB)
