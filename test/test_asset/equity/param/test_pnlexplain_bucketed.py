"""Spec test 9: tenor-vega bucket rows replace the scalar vega row and sum to it within FD
tolerance; dividend-held key-rate rows replace the scalar rho the same way (patch spec §6)."""
from datetime import datetime

import pytest

from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param import CurveInterpolation, ZeroCurve, TermVolSurface
from quantark.param.extrapolation import RateExtrapolation
from quantark.param.carry import FlatDividendYield
from quantark.pnlexplain import ExplainMethod, Factor, PnLExplainConfig, RowKind, ValuationSnapshot, explain
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType
from quantark.util.exceptions import ValidationError

T0, T1 = datetime(2026, 6, 26), datetime(2026, 6, 29)
ENG = BlackScholesEngine()


def _env(spot, date, vols, rates, times=(0.5, 1.0, 2.0)):
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=spot),
        vol_surface=TermVolSurface(times=list(times), vols=list(vols)),
        rate_curve=ZeroCurve(list(zip([0.5, 1.0, 2.0], rates)),
                             CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE),
        div_yield=FlatDividendYield(div_yield=0.01), valuation_date=date)


def _snaps(env1=None):
    s0 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
                           ENG, _env(100.0, T0, (0.20, 0.22, 0.24), (0.030, 0.032, 0.034)), date=T0)
    e1 = env1 if env1 is not None else _env(101.0, T1, (0.21, 0.225, 0.24), (0.031, 0.032, 0.035))
    s1 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0 - 3 / 365),
                           ENG, e1, date=T1)
    return s0, s1


def test_bucket_rows_replace_scalar_vega_and_reconcile():
    s0, s1 = _snaps()
    scalar = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical"))
    bucketed = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True))
    terms = [r.term for r in bucketed.rows if r.method is ExplainMethod.TAYLOR]
    assert "vega" not in terms and "rho" not in terms                   # both scalar rows replaced
    assert bucketed.metadata["bucketed_factors"] == ("rate", "vol")
    vega_rows = [r for r in bucketed.rows if r.term.startswith("vega.") and r.kind is RowKind.COMPONENT]
    assert [r.term for r in vega_rows] == ["vega.0.5", "vega.1", "vega.2"]        # each pillar exactly once
    assert len(terms) == len(set(terms))
    assert all("tenor" in r.moves for r in vega_rows)
    scalar_vega = [r for r in scalar.rows if r.term == "vega"][0].pnl
    assert sum(r.pnl for r in vega_rows) == pytest.approx(scalar_vega, rel=5e-2, abs=1e-6)
    assert bucketed.reconcile(ExplainMethod.TAYLOR) == pytest.approx(0.0, abs=1e-12)
    # bucket rows sit where the scalar vega row would have been (right after delta)
    assert terms.index("vega.0.5") == terms.index("delta") + 1
    # rate buckets (dividend-held) take the scalar rho slot, exactly as tenor vega does
    kr = [r for r in bucketed.rows if r.term.startswith("rate_keyrate.")]
    assert [r.term for r in kr] == ["rate_keyrate.0.5", "rate_keyrate.1", "rate_keyrate.2", "rate_keyrate.parallel"]
    assert all(r.kind is RowKind.COMPONENT and r.metadata["convention"] == "dividend_held" for r in kr[:-1])
    par = kr[-1]
    assert par.kind is RowKind.INFORMATIONAL and "sum_of_buckets" in par.metadata and "reconciles" in par.metadata
    # the standard stencil is delta, vega, theta, rho, dividend_rho, ...: the rate buckets sit in rho's
    # slot, after theta and its informational sub-rows and before dividend_rho
    assert terms.index("theta") < terms.index("rate_keyrate.0.5") < terms.index("dividend_rho")
    assert terms.index("rate_keyrate.parallel") == terms.index("rate_keyrate.0.5") + 3
    # the parallel row's move IS the scalar rate move (same coordinate), never a fabricated zero
    scalar_rho = [r for r in scalar.rows if r.term == "rho"][0]
    assert par.moves["rate_pct"] == pytest.approx(scalar_rho.moves["rate_pct"], rel=1e-12)
    assert par.moves["rate_pct"] != 0.0
    # the scalar Taylor rows are unchanged by the opt-in
    for term in ("delta", "gamma", "theta"):
        a = [r for r in scalar.rows if r.term == term][0].pnl
        b = [r for r in bucketed.rows if r.term == term][0].pnl
        assert a == pytest.approx(b, abs=1e-12)


def test_parallel_rate_move_buckets_sum_to_the_scalar_rho_pnl():
    s0, s1 = _snaps(_env(101.0, T1, (0.21, 0.225, 0.24), (0.031, 0.033, 0.035)))    # +10bp everywhere
    scalar = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical"))
    bucketed = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True))
    rho_pnl = [r for r in scalar.rows if r.term == "rho"][0].pnl
    buckets = [r for r in bucketed.rows if r.term.startswith("rate_keyrate.") and r.kind is RowKind.COMPONENT]
    assert rho_pnl != 0.0
    assert sum(r.pnl for r in buckets) == pytest.approx(rho_pnl, rel=5e-2)
    assert bucketed.reconcile(ExplainMethod.TAYLOR) == pytest.approx(0.0, abs=1e-12)


def test_parallel_keyrate_row_requires_the_scalar_rate_move():
    """No tenor at the coordinate => no defined parallel move => ValidationError, not a zero row."""
    import dataclasses
    from types import SimpleNamespace
    from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
    from quantark.pnlexplain.equity.bucketed import bucketed_rows
    from quantark.pnlexplain.equity.coordinate import resolve_coordinate
    from quantark.pnlexplain.equity.factor_diff import build_factor_moves
    s0, s1 = _snaps()
    coord = resolve_coordinate(s0.product, 100.0, s1.product, s1.pricing_env)
    moves = build_factor_moves(s0, s1, coord, engine_alive_t1=ENG, lifecycle_changed=False)
    from quantark.asset.equity.param import EngineParams
    bump = EngineParams().get_effective_bump_config()
    cache = SimpleNamespace(snap0=s0, snap1=s1, moves=moves, bump_engine_t0=ENG)
    rows, covered = bucketed_rows(cache, GreeksCalculator(), bump, "instrument")
    assert covered == frozenset({Factor.VOL, Factor.RATE}) and Factor.RATE in rows
    broken = dataclasses.replace(moves, d_rate=None,
                                 coordinate=dataclasses.replace(coord, tenor_t1=None))
    cache_broken = SimpleNamespace(snap0=s0, snap1=s1, moves=broken, bump_engine_t0=ENG)
    with pytest.raises(ValidationError, match="parallel key-rate"):
        bucketed_rows(cache_broken, GreeksCalculator(), bump, "instrument")


def test_bucketed_honours_configured_bumps():
    from quantark.asset.equity.param import BumpConfig, EngineParams
    s0, s1 = _snaps()
    params = EngineParams(bump_config=BumpConfig(vol_bump=0.02, rate_bump=0.0005))
    res = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True, params=params))
    vega_rows = [r for r in res.rows if r.term.startswith("vega.")]
    kr_rows = [r for r in res.rows if r.term.startswith("rate_keyrate.")]
    assert vega_rows and kr_rows
    assert all(r.metadata["bump_size"] == pytest.approx(0.02) for r in vega_rows)
    assert all(r.metadata["bump_size"] == pytest.approx(0.0005) for r in kr_rows)


def test_bucketed_samples_t1_on_t0_pillars():
    """A differing t1 grid is allowed: the t1 surface is read at the t0 pillars (spec §7.6)."""
    finer = _env(101.0, T1, (0.205, 0.21, 0.225, 0.24, 0.25), (0.031, 0.032, 0.035),
                 times=(0.25, 0.5, 1.0, 2.0, 3.0))
    s0, s1 = _snaps(env1=finer)
    res = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True))
    vega_rows = [r for r in res.rows if r.term.startswith("vega.")]
    assert [r.term for r in vega_rows] == ["vega.0.5", "vega.1", "vega.2"]          # t0 pillars
    for row in vega_rows:
        tau = row.metadata["pillar"]
        expected = (finer.get_vol(100.0, tau) - s0.pricing_env.get_vol(100.0, tau)) * 100.0
        assert row.moves["vol_pts"] == pytest.approx(expected)
    assert res.reconcile(ExplainMethod.TAYLOR) == pytest.approx(0.0, abs=1e-12)


def test_bucketed_rejects_mismatched_structures():
    s0, s1 = _snaps()
    flat = ValuationSnapshot(s1.product, ENG, PricingEnvironment(
        spot_quote=SpotQuote(spot=101.0), vol_surface=FlatVolSurface(0.22),
        rate_curve=FlatRateCurve(rate=0.032), div_yield=FlatDividendYield(div_yield=0.01),
        valuation_date=T1), date=T1)
    with pytest.raises(ValidationError):
        explain(s0, flat, config=PnLExplainConfig(bucketed=True))
    # flat objects on BOTH sides keep the scalar rows (nothing to bucket)
    flat0 = ValuationSnapshot(s0.product, ENG, PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(0.20),
        rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(div_yield=0.01),
        valuation_date=T0), date=T0)
    res = explain(flat0, flat, config=PnLExplainConfig(bucketed=True))
    terms = [r.term for r in res.rows if r.method is ExplainMethod.TAYLOR]
    assert "vega" in terms and "rho" in terms and res.metadata["bucketed_factors"] == ()


def _model_only_env(spot, date, vols, rates):
    """Same curve, but every pillar is a MODEL node: rate_keyrate emits no bucket."""
    from quantark.param.node_roles import NodeRole
    env = _env(spot, date, vols, rates)
    env.rate_curve = ZeroCurve(list(zip([0.5, 1.0, 2.0], rates)), CurveInterpolation.LINEAR_ZERO,
                               RateExtrapolation.FLAT_ZERO_RATE, node_roles=[NodeRole.MODEL] * 3)
    return env


def test_a_curve_with_no_calibrated_pillars_keeps_the_scalar_rho():
    """Buckets take the rho slot only when they have a COMPONENT row (Kimi review 2026-09-03).

    rate_keyrate always appends the INFORMATIONAL parallel point, so covering RATE on its own
    would drop the scalar rho and leave the whole rate move in `unexplained`.
    """
    s0 = ValuationSnapshot(
        EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0), ENG,
        _model_only_env(100.0, T0, (0.20, 0.22, 0.24), (0.030, 0.032, 0.034)), date=T0)
    s1 = ValuationSnapshot(
        EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0 - 3 / 365), ENG,
        _model_only_env(101.0, T1, (0.21, 0.225, 0.24), (0.031, 0.033, 0.035)), date=T1)
    res = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True))
    terms = {r.term: r for r in res.rows}
    assert not any(t.startswith("rate_keyrate.") and terms[t].kind is RowKind.COMPONENT for t in terms)
    assert "rho" in terms and terms["rho"].kind is RowKind.COMPONENT and terms["rho"].pnl != 0.0
    assert "rate" not in res.metadata["bucketed_factors"]
    assert "rate_keyrate.parallel" in terms                      # still reported, informational
    assert terms["rate_keyrate.parallel"].kind is RowKind.INFORMATIONAL
    assert res.reconcile(ExplainMethod.TAYLOR) == pytest.approx(0.0, abs=1e-12)
    # vega buckets are unaffected: they have component rows
    assert "vol" in res.metadata["bucketed_factors"]


def test_a_stencil_without_the_scalar_slot_does_not_claim_its_buckets():
    """Buckets are spliced into a scalar term's slot; without that term they cannot be emitted."""
    s0, s1 = _snaps()
    res = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True,
                                                  stencil=("delta", "theta")))
    assert res.metadata["bucketed_factors"] == ()
    assert not any(r.term.startswith("rate_keyrate.") or r.term.startswith("vega.") for r in res.rows)


def _env_zc(spot, date, vols, rates, times=(0.5, 1.0, 2.0)):
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=spot),
        vol_surface=TermVolSurface(times=list(times), vols=list(vols)),
        rate_curve=ZeroCurve(list(zip([0.5, 1.0, 2.0], rates)), interpolation=CurveInterpolation.LINEAR_ZERO,
                             extrapolation=RateExtrapolation.FLAT_ZERO_RATE),
        div_yield=FlatDividendYield(div_yield=0.01), valuation_date=date)


def test_bucketed_rate_keyrate_rows_on_a_zero_curve():
    s0 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
                           ENG, _env_zc(100.0, T0, (0.20, 0.22, 0.24), (0.030, 0.032, 0.034)), date=T0)
    s1 = ValuationSnapshot(EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0 - 3 / 365),
                           ENG, _env_zc(101.0, T1, (0.21, 0.225, 0.24), (0.031, 0.033, 0.035)), date=T1)
    scalar = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical"))
    bucketed = explain(s0, s1, config=PnLExplainConfig(greeks_method="numerical", bucketed=True))
    rho_pnl = [r for r in scalar.rows if r.term == "rho"][0].pnl
    buckets = [r for r in bucketed.rows if r.term.startswith("rate_keyrate.") and r.kind is RowKind.COMPONENT]
    assert len(buckets) == 3 and rho_pnl != 0.0
    assert sum(r.pnl for r in buckets) == pytest.approx(rho_pnl, rel=5e-2)
    assert bucketed.reconcile(ExplainMethod.TAYLOR) == pytest.approx(0.0, abs=1e-12)
