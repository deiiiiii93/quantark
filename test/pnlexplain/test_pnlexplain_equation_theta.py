"""Equation view of theta as PnL-explain sub-rows (spec .ship/2026-12-10-theta-equation-view, Decision 12 / AC10)."""

from datetime import datetime

import pytest

from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.asset.equity.product.option.european_vanilla_option import EuropeanVanillaOption
from quantark.asset.equity.riskmeasures.greeks.theta_decomposition import EQUATION_THETA_NAMES
from quantark.param import FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.carry import FlatDividendYield
from quantark.pnlexplain import ExplainMethod, PnLExplainConfig, ValuationSnapshot, explain
from quantark.pnlexplain.config import resolved_subrows
from quantark.pnlexplain.base import RowKind
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.enum import OptionType

CALL = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0)
ENGINE = BlackScholesEngine()
T0, T1 = datetime(2026, 6, 26), datetime(2026, 6, 29)  # Fri -> Mon
SUMMING = ("diffusion_theta", "funding_theta", "dividend_theta", "event_theta", "theta_residual")
BASE_STENCIL = ["delta", "gamma", "vega", "theta", "rho", "dividend_rho"]


def _env(date, spot=100.0, vol=0.2):
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=spot), vol_surface=FlatVolSurface(vol), rate_curve=FlatRateCurve(0.03),
        div_yield=FlatDividendYield(0.02), valuation_date=date, calendar=create_calendar(CalendarType.CHINA_SSE),
    )


def _explain(config):
    rolled = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0 - 3 / 365)
    return explain(ValuationSnapshot(CALL, ENGINE, _env(T0), date=T0),
                   ValuationSnapshot(rolled, ENGINE, _env(T1, spot=101.0, vol=0.21), date=T1),
                   config=config)


def _taylor_rows(result):
    return {r.term: r for r in result.rows if r.method is ExplainMethod.TAYLOR}


def test_named_stencils_keep_their_subrows():
    assert resolved_subrows(PnLExplainConfig()) == ("r_theta", "q_theta", "convexity_theta")
    extended = resolved_subrows(PnLExplainConfig(stencil="extended"))
    assert extended == ("r_theta", "q_theta", "convexity_theta", "gamma_theta")


def test_explicit_stencil_resolves_the_equation_subrows():
    cfg = PnLExplainConfig(stencil=BASE_STENCIL + list(EQUATION_THETA_NAMES))
    assert resolved_subrows(cfg) == EQUATION_THETA_NAMES


@pytest.mark.parametrize("time_term, clock", [("exact_gap", None), ("per_step", "1d")])
def test_equation_subrows_reconcile_to_the_time_base(time_term, clock):
    cfg = PnLExplainConfig(stencil=BASE_STENCIL + list(EQUATION_THETA_NAMES), time_term=time_term, clock=clock)
    rows = _taylor_rows(_explain(cfg))
    for name in EQUATION_THETA_NAMES:
        assert rows[name].kind is RowKind.INFORMATIONAL
    if time_term == "exact_gap":
        base = rows["theta_contract"].pnl
    else:
        base = rows["theta"].pnl
    total = sum(rows[n].pnl for n in SUMMING)
    assert total == pytest.approx(base, abs=1e-12 * max(1.0, abs(base)))
    assert rows["carry_theta"].pnl + rows["discount_theta"].pnl == pytest.approx(
        rows["funding_theta"].pnl + rows["dividend_theta"].pnl, abs=1e-12 * max(1.0, abs(base)))
    # a Fri->Mon vanilla: the equation explains the contract theta to step-error size
    assert abs(rows["theta_residual"].pnl) <= 6e-3 * max(abs(rows[n].pnl) for n in SUMMING[:3])


def test_equation_subrows_alongside_the_zeroed_carry_rows():
    cfg = PnLExplainConfig(stencil=BASE_STENCIL + ["r_theta", "q_theta", "convexity_theta", "funding_theta"])
    rows = _taylor_rows(_explain(cfg))
    assert {"r_theta", "q_theta", "convexity_theta", "funding_theta"} <= set(rows)
    assert "diffusion_theta" not in rows


def test_routing_matches_the_r_theta_subrows():
    for method in ("auto", "numerical"):
        a = _explain(PnLExplainConfig(stencil=BASE_STENCIL + ["r_theta"], greeks_method=method))
        b = _explain(PnLExplainConfig(stencil=BASE_STENCIL + ["funding_theta"], greeks_method=method))
        assert a.metadata["route"] == b.metadata["route"]
        rows_a, rows_b = _taylor_rows(a), _taylor_rows(b)
        for term in BASE_STENCIL:
            assert rows_a[term].pnl == rows_b[term].pnl


def test_analytical_route_behaves_like_the_r_theta_subrows():
    outcomes = []
    for sub in ("r_theta", "funding_theta"):
        try:
            _explain(PnLExplainConfig(stencil=BASE_STENCIL + [sub], greeks_method="analytical"))
            outcomes.append(None)
        except Exception as exc:  # noqa: BLE001 -- the comparison is the point
            outcomes.append(type(exc))
    assert outcomes[0] == outcomes[1]


def test_default_config_has_no_equation_rows():
    rows = _taylor_rows(_explain(PnLExplainConfig()))
    assert not set(EQUATION_THETA_NAMES) & set(rows)
