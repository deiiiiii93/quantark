"""SA-CVA exposure on term-structure dividends: the paths drift on the forward dividend and the as-of repricer rolls
the dividend curve, so discounted values are martingales at every node."""

from dataclasses import replace

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical.black_scholes_engine import BlackScholesEngine
from quantark.param import CurveInterpolation, FlatDividendYield, FlatRateCurve, ZeroCurve
from quantark.param.carry.dividend import DividendCurve, futures_quote_carry
from quantark.param.extrapolation import RateExtrapolation
from quantark.sacva.exposure.asof import equity_asof_env
from quantark.sacva.exposure.paths import StatePathGenerator
from quantark.sacva.exposure.simulator import MonteCarloExposureConfig, MonteCarloExposureEngine
from quantark.sacva.portfolio.netting import NettingSet
from quantark.sacva.portfolio.trade import CVATrade
from quantark.sacva.models.enums import RiskClass
from quantark.sacva.portfolio.trade_portfolio import CVATradePortfolio
from quantark.util.exceptions import ValidationError
from sacva import test_sacva_ir_delta as vanilla
from sacva import test_sacva_phoenix_exposure as phoenix
from sacva import test_sacva_snowball_exposure as snowball

TERM_Q = DividendCurve([0.25, 0.5, 1.0, 2.0, 3.0], [0.10, 0.07, 0.04, 0.03, 0.02])
TERM_R = ZeroCurve([(0.25, 0.01), (0.5, 0.02), (1.0, 0.05), (5.0, 0.05)], CurveInterpolation.LINEAR_ZERO,
                   RateExtrapolation.FLAT_ZERO_RATE)
FLAT_R = FlatRateCurve(0.03)


def _call_trade(rate, div, trade_id="c", strike=100.0):
    env = replace(vanilla._term_env(), rate_curve=rate, div_yield=div)
    return CVATrade(trade_id, vanilla._call(strike), BlackScholesEngine(), env, 1.0, "USD")


def _compute(cp, num_paths=10000, n_steps=12):
    return MonteCarloExposureEngine(MonteCarloExposureConfig(num_paths=num_paths, n_steps=n_steps, seed=5)).compute(cp)


@pytest.mark.parametrize("rate, div", [
    (FLAT_R, TERM_Q), (vanilla._term_curve(), TERM_Q), (TERM_R, TERM_Q),
    (TERM_R, futures_quote_carry(spot=100.0, maturity=1.0, price=97.0, rate_curve=TERM_R)),
], ids=["flat_rate", "term_rate", "short_term_rate", "futures_carry"])
def test_a_long_calls_discounted_exposure_is_its_price_at_every_node(rate, div):
    """A long call is never negative, so its discounted EPE is the price at every node. A flat drift at the horizon
    yield was up to 8.5% off with TERM_Q."""
    trade = _call_trade(rate, div)
    profile = _compute(vanilla._cp(trade))
    price = trade.engine.price(trade.product, trade.env)
    np.testing.assert_allclose(profile.epe_discounted, price, rtol=0.03)


@pytest.mark.parametrize("rate, div", [(FLAT_R, TERM_Q), (TERM_R, FlatDividendYield(0.04)), (TERM_R, TERM_Q)],
                         ids=["term_div", "term_rate", "both"])
@pytest.mark.parametrize("module", [snowball, phoenix], ids=["snowball", "phoenix"])
def test_an_autocallables_paths_have_the_curves_forwards(module, rate, div, monkeypatch):
    """The backward surfaces are priced on the term curves; the paths used one flat rate and yield, the horizon's."""
    trade = module._snowball_trade(quantity=1.0) if module is snowball else module._trade(module._phoenix())
    trade = replace(trade, env=replace(trade.env, rate_curve=rate, div_yield=div))
    seen = {}
    generate = StatePathGenerator.generate

    def record(self):
        paths = generate(self)
        seen.update(times=self.grid_times, spots=paths[self.keys[0]])
        return paths

    monkeypatch.setattr(StatePathGenerator, "generate", record)
    _compute(module._counterparty([trade]))
    for j, t in enumerate(seen["times"]):
        t = float(t)
        carry = 0.0 if t == 0.0 else (trade.env.get_rate(t) - trade.env.get_div_yield(t)) * t
        spots = seen["spots"][:, j]
        error = spots.std() / np.sqrt(len(spots))
        assert abs(spots.mean() - trade.env.spot * np.exp(carry)) <= 4.0 * error + 1e-9, t


def test_interest_rate_delta_runs_on_a_term_dividend():
    """The IR delta run used to refuse one; on a dividend curve at one level it is the flat dividend's."""
    def capital(div):
        trade = replace(_call_trade(vanilla._term_curve(), div), equity_bucket=5)
        return vanilla._engine(num_paths=2000).compute(CVATradePortfolio([vanilla._cp(trade)], []))

    flat, level, term = (capital(d) for d in (FlatDividendYield(0.03), DividendCurve([1.0, 3.0], [0.03, 0.03]), TERM_Q))

    def ir(result):
        return np.array([s.s_cva for s in result.sensitivities if s.risk_class is RiskClass.INTEREST_RATE])

    np.testing.assert_allclose(ir(level), ir(flat), rtol=1e-9)
    assert len(ir(term)) == 5 and np.all(np.isfinite(ir(term))) and not np.allclose(ir(term), ir(flat), rtol=1e-3)


def test_the_as_of_environment_reads_the_forward_dividend():
    env = replace(vanilla._term_env(), div_yield=TERM_Q)
    later = equity_asof_env(env, 100.0, 1.0)
    for tau in (0.25, 1.0, 2.0):
        expected = (TERM_Q.dividend_yield(1.0 + tau, None) * (1.0 + tau) - TERM_Q.dividend_yield(1.0, None)) / tau
        assert later.get_div_yield(tau) == pytest.approx(expected, rel=1e-12)
    flat = FlatDividendYield(0.03)
    assert equity_asof_env(replace(env, div_yield=flat), 100.0, 1.0).div_yield is flat


def test_trades_on_one_underlying_must_share_the_whole_dividend_curve():
    """Two curves that agree at the horizon and differ before it are two processes for one underlying."""
    other = DividendCurve([0.25, 0.5, 1.0, 2.0, 3.0], [0.02, 0.02, 0.02, 0.02, 0.02])
    trades = [_call_trade(FLAT_R, TERM_Q, "a"), _call_trade(FLAT_R, other, "b", strike=90.0)]
    cp = replace(vanilla._cp(trades[0]), netting_sets=[NettingSet("n", trades)])
    with pytest.raises(ValidationError, match="must agree on spot/rate/div/vol"):
        _compute(cp, num_paths=100)


def test_a_flat_portfolio_keeps_the_scalar_drift():
    env = replace(vanilla._term_env(), rate_curve=FLAT_R, div_yield=FlatDividendYield(0.03))
    times = np.linspace(0.0, 3.0, 13)
    engine = MonteCarloExposureEngine()
    assert engine._step_forwards(["A"], {"A": env}, times) == (None, None)
    assert engine._step_forwards(["A"], {"A": replace(env, div_yield=None)}, times) == (None, None)
    _, divs = engine._step_forwards(["A"], {"A": replace(env, div_yield=TERM_Q)}, times)
    total = float(np.sum(divs[0] * np.diff(times)))
    assert total == pytest.approx(TERM_Q.dividend_yield(3.0, None) * 3.0, rel=1e-12)
