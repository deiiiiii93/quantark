"""A futures quote whose implied dividend yield exceeds 100 % a year is recorded and left out of the curve.

Expected q values are written from ``q = r - ln(F / S) / T`` alone.
"""
import logging
import math

import numpy as np
import pytest

from quantark.asset.equity.market import IndexFuturesCurve, IndexFuturesQuote, split_futures_quotes
from quantark.backtest.replay.carry_context import CarryCurveContext
from quantark.backtest.replay.dividend_source import tail_anchor_at, term_dividend_yield
from quantark.param import FlatRateCurve
from quantark.param.carry import CarryCurve
from quantark.param.curve import FuturesQuote, OptionPairQuote, build_carry_curve
from quantark.util.exceptions import ValidationError

SPOT, RATE = 4000.0, FlatRateCurve(0.02)
TIMES = np.linspace(0.02, 3.0, 25)


def quote(contract, days, q):
    t = days / 365.0
    return IndexFuturesQuote(contract, t, SPOT * math.exp((0.02 - q) * t), 300.0)


GOOD = [quote("IF2505", 39, 0.12), quote("IF2506", 74, 0.10), quote("IF2509", 165, 0.08)]
CRASH = quote("IF2504", 11, 1.04)
CHAIN = [CRASH, *GOOD]


class Options:
    """An artifact whose option forwards carry a flat 6 % dividend."""

    def implied_q_pillars(self, rate):
        return [0.5, 0.75, 1.0], [0.06, 0.06, 0.06]


def dividend(quotes, rule, **kwargs):
    return term_dividend_yield(quotes, spot=SPOT, rate_curve=RATE, extrapolation=rule, artifact=Options(), **kwargs)


def yields(curve):
    return [float(curve.dividend_yield(t, RATE)) for t in TIMES]


def test_the_quotes_are_split_once_warned_and_recorded(caplog):
    with caplog.at_level(logging.WARNING):
        kept, dropped = split_futures_quotes(CHAIN, spot=SPOT, rate_curve=RATE)
    assert list(kept) == GOOD
    (gone,) = dropped
    assert (gone.contract, gone.maturity, gone.price, gone.spot) == ("IF2504", CRASH.maturity, CRASH.price, SPOT)
    assert gone.implied_yield == pytest.approx(1.04, abs=1e-12)
    (message,) = [r.getMessage() for r in caplog.records]
    assert "IF2504" in message and "104.0" in message
    caplog.clear()
    assert split_futures_quotes(GOOD, spot=SPOT, rate_curve=RATE) == (tuple(GOOD), ())
    assert not caplog.records


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_one_hundred_percent_is_the_last_yield_kept(sign):
    edge = [IndexFuturesQuote("A", 0.25, 100.0, 1.0)]
    for q, stays in ((sign * 1.0, True), (sign * 1.0001, False)):
        spot = 100.0 * math.exp(q * 0.25)
        kept, dropped = split_futures_quotes(edge, spot=spot, rate_curve=FlatRateCurve(0.0))
        assert (len(kept), len(dropped)) == ((1, 0) if stays else (0, 1))


@pytest.mark.parametrize("rule", ["flat_q", "flat_q_log_linear", "flat_forward_carry", "surface_forward_carry",
                                  "surface_long_slope_carry", "surface_slope_only_carry"])
def test_every_rule_gives_the_curve_of_the_chain_without_the_quote(rule, caplog):
    with caplog.at_level(logging.WARNING):
        curve = dividend(CHAIN, rule)
    assert len(caplog.records) == 1
    assert yields(curve) == yields(dividend(GOOD, rule))


def test_a_chain_with_no_quote_left_raises():
    with pytest.raises(ValidationError, match="no futures quote"):
        dividend([CRASH], "flat_forward_carry")
    with pytest.raises(ValidationError, match="no futures quote"):
        CarryCurveContext(quotes=(CRASH,), spot=SPOT, rate_curve=RATE, extrapolation="flat_q", underlying="IF",
                          valuation_date=None)


def test_the_index_curve_and_the_carry_curve_drop_it_too():
    curve = IndexFuturesCurve("IF", SPOT, CHAIN)
    admitted = curve.admitted(RATE)
    assert [q.contract for q in admitted.quotes] == ["IF2505", "IF2506", "IF2509"]
    assert [d.contract for d in admitted.dropped_quotes] == ["IF2504"]
    assert admitted.admitted(RATE) is admitted
    carry = CarryCurve.from_index_futures(curve, RATE)
    assert carry.nodes == CarryCurve.from_index_futures(IndexFuturesCurve("IF", SPOT, GOOD), RATE).nodes
    assert [d.contract for d in carry.dropped_quotes] == ["IF2504"]
    assert carry.with_nodes(carry.nodes).dropped_quotes == carry.dropped_quotes
    assert IndexFuturesCurve("IF", SPOT, [CRASH, GOOD[0]]).to_dividend_yield_curve(RATE) is not None  # one node left


def test_the_carry_bootstrap_drops_futures_but_not_option_pairs():
    quotes = [FuturesQuote(price=q.price, tenor_years=q.maturity) for q in CHAIN]
    curve = build_carry_curve(SPOT, quotes, RATE)
    assert curve.nodes == build_carry_curve(SPOT, quotes[1:], RATE).nodes
    assert len(curve.dropped_quotes) == 1
    t = CRASH.maturity
    pair = OptionPairQuote(strike=SPOT, call_price=0.0, put_price=(SPOT - CRASH.price) * math.exp(-0.02 * t), tenor_years=t)
    assert len(build_carry_curve(SPOT, [pair, *quotes[1:]], RATE).nodes) == 4


@pytest.mark.parametrize("rule", ["flat_q", "flat_q_log_linear", "flat_forward_carry"])
def test_a_bump_never_moves_a_quote_in_or_out(rule):
    """q = 99 %: kept by the market, pushed past 100 % by a 1 % spot move. The scenario prices with the node."""
    near = quote("IF2504", 11, 0.99)
    context = CarryCurveContext(quotes=(near, *GOOD), spot=SPOT, rate_curve=RATE, extrapolation=rule,
                                underlying="IF", valuation_date=None)
    assert context.dropped_quotes == ()
    moved = context.with_spot(SPOT * 1.01)
    q = moved.implied_yield("IF2504")
    assert moved.contracts == context.contracts and q == pytest.approx(0.99 + math.log(1.01) * 365 / 11)
    assert float(moved.dividend().dividend_yield(near.maturity, RATE)) == pytest.approx(q, abs=1e-12)
    index = IndexFuturesCurve("IF", SPOT, [near, *GOOD]).admitted(RATE).bump_contract("IF2504", -20.0)
    assert float(index.to_dividend_yield_curve(RATE).dividend_yield(near.maturity, RATE)) > 1.0
    crashed = CarryCurveContext(quotes=tuple(CHAIN), spot=SPOT, rate_curve=RATE, extrapolation="flat_q",
                                underlying="IF", valuation_date=None)
    assert crashed.contracts == ("IF2505", "IF2506", "IF2509")
    assert [d.contract for d in crashed.with_spot(SPOT * 0.99).dropped_quotes] == ["IF2504"]


def test_the_tail_anchor_reads_the_quotes_that_are_kept():
    far = [*GOOD, quote("IF2512", 256, -1.2)]
    context = CarryCurveContext(quotes=tuple(far), spot=SPOT, rate_curve=RATE, extrapolation="flat_q_log_linear",
                                underlying="IF", valuation_date=None).anchored(5000 / 365.0)
    assert context.tail_anchor == tail_anchor_at(GOOD, spot=SPOT, rate_curve=RATE, horizon=5000 / 365.0)


def test_the_futures_delta_buckets_skip_the_dropped_contract():
    from quantark.asset.equity.engine.analytical import BlackScholesEngine
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.asset.equity.riskmeasures import GreeksCalculator
    from quantark.param import FlatDividendYield, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment
    from quantark.util.enum import OptionType
    from datetime import datetime

    env = PricingEnvironment(spot_quote=SpotQuote(SPOT), vol_surface=FlatVolSurface(0.2), rate_curve=RATE,
                             div_yield=FlatDividendYield(0.05), valuation_date=datetime(2025, 4, 7))
    option = EuropeanVanillaOption(strike=SPOT, maturity=0.3, option_type=OptionType.PUT)

    def rows(chain, measure):
        return getattr(GreeksCalculator(), measure)(option, env, BlackScholesEngine(),
                                                    IndexFuturesCurve("IF", SPOT, chain))

    for measure in ("calculate_futures_delta_buckets", "calculate_futures_rhoq_buckets"):
        assert rows(CHAIN, measure) == rows(GOOD, measure)
        (only,) = rows([CRASH, GOOD[0]], measure)                # one contract left: it carries the whole exposure
        assert only["contract"] == "IF2505" and any(abs(only.get(k, 0.0)) > 0.0 for k in ("delta_bucket", "rhoq_bucket"))
