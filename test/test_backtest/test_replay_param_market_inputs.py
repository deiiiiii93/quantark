"""The replay and its dashboard build day markets from ``quantark.param`` types (spec D11; 0.19.0 params form).

The flat signed carry is the params ``FlatDividendYield(q, bound=None)`` on both clocks (it was the replay's own
signed-yield classes before 0.19.0): no invented market type, finiteness the only check (0.19.0 A7 -- the implied
carry near a hedge contract's expiry exceeds 1, and such a day prices bitwise as before). The basis is derived from
the carry and the rate (0.19.0), so the replay builds no basis object.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

from quantark.backtest.replay import BookAutocallableBacktestEngine, ReplayBacktestEngine
from quantark.backtest.replay.product_replay import ProductReplay
from quantark.param.carry import FlatDividendYield
from quantark.util.exceptions import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden.replay_golden import fixtures  # noqa: E402


class _Spy:
    """Delegating pricing engine that records every env of the day loop."""

    def __init__(self, inner):
        self.inner = inner
        self.envs = []

    def price(self, product, env, **kwargs):
        self.envs.append(env)
        return self.inner.price(product, env, **kwargs)

    def calculate_greeks(self, product, env, **kwargs):
        self.envs.append(env)
        return self.inner.calculate_greeks(product, env, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _innermost(obj):
    while getattr(obj, "inner", None) is not None:
        obj = obj.inner
    return obj


def test_the_calendar_day_replay_prices_on_a_flat_dividend_yield():
    engine = BookAutocallableBacktestEngine(fixtures.make_book_config())
    inner = getattr(engine, "_inner", engine)
    spy = _Spy(inner._pricing_engines[0])
    inner._pricing_engines[0] = spy
    engine.run()
    assert spy.envs
    assert {type(env.div_yield) for env in spy.envs} == {FlatDividendYield}


def test_the_clock_replay_prices_on_a_wrapped_flat_dividend_yield():
    from test_backtest import test_replay_trading_clock as T

    t0 = T.SSE_WINDOW[0]
    config = T._book([(T.dated_snowball(T.SSE, t0), -1.0)], T._market(T.SSE_WINDOW), T._engine_config("quad", T._clock()),
                     calculate_event_probabilities=False)
    engine = ReplayBacktestEngine(config)
    spy = _Spy(engine._pricing_engines[0])
    engine._pricing_engines[0] = spy
    engine.run()
    assert spy.envs
    assert {type(_innermost(env.div_yield)) for env in spy.envs} == {FlatDividendYield}


def _replay(clock=None):
    from test_backtest import test_replay_trading_clock as T

    t0 = T.SSE_WINDOW[0]
    return ProductReplay(
        product=T.dated_snowball(T.SSE, t0), product_quantity=-1.0, has_lifecycle=True, lifecycle=None,
        surface_engine=None, event_stats_engine=None, engine_config=T._engine_config("quad", clock),
        market_data=T._market(T.SSE_WINDOW), start_date=pd.Timestamp(t0), underlying=T.UNDERLYING, actions_sink=[],
        event_prob_sink=[], daily_event_sink=[], surfaces_sink=[])


@pytest.mark.parametrize("clocked", [False, True])
def test_flat_dividend_is_a_flat_dividend_yield_on_both_clocks(clocked):
    from test_backtest.test_replay_trading_clock import _clock

    replay = _replay(_clock() if clocked else None)
    q = replay.flat_dividend(-0.0371)
    assert type(q) is FlatDividendYield and q.bound is None
    assert q.dividend_yield(0.5, None) == -0.0371


def test_a_large_carry_is_still_the_params_flat_yield_and_only_non_finite_fails():
    """0.19.0 A7 supersedes the 0.18.2-draft |q| <= 1 refusal: the replay's flat carry is unbounded but finite."""
    replay = _replay()
    q = replay.flat_dividend(1.25)
    assert type(q) is FlatDividendYield and q.bound is None and q.div_yield == 1.25
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            replay.flat_dividend(bad)


def test_the_dashboard_snapshot_env_is_built_from_params_types():
    from test_backtest.test_otc_autocallable_dashboard import _backtest_config
    from quantark.backtest.replay import AutocallableBacktestEngine
    from quantark.backtest.replay.dashboard import AutocallableBacktestDashboard

    results = AutocallableBacktestEngine(_backtest_config()).run()
    states = results.states_df
    env = AutocallableBacktestDashboard(results)._pricing_env_for_date(states.index[0], states)
    assert type(env.div_yield) is FlatDividendYield and env.div_yield.bound is None
