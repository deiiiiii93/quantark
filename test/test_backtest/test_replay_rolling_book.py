"""Rolling issuance, whole-hand hedging and the continuous flat carry in the replay (spec 2026-12-15 C2, C4, C5)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import bucket_hedge_fixtures as fixtures
from quantark.backtest.replay import (
    AutocallableEngineConfig,
    ReplayBacktestConfig,
    ReplayBacktestEngine,
    ReplayProduct,
)
from quantark.backtest.replay.config import HedgeSpec
from quantark.hedging import (
    FuturesBucketHedgeStrategy,
    NextQuarterRollPolicy,
    ProportionalFuturesDeltaHedgeStrategy,
)
from quantark.util.exceptions import ValidationError

DAYS = [str(d.date()) for d in pd.bdate_range("2024-01-02", "2024-01-26")]
SECOND = pd.Timestamp("2024-01-10")
LISTING = pd.Timestamp("2024-01-18")
#: A quarter month that lists on ``LISTING``: before it the longest contract is IM2403.
CHAIN = (("IM2401", "2024-01-19", 0.06), ("IM2402", "2024-02-16", 0.08), ("IM2403", "2024-03-15", 0.09),
         ("IM2406", "2024-06-21", 0.11))


def _spots(n, seed=5):
    steps = np.random.default_rng(seed).normal(0.0, 0.012, n)
    steps[0] = 0.0
    return [float(x) for x in fixtures.MARKET_SPOT * np.exp(np.cumsum(steps))]


def dataset(days=DAYS, spots=None):
    from quantark.backtest.replay import AutocallableMarketDataSet

    full = fixtures.market_dataset(dates=days, chain=CHAIN, spots=spots or _spots(len(days)))
    futures = full.futures_data.reset_index()
    futures = futures[(futures["contract"] != "IM2406") | (futures["date"] >= LISTING)]
    return AutocallableMarketDataSet.from_dataframes(
        spot_data=full.spot_data.reset_index(), vol_data=full.vol_data.reset_index(),
        rate_data=full.rate_data.reset_index(), futures_data=futures,
    )


def trade(position_id=0, quantity=-40.0, entry=None, initial_price=None, **product):
    product.setdefault("maturity_days", 200.0)
    product.setdefault("ko_observation_days", (60.0, 120.0, 200.0))
    product.setdefault("ki_observation_days", (50.0, 100.0, 150.0))
    return ReplayProduct(product=fixtures.market_product(**product), quantity=quantity, position_id=position_id,
                         has_lifecycle=True, initial_price=initial_price, entry_date=entry)


def run(products, *, strategy=None, market=None, bucket=False, engine_config=None, **kw):
    options = dict(
        products=products, market_data=market or dataset(),
        engine_config=engine_config or fixtures.market_engine_config("flat_q_log_linear"),
        strategy=strategy or (FuturesBucketHedgeStrategy(rounding="down") if bucket
                              else ProportionalFuturesDeltaHedgeStrategy(rounding="down")),
        hedge=HedgeSpec(kind="futures", roll_policy=NextQuarterRollPolicy()),
        calculate_surfaces=False, calculate_event_probabilities=False,
    )
    options.update(kw)
    engine = ReplayBacktestEngine(ReplayBacktestConfig(**options))
    return engine, engine.run()


def _net_and_option_delta(engine, results):
    """Per day: net delta from holdings and marks (sum h m F / S), the option delta and the holdings."""
    greeks = results.greeks_df().reset_index()
    states = results.states_df().reset_index()
    trades = results.trades_df()
    market, held, out = engine.config.market_data, {}, []
    for day, delta, spot in zip(pd.to_datetime(states["date"]), greeks["product_position_delta"], states["spot"]):
        for row in trades[pd.to_datetime(trades["date"]) == day].itertuples():
            held[row.contract] = held.get(row.contract, 0.0) + row.quantity
        chain = market.get_futures_slice(day).set_index("contract")
        futures = sum(q * chain.loc[c, "multiplier"] * chain.loc[c, "futures_price"] / spot
                      for c, q in held.items() if abs(q) > 1e-12)
        out.append((day, float(delta) + futures, float(delta), {c: q for c, q in held.items() if abs(q) > 1e-12}))
    return out


# --- rolling issuance -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("initial_price", [None, 0.0])
def test_a_staggered_book_is_the_sum_of_its_trades(initial_price):
    late = dict(position_id=1, entry=SECOND, initial_price=initial_price, ko_barrier=fixtures.MARKET_SPOT * 1.2)
    _, first = run([trade(initial_price=initial_price)])
    _, second = run([trade(**{**late, "entry": None})], start_date=SECOND)
    engine, book = run([trade(initial_price=initial_price), trade(**late)])
    a, b, both = (r.states_df().reset_index().set_index("date") for r in (first, second, book))
    ga, gb, gboth = (r.greeks_df().reset_index().set_index("date") for r in (first, second, book))
    for column in ("product_pnl", "product_mtm", "cashflows"):
        expected = a[column].add(b[column], fill_value=0.0)
        assert both[column].to_numpy() == pytest.approx(expected.to_numpy(), rel=1e-12, abs=1e-9)
    total = ga["product_position_delta"].add(gb["product_position_delta"], fill_value=0.0)
    assert gboth["product_position_delta"].to_numpy() == pytest.approx(total.to_numpy(), rel=1e-12)
    late_rows = [r for r in engine._product_daily if r["position_id"] == 1]
    assert min(r["date"] for r in late_rows) == SECOND
    assert len(late_rows) == sum(pd.Timestamp(d) >= SECOND for d in DAYS)


def test_entry_on_the_first_day_is_the_default():
    _, plain = run([trade()])
    _, dated = run([trade(entry=pd.Timestamp(DAYS[0]))])
    pd.testing.assert_frame_equal(plain.states_df(), dated.states_df())
    pd.testing.assert_frame_equal(plain.trades_df(), dated.trades_df())


@pytest.mark.parametrize("bucket", [False, True])
def test_a_book_that_starts_after_the_first_market_day_is_flat_until_then(bucket):
    _, results = run([trade(entry=SECOND)], bucket=bucket)
    states = results.states_df().reset_index()
    before = states[pd.to_datetime(states["date"]) < SECOND]
    assert len(before) and (before[["product_pnl", "hedge_pnl", "total_pnl", "cash"]] == 0.0).all().all()
    assert not before["alive"].any()
    assert pd.to_datetime(results.trades_df()["date"]).min() == SECOND


@pytest.mark.parametrize("bucket", [False, True])
def test_a_knock_out_before_the_next_issue_closes_and_reopens_the_hedge(bucket):
    early = trade(ko_barrier=fixtures.MARKET_SPOT * 0.5, ki_barrier=fixtures.MARKET_SPOT * 0.4,
                  ko_observation_days=(3.0, 200.0), ki_observation_days=(100.0,))
    engine, results = run([early, trade(position_id=1, entry=SECOND)], bucket=bucket)
    path = _net_and_option_delta(engine, results)
    flat = [h for day, _, _, h in path if pd.Timestamp("2024-01-05") <= day < SECOND]
    assert flat and all(h == {} for h in flat)
    assert all(h for day, _, _, h in path if day >= SECOND)
    assert len(path) == len(DAYS)                        # the run waits for the later trade
    assert results.get_summary()["termination_reason"] == "data_end"


def test_entry_date_refusals():
    market = dataset()
    with pytest.raises(ValidationError, match="entry_date"):
        run([trade(entry=pd.Timestamp("2024-01-06"))], market=market)            # a Saturday
    with pytest.raises(ValidationError, match="entry_date"):
        run([trade(entry=SECOND)], market=market, end_date=pd.Timestamp("2024-01-05"))
    with pytest.raises(ValidationError, match="entry_date"):
        ReplayProduct(product=fixtures.market_product(), quantity=-1.0, position_id=0, has_lifecycle=True,
                      entry_date="soon")
    surface = AutocallableEngineConfig(vol_source="surface")
    with pytest.raises(ValidationError, match="flat_atm_remaining"):
        run([trade(), trade(position_id=1, entry=SECOND)], market=market, engine_config=surface)
    from quantark.pnlexplain import PnLExplainConfig

    with pytest.raises(ValidationError, match="entry_date"):
        run([trade(), trade(position_id=1, entry=SECOND)], market=market, pnl_explain=PnLExplainConfig(),
            engine_config=AutocallableEngineConfig())
    with pytest.raises(ValidationError, match="entry_date"):
        run([trade(entry=SECOND)], market=market, trade_value=True)


# --- whole hands and the delta limit ----------------------------------------------------------------------------------


@pytest.mark.parametrize("bucket", [False, True])
def test_round_down_never_over_hedges(bucket):
    engine, results = run([trade(), trade(position_id=1, entry=SECOND)], bucket=bucket)
    for _, net, option, held in _net_and_option_delta(engine, results):
        assert all(q == int(q) for q in held.values())
        assert net * math.copysign(1.0, option) >= -1e-6
        assert abs(net) < 210.0                          # under one hand, with one leg or several


@pytest.mark.parametrize("bucket", [False, True])
def test_the_delta_limit_trades_only_on_a_breach_a_roll_or_a_listing(bucket):
    cls = FuturesBucketHedgeStrategy if bucket else ProportionalFuturesDeltaHedgeStrategy
    engine, results = run([trade(quantity=-200.0)], strategy=cls(rounding="down", delta_limit=0.05))
    _, plain = run([trade(quantity=-200.0)], strategy=cls(rounding="down"))
    path, full = _net_and_option_delta(engine, results), _net_and_option_delta(engine, plain)
    trades = results.trades_df()
    traded = set(pd.to_datetime(trades["date"]))
    quiet, previous_set, before = 0, None, {}
    for (day, net, option, held), (_, _, _, plan) in zip(path, full):
        assert abs(net) <= 0.05 * abs(option) * (1 + 1e-9)
        chain = engine.config.market_data.get_futures_slice(day)
        eligible = set(chain[(chain["expiry_date"] - day).dt.days >= fixtures.MARKET_MIN_TENOR_DAYS]["contract"])
        if bucket and eligible != previous_set:           # the opening day, or the curve changed: the whole plan
            assert held == plan and day in traded
        elif day in traded and day != LISTING:             # any other trade answers a breach
            chain = chain.set_index("contract")
            carried = sum(q * chain.loc[c, "multiplier"] * chain.loc[c, "futures_price"] / float(
                engine.config.market_data.get_market_row(day)["spot"]) for c, q in before.items())
            assert abs(option + carried) > 0.05 * abs(option)
        previous_set, before = eligible, held
        quiet += day not in traded
    assert quiet >= 3
    assert LISTING in traded
    assert len(trades) < len(plain.trades_df())


def test_a_delta_limited_bucket_hedge_reopens_on_its_whole_plan():
    early = trade(quantity=-200.0, ko_barrier=fixtures.MARKET_SPOT * 0.5, ki_barrier=fixtures.MARKET_SPOT * 0.4,
                  ko_observation_days=(3.0, 200.0), ki_observation_days=(100.0,))
    books = [run([early, trade(position_id=1, quantity=-200.0, entry=SECOND)],
                 strategy=FuturesBucketHedgeStrategy(rounding="down", delta_limit=limit)) for limit in (0.05, None)]
    limited, plain = ({day: held for day, _, _, held in _net_and_option_delta(*book)} for book in books)
    assert limited[SECOND] == plain[SECOND] and len(limited[SECOND]) > 1


def test_whole_hand_options_need_a_futures_hedge():
    with pytest.raises(ValidationError, match="futures"):
        run([trade()], hedge=HedgeSpec(kind="spot", multiplier=1.0), engine_config=AutocallableEngineConfig())


# --- continuous flat carry --------------------------------------------------------------------------------------------


def test_continuous_flat_carry_reprices_the_contract():
    market = dataset()
    engine, results = run([trade()], market=market,
                          engine_config=AutocallableEngineConfig(flat_carry_convention="continuous"))
    for row in results.states_df().reset_index().itertuples():
        chain = market.get_futures_slice(pd.Timestamp(row.date))
        far = chain.sort_values("expiry_date").iloc[-1]
        tenor = (far["expiry_date"] - pd.Timestamp(row.date)).days / 365.0
        assert row.active_contract == far["contract"]
        assert row.spot * math.exp((row.rate - row.pricing_q) * tenor) == pytest.approx(far["futures_price"], rel=1e-10)
        assert row.implied_q == row.pricing_q
    # signed: a contract above its financed spot gives a negative yield, where the simple form floors at zero
    from quantark.backtest.replay.market import derive_implied_dividend_yield

    _, q = derive_implied_dividend_yield(rate=0.02, spot=100.0, futures_price=104.0, time_to_maturity=0.5,
                                         convention="continuous")
    assert q == pytest.approx(0.02 - math.log(1.04) / 0.5, rel=1e-14) and q < 0
    assert derive_implied_dividend_yield(rate=0.02, spot=100.0, futures_price=104.0, time_to_maturity=0.5)[1] == 0.0


def test_continuous_flat_carry_refusals():
    for bad in (dict(flat_carry_convention="log"),
                dict(flat_carry_convention="continuous", dividend_source="futures_curve"),
                dict(flat_carry_convention="continuous", vol_source="surface")):
        with pytest.raises(ValidationError, match="flat_carry_convention"):
            AutocallableEngineConfig(**bad)
    config = AutocallableEngineConfig(flat_carry_convention="continuous")
    with pytest.raises(ValidationError, match="flat_carry_convention"):
        run([trade()], engine_config=config, fixed_dividend_yield=0.03)
    with pytest.raises(ValidationError, match="flat_carry_convention"):
        run([trade()], engine_config=config, calculate_surfaces=True)
    with pytest.raises(ValidationError, match="flat_carry_convention"):
        run([trade()], engine_config=config, hedge=HedgeSpec(kind="spot"),
            strategy=ProportionalFuturesDeltaHedgeStrategy())
    from quantark.backtest.replay import AutocallableBacktestConfig

    with pytest.raises(ValidationError, match="flat_carry_convention"):
        AutocallableBacktestConfig(product=fixtures.market_product(), market_data=dataset(), engine_config=config,
                                   fixed_dividend_yield=0.03)
