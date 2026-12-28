"""A hedge contract whose quote is left out of the day's curve is kept, marked at its own price and not traded.

IM2402's quote is broken (120 % implied yield) on 3 and 4 January. The rest of the hedge then covers the book less what
the kept leg already covers, so the book's delta is neither open nor hedged twice.
"""
import math

import pandas as pd
import pytest

import bucket_hedge_fixtures as fixtures
from quantark.backtest.replay import (
    AutocallableMarketDataSet,
    FuturesBucketHedgeStrategy,
    ReplayBacktestConfig,
    ReplayBacktestEngine,
    ReplayProduct,
)
from quantark.backtest.replay.dropped_quotes import counted_holdings, net_of_kept_legs

BROKEN = ("2024-01-03", "2024-01-04")
DAYS = [pd.Timestamp(d) for d in fixtures.MARKET_DATES]


def broken_dataset(contract="IM2402", days=BROKEN, q=1.2, **kwargs):
    data = fixtures.market_dataset(**kwargs)
    futures = data.futures_data.reset_index() if "date" not in data.futures_data.columns else data.futures_data.copy()
    futures["date"], futures["expiry_date"] = pd.to_datetime(futures["date"]), pd.to_datetime(futures["expiry_date"])
    hit = (futures["contract"] == contract) & futures["date"].isin([pd.Timestamp(d) for d in days])
    assert hit.sum() == len(days)
    t = (futures["expiry_date"] - futures["date"]).dt.days / 365.0
    futures.loc[hit, "futures_price"] = [
        fixtures.MARKET_SPOT * math.exp((fixtures.MARKET_RATE - q) * x) for x in t[hit]]
    return AutocallableMarketDataSet.from_dataframes(
        spot_data=data.spot_data.reset_index(), vol_data=data.vol_data.reset_index(),
        rate_data=data.rate_data.reset_index(),
        futures_data=futures[["date", "contract", "futures_price", "expiry_date", "multiplier"]])


def run(dataset, strategy=None, product_kwargs=None, rule="flat_q", **config):
    engine = ReplayBacktestEngine(ReplayBacktestConfig(
        products=[ReplayProduct(product=fixtures.market_product(**(product_kwargs or {})), quantity=-50.0,
                                position_id=0, has_lifecycle=True)],
        market_data=dataset, engine_config=fixtures.market_engine_config(rule), strategy=strategy,
        calculate_surfaces=False, calculate_event_probabilities=False, **config))
    held = {}
    original = engine._record_day

    def record(**kwargs):
        held[pd.Timestamp(kwargs["date"])] = dict(engine.hedge_book.holdings())
        return original(**kwargs)

    engine._record_day = record
    return engine, engine.run(), held


def bucket(objective="spot_far", **kwargs):
    return FuturesBucketHedgeStrategy(objective=objective, **{"round_contracts": False, **kwargs})


@pytest.mark.parametrize("rule", ["flat_q", "flat_forward_carry"])
@pytest.mark.parametrize("objective", ["nodes", "spot_far", "spot_parallel"])
def test_the_kept_leg_is_not_traded_and_the_book_is_hedged_once(objective, rule):
    dates = fixtures.MARKET_DATES[:4]                            # IM2401 leaves the curve on the fifth day
    engine, results, held = run(broken_dataset(dates=dates), bucket(objective), rule=rule)
    before, first, second, after = (held[d]["IM2402"] for d in DAYS[:4])
    assert before != 0.0 and first == before and second == before and after != before
    trades = results.trades_df()
    assert not ((trades["contract"] == "IM2402") & trades["date"].isin(DAYS[1:3])).any()
    rows = results.rebalances_df()
    kept = rows[(rows["active_contract"] == "IM2402") & rows["date"].isin(DAYS[1:3])]
    assert set(kept["reason"]) == {"quote_dropped"} and set(kept["no_trade_reason"]) == {"quote_dropped"}
    assert not kept["should_rebalance"].any()

    # the same book on a chain without IM2402: its total hedge delta is what the kept leg and the others add up to
    plain = [c for c in fixtures.MARKET_CHAIN if c[0] != "IM2402"]
    _, reference, _ = run(fixtures.market_dataset(chain=plain, dates=dates), bucket(objective), rule=rule)
    for day in DAYS[1:3]:
        delta = [r.greeks_df().set_index("date").loc[day, "post_hedge_delta"] for r in (results, reference)]
        assert delta[0] == pytest.approx(delta[1], abs=1e-6 * 50.0 * fixtures.MARKET_MULTIPLIER)


def test_the_result_lists_the_dropped_quotes():
    _, results, held = run(broken_dataset(), bucket())
    frame = results.dropped_quotes_df()
    assert list(frame.columns) == ["date", "contract", "futures_price", "maturity", "spot", "implied_yield", "held"]
    assert list(frame["date"]) == DAYS[1:3] and set(frame["contract"]) == {"IM2402"}
    assert list(frame["implied_yield"]) == pytest.approx([1.2, 1.2])
    assert list(frame["held"]) == [held[DAYS[0]]["IM2402"]] * 2
    _, clean, _ = run(fixtures.market_dataset(), bucket())
    assert clean.dropped_quotes_df().empty and list(clean.dropped_quotes_df().columns) == list(frame.columns)


def test_a_dropped_quote_does_not_bypass_the_delta_limit():
    """A lost or new node makes a delta-limited hedge take its whole plan; a dropped quote is neither."""
    strategy = bucket(round_contracts=True, rounding="down", delta_limit=0.3)
    asked, original = [], strategy.target_legs

    def target_legs(**kwargs):
        asked.append(kwargs["rebalance_to_plan"])
        return original(**kwargs)

    strategy.target_legs = target_legs
    _, _, held = run(broken_dataset(), strategy)
    # the first day opens the hedge; IM2401 leaves the curve on the fifth
    assert asked == [True, False, False, False, True, False, False]
    assert held[DAYS[0]]["IM2402"] == held[DAYS[1]]["IM2402"] == held[DAYS[2]]["IM2402"]
    assert all(float(q).is_integer() for day in held.values() for q in day.values())


def test_a_two_day_drop_keeps_the_leg_in_the_attribution():
    """Day two's nodes equal day one's, so the day is attributed: the kept leg's P&L must be in it."""
    _, results, held = run(broken_dataset(), bucket(), record_carry_exposure=True)
    legs = results.hedge_legs_df()
    kept = legs[(legs["contract"] == "IM2402") & legs["date"].isin(DAYS[1:3])]
    assert not kept["is_curve_node"].any() and not kept["retired"].any()
    assert (kept["held_after"] == kept["held_before"]).all()
    day = results.hedge_attribution_df().set_index("date").loc[DAYS[2]]
    states = results.states_df().set_index("date")
    assert day["hedge_price_pnl"] == pytest.approx(
        states.loc[DAYS[2], "hedge_mtm"] - states.loc[DAYS[1], "hedge_mtm"], rel=1e-9)


def test_a_product_that_ends_on_a_drop_day_closes_the_kept_leg():
    """The first knock-out, one day in, ends the note while IM2402 is out of the curve."""
    engine, results, _ = run(
        broken_dataset(), bucket(), terminate_on_lifecycle_end=True,
        product_kwargs=dict(ko_barrier=0.9 * fixtures.MARKET_SPOT, ko_observation_days=(1.0, 50.0)))
    assert engine.hedge_book.contracts() == ()
    trades = results.trades_df()
    last = trades[(trades["contract"] == "IM2402")].iloc[-1]
    assert (last["date"], last["reason"]) == (DAYS[1], "product_terminated")


class SwitchOn:
    """Holds ``first`` until ``day``, then ``then``."""

    def __init__(self, first, then, day):
        self.first, self.then, self.day = first, then, pd.Timestamp(day)

    def select_contract(self, futures_slice, date, current_contract=None):
        want = self.first if pd.Timestamp(date) < self.day else self.then
        return futures_slice[futures_slice["contract"] == want].iloc[0]


@pytest.mark.parametrize("roll_day", ["2024-01-03", "2024-01-08"])
def test_a_single_contract_hedge_waits_also_on_its_roll_day(roll_day):
    from quantark.backtest.replay.config import HedgeSpec

    data = broken_dataset()
    _, results, held = run(data, hedge=HedgeSpec(roll_policy=SwitchOn("IM2402", "IM2403", roll_day)))
    assert held[DAYS[0]].keys() == held[DAYS[1]].keys() == held[DAYS[2]].keys() == {"IM2402"}
    assert held[DAYS[0]] == held[DAYS[1]] == held[DAYS[2]]
    rows = results.rebalances_df().set_index("date").loc[DAYS[1:3]]
    assert set(rows["reason"]) == {"quote_dropped"} and (rows["trade_contracts"] == 0.0).all()
    states = results.states_df().set_index("date")
    chain = data.get_futures_slice(DAYS[1]).set_index("contract")
    assert states.loc[DAYS[1], "active_contract"] == "IM2402"
    assert states.loc[DAYS[1], "futures_price"] == chain.loc["IM2402", "futures_price"]
    if roll_day == "2024-01-03":                                                    # the roll it waited with
        assert set(held[DAYS[3]]) == {"IM2403"}


class Leg:
    def __init__(self, contract, tenor, price=100.0, multiplier=1.0):
        self.contract, self.tenor_years, self.price, self.multiplier = contract, tenor, price, multiplier


def test_the_kept_leg_comes_off_the_nearest_plans_first_and_never_past_zero():
    buckets = [Leg("A", 0.1), Leg("B", 0.4), Leg("C", 0.9, price=50.0)]
    kept = {"X": (10.0, 0.45, 100.0, 1.0)}                                       # quantity, maturity, price, multiplier
    assert counted_holdings({"A": 1.0, "X": 10.0}, kept, buckets, whole=True) == {"A": 1.0, "B": 10.0}
    plan = {"A": 5.0, "B": 7.0, "C": 8.0}
    assert net_of_kept_legs(plan, kept, buckets, whole=True) == {"A": 2.0, "B": 0.0, "C": 8.0}
    assert net_of_kept_legs({"A": -5.0, "B": 0.0, "C": 8.0}, kept, buckets, whole=True) == {
        "A": -5.0, "B": 0.0, "C": 0.0}                                           # never past zero, never a short leg
    assert net_of_kept_legs(plan, {}, buckets, whole=True) == plan
