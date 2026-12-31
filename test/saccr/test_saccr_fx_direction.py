"""SA-CCR FX trades stated on either ordering of a currency pair: LONG is long the first currency (CRE52.59, FAQ1)."""

import math

import pytest

from quantark.saccr import AssetClass, OptionType, Position, SACCRCalculator, SACCRNettingSet, SACCRTrade, TransactionType
from quantark.util.exceptions import ValidationError

LONG, SHORT = Position.LONG, Position.SHORT
CALL, PUT = OptionType.CALL, OptionType.PUT
N = 10_000.0


def _fx(pair, position=LONG, notional=N, **kw):
    return SACCRTrade(f"{pair}{position}{kw}", AssetClass.FX, notional, 0.0, currency_pair=pair, position=position,
                      maturity=1.0, **kw)


def _option(pair, kind, spot, strike, position=LONG):
    return _fx(pair, position, is_option=True, option_type=kind, underlying_price=spot, strike_price=strike,
               exercise_date=1.0)


def _addon(*trades, **netting):
    result = SACCRCalculator().calculate(SACCRNettingSet("N", list(trades), **{"is_margined": False, **netting}))
    assert set(result.addon_by_hedging_set) == {"FX:EUR/USD"}
    return result.addon_aggregate


@pytest.mark.parametrize("position, reversed_position, expected", [
    (LONG, SHORT, 0.04 * 2 * N),     # both long EUR: they add up (this was 0)
    (SHORT, LONG, 0.04 * 2 * N),
    (LONG, LONG, 0.0),               # long EUR against short EUR: they offset (this was 800)
    (SHORT, SHORT, 0.0)])
@pytest.mark.parametrize("order", [1, -1])
def test_the_reversed_pair_has_the_opposite_direction(position, reversed_position, expected, order):
    trades = [_fx("EUR/USD", position), _fx("USD/EUR", reversed_position)][::order]
    assert _addon(*trades) == pytest.approx(expected, abs=1e-9)


def test_a_book_stated_wholly_the_other_way_round_has_the_same_add_on():
    book = [("EUR/USD", LONG, 3.0), ("EUR/USD", SHORT, 1.0), ("USD/EUR", LONG, 5.0)]
    mirrored = [("/".join(reversed(p.split("/"))), SHORT if d is LONG else LONG, w) for p, d, w in book]
    values = [_addon(*(_fx(p, d, w * N) for p, d, w in b)) for b in (book, mirrored)]
    assert values == [pytest.approx(0.04 * 3.0 * N)] * 2


def test_the_margined_path_nets_the_same_way():
    trades = [_fx("EUR/USD"), _fx("USD/EUR", SHORT)]
    assert _addon(*trades, is_margined=True, mpor_days=10) == pytest.approx(
        0.04 * 2 * N * 1.5 * math.sqrt(10 / 250))


def test_an_option_nets_against_forwards_on_the_reversed_pair():
    """A bought EUR/USD call is long EUR: it adds to a short USD/EUR forward and offsets a long one."""
    call = _option("EUR/USD", CALL, 1.1, 1.1)
    delta = _addon(call) / (0.04 * N)
    assert 0.5 < delta < 0.6
    assert _addon(call, _fx("USD/EUR", SHORT)) == pytest.approx(0.04 * N * (1.0 + delta))
    assert _addon(call, _fx("USD/EUR", LONG)) == pytest.approx(0.04 * N * (1.0 - delta))


def test_a_bought_usd_eur_put_is_long_eur():
    put = _option("USD/EUR", PUT, 1 / 1.1, 1 / 1.1)
    assert _addon(put, _fx("EUR/USD")) == pytest.approx(0.04 * N + _addon(put))


def test_options_on_both_orderings_are_refused_and_can_be_restated():
    call, put = _option("EUR/USD", CALL, 1.1, 1.2), _option("USD/EUR", PUT, 1 / 1.1, 1 / 1.2, SHORT)
    with pytest.raises(ValidationError, match="state them all on one"):
        _addon(call, put)
    restated = _option("EUR/USD", CALL, 1.1, 1.2, SHORT)     # the message's recipe: the same contract sold
    assert _addon(call, restated) == pytest.approx(0.0, abs=1e-9)


def test_a_pairs_volatility_has_no_direction():
    kw = dict(transaction_type=TransactionType.VOLATILITY)
    result = SACCRCalculator().calculate(SACCRNettingSet(
        "N", [_fx("EUR/USD", **kw), _fx("USD/EUR", SHORT, **kw)], is_margined=False))
    assert result.addon_by_hedging_set == {"FX:EUR/USD:VOLATILITY": pytest.approx(0.0, abs=1e-9)}
