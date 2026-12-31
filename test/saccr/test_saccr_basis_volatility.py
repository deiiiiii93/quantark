"""SA-CCR basis and volatility hedging sets (d291 paragraphs 162-163, 184; CRE52.46, 52.47, 52.73)."""

import math

import pytest

from quantark.saccr import (
    AssetClass, CommodityType, CreditRating, IndexGrade, Position, SACCRCalculator, SACCRNettingSet, SACCRTrade,
    TransactionType,
)
from quantark.util.exceptions import ValidationError

BASIS, VOL = TransactionType.BASIS, TransactionType.VOLATILITY
LONG, SHORT = Position.LONG, Position.SHORT
IR, FX, CR, EQ, CO = (AssetClass.INTEREST_RATE, AssetClass.FX, AssetClass.CREDIT, AssetClass.EQUITY,
                      AssetClass.COMMODITY)
N = 10_000.0


def _trade(asset_class, i=0, notional=N, end=1.0, position=LONG, **kw):
    defaults = {IR: dict(currency="USD"), FX: dict(currency_pair="EUR/USD"),
                CR: dict(reference_entity="A", credit_rating=CreditRating.BBB),
                EQ: dict(reference_entity="AAPL"), CO: dict(commodity_type=CommodityType.CRUDE_OIL)}[asset_class]
    return SACCRTrade(f"T{i}", asset_class, notional, 0.0, start_date=0.0, end_date=end, maturity=end,
                      position=position, **{**defaults, **kw})


def _sets(*trades, **kw):
    result = SACCRCalculator().calculate(SACCRNettingSet("N", list(trades), **{"is_margined": False, **kw}))
    assert result.addon_aggregate == pytest.approx(sum(result.addon_by_hedging_set.values()), rel=1e-14)
    return result.addon_by_hedging_set


def _sd(end):
    return (1.0 - math.exp(-0.05 * end)) / 0.05


# hand values at one year (maturity factor 1): SF x 10,000, times the supervisory duration for IR and credit
REGULAR = {IR: 0.005 * _sd(1.0), FX: 0.04, CR: 0.0054 * _sd(1.0), EQ: 0.32, CO: 0.18}
LABEL = {IR: "IR:USD", FX: "FX:EUR/USD", CR: "CREDIT", EQ: "EQUITY", CO: "COMMODITY:ENERGY"}


@pytest.mark.parametrize("asset_class", list(AssetClass))
def test_a_volatility_trade_forms_its_own_set_at_five_times_the_factor(asset_class):
    regular = _trade(asset_class, 1, position=SHORT)
    volatility = _trade(asset_class, 2, transaction_type=VOL)
    sets = _sets(regular, volatility)
    label = LABEL[asset_class]
    assert sets == {label: pytest.approx(REGULAR[asset_class] * N), label + ":VOLATILITY":
                    pytest.approx(5.0 * REGULAR[asset_class] * N)}   # opposite signs, no offset between the sets


@pytest.mark.parametrize("asset_class", [IR, CR, EQ, CO])
def test_a_basis_trade_forms_its_own_set_at_half_the_factor(asset_class):
    regular = _trade(asset_class, 1, position=SHORT)
    basis = _trade(asset_class, 2, transaction_type=BASIS, basis_pair=("b-leg", "a-leg"))
    sets = _sets(regular, basis)
    head = {IR: "IR:USD", CR: "CREDIT", EQ: "EQUITY", CO: "COMMODITY"}[asset_class]
    assert sets == {LABEL[asset_class]: pytest.approx(REGULAR[asset_class] * N),
                    head + ":BASIS:A-LEG/B-LEG": pytest.approx(0.5 * REGULAR[asset_class] * N)}


@pytest.mark.parametrize("asset_class", [IR, CR, EQ, CO])
def test_long_and_short_are_with_respect_to_the_basis(asset_class):
    """The same pair offsets in full whichever way round it is stated; LONG A/B is SHORT B/A."""
    ab = _trade(asset_class, 1, transaction_type=BASIS, basis_pair=("A", "B"))
    same = _trade(asset_class, 2, transaction_type=BASIS, basis_pair=("B", "A"), position=SHORT)
    opposite = _trade(asset_class, 3, transaction_type=BASIS, basis_pair=("B", "A"))
    single = 0.5 * REGULAR[asset_class] * N
    assert list(_sets(ab, same).values()) == [pytest.approx(2.0 * single)]
    assert list(_sets(ab, opposite).values()) == [pytest.approx(0.0, abs=1e-9)]


def test_every_basis_pair_and_currency_is_its_own_set():
    kw = dict(transaction_type=BASIS)
    sets = _sets(_trade(IR, 1, basis_pair=("SOFR-3M", "SOFR-OIS"), **kw),
                 _trade(IR, 2, basis_pair=("SOFR-3M", "TBILL-3M"), position=SHORT, **kw),
                 _trade(IR, 3, basis_pair=("SOFR-3M", "SOFR-OIS"), position=SHORT, currency="EUR", **kw))
    assert set(sets) == {"IR:USD:BASIS:SOFR-3M/SOFR-OIS", "IR:USD:BASIS:SOFR-3M/TBILL-3M",
                         "IR:EUR:BASIS:SOFR-3M/SOFR-OIS"}
    assert all(v == pytest.approx(0.0025 * _sd(1.0) * N) for v in sets.values())


@pytest.mark.parametrize("kind, factor, label", [
    (dict(transaction_type=VOL), 0.025, "IR:USD:VOLATILITY"),
    (dict(transaction_type=BASIS, basis_pair=("3M", "6M")), 0.0025, "IR:USD:BASIS:3M/6M")])
def test_rates_sets_keep_the_maturity_buckets(kind, factor, label):
    """A 3y long against a 10y short offsets in part: sqrt(D2^2 + D3^2 + 1.4 D2 D3) (paragraph 169)."""
    d2, d3 = N * _sd(3.0), -N * _sd(10.0)
    sets = _sets(_trade(IR, 1, end=3.0, **kind), _trade(IR, 2, end=10.0, position=SHORT, **kind))
    assert sets == {label: pytest.approx(factor * math.sqrt(d2 * d2 + d3 * d3 + 1.4 * d2 * d3))}


def test_equity_volatility_trades_share_one_set_with_partial_offset_between_names():
    """All equity volatility transactions form a single hedging set (paragraph 163), single-factor inside it."""
    sets = _sets(_trade(EQ, 1, transaction_type=VOL),
                 _trade(EQ, 2, transaction_type=VOL, position=SHORT, reference_entity="SPX", is_index=True))
    a, b = 5 * 0.32 * N, -5 * 0.20 * N
    expected = math.sqrt((0.5 * a + 0.8 * b) ** 2 + 0.75 * a * a + 0.36 * b * b)
    assert sets == {"EQUITY:VOLATILITY": pytest.approx(expected)}


def test_commodity_volatility_keeps_the_four_sets_and_a_cross_commodity_basis_is_one_set():
    sets = _sets(_trade(CO, 1, transaction_type=VOL), _trade(CO, 2, transaction_type=VOL,
                                                            commodity_type=CommodityType.GOLD),
                 _trade(CO, 3, transaction_type=BASIS, basis_pair=("BRENT", "HENRY-HUB")),
                 _trade(CO, 4, transaction_type=BASIS, basis_pair=("HENRY-HUB", "BRENT"),
                        commodity_type=CommodityType.NATURAL_GAS))
    assert sets == {"COMMODITY:ENERGY:VOLATILITY": pytest.approx(0.9 * N),
                    "COMMODITY:METALS:VOLATILITY": pytest.approx(0.9 * N),
                    "COMMODITY:BASIS:BRENT/HENRY-HUB": pytest.approx(0.0, abs=1e-9)}


def test_a_basis_set_with_two_supervisory_factors_is_refused():
    kw = dict(transaction_type=BASIS, basis_pair=("POWER", "GAS"))
    with pytest.raises(ValidationError, match="different supervisory factors"):
        _sets(_trade(CO, 1, commodity_type=CommodityType.ELECTRICITY, **kw),
              _trade(CO, 2, commodity_type=CommodityType.NATURAL_GAS, **kw))
    with pytest.raises(ValidationError, match="different supervisory factors"):
        _sets(_trade(CR, 1, **kw), _trade(CR, 2, reference_entity="X", credit_rating=None, is_index=True,
                                          index_grade=IndexGrade.IG, **kw))


def test_a_margined_set_uses_the_margined_maturity_factor_and_the_cap():
    trade = _trade(EQ, 1, transaction_type=VOL)
    netting = SACCRNettingSet("M", [trade], is_margined=True, mpor_days=10)
    result = SACCRCalculator().calculate(netting)
    assert result.addon_by_hedging_set == {"EQUITY:VOLATILITY": pytest.approx(1.6 * N * 1.5 * math.sqrt(10 / 250))}


@pytest.mark.parametrize("kw, match", [
    (dict(transaction_type=BASIS), "require basis_pair"),
    (dict(transaction_type=BASIS, basis_pair=("A",)), "require basis_pair"),
    (dict(transaction_type=BASIS, basis_pair="AB"), "require basis_pair"),
    (dict(transaction_type=BASIS, basis_pair=("A", " ")), "require basis_pair"),
    (dict(transaction_type=BASIS, basis_pair=("A", "a ")), "two different"),
    (dict(basis_pair=("A", "B")), "BASIS trades only"),
    (dict(transaction_type=VOL, basis_pair=("A", "B")), "BASIS trades only")])
def test_basis_pair_is_validated(kw, match):
    with pytest.raises(ValidationError, match=match):
        _trade(IR, **kw)


def test_fx_has_no_basis_transactions():
    with pytest.raises(ValidationError, match="REGULAR FX trade"):
        _trade(FX, transaction_type=BASIS, basis_pair=("EURIBOR", "SOFR"))
