"""RFQ on positions: target bases, signed size, cash legs and the breakdown (spec 2026-12-16 AC1-AC3, AC9b)."""
import copy
import warnings
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.quad import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.cashleg import (
    AccrualLeg,
    BaseAmount,
    BaseAmountMode,
    DeterministicLeg,
    FixedPayoffLeg,
    FoldMode,
    KOBehavior,
    LegDirection,
    LegSchedule,
    PaymentTrigger,
)
from quantark.portfolio import EquityPosition
from quantark.rfq import (
    RFQEngineSpec,
    RFQInputMode,
    RFQObjectInput,
    RFQPositionInput,
    RFQRequest,
    RFQService,
    RFQTarget,
    RFQTargetBasis,
    RFQTargetLabel,
    RFQTermsheetInput,
    RFQUnknownSpec,
)
from quantark.rfq.registry import UNKNOWN_ADAPTERS
from quantark.util.enum import OptionType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close
from test_cashleg._autocallable_helpers import make_env, make_snowball

PAYS, RECEIVES = LegDirection.BUYER_PAYS, LegDirection.BUYER_RECEIVES
T0 = datetime(2026, 12, 16)


def vanilla():
    return EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0, contract_multiplier=10.0)


def position(product, engine, quantity=1.0, legs=(), **kwargs):
    return EquityPosition(product=product, quantity=quantity, entry_price=0.0, underlying="UND", engine=engine,
                          entry_timestamp=T0, cash_legs=list(legs), **kwargs)


def ask(pos, env, field_path, bounds, target, basis=RFQTargetBasis.TRADE_VALUE, guess=None):
    return RFQRequest(input_mode=RFQInputMode.POSITION, position_input=RFQPositionInput(pos, env),
                      unknown=RFQUnknownSpec(field_path, *bounds, initial_guess=guess),
                      target=RFQTarget(RFQTargetLabel.PRICE, target, basis))


def rebuilt(pos, env, field_path, value):
    """The position with the solved product or market field, built without the service."""
    product, market = copy.deepcopy(pos.product), copy.deepcopy(env)
    UNKNOWN_ADAPTERS[field_path.lower()].set_value(product, market, value)
    out = copy.copy(pos)
    out.product = product
    return out, market


def premium(amount=5.0, direction=PAYS, t=0.0):
    return DeterministicLeg(direction, name="premium", amount=amount, payment_time=t)


@pytest.mark.parametrize("quantity", [1.0, 7.0, -3.0])
@pytest.mark.parametrize("legs", [(), (premium(),)], ids=["bare", "premium"])
@pytest.mark.parametrize("basis", list(RFQTargetBasis))
def test_each_basis_hits_the_positions_own_trade_value(quantity, legs, basis):
    env, pos = make_env(), position(vanilla(), BlackScholesEngine(), quantity, legs)
    true, true_env = rebuilt(pos, env, "vol", 0.27)
    notional = abs(quantity) * 100.0 * 10.0
    scale = {RFQTargetBasis.TRADE_VALUE: 1.0, RFQTargetBasis.PER_UNIT: quantity,
             RFQTargetBasis.NOTIONAL_FRACTION: notional}[basis]
    target = true.get_trade_value(true_env) / scale
    quote = RFQService().quote(ask(pos, env, "vol", (0.05, 0.9), target, basis))
    assert is_close(quote.solved_value, 0.27, abs_tol=1e-8)
    back, back_env = rebuilt(pos, env, "vol", quote.solved_value)
    value = back.get_trade_value(back_env)
    plain = quantity == 1.0 and not legs and basis is RFQTargetBasis.TRADE_VALUE
    assert quote.trade_value == value
    assert is_close(quote.achieved_price, value / scale, abs_tol=1e-12)
    assert quote.converged and quote.target_basis is basis and quote.quantity == quantity
    assert (quote.notional is None) if plain else is_close(quote.notional, notional)
    assert is_close(quote.product_value + sum(leg.value for leg in quote.leg_values), value, abs_tol=1e-9)
    assert len(quote.leg_values) == len(legs)


def test_a_short_without_legs_has_the_product_price_per_unit():
    env, product, engine = make_env(), vanilla(), BlackScholesEngine()
    price = engine.price(product, env)
    for quantity in (-4.0, 4.0):
        quote = RFQService().quote(ask(position(product, engine, quantity), env, "vol", (0.05, 0.9), price,
                                       RFQTargetBasis.PER_UNIT))
        assert is_close(quote.solved_value, 0.20, abs_tol=1e-8)
        assert np.sign(quote.trade_value) == np.sign(quantity)


def test_a_notional_target_keeps_the_holders_sign():
    """A seller who wants to be 0.5 % of notional ahead after a received premium."""
    env, product = make_env(), vanilla()
    pos = position(product, BlackScholesEngine(), -2.0, [premium(250.0, RECEIVES)])
    quote = RFQService().quote(ask(pos, env, "vol", (0.05, 0.9), 0.005, RFQTargetBasis.NOTIONAL_FRACTION))
    assert is_close(quote.trade_value, 0.005 * 2000.0, abs_tol=1e-7)
    assert is_close(quote.leg_values[0].value, 250.0) and quote.leg_values[0].direction == "receive"
    assert is_close(quote.product_value, 10.0 - 250.0, abs_tol=1e-7)


def test_a_large_trade_converges_per_unit():
    env = make_env()
    pos = position(vanilla(), BlackScholesEngine(), 3.0e7, [premium(1.0e8)])
    quote = RFQService().quote(ask(pos, env, "vol", (0.05, 0.9), 3.0e9))
    assert quote.converged and abs(quote.unit_residual) <= 1e-8


def test_a_loose_solve_is_not_called_converged():
    """A fraction-of-notional residual looks tiny; convergence is judged in cash per unit."""
    env, pos = make_env(), position(vanilla(), BlackScholesEngine(), 5.0, [premium()])
    quote = RFQService(price_tolerance=1e-3).quote(ask(pos, env, "vol", (0.05, 0.9), 0.07,
                                                       RFQTargetBasis.NOTIONAL_FRACTION))
    assert 1e-8 < abs(quote.unit_residual) <= 1e-3 and abs(quote.residual) < 1e-5
    assert not quote.converged


def test_a_plain_request_never_asks_for_events_and_matches_object_mode():
    calls = []

    class Spy(BlackScholesEngine):
        def price(self, product, env):
            calls.append("price")
            return super().price(product, env)

        def price_with_events(self, *args, **kwargs):
            raise AssertionError("a plain request needs no event statistics")

    env, product, engine = make_env(), vanilla(), Spy()
    target = BlackScholesEngine().price(product, env)
    unknown = RFQUnknownSpec("q", -0.1, 0.2)
    by_object = RFQService().quote(RFQRequest(
        input_mode=RFQInputMode.OBJECT, object_input=RFQObjectInput(product, env, engine), unknown=unknown,
        target=RFQTarget(RFQTargetLabel.PRICE, target)))
    by_position = RFQService().quote(ask(position(product, engine), env, "q", (-0.1, 0.2), target))
    assert by_object.solved_value == by_position.solved_value
    assert by_object.achieved_price == by_position.achieved_price
    assert by_object.engine_summary["valuation"] == "product" and calls


def test_termsheet_takes_size_and_legs():
    sheet = dict(product_type="european_vanilla_option",
                 product_kwargs=dict(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
                 market_kwargs=dict(valuation_date=T0, rate=0.03, spot=100.0, volatility=0.2, dividend_yield=0.0),
                 engine_spec=RFQEngineSpec("black_scholes_engine"))
    quote = RFQService().quote(RFQRequest(
        input_mode=RFQInputMode.TERMSHEET, unknown=RFQUnknownSpec("strike", 50.0, 200.0),
        termsheet_input=RFQTermsheetInput(**sheet, quantity=5.0, cash_legs=[premium(40.0)]),
        target=RFQTarget(RFQTargetLabel.PRICE, 0.0)))
    product = EuropeanVanillaOption(strike=quote.solved_value, option_type=OptionType.CALL, maturity=1.0)
    assert is_close(5.0 * BlackScholesEngine().price(product, make_env()), 40.0, abs_tol=1e-6)
    assert quote.request_summary["cash_legs"] == 1


def test_inputs_are_not_mutated_and_serialize():
    import json

    env, leg = make_env(), premium()
    pos = position(vanilla(), BlackScholesEngine(), 2.0, [leg])
    before = (pos.product.strike, pos.quantity, env.vol_surface.volatility)
    quote = RFQService().quote(ask(pos, env, "strike", (50.0, 200.0), 100.0))
    assert (pos.product.strike, pos.quantity, env.vol_surface.volatility) == before and pos.cash_legs == [leg]
    payload = quote.to_dict()
    json.dumps(payload["leg_values"])
    assert payload["target_basis"] == "trade" and payload["trade_value"] == quote.trade_value
    assert payload["leg_values"][0]["direction"] == "pay" and payload["leg_values"][0]["name"] == "premium"


def test_bad_position_inputs():
    env, pos = make_env(), position(vanilla(), BlackScholesEngine())
    unknown, target = RFQUnknownSpec("vol", 0.1, 0.5), RFQTarget(RFQTargetLabel.PRICE, 1.0)
    with pytest.raises(ValidationError, match="EquityPosition"):
        RFQPositionInput(vanilla(), env)
    with pytest.raises(ValidationError, match="position_input"):
        RFQRequest(input_mode=RFQInputMode.POSITION, unknown=unknown, target=target)
    with pytest.raises(ValidationError, match="object_input"):
        RFQRequest(input_mode=RFQInputMode.POSITION, unknown=unknown, target=target,
                   position_input=RFQPositionInput(pos, env),
                   object_input=RFQObjectInput(pos.product, env, pos.engine))
    with pytest.raises(ValidationError, match="basis"):
        RFQTarget(RFQTargetLabel.PRICE, 1.0, "trade")


def _snowball_position(quantity, base, folding=None):
    times = np.array([0.0, 0.5, 1.0])
    leg = AccrualLeg(RECEIVES, name="margin", rate=0.03, base=base,
                     schedule=LegSchedule(times[:-1], times[1:], times[1:]))
    return position(make_snowball(), SnowballQuadEngine(QuadParams(grid_points=401)), quantity,
                    [leg, FixedPayoffLeg(PAYS, name="event", amount=1.0, trigger=PaymentTrigger.AT_KO)],
                    cash_leg_folding=folding)


@pytest.mark.parametrize("quantity,mode,warns", [
    (10.0, BaseAmountMode.NOTIONAL_FRACTION, True), (-10.0, BaseAmountMode.NOTIONAL_FRACTION, True),
    (1.0, BaseAmountMode.NOTIONAL_FRACTION, False), (10.0, BaseAmountMode.ABSOLUTE, False)])
def test_a_fractional_base_on_a_sized_trade_warns(quantity, mode, warns):
    env, pos = make_env(), _snowball_position(quantity, BaseAmount(1.0, mode))
    true, _ = rebuilt(pos, env, "ko_rate", 0.12)
    request = ask(pos, env, "ko_rate", (0.0, 1.0), true.get_trade_value(env))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        quote = RFQService().quote(request)
    hits = [w for w in caught if issubclass(w.category, UserWarning) and "margin" in str(w.message)]
    assert bool(hits) is warns
    back, _ = rebuilt(pos, env, "ko_rate", quote.solved_value)
    assert quote.trade_value == back.get_trade_value(env)


@pytest.mark.parametrize("folding", list(FoldMode))
def test_a_position_with_its_own_folding_is_valued_its_way(folding):
    env, pos = make_env(), _snowball_position(2.0, BaseAmount(200.0, BaseAmountMode.ABSOLUTE), folding)
    true, _ = rebuilt(pos, env, "ko_rate", 0.12)
    quote = RFQService().quote(ask(pos, env, "ko_rate", (0.0, 1.0), true.get_trade_value(env)))
    assert quote.engine_summary["valuation"] == "position_folding"
    assert is_close(quote.solved_value, 0.12, abs_tol=1e-8)
    if folding is FoldMode.TOTAL:
        assert quote.product_value is None and quote.leg_values is None
    else:
        assert is_close(quote.product_value + sum(v.value for v in quote.leg_values), quote.trade_value, abs_tol=1e-8)
