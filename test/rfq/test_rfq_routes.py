"""Leg-term unknowns and the cheap valuation routes of the RFQ solver (spec 2026-12-16 AC4-AC6)."""
import copy
import warnings
from datetime import date, datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.quad import SnowballQuadEngine
from quantark.asset.equity.param import QuadParams
from quantark.cashleg import (
    AccrualLeg,
    AutocallableCashLeg,
    AutocallableLegType,
    BaseAmount,
    BaseAmountMode,
    DeterministicLeg,
    EventType,
    FixedPayoffLeg,
    LegDirection,
    LegSchedule,
    PaymentTrigger,
)
from quantark.portfolio import EquityPosition
from quantark.rfq import (RFQInputMode, RFQPositionInput, RFQRequest, RFQService, RFQTarget, RFQTargetLabel,
                          RFQUnknownSpec)
from quantark.rfq import service as service_module
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, row_to_request
from quantark.rfq.registry import UNKNOWN_ADAPTERS
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close
from test_cashleg._autocallable_helpers import future_event_times, make_env, make_snowball

PAYS, RECEIVES = LegDirection.BUYER_PAYS, LegDirection.BUYER_RECEIVES
AUTOCALLS = ("snowball_option", "knock_in_termination_snowball_option", "knock_out_reset_snowball_option",
             "phoenix_option")


class SpyQuad(SnowballQuadEngine):
    """Counts plain prices and event solves made from outside the engine."""

    def __init__(self, *args, skew=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.prices = self.events = self.folds = 0
        self.skew = skew
        self._inside = False

    def _outer(self, name, call):
        if self._inside:
            return call()
        setattr(self, name, getattr(self, name) + 1)
        self._inside = True
        try:
            return call()
        finally:
            self._inside = False

    def price(self, *args, **kwargs):
        return self._outer("prices", lambda: super(SpyQuad, self).price(*args, **kwargs)) + (
            0.0 if self._inside else self.skew)

    def price_with_events(self, *args, **kwargs):
        return self._outer("events", lambda: super(SpyQuad, self).price_with_events(*args, **kwargs))

    def price_folded(self, *args, **kwargs):
        return self._outer("folds", lambda: super(SpyQuad, self).price_folded(*args, **kwargs)) + self.skew


def build(quantity=3.0, ki_leg=False, skew=0.0, **product):
    env, note = make_env(), make_snowball(**product)
    engine = SpyQuad(QuadParams(grid_points=401), skew=skew)
    obs = [float(t) for t in future_event_times(note, engine, env)]
    edges = np.array([0.0, *obs])
    legs = [
        DeterministicLeg(PAYS, name="premium", amount=4.0, payment_time=0.0),
        AccrualLeg(RECEIVES, name="margin", rate=0.03, base=BaseAmount(300.0, BaseAmountMode.ABSOLUTE),
                   schedule=LegSchedule(edges[:-1], edges[1:], edges[1:])),
        AutocallableCashLeg(PAYS, name="backend", leg_type=AutocallableLegType.BACKEND_PREMIUM, notional=300.0,
                            rate=0.01, observation_schedule=obs, accrual_factors=[1.0] * len(obs),
                            settlement_schedule=obs, terminal_accrual_factor=1.0, terminal_settlement_time=obs[-1]),
        FixedPayoffLeg(RECEIVES, name="event", amount=2.0,
                       trigger=PaymentTrigger.AT_KI if ki_leg else PaymentTrigger.AT_KO),
    ]
    pos = EquityPosition(product=note, quantity=quantity, entry_price=0.0, underlying="UND", engine=engine,
                         entry_timestamp=datetime(2026, 12, 16), cash_legs=legs)
    engine.prices = engine.events = engine.folds = 0
    return pos, env, engine


def solve(pos, env, path, bounds, target, guess=None):
    return RFQService().quote(RFQRequest(
        input_mode=RFQInputMode.POSITION, position_input=RFQPositionInput(pos, env),
        unknown=RFQUnknownSpec(path, *bounds, initial_guess=guess), target=RFQTarget(RFQTargetLabel.PRICE, target)))


@pytest.mark.parametrize("key,term,true", [
    ("premium", "amount", 4.0), ("0", "amount", 4.0), ("margin", "rate", 0.03), ("1", "rate", 0.03),
    ("backend", "rate", 0.01), ("event", "amount", 2.0)])
def test_leg_terms_solve_back_on_one_solve(key, term, true):
    pos, env, engine = build()
    target = pos.get_trade_value(env)
    engine.events = 0
    wrong = copy.copy(pos)
    i = ["premium", "margin", "backend", "event"].index(key) if not key.isdigit() else int(key)
    from dataclasses import replace
    wrong.cash_legs = [replace(leg, **{term: 5.0 * true}) if j == i else leg for j, leg in enumerate(pos.cash_legs)]
    quote = solve(wrong, env, f"cash_legs[{key}].{term}", (0.0, 50.0 * true), target)
    assert is_close(quote.solved_value, true, rel_tol=1e-9, abs_tol=1e-9)
    assert quote.engine_summary["valuation"] == "fixed_product"
    assert (engine.events, engine.prices, engine.folds) == (1, 0, 0)
    wrong.cash_legs[i] = replace(wrong.cash_legs[i], **{term: quote.solved_value})
    assert quote.trade_value == wrong.get_trade_value(env)


def test_leg_id_addresses_a_leg():
    pos, env, _ = build()
    quote = solve(pos, env, f"cash_legs[{pos.cash_legs[0].leg_id}].amount", (0.0, 50.0), pos.get_trade_value(env))
    assert is_close(quote.solved_value, 4.0, abs_tol=1e-7)


@pytest.mark.parametrize("path,match", [
    ("cash_legs[nope].amount", "no cash leg"), ("cash_legs[9].amount", "no cash leg"),
    ("cash_legs[premium].rate", "amount"), ("cash_legs[margin].amount", "rate"), ("cash_legs[margin]", "cash_legs")])
def test_bad_leg_paths_are_refused(path, match):
    pos, env, _ = build()
    with pytest.raises(ValidationError, match=match):
        solve(pos, env, path, (0.0, 1.0), 0.0)


def test_ambiguous_name_and_negative_amount_are_refused():
    pos, env, _ = build()
    with pytest.raises(ValidationError, match="direction"):
        solve(pos, env, "cash_legs[premium].amount", (-1.0, 1.0), 0.0)
    pos.cash_legs.append(DeterministicLeg(PAYS, name="premium", amount=1.0))
    with pytest.raises(ValidationError, match="2 cash legs"):
        solve(pos, env, "cash_legs[premium].amount", (0.0, 1.0), 0.0)


def test_a_product_unknown_still_needs_a_product_field():
    pos, env, _ = build()
    with pytest.raises(ValidationError, match="Unsupported RFQ field_path"):
        solve(pos, env, "nonsense", (0.0, 1.0), 0.0)


@pytest.mark.parametrize("path,bounds,ki_leg,route,events", [
    ("ko_rate", (0.0, 1.0), False, "folded_search", 1), ("ko_rate", (0.0, 1.0), True, "fixed_events", 2),
    ("vol", (0.1, 0.4), False, "folded_search", 1), ("barrier_config.ko_barrier", (101.0, 120.0), False,
                                                     "folded_search", 1),
    ("vol", (0.1, 0.4), True, "event_route", None)])
def test_routes_count_their_event_solves_and_agree_with_the_position(path, bounds, ki_leg, route, events):
    pos, env, engine = build(ki_leg=ki_leg)
    x = {"ko_rate": 0.12, "vol": 0.23}.get(path, 105.0)
    note, market = copy.deepcopy(pos.product), copy.deepcopy(env)
    UNKNOWN_ADAPTERS[path].set_value(note, market, x)
    true = copy.copy(pos)
    true.product = note
    target = true.get_trade_value(market)
    engine.events = engine.prices = engine.folds = 0
    quote = solve(pos, env, path, bounds, target, guess=x * 1.01)
    assert quote.engine_summary["valuation"] == route
    if events is not None:
        assert engine.events == events
    assert abs(quote.unit_residual) <= 1e-8
    note, market = copy.deepcopy(pos.product), copy.deepcopy(env)
    UNKNOWN_ADAPTERS[path].set_value(note, market, quote.solved_value)
    true.product = note
    assert quote.trade_value == true.get_trade_value(market)


@pytest.mark.parametrize("path,bounds,x", [("ko_rate", (0.0, 1.0), 0.12), ("vol", (0.1, 0.4), 0.23)])
def test_a_shortcut_that_disagrees_falls_back_to_the_event_route(path, bounds, x):
    """The engine's plain and folded prices are skewed; only the event route is right."""
    pos, env, engine = build(skew=0.01)
    note, market = copy.deepcopy(pos.product), copy.deepcopy(env)
    UNKNOWN_ADAPTERS[path].set_value(note, market, x)
    true = copy.copy(pos)
    true.product = note
    quote = solve(pos, env, path, bounds, true.get_trade_value(market), guess=x * 1.01)
    assert quote.engine_summary["valuation"] == "event_route"
    assert is_close(quote.solved_value, x, rel_tol=1e-6) and abs(quote.unit_residual) <= 1e-8


def test_premium_only_needs_no_event_statistics(monkeypatch):
    pos, env, engine = build()
    pos.cash_legs = pos.cash_legs[:1]
    monkeypatch.setattr(engine, "calculate_event_stats", lambda *a, **k: pytest.fail("no event statistics needed"))
    quote = solve(pos, env, "vol", (0.1, 0.4), pos.get_trade_value(env), guess=0.21)
    assert is_close(quote.solved_value, 0.20, abs_tol=1e-6)


def test_a_seasoned_position_is_seen_from_the_valuation_date():
    """A position struck half a year ago: leg times count from its initial date (AC4b)."""
    warnings.simplefilter("ignore")
    ts = row_to_request("snowball_option", PRODUCT_SPECS["snowball_option"].example,
                        today=date(2026, 6, 16)).request.termsheet_input
    env = build_pricing_env_from_market_kwargs(dict(ts.market_kwargs, valuation_date=datetime(2026, 12, 16)))
    paid = [0.25, 0.5, 0.75, 1.0]
    legs = [DeterministicLeg(PAYS, name="old", amount=9.0, payment_time=0.1),
            DeterministicLeg(PAYS, name="late", amount=50.0, payment_time=0.9),
            AccrualLeg(RECEIVES, name="margin", rate=0.03, base=BaseAmount(6150.0, BaseAmountMode.ABSOLUTE),
                       schedule=LegSchedule([0.0] + paid[:-1], paid, paid))]
    pos = EquityPosition(product=build_product_from_termsheet(ts), quantity=1.0, entry_price=0.0, underlying="U",
                         engine=build_engine_from_termsheet(ts), entry_timestamp=datetime(2026, 6, 16), cash_legs=legs)
    target = pos.get_trade_value(env)
    for path, bounds, true in (("cash_legs[late].amount", (0.0, 500.0), 50.0), ("ko_rate", (0.0, 1.0), 0.15)):
        quote = solve(pos, env, path, bounds, target)
        assert is_close(quote.solved_value, true, abs_tol=1e-6)
        assert is_close(quote.trade_value, target, abs_tol=1e-7)
        assert [leg.name for leg in quote.leg_values] == ["late", "margin"]
    with pytest.raises(ValidationError, match="before the valuation date"):
        solve(pos, env, "cash_legs[old].amount", (0.0, 50.0), target)


@pytest.mark.parametrize("product_type", AUTOCALLS)
@pytest.mark.parametrize("engine", ["quad", "pde", "mc"])
def test_flagged_fields_do_not_move_an_event(product_type, engine):
    warnings.simplefilter("ignore")
    spec = PRODUCT_SPECS[product_type]
    name = next(e for e in spec.engines if engine in e)
    values = dict(spec.example, engine=name)
    if engine == "mc":
        values["engine_params"] = "num_paths=2000; seed=7"
    ts = row_to_request(product_type, values, today=date(2026, 12, 16)).request.termsheet_input
    env = build_pricing_env_from_market_kwargs(ts.market_kwargs)
    pricer, note = build_engine_from_termsheet(ts), build_product_from_termsheet(ts)
    streams = frozenset({EventType.KO, EventType.MATURITY_NO_KO, EventType.MATURITY_WITH_KI})
    base = pricer.price_with_events(note, env, streams=streams).event_distribution.probabilities
    fields = [p for p, a in UNKNOWN_ADAPTERS.items() if a.events_fixed and "." in p and a.supports(note, env)]
    assert "barrier_config.ko_rate" in fields
    for path in fields:
        moved = copy.deepcopy(note)
        UNKNOWN_ADAPTERS[path].set_value(moved, env, 0.31)
        after = pricer.price_with_events(moved, env, streams=streams).event_distribution.probabilities
        assert set(after) == set(base)
        assert all(np.array_equal(base[k], after[k]) for k in base), path


def test_only_cash_terms_are_flagged():
    flagged = {a.field_path for a in UNKNOWN_ADAPTERS.values() if a.events_fixed}
    assert flagged == {"barrier_config.ko_rate", "post_barrier_config.ko_rate", "coupon_config.coupon_rate", "payout",
                       "rebate", "range_config.accrual_rate"}
