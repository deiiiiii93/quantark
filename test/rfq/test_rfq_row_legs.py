"""RFQ rows with size, target basis and cash legs (spec 2026-12-16 AC7, AC8 a, AC9, AC10)."""
import copy
import warnings
from datetime import date, datetime

import pytest

from quantark.cashleg import (
    AutocallableCashLeg,
    AutocallableLegType,
    DeterministicLeg,
    FixedPayoffLeg,
    LegDirection,
    PaymentTrigger,
)
from quantark.portfolio import EquityPosition
from quantark.rfq import RFQService, RFQTargetBasis
from quantark.rfq.builders import (build_engine_from_termsheet, build_pricing_env_from_market_kwargs,
                                   build_product_from_termsheet)
from quantark.rfq.catalog import PRODUCT_SPECS, RowError, quote_outputs, row_to_request
from quantark.rfq.registry import UNKNOWN_ADAPTERS, is_leg_path
from quantark.util.numerical import is_close

TODAY = date(2026, 12, 16)
AUTOCALLS = ("snowball_option", "knock_in_termination_snowball_option", "knock_out_reset_snowball_option",
             "phoenix_option")
WITH_LEGS = [p for p in PRODUCT_SPECS if p != "futures"]
BASE_LEGS = dict(premium="2%", premium_dir="pay", margin_rate=0.03, margin_dir="receive")
NOTE_LEGS = dict(backend_premium=0.01, backend_premium_dir="pay", backend_interest="1%", backend_interest_dir="pay",
                 rebate_leg=0.02, rebate_leg_dir="receive", min_return=0.005, min_return_dir="receive",
                 event_amount=0.003, event_dir="receive", event_trigger="ko", event_offset_days=2)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def legs_of(product_type):
    names = {c.name for c in PRODUCT_SPECS[product_type].columns}
    return {k: v for k, v in {**BASE_LEGS, **NOTE_LEGS}.items() if k in names}


def row(product_type, **values):
    return row_to_request(product_type, {**PRODUCT_SPECS[product_type].example, **values}, today=TODAY)


def rebuild(request, value=None):
    """The quoted position from the term sheet's parts, with a solved product or market field, and its market."""
    sheet = request.termsheet_input
    product, env = build_product_from_termsheet(sheet), build_pricing_env_from_market_kwargs(sheet.market_kwargs)
    path, legs = request.unknown.field_path, list(sheet.cash_legs)
    if value is not None and is_leg_path(path):
        from dataclasses import replace
        name, term = path[len("cash_legs["):].split("].")
        legs = [replace(leg, **{term: value}) if leg.name == name else leg for leg in legs]
    elif value is not None:
        UNKNOWN_ADAPTERS[path.lower()].set_value(product, env, value)
    return EquityPosition(product=product, quantity=sheet.quantity, entry_price=0.0, underlying="U",
                          engine=build_engine_from_termsheet(sheet), entry_timestamp=datetime(2026, 12, 16),
                          cash_legs=legs), env


def solve_back(product_type, unknown, known, **values):
    """Price the row at ``known``, then solve the row for it; returns the solved row and quote."""
    column = PRODUCT_SPECS[product_type].unknown(unknown).column
    priced = row(product_type, **{**values, column: known, "unknown": unknown, "target_value": 0.0})
    pos, env = rebuild(priced.request)
    target = pos.get_trade_value(env)
    asked = row(product_type, **{**values, column: None if column != "div_yield" else known, "unknown": unknown,
                                 "target_value": target, "guess": known})
    quote = RFQService().quote(asked.request)
    assert quote.converged
    back, back_env = rebuild(asked.request, quote.solved_value)
    assert is_close(back.get_trade_value(back_env), target, abs_tol=1e-8 * abs(pos.quantity), rel_tol=1e-12)
    assert is_close(quote.solved_value / asked.unknown_scale, known, rel_tol=1e-5, abs_tol=1e-8)
    return asked, quote


def _leg_unknowns():
    for product_type in WITH_LEGS:
        for unknown in PRODUCT_SPECS[product_type].unknowns:
            if is_leg_path(unknown.field_path):
                yield pytest.param(product_type, unknown.name, id=f"{product_type}-{unknown.name}")


def test_leg_unknowns_offered():
    offered = {p: [u.name for u in PRODUCT_SPECS[p].unknowns if is_leg_path(u.field_path)] for p in PRODUCT_SPECS}
    every = ["premium", "margin_rate", "backend_premium", "backend_interest", "rebate_leg", "min_return", "event_amount"]
    assert offered["futures"] == [] and offered["european_vanilla_option"] == every[:2]
    assert offered["snowball_option"] == offered["phoenix_option"] == offered["knock_out_reset_snowball_option"] == every
    assert offered["knock_in_termination_snowball_option"] == [u for u in every if u != "backend_interest"]


@pytest.mark.parametrize("product_type,unknown", list(_leg_unknowns()))
def test_every_leg_unknown_solves_back(product_type, unknown):
    legs = legs_of(product_type)
    known = {"premium": 0.02, "margin_rate": 0.03, "backend_premium": 0.01, "backend_interest": 0.01,
             "rebate_leg": 0.02, "min_return": 0.005, "event_amount": 0.003}[unknown]
    _, quote = solve_back(product_type, unknown, known, quantity=50, side="sell", **legs)
    assert quote.engine_summary["valuation"] == "fixed_product" and len(quote.leg_values) == len(
        [k for k in legs if k.endswith("_dir")])


PRODUCT_UNKNOWN = {"european_vanilla_option": ("strike", 95.0), "american_option": ("strike", 95.0),
                   "cash_or_nothing_digital_option": ("payout", 900.0), "asian_option": ("strike", 95.0),
                   "barrier_option": ("barrier", 125.0), "double_barrier_option": ("upper_barrier", 125.0),
                   "one_touch_option": ("barrier", 115.0), "double_one_touch_option": ("upper_barrier", 125.0),
                   "range_accrual_option": ("accrual_rate", 0.05), "phoenix_option": ("coupon_rate", 0.01)}


@pytest.mark.parametrize("product_type", WITH_LEGS)
def test_a_product_unknown_solves_back_with_legs(product_type):
    unknown, known = PRODUCT_UNKNOWN.get(product_type, ("ko_rate", 0.15))
    solve_back(product_type, unknown, known, notional=1e7, **legs_of(product_type))


@pytest.mark.parametrize("product_type", AUTOCALLS)
@pytest.mark.parametrize("family", ["pde", "mc"])
def test_autocallables_solve_back_on_other_engines(product_type, family):
    engine = next(e for e in PRODUCT_SPECS[product_type].engines if family in e)
    params = "num_paths=4000; seed=7" if family == "mc" else None
    solve_back(product_type, "ko_rate", 0.15, engine=engine, engine_params=params, quantity=10,
               margin_frequency="monthly", **legs_of(product_type))


@pytest.mark.parametrize("product_type", AUTOCALLS)
def test_autocallable_vol_with_every_leg(product_type):
    _, quote = solve_back(product_type, "vol", 0.22, lower=0.1, upper=0.4, **legs_of(product_type))
    expected = "event_route" if product_type.startswith("knock_in") else "folded_search"
    assert quote.engine_summary["valuation"] == expected


def test_reset_trigger_row_solves_vol_with_legs():
    _, quote = solve_back("knock_out_reset_snowball_option", "vol", 0.22, lower=0.15, upper=0.3,
                          reset_trigger_barrier=85.0, **BASE_LEGS)
    assert quote.engine_summary["valuation"] == "event_route"


@pytest.mark.parametrize("frequency", ["at_end", "monthly"])
def test_a_trade_date_ahead_solves_back(frequency):
    asked, quote = solve_back("snowball_option", "ko_rate", 0.15, trade_date="2027-01-18",
                              **dict(legs_of("snowball_option"), margin_frequency=frequency))
    assert asked.request.termsheet_input.cash_legs[0].payment_time == pytest.approx(33 / 365)


def test_knock_in_event_leg():
    _, quote = solve_back("snowball_option", "ko_rate", 0.15, event_amount=0.01, event_dir="pay", event_trigger="ki")
    assert -0.01 * 6150 < quote.leg_values[0].value < 0.0


def test_the_fair_coupon_with_a_premium_is_the_product_only_one_at_a_shifted_target():
    """AC8 a: a holder who pays 2 % today and wants the trade worth 6050 needs a product worth 6050 + 123."""
    with_leg = RFQService().quote(row("snowball_option", target_value=6050.0, premium="2%", premium_dir="pay").request)
    alone = RFQService().quote(row("snowball_option", target_value=6050.0 + 0.02 * 6150.0).request)
    assert is_close(with_leg.solved_value, alone.solved_value, abs_tol=1e-10)
    assert is_close(with_leg.leg_values[0].value, -123.0, abs_tol=1e-9)


def test_rows_book_the_legs_they_say():
    request = row("snowball_option", quantity=10, side="sell", **legs_of("snowball_option")).request
    sheet = request.termsheet_input
    trade = 10 * 6150.0
    assert sheet.quantity == -10.0
    legs = {leg.name: leg for leg in sheet.cash_legs}
    assert list(legs) == ["premium", "margin", "backend_premium", "backend_interest", "rebate_leg", "min_return", "event"]
    premium, event = legs["premium"], legs["event"]
    assert isinstance(premium, DeterministicLeg) and is_close(premium.amount, 0.02 * trade)
    assert premium.direction is LegDirection.BUYER_PAYS and premium.payment_time == 0.0
    assert isinstance(event, FixedPayoffLeg) and event.trigger is PaymentTrigger.AT_KO
    assert is_close(event.amount, 0.003 * trade) and event.payment_offset_days == 2
    kinds = {"margin": (AutocallableLegType.MARGIN, 0.03, True), "backend_premium": (AutocallableLegType.BACKEND_PREMIUM, 0.01, False),
             "backend_interest": (AutocallableLegType.BACKEND_INTEREST, 0.01, True),
             "rebate_leg": (AutocallableLegType.REBATE, 0.02, True),
             "min_return": (AutocallableLegType.MINIMUM_RETURN, 0.005, False)}
    for name, (kind, rate, annual) in kinds.items():
        leg = legs[name]
        assert isinstance(leg, AutocallableCashLeg) and leg.leg_type is kind
        assert is_close(leg.notional * leg.rate, rate * trade)
        assert is_close(leg.accrual_factors[0], 90 / 365 if annual else 1.0)
        assert is_close(leg.terminal_accrual_factor, 1.0)


def test_abs_amounts_are_cash_for_the_whole_trade():
    values = dict(quantity=10, leg_amounts="abs", premium=5000, premium_dir="pay", rebate_leg=800,
                  rebate_leg_dir="receive", rebate_leg_accrual="flat", margin_rate="3%", margin_dir="receive")
    legs = {leg.name: leg for leg in row("snowball_option", **values).request.termsheet_input.cash_legs}
    assert legs["premium"].amount == 5000.0
    assert is_close(legs["rebate_leg"].notional * legs["rebate_leg"].rate, 800.0)
    assert is_close(legs["margin"].notional * legs["margin"].rate, 0.03 * 61500.0)      # rates stay rates
    asked, quote = solve_back("snowball_option", "premium", 5000.0, **{k: v for k, v in values.items() if k != "premium"})
    assert asked.unknown_unit == "abs" and is_close(quote.solved_value, 5000.0, rel_tol=1e-9)


@pytest.mark.parametrize("engine", ["snowball_quad_engine", "pdeengine", "snowball_mcengine"])
def test_a_knock_in_termination_ends_in_one_of_three_ways(engine):
    """ko, ki and maturity are exclusive on this sheet: together they are the flat leg paid however the note ends."""
    product_type = "knock_in_termination_snowball_option"
    assert PRODUCT_SPECS[product_type].column("event_trigger").choices == ("ko", "ki", "maturity")
    engine = next(e for e in PRODUCT_SPECS[product_type].engines if engine.split("_")[-1] in e)
    size = dict(quantity=100, engine=engine, engine_params="num_paths=4000; seed=7" if "mc" in engine else None)

    def worth(**legs):
        pos, env = rebuild(row(product_type, **size, **legs).request)
        return next(iter(pos.get_trade_value_breakdown(env).leg_pvs.values())).pv

    ko, ki, maturity = (worth(event_amount=0.01, event_dir="receive", event_trigger=t) for t in ("ko", "ki", "maturity"))
    assert min(ko, ki, maturity) > 0.0
    assert is_close(ko + ki + maturity, worth(backend_premium=0.01, backend_premium_dir="receive"), rel_tol=1e-6)


def test_solved_abs_is_cash_for_every_amount():
    """A solved amount reads the same way whichever column it was typed in."""
    for unknown in ("premium", "backend_premium", "rebate_leg", "min_return", "event_amount"):
        prefix = "event" if unknown == "event_amount" else unknown
        asked = row("snowball_option", quantity=10, unknown=unknown, target_value=61000.0, **{f"{prefix}_dir": "receive"},
                    ko_rate=0.10)
        out = quote_outputs(asked, RFQService().quote(asked.request))
        assert is_close(out["solved_abs"], out["solved_value"] * 61500.0, rel_tol=1e-12), unknown


def test_margin_base_and_premium_date():
    legs = {leg.name: leg for leg in row("european_vanilla_option", premium="2%", premium_dir="pay",
                                         premium_date="2027-03-16", margin_rate=0.03, margin_dir="receive",
                                         margin_base="20%", margin_frequency="quarterly", quantity=2,
                                         contract_multiplier=5).request.termsheet_input.cash_legs}
    assert legs["premium"].payment_time == pytest.approx(90 / 365)
    assert legs["margin"].base.value == pytest.approx(0.2 * 2 * 5 * 6150.0) and len(legs["margin"].schedule.payment_times) == 4


@pytest.mark.parametrize("product_type", WITH_LEGS)
def test_size_scales_cash_not_the_solved_fraction(product_type):
    """AC9: 1 unit and 1000 units (typed as notional) give the same terms and 1000 times the cash."""
    legs = legs_of(product_type)
    one = row(product_type, unknown="premium", target_value=0.0, upper=2.0, **{**legs, "premium": None,
                                                                             "premium_dir": "pay"})
    pos, env = rebuild(one.request, 0.0)
    worth = pos.get_trade_value(env)
    direction = "pay" if worth > 0 else "receive"
    big = {**legs, "premium": None, "premium_dir": direction, "upper": 2.0}
    one = row(product_type, unknown="premium", target_value=0.0, **big)
    many = row(product_type, unknown="premium", target_value=0.0, notional=1000.0 * one.notional, **big)
    assert is_close(many.quantity, 1000.0) and is_close(many.notional, 1000.0 * one.notional)
    small_quote, big_quote = RFQService().quote(one.request), RFQService().quote(many.request)
    small_out, big_out = quote_outputs(one, small_quote), quote_outputs(many, big_quote)
    assert is_close(big_out["solved_value"], small_out["solved_value"], rel_tol=1e-9)
    assert is_close(big_out["solved_abs"], 1000.0 * small_out["solved_abs"], rel_tol=1e-9)
    assert is_close(big_out["product_value"], 1000.0 * small_out["product_value"], rel_tol=1e-9)


@pytest.mark.parametrize("unknown", ["vol", "ko_rate", "q"])
@pytest.mark.parametrize("legs", [{}, dict(margin_rate=0.01, margin_dir="receive")])
def test_a_whole_note_booked_as_one_unit_solves_like_many_small_ones(unknown, legs):
    """1 unit of 10 million is the same trade as 1626 units of 6150: same answer, same route, converged."""
    def solve(**size):
        asked = row("snowball_option", unknown=unknown, target_value=0.0, premium="98%", premium_dir="pay",
                    **{"ko_rate": 0.15, "vol": 0.22, **{unknown: None}} if unknown != "q" else
                    {"ko_rate": 0.15, "vol": 0.22}, **size, **legs)
        return RFQService().quote(asked.request)

    many, one = solve(notional=1e7), solve(contract_multiplier=1e7 / 6150)
    assert many.converged and one.converged
    assert is_close(one.solved_value, many.solved_value, rel_tol=1e-8)
    assert one.engine_summary["valuation"] == many.engine_summary["valuation"]
    assert abs(one.trade_value) <= 1e-11 * 1e7


def test_a_large_unit_at_a_target_away_from_zero_is_converged():
    asked = row("snowball_option", quantity=2, contract_multiplier=1e7 / 6150, unknown="vol", vol=None, ko_rate=0.15,
                target_value=0.97 * 2e7)
    assert RFQService().quote(asked.request).converged


@pytest.mark.parametrize("product_type,engine", [("double_one_touch_option", None), ("one_touch_option", "pdeengine")])
@pytest.mark.parametrize("values", [dict(target_basis="unit"), dict(quantity=2), dict(premium=0.1, premium_dir="pay"),
                                    dict(leg_amounts="abs", premium=4e6, premium_dir="pay", target_value=0.0)])
def test_a_unit_whose_size_is_its_rebate_solves(product_type, engine, values):
    """A touch option has no multiplier: a 10 million note is booked as its rebate, on a notional of 6150."""
    target = 4e6 * values.get("quantity", 1)
    asked = row(product_type, **{**dict(rebate=1e7, unknown="vol", vol=None, engine=engine, target_value=target,
                                        lower=0.05, upper=1.0), **values})
    quote = RFQService().quote(asked.request)
    assert quote.converged and abs(quote.unit_residual) <= 1e-9 * 1e7


@pytest.mark.parametrize("unknown,target", [("vol", 0.97), ("vol", 0.98), ("q", 0.97), ("q", 0.99)])
@pytest.mark.parametrize("values", [dict(quantity=2), dict(premium="98%", premium_dir="pay", target_value=0.0)])
def test_a_large_phoenix_unit_solves_on_pde(unknown, target, values):
    """Its PDE price carries about 1e-10 of rounding noise at this size."""
    asked = row("phoenix_option", **{**dict(engine="pdeengine", contract_multiplier=1e7 / 6150, unknown=unknown,
                                            coupon_rate=0.01, target_value=target * 2e7), **values})
    assert RFQService().quote(asked.request).converged


def test_the_other_side_is_the_exact_mirror():
    legs = legs_of("snowball_option")
    mirrored = {k: ({"pay": "receive", "receive": "pay"}[v] if k.endswith("_dir") else v) for k, v in legs.items()}
    buy = RFQService().quote(row("snowball_option", quantity=7, target_value=43000.0, **legs).request)
    sell = RFQService().quote(row("snowball_option", quantity=7, side="sell", target_value=-43000.0, **mirrored).request)
    assert is_close(sell.solved_value, buy.solved_value, abs_tol=1e-12)
    assert is_close(sell.trade_value, -buy.trade_value, rel_tol=1e-12)
    for a, b in zip(buy.leg_values, sell.leg_values):
        assert is_close(a.value, -b.value) and a.name == b.name


def test_target_basis_column():
    legs = dict(BASE_LEGS)
    cash = RFQService().quote(row("snowball_option", quantity=20, target_value=0.97 * 20 * 6150.0, **legs).request)
    share = row("snowball_option", quantity=20, target_basis="notional", target_value="97%", **legs)
    unit = row("snowball_option", quantity=20, target_basis="unit", target_value=0.97 * 6150.0, **legs)
    assert share.target_basis is RFQTargetBasis.NOTIONAL_FRACTION
    for asked in (share, unit):
        assert is_close(RFQService().quote(asked.request).solved_value, cash.solved_value, abs_tol=1e-9)


def test_futures_take_a_size():
    asked = row("futures", quantity=3, side="sell", multiplier=200, target_basis="unit",
                target_value=200 * 6170.0)
    assert asked.quantity == -3.0 and asked.notional == pytest.approx(3 * 200 * 6150.0)
    assert RFQService().quote(asked.request).converged


def test_defaults_are_one_unit_long_without_legs():
    asked = row("snowball_option")
    sheet = asked.request.termsheet_input
    assert (sheet.quantity, sheet.cash_legs, asked.target_basis) == (1.0, (), RFQTargetBasis.TRADE_VALUE)


@pytest.mark.parametrize("product_type,values,column", [
    ("snowball_option", dict(premium=0.02), "premium_dir"),
    ("snowball_option", dict(unknown="premium"), "premium_dir"),
    ("snowball_option", dict(premium_dir="pay"), "premium"),
    ("snowball_option", dict(margin_base=0.5), "margin_rate"),
    ("snowball_option", dict(event_trigger="ko"), "event_amount"),
    ("snowball_option", dict(premium=-0.02, premium_dir="pay"), "premium"),
    ("snowball_option", dict(margin_rate=-0.02, margin_dir="pay"), "margin_rate"),
    ("snowball_option", dict(premium=2, premium_dir="pay"), "premium"),
    ("snowball_option", dict(margin_rate=3, margin_dir="pay"), "margin_rate"),
    ("snowball_option", dict(margin_rate=0.03, margin_dir="pay", margin_base=1.5), "margin_base"),
    ("snowball_option", dict(premium="2%", premium_dir="pay", leg_amounts="abs"), "premium"),
    ("snowball_option", dict(quantity=2, notional=1e6), "notional"),
    ("snowball_option", dict(quantity=-2), "quantity"),
    ("snowball_option", dict(quantity="50%"), "quantity"),
    ("snowball_option", dict(notional="50%"), "notional"),
    ("snowball_option", dict(notional=0), "notional"),
    ("snowball_option", dict(side="long"), "side"),
    ("snowball_option", dict(margin_rate=0.03, margin_dir="pay", margin_frequency="yearly"), "margin_frequency"),
    ("knock_in_termination_snowball_option", dict(margin_rate=0.03, margin_dir="pay", margin_frequency="at_end"),
     "margin_frequency"),
    ("knock_in_termination_snowball_option", dict(backend_interest=0.03), "backend_interest"),
    ("european_vanilla_option", dict(backend_premium=0.03), "backend_premium"),
    ("futures", dict(premium=0.03), "premium"),
    ("snowball_option", dict(premium=0.02, premium_dir="pay", premium_date="2026-12-01"), "premium_date"),
    ("snowball_option", dict(premium=0.02, premium_dir="pay", trade_date="2027-01-18", premium_date="2027-01-04"),
     "premium_date"),
    ("snowball_option", dict(ki_monitoring="none", ki_barrier=None, event_amount=0.01, event_dir="pay",
                             event_trigger="ki"), "event_trigger"),
    ("snowball_option", dict(ki_monitoring="none", ki_barrier=None, event_amount=0.01, event_dir="pay",
                             event_trigger="maturity_ki"), "event_trigger"),
    ("snowball_option", dict(event_amount=0.01, event_dir="pay", event_offset_days=-1), "event_offset_days"),
    ("snowball_option", dict(unknown="premium", premium_dir="pay", lower=-0.1), "lower"),
    ("snowball_option", dict(target_value="0.5%"), "target_value"),
    ("snowball_option", dict(target_value="0.5%", target_basis="unit"), "target_value"),
    ("knock_in_termination_snowball_option", dict(event_amount=0.01, event_dir="pay", event_trigger="maturity_ki"),
     "event_trigger"),
    ("knock_out_reset_snowball_option", dict(ko_dates="2027-03-16; 2027-06-16", backend_premium=0.01,
                                             backend_premium_dir="pay"), "ko_dates"),
])
def test_bad_leg_cells_name_their_column(product_type, values, column):
    with pytest.raises(RowError) as err:
        row(product_type, **values)
    assert err.value.column == column, str(err.value)


@pytest.mark.parametrize("product_type,values", [
    ("snowball_option", dict(levels="abs", unknown="ko_barrier", ko_rate=0.15, strike=6150.0, ki_barrier=4612.5)),
    ("snowball_option", dict(levels="abs", unknown="initial_price", strike=6150.0, ko_barrier=6334.5, ki_barrier=4612.5)),
    ("cash_or_nothing_digital_option", dict(unknown="payout")),
    ("snowball_option", dict(unknown="premium", premium_dir="pay", leg_amounts="abs"))])
@pytest.mark.parametrize("bound", ["lower", "upper", "guess"])
def test_a_percentage_bound_on_an_absolute_unknown_is_refused(product_type, values, bound):
    """103% of what? It used to read as 1.03 in price units."""
    with pytest.raises(RowError, match="percentage") as err:
        row(product_type, **values, **{bound: "103%"})
    assert err.value.column == bound


INITIAL = dict(levels="abs", unknown="initial_price", strike=6150.0, ko_barrier=6334.5, ki_barrier=4612.5)


@pytest.mark.parametrize("values,column", [
    (dict(notional=1e6), "notional"), (dict(premium=0.02, premium_dir="pay"), "leg_amounts"),
    (dict(margin_rate=0.03, margin_dir="pay", leg_amounts="abs"), "margin_rate"),
    (dict(backend_interest=0.03, backend_interest_dir="pay", leg_amounts="abs"), "backend_interest")])
def test_an_initial_price_unknown_refuses_legs_on_the_notional(values, column):
    with pytest.raises(RowError) as err:
        row("snowball_option", **INITIAL, **values)
    assert err.value.column == column


def test_an_initial_price_unknown_takes_cash_legs():
    asked = row("snowball_option", **INITIAL, target_value=6000.0, premium=100.0, premium_dir="pay", leg_amounts="abs")
    quote = RFQService().quote(asked.request)
    assert asked.notional is None and is_close(quote.product_value, 6100.0, abs_tol=1e-6)


def test_new_columns_use_groups_the_form_knows():
    groups = {"quote", "market", "solve", "dates", "contract", "schedule", "engine"}
    kinds = {"number", "level", "int", "text", "bool", "choice", "date", "dates", "tenor", "kv"}
    for spec in PRODUCT_SPECS.values():
        assert {c.group for c in spec.columns} <= groups and {c.kind for c in spec.columns} <= kinds


def test_quote_outputs_carry_the_breakdown():
    asked = row("snowball_option", quantity=2, target_value=12000.0, **BASE_LEGS)
    quote = RFQService().quote(asked.request)
    out = quote_outputs(asked, quote)
    assert out["status"] == "solved" and is_close(out["trade_value"], out["product_value"] + out["legs_value"])
    assert out["leg_values"].startswith("premium=-246") and "; margin=" in out["leg_values"]
    plain = row("snowball_option")
    assert quote_outputs(plain, RFQService().quote(plain.request))["legs_value"] == 0.0
