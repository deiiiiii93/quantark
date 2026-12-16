"""The RFQ row catalog: a flat row of any product becomes an RFQRequest that solves (spec AC1b, AC2-AC2e, AC4)."""
import copy
import warnings
from datetime import date, datetime

import pytest

from quantark.rfq import RFQService
from quantark.rfq.builders import (
    build_engine_from_termsheet,
    build_pricing_env_from_market_kwargs,
    build_product_from_termsheet,
)
from quantark.rfq.catalog import PRODUCT_SPECS, RowError, catalog_json, row_to_request
from quantark.rfq.registry import ENGINE_BUILDERS, UNKNOWN_ADAPTERS, is_leg_path
from quantark.util.calendar.day_counter import DayCountConvention
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

TODAY = date(2026, 12, 14)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _price(request):
    ts = request.termsheet_input
    return float(build_engine_from_termsheet(ts).price(build_product_from_termsheet(ts),
                                                        build_pricing_env_from_market_kwargs(ts.market_kwargs)))


def _priced_at(request, field_path, value):
    ts = request.termsheet_input
    product = build_product_from_termsheet(ts)
    env = build_pricing_env_from_market_kwargs(ts.market_kwargs)
    UNKNOWN_ADAPTERS[field_path.lower()].set_value(product, env, value)
    return float(build_engine_from_termsheet(ts).price(product, env))


def test_fourteen_products_and_no_spot_instrument():
    assert len(PRODUCT_SPECS) == 14
    assert "spot_instrument" not in PRODUCT_SPECS
    assert {s.sheet for s in PRODUCT_SPECS.values()}.__len__() == 14


def test_every_engine_named_is_registered():
    for spec in PRODUCT_SPECS.values():
        assert spec.default_engine == spec.engines[0]
        for name in spec.engines:
            assert name in ENGINE_BUILDERS._builders, (spec.product_type, name)


def test_every_unknown_is_registered_for_its_product():
    for spec in PRODUCT_SPECS.values():
        for unknown in spec.unknowns:
            assert is_leg_path(unknown.field_path) or unknown.field_path.lower() in UNKNOWN_ADAPTERS, (
                spec.product_type, unknown.name)


def test_catalog_json_is_plain_data():
    import json
    data = catalog_json()
    json.dumps(data)
    assert [p["product_type"] for p in data["products"]] == list(PRODUCT_SPECS)


@pytest.mark.parametrize("product_type", list(PRODUCT_SPECS))
def test_example_row_solves_and_reprices(product_type):
    spec = PRODUCT_SPECS[product_type]
    row = row_to_request(product_type, spec.example, today=TODAY)
    quote = RFQService().quote(row.request)
    assert quote.converged
    achieved = _priced_at(row.request, row.request.unknown.field_path, quote.solved_value)
    assert is_close(achieved, row.request.target.value, abs_tol=1e-6)


def _unknown_cases():
    for spec in PRODUCT_SPECS.values():
        for unknown in spec.unknowns:
            if is_leg_path(unknown.field_path):             # test_rfq_row_legs.py
                continue
            yield pytest.param(spec.product_type, unknown.name, id=f"{spec.product_type}-{unknown.name}")


@pytest.mark.parametrize("product_type,unknown", list(_unknown_cases()))
def test_every_dropdown_unknown_solves_back_to_its_value(product_type, unknown):
    spec = PRODUCT_SPECS[product_type]
    values = dict(spec.example, unknown=unknown, target_value=1.0, lower=None, upper=None, guess=None)
    if unknown == "initial_price":                      # solvable against absolute levels only
        values = dict(_abs_example(product_type), unknown=unknown, target_value=1.0, initial_price=6150.0)
    if unknown == "reset_trigger_barrier":
        values["reset_trigger_barrier"] = 85.0
    row = row_to_request(product_type, values, today=TODAY)
    known = UNKNOWN_ADAPTERS[row.request.unknown.field_path.lower()].get_value(
        build_product_from_termsheet(row.request.termsheet_input),
        build_pricing_env_from_market_kwargs(row.request.termsheet_input.market_kwargs))
    target = _price(row.request)
    values["target_value"] = target
    values["guess"] = known / row.unknown_scale          # a price not monotone in the unknown has two roots
    row = row_to_request(product_type, values, today=TODAY)
    quote = RFQService().quote(row.request)
    assert is_close(_priced_at(row.request, row.request.unknown.field_path, quote.solved_value), target,
                    abs_tol=1e-6)
    assert is_close(quote.solved_value, known, rel_tol=1e-4, abs_tol=1e-6), (quote.solved_value, known)


def test_dated_row_reprices_by_hand_and_builder_defaults_calendar_days():
    spec = PRODUCT_SPECS["snowball_option"]
    row = row_to_request("snowball_option", spec.example, today=TODAY)
    env = build_pricing_env_from_market_kwargs(row.request.termsheet_input.market_kwargs)
    assert env.day_count_convention == DayCountConvention.CALENDAR_DAYS
    product = build_product_from_termsheet(row.request.termsheet_input)
    assert product.initial_date == datetime(2026, 12, 14)
    assert product.exercise_date == datetime(2027, 12, 14)
    ko = product.barrier_config.ko_observation_schedule.records
    assert ko[-1].observation_date == datetime(2027, 12, 14)
    quote = RFQService().quote(row.request)
    by_hand = copy.deepcopy(product)
    UNKNOWN_ADAPTERS["ko_rate"].set_value(by_hand, env, quote.solved_value)
    engine = build_engine_from_termsheet(row.request.termsheet_input)
    assert is_close(float(engine.price(by_hand, env)), quote.achieved_price, abs_tol=1e-9)


def test_market_builder_without_conventions_prices_a_dated_vanilla():
    spec = PRODUCT_SPECS["european_vanilla_option"]
    row = row_to_request("european_vanilla_option", spec.example, today=TODAY)
    assert _price(row.request) > 0.0


def test_seasoned_trade_is_refused():
    spec = PRODUCT_SPECS["snowball_option"]
    with pytest.raises(RowError, match="seasoned") as err:
        row_to_request("snowball_option", dict(spec.example, trade_date="2026-12-01"), today=TODAY)
    assert err.value.column == "trade_date"


def test_blank_trade_date_is_the_valuation_date():
    spec = PRODUCT_SPECS["snowball_option"]
    row = row_to_request("snowball_option", dict(spec.example, trade_date=None, valuation_date="2026-12-15"),
                         today=TODAY)
    assert build_product_from_termsheet(row.request.termsheet_input).initial_date == datetime(2026, 12, 15)


# --------------------------------------------------------------------------- percent levels (D6, AC2e)

def _snowball(**over):
    spec = PRODUCT_SPECS["snowball_option"]
    values = dict(spec.example, spot=6150.0, initial_price=None, ko_barrier=103, ki_barrier=75)
    values.update(over)
    return values


def test_percent_levels_scale_by_the_reference():
    row = row_to_request("snowball_option", _snowball(), today=TODAY)
    product = build_product_from_termsheet(row.request.termsheet_input)
    assert is_close(product.initial_price, 6150.0)
    assert is_close(product.barrier_config.ko_barrier, 6334.5)
    assert is_close(product.barrier_config.ki_barrier, 4612.5)
    assert is_close(product.strike, 6150.0)


@pytest.mark.parametrize("ko", [103, "103%", "103"])
def test_percent_spellings_agree(ko):
    row = row_to_request("snowball_option", _snowball(ko_barrier=ko), today=TODAY)
    assert is_close(build_product_from_termsheet(row.request.termsheet_input).barrier_config.ko_barrier, 6334.5)


def test_solved_level_comes_back_in_percent():
    values = _snowball(unknown="ko_barrier", target_value=1.0)
    target = _price(row_to_request("snowball_option", values, today=TODAY).request)
    row = row_to_request("snowball_option", dict(values, target_value=target), today=TODAY)
    quote = RFQService().quote(row.request)
    assert row.unknown_unit == "% of initial_price"
    assert is_close(quote.solved_value / row.unknown_scale, 103.0, rel_tol=1e-5)
    assert is_close(row.unknown_scale, 61.5)


def test_abs_mode_keeps_levels():
    row = row_to_request("snowball_option", _snowball(levels="abs", ko_barrier=6334.5, ki_barrier=4612.5,
                                                      strike=6150.0), today=TODAY)
    product = build_product_from_termsheet(row.request.termsheet_input)
    assert is_close(product.barrier_config.ko_barrier, 6334.5)
    assert row.unknown_unit == "fraction"           # the unknown is ko_rate, a rate in either mode


def test_rates_accept_percent_text():
    row = row_to_request("snowball_option", _snowball(ko_rate="15%", unknown="vol", target_value=6000.0),
                         today=TODAY)
    assert is_close(build_product_from_termsheet(row.request.termsheet_input).barrier_config.ko_rate, 0.15)


# --------------------------------------------------------------------------- spot (D13)

def test_blank_spot_uses_the_lookup():
    row = row_to_request("european_vanilla_option",
                         dict(PRODUCT_SPECS["european_vanilla_option"].example, spot=None),
                         spot_lookup=lambda name: 101.5, today=TODAY)
    assert row.spot_source == "feed"
    assert row.request.termsheet_input.market_kwargs["spot"] == 101.5


def test_blank_spot_without_a_price_fails():
    with pytest.raises(RowError, match="no spot") as err:
        row_to_request("european_vanilla_option",
                       dict(PRODUCT_SPECS["european_vanilla_option"].example, spot=None),
                       spot_lookup=lambda name: None, today=TODAY)
    assert err.value.column == "spot"


def test_typed_spot_is_typed():
    row = row_to_request("european_vanilla_option", PRODUCT_SPECS["european_vanilla_option"].example,
                         spot_lookup=lambda name: 1.0, today=TODAY)
    assert row.spot_source == "typed"


# --------------------------------------------------------------------------- row errors (AC4 row half)

@pytest.mark.parametrize("product_type,override,column", [
    ("snowball_option", {"ko_barrier": "abc"}, "ko_barrier"),
    ("snowball_option", {"unknown": "strike_typo"}, "unknown"),
    ("snowball_option", {"ki_monitoring": "hourly"}, "ki_monitoring"),
    ("snowball_option", {"ki_monitoring": "none", "unknown": "ki_barrier"}, "unknown"),
    ("knock_in_termination_snowball_option", {"ki_monitoring": "continuous"}, "ki_monitoring"),
    ("knock_out_reset_snowball_option", {"unknown": "reset_trigger_barrier"}, "unknown"),
    ("snowball_option", {"ko_dates": "2027-01-14, 2028-01-14"}, "ko_dates"),
    ("snowball_option", {"tenor": None, "maturity_date": None}, "tenor"),
    ("snowball_option", {"target_value": None}, "target_value"),
    ("snowball_option", {"engine": "no_such_engine"}, "engine"),
    ("snowball_option", {"engine_params": "grid_points"}, "engine_params"),
    ("european_vanilla_option", {"not_a_column": 1}, "not_a_column"),
])
def test_bad_cells_name_their_column(product_type, override, column):
    with pytest.raises(RowError) as err:
        row_to_request(product_type, dict(PRODUCT_SPECS[product_type].example, **override), today=TODAY)
    assert err.value.column == column, str(err.value)
    assert isinstance(err.value, ValidationError)


def test_explicit_dates_override_the_rule():
    spec = PRODUCT_SPECS["snowball_option"]
    row = row_to_request("snowball_option", dict(spec.example, ko_dates="2027-06-14; 2027-12-14"), today=TODAY)
    records = build_product_from_termsheet(row.request.termsheet_input).barrier_config.ko_observation_schedule.records
    assert [r.observation_date for r in records] == [datetime(2027, 6, 14), datetime(2027, 12, 14)]


@pytest.mark.parametrize("mode,expect", [("daily", "records"), ("continuous", "continuous"),
                                         ("maturity", "one"), ("none", "none")])
def test_ki_monitoring_modes(mode, expect):
    spec = PRODUCT_SPECS["snowball_option"]
    row = row_to_request("snowball_option", dict(spec.example, ki_monitoring=mode, unknown="ko_rate"), today=TODAY)
    config = build_product_from_termsheet(row.request.termsheet_input).barrier_config
    if expect == "records":
        assert len(config.ki_observation_schedule.records) > 200
    elif expect == "continuous":
        assert config.ki_continuous
    elif expect == "one":
        assert [r.observation_date for r in config.ki_observation_schedule.records] == [datetime(2027, 12, 14)]
    else:
        assert config.ki_barrier is None


# --------------------------------------------------------------------------- CP1 review fixes

def _abs_example(product_type):
    """The example row with every level column converted to absolute (reference = spot = 6150)."""
    spec = PRODUCT_SPECS[product_type]
    values = dict(spec.example, levels="abs")
    for column in spec.columns:
        if column.kind == "level" and values.get(column.name) is not None:
            values[column.name] = values[column.name] * values["spot"] / 100.0
    if "strike" in {c.name for c in spec.columns} and values.get("strike") is None:
        values["strike"] = values["spot"]
    return values


def test_initial_price_unknown_needs_abs_levels():
    with pytest.raises(RowError, match="levels=abs") as err:
        row_to_request("snowball_option", dict(PRODUCT_SPECS["snowball_option"].example, unknown="initial_price"),
                       today=TODAY)
    assert err.value.column == "unknown"


def test_initial_price_bounds_are_around_spot_and_levels_stay_put():
    values = dict(_abs_example("snowball_option"), unknown="initial_price", initial_price=None)
    row = row_to_request("snowball_option", values, today=TODAY)
    assert row.request.unknown.lower_bound == pytest.approx(0.5 * 6150.0)
    assert row.request.unknown.upper_bound == pytest.approx(2.0 * 6150.0)
    product = build_product_from_termsheet(row.request.termsheet_input)
    assert product.barrier_config.ko_barrier == pytest.approx(6334.5)
    assert product.strike == pytest.approx(6150.0)


def test_initial_price_unknown_needs_a_typed_strike():
    values = dict(_abs_example("snowball_option"), unknown="initial_price", initial_price=None, strike=None)
    with pytest.raises(RowError) as err:
        row_to_request("snowball_option", values, today=TODAY)
    assert err.value.column == "strike"


@pytest.mark.parametrize("product_type,unknown,extra", [
    ("double_barrier_option", "strike", {}),
    ("knock_out_reset_snowball_option", "reset_trigger_barrier", {"reset_trigger_barrier": 85.0}),
    ("barrier_option", "barrier", {}),
    ("snowball_option", "ko_barrier", {}),
])
def test_abs_mode_bounds_are_in_absolute_units(product_type, unknown, extra):
    pct_row = row_to_request(product_type, dict(PRODUCT_SPECS[product_type].example, unknown=unknown, **extra),
                             today=TODAY)
    extra_abs = {k: v * 61.5 for k, v in extra.items()}
    abs_row = row_to_request(product_type, dict(_abs_example(product_type), unknown=unknown, **extra_abs),
                             today=TODAY)
    assert abs_row.request.unknown.lower_bound == pytest.approx(pct_row.request.unknown.lower_bound)
    assert abs_row.request.unknown.upper_bound == pytest.approx(pct_row.request.unknown.upper_bound)
    assert 0.1 * 6150.0 < abs_row.request.unknown.upper_bound < 4.0 * 6150.0


def test_any_registered_engine_is_accepted():
    values = dict(PRODUCT_SPECS["snowball_option"].example, engine="koreset_snowball_quad_engine")
    row = row_to_request("snowball_option", values, today=TODAY)
    assert row.request.termsheet_input.engine_spec.engine_name == "koreset_snowball_quad_engine"


@pytest.mark.parametrize("column,value", [("ko_barrier", -5), ("ki_barrier", 0), ("strike", -1)])
def test_a_bad_level_names_its_cell_with_the_typed_value(column, value):
    with pytest.raises(RowError) as err:
        row_to_request("snowball_option", dict(PRODUCT_SPECS["snowball_option"].example, **{column: value}),
                       today=TODAY)
    assert err.value.column == column
    assert str(value) in str(err.value)


def test_percent_text_bounds_of_a_level_unknown_are_percent_points():
    values = dict(PRODUCT_SPECS["snowball_option"].example, unknown="ko_barrier", lower="95%", upper="120%",
                  guess="103%")
    row = row_to_request("snowball_option", values, today=TODAY)
    assert row.request.unknown.lower_bound == pytest.approx(95.0 * 61.5)
    assert row.request.unknown.upper_bound == pytest.approx(120.0 * 61.5)
    assert row.request.unknown.initial_guess == pytest.approx(103.0 * 61.5)


def test_percent_text_in_an_abs_level_is_refused():
    with pytest.raises(RowError) as err:
        row_to_request("snowball_option", dict(_abs_example("snowball_option"), ko_barrier="103%"), today=TODAY)
    assert err.value.column == "ko_barrier"


def test_nan_in_a_text_cell_is_blank():
    row = row_to_request("snowball_option", dict(PRODUCT_SPECS["snowball_option"].example, rfq_ref=float("nan")),
                         today=TODAY)
    assert row.request.metadata["rfq_ref"] == ""


@pytest.mark.parametrize("mode", ["continuous", "none"])
def test_ki_dates_without_discrete_ki_are_refused(mode):
    values = dict(PRODUCT_SPECS["snowball_option"].example, ki_monitoring=mode, ki_dates="2027-06-14")
    with pytest.raises(RowError) as err:
        row_to_request("snowball_option", values, today=TODAY)
    assert err.value.column == "ki_dates"


def test_ko_reset_schedule_two_ends_on_schedule_one():
    values = dict(PRODUCT_SPECS["knock_out_reset_snowball_option"].example, ko_dates="2027-03-15; 2027-09-14")
    row = row_to_request("knock_out_reset_snowball_option", values, today=TODAY)
    product = build_product_from_termsheet(row.request.termsheet_input)
    post = product.post_barrier_config.ko_observation_schedule.records
    assert post[-1].observation_date == datetime(2027, 9, 14)


# --------------------------------------------------------------------------- exchange calendar

def _schedules(values):
    row = row_to_request("snowball_option", values, today=TODAY)
    product = build_product_from_termsheet(row.request.termsheet_input)
    ko = [r.observation_date.date() for r in product.barrier_config.ko_observation_schedule.records]
    ki = [r.observation_date.date() for r in product.barrier_config.ki_observation_schedule.records]
    return product, ko, ki


def test_rule_schedules_follow_the_sse_calendar_by_default():
    from quantark.rfq.schedule import trading_calendar
    sse = trading_calendar("china_sse")
    product, ko, ki = _schedules(_snowball(trade_date="2026-01-16", valuation_date="2026-01-16", tenor="1Y",
                                           ko_lockout=0))
    assert all(sse.is_trading_day(d) for d in ko + ki)
    assert date(2026, 2, 24) in ko and date(2026, 2, 16) not in ko
    assert date(2026, 10, 1) not in ki and date(2026, 10, 8) in ki
    _, ko_plain, ki_plain = _schedules(_snowball(trade_date="2026-01-16", valuation_date="2026-01-16", tenor="1Y",
                                                 ko_lockout=0, calendar="none"))
    assert date(2026, 2, 16) in ko_plain and date(2026, 10, 1) in ki_plain


def test_maturity_rolls_by_the_calendar():
    product, ko, _ = _schedules(_snowball(trade_date="2025-10-01", valuation_date="2025-10-01", tenor="1Y"))
    assert product.exercise_date == datetime(2026, 10, 8) and ko[-1] == date(2026, 10, 8)
    product, _, _ = _schedules(_snowball(trade_date="2025-09-01", valuation_date="2025-09-01",
                                         maturity_date="2026-10-01", tenor=None))
    assert product.exercise_date == datetime(2026, 10, 8)


def test_a_schedule_past_the_holiday_file_names_the_calendar_column():
    with pytest.raises(RowError, match="china_sse") as err:
        row_to_request("snowball_option", _snowball(trade_date="2030-06-03", valuation_date="2030-06-03"),
                       today=TODAY)
    assert err.value.column == "calendar"
    row_to_request("snowball_option", _snowball(trade_date="2030-06-03", valuation_date="2030-06-03",
                                                calendar="none"), today=TODAY)


def test_every_dated_sheet_has_the_calendar_column():
    for spec in PRODUCT_SPECS.values():
        names = [c.name for c in spec.columns]
        assert "calendar" in names, spec.product_type
