"""Scenario-grid aggregation (spec D10, A11-A13, AC7 a-c): totals are the position-order sum of quantity x value."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from quantark.execution.scenario_grid.aggregate import position_values, total
from quantark.execution.scenario_grid.contracts import (MEASURES, ColumnSide, GateRecord, GridColumn, PositionGrid,
                                                        UncoveredPosition, UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

SH = timezone(timedelta(hours=8))
NOW = datetime(2026, 9, 15, 10, 0, tzinfo=SH)
N_COL, N_SPOT = 4, 5
SHAPE = (len(MEASURES), N_COL, N_SPOT)


def _slab(seed, nan_cells=()):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=SHAPE) * 10.0 ** rng.integers(-3, 6)
    for cell in nan_cells:
        values[cell] = np.nan
    return values


def _position(pid, quantity, seed, *, states=("alive",), default="alive", nan_cells=(), unit_seed=None, arrears0=0.0,
              period=0.0, count0=0):
    values = {s: _slab(seed + 10 * k, nan_cells) for k, s in enumerate(states)}
    unit = None if unit_seed is None else {s: _slab(unit_seed + 10 * k) for k, s in enumerate(states)}
    return PositionGrid(position_id=pid, product_type="X", quantity=quantity, unit_notional=100.0,
                        contract_multiplier=1.0, mesh="own", gate=GateRecord(True), states=tuple(states),
                        default_state=default, values=values, live=np.ones(N_COL, dtype=bool), event_levels={},
                        arrears_unit=unit, arrears0=arrears0, arrears_period_cash=period, arrears_count0=count0)


def _grid(*positions, uncovered=()):
    columns = tuple(GridColumn(NOW + timedelta(hours=k), ColumnSide.AT, k / 8760.0) for k in range(N_COL))
    return UnderlyingScenarioGrid(underlying="IDX", built_at=NOW, spot0=100.0, spots=np.linspace(90.0, 110.0, N_SPOT),
                                  columns=columns, theta_gap_seconds=np.full(N_COL, 3600.0), positions=positions,
                                  uncovered=tuple(uncovered), provenance={})


def test_total_is_the_position_order_sum_of_quantity_times_value_bit_for_bit():
    book = (_position("a", 7.0, 1), _position("b", -3.5, 2), _position("c", 1e-3, 3), _position("d", -12345.0, 4))
    grid = _grid(*book)
    explicit = np.zeros(SHAPE)
    for p in book:
        explicit = explicit + p.quantity * p.values["alive"]
    got = grid.total()
    assert got.shape == SHAPE and np.array_equal(got, explicit)
    assert np.array_equal(total(grid), explicit)
    # no notional rescale, no multiplier: a different unit notional or multiplier label changes nothing
    relabelled = _grid(*(replace(p, unit_notional=1e6, contract_multiplier=300.0) for p in book))
    assert np.array_equal(relabelled.total(), explicit)
    # position order is the summation order: another order agrees only to rounding
    assert np.allclose(_grid(*reversed(book)).total(), explicit, rtol=1e-9, atol=1e-9)


def test_a_long_and_an_equal_short_total_exactly_zero_and_nan_cells_coincide():
    nan_cells = [(3, 1, 2), (3, 3, 0), (3, 3, 4)]
    long_, short = _position("long", 250.0, 5, nan_cells=nan_cells), _position("short", -250.0, 5, nan_cells=nan_cells)
    got = _grid(long_, short).total()
    mask = np.zeros(SHAPE, dtype=bool)
    for cell in nan_cells:
        mask[cell] = True
    assert np.array_equal(np.isnan(got), mask)
    assert np.all(got[~mask] == 0.0)


def test_quantity_k_gives_exactly_k_times_the_unit_slab():
    for k in (1.0, -1.0, 37.0, -0.125, 1e6):
        p = _position("p", k, 6)
        assert np.array_equal(_grid(p).total(), k * p.values["alive"])
    assert np.array_equal(_grid().total(), np.zeros(SHAPE))


def test_a_nan_in_one_position_is_nan_in_the_total_for_that_cell_only():
    a, b = _position("a", 2.0, 7, nan_cells=[(3, 0, 0)]), _position("b", 5.0, 8)
    got = _grid(a, b).total()
    assert np.isnan(got[3, 0, 0]) and np.isnan(got).sum() == 1


def test_uncovered_positions_contribute_nothing():
    p = _position("p", 3.0, 9)
    with_uncovered = _grid(p, uncovered=(UncoveredPosition("u", "Digital", "no 1D PDE solver"),))
    assert np.array_equal(with_uncovered.total(), _grid(p).total())


def test_a_state_toggle_changes_only_that_position():
    a = _position("a", 4.0, 10, states=("alive", "ki"))
    b = _position("b", -2.0, 11, states=("alive", "ki"), default="ki")
    grid = _grid(a, b)
    base = grid.total()
    assert np.array_equal(base, 0.0 + 4.0 * a.values["alive"] + -2.0 * b.values["ki"])
    toggled = grid.total(states={"a": "ki"})
    assert np.array_equal(toggled, 0.0 + 4.0 * a.values["ki"] + -2.0 * b.values["ki"])
    assert np.array_equal(toggled - base, (0.0 + 4.0 * a.values["ki"] + -2.0 * b.values["ki"]) - base)
    assert np.array_equal(grid.total(states={"b": "ki"}), base)                 # the default, said explicitly
    for bad in ({"zzz": "ki"}, {"a": "dead"}):
        with pytest.raises(ValidationError):
            grid.total(states=bad)
    single = _position("s", 1.0, 12)
    with pytest.raises(ValidationError):
        _grid(single).total(states={"s": "ki"})                                 # a state the position does not have


def test_arrears_toggle_is_linear_in_the_missed_period_count():
    period = 0.75
    p = _position("phx", 3.0, 13, states=("alive", "ki"), unit_seed=14, arrears0=2.0 * period, period=period, count0=2)
    other = _position("o", 1.0, 15)
    grid = _grid(p, other)
    more = grid.total(arrears={"phx": 5})
    expected = 0.0 + 3.0 * (p.values["alive"] + (5 * period - 2.0 * period) * p.arrears_unit["alive"]) + other.values["alive"]
    assert np.array_equal(more, expected)
    assert np.array_equal(position_values(p, "ki", 0), p.values["ki"] + (0.0 - 2.0 * period) * p.arrears_unit["ki"])
    # the build instant's own count is the default
    assert np.array_equal(grid.total(arrears={"phx": 2}), grid.total())
    for bad in ({"o": 1}, {"phx": -1}, {"phx": 1.5}, {"nope": 1}, {"phx": True}):
        with pytest.raises(ValidationError):
            grid.total(arrears=bad)
    # unequal coupon periods (period cash 0.0): only the build instant's own count can be asked for
    unequal = _grid(replace(p, arrears_period_cash=0.0))
    assert np.array_equal(unequal.total(arrears={"phx": 2}), unequal.total())
    with pytest.raises(ValidationError):
        unequal.total(arrears={"phx": 3})
