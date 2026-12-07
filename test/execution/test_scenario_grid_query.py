"""Scenario-grid lookup (spec D12, A3, A11-A13; AC7 d-f, AC9): query, state toggles, pnl."""
import math
import statistics
import time as clock
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pytest

from quantark.execution.scenario_grid.contracts import (MEASURES, ColumnSide, GateRecord, GridColumn, GridExposure,
                                                        GridPnl, PositionGrid, UncoveredPosition,
                                                        UnderlyingScenarioGrid)
from quantark.util.exceptions import ValidationError

SH = timezone(timedelta(hours=8))
NOW = datetime(2026, 9, 15, 10, 0, tzinfo=SH)
SPOTS = 100.0 * (0.90 + 0.05 * np.arange(5))               # 90, 95, 100, 105, 110
PV, DELTA, GAMMA, THETA, VEGA = range(5)
# instants: now | +1h | +2h (paired: a fixing) | +3h
COLUMNS = (GridColumn(NOW, ColumnSide.AT, 0.0),
           GridColumn(NOW + timedelta(hours=1), ColumnSide.AT, 1 / 8760),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.BEFORE, 2 / 8760),
           GridColumn(NOW + timedelta(hours=2), ColumnSide.AFTER, 2 / 8760),
           GridColumn(NOW + timedelta(hours=3), ColumnSide.AT, 3 / 8760))
SHAPE = (5, len(COLUMNS), len(SPOTS))


def _slab(seed, theta_nan_cols=()):
    values = np.random.default_rng(seed).normal(size=SHAPE) * 50.0
    for k in theta_nan_cols:
        values[THETA, k] = np.nan
    return values


def _position(pid, quantity, seed, *, states=("alive",), default="alive", event_levels=None, theta_nan_cols=(),
              unit_seed=None, gate_passed=True, legs=False, **kw):
    return PositionGrid(
        position_id=pid, product_type="X", quantity=quantity, unit_notional=100.0, contract_multiplier=1.0,
        mesh="own", gate=GateRecord(gate_passed), states=tuple(states), default_state=default,
        values={s: _slab(seed + 10 * k, theta_nan_cols) for k, s in enumerate(states)},
        live=np.ones(len(COLUMNS), dtype=bool), event_levels=event_levels or {}, legs_excluded=legs,
        arrears_unit=None if unit_seed is None else {s: _slab(unit_seed + 10 * k) for k, s in enumerate(states)}, **kw)


def _grid(*positions, uncovered=()):
    gaps = np.array([3600.0, 3600.0, 3600.0, 3600.0, np.nan])
    return UnderlyingScenarioGrid(underlying="IDX", built_at=NOW, spot0=100.0, spots=SPOTS, columns=COLUMNS,
                                  theta_gap_seconds=gaps, positions=positions, uncovered=tuple(uncovered),
                                  provenance={})


@pytest.fixture()
def grid():
    return _grid(_position("a", 4.0, 1, states=("alive", "ki"), event_levels={2: (103.0,), 3: (103.0,)},
                           theta_nan_cols=(2, 3, 4)),
                 _position("b", -2.5, 2, theta_nan_cols=(4,)),
                 _position("c", 10.0, 3, theta_nan_cols=(4,)))


def test_query_is_exact_at_nodes_and_per_position_sums_to_the_total(grid):
    total = grid.total()
    for k, column in enumerate(COLUMNS):
        for i, spot in enumerate(SPOTS):
            got = grid.query(float(spot), column.timestamp, side=column.side)
            assert isinstance(got, GridExposure) and got.side is column.side and got.spot == spot
            for m, name in enumerate(MEASURES):
                value = getattr(got, name)
                assert value == total[m, k, i] or (math.isnan(value) and math.isnan(total[m, k, i]))
                acc = 0.0
                for p in grid.positions:
                    contribution = got.per_position[p.position_id][name]
                    cell = p.quantity * p.values[p.default_state][m, k, i]
                    assert contribution == cell or (math.isnan(contribution) and math.isnan(cell))
                    acc = acc + contribution
                assert acc == value or (math.isnan(acc) and math.isnan(value))
            assert got.delta_cash == got.delta * spot and got.gamma_cash_1pct == got.gamma * spot * spot / 100.0
            assert got.theta_gap_seconds == grid.theta_gap_seconds[k] or math.isnan(got.theta_gap_seconds)
    assert list(grid.query(100.0, NOW).per_position) == ["a", "b", "c"]


def test_spot_interpolation_is_linear_in_log_spot_and_time_interpolation_in_calendar_time(grid):
    total = grid.total()
    s = 97.0
    w = math.log(s / 95.0) / math.log(100.0 / 95.0)
    got = grid.query(s, NOW)
    for m in (PV, DELTA, GAMMA, VEGA):
        assert getattr(got, MEASURES[m]) == pytest.approx((1 - w) * total[m, 0, 1] + w * total[m, 0, 2], rel=1e-12)
    t = NOW + timedelta(minutes=15)
    got = grid.query(100.0, t)
    assert got.side is ColumnSide.AT and got.timestamp == t
    for m in (PV, DELTA, GAMMA, VEGA):
        assert getattr(got, MEASURES[m]) == pytest.approx(0.75 * total[m, 0, 2] + 0.25 * total[m, 1, 2], rel=1e-12)
    both = grid.query(s, t)
    corners = [(1 - w) * total[PV, k, 1] + w * total[PV, k, 2] for k in (0, 1)]
    assert both.pv == pytest.approx(0.75 * corners[0] + 0.25 * corners[1], rel=1e-12)
    # an aware timestamp in another zone is the same instant
    utc = grid.query(100.0, t.astimezone(timezone.utc))
    assert utc.pv == got.pv


def test_theta_between_instants_is_the_roll_to_the_next_instant_over_the_remaining_gap():
    """CP3: two stored rolls with different gaps are never blended; the label is the gap the number covers."""
    a, b = _position("a", 4.0, 1, theta_nan_cols=(2, 3, 4)), _position("b", -2.5, 2, theta_nan_cols=(4,))
    gaps = np.array([1800.0, 5400.0, 86400.0, 86400.0, np.nan])
    grid = UnderlyingScenarioGrid(underlying="IDX", built_at=NOW, spot0=100.0, spots=SPOTS, columns=COLUMNS,
                                  theta_gap_seconds=gaps, positions=(a, b), uncovered=(), provenance={})
    total = grid.total()
    got = grid.query(100.0, NOW + timedelta(minutes=15))                  # a quarter of the way to column 1
    assert got.theta == pytest.approx(total[PV, 1, 2] - got.pv, rel=1e-12)
    assert got.theta == pytest.approx(0.75 * (total[PV, 1, 2] - total[PV, 0, 2]), rel=1e-12)
    assert got.theta_gap_seconds == 0.75 * 1800.0
    for pid, p in (("a", a), ("b", b)):
        mine = got.per_position[pid]
        assert mine["theta"] == pytest.approx(p.quantity * p.values["alive"][PV, 1, 2] - mine["pv"], rel=1e-12)
    # after a fixing the stored theta of the event column is NaN (A2), the roll to the next instant is not
    late = grid.query(100.0, NOW + timedelta(hours=2, minutes=30))
    assert late.theta == pytest.approx(total[PV, 4, 2] - late.pv, rel=1e-12) and late.theta_gap_seconds == 43200.0
    # at a node the stored value and gap are returned untouched
    node = grid.query(100.0, NOW)
    assert node.theta == total[THETA, 0, 2] and node.theta_gap_seconds == 1800.0
    # a position on its last live instant has no next instant to roll to
    live = np.array([True, True, False, False, False])
    dying = replace(b, live=live)
    grid = UnderlyingScenarioGrid(underlying="IDX", built_at=NOW, spot0=100.0, spots=SPOTS, columns=COLUMNS,
                                  theta_gap_seconds=gaps, positions=(a, dying), uncovered=(), provenance={})
    last = grid.query(100.0, NOW + timedelta(hours=1, minutes=30))
    assert math.isnan(last.per_position["b"]["theta"]) and math.isnan(last.theta)
    assert not math.isnan(last.per_position["a"]["theta"])
    assert not math.isnan(grid.query(100.0, NOW + timedelta(minutes=30)).theta)


def test_a_lone_short_position_in_a_zero_cell_totals_positive_zero_like_total():
    p = _position("a", -1.0, 1)
    p.values["alive"][PV] = 0.0
    grid = _grid(p)
    got = grid.query(100.0, NOW)
    assert got.pv == 0.0 and math.copysign(1.0, got.pv) == 1.0 == math.copysign(1.0, grid.total()[PV, 0, 2])


def test_a_fixing_instant_defaults_to_before_and_is_never_interpolated_across(grid):
    total = grid.total()
    fixing = NOW + timedelta(hours=2)
    assert grid.query(100.0, fixing).side is ColumnSide.BEFORE
    assert grid.query(100.0, fixing).pv == total[PV, 2, 2]
    assert grid.query(100.0, fixing, side="after").pv == total[PV, 3, 2]
    assert grid.query(100.0, fixing, side=ColumnSide.AFTER).side is ColumnSide.AFTER
    # just before the fixing: between column 1 and the BEFORE column; just after: between the AFTER column and column 4
    before = grid.query(100.0, fixing - timedelta(minutes=30))
    assert before.pv == pytest.approx(0.5 * total[PV, 1, 2] + 0.5 * total[PV, 2, 2], rel=1e-12)
    after = grid.query(100.0, fixing + timedelta(minutes=30))
    assert after.pv == pytest.approx(0.5 * total[PV, 3, 2] + 0.5 * total[PV, 4, 2], rel=1e-12)
    # a side on an instant stored once is that one column
    assert grid.query(100.0, NOW, side="before").pv == total[PV, 0, 2]
    with pytest.raises(ValidationError):
        grid.query(100.0, fixing, side="sideways")
    with pytest.raises(ValidationError):
        grid.query(100.0, fixing - timedelta(minutes=30), side="after")          # no fixing there


def test_no_extrapolation_in_spot_or_time_and_bad_inputs(grid):
    for spot in (89.999, 110.001, 0.0, -5.0, float("nan")):
        with pytest.raises(ValidationError):
            grid.query(spot, NOW)
    for stamp in (NOW - timedelta(seconds=1), NOW + timedelta(hours=3, seconds=1), NOW.replace(tzinfo=None), "now"):
        with pytest.raises(ValidationError):
            grid.query(100.0, stamp)
    assert grid.query(90.0, NOW + timedelta(hours=3)).spot == 90.0 and grid.query(110.0, NOW).spot == 110.0


def test_near_event_level_flags_the_cells_holding_a_level_of_a_column_in_use(grid):
    fixing = NOW + timedelta(hours=2)
    assert grid.query(102.0, fixing).near_event_level and grid.query(104.9, fixing, side="after").near_event_level
    assert grid.query(100.0, fixing).near_event_level and grid.query(105.0, fixing).near_event_level   # a cell edge
    assert not grid.query(97.0, fixing).near_event_level and not grid.query(107.0, fixing).near_event_level
    assert not grid.query(102.0, NOW).near_event_level
    assert grid.query(102.0, fixing - timedelta(minutes=1)).near_event_level      # the before column is in use
    assert not grid.query(102.0, NOW + timedelta(minutes=30)).near_event_level


def test_a_state_or_arrears_toggle_changes_only_that_position(grid):
    base = grid.query(97.0, NOW + timedelta(minutes=20))
    toggled = grid.query(97.0, NOW + timedelta(minutes=20), states={"a": "ki"})
    assert toggled.per_position["b"] == base.per_position["b"] and toggled.per_position["c"] == base.per_position["c"]
    assert toggled.per_position["a"]["pv"] != base.per_position["a"]["pv"]
    untouched = grid.query(100.0, NOW)
    node = grid.query(100.0, NOW, states={"a": "ki"})
    assert node.per_position["a"]["pv"] == 4.0 * grid.positions[0].values["ki"][PV, 0, 2]
    assert grid.query(100.0, NOW) == untouched                 # a toggle never writes into the grid or its cache
    assert node.pv == grid.total(states={"a": "ki"})[PV, 0, 2]
    for bad in ({"a": "dead"}, {"zzz": "ki"}, {"b": "ki"}):
        with pytest.raises(ValidationError):
            grid.query(100.0, NOW, states=bad)
    phoenix = _position("phx", 3.0, 5, unit_seed=6, arrears0=2.0, arrears_period_cash=1.0, arrears_count0=2)
    other = _position("o", 1.0, 7)
    book = _grid(phoenix, other)
    more = book.query(100.0, NOW, arrears={"phx": 4})
    assert more.per_position["phx"]["pv"] == 3.0 * (phoenix.values["alive"][PV, 0, 2]
                                                    + (4 * 1.0 - 2.0) * phoenix.arrears_unit["alive"][PV, 0, 2])
    assert more.per_position["o"] == book.query(100.0, NOW).per_position["o"]
    assert more.pv == book.total(arrears={"phx": 4})[PV, 0, 2]
    with pytest.raises(ValidationError):
        book.query(100.0, NOW, arrears={"o": 1})


def test_partial_totals_are_visible(grid):
    assert grid.query(100.0, NOW).complete
    assert grid.query(100.0, NOW).gate_failed_positions == () == grid.query(100.0, NOW).uncovered_positions
    partial = _grid(_position("ok", 1.0, 1), _position("failed", 1.0, 2, gate_passed=False),
                    _position("legs", 1.0, 3, legs=True), uncovered=(UncoveredPosition("mc", "Asian", "MC only"),))
    got = partial.query(100.0, NOW)
    assert got.gate_failed_positions == ("failed",) and got.uncovered_positions == ("mc",)
    assert got.legs_excluded_positions == ("legs",) and not got.complete
    assert "mc" not in got.per_position and set(got.per_position) == {"ok", "failed", "legs"}
    for one in (dict(uncovered=(UncoveredPosition("mc", "Asian", "MC only"),)),):
        assert not _grid(_position("ok", 1.0, 1), **one).query(100.0, NOW).complete
    assert not _grid(_position("f", 1.0, 2, gate_passed=False)).query(100.0, NOW).complete
    assert not _grid(_position("l", 1.0, 3, legs=True)).query(100.0, NOW).complete


def test_pnl_is_the_claim_value_change_and_flags_cash_events(grid):
    total = grid.total()
    base = total[PV, 0, 2]
    early = grid.pnl(105.0, NOW + timedelta(hours=1))
    assert isinstance(early, GridPnl) and early.value == total[PV, 1, 3] - base and not early.cash_events_between
    assert grid.pnl(100.0, NOW) == GridPnl(0.0, False)
    fixing = NOW + timedelta(hours=2)
    assert not grid.pnl(105.0, fixing).cash_events_between                        # the before side: not fixed yet
    after = grid.pnl(105.0, fixing, side="after")
    assert after.cash_events_between and after.value == total[PV, 3, 3] - base
    assert grid.pnl(105.0, NOW + timedelta(hours=3)).cash_events_between
    # the baseline is always the default states; the query side takes the toggle
    toggled = grid.pnl(100.0, NOW, states={"a": "ki"})
    assert toggled.value == grid.total(states={"a": "ki"})[PV, 0, 2] - base
    with pytest.raises(ValidationError):
        grid.pnl(120.0, NOW)


def test_median_query_time_for_a_hundred_positions_is_under_a_millisecond():
    positions = tuple(_position(f"p{k}", (-1.0) ** k * (k + 1), 100 + k, states=("alive", "ki"),
                                event_levels={2: (103.0,), 3: (103.0,)}) for k in range(100))
    book = _grid(*positions)
    book.query(100.0, NOW)                                                       # first call builds the lookup cache
    stamps = [NOW + timedelta(minutes=7 * k) for k in range(25)]
    times = []
    for k in range(400):
        spot = 91.0 + (k % 180) * 0.1
        started = clock.perf_counter()
        book.query(spot, stamps[k % 25])
        times.append(clock.perf_counter() - started)
    median = statistics.median(times)
    print(f"QUERY 100 positions: median {median * 1e6:.1f} us, p95 {sorted(times)[379] * 1e6:.1f} us")
    assert median < 1e-3
    toggled = [replace(p) for p in positions]                                    # toggles stay cheap too
    assert len(toggled) == 100
    started = clock.perf_counter()
    book.query(97.0, NOW, states={"p3": "ki", "p40": "ki"})
    assert clock.perf_counter() - started < 5e-3


def test_time_of_day_helper_is_not_needed_the_axis_is_absolute(grid):
    assert time(10, 0) == NOW.timetz().replace(tzinfo=None)
    assert grid.query(100.0, NOW).timestamp == NOW


# --- incremental update bookkeeping (spec 2026-12-07: P&L since each size entered the book, provisional) ---------

def _old_pnl_value(grid, spot, timestamp, side=None):
    """The pnl value as computed before segment bookkeeping existed: there.pv - here.pv."""
    from quantark.execution.scenario_grid.query import query
    return query(grid, spot, timestamp, side=side).pv - query(grid, grid.spot0, grid.built_at).pv


def test_pnl_of_a_never_updated_grid_is_bitwise_unchanged(grid):
    from quantark.execution.scenario_grid.query import position_claims

    opened = position_claims(grid, grid.spot0, grid.built_at)
    stamped = _grid(*(replace(p, opened_at=NOW, opened_spot=100.0, opened_value=opened[p.position_id])
                      for p in grid.positions))
    for spot, t, side in ((105.0, NOW + timedelta(hours=1), None), (97.3, NOW + timedelta(minutes=95), None),
                          (110.0, NOW + timedelta(hours=2), "after"), (100.0, NOW, None)):
        expected = _old_pnl_value(grid, spot, t, side)
        assert grid.pnl(spot, t, side=side).value == expected            # opened_value None: read at the build point
        assert stamped.pnl(spot, t, side=side).value == expected         # opened_value stamped as the builder does


def test_pnl_counts_realized_and_segments(grid):
    from quantark.execution.scenario_grid.contracts import RealizedPnl
    from quantark.execution.scenario_grid.query import position_claims

    t1, t2 = NOW + timedelta(hours=1), NOW + timedelta(hours=3)
    v_a = position_claims(grid, 95.0, t1)["a"]
    base = position_claims(grid, grid.spot0, grid.built_at)
    a, b, c = grid.positions
    updated = replace(_grid(replace(a, opened_at=t1, opened_spot=95.0, opened_value=v_a, realized_pnl=-7.25), b, c),
                      realized=(RealizedPnl("gone", 3.5, t1),), updated_at=t1)
    now = position_claims(updated, 104.0, t2)
    expected = (a.quantity * (now["a"] - v_a) + b.quantity * (now["b"] - base["b"])
                + c.quantity * (now["c"] - base["c"]) - 7.25 + 3.5)
    assert math.isclose(updated.pnl(104.0, t2).value, expected, rel_tol=1e-13, abs_tol=1e-9)


def test_pnl_before_the_last_update_raises(grid):
    later = replace(grid, updated_at=NOW + timedelta(hours=2))
    with pytest.raises(ValidationError, match="update"):
        later.pnl(100.0, NOW + timedelta(hours=1))
    later.pnl(100.0, NOW + timedelta(hours=3))                                   # at or after the update: fine


def test_a_closed_position_with_cash_outside_flags_cash_events(grid):
    from quantark.execution.scenario_grid.contracts import RealizedPnl

    t1 = NOW + timedelta(minutes=30)
    ended = replace(grid, realized=(RealizedPnl("ko", -40.0, t1, cash_outside=True),), updated_at=t1)
    result = ended.pnl(100.0, NOW + timedelta(hours=1))
    assert result.cash_events_between and result.value == _old_pnl_value(grid, 100.0, NOW + timedelta(hours=1)) - 40.0


def test_a_provisional_position_makes_the_exposure_incomplete(grid):
    a, b, c = grid.positions
    flagged = _grid(a, replace(b, provisional_terms=True), c)
    got = flagged.query(100.0, NOW)
    assert got.provisional_positions == ("b",) and got.complete is False
    assert grid.query(100.0, NOW).provisional_positions == () and grid.query(100.0, NOW).complete is True


def test_position_claims_match_query_per_contract(grid):
    from quantark.execution.scenario_grid.query import position_claims

    for spot, t, side in ((100.0, NOW, None), (101.7, NOW + timedelta(minutes=40), None),
                          (95.0, NOW + timedelta(hours=2), None), (95.0, NOW + timedelta(hours=2), "after")):
        claims = position_claims(grid, spot, t, side=side)
        got = grid.query(spot, t, side=side)
        for p in grid.positions:
            assert p.quantity * claims[p.position_id] == got.per_position[p.position_id]["pv"]
    fixing = NOW + timedelta(hours=2)
    assert position_claims(grid, 95.0, fixing) == position_claims(grid, 95.0, fixing, side="before")
