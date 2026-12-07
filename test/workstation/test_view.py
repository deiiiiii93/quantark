"""Scenario-grid screen snapshot (T5, spec AC1, AC2, AC4, AC7).

Every expected number is ``query`` (or ``total``) called directly with HARD-CODED inputs: the side per grid, the
instant, the spot nodes and the states are literals here, never read back from the snapshot or from screen code.
Floats are compared with ``==`` (bit for bit); NaN only matches NaN.
"""
import json
import math
from datetime import timedelta

import numpy as np
import pytest

from workstation.synthetic import SPOT0, at, idx_grid, make_book, smile_grid

from quantark.execution.scenario_grid.aggregate import total
from quantark.execution.scenario_grid.contracts import MEASURES, ColumnSide, ScenarioGridBook
from quantark.execution.scenario_grid.query import query
from quantark.util.exceptions import ValidationError
from quantark.workstation import PriceBoard
from quantark.workstation.hub import encode_message
from quantark.workstation.screens.scenario_grid.view import build_snapshot, normalise_view

NOW = at(0, 10, 10)
FIELDS = ("pv", "delta", "gamma", "theta", "vega", "delta_cash", "gamma_cash_1pct")
GREEKS = ("pv", "delta", "gamma", "theta", "vega")


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def assert_exposure(row, expected, fields=FIELDS):
    for f in fields:
        assert same(row[f], getattr(expected, f)), (f, row[f], getattr(expected, f))


def board(prices=None, when=None):
    b = PriceBoard()
    b.update(prices or {"IDX": 101.3, "SMILE": 99.7}, when or NOW - timedelta(seconds=2))
    return b


def snap(book, view=None, prices=None, now=NOW):
    return build_snapshot(book, prices or board(), view or {}, now)


def row(snapshot, name):
    return next(u for u in snapshot["underlyings"] if u["name"] == name)


# --- AC1: book rows -------------------------------------------------------------------------------------------------

def test_book_rows_at_now_equal_query(book):
    s = snap(book)
    assert s["view"]["stop"] == "now"
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, NOW))
    assert_exposure(row(s, "SMILE")["exposure"], query(book.grids["SMILE"], 99.7, NOW))
    assert row(s, "IDX")["price"] == {"state": "live", "price": 101.3, "at": NOW - timedelta(seconds=2)}
    assert row(s, "IDX")["change"] == 101.3 - SPOT0


def test_a_pinned_intraday_fixing_reads_the_side_only_where_the_fixing_is(book):
    s = snap(book, {"set": "1d", "stop": "2026-09-15T13:45:00+08:00", "side": "after"})
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, at(0, 13, 45)))     # no side: IDX
    assert_exposure(row(s, "SMILE")["exposure"], query(book.grids["SMILE"], 99.7, at(0, 13, 45), side="after"))
    assert row(s, "IDX")["side"] is None and row(s, "SMILE")["side"] == "after"


def test_todays_close_before_and_a_later_close_after(book):
    s = snap(book, {"set": "1d", "stop": "2026-09-15T15:00:00+08:00", "side": "before"})
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, at(0, 15), side="before"))
    assert_exposure(row(s, "SMILE")["exposure"], query(book.grids["SMILE"], 99.7, at(0, 15)))
    s = snap(book, {"set": "closes", "stop": "2026-09-16T15:00:00+08:00", "side": "after"})
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, at(1, 15), side="after"))
    assert_exposure(row(s, "SMILE")["exposure"], query(book.grids["SMILE"], 99.7, at(1, 15)))


def test_toggles_reach_query_and_mark_the_underlying(book):
    view = {"set": "closes", "stop": "2026-09-17T15:00:00+08:00", "states": {"IDX": {"sb1": "ki", "kin": "alive"}},
            "arrears": {"IDX": {"ph1": 3}}}
    s = snap(book, view)
    expected = query(book.grids["IDX"], 101.3, at(2, 15), states={"sb1": "ki", "kin": "alive"}, arrears={"ph1": 3})
    assert_exposure(row(s, "IDX")["exposure"], expected)
    assert row(s, "IDX")["non_default"] is True and row(s, "SMILE")["non_default"] is False


def test_a_grid_out_of_its_time_range_is_dashed_alone(book):
    s = snap(book, now=at(0, 9, 45))
    assert row(s, "SMILE")["time_state"] == "out_of_time_range" and row(s, "SMILE")["exposure"] is None
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, at(0, 9, 45)))
    s = snap(book, {"set": "closes", "stop": "2026-09-18T15:00:00+08:00"})
    assert row(s, "SMILE")["time_state"] == "out_of_time_range" and row(s, "SMILE")["exposure"] is None
    assert row(s, "IDX")["exposure"] is not None


def test_status_lists_gate_uncovered_and_completeness(book):
    status = row(snap(book), "IDX")["status"]
    assert status["gate_failed"] == ["bad"] and status["complete"] is False
    assert status["uncovered"] == [{"position_id": "asian", "product_type": "Asian", "reason": "MC only"}]
    assert row(snap(book), "SMILE")["status"]["complete"] is True


def test_a_provisional_note_is_listed_and_the_row_is_not_complete():
    """A same-day note booked by an incremental update is in the total on terms that are not final yet."""
    from dataclasses import replace

    smile = smile_grid()
    first = smile.positions[0]
    marked = replace(smile, positions=(replace(first, provisional_terms=True),) + smile.positions[1:])
    s = snap(make_book(IDX=idx_grid(), SMILE=marked))
    status = row(s, "SMILE")["status"]
    assert status["provisional"] == [first.position_id] and status["complete"] is False
    assert status["gate_failed"] == [] and status["uncovered"] == []
    assert row(snap(make_book(IDX=idx_grid(), SMILE=smile)), "SMILE")["status"]["provisional"] == []
    flags = {p["position_id"]: p["provisional"] for p in snap(make_book(IDX=idx_grid(), SMILE=marked),
                                                    {"selected": "SMILE"})["selected"]["positions"]}
    assert flags[first.position_id] is True and not any(v for k, v in flags.items() if k != first.position_id)


# --- AC1: positions -------------------------------------------------------------------------------------------------

def test_positions_are_the_query_contributions_in_position_order_and_sum_to_the_row(book):
    view = {"selected": "IDX", "set": "closes", "stop": "2026-09-16T15:00:00+08:00", "side": "before",
            "states": {"IDX": {"sb1": "ki"}}}
    s = snap(book, view)
    expected = query(book.grids["IDX"], 101.3, at(1, 15), side="before", states={"sb1": "ki"})
    positions = s["selected"]["positions"]
    assert [p["position_id"] for p in positions] == ["sb1", "ph1", "kin", "bad"]
    for p in positions:
        for f in GREEKS:
            assert same(p["contribution"][f], expected.per_position[p["position_id"]][f])
    for f in GREEKS:
        running = 0.0
        for p in positions:
            running = running + p["contribution"][f]
        assert same(running, row(s, "IDX")["exposure"][f])
    sb1, ph1, kin, bad = positions
    assert sb1["state"] == "ki" and sb1["default_state"] == "alive" and sb1["states"] == ["alive", "ki"]
    assert kin["state"] == "ki" and kin["default_state"] == "ki"
    assert ph1["arrears"] == {"count": 1, "count0": 1, "adjustable": True}
    assert sb1["arrears"] is None and bad["gate_passed"] is False
    assert s["selected"]["uncovered"] == [{"position_id": "asian", "product_type": "Asian", "reason": "MC only"}]


def test_open_underlyings_carry_their_positions(book):
    s = snap(book, {"selected": "IDX", "open": ["SMILE"]})
    expected = query(book.grids["SMILE"], 99.7, NOW)
    [only] = s["open"]["SMILE"]
    assert only["position_id"] == "sm1" and same(only["contribution"]["delta"], expected.per_position["sm1"]["delta"])


# --- AC2: ladder ----------------------------------------------------------------------------------------------------

def _col(grid, when, side):
    return next(k for k, c in enumerate(grid.columns) if c.timestamp == when and c.side is side)


def test_ladder_rows_are_grid_nodes_at_round_moves_with_last_inserted(book):
    grid = book.grids["IDX"]
    s = snap(book, {"selected": "IDX", "set": "closes", "stop": "2026-09-16T15:00:00+08:00", "side": "before"})
    ladder = s["selected"]["ladder"]
    fixed = [r for r in ladder["rows"] if not r["last"]]
    nodes = [60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20]   # 105% ... 95%
    assert [r["spot"] for r in fixed] == [grid.spots[j] for j in nodes]
    assert [r["move"] for r in fixed] == [k * 0.5 / 100.0 for k in range(10, -11, -1)]
    table = total(grid)
    col = _col(grid, at(1, 15), ColumnSide.BEFORE)
    for r, j in zip(fixed, nodes):
        for m, name in enumerate(MEASURES):
            assert same(r[name], float(table[m, col, j])), (j, name)
        assert_exposure(r, query(grid, grid.spots[j], at(1, 15), side="before"), GREEKS)
    last = [r for r in ladder["rows"] if r["last"]]
    assert len(last) == 1 and last[0]["spot"] == 101.3
    spots = [r["spot"] for r in ladder["rows"]]
    assert spots == sorted(spots, reverse=True)                       # LAST sits in spot order
    assert_exposure(last[0], query(grid, 101.3, at(1, 15), side="before"), GREEKS)
    pv_now = query(grid, 101.3, NOW).pv
    for r in ladder["rows"]:
        assert same(r["pnl_vs_now"], r["pv"] - pv_now)
    assert ladder["fixing_on_the_way"] is True                       # ph1 fixes at today's close


@pytest.mark.parametrize("step,count", [(0.25, 41), (0.5, 21), (1.0, 11)])
def test_ladder_step_sets_the_number_of_rows(book, step, count):
    s = snap(book, {"selected": "IDX", "step": step})
    assert len([r for r in s["selected"]["ladder"]["rows"] if not r["last"]]) == count


def test_ladder_rows_are_clipped_to_the_spot_axis():
    grid = idx_grid()
    narrow = type(grid)(**{**grid.__dict__, "spots": SPOT0 * (0.97 + 0.0025 * np.arange(25)),
                           "positions": tuple(type(p)(**{**p.__dict__, "values": {k: v[:, :, 28:53] for k, v in
                                                                                     p.values.items()},
                                                         "arrears_unit": None if p.arrears_unit is None else
                                                         {k: v[:, :, 28:53] for k, v in p.arrears_unit.items()}})
                                              for p in grid.positions)})
    book = ScenarioGridBook(grids={"IDX": narrow}, provenance={})
    s = snap(book, {"selected": "IDX", "step": 1.0}, prices=board({"IDX": 100.2}))
    fixed = [r["spot"] for r in s["selected"]["ladder"]["rows"] if not r["last"]]
    assert fixed == [narrow.spots[j] for j in (24, 20, 16, 12, 8, 4, 0)]          # 103% ... 97%


def test_ladder_at_now_has_no_pnl_and_no_marker(book):
    ladder = snap(book, {"selected": "IDX"})["selected"]["ladder"]
    assert all(r["pnl_vs_now"] is None for r in ladder["rows"]) and ladder["fixing_on_the_way"] is False


def test_pnl_vs_now_uses_the_selected_states_at_both_ends(book):
    grid = book.grids["IDX"]
    view = {"selected": "IDX", "set": "closes", "stop": "2026-09-17T15:00:00+08:00", "states": {"IDX": {"sb1": "ki"}}}
    ladder = snap(book, view)["selected"]["ladder"]
    pv_now = query(grid, 101.3, NOW, states={"sb1": "ki"}).pv
    for r in ladder["rows"]:
        assert same(r["pnl_vs_now"], r["pv"] - pv_now)


def test_compact_strip_is_centred_on_the_last_price(book):
    grid = book.grids["IDX"]
    compact = snap(book, {"selected": "IDX"})["selected"]["compact"]
    assert [c["move"] for c in compact] == [-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]
    for c, m in zip(compact, (-3, -2, -1, 0, 1, 2, 3)):
        spot = 101.3 if m == 0 else 101.3 * (1.0 + m / 100.0)
        assert c["spot"] == spot
        e = query(grid, spot, NOW)
        assert same(c["delta"], e.delta) and same(c["gamma"], e.gamma)
    edge = snap(book, {"selected": "IDX"}, prices=board({"IDX": 108.0}))["selected"]["compact"]
    assert edge[-1]["delta"] is None and edge[-1]["gamma"] is None and edge[3]["delta"] is not None


# --- AC4: price states ----------------------------------------------------------------------------------------------

def test_no_price_dashes_the_row_last_and_positions_but_keeps_fixed_rows(book):
    s = snap(book, {"selected": "SMILE", "set": "closes", "stop": "2026-09-16T15:00:00+08:00"},
             prices=board({"IDX": 101.3}))
    r = row(s, "SMILE")
    assert r["price"]["state"] == "no_price" and r["price"]["price"] is None and r["exposure"] is None
    assert r["change"] is None
    ladder = s["selected"]["ladder"]
    assert not any(x["last"] for x in ladder["rows"]) and len(ladder["rows"]) == 21
    assert all(x["pnl_vs_now"] is None for x in ladder["rows"])
    assert all(p["contribution"] is None for p in s["selected"]["positions"])
    assert all(c["delta"] is None for c in s["selected"]["compact"])


def test_out_of_range_price_shows_the_range_and_never_substitutes(book):
    s = snap(book, {"selected": "IDX"}, prices=board({"IDX": 120.0, "SMILE": 99.7}))
    r = row(s, "IDX")
    assert r["price"]["state"] == "out_of_range" and r["price"]["price"] == 120.0 and r["exposure"] is None
    assert r["spot_range"] == [100 * (0.90 + 0.0025 * 0), 100 * (0.90 + 0.0025 * 80)]
    assert not any(x["last"] for x in s["selected"]["ladder"]["rows"])


def test_stale_price_is_computed_and_flagged_then_recovers(book):
    prices = board({"IDX": 101.3, "SMILE": 99.7}, when=NOW - timedelta(seconds=20))
    s = snap(book, prices=prices)
    r = row(s, "IDX")
    assert r["price"]["state"] == "stale"
    assert_exposure(r["exposure"], query(book.grids["IDX"], 101.3, NOW))
    prices.update({"IDX": 101.4}, NOW)
    assert row(snap(book, prices=prices), "IDX")["price"]["state"] == "live"


def test_stale_price_still_gives_pnl_vs_now(book):
    prices = board(when=NOW - timedelta(seconds=20))
    ladder = snap(book, {"selected": "IDX", "set": "closes", "stop": "2026-09-16T15:00:00+08:00"},
                  prices=prices)["selected"]["ladder"]
    assert all(r["pnl_vs_now"] is not None for r in ladder["rows"])


# --- horizon in the view --------------------------------------------------------------------------------------------

def test_a_pinned_stop_the_clock_has_passed_resets_to_now(book):
    s = snap(book, {"set": "1d", "stop": "2026-09-15T10:30:00+08:00"}, now=at(0, 10, 40))
    assert s["view"]["stop"] == "now"


def test_an_unknown_stop_resets_and_a_previous_session_moves_to_closes(book):
    assert snap(book, {"stop": "2026-09-15T10:31:00+08:00"})["view"]["stop"] == "now"
    s = snap(book, {"set": "1d"}, now=at(1, 10))
    assert s["view"]["set"] == "closes" and s["view"]["stop"] == "now"          # NOW heads CLOSES too
    assert s["horizon"]["previous_session"] is True and "PREVIOUS SESSION" in s["horizon"]["one_day_reason"]
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, at(1, 10)))


def test_after_the_last_stop_today_now_stays_reachable(book):
    later = at(0, 15, 5)
    for view in ({}, {"stop": "now"}, {"set": "closes", "stop": "now"}):
        s = snap(book, view, prices=board(when=later), now=later)
        assert s["view"]["stop"] == "now" and s["view"]["set"] == "closes", view
    assert_exposure(row(s, "IDX")["exposure"], query(book.grids["IDX"], 101.3, later))


def test_now_unreadable_resets_now_to_the_first_stop_of_the_set(book):
    early = at(0, 9, 0)                                         # before either grid's first instant
    s = snap(book, {"stop": "now"}, prices=board(when=early), now=early)
    assert s["horizon"]["now_available"] is False
    assert s["view"]["stop"] != "now" and s["horizon"]["at"] == s["view"]["stop"]


def test_a_stop_written_with_another_offset_is_the_same_stop(book):
    s = snap(book, {"set": "closes", "stop": "2026-09-16T07:00:00+00:00"})
    assert s["view"]["stop"] == "2026-09-16T15:00:00+08:00" and s["view"]["set"] == "closes"


def test_toggles_reach_ladder_rows_and_positions_at_a_fixing_after(book):
    grid = book.grids["IDX"]
    states, arrears = {"sb1": "ki"}, {"ph1": 3}
    s = snap(book, {"selected": "IDX", "set": "closes", "stop": "2026-09-16T15:00:00+08:00", "side": "after",
                    "states": {"IDX": states}, "arrears": {"IDX": arrears}})
    fixed = [r for r in s["selected"]["ladder"]["rows"] if not r["last"]]
    nodes = [60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28, 26, 24, 22, 20]
    for r, j in zip(fixed, nodes):
        e = query(grid, float(grid.spots[j]), at(1, 15), side="after", states=states, arrears=arrears)
        for f in GREEKS:
            assert same(r[f], getattr(e, f)), (j, f)
    e = query(grid, 101.3, at(1, 15), side="after", states=states, arrears=arrears)
    assert_exposure(row(s, "IDX")["exposure"], e)
    for p in s["selected"]["positions"]:
        for f in GREEKS:
            assert same(p["contribution"][f], e.per_position[p["position_id"]][f]), (p["position_id"], f)
    now_pv = query(grid, 101.3, NOW, states=states, arrears=arrears).pv
    last = next(r for r in s["selected"]["ladder"]["rows"] if r["last"])
    assert last["pnl_vs_now"] == e.pv - now_pv


def test_now_unavailable_dashes_every_row(book):
    s = snap(book, now=at(3, 16))
    assert s["horizon"]["now_available"] is False
    assert all(u["exposure"] is None for u in s["underlyings"])


def test_horizon_block_lists_the_stops_with_fixing_marks(book):
    h = snap(book)["horizon"]
    assert [x["id"] for x in h["closes"]] == ["2026-09-16T15:00:00+08:00", "2026-09-17T15:00:00+08:00",
                                              "2026-09-18T15:00:00+08:00"]
    assert [x["fixing"] for x in h["closes"]] == [True, False, True]
    assert h["at"] is None
    h = snap(book, {"set": "closes", "stop": "2026-09-16T15:00:00+08:00"})["horizon"]
    assert h["at"] == "2026-09-16T15:00:00+08:00" and h["fixing"] is True


# --- normalising views ----------------------------------------------------------------------------------------------

def test_strict_normalising_refuses_what_the_book_does_not_hold(book):
    for view in ({"selected": "NOPE"}, {"states": {"IDX": {"nope": "ki"}}}, {"states": {"IDX": {"sb1": "gone"}}},
                 {"arrears": {"IDX": {"sb1": 2}}}, {"arrears": {"IDX": {"ph1": -1}}}, {"step": 0.3},
                 {"layout": "grid"}, {"side": "middle"}, {"set": "week"}, "not a dict", {"selected": []},
                 {"open": [{}]}, {"open": [["IDX"]]}):
        with pytest.raises(ValidationError):
            normalise_view(book, view, NOW, strict=True)


def test_lenient_normalising_drops_what_a_new_book_no_longer_holds(book):
    view = {"selected": "GONE", "open": ["GONE", "SMILE"], "states": {"GONE": {"x": "ki"}, "IDX": {"zz": "ki"}},
            "arrears": {"IDX": {"zz": 1}}, "stop": "2030-01-01T00:00:00+08:00"}
    v = normalise_view(book, view, NOW, strict=False)
    assert v["selected"] == "IDX" and v["open"] == ["SMILE"] and v["states"] == {} and v["arrears"] == {}
    assert v["stop"] == "now"


def test_defaults_are_dropped_from_states_and_arrears(book):
    v = normalise_view(book, {"states": {"IDX": {"sb1": "alive", "kin": "ki"}}, "arrears": {"IDX": {"ph1": 1}}},
                       NOW, strict=True)
    assert v["states"] == {} and v["arrears"] == {}


# --- AC7 and transport ----------------------------------------------------------------------------------------------

def test_hostile_names_stay_data_and_never_reach_json_as_markup():
    name = "<b>X</b>&"
    grid = idx_grid(name=name)
    book = ScenarioGridBook(grids={name: grid}, provenance={})
    s = snap(book, {"selected": name}, prices=board({name: 101.3}))
    assert s["underlyings"][0]["name"] == name
    text = encode_message(s)
    assert "<" not in text and ">" not in text and "&" not in text
    assert json.loads(text)["underlyings"][0]["name"] == name


def test_json_keeps_every_number_bit_for_bit(book):
    s = snap(book, {"selected": "IDX", "set": "closes", "stop": "2026-09-16T15:00:00+08:00"})
    back = json.loads(encode_message(s))
    expected = query(book.grids["IDX"], 101.3, at(1, 15))
    for f in FIELDS:
        value = back["underlyings"][0]["exposure"][f]
        assert (value is None and math.isnan(getattr(expected, f))) or value == getattr(expected, f)
