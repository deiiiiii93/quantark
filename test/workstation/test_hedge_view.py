"""HEDGE numbers (AC4): every figure checked against hand-computed literals on the linear synthetic grid.

The linear grid's per-unit delta is d(S) = 0.5 + 0.01 (S - 100) at every instant and the book holds -40,000 units,
so the book delta at S is -40000 d(S). Expected lots below are written as plain arithmetic on literals from that
formula and the sizing rules (spec D5, A4, A5, A12); none of them calls the screen's code.
"""
import math

import pytest

from workstation.synthetic import LIN_QTY, at, lin_delta, linear_grid

from quantark.hedging import AutocallableDeltaHedgeStrategy, DeltaNeutralStrategy, ProportionalFuturesDeltaHedgeStrategy
from quantark.util.exceptions import ValidationError
from quantark.workstation.screens.hedge import HedgeContract
from quantark.workstation.screens.hedge.view import hedge_row, ladder, markers, options_pnl

NOW = at(0, 10, 15)                       # between the 10:00 and 10:30 columns
M = 200.0


def approx(x):
    return pytest.approx(x, rel=1e-9, abs=1e-9)


def prop(threshold=1.0, **kw):
    return HedgeContract("LIN", "LINF", M, ProportionalFuturesDeltaHedgeStrategy(delta_threshold=threshold, **kw))


def legacy(threshold=1.0):
    return HedgeContract("LIN", "LINF", M, AutocallableDeltaHedgeStrategy(delta_threshold=threshold))


# --- the contract -------------------------------------------------------------------------------------------------

class Narrow(ProportionalFuturesDeltaHedgeStrategy):
    """A subclass whose constructor does not take its own get_parameters() keys."""

    def __init__(self, delta_threshold=1.0):
        super().__init__(delta_threshold=delta_threshold)


def test_a_strategy_that_cannot_be_rebuilt_is_refused():
    with pytest.raises(ValidationError, match="get_parameters"):
        HedgeContract("LIN", "LINF", M, Narrow())


def test_contract_refuses_what_it_cannot_size():
    with pytest.raises(ValidationError):
        HedgeContract("LIN", "LINF", 0.0, ProportionalFuturesDeltaHedgeStrategy())
    with pytest.raises(ValidationError):
        HedgeContract("LIN", "", M, ProportionalFuturesDeltaHedgeStrategy())
    with pytest.raises(ValidationError):                       # not a futures delta strategy
        HedgeContract("LIN", "LINF", M, DeltaNeutralStrategy(name="dn", delta_threshold=1.0))
    with pytest.raises(ValidationError):                       # a fractional ticket is not a ticket
        HedgeContract("LIN", "LINF", M, ProportionalFuturesDeltaHedgeStrategy(round_contracts=False))


# --- one row: book lots, target, net, ticket (proportional sizing) --------------------------------------------------

def test_row_at_100_proportional_buys_three():
    row = hedge_row(linear_grid(), prop(), spot=100.0, future=99.5, held=98.0, now=NOW)
    delta = -40000 * 0.5                                     # -20,000 per index point
    assert row["book_delta"] == approx(delta)
    assert row["book_gamma"] == approx(-40000 * 0.01)
    assert row["basis"] == approx(99.5 - 100.0)
    assert row["book_lots"] == approx(-20000 * 100.0 / (200 * 99.5))          # -100.5025...
    assert row["target"] == 101                                               # round(100.5025)
    assert row["held"] == 98
    assert row["net_lots"] == approx(-20000 * 100.0 / (200 * 99.5) + 98)       # -2.5025...
    assert row["ticket"] == 3 and row["ticket_reason"] == "out of band"
    # gamma lots per 1%: book lots at the 101 node (futures 99.5 x 1.01) minus at LAST, per 1%
    up = -40000 * 0.51 * 101.0 / (200 * 99.5 * 1.01)
    assert row["gamma_lots_1pct"] == approx((up - (-20000 * 100.0 / (200 * 99.5))) * 0.01 / 0.01)


def test_row_near_the_knock_out_level_sells_when_over_hedged():
    # spot on the 103 node (the event level); futures 102.5; held 110 > target 107 -> SELL 3
    row = hedge_row(linear_grid(), prop(), spot=103.0, future=102.5, held=110.0, now=NOW)
    assert row["book_delta"] == approx(-40000 * 0.53)
    assert row["book_lots"] == approx(-21200 * 103.0 / (200 * 102.5))          # -106.517...
    assert row["target"] == 107
    assert row["net_lots"] == approx(-21200 * 103.0 / (200 * 102.5) + 110)
    assert row["ticket"] == -3


def test_inside_the_band_there_is_no_ticket():
    row = hedge_row(linear_grid(), prop(threshold=3.0), spot=100.0, future=99.5, held=98.0, now=NOW)
    assert row["target"] == 101 and row["ticket"] is None and row["ticket_reason"] == "in band"


def test_hedge_ratio_and_target_delta_move_the_target_not_the_book_lots():
    row = hedge_row(linear_grid(), prop(hedge_ratio=0.5), spot=100.0, future=99.5, held=40.0, now=NOW)
    assert row["book_lots"] == approx(-20000 * 100.0 / (200 * 99.5))
    assert row["target"] == round(0.5 * 20000 * 100.0 / (200 * 99.5))         # 50
    assert row["ticket"] == 10


# --- legacy sizing: lots = -delta / m, no futures price needed ------------------------------------------------------

def test_row_legacy_sizing_ignores_the_basis():
    row = hedge_row(linear_grid(), legacy(), spot=100.0, future=99.5, held=98.0, now=NOW)
    assert row["book_lots"] == approx(-20000 / 200)                           # -100
    assert row["target"] == 100 and row["ticket"] == 2


# --- prices and range ---------------------------------------------------------------------------------------------

def test_no_fresh_futures_price_means_no_ticket_and_no_lots():
    row = hedge_row(linear_grid(), prop(), spot=100.0, future=None, held=98.0, now=NOW)
    assert row["book_delta"] == approx(-20000)              # the grid still answers
    assert row["book_lots"] is None and row["target"] is None and row["ticket"] is None
    assert row["ticket_reason"] == "no fresh futures price"


@pytest.mark.parametrize("spot,now", [(120.0, NOW), (89.0, NOW), (100.0, at(5, 10))])
def test_outside_the_grid_there_is_no_ticket(spot, now):
    row = hedge_row(linear_grid(), prop(), spot=spot, future=99.5, held=98.0, now=now)
    assert row["in_range"] is False and row["book_delta"] is None and row["ticket"] is None
    assert row["ticket_reason"].startswith("outside the grid")


# --- ladder -------------------------------------------------------------------------------------------------------

def test_ladder_rows_sit_on_grid_nodes_with_futures_scaled_by_the_node():
    rows = ladder(linear_grid(), prop(), spot=100.0, future=99.5, held=98.0, now=NOW,
                  moves=(0.02, 0.01, -0.01, -0.02, -0.04))
    assert [r["label"] for r in rows] == ["+2%", "+1%", "LAST", "-1%", "-2%", "-4%"]
    by = {r["label"]: r for r in rows}
    for label, node in (("+2%", 102.0), ("+1%", 101.0), ("-1%", 99.0), ("-2%", 98.0), ("-4%", 96.0)):
        r = by[label]
        f = 99.5 * node / 100.0
        lots = -40000 * lin_delta(node) * node / (200 * f)
        assert r["node"] == approx(node) and r["move"] == approx(node / 100.0 - 1.0)
        assert r["book_lots"] == approx(lots)
        assert r["trade"] == round(-lots) - 98
    assert by["-4%"]["trade"] == round(18400 * 96.0 / (200 * 99.5 * 0.96)) - 98      # 92 - 98 = -6
    assert by["LAST"]["node"] == approx(100.0) and by["LAST"]["trade"] == 3


def test_ladder_row_past_the_grid_is_null_and_marked():
    rows = ladder(linear_grid(), prop(), spot=92.0, future=91.6, held=90.0, now=NOW,
                  moves=(0.02, -0.04))
    low = [r for r in rows if r["label"] == "-4%"][0]           # 92 x 0.96 = 88.3 < 90, the grid's floor
    assert low["node"] is None and low["book_lots"] is None and low["trade"] is None and low["outside"] is True


def test_markers_are_continuous_levels_and_the_next_event_columns_levels():
    got = markers(linear_grid(), NOW, 100.0)
    assert {(m["level"], m["kind"]) for m in got} == {(85.0, "continuous"), (103.0, "event"), (80.0, "event")}
    assert [m["at"] for m in got if m["kind"] == "event"] == [at(0, 15)] * 2
    assert {m["level"]: m["distance"] for m in got} == approx_map({85.0: -0.15, 103.0: 0.03, 80.0: -0.20})
    assert markers(linear_grid(), at(1, 10)) == [{"level": 85.0, "kind": "continuous", "at": None,
                                                  "distance": None}]                  # the event column is past


def approx_map(d):
    return {k: pytest.approx(v, abs=1e-12) for k, v in d.items()}


def test_a_barrier_far_from_every_ladder_row_is_on_no_row():
    # spot 100: rows at 102, 101, 100, 99, 98, 96. KI 85 and 80 are 11+ points below the -4% row (half-step 1):
    # pinning them there would read as "a barrier near -4%". 103 is 1 above the +2% row (half-step 0.5): not on it.
    rows = ladder(linear_grid(), prop(), spot=100.0, future=99.5, held=98.0, now=NOW)
    assert all(r["markers"] == [] for r in rows)


def test_ladder_rows_carry_the_markers_nearest_their_node():
    rows = ladder(linear_grid(), prop(), spot=101.0, future=100.5, held=98.0, now=NOW,
                  moves=(0.02, 0.01, -0.01))
    by = {r["label"]: r for r in rows}
    assert [(m["level"], m["kind"], m["at"]) for m in by["+2%"]["markers"]] == [(103.0, "event", at(0, 15))]
    assert all(r["markers"] == [] for r in rows if r["label"] != "+2%")        # 101 x 1.02 = 103.02 -> the 103 node


# --- options P&L --------------------------------------------------------------------------------------------------

def test_options_pnl_is_the_grid_pnl_only_for_the_ledgers_session():
    grid = linear_grid()
    got = options_pnl(grid, opened_at=grid.built_at, spot=103.0, now=NOW)
    pv = lambda s: 5.0 + 0.5 * (s - 100.0) + 0.005 * (s - 100.0) ** 2
    assert got["value"] == approx(LIN_QTY * (pv(103.0) - pv(100.0)))         # -40000 x 1.545 = -61,800
    assert got["cash_events_between"] is False
    other = options_pnl(grid, opened_at=at(-1, 15), spot=103.0, now=NOW)
    assert other["value"] is None and "built" in other["reason"]
    assert math.isclose(LIN_QTY * (pv(103.0) - pv(100.0)), -61800.0)
