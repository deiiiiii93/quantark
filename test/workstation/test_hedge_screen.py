"""HEDGE screen (T5: AC4 strategy parity, AC5, AC6, AC10, R5): snapshot, BOOK, alerts, a shared watcher, a socket
round trip with SGRID and HEDGE on one artifact."""
import http.client
import json
import os
import threading
import time
from datetime import timedelta

import pytest

from workstation.synthetic import LIN_QTY, at, idx_grid, linear_grid, make_book

from quantark.execution.scenario_grid.artifact import save_scenario_grid
from quantark.hedging import AutocallableDeltaHedgeStrategy, ProportionalFuturesDeltaHedgeStrategy
from quantark.util.exceptions import ValidationError
from quantark.workstation import ManualFeed, PriceBoard, ScreenContext, serve
from quantark.workstation.screens.hedge import HedgeContract, HedgeLedger
from quantark.workstation.screens.hedge.screen import HedgeScreen
from quantark.workstation.screens.scenario_grid.screen import ScenarioGridScreen
from quantark.workstation.screens.scenario_grid.source import ArtifactWatcher

NOW = at(0, 10, 15)
BUILT = at(0, 9, 30)


class Static:
    def __init__(self, book):
        self.book = book

    def current(self):
        return self.book, 1


def contract(threshold=1.0):
    return HedgeContract("LIN", "LINF", 200.0, ProportionalFuturesDeltaHedgeStrategy(delta_threshold=threshold))


def ledger(tmp_path, opened_at=BUILT, held=98.0, entry=99.0):
    return HedgeLedger(tmp_path / "hedge.json", opened_at=opened_at, multipliers={"LINF": 200.0},
                       opening={"LINF": (held, entry)})


def board(prices, when=NOW):
    b = PriceBoard()
    b.update(prices, when)
    return b


def screen(tmp_path, book=None, **kw):
    s = HedgeScreen(Static(make_book(LIN=linear_grid())), [contract()], book or ledger(tmp_path), **kw)
    s.start(ScreenContext(clock=lambda: NOW, notify=lambda: None))
    return s


def keys(alerts):
    return sorted(a.key for a in alerts)


# --- snapshot ------------------------------------------------------------------------------------------------------

def test_snapshot_row_detail_and_strategy(tmp_path):
    s = screen(tmp_path)
    data = s.snapshot(board({"LIN": 100.0, "LINF": 99.5}), s.validate_view(s.default_view()), NOW)
    (row,) = data["rows"]
    assert data["selected"] == "LIN" and row["held"] == 98 and row["target"] == 101 and row["ticket"] == 3
    # AC4: the target is the configured strategy's own target on the same inputs
    own = contract().strategy.target_contracts(product_delta=LIN_QTY * 0.5, product_quantity=1.0,
                                               futures_multiplier=200.0, spot=100.0, futures_price=99.5)
    assert row["target"] == own == 101
    assert [r["label"] for r in data["ladder"]] == ["+2%", "+1%", "LAST", "-1%", "-2%", "-4%"]
    assert data["log"] == []
    # options P&L: no spot move since the build point; futures: 98 lots x (99.5 - 99.0) x 200 = 9,800
    assert data["pnl"] == {"options": pytest.approx(0.0, abs=1e-6), "futures": pytest.approx(9800.0),
                           "net": pytest.approx(9800.0), "cash_events_between": False, "reason": None}
    assert data["strategy"] == {"name": "ProportionalFuturesDeltaHedge",
                                "parameters": {"delta_threshold": 1.0, "hedge_ratio": 1.0, "target_delta": 0.0,
                                               "round_contracts": True}}
    assert data["ledger"]["opened_at"] == BUILT.isoformat() and data["ledger"]["error"] is None


def test_snapshot_lists_the_grid_markers_with_their_distance_and_instant(tmp_path):
    s = screen(tmp_path)
    data = s.snapshot(board({"LIN": 100.0, "LINF": 99.5}), {"underlying": "LIN"}, NOW)
    got = {(m["level"], m["kind"]): m for m in data["markers"]}
    assert set(got) == {(85.0, "continuous"), (103.0, "event"), (80.0, "event")}
    assert got[(103.0, "event")]["at"] == at(0, 15)
    assert got[(85.0, "continuous")]["distance"] == pytest.approx(-0.15)


@pytest.mark.parametrize("state, expected", [
    ("alive", {(85.0, "continuous"), (103.0, "event"), (80.0, "event")}),
    ("ki", {(103.0, "event")}),                 # a knocked-in note's KI levels are no longer events
])
def test_markers_drop_the_ki_levels_of_a_knocked_in_position(state, expected):
    import dataclasses

    from quantark.workstation.screens.hedge.view import markers

    grid = linear_grid()
    (pos,) = grid.positions
    pos = dataclasses.replace(pos, states=("alive", "ki"), default_state=state,
                              values={"alive": pos.values["alive"], "ki": pos.values["alive"]}, ki_levels=(85.0, 80.0))
    got = {(m["level"], m["kind"]) for m in markers(dataclasses.replace(grid, positions=(pos,)), NOW, 100.0)}
    assert got == expected


def test_legacy_sizing_target_equals_the_strategys_own(tmp_path):
    legacy = HedgeContract("LIN", "LINF", 200.0, AutocallableDeltaHedgeStrategy(delta_threshold=1.0))
    s = HedgeScreen(Static(make_book(LIN=linear_grid())), [legacy], ledger(tmp_path))
    row = s.snapshot(board({"LIN": 100.0, "LINF": 99.5}), {"underlying": "LIN"}, NOW)["rows"][0]
    own = legacy.strategy.target_contracts(product_delta=LIN_QTY * 0.5, product_quantity=1.0,
                                           futures_multiplier=200.0)
    assert row["target"] == own == 100 and row["ticket"] == 2


def test_a_retry_of_a_booked_id_returns_the_fill_even_when_the_price_went_stale(tmp_path):
    s = screen(tmp_path)
    payload = {"id": "b1", "underlying": "LIN", "lots": 3, "expected_held": 98}
    first = s.act("book", payload, board({"LIN": 100.0, "LINF": 99.5}), NOW)
    later = NOW + timedelta(minutes=1)
    stale = board({"LIN": 100.0, "LINF": 99.5}, NOW)                           # 60 s old at `later`
    assert s.act("book", payload, stale, later) == first and s.ledger.quantity("LINF") == 101


def test_views_name_a_hedged_underlying(tmp_path):
    s = screen(tmp_path)
    assert s.validate_view({}) == {"underlying": "LIN"}
    assert s.validate_view(None) == {"underlying": "LIN"}           # the page's first switch to HEDGE posts null
    assert s.validate_view({"underlying": "LIN"}) == {"underlying": "LIN"}
    for bad in ({"underlying": "NOPE"}, {"underlying": 3}, {"other": 1}, [1]):
        with pytest.raises(ValidationError):
            s.validate_view(bad)


def test_the_screen_refuses_a_contract_it_cannot_serve(tmp_path):
    src = Static(make_book(LIN=linear_grid()))
    with pytest.raises(ValidationError):                              # no grid for the underlying
        HedgeScreen(src, [HedgeContract("NOPE", "LINF", 200.0, ProportionalFuturesDeltaHedgeStrategy())],
                    ledger(tmp_path))
    with pytest.raises(ValidationError):                              # one underlying twice
        HedgeScreen(src, [contract(), contract()], ledger(tmp_path))
    with pytest.raises(ValidationError):                              # nothing to hedge
        HedgeScreen(src, [], ledger(tmp_path))
    other = HedgeLedger(tmp_path / "other.json", opened_at=BUILT, multipliers={"LINF": 300.0}, opening={})
    with pytest.raises(ValidationError):                              # the ledger sizes the contract differently
        HedgeScreen(src, [contract()], other)


# --- BOOK ----------------------------------------------------------------------------------------------------------

def test_book_fills_at_the_futures_price_and_clears_the_ticket(tmp_path):
    s = screen(tmp_path)
    prices = board({"LIN": 100.0, "LINF": 99.5})
    fill = s.act("book", {"id": "b1", "underlying": "LIN", "lots": 3, "expected_held": 98}, prices, NOW)
    assert fill["lots"] == 3 and fill["price"] == 99.5 and fill["held_after"] == 101
    assert fill["underlying"] == "LIN" and fill["ticket"] == 3
    data = s.snapshot(prices, {"underlying": "LIN"}, NOW)
    assert data["rows"][0]["held"] == 101 and data["rows"][0]["ticket"] is None
    assert [f["id"] for f in data["log"]] == ["b1"]


def test_book_honours_override_lots(tmp_path):
    s = screen(tmp_path)
    s.act("book", {"id": "b1", "underlying": "LIN", "lots": -2, "expected_held": 98},
          board({"LIN": 100.0, "LINF": 99.5}), NOW)
    assert s.ledger.quantity("LINF") == 96


def test_book_is_refused_without_a_fresh_futures_price(tmp_path):
    s = screen(tmp_path)
    stale = board({"LIN": 100.0, "LINF": 99.5}, NOW - timedelta(seconds=60))
    for prices in (stale, board({"LIN": 100.0})):
        with pytest.raises(ValidationError, match="futures price"):
            s.act("book", {"id": "b1", "underlying": "LIN", "lots": 3, "expected_held": 98}, prices, NOW)
    assert s.ledger.quantity("LINF") == 98 and s.ledger.fills() == []


@pytest.mark.parametrize("payload", [
    {"id": "b", "underlying": "NOPE", "lots": 1, "expected_held": 98},
    {"id": "b", "underlying": "LIN", "expected_held": 98},
    {"id": "b", "underlying": "LIN", "lots": 0, "expected_held": 98},
    {"id": "b", "underlying": "LIN", "lots": 1},
    {"id": "b", "underlying": "LIN", "lots": 1, "expected_held": "98"},
    {"underlying": "LIN", "lots": 1, "expected_held": 98},
])
def test_book_checks_its_payload(tmp_path, payload):
    s = screen(tmp_path)
    with pytest.raises(ValidationError):
        s.act("book", payload, board({"LIN": 100.0, "LINF": 99.5}), NOW)
    assert s.ledger.fills() == []


def test_an_unknown_action_is_refused(tmp_path):
    with pytest.raises(ValidationError):
        screen(tmp_path).act("sell-everything", {}, board({"LIN": 100.0, "LINF": 99.5}), NOW)


# --- alerts --------------------------------------------------------------------------------------------------------

def test_missing_or_stale_futures_price_alerts_and_shows_no_ticket(tmp_path):
    s = screen(tmp_path)
    missing = board({"LIN": 100.0})
    stale = board({"LIN": 100.0, "LINF": 99.5}, NOW - timedelta(seconds=60))
    stale.update({"LIN": 100.0}, NOW)                                 # the index fresh, the future not
    for prices in (missing, stale):
        assert "hedge-price:LINF" in keys(s.alerts(prices, NOW))
        row = s.snapshot(prices, {"underlying": "LIN"}, NOW)["rows"][0]
        assert row["ticket"] is None and row["ticket_reason"] == "no fresh futures price"


def test_a_missing_index_price_alerts_on_hedge_itself(tmp_path):
    s = screen(tmp_path)
    prices = board({"LINF": 99.5})
    assert "hedge-price:LIN" in keys(s.alerts(prices, NOW))
    row = s.snapshot(prices, {"underlying": "LIN"}, NOW)["rows"][0]
    assert row["ticket"] is None and row["ticket_reason"] == "no fresh index price"


@pytest.mark.parametrize("spot,now", [(120.0, NOW), (100.0, at(5, 10))])
def test_spot_or_clock_outside_the_grid_alerts_and_shows_no_ticket(tmp_path, spot, now):
    s = screen(tmp_path)
    prices = board({"LIN": spot, "LINF": spot - 0.5}, now)
    assert "hedge-range:LIN" in keys(s.alerts(prices, now))
    assert s.snapshot(prices, {"underlying": "LIN"}, now)["rows"][0]["ticket"] is None


def test_a_ticket_sized_on_a_partial_book_says_so(tmp_path):
    # served without SGRID, HEDGE must not size a ticket on a grid that leaves positions out without saying so
    idx = HedgeContract("IDX", "IDXF", 200.0, ProportionalFuturesDeltaHedgeStrategy(delta_threshold=1.0))
    book = HedgeLedger(tmp_path / "h.json", opened_at=BUILT, multipliers={"IDXF": 200.0}, opening={"IDXF": (0.0, 99.0)})
    partial = HedgeScreen(Static(make_book(IDX=idx_grid())), [idx], book)
    partial.start(ScreenContext(clock=lambda: NOW, notify=lambda: None))
    alerts = {a.key: a for a in partial.alerts(board({"IDX": 100.0, "IDXF": 99.5}), NOW)}
    assert alerts["hedge-book:IDX"].severity == "warn"
    assert "1 failed the gate" in alerts["hedge-book:IDX"].text and "1 uncovered" in alerts["hedge-book:IDX"].text
    assert "hedge-book:LIN" not in keys(screen(tmp_path).alerts(board({"LIN": 100.0, "LINF": 99.5}), NOW))


def test_a_ticket_that_includes_a_provisional_note_says_so(tmp_path):
    from dataclasses import replace

    lin = linear_grid()
    first = lin.positions[0]
    marked = replace(lin, positions=(replace(first, provisional_terms=True),) + lin.positions[1:])
    s = HedgeScreen(Static(make_book(LIN=marked)), [contract()], ledger(tmp_path))
    s.start(ScreenContext(clock=lambda: NOW, notify=lambda: None))
    alerts = {a.key: a for a in s.alerts(board({"LIN": 100.0, "LINF": 99.5}), NOW)}
    assert alerts["hedge-provisional:LIN"].severity == "warn"
    assert first.position_id in alerts["hedge-provisional:LIN"].text
    assert "hedge-book:LIN" not in alerts                     # in the total, not left out of it
    assert "hedge-provisional:LIN" not in keys(screen(tmp_path).alerts(board({"LIN": 100.0, "LINF": 99.5}), NOW))


def test_a_ticket_left_outstanding_past_the_limit_alerts_until_booked(tmp_path):
    s = screen(tmp_path, ticket_alert_minutes=5.0)
    prices = board({"LIN": 100.0, "LINF": 99.5})
    assert "hedge-ticket:LIN" not in keys(s.alerts(prices, NOW))
    later = NOW + timedelta(minutes=6)
    prices.update({"LIN": 100.0, "LINF": 99.5}, later)
    assert "hedge-ticket:LIN" in keys(s.alerts(prices, later))
    s.act("book", {"id": "b1", "underlying": "LIN", "lots": 3, "expected_held": 98}, prices, later)
    assert "hedge-ticket:LIN" not in keys(s.alerts(prices, later))


def test_options_pnl_is_withheld_for_a_grid_from_another_session(tmp_path):
    s = screen(tmp_path, book=ledger(tmp_path, opened_at=at(-1, 15)))
    prices = board({"LIN": 103.0, "LINF": 102.5})
    pnl = s.snapshot(prices, {"underlying": "LIN"}, NOW)["pnl"]
    assert pnl["options"] is None and pnl["net"] is None and pnl["futures"] == pytest.approx(98 * 3.5 * 200)
    assert "hedge-pnl:LIN" in keys(s.alerts(prices, NOW))


# --- basis ---------------------------------------------------------------------------------------------------------

def test_the_row_shows_the_basis_move_since_the_build_point_and_its_pnl_on_held_lots(tmp_path):
    # reference = opening futures price 99.0 - grid spot0 100.0 = -1.0 at the build point; now 99.2 - 100.0 = -0.8
    row = screen(tmp_path).snapshot(board({"LIN": 100.0, "LINF": 99.2}), {"underlying": "LIN"}, NOW)["rows"][0]
    assert row["basis_ref"] == pytest.approx(-1.0)
    assert row["basis_change"] == pytest.approx(0.2)
    assert row["basis_pnl"] == pytest.approx(98 * 200 * 0.2)          # held x multiplier x change: +3,920
    assert row["basis_change_bp"] == pytest.approx(20.0)              # 0.2 pts of a 100 index


def test_a_basis_pnl_past_the_cash_limit_alerts(tmp_path):
    prices = board({"LIN": 100.0, "LINF": 98.5})                        # basis -1.5: -0.5 since the build point
    loss = 98 * 200 * -0.5                                              # -9,800 on the 98 lots held
    alerts = {a.key: a for a in screen(tmp_path, basis_alert_cash=9000.0).alerts(prices, NOW)}
    assert alerts["hedge-basis:LIN"].severity == "warn"
    text = alerts["hedge-basis:LIN"].text
    assert "\u22121.5" in text and "\u22121.0" in text and "\u22129,800" in text and "+98 LINF" in text
    assert "\u221250 bp" in text
    assert "hedge-basis:LIN" not in keys(screen(tmp_path, basis_alert_cash=-loss + 1).alerts(prices, NOW))
    assert "hedge-basis:LIN" not in keys(screen(tmp_path).alerts(prices, NOW))      # off unless a limit is given


def basis_alerted(tmp_path, prices=None, **limits):
    prices = prices or board({"LIN": 100.0, "LINF": 98.5})             # -0.5 pts = -50 bp, -9,800 on 98 lots
    return "hedge-basis:LIN" in keys(screen(tmp_path, **limits).alerts(prices, NOW))


def test_a_basis_move_past_the_bp_limit_alerts_on_its_own(tmp_path):
    assert basis_alerted(tmp_path, basis_alert_bp=40.0)
    assert not basis_alerted(tmp_path, basis_alert_bp=60.0)


def test_with_both_limits_the_move_must_be_unusual_and_material(tmp_path):
    assert basis_alerted(tmp_path, basis_alert_bp=40.0, basis_alert_cash=9000.0)
    assert not basis_alerted(tmp_path, basis_alert_bp=40.0, basis_alert_cash=10000.0)    # unusual, not material
    assert not basis_alerted(tmp_path, basis_alert_bp=60.0, basis_alert_cash=9000.0)     # material, not unusual


def test_a_bp_limit_still_works_when_the_basis_pnl_is_unknown(tmp_path):
    s = screen(tmp_path, basis_alert_bp=40.0)
    s.ledger.book("raw", "LINF", 2, 99.5, NOW, expected_held=98.0)            # no spot: no basis P&L
    assert "hedge-basis:LIN" in keys(s.alerts(board({"LIN": 100.0, "LINF": 98.5}), NOW))
    (tmp_path / "b").mkdir()
    both = screen(tmp_path / "b", basis_alert_bp=40.0, basis_alert_cash=1.0)
    both.ledger.book("raw", "LINF", 2, 99.5, NOW, expected_held=98.0)
    assert "hedge-basis:LIN" not in keys(both.alerts(board({"LIN": 100.0, "LINF": 98.5}), NOW))


def test_a_lot_booked_later_is_charged_from_the_basis_it_was_entered_at(tmp_path):
    s = screen(tmp_path)
    s.act("book", {"id": "b1", "underlying": "LIN", "lots": 3, "expected_held": 98},
          board({"LIN": 100.0, "LINF": 99.5}), NOW)                     # 3 lots entered at basis -0.5
    row = s.snapshot(board({"LIN": 100.0, "LINF": 99.2}), {"underlying": "LIN"}, NOW)["rows"][0]
    assert row["held"] == 101 and row["basis_change"] == pytest.approx(0.2)
    # 98 opening lots gain 0.2 (from -1.0 to -0.8); the 3 later lots lose 0.3 (from -0.5 to -0.8)
    assert row["basis_pnl"] == pytest.approx(200 * (98 * 0.2 + 3 * -0.3))     # +3,740, not 101 x 0.2 x 200
    # with the index back where it was at each entry, the whole futures P&L is basis
    assert row["basis_pnl"] == pytest.approx(s.ledger.pnl("LINF", 99.2))


def test_no_basis_pnl_for_a_fill_booked_without_an_index_price(tmp_path):
    s = screen(tmp_path)
    s.ledger.book("raw", "LINF", 2, 99.5, NOW, expected_held=98.0)            # no spot recorded with the fill
    row = s.snapshot(board({"LIN": 100.0, "LINF": 99.2}), {"underlying": "LIN"}, NOW)["rows"][0]
    assert row["basis_change"] == pytest.approx(0.2) and row["basis_pnl"] is None


def test_a_basis_move_that_rounds_to_zero_prints_unsigned(tmp_path):
    from quantark.workstation.screens.hedge.screen import _signed

    assert _signed(-0.04, 1) == "0.0" and _signed(0.04, 1) == "0.0"
    assert _signed(-1234.5, 1) == "\u22121,234.5" and _signed(9800.0, 0) == "+9,800"


def test_no_basis_reference_without_a_grid_from_the_ledgers_session(tmp_path):
    s = screen(tmp_path, book=ledger(tmp_path, opened_at=at(-1, 15)), basis_alert_cash=1.0)
    prices = board({"LIN": 100.0, "LINF": 90.0})
    row = s.snapshot(prices, {"underlying": "LIN"}, NOW)["rows"][0]
    assert row["basis"] == pytest.approx(-10.0)
    assert row["basis_ref"] is None and row["basis_change"] is None and row["basis_pnl"] is None
    assert "hedge-basis:LIN" not in keys(s.alerts(prices, NOW))


@pytest.mark.parametrize("name", ["basis_alert_cash", "basis_alert_bp"])
@pytest.mark.parametrize("limit", [0.0, -5.0, float("nan"), float("inf"), "big", True])
def test_the_basis_limits_must_be_positive_numbers(tmp_path, name, limit):
    with pytest.raises(ValidationError, match=name):
        screen(tmp_path, **{name: limit})


def test_a_ledger_that_cannot_be_saved_alerts(tmp_path):
    s = screen(tmp_path)
    s.ledger.write_error = "hedge ledger not saved: disk full"
    assert "hedge-ledger" in keys(s.alerts(board({"LIN": 100.0, "LINF": 99.5}), NOW))


# --- a shared watcher (R5) -----------------------------------------------------------------------------------------

def test_one_watcher_serves_two_screens_and_tells_both(tmp_path):
    path = save_scenario_grid(make_book(LIN=linear_grid()), tmp_path / "book.npz")
    watcher = ArtifactWatcher(path, interval=3600)
    told = []
    watcher.start(lambda: told.append("a"))
    watcher.start(lambda: told.append("b"))
    try:
        save_scenario_grid(make_book(LIN=linear_grid()), path)
        stamp = time.time() + 5
        os.utime(path, (stamp, stamp))
        watcher.poll_once()                                           # first sighting: wait until it settles
        assert watcher.poll_once() is True and sorted(told) == ["a", "b"]
        assert watcher.current()[1] == 2
    finally:
        watcher.stop()


# --- over a socket ------------------------------------------------------------------------------------------------

class Stream:
    def __init__(self, handle, tab):
        self.conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=10)
        self.conn.request("GET", f"/stream?tab={tab}", headers={"Host": f"127.0.0.1:{handle.port}"})
        self.response = self.conn.getresponse()

    def next(self, predicate, timeout=10.0):
        deadline, data = time.monotonic() + timeout, []
        while time.monotonic() < deadline:
            line = self.response.fp.readline().decode()
            if not line:
                break
            line = line.rstrip("\n")
            if line.startswith("data: "):
                data.append(line[6:])
            elif line == "" and data:
                message, data = json.loads("\n".join(data)), []
                if predicate(message):
                    return message
        raise AssertionError("no matching message")

    def close(self):
        self.conn.close()


def _post(handle, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=5)
    conn.request("POST", path, body=json.dumps(body), headers={
        "Host": f"127.0.0.1:{handle.port}", "X-Workstation-Token": handle.token, "Content-Type": "application/json"})
    response = conn.getresponse()
    payload = json.loads(response.read() or b"null")
    conn.close()
    return response.status, payload


def _rows(message):
    return message["data"]["rows"] if message.get("screen") == "hedge" and message.get("data") else None


def test_sgrid_and_hedge_share_one_artifact_and_book_over_the_socket(tmp_path):
    path = save_scenario_grid(make_book(LIN=linear_grid()), tmp_path / "book.npz")
    watcher = ArtifactWatcher(path, interval=3600)
    hedge = HedgeScreen(watcher, [contract()], ledger(tmp_path))
    handle = serve([ScenarioGridScreen(watcher), hedge], ManualFeed({"LIN": 100.0, "LINF": 99.5}),
                   clock=lambda: NOW, poll_interval=0.05)
    try:
        stream = Stream(handle, "t1")
        stream.next(lambda m: m.get("screen") == "scenario-grid" and m["data"] is not None)
        status, _ = _post(handle, "/view", {"tab": "t1", "screen": "hedge", "view": {"underlying": "LIN"}})
        assert status == 200
        first = stream.next(lambda m: _rows(m) and _rows(m)[0]["ticket"] == 3)
        assert first["data"]["rows"][0]["held"] == 98
        # the same ticket from four tabs at once: exactly one fill
        results = []

        def book(k):
            results.append(_post(handle, "/action", {"screen": "hedge", "action": "book", "payload": {
                "id": f"tab{k}", "underlying": "LIN", "lots": 3, "expected_held": 98}}))

        threads = [threading.Thread(target=book, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(code for code, _ in results) == [200, 400, 400, 400]
        (ok,) = [body for code, body in results if code == 200]
        assert ok["result"]["held_after"] == 101
        after = stream.next(lambda m: _rows(m) and _rows(m)[0]["held"] == 101)
        assert after["data"]["rows"][0]["ticket"] is None and len(after["data"]["log"]) == 1
        assert _post(handle, "/action", {"screen": "hedge", "action": "book", "payload": {
            "id": "x", "underlying": "NOPE", "lots": 1, "expected_held": 0}})[0] == 400
        stream.close()
    finally:
        handle.close()
    # a restart reads the ledger file: the booked fill is still there
    again = HedgeScreen(Static(make_book(LIN=linear_grid())), [contract()], ledger(tmp_path))
    assert again.ledger.quantity("LINF") == 101 and len(again.ledger.fills()) == 1


def test_an_empty_grid_targets_zero_lots(tmp_path):
    """Every option on the underlying unwound by an incremental update: option delta 0, target 0 lots, no error."""
    from dataclasses import replace

    empty = replace(linear_grid(), positions=(), uncovered=())
    s = HedgeScreen(Static(make_book(LIN=empty)), [contract()], ledger(tmp_path, held=0.0))
    s.start(ScreenContext(clock=lambda: NOW, notify=lambda: None))
    data = s.snapshot(board({"LIN": 100.0, "LINF": 99.5}), s.validate_view(s.default_view()), NOW)
    (row,) = data["rows"]
    assert row["target"] == 0 and row["held"] == 0


def test_a_ticket_sized_before_a_pending_update_says_so_on_the_underlyings_it_changes(tmp_path):
    from quantark.execution.scenario_grid.pending import PendingUpdate, clear_pending, write_pending

    path = save_scenario_grid(make_book(LIN=linear_grid()), tmp_path / "grid.npz")
    watcher = ArtifactWatcher(path, interval=3600, wall_clock=lambda: 1012.0)
    s = HedgeScreen(watcher, [contract()], ledger(tmp_path))
    s.start(ScreenContext(clock=lambda: NOW, notify=lambda: None))
    prices = board({"LIN": 100.0, "LINF": 99.5})
    marker = PendingUpdate(state="pending", at=at(0, 10, 5), started=1000.0, heartbeat=1010.0, pid=1, host="h",
                           underlyings=("LIN",), total=1, done=0, solving="NEW-NOTE", label="NEW-NOTE booked")
    write_pending(path, marker)
    alerts = {a.key: a for a in s.alerts(prices, NOW)}
    assert alerts["hedge-pending:LIN"].severity == "warn"
    for text in ("ticket", "NEW-NOTE", "1 of 1", "12 s"):
        assert text in alerts["hedge-pending:LIN"].text, text
    write_pending(path, PendingUpdate(**{**marker.__dict__, "underlyings": ("OTHER",)}))
    assert "hedge-pending:LIN" not in keys(s.alerts(prices, NOW))          # another underlying's update
    write_pending(path, PendingUpdate(**{**marker.__dict__, "state": "failed", "underlyings": (), "error": "boom"}))
    assert {a.key: a for a in s.alerts(prices, NOW)}["hedge-pending:LIN"].severity == "error"  # unknown scope: all
    clear_pending(path)
    assert "hedge-pending:LIN" not in keys(s.alerts(prices, NOW))
