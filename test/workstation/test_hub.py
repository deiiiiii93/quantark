"""Workstation hub (T2): per-tab views, coalesced pushes with trailing-edge delivery, alerts. No sockets."""
import json
from datetime import datetime, timedelta, timezone

import pytest

from quantark.util.exceptions import ValidationError
from quantark.workstation import Alert, PriceBoard, Screen
from quantark.workstation.hub import Hub, encode_message

T0 = datetime(2026, 9, 15, 10, 0, tzinfo=timezone(timedelta(hours=8)))


class Ticks:
    """A settable monotonic clock and wall clock."""

    def __init__(self):
        self.mono = 100.0
        self.wall = T0

    def advance(self, seconds):
        self.mono += seconds
        self.wall += timedelta(seconds=seconds)


class Stub(Screen):
    name = "stub"
    mnemonic = "STUB"

    def __init__(self):
        self.calls = 0
        self.raised = []
        self.data_version = 0
        self.fail = False

    def default_view(self):
        return {"n": 0}

    def validate_view(self, view):
        if not isinstance(view, dict) or not isinstance(view.get("n"), int):
            raise ValidationError(f"bad view {view!r}")
        return {"n": view["n"]}

    def snapshot(self, prices, view, now):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom <b>")
        quote = prices.quote("X", now)
        return {"n": view["n"], "price": None if quote is None else quote.price, "nan": float("nan")}

    def alerts(self, prices, now):
        return list(self.raised)

    def version(self):
        return self.data_version


@pytest.fixture()
def setup():
    ticks = Ticks()
    board = PriceBoard()
    stub = Stub()
    hub = Hub([stub], board, clock=lambda: ticks.wall, monotonic=lambda: ticks.mono)
    return ticks, board, stub, hub


def _drain(hub, tab, seq):
    """The newest message after ``seq`` if any, without waiting."""
    return hub.next_message(tab, seq, timeout=0)


def test_alert_validates_severity_and_sorts_by_severity():
    with pytest.raises(ValidationError):
        Alert("k", "fatal", "x")
    alerts = sorted([Alert("b", "info", "i"), Alert("a", "error", "e"), Alert("c", "warn", "w")])
    assert [a.severity for a in alerts] == ["error", "warn", "info"]


def test_a_new_tab_gets_the_default_view_and_a_first_message(setup):
    ticks, board, stub, hub = setup
    tab = hub.open_tab("t1")
    assert tab == "t1"
    hub.pump()
    seq, msg = _drain(hub, "t1", 0)
    assert seq == 1 and msg["screen"] == "stub" and msg["view"] == {"n": 0}
    assert msg["data"]["n"] == 0 and msg["data"]["price"] is None
    assert msg["now"] == T0.isoformat() and msg["version"] == 0 and msg["alerts"] == []
    assert msg["feed"]["ok"] is True and msg["screens"] == [{"name": "stub", "mnemonic": "STUB"}]


def test_tab_ids_are_checked_and_tabs_are_bounded(setup):
    _, _, _, hub = setup
    for bad in ("", "a b", "x" * 65, "<s>", 7):
        with pytest.raises(ValidationError):
            hub.open_tab(bad)
    generated = hub.open_tab()
    assert len(generated) >= 16
    small = Hub([Stub()], PriceBoard(), clock=lambda: T0, max_tabs=2)
    small.open_tab("a")
    small.open_tab("b")
    with pytest.raises(ValidationError):
        small.open_tab("c")
    small.close_tab("a")
    small.open_tab("c")


def test_each_tab_keeps_its_own_view(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.open_tab("b")
    assert hub.set_view("a", "stub", {"n": 7}) == {"n": 7}
    hub.pump()
    assert _drain(hub, "a", 0)[1]["data"]["n"] == 7
    assert _drain(hub, "b", 0)[1]["data"]["n"] == 0


def test_bad_view_unknown_screen_and_unknown_tab(setup):
    _, _, _, hub = setup
    hub.open_tab("a")
    with pytest.raises(ValidationError):
        hub.set_view("a", "stub", {"n": "x"})
    with pytest.raises(ValidationError):
        hub.set_view("a", "nope", {"n": 1})
    # only a stream opens a tab: a view for an unknown or missing tab is refused and leaves nothing behind
    for tab in ("fresh", None):
        with pytest.raises(ValidationError):
            hub.set_view(tab, "stub", {"n": 3})
    with pytest.raises(ValidationError):
        hub.next_message("fresh", 0, timeout=0)


def test_a_mark_during_a_build_is_not_lost(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    original = stub.snapshot

    def snapshot_that_sees_a_price_change(prices, view, now):
        hub.prices_changed()                       # a change lands while this message is being built
        return original(prices, view, now)

    stub.snapshot = snapshot_that_sees_a_price_change
    hub.pump()
    seq, _ = _drain(hub, "a", 0)
    stub.snapshot = original
    ticks.advance(0.25)
    hub.pump()
    assert _drain(hub, "a", seq) is not None       # sent on the next window, not after the 1 s refresh


def test_a_failing_version_becomes_an_alert_and_the_pump_goes_on(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")

    def broken():
        raise RuntimeError("swap in progress")

    stub.version = broken
    hub.pump()
    _, msg = _drain(hub, "a", 0)
    assert msg["alerts"][0]["key"] == "shell:stub:version" and "swap in progress" in msg["alerts"][0]["text"]
    del stub.version
    ticks.advance(0.3)
    hub.pump()
    _, msg = _drain(hub, "a", 1)
    assert msg["alerts"] == []


def test_an_unencodable_snapshot_becomes_an_error_field(setup):
    ticks, board, stub, hub = setup
    stub.snapshot = lambda prices, view, now: {"bad": {1, 2}}
    hub.open_tab("a")
    hub.pump()
    seq, text = hub.next_frame("a", 0, timeout=0)
    message = json.loads(text)
    assert message["data"] is None and "TypeError" in message["error"]


def test_price_change_pushes_and_two_changes_in_one_window_both_arrive(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.pump()
    seq, _ = _drain(hub, "a", 0)
    ticks.advance(0.3)
    board.update({"X": 101.0}, ticks.wall)
    hub.prices_changed()
    hub.pump()
    seq, msg = _drain(hub, "a", seq)
    assert msg["data"]["price"] == 101.0
    ticks.advance(0.05)                          # inside the 250 ms window
    board.update({"X": 102.0}, ticks.wall)
    hub.prices_changed()
    hub.pump()
    assert _drain(hub, "a", seq) is None          # held back by the throttle ...
    ticks.advance(0.25)
    hub.pump()
    seq, msg = _drain(hub, "a", seq)              # ... but delivered on the trailing edge
    assert msg["data"]["price"] == 102.0


def test_pushes_are_at_most_four_a_second(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    sent = 0
    seq = 0
    for i in range(40):                           # 2 s of price changes every 50 ms
        board.update({"X": 100.0 + i}, ticks.wall)
        hub.prices_changed()
        hub.pump()
        got = _drain(hub, "a", seq)
        if got:
            seq = got[0]
            sent += 1
        ticks.advance(0.05)
    assert 7 <= sent <= 9


def test_heartbeat_refreshes_each_second_without_changes(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.pump()
    seq, _ = _drain(hub, "a", 0)
    ticks.advance(0.5)
    hub.pump()
    assert _drain(hub, "a", seq) is None
    ticks.advance(0.5)
    hub.pump()
    seq2, msg = _drain(hub, "a", seq)
    assert msg["now"] == (T0 + timedelta(seconds=1)).isoformat()


def test_a_version_bump_pushes(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.pump()
    seq, _ = _drain(hub, "a", 0)
    ticks.advance(0.3)
    stub.data_version = 1
    hub.pump()
    seq, msg = _drain(hub, "a", seq)
    assert msg["version"] == 1


def test_alerts_from_any_screen_appear_and_clear(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.pump()
    seq, _ = _drain(hub, "a", 0)
    ticks.advance(0.3)
    stub.raised = [Alert("stale:X", "warn", "X stale"), Alert("load", "error", "failed")]
    hub.pump()
    seq, msg = _drain(hub, "a", seq)
    assert [a["key"] for a in msg["alerts"]] == ["load", "stale:X"]
    assert msg["alerts"][0] == {"key": "load", "severity": "error", "text": "failed", "screen": "stub"}
    ticks.advance(0.3)
    stub.raised = []
    hub.pump()
    seq, msg = _drain(hub, "a", seq)
    assert msg["alerts"] == []


def test_a_failing_snapshot_becomes_an_error_field_not_a_crash(setup):
    ticks, board, stub, hub = setup
    stub.fail = True
    hub.open_tab("a")
    hub.pump()
    _, msg = _drain(hub, "a", 0)
    assert msg["data"] is None and "boom" in msg["error"]


def test_feed_failure_reaches_the_message(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    board.fail("socket closed", ticks.wall)
    hub.pump()
    _, msg = _drain(hub, "a", 0)
    assert msg["feed"]["ok"] is False and msg["feed"]["error"] == "socket closed"


def test_encode_message_is_strict_json_with_nan_as_null_and_no_raw_markup(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.pump()
    _, msg = _drain(hub, "a", 0)
    msg["data"]["text"] = "<script>alert(1)</script>"
    text = encode_message(msg)
    assert "NaN" not in text and "<" not in text and ">" not in text
    back = json.loads(text)
    assert back["data"]["nan"] is None and back["data"]["text"] == "<script>alert(1)</script>"


def test_closed_tab_stops_receiving(setup):
    ticks, board, stub, hub = setup
    hub.open_tab("a")
    hub.close_tab("a")
    hub.pump()
    with pytest.raises(ValidationError):
        hub.next_message("a", 0, timeout=0)


class Actor(Stub):
    """A screen with one action: it records what it was given."""

    name = "actor"
    mnemonic = "ACT"

    def __init__(self):
        super().__init__()
        self.got = []

    def act(self, action, payload, prices, now):
        if action != "bump":
            raise ValidationError(f"unknown action {action!r}")
        self.got.append((action, dict(payload), prices, now))
        return {"bumped": len(self.got)}


def test_a_screen_without_actions_refuses_one(setup):
    ticks, board, stub, hub = setup
    with pytest.raises(ValidationError, match="stub has no actions"):
        hub.act("stub", "anything", {}, ticks.wall)


def test_act_reaches_the_screen_with_the_price_board_and_pushes_only_its_tabs():
    ticks, board, stub, actor = Ticks(), PriceBoard(), Stub(), Actor()
    hub = Hub([stub, actor], board, clock=lambda: ticks.wall, monotonic=lambda: ticks.mono)
    hub.open_tab("s")
    hub.open_tab("a")
    hub.set_view("a", "actor", {"n": 1})
    hub.pump()
    seq_s, _ = _drain(hub, "s", 0)
    seq_a, _ = _drain(hub, "a", 0)
    ticks.advance(0.3)                           # past the throttle, before the 1 s refresh
    assert hub.act("actor", "bump", {"k": 1}, ticks.wall) == {"bumped": 1}
    action, payload, prices, now = actor.got[0]
    assert (action, payload, now) == ("bump", {"k": 1}, ticks.wall) and prices is board
    hub.pump()
    assert _drain(hub, "a", seq_a) is not None   # the acting screen's tab is pushed ...
    assert _drain(hub, "s", seq_s) is None       # ... the other screen's is not


def test_act_checks_its_arguments(setup):
    ticks, _, _, hub = setup
    for screen, action, payload in (("nope", "x", {}), ("stub", 3, {}), ("stub", "x", [1])):
        with pytest.raises(ValidationError):
            hub.act(screen, action, payload, ticks.wall)
