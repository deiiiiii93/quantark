"""Tests for the workstation price feed layer (feed.py, prices.py)."""

from datetime import datetime, timedelta, timezone

import pytest

from quantark.util.exceptions import ValidationError
from quantark.workstation import ManualFeed, PriceBoard, Quote, ReplayFeed, as_feed

T0 = datetime(2026, 12, 5, 9, 30, tzinfo=timezone.utc)


def sec(n):
    return T0 + timedelta(seconds=n)


# ---------------------------------------------------------------- feeds
def test_manual_feed_set_and_poll_returns_copy():
    feed = ManualFeed({"A": 1.0})
    feed.set("B", 2.5)
    polled = feed.poll()
    assert polled == {"A": 1.0, "B": 2.5}
    polled["A"] = 99.0
    assert feed.poll()["A"] == 1.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0, "x", None, True])
def test_manual_feed_rejects_bad_price(bad):
    feed = ManualFeed()
    with pytest.raises(ValidationError):
        feed.set("A", bad)
    with pytest.raises(ValidationError):
        ManualFeed({"A": bad})


def test_manual_feed_rejects_bad_name():
    with pytest.raises(ValidationError):
        ManualFeed().set("", 1.0)


def test_replay_feed_loops():
    feed = ReplayFeed({"A": [1.0, 2.0], "B": [5.0]})
    assert [feed.poll() for _ in range(3)] == [
        {"A": 1.0, "B": 5.0},
        {"A": 2.0, "B": 5.0},
        {"A": 1.0, "B": 5.0},
    ]


def test_replay_feed_no_loop_omits_exhausted_names():
    feed = ReplayFeed({"A": [1.0, 2.0], "B": [5.0]}, loop=False)
    assert feed.poll() == {"A": 1.0, "B": 5.0}
    assert feed.poll() == {"A": 2.0}
    assert feed.poll() == {}


def test_replay_feed_validates_inputs():
    with pytest.raises(ValidationError):
        ReplayFeed({"A": []})
    with pytest.raises(ValidationError):
        ReplayFeed({"A": "abc"})
    with pytest.raises(ValidationError):
        ReplayFeed({"A": [1.0, float("nan")]})
    with pytest.raises(ValidationError):
        ReplayFeed({"A": [1.0, -2.0]})
    with pytest.raises(ValidationError):
        ReplayFeed(["A"])


def test_every_feed_says_where_its_prices_come_from():
    from quantark.workstation.feed import feed_source

    assert feed_source(ManualFeed()) == "manual"
    assert feed_source(ReplayFeed({"X": [1.0]})) == "replay"
    assert feed_source(as_feed(lambda: {"X": 1.0})) == "live"

    class Odd:
        source = "made-up"

        def poll(self):
            return {}

    with pytest.raises(ValidationError):
        feed_source(Odd())


def test_as_feed():
    manual = ManualFeed({"A": 1.0})
    assert as_feed(manual) is manual
    wrapped = as_feed(lambda: {"A": 3.0})
    assert wrapped.poll() == {"A": 3.0}
    with pytest.raises(ValidationError):
        as_feed(42)


# ---------------------------------------------------------------- board
def test_quote_live_then_stale_after_threshold_then_recovers():
    board = PriceBoard(stale_after=15.0)
    assert board.quote("A", sec(0)) is None
    board.update({"A": 100.0}, sec(0))
    q = board.quote("A", sec(15))
    assert q == Quote(price=100.0, at=sec(0), stale=False)
    q = board.quote("A", sec(15.5))
    assert q.stale is True and q.price == 100.0
    board.update({"A": 101.0}, sec(20))
    q = board.quote("A", sec(21))
    assert q == Quote(price=101.0, at=sec(20), stale=False)


def test_names_age_independently():
    board = PriceBoard(stale_after=10.0)
    board.update({"A": 1.0, "B": 2.0}, sec(0))
    board.update({"A": 1.5}, sec(8))
    assert board.quote("A", sec(12)).stale is False
    assert board.quote("B", sec(12)).stale is True


def test_fail_keeps_last_prices_and_reports_error_then_update_clears():
    board = PriceBoard(stale_after=15.0)
    board.update({"A": 100.0}, sec(0))
    board.fail("connection reset", sec(5))
    status = board.feed_status(sec(6))
    assert status["ok"] is False
    assert status["error"] == "connection reset"
    assert status["last_ok"] == sec(0)
    q = board.quote("A", sec(6))
    assert q.price == 100.0 and q.stale is False
    assert board.quote("A", sec(30)).stale is True
    board.update({"A": 102.0}, sec(31))
    status = board.feed_status(sec(31))
    assert status["ok"] is True and status["error"] is None
    assert status["last_ok"] == sec(31)


def test_feed_status_initial():
    status = PriceBoard().feed_status(sec(0))
    assert status["ok"] is True
    assert status["error"] is None
    assert status["last_ok"] is None


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), float("-inf"), 0.0, -3.0, "12", None, True]
)
def test_bad_prices_rejected_per_name(bad):
    board = PriceBoard()
    board.update({"A": 100.0}, sec(0))
    board.update({"A": bad, "B": 7.0}, sec(1))
    assert board.quote("A", sec(1)).price == 100.0
    assert board.quote("A", sec(1)).at == sec(0)
    assert board.quote("B", sec(1)).price == 7.0
    assert [p for _, p in board.history("A")] == [100.0]
    status = board.feed_status(sec(1))
    assert set(status["rejected"]) == {"A"}
    assert isinstance(status["rejected"]["A"], str) and status["rejected"]["A"]
    board.update({"A": 101.0}, sec(2))
    assert board.feed_status(sec(2))["rejected"] == {}


def test_all_rejected_update_is_not_a_good_update():
    board = PriceBoard()
    board.update({"A": float("nan")}, sec(0))
    assert board.feed_status(sec(0))["last_ok"] is None
    assert board.quote("A", sec(0)) is None


def test_history_bounded_by_time():
    board = PriceBoard(history_seconds=10.0)
    for i in range(0, 31, 5):
        board.update({"A": 100.0 + i}, sec(i))
    hist = board.history("A")
    assert hist[0] == (sec(20), 120.0)
    assert hist[-1] == (sec(30), 130.0)
    assert all(sec(30) - at <= timedelta(seconds=10) for at, _ in hist)


def test_history_of_a_name_that_stopped_updating_still_ages_out():
    board = PriceBoard(history_seconds=10.0)
    board.update({"A": 100.0, "B": 50.0}, sec(0))
    board.update({"B": 51.0}, sec(30))          # A stops updating; time moves on through B
    assert board.history("A") == ()
    assert board.history("B") == ((sec(30), 51.0),)


def test_history_bounded_by_count():
    board = PriceBoard(history_max=3)
    for i in range(10):
        board.update({"A": 1.0 + i}, sec(i))
    assert [p for _, p in board.history("A")] == [8.0, 9.0, 10.0]
    assert isinstance(board.history("A"), tuple)
    assert board.history("missing") == ()


def test_board_constructor_validation():
    for kwargs in ({"stale_after": 0}, {"history_seconds": -1}, {"history_max": 0},
                   {"stale_after": float("nan")}):
        with pytest.raises(ValidationError):
            PriceBoard(**kwargs)


def test_naive_datetime_rejected():
    board = PriceBoard()
    with pytest.raises(ValidationError):
        board.update({"A": 1.0}, datetime(2026, 12, 5))


def test_thread_safety_smoke():
    import threading

    board = PriceBoard(history_max=50)

    def work(k):
        for i in range(200):
            board.update({f"N{k}": 1.0 + i}, sec(i))
            board.quote(f"N{k}", sec(i))
            board.feed_status(sec(i))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(len(board.history(f"N{k}")) == 50 for k in range(4))
