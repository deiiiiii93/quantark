"""HEDGE ledger (AC5 ledger part, A1, A7): opening holdings, compare-and-set bookings, persistence, per-contract P&L."""
import json
import threading
from datetime import datetime, timedelta, timezone

import pytest

from quantark.util.exceptions import ValidationError
from quantark.workstation.screens.hedge import HedgeLedger

SH = timezone(timedelta(hours=8))
OPENED = datetime(2026, 12, 3, 15, 0, tzinfo=SH)
T = datetime(2026, 12, 4, 10, 0, tzinfo=SH)
MULT = {"IM2612": 200.0, "IF2612": 300.0}


def ledger(tmp_path, **kw):
    return HedgeLedger(tmp_path / "hedge.json", opened_at=OPENED, multipliers=MULT,
                       opening={"IM2612": (15.0, 7000.0), "IF2612": (6.0, 4000.0)}, **kw)


def test_a_new_ledger_holds_the_opening_and_writes_it(tmp_path):
    book = ledger(tmp_path)
    assert book.quantity("IM2612") == 15 and book.quantity("IF2612") == 6 and book.quantity("IC2612") == 0
    saved = json.loads((tmp_path / "hedge.json").read_text())
    assert saved["opened_at"] == OPENED.isoformat() and saved["fills"] == []


def test_booking_moves_the_holding_and_is_logged(tmp_path):
    book = ledger(tmp_path)
    fill = book.book("b1", "IM2612", 2, 7010.0, T, expected_held=15.0, extra={"net_before": -2.0})
    assert book.quantity("IM2612") == 17
    assert fill["held_before"] == 15 and fill["held_after"] == 17 and fill["net_before"] == -2.0
    assert [f["id"] for f in book.fills()] == ["b1"]


def test_a_repeated_id_books_once_and_a_reused_id_is_refused(tmp_path):
    book = ledger(tmp_path)
    first = book.book("b1", "IM2612", 2, 7010.0, T, expected_held=15.0)
    again = book.book("b1", "IM2612", 2, 7011.0, T, expected_held=15.0)       # a retry: same id, same ticket
    assert again == first and book.quantity("IM2612") == 17
    with pytest.raises(ValidationError, match="reused"):
        book.book("b1", "IM2612", 5, 7010.0, T, expected_held=17.0)


def test_a_booking_against_a_moved_holding_is_refused(tmp_path):
    book = ledger(tmp_path)
    book.book("tab-a", "IM2612", 2, 7010.0, T, expected_held=15.0)
    with pytest.raises(ValidationError, match="holding moved"):
        book.book("tab-b", "IM2612", 2, 7010.0, T, expected_held=15.0)        # the same ticket from a second tab
    assert book.quantity("IM2612") == 17


def test_concurrent_books_of_one_ticket_fill_exactly_once(tmp_path):
    book = ledger(tmp_path)
    results, start = [], threading.Barrier(8)

    def go(k):
        start.wait()
        try:
            book.book(f"t{k}", "IM2612", 2, 7010.0, T, expected_held=15.0)
            results.append("ok")
        except ValidationError:
            results.append("refused")

    threads = [threading.Thread(target=go, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["ok"] + ["refused"] * 7 and book.quantity("IM2612") == 17


@pytest.mark.parametrize("lots", [0, 1.5, True, float("nan"), "2"])
def test_lots_must_be_a_non_zero_whole_number(tmp_path, lots):
    with pytest.raises(ValidationError):
        ledger(tmp_path).book("b", "IM2612", lots, 7010.0, T, expected_held=15.0)


def test_unknown_contract_is_refused(tmp_path):
    with pytest.raises(ValidationError):
        ledger(tmp_path).book("b", "XX", 1, 1.0, T, expected_held=0.0)


def test_the_file_survives_a_restart_and_wins_over_the_opening(tmp_path):
    ledger(tmp_path).book("b1", "IM2612", -3, 6990.0, T, expected_held=15.0)
    again = ledger(tmp_path)
    assert again.quantity("IM2612") == 12 and [f["id"] for f in again.fills()] == ["b1"]
    assert not list(tmp_path.glob("*.tmp"))                        # atomic rewrite leaves no temp file


def test_a_file_for_another_session_or_a_corrupt_file_is_refused(tmp_path):
    ledger(tmp_path)
    with pytest.raises(ValidationError, match="session"):
        HedgeLedger(tmp_path / "hedge.json", opened_at=OPENED + timedelta(days=1), multipliers=MULT,
                    opening={"IM2612": (15.0, 7000.0)})
    (tmp_path / "hedge.json").write_text("{not json")
    with pytest.raises(ValidationError):
        ledger(tmp_path)


def test_futures_pnl_is_per_contract_against_the_opening_price(tmp_path):
    book = ledger(tmp_path)
    book.book("b1", "IM2612", 2, 7010.0, T, expected_held=15.0)
    # 15 lots from 7000 and 2 from 7010, marked at 7020: (15 x 20 + 2 x 10) x 200 = 64,000
    assert book.pnl("IM2612", 7020.0) == pytest.approx((15 * 20 + 2 * 10) * 200)
    assert book.pnl("IF2612", 3990.0) == pytest.approx(6 * -10 * 300)
    assert book.pnl("IM2612", None) is None


def test_a_failed_write_keeps_the_booking_in_memory_and_says_so(tmp_path):
    book = ledger(tmp_path)
    (tmp_path / "hedge.json").unlink()
    tmp_path.chmod(0o500)                                         # the directory refuses the rewrite
    try:
        book.book("b1", "IM2612", 1, 7010.0, T, expected_held=15.0)
        assert book.quantity("IM2612") == 16 and book.write_error is not None
    finally:
        tmp_path.chmod(0o700)


def test_fractional_opening_lots_are_refused(tmp_path):
    with pytest.raises(ValidationError):
        HedgeLedger(tmp_path / "h.json", opened_at=OPENED, multipliers=MULT, opening={"IM2612": (15.5, 7000.0)})


_GOOD = {"id": "b1", "at": T.isoformat(), "contract": "IM2612", "lots": 2, "price": 7010.0, "held_before": 15.0,
         "held_after": 17.0}


@pytest.mark.parametrize("fill", [
    {"id": "b1"}, {"id": "b1", "contract": "IM2612", "lots": "2", "price": 1.0, "held_before": 0.0}, "junk",
    {**_GOOD, "price": float("nan")}, {**_GOOD, "price": float("inf")}, {**_GOOD, "price": -1.0},
    {**_GOOD, "spot": "7000"}, {**_GOOD, "spot": float("nan")}, {**_GOOD, "spot": 0.0}, {**_GOOD, "spot": True},
], ids=["no-keys", "str-lots", "junk", "nan-price", "inf-price", "neg-price",
        "str-spot", "nan-spot", "zero-spot", "bool-spot"])
def test_a_file_with_malformed_fills_is_refused(tmp_path, fill):
    ledger(tmp_path)
    record = json.loads((tmp_path / "hedge.json").read_text())
    record["fills"] = [fill]
    (tmp_path / "hedge.json").write_text(json.dumps(record))
    with pytest.raises(ValidationError):
        ledger(tmp_path)


@pytest.mark.parametrize("spot", [None, 6990.5])
def test_a_file_with_a_good_or_absent_spot_reads(tmp_path, spot):
    ledger(tmp_path)
    record = json.loads((tmp_path / "hedge.json").read_text())
    record["fills"] = [{**_GOOD, "spot": spot}]
    (tmp_path / "hedge.json").write_text(json.dumps(record))
    assert ledger(tmp_path).quantity("IM2612") == 17


@pytest.mark.parametrize("spot", [float("nan"), "6990", -5.0])
def test_booking_with_a_bad_spot_is_refused_and_writes_nothing(tmp_path, spot):
    book = ledger(tmp_path)
    before = (tmp_path / "hedge.json").read_text()
    with pytest.raises(ValidationError, match="spot"):
        book.book("b1", "IM2612", 1, 7010.0, T, expected_held=15.0, extra={"spot": spot})
    assert book.quantity("IM2612") == 15 and (tmp_path / "hedge.json").read_text() == before


def test_find_returns_a_booked_fill(tmp_path):
    book = ledger(tmp_path)
    assert book.find("b1") is None
    book.book("b1", "IM2612", 2, 7010.0, T, expected_held=15.0)
    assert book.find("b1")["held_after"] == 17
