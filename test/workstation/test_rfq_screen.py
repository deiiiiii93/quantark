"""The RFQ screen: blotter, background worker, form and workbook submissions (spec AC5-AC8)."""
import io
import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from quantark.rfq import RFQService
from quantark.rfq.catalog import PRODUCT_SPECS
from quantark.rfq.workbook import build_template, read_workbook
from quantark.util.exceptions import ValidationError
from quantark.workstation.prices import PriceBoard
from quantark.workstation.screen import ScreenContext
from quantark.workstation.screens.rfq import RFQBlotter, RFQScreen

NOW = datetime(2026, 12, 14, 10, 0, tzinfo=timezone.utc)
TERMINAL = ("solved", "failed")


def _board(prices=None, at=NOW):
    board = PriceBoard(stale_after=15.0)
    if prices:
        board.update(prices, at)
    return board


def _start(screen, *, source="manual", simulated=False):
    pushes = []
    screen.start(ScreenContext(clock=lambda: NOW, notify=lambda: pushes.append(1), feed_source=source,
                               simulated_clock=simulated))
    return pushes


def _wait(screen, ids, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        records = {r["id"]: r for r in screen.blotter.records()}
        if all(records[i]["state"] in TERMINAL for i in ids):
            return [records[i] for i in ids]
        time.sleep(0.02)
    raise AssertionError("not solved in time")


@pytest.fixture()
def screen(tmp_path):
    s = RFQScreen(tmp_path / "blotter.json")
    yield s
    s.stop()


def _form_values(product_type="european_vanilla_option", **over):
    values = dict(PRODUCT_SPECS[product_type].example)
    values.update(over)
    return values


def test_identity_and_catalog(screen):
    assert screen.name == "rfq" and screen.mnemonic == "RFQ"
    catalog = screen.act("catalog", {}, _board(), NOW)
    assert [p["product_type"] for p in catalog["products"]] == list(PRODUCT_SPECS)


def test_form_submit_solves_in_the_background(screen):
    pushes = _start(screen)
    version = screen.version()
    result = screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values()},
                        _board(), NOW)
    (record,) = _wait(screen, [result["id"]])
    assert record["state"] == "solved", record
    assert record["source"] == "form" and record["spot_source"] == "typed"
    assert record["quote"]["solved_value"] > 0 and abs(record["quote"]["residual"]) < 1e-6
    assert screen.version() > version and pushes


def test_form_blank_spot_takes_a_fresh_board_price(screen):
    _start(screen)
    result = screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values(spot=None)},
                        _board({"000852.SH": 6100.0}), NOW)
    (record,) = _wait(screen, [result["id"]])
    assert record["spot_source"] == "feed" and record["spot"] == 6100.0


def test_form_blank_spot_without_a_fresh_price_is_refused(screen):
    _start(screen)
    with pytest.raises(ValidationError, match="no spot"):
        screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values(spot=None)},
                   _board(), NOW)
    stale = _board({"000852.SH": 6100.0}, at=NOW - timedelta(minutes=5))
    with pytest.raises(ValidationError, match="no spot"):
        screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values(spot=None)},
                   stale, NOW)


@pytest.mark.parametrize("source,simulated", [("replay", False), ("manual", True)])
def test_simulated_prices_are_never_a_spot(tmp_path, source, simulated):
    screen = RFQScreen(tmp_path / "b.json")
    try:
        _start(screen, source=source, simulated=simulated)
        with pytest.raises(ValidationError, match="simulated"):
            screen.act("submit", {"product_type": "european_vanilla_option",
                                  "values": _form_values(spot=None)}, _board({"000852.SH": 6100.0}), NOW)
    finally:
        screen.stop()


def test_form_refuses_bad_payloads(screen):
    _start(screen)
    with pytest.raises(ValidationError):
        screen.act("submit", {"product_type": "nope", "values": {}}, _board(), NOW)
    with pytest.raises(ValidationError, match="ko_barrier"):
        screen.act("submit", {"product_type": "snowball_option",
                              "values": _form_values("snowball_option", ko_barrier="abc")}, _board(), NOW)
    with pytest.raises(ValidationError):
        screen.act("submit", {"product_type": "european_vanilla_option", "values": []}, _board(), NOW)
    with pytest.raises(ValidationError):
        screen.act("nope", {}, _board(), NOW)


def test_upload_solves_every_template_row_and_fills_the_workbook(screen):
    _start(screen)
    result = screen.upload("template.xlsx", build_template(), _board(), NOW)
    assert result["rows"] == len(PRODUCT_SPECS) and result["failed"] == 0
    batch = result["batch"]
    ids = [r["id"] for r in screen.blotter.records() if r["batch"] == batch]
    records = _wait(screen, ids, timeout=120.0)
    assert all(r["state"] == "solved" for r in records), [r.get("error") for r in records]
    filename, content_type, data = screen.download(f"batch/{batch}.xlsx", {})
    assert filename.endswith(".xlsx") and "spreadsheet" in content_type
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(data))
    ws = wb["Snowball"]
    headers = [c.value for c in ws[1]]
    assert ws.cell(2, headers.index("status") + 1).value == "solved"
    assert isinstance(ws.cell(2, headers.index("solved_value") + 1).value, float)


def test_a_bad_workbook_row_fails_alone_naming_its_cell(screen, tmp_path):
    import openpyxl
    _start(screen)
    wb = openpyxl.load_workbook(io.BytesIO(build_template()))
    ws = wb["Snowball"]
    headers = [c.value for c in ws[1]]
    col = headers.index("ko_barrier") + 1
    ws.cell(2, col).value = "abc"
    buf = io.BytesIO()
    wb.save(buf)
    result = screen.upload("book.xlsx", buf.getvalue(), _board(), NOW)
    assert result["failed"] == 1 and result["queued"] == len(PRODUCT_SPECS) - 1
    bad = [r for r in screen.blotter.records() if r["batch"] == result["batch"] and r["state"] == "failed"]
    letter = openpyxl.utils.get_column_letter(col)
    assert bad[0]["error"].startswith(f"Snowball!{letter}2: ko_barrier")


def test_upload_refuses_garbage(screen):
    _start(screen)
    with pytest.raises(ValidationError):
        screen.upload("x.xlsx", b"not a zip", _board(), NOW)
    with pytest.raises(ValidationError, match="xlsx"):
        screen.upload("x.csv", build_template(), _board(), NOW)


def test_downloads(screen):
    _start(screen)
    filename, _, data = screen.download("template.xlsx", {})
    assert filename.endswith(".xlsx") and len(read_workbook(data)) == len(PRODUCT_SPECS)
    assert screen.download("batch/nope.xlsx", {}) is None
    assert screen.download("../blotter.json", {}) is None
    assert screen.download("other", {}) is None


def test_form_batch_downloads_a_rebuilt_workbook(screen):
    _start(screen)
    result = screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values()},
                        _board(), NOW)
    _wait(screen, [result["id"]])
    _, _, data = screen.download(f"batch/{result['batch']}.xlsx", {})
    rows = read_workbook(data)
    assert len(rows) == 1 and rows[0].product_type == "european_vanilla_option"


def test_solving_runs_off_the_caller_and_shows_solving(tmp_path):
    release = threading.Event()
    entered = threading.Event()
    service = RFQService()

    def slow(request):
        entered.set()
        release.wait(10)
        return service.quote(request)

    screen = RFQScreen(tmp_path / "b.json", quote_fn=slow)
    try:
        _start(screen)
        result = screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values()},
                            _board(), NOW)
        assert entered.wait(5)
        record = screen.blotter.find(result["id"])
        assert record["state"] == "solving"
        snap = screen.snapshot(_board(), screen.validate_view(None), NOW)
        assert snap["worker"]["solving"] == result["id"]
        release.set()
        (record,) = _wait(screen, [result["id"]])
        assert record["state"] == "solved"
    finally:
        release.set()
        screen.stop()


def test_a_solver_failure_is_a_failed_record(tmp_path):
    def broken(request):
        raise RuntimeError("engine exploded")

    screen = RFQScreen(tmp_path / "b.json", quote_fn=broken)
    try:
        _start(screen)
        result = screen.act("submit", {"product_type": "european_vanilla_option", "values": _form_values()},
                            _board(), NOW)
        (record,) = _wait(screen, [result["id"]])
        assert record["state"] == "failed" and "engine exploded" in record["error"]
    finally:
        screen.stop()


def test_blotter_persists_and_interrupted_records_read_back_failed(tmp_path):
    path = tmp_path / "b.json"
    blotter = RFQBlotter(path)
    blotter.add([{"id": "a-001", "batch": "a", "state": "solved", "quote": {"solved_value": 1.0}},
                 {"id": "a-002", "batch": "a", "state": "queued"},
                 {"id": "a-003", "batch": "a", "state": "solving"}])
    json.loads(path.read_text())                       # valid JSON after a write
    again = RFQBlotter(path)
    states = {r["id"]: (r["state"], r.get("error")) for r in again.records()}
    assert states["a-001"] == ("solved", None)
    assert states["a-002"][0] == "failed" and "interrupted" in states["a-002"][1]
    assert states["a-003"][0] == "failed" and "interrupted" in states["a-003"][1]


def test_unreadable_blotter_is_refused(tmp_path):
    path = tmp_path / "b.json"
    path.write_text("{not json")
    with pytest.raises(ValidationError, match="blotter"):
        RFQBlotter(path)


def test_screen_lists_earlier_records_after_a_restart(tmp_path):
    first = RFQScreen(tmp_path / "b.json")
    _start(first)
    result = first.act("submit", {"product_type": "european_vanilla_option", "values": _form_values()},
                       _board(), NOW)
    _wait(first, [result["id"]])
    first.stop()
    second = RFQScreen(tmp_path / "b.json")
    try:
        snap = second.snapshot(_board(), second.validate_view(None), NOW)
        assert [r["id"] for r in snap["records"]] == [result["id"]]
    finally:
        second.stop()


def test_snapshot_shape_and_view(screen):
    _start(screen)
    view = screen.validate_view({"batch": None, "selected": None, "underlying": "000852.SH"})
    snap = screen.snapshot(_board({"000852.SH": 6123.0}), view, NOW)
    assert snap["spot"] == {"name": "000852.SH", "price": 6123.0, "state": "live", "simulated": False}
    assert snap["records"] == [] and snap["batches"] == []
    with pytest.raises(ValidationError):
        screen.validate_view({"batch": 3})
    json.dumps(snap)


# --- CP2 review ----------------------------------------------------------------------------------------------------

def test_cells_that_are_not_json_still_persist_the_blotter(screen, tmp_path):
    import datetime as dt

    import openpyxl
    _start(screen)
    wb = openpyxl.load_workbook(io.BytesIO(build_template()))
    ws = wb["Snowball"]
    headers = [c.value for c in ws[1]]
    ws.cell(2, headers.index("rfq_ref") + 1).value = dt.time(9, 30)            # "9:30" typed into a cell
    ws.cell(2, headers.index("underlying") + 1).value = dt.date(2026, 1, 2)    # nonsense, but must not break saving
    buf = io.BytesIO()
    wb.save(buf)
    result = screen.upload("book.xlsx", buf.getvalue(), _board(), NOW)
    ids = [r["id"] for r in screen.blotter.records() if r["batch"] == result["batch"]]
    _wait(screen, ids, timeout=120.0)
    assert screen.blotter.write_error is None
    saved = json.loads((tmp_path / "blotter.json").read_text())["records"]
    assert len(saved) == len(PRODUCT_SPECS)
    snowball = [r for r in saved if r["sheet"] == "Snowball"][0]
    assert snowball["rfq_ref"] == "09:30:00" and snowball["inputs"]["rfq_ref"] == "09:30:00"


def test_blotter_add_is_all_or_nothing(tmp_path):
    blotter = RFQBlotter(tmp_path / "b.json")
    blotter.add([{"id": "a", "batch": "x", "state": "solved"}])
    with pytest.raises(ValidationError):
        blotter.add([{"id": "b", "batch": "y", "state": "queued"}, {"id": "a", "batch": "y", "state": "queued"}])
    assert [r["id"] for r in blotter.records()] == ["a"]
    with pytest.raises(ValidationError):
        blotter.add([{"id": "c", "batch": "y"}, {"id": "c", "batch": "y"}])
    assert [r["id"] for r in blotter.records()] == ["a"]


def test_blotter_stores_only_json_values(tmp_path):
    import datetime as dt
    blotter = RFQBlotter(tmp_path / "b.json")
    blotter.add([{"id": "a", "batch": "x", "state": "queued", "inputs": {"t": dt.time(9, 30),
                                                                         "d": dt.timedelta(days=1), "n": None}}])
    blotter.update("a", state="solved", quote={"quoted_at": dt.datetime(2026, 1, 2, 3, 4)})
    record = json.loads((tmp_path / "b.json").read_text())["records"][0]
    assert record["inputs"] == {"t": "09:30:00", "d": "1 day, 0:00:00", "n": None}
    assert record["quote"]["quoted_at"] == "2026-01-02T03:04:00"
    assert blotter.write_error is None


def test_worker_stop_drops_what_is_queued():
    from quantark.workstation.screens.rfq.worker import RFQWorker
    ran, gate, entered = [], threading.Event(), threading.Event()

    def job(record_id, payload):
        entered.set()
        gate.wait(5)
        ran.append(record_id)

    worker = RFQWorker(job)
    worker.start()
    for i in range(5):
        worker.submit(f"r{i}", None)
    assert entered.wait(5)
    stopper = threading.Thread(target=worker.stop)
    stopper.start()
    time.sleep(0.05)
    gate.set()
    stopper.join(5)
    time.sleep(0.1)
    assert ran == ["r0"]


def test_blotter_stores_numpy_scalars_as_numbers(tmp_path):
    import numpy as np
    blotter = RFQBlotter(tmp_path / "b.json")
    blotter.add([{"id": "a", "batch": "x", "state": "solved", "quote": {"n": np.int64(3), "ok": np.bool_(True),
                                                                        "v": np.float32(0.5)}}])
    record = json.loads((tmp_path / "b.json").read_text())["records"][0]
    assert record["quote"] == {"n": 3, "ok": True, "v": 0.5}
