"""The RFQ screen served for real: a filled template uploaded over HTTP is solved row by row and downloaded back with
its outputs (spec AC5, AC7)."""
import http.client
import io
import json
import threading
import time
from datetime import date

import openpyxl
import pytest

from quantark.rfq import RFQService
from quantark.rfq.catalog import PRODUCT_SPECS
from quantark.rfq.workbook import build_template
from quantark.workstation import ManualFeed, serve
from quantark.workstation.screens.rfq import RFQScreen


def _send(h, method, path, body=None, *, token=True, json_body=None):
    conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=30)
    headers = {"Host": f"127.0.0.1:{h.port}"}
    if token:
        headers["X-Workstation-Token"] = h.token
    if json_body is not None:
        body = json.dumps(json_body).encode()
        headers["Content-Type"] = "application/json"
    elif body is not None:
        headers["Content-Type"] = "application/octet-stream"
    conn.request(method, path, body=body, headers=headers)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response, payload


def _wait_terminal(screen, batch, timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        records = screen.blotter.batch(batch)
        if records and all(r["state"] in ("solved", "failed") for r in records):
            return records
        time.sleep(0.05)
    raise AssertionError("batch not finished")


@pytest.fixture()
def served(tmp_path):
    screen = RFQScreen(tmp_path / "blotter.json")
    handle = serve([screen], ManualFeed({"000852.SH": 6150.0}), poll_interval=0.05)
    yield handle, screen
    handle.close()


def test_template_round_trip_over_http(served):
    handle, screen = served
    response, payload = _send(handle, "GET", "/download/rfq/template.xlsx")
    assert response.status == 200
    assert response.getheader("Content-Disposition") == 'attachment; filename="quantark_rfq_template.xlsx"'
    response, payload = _send(handle, "POST", "/upload/rfq?name=desk.xlsx",
                              build_template(valuation_date=date(2026, 12, 14)))   # same schedules on any day
    assert response.status == 200, payload
    result = json.loads(payload)["result"]
    assert result["rows"] == len(PRODUCT_SPECS) and result["failed"] == 0
    records = _wait_terminal(screen, result["batch"])
    assert [r["state"] for r in records] == ["solved"] * len(PRODUCT_SPECS), [r["error"] for r in records]

    response, payload = _send(handle, "GET", f"/download/rfq/batch/{result['batch']}.xlsx")
    assert response.status == 200
    wb = openpyxl.load_workbook(io.BytesIO(payload))
    for spec in PRODUCT_SPECS.values():
        ws = wb[spec.sheet]
        headers = [c.value for c in ws[1]]
        assert ws.cell(2, headers.index("status") + 1).value == "solved", spec.sheet
        residual = ws.cell(2, headers.index("residual") + 1).value
        assert abs(residual) < 1e-6, spec.sheet


def test_downloads_and_uploads_need_the_token(served):
    handle, _ = served
    assert _send(handle, "GET", "/download/rfq/template.xlsx", token=False)[0].status == 403
    assert _send(handle, "POST", "/upload/rfq?name=a.xlsx", build_template(), token=False)[0].status == 403
    assert _send(handle, "GET", "/download/rfq/batch/nope.xlsx")[0].status == 404
    assert _send(handle, "GET", "/download/rfq/..%2Fblotter.json")[0].status == 404


def test_a_garbage_upload_is_400(served):
    handle, _ = served
    response, payload = _send(handle, "POST", "/upload/rfq?name=a.xlsx", b"not a workbook")
    assert response.status == 400 and b"xlsx" in payload


def test_form_submit_over_http_uses_the_manual_price(served):
    handle, screen = served
    values = dict(PRODUCT_SPECS["european_vanilla_option"].example, spot="")
    response, payload = _send(handle, "POST", "/action", json_body={
        "screen": "rfq", "action": "submit",
        "payload": {"product_type": "european_vanilla_option", "values": values}})
    assert response.status == 200, payload
    record_id = json.loads(payload)["result"]["id"]
    batch = json.loads(payload)["result"]["batch"]
    (record,) = _wait_terminal(screen, batch)
    assert record["id"] == record_id and record["spot_source"] == "feed" and record["spot"] == 6150.0


def test_stream_stays_live_while_a_slow_rfq_solves(tmp_path):
    release, entered = threading.Event(), threading.Event()
    service = RFQService()

    def slow(request):
        entered.set()
        release.wait(20)
        return service.quote(request)

    screen = RFQScreen(tmp_path / "b.json", quote_fn=slow)
    feed = ManualFeed({"000852.SH": 6150.0})
    handle = serve([screen], feed, poll_interval=0.05)
    try:
        response, payload = _send(handle, "POST", "/action", json_body={
            "screen": "rfq", "action": "submit",
            "payload": {"product_type": "european_vanilla_option",
                        "values": PRODUCT_SPECS["european_vanilla_option"].example}})
        assert response.status == 200
        assert entered.wait(10)
        conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=10)
        conn.request("GET", "/stream?tab=t1", headers={"Host": f"127.0.0.1:{handle.port}"})
        stream = conn.getresponse()
        seen_solving, prices_seen = False, set()
        deadline = time.monotonic() + 10
        n = 0
        while time.monotonic() < deadline and not (seen_solving and len(prices_seen) >= 2):
            line = stream.fp.readline().decode()
            if not line.startswith("data: "):
                continue
            message = json.loads(line[6:])
            data = message.get("data") or {}
            if data.get("worker", {}).get("solving"):
                seen_solving = True
            prices_seen.add(message["feed"].get("last_ok"))
            n += 1
            feed.set("000852.SH", 6150.0 + n)           # prices keep moving while the solve is blocked
        conn.close()
        assert seen_solving and len(prices_seen) >= 2
    finally:
        release.set()
        handle.close()
