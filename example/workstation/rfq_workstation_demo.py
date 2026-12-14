"""RFQ workstation demo: quote option RFQs in the browser, from the on-screen form or an uploaded xlsx template.

It serves the RFQ screen on 127.0.0.1 with a manual feed on the real clock: type a price into the bar (say 000852.SH)
and a blank spot on the form takes it. The quote blotter and the uploaded workbooks live in a temporary directory
(or --blotter PATH), never in the repo. The template's example rows are synthetic: nothing here is a market quote.

Run:  python example/workstation/rfq_workstation_demo.py [--blotter PATH] [--port N] [--open] [--check]
--check serves, uploads the template (one example RFQ per product), waits for every row to solve, downloads the
filled workbook, prints "OK <url>" and one "RFQ ..." line per row, and exits (the example test).
Docs: docs/workstation/README.md
"""
import argparse
import http.client
import io
import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from quantark.rfq.workbook import build_template
from quantark.workstation.__main__ import run_until_interrupt, serve_rfq, wait_for_snapshot

CHECK_VALUATION = date(2026, 12, 14)


def _request(handle, method, path, body=None):
    conn = http.client.HTTPConnection(handle.host, handle.port, timeout=60)
    try:
        conn.request(method, path, body=body, headers={
            "Host": f"{handle.host}:{handle.port}", "X-Workstation-Token": handle.token,
            "Content-Type": "application/octet-stream"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def check(handle, timeout: float = 300.0) -> int:
    """Upload the template over HTTP, wait for every row, download the filled workbook and print one line per row."""
    import openpyxl

    wait_for_snapshot(handle, timeout=30.0)
    # the example rows are pinned to one valuation date: the same schedules on any day, inside the SSE holiday file
    status, body = _request(handle, "POST", "/upload/rfq?name=rfq_template.xlsx",
                            build_template(valuation_date=CHECK_VALUATION))
    if status != 200:
        print(f"upload failed: HTTP {status} {body[:300]!r}", file=sys.stderr)
        return 1
    result = json.loads(body)["result"]
    screen = handle._ws.hub.screen("rfq")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        records = screen.blotter.batch(result["batch"])
        if all(r["state"] in ("solved", "failed") for r in records):
            break
        time.sleep(0.1)
    else:
        print("rows not solved in time", file=sys.stderr)
        return 1
    status, data = _request(handle, "GET", f"/download/rfq/batch/{result['batch']}.xlsx")
    if status != 200:
        print(f"download failed: HTTP {status}", file=sys.stderr)
        return 1
    workbook = openpyxl.load_workbook(io.BytesIO(data))
    print(f"OK {handle.url}")
    failed = 0
    for record in records:
        ws = workbook[record["sheet"]]
        headers = [c.value for c in ws[1]]
        state = ws.cell(record["row"], headers.index("status") + 1).value
        value = ws.cell(record["row"], headers.index("solved_value") + 1).value
        unit = record.get("unit") or ""
        shown = f"{value:.6g}" if isinstance(value, float) else "-"
        print(f"RFQ {record['sheet']}!{record['row']} {record['unknown']}: {state} {shown} {unit}".rstrip())
        failed += state != "solved"
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--blotter", type=Path, default=None, help="the quote blotter JSON (default: a temp dir)")
    parser.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free port)")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    parser.add_argument("--check", action="store_true", help="upload the template, solve it, print OK, exit")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="rfq_workstation_demo_") as tmp:
        blotter = args.blotter if args.blotter is not None else Path(tmp) / "rfq_blotter.json"
        handle = serve_rfq(blotter, port=args.port, open_browser=args.open and not args.check,
                           poll_interval=0.2 if args.check else 1.0)
        if args.check:
            try:
                return check(handle)
            finally:
                handle.close()
        template = Path(tmp) / "rfq_template.xlsx"
        template.write_bytes(build_template())
        print(f"RFQ blotter: {blotter}\nblank template: {template} (or TEMPLATE on the page)", flush=True)
        run_until_interrupt(handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
