"""The RFQ screen: quote option RFQs by solving one unknown term to a target price.

A trader submits one RFQ from the on-screen form, or many by uploading the xlsx template (one sheet per product, one
RFQ per row). Each RFQ becomes a record in the quote blotter and is solved in the background by ``RFQService``, one at
a time, while the page stays live. A batch downloads back as the trader's own workbook with the outputs filled in.

Spot: a blank spot takes the board's fresh price of the underlying, unless the feed is a replay or the clock is a demo
clock: simulated prices are never quoted against. The valuation date defaults to the clock's date (the system date
under a demo clock).
"""
from __future__ import annotations

import re
import secrets
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

from quantark.rfq.catalog import PRODUCT_SPECS, RowError, RowRequest, catalog_json, product_spec, row_to_request
from quantark.rfq.models import RFQQuote, RFQRequest
from quantark.rfq.service import RFQService
from quantark.util.exceptions import ValidationError
from quantark.workstation.page import static_text
from quantark.workstation.screen import Alert, Screen, ScreenContext
from quantark.workstation.screens.rfq.blotter import STATES, RFQBlotter
from quantark.workstation.screens.rfq.worker import RFQWorker

__all__ = ["RFQScreen", "XLSX_CONTENT_TYPE"]

XLSX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_PACKAGE = "quantark.workstation.screens.rfq"
_VIEW_KEYS = ("batch", "selected", "underlying")
_BATCH_PATH = re.compile(r"^batch/([A-Za-z0-9-]{1,64})\.xlsx$")
#: the fields of a record the blotter table shows (inputs only travel for the selected record)
_LIST_FIELDS = ("id", "batch", "source", "file", "sheet", "row", "product_type", "title", "rfq_ref", "underlying",
                "unknown", "unit", "target_label", "target_value", "engine", "spot", "spot_source",
                "valuation_date", "state", "submitted_at", "started_at", "finished_at", "error", "quote")


def _iso(value: Any) -> Any:
    return value.isoformat() if isinstance(value, (date, datetime)) else value


class RFQScreen(Screen):
    """Option RFQ quoting: the form, workbook uploads, the blotter and its downloads.

    Args:
        blotter: the blotter's JSON path (created when missing) or an ``RFQBlotter``.
        quote_fn: solves one ``RFQRequest`` and returns its ``RFQQuote``; default ``RFQService(**service_kwargs).quote``.
        service_kwargs: arguments of the default ``RFQService`` (tolerances, iterations, bracket scan).
        max_records: the most records a snapshot lists (newest first); the blotter keeps them all.

    Raises:
        ValidationError: an unreadable blotter file.
    """

    name = "rfq"
    mnemonic = "RFQ"

    def __init__(self, blotter: Union[str, Path, RFQBlotter], *,
                 quote_fn: Optional[Callable[[RFQRequest], RFQQuote]] = None,
                 service_kwargs: Optional[Mapping[str, Any]] = None, max_records: int = 500) -> None:
        self.blotter = blotter if isinstance(blotter, RFQBlotter) else RFQBlotter(blotter)
        self._quote = quote_fn or RFQService(**dict(service_kwargs or {})).quote
        self.max_records = int(max_records)
        self._lock = threading.Lock()
        self._version = 0
        self._clock: Callable[[], datetime] = lambda: datetime.now().astimezone()
        self._notify: Callable[[], None] = lambda: None
        self._feed_source = "live"
        self._simulated_clock = False
        self._crash: Optional[str] = None
        self._worker = RFQWorker(self._solve, on_crash=self._crashed)

    # --- lifecycle ----------------------------------------------------------------------------------------------

    def start(self, context: ScreenContext) -> None:
        """Take the shell's clock and feed facts, and start the worker."""
        self._clock = context.clock
        self._notify = context.notify
        self._feed_source = context.feed_source
        self._simulated_clock = bool(context.simulated_clock)
        self._worker.start()

    def stop(self) -> None:
        """Stop the worker after the RFQ it is solving; queued ones read back as interrupted next time."""
        self._worker.stop()

    def version(self) -> int:
        return self._version

    def _changed(self) -> None:
        with self._lock:
            self._version += 1
        self._notify()

    @property
    def simulated(self) -> bool:
        """Prices or time are not real: a replay feed or a demo clock."""
        return self._feed_source == "replay" or self._simulated_clock

    # --- views --------------------------------------------------------------------------------------------------

    def default_view(self) -> Dict[str, Any]:
        return {key: None for key in _VIEW_KEYS}

    def validate_view(self, view: Any) -> Dict[str, Any]:
        """``{batch, selected, underlying}``: each None or a short string (the underlying feeds the form's spot)."""
        if view is None:
            return self.default_view()
        if not isinstance(view, Mapping):
            raise ValidationError("an RFQ view is an object")
        unknown = set(view) - set(_VIEW_KEYS)
        if unknown:
            raise ValidationError(f"unknown RFQ view keys: {sorted(unknown)}")
        out = self.default_view()
        for key in _VIEW_KEYS:
            value = view.get(key)
            if value is None or value == "":
                continue
            if not isinstance(value, str) or len(value) > 128:
                raise ValidationError(f"{key} must be a string of at most 128 characters, got {value!r}")
            out[key] = value
        return out

    # --- snapshot -----------------------------------------------------------------------------------------------

    def _spot(self, prices: Any, name: Optional[str], now: datetime) -> Optional[Dict[str, Any]]:
        if not name:
            return None
        quote = prices.quote(name, now)
        state = "none" if quote is None else ("stale" if quote.stale else "live")
        return {"name": name, "price": None if quote is None else float(quote.price), "state": state,
                "simulated": self.simulated}

    def snapshot(self, prices: Any, view: Mapping[str, Any], now: datetime) -> Dict[str, Any]:
        """The blotter (newest first), its batches, the worker, and the form's spot for the view's underlying."""
        records = self.blotter.records()
        batches: Dict[str, Dict[str, Any]] = {}
        for record in records:
            batch = batches.setdefault(record["batch"], {
                "id": record["batch"], "source": record.get("source"), "file": record.get("file"),
                "submitted_at": record.get("submitted_at"), "total": 0, "counts": {s: 0 for s in STATES}})
            batch["total"] += 1
            if record.get("state") in batch["counts"]:
                batch["counts"][record["state"]] += 1
        shown = [r for r in reversed(records) if view.get("batch") in (None, r["batch"])][:self.max_records]
        selected = None
        if view.get("selected"):
            selected = self.blotter.find(view["selected"])
        return {
            "records": [{k: r.get(k) for k in _LIST_FIELDS} for r in shown],
            "total": len(records),
            "batches": list(reversed(list(batches.values()))),
            "selected": selected,
            "worker": {"solving": self._worker.current,
                       "queued": sum(1 for r in records if r.get("state") == "queued")},
            "spot": self._spot(prices, view.get("underlying"), now),
            "simulated": self.simulated,
            "view": dict(view),
        }

    def alerts(self, prices: Any, now: datetime) -> List[Alert]:
        """A failed blotter write, or a worker crash."""
        out = []
        if self.blotter.write_error:
            out.append(Alert("rfq-blotter", "error", self.blotter.write_error))
        if self._crash:
            out.append(Alert("rfq-worker", "error", self._crash))
        return out

    # --- submitting ---------------------------------------------------------------------------------------------

    def _lookup(self, prices: Any, now: datetime) -> Callable[[str], Optional[float]]:
        def lookup(name: str) -> Optional[float]:
            if self.simulated:
                raise RowError("spot", "feed prices are simulated (a replay feed or a demo clock): type spot")
            quote = prices.quote(name, now)
            if quote is None or quote.stale:
                return None
            return float(quote.price)
        return lookup

    def _today(self, now: datetime) -> date:
        return date.today() if self._simulated_clock else now.date()

    def _new_batch(self, now: datetime) -> str:
        known = {r["batch"] for r in self.blotter.records()}
        while True:
            batch = f"{now.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
            if batch not in known:
                return batch

    def _record(self, record_id: str, batch: str, source: str, product_type: str, values: Mapping[str, Any],
                now: datetime, solve: Optional[RowRequest] = None, **extra: Any) -> Dict[str, Any]:
        spec = PRODUCT_SPECS.get(product_type)
        record = {
            "id": record_id, "batch": batch, "source": source, "file": None, "sheet": None, "row": None,
            "product_type": product_type, "title": spec.title if spec else product_type,
            "rfq_ref": str(values.get("rfq_ref") or "") or None, "underlying": values.get("underlying"),
            "unknown": values.get("unknown"), "unit": None, "target_label": values.get("target_label") or "price",
            "target_value": values.get("target_value"), "engine": None, "spot": None, "spot_source": None,
            "valuation_date": None, "inputs": {k: _iso(v) for k, v in values.items()
                                               if v is not None and v != ""},
            "state": "queued", "submitted_at": now.isoformat(), "started_at": None, "finished_at": None,
            "error": None, "quote": None,
        }
        if solve is not None:
            request = solve.request
            record.update(unit=solve.unknown_unit, target_value=request.target.value,
                          target_label=request.target.label.value,
                          engine=request.termsheet_input.engine_spec.engine_name, spot=solve.spot,
                          spot_source=solve.spot_source, valuation_date=_iso(solve.valuation_date),
                          unknown=request.unknown.display_label)
        record.update(extra)
        return record

    def act(self, action: str, payload: Mapping[str, Any], prices: Any, now: datetime) -> Dict[str, Any]:
        """``catalog``: the product specs (plain data). ``submit``: one RFQ from the form, payload
        ``{product_type, values}``; returns ``{id, batch}``. A row that cannot become an RFQ is refused with the
        column named, and no record is made."""
        if action == "catalog":
            return catalog_json()
        if action != "submit":
            raise ValidationError(f"RFQ has no action {action!r}; it has 'catalog' and 'submit'")
        values = payload.get("values")
        if not isinstance(values, Mapping):
            raise ValidationError("a submission carries its values as an object")
        spec = product_spec(payload.get("product_type"))
        row = row_to_request(spec.product_type, values, spot_lookup=self._lookup(prices, now),
                             today=self._today(now))
        batch = self._new_batch(now)
        record = self._record(f"{batch}-001", batch, "form", spec.product_type, values, now, row)
        self.blotter.add([record])
        self._worker.submit(record["id"], row)
        self._changed()
        return {"id": record["id"], "batch": batch}

    def upload(self, name: str, data: bytes, prices: Any, now: datetime) -> Dict[str, Any]:
        """A filled template: every row becomes a record; rows that cannot become an RFQ fail at once, naming
        their cell; the rest are queued. Returns ``{batch, rows, queued, failed, file, warning}``.

        Raises:
            ValidationError: not an .xlsx workbook, no RFQ rows, or more rows than the limit.
        """
        from quantark.rfq.workbook import read_workbook

        if not str(name).lower().endswith(".xlsx"):
            raise ValidationError("upload an .xlsx workbook (the RFQ template)")
        rows = read_workbook(data)
        if not rows:
            raise ValidationError("no RFQ rows found: fill rows under the headers of the product sheets")
        batch = self._new_batch(now)
        warning = self.blotter.save_upload(batch, data)
        lookup, today = self._lookup(prices, now), self._today(now)
        records, queue = [], []
        for n, wb_row in enumerate(rows, start=1):
            record_id = f"{batch}-{n:03d}"
            where = {"file": str(name)[:200], "sheet": wb_row.sheet, "row": wb_row.row}
            try:
                row = row_to_request(wb_row.product_type, wb_row.values, spot_lookup=lookup, today=today)
            except RowError as exc:
                cell = wb_row.cell(exc.column) if exc.column else f"{wb_row.sheet}!{wb_row.row}"
                records.append(self._record(record_id, batch, "upload", wb_row.product_type, wb_row.values, now,
                                            state="failed", error=f"{cell}: {exc}", finished_at=now.isoformat(),
                                            **where))
                continue
            except Exception as exc:                      # a row must never sink its batch
                records.append(self._record(record_id, batch, "upload", wb_row.product_type, wb_row.values, now,
                                            state="failed", error=f"{wb_row.sheet}!{wb_row.row}: "
                                                                  f"{type(exc).__name__}: {exc}",
                                            finished_at=now.isoformat(), **where))
                continue
            records.append(self._record(record_id, batch, "upload", wb_row.product_type, wb_row.values, now, row,
                                        **where))
            queue.append((record_id, row))
        self.blotter.add(records)
        for record_id, row in queue:
            self._worker.submit(record_id, row)
        self._changed()
        return {"batch": batch, "rows": len(records), "queued": len(queue), "failed": len(records) - len(queue),
                "file": str(name), "warning": warning}

    # --- solving (worker thread) --------------------------------------------------------------------------------

    def _solve(self, record_id: str, row: RowRequest) -> None:
        self.blotter.update(record_id, state="solving", started_at=self._clock().isoformat())
        self._changed()
        try:
            quote = self._quote(row.request)
            scale = row.unknown_scale or 1.0
            result = {"quote_id": quote.quote_id, "solved_value": quote.solved_value / scale,
                      "solved_abs": quote.solved_value, "achieved_price": quote.achieved_price,
                      "residual": quote.residual, "quoted_at": _iso(quote.quoted_at),
                      "bracket": quote.engine_summary.get("bracket"),
                      "engine_class": quote.engine_summary.get("engine_class")}
            self.blotter.update(record_id, state="solved", quote=result, finished_at=self._clock().isoformat())
        except Exception as exc:                          # every failure is the record's, with its reason
            self.blotter.update(record_id, state="failed", error=f"{type(exc).__name__}: {exc}",
                                finished_at=self._clock().isoformat())
        self._changed()

    def _crashed(self, record_id: str, exc: BaseException) -> None:
        self._crash = f"RFQ worker failed on {record_id}: {type(exc).__name__}: {exc}"
        self._changed()

    # --- downloads ----------------------------------------------------------------------------------------------

    @staticmethod
    def _outputs(record: Mapping[str, Any]) -> Dict[str, Any]:
        quote = record.get("quote") or {}
        return {"status": record.get("state"), "solved_value": quote.get("solved_value"),
                "solved_abs": quote.get("solved_abs"), "achieved_price": quote.get("achieved_price"),
                "residual": quote.get("residual"), "quote_id": quote.get("quote_id"),
                "quoted_at": quote.get("quoted_at"), "error": record.get("error")}

    def download(self, path: str, query: Mapping[str, str]) -> Optional[Tuple[str, str, bytes]]:
        """``template.xlsx``: the blank template. ``batch/<id>.xlsx``: a batch's workbook with the outputs filled
        (the uploaded workbook itself, or one rebuilt from the template layout for form RFQs)."""
        from quantark.rfq.workbook import build_results_workbook, build_template, fill_results

        if path == "template.xlsx":
            return "quantark_rfq_template.xlsx", XLSX_CONTENT_TYPE, build_template()
        match = _BATCH_PATH.match(path)
        if match is None:
            return None
        batch = match.group(1)
        records = self.blotter.batch(batch)
        if not records:
            return None
        uploaded = self.blotter.load_upload(batch) if records[0].get("source") == "upload" else None
        if uploaded is not None:
            data = fill_results(uploaded, {(r["sheet"], r["row"]): self._outputs(r) for r in records
                                           if r.get("sheet") and r.get("row")})
        else:
            data = build_results_workbook([(r["product_type"], r.get("inputs") or {}, self._outputs(r))
                                           for r in records])
        return f"rfq_{batch}.xlsx", XLSX_CONTENT_TYPE, data

    # --- page ---------------------------------------------------------------------------------------------------

    def script(self) -> str:
        """The screen's page script."""
        return static_text("screen.js", _PACKAGE)

    def styles(self) -> str:
        """The screen's CSS."""
        return static_text("screen.css", _PACKAGE)
