"""The RFQ quote blotter: every RFQ the screen took, its state and its quote, in one JSON file.

The file is rewritten atomically (a temp file in the same folder, fsync, then replace) on every change, so it is valid
JSON after every write. Records left ``queued`` or ``solving`` by a workstation that stopped are read back as
``failed: interrupted``. Uploaded workbooks are kept beside it (``<stem>_uploads/<batch>.xlsx``) so a batch's results
can be written into the trader's own workbook.
"""
from __future__ import annotations

import json
import os
import re
import math
import threading
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from quantark.util.exceptions import ValidationError

__all__ = ["RFQBlotter", "STATES", "TERMINAL_STATES", "json_safe"]

_VERSION = 1
STATES = ("queued", "solving", "solved", "failed")
TERMINAL_STATES = ("solved", "failed")
INTERRUPTED = "interrupted: the workstation stopped before this RFQ was solved"
_BATCH_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")


def json_safe(value: Any) -> Any:
    """``value`` as plain JSON: dates and times as ISO text, NaN/inf as None, any other type as its text.

    Workbook cells reach the blotter as they were typed (a "9:30" cell is a ``datetime.time``), and one value
    ``json`` cannot write would stop every later save.
    """
    if hasattr(value, "item") and type(value).__module__ == "numpy":   # a numpy scalar: its Python number
        value = value.item()
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


class RFQBlotter:
    """Every RFQ record, newest last, persisted to ``path``.

    Raises:
        ValidationError: ``path`` exists and is not a blotter.
    """

    def __init__(self, path: os.PathLike | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.write_error: Optional[str] = None
        self._records: List[Dict[str, Any]] = []
        self._index: Dict[str, int] = {}
        if self.path.exists():
            changed = False
            for record in self._read():
                if record.get("state") not in TERMINAL_STATES:
                    record["state"], record["error"] = "failed", INTERRUPTED
                    changed = True
                self._index[record["id"]] = len(self._records)
                self._records.append(record)
            if changed:
                self._write()
        else:
            self._write()

    def _read(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            records = data["records"]
            if not isinstance(records, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str)
                                                        for r in records):
                raise TypeError("records must be a list of objects with an id")
        except Exception as exc:                          # JSON, key or type errors: not a blotter
            raise ValidationError(f"cannot read the RFQ blotter {self.path}: {exc}") from exc
        return records

    def _write(self) -> None:
        """Rewrite the file atomically; a failure is kept in ``write_error`` (shown as an alert), not raised."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump({"version": _VERSION, "records": self._records}, handle, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
            self.write_error = None
        except (OSError, TypeError, ValueError) as exc:
            self.write_error = f"RFQ blotter not saved to {self.path}: {exc}"
            try:
                tmp.unlink()
            except OSError:
                pass

    # --- changes ------------------------------------------------------------------------------------------------

    def add(self, records: Sequence[Dict[str, Any]]) -> None:
        """Append records (each with a unique ``id``) and save once; all of them or, on a repeated id, none."""
        clean = [json_safe(dict(record)) for record in records]
        with self._lock:
            ids = [record["id"] for record in clean]
            repeated = sorted({i for i in ids if i in self._index or ids.count(i) > 1})
            if repeated:
                raise ValidationError(f"RFQ records exist already: {repeated[:5]}")
            for record in clean:
                self._index[record["id"]] = len(self._records)
                self._records.append(record)
            self._write()

    def update(self, record_id: str, **fields: Any) -> Dict[str, Any]:
        """Set fields of one record, save, and return a copy of it."""
        with self._lock:
            record = self._records[self._index[record_id]]
            record.update(json_safe(fields))
            self._write()
            return dict(record)

    # --- reading ------------------------------------------------------------------------------------------------

    def records(self) -> List[Dict[str, Any]]:
        """Copies of every record, oldest first."""
        with self._lock:
            return [dict(r) for r in self._records]

    def find(self, record_id: str) -> Optional[Dict[str, Any]]:
        """A copy of one record, or None."""
        with self._lock:
            index = self._index.get(record_id)
            return None if index is None else dict(self._records[index])

    def batch(self, batch_id: str) -> List[Dict[str, Any]]:
        """Copies of one batch's records, in submission order."""
        with self._lock:
            return [dict(r) for r in self._records if r.get("batch") == batch_id]

    # --- uploaded workbooks -------------------------------------------------------------------------------------

    def upload_path(self, batch_id: str) -> Path:
        """Where an uploaded workbook of ``batch_id`` is kept."""
        if not _BATCH_ID.match(batch_id):
            raise ValidationError(f"bad batch id {batch_id!r}")
        return self.path.with_name(self.path.stem + "_uploads") / f"{batch_id}.xlsx"

    def save_upload(self, batch_id: str, data: bytes) -> Optional[str]:
        """Keep an uploaded workbook; returns an error text when it could not be written (the batch still runs)."""
        target = self.upload_path(batch_id)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, target)
            return None
        except OSError as exc:
            return f"uploaded workbook not kept: {exc}"

    def load_upload(self, batch_id: str) -> Optional[bytes]:
        """An uploaded workbook's bytes, or None."""
        try:
            return self.upload_path(batch_id).read_bytes()
        except (OSError, ValidationError):
            return None
