"""Pending-update marker: a saved grid's sidecar ``<artifact>.pending.json``.

``update_scenario_grid_file`` solves new trades for tens of seconds before it can save. Until then every reader of
the artifact sees the book before the booking, and a hedge sized on it leaves the booking out. The writer says so:
it writes this marker before its first solve, refreshes it as each solve starts and on a heartbeat, and removes it
once the patched grid is saved. An update that raises leaves the marker in state ``failed`` with the error, until a
later update of the same artifact succeeds, the artifact is saved over (a rebuild), or someone deletes the file.

Readers (the screens of ``quantark-workstation``) alert while a marker exists: ``pending`` (an update is being solved),
``failed``, or stalled (``pending`` with a heartbeat older than the reader's limit: the writer died or hangs).
Times ``started`` and ``heartbeat`` are wall-clock epoch seconds of the writer's machine; ``at`` is the update
instant (book time).

JSON and the standard library only: readers import no engine.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

__all__ = ["PENDING_SUFFIX", "PendingUpdate", "clear_pending", "pending_path", "read_pending", "write_pending"]

PENDING_SUFFIX = ".pending.json"
STATES = ("pending", "failed")


@dataclass(frozen=True)
class PendingUpdate:
    """An update of a saved grid in progress (``pending``) or that raised (``failed``).

    ``underlyings`` are the grids the update changes (empty when it failed before knowing); ``total`` the solves it
    needs (None before it knows), ``done`` how many finished, ``solving`` what is being solved now (a position id,
    or ``"<underlying> (new grid)"``).
    """

    state: str
    at: Optional[datetime]
    started: float
    heartbeat: float
    pid: int
    host: str
    underlyings: Tuple[str, ...] = ()
    total: Optional[int] = None
    done: int = 0
    solving: Optional[str] = None
    error: Optional[str] = None
    label: Optional[str] = None

    def stalled(self, now: float, *, after: float) -> bool:
        """A pending update whose heartbeat is older than ``after`` seconds at wall-clock ``now``."""
        return self.state == "pending" and now - self.heartbeat > after


def pending_path(artifact: Union[str, Path]) -> Path:
    """The marker beside ``artifact``."""
    artifact = Path(artifact)
    return artifact.with_name(artifact.name + PENDING_SUFFIX)


def write_pending(artifact: Union[str, Path], marker: PendingUpdate) -> Path:
    """Write ``marker`` beside ``artifact`` atomically (a temp file renamed over it)."""
    if marker.state not in STATES:
        raise ValueError(f"marker state must be one of {STATES}, got {marker.state!r}")
    path = pending_path(artifact)
    raw = asdict(marker)
    raw["at"] = None if marker.at is None else marker.at.isoformat()
    raw["underlyings"] = list(marker.underlyings)
    handle = tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False,
                                         encoding="utf-8")
    try:
        with handle:
            json.dump(raw, handle)
        os.chmod(handle.name, 0o644)
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass
        raise
    return path


def read_pending(artifact: Union[str, Path]) -> Optional[PendingUpdate]:
    """The marker beside ``artifact``, None without one. A marker that cannot be read is a ``failed`` update: a
    reader must not take a broken marker for no marker."""
    path = pending_path(artifact)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        raw = json.loads(text)
        return PendingUpdate(
            state=str(raw["state"]), at=None if raw.get("at") is None else datetime.fromisoformat(raw["at"]),
            started=float(raw["started"]), heartbeat=float(raw["heartbeat"]), pid=int(raw["pid"]),
            host=str(raw["host"]), underlyings=tuple(str(u) for u in raw.get("underlyings") or ()),
            total=None if raw.get("total") is None else int(raw["total"]), done=int(raw.get("done", 0)),
            solving=raw.get("solving"), error=raw.get("error"), label=raw.get("label"))
    except (ValueError, KeyError, TypeError) as exc:
        return PendingUpdate(state="failed", at=None, started=0.0, heartbeat=0.0, pid=0, host="",
                             error=f"unreadable pending marker {path.name}: {type(exc).__name__}: {exc}")


def clear_pending(artifact: Union[str, Path]) -> None:
    """Remove the marker beside ``artifact`` (no error when there is none)."""
    try:
        pending_path(artifact).unlink()
    except FileNotFoundError:
        pass
