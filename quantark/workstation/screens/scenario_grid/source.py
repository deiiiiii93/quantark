"""Where the scenario-grid screen's book comes from.

A book source has one method, ``current() -> (book, version)``; the version changes whenever the book does. This
version ships one source, ``ArtifactWatcher``, which follows a saved artifact file. A rebuild hook would be a second
implementation of the same protocol.

``save_scenario_grid`` writes a temp file and renames it over the target (atomic), but a writer outside this
library may still write in place, so a change is loaded only once the file's (modification time, size) is the
same on two consecutive polls. The new book is loaded off to the side and swapped
in whole; if it fails to load, the old book stays, the error is kept for an alert, and the file is tried again on
the next poll (a failed signature is never marked as consumed).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, List, Optional, Protocol, Tuple, Union

from quantark.util.exceptions import ValidationError

__all__ = ["ArtifactWatcher", "BookSource"]


class BookSource(Protocol):
    """The screen's view of a book provider."""

    def current(self) -> Tuple[Any, int]:
        """The current ``ScenarioGridBook`` and its version."""


def _default_loader(path: Path):
    from quantark.execution.scenario_grid import load_scenario_grid

    return load_scenario_grid(path)


class ArtifactWatcher:
    """A ``BookSource`` following a saved scenario-grid artifact.

    Args:
        path: the artifact file (``.npz``).
        interval: seconds between checks of the file once ``start`` runs.
        loader: reads a book from a path; default ``load_scenario_grid``.

    Raises:
        ValidationError: the first load fails (a workstation with no grid has nothing to show).
    """

    def __init__(self, path: Union[str, Path], *, interval: float = 2.0,
                 loader: Optional[Callable[[Path], Any]] = None) -> None:
        self.path = Path(path)
        self.interval = float(interval)
        self._loader = loader or _default_loader
        self._lock = threading.Lock()
        self._error: Optional[str] = None
        self._pending: Optional[Tuple[int, int]] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._listeners: List[Callable[[], None]] = []
        signature = self._signature()
        if signature is None:
            raise ValidationError(f"scenario-grid artifact not found: {self.path}")
        try:
            self._book = self._loader(self.path)
        except Exception as exc:
            raise ValidationError(f"scenario-grid artifact {self.path} failed to load: {exc}") from exc
        self._loaded = signature
        self._version = 1

    def _signature(self) -> Optional[Tuple[int, int]]:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def current(self) -> Tuple[Any, int]:
        """The current book and its version (1 for the first load, +1 per swap)."""
        with self._lock:
            return self._book, self._version

    @property
    def error(self) -> Optional[str]:
        """Why the file on disk is not the book being shown, or None."""
        with self._lock:
            return self._error

    def poll_once(self) -> bool:
        """Check the file once; returns True if a new book was swapped in."""
        signature = self._signature()
        if signature is None:
            with self._lock:
                self._error = f"artifact missing: {self.path} (still showing the last grid loaded)"
            self._pending = None
            return False
        if signature == self._loaded:
            with self._lock:
                self._error = None
            return False
        if signature != self._pending:
            self._pending = signature                       # first sighting: wait until it stops changing
            return False
        try:
            book = self._loader(self.path)
        except Exception as exc:                            # kept for the alert; retried next poll
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
            return False
        with self._lock:
            self._book, self._version, self._error = book, self._version + 1, None
            self._loaded = signature
        self._pending = None
        for listener in list(self._listeners):
            listener()
        return True

    def start(self, on_change: Callable[[], None]) -> None:
        """Poll the file every ``interval`` seconds in a background thread; ``on_change`` runs after each swap.

        Idempotent: several screens may share one watcher (one load of the artifact). A second ``start`` adds its
        ``on_change`` (once) and keeps the running thread.
        """
        if on_change not in self._listeners:
            self._listeners.append(on_change)
        if self._thread is not None:
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.wait(self.interval):
                try:
                    self.poll_once()
                except Exception as exc:                    # the watcher must outlive any one bad poll
                    with self._lock:
                        self._error = f"{type(exc).__name__}: {exc}"

        self._thread = threading.Thread(target=loop, name="workstation-artifact", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop polling."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
