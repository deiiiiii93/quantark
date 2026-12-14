"""The RFQ worker: one background thread that solves queued RFQs in order, one at a time.

Engines are not shared across threads and a solve is CPU-bound, so one thread is enough; the request threads and the
hub never wait on a solve.
"""
from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Optional, Tuple

__all__ = ["RFQWorker"]

_STOP = object()


class RFQWorker:
    """Runs ``job(record_id, payload)`` for each queued item on one daemon thread.

    ``job`` must not raise (the screen turns every failure into a failed record); if it does, the error goes to
    ``on_crash`` and the worker carries on with the next item.
    """

    def __init__(self, job: Callable[[str, Any], None], *, on_crash: Optional[Callable[[str, BaseException], None]] = None,
                 name: str = "rfq-worker") -> None:
        self._job = job
        self._on_crash = on_crash
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._name = name
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._current: Optional[str] = None

    def start(self) -> None:
        """Start the thread (idempotent)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopping.clear()
            self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Ask the thread to stop after the current item; items still queued are dropped (their records stay
        queued, and read back as interrupted on the next start)."""
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is None:
            return
        self._stopping.set()
        while True:                                       # drop what is queued: it reads back as interrupted
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(_STOP)
        thread.join(timeout)

    def submit(self, record_id: str, payload: Any) -> None:
        """Queue one item."""
        self._queue.put((record_id, payload))

    @property
    def current(self) -> Optional[str]:
        """The record being solved now, or None."""
        return self._current

    @property
    def pending(self) -> int:
        """Items waiting (not counting the current one)."""
        return self._queue.qsize()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP or self._stopping.is_set():
                return
            record_id, payload = item  # type: Tuple[str, Any]
            self._current = record_id
            try:
                self._job(record_id, payload)
            except BaseException as exc:                  # a bug in the job: report and keep serving
                if self._on_crash is not None:
                    self._on_crash(record_id, exc)
            finally:
                self._current = None
