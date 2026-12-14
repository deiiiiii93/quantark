"""The session hub: one view per open tab, and the messages pushed to it.

The hub owns no sockets. The server calls ``pump()`` on a short tick; a tab whose data may have changed is marked
dirty and receives a fresh message as soon as its throttle window allows. Pushes are coalesced, never dropped: a
dirty tab stays dirty until a message is actually delivered, so the latest state always arrives within one window
of the last change (trailing edge). Every tab is also refreshed once per ``refresh_interval``, which covers the
clock while on NOW, prices ageing into stale and the grid's age without a special case each.
"""
from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from quantark.util.exceptions import ValidationError
from quantark.workstation.prices import PriceBoard
from quantark.workstation.screen import Alert, Screen

__all__ = ["Hub", "encode_message", "jsonable"]

_TAB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def jsonable(value: Any) -> Any:
    """``value`` with NaN/inf as None, datetimes as ISO text, tuples as lists, mapping keys as text."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item):      # numpy scalar
        return jsonable(value.item())
    return value


def encode_message(message: Mapping[str, Any]) -> str:
    """Strict JSON (no NaN) with ``<``, ``>`` and ``&`` escaped, so it is inert inside HTML and an SSE frame."""
    text = json.dumps(jsonable(message), allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    return (text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


@dataclass
class _Tab:
    screen: str
    view: Dict[str, Any]
    dirty: bool = True
    generation: int = 0            # bumped by every mark; a send clears ``dirty`` only if no mark came meanwhile
    last_sent: Optional[float] = None
    seq: int = 0
    message: Optional[Dict[str, Any]] = None
    text: str = ""                 # the message, encoded once
    closed: bool = False

    def mark(self) -> None:
        self.dirty = True
        self.generation += 1


@dataclass
class _Seen:
    versions: Dict[str, int] = field(default_factory=dict)
    signature: Any = None


class Hub:
    """Per-tab views and their snapshot messages, shared prices and alerts.

    Args:
        screens: the registered screens; the first is a new tab's screen.
        board: the shared ``PriceBoard``.
        clock: returns the current aware datetime.
        min_interval: least seconds between two pushes to one tab (0.25: at most four a second).
        refresh_interval: a tab is refreshed at least this often with no change at all.
        max_tabs: open tabs allowed at once.
        monotonic: the throttle's clock (tests pass their own).
        feed_extra: extra fields merged into the message's ``feed`` block (the server says if the feed is manual).
    """

    def __init__(self, screens: Sequence[Screen], board: PriceBoard, clock: Callable[[], datetime], *,
                 min_interval: float = 0.25, refresh_interval: float = 1.0, max_tabs: int = 64,
                 monotonic: Callable[[], float] = time.monotonic,
                 feed_extra: Optional[Mapping[str, Any]] = None) -> None:
        if not screens:
            raise ValidationError("a workstation needs at least one screen")
        self._screens: Dict[str, Screen] = {}
        for screen in screens:
            if not isinstance(screen, Screen) or not screen.name or screen.name in self._screens:
                raise ValidationError(f"screens must be Screen instances with distinct names, got {screen!r}")
            self._screens[screen.name] = screen
        self._order = [s.name for s in screens]
        self.board = board
        self.clock = clock
        self._min = float(min_interval)
        self._refresh = float(refresh_interval)
        self._max_tabs = int(max_tabs)
        self._mono = monotonic
        self._feed_extra = dict(feed_extra or {})
        self._tabs: Dict[str, _Tab] = {}
        self._cond = threading.Condition()
        self._seen = _Seen()
        self._faults: Dict[str, str] = {}
        self._faults_lock = threading.Lock()

    @property
    def screens(self) -> Tuple[Screen, ...]:
        """The registered screens, in order."""
        return tuple(self._screens[n] for n in self._order)

    def screen(self, name: str) -> Screen:
        """The screen called ``name``; ``ValidationError`` if none is."""
        try:
            return self._screens[name]
        except (KeyError, TypeError):
            raise ValidationError(f"no screen named {name!r}") from None

    # --- tabs ---------------------------------------------------------------------------------------------------

    def open_tab(self, tab_id: Optional[str] = None) -> str:
        """Open (or reopen) a tab with the first screen's default view; returns its id."""
        if tab_id is None:
            tab_id = secrets.token_hex(12)
        if not isinstance(tab_id, str) or not _TAB_ID.match(tab_id):
            raise ValidationError("a tab id is 1-64 letters, digits, '_' or '-'")
        first = self._screens[self._order[0]]
        view = first.validate_view(first.default_view())       # screen code runs outside the hub's lock
        with self._cond:
            tab = self._tabs.get(tab_id)
            if tab is not None and not tab.closed:
                return tab_id
            if len(self._tabs) >= self._max_tabs:
                raise ValidationError(f"too many open tabs (at most {self._max_tabs})")
            self._tabs[tab_id] = _Tab(screen=first.name, view=view)
        return tab_id

    def close_tab(self, tab_id: str) -> None:
        """Forget a tab; a reader waiting on it is woken and sees it closed."""
        with self._cond:
            tab = self._tabs.pop(tab_id, None)
            if tab is not None:
                tab.closed = True
            self._cond.notify_all()

    def set_view(self, tab_id: str, screen: str, view: Any) -> Dict[str, Any]:
        """Validate and store an open tab's view; returns the normalised view.

        Only a stream opens a tab, so a view can never leave behind a tab nobody reads.
        """
        normalised = self.screen(screen).validate_view(view)
        with self._cond:
            tab = self._live(tab_id)
            tab.screen, tab.view = screen, normalised
            tab.mark()
        return normalised

    def act(self, screen: str, action: str, payload: Any, now: datetime) -> Dict[str, Any]:
        """Run a screen action with the shared price board and push that screen's tabs; returns the result.

        Raises:
            ValidationError: unknown screen, a non-string action, a payload that is not an object, or the screen
                refused the action.
        """
        target = self.screen(screen)
        if not isinstance(action, str) or not action:
            raise ValidationError(f"an action is a non-empty string, got {action!r}")
        if not isinstance(payload, Mapping):
            raise ValidationError("an action payload is a JSON object")
        result = target.act(action, payload, self.board, now)       # screen code runs outside the hub's lock
        with self._cond:
            for tab in self._tabs.values():
                if tab.screen == screen:
                    tab.mark()
        return result

    def upload(self, screen: str, name: Any, data: bytes, now: datetime) -> Dict[str, Any]:
        """Hand an uploaded file to a screen and push that screen's tabs; returns the screen's result.

        Raises:
            ValidationError: unknown screen, a name that is not a string, or the screen refused the file.
        """
        target = self.screen(screen)
        if not isinstance(name, str):
            raise ValidationError("an upload has a file name")
        result = target.upload(name, data, self.board, now)          # screen code runs outside the hub's lock
        with self._cond:
            for tab in self._tabs.values():
                if tab.screen == screen:
                    tab.mark()
        return result

    def view_of(self, tab_id: str) -> Tuple[str, Dict[str, Any]]:
        """A tab's ``(screen name, view)``."""
        with self._cond:
            tab = self._live(tab_id)
            return tab.screen, dict(tab.view)

    def _live(self, tab_id: str) -> _Tab:
        tab = self._tabs.get(tab_id) if isinstance(tab_id, str) else None
        if tab is None or tab.closed:
            raise ValidationError(f"no open tab {tab_id!r}")
        return tab

    # --- triggers -----------------------------------------------------------------------------------------------

    def prices_changed(self) -> None:
        """Mark every tab dirty: the next pump pushes as soon as each throttle allows."""
        self.mark_all_dirty()

    def mark_all_dirty(self) -> None:
        """Mark every tab dirty."""
        with self._cond:
            for tab in self._tabs.values():
                tab.mark()

    def report_fault(self, key: str, text: Optional[str]) -> None:
        """Raise (``text``) or clear (None) a shell fault, shown as an error alert: a background loop that failed."""
        with self._faults_lock:
            if text is None:
                self._faults.pop(key, None)
            else:
                self._faults[key] = text

    # --- pushing ------------------------------------------------------------------------------------------------

    def alerts(self, now: datetime) -> List[Dict[str, str]]:
        """Every screen's current alerts, most severe first, as JSON-ready dicts."""
        out = []
        for name in self._order:
            try:
                raised = self._screens[name].alerts(self.board, now)
            except Exception as exc:                          # a broken screen must not silence the others
                raised = [Alert(f"{name}:alerts", "error", f"alerts failed: {exc}")]
            out.extend((alert, name) for alert in raised)
        with self._faults_lock:
            out.extend((Alert(f"shell:{key}", "error", text), "shell") for key, text in sorted(self._faults.items()))
        out.sort(key=lambda pair: pair[0])
        return [{"key": a.key, "severity": a.severity, "text": a.text, "screen": name} for a, name in out]

    def _feed(self, now: datetime) -> Dict[str, Any]:
        status = dict(self.board.feed_status(now))
        status.update(self._feed_extra)
        return status

    def pump(self) -> int:
        """Deliver a message to every tab that is due; returns how many were delivered."""
        now = self.clock()
        mono = self._mono()
        versions = {}
        for name in self._order:
            try:
                versions[name] = self._screens[name].version()
                self.report_fault(f"{name}:version", None)
            except Exception as exc:                          # shown as an alert; the pump keeps running
                versions[name] = -1
                self.report_fault(f"{name}:version", f"screen {name}: version failed: {exc}")
        alerts = self.alerts(now)
        feed = self._feed(now)
        signature = (alerts, feed)
        with self._cond:
            changed = versions != self._seen.versions or signature != self._seen.signature
            self._seen.versions, self._seen.signature = versions, signature
            due = []
            for tab_id, tab in self._tabs.items():
                elapsed = None if tab.last_sent is None else mono - tab.last_sent
                if changed or (elapsed is not None and elapsed >= self._refresh):
                    tab.mark()
                if tab.dirty and (elapsed is None or elapsed >= self._min):
                    due.append((tab_id, tab.screen, dict(tab.view), tab.generation))
        sent = 0
        for tab_id, screen_name, view, generation in due:
            message, text = self._message(screen_name, view, now, versions[screen_name], alerts, feed)
            with self._cond:
                tab = self._tabs.get(tab_id)
                if tab is None or tab.closed:
                    continue
                if tab.view != view or tab.screen != screen_name:
                    continue                                  # changed meanwhile: stays dirty, next pump sends
                tab.message, tab.text, tab.seq, tab.last_sent = message, text, tab.seq + 1, mono
                tab.dirty = tab.generation != generation      # a mark during the build is not lost
                sent += 1
                self._cond.notify_all()
        return sent

    def _message(self, screen_name: str, view: Dict[str, Any], now: datetime, version: int,
                 alerts: List[Dict[str, str]], feed: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        """The message and its encoded text; a snapshot that fails, or cannot be encoded, becomes an error field."""
        screen = self._screens[screen_name]
        message: Dict[str, Any] = {
            "screen": screen_name, "view": view, "data": None, "alerts": alerts, "feed": feed,
            "now": now.isoformat(), "version": version,
            "screens": [{"name": s.name, "mnemonic": s.mnemonic} for s in self.screens],
        }
        try:
            message["data"] = jsonable(screen.snapshot(self.board, view, now))
            return message, encode_message(message)
        except Exception as exc:                              # shown on the page; the stream keeps going
            message["data"] = None
            message["error"] = f"{type(exc).__name__}: {exc}"
            return message, encode_message(message)

    def next_message(self, tab_id: str, after_seq: int, timeout: Optional[float]) -> Optional[Tuple[int, Dict]]:
        """Wait up to ``timeout`` seconds for a message newer than ``after_seq``: ``(seq, message)`` or None.

        Only the newest message is kept per tab, so a slow reader skips intermediate states, never the last one.
        Raises ``ValidationError`` if the tab is not (or no longer) open.
        """
        got = self._wait(tab_id, after_seq, timeout)
        return None if got is None else (got[0], got[1])

    def next_frame(self, tab_id: str, after_seq: int, timeout: Optional[float]) -> Optional[Tuple[int, str]]:
        """As ``next_message``, but the message's encoded JSON text (encoded once, when it was built)."""
        got = self._wait(tab_id, after_seq, timeout)
        return None if got is None else (got[0], got[2])

    def _wait(self, tab_id: str, after_seq: int, timeout: Optional[float]) -> Optional[Tuple[int, Dict, str]]:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                tab = self._live(tab_id)
                if tab.seq > after_seq and tab.message is not None:
                    return tab.seq, tab.message, tab.text
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(remaining)
