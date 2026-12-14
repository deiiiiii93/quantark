"""The workstation server: standard-library HTTP, one Server-Sent Events stream per tab, and a local guard.

Endpoints: ``GET /`` the page; ``GET /stream?tab=<id>`` snapshots as SSE; ``POST /view`` a tab's view; ``POST /price``
a manual price (``ManualFeed`` only); ``POST /action`` a screen action (``Screen.act``: a side effect such as booking a
fill); ``GET /panel/<screen>/<path>`` a screen's standalone HTML panel; ``POST /upload/<screen>?name=<file>`` a file's
raw bytes for ``Screen.upload`` (at most 8 MiB); ``GET /download/<screen>/<path>`` a file from ``Screen.download``.

Local guard: it binds to 127.0.0.1 by default. Every request must carry a ``Host`` naming the bound address (so a
rebinding DNS name cannot read the page, which carries the token), and every POST and every download must carry the
per-start token in ``X-Workstation-Token`` (the page fetches downloads, so the token never enters a URL).
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from typing import Any, Callable, Dict, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

from quantark.util.exceptions import ValidationError
from quantark.workstation.feed import ManualFeed, as_feed, feed_source
from quantark.workstation.hub import Hub, encode_message, jsonable
from quantark.workstation.page import render_page
from quantark.workstation.prices import PriceBoard
from quantark.workstation.screen import Screen, ScreenContext

__all__ = ["WorkstationHandle", "serve"]

_SCREEN_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")
_MAX_BODY = 64 * 1024
_MAX_UPLOAD = 8 * 1024 * 1024
_TICK = 0.05                    # how often the hub is pumped
_KEEPALIVE = 15.0               # SSE comment line on an idle stream
PAGE_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
               "frame-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
PANEL_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'self'")


def _system_clock() -> datetime:
    return datetime.now(timezone.utc).astimezone()


class _Workstation:
    """Everything one running server owns."""

    def __init__(self, screens: Sequence[Screen], feed: Any, host: str, port: int, clock: Callable[[], datetime],
                 poll_interval: float, stale_after: float, simulated_clock: bool = False) -> None:
        if not screens:
            raise ValidationError("a workstation needs at least one screen")
        for screen in screens:
            if not isinstance(screen, Screen) or not isinstance(screen.name, str) or not _SCREEN_NAME.match(screen.name):
                raise ValidationError(f"a screen name is lower-case letters, digits and '-', got {screen!r}")
        self.feed = as_feed(feed)
        self.manual = isinstance(self.feed, ManualFeed)
        self.simulated_clock = bool(simulated_clock)
        self.clock = clock
        self.poll_interval = float(poll_interval)
        self.board = PriceBoard(stale_after=stale_after)
        self.hub = Hub(screens, self.board, clock, feed_extra={"manual": self.manual, "source": feed_source(self.feed),
                                                               "simulated_clock": bool(simulated_clock)})
        self.token = secrets.token_urlsafe(24)
        self.stopping = threading.Event()
        self._serving = False
        self._poll_lock = threading.Lock()
        self._last_prices: Optional[Dict[str, float]] = None
        self._streams: Dict[str, int] = {}
        self._stream_ids = count(1)
        self._streams_lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), _handler_for(self))
        self.httpd.daemon_threads = True
        self.httpd.block_on_close = False
        address = self.httpd.server_address
        self.host, self.port = str(address[0]), int(address[1])
        self.allowed_hosts = {f"{self.host}:{self.port}"}
        if self.host == "127.0.0.1":
            self.allowed_hosts.add(f"localhost:{self.port}")
        self.page = render_page(self.hub.screens, token=self.token, manual=self.manual)
        self.threads = [threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.1},
                                         name="workstation-http", daemon=True),
                        threading.Thread(target=self._poll_loop, name="workstation-feed", daemon=True),
                        threading.Thread(target=self._pump_loop, name="workstation-pump", daemon=True)]

    # --- background work ----------------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the screens, take a first poll and start the threads; on any failure, release everything."""
        try:
            context = ScreenContext(clock=self.clock, notify=self.hub.mark_all_dirty,
                                    feed_source=feed_source(self.feed), simulated_clock=self.simulated_clock)
            for screen in self.hub.screens:
                screen.start(context)
            self._guarded("feed", self.poll_once)
            for thread in self.threads:
                thread.start()
            self._serving = True
        except BaseException:
            self.close()
            raise

    def poll_once(self) -> None:
        """Poll the feed once: prices to the board, a failure as the feed's error."""
        with self._poll_lock:
            now = self.clock()
            try:
                prices = dict(self.feed.poll())
            except Exception as exc:                       # any feed failure is shown, never fatal
                self.board.fail(f"{type(exc).__name__}: {exc}", now)
                return
            self.board.update(prices, now)
            if prices != self._last_prices:
                self._last_prices = prices
                self.hub.prices_changed()

    def _guarded(self, key: str, step: Callable[[], Any]) -> None:
        """One iteration of a background loop: a failure becomes a shell alert, and the loop keeps running."""
        try:
            step()
            self.hub.report_fault(key, None)
        except Exception as exc:
            self.hub.report_fault(key, f"{key} loop failed: {type(exc).__name__}: {exc}")

    def _poll_loop(self) -> None:
        while not self.stopping.wait(self.poll_interval):
            self._guarded("feed", self.poll_once)

    def _pump_loop(self) -> None:
        while not self.stopping.wait(_TICK):
            self._guarded("pump", self.hub.pump)

    def close(self) -> None:
        if self.stopping.is_set():
            return
        self.stopping.set()
        if self._serving:
            self.httpd.shutdown()
        self.httpd.server_close()
        with self._streams_lock:
            tabs = list(self._streams)
        for tab in tabs:
            self.hub.close_tab(tab)                        # wakes every stream writer
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=5)
        for screen in self.hub.screens:
            try:
                screen.stop()
            except Exception:                              # one screen's stop must not keep the others running
                pass

    # --- streams ------------------------------------------------------------------------------------------------
    # Lock order: ``_streams_lock`` first, then the hub's own lock (inside ``open_tab`` / ``close_tab``).

    def claim_stream(self, tab: str) -> int:
        """Open ``tab`` and make this stream its owner, atomically with respect to a release."""
        with self._streams_lock:
            self.hub.open_tab(tab)
            ident = next(self._stream_ids)
            self._streams[tab] = ident
            return ident

    def release_stream(self, tab: str, ident: int) -> None:
        """Close the tab only if no newer stream (a reconnect) has claimed it."""
        with self._streams_lock:
            if self._streams.get(tab) != ident:
                return
            del self._streams[tab]
            self.hub.close_tab(tab)


def _handler_for(ws: _Workstation):
    class Handler(BaseHTTPRequestHandler):
        server_version = "QuantArkWorkstation/1"

        def log_message(self, format: str, *args: Any) -> None:     # quiet: the trader's terminal is not a log
            return

        # --- plumbing -----------------------------------------------------------------------------------------

        def _send(self, status: int, body: bytes = b"", content_type: str = "application/json; charset=utf-8",
                  policy: Optional[str] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if policy:
                self.send_header("Content-Security-Policy", policy)
            self.end_headers()
            if body and self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, payload: Dict[str, Any]) -> None:
            self._send(status, encode_message(payload).encode("utf-8"))

        def _host_ok(self) -> bool:
            if self.headers.get("Host") in ws.allowed_hosts:
                return True
            self._json(403, {"error": "forbidden host"})
            return False

        def _token_ok(self) -> bool:
            given = self.headers.get("X-Workstation-Token")
            # headers arrive decoded as latin-1; compare bytes so any byte fails closed with a 403
            if given is None or not secrets.compare_digest(given.encode("latin-1", "replace"),
                                                           ws.token.encode("ascii")):
                self._json(403, {"error": "missing or wrong token"})
                return False
            return True

        def _body(self) -> Optional[Dict[str, Any]]:
            if not self._token_ok():
                return None
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > _MAX_BODY:
                self._json(400, {"error": "a JSON body of at most 64 KiB is required"})
                return None
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = None
            if not isinstance(body, dict):
                self._json(400, {"error": "the body must be a JSON object"})
                return None
            return body

        # --- routes -------------------------------------------------------------------------------------------

        def do_GET(self) -> None:
            if not self._host_ok():
                return
            parts = urlsplit(self.path)
            if parts.path == "/":
                self._send(200, ws.page.encode("utf-8"), "text/html; charset=utf-8", PAGE_POLICY)
            elif parts.path == "/stream":
                self._stream(parse_qs(parts.query).get("tab", [""])[0])
            elif parts.path.startswith("/panel/"):
                self._panel(parts.path[len("/panel/"):], parts.query)
            elif parts.path.startswith("/download/"):
                self._download(parts.path[len("/download/"):], parts.query)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._host_ok():
                return
            parts = urlsplit(self.path)
            path = parts.path
            if path.startswith("/upload/"):
                self._upload(path[len("/upload/"):], parts.query)
                return
            if path == "/price" and not ws.manual:
                self._json(404, {"error": "this feed takes no manual prices"})
                return
            if path not in ("/view", "/price", "/action"):
                self._json(404, {"error": "not found"})
                return
            body = self._body()
            if body is None:
                return
            try:
                if path == "/action":
                    try:
                        ws.hub.screen(body.get("screen"))
                    except ValidationError:
                        self._json(404, {"error": "no such screen"})
                        return
                    result = ws.hub.act(body.get("screen"), body.get("action"), body.get("payload"), ws.hub.clock())
                    self._json(200, {"result": jsonable(result)})
                elif path == "/view":
                    view = ws.hub.set_view(body.get("tab"), body.get("screen"), body.get("view"))
                    self._json(200, {"view": view})
                else:
                    ws.feed.set(body.get("name"), body.get("price"))
                    ws.poll_once()
                    self._send(204)
            except ValidationError as exc:
                self._json(400, {"error": str(exc)})

        def _upload(self, screen_name: str, query: str) -> None:
            if not self._token_ok():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > _MAX_UPLOAD:
                self.close_connection = True              # the body is never read: drop the connection after
                self._json(400, {"error": f"a file of 1 byte to {_MAX_UPLOAD // (1024 * 1024)} MiB is required"})
                return
            data = self.rfile.read(length)
            screen_name = unquote(screen_name)
            try:
                ws.hub.screen(screen_name)
            except ValidationError:
                self._json(404, {"error": "no such screen"})
                return
            name = parse_qs(query).get("name", [""])[0]
            try:
                result = ws.hub.upload(screen_name, name, data, ws.hub.clock())
            except ValidationError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, {"result": jsonable(result)})

        def _download(self, rest: str, query: str) -> None:
            if not self._token_ok():
                return
            screen_name, _, path = rest.partition("/")
            path = unquote(path)
            found = None
            if path and ".." not in path.split("/") and not path.startswith("/"):
                try:
                    screen = ws.hub.screen(unquote(screen_name))
                    found = screen.download(path, {k: v[0] for k, v in parse_qs(query).items()})
                except ValidationError:
                    found = None
            if found is None:
                self._json(404, {"error": "no such file"})
                return
            filename, content_type, data = found
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(filename)).strip("._") or "download"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Disposition", f'attachment; filename="{safe}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def _panel(self, rest: str, query: str) -> None:
            screen_name, _, path = rest.partition("/")
            try:
                screen = ws.hub.screen(unquote(screen_name))
                html = screen.panel(unquote(path), {k: v[0] for k, v in parse_qs(query).items()})
            except ValidationError:
                html = None
            if html is None:
                self._json(404, {"error": "no such panel"})
                return
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8", PANEL_POLICY)

        def _stream(self, tab: str) -> None:
            try:
                ident = ws.claim_stream(tab)
            except ValidationError as exc:
                self._json(400, {"error": str(exc)})
                return
            seq, idle = 0, 0.0
            try:                                            # from the claim on, every exit releases the tab
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(b"retry: 1000\n\n")
                self.wfile.flush()
                while not ws.stopping.is_set():
                    got = ws.hub.next_frame(tab, seq, timeout=0.5)
                    if got is None:
                        idle += 0.5
                        if idle >= _KEEPALIVE:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            idle = 0.0
                        continue
                    seq, text = got
                    idle = 0.0
                    frame = f"event: snapshot\nid: {seq}\ndata: {text}\n\n"
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ValidationError, OSError):
                pass                                        # the page went away, or the tab was closed
            finally:
                ws.release_stream(tab, ident)
                self.close_connection = True

    return Handler


class WorkstationHandle:
    """A running workstation: ``.url`` to open, ``.token`` for scripted POSTs, ``.close()`` to stop."""

    def __init__(self, ws: _Workstation) -> None:
        self._ws = ws

    @property
    def url(self) -> str:
        """The page's address."""
        return f"http://{self._ws.host}:{self._ws.port}/"

    @property
    def host(self) -> str:
        """The bound host."""
        return self._ws.host

    @property
    def port(self) -> int:
        """The bound port."""
        return self._ws.port

    @property
    def token(self) -> str:
        """The per-start POST token."""
        return self._ws.token

    @property
    def hub(self) -> Hub:
        """The session hub (views and messages)."""
        return self._ws.hub

    @property
    def board(self) -> PriceBoard:
        """The shared price board."""
        return self._ws.board

    def close(self) -> None:
        """Stop the server, the feed and pump threads, open streams and the screens. Idempotent."""
        self._ws.close()

    def __enter__(self) -> "WorkstationHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def serve(screens: Sequence[Screen], feed: Any, *, host: str = "127.0.0.1", port: int = 0,
          clock: Optional[Callable[[], datetime]] = None, open_browser: bool = False, poll_interval: float = 1.0,
          stale_after: float = 15.0, simulated_clock: Optional[bool] = None) -> WorkstationHandle:
    """Start a workstation serving ``screens`` with prices from ``feed``; returns a running handle.

    Args:
        screens: the screens, first one shown first. Names are lower-case letters, digits and '-'.
        feed: an object with ``poll() -> {name: price}``, or a plain function returning that mapping.
        host: the address to bind. Anything but 127.0.0.1 exposes the page beyond this machine: pass it on purpose.
        port: 0 picks a free port (see ``handle.port``).
        clock: returns the current aware datetime; default the system clock. Demos and tests pass their own, since a
            grid is only valid inside its own horizon.
        open_browser: open the page in the default browser.
        poll_interval: seconds between feed polls.
        stale_after: seconds after which an unrefreshed price is shown stale.
        simulated_clock: the page's bar says SIM CLOCK when True. Default: True whenever ``clock`` is given (a demo
            or test clock); pass False for a custom clock that tells the real time.

    The bar also names the feed's source (``feed.source``: live, manual or replay), so replayed or typed prices
    never read as a live feed.

    Raises:
        ValidationError: no screens, a bad screen name, a feed that is neither an object with ``poll`` nor callable,
            or a feed ``source`` that is not live, manual or replay.
    """
    simulated = clock is not None if simulated_clock is None else bool(simulated_clock)
    ws = _Workstation(screens, feed, host, port, clock or _system_clock, poll_interval, stale_after, simulated)
    ws.start()
    handle = WorkstationHandle(ws)
    if open_browser:
        webbrowser.open(handle.url)
    return handle
