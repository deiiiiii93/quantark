"""Workstation server (T3) over a real localhost socket, with a stub screen."""
import http.client
import json
import re
import threading
import time

import pytest

from quantark.util.exceptions import ValidationError
from quantark.workstation import Alert, ManualFeed, ReplayFeed, Screen, serve

HOSTILE = '</script><script>alert(1)</script>'


class Stub(Screen):
    name = "stub"
    mnemonic = HOSTILE

    def __init__(self):
        self.raised = []
        self.started = self.stopped = False

    def start(self, context):
        self.started = True

    def stop(self):
        self.stopped = True

    def default_view(self):
        return {"n": 0}

    def validate_view(self, view):
        if not isinstance(view, dict) or not isinstance(view.get("n"), int):
            raise ValidationError("n must be an int")
        return {"n": view["n"]}

    def snapshot(self, prices, view, now):
        quote = prices.quote("X", now)
        return {"n": view["n"], "price": None if quote is None else quote.price}

    def alerts(self, prices, now):
        return list(self.raised)

    def panel(self, path, query):
        if path == "hello":
            return "<!doctype html><title>p</title><p>hello " + query.get("who", "") + "</p>"
        return None

    def script(self):
        return "window.STUB_LOADED = true;"

    def styles(self):
        return ".stub{color:red}"


@pytest.fixture()
def manual():
    stub = Stub()
    feed = ManualFeed({"X": 100.0})
    handle = serve([stub], feed, poll_interval=0.05)
    yield handle, stub
    handle.close()


def _conn(handle):
    return http.client.HTTPConnection("127.0.0.1", handle.port, timeout=5)


def _request(handle, method, path, body=None, *, token=True, host=None):
    conn = _conn(handle)
    headers = {"Host": host or f"127.0.0.1:{handle.port}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if token is True:
        headers["X-Workstation-Token"] = handle.token
    elif isinstance(token, str):
        headers["X-Workstation-Token"] = token
    conn.request(method, path, body=data, headers=headers)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response, payload


class Stream:
    """An SSE reader on its own connection."""

    def __init__(self, handle, tab):
        self.conn = _conn(handle)
        self.conn.request("GET", f"/stream?tab={tab}", headers={"Host": f"127.0.0.1:{handle.port}"})
        self.response = self.conn.getresponse()

    def next(self, predicate=lambda m: True, timeout=5.0):
        deadline = time.monotonic() + timeout
        data = []
        while time.monotonic() < deadline:
            line = self.response.fp.readline().decode()
            if not line:
                break
            line = line.rstrip("\n")
            if line.startswith("data: "):
                data.append(line[6:])
            elif line == "" and data:
                message = json.loads("\n".join(data))
                data = []
                if predicate(message):
                    return message
        raise AssertionError("no matching message")

    def close(self):
        self.conn.close()


def test_page_is_one_document_with_the_token_and_safe_boot_json(manual):
    handle, stub = manual
    response, body = _request(handle, "GET", "/", token=False)
    text = body.decode()
    assert response.status == 200 and response.getheader("Content-Type").startswith("text/html")
    assert "default-src 'none'" in response.getheader("Content-Security-Policy")
    assert text.lower().startswith("<!doctype html>") and text.count("<html") == 1
    boot = re.search(r'<script type="application/json" id="boot">(.*?)</script>', text, re.S).group(1)
    data = json.loads(boot)
    assert data["token"] == handle.token and data["manual"] is True
    assert data["screens"] == [{"name": "stub", "mnemonic": HOSTILE}]
    assert HOSTILE not in text                               # escaped inside the JSON block
    assert "window.STUB_LOADED = true;" in text and ".stub{color:red}" in text
    for banned in ("http://", "https://", "<link", "<script src", "@import", "innerHTML"):
        assert banned not in text, banned
    assert handle.url == f"http://127.0.0.1:{handle.port}/"
    assert stub.started


def test_stream_delivers_after_a_price_change_and_a_view_change(manual):
    handle, _ = manual
    stream = Stream(handle, "tab1")
    first = stream.next()
    assert first["screen"] == "stub" and first["data"]["price"] == 100.0 and first["feed"]["manual"] is True
    assert first["feed"]["source"] == "manual" and first["feed"]["simulated_clock"] is False
    response, _ = _request(handle, "POST", "/price", {"name": "X", "price": 101.5})
    assert response.status == 204
    assert stream.next(lambda m: m["data"]["price"] == 101.5)
    response, body = _request(handle, "POST", "/view", {"tab": "tab1", "screen": "stub", "view": {"n": 4}})
    assert response.status == 200 and json.loads(body)["view"] == {"n": 4}
    assert stream.next(lambda m: m["data"]["n"] == 4)
    stream.close()


def test_two_tabs_keep_their_own_views(manual):
    handle, _ = manual
    a, b = Stream(handle, "a"), Stream(handle, "b")
    a.next(), b.next()
    _request(handle, "POST", "/view", {"tab": "a", "screen": "stub", "view": {"n": 9}})
    assert a.next(lambda m: m["data"]["n"] == 9)
    assert b.next(lambda m: True)["data"]["n"] == 0
    a.close(), b.close()


def test_alerts_appear_in_the_stream_and_clear(manual):
    handle, stub = manual
    stream = Stream(handle, "t")
    stream.next()
    stub.raised = [Alert("x", "warn", "<b>careful</b>")]
    message = stream.next(lambda m: m["alerts"])
    assert message["alerts"][0]["text"] == "<b>careful</b>"     # data, drawn with textContent by the page
    stub.raised = []
    assert stream.next(lambda m: not m["alerts"])
    stream.close()


@pytest.mark.parametrize("token", [False, "wrong"])
def test_post_without_the_token_is_refused(manual, token):
    handle, _ = manual
    response, _ = _request(handle, "POST", "/view", {"tab": "a", "screen": "stub", "view": {"n": 1}}, token=token)
    assert response.status == 403


@pytest.mark.parametrize("method,path", [("GET", "/"), ("GET", "/stream?tab=x"), ("GET", "/panel/stub/hello"),
                                         ("POST", "/price")])
def test_a_foreign_host_is_refused_on_every_request(manual, method, path):
    handle, _ = manual
    body = {"name": "X", "price": 1.0} if method == "POST" else None
    response, _ = _request(handle, method, path, body, host=f"evil.example:{handle.port}")
    assert response.status == 403


def test_localhost_name_is_accepted_for_a_loopback_bind(manual):
    handle, _ = manual
    response, _ = _request(handle, "GET", "/", token=False, host=f"localhost:{handle.port}")
    assert response.status == 200


def test_a_view_for_a_missing_or_unknown_tab_is_400_and_opens_nothing(manual):
    handle, _ = manual
    for body in ({"screen": "stub", "view": {"n": 1}}, {"tab": "never-streamed", "screen": "stub", "view": {"n": 1}},
                 {"tab": ["not", "hashable"], "screen": "stub", "view": {"n": 1}}):
        response, _ = _request(handle, "POST", "/view", body)
        assert response.status == 400
    with pytest.raises(ValidationError):
        handle.hub.view_of("never-streamed")


def test_a_non_ascii_token_is_403_not_a_reset(manual):
    handle, _ = manual
    conn = _conn(handle)
    conn.putrequest("POST", "/view", skip_host=True)
    conn.putheader("Host", f"127.0.0.1:{handle.port}")
    conn.putheader("X-Workstation-Token", b"\xff\xfe")
    conn.putheader("Content-Type", "application/json")
    body = b'{"tab": "a", "screen": "stub", "view": {"n": 1}}'
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    assert conn.getresponse().status == 403
    conn.close()


def test_bad_view_and_bad_price_are_400(manual):
    handle, _ = manual
    response, body = _request(handle, "POST", "/view", {"tab": "a", "screen": "stub", "view": {"n": "x"}})
    assert response.status == 400 and "n must be an int" in json.loads(body)["error"]
    response, _ = _request(handle, "POST", "/price", {"name": "X", "price": -3})
    assert response.status == 400
    response, _ = _request(handle, "POST", "/view", None)
    assert response.status == 400


def test_price_endpoint_is_404_for_a_feed_that_is_not_manual():
    handle = serve([Stub()], ReplayFeed({"X": [1.0, 2.0]}), poll_interval=0.05)
    try:
        response, _ = _request(handle, "POST", "/price", {"name": "X", "price": 2.0})
        assert response.status == 404
    finally:
        handle.close()


def test_panels_are_served_with_their_own_policy_and_unknown_is_404(manual):
    handle, _ = manual
    response, body = _request(handle, "GET", "/panel/stub/hello?who=desk", token=False)
    assert response.status == 200 and b"hello desk" in body
    assert "default-src 'none'" in response.getheader("Content-Security-Policy")
    for path in ("/panel/stub/nope", "/panel/other/hello", "/nothing"):
        response, _ = _request(handle, "GET", path, token=False)
        assert response.status == 404, path


def test_a_failing_feed_is_reported_and_prices_are_kept():
    calls = {"n": 0}

    def feed():
        calls["n"] += 1
        if calls["n"] > 2:
            raise ConnectionError("down")
        return {"X": 100.0}

    handle = serve([Stub()], feed, poll_interval=0.05)
    try:
        stream = Stream(handle, "t")
        message = stream.next(lambda m: m["feed"]["ok"] is False)
        assert "down" in message["feed"]["error"] and message["data"]["price"] == 100.0
        stream.close()
    finally:
        handle.close()


def test_close_stops_threads_screens_and_open_streams():
    stub = Stub()
    before = set(threading.enumerate())
    handle = serve([stub], ManualFeed({"X": 1.0}), poll_interval=0.05)
    stream = Stream(handle, "t")
    stream.next()
    handle.close()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and set(threading.enumerate()) - before:
        time.sleep(0.05)
    assert not (set(threading.enumerate()) - before)
    assert stub.stopped
    stream.close()


def test_serve_checks_its_arguments():
    with pytest.raises(ValidationError):
        serve([], ManualFeed())
    with pytest.raises(ValidationError):
        serve([Stub()], object())
    bad = Stub()
    bad.name = "bad name/"
    with pytest.raises(ValidationError):
        serve([bad], ManualFeed())


class Acting(Stub):
    name = "acting"
    mnemonic = "ACT"

    def __init__(self):
        super().__init__()
        self.got = []

    def act(self, action, payload, prices, now):
        if payload.get("fail"):
            raise ValidationError("refused <b>")
        quote = prices.quote("X", now)
        self.got.append(action)
        return {"action": action, "price": None if quote is None else quote.price}


@pytest.fixture()
def acting():
    screen = Acting()
    handle = serve([Stub(), screen], ManualFeed({"X": 100.0}), poll_interval=0.05)
    yield handle, screen
    handle.close()


def test_action_is_routed_to_its_screen_with_live_prices(acting):
    handle, screen = acting
    response, body = _request(handle, "POST", "/action", {"screen": "acting", "action": "go", "payload": {}})
    assert response.status == 200 and json.loads(body) == {"result": {"action": "go", "price": 100.0}}
    assert screen.got == ["go"]


def test_action_errors_are_400_unknown_screen_404_and_bad_tokens_403(acting):
    handle, screen = acting
    response, body = _request(handle, "POST", "/action", {"screen": "acting", "action": "go", "payload": {"fail": 1}})
    assert response.status == 400 and json.loads(body)["error"] == "refused <b>"
    response, _ = _request(handle, "POST", "/action", {"screen": "stub", "action": "go", "payload": {}})
    assert response.status == 400                                   # a screen without actions
    response, _ = _request(handle, "POST", "/action", {"screen": "nope", "action": "go", "payload": {}})
    assert response.status == 404
    response, _ = _request(handle, "POST", "/action", {"screen": "acting", "action": "go", "payload": {}},
                           token="wrong")
    assert response.status == 403
    response, _ = _request(handle, "POST", "/action", {"screen": "acting", "action": "go", "payload": {}},
                           host=f"evil.example:{handle.port}")
    assert response.status == 403
    assert screen.got == []
