"""Server upload / download routes (spec D10, AC5 security half) with a stub screen."""
import http.client

import pytest

from quantark.util.exceptions import ValidationError
from quantark.workstation import ManualFeed, ReplayFeed, Screen, serve


class Files(Screen):
    name, mnemonic = "files", "FILES"

    def __init__(self):
        self.got = []
        self.context = None

    def start(self, context):
        self.context = context

    def default_view(self):
        return {}

    def validate_view(self, view):
        return {}

    def snapshot(self, prices, view, now):
        return {"n": len(self.got)}

    def upload(self, name, data, prices, now):
        if data == b"bad":
            raise ValidationError("not a workbook")
        self.got.append((name, data))
        return {"name": name, "size": len(data)}

    def download(self, path, query):
        if path == "a.xlsx":
            return ("a.xlsx", "application/octet-stream", b"PK-bytes")
        if path == "weird":
            return ('we"ird\r\nname.xlsx', "application/octet-stream", b"x")
        return None


class Plain(Screen):
    name, mnemonic = "plain", "PLAIN"

    def default_view(self):
        return {}

    def validate_view(self, view):
        return {}

    def snapshot(self, prices, view, now):
        return {}


@pytest.fixture()
def handle():
    files = Files()
    h = serve([files, Plain()], ManualFeed({"X": 1.0}), poll_interval=0.05)
    yield h, files
    h.close()


def _send(h, method, path, body=b"", *, token=True, length=None, extra=None):
    conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5)
    headers = {"Host": f"127.0.0.1:{h.port}", "Content-Type": "application/octet-stream"}
    if token is True:
        headers["X-Workstation-Token"] = h.token
    elif isinstance(token, str):
        headers["X-Workstation-Token"] = token
    if length is not None:
        headers["Content-Length"] = str(length)
    headers.update(extra or {})
    conn.request(method, path, body=body if body else None, headers=headers)
    response = conn.getresponse()
    payload = response.read()
    conn.close()
    return response, payload


def test_upload_reaches_the_screen(handle):
    h, files = handle
    response, payload = _send(h, "POST", "/upload/files?name=book.xlsx", b"PK\x03\x04data")
    assert response.status == 200, payload
    assert b'"size": 8' in payload or b'"size":8' in payload
    assert files.got == [("book.xlsx", b"PK\x03\x04data")]


def test_upload_needs_the_token(handle):
    h, files = handle
    assert _send(h, "POST", "/upload/files?name=a.xlsx", b"x", token=False)[0].status == 403
    assert _send(h, "POST", "/upload/files?name=a.xlsx", b"x", token="nope")[0].status == 403
    assert files.got == []


def test_upload_size_limits(handle):
    h, _ = handle
    assert _send(h, "POST", "/upload/files?name=a.xlsx", b"", length=0)[0].status == 400
    response, _ = _send(h, "POST", "/upload/files?name=a.xlsx", b"x", length=9 * 1024 * 1024)
    assert response.status == 400


def test_upload_refused_by_the_screen_is_400(handle):
    h, _ = handle
    response, payload = _send(h, "POST", "/upload/files?name=a.xlsx", b"bad")
    assert response.status == 400 and b"not a workbook" in payload


def test_upload_to_a_screen_without_uploads_is_400_and_unknown_screen_404(handle):
    h, _ = handle
    assert _send(h, "POST", "/upload/plain?name=a.xlsx", b"x")[0].status == 400
    assert _send(h, "POST", "/upload/nope?name=a.xlsx", b"x")[0].status == 404


def test_download_needs_the_token_and_sends_an_attachment(handle):
    h, _ = handle
    assert _send(h, "GET", "/download/files/a.xlsx", token=False)[0].status == 403
    assert _send(h, "GET", "/download/files/a.xlsx", token="nope")[0].status == 403
    response, payload = _send(h, "GET", "/download/files/a.xlsx")
    assert response.status == 200 and payload == b"PK-bytes"
    assert response.getheader("Content-Disposition") == 'attachment; filename="a.xlsx"'
    assert response.getheader("Cache-Control") == "no-store"


def test_download_unknown_path_or_screen_is_404(handle):
    h, _ = handle
    assert _send(h, "GET", "/download/files/../etc/passwd")[0].status == 404
    assert _send(h, "GET", "/download/files/nothing")[0].status == 404
    assert _send(h, "GET", "/download/plain/a.xlsx")[0].status == 404
    assert _send(h, "GET", "/download/nope/a.xlsx")[0].status == 404


def test_download_filename_is_sanitised(handle):
    h, _ = handle
    response, _ = _send(h, "GET", "/download/files/weird")
    disposition = response.getheader("Content-Disposition")
    assert '"' not in disposition[len('attachment; filename="'):-1]
    assert "\r" not in disposition and "\n" not in disposition


def test_screen_context_names_the_feed_source_and_clock(handle):
    _, files = handle
    assert files.context.feed_source == "manual" and files.context.simulated_clock is False


def test_screen_context_under_a_replay_feed_and_demo_clock():
    from datetime import datetime, timezone
    files = Files()
    h = serve([files], ReplayFeed({"X": [1.0, 2.0]}), poll_interval=0.05,
              clock=lambda: datetime(2026, 12, 14, tzinfo=timezone.utc))
    try:
        assert files.context.feed_source == "replay" and files.context.simulated_clock is True
    finally:
        h.close()
