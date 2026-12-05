"""The shell knows nothing about scenario grids (spec AC6): it serves a stub screen in a fresh interpreter without any
``quantark.execution`` module being imported."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = r'''
import http.client, json, sys
from quantark.workstation import Alert, ManualFeed, Screen, serve

class Stub(Screen):
    name, mnemonic = "stub", "STUB"
    def default_view(self): return {}
    def validate_view(self, view): return {}
    def snapshot(self, prices, view, now): return {"price": prices.quote("X", now).price}
    def alerts(self, prices, now): return [Alert("hello", "info", "from the stub")]

handle = serve([Stub()], ManualFeed({"X": 42.0}), poll_interval=0.05)
try:
    conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=5)
    conn.request("GET", "/stream?tab=t", headers={"Host": "127.0.0.1:%d" % handle.port})
    response = conn.getresponse()
    while True:
        line = response.fp.readline().decode()
        if line.startswith("data: "):
            message = json.loads(line[6:])
            if message["data"] and message["alerts"]:
                break
    conn.close()
finally:
    handle.close()
assert message["data"]["price"] == 42.0, message
assert message["alerts"][0]["key"] == "hello", message
leaked = sorted(m for m in sys.modules if m.startswith("quantark.execution"))
assert not leaked, leaked
print("INDEPENDENT OK")
'''


def test_shell_serves_a_stub_screen_without_importing_execution():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stderr
    assert "INDEPENDENT OK" in result.stdout
