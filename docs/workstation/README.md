# Workstation

A small local web page for reading a saved scenario grid with live prices. It runs on your machine, in the
browser, with the standard library, numpy and quantark only. It needs no other package and makes no network
request beyond your own computer.

The screen shows, per underlying, the book's exposure at the latest price: PV, delta, gamma, theta and vega. You
can drill into positions, move along the grid's time axis, and toggle knock-in states. Every number comes from the
scenario grid's lookup, `quantark.execution.scenario_grid.query.query` (also `grid.query`). The page never computes
one itself.

## Start

From a saved artifact (see [scenario grid](../execution/scenario-grid.md)):

```
python -m quantark.workstation book.npz [--port N] [--open] [--manual]
```

This serves the page on `127.0.0.1`, prints the URL, and runs until Ctrl-C. By default the prices are SIMULATED: a
random walk around each grid's build spot, on a clock that starts at the latest build time. It is a way to try the
screen, not live risk. The command says so when it starts, and the page's bar shows `FEED REPLAY · NOT LIVE PRICES`
and `SIM CLOCK` in amber. With `--manual` the prices are the ones you type into the PRICE box (none until then)
and the clock is the real time, so a grid built for another session shows no exposure until it is rebuilt. A bad
path or a file that is not an artifact prints one error line and exits with code 2.

The demo builds a small synthetic 4-position book first (about half a minute) and then serves it:

```
python example/workstation/scenario_grid_workstation_demo.py [--artifact PATH] [--open]
python example/workstation/scenario_grid_workstation_demo.py --check     # serve, read one snapshot, print OK, exit
```

## Use your own prices

Call `serve` with a feed and the screen:

```python
from quantark.workstation import ManualFeed, serve
from quantark.workstation.screens.scenario_grid import ScenarioGridScreen

feed = ManualFeed({"IDX": 6150.0})
with serve([ScenarioGridScreen("book.npz")], feed, open_browser=True) as handle:
    print(handle.url)
    feed.set("IDX", 6162.5)          # the page updates
    input("Enter to stop")
```

A feed is any object with `poll() -> Mapping[str, float]`. It returns the latest price per underlying name, and may
leave names out. The server calls it every `poll_interval` seconds (default 1.0).

- `ManualFeed(prices)`: you call `.set(name, price)`. Thread-safe.
- `ReplayFeed(series, loop=True)`: one value per poll from a fixed series per name.
- `as_feed(callable)`: wraps a plain function that returns the mapping. `serve` does this for you.

Prices must be finite and positive. A bad price is rejected and kept out of the board. If `poll()` raises, the page
shows the feed as down. A price not refreshed within `stale_after` seconds (default 15) is shown stale.

The bar says where prices come from, from the feed's `source` attribute: `live` (the default for your own feed or
function) reads `FEED LIVE` in plain ink; `ManualFeed` reads `FEED MANUAL` and `ReplayFeed` reads
`FEED REPLAY · NOT LIVE PRICES`, both in amber. Set `source = "replay"` on your own feed when its prices are not
live.

`serve(..., clock=fn)` takes a zero-argument function returning an aware datetime. The default is the system
clock. A grid is only valid inside its own horizon, so a replay of an old artifact needs a clock inside it (the
command above does this). A clock you pass is shown as `SIM CLOCK` unless you also pass `simulated_clock=False`
(for a custom clock that tells the real time).

## The screen

**Layout.** SPLIT (the default) shows the book table on the left, and on the right the spot ladder of the selected
underlying with its positions below. BLOTTER shows the book table full width, with rows you can open to see each
underlying's positions, and a compact spot strip below. LADDER shows tabs to pick the underlying, then the ladder
beside its positions. The layout is remembered in the browser.

**Horizon.** 1D and CLOSES choose the stop set: the stops of the build day, or the closes of the later days. The
slider moves along the stops. NOW is the first stop of both sets and follows the clock. A stop marked with a
diamond is a fixing. At a fixing, BEFORE and AFTER read the grid before or after the event. They only apply where a
position has an event at that instant. Flags say when the grid is from a previous session or when NOW is outside the
grid.

**Ladder.** STEP sets the spot spacing: 0.25%, 0.5% or 1%. Rows are fixed levels from the build spot, with PV,
PnL against now (when a stop is set), delta, gamma, theta and vega. LEVEL marks a row near an event level.

**States.** Snowball-style positions with a knock-in state show a KI or ALIVE toggle, and the default is marked.
Positions with coupons in arrears show ARR with a minus and plus to change the count. RESET STATES returns the
underlying to the grid's defaults. Toggled states are never saved in the artifact. They live in the page and count
in the totals at once.

**Panels.** HEATMAP, GATE and PROVENANCE open the report's own drawing of the selected underlying: the heatmaps, the
gate table and the build provenance. They are static, shown in a frame, and served with their own restrictive policy.

**Price states.** Per underlying, the board shows one of:

- live: a fresh price inside the spot axis.
- stale: the price is older than `stale_after`. Numbers are computed at it and flagged STALE with the time.
- out of range: the price is outside the grid's spot axis. Nothing is extrapolated.
- no price: nothing has arrived yet. Nothing is substituted, not even the build spot.

**Alerts.** The alert bar lists a failed artifact reload (the last good grid stays on screen), a grid from a
previous session, a missing or stale price, an out-of-range price, and positions the grid does not cover or that
failed its gate. A gate-failed position is left out of the total and flagged GATE.

**Reload.** The screen watches the artifact file. When it changes and has stopped changing, it loads the new grid
and swaps it in whole. If the load fails, the old grid stays and an alert shows the error.

## Security

- The server binds `127.0.0.1` by default. Binding anything else exposes the page: pass `host` on purpose.
- Every request must carry a `Host` header naming the bound address. This stops a DNS-rebinding name from reading
  the page.
- The page carries a per-start token. Every POST must send it, so another site cannot post a view change.
- The page has a Content-Security-Policy with `default-src 'none'`. Scripts and styles are inline, and the page
  connects only back to itself.
- There are no external requests: no fonts, scripts, images or analytics from anywhere else. Panel HTML is escaped.

## Measured speed

Measured with `test/workstation/benchmark_workstation.py` on the 100-position benchmark book of
`test/execution/benchmark_scenario_grid.py` (one underlying, 52 columns × 81 spots, 11 MB artifact, built once with
a one-spot gate and saved outside the repo). Apple M4 Pro, 14 cores, Python 3.11.8, macOS, 2026-12-05;
both measurements ran back to back in one process under `caffeinate`, 200 samples each.

| What | Median | p95 | Max |
|---|---|---|---|
| Snapshot build, NOW, Split | 1.46 ms | 1.62 ms | 1.75 ms |
| Snapshot build, Blotter with the underlying open | 1.51 ms | 1.58 ms | 6.53 ms |
| Snapshot build, first close pinned, AFTER | 1.51 ms | 1.57 ms | 1.61 ms |
| Price → push (POST `/price` until the stream delivers it) | 35.6 ms | 45.0 ms | 286 ms |

The snapshot is a small part of the price → push time. The server pumps the hub every 50 ms, so a new price waits
about 25 ms on average before its snapshot is built. The maximum is a price that arrived just after a push: the hub
sends at most 4 pushes a second per tab, so it waited up to 250 ms. With a feed polled once a second, the poll
interval (up to 1 s) dominates both.

Re-run:

    python test/execution/benchmark_scenario_grid.py   # or build and save any artifact
    python test/workstation/benchmark_workstation.py <artifact.npz> --n 200
