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

The demo builds a small synthetic 4-position book first (about half a minute) and then serves it with two screens, SGRID and HEDGE (below), on a synthetic future at a fixed 0.3% discount to the walk:

```
python example/workstation/scenario_grid_workstation_demo.py [--artifact PATH] [--open]
python example/workstation/scenario_grid_workstation_demo.py --check     # serve, read one snapshot of each screen, print OK, exit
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
A same-day note booked by an incremental update before its strike close is in the total on provisional
terms: it is flagged PROV, the row's status counts it, and HEDGE alerts that the ticket includes it
(`hedge-provisional:<underlying>`). Its delta is the fixed-strike delta until the strike is set; the next
build replaces it.

**Pending update.** A writer updating the artifact in place with `update_scenario_grid_file` leaves a marker beside
it while it solves. SGRID raises `grid-update` and HEDGE raises `hedge-pending:<underlying>` for each underlying the
update changes (every underlying when the marker does not say). Both say what is being solved, which solve of how
many, and the seconds elapsed: the grid and the ticket are the book before that booking. The alert is a warning
while the update runs, and an error once it failed (with the error) or stalled. Stalled means no heartbeat for
`stall_after` seconds (an `ArtifactWatcher` argument, default 30), so the writer died or hangs. Ages are wall
seconds, also under a simulated clock. The alerts clear when the marker goes.

**Reload.** The screen watches the artifact file. When it changes and has stopped changing, it loads the new grid
and swaps it in whole. If the load fails, the old grid stays and an alert shows the error.

## The HEDGE screen

HEDGE shows, per underlying, the futures hedge of the book on screen and the ticket that would bring it back to
the strategy's target. It does not send orders. BOOK records a fill you made elsewhere. Serve it next to SGRID on
the same artifact watcher, so both screens always read the same grid:

```python
from quantark.hedging import ProportionalFuturesDeltaHedgeStrategy
from quantark.workstation import serve
from quantark.workstation.screens.hedge import HedgeContract, HedgeLedger, HedgeScreen
from quantark.workstation.screens.scenario_grid import ArtifactWatcher, ScenarioGridScreen

watcher = ArtifactWatcher("book.npz")
strategy = ProportionalFuturesDeltaHedgeStrategy(delta_threshold=2.0)        # band: +-2 lots
contracts = [HedgeContract("000852.SH", "IM2612", 200.0, strategy)]
ledger = HedgeLedger("hedge_ledger.json", opened_at=build_time, multipliers={"IM2612": 200.0},
                     opening={"IM2612": (12.0, 6280.0)})       # lots held and their price at the grid's build
handle = serve([ScenarioGridScreen(watcher), HedgeScreen(watcher, contracts, ledger)], feed)
```

The feed must quote both the underlying and the futures contract. The strategy is any
`quantark.hedging.AutocallableDeltaHedgeStrategy` with `round_contracts=True`, the same object a backtest replay
uses, so a ticket on screen is the trade the replay would make at those prices.

**Blotter.** One row per underlying: spot, future, basis, the basis move since the grid's build point (`Δ BASIS`;
the hover shows that move on the lots held), the book's delta in lots (`BOOK Δ LOTS`, the book alone,
unrounded), lots held, net (book plus held), gamma in lots per 1% move, the strategy's target and the ticket
(target minus held). The ticket shows only when the strategy would rebalance (outside its band) and both prices are
fresh. Otherwise it reads IN BAND or names the missing price. On a phone the blotter keeps underlying, held, net,
ticket and BOOK.

**BOOK.** The lots box starts at the ticket and can be edited (a partial fill, or the other way). BOOK records the
fill at the current futures price. It is compare-and-set: the request carries the holding the lots box was filled
against, and if the ledger moved in between (another tab booked first) it is refused. When the holding changes,
the page refills the box from the new ticket, even while it is being edited, so a box sized for the old holding
cannot be booked against the new one. A repeat of the same request returns the first fill instead of booking
twice. The ledger is a JSON file rewritten atomically
after every fill. A restart reads it back.

**Ladder.** For the selected underlying, the lots needed if spot moves: grid nodes near −4% to +2% of the last
price, with the future moved by the same ratio (the basis ratio is frozen). Each row shows the book's lots, the
target and the trade against what is held now. Barrier levels of the grid (continuous barriers, and event levels of
the next fixing) are listed below, and marked on a row when one sits within half a step of it.

**Log and P&L.** The log lists the fills booked on this screen, newest first. P&L since the grid's build point
shows the options leg (grid PV now against PV at the build spot), the futures leg (the opening lots and every fill,
marked to the current future) and their sum. It needs the ledger opened at the grid's build instant (`opened_at`);
for a grid from another session the line names the mismatch instead of a number. When a fixing has passed since
the build, a note says the cash it fixed is not in the options P&L.

**Basis.** A ticket fixes delta, not basis. The ladder and the tickets assume the future keeps its ratio to the
index; when the future moves apart from the index, a hedge in futures gains or loses that move on every lot. Under
the P&L the screen names that part of the futures leg: multiplier × the sum over every lot of (basis now − basis
when the lot was entered). The opening lots were entered at the opening futures price less the grid's `spot0`, and a
fill at its price less the index price recorded with it. With future = index + basis this splits the futures P&L
exactly. It needs the same session match as the P&L, and the ledger's `opening` must name the contract, even as
`(0, price)` for a desk that starts flat. A fill booked without a fresh index price has no entry basis, so the
basis P&L then shows a dash.

**Alerts.** A failed ledger write, a missing or stale spot or future, a price outside the grid, a grid that leaves
positions out (the ticket then sizes a partial book), a note on provisional terms in the ticket, a missing P&L, a ticket left open longer than
`ticket_alert_minutes` (default 5), and a basis alert (`hedge-basis:<underlying>`). The basis alert has two
limits: `basis_alert_bp`, the basis move since the build point in bp of the index, which says the move is unusual
(for lots held since the build point it is the basis P&L in bp of their delta cash, since the size cancels; lots
booked later count from their own entry basis), and `basis_alert_cash`, the
basis part of the futures P&L, which says it is material. The alert fires when every limit given is met, and it is
off when neither is given. Set the bp limit from the basis's own day-to-day moves: a limit near the median move
fires on every other day. A cash limit alone is a hidden bp limit that differs by index and drifts with the hedge's
size.

## The RFQ screen

RFQ quotes option requests. Give every term of a product but one, and a target price; the screen solves the
missing term (the unknown) so that the product prices at the target, with `quantark.rfq.RFQService`. Traders fill
one RFQ on the form, or many in the xlsx template and upload it. Every RFQ goes into a quote blotter and is solved
in the background, one at a time, while the page stays live.

```
python -m quantark.workstation --rfq rfq_blotter.json [--port N] [--open]          # RFQ alone
python -m quantark.workstation book.npz --rfq rfq_blotter.json [--manual]          # beside SGRID
python example/workstation/rfq_workstation_demo.py [--blotter PATH] [--open]
python example/workstation/rfq_workstation_demo.py --check     # upload the template, solve every row, print OK, exit
```

`--rfq PATH` names the blotter: a JSON file, created when missing. Uploaded workbooks are kept next to it in
`<name>_uploads/`. A file that is not a blotter prints one error line and exits with code 2. Alone, RFQ runs on a
manual feed and the real clock. Beside a simulated artifact (no `--manual`), the feed is a replay, so every RFQ
must carry its own spot.

**Products.** The template has one sheet per product and one RFQ per row. The sheets are European, American,
Digital, Asian, Barrier, DoubleBarrier, OneTouch, DoubleOneTouch, Snowball, KITermination, KOReset, Phoenix,
RangeAccrual and Futures. The form offers the same products with the same columns. Hover over a header in the
template, or a field on the form, for its help text. The README sheet of the template lists the rules.

**Common columns.**

| Column | Meaning |
|---|---|
| `rfq_ref` | your reference, shown in the blotter |
| `underlying`, `spot` | blank spot: the feed's fresh price of the underlying (see below) |
| `valuation_date` | blank: today |
| `rate`, `div_yield`, `vol` | flat, as fractions (0.02 is 2%) |
| `trade_date`, `tenor` or `maturity_date` | blank trade date: the valuation date; tenor such as `3M`, `1Y` |
| `calendar` | exchange holidays of the schedule rules: `china_sse` (default), `china`, `us`, `uk`, `target`, `none` |
| `levels` | `pct` (default): strikes and barriers in percent of the reference (`initial_price` on products that have one, else spot), `103` is 103%; `abs`: price units |
| `unknown` | the term to solve, from the product's list |
| `lower`, `upper`, `guess` | optional search bounds and start, in the unknown's units |
| `target_label`, `target_value` | the price to hit (`price`: the engine's raw price of one product, `contract_multiplier` included) |
| `engine`, `engine_params` | blank: the product's default engine; any registered engine name; `key=value; ...` |

The dated products build their schedules from rule columns: a frequency, a lockout in periods, and KI monitoring
(daily, continuous, maturity or none), or from an explicit list of dates (`YYYY-MM-DD; YYYY-MM-DD`). The last observation
is the maturity date. Only new trades are quoted: a trade date before the valuation date is refused.

**Calendar.** The `calendar` column (every sheet) names the exchange whose holidays the rules follow. A rule date or
a maturity on a day the exchange is closed rolls to its next open day, and a daily rule observes open days only.
A lockout counts periods: when a closure rolls two weekly periods onto one open day, both are locked out.
The default `china_sse` reads the Shanghai Stock Exchange holidays of `quantark/util/calendar/holidayfile`, which
cover 2019-2030: a schedule reaching past them is refused with the calendar column named, never guessed; set
`calendar` to `none` to quote such a maturity on weekends only. `china` is
the national holiday file (2020-2035); `us`, `uk` and `target` are generated by rule for any year (they do not move
a holiday that falls on a weekend); `none` skips Saturdays and Sundays only. Explicit date lists are used as given.

**Spot.** A blank spot takes the bar's price of the underlying when it is fresh. It is never taken when the feed
is a replay or the clock is a demo clock: then the row fails with "feed prices are simulated: type spot". The form
shows next to spot whether a live price is there (LIVE, STALE, NO PRICE, SIM).

**Statuses.** QUEUED, SOLVING, SOLVED and FAILED. A form row that cannot become an RFQ is refused at once, with
the column named, and nothing is recorded. A workbook row that cannot is a FAILED record whose error names its cell,
such as `Snowball!H7: ko_barrier: ...`; the other rows still run. A solver failure is a FAILED record with the
engine's reason. RFQs still queued or solving when the workstation stops read back as `failed: interrupted`.

**Outputs and downloads.** A solved RFQ shows `solved_value` in the row's units (percent of the initial price for
a pct-mode level, a fraction for a rate), `solved_abs` in absolute units, the `achieved_price`, the `residual` and a
`quote_id`. TEMPLATE downloads the blank template. Choose a batch and XLSX downloads it back: an uploaded batch
comes back as your own workbook with the output columns filled in, and a form batch as a workbook in the template
layout. The blotter lists the newest 500 RFQs; the file keeps them all.

```python
from quantark.workstation import ManualFeed, serve
from quantark.workstation.screens.rfq import RFQScreen

rfq = RFQScreen("rfq_blotter.json", service_kwargs={"max_iterations": 200})
handle = serve([rfq], ManualFeed(), open_browser=True)
```

## Security

- The server binds `127.0.0.1` by default. Binding anything else exposes the page: pass `host` on purpose.
- Every request must carry a `Host` header naming the bound address. This stops a DNS-rebinding name from reading
  the page.
- The page carries a per-start token. Every POST must send it, so another site cannot post a view change.
- Uploads (`POST /upload/<screen>`, at most 8 MiB, the RFQ screen takes `.xlsx` only, at most 500 rows and 64 MiB
  unpacked) and downloads (`GET /download/<screen>/<path>`) need the token header too. The page fetches a
  download and saves it from memory, so the token never appears in a URL.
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
