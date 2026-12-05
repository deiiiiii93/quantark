# QuantArk workstation: shell and scenario-grid screen — design

2026-12-05 · status: approved by the owner 2026-12-05, after a clickable prototype

Prototype (throwaway; toy numbers, random-walk prices; the reference for look and behaviour, not for code):
`docs/superpowers/specs/2026-12-05-workstation-prototype.html`.

## Intent

The scenario grid (`quantark.execution.scenario_grid`, landed 2026-12-05) is delivered to traders as a static HTML
report: heatmaps, tables, gate and provenance, with a small typed lookup. A trader cannot work in it. It has no
connection to the market, carries only totals, and gives quality information as much room as exposure.

The desk wants a screen a trader keeps open during the session that answers, at the latest price:

1. What is my exposure per underlying, at default states?
2. Which positions make up an underlying's number?
3. Where am I on the quick-check table, and what are the numbers one step up or down?
4. What do the same tables look like later today, or at a later close?

The owner then widened the frame: this is the first screen of a standalone workstation, a UI on top of quantark.
Screens planned after it, each its own design and build, in this order:

1. Shell and scenario-grid screen (this document).
2. Distance to KO / KI / exercise summary.
3. Gamma pin.
4. Risk-limit warnings.
5. Abnormal price rise / slope.
6. Positions screen (needs trade details the grid artifact does not carry, hence last).

## Goals

- A top-level module `quantark.workstation`: a **shell** (server, live stream, price feed, alerts, chrome) that
  knows nothing about scenario grids, and **screens** that plug into it. One screen is built now.
- The scenario-grid screen loads a saved scenario-grid artifact and shows the components below, live.
- **Book:** one row per underlying with PV, delta, gamma, theta, vega at default states, at the latest price and
  the chosen horizon, with a status flag.
- **Drill-down:** the positions behind an underlying, as signed contributions that sum to the book row.
- **Quick-check ladder:** a spot ladder per underlying with the row at the latest price lit.
- **Horizon:** two scenario sets, one-day and multi-close, moved with a slider.
- **Three layouts** over the same components, switchable: Split, Blotter, Ladder.
- Every number on the screen equals `grid.query` for the same inputs.
- Follows `docs/UI_LANGUAGE.md` (function bar, frozen navigator, light/dark switcher, tokens, table rules).

## Non-goals (this version)

- Rebuilding the grid from the workstation. The owner chose "read-only now, rebuild hook later"; see Seams.
- Several users, remote access, authentication beyond the local guard below.
- Order entry, what-if trades, vol or rate shocks. The grid is (spot, time) only.
- Interactive heatmaps. The heatmap tab is the report's static drawing.
- Replacing the static report. `render_scenario_grid_report` stays as it is.
- Shipping Wind or akshare feed adapters.
- Any of screens 2–6 above, and any shell feature only they need. The shell holds what the scenario-grid screen
  uses today, plus the two items the roadmap makes cheap now and awkward later (alerts, price history).

## Anti-goals

- A number on screen that differs from `grid.query`, or lookup arithmetic re-implemented in JavaScript.
- A stale, missing or out-of-range price shown as if it were live. No extrapolation, no silent substitute price.
- Desk booking data in the repository. Demos and tests use synthetic books.
- Text from an artifact or a feed reaching the page as markup (see the measure-name fix, df318b60).

## Constraints

- No new runtime dependency: Python standard library, numpy, and the existing package only.
- No change to `scenario-grid/v1`, to the builder, the gate or any pricing path. This is a reader.
- `quantark.*` imports, `quantark.util.numerical` helpers, `ValidationError` for bad inputs, docstrings on public
  APIs (repo CLAUDE.md).
- New files under `docs/` need `git add -f`.

## Approaches

### Placement

- **A subpackage under `scenario_grid`.** Smallest, but the shell would be buried in one feature.
- **A top-level `quantark.workstation` in this repository — chosen.** Shell and screens separated; ships with the
  library; keeps the no-new-dependency rule.
- **A separate package depending on quantark.** Could take a web framework and its own releases, but is a second
  project to version and publish before a second screen exists. Kept cheap as a later move: the shell imports
  nothing from `quantark.execution.scenario_grid`, and screens reach the shell only through the screen contract.

### Transport and where numbers are computed

1. **Standard-library server, numbers computed in Python — chosen by the owner.** The server reads the grid with
   `grid.query` on each tick and pushes a snapshot to the page over a one-way stream (Server-Sent Events). The page
   only draws. No dependency; one copy of the lookup rules. The built-in HTTP server is basic, which is acceptable
   for one desk on one machine.
2. **Same design on FastAPI with a WebSocket.** Sturdier for many users, but adds a web framework to a library that
   has none. Kept as a later move: the message format below does not depend on the transport.
3. **Ship the grid to the browser and compute there.** No round trip on the slider, but the lookup rules would live
   in two languages (the duplication the server exists to remove) and a 100-position grid is about 16 MB per state.

## What the trader sees

### Chrome (one sticky block, terminal-dark in both themes)

- Function bar (shell): brand, the active screen's mnemonic (`SGRID <GO>`), screen menu (one entry today), feed
  status, alert strip, theme switch. The screen adds its own fields: layout switch (`SPLIT | BLOTTER | LADDER`)
  and grid age.
- Alert strip (shell): a count by severity and the newest alert's text; clicking it opens the list. Alerts are
  visible whichever screen is open. The scenario-grid screen raises: grid from a previous session, artifact failed
  to load, price stale / out of range / missing, gate-failed or uncovered positions in an underlying. An alert
  clears when its condition clears.
- Horizon bar: set switch (`1D | CLOSES`), slider, `BEFORE | AFTER` switch (only at a fixing instant), and a readout
  of the chosen instant.
- Menu row: the underlyings (the "navigator"), plus `HEATMAP`, `GATE`, `PROVENANCE` views for the selected
  underlying. The selected underlying is highlighted.

### Components

**Book table.** Columns: underlying, last, change, PV, delta, gamma, theta, vega, status. Wide layouts may add
delta cash and gamma cash per 1% (both already on `GridExposure`).
- "Change" is against the grid's build spot and is labelled `VS BUILD` (controller's call: a feed gives a price
  only; a previous close would need a second data source).
- Status flag: `OK`, or counts such as `2 GATE`, `1 UNCOV`, `LEGS`, and `NEAR LEVEL` when `near_event_level` is
  true. Clicking it opens the Gate view. A row whose total is not `complete` is marked.
- Clicking a row selects that underlying.

**Quick-check ladder.** For the selected underlying, at the chosen horizon.
- Rows are fixed spot levels at round percentage moves from the grid's build spot (default ±5% in 0.5% steps;
  step selectable 0.25 / 0.5 / 1%), limited to the grid's spot range. They do not move during the day.
- One extra row, `LAST`, sits in spot order at the latest price with exact numbers there, and is lit. As the
  price moves it travels through the fixed rows. (Controller's call, from the owner's words "highlight current
  exposure numbers according to the latest price". The first mockup instead centred the rows on the last price.)
- Columns: spot, move vs build, PV, delta, gamma, theta, vega. When the horizon is not NOW, add `PNL VS NOW` =
  PV(row spot, horizon) − PV(last, now), both ends at the states and arrears currently selected (the defaults
  unless toggled), so a toggle never shows up as PnL. It is dashes when NOW is unavailable or the price is not
  live or stale.
- If one of the underlying's positions has a fixing after now and up to the horizon (at the horizon itself only on
  the `AFTER` side), the column head carries a marker: cash fixed on the way is not credited. This has the meaning
  of the library's `pnl` flag but is new code, because `pnl` measures from the build instant, not from now.
- The compact form (Blotter layout) shows delta and gamma across seven moves as columns (−3% … +3%). It has no
  fixed rows, so it is centred on the last price, with the middle column the exact LAST values.

**Positions table.** For the selected underlying: position id, product type, quantity, and the position's signed
contribution to PV, delta, gamma, theta, vega at (last, horizon). Sorted by |delta| by default; click a head to
sort. Gate-failed positions are flagged. Uncovered positions are listed below with their reason.
- A position whose grid has a `ki` state has an `ALIVE | KI` switch, starting on its default (which may already
  be `ki`); a position with an arrears unit has an arrears stepper, enabled only when the grid allows another count
  (`arrears_period_cash > 0`), otherwise shown fixed. These
  are the existing `states` / `arrears` arguments of `query`. When any is off its default, the book row, the
  ladder and the positions table are recomputed with it, the underlying carries a `NON-DEFAULT STATES` marker and a
  reset control. (Controller's addition; the owner asked for defaults, and defaults remain the starting view.)

**Heatmap / Gate / Provenance views.** The report's existing drawing for the selected underlying (measure
heatmaps with their tables, gate table with `DESK → MAP ENGINE` and `FAILS AT`, provenance and unit statements),
rendered by the server from `report.py`'s helpers. Static.

### Colour

Green and red are used only on signed changes (`VS BUILD`, `PNL VS NOW`), per `docs/UI_LANGUAGE.md`. Greeks and PV
are printed in ink with an explicit sign and the true minus. The lit LAST row is amber with dark text.

### Layouts

Same components, same selection, same horizon; the switch is remembered per browser.

- **Split:** book on the left (about 45%), the selected underlying's ladder above its positions on the right.
- **Blotter:** one full-width book, with delta cash and gamma cash per 1% columns; clicking an underlying opens its positions directly under its row (several may
  be open); the compact ladder for the selected underlying in a strip at the bottom.
- **Ladder:** underlyings as tabs with last price; a tall ladder with positions beside it; no book table (the tabs
  are the book strip).

At ≤ 820px every layout collapses to one column in the order book, ladder, positions.

### Horizon

Each underlying in a book has its own time axis: its own build instant and its own event instants. The 30-minute
instants and the closes are normally common; extra event instants are not. The one slider is defined over the book
(controller's calls, after the builder check):

- **Stops** are the union of the stored instants of all underlyings. No session calendar is passed in: the sets
  are split by date in the grid's own timezone (`provenance` keeps the timezone string). The **1D set** is the
  stops on the build's local date at or after now; the **CLOSES set** is the stops on later dates. A stored
  instant that is not a regular close (an event on a non-trading day, say) is therefore a stop too, labelled with
  its timestamp; that is accurate, not a defect.
- The left end of the 1D set is `NOW`: the wall clock, following it. Any other stop pins that instant. The price
  stays live in both cases.
- **Exactness.** At a pinned stop, an underlying that stores that instant shows exact stored values; an underlying
  that does not store it is read by the grid's ordinary time interpolation. Only `NOW` interpolates for everyone.
- **Fixings.** A stop is marked when it is a real fixing of some position of some underlying, taken from the
  positions' `event_levels` keys (every close is stored as a before/after pair, so the pairing alone says
  nothing). On a marked stop the `BEFORE | AFTER` switch appears, default `BEFORE`. The side is passed to `query`
  only for underlyings that have a fixing there; the others are queried without a side.
- **Per-underlying availability.** If the chosen instant is outside one underlying's axis (it was built later, or
  its horizon is shorter), that row shows dashes with `OUT OF TIME RANGE`; other rows are unaffected.
- If the build's local date is not today, the 1D set is disabled with the reason, and the grid-age field warns
  `PREVIOUS SESSION`. If now is outside every underlying's range, `NOW` is unavailable and says so; pinned stops
  still work.
- Theta keeps the grid's meaning (roll to the next instant) and shows `–` where the grid gives NaN.

### Price states

Per underlying, exactly one of:

| State | Shown | Numbers |
|---|---|---|
| live | price | computed |
| stale: the feed has failed or omitted the name for longer than the threshold (default 15 s) | last price, time of it, greyed | computed at the last price, greyed |
| out of range: price outside the grid's spot axis | price, `OUT OF RANGE lo–hi` | dashes |
| no price yet | `NO PRICE` | dashes |

A feed error is shown in the function bar with its message. Nothing falls back to the build spot.

## How it is built

### Parts

A new top-level package `quantark/workstation/`, in two layers.

**Shell** (`quantark.workstation`; imports nothing from `scenario_grid`): feed, server, alerts, the page frame.
**Screen** (`quantark.workstation.screens.scenario_grid`): view, its part of the page, its panels.

The screen contract, kept to what this screen needs: a screen has a name and mnemonic; given the shared prices,
the clock and a tab's view it returns a JSON-ready snapshot and a list of alerts; it validates a view change; it
may serve HTML panels; it supplies its own page script and styles; it may have a background task (the artifact
watcher). The builder shapes the exact interface. It is not a plugin system: screens are registered in code.

- **feed** (shell) — the feed contract and two shipped feeds.
  - A feed is an object with `poll() -> Mapping[str, float]` (underlying name → price), called by the server on
    an interval (default 1 s) in a background thread. Raising marks the feed failed; the last prices are kept and
    age into `stale`. A plain function is accepted and wrapped.
  - The shell keeps a short rolling history per underlying (timestamp, price; default the last hour, bounded in
    memory). Nothing reads it in this version; the abnormal-move screen will. It is here because adding history
    later would change the feed layer under every screen.
  - `ManualFeed`: prices set from Python or from a price box on the page (the page shows the box only for this
    feed). `ReplayFeed`: plays a recorded or synthetic series per underlying, optionally looping, for demos.
- **view** (screen) — pure functions, no I/O: `(book, prices, view, now) -> snapshot dict`. This is the only place numbers
  are produced, and it produces them only by calling `query`. It also formats nothing: the snapshot carries raw
  floats (NaN as null) and the display decimals per measure; the page formats.
- **server** (shell) — standard-library threaded HTTP server:
  - `GET /` the page; `GET /stream` Server-Sent Events of snapshots; `POST /view` the tab's view (selected
    underlying, opened underlyings, horizon set / stop / side, ladder step, states, arrears); `POST /price` for
    `ManualFeed` only; `GET /panel/<screen>/…` server-rendered HTML from a screen (here
    `<underlying>/<heatmap|gate|provenance>`).
  - Each open tab has its own view; all tabs share prices and the grid.
  - A snapshot is pushed when a price changes (at most a few per second), when the view changes, on the clock
    while a tab is on `NOW`, and when the grid is swapped.
  - Artifact watch: the file's modification time is checked every few seconds. A newer file is loaded off to the
    side and swapped in whole; if loading fails the old grid stays and the error is shown. Views are re-validated
    against the new grid (a vanished underlying or stop resets to a default).
  - `clock`: a callable returning the current aware datetime, default the system clock. Demos and tests pass their
    own, since a real grid is only valid inside its own horizon.
- **page** — the shell's frame plus each screen's script and styles, served as one document with no external
  request, shipped as package data. It keeps no
  exposure arithmetic: it formats, sorts, lays out, and posts view changes. All dynamic text is set with
  `textContent`, never `innerHTML`.

Public entry points (names for the builder to settle): a function such as
`quantark.workstation.serve(screens, feed, *, host="127.0.0.1", port=0, clock=None, open_browser=False)` returning
a handle with `.url` and `.close()`, with a screen made by something like `ScenarioGridScreen(artifact_path)`;
and `python -m quantark.workstation <artifact>` for a quick start with the replay feed.

### Local guard

- Binds to `127.0.0.1` by default. Another host is an explicit argument.
- `POST` requests must carry a random per-start token that the page receives in its HTML, and the `Host` header
  must match the bound address. This stops another site open in the same browser from driving the server.
- Server-rendered panels escape every interpolated value, attributes included.

### Seams left for later

- The scenario-grid screen takes a "book source" with one method returning the current `ScenarioGridBook` and a version. This
  version's only implementation is the file watcher. A rebuild hook (owner's option C) is a second implementation,
  not built now.
- The snapshot and view messages are plain JSON and do not depend on Server-Sent Events, so a move to a WebSocket
  framework changes only the server part.

## Verification

- **Numbers:** for a synthetic multi-underlying grid (with a knocked-in state, a Phoenix with arrears, a gate-failed
  position, an uncovered position, a fixing inside the horizon), every book, ladder and position figure in a
  snapshot equals `query` called directly with the same inputs, bit for bit, at NOW, at a pinned 1D stop, at a
  close, before and after a fixing, and with toggles set. Position contributions sum to the book row in position
  order.
- **Price states:** each row of the table above, including recovery from stale to live.
- **Server:** over a real localhost socket: page served, stream delivers a snapshot after a price change and after
  a view change, bad token and bad host refused, artifact swap picked up, a corrupt new artifact leaves the old one
  serving.
- **Shell independence:** a test imports `quantark.workstation` and serves a trivial stub screen without
  `quantark.execution.scenario_grid` being imported; alerts raised by a stub screen appear in the stream and clear.
- **Hostile text:** an underlying name, position id and uncovered reason containing markup never reach the page or
  a panel as markup.
- **Page:** no test can prove the look. The builder checks the `docs/UI_LANGUAGE.md` list in a real browser for all
  three layouts in both themes, with a screenshot of each, and at 390px width.
- **Speed (measured, not asserted):** time to build one snapshot for the 100-position benchmark grid, and
  price-change-to-push latency, recorded in the guide. The benchmark grid takes minutes to build and is not saved
  today: build it once, save the artifact outside the repository, and measure against that file.
- **Bitwise constraint:** no existing test changes its result; the existing scenario-grid suite passes unchanged.

## Deliverables

- `quantark/workstation/`, with tests under `test/workstation/`.
- `example/workstation/scenario_grid_workstation_demo.py`: builds or loads the synthetic demo grid, starts the server
  with a replay feed and a clock inside the grid's horizon, prints the URL.
- `docs/workstation/README.md` (how to start it, write a feed, what each control means, measured speed), linked
  from the root `README.md`, `docs/execution/scenario-grid.md` and the supporting-modules table.

## Left to the builder

File and function names inside the package; the exact screen interface; the exact JSON shape of snapshot and view; push throttling;
sort and number-format details; how panels reuse `report.py` (import its helpers or lift them to a shared module,
without changing the report's output bytes); column sets per layout within the lists above.
