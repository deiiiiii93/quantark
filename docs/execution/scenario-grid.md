# Scenario grid: (S, t) exposure maps

`quantark.execution.build_scenario_grid` solves, once per underlying, the value of every
covered position on a spot × time grid and stores price, delta, gamma, theta and vega per
cell. A lookup at any `(spot, instant)` inside the grid then needs no solve. It is the
engine behind a desk "quick check" Greeks table.

```python
from quantark.execution import (ScenarioGridSpec, build_scenario_grid, load_scenario_grid,
                                render_scenario_grid_report)

spec = ScenarioGridSpec(session_calendar=sessions, variance_profile=profile, fixings=fixings)
book = build_scenario_grid(portfolio, spec)          # one grid per underlying
grid = book["000852.SH"]

now = grid.query(grid.spot0, grid.built_at)          # exposure here and now
down = grid.query(grid.spot0 * 0.97, next_close, side="before")
print(down.delta, down.gamma_cash_1pct, down.complete)

book.save("grids/2026-09-15")                        # .npz, loadable with numpy alone
again = load_scenario_grid("grids/2026-09-15.npz")   # no engine import, no solve
render_scenario_grid_report(again, "grids/2026-09-15.html")   # heatmaps + in-page lookup
```

A runnable version is `example/execution/scenario_grid_demo.py`.

## What is on the grid

| | |
|---|---|
| Model | Black–Scholes with rate, carry and volatility term structure, 1D PDE |
| Products | European and American vanillas, barriers, one-touches, DCNs, snowballs, Phoenixes, KO-reset snowballs |
| Spot axis | `spot0 × [0.90, 1.10]` in steps of 0.25% by default (`spot_range`, `spot_step`) |
| Time axis | the session day in force every 30 minutes on the trading clock, then one close per later trading day (`horizon_trading_days`, default 21) |
| Fixings | every close, and every other instant at which a position fixes, is stored twice: `before` and `after` the fixing |
| States | the branch each position is on today, plus the knocked-in branch where the product has one |

`pricing_env.valuation_date` is the timezone-aware build instant and `pricing_env.vol_surface`
the trading-quoted surface, exactly as `quantark.intraday.value_intraday` takes them. All
positions of one underlying share that market.

## What is not on the grid

A position is listed in `grid.uncovered` with the reason, and is left out of every total,
when the grid cannot carry it exactly. Nothing is approximated to gain coverage.

- Products without a 1D PDE route (digitals, Asians, accumulators, range accruals, …).
- One-touches and double barriers that the PDE prices by expiry replication (no grid march),
  and products whose monitoring has already ended.
- A strike-dependent volatility surface (a smile).
- A position booked on a local-volatility, Heston, SLV or SABR engine. Only positions booked
  on a Black–Scholes engine (analytical, MC, QUAD or PDE) are mapped; `desk_engine` and
  `map_engine` on each position record what was replaced by what.
- FX, MC-only products, rho and a volatility axis are outside this feature.

`query(...).complete` is `False` whenever a position is uncovered, failed its gate or has
cash legs that the map leaves out (`legs_excluded`: the totals are the product claim only).

## Units and signs

| Measure | Per-contract meaning |
|---|---|
| `pv` | claim value at the column instant. It excludes receivables already fixed and cash already paid at the build instant; an `after` column includes cash fixed at that instant |
| `delta`, `gamma` | per unit spot, per unit spot squared |
| `theta` | value change at the same spot to the next later instant on the frozen market. It is not per day: `theta_gap_seconds` says how long the step is |
| `vega` | central difference, per +1 volatility point. This is not the desk one-sided vega |

A total is `Σ quantity × per-contract value` over the covered positions, in position order.
The engine price already carries the contract multiplier, so it is applied nowhere else.
`delta_cash = delta × spot` and `gamma_cash_1pct = gamma × spot² / 100` are reported by `query`.

Theta is NaN at a position's own fixing instants, on its last live instant and on the last
column. A total inherits the NaN.

## Lookup rules

- Linear in `ln S` between spot nodes and linear in calendar time between instants, from the
  earlier instant's `after` column to the later instant's `before` column. A lookup never
  blends across a fixing.
- No extrapolation in spot or time: a point outside the axes raises `ValidationError`.
- At a node the stored value is returned untouched.
- Between two instants, theta is the value change from the query instant to the next
  instant, and `theta_gap_seconds` is the remaining time.
- At a fixing instant, pass `side="before"` (default) or `side="after"`.
- `states={"id": "ki"}` reads a position on its knocked-in branch; `arrears={"id": n}` sets
  a memory Phoenix to `n` missed coupons. Other positions keep their defaults.
- `near_event_level` is set when the spot cell holds a barrier or coupon level of a column
  in use: values there change fastest and interpolation is least accurate.
- `grid.pnl(spot, instant)` is the claim-value change against `(spot0, build instant)`. It
  does not credit cash fixed on the way; `cash_events_between` says when there is some.

## The gate

Positions of one underlying are solved on one shared spatial mesh where they admit it
(vanillas, discrete knock-out barriers, autocallables with discrete knock-in). Continuous
knock-outs and touches, and knock-in barrier options, are solved on their own. Every position is
then compared with the independent intraday PDE route at sample points: now, the first and
last intraday instant and the latest close, each at 90%, 95%, 100%, 105% and 110% of spot.

A sample passes when `|ΔPV| ≤ 1 bp` of the position's notional per contract (initial price ×
multiplier; a DCN's `notional`; a one-touch's payout × multiplier) and
`|Δdelta| ≤ max(1% × |delta|, 1e-3 × multiplier)`. A position that fails on the shared mesh
is solved again on its own. A position that still fails stays on the map and is named in
`gate_failed_positions`; its record holds every sample, so the report shows where it fails.

Tolerances and sample spots are `GridGate` fields on the spec.

**Short-dated positions need a wider solver mesh.** A solver sizes its mesh from the
volatility over the remaining life, so a position a few days from maturity has a mesh
barely wider than the ±10% axis. If the mesh does not hold the axis the position is
uncovered ("outside the solver mesh domain"); if it only just holds it, values near the
axis edge pick up the solver's far-field boundary error and the gate fails. Measured on a
DCN three days from maturity: on the default ±10% axis it is uncovered; on a ±5% axis the
default mesh gives 58 bp of notional at 95% of spot; with `ScenarioGridSpec(min_num_std=8.0)`
it is covered on the ±10% axis with at most 0.002 bp at the sampled spots. Set `min_num_std` when the book holds such
positions; it widens every solver mesh to at least that many standard deviations.

## Build cost

Measured with `test/execution/benchmark_scenario_grid.py` on an Apple-silicon laptop, serial,
one underlying, 52 columns × 81 spots, 21-day horizon. The book is 40 European options, 10
American calls, 20 discrete knock-out barrier calls and 30 snowballs with one to seven
months left.

| 100 positions | Default gate (5 spots) | `GridGate(sample_spots=(1.0,))` |
|---|---|---|
| Build | 805 s | 213 s |
| of which value surfaces | 53 s (snowballs 49 s) | 54 s |
| of which gate | 751 s (2,000 reference valuations) | 159 s (400) |
| Lookup, median | 38 µs | 37 µs |
| Mesh | 78 shared, 22 own | 94 shared, 6 own |
| Gate failed | 22 positions | 6 positions |

Two things stand out.

**The gate is 93% of the default build.** Each sample is one independent PDE valuation, so
the cost scales with positions × sample points. A one-spot gate builds 3.8 times faster, but
it checks only the at-the-money line and so sees fewer of the failures below.

**Positions that mature inside the horizon fail the gate at their last close before
expiry.** Every failure in both runs is at that one sample instant (2026-10-14 15:00 for the
positions expiring on 2026-10-15). The surface is solved once, on a mesh sized at the build
instant; one day before expiry the payoff kink needs a finer mesh than that. The largest
gaps measured are 3.1 bp of notional in PV and 0.025 in delta, at that one column; in a
10-position run the same positions agreed within 0.1 bp at every earlier sample. The flag is per position,
so read the `FAILS AT` column of the report before discounting a flagged position.
Refining the mesh for the columns just before a maturity is the known follow-up.

## Updating a grid during the day

A grid is built once, typically after the previous close. When the book changes during the session,
patch it instead of rebuilding:

```python
from quantark.execution import load_scenario_grid, update_scenario_grid

book = load_scenario_grid(path)
book, report = update_scenario_grid(book, portfolio, spec, at=now, spots={"000852": 6123.4})
book.save(path)            # atomic: the workstation's watcher swaps the new book in on its next poll
```

- `portfolio` is **today's whole book**; its pricing environments must be **the build market** (the
  same valuation instant and market snapshot the grid was built on). `spec` is the build's spec;
  its `fixings` may hold fixings booked after the build (they are read as state, not as amendments).
- `at` is the update instant (timezone-aware). `spots` gives the spot at `at` for every underlying
  that changed; P&L segments close and open there. At a fixing instant they are read on the
  `before` side, as `query` defaults.

The update compares the book with the grid **by position id** through two fingerprints per position:
what the surface was solved from (product, engines, grid config, legs, notional — never the quantity)
and what the build knew of its history (fixings and lifecycle checkpoint up to the build instant).

| Change in the book | What the update does | Cost |
|---|---|---|
| Quantity changed | Reweights the stored surface; the P&L segment closes at `(at, spot)` and reopens there | No solve |
| Gone, or quantity 0 | Banks its P&L in the grid's `realized`; drops the surface | No solve |
| New trade, or terms changed | Solves it alone on its own mesh, on the grid's own time and spot axes, gated as the builder gates | One surface |
| Trade on an underlying the book lacks | Builds that underlying's grid at the book's build instant | That grid's build |
| Knock-in recorded after the build | Switches to the stored `ki` branch | No solve |
| Knock-out recorded after the build | Ends the position at claim value 0; the knock-out cash stays outside the claim | No solve |

**Measured** (commit 4ccc6367, Apple-silicon laptop, one session, load average 5.3 at the start and
2.2 at the end; a desk-shaped book of eleven positions on three index underlyings — seven 24M
snowballs, two 12M phoenix notes, two listed puts — built after the close for the next session,
5-day horizon, 121 spots, 3-spot gate):

| Step | Wall | Surfaces solved |
|---|---|---|
| Build without one 24M daily-knock-in snowball | 412.8 s | 10 |
| Update adding that snowball | 47.4 s | 1 (gate passed) |
| Update resizing one 24M snowball | 241 ms | 0 |
| Update with no change | 223 ms | 0 |

**What it refuses** (before any work, `ValidationError`, the message says a full rebuild is needed): a
naive `at`; `at` before the build or the last update; a changed grid whose last column is before `at`;
a pricing environment that is not the build market; a spec that differs from the build's; a grid
saved before this version (no fingerprints: rebuild once); a missing or off-axis spot for a changed
underlying; an underlying with no pricing environment; for a new underlying, a book whose grids
do not share one build instant, or a new market not at that instant.

**What it leaves uncovered** (listed with the reason; the rest of the update still applies, and
`query(...).complete` turns False): a new trade with an event between columns of the grid ("not a
column of this grid; rebuild to carry it"); a trade that cannot be solved; a knock-in on a product
without a stored `ki` branch; a `ki` branch in force that the booking now says never knocked in; a
lifecycle checkpoint the reconstruction refuses — in particular a **date-only checkpoint for today**, which claims today's close before it has happened. Lifecycle
trackers must write timed checkpoints for intraday events.

**P&L** (`grid.pnl`) counts each position from when its current size entered the book:
`quantity × (value now − opened value) + realized_pnl`, plus what closed positions banked. A grid
never updated gives exactly the old change against the build point. Bookkeeping runs forward only:
asking for an instant before the last update raises. A knock-in moves P&L at the update point by
`quantity × (V_ki − V_alive)` — the event's P&L, not lost. Cash paid on the way (coupons, knock-out
payments) is still not credited; `cash_events_between` says when there was some.

**Same-day notes.** A note whose strike fixing (its `initial_date` close) is after the build instant is
solved as booked and flagged `provisional_terms`; queries list it in `provisional_positions` and
report `complete=False`. Its delta is the fixed-strike delta until the strike close, which overstates
the true pre-strike delta (≈ PV/S for a note struck at the close) — an accepted risk until the
overnight rebuild replaces it. Rebooking its provisional terms re-solves it.

**One writer.** Exactly one process should update and save a given artifact; the save is atomic
(temporary file in the target's directory, then `os.replace`, keeping the file's mode), so readers
never see a partial file. Changes not listed above, or many of them, are a reason to rebuild.

**While it solves.** A new or amended trade takes tens of seconds to solve, and until the patched grid is saved
every reader sees the book before the booking: a hedge sized then leaves the booking out. Update a saved grid with
`update_scenario_grid_file(path, portfolio, spec, *, at, spots, underlyings=None, label=None, heartbeat=5.0)`: it
loads, updates and saves `path`, and before its first solve writes a pending marker beside it,
`<path>.pending.json` (`PendingUpdate`: state, update instant, the underlyings it changes, what is being solved,
`done` of `total`, a wall-clock heartbeat every `heartbeat` seconds, the writer's pid and host, `label`). The marker
is removed once the save is done. An update with nothing to solve writes none. If the update raises, the marker
stays in state `failed` with the error and the artifact is untouched. It goes when a later update of the same
file succeeds, or when a book is saved over the file (tonight's rebuild clears a failed or stalled update). `read_pending(path)` reads it, and an unreadable marker reads as `failed`. The workstation alerts on it
(see its guide); a pending marker whose heartbeat is older than the reader's limit reads as stalled.
`update_scenario_grid(..., progress=callback)` sends the same steps (`UpdateProgress`) to a writer of your own.

## Artifact

`book.save(path)` writes one `.npz` atomically: the arrays plus a JSON manifest validated by
[`schemas/scenario-grid.v1.schema.json`](schemas/scenario-grid.v1.schema.json). Loading
needs numpy only and imports no pricing engine. Arrays come back bit for bit and read-only.
The incremental-update keys (fingerprints, P&L segments, `realized`, `updated_at`) are optional:
artifacts saved before them load unchanged, and only `update_scenario_grid` refuses them.

## Report

`render_scenario_grid_report(book, path)` writes one self-contained HTML file: a heatmap and
a table per measure, the gate table, the uncovered list, the provenance panel and an in-page
lookup that applies the rules above to the totals at default states. The Python `query` is
the authority; the page is for reading.

To read a saved artifact live in the browser, with prices and a horizon slider, see the [workstation guide](../workstation/README.md).
