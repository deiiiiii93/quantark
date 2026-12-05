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

## Artifact

`book.save(path)` writes one `.npz`: the arrays plus a JSON manifest validated by
[`schemas/scenario-grid.v1.schema.json`](schemas/scenario-grid.v1.schema.json). Loading
needs numpy only and imports no pricing engine. Arrays come back bit for bit and read-only.

## Report

`render_scenario_grid_report(book, path)` writes one self-contained HTML file: a heatmap and
a table per measure, the gate table, the uncovered list, the provenance panel and an in-page
lookup that applies the rules above to the totals at default states. The Python `query` is
the authority; the page is for reading.

To read a saved artifact live in the browser, with prices and a horizon slider, see the [workstation guide](../workstation/README.md).
