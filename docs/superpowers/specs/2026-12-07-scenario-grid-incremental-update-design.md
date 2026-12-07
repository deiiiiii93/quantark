# Scenario grid: incremental book update — design

Date: 2026-12-07. Status: draft for owner approval.
Builds on: `2026-12-05-workstation-shell-scenario-grid-design.md` (the grid, its artifact, the workstation) and
commit 0c88271a (branch `perf/scenario-grid-cache-hash`, the 9x build speed-up), which this work branches from.

## Intent

The desk builds the scenario grid once, after the previous close, and reads it all day on the workstation
(`grid.query`, ~38 µs, no solve; the HEDGE screen sizes futures from its delta and shows options P&L from
`grid.pnl`). The book changes several times a day. Today the only way to show a change is `build_scenario_grid`
again: every position on the underlying is re-solved and re-gated, minutes for a snowball-heavy underlying. Most
changes need far less: a resize or an unwind changes a scalar; a new trade needs one solve of that trade.

## Owner decisions (2026-12-07)

| # | Decision |
|---|---|
| O1 | Option B: an incremental update API. |
| O2 | The caller hands **today's whole book**; the update finds the differences itself. |
| O3 | **Compare and patch** (not rebuild-with-reuse, not an overlay file). |
| O4 | P&L counts **each position from when it entered the book**, at map value: an add from its booking, an unwind keeps its P&L up to the unwind, a resize re-weights only from the resize on (quantity history with the spot at each change). Trade price vs mark (day-one P&L) stays outside the grid. |
| O5 | An intraday lifecycle event recorded by the booking (a continuous knock-in hit, a knock-out, a touch) is a **state change, not an amendment**: switch to the stored branch (`ki`) and report it; where the grid stores no branch for it (knocked out, touched), the position ends. |
| O6 | Same-day notes (struck at today's close) are accepted **with the provisional terms the booking gives** and solved as booked (P1), flagged provisional. **Accepted risk:** before its strike close such a note's map delta is that of a note already struck at the provisional level (≈ 0.5–0.8 per unit index near the money), while the true pre-strike delta is ≈ PV/S (every term scales with the close). The exact pre-strike treatment (P2/P3) was offered and declined. |

## Goals

1. `update_scenario_grid(book, portfolio, spec, *, at, spots)` returns a new `ScenarioGridBook` and an
   `UpdateReport`; the input book is never mutated.
2. Compared by `position_id` (rules below): unwound, resized, added, amended, state-changed, unchanged.
3. Unchanged positions are kept byte for byte (arrays, gate record, every field except P&L bookkeeping, which
   does not change for them either).
4. Added/amended positions are solved alone, on their own mesh, at the build market, on the grid's existing
   columns, and gated exactly as the builder gates them.
5. `grid.pnl` follows O4 everywhere it is used (the HEDGE screen needs no change).
6. The artifact is written atomically so the running workstation swaps it in without ever reading a torn file.

## Non-goals

- Re-marking the market intraday (a vol/rate/carry re-mark is a full rebuild).
- Persisting the build market inside the artifact (it stays numpy-only, engine-free); the caller reconstructs it
  (the case study does: `build_book()` from the cached `market.json`).
- Re-binding the shared mesh; added positions go on their own mesh.
- Concurrency control between two simultaneous updaters (one writer per artifact, documented).
- Parallel solving; day-one P&L; a correct pre-strike model for same-day notes (O6).

## Anti-goals (failure even if it "works")

- A trade whose terms changed but whose id did not, still shown with its old surface.
- A position solved on another market than the build market and summed with the others.
- Covering a trade the grid cannot carry by an approximation the desk is not told about: it is uncovered with the
  reason, or (O6) flagged provisional; `query(...).complete` is False in both cases.
- Changing the numbers of positions that did not change.
- A hedge left without an instruction: an underlying whose positions all unwind stays in the book as an empty
  grid (option delta 0, HEDGE target 0 lots), never dropped.

## Constraints found in the code (verified by a builder check)

- The artifact holds the build market's fingerprint (`market_snapshot_id`) and the calendar/profile identities and
  axis/gate settings in provenance — not the market, and not `pde_params`, `fixings`, `shared_mesh_points`.
- The time axis is shared per underlying and contains every position's fixing instants as paired before/after
  columns (`merge_event_instants`).
- Shareable positions are solved on one mesh bound from all of them (`bind_shared_surface_layout`).
- Totals are the position-order sum of quantity × per-contract value (`aggregate.total`).
- `save_scenario_grid` writes in place. The watcher waits for (mtime, size) to be stable across two polls and
  retries a failed load.
- `IntradayValuationContext.identity` fingerprints the product (snapshotted before pricing), fixings, lifecycle
  reconstruction/checkpoint, calendar, profile, phase and market. `prepare_surface` solves (prices the route);
  fingerprinting must not.
- `reconstruct_lifecycle` refuses a checkpoint dated after the valuation instant and a fixing for an event not yet
  determined then (`intraday/provisional.py`).
- `_engine_for` maps every Black-Scholes desk engine to `solver_type(spec.pde_params)`; the desk engine class is
  recorded as `PositionGrid.desk_engine`.
- The scenario-grid v1 JSON schema has no `additionalProperties: false` on positions: new optional fields need no
  schema bump. A product whose `initial_date` is after the build instant prepares as covered (checked).
- The HEDGE screen's options P&L is `grid.pnl(spot, now)` (`workstation/screens/hedge/view.py`).

## Approaches considered

1. **Compare and patch** — chosen (O3). Diff by id; patch scalars; solve only added/amended positions through the
   builder's per-position path (`_prepare` → `_solve_position` with `layout=None`).
2. **Rebuild with reuse** — shared-mesh membership changes alter the mesh, so it re-solves most of the book or
   drops the shared mesh. Rejected.
3. **Overlay file** — two files to keep in step; loader, workstation and schema learn merging. Rejected.

## Design

### API (`quantark.execution`, re-exported like `build_scenario_grid`)

```python
new_book, report = update_scenario_grid(book, portfolio, spec, *, at, spots, underlyings=None)
```

- `book`: a `ScenarioGridBook` (typically `load_scenario_grid(path)`).
- `portfolio`: today's whole book; `portfolio.pricing_environments[u]` must be **the build market** of `u`.
- `spec`: the build's `ScenarioGridSpec` (same calendar, profile, axes, gate, `pde_params`, …; `fixings` as the
  booking has them now — fixings dated after the build are read as state, below).
- `at`: aware timestamp of the update (≥ the build instant, ≥ the last update's `at`, ≤ the grid's last column).
- `spots`: underlying → spot at `at`, for every underlying with a change; it must lie inside that grid's spot
  axis (else refuse: the grid cannot value the change; rebuild).
- `underlyings`: optional restriction, as in the builder.
- Returns a new book and an `UpdateReport` (frozen dataclass): per underlying the ids `added`, `amended`,
  `resized` (old/new quantity), `unwound`, `state_changed` (id → new branch or "ended"), `provisional`,
  `newly_uncovered` (id → reason), `unchanged`, the realized P&L booked by this update, `solve_seconds`; plus
  `wall_seconds`.

`save_scenario_grid` (and `book.save`) writes to a temporary file in the target's directory and `os.replace`s it,
for every save (the evening build too).

### Refusals (raise `ValidationError`, nothing returned or written)

Per touched underlying, before any work:
- the market: `env.valuation_date == grid.built_at` and `market_snapshot_id(env)` equals the recorded one;
- the spec: every spec field recorded in provenance matches, and a new provenance entry `spec_fingerprint`
  (covering `pde_params` and `shared_mesh_points`, which provenance lacks) matches;
- `at` and `spots` as above;
- an artifact without per-position fingerprints (saved before this change): "rebuild once with this version".
The message names the first mismatch and says a full rebuild is needed.

### Fingerprints (new, two per position)

Stored on `PositionGrid` and `UncoveredPosition`, written by the builder for every position and by the update for
every position it solves; saved in the manifest.

- `terms_fingerprint`: the product (`value_tree` of the product as booked, snapshotted like `_snapshot_request`
  does), the desk engine's class (so a switch to Heston/LV/SLV, which the map cannot carry, is seen; a switch
  between two BSM engines re-solves harmlessly), the map engine class and its resolved grid config, whether the
  position has cash legs, `unit_notional`, `contract_multiplier`. Not quantity.
- `state_fingerprint`: the lifecycle checkpoint and the fixings **as of the build instant** (fixings with a
  timestamp ≤ `built_at`; the checkpoint when its as-of is ≤ `built_at`).

Computed without solving (no `prepare_surface`). Must be stable across processes, across object identity and
across the product having been priced (test 5).

### Diff rules (per underlying)

| grid | book | result |
|---|---|---|
| id; T, S | id; T, S; q ≠ 0 | unchanged, or **resized** if q differs (P&L segment closes, new one opens at `at`) |
| id; T | id; T' ≠ T | **amended**: close and drop the old (realized P&L kept), solve the new as added |
| id; T, S | id; T, S' ≠ S, checkpoint after the build | **state change** (O5), below |
| id; T, S | id; T, S' ≠ S, no later checkpoint | **amended** (history before the build was corrected) |
| id | absent, or q = 0 | **unwound**: close (realized P&L kept), drop the surface |
| absent | id | **added**: solve |
| uncovered id; T, S | id; T, S | kept uncovered as is |

Kept positions keep their order; added/amended positions are appended in book order (totals may differ from a full
rebuild's at rounding level as well as by mesh — documented). An underlying whose positions all unwind stays as an
empty grid. A position on an underlying the grid lacks: that underlying is built fresh with
`build_scenario_grid(..., underlyings=[u])` at the supplied market, whose `valuation_date` must equal the book's
build instant; its P&L segments open at `at`, `spots[u]`.

### State changes (O5)

The booking's lifecycle state carries a checkpoint dated after the build. Read its outcome (`alive`,
`knocked_in`, `knocked_out` on `AutocallableLifecycleState` / `BarrierLifecycleState`):
- no event (alive, not knocked out, knocked in only if the position's default branch already is `ki`) → unchanged
  (a routine checkpoint roll is not a change);
- knocked in, and the position stores a `ki` branch it is not yet on → the open segment closes at (`at`,
  `spots[u]`) on the alive branch and a new one opens there on the `ki` branch **at the alive branch's value**, so
  the jump between the branches is counted as P&L, not lost; default branch becomes `ki` (stored surface, no
  solve); report `state_changed: ki`;
- knocked out, or no longer alive → the position ends: its segment closes at (`at`, `spots[u]`) on its branch,
  the surface is dropped; report `ended` (cash paid at the event stays outside the claim, as everywhere);
- knocked in with no stored `ki` branch (a knock-in barrier option becomes a vanilla: still a live claim), or any
  other post-build state → uncovered with the reason "lifecycle moved past the build in a way the map does not
  carry; rebuild".

### Added and amended positions

Solved through the builder path on the grid's axes: instants reconstructed from `grid.columns` (a timestamp with
BEFORE and AFTER columns is paired), taus, `col_instant`, `after`, spots from the grid; `_prepare` then
`_solve_position(cand, layout=None, shared_failed=False, ...)`; `mesh="own"`; the builder's gate.
- **Column check**: every event timestamp of the plan must already be a paired instant; else uncovered with
  "fixes at <ts>, not a column of this grid; rebuild to carry it". The rest of the update still applies.
- Any solve failure → uncovered with the reason, rest applies (as in the builder).
- **Provisional (O6)**: a product whose `initial_date` (strike fixing) is after the build instant is solved as
  booked and gets `provisional_terms=True`; a later booking update of its provisional terms changes its
  `terms_fingerprint` and re-solves it (one solve). The query lists it in a new `provisional_positions` and
  reports `complete=False` while it is on the map. The overnight rebuild replaces it with the actual terms.

### P&L bookkeeping (O4)

Each `PositionGrid` gains an open segment — `opened_at`, `opened_spot`, `opened_value` (per-contract claim at
opening, default branch) — and `realized_pnl`; each `UnderlyingScenarioGrid` gains `realized` (closed positions:
`(position_id, amount, closed_at)`) and `updated_at` (the last update's `at`, None before any).
- Build: every position opens at (`built_at`, `spot0`) with `opened_value` read by the same lookup `pnl` uses
  today, `realized_pnl = 0`.
- Closing a segment at (`at`, S): `quantity × (V(S, at) − opened_value)` → `realized_pnl` (resize, branch switch)
  or the underlying's `realized` (unwind, amend, end), V the per-contract claim on the branch in force.
- `pnl(spot, instant)` = (Σ quantity × V(spot, instant), as `query`) − (Σ quantity × `opened_value`, position-order
  sum) + Σ `realized_pnl` + Σ `realized`. For a grid never updated this is bitwise today's
  `there.pv − here.pv`. An instant earlier than `updated_at` raises (the bookkeeping is forward-only). An artifact
  saved before this change (no `opened_value`) reads its opening values from the lookup at (`spot0`, `built_at`).
- `pnl` still excludes cash fixed on the way (`cash_events_between` unchanged).

### Provenance

Each updated underlying's provenance gains `updates`: appended per update `{"at", "spot", "added", "amended",
"resized", "unwound", "state_changed", "provisional", "uncovered"}`. `built_at`, `spot0`, `market_snapshot_id`
stay the build's. Each `PositionGrid` gains `added_at` (None for build positions).

### Workstation

Atomic saving is the only required change; the watcher swaps the new book in on its next stable poll. HEDGE's
P&L becomes correct through `grid.pnl`. Optional: SGRID marks added/provisional positions.

## Acceptance tests

1. **No-op**: build, update with the identical book → all unchanged, zero solves, arrays byte-equal, manifest equal
   except `updates`.
2. **Resize**: no solve; totals use the new quantity; arrays byte-equal; `pnl` = old quantity's P&L to `at` + new
   quantity's from `at` (hand-computed from the map).
3. **Unwind**: surface dropped; `pnl` keeps its P&L to `at`; totals exclude it; others byte-equal.
4. **Add**: snowball fixing on existing closes → own mesh; arrays byte-equal to solving that position alone with
   the same spec, market and axes; gated; others byte-equal; `pnl` counts it from `at`.
5. **Amend / stability**: changed KI barrier → re-solved; an equal product re-created as a new object, or priced
   before the update → not re-solved.
6. **State change**: continuous-KI note with a booking checkpoint after the build reporting KI → default branch
   `ki`, no solve; a knock-out → ended, P&L closed, surface dropped.
7. **Column miss**: uncovered with the reason; other changes in the same update applied; `complete` False.
8. **Provisional**: same-day note → solved as booked, flagged, `complete` False; changing its provisional
   `initial_price` re-solves it.
9. **Refusals**: other market, other `valuation_date`, other spec field, `spots` off-axis, `at` out of range, old
   artifact → `ValidationError`, nothing written.
10. **All unwound**: empty grid kept; HEDGE target 0 lots; SGRID does not raise.
11. **New underlying**: built fresh at the build market; P&L from `at`.
12. **Atomic save + round trip**: the target is always a valid artifact; fingerprints, segments, `realized`,
    `added_at`, `provisional_terms`, `updates` survive save → load; old artifacts still load (and are refused
    for update).
13. **Measured**: one added 24M daily-KI snowball ≈ one position's build time (~48 s at 0c88271a); a resize-only
    update well under a second plus save — both measured, provenance stated.

## Left to the builder

- Field names of `UpdateReport` and its `__str__`; how `instants` are reconstructed (or stored in provenance).
- `value_tree` vs `canonical_tree` for the fingerprints (stability is tested either way).
- How the lifecycle checkpoint's outcome (knocked in / terminated) is read per family.
- Docs: "Updating a grid during the day" in `docs/execution/scenario-grid.md` (including O6's accepted risk), a
  case-study stage showing an intraday add/resize/unwind on the HEDGE screen, schema notes.

## Calls made by the author (owner to check)

- An underlying whose positions all unwind stays as an empty grid (HEDGE target 0 lots).
- The fingerprint includes the desk engine class and the cash-legs flag.
- Provisional positions make `query(...).complete` False.
- `pnl` at an instant before the latest update raises.
- Atomic writing becomes the default for every save.
- Refusal of the whole update on market/spec/`at`/`spots` mismatch; per-position problems never refuse the update.

## Amendments after the design review (2026-12-07) — these supersede the sections above where they differ

- **A1 (KI switch P&L).** At the switch `realized_pnl += quantity × (V_alive(S, at) − opened_value)` and the new
  segment opens with `opened_value = V_alive(S, at)` on `ki`, so afterwards the position contributes
  `quantity × (V_ki(s, t) − v0)` (telescoping) and `pnl` at (S, at) itself moves by exactly
  `quantity × (V_ki(S, at) − V_alive(S, at))`: the jump IS the event's P&L. Tests assert the jump and the
  telescoping, not continuity.
- **A2 (closed ids).** The grid remembers every closed id in `realized` (`RealizedPnl.position_id`). Diff rows added:
  grid-absent id with quantity 0 in the book → ignored; a closed id whose book entry has quantity 0 or a terminated
  lifecycle (knocked out / not alive) → ignored; a closed id back with quantity ≠ 0 and alive → added.
- **A3 (build-time inputs for solves).** Every `_prepare` the update runs (added, amended, new underlying) gets the
  position's fixings with timestamp ≤ `built_at` only, and its lifecycle state only when the checkpoint instant is
  ≤ `built_at` (else `lifecycle_state=None`); a later checkpoint is then applied by the O5 rules after the solve.
  The fresh build of a new underlying gets the same filtered fixings/states.
- **A4 (state fingerprint never raises on a later checkpoint).** The checkpoint instant is computed with
  `checkpoint_instant_of(position, spec, at)` (valuation `at`) and compared with `built_at`; a later checkpoint
  gives the marker `"after-build"`. The state part uses `quantark.intraday.provisional.lifecycle_state_fingerprint`.
  Any raise on the STATE side routes the position to uncovered "lifecycle moved past the build in a way the map
  does not carry; rebuild" — never to amended.
- **A5 (axis kinds).** The builder stores each axis instant `(timestamp, kind, paired)` in provenance
  `axis_instants`; the update rebuilds `instants` from it (the gate samples by kind), and taus/col_instant/after
  exactly as the builder computes them. Test: rebuilt axes equal the builder's own (kind included, taus bitwise).
- **A6 (column check window).** Only plan events with `built_at ≤ timestamp ≤ last axis instant` must be paired
  instants; events beyond the axis are not columns by design.
- **A7 (ended value).** A position that ends (knocked out, touched, not alive) closes at claim value 0:
  realized `quantity × (0 − opened_value) + realized_pnl`; cash paid at the event stays outside the claim.
  `RealizedPnl` gains `cash_outside: bool`; `pnl(...).cash_events_between` is True when any realized entry has it.
- **A8 (provisional test).** `is_provisional(product, spec, built_at)`: the strike fixing instant
  `spec.session_calendar` close of `initial_date` is later than `built_at` (a pre-open build on the strike day is
  provisional).
- **A9 (zero-quantity placeholders).** `UncoveredPosition` gains `zero_quantity: bool`; such an entry is tried as
  added once the book gives it quantity ≠ 0.
- **A10 (P3s).** Cross-process stability tests for terms and state fingerprints too; "priced before" is done via
  `value_intraday` (aware env); AC15's bitwise guarantee excludes the new `complete=False` for provisional
  positions; O5 tests include a timed intraday checkpoint in (built_at, at] and a date-only checkpoint for today
  (refused at `at` → uncovered "rebuild", documented: desk trackers must write timed checkpoints for intraday
  events); an uncovered re-try with the same reason is reported unchanged; atomic save keeps the target file's
  mode (0644 for a new file); `source.py`'s docstring updated; measured numbers in public docs name no desk trade;
  a new underlying requires every existing grid's `built_at` to be equal and its market's `valuation_date` to
  match.
