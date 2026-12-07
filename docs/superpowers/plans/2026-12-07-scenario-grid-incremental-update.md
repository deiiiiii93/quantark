# Scenario Grid Incremental Update Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `update_scenario_grid(book, portfolio, spec, *, at, spots)` patches a saved scenario grid for intraday book
changes — resizes and unwinds without a solve, added/amended trades solved alone at the build market, P&L counted
from when each size entered the book, intraday lifecycle events read as state changes.

**Architecture:** A new `quantark/execution/scenario_grid/update.py` diffs today's book against the grid by
`position_id` using two per-position fingerprints (new `fingerprint.py`, written by the builder), patches scalars,
and solves new positions through the builder's own `_prepare` / `_solve_position` on the grid's existing axes.
`PositionGrid` gains P&L segment fields; `query.pnl` sums segments; the artifact stores the new fields as optional
manifest keys and is written atomically.

**Tech Stack:** Python 3.10–3.13, numpy, pytest (`-n auto`), quantark intraday PDE route.

**Spec:** `docs/superpowers/specs/2026-12-07-scenario-grid-incremental-update-design.md` (owner decisions O1–O6;
**Amendments A1–A10 at its end supersede earlier sections**).
Branch `feat/scenario-grid-update` from main 0c88271a.

## Global Constraints

- Canonical `quantark.*` imports only; comparisons via `quantark.util.numerical` (`is_zero`, `is_close`, …), no raw
  tolerances.
- `contracts.py`, `artifact.py`, `query.py`, `aggregate.py` stay engine-free (numpy + stdlib + contracts): a saved
  grid loads and queries without importing an engine. Engine imports only inside `builder.py`, `fingerprint.py`,
  `update.py` (lazily inside functions, as `builder.py` does).
- Schema stays `scenario-grid/v1`; every new manifest key is optional on load; artifacts saved before this change
  load unchanged (and are refused for update).
- A grid that was never updated: every existing value, query, total and `pnl` result is **bitwise** unchanged.
- Unchanged positions in an update: arrays, gate record and every field byte-identical (`tobytes()` equal).
- Run tests with `.venv/bin/python -m pytest …` from the repo root. Full suite before the final review.
- Commit by pathspec only (`git commit -- <paths>`); the index is shared with other sessions.
- `docs/` is excluded in `.git/info/exclude`: new or changed docs need `git add -f`.
- Never commit anything under `example/case_studies/` (desk-session data stays untracked).
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. An update whose `at` is exactly a fixing instant (a close): reads use the `before` side, as `query` defaults —
   pinned in Task 4.
2. A position id that moves to another underlying in the book: unwind on the old grid + add on the new — Task 5.
3. Two updates in a row through save → load (the second reads the first's fingerprints, segments and
   `updated_at`) — Task 5.
4. `spots` missing for an underlying that has changes (refuse) or carrying an extra underlying (ignored) — Task 4.
5. An old artifact (no `opened_value`) asked for `pnl`: bitwise today's result — Task 2.

---

### Task 1: Contract fields, artifact round trip, atomic save

**Files:**
- Modify: `quantark/execution/scenario_grid/contracts.py` (PositionGrid, UncoveredPosition, UnderlyingScenarioGrid,
  GridExposure; new `RealizedPnl`)
- Modify: `quantark/execution/scenario_grid/artifact.py` (`_position_manifest`, `_position`, `_underlying`,
  `save_scenario_grid`)
- Test: `test/execution/test_scenario_grid_artifact.py`

**Interfaces:**
- Produces (all with defaults, appended after existing fields so existing constructors keep working):
  - `PositionGrid`: `terms_fingerprint: str = ""`, `state_fingerprint: str = ""`, `added_at: Optional[datetime] =
    None`, `provisional_terms: bool = False`, `opened_at: Optional[datetime] = None`, `opened_spot:
    Optional[float] = None`, `opened_value: Optional[float] = None`, `realized_pnl: float = 0.0`
  - `UncoveredPosition`: `terms_fingerprint: str = ""`, `state_fingerprint: str = ""`
  - `@dataclass(frozen=True) class RealizedPnl: position_id: str; amount: float; closed_at: datetime`
  - `UnderlyingScenarioGrid`: `realized: Tuple[RealizedPnl, ...] = ()`, `updated_at: Optional[datetime] = None`
  - `GridExposure`: `provisional_positions: Tuple[str, ...] = ()`
  - `save_scenario_grid(book, path) -> Path` writes atomically (temp file in the target directory, `os.replace`).

- [ ] **Step 1: Write the failing tests** in `test_scenario_grid_artifact.py`:
  - `test_new_position_fields_round_trip`: a grid whose positions carry every new field (fingerprints, `added_at`
    aware, `provisional_terms=True`, opened_* values, `realized_pnl=-12.5`) and whose underlying carries
    `realized=(RealizedPnl("gone", 3.25, <aware ts>),)` and `updated_at` → `save` → `load` → each field equal
    (floats `==`, timestamps `==`).
  - `test_an_artifact_without_the_new_keys_loads_with_defaults`: save, strip the new keys from the manifest JSON
    (rewrite the `.npz` with the edited manifest), load → `terms_fingerprint == ""`, `opened_value is None`,
    `realized == ()`, `updated_at is None`.
  - `test_save_is_atomic`: save a book to `p`; monkeypatch `numpy.savez_compressed` to write a few bytes then
    raise; a second save to `p` raises; `load_scenario_grid(p)` still returns the first book; no other file left in
    `p.parent`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest test/execution/test_scenario_grid_artifact.py -v` — the three new
  tests FAIL (unknown fields / non-atomic write).
- [ ] **Step 3: Implement** the fields above; manifest keys `terms_fingerprint`, `state_fingerprint`, `added_at`
  (ISO or null), `provisional_terms`, `opened_at` (ISO or null), `opened_spot`, `opened_value` (`_enc` or null),
  `realized_pnl` per position; `fingerprints` on uncovered entries; `realized` (list of objects) and `updated_at`
  per underlying. Loader reads each with `.get(key, default)`. Atomic save via
  `tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False)` and
  `os.replace`, removing the temp file on any exception.
- [ ] **Step 4: Run** the artifact test file and `test/execution/test_scenario_grid_*.py test/workstation/` — all
  PASS.
- [ ] **Step 5: Commit** (`git add` the three paths; message `feat(scenario-grid): update fields on the grid
  contracts, optional in the artifact; atomic save`).

---

### Task 2: Segment P&L, provisional completeness, per-contract claims

**Files:**
- Modify: `quantark/execution/scenario_grid/query.py` (`_Lookup`, `query`, `pnl`; new `position_claims`)
- Test: `test/execution/test_scenario_grid_query.py`

**Interfaces:**
- Produces: `position_claims(grid, spot, timestamp, *, side=None) -> Dict[str, float]` — per-contract PV per
  position id on its default state, read exactly as `query` reads (same `_locate_time`/`_locate_spot`).
- `pnl(grid, spot, timestamp, ...)` = `there.pv − opened + Σ p.realized_pnl + Σ r.amount for r in grid.realized`,
  where `opened` is the position-order `np.cumsum` of `quantity × opened_value` (an `opened_value` of None reads
  `position_claims(grid, spot0, built_at)` for that position). Raises `ValidationError` when `timestamp <
  grid.updated_at`.
- `query(...).provisional_positions` lists `provisional_terms` ids; `complete` is False when any.

- [ ] **Step 1: Write the failing tests** (synthetic grids, as the file's `_grid`/`_position` helpers build them):
  - `test_pnl_of_a_never_updated_grid_is_bitwise_unchanged`: with `opened_value` set as the builder sets it and
    with it None → both `== there.pv - here.pv` computed the old way (`==`, not close).
  - `test_pnl_counts_realized_and_segments`: position A opened at (t1, s1) with `opened_value` v, `realized_pnl`
    r, grid `realized` (x) → `pnl(s, t)` equals `qA*(V_A(s,t) - v) + qB*(V_B - vB) + r + x` within
    `is_close(rel_tol=1e-15)`.
  - `test_pnl_before_the_last_update_raises`: `updated_at = t2`, ask `t1 < t2` → `ValidationError`.
  - `test_a_provisional_position_makes_the_exposure_incomplete`: `provisional_positions == ("p",)`,
    `complete is False`.
  - `test_position_claims_match_query_per_contract`: equals `per_position[pid]["pv"] / quantity` at a node and
    between nodes (time and spot), and at a fixing instant reads the `before` side.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest test/execution/test_scenario_grid_query.py -v` — FAIL.
- [ ] **Step 3: Implement.** Keep the never-updated path bitwise: compute `opened` as `0.0 +
  np.cumsum(quantity * opened_values)[-1]` in position order (matching `query`'s sum), and add the realized terms
  only after (adding `0.0` leaves the value bitwise).
- [ ] **Step 4: Run** `test/execution/test_scenario_grid_*.py test/workstation/` — PASS (HEDGE `options_pnl`
  unchanged).
- [ ] **Step 5: Commit** (`feat(scenario-grid): P&L by segment since each size entered the book`).

---

### Task 3: Fingerprints, and the builder writes them with the opening P&L values

**Files:**
- Create: `quantark/execution/scenario_grid/fingerprint.py`
- Modify: `quantark/execution/scenario_grid/builder.py` (`_solve_position`, `_build_underlying`, uncovered entries)
- Create: `test/execution/scenario_grid_helpers.py` (move `sse_calendar`/`sse_sessions` fixture bodies as plain
  functions `sse_calendar()`, `sse_sessions(cal)`, plus `_position`, `_history`, `_spec`, `TS`, `T0`, `DESK` from
  `test_scenario_grid_build.py`, which then imports them — no behaviour change)
- Test: `test/execution/test_scenario_grid_fingerprint.py`

**Interfaces:**
- Produces in `fingerprint.py`:
  - `terms_fingerprint(position, env, spec) -> str` — sha256 hex (`quantark.execution.cache.fingerprint`) of
    `value_tree` over: the product; `type(position.engine)` module + qualname (or None); the map engine class and
    `value_tree(engine.grid_binder.config)` from builder `_engine_for(position, spec)`; `bool(getattr(position,
    "cash_legs", None))`; builder `_gate_notional(position, env)`; the product's `contract_multiplier`.
    Never the quantity. Raises whatever `_engine_for` / `_gate_notional` raise.
  - `state_fingerprint(position, spec, built_at, at=None) -> str` — over the position's fixings in `spec.fixings`
    with timestamp ≤ `built_at` as sorted `(iso_utc, value)`, and `lifecycle_state_fingerprint(state)` (from
    `quantark.intraday.provisional`) when its checkpoint instant — `checkpoint_instant_of(position, spec, at or
    built_at)` — is ≤ `built_at`, else the marker `"after-build"` (spec A4).
  - `checkpoint_instant_of(position, spec, at) -> Optional[datetime]` — via
    `quantark.intraday.provisional.checkpoint_instant(state, spec.session_calendar, at, spec.event_phase)`; None
    without a lifecycle state or valuation point.
  - `spec_fingerprint(spec) -> str` — over `value_tree(dataclasses.replace(spec, fixings=None))`.
  - `is_provisional(product, spec, built_at) -> bool` — `spec.session_calendar.close_at(initial_date.date())` later
    than `built_at` (spec A8; test a pre-open build on the strike day).
  - Builder also writes provenance `axis_instants`: `[(iso timestamp, kind, paired), ...]` (spec A5).
- Builder writes: `PositionGrid.terms_fingerprint/state_fingerprint/provisional_terms`; after all positions of an
  underlying are solved, `opened_at=built_at`, `opened_spot=spot0`, `opened_value` = that position's per-contract
  PV from Task 2's `position_claims(grid, spot0, built_at)` on the assembled grid; `UncoveredPosition` fingerprints when computable (empty strings otherwise);
  provenance `spec_fingerprint`.

- [ ] **Step 1: Write the failing tests** in `test_scenario_grid_fingerprint.py` (small book: one European call on
  `EuropeanPDESolver`, one 7-month `dated_snowball` on `SnowballPDESolver` with `_history` fixings; build once,
  module scope):
  - `test_terms_fingerprint_ignores_quantity_and_object_identity`: deep-copied position with another quantity →
    equal; a re-created equal product → equal; the same position after it was valued through `value_intraday` → equal; both fingerprints equal across two
    `subprocess` runs (spec A10).
  - `test_terms_fingerprint_sees_terms_engine_model_and_legs`: KI barrier 75 → 74 differs; desk engine
    `SnowballPDESolver` → `SnowballMCEngine` differs; `cash_legs=[object()]` differs; `spec.pde_params` changed
    differs.
  - `test_state_fingerprint_reads_only_what_the_build_knew`: a fixing appended after `TS` → equal; a fixing before
    `TS` changed → differs.
  - `test_spec_fingerprint_is_stable_across_processes`: compute in a `subprocess.run([sys.executable, "-c", …])`
    that rebuilds the same spec from the helpers → equal string.
  - `test_the_builder_writes_fingerprints_opening_values_and_spec_fingerprint`: every position's fingerprints
    equal `terms_fingerprint(p, env, spec)` / `state_fingerprint(p, spec, TS)`; `opened_at == TS`, `opened_spot ==
    spot0`; `opened_value == grid.query(spot0, TS).per_position[pid]["pv"] / quantity` within `is_close`, and
    `provenance["spec_fingerprint"] == spec_fingerprint(spec)`.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest test/execution/test_scenario_grid_fingerprint.py -v` — FAIL
  (module missing).
- [ ] **Step 3: Implement** `fingerprint.py` and the builder writes. If the "after pricing" stability test fails,
  find the attribute pricing mutates and exclude it by name in `terms_fingerprint` (never weaken the test).
- [ ] **Step 4: Run** the new file plus `test/execution/test_scenario_grid_build.py` — PASS.
- [ ] **Step 5: Commit** the five paths (`feat(scenario-grid): position and spec fingerprints written by the
  builder`).

---

### Task 4: `update_scenario_grid` — checks, report, scalar changes

**Files:**
- Create: `quantark/execution/scenario_grid/update.py`
- Modify: `quantark/execution/scenario_grid/__init__.py`, `quantark/execution/__init__.py` (export
  `update_scenario_grid`, `UpdateReport`, `UnderlyingUpdate`, `RealizedPnl`)
- Create: `test/execution/test_scenario_grid_update.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass(frozen=True)
  class UnderlyingUpdate:
      underlying: str
      added: Tuple[str, ...] = ()
      amended: Tuple[str, ...] = ()
      resized: Mapping[str, Tuple[float, float]] = field(default_factory=dict)   # id -> (old, new)
      unwound: Tuple[str, ...] = ()
      state_changed: Mapping[str, str] = field(default_factory=dict)            # id -> "ki" | "ended"
      provisional: Tuple[str, ...] = ()
      newly_uncovered: Mapping[str, str] = field(default_factory=dict)          # id -> reason
      unchanged: Tuple[str, ...] = ()
      realized: float = 0.0
      solve_seconds: float = 0.0

  @dataclass(frozen=True)
  class UpdateReport:
      at: datetime
      underlyings: Mapping[str, UnderlyingUpdate]
      wall_seconds: float

  def update_scenario_grid(book, portfolio, spec, *, at: datetime, spots: Mapping[str, float],
                           underlyings: Optional[Iterable[str]] = None) -> Tuple[ScenarioGridBook, UpdateReport]
  ```
- Refusals (`ValidationError`, before any work, per touched underlying): naive `at`; `at` before `built_at`, before
  `updated_at`, or after the last column; `env.valuation_date != built_at`; `market_snapshot_id(env)` ≠
  provenance; `spec_fingerprint(spec)` ≠ provenance (or missing: an artifact from before this change); a covered position without
  `terms_fingerprint` ("rebuild once with this version"). An uncovered entry with empty fingerprints (it could
  not even be resolved) is not a refusal: it counts as changed and is tried again; `spots[u]` missing for an underlying with changes, or
  outside its spot axis. Messages name the mismatch and say a full rebuild is needed.
- Behaviour in this task: unchanged / resized / unwound / zero-quantity-in-book; an underlying left with no
  positions stays as an empty grid; `updated_at = at`; provenance `updates` appended (`at`, `spot`, the report's
  lists); `UpdateReport.realized` per underlying. Added/amended/state paths raise `NotImplementedError` until
  Tasks 5–6.

- [ ] **Step 1: Write the failing tests** (module fixture: the Task 3 small book built at `TS`, plus a put;
  `AT = TS + 1 h`, `S1 = 101.0`):
  - `test_a_no_op_update_solves_nothing_and_keeps_every_byte`: monkeypatch builder `_solve_position` to fail if
    called; every position's arrays `tobytes()` equal; manifest after save equal except `updates`/`updated_at`.
  - `test_a_resize_reweights_only_from_the_update`: put −4 → −6; `realized_pnl == -4*(V(S1,AT) - opened_value)`
    (V from `position_claims`); new `opened_*` = (AT, S1, V); `total()` uses −6; arrays byte-equal.
  - `test_an_unwind_keeps_its_pnl_to_the_update`: drop the put; `grid.realized` holds its amount at `AT`;
    `pnl(S1, AT)` unchanged across the update (`is_close` 1e-12 relative).
  - `test_every_position_unwound_leaves_an_empty_grid`: grid present, `positions == ()`, `query(...).delta == 0.0`.
  - `test_refusals`: one case per refusal above → `ValidationError`, input book unchanged.
  - `test_an_update_at_a_close_reads_the_before_side` (Review Focus 1).
  - `test_spots_rules` (Review Focus 4): missing for a changed underlying → refuse; extra key → ignored.
- [ ] **Step 2: Run** `.venv/bin/python -m pytest test/execution/test_scenario_grid_update.py -v` — FAIL.
- [ ] **Step 3: Implement** in `update.py`: refusals; per underlying a diff by id against
  `terms_fingerprint(p, env, spec)` / `state_fingerprint(p, spec, built_at)` (computed for the book's positions;
  a fingerprint that raises marks the position changed); positions rebuilt with `dataclasses.replace` (arrays
  shared, never copied); kept order preserved.
- [ ] **Step 4: Run** the update tests and `test/execution/` — PASS.
- [ ] **Step 5: Commit** (`feat(scenario-grid): update_scenario_grid — refusals, resizes, unwinds`).

---

### Task 5: Added, amended, provisional and new-underlying positions

**Files:**
- Modify: `quantark/execution/scenario_grid/update.py`
- Modify: `quantark/execution/scenario_grid/builder.py` (extract `_axes_of(grid) -> dict` of `instants, taus,
  col_instant, after, spots` reconstructed from `grid.columns`, and use the same helper's inverse nowhere else —
  the builder keeps its own construction)
- Test: `test/execution/test_scenario_grid_update.py`

**Interfaces:**
- Consumes: builder `_prepare(position, env, spec)`, `_solve_position(cand, None, False, **axes, spec=spec)`.
- Produces: `missing_event_columns(grid, timestamps) -> Tuple[datetime, ...]` (event timestamps that are not a
  paired instant of the grid); added positions get `mesh="own"`, `added_at=at`, `opened_* = (at, spots[u],
  V_new(spots[u], at))`; amended = close old (to `grid.realized`) + add.

- [ ] **Step 1: Write the failing tests:**
  - `test_an_added_snowball_is_solved_alone_and_equals_a_lone_solve`: add a 7-month snowball `sb2`; its arrays
    `tobytes()` equal those of `_solve_position(_prepare(...), None, False, **_axes_of(grid), spec=spec)` run
    directly; `gate.samples` non-empty; others byte-equal; `pnl(S1, AT)` unchanged by the add.
  - `test_an_amended_trade_is_resolved_and_its_old_pnl_kept`: KI 75 → 74 → re-solved, old amount in `realized`.
  - `test_a_fixing_off_the_columns_leaves_the_trade_uncovered_and_applies_the_rest`: monkeypatch
    `update._event_timestamps` to add `TS.replace(hour=10, minute=45) + 1 day`; reason contains "not a column";
    a resize in the same update applied; `query(...).complete is False`.
  - `test_missing_event_columns`: closes → `()`; 10:45 → that instant; an event beyond the last axis instant →
    `()` (spec A6).
  - `test_rebuilt_axes_equal_the_builders` (kinds from provenance `axis_instants`, taus bitwise; spec A5).
  - `test_an_add_with_a_fixing_after_the_build_is_prepared_on_build_time_inputs` (spec A3).
  - `test_a_zero_quantity_placeholder_is_solved_once_it_has_quantity` (spec A9).
  - `test_a_same_day_note_is_provisional_and_resolved_when_its_terms_move`: snowball with `initial_date = TS +
    1 day` → `provisional_terms`, in `report.provisional`, `complete is False`; second update with a changed
    `initial_price` → re-solved (counted in `amended`).
  - `test_a_trade_on_a_new_underlying_builds_that_grid` at the build market; mismatched `valuation_date` refused.
  - `test_an_id_moving_underlying_is_an_unwind_and_an_add` (Review Focus 2).
  - `test_two_updates_through_save_and_load` (Review Focus 3): update → save → load → update again; second
    report sees the first's adds as unchanged; `pnl` continuous across.
- [ ] **Step 2: Run** the update test file — new tests FAIL.
- [ ] **Step 3: Implement.** Uncovered with a reason (never raise) for: `_prepare` failures, missing columns,
  solve failures — the rest of the update still applies.
- [ ] **Step 4: Run** `test/execution/` — PASS.
- [ ] **Step 5: Commit** (`feat(scenario-grid): update solves added and amended trades on the grid's axes`).

---

### Task 6: Intraday lifecycle events as state changes (O5)

**Files:**
- Modify: `quantark/execution/scenario_grid/update.py`
- Test: `test/execution/test_scenario_grid_update.py`

**Interfaces:**
- Consumes: `checkpoint_instant_of(position, spec, at)` (Task 3).
- Rule (spec "State changes"): terms equal and checkpoint after `built_at` → read `alive`, `knocked_in`,
  `knocked_out` (getattr, default alive/False): no event → unchanged; knocked in with an unused stored `ki` branch
  → close at (`at`, S) on the old branch into `realized_pnl`, reopen on `ki` with `opened_value` = the old
  branch's V(S, at), `default_state="ki"`, report `"ki"`; knocked out or not alive → ended (to `grid.realized`,
  report `"ended"`); knocked in without a `ki` branch, or a checkpoint `checkpoint_instant` refuses → uncovered
  "lifecycle moved past the build in a way the map does not carry; rebuild".

- [ ] **Step 1: Write the failing tests** (snowball `sb` from the fixture; checkpoint = date-only
  `ValuationPoint` for `TS.date()` — covers that day's close, after `TS`; `AT = next trading day 10:00`):
  - `test_a_recorded_knock_in_switches_to_the_ki_branch_without_a_solve`: `AutocallableLifecycleState(
    knocked_in=True, ki_date=…, valuation_point=…)` → `default_state == "ki"`, no `_solve_position` call,
    `pnl_after(S1, AT) − pnl_before(S1, AT) == q·(V_ki(S1, AT) − V_alive(S1, AT))` (`is_close`) and, at a later
    (s, t), the position's contribution equals `q·(V_ki(s, t) − v0)` (spec A1).
  - `test_a_routine_checkpoint_roll_is_not_a_change`: alive, no event, checkpoint after build → unchanged.
  - `test_a_knock_out_ends_the_position`: `knocked_out=True, alive=False` → dropped, amount in `realized`,
    report `"ended"`.
  - `test_a_knocked_in_barrier_without_a_ki_branch_is_uncovered`: a position whose grid states lack `ki` →
    uncovered with "rebuild".
  - `test_a_timed_intraday_checkpoint_reaches_the_switch` (timed `ValuationPoint` in (built_at, at]) and
    `test_a_date_only_checkpoint_for_today_is_uncovered_rebuild` (spec A10).
  - `test_a_knock_out_closes_at_zero_claim_and_flags_cash`: realized `== q·(0 − opened_value)`, and
    `pnl(...).cash_events_between is True` afterwards (spec A7).
  - `test_closed_ids_stay_closed_on_the_next_update`: after an unwind-to-zero and a KO-ended position, a second
    update with the same book reports them neither added nor uncovered (spec A2).
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** `test/execution/` — PASS.
- [ ] **Step 5: Commit** (`feat(scenario-grid): intraday lifecycle events update as state changes`).

---

### Task 7: Workstation check, docs, changelog, measured cost

**Files:**
- Test: `test/workstation/test_hedge_screen.py`, `test/workstation/test_horizon.py`
- Modify: `docs/execution/scenario-grid.md` (new section "Updating a grid during the day"), `CHANGELOG.md`
  (`[Unreleased]` → Added/Changed)
- Measure: scratchpad script (not committed) on the desk session's book

- [ ] **Step 1: Write the failing/guard tests:** `test_an_empty_grid_targets_zero_lots` (HEDGE row for an
  underlying whose grid has no positions: option delta 0, target 0 lots, no exception) and
  `test_horizon_with_an_empty_grid` (`horizon_model` does not raise). Run; fix the screen code only if they fail.
- [ ] **Step 2: Docs.** The section covers: the call and its `at`/`spots`; what each change costs; the refusals;
  P&L from when each size entered the book (forward-only); state changes; provisional same-day notes and the
  owner-accepted risk (fixed-strike delta before the strike close, true pre-strike delta ≈ PV/S); the
  one-writer rule; atomic saves and the watcher. CHANGELOG lists the API, the new artifact keys, atomic save.
- [ ] **Step 3: Measure** in one load window (`uptime` before/after): build the desk book without SB852-OCT, then
  (a) update adding SB852-OCT, (b) a resize-only update; record wall seconds and solves. Put the measured numbers
  (with load and commit) in the docs section.
- [ ] **Step 4: Full suite** `.venv/bin/python -m pytest` — 0 failures (pre-existing untracked-file import errors
  from `ContinuousDividendYield` excepted, listed by name).
- [ ] **Step 5: Commit** (`git add -f docs/execution/scenario-grid.md`; tests; CHANGELOG — message
  `docs(scenario-grid): updating a grid during the day; measured`).
