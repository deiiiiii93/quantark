# PDE 1D Surface Cleanup — Design Spec (sub-project 1 of 3)

**Date:** 2026-09-28, revised 2026-09-29 (final)
**Status:** final design for implementation. Revised after the 2026-09-29 core-first
review (`2026-09-29-pde-1d-core-first-refactoring-design.md`): its verified findings
are folded in (section 12); it is not adopted as a program.
**Release:** 0.6.0 (clean break, matching the 0.4.0 convention: removed, not deprecated)
**Scope:** the 1D equity PDE pricers — every solver dispatched by `PDEEngine`, the
1D local-vol solvers, and `DCNPDEEngine`. The 2D Heston/SLV solvers are touched only
where they read a removed `PDEParams` field.

This is the first of three sub-projects that together implement the "common core
and numerical policy" plan (section 10). Sub-project 1 is a **bitwise** cleanup of
the parameter surface and the legacy code paths behind it. Every 1D route is
configured by `PDEParams` alone (decisions 7 and 8). It changes no number on any
solver that has a golden or a certificate, nor on DCN, nor on the local-vol
vanilla solver; the one exception, the local-vol barrier solver on a discretely
monitored barrier, is named, isolated in its own commit, and qualified against its
analytic oracle (section 6.1). It adds, removes, renames,
or re-defaults no `GridConfig` field, because the resolved `GridConfig` is the
certificate identity (decision 14).

---

## 1. Problem

A user pricing an equity product on the 1D PDE path faces about 45 controls spread
over `PDEEngine(method=...)`, 23 `PDEParams` fields, 10 `GridConfig` fields, a
five-name profile tier (`make_pde_params`), and three class-level cache setters.
Measured against the code that consumes them:

- **Dead.** `PDEEngine.method` writes `params.scheme`, which `PDEParams` does not
  declare and no 1D solver reads (the `.scheme` attributes in the package are the
  2D ADI solvers' own). `BackwardOperator` (144 lines) has zero library callers.
  Three `DCNPDEEngine` constructor arguments are stored and never read. `s_min` is
  read by nothing but its own validation.
- **Duplicated.** `use_rannacher`/`rannacher_steps`/`rannacher_at_events`/
  `event_rannacher_steps` and `GridConfig.terminal_damping_steps`/
  `event_damping_steps` describe one damping schedule, bridged by
  `scheme_config_overlay`. `cache_enabled`, `cache_strategy="disable"`, and
  `BasePDESolver.set_cache_enabled` are three ways to switch one cache off. The
  profile names `fast`/`balanced`/`accurate` alias `accuracy`; `barrier_sensitive`
  and `reverse_sensitive` are identical for PDE.
- **Legacy paths.** `event_projection=NODAL`, `continuous_ki_correction=NONE`, and
  `boundary_mode="default"` keep pre-fix code alive; their only callers are the
  tests of the fixes themselves.
- **Product-specific.** `ki_monitoring_mode` is read only by the three autocallable
  solvers and is inert for every other product and for continuous, maturity-only,
  and already-knocked-in KI. Its BGK value exists on the PDE so that "PDE and quad
  BGK prices are directly comparable" (its own comment), not for any PDE need: a
  dense daily KI schedule is exact and cheap on the PDE, and the intraday daily-KI
  certificate prices it that way.
- **Internals exposed.** `use_banded_solver`, `grid_cache_max_entries`,
  `banded_cache_max_entries` are implementation details with zero or one caller.
- **Three configuration surfaces.** `grid_size`/`time_steps`/`s_max` are read only by
  `LocalVolPDESolver` and `LocalVolBarrierPDESolver`, which ignore `accuracy` and
  `grid` silently; every other solver raises on a non-default value. `DCNPDEEngine`
  ignores `PDEParams` altogether and carries a five-argument constructor, three of
  whose arguments are never read. One engine family, three ways to configure it.
- **Stale docs.** `docs/engine_param_guide.md` documents six knobs deleted in 0.4.0
  and uses the deprecated flat import path.

The user's stated pain: "a lot of params which makes it hard to choose and hard to
understand what will result in changing them."

## 2. Goals

1. Every surviving control has a one-line answer to "when would I change this, and
   what happens". A setting is honoured, documented as inapplicable, or rejected;
   never silently ignored.
2. Default numbers are bit-identical before and after on every solver with a golden
   or a certificate, and on DCN. Proven by byte-compare, not asserted. The
   local-vol barrier solver on a discretely monitored barrier is the declared
   exception (section 6.1).
3. Removed names fail loudly with the replacement named.
4. Certification evidence stays valid: the release-procedure "anchors only" path,
   including the banked-identity guard (section 8.2).

### Non-goals (deferred to sub-projects 2 and 3, section 10)

- Unifying the stepping kernels (five hand-written copies of the θ-step).
- Any numerical policy change (half-step damping, coefficient-break nodes, fail
  instead of scale, native KO-reset event statistics); the local-vol vanilla/barrier
  space axis onto the shared concentrated grid and DCN onto the common core. All
  three routes take `PDEParams` now (section 6); what moves later is their kernels.
- Making the grid day the pricing environment's business day (decision 6):
  sub-project 3, because it re-keys every banked certificate.
- Expert extension protocols (operator factory, time stepper, readout) and a
  product-aware `explain(product, env)`: sub-project 2.
- Renaming `steps_per_day` to `steps_per_year`: dropped, not deferred (decision 6 and
  the note at the end of section 10).
- `EngineParams.bump_size` (deprecated) and `EngineParams.bus_days_in_year`: shared
  with MC, Quad, and the analytical engines, out of scope. No 1D PDE solver reads
  `params.bus_days_in_year` for a number; the grid's day basis in this release is
  `GridConfig.day_count = 252`, unchanged.

## 3. Decision log (settled with the user)

| # | Decision | Rationale |
|---|---|---|
| 1 | Delete, do not deprecate. Removed names raise `ValidationError` naming the replacement. | 0.4.0 convention; a silent no-op knob is the failure mode we are removing. |
| 2 | Delete the legacy modes `continuous_ki_correction=NONE` and `boundary_mode="default"` and the code behind them. | Their only callers are the tests of the fixes. |
| 3 | **Keep** `event_projection` (CELL_AVERAGE default, NODAL expert choice). | Reverses an earlier "delete" decision: the pasted core plan lists nodal projection as a supported expert alternative, and it is cheap to keep once the checks are consolidated. |
| 4 | Keep the built-in scheme's four settings user-facing: `theta` and `event_theta` on `PDEParams`, `terminal_damping_steps` and `event_damping_steps` on `GridConfig` (today's placement). Delete only the four duplicate Rannacher knobs. | An expert who wants fully implicit stepping or heavier damping sets a field; requiring a stepper component for that would lock experts out (user, 2026-09-29). Under the core plan the built-in Crank-Nicolson stepper is a component with its own configuration, and these four settings are it; sub-project 2 moves them together into that component's config object. Fixing them as constants was rejected. |
| 5 | Keep exactly one cache control, `cache_enabled`. | Same numbers either way; the other controls were keying heuristics and sizes. |
| 6 | Keep the name `steps_per_day`. The grid's day **will be** one business day of the pricing environment's convention (`PricingEnvironment.bus_days_in_year`: 244 on the SSE/CFFEX desks, 252 on CFETS, per `docs/trading-clock.md`), with `GridConfig.day_count` removed and no constant anywhere. **That change is sequenced into sub-project 3, not this release.** | The semantics are unchanged from 2026-09-28: the desk convention is market state, declared once on the environment. What changed is the sequencing. Verified 2026-09-29 (section 12): the certificate identity is `dataclasses.asdict` of the resolved `GridConfig`, so removing `day_count` moves the banked hash of every PDE cell, and the release procedure then classifies the change as an amendment, not "anchors only". It is also a number change on 244 environments. Both facts put it in the re-certified sub-project, as one attributable commit. Until then `GridConfig.day_count` stays at its 252 default and is documented as the numerical day basis, not a market fact. The name survives because certification study YAMLs name `steps_per_day` (the anchor test rebuilds studies from the YAML text embedded in each anchor file) and because, once the day is the environment's, the name is exact. |
| 7 | Every 1D route is configured by `PDEParams` alone. `LocalVolPDESolver` and `LocalVolBarrierPDESolver` resolve it through a per-route applicability contract (section 4.1, section 6.1): the shared time axis is honoured exactly, the space axis stays the kernel's uniform grid with the concentration and bounds fields rejected when set explicitly, and damping is honoured in the kernel's own form where the kernel has one and rejected where it has none. Kernels unchanged. | User, 2026-09-29: constructor arguments beside `PDEParams` are a second configuration surface, the thing this spec removes. Verified (section 12): the vanilla kernel's damping argument is a boolean meaning two implicit half-steps, the barrier kernel has no damping argument, and an explicit upper bound is grown by strike alignment; so the contract is stated field by field, honoured / inapplicable / rejected, instead of mapped by name. Their route table keeps today's plan (400 points, a 200-step budget; decision 16), so the vanilla and the continuously monitored barrier are bitwise; only the discretely monitored barrier changes (exact observation nodes instead of nearest), qualified against its analytic oracle in its own commit. They have no goldens or certificates. Sub-project 3 puts their space axis on the shared grid. |
| 8 | `DCNPDEEngine` takes `PDEParams` through the grid-layer binder every shared-grid solver uses, resolved over a DCN route preset table whose `standard` entry is today's plan (section 6.2). | Same user direction. DCN already lives on the shared grid layer (`GridLayerMixin`: shared concentrated space grid, shared `build_time`); only its configuration entry point was bespoke. Bitwise at the defaults. Its cadence, one step per observation interval, is kept by rejecting an explicit `steps_per_day`, not by keeping a private constructor. `accuracy` scales its spatial resolution only. |
| 9 | `PDEParams.from_config` stays; the PDE profile tier goes. | Batch/YAML users keep a loader over the real field names; the profile names were aliases. |
| 10 | Add `PDEParams.resolved_grid()`, documented as the **requested** configuration over the shared preset table, before the `max_steps` cap. | Serves "understand what changing it does" for the preset expansion. It cannot show what the cap delivers (a five-year `standard` request asks 5,040 steps and gets 5,000; three-year `high` asks 6,048 and gets 5,000), because the cap binds only once the maturity is known; that is on `TimeLayout` (`requested_steps`, `actual_steps`, `fill_scaled`). A product-aware `explain(product, env)` needs the single preparation path and is a sub-project 2 deliverable. |
| 11 | `PDEParams` and `GridConfig` are keyword-only: `kw_only=True` on both dataclasses, and the `PDEParams` `__init__` wrapper (section 4.4) rejects positional arguments outright, because the fields inherited from `EngineParams` (`bump_size`, `bump_config`, `bus_days_in_year`) would otherwise still bind positionally (`PDEParams("high")` would set `bump_size`). | `day_count` is `GridConfig`'s eighth positional field; any future field removal would silently re-bind positional callers to a damping count. No positional construction exists in the repo, so this costs nothing; the CI floor is Python 3.10. |
| 12 | Remove `ki_monitoring_mode` from `PDEParams`. The PDE follows each barrier's monitoring exactly as the product declares it: discrete dates are exact event nodes, continuous monitoring gets the first-passage treatment, maturity-only is the terminal test. BGK stays a QUAD-only mode (`QuadParams.ki_monitoring_mode`, untouched). | User, 2026-09-29: an autocallable-specific approximation switch does not belong on the params object every 1D product shares; the solver should follow the product. Evidence: on the PDE every observation date is a mandatory node inside a per-day fill, so a daily schedule costs nothing extra and needs no approximation; the intraday daily-KI certificate's PDE candidate prices daily discrete KI exactly, with no BGK; the PDE BGK code exists for comparability with QUAD's performance mode (its own comment); no non-test code uses it, and SA-CVA already refuses it. Identity-safe (PDE certificates do not record the field) and bitwise (the default path has `_bgk_active = False`). A product-level approximation flag was rejected: the product is the contract, and a desk that wants continuous pricing declares the KI continuous on the product. A generalized "dense discrete to continuous" solver policy was rejected for the same reason and because there is no PDE performance case for it. |
| 13 | Docs say `theta=1.0` is first order and more diffusive, not "monotone". | Verified: at r=0.1, σ=0.01, uniform log-spacing 0.1, the central-difference operator has a negative lower coefficient and the backward-Euler update matrix has a negative entry. Monotonicity needs the spatial operator's sign condition as well as θ. |
| 15 | `event_projection` defaults to `None`, meaning the route's own treatment: CELL_AVERAGE on every shared-grid autocallable solver, so decision 3's default is unchanged in effect; NODAL on DCN; a mid-cell-aligned nodal mask on the local-vol barrier. An explicit value is honoured where the route implements it and rejected where it does not. | A single default enum value cannot be true for every route (DCN's events are nodal masks), and a route must not claim cell averaging because it accepted the shared object. `PDEParams`-level, so identity-safe; the shared solvers read `in (None, CELL_AVERAGE)`, so bitwise. |
| 17 | Every combination of grid fields has a stated outcome: it resolves by the precedence order of section 4.2, is reported on the layout, or raises. No silent override exists. The precedence table is normative and is tested row by row. | User, 2026-09-29: with eleven fields plus the request's mandatory nodes and hard edges, two fields can ask for incompatible grids; a user must be able to predict which wins without reading the builder. The table describes what the builders do today wherever that is already sound (bitwise), and decides only where today's behaviour was silent (an explicit budget over the cap, an explicit day basis with a budget). |
| 14 | No `GridConfig` field is removed, renamed, or re-defaulted in a bitwise sub-project. A field may be **added** only as an optional that every banked resolved configuration leaves unset, under the evidence rule that an unset optional is absent from the serialized grid (section 4.2); the identity guard is the proof that no banked hash moved. | Certificates hash `{accuracy, engine, grid: <resolved GridConfig>}` (`quantark/modelvalidation/engine_config.py`); `PDEParams`-level fields are not in the hash. That is what makes every `PDEParams` removal in this spec identity-safe, every removal or re-default of a `GridConfig` field an amendment, and the one addition (decision 16) identity-safe. |
| 16 | Add `GridConfig.time_steps`: a total time-step budget over the horizon, the alternative to the per-day density `steps_per_day`. Exactly one of the two is set after resolution. | User, 2026-09-29: time nodes need not be day-based, least of all on a path-independent product, where four steps per day over a year is 1,008 steps for a problem 200 handle. The shared presets keep the density (every certified and golden solver is path-dependent and unchanged); the local-vol vanilla/barrier route table uses the budget, which is today's plan for them; an expert sets either on any shared-grid route. Identity-safe by decision 14: no banked configuration sets it. |

## 4. Parameter surface

### 4.1 `PDEParams` (final)

```python
@dataclass(kw_only=True)
class PDEParams(EngineParams):
    accuracy: str = "standard"                     # fast | standard | high
    grid: Optional[GridConfig] = None              # expert overlay, section 4.2
    theta: float = 0.5                             # scheme weight away from discontinuities (0.5 CN, 1.0 backward Euler)
    event_theta: float = 1.0                       # scheme weight on the event-damped steps
    event_projection: Optional[EventProjectionMode] = None  # None = the route's treatment (decision 15)
    cache_enabled: bool = True
    # inherited from EngineParams: bump_config, bump_size (deprecated),
    # bus_days_in_year (not read for a number by any 1D PDE solver)
```

One-line contract per field, which is also the docs table:

| Field | When to change it | What happens |
|---|---|---|
| `accuracy` | You want a faster preview or a finer answer. | Selects the `GridConfig` preset: fast (200 pts, 4/day), standard (400, 4/day), high (800, 8/day). Resolution settings, not accuracy guarantees. A "day" is 1/252 of a solver year in this release (section 4.2). |
| `grid` | You need to override one preset field. | Each non-`None` field replaces that preset value; the rest inherit. When fields ask for incompatible grids, the precedence rules of section 4.2 say which wins. |
| `theta` | Ringing at a discontinuity that damping does not cure, or you want a more diffusive scheme. | 0.5 is Crank-Nicolson (second order in time); 1.0 is backward Euler (first order, more diffusive). Neither value alone guarantees a monotone scheme; that also needs the spatial operator's sign condition. Validation stays [0, 1] as today. |
| `event_theta` | You are studying damping strength after events. | The weight on the `event_damping_steps` after each interior event; 1.0 is backward Euler (Rannacher restart). Terminal damping steps always use 1.0. |
| `event_projection` | You are validating the event treatment. | `None` is the route's own treatment (CELL_AVERAGE on the shared-grid autocallable solvers). Explicit CELL_AVERAGE splits the trigger cell by its exact overlap (removes the half-cell bias); explicit NODAL assigns whole nodes (legacy, biased by up to half a cell). Routes that implement neither reject an explicit value (table below). |
| `cache_enabled` | Memory pressure, or you want a fresh solve every call. | Same numbers either way; off means grids and factorizations are rebuilt per solve. |
| `bump_config` | You want different bump sizes for numerical Greeks. | Unchanged. |

Enum coercion from lower-case strings stays for `event_projection`. Barrier
monitoring is not a parameter: each barrier is monitored as its product declares.

#### Route applicability

One object, four route contracts. *Honoured* means the field does what the table
above says. *Vacuous* means the route has nothing for it to act on (a European has
no interior events), so any value is accepted. *Inapplicable* means the route's
kernel has no such control: the preset default is accepted with no effect and an
explicit override (a non-`None` `grid.*` overlay, or a scalar away from its
default) raises `ValidationError` naming sub-project 3. *Rejected* means an
explicit value always raises.

| Field | Shared-grid solvers (`PDEEngine` products, LV/vol autocallables) | LV vanilla | LV barrier | DCN |
|---|---|---|---|---|
| `accuracy` | shared table (density) | LV table: points 200 / 400 / 800, budget 200 / 200 / 400 | LV table | DCN table: points 401 / 801 / 1601, cadence fixed |
| `grid.points` | honoured | honoured (uniform S-grid) | honoured (uniform S-grid) | honoured |
| `grid.steps_per_day` | honoured | honoured (shared `build_time`; clears the route's budget) | honoured | explicit rejected: the observation schedule is the time resolution |
| `grid.time_steps` | honoured (clears the preset's density) | honoured (route default) | honoured (route default) | explicit rejected |
| `grid.eps_crit`, `grid.num_std` | honoured | inapplicable | inapplicable | honoured |
| `grid.bounds` | honoured (hard edges) | explicit rejected (kernel pins 0, aligns the top) | explicit rejected | honoured |
| `grid.max_points`, `grid.max_steps`, `grid.day_count` | honoured | honoured | honoured | honoured |
| `grid.terminal_damping_steps` | honoured, full backward-Euler steps | 0 or 1 honoured in the kernel's half-step form; explicit ≥ 2 rejected | inapplicable | honoured, full count, half-step form |
| `grid.event_damping_steps` | honoured | vacuous | inapplicable | honoured, full count, half-step form |
| `theta` | honoured | honoured | honoured | honoured (undamped steps) |
| `event_theta` | honoured | vacuous | inapplicable | honoured (event-damped half-steps) |
| `event_projection` | `None` = CELL_AVERAGE; NODAL honoured | vacuous | `None` only: mid-cell-aligned mask; explicit rejected | `None` = NODAL; NODAL honoured; CELL_AVERAGE rejected |
| `cache_enabled` | honoured | no-op (no cache) | no-op | honoured |
| `bump_config` | honoured | honoured | honoured | honoured |

The check runs once, before any grid is built, in each solver's preparation; the
error names the field, the route, and the sub-project that lifts the limit.

### 4.2 `GridConfig` (final)

```python
@dataclass(frozen=True, kw_only=True)
class GridConfig:
    points: Optional[int] = None          # spatial nodes
    steps_per_day: Optional[float] = None # fill per numerical day (day_count of them per solver year)
    time_steps: Optional[int] = None      # total steps over the horizon; the alternative to steps_per_day (decision 16)
    eps_crit: Optional[float] = None      # target log-spacing at critical prices
    num_std: Optional[float] = None       # half-width of the auto domain in vol·sqrt(T) units
    bounds: Optional[Tuple[Optional[float], Optional[float]]] = None  # per-side hard override
    max_points: Optional[int] = None      # resource cap on points
    max_steps: Optional[int] = None       # resource cap on time steps (still scales the fill in this release)
    day_count: Optional[int] = None       # numerical day basis, 252 per solver year; leave alone (decision 6)
    terminal_damping_steps: Optional[int] = None  # backward-Euler steps off the terminal payoff (0 disables)
    event_damping_steps: Optional[int] = None     # backward-Euler steps after each interior event (0 disables)
```

`ACCURACY_PROFILES` and `_SHARED_DEFAULTS` are unchanged (including
`day_count=252` and the damping defaults 1 and 2). `GridConfig.key` has eleven
entries. `resolve_config(accuracy, override, profiles=ACCURACY_PROFILES)` gains
the keyword; the grid-layer binder asks the engine for its table
(`_route_profiles()`, default shared).

**Two time bases, one in force.** `steps_per_day` is a density per numerical
day; `time_steps` is a total budget over the horizon, spread over the mandatory
intervals in proportion to their length, at least one step per interval
(`fill_i = max(1, round(time_steps · len_i / T))`); with no interior nodes it is
exactly `linspace(0, T, time_steps + 1)`. `max_steps` caps either. `day_count` is
read only with the density. After resolution exactly one of the two is set: a
route table sets one; an explicit overlay of the other clears it (the overlay
chooses the basis); an overlay naming both raises. `GridConfig.with_steps_per_day(x)`
and `GridConfig.with_time_steps(n)` return a copy with the other basis cleared,
for callers that refine a grid they did not build (section 5.6).

**Evidence rule.** `engine_config` serializes a `GridConfig` through
`GridConfig.evidence()`, which omits an unset optional. Every banked resolved
configuration sets all ten existing fields (`bounds` resolves to a pair, never to
`None`), so every banked grid dict and hash is unchanged; a configuration that
sets `time_steps` carries it and drops `steps_per_day`, so its identity differs,
as it must. This is what decision 14 relies on, and
`test_banked_cells_keep_their_identity` is what checks it.

Route preset tables. The shared table serves every shared-grid solver. The two
local-vol vanilla/barrier solvers have `LV_UNIFORM_ACCURACY_PROFILES`: `points`
200 / 400 / 800, `time_steps` 200 / 200 / 400, `steps_per_day` unset, the rest
shared; `standard` is today's plan for them exactly, and `fast` / `high` are new
resolution choices with no banked evidence. DCN has its own, `DCN_ACCURACY_PROFILES`:
`points` 401 / 801 / 1601, `steps_per_day=0.1` (one fill step per observation
interval under the `max(1, round(days × spd))` rule), `max_points=max(2000,
points)`, `terminal_damping_steps=2`, `event_damping_steps=2`; every other field
from the shared defaults. Its `standard` entry is today's DCN plan exactly;
`fast` and `high` are new spatial resolution choices with no banked evidence, and
the docs say so.

`day_count` stays because it is part of every banked certificate's identity
(decision 14). It is documented, not advertised: the numerical day basis, 252 per
solver year, so `steps_per_day=4` means four steps per 1/252 of a year, not per
exchange session. Overriding it is allowed as today and is not recommended; the
docs say so and point to sub-project 3, where the day becomes the environment's
business day and the field goes.

The two damping counts are the built-in scheme's restart controls (section 4.3):
more terminal steps damp the payoff kink harder at first-order cost on those steps;
two event steps is the field-tested minimum for smooth convergence with projected
event data (Pooley-Vetzal-Forsyth 2003). Zero disables that damping kind, which is
what the deleted `use_rannacher` / `rannacher_at_events` booleans did.

Positional construction (`GridConfig(400)`) raises the dataclass's own `TypeError`.

#### Precedence when fields conflict

Three sources supply a value, in this order of authority: an explicit overlay
(`params.grid`, non-`None` fields), the route's preset table, the shared
defaults. A route **constraint** (DCN's cadence, the local-vol kernels' missing
concentration and damping) never overrides an explicit value silently: it
rejects it (section 4.1 table). Everything below is what the builders do today
unless marked *new*; *new* rows turn a silent outcome into an error and change
no number at any existing configuration.

**Time axis, highest authority first.**

| Authority | Rule | Reported as |
|---|---|---|
| 1. Mandatory nodes: maturity, `event_times`, `extra_times` | Always exact nodes, at least one step per interval. Nothing below can drop or move one. | `TimeLayout.step_of` |
| 2. `max_steps` | If the mandatory intervals alone exceed it: one step per interval, cap exceeded, warned. Else if the basis asks for more: the extras (fill − 1 per interval) are scaled into the remaining budget proportionally, floored, warned. It never removes a node. | `cap_exceeded`, `fill_scaled`, `requested_steps` vs `actual_steps` |
| 3. The basis in force | Density: `fill = max(1, round(max(1, Δt · day_count) · steps_per_day))` per interval. Budget: `fill_i = max(1, round(time_steps · len_i / T))`. A budget smaller than the number of mandatory intervals delivers one step per interval; `actual_steps` then exceeds `requested_steps`. | `requested_steps`, `actual_steps` |
| 4. `terminal_damping_steps`, `event_damping_steps` | Index sets computed after the fill; they never change the fill. Counted backward from the last step and from each event node; indices below zero dropped; a count larger than an interval's fill spills into the earlier interval; terminal wins over event on overlap. Readout nodes (`extra_times`) get no damping. | `terminal_damping_steps`, `event_damping_steps` sets |
| 5. `day_count` | Read only by the density. | — |

Conflicts caught at resolution, before any product is seen:

| Combination | Outcome |
|---|---|
| Overlay sets both `steps_per_day` and `time_steps` | raises (*new*) |
| Overlay sets one basis; the route table set the other | the overlay's basis is in force, the other is cleared (*new*) |
| Overlay sets `day_count` and `time_steps` | raises: a day basis for a basis not in force (*new*) |
| Explicit `time_steps` greater than `max_steps` | raises, as `points > max_points` does today (*new*); a density's total depends on the product, so it is capped at bind, not rejected here |
| A basis on DCN, explicit | raises (route constraint) |

**Space axis, highest authority first.**

| Authority | Rule | Reported as |
|---|---|---|
| 1. Product hard edges (`GridRequest.hard_lower` / `hard_upper`, continuous barriers and touches) | The domain edge on that side, verbatim. A `bounds` entry on the same side raises. | `SpatialLayout.bounds` |
| 2. `bounds`, per side | The domain edge on that side, verbatim; the other side keeps its automatic value. A bound that excludes every bound anchor raises. | `bounds` |
| 3. `num_std` | The automatic envelope on any side without 1 or 2: `num_std · σ · √τ + \|r − q − σ²/2\| · τ` around the anchors, widened by a margin around every reachable critical price. | `bounds` |
| 4. `points` | The node count, exactly; never grown or shrunk by anything below. | `len(s)` |
| 5. `eps_crit` | A target log-spacing at the active critical prices (reachable and inside the domain). Met by a uniform mesh when that suffices, else by concentration. A critical price outside the domain, including one pushed out by a `bounds` entry, is excluded from concentration and listed. Achieved spacing worse than twice the target raises; so does a max/min spacing ratio beyond the builder's limit. The remedy named is more `points` or a higher `accuracy`. | `achieved_eps`, `active_critical_prices`, `ignored_critical_prices` |
| 6. `max_points` | Validated against `points` at resolution (`points > max_points` raises) and honoured by the automatic refinement ladders, which raise it when they raise `points`. It never changes a grid. | — |

So on the space axis a domain choice wins over a density target: `bounds` can
exclude a critical price, and the layout says so rather than concentrating at
a point outside the grid. On the time axis mandatory nodes win over the cap,
and the cap wins over the basis. The two axes do not interact: no space field
changes the time grid, and no time field changes the space grid.

On the local-vol vanilla/barrier routes only rows 4 and 6 of the space table
apply (the kernel owns the domain; rows 1 to 3 and 5 are rejected or
inapplicable per section 4.1), and on DCN the time table applies with the basis
fixed. `explain` (sub-project 2) reports which row decided each value; until
then the layout fields in the right-hand column are the record.

### 4.3 The built-in scheme and its four settings

The built-in scheme is Crank-Nicolson with backward-Euler damping. Its
configuration is exactly four settings, all user-facing (decision 4): `theta` and
`event_theta` on `PDEParams`, `terminal_damping_steps` and `event_damping_steps` on
`GridConfig`. Their defaults (0.5, 1.0, 1, 2) equal today's, which is what makes
the change bitwise. The per-step schedule is what `_theta_schedule_from_layout`
computes today: `theta` everywhere, `event_theta` on the `event_damping_steps`
after each interior event node, 1.0 on the `terminal_damping_steps` off the payoff,
terminal winning on overlap.

There is no policy module: the scheme's defaults are the fields' defaults. The two
cache sizes become module constants in `base_pde_solver.py`
(`GRID_CACHE_MAX_ENTRIES = 128`, `BANDED_CACHE_MAX_ENTRIES = 512`, today's values).
Sub-project 2 moves the four scheme settings together into the built-in stepper's
configuration object; sub-project 3 adds the half-step damping mode there.

### 4.4 Loud failure on removed names

`PDEParams`, `GridConfig`, `PDEEngine.__init__`, `DCNPDEEngine.__init__`,
`LocalVolDCNPDEEngine.__init__`, `LocalVolPDESolver.__init__`, and
`LocalVolBarrierPDESolver.__init__` reject unknown keyword names with
`ValidationError`, not `TypeError`. One removal map (module-level, also rendered
into the docs and the changelog) supplies the replacement text:

| Removed name | Replacement text |
|---|---|
| `PDEEngine(method=...)` | Crank-Nicolson is the only built-in scheme; `PDEEngine(params=PDEParams(...))`. `theta=1.0` gives backward Euler. |
| `grid_size` | `grid=GridConfig(points=...)` on every route. |
| `time_steps` | `grid=GridConfig(time_steps=N)`: the same meaning, a total step budget over the horizon (decision 16). `steps_per_day=` is the per-day alternative. |
| `s_max` | `grid=GridConfig(bounds=(None, hi))` on the shared-grid solvers. On the two local-vol solvers an explicit bound is rejected until sub-project 3: the kernel sets its own domain and aligns the top, so there is no hard edge to honour. |
| `s_min` | removed; it was read by nothing. |
| `use_rannacher`, `rannacher_steps` | `grid=GridConfig(terminal_damping_steps=N)`; 0 disables |
| `rannacher_at_events`, `event_rannacher_steps` | `grid=GridConfig(event_damping_steps=N)`; 0 disables |
| `boundary_mode` | removed; asymptotic boundaries are the only treatment |
| `continuous_ki_correction` | removed; the first-passage correction always applies to continuously monitored KI |
| `ki_monitoring_mode` | removed from the PDE; each barrier is monitored as the product declares it (discrete dates, continuous, or maturity-only). To price a dense discrete KI as continuous, declare it continuous on the product. `QuadParams.ki_monitoring_mode` is unchanged. |
| `cache_strategy`, `grid_cache_max_entries`, `banded_cache_max_entries` | `cache_enabled=True/False` is the only cache control |
| `use_banded_solver` | removed; the linear solver is chosen by the solver family |
| `DCNPDEEngine(num_space_nodes=...)` | `DCNPDEEngine(params=PDEParams(grid=GridConfig(points=...)))` |
| `DCNPDEEngine(rannacher_steps=N)` | `grid=GridConfig(terminal_damping_steps=N, event_damping_steps=N)` (DCN applies both in its half-step form) |
| `DCNPDEEngine(s_min_mult=, s_max_mult=, concentration=)` | removed; never read |

Names not in the map raise the same `ValidationError` without a replacement line.
Implementation: capture the dataclass-generated `__init__`, wrap it with a keyword
check. The same wrapper raises `TypeError` on any positional argument: `GridConfig`
is fully `kw_only`, but `PDEParams` inherits three positional-capable fields from
`EngineParams` (decision 11), so the wrapper is what makes `PDEParams("high")` fail
instead of setting `bump_size`. `reject_legacy_resolution_knobs`, `_LEGACY_KNOB_REPLACEMENTS`,
and `scheme_config_overlay` are deleted.

### 4.5 `from_config` and the profile tier

- `PDEParams.from_config(mapping_or_path, **overrides)` loads a dict, YAML, or JSON
  whose keys are `PDEParams` field names; `grid` is a nested mapping of `GridConfig`
  fields. `profile`, `reverse`, and `engine != "pde"` keys are rejected. Unknown keys
  go through the removal map.
- Deleted: `PDE_PARAM_PRESETS`, `make_pde_params`, the `"pde"` branch of
  `make_engine_params` and `list_param_profiles` (both raise `ValidationError`
  saying PDE has no profile tier). Quad profiles are untouched.
- `quantark/asset/equity/param/__init__.py` stops exporting `make_pde_params`.

### 4.6 `PDEParams.resolved_grid()`

Returns `resolve_config(self.accuracy, self.grid)`: the requested configuration
over the shared preset table (DCN's route table is section 4.2; `explain` in
sub-project 2 shows a route's actual plan).
Its docstring states that the `max_steps` cap is applied only once the maturity is
known (`build_time`), with the five-year `standard` example (5,040 requested, 5,000
delivered), and points to `TimeLayout.requested_steps` / `actual_steps` /
`fill_scaled` for the delivered count. The solvers keep calling `resolve_config`
through the binder.

## 5. Solver changes on the 1D Black-Scholes path

All edits below preserve the arithmetic and its order on the default path. The
byte-compare gate (section 8) is the proof.

### 5.1 `PDEEngine`

- `__init__(self, params=None, **removed)`; `method`, `DEFAULT_METHOD`,
  `_apply_method_to_params`, and the `params.scheme` write go. `__repr__` shows
  `PDEEngine(accuracy='standard')`.
- `create_bump_context` clones with `type(self)(params=self.params)`.

### 5.2 `BasePDESolver`

- Constructor reads `cache_enabled` only. `_cache_strategy` and the class attributes
  `_global_cache_enabled`, `_global_cache_strategy`, and the class methods
  `set_cache_enabled`, `set_cache_strategy`, `set_grid_cache_max_entries`,
  `clear_grid_cache` (a no-op since 0.4.0) are deleted. `clear_grid_cache` has five
  external call sites (`test/test_snowball_pde.py`, `test/execution/benchmark_phase4.py`
  ×3, `test/execution/test_pde_artifact_reuse.py`, `example/snowball_pde_perf_demo.py`);
  the calls are removed. `_resolve_cache_strategy` is replaced by
  `_is_cache_enabled()` returning the instance flag; product cache tokens use
  today's "standard" keying unconditionally.
- The collapse guard's `getattr(self.params, "strict_smile", False)` stays as is.
  `strict_smile` is not a `PDEParams` field today, nothing sets it, and the MC
  engines share the read; it is outside this scope and unaffected by the keyword
  check, which applies to constructor arguments only.
- `_theta_schedule_from_layout` is unchanged: `params.theta` everywhere,
  `params.event_theta` on event-damped steps, `1.0` on terminal-damped steps.
- `_params_cache_key` becomes `(self.grid_binder.config.key, params.event_projection,
  params.theta, params.event_theta, params.bus_days_in_year)`: the removed fields
  leave it; `bus_days_in_year` stays in it as today (zero-risk; the vol snowball
  solver still reads the field).
- `_pack_uses_banded` stays a per-family class decision (base: sparse LU; the
  two-surface family: banded when the interior has more than two nodes).
- Grid cache and critical-points cache sizes read the module constant
  `GRID_CACHE_MAX_ENTRIES = 128`.
- `market_snapshot` is unchanged; the two existing reads of
  `pricing_env.bus_days_in_year` in cache keys stay.

### 5.3 Time builder

`build_time` gains the budget branch of section 4.2: when `config.time_steps` is
set, `fill_i = max(1, round(time_steps · len_i / T))`; otherwise the density branch
exactly as today, `fill = max(1, round(max(1, Δt · day_count) · steps_per_day))`,
reading `config.day_count`. Node construction, `dt` convention, rounding, the
`max_steps` scale-with-warning behaviour, and the damping index sets are shared by
both branches and untouched. The density branch is byte-identical (the gate), and
a budget equal to the density's fill reproduces it bit for bit (section 8.1). On
the budget branch `requested_steps` is the budget as asked, so `actual_steps >
requested_steps` is how a budget smaller than the number of mandatory intervals
shows itself (one step per interval is the floor).
Moving the day to the environment is a sub-project 3 item (section 10).

### 5.4 Snowball, Phoenix, KO-reset

- `_use_cell_average_events` reads `self.params.event_projection in (None, CELL_AVERAGE)`
  (no `getattr` default; decision 15). The projection helpers keep both strategies; the checks
  stay where they are. This is the one legacy branch that survives, by decision 3.
- `_prepare_continuous_ki_correction` loses its `continuous_ki_correction` guard;
  the correction is prepared whenever the KI is continuously monitored. Same in
  `vol_continuous_ki.py` for the vol-model mixins.
- The two `boundary_mode == "asymptotic"` conditions in the snowball boundary
  methods become unconditional.
- The BGK path is deleted: `_configure_bgk`, `_bgk_shifted_ki_barrier`, the PDE copy
  of `_BGK_BETA`, the `_bgk_active` / `_bgk_ki_barrier` state, and
  `_ki_monitoring_mode()`. Every `(self._ki_continuous or self._bgk_active)` becomes
  `self._ki_continuous`: about twenty sites in the snowball solver and two or three
  each in phoenix, KO-reset, the vol solvers, `base_pde_solver`, and
  `pde_session_prep`. The default path had `_bgk_active = False`, so this is bitwise;
  the daily-discrete-KI byte rows are the proof.
- Banded selection: `use_banded = (num_x - 2) > 2` in the two-surface sweep and in
  the phoenix vector sweep; the event-stats sweep raises on `(num_x - 2) <= 2` as it
  does today for the non-banded case.
- `_banded_cache_max_entries` reads the module constant `BANDED_CACHE_MAX_ENTRIES = 512`;
  the KO-records and KI-profile caches read `GRID_CACHE_MAX_ENTRIES`.
- `SnowballPDESolver(enable_profiling=...)` is unchanged (one caller; diagnostic,
  not numerical).

### 5.5 `BackwardOperator`

Deleted with `backward_operator.py` and `test/test_backward_operator.py`. Its
`theta_by_step` has no library callers; the layout-derived schedule is the only
one. Four tests in two other files call it and are rewritten (section 8.3).

### 5.6 Session preparation and execution adapters

- `pde_session_prep.py`: `engine._resolve_cache_strategy() == "disable"` becomes
  `not engine._is_cache_enabled()`; `banded_policy` comes from
  `engine._pack_uses_banded(num_x)` rather than the params field.
- `pde_execution_adapters.py`: the four `_session_matrix_pack` references are
  unchanged in behaviour; only the cache-flag read moves.
- `quantark/intraday/engines/pde.py` and `quantark/backtest/simulation/pricing/surface.py`
  refine time by `replace(grid, steps_per_day=..., max_steps=...)`. They now refine
  the basis in force: `with_steps_per_day(k · spd)` when the density is set,
  `with_time_steps(k · n)` when the budget is, so a budget-configured request is
  never silently converted to a density and never fails the one-basis rule. The
  `replace(grid, points=..., max_points=...)` calls are unchanged.
- `quantark/sacva/exposure/snowball_surface.py`: the guard that refused BGK is
  deleted with the mode (dead code once nothing can select it).

### 5.7 Enums

`ContinuousKICorrection` is deleted from `engine_enums.py` (only the PDE path used
it). `PDEMethod` stays (the convertible-bond engines use it). `EventProjectionMode`
is unchanged. `KnockInMonitoringMode` stays in `engine_enums.py` for `QuadParams`;
the PDE package no longer imports it.

## 6. Local-vol 1D solvers and DCN on `PDEParams`

Every 1D PDE route is configured by `PDEParams` and nothing else. The three
solvers that used to carry their own knobs resolve the same object through the
route applicability contract of section 4.1. Nothing is silently ignored.

### 6.1 `LocalVolPDESolver` and `LocalVolBarrierPDESolver`

Constructors keep their shape, `(params=None, local_vol_surface=None)`; the
removed `PDEParams` names go through the removal map. Kernels in
`quantark/volmodels/localvol/pde_kernel.py` are unchanged (the FX local-vol
solver shares them).

**Time axis: shared.** `config = resolve_config(params.accuracy, params.grid,
profiles=LV_UNIFORM_ACCURACY_PROFILES)`, then `build_time(GridRequest(tau=T,
bound_anchors=(spot,), critical_prices=(spot, strike), hard_lower=None,
hard_upper=None, event_times=<interior observation dates>), config)`;
`t_grid = layout.t`, `step_dt = np.diff(t_grid)` (the kernels' own step convention,
as today; aligning them to the shared per-interval constant `dt` is a sub-project 3
item), and for a discrete barrier `observe_steps = layout.step_at(d)` (exact nodes;
valuation-date and maturity observations keep today's index handling).
`time_steps`, `steps_per_day`, `max_steps`, and `day_count` therefore mean here
exactly what they mean everywhere else.

**Space axis: the kernel's.** A uniform S-grid of `points` nodes on `[0,
s_max_auto]`, `s_max_auto = 4 × max(spot, strike)`, with the strike (vanilla) or
the barrier (barrier) placed mid-cell by grow-only alignment. `max_points` caps
`points`. `eps_crit` and `num_std` are inapplicable (no concentration, a different
domain rule) and an explicit `bounds` is rejected (the kernel pins 0 below and
grows the top). The Greeks path keeps pinning the auto `s_max` across spot bumps
(`_greeks_smax`).

**Scheme.** `theta` reaches both kernels. Vanilla: `terminal_damping_steps` 0 or 1
is honoured in the kernel's own form (1 = `rannacher=True`, two implicit
half-steps on the terminal interval, today's behaviour; 0 = off); an explicit
count of 2 or more is rejected because the kernel cannot apply it and a count is
not converted to a boolean. `event_damping_steps`, `event_theta`, and
`event_projection` are vacuous on a European. Barrier: the kernel has no damping
schedule, so `terminal_damping_steps`, `event_damping_steps`, and `event_theta`
are inapplicable, and `event_projection` must be `None` (the route's treatment is
a mid-cell-aligned nodal mask, neither CELL_AVERAGE nor NODAL as the shared
solvers define them). `cache_enabled` is a documented no-op: no cache.

**Bitwise at default for the vanilla and the continuously monitored barrier.**
With no interior nodes, `build_time` lays the single interval out as
`linspace(0, T, time_steps + 1)`, today's construction to the bit, and the kernels
keep `np.diff` for their step sizes; the route table's `standard` entry is today's
400 points and 200 steps. **The discretely monitored barrier changes**: its
observation dates become exact nodes with the budget spread over the intervals
between them, instead of the nearest node on a uniform grid. That solver has no
goldens and no certificate; its tests compare against analytic barrier prices with
tolerances. The change lands in its own commit, is excluded from the byte gate, and
is qualified by before/after deltas against that oracle in the merge message and
the changelog. Sub-project 3 moves the space axis onto the shared concentrated
grid, after which `eps_crit`, `num_std`, `bounds`, and the full damping schedule
are honoured here too.

### 6.2 `DCNPDEEngine` and `LocalVolDCNPDEEngine`

Constructors: `DCNPDEEngine(params=None)` and
`LocalVolDCNPDEEngine(params=None, local_vol_surface=None)`; the removed
constructor names go through the removal map. DCN already takes its geometry
from the grid layer (`GridLayerMixin`: the shared concentrated space grid and
the shared `build_time`). It now takes its configuration from `PDEParams` through
the same binder every shared-grid solver uses, resolved over the DCN route table
of section 4.2, whose `standard` entry reproduces today's plan exactly.

Honoured: `points`, `eps_crit`, `num_std`, `bounds`, `max_points`, `max_steps`,
`day_count` through the layout, as today; `terminal_damping_steps` and
`event_damping_steps` as full counts in DCN's own form (each damped interval is
two implicit half-steps; the terminal count arms the march off maturity and the
event count re-arms it after every observation event, which is exactly the
loop's `rann` logic today); `theta` on the undamped steps (today's literal 0.5)
and `event_theta` on the event-damped half-steps (today's literal 1.0; terminal
damping stays 1.0). Rejected: an explicit `steps_per_day` or `time_steps` (DCN's time resolution
is its observation schedule, and `price_detailed` already refuses a layout whose
nodes are not the observation dates) and an explicit `event_projection` of
CELL_AVERAGE (DCN's events are nodal masks). `cache_enabled` is operational as
everywhere. The `points >= 201` check and the stepping loop are unchanged;
`DCNPDEResult.num_space_nodes` keeps its name (a result field, not a knob).

Bitwise at the defaults and at every explicit `points` the tests use (601, 1201,
2401): the route table and the pass-through of the literals 0.5 and 1.0
reproduce today's arithmetic. DCN has no certificate; its MC cross-checks are the
tests that exist.

## 7. The 2D solvers

`_Heston2DSnowballPDEBase`, `_Heston2DPhoenixPDEBase`, and `event_damped_step_keys`
keep reading `params.theta` and `params.event_theta`, and replace their reads of
`params.use_rannacher` and `params.event_rannacher_steps` with the resolved
`GridConfig`'s `terminal_damping_steps > 0` and `event_damping_steps`. Same values
as today's defaults, so bitwise. `snowball_vol_pde_solvers.py` keeps reading
`bus_days_in_year` at its one site (`EngineParams` field, out of scope). Nothing else
in 2D changes.

## 8. Verification

### 8.1 Byte-compare gate (the proof of bitwise)

`test/pde_bitwise/capture_book.py` prices a fixed book and writes every output as
`float.hex()` into JSON. It is run twice on the same machine, back to back: once on
the base commit in a detached worktree (`PYTHONPATH=$PWD <main venv>/bin/python`),
once on the branch. **The diff must be empty for every row** except the local-vol
discrete-barrier rows, which are reported as deltas against their analytic oracle
(section 6.1). The base JSON is not
committed (cross-architecture goldens are fragile); the diff report is attached to
the merge commit message.

Book (all at `accuracy` fast, standard, and high unless noted):

- Facade products via `PDEEngine`: European, American (with and without exercise
  dates), Barrier (continuous and discrete), DoubleBarrier, OneTouch, DoubleOneTouch,
  Snowball (continuous KI; discrete KI at monthly dates; discrete KI at daily dates,
  the intraday certificate's contract; knocked-in), KOResetSnowball, Phoenix (with
  memory), each on a flat environment and a term-structure environment.
- Outputs per product: `price`, `calculate_greeks` (price/delta/gamma),
  `GreeksCalculator` bump Greeks through `create_bump_context`, and
  `calculate_event_stats` where supported (snowball, phoenix, KO-reset).
- An `event_projection=NODAL` row for the snowball.
- Scheme-setting rows for the snowball and the European: `theta=1.0`, and
  `grid=GridConfig(terminal_damping_steps=0, event_damping_steps=1)`. The second
  proves the damping counts alone reproduce what `scheme_config_overlay` produced
  from the deleted booleans.
- Local-vol snowball and phoenix on a `GridVolSurface` fixture.
- Local-vol vanilla and continuously monitored barrier at the defaults and at
  `points=600, time_steps=200` (base `PDEParams(grid_size=600, time_steps=200)`,
  branch `grid=GridConfig(points=600, time_steps=200)`): must match. Local-vol
  discretely monitored barrier at the same settings: **oracle deltas, not a match**
  (section 6.1).
- A European and a snowball with `grid=GridConfig(time_steps=N)`, `N` equal to the
  fill the `standard` density produces on that product (1,008 for a one-year
  European on the 252 basis): must match the density rows bit for bit. A budget
  equal to the density's fill reproduces it.
- Heston snowball, SLV snowball, Heston phoenix at their defaults (2D re-point).
- `DCNPDEEngine` and `LocalVolDCNPDEEngine` at defaults and at `points=601` (base
  `num_space_nodes=601`): must match.
- One snowball through a prepared `PricingSession` (execution adapters) and one
  through the intraday PDE route.
- One snowball and one European on a `bus_days_in_year=244`, `BUSINESS_DAYS`
  environment with a calendar. **Must match**: the grid day is still
  `GridConfig.day_count`; this row guards that nothing starts reading the
  environment's convention before sub-project 3.

### 8.2 Anchors and identities

Two guards, both already in the suite, both must pass unchanged:

- `assert_anchors` for every banked PDE certificate (`test/modelvalidation/test_anchors.py`,
  `test_banked_certificates.py`): the release procedure's "anchors only" path for a
  bitwise refactor. No study YAML is edited; none names a removed field.
- `test_banked_cells_keep_their_identity` (`test/modelvalidation/test_variant_case_builders.py`):
  no candidate identity moves. Reference points, the `ordinary` PDE cell of each
  2026-09-28 flat-BSM certificate: snowball `c5b6a27b…`, phoenix `6a9aae02…`,
  ko-reset `f2c9bd52…`. Decision 14 is what keeps them; this test is what checks it.
  It is run after `GridConfig.time_steps` lands (decision 16) and must still pass.
- The schema-2 intraday certificate (`snowball-intraday-daily-ki-bsm`) adds an
  implementation digest over the PDE source trees to its identity, so its identity
  moves under any edit to the PDE package, this refactor included. That is by
  design and outside the identity guard, which registers only the schema-1
  studies. Its anchors must pass unchanged, which is the release procedure's
  "anchors only" claim for it; the moved digest means only that a future `amend`
  re-runs its cells rather than carrying them.

### 8.3 Test changes

| Test | Change |
|---|---|
| `test_pde_engine_dispatcher.py` | Drop the `method` cases; add a case that `method=` raises with the replacement text. |
| `test_pde_engine.py` | Unchanged; `theta=` stays a field. |
| `test_pde_event_projection.py` | NODAL stays; `event_rannacher_steps=1` becomes `grid=GridConfig(event_damping_steps=1)`, so every row keeps exactly the schedule it had. The two `TestEventDampingPolicy` tests that call `BackwardOperator.theta_by_step` (around lines 1040–1074) are rewritten against the layout-derived schedule (`_theta_schedule_from_layout` on a built `TimeLayout`) with the same per-step assertions; `rannacher_at_events=False` becomes `event_damping_steps=0`. |
| `test_pde_quad_audit_regressions.py` | Replace `use_rannacher`/`rannacher_steps` arguments; its two `theta_by_step` tests (around lines 103–113) are rewritten the same way with `terminal_damping_steps=1` and `2`; `TestBGKMonitoringSpacing` and `TestKOResetBGKMode` are deleted with the mode. |
| `test_bgk_continuous_ki.py` | Deleted (PDE-only: it drives `SnowballPDESolver` and `PhoenixPDESolver`). |
| `test_continuous_ki_scope.py` | The BGK "deliberate exception" arm goes; the structural assertions that the continuous-KI machinery is never built for discrete, European, and no-KI products stay, now without an exception. |
| `test/execution/test_pde_prepared_adapters.py` | `TestBGKPreparedSession` deleted (its finding, a fingerprint of the pre-BGK request, is moot). |
| `test_sacva_snowball_exposure.py` | `test_bgk_ki_mode_deferred` deleted with the guard. |
| `test_snowball_quad_engine.py` | Unchanged (QUAD keeps its mode). |
| `test_pde_continuous_ki_first_passage.py`, `test_vol_pde_continuous_ki.py` | Drop the `"none"` arms and the "can be disabled" test; keep the price-moves-down and convergence assertions against the MC/analytic references they already use. |
| `test/pde_grid/test_snowball_transform_oracle.py` | Deleted (self-described scaffolding for the legacy jump code). |
| `test_backward_operator.py` | Deleted with the module. |
| `test/pde_grid/test_solver_seam.py`, `test_pde_term_structure_solvers.py`, `test_pde_fixed_bump_grid.py` | Replace `use_rannacher`/`rannacher_steps`/`rannacher_at_events`/`use_banded_solver`/`cache_strategy` arguments; a "no damping" schedule is `GridConfig(terminal_damping_steps=0, event_damping_steps=0)`. |
| `test/pde_grid/test_grid_config.py`, `test_time_builder.py` | `day_count` stays; damping assertions unchanged. Replace the `make_pde_params` test with a `from_config` test. Add: `GridConfig(400)` raises `TypeError`; `GridConfig.key` has eleven entries; the one-basis rule (an overlay `time_steps` clears the preset density, both explicit raises, `with_*` helpers clear the other); the budget fill is proportional with a floor of one per interval, `requested_steps` is its sum, `max_steps` caps it; a budget equal to a density's fill gives a bit-identical `TimeLayout`; `GridConfig.evidence()` omits an unset basis and nothing else. |
| `test/modelvalidation/test_variant_case_builders.py` | Unchanged; `test_banked_cells_keep_their_identity` must pass with the new field (decision 14). |
| New `test/pde_grid/test_grid_precedence.py` | The section 4.2 precedence tables row by row: each resolution-time conflict raises with the named remedy; mandatory nodes survive a cap that the intervals alone exceed; a density over the cap scales the extras only; a budget below the interval count floors to one per interval and reports `actual_steps > requested_steps`; damping counts never change the fill and spill backward; a `bounds` entry beats the envelope on its side only and a hard edge beats both; a critical price pushed outside by `bounds` lands in `ignored_critical_prices`; `points` is exact; a missed `eps_crit` raises rather than coarsening. Existing-behaviour rows assert today's layouts bit for bit (same-machine). |
| `test/modelvalidation/test_snowball_study.py`, `test_phoenix_study.py` | Unchanged; their `grid["day_count"] == 252` assertions keep holding. |
| `test_snowball_pde_date_schedule.py`, `test_greeks_theta_schedule.py`, `test/intraday/test_context.py` | Unchanged (244 environments; numbers unchanged in this release). |
| `test_engine_param_profiles.py` | Quad-only for profiles; PDE `from_config` round-trip; `make_engine_params("pde")` raises. |
| `test_local_vol_equity_engines.py`, `test_barrier_vol_pde_engines.py`, `test_barrier_vol_participation_expiry.py`, `test_barrier_numerical_settlement.py`, `test_vol_model_terminal_settlement.py`, `test_vol_model_term_structure_compatibility.py` | `PDEParams(grid_size=N, time_steps=M)` becomes `PDEParams(grid=GridConfig(points=N, time_steps=M))`, a straight move. Vanilla and continuous-barrier values are unchanged; the discrete-barrier tolerances are re-checked on exact observation nodes and any that move are re-derived with the delta reported. |
| `test_dcn_pde_solver.py`, `test_dcn_vol_pde_solvers.py`, `test/pde_grid/test_frozen_bump_layouts.py` | `DCNPDEEngine(num_space_nodes=N)` becomes `DCNPDEEngine(params=PDEParams(grid=GridConfig(points=N)))`; the invalid-surface test is unchanged. |
| New `test/test_pde_params_surface.py` | Every removed name raises with its replacement text (parametrised over the removal map); `PDEParams("high")` raises `TypeError`; `resolved_grid()` returns the preset expansion and its docstring names the cap; `from_config` rejects `profile`. |
| New in `test_local_vol_equity_engines.py`, `test_barrier_vol_pde_engines.py` | The applicability table, row by row, for both local-vol routes: `points`, `time_steps`, and an explicit `steps_per_day` reach the kernel (node count, `len(step_dt)`); the route default is 200 steps; a discrete observation date is an exact node; `theta` is honoured; vanilla `terminal_damping_steps=0` switches the half-step startup off and `=2` raises; explicit `eps_crit`, `num_std`, `bounds` raise; on the barrier an explicit damping count, `event_theta=0.7`, or any explicit `event_projection` raises; `cache_enabled=False` is accepted. |
| New in `test_dcn_pde_solver.py` | The DCN column: `accuracy="high"` gives 1601 points; an explicit `steps_per_day` or `time_steps` raises; `event_projection=CELL_AVERAGE` raises and `NODAL` is accepted; `terminal_damping_steps=1, event_damping_steps=1` changes the price (counts applied, not `> 0`); `theta=1.0` changes the price; defaults equal today's plan (`resolved` config equals the literal table). |
| New in `test_heston_pde_engines.py` | 2D damping keys follow the resolved `GridConfig` counts: default equals today's set, 0 disables, and a non-default count changes the damped key set. |

Examples: `example/pde_engine_demo.py` (three `method=` sites),
`example/engine_param_profiles_demo.py`, `example/snowball_quad_mc_pde_demo.py`
(five `make_pde_params` sites) move to `PDEParams(accuracy=...)` /
`from_config`. `example/mo_volmodels/16_adi_greek_certification.py` and the
modelvalidation builders pass only `accuracy`, `cache_enabled`, `points`,
`steps_per_day` and need no change.

## 9. Docs and release

- `docs/engine_param_guide.md`: PDE half rewritten as the section 4.1 table plus
  the `GridConfig` field table and the removal map; canonical imports. It states
  the day basis explicitly (252 per solver year, not exchange sessions) and the
  route applicability table of section 4.1, each with the sub-project 3 pointer.
- `README.md` (the `make_pde_params` snippet) and `quantark/asset/equity/CLAUDE.md`
  ("Engine Parameters") updated to the final surface.
- `CHANGELOG.md`: `## [0.6.0]` with an "Added" line for `GridConfig.time_steps`, a
  "Removed" table copied from the removal map,
  a "Changed" note for the two local-vol solvers (configured by `PDEParams`; the
  discrete barrier now observes on exact nodes, oracle deltas attached; previously
  ignored `accuracy`/`grid` now honoured or rejected per the applicability table) and for
  DCN (configured by `PDEParams`; `accuracy` presets), the `ki_monitoring_mode`
  removal with its two
  honest alternatives (QUAD's field; a continuous declaration on the product), and a
  pointer to this spec.
- `pyproject.toml` version 0.6.0.

## 10. Roadmap: sub-projects 2 and 3

Recorded here so the order and the gates are settled; each gets its own spec and
plan after the previous gate passes.

### Sub-project 2 — one core (bitwise)

Scope: one core that assembles operators, marches value columns, applies boundaries,
and retains requested outputs; product adapters supply terminal payoffs, exercise
obstacles, lifecycle/regime/memory/stage columns, and ordered event
transformations. Concretely:

- A single θ-step kernel replaces the five copies (base sparse sweep, snowball
  two-surface sweep, snowball event-stats sweep, phoenix vector sweep, and the
  already-deleted `BackwardOperator`). It advances any number of columns and takes
  boundary values as inputs, so the value sweeps' "set before step" and the
  indicator sweep's "carry forward" conventions both fit. Backend stays fixed per
  family (sparse LU for the simple solvers, banded for the two-surface family) so
  the gate stays bitwise.
- One coefficient assembler for scalar and spatially varying volatility, preserving
  term curves, the trading clock, and zero-diffusion steps; replaces
  `_calculate_coefficients` / `_build_step_coefficients` /
  `_flat_exact_step_coefficients`.
- One preparation path for direct pricing, sessions, bumps, intraday, and life
  surfaces; frozen spatial geometry across bumps; distinct propagation and readout
  columns.
- `engine.explain(product, env, *, lifecycle_state=None)`: the same preparation
  path without the march, reporting requested versus delivered nodes and steps,
  cap and scaling flags, event nodes and their projection, the per-step scheme
  schedule, and the day basis. Supersedes `resolved_grid()` for "what will this
  request actually do".
- Caches keyed on complete numerical identities; the session matrix pack becomes
  the kernel's cache handed across.
- Event probabilities and discounted cashflow components as indicator columns in
  the same march (folds `_compute_event_stats`).
- Public protocols — operator factory, time stepper, readout — with the built-ins
  behind them; extension outputs validated for shape, finiteness, and declared
  capabilities; failures propagate. Each component exposes a fingerprint (no
  registry, no versioning system). Components without a reproducible fingerprint
  price directly but cannot reuse banked certification or prepared artefacts. The
  built-in Crank-Nicolson stepper's configuration object carries the four scheme
  settings of section 4.3, which leave `PDEParams` and `GridConfig` at that point;
  a custom stepper receives its own configuration, not these. That relocation is a
  `GridConfig` field change and therefore an identity move (decision 14): it lands
  with the re-serialization of the identity, not silently.

Gate: byte-compare of the section 8.1 book plus anchors. Prerequisite: sub-project 1
merged.

### Sub-project 3 — numerical policy upgrade (certification-gated)

Each item is its own commit on the clean core so number movements are attributable;
then one golden regeneration and one full re-certification pass.

| Item | Effect |
|---|---|
| The grid day becomes the pricing environment's business day (decision 6). `GridConfig.day_count` is removed; `MarketSnapshot` gains `bus_days_in_year` (required, positive) set from `pricing_env.bus_days_in_year`; `GridRequest` gains `day_count` (required, positive; frozen geometry, in the layout cache key, survives `rebind_time`), set by the three library request builders; `build_time` reads `request.day_count`. Under `BUSINESS_DAYS` the product `Δt · day_count` is the exact number of business days in an interval, so `steps_per_day` is literally steps per business day; under `CALENDAR_DAYS` it is the trading-day equivalent at the desk's convention. | 252 environments unchanged; 244 environments about 3% fewer steps; every banked PDE identity moves (field removal). |
| Two implicit half-steps on each of the first two intervals after every terminal or event discontinuity; coefficients and boundaries recomputed on the actual sub-intervals. | Every 1D price and Greek moves. |
| Coefficient-break times (curve knots, vol term pillars, trading-clock breaks) inserted as exact nodes. | Term-structure environments move; flat unchanged. |
| Routes with no interior event nodes (European, American) default to a `time_steps` budget instead of the per-day density (decision 16 makes it available; the default is the user's call then). | Their numbers move. |
| Fail with diagnostics when requested resolution exceeds `max_steps`/`max_points`; raise the default `max_steps` so the presets never bind below five years. | Cells scaled today (5y standard, 3y+ high) move. |
| `DCNPDEEngine` onto the common core: Dirichlet boundaries, the shared damping schedule, and sub-stepping so `steps_per_day` is honoured. | DCN moves; re-certify against DCN MC. |
| Local-vol vanilla and barrier space axis onto the shared concentrated grid: `eps_crit`, `num_std`, `bounds`, and the full damping schedule honoured. | Oracle-tested only. |
| KO-reset native PDE event statistics; the QUAD delegation and residual adjustment go. | Event stats move; PV unchanged. |

A cross-engine "dense discrete monitoring priced as continuous" approximation is
not planned. If one is ever requested it is its own design, keeping the product's
original contract as provenance; it is not a solver parameter and not a product
flag (decision 12).

A `steps_per_year` rename was considered and dropped: with the day defined as the
environment's business day (decision 6), `steps_per_day` is the exact name, and a
per-year density would have to be re-expressed per desk convention anyway.

Gate: full certification per the release procedure.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| A legacy-branch deletion in the 3400-line snowball solver changes the default path. | The byte gate covers snowball on flat and term environments, both KI types at monthly and daily dates, knocked-in, and NODAL rows. |
| The 2D constant re-point misses a read. | Heston/SLV rows in the byte gate; grep for every removed field name must return zero hits outside the removal map. |
| A `GridConfig` edit slips in and re-keys every banked certificate. | Decision 14; `test_banked_cells_keep_their_identity` is in the merge gate; the review checks the `GridConfig` field list against section 4.2 verbatim. |
| External consumers (the OTC price adapter) pass a removed name. | They get a `ValidationError` with the replacement; the changelog table is the migration note. |
| The local-vol discrete-barrier numbers move inside a "bitwise" release. | Declared, not hidden: own commit, excluded from the byte gate, oracle deltas in the merge message and changelog; the solver has no goldens or certificate. |
| The evidence rule (an unset optional is absent) hides a real change. | Only an unset optional is omitted; every set value enters the dict, and a set `time_steps` moves the identity as it must. The identity guard runs after the field lands and must pass unchanged. |
| A route table makes `accuracy="high"` mean something different on DCN (spatial only). | Stated in the docs table and the DCN column of section 4.1; `explain` (sub-project 2) shows the route's plan. |
| The applicability check misses a field and a route silently ignores it. | The section 4.1 table is tested row by row on every route (section 8.3); the review checks the table against the check's field list verbatim. |
| The four scheme settings sit two-plus-two across `PDEParams` and `GridConfig` until sub-project 2. | Accepted: regrouping them now would change the `grid.*` fields the certificates record (decision 14); sub-project 2 groups them into the built-in stepper's config with the identity re-serialized. |
| Anchor tests fail because a study YAML names a removed field. | Verified: study YAMLs name only `accuracy`, `points`, `steps_per_day`, `cache_enabled`. |
| A 244-convention desk expects its PDE fill to follow its business days. | Not in this release; the docs state the 252 basis and the sub-project 3 pointer. |
| A desk relied on PDE BGK for a daily-KI book. | No non-test consumer exists (grep of `quantark/`, `example/`, `docs/`); SA-CVA already refused it; the changelog names the two alternatives. The exact daily path is the certified one. |

## 12. Revision record (2026-09-29)

The 2026-09-28 text was reviewed against an alternative, "core first, one API
cutover" (`2026-09-29-pde-1d-core-first-refactoring-design.md`). Each of its
findings below was verified in the repository at `6631dfba` before being adopted;
the alternative's ordering and several of its reversals were not adopted.

**Adopted, with evidence:**

| Finding | Evidence | Change here |
|---|---|---|
| Removing `GridConfig.day_count` re-keys every banked PDE certificate; "anchors only" was false as written. | `engine_config()` serializes `dataclasses.asdict` of the resolved `GridConfig`, so the identity holds `grid.day_count: 252`. Reproduced with the identity guard's own reconstruction: snowball `c5b6a27b… → 39bfc3f1…`, phoenix `6a9aae02… → 5209a3a7…`, ko-reset `f2c9bd52… → 469c681d…` (69 + 42 + 42 PDE cells; localvol-1d and the intraday study also bank it). | Decision 6 re-sequenced to sub-project 3; decision 14 added; section 8.2 names the guard. |
| The local-vol field mapping was dishonest. | Vanilla kernel: `rannacher: bool` = two implicit half-steps (a different startup than BSM's full-step damping); barrier kernel: no damping argument; explicit `s_max=400` becomes `401.005…` by grow-only strike alignment. | Decision 7 first replaced by constructor arguments, then, at the user's direction the same day, by a single `PDEParams` surface with a per-route honoured / inapplicable / rejected contract (section 4.1 table, section 6). |
| Local-vol and DCN configured outside `PDEParams` is a second configuration surface. | `DCNPDEEngine` already runs on the shared grid layer (`layout.spatial`, shared `build_time` at one step per observation interval, `rann` counts re-armed after events); only its entry point was bespoke. The LV kernels accept an arbitrary `step_dt` array, so the shared time axis fits them exactly. | Decisions 7, 8, 15 (user, 2026-09-29): one surface, one applicability table, DCN bitwise via a route preset table, LV time axis shared; with decision 16 the LV route table keeps today's 200-step plan, so only the discrete barrier changes. |
| A total time-step budget belongs on `GridConfig`; day-based nodes are not a must, least of all for path-independent products. | `build_time` already lays a single interval out as `linspace(0, T, n + 1)`, so a budget reproduces the legacy `time_steps` bit for bit; the resolved grid dict of every banked certificate sets all ten fields, so an unset optional can be omitted from the evidence without moving any hash. | Decision 16 (user, 2026-09-29): `GridConfig.time_steps`, one-basis rule, evidence rule under decision 14, LV route table on the budget, sub-project 3 row for a path-independent default. |
| With this many grid fields, incompatible values need a stated priority. | Read from the builders: `_auto_bounds` (envelope, then `bounds`, then hard edges), `build_space` (`points` exact, `eps_crit` a checked target, out-of-domain criticals excluded and listed), `build_time` (mandatory nodes, cap scaling of extras, damping sets after the fill), the binder's bounds composition check. Silent today: an explicit budget over the cap, an explicit day basis with a budget. | Decision 17 (user, 2026-09-29): normative precedence tables in section 4.2, new resolution-time errors for the silent cases, a row-by-row test file. |
| The 244-environment fill change is a number change inside a bitwise spec. | Section 5.3 of the old text admitted "rows expected to change". | Moved to sub-project 3, its own commit under the full re-certification. |
| Positional `GridConfig` construction would re-bind after a field removal. | `day_count` is field 8 of 10; zero positional constructions in the repo. | Decision 11: `kw_only=True` on both dataclasses. |
| `resolved_grid()` cannot show the step cap. | `max_steps=5000` scales 5,040 → 5,000 (5y standard) and 6,048 → 5,000 (3y high); `TimeLayout.fill_scaled` already records it. | Decision 10 reworded; `explain` added to sub-project 2. |
| `theta=1.0` is not "monotone". | Negative operator coefficient and update-matrix entry at r=0.1, σ=0.01, uniform log-spacing 0.1. | Decision 13; section 4.1 table. |
| Two test files outside `test_backward_operator.py` call `theta_by_step`. | `test_pde_event_projection.py` (two tests), `test_pde_quad_audit_regressions.py` (two tests). | Section 8.3 rows. |
| `ki_monitoring_mode` is an autocallable-only approximation switch on a shared params object; the solver should follow the product's monitoring. | Read by three solvers, inert elsewhere; the PDE copy exists for QUAD comparability (its own comment); the intraday daily-KI certificate's PDE candidate prices daily discrete KI exactly with no BGK; no non-test consumer. | Decision 12 (user, 2026-09-29): removed from `PDEParams`; BGK stays QUAD-only. Sections 4.1, 4.4, 5.4, 5.6, 5.7, 8. |

**Not adopted, and why:**

- *Internal consolidation before any public change, one cutover at the end.* The
  three-sub-project order stands: each sub-project has a gate that can be checked
  when it lands; the alternative's Stage A (baseline capture of every route at every
  preset on 252 and 244 environments with timed resource gates) has no file-level
  scope and names "indefinite architecture project" as its own first risk.
- *Keep a fixed 252 basis as the final semantics.* The environment's business day
  remains the target (decision 6); only the sequencing moved.
- *No public operator / stepper / readout protocols.* They are the core plan's
  sub-project 2 and stay there.
- *Detach `PDEParams` from `EngineParams`.* Cross-engine; out of scope, as before.
- *`explain` now instead of `resolved_grid()`.* `explain` needs the single
  preparation path, which is sub-project 2's deliverable; `resolved_grid()` is kept
  with an honest docstring.
