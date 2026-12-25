# Engine parameter guide

How to set up the engines: presets and configs, every `PDEParams` field, event statistics and the RQMC target. The docstrings
of `quantark/asset/equity/param/` have the full schema. How the PDE solvers share one core is in `docs/pde-core.md`.

## Presets and configs

For QUAD batch pricing, you can use named presets, factory helpers, or YAML/JSON
configs instead of tuning many individual parameters. PDE has no profile tier:
`PDEParams` is small enough to write out, and `PDEParams.from_config` reads the
same field names from a mapping, YAML, or JSON.

```python
from quantark.asset.equity.engine.pde import GridConfig
from quantark.asset.equity.param import PDEParams, make_quad_params

quad_params = make_quad_params(profile="barrier_sensitive")
pde_params = PDEParams(accuracy="standard")
pde_barrier = PDEParams(grid=GridConfig(points=600, steps_per_day=6.0))
pde_loaded = PDEParams.from_config({"accuracy": "high", "grid": {"time_steps": 800}})
```

Quad presets accept either preset names or explicit config objects; see the docstrings in `quantark/asset/equity/param/` for the full schema.

## PDE parameters

Every 1D PDE route (`PDEEngine` and its solvers, the local-vol vanilla and barrier
solvers, DCN) is configured by one `PDEParams`, keyword arguments only:

| Field | When to change it | What happens |
|---|---|---|
| `accuracy` | A faster preview or a finer answer. | Selects the `GridConfig` preset: fast (200 pts, 4/day), standard (400, 4/day), high (800, 8/day). |
| `grid` | Override one preset field. | Each non-`None` `GridConfig` field replaces that preset value; the rest inherit. |
| `stepper` | A different time weighting or damping schedule, or you are writing a stepper. | `None` is the built-in `CrankNicolson()` (below). A custom stepper runs on every 1D route; under continuous knock-in it must advance through `CrankNicolson.step`. |
| `operator` | You are writing an operator (an exponentially fitted stencil, say). | `None` is the built-in `CentralDifference()`: the central-difference tridiagonal with upwind rows on zero-diffusion steps. A custom operator is refused (`PricingError`) under continuous knock-in. |
| `readout` | You are writing a readout. | `None` is the built-in `StandardReadout()`: linear price interpolation, delta and gamma from the local cubic. |
| `event_projection` | Validating the event treatment. | `None` is `"cell_average"` on every core route: the autocallables, the barrier / double-barrier / one-touch / double-one-touch discrete observations, and the DCN's daily dates. `"nodal"` assigns whole nodes (the 0.7.0 base-family mask). Continuous monitoring and a valuation-date observation stay nodal either way. |
| `cache_enabled` | Memory pressure, or a fresh solve every call. | The same numbers to round-off: a cached run shares one factorization across intervals whose `dt` differ by an ULP. |
| `march_backend` | Speed (needs `quantark[accel]`). | `None` is the Python march; `"numba"` advances plain steps in a compiled kernel, within 1e-9 relative of it. `QUANTARK_PDE_MARCH_BACKEND` sets the process default. See `docs/pde-core.md`. |

`CrankNicolson` (`quantark.asset.equity.engine.pde.core.components`) carries the
scheme's settings:

| Setting | When to change it | What happens |
|---|---|---|
| `theta` (0.5) | Ringing that damping does not cure, or a more diffusive scheme. | 0.5 is Crank-Nicolson (second order), 1.0 backward Euler (first order). |
| `event_theta` (1.0) | Studying damping strength after events. | The weight on the event-damped steps after each interior event. |
| `damping` (`None`) | See "Damping" below. | `"half_step"`: each damped interval is split in two; both halves take `event_theta` below an event and 1.0 at the terminal node; `"full_step"`: whole damped steps. `None` is the route's form. |
| `terminal_damping_steps` (`None`) | Checking the payoff kink's smoothing. | Damped intervals off the payoff; `None` is the route's count, 0 disables. |
| `event_damping_steps` (`None`) | Studying damping strength after events. | Damped intervals below each interior event node; `None` is the route's count, 0 disables. |

The route defaults (`DAMPING_DEFAULTS`, form, terminal count, event count):

| Route | Default |
|---|---|
| Core, product without continuous knock-in | half-step, 1, 1 |
| Core, product with continuous knock-in | full-step, 1, 2 |
| 2D (Heston, SLV) | full-step, 1, 2 |

Every 1D route is a core route, DCN and the local-vol vanilla and barrier included (0.10.0
removed their own rows).

The class is read from the contract alone (`continuous_knock_in`), never from the spot or
the knocked-in state, so a spot bump cannot change it. **A count means intervals of the
form in force:** `CrankNicolson(event_damping_steps=2)` with no form gives two halved
intervals on every core solve without continuous knock-in, where 0.7.0 gave two whole
steps; under continuous knock-in it keeps its 0.7.0 meaning. `damping="full_step"` with
explicit counts restores the old meaning everywhere; on its own it takes the route's counts,
`(full_step, 1, 1)` on the core, which 0.7.0 never used. The 0.7.0 schedule is `pde_070` below.
A `CrankNicolson` subclass is a custom stepper, used as given: set all three fields.

```python
from quantark.asset.equity.engine.pde.core.components import CrankNicolson

pde_euler = PDEParams(stepper=CrankNicolson(theta=1.0))
pde_070 = PDEParams(stepper=CrankNicolson(damping="full_step", terminal_damping_steps=1, event_damping_steps=2))
pde_loaded = PDEParams.from_config({"accuracy": "high", "stepper": {"terminal_damping_steps": 0}})
```

**Damping: when to change it.** Time error at standard against each case's own limit
(pv unless stated; spec `docs/superpowers/specs/2026-10-01-pde-1d-numerical-policy-design.md` §4.2):

| Case | Full-step (1, 2) | Two intervals halved | Half-step (1, 1), the default | Undamped |
|---|---|---|---|---|
| European | −8.8e-7 | −8.8e-7 | −3.0e-7 | +2.8e-7 |
| Barrier, monthly | +3.6e-5 | +1.8e-5 | +7.4e-6 | −3.1e-6 |
| Snowball, monthly discrete KI | +9.5e-5 | +4.8e-5 | +2.3e-5 | −2.2e-6 |
| Snowball, daily KI | +3.0e-3 | +1.5e-3 | +6.3e-4 | +4.3e-5 |
| Snowball, daily KI, spot 86: delta | +1.1e-3 | +5.3e-4 | +1.5e-4 | −2.1e-4 |
| Snowball, daily KI, spot 86: gamma | −5.6e-4 | −2.2e-4 | +1.5e-4 | −1.2e-3 |

Undamped Crank-Nicolson has the smallest pv error and the worst gamma next to a barrier.
Under discrete knock-in the half-step default cuts the pv time error three to eight times
on the Phoenix and KO-reset too (flat market, daily KI: Phoenix +3.7e-3 → +7.4e-4,
KO-reset +1.9e-3 → +3.9e-4) and on the local-vol Snowball and Phoenix (calm surface,
daily KI: +9.6e-3 → +2.0e-3). It costs one extra step per event and one at the terminal
node: daily KI goes from 1,008 to 1,260 steps. Where it is worse, and stays the default:

- gamma one point above a daily knock-in barrier on the local-vol calm surface at
  standard (Snowball 3.7e-4 → 1.5e-3, Phoenix 1.8e-4 → 1.6e-3); pv improves seven times
  and delta eleven to thirteen times in the same cells, and the Snowball's gamma is better
  from 8 steps per day. Raise `steps_per_day` if that gamma matters;
- delta and gamma on the local-vol crash surface at spot 102.5%, under a coupon barrier at
  102.9% and a KO barrier at 103% (1.7e-5 to 4.9e-5 and 4.6e-5); pv improves six times.

The local-vol Phoenix takes the half-step default with the core, but no certification
study covers it: it is not a certified route.

Products with continuous knock-in keep full-step. Since 0.20.0 the 1D routes solve the
knock-in as an interface inside each step, in place of the earlier first-passage
correction, so the price no longer drifts as `steps_per_day` grows. **What is left is mostly
spatial: on a continuous-knock-in product, raise `points`.** Price error per 100 notional
against QUAD V2 (KO 103 monthly, KI 85, coupon 15%, r 2.5%, q 3%; measured on 0.20.5):

| Case | 400 points, 4/day (default) | 400 points, 32/day | 800 points, 4/day | 1,600 points, 4/day |
|---|---|---|---|---|
| 1 year, vol 22%, spot 100 | +1.5e-4 | +9.6e-5 | −3.7e-4 | −4.5e-5 |
| 3 months, vol 22%, spot 100 | −3.9e-4 | −5.0e-4 | −1.0e-5 | +8.8e-5 |
| 1 year, vol 8%, spot 86 | +1.7e-4 | +1.4e-4 | +6.5e-5 | +3.6e-5 |

The barrier falls between nodes, so the error need not fall at every refinement. The 2D
Heston / SLV solvers still use the first-passage correction.

**Projection.** A discrete observation of the barrier family enters each dual cell at the
record's exact level instead of overwriting whole nodes. Monthly observations, flat
market, against exact-GBM Monte Carlo (spec §4.6):

| Product | Nodal mask (0.7.0), 400 points | Dual-cell projection, 400 points |
|---|---|---|
| Up-and-out call, K 100, B 130 | −0.81%, −21 SE | −0.05%, −1.2 SE |
| Down-and-in put, K 100, B 85 | +0.22%, +8.8 SE | +0.05%, +2.2 SE (the far-field row; fixed in 0.8.0) |
| Double knock-out call, K 100, (80, 120) | +1.89%, +34 SE | +0.01%, +0.2 SE |
| One-touch up 115 | +0.03%, +1.5 SE (+0.9% at 200 points) | −0.02%, −0.9 SE |
| Double one-touch (85, 115) | −0.45%, −28 SE | −0.02%, −1.1 SE |

Greeks, largest error at 400 points over 93 knock-out and touch cells against an exact
recursion:

| First observation in | Quantity | Nodal (0.7.0) | Projection | Projection and half-step (0.8.0) |
|---|---|---|---|---|
| 1 month | pv | 4.1e-2 | 1.5e-4 | 1.7e-4 |
| | grid delta / gamma | 1.7e-3 / 2.2e-4 | 1.8e-5 / 1.9e-6 | 9.8e-6 / 1.7e-6 |
| 5 days | pv | 5.3e-2 | 3.2e-4 | 2.1e-4 |
| | grid delta / gamma | 1.9e-3 / 8.3e-4 | 1.8e-4 / 7.2e-5 | 4.9e-5 / 2.2e-5 |
| 1 day | pv | 4.5e-2 | 7.9e-3 | 1.1e-3 |
| | grid delta / gamma | 9.4e-3 / 9.7e-3 | 3.4e-3 / 9.1e-3 | 8.5e-4 / 1.8e-3 |

`GridConfig` fields: `points`, `steps_per_day` (a density per **business day of the
pricing environment**: `PricingEnvironment.bus_days_in_year`, carried on
`GridRequest.day_count`) or `time_steps` (a total budget over the horizon; exactly one
time basis is in force), `eps_crit`, `num_std`, `bounds`, `max_points`, `max_steps`.
A 244-day environment gives a one-year Snowball 972 steps where a 252-day one gives
1,008.

`max_steps` (12,000) caps the delivered step count, half-step nodes included. **A grid over
it raises** `ValidationError` naming the count it needs and both fixes, raise
`GridConfig(max_steps=...)` or lower `steps_per_day`; it is never scaled down. A
five-year `high` Snowball asks 10,080 and fits; on a 252-day environment the default cap
holds a little under six years at `high` and twelve at `standard` (half-step nodes count),
and a six-year monthly Snowball at `high` raises where 0.7.0 scaled it.

Since 0.10.0 every 1D route honours every field. The local-vol vanilla and barrier
solvers, `DCNPDEEngine` and `LocalVolDCNPDEEngine` march on the shared core with the
shared presets, the cell-average projection, the core's damping rows, the shared domain
rule and the built-in readout, and take a custom stepper, operator or readout like any
other 1D solver. `quantark.asset.equity.engine.pde.route_applicability.ROUTE_RULES` keeps
one row, the 2D Heston / SLV autocallables': they damp in whole steps, and an explicit
`damping="half_step"` raises `ValidationError` there. What the shared presets mean on
the moved routes:

- The local-vol vanilla and continuously monitored barrier take the core's time density,
  not 0.9.0's step budget (200 at `fast` and `standard`, 400 at `high`).
  `GridConfig(time_steps=200)` restores the `standard` budget at a cost
  (price units at spot 100) of at most 1.4e-5 on a vanilla and 3.4e-5 on a continuous
  barrier, but up to 5.4e-4 monthly, 4.3e-3 weekly and 2.6e-2 daily.
- A daily monitored barrier at `standard` (4 steps per day) carries about 1e-3 of time
  error: +9.3e-4 / +2.1e-4 / +1.1e-5 at 4 / 8 / 16 steps per day on a constant local-vol
  surface. Use `GridConfig(steps_per_day=8.0)` where that matters.
- The DCN takes the shared presets (200 / 400 / 800 points, 4 / 4 / 8 steps per day) in
  place of its own table: at most 0.38 / 0.35 / 0.10 bp of notional against an exact
  recursion on 24 cells, where 0.9.0's engine was off by up to 5.2 / 7.2 / 7.7 bp and did
  not converge in the point count. `DCNPDEResult.num_time_steps` is the delivered step
  count.
- An explicit `bounds` belongs well beyond a barrier: a far-field row is a constant, and
  next to a barrier a constant is wrong (by −0.09 to −0.13 on the autocallables' row and
  0.1 to 3.3 on the single barrier's).

The sections from "Daily monitoring" on give the measurements behind these numbers.

**What will this solve do?** `explain(product, pricing_env)` on `PDEEngine` and every
1D solver returns the resolved plan from the same preparation `price` runs,
without marching: route, every setting with its source and applicability, space, time,
events, scheme, outputs, identities, and per-operation terminal outcomes. An excerpt of
`str(SnowballPDESolver(PDEParams()).explain(snowball, env))` for a one-year monthly
snowball with continuous knock-in in a flat environment:

```
[route]
  solver       SnowballPDESolver
  adapter      SnowballAdapter
  samples      scalar
  solve_state  (('ki_barrier', 85.0), ('ki_continuous', True), ('knocked_in', False), ('reverse', False))
[time]
  basis            steps_per_day
  value            4.0
  day_count        252
  requested_steps  1008
  actual_steps     1008
  mandatory_nodes  11
[scheme]
  stepper                CrankNicolson
  resolved               {'theta': 0.5, 'event_theta': 1.0, 'terminal_damping_steps': 1, 'event_damping_steps': 2, 'damping': 'full_step'}
  terminal_damped_steps  1
  event_damped_steps     22
  theta_counts           {0.5: 985, 1.0: 23}
  zero_diffusion_steps   0
[outputs]
  groups   ({'name': 'value', 'surfaces': ('alive', 'ki'), 'columns': 2, 'backend': 'banded', 'retention': 'full'},)
  readout  final column
```

Names removed in 0.8.0:

| Removed | Replacement |
|---|---|
| `GridConfig(day_count=...)` (raises `ValidationError`) | `PricingEnvironment(bus_days_in_year=...)`: the grid day is the environment's business days |
| `TimeLayout.fill_scaled`, `.cap_exceeded`; the same keys in `explain` and on `LifeSurfaceSolution` | none: a grid over `max_steps` raises |
| `groups.VALUE_NO_ZERO_DIFFUSION_OVERRIDE` | `groups.VALUE` (Phoenix now takes θ = 1 on zero-diffusion steps) |

The names removed in 0.6.0, 0.7.0 and 0.10.0 (among them `GridLayerMixin`, the local-vol
and DCN preset tables and `resolve_config(profiles=)`) are listed in `CHANGELOG.md`. How the solvers share
one core, and how to write a custom component, is in `docs/pde-core.md`.

## PDE event statistics

The 1D Snowball, Phoenix and KO-reset solvers (and their local-vol variants) march the
statistics in the price's own groups, so the cashflows add up to the price:

```python
from quantark.asset.equity.engine.pde import SnowballPDESolver, HestonSnowballPDESolver

stats = SnowballPDESolver(PDEParams()).calculate_event_stats(snowball, env)
# pv = Σ knock-out cash + Σ coupon cash + the marched maturity leg, to round-off
assert abs(stats.reconciliation_error) <= 1e-10
stats.provenance          # StatisticsProvenance(statistics_model='flat_vol_1d', price_model='flat_vol_1d')

# 2D Heston / SLV solvers have no native statistics: they raise StatisticsRefused unless asked
# for the flat-vol 1D surrogate, whose provenance names both models
heston = HestonSnowballPDESolver(heston_params, params=PDEParams(), statistics="flat_vol_surrogate")
```

Field semantics (the knock-in fields, the Phoenix memory and EXPIRY coupon cash, the
KO-reset maturity buckets, the valuation-date rules) are in
`quantark/asset/equity/engine/docs/autocallable_event_stats_api.md`.

## RQMC Target Std Scaling (MC Benchmarking)

Randomized QMC uses a target standard error for adaptive batching. For large
notionals, prefer relative scaling to avoid overly strict absolute tolerances:

```python
from quantark.asset.equity.param import MCParams

mc_params = MCParams(
    num_paths=100000,
    rqmc_target_std=1e-4,  # 1 bp relative
    rqmc_target_std_mode="relative_notional",
    rqmc_paths_mode="total",
)
```

## Where the PDE defaults come from

The next three sections give the measurements behind three PDE choices that 0.10.0 changed, when the local-vol vanilla and
barrier solvers and the DCN moved onto the shared core (spec
`docs/superpowers/specs/2026-10-04-pde-1d-remaining-routes-design.md`, sections 4.2, 4.3, 4.4, 4.6 and 9).

Units: the vanilla and barrier in price units at spot 100; the DCN in basis points of
notional; the autocallables per 100 of notional, so a difference is a number of hedge
contracts.

## Daily monitoring wants 8 steps per day

Every 1D route takes the shared time density: 4 steps per business day at `fast` and
`standard`, 8 at `high`. Under daily monitoring the error left at `standard` is time
error: it closes with the steps, not with the points. On a daily
monitored barrier under a constant local vol of 0.22, against an exact discrete-barrier
recursion:

| Steps per day | Error |
|---|---|
| 4 (`standard`) | +9.3e-4 |
| 8 | +2.1e-4 |
| 16 | +1.1e-5 |

At `standard` the largest error on the measured daily cells is 1.2e-3 / 1.1e-3 / 2.1e-3
on a constant surface / the byte book's smile / a steep synthetic skew (0.9.0's local-vol
kernel: 1.1e-2 / 8.3e-3 / 9.4e-2). Monthly monitoring at `standard` is within
2.5e-4 / 2.5e-4 / 6.2e-4 and weekly within 1.6e-4 (constant surface), so the advice is
for daily schedules. Where 1e-3 matters there, ask for 8 steps per day:

```python
from quantark.asset.equity.engine.pde import GridConfig
from quantark.asset.equity.param import PDEParams

daily = PDEParams(grid=GridConfig(steps_per_day=8.0))
```

It roughly doubles the step count. The DCN's knock-in is observed daily too; at 400
points, on one contract at the money, its error is 1.71 / 0.34 / 0.10 / 0.036 / 0.020 bp
at 1 / 2 / 4 / 8 / 16 steps per day, so it takes the shared presets unchanged.

## `GridConfig(time_steps=200)`: the old local-vol step budget

0.9.0's local-vol vanilla and barrier kernel marched a total step budget (200 at `fast`
and `standard`, 400 at `high`) on a uniform grid of its own. Its error was spatial
(2.2e-3 / 5.5e-4 / 1.4e-4 at 400 / 800 / 1,600 uniform nodes, unchanged from 200 to 4,032
steps). Since 0.10.0 those routes take the core's density and concentrated points, so
their accuracy does not depend on the maturity. `GridConfig(time_steps=200)` restores the
`standard` budget on the core, at a cost of:

| Product | Cost of the 200-step budget |
|---|---|
| Vanilla | at most 1.4e-5 |
| Continuously monitored barrier | at most 3.4e-5 |
| Monthly barrier | up to 5.4e-4 |
| Weekly barrier | up to 4.3e-3 |
| Daily barrier | up to 2.6e-2 |

A total budget spreads its steps over the horizon whatever the schedule, so it suits a
vanilla or a continuously monitored barrier and not a discretely monitored one.

```python
budget = PDEParams(grid=GridConfig(time_steps=200))   # time_steps replaces steps_per_day
```

## An explicit bound belongs well beyond a barrier

By default the domain comes from the shared rule (`num_std`, 4.0, with `bounds` unset).
The far-field rows are Dirichlet values, and two of them are the contract's certain
outcome beyond a barrier: the certain knock-out at the next observation beyond a
discretely monitored single barrier, and, under discretely observed knock-in, the
knocked-in row on an autocallable's knock-in side while a knock-in observation remains.
Far beyond a barrier that outcome is certain and the row does not reach the spot (on the
default domain the knock-in-side row moves monthly and daily knock-in prices at
round-off). Next to a barrier it is not certain: the right row there is a knock-in or
knock-out probability, which no route builds, and a constant row is wrong.

| Case | Error before 0.10.0 | Error in 0.10.0 |
|---|---|---|
| Snowball at `standard`, `bounds=(60, None)` | +1.255 | −1.2e-3 |
| Snowball at `standard`, `bounds=(70, None)` (15 below the knock-in barrier) | +4.295 | −0.129 |
| Monthly up-and-out call, `bounds=(None, 140)` | +1.70 / +9.18 | −8.8e-3 / −1.6e-2 |

With the edge close to the barrier the autocallables' knock-in-side row is still off by
−0.09 to −0.13, and the single barrier's row, with the edge two or three points beyond the
barrier or with one distant observation, by 0.1 to 3.3. The knocked-in upper row of an
autocallable, which 0.10.0 did not change, is off by −0.73 to −1.74 under a narrow upper
bound. The double-barrier and touch rows under discrete monitoring were not measured.

So leave `bounds` unset, or put the edge well beyond every barrier; to widen the domain
raise `num_std`.
