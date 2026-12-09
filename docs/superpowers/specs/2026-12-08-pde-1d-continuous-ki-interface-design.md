# PDE 1D continuous knock-in as an implicit interface

Status: approved 2026-12-08 (owner: "promote it for the 1D routes"). Supersedes the FIRST_PASSAGE correction on
the 1D routes; the 2D ADI routes keep it (follow-up).

## 1. Problem

The 1D PDE routes monitor a continuous knock-in (KI) barrier in two pieces, both after each Crank-Nicolson solve:

1. a nodal copy `alive <- ki` on the breached nodes (an event stage), and
2. the FIRST_PASSAGE correction (`_ContinuousKIFirstPassage`), a closed-form touch-and-return transfer whose slope
   `lambda = d[k*] / a[k*]` is read at the single live node nearest `sigma sqrt(dt)` from the barrier.

The correction assumes the barrier sits on a node ("Barrier-aligned grids (every 1-D layout)") and that
`d = V1 - V0` is linear over `sigma sqrt(dt)`. Since the grid redesign the space builder deliberately does not snap
barriers (`grid/space.py`), and at low volatility with drift toward the barrier `d` has a boundary layer of width
`sigma^2 / (2 |mu|)` comparable to `h` and `sigma sqrt(dt)`. Measured (2Y snowball, KI 60, q 30 %, r 2 %):

- the price error is entirely P(KI) (knock-out mass 1e-10); it jumps with the point count, not the step count
  (sigma 5 %: +0.10, +0.18, +0.036, +0.087, +0.022 per 100 at 400..1200 points);
- the FIRST_PASSAGE share of knock-in mass swings from 0.5 % to 30 % with N; switched off, the error is smooth in N
  and O(sqrt(dt));
- at ordinary parameters (1Y monthly, sigma 20-30 %) the default price is off by 1e-3..7e-3 per 100, erratic.

## 2. Decision

The alive surface is solved on the live side with a Dirichlet interface at the barrier, inside every implicit step:

- **breached interior nodes** (the existing mask: `s <= B`, reverse `s >= B`): identity rows, `V0 = V1` at the new
  level (V1 solved in the same step);
- **the first live node** `g` (log distance `a = |x_g - b|` to the barrier): the Shortley-Weller row, the
  non-uniform three-point stencil whose barrier-side neighbour is the barrier itself at distance `a`, carrying
  `V1(b)` at both levels (CN split `(1 - theta) V1_old(b) + theta V1_new(b)`);
- `V1(b)`: linear in log spot between V1's nodes bracketing `b` (second order, V1 is smooth across `b`);
- every other row unchanged.

Prototype (runtime-patched, price only; demo in the session scratchpad): sigma 5 % q 30 % error falls monotonically
+0.031 -> +0.0024 (400 -> 2000 points), independent of steps per day; ordinary-vol defaults 10-20x more accurate
(<= 3.2e-4 per 100); sigma 2 % q 30 % converges monotonically but slowly (-0.38 -> -0.018: the boundary layer
`7e-4` is unresolved by `h ~ 3e-3`; a resolution floor is a separate decision, §8).

## 3. Rulings

- **R1 Scope.** 1D routes with continuous KI: Snowball, Phoenix, KO-reset and their local-vol twins. DCN has no
  continuous KI (daily discrete). The 2D ADI routes keep FIRST_PASSAGE; the 1D statistics march they reuse
  (`flat_vol_surrogate`) takes the interface. Owner, 2026-12-08: "acceptable but within good reason". The reasons:
  (a) the surrogate is by definition the flat-vol 1D statistics model, and its provenance already says so
  (`statistics_model='flat_vol_1d'` next to the 2D `price_model`), so it never claimed the 2D march's barrier
  treatment; (b) its knock-in probability moves toward the exact flat-vol answer (the erratic FIRST_PASSAGE error
  is in P(KI) itself, spec §1), so keeping the old treatment would keep a known error in a reported number;
  (c) keeping it would keep FIRST_PASSAGE alive on the 1D march solely for this path, a second 1D continuous-KI
  treatment with its own adjoint channel. The 2D prices do not move. The changelog states that the surrogate's
  statistics move and why.
- **R2 Where.** In the step, not in an event stage: `ColumnGroup.interface` names the (alive, ki) surface pairs; the
  banded advance solves the non-alive columns with the step's own factorization, then the alive columns with the
  interface factorization (cached per step set, dt, theta and interface). Products without continuous KI build no
  interface: bitwise unchanged.
- **R3 Nodal copy kept.** The post-solve nodal copy stays (idempotent after the interface solve, and it re-asserts
  `V0 = V1` on breached nodes after node events, keeping today's event order: KO wins a same-instant tie). The
  FIRST_PASSAGE correction is removed from the 1D path.
- **R4 Interface row theta.** The step's own theta (CN). Measured: at `a` = 1e-6 and 1e-9 CN and a fully implicit
  row agree to 1e-8 (no oscillation); on profile meshes the implicit row is 2-3x less accurate.
- **R5 Operator.** The row's `(mu, D, r)` are backed out of the node's own stencil (`r = -(l + c + u)`,
  `mu = u h_p - l h_m`, `2D = l h_m (h_m + h_p) + mu h_p`; exact for the scalar and nodal central stencils). On a
  zero-diffusion set (upwind rows, theta 1) `D = 0` and the row is first-order upwind with the barrier as its upwind
  neighbour when the drift points at it. A custom `params.operator` under continuous KI is refused
  (`PricingError`: its stencil form is unknown). Owner, 2026-12-08: "raise continuous ki doesn't support custom
  operator". It priced before this change, so the changelog lists it under Changed (breaking); no in-repo caller
  combines the two (searched quantark, example, docs); the PDEParams docstring states the exception.
- **R6 Group order.** Every continuous-KI route advances each alive surface in the same group as its ki partner
  (Phoenix: one multi-column group for v0/v1 pairs and w0/w1 under continuous KI; the per-surface Phoenix layout
  stays for discrete KI). Continuous KI on a grid with fewer than 3 interior nodes is refused (`ValidationError`).
- **R7 KO-reset gating.** The interface is active for a step that produces column `j` only where today's coupling is
  (`j <= _v0_seed_idx`); elsewhere the alive columns take the standard rows.
- **R8 Statistics.** The statistics group takes the same interface on its (stats_v0, stats_v1) column pairs, so
  `pv == price()` stays bitwise (same per-column arithmetic). The forward adjoint pass transposes the interface step:
  the duals moved from alive to ki through the identity rows and the Shortley-Weller weights are the step's first
  knock-in mass, a new `ForwardResult.ki_step` channel counted over `(t[j], t[j+1]]`; `ki_fp` stays for 2D.
- **R9 Identity.** The interface's alive systems are cached on the interface itself (one per march, keyed by step
  set, exact dt and theta, and the identity of the step's own banded matrix), never in the shared
  `FactorizationCache`: session packs and warm-ups carry only the plain factorizations, so two solves with different
  barriers can never share an interface system, and the cache key is unchanged for every product.
- **R10 Certification.** A numerics change in code: full certification (`run`) of the four live studies with PDE
  continuous-KI cells (snowball, phoenix, ko-reset flat BSM; snowball local-vol 1D); pde_bitwise manifests,
  execution goldens and the statistics references re-captured, each move signed in the changelog.

## 4. Contracts

- `pv == price()` bitwise on every 1D route (D23 analogue).
- Reconstruction: the forward pass's `reconstruct` identity holds to round-off with the interface.
- Discrete-KI and no-KI products: bitwise unchanged (prices, greeks, statistics, factorization keys).
- The 2D ADI routes: bitwise unchanged in price; their `flat_vol_surrogate` statistics move with the 1D march.

## 5. Acceptance

- AC1 sigma 5 % q 30 % 2Y snowball: PDE error vs refined QUAD V2 decreases monotonically over 400..2000 points and
  changes by less than 10 % between 4 and 16 steps per day.
- AC2 ordinary parameters (1Y monthly KI 75, sigma 20 % / 30 %): default-profile error <= 5e-4 per 100.
- AC3 P(KI) from the statistics agrees with QUAD V2 within the price's own refinement error; reconciliation and
  reconstruction to round-off; `pv == price()` bitwise.
- AC4 Phoenix (memory, W pairs) and KO-reset (gated) meet AC1/AC3 analogues.
- AC5 Discrete-KI book (pde_bitwise rows without continuous KI) byte-identical.
- AC6 Full suite green; four certifications banked.

## 6. Risks

- Same-instant event order (R3) relies on the nodal copy re-asserting the breached region after node events.
- Phoenix coupon/KI/KO order at observation nodes: covered by the kept nodal copy.
- Session packs and warmed factorizations must carry the interface key (R9) or a pack built for one barrier would
  be reused for another.

## 7. Out of scope

2D ADI continuous KI (keeps FIRST_PASSAGE); QUAD engines; discrete KI.

## 8. Follow-ups

A boundary-layer resolution floor (cells <= `sigma^2 / |mu|` near the barrier) for the extreme convection-dominated
cells, decided on measurements over the interface (the earlier profile-wide Peclet floor was not promoted).
