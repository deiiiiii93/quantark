# Continuous-KI follow-ups: one run for three owner-decided fixes

Date: 2026-12-09. Base: main 12cc0f64. The owner decided each item on measurements (2026-12-09); this run fixes them
together and lands once.

## Item 1 — the pde_bitwise book fixture and manifest (decision A)

Facts. `test/golden/pde_bitwise/capture_book.py::env_244` builds a BUSINESS_DAYS environment with a native
`FlatRateCurve`. Since 9c577c5b (0.15.0, cash-curve quoting basis) that raises `ValidationError`, so the 7 `*bus244*`
rows have priced nothing since 2026-11-25. Three 2D statistics rows (`heston_snowball|stats`, `slv_snowball|stats`,
`heston_phoenix|stats`) are declared `StatisticsRefused` but price since 0.11.0. Together: 20 manifest violations
(10 rows x 2 sides).

Fix. `env_244` declares `rate_curve_quoting=CurveQuotingBasis.TRADING_YEAR` (the pre-0.15 "read as is" meaning);
the manifest is regenerated (`--write-manifest`).

AC1.1 The 7 repaired rows are bit for bit the rows captured at the last commit before 9c577c5b (detached worktree).
AC1.2 `compare.py --manifest` on the new book: 0 violations; every other row bitwise the previous book.

## Item 2 — the certification's PDE delta and gamma (decision A)

Facts. The PDE certification candidates report the solver's local (grid) delta and gamma; the MC reference and the
QUAD candidates report a 1 % relative central difference. Measured: the "delta readout gap" (Snowball near_expiry
-0.0038, Phoenix low_vol -0.0015) is that definition difference; like for like the engines agree to 3e-5 / 2e-6.

Fix. The PDE candidates take delta and gamma from the risk-measures module:
`GreeksCalculator(greeks_mode=GreeksCalculationMode.BUMP)` with `BumpConfig.spot_bump` equal to the study's
`sampling.bump` (relative, S(1 +- b): the reference's stencil). PV unchanged.

AC2.1 Every certification whose PDE arm reported the grid delta reports the bump delta; its identity moves.
AC2.2 The affected certificates are re-banked, every one PASS; the near_expiry / low_vol delta gaps fall to the
like-for-like level.

## Item 3 — the boundary layer at a continuous KI barrier (decision A, gated)

Facts. At low vol with strong carry toward the barrier, `V0 - V1` has a layer of width `delta = sigma^2 / (2|mu|)`
at the barrier, unresolved by the profile mesh: e.g. 2Y down sigma 2 % q 30 %: -0.383 per 100 at standard vs QUAD V2.
A global Peclet floor fails (hits max_points or does not fire).

Fix. The space builder refines the mesh near the KI barrier only, to a few cells per `delta`, when the local cell is
wider. Where the layer is resolved the mesh is unchanged (bitwise).

Gate (runtime-patched demo first, on the measured matrix): standard accuracy within 1e-3 per 100 of QUAD V2 on the
layer cells; every ordinary cell bitwise; the point increase reported. Gate fails: item 3 stops and returns to the
owner (options B exponential fitting / C refuse). No silent fallback.

Outcome (2026-12-09): the gate failed at diagnosis, before any change; item 3 is returned to the owner.
- Refining only near the barrier (0..5 delta at h = delta/2) moves 2Y down sigma 2 % q 30 % from -0.383 to -0.375.
  A far window (0.2..1.0 from the barrier, h = 1e-3) moves it to -0.171.
- Time steps 4 / 16 / 64 per day: -0.383 / -0.383 / -0.382. 1600 points: -0.028.
- The error is domain-wide, spatial and second order, not a barrier layer. The drift points INTO the barrier
  (inflow: no layer). Transport dominates: |mu| T ~ 0.56 against sigma sqrt(T) ~ 0.03.
- Option B (exponential fitting) was measured too, and does not help: docs/research/ki-boundary-layer-fitting/.

## Item 4 — closed

gttrf/gttrs factor reuse in the PYTHON march: measured 1.02-1.11x flat vol, 0.94x local vol; closed by the owner.

## Also landed

The option-B research report (exponential fitting at the KI interface), docs/research/ki-boundary-layer-fitting/.

## Constraints

Public repo (no company names); never push; ff local main; stage by pathspec; `git add -f` for new docs files;
PYTHON byte book: every row outside the declared moves bitwise.
