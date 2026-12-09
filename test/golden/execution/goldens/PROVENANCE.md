# Execution goldens — provenance notes

Frozen with `test/golden/execution/freeze_goldens.py` (`main()` for `phase0_goldens.json`,
`phase4` for `pde_phase4_goldens.json`, `phase6_dask` for
`legacy_dask_phase6_goldens.json`). They are same-machine references (arm64);
other architectures compare through `test/golden_compare.py`. A diff after a
regeneration is a behaviour change to investigate, never a tolerance to widen.

## 2026-10-02 — 0.8.0, the PDE 1D numerical policy (spec 3A)

Spec: `docs/superpowers/specs/2026-10-01-pde-1d-numerical-policy-design.md`.
Regenerated: `pde_phase4_goldens.json` and `phase0_goldens.json`, whose
consumers the spec's flips moved. `legacy_dask_phase6_goldens.json` is
unchanged (its consumers stayed green).

`pde_phase4_goldens.json` (the fixtures pin `event_projection="nodal"`):

| case | before | after | flip |
|---|---|---|---|
| SnowballPDESolver (continuous KI) | 968627.8529297959 | 968776.3703453565 | (d): NODAL masks interior events |
| SnowballPDESolver::refined | 968582.3401649891 | 968599.1436502667 | (d) |
| LocalVolSnowballPDESolver | 977333.5648267246 | 977324.1585073968 | (d) |
| KOResetSnowballPDESolver (discrete KI) | 97.65382706245767 | 97.65346789109894 | (f): half-step damping |
| EuropeanPDESolver | 9.227268060979446 | 9.227268610555406 | (f) |
| EuropeanPDESolver::refined | 9.2271356655672 | 9.227135803060882 | (f) |
| HestonSnowballPDESolver | 973280.2206936385 | 973280.220693638 | none: a stale freeze; 0.7.0 itself gives …638 (bit-identical, checked) |
| PhoenixPDESolver (continuous KI) | unchanged | | |

`phase0_goldens.json`: `equity_pde_european` 10.450850690464524 → 10.450851205998426,
flip (f). No other case moved.

The continuous-KI Snowball and local-vol Snowball moved at (d) only, and are
bit-identical between the (d) and (f) trees: half-step damping does not reach a
product with continuous knock-in (spec 3A decision 12).

## 2026-10-04: PDE 1D event statistics (0.9.0)

Spec: `docs/superpowers/specs/2026-10-03-pde-1d-event-statistics-design.md` §8.
Regenerated: `pde_phase4_goldens.json` only (`freeze_goldens.py phase4`). `phase0_goldens.json` and
`legacy_dask_phase6_goldens.json` are unchanged. No price, Greek or spot curve moved: only the
`price_with_events` event distributions, whose statistics now march as a value-policy column group
(stage 2 (a)-(c)); the Heston case is built with `statistics="flat_vol_surrogate"` (stage 2 (e)).

| case | field | before | after | stage |
|---|---|---|---|---|
| SnowballPDESolver | MATURITY_WITH_KI | 0.13047357797372322 | 0.1304735716186375 | (a) |
| SnowballPDESolver::refined | MATURITY_WITH_KI | 0.1304538691819851 | 0.1304538581729048 | (a) |
| LocalVolSnowballPDESolver | MATURITY_WITH_KI | 0.1405793684576984 | 0.1405793623884317 | (a) |
| HestonSnowballPDESolver (flat-vol surrogate) | MATURITY_WITH_KI | 0.14058071854906753 | 0.14058071248447548 | (a) |
| PhoenixPDESolver | MATURITY_WITH_KI | 0.13045698067871522 | 0.13045697411556476 | (b) |
| KOResetSnowballPDESolver | KO event times | the pre schedule (12) | both schedules merged (pre first at a tie) | (c) |
| KOResetSnowballPDESolver | MATURITY_NO_KO | 0.14853804206324972 | 0.08031493486734011 (the pre-maturity bucket) | (c) |
| KOResetSnowballPDESolver | MATURITY_WITH_KI | 0.1012128770787285 | 0.1010881124915345 (the post-maturity bucket) | (c) |

The Snowball/Phoenix MATURITY splits move by <= 1.1e-8 and the knock-out probabilities by round-off
(<= 2e-16): the knocked-in share now comes from the marched `ki_survive`. The KO-reset distribution
carries both schedules and two maturity outcomes with their own determination times (it was the
pre schedule with the post knock-outs folded into the maturity mass).

## 2026-10-06: PDE 1D remaining routes (0.10.0)

Spec: `docs/superpowers/specs/2026-10-04-pde-1d-remaining-routes-design.md` §8. No execution golden was regenerated:
`test/execution/` passed against the frozen files after stage 2 (full suite at e107b94e) and after stage 3's
knock-in-side row (b0afa9d4), compared through `test/golden_compare.py` as always.

## 2026-11-15: 2D Heston/SLV discounting correction (79938a1c)

Commit 79938a1c ("Unify autocallable KI statistics across engines") integrates deterministic
discounting exponentially outside the spatial ADI generator
(`docs/research/vol-model-ki-consistency/README.md`). Regenerated: `pde_phase4_goldens.json` only
(`freeze_goldens.py phase4`); bisected: 79938a1c^ passes the old file, 79938a1c fails it (through `golden_compare`).

| case | field | before | after |
|---|---|---|---|
| HestonSnowballPDESolver (flat-vol surrogate) | price, price_with_events.npv | 973280.220693638 | 973285.617726092 |

Only the price moved (5.5e-6 relative on the fixture's legacy pins: n_x=48, n_v=18, n_t=16, neumann
v0 boundary, v_grid_power=0). Every event probability and the other seven cases are bitwise unchanged,
which is the signature of a discounting change rather than a change to the marched survival.

## 2026-11-11: unified event statistics T6 (per-stream EventDistribution axes)

Spec (unified event statistics) D16 (`from_statistics` absorbs the statistics'
`probability_residual` into MATURITY_NO_KO and carries it as `EventDistribution.probability_residual`).
Not a regeneration: one leaf of `pde_phase4_goldens.json` edited by hand, after a field-level diff (spec D22)
of every phase-4 event case showed it is the only leaf outside `golden_compare` tolerance (prices and npv
unchanged; HestonSnowballPDESolver's price leaf is the recorded pre-existing failure and was not touched).

| case | field | before | after | cause |
|---|---|---|---|---|
| KOResetSnowballPDESolver | MATURITY_NO_KO | 0.08031493486734011 (the marched pre-maturity bucket) | 0.08031486707983916 | the bucket plus the march's residual -6.77875009458262e-08, exactly (D16) |

The payload's `event_times` key is now the KO stream's axis (`stream_times[KO]`), identical to the old single
axis for every case here.

## 2026-11-12: unified event statistics T13 (PDE 1D forward adjoint pass)

Spec (unified event statistics) AC13/AC14 (the PDE 1D statistics now carry the per-date
knock-in table, so `price_with_events(emit_distribution=True)` carries the KI stream).
Not a regeneration: one leaf **added** per phase-4 event case of `pde_phase4_goldens.json`
(`price_with_events.event_distribution.probabilities.KI`, copied from the live payload), after a field-level diff
(spec D22) of every phase-4 case showed it is the only leaf outside `golden_compare` tolerance. No existing line of
the file changed (diff: additions only). Prices, npv, KO probabilities and maturity splits are untouched (the
MATURITY_NO_KO leaves of Snowball / Phoenix / Snowball::refined differ from live by 1 ULP, inside tolerance, and were
not edited). HestonSnowballPDESolver's price leaf is the recorded pre-existing failure and was not touched.

| case | KI rows | Σ P(first KI before any KO) |
|---|---|---|
| SnowballPDESolver | 252 (one per trading day, continuous KI) | 0.1314772800541091 |
| SnowballPDESolver::refined | 252 | 0.1314335951247501 |
| PhoenixPDESolver | 252 | 0.13146192770889353 |
| KOResetSnowballPDESolver | 252 | 0.16935814292128348 |
| LocalVolSnowballPDESolver | 252 | 0.1415394353904827 |
| HestonSnowballPDESolver | 252 | 0.1415408110683148 |

## 2026-11-14: unified event statistics T23 (spec D29 termination survival)

Spec (unified event statistics) D29. `EventDistribution` survival holds a maturity-type
termination alive at its own determination and drops it right after; tied survival nodes are one node holding the
value after their last row. Not a regeneration: after a field-level diff (spec D22) of every phase-4 case, one leaf
of `pde_phase4_goldens.json` replaced by the live payload (prices, npv, every probability unchanged;
HestonSnowballPDESolver's price leaf is the recorded pre-existing failure and was not touched).

| case | field | before | after | cause |
|---|---|---|---|---|
| KOResetSnowballPDESolver | `price_with_events.event_distribution.survival_probability` | 37 nodes (the pre/post tie at each first-schedule date twice); 0.15027517 / 0.14556133 at t = 1.0 (F5 drop at the first schedule's maturity) | 25 nodes (one per time, the post-tie value, unchanged); 0.22587627 at t = 1.0 (the post-tie 0.14556133 plus the matured mass 0.08031487, alive at its determination) | D29 |

## 2026-12-09: PDE 1D continuous knock-in as an implicit interface

Spec: `docs/superpowers/specs/2026-12-08-pde-1d-continuous-ki-interface-design.md`.
Regenerated: `pde_phase4_goldens.json` only (`freeze_goldens.py phase4`). `phase0_goldens.json` and
`legacy_dask_phase6_goldens.json` are unchanged.

The 1D routes solve a continuous knock-in as an interface of the implicit step and no longer apply the
FIRST_PASSAGE correction. The continuously monitored cases moved by the correction's former error.

| case | before | after |
|---|---|---|
| SnowballPDESolver (continuous KI) | 968776.3703453565 | 968812.3696996855 (+36.0) |
| SnowballPDESolver::refined | 968599.1436502667 | 968598.7996680809 (−0.34) |
| LocalVolSnowballPDESolver | 977324.1585073968 | 977339.4251949142 (+15.3) |
| PhoenixPDESolver (continuous KI) | 97.77205029250588 | 97.77548989470478 (+3.4e-3) |
| HestonSnowballPDESolver | price unchanged | |
| KOResetSnowballPDESolver (discrete KI), EuropeanPDESolver (both) | unchanged | |

- Event distributions move with the prices: MATURITY_NO_KO moves by +2.6e-4 (Snowball) and +2.5e-4 (Phoenix).
- The refined Snowball moves by only +2.7e-5, because the correction's error shrinks with refinement.
- The Heston case's price is untouched (the 2D ADI march keeps FIRST_PASSAGE). Its event distribution comes from the
  flat-vol 1D surrogate march, so it moves with it (MATURITY_NO_KO +1.7e-4, per the spec's owner ruling R1).
