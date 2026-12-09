# Plan: PDE 1D continuous knock-in as an implicit interface

Spec: `docs/superpowers/specs/2026-12-08-pde-1d-continuous-ki-interface-design.md`.
Worktree: `.claude/worktrees/pde-ki-interface` (base `db846432`). Never push; land by ff of local main.
Tests: `env PYTHONPATH=$PWD:$PWD/test /Users/fuxinyao/quant-ark/.venv/bin/python -m pytest ...`

## Tasks

- [x] T1 Core interface: `KnockInInterface` (geometry from the layout, Shortley-Weller row from the step set, V1(b)
      weights), `ColumnGroup.interface`, `GroupState.j`, `StepSet.zero_diffusion`, the banded advance (split solve)
      and the factorization identity (R2, R4, R5, R9). Unit tests: the row equals the analytic Shortley-Weller
      stencil; identity rows; a barrier on a node reduces to the plain row; zero-diffusion upwind row.
- [x] T2 Snowball value march: the adapter builds the interface for continuous KI, FIRST_PASSAGE off on the 1D path,
      nodal copy kept (R3); refusals (custom operator, < 3 interior nodes). Tests AC1, AC2, discrete-KI bitwise.
- [x] T3 Statistics + adjoint: the stats group interface, `banded_step_transpose` of the interface step,
      `ForwardResult.ki_step`, `knock_in_from_forward_pass`. Tests AC3, reconstruction, `pv == price()`.
- [x] T4 Phoenix (multi-column group under continuous KI, v0/v1 and w0/w1 pairs) and KO-reset (gating R7), value and
      statistics. Tests AC4.
- [x] T5 Local-vol 1D routes (nodal stencil) and the 2D flat-vol-surrogate statistics. Tests.
- [ ] T6 Re-baseline: failing pins in the suite triaged one by one (moved by the fix, signed) vs regressions;
      pde_bitwise manifests, execution goldens, statistics references re-captured; changelog.
- [ ] T7 Certification: full `run` of the four studies, banked; anchors test green.
- [ ] T8 Full suite, final review, land.

## Run state

- phase: spec + plan written
- T1: done db846432..28a11b3e (test/pde_core 242 passed)
- Ruling: surrogate statistics move with the 1D march -- owner "acceptable but within good reason"; reasons in spec R1
- Ruling: the interface's systems cached on the interface, not the FactorizationCache (R9) -- no pack can share one
  across barriers -- cost if wrong: a rebuild per march (O(n))
- Ruling: interface mass in two channels (t[j] and t[j+1] discount) -- exact units -- cost if wrong: none
- T2+T3: Snowball value + statistics + adjoint; P(KI) vs V2 (400/800/1600) sigma 5 % q 30 %: base -1.6e-3,
  -5.7e-4, -6.0e-4; interface -4.6e-4, -2.1e-4, -5.5e-5
- T4: done fc20c15b..359ac712 (Phoenix memory/EXPIRY pairs one group; KO-reset gate = lambda over _v0_seed_idx);
  test/pde_statistics 1693 passed
- Ruling (owner): custom operator under continuous KI raises PricingError -- breaking, changelog Changed
- T5 + T6 part 1: done 359ac712..e365bc93: dead 1D FP builder removed (2D untouched); group/identity tests on discrete
  KI; same-instant pins and memory-fan continuous rows re-pinned (+1.7e-3..+5.1e-3); engine_pde/pde_core/pde_routes/
  pde_3a + vol-model/ADI/surrogate files green
- next: rest of T6 (changelog, pde_bitwise manifests, execution goldens, statistics references, full-suite triage)
- T6 part 2: changelog 1e9142b7; phase-4 goldens regenerated (Snowball +36.0, refined -0.34, LV +15.3, Phoenix
  +3.4e-3; KO-reset discrete and European bitwise); byte book db846432 vs head: 135 movers, 0 unexpected, every
  discrete row bitwise (AC5); lu_fallback rows declare the node-floor ValidationError
- open: pde_bitwise/manifest.json carries 20 stale entries identical on base and head (bus244 quoting since 0.15.0,
  StatisticsRefused on the 2D stats rows) -- pre-existing, not touched
- Ruling: T7 amends each study with --rerun-candidate <pde candidate> instead of a fresh run -- the MC benchmark's
  code and identity are untouched, so carrying it is exact (the 2026-11-27 QUAD precedent) -- cost if wrong: one
  full certification run per study
- T7: banked 2026-12-09 for snowball/phoenix/ko-reset flat BSM and snowball-localvol-1d (ADMITTED, all PASS, max
  bound use 0.095), parents retired; test_banked_certificates 237 passed. KO-reset near_ki bound use ROSE (gamma
  0.068 -> 0.095): measured, not a regression -- the benchmark's 1% CD crosses KI (80.5 vs 80) while the PDE reports
  the local slope; vs QUAD live-side h=0.1/0.2 slope (+1.04264, +0.003115) head is 4e-4/4e-6 off, base was
  +1.6e-2/-5.6e-2
- open: Snowball near_expiry delta and Phoenix low_vol delta sit ~1.5e-3 further from QUAD than before (PDE-QUAD
  -0.0022 -> -0.0038, -0.0011 -> -0.0015): a pre-existing delta readout gap the old correction partly offset
- T6 part 3 (full-suite triage, 325 failed at 4f3f0b4..): cashleg gate cause (v) -- 317 records, census = failing set,
  net move <= 1e-3 x scale (measured 4.1e-4); the 22 KO-reset records with earlier causes compose (k)/(d)/(m) netted
  on this march. allowances.json: flat_snowball_cki/pde_1d spliced alone (allowance 9-113x smaller on KI fields).
  Re-pins: KO-reset knocked-in end, pruning, intraday pair, certified cell; continuous_ki_scope control = 2D.
  test_supersession failure was the run racing the banking (237/237 after)
- Ruling: cause (v) by class + measured bound, composed over earlier causes, instead of a re-bank -- the guard's
  "never absorb a price move" stays intact -- cost if wrong: a looser pin than an old-path recompute (impossible: the
  march is deleted)
- Ruling: allowances re-bank spliced to one entry -- a full re-bank absorbed unrelated QUAD V1/V2 round-off (<=2e-14)
  -- cost if wrong: none (the other entries reproduce)
- T6: full suite at d8cbdae9 -- 33466 passed, 1887 skipped, 3 xfailed (full-suite d8cbdae9)
- T8 timing (one window, load ~5): continuous-KI families 1.21-1.60x base at the same PDEParams (snowball 1.44/1.60,
  phoenix 1.24/1.28, ko_reset 1.21, statistics 1.3-1.5x); every other family within noise. Per accuracy:
  head standard beats base high on snowball (1.6x faster, 90x smaller error vs QUAD V2) and phoenix (2.1x, 4.6x)
- Owner ruling: tune (bitwise-preserving), then land with the measured ratio documented
- tuning demo (runtime patch fastki.py): P1 columns cache, P2 plain step solves only KI columns, P3 solve hoisting;
  P123 = book bitwise (713/713 rows). Timing arms blocked: another session's 16-worker pytest (load ~92)
- T8 tuning: ca888483 -- plain solve on KI columns only, cached slice columns + row scalars, alive-system LRU at
  BANDED_CACHE_MAX_ENTRIES (unbounded cache held 1008 systems / 9.2 MiB per LV march; statistics_lv warm tracemalloc
  peak 41.3 base / 62.5 untuned / 48.4 capped). Bitwise: book 713/713, LV + statistics digests equal. Tests: pde_core,
  pde_routes, cashleg, event_statistics, pde_bitwise, scope, KO-reset end -- 6734 passed
- T8 timing (harness, two windows, warm vs base): snowball 1.32-1.39, phoenix 1.13, ko_reset 1.16-1.17, statistics
  1.21-1.37, lv_snowball 0.98-0.99; untouched families 0.92-1.04 (noise band)
- Ruling: land above the 1.05x gate with the ratio documented -- owner chose "tune, then land"; the residual is
  the second LAPACK solve the method needs -- cost if wrong: a follow-up perf run (gttrf/gttrs reuse)
- land prep: main moved db846432 -> ec64dd5c (the adopt-numba segment march, 12+ commits). 7 source files overlap
  (adapters base/snowball/phoenix/ko_reset, march.py, ko_reset_vol_pde_solvers.py, engine_params.py). Its autocall
  segment plans encode the removed mechanics as kernel ops (COPY_RANGE continuous-KI copy, FP_CORRECT v0 += G*lam)
- Ruling: after the rebase, a group with an active knock-in interface makes the segment plan Unsupported (the
  segment design's own outcome: the steps march in Python) -- NUMBA continuous-KI 1D prices are then the PYTHON
  march's bits; a native interface op is a follow-up -- cost if wrong: NUMBA gives no speedup on continuous-KI 1D
  notes until then
- final review (opus): FIX -- 1 Important: a custom stepper with its own solve silently lost the interface
  (+0.0349 per 100, reproduced). Fixed 80c34d04: banded_advance records the solved step, the march raises
  PricingError on a non-built-in step that bypassed it; delegating steppers bitwise. Reviewer verified the
  transpose numerically (~1e-16), the speedup on non-contiguous multi-pair groups, cache identity guards
- Ruling: refuse by proof-of-passage, not by stepper type (option A would refuse correct wrappers) or by row values
  (option B infers) -- cost if wrong: none for built-in users; custom-solve steppers must drop continuous KI
- rebase onto main ec64dd5c: conflicts CHANGELOG (both sections kept) and march.py imports; T1-T5 source applied
  clean. Integration dad699e6: request_unsupported refuses a knock-in interface group (unguarded, NUMBA priced
  continuous-KI notes with the nodal copy alone: 32 parity cells off the gate); dead continuous_ki_ops removed;
  main's segment tests adapted (INTERFACE_ROUTES march in Python bitwise; mechanics tests on daily-KI twins)
- rebased book bitwise vs pre-rebase (713/713); full suite at dad699e6: 33776 passed, 1887 skipped, 3 xfailed
  (full-suite dad699e6)
- open: a native knock-in interface op for the NUMBA kernel (continuous-KI notes get no NUMBA speedup until then);
  the kernel's COPY_RANGE / FP_CORRECT / ADD_ZERO op kinds have no plan using them
- open: 20 stale pde_bitwise manifest entries (registry drift, pre-existing); Snowball near_expiry / Phoenix low_vol
  delta readout gaps; 2D ADI continuous KI still FIRST_PASSAGE (deferred); Peclet floor (separate decision);
  timing 1.13-1.39x on continuous-KI families (gttrf/gttrs reuse follow-up)
