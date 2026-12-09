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
