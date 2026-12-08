# Plan: PDE 1D continuous knock-in as an implicit interface

Spec: `docs/superpowers/specs/2026-12-08-pde-1d-continuous-ki-interface-design.md`.
Worktree: `.claude/worktrees/pde-ki-interface` (base `db846432`). Never push; land by ff of local main.
Tests: `env PYTHONPATH=$PWD:$PWD/test /Users/fuxinyao/quant-ark/.venv/bin/python -m pytest ...`

## Tasks

- [ ] T1 Core interface: `KnockInInterface` (geometry from the layout, Shortley-Weller row from the step set, V1(b)
      weights), `ColumnGroup.interface`, `GroupState.j`, `StepSet.zero_diffusion`, the banded advance (split solve)
      and the factorization identity (R2, R4, R5, R9). Unit tests: the row equals the analytic Shortley-Weller
      stencil; identity rows; a barrier on a node reduces to the plain row; zero-diffusion upwind row.
- [ ] T2 Snowball value march: the adapter builds the interface for continuous KI, FIRST_PASSAGE off on the 1D path,
      nodal copy kept (R3); refusals (custom operator, < 3 interior nodes). Tests AC1, AC2, discrete-KI bitwise.
- [ ] T3 Statistics + adjoint: the stats group interface, `banded_step_transpose` of the interface step,
      `ForwardResult.ki_step`, `knock_in_from_forward_pass`. Tests AC3, reconstruction, `pv == price()`.
- [ ] T4 Phoenix (multi-column group under continuous KI, v0/v1 and w0/w1 pairs) and KO-reset (gating R7), value and
      statistics. Tests AC4.
- [ ] T5 Local-vol 1D routes (nodal stencil) and the 2D flat-vol-surrogate statistics. Tests.
- [ ] T6 Re-baseline: failing pins in the suite triaged one by one (moved by the fix, signed) vs regressions;
      pde_bitwise manifests, execution goldens, statistics references re-captured; changelog.
- [ ] T7 Certification: full `run` of the four studies, banked; anchors test green.
- [ ] T8 Full suite, final review, land.

## Run state

- phase: spec + plan written
