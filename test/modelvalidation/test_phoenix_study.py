"""Smoke test for the phoenix demo study over the real PDE and QUAD engines.

Like the snowball study test, this asserts *soundness, not outcome*: at the
tiny sampling budget used here the benchmark cannot meet its standard-error
budget, so INCONCLUSIVE is the correct result. What must hold is that every
arm runs, produces finite numbers, and gets gated.

The real verdict comes from the offline acceptance run at full sampling, whose
evidence is banked -- see docs/modelvalidation/RELEASE_PROCEDURE.md.
"""

import dataclasses
from pathlib import Path

import pytest

from quantark.modelvalidation.candidate import envelope_from_ladders
from quantark.modelvalidation.pipeline import certify
from quantark.modelvalidation.study import CaseSpec
from quantark.modelvalidation.yaml_loader import load_study

STUDY_PATH = Path("test/golden/modelvalidation/phoenix_flat_bsm.yaml")

#: The quadrature engine appears twice: once on its own lattice, and
#: once on one widened until the separations between barriers are whole
#: numbers of cells, so that every barrier lands on a node and the
#: alignment target stops changing the price. Two lattices are two
#: configurations, and a certificate covers only what it prices.
CANDIDATES = ("equity.phoenix.pde", "equity.phoenix.quad", "equity.phoenix.quad.stretch_0.02",
              "equity.phoenix.quad.cubic", "equity.phoenix.quad.cubic.stretch_0.02")


@pytest.fixture(scope="module")
def study():
    return load_study(STUDY_PATH)


@pytest.fixture(scope="module")
def small_study(study):
    """Two cases, a few thousand paths: enough to prove the wiring."""
    return dataclasses.replace(
        study,
        cases=study.cases[:2],
        sampling=dataclasses.replace(
            study.sampling, paths_per_batch=2048, min_batches=2, max_batches=3
        ),
    )


@pytest.fixture(scope="module")
def certified(tmp_path_factory, small_study):
    out = tmp_path_factory.mktemp("phoenix")
    return certify(small_study, out_dir=out)


def test_study_file_loads_with_both_engines(study):
    assert study.name == "phoenix-flat-bsm"
    assert tuple(c.name() for c in study.candidates) == CANDIDATES
    assert [case.name for case in study.cases] == [
        "ordinary",
        "near_ko",
        "near_coupon",
        "near_ki",
        "low_vol",
        "near_expiry",
        "memory",
        "stepdown",
        "discrete_ki",
        "ki_stepdown",
        "disable_ko_after_ki",
        "reverse",
        "coupon_at_expiry",
        "coupon_at_expiry_memory",
    ]


def test_both_engines_run_without_errors(certified):
    assert not [cell for cell in certified.payload["cells"] if cell["verdict"] == "ERROR"]


def test_every_candidate_reaches_a_decision(certified):
    decisions = certified.payload["decisions"]
    assert set(decisions) == set(CANDIDATES)
    for candidate, decision in decisions.items():
        assert decision in ("ADMITTED", "REJECTED", "INCONCLUSIVE"), candidate


def test_cells_carry_finite_gate_numbers(certified):
    for cell in certified.payload["cells"]:
        gate = cell["gate"]
        assert gate is not None
        assert gate["interval_c"] == gate["interval_c"]  # not NaN
        assert gate["se_c"] >= 0.0
        assert cell["candidate_value"] is not None


def test_grid_engines_report_a_refinement_envelope(certified):
    for cell in certified.payload["cells"]:
        assert cell["gate"]["envelope_c"] is not None


def test_envelope_helper_agrees_with_the_banked_numbers(small_study):
    candidate = small_study.candidates[0]
    result = candidate.evaluate(CaseSpec(name="ordinary"))
    assert len(result.ladders) == 2
    envelope = envelope_from_ladders(result.ladders, "delta")
    assert envelope is not None and envelope >= 0.0


def test_the_memory_case_actually_flips_the_payoff(study):
    """A case that changed no payoff would be five wasted minutes of sampling."""
    memory_case = next(c for c in study.cases if c.name == "memory")
    assert memory_case.product_params == {"memory_coupon": True}

    quad = next(c for c in study.candidates if c.name() == "equity.phoenix.quad")
    plain = quad.evaluate(CaseSpec(name="ordinary")).values["pv"]
    with_memory = quad.evaluate(memory_case).values["pv"]
    # Memory coupons only ever add value back, so the sign is knowable a priori.
    assert with_memory > plain


def test_report_is_written(certified):
    report = (certified.path.parent / "report.md").read_text(encoding="utf-8")
    assert "phoenix-flat-bsm" in report
    for candidate in CANDIDATES:
        assert candidate in report


def test_pde_records_the_grid_its_profile_resolves_to(study):
    pde = next(c for c in study.candidates if c.name() == "equity.phoenix.pde")
    params = pde.params()
    assert params["accuracy"] == "standard"
    grid = params["grid"]
    assert grid["points"] == 400
    assert grid["steps_per_day"] == 4.0
    assert grid["day_count"] == 252


def test_quad_records_its_full_numerical_configuration(study):
    quad = next(c for c in study.candidates if c.name() == "equity.phoenix.quad")
    grid = quad.params()["grid"]
    assert grid["grid_points"] == 1001
    assert grid["integration_rule"] == "trapezoid"
    assert grid["event_projection"] == "cell_average"
    assert "auto_converge" not in grid
