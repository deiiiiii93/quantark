"""Wiring and soundness tests for the local-vol snowball certification study.

These assert SOUNDNESS, not outcome. At the tiny sampling budget used here the
benchmark cannot meet its standard-error budget, so INCONCLUSIVE is correct;
asserting ADMITTED would be asserting that noise agrees with us. The real
verdict comes from the offline run whose evidence is banked.
"""

import dataclasses
import math
from pathlib import Path

import pytest

from quantark.modelvalidation.builders.equity_snowball_localvol import (
    build_localvol_market_spec,
    build_localvol_mc_reference,
    build_localvol_pde_candidate,
    load_surface,
    make_localvol_environment,
    resolve_product_spec,
)
from quantark.modelvalidation.pipeline import certify
from quantark.modelvalidation.study import CaseSpec, SamplingPolicy
from quantark.modelvalidation.yaml_loader import load_study
from quantark.util.exceptions import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = REPO_ROOT / "test/golden/modelvalidation" / "data"

CRASH = "example/modelvalidation/data/iv_surface_20240208.json"
CALM = "example/modelvalidation/data/iv_surface_20231115.json"

# Pinned from the artifacts as committed. A change here means the surface
# bytes moved, which invalidates every certificate built on them.
CRASH_S0 = 4993.105
CALM_S0 = 6207.268
CRASH_SHA16 = "b0e63653a774b5b3"
CALM_SHA16 = "a7917303394e114f"


def test_both_surface_artifacts_are_present():
    assert (DATA / "iv_surface_20240208.json").is_file()
    assert (DATA / "iv_surface_20231115.json").is_file()


@pytest.mark.parametrize(
    "path, s0, sha16",
    [(CRASH, CRASH_S0, CRASH_SHA16), (CALM, CALM_S0, CALM_SHA16)],
)
def test_artifact_identity_is_pinned(path, s0, sha16):
    """The sha is what pins a certificate to exact surface bytes."""
    surface = load_surface(path, 0.02)
    assert surface.artifact.s0 == pytest.approx(s0, abs=1e-3)
    assert surface.artifact.sha256.startswith(sha16)


def test_surface_is_cached_not_rebuilt():
    """Rebuilding per call would re-run Dupire on every bumped price."""
    assert load_surface(CRASH, 0.02) is load_surface(CRASH, 0.02)


def test_local_vol_is_built_at_the_artifact_spot():
    """Not at a bumped spot -- otherwise delta absorbs a surface-rebuild term."""
    surface = load_surface(CRASH, 0.02)
    bumped = make_localvol_environment(
        {"surface": CRASH, "rate": 0.02}, spot=CRASH_S0 * 1.01
    )
    assert bumped.spot == pytest.approx(CRASH_S0 * 1.01)
    # The surface object handed to the engines is the same one regardless.
    assert load_surface(CRASH, 0.02).local_vol is surface.local_vol


def test_environment_carries_the_artifact_trade_date_and_carry():
    env = make_localvol_environment({"surface": CRASH, "rate": 0.02})
    assert env.valuation_date.date().isoformat() == "2024-02-08"
    assert env.spot == pytest.approx(CRASH_S0, abs=1e-3)


def test_unknown_environment_key_is_refused():
    with pytest.raises(ValidationError, match="localvol_market"):
        build_localvol_market_spec({"surface": CRASH, "rate": 0.02, "vol": 0.2})


def test_missing_surface_path_is_refused():
    with pytest.raises(ValidationError, match="surface"):
        build_localvol_market_spec({"rate": 0.02})


# --------------------------------------------------------------------------
# The PDE candidate
# --------------------------------------------------------------------------

ENV = {"surface": CRASH, "rate": 0.02}
PRODUCT = {
    "strike_moneyness": 1.0,
    "ko_barrier_moneyness": 1.03,
    "ki_barrier_moneyness": 0.85,
    "ko_rate": 0.15,
    "rebate_rate": 0.15,
    "months": 12,
    "maturity": 1.0,
}


def _candidate(**params):
    return build_localvol_pde_candidate(
        environment_params=ENV,
        product_params=PRODUCT,
        quantities=("pv", "delta", "gamma"),
        params=params or {"accuracy": "standard"},
    )


def test_pde_candidate_is_named_for_its_engine():
    assert _candidate().name() == "equity.snowball.localvol_pde"


def test_pde_candidate_records_its_resolved_grid():
    """A profile name is an indirection; the resolved grid is the evidence."""
    params = _candidate().params()
    assert params["engine"] == "LocalVolSnowballPDESolver"
    assert params["grid"]["points"] > 0
    assert params["grid"]["steps_per_day"] > 0


def test_pde_candidate_produces_finite_greeks_with_a_ladder():
    result = _candidate().evaluate(CaseSpec(name="ordinary"))
    assert set(result.values) == {"pv", "delta", "gamma"}
    assert all(math.isfinite(v) for v in result.values.values())
    assert [rung.level for rung in result.ladders] == ["target", "medium"]


def test_pde_candidate_delta_is_stable_across_its_own_ladder():
    """FINDING-2026-08-26: the PDE moved 0.0079 contracts across its whole
    accuracy ladder, 63x tighter than the bound it was failing. If that is no
    longer true, the engine changed and the certification premise with it."""
    result = _candidate().evaluate(CaseSpec(name="ordinary"))
    target, medium = result.ladders
    assert abs(target.values["delta"] - medium.values["delta"]) < 0.05


# --------------------------------------------------------------------------
# The local-vol Monte-Carlo reference
# --------------------------------------------------------------------------

TINY = SamplingPolicy(
    paths_per_batch=1024, min_batches=2, max_batches=3, seed=20260828, bump=0.01
)


def _reference(**params):
    return build_localvol_mc_reference(
        environment_params=ENV,
        product_params=PRODUCT,
        sampling=TINY,
        quantities=("pv", "delta", "gamma"),
        params=params,
    )


def test_reference_declares_the_discretization_it_runs():
    """The FINDING's root cause A was a reference whose declared substeps were
    not the ones it executed. The config must report what run_batch uses."""
    config = _reference().config()
    assert config["substeps_per_interval"] == 8
    assert config["lv_time_sampling"] == "integrated"
    assert config["estimator"] == "plain"
    assert config["engine"] == "LocalVolSnowballMCEngine"


def test_reference_honours_the_seed_contract():
    """_validate_batch requires seed == policy.seed + index; that contract is
    what makes each batch an independent Sobol scramble."""
    batch = _reference().run_batch(CaseSpec(name="ordinary"), 0)
    assert batch.index == 0
    assert batch.seed == TINY.seed


def test_reference_produces_all_three_finite_quantities():
    batch = _reference().run_batch(CaseSpec(name="ordinary"), 1)
    assert set(batch.values) == {"pv", "delta", "gamma"}
    assert all(math.isfinite(v) for v in batch.values.values())


def test_reference_batches_differ():
    """Identical batches would collapse the standard error toward zero and fire
    SE_BUDGET_MET on noise -- a false ADMITTED."""
    ref = _reference()
    a = ref.run_batch(CaseSpec(name="ordinary"), 0)
    b = ref.run_batch(CaseSpec(name="ordinary"), 1)
    assert a.values["pv"] != b.values["pv"]


def test_reference_identity_pins_the_surface_bytes():
    identity = _reference().identity(CaseSpec(name="ordinary"))
    assert identity["surface_sha256"].startswith(CRASH_SHA16)


def test_unsupported_reference_knob_is_refused():
    """A knob that is recorded but never applied would move the identity hash
    while moving no number."""
    with pytest.raises(ValidationError, match="localvol_mc"):
        _reference(martingale_correction=True)


# --------------------------------------------------------------------------
# The study
# --------------------------------------------------------------------------

STUDY_PATH = REPO_ROOT / "test/golden/modelvalidation" / "snowball_localvol_1d.yaml"

EXPECTED_CASES = [
    "crash_ordinary", "crash_inside_listed_grid", "crash_near_ko",
    "crash_near_ki", "crash_discrete_ki", "crash_european_ki",
    "crash_stepdown_ko", "crash_near_expiry",
    "calm_ordinary", "calm_inside_listed_grid", "calm_near_ko",
    "calm_near_ki", "calm_discrete_ki", "calm_european_ki",
    "calm_stepdown_ko", "calm_near_expiry",
    "calm_svi_loss_cap", "calm_svi_loss_cap_near_ki", "calm_svi_two_year",
]


@pytest.fixture(scope="module")
def study():
    return load_study(STUDY_PATH)


def test_study_loads_with_all_nineteen_cases(study):
    assert study.name == "snowball-localvol-1d"
    assert [case.name for case in study.cases] == EXPECTED_CASES
    assert tuple(c.name() for c in study.candidates) == (
        "equity.snowball.localvol_pde",
    )


def test_bounds_are_the_desk_convention(study):
    """Never widened to make a result pass."""
    assert study.bounds.cell == 0.5
    assert study.bounds.mean_signed_bias == 0.1


def test_delta_quantum_is_exactly_one(study):
    """Matches the flat-BSM normalization, so raw delta reads as contracts."""
    assert study.scale.delta_quantum == pytest.approx(1.0, rel=1e-9)


def test_contract_multiplier_is_computed_per_surface():
    """The two-surface scale correction: uncorrected, calm-surface errors would
    be overstated by 6207.268 / 4993.105 = 1.243 and risk a false REJECTED."""
    crash = resolve_product_spec({"surface": CRASH, "rate": 0.02}, PRODUCT)
    calm = resolve_product_spec({"surface": CALM, "rate": 0.02}, PRODUCT)
    assert crash["contract_multiplier"] == pytest.approx(1.0, rel=1e-9)
    assert calm["contract_multiplier"] == pytest.approx(0.804397, rel=1e-5)


def test_moneyness_resolves_against_each_surfaces_own_spot():
    calm = resolve_product_spec({"surface": CALM, "rate": 0.02}, PRODUCT)
    assert calm["initial_price"] == pytest.approx(CALM_S0, abs=1e-3)
    assert calm["ko_barrier"] == pytest.approx(1.03 * CALM_S0, abs=1e-3)
    assert calm["ki_barrier"] == pytest.approx(0.85 * CALM_S0, abs=1e-3)


def test_the_svi_loss_cap_case_rejects_a_grid_sized_on_the_vol_quote_alone(study, monkeypatch):
    """The case is there to catch a truncated grid: with the grid-reach check off, pv moves past the cell bound."""
    from quantark.asset.equity.engine.pde import local_vol_surface

    case = next(c for c in study.cases if c.name == "calm_svi_loss_cap")
    pde = study.candidates[0]
    checked = pde.evaluate_target(case).values["pv"]
    monkeypatch.setattr(local_vol_surface, "local_vol_reach", lambda surface, spot, tau, drift, num_std: (spot, spot))
    truncated = pde.evaluate_target(case).values["pv"]
    assert abs(study.scale.to_economic("pv", truncated - checked)) > 1.5 * study.bounds.cell


@pytest.mark.slow
def test_study_runs_end_to_end_and_gates_every_cell(study, tmp_path):
    """Soundness, not outcome: at this budget INCONCLUSIVE is correct."""
    small = dataclasses.replace(
        study,
        cases=(study.cases[0], study.cases[8]),   # one crash cell, one calm
        sampling=dataclasses.replace(
            study.sampling, paths_per_batch=1024, min_batches=2, max_batches=2
        ),
    )
    result = certify(small, out_dir=tmp_path)
    assert (tmp_path / "snowball-localvol-1d" / "certificate.json").is_file()
    assert (tmp_path / "snowball-localvol-1d" / "report.md").is_file()
    assert (tmp_path / "snowball-localvol-1d" / "report.html").is_file()
    assert result is not None


# ---------------------------------------------------------------------------
# Frozen surface ids: the YAML keeps the legacy `example/modelvalidation/data/…`
# string because it enters the identity hash of five banked certificates.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["iv_surface_20240208.json", "iv_surface_20231115.json"])
def test_legacy_surface_path_resolves_to_studies_dir(name):
    from quantark.modelvalidation.builders.equity_snowball_localvol import _resolve_path

    expected = REPO_ROOT / "test/golden/modelvalidation" / "data" / name
    assert _resolve_path(f"example/modelvalidation/data/{name}") == expected
    assert _resolve_path(f"test/golden/modelvalidation/data/{name}") == expected
    assert _resolve_path(str(expected)) == expected
