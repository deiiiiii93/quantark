"""The PDE certification arms report the risk module's bump delta and gamma (2026-12-09 decision, item 2).

The MC reference and the QUAD arms certify a central difference at S(1 +- b); the PDE arms used to report the
solver's local (grid) delta, a different quantity by (h^2/6) V''' on the same price. They now report what
``GreeksCalculator(greeks_mode=BUMP)`` reports, at the declared ``bump_config.spot_bump``, which a study must
declare equal to its ``sampling.bump``.
"""
import re

import pytest

from quantark.asset.equity.riskmeasures.greeks_calculator import GreeksCalculator
from quantark.modelvalidation.yaml_loader import load_study, load_study_text
from quantark.util.enum.engine_enums import GreeksCalculationMode
from quantark.util.exceptions import ValidationError

from modelvalidation.test_variant_case_builders import REPO_ROOT

GOLDEN = REPO_ROOT / "test" / "golden" / "modelvalidation"
STUDIES = ("snowball_flat_bsm", "phoenix_flat_bsm", "ko_reset_flat_bsm", "snowball_localvol_1d")


def _pde_arm(study):
    return next(c for c in study.candidates if str(c.params().get("engine", "")).endswith("PDESolver"))


@pytest.mark.parametrize("name", STUDIES)
def test_the_pde_arm_reports_the_risk_module_bump_greeks(name, monkeypatch):
    study = load_study(GOLDEN / f"{name}.yaml")
    arm = _pde_arm(study)
    case = study.cases[0]
    seen = {}
    real = GreeksCalculator.calculate

    def spy(self, product, env, engine, *args, **kwargs):
        out = real(self, product, env, engine, *args, **kwargs)
        seen.update(mode=self.greeks_mode, bump=self._bump_config.spot_bump,
                    gamma_bump=self._bump_config.gamma_spot_bump, out=dict(out), engine=engine)
        return out

    monkeypatch.setattr(GreeksCalculator, "calculate", spy)
    values = arm._greeks(case, "fast")
    assert seen["mode"] is GreeksCalculationMode.BUMP
    assert seen["bump"] == study.sampling.bump and seen["gamma_bump"] in (None, study.sampling.bump)
    assert values == {"pv": seen["out"]["price"], "delta": seen["out"]["delta"], "gamma": seen["out"]["gamma"]}


@pytest.mark.parametrize("name", STUDIES)
def test_the_pde_arm_records_how_its_greeks_are_taken(name):
    record = _pde_arm(load_study(GOLDEN / f"{name}.yaml")).params()
    assert record["greeks"] == "risk-module bump: central difference at S(1 +- spot_bump) on the frozen base layout"


def test_from_config_reads_a_nested_bump_config():
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.param.engine_params import BumpConfig

    params = PDEParams.from_config({"accuracy": "standard", "bump_config": {"spot_bump": 0.02}})
    assert params.get_effective_bump_config() == BumpConfig(spot_bump=0.02)


def _with_pde_bump(text, bump):
    # the snowball study declares its PDE arm as `params: {accuracy: standard}`
    new, n = re.subn(r"(builder: equity\.snowball\.pde\n\s+params: \{accuracy: standard)\}",
                     rf"\1, bump_config: {{spot_bump: {bump}}}}}", text)
    assert n == 1
    return new


def test_a_pde_bump_other_than_the_sampling_bump_fails_the_study_at_load():
    text = (GOLDEN / "snowball_flat_bsm.yaml").read_text()
    assert _pde_arm(load_study_text(_with_pde_bump(text, 0.01))).params()["bump_config"]["spot_bump"] == 0.01
    with pytest.raises(ValidationError, match="sampling.bump"):
        load_study_text(_with_pde_bump(text, 0.02))


@pytest.mark.parametrize("name, builder", [("snowball_flat_bsm", "equity.snowball.quad"),
                                           ("phoenix_flat_bsm", "equity.phoenix.quad"),
                                           ("ko_reset_flat_bsm", "equity.ko_reset_snowball.quad")])
def test_a_quad_bump_other_than_the_sampling_bump_fails_the_study_at_load(name, builder):
    text = (GOLDEN / f"{name}.yaml").read_text()
    new, n = re.subn(rf"(builder: {re.escape(builder)}\n\s+params: \{{grid_points: \d+)\}}", r"\1, bump: 0.02}", text,
                     count=1)
    assert n == 1
    with pytest.raises(ValidationError, match="sampling.bump"):
        load_study_text(new)


def test_an_unknown_bump_config_key_is_a_validation_error():
    from quantark.asset.equity.param import PDEParams

    with pytest.raises(ValidationError, match="spotbump"):
        PDEParams.from_config({"bump_config": {"spotbump": 0.01}})


def test_a_separate_gamma_bump_fails_the_study_at_load():
    text = (GOLDEN / "snowball_flat_bsm.yaml").read_text()
    text = _with_pde_bump(text, 0.01).replace("spot_bump: 0.01}", "spot_bump: 0.01, gamma_spot_bump: 0.005}")
    with pytest.raises(ValidationError, match="gamma_spot_bump"):
        load_study_text(text)
