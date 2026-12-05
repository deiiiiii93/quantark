"""The 0.16 QUAD V1 module paths were deprecated aliases in 0.17 and are gone in 0.18.0.

Each old path is checked in a fresh interpreter so an import elsewhere in the process cannot mask the result.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

QUAD = "quantark.asset.equity.engine.quad"

#: the 0.16 module names removed in 0.18.0 (their modules live under ``quad.v1``)
REMOVED = (
    "snowball_quad_engine", "phoenix_quad_engine", "ko_reset_snowball_quad_engine", "european_quad_engine",
    "discrete_quad_engine", "quad_core", "quad_math", "quad_adapters", "term_inputs", "first_step", "local_step",
    "v1_adjoint", "v1_coupons_forward", "v1_statistics", "_moved",
)


@pytest.mark.parametrize("old", REMOVED)
def test_a_removed_path_no_longer_imports(old):
    out = subprocess.run(
        [sys.executable, "-c",
         f"import importlib\ntry:\n    importlib.import_module('{QUAD}.{old}')\nexcept ModuleNotFoundError as e:\n"
         f"    raise SystemExit(0 if e.name == '{QUAD}.{old}' else 2)\nraise SystemExit(1)"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr or f"{QUAD}.{old} still imports"


def test_the_quad_package_holds_only_v1_v2_and_the_shared_modules():
    """Beside the v1 / v2 packages: the shared continuous-KI day set and the 0.19.1 V1/V2 engine switch."""
    import quantark.asset.equity.engine.quad as quad

    here = Path(quad.__file__).parent
    assert sorted(p.stem for p in here.glob("*.py")) == ["__init__", "continuous_ki_days", "engine_switch"]


def test_the_package_level_engines_are_the_v1_classes():
    import quantark.asset.equity.engine.quad as quad
    from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine
    from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine
    from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine

    assert quad.SnowballQuadEngine is SnowballQuadEngine
    assert quad.PhoenixQuadEngine is PhoenixQuadEngine
    assert quad.KOResetSnowballQuadEngine is KOResetSnowballQuadEngine


def test_importing_the_package_does_not_warn():
    out = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", f"import {QUAD}"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
