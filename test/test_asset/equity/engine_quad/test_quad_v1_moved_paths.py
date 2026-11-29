"""QUAD V1 lives in ``quad/v1/``; the 0.16 module paths are deprecated aliases of the same module objects.

Each old path is checked in a fresh interpreter: an earlier import in this process (or another xdist test) would
already hold the alias in ``sys.modules`` and hide the warning.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

QUAD = "quantark.asset.equity.engine.quad"

#: old module (0.16) -> new module (0.17)
MOVED = {
    "snowball_quad_engine": "v1.snowball",
    "phoenix_quad_engine": "v1.phoenix",
    "ko_reset_snowball_quad_engine": "v1.ko_reset",
    "european_quad_engine": "v1.european",
    "discrete_quad_engine": "v1.discrete",
    "quad_core": "v1.core",
    "quad_math": "v1.quad_math",
    "quad_adapters": "v1.adapters",
    "term_inputs": "v1.term_inputs",
    "first_step": "v1.first_step",
    "local_step": "v1.local_step",
    "v1_adjoint": "v1.adjoint",
    "v1_coupons_forward": "v1.coupons_forward",
    "v1_statistics": "v1.statistics",
}

_PROBE = textwrap.dedent(
    """
    import importlib, json, sys, warnings
    old, new = sys.argv[1], sys.argv[2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = importlib.import_module(old)
    modern = importlib.import_module(new)
    parent_name, _, leaf = old.rpartition(".")
    parent = importlib.import_module(parent_name)
    legacy.__dict__["_moved_probe"] = 42
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)
                and old in str(w.message)]
    print(json.dumps({
        "same": legacy is modern,
        "parent_attr": getattr(parent, leaf, None) is modern,
        "patch_visible": getattr(modern, "_moved_probe", None) == 42,
        "warnings": messages,
    }))
    """
)


@pytest.mark.parametrize("old,new", sorted(MOVED.items()))
def test_old_path_is_a_deprecated_alias_of_the_v1_module(old, new):
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, f"{QUAD}.{old}", f"{QUAD}.{new}"],
        check=True, capture_output=True, text=True,
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["same"], "the old path must yield the v1 module object itself"
    assert result["parent_attr"], "the package attribute of the old name must be the v1 module"
    assert result["patch_visible"], "a monkeypatch through the old path must be visible through the new one"
    assert len(result["warnings"]) == 1
    assert f"{QUAD}.{new}" in result["warnings"][0]
    assert "0.18.0" in result["warnings"][0]


def test_package_exports_are_unchanged_and_come_from_v1_and_v2():
    import quantark.asset.equity.engine.quad as quad
    from quantark.asset.equity.engine.quad import v1, v2

    assert sorted(quad.__all__) == sorted([
        "UnderResolvedStepError", "ResourceLimitError", "EuropeanQuadEngine", "DiscreteQuadEngine",
        "BarrierQuadEngine", "OneTouchQuadEngine", "SnowballQuadEngine", "KOResetSnowballQuadEngine",
        "PhoenixQuadEngine", "SnowballQuadEngineV2", "PhoenixQuadEngineV2", "KOResetSnowballQuadEngineV2",
        "QuadInputAdapter", "register_quad_adapter", "resolve_quad_adapter",
    ])
    for name in quad.__all__:
        owner = getattr(quad, name).__module__
        assert owner.startswith((f"{QUAD}.v1.", f"{QUAD}.v2.")), (name, owner)
    assert quad.SnowballQuadEngine is v1.SnowballQuadEngine
    assert quad.SnowballQuadEngineV2 is v2.SnowballQuadEngineV2


def test_the_alias_table_matches_and_every_alias_has_its_file():
    from pathlib import Path

    import quantark.asset.equity.engine.quad as quad
    from quantark.asset.equity.engine.quad._moved import MOVED as ALIASES

    assert {old: f"v1.{new}" for old, new in ALIASES.items()} == MOVED
    here = Path(quad.__file__).parent
    assert sorted(p.stem for p in here.glob("*.py")) == sorted([*ALIASES, "__init__", "_moved", "continuous_ki_days"])


def test_importing_the_package_does_not_warn():
    out = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning:quantark.asset.equity.engine.quad._moved", "-c",
         f"import {QUAD}"],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
