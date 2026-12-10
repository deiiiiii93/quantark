"""The independent path-wise reference agrees with the existing snowball engines (spec 2026-12-10 T1).

This proves the reference's conventions (daily closes, numeric clock, accrual = observation time, discounting) are
the ones quantark's contracts use, before the reference is used to judge the new variants.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import autocall_path_reference  # noqa: E402
from autocall_path_reference import CONTRACTS, MARKETS, REFERENCE_JSON, check_grid, check_mc  # noqa: E402
from autocall_reference_builders import env, snowball  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde import SnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v2 import SnowballQuadEngineV2  # noqa: E402
from quantark.asset.equity.param import MCParams  # noqa: E402

CELLS = ("1y_flat", "2y_term")


@pytest.mark.parametrize("market", CELLS)
@pytest.mark.parametrize("engine", [SnowballPDESolver, SnowballQuadEngine, SnowballQuadEngineV2],
                         ids=["pde", "quad_v1", "quad_v2"])
def test_grid_engines_match_reference(engine, market):
    m = MARKETS[market]
    check_grid(engine().price(snowball(CONTRACTS["snowball"], m), env(m)), "snowball", market)


def test_pinned_values_come_from_the_current_reference_module():
    """The pinned cells carry the sha256 of the reference module that generated them: an edit to the module
    without regenerating the JSON is caught here."""
    pinned = json.loads(REFERENCE_JSON.read_text())["provenance"]["reference_module_sha256"]
    assert hashlib.sha256(Path(autocall_path_reference.__file__).read_bytes()).hexdigest() == pinned


@pytest.mark.parametrize("market", CELLS)
def test_mc_matches_reference(market):
    m = MARKETS[market]
    mc = SnowballMCEngine(params=MCParams(seed=11, num_paths=65536, use_qmc=False, use_antithetic=True))
    price = mc.price(snowball(CONTRACTS["snowball"], m), env(m))
    check_mc(price, mc.get_last_std_error(), "snowball", market)
