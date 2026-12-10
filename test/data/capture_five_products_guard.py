"""Price a fixed set of EXISTING autocallables (snowball, continuous-KI snowball, KO-reset, Phoenix) on MC, PDE,
QUAD V1 and QUAD V2 and print / write them as JSON (spec 2026-12-10 AC5: existing products stay bitwise unchanged).

``python test/data/capture_five_products_guard.py <out.json>``. Two runs on one machine (base and branch) must give
byte-identical files; the committed ``five_products_bitwise_guard.json`` is compared with ``GOLDEN_REL_TOL``.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autocall_path_reference import CONTRACTS, MARKETS  # noqa: E402
from autocall_reference_builders import (barrier_config, env, ko_schedule, payoff_config, snowball)  # noqa: E402

from quantark.asset.equity.engine.mc.phoenix_mc_engine import PhoenixMCEngine  # noqa: E402
from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde import PhoenixPDESolver, SnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver  # noqa: E402
from quantark.asset.equity.engine.quad.v1.ko_reset import KOResetSnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.phoenix import PhoenixQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine  # noqa: E402
from quantark.asset.equity.engine.quad.v2 import (KOResetSnowballQuadEngineV2, PhoenixQuadEngineV2,  # noqa: E402
                                                  SnowballQuadEngineV2)
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.asset.equity.product.option.ko_reset_snowball_option import KnockOutResetSnowballOption  # noqa: E402
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig  # noqa: E402
from quantark.asset.equity.product.option.phoenix_option import PhoenixOption  # noqa: E402
from quantark.asset.equity.product.option.snowball_config import AccrualConfig, BarrierConfig  # noqa: E402
from quantark.asset.equity.product.option.snowball_option import SnowballOption  # noqa: E402
from quantark.util.enum.option_enums import ObservationType  # noqa: E402

MARKET = MARKETS["1y_term"]
BASE = CONTRACTS["snowball"]
MC = MCParams(seed=7, num_paths=16384)


def products():
    plain = snowball(BASE, MARKET)
    bc = barrier_config(BASE, MARKET)
    continuous = SnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0,
        barrier_config=BarrierConfig(ko_barrier=bc.ko_barrier, ko_rate=bc.ko_rate,
                                     ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=bc.ko_observation_schedule, ki_barrier=75.0,
                                     ki_observation_type=ObservationType.CONTINUOUS, ki_continuous=True),
        payoff_config=payoff_config(BASE), accrual_config=AccrualConfig())
    post = ko_schedule((100.0,), MARKET)
    ko_reset = KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=bc,
        post_barrier_config=BarrierConfig(ko_barrier=[r.barrier for r in post.records], ko_rate=0.08,
                                          ko_observation_type=ObservationType.DISCRETE, ko_observation_schedule=post),
        payoff_config=payoff_config(BASE), accrual_config=AccrualConfig())
    phoenix = PhoenixOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=barrier_config(BASE, MARKET, ko_rate=0.0),
        coupon_config=CouponBarrierConfig(coupon_barrier=80.0, coupon_rate=0.01, memory_coupon=True),
        accrual_config=AccrualConfig(is_annualized=False, is_annualized_coupon=False), payoff_config=payoff_config(BASE))
    return {"snowball": plain, "snowball_continuous": continuous, "ko_reset": ko_reset, "phoenix": phoenix}


ENGINES = {
    "snowball": (lambda: SnowballMCEngine(params=MC), SnowballPDESolver, SnowballQuadEngine, SnowballQuadEngineV2),
    "snowball_continuous": (lambda: SnowballMCEngine(params=MC), SnowballPDESolver, SnowballQuadEngine,
                            SnowballQuadEngineV2),
    "ko_reset": (lambda: SnowballMCEngine(params=MC), KOResetSnowballPDESolver, KOResetSnowballQuadEngine,
                 KOResetSnowballQuadEngineV2),
    "phoenix": (lambda: PhoenixMCEngine(params=MC), PhoenixPDESolver, PhoenixQuadEngine, PhoenixQuadEngineV2),
}


def capture() -> dict:
    out = {}
    pricing_env = env(MARKET)
    for name, product in products().items():
        for label, make in zip(("mc", "pde", "quad_v1", "quad_v2"), ENGINES[name]):
            out[f"{name}|{label}"] = float(make().price(product, pricing_env))
    return out


if __name__ == "__main__":
    text = json.dumps(capture(), indent=1, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text)
    print(text)
