"""The legacy autocallable QUAD engines price a contract whose knock-in or knock-out side has ended (spec 2026-10-07,
plan Task 6): theta ages a contract past its last knock-in (or knock-out) date and leaves that side empty, which they
refused. No knock-in side means no knock-in monitoring; no knock-out side means no autocall before maturity. Checked
against the PDE solver within twice the two engines' gap on the same contract still alive."""
import pytest

from test_asset.equity.product_autocallable.test_autocallable_observation_at_valuation import (COUPON_LEVEL, ENGINES, KI, KO, POST_KO, AccrualConfig, BarrierConfig,
                                                        CouponBarrierConfig, KnockOutResetSnowballOption,
                                                        ObservationType, PayoffConfig, PhoenixOption, SnowballOption,
                                                        _schedule, carrying_a_knock_in, env, price)

SPOT, AGE = 95.0, 0.3
NO_KI = ((0.5, 0.75, 1.0), (0.1, 0.2))           # (knock-out times, knock-in times): the knock-in side ends first
NO_KO = ((0.1, 0.2), (0.5, 0.75, 1.0))


def _barrier(ko_times, ki_times, ko_rate):
    return BarrierConfig(ko_barrier=KO, ko_rate=ko_rate, ko_observation_type=ObservationType.DISCRETE,
                         ko_observation_schedule=_schedule(KO, ko_times), ki_barrier=KI,
                         ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=_schedule(KI, ki_times))


def make(family, ko_times, ki_times, post_times=None):
    if family == "snowball":
        return SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0,
                              barrier_config=_barrier(ko_times, ki_times, 0.15),
                              accrual_config=AccrualConfig(is_annualized=False),
                              payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))
    if family == "phoenix":
        return PhoenixOption(initial_price=100.0, strike=100.0, maturity=1.0,
                             barrier_config=_barrier(ko_times, ki_times, 0.0),
                             coupon_config=CouponBarrierConfig(coupon_barrier=COUPON_LEVEL, coupon_rate=0.02,
                                                               memory_coupon=False, fixed_coupon_year_fraction=0.5),
                             accrual_config=AccrualConfig(is_annualized=False, is_annualized_coupon=True),
                             payoff_config=PayoffConfig(rebate_rate=0.0, include_principal=True))
    return KnockOutResetSnowballOption(
        initial_price=100.0, strike=100.0, maturity=1.0, barrier_config=_barrier(ko_times, ki_times, 0.15),
        post_barrier_config=BarrierConfig(ko_barrier=POST_KO, ko_rate=0.03, ko_observation_type=ObservationType.DISCRETE,
                                          ko_observation_schedule=_schedule(POST_KO, post_times or ko_times)),
        accrual_config=AccrualConfig(is_annualized=False),
        payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))


CASES = [("snowball", NO_KI, False), ("snowball", NO_KO, False),
         ("phoenix", NO_KI, False),
         ("phoenix", NO_KO, False), ("ko_reset", NO_KI, False),
         # a KO-reset whose pre-knock-in schedule ended un-knocked has matured; knocked in, it runs on schedule 2
         ("ko_reset", NO_KO, True)]


# Retired (T25h): "legacy QUAD prices a KO-reset whose post-knock-in schedule has ended" (schedule 2 at 0.1, 0.2 aged
# out while schedule 1 ran to 1.0). Schedule 2 ends last (spec D35): that contract is refused at construction, and an
# aged valid contract whose schedule 2 has ended has ended schedule 1 too (the knocked-in ``NO_KO`` case above).


@pytest.mark.parametrize("family, times, knocked_in", CASES,
                         ids=[f"{f}-{'no_ki' if t is NO_KI else 'no_ko'}{'-knocked_in' if k else ''}"
                              for f, t, k in CASES])
def test_legacy_quad_prices_an_ended_side_as_the_pde_does(family, times, knocked_in):
    def build():
        product = make(family, *times)
        return carrying_a_knock_in(product) if knocked_in else product

    # the lattice's own gap, measured on the readout the aged contract takes: its first step is long, so the exact
    # first step (which brings the unaged price closer to the PDE) does not apply to it
    from quantark.asset.equity.param import QuadParams

    engine_type = type(ENGINES[family]["quad_v1"]())
    linear = engine_type(QuadParams(grid_points=801, readout="legacy_linear"))
    linear._FIRST_STEP_S_F = 0.0
    gap = abs(price(family, "pde", build(), SPOT) - linear.price(build(), env(SPOT)))
    aged = build()
    aged.time_shift(AGE, None, env(SPOT), keep_landing=True)
    side = aged.barrier_config.ki_observation_schedule if times is NO_KI else aged.barrier_config.ko_observation_schedule
    assert not side.records
    assert linear.price(aged, env(SPOT)) == pytest.approx(price(family, "pde", aged, SPOT), abs=2.0 * gap)
    reference = price(family, "quad_v2", aged, SPOT)
    assert price(family, "quad_v1", aged, SPOT) == pytest.approx(reference, abs=4e-4 if knocked_in else 5e-6)
    refined = engine_type(QuadParams(grid_points=4001)).price(aged, env(SPOT))
    assert refined == pytest.approx(reference, abs=2e-5)


def test_aged_snowball_without_ko_is_stable_across_first_step_and_lattice_phases():
    from quantark.asset.equity.engine.quad.v1.snowball import SnowballQuadEngine
    from quantark.asset.equity.param import QuadParams

    product = make("snowball", *NO_KO)
    market = env(SPOT)
    product.time_shift(AGE, None, market, keep_landing=True)
    reference = price("snowball", "quad_v2", product, SPOT)
    for points in (601, 701, 801, 901, 999, 1001, 1201):
        engine = SnowballQuadEngine(QuadParams(grid_points=points))
        assert engine.price(product, market) == pytest.approx(reference, abs=1e-4), points
    for params in (QuadParams(), QuadParams(auto_converge=True)):
        assert SnowballQuadEngine(params).price(product, market) == pytest.approx(reference, abs=1e-4)


def test_knocked_in_ko_reset_theta_is_the_knocked_in_snowball_theta_on_schedule_2():
    """A knocked-in KO-reset IS a knocked-in snowball on schedule 2 (contract rule), so their thetas agree; with
    schedule 2 left un-aged they did not (the byte book's KO-reset theta rows moved for this)."""
    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.riskmeasures import GreeksCalculator
    post = (0.25, 0.5, 0.75, 1.0)
    ko_reset = carrying_a_knock_in(make("ko_reset", (0.5, 0.75, 1.0), (0.5, 0.75, 1.0), post))
    snow = SnowballOption(initial_price=100.0, strike=100.0, maturity=1.0,
                          barrier_config=BarrierConfig(ko_barrier=POST_KO, ko_rate=0.03,
                                                       ko_observation_type=ObservationType.DISCRETE,
                                                       ko_observation_schedule=_schedule(POST_KO, post)),
                          accrual_config=AccrualConfig(is_annualized=False),
                          payoff_config=PayoffConfig(rebate_rate=0.05, include_principal=False))
    snow = carrying_a_knock_in(snow)
    from quantark.asset.equity.engine.quad.v2 import KOResetSnowballQuadEngineV2, SnowballQuadEngineV2
    e, calc = env(SPOT), GreeksCalculator()

    def theta(product, engine):
        return calc.calculate(product=product, pricing_env=e, engine=engine, greeks=["theta"])["theta"]

    # QUAD V2 prices the two on the same lattice: exact. Measured: theta +0.0166189 both (it was -0.1406 on the
    # KO-reset with schedule 2 un-aged); the PDE grids differ (prices 2.4e-4 apart), thetas 5e-7 apart.
    assert float(KOResetSnowballQuadEngineV2().price(ko_reset, e)) == pytest.approx(
        float(SnowballQuadEngineV2().price(snow, e)), abs=1e-9)
    assert theta(ko_reset, KOResetSnowballQuadEngineV2()) == pytest.approx(theta(snow, SnowballQuadEngineV2()), abs=1e-9)
    assert theta(ko_reset, KOResetSnowballPDESolver(PDEParams())) == pytest.approx(
        theta(snow, SnowballPDESolver(PDEParams())), abs=1e-5)
