"""Cash legs folded into a note its knock-in ends and into a KO-reset with a separate reset trigger: the folded total and
every leg equal the event route on each engine family, observations decided on the valuation date included."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for folder in ("product_autocallable", "product_other", "product_snowball"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test_asset" / "equity" / folder))

from autocall_path_reference import CONTRACTS, MARKETS  # noqa: E402
from autocall_reference_builders import env as reference_env, ki_termination, ko_reset_trigger  # noqa: E402
from test_five_products_desk_integration import ko_reset_engines, n1_engines  # noqa: E402
from test_ki_termination_snowball import _two_level, flat_env  # noqa: E402
from test_mc_substeps_per_interval import _unit_leverage  # noqa: E402
from test_snowball_oss_estimator import _steep_surface  # noqa: E402

from quantark.asset.equity.engine.mc.snowball_vol_mc_engines import LocalVolSnowballMCEngine  # noqa: E402
from quantark.asset.equity.engine.pde import (HestonSLVSnowballPDESolver, HestonSnowballPDESolver,  # noqa: E402
                                              LocalVolKITerminationSnowballPDESolver, LocalVolKOResetSnowballPDESolver)
from quantark.asset.equity.param import MCParams  # noqa: E402
from quantark.cashleg import (AccrualLeg, BaseAmount, BaseAmountMode, DeterministicLeg, FixedPayoffLeg,  # noqa: E402
                              FoldMode, LegDirection, LegSchedule, PaymentTrigger)
from quantark.cashleg.folding import FoldOverlay, fold_cash_legs, folded_trade_value  # noqa: E402
from quantark.util.exceptions import ValidationError  # noqa: E402
from quantark.volmodels.heston import HestonParams  # noqa: E402

MARKET = MARKETS["1y_flat"]
ENGINES = ("mc", "pde", "quad_v1", "quad_v2")


def _legs():
    receives = LegDirection.BUYER_RECEIVES
    return [DeterministicLeg(direction=LegDirection.BUYER_PAYS, amount=50.0, payment_time=0.1, name="premium"),
            FixedPayoffLeg(direction=receives, amount=70.0, trigger=PaymentTrigger.AT_MATURITY_WITH_KI, name="ki"),
            FixedPayoffLeg(direction=receives, amount=30.0, trigger=PaymentTrigger.AT_KO, name="ko"),
            FixedPayoffLeg(direction=receives, amount=20.0, trigger=PaymentTrigger.AT_MATURITY_NO_KO, name="end")]


def _assert_event_route(engine, product, env, legs=None):
    legs = _legs() if legs is None else legs
    value = folded_trade_value(engine, product, env, legs, quantity=3.0, unit_notional=100.0, mode=FoldMode.DRILLDOWN)
    result = engine.price_with_events(product, env)
    expected = {leg.leg_id: leg.value(result.event_distribution, env, 100.0) for leg in legs}
    for leg_id, pv in expected.items():
        assert value.per_leg[leg_id] == pytest.approx(pv, rel=1e-9, abs=1e-9), leg_id
    total = 3.0 * result.npv + sum(expected.values())
    assert value.total == pytest.approx(total, rel=1e-9, abs=1e-9)
    alone = folded_trade_value(engine, product, env, legs, quantity=3.0, unit_notional=100.0, mode=FoldMode.TOTAL)
    assert alone.total == value.total
    return value, expected


@pytest.mark.parametrize("name", ENGINES)
def test_knock_in_ends_the_note(name):
    _, legs = _assert_event_route(n1_engines()[name], ki_termination(CONTRACTS["ki_termination"], MARKET),
                                  reference_env(MARKET))
    assert all(abs(pv) > 0.5 for pv in legs.values())


@pytest.mark.parametrize("contract", ["conditional", "conditional_triggered"])
@pytest.mark.parametrize("name", ENGINES)
def test_reset_trigger(name, contract):
    _, legs = _assert_event_route(ko_reset_engines()[name], ko_reset_trigger(CONTRACTS[contract], MARKET),
                                  reference_env(MARKET))
    assert all(abs(pv) > 0.5 for pv in legs.values())


@pytest.mark.parametrize("spot", [70.0, 90.0, 110.0])
@pytest.mark.parametrize("name", ENGINES)
def test_observations_on_the_valuation_date(name, spot):
    """At 70 the note ends now by its knock-in, at 110 by its knock-out (which wins), at 90 it lives on."""
    product = _two_level(103.0, 75.0, (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
    _assert_event_route(n1_engines()[name], product, flat_env(spot))


@pytest.mark.parametrize("name", ENGINES)
def test_accruing_leg_stops_at_the_knock_in(name):
    starts = np.array([0.0, 0.25, 0.5, 0.75])
    leg = AccrualLeg(direction=LegDirection.BUYER_RECEIVES, rate=0.04, name="fee",
                     base=BaseAmount(value=100.0, mode=BaseAmountMode.ABSOLUTE),
                     schedule=LegSchedule(period_starts=starts, period_ends=starts + 0.25, payment_times=starts + 0.25))
    _, legs = _assert_event_route(n1_engines()[name], ki_termination(CONTRACTS["ki_termination"], MARKET),
                                  reference_env(MARKET), [leg])
    assert 0.0 < legs[leg.leg_id] < 0.04 * 100.0


@pytest.mark.parametrize("build, product", [
    (lambda: LocalVolKITerminationSnowballPDESolver(local_vol_surface=_steep_surface()), lambda: ki_termination(CONTRACTS["ki_termination"], MARKET)),
    (lambda: LocalVolKOResetSnowballPDESolver(local_vol_surface=_steep_surface()), lambda: ko_reset_trigger(CONTRACTS["conditional"], MARKET)),
    (lambda: LocalVolSnowballMCEngine(params=MCParams(num_paths=2048, seed=7), local_vol_surface=_steep_surface()),
     lambda: ki_termination(CONTRACTS["ki_termination"], MARKET)),
], ids=["pde-knock-in-end", "pde-trigger", "mc-knock-in-end"])
def test_local_vol(build, product):
    _assert_event_route(build(), product(), reference_env(MARKET))


def test_the_overlay_has_one_entry_per_knock_in_record():
    product, env = ki_termination(CONTRACTS["ki_termination"], MARKET), reference_env(MARKET)
    overlay = fold_cash_legs(_legs(), product, env, quantity=1.0, unit_notional=100.0)
    records = product.resolve_ki_settlements(env)
    assert overlay.maturity_ki is None and len(overlay.ki_terminations) == len(records) > 1
    pairs = [(float(r.observation_time), float(r.settlement_time)) for r in records]
    np.testing.assert_allclose(overlay.bind_ki_terminations(pairs), [e.amount for e in overlay.ki_terminations])
    with pytest.raises(ValidationError):                    # one record short
        overlay.bind_ki_terminations(pairs[:-1])
    with pytest.raises(ValidationError):                    # a payment date the legs were not built on
        overlay.bind_ki_terminations([(pairs[0][0], pairs[0][1] + 0.01), *pairs[1:]])
    with pytest.raises(ValidationError):                    # the note has no knocked-in maturity
        overlay.bind_terminal("ki", *pairs[-1])


@pytest.mark.parametrize("name", ENGINES)
def test_an_empty_overlay_is_the_price(name):
    empty = FoldOverlay(ko=(), maturity_no_ki=None, maturity_ki=None, constant_pv=0.0)
    for engines, product in ((n1_engines(), ki_termination(CONTRACTS["ki_termination"], MARKET)),
                             (ko_reset_engines(), ko_reset_trigger(CONTRACTS["conditional"], MARKET))):
        env = reference_env(MARKET)
        assert engines[name].price_folded(product, env, empty) == engines[name].price(product, env)


def test_a_folded_solve_leaves_the_plain_price_alone():
    for engines, product in ((n1_engines(), ki_termination(CONTRACTS["ki_termination"], MARKET)),
                             (ko_reset_engines(), ko_reset_trigger(CONTRACTS["conditional"], MARKET))):
        env = reference_env(MARKET)
        for name, engine in engines.items():
            before = engine.price(product, env)
            folded_trade_value(engine, product, env, _legs(), quantity=1.0, unit_notional=100.0, mode=FoldMode.TOTAL)
            assert engine.price(product, env) == before, name


@pytest.mark.parametrize("spot", [70.0, 90.0, 110.0])
@pytest.mark.parametrize("name", ["heston", "slv"])
def test_knock_in_ends_the_note_on_the_2d_pde(name, spot):
    """The Heston / SLV march prices this note itself; at 70 it ends now by its knock-in, at 110 by its knock-out."""
    grid = dict(model_params=HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5), n_t=40, n_x=61, n_v=16)
    engine = (HestonSnowballPDESolver(**grid) if name == "heston" else
              HestonSLVSnowballPDESolver(leverage_surface=_unit_leverage(), **grid))
    product = _two_level(103.0, 75.0, (0.0, 0.5, 1.0), (0.0, 0.5, 1.0))
    _assert_event_route(engine, product, flat_env(spot))
