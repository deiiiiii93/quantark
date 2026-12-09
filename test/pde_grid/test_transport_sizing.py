"""The transport-sized point count (item 3, option B of the KI follow-ups).

When drift carries features across the grid much farther than vol spreads them,
Theta = |r - q - sigma^2/2| * span^2 / sigma^2 exceeds TRANSPORT_THETA_STAR and the
preset's point count scales by sqrt(Theta / Theta*), capped at max_points. An explicit
GridConfig(points=...) is never resized. Below the threshold the layout is the preset's own.
"""

import math

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.grid import GridConfig, GridRequest, MarketSnapshot
from quantark.asset.equity.engine.pde.grid.binder import GridBinder
from quantark.asset.equity.engine.pde.grid.config import resolve_config
from quantark.asset.equity.engine.pde.grid.space import (
    TRANSPORT_THETA_STAR,
    build_space,
    transport_theta,
)

QUIET = MarketSnapshot(spot=100.0, sigma_ref=0.2, r_ref=0.03, q_ref=0.01, bus_days_in_year=252)
CARRY = MarketSnapshot(spot=100.0, sigma_ref=0.05, r_ref=0.02, q_ref=0.30, bus_days_in_year=252)
STEEP = MarketSnapshot(spot=100.0, sigma_ref=0.02, r_ref=0.02, q_ref=0.30, bus_days_in_year=252)


def req(tau=2.0, **kw):
    base = dict(tau=tau, bound_anchors=(100.0,), critical_prices=(60.0, 100.0, 103.0),
                hard_lower=None, hard_upper=None, event_times=(0.5, 1.0, 1.5))
    base.update(kw)
    return GridRequest(**base, day_count=252)


def theta_of(spatial, market):
    span = float(spatial.x[-1] - spatial.x[0])
    mu = market.r_ref - market.q_ref - 0.5 * market.sigma_ref ** 2
    return abs(mu) * span ** 2 / market.sigma_ref ** 2


def test_threshold_is_the_measured_boundary():
    assert TRANSPORT_THETA_STAR == 48.0


def test_theta_formula():
    sp = build_space(req(), CARRY, resolve_config("standard", None))
    assert transport_theta(sp, CARRY) == pytest.approx(theta_of(sp, CARRY), rel=1e-15)


def test_quiet_market_keeps_the_preset_layout_bitwise():
    cfg = resolve_config("standard", None)
    own = build_space(req(), QUIET, cfg)
    lay = GridBinder("standard", None).bind(req(), QUIET)
    assert transport_theta(own, QUIET) <= TRANSPORT_THETA_STAR
    assert np.array_equal(lay.spatial.x, own.x) and np.array_equal(lay.spatial.dx, own.dx)
    assert lay.spatial.transport_requested_points is None
    assert lay.spatial.transport_theta == pytest.approx(transport_theta(own, QUIET), rel=1e-15)


@pytest.mark.parametrize("accuracy", ["fast", "standard", "high"])
def test_carry_market_scales_the_preset_count(accuracy):
    cfg = resolve_config(accuracy, None)
    own = build_space(req(), CARRY, cfg)
    theta = transport_theta(own, CARRY)
    assert theta > TRANSPORT_THETA_STAR
    want = math.ceil(cfg.points * math.sqrt(theta / TRANSPORT_THETA_STAR))
    delivered = min(want, cfg.max_points)
    lay = GridBinder(accuracy, None).bind(req(), CARRY)
    assert len(lay.spatial.x) == delivered
    assert lay.spatial.transport_requested_points == want
    assert lay.spatial.transport_theta == pytest.approx(theta, rel=1e-15)
    ref = build_space(req(), CARRY, GridConfig(**{**cfg.evidence(), "points": delivered}))
    assert np.array_equal(lay.spatial.x, ref.x)


def test_cap_at_max_points_records_the_request():
    cfg = resolve_config("standard", None)
    theta = transport_theta(build_space(req(), STEEP, cfg), STEEP)
    want = math.ceil(cfg.points * math.sqrt(theta / TRANSPORT_THETA_STAR))
    assert want > cfg.max_points
    lay = GridBinder("standard", None).bind(req(), STEEP)
    assert len(lay.spatial.x) == cfg.max_points
    assert lay.spatial.transport_requested_points == want


def test_cap_follows_a_configured_max_points():
    lay = GridBinder("standard", GridConfig(max_points=1200)).bind(req(), STEEP)
    assert len(lay.spatial.x) == 1200


@pytest.mark.parametrize("points", [400, 300])
def test_explicit_points_are_never_resized(points):
    lay = GridBinder("standard", GridConfig(points=points)).bind(req(), STEEP)
    assert len(lay.spatial.x) == points
    assert lay.spatial.transport_requested_points is None


def test_bind_shared_sizes_the_union():
    reqs = [req(), req(tau=1.0, event_times=(0.25, 0.5))]
    lays = GridBinder("standard", None).bind_shared(reqs, CARRY)
    assert lays[0].spatial is lays[1].spatial
    assert lays[0].spatial.transport_requested_points == len(lays[0].spatial.x) > 400


def test_binder_can_inherit_preset_ownership():
    cfg = resolve_config("standard", None)
    explicit = GridBinder("standard", cfg)
    inherited = GridBinder("standard", cfg, transport_sizing=True)
    assert explicit.transport_sizing is False and inherited.transport_sizing is True
    assert len(explicit.bind(req(), CARRY).spatial.x) == 400
    assert len(inherited.bind(req(), CARRY).spatial.x) > 400


# --- through the engines -------------------------------------------------------------------

def _carry_env(vol, q, r=0.02):
    from test_asset.equity.product_other.test_quad_v2_engine import environment
    return environment(vol=vol, q=q, r=r)


def test_the_item3_trade_converges_on_the_preset():
    """2Y down snowball, continuous KI 60, sigma 2%, q 30%: QUAD V2 is the reference (self-gap ~1e-13).

    Measured 2026-12-09, standard: the preset's 400 points miss by -0.383; transport-sized (2000, capped)
    by -0.0182. The explicit 400 keeps the old miss: the rule, not something else, closes the gap."""
    from test_asset.equity.product_other.test_quad_v2_engine import snowball
    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
    from quantark.asset.equity.param import PDEParams, QuadV2Params

    env = _carry_env(0.02, 0.30)
    prod = snowball(continuous=True, times=(1.0, 2.0), ki=60.0, ko=103.0)
    ref = SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(prod, env)
    sized = SnowballPDESolver(params=PDEParams(accuracy="standard")).price(prod, env) - ref
    fixed = SnowballPDESolver(params=PDEParams(accuracy="standard", grid=GridConfig(points=400))).price(prod, env) - ref
    assert abs(sized) < 0.025
    assert abs(fixed) > 0.3


def test_a_shared_book_of_preset_members_is_transport_sized():
    from quantark.asset.equity.engine.pde import EuropeanPDESolver
    from quantark.asset.equity.engine.pde.base_pde_solver import SharedSurfaceMember, bind_shared_surface_layout
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.util.enum import OptionType

    env = _carry_env(0.05, 0.30)
    members = [SharedSurfaceMember(EuropeanPDESolver(PDEParams()),
                                   EuropeanVanillaOption(strike=k, option_type=OptionType.PUT, maturity=t), env,
                                   (0.1, 0.5))
               for k, t in ((100.0, 2.0), (105.0, 1.0))]
    shared = bind_shared_surface_layout(members)
    assert shared[0].spatial.transport_requested_points == len(shared[0].spatial.x) > 400
    assert len(bind_shared_surface_layout(members, points=600)[0].spatial.x) == 600


@pytest.mark.parametrize("explicit_first", [True, False])
def test_a_session_keeps_preset_and_explicit_grids_apart(explicit_first):
    """The session artifact key names the binder's ownership: a preset engine and an explicit
    GridConfig(points=400) engine resolve to the same config, yet deliver different layouts."""
    from test_asset.equity.product_other.test_quad_v2_engine import snowball
    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.param import PDEParams
    from quantark.execution import PricingRequest, PricingSession

    env = _carry_env(0.02, 0.30)
    prod = snowball(continuous=True, times=(1.0, 2.0), ki=60.0, ko=103.0)
    makers = {
        "preset": lambda: SnowballPDESolver(params=PDEParams(accuracy="standard")),
        "explicit": lambda: SnowballPDESolver(params=PDEParams(accuracy="standard", grid=GridConfig(points=400))),
    }
    direct = {name: make().price(prod, env) for name, make in makers.items()}
    assert direct["preset"] != direct["explicit"]
    order = ("explicit", "preset") if explicit_first else ("preset", "explicit")
    with PricingSession() as session:
        got = {name: session.execute(makers[name](), PricingRequest(product=prod, pricing_env=env)).value
               for name in order}
    assert got == direct


def test_theta_exactly_at_the_threshold_keeps_the_preset_layout():
    cfg = resolve_config("standard", None)
    own = build_space(req(), CARRY, cfg)
    theta = transport_theta(own, CARRY)
    # the same layout judged against a threshold equal to its own Theta: inclusive on the preset side
    from quantark.asset.equity.engine.pde.grid import space as space_mod

    sized = space_mod.build_space_transport_sized
    import unittest.mock as mock
    with mock.patch.object(space_mod, "TRANSPORT_THETA_STAR", theta):
        lay = sized(req(), CARRY, cfg)
    assert lay.transport_requested_points is None and np.array_equal(lay.x, own.x)
    with mock.patch.object(space_mod, "TRANSPORT_THETA_STAR", theta * (1.0 - 1e-12)):
        lay = sized(req(), CARRY, cfg)
    assert lay.transport_requested_points == cfg.points + 1 == len(lay.x)     # ceil(400 * (1 + 5e-13)) = 401


def test_a_capped_request_is_recorded_under_a_configured_max_points():
    lay = GridBinder("standard", GridConfig(max_points=1200)).bind(req(), STEEP)
    assert len(lay.spatial.x) == 1200 and lay.spatial.transport_requested_points > 1200


def test_a_request_capped_to_the_preset_count_skips_the_rebuild(monkeypatch):
    """max_points == points: the rule fires and asks for more, and delivers the preset layout itself (one build)."""
    from quantark.asset.equity.engine.pde.grid import space as space_mod

    calls = []
    original = space_mod.build_space

    def counting(*a):
        calls.append(1)
        return original(*a)

    monkeypatch.setattr(space_mod, "build_space", counting)
    lay = GridBinder("standard", GridConfig(max_points=400)).bind(req(), STEEP)
    assert len(calls) == 1 and len(lay.spatial.x) == 400 and lay.spatial.transport_requested_points > 400


def test_a_shared_book_prefers_the_preset_member_on_a_tie():
    """Equal preset counts: the member whose binder sizes by transport wins, whatever the order."""
    from quantark.asset.equity.engine.pde import EuropeanPDESolver
    from quantark.asset.equity.engine.pde.base_pde_solver import SharedSurfaceMember, bind_shared_surface_layout
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.util.enum import OptionType

    env = _carry_env(0.05, 0.30)
    put = EuropeanVanillaOption(strike=100.0, option_type=OptionType.PUT, maturity=2.0)
    explicit = SharedSurfaceMember(EuropeanPDESolver(PDEParams(grid=GridConfig(points=400))), put, env, (0.5,))
    preset = SharedSurfaceMember(EuropeanPDESolver(PDEParams()), put, env, (0.5,))
    for members in ([explicit, preset], [preset, explicit]):
        assert len(bind_shared_surface_layout(members)[0].spatial.x) > 400


def test_explain_reports_the_transport_record():
    from test_asset.equity.product_other.test_quad_v2_engine import snowball
    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.param import PDEParams

    prod = snowball(continuous=True, times=(1.0, 2.0), ki=60.0, ko=103.0)
    space = SnowballPDESolver(params=PDEParams()).explain(prod, _carry_env(0.05, 0.30)).to_dict()["space"]
    assert space["transport_requested_points"] == space["points"] > 400
    assert space["transport_theta"] > TRANSPORT_THETA_STAR


def test_a_session_injected_layout_keeps_the_transport_record():
    """A session re-wraps its stored spatial grid for a sibling request; the record travels with the geometry."""
    from dataclasses import replace

    from quantark.asset.equity.engine.pde import SnowballPDESolver
    from quantark.asset.equity.engine.pde.core.prepare import _session_layout
    from quantark.asset.equity.param import PDEParams

    stored = GridBinder("standard", None).bind(req(), CARRY)
    sibling = replace(req(), critical_prices=(100.0, 103.0))
    out = _session_layout(SnowballPDESolver(params=PDEParams()), stored, sibling)
    assert out.spatial.x is stored.spatial.x
    assert out.spatial.transport_theta == stored.spatial.transport_theta
    assert out.spatial.transport_requested_points == stored.spatial.transport_requested_points == len(out.spatial.x)
