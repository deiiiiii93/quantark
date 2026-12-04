"""One shared spatial mesh for the value surfaces of a same-underlying book (scenario-grid spec D6, A6, A9, R5).

``bind_shared_surface_layout`` binds ONE union spatial layout (``GridBinder.bind_shared``) over the members' own
VALUE_SURFACE grid requests and returns, per member, the layout its ``solve_value_surface(frozen_layout=...)``
marches: the shared spatial object with the member's own time layout. Hard-bounded members, knock-in composites,
mixed spots or day counts are refused naming the member; a member without a grid raises ``CapabilityError``.
"""
from dataclasses import replace

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, DCNPDEEngine, EuropeanPDESolver,
                                              PhoenixPDESolver, SnowballPDESolver)
from quantark.asset.equity.engine.pde.base_pde_solver import (SharedSurfaceMember, ValueSurfaceSolution,
                                                              bind_shared_surface_layout)
from quantark.asset.equity.engine.pde.grid import GridConfig
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, BarrierOption, EuropeanVanillaOption
from quantark.execution.errors import CapabilityError
from quantark.modelvalidation.builders.equity_phoenix import make_phoenix
from quantark.util.enum import BarrierType, ObservationType, OptionType
from quantark.util.exceptions import ValidationError

from golden.pde_bitwise.capture_book import PHOENIX, env_flat, env_term, env_with_spot, snowball

#: column instants off every observation of the fixtures (monthly k/12)
NODES = (0.01, 0.1, 0.3, 0.45, 0.55, 0.9)

#: |shared - own| / spot bound on the valuation readout at spot (1 bp of the 100 spot, the fixtures' unit
#: notional). Measured 2026-12-04 on this book, standard accuracy (400 points), |gap|/spot:
#:   flat: european 2.2e-06, american 8.2e-07, barrier_discrete 1.6e-06, snowball 3.3e-06, phoenix 4.05e-05
#:   term: european 2.1e-06, american 7.2e-07, barrier_discrete 9.6e-07, snowball 7.8e-07, phoenix 5.7e-06
#: The worst (the flat Phoenix, whose three levels share the union's concentration with five other strikes and
#: barriers) is 0.41 bp; the bound keeps a ~2.5x margin. A sanity check that the shared mesh prices the same claim,
#: not the D8 gate (T8 gates every position against its own mesh).
SHARED_VS_OWN_REL_SPOT = 1e-4


def _nodes(tau):
    return tuple(t for t in NODES if t < tau)


def _book():
    """name -> (solver class, product): different strikes, barriers and maturities on one spot (100)."""
    return {
        "european": (EuropeanPDESolver, EuropeanVanillaOption(strike=105.0, option_type=OptionType.CALL,
                                                               maturity=0.75)),
        "american": (AmericanPDESolver, AmericanOption(95.0, OptionType.PUT, maturity=1.0)),
        "barrier_discrete": (BarrierPDESolver, BarrierOption(
            strike=100.0, maturity=0.5, option_type=OptionType.CALL, barrier=125.0,
            barrier_type=BarrierType.UP_OUT, observation_type=ObservationType.DISCRETE,
            observation_dates=[k / 12.0 for k in range(1, 7)])),
        "snowball": (SnowballPDESolver, snowball("continuous")),
        "phoenix": (PhoenixPDESolver, make_phoenix(PHOENIX)),
    }


def _members(env, book=None, params=None):
    book = book or _book()
    out = []
    for cls, product in book.values():
        out.append(SharedSurfaceMember(cls(params or PDEParams()), product, env,
                                       _nodes(float(product.get_maturity(env)))))
    return out


def _read_at_spot(sol, env):
    """The valuation claim read at spot by the solver readout: the state in force, plus the Phoenix's arrears."""
    state = sol.state_at_valuation
    column = sol.pre[state][:, 0]
    unit = f"{state}_arrears_unit"
    if unit in sol.pre:
        column = column + sol.arrears_at_valuation * sol.pre[unit][:, 0]
    return PDEParams().readout.price(column, env.spot, sol.layout)


# --- the shared mesh -------------------------------------------------------------------------

@pytest.mark.parametrize("env_maker", [env_flat, env_term], ids=["flat", "term"])
def test_every_member_solves_on_one_spatial_mesh(env_maker):
    env = env_maker()
    members = _members(env)
    layouts = bind_shared_surface_layout(members)
    assert len(layouts) == len(members)
    spatial = layouts[0].spatial
    assert all(layout.spatial is spatial for layout in layouts)
    xs = []
    for member, layout in zip(members, layouts):
        sol = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                                frozen_layout=layout)
        assert isinstance(sol, ValueSurfaceSolution)
        assert sol.layout is layout                       # the member's own request: reused by identity
        assert sol.layout.spatial is spatial
        for node in member.extra_times:
            assert sol.t[sol.step_of[node]] == node
        xs.append(sol.x)
    for x in xs[1:]:
        assert np.array_equal(x, xs[0])
    assert np.array_equal(xs[0], np.asarray(spatial.x))


@pytest.mark.parametrize("env_maker", [env_flat, env_term], ids=["flat", "term"])
def test_the_shared_domain_contains_every_members_own_domain(env_maker):
    env = env_maker()
    members = _members(env)
    shared = bind_shared_surface_layout(members)[0].spatial
    lo, hi = shared.bounds
    for member in members:
        own = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times)
        own_lo, own_hi = own.layout.spatial.bounds
        assert lo <= own_lo and hi >= own_hi, (type(member.product).__name__, (lo, hi), (own_lo, own_hi))


@pytest.mark.parametrize("env_maker", [env_flat, env_term], ids=["flat", "term"])
def test_each_members_valuation_readout_on_the_shared_mesh_is_near_its_own_mesh(env_maker, capsys):
    env = env_maker()
    book = _book()
    members = _members(env, book)
    layouts = bind_shared_surface_layout(members)
    gaps = {}
    for name, member, layout in zip(book, members, layouts):
        shared = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                                   frozen_layout=layout)
        own = type(member.solver)(PDEParams()).solve_value_surface(member.product, env,
                                                                    extra_times=member.extra_times)
        a, b = _read_at_spot(shared, env), _read_at_spot(own, env)
        gaps[name] = (a, b, abs(a - b) / float(env.spot))
    with capsys.disabled():
        for name, (a, b, rel) in gaps.items():
            print(f"\n[shared-vs-own {env_maker.__name__}] {name:18s} shared={a:.10f} own={b:.10f} "
                  f"|gap|/spot={rel:.3e}")
    for name, (a, b, rel) in gaps.items():
        assert rel <= SHARED_VS_OWN_REL_SPOT, (name, a, b, rel)


def test_a_member_on_the_shared_layout_twice_gives_bitwise_identical_slabs():
    env = env_flat()
    members = _members(env)
    layouts = bind_shared_surface_layout(members)
    for member, layout in zip(members, layouts):
        cls = type(member.solver)
        one = cls(PDEParams()).solve_value_surface(member.product, env, extra_times=member.extra_times,
                                                   frozen_layout=layout)
        two = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                                frozen_layout=layout)
        again = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                                  frozen_layout=layout)
        for other in (two, again):
            assert set(other.pre) == set(one.pre)
            for name in ("t", "x", "s"):
                assert np.array_equal(getattr(other, name), getattr(one, name))
            for state in one.pre:
                assert np.array_equal(other.pre[state], one.pre[state])
                assert np.array_equal(other.post[state], one.post[state])


def test_binding_and_solving_on_the_shared_layout_leave_price_byte_identical():
    """AC2: binding the shared layout and solving on it leave a later ``price()`` on the same solver equal, bit
    for bit, to ``price()`` on a fresh solver."""
    env = env_flat()
    members = _members(env)
    layouts = bind_shared_surface_layout(members)
    for member, layout in zip(members, layouts):
        member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                          frozen_layout=layout)
        fresh = type(member.solver)(PDEParams()).price(member.product, env)
        assert member.solver.price(member.product, env) == fresh


def test_rebinding_the_shared_layout_for_other_nodes_keeps_the_spatial_object():
    """A later solve with other nodes (a vol-bumped or rolled solve) rebinds its time layout around the SAME
    spatial object (``rebind_time``)."""
    env = env_flat()
    members = _members(env)
    layouts = bind_shared_surface_layout(members)
    member, layout = members[0], layouts[0]
    sol = member.solver.solve_value_surface(member.product, env, extra_times=(0.2, 0.6), frozen_layout=layout)
    assert sol.layout is not layout and sol.layout.spatial is layout.spatial


# --- the grid config -------------------------------------------------------------------------

def test_the_largest_point_count_among_the_members_wins():
    env = env_flat()
    book = _book()
    members = _members(env, book)
    members[2] = members[2]._replace(solver=BarrierPDESolver(PDEParams(accuracy="high")))
    layouts = bind_shared_surface_layout(members)
    assert len(layouts[0].spatial.x) == 800


def test_the_points_override_is_honoured():
    env = env_flat()
    members = _members(env)
    default = bind_shared_surface_layout(members)
    finer = bind_shared_surface_layout(members, points=600)
    assert len(default[0].spatial.x) == 400
    assert len(finer[0].spatial.x) == 600
    member = members[0]
    sol = member.solver.solve_value_surface(member.product, env, extra_times=member.extra_times,
                                            frozen_layout=finer[0])
    assert len(sol.x) == 600


@pytest.mark.parametrize("bad", [0, -5, 2.5, True])
def test_an_invalid_points_override_is_refused(bad):
    with pytest.raises(ValidationError):
        bind_shared_surface_layout(_members(env_flat()), points=bad)


def test_a_union_the_mesher_cannot_resolve_raises_its_own_error():
    """R5: when the union fails ``build_space``'s spacing checks the mesher's own error reaches the caller (who
    falls back to own meshes); nothing is caught or loosened."""
    env = env_flat()
    book = {f"european_{k}": (EuropeanPDESolver, EuropeanVanillaOption(strike=float(k), option_type=OptionType.CALL,
                                                                        maturity=1.0))
            for k in range(70, 135, 2)}
    with pytest.raises(ValidationError, match="spatial grid"):
        bind_shared_surface_layout(_members(env, book), points=60)


# --- DCN ---------------------------------------------------------------------------------------

def test_a_dcn_shares_the_mesh_with_a_vanilla_on_its_underlying():
    from dcn_fixtures import DCN_A, FLAT, flat_env, make_dcn
    from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context

    spot = float(DCN_A["initial_price"])
    env = flat_env(**FLAT, spot=spot)
    dcn = make_dcn(DCN_A)
    times = build_dcn_grid_context(dcn, env).times
    dcn_nodes = tuple(float(0.5 * (times[i] + times[i + 1])) for i in (1, 10, 100))
    euro = EuropeanVanillaOption(strike=1.05 * spot, option_type=OptionType.CALL, maturity=0.5)
    members = [SharedSurfaceMember(DCNPDEEngine(PDEParams()), dcn, env, dcn_nodes),
               SharedSurfaceMember(EuropeanPDESolver(PDEParams()), euro, env, (0.1, 0.25))]
    layouts = bind_shared_surface_layout(members)
    sols = [m.solver.solve_value_surface(m.product, env, extra_times=m.extra_times, frozen_layout=lay)
            for m, lay in zip(members, layouts)]
    assert sols[0].layout is layouts[0] and sols[1].layout is layouts[1]
    assert np.array_equal(sols[0].x, sols[1].x)
    assert set(sols[0].pre) == {"alive", "ki"}


def test_a_lifecycle_state_on_a_member_that_takes_none_is_refused():
    env = env_flat()
    members = _members(env)
    members[1] = members[1]._replace(lifecycle_state=object())
    with pytest.raises(ValidationError, match="member 1"):
        bind_shared_surface_layout(members)


# --- refusals --------------------------------------------------------------------------------------

def _continuous_up_out():
    return BarrierOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, barrier=130.0,
                         barrier_type=BarrierType.UP_OUT, observation_type=ObservationType.CONTINUOUS)


def _up_in_not_knocked_in():
    return BarrierOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, barrier=130.0,
                         barrier_type=BarrierType.UP_IN, observation_type=ObservationType.CONTINUOUS)


def _expired_european():
    product = EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0)
    product.maturity = 0.0
    return product


def _with_member(index, solver, product, env=None):
    env0 = env_flat()
    members = _members(env0)
    members.insert(index, SharedSurfaceMember(solver, product, env or env0, (0.1,)))
    return members


@pytest.mark.parametrize("make, match", [
    (lambda: _with_member(2, BarrierPDESolver(PDEParams()), _continuous_up_out()), r"member 2 .*hard bound"),
    (lambda: _with_member(1, BarrierPDESolver(PDEParams()), _up_in_not_knocked_in()), r"member 1 .*knock-in"),
    (lambda: _with_member(3, EuropeanPDESolver(PDEParams()),
                          EuropeanVanillaOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0),
                          env_with_spot(env_flat(), 101.0)), r"member 3 .*spot"),
])
def test_members_that_cannot_share_the_mesh_are_refused_by_index(make, match):
    with pytest.raises(ValidationError, match=match):
        bind_shared_surface_layout(make())


def test_mixed_day_counts_are_refused_by_index():
    env = env_flat()
    members = _members(env)
    members[4] = members[4]._replace(pricing_env=replace(env, bus_days_in_year=244))
    with pytest.raises(ValidationError, match=r"member 4 .*day count"):
        bind_shared_surface_layout(members)


def test_a_member_without_a_grid_raises_capability_error_naming_it():
    members = _with_member(2, EuropeanPDESolver(PDEParams()), _expired_european())
    with pytest.raises(CapabilityError, match=r"member 2 .*expired"):
        bind_shared_surface_layout(members)


def test_an_empty_book_is_refused():
    with pytest.raises(ValidationError):
        bind_shared_surface_layout([])


def test_a_grid_config_other_than_points_is_kept():
    """The chosen member's resolved config travels whole: only ``points`` is replaced by the override."""
    env = env_flat()
    params = PDEParams(grid=GridConfig(eps_crit=0.004))
    members = _members(env, params=params)
    layouts = bind_shared_surface_layout(members, points=500)
    assert len(layouts[0].spatial.x) == 500
    assert layouts[0].config_key == replace(members[0].solver.grid_binder.config, points=500).key
