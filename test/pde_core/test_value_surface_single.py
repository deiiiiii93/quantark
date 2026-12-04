"""VALUE_SURFACE for the single-surface families (scenario-grid spec D2, A10; AC1, AC2, AC3, AC13).

European, American, knock-out barrier (discrete and continuous), double knock-out barrier and the marching
one-touch return one ``alive`` slab: ``pre`` (each node's column after its diffusion, before its events) and
``post`` (what the march carries). Products priced without a grid raise ``CapabilityError``.
"""
from dataclasses import replace

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, DoubleBarrierPDESolver,
                                              EuropeanPDESolver, OneTouchPDESolver)
from quantark.asset.equity.engine.pde.base_pde_solver import ValueSurfaceSolution
from quantark.asset.equity.engine.pde.core.march import march
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import BarrierOption, OneTouchOption
from quantark.execution.errors import CapabilityError
from quantark.util.enum import BarrierType, ObservationType, OptionType
from quantark.util.enum.option_enums import BarrierDirection, TouchType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

from golden.pde_bitwise.capture_book import (american_dated, american_tenor, barrier, double_barrier, env_flat,
                                             european, expired_barrier, one_touch)

#: column instants that are not observation dates of the fixtures (monthly observations sit on k/12)
NODES = (0.01, 0.1, 0.3, 0.55, 0.9)

FAMILIES = {
    "european": (EuropeanPDESolver, european),
    "american_tenor": (AmericanPDESolver, american_tenor),
    "american_dated": (AmericanPDESolver, american_dated),
    "barrier_discrete": (BarrierPDESolver, lambda: barrier(ObservationType.DISCRETE)),
    "barrier_continuous": (BarrierPDESolver, lambda: barrier(ObservationType.CONTINUOUS)),
    "double_barrier": (DoubleBarrierPDESolver, double_barrier),
    "one_touch": (OneTouchPDESolver, one_touch),
}


def _with_nodes(cls, nodes):
    """``cls`` whose own grid request carries ``nodes`` as extra times: ``price()`` on the surface's layout."""

    class WithNodes(cls):
        def grid_request(self, product, market, tau):
            return replace(super().grid_request(product, market, tau), extra_times=tuple(nodes))

    return WithNodes


def _nodes_for(product, env):
    tau = float(product.get_maturity(env))
    return tuple(t for t in NODES if t < tau)


# --- the contract -----------------------------------------------------------------

def test_the_request_flag_and_operation_are_opt_in():
    assert Operation.VALUE_SURFACE.value == "value_surface"
    assert OutputRequest(Operation.PRICE).value_surface is False
    assert ValueSurfaceSolution._fields[:9] == ("t", "x", "s", "pre", "post", "step_of", "requested_steps",
                                                "actual_steps", "state_at_valuation")


def test_extra_times_reach_the_base_grid_request_only_on_a_surface_request():
    solver, product, env = EuropeanPDESolver(PDEParams()), european(), env_flat()
    tau = float(product.get_maturity(env))
    market = solver.market_snapshot(product, env)
    adapter = solver.adapter
    plain = adapter.grid_request(product, market, tau, OutputRequest(Operation.PRICE, extra_times=(0.3,)))
    assert plain == solver.grid_request(product, market, tau)
    surface = adapter.grid_request(product, market, tau, OutputRequest(Operation.VALUE_SURFACE, value_surface=True,
                                                                       extra_times=(0.3,)))
    assert surface.extra_times == (0.3,)
    assert replace(surface, extra_times=()) == plain


def test_a_default_march_captures_nothing():
    solver, product, env = BarrierPDESolver(PDEParams()), barrier(ObservationType.DISCRETE), env_flat()
    assert march(prepare(solver, product, env, OutputRequest(Operation.PRICE))).captures == {}


# --- AC1: shape, nodes and the valuation readout ------------------------------------

@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_surface_shape_nodes_and_valuation_readout_match_price_on_the_same_layout(family):
    cls, make = FAMILIES[family]
    product, env = make(), env_flat()
    nodes = _nodes_for(product, env)
    solver = cls(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=nodes)
    assert isinstance(sol, ValueSurfaceSolution)
    assert sol.state_at_valuation == "alive"
    assert set(sol.pre) == {"alive"} and set(sol.post) == {"alive"}
    n_x, n_t = len(sol.x), len(sol.t)
    assert sol.pre["alive"].shape == (n_x, n_t) and sol.post["alive"].shape == (n_x, n_t)
    assert np.array_equal(sol.s, np.exp(sol.x)) or np.allclose(sol.s, np.exp(sol.x))
    assert sol.t[0] == 0.0 and sol.t[-1] == float(product.get_maturity(env))
    for node in nodes:
        assert sol.t[sol.step_of[node]] == node
    assert np.all(np.isfinite(sol.pre["alive"])) and np.all(np.isfinite(sol.post["alive"]))
    # AC1: the valuation column read at spot is price() of a solver on the same (extra-node) layout
    reference = _with_nodes(cls, nodes)(PDEParams()).price(product, env)
    read = solver.params.readout.price(sol.pre["alive"][:, 0], env.spot, sol.layout)
    assert is_close(read, reference, rel_tol=1e-12, abs_tol=0.0), (read, reference)
    # the layout carries the extra nodes, so it is not price()'s own layout
    assert sol.actual_steps == len(sol.t) - 1


def test_the_valuation_and_maturity_instants_map_to_the_end_columns():
    product, env = european(), env_flat()
    sol = EuropeanPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=(0.0, 0.5, 1.0))
    assert sol.step_of[0.0] == 0 and sol.step_of[1.0] == len(sol.t) - 1 and sol.t[sol.step_of[0.5]] == 0.5


@pytest.mark.parametrize("bad", [(-0.1,), (1.5,)])
def test_nodes_outside_the_life_are_refused(bad):
    with pytest.raises(ValidationError):
        EuropeanPDESolver(PDEParams()).solve_value_surface(european(), env_flat(), extra_times=bad)


# --- pre / post semantics -------------------------------------------------------------

def test_european_has_no_events_pre_equals_post():
    sol = EuropeanPDESolver(PDEParams()).solve_value_surface(european(), env_flat(), extra_times=NODES)
    assert np.array_equal(sol.pre["alive"], sol.post["alive"])


def test_discrete_knock_out_pre_is_continuous_across_the_barrier_post_is_the_knock_out_value():
    """AC3 (barrier): at an interior observation the pre column is smooth through the barrier and the post
    column is the knock-out value (no rebate: 0) above the barrier's cell; off observations pre == post."""
    product, env = barrier(ObservationType.DISCRETE), env_flat()
    sol = BarrierPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=NODES)
    pre, post, s = sol.pre["alive"], sol.post["alive"], sol.s
    k = sol.step_of[0.5]                                  # an interior monthly observation (6/12)
    assert sol.t[k] == 0.5
    i_b = int(np.searchsorted(s, product.barrier))        # first node at or above the barrier
    jump = abs(pre[i_b, k] - pre[i_b - 1, k])
    neighbours = max(abs(pre[i_b - 1, k] - pre[i_b - 2, k]), abs(pre[i_b + 1, k] - pre[i_b, k]))
    assert jump <= 2.0 * neighbours                       # no jump at the barrier before the observation
    assert pre[i_b + 1, k] > 1.0                          # alive value above the barrier, not knocked out
    above = s > s[i_b]                                    # beyond the barrier's projection cell
    assert np.all(post[above, k] == 0.0)
    assert not np.array_equal(pre[:, k], post[:, k])
    for node in NODES:                                    # extra nodes carry no event
        j = sol.step_of[node]
        assert np.array_equal(pre[:, j], post[:, j])
    assert np.array_equal(pre[:, -1], post[:, -1])        # the terminal column: the payoff (snowball convention)


def test_continuous_knock_out_columns_sit_on_the_hard_edge():
    product, env = barrier(ObservationType.CONTINUOUS), env_flat()
    sol = BarrierPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=NODES)
    assert sol.s[-1] == pytest.approx(product.barrier)
    assert np.all(sol.post["alive"][-1, :] == 0.0)
    assert np.array_equal(sol.pre["alive"][1:-1], sol.post["alive"][1:-1])


# --- A10 / AC13: the American obstacle -----------------------------------------------

@pytest.mark.parametrize("make", [american_tenor, american_dated])
def test_american_columns_never_fall_below_the_exercise_obstacle(make):
    product, env = make(), env_flat()
    solver = AmericanPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    pre, post = sol.pre["alive"], sol.post["alive"]
    assert np.array_equal(pre, post)                      # exercise is not a pre/post event
    timings = solver._exercise_timings
    intrinsic = np.maximum(product.strike - sol.s, 0.0) * product.contract_multiplier
    eligible = np.flatnonzero(timings.eligible)
    assert eligible.size > 0
    for k in eligible:
        obstacle = intrinsic * timings.delay_dfs[k]
        assert np.all(pre[:, k] >= obstacle)
        assert np.all(post[:, k] >= obstacle)


# --- AC2: the feature leaves price and Greeks untouched ----------------------------------

@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_price_and_greeks_after_a_surface_solve_are_byte_identical(family):
    cls, make = FAMILIES[family]
    product, env = make(), env_flat()
    fresh = cls(PDEParams())
    fresh_price, fresh_greeks = fresh.price(product, env), cls(PDEParams()).calculate_greeks(product, env)
    used = cls(PDEParams())
    used.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    assert used.price(product, env) == fresh_price
    used2 = cls(PDEParams())
    used2.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    assert used2.calculate_greeks(product, env) == fresh_greeks
    # and a surface solve between two prices on one solver changes nothing
    twice = cls(PDEParams())
    first = twice.price(product, env)
    twice.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    assert twice.price(product, env) == first == fresh_price


# --- frozen layout ----------------------------------------------------------------------

@pytest.mark.parametrize("family", ["european", "barrier_discrete", "american_tenor"])
def test_a_frozen_layout_from_an_identical_call_reproduces_the_arrays(family):
    cls, make = FAMILIES[family]
    product, env = make(), env_flat()
    nodes = _nodes_for(product, env)
    base = cls(PDEParams()).solve_value_surface(product, env, extra_times=nodes)
    again = cls(PDEParams()).solve_value_surface(product, env, extra_times=nodes, frozen_layout=base.layout)
    assert again.layout is base.layout
    for name in ("t", "x", "s"):
        assert np.array_equal(getattr(again, name), getattr(base, name))
    assert np.array_equal(again.pre["alive"], base.pre["alive"])
    assert np.array_equal(again.post["alive"], base.post["alive"])


# --- products priced without a grid ------------------------------------------------------

def _expiry_one_touch():
    return OneTouchOption(barrier=115.0, barrier_direction=BarrierDirection.UP, maturity=1.0, rebate=1.0,
                          payment_at_hit=False, touch_type=TouchType.ONE_TOUCH,
                          observation_type=ObservationType.EXPIRY)


def _knocked_in_up_in_call():
    """Knocked in at valuation (spot 100 at or above 95): the vanilla alone, no knock-in composite. A knock-in
    not yet knocked in returns a ``CompositeValueSurface`` (T2, test_value_surface_multi.py)."""
    return BarrierOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, barrier=95.0,
                         barrier_type=BarrierType.UP_IN, observation_type=ObservationType.CONTINUOUS)


def _hit_up_out():
    return BarrierOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, barrier=95.0,
                         barrier_type=BarrierType.UP_OUT, observation_type=ObservationType.CONTINUOUS)


@pytest.mark.parametrize("cls, make, reason", [
    (BarrierPDESolver, expired_barrier, "expired"),
    (EuropeanPDESolver, lambda: replace_maturity(european()), "expired"),
    (OneTouchPDESolver, _expiry_one_touch, "replication"),
    (BarrierPDESolver, _knocked_in_up_in_call, "knocked in"),
    (BarrierPDESolver, _hit_up_out, "valuation"),
])
def test_products_without_a_grid_raise_capability_error(cls, make, reason):
    with pytest.raises(CapabilityError, match=reason):
        cls(PDEParams()).solve_value_surface(make(), env_flat(), extra_times=(0.5,))


def test_a_family_whose_read_returns_no_surface_raises_capability_error():
    """An adapter that does not build the surface (its ``read`` answers a price) is refused, never
    returned as if it were a surface."""
    from quantark.asset.equity.engine.pde.core.adapters.european import EuropeanAdapter

    class PriceOnlyAdapter(EuropeanAdapter):
        def read(self, prepared, result):
            return 1.0

    class PriceOnlySolver(EuropeanPDESolver):
        _adapter_class = PriceOnlyAdapter

    with pytest.raises(CapabilityError, match="no value surface"):
        PriceOnlySolver(PDEParams()).solve_value_surface(european(), env_flat(), extra_times=(0.5,))


def replace_maturity(product):
    product.maturity = 0.0
    return product
