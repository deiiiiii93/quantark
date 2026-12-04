"""VALUE_SURFACE for the multi-slab families and the knock-in composite (scenario-grid spec D2, D5, A1, A9;
AC1, AC2, AC3).

Snowball and KO-reset return ``alive`` and ``ki`` slabs; the Phoenix the same at ZERO arrears plus, with memory,
``alive_arrears_unit`` / ``ki_arrears_unit`` (the value of one more unit of arrears cash); the DCN ``alive`` and ``ki``
with its direction sign applied. A knock-in barrier returns a ``CompositeValueSurface`` of its parts.
"""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import (BarrierPDESolver, DCNPDEEngine, DoubleBarrierPDESolver,
                                              EuropeanPDESolver, KOResetSnowballPDESolver, PhoenixPDESolver,
                                              SnowballPDESolver)
from quantark.asset.equity.engine.pde.base_pde_solver import (CompositeValueSurface, HardBound,
                                                              ValueSurfaceSolution)
from quantark.asset.equity.engine.pde.core.march import march
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, bind_layout, prepare
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import BarrierOption, DoubleBarrierOption
from quantark.asset.equity.product.option.dcn_grid import build_dcn_grid_context
from quantark.execution.errors import CapabilityError
from quantark.modelvalidation.builders.equity_ko_reset import make_ko_reset
from quantark.modelvalidation.builders.equity_phoenix import make_phoenix
from quantark.util.enum import BarrierType, DoubleBarrierType, ObservationType, OptionType
from quantark.util.exceptions import ValidationError
from quantark.util.numerical import is_close

from golden.pde_bitwise.capture_book import (KO_RESET, PHOENIX, env_flat, expired_phoenix, expired_snowball,
                                             immediate_ko_env, immediate_ko_snowball, phoenix_plain, snowball)

#: column instants off every observation of the fixtures (monthly k/12, daily k/252, KO-reset quarters)
NODES = (0.01, 0.1, 0.3, 0.55, 0.9)


def _with_nodes(cls, nodes):
    """``cls`` whose own grid request carries ``nodes`` as extra times: ``price()`` on the surface's layout."""

    class WithNodes(cls):
        def grid_request(self, product, market, tau, *args, **kwargs):
            return replace(super().grid_request(product, market, tau, *args, **kwargs), extra_times=tuple(nodes))

    return WithNodes


def _nodes_for(product, env, nodes=NODES):
    tau = float(product.get_maturity(env))
    return tuple(t for t in nodes if t < tau)


def _phoenix(**kw):
    return make_phoenix(dict(PHOENIX, **kw))


def _with_arrears(product, arrears):
    product.coupon_config = replace(product.coupon_config, initial_coupon_arrears=float(arrears))
    return product


AUTOCALLABLES = {
    "snowball_cont": (SnowballPDESolver, lambda: snowball("continuous")),
    "snowball_monthly": (SnowballPDESolver, lambda: snowball("discrete")),
    "snowball_daily": (SnowballPDESolver, lambda: snowball("daily")),
    "snowball_knocked_in": (SnowballPDESolver, lambda: snowball("knocked_in")),
    "ko_reset": (KOResetSnowballPDESolver, lambda: make_ko_reset(KO_RESET)),
    "phoenix_memory": (PhoenixPDESolver, lambda: _phoenix()),
    "phoenix_plain": (PhoenixPDESolver, phoenix_plain),
    "phoenix_expiry": (PhoenixPDESolver, lambda: _phoenix(coupon_pay_type="expiry")),
    "phoenix_arrears": (PhoenixPDESolver, lambda: _with_arrears(_phoenix(), 0.03)),
}


def _read(sol, column, env, params=None):
    return (params or PDEParams()).readout.price(column, env.spot, sol.layout)


def _valuation_value(sol, state):
    """The full claim in ``state`` at valuation: the Phoenix's zero-arrears slab plus its arrears there."""
    column = sol.pre[state][:, 0]
    unit = f"{state}_arrears_unit"
    if unit in sol.pre:
        column = column + sol.arrears_at_valuation * sol.pre[unit][:, 0]
    return column


# --- AC1: the autocallables ------------------------------------------------------------

@pytest.mark.parametrize("family", sorted(AUTOCALLABLES))
def test_autocallable_surface_valuation_readout_matches_price_on_the_same_layout(family):
    cls, make = AUTOCALLABLES[family]
    product, env = make(), env_flat()
    nodes = _nodes_for(product, env)
    sol = cls(PDEParams()).solve_value_surface(product, env, extra_times=nodes)
    assert isinstance(sol, ValueSurfaceSolution)
    expected = {"alive", "ki"}
    if family in ("phoenix_memory", "phoenix_expiry", "phoenix_arrears"):
        expected |= {"alive_arrears_unit", "ki_arrears_unit"}
    assert set(sol.pre) == expected and set(sol.post) == expected
    n_x, n_t = len(sol.x), len(sol.t)
    for state in expected:
        assert sol.pre[state].shape == (n_x, n_t) and sol.post[state].shape == (n_x, n_t)
        assert np.all(np.isfinite(sol.pre[state])) and np.all(np.isfinite(sol.post[state]))
    for node in nodes:
        assert sol.t[sol.step_of[node]] == node
    assert sol.state_at_valuation == ("ki" if family == "snowball_knocked_in" else "alive")
    reference = _with_nodes(cls, nodes)(PDEParams()).price(product, env)
    read = _read(sol, _valuation_value(sol, sol.state_at_valuation), env)
    assert is_close(read, reference, rel_tol=1e-12, abs_tol=0.0), (read, reference)
    # the extra nodes travel in the grid request: the continuous-KI node merge applies as on price()
    layout = bind_layout(_with_nodes(cls, nodes)(PDEParams()), product, env, OutputRequest(Operation.PRICE))
    assert np.array_equal(sol.t, layout.time.t) and np.array_equal(sol.x, layout.spatial.x)


def test_extra_times_reach_the_snowball_grid_request_only_on_a_surface_request():
    solver, product, env = SnowballPDESolver(PDEParams()), snowball("discrete"), env_flat()
    request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True, extra_times=(0.0, 0.3, 1.0))
    problem = prepare(solver, product, env, request)
    assert problem.grid_request.extra_times == (0.3,)
    plain = prepare(SnowballPDESolver(PDEParams()), product, env, OutputRequest(Operation.PRICE))
    assert replace(problem.grid_request, extra_times=()) == plain.grid_request


def test_snowball_nodes_outside_the_life_are_refused():
    with pytest.raises(ValidationError):
        SnowballPDESolver(PDEParams()).solve_value_surface(snowball("discrete"), env_flat(), extra_times=(1.5,))


def test_the_snowball_pre_columns_are_the_life_surface_branches():
    """The pre capture sits where the life surface's branch capture sits: the same columns, bit for bit."""
    product, env = snowball("discrete"), env_flat()
    life = SnowballPDESolver(PDEParams()).solve_life_surface(product, env, extra_times=NODES)
    sol = SnowballPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=NODES)
    assert np.array_equal(sol.t, life.t)
    assert np.array_equal(sol.pre["alive"], life.v0) and np.array_equal(sol.pre["ki"], life.v1)


def test_a_default_march_captures_no_value_surface():
    for cls, make in (AUTOCALLABLES["snowball_monthly"], AUTOCALLABLES["phoenix_memory"], AUTOCALLABLES["ko_reset"]):
        captures = march(prepare(cls(PDEParams()), make(), env_flat(), OutputRequest(Operation.PRICE))).captures
        assert "value_surface_pre" not in captures


# --- AC3: the snowball knock-out date ---------------------------------------------------

def test_snowball_pre_is_continuous_across_the_ko_barrier_post_is_the_ko_payoff():
    product, env = snowball("discrete"), env_flat()
    solver = SnowballPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=NODES)
    request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True, extra_times=NODES)
    rows = [r for r in prepare(SnowballPDESolver(PDEParams()), product, env, request).events.evidence()
            if r[0] == "ko"]
    row = next(r for r in rows if is_close(r[2], 0.5))
    _, k, t_obs, barrier, cash = row[:5]
    assert sol.t[k] == t_obs
    s = sol.s
    i_b = int(np.searchsorted(s, barrier))
    for state in ("alive", "ki"):
        pre, post = sol.pre[state][:, k], sol.post[state][:, k]
        jump = abs(pre[i_b] - pre[i_b - 1])
        neighbours = max(abs(pre[i_b - 1] - pre[i_b - 2]), abs(pre[i_b + 1] - pre[i_b]))
        assert jump <= 2.0 * neighbours                      # no jump at the barrier before the observation
        above = s > s[i_b]
        assert np.all(post[above] == cash)                   # the knock-out payoff beyond the barrier's cell
        assert not np.array_equal(pre, post)
    for node in NODES:                                       # off the observations pre == post
        j = sol.step_of[node]
        for state in ("alive", "ki"):
            assert np.array_equal(sol.pre[state][:, j], sol.post[state][:, j])
    for state in ("alive", "ki"):                            # the terminal column: the payoff, events applied
        assert np.array_equal(sol.pre[state][:, -1], sol.post[state][:, -1])


def _event_steps(solver, family):
    """The steps the solver stages a DISCRETE event at (continuous KI is part of every step, not an event)."""
    if family == "ko_reset":
        maps = (solver._pre_ko_observation_indices, solver._post_ko_observation_indices,
                solver._pre_ko_groups or {}, solver._post_ko_groups or {})
        steps = set().union(*map(set, maps))
        if solver._v0_seed_idx is not None:
            steps.add(solver._v0_seed_idx)
    elif family == "phoenix":
        steps = (set(solver._coupon_observation_indices) | set(solver._ko_observation_indices)
                 | set(solver._phx_groups or {}))
    else:
        steps = set(solver._ko_observation_indices) | set(solver._ko_groups_at_step or {})
    return steps


CONTINUOUS_KI = {
    "snowball": (SnowballPDESolver, lambda: snowball("continuous"), ("alive", "ki")),
    "ko_reset": (KOResetSnowballPDESolver, lambda: make_ko_reset(KO_RESET),  ("alive", "ki")),
    "phoenix": (PhoenixPDESolver, _phoenix, ("alive", "ki", "alive_arrears_unit", "ki_arrears_unit")),
}


@pytest.mark.parametrize("family", sorted(CONTINUOUS_KI))
def test_continuous_ki_is_part_of_the_step_pre_is_post_off_the_observations(family):
    """Continuous knock-in monitoring (the every-step copy and its FIRST_PASSAGE correction) is part of the step,
    not an event of the node (spec A2): wherever no discrete stage sits, pre is post bit for bit."""
    cls, make, states = CONTINUOUS_KI[family]
    product, env = make(), env_flat()
    solver = cls(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    events = _event_steps(solver, family)
    assert events and solver._ki_continuous
    quiet = [j for j in range(len(sol.t)) if j not in events]
    assert 0 in quiet and len(quiet) > len(events)
    for state in states:
        assert np.array_equal(sol.pre[state][:, quiet], sol.post[state][:, quiet]), state


@pytest.mark.parametrize("family", sorted(CONTINUOUS_KI))
def test_continuous_ki_pre_at_an_observation_carries_the_coupling(family):
    """At a discrete observation the pre column is the diffused column with the continuous-KI stage applied and
    the discrete stage not: the alive pre at and below the KI barrier is the knocked-in pre there."""
    cls, make, _ = CONTINUOUS_KI[family]
    product, env = make(), env_flat()
    solver = cls(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    ki_barrier = float(solver._ki_barrier)
    below = sol.s <= ki_barrier
    seed = getattr(solver, "_v0_seed_idx", None)
    checked = 0
    for j in sorted(_event_steps(solver, family)):
        if j in (0, len(sol.t) - 1) or j == seed or (seed is not None and j > seed):
            continue
        for regime in (("alive", "ki"),) + ((("alive_arrears_unit", "ki_arrears_unit"),)
                                           if "alive_arrears_unit" in sol.pre else ()):
            alive, ki = regime
            assert np.array_equal(sol.pre[alive][below, j], sol.pre[ki][below, j]), (j, alive)
        checked += 1
    assert checked > 0


def test_continuous_ki_snowball_pre_is_continuous_across_the_ko_barrier():
    product, env = snowball("continuous"), env_flat()
    solver = SnowballPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=NODES)
    k = next(j for j in solver._ko_observation_indices if is_close(float(sol.t[j]), 0.5))
    i_b = int(np.searchsorted(sol.s, product.barrier_config.ko_barrier))
    pre = sol.pre["alive"][:, k]
    jump = abs(pre[i_b] - pre[i_b - 1])
    neighbours = max(abs(pre[i_b - 1] - pre[i_b - 2]), abs(pre[i_b + 1] - pre[i_b]))
    assert jump <= 2.0 * neighbours
    assert not np.array_equal(pre, sol.post["alive"][:, k])


# --- KO-reset: the staged seed -------------------------------------------------------------

def test_ko_reset_alive_pre_at_the_pre_ki_maturity_is_its_terminal_column():
    product, env = make_ko_reset(KO_RESET), env_flat()
    solver = KOResetSnowballPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=_nodes_for(product, env))
    seed = solver._v0_seed_idx
    assert seed is not None and 0 < seed < len(sol.t) - 1
    assert np.array_equal(sol.pre["alive"][:, seed], sol.post["alive"][:, seed])
    assert np.any(sol.post["alive"][:, seed] != 0.0)


# --- Phoenix: arrears and coupons ---------------------------------------------------------

def test_phoenix_arrears_are_linear_in_the_unit_slab():
    """value(m) = alive + m x unit: the zero-arrears slab and the unit read at spot give the price of a contract
    owing m at valuation, for the m the solve was built with and for another."""
    env = env_flat()
    owed = _with_arrears(_phoenix(), 0.03)
    nodes = _nodes_for(owed, env)
    sol = PhoenixPDESolver(PDEParams()).solve_value_surface(owed, env, extra_times=nodes)
    assert sol.arrears_at_valuation == 0.03
    for m in (0.0, 0.03, 0.05):
        reference = _with_nodes(PhoenixPDESolver, nodes)(PDEParams()).price(_with_arrears(_phoenix(), m), env)
        read = _read(sol, sol.pre["alive"][:, 0] + m * sol.pre["alive_arrears_unit"][:, 0], env)
        assert is_close(read, reference, rel_tol=1e-12, abs_tol=0.0), (m, read, reference)
    # the zero-arrears slab does not depend on the arrears the solve was built with (exact linearity)
    clean = PhoenixPDESolver(PDEParams()).solve_value_surface(_phoenix(), env, extra_times=nodes)
    assert clean.arrears_at_valuation == 0.0
    for side in ("pre", "post"):
        for state in ("alive", "ki", "alive_arrears_unit", "ki_arrears_unit"):
            a, b = getattr(sol, side)[state], getattr(clean, side)[state]
            assert np.allclose(a, b, rtol=0.0, atol=1e-13 * max(1.0, float(np.max(np.abs(b))))), (side, state)


def test_phoenix_without_memory_has_no_unit_slabs():
    sol = PhoenixPDESolver(PDEParams()).solve_value_surface(phoenix_plain(), env_flat(), extra_times=NODES)
    assert set(sol.pre) == {"alive", "ki"} and sol.arrears_at_valuation == 0.0


@pytest.mark.parametrize("make", [phoenix_plain, _phoenix])
def test_phoenix_after_exceeds_before_by_the_coupon_where_it_is_paid(make):
    """AC3 (Phoenix): at a coupon date, between the coupon barrier's and the knock-out barrier's cells, the post
    column is the pre column plus the coupon at its discount (zero arrears)."""
    product, env = make(), env_flat()
    solver = PhoenixPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=NODES)
    k = next(j for j, t in enumerate(sol.t) if is_close(float(t), 0.5))
    obs_idx = solver._coupon_observation_indices[k]
    coupon = solver._coupon_amounts[obs_idx] * solver._coupon_discount_scalar(k, float(sol.t[k]), product, env,
                                                                             obs_idx)
    assert coupon > 0.0
    s = sol.s
    lo = s[int(np.searchsorted(s, PHOENIX["coupon_barrier"])) + 1]
    hi = s[int(np.searchsorted(s, PHOENIX["ko_barrier"])) - 2]
    paid = (s > lo) & (s < hi)
    assert paid.sum() >= 3
    for state in ("alive", "ki"):
        gap = sol.post[state][paid, k] - sol.pre[state][paid, k]
        assert np.allclose(gap, coupon, rtol=1e-12, atol=0.0), (state, gap, coupon)
        missed = s < PHOENIX["coupon_barrier"] * 0.95
        if make is phoenix_plain:                       # no memory: a miss keeps the continuation
            assert np.array_equal(sol.post[state][missed & (s > PHOENIX["ki_barrier"] * 1.05), k],
                                  sol.pre[state][missed & (s > PHOENIX["ki_barrier"] * 1.05), k])


# --- DCN ------------------------------------------------------------------------------------

def _dcn(**overrides):
    from dcn_fixtures import DCN_A, FLAT, flat_env, make_dcn
    spot = overrides.pop("spot", DCN_A["initial_price"])
    return make_dcn(DCN_A, **overrides), flat_env(**FLAT, spot=spot)


def _dcn_nodes(product, env):
    times = build_dcn_grid_context(product, env).times
    picks = (1, 10, 100, 300)
    return tuple(float(0.5 * (times[i] + times[i + 1])) for i in picks if i + 1 < len(times))


@pytest.mark.parametrize("overrides, state", [
    ({}, "alive"),
    ({"direction": "seller"}, "alive"),
    ({"knocked_in_at_valuation": True}, "ki"),
])
def test_dcn_surface_valuation_readout_matches_price_on_the_same_layout(overrides, state):
    from quantark.asset.equity.product.option.dcn_option import DCNDirection
    if overrides.get("direction") == "seller":
        overrides = dict(overrides, direction=DCNDirection.SELLER)
    product, env = _dcn(**overrides)
    nodes = _dcn_nodes(product, env)
    sol = DCNPDEEngine(PDEParams()).solve_value_surface(product, env, extra_times=nodes)
    assert isinstance(sol, ValueSurfaceSolution)
    assert set(sol.pre) == {"alive", "ki"} and sol.state_at_valuation == state
    assert sol.t[-1] == float(build_dcn_grid_context(product, env).times[-1])
    for node in nodes:
        assert sol.t[sol.step_of[node]] == node
    reference = _with_nodes(DCNPDEEngine, nodes)(PDEParams()).price(product, env)
    read = _read(sol, sol.pre[state][:, 0], env)
    assert is_close(read, reference, rel_tol=1e-12, abs_tol=0.0), (read, reference)
    for node in nodes:                                    # off the daily dates pre == post
        j = sol.step_of[node]
        assert np.array_equal(sol.pre["alive"][:, j], sol.post["alive"][:, j])


def test_dcn_direction_sign_is_on_the_slabs():
    from quantark.asset.equity.product.option.dcn_option import DCNDirection
    buyer, env = _dcn()
    seller, _ = _dcn(direction=DCNDirection.SELLER)
    nodes = _dcn_nodes(buyer, env)
    b = DCNPDEEngine(PDEParams()).solve_value_surface(buyer, env, extra_times=nodes)
    s = DCNPDEEngine(PDEParams()).solve_value_surface(seller, env, extra_times=nodes)
    for side in ("pre", "post"):
        for state in ("alive", "ki"):
            assert np.array_equal(getattr(s, side)[state], -getattr(b, side)[state])


def test_dcn_events_split_pre_and_post_on_a_daily_date():
    product, env = _dcn()
    sol = DCNPDEEngine(PDEParams()).solve_value_surface(product, env, extra_times=_dcn_nodes(product, env))
    below = sol.s < product.ki_barrier * 0.98
    j = int(np.searchsorted(sol.t, float(build_dcn_grid_context(product, env).times[5])))
    assert np.array_equal(sol.post["alive"][below, j], sol.post["ki"][below, j])        # knocked in below
    assert not np.array_equal(sol.pre["alive"][below, j], sol.post["alive"][below, j])


def test_dcn_without_a_grid_raises_capability_error():
    from dcn_fixtures import DCN_A, FLAT, flat_env, make_dcn
    obs = datetime(2024, 12, 3)
    product = make_dcn(DCN_A, valuation_date=obs)
    env = replace_valuation(flat_env(**FLAT, spot=6300.0), obs)
    with pytest.raises(CapabilityError, match="no value surface"):
        DCNPDEEngine(PDEParams()).solve_value_surface(product, env, extra_times=())


def replace_valuation(env, when):
    from quantark.priceenv import PricingEnvironment
    return PricingEnvironment(spot_quote=env.spot_quote, vol_surface=env.vol_surface, rate_curve=env.rate_curve,
                              div_yield=env.div_yield, valuation_date=when,
                              day_count_convention=env.day_count_convention)


def test_a_default_dcn_march_captures_no_value_surface():
    product, env = _dcn()
    captures = march(prepare(DCNPDEEngine(PDEParams()), product, env, OutputRequest(Operation.PRICE))).captures
    assert "value_surface_pre" not in captures


# --- gridless autocallables ---------------------------------------------------------------

@pytest.mark.parametrize("cls, make, env, reason", [
    (SnowballPDESolver, expired_snowball, env_flat, "expired"),
    (PhoenixPDESolver, expired_phoenix, env_flat, "expired"),
    (SnowballPDESolver, immediate_ko_snowball, immediate_ko_env, "knocked out"),
])
def test_autocallables_without_a_grid_raise_capability_error(cls, make, env, reason):
    with pytest.raises(CapabilityError, match=reason):
        cls(PDEParams()).solve_value_surface(make(), env(), extra_times=())


# --- A9: the knock-in composite -----------------------------------------------------------

def _knock_in(observation, rebate=0.0, participation=1.0):
    kw = {}
    if observation == ObservationType.DISCRETE:
        kw["observation_dates"] = [k / 12.0 for k in range(1, 13)]
    return BarrierOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL, barrier=130.0,
                         barrier_type=BarrierType.UP_IN, observation_type=observation, rebate=rebate,
                         participation_rate=participation, **kw)


def _double_in():
    return DoubleBarrierOption(100.0, OptionType.CALL, 120.0, 80.0, DoubleBarrierType.KNOCK_IN, maturity=1.0)


def _composite_reference(cls, nodes):
    """``cls`` whose knock-out leg and vanilla part both carry ``nodes``: the composite on the surface's layouts."""

    class Reference(_with_nodes(cls, nodes)):
        def _vanilla_solver(self):
            return _with_nodes(EuropeanPDESolver, nodes)(self.params)

    return Reference


KNOCK_INS = {
    "discrete": (BarrierPDESolver, lambda: _knock_in(ObservationType.DISCRETE)),
    "continuous": (BarrierPDESolver, lambda: _knock_in(ObservationType.CONTINUOUS)),
    "continuous_rebate": (BarrierPDESolver, lambda: _knock_in(ObservationType.CONTINUOUS, 2.0, 0.8)),
    "discrete_rebate": (BarrierPDESolver, lambda: _knock_in(ObservationType.DISCRETE, 2.0, 0.8)),
    "double_in": (DoubleBarrierPDESolver, _double_in),
}


def _at_spot(sol, column, env):
    readout = PDEParams().readout
    return readout.price(column, env.spot, sol.layout), readout.delta_gamma(column, env.spot, sol.layout)


@pytest.mark.parametrize("name", sorted(KNOCK_INS))
def test_knock_in_composite_combines_to_the_price_on_the_same_layouts(name):
    cls, make = KNOCK_INS[name]
    product, env = make(), env_flat()
    sol = cls(PDEParams()).solve_value_surface(product, env, extra_times=NODES)
    assert isinstance(sol, CompositeValueSurface)
    assert len(sol.parts) == 2 and sol.ki_part == 0 and sol.state_at_valuation == "alive"
    for part in sol.parts:
        assert isinstance(part, ValueSurfaceSolution)
        for node in NODES:
            assert part.t[part.step_of[node]] == node
    reference = _composite_reference(cls, NODES)(PDEParams())
    prices, deltas, gammas = [], [], []
    for part in sol.parts:
        price, (delta, gamma) = _at_spot(part, part.pre["alive"][:, 0], env)
        prices.append(price)
        deltas.append(delta)
        gammas.append(gamma)
    assert sol.combine(prices, 0.0) == reference.price(product, env)
    greeks = reference.calculate_greeks(product, env)
    assert sol.combine(deltas, 0.0, derivative=True) == greeks["delta"]
    assert sol.combine(gammas, 0.0, derivative=True) == greeks["gamma"]
    # the knocked-in claim: the vanilla part scaled by the participation
    vanilla = _with_nodes(EuropeanPDESolver, NODES)(PDEParams()).price(reference.adapter._vanilla_product(product),
                                                                       env)
    pr = getattr(product, "participation_rate", None) if cls is BarrierPDESolver else None
    assert sol.knocked_in(prices[0]) == (vanilla if pr is None else pr * vanilla)


def test_combine_applies_the_rebate_constant_at_the_column_instant():
    product, env = _knock_in(ObservationType.CONTINUOUS, 2.0, 0.8), env_flat()
    solver = BarrierPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=NODES)
    zeros = [np.zeros(3), np.zeros(3)]
    t_pay = solver._terminal_payment_time(product, env)
    for t in (0.0, 0.3, 0.9):
        expected = solver._cashflow_value_at_time(env, 2.0, t, t_pay) * solver._multiplier(product)
        assert np.array_equal(sol.combine(zeros, t), np.full(3, expected))
        assert np.array_equal(sol.combine(zeros, t, derivative=True), np.zeros(3))
    ones = [np.ones(2), np.full(2, 0.5)]
    assert np.array_equal(sol.combine(ones, 0.3, derivative=True), 0.8 * np.ones(2) - 0.5)


def test_a_continuous_knock_out_leg_exposes_its_value_beyond_the_bound():
    product, env = _knock_in(ObservationType.CONTINUOUS, 2.0, 0.8), env_flat()
    solver = BarrierPDESolver(PDEParams())
    sol = solver.solve_value_surface(product, env, extra_times=NODES)
    assert sol.bounds[0] == ()                                # the vanilla has no hard bound
    (bound,) = sol.bounds[1]
    assert isinstance(bound, HardBound)
    leg = sol.parts[1]
    assert bound.side == "upper" and bound.level == pytest.approx(130.0) and leg.s[-1] == pytest.approx(130.0)
    assert np.array_equal(bound.values, leg.post["alive"][-1, :])
    t_pay = solver._terminal_payment_time(product, env)
    for k in (0, leg.step_of[0.3], len(leg.t) - 1):
        expected = solver._cashflow_value_at_time(env, 2.0, float(leg.t[k]), t_pay) * solver._multiplier(product)
        assert is_close(bound.values[k], expected, rel_tol=1e-12, abs_tol=0.0)


def test_a_discrete_knock_in_has_no_hard_bound():
    sol = BarrierPDESolver(PDEParams()).solve_value_surface(_knock_in(ObservationType.DISCRETE), env_flat(),
                                                            extra_times=NODES)
    assert sol.bounds == ((), ())


def test_composite_frozen_layouts_are_one_per_part():
    product, env = _knock_in(ObservationType.DISCRETE), env_flat()
    base = BarrierPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=NODES)
    again = BarrierPDESolver(PDEParams()).solve_value_surface(
        product, env, extra_times=NODES, frozen_layout=tuple(p.layout for p in base.parts))
    for a, b in zip(again.parts, base.parts):
        assert a.layout is b.layout
        assert np.array_equal(a.pre["alive"], b.pre["alive"]) and np.array_equal(a.post["alive"], b.post["alive"])
    with pytest.raises(ValidationError):
        BarrierPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=NODES,
                                                          frozen_layout=base.parts[0].layout)
    with pytest.raises(ValidationError):
        SnowballPDESolver(PDEParams()).solve_value_surface(snowball("discrete"), env, extra_times=NODES,
                                                           frozen_layout=(base.parts[0].layout,))


def _env_spot(spot):
    from golden.pde_bitwise.capture_book import env_with_spot
    return env_with_spot(env_flat(), spot)


@pytest.mark.parametrize("product, env, reason", [
    (lambda: _knock_in(ObservationType.CONTINUOUS), lambda: _env_spot(131.0), "knocked in"),
    (_double_in, lambda: _env_spot(121.0), "knocked in"),
    (lambda: _aged(_knock_in(ObservationType.CONTINUOUS)), env_flat, "expired"),
])
def test_knock_ins_without_a_composite_grid_raise_capability_error(product, env, reason):
    p = product()
    cls = DoubleBarrierPDESolver if isinstance(p, DoubleBarrierOption) else BarrierPDESolver
    with pytest.raises(CapabilityError, match=reason):
        cls(PDEParams()).solve_value_surface(p, env(), extra_times=())


def _aged(product):
    product.maturity = 0.0
    return product


# --- AC2: the feature leaves price and Greeks untouched -------------------------------------

def _all_families():
    out = dict(AUTOCALLABLES)
    out.update({f"knock_in_{k}": v for k, v in KNOCK_INS.items()})
    out["dcn"] = (DCNPDEEngine, None)
    return out


@pytest.mark.parametrize("family", sorted(_all_families()))
def test_price_and_greeks_after_a_surface_solve_are_byte_identical(family):
    cls, make = _all_families()[family]
    if make is None:
        product, env = _dcn()
        nodes = _dcn_nodes(product, env)
    else:
        product, env = make(), env_flat()
        nodes = _nodes_for(product, env)
    fresh_price = cls(PDEParams()).price(product, env)
    fresh_greeks = cls(PDEParams()).calculate_greeks(product, env)
    used = cls(PDEParams())
    used.solve_value_surface(product, env, extra_times=nodes)
    assert used.price(product, env) == fresh_price
    used2 = cls(PDEParams())
    used2.solve_value_surface(product, env, extra_times=nodes)
    assert used2.calculate_greeks(product, env) == fresh_greeks
    twice = cls(PDEParams())
    first = twice.price(product, env)
    twice.solve_value_surface(product, env, extra_times=nodes)
    assert twice.price(product, env) == first == fresh_price


def test_a_discrete_knock_in_alive_after_an_observation_is_the_knocked_in_claim_beyond_the_barrier():
    """combine(post parts) above the barrier at an observation is the knocked-in claim (the leg is knocked out
    there); combine(pre parts) is the continuation before it, below the knocked-in value."""
    product, env = _knock_in(ObservationType.DISCRETE, participation=0.8), env_flat()
    nodes = NODES + (0.5,)
    sol = BarrierPDESolver(PDEParams()).solve_value_surface(product, env, extra_times=nodes)
    vanilla, leg = sol.parts
    kv, kl = vanilla.step_of[0.5], leg.step_of[0.5]
    readout = PDEParams().readout
    for spot in (145.0, 160.0):
        post = [readout.price(vanilla.post["alive"][:, kv], spot, vanilla.layout),
                readout.price(leg.post["alive"][:, kl], spot, leg.layout)]
        pre = [readout.price(vanilla.pre["alive"][:, kv], spot, vanilla.layout),
               readout.price(leg.pre["alive"][:, kl], spot, leg.layout)]
        assert post[1] == 0.0
        assert sol.combine(post, 0.5) == sol.knocked_in(post[0])
        assert sol.combine(pre, 0.5) < sol.knocked_in(pre[0])
