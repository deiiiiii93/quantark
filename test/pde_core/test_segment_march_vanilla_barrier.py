"""The segment march on the vanilla and barrier families (adopt-numba spec D5, D6, D8, A2, A9, A14; AC4, AC5).

Every test here runs the NumPy reference kernel (``march_segment_reference``) through ``march_segmented`` directly
(spec A6): no numba needed. The local-vol routes march BANDED groups: there the reference driver is BITWISE the
Python march. The flat-vol routes march SPARSE_LU groups, which the segment march solves on the banded system (D8):
there price and every engine greek match the Python march within the D5 gate (``is_close`` rel 1e-9, abs 1e-12 x
notional scale), never exactly. Unsupported adapters and overridden solver stages march exactly as Python and record
why (A2).
"""
from datetime import datetime

import numpy as np
import pytest
from scipy.linalg import LinAlgError

from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, DoubleBarrierPDESolver,
                                              DoubleOneTouchPDESolver, EuropeanPDESolver, OneTouchPDESolver)
from quantark.asset.equity.engine.pde.barrier_vol_pde_solvers import LocalVolBarrierPDESolver
from quantark.asset.equity.engine.pde.core import prepare as prepare_mod
from quantark.asset.equity.engine.pde.core.adapters.american import AmericanAdapter
from quantark.asset.equity.engine.pde.core.adapters.barrier import BarrierAdapter
from quantark.asset.equity.engine.pde.core.adapters.european import EuropeanAdapter
from quantark.asset.equity.engine.pde.core.march import _march_python
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare
from quantark.asset.equity.engine.pde.core.segment import plan as plan_mod
from quantark.asset.equity.engine.pde.core.segment.driver import march_segmented
from quantark.asset.equity.engine.pde.core.segment.plan import Unsupported
from quantark.asset.equity.engine.pde.core.segment.reference import march_segment_reference
from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import (AmericanOption, BarrierOption, DoubleBarrierOption,
                                                  DoubleOneTouchOption, EuropeanVanillaOption, OneTouchOption)
from quantark.asset.equity.settlement import SettlementConvention, SettlementLagUnit
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.vol import GridVolSurface
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import Calendar
from quantark.util.enum import BarrierType, DoubleBarrierType, ObservationType, OptionType
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.enum.option_enums import BarrierDirection, TouchType
from quantark.util.exceptions import NumericalError
from quantark.util.numerical import is_close

# --- markets and products ------------------------------------------------------------------------------------------

VALUATION = datetime(2026, 1, 5)
SPOT, VOL, RATE, DIV = 100.0, 0.22, 0.02, 0.03
#: the D5 gate (spec Goal, AC3): rel 1e-9, abs 1e-12 x notional scale (spot x contract multiplier)
REL_TOL, ABS_TOL_PER_SCALE = 1e-9, 1e-12
NOTIONAL_SCALE = SPOT
CONT, DISC = ObservationType.CONTINUOUS, ObservationType.DISCRETE
MONTHLY = [k / 12.0 for k in range(1, 13)]


def flat_env():
    return PricingEnvironment(spot_quote=SpotQuote(spot=SPOT), vol_surface=FlatVolSurface(volatility=VOL),
                              rate_curve=FlatRateCurve(rate=RATE), div_yield=FlatDividendYield(div_yield=DIV),
                              valuation_date=VALUATION)


def skew_env():
    strikes = [50.0, 70.0, 85.0, 100.0, 115.0, 130.0, 160.0]
    mats = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    base = VOL + 0.10 * (100.0 - np.array(strikes)) / 100.0
    surface = GridVolSurface(strikes=strikes, maturities=mats, iv_grid=np.tile(base, (len(mats), 1)))
    return PricingEnvironment(spot_quote=SpotQuote(spot=SPOT), vol_surface=surface,
                              rate_curve=FlatRateCurve(rate=RATE), div_yield=FlatDividendYield(div_yield=DIV),
                              valuation_date=VALUATION)


def european(kind):
    return EuropeanVanillaOption(strike=100.0, option_type=kind, maturity=1.0)


def american(kind):
    return AmericanOption(100.0, kind, maturity=1.0)


_CALENDAR = Calendar()


def american_dated(kind):
    """Date-based exercise (a business-day settlement lag): exercisable at its date nodes only, where the obstacle is
    the projection stage, one MAX_COLUMN op. Continuous exercise solves each step's LCP in Python (below)."""
    conv = SettlementConvention(lag=2, lag_unit=SettlementLagUnit.BUSINESS_DAYS, calendar=_CALENDAR)
    return AmericanOption(strike=100.0, option_type=kind, exercise_date=datetime(2026, 12, 15),
                          settlement_convention=conv)


def dated_env():
    env = flat_env()
    env.calendar = _CALENDAR
    return env


_BARRIERS = {"up_out": (BarrierType.UP_OUT, 130.0, OptionType.CALL),
             "up_in": (BarrierType.UP_IN, 125.0, OptionType.CALL),
             "down_out": (BarrierType.DOWN_OUT, 80.0, OptionType.PUT),
             "down_in": (BarrierType.DOWN_IN, 85.0, OptionType.PUT)}


def barrier(kind, observation, rebate=0.0):
    btype, level, option = _BARRIERS[kind]
    kw = {"observation_dates": MONTHLY} if observation is DISC else {}
    return BarrierOption(strike=100.0, maturity=1.0, option_type=option, barrier=level, barrier_type=btype,
                         rebate=rebate, observation_type=observation, **kw)


def double_barrier(kind, observation, rebate=0.0):
    kw = {"observation_dates": MONTHLY} if observation is DISC else {}
    return DoubleBarrierOption(100.0, OptionType.CALL, 125.0, 80.0, kind, maturity=1.0, rebate=rebate,
                               observation_type=observation, **kw)


def one_touch(touch, observation, at_hit=True):
    kw = {"observation_dates": MONTHLY} if observation is DISC else {}
    direction, level = ((BarrierDirection.UP, 115.0) if touch is TouchType.ONE_TOUCH
                        else (BarrierDirection.DOWN, 85.0))
    return OneTouchOption(barrier=level, barrier_direction=direction, maturity=1.0, rebate=10.0,
                          payment_at_hit=at_hit, touch_type=touch, observation_type=observation, **kw)


def double_one_touch(touch, observation):
    kw = {"observation_dates": MONTHLY} if observation is DISC else {}
    return DoubleOneTouchOption(upper_barrier=118.0, lower_barrier=84.0, maturity=1.0, rebate=10.0,
                                payment_at_hit=True, touch_type=touch, observation_type=observation, **kw)


def _p(accuracy):
    return PDEParams(accuracy=accuracy)


_BSM = flat_env
_LV = skew_env
CALL, PUT = OptionType.CALL, OptionType.PUT
DKO, DKI = DoubleBarrierType.KNOCK_OUT, DoubleBarrierType.KNOCK_IN
OT, NT, DOT, DNT = TouchType.ONE_TOUCH, TouchType.NO_TOUCH, TouchType.DOUBLE_ONE_TOUCH, TouchType.DOUBLE_NO_TOUCH

# name: (solver factory, product thunk, env thunk, banded): banded routes are bitwise, the others D5-close
ROUTES = {
    "european_call": (lambda a: EuropeanPDESolver(_p(a)), lambda: european(CALL), _BSM, False),
    "european_put": (lambda a: EuropeanPDESolver(_p(a)), lambda: european(PUT), _BSM, False),
    "lv_european_call": (lambda a: LocalVolPDESolver(_p(a)), lambda: european(CALL), _LV, True),
    "lv_european_put": (lambda a: LocalVolPDESolver(_p(a)), lambda: european(PUT), _LV, True),
    "american_call": (lambda a: AmericanPDESolver(_p(a)), lambda: american(CALL), _BSM, False),
    "american_put": (lambda a: AmericanPDESolver(_p(a)), lambda: american(PUT), _BSM, False),
    "american_call_dated": (lambda a: AmericanPDESolver(_p(a)), lambda: american_dated(CALL), dated_env, False),
    "american_put_dated": (lambda a: AmericanPDESolver(_p(a)), lambda: american_dated(PUT), dated_env, False),
    "barrier_up_out_cont": (lambda a: BarrierPDESolver(_p(a)), lambda: barrier("up_out", CONT), _BSM, False),
    "barrier_down_out_cont_rebate": (lambda a: BarrierPDESolver(_p(a)),
                                     lambda: barrier("down_out", CONT, rebate=3.0), _BSM, False),
    "barrier_up_in_cont": (lambda a: BarrierPDESolver(_p(a)), lambda: barrier("up_in", CONT), _BSM, False),
    "barrier_down_in_cont_rebate": (lambda a: BarrierPDESolver(_p(a)),
                                    lambda: barrier("down_in", CONT, rebate=2.0), _BSM, False),
    "barrier_up_out_disc_rebate": (lambda a: BarrierPDESolver(_p(a)),
                                   lambda: barrier("up_out", DISC, rebate=3.0), _BSM, False),
    "barrier_down_out_disc": (lambda a: BarrierPDESolver(_p(a)), lambda: barrier("down_out", DISC), _BSM, False),
    "barrier_up_in_disc": (lambda a: BarrierPDESolver(_p(a)), lambda: barrier("up_in", DISC), _BSM, False),
    "barrier_down_in_disc_rebate": (lambda a: BarrierPDESolver(_p(a)),
                                    lambda: barrier("down_in", DISC, rebate=2.0), _BSM, False),
    "lv_barrier_up_out_cont_rebate": (lambda a: LocalVolBarrierPDESolver(_p(a)),
                                      lambda: barrier("up_out", CONT, rebate=3.0), _LV, True),
    "lv_barrier_down_in_cont": (lambda a: LocalVolBarrierPDESolver(_p(a)), lambda: barrier("down_in", CONT),
                                _LV, True),
    "lv_barrier_down_out_disc": (lambda a: LocalVolBarrierPDESolver(_p(a)), lambda: barrier("down_out", DISC),
                                 _LV, True),
    "lv_barrier_up_in_disc_rebate": (lambda a: LocalVolBarrierPDESolver(_p(a)),
                                     lambda: barrier("up_in", DISC, rebate=3.0), _LV, True),
    "double_ko_cont": (lambda a: DoubleBarrierPDESolver(_p(a)), lambda: double_barrier(DKO, CONT), _BSM, False),
    "double_ki_cont_rebate": (lambda a: DoubleBarrierPDESolver(_p(a)), lambda: double_barrier(DKI, CONT, 2.0),
                              _BSM, False),
    "double_ko_disc_rebate": (lambda a: DoubleBarrierPDESolver(_p(a)), lambda: double_barrier(DKO, DISC, 2.0),
                              _BSM, False),
    "double_ki_disc": (lambda a: DoubleBarrierPDESolver(_p(a)), lambda: double_barrier(DKI, DISC), _BSM, False),
    "one_touch_cont": (lambda a: OneTouchPDESolver(_p(a)), lambda: one_touch(OT, CONT), _BSM, False),
    "no_touch_cont": (lambda a: OneTouchPDESolver(_p(a)), lambda: one_touch(NT, CONT), _BSM, False),
    "one_touch_disc_at_expiry": (lambda a: OneTouchPDESolver(_p(a)), lambda: one_touch(OT, DISC, at_hit=False),
                                 _BSM, False),
    "no_touch_disc": (lambda a: OneTouchPDESolver(_p(a)), lambda: one_touch(NT, DISC), _BSM, False),
    "double_one_touch_cont": (lambda a: DoubleOneTouchPDESolver(_p(a)), lambda: double_one_touch(DOT, CONT),
                              _BSM, False),
    "double_no_touch_cont": (lambda a: DoubleOneTouchPDESolver(_p(a)), lambda: double_one_touch(DNT, CONT),
                             _BSM, False),
    "double_one_touch_disc": (lambda a: DoubleOneTouchPDESolver(_p(a)), lambda: double_one_touch(DOT, DISC),
                              _BSM, False),
    "double_no_touch_disc": (lambda a: DoubleOneTouchPDESolver(_p(a)), lambda: double_one_touch(DNT, DISC),
                             _BSM, False),
}
#: continuous American exercise solves each step's LCP in Python: no native step (test_continuous_american_...)
CONTINUOUS_AMERICAN = ("american_call", "american_put")
CELLS = [(name, "fast") for name in ROUTES if name not in CONTINUOUS_AMERICAN] + [
    (name, "standard") for name in ("european_call", "american_put_dated", "barrier_down_in_cont_rebate",
                                                 "lv_barrier_up_out_cont_rebate")]
#: the op kinds a plain step of each family carries (the after-solve stage the plan stands in for)
PLAIN_OPS = {"european": set(), "american": {plan_mod.MAX_COLUMN}}


def _price_and_greeks(solver, product, env):
    out = {"price": solver.price(product, env)}
    for k, v in solver.calculate_greeks(product, env).items():
        if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[k] = float(v)
    return out


class _Recorder:
    """Every march of the block through the segment driver with the reference kernel (spec A6); per march the
    adapter, its ``MarchInfo`` and the op kinds the kernel met; per kernel call the ``group_lu`` flags."""

    def __init__(self):
        self.marches, self.lu_flags = [], set()

    def __call__(self, prepared):
        kinds = set()

        def kernel(inp, j_hi, j_lo):
            kinds.update(int(k) for k in inp.op_kind[inp.op_offsets[j_lo]:inp.op_offsets[j_hi + 1]])
            self.lu_flags.update(int(f) for f in inp.group_lu)
            return march_segment_reference(inp, j_hi, j_lo)

        result = march_segmented(prepared, kernel=kernel)
        self.marches.append((type(prepared.adapter).__name__, prepared.solver.last_march_info, kinds))
        return result


@pytest.fixture
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(prepare_mod, "march", rec)
    return rec


def _gate(got, base, *, banded):
    assert set(got) == set(base)
    if banded:
        assert got == base
        return
    bad = {k: (got[k], base[k], abs(got[k] - base[k])) for k in base
           if not is_close(got[k], base[k], rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * NOTIONAL_SCALE)}
    assert not bad, bad


# --- AC4: bitwise on the banded local-vol routes, D5 on the sparse-LU routes; native steps on every march -----------

@pytest.mark.parametrize("name,accuracy", CELLS)
def test_reference_segment_march_matches_python(name, accuracy, monkeypatch):
    make, product, env, banded = ROUTES[name]
    base = _price_and_greeks(make(accuracy), product(), env())
    rec = _Recorder()
    monkeypatch.setattr(prepare_mod, "march", rec)
    got = _price_and_greeks(make(accuracy), product(), env())
    _gate(got, base, banded=banded)
    assert rec.marches
    for adapter, info, _ in rec.marches:
        assert info is not None and info.backend is PDEMarchBackend.NUMBA, adapter
        assert info.native_steps > 0, (adapter, info)
        assert info.native_step_share == info.native_steps / (info.native_steps + info.python_steps)
    # the sparse-LU groups go through the banded system (D8) and say so (A9)
    assert rec.lu_flags == ({0} if banded else {1})


@pytest.mark.parametrize("name", ["barrier_up_in_cont", "lv_barrier_down_in_cont", "double_ki_cont_rebate",
                                  "barrier_up_in_disc"])
def test_both_parts_of_a_knock_in_march_natively(name, recorder):
    make, product, env, _ = ROUTES[name]
    make("fast").price(product(), env())
    adapters = {adapter for adapter, _, _ in recorder.marches}
    assert len(adapters) == 2 and any("European" in a for a in adapters), adapters
    assert all(info.native_steps > 0 for _, info, _ in recorder.marches)


@pytest.mark.parametrize("name,kinds", [
    ("european_call", set()), ("lv_european_put", set()), ("american_put_dated", {plan_mod.MAX_COLUMN}),
    ("barrier_up_out_cont", {plan_mod.SET_RANGE}), ("lv_barrier_up_out_cont_rebate", {plan_mod.SET_RANGE}),
    ("barrier_down_out_disc", set()), ("double_ko_cont", {plan_mod.SET_RANGE}),
    ("one_touch_cont", {plan_mod.SET_RANGE}), ("double_no_touch_cont", {plan_mod.SET_RANGE}),
    ("double_one_touch_disc", set()),
])
def test_plain_steps_carry_the_family_stage_as_ops(name, kinds, recorder):
    make, product, env, _ = ROUTES[name]
    make("fast").price(product(), env())
    (_, info, met), = recorder.marches
    assert met == kinds and info.native_steps > 0


@pytest.mark.parametrize("name", ["barrier_down_out_disc", "lv_barrier_down_out_disc", "no_touch_disc",
                                  "double_ko_disc_rebate"])
def test_discrete_observation_steps_run_in_python(name, recorder):
    make, product, env, _ = ROUTES[name]
    make("fast").price(product(), env())
    (_, info, _), = recorder.marches
    assert any("discrete observation" in r for r in info.python_reasons), info.python_reasons
    # the eleven monthly observations strictly inside the life, plus the valuation column
    assert info.python_steps == 12, info


def _bound(name):
    make, product, env, _ = ROUTES[name]
    p = prepare(make("fast"), product(), env(), OutputRequest(Operation.PRICE))
    plan = p.adapter.segment_plan(p)
    states = p.adapter.allocate(p)
    with prepare_mod.market_scope(p.solver, p.env, p.market_fps):
        p.adapter.terminal(p, states, {})
        return p, states, plan.bind(p, states)


def _ops_only_inputs(surface, ops):
    """SegmentInputs of one surface and no group: the reference kernel applies the ops alone."""
    from quantark.asset.equity.engine.pde.core.segment.plan import SegmentInputs
    n_x, n_t = surface.shape
    z = np.zeros((0, n_x))
    return SegmentInputs(
        n_x=n_x, n_t=n_t, surfaces=(surface,), surf_ptrs=np.zeros(1, dtype=np.uint64),
        group_offsets=np.zeros(1, dtype=np.int64), group_members=np.zeros(0, dtype=np.int64),
        group_one_d=np.zeros(0, dtype=np.uint8), group_lu=np.zeros(0, dtype=np.uint8), coef_l=z, coef_c=z, coef_u=z,
        set_idx=np.zeros(n_t - 1, dtype=np.int64), set_key=np.zeros(0, dtype=np.int64), dt=np.ones(n_t - 1),
        theta=np.zeros((0, n_t - 1)), step_sets=(None,) * (n_t - 1), groups=(), **ops.arrays())


@pytest.mark.parametrize("name", ["american_put_dated", "american_call_dated", "barrier_up_out_cont",
                                  "barrier_down_out_cont_rebate", "lv_barrier_up_out_cont_rebate",
                                  "barrier_up_out_disc_rebate", "double_ko_cont", "double_ko_disc_rebate",
                                  "one_touch_cont", "no_touch_cont", "no_touch_disc", "double_one_touch_cont",
                                  "double_no_touch_cont", "european_put"])
def test_plain_step_ops_reproduce_the_python_stage(name):
    """On arbitrary columns the ops of every plain step are bitwise the adapter's own after-solve stage (a continuous
    barrier's edge row already carries the breach value, so the march alone cannot tell a wrong SET_RANGE value)."""
    p, states, bound = _bound(name)
    py = np.random.default_rng(7).normal(10.0, 5.0, size=states["value"].shape)
    seg, original = py.copy(), py.copy()
    plain = np.flatnonzero(bound.plain)
    with prepare_mod.market_scope(p.solver, p.env, p.market_fps):
        for j in plain:
            p.adapter.after_solve(p, p.groups[0], {"value": py}, int(j))
            p.adapter.step_events(p, {"value": py}, {}, int(j))
    inp = _ops_only_inputs(seg, bound.ops)
    for j in plain:
        march_segment_reference(inp, int(j), int(j))
    assert np.array_equal(_bits(py), _bits(seg))
    # the stage acts on a plain step exactly where the plan states ops (a schedule's plain steps: nowhere)
    assert (not np.array_equal(py, original)) == (bound.ops.arrays()["op_kind"].size > 0)


def test_american_obstacle_steps_follow_the_exercise_timings():
    """Every eligible step j > 0 carries one MAX_COLUMN whose row is the Python stage's own obstacle."""
    p, _, bound = _bound("american_put_dated")
    assert not p.solver._exercise_timings.eligible.all()      # the date nodes only
    arrays = bound.ops.arrays()
    timings = p.solver._exercise_timings
    s = p.layout.spatial.s
    for j in np.flatnonzero(bound.plain):
        lo, hi = arrays["op_offsets"][j], arrays["op_offsets"][j + 1]
        if not timings.eligible[j]:
            assert hi == lo
            continue
        assert hi - lo == 1 and arrays["op_kind"][lo] == plan_mod.MAX_COLUMN
        want = np.maximum(100.0 - s, 0.0) * 1.0 * timings.delay_dfs[j]
        assert np.array_equal(arrays["ops_rows"][arrays["op_row"][lo]], want)


# --- value surfaces ------------------------------------------------------------------------------------------------

def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _march_both(make_solver, product, env, request):
    p_py = prepare(make_solver(), product, env, request)
    solver = make_solver()
    p_seg = prepare(solver, product, env, request)
    with prepare_mod.market_scope(p_py.solver, p_py.env, p_py.market_fps):
        r_py = _march_python(p_py)
    with prepare_mod.market_scope(p_seg.solver, p_seg.env, p_seg.market_fps):
        r_seg = march_segmented(p_seg, kernel=march_segment_reference)
    return r_py, r_seg, solver


def _same_result(r1, r2):
    assert set(r1.states) == set(r2.states) and set(r1.captures) == set(r2.captures)
    for name in r1.states:
        assert np.array_equal(_bits(r1.states[name]), _bits(r2.states[name])), name
    for key, value in r1.captures.items():
        for name in value:
            assert np.array_equal(_bits(value[name]), _bits(r2.captures[key][name])), (key, name)


VS = OutputRequest(Operation.VALUE_SURFACE, value_surface=True, extra_times=(0.3,))


@pytest.mark.parametrize("name", ["lv_european_call", "lv_barrier_down_out_disc"])
def test_value_surface_is_segmented_bitwise_on_banded_routes(name):
    make, product, env, _ = ROUTES[name]
    r_py, r_seg, solver = _march_both(lambda: make("fast"), product(), env(), VS)
    _same_result(r_py, r_seg)
    assert "value_surface_pre" in r_seg.captures and solver.last_march_info.native_steps > 0


def test_american_value_surface_is_segmented_within_the_gate():
    make, product, env, _ = ROUTES["american_put_dated"]
    r_py, r_seg, solver = _march_both(lambda: make("fast"), product(), env(), VS)
    assert set(r_py.captures) == set(r_seg.captures)
    np.testing.assert_allclose(r_seg.states["value"], r_py.states["value"], rtol=REL_TOL,
                               atol=ABS_TOL_PER_SCALE * NOTIONAL_SCALE)
    assert solver.last_march_info.native_steps > 0


def test_continuous_barrier_value_surface_marches_in_python():
    """A continuous barrier's stage SETs the breached nodes after the solve: the pre-event capture precedes it, so
    the plan does not claim the value surface and the march runs in Python, bitwise, with the reason."""
    make, product, env, _ = ROUTES["lv_barrier_up_out_cont_rebate"]
    r_py, r_seg, solver = _march_both(lambda: make("fast"), product(), env(), VS)
    _same_result(r_py, r_seg)
    info = solver.last_march_info
    assert info.native_steps == 0 and any("value surface" in r for r in info.python_reasons), info


@pytest.mark.parametrize("name", CONTINUOUS_AMERICAN)
def test_continuous_american_exercise_steps_march_in_python(name):
    """Every eligible step j > 0 solves its exercise LCP (AmericanAdapter.after_solve), which no kernel op stands in
    for: the segment march runs them in Python, says why, and is the Python march bitwise (price and value surface)."""
    make, product, env, _ = ROUTES[name]
    for request in (OutputRequest(Operation.PRICE), VS):
        r_py, r_seg, solver = _march_both(lambda: make("fast"), product(), env(), request)
        _same_result(r_py, r_seg)
        info = solver.last_march_info
        assert info.native_steps == 0, info
        assert any("exercise LCP" in r for r in info.python_reasons), info.python_reasons


# --- A2: exact allowlist; anything else marches exactly as Python and says why -------------------------------------

def _unsupported(info, fragment):
    assert info.native_steps == 0 and info.python_steps > 0
    assert any(fragment in r for r in info.python_reasons), info.python_reasons


class _OverriddenAmerican(AmericanPDESolver):
    def _apply_step_modifications(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env):
        super()._apply_step_modifications(grid, x_vec, s_vec, t_idx, tau, product, pricing_env)


class _OverriddenBarrier(BarrierPDESolver):
    def _apply_step_modifications(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env):
        super()._apply_step_modifications(grid, x_vec, s_vec, t_idx, tau, product, pricing_env)


class _OverriddenEuropean(EuropeanPDESolver):
    def _apply_step_modifications(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env):
        super()._apply_step_modifications(grid, x_vec, s_vec, t_idx, tau, product, pricing_env)


class _OverriddenEuropeanRows(EuropeanPDESolver):
    def set_boundary_conditions(self, grid, x_vec, s_vec, t_idx, tau, product, pricing_env):
        super().set_boundary_conditions(grid, x_vec, s_vec, t_idx, tau, product, pricing_env)


class _OverriddenOneTouchEvent(OneTouchPDESolver):
    def _apply_discrete_event_at(self, grid, t_idx, x_vec, s_vec, event, *, nodal):
        super()._apply_discrete_event_at(grid, t_idx, x_vec, s_vec, event, nodal=nodal)


class _StubAmericanAdapter(AmericanAdapter):
    """A subclass without a plan of its own: never inherits AmericanAdapter's (spec A2)."""


class _StubAmerican(AmericanPDESolver):
    _adapter_class = _StubAmericanAdapter


class _StubBarrierAdapter(BarrierAdapter):
    """A subclass without a plan of its own: never inherits BarrierAdapter's (spec A2)."""


class _StubBarrier(BarrierPDESolver):
    _adapter_class = _StubBarrierAdapter


class _StubEuropeanAdapter(EuropeanAdapter):
    pass


class _StubEuropean(EuropeanPDESolver):
    _adapter_class = _StubEuropeanAdapter


@pytest.mark.parametrize("cls,base_cls,route,fragment", [
    (_OverriddenAmerican, AmericanPDESolver, "american_put", "stage overridden (_apply_step_modifications)"),
    (_OverriddenBarrier, BarrierPDESolver, "barrier_up_out_cont", "stage overridden (_apply_step_modifications)"),
    (_OverriddenEuropean, EuropeanPDESolver, "european_call", "stage overridden (_apply_step_modifications)"),
    (_OverriddenEuropeanRows, EuropeanPDESolver, "european_call", "stage overridden (set_boundary_conditions)"),
    (_OverriddenOneTouchEvent, OneTouchPDESolver, "one_touch_cont", "stage overridden (_apply_discrete_event_at)"),
    (_StubAmerican, AmericanPDESolver, "american_put", "_StubAmericanAdapter: no segment plan"),
    (_StubBarrier, BarrierPDESolver, "barrier_up_out_disc_rebate", "_StubBarrierAdapter: no segment plan"),
    (_StubEuropean, EuropeanPDESolver, "european_put", "_StubEuropeanAdapter: no segment plan"),
])
def test_overridden_or_unplanned_marches_in_python_bitwise(cls, base_cls, route, fragment, recorder):
    _, product, env, _ = ROUTES[route]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prepare_mod, "march", _march_python)
        base = _price_and_greeks(base_cls(_p("fast")), product(), env())
    solver = cls(_p("fast"))
    assert _price_and_greeks(solver, product(), env()) == base
    _unsupported(solver.last_march_info, fragment)


def test_inherited_plans_never_apply():
    """``LocalVolBarrierAdapter`` and ``LocalVolEuropeanAdapter`` opt in explicitly; a plan checks the exact type."""
    for solver_cls, route in ((_StubBarrier, "barrier_up_out_cont"), (_StubAmerican, "american_put")):
        _, product, env, _ = ROUTES[route]
        p = prepare(solver_cls(_p("fast")), product(), env(), OutputRequest(Operation.PRICE))
        assert isinstance(p.adapter.segment_plan(p), Unsupported)


# --- A9: a singular pivot raises what the group's own backend raises ------------------------------------------------

def _singular_inputs(backend):
    """One group on a 5-node column whose implicit diagonal is exactly zero (``1 - theta dt c = 0``)."""
    from types import SimpleNamespace

    from quantark.asset.equity.engine.pde.core.backends import FactorizationCache
    from quantark.asset.equity.engine.pde.core.groups import VALUE, ColumnGroup
    from quantark.asset.equity.engine.pde.core.segment.plan import OpTable, SegmentInputs

    n_x, n_t = 5, 3
    l, u = np.zeros(n_x), np.zeros(n_x)
    c = np.full(n_x, 2.0)                                   # theta = 0.5, dt = 1: 1 - 0.5 * 1 * 2 = 0
    step = SimpleNamespace(index=0, l=l, c=c, u=u, factorizations=FactorizationCache())
    group = ColumnGroup("value", ("value",), backend, VALUE)
    a = np.ones((n_x, n_t))
    table = OpTable(n_t - 1, n_x)
    stencil = np.stack([l])
    return a, step, SegmentInputs(
        n_x=n_x, n_t=n_t, surfaces=(a,), surf_ptrs=np.zeros(1, dtype=np.uint64),
        group_offsets=np.array([0, 1], dtype=np.int64), group_members=np.array([0], dtype=np.int64),
        group_one_d=np.zeros(1, dtype=np.uint8),
        group_lu=np.array([backend.name == "SPARSE_LU"], dtype=np.uint8),
        coef_l=stencil, coef_c=np.stack([c]), coef_u=np.stack([u]),
        set_idx=np.zeros(n_t - 1, dtype=np.int64), set_key=np.zeros(1, dtype=np.int64),
        dt=np.ones(n_t - 1), theta=np.full((1, n_t - 1), 0.5), step_sets=(step,) * (n_t - 1), groups=(group,),
        **table.arrays())


def test_a_singular_sparse_lu_group_raises_the_sparse_lu_error():
    from quantark.asset.equity.engine.pde.core.backends import operator_matrix, sparse_lu_factor
    from quantark.asset.equity.engine.pde.core.groups import Backend

    _, step, inp = _singular_inputs(Backend.SPARSE_LU)
    with pytest.raises(NumericalError) as default:
        sparse_lu_factor(operator_matrix(step.l, step.c, step.u, inp.n_x), 1.0, 0.5)
    with pytest.raises(NumericalError) as segmented:
        march_segment_reference(inp, 1, 1)
    assert str(segmented.value) == str(default.value)


def test_a_singular_banded_group_raises_linalg_error():
    from quantark.asset.equity.engine.pde.core.groups import Backend

    _, _, inp = _singular_inputs(Backend.BANDED)
    with pytest.raises(LinAlgError, match="singular matrix"):
        march_segment_reference(inp, 1, 1)
