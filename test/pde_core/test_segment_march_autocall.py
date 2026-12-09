"""The segment march on the autocall family and the DCN (adopt-numba spec D2, D5-D10, D13, A2, A5, A6, A8; AC4, AC5).

Every test here runs the NumPy reference kernel (``march_segment_reference``) through ``march_segmented`` directly
(spec A6): no numba needed. On these banded routes the reference driver is BITWISE the Python march: prices and
engine greeks compare with ``==``, march states byte for byte. Unsupported requests march exactly as Python and
record why.
"""
from datetime import datetime

import os

import numpy as np
import pytest

from quantark.asset.equity.engine.pde.core import prepare as prepare_mod
from quantark.asset.equity.engine.pde.core.adapters.phoenix import PhoenixAdapter
from quantark.asset.equity.engine.pde.core.adapters.snowball import SnowballAdapter
from quantark.asset.equity.engine.pde.core.march import _march_python
from quantark.asset.equity.engine.pde.core.prepare import Operation, OutputRequest, prepare
from quantark.asset.equity.engine.pde.core.segment.driver import march_segmented
from quantark.asset.equity.engine.pde.core.segment.plan import Unsupported
from quantark.asset.equity.engine.pde.core.segment.reference import march_segment_reference
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.engine.pde.dcn_vol_pde_solvers import LocalVolDCNPDEEngine
from quantark.asset.equity.engine.pde.grid.config import GridConfig
from quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver import KOResetSnowballPDESolver
from quantark.asset.equity.engine.pde.ko_reset_vol_pde_solvers import LocalVolKOResetSnowballPDESolver
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
from quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers import LocalVolPhoenixPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.pde.snowball_vol_pde_solvers import HestonSnowballPDESolver, LocalVolSnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.dcn_option import DCNDirection, DCNOption
from quantark.asset.equity.product.option.dcn_schedule import build_dcn_schedule
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_helpers import create_ko_reset_snowball, create_standard_snowball
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.vol import GridVolSurface
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.day_counter import DayCountConvention
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.enum.option_enums import CouponPayType, ObservationType
from quantark.volmodels.heston import HestonParams

from pde_core.components_fixtures import BackwardEuler

# --- markets and products (after example/case_studies/native_pde_autocall/npa/routes.py) -------------------------

VALUATION = datetime(2026, 1, 5)
SPOT, VOL, RATE, DIV = 100.0, 0.22, 0.02, 0.03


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


def _daily(maturity, env):
    n = int(round(maturity * env.bus_days_in_year))
    return [k / env.bus_days_in_year for k in range(1, n + 1)]


def snowball(maturity=1.0, *, ki="continuous", reverse=False, env=None):
    kw = dict(num_observations=int(round(12 * maturity)))
    kw.update(dict(ko_barrier=97.0, ki_barrier=125.0, is_reverse=True) if reverse
              else dict(ko_barrier=103.0, ki_barrier=75.0))
    if ki == "daily":
        kw.update(ki_observation_type=ObservationType.DISCRETE, ki_continuous=False,
                  ki_observation_dates=_daily(maturity, env or flat_env()))
    return create_standard_snowball(SPOT, SPOT, maturity, **kw)


def phoenix(maturity=1.0, *, ki="continuous", pay=CouponPayType.INSTANT, memory=True, env=None):
    kw = dict(num_observations=int(round(12 * maturity)), memory_coupon=memory, coupon_rate=0.01,
              coupon_pay_type=pay, ko_barrier=103.0, ki_barrier=75.0, coupon_barrier=85.0)
    if ki == "daily":
        kw.update(ki_observation_type=ObservationType.DISCRETE, ki_continuous=False,
                  ki_observation_dates=_daily(maturity, env or flat_env()))
    return create_standard_phoenix(SPOT, SPOT, maturity, **kw)


def ko_reset(pre, post, *, ki):
    kw = dict(maturity_pre=pre, maturity_post=post, pre_ko_barrier=103.0, post_ko_barrier=95.0, ki_barrier=75.0)
    if ki == "continuous":
        kw.update(ki_continuous=True)
    return create_ko_reset_snowball(SPOT, SPOT, **kw)


DCN_START, DCN_VALUATION = datetime(2023, 1, 3), datetime(2024, 1, 15)


def dcn_env(grid=False):
    if grid:
        strikes = [3000.0, 4500.0, 6000.0, 7500.0, 9000.0]
        mats = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
        base = 0.184 + 0.05 * (6000.0 - np.array(strikes)) / 6000.0
        vol = GridVolSurface(strikes=strikes, maturities=mats, iv_grid=np.tile(base, (len(mats), 1)))
    else:
        vol = FlatVolSurface(volatility=0.184)
    return PricingEnvironment(spot_quote=SpotQuote(spot=6000.0), vol_surface=vol, rate_curve=FlatRateCurve(rate=0.0356),
                              div_yield=FlatDividendYield(div_yield=0.1406), valuation_date=DCN_VALUATION,
                              day_count_convention=DayCountConvention.ACT_365)


def dcn():
    schedule = build_dcn_schedule(
        calendar=create_calendar(CalendarType.CHINA_SSE), initial_date=DCN_START, valuation_date=DCN_VALUATION,
        maturity_date=datetime(2025, 1, 3), tenor_months=24, lock_months=3, ko_lock_months=3,
        coupon_settlement_offset=2, ko_settlement_offset=2, settlement_date=datetime(2025, 1, 7))
    return DCNOption(notional=1_000_000.0, initial_price=6000.0, coupon_barrier_ratio=0.80, ko_barrier_ratio=1.00,
                     ki_barrier_ratio=0.75, ki_put_strike_ratio=1.10, coupon_rate=0.12, ko_coupon_rate=0.12,
                     participation=1.0, coupon_counted_days=30, coupon_days_denom=360,
                     settlement_date=datetime(2025, 1, 7), direction=DCNDirection.BUYER, schedule=schedule,
                     knocked_in_at_valuation=False)


def _p(accuracy, **kw):
    return PDEParams(accuracy=accuracy, **kw)


# name: (solver factory, product thunk, env thunk)
ROUTES = {
    "snowball_cont": (lambda a: SnowballPDESolver(params=_p(a)), lambda: snowball(), flat_env),
    "snowball_daily": (lambda a: SnowballPDESolver(params=_p(a)), lambda: snowball(ki="daily"), flat_env),
    "snowball_reverse": (lambda a: SnowballPDESolver(params=_p(a)), lambda: snowball(reverse=True), flat_env),
    "phoenix_cont": (lambda a: PhoenixPDESolver(params=_p(a)), lambda: phoenix(), flat_env),
    "phoenix_daily": (lambda a: PhoenixPDESolver(params=_p(a)), lambda: phoenix(ki="daily"), flat_env),
    "phoenix_expiry": (lambda a: PhoenixPDESolver(params=_p(a)), lambda: phoenix(pay=CouponPayType.EXPIRY),
                       flat_env),
    "phoenix_no_memory": (lambda a: PhoenixPDESolver(params=_p(a)), lambda: phoenix(memory=False), flat_env),
    "phoenix_expiry_daily": (lambda a: PhoenixPDESolver(params=_p(a)),
                             lambda: phoenix(ki="daily", pay=CouponPayType.EXPIRY), flat_env),
    "ko_reset_daily": (lambda a: KOResetSnowballPDESolver(params=_p(a)), lambda: ko_reset(1.0, 1.0, ki="daily"),
                       flat_env),
    "ko_reset_staged_cont": (lambda a: KOResetSnowballPDESolver(params=_p(a)),
                             lambda: ko_reset(0.5, 1.0, ki="continuous"), flat_env),
    "ko_reset_staged_daily": (lambda a: KOResetSnowballPDESolver(params=_p(a)),
                              lambda: ko_reset(0.5, 1.0, ki="daily"), flat_env),
    "lv_snowball_cont": (lambda a: LocalVolSnowballPDESolver(params=_p(a)), lambda: snowball(), skew_env),
    "lv_snowball_daily": (lambda a: LocalVolSnowballPDESolver(params=_p(a)),
                          lambda: snowball(ki="daily", env=skew_env()), skew_env),
    "lv_phoenix_cont": (lambda a: LocalVolPhoenixPDESolver(params=_p(a)), lambda: phoenix(), skew_env),
    "lv_ko_reset_staged_cont": (lambda a: LocalVolKOResetSnowballPDESolver(params=_p(a)),
                                lambda: ko_reset(0.5, 1.0, ki="continuous"), skew_env),
    "dcn": (lambda a: DCNPDEEngine(_p(a)), dcn, dcn_env),
    "lv_dcn": (lambda a: LocalVolDCNPDEEngine(params=_p(a)), dcn, lambda: dcn_env(grid=True)),
}
CELLS = [(name, "fast") for name in ROUTES] + [(name, "standard") for name in
                                                ("snowball_cont", "phoenix_expiry", "ko_reset_staged_cont")]

#: The routes whose knock-in is monitored continuously. Their value group solves the barrier as a knock-in interface
#: of the step (spec 2026-12-08 pde-1d-continuous-ki-interface), which no segment op expresses: under NUMBA they march
#: in Python, bitwise the PYTHON march, and say so.
INTERFACE_ROUTES = frozenset({"snowball_cont", "snowball_reverse", "phoenix_cont", "phoenix_expiry",
                              "phoenix_no_memory", "ko_reset_staged_cont", "lv_snowball_cont", "lv_phoenix_cont",
                              "lv_ko_reset_staged_cont"})
INTERFACE_REASON = "group 'value' carries a continuous knock-in interface"


@pytest.fixture
def segmented(monkeypatch):
    """Every march of the block goes through the segment driver with the reference kernel (spec A6)."""
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=march_segment_reference))


def _price_and_greeks(solver, product, env):
    out = {"price": solver.price(product, env)}
    info = getattr(solver, "last_march_info", None)
    for k, v in solver.calculate_greeks(product, env).items():
        if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[k] = float(v)
    return out, info


def _bits(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    return a.view(np.uint64)


def _same_result(r1, r2):
    assert set(r1.states) == set(r2.states)
    for name in r1.states:
        assert np.array_equal(_bits(r1.states[name]), _bits(r2.states[name])), name
    assert set(r1.captures) == set(r2.captures)
    for key, value in r1.captures.items():
        other = r2.captures[key]
        if isinstance(value, dict):
            for name in value:
                assert np.array_equal(_bits(value[name]), _bits(other[name])), (key, name)
        else:
            for x, y in zip(value, other):
                assert np.array_equal(_bits(x), _bits(y)), key


def _march_both(make_solver, product, env, request):
    """``(python result, segmented result, segmented solver)`` for the same problem, prepared twice."""
    p_py = prepare(make_solver(), product, env, request)
    solver = make_solver()
    p_seg = prepare(solver, product, env, request)
    with prepare_mod.market_scope(p_py.solver, p_py.env, p_py.market_fps):
        r_py = _march_python(p_py)
    with prepare_mod.market_scope(p_seg.solver, p_seg.env, p_seg.market_fps):
        r_seg = march_segmented(p_seg, kernel=march_segment_reference)
    return r_py, r_seg, solver


# --- AC4: the reference driver is bitwise the Python march on every planned route ------------------------------------

@pytest.mark.parametrize("name,accuracy", CELLS)
def test_reference_segment_march_is_bitwise_python(name, accuracy, monkeypatch):
    make, product, env = ROUTES[name]
    base, _ = _price_and_greeks(make(accuracy), product(), env())
    monkeypatch.setattr(prepare_mod, "march", lambda p: march_segmented(p, kernel=march_segment_reference))
    got, info = _price_and_greeks(make(accuracy), product(), env())
    assert got == base
    assert info is not None and info.backend is PDEMarchBackend.NUMBA
    if name in INTERFACE_ROUTES:
        assert info.native_steps == 0 and info.python_reasons == (INTERFACE_REASON,), info
        return
    assert info.native_steps > 0, info
    assert info.python_steps >= 1                       # the valuation column always runs the Python step
    assert info.native_step_share == info.native_steps / (info.native_steps + info.python_steps)


def _synthetic_inputs(ops, n_x=6, n_t=3):
    """SegmentInputs of two surfaces with no group (the ops alone) on a tiny column."""
    from quantark.asset.equity.engine.pde.core.segment.plan import OpTable, SegmentInputs
    a = np.zeros((n_x, n_t))
    b = np.zeros((n_x, n_t))
    table = OpTable(n_t - 1, n_x)
    for op in ops:
        op = dict(op)
        if "row" in op:
            op["row"] = table.row(op["row"], key=len(table._rows))
        table.add(1, **op)
    arrays = table.arrays()
    z = np.zeros((0, n_x))
    return a, b, SegmentInputs(
        n_x=n_x, n_t=n_t, surfaces=(a, b), surf_ptrs=np.zeros(2, dtype=np.uint64),
        group_offsets=np.zeros(1, dtype=np.int64), group_members=np.zeros(0, dtype=np.int64),
        group_one_d=np.zeros(0, dtype=np.uint8), group_lu=np.zeros(0, dtype=np.uint8), coef_l=z, coef_c=z, coef_u=z,
        set_idx=np.zeros(n_t - 1, dtype=np.int64), set_key=np.zeros(0, dtype=np.int64),
        dt=np.ones(n_t - 1), theta=np.zeros((0, n_t - 1)), step_sets=(None,) * (n_t - 1), groups=(), **arrays)


def test_reference_kernel_op_semantics():
    from quantark.asset.equity.engine.pde.core.segment import plan as plan_mod
    profile = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    obstacle = np.array([9.0, -1.0, 9.0, -1.0, 9.0, -1.0])
    a, b, inp = _synthetic_inputs([
        dict(kind=plan_mod.COPY_RANGE, dst=0, src=1, lo=0, hi=2),
        dict(kind=plan_mod.FP_CORRECT, dst=0, src=1, lo=3, row=profile, val=0.5),
        dict(kind=plan_mod.SET_RANGE, dst=1, lo=4, hi=6, val=7.0),
        dict(kind=plan_mod.MAX_COLUMN, dst=1, row=obstacle),
    ])
    a[:, 1] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b[:, 1] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    want_a = a[:, 1].copy()
    want_a[0:2] = b[0:2, 1]
    want_a = want_a + profile * ((b[3, 1] - want_a[3]) / 0.5)
    want_b = b[:, 1].copy()
    want_b[4:6] = 7.0
    want_b = np.maximum(want_b, obstacle)
    assert march_segment_reference(inp, 1, 1) == 0
    assert np.array_equal(_bits(a[:, 1]), _bits(want_a)) and np.array_equal(_bits(b[:, 1]), _bits(want_b))
    assert not a[:, [0, 2]].any() and not b[:, [0, 2]].any()       # only column j is touched


def test_reference_kernel_add_zero_clears_signed_zeros():
    from quantark.asset.equity.engine.pde.core.segment import plan as plan_mod
    a, _, inp = _synthetic_inputs([dict(kind=plan_mod.ADD_ZERO, dst=0)])
    a[:, 1] = -0.0
    march_segment_reference(inp, 1, 1)
    assert not np.signbit(a[:, 1]).any()


# --- AC5: unsupported requests march exactly as Python and say why ------------------------------------------------

def _unsupported(info, fragment):
    assert info.native_steps == 0 and info.python_steps > 0
    assert any(fragment in r for r in info.python_reasons), info.python_reasons


def test_event_statistics_march_in_python():
    r_py, r_seg, solver = _march_both(lambda: SnowballPDESolver(params=_p("fast")), snowball(), flat_env(),
                                      OutputRequest(Operation.EVENT_STATS, event_stats=True))
    _same_result(r_py, r_seg)
    _unsupported(solver.last_march_info, "event statistics")


def test_statistics_only_heston_2d_march_in_python():
    heston = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5)
    make = lambda: HestonSnowballPDESolver(heston, params=_p("fast"), statistics="flat_vol_surrogate")
    request = OutputRequest(Operation.EVENT_STATS, price=False, event_stats=True, external_pv=1.0)
    r_py, r_seg, solver = _march_both(make, snowball(), flat_env(), request)
    _same_result(r_py, r_seg)
    _unsupported(solver.last_march_info, "statistics-only")
    plan = prepare(make(), snowball(), flat_env(), request).adapter.segment_plan(None)
    assert isinstance(plan, Unsupported) and "Heston2DSnowballAdapter" in plan.reason    # 2D: out of scope (A3)


def test_custom_stepper_marches_in_python(segmented):
    base = SnowballPDESolver(params=PDEParams(accuracy="fast", stepper=BackwardEuler())).price(snowball(), flat_env())
    solver = SnowballPDESolver(params=PDEParams(accuracy="fast", stepper=BackwardEuler()))
    assert solver.price(snowball(), flat_env()) == base
    _unsupported(solver.last_march_info, "custom stepper")


def test_life_surface_with_continuous_knock_in_marches_in_python():
    request = OutputRequest(Operation.LIFE_SURFACE, life_surface=True)
    r_py, r_seg, solver = _march_both(lambda: SnowballPDESolver(params=_p("fast")), snowball(), flat_env(), request)
    _same_result(r_py, r_seg)
    _unsupported(solver.last_march_info, "knock-in interface")


def test_life_surface_without_a_continuous_stage_is_segmented_bitwise():
    request = OutputRequest(Operation.LIFE_SURFACE, life_surface=True)
    r_py, r_seg, solver = _march_both(lambda: SnowballPDESolver(params=_p("fast")), snowball(ki="daily"),
                                      flat_env(), request)
    _same_result(r_py, r_seg)
    assert "branch" in r_seg.captures and solver.last_march_info.native_steps > 0


@pytest.mark.parametrize("name", ["snowball_daily", "phoenix_expiry_daily", "ko_reset_staged_daily", "dcn"])
def test_value_surface_is_segmented_bitwise(name):
    make, product, env = ROUTES[name]
    p = product()
    request = OutputRequest(Operation.VALUE_SURFACE, value_surface=True, extra_times=(0.25,))
    r_py, r_seg, solver = _march_both(lambda: make("fast"), p, env(), request)
    _same_result(r_py, r_seg)
    assert "value_surface_pre" in r_seg.captures and solver.last_march_info.native_steps > 0


def test_tiny_grid_marches_in_python(segmented):
    params = lambda: PDEParams(grid=GridConfig(points=4, eps_crit=1.0))
    # discretely monitored: a continuous knock-in needs 3 interior nodes for its interface (ValidationError)
    base = SnowballPDESolver(params=params()).price(snowball(ki="daily"), flat_env())
    solver = SnowballPDESolver(params=params())
    assert solver.price(snowball(ki="daily"), flat_env()) == base
    _unsupported(solver.last_march_info, "tiny grid")


class _StubAdapter(SnowballAdapter):
    """A subclass without a plan of its own: never inherits SnowballAdapter's (spec A2)."""


class _StubSolver(SnowballPDESolver):
    _adapter_class = _StubAdapter


def test_stub_adapter_subclass_marches_in_python(segmented):
    base = SnowballPDESolver(params=_p("fast")).price(snowball(ki="daily"), flat_env())
    solver = _StubSolver(params=_p("fast"))
    assert type(solver.adapter) is _StubAdapter
    assert type(solver.adapter).segment_plan is SnowballAdapter.segment_plan     # inherited, yet never applied
    assert solver.price(snowball(ki="daily"), flat_env()) == base
    _unsupported(solver.last_march_info, "_StubAdapter")


class _OverriddenPhoenix(PhoenixPDESolver):
    def _ki_columns(self, v0, v1, s_vec, t_idx, num_t, product):
        super()._ki_columns(v0, v1, s_vec, t_idx, num_t, product)


def test_overridden_stage_method_marches_in_python(segmented):
    base = PhoenixPDESolver(params=_p("fast")).price(phoenix(ki="daily"), flat_env())
    solver = _OverriddenPhoenix(params=_p("fast"))
    assert type(solver.adapter) is PhoenixAdapter
    assert solver.price(phoenix(ki="daily"), flat_env()) == base
    _unsupported(solver.last_march_info, "stage overridden (_ki_columns)")


def test_an_unknown_capture_runs_every_step_in_python(monkeypatch):
    real = SnowballAdapter.terminal

    def terminal(self, prepared, states, captures):
        real(self, prepared, states, captures)
        captures["something_new"] = np.zeros(1)
    monkeypatch.setattr(SnowballAdapter, "terminal", terminal)
    r_py, r_seg, solver = _march_both(lambda: SnowballPDESolver(params=_p("fast")), snowball(ki="daily"),
                                      flat_env(), OutputRequest(Operation.PRICE))
    for name in r_py.states:
        assert np.array_equal(_bits(r_py.states[name]), _bits(r_seg.states[name]))
    _unsupported(solver.last_march_info, "something_new")


def test_base_adapter_has_no_plan():
    from quantark.asset.equity.engine.pde import EuropeanPDESolver
    from quantark.asset.equity.engine.pde.core.adapters.base import FamilyAdapter
    adapter = FamilyAdapter(EuropeanPDESolver(params=_p("fast")))
    plan = adapter.segment_plan(None)
    assert isinstance(plan, Unsupported) and "no segment plan" in plan.reason


# --- the NUMBA backend marches segments through the public solver (the numba kernel since T4) ----------------------

def test_numba_backend_marches_segments():
    if os.environ.get("QUANTARK_REQUIRE_NUMBA_MARCH") != "1":     # spec A13: the accel job fails, never skips
        pytest.importorskip("numba", reason='pip install "quantark[accel]"')
    solver = SnowballPDESolver(params=PDEParams(accuracy="fast", march_backend="numba"))
    solver.price(snowball(ki="daily"), flat_env())       # a continuous knock-in marches in Python (INTERFACE_ROUTES)
    info = solver.last_march_info
    assert info.backend is PDEMarchBackend.NUMBA and info.native_steps > 0
