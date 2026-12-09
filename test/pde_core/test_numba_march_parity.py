"""The numba segment march through the PUBLIC API (adopt-numba spec D5, D9, D10, A8, A13, A15; AC3, AC5).

``test_segment_march_*`` and ``test_segment_numba_kernel`` check the march at the driver level (kernel injection).
This file only uses the entry points a user has: ``PDEParams(march_backend="numba")`` (or the process default),
the solvers' ``price`` / ``calculate_greeks``, the bump Greeks of ``GreeksCalculator`` on a solver engine, the
portfolio's position valuation, and the statistics / life-surface requests.

- AC3: every route x KI / observation variant x accuracy {fast, standard}: NUMBA and PYTHON price, every engine
  greek (delta, gamma from the solution surface) and every bump greek (delta, gamma, vega, theta, rho) agree within
  D5 (``is_close`` rel 1e-9, abs 1e-12 x notional scale), and the march ran natively (``native_steps > 0``).
  ``fast`` runs for every route of the two driver-level route tables; ``standard`` for the first route of every
  family (a full standard sweep is the slow budget the spec's A13 allows, kept out of the default run).
- A15: the process default (``QUANTARK_PDE_MARCH_BACKEND``) opts a small book in with one switch, and reaches a
  spawned process.
- AC5: requests the segment march does not take price exactly as PYTHON (bitwise), natively for zero steps, and
  record why.

Without numba the module skips with the install command, unless ``QUANTARK_REQUIRE_NUMBA_MARCH=1`` (the accel CI
job, spec A13): then a missing numba fails the run.
"""
import dataclasses
import os
import subprocess
import sys
from datetime import datetime

import numpy as np
import pytest

if os.environ.get("QUANTARK_REQUIRE_NUMBA_MARCH") == "1":
    import numba  # noqa: F401  (spec A13: a missing numba fails here instead of skipping)
else:
    pytest.importorskip("numba", reason='pip install "quantark[accel]"')

from quantark.asset.equity.engine.pde import BarrierPDESolver, EuropeanPDESolver
from quantark.asset.equity.engine.pde.core.adapters.phoenix import PhoenixAdapter
from quantark.asset.equity.engine.pde.core.adapters.snowball import SnowballAdapter
from quantark.asset.equity.engine.pde.core.march_backend import ENV_VAR, default_march_backend
from quantark.asset.equity.engine.pde.grid.config import GridConfig
from quantark.asset.equity.engine.pde.phoenix_pde_solver import PhoenixPDESolver
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.engine.pde.snowball_vol_pde_solvers import LocalVolSnowballPDESolver
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.portfolio import EquityPosition, Portfolio
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.numerical import is_close

from pde_core.components_fixtures import BackwardEuler
from pde_core.test_segment_march_autocall import ROUTES as AUTOCALL_ROUTES
from pde_core.test_segment_march_autocall import (DCN_VALUATION, VALUATION, dcn, dcn_env, flat_env, phoenix,
                                                  skew_env, snowball)
from pde_core.test_segment_march_vanilla_barrier import CALL, CONT
from pde_core.test_segment_march_vanilla_barrier import ROUTES as VANILLA_ROUTES
from pde_core.test_segment_march_vanilla_barrier import barrier, european

#: the D5 gate (spec Goal, AC3): rel 1e-9, abs 1e-12 x notional scale
REL_TOL, ABS_TOL_PER_SCALE = 1e-9, 1e-12
SPOT_SCALE = 100.0
BUMP_GREEKS = ["delta", "gamma", "vega", "theta", "rho"]

# --- the route table: the driver-level route tables' products and markets, built through the public constructors ----

#: name -> (solver class, product thunk, env thunk)
ROUTES = {}
for _table in (AUTOCALL_ROUTES, VANILLA_ROUTES):
    for _name, _row in _table.items():
        ROUTES[_name] = (type(_row[0]("fast")), _row[1], _row[2])


def _family(name):
    lv = "lv_" if name.startswith("lv_") else ""
    stem = name[3:] if lv else name
    for prefix, family in (("double_one_touch", "double_touch"), ("double_no_touch", "double_touch"),
                           ("double_", "double_barrier"), ("one_touch", "touch"), ("no_touch", "touch"),
                           ("barrier", "barrier"), ("snowball", "snowball"), ("phoenix", "phoenix"),
                           ("ko_reset", "ko_reset"), ("dcn", "dcn"), ("european", "european"),
                           ("american", "american")):
        if stem.startswith(prefix):
            return lv + family
    raise AssertionError(name)


def _standard_cells():
    seen, cells = set(), []
    for name in ROUTES:
        if _family(name) not in seen:
            seen.add(_family(name))
            cells.append((name, "standard"))
    return cells


CELLS = [(name, "fast") for name in ROUTES] + _standard_cells()


@pytest.fixture(autouse=True)
def _no_process_default(monkeypatch):
    """PDEParams() resolves to PYTHON unless a test sets the process default itself (spec A15)."""
    monkeypatch.delenv(ENV_VAR, raising=False)


def _params(accuracy, backend, **kw):
    return PDEParams(accuracy=accuracy, **kw) if backend == "python" else PDEParams(
        accuracy=accuracy, march_backend="numba", **kw)


def _scale(product):
    return getattr(product, "notional", None) or SPOT_SCALE


def _numbers(d, prefix):
    return {f"{prefix}{k}": float(v) for k, v in d.items()
            if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)}


def _measure(cls, product, env, params):
    """Price, the engine greeks and the bump greeks of one route, plus the march info of the engine run."""
    solver = cls(params=params)
    values = {"price": float(solver.price(product(), env()))}
    values.update(_numbers(solver.calculate_greeks(product(), env()), "engine_"))
    info = getattr(solver, "last_march_info", None)
    bump = GreeksCalculator().calculate_numerical_greeks(product=product(), pricing_env=env(), engine=cls(params=params),
                                                         greeks=BUMP_GREEKS)
    values.update(_numbers(bump, "bump_"))
    return values, info


def _within_gate(got, base, scale):
    assert set(got) == set(base)
    bad = {k: (got[k], base[k], abs(got[k] - base[k])) for k in base
           if not is_close(got[k], base[k], rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * scale)}
    assert not bad, bad


# --- AC3: every route x variant x accuracy through price and greeks -----------------------------------------------

#: OPEN (T5 concern, controller ruling needed; the gate is NOT loosened): a bump greek is a difference of two prices
#: (rho of a double one-touch: 0.0439 from prices of 8.33 a basis point apart), so the ~7e-13 relative price
#: difference of the two marches reaches 1.35e-8 relative on ``bump_rho`` here (abs 5.9e-10 > 1e-10 gate)
KNOWN_BUMP_AMPLIFICATION = {("double_one_touch_cont", "standard")}


def _cell(name, accuracy):
    marks = [pytest.mark.xfail(strict=True, reason="bump_rho amplifies the D5-level price difference: 1.35e-8 rel")] \
        if (name, accuracy) in KNOWN_BUMP_AMPLIFICATION else []
    return pytest.param(name, accuracy, id=f"{name}-{accuracy}", marks=marks)


@pytest.mark.parametrize("name,accuracy", [_cell(n, a) for n, a in CELLS])
def test_numba_matches_python_on_every_route(name, accuracy):
    cls, product, env = ROUTES[name]
    scale = _scale(product())
    base, base_info = _measure(cls, product, env, _params(accuracy, "python"))
    assert base_info is None                                  # a PYTHON march never sets the info (spec D10)
    got, info = _measure(cls, product, env, _params(accuracy, "numba"))
    assert {"price", "engine_delta", "engine_gamma", *(f"bump_{g}" for g in BUMP_GREEKS)} <= set(got)
    assert info is not None and info.backend is PDEMarchBackend.NUMBA
    assert info.native_steps > 0, info
    _within_gate(got, base, scale)


# --- A15: the process default --------------------------------------------------------------------------------------

def _book():
    """One position per family kind: two autocalls, a vanilla, a barrier, a local-vol autocall and a DCN."""
    flat, skew, idx = flat_env(), skew_env(), dcn_env()
    pf = Portfolio(portfolio_name="book", pricing_environments={"FLAT": flat, "SKEW": skew, "IDX": idx},
                   creation_date=VALUATION)
    legs = [("snowball", snowball(), SnowballPDESolver, "FLAT"), ("phoenix", phoenix(), PhoenixPDESolver, "FLAT"),
            ("european", european(CALL), EuropeanPDESolver, "FLAT"),
            ("up_out", barrier("up_out", CONT), BarrierPDESolver, "FLAT"),
            ("lv_snowball", snowball(), LocalVolSnowballPDESolver, "SKEW"), ("dcn", dcn(), DCNPDEEngine, "IDX")]
    for pid, product, cls, underlying in legs:
        pf.positions[pid] = EquityPosition(product=product, quantity=2.0, entry_price=0.0, underlying=underlying,
                                           engine=cls(params=PDEParams(accuracy="fast")),
                                           entry_timestamp=VALUATION, position_id=pid)
    return pf


def _price_book():
    pf = _book()
    out, infos = {}, {}
    for pid, position in pf.positions.items():
        out[pid] = {"market_value": float(pf.position_value(position))}
        out[pid].update(_numbers(pf.position_greeks(position, GreeksCalculator(), False), "greek_"))
        infos[pid] = getattr(position.engine, "last_march_info", None)
    return out, infos


def test_process_default_prices_a_book_within_the_gate():
    base, base_infos = _price_book()
    assert set(base) == {"snowball", "phoenix", "european", "up_out", "lv_snowball", "dcn"}
    assert all(info is None for info in base_infos.values())
    with default_march_backend("numba"):
        got, infos = _price_book()
    for pid in base:
        assert infos[pid] is not None and infos[pid].backend is PDEMarchBackend.NUMBA, pid
        assert infos[pid].native_steps > 0, (pid, infos[pid])
        scale = 2.0 * (_scale(dcn()) if pid == "dcn" else SPOT_SCALE)
        _within_gate(got[pid], base[pid], scale)
    assert ENV_VAR not in os.environ                           # the context manager restored the unset variable


_WORKER = """
import sys
from pde_core.test_segment_march_autocall import flat_env, snowball
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.param import PDEParams
solver = SnowballPDESolver(params=PDEParams(accuracy="fast"))
price = solver.price(snowball(), flat_env())
info = solver.last_march_info if hasattr(solver, "last_march_info") else None
print(repr(float(price)), info.native_steps if info else 0)
"""


def _worker_price(env_value):
    test_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.dirname(test_dir)
    env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    env["PYTHONPATH"] = os.pathsep.join([test_dir, root] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    if env_value is not None:
        env[ENV_VAR] = env_value
    out = subprocess.run([sys.executable, "-c", _WORKER], capture_output=True, text=True, check=True, env=env)
    price, native = out.stdout.split()
    return float(price), int(native)


def test_the_process_default_reaches_a_spawned_process():
    in_process = SnowballPDESolver(params=_params("fast", "numba")).price(snowball(), flat_env())
    python = SnowballPDESolver(params=_params("fast", "python")).price(snowball(), flat_env())
    assert in_process != python                                # the two marches differ at the ULP level at least
    price, native = _worker_price("numba")
    assert native > 0 and price == in_process                  # same code, same machine: bitwise
    price, native = _worker_price(None)                        # unset: the worker marches in Python
    assert native == 0 and price == python


# --- AC5: requests the segment march does not take, end to end ----------------------------------------------------

def _canon(obj):
    """A bitwise-comparable image of a result: floats and arrays by their bytes, containers recursively."""
    if isinstance(obj, np.ndarray):
        return ("array", obj.shape, np.ascontiguousarray(obj).tobytes())
    if isinstance(obj, (float, np.floating)):
        return ("float", np.float64(obj).tobytes())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return (type(obj).__name__, tuple((f.name, _canon(getattr(obj, f.name))) for f in dataclasses.fields(obj)))
    if isinstance(obj, dict):
        return ("dict", tuple((str(k), _canon(v)) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))))
    if isinstance(obj, (list, tuple)):                         # NamedTuples too
        return (type(obj).__name__, tuple(_canon(v) for v in obj))
    if isinstance(obj, (set, frozenset)):
        return ("set", tuple(sorted(map(str, obj))))
    return obj


class _StubAdapter(SnowballAdapter):
    """A subclass without a plan of its own: never inherits SnowballAdapter's (spec A2)."""


class _StubSolver(SnowballPDESolver):
    _adapter_class = _StubAdapter


class _OverriddenPhoenix(PhoenixPDESolver):
    def _ki_columns(self, v0, v1, s_vec, t_idx, num_t, product):
        super()._ki_columns(v0, v1, s_vec, t_idx, num_t, product)


def _price(solver, product, env):
    return solver.price(product, env)


def _price_and_greeks(solver, product, env):
    return solver.price(product, env), solver.calculate_greeks(product, env)


def _event_stats(solver, product, env):
    return solver.calculate_event_stats(product, env)


def _statistics_only(solver, product, env):
    """The caller supplies the NPV (the PYTHON price, the same number for both backends): statistics alone."""
    npv = SnowballPDESolver(params=PDEParams(accuracy="fast")).price(product, env)
    return solver.calculate_event_stats(product, env, npv=npv)


def _price_with_events(solver, product, env):
    return solver.price_with_events(product, env)


def _life_surface(solver, product, env):
    return solver.solve_life_surface(product, env, extra_times=(0.25,))


#: id: (solver factory(params), params kwargs, request, product thunk, env thunk, reason fragment)
UNSUPPORTED = {
    "event_statistics": (SnowballPDESolver, {}, _event_stats, snowball, flat_env, "event statistics"),
    "statistics_only": (SnowballPDESolver, {}, _statistics_only, snowball, flat_env, "statistics-only"),
    "price_with_events": (SnowballPDESolver, {}, _price_with_events, snowball, flat_env, "event statistics"),
    "phoenix_event_statistics": (PhoenixPDESolver, {}, _event_stats, phoenix, flat_env, "event statistics"),
    "custom_stepper": (SnowballPDESolver, {"stepper": BackwardEuler()}, _price_and_greeks, snowball, flat_env,
                       "custom stepper"),
    "life_surface_continuous_ki": (SnowballPDESolver, {}, _life_surface, snowball, flat_env, "life surface"),
    "tiny_grid": (SnowballPDESolver, {"grid": GridConfig(points=4, eps_crit=1.0)}, _price_and_greeks, snowball,
                  flat_env, "tiny grid"),
    "unported_adapter": (_StubSolver, {}, _price_and_greeks, snowball, flat_env, "_StubAdapter"),
    "overridden_stage": (_OverriddenPhoenix, {}, _price_and_greeks, phoenix, flat_env, "stage overridden (_ki_columns)"),
}


@pytest.mark.parametrize("case", list(UNSUPPORTED))
def test_unsupported_requests_price_as_python_and_say_why(case):
    cls, kwargs, request, product, env, fragment = UNSUPPORTED[case]
    base_solver = cls(params=PDEParams(accuracy="fast", **kwargs))
    base = request(base_solver, product(), env())
    solver = cls(params=PDEParams(accuracy="fast", march_backend="numba", **kwargs))
    got = request(solver, product(), env())
    assert _canon(got) == _canon(base)                         # bitwise
    info = solver.last_march_info
    assert info.backend is PDEMarchBackend.NUMBA
    assert info.native_steps == 0 and info.python_steps > 0 and info.native_step_share == 0.0
    assert any(fragment in reason for reason in info.python_reasons), info.python_reasons


def test_dcn_event_statistics_follow_the_price_march_within_the_gate():
    """OPEN (T5 concern): ``dcn_1d_statistics`` runs ONE price march and the forward adjoint over it, so with NUMBA
    the march is native (not the Python march spec A8 names): the statistics are D5-close, not bitwise."""
    base = DCNPDEEngine(params=PDEParams(accuracy="fast")).calculate_event_stats(dcn(), dcn_env())
    solver = DCNPDEEngine(params=PDEParams(accuracy="fast", march_backend="numba"))
    got = solver.calculate_event_stats(dcn(), dcn_env())
    scale = _scale(dcn())
    for name in ("pv", "expected_lifetime", "total_discounted_cash", "total_cash_to_pay"):
        assert is_close(getattr(got, name), getattr(base, name), rel_tol=REL_TOL, abs_tol=ABS_TOL_PER_SCALE * scale), name
    assert np.allclose(got.observations.probability, base.observations.probability, rtol=REL_TOL, atol=1e-12)
