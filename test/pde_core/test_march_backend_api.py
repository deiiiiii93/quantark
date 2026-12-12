"""The march-backend switch (adopt-numba spec D1-D4, D10-D12, A1, A4, A7, A10; AC1, AC2).

Default numbers, evidence and every identity a default ``PDEParams`` feeds stay exactly as at base; NUMBA is opt-in
per params or per process, and asking for it without numba names the extra.
"""
import subprocess
import sys

import pytest

from quantark.asset.equity.engine.pde.core import march_backend as mb
from quantark.asset.equity.engine.pde.route_applicability import check_route_applicability
from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.execution.scenario_grid.fingerprint import _digest
from quantark.intraday.context import value_tree
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import ValidationError

# value_tree digests of default-built PDEParams, computed at base 0a6d9d8b BEFORE the field existed (spec A1):
# a saved scenario grid's terms / spec fingerprints embed exactly these trees
BASE_PINS = (
    ({}, "b1f77a6de86d8c8fe9aee733f8a0a5779fe0ccb3a7b272cc0c0bf8ce63d60d13"),
    ({"accuracy": "fast"}, "e02a9c873b406672fc93ed82c8e649be51b588a58088ab197bdf60aee82f7abf"),
    ({"accuracy": "high", "cache_enabled": False}, "1fe0c70d110a844a9407c8d990ba13abc9c7112d68b2776cd954a58453ba50a6"),
)
BASE_EVIDENCE_KEYS = ['accuracy', 'bump_config', 'bump_size', 'bus_days_in_year', 'cache_enabled',
                      'continuous_steps_per_year', 'continuous_term_structure', 'event_projection', 'stepper']


def _env():
    from datetime import datetime
    return PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),
                              rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.03),
                              valuation_date=datetime(2026, 1, 5))


def _snowball():
    return create_standard_snowball(100.0, 100.0, 1.0, num_observations=12, ko_barrier=103.0, ki_barrier=75.0)


@pytest.fixture
def numba_present(monkeypatch):
    monkeypatch.setattr(mb, "numba_available", lambda: True)


@pytest.fixture
def numba_absent(monkeypatch):
    monkeypatch.setattr(mb, "numba_available", lambda: False)


# --- AC1: defaults unchanged --------------------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs,pin", BASE_PINS)
def test_default_params_identity_tree_is_the_base_tree(kwargs, pin):
    assert _digest(value_tree(PDEParams(**kwargs))) == pin


@pytest.mark.parametrize("kwargs,_pin", BASE_PINS)
def test_default_params_evidence_keys_are_the_base_keys(kwargs, _pin):
    assert sorted(PDEParams(**kwargs).evidence()) == BASE_EVIDENCE_KEYS


def test_explicit_python_keeps_the_base_identity_tree_and_evidence():
    # PYTHON is not the field default (None): its tree differs, but evidence (certificates) reads the resolution
    p = PDEParams(march_backend=PDEMarchBackend.PYTHON)
    assert sorted(p.evidence()) == BASE_EVIDENCE_KEYS


def test_numba_params_identity_and_evidence_differ(numba_present):
    p = PDEParams(march_backend="numba")
    assert _digest(value_tree(p)) != BASE_PINS[0][1]
    assert p.evidence()["march_backend"] == "numba"


def test_process_default_numba_shows_in_evidence(numba_present):
    with mb.default_march_backend("numba"):
        assert PDEParams().evidence()["march_backend"] == "numba"
    assert "march_backend" not in PDEParams().evidence()


def test_python_march_never_imports_the_segment_package():
    code = ("import sys\n"
            "from datetime import datetime\n"
            "from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver\n"
            "from quantark.asset.equity.param import PDEParams\n"
            "from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball\n"
            "from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote\n"
            "from quantark.priceenv import PricingEnvironment\n"
            "env = PricingEnvironment(spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),"
            " rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.03),"
            " valuation_date=datetime(2026, 1, 5))\n"
            "sb = create_standard_snowball(100.0, 100.0, 1.0, num_observations=12, ko_barrier=103.0, ki_barrier=75.0)\n"
            "SnowballPDESolver(params=PDEParams(accuracy='fast')).price(sb, env)\n"
            "print('quantark.asset.equity.engine.pde.core.segment' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False"


# --- AC2: the switch ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["numba", "NUMBA", PDEMarchBackend.NUMBA])
def test_numba_values_coerce(value, numba_present):
    assert PDEParams(march_backend=value).march_backend is PDEMarchBackend.NUMBA


def test_python_string_coerces():
    assert PDEParams(march_backend="python").march_backend is PDEMarchBackend.PYTHON


@pytest.mark.parametrize("value", ["cpp", 3, ""])
def test_bad_backend_raises(value):
    with pytest.raises(ValidationError, match="march_backend"):
        PDEParams(march_backend=value)


def test_numba_without_numba_names_the_extra(numba_absent):
    with pytest.raises(ValidationError, match=r"quantark\[accel\]"):
        PDEParams(march_backend="numba")
    with pytest.raises(ValidationError, match=r"quantark\[accel\]"):
        mb.set_default_march_backend("numba")
    PDEParams(march_backend="python")       # PYTHON never needs numba


def test_process_default_context_manager_restores(numba_present):
    assert mb.get_default_march_backend() is PDEMarchBackend.PYTHON
    with mb.default_march_backend(PDEMarchBackend.NUMBA):
        assert mb.resolve(PDEParams()) is PDEMarchBackend.NUMBA
        assert mb.resolve(PDEParams(march_backend="python")) is PDEMarchBackend.PYTHON
        with pytest.raises(RuntimeError):
            with mb.default_march_backend("python"):
                raise RuntimeError
        assert mb.get_default_march_backend() is PDEMarchBackend.NUMBA
    assert mb.get_default_march_backend() is PDEMarchBackend.PYTHON


def test_two_d_route_rejects_an_explicit_numba(numba_present):
    with pytest.raises(ValidationError, match="march_backend"):
        check_route_applicability(PDEParams(march_backend="numba"), "2D")
    check_route_applicability(PDEParams(march_backend="python"), "2D")
    check_route_applicability(PDEParams(), "2D")


def test_two_d_route_never_takes_the_process_default(numba_present):
    class Adapter2D:
        route = "2D"
    with mb.default_march_backend("numba"):
        assert mb.resolve(PDEParams(), Adapter2D()) is PDEMarchBackend.PYTHON


def test_numba_request_reaches_the_segment_entry_and_records_its_march(monkeypatch, numba_present):
    from quantark.asset.equity.engine.pde.core import march as march_mod
    from quantark.asset.equity.engine.pde.core.segment import driver

    from quantark.asset.equity.engine.pde.core.segment.reference import march_segment_reference

    seen = []
    real = driver.march_segmented

    def spy(prepared, **kw):
        # the dispatch is what is under test: march with the NumPy reference kernel, so this runs without numba
        # (numba_present only fakes the availability check; the main CI jobs install no numba)
        seen.append(prepared.march_backend)
        return real(prepared, kernel=kw.get("kernel") or march_segment_reference)
    monkeypatch.setattr(driver, "march_segmented", spy)
    base = SnowballPDESolver(params=PDEParams(accuracy="fast")).price(_snowball(), _env())
    solver = SnowballPDESolver(params=PDEParams(accuracy="fast", march_backend="numba"))
    numba = solver.price(_snowball(), _env())
    assert seen and set(seen) == {PDEMarchBackend.NUMBA}
    info = solver.last_march_info
    assert info.backend is PDEMarchBackend.NUMBA
    assert info.native_steps + info.python_steps > 0
    assert 0.0 <= info.native_step_share <= 1.0
    # T1: the segment entry marches the exact Python body; T2+ replace it within the D5 gate
    if info.native_steps == 0:
        assert numba == base
    assert march_mod._march_python is not None


def test_unpickled_numba_params_without_numba_fail_at_the_march(monkeypatch, numba_present):
    import pickle
    # a round trip of an object this test built (not untrusted data): unpickling skips __post_init__ (spec A7)
    params = pickle.loads(pickle.dumps(PDEParams(accuracy="fast", march_backend="numba")))
    monkeypatch.setattr(mb, "numba_available", lambda: False)
    with pytest.raises(ValidationError, match=r"quantark\[accel\]"):
        SnowballPDESolver(params=params).price(_snowball(), _env())


# --- A15 (owner): the process default is QUANTARK_PDE_MARCH_BACKEND, inherited by worker processes ---------------

def test_process_default_reaches_a_worker_process(numba_present, monkeypatch):
    monkeypatch.delenv(mb.ENV_VAR, raising=False)
    code = ("from quantark.asset.equity.engine.pde.core.march_backend import get_default_march_backend\n"
            "print(get_default_march_backend().value)\n")
    with mb.default_march_backend("numba"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "numba"
    assert mb.ENV_VAR not in __import__("os").environ          # restored: it was unset before


def test_exported_variable_is_the_process_default(numba_present, monkeypatch):
    monkeypatch.setenv(mb.ENV_VAR, "NUMBA")
    assert mb.resolve(PDEParams()) is PDEMarchBackend.NUMBA
    monkeypatch.setenv(mb.ENV_VAR, "python")
    assert mb.resolve(PDEParams()) is PDEMarchBackend.PYTHON


def test_a_bad_exported_value_raises(monkeypatch):
    monkeypatch.setenv(mb.ENV_VAR, "cpp")
    with pytest.raises(ValidationError, match=mb.ENV_VAR):
        mb.get_default_march_backend()


def test_context_manager_restores_a_previously_exported_value(numba_present, monkeypatch):
    monkeypatch.setenv(mb.ENV_VAR, "python")
    with mb.default_march_backend("numba"):
        assert __import__("os").environ[mb.ENV_VAR] == "numba"
    assert __import__("os").environ[mb.ENV_VAR] == "python"


# --- CP1 fixes: every identity walker honours the resolved backend (spec A1, D4, A15) ------------------------------

# computed at base 0a6d9d8b (before the field existed) with QUANTARK_PDE_MARCH_BACKEND unset
BASE_ENGINE_FP = {"standard": "3468adff8de23aefd84a5615b8f2510a", "fast": "3b5ca0a25fa6998c2732c9fd52a56a67"}
BASE_CANONICAL_FP = {"standard": "34be5d45745907d8d585c27c95106e1a1c3fb1261d3516ec7aff185e3eddcb6b",
                     "fast": "1575bdf702e64059950bd69cfb6d61b733d998398381f51d5e0dca6b491e2bab"}
BASE_SPEC_FP_FAST = "f8187d2c662a0fd16d608ca161d61999f49c6221aa0114a0cb4e71a4329fe22f"


def _engine_fp(params):
    from quantark.backtest.replay import AutocallableEngineConfig
    from quantark.backtest.simulation.pricing.repricing import engine_fingerprint
    from quantark.util.enum.engine_enums import EngineType
    return engine_fingerprint(AutocallableEngineConfig(pricing_engine_type=EngineType.PDE, pde_params=params),
                              None, None)


def _canonical_fp(params):
    from quantark.execution.cache.fingerprint import fingerprint
    return fingerprint(params)


def _spec_fp(params, **kw):
    from execution.scenario_grid_helpers import _spec, sse_calendar, sse_sessions
    from quantark.execution.scenario_grid.fingerprint import spec_fingerprint
    return spec_fingerprint(_spec(sse_sessions(sse_calendar()), pde_params=params, **kw))


def _ids(params):
    return _engine_fp(params), _canonical_fp(params), _digest(value_tree(params))


@pytest.mark.parametrize("accuracy", ["standard", "fast"])
def test_default_backtest_and_cache_fingerprints_are_the_base_ones(accuracy):
    p = PDEParams(accuracy=accuracy)
    assert _engine_fp(p) == BASE_ENGINE_FP[accuracy]
    assert _canonical_fp(p) == BASE_CANONICAL_FP[accuracy]
    assert "march_backend" not in repr(p)


def test_default_scenario_grid_spec_fingerprint_is_the_base_one():
    # the default march adds nothing to the spec; the base fingerprint was taken before the gate sampled pre-event
    # closes by default (2026-12-12), so it is the spec gated without them, and the new default moves it
    from quantark.execution.scenario_grid import GridGate
    assert _spec_fp(PDEParams(accuracy="fast"), gate=GridGate(sample_pre_event_closes=False)) == BASE_SPEC_FP_FAST
    assert _spec_fp(PDEParams(accuracy="fast")) != BASE_SPEC_FP_FAST


def test_explicit_python_has_the_default_identities():
    assert _ids(PDEParams(march_backend="python")) == _ids(PDEParams())


def test_explicit_numba_moves_every_identity(numba_present):
    ids = _ids(PDEParams(march_backend="numba"))
    assert all(a != b for a, b in zip(ids, _ids(PDEParams())))


def test_process_default_numba_moves_every_identity(numba_present):
    base = _ids(PDEParams())
    with mb.default_march_backend("numba"):
        moved = _ids(PDEParams())
        assert moved == _ids(PDEParams(march_backend="numba"))   # the same march, the same identity
    assert all(a != b for a, b in zip(moved, base))
    assert _ids(PDEParams()) == base


def test_numba_params_inside_vol_model_options_move_the_backtest_fingerprint(numba_present):
    from quantark.backtest.replay import AutocallableEngineConfig
    from quantark.backtest.simulation.pricing.repricing import engine_fingerprint
    from quantark.util.enum.engine_enums import EngineType

    def fp(params):
        return engine_fingerprint(AutocallableEngineConfig(
            pricing_engine_type=EngineType.QUADRATURE, vol_model_engine_options={"pde_params": params}), None, None)
    assert fp(PDEParams(march_backend="numba")) != fp(PDEParams())
    assert fp(PDEParams(march_backend="python")) == fp(PDEParams())


def test_a_local_vol_pde_replay_takes_the_process_default_marker(numba_present):
    # a vol-model PDE (local vol) marches the 1D core whatever pricing_engine_type says (final review)
    from quantark.backtest.replay import AutocallableEngineConfig
    from quantark.backtest.simulation.pricing.repricing import engine_fingerprint
    from quantark.util.enum.engine_enums import EngineType

    cfg = AutocallableEngineConfig(pricing_engine_type=EngineType.QUADRATURE, vol_model="localvol", vol_source="surface",
                                   vol_model_solver="pde")
    base = engine_fingerprint(cfg, None, None)
    with mb.default_march_backend("numba"):
        assert engine_fingerprint(cfg, None, None) != base
    mc = AutocallableEngineConfig(pricing_engine_type=EngineType.QUADRATURE, vol_model="localvol", vol_source="surface",
                                  vol_model_solver="mc")
    mc_base = engine_fingerprint(mc, None, None)
    with mb.default_march_backend("numba"):
        assert engine_fingerprint(mc, None, None) == mc_base       # no PDE march: no marker


def test_two_d_evidence_never_shows_the_process_default(numba_present):
    with mb.default_march_backend("numba"):
        assert "march_backend" not in PDEParams().evidence(route="2D")
        assert PDEParams().evidence()["march_backend"] == "numba"


def test_a_solver_subclass_outside_the_library_gets_no_plan():
    # a hook the stage methods delegate to (no identity check sees it) must not reach a pre-written row (spec A2)
    from quantark.asset.equity.engine.pde.core.adapters.snowball import SnowballAdapter
    from quantark.asset.equity.engine.pde.core.segment.plan import Unsupported, exact_plan

    class Hooked(SnowballPDESolver):
        def _boundary_rows_v0(self, *args, **kwargs):
            return super()._boundary_rows_v0(*args, **kwargs)

    adapter = SnowballAdapter.__new__(SnowballAdapter)
    adapter.solver = Hooked(PDEParams(accuracy="fast"))
    refused = exact_plan(adapter, SnowballAdapter, SnowballPDESolver)
    assert isinstance(refused, Unsupported) and "outside the library" in refused.reason
    adapter.solver = SnowballPDESolver(PDEParams(accuracy="fast"))
    assert exact_plan(adapter, SnowballAdapter, SnowballPDESolver) is None


def test_an_unimportable_numba_raises_the_install_error(monkeypatch, numba_present):
    # numba found but broken (e.g. a numpy / numba version mismatch): the march names the extra, not a raw ImportError
    import builtins

    from quantark.asset.equity.engine.pde.core.segment import driver

    real_import = builtins.__import__

    def broken(name, globals=None, locals=None, fromlist=(), level=0):
        if fromlist and "numba_kernel" in fromlist or name.endswith("numba_kernel"):
            raise ImportError("numba: incompatible numpy")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ValidationError, match=r'quantark\[accel\]') as err:
        driver._numba_kernel()
    assert "incompatible numpy" in str(err.value)


def test_kernel_return_codes_map_to_each_backends_own_error():
    # a native kernel reports a singular pivot by group; the driver raises what that group's backend raises (A9)
    from types import SimpleNamespace

    import numpy as np
    from scipy.linalg import LinAlgError

    from quantark.asset.equity.engine.pde.core.segment.driver import _raise_kernel_code
    from quantark.asset.equity.engine.pde.core.segment.plan import SPARSE_LU_SINGULAR
    from quantark.util.exceptions import NumericalError

    inp = SimpleNamespace(group_lu=np.array([0, 1], dtype=np.uint8))
    with pytest.raises(LinAlgError, match="singular matrix"):
        _raise_kernel_code(inp, -1)
    with pytest.raises(NumericalError, match=SPARSE_LU_SINGULAR):
        _raise_kernel_code(inp, -2)
    for code in (-3, 7):
        with pytest.raises(NumericalError, match=f"code {code}"):
            _raise_kernel_code(inp, code)
