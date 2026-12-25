"""The Python march writes an autocall's time-only Dirichlet rows before it starts: the scalar rows bit for bit, each
curve time looked up once, whatever the curve type."""
from datetime import datetime

import numpy as np
import pytest

from quantark.asset.equity.engine.pde import PhoenixPDESolver, SnowballPDESolver
from quantark.asset.equity.engine.pde.core import backends, march as march_module
from quantark.asset.equity.engine.pde.core.coefficients import StepCoefficients
from quantark.asset.equity.engine.pde.core.components import CentralDifference, validate_coefficients
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.param import DividendCurve, FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.param.curve import CurveInterpolation, ZeroCurve
from quantark.param.extrapolation import RateExtrapolation
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import ObservationType
from quantark.util.enum.engine_enums import PDEMarchBackend
from quantark.util.exceptions import QuantArkException

_PILLARS = [(0.25, 0.012), (0.5, 0.031), (1.0, 0.018), (2.0, 0.027)]
_RATES = {
    "flat": lambda: FlatRateCurve(rate=0.02),
    "linear_zero": lambda: ZeroCurve(_PILLARS, CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE),
    "cubic_zero": lambda: ZeroCurve(_PILLARS, CurveInterpolation.CUBIC_ZERO, RateExtrapolation.FLAT_ZERO_RATE),
    "log_linear_legacy": lambda: ZeroCurve(_PILLARS, CurveInterpolation.LOG_LINEAR_DF, RateExtrapolation.FLAT_ZERO_RATE),
    "log_linear_df": lambda: ZeroCurve(_PILLARS),
    "monotone_convex": lambda: ZeroCurve(_PILLARS, CurveInterpolation.MONOTONE_CONVEX),
}
_CARRY = {
    "flat": lambda: FlatDividendYield(div_yield=0.03),
    "curve": lambda: DividendCurve(times=[0.25, 0.5, 1.0], yields=[0.11, 0.07, 0.05]),
}
DAILY = [(i + 1) / 61.0 for i in range(61)]


def _env(rate, carry):
    return PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22), rate_curve=_RATES[rate](),
        div_yield=_CARRY[carry](), valuation_date=datetime(2026, 1, 2))


def _snowball(ki=75.0, continuous=True, **kwargs):
    monitoring = (dict(ki_continuous=True, ki_observation_type=ObservationType.CONTINUOUS) if continuous else
                  dict(ki_continuous=False, ki_observation_type=ObservationType.DISCRETE, ki_observation_dates=DAILY))
    return create_standard_snowball(
        initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=kwargs.pop("ko", 103.0), ko_rate=0.10,
        ki_barrier=ki, num_observations=10, ko_observation_dates=[(i + 3) / 12.0 for i in range(10)], **monitoring,
        **kwargs)


def _phoenix():
    return create_standard_phoenix(
        initial_price=100.0, strike=100.0, maturity=1.0, ko_barrier=103.0, ko_rate=0.0, ki_barrier=75.0,
        coupon_barrier=80.0, coupon_rate=0.01, num_observations=12, memory_coupon=True, ki_continuous=True,
        ki_observation_type=ObservationType.CONTINUOUS)


_CONTRACTS = {
    "continuous_ki": (SnowballPDESolver, _snowball),
    "daily_ki": (SnowballPDESolver, lambda: _snowball(continuous=False)),
    "ki_below_the_grid": (SnowballPDESolver, lambda: _snowball(ki=5.0)),
    "daily_ki_below_the_grid": (SnowballPDESolver, lambda: _snowball(ki=5.0, continuous=False)),
    "reverse": (SnowballPDESolver, lambda: _snowball(ki=125.0, ko=97.0, is_reverse=True)),
    "phoenix_memory": (PhoenixPDESolver, _phoenix),
}


def _solver(cls):
    return cls(PDEParams(march_backend=PDEMarchBackend.PYTHON))


@pytest.mark.parametrize("carry", sorted(_CARRY))
@pytest.mark.parametrize("rate", sorted(_RATES))
@pytest.mark.parametrize("contract", ["continuous_ki", "daily_ki"])
def test_price_equals_the_step_by_step_rows_for_every_curve_type(monkeypatch, contract, rate, carry):
    cls, build = _CONTRACTS[contract]
    ahead = _solver(cls).price(build(), _env(rate, carry))
    monkeypatch.setattr(march_module, "_rows_ahead", lambda prepared, states: False)
    assert _solver(cls).price(build(), _env(rate, carry)) == ahead


@pytest.mark.parametrize("contract", sorted(_CONTRACTS))
def test_rows_are_written_once_and_equal_the_scalar_rows(monkeypatch, contract):
    cls, build = _CONTRACTS[contract]
    written = []
    original = march_module._rows_ahead

    def compared(prepared, states):
        done = original(prepared, states)
        ahead = {name: (surface[0, :-1].copy(), surface[-1, :-1].copy()) for name, surface in states.items()}
        for j in range(len(prepared.layout.time.dt) - 1, -1, -1):
            for group in prepared.groups:
                prepared.adapter.boundaries(prepared, group, states, j)
        for name, surface in states.items():
            assert np.array_equal(surface[0, :-1], ahead[name][0]), name
            assert np.array_equal(surface[-1, :-1], ahead[name][1]), name
        written.append(done)
        return done

    monkeypatch.setattr(march_module, "_rows_ahead", compared)
    _solver(cls).price(build(), _env("linear_zero", "curve"))
    assert written == [True]


def test_the_rows_look_each_curve_time_up_once(monkeypatch):
    env = _env("linear_zero", "curve")
    calls = []
    original = ZeroCurve.get_discount_factor

    def counted(self, time):
        if np.ndim(time) == 0:
            calls.append(float(time))
        return original(self, time)

    monkeypatch.setattr(ZeroCurve, "get_discount_factor", counted)
    solver = _solver(SnowballPDESolver)
    solver.price(_snowball(), env)
    n_steps = solver._grid_v0.shape[1] - 1
    # one per step for the grid's coefficients and one for the rows, plus the schedule's (4.9 per step before)
    assert len(calls) < 2.1 * n_steps


def test_a_custom_row_method_keeps_the_step_by_step_rows():
    class Lifted(SnowballPDESolver):
        def _boundary_rows_v0(self, *args, **kwargs):
            lower, upper = super()._boundary_rows_v0(*args, **kwargs)
            self.seen = getattr(self, "seen", 0) + 1
            return lower, upper

    solver = _solver(Lifted)
    assert solver.price(_snowball(), _env("flat", "flat")) == _solver(SnowballPDESolver).price(
        _snowball(), _env("flat", "flat"))
    assert solver.seen >= solver._grid_v0.shape[1] - 1


def test_banded_factor_keeps_the_reference_arithmetic():
    rng = np.random.default_rng(3)
    l, c, u = rng.normal(size=(3, 41)) * [[300.0], [-600.0], [290.0]]
    for dt, theta in ((np.float64(1 / 1008), 0.5), (0.00137, 1.0), (1 / 365, 0.55)):
        banded, lower1, main1, upper1 = backends.banded_factor(l, c, u, dt, theta)
        reference = np.zeros((3, 39))
        reference[0, 1:] = -theta * dt * u[1:-2]
        reference[1] = 1.0 - theta * dt * c[1:-1]
        reference[2, :-1] = -theta * dt * l[2:-1]
        assert np.array_equal(banded, reference)
        assert np.array_equal(lower1, (1.0 - theta) * dt * l[2:-1])
        assert np.array_equal(main1, 1.0 + (1.0 - theta) * dt * c[1:-1])
        assert np.array_equal(upper1, (1.0 - theta) * dt * u[1:-2])


@pytest.mark.parametrize("as_rows", [True, False])
def test_a_non_finite_coefficient_is_still_named(as_rows):
    blocks = [np.ones((3, 9)) for _ in range(3)]
    blocks[2][1, 4] = np.inf
    sets = [tuple(b[k] if as_rows else b[k].copy() for b in blocks) for k in range(3)]
    sc = StepCoefficients(lcu_sets=sets, set_index=np.array([0, 1, 2]), n_unique=3)
    with pytest.raises(QuantArkException, match="set 1 u is not finite"):
        validate_coefficients(sc, 3, 9, CentralDifference())
