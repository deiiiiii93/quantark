"""Crossing SVI expiries are tied when a surface is fitted from quotes.

Quotes that carry no calendar arbitrage can still give free slice fits whose wings cross beyond the strikes. The fit
then keeps one expiry and refits the others above / below their neighbours; a surface whose free fits do not cross is
left alone.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quantark.param import FlatRateCurve
from quantark.param.vol.svi import SVIVolSurface
from quantark.param.vol.svi.svi_fit import DENSE_Y, LEE_WING_BOUND, SVIParams, fit_svi_slice
from quantark.util.exceptions import NumericalError
from quantark.volmodels.localvol import build_dupire_local_vol

SPOT = 5800.0
CARRY = SimpleNamespace(forward=lambda spot, t: spot)

#: a flat-winged short expiry under a steep-winged one and the reverse: no two quotes cross, the wings do
SHORT = SVIParams(a=0.0010, b=0.060, rho=-0.30, m=0.00, sigma=0.08)
LONG = SVIParams(a=0.0065, b=0.045, rho=-0.20, m=0.02, sigma=0.20)
CALM = SVIParams(a=0.0200, b=0.080, rho=-0.30, m=0.00, sigma=0.20)


def book(slices, width=0.18, n=13, weight=1.0):
    """What ``fit_from_quotes`` reads of a cleaned quote set, from ``{expiry: SVIParams | total variances}``."""
    y = np.linspace(-width, width, n)
    out = {}
    for t, slice_ in slices.items():
        w = slice_.total_variance(y) if isinstance(slice_, SVIParams) else np.asarray(slice_, dtype=float)
        out[t] = [SimpleNamespace(log_moneyness=float(a), iv=float(np.sqrt(b / t)), weight=weight)
                  for a, b in zip(y, w)]
    return SimpleNamespace(slices=out)


def free_fits(cleaned):
    return [fit_svi_slice([q.log_moneyness for q in qs], [q.iv ** 2 * t for q in qs], [q.weight for q in qs], t)
            for t, qs in sorted(cleaned.slices.items())]


def gap(low, high):
    return float((high.params.total_variance(DENSE_Y) - low.params.total_variance(DENSE_Y)).min())


def rms_vol_points(fit, quotes):
    model = np.sqrt(fit.params.total_variance([q.log_moneyness for q in quotes]) / fit.expiry_t)
    return 100.0 * float(np.sqrt(np.mean((model - np.array([q.iv for q in quotes])) ** 2)))


def test_crossing_wings_are_tied_and_the_quotes_still_fit():
    cleaned = book({0.1: SHORT, 0.25: LONG, 0.5: CALM})
    before = free_fits(cleaned)
    assert gap(before[0], before[1]) < -1e-3                     # the free fits cross, far outside the quotes
    surface = SVIVolSurface.fit_from_quotes(cleaned, CARRY, SPOT)
    after = surface.slice_fits()
    assert min(surface.calendar_check().values()) >= -1e-8
    for old, new, quotes in zip(before, after, cleaned.slices.values()):
        assert rms_vol_points(new, quotes) - rms_vol_points(old, quotes) <= 0.1
        p = new.params
        assert float(np.min(p.g(DENSE_Y))) >= -1e-8
        assert p.b * (1.0 + abs(p.rho)) <= LEE_WING_BOUND + 1e-9
    # a refitted expiry leaves at least a tenth of a flat vol's forward variance
    for low, high in zip(after, after[1:]):
        if low.calendar_refit or high.calendar_refit:
            w = low.params.total_variance(DENSE_Y)
            assert np.all(high.params.total_variance(DENSE_Y) - w >= 0.09 * w * (high.expiry_t / low.expiry_t - 1.0))
    assert any(f.calendar_refit for f in after) and not all(f.calendar_refit for f in after)
    assert [f.to_dict().get("calendar_refit", False) for f in after] == [f.calendar_refit for f in after]


def test_the_tied_surface_has_a_local_vol_in_the_wings():
    surface = SVIVolSurface.fit_from_quotes(book({0.1: SHORT, 0.25: LONG, 0.5: CALM}), CARRY, SPOT)
    local = build_dupire_local_vol(surface, spot=SPOT, rate_curve=FlatRateCurve(0.0), div_yield=lambda t: 0.0)
    out = np.array([local.local_vol(SPOT * np.exp([-1.0, -0.6, 0.0, 0.6, 1.0]), t) for t in (0.12, 0.2, 0.3, 0.45)])
    assert np.all(np.isfinite(out)) and np.all(out > 0.0)


def test_a_surface_that_does_not_cross_is_left_alone():
    cleaned = book({0.1: SHORT, 0.5: CALM})
    fits = SVIVolSurface.fit_from_quotes(cleaned, CARRY, SPOT).slice_fits()
    assert [f.params for f in fits] == [f.params for f in free_fits(cleaned)]
    assert not any("calendar_refit" in f.to_dict() for f in fits)


def test_quotes_that_cross_themselves_raise_naming_the_expiries():
    y = np.linspace(-0.18, 0.18, 13)
    cleaned = book({0.25: CALM.total_variance(y), 0.5: 0.7 * CALM.total_variance(y)})
    with pytest.raises(NumericalError, match=r"calendar arbitrage.*0\.25.*0\.5.*vol point"):
        SVIVolSurface.fit_from_quotes(cleaned, CARRY, SPOT)


def test_ready_made_fits_that_cross_still_raise():
    with pytest.raises(NumericalError, match="calendar arbitrage"):
        SVIVolSurface(free_fits(book({0.1: SHORT, 0.25: LONG})), forward_provider=lambda t: SPOT)


def test_a_stored_market_surface_with_crossing_wings_builds():
    raw = json.loads((Path(__file__).parents[1] / "golden" / "modelvalidation" / "data" / "iv_surface_20240208.json").read_text())
    y = np.log(np.array(raw["strikes"], dtype=float) / raw["s0"])
    slices = {}
    for row, t in zip(np.array(raw["iv_grid"], dtype=float), raw["maturities"]):
        slices[float(t)] = [SimpleNamespace(log_moneyness=float(a), iv=float(v), weight=1.0) for a, v in zip(y, row)]
    cleaned = SimpleNamespace(slices=slices)
    free = free_fits(cleaned)
    assert min(gap(a, b) for a, b in zip(free, free[1:])) < -1e-3
    surface = SVIVolSurface.fit_from_quotes(cleaned, CARRY, float(raw["s0"]))
    assert min(surface.calendar_check().values()) >= -1e-8
    for old, new, quotes in zip(free, surface.slice_fits(), slices.values()):
        assert rms_vol_points(new, quotes) - rms_vol_points(old, quotes) <= 0.1
