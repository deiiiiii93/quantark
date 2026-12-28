"""SVIVolSurface tests (spec WP4.2)."""
import numpy as np
import pytest

from quantark.param.vol.svi import SVIVolSurface
from quantark.util.exceptions import NumericalError

from dcn_fixtures import synthetic_quote_book, synthetic_svi_slices

F0 = 5800.0


def _surface(**kw):
    return SVIVolSurface(
        synthetic_svi_slices(), forward_provider=lambda t: F0, **kw
    )


def test_slice_round_trip():
    s = _surface()
    for fit in synthetic_svi_slices():
        t = fit.expiry_t
        for y in (-0.4, -0.1, 0.0, 0.2, 0.5):
            k = F0 * np.exp(y)
            expected = np.sqrt(fit.params.total_variance(y) / t)
            assert s.get_vol(k, t) == pytest.approx(float(expected), abs=1e-10)


def test_total_variance_interpolation():
    s = _surface()
    f1, f2 = synthetic_svi_slices()
    y = 0.1
    w_expected = 0.5 * (
        f1.params.total_variance(y) + f2.params.total_variance(y)
    )
    assert float(s.total_variance(y, 0.375)) == pytest.approx(
        float(w_expected), abs=1e-12
    )


def test_forwards_frozen():
    forwards = {"f": F0}
    s = SVIVolSurface(
        synthetic_svi_slices(), forward_provider=lambda t: forwards["f"]
    )
    v0 = s.get_vol(6000.0, 0.375)
    # the provider is captured, but a STICKY surface must be built with a
    # provider over frozen data; here we prove the surface itself adds no
    # spot dependence: get_vol ignores the spot argument entirely
    assert s.get_vol(6000.0, 0.375, 9999.0) == v0


def test_calendar_violation_raises():
    f1, f2 = synthetic_svi_slices()
    # swap expiries: slice with SMALLER w gets the LATER expiry
    import dataclasses
    bad = [
        dataclasses.replace(f2, expiry_t=0.25),
        dataclasses.replace(f1, expiry_t=0.5),
    ]
    with pytest.raises(NumericalError):
        SVIVolSurface(bad, forward_provider=lambda t: F0)


def test_plugs_into_dupire():
    from quantark.param import FlatRateCurve
    from quantark.volmodels.localvol import build_dupire_local_vol

    s = _surface()
    lv = build_dupire_local_vol(
        s,
        spot=6000.0,
        rate_curve=FlatRateCurve(rate=0.0356),
        div_yield=lambda t: 0.02,
    )
    spots = np.linspace(4500.0, 7500.0, 11)
    out = np.asarray(lv.local_vol(spots, 0.3), dtype=float)
    assert np.all(np.isfinite(out)) and np.all(out > 0.0)


def test_fit_from_quotes_rmse_gate():
    quotes, valuation_date, spot, rate_curve, carry_curve = (
        synthetic_quote_book()
    )
    from quantark.param.vol.marketquotes import clean_and_imply

    cleaned = clean_and_imply(
        quotes, valuation_date, spot, rate_curve, carry_curve
    )
    # 4 quotes on one expiry is below the 5-point SVI minimum; widen the book
    from quantark.param.vol.marketquotes import OptionQuote, black_price
    extra = []
    (t,) = cleaned.slices.keys()
    df, f = cleaned.dfs[t], cleaned.forwards[t]
    for k in (5300.0, 5450.0, 5750.0, 5900.0, 6150.0, 6550.0):
        is_call = k >= f
        mid = black_price(f, k, t, 0.20, df, is_call)
        extra.append(OptionQuote(
            expiry=quotes[0].expiry, strike=k,
            call_put="C" if is_call else "P",
            bid=mid - 0.01, ask=mid + 0.01, volume=50.0, open_interest=100.0,
        ))
    cleaned = clean_and_imply(
        list(quotes) + extra, valuation_date, spot, rate_curve, carry_curve
    )
    surface = SVIVolSurface.fit_from_quotes(cleaned, carry_curve, spot)
    ivs = [
        (q.iv, surface.get_vol(q.strike, q.expiry_t))
        for q in cleaned.all_quotes
    ]
    rmse = np.sqrt(np.mean([(a - b) ** 2 for a, b in ivs]))
    assert rmse < 0.0025  # spec LV round-trip IV gate: RMSE < 0.25 vol pt


def test_the_default_sample_holds_every_expiry_and_the_times_between():
    surface = SVIVolSurface(synthetic_svi_slices(), forward_provider=lambda t: 100.0)
    expiries = [f.expiry_t for f in surface.slice_fits()]
    maturities = surface.maturities
    assert set(expiries) <= set(maturities) and maturities == sorted(set(maturities))
    assert len(maturities) == 4 * len(expiries) and 0.0 < maturities[0] < expiries[0]
    assert len(surface.strikes) == 121


def test_the_default_local_vol_reprices_the_surface():
    """The local vol built from the default sample gives the surface's own vols back, the first expiry included. On
    31 strikes and 9 even maturities, with a one-sided first row, stored index surfaces were 2.2 vol points off there."""
    from datetime import datetime

    from scipy.optimize import brentq

    from quantark.asset.equity.engine.analytical import BlackScholesEngine
    from quantark.asset.equity.engine.pde.grid import GridConfig
    from quantark.asset.equity.engine.pde.local_vol_pde_solver import LocalVolPDESolver
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.product.option import EuropeanVanillaOption
    from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment
    from quantark.util.enum import OptionType
    from quantark.volmodels.localvol import build_dupire_local_vol

    spot = 100.0
    surface = SVIVolSurface(synthetic_svi_slices(), forward_provider=lambda t: spot)
    local_vol = build_dupire_local_vol(surface, spot, FlatRateCurve(0.0), lambda t: 0.0)

    def env(vol):
        return PricingEnvironment(spot_quote=SpotQuote(spot=spot, asset_name="X"), vol_surface=FlatVolSurface(vol),
                                  rate_curve=FlatRateCurve(0.0), div_yield=FlatDividendYield(0.0),
                                  valuation_date=datetime(2026, 1, 5))

    for t in (f.expiry_t for f in surface.slice_fits()):
        params = PDEParams(grid=GridConfig(points=800, time_steps=max(100, int(300 * t))))
        for z in (-1.0, 0.0, 1.0):
            strike = spot * float(np.exp(z * 0.2 * np.sqrt(t)))
            option = EuropeanVanillaOption(strike=strike, maturity=t,
                                           option_type=OptionType.CALL if z >= 0.0 else OptionType.PUT)
            price = LocalVolPDESolver(params, local_vol_surface=local_vol).price(option, env(0.2))
            implied = brentq(lambda v: BlackScholesEngine().price(option, env(v)) - price, 0.01, 2.0)
            assert implied == pytest.approx(surface.get_vol(strike, t), abs=0.0025), (t, z)
