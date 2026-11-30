"""CP1 checkpoint fixes: adjustment fields (zero_shift / iv_scale / iv_shift) must survive wrappers and readers."""
from __future__ import annotations

from datetime import datetime

import pytest

from quantark.param.rrf.rate_curve import FlatRateCurve
from quantark.param.rrf.trading_clock_curve import TradingClockRateCurve
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

ANCHOR = datetime(2026, 2, 9)


def _map():
    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    return BusinessTimeMap(TradingClock(cal, 244), ANCHOR, datetime(2027, 6, 9))


def test_trading_clock_rate_curve_adjusted_stays_wrapped():
    m = _map()
    w = TradingClockRateCurve(FlatRateCurve(0.02), m)
    got = w.adjusted(0.003)
    ref = TradingClockRateCurve(FlatRateCurve(0.02).adjusted(0.003), m)
    assert isinstance(got, TradingClockRateCurve)
    for u in (0.1, 0.5, 1.0):
        assert got.get_discount_factor(u) == ref.get_discount_factor(u)


# --- readers of Flat classes keep the adjustment fields ------------------------------------------------------

def test_basket_discount_honours_zero_shift():
    import numpy as np

    from quantark.asset.credit.engine.mc.basket_copula import BasketCDSEngine
    from quantark.priceenv import BasketCreditPricingEnvironment
    from quantark.param.credit import FlatHazardCurve

    curve = FlatRateCurve(0.03).adjusted(0.01)
    env = BasketCreditPricingEnvironment(
        valuation_date=datetime(2026, 6, 13), discount_curve=curve,
        hazard_curves=[FlatHazardCurve(hazard_rate=0.02)] * 2,
    )
    t = np.array([0.5, 1.0, 3.0])
    got = BasketCDSEngine._discount(env, t)
    want = np.array([curve.get_discount_factor(float(x)) for x in t])
    assert np.array_equal(got, want)
    assert not np.allclose(got, np.exp(-0.03 * t))


def test_basket_discount_unshifted_flat_fast_path_bitwise():
    import numpy as np

    from quantark.asset.credit.engine.mc.basket_copula import BasketCDSEngine
    from quantark.priceenv import BasketCreditPricingEnvironment
    from quantark.param.credit import FlatHazardCurve

    env = BasketCreditPricingEnvironment(
        valuation_date=datetime(2026, 6, 13), discount_curve=FlatRateCurve(0.03),
        hazard_curves=[FlatHazardCurve(hazard_rate=0.02)] * 2,
    )
    t = np.array([0.5, 1.0, 3.0])
    assert np.array_equal(BasketCDSEngine._discount(env, t), np.exp(-0.03 * t))


def _exec_env(rate_curve=None, vol_surface=None):
    from quantark.param import ContinuousDividendYield, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment

    return PricingEnvironment(
        spot_quote=SpotQuote(100.0), vol_surface=vol_surface or FlatVolSurface(0.2),
        rate_curve=rate_curve or FlatRateCurve(0.03), div_yield=ContinuousDividendYield(0.01),
        valuation_date=datetime(2024, 1, 15),
    )


def test_execution_rate_summary_distinguishes_zero_shift_and_keeps_identity_bytes():
    from quantark.execution.cache.fingerprint import try_fingerprint
    from quantark.execution.greeks import _rate_summary

    base = _rate_summary(_exec_env(FlatRateCurve(0.03)))
    adj = _rate_summary(_exec_env(FlatRateCurve(0.03).adjusted(0.001)))
    assert base == 0.03 and isinstance(base, float)
    assert adj != base and try_fingerprint(adj) is not None
    assert try_fingerprint(adj) != try_fingerprint(base)
    # identity adjustment == today's summary
    assert _rate_summary(_exec_env(FlatRateCurve(0.03).adjusted(0.0))) == base


def test_execution_rate_summary_distinguishes_zero_shift_on_pillar_curve():
    from quantark.execution.greeks import _rate_summary
    from quantark.param import ZeroCurve

    pill = [(0.5, 0.03), (1.0, 0.035), (2.0, 0.04)]
    base = _rate_summary(_exec_env(ZeroCurve(pill)))
    adj = _rate_summary(_exec_env(ZeroCurve(pill).adjusted(0.001)))
    assert adj != base


def test_execution_vol_summary_distinguishes_iv_fields_and_keeps_identity_bytes():
    from quantark.execution.greeks import _vol_summary
    from quantark.param import FlatVolSurface

    base = _vol_summary(_exec_env(vol_surface=FlatVolSurface(0.2)))
    assert base == 0.2 and isinstance(base, float)
    assert _vol_summary(_exec_env(vol_surface=FlatVolSurface(0.2).adjusted(shift=0.0))) == base
    sh = _vol_summary(_exec_env(vol_surface=FlatVolSurface(0.2).adjusted(shift=0.01)))
    sc = _vol_summary(_exec_env(vol_surface=FlatVolSurface(0.2).adjusted(scale=1.1)))
    assert len({repr(base), repr(sh), repr(sc)}) == 3


def test_fx_vega_scaling_keeps_adjustment_fields():
    from quantark.asset.fx.engine.analytical import GarmanKohlhagenEngine
    from quantark.param import FlatVolSurface, SpotQuote
    from quantark.priceenv import FxPricingEnvironment

    def env(vs):
        return FxPricingEnvironment(
            valuation_date=datetime(2026, 6, 12), spot_quote=SpotQuote(spot=1.2),
            domestic_curve=FlatRateCurve(rate=0.05), foreign_curve=FlatRateCurve(rate=0.03), vol_surface=vs,
        )

    eng = GarmanKohlhagenEngine()
    plain = eng._vol_scaled_env(env(FlatVolSurface(0.10)), 1.1).vol_surface
    assert plain.volatility == 0.10 * 1.1 and plain.iv_scale == 1.0 and plain.iv_shift == 0.0
    adj = FlatVolSurface(0.10).adjusted(shift=0.02)
    up = eng._vol_scaled_env(env(adj), 1.1).vol_surface
    assert up.get_vol(1.2, 1.0, 1.2) == pytest.approx(adj.get_vol(1.2, 1.0, 1.2) * 1.1, rel=1e-14)


def test_grid_surface_bump_keeps_iv_shift_and_refuses_iv_scale():
    import numpy as np

    from quantark.param import GridVolSurface
    from quantark.util.exceptions import ValidationError
    from quantark.volmodels.risk.contracts import SurfaceBump
    from quantark.volmodels.risk.scenarios import bump_grid_vol_surface

    kw = dict(strikes=[90.0, 100.0], maturities=[0.5, 1.0], iv_grid=np.array([[0.2, 0.21], [0.23, 0.24]]))
    bump = SurfaceBump.parallel(0.01)
    shifted = bump_grid_vol_surface(GridVolSurface(**kw, iv_shift=0.02), bump, direction=1)
    assert shifted.iv_shift == 0.02 and shifted.iv_scale == 1.0
    with pytest.raises(ValidationError, match="iv_scale"):
        bump_grid_vol_surface(GridVolSurface(**kw, iv_scale=1.1), bump, direction=1)


# --- item 3: bump refuses an iv_scale (the bump would be scaled) ---------------------------------------------

def _term(**kw):
    from quantark.param.vol.vol_surface import TermVolSurface

    return TermVolSurface([0.5, 1.0, 2.0], [0.20, 0.22, 0.25], **kw)


def _grid(**kw):
    import numpy as np

    from quantark.param import GridVolSurface

    return GridVolSurface([90.0, 100.0], [0.5, 1.0], np.array([[0.2, 0.21], [0.23, 0.24]]), **kw)


def test_term_pillar_bump_and_node_values_refuse_iv_scale_but_allow_shift():
    from quantark.util.exceptions import ValidationError

    with pytest.raises(ValidationError, match="iv_scale"):
        _term(iv_scale=1.1).pillar_bumped(1.0, 0.01)
    with pytest.raises(ValidationError, match="iv_scale"):
        _term(iv_scale=1.1).with_node_values([0.2, 0.2, 0.2])
    s = _term(iv_shift=0.01)
    assert s.pillar_bumped(1.0, 0.01).vols[1] == 0.22 + 0.01
    assert s.with_node_values([0.2, 0.2, 0.2]).iv_shift == 0.01


def test_grid_pillar_bump_refuses_iv_scale_but_allows_shift():
    from quantark.util.exceptions import ValidationError

    with pytest.raises(ValidationError, match="iv_scale"):
        _grid(iv_scale=1.1).pillar_bumped(1.0, 0.01)
    assert _grid(iv_shift=0.01).pillar_bumped(1.0, 0.01).iv_shift == 0.01


# --- item 4: capability gate on the exact type --------------------------------------------------------------

def test_strike_dependent_flat_subclass_is_not_deterministic_variance():
    from quantark.param import FlatVolSurface

    class _StrikeDependent(FlatVolSurface):
        def get_vol(self, strike, time_to_maturity, spot):
            return 0.2 + 0.001 * strike

    assert FlatVolSurface(0.2).deterministic_variance() is True
    assert _StrikeDependent(0.2).deterministic_variance() is False
    flagged = _StrikeDependent(0.2)
    flagged.quad_v2_deterministic_variance = True
    assert flagged.deterministic_variance() is True


def test_term_subclass_is_not_deterministic_variance():
    from quantark.param.vol.vol_surface import TermVolSurface

    class _Sub(TermVolSurface):
        pass

    assert _term().deterministic_variance() is True
    assert _Sub([0.5, 1.0], [0.2, 0.2]).deterministic_variance() is False


# --- item 5: flat carry yield needs 2 pillars ----------------------------------------------------------------

def test_flat_carry_yield_bucket_from_zero_needs_a_horizon():
    from quantark.param.carry import FlatCarryYield
    from quantark.util.exceptions import ValidationError

    with pytest.raises(ValidationError):
        FlatCarryYield(0.01).forward_bucket_bumped(0.0, 1.0, 0.001)
    FlatCarryYield(0.01).forward_bucket_bumped(0.0, 1.0, 0.001, horizon=4.0)


# --- item 6: TermVolSurface is immutable and ops do not share lists ------------------------------------------

def test_term_vol_surface_is_frozen_and_ops_do_not_share_lists():
    import dataclasses

    s = _term(node_roles=[None, None, None])
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.vols = [0.3, 0.3, 0.3]
    for out in (s.adjusted(shift=0.01), s.adjusted(scale=1.1), s.scaled(1.1), s.parallel_shifted(0.01),
                s.pillar_bumped(1.0, 0.01), s.with_node_values([0.2, 0.2, 0.2]), s.with_knots([0.75])):
        assert out.times is not s.times and out.vols is not s.vols
        if out.node_roles is not None:
            assert out.node_roles is not s.node_roles
    before = list(s.vols)
    s.adjusted(shift=0.01).vols[0] = 9.0
    assert s.vols == before


def test_grid_adjusted_does_not_share_arrays():
    g = _grid()
    a = g.adjusted(shift=0.01)
    assert a.iv_grid is not g.iv_grid and a.strikes is not g.strikes and a.maturities is not g.maturities
