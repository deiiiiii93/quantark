"""Vol family redesign (spec 0.19.0 C2 / C3 / C6, amendments A1 / A3 / A4 / A9 / A10 / A11 / A13).

Bitwise tests use exact equality on sampled grids; the removed / external classes they pin against
(``TermStructureVolSurface``, ``ParallelShiftVolSurface``, the report / sacva ``ScaledVolSurface``, the report
``SkewSmileVolSurface``, intraday's 0.18 ``ShiftedTradingVolSurface``, ``bump_term_vol_node``) are the reference.
Tolerances on the non-bitwise identities (knot insertion, forward-bucket bump) come from a measured run and are
stated next to each test.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from quantark.param.capabilities import CumulativeLaw
from quantark.param.extrapolation import VolExtrapolation, VolInterpolation, extrapolated_total_variance
from quantark.param.vol.rolled_surface import RolledVolSurface
from quantark.param.vol.skew_smile_surface import SkewSmileVolSurface
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.vol_surface import FlatVolSurface, GridVolSurface, TermVolSurface
from test_param._legacy_rate_vol import ParallelShiftVolSurface, TermStructureVolSurface
from quantark.param.vol.sabr import SABRVolSurface
from quantark.param.vol.svi import SVIVolSurface
from quantark.param.vol.trading_clock_surface import CalendarQuotedVolSurface, TradingClockVolSurface
from quantark.param.vol.vannavolga import (
    DeltaConvention,
    FXEnv,
    SmileQuotes,
    TermStructureVannaVolgaVolSurface,
    VannaVolgaVolSurface,
)
from quantark.util.exceptions import NumericalError, ValidationError

from dcn_fixtures import synthetic_svi_slices

TIMES = [0.25, 0.5, 1.0, 2.0, 3.0]
VOLS = [0.30, 0.27, 0.25, 0.22, 0.215]
T_GRID = [-0.5, 0.0, 1e-9, 0.01, 0.1, 0.25, 0.3, 0.5, 0.75, 1.0, 1.3, 2.0, 2.7, 3.0, 3.5, 5.0, 10.0]
T_POS = [t for t in T_GRID if t > 0.0]
SPOT = 100.0
STRIKES = [70.0, 90.0, 100.0, 115.0, 140.0]
SVI_F0 = 5800.0


# ----------------------------------------------------------------------------- factories

def _flat():
    return FlatVolSurface(0.2)


def _term():
    return TermVolSurface(list(TIMES), list(VOLS))


def _grid():
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    mats = [0.25, 0.5, 1.0, 2.0]
    iv = np.array([
        [0.32, 0.29, 0.27, 0.26, 0.255],
        [0.30, 0.28, 0.26, 0.25, 0.245],
        [0.28, 0.26, 0.245, 0.24, 0.236],
        [0.26, 0.245, 0.235, 0.23, 0.228],
    ])
    return GridVolSurface(strikes, mats, iv)


def _sabr():
    return SABRVolSurface(slices={
        0.5: {"alpha": 0.25, "beta": 1.0, "rho": -0.3, "nu": 0.5},
        2.0: {"alpha": 0.22, "beta": 1.0, "rho": -0.25, "nu": 0.4},
    })


def _vv(tau=1.0, atm=0.10):
    return VannaVolgaVolSurface(FXEnv(spot=1.2, rd=0.05, rf=0.03, tau=tau),
                                SmileQuotes(sigma_atm=atm, rr25=-0.02, bf25_2vol=0.004), DeltaConvention.SPOT)


def _tsvv():
    return TermStructureVannaVolgaVolSurface([_vv(0.5, 0.10), _vv(1.0, 0.11)])


def _svi():
    return SVIVolSurface(synthetic_svi_slices(), forward_provider=lambda t: SVI_F0)


def _tmap():
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2029))
    return BusinessTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2028, 11, 5))


def _knot_map():
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import DateKnotTimeMap, TradingClock

    cal = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2029))
    return DateKnotTimeMap(TradingClock(cal, 244), datetime(2026, 11, 5), datetime(2028, 11, 5))


#: (name, factory, strikes, spot, times) for every class carrying iv_scale / iv_shift.
FIELD_CASES = [
    ("flat", _flat, STRIKES, SPOT, T_GRID),
    ("term", _term, STRIKES, SPOT, T_GRID),
    ("grid", _grid, STRIKES, SPOT, T_POS),
    ("sabr", _sabr, STRIKES, SPOT, T_POS),
    ("vv", _vv, [1.05, 1.15, 1.2, 1.25, 1.35], 1.2, [0.5, 1.0, 2.0]),
    ("tsvv", _tsvv, [1.05, 1.15, 1.2, 1.25, 1.35], 1.2, [0.25, 0.5, 0.75, 1.0, 1.5]),
    ("svi", _svi, [5000.0, 5600.0, 5800.0, 6100.0, 6600.0], SVI_F0, [0.1, 0.25, 0.4, 0.5, 0.8]),
]


def _vols(surface, strikes, spot, times):
    return [surface.get_vol(k, t, spot) for k in strikes for t in times]


# ----------------------------------------------------------------------------- AC3: TermVolSurface defaults

@pytest.mark.parametrize("times,vols", [
    (TIMES, VOLS),
    ([0.1, 0.4], [0.2, 0.35]),
    ([0.5, 1.0, 1.5], [0.25, 0.10, 0.12]),       # negative interior forward variance (clamped like today)
])
def test_term_vol_default_is_bitwise_term_structure(times, vols):
    old = TermStructureVolSurface(list(times), list(vols))
    new = TermVolSurface(list(times), list(vols))
    grid = np.array(T_GRID + [times[0], times[-1]] + list(times))
    for t in grid:
        a, b = old.get_vol(100.0, float(t), SPOT), new.get_vol(100.0, float(t), SPOT)
        assert type(a) is type(b) and a == b, t
    assert np.array_equal(old.get_vol(100.0, grid, SPOT), new.get_vol(100.0, grid, SPOT))
    assert np.array_equal(old.get_vol(100.0, grid.reshape(-1, 1), SPOT),
                          new.get_vol(100.0, grid.reshape(-1, 1), SPOT))


@pytest.mark.parametrize("times,vols", [
    ([1.0], [0.2]), ([1.0, 2.0], [0.2]), ([0.0, 1.0], [0.2, 0.2]), ([1.0, 1.0], [0.2, 0.2]),
    ([2.0, 1.0], [0.2, 0.2]), ([1.0, 2.0], [0.2, -0.1]), ([1.0, 2.0], [0.2, 0.0]),
])
def test_term_vol_validation_matches_term_structure(times, vols):
    with pytest.raises(ValidationError):
        TermStructureVolSurface(list(times), list(vols))
    with pytest.raises(ValidationError):
        TermVolSurface(list(times), list(vols))


def test_term_vol_keeps_duck_typed_attributes_and_defaults():
    s = TermVolSurface(list(TIMES), list(VOLS), node_roles=None, last_observable_tenor=2.0)
    assert s.times == TIMES and s.vols == VOLS and s.node_roles is None and s.last_observable_tenor == 2.0
    assert s.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE
    assert s.extrapolation is VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL
    assert s.iv_scale == 1.0 and s.iv_shift == 0.0
    assert s.is_smile is False
    assert repr(s) == "TermVolSurface(points=5)"
    assert type(s) is not TermStructureVolSurface and not isinstance(s, TermStructureVolSurface)


def test_term_vol_parallel_shift_is_bitwise_term_structure():
    old = TermStructureVolSurface(list(TIMES), list(VOLS)).parallel_shifted(0.013)
    new = _term().parallel_shifted(0.013)
    assert type(new) is TermVolSurface and new.iv_shift == 0.0
    grid = np.array(T_GRID)
    assert np.array_equal(old.get_vol(100.0, grid, SPOT), new.get_vol(100.0, grid, SPOT))


def test_vol_interpolation_menu_members():
    assert {m.name for m in VolInterpolation} == {"LINEAR_TOTAL_VARIANCE", "LINEAR_VOL"}


def test_linear_vol_interpolates_vol_flat_outside():
    s = TermVolSurface(list(TIMES), list(VOLS), interpolation=VolInterpolation.LINEAR_VOL)
    for t in T_GRID:
        assert s.get_vol(100.0, t, SPOT) == float(np.interp(t, TIMES, VOLS)), t
    grid = np.array(T_GRID)
    assert np.array_equal(s.get_vol(100.0, grid, SPOT), np.interp(grid, TIMES, VOLS))


class _TwoArg:
    """``extrapolated_total_variance`` queries ``get_vol(K, t)``; adapt a 3-argument surface."""

    def __init__(self, surface):
        self.surface = surface

    def get_vol(self, k, t):
        return self.surface.get_vol(k, t, SPOT)


def test_flat_forward_vol_long_end_continues_last_segment_forward_variance():
    s = TermVolSurface(list(TIMES), list(VOLS), extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    base = _term()
    w = [v * v * t for v, t in zip(VOLS, TIMES)]
    fwd = (w[-1] - w[-2]) / (TIMES[-1] - TIMES[-2])
    for t in T_GRID:
        got = s.get_vol(100.0, t, SPOT)
        if t <= TIMES[-1]:
            assert got == base.get_vol(100.0, t, SPOT), t       # FLAT_TOTAL_IMPLIED_VOL interior / short end
        else:
            assert got == math.sqrt((w[-1] + fwd * (t - TIMES[-1])) / t), t
            # agrees with the named-scheme helper, which reads w_pen through get_vol (sqrt round trip) and
            # whose w is squared back here: measured max rel |dw| 2.9e-16 on 500 points in (3, 30]
            ref = extrapolated_total_variance(_TwoArg(base), 100.0, t, VolExtrapolation.FLAT_FORWARD_VOL,
                                              TIMES[-1], TIMES[-2])
            assert got * got * t == pytest.approx(ref, rel=1e-15, abs=0.0), t
    grid = np.array(T_GRID)
    assert np.array_equal(s.get_vol(100.0, grid, SPOT), np.array([s.get_vol(100.0, t, SPOT) for t in T_GRID]))
    assert s.get_vol(100.0, TIMES[-1], SPOT) == VOLS[-1]


def test_flat_forward_vol_refuses_negative_last_forward_variance():
    with pytest.raises(ValidationError, match="negative forward variance"):
        TermVolSurface([1.0, 2.0], [0.3, 0.2], extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    TermVolSurface([1.0, 2.0], [0.3, 0.2])                                  # the default scheme accepts it


def test_linear_vol_with_flat_forward_vol():
    s = TermVolSurface(list(TIMES), list(VOLS), interpolation=VolInterpolation.LINEAR_VOL,
                       extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    w = [v * v * t for v, t in zip(VOLS, TIMES)]
    fwd = (w[-1] - w[-2]) / (TIMES[-1] - TIMES[-2])
    assert s.get_vol(100.0, 2.5, SPOT) == float(np.interp(2.5, TIMES, VOLS))
    assert s.get_vol(100.0, 4.0, SPOT) == math.sqrt((w[-1] + fwd * 1.0) / 4.0)


def test_menu_is_validated():
    with pytest.raises(ValidationError):
        TermVolSurface(list(TIMES), list(VOLS), interpolation="linear_vol")
    with pytest.raises(ValidationError):
        TermVolSurface(list(TIMES), list(VOLS), extrapolation="flat_forward_vol")


# ----------------------------------------------------------------------------- A1: iv_scale / iv_shift

@pytest.mark.parametrize("name,factory,strikes,spot,times", FIELD_CASES, ids=[c[0] for c in FIELD_CASES])
def test_iv_fields_default_identity_and_reproduce_the_wrappers(name, factory, strikes, spot, times):
    from test_param._legacy_rate_vol import ReportScaledVolSurface as ReportScaled
    from test_param._legacy_rate_vol import SacvaScaledVolSurface as SacvaScaled

    s = factory()
    assert s.iv_scale == 1.0 and s.iv_shift == 0.0
    base = _vols(s, strikes, spot, times)

    shifted = s.adjusted(shift=0.0125)
    assert type(shifted) is type(s) and shifted.iv_shift == 0.0125 and shifted.iv_scale == 1.0
    assert _vols(shifted, strikes, spot, times) == _vols(ParallelShiftVolSurface(s, 0.0125), strikes, spot, times)

    scaled = s.adjusted(scale=1.07)
    assert type(scaled) is type(s) and scaled.iv_scale == 1.07 and scaled.iv_shift == 0.0
    assert _vols(scaled, strikes, spot, times) == _vols(ReportScaled(base=s, scale=1.07), strikes, spot, times)
    assert _vols(scaled, strikes, spot, times) == _vols(SacvaScaled(s, 1.07), strikes, spot, times)

    both = s.adjusted(scale=1.07).adjusted(shift=-0.004)                     # scale, then shift: bitwise
    assert (both.iv_scale, both.iv_shift) == (1.07, -0.004)
    assert _vols(both, strikes, spot, times) == _vols(
        ParallelShiftVolSurface(ReportScaled(base=s, scale=1.07), -0.004), strikes, spot, times)

    # the original is untouched (immutable operation)
    assert _vols(s, strikes, spot, times) == base and s.iv_scale == 1.0 and s.iv_shift == 0.0


@pytest.mark.parametrize("name,factory,strikes,spot,times", FIELD_CASES, ids=[c[0] for c in FIELD_CASES])
def test_parallel_shifted_keeps_todays_result(name, factory, strikes, spot, times):
    """Native where native today (flat: vol + s; term: node shift — pinned against the removed class
    above; grid: every cell); the field where it wrapped today (SABR / VV / SVI: bitwise the wrapper)."""
    s = factory()
    up = s.parallel_shifted(0.011)
    assert type(up) is type(s)
    if name == "term":
        assert up.vols == [v + 0.011 for v in VOLS] and up.iv_shift == 0.0
    elif name == "grid":
        assert np.array_equal(up.iv_grid, s.iv_grid + 0.011) and up.iv_shift == 0.0
    else:
        assert _vols(up, strikes, spot, times) == _vols(ParallelShiftVolSurface(s, 0.011), strikes, spot, times)
        assert up.iv_shift == (0.0 if name == "flat" else 0.011)


def test_adjusted_composition_rule():
    s = _term().adjusted(shift=0.01).adjusted(scale=1.5).adjusted(shift=0.002, scale=0.5)
    assert s.iv_scale == 1.0 * 1.5 * 0.5
    assert s.iv_shift == (0.01 * 1.5 + 0.0) * 0.5 + 0.002


def test_adjusted_result_must_stay_positive_and_fields_are_validated():
    with pytest.raises(ValidationError):
        _flat().adjusted(shift=-0.25).get_vol(100.0, 1.0, SPOT)
    with pytest.raises(ValidationError):
        _term().adjusted(shift=-0.5).get_vol(100.0, np.array([0.5, 1.0]), SPOT)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            _flat().adjusted(scale=bad)
        with pytest.raises(ValidationError):
            FlatVolSurface(0.2, iv_scale=bad)
    with pytest.raises(ValidationError):
        _term().adjusted(shift=float("nan"))


def test_reprs_unchanged_with_identity_fields():
    assert repr(_flat()) == "FlatVolSurface(vol=20.00%)"
    assert repr(_grid()) == "GridVolSurface(nK=5, nT=4)"
    assert repr(_sabr()) == "SABRVolSurface(pillars=[0.5, 2.0])"
    assert repr(_vv()).startswith("VannaVolgaVolSurface(atm=0.1000")
    assert "iv_shift" in repr(_flat().adjusted(shift=0.01))


def test_term_vol_array_path_with_fields_is_elementwise_scalar():
    s = _term().adjusted(scale=1.1, shift=0.003)
    grid = np.array(T_GRID)
    assert np.array_equal(s.get_vol(100.0, grid, SPOT), np.array([s.get_vol(100.0, t, SPOT) for t in T_GRID]))


def test_vv_rebuilds_carry_the_fields():
    s = _vv().adjusted(shift=0.01)
    assert s.rebound(spot=1.21, rd=0.05, rf=0.03, tau=1.0).iv_shift == 0.01
    assert s.with_quotes(SmileQuotes(0.11, -0.02, 0.004)).iv_shift == 0.01
    t = _tsvv().adjusted(scale=1.1)
    assert t.with_scaled_quotes(1.01).iv_scale == 1.1
    assert t.reanchor(1.21, lambda tau: 0.05, lambda tau: 0.03).iv_scale == 1.1


def test_svi_fields_reach_iv_grid_and_to_dict_unchanged_by_default():
    s = _svi()
    up = s.adjusted(shift=0.01)
    assert np.array_equal(up.iv_grid, s.iv_grid + 0.01)
    assert set(s.to_dict()) == {"slices", "last_observable_tenor", "vol_extrapolation", "calendar_min_dw"}


def test_clock_wrappers_adjust_the_inner():
    tmap = _tmap()
    w = TradingClockVolSurface(_term(), tmap)
    a = w.adjusted(shift=0.01, scale=1.1)
    assert type(a) is TradingClockVolSurface and a.time_map is tmap
    assert (a.inner.iv_scale, a.inner.iv_shift) == (1.1, 0.01)
    for t in (0.1, 0.5, 1.0, 1.7):
        assert a.get_vol(100.0, t, SPOT) == TradingClockVolSurface(_term().adjusted(shift=0.01, scale=1.1),
                                                                   tmap).get_vol(100.0, t, SPOT)
    kmap = _knot_map()
    c = CalendarQuotedVolSurface(_flat(), kmap).adjusted(shift=0.02)
    assert type(c) is CalendarQuotedVolSurface and c.inner.iv_shift == 0.02


# ----------------------------------------------------------------------------- scaled (report native scaling)

def test_scaled_matches_report_scale_for_flat_term_and_field_classes():
    from quantark.asset.equity.report.autocallable_risk_report import _scale_vol_surface

    k = 1.13
    f = _flat().scaled(k)
    assert type(f) is FlatVolSurface and f.iv_scale == 1.0
    assert f.get_vol(100.0, 1.0, SPOT) == _scale_vol_surface(_flat(), k).get_vol(100.0, 1.0, SPOT)

    ts = TermStructureVolSurface(list(TIMES), list(VOLS))   # frozen 0.18 class: the native-scale reference
    tv = _term().scaled(k)
    assert type(tv) is TermVolSurface and tv.iv_scale == 1.0
    grid = np.array(T_GRID)
    assert np.array_equal(tv.get_vol(100.0, grid, SPOT), _scale_vol_surface(_term(), k).get_vol(100.0, grid, SPOT))
    assert np.array_equal(ts.scaled(k).get_vol(100.0, grid, SPOT),
                          _scale_vol_surface(_term(), k).get_vol(100.0, grid, SPOT))

    for name, factory, strikes, spot, times in FIELD_CASES:
        if name in ("flat", "term", "grid"):
            continue
        s = factory()
        out = s.scaled(k)
        assert type(out) is type(s) and out.iv_scale == k
        assert _vols(out, strikes, spot, times) == _vols(_scale_vol_surface(s, k), strikes, spot, times), name


def test_scaled_grid_and_clock_are_native_and_match_the_report_to_rounding():
    """Grid scales its cells and a clock wrapper scales its inner (controller fact 4); the report wraps
    them instead. Mathematically equal; measured max |diff| 1.1e-16 (grid, 30 strikes x 60 maturities) and
    1.1e-16 (clock, 300 maturities)."""
    from quantark.asset.equity.report.autocallable_risk_report import _scale_vol_surface

    k = 1.13
    g = _grid().scaled(k)
    assert type(g) is GridVolSurface and g.iv_scale == 1.0
    assert np.array_equal(g.iv_grid, _grid().iv_grid * k)
    ref = _vols(_scale_vol_surface(_grid(), k), STRIKES, SPOT, T_POS)
    assert np.max(np.abs(np.subtract(_vols(g, STRIKES, SPOT, T_POS), ref))) <= 2e-16

    w = TradingClockVolSurface(_term(), _tmap())
    sw = w.scaled(k)
    assert type(sw) is TradingClockVolSurface and type(sw.inner) is TermVolSurface and sw.inner.iv_scale == 1.0
    ts_ = [0.05, 0.3, 0.9, 1.5]
    ref = _vols(_scale_vol_surface(w, k), [100.0], SPOT, ts_)
    assert np.max(np.abs(np.subtract(_vols(sw, [100.0], SPOT, ts_), ref))) <= 2e-16


def test_scaled_with_existing_fields_composes_through_adjusted():
    s = _flat().adjusted(shift=0.01).scaled(2.0)
    assert type(s) is FlatVolSurface and s.volatility == 0.2 and (s.iv_scale, s.iv_shift) == (2.0, 0.02)


# ----------------------------------------------------------------------------- pillar ops (A10 / A11)

def _frozen_bump_term_vol_node(surface, node_index: int, bump: float):
    """Verbatim copy of the removed 0.18 bucketed-vega node bump (``vol_tenor_vega.bump_term_vol_node``, deleted in
    T10 for ``pillar_bumped``): the frozen reference of the bitwise proof below."""
    vols = [float(v) for v in surface.vols]
    vols[node_index] += float(bump)
    return TermVolSurface(
        times=list(surface.times),
        vols=vols,
        interpolation=getattr(surface, "interpolation", VolInterpolation.LINEAR_TOTAL_VARIANCE),
        extrapolation=getattr(surface, "extrapolation", VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL),
        node_roles=getattr(surface, "node_roles", None),
        last_observable_tenor=getattr(surface, "last_observable_tenor", None),
    )


def test_term_vol_pillar_bump_is_bitwise_bump_term_vol_node():
    bump_term_vol_node = _frozen_bump_term_vol_node

    base = TermStructureVolSurface(list(TIMES), list(VOLS), last_observable_tenor=2.0)
    grid = np.array(T_GRID)
    for i, t in enumerate(TIMES):
        old = bump_term_vol_node(base, i, 0.01)
        new = TermVolSurface(list(TIMES), list(VOLS), last_observable_tenor=2.0).pillar_bumped(t, 0.01)
        assert type(new) is TermVolSurface and new.last_observable_tenor == 2.0
        assert np.array_equal(old.get_vol(100.0, grid, SPOT), new.get_vol(100.0, grid, SPOT))
    with pytest.raises(ValidationError):
        _term().pillar_bumped(0.75, 0.01)


def test_term_vol_node_ops():
    s = _term()
    assert s.node_values == tuple(VOLS)
    t = s.with_node_values([0.2] * 5)
    assert t.vols == [0.2] * 5 and t.times == TIMES
    with pytest.raises(ValidationError):
        s.with_node_values([0.2] * 4)
    u = s.with_pillar_inserted(0.75, 0.26)
    assert u.times == [0.25, 0.5, 0.75, 1.0, 2.0, 3.0] and u.vols[2] == 0.26
    with pytest.raises(ValidationError):
        s.with_pillar_inserted(1.0, 0.3)


#: knot-insertion preservation, measured on T_GRID + 400 points in (0, 12]: LINEAR_TOTAL_VARIANCE max |dvol|
#: 5.6e-17, LINEAR_VOL 2.8e-17 (both long ends).
_KNOT_TOL = 2e-16


@pytest.mark.parametrize("interp", list(VolInterpolation))
@pytest.mark.parametrize("extrap", list(VolExtrapolation))
def test_term_vol_with_knots_preserves_the_curve(interp, extrap):
    s = TermVolSurface(list(TIMES), list(VOLS), interpolation=interp, extrapolation=extrap)
    tenors = [0.1, 0.7, 1.5] + ([] if (interp is VolInterpolation.LINEAR_VOL
                                       and extrap is VolExtrapolation.FLAT_FORWARD_VOL) else [2.5, 4.0])
    k = s.with_knots(tenors)
    assert sorted(set(TIMES) | set(tenors)) == k.times
    assert k.interpolation is interp and k.extrapolation is extrap
    for t in T_POS + tenors:
        assert abs(k.get_vol(100.0, t, SPOT) - s.get_vol(100.0, t, SPOT)) <= _KNOT_TOL, t
    assert s.with_knots([1.0, 2.0]) is s                                     # existing pillars add nothing


def test_with_knots_refusal_linear_vol_flat_forward_long_end():
    s = TermVolSurface(list(TIMES), list(VOLS), interpolation=VolInterpolation.LINEAR_VOL,
                       extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    with pytest.raises(ValidationError, match="linear_vol"):
        s.with_knots([2.5])


def test_flat_with_knots_gives_flat_term_vol():
    """Bitwise at/below the first and at/above the last pillar; between pillars sqrt(sigma^2 t / t) is
    measured within 2.8e-17 of sigma = 0.2 (12 of 2000 points not bitwise; 1.1e-16 at sigma = 0.8)."""
    s = FlatVolSurface(0.2).with_knots([0.5, 1.0, 2.0])
    assert type(s) is TermVolSurface and s.vols == [0.2, 0.2, 0.2] and s.times == [0.5, 1.0, 2.0]
    for t in T_GRID:
        v = s.get_vol(100.0, t, SPOT)
        if t <= 0.5 or t >= 2.0:
            assert v == 0.2
        else:
            assert abs(v - 0.2) <= 1e-16
    f = FlatVolSurface(0.2).with_knots([0.5, 1.0], extrapolation=VolExtrapolation.FLAT_FORWARD_VOL)
    assert f.extrapolation is VolExtrapolation.FLAT_FORWARD_VOL
    with pytest.raises(ValidationError):
        FlatVolSurface(0.2).with_knots([1.0])                                # a TermVolSurface needs >= 2 pillars


def test_grid_pillar_bump_is_one_maturity_row():
    g = _grid()
    b = g.pillar_bumped(1.0, 0.01)
    assert type(b) is GridVolSurface
    expected = g.iv_grid.copy()
    expected[2, :] = expected[2, :] + 0.01
    assert np.array_equal(b.iv_grid, expected)
    with pytest.raises(ValidationError):
        g.pillar_bumped(0.75, 0.01)


# ----------------------------------------------------------------------------- forward-bucket bump (A9 / D11)

def _forwards(surface, knots):
    w_prev, t_prev, out = 0.0, 0.0, []
    for t in knots:
        v = surface.get_vol(100.0, t, SPOT)
        w = v * v * t
        out.append((w - w_prev) / (t - t_prev))
        w_prev, t_prev = w, t
    return out


#: forward-variance identities after the bump, measured over 7 buckets x bumps {0.02, -0.05, 0.1}: outside the
#: bucket max rel 1.6e-15, inside 3.4e-15 (forwards re-read through get_vol, i.e. via sqrt(w/t)).
_FWD_REL = 1e-14


@pytest.mark.parametrize("start,end", [(0.0, 0.25), (0.5, 1.0), (0.7, 1.5), (1.0, 3.0), (2.0, 4.0)])
def test_forward_bucket_bump_raises_only_the_bucket_forward(start, end):
    s = _term()
    b = s.forward_bucket_bumped(start, end, 0.02)
    assert type(b) is TermVolSurface and b.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE
    knots = b.times
    assert end in knots and (start == 0.0 or start in knots)
    f0, f1 = _forwards(s, knots), _forwards(b, knots)
    prev = 0.0
    for t, a, c in zip(knots, f0, f1):
        if start < t <= end and prev >= start:
            assert c == pytest.approx((math.sqrt(a) + 0.02) ** 2, rel=_FWD_REL, abs=0.0), t
        else:
            assert c == pytest.approx(a, rel=_FWD_REL, abs=0.0), t
        prev = t


def test_forward_bucket_bump_refusals():
    lv = TermVolSurface(list(TIMES), list(VOLS), interpolation=VolInterpolation.LINEAR_VOL)
    with pytest.raises(ValidationError, match="linear_vol"):
        lv.forward_bucket_bumped(0.5, 1.0, 0.01)
    with pytest.raises(ValidationError):
        _term().forward_bucket_bumped(1.0, 0.5, 0.01)
    with pytest.raises(ValidationError):
        _term().adjusted(shift=0.01).forward_bucket_bumped(0.5, 1.0, 0.01)
    with pytest.raises(ValidationError):
        _term().forward_bucket_bumped(0.5, 1.0, -0.5)                        # forward vol would turn negative


def test_flat_forward_bucket_bump_converts_to_pillars_with_flat_forward_long_end():
    f = FlatVolSurface(0.2)
    b = f.forward_bucket_bumped(0.5, 1.0, 0.01, horizon=2.0)
    assert type(b) is TermVolSurface and b.times == [0.5, 1.0, 2.0]
    assert b.extrapolation is VolExtrapolation.FLAT_FORWARD_VOL
    fw = _forwards(b, [0.5, 1.0, 2.0, 3.0])
    assert fw[0] == pytest.approx(0.04, rel=_FWD_REL)
    assert fw[1] == pytest.approx(0.21 ** 2, rel=_FWD_REL)
    assert fw[2] == pytest.approx(0.04, rel=_FWD_REL)
    assert fw[3] == pytest.approx(0.04, rel=_FWD_REL)                         # flat-forward long end past horizon
    with pytest.raises(ValidationError, match="horizon"):
        f.forward_bucket_bumped(0.0, 1.0, 0.01)


# ----------------------------------------------------------------------------- rolled (A13)

def _roll_cases():
    return [
        ("flat", _flat(), STRIKES, SPOT),
        ("term_structure", TermStructureVolSurface(list(TIMES), list(VOLS)), STRIKES, SPOT),
        ("term", _term(), STRIKES, SPOT),
        ("grid", _grid(), STRIKES, SPOT),
        ("sabr", _sabr(), STRIKES, SPOT),
        ("svi", _svi(), [5000.0, 5800.0, 6600.0], SVI_F0),
    ]


@pytest.mark.parametrize("dt", [0.0, 1.0 / 365.0, 0.1, 0.6])
def test_rolled_is_bitwise_shifted_trading_vol_surface(dt):
    from test_param._legacy_rate_vol import ShiftedTradingVolSurface

    for name, inner, strikes, spot in _roll_cases():
        new = inner.rolled(dt)
        old = ShiftedTradingVolSurface(inner, dt)
        assert type(new) is RolledVolSurface and new.is_smile == old.is_smile, name
        times = [-0.1, 0.0, 1e-7, 0.05, 0.25, 0.4, 0.9, 1.5, 2.5]
        assert _vols(new, strikes, spot, times) == _vols(old, strikes, spot, times), name
        up_new, up_old = new.parallel_shifted(0.01), old.parallel_shifted(0.01)
        assert type(up_new) is RolledVolSurface
        assert _vols(up_new, strikes, spot, times) == _vols(up_old, strikes, spot, times), name


def test_rolled_negative_forward_variance_raises():
    s = TermVolSurface([0.5, 1.0], [0.4, 0.1]).rolled(0.5)
    with pytest.raises(NumericalError):
        s.get_vol(100.0, 0.5, SPOT)


def test_rolled_fields_and_capabilities():
    r = _term().rolled(0.6)
    a = r.adjusted(shift=0.01)
    assert type(a) is RolledVolSurface and a.iv_shift == 0.01
    assert r.knots() == tuple(t - 0.6 for t in TIMES if t - 0.6 > 0.0)
    assert r.total_variance_law() == CumulativeLaw(r.knots(), 1)
    assert r.deterministic_variance() is True


def test_rolled_capabilities_match_intraday():
    """The params roll of each 0.19.0 surface declares what intraday answers for it now AND what intraday's frozen
    0.18 class-name table answered for the removed roll of the removed surface it replaces (T7)."""
    from quantark.intraday.coefficients import _vol_pillars_in_trading_time
    from test_param import _legacy_consumers as legacy
    from test_param._legacy_rate_vol import ShiftedTradingVolSurface

    ts = TermStructureVolSurface(list(TIMES), list(VOLS))
    pairs = [(_flat(), _flat()), (_term(), ts), (_flat().adjusted(shift=0.01), ParallelShiftVolSurface(_flat(), 0.01)),
             (_term().adjusted(shift=0.01), ParallelShiftVolSurface(ts, 0.01)), (_grid(), _grid()), (_sabr(), _sabr())]
    for new, inner in pairs:
        old = ShiftedTradingVolSurface(inner, 0.4)
        rolled = RolledVolSurface(new, 0.4)
        law = rolled.total_variance_law()
        pillars = legacy.vol_pillars_in_trading_time(old)
        assert _vol_pillars_in_trading_time(rolled) == (None if law is None else tuple(law.knots)), new
        assert (law is None) == (pillars is None), new
        if law is not None:
            assert law.knots == pillars and law.degree == 1, new
        if getattr(new, "iv_shift", 0.0) != 0.0:
            # 0.19.1 (follow-ups T6, T9's rule): a roll of an adjusted deterministic vol is deterministic; the
            # 0.18 table answered False for a roll of the parallel-shift wrapper (a QUAD V2 refusal, no number)
            assert old.quad_v2_deterministic_variance is False and rolled.deterministic_variance() is True, new
        else:
            assert rolled.deterministic_variance() == old.quad_v2_deterministic_variance, new


# ----------------------------------------------------------------------------- with_skew_smile

def test_with_skew_smile_is_bitwise_report_surface():
    from test_param._legacy_rate_vol import ReportSkewSmileVolSurface as ReportSkewSmile

    for base in (_flat(), _term(), _grid()):
        new = base.with_skew_smile(-0.1, 0.05)
        old = ReportSkewSmile(base=base, skew=-0.1, smile=0.05)
        assert type(new) is SkewSmileVolSurface and new.is_smile is True
        assert _vols(new, STRIKES, SPOT, T_POS) == _vols(old, STRIKES, SPOT, T_POS)
        up = new.parallel_shifted(0.01)
        assert _vols(up, STRIKES, SPOT, T_POS) == _vols(ParallelShiftVolSurface(old, 0.01), STRIKES, SPOT, T_POS)
    with pytest.raises(ValidationError):
        _flat().with_skew_smile(-2.0, 0.0).get_vol(200.0, 1.0, SPOT)


# ----------------------------------------------------------------------------- sticky view ops (A1)

def test_sticky_view_ops_keep_the_view():
    from test_param._legacy_rate_vol import ReportScaledVolSurface as ReportScaled

    for base in (_term(), _svi()):
        spot = SVI_F0 if isinstance(base, SVIVolSurface) else SPOT
        view = _StickyMoneynessView(base, spot, spot * 1.05)
        strikes = [spot * f for f in (0.8, 1.0, 1.2)]
        times = [0.1, 0.4, 0.8]
        for out, ref in (
            (view.adjusted(shift=0.01), ParallelShiftVolSurface(view, 0.01)),
            (view.parallel_shifted(0.01), ParallelShiftVolSurface(view, 0.01)),
            (view.scaled(1.1), ReportScaled(base=view, scale=1.1)),
            (view.adjusted(scale=1.1, shift=0.01), ParallelShiftVolSurface(ReportScaled(base=view, scale=1.1), 0.01)),
        ):
            assert type(out) is _StickyMoneynessView
            assert _vols(out, strikes, spot, times) == _vols(ref, strikes, spot, times)
        assert view.deterministic_variance() is False and view.total_variance_law() is None
    v = _StickyMoneynessView(_term(), 100.0, 105.0)
    assert v.knots() == tuple(TIMES)
    assert type(v.rolled(0.1)) is RolledVolSurface
    assert type(v.pillar_bumped(1.0, 0.01)) is _StickyMoneynessView


# ----------------------------------------------------------------------------- A3 capabilities

def _capability_table():
    ts = TermStructureVolSurface(list(TIMES), list(VOLS))
    tmap = _tmap()
    return [
        ("flat", _flat(), True, (), CumulativeLaw((), 1)),
        ("flat shifted", _flat().adjusted(shift=0.01), True, (), CumulativeLaw((), 1)),
        # 0.19.1 (follow-ups T9): a scale keeps the model's determinism, and a constant vol its constant-vol law
        ("flat scaled", _flat().adjusted(scale=1.1), True, (), CumulativeLaw((), 1)),
        ("term", _term(), True, tuple(TIMES), CumulativeLaw(tuple(TIMES), 1)),
        ("term linear vol", TermVolSurface(list(TIMES), list(VOLS), interpolation=VolInterpolation.LINEAR_VOL),
         True, tuple(TIMES), None),
        ("term flat fwd", TermVolSurface(list(TIMES), list(VOLS), extrapolation=VolExtrapolation.FLAT_FORWARD_VOL),
         True, tuple(TIMES), None),
        ("term shifted", _term().adjusted(shift=0.01), True, tuple(TIMES), None),
        ("term scaled", _term().adjusted(scale=1.1), True, (), None),
        ("term_structure", ts, True, tuple(TIMES), CumulativeLaw(tuple(TIMES), 1)),
        ("ps(flat)", ParallelShiftVolSurface(_flat(), 0.01), True, (), CumulativeLaw((), 1)),
        ("ps(ts)", ParallelShiftVolSurface(ts, 0.01), True, tuple(TIMES), None),
        ("grid", _grid(), False, (), None),
        ("sabr", _sabr(), False, (), None),
        ("vv", _vv(), False, (), None),
        ("tsvv", _tsvv(), False, (), None),
        ("svi", _svi(), False, (), None),
        ("clock(flat)", TradingClockVolSurface(_flat(), tmap), True, (), None),
        ("clock(term)", TradingClockVolSurface(_term(), tmap), True, (), None),
        ("clock(grid)", TradingClockVolSurface(_grid(), tmap), False, (), None),
        ("calendar quoted(flat)", CalendarQuotedVolSurface(_flat(), _knot_map()), True, (), None),
        ("rolled(flat)", _flat().rolled(0.1), True, (), CumulativeLaw((), 1)),
        # 0.19.1 (follow-ups T6): a roll of an adjusted deterministic vol keeps the inner's determinism (T9's rule)
        ("rolled(flat scaled)", _flat().adjusted(scale=1.1).rolled(0.1), True, (), CumulativeLaw((), 1)),
        ("rolled(flat shifted)", _flat().adjusted(shift=0.01).rolled(0.1), True, (), CumulativeLaw((), 1)),
        ("rolled(term scaled)", _term().adjusted(scale=1.1).rolled(0.1), True, (), None),
        ("rolled(term shifted)", _term().adjusted(shift=0.01).rolled(0.1), True,
         tuple(t - 0.1 for t in TIMES), None),
        ("rolled(grid)", _grid().rolled(0.1), False, (), None),
        ("rolled(clock(flat))", TradingClockVolSurface(_flat(), tmap).rolled(0.1), False, (), None),
        ("skew smile", _flat().with_skew_smile(-0.1, 0.0), False, (), None),
        ("sticky(flat)", _StickyMoneynessView(_flat(), 100.0, 105.0), False, (), None),
    ]


@pytest.mark.parametrize("row", _capability_table(), ids=lambda r: r[0])
def test_capabilities_pinned_per_class(row):
    _, s, det, knots, law = row
    assert s.deterministic_variance() is det
    assert s.knots() == knots
    assert s.total_variance_law() == law


@pytest.mark.parametrize("row", _capability_table(), ids=lambda r: r[0])
def test_a_declared_total_variance_law_implies_determinism(row):
    """A surface declaring a cumulative total-variance law is deterministic in time and strike-independent, so
    it must not answer ``deterministic_variance() is False`` (CP1 minor 1: a rolled scaled flat did)."""
    _, s, _, _, _ = row
    if s.total_variance_law() is not None:
        assert s.deterministic_variance() is True


def test_rolled_scaled_flat_is_deterministic():
    """CP1 minor 1 (follow-ups T6): ``FlatVolSurface(0.2).adjusted(scale=1.1).rolled(0.01)`` is the constant
    vol 0.22 seen later; it declares the flat law and must declare determinism with it."""
    r = FlatVolSurface(0.2).adjusted(scale=1.1).rolled(0.01)
    assert r.total_variance_law() == CumulativeLaw((), 1)
    assert r.knots() == ()
    assert r.deterministic_variance() is True


def test_laws_are_declared_only_for_the_exact_class():
    class _SubTerm(TermVolSurface):
        pass

    class _SubFlat(FlatVolSurface):
        pass

    assert _SubTerm(list(TIMES), list(VOLS)).total_variance_law() is None
    assert _SubFlat(0.2).total_variance_law() is None


def test_capabilities_agree_with_intraday_law_for_old_classes():
    from quantark.intraday.coefficients import _vol_pillars_in_trading_time

    ts = TermStructureVolSurface(list(TIMES), list(VOLS))
    for s in (_flat(), ts, ParallelShiftVolSurface(_flat(), 0.01), ParallelShiftVolSurface(ts, 0.01), _grid(),
              _sabr()):
        law, pillars = s.total_variance_law(), _vol_pillars_in_trading_time(s)
        assert (law is None) == (pillars is None), s
        if law is not None:
            assert law.knots == pillars and law.degree == 1


def test_legacy_quad_v2_flag_is_honoured_by_the_base_default():
    from quantark.param.vol.vol_surface import BlackImpliedVolSurface

    class _Declared(BlackImpliedVolSurface):
        quad_v2_deterministic_variance = True

        def get_vol(self, strike, time_to_maturity, spot):
            return 0.2

    class _Plain(BlackImpliedVolSurface):
        def get_vol(self, strike, time_to_maturity, spot):
            return 0.2

    assert _Declared().deterministic_variance() is True
    assert _Plain().deterministic_variance() is False
