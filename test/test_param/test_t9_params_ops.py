"""T9 (params redesign 0.19.0): the params operations the rebuild sites hand their numbers back through (A11).

* flat family members are one-node curves: ``node_values`` / ``with_node_values`` (the adjustment fields kept, a
  vol ``iv_scale`` refused as on the term class), and ``flattened`` folds the adjustment into the stored level
  (the effective level a stress acts on);
* ``Carry.flattened(tenor, rate)`` is the flat yield at the dividend view (the dividend stress's flat rebuild);
* ``GridVolSurface`` node ops (the volmodels grid bump);
* ``CarryCurve.from_dividend_yields`` (replay's option tail);
* ``describe()``: the fingerprintable value identity execution summarises (bytes of the pre-T9 summaries);
* ``FlatDividendYield`` is frozen (CLAUDE.md: market data immutable; the VaR / stress mutation sites are gone);
* CP3 minors: ``ZeroCurve.adjusted`` keeps the anchored (MONOTONE_CONVEX) form; the sticky view exposes its
  adjustment; sticky views copy / deep-copy / pickle.
"""
from __future__ import annotations

import copy
import dataclasses
import pickle
from datetime import datetime

import numpy as np
import pytest

from quantark.param import FlatRateCurve, ZeroCurve
from quantark.param.carry import CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield
from quantark.param.curve.interpolation import CurveInterpolation
from quantark.param.extrapolation import CarryExtrapolation, RateExtrapolation, VolExtrapolation, VolInterpolation
from quantark.param.rrf.rolled_curve import RolledRateCurve
from quantark.param.vol.sticky import _StickyMoneynessView
from quantark.param.vol.vol_surface import (
    FlatVolSurface,
    GridVolSurface,
    TermVolSurface,
    require_unadjusted_model_surface,
)
from quantark.util.exceptions import MarketDataError, ValidationError

PILLARS = [(0.5, 0.02), (1.0, 0.025), (2.0, 0.03), (5.0, 0.034)]
GRID_T = [0.0, 1e-9, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5]


# =========================================================================== flat node ops


def test_flat_vol_is_a_one_node_curve():
    s = FlatVolSurface(0.2)
    assert s.node_values == (0.2,)
    out = s.with_node_values([0.25])
    assert type(out) is FlatVolSurface and out.volatility == 0.25 and out == FlatVolSurface(0.25)
    assert s.volatility == 0.2                     # nothing mutated
    shifted = s.adjusted(shift=0.01)
    kept = shifted.with_node_values([0.3])
    assert (kept.volatility, kept.iv_scale, kept.iv_shift) == (0.3, 1.0, 0.01)   # the field survives
    with pytest.raises(ValidationError, match="iv_scale"):
        s.adjusted(scale=1.1).with_node_values([0.3])
    with pytest.raises(ValidationError):
        s.with_node_values([0.2, 0.3])
    with pytest.raises(ValidationError):
        s.with_node_values([-0.1])


def test_flat_vol_flattened_folds_the_adjustment():
    s = FlatVolSurface(0.2)
    assert s.flattened() is s
    adj = s.adjusted(shift=0.01, scale=1.1)
    flat = adj.flattened()
    assert type(flat) is FlatVolSurface and (flat.iv_scale, flat.iv_shift) == (1.0, 0.0)
    assert flat.volatility == adj.get_vol(100.0, 1.0, 100.0)


def test_vol_flattened_reads_the_vol_at_the_tenor():
    term = TermVolSurface(times=[0.5, 1.0, 2.0], vols=[0.2, 0.22, 0.25])
    assert term.flattened(1.3, strike=0.0, spot=0.0) == FlatVolSurface(float(term.get_vol(0.0, 1.3, 0.0)))
    assert term.adjusted(shift=0.01).flattened(1.3) == FlatVolSurface(float(term.get_vol(0.0, 1.3, 0.0)) + 0.01)
    with pytest.raises(ValidationError, match="tenor"):
        term.flattened()
    with pytest.raises(ValidationError, match="strike"):
        _grid().flattened(0.7)
    assert _grid().flattened(0.7, strike=95.0, spot=100.0) == FlatVolSurface(_grid().get_vol(95.0, 0.7, 100.0))
    assert FlatVolSurface(0.2).flattened(3.0) is not None


def test_flat_rate_is_a_one_node_curve():
    c = FlatRateCurve(0.03)
    assert c.node_values == (0.03,)
    out = c.with_node_values([0.04])
    assert out == FlatRateCurve(0.04) and c.rate == 0.03
    kept = c.adjusted(0.001).with_node_values([0.04])
    assert (kept.rate, kept.zero_shift) == (0.04, 0.001)
    with pytest.raises(ValidationError):
        c.with_node_values([0.01, 0.02])


def test_rate_flattened_is_the_flat_curve_at_the_tenor_zero_rate():
    c = FlatRateCurve(0.03)
    assert c.flattened(1.0) is c
    shifted = c.adjusted(0.0015)
    assert shifted.flattened(1.0) == FlatRateCurve(shifted.get_rate(1.0))
    z = ZeroCurve(PILLARS)
    assert z.flattened(2.0) == FlatRateCurve(z.get_rate(2.0))


def test_flat_dividend_is_a_one_node_curve_and_keeps_its_bound():
    q = FlatDividendYield(0.02)
    assert q.node_values == (0.02,)
    assert q.with_node_values([0.03]) == FlatDividendYield(0.03)
    loose = FlatDividendYield(1.5, bound=None)
    assert loose.with_node_values([1.7]) == FlatDividendYield(1.7, bound=None)
    assert q.adjusted(0.01).with_node_values([0.03]).q_shift == 0.01
    with pytest.raises(ValidationError):
        q.with_node_values([2.0])                  # the bound still applies


def test_carry_flattened_is_the_flat_yield_at_the_dividend_view():
    r = FlatRateCurve(0.02)
    q = FlatDividendYield(0.02)
    assert q.flattened(1.0, r) is q
    shifted = q.adjusted(0.01)
    assert shifted.flattened(1.0, r) == FlatDividendYield(shifted.dividend_yield(1.0, r))
    loose = FlatDividendYield(1.5, bound=None).adjusted(0.1)
    assert loose.flattened(1.0, r) == FlatDividendYield(1.6, bound=None)
    dc = DividendCurve([0.5, 1.0, 2.0], [0.01, 0.02, 0.03])
    assert dc.flattened(1.5, r) == FlatDividendYield(float(dc.dividend_yield(1.5, r)))
    cc = CarryCurve([(0.5, 0.004), (1.0, 0.01), (2.0, 0.018)])
    assert cc.flattened(1.5, r) == FlatDividendYield(float(cc.dividend_yield(1.5, r)))
    fc = FlatCarryYield(0.01)
    assert fc.flattened(1.0, r) == FlatDividendYield(float(fc.dividend_yield(1.0, r)))


def test_flat_dividend_yield_is_frozen():
    q = FlatDividendYield(0.02)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.div_yield = 0.03
    assert hash(q) == hash(FlatDividendYield(0.02))
    assert copy.deepcopy(q) == q and pickle.loads(pickle.dumps(q)) == q


# =========================================================================== grid node ops (volmodels)


def _grid(**kw):
    return GridVolSurface(strikes=[80.0, 100.0, 120.0], maturities=[0.5, 1.0],
                          iv_grid=np.array([[0.25, 0.2, 0.22], [0.24, 0.21, 0.215]]), **kw)


def test_grid_node_ops():
    g = _grid()
    nv = g.node_values
    assert isinstance(nv, np.ndarray) and np.array_equal(nv, g.iv_grid)
    nv[0, 0] = 9.0
    assert g.iv_grid[0, 0] == 0.25                 # a copy
    new = np.array(g.iv_grid) + 0.01
    out = g.with_node_values(new)
    assert type(out) is GridVolSurface and np.array_equal(out.iv_grid, new)
    assert out.strikes == g.strikes and out.maturities == g.maturities
    assert _grid(iv_shift=0.01).with_node_values(new).iv_shift == 0.01
    with pytest.raises(ValidationError, match="iv_scale"):
        _grid(iv_scale=1.1).with_node_values(new)
    with pytest.raises(ValidationError):
        g.with_node_values(new[:1])


# =========================================================================== CarryCurve.from_dividend_yields


def test_carry_curve_from_dividend_yields_is_the_replay_node_arithmetic():
    times, yields, r0 = [0.3, 0.8, 1.6], [0.031, 0.018, -0.004], 0.0213
    got = CarryCurve.from_dividend_yields(times, yields, r0)
    want = CarryCurve([(float(t), (r0 - float(q)) * float(t)) for t, q in zip(times, yields)])
    assert got.nodes == want.nodes
    assert (got.interpolation, got.extrapolation) == (want.interpolation, want.extrapolation)
    u = np.linspace(0.05, 3.0, 23)
    assert np.array_equal(got.carry_yield(u, FlatRateCurve(r0)), want.carry_yield(u, FlatRateCurve(r0)))


# =========================================================================== describe() (execution fingerprints)


def _frozen_vol_summary(surface):
    """Verbatim pre-T9 quantark.execution.greeks._vol_summary (on the surface)."""
    if isinstance(surface, FlatVolSurface):
        if surface.iv_scale == 1.0 and surface.iv_shift == 0.0:
            return float(surface.volatility)
        return ("iv_adjusted", float(surface.volatility), float(surface.iv_scale), float(surface.iv_shift))
    if (isinstance(surface, TermVolSurface) and surface.iv_scale == 1.0 and surface.iv_shift == 0.0
            and surface.interpolation is VolInterpolation.LINEAR_TOTAL_VARIANCE
            and surface.extrapolation is VolExtrapolation.FLAT_TOTAL_IMPLIED_VOL):
        return (tuple(float(t) for t in surface.times),
                tuple(float(v) for v in surface.vols))
    return surface


def _frozen_unadjusted_rate(curve):
    if isinstance(curve, FlatRateCurve):
        return float(curve.rate)
    if hasattr(curve, "pillars") and callable(getattr(curve, "with_pillars", None)):
        anchor = getattr(curve, "valuation_date", None)
        return (type(curve).__qualname__,
                tuple((float(t), float(r)) for t, r in curve.pillars),
                str(getattr(getattr(curve, "interpolation", None), "value", "")),
                str(getattr(getattr(curve, "extrapolation", None), "value", "")),
                anchor.isoformat() if anchor is not None else None)
    return curve


def _frozen_rate_summary(curve):
    """Verbatim pre-T9 quantark.execution.greeks._rate_curve_summary."""
    shift = getattr(curve, "zero_shift", 0.0)
    if isinstance(shift, (int, float)) and shift != 0.0:
        return ("zero_shift", _frozen_unadjusted_rate(curve), float(shift))
    return _frozen_unadjusted_rate(curve)


def _frozen_div_summary(dy):
    """Verbatim pre-T9 quantark.execution.greeks._div_summary (on the carry object)."""
    if dy is None:
        return 0.0
    if isinstance(dy, FlatDividendYield) and dy.q_shift == 0.0:
        return float(dy.div_yield)
    if (isinstance(dy, DividendCurve) and dy.q_shift == 0.0
            and dy.interpolation is CurveInterpolation.LINEAR_ZERO
            and dy.extrapolation is CarryExtrapolation.FLAT_CARRY_YIELD):
        return (tuple(float(t) for t in dy.times),
                tuple(float(y) for y in dy.yields))
    return dy


_TERM = TermVolSurface(times=[0.5, 1.0, 2.0], vols=[0.2, 0.22, 0.25])
_VOLS = {
    "flat": FlatVolSurface(0.2),
    "flat_int": FlatVolSurface(1),
    "flat_adjusted": FlatVolSurface(0.2).adjusted(shift=0.01, scale=1.1),
    "term": _TERM,
    "term_linear_vol": TermVolSurface(times=[0.5, 1.0], vols=[0.2, 0.25], interpolation=VolInterpolation.LINEAR_VOL),
    "term_adjusted": _TERM.adjusted(shift=0.01),
    "grid": _grid(),
}
_RATES = {
    "flat": FlatRateCurve(0.0356),
    "flat_shifted": FlatRateCurve(0.03).adjusted(1e-4),
    "zero": ZeroCurve(PILLARS),
    "zero_anchor": ZeroCurve(PILLARS, interpolation=CurveInterpolation.LINEAR_ZERO,
                             valuation_date=datetime(2026, 3, 2)),
    "legacy_linear": ZeroCurve(PILLARS, CurveInterpolation.LINEAR_ZERO, RateExtrapolation.FLAT_ZERO_RATE),
    "legacy_shifted": ZeroCurve(PILLARS, CurveInterpolation.LOG_LINEAR_DF,
                                RateExtrapolation.FLAT_ZERO_RATE).parallel_shifted(2e-4),
    "monotone_shifted": ZeroCurve(PILLARS, interpolation=CurveInterpolation.MONOTONE_CONVEX).parallel_shifted(1e-4),
    "rolled": FlatRateCurve(0.03).rolled(0.1),
    "rolled_shifted": FlatRateCurve(0.03).rolled(0.1).adjusted(1e-4),
}
_DIVS = {
    "flat": FlatDividendYield(0.012),
    "flat_zero": FlatDividendYield(0.0),
    "flat_shifted": FlatDividendYield(0.012).adjusted(0.001),
    "curve": DividendCurve([0.5, 1.0], [0.01, 0.02]),
    "curve_log": DividendCurve([0.5, 1.0], [0.01, 0.02], interpolation=CurveInterpolation.LOG_LINEAR_DF),
    "curve_shifted": DividendCurve([0.5, 1.0], [0.01, 0.02]).adjusted(0.001),
    "carry": CarryCurve([(0.5, 0.004), (1.0, 0.01)]),
    "flat_carry": FlatCarryYield(0.01),
}


@pytest.mark.parametrize("name", sorted(_VOLS))
def test_vol_describe_is_the_pre_t9_summary(name):
    s = _VOLS[name]
    got, want = s.describe(), _frozen_vol_summary(s)
    assert got == want and type(got) is type(want)
    if got is not s:
        assert repr(got) == repr(want)


@pytest.mark.parametrize("name", sorted(_RATES))
def test_rate_describe_is_the_pre_t9_summary(name):
    c = _RATES[name]
    got, want = c.describe(), _frozen_rate_summary(c)
    assert got == want and type(got) is type(want) and repr(got) == repr(want)


@pytest.mark.parametrize("name", sorted(_DIVS))
def test_carry_describe_is_the_pre_t9_summary(name):
    d = _DIVS[name]
    got, want = d.describe(), _frozen_div_summary(d)
    assert got == want and type(got) is type(want)
    if got is not d:
        assert repr(got) == repr(want)


def test_execution_summaries_read_describe():
    from types import SimpleNamespace

    from quantark.execution.greeks import _div_summary, _rate_curve_summary, _vol_summary

    for s in _VOLS.values():
        assert repr(_vol_summary(SimpleNamespace(vol_surface=s))) == repr(_frozen_vol_summary(s))
    for c in _RATES.values():
        assert repr(_rate_curve_summary(c)) == repr(_frozen_rate_summary(c))
    for d in list(_DIVS.values()) + [None]:
        assert repr(_div_summary(SimpleNamespace(div_yield=d))) == repr(_frozen_div_summary(d))
    view = _StickyMoneynessView(FlatVolSurface(0.2), 100.0, 101.0)
    assert _vol_summary(SimpleNamespace(vol_surface=view)) is view


# =========================================================================== CP3: anchored adjusted


def _monotone():
    return ZeroCurve(PILLARS, interpolation=CurveInterpolation.MONOTONE_CONVEX)


def test_adjusted_keeps_the_anchored_monotone_form():
    anchored = _monotone().parallel_shifted(1e-3)
    assert anchored.knots() == ()
    out = anchored.adjusted(5e-4)
    assert out.knots() == ()                       # the anchored form is kept: no pillars reappear
    ref = _monotone().parallel_shifted(1e-3 + 5e-4)
    assert out.zero_shift == ref.zero_shift
    for t in GRID_T[1:]:
        assert out.get_rate(t) == ref.get_rate(t)
        assert out.get_discount_factor(t) == ref.get_discount_factor(t)
    arr = np.array(GRID_T[1:])
    assert np.array_equal(out.get_discount_factor(arr), ref.get_discount_factor(arr))   # anchored is array-aware


def test_adjusted_of_an_unanchored_curve_is_unchanged():
    plain = _monotone().adjusted(1e-3)             # the plain wrapper arithmetic (FX rho etc.), knots kept
    assert plain.knots() == _monotone().knots()
    assert plain.adjusted(5e-4).knots() == _monotone().knots()


# =========================================================================== CP3: sticky view adjustment + copies


def test_sticky_view_exposes_its_adjustment():
    base = FlatVolSurface(0.2)
    plain = _StickyMoneynessView(base, 100.0, 105.0)
    assert (plain.iv_scale, plain.iv_shift) == (1.0, 0.0)
    adj = plain.adjusted(shift=0.01, scale=1.2)
    assert (adj.iv_scale, adj.iv_shift) == (1.2, 0.01)
    over_adjusted = _StickyMoneynessView(base.adjusted(shift=0.02, scale=1.5), 100.0, 105.0)
    assert (over_adjusted.iv_scale, over_adjusted.iv_shift) == (1.5, 0.02)       # the base's, as delegated before
    both = over_adjusted.adjusted(shift=0.01, scale=2.0)
    assert (both.iv_scale, both.iv_shift) == (1.5 * 2.0, 0.02 * 2.0 + 0.01)       # composed: base then view
    with pytest.raises(AttributeError):
        both.iv_scale = 3.0


def test_require_unadjusted_refuses_an_adjusted_sticky_view():
    base = _grid()
    require_unadjusted_model_surface(_StickyMoneynessView(base, 100.0, 105.0), "test")   # unadjusted: fine
    with pytest.raises(MarketDataError):
        require_unadjusted_model_surface(_StickyMoneynessView(base, 100.0, 105.0).adjusted(shift=0.01), "test")
    with pytest.raises(MarketDataError):
        require_unadjusted_model_surface(_StickyMoneynessView(base, 100.0, 105.0).scaled(1.1), "test")
    with pytest.raises(MarketDataError):
        require_unadjusted_model_surface(_StickyMoneynessView(_grid(iv_shift=0.01), 100.0, 105.0), "test")


@pytest.mark.parametrize("adjusted", [False, True])
@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
def test_sticky_view_copies_and_pickles(adjusted, how):
    view = _StickyMoneynessView(_TERM, 100.0, 104.0)
    if adjusted:
        view = view.adjusted(shift=0.01, scale=1.1)
    clone = {"copy": copy.copy, "deepcopy": copy.deepcopy,
             "pickle": lambda v: pickle.loads(pickle.dumps(v))}[how](view)
    assert type(clone) is _StickyMoneynessView and clone is not view
    assert (clone.iv_scale, clone.iv_shift) == (view.iv_scale, view.iv_shift)
    for k in (80.0, 100.0, 125.0):
        for t in (0.3, 1.0, 2.5):
            assert clone.get_vol(k, t, 104.0) == view.get_vol(k, t, 104.0)
    if not adjusted:
        assert clone.times == view.times          # the unadjusted view still delegates
