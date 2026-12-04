import pytest

from quantark.asset.equity.report.autocallable_risk_report import _shifted_div
from quantark.param.carry import FlatDividendYield, DividendCurve
from quantark.param.vol import FlatVolSurface
from quantark.param import TermVolSurface


# 0.19.0 (T10, sanctioned move 1): the report's implied-vol / implied-dividend window steps (BucketedVolSurface,
# BucketedDividendYield) are removed; bucketed vega / rho-q bump pillars of the params pillar form instead.


def test_pillar_vol_bump_moves_the_bumped_pillar_and_holds_the_others():
    pillar = FlatVolSurface(volatility=0.2).with_knots([0.5, 1.0])
    bumped = pillar.pillar_bumped(0.5, 0.05)

    assert bumped.get_vol(100.0, 0.25, 100.0) == pytest.approx(0.25)   # flat below the first pillar
    assert bumped.get_vol(100.0, 1.0, 100.0) == pytest.approx(0.2)     # the other pillar is held


def test_pillar_dividend_bump_allows_signed_carry():
    pillar = FlatDividendYield(div_yield=0.01).with_knots([0.5, 1.0])
    bumped = pillar.pillar_bumped(0.5, -0.02)

    assert bumped.dividend_yield(0.25) == pytest.approx(-0.01)  # no zero floor
    assert bumped.dividend_yield(1.0) == pytest.approx(0.01)


def test_scaled_vol_surface_scales_term_structure():
    base = TermVolSurface(times=[0.5, 1.0], vols=[0.2, 0.3])
    scaled = base.adjusted(scale=1.1)            # 0.19.0: the report's removed scale wrapper is the iv_scale field

    assert scaled.get_vol(100.0, 0.75, 100.0) == pytest.approx(0.2978814082, rel=1e-6)


def test_shifted_dividend_yield_applies_parallel_shift():
    base = DividendCurve(times=[0.5, 1.0], yields=[0.02, 0.03])
    shifted = _shifted_div(base, 0.01)          # 0.19.0: the report's shift is the params adjusted operation
    shifted_down = _shifted_div(base, -0.05)

    assert shifted.dividend_yield(0.75) == pytest.approx(0.035)
    assert shifted_down.dividend_yield(0.75) == pytest.approx(-0.025)  # no zero floor
