"""Forward carry curve tests (spec WP3.1); 0.19.0: the default CarryCurve (LOG_LINEAR_DF + FLAT_FORWARD_CARRY) is
the former forward carry curve, placed in ``div_yield`` itself (no dividend view object)."""
import numpy as np
import pytest

from quantark.param.carry import CarryCurve
from quantark.util.exceptions import ValidationError

NODES = [(0.25, -0.02), (0.5, -0.045), (1.0, -0.10)]  # B(T), q >> r style


def test_carry_interpolation_linear_in_B():
    c = CarryCurve(NODES)
    assert c.carry(0.25) == pytest.approx(-0.02)
    assert c.carry(0.375) == pytest.approx((-0.02 + -0.045) / 2.0)
    assert c.carry(0.0) == 0.0


def test_forward():
    c = CarryCurve(NODES)
    assert c.forward(6000.0, 1.0) == pytest.approx(6000.0 * np.exp(-0.10))


def test_interval_carry_and_degenerate_point():
    c = CarryCurve(NODES)
    assert c.interval_carry(0.25, 0.5) == pytest.approx((-0.045 + 0.02) / 0.25)
    # t1 == t0 -> right-segment slope dB/dt+ (spec convention)
    assert c.interval_carry(0.25, 0.25) == pytest.approx((-0.045 + 0.02) / 0.25)


def test_to_dividend_yield_node_exact():
    # invariant: q(T)*T = r(T)*T - B(T) at every node
    from quantark.param import FlatRateCurve
    r = 0.0356
    c = CarryCurve(NODES)
    for T, B in NODES:
        assert c.dividend_yield(T, FlatRateCurve(rate=r)) * T == pytest.approx(r * T - B, abs=1e-12)


def test_from_forward_nodes_round_trip():
    s0 = 6000.0
    fwd_nodes = [(0.5, 5800.0), (1.0, 5500.0)]
    c = CarryCurve.from_forward_nodes(s0, fwd_nodes)
    for T, F in fwd_nodes:
        assert c.forward(s0, T) == pytest.approx(F)


def test_from_index_futures_consistent_with_implied_yields():
    from quantark.asset.equity.market import (
        IndexFuturesCurve, IndexFuturesQuote,
    )
    from quantark.param import FlatRateCurve

    rate = FlatRateCurve(rate=0.0356)
    curve = IndexFuturesCurve(
        underlying="000852.SH",
        spot=6000.0,
        quotes=[
            IndexFuturesQuote(contract="IM2303", maturity=0.25,
                              price=5850.0, multiplier=200.0),
            IndexFuturesQuote(contract="IM2306", maturity=0.5,
                              price=5700.0, multiplier=200.0),
        ],
    )
    carry = CarryCurve.from_index_futures(curve, rate)
    # B(T) = ln(F/S0) exactly (implied-yield algebra round-trips)
    assert carry.carry(0.25) == pytest.approx(np.log(5850.0 / 6000.0))
    assert carry.carry(0.5) == pytest.approx(np.log(5700.0 / 6000.0))


def test_rejects_duplicate_or_nonpositive_tenors():
    # 0.19.0: CarryCurve takes nodes in any order (it sorts them); a repeated tenor is refused instead
    assert CarryCurve([(0.5, -0.01), (0.25, -0.02)]).nodes == [(0.25, -0.02), (0.5, -0.01)]
    with pytest.raises(ValidationError):
        CarryCurve([(0.5, -0.01), (0.5, -0.02)])
    with pytest.raises(ValidationError):
        CarryCurve([(0.0, 0.0), (0.5, -0.01)])


def test_to_dividend_yield_pointwise_between_and_beyond_nodes():
    # review regression: q must satisfy q(T)*T = r(T)*T - B(T) POINTWISE,
    # not just at nodes (linear-in-q resampling distorts non-flat carry)
    from quantark.param import FlatRateCurve

    r = 0.03
    c = CarryCurve([(0.5, -0.01), (1.0, -0.08), (2.0, -0.10)])
    dy = c                                   # 0.19.0: the curve is the carry object; the rate is passed in
    for T in (0.25, 0.75, 1.4, 2.0, 3.0):  # interpolated + extrapolated
        assert dy.dividend_yield(T, FlatRateCurve(rate=r)) * T == pytest.approx(
            r * T - c.carry(T), abs=1e-14
        )
    # array path (grid samplers): T=0 entry is a discarded placeholder
    arr = dy.dividend_yield(np.array([0.0, 0.75, 3.0]), FlatRateCurve(rate=r))
    assert arr[0] == 0.0
    assert arr[1] * 0.75 == pytest.approx(r * 0.75 - c.carry(0.75), abs=1e-14)
    # metadata carried through
    assert dy.last_observable_tenor == 2.0


# ---------------------------------------------------------------------------
# extended_with: continue this curve past its last node with another curve's
# FORWARD carry (calendar-spread slope), level-matched at the join
# ---------------------------------------------------------------------------
def test_extended_with_appends_the_tail_curve_forward_carry_level_matched():
    im = CarryCurve([(0.1, -0.01), (0.5, -0.06)])
    opt = CarryCurve([(0.25, -0.005), (1.0, -0.035), (2.0, -0.075)])  # a different level
    out = im.extended_with(opt)
    # own nodes untouched
    assert out.carry(0.1) == pytest.approx(-0.01)
    assert out.carry(0.5) == pytest.approx(-0.06)
    assert out.carry(0.3) == pytest.approx(im.carry(0.3))
    # beyond 0.5 the increments are the tail curve's, not its level
    assert out.carry(1.0) == pytest.approx(-0.06 + (opt.carry(1.0) - opt.carry(0.5)))
    assert out.carry(2.0) == pytest.approx(-0.06 + (opt.carry(2.0) - opt.carry(0.5)))
    assert out.interval_carry(1.0, 2.0) == pytest.approx(opt.interval_carry(1.0, 2.0))
    # past the tail curve's last node: flat forward carry of its last segment
    assert out.interval_carry(2.0, 3.0) == pytest.approx(opt.interval_carry(1.0, 2.0))
    assert out.nodes == [(0.1, -0.01), (0.5, -0.06), (1.0, pytest.approx(out.carry(1.0))), (2.0, pytest.approx(out.carry(2.0)))]
    assert out.last_observable_tenor == pytest.approx(0.5)


def test_extended_with_is_a_no_op_when_the_tail_curve_ends_first():
    im = CarryCurve([(0.1, -0.01), (0.5, -0.06)])
    opt = CarryCurve([(0.25, -0.005)])
    out = im.extended_with(opt)
    assert out.nodes == im.nodes
    assert out.interval_carry(0.5, 1.0) == pytest.approx(im.interval_carry(0.1, 0.5))


def test_extended_with_from_a_one_node_curve():
    im = CarryCurve([(0.03, -0.028)])  # a delivery-week front contract alone
    opt = CarryCurve([(0.25, -0.02), (1.0, -0.09)])
    out = im.extended_with(opt)
    assert out.carry(0.03) == pytest.approx(-0.028)
    assert out.carry(1.0) == pytest.approx(-0.028 + (opt.carry(1.0) - opt.carry(0.03)))


# ---------------------------------------------------------------------------
# with_long_slope_tail: the average forward carry from an earlier point to the last node runs on
# ---------------------------------------------------------------------------
def test_long_slope_tail_continues_the_average_forward_carry_from_start():
    out = CarryCurve(NODES).with_long_slope_tail(0.25)
    slope = (-0.10 + 0.02) / 0.75
    for T, B in NODES:
        assert out.carry(T) == B                       # nothing moves up to the last node
    assert out.carry(0.75) == CarryCurve(NODES).carry(0.75)
    for T in (1.5, 2.0, 3.0, 5.0):                     # through the helper node at 2.0 and beyond it
        assert out.carry(T) == pytest.approx(-0.10 + slope * (T - 1.0), abs=1e-14)
    assert out.last_observable_tenor == 1.0


def test_long_slope_tail_from_the_last_but_one_node_is_the_plain_flat_forward_tail():
    plain, out = CarryCurve(NODES), CarryCurve(NODES).with_long_slope_tail(0.5)
    for T in (0.3, 1.0, 1.7, 2.0, 4.0):
        assert out.carry(T) == pytest.approx(plain.carry(T), abs=1e-14)


def test_long_slope_tail_marks_its_helper_node_as_extrapolated():
    from quantark.param.node_roles import NodeRole

    out = CarryCurve(NODES, node_roles=(NodeRole.CALIBRATED,) * 3).with_long_slope_tail(0.25)
    assert out.node_roles == (NodeRole.CALIBRATED,) * 3 + (NodeRole.EXTRAPOLATED,)


@pytest.mark.parametrize("start", [-0.1, 1.0, 1.5, float("nan")])
def test_long_slope_tail_refuses_a_start_outside_the_curve(start):
    with pytest.raises(ValidationError):
        CarryCurve(NODES).with_long_slope_tail(start)


def test_tail_slope_continues_the_given_forward_carry():
    out = CarryCurve(NODES).with_tail_slope(-0.03)
    assert [out.carry(T) for T, _ in NODES] == [B for _, B in NODES]
    for T in (1.5, 2.0, 4.0):
        assert out.carry(T) == pytest.approx(-0.10 - 0.03 * (T - 1.0), abs=1e-14)
    with pytest.raises(ValidationError):
        CarryCurve(NODES).with_tail_slope(float("inf"))
