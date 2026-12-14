"""RFQService: a target the bounds do not bracket is searched for inside them (a price that is not monotone in the
unknown, such as a knock-out call in vol)."""
import pytest

from quantark.asset.equity.engine.analytical import BarrierAnalyticalEngine
from quantark.asset.equity.product.option import BarrierOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.rfq import (RFQInputMode, RFQObjectInput, RFQRequest, RFQService, RFQTarget, RFQTargetLabel,
                          RFQUnknownSpec)
from quantark.util.enum import BarrierType, OptionType
from quantark.util.exceptions import PricingError
from datetime import datetime


def _env(vol):
    t = datetime(2026, 12, 14)
    return PricingEnvironment(rate_curve=FlatRateCurve(rate=0.02), valuation_date=t,
                              spot_quote=SpotQuote(spot=100.0, timestamp=t), vol_surface=FlatVolSurface(volatility=vol),
                              div_yield=FlatDividendYield(div_yield=0.0))


PRODUCT = BarrierOption(strike=100.0, option_type=OptionType.CALL, maturity=1.0, barrier=130.0,
                        barrier_type=BarrierType.UP_OUT)
ENGINE = BarrierAnalyticalEngine()


def _request(target, guess=None, lower=0.02, upper=1.0):
    return RFQRequest(input_mode=RFQInputMode.OBJECT,
                      object_input=RFQObjectInput(product=PRODUCT, pricing_env=_env(0.2), engine=ENGINE),
                      unknown=RFQUnknownSpec(field_path="vol", lower_bound=lower, upper_bound=upper,
                                             initial_guess=guess),
                      target=RFQTarget(label=RFQTargetLabel.PRICE, value=target))


def test_hump_has_two_roots_and_the_bounds_do_not_bracket():
    low, peak, high = (ENGINE.price(PRODUCT, _env(v)) for v in (0.02, 0.12, 1.0))
    assert peak > low and peak > high


def test_scan_finds_the_lowest_root_without_a_guess():
    target = ENGINE.price(PRODUCT, _env(0.08))
    quote = RFQService().quote(_request(target))
    assert quote.solved_value == pytest.approx(0.08, abs=1e-6)
    assert quote.engine_summary["bracket"] == "scan"


def test_scan_takes_the_root_nearest_the_guess():
    target = ENGINE.price(PRODUCT, _env(0.08))
    high_root = RFQService().quote(_request(target, guess=0.5)).solved_value
    assert high_root > 0.15
    assert ENGINE.price(PRODUCT, _env(high_root)) == pytest.approx(target, abs=1e-7)


def test_a_bracketed_target_reports_bounds():
    target = ENGINE.price(PRODUCT, _env(0.08))
    quote = RFQService().quote(_request(target, lower=0.02, upper=0.12))
    assert quote.engine_summary["bracket"] == "bounds"


def test_an_unreachable_target_is_still_not_bracketed():
    with pytest.raises(PricingError, match="not bracketed"):
        RFQService().quote(_request(1e6))


def test_scan_can_be_turned_off():
    target = ENGINE.price(PRODUCT, _env(0.08))
    with pytest.raises(PricingError, match="not bracketed"):
        RFQService(bracket_scan_points=0).quote(_request(target))
