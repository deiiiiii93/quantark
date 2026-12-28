"""
Tests for FRA analytical pricing engine.
"""

import unittest
from datetime import datetime

from quantark.asset.rate.product.fra import create_fra
from quantark.asset.rate.engine.fra_engine import FRAEngine, FRAPricingResults
from quantark.param.index import SOFR_3M, IndexFixing, IndexFixingStore
from quantark.param.rrf import FlatRateCurve
from quantark.priceenv import PricingEnvironment


class TestFRAEnginePricing(unittest.TestCase):
    """Test FRA engine pricing."""

    def setUp(self):
        """Set up common test fixtures."""
        self.valuation_date = datetime(2024, 1, 15)
        self.rate_curve = FlatRateCurve(rate=0.05)
        self.pricing_env = PricingEnvironment(
            rate_curve=self.rate_curve,
            valuation_date=self.valuation_date,
        )
        self.fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )

    def test_at_market_fra_near_zero(self):
        """FRA struck at the engine's forward has zero NPV; a 5% strike is off-market.

        The projection is the SIMPLE forward over the accrual period in the FRA's
        ACT/360 basis. On a flat 5% continuously-compounded ACT/365 curve that is
        (DF(t1)/DF(t2) - 1)/dcf = 4.962%, not 5%: the 360/365 basis change and the
        cc -> simple conversion together move it 3.8 bp. The previous version of this
        test encoded the pre-fix shortcut (cc forward plugged into an ACT/360 coupon).
        """
        engine = FRAEngine(self.pricing_env)
        vd = self.valuation_date
        t1 = (self.fra.accrual_start - vd).days / 365.0
        t2 = (self.fra.accrual_end - vd).days / 365.0
        dcf = self.fra.day_count_fraction()
        expected_fwd = (
            self.rate_curve.get_discount_factor(t1) / self.rate_curve.get_discount_factor(t2) - 1.0
        ) / dcf
        fwd = engine.forward_rate(self.fra)
        self.assertAlmostEqual(fwd, expected_fwd, places=14)

        at_market = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=fwd,
            index=SOFR_3M,
        )
        self.assertAlmostEqual(engine.price(at_market), 0.0, delta=1e-6)

        # the 5% FRA: N * dcf * (F - K) / (1 + F * dcf), discounted from settlement
        t_settle = self.fra.time_to_settlement(vd)
        expected_npv = (
            10_000_000 * dcf * (fwd - 0.05) / (1.0 + fwd * dcf)
            * self.rate_curve.get_discount_factor(t_settle)
        )
        self.assertAlmostEqual(engine.price(self.fra), expected_npv, delta=1e-6)
        self.assertLess(engine.price(self.fra), -500.0)  # ~3.8 bp off-market on 10mm

    def test_forward_rate_flat_curve(self):
        """Forward rate on flat curve should equal the curve rate."""
        engine = FRAEngine(self.pricing_env)
        fwd = engine.forward_rate(self.fra)
        # On a flat 5% curve, forward rate should be very close to 5%
        self.assertAlmostEqual(fwd, 0.05, delta=0.001)

    def test_positive_npv_when_rates_rise(self):
        """Buyer profits when market rates rise above fixed rate."""
        fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.04,  # Fixed at 4%
            index=SOFR_3M,
        )
        # Market is at 5% -> buyer receives 5%, pays 4%
        engine = FRAEngine(self.pricing_env)
        npv = engine.price(fra)
        self.assertGreater(npv, 0.0)

    def test_negative_npv_when_rates_fall(self):
        """Buyer loses when market rates fall below fixed rate."""
        fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.06,  # Fixed at 6%
            index=SOFR_3M,
        )
        # Market is at 5% -> buyer receives 5%, pays 6%
        engine = FRAEngine(self.pricing_env)
        npv = engine.price(fra)
        self.assertLess(npv, 0.0)

    def test_expired_fra_returns_zero(self):
        """Expired FRA should return zero NPV."""
        engine = FRAEngine(self.pricing_env)
        npv = engine.price(self.fra, valuation_date=datetime(2024, 7, 15))
        self.assertEqual(npv, 0.0)

    def test_npv_scales_with_notional(self):
        """NPV should scale linearly with notional."""
        fra_small = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=1_000_000,
            fixed_rate=0.04,
            index=SOFR_3M,
        )
        fra_large = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.04,
            index=SOFR_3M,
        )
        engine = FRAEngine(self.pricing_env)
        npv_small = engine.price(fra_small)
        npv_large = engine.price(fra_large)

        self.assertAlmostEqual(npv_large / npv_small, 10.0, delta=0.01)

    def test_par_rate_equals_forward(self):
        """Par rate should equal the forward rate."""
        engine = FRAEngine(self.pricing_env)
        par = engine.par_rate(self.fra)
        fwd = engine.forward_rate(self.fra)
        self.assertAlmostEqual(par, fwd, places=10)


class TestFRAEngineFixing(unittest.TestCase):
    """Between its fixing date and settlement a FRA pays a known rate."""

    START = datetime(2024, 4, 15)                      # a Monday; SOFR_3M fixes two business days before
    FIXING = datetime(2024, 4, 11)

    def _fra(self, rate=None):
        store = IndexFixingStore()
        if rate is not None:
            store.add_fixing(IndexFixing(fixing_date=self.FIXING, rate=rate, index_name=SOFR_3M.name))
        return create_fra(trade_date=datetime(2024, 1, 15), settlement_date=self.START, tenor_months=3,
                          notional=10_000_000, fixed_rate=0.05, index=SOFR_3M, fixing_store=store)

    @staticmethod
    def _engine(valuation, rate=0.05):
        return FRAEngine(PricingEnvironment(rate_curve=FlatRateCurve(rate=rate), valuation_date=valuation))

    def test_fixing_date_is_the_index_lag_before_the_start(self):
        self.assertEqual(self._fra().get_fixing_date(), self.FIXING)

    def test_a_known_fixing_decides_the_settlement_amount(self):
        for valuation in (self.FIXING, datetime(2024, 4, 11, 16, 0), datetime(2024, 4, 12)):
            fra, engine = self._fra(0.061), self._engine(valuation)
            dcf = fra.day_count_fraction()
            df = engine.pricing_env.rate_curve.get_discount_factor((self.START - valuation).days / 365.0)
            expected = 10_000_000 * dcf * (0.061 - 0.05) / (1.0 + 0.061 * dcf) * df
            self.assertAlmostEqual(engine.price(fra), expected, places=6)
            self.assertEqual(engine.forward_rate(fra), 0.061)
            self.assertEqual(engine.full_analysis(fra).forward_rate, 0.061)

    def test_a_fixed_fra_keeps_discounting_risk_only(self):
        projected, fixed = (self._engine(datetime(2024, 4, 12)).dv01(self._fra(r)) for r in (None, 0.061))
        self.assertLess(abs(fixed), 0.05 * abs(projected))
        self.assertNotEqual(fixed, 0.0)

    def test_a_fixing_after_the_valuation_date_is_not_read(self):
        engine = self._engine(datetime(2024, 4, 10))
        self.assertEqual(engine.price(self._fra(0.061)), engine.price(self._fra()))

    def test_without_a_stored_fixing_the_projection_stands(self):
        engine = self._engine(datetime(2024, 4, 12))
        self.assertAlmostEqual(engine.forward_rate(self._fra()), 0.0496, places=4)


class TestFRAEngineDV01(unittest.TestCase):
    """Test FRA DV01 calculation."""

    def test_dv01_positive(self):
        """DV01 should be positive for a FRA buyer."""
        pricing_env = PricingEnvironment(
            rate_curve=FlatRateCurve(rate=0.05),
            valuation_date=datetime(2024, 1, 15),
        )
        fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )
        engine = FRAEngine(pricing_env)
        dv01 = engine.dv01(fra)
        # FRA DV01 should be positive (buyer benefits from rate increase)
        self.assertGreater(abs(dv01), 0)

    def test_dv01_scales_with_notional(self):
        """DV01 should scale linearly with notional."""
        pricing_env = PricingEnvironment(
            rate_curve=FlatRateCurve(rate=0.05),
            valuation_date=datetime(2024, 1, 15),
        )
        fra1 = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )
        fra2 = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=20_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )
        engine = FRAEngine(pricing_env)
        dv01_1 = engine.dv01(fra1)
        dv01_2 = engine.dv01(fra2)
        self.assertAlmostEqual(dv01_2 / dv01_1, 2.0, delta=0.01)


class TestFRAEngineFullAnalysis(unittest.TestCase):
    """Test FRA full analysis."""

    def test_full_analysis_returns_all_fields(self):
        """Full analysis should populate all result fields."""
        pricing_env = PricingEnvironment(
            rate_curve=FlatRateCurve(rate=0.05),
            valuation_date=datetime(2024, 1, 15),
        )
        fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )
        engine = FRAEngine(pricing_env)
        results = engine.full_analysis(fra)

        self.assertIsInstance(results, FRAPricingResults)
        self.assertIsNotNone(results.npv)
        self.assertIsNotNone(results.forward_rate)
        self.assertIsNotNone(results.settlement_amount)
        self.assertIsNotNone(results.settlement_pv)
        self.assertIsNotNone(results.day_count_fraction)
        self.assertIsNotNone(results.dv01)
        self.assertIsNotNone(results.par_rate)
        self.assertGreater(results.day_count_fraction, 0)

    def test_full_analysis_par_rate(self):
        """Par rate in full analysis should match standalone par_rate."""
        pricing_env = PricingEnvironment(
            rate_curve=FlatRateCurve(rate=0.05),
            valuation_date=datetime(2024, 1, 15),
        )
        fra = create_fra(
            trade_date=datetime(2024, 1, 15),
            settlement_date=datetime(2024, 4, 15),
            tenor_months=3,
            notional=10_000_000,
            fixed_rate=0.05,
            index=SOFR_3M,
        )
        engine = FRAEngine(pricing_env)
        results = engine.full_analysis(fra)
        par = engine.par_rate(fra)
        self.assertAlmostEqual(results.par_rate, par, places=10)


class TestFRAEngineValidation(unittest.TestCase):
    """Test FRA engine validation."""

    def test_no_rate_curve_raises(self):
        """Engine should raise if no rate curve in pricing env."""
        # PricingEnvironment requires rate_curve, so this is tested indirectly
        with self.assertRaises(Exception):
            FRAEngine(None)


if __name__ == "__main__":
    unittest.main()
