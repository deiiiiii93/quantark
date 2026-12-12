"""Time a fresh engine and its public price call on the same contract and market for every repeat."""

import argparse
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter

import quantark
from quantark.asset.equity.engine.quad import (
    PhoenixQuadEngine, PhoenixQuadEngineV2, SnowballQuadEngine, SnowballQuadEngineV2,
)
from quantark.asset.equity.product.option import PhoenixOption, SnowballOption
from quantark.asset.equity.product.option.phoenix_config import CouponBarrierConfig
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import CouponPayType, ObservationType


def case(years, phoenix, monitoring, memory=False):
    market = PricingEnvironment(
        spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.22),
        rate_curve=FlatRateCurve(rate=0.025), div_yield=FlatDividendYield(div_yield=0.035),
        valuation_date=datetime(2024, 1, 2),
    )
    monthly = [month / 12 for month in range(3, 12 * years + 1)]
    continuous = monitoring == 'continuous'
    dates = monthly if monitoring == 'monthly' else [day / 252 for day in range(1, 252 * years + 1)]
    terms = dict(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, maturity=float(years),
        barrier_config=BarrierConfig(
            ko_barrier=103.0, ko_rate=0.0 if phoenix else 0.12,
            ko_observation_type=ObservationType.DISCRETE, ko_observation_dates=monthly,
            ki_barrier=75.0, ki_continuous=continuous,
            ki_observation_type=ObservationType.CONTINUOUS if continuous else ObservationType.DISCRETE,
            ki_observation_dates=None if continuous else dates,
        ),
        payoff_config=PayoffConfig(rebate_rate=0.0 if phoenix else 0.12, include_principal=True),
    )
    if phoenix:
        coupon = CouponBarrierConfig(coupon_barrier=80.0, coupon_rate=0.01, coupon_pay_type=CouponPayType.INSTANT,
                                     memory_coupon=memory)
        return PhoenixOption(**terms, coupon_config=coupon), market
    return SnowballOption(**terms), market


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--years', type=int, nargs='+', default=[3, 5])
    parser.add_argument('--monitoring', choices=['daily', 'monthly', 'continuous'], default='daily')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--memory', action='store_true', help='Run only Phoenix with coupon memory enabled')
    args = parser.parse_args()
    if args.repeats < 1 or min(args.years) < 1:
        parser.error('years and repeats must be positive')
    print(f'Loaded {Path(quantark.__file__).resolve()}')
    for years in args.years:
        for phoenix, engines in [(False, (SnowballQuadEngine, SnowballQuadEngineV2)),
                                 (True, (PhoenixQuadEngine, PhoenixQuadEngineV2))]:
            if args.memory and not phoenix:
                continue
            product, market = case(years, phoenix, args.monitoring, args.memory)
            for engine in engines:
                reference = engine().price(product, market)
                times = []
                for _ in range(args.repeats):
                    start = perf_counter()
                    value = engine().price(product, market)
                    times.append(1000 * (perf_counter() - start))
                    if value != reference:
                        raise ValueError(f'Non-reproducible price: {value} vs {reference}')
                name = engine.__name__ + ('-memory' if args.memory else '')
                print(years, args.monitoring, name, f'{reference:.17g}', f'{median(times):.3f} ms', flush=True)


if __name__ == '__main__':
    main()
