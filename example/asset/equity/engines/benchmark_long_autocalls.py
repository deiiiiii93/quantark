"""Compare two checkouts with the same interpreter, synthetic trades, and public pricing API.

Run from the candidate root: python example/asset/equity/engines/benchmark_long_autocalls.py BASE_DIR
BASE_DIR can be a git archive of just quantark/. Workers alternate; JIT and one warm-up per cell are excluded.
Use --moving-spot to force new spatial grids. No worker ever receives the other worker's prices or grids.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter


def worker(root):
    from datetime import datetime
    import quantark
    from quantark.asset.equity.engine.pde import KOResetSnowballPDESolver, PhoenixPDESolver, SnowballPDESolver
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.product.option.phoenix_helpers import create_standard_phoenix
    from quantark.asset.equity.product.option.snowball_helpers import create_ko_reset_snowball, create_standard_snowball
    from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.priceenv import PricingEnvironment
    from quantark.util.enum import ObservationType

    if Path(quantark.__file__).resolve().parents[1] != root:
        raise RuntimeError(f"Wrong import: {quantark.__file__}")
    for line in sys.stdin:
        name, years, monitoring, accuracy, repeats = json.loads(line)
        env = PricingEnvironment(spot_quote=SpotQuote(spot=100.), vol_surface=FlatVolSurface(volatility=0.22),
                                 rate_curve=FlatRateCurve(rate=0.02), div_yield=FlatDividendYield(div_yield=0.03),
                                 valuation_date=datetime(2026, 1, 5))
        terms = dict(ko_barrier=103., ki_barrier=75., num_observations=12 * years)
        if monitoring == "daily":
            days = env.bus_days_in_year
            terms.update(ki_observation_type=ObservationType.DISCRETE, ki_continuous=False,
                         ki_observation_dates=[day / days for day in range(1, days * years + 1)])
        if name == "Phoenix":
            engine = PhoenixPDESolver
            trade = create_standard_phoenix(100., 100., years, memory_coupon=True, coupon_rate=0.01,
                                             coupon_barrier=85., **terms)
        elif name == "Reset":
            engine = KOResetSnowballPDESolver
            trade = create_ko_reset_snowball(100., 100., maturity_pre=years - 1, maturity_post=years,
                                             pre_ko_barrier=103., post_ko_barrier=95., ki_barrier=75.,
                                             ki_continuous=monitoring == "continuous")
        else:
            engine = SnowballPDESolver
            trade = create_standard_snowball(100., 100., years, **terms)
        params = PDEParams(accuracy=accuracy)
        for index in range(repeats + 1):
            env.spot_quote.spot = float(input())
            solver = engine(params=params)
            start = perf_counter()
            price = solver.price(trade, env)
            elapsed = (perf_counter() - start) * 1000
            greeks = solver.calculate_greeks(trade, env) if index == 0 else {}
            print(json.dumps([elapsed, price, greeks], allow_nan=False), flush=True)


def compare(args):
    roots = (args.base.resolve(), Path.cwd().resolve())
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    env.pop("QUANTARK_PDE_MARCH_BACKEND", None)
    workers = []
    try:
        for root in roots:
            workers.append(subprocess.Popen([sys.executable, __file__, "--worker", str(root)],
                                            env=dict(env, PYTHONPATH=str(root)),
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1))
        for years in args.years:
            for name in ("Snowball", "Phoenix", "Reset"):
                for monitoring in ("continuous", "daily"):
                    cell = [name, years, monitoring, args.accuracy, args.repeats]
                    for process in workers:
                        print(json.dumps(cell), file=process.stdin, flush=True)
                    timings = {process: [] for process in workers}
                    for index in range(args.repeats + 1):
                        results = []
                        for process in workers[::1 if index % 2 else -1]:
                            spot = 100. + index * 0.07 if args.moving_spot else 100.
                            print(spot, file=process.stdin, flush=True)
                            elapsed, price, greeks = json.loads(process.stdout.readline())
                            results.append((price, greeks))
                            if index:
                                timings[process].append(elapsed)
                        if results[0] != results[1]:
                            raise ValueError(f"{cell}: price/Greek mismatch {results}")
                    before, after = map(median, timings.values())
                    print(f"{years}Y {name:9} {monitoring:10} {before:7.2f} -> {after:7.2f} ms  {before / after:.2f}x",
                          flush=True)
    finally:
        for process in workers:
            process.stdin.close()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--accuracy", default="standard", choices=("fast", "standard", "high"))
    parser.add_argument("--years", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--moving-spot", action="store_true")
    options = parser.parse_args()
    if options.worker:
        worker(options.base.resolve())
    else:
        compare(options)
