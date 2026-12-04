"""Scenario-grid build benchmark (spec AC12): build seconds for ~100 positions on one underlying.

Not collected by pytest (no ``test_`` prefix). Run from the repo root:

    python test/execution/benchmark_scenario_grid.py [--positions 100] [--horizon 21] [--json out.json]

The book: European calls/puts (40%), American calls (10%), discrete up-and-out
barrier calls (20%) and discrete-KI snowballs with one to seven months left
(30%), mixed signs, on a flat market with the desk variance profile. It prints
the build time, the split by product type, the gate outcome and the median
lookup time.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time as clock
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone

SHANGHAI = timezone(timedelta(hours=8))
T0 = datetime(2026, 3, 16)
NOW = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)
EXPIRIES = [datetime(2026, 10, 15), datetime(2026, 11, 16), datetime(2026, 12, 15)]


def _monthly(calendar, start, months):
    out = []
    for k in range(1, months + 1):
        month = (start.month - 1 + k) % 12 + 1
        year = start.year + (start.month - 1 + k) // 12
        day = datetime(year, month, min(start.day, 28))
        while not calendar.is_business_day(day):
            day += timedelta(days=1)
        out.append(day)
    return out


def _snowball(calendar, months, ko, ki):
    from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
    from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
    from quantark.asset.equity.product.option.snowball_option import SnowballOption
    from quantark.util.enum.option_enums import ObservationType

    dates = _monthly(calendar, T0, months)
    schedule = lambda level: ObservationSchedule(                                   # noqa: E731
        records=[ObservationRecord(observation_date=d, barrier=level) for d in dates])
    return SnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=T0, exercise_date=dates[-1],
        barrier_config=BarrierConfig(ko_barrier=ko, ko_rate=0.12, ko_observation_type=ObservationType.DISCRETE,
                                     ko_observation_schedule=schedule(ko), ki_barrier=ki,
                                     ki_observation_type=ObservationType.DISCRETE, ki_observation_schedule=schedule(ki)),
        payoff_config=PayoffConfig(rebate_rate=0.12, include_principal=False))


def build_book(n_positions: int):
    """``(portfolio, fixings, sessions)`` of the benchmark book."""
    from quantark.asset.equity.engine.pde import (AmericanPDESolver, BarrierPDESolver, EuropeanPDESolver,
                                                  SnowballPDESolver)
    from quantark.asset.equity.param import PDEParams
    from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
    from quantark.asset.equity.product.option.barrier_option import BarrierOption
    from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
    from quantark.intraday import Fixing, TradingSession, TradingSessionCalendar
    from quantark.intraday.events import resolve_timeline
    from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
    from quantark.portfolio.equity.portfolio import EquityPortfolio
    from quantark.portfolio.equity.position import EquityPosition
    from quantark.priceenv import PricingEnvironment
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.enum.option_enums import BarrierType, ObservationType, OptionType

    calendar = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    sessions = TradingSessionCalendar(name="SSE", tz=SHANGHAI, calendar=calendar,
                                      sessions=(TradingSession(time(9, 30), time(11, 30)),
                                                TradingSession(time(13, 0), time(15, 0))))
    env = PricingEnvironment(rate_curve=FlatRateCurve(0.03), valuation_date=NOW,
                             spot_quote=SpotQuote(100.0, timestamp=NOW), vol_surface=FlatVolSurface(0.20),
                             div_yield=FlatDividendYield(0.01))
    portfolio = EquityPortfolio("benchmark", {"IDX": env})
    fixings = {}
    for k in range(n_positions):
        sign = 1.0 if k % 3 else -1.0
        quantity = sign * (1 + k % 7)
        bucket = k % 10
        expiry = EXPIRIES[k % len(EXPIRIES)]
        if bucket < 4:
            strike = 92.0 + 2.0 * (k % 9)
            product = EuropeanVanillaOption(strike=strike, exercise_date=expiry,
                                            option_type=OptionType.CALL if k % 2 else OptionType.PUT)
            engine = EuropeanPDESolver(PDEParams())
        elif bucket == 4:
            product = AmericanOption(strike=96.0 + (k % 8), option_type=OptionType.CALL, exercise_date=expiry)
            engine = AmericanPDESolver(PDEParams())
        elif bucket < 7:
            barrier = 112.0 + (k % 5)
            monthly = [d for d in _monthly(calendar, datetime(2026, 9, 1), 4) if d <= expiry] + [expiry]
            schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=barrier)
                                                    for d in sorted(set(monthly))])
            product = BarrierOption(strike=100.0, option_type=OptionType.CALL, barrier=barrier,
                                    barrier_type=BarrierType.UP_OUT, exercise_date=expiry,
                                    observation_type=ObservationType.DISCRETE, observation_schedule=schedule)
            engine = BarrierPDESolver(PDEParams())
        else:
            product = _snowball(calendar, months=7 + k % 7, ko=101.0 + (k % 4), ki=72.0 + (k % 6))
            engine = SnowballPDESolver(PDEParams())
        position = EquityPosition(product=product, quantity=quantity, entry_price=0.0, underlying="IDX", engine=engine,
                                  entry_timestamp=NOW, position_id=f"p{k:03d}")
        portfolio.positions[position.position_id] = position
        timeline = resolve_timeline(product, sessions, env)
        past = sorted({e.timestamp for e in timeline.events if e.timestamp < NOW})
        if past:
            fixings[position.position_id] = tuple(Fixing(t, 100.0) for t in past)
    return portfolio, fixings, sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--positions", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=21, help="trading days of daily closes after the session day")
    parser.add_argument("--json", default=None, help="write the measurements to this file")
    parser.add_argument("--gate-spots", default=None,
                        help="comma-separated gate sample spots as fractions of spot0 (default: the GridGate default)")
    args = parser.parse_args()

    from quantark.execution import GridGate, ScenarioGridSpec, build_scenario_grid
    from quantark.intraday import VarianceProfile

    portfolio, fixings, sessions = build_book(args.positions)
    gate = GridGate() if args.gate_spots is None else GridGate(
        sample_spots=tuple(float(v) for v in args.gate_spots.split(",")))
    spec = ScenarioGridSpec(session_calendar=sessions, horizon_trading_days=args.horizon, fixings=fixings, gate=gate,
                            variance_profile=VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,)))
    started = clock.perf_counter()
    grid = build_scenario_grid(portfolio, spec)["IDX"]
    build_seconds = clock.perf_counter() - started

    by_type = defaultdict(lambda: [0, 0.0])
    for p in grid.positions:
        by_type[p.product_type][0] += 1
        by_type[p.product_type][1] += p.solve_seconds
    solve_seconds = sum(p.solve_seconds for p in grid.positions)
    samples = sum(len(p.gate.samples) + p.gate.skipped for p in grid.positions)
    failed = [p.position_id for p in grid.positions if not p.gate.passed]
    moved = [p.position_id for p in grid.positions if p.gate.shared_mesh_failed]
    failing_instants = defaultdict(set)                    # sample instant -> positions with a failing sample there
    for p in grid.positions:
        for s in p.gate.samples:
            if not s.passed:
                failing_instants[s.timestamp.isoformat(timespec="minutes")].add(p.position_id)
    times = []
    stamps = [c.timestamp for c in grid.columns]
    for k in range(500):
        spot = float(grid.spots[0]) * (1.0 + 0.0003 * (k % 600)) + 0.01
        tick = clock.perf_counter()
        grid.query(spot, stamps[k % len(stamps)])
        times.append(clock.perf_counter() - tick)

    result = {
        "positions": args.positions, "covered": len(grid.positions), "uncovered": len(grid.uncovered),
        "columns": len(grid.columns), "spots": len(grid.spots), "build_seconds": round(build_seconds, 2),
        "surface_solve_seconds": round(solve_seconds, 2), "gate_and_other_seconds": round(build_seconds - solve_seconds, 2),
        "gate_sample_spots": list(gate.sample_spots),
        "gate_samples": samples, "gate_failed": failed, "shared_mesh_failed": moved,
        "gate_failed_positions_by_sample_instant": {k: len(v) for k, v in sorted(failing_instants.items())},
        "mesh": {m: sum(1 for p in grid.positions if p.mesh == m) for m in ("shared", "own")},
        "max_pv_gap_bp": max((p.gate.max_pv_gap_bp for p in grid.positions), default=0.0),
        "by_product_type": {name: {"positions": n, "surface_solve_seconds": round(s, 2)} for name, (n, s) in by_type.items()},
        "query_median_microseconds": round(statistics.median(times) * 1e6, 1),
    }
    print(json.dumps(result, indent=2))
    for u in grid.uncovered:
        print(f"uncovered {u.position_id} ({u.product_type}): {u.reason}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
