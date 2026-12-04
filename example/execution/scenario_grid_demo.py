"""Scenario grid demo: build a small (S, t) exposure map, query it, save it, reload it, render the HTML report.

A scenario grid is built once (one backward PDE solve per position per vol level on the intraday trading clock,
gated against the intraday PDE route) and then read by lookup with no solve. This demo builds a 5-position book on one
underlying (two European options, one American call, one discrete-KI snowball with about one month left), prints the
gate table, three lookups, saves the artifact, reloads it (no engine needed to query it) and writes the report.

Run:  python example/execution/scenario_grid_demo.py [--out DIR]    (about half a minute)
Outputs go to --out (default: a fresh temporary directory, printed); nothing is written into the repo tree.
Docs: docs/execution/README.md
"""
import argparse
import tempfile
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.engine.pde import AmericanPDESolver, EuropeanPDESolver, SnowballPDESolver
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.product.option import AmericanOption, EuropeanVanillaOption
from quantark.asset.equity.product.option.observation_schedule import ObservationRecord, ObservationSchedule
from quantark.asset.equity.product.option.snowball_config import BarrierConfig, PayoffConfig
from quantark.asset.equity.product.option.snowball_option import SnowballOption
from quantark.execution import ScenarioGridSpec, build_scenario_grid
from quantark.execution.scenario_grid import ColumnSide, GridGate, load_scenario_grid, render_scenario_grid_report
from quantark.intraday import Fixing, TradingSession, TradingSessionCalendar, VarianceProfile
from quantark.intraday.events import resolve_timeline
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.portfolio.equity.portfolio import EquityPortfolio
from quantark.portfolio.equity.position import EquityPosition
from quantark.priceenv import PricingEnvironment
from quantark.util.calendar import CalendarType, create_calendar
from quantark.util.enum.option_enums import ObservationType, OptionType

SHANGHAI = timezone(timedelta(hours=8))
STAMP = datetime(2026, 9, 15, 10, 0, tzinfo=SHANGHAI)              # Tuesday morning; the snowball observes on 09-16
START = datetime(2026, 3, 16)
EXPIRY = datetime(2026, 10, 15)
DESK = VarianceProfile("desk", "1", 244, 0.25, (0.35, 0.35), (0.05,))


def environment(valuation, spot=100.0, vol=0.20, rate=0.03, div=0.01):
    return PricingEnvironment(rate_curve=FlatRateCurve(rate), valuation_date=valuation,
                              spot_quote=SpotQuote(spot, timestamp=valuation), vol_surface=FlatVolSurface(vol),
                              div_yield=FlatDividendYield(div))


def monthly_dates(calendar, start, months):
    dates = []
    for k in range(1, months + 1):
        month = (start.month - 1 + k) % 12 + 1
        year = start.year + (start.month - 1 + k) // 12
        day = datetime(year, month, min(start.day, 28))
        while not calendar.is_business_day(day):
            day += timedelta(days=1)
        dates.append(day)
    return dates


def snowball(calendar, months=7, ko=103.0, ki=75.0, ko_rate=0.12):
    """Monthly KO dates with daily-close discrete KI on the same dates (the test-suite construction)."""
    dates = monthly_dates(calendar, START, months)
    ko_schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=ko) for d in dates])
    ki_schedule = ObservationSchedule(records=[ObservationRecord(observation_date=d, barrier=ki) for d in dates])
    return SnowballOption(
        initial_price=100.0, strike=100.0, contract_multiplier=1.0, initial_date=START, exercise_date=dates[-1],
        barrier_config=BarrierConfig(
            ko_barrier=ko, ko_rate=ko_rate, ko_observation_type=ObservationType.DISCRETE,
            ko_observation_schedule=ko_schedule, ki_barrier=ki, ki_observation_type=ObservationType.DISCRETE,
            ki_observation_schedule=ki_schedule),
        payoff_config=PayoffConfig(rebate_rate=ko_rate, include_principal=False))


def position(pid, product, quantity, engine):
    return EquityPosition(product=product, quantity=quantity, entry_price=0.0, underlying="IDX", engine=engine,
                          entry_timestamp=STAMP, position_id=pid)


def vanilla(strike, option_type, multiplier=1.0):
    return EuropeanVanillaOption(strike=strike, option_type=option_type, exercise_date=EXPIRY,
                                 contract_multiplier=multiplier)


def main(out_dir: Path) -> None:
    calendar = create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028))
    sessions = TradingSessionCalendar(name="SSE", tz=SHANGHAI, calendar=calendar,
                                      sessions=(TradingSession(time(9, 30), time(11, 30)),
                                                TradingSession(time(13, 0), time(15, 0))))
    note = snowball(calendar)
    timeline = resolve_timeline(note, sessions, environment(STAMP))
    history = tuple(Fixing(t, 100.0) for t in sorted({e.timestamp for e in timeline.events if e.timestamp < STAMP}))

    portfolio = EquityPortfolio("desk", {"IDX": environment(STAMP)})
    for p in (position("call", vanilla(100.0, OptionType.CALL, multiplier=10.0), 7.0, EuropeanPDESolver(PDEParams())),
              position("put", vanilla(98.0, OptionType.PUT), -4.0, BlackScholesEngine()),
              position("amer", AmericanOption(strike=102.0, option_type=OptionType.CALL, exercise_date=EXPIRY), 2.0,
                       AmericanPDESolver(PDEParams())),
              position("sb", note, -3.0, SnowballPDESolver(PDEParams()))):
        portfolio.positions[p.position_id] = p
    spec = ScenarioGridSpec(session_calendar=sessions, variance_profile=DESK, fixings={"sb": history},
                            horizon_trading_days=3, spot_step=0.01, gate=GridGate(sample_spots=(0.95, 1.0, 1.05)))

    book = build_scenario_grid(portfolio, spec)
    grid = book["IDX"]
    print(f"built {len(grid.columns)} columns x {len(grid.spots)} spots in {grid.build_seconds:.1f} s")

    print(f"\n{'position':<8} {'mesh':<7} {'gate':<7} {'compared':>8} {'skipped':>7} {'max|dPV| bp':>12} {'max|dDelta|':>12}")
    for p in grid.positions:
        record = p.gate
        print(f"{p.position_id:<8} {p.mesh:<7} {'PASSED' if record.passed else 'FAILED':<7} {len(record.samples):>8} "
              f"{record.skipped:>7} {record.max_pv_gap_bp:>12.4f} {record.max_delta_gap:>12.3e}")

    spot0 = grid.spot0
    close = next(c.timestamp for c in grid.columns if c.side is ColumnSide.AFTER)
    here = grid.query(spot0, grid.built_at)
    print(f"\n[1] query spot0 {spot0:.2f} now        : pv {here.pv:,.2f}  delta {here.delta:,.4f}  gamma {here.gamma:,.5f}  "
          f"vega {here.vega:,.2f}  complete {here.complete}")
    there = grid.query(spot0 * 1.03, close, side="before")
    print(f"[2] query 1.03 x spot0 at the close (before): pv {there.pv:,.2f}  delta {there.delta:,.4f}  "
          f"delta_cash {there.delta_cash:,.2f}  near event level {there.near_event_level}")
    pnl = grid.pnl(spot0 * 1.03, close, side="before")
    print(f"[3] pnl vs (spot0, now)                  : {pnl.value:,.2f}  cash events between {pnl.cash_events_between}")

    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = book.save(out_dir / "scenario_grid.npz")
    again = load_scenario_grid(artifact)["IDX"].query(spot0 * 1.03, close, side="before")
    same = (again.pv, again.delta, again.gamma, again.vega, again.near_event_level) == \
           (there.pv, there.delta, there.gamma, there.vega, there.near_event_level)
    print(f"\nartifact {artifact} ({Path(artifact).stat().st_size / 1e3:,.0f} kB); reloaded query equals the original: {same}")
    if not same:
        raise SystemExit("reloaded query differs from the original")

    report = render_scenario_grid_report(book, out_dir / "scenario_grid.html")
    print(f"report   {report} ({report.stat().st_size / 1e3:,.0f} kB)")
    print("scenario grid demo OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: a new temp directory)")
    args = parser.parse_args()
    target = args.out if args.out is not None else Path(tempfile.mkdtemp(prefix="scenario_grid_demo_"))
    print(f"outputs in {target}")
    main(target)
