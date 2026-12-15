# Hedging

`quantark.hedging` holds the hedging logic that several parts of QuantArk share: the hedging strategies, the
futures hedge ledger and futures book risk. The backtest engines (`quantark.backtest`, including product replay)
and the HEDGE screen of the package `quantark-workstation` size hedges with the same objects, so a hedge a backtest would place and a ticket
the screen shows come from one piece of code.

The package depends on util, asset, param, priceenv and portfolio only. It never imports `quantark.backtest`,
`quantark.execution` or `quantark_workstation`; they import it (a test enforces this).

## Layout

```
hedging/
├── strategy/            every hedging strategy, HedgeOptimizer, hedge instruments, market scenarios
│   ├── base_strategy.py           BaseStrategy, AssetClass, HedgingTarget, passes_frequency_gate
│   ├── futures_delta_strategy.py  AutocallableDeltaHedgeStrategy, ProportionalFuturesDeltaHedgeStrategy
│   ├── futures_bucket_strategy.py FuturesBucketHedgeStrategy (multi-leg carry hedging)
│   └── …                          equity, FI, FX and credit strategies (tables below)
├── futures_ledger.py    FuturesHedgeBook, FuturesHedgePosition, FuturesRollPolicy, LegState, apply_trade
└── futures_risk.py      FuturesBookRisk, held_book_risk and the bucket / carry helpers
```

Everything public is importable from `quantark.hedging` and `quantark.hedging.strategy`.

## Moved from `quantark.backtest`

Up to version 0.19.1 these lived in `quantark.backtest.strategy`, `quantark.backtest.futures_ledger` and
`quantark.backtest.futures_risk`. Those paths still import and give the very same modules and classes (an
`isinstance` check, a pickle or a `mock.patch` target works under either spelling), but they emit a
`DeprecationWarning`. Use `quantark.hedging` in new code.

## Strategies

### Single-instrument

| Strategy | Target | Key params |
|----------|--------|------------|
| `DeltaNeutralStrategy` | delta | `delta_threshold`, `rebalance_frequency`, `hedge_instrument` |
| `WhalleyWilmottStrategy` | delta, no-trade band | `risk_aversion`, `cost_rate`, `rebalance_to`, `horizon` |
| `MinimumVarianceDeltaStrategy` | delta, skew-adjusted | `vol_spot_slope` (float or callable), `delta_threshold` |
| `BarrierTriggerHedgeStrategy` | delta, zoned | `barrier_level`, `proximity_band`, `far/near/post_ki_delta_threshold`; knock-in state latches |
| `AutocallableDeltaHedgeStrategy` | delta, futures lots | `delta_threshold` (lots), `hedge_ratio`, `target_delta`, `round_contracts`; lots = −Δ/m |
| `ProportionalFuturesDeltaHedgeStrategy` | delta, futures lots | as above, plus `rounding`, `delta_limit`; lots = −Δ·S/(m·F), spot neutral at a frozen carry |
| `FuturesBucketHedgeStrategy` | delta + carry buckets | `objective` (`HEDGE_OBJECTIVES`), `rounding`, `delta_limit`; several contracts at once |
| `DV01NeutralStrategy` | DV01 | `dv01_threshold`, `futures_dv01` |
| `ConvexityNeutralStrategy` | convexity | `convexity_threshold` |
| `FXDeltaNeutralStrategy` | FX delta | `delta_threshold`, `hedge_instrument` (spot/forward) |
| `CreditSpreadNeutralStrategy` | CS01 | `cs01_threshold`, `hedge_instrument` (cds/index) |

The futures strategies take the book's delta in currency per index point (the unit of a scenario grid's delta and
of the replay engine's product delta) and return contracts to hold; `should_rebalance(held, target)` is the band.

### Whole hands and a delta limit

`ProportionalFuturesDeltaHedgeStrategy` and `FuturesBucketHedgeStrategy` take two more settings:

- `rounding="down"` never over-hedges the product delta. One leg is truncated toward zero. With several legs, the
  truncated hands can add up to a few open hands, so whole hands go back to the legs with the largest discarded
  fraction while the book stays on the under-hedged side. The default, `"nearest"`, rounds each leg on its own.
- `delta_limit=0.05` (with `rounding="down"`) leaves the hedge alone while the net delta is within 5% of the product's
  delta. Outside, it trades one hand at a time toward the rounded-down plan and stops at the edge of the limit. It is a
  limit on spot delta only: between trades the rho-q buckets of a bucket hedge drift. The replay moves a bucket hedge
  to its full plan on the day it opens and on the days its eligible contracts change.

Both need `round_contracts=True`, `hedge_ratio=1`, `delta_threshold=0` and no `target_delta`; a bucket hedge also needs
a spot-neutral objective (not `"nodes"`). The simulated-path engine and the HEDGE screen refuse them. The planners are
plain functions, `round_down_hands` and `hands_within_limit`.

### Multi-instrument (joint linear solve)

| Strategy | Targets | Default instruments |
|----------|---------|---------------------|
| `MultiGreekHedgeStrategy` | any `HedgeTarget` list | user-supplied |
| `DeltaGammaNeutralStrategy` | delta, gamma | 3M ATM option + spot (2×2) |
| `DeltaVegaNeutralStrategy` | delta, vega | 1Y ATM option + spot (2×2) |
| `DeltaGammaVegaNeutralStrategy` | delta, gamma, vega | 3M + 1Y ATM options + spot (3×3) |
| `ScenarioHedgeStrategy` | scenario P&L as *target* | 3M + 1Y options + spot; least squares when scenarios exceed instruments |
| `SemiStaticHedgeStrategy` | any (default delta) | spot; hedges only at trade date, `rebalance_dates`, or barrier proximity |
| `TriggeredHedgeStrategy` | any (default delta) | spot; idle until a realized move fires a `HedgeTrigger` |

`HedgeOptimizer` solves `A·x = target − current`, where column *j* holds per-unit measures of hedge instrument *j*.
Square systems get an exact solve (`NumericalError` if ill-conditioned); more instruments gives a cost-weighted
minimum norm; more targets gives a weighted least squares. In a backtest the per-step order is **rolls → portfolio
Greeks (+ strategy extra measures) → solve → execute**; option hedge contracts are date-based, age, and roll near
expiry via `min_time_to_expiry` / `restrike_band`.

`example/backtest/multi_greek_hedging_demo.py` compares all nine equity strategies.

### Custom strategy

```python
from quantark.hedging import BaseStrategy, AssetClass, HedgingTarget

class MyStrategy(BaseStrategy):
    def __init__(self):
        super().__init__(name="My", asset_class=AssetClass.EQUITY,
                         hedging_target=HedgingTarget.DELTA, hedge_instrument="spot")

    def should_hedge(self, current_time, portfolio_greeks, market_data, **kwargs) -> bool:
        return abs(portfolio_greeks.get("delta", 0.0)) > 100.0

    def calculate_hedge_size(self, current_time, portfolio_greeks, market_data, **kwargs) -> float:
        return -portfolio_greeks.get("delta", 0.0)

    def get_parameters(self) -> dict:      # abstract on BaseStrategy — required
        return {"delta_threshold": 100.0}
```

## Futures ledger and risk

`FuturesHedgeBook` holds futures legs by contract code with average-cost accounting: `trade(...)` books a fill,
`quantity(contract)` is the holding, `mark_to_market(prices)` the P&L against entry, `spot_delta(prices, spot)` the
book's spot delta. `FuturesRollPolicy` picks the contract to hold; `NextQuarterRollPolicy` always holds the longest
listed one. `futures_risk` measures a held futures book
(`held_book_risk`, `FuturesBookRisk`) in currency per bucket, as the bucket strategy and the replay carry reports
use it. Units and the bucket conventions are documented in the module docstrings.

Where these are used: the backtest engines (`quantark/backtest/README.md`), product replay
(`quantark.backtest.replay`) and the HEDGE screen of the package `quantark-workstation`.
