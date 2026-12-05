# Delta One Products

This module provides complete support for delta one products (stocks, indices, ETFs, and futures) with full term structure pricing capabilities.

## Products Implemented

### 1. SpotInstrument
- Supports: STOCK, INDEX, ETF
- Perpetual instruments (no maturity)
- Forward pricing using cost-of-carry: `F(t,T) = S(t) * exp((r - q) * T)`

### 2. Futures
- Full futures contract with basis handling
- Per-contract `multiplier` scaling (also exposed as `contract_multiplier`, aligned with `BaseEquityOption`)
- Optional `market_price` (per index point) for mark-to-market valuation
- Theoretical per-contract pricing: `M * [S(t) * exp((r - q) * T) + basis * exp(-λ * T)]`
- Mark-to-market per-contract pricing: `M * market_price`

## Key Features

### Pricing Capabilities
- **Spot instruments**: Current spot value (`S`) and forward pricing
- **Futures**: Per-contract theoretical pricing with basis OR mark-to-market (`market_price * multiplier`)
- Full term structure support with rate and dividend yield curves

### Greeks Calculation
All Greeks are reported in standard `EquityGreek` units and agree across `DeltaOneEngine.calculate_greeks()`, `GreeksCalculator`, `EquityPortfolio`, `quantark.execution.greeks`, and `pnlexplain`:
- **SpotInstrument** (`is_linear=True`): `delta = 1.0`, all other Greeks `0.0` in `GreeksCalculator`
- **Futures — Theoretical (`FuturesCarryRiskMode.THEORETICAL_CARRY`, `use_market_price=False`)**:
  - `delta = M * exp((r - q) * T)`
  - `gamma = 0.0`, `vega = 0.0`
  - `rho = +0.01 * M * S * T * exp((r - q) * T)` (per +1% rate) on a dividend-input market (`div_yield.input_kind is CarryInput.DIVIDEND`, or `div_yield=None`): a rate bump holds `q`
  - `rho = 0.0` on a carry-input market (`div_yield.input_kind is CarryInput.CARRY`: `CarryCurve`, `FlatCarryYield`, futures-built carry): a rate bump holds the forward `S * exp((r - q) * T)` (0.19.0 move 2 / owner ruling 10), and the basis term has no rate
  - `dividend_rho = -0.01 * M * S * T * exp((r - q) * T)` (per +1% dividend yield)
  - `theta = convexity_theta + r_theta + q_theta` (daily decay as valuation date advances; includes basis decay). The split is `GreeksCalculator`'s: `r_theta = -M * r * S * exp((r - q) * T) / 365`, `q_theta = +M * q * S * exp((r - q) * T) / 365`, `convexity_theta` the basis decay; on a carry-input market `r_theta = 0.0` and `convexity_theta = theta - q_theta` (same total theta)
  - Higher-order carry/time Greeks (`delta_q`, `dividend_volga`, `charm`) supported via `GreeksCalculator`
- **Futures — Mark-to-Market (`use_market_price=True` with `market_price` set)**:
  - `FuturesCarryRiskMode.IMPLIED_FUTURES_CARRY` (default): `delta = M`, `dividend_rho = -0.01 * M * T * market_price` (`0.0` at expiry), all other Greeks `0.0`
  - `FuturesCarryRiskMode.MARKET_PRICE`: `delta = M`, `dividend_rho = 0.0`, all other Greeks `0.0`

### Portfolio Integration
Delta one products integrate seamlessly with the existing Portfolio system:
- Can be added as positions with quantity (long/short)
- Greeks aggregate across portfolio
- Support hedging analysis

## Engine: DeltaOneEngine

The `DeltaOneEngine` supports:
1. Theoretical pricing for all delta one products (`use_market_price=False`)
2. Mark-to-market pricing for futures (`use_market_price=True`) with explicit `carry_risk_mode` (`IMPLIED_FUTURES_CARRY` or `MARKET_PRICE`)
3. Analytical Greeks calculation (10-key `BASE_ORDER` for futures)
4. Forward price calculation at any time horizon

## Usage Example

```python
from quantark.asset.equity.product.deltaone import SpotInstrument, Futures
from quantark.asset.equity.engine.analytical import DeltaOneEngine
from quantark.asset.equity.riskmeasures import GreeksCalculator
from quantark.util.enum import DeltaOneType, FuturesCarryRiskMode

# Create a stock
stock = SpotInstrument(
    underlying="AAPL",
    deltaone_type=DeltaOneType.STOCK
)

# Create a futures contract
futures = Futures(
    underlying="ES",
    multiplier=50.0,
    maturity=0.25,  # 3 months
    basis=2.5,
    market_price=4515.25  # Optional per-point MTM price
)

# Create engines
engine_theoretical = DeltaOneEngine(use_market_price=False)
engine_mtm = DeltaOneEngine(use_market_price=True)  # defaults to IMPLIED_FUTURES_CARRY
engine_mtm_exog = DeltaOneEngine(
    use_market_price=True,
    carry_risk_mode=FuturesCarryRiskMode.MARKET_PRICE,
)

# Price products (futures prices include futures.multiplier)
stock_price = engine_theoretical.price(stock, pricing_env)
futures_theoretical = engine_theoretical.price(futures, pricing_env)
futures_mtm = engine_mtm.price(futures, pricing_env)

# Calculate Greeks (engine and GreeksCalculator agree)
greeks = engine_theoretical.calculate_greeks(futures, pricing_env)
calc_greeks = GreeksCalculator().calculate(futures, pricing_env, engine_theoretical)
```

## Files Structure

```
deltaone/
├── __init__.py                    # Module exports
├── base_deltaone_product.py       # Abstract base class
├── spot_instrument.py             # Stock/Index/ETF implementation
├── futures.py                     # Futures contract implementation
└── README.md                      # This file
```

## For Backtesting

Delta one products are essential for backtesting because they enable:
1. **Delta hedging**: Short futures to hedge long option positions
2. **Portfolio rebalancing**: Adjust underlying exposure
3. **Cash management**: Futures provide leveraged exposure
4. **Mark-to-market tracking**: Monitor P&L from market-observed prices

The multiplier attribute on futures allows proper contract sizing, and the market_price attribute enables realistic backtesting with observed prices rather than just theoretical models.

