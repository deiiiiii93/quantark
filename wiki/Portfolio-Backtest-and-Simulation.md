# Portfolio, Backtest & Simulation

Hold positions, hedge them through history, or test a hedge on simulated paths.

## Positions and portfolios

A position is a product, an engine and a signed quantity. A portfolio groups positions and holds one environment per underlying.

```python
from datetime import datetime

from quantark.asset.equity.engine.analytical import BlackScholesEngine
from quantark.asset.equity.product.option import EuropeanVanillaOption
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.portfolio import EquityPortfolio
from quantark.priceenv import PricingEnvironment
from quantark.util.enum import OptionType

today = datetime(2026, 1, 5)
env = PricingEnvironment(
    spot_quote=SpotQuote(spot=100.0), vol_surface=FlatVolSurface(volatility=0.20),
    rate_curve=FlatRateCurve(rate=0.03), div_yield=FlatDividendYield(div_yield=0.01), valuation_date=today,
)
call = EuropeanVanillaOption(strike=100.0, maturity=1.0, option_type=OptionType.CALL)

book = EquityPortfolio(portfolio_name="demo", pricing_environments={"INDEX": env})
book.add_position(product=call, engine=BlackScholesEngine(), quantity=-10, entry_price=8.0,
                  underlying="INDEX", entry_timestamp=today)
value = book.get_portfolio_value()
```

| Asset class | Position | Portfolio |
|---|---|---|
| Equity | `EquityPosition`, `EquitySwapPosition` | `EquityPortfolio` |
| Bonds and rates | `FIPosition` | `FIPortfolio` |
| FX | `FXPosition` | `FXPortfolio` |
| Credit | `CreditPosition` | `CreditPortfolio` |

An equity portfolio values products only. Pass `trade_value=True` to include cash legs in value and Greeks everywhere: VaR, stress tests, scenarios and backtests. See the [portfolio guide](../quantark/portfolio/README.md).

## Hedging strategies

Strategies live in `quantark.hedging`, which backtests share with the separate workstation package. The old `quantark.backtest.strategy` path still works but warns.

| Goal | Strategy |
|---|---|
| Keep delta near zero | `DeltaNeutralStrategy` |
| Trade less, inside a no-trade band | `WhalleyWilmottStrategy` |
| Hedge an autocallable with index futures | `AutocallableDeltaHedgeStrategy` |
| Hedge delta and carry with several futures | `FuturesBucketHedgeStrategy` |
| Neutralise gamma or vega too | `DeltaGammaNeutralStrategy`, `DeltaVegaNeutralStrategy`, `DeltaGammaVegaNeutralStrategy` |
| Bonds, FX, credit | `DV01NeutralStrategy`, `FXDeltaNeutralStrategy`, `CreditSpreadNeutralStrategy` |

The [hedging guide](../quantark/hedging/README.md) lists the parameters of each.

## Choosing a backtest

| Question | Use |
|---|---|
| How does a hedge do on a simple book? | `BacktestEngine`, `FIBacktestEngine`, `FXBacktestEngine` or `CreditBacktestEngine` |
| How would this note have behaved in the real market? | `ReplayBacktestEngine`: real dates, knock-outs, coupons and futures rolls |
| How does the hedge do across many possible markets? | `EnsembleBacktestEngine`: bootstrapped, simulated or designed stress paths |

A replay can take the dividend yield from the hedge future, the futures curve or option forwards. That choice changes both the price and the hedge, so read the table of conventions in the [backtest guide](../quantark/backtest/README.md) first.

An ensemble can use faster approximate pricing. It then samples states and checks them against exact prices, and fails if they differ too much. See the [simulation guide](../quantark/backtest/simulation/README.md).
