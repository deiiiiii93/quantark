# QuantArk Wiki

QuantArk prices derivatives and manages their risk in five asset classes: equity, FX, bonds, rates and credit. Its focus is equity autocallables. These chapters explain which part to use and why; the API reference in the built HTML lists every class and function.

## How it fits together

```mermaid
flowchart TD
    ENV["Market\nparam · volcalibration · priceenv"]
    PROD["Product\nasset/*/product"] --> ENG["Engine\nasset/*/engine"]
    ENV --> ENG
    ENG --> POS["Position and portfolio\nportfolio"]
    POS --> RISK["Risk\nvar · stresstest · pnlexplain"]
    POS --> CAP["Margin and capital\nsimm · saccr · sacva"]
    POS --> BT["Hedging and backtests\nhedging · backtest"]
```

A product knows its terms, an environment holds the market, and an engine turns the two into a price. Everything else is built on that.

## Price something

```python
from datetime import datetime

from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import QuadV2Params
from quantark.asset.equity.product.option.snowball_helpers import create_standard_snowball
from quantark.param import FlatDividendYield, FlatRateCurve, FlatVolSurface, SpotQuote
from quantark.priceenv import PricingEnvironment

env = PricingEnvironment(
    spot_quote=SpotQuote(spot=100.0),
    vol_surface=FlatVolSurface(volatility=0.22),
    rate_curve=FlatRateCurve(rate=0.025),
    div_yield=FlatDividendYield(div_yield=0.03),
    valuation_date=datetime(2026, 1, 5),
)
snowball = create_standard_snowball(
    100.0, 100.0, 1.0,                  # initial price, strike, maturity in years
    ko_barrier=103.0, ki_barrier=85.0,
    num_observations=12, ko_rate=0.15, rebate_rate=0.15,
)
price = SnowballQuadEngineV2(QuadV2Params()).price(snowball, env)
print(price)   # about -2.41: the value leaves out the principal
```

## Where to go next

| You want to | Read |
|---|---|
| Learn the rules the code follows | [Architecture & Conventions](Architecture-and-Conventions.md) |
| Find a product | [Asset Classes & Products](Asset-Classes-and-Products.md) |
| Build curves and vol surfaces | [Market Data & Pricing Environment](Market-Data-and-Pricing-Environment.md) |
| Choose an engine and its accuracy | [Pricing Engines & Execution](Pricing-Engines-and-Execution.md) |
| Hold positions and test hedges | [Portfolio, Backtest & Simulation](Portfolio-Backtest-and-Simulation.md) |
| Measure risk or capital | [Risk & Regulatory Capital](Risk-and-Regulatory-Capital.md) |
| Run tests, demos and certifications | [Model Validation, Testing & Examples](Model-Validation-Testing-and-Examples.md) |

To install, see the [README](../README.md). For what changed in each version, see the [CHANGELOG](../CHANGELOG.md).
