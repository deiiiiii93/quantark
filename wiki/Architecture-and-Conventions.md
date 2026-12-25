# Architecture & Conventions

The rules to know before you use or change the code.

## Layers

| Layer | Path | Holds |
|---|---|---|
| Products | `quantark/asset/*/product/` | Contract terms. A product never knows which engine prices it. |
| Market data | `quantark/param/`, `quantark/priceenv/` | Immutable quotes, curves and surfaces, and the environment that bundles them |
| Models | `quantark/volmodels/`, `quantark/montecarlo/` | Heston, local vol and SLV kernels, and random paths, shared by the asset classes |
| Engines | `quantark/asset/*/engine/` | Analytical, Monte Carlo, PDE, quadrature and tree pricing |
| Positions and risk | `quantark/portfolio/`, `quantark/var/` and others | Sizes, aggregation, scenarios and capital |

## Imports

Import from `quantark.*`. The old flat names (`asset`, `util`, `param`, …) still work but warn, so don't use them in new code.

## Size

A product is one contract. The position carries the signed quantity. Equity options scale the payoff by `contract_multiplier`; bonds trade in units of `denominator`.

## Dates or year fractions, not both

A product is timed either by dates or by numbers of years. If you give both in full, the dates win. A partial mix raises `ValidationError`, because the two could disagree. The check lives in [clock.py](../quantark/asset/clock.py).

To run vol and time on business days, read the [trading clock guide](../docs/trading-clock.md).

## Numbers

Never compare floats with `==` or a hand-written tolerance. Use the shared helpers:

```python
from quantark.util.numerical import is_close, is_zero, safe_divide

is_zero(1e-12)           # True
is_close(0.1 + 0.2, 0.3) # True
safe_divide(1.0, 4.0)    # 0.25
```

## Choosing a method

Engines with several methods take an enum, never a string:

```python
from quantark.asset.equity.engine.analytical import AmericanOptionAnalyticalEngine
from quantark.util.enum.engine_enums import AmericanAnalyticalMethod, EngineType

engine = AmericanOptionAnalyticalEngine(method=EngineType.ANALYTICAL(AmericanAnalyticalMethod.BS93))
```

## Errors

Everything QuantArk raises on purpose derives from `QuantArkException`:

| Exception | Meaning |
|---|---|
| `ValidationError` | An input is invalid or inconsistent |
| `MarketDataError` | Market data is missing or unusable |
| `NumericalError` | A calculation is unstable or did not converge |
| `PricingError` | The engine cannot price this request |
