# Market Data & Pricing Environment

Every engine reads its market from one environment. Market objects are immutable: to change the market, build a new object.

## The three inputs

| Input | Constant | Term structure | Smile or grid |
|---|---|---|---|
| Rate | `FlatRateCurve` | `ZeroCurve` | |
| Dividend or carry | `FlatDividendYield`, `FlatCarryYield` | `DividendCurve`, `CarryCurve` | |
| Volatility | `FlatVolSurface` | `TermVolSurface` | `GridVolSurface`, SVI, SABR, Vanna-Volga |

Dividend and carry are two views of the same thing. Use a dividend object when you know the yield, and a carry object when you know forwards or futures. Either goes into `div_yield`, and the engine works out the rest.

```python
from datetime import datetime

from quantark.param import CarryCurve, SpotQuote, TermVolSurface, ZeroCurve
from quantark.priceenv import PricingEnvironment

env = PricingEnvironment(
    spot_quote=SpotQuote(spot=100.0),
    rate_curve=ZeroCurve([(0.25, 0.020), (1.0, 0.025), (2.0, 0.028)]),
    div_yield=CarryCurve.from_forward_nodes(100.0, [(0.25, 98.5), (1.0, 94.0)]),   # futures prices
    vol_surface=TermVolSurface([0.25, 1.0, 2.0], [0.24, 0.22, 0.21]),
    valuation_date=datetime(2026, 1, 5),
)
```

The [market parameters guide](../docs/params.md) covers interpolation, extrapolation, bumps and bucketed risk.

## Building curves from quotes

`bootstrap_discount_curve` takes deposits, swaps and bonds. `build_carry_curve` takes futures or option pairs. `reprice_quotes` checks that the curve returns the quotes you gave it. See [curve construction](../docs/curve-construction.md).

## Environments

| Environment | For |
|---|---|
| `PricingEnvironment` | Equity, bonds and rates |
| `FxPricingEnvironment` | One currency pair, with a domestic and a foreign curve |
| `CreditPricingEnvironment` | A discount curve and a hazard curve |
| `BasketCreditPricingEnvironment` | Several credit names |

## Vol models

| Model | Start from | Notes |
|---|---|---|
| Local vol, Dupire | `build_dupire_local_vol` | The default. It does not reprice every quote exactly between maturities. |
| Local vol, Andreasen–Huge | `build_andreasen_huge_local_vol` | Reprices every quote. Opt-in; see [vol-model options](../docs/vol-model-options.md). |
| Heston | `calibrate_heston` | Stochastic vol from a surface |
| Stochastic local vol | `calibrate_leverage_surface` | Heston plus a leverage surface that restores the smile |

A constant-vol engine given a smile uses one vol and emits `SmileCollapseWarning`.

`variance_swap_fair_strike` reads the fair strike of a variance swap from a smile.

## Calibrating to a market

`quantark.volcalibration` turns dated option quotes into a checked surface, stores it, and fits the models to it. Backtests and certifications read those stored surfaces, so results can be repeated.

```bash
python -m quantark.volcalibration status my_run.yaml
```

The [calibration guide](../quantark/volcalibration/README.md) describes the run file and the commands.
