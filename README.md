# QuantArk

[![tests](https://github.com/deiiiiii93/quantark/actions/workflows/tests.yml/badge.svg)](https://github.com/deiiiiii93/quantark/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/quantark)](https://pypi.org/project/quantark/)
[![Python](https://img.shields.io/pypi/pyversions/quantark)](https://pypi.org/project/quantark/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/deiiiiii93/quantark/blob/main/LICENSE)

A Python library for pricing derivatives and managing their risk, with a focus on equity autocallables. Products, market
data and engines are separate, so one product can be priced by closed form, Monte Carlo, PDE, quadrature or tree wherever
that engine supports it.

## Install

```bash
pip install quantark
pip install "quantark[accel]"   # optional: Numba-compiled kernels for Monte Carlo and PDE
```

## Quick start

Price a one-year snowball with two independent engines:

```python
from datetime import datetime

from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params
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
    ko_barrier=103.0, ki_barrier=85.0,  # monthly knock-out, continuous knock-in
    num_observations=12, ko_rate=0.15, rebate_rate=0.15,
)

pde = SnowballPDESolver(PDEParams(accuracy="standard"))
print(f"PDE   {pde.price(snowball, env):.4f}")
print(f"QUAD  {SnowballQuadEngineV2(QuadV2Params()).price(snowball, env):.4f}")
print(f"Delta {pde.calculate_greeks(snowball, env)['delta']:.4f}")
```

Both give about −2.41 per 100 of notional. The value leaves out the principal, so it can be negative.

More runnable demos, from vanilla options to FX books and VaR, are in [`example/`](https://github.com/deiiiiii93/quantark/blob/main/example/README.md), and worked
studies in [`example/case_studies/`](https://github.com/deiiiiii93/quantark/blob/main/example/case_studies/README.md).

The engine must match the product. `KnockInTerminationSnowballOption`, a snowball that ends when it knocks in, has its
own engines: `KITerminationSnowballPDESolver`, `KITerminationSnowballQuadEngine` and `KITerminationSnowballQuadEngineV2`.
`SnowballPDESolver` and `SnowballQuadEngine` accept it but price it as an ordinary snowball, which is wrong. `PDEEngine`
picks the right PDE solver for each product.

## What it covers

| Area | Coverage |
|---|---|
| Equity | Vanilla, American, Asian, digital, barrier, touch, sharkfin, range accrual, accumulator, total return swaps, spot and futures |
| Autocallables | Snowball and its variants, Phoenix, KO-reset, Digital Coupon Note (DCN) |
| FX | Vanilla, digital, quanto, barrier, one-touch, sharkfin, range accrual, TARF / TARN |
| Fixed income | Bonds, FRNs, convertibles, bond forwards, futures and options, IRS, FRA, caps / floors, swaptions |
| Credit | Single-name and basket CDS |
| Models | Black-Scholes-Merton, Garman-Kohlhagen, local vol, Heston, SLV, SABR, Vanna-Volga, hazard rate |
| Risk | Greeks, VaR, stress tests, multi-day scenarios, hedging backtests, PnL explain |
| Capital | ISDA SIMM v2.6, SA-CCR, SA-CVA |
| Desk tools | Intraday pricing, scenario grids, request for quote; a browser screen in the separate `quantark-workstation` package (not on PyPI yet) |

Not every engine supports every product. The
[capability matrix](https://github.com/deiiiiii93/quantark/blob/main/docs/execution/capability-matrix.md) lists what runs where.

## Guides

| Topic | Guide |
|---|---|
| Rates, dividends, carry and vol inputs | [Market parameters](https://github.com/deiiiiii93/quantark/blob/main/docs/params.md) |
| Building curves from quotes | [Curve construction](https://github.com/deiiiiii93/quantark/blob/main/docs/curve-construction.md) |
| Calibrating a vol surface and models | [Vol calibration](https://github.com/deiiiiii93/quantark/blob/main/quantark/volcalibration/README.md) |
| Accuracy, grids, presets and event statistics | [Engine parameters](https://github.com/deiiiiii93/quantark/blob/main/docs/engine_param_guide.md) |
| How the PDE solvers work, custom components | [PDE core](https://github.com/deiiiiii93/quantark/blob/main/docs/pde-core.md) |
| Accrual periods and cash legs on autocallables | [Accrual and cash legs](https://github.com/deiiiiii93/quantark/blob/main/docs/accrual-and-cash-legs.md) |
| Andreasen–Huge local vol, finer knock-in monitoring in MC | [Vol-model options](https://github.com/deiiiiii93/quantark/blob/main/docs/vol-model-options.md) |
| Business-day vol and time | [Trading clock](https://github.com/deiiiiii93/quantark/blob/main/docs/trading-clock.md) |
| Valuing inside the day | [Intraday pricing](https://github.com/deiiiiii93/quantark/blob/main/quantark/intraday/README.md) |
| Maps of price and Greeks over spot and time | [Scenario grid](https://github.com/deiiiiii93/quantark/blob/main/docs/execution/scenario-grid.md) |
| Hedging backtests | [Backtest](https://github.com/deiiiiii93/quantark/blob/main/quantark/backtest/README.md) |
| Explaining daily PnL | [PnL explain](https://github.com/deiiiiii93/quantark/blob/main/quantark/pnlexplain/README.md) |
| Solving a trade for its unknown term | [Request for quote](https://github.com/deiiiiii93/quantark/blob/main/quantark/rfq/README.md) |

Release notes and migration steps are in the [CHANGELOG](https://github.com/deiiiiii93/quantark/blob/main/CHANGELOG.md). During 0.x the public API may still change
between minor versions.

## Package layout

Import from `quantark.*`. The old flat names (`asset`, `util`, `param`, …) still work but raise a `DeprecationWarning`.

| Package | Holds |
|---|---|
| `asset/` | Products and engines by asset class: `equity`, `fx`, `bond`, `rate`, `credit` |
| `param/`, `priceenv/` | Market data and the pricing environment that bundles it |
| `volmodels/`, `volcalibration/`, `montecarlo/` | Shared vol models, their calibration, and quasi-Monte Carlo |
| `execution/`, `intraday/`, `rfq/` | Pricing sessions and scenario grids, intraday valuation, request for quote |
| `portfolio/`, `var/`, `stresstest/`, `dynamicscenario/`, `pnlexplain/` | Positions and risk |
| `hedging/`, `backtest/`, `cashleg/` | Hedging strategies, backtests, cash legs |
| `simm/`, `saccr/`, `sacva/` | Margin and regulatory capital |
| `modelvalidation/`, `validation/` | Engine certification |
| `util/` | Calendars, enums, numerical helpers, exceptions |

## Development

```bash
git clone https://github.com/deiiiiii93/quantark && cd quantark
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Contributions are welcome. Please follow the existing structure, validate inputs, and add docstrings and tests.

## Disclaimer

QuantArk is for research and education. It is not investment advice, and no price, risk figure or model output is
guaranteed to be correct. Validate independently before any production or trading use.

## License

Apache License 2.0; see [LICENSE](https://github.com/deiiiiii93/quantark/blob/main/LICENSE) and [NOTICE](https://github.com/deiiiiii93/quantark/blob/main/NOTICE).
