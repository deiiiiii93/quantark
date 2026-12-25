# Risk & Regulatory Capital

From the Greeks of one trade to regulatory capital for a book.

## Which tool answers your question

| Question | Package | Start from |
|---|---|---|
| How does this trade move with the market? | `riskmeasures` | `GreeksCalculator`, `FxGreeksCalculator`, `BondGreeksCalculator`, `CreditGreeksCalculator` |
| How much could I lose in a day? | `var` | `HistoricalVaREngine`, `ParametricVaREngine`, `MonteCarloVaREngine` |
| What if this shock happens? | `stresstest` | `StressTestEngine`, `ScenarioBuilder` |
| What if the market follows this path for a week? | `dynamicscenario` | `DynamicScenarioEngine`, `PathBuilder` |
| Why did my P&L change since yesterday? | `pnlexplain` | `ValuationSnapshot`, `explain` |
| What is my initial margin? | `simm` | `SIMMCalculator` |
| What is my counterparty exposure? | `saccr` | `SACCRCalculator` |
| What is my CVA capital? | `sacva` | `SACVAEngine` |

## Greeks

`GreeksCalculator().calculate(product, env, engine)` uses the engine's own Greeks where it has them and bumps the market where it doesn't. Vega and dividend risk can also be split by maturity; see [market parameters](../docs/params.md).

Delta and gamma of an autocallable jump at a barrier on an observation date. Near one, compare two engines before you trade on the number.

## Value-at-risk

| Method | Choose it when |
|---|---|
| Historical | You want full revaluation and have a good history |
| Parametric | You need speed and the book is close to linear |
| Monte Carlo | You need more tail scenarios than history offers |

FX and credit have their own engines, such as `FXHistoricalVaREngine` and `CreditHistoricalVaREngine`. `VaRBacktester` tests a VaR series against realised losses. See the [VaR guide](../quantark/var/README.md).

## Stress tests and scenarios

A stress test applies one shock now. A dynamic scenario walks day by day, so knock-outs, coupons and hedges happen along the way. Guides: [stress testing](../quantark/stresstest/README.md) and [dynamic scenarios](../quantark/dynamicscenario/README.md).

## P&L explain

Two methods share one set of market moves:

- **Waterfall** reprices the trade after each move, so the parts add up exactly.
- **Taylor** uses Greeks and reports what they miss as unexplained.

If the unexplained part is large, trust the waterfall. See the [P&L explain guide](../quantark/pnlexplain/README.md).

## Margin and capital

| Rule | Input | Reference |
|---|---|---|
| ISDA SIMM v2.6 | Sensitivities, a CRIF file or an Excel template | [Guide](../quantark/simm/README.md), [formulas](../quantark/simm/doc/isda_simm.md) |
| Basel SA-CCR | Trades in netting sets | [Formulas](../quantark/saccr/doc/saccr_basel.md) |
| Basel SA-CVA | Trades, counterparties and hedges | [Formulas](../quantark/sacva/doc/sacva_basel.md) |

SA-CVA can also run on historical exposures. Those are for analysis only, and the capital calculation refuses them.
