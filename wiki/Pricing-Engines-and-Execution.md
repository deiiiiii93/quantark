# Pricing Engines & Execution

Which engine to choose, how to control its accuracy, and how to run many at once.

## Choosing an engine

| Engine | Good for | Watch out for |
|---|---|---|
| Analytical | Vanilla, digital, barrier and touch options | Assumes a simple model |
| Quadrature | Autocallables with flat or term-structure vol; fast and very accurate | No smile |
| PDE | Autocallables, American options, barriers, local vol, Heston and SLV | Accuracy depends on the grid |
| Monte Carlo | Path-dependent payoffs and any vol model | Sampling error, noisy Greeks |
| Tree | Convertible bonds | |

The [capability matrix](../docs/execution/capability-matrix.md) lists what each engine supports.

For an autocallable, price it with quadrature and check it with the PDE. The two share no numerical method, so agreement means something.

## Autocallable engines

| Product | Quadrature | PDE | Monte Carlo |
|---|---|---|---|
| Snowball | `SnowballQuadEngineV2` | `SnowballPDESolver` | `SnowballMCEngine` |
| Phoenix | `PhoenixQuadEngineV2` | `PhoenixPDESolver` | `PhoenixMCEngine` |
| KO-reset | `KOResetSnowballQuadEngineV2` | `KOResetSnowballPDESolver` | `SnowballMCEngine` |
| DCN | | `DCNPDEEngine` | `DCNMCEngine` |

`PDEEngine` picks the right 1D solver from the product.

## Accuracy

One setting covers most PDE work:

```python
from quantark.asset.equity.engine.pde import GridConfig
from quantark.asset.equity.param import PDEParams

standard = PDEParams(accuracy="standard")                 # fast, standard or high
daily = PDEParams(grid=GridConfig(steps_per_day=8.0))     # daily monitored barriers
fine = PDEParams(grid=GridConfig(points=800))             # continuous knock-in
```

To see what a solve will do before running it, call `explain(product, env)` on the solver. The [engine parameter guide](../docs/engine_param_guide.md) has the measurements, and [PDE core](../docs/pde-core.md) explains the design.

## Event statistics

Autocallable engines also report the probability of each knock-out, knock-in and coupon, with the cash expected from each. The cashflows add up to the price. Call `calculate_event_stats(product, env)`.

## Pricing inside the day

`quantark.intraday` values a note at a timestamp instead of a date. You declare how variance is spread over the session. A fixing that is due but missing is assumed, and the result is marked provisional.

With `event_statistics=True` it also returns the probability of knocking out at the next observation. See the [intraday guide](../quantark/intraday/README.md).

## Running many prices

`PricingSession` runs batches and scenarios with fixed memory and process limits, and gives the same numbers as calling the engine directly.

```python
from quantark.execution import PricingSession

with PricingSession() as session:
    pv = session.price(engine, product, env)
```

| Need | Use |
|---|---|
| A batch of prices | `PricingSession.price_many` |
| A spot, vol and rate scenario set | `PricingSession.run_scenarios` |
| Maps of price and Greeks over spot and time | `build_scenario_grid`; see the [scenario grid guide](../docs/execution/scenario-grid.md) |

Limits and environment variables are in the [policy guide](../docs/execution/policy-guide.md).

## Optional speed

`pip install "quantark[accel]"` adds compiled Numba kernels. `PDEParams(march_backend="numba")` uses the compiled PDE march, which agrees with the Python one to about 1e-9.
