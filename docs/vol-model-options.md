# Local-vol and Monte Carlo options

Two opt-in refinements for local and stochastic vol. The defaults do not change.

## Andreasen–Huge local vol (since 0.11.0, opt-in)

`build_dupire_local_vol` evaluates Dupire only at the quoted maturities and interpolates in
between, so on widely spaced maturities its surface does not reprice its own input: on the
2024-02-08 CSI1000 fixture the production LV PDE overprices the 8-day quotes by about +3.6 vol
points and underprices the 36-day quotes by 1.7 on average (up to 5 on one quote). Before its first
maturity used zero variance at time zero, the 8-day error was +19. An `SVIVolSurface` samples itself
between its expiries and does not have this error. `build_andreasen_huge_local_vol` takes the same arguments and reprices every quote
(Andreasen & Huge, "Volatility interpolation", 2011): one implicit forward-Dupire step per
expiry, calibrated exactly, with the local vol read as Dupire on the resulting price surface.

```python
from quantark.volmodels.localvol import (
    AndreasenHugeConfig, build_andreasen_huge_local_vol, calibrate_andreasen_huge,
)

lv = build_andreasen_huge_local_vol(env.vol_surface, spot=env.spot, rate_curve=env.rate_curve,
                                    div_yield=env.get_div_yield)          # a LocalVolSurface
engine = LocalVolPDESolver(params=params, local_vol_surface=lv)           # any LV engine (MC: sub-daily steps early)

ah = calibrate_andreasen_huge(env.vol_surface, env.spot, env.rate_curve, env.get_div_yield)
ah.report                     # per expiry and side: worst implied-vol error, quotes fitted / excluded
ah.local_vol(spot_grid, t)    # lazy reference local vol at any t; ah.to_local_vol_surface() samples it
```

- Exact by default: a quote not repriced to 1e-10 in implied vol raises `NumericalError`. Quotes
  with no usable vega (far wings of short, thin-tailed smiles) can be excluded with the opt-in
  `AndreasenHugeConfig(max_abs_d=4.0)`; exclusions are counted in `report`.
- Rates and dividends may be term structures; engines see the local vol through forward
  moneyness, so their own curve forward reproduces the calibrated law.
- On the fixture all 198 quotes reprice within 0.043 vol points on `LocalVolPDESolver`
  (`docs/research/dupire_andreasen_huge/README.md`).
- Risk: `VolModelRiskCalculator(local_vol_construction=LocalVolConstruction.ANDREASEN_HUGE)`
  makes market vega bump the quotes and recalibrate AH (and model risk run on AH); a prebuilt
  AH surface already works with model risk's local-vol bump. The default stays Dupire.

## Continuous-KI bridge refinement (since 0.11.0, opt-in)

The snowball / phoenix / KO-reset MC engines monitor a continuous knock-in on one node per
business day, with a Brownian-bridge crossing probability between nodes. Under local or
stochastic vol that one-day bridge is biased, and `substeps_per_interval` does not help: it
refines the SDE, not the bridge interval. Near-KI two-week trades are off by +4 to −7 bp of
notional (local vol, against the LV PDE) and +2.4 (Heston), +4.2 (SLV) against a bridge-free
MC reference.

```python
engine = LocalVolSnowballMCEngine(params, local_vol_surface=lv,
                                  ki_bridge_nodes_per_day=16,   # bridge on 16 nodes per business day
                                  max_sde_step_days=1.0)        # no SDE step longer than one business day
```

- `ki_bridge_nodes_per_day` (every snowball / phoenix MC engine, BSM included) multiplies the
  continuous-KI node density; at 16 the near-KI cells land within 2 bp of the reference. Cost:
  about 6–8× on two-week trades, about 16× on one-year trades (steps scale with the nodes).
- `max_sde_step_days` (LV / Heston / SLV snowball and phoenix) splits only the contractual
  intervals longer than the cap: a one-month contract observed only at maturity moves from
  +105 bp (one Euler step) to −2 bp at a one-day cap. The local-vol and SLV engines default to
  `"auto"` (after 0.21.1): daily steps across intervals longer than 8 business days, every
  other interval whole; they take a cap with every method and estimator, and `None` turns it
  off. Heston defaults to `None` and takes a cap on PSEUDO only.
  `richardson_pair_price` refuses an explicit cap: its legs' step sizes are the pair's own.
- `ki_bridge_nodes_per_day` keeps its default of 1. Evidence and the rejected alternatives (barrier-local
  bridge variance, front-loaded grids): `docs/research/mc_ki_bridge_refinement/README.md`.
