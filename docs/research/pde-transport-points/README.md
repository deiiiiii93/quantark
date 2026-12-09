# Transport-sized point count for the 1D PDE grid

Item 3 of the KI follow-ups (spec `docs/superpowers/specs/2026-12-09-ki-followups-design.md`), option B as
decided on 2026-12-09: Θ* = 48, cap at `max_points` and record the request.

## The error being fixed

At low vol with strong carry, the 1D PDE misses badly even far from any barrier. For example, a 2Y down snowball
with continuous KI 60, σ 2 % and q 30 % misses by −0.383 per 100 at standard against QUAD V2. The earlier diagnosis
(`../ki-boundary-layer-fitting/`) showed that:
- the error is spread over the whole domain, spatial and second order;
- it is not a layer at the barrier;
- time steps do not move it.

Drift carries the payoff's features a distance |μ|T ≈ 0.56 in log spot, while vol spreads them only σ√T ≈ 0.03.
Central differences shift a carried feature by about |μ| h² / σ² per unit time. A fixed point count therefore
cannot hold a fixed error once drift dominates.

## The rule

Θ = |r − q − σ²/2| · span² / σ², with span the preset layout's width in log spot, and r, q, σ the solver's
`MarketSnapshot` references. Θ is the drift-to-diffusion ratio at one cell per grid. It does not depend on the
accuracy preset, so fast, standard and high switch on together.

- Θ ≤ 48: the layout is the preset's own, bit for bit.
- Θ > 48: the point count becomes ⌈points · √(Θ / 48)⌉, capped at `max_points`. The requested count is recorded on
  the layout as `SpatialLayout.transport_requested_points`, and Θ as `SpatialLayout.transport_theta`.
- An explicit `GridConfig(points=…)` is never resized.

## Evidence

The scripts here ran against 44b7d921 as runtime patches. Since then the rule lives in `GridBinder`, so the
patches no longer reach it. The references are QUAD V2 (order 10, 3 cells per sd; self-gap ~1e-13) for the
snowballs, and Black–Scholes for the Europeans.

- `demo_transport.py` → `demo_transport.log`, `results.json`: a per-cell threshold sweep (the first form,
  m = |μ| h̄² / σ²).
- `demo_rule.py` → `demo_rule.log`, `results_rule.json`: the adopted Θ rule.

Standard accuracy, error before → after (points; run-time ratio):

| Cell | Θ | Before (400) | After |
|---|---|---|---|
| 2Y down σ2 % q30 % | 1300 | −0.383 | −0.0182 (2000, cap; ×2.9) |
| 2Y down σ1 % q30 % | 4300 | −0.0726 | −0.0072 (2000, cap; ×2.4) |
| 2Y down σ5 % q30 % | 320 | +0.0308 | +0.0082 (1036; ×1.4) |
| 1Y monthly reverse σ2 % q−26 % | 360 | −0.0632 | −0.0115 (1099; ×1.5) |
| 3Y down σ4 % q20 % | 300 | −0.0204 | −0.0052 (1006; ×1.4) |
| European call 2Y σ2 % q−20 % | 670 | +2.3e-4 | +7.6e-6 (1497; ×1.9) |
| 2Y down σ10 % q15 % | 38 | −0.0039 | bitwise |
| 1Y monthly down σ5 % q20 % | 42 | −0.0082 | bitwise |
| controls σ15–30 % | 0–18 | | bitwise |

Fast and high gain 5–200× on the same cells.

One exception: at high, the 2Y σ1 % cell goes from −0.0004 to −0.0068. The −0.0004 was lucky cancellation; every
finer grid sits near −0.007.

## Reach

- The bitwise book (713 rows) does not move. A probe that raised on any build above Θ* found no row; the same nine
  declared errors appeared.
- No certified study crosses Θ*: their markets have σ ≥ 12 % and r − q = −0.5 %.
- The 2D routes are not affected, because they bind an explicit point count.
- A shared book (`bind_shared_surface_layout`) inherits its members' preset ownership. Passing `points=` stays
  explicit.

## Open

- A certificate's `grid` evidence records the preset `points`, not the delivered count. That is fine while no
  certified market crosses Θ*. A study that crosses should record the delivered count.
- At the cap, the most extreme cells keep about −0.018 per 100 (2Y σ2 % q30 %). Raising `max_points` takes them
  further: the 1600-point run in the diagnosis gave −0.028, and 2000 gives −0.018.
- Drift removal (log-forward coordinates) would attack the cause rather than the resolution. It was not tried.
