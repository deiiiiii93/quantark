# 2Y snowball: calendar clock vs trading clock, fair-matched

What changes when the same 2Y CSI 1000 (000852.SH) snowball is priced and hedged on a
**trading-day clock** instead of a **calendar clock**, once rates, dividends and vol move to the
clock as well, so that both arms carry the **same total drift, carry and variance** to the final fixing?

The study is descriptive: it measures the gaps and gives no adoption verdict. It has two pieces of evidence:
a static decomposition at each inception, and a paired daily-close hedging backtest on 2023-10 → 2026-11
history. Both arms run inside the same run, on the same closes, with the same coupon.

## Setup

| | |
| --- | --- |
| Trade | Short 2Y standard snowball, notional 10 mio CNY, strike = KO ref = inception spot; KO 100% monthly from month 3 to 24 (anniversaries rolled FOLLOWING on the SSE calendar); KI 75% discrete daily; coupon = KO coupon = rebate, ACT/365 contract accrual on both arms; principal excluded |
| Arms | **CAL**: ACT/365 env, r / q / σ per calendar year. **TD**: `BUSINESS_DAYS` env on the SSE calendar, 244 days a year, curves declared `TRADING_YEAR`, σ per trading year |
| Fair match | On every valuation day d, totals to the final fixing M: W = σ²·t_td(M), R = r·t_cal(M), Q = q·t_cal(M). Each arm takes flat σ_a = √(W/T_a), r_a = R/T_a, q_a = Q/T_a on its own clock T_a(M). The study's t_cal / t_td equal the engine's env time on both arms (checked in the tests and at every inception's KO dates) |
| Inputs | **constant**: σ 25%, q 8%, r 1.4%. **market**: daily q from the far IM future, daily σ from the MO chain (same daily chain as the tail-stability study), r 1.4%. Both sets run every inception |
| Coupon | One per inception, solved to PV = 0 on the TD arm and shared by both arms; the CAL arm's own fair coupon is reported as a gap |
| Engine | `SnowballQuadEngineV2(QuadV2Params())`, flat BSM. Refinement (`cells_per_sd=4`) moves inception PV by about 1e-10 bp, so every gap below is a clock effect and not a mesh effect |
| Hedge | Far IM future, lots = holder Δ / (dF/dS · 200), with dF/dS = exp((r_a − q_a)·T_a(expiry)) on the arm's own clock. Rolled to the new far contract; 1 bp of traded notional per trade; fails closed on a missing mark |
| Theta | **True theta**: a shadow copy of the note's lifecycle is stepped to the next SSE trading day at frozen spot and frozen source quotes, re-matched; θ = PV(next) + cash(next) − PV(today). It is not a P&L remainder |
| Day types | regular (1 calendar day), weekend (Fri → Mon), holiday (any longer gap). Theta is bucketed by the step it rolls over |
| Inceptions | 13 quarterly, 2023-10-09 → 2026-10-08; 11 knocked out, 2 truncated at the data end (2026-11-06) |

## Headline numbers

Full run of 2026-12-04: 13 inceptions × 2 input sets = 26 runs, 0 failed. Wall time 1,552 s on 4 workers
(0.35–0.50 s per price, peak about 820 MB per worker). Figures are in bp of notional: θ, PV and Δ holder side, hedged P&L desk side; P&L and θ per daily close, static gaps per inception.

**1. Theta moves to where the clock puts the time.** This is the headline.

| | CAL weekend ÷ regular | TD weekend ÷ regular | CAL holiday ÷ regular | TD holiday ÷ regular | θ share on weekend + holiday steps, CAL / TD |
| --- | ---: | ---: | ---: | ---: | ---: |
| backtest, constant | 2.90× | 1.27× | 5.52× | 1.64× | 47% / 27% |
| backtest, market | 2.80× | 1.33× | 4.45× | 1.47× | 45% / 27% |
| static strip (frozen spot, constant) | 2.82× | 1.14× | 5.26× | 1.42× | 45% / 24% |

Weekend and holiday steps hold 49% of calendar days but only 22% of trading days, and each arm's theta
follows its own clock. The TD arm's regular-day theta is about 35–40% larger (constant: 5.77 vs 4.14 bp;
market: 6.54 vs 4.85 bp). Total theta over each life is the same on both arms for constant inputs (7,451 vs 7,452 bp summed
over all runs) and within 1% for market inputs (8,435 vs 8,510 bp). The fair match moves decay between days, but it does
not create or remove decay.

**2. The daily hedged P&L std hardly differs.** The paired difference is the sharper statistic.

| | pooled std CAL | pooled std TD | TD lower in | std of the paired daily difference TD − CAL |
| --- | ---: | ---: | ---: | ---: |
| constant | 74.1 | 71.6 | 9 / 13 | 10.4 |
| market | 66.5 | 66.8 | 6 / 13 | 8.7 |

Futures basis (limit-locked IM closes, roll days) dominates the daily P&L of both arms equally: hedge_rest
std ≈ 57–60 bp on both. So the pooled std cannot separate the clocks, and the 10 bp-per-day paired
difference is the size of what the clock choice actually changes. Turnover is the same (≈ 73 / 84 lots per
run, ≈ 8–10 bp of cost per run). On the 11 completed runs the terminal P&L difference TD − CAL has a
mean of −37.9 / +1.5 bp and a median of −0.9 / −6.9 bp (constant / market), with a std of 120 / 70 bp:
the constant-set mean is about one standard error, and the sign is not stable.

**3. PV, fair coupon and P(KI) gaps are small and seasonal.**

| inception gaps, CAL − TD | mean | mean \|·\| | std |
| --- | ---: | ---: | ---: |
| PV at the shared coupon, constant / market | +2.0 / +2.9 bp | 8.8 / 9.1 bp | 10.8 / 11.8 bp |
| own fair coupon, constant / market | −6.2 / −9.7 bp p.a. | 27 / 30 bp p.a. | 33 / 39 bp p.a. |
| P(KI) | −0.09 / −0.08 pt | 0.27 / 0.26 pt | |
| P(KO) | +0.04 / +0.02 pt | 0.24 / 0.25 pt | |

The sign is seasonal. October inceptions show about +15 bp of PV gap at σ 25%, January inceptions about
−12 bp, and April / July inceptions only a few bp. The mechanism (where each clock places the long holiday
closes relative to the KO dates) was not isolated. Along the life, the daily PV gap has a std of
10.5 / 11.3 bp. It falls through each week and jumps back on Monday, the same weekly pattern as the theta
split above.

**4. The delta and gamma gaps are a fraction of a percent of notional.** The mean |Δ_TD − Δ_CAL| in cash
delta is 0.37% near KI, 0.78% at mid moneyness, 0.60% near KO and 0.88% above the KO level (constant set).
That is ≤ 0.08 IM lots on average, below one lot of rebalancing on any day. The per-bin distributions are in
the report.

## Files

| | |
| --- | --- |
| `s2cm/clocks.py` | the two clocks, totals, the fair match, arm environments, futures dF/dS, day types |
| `s2cm/note.py` | dated note terms (own FOLLOWING roll), note lifecycle, pricing, coupon solve |
| `s2cm/inputs.py` | daily inputs from the shared chain (spot, IM marks and expiries, MO quotes) |
| `s2cm/static.py` | static decomposition and the frozen-spot theta strip |
| `s2cm/hedge.py`, `s2cm/runner.py` | futures book and the paired daily runner with true theta |
| `s2cm/measures.py`, `s2cm/html.py` | the measures and the self-contained report |
| `results/static.json`, `results/backtest.json`, `results/report.html` | outputs of the run above |

## Re-run

The daily chain is shared with `snowball_2y_tail_stability` (`example/output/snowball_2y_tail_stability/daily_chain.pkl`, untracked).
Build it there first.

```bash
cd example/case_studies/snowball_2y_clock_match
python 01_data.py                                   # daily inputs -> example/output/snowball_2y_clock_match/
python 02_static.py --workers 4                     # -> results/static.json
nohup caffeinate -i -m -s python 03_backtest.py --workers 4 > ../../output/snowball_2y_clock_match/backtest.log 2>&1
python 04_report.py                                 # -> results/backtest.json, results/report.html
```

`03_backtest.py` is resumable: it skips any run whose JSON exists. `--quick` writes a two-inception smoke run to
`runs_quick/`. Tests: `pytest test/test_snowball_2y_clock_match_study.py` (39 tests; synthetic engines for the runner, real QUAD V2
for the clock and static checks).

## Open items and caveats

- **The library's `adjust_date(FOLLOWING)` stops after 10 days** and cannot roll past a long Spring Festival close.
  The study rolls KO dates with its own bisect over the SSE trading days. The library limit is still open.
- **The 2027–2028 SSE holidays are projected** by the library calendar, not published. They only shape the late part of
  the 2025–2026 inceptions' remaining life.
- **No run reaches maturity** on this history: all completed runs knocked out. The maturity path is exercised only by a
  synthetic test.
- **The pooled std weights longer runs more.** Per-inception ratios are in the report.
- **The market input set fits q to the far IM on the calendar clock.** This gives the CAL arm an exact far-IM fit by
  construction, and the TD arm's far fit is off by the clock gap. This is an input choice, not a model result.
- **Migration:** written against the 0.18.1 API (`QuadV2Params`). The planned 0.19.0 params redesign will need the
  import in `s2cm/static.py` updated.
