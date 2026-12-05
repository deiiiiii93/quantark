# Hedging module, HEDGE screen and the CSI desk-session case study — design

Date: 2026-12-05 · Status: approved 2026-12-05; implementation amendments in the ship run (rows below updated to match) · Builds on: `2026-12-05-workstation-shell-scenario-grid-design.md`
(landed local main 76215626)

## Intent

Show the equity-derivatives desk how the workstation helps them hedge a short structured-products book through a
real trading session. The desk sells snowballs and phoenixes on CSI 1000, CSI 500 and CSI 300; today they size
futures hedges by hand from end-of-day risk. The walkthrough replays one real session (2026-12-04) through the
station: SGRID shows the book's exposure moving, a new HEDGE screen says when and how many futures lots to trade,
and a closing report shows what following it would have done to hedge P&L.

Three pieces, built in this order, each usable on its own:

1. **`quantark.hedging`** — hedging strategies become a base module instead of living under `quantark.backtest`.
   Backtest replay, the station and later dynamic scenarios all size hedges with the same code.
2. **HEDGE screen** — a library workstation screen (`quantark.workstation.screens.hedge`).
3. **Case study** — `example/case_studies/workstation_desk_session/` on real market data.

## Goals

- G1. One home for hedging logic: everything in `quantark/backtest/strategy/` plus `futures_ledger.py` and
  `futures_risk.py` moves to `quantark/hedging/` in one clean move; behaviour bit-for-bit unchanged.
- G2. A HEDGE screen that answers "do I trade now, how many lots" and "what will I need if it keeps moving", sized
  by the same strategy objects backtest replay uses.
- G3. A desk walkthrough on real data: real index and futures 1-minute bars, vols from real listed option chains,
  q implied from real futures, a fictitious but realistic book.

## Non-goals

- No order routing. BOOK records a fill in a local ledger; nothing leaves the machine.
- No option hedge tickets. Listed options (IO, MO puts) are static positions inside the grid; HEDGE suggests futures
  only.
- No futures roll logic on the screen (one session, one contract per underlying).
- No change to `quantark.execution` (the scenario grid) and no change to the SGRID screen's numbers.
- No live-trading readiness claims: `--live` in the case study is a demo convenience.

## Anti-goals (failure even if it "works")

- A number on HEDGE that does not come from the grid lookup, the strategy object or the ledger.
- Simulated or replayed prices that read as live (the station already labels feeds; keep it).
- Any real desk booking, client name or position in the repo (fictitious book only, labelled as such).
- Raw vendor data committed to the repo.
- The hedging move silently changing a backtest result.

## Constraints

- Repo rules (CLAUDE.md): canonical `quantark.*` imports; `quantark.util.numerical` helpers, never hardcoded
  tolerances; `ValidationError` for bad input; docstrings on public APIs; dataclasses and type hints.
- UI: Bloomberg × Swiss (`docs/UI_LANGUAGE.md`), frozen navigator, light/dark switch; green/red only on signed
  changes; textContent only, no innerHTML (as SGRID).
- `import quantark.workstation` must still import nothing from `quantark.execution` (existing independence test).
  Screens are subpackages and may import heavier modules.
- `quantark.hedging` imports from util, asset, param, priceenv, portfolio and numpy/scipy only — never from
  `backtest`, `execution` or `workstation`. Enforced by a test.
- akshare is not a project dependency. Fetch scripts run under the user's anaconda Python
  (`/opt/anaconda3/bin/python3`, akshare 1.18.64); everything else runs under `.venv`.
- No version bump unless asked; landing is ff to local main, never push (peer owns push).

## Approaches considered

**Where the hedge appears** — (1) a HEDGE screen defined inside the case study; (2) a terminal hedge blotter next to
the unchanged station; (3) a HEDGE screen in the library. **Chosen: 3** (user) — reusable by the real desk later;
costs product code with its own tests and review.

**How much of `backtest/strategy/` moves** — (A) base class + futures family + ledger only; (B) all of
`strategy/` including FI/FX/credit strategies and `HedgeOptimizer`. **Chosen: B, one clean move** (user) — one
home, one deprecation; costs a bigger relocation to prove unchanged and brings scipy into the base module.

**What book the desk hedges** — (A) short OTC structured products, listed options and futures as hedges; (B) listed
options only; (C) a mix. **Chosen: A** (user) — what the desk actually spends hedging effort on, and it exercises
KI/KO behaviour on the screen.

**HEDGE layout** — (A) blotter + detail; (B) three ticket cards; (C) three order ladders. **Chosen: A** (user).

## Piece 1 — `quantark.hedging`

What moves (≈5,400 lines, pure relocation, no logic change in the same commit):

- every file in `quantark/backtest/strategy/` (19 strategies across equity, FI, FX, credit; `base_strategy`,
  `hedge_optimizer`, `hedge_instruments`, `scenarios`, `futures_delta_strategy`, `futures_bucket_strategy`, …);
- `quantark/backtest/futures_ledger.py` (`FuturesHedgeBook`, `FuturesHedgePosition`, `FuturesRollPolicy`,
  `LegState`, `apply_trade`);
- `quantark/backtest/futures_risk.py` (the bucket strategy imports it; leaving it would make `hedging` import
  `backtest`).

Layout: `quantark/hedging/` with the same file names (`strategy/` content flattened or kept as
`quantark/hedging/strategy/` — builder's call, see below), `quantark/hedging/futures_ledger.py`,
`quantark/hedging/futures_risk.py`, and an `__init__` exporting what `quantark.backtest.strategy` exports today.

Compatibility: `quantark.backtest.strategy`, `quantark.backtest.strategy.<module>`,
`quantark.backtest.futures_ledger`, `quantark.backtest.futures_risk` and `quantark.backtest.replay.strategy_state`'s
re-exports keep working as aliases that emit `DeprecationWarning` (the repo's `_compat` pattern). Every in-repo
importer (65 files across quantark/, test/, example/) switches to the canonical path. Pickled or saved objects that
record a class path: builder checks for any and keeps them loadable.

Proof of no change: the replay golden gate (`test/replay_golden`) and the full suite pass with identical numbers;
a test asserts `quantark.backtest.strategy.X is quantark.hedging....X` for every public name; a test asserts no
module under `quantark/hedging/` *directly* imports `quantark.backtest`, `quantark.execution` or
`quantark.workstation` (my call: a static check of the package's own import statements. A transitive check cannot
pass: `quantark.asset` and `quantark.portfolio`, both allowed, already load `quantark.execution` today, measured
2026-12-05).

Docs: the strategy tables and "custom strategy" section move from `quantark/backtest/CLAUDE.md` to
`quantark/hedging/CLAUDE.md` (backtest's guide links to it); a `hedging/` row in the root CLAUDE.md module table
(local, untracked) and in README's structure tree.

## Piece 2 — HEDGE screen

`quantark.workstation.screens.hedge.HedgeScreen`, served beside `ScenarioGridScreen`, sharing its artifact watcher
and the price feed. Mnemonic `HEDGE`.

Configuration (constructor; immutable dataclass per underlying):

- underlying name (as in the grid) → hedge contract code (e.g. `IM2612`), futures multiplier (IM 200, IC 200,
  IF 300), a `quantark.hedging` strategy object (default `ProportionalFuturesDeltaHedgeStrategy`), band in lots.
- ledger path: a local JSON file holding a `FuturesHedgeBook`'s fills; created from opening holdings if absent.
- opening holdings: a mapping contract → (lots, entry price). My call: the desk book is one `EquityPortfolio`
  holding options and futures; the grid is built from its **option positions only** (a delta-one future has no
  grid solver and would be reported uncovered, making every underlying "partial" on SGRID), and its futures
  positions seed the ledger. The case study does this split; the screen just takes the mapping.
- KI/KO states and arrears: HEDGE always sizes on each position's **booked state** (the grid's default states),
  never on SGRID's what-if toggles; `06_replay_hedges.py` uses the same. My call: you hedge the book you have.

The feed carries both index prices (grid underlyings) and futures prices (contract codes).

Numbers (every figure traceable; the page computes none):

| Figure | Source |
|---|---|
| spot, future, basis | price board (basis = future − spot, computed server-side) |
| book Δ, Γ | grid `query` at the last price and the clock's instant, NOW semantics as SGRID |
| book Δ in lots; target; ticket | book Δ in lots from the strategy twin with hedge_ratio 1, target_delta 0, unrounded; target and `should_rebalance(...)` from the configured strategy (an `AutocallableDeltaHedgeStrategy` or its proportional subclass, dispatched as replay does) |
| held, net | the ledger's quantity; net = book Δ in lots + held; ticket = target − held |
| Γ lots per 1% | (book lots at the grid node nearest S·1.01 − book lots at LAST) × 0.01 / (node/S − 1) |
| ladder rows | `query` at the grid spot node nearest S·(1+m) for m = +2%, +1%, −1%, −2%, −4% (realised move = node/S − 1; null row marked "outside grid" past the grid); trade = target − held |
| futures price at a shocked node | F·S′/S — the proportional strategy's own frozen-basis-ratio assumption; the ladder header says so (my call) |
| KI/KO markers | the grid's own continuous levels and the event levels of the next event column at or after now; never extrapolated |
| P&L | day P&L against the 12-03 close for **both** legs (desk convention, my call): options = grid PV now − PV at the build point (spot0, build instant, i.e. `grid.pnl()`); futures = ledger marked to futures prices, opening lots entered at the 12-03 closing futures price. Both legs carry the overnight gap. |

Interaction:

- Row click selects an underlying; detail shows ladder and the session's hedge log (time, contract, qty, price, net
  before/after).
- BOOK books the shown ticket at the current futures price; the quantity is editable before booking. My call: a
  booking is an action with side effects, not a view change, so the shell gains one route, `POST /action`
  (same token, Host check and CSP as the existing routes), dispatched to a new optional `Screen.act(name, payload)`
  hook. Each booking carries a client-generated id; the ledger ignores an id it has already recorded, so a retry,
  reconnect or second tab cannot double-book; the booking also carries the lots and the holding the ticket was shown against, and is refused if the ledger has moved since (compare-and-set). Existing routes and screens are unchanged (tests for both). The
  ledger file is rewritten atomically after each booking.
- No ticket (and an alert) when the futures price is missing or stale, or spot is outside the grid.

Alerts: futures price missing/stale; spot outside the grid; a ticket outstanding longer than N minutes (N in config,
default 5); ledger file unreadable (screen keeps the in-memory book and says so).

## Piece 3 — case study `example/case_studies/workstation_desk_session/`

Scripts (numbered, as other case studies):

1. `01_fetch.py` (anaconda Python + akshare): 2026-12-03 closes; IO and MO chains and the 510500 chain (vol);
   IF/IC/IM 2612 quotes (implied q); 2026-12-04 1-minute bars for `sh000852`, `sh000905`, `sh000300` (Sina,
   `stock_zh_a_minute`) and IM/IC/IF 2612 (`futures_zh_minute_sina`). Cache outside the repo with a metadata file
   (source, fetch time). Probed 2026-12-05: Sina index bars cover 9 sessions to 12-04; futures bars 5 sessions to
   12-04; EastMoney index bars unreachable from this machine (proxy) — not used.
   No look-ahead (my call): the chain snapshot endpoints return the latest quotes (fetched on 12-05 that is the
   12-04 close, inside the replayed session), so vols and q are rebuilt from each contract's **daily history** at
   the as-of close (12-03). The script checks bar counts per day; if 12-04 is incomplete, the whole as-of date
   (chains, book, grid, replayed session) moves back one session together. If daily history cannot be fetched,
   the script stops and says so — no fallback to look-ahead quotes.
2. `02_market.py`: vols per underlying from the chains (000905 from 510500 options), implied q from futures, a flat
   rate with its source stated; writes a market snapshot.
3. `03_book.py`: one `EquityPortfolio` — 000852: 3 short snowballs at different KI/KO distances + 1 short phoenix,
   long MO puts; 000905: 2 short snowballs + 1 short phoenix (no listed option hedge); 000300: 2 short snowballs,
   long IO puts; opening long futures sized by the strategy at Thursday's close. Fictitious, labelled illustrative.
4. `04_grid.py`: builds and saves the scenario grid as of 2026-12-03 close covering the 12-04 session.
5. `05_serve.py`: serves SGRID + HEDGE on a replay of the real 12-04 bars, clock following the session; `--live`
   polls akshare during trading hours instead.
6. `06_replay_hedges.py` + `07_report.py`: replays the session three ways — book every HEDGE ticket, hedge once at
   the open, no hedge — and writes a Bloomberg × Swiss HTML report: key moments of the session (largest moves, any
   approach to a barrier), what HEDGE showed at each, P&L and residual-delta comparison.

A README states the question, the data sources, the fictitious-book label and how to run each step. Raw data never
enters the repo; derived small inputs (term sheets of the fictitious book) may.

## Left to the builder

- `quantark/hedging/` internal layout (flat vs `strategy/` subpackage), as long as the public names match.
- Exact deprecation mechanics, following the repo's existing compat pattern.
- Screen-internal module split, CSS, and exact column formatting within the UI language.
- Product terms of the fictitious book (realistic for 2026 CSI snowballs; documented in the README).
- The rate source for the flat rate.

## Risks

- R1. The move breaks something not covered by tests (string-based imports, pickles, docs). Mitigation: alias
  identity tests, grep for string paths, full suite + replay golden gate.
- R2. HEDGE numbers diverge from what replay would size. Mitigation: tests call the same strategy object on the
  same inputs and compare.
- R3. Sina minute bars may be incomplete for a session (1970 rows over 9 days ≈ 219/day vs 240). Mitigation: the
  fetch script reports bar counts per day and the case study picks a complete session, falling back to the latest
  complete one.
- R4. Barrier markers mislead when barriers fall outside the grid. Mitigation: shown only inside range, never
  extrapolated.
