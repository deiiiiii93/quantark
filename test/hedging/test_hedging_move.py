"""AC1-AC2: the strategy / futures ledger / futures risk move to quantark.hedging.

Old spellings stay importable as DeprecationWarning aliases that are the very
same module objects (asserted in fresh subprocesses, both import orders).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# quantark.backtest.strategy.__all__ as of base 7621562630a757e95938d802d67aab8ba1fbcd67
BASE_STRATEGY_ALL = [
    'AutocallableDeltaHedgeStrategy', 'ProportionalFuturesDeltaHedgeStrategy',
    'FuturesBucketHedgeStrategy', 'FuturesHedgeTargets', 'HEDGE_OBJECTIVES',
    'ideal_targets', 'BaseStrategy', 'AssetClass', 'HedgingTarget',
    'passes_frequency_gate', 'DeltaNeutralStrategy', 'WhalleyWilmottStrategy',
    'MinimumVarianceDeltaStrategy', 'HedgeOptimizer', 'HedgeTarget',
    'BaseHedgeInstrument', 'SpotHedgeInstrument', 'FuturesHedgeInstrument',
    'OptionHedgeInstrument', 'MultiGreekHedgeStrategy',
    'DeltaGammaNeutralStrategy', 'DeltaVegaNeutralStrategy',
    'DeltaGammaVegaNeutralStrategy', 'MarketScenario', 'apply_scenario',
    'instrument_scenario_pnl', 'portfolio_scenario_pnl',
    'ScenarioHedgeStrategy', 'SemiStaticHedgeStrategy',
    'BarrierTriggerHedgeStrategy', 'HedgeTrigger', 'TriggeredHedgeStrategy',
    'DV01NeutralStrategy', 'ConvexityNeutralStrategy', 'FXDeltaNeutralStrategy',
    'CreditSpreadNeutralStrategy',
]
STRATEGY_MODULES = [
    'barrier_trigger_strategy', 'base_strategy', 'convexity_neutral_strategy',
    'credit_spread_neutral_strategy', 'delta_neutral_strategy',
    'dv01_neutral_strategy', 'futures_bucket_strategy', 'futures_delta_strategy',
    'fx_delta_neutral_strategy', 'hedge_instruments', 'hedge_optimizer',
    'min_variance_delta_strategy', 'multi_greek_strategy',
    'scenario_hedge_strategy', 'scenarios', 'semi_static_strategy',
    'triggered_hedge_strategy', 'whalley_wilmott_strategy',
]
LEDGER_NAMES = ['FuturesHedgeBook', 'FuturesHedgePosition', 'FuturesRollPolicy',
                'LegState', 'apply_trade']
RISK_NAMES = ['CarryRiskSettings', 'FuturesBookRisk', 'FuturesBucket',
              'bucket_contract_equivalent', 'gross_contractual_notional',
              'gross_of', 'held_book_risk', 'parallel_of', 'rhoq_bp_per_1pct',
              'spot_1pct_bp', 'spot_delta_hands']

_BODY = '''
import importlib, sys, warnings
BASE_ALL = {base_all!r}
MODS = {mods!r}
LEDGER = {ledger!r}
RISK = {risk!r}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    {first}
dep = [w for w in caught if issubclass(w.category, DeprecationWarning)
       and "quantark.hedging" in str(w.message)]
assert dep, "no DeprecationWarning naming quantark.hedging"
import quantark.hedging as H
import quantark.hedging.strategy as HS
old = importlib.import_module("quantark.backtest.strategy")
assert old is HS, "old package is not the new package"
for n in BASE_ALL:
    assert getattr(old, n) is getattr(HS, n) is getattr(H, n), n
for m in MODS:
    o = importlib.import_module("quantark.backtest.strategy." + m)
    n = importlib.import_module("quantark.hedging.strategy." + m)
    assert o is n, m
for old_name, new_name, names in (
    ("quantark.backtest.futures_ledger", "quantark.hedging.futures_ledger", LEDGER),
    ("quantark.backtest.futures_risk", "quantark.hedging.futures_risk", RISK),
):
    o = importlib.import_module(old_name)
    n = importlib.import_module(new_name)
    assert o is n, old_name
    for nm in names:
        assert getattr(o, nm) is getattr(n, nm) is getattr(H, nm), nm
from quantark.backtest.strategy.futures_delta_strategy import AutocallableDeltaHedgeStrategy as OldCls
from quantark.hedging.strategy.futures_delta_strategy import AutocallableDeltaHedgeStrategy as NewCls
assert OldCls is NewCls
from quantark.backtest.futures_ledger import FuturesHedgeBook as OldBook
from quantark.hedging.futures_ledger import FuturesHedgeBook as NewBook
assert isinstance(NewBook.__new__(NewBook), OldBook)
print("OK")
'''


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=dict(os.environ), cwd=str(ROOT),
                          timeout=300)


def _body(first: str) -> str:
    return _BODY.format(base_all=BASE_STRATEGY_ALL, mods=STRATEGY_MODULES,
                        ledger=LEDGER_NAMES, risk=RISK_NAMES, first=first)


@pytest.mark.parametrize("first", [
    "import quantark.backtest.strategy.futures_delta_strategy",
    "import quantark.backtest.strategy",
    "import quantark.backtest.futures_ledger",
    "import quantark.backtest.futures_risk",
], ids=["submodule_first", "package_first", "ledger_first", "risk_first"])
def test_ac1_old_paths_are_same_objects(first):
    r = _run(_body(first))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "OK" in r.stdout


def test_importing_backtest_alone_emits_no_deprecation():
    code = textwrap.dedent('''
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import quantark.backtest
            import quantark.backtest.replay.strategy_state
        bad = [str(w.message) for w in caught
               if issubclass(w.category, DeprecationWarning)
               and ("quantark.hedging" in str(w.message)
                    or "backtest.strategy" in str(w.message)
                    or "futures_ledger" in str(w.message)
                    or "futures_risk" in str(w.message))]
        assert not bad, bad
        print("OK")
    ''')
    r = _run(code)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------- AC2 (static)

FORBIDDEN_IN_HEDGING = ("quantark.backtest", "quantark.execution",
                        "quantark.workstation", "quantark_workstation")
OLD_PATHS = ("quantark.backtest.strategy", "quantark.backtest.futures_ledger",
             "quantark.backtest.futures_risk")
SHIMS = {
    "quantark/backtest/strategy/__init__.py",
    "quantark/backtest/futures_ledger.py",
    "quantark/backtest/futures_risk.py",
    "test/hedging/test_hedging_move.py",
}


def _named(node: ast.AST):
    """Module names an import statement refers to (incl. from-import members)."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        return [node.module] + [f"{node.module}.{a.name}" for a in node.names]
    return []


def _hits(path: Path, prefixes):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out = []
    for node in ast.walk(tree):
        for name in _named(node):
            if any(name == p or name.startswith(p + ".") for p in prefixes):
                out.append((node.lineno, name))
    return out


def test_ac2_hedging_has_no_upward_imports():
    files = sorted((ROOT / "quantark" / "hedging").rglob("*.py"))
    assert files, "quantark/hedging is empty"
    bad = {str(f.relative_to(ROOT)): h for f in files
           if (h := _hits(f, FORBIDDEN_IN_HEDGING))}
    assert not bad, bad


def test_ac2_no_old_path_importers_in_repo():
    tracked = subprocess.run(
        ["git", "ls-files", "quantark", "test", "example"], cwd=str(ROOT),
        capture_output=True, text=True, check=True).stdout.split("\n")
    bad, unparsed = {}, []
    for rel in tracked:
        if not rel.endswith(".py") or rel in SHIMS:
            continue
        p = ROOT / rel
        if not p.exists():
            continue
        try:
            h = _hits(p, OLD_PATHS)
        except SyntaxError:
            unparsed.append(rel)          # a file this interpreter cannot parse must not escape the check silently
            continue
        if h:
            bad[rel] = h
    assert not bad, bad
    assert not unparsed, unparsed
