"""Params-only guards (0.19.0 T11; spec AC1, AC2, AC6, D12, D19, amendments A11, A15, A17).

Four source guards over the git-TRACKED tree (an untracked file in a checkout -- an owner study folder -- is not
part of the release and is not scanned):

1. **Subclass guard (AC1 / D19).** No class defined in ``quantark/`` outside ``quantark/param`` subclasses a params
   market class (``RateCurve``, ``Carry``, ``BlackImpliedVolSurface``, ``HazardCurve``, ``SVIVolSurface``, the
   sticky-moneyness view, or any subclass of them -- directly or through another class defined outside params).
   The 15 inventor classes plus ``SignedDividendYield`` / ``ImpliedBasisYield`` no longer exist where they lived.
   Test doubles under ``test/`` are exempt (D19).
2. **Type-test guard (AC6 / A15).** In ``quantark/`` outside ``quantark/param``, nothing tests a value against a
   CONCRETE params market class of the rrf / carry / vol families: ``isinstance`` / ``issubclass`` (incl. tuples
   and ``A | B``), ``type(x)`` / ``x.__class__`` compared with ``is`` / ``==`` / ``in`` ..., a class-name string
   compared with ``__name__`` / ``__qualname__``, a ``case Cls()`` pattern, or a concrete class held in a
   tuple / list / set literal or as a dict key (a class collection is a type test in waiting). Tests against
   the family bases (``RateCurve``, ``Carry``, ``BlackImpliedVolSurface`` / ``VolatilitySurface``) are allowed;
   annotations are not tests. Consumers ask the params predicates (``is_flat_vol_surface`` ...), capabilities,
   or -- for the trading-clock wrappers -- ``is_clock_wrapped``. The only exceptions are the D12 model-data
   requirements in ``D12_ALLOWLIST`` (exact counts, so the list shrinks when a site goes).
   Names are resolved through the module's imports: ``from x import A as B``, ``param.FlatRateCurve``,
   ``quantark.param.vol.FlatVolSurface``, relative imports and the legacy flat roots (``from param import ...``).
3. **Rebuild-site constructor guard (A11).** In the modules whose job is to derive a stressed / bumped / scenario
   market from another one, every constructor call of a concrete params class (incl. ``Cls.from_*``) is on the
   counted ``CONSTRUCTOR_ALLOWLIST`` (inputs that are not another market's data). Scoped, not global: building a
   params object from data (replay rows, configs, user inputs, validation scripts) through its public
   constructor is the intended API (D16), and "built from another market's data" is a data-flow property a
   name-level scan cannot decide; the scoped list covers the modules where that pattern lived (T9 / T10).
4. **Removed-name guard (AC2 / A17).** No removed 0.18 name (C1, C2, C4, the D15 enums, the removed env field, the
   inventors) appears in the living tree: tracked ``*.py`` / ``*.md`` under ``quantark/``, ``test/``,
   ``example/``, ``README.md``, ``docs/*.md`` (top-level guides) and ``docs/execution/``. Excluded by A17 and not
   scanned: ``docs/superpowers/**``, evidence / cert / modelvalidation legacy JSON, CHANGELOG history, the other
   ``docs/<dir>/`` research / evidence trees. Exempt, by name (``FILE_EXEMPTIONS``): the three frozen 0.18
   reference modules, the hashed 2Y study file, this guard (it lists the names). Allowed hits elsewhere:
   - CODE: a name bound from a frozen reference module (``from test_param._legacy_carry import X``,
     ``old.X`` with ``old`` that module) -- the bitwise-equivalence tests;
   - TEXT: a name inside a comment or a string literal (in markdown: any line) that is marked historical: a
     ``HISTORICAL`` marker (the version ``0.18`` / ``0.18.x`` / ``0.19.0``, or the words ``removed`` / ``was`` /
     ``replaced`` / ``replaces``) on the same line, or on the line directly before it inside the SAME comment
     block / string literal / markdown paragraph (wrapped prose: "the removed 0.18\\n``X`` wrapper") --
     "was the 0.18 X". A name in code is never historical;
   - STRING literals in ``STRING_TABLE_EXEMPTIONS`` files (absence tables that assert the name is NOT importable).
   ``get_yield`` (the removed rate-free dividend reader) is guarded outside ``test/`` only: under ``test/`` it is
   called on frozen 0.18 reference objects and defined on D18 duck doubles that assert the env refuses them.

Each guard has a permanent planted-violation test that feeds it a synthetic source and asserts it fires.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import io
import pkgutil
import re
import subprocess
import tokenize
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import pytest

ROOT = Path(__file__).resolve().parents[2]
THIS = Path(__file__).resolve().relative_to(ROOT).as_posix()

#: the legacy flat import roots (``quantark/_compat.py``): ``from param import X`` is ``quantark.param.X``
_LEGACY_ROOTS = frozenset({"asset", "backtest", "cashleg", "dynamicscenario", "param", "portfolio", "priceenv", "rfq",
                           "simm", "stresstest", "util", "var"})


# ==================== shared machinery


def _tracked(*patterns: str) -> List[str]:
    out = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    return [p for p in out.splitlines() if p and (ROOT / p).is_file()]


@lru_cache(maxsize=None)
def _source(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _quantark_outside_param() -> List[str]:
    paths = [p for p in _tracked("quantark/*.py") if not p.startswith("quantark/param/")]
    assert len(paths) > 500, "the scan found too few quantark modules: wrong root?"
    return paths


def _module_of(rel: str) -> Tuple[str, str]:
    """(module name, package name) of a repo-relative ``*.py`` path."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
        return ".".join(parts), ".".join(parts)
    return ".".join(parts), ".".join(parts[:-1])


class _Imports:
    """Local name -> the dotted paths it may be bound to, from every import statement in a module (any scope) and
    every plain alias assignment ``Name = <expression naming an imported path>`` (any scope, alias chains followed:
    ``F = param.FlatRateCurve``, ``G = F``, ``H = getattr(param, "FlatRateCurve")``)."""

    def __init__(self, tree: ast.AST, rel: str):
        self.package = _module_of(rel)[1]
        self.bound: Dict[str, Set[str]] = {}
        aliases: List[Tuple[str, ast.AST]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self._bind(a.asname, a.name)
                    else:
                        root = a.name.split(".")[0]
                        self._bind(root, root)
            elif isinstance(node, ast.ImportFrom):
                base = self.absolute(node)
                for a in node.names:
                    if a.name != "*":
                        self._bind(a.asname or a.name, f"{base}.{a.name}" if base else a.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                aliases += [(t.id, node.value) for t in targets if isinstance(t, ast.Name)]
        changed = True
        while changed:                       # fixpoint: an alias of an alias
            changed = False
            for name, value in aliases:
                new = self.resolve(value) - self.bound.get(name, set())
                if new:
                    self.bound.setdefault(name, set()).update(new)
                    changed = True

    def absolute(self, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if node.level:
            pkg = self.package.split(".")
            if node.level > 1:
                pkg = pkg[: len(pkg) - (node.level - 1)]
            base = ".".join(pkg + ([base] if base else []))
        return base

    def _bind(self, name: str, dotted: str) -> None:
        self.bound.setdefault(name, set()).add(dotted)

    def resolve(self, node: ast.AST) -> Set[str]:
        """Dotted paths an expression names (``Name`` / ``Attribute`` chains and ``getattr(<path>, "<name>"[,
        default])`` string lookups), through the imports and aliases."""
        if isinstance(node, ast.Name):
            return set(self.bound.get(node.id, ()))
        if isinstance(node, ast.Attribute):
            return {f"{base}.{node.attr}" for base in self.resolve(node.value)}
        attr = _getattr_string(node)
        if attr is not None:
            return {f"{base}.{attr}" for base in self.resolve(node.args[0])}
        return set()


def _getattr_string(node: ast.AST) -> Optional[str]:
    """``"Name"`` for a ``getattr(<expr>, "Name"[, default])`` call, else ``None``."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            and len(node.args) in (2, 3) and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)):
        return node.args[1].value
    return None


@lru_cache(maxsize=None)
def _lookup(dotted: str):
    """The object a dotted path names (``quantark.*`` and the legacy flat roots only), or ``None``."""
    head = dotted.split(".")[0]
    if head in _LEGACY_ROOTS:
        dotted = f"quantark.{dotted}"
    elif head != "quantark":
        return None
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return None
        return obj
    return None


def _classes_named(node: ast.AST, imports: _Imports, wanted: FrozenSet[type]) -> List[Tuple[type, ast.AST]]:
    """The ``wanted`` classes an expression names: a name, an attribute chain, a tuple / list / set of them, or
    ``A | B``."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [hit for elt in node.elts for hit in _classes_named(elt, imports, wanted)]
    if isinstance(node, ast.Starred):
        return _classes_named(node.value, imports, wanted)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _classes_named(node.left, imports, wanted) + _classes_named(node.right, imports, wanted)
    out = []
    for dotted in imports.resolve(node):
        obj = _lookup(dotted)
        if isinstance(obj, type) and obj in wanted:
            out.append((obj, node))
            break
    return out


def _annotation_nodes(tree: ast.AST) -> Set[int]:
    """``id`` of every node inside an annotation (an annotation names a type; it does not test one)."""
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation is not None:
            roots.append(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            roots.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
    return {id(n) for root in roots for n in ast.walk(root)}


# ==================== the market classes


def _family_roots():
    from quantark.param.carry.base import Carry
    from quantark.param.rrf.rate_curve import RateCurve
    from quantark.param.vol.sticky import _StickyMoneynessView
    from quantark.param.vol.svi.svi_surface import SVIVolSurface
    from quantark.param.vol.vol_surface import BlackImpliedVolSurface

    return RateCurve, Carry, BlackImpliedVolSurface, SVIVolSurface, _StickyMoneynessView


def _subclass_roots():
    """AC1's roots: the rrf / carry / vol family roots and ``HazardCurve``."""
    from quantark.param.credit.hazard_curve import HazardCurve

    return _family_roots() + (HazardCurve,)


@lru_cache(maxsize=None)
def concrete_market_classes() -> FrozenSet[type]:
    """Every concrete (non-abstract) rrf / carry / vol class defined in ``quantark.param``.

    Credit hazard curves (``quantark/param/credit``) are NOT in the type-test set: the spec's Scope puts them
    outside the owner's family model (non-goal), so their consumers' class tests are not part of AC6. They are in
    the subclass guard (AC1 names ``HazardCurve``)."""
    import quantark.param as param

    roots = _family_roots()
    out = set()
    for info in pkgutil.walk_packages(param.__path__, "quantark.param."):
        module = importlib.import_module(info.name)
        for obj in vars(module).values():
            if (inspect.isclass(obj) and obj.__module__.startswith("quantark.param.") and issubclass(obj, roots)
                    and not inspect.isabstract(obj)):
                out.add(obj)
    return frozenset(out)


def test_concrete_market_classes_cover_every_family():
    names = {c.__name__ for c in concrete_market_classes()}
    assert {
        "FlatRateCurve", "ZeroCurve", "RolledRateCurve", "TradingClockRateCurve",
        "FlatVolSurface", "TermVolSurface", "GridVolSurface", "SVIVolSurface", "SABRVolSurface",
        "VannaVolgaVolSurface", "TermStructureVannaVolgaVolSurface", "TradingClockVolSurface",
        "CalendarQuotedVolSurface", "RolledVolSurface", "SkewSmileVolSurface", "_StickyMoneynessView",
        "FlatDividendYield", "DividendCurve", "FlatCarryYield", "CarryCurve", "TradingClockDividendYield",
        "CarryInvariantCarry", "RolledCarry", "DividendHeldCarry", "TailStressedCarry", "ShapeStressedCarry",
    } <= names
    # the bases are not concrete: testing against them is allowed
    assert not names & {"RateCurve", "Carry", "BlackImpliedVolSurface", "VolatilitySurface", "HazardCurve"}


# ==================== 1. subclass guard (AC1)


def subclass_violations(sources: Dict[str, str]) -> List[Tuple[str, str, int]]:
    """``(path, class, line)`` for every class in ``sources`` (repo-relative path -> text) whose bases reach a
    params market root, directly or through another class defined in ``sources`` (fixpoint)."""
    roots = _subclass_roots()
    parsed = {}
    for rel, text in sources.items():
        tree = ast.parse(text)
        parsed[rel] = (tree, _Imports(tree, rel), _module_of(rel)[0])
    flagged: Dict[str, Tuple[str, str, int]] = {}
    changed = True
    while changed:
        changed = False
        for rel, (tree, imports, module) in parsed.items():
            local = {n.name: f"{module}.{n.name}" for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                qual = f"{module}.{node.name}"
                if qual in flagged:
                    continue
                for base in node.bases:
                    paths = imports.resolve(base)
                    if isinstance(base, ast.Name) and base.id in local:
                        paths.add(local[base.id])
                    hit = any(p in flagged for p in paths) or any(
                        isinstance(_lookup(p), type) and issubclass(_lookup(p), roots) for p in paths)
                    if hit:
                        flagged[qual] = (rel, node.name, node.lineno)
                        changed = True
                        break
    return sorted(flagged.values())


def test_no_class_outside_param_subclasses_a_params_market_class():
    paths = _quantark_outside_param()
    assert subclass_violations({p: _source(p) for p in paths}) == []


#: where the inventors lived on 0.18.1 (db1391c4), and the two duck-typed ones (D18 / A7)
INVENTORS = (
    ("quantark.asset.equity.report.term_structure", "BucketedVolSurface"),
    ("quantark.asset.equity.report.term_structure", "ScaledVolSurface"),
    ("quantark.asset.equity.report.term_structure", "BucketedDividendYield"),
    ("quantark.asset.equity.report.term_structure", "ShiftedDividendYield"),
    ("quantark.asset.equity.report.term_structure", "SkewSmileVolSurface"),
    ("quantark.intraday.roll", "ShiftedRateCurve"),
    ("quantark.intraday.roll", "ShiftedDividendYield"),
    ("quantark.intraday.roll", "ShiftedTradingVolSurface"),
    ("quantark.backtest.replay.market", "ClockImpliedBasisYield"),
    ("quantark.backtest.replay.market", "ClockSignedDividendYield"),
    ("quantark.backtest.replay.market", "SignedDividendYield"),
    ("quantark.backtest.replay.market", "ImpliedBasisYield"),
    ("quantark.backtest.replay.carry_stress", "_DisplacedDividendYield"),
    ("quantark.backtest.replay.carry_stress", "TailStressedDividendYield"),
    ("quantark.backtest.replay.carry_stress", "ShapeStressedDividendYield"),
    ("quantark.sacva.exposure.curves", "ForwardRateCurve"),
    ("quantark.sacva.sensitivities.shifts", "ScaledVolSurface"),
)


@pytest.mark.parametrize("module, name", INVENTORS)
def test_inventor_classes_no_longer_exist(module, name):
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError:
        return                                           # the whole module went (report/term_structure.py)
    assert not hasattr(mod, name)


def test_no_inventor_name_is_defined_outside_param():
    names = {n for _, n in INVENTORS}
    defined = [(p, n.name, n.lineno) for p in _quantark_outside_param() for n in ast.walk(ast.parse(_source(p)))
               if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert defined == []


_PLANT = "quantark/backtest/replay/planted.py"


@pytest.mark.parametrize("source, expected", [
    ("from quantark.param import FlatVolSurface\nclass X(FlatVolSurface):\n    pass\n", ["X"]),
    ("from quantark.param.vol.vol_surface import FlatVolSurface as F\nclass X(F):\n    pass\n", ["X"]),
    ("import quantark.param as p\nclass X(p.RateCurve):\n    pass\n", ["X"]),
    ("import quantark.param.carry\nclass X(quantark.param.carry.Carry):\n    pass\n", ["X"]),
    ("from ...param import FlatRateCurve\nclass X(FlatRateCurve):\n    pass\n", ["X"]),
    ("from param import ZeroCurve\nclass X(ZeroCurve):\n    pass\n", ["X"]),
    ("from quantark.param.credit.hazard_curve import HazardCurve\nclass H(HazardCurve):\n    pass\n", ["H"]),
    ("from quantark.param.vol.svi.svi_surface import SVIVolSurface\nclass S(SVIVolSurface):\n    pass\n", ["S"]),
    # transitive: a class outside params subclassing an inventor is an inventor too
    ("from quantark.param.carry import Carry\nclass A(Carry):\n    pass\nclass B(A):\n    pass\n", ["A", "B"]),
    ("class Y(object):\n    pass\nfrom quantark.param import SpotQuote\nclass Z(SpotQuote):\n    pass\n", []),
])
def test_subclass_guard_fires_on_a_planted_inventor(source, expected):
    assert [name for _, name, _ in subclass_violations({_PLANT: source})] == expected


def test_subclass_guard_follows_a_class_defined_in_another_scanned_module():
    sources = {
        "quantark/backtest/replay/a.py":
            "from quantark.param import FlatRateCurve\nclass A(FlatRateCurve):\n    pass\n",
        "quantark/backtest/other/b.py": "from quantark.backtest.replay.a import A as Base\nclass B(Base):\n    pass\n",
    }
    assert sorted(name for _, name, _ in subclass_violations(sources)) == ["A", "B"]


# ==================== 2. type-test guard (A15)

_KINDS = ("isinstance", "type-compare", "name-compare", "match", "collection")

#: D12: an engine that consumes a model's OWN data names the model, not a capability -- local vol / SLV /
#: Heston-SLV read a ``GridVolSurface``'s cells (Dupire), SABR MC reads the SABR parameters, the VV engines / FX
#: bumps read the VV quotes (ATM / RR / BF) or rebound the VV smile. (path, class name) -> (number of tests, reason).
#: rfq's flat-only solvers ask the params predicates (no entry). Final review: FX VaR's VV quote shift is the params
#: op ``quote_vols_shifted`` behind ``is_vanna_volga_surface`` and the vol-model market vega asks
#: ``is_grid_vol_surface`` (both bitwise; entries removed); the vol-model scenario bump keeps its entry by the
#: controller's ruling (it READS the grid's shape, it builds nothing).
_GRID_LV = "D12: local-vol / SLV engine builds Dupire local vol from the GridVolSurface's market IV grid"
D12_ALLOWLIST: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("quantark/asset/equity/engine/mc/local_vol_mc_engine.py", "GridVolSurface"): (1, _GRID_LV),
    ("quantark/asset/equity/engine/mc/heston_slv_mc_engine.py", "GridVolSurface"): (1, _GRID_LV),
    ("quantark/asset/equity/engine/mc/barrier_vol_mc_engines.py", "GridVolSurface"): (1, _GRID_LV),
    ("quantark/asset/equity/engine/mc/dcn_vol_mc_engines.py", "GridVolSurface"): (1, _GRID_LV),
    ("quantark/asset/equity/engine/mc/phoenix_vol_mc_engines.py", "GridVolSurface"): (2, _GRID_LV + " (LV + SLV)"),
    ("quantark/asset/equity/engine/mc/snowball_vol_mc_engines.py", "GridVolSurface"): (2, _GRID_LV + " (LV + SLV)"),
    ("quantark/asset/equity/engine/pde/local_vol_surface.py", "GridVolSurface"): (1, _GRID_LV + " (PDE)"),
    ("quantark/asset/fx/engine/localvol_common.py", "GridVolSurface"): (1, _GRID_LV + " (FX)"),
    ("quantark/volmodels/risk/scenarios.py", "GridVolSurface"): (
        1, "D12: a vol-model scenario bump reads the grid's (maturity x strike) shape (a read; controller ruling, "
           "final review)"),
    ("quantark/asset/equity/engine/mc/sabr_mc_engine.py", "SABRVolSurface"): (
        1, "D12: SABR MC simulates the SABR model with the surface's own SABR parameters"),
    ("quantark/asset/fx/engine/analytical/garman_kohlhagen_engine.py", "VannaVolgaVolSurface"): (
        1, "D12: VV greeks go through the VV-smile bump path (quote data), not closed-form GK"),
    ("quantark/asset/fx/engine/analytical/fx_digital_engine.py", "VannaVolgaVolSurface"): (
        2, "D12: a VV smile prices the digital by call-spread replication on the VV quotes (price + greeks)"),
    ("quantark/asset/fx/engine/analytical/vannavolga/vv_barrier_engine.py", "VannaVolgaVolSurface"): (
        1, "D12: the VV barrier engine prices on the VV quotes (ATM / RR / BF)"),
    ("quantark/asset/fx/engine/base_fx_engine.py", "VannaVolgaVolSurface"): (
        2, "D12: FX spot / vega bumps rebound the VV smile and scale its quotes (sticky-delta)"),
    ("quantark/asset/fx/engine/base_fx_engine.py", "TermStructureVannaVolgaVolSurface"): (
        2, "D12: FX spot / vega bumps re-anchor every VV tenor slice and scale its quotes"),
}


def type_test_violations(rel: str, text: str) -> List[Tuple[str, str, int, str]]:
    """``(path, class, line, kind)`` for every test of a value against a concrete params market class."""
    concrete = concrete_market_classes()
    names = {c.__name__ for c in concrete}
    tree = ast.parse(text)
    imports = _Imports(tree, rel)
    annotations = _annotation_nodes(tree)
    seen: Set[int] = set()
    out = []

    def add(hits, kind):
        for cls, node in hits:
            seen.add(id(node))
            out.append((rel, cls.__name__, node.lineno, kind))

    def is_type_of(node):
        return ((isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "type"
                 and len(node.args) == 1)
                or (isinstance(node, ast.Attribute) and node.attr == "__class__"))

    def strings(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node]
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return [s for e in node.elts for s in strings(e)]
        return []

    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("isinstance", "issubclass") and len(node.args) == 2):
            add(_classes_named(node.args[1], imports, concrete), "isinstance")
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            if any(is_type_of(s) for s in sides):
                add([h for s in sides if not is_type_of(s) for h in _classes_named(s, imports, concrete)],
                    "type-compare")
            if any(isinstance(s, ast.Attribute) and s.attr in ("__name__", "__qualname__") for s in sides):
                for s in sides:
                    for c in strings(s):
                        if c.value in names:
                            out.append((rel, c.value, c.lineno, "name-compare"))
        elif isinstance(node, ast.MatchClass):
            add(_classes_named(node.cls, imports, concrete), "match")
    for node in ast.walk(tree):
        if id(node) in annotations:
            continue
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            elts = node.elts
        elif isinstance(node, ast.Dict):
            elts = [k for k in node.keys if k is not None]
        else:
            continue
        for elt in elts:
            if id(elt) in seen or id(elt) in annotations or isinstance(elt, (ast.Tuple, ast.List, ast.Set)):
                continue
            add(_classes_named(elt, imports, concrete), "collection")
    return out


def _over_allowlist(violations: Iterable[Tuple[str, str, int, str]]):
    counts = Counter((v[0], v[1]) for v in violations)
    return {key: n for key, n in counts.items() if n != D12_ALLOWLIST.get(key, (0, ""))[0]}


def test_type_tests_outside_param_are_only_the_d12_allowlist():
    violations = [v for p in _quantark_outside_param() for v in type_test_violations(p, _source(p))]
    unexpected = [v for v in violations if (v[0], v[1]) not in D12_ALLOWLIST]
    assert unexpected == []
    # exact counts both ways: a new test in an allowlisted file fails, and a removed one shrinks the list
    assert _over_allowlist(violations) == {}
    for (path, cls), (_, reason) in D12_ALLOWLIST.items():
        assert (ROOT / path).is_file() and reason.startswith("D12:") and cls in {
            "GridVolSurface", "SABRVolSurface", "VannaVolgaVolSurface", "TermStructureVannaVolgaVolSurface"}


@pytest.mark.parametrize("source, expected", [
    ("from quantark.param import FlatVolSurface\nisinstance(v, FlatVolSurface)\n",
     [("FlatVolSurface", "isinstance")]),
    ("from quantark.param.vol.vol_surface import FlatVolSurface as F\nok = isinstance(v, F)\n",
     [("FlatVolSurface", "isinstance")]),
    ("from quantark import param\nok = isinstance(v, param.FlatRateCurve)\n", [("FlatRateCurve", "isinstance")]),
    ("import quantark.param.vol\nok = isinstance(v, quantark.param.vol.FlatVolSurface)\n",
     [("FlatVolSurface", "isinstance")]),
    ("import quantark.param.carry as c\nok = issubclass(k, c.CarryCurve)\n", [("CarryCurve", "isinstance")]),
    ("from ...param import FlatRateCurve\nok = isinstance(v, FlatRateCurve)\n", [("FlatRateCurve", "isinstance")]),
    ("from param import FlatDividendYield\nok = isinstance(v, FlatDividendYield)\n",
     [("FlatDividendYield", "isinstance")]),
    ("from quantark.param import RateCurve, ZeroCurve\nok = isinstance(v, (RateCurve, ZeroCurve))\n",
     [("ZeroCurve", "isinstance")]),
    ("from quantark.param import FlatVolSurface, TermVolSurface\nok = isinstance(v, FlatVolSurface | TermVolSurface)\n",
     [("FlatVolSurface", "isinstance"), ("TermVolSurface", "isinstance")]),
    ("from quantark.param.vol import TradingClockVolSurface\nok = isinstance(v, TradingClockVolSurface)\n",
     [("TradingClockVolSurface", "isinstance")]),
    ("from quantark.param import FlatVolSurface\nok = type(v) is FlatVolSurface\n",
     [("FlatVolSurface", "type-compare")]),
    ("from quantark.param import ZeroCurve as Z\nok = v.__class__ == Z\n", [("ZeroCurve", "type-compare")]),
    ("from quantark.param.carry import DividendCurve, CarryCurve\nok = type(v) in (DividendCurve, CarryCurve)\n",
     [("DividendCurve", "type-compare"), ("CarryCurve", "type-compare")]),
    ("ok = type(v).__name__ == 'FlatVolSurface'\n", [("FlatVolSurface", "name-compare")]),
    ("ok = v.__class__.__name__ in ('GridVolSurface', 'Other')\n", [("GridVolSurface", "name-compare")]),
    ("from quantark.param import FlatVolSurface\nmatch v:\n    case FlatVolSurface():\n        pass\n",
     [("FlatVolSurface", "match")]),
    ("from quantark.param.vol.sticky import _StickyMoneynessView\nTYPES = (object, _StickyMoneynessView)\n",
     [("_StickyMoneynessView", "collection")]),
    ("from quantark.param import FlatRateCurve\nHANDLERS = {FlatRateCurve: str}\n", [("FlatRateCurve", "collection")]),
    # allowed: family bases, annotations, constructors, non-params classes, credit (out of the family model)
    ("from quantark.param import RateCurve, Carry, BlackImpliedVolSurface, VolatilitySurface\n"
     "ok = isinstance(v, (RateCurve, Carry)) or isinstance(v, BlackImpliedVolSurface | VolatilitySurface)\n", []),
    ("from typing import Tuple\nfrom quantark.param import ZeroCurve, FlatVolSurface\n"
     "def f(v: FlatVolSurface) -> Tuple[ZeroCurve, FlatVolSurface]:\n    x: ZeroCurve = ZeroCurve([(1.0, 0.0)])\n"
     "    return x, FlatVolSurface(0.2)\n", []),
    ("from quantark.param import SpotQuote\nok = isinstance(v, SpotQuote)\n", []),
    ("from quantark.param.credit.hazard_curve import FlatHazardCurve\nok = isinstance(v, FlatHazardCurve)\n", []),
])
def test_type_test_guard_fires_on_a_planted_test(source, expected):
    assert [(cls, kind) for _, cls, _, kind in type_test_violations(_PLANT, source)] == expected


def test_type_test_guard_counts_an_extra_test_in_an_allowlisted_file():
    path = "quantark/asset/equity/engine/mc/sabr_mc_engine.py"
    planted = _source(path) + "\n\ndef _extra(s):\n    return isinstance(s, SABRVolSurface)\n"
    assert _over_allowlist(type_test_violations(path, planted)) == {(path, "SABRVolSurface"): 2}
    assert _over_allowlist(type_test_violations(path, _source(path))) == {}


# ---- resolver evasions (final review): local aliases, star imports, getattr string lookups


def _is_param_module(dotted: str) -> bool:
    head = dotted.split(".")[0]
    full = f"quantark.{dotted}" if head in _LEGACY_ROOTS else dotted
    return full == "quantark.param" or full.startswith("quantark.param.")


def star_import_violations(rel: str, text: str) -> List[Tuple[str, str, int]]:
    """``(path, module, line)`` for every ``from <a quantark.param module> import *``: a star import binds the
    concrete classes under names no resolver can follow, so outside ``quantark/param`` it is forbidden."""
    tree = ast.parse(text)
    imports = _Imports(tree, rel)
    return [(rel, imports.absolute(node), node.lineno) for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names)
            and _is_param_module(imports.absolute(node))]


def getattr_lookup_violations(rel: str, text: str) -> List[Tuple[str, str, int]]:
    """``(path, class, line)`` for every ``getattr(<params module or class path>, "<ConcreteName>")``: a string
    lookup of a concrete params market class (whatever it is then used for)."""
    concrete = concrete_market_classes()
    tree = ast.parse(text)
    imports = _Imports(tree, rel)
    out = []
    for node in ast.walk(tree):
        if _getattr_string(node) is not None:
            out += [(rel, cls.__name__, node.lineno) for cls, _ in _classes_named(node, imports, concrete)]
    return out


def test_no_star_import_of_a_params_module_outside_param():
    assert [v for p in _quantark_outside_param() for v in star_import_violations(p, _source(p))] == []


def test_no_getattr_lookup_of_a_concrete_params_class_outside_param():
    assert [v for p in _quantark_outside_param() for v in getattr_lookup_violations(p, _source(p))] == []


@pytest.mark.parametrize("source, expected", [
    ("from quantark.param import *\n", ["quantark.param"]),
    ("from quantark.param.vol.vol_surface import *\n", ["quantark.param.vol.vol_surface"]),
    ("from ...param.carry import *\n", ["quantark.param.carry"]),                 # relative, from backtest/replay
    ("from param import *\n", ["param"]),                                          # the legacy flat root
    ("def f():\n    from quantark.param.rrf import *\n", ["quantark.param.rrf"]),
    ("from quantark.util.numerical import *\nfrom quantark.param import FlatRateCurve\n", []),
    ("from ..param import *\n", []),                         # quantark.backtest.param: not the params package
])
def test_star_import_guard_fires_on_a_planted_import(source, expected):
    assert [mod for _, mod, _ in star_import_violations(_PLANT, source)] == expected


@pytest.mark.parametrize("source, expected", [
    ("from quantark import param\nC = getattr(param, 'FlatRateCurve')\n", ["FlatRateCurve"]),
    ("import quantark.param.vol as v\nx = getattr(v, 'TermVolSurface', None)\n", ["TermVolSurface"]),
    ("import quantark\nx = getattr(quantark.param.carry, 'CarryCurve')\n", ["CarryCurve"]),
    ("from quantark import param\nb = getattr(param, 'RateCurve')\n", []),            # a family base: allowed
    ("def f(s):\n    return getattr(s, 'iv_scale', 1.0)\n", []),                       # an attribute, not a class
    ("from quantark import param\nx = getattr(param, name)\n", []),                    # not a string literal
])
def test_getattr_guard_fires_on_a_planted_lookup(source, expected):
    assert [cls for _, cls, _ in getattr_lookup_violations(_PLANT, source)] == expected


@pytest.mark.parametrize("source, expected", [
    # module-level alias, alias chain, alias inside a function, annotated alias, getattr alias
    ("from quantark.param import FlatVolSurface\nF = FlatVolSurface\nok = isinstance(v, F)\n",
     [("FlatVolSurface", "isinstance")]),
    ("from quantark import param\nA = param.ZeroCurve\nB = A\nok = type(v) is B\n", [("ZeroCurve", "type-compare")]),
    ("from quantark.param.carry import CarryCurve\ndef f(v):\n    C = CarryCurve\n    return isinstance(v, C)\n",
     [("CarryCurve", "isinstance")]),
    ("from typing import Any\nfrom quantark.param import FlatRateCurve\nR: Any = FlatRateCurve\n"
     "ok = isinstance(v, R)\n", [("FlatRateCurve", "isinstance")]),
    ("from quantark import param\nisinstance(v, getattr(param, 'GridVolSurface'))\n", [("GridVolSurface", "isinstance")]),
    ("from quantark import param\nG = getattr(param, 'GridVolSurface')\nok = isinstance(v, G)\n",
     [("GridVolSurface", "isinstance")]),
    # an alias of a base, or of a non-class value, is not a test of a concrete class
    ("from quantark.param import RateCurve\nR = RateCurve\nok = isinstance(v, R)\n", []),
    ("from quantark.param import FlatVolSurface\nF = FlatVolSurface(0.2)\nok = isinstance(v, type(F))\n", []),
])
def test_type_test_guard_follows_aliases_and_getattr(source, expected):
    assert [(cls, kind) for _, cls, _, kind in type_test_violations(_PLANT, source)] == expected


def test_subclass_guard_follows_an_alias():
    src = "from quantark.param import FlatRateCurve\nBase = FlatRateCurve\nclass X(Base):\n    pass\n"
    assert [name for _, name, _ in subclass_violations({_PLANT: src})] == ["X"]
    src = "from quantark import param\nclass Y(getattr(param, 'DividendCurve')):\n    pass\n"
    assert [name for _, name, _ in subclass_violations({_PLANT: src})] == ["Y"]


# ==================== 3. rebuild-site constructors (A11)

#: modules that derive a stressed / bumped / scenario market from another market (T9 rebuild sites, T10 bumps, and
#: the final review's additions: FI SIMM key-rate curve, replay futures carry / carry stress, SA-CVA sensitivities,
#: intraday roll, the bucketed coordinates and the surface-shock pipeline, vol-model market vega)
REBUILD_MODULES = (
    "quantark/stresstest/stress/stress_applicator.py",
    "quantark/stresstest/fx/fx_stress_applicator.py",
    "quantark/stresstest/credit/credit_stress_applicator.py",
    "quantark/dynamicscenario/engine.py",
    "quantark/dynamicscenario/fi/engine.py",
    "quantark/var/engines/historical.py",
    "quantark/var/engines/monte_carlo.py",
    "quantark/var/fx/revaluation.py",
    "quantark/backtest/strategy/scenarios.py",
    "quantark/asset/fx/engine/base_fx_engine.py",
    "quantark/execution/greeks.py",
    "quantark/rfq/registry.py",
    "quantark/rfq/builders.py",
    "quantark/pnlexplain/equity/factor_diff.py",
    "quantark/pnlexplain/equity/bucketed.py",
    "quantark/pnlexplain/equity/scenario.py",
    "quantark/asset/equity/riskmeasures/greeks/theta_decomposition.py",
    "quantark/asset/equity/riskmeasures/greeks/bump_envs.py",
    "quantark/asset/equity/riskmeasures/bucketed_greeks.py",
    "quantark/asset/equity/riskmeasures/carry_curve_buckets.py",
    "quantark/asset/equity/riskmeasures/bucketed_coordinates/bump_plans.py",
    "quantark/asset/equity/riskmeasures/bucketed_coordinates/rate_keyrate.py",
    "quantark/asset/equity/report/autocallable_risk_report.py",
    "quantark/volmodels/risk/scenarios.py",
    "quantark/backtest/replay/product_replay.py",
    "quantark/backtest/simulation/engine.py",
    "quantark/portfolio/fi/position.py",
    "quantark/backtest/replay/dividend_source.py",
    "quantark/backtest/replay/carry_stress.py",
    "quantark/sacva/sensitivities/__init__.py",
    "quantark/sacva/sensitivities/curve_bump.py",
    "quantark/sacva/sensitivities/engine.py",
    "quantark/sacva/sensitivities/shifts.py",
    "quantark/intraday/roll.py",
    "quantark/asset/equity/riskmeasures/bucketed_coordinates/carry_rhoq.py",
    "quantark/asset/equity/riskmeasures/bucketed_coordinates/vol_tenor_vega.py",
    "quantark/asset/equity/riskmeasures/surface_shock_pipeline.py",
    "quantark/asset/equity/riskmeasures/surface_shock_scenarios.py",
    "quantark/asset/vol_model_risk.py",
)

_ZERO = "the 'no carry object' zero constant FlatDividendYield(0.0) (A6 / RATE_KEYRATE), not another market's data"
_USER = "user / solver input number (rfq unknown, report override), not another market's data"
#: (path, class name) -> (count, reason)
CONSTRUCTOR_ALLOWLIST: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("quantark/rfq/builders.py", "FlatRateCurve"): (1, _USER),
    ("quantark/rfq/builders.py", "FlatVolSurface"): (1, _USER),
    ("quantark/rfq/builders.py", "FlatDividendYield"): (2, _USER),
    ("quantark/rfq/registry.py", "FlatDividendYield"): (1, _USER + " (D12 rfq flat-only q solver)"),
    ("quantark/rfq/registry.py", "FlatVolSurface"): (1, _USER + " (D12 rfq flat-only vol solver)"),
    ("quantark/stresstest/stress/stress_applicator.py", "FlatDividendYield"): (1, _ZERO),
    ("quantark/dynamicscenario/engine.py", "FlatDividendYield"): (2, _ZERO),
    ("quantark/asset/equity/riskmeasures/greeks/theta_decomposition.py", "FlatRateCurve"): (
        2, "zeroed theta leg FlatRateCurve(0.0) (a constant)"),
    ("quantark/asset/equity/riskmeasures/greeks/theta_decomposition.py", "FlatDividendYield"): (
        2, "zeroed theta leg FlatDividendYield(0.0) (a constant)"),
    ("quantark/asset/equity/riskmeasures/greeks/bump_envs.py", "FlatDividendYield"): (
        1, "rho-q bump of an absent dividend: the zero constant plus the bump number"),
    ("quantark/asset/equity/riskmeasures/bucketed_coordinates/bump_plans.py", "FlatDividendYield"): (1, _ZERO),
    ("quantark/asset/equity/riskmeasures/bucketed_coordinates/rate_keyrate.py", "FlatDividendYield"): (1, _ZERO),
    ("quantark/asset/equity/report/autocallable_risk_report.py", "FlatVolSurface"): (1, _USER),
    ("quantark/asset/equity/report/autocallable_risk_report.py", "FlatDividendYield"): (
        5, _USER + " (one q override) / " + _ZERO + " (four)"),
    ("quantark/backtest/simulation/engine.py", "FlatRateCurve"): (4, "simulated path rate number (D16 data)"),
    ("quantark/backtest/simulation/engine.py", "FlatVolSurface"): (3, "simulated path vol number (D16 data)"),
    ("quantark/backtest/replay/product_replay.py", "FlatDividendYield"): (1, "replay data row (D16)"),
    ("quantark/backtest/replay/product_replay.py", "FlatRateCurve"): (2, "replay data row (D16)"),
    ("quantark/backtest/replay/product_replay.py", "FlatVolSurface"): (2, "replay data row (D16)"),
    ("quantark/backtest/replay/product_replay.py", "CarryCurve"): (
        2, "replay futures nodes / surface-tail yields (D16 data convention)"),
    ("quantark/backtest/replay/product_replay.py", "CalendarQuotedVolSurface"): (
        1, "0.15.0 business-day clock wrapper of a calendar surface, built where the clock is known"),
    ("quantark/backtest/replay/dividend_source.py", "CarryCurve"): (
        1, "the params futures builder CarryCurve.from_index_futures itself (C4: futures prices -> carry), called on "
           "the replay chain (D16 data); no market arithmetic outside params"),
}


def constructor_calls(rel: str, text: str) -> List[Tuple[str, str, int]]:
    """``(path, class, line)`` for every call of a concrete params class or of its ``from_*`` constructor."""
    concrete = concrete_market_classes()
    tree = ast.parse(text)
    imports = _Imports(tree, rel)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr.startswith("from_"):
            func = func.value
        named = isinstance(func, (ast.Name, ast.Attribute)) or _getattr_string(func) is not None
        for cls, _ in _classes_named(func, imports, concrete) if named else ():
            out.append((rel, cls.__name__, node.lineno))
    return out


def _constructors_over_allowlist(calls) -> Dict[Tuple[str, str], int]:
    counts = Counter((c[0], c[1]) for c in calls)
    return {k: n for k, n in counts.items() if n != CONSTRUCTOR_ALLOWLIST.get(k, (0, ""))[0]}


def test_rebuild_sites_construct_only_the_allowlisted_markets():
    calls = []
    for rel in REBUILD_MODULES:
        assert (ROOT / rel).is_file(), rel
        calls += constructor_calls(rel, _source(rel))
    assert _constructors_over_allowlist(calls) == {}
    assert {k[0] for k in CONSTRUCTOR_ALLOWLIST} <= set(REBUILD_MODULES)


@pytest.mark.parametrize("source, expected", [
    ("from quantark import param\nx = param.FlatRateCurve(0.01)\n", ["FlatRateCurve"]),          # CP4's miss
    ("from quantark.param.vol.vol_surface import FlatVolSurface as F\nx = F(0.2)\n", ["FlatVolSurface"]),
    ("import quantark.param.vol\nx = quantark.param.vol.TermVolSurface([1.0, 2.0], [0.2, 0.2])\n",
     ["TermVolSurface"]),
    ("from quantark.param.carry import CarryCurve\nx = CarryCurve.from_forward_nodes(100.0, [])\n", ["CarryCurve"]),
    ("from quantark.param import FlatRateCurve\nx = base.parallel_shifted(0.01)\ny = FlatRateCurve\n", []),
    # resolver evasions (final review): an alias, an alias chain, a getattr lookup called directly or via from_*
    ("from quantark.param import FlatRateCurve\nF = FlatRateCurve\nx = F(0.01)\n", ["FlatRateCurve"]),
    ("from quantark import param\nA = param.ZeroCurve\nB = A\nx = B([(1.0, 0.02)])\n", ["ZeroCurve"]),
    ("from quantark import param\nx = getattr(param, 'FlatVolSurface')(0.2)\n", ["FlatVolSurface"]),
    ("import quantark.param.carry as c\nx = getattr(c, 'CarryCurve').from_forward_nodes(100.0, [])\n",
     ["CarryCurve"]),
])
def test_constructor_guard_fires_on_a_planted_rebuild(source, expected):
    assert [cls for _, cls, _ in constructor_calls("quantark/stresstest/stress/stress_applicator.py", source)] \
        == expected


def test_constructor_guard_counts_a_planted_extra_rebuild_in_an_allowlisted_file():
    path = "quantark/stresstest/stress/stress_applicator.py"
    planted = _source(path) + "\n\ndef _extra(env):\n    from quantark import param\n" \
                              "    return param.FlatDividendYield(env.get_div_yield(1.0))\n"
    assert _constructors_over_allowlist(constructor_calls(path, planted)) == {(path, "FlatDividendYield"): 2}


# ==================== 4. removed names (AC2 / A17)

#: C1 / C2 / C4 removed classes, the D15 relationship enums and the inventors (AC1; ``SkewSmileVolSurface`` is not
#: here: the name now belongs to the params composite, D14). The removed env fields are AC7's (test_carry_env.py).
REMOVED_NAMES = frozenset({
    # C1 rate
    "InterpolatedRateCurve", "LinearRateCurve", "LogLinearRateCurve", "CubicSplineRateCurve",
    "ParallelShiftRateCurve", "AnchoredParallelShiftRateCurve",
    # C2 vol
    "TermStructureVolSurface", "ParallelShiftVolSurface",
    # C4 carry
    "DividendYield", "ContinuousDividendYield", "NoDividend", "TermStructureDividendYield",
    "ParallelShiftDividendYield", "CarryInvariantDividendYield", "ForwardCarryCurve", "_CarryImpliedDividendYield",
    "CarryImpliedDividendYield", "BasisYield", "FlatBasisYield", "TermStructureBasisYield", "ZeroBasis",
    "TradingClockBasisYield", "BasisRelationshipMode",
    # D15
    "BasisDividendRelationshipMode",
    # inventors (AC1, A7)
    "BucketedVolSurface", "ScaledVolSurface", "BucketedDividendYield", "ShiftedDividendYield", "ShiftedRateCurve",
    "ShiftedTradingVolSurface", "ClockImpliedBasisYield", "_DisplacedDividendYield", "TailStressedDividendYield",
    "ShapeStressedDividendYield", "ForwardRateCurve", "ClockSignedDividendYield", "SignedDividendYield",
    "ImpliedBasisYield",
})
#: removed names guarded outside ``test/`` only, with the reason test/ keeps them
REMOVED_OUTSIDE_TEST = {
    "get_yield": "the removed rate-free dividend reader: test/ calls it on frozen 0.18 reference objects and "
                 "defines it on D18 duck doubles that assert the environment refuses them",
}

#: whole files exempt, with the reason
FILE_EXEMPTIONS: Dict[str, str] = {
    "test/test_param/_legacy_carry.py": "frozen verbatim 0.18 carry classes: the bitwise reference (T5 ruling)",
    "test/test_param/_legacy_consumers.py": "frozen verbatim pre-T4 consumer code over the 0.18 classes (T4)",
    "test/test_param/_legacy_rate_vol.py": "frozen verbatim 0.18 rate / vol classes and inventors (T7)",
    "example/case_studies/snowball_2y_tail_stability/s2ts/tails.py":
        "hashed 2Y study file (gpin.measures.S2TS_CODE_FILES): T14 owns its re-run and re-hash",
    THIS: "this guard: it lists the removed names",
}
#: files whose STRING literals may name removed names (their code and comments are still checked)
STRING_TABLE_EXEMPTIONS: Dict[str, str] = {
    "test/test_param/test_rate_vol_switch.py": "parametrised tables asserting each removed name is NOT importable "
                                               "and not in __all__ (AC2)",
}
#: a historical marker: the pre-redesign version (0.18 / 0.18.x), the redesign release (0.19.0), or prose saying the
#: name was removed / replaced / what something was
HISTORICAL = re.compile(r"(?<![\d.])(?:0\.18(?:\.\d+)?|0\.19\.0)(?![\d])|\b(?:removed|was|replaced|replaces)\b",
                        re.IGNORECASE)
_FROZEN_MODULES = frozenset({"_legacy_carry", "_legacy_consumers", "_legacy_rate_vol"})


def _living_tree() -> List[str]:
    paths = _tracked("quantark/*.py", "quantark/*.md", "test/*.py", "test/*.md", "example/*.py", "example/*.md",
                     "README.md", "docs/*.md", "docs/execution/*")
    keep = [p for p in paths if p.endswith((".py", ".md"))
            and (not p.startswith("docs/") or p.count("/") == 1 or p.startswith("docs/execution/"))]
    assert any(p.startswith("quantark/") for p in keep) and any(p.startswith("docs/execution/") for p in keep)
    return keep


def _word(names: Iterable[str]) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                      + r")(?![A-Za-z0-9_])")


def _frozen_positions(tree: ast.AST, lines: List[str]) -> Set[Tuple[int, int]]:
    """(row, char column) of every name bound from a frozen reference module: its import, its bare uses, and
    ``mod.Name`` on an alias of the module."""
    def is_frozen(dotted: str) -> bool:
        parts = dotted.split(".")
        return parts[-1] in _FROZEN_MODULES and parts[:-1] in (["test_param"], ["test", "test_param"], [])

    def char_col(row: int, byte_col: int) -> int:
        return len(lines[row - 1].encode("utf-8")[:byte_col].decode("utf-8", errors="replace"))

    names, modules, out = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            for a in node.names:
                if is_frozen(base) or (node.level == 1 and base in _FROZEN_MODULES):
                    names.add(a.asname or a.name)
                    out.add((a.lineno, char_col(a.lineno, a.col_offset)))
                elif is_frozen(f"{base}.{a.name}") or (node.level == 1 and not base and a.name in _FROZEN_MODULES):
                    modules.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if is_frozen(a.name) and a.asname:
                    modules.add(a.asname)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names:
            out.add((node.lineno, char_col(node.lineno, node.col_offset)))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
            row = node.end_lineno
            out.add((row, char_col(row, node.end_col_offset) - len(node.attr)))
    return out


def removed_name_violations(rel: str, text: str, names: FrozenSet[str] = REMOVED_NAMES) -> List[Tuple[str, int, str]]:
    """``(path, line, name)`` for every removed name in ``text`` the A17 rules do not allow."""
    if rel in FILE_EXEMPTIONS:
        return []
    pattern = _word(names)
    lines = text.splitlines()
    out = []

    def text_hits(row: int, chunk: str, before: Optional[str]):
        """Hits in one line of prose: historical when a marker is on this line or the line before it of the SAME
        comment block / string literal / markdown paragraph (``before``; ``None`` if this line starts it)."""
        for m in pattern.finditer(chunk):
            if not (HISTORICAL.search(chunk) or (before is not None and HISTORICAL.search(before))):
                out.append((rel, row, m.group(1)))

    if not rel.endswith(".py"):
        for row, line in enumerate(lines, 1):
            prev = lines[row - 2] if row > 1 and lines[row - 2].strip() else None
            text_hits(row, line, prev)
        return out
    frozen = _frozen_positions(ast.parse(text), lines)
    string_types = {tokenize.STRING} | {getattr(tokenize, t) for t in ("FSTRING_MIDDLE",) if hasattr(tokenize, t)}
    comments: Dict[int, str] = {}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.NAME and tok.string in names:
            if tok.start not in frozen:
                out.append((rel, tok.start[0], tok.string))
        elif tok.type == tokenize.COMMENT:
            row = tok.start[0]
            comments[row] = tok.string
            text_hits(row, tok.string, comments.get(row - 1))
        elif tok.type in string_types and rel not in STRING_TABLE_EXEMPTIONS:
            pieces = tok.string.split("\n")
            for offset, piece in enumerate(pieces):
                text_hits(tok.start[0] + offset, piece, pieces[offset - 1] if offset else None)
    return out


def test_no_removed_name_in_the_living_tree():
    violations = []
    for rel in _living_tree():
        violations += removed_name_violations(rel, _source(rel))
        if not rel.startswith("test/"):
            violations += removed_name_violations(rel, _source(rel), frozenset(REMOVED_OUTSIDE_TEST))
    assert violations == []


def test_the_exemptions_name_existing_files():
    tracked = set(_living_tree()) | {THIS}
    for rel, reason in {**FILE_EXEMPTIONS, **STRING_TABLE_EXEMPTIONS}.items():
        assert rel in tracked and reason, rel


@pytest.mark.parametrize("module", ["quantark.param", "quantark.param.rrf", "quantark.param.curve",
                                    "quantark.param.vol", "quantark.param.carry"])
def test_param_namespaces_export_no_removed_name(module):
    mod = importlib.import_module(module)
    assert not set(getattr(mod, "__all__", ())) & REMOVED_NAMES
    assert not {n for n in REMOVED_NAMES if hasattr(mod, n)}


@pytest.mark.parametrize("package", ["quantark/param/div", "quantark/param/basis"])
def test_the_removed_param_packages_are_gone(package):
    # the tracked tree, not ``import``: a stale ``__pycache__``-only directory left in a checkout imports as an empty
    # namespace package
    assert _tracked(f"{package}/*") == []
    assert not list((ROOT / package).glob("*.py"))


_LEG = "test/test_param/test_planted_equivalence.py"


@pytest.mark.parametrize("rel, source, expected", [
    # code: flagged
    (_PLANT, "from quantark.param import ZeroCurve as LinearRateCurve\nx = LinearRateCurve([])\n",
     ["LinearRateCurve", "LinearRateCurve"]),
    (_PLANT, "x = foo.ForwardCarryCurve(nodes)\n", ["ForwardCarryCurve"]),
    (_PLANT, "def f(env):\n    return env.div_yield.get_yield(1.0)\n", []),       # get_yield: its own list
    # text: flagged unless historical
    (_PLANT, "x = 1  # build a TermStructureVolSurface here\n", ["TermStructureVolSurface"]),
    (_PLANT, "x = 1  # was the 0.18 TermStructureVolSurface\n", []),
    (_PLANT, "x = 1  # the removed ParallelShiftRateCurve wrapper\n", []),
    (_PLANT, '"""Prices on a NoDividend market."""\n', ["NoDividend"]),
    (_PLANT, '"""Prices on a FlatDividendYield.\n\n0.18.1 priced on NoDividend.\n"""\n', []),
    (_PLANT, '"""It no longer wraps a curve in the removed 0.18\n``ParallelShiftRateCurve``.\n"""\n', []),
    (_PLANT, '"""It no longer wraps a curve in the removed 0.18.\n\n``ParallelShiftRateCurve``.\n"""\n',
     ["ParallelShiftRateCurve"]),                       # a blank line breaks the paragraph: not the line before
    (_PLANT, "# the removed 0.18\n# LinearRateCurve wrapper\nx = 1\n", []),
    (_PLANT, "# the removed 0.18\nx = 1\n# LinearRateCurve wrapper\n", ["LinearRateCurve"]),
    (_PLANT, "removed = 1  # LinearRateCurve\n", ["LinearRateCurve"]),       # the marker must be in the comment
    (_PLANT, 'x = "ContinuousDividendYield"\n', ["ContinuousDividendYield"]),
    (_PLANT, "x = f'{q} BasisDividendRelationshipMode'\n", ["BasisDividendRelationshipMode"]),
    ("docs/GUIDE.md", "Use `ZeroBasis()` for no carry.\n", ["ZeroBasis"]),
    ("docs/GUIDE.md", "`ZeroBasis()` was replaced by `FlatCarryYield(0.0)`.\n", []),
    # frozen reference module usage: allowed; the same name bound elsewhere: flagged
    (_LEG, "from test_param._legacy_rate_vol import LinearRateCurve, LogLinearRateCurve as LL\n"
           "x = LinearRateCurve([]), LL([])\n", []),
    (_LEG, "def t():\n    from test_param import _legacy_carry as old\n    return old.NoDividend(), "
           "other.NoDividend()\n", ["NoDividend"]),
    (_LEG, "import test_param._legacy_carry as old\nx = old.ZeroBasis()\n", []),
    # named string-table exemption: strings only
    ("test/test_param/test_rate_vol_switch.py", 'X = ("LinearRateCurve",)\ny = LinearRateCurve\n',
     ["LinearRateCurve"]),
    (THIS, "x = LinearRateCurve\n", []),
])
def test_removed_name_guard_fires_on_a_planted_name(rel, source, expected):
    assert [name for _, _, name in removed_name_violations(rel, source)] == expected


def test_removed_name_guard_watches_get_yield_outside_test():
    src = "def f(env):\n    return env.div_yield.get_yield(1.0)\n"
    assert [n for _, _, n in removed_name_violations(_PLANT, src, frozenset(REMOVED_OUTSIDE_TEST))] == ["get_yield"]


# ==================== fixes the guards surfaced


def _carry_samples():
    """One or more objects of every concrete ``Carry`` class (incl. nested carry-invariant views)."""
    from datetime import datetime

    from quantark.param import FlatRateCurve, ZeroCurve
    from quantark.param.carry import (CarryCurve, DividendCurve, FlatCarryYield, FlatDividendYield,
                                      TradingClockDividendYield)
    from quantark.util.calendar import CalendarType, create_calendar
    from quantark.util.calendar.trading_clock import BusinessTimeMap, TradingClock

    r, r2 = FlatRateCurve(0.02), ZeroCurve([(0.5, 0.018), (2.0, 0.024)])
    flat, dc = FlatDividendYield(0.012), DividendCurve([0.5, 1.0, 2.0], [0.01, 0.02, 0.03])
    fc, cc = FlatCarryYield(0.01), CarryCurve([(0.5, 0.004), (1.0, 0.01), (2.0, 0.018)])
    m = BusinessTimeMap(TradingClock(create_calendar(CalendarType.CHINA_SSE, year_range=(2026, 2028)), 244),
                        datetime(2026, 2, 9), datetime(2028, 2, 9))
    out = [flat, dc, dc.adjusted(0.001), fc, cc, TradingClockDividendYield(dc, m)]
    for base in (flat, dc, fc, cc):
        out += [base.rolled(0.1), base.tail_stressed(1.0, 0.01), base.dividend_held(r),
                base.carry_invariant(r), base.carry_invariant(r2, futures_built=True).adjusted(0.002),
                base.carry_invariant(r).carry_invariant(r2)]
    out += [dc.shape_stressed(0.0, 1.0, 0.001), flat.shape_stressed(0.0, 1.0, 0.001)]
    return out


def test_is_dividend_curve_answers_what_the_times_probe_answered():
    """T10's ``hasattr(div, "times")`` node-path probe in bump_plans became ``is_dividend_curve``: the same answer
    on every concrete carry class (a dividend curve, or a carry-invariant view over one -- the futures builders)."""
    from quantark.param.carry import Carry, CarryInvariantCarry, DividendCurve
    from quantark.param.carry.composites import is_dividend_curve

    samples = _carry_samples()
    types = {type(s) for s in samples}
    # every concrete carry class is sampled, itself or through its subclasses (``_DisplacedCarry`` is a base)
    assert all(any(issubclass(t, c) for t in types)
               for c in concrete_market_classes() if issubclass(c, Carry))
    for s in samples:
        assert is_dividend_curve(s) == hasattr(s, "times"), s
    assert sum(map(is_dividend_curve, samples)) >= 4
    from quantark.param import FlatRateCurve
    assert is_dividend_curve(DividendCurve([0.5, 1.0], [0.01, 0.02]).carry_invariant(FlatRateCurve(0.0))) is True
    assert not is_dividend_curve(None)
    assert isinstance(samples[0], Carry) and not isinstance(samples[0], CarryInvariantCarry)


def test_bump_plans_recognises_the_dividend_node_path_by_predicate():
    text = _source("quantark/asset/equity/riskmeasures/bucketed_coordinates/bump_plans.py")
    assert 'hasattr(div, "times")' not in text and "is_dividend_curve(div)" in text
