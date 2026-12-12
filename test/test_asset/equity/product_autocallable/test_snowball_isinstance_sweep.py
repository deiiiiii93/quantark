"""Every place quantark names ``SnowballOption`` says how the knock-in-termination snowball (N1) is handled there.

``KnockInTerminationSnowballOption`` subclasses ``SnowballOption`` (spec 2026-12-10 D6), so any ``isinstance`` test,
exact-type comparison or type-keyed table naming ``SnowballOption`` either catches N1 (and could price it as a plain
snowball) or misses it (and sends it elsewhere). This sweep (spec A7/AC8) parses every module under ``quantark/`` and
collects each reference to the name ``SnowballOption`` -- a ``Name``, an ``Attribute`` ending in it, or the string
``"SnowballOption"`` -- outside constructor calls (``SnowballOption(...)``), annotations, imports and ``__all__``. That
covers ``isinstance``/``issubclass`` calls (tuples and multi-line calls included), ``type(x) is/in/==`` comparisons,
dict/tuple/set/list literals, class attributes, return values and default fallbacks.

Each site is keyed ``relpath::qualname`` (the enclosing class/function chain, ``<module>`` at top level), with
``#1..#n`` when one scope names it more than once (in source order). The found set must EQUAL ``ALLOWLIST``: a new
site fails until it is listed with how N1 is handled there, and a stale entry fails until removed.

Reason vocabulary: "N1 routed first to X" (an N1 branch precedes the site), "N1 matched (subclass): ..." (the site
accepts N1 and what then happens), "exact-type: N1 not matched, ..." (and where it falls), "N1 has its own entry",
and "out of scope (...) -- open item:" for consumers excluded by the spec (vol models, SA-CVA, conditional MC, backtest
simulation) that are not refused (owner rule: no wrong-engine guards). The desk-layer sites T13a left to T13b are
finalized: no "T13b" placeholder reason remains.
"""
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "quantark"
TARGET = "SnowballOption"

_OPEN_N1_SNOWBALL = "open item: prices N1 as a plain snowball (no knock-in termination)"

ALLOWLIST = {
    # --- product layer -----------------------------------------------------------------------------------------------
    "quantark/asset/equity/product/option/ki_termination_snowball_option.py::<module>":
        "class definition: KnockInTerminationSnowballOption(SnowballOption) is N1 itself",
    "quantark/asset/equity/product/option/ko_reset_snowball_option.py::<module>":
        "class definition: KnockOutResetSnowballOption(SnowballOption); N1 is not a KO-reset (siblings)",
    # --- MC ----------------------------------------------------------------------------------------------------------
    "quantark/asset/equity/engine/mc/snowball_mc_engine.py::SnowballMCEngine.price#1":
        "N1 matched (subclass): type guard accepts N1; price() routes N1 to _compute_payoffs_ki_termination "
        "(adaptive RQMC raises NotImplementedError TODO(owner))",
    "quantark/asset/equity/engine/mc/snowball_mc_engine.py::SnowballMCEngine.price#2":
        "N1 routed first to _ki_termination_decided_at_expiry (T <= 0); exact-type snowball branch never sees N1",
    "quantark/asset/equity/engine/mc/snowball_mc_engine.py::SnowballMCEngine.build_rqmc_session_spec":
        "N1 matched (subclass): type guard; the N1 branch after it raises NotImplementedError TODO(owner)",
    "quantark/asset/equity/engine/mc/snowball_mc_engine.py::SnowballMCEngine.calculate_event_stats":
        "N1 matched (subclass): type guard; statistics built by ki_termination_event_statistics (family "
        "ki_termination)",
    "quantark/asset/equity/engine/mc/snowball_mc_engine.py::SnowballMCEngine._validate_inputs":
        "N1 routed first to the DISCRETE-knock-in re-check; the shared KO-schedule check applies to N1 unchanged",
    # --- PDE ---------------------------------------------------------------------------------------------------------
    "quantark/asset/equity/engine/pde/core/statistics/terminal.py::knocked_out_event_statistics":
        "exact-type: N1 not in the tuple; by_record also set by the solver flag _prices_ki_termination, so N1 takes "
        "the per-record KO decision (family ki_termination via the N1 statistics)",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver":
        "N1 matched (subclass): _supported_product_type accepts N1 on the plain solver -- sibling pairing, not "
        "refused (owner rule); " + _OPEN_N1_SNOWBALL + " when handed directly; PDEEngine/factory/scenario grid "
        "route N1 to KITerminationSnowballPDESolver",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver._event_stats_product_type":
        "N1 matched (subclass): accepted by calculate_event_stats; KITerminationSnowballPDESolver produces the "
        "ki_termination statistics through its own adapter",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver._shared_ko_instants":
        "exact-type: N1 not matched; overridden in KITerminationSnowballPDESolver with the plain-snowball rule",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver._deciding_record_at_valuation":
        "exact-type: N1 not matched; overridden in KITerminationSnowballPDESolver with the plain-snowball rule",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver._calculate_terminal_value":
        "exact-type: N1 not matched; overridden in KITerminationSnowballPDESolver (the N1 decision at valuation)",
    "quantark/asset/equity/engine/pde/snowball_pde_solver.py::SnowballPDESolver._calculate_terminal_delta":
        "exact-type: N1 not matched; overridden in KITerminationSnowballPDESolver (the termination's slope)",
    "quantark/asset/equity/engine/pde/snowball_vol_pde_solvers.py::_Heston2DSnowballPDEBase.greek_time_grid_policy#1":
        "out of scope (Heston/SLV 2D PDE) -- N1 matched (maturity read only); never reached for N1: "
        "_Heston2DSnowballPDEBase._validate_product raises NotImplementedError (TODO(owner): no termination seed)",
    "quantark/asset/equity/engine/pde/snowball_vol_pde_solvers.py::_Heston2DSnowballPDEBase.greek_time_grid_policy#2":
        "out of scope (Heston/SLV 2D PDE) -- N1 matched (discrete-KI grid refinement only); never reached for N1: "
        "_Heston2DSnowballPDEBase._validate_product raises NotImplementedError (TODO(owner): no termination seed)",
    "quantark/asset/equity/engine/pde_engine.py::PDEEngine":
        "N1 has its own entry: PRODUCT_SOLVER_MAP (exact type) maps N1 to KITerminationSnowballPDESolver",
    # --- QUAD --------------------------------------------------------------------------------------------------------
    "quantark/asset/equity/engine/quad/engine_switch.py::<module>":
        "N1 has its own entry: _V2_ENGINES (exact type) maps N1 to KITerminationSnowballQuadEngineV2",
    "quantark/asset/equity/engine/quad/v1/march.py::V1MarchMixin._maturity_payoff_v0_cash.sweep":
        "exact-type: N1 not matched; its not-knocked-in redemption takes the per-node sweep (one product call "
        "per node), as every product did before the fixed-rebate shortcut",
    "quantark/asset/equity/engine/quad/v1/snowball.py::SnowballQuadEngine._price_once#1":
        "N1 matched (subclass): type guard of SnowballQuadEngine and its subclass KITerminationSnowballQuadEngine; "
        "the plain engine handed N1 directly is a sibling pairing, not refused (owner rule) -- " + _OPEN_N1_SNOWBALL
        + "; the replay factory, risk report and scenario grid route N1 to KITerminationSnowballQuadEngine",
    "quantark/asset/equity/engine/quad/v1/snowball.py::SnowballQuadEngine._price_once#2":
        "exact-type: N1 not matched at expiry; KITerminationSnowballQuadEngine decides an expired N1 before it",
    "quantark/asset/equity/engine/quad/v1/snowball.py::SnowballQuadEngine._event_stats_product_type":
        "N1 matched (subclass): accepted by calculate_event_stats; KITerminationSnowballQuadEngine builds the "
        "ki_termination statistics",
    "quantark/asset/equity/engine/quad/v1/snowball.py::SnowballQuadEngine._shared_ko_instants":
        "exact-type: N1 not matched; overridden in KITerminationSnowballQuadEngine with the plain-snowball rule",
    "quantark/asset/equity/engine/quad/v2/adapters.py::compile_contract":
        "N1 has its own entry: the exact-type allow-list names N1; compile_contract builds the termination for it",
    "quantark/asset/equity/engine/quad/v2/engine.py::SnowballQuadEngineV2":
        "exact-type: SnowballQuadEngineV2.product_type refuses N1 (pre-existing ValidationError); N1 routes to "
        "KITerminationSnowballQuadEngineV2 via _V2_ENGINES",
    # --- engine-layer registries ------------------------------------------------------------------------------------
    "quantark/asset/equity/engine/settlement_support.py::<module>":
        "N1 has its own entry: _EVENT_PRODUCT_NAMES lists KnockInTerminationSnowballOption (exact names)",
    "quantark/asset/equity/riskmeasures/greeks/theta_shift.py::shift_for_theta":
        "N1 routed first to _ki_termination_outcome: a knock-in at t0 ends the note, paid at its settlement",
    "quantark/execution/scenario_grid/builder.py::pde_solver_type":
        "N1 has its own entry: the exact-type table maps N1 to KITerminationSnowballPDESolver",
    "quantark/asset/equity/report/autocallable_risk_report.py::_select_snowball_pricing_engine":
        "exact-type fallback: SnowballOption only when no product is given; N1's type routes to its own V2 engine, "
        "and the V1/PDE/MC branches read the _V1_ENGINES / _PDE_ENGINES / _MC_ENGINES tables",
    "quantark/asset/equity/report/autocallable_risk_report.py::<module>#1":
        "N1 routed first: _V1_ENGINES lists KnockInTerminationSnowballOption (KITerminationSnowballQuadEngine) "
        "before the SnowballOption row, KO-reset before both",
    "quantark/asset/equity/report/autocallable_risk_report.py::<module>#2":
        "N1 routed first: _PDE_ENGINES lists KnockInTerminationSnowballOption (KITerminationSnowballPDESolver) "
        "before the SnowballOption row, KO-reset before both",
    "quantark/asset/equity/report/autocallable_risk_report.py::<module>#3":
        "N1 matched (subclass): the _MC_ENGINES SnowballOption row, SnowballMCEngine, which routes N1 to its "
        "termination kernel internally",
    "quantark/asset/equity/report/autocallable_risk_report.py::main":
        "N1 matched (subclass): accepted; the report's engines come from _select_snowball_pricing_engine, which "
        "routes N1 to its own engines",
    # --- backtest replay -----------------------------------------------------------------------------------------
    "quantark/backtest/replay/engine_factory.py::create_autocallable_engine#1":
        "N1 matched (subclass): SnowballMCEngine, which routes N1 to its termination kernel internally",
    "quantark/backtest/replay/engine_factory.py::create_autocallable_engine#2":
        "N1 matched (subclass): admitted to QUAD; V2 by exact type via _V2_ENGINES (KITerminationSnowballQuadEngineV2)",
    "quantark/backtest/replay/engine_factory.py::create_autocallable_engine#3":
        "N1 routed first to KITerminationSnowballQuadEngine (QUAD V1); PDE goes through PDEEngine's exact map",
    "quantark/backtest/replay/dashboard.py::AutocallableBacktestDashboard._build_risk_snapshots":
        "N1 matched (subclass): snapshots priced on create_surface_engine (the replay factory routes N1 to its own "
        "engines)",
    "quantark/backtest/replay/config.py::ReplayBacktestConfig.__post_init__":
        "N1 matched (subclass): accepted under vol_model != 'bsm', not refused (owner rule no wrong-engine guards); "
        "create_vol_model_engine routes N1 to LocalVolKITerminationSnowballPDESolver (localvol, pde); the Heston / "
        "SLV PDE solvers raise NotImplementedError on N1 at the first price (TODO(owner)); the vol-model MC engines "
        "run the N1 kernel on their paths (measured correct at the flat-vol limit, 2026-12-11)",
    "quantark/backtest/replay/engine.py::ReplayBacktestEngine._validate_trade_legs":
        "N1 matched (subclass): cash legs accepted; its knock-in termination books them through "
        "realized_leg_outcome -> RealizedOutcome.ki_termination (termination_reason 'ki_termination')",
    # --- lifecycle, cash legs, intraday, RFQ ---------------------------------------------------------------------------
    "quantark/asset/equity/lifecycle/manager.py::PortfolioLifecycleManager.register_positions":
        "N1 matched (subclass): tracker_for gives it AutocallableLifecycleTracker, whose knock-in loop terminates an "
        "N1 on a KI fixing (KO wins the tie) and books get_knock_in_settlement at the record's settlement",
    "quantark/cashleg/folding.py::_event_structure":
        "N1 routed first: _overlay_refusal raises CapabilityError (no overlay slot for a per-record knock-in "
        "termination); folded_trade_value values N1 TOTAL on the engine's event route and refuses DRILLDOWN; a "
        "KO-reset with a reset trigger refuses both modes",
    "quantark/intraday/capability.py::_rows#1":
        "exact-type: N1 has its own entry (KITerminationSnowballPDESolver, discrete); this row is the plain snowball's",
    "quantark/intraday/capability.py::_rows#2":
        "exact-type: N1 has its own entry (SnowballMCEngine, discrete); this row is the plain snowball's",
    "quantark/intraday/capability.py::_rows#3":
        "exact-type: N1 has its own entry (KITerminationSnowballQuadEngineV2, discrete); this row is the plain "
        "snowball's",
    "quantark/intraday/capability.py::_rows#4":
        "exact-type: the plain snowball's QUAD V2 continuous row; N1 monitors discretely only (the product refuses "
        "continuous knock-in), so it has no continuous row",
    "quantark/intraday/engines/base.py::decides_at_valuation":
        "exact-type: N1 has its own entry in the tuple (its maturity close is decided on the spot through the "
        "runtime's resolution; a knock-in there pays the settlement)",
    "quantark/intraday/events.py::resolve_timeline":
        "exact-type: N1 has its own entry (_autocallable_events with ki_settles: each knock-in pays at its record's "
        "settlement)",
    "quantark/rfq/registry.py::_register_default_products":
        "N1 has its own entry: PRODUCT_BUILDERS registers KnockInTerminationSnowballOption (alias "
        "ki_termination_snowball_option); the triggered KO-reset builds through the KO-reset builder",
    "quantark/rfq/registry.py::_register_default_unknowns#1":
        "N1 has its own entry: initial_price lists KnockInTerminationSnowballOption explicitly",
    "quantark/rfq/registry.py::_register_default_unknowns#2":
        "N1 has its own entry: ko_rate lists KnockInTerminationSnowballOption; set through barrier_config (type kept)",
    "quantark/rfq/registry.py::_register_default_unknowns#3":
        "N1 has its own entry: ko_barrier lists KnockInTerminationSnowballOption; set through barrier_config (type "
        "kept)",
    "quantark/rfq/registry.py::_register_default_unknowns#4":
        "N1 has its own entry: ki_barrier lists KnockInTerminationSnowballOption; set through barrier_config (type "
        "kept)",
    # --- out of scope (spec non-goals): refused with NotImplementedError where the math is missing ----------------
    "quantark/montecarlo/conditional_snowball.py::_validate_supported_product":
        "out of scope (conditional snowball MC) -- N1 matched (subclass), then refused: NotImplementedError "
        "(TODO(owner): no knock-in termination in the conditional moments); the engines' RQMC route refuses N1 first",
    "quantark/sacva/exposure/snowball_surface.py::build_snowball_surface":
        "out of scope (SA-CVA exposure) -- N1 matched (subclass), then refused before the engine check: "
        "NotImplementedError (TODO(owner): no knock-in termination state in the two-regime surface)",
    "quantark/backtest/simulation/config.py::EnsembleConfig.__post_init__":
        "out of scope (simulated-path backtest) -- N1 matched (subclass), then refused: NotImplementedError "
        "(TODO(owner): the vector lifecycle has no knock-in termination; it used to crash on the first knock-in)",
    "quantark/backtest/simulation/pricing/repricing.py::RepricingPricer.__init__":
        "out of scope (simulated-path backtest) -- N1 matched only for the PDE greeks-carry-price shortcut; never "
        "reached for N1: EnsembleConfig refuses it first",
}


_VOL_MC = ("out of scope (vol-model MC) -- inherits SnowballMCEngine.price, so N1 runs the knock-in-termination "
           "kernel and a triggered KO-reset the trigger kernel on this model's paths; measured correct at the "
           "flat-vol limit (2026-12-11, 100k paths: N1 z within +-1.3, triggered KO-reset within +-0.8 of the pinned "
           "path reference)")
_VOL_MC_LV = (_VOL_MC + "; estimator='one_step_survival' raises NotImplementedError on N1 (TODO(owner): its "
              "_compute_payoffs override has no termination; it priced N1 as the plain snowball, z +11.9)")
_VOL_PDE_SNOWBALL_LV = ("out of scope (local-vol 1D PDE) -- N1 matched (subclass): _supported_product_type = "
                        "SnowballOption accepts N1 handed directly; " + _OPEN_N1_SNOWBALL + "; not refused (owner "
                        "rule); the replay factory routes N1 to LocalVolKITerminationSnowballPDESolver")
_VOL_PDE_SNOWBALL_2D = ("out of scope (vol-model 2D PDE) -- N1 matched (subclass), then refused: "
                        "_Heston2DSnowballPDEBase._validate_product raises NotImplementedError (TODO(owner): no "
                        "termination seed on the 2D ADI march)")
_VOL_PDE_KO_RESET_2D = ("out of scope (vol-model 2D PDE) -- a KO-reset with a reset trigger raises NotImplementedError "
                        "at the native march (vol_model_statistics._prepare) and on the surrogate statistics "
                        "(TODO(owner): no reset-trigger surface); expired / knocked-out-at-valuation notes are "
                        "decided by the 1D KO-reset family")
_VOL_PDE_KO_RESET_LV = ("out of scope (local-vol 1D PDE) -- inherits the 1D KO-reset march with the trigger; measured "
                        "correct at the flat-vol limit (2026-12-11: -0.003 vs the pinned path reference on "
                        "conditional|1y_flat and conditional_triggered|1y_flat)")

#: Engines that name no ``SnowballOption`` themselves but inherit a snowball engine's route: the vol models the spec
#: excludes (D1). Kept truthful by ``test_vol_model_snowball_engines_are_all_documented``.
INHERITED_ROUTES = {
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines._VolModelSnowballMCBase": _VOL_MC,
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines.LocalVolSnowballMCEngine": _VOL_MC_LV,
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines.HestonSnowballMCEngine": _VOL_MC,
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines.QESnowballMCEngine": _VOL_MC,
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines.HestonSLVSnowballMCEngine": _VOL_MC,
    "quantark.asset.equity.engine.mc.snowball_vol_mc_engines.HestonSLVQESnowballMCEngine": _VOL_MC,
    "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers._Heston2DSnowballPDEBase": _VOL_PDE_SNOWBALL_2D,
    "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers.LocalVolSnowballPDESolver": _VOL_PDE_SNOWBALL_LV,
    "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers.HestonSnowballPDESolver": _VOL_PDE_SNOWBALL_2D,
    "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers.HestonSLVSnowballPDESolver": _VOL_PDE_SNOWBALL_2D,
    "quantark.asset.equity.engine.pde.ko_reset_vol_pde_solvers.LocalVolKOResetSnowballPDESolver": _VOL_PDE_KO_RESET_LV,
    "quantark.asset.equity.engine.pde.ko_reset_vol_pde_solvers.HestonKOResetSnowballPDESolver": _VOL_PDE_KO_RESET_2D,
    "quantark.asset.equity.engine.pde.ko_reset_vol_pde_solvers.HestonSLVKOResetSnowballPDESolver":
        _VOL_PDE_KO_RESET_2D,
}


class _Collector(ast.NodeVisitor):
    """Each reference to ``SnowballOption`` with its enclosing qualname (see the module docstring)."""

    def __init__(self):
        self.scope = []
        self.found = []
        self.skip = set()

    def _mark_skipped(self, node):
        if node is not None:
            self.skip.update(id(sub) for sub in ast.walk(node))

    def visit_FunctionDef(self, node):
        self._mark_skipped(node.returns)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg,
                    node.args.kwarg):
            if arg is not None:
                self._mark_skipped(arg.annotation)
        for decorator in node.decorator_list:
            self.visit(decorator)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            self.visit(default)
        self.scope.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for base in (*node.bases, *node.keywords, *node.decorator_list):
            self.visit(base)
        self.scope.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self.scope.pop()

    def visit_AnnAssign(self, node):
        self._mark_skipped(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            return
        self.generic_visit(node)

    def visit_Import(self, node):
        return

    visit_ImportFrom = visit_Import

    def visit_Call(self, node):
        if isinstance(node.func, (ast.Name, ast.Attribute)):
            self.skip.add(id(node.func))            # SnowballOption(...) builds one; it routes nothing
        self.generic_visit(node)

    def _record(self, node):
        if id(node) not in self.skip:
            self.found.append(".".join(self.scope) or "<module>")

    def visit_Name(self, node):
        if node.id == TARGET:
            self._record(node)

    def visit_Attribute(self, node):
        if node.attr == TARGET:
            self._record(node)
        self.generic_visit(node)

    def visit_Constant(self, node):
        if node.value == TARGET:
            self._record(node)


def sweep() -> dict:
    """``{key: line count}`` of every site under ``quantark/`` (keys as described in the module docstring)."""
    keys = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        collector = _Collector()
        collector.visit(ast.parse(path.read_text(encoding="utf-8"), filename=rel))
        counts = Counter(collector.found)
        seen = Counter()
        for qualname in collector.found:
            seen[qualname] += 1
            suffix = f"#{seen[qualname]}" if counts[qualname] > 1 else ""
            keys.append(f"{rel}::{qualname}{suffix}")
    return keys


def test_every_snowball_option_site_is_on_the_allowlist():
    found = sweep()
    assert len(found) == len(set(found))
    unlisted = sorted(set(found) - set(ALLOWLIST))
    stale = sorted(set(ALLOWLIST) - set(found))
    assert not unlisted, f"new SnowballOption sites, say how N1 is handled there: {unlisted}"
    assert not stale, f"allowlist entries with no site any more: {stale}"


def test_every_allowlist_reason_names_how_n1_is_handled():
    vocabulary = ("N1 routed first", "N1 matched", "exact-type", "N1 has its own entry", "out of scope",
                  "class definition")
    for key, reason in ALLOWLIST.items():
        assert reason.strip() and any(word in reason for word in vocabulary), key
        assert "T13b" not in reason, f"{key}: a desk-layer placeholder reason is left"


def _subclasses(cls) -> set:
    out = set()
    for sub in cls.__subclasses__():
        out |= {sub} | _subclasses(sub)
    return out


def test_vol_model_snowball_engines_are_all_documented():
    """Every vol-model snowball / KO-reset engine (MC subclasses of SnowballMCEngine; PDE subclasses of
    SnowballPDESolver in a vol-model module pricing a Snowball or KO-reset) is in ``INHERITED_ROUTES``, and back."""
    import quantark.asset.equity.engine  # noqa: F401 - imports every exported engine module
    from quantark.asset.equity.engine.mc.snowball_mc_engine import SnowballMCEngine
    from quantark.asset.equity.engine.pde.snowball_pde_solver import SnowballPDESolver
    from quantark.asset.equity.product.option import KnockOutResetSnowballOption, SnowballOption

    def path(cls):
        return f"{cls.__module__}.{cls.__qualname__}"

    vol_mc = {path(c) for c in _subclasses(SnowballMCEngine)}
    vol_pde = {path(c) for c in _subclasses(SnowballPDESolver)
               if "_vol_pde_solvers" in c.__module__
               and c._supported_product_type in (SnowballOption, KnockOutResetSnowballOption)}
    assert vol_mc | vol_pde == set(INHERITED_ROUTES)
    for name in vol_mc:
        module, _, qualname = name.rpartition(".")
        cls = getattr(__import__(module, fromlist=[qualname]), qualname)
        assert cls.price is SnowballMCEngine.price, name     # the claim in _VOL_MC


def test_the_sweep_sees_tuples_multiline_calls_type_comparisons_and_tables():
    """The collector's own coverage, on a synthetic module."""
    source = '''
import x
from y import SnowballOption
__all__ = ["SnowballOption"]

TABLE = {SnowballOption: 1}
NAMES = {"SnowballOption"}

class Engine:
    product_type = SnowballOption

    def price(self, product: SnowballOption) -> SnowballOption:
        if isinstance(
            product,
            (x.PhoenixOption, x.SnowballOption),
        ):
            return SnowballOption(strike=1.0)
        if type(product) in (SnowballOption,):
            return None
        return issubclass(type(product), SnowballOption)
'''
    collector = _Collector()
    collector.visit(ast.parse(source))
    assert collector.found == ["<module>", "<module>", "Engine", "Engine.price", "Engine.price", "Engine.price"]
