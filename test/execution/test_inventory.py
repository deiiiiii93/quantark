"""Checked-in engine inventory and CI discovery gate (spec section 18)."""
import importlib

from quantark.execution.inventory import (
    DISCOVERY_SURFACES,
    ENGINE_INVENTORY,
    EXPLICIT_FACADES,
    SUPPORTING_EXPORTS,
    discover_exported_engine_names,
    inventory_by_name,
)
from quantark.execution.registry import build_default_registry

assert DISCOVERY_SURFACES and EXPLICIT_FACADES  # imported as part of the gate


def test_every_public_export_is_classified():
    """CI gate: a new public MC/PDE export must be inventoried or classified
    as supporting; otherwise this test fails (spec section 18)."""
    discovered = discover_exported_engine_names()
    inventoried = set(inventory_by_name())
    for surface, names in discovered.items():
        supporting = set(SUPPORTING_EXPORTS.get(surface, ()))
        for name in names:
            assert name in inventoried or name in supporting, (
                f"public export {surface}:{name} is neither inventoried "
                f"nor classified as supporting"
            )


def test_inventory_names_exist_and_import():
    for record in ENGINE_INVENTORY:
        module_path, _, class_name = record.import_path.rpartition(".")
        module = importlib.import_module(module_path)
        assert hasattr(module, class_name), record.import_path


def test_inventory_counts_match_spec_snapshot():
    by_family = {}
    for r in ENGINE_INVENTORY:
        by_family.setdefault((r.asset_family, r.engine_type, r.role), []).append(r)
    assert len(by_family[("equity", "mc", "engine")]) == 33
    # + KITerminationSnowballPDESolver (2026-12-10 N1), + LocalVolKITerminationSnowballPDESolver (2026-12-11),
    # + LocalVolAmericanPDESolver (2026-12-21), + LocalVolDoubleBarrierPDESolver (2026-12-21)
    assert len(by_family[("equity", "pde", "engine")]) == 31
    assert len(by_family[("equity", "pde", "abstract")]) == 1  # BasePDESolver
    assert len(by_family[("equity", "pde", "facade")]) == 1  # PDEEngine
    assert len(by_family[("fx", "mc", "engine")]) == 8
    assert len(by_family[("fx", "pde", "engine")]) == 3
    assert len(by_family[("credit", "mc", "engine")]) == 1
    assert len(by_family[("bond", "pde", "engine")]) == 2
    assert len(by_family[("bond", "pde", "facade")]) == 1


def test_temporary_legacy_rows_have_owner_and_milestone():
    for record in ENGINE_INVENTORY:
        if record.adoption_state == "temporary_legacy":
            assert record.owner and record.milestone, record.name
        if record.adoption_state == "not_applicable":
            assert record.reason, record.name


def test_every_concrete_engine_is_session_reachable():
    """Phase 0 exit gate: for every concrete inventoried engine class, the
    default registry resolves a serial adapter AND the class exposes a
    ``price`` callable whose arity matches the declared call shape.

    Full direct-versus-session numerical parity for every row is Phase 1's
    exit gate (spec section 21, Phase 1: "direct versus session parity
    across the matrix"); Phase 0 proves reachability plus the representative
    per-family parity matrix in test_session_parity.py.
    """
    import inspect

    registry = build_default_registry()
    registry.freeze()
    for record in ENGINE_INVENTORY:
        if record.role == "abstract":
            continue
        module_path, _, class_name = record.import_path.rpartition(".")
        cls = getattr(importlib.import_module(module_path), class_name)
        fake = cls.__new__(cls)  # resolution is type-based; no construction
        adapter = registry.resolve(fake)
        # Phase 2: DCN MC rows resolve to the batch adapter; Phase 3:
        # Snowball/Phoenix rows resolve to the adaptive adapter; Phase 4:
        # prepared PDE rows resolve to the equity/fx PDE session adapters;
        # everything else remains on the serial compatibility adapter.
        assert adapter.capabilities().adapter_id in (
            "legacy-price", "dcn-batch-mc", "autocallable-adaptive-mc",
            "equity-pde-prepared", "fx-pde-prepared",
        ), record.name
        assert adapter.call_shape == record.call_shape, record.name
        price = getattr(cls, "price", None)
        assert callable(price), f"{record.name} has no price method"
        params = [
            p for p in inspect.signature(price).parameters.values()
            if p.name != "self" and p.kind is not p.VAR_KEYWORD
        ]
        required = [p for p in params if p.default is p.empty]
        expected_args = 1 if record.call_shape == "env_bound" else 2
        assert len(required) <= expected_args <= len(params), (
            f"{record.name}: price arity {len(params)} does not fit "
            f"declared call shape {record.call_shape}"
        )


# ---------------------------------------------------------------------------
# Phase 2 exit gate: batch-capability audit
# ---------------------------------------------------------------------------

def test_every_row_has_audited_batch_state():
    from quantark.execution.inventory import BATCH_STATES

    for record in ENGINE_INVENTORY:
        assert record.batch_state in BATCH_STATES, record.name
        if record.engine_type == "mc" and record.batch_state != "batch_capable":
            assert record.batch_rationale.strip(), (
                f"{record.name}: non-capable MC rows need a specific rationale"
            )


def test_batch_capable_rows_resolve_to_batch_adapters():
    registry = build_default_registry()
    registry.freeze()
    capable = [
        r for r in ENGINE_INVENTORY if r.batch_state == "batch_capable"
    ]
    assert {r.name for r in capable} == {
        "DCNMCEngine", "LocalVolDCNMCEngine",
        # Phase 3: Heston DCN family
        "HestonDCNMCEngine", "QEDCNMCEngine",
        "CoupledCoarseHestonDCNMCEngine",
    }
    for record in capable:
        module_path, _, cls_name = record.import_path.rpartition(".")
        engine_cls = getattr(importlib.import_module(module_path), cls_name)
        adapter = registry.resolve_class(engine_cls)
        assert hasattr(adapter, "plan_batches"), record.name


def test_heston_dcn_family_resolves_to_batch_adapters():
    # Phase 3: the whole Heston DCN family gets exact-registered batch
    # adapters (CoupledCoarse via its pair-aware adapter).
    from quantark.asset.equity.engine.mc import (
        CoupledCoarseHestonDCNMCEngine,
        HestonDCNMCEngine,
        QEDCNMCEngine,
    )

    registry = build_default_registry()
    registry.freeze()
    for cls in (HestonDCNMCEngine, QEDCNMCEngine,
                CoupledCoarseHestonDCNMCEngine):
        adapter = registry.resolve_class(cls)
        assert hasattr(adapter, "plan_batches"), cls.__name__
        assert adapter.capabilities().adapter_id == "dcn-batch-mc"


# ---------------------------------------------------------------------------
# Phase 3 exit gates: adaptive states + validation profiles
# ---------------------------------------------------------------------------

def test_adaptive_states_are_valid():
    from quantark.execution.inventory import ADAPTIVE_STATES

    for rec in ENGINE_INVENTORY:
        assert rec.adaptive_state in ADAPTIVE_STATES, rec.name


def test_adaptive_capable_rows_declare_profile_and_no_rationale():
    for rec in ENGINE_INVENTORY:
        if rec.adaptive_state == "adaptive_capable":
            assert rec.validation_profile, rec.name
            assert rec.adaptive_rationale == "", rec.name


def test_adaptive_temporary_legacy_requires_rationale():
    for rec in ENGINE_INVENTORY:
        if rec.adaptive_state == "temporary_legacy":
            assert rec.adaptive_rationale, rec.name


def test_batch_capable_rows_declare_profile():
    for rec in ENGINE_INVENTORY:
        if rec.batch_state == "batch_capable":
            assert rec.validation_profile, rec.name


def test_autocallable_rows_are_adaptive_capable():
    names = {r.name for r in ENGINE_INVENTORY
             if r.adaptive_state == "adaptive_capable"}
    assert names == {
        "SnowballMCEngine", "LocalVolSnowballMCEngine",
        "HestonSnowballMCEngine", "QESnowballMCEngine",
        "HestonSLVSnowballMCEngine", "HestonSLVQESnowballMCEngine",
        "PhoenixMCEngine", "LocalVolPhoenixMCEngine",
        "HestonPhoenixMCEngine", "QEPhoenixMCEngine",
        "HestonSLVPhoenixMCEngine", "HestonSLVQEPhoenixMCEngine",
    }


def test_heston_dcn_rows_are_batch_capable():
    from quantark.execution.inventory import inventory_by_name

    records = inventory_by_name()
    for name in ("HestonDCNMCEngine", "QEDCNMCEngine",
                 "CoupledCoarseHestonDCNMCEngine"):
        rec = records[name]
        assert rec.batch_state == "batch_capable", name
        assert rec.batch_rationale == "", name
        assert rec.validation_profile, name
        assert rec.adoption_state == "supported", name


def test_run_rqmc_single_solve_rows_carry_adaptive_deferral():
    from quantark.execution.inventory import inventory_by_name

    records = inventory_by_name()
    for name in ("EuropeanMCEngine", "AsianOptionMCEngine",
                 "DigitalOptionMCEngine", "BarrierOptionMCEngine",
                 "AmericanOptionMCEngine", "SingleSharkfinOptionMCEngine",
                 "DoubleSharkfinOptionMCEngine", "RangeAccrualMCEngine"):
        rec = records[name]
        assert rec.adaptive_state == "temporary_legacy", name
        assert "run_rqmc" in rec.adaptive_rationale, name


# --- Phase 4 exit gates: prepared_state audit (spec section 21) -----------

_PHASE4_PREPARED_NAMES = {
    # equity 1D base family
    "EuropeanPDESolver", "AmericanPDESolver", "BarrierPDESolver",
    "DoubleBarrierPDESolver", "OneTouchPDESolver", "DoubleOneTouchPDESolver",
    "SnowballPDESolver", "KOResetSnowballPDESolver", "PhoenixPDESolver",
    # the DCN on the core (spec 3C §5.4)
    "DCNPDEEngine",
    # LV family
    "LocalVolPDESolver", "LocalVolAmericanPDESolver", "LocalVolBarrierPDESolver", "LocalVolDoubleBarrierPDESolver",
    "LocalVolSnowballPDESolver", "LocalVolPhoenixPDESolver",
    # Heston/SLV autocallables (rich outputs, no artifacts)
    "HestonSnowballPDESolver", "HestonSLVSnowballPDESolver",
    "HestonPhoenixPDESolver", "HestonSLVPhoenixPDESolver",
    # DCN LV (Phase 1 surface artifact) + FX LV
    "LocalVolDCNPDEEngine", "FxLocalVolPDESolver",
    "LocalVolDCNMCEngine",
}


def test_prepared_states_are_valid():
    from quantark.execution.inventory import PREPARED_STATES

    for rec in ENGINE_INVENTORY:
        assert rec.prepared_state in PREPARED_STATES, rec.name


def test_prepared_capable_set_is_exactly_the_phase4_registrations():
    names = {r.name for r in ENGINE_INVENTORY
             if r.prepared_state == "prepared_capable"}
    assert names == _PHASE4_PREPARED_NAMES


def test_prepared_capable_rows_declare_profile_and_nonlegacy_adapter():
    registry = build_default_registry()
    registry.freeze()
    for rec in ENGINE_INVENTORY:
        if rec.prepared_state != "prepared_capable":
            continue
        assert rec.validation_profile, rec.name
        assert rec.adoption_state == "supported", rec.name
        module_path, _, class_name = rec.import_path.rpartition(".")
        cls = getattr(importlib.import_module(module_path), class_name)
        adapter = registry.resolve_class(cls)
        # A prepared-capable row must resolve to an adapter that actually
        # prepares (the Phase 1 DCN adapters keep the legacy adapter_id but
        # implement prepare(); the Phase 4 adapters report their own ids).
        assert hasattr(adapter, "prepare"), rec.name


def test_every_pde_row_has_prepared_state_and_rationale():
    for rec in ENGINE_INVENTORY:
        if rec.engine_type != "pde":
            continue
        assert rec.prepared_state != "", rec.name
        assert rec.prepared_rationale, rec.name


def test_non_capable_prepared_rows_carry_specific_rationale():
    for rec in ENGINE_INVENTORY:
        if rec.prepared_state == "temporary_legacy":
            assert rec.prepared_rationale, rec.name
            assert rec.prepared_rationale != "", rec.name
