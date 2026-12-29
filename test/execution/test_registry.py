"""Adapter registry resolution and the serial compatibility adapter."""
import pytest

from quantark.execution.contracts import (
    OutputKind,
    PricingOperation,
    PricingRequest,
)
from quantark.execution.errors import CapabilityError
from quantark.execution.legacy_adapter import ADAPTER_ID, LegacyPriceAdapter
from quantark.execution.registry import AdapterRegistry, build_default_registry
from quantark.util.exceptions import ValidationError


class _FakeProductEnvEngine:
    """Stands in for an equity-style engine: price(product, env)."""

    def price(self, product, env):
        return 42.0


class _FakeEnvBoundEngine:
    """Stands in for a convertible-bond-style engine: price(product)."""

    def price(self, product):
        return 7.0


def _register_fakes(registry):
    registry.register(
        f"{_FakeProductEnvEngine.__module__}.{_FakeProductEnvEngine.__qualname__}",
        lambda: LegacyPriceAdapter(call_shape="product_env"),
    )
    registry.register(
        f"{_FakeEnvBoundEngine.__module__}.{_FakeEnvBoundEngine.__qualname__}",
        lambda: LegacyPriceAdapter(call_shape="env_bound"),
    )


def test_resolution_matches_exact_class_then_mro():
    registry = AdapterRegistry()
    _register_fakes(registry)
    registry.freeze()

    adapter = registry.resolve(_FakeProductEnvEngine())
    assert adapter.capabilities().adapter_id == ADAPTER_ID

    class Sub(_FakeProductEnvEngine):
        pass

    assert registry.resolve(Sub()) is not None  # nearest registered base


def test_unregistered_engine_raises_capability_error():
    registry = AdapterRegistry()
    registry.freeze()
    with pytest.raises(CapabilityError):
        registry.resolve(object())


def test_duplicate_registration_and_frozen_registration_fail():
    registry = AdapterRegistry()
    registry.register("a.B", lambda: None)
    with pytest.raises(ValidationError):
        registry.register("a.B", lambda: None)
    registry.freeze()
    with pytest.raises(ValidationError):
        registry.register("c.D", lambda: None)


def test_default_registry_covers_engine_family_roots():
    registry = build_default_registry()
    expected = {
        "quantark.asset.equity.engine.base_engine.BaseEngine",
        "quantark.asset.equity.engine.quad.v2.engine.AutocallableQuadEngineV2",
        "quantark.asset.equity.engine.quad.v2.engine.SnowballQuadEngineV2",
        "quantark.asset.equity.engine.quad.v2.engine.PhoenixQuadEngineV2",
        "quantark.asset.equity.engine.quad.v2.engine.KOResetSnowballQuadEngineV2",
        "quantark.asset.equity.engine.quad.v2.engine.KITerminationSnowballQuadEngineV2",
        "quantark.asset.equity.engine.quad.v2.dcn.DCNQuadEngineV2",
        "quantark.asset.equity.engine.mc.sabr_mc_engine.SABRMCEngine",
        "quantark.asset.fx.engine.base_fx_engine.BaseFxEngine",
        "quantark.asset.credit.engine.base_credit_engine.BaseCreditEngine",
        "quantark.asset.bond.engine.pde.convertible."
        "jump_diffusion_engine.ConvertibleBondJumpDiffusionEngine",
        "quantark.asset.bond.engine.pde.convertible.tf_engine.ConvertibleBondTFEngine",
        "quantark.asset.bond.engine.convertible."
        "convertible_bond_engine.ConvertibleBondEngine",
        "quantark.asset.equity.engine.mc.dcn_vol_mc_engines.LocalVolDCNMCEngine",
        "quantark.asset.equity.engine.pde.dcn_vol_pde_solvers.LocalVolDCNPDEEngine",
        # Phase 2: batch capability; Phase 3: Heston-family batch adapters
        "quantark.asset.equity.engine.mc.dcn_mc_engine.DCNMCEngine",
        "quantark.asset.equity.engine.mc.dcn_vol_mc_engines.HestonDCNMCEngine",
        "quantark.asset.equity.engine.mc.dcn_vol_mc_engines.QEDCNMCEngine",
        "quantark.asset.equity.engine.mc.dcn_vol_mc_engines."
        "CoupledCoarseHestonDCNMCEngine",
        # Phase 3: adaptive RQMC compatibility (exact: 12 verified classes)
        "quantark.asset.equity.engine.mc.snowball_mc_engine.SnowballMCEngine",
        "quantark.asset.equity.engine.mc.snowball_vol_mc_engines."
        "LocalVolSnowballMCEngine",
        "quantark.asset.equity.engine.mc.snowball_vol_mc_engines."
        "HestonSnowballMCEngine",
        "quantark.asset.equity.engine.mc.snowball_vol_mc_engines."
        "QESnowballMCEngine",
        "quantark.asset.equity.engine.mc.snowball_vol_mc_engines."
        "HestonSLVSnowballMCEngine",
        "quantark.asset.equity.engine.mc.snowball_vol_mc_engines."
        "HestonSLVQESnowballMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_mc_engine.PhoenixMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_vol_mc_engines."
        "LocalVolPhoenixMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_vol_mc_engines."
        "HestonPhoenixMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_vol_mc_engines."
        "QEPhoenixMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_vol_mc_engines."
        "HestonSLVPhoenixMCEngine",
        "quantark.asset.equity.engine.mc.phoenix_vol_mc_engines."
        "HestonSLVQEPhoenixMCEngine",
        # Phase 4: prepared PDE session adapters (exact: 18 verified classes)
        "quantark.asset.equity.engine.pde.european_pde_solver.EuropeanPDESolver",
        "quantark.asset.equity.engine.pde.american_pde_solver.AmericanPDESolver",
        "quantark.asset.equity.engine.pde.barrier_pde_solver.BarrierPDESolver",
        "quantark.asset.equity.engine.pde.double_barrier_pde_solver."
        "DoubleBarrierPDESolver",
        "quantark.asset.equity.engine.pde.one_touch_pde_solver.OneTouchPDESolver",
        "quantark.asset.equity.engine.pde.double_one_touch_pde_solver."
        "DoubleOneTouchPDESolver",
        "quantark.asset.equity.engine.pde.dcn_pde_solver.DCNPDEEngine",       # spec 3C §5.4
        "quantark.asset.equity.engine.pde.snowball_pde_solver.SnowballPDESolver",
        "quantark.asset.equity.engine.pde.ko_reset_snowball_pde_solver."
        "KOResetSnowballPDESolver",
        "quantark.asset.equity.engine.pde.phoenix_pde_solver.PhoenixPDESolver",
        "quantark.asset.equity.engine.pde.local_vol_pde_solver.LocalVolPDESolver",
        "quantark.asset.equity.engine.pde.local_vol_american_pde_solver."
        "LocalVolAmericanPDESolver",
        "quantark.asset.equity.engine.pde.barrier_vol_pde_solvers."
        "LocalVolBarrierPDESolver",
        "quantark.asset.equity.engine.pde.barrier_vol_pde_solvers."
        "LocalVolDoubleBarrierPDESolver",
        "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers."
        "LocalVolSnowballPDESolver",
        "quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers."
        "LocalVolPhoenixPDESolver",
        "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers."
        "HestonSnowballPDESolver",
        "quantark.asset.equity.engine.pde.snowball_vol_pde_solvers."
        "HestonSLVSnowballPDESolver",
        "quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers."
        "HestonPhoenixPDESolver",
        "quantark.asset.equity.engine.pde.phoenix_vol_pde_solvers."
        "HestonSLVPhoenixPDESolver",
        "quantark.asset.fx.engine.pde.local_vol_pde_solver.FxLocalVolPDESolver",
    }
    assert set(registry.registered_paths()) == expected


def test_legacy_adapter_price_dispatch_both_shapes():
    ctx = None  # execute_native does not need the context in Phase 0
    adapter_pe = LegacyPriceAdapter(call_shape="product_env")
    req = PricingRequest(product="P", pricing_env="E")
    norm = adapter_pe.normalize(_FakeProductEnvEngine(), req)
    assert norm.snapshot_complete is False and norm.fingerprint is None
    value, economics = adapter_pe.execute_native(
        _FakeProductEnvEngine(), req, norm, ctx
    )
    assert value == 42.0
    assert dict(economics)["pv"] == 42.0

    adapter_eb = LegacyPriceAdapter(call_shape="env_bound")
    req_eb = PricingRequest(product="bond")
    norm_eb = adapter_eb.normalize(_FakeEnvBoundEngine(), req_eb)
    value_eb, economics_eb = adapter_eb.execute_native(
        _FakeEnvBoundEngine(), req_eb, norm_eb, ctx
    )
    assert value_eb == 7.0


def test_legacy_adapter_rejects_unsupported_operation_and_output():
    adapter = LegacyPriceAdapter(call_shape="product_env")
    engine = _FakeProductEnvEngine()

    req_detailed = PricingRequest(
        product="P", pricing_env="E", operation=PricingOperation.PRICE_DETAILED
    )
    norm = adapter.normalize(engine, req_detailed)
    with pytest.raises(CapabilityError):
        adapter.execute_native(engine, req_detailed, norm, None)

    req_grid = PricingRequest(
        product="P", pricing_env="E",
        outputs=frozenset({OutputKind.PV, OutputKind.GRID}),
    )
    with pytest.raises(CapabilityError):
        adapter.validate(engine, req_grid)
