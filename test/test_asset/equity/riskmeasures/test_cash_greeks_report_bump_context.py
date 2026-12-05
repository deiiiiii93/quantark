"""``build_cash_greeks_report`` reprices on the engine's bump context, as the Greeks facade does (0.19.1, #17).

``DCNPDEEngine`` freezes its base-market grid layout in ``create_bump_context``; every finite-difference leg of the
report (base, spot, vol, rate, dividend and the date-rolled theta, which the facade's ``numerical_theta`` also prices on
the bump engine) runs on that one context, so a bumped leg never re-grids. An engine without a bump context (DCN MC)
reports exactly what it did.
"""
from __future__ import annotations

from quantark.asset.equity.engine.mc.dcn_mc_engine import DCNMCEngine
from quantark.asset.equity.engine.pde.dcn_pde_solver import DCNPDEEngine
from quantark.asset.equity.param import PDEParams
from quantark.asset.equity.riskmeasures import greek_conventions_report as gcr
from quantark.asset.equity.riskmeasures.greeks.bump_envs import resolve_bump_engine

from dcn_fixtures import DCN_A, FLAT, SSE, flat_env, make_dcn


def test_every_leg_prices_on_the_bump_context(monkeypatch):
    p, env = make_dcn(DCN_A), flat_env(**FLAT)
    engine = DCNPDEEngine(PDEParams(accuracy="fast"))
    contexts = []
    original = DCNPDEEngine.create_bump_context

    def spy_context(self, product, pricing_env):
        context = original(self, product, pricing_env)
        contexts.append(context)
        return context

    monkeypatch.setattr(DCNPDEEngine, "create_bump_context", spy_context)
    priced_on = []
    original_price = DCNPDEEngine.price

    def spy_price(self, product, pricing_env):
        priced_on.append(self)
        return original_price(self, product, pricing_env)

    monkeypatch.setattr(DCNPDEEngine, "price", spy_price)
    gcr.build_cash_greeks_report(p, env, engine, calendar=SSE)
    assert len(contexts) == 1 and contexts[0] is not engine
    assert priced_on and all(e is contexts[0] for e in priced_on)


def test_delta_is_the_bump_engines_central_difference():
    p, env = make_dcn(DCN_A), flat_env(**FLAT)
    engine = DCNPDEEngine(PDEParams(accuracy="fast"))
    report = gcr.build_cash_greeks_report(p, env, engine, calendar=SSE, spot_rel_bump=0.01)
    bump = resolve_bump_engine(p, env, engine)
    s = float(env.spot)
    up = gcr._reprice_spot(p, env, bump, +0.01)
    dn = gcr._reprice_spot(p, env, bump, -0.01)
    assert report.delta_cash == (up - dn) / (2.0 * s * 0.01) * s
    assert report.pv == bump.price(p, env)


def test_engine_without_a_bump_context_is_unchanged():
    p, env = make_dcn(DCN_A), flat_env(**FLAT)
    engine = DCNMCEngine(num_paths=2 ** 12, seed=42)
    assert resolve_bump_engine(p, env, engine) is engine
    report = gcr.build_cash_greeks_report(p, env, engine, calendar=SSE)
    up = gcr._reprice_spot(p, env, engine, +0.01)
    dn = gcr._reprice_spot(p, env, engine, -0.01)
    s = float(env.spot)
    assert report.delta_cash == (up - dn) / (2.0 * s * 0.01) * s
