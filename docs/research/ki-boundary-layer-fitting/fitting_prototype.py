"""Exponential fitting (Il'in / Allen-Southwell / Scharfetter-Gummel) on the 1D PDE march, runtime-patched.

Nothing in the repository is edited: two class attributes are replaced in this process only.

  * ``FamilyAdapter.coefficients``  -> the step stencils (l, c, u), with chosen rows replaced by fitted rows
  * ``KnockInInterface.row``         -> the continuous knock-in interface row (Shortley-Weller), fitted

Variants (see README.md):
  main    unpatched (the repository as it is)
  A_row   only the interface row is fitted (its barrier-side spacing a, its far-side spacing h)
  A_band  the interface row plus the BAND live-side neighbour rows of the shared stencil
  B_pe    every stencil row whose cell Peclet number |mu| max(h-, h+) / (2D) exceeds PE_THRESHOLD, and the
          interface row when |mu| max(a, h) / (2D) exceeds it
  C_all   every stencil row and the interface row

The fitted row is the three-point row that is EXACT on the null space {1, exp(-mu x / D)} of D V'' + mu V' and on
the linear function x (so it keeps the drift exactly):  l (v[i-1] - v[i]) + u (v[i+1] - v[i]), c = -(l + u) - r.
On a uniform mesh it is the classical fitting factor rho = (mu h / 2) coth(mu h / (2 D)) replacing D.

Run from the repository root:
  PYTHONPATH=.:test python docs/research/ki-boundary-layer-fitting/fitting_prototype.py
Writes results_fitting.json and results_tables.md next to this script.
"""
import os

os.environ.pop("QUANTARK_PDE_MARCH_BACKEND", None)        # the default (Python) march: the patch lives there

import json
import math
import platform
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np

from test_asset.equity.product_other.test_quad_v2_engine import environment, snowball
from quantark.asset.equity.engine.pde import SnowballPDESolver
from quantark.asset.equity.engine.pde.grid.config import GridConfig
from quantark.asset.equity.engine.pde.core import knock_in_interface as kii_mod
from quantark.asset.equity.engine.pde.core.adapters import base as adapter_base
from quantark.asset.equity.engine.pde.core.coefficients import CoefficientsInForce
from quantark.asset.equity.engine.quad import SnowballQuadEngineV2
from quantark.asset.equity.param import PDEParams, QuadV2Params

HERE = Path(__file__).resolve().parent
REPO = str(HERE.parents[2])

MODE = {"variant": "main"}
BAND = 4                 # A_band: live-side neighbour rows fitted
PE_THRESHOLD = 1.0       # B_pe: |mu| h / (2D) above which a row is fitted (central loses the M-matrix property at 1)
STATS = {}
SRC = {}                 # id(fitted c array) -> (fitted c, central l, central c, central u): the interface row's truth


# --------------------------------------------------------------------------------------------------------------
# the fitted three-point row
# --------------------------------------------------------------------------------------------------------------

def _phi(z):
    """(e^z - 1 - z) / z^2, stable at small |z| (series) and finite for the |z| <= 1 branch it serves."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 0.1
    zs = z[small]
    acc = np.zeros_like(zs)
    fact = 2.0
    power = np.ones_like(zs)
    for n in range(0, 14):                      # sum_{n>=0} z^n / (n + 2)!
        acc += power / fact
        power = power * zs
        fact *= (n + 3)
    out[small] = acc
    zb = z[~small]
    out[~small] = (np.expm1(zb) - zb) / (zb * zb)
    return out


def _psi(z):
    """(e^z - 1) / z, 1 at z = 0."""
    z = np.asarray(z, dtype=float)
    out = np.ones_like(z)
    nz = z != 0.0
    out[nz] = np.expm1(z[nz]) / z[nz]
    return out


def fitted(mu, D, hm, hp):
    """(l, u) of the exponentially fitted row for D V'' + mu V' at a node with spacings hm (left), hp (right).

    Conditions: l + c + u = -r (constants), u hp - l hm = mu (linear), and l (e^{k hm} - 1) + u (e^{-k hp} - 1) = 0
    (k = mu / D: exp(-k x) is annihilated). Closed form l = mu B / (A hp - B hm), u = mu A / (A hp - B hm) with
    A = e^{k hm} - 1, B = 1 - e^{-k hp}; evaluated without cancellation (|k h| <= 1) or overflow (|k h| > 1)."""
    mu, D, hm, hp = (np.array(a, dtype=float) for a in np.broadcast_arrays(*(np.atleast_1d(v) for v in (mu, D, hm, hp))))
    k = mu / D
    zm, zp = k * hm, -k * hp
    l = np.empty_like(mu)
    u = np.empty_like(mu)
    small = np.maximum(np.abs(zm), np.abs(zp)) <= 1.0
    if np.any(small):
        s = small
        den = hm[s] * _phi(zm[s]) + hp[s] * _phi(zp[s])
        l[s] = D[s] * _psi(zp[s]) / (hm[s] * den)
        u[s] = D[s] * _psi(zm[s]) / (hp[s] * den)
    pos = ~small & (mu > 0.0)
    if np.any(pos):
        kk, a, b = k[pos], hm[pos], hp[pos]
        R = (-np.expm1(-kk * b)) * np.exp(-kk * a) / (-np.expm1(-kk * a))    # l / u
        den = b - R * a
        u[pos] = mu[pos] / den
        l[pos] = mu[pos] * R / den
    neg = ~small & (mu < 0.0)
    if np.any(neg):
        kk, a, b = -k[neg], hm[neg], hp[neg]
        R = (-np.expm1(-kk * a)) * np.exp(-kk * b) / (-np.expm1(-kk * b))    # u / l
        den = R * b - a
        l[neg] = mu[neg] / den
        u[neg] = mu[neg] * R / den
    return l, u


def self_test():
    """The fitted row against its defining properties; raises on failure."""
    rng = np.random.default_rng(7)
    # uniform mesh: the classical fitting factor rho = (mu h / 2) coth(mu h / 2D)
    for pe in (1e-9, 1e-4, 0.05, 0.4999, 0.5001, 0.99, 1.0, 1.01, 2.1, 7.0, 40.0, 300.0):
        for sign in (1.0, -1.0):
            D, h = 2e-4, 3e-3
            mu = sign * pe * 2.0 * D / h
            l, u = (float(v[0]) for v in fitted(mu, D, h, h))
            rho = 0.5 * mu * h / math.tanh(mu * h / (2.0 * D))
            l_ref, u_ref = rho / h ** 2 - mu / (2 * h), rho / h ** 2 + mu / (2 * h)
            for got, ref in ((l, l_ref), (u, u_ref)):
                scale = max(abs(l_ref), abs(u_ref))
                assert abs(got - ref) <= 1e-11 * scale, (pe, sign, got, ref)
    # non-uniform mesh: exactness on x and on exp(-k x), positivity, central limit
    for _ in range(2000):
        hm, hp = 10 ** rng.uniform(-6, -1), 10 ** rng.uniform(-6, -1)
        D = 10 ** rng.uniform(-6, -1)
        mu = rng.choice([-1.0, 1.0]) * 10 ** rng.uniform(-6, 0)
        l, u = (float(v[0]) for v in fitted(mu, D, hm, hp))
        assert l >= 0.0 and u >= 0.0, (hm, hp, D, mu, l, u)
        scale = abs(l) * hm + abs(u) * hp
        assert abs(u * hp - l * hm - mu) <= 1e-10 * max(scale, abs(mu)), ("linear", hm, hp, D, mu, l, u)
        k = mu / D
        if abs(k) * max(hm, hp) < 30.0:
            ex = l * np.expm1(k * hm) + u * np.expm1(-k * hp)
            sc = abs(l * np.expm1(k * hm)) + abs(u * np.expm1(-k * hp))
            assert abs(ex) <= 1e-9 * max(sc, 1e-300), ("exponential", hm, hp, D, mu, l, u, ex, sc)
    for hm, hp in ((1e-3, 3e-3), (3e-3, 1e-3), (2e-3, 2e-3)):
        D, mu = 0.02, 1e-9
        l, u = (float(v[0]) for v in fitted(mu, D, hm, hp))
        lc =2 * D / (hm * (hm + hp)) - mu * hp / (hm * (hm + hp))
        uc = 2 * D / (hp * (hm + hp)) + mu * hm / (hp * (hm + hp))
        assert abs(l - lc) <= 1e-9 * lc and abs(u - uc) <= 1e-9 * uc, (l, lc, u, uc)
    return True


# --------------------------------------------------------------------------------------------------------------
# geometry and back-out (as KnockInInterface does them)
# --------------------------------------------------------------------------------------------------------------

def ki_geometry(x, s, barrier, reverse):
    """(mode, g, a): KnockInInterface.__init__'s geometry, re-derived (no instance is built)."""
    x, s = np.asarray(x, float), np.asarray(s, float)
    n = len(x)
    b = float(np.log(barrier))
    breached = (s >= barrier) if reverse else (s <= barrier)
    if reverse:
        g = n - 1 - int(np.count_nonzero(breached))
        while 0 < g and not b - x[g] > 0.0:
            g -= 1
        mode = "inert" if g >= n - 1 else ("breached" if g <= 0 else "interface")
    else:
        g = int(np.count_nonzero(breached))
        while g < n - 1 and not x[g] - b > 0.0:
            g += 1
        mode = "inert" if g <= 0 else ("breached" if g >= n - 1 else "interface")
    a = (b - x[g]) if reverse else (x[g] - b)
    return mode, g, a


def backout(l, c, u, dx):
    """Interior (mu, D, r) of a central three-point stencil: exact algebra (KnockInInterface's own formulas)."""
    hm, hp = dx[:-1], dx[1:]
    li, ci, ui = l[1:-1], c[1:-1], u[1:-1]
    r = -(li + ci + ui)
    mu = ui * hp - li * hm
    D = 0.5 * (li * hm * (hm + hp) + mu * hp)
    return mu, D, r, hm, hp


def row_mask(lcu, dx, geo, reverse):
    l, c, u = lcu
    n = len(l)
    mask = np.zeros(n, dtype=bool)
    v = MODE["variant"]
    if v == "C_all":
        mask[1:-1] = True
    elif v == "B_pe":
        mu, D, r, hm, hp = backout(l, c, u, dx)
        pe = np.abs(mu) * np.maximum(hm, hp) / (2.0 * D)
        mask[1:-1] = pe > PE_THRESHOLD
    elif v == "A_band" and geo is not None and geo[0] == "interface":
        g = geo[1]
        rows = range(g - BAND, g) if reverse else range(g + 1, g + BAND + 1)
        for i in rows:
            if 1 <= i <= n - 2:
                mask[i] = True
    return mask


def fit_lcu(lcu, dx, mask):
    l, c, u = lcu
    if not mask.any():
        return lcu                                   # the very arrays: bitwise unchanged
    mu, D, r, hm, hp = backout(l, c, u, dx)
    lf, uf = fitted(mu, D, hm, hp)
    cf = -(lf + uf) - r
    l2, c2, u2 = np.array(l, dtype=float), np.array(c, dtype=float), np.array(u, dtype=float)
    mi = mask[1:-1]
    l2[1:-1][mi] = lf[mi]
    c2[1:-1][mi] = cf[mi]
    u2[1:-1][mi] = uf[mi]
    l2[0], c2[0], u2[0] = l2[1], c2[1], u2[1]
    l2[-1], c2[-1], u2[-1] = l2[-2], c2[-2], u2[-2]
    SRC[id(c2)] = (c2, l, c, u)
    STATS["fitted_rows"] = max(STATS.get("fitted_rows", 0), int(mi.sum()))
    return (l2, c2, u2)


# --------------------------------------------------------------------------------------------------------------
# the two patches
# --------------------------------------------------------------------------------------------------------------

ORIG_COEFFICIENTS = adapter_base.FamilyAdapter.coefficients
ORIG_ROW = kii_mod.KnockInInterface.row
ORIG_INIT = kii_mod.KnockInInterface.__init__


def coefficients_patch(self, product, env, layout, tau, samples, session):
    cif = ORIG_COEFFICIENTS(self, product, env, layout, tau, samples, session)
    dx = np.asarray(layout.spatial.dx, dtype=float)
    # mesh statistics of the flat stencil (every variant; read-only)
    mu, D, r, hm, hp = backout(*cif.flat, dx)
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.abs(mu) * np.maximum(hm, hp) / (2.0 * D)
    STATS["pe_max"], STATS["pe_median"] = float(np.nanmax(pe)), float(np.nanmedian(pe))
    STATS["rows_pe_gt_1"] = int(np.count_nonzero(pe > 1.0))
    STATS["dx_min"], STATS["dx_max"] = float(dx.min()), float(dx.max())
    STATS["n_points"] = int(len(dx) + 1)
    if MODE["variant"] in ("main", "A_row"):
        return cif
    bc = getattr(product, "barrier_config", None)
    reverse = bool(getattr(product, "is_reverse", False))
    geo = None
    if bc is not None and getattr(product, "has_ki_barrier", False):
        geo = ki_geometry(layout.spatial.x, layout.spatial.s, float(bc.ki_barrier), reverse)
    flat = fit_lcu(cif.flat, dx, row_mask(cif.flat, dx, geo, reverse))
    sets = cif.sets
    if sets is not None:
        new = []
        for k, lcu in enumerate(sets.lcu_sets):
            if k in sets.zero_diffusion_sets:
                new.append(lcu)
            else:
                new.append(fit_lcu(lcu, dx, row_mask(lcu, dx, geo, reverse)))
        sets = sets._replace(lcu_sets=new)
    return CoefficientsInForce(flat=flat, sets=sets, num_x=cif.num_x)


def row_patch(self, s):
    v = MODE["variant"]
    if v == "main" or s.zero_diffusion:
        return ORIG_ROW(self, s)
    src = SRC.get(id(s.c))
    central = s
    if src is not None and src[0] is s.c:
        central = types.SimpleNamespace(l=src[1], c=src[2], u=src[3], zero_diffusion=False)
    g = self.g
    h_m, h_p = self.h
    l, c, u = float(central.l[g]), float(central.c[g]), float(central.u[g])
    r = -(l + c + u)
    mu = u * h_p - l * h_m
    D = 0.5 * (l * h_m * (h_m + h_p) + mu * h_p)
    hm, hp = (h_m, self.a) if self.reverse else (self.a, h_p)
    pe = abs(mu) * max(hm, hp) / (2.0 * D)
    STATS["pe_interface"] = pe
    if v == "B_pe" and not pe > PE_THRESHOLD:
        return ORIG_ROW(self, central)               # the central Shortley-Weller row, from the true stencil
    lf, uf = fitted(mu, D, hm, hp)
    lf, uf = float(lf[0]), float(uf[0])
    STATS["interface_fitted"] = True
    return lf, -(lf + uf) - r, uf


def init_spy(self, *args, **kwargs):
    ORIG_INIT(self, *args, **kwargs)
    STATS["interface"] = self


adapter_base.FamilyAdapter.coefficients = coefficients_patch
kii_mod.KnockInInterface.row = row_patch
kii_mod.KnockInInterface.__init__ = init_spy


# --------------------------------------------------------------------------------------------------------------
# the experiment
# --------------------------------------------------------------------------------------------------------------

MONTHLY = tuple(np.arange(1, 13) / 12.0)
PRODUCTS = {"2Y-annual": (1.0, 2.0), "1Y-monthly": MONTHLY}
SIDES = {"down": dict(ki=60.0, ko=103.0), "reverse": dict(ki=140.0, ko=97.0, reverse=True)}
R = 0.02
CELLS = [  # (product, side, sigma, q, kind)
    ("2Y-annual", "down", 0.02, 0.30, "hard"),
    ("2Y-annual", "down", 0.01, 0.30, "hard"),
    ("1Y-monthly", "reverse", 0.03, -0.26, "hard"),
    ("1Y-monthly", "reverse", 0.02, -0.26, "hard"),
    ("2Y-annual", "down", 0.05, 0.30, "hard"),
    ("2Y-annual", "down", 0.20, 0.00, "control"),
    ("2Y-annual", "down", 0.20, 0.10, "control"),
    ("1Y-monthly", "down", 0.30, 0.00, "control"),
]
ACCS = {
    "fast": dict(accuracy="fast"),
    "standard": dict(accuracy="standard"),
    "high": dict(accuracy="high"),
    "pts1600": dict(accuracy="standard", grid=GridConfig(points=1600)),   # convergence-order view, 4 steps/day
}
VARIANTS = ("main", "A_row", "A_band", "B_pe", "C_all")


def run(product, env, acc, variant):
    MODE["variant"] = variant
    STATS.clear()
    SRC.clear()
    solver = SnowballPDESolver(params=PDEParams(**ACCS[acc]))
    t0 = time.perf_counter()
    try:
        pv = float(solver.price(product, env))
        err = None
    except Exception as x:  # noqa: BLE001 -- recorded, never hidden
        pv, err = None, f"{type(x).__name__}: {str(x)[:160]}"
    sec = time.perf_counter() - t0
    face = STATS.pop("interface", None)
    out = dict(pv=pv, error=err, sec=sec, **STATS)
    if face is not None:
        out["interface_mode"] = face.mode
        if face.mode == "interface":
            out.update(g=int(face.g), a=float(face.a), h=[float(v) for v in face.h])
    MODE["variant"] = "main"
    return out


def main():
    assert self_test()
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    meta = dict(commit=head.stdout.strip(), date="2026-12-09", python=sys.version.split()[0],
                machine=platform.machine(), script=Path(__file__).name, r=R, band=BAND, pe_threshold=PE_THRESHOLD,
                accs={k: {kk: (vv.evidence() if hasattr(vv, "evidence") else vv) for kk, vv in v.items()}
                      for k, v in ACCS.items()},
                march_backend=os.environ.get("QUANTARK_PDE_MARCH_BACKEND"))
    print(meta, flush=True)
    rows = []
    for prod, side, vol, q, kind in CELLS:
        p = snowball(times=PRODUCTS[prod], continuous=True, **SIDES[side])
        e = environment(vol=vol, q=q, r=R)
        t0 = time.perf_counter()
        ref = float(SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=3.0)).price(p, e))
        ref2 = float(SnowballQuadEngineV2(QuadV2Params(order=10, cells_per_sd=6.0)).price(p, e))
        mu = R - q - 0.5 * vol * vol
        cell = dict(product=prod, side=side, vol=vol, q=q, kind=kind, ref=ref, ref2=ref2, mu=mu,
                    D=0.5 * vol * vol, layer_width=0.5 * vol * vol / abs(mu) if mu else None,
                    ref_sec=time.perf_counter() - t0, runs={})
        for acc in ACCS:
            cell["runs"][acc] = {}
            for variant in VARIANTS:
                res = run(p, e, acc, variant)
                res["err"] = None if res["pv"] is None else res["pv"] - ref
                cell["runs"][acc][variant] = res
            # bitwise guard: main again after the patched runs must reproduce the first main run
            again = run(p, e, acc, "main")
            first = cell["runs"][acc]["main"]["pv"]
            cell["runs"][acc]["main_repeat_bitwise"] = (again["pv"] == first)
            line = "  ".join(
                f"{v} {'ERR' if cell['runs'][acc][v]['pv'] is None else format(cell['runs'][acc][v]['err'], '+.3e')}"
                for v in VARIANTS)
            print(f"{prod:10s} {side:7s} vol {vol:.2f} q {q:+.2f} {acc:8s} {line}  "
                  f"refgap {ref2 - ref:+.1e}  rerun-bitwise {cell['runs'][acc]['main_repeat_bitwise']}", flush=True)
        rows.append(cell)
    (HERE / "results_fitting.json").write_text(json.dumps(dict(meta=meta, cells=rows), indent=1, default=str))
    write_tables(meta, rows)


def fmt(x):
    return "ERR" if x is None else f"{x:+.3g}"


def write_tables(meta, rows):
    out = [f"# Measured tables (generated by {meta['script']}, commit {meta['commit']}, {meta['date']})", "",
           "Error = PDE price - QUAD V2 reference (order 10, 3 cells/sd), per 100 notional. "
           "`pts1600` = standard profile with GridConfig(points=1600).", ""]
    for cell in rows:
        out.append(f"## {cell['product']} {cell['side']} sigma {cell['vol']:.2f} q {cell['q']:+.2f} ({cell['kind']})")
        out.append("")
        width = cell["layer_width"]
        out.append(f"reference {cell['ref']:.10f}, QUAD self-gap {cell['ref2'] - cell['ref']:+.1e}; "
                   f"mu = {cell['mu']:+.4f}, D = {cell['D']:.2e}, D/|mu| = "
                   + (f"{width:.2e}" if width else "inf"))
        out.append("")
        out.append("| profile | N | Pe max / median | rows Pe>1 | interface a / h_far | main | A_row | A_band | B_pe "
                   "| C_all | rows fitted (B_pe) | main rerun bitwise |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for acc, runs in cell["runs"].items():
            m = runs["main"]
            geo = "-"
            if m.get("a") is not None:
                h_far = m["h"][0] if cell["side"] == "reverse" else m["h"][1]
                geo = f"{m['a']:.2e} / {h_far:.2e}"
            out.append(
                f"| {acc} | {m.get('n_points', '-')} | "
                f"{m.get('pe_max', float('nan')):.2f} / {m.get('pe_median', float('nan')):.2f} | "
                f"{m.get('rows_pe_gt_1', '-')} | {geo} | " + " | ".join(fmt(runs[v]["err"]) for v in VARIANTS) +
                f" | {runs['B_pe'].get('fitted_rows', 0)} | {runs['main_repeat_bitwise']} |")
        out.append("")
        errs = [f"{acc}/{v}: {runs[v]['error']}" for acc, runs in cell["runs"].items() for v in VARIANTS
                if runs[v]["error"]]
        if errs:
            out.append("exceptions: " + "; ".join(errs))
            out.append("")
        # bitwise on controls
        if cell["kind"] == "control":
            same = {acc: {v: (runs[v]["pv"] == runs["main"]["pv"]) for v in VARIANTS[1:]}
                    for acc, runs in cell["runs"].items()}
            out.append(f"bitwise equal to main: {same}")
            out.append("")
    (HERE / "results_tables.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
