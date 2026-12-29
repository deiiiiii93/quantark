"""Sample the SVI fit of a committed-format CFFEX surface artifact onto a wide strike grid, as an artifact.

    python make_svi_surface.py <iv_surface_YYYYMMDD.json> <iv_surface_YYYYMMDD_svi.json>

The source artifact holds official CFFEX end-of-day settlements. Its nodes are fitted per expiry with raw SVI
(crossing expiries tied, as ``SVIVolSurface.fit_from_quotes`` does) and the surface is sampled where the Dupire builder
samples an SVI surface: the vol keeps rising in the wings instead of stopping at the last listed strike.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from quantark.param.vol.surface_history import IvSurfaceArtifact
from quantark.param.vol.svi.svi_calendar import tie_expiries
from quantark.param.vol.svi.svi_fit import fit_svi_slice
from quantark.param.vol.svi.svi_surface import SVIVolSurface


def main(source: str, target: str) -> None:
    raw = Path(source).read_bytes()
    payload = json.loads(raw)
    artifact = IvSurfaceArtifact.from_file(source)
    rate = 0.02                                             # the study's
    dividend = artifact.term_structure_dividend_yield(rate)

    def forward(t: float) -> float:
        return float(artifact.s0 * np.exp((rate - dividend.dividend_yield(t)) * t))

    strikes, slices = np.asarray(payload["strikes"], float), []
    for t, row in zip(payload["maturities"], payload["iv_grid"]):
        slices.append((np.log(strikes / forward(t)), np.asarray(row, float) ** 2 * t, np.ones(strikes.size), float(t)))
    fits = tie_expiries([s[:3] for s in slices], [fit_svi_slice(*s) for s in slices])
    surface = SVIVolSurface(fits, forward_provider=forward)
    out = {k: payload[k] for k in ("schema_version", "trade_date", "source_class", "source_url", "price_field", "s0",
                                   "atm_pillars", "per_expiry", "extrapolation_policy") if k in payload}
    out["derived_from"] = {"artifact": Path(source).name, "sha256": hashlib.sha256(raw).hexdigest(),
                           "method": "raw SVI per expiry, crossing expiries tied, sampled on a wide grid",
                           "script": "make_svi_surface.py"}
    out["maturities"], out["strikes"] = surface.maturities, surface.strikes
    out["iv_grid"] = [[float(v) for v in row] for row in surface.iv_grid]
    Path(target).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
