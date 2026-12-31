"""The generalised Pareto law of chapter 5 without a flow, on the same hidden storms as the flows of tutorial 14.6: is a spline worth it?

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_plain_tail
"""

import json

import numpy as np
from fit_heavy_base import BASES, CONFIG as FLOWS
from peaks import CONFIG as PEAKS, YEARS, posterior, weigh
from scipy.special import logsumexp
from scipy.stats import genpareto
from together import HERE, range_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    flows = json.loads((HERE / "fits/heavy_base.json").read_text())
    excess = np.array(flows["storms"]) - flows["line"]
    year = np.array(flows["years"])
    first = PEAKS["years"][0]
    block = (year - first) // FLOWS["together"]
    grid = posterior()
    scale, shape = (grid.cells[k] for k in ("scale", "shape"))
    each = np.zeros(len(excess))
    for b in np.unique(block):
        w = weigh(grid, excess[block != b])
        for k in np.flatnonzero(block == b):
            ld = genpareto.logpdf(excess[k], shape, scale=scale)
            each[k] = logsumexp(ld, b=w)
    rng = np.random.default_rng(CONFIG["seed"])
    draw = rng.choice(len(scale), CONFIG["draws"], p=weigh(grid, excess))
    scale, shape = scale[draw], shape[draw]

    def level(T):
        """The rain that a storm passes once in so many years, for each draw."""
        chance = 1 / (flows["rate"] * T)
        return genpareto.isf(chance, shape, scale=scale) + flows["line"]

    def told(v):
        return [float(np.median(v)), *range_of(v).tolist()]

    weights = rng.multinomial(YEARS, np.full(YEARS, 1 / YEARS), FLOWS["redrawn"])
    out = dict(
        score=float(each.sum()),
        shape=told(shape),
        asked=[told(level(T)) for T in FLOWS["asked"]],
        curve=np.round([told(level(T)) for T in flows["periods"]], 1).tolist(),
        largest=told(
            1 / (flows["rate"] * genpareto.sf(excess.max(), shape, scale=scale))
        ),
        # how far each flow is ahead of this law on the hidden storms, with years drawn again
        ahead={
            name: [
                float(gain.sum()),
                *range_of(weights @ np.bincount(year - first, gain, YEARS)).tolist(),
            ]
            for name in BASES
            for gain in [np.array(flows[name]["each"]) - each]
        },
    )
    print({k: v for k, v in out.items() if k != "curve"})
    (HERE / "fits/plain_tail.json").write_text(json.dumps(out))
