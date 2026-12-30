"""Does the range of the rate hold the truth, and what if the rate isn't constant? Counts are drawn with a known mean, first from a Poisson law and then with more spread than it allows. Writes `fits/judged.json`."""

import json

import numpy as np
from storms import CONFIG as KEPT
from storms import HERE, posterior, to_come

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def drawn(dispersion, seasons, rng):
    """Records of counts with a given mean and variance over mean: the rate of each season comes from a gamma law."""
    size = (CONFIG["records"], seasons)
    if dispersion == 1:
        return rng.poisson(CONFIG["rate"], size)
    extra = dispersion - 1
    return rng.poisson(rng.gamma(CONFIG["rate"] / extra, extra, size))


def inside(low, high, truth):
    return float(((low <= truth) & (truth <= high)).mean())


if __name__ == "__main__":
    rng, out = np.random.default_rng(CONFIG["seed"]), {}
    ends = [(1 - KEPT["inside"]) / 2, (1 + KEPT["inside"]) / 2]
    for d in CONFIG["dispersions"]:
        out[str(d)] = {}
        for seasons in CONFIG["seasons"]:
            total = drawn(d, seasons, rng).sum(1)
            later = drawn(d, CONFIG["ahead"], rng).sum(1)
            low, high = (posterior(total, seasons).ppf(q) for q in ends)
            few, many = (to_come(total, seasons, CONFIG["ahead"]).ppf(q) for q in ends)
            out[str(d)][str(seasons)] = dict(
                rate=inside(low, high, CONFIG["rate"]),
                count=inside(few, many, later),
                width=float(np.median(high - low)),
            )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
