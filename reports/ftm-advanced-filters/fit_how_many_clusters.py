"""Tutorial 13.2: how many clusters, what a small one does to a plume, and whether a pixel
may belong to two."""

import numpy as np
from grounds import with_clusters
from hunt import RATES, Scene, even, save, weigh

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def swallowed(pixels, scene, rng):
    """What is left of a plume that lies in a small cluster, by its number of pixels."""
    rule = CONFIG["small"]
    dark = scene.darker(np.array([rule["amount"]]))[0]
    truth, out = np.cov(pixels.T), []
    best, noise = weigh(truth, scene.faint)
    full = float(dark @ best)  # what the best filter reads of it
    for plume in rule["plume"]:
        for count in rule["pixels"]:
            if plume > count / 2:
                continue
            runs = []
            for _ in range(rule["repeats"]):
                some = pixels[rng.integers(0, len(pixels), count)]
                gas = some.copy()
                gas[:plume] += dark
                row = []
                for c in (np.cov(gas.T), truth):
                    w = weigh(c, scene.faint)[0]
                    row.append(float((gas[:plume].mean(0) - gas.mean(0)) @ w) / full)
                # the same filter without the plume: what the ground alone reads there
                w = weigh(np.cov(some.T), scene.faint)[0]
                row[0] -= float((some[:plume].mean(0) - some.mean(0)) @ w) / full
                row[1] -= float((some[:plume].mean(0) - some.mean(0)) @ best) / full
                row.append(float(np.sqrt(w @ truth @ w) / noise))
                runs.append(row)
            middle = np.median(runs, 0)
            out.append(
                dict(
                    plume=plume,
                    pixels=count,
                    own=float(middle[0]),
                    common=float(middle[1]),
                    noise=float(middle[2]),
                    law=(1 - plume / count) * (1 - scene.bands / count),
                )
            )
    return out


if __name__ == "__main__":
    s = Scene("city")
    flat = even(s.ln, s.clean)
    rng = np.random.default_rng(CONFIG["seed"])
    # the slow ones first, so that the four processes end together
    many = sorted(CONFIG["clusters"], reverse=True)
    rows = run_jobs(with_clusters, [(count,) for count in many])
    save(
        "how_many_clusters",
        dict(
            clean=int(s.clean.sum()),
            bands=s.bands,
            rates=RATES.tolist(),
            rows=rows[::-1],
            small=swallowed(flat[s.clean], s, rng),
        ),
    )
