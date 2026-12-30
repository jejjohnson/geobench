"""The noise that each score finds, in each of the eight windows, against the exact GP and the crossings.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:windows

With 400 places that stay, and with 150 that the score may move (three more numbers for each place). Every fit
starts from the exact settings of its window, so a noise that ends somewhere else was moved there by the score. The
subset is the exact GP on 400 random readings, five draws.
"""

import json

import numpy as np
from model import HERE, SEED, WINDOWS, climb, exact_score, named, read, score, spread

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STAY, MOVE = CONFIG["stay"], CONFIG["move"]


def moving(p, x, y, way, count, unit):
    return score(p[:5], p[5:].reshape(count, 3) * unit, x, y, way)


def one(window, way):
    day = read(WINDOWS[window])
    x, y = day.where, day.y
    start = np.array(
        json.loads((HERE / "fits/settings.json").read_text())[window]["theta"]
    )
    out = dict(window=window, way=way)
    if way == "subset":
        rng = np.random.default_rng(SEED)
        noises = []
        for _ in range(5):
            rows = rng.choice(len(y), STAY, replace=False)
            noises.append(
                named(climb(exact_score, start, x[rows], y[rows])[0])["noise"]
            )
        return out | dict(noise=float(np.mean(noises)), noises=noises)
    unit = np.exp(start[1:4])
    z = x[spread(x, STAY, unit)]
    theta, best, _ = climb(lambda p, x, y: score(p, z, x, y, way), start, x, y)
    out |= dict(**named(theta), score=best)
    if way in ("vfe", "fitc"):
        z = x[spread(x, MOVE, unit)]
        p, best, steps = climb(
            lambda p, x, y: moving(p, x, y, way, MOVE, unit),
            np.r_[start, (z / unit).ravel()],
            x,
            y,
            steps=200,
        )
        out |= dict(moved=named(p), moved_score=best, moved_steps=steps)
    return out


if __name__ == "__main__":
    rows = run_jobs(
        one,
        [
            (w, way)
            for w in range(len(WINDOWS))
            for way in ("vfe", "fitc", "tight", "subset")
        ],
    )
    (HERE / "fits/windows.json").write_text(json.dumps(rows, indent=1))
