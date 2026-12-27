"""A made-up sea in which a network should win: the same places and sea levels, but the front is a sharp, crooked line.

    pixi run dvc repro reports/gp-two-currents/dvc.yaml:made
"""

import json

import numpy as np
from jobs import spread
from model import FEW, HERE, ROUNDS, Units, draw, fit, predict, profiles, score, start, summary


SEEDS = {200: 5, 500: 5, 2000: 2}
NOISE = 0.5  # °C
KINDS = ("plain", 0.0), ("held", 0.1), ("held", 0.3), ("free", 0.0)


def front(x):
    """°C: 4 on the one side and 12 on the other, and where the front is depends on the longitude."""
    return 8 + 4 * np.tanh((x[:, 2] - 0.8 * np.sin(2 * x[:, 0]) - 0.2) / 0.1)


def one(task):
    n, seed, kind, c = task
    d = profiles()
    truth = front(Units(d).x(d["raw"]))
    d["celsius"] = truth + NOISE * np.random.default_rng(5 + seed).normal(size=len(truth))
    units = Units(d)
    x, y, i, at = units.x(d["raw"]), units.y(d["celsius"]), draw(d, n, seed), d["hidden"]
    plain = fit(start("plain"), "plain", x[i], y[i], rounds=FEW)[0] if kind == "held" else None
    p = fit(start(kind, seed, plain), kind, x[i], y[i], c, rounds=FEW if kind == "plain" else ROUNDS)[0]
    return dict(n=n, seed=seed, kind=kind, c=c) | summary(p, kind, x[i], y[i], units.sd, c) | score(*predict(p, kind, x[i], y[i], x[at], c), y[at], units.sd)


if __name__ == "__main__":
    tasks = sorted(((n, s, *kind) for n, seeds in SEEDS.items() for s in range(seeds) for kind in KINDS), key=lambda t: (-t[0], t[2] == "plain", t))
    (HERE / "fits/made.json").write_text(json.dumps(spread(one, tasks), indent=1) + "\n")
