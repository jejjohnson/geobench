"""The evidence and the score on hidden floats, for more and more profiles, and for more and more freedom.

    pixi run dvc repro reports/gp-two-currents/dvc.yaml:grow

Every seed draws its own profiles and its own first weights. `dial` lets the held network change distances by a share c.
"""

import json

import numpy as np
from jobs import spread
from model import (
    FEW,
    HERE,
    ROUNDS,
    Units,
    draw,
    fit,
    predict,
    profiles,
    score,
    start,
    summary,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SEEDS = CONFIG["seeds"]
KINDS = CONFIG["kinds"]
SHARES = CONFIG["shares"]
DIALS = CONFIG["dials"]


def one(task):
    n, seed, kind, c = task
    d = profiles()
    units = Units(d)
    x, y, i = units.x(d["raw"]), units.y(d["celsius"]), draw(d, n, seed)
    plain = (
        fit(start("plain"), "plain", x[i], y[i], rounds=FEW)[0]
        if kind == "held"
        else None
    )
    p = fit(
        start(kind, seed, plain),
        kind,
        x[i],
        y[i],
        c,
        rounds=ROUNDS if kind in ("held", "free") else FEW,
    )[0]
    row = dict(n=n, seed=seed, kind=kind, c=c) | summary(
        p, kind, x[i], y[i], units.sd, c
    )
    for name in ("hidden", "choosing"):
        at = d[name]
        row |= {
            f"{name}_{k}": v
            for k, v in score(
                *predict(p, kind, x[i], y[i], x[at], c), y[at], units.sd
            ).items()
        }
    if "stretch" in p:
        row["reach"] = [
            float(v)
            for v in np.exp(-np.asarray(p["stretch"])) * units.wide[: len(p["stretch"])]
        ]  # in the units of the inputs
    return row


if __name__ == "__main__":
    grow = [
        (n, s, *kind)
        for n, seeds in SEEDS.items()
        for s in range(seeds)
        for kind in KINDS
    ]
    dial = [
        (n, s, "held", c)
        for n, seeds in DIALS.items()
        for s in range(seeds)
        for c in SHARES
    ]
    tasks = sorted(
        set(grow + dial), key=lambda t: (-t[0], t[2] in ("plain", "picked"), t)
    )
    found = dict(zip(tasks, spread(one, tasks), strict=True))
    out = dict(grow=[found[t] for t in grow], dial=[found[t] for t in dial])
    (HERE / "fits/grow.json").write_text(json.dumps(out, indent=1) + "\n")
