"""The whole season: 92 days, for which the exact table doesn't fit into 16 GB together with its factor and its slopes.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:season

The noise from the crossing passes, from the exact GP on 3,000 random readings (three draws), and from VFE and FITC
with 400 and with 1,200 places that stay, with what one look at the score costs. All fits start from the exact settings of
the page's window.
"""

import json
import time

import jax
import numpy as np
from crossings import pairs
from fetch_salinity import SEASON
from model import HERE, SEED, climb, exact_score, named, read, score, spread
from places import start

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNTS, FEW, DRAWS = CONFIG["counts"], CONFIG["few"], CONFIG["draws"]


if __name__ == "__main__":
    day, theta = read(*SEASON), start()
    x, y = day.where, day.y
    gap = pairs(day)[0]
    cross = dict(pairs=len(gap), noise=float(gap.std() / np.sqrt(2)))
    print(cross, flush=True)
    rng, few = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        pick = rng.choice(len(y), FEW, replace=False)
        few.append(named(climb(exact_score, theta, x[pick], y[pick], steps=15)[0]))
        print(few[-1], flush=True)
    rows = []
    for count in COUNTS:
        z = x[spread(x, count, np.exp(theta[1:4]))]
        for way in ("vfe", "fitc"):
            look = jax.jit(jax.value_and_grad(lambda p: -score(p, z, x, y, way)))
            jax.block_until_ready(look(theta))
            begin = time.perf_counter()
            jax.block_until_ready(look(theta))
            seconds = time.perf_counter() - begin
            fitted, best, steps = climb(
                lambda p, x, y: score(p, z, x, y, way), theta, x, y, steps=25
            )
            rows.append(
                dict(
                    way=way,
                    M=count,
                    **named(fitted),
                    score=best,
                    steps=steps,
                    seconds=seconds,
                )
            )
            print(rows[-1], flush=True)
    (HERE / "fits/season.json").write_text(
        json.dumps(
            dict(
                readings=len(y),
                table_gb=8 * len(y) ** 2 / 1e9,
                cross=cross,
                rows=rows,
                subset=few,
            ),
            indent=1,
        )
    )
