"""One window, and more and more places: the four scores against the exact one, and the settings that each prefers.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:places

`fixed` holds the exact settings and only changes the number of places. `fitted` climbs each score over the five
settings, with the same places. The maps are compared on a grid of 100 km in the middle of the window, at the exact
settings and at the fitted ones.
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    DAYS,
    HERE,
    MAIN,
    SEED,
    WAYS,
    WINDOWS,
    climb,
    exact_map,
    exact_score,
    named,
    read,
    score,
    sparse_map,
    spread,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNTS = CONFIG["counts"]


def start():
    return np.array(
        json.loads((HERE / "fits/settings.json").read_text())[MAIN]["theta"]
    )


def middle(step=100.0):
    """A grid over the sea of the box in the middle of the window, km and days: where a reading is close."""
    east, north = np.meshgrid(
        np.arange(step / 2, 2630, step), np.arange(step / 2, 1668, step)
    )
    new = np.stack([east.ravel(), north.ravel(), np.full(east.size, DAYS / 2)], 1)
    seen = read(WINDOWS[MAIN]).where[:, :2]
    return new[[np.hypot(*(seen - place).T).min() < 60 for place in new[:, :2]]]


def apart(theta, z, x, y, way, new, exact):
    """How far the map is from the exact one, and its own bar, both as a typical value in psu."""
    mean, var = sparse_map(theta, z, x, y, way, new)
    return dict(
        off=float(jnp.sqrt(((mean - exact[0]) ** 2).mean())),
        bar=float(jnp.sqrt(var.mean())),
    )


def one(way, count):
    day, theta = read(WINDOWS[MAIN]), start()
    x, y = day.where, day.y
    new = middle()
    exact = exact_map(theta, x, y, new)
    out = dict(way=way, M=count)
    if way == "subset":
        rng, rows = np.random.default_rng(SEED), []
        for _ in range(5):
            pick = rng.choice(len(y), count, replace=False)
            fitted, _, _ = climb(exact_score, theta, x[pick], y[pick])
            mean, var = exact_map(fitted, x[pick], y[pick], new)
            rows.append(
                named(fitted)
                | dict(
                    off=float(jnp.sqrt(((mean - exact[0]) ** 2).mean())),
                    bar=float(jnp.sqrt(var.mean())),
                )
            )
        return (
            out
            | {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
            | dict(noises=[row["noise"] for row in rows])
        )
    z = x[spread(x, count, np.exp(theta[1:4]))]
    fixed = dict(
        score=float(score(theta, z, x, y, way)),
        **apart(theta, z, x, y, way, new, exact),
    )
    fitted, best, _ = climb(lambda p, x, y: score(p, z, x, y, way), theta, x, y)
    return out | dict(
        fixed=fixed,
        fitted=named(fitted)
        | dict(score=best, **apart(fitted, z, x, y, way, new, exact)),
    )


if __name__ == "__main__":
    # the long ones first
    tasks = [(way, count) for count in reversed(COUNTS) for way in (*WAYS, "subset")]
    rows = run_jobs(one, tasks)
    x, y, theta = read(WINDOWS[MAIN]).where, read(WINDOWS[MAIN]).y, start()
    said = dict(
        exact=dict(
            score=float(exact_score(theta, x, y)),
            bar=float(np.sqrt(np.asarray(exact_map(theta, x, y, middle())[1]).mean())),
            **named(theta),
        ),
        rows=rows,
    )
    (HERE / "fits/places.json").write_text(json.dumps(said, indent=1))
