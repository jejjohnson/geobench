"""Seconds for a map, for its trend, and for a depth on a grid, on one core and on compiled code.

pixi run dvc repro reports/gp-ocean-warming/dvc.yaml:cost
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import DEPTHS, HERE, matern

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def seconds(go, *a):
    go = jax.jit(go)
    return median_seconds(lambda: jax.block_until_ready(go(*a)))


def factor(t):
    return jnp.linalg.cholesky(matern(t, t, 0.4, 4.0) + 0.005 * jnp.eye(len(t)))


half = lambda L, b: jax.scipy.linalg.solve_triangular(L, b, lower=True)

if __name__ == "__main__":
    rows, rng = [], np.random.default_rng(CONFIG["seed"])
    for n in (92, 500, 1000, 2000, 4000):
        t, y, B, G = (
            jnp.arange(n, dtype=float),
            jnp.asarray(rng.normal(size=n)),
            jnp.asarray(rng.normal(size=(n, 3))),
            jnp.asarray(rng.normal(size=(n, len(DEPTHS)))),
        )
        L = factor(t)
        row = dict(
            n=n,
            factor=seconds(factor, t),
            readings=seconds(half, L, y),
            trend=seconds(half, L, B),
            grid=seconds(half, L, G),
        )
        rows.append(row)
        print(row, flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1) + "\n")
