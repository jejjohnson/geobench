"""Seconds for the ways to the sites, with the reports of several moments side by side.

pixi run dvc repro reports/gp-smoke-day/dvc.yaml:cost
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from model import HERE, Data, full, moments, prior, regression, reports, sweep, top

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES = CONFIG["sizes"]
APART = CONFIG[
    "apart"
]  # km between the maps of two moments, so that they don't see each other


def clock(job, times=5):
    return median_seconds(
        lambda: jax.block_until_ready(job()), fewest=times, at_least=0
    )


if __name__ == "__main__":
    p = jnp.asarray(json.loads((HERE / "fits/maps.json").read_text())["full"]["p"])
    parts = [full(reports(h)) for h in (54.0, 57.0, 60.0, 63.0, 66.0, 69.0)]
    whole = Data(
        np.concatenate(
            [d.where + np.array([APART * i, 0]) for i, d in enumerate(parts)]
        ),
        *(np.concatenate([d[k] for d in parts]) for k in (1, 2)),
    )
    rows = []
    for n in SIZES:
        some = np.sort(
            np.random.default_rng(CONFIG["seed"]).choice(
                len(whole.low), n, replace=False
            )
        )
        data = Data(*(jnp.asarray(c[some]) for c in whole))
        L = jnp.linalg.cholesky(prior(p, data.where))
        zero = jnp.zeros(n)
        once, inside = (
            jax.jit(lambda L, a, b: regression(L, p[0], a, b)[0]),
            (p[0] * jnp.ones(n), L @ L.T, zero, zero),
        )
        few = 2 if n > 500 else 5
        row = dict(
            n=n,
            regression=clock(lambda: once(L, zero, zero + 1), few),
            sweep=clock(lambda: sweep(*inside, p, data)[0], few),
        )
        for rate in (1.0, 0.5):
            row[f"together_{rate}"] = clock(
                lambda rate=rate: moments(L, p, data, rate, tol=1e-6)[2], few
            )
            row[f"rounds_{rate}"] = int(moments(L, p, data, rate, tol=1e-6)[5])
        state, k, moved = inside, 0, 1.0
        while moved > 1e-6 and k < 50:
            *state, moved = sweep(*state, p, data)
            k += 1
        row |= dict(
            sweeps=k,
            laplace=clock(lambda: top(L, p, data)[0], few),
            steps=int(top(L, p, data)[3]),
        )
        rows.append(row)
        print(row, flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1))
