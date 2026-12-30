"""Seconds for the ways to the sites, with 250 to 2,000 looks of Sentinel-2.

pixi run dvc repro reports/gp-clear-sky/dvc.yaml:cost
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    as_report,
    climb_sites,
    looks,
    places,
    prior,
    regression,
    sky,
    smoke,
)
from month import plain

from geobench.tutorials.runs import median_seconds
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES = CONFIG["sizes"]


def clock(job, times=5):
    return median_seconds(
        lambda: jax.block_until_ready(job()), fewest=times, at_least=0
    )


if __name__ == "__main__":
    s = sky()
    d = looks(s, places(s), range(91))
    p = jnp.asarray(json.loads((HERE / "fits/month.json").read_text())["main"]["p"])
    print(len(d.y), "looks")
    rows = []
    for n in SIZES:
        some = np.sort(
            np.random.default_rng(CONFIG["seed"]).choice(
                len(d.y), min(n, len(d.y)), replace=False
            )
        )
        x, day, y = (jnp.asarray(c[some]) for c in d[:3])
        L, zero = jnp.linalg.cholesky(prior(p, x, day)), jnp.zeros(len(y))
        q, data = as_report(p, y)
        few = 2 if n > 500 else 5
        once = jax.jit(lambda L, a, b: regression(L, p[0], a, b)[0])
        row = dict(n=len(y), regression=clock(lambda: once(L, zero, zero + 1), few))
        for rate in (1.0, 0.7):
            row[f"vi_{rate}"], row[f"rounds_{rate}"] = (
                clock(
                    lambda rate=rate: climb_sites(L, p[0], y, rate, tol=1e-6)[2], few
                ),
                int(climb_sites(L, p[0], y, rate, tol=1e-6)[5]),
            )
        row |= dict(
            ep=clock(
                lambda: smoke.moments(L, q, data, 0.7, tol=1e-6, careful=False)[2], few
            ),
            ep_rounds=int(smoke.moments(L, q, data, 0.7, tol=1e-6, careful=False)[5]),
            laplace=clock(lambda: smoke.top(L, q, data)[0], few),
            laplace_steps=int(smoke.top(L, q, data)[3]),
        )
        if (
            n <= 1000
        ):  # 100 steps of Adam on a mean and a factor: long minus short, since each call compiles again
            taken = {k: [] for k in (1, 501)}
            for _ in range(3):
                for k, times in taken.items():
                    start = time.perf_counter()
                    plain(L, p, y, True, 0.03, k)
                    times.append(time.perf_counter() - start)
            row["adam_100"] = float(np.median(taken[501]) - np.median(taken[1])) / 5
        rows.append(row)
        print(row, flush=True)
    (HERE / "fits/cost.json").write_text(json.dumps(rows, indent=1))
