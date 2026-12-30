"""Seconds to choose the neighbours, and for one score with its slopes, with more and more readings.

    pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:times

Up to 27,505 readings they are a part of 22 June, and beyond it several days on top of each other, which only the
clock may do. Run it alone: the seconds are this machine's. Every step runs once to compile, and is then timed.

Writes `fits/times.json`.
"""

import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_solve
from model import FIRST_GUESS, HERE, WAYS, choose, inducing, kernel, read, solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES = CONFIG["sizes"]
LARGEST_TABLE = CONFIG[
    "largest_table"
]  # one score with slopes keeps several tables of 0.5 GB


@jax.jit
def exact(s, x, y):
    L = jnp.linalg.cholesky(kernel(s, x, x) + s["noise"] ** 2 * jnp.eye(len(y)))
    return 0.5 * y @ cho_solve((L, True), y) + jnp.sum(jnp.log(jnp.diag(L)))


def clock(work):
    jax.block_until_ready(work())
    start = time.perf_counter()
    jax.block_until_ready(work())
    return time.perf_counter() - start


if __name__ == "__main__":
    days = [read(number) for number in (22, 21, 20, 19)]
    whole = days[0]
    x_all, y_all = (
        np.concatenate([day.x for day in days]),
        np.concatenate([day.y for day in days]),
    )
    shuffle = np.random.default_rng(CONFIG["seed"]).permutation(len(y_all))
    s, rows = FIRST_GUESS, []
    slopes, exact_slopes = (
        jax.jit(jax.value_and_grad(lambda s, *rest: solve(s, *rest)[0])),
        jax.jit(jax.value_and_grad(exact)),
    )
    for N in SIZES:
        if N <= len(whole.y):
            x, y = whole.x[:N], whole.y[:N]
        else:
            x, y = x_all[shuffle[:N]], y_all[shuffle[:N]]
        for way, (M, m) in WAYS.items():
            Z = inducing(M)
            near = choose(s, Z, x, m)
            rows.append(
                dict(
                    way=way,
                    readings=N,
                    choose=clock(lambda: choose(s, Z, x, m)) if m else 0.0,
                    score=clock(lambda: slopes(s, Z, x, y, near)),
                )
            )
            print(rows[-1], flush=True)
        if N <= LARGEST_TABLE:
            rows.append(
                dict(
                    way="exact",
                    readings=N,
                    choose=0.0,
                    score=clock(lambda: exact_slopes(s, x, y)),
                )
            )
            print(rows[-1], flush=True)
    (HERE / "fits/times.json").write_text(
        json.dumps({"cores": len(os.sched_getaffinity(0)), "rows": rows}, indent=1)
        + "\n"
    )
