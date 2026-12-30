"""Seconds of one score for a record that grows, on one core.

    pixi run dvc repro reports/gp-island-hum/dvc.yaml:cost

Writes `fits/cost.csv`: the Kalman filter over every
minute, its filter and smoother, and inducing states (12 a day), which filter and smooth in the same call; and inducing
values up to 60 days. Then the noise that the hum really has, which needs several rounds: inducing states, and a Laplace
approximation with a filter and a smoother over every minute in each round.
"""

import json
import time

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pandas as pd
from model import HERE, MINUTES, Hum, calm, one_core, read_hum, states, summary
from pyrox_ssm import LaplaceMarkovInference, MarkovGPPrior, MaternSDE
from short import NAMES, exact_map, exact_score, with_states, with_values

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAYS = CONFIG["days"]
A_DAY = CONFIG["a_day"]


@eqx.filter_jit
def rounds_of_states(theta, Z, times, y, seen):
    held = summary(theta, Z, times, y, seen)
    return held.bound, held.n_iter, held.converged


@eqx.filter_jit
def rounds_of_minutes(theta, times, y, seen):
    chain = MarkovGPPrior(
        MaternSDE(jnp.exp(theta[0]), jnp.exp(theta[1]), order=1), times
    )
    held = LaplaceMarkovInference(max_iter=50).fit(
        chain, Hum(jnp.exp(theta[2]), jnp.exp(theta[3])), y, mask=seen
    )
    return held.log_marginal_approx, held.n_iter, held.converged


def seconds(work):
    """The best of two calls, after one that compiles."""
    taken = []
    for _ in range(3):
        start = time.perf_counter()
        found = [np.asarray(part) for part in work()]
        taken.append(time.perf_counter() - start)
    return min(taken[1:]), found


if __name__ == "__main__":
    one_core()
    times, y, seen = read_hum()
    every, seen = seen, calm(y, seen)
    year = json.loads((HERE / "fits/year.json").read_text(encoding="utf-8"))
    hum = jnp.log(
        jnp.array([year["size"] ** 2, year["memory_days"], year["nu"], year["quake"]])
    )
    theta, rows = (
        jnp.asarray(
            json.loads((HERE / "fits/exact.json").read_text(encoding="utf-8"))[
                NAMES[1]
            ]["theta"]
        ),
        [],
    )
    for days in DAYS:
        n = days * MINUTES
        data, Z = (
            tuple(jnp.asarray(a[:n]) for a in (times, y, seen)),
            states(days, A_DAY),
        )
        ways = {
            "filter over every minute": lambda: [exact_score(theta, *data, 1)],
            "filter and smoother over every minute": lambda: exact_map(theta, *data, 1),
            "inducing states": lambda: with_states(theta, Z, *data, 1),
        }
        if days <= 60:
            ways["inducing values"] = lambda: with_values(theta, Z, *data, 1)
        real = *data[:2], jnp.asarray(every[:n])
        ways["real noise, inducing states"] = lambda: rounds_of_states(hum, Z, *real)
        ways["real noise, every minute"] = lambda: rounds_of_minutes(hum, *real)
        for way, work in ways.items():
            taken, found = seconds(work)
            several = way.startswith("real")
            rows.append(
                dict(
                    way=way,
                    days=days,
                    minutes=n,
                    inducing=len(Z),
                    seconds=taken,
                    rounds=int(found[1]) if several else 1,
                    settled=bool(found[2]) if several else True,
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "fits/cost.csv", index=False, float_format="%.4g")
