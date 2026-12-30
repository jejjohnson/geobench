"""The whole year in a few thousand states, with the noise that the hum really has, and what that costs.

    pixi run dvc repro reports/gp-island-hum/dvc.yaml:year

Writes `fits/year.json` (settings and score) and `fits/year.npz` (the hum at every hour, its error bar, and which
minutes are more likely an earthquake than hum).
"""

import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from model import HERE, MINUTES, WIDE, Hum, bound, one_core, read_hum, states, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


A_DAY = CONFIG["a_day"]  # states: one every two hours
START = np.log(CONFIG["start"])  # variance, memory (days), nu, quake
BOUNDS = list(CONFIG["bounds"])


def fit(data, Z):
    count = int(data[2].sum())
    slope = eqx.filter_jit(
        eqx.filter_value_and_grad(
            lambda theta, data: -bound(theta, Z, *data, 1) / count
        )
    )

    def step(theta):
        start = time.perf_counter()
        value, g = slope(jnp.asarray(theta), data)
        g = np.asarray(g)
        print(
            np.exp(theta).round(5),
            round(-float(value) * count, 1),
            round(time.perf_counter() - start, 1),
            flush=True,
        )
        return float(value), g

    best = scipy.optimize.minimize(
        step,
        START,
        jac=True,
        method="L-BFGS-B",
        bounds=BOUNDS,
        options=dict(maxiter=25, ftol=1e-7, gtol=1e-6),
    )
    return best.x, -best.fun * count


if __name__ == "__main__":
    one_core()
    times, y, seen = read_hum()
    data, days = tuple(map(jnp.asarray, (times, y, seen))), len(times) // MINUTES
    Z = states(days, A_DAY)
    theta, score = fit(data, Z)
    run = eqx.filter_jit(lambda theta, data: summary(theta, Z, *data))
    held = run(jnp.asarray(theta), data)
    hours = np.arange(days * 24) / 24 + 0.5 / 24
    mean, var = held.predict(jnp.asarray(hours))
    at, _ = held.predict(data[0])
    calm = jax.vmap(
        lambda f, y: Hum(jnp.exp(theta[2]), jnp.asarray(0.0)).log_prob(f, y)
    )(at, data[1])
    quake = 1 / (1 + jnp.exp(calm) * (1 - np.exp(theta[3])) * WIDE / np.exp(theta[3]))
    quake = np.where(seen, quake, 0.0)
    np.savez_compressed(
        HERE / "fits/year.npz",
        hours=hours,
        mean=np.float32(mean),
        sd=np.float32(jnp.sqrt(var)),
        quakes=np.flatnonzero(quake > 0.5),
    )
    found = dict(
        size=float(np.exp(theta[0] / 2)), memory_days=float(np.exp(theta[1])), nu=float(np.exp(theta[2])), quake=float(np.exp(theta[3])),
        bound=score, readings=int(seen.sum()), minutes=len(seen), states=len(Z), steps=int(held.n_iter), converged=bool(held.converged),
        quake_minutes=int((quake > 0.5).sum()),
    )  # fmt: skip
    (HERE / "fits/year.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(json.dumps(found, indent=1))
