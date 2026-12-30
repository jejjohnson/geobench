"""Settings of every model on the first half of 2023, with all its readings, from two starts.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:fit

Writes `fits/settings.json`: the best settings, their score, and the error bar of each logarithm.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from model import HALF, HERE, MODELS, NAMES, STARTS, WITHOUT, read, score

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BOUNDS = CONFIG["bounds"]


def fit(job):
    model, begin = job
    water = read()["water"]
    y = water[water.index < HALF].to_numpy()
    seen = np.isfinite(y)
    y = y - y[seen].mean()
    names = [n for n in NAMES if n not in WITHOUT.get(model, ())]

    @jax.jit
    @jax.value_and_grad
    def loss(p):
        theta = dict(zip(names, jnp.exp(p), strict=True))
        return -score(theta, model, y, seen) / seen.sum()

    def step(p):
        value, slope = loss(jnp.asarray(p))
        return float(value), np.asarray(slope)

    start = np.log([STARTS[begin][n] for n in names])
    best = scipy.optimize.minimize(
        step,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[np.log(BOUNDS[n]) for n in names],
        options=dict(maxiter=150, ftol=1e-10, gtol=1e-6),
    )
    # error bars of the logarithms, from differences of the slope
    size = 1e-3
    curve = (
        np.array(
            [
                (step(best.x + size * e)[1] - step(best.x - size * e)[1]) / (2 * size)
                for e in np.eye(len(names))
            ]
        )
        * seen.sum()
    )
    values, vectors = np.linalg.eigh((curve + curve.T) / 2)
    bars = np.sqrt((vectors**2 / np.maximum(values, 1e-12)).sum(1))
    return dict(
        theta=dict(zip(names, map(float, np.exp(best.x)), strict=True)),
        bar=dict(zip(names, map(float, bars), strict=True)),
        score=-best.fun * float(seen.sum()),
        start=begin,
        readings=int(seen.sum()),
        calls=int(best.nfev),
        stopped=str(best.message),
    )


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(MODELS)
    jobs = [(model, begin) for model in wanted for begin in STARTS]
    with ProcessPoolExecutor(4) as pool:
        peaks = list(pool.map(fit, jobs))
    found = {}
    for (model, _), one in zip(jobs, peaks, strict=True):
        print(model, one["start"], round(one["score"], 1))
        found[model] = max(found.get(model, one), one, key=lambda peak: peak["score"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(
        json.dumps(found, indent=1), encoding="utf-8"
    )
    for name, one in found.items():
        print(
            name,
            round(one["score"], 1),
            one["calls"],
            one["stopped"],
            {k: round(v, 3) for k, v in one["theta"].items()},
        )
        print("   bars", {k: round(v, 2) for k, v in one["bar"].items()})
