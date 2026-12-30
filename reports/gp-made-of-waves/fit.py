"""The settings with the highest score, one set for each way of writing the prior: `python fit.py <way>`.

    fixed_small, fixed_large   waves of a box: one pass over the readings, then no reading is touched
    random                     waves drawn from the kernel: two passes for each new setting
    exact                      the kernel that was meant, on every fourth hour only, since the full table has 9.4 GB
    hours                      the kernel that was meant without the time: each hour alone, one set of settings for all

Writes `fits/<way>.json`, with the seconds for one score and its slopes.
"""

import json
import sys
import time

import numpy as np
from model import GUESS, HERE, NAMES, Fixed, Random, exact_score, readings
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


# the box of the rule of Riutort-Mayol et al. (2022) at the first guesses: 4.1 lengthscales, and 1.2 times the week
HALF_WIDTHS = (
    CONFIG["half_width"] * GUESS["reach"],
    CONFIG["half_width"] * GUESS["reach"],
    CONFIG["half_width_hours"][0] * CONFIG["half_width_hours"][1],
)
MODES = CONFIG["modes"]
FEATURES, SEED = CONFIG["features"], CONFIG["seed"]
THIN = CONFIG["thin"]


def hours_score(theta, where, y):
    """Each hour alone: the sum of their scores."""
    parts = [
        exact_score(theta, where[mine, :2], y[mine])
        for mine in (where[:, 2] == t for t in np.unique(where[:, 2]))
    ]
    return sum(value for value, _ in parts), np.sum(
        [slopes for _, slopes in parts], axis=0
    )


def scorer(way, where, y):
    """A function that gives the score and its slopes, and the seconds that it takes to make it."""
    started = time.perf_counter()
    if way in MODES:
        waves = Fixed(HALF_WIDTHS, MODES[way])
        sums = waves.pass_over(where, y)
        return lambda theta: waves.score(theta, sums), time.perf_counter() - started
    if way == "random":
        waves = Random(FEATURES, SEED)
        return lambda theta: waves.score(theta, where, y), 0.0
    if way == "exact":
        some = (where[:, 2] - where[:, 2].min()) % THIN == 0
        return lambda theta: exact_score(theta, where[some], y[some]), 0.0
    return lambda theta: hours_score(theta, where, y), 0.0


if __name__ == "__main__":
    way = sys.argv[1]
    where, hpa, _ = readings()
    score, before = scorer(way, where, hpa - hpa.mean())
    seconds = []

    def cost(logs):
        theta = dict(zip(NAMES, np.exp(logs).tolist(), strict=True))
        started = time.perf_counter()
        value, slopes = score(theta)
        seconds.append(time.perf_counter() - started)
        print({k: round(v, 3) for k, v in theta.items()}, round(value, 1), flush=True)
        return -value, -slopes

    best = minimize(
        cost,
        np.log(list(GUESS.values())),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-8},
    )
    out = dict(
        settings=dict(zip(NAMES, np.exp(best.x).tolist(), strict=True)),
        score=-best.fun,
        before=before,
        seconds=float(np.median(seconds)),
        tries=len(seconds),
    )
    if way == "hours":
        out["settings"]["memory"] = None
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{way}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(best.message, out)
