"""The settings with the highest score, one set for each way: `python fit.py <way>`.

    small, large                 the summary, small (1,573 numbers) and large (8,381)
    small_prior, large_prior     the same waves as the prior itself, as in tutorial 9.4
    thin                         the full table on 4,000 readings drawn from all
    north                        the full table on 4,000 readings drawn from those north of 40° N
    days                         the full table for each day alone, 2,000 readings of every fifth day, one set for all

Writes `fits/<way>.json`, with the seconds of the pass over the readings and of one score with its slopes.
"""

import sys
import time

import numpy as np
from model import GUESS, NAMES, NORTH, day_of, exact, readings, save, summary
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SOME, SOME_OF_A_DAY, SEED = CONFIG["some"], CONFIG["some_of_a_day"], CONFIG["seed"]


def groups(way, places, days):
    """The readings of each full table."""
    rng = np.random.default_rng(SEED)
    if way == "days":
        return [
            np.sort(rng.permutation(np.flatnonzero(day_of(days) == d))[:SOME_OF_A_DAY])
            for d in range(2, 25, 5)
        ]
    who = (
        np.arange(len(days)) if way == "thin" else np.flatnonzero(places[:, 2] > NORTH)
    )
    return [np.sort(rng.permutation(who)[:SOME])]


if __name__ == "__main__":
    way = sys.argv[1]
    places, days, kelvin, _ = readings()
    y = kelvin - (kelvin[places[:, 2] > NORTH] if way == "north" else kelvin).mean()
    started, seconds, free = time.perf_counter(), [], list(NAMES)
    if way in ("thin", "north", "days"):
        tables = groups(way, places, days)
        if way == "days":
            free.remove("memory")
            days = np.zeros(len(days))
        used, before = sum(map(len, tables)), 0.0
    else:
        waves = summary(way.removesuffix("_prior"))
        sums = waves.pass_over(places, days, y)
        used, before = len(y), time.perf_counter() - started
        print("pass", round(before, 1), "s", flush=True)

    def score(logs):
        theta = GUESS | dict(zip(free, np.exp(logs).tolist(), strict=True))
        if way in ("thin", "north", "days"):
            return sum(exact(theta, places[i], days[i], y[i]) for i in tables)
        solved = waves.solve(theta, sums, prior=way.endswith("_prior"))
        return solved.score, solved.slopes()

    def cost(logs):
        started = time.perf_counter()
        value, slopes = (
            score(logs) if way not in ("thin", "north", "days") else (score(logs), None)
        )
        if slopes is None:
            slopes = (
                np.array([score(logs + 1e-3 * e) - value for e in np.eye(len(free))])
                / 1e-3
            )
        seconds.append(time.perf_counter() - started)
        print(
            np.exp(logs).round(3),
            round(value, 1),
            round(seconds[-1], 1),
            "s",
            flush=True,
        )
        return -value / used, -slopes / used

    best = minimize(
        cost,
        np.log([GUESS[k] for k in free]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-6},
    )
    theta = GUESS | dict(zip(free, np.exp(best.x).tolist(), strict=True))
    if way == "days":
        theta["memory"] = None
    save(
        way,
        dict(
            settings=theta,
            score=-best.fun * used,
            readings=used,
            before=before,
            seconds=float(np.median(seconds)),
            tries=len(seconds),
        ),
    )
    print(best.message)
