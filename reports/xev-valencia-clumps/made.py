"""Records whose extremal index is known, and what each way to estimate it says."""

from pathlib import Path

import numpy as np
from clumps import CONFIG as SHARED
from clumps import every_way, ranges

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(Path(__file__).with_name("judge.py"))


def chain(theta, days, rng):
    """X_t = max((1 − θ) X_{t−1}, θ Z_t) with Z_t of a unit Fréchet law: X_t has the same law, for every θ, and its extremal index is θ."""
    fresh = theta / rng.exponential(size=days)
    x, last = np.empty(days), 1 / rng.exponential()
    for t, z in enumerate(fresh):
        last = max((1 - theta) * last, z)
        x[t] = last
    return x


def ask_all(theta, first, many):
    """θ by every way and whether the range holds the truth, for some records in a row: without a season, with one, and with one and a line for each month."""
    years, long = CONFIG["years"], CONFIG["date_steps"]
    date = np.tile(np.arange(long), years)
    season = np.exp(CONFIG["season"] * (np.cos(2 * np.pi * date / long) - 1))
    month = date * 12 // long
    told = {}
    for seed in range(first, first + many):
        rng = np.random.default_rng([CONFIG["seed"], seed])
        x = chain(theta, years * long, rng)
        y = x * season
        own = np.zeros(len(y), bool)
        for m in range(12):
            here = month == m
            own[here] = y[here] > np.quantile(y[here], SHARED["share"])
        records = dict(
            plain=x > np.quantile(x, SHARED["share"]),
            season=y > np.quantile(y, SHARED["share"]),
            months=own,
        )
        for name, above in records.items():
            found = every_way(above)
            wide = ranges(above.reshape(years, long), rng, CONFIG["again"])
            for way, v in found.items():
                low, high = wide[way]
                told.setdefault(f"{name}, {way}", []).append([v, low, high])
    return told
