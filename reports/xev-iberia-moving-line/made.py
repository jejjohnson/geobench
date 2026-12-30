"""Summers like those of Seville in a climate whose warming is known, and what each line says about them."""

from pathlib import Path

import numpy as np
from line import CONFIG as SHARED
from line import (
    ENDS,
    constant,
    drawn_again,
    events,
    grid_of,
    moving_line,
    rare,
    summers,
    with_line,
)

from geobench.tutorials.climate import SimulatedClimate
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(Path(__file__).with_name("judge.py"))
FIT = read_settings(Path(__file__).with_name("fit.py"))


def climate_of(days, year):
    """The summers of a record without the warming of its middle: every year is like the last one."""
    rows = summers(days)
    n, many = rows.shape
    x = np.repeat(year, many)
    _, b = moving_line(x, rows.ravel(), SHARED["middle"])
    date = np.tile(np.arange(1, many + 1), n)
    how = CONFIG["climate"]
    return SimulatedClimate(
        date,
        rows.ravel() - b * (x - year[-1]),
        season=(1, many),
        waves=how["waves"],
        tail=how["tail"],
        memory=how["memory"],
        settle=how["settle"],
    )


def paths(year):
    """How much colder than today each year is: with no warming, with a straight one, and with one that starts late."""
    b = CONFIG["warming"] / 10
    late = np.maximum(year, CONFIG["bend"])
    return dict(
        none=0 * year, straight=b * (year - year[-1]), late=b * (late - year[-1])
    )


def ask_all(climate, year, first, many):
    """For some records in a row: the slope by the year and its two ranges, and today's 100-year level from each line."""
    grid, out = grid_of(FIT), []
    share, n, days = SHARED["share"], len(year), len(climate.day)
    x = np.repeat(year, days)
    for seed in range(first, first + many):
        rng = np.random.default_rng([CONFIG["seed"], seed])
        calm, told = climate.draw(n, rng), {}
        for name, path in paths(year).items():
            rows = calm + path[:, None]
            y = rows.ravel()
            a, b = moving_line(x, y, share)
            lines = dict(constant=np.full(n, constant(y, share)), year=a + b * year)
            if name == "late":
                c, d = moving_line(np.repeat(path, days), y, share)
                lines["warmth"] = c + d * path
            for k, line in lines.items():
                over = rare(events(rows - line[:, None]), n, grid)["level"]
                told[f"{name}, {k}"] = [line[-1] + v for v in over]
            if name == "straight":
                slope, whole, single = b, [], []
                for _ in range(CONFIG["again"]):
                    a, b = drawn_again(year, rows, share, rng)
                    whole.append([b, a + b * year[-1]])
                    i = rng.integers(0, len(y), len(y))
                    single.append(moving_line(x[i], y[i], share)[1])
                whole = np.array(whole)
                told["straight, year and line"] = with_line(
                    told["straight, year"], whole[:, 1]
                )
                told["slope"] = [
                    10 * slope,
                    *(10 * np.quantile(whole[:, 0], ENDS[1:])),
                    *(10 * np.quantile(single, ENDS[1:])),
                ]
        out.append(told)
    return dict(records=out)
