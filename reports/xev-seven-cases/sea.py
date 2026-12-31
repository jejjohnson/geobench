"""The Mediterranean day by day, and what a marine heatwave is (Hobday et al., 2016): at least five days in a row above the 90th percentile of their dates."""

import numpy as np
import pandas as pd
from cases import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def record():
    """The surface temperature of each day, °C (day, cell), the days, and the cells."""
    with np.load(HERE / "data/sea.npz") as kept:
        sst = kept["sst"].astype("f4") / 100
        when = pd.DatetimeIndex(kept["day"])
        return sst, when, kept["latitude"], kept["longitude"]


def dates(when):
    """The number of each day's date, 0 to 364. The 29 February goes with the 28."""
    usual = pd.date_range("2001-01-01", "2001-12-31")
    number = {(d.month, d.day): k for k, d in enumerate(usual)}
    number[2, 29] = number[2, 28]
    return np.array([number[m, d] for m, d in zip(when.month, when.day, strict=True)])


def usual(values, when):
    """The usual temperature of each date in the baseline, and the line that a hot day passes, both smoothed over the dates: (date, …)."""
    date = dates(when)
    old = (when.year >= CONFIG["baseline"][0]) & (when.year <= CONFIG["baseline"][1])
    mean, line = [], []
    for k in range(365):
        away = np.abs(date - k)
        near = values[old & (np.minimum(away, 365 - away) <= CONFIG["window"])]
        mean.append(near.mean(0))
        line.append(np.quantile(near, CONFIG["share"], axis=0))
    return smooth(np.array(mean)), smooth(np.array(line))


def smooth(by_date):
    """A running mean round the year."""
    half = CONFIG["smooth"] // 2
    round_ = np.concatenate([by_date[-half:], by_date, by_date[:half]])
    total = np.cumsum(np.concatenate([np.zeros_like(round_[:1]), round_]), 0)
    return (total[CONFIG["smooth"] :] - total[: -CONFIG["smooth"]]) / CONFIG["smooth"]


def spells(hot):
    """The first day of each heatwave and the first day after it: (event, 2)."""
    turn = np.diff(np.concatenate([[0], np.asarray(hot, int), [0]]))
    first, after = np.flatnonzero(turn == 1), np.flatnonzero(turn == -1)
    long = after - first >= CONFIG["days"]
    first, after = first[long], after[long]
    if not len(first):
        return np.empty((0, 2), int)
    new = np.concatenate([[True], first[1:] - after[:-1] > CONFIG["gap"]])
    last = np.concatenate([new[1:], [True]])
    return np.column_stack([first[new], after[last]])


def yearly(events, year):
    """How many heatwaves begin in each year, and how many days of the year lie in one."""
    years = np.unique(year)
    inside = np.zeros(len(year) + 1, int)
    np.add.at(inside, events[:, 0], 1)
    np.add.at(inside, events[:, 1], -1)
    inside = np.cumsum(inside)[:-1] > 0
    starts = np.array([(year[events[:, 0]] == y).sum() for y in years])
    return starts, np.array([inside[year == y].sum() for y in years])
