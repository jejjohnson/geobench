"""The hurricanes still to come in a season, and the wait for the next one.

In season y hurricanes come at the rate g_y L s(t): L a season on average, s(t) the share for each day, and g_y how active the season is, with a gamma law of mean 1 and variance 1/k. With k infinite all seasons are alike. L and k are unknown, and a grid holds what the seasons so far say about them.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
FIRST, LAST = CONFIG["seasons"]


def hurricanes():
    """One row for each hurricane, with the day of the year on which it became one, from 0 on."""
    table = pd.read_csv(HERE / "data/hurricanes.csv", parse_dates=["time"])
    start = pd.to_datetime(table.season.astype(str))
    # one that forms after New Year still belongs to the season before
    return table.assign(day=(table.time - start) / pd.Timedelta("1D"))


def day_of(date):
    """The day of the year of a date such as 08-01, from 0 on."""
    return pd.Timestamp(f"2001-{date}").dayofyear - 1


def totals(table, first=FIRST, last=LAST):
    """How many each season had."""
    seasons = np.arange(first, last + 1)
    return np.bincount(table.season - first, minlength=len(seasons))[: len(seasons)]


def share(days, until):
    """The share of a season's hurricanes that come until a day, from the dates of earlier ones: each is spread over some days."""
    until = np.asarray(until, float)
    return stats.norm.cdf((until[..., None] - days) / CONFIG["spread"]).mean(-1)


class Belief(NamedTuple):
    """What the seasons so far say about L and k: numbers on a grid, with their weights."""

    level: np.ndarray
    alike: np.ndarray
    weight: np.ndarray

    def after(self, so_far, done):
        """The belief once a season has shown some hurricanes in the share of it that's over."""
        expected = self.level * done
        log = counted(so_far, self.alike, expected)
        weight = self.weight * np.exp(log - log.max())
        return Belief(self.level, self.alike, weight / weight.sum())


def counted(n, alike, expected):
    """log P(n) for a Poisson count whose rate has a gamma law with mean 1 and shape `alike`."""
    expected = np.maximum(expected, 1e-12)
    return stats.nbinom.logpmf(n, alike, alike / (alike + expected))


def believed(counts, vary=True):
    """The posterior of L and k after some seasons. Without `vary` all seasons are alike."""
    c = CONFIG
    level = np.geomspace(*c["level"][:2], c["level"][2])
    alike = np.geomspace(*c["alike"][:2], c["alike"][2]) if vary else np.array([1e9])
    level, alike = (v.ravel() for v in np.meshgrid(level, alike))
    each, many = np.unique(counts, return_counts=True)
    # even in log L, and a half-normal law for 1/√k, the spread of the seasons
    log = sum(m * counted(n, alike, level) for n, m in zip(each, many, strict=True))
    if vary:
        size = alike**-0.5
        log = log - 0.5 * (size / c["differ"]) ** 2 + np.log(size)
    weight = np.exp(log - log.max())
    return Belief(level, alike, weight / weight.sum())


def to_come(belief, so_far, done, left, most=CONFIG["most"]):
    """P(0), P(1), … hurricanes in a share `left` of the season, after `so_far` in the share that's done.

    A season's activity has the law Gamma(k + n, k + L·done) after n hurricanes, so the count to come is negative binomial for each L and k.
    """
    now = belief.after(so_far, done)
    n = np.arange(most + 1)[:, None]
    shape = now.alike + so_far
    odds = (now.alike + now.level * done) / (now.alike + now.level * (done + left))
    return stats.nbinom.pmf(n, shape, odds) @ now.weight


def range_of(law):
    """The median and the 90 % range of a count."""
    return [int(np.searchsorted(np.cumsum(law), q)) for q in ENDS]


def quiet(belief, so_far, done, left):
    """The chance that no hurricane comes in a share `left` of the season."""
    return to_come(belief, so_far, done, left, 0)[0]
