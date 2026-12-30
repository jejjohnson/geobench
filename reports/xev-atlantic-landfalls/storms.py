"""The landfalls, their counts and gaps, and the gamma posterior of a constant rate."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SEASONS = read_settings(HERE / "fetch_data.py")["seasons"]
ENDS = (0.5, (1 - CONFIG["inside"]) / 2, (1 + CONFIG["inside"]) / 2)
YEAR = 365.25  # days


def landfalls(kind="all"):
    """The hurricanes that reached the United States, one row each, or only the major ones."""
    table = pd.read_csv(HERE / "data/landfalls.csv", parse_dates=["time"]).fillna("")
    return table[table.wind >= CONFIG["major"]] if kind == "major" else table


def basin():
    """The hurricanes of the whole Atlantic, one number a season."""
    return pd.read_csv(HERE / "data/basin.csv", index_col="season").hurricanes


def counts(table):
    """How many came in each season, with the empty ones."""
    seasons = np.arange(SEASONS[0], SEASONS[1] + 1)
    return seasons, np.array([(table.season == s).sum() for s in seasons])


def gaps(times):
    """The time from each landfall to the next, years."""
    return np.diff(np.asarray(times)) / np.timedelta64(1, "D") / YEAR


def posterior(events, years):
    """The rate after so many events in so many years: a gamma law, since the prior is one."""
    prior = CONFIG["prior"]
    return stats.gamma(events + prior["shape"], scale=1 / (years + prior["years"]))


def to_come(events, years, ahead):
    """How many come in the next years, with the rate as uncertain as it is: a negative binomial law."""
    a, b = (events + CONFIG["prior"]["shape"], years + CONFIG["prior"]["years"])
    return stats.nbinom(a, b / (b + ahead))


def three(law):
    """Median, and the two ends of the interval."""
    return [float(v) for v in law.ppf(ENDS)]


def dispersion(n):
    """Variance over mean: 1 for a Poisson law."""
    return n.var(axis=-1, ddof=1) / np.maximum(n.mean(axis=-1), 1e-9)
