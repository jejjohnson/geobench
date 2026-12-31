"""The rain of chapter 13: the wettest day of the year at the 110 stations of chapter 12, and at the gauges of AEMET that chapter 12 left out, which no map sees before it is scored."""

import numpy as np
import pandas as pd
from fields import HERE, Votes, ball, vote
from network import ALONE, alone, score, stations

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def gauges():
    """The gauges that the maps don't see: where they are, and the wettest day of each whole year, mm (gauge, year), nan where there is none."""
    where = pd.read_csv(HERE / "data/gauges.csv", index_col="station_id")
    tops = pd.read_csv(HERE / "data/gauge_years.csv")
    y = tops.pivot(index="station_id", columns="year", values="top")
    first, last = CONFIG["years"]
    y = y.reindex(where.index).reindex(columns=range(first, last + 1))
    return where, y.to_numpy()


def votes_of(y, seed):
    """The vote of each station on log μ, log(σ/μ) and ξ, from the posterior that it has by itself."""
    draws = alone(y, seed, many=CONFIG["draws"])
    cov = np.array([np.cov(draws[:, j].T) for j in range(len(y))])
    precision = np.diag(1 / np.asarray(ALONE.spread) ** 2)
    return vote(draws.mean(0), cov, precision, precision @ np.asarray(ALONE.centre))


def judged(draws, y):
    """The draws of (draw, place, number) asked about years that they haven't seen: nats and the chance of a wetter day for (place, year), nan where there is no year."""
    there = np.isfinite(y)
    nats, chance = score(draws, np.where(there, y, 1.0))
    return np.where(there, nats, np.nan), np.where(there, chance, np.nan)


def summed_up(nats, chance, some=slice(None)):
    """One row of a table: nats per year, and how many years in 100 pass the heights that 1 and 10 of them should."""
    n, c = nats[some], chance[some]
    seen = np.isfinite(n)
    return dict(
        years=int(seen.sum()),
        nats=float(n[seen].mean()),
        passed=[float(100 * (c[seen] < r).mean()) for r in CONFIG["rare"]],
    )


__all__ = ["Votes", "ball", "gauges", "judged", "stations", "summed_up", "votes_of"]
