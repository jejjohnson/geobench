"""The data of chapter 7: the heat and the rain of Iberia in 997 cells, the warming of the globe, and the indices."""

from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
HEAT = HERE.parent / "xev-iberia-space-maxima/data/days.npz"
CONFIG = read_settings(__file__)
FIRST, LAST = CONFIG["years"]
YEARS = np.arange(FIRST, LAST + 1)


def cells():
    """The latitude and the longitude of the middle of each cell, degrees."""
    kept = np.load(HEAT)
    return kept["latitude"], kept["longitude"]


def cell_of(place):
    """The number of the cell that a place of the settings is in."""
    lat, lon = cells()
    north, east = CONFIG["places"][place]
    return int(((lat - north) ** 2 + (lon - east) ** 2).argmin())


def heat():
    """The highest temperature of each day, °C: (day, cell), and the days."""
    kept = np.load(HEAT)
    return kept["highest"] / 100.0, pd.DatetimeIndex(kept["time"])


def hottest(days, when):
    """The hottest day of each year: (year, cell)."""
    year = when.year.to_numpy()
    return np.array([days[year == y].max(0) for y in YEARS])


def by_month(name):
    """A monthly table of `data/`, with its months as the index."""
    table = pd.read_csv(HERE / f"data/{name}.csv", index_col="month")
    table.index = pd.PeriodIndex(table.index, freq="M")
    return table


def warming(smooth=CONFIG["smooth"]):
    """How much warmer the globe was in each year than in 1850 to 1900, °C, a mean over the last `smooth` years."""
    globe = by_month("globe").anomaly
    yearly = globe.groupby(globe.index.year).mean()
    first, last = CONFIG["before"]
    yearly = yearly - yearly.loc[first:last].mean()
    return yearly.rolling(smooth).mean().loc[FIRST:LAST].to_numpy()
