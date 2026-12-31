"""The rain of a season in Iberia, and the indices over the same months: the data of tutorials 7.2, 7.3 and 7.5."""

import numpy as np
import pandas as pd
from maps import HERE, by_month

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def daily():
    """The rain of each day, mm: (day, cell), and the days."""
    kept = np.load(HERE / "data/rain.npz")
    return kept["rain"] / 10.0, pd.DatetimeIndex(kept["time"])


def season_of(when, months):
    """The year that the season of each day or month ends in, and whether it is in the season. A winter from December to February has the year of its January."""
    month, year = np.asarray(when.month), np.asarray(when.year)
    ends = months[-1]
    return year + (month > ends) * (months[0] > ends), np.isin(month, months)


def wettest(rain, when, months, years, run=CONFIG["run"]):
    """The most rain in so many days in a row that all lie in the season, mm: (year, cell)."""
    year, inside = season_of(when, months)
    total = np.cumsum(np.r_[np.zeros((1, rain.shape[1])), rain], 0)
    total = total[run:] - total[:-run]
    # the first and the last day of a run belong to the same season
    whole = (
        inside[run - 1 :]
        & inside[: len(rain) - run + 1]
        & (year[run - 1 :] == year[: len(rain) - run + 1])
    )
    return np.array([total[whole & (year[run - 1 :] == y)].max(0) for y in years])


def whole_season(rain, when, months, years):
    """All the rain of each season, mm: (year, cell)."""
    year, inside = season_of(when, months)
    return np.array([rain[inside & (year == y)].sum(0) for y in years])


def index_in(name, months, years):
    """The mean of an index over the months of each season."""
    column = by_month("indices")[name]
    year, inside = season_of(column.index, months)
    return column[inside].groupby(year[inside]).mean().loc[years].to_numpy()


def lagged(index, end, lags, years, mean):
    """The mean of an index over so many months up to the month `end` of each year, and up to `lags` months before: (year, lag). NaN before the record begins."""
    smooth = index.rolling(mean).mean()
    months = [pd.Period(year=int(y), month=end, freq="M") for y in years]
    return np.array(
        [[smooth.get(m - int(lag), np.nan) for lag in lags] for m in months]
    )
