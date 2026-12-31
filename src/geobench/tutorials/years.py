"""A daily record as a table of years by dates, and the same without its weather."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from jaxtyping import Shaped


def by_date(
    values: Shaped[np.ndarray, " day"], when: pd.DatetimeIndex, first: int, years: int
) -> Shaped[np.ndarray, "year 366"]:
    """A row for each year and a column for each date, where 29 February has its own.

    Args:
        values: The record.
        when: The day of each value.
        first: The first year of the table.
        years: How many years it has.

    Returns:
        The table, with zero (or ``False``) where the record has no day.

    Examples:
        >>> when = pd.to_datetime(["2023-03-01", "2024-02-29", "2024-03-01"])
        >>> by_date(np.array([1, 2, 3]), when, 2023, 2)[:, 59:61]
        array([[0, 1],
               [2, 3]])
    """
    # 2024 is a leap year, so the same date is the same column in every year
    date = pd.to_datetime("2024-" + when.strftime("%m-%d")).dayofyear - 1
    table = np.zeros((years, 366), values.dtype)
    table[when.year - first, date] = values
    return table


def day_after_day(
    table: Shaped[np.ndarray, "year 366"], first: int
) -> Shaped[np.ndarray, " day"]:
    """The table as one record again, without the 29 February of short years.

    Args:
        table: A row for each year and a column for each date, as `by_date` makes it.
        first: The first year of the table.

    Examples:
        >>> day_after_day(np.zeros((2, 366)), 2023).size
        731
    """
    leap = pd.to_datetime([f"{first + i}-01-01" for i in range(len(table))])
    real = np.ones(table.shape, bool)
    real[~leap.is_leap_year, 59] = False
    return table[real]


def warming(
    year: pd.Series, anomaly: pd.Series, before: tuple[int, int], smooth: int
) -> pd.Series:
    """How much warmer the globe was in each year than in the years ``before``.

    Args:
        year: The year of each value.
        anomaly: The temperature of the globe, as an anomaly   [°C].
        before: The first and the last year that the warming is counted from.
        smooth: The warming of a year is the mean of so many years, up to it.

    Returns:
        The warming with the years as its index, without a value at the start, where
        fewer than ``smooth`` years are known.

    Examples:
        >>> year = pd.Series([1900, 1900, 1901, 1902])
        >>> warming(year, pd.Series([0.0, 2.0, 2.0, 4.0]), (1900, 1900), 2).tolist()
        [nan, 0.5, 2.0]
    """
    yearly = anomaly.groupby(year).mean()
    yearly = yearly - yearly.loc[before[0] : before[1]].mean()
    return yearly.rolling(smooth).mean()


def shuffle_years(
    table: Shaped[np.ndarray, "year date"], together: int, rng: np.random.Generator
) -> Shaped[np.ndarray, "year date"]:
    """A record without its weather: every date takes its value from another year.

    The season stays, and so does a slow change, since the years only swap inside blocks
    of ``together`` years in a row. What one day says about the next one is gone.

    Args:
        table: The record, a row for each year and a column for each date.
        together: How many years a block has; the last one can have fewer.
        rng: Where the order comes from.

    Examples:
        >>> table = np.arange(6).reshape(3, 2)
        >>> made = shuffle_years(table, 3, np.random.default_rng(0))
        >>> sorted(made[:, 0].tolist()), sorted(made[:, 1].tolist())
        ([0, 2, 4], [1, 3, 5])
    """
    years, dates = table.shape
    order = np.concatenate(
        [
            first + rng.random((min(together, years - first), dates)).argsort(0)
            for first in range(0, years, together)
        ]
    )
    return np.take_along_axis(table, order, 0)
