"""Tests of `geobench.tutorials.years`."""

import numpy as np
import pandas as pd

from geobench.tutorials.years import by_date, day_after_day, shuffle_years, warming


def test_a_date_is_in_the_same_column_in_every_year():
    when = pd.date_range("2023-01-01", "2024-12-31")
    table = by_date(when.month.to_numpy() * 100 + when.day.to_numpy(), when, 2023, 2)
    assert table.shape == (2, 366)
    # 2023 has no 29 February, and every other column holds one date
    assert table[:, 59].tolist() == [0, 229]
    rest = np.delete(table, 59, 1)
    np.testing.assert_array_equal(rest[0], rest[1])


def test_warming_counts_from_the_early_years_and_smooths_over_the_last_ones():
    # twelve months a year, 0.1 degC warmer each year, with a season that cancels out
    year = np.repeat(np.arange(1850, 1951), 12)
    season = np.tile(np.sin(2 * np.pi * np.arange(12) / 12), 101)
    made = warming(
        pd.Series(year), pd.Series(0.1 * (year - 1850) + season), (1850, 1900), 4
    )
    # the mean of 1850 to 1900 is that of 1875, and four years up to 1950 are 1948.5
    np.testing.assert_allclose(made.loc[1950], 0.1 * (1948.5 - 1875))
    assert made.loc[:1852].isna().all() and made.loc[1853:].notna().all()


def test_shuffled_years_keep_the_season_and_the_blocks_but_not_the_weather():
    rng = np.random.default_rng(2)
    # 100 years of 50 dates: a year has one value, and later years are higher
    table = np.repeat(np.arange(100), 50).reshape(100, 50)
    made = shuffle_years(table, 30, rng)
    for first in (0, 30, 60, 90):
        block = np.sort(made[first : first + 30], 0)
        np.testing.assert_array_equal(block, table[first : first + 30])
    # inside a block, two dates next to each other no longer share their year
    assert (made[:, 1:] == made[:, :-1]).mean() < 0.1


def test_the_record_comes_back_day_after_day():
    when = pd.date_range("2023-01-01", "2025-12-31")
    record = np.arange(1, len(when) + 1)
    table = by_date(record, when, 2023, 3)
    np.testing.assert_array_equal(day_after_day(table, 2023), record)
