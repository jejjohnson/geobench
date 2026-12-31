"""Steps on a record of maps, one row per day and one column per cell: its season, a
line in time across its gaps, and how steep each map is, written in NumPy."""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float, Int


def _harmonics(
    dates: Float[np.ndarray, " time"] | Int[np.ndarray, " time"], count: int
) -> Float[np.ndarray, "time term"]:
    # 1, then cos and sin of each multiple of the year
    phase = 2.0 * np.pi * dates / 365.2425
    waves = [wave(k * phase) for k in range(1, count + 1) for wave in (np.cos, np.sin)]
    return np.column_stack([np.ones(dates.size), *waves])


def seasonal_cycle(
    dates: Int[np.ndarray, " time"],
    values: Float[np.ndarray, "time cell"],
    at: Float[np.ndarray, " day"] | Int[np.ndarray, " day"],
    harmonics: int,
) -> Float[np.ndarray, "day cell"]:
    """x̄(t) = a₀ + Σ_k (a_k cos 2πkt/Y + b_k sin 2πkt/Y), fitted to each cell.

    Args:
        dates: The day of each map   [d].
        values: The maps the cycle is fitted to, by least squares.
        at: The days to give the cycle on   [d].
        harmonics: How many multiples of the year to fit.

    Examples:
        >>> days = np.arange(1000)
        >>> wave = 3.0 + np.cos(2 * np.pi * days / 365.2425)[:, None]
        >>> bool(np.allclose(seasonal_cycle(days, wave, days, 1), wave))
        True
    """
    fitted, *_ = np.linalg.lstsq(_harmonics(dates, harmonics), values, rcond=None)
    return _harmonics(at, harmonics) @ fitted


def line_in_time(
    values: Float[np.ndarray, "time cell"], observed: Bool[np.ndarray, "time cell"]
) -> Float[np.ndarray, "time cell"]:
    """Linear interpolation across the gaps of each cell, the end values held.

    A cell that was never observed stays NaN.

    Examples:
        >>> values = np.array([[1.0], [9.0], [3.0], [9.0]])
        >>> seen = np.array([[True], [False], [True], [False]])
        >>> line_in_time(values, seen).ravel().tolist()
        [1.0, 2.0, 3.0, 3.0]
    """
    days = np.arange(values.shape[0], dtype=float)
    filled = np.where(observed, values, np.nan)
    for cell in np.flatnonzero(observed.any(axis=0)):
        seen = observed[:, cell]
        filled[:, cell] = np.interp(days, days[seen], values[seen, cell])
    return filled


def without_gaps(maps: Float[np.ndarray, "time y x"]) -> Float[np.ndarray, "time y x"]:
    """Maps whose few missing values are filled by a line in time, cell by cell.

    Examples:
        >>> without_gaps(np.array([[[1.0]], [[np.nan]], [[3.0]]])).ravel().tolist()
        [1.0, 2.0, 3.0]
    """
    flat = maps.reshape(len(maps), -1)
    return line_in_time(flat, np.isfinite(flat)).reshape(maps.shape)


def gap_lengths(
    observed: Bool[np.ndarray, "time cell"],
) -> Int[np.ndarray, "time cell"]:
    """How many days in a row each hidden cell stays hidden, 0 where it is observed.

    Examples:
        >>> seen = np.array([[True], [False], [False], [True], [False]])
        >>> gap_lengths(seen).ravel().tolist()
        [0, 2, 2, 0, 1]
    """
    since, until = np.zeros(observed.shape, int), np.zeros(observed.shape, int)
    days = observed.shape[0]
    for day in range(days):
        before = since[day - 1] if day else 0
        since[day] = np.where(observed[day], 0, before + 1)
        after = until[days - day] if day else 0
        until[days - 1 - day] = np.where(observed[days - 1 - day], 0, after + 1)
    return np.where(observed, 0, since + until - 1)


def steepness(
    maps: Float[np.ndarray, "time y x"],
    latitudes: Float[np.ndarray, " y"],
    longitudes: Float[np.ndarray, " x"],
) -> Float[np.ndarray, "time y x"]:
    """|∇T| of each map, by centred differences   [value / 100 km].

    Examples:
        >>> latitudes, longitudes = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])
        >>> field = np.broadcast_to(latitudes[:, None], (1, 3, 3))
        >>> steepness(field, latitudes, longitudes).round(2).tolist()[0][0]
        [0.9, 0.9, 0.9]
    """
    # a degree of latitude, in units of 100 km
    degree = 1.11195
    north = np.gradient(maps, latitudes * degree, axis=1)
    east = np.gradient(maps, longitudes * degree, axis=2)
    east = east / np.cos(np.deg2rad(latitudes))[:, None]
    return np.hypot(north, east)


def surrounded(
    hidden: Bool[np.ndarray, "time y x"],
) -> Bool[np.ndarray, "time y x"]:
    """The hidden cells whose four neighbours are hidden too.

    A slope there is the fill's own, and not the step at the edge of a cloud.

    Examples:
        >>> hidden = np.ones((1, 3, 3), bool)
        >>> surrounded(hidden)[0].astype(int).tolist()
        [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
    """
    inside = np.zeros_like(hidden)
    inside[:, 1:-1, 1:-1] = (
        hidden[:, 1:-1, 1:-1]
        & hidden[:, :-2, 1:-1]
        & hidden[:, 2:, 1:-1]
        & hidden[:, 1:-1, :-2]
        & hidden[:, 1:-1, 2:]
    )
    return inside


def steepest(
    slopes: Float[np.ndarray, "time cell"], share: float
) -> Bool[np.ndarray, "time cell"]:
    """|∇T| ≥ Q₁₋ₛ(|∇T|): the steepest share s of all cells and days.

    Examples:
        >>> steepest(np.arange(4.0)[:, None], 0.25).ravel().tolist()
        [False, False, False, True]
    """
    return slopes >= np.quantile(slopes, 1.0 - share)


def slope_kept(
    estimate: Float[np.ndarray, "time y x"],
    true_slopes: Float[np.ndarray, "time y x"],
    cells: Bool[np.ndarray, "time y x"],
    latitudes: Float[np.ndarray, " y"],
    longitudes: Float[np.ndarray, " x"],
) -> float:
    """r = Σ|∇T̂| / Σ|∇T| over the cells: 1 keeps the slope, less is a blurred map.

    Args:
        estimate: T̂. A cell with no slope in it is left out.
        true_slopes: |∇T|, as ``steepness`` gives it.
        cells: Where to compare.

    Examples:
        >>> axis = np.arange(3.0)
        >>> plane = np.broadcast_to(axis[:, None], (1, 3, 3))
        >>> true = steepness(plane, axis, axis)
        >>> round(slope_kept(0.5 * plane, true, true > 0, axis, axis), 6)
        0.5
    """
    found = steepness(estimate, latitudes, longitudes)
    usable = cells & np.isfinite(found)
    return float(found[usable].sum() / true_slopes[usable].sum())


def monthly_departures(
    values: Float[np.ndarray, "time index"],
    months: Int[np.ndarray, " time"],
    learned: Bool[np.ndarray, " time"],
) -> Float[np.ndarray, "time index"]:
    """Each value less the mean of its calendar month over the learned months.

    Examples:
        >>> values = np.array([[1.0], [5.0], [3.0], [6.0]])
        >>> learned = np.array([True, True, True, False])
        >>> months = np.array([1, 2, 1, 2])
        >>> monthly_departures(values, months, learned)[:, 0].tolist()
        [-1.0, 0.0, 1.0, 1.0]
    """
    departures = np.empty_like(values)
    for month in np.unique(months):
        of_month = months == month
        mean = np.mean(values[of_month & learned], axis=0)
        departures[of_month] = values[of_month] - mean
    return departures
