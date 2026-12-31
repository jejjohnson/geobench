"""Alarms raised while a series is read: a sum of departures that passes a limit, written
in NumPy as the knowledge base's notation states it, and a fixed level that is
crossed."""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float


def previous_median(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    window: float,
    at_least: int,
) -> Float[np.ndarray, " time"]:
    """The median of the values read in the ``window`` before each time.

    The value of the time itself is left out. NaN where fewer than ``at_least`` were
    read.

    Examples:
        >>> times, values = np.arange(4.0), np.array([1.0, 3.0, 5.0, 100.0])
        >>> previous_median(times, values, window=2.0, at_least=2).tolist()
        [nan, nan, 2.0, 4.0]
    """
    first = np.searchsorted(times, times - window)
    medians = np.full(times.size, np.nan)
    for i, start in enumerate(first):
        if i - start >= at_least:
            medians[i] = np.median(values[start:i])
    return medians


def cusum_change_point(
    times: Float[np.ndarray, " time"],
    standardised: Float[np.ndarray, " time"],
    slack: float,
    limit: float,
    rest: float,
) -> Bool[np.ndarray, " time"]:
    """The times at which the sum of departures passes the limit.

    z_t = (x_t − μ₀) / σ₀;  S_t = max(0, S_{t−1} + z_t − k);  alarm_t = [S_t > h]

    The knowledge base states the first alarm. For a record with many changes, the sum
    starts again from nothing after an alarm, once the ``rest`` is over.

    Args:
        times: t, in order.
        standardised: z, the departure from the usual value in usual spreads. The sum
            keeps still where it is NaN.
        slack: k.
        limit: h.
        rest: How long nothing is summed after an alarm, in the unit of the times.

    Examples:
        >>> z = np.array([0.0, 2.0, 2.0, 2.0, 2.0, 2.0])
        >>> cusum_change_point(np.arange(6.0), z, 0.5, 2.0, rest=0.0).tolist()
        [False, False, True, False, True, False]
    """
    alarms = np.zeros(times.size, dtype=bool)
    total, silent_until = 0.0, -np.inf
    gains = np.nan_to_num(standardised - slack)
    # plain floats, which a loop runs through several times as fast
    pairs = zip(times.tolist(), gains.tolist(), strict=True)
    for i, (time, gain) in enumerate(pairs):
        if time < silent_until:
            continue
        # S_t = max(0, S_{t−1} + z_t − k)
        total = max(0.0, total + gain)
        if total > limit:
            alarms[i] = True
            total, silent_until = 0.0, time + rest
    return alarms


def level_crossings(
    times: Float[np.ndarray, " time"],
    values: Float[np.ndarray, " time"],
    level: float,
    rest: float,
) -> Bool[np.ndarray, " time"]:
    """The times at which the values come to lie above a level, having been under it.

    A crossing within the ``rest`` after an alarm raises none.

    Examples:
        >>> values = np.array([0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0])
        >>> level_crossings(np.arange(7.0), values, 1.0, rest=4.0).tolist()
        [False, True, False, False, False, False, True]
    """
    above = values > level
    crossed = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    alarms = np.zeros(times.size, dtype=bool)
    silent_until = -np.inf
    for i in crossed:
        if times[i] >= silent_until:
            alarms[i] = True
            silent_until = times[i] + rest
    return alarms
