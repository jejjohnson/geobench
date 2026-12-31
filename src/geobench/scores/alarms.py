"""What alarms are worth: the events they caught, how late, and the hours they lost."""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float, Int


def match_alarms(
    hours: Float[np.ndarray, " time"],
    alarms: Bool[np.ndarray, " time"],
    starts: Float[np.ndarray, " event"],
    ends: Float[np.ndarray, " event"],
    early: float,
) -> tuple[Int[np.ndarray, " event"], Float[np.ndarray, " event"]]:
    """The alarm that caught each event, and how long after its start it came.

    It is the first one between ``early`` before the start and the end. One before the
    start is no delay.

    Args:
        hours: The time of each reading   [h].
        alarms: The readings at which an alarm was raised.
        starts: When each event began   [h].
        ends: When each was over, and an alarm too late   [h].
        early: How long before the start an alarm still counts for the event   [h].

    Returns:
        The reading of the alarm, -1 if none came, and the delay, NaN if none did   [h].

    Examples:
        >>> alarms = np.array([False, False, True, True, False])
        >>> starts, ends = np.array([1.0, 4.0]), np.array([3.0, 4.0])
        >>> caught, delays = match_alarms(np.arange(5.0), alarms, starts, ends, 0.0)
        >>> caught.tolist(), delays.tolist()
        ([2, -1], [1.0, nan])
    """
    raised = np.flatnonzero(alarms)
    caught = np.full(starts.size, -1)
    delays = np.full(starts.size, np.nan)
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        at = hours[raised]
        within = raised[(at >= start - early) & (at <= end)]
        if within.size:
            caught[i] = within[0]
            delays[i] = max(0.0, hours[within[0]] - start)
    return caught, delays


def hours_lost(
    delays: Float[np.ndarray, " event"], false: int, missed: float, false_alarm: float
) -> Float[np.ndarray, " event"]:
    """What each event cost, its share of the false alarms included   [h].

    lost_i = min(delay_i, missed) + false_alarm · false / (events)

    Args:
        delays: How late the alarm of each event came, NaN if none did   [h].
        false: How many false alarms there were.
        missed: What an event with no alarm costs, and the most a late one does   [h].
        false_alarm: What a false alarm costs   [h].

    Examples:
        >>> delays = np.array([2.0, np.nan])
        >>> hours_lost(delays, 1, missed=12.0, false_alarm=4.0).tolist()
        [4.0, 14.0]
    """
    waited = np.minimum(np.nan_to_num(delays, nan=missed), missed)
    return waited + false_alarm * false / delays.size
