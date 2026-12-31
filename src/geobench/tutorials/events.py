"""The peak of each event in a daily record, and the day it came."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from jaxtyping import Float, Int


def peak_days(
    values: Float[np.ndarray, " day"], line: float, last: Int[np.ndarray, " event"]
) -> Int[np.ndarray, " event"]:
    """The place of the highest day of each event.

    Declustering by runs, such as ``pyrox_xtreme.extraction.decluster_runs``, puts the
    peak of an event on its last day. The figures need the day of the peak itself.

    Args:
        values: The record, without gaps.
        line: The days above it belong to events.
        last: The place of the last day above the line of each event, in order.

    Examples:
        >>> rain = np.array([0.0, 9.0, 6.0, 0.0, 0.0, 7.0])
        >>> peak_days(rain, 5.0, np.array([2, 5])).tolist()
        [1, 5]
    """
    above = np.flatnonzero(values > line)
    events = np.split(above, np.searchsorted(above, last[:-1], side="right"))
    return np.array([days[values[days].argmax()] for days in events], dtype=int)
