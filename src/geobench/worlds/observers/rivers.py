"""The level of a river at a gauge, and when it began to rise, told from the crest that
came after."""

from __future__ import annotations

import csv
import dataclasses
import io
import itertools
import zipfile
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy.ndimage import median_filter


@dataclasses.dataclass(frozen=True)
class GaugeRecord:
    """The readings of one gauge, in order.

    Args:
        hours: When each was taken, since 1970 in UTC   [h].
        levels: The level of the water   [m].
        lowest: The least the sensor ever gave   [m].
    """

    hours: Float[np.ndarray, " time"]
    levels: Float[np.ndarray, " time"]
    lowest: float

    def since_gap(self, longest: float) -> Float[np.ndarray, " time"]:
        """The time since the last gap longer than ``longest`` ended   [h].

        The record's start counts as the end of one.

        Examples:
            >>> hours = np.array([0.0, 1.0, 9.0, 10.0])
            >>> GaugeRecord(hours, hours, 0.0).since_gap(6.0).tolist()
            [0.0, 1.0, 0.0, 1.0]
        """
        after = np.diff(self.hours, prepend=-np.inf) > longest
        ends = np.maximum.accumulate(np.where(after, self.hours, -np.inf))
        return self.hours - ends


@dataclasses.dataclass(frozen=True)
class Rises:
    """The rises of a river, one after another.

    Args:
        starts: When the water began to rise   [h].
        crests: When it stood highest   [h].
        heights: How far it rose   [m].
        longest_gaps: The longest time without a reading on the way up   [h].
    """

    starts: Float[np.ndarray, " rise"]
    crests: Float[np.ndarray, " rise"]
    heights: Float[np.ndarray, " rise"]
    longest_gaps: Float[np.ndarray, " rise"]

    def where(self, kept: Bool[np.ndarray, " rise"]) -> Rises:
        """The rises marked, in the same order."""
        columns = dataclasses.asdict(self)
        return Rises(**{name: of[kept] for name, of in columns.items()})


def read_gauge(path: str | Path, table: str, lowest_is_missing: bool) -> GaugeRecord:
    """The readings of one table of the record ``kikuletwa_levels``.

    Args:
        path: The archive.
        table: The name of the table, without its folder.
        lowest_is_missing: Whether the sensor's lowest value stands for no reading. If
            not, it is the lowest level the sensor can see.

    Raises:
        ValueError: If the archive does not hold one table of that name.
    """
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.rsplit("/", 1)[-1] == table]
        if len(names) != 1:
            raise ValueError(f"{path} holds {len(names)} tables named {table}")
        text = archive.read(names[0]).decode()
    rows = list(csv.reader(io.StringIO(text)))[1:]
    # the times end in +00:00
    times = np.array([row[0].removesuffix("+00:00") for row in rows], "datetime64[s]")
    hours = times.astype(float) / 3600.0
    levels = np.array([float(row[1]) for row in rows])
    lowest = float(np.min(levels))
    kept = levels > lowest if lowest_is_missing else np.ones(levels.size, dtype=bool)
    return GaugeRecord(hours[kept], levels[kept], lowest)


def count_jumps(
    levels: Float[np.ndarray, " time"], least: float, most_readings: int
) -> tuple[int, int]:
    """How often the level jumped from one reading to the next, and how often it soon
    fell back, as a false echo does and a flood does not.

    Args:
        levels: The readings   [m].
        least: The least height of a jump   [m].
        most_readings: How many readings a jump that fell back may last. It fell back
            once it lost half of its height.

    Examples:
        >>> count_jumps(np.array([1.0, 4.0, 1.0, 1.0, 4.0, 4.0, 4.0]), 2.0, 2)
        (2, 1)
    """
    jumps = np.flatnonzero(np.diff(levels) >= least) + 1
    halfway = (levels[jumps] + levels[jumps - 1]) / 2.0
    short = [
        bool(np.any(levels[i + 1 : i + 1 + most_readings] < half))
        for i, half in zip(jumps, halfway, strict=True)
    ]
    return jumps.size, sum(short)


def _troughs_and_crests(
    levels: Float[np.ndarray, " time"], least_rise: float, least_fall: float
) -> list[tuple[int, int]]:
    # a rise is on once the level is least_rise above the lowest since the last crest,
    # and over once it is least_fall under its highest
    found, low, high = [], 0, None
    for i, level in enumerate(levels):
        if high is None:
            if level <= levels[low]:
                low = i
            elif level - levels[low] >= least_rise:
                high = i
        elif level > levels[high]:
            high = i
        elif levels[high] - level >= least_fall:
            found.append((low, high))
            low, high = i, None
    if high is not None:
        found.append((low, high))
    return found


def find_rises(
    gauge: GaugeRecord,
    *,
    smoothed_over: int,
    least_rise: float,
    least_fall: float,
    start_share: float,
) -> Rises:
    """Every rise of the river, told from the whole record.

    A rise goes from a trough to the crest after it. It starts at the last reading
    still within ``start_share`` of the way up. This looks ahead, which no alarm can: it
    is the truth that alarms are judged by.

    Args:
        gauge: The readings.
        smoothed_over: How many readings the running median takes, so that an echo of an
            hour or two is no rise.
        least_rise: The least height of a rise   [m].
        least_fall: How far the water falls before the rise is over   [m].
        start_share: The share of the way up that a rise starts at.

    Examples:
        >>> levels = np.array([1.0, 1.0, 1.0, 1.5, 2.0, 1.2])
        >>> gauge = GaugeRecord(np.arange(6.0), levels, 1.0)
        >>> limits = {"least_rise": 0.5, "least_fall": 0.2, "start_share": 0.1}
        >>> rises = find_rises(gauge, smoothed_over=1, **limits)
        >>> rises.starts.tolist(), rises.crests.tolist(), rises.heights.tolist()
        ([2.0], [4.0], [1.0])
    """
    smooth = median_filter(gauge.levels, smoothed_over, mode="nearest")
    rows = []
    for low, high in _troughs_and_crests(smooth, least_rise, least_fall):
        height = smooth[high] - smooth[low]
        still_low = smooth[low:high] <= smooth[low] + start_share * height
        start = low + int(np.flatnonzero(still_low)[-1])
        gaps = np.diff(gauge.hours[start : high + 1])
        rows.append((gauge.hours[start], gauge.hours[high], height, np.max(gaps)))
    columns = np.array(rows, dtype=float).reshape(-1, 4).T
    return Rises(*columns)


def parts_by_rises(
    hours: Float[np.ndarray, " time"], rises: Rises, parts: int
) -> tuple[Int[np.ndarray, " time"], Int[np.ndarray, " rise"]]:
    """The record in stretches with about as many rises each.

    A cut lies midway between the crest of one rise and the start of the next.

    Returns:
        The part of each time, and the part of each rise, from 0.

    Examples:
        >>> starts = np.array([0.0, 10.0])
        >>> rises = Rises(starts, starts + 2.0, starts, starts)
        >>> of_time, of_rise = parts_by_rises(np.array([0.0, 5.0, 7.0]), rises, 2)
        >>> of_time.tolist(), of_rise.tolist()
        ([0, 0, 1], [0, 1])
    """
    groups = np.array_split(np.arange(rises.starts.size), parts)
    cuts = [
        (rises.crests[before[-1]] + rises.starts[after[0]]) / 2.0
        for before, after in itertools.pairwise(groups)
    ]
    return np.searchsorted(cuts, hours), np.searchsorted(cuts, rises.starts)
