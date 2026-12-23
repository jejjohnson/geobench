"""What the seabed cable across the Florida Straits read: one transport a day."""

from __future__ import annotations

import datetime
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from jaxtyping import Float, Shaped


def read_dated_transport(
    paths: Iterable[str | Path],
) -> tuple[Shaped[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """NOAA's yearly files as one series with every day in it.

    A file has comment lines that start with ``%``, then year, month, day, transport
    and, since 2000, a flag (0 good, 1 estimated without the usual filter, 2 no data).
    Flags 0 and 1 are kept.

    Args:
        paths: The yearly files, in any order.

    Returns:
        The date of every day from the first reading to the last, and the transport, NaN
        where there is none   [Sv].

    Raises:
        ValueError: If the files hold no reading, or two for one day.
    """
    readings: dict[int, float] = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("%"):
                continue
            year, month, day, transport = line.split()[:4]
            date = datetime.date(int(year), int(month), int(day)).toordinal()
            if date in readings:
                raise ValueError(f"two readings for {year}-{month}-{day}")
            readings[date] = float(transport)
    read = [date for date, value in readings.items() if np.isfinite(value)]
    if not read:
        raise ValueError("no readings in these files")
    dates = np.arange(min(read), max(read) + 1)
    values = np.array([readings.get(int(date), np.nan) for date in dates])
    # ordinal 719163 is 1 January 1970
    return (dates - 719163).astype("datetime64[D]"), values


def read_cable_transport(
    paths: Iterable[str | Path],
) -> tuple[Float[np.ndarray, " time"], Float[np.ndarray, " time"]]:
    """The series of ``read_dated_transport``, its days counted from the first   [d]."""
    dates, values = read_dated_transport(paths)
    return (dates - dates[0]).astype(float), values
