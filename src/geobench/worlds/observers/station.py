"""What a weather station read each day, and the global mean temperature of each year:
the readers of two public records."""

from __future__ import annotations

import csv
import dataclasses
import datetime
import gzip
import io
import zipfile
from collections.abc import Collection
from pathlib import Path

import numpy as np
from jaxtyping import Float, Int


# The columns of a GHCN-Daily station file.
STATION, DATE, ELEMENT, VALUE, _, QUALITY = range(6)


@dataclasses.dataclass(frozen=True)
class StationRecord:
    """A station's days, every one from the first to the last, NaN where not read.

    Args:
        years: The year of each day.
        months: The month of each day, 1 to 12.
        highest: The highest temperature of the day   [°C].
        lowest: The lowest temperature of the day   [°C].
        rain: The precipitation of the day   [mm].
    """

    years: Int[np.ndarray, " time"]
    months: Int[np.ndarray, " time"]
    highest: Float[np.ndarray, " time"]
    lowest: Float[np.ndarray, " time"]
    rain: Float[np.ndarray, " time"]


def kept_rows(content: bytes, elements: Collection[str], until: datetime.date) -> bytes:
    """The rows of a gzipped GHCN-Daily station file a record is pinned on.

    NOAA adds the new days to the same file, so only the rows up to a date can be
    pinned.

    Args:
        content: The gzipped file: station, date, element, value and flags.
        elements: The elements to keep, such as ``TMAX``.
        until: The last day to keep.

    Returns:
        The kept rows, as they were written, unzipped.

    Examples:
        >>> rows = b"S,20251231,TMAX,119,,,E,\\nS,20260101,TMAX,90,,,E,\\n"
        >>> kept_rows(gzip.compress(rows), ["TMAX"], datetime.date(2025, 12, 31))
        b'S,20251231,TMAX,119,,,E,\\n'
    """
    last = until.strftime("%Y%m%d")
    kept = []
    for line in gzip.decompress(content).decode().splitlines(keepends=True):
        fields = line.split(",")
        if fields[ELEMENT] in elements and fields[DATE] <= last:
            kept.append(line)
    return "".join(kept).encode()


def read_station(path: str | Path) -> StationRecord:
    """A station's file of GHCN-Daily, the readings that failed a check left out.

    Temperatures are in tenths of a degree and precipitation in tenths of a millimetre.

    Args:
        path: The rows ``kept_rows`` kept.

    Raises:
        ValueError: If the file holds two readings of one element for one day.
    """
    readings: dict[tuple[str, int], float] = {}
    with Path(path).open(newline="") as handle:
        for row in csv.reader(handle):
            if row[QUALITY].strip():
                continue
            day = datetime.datetime.strptime(row[DATE], "%Y%m%d").toordinal()
            if (row[ELEMENT], day) in readings:
                raise ValueError(f"two readings of {row[ELEMENT]} for {row[DATE]}")
            readings[row[ELEMENT], day] = float(row[VALUE]) / 10.0
    read = [day for _, day in readings]
    days = range(min(read), max(read) + 1)
    dates = [datetime.date.fromordinal(day) for day in days]

    def series(element: str) -> Float[np.ndarray, " time"]:
        return np.array([readings.get((element, day), np.nan) for day in days])

    return StationRecord(
        np.array([date.year for date in dates]),
        np.array([date.month for date in dates]),
        series("TMAX"),
        series("TMIN"),
        series("PRCP"),
    )


def read_global_temperature(
    path: str | Path,
) -> tuple[Int[np.ndarray, " year"], Float[np.ndarray, " year"]]:
    """The global mean surface temperature of each year, from the Indicators of Global
    Climate Change's published archive.

    Args:
        path: The zip archive of one release.

    Returns:
        The years, and each one's mean above 1850-1900   [K].
    """
    member = "data/base/global_mean_temperatures/annual_averages.csv"
    with zipfile.ZipFile(path) as archive:
        (name,) = [entry for entry in archive.namelist() if entry.endswith(member)]
        text = archive.read(name).decode()
    rows = list(csv.DictReader(io.StringIO(text)))
    years = np.array([int(row["timebound_lower"]) for row in rows])
    return years, np.array([float(row["GMST"]) for row in rows])
