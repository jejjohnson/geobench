"""What a weather station read each day, the ten-year means of a network of them, and
the global mean temperature of each year: the readers of public records."""

from __future__ import annotations

import csv
import dataclasses
import datetime
import gzip
import io
import zipfile
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float, Int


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


@dataclasses.dataclass(frozen=True)
class StationNetwork:
    """What a network of stations read over some years, one mean per station.

    Args:
        names: The identifier of each station.
        positions: East and north on a flat map of the country   [km].
        heights: Above the sea   [m].
        highest: The mean of the daily highs   [°C].
        yearly_rain: The mean precipitation of a year, NaN where too few days were
            read   [mm].
    """

    names: tuple[str, ...]
    positions: Float[np.ndarray, "station coord"]
    heights: Float[np.ndarray, " station"]
    highest: Float[np.ndarray, " station"]
    yearly_rain: Float[np.ndarray, " station"]

    def where(self, keep: Bool[np.ndarray, " station"]) -> StationNetwork:
        """The network of the stations to keep."""
        return StationNetwork(
            tuple(name for name, kept in zip(self.names, keep, strict=True) if kept),
            self.positions[keep],
            self.heights[keep],
            self.highest[keep],
            self.yearly_rain[keep],
        )


def kept_rows(
    content: bytes,
    elements: Collection[str],
    until: datetime.date,
    since: datetime.date = datetime.date.min,
) -> bytes:
    """The rows of a gzipped GHCN-Daily station file a record is pinned on.

    NOAA adds the new days to the same file, so only the rows up to a date can be
    pinned.

    Args:
        content: The gzipped file: station, date, element, value and flags.
        elements: The elements to keep, such as ``TMAX``.
        until: The last day to keep.
        since: The first day to keep.

    Returns:
        The kept rows, as they were written, unzipped.

    Examples:
        >>> rows = b"S,20251231,TMAX,119,,,E,\\nS,20260101,TMAX,90,,,E,\\n"
        >>> kept_rows(gzip.compress(rows), ["TMAX"], datetime.date(2025, 12, 31))
        b'S,20251231,TMAX,119,,,E,\\n'
    """
    # isoformat pads the year 1 with zeros, which strftime does not on every platform
    first, last = (day.isoformat().replace("-", "") for day in (since, until))
    kept = []
    for line in gzip.decompress(content).decode().splitlines(keepends=True):
        fields = line.split(",")
        if fields[ELEMENT] in elements and first <= fields[DATE] <= last:
            kept.append(line)
    return "".join(kept).encode()


def kept_stations(content: bytes, stations: Collection[str]) -> bytes:
    """The rows of GHCN-Daily's station list that are of the given stations.

    Examples:
        >>> rows = b"AAAAAAAAAAA  40.0\\nBBBBBBBBBBB  41.0\\n"
        >>> kept_stations(rows, ["BBBBBBBBBBB"])
        b'BBBBBBBBBBB  41.0\\n'
    """
    chosen = set(stations)
    lines = content.decode().splitlines(keepends=True)
    return "".join(line for line in lines if line[:11] in chosen).encode()


def rows_with_true_dates(path: str | Path) -> Iterator[list[str]]:
    """The rows of a GHCN-Daily station file, swapped days and months put right.

    Some stations have a year in which every reading dated January to June falls on the
    days 1 to 12. Those dates are year-day-month: 2019-02-05 is 2 May. A station and an
    element are taken to be so when each of the six months has a reading and none is
    after day 12. A reading whose true date already has one is a second copy, and is
    dropped. A quality flag stays with its reading.

    The file is read twice, and never held whole.

    Args:
        path: Station, date, element, value and flags, of any number of stations.

    Yields:
        Each row in the file's order, with its true date.
    """

    def rows() -> Iterator[list[str]]:
        with Path(path).open(newline="") as handle:
            yield from csv.reader(handle)

    # by station, element and year: the months of January to June with a reading up to
    # day 12, and the years with a later one, whose dates are right
    months: dict[tuple[str, str, str], set[str]] = {}
    right: set[tuple[str, str, str]] = set()
    # the readings a swapped date of July to December could be a copy of
    taken: set[tuple[str, str, str]] = set()
    for row in rows():
        date = row[DATE]
        month, day = date[4:6], date[6:]
        if month > "06":
            if day <= "06":
                taken.add((row[STATION], row[ELEMENT], date))
        elif day > "12":
            right.add((row[STATION], row[ELEMENT], date[:4]))
        else:
            key = (row[STATION], row[ELEMENT], date[:4])
            months.setdefault(key, set()).add(month)
    swapped = {
        key for key, read in months.items() if len(read) == 6 and key not in right
    }

    for row in rows():
        date = row[DATE]
        if date[4:6] <= "06" and (row[STATION], row[ELEMENT], date[:4]) in swapped:
            row[DATE] = date[:4] + date[6:] + date[4:6]
            if (row[STATION], row[ELEMENT], row[DATE]) in taken:
                continue
        yield row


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


def read_locations(
    path: str | Path,
) -> dict[str, tuple[float, float, float]]:
    """The latitude, longitude   [degree] and height   [m] of each station, from rows of
    GHCN-Daily's station list, which has fixed columns."""
    lines = Path(path).read_text().splitlines()
    return {
        line[:11]: (float(line[12:20]), float(line[21:30]), float(line[31:37]))
        for line in lines
    }


def flat_map(
    latitudes: Float[np.ndarray, " station"],
    longitudes: Float[np.ndarray, " station"],
    centre_latitude: float | Float[np.ndarray, " station"],
) -> Float[np.ndarray, "station coord"]:
    """x = R cos φ₀ λ, y = R φ: a map with true distances along one parallel.

    Args:
        latitudes: φ   [degree].
        longitudes: λ   [degree].
        centre_latitude: φ₀, one for all or one for each   [degree].

    Returns:
        East and north   [km].

    Examples:
        >>> flat_map(np.array([0.0]), np.array([1.0]), 60.0).round(1).tolist()
        [[55.6, 0.0]]
    """
    earth_radius = 6371.0
    east = np.cos(np.radians(centre_latitude)) * np.radians(longitudes)
    return earth_radius * np.column_stack([east, np.radians(latitudes)])


def read_network(
    readings: str | Path,
    locations: str | Path,
    *,
    days_share: float,
    centre_latitude: float | Float[np.ndarray, " station"],
    west_not_east: Collection[str] = (),
) -> StationNetwork:
    """The ten-year means of a network, the readings that failed a check left out.

    A mean is of the twelve calendar months' means, so that a station that missed some
    weeks of one season is not tilted by them. Dates with day and month swapped are put
    right first (``rows_with_true_dates``).

    Args:
        readings: The rows of every station that ``kept_rows`` kept, in one file.
        locations: The rows of the station list.
        days_share: The share of the days a mean needs, or it is NaN, as it is when a
            calendar month has no reading.
        centre_latitude: Where the flat map has true distances   [degree].
        west_not_east: Stations whose longitude lost its minus sign in the list.

    Raises:
        ValueError: If a station has too few daily highs.
    """
    # the readings of (station, element) by calendar month
    months: dict[tuple[str, str], list[list[float]]] = {}
    days: set[str] = set()
    for row in rows_with_true_dates(readings):
        days.add(row[DATE])
        if row[QUALITY].strip():
            continue
        by_month = months.setdefault(
            (row[STATION], row[ELEMENT]), [[] for _ in range(12)]
        )
        by_month[int(row[DATE][4:6]) - 1].append(float(row[VALUE]) / 10.0)

    def mean(name: str, element: str) -> float:
        by_month = months.get((name, element), [[]])
        enough = sum(map(len, by_month)) >= days_share * len(days)
        # a month with no reading at all would tilt the mean, however many days are left
        if not enough or not all(by_month):
            return np.nan
        return float(np.mean([np.mean(month) for month in by_month]))

    places: Mapping[str, tuple[float, float, float]] = read_locations(locations)
    names = tuple(sorted(places))
    latitudes, longitudes, heights = np.array([places[name] for name in names]).T
    wrong = np.isin(names, list(west_not_east))
    longitudes = np.where(wrong, -longitudes, longitudes)
    highest = np.array([mean(name, "TMAX") for name in names])
    if np.isnan(highest).any():
        raise ValueError("a station has too few daily highs for its mean")
    return StationNetwork(
        names,
        flat_map(latitudes, longitudes, centre_latitude),
        heights,
        highest,
        365.25 * np.array([mean(name, "PRCP") for name in names]),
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
