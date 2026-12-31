"""Daily maps on a regular grid of latitude and longitude, as an ERDDAP server sends
them: what a satellite, or the product made from several, says of the sea surface.

The files are in its ``.dods`` format and not in netCDF, since the server writes the
time of the request into a netCDF file, and the record is pinned by its sha256.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from jaxtyping import Float, Int


# 1 January 1970, as datetime.date counts days
_EPOCH = 719163
_TYPES = {"Float32": ">f4", "Float64": ">f8"}
_ARRAY = re.compile(r"(Float32|Float64) (\w+)((?:\[\w+ = \d+\])+);")


@dataclasses.dataclass(frozen=True)
class DailyMaps:
    """One map a day, or one every few days.

    Args:
        dates: The day of each map, as ``datetime.date.toordinal`` counts them   [d].
        latitudes: The rows, south to north   [° north].
        longitudes: The columns, west to east   [° east].
        values: The maps, NaN where there is no reading.
    """

    dates: Int[np.ndarray, " time"]
    latitudes: Float[np.ndarray, " y"]
    longitudes: Float[np.ndarray, " x"]
    values: Float[np.ndarray, "time y x"]

    @property
    def years(self) -> Int[np.ndarray, " time"]:
        """The calendar year of each map."""
        days = (self.dates - _EPOCH).astype("datetime64[D]")
        return days.astype("datetime64[Y]").astype(int) + 1970


def _arrays(content: bytes) -> dict[str, np.ndarray]:
    # a text header that names each array with its shape, then the arrays in that order,
    # big-endian, each behind its length written twice (8 bytes)
    header, _, body = content.partition(b"\nData:\n")
    found, start = {}, 0
    for kind, name, dims in _ARRAY.findall(header.decode("ascii")):
        shape = [int(size) for size in re.findall(r"= (\d+)", dims)]
        dtype = np.dtype(_TYPES[kind])
        count = math.prod(shape)
        # the header names the variable's own dimensions once more, as its maps
        array = np.frombuffer(body, dtype, count, start + 8)
        found[name] = array.reshape(shape).astype(float)
        start += 8 + count * dtype.itemsize
    return found


def read_daily_maps(
    paths: Iterable[str | Path],
    variable: str,
    lowest: float,
    days_apart: int | None = 1,
) -> DailyMaps:
    """The maps of several files as one record, day after day.

    Args:
        paths: Files in the ``.dods`` format (DAP 2), one variable on a grid each.
        variable: The variable's name.
        lowest: A value below this is the archive's sign for no reading.
        days_apart: How far one map is from the next: 1 unless only some were asked for.
            ``None`` for every n-th map of an archive that lacks days, whose steps
            differ.

    Raises:
        ValueError: If the files' days, put in order, are not that far apart, or their
            grids differ.
    """
    parts = [_arrays(Path(path).read_bytes()) for path in paths]
    parts.sort(key=lambda part: part["time"][0])
    first = parts[0]
    for part in parts:
        for name in ("latitude", "longitude"):
            if not np.array_equal(part[name], first[name]):
                raise ValueError(f"the files do not share one {name}")
    # seconds since 1970
    seconds = np.concatenate([part["time"] for part in parts])
    dates = np.floor(seconds / 86400.0).astype(int) + _EPOCH
    steps = np.diff(dates)
    uneven = steps < 1 if days_apart is None else steps != days_apart
    if np.any(uneven):
        raise ValueError("a day is missing, or there twice")
    rows, columns = np.argsort(first["latitude"]), np.argsort(first["longitude"])
    size = (-1, rows.size, columns.size)
    values = np.concatenate([part[variable].reshape(size) for part in parts])
    values = values[:, rows][:, :, columns]
    return DailyMaps(
        dates,
        first["latitude"][rows],
        first["longitude"][columns],
        np.where(values < lowest, np.nan, values),
    )
