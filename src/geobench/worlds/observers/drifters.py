"""Buoys that drift with the surface current, from NOAA's Global Drifter Program: a fix
every six hours, and whether the buoy still had its drogue, the sail at 15 m depth that
holds it in the water and out of the wind."""

from __future__ import annotations

import csv
import dataclasses
import datetime
import io
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from jaxtyping import Bool, Float, Int

from geobench.worlds.observers.station import flat_map


_EPOCH = datetime.date(1970, 1, 1).toordinal()


@dataclasses.dataclass(frozen=True)
class Drift:
    """The mean current each buoy met over one interval, and where and when it was.

    Args:
        buoys: The buoy's number.
        dates: The day, as ``datetime.date.toordinal`` counts them   [d].
        latitudes: The mean of the two ends   [° north].
        longitudes: The mean of the two ends   [° east].
        currents: Eastward and northward, the distance made good over the time   [m/s].
        drogued: Whether the drogue was on throughout.
    """

    buoys: Int[np.ndarray, " case"]
    dates: Int[np.ndarray, " case"]
    latitudes: Float[np.ndarray, " case"]
    longitudes: Float[np.ndarray, " case"]
    currents: Float[np.ndarray, "case component"]
    drogued: Bool[np.ndarray, " case"]

    def where(self, kept: Bool[np.ndarray, " case"]) -> Drift:
        """The cases marked, in the same order."""
        columns = dataclasses.asdict(self)
        return Drift(**{name: of[kept] for name, of in columns.items()})


def kept_fixes(
    download: Callable[[str], bytes],
    store: str,
    chunks: Sequence[int],
    box: dict[str, Sequence[float]],
    days: Sequence[str],
) -> bytes:
    """The fixes of a Zarr store of drifters that lie in a box, as comma-separated text.

    The store holds one long column per variable, buoy after buoy, cut into chunks; only
    the chunks named are read. Needs numcodecs, which only the pixi environment
    ``records`` has.

    Args:
        download: Gives the content at an address.
        store: The address of the store (Zarr format 2).
        chunks: Which chunks of the positions to read.
        box: The lowest and the highest ``lat`` and ``lon`` to keep   [°].
        days: The first day to keep and the first one not to.
    """
    import numcodecs

    names = ("rowsize", "id", "time", "lat", "lon", "drogue_status")
    arrays = {n: json.loads(download(f"{store}/{n}/.zarray")) for n in names}
    lengths = {name: array["chunks"][0] for name, array in arrays.items()}

    def chunk(name: str, number: int) -> np.ndarray:
        array = arrays[name]
        content = download(f"{store}/{name}/{number}")
        codec = numcodecs.get_codec(array["compressor"])
        return np.frombuffer(codec.decode(content), array["dtype"])

    # which rows belong to which buoy
    ends = np.cumsum(chunk("rowsize", 0))
    buoys = chunk("id", 0)
    since, until = (np.datetime64(day, "s").astype(float) for day in days)
    size = lengths["lat"]

    def rows(number: int) -> list[tuple]:
        times, latitudes, longitudes = (
            chunk(name, number) for name in ("time", "lat", "lon")
        )
        kept = np.flatnonzero(
            (times >= since)
            & (times < until)
            & (latitudes >= box["lat"][0])
            & (latitudes <= box["lat"][1])
            & (longitudes >= box["lon"][0])
            & (longitudes <= box["lon"][1])
        )
        row = kept + number * size
        # the drogue's column is cut into longer chunks
        long = lengths["drogue_status"]
        drogued = np.zeros(row.size, int)
        for part in np.unique(row // long):
            of_part = row // long == part
            drogued[of_part] = chunk("drogue_status", int(part))[row[of_part] % long]
        whose = buoys[np.searchsorted(ends, row, side="right")]
        return [
            (int(b), int(t), f"{y:.5f}", f"{x:.5f}", int(d))
            for b, t, y, x, d in zip(
                whose,
                times[kept],
                latitudes[kept],
                longitudes[kept],
                drogued,
                strict=True,
            )
        ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        found = [row for part in pool.map(rows, chunks) for row in part]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["buoy", "seconds", "latitude", "longitude", "drogued"])
    writer.writerows(sorted(found))
    return out.getvalue().encode()


def read_drift(path: str | Path, hours: int) -> Drift:
    """The mean current over each interval of a table of ``kept_fixes``.

    An interval starts at a multiple of its length since midnight, and counts only when
    the buoy has a fix at both of its ends. The distance between them, over a day, has
    most of the tides and of the turning the wind sets off taken out.

    Args:
        path: The table.
        hours: The length of an interval, a divisor of 24 and a multiple of the 6 hours
            between fixes   [h].
    """
    with Path(path).open(newline="") as file:
        rows = list(csv.DictReader(file))
    buoys = np.array([int(row["buoy"]) for row in rows])
    seconds = np.array([int(row["seconds"]) for row in rows])
    latitudes = np.array([float(row["latitude"]) for row in rows])
    longitudes = np.array([float(row["longitude"]) for row in rows])
    drogued = np.array([row["drogued"] == "1" for row in rows])
    length = hours * 3600
    # by time and not by row, since a fix between the two ends may be missing
    at = {fix: row for row, fix in enumerate(zip(buoys, seconds, strict=True))}
    pairs = [
        (row, at[buoy, start + length])
        for (buoy, start), row in at.items()
        if start % length == 0 and (buoy, start + length) in at
    ]
    first, last = np.array(pairs, int).reshape(-1, 2).T
    middle = 0.5 * (latitudes[first] + latitudes[last])
    # kilometres made good, eastward and northward
    made_good = flat_map(
        latitudes[last] - latitudes[first], longitudes[last] - longitudes[first], middle
    )
    return Drift(
        buoys=buoys[first],
        dates=seconds[first] // 86400 + _EPOCH,
        latitudes=middle,
        longitudes=0.5 * (longitudes[first] + longitudes[last]),
        currents=1e3 * made_good / length,
        drogued=drogued[first] & drogued[last],
    )
