"""Sea level along the passes of real altimeters, from the files of DUACS."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float


#: Two samples further apart belong to two passes: a satellite samples once a second.
MAX_GAP = np.timedelta64(4, "s")


def in_box(lon: Any, lat: Any, box: Mapping[str, Sequence[float]]) -> Any:
    """Whether places are in a box, whose bounds of `lon` and `lat` are in it too.

    The longitudes [degrees] have to be in the turn of the box.
    """
    (west, east), (south, north) = box["lon"], box["lat"]
    return (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)


def _turned(lon: np.ndarray, west: float) -> np.ndarray:
    # the longitudes in the turn that starts at the west of a box
    return (lon - west) % 360 + west


def track_in_box(track: xr.Dataset, box: Mapping[str, Sequence[float]]) -> xr.Dataset:
    """The samples of a file of DUACS that lie in a box, as the file has them.

    Args:
        track: Variables over `time`, with `longitude` and `latitude` [degrees], in any
            turn.
        box: The bounds of `lon` and `lat` [degrees], both included.
    """
    lon = _turned(track["longitude"].values, box["lon"][0])
    inside = in_box(lon, track["latitude"].values, box)
    return track.isel(time=np.flatnonzero(inside))


def published_level(maps: xr.Dataset, box: Mapping[str, Sequence[float]]) -> xr.Dataset:
    """The maps of DUACS in a box, with the names that the scores read.

    Args:
        maps: The sea level `adt` and its anomaly `sla` [m] on `latitude` and
            `longitude` [degrees], which may be in any turn.
        box: The bounds of `lon` and `lat` [degrees], both included.

    Returns:
        `ssh` and `sla` [m] in single precision, on `lat` and `lon` that rise.
    """
    names = {"longitude": "lon", "latitude": "lat", "adt": "ssh"}
    level = maps[["adt", "sla"]].rename(names)
    level = level.assign_coords(lon=_turned(level["lon"], box["lon"][0]))
    level = level.sortby(["lat", "lon"])
    ends = {axis: slice(*box[axis]) for axis in ("lon", "lat")}
    return level.sel(ends).astype("float32")


def read_passes(
    path: str | Path,
    level: Mapping[str, float],
    *,
    box: Mapping[str, Sequence[float]],
    days: Sequence[str],
    without: Sequence[Mapping[str, Sequence[float]]] = (),
) -> xr.Dataset:
    """The sea level that one altimeter saw in a box, over some days.

    The level is a signed sum of the file's variables, such as
    `{"sla_unfiltered": 1, "mdt": 1, "lwe": -1}` for the sea surface height the 2021a
    challenge scores against. A point where one of them is missing is left out.

    Args:
        path: A file with `time`, `longitude` and `latitude`.
        level: The sign of each variable that makes up the level [m].
        box: The bounds of `lon` and `lat` [degrees], both included. The longitudes of
            the points are counted as the box counts them, from 0° or from −180°.
        days: The first and the last day, both included.
        without: Boxes inside it whose points are left out, such as another sea.

    Returns:
        `level` and the mean topography `mdt` [m] over `points`, in time order, with the
        coordinates `time`, `lon` and `lat`.
    """
    with xr.open_dataset(path) as file:
        time = file["time"].values
        lon = _within(file["longitude"].values % 360.0, box["lon"])
        lat = file["latitude"].values
        kept = np.flatnonzero(_inside(time, lon, lat, box, days, without))
        seen = {name: file[name].values[kept].astype(float) for name in {*level, "mdt"}}
    total = np.sum([sign * seen[name] for name, sign in level.items()], axis=0)
    known = np.isfinite(total)
    order = np.argsort(time[kept][known], kind="stable")
    columns = {"time": time[kept], "lon": lon[kept], "lat": lat[kept]}
    return xr.Dataset(
        {
            "level": ("points", total[known][order]),
            "mdt": ("points", seen["mdt"][known][order]),
        },
        {name: ("points", column[known][order]) for name, column in columns.items()},
    )


def _within(
    lon: Float[np.ndarray, " n"], bounds: Sequence[float]
) -> Float[np.ndarray, " n"]:
    """Longitudes counted as those of a box; one inside it is left as it is."""
    low, high = bounds
    lon = np.where(lon > high, lon - 360.0, lon)
    return np.where(lon < low, lon + 360.0, lon)


def _inside(
    time: np.ndarray,
    lon: Float[np.ndarray, " n"],
    lat: Float[np.ndarray, " n"],
    box: Mapping[str, Sequence[float]],
    days: Sequence[str],
    without: Sequence[Mapping[str, Sequence[float]]],
) -> Bool[np.ndarray, " n"]:
    first, last = (np.datetime64(day, "D") for day in days)
    inside = (time >= first) & (time < last + 1) & in_box(lon, lat, box)
    for other in without:
        inside &= ~in_box(lon, lat, other)
    return inside


def cut_passes(
    passes: xr.Dataset,
    box: Mapping[str, Sequence[float]],
    days: Sequence[str],
    without: Sequence[Mapping[str, Sequence[float]]] = (),
) -> xr.Dataset:
    """The points of some passes that lie in a smaller box and in fewer days.

    `read_passes` of the smaller box gives the same points.

    Args:
        passes: Variables over `points`, from `read_passes`.
        box: The bounds of `lon` and `lat` [degrees], both included.
        days: The first and the last day, both included.
        without: Boxes inside it whose points are left out, such as another sea.

    Examples:
        >>> days = np.array(["2017-01-01", "2017-01-02"], "M8[ns]")
        >>> places = {"time": days, "lon": [179.0, -179.0], "lat": [0.0, 0.0]}
        >>> passes = xr.Dataset(coords={k: ("points", v) for k, v in places.items()})
        >>> box = {"lon": [170.0, 190.0], "lat": [-5.0, 5.0]}
        >>> cut_passes(passes, box, ["2017-01-01", "2017-01-02"])["lon"].values.tolist()
        [179.0, 181.0]
    """
    lon = _within(passes["lon"].values, box["lon"])
    kept = _inside(passes["time"].values, lon, passes["lat"].values, box, days, without)
    return passes.assign_coords(lon=("points", lon)).isel(points=kept)


def average_passes(
    passes: xr.Dataset, count: int, *, max_gap: np.timedelta64 = MAX_GAP
) -> xr.Dataset:
    """The means of `count` neighbouring points, which never join two passes.

    What is left at the end of a pass, fewer than `count` points, is averaged too when
    it holds at least half of them, and is dropped otherwise.

    Args:
        passes: Variables over `points`, in time order, with the coordinate `time`.
        count: How many points make one.
        max_gap: A pass ends where two points are further apart in time.

    Returns:
        The means of every variable and coordinate.

    Examples:
        >>> seconds = np.array([0, 1, 2, 60, 61], "datetime64[s]").astype("M8[ns]")
        >>> passes = xr.Dataset(
        ...     {"level": ("points", [1.0, 3.0, 9.0, 5.0, 7.0])},
        ...     {"time": ("points", seconds)},
        ... )
        >>> average_passes(passes, 2)["level"].values.tolist()
        [2.0, 9.0, 6.0]
    """
    if count == 1 or not passes.sizes["points"]:
        return passes
    time = passes["time"].values
    # --- number the blocks: a new one at each pass, and after every `count` points ---
    # the time also jumps back, where the passes of the next satellite begin
    starts = np.r_[True, np.abs(np.diff(time)) > max_gap]
    first = np.maximum.accumulate(np.where(starts, np.arange(len(time)), 0))
    within = np.arange(len(time)) - first
    block = np.cumsum(within % count == 0) - 1
    size = np.bincount(block)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(block, weights=values) / size

    epoch = time[0]
    since = (time - epoch) / np.timedelta64(1, "s")
    full = 2 * size >= count
    means = {name: mean(field.values)[full] for name, field in passes.items()}
    places = {
        name: mean(field.values)[full]
        for name, field in passes.coords.items()
        if name != "time"
    }
    seconds = 1e9 * mean(since)[full]
    when = epoch.astype("datetime64[ns]") + seconds.astype("timedelta64[ns]")
    return xr.Dataset(
        {name: ("points", values) for name, values in means.items()},
        {"time": ("points", when)}
        | {name: ("points", values) for name, values in places.items()},
    )


def gridded_topography(
    passes: xr.Dataset, lon: np.ndarray, lat: np.ndarray, *, cell: float = 0.0625
) -> xr.DataArray:
    """The mean topography that the points of passes carry, on a grid.

    The points of a cell are averaged first, since the satellites repeat their tracks.
    Between the means it is linear, and beyond the last of them it is the nearest.

    Args:
        passes: `mdt` [m] over `points`, with the coordinates `lon` and `lat`.
        lon: The longitudes of the grid [degrees].
        lat: The latitudes of the grid [degrees].
        cell: The width of a cell [degrees].

    Returns:
        The topography on `(lat, lon)`, named `mdt`.
    """
    from scipy.interpolate import griddata

    known = passes.isel(points=np.isfinite(passes["mdt"].values))
    places = np.column_stack([known["lon"].values, known["lat"].values])
    _, cells = np.unique(np.round(places / cell), axis=0, return_inverse=True)
    count = np.bincount(cells)
    lon_mean, lat_mean, level = (
        np.bincount(cells, weights=values) / count
        for values in (*places.T, known["mdt"].values)
    )
    at, grid = (lon_mean, lat_mean), tuple(np.meshgrid(lon, lat))
    linear, nearest = (
        griddata(at, level, grid, kind) for kind in ("linear", "nearest")
    )
    return xr.DataArray(
        np.where(np.isfinite(linear), linear, nearest),
        {"lat": lat, "lon": lon},
        ("lat", "lon"),
        name="mdt",
        attrs={"units": "m"},
    )
