"""Sea level along the passes of real altimeters, from the files of DUACS."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import xarray as xr


#: Two samples further apart belong to two passes: a satellite samples once a second.
MAX_GAP = np.timedelta64(4, "s")


def read_passes(
    path: str | Path,
    level: Mapping[str, float],
    *,
    box: Mapping[str, Sequence[float]],
    days: Sequence[str],
) -> xr.Dataset:
    """The sea level that one altimeter saw in a box, over some days.

    The level is a signed sum of the file's variables, such as
    `{"sla_unfiltered": 1, "mdt": 1, "lwe": -1}` for the sea surface height the 2021a
    challenge scores against. A point where one of them is missing is left out.

    Args:
        path: A file with `time`, `longitude` and `latitude`.
        level: The sign of each variable that makes up the level [m].
        box: The bounds of `lon` [0 to 360 degrees] and `lat` [degrees], both included.
        days: The first and the last day, both included.

    Returns:
        `level` and the mean topography `mdt` [m] over `points`, in time order, with the
        coordinates `time`, `lon` and `lat`.
    """
    with xr.open_dataset(path) as file:
        first, last = (np.datetime64(day, "D") for day in days)
        time = file["time"].values
        lon = file["longitude"].values % 360.0
        lat = file["latitude"].values
        inside = (time >= first) & (time < last + 1)
        for place, axis in ((lon, "lon"), (lat, "lat")):
            low, high = box[axis]
            inside &= (place >= low) & (place <= high)
        kept = np.flatnonzero(inside)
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


def fill_land(field: xr.DataArray) -> xr.DataArray:
    """A map whose missing cells take the value of the nearest cell that has one.

    A map that is read between its cells needs a value on the land beside the coast.
    Nearest is counted in cells, not in km.

    Args:
        field: A map on two dimensions, with at least one value.

    Returns:
        The map without missing cells.

    Examples:
        >>> coast = xr.DataArray([[1.0, 2.0, np.nan, np.nan]], dims=("lat", "lon"))
        >>> fill_land(coast).values.tolist()
        [[1.0, 2.0, 2.0, 2.0]]
    """
    from scipy.ndimage import distance_transform_edt

    missing = np.isnan(field.values)
    if missing.all():
        raise ValueError("fill_land: the map has no value")
    nearest = distance_transform_edt(
        missing, return_distances=False, return_indices=True
    )
    return field.copy(data=field.values[tuple(nearest)])
