"""Daily maps of a wide sea, made patch by patch and blended where the patches overlap.

The cost of `FlowSmoother` grows with the cube of the area it maps at once, and what it
learns from a pass reaches no further than a few eddies. So a wide box is cut into
patches, each mapped with the passes around it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from geobench.kb.backends.geostack.altimeter_maps import Operator, centers


def patch_starts(cells: int, size: int, overlap: int) -> list[int]:
    """The first cell of each patch, evenly spaced from one end of an axis to the other.

    Args:
        cells: The cells of the axis.
        size: The cells of a patch.
        overlap: The fewest cells that two neighbours share.

    Raises:
        ValueError: If a patch holds no more cells than two neighbours share.

    Examples:
        >>> patch_starts(100, 40, 10)
        [0, 30, 60]
        >>> patch_starts(30, 40, 10)
        [0]
    """
    if not 0 <= overlap < size:
        raise ValueError(f"patches of {size} cells cannot share {overlap}")
    if cells <= size:
        return [0]
    count = int(np.ceil((cells - size) / (size - overlap))) + 1
    return np.linspace(0, cells - size, count).round().astype(int).tolist()


class Patched(Operator):
    """Passes of altimeters in, daily maps out, by a method that maps a patch at a time.

    Args:
        method_of: From a patch to the method that maps it. A patch is given by its
            cells and by the wider box that the method may work on, `rim` beyond them,
            each with `lon` and `lat` as first, last and step [degrees].
        days: The first and the last day to map.
        lon: The first and the last longitude of the maps, and their step [degrees].
        lat: The same for the latitude.
        wide: The largest box a method may work on, with `lon` and `lat` as first, last
            and step [degrees].
        size: The length of a patch along both axes [degrees].
        overlap: The least that two neighbours share [degrees].
        rim: How far the box of a method goes beyond its patch [degrees].
        reach: How far beyond that box a method sees passes [degrees].
        land: Where there is land, True on a `(lat, lon)` map. A patch without sea is
            not mapped, and its cells have no value.
    """

    def __init__(
        self,
        *,
        method_of: Callable[[dict[str, Any], dict[str, Any]], Any],
        days: Sequence[str],
        lon: Sequence[float],
        lat: Sequence[float],
        wide: Mapping[str, Sequence[float]],
        size: float,
        overlap: float,
        rim: float,
        reach: float,
        land: xr.DataArray | None = None,
    ) -> None:
        self.method_of, self.days = method_of, tuple(days)
        self.lon, self.lat = tuple(lon), tuple(lat)
        self.wide = {axis: tuple(wide[axis]) for axis in ("lat", "lon")}
        self.size, self.overlap, self.rim, self.reach = size, overlap, rim, reach
        self.land = land

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        from geoops.patch_ops import TriangularWindow
        from geopatcher import SpatialPatcher, spatial
        from geopatcher.fields import XarrayField
        from geopatcher.run import parallel_map

        first, last = (np.datetime64(day, "D") for day in self.days)
        axes = {
            "time": np.arange(first, last + 1).astype("M8[ns]"),
            "lat": centers(self.lat),
            "lon": centers(self.lon),
        }
        # --- where the patches start, along each axis ---
        shape, shared, starts = [axes["time"].size], [], []
        for axis, step in (("lat", self.lat[2]), ("lon", self.lon[2])):
            cells = axes[axis].size
            size = min(cells, round(self.size / step))
            shared.append(round(self.overlap / step))
            starts.append(patch_starts(cells, size, shared[-1]))
            shape.append(size)
        sea = xr.DataArray(1.0, axes, tuple(axes))
        if self.land is not None:
            near = {axis: axes[axis] for axis in ("lat", "lon")}
            sea = sea.where(~self.land.reindex(near, method="nearest").astype(bool))
        anchors = [
            {"time": 0, "lat": row, "lon": column}
            for row in starts[0]
            for column in starts[1]
            if sea[0, row : row + shape[1], column : column + shape[2]].notnull().any()
        ]
        # --- map each, and blend them ---
        patcher = SpatialPatcher(
            geometry=spatial.geometry.Rectangular(size=tuple(shape)),
            sampler=spatial.sampler.Explicit(anchors),
            # a slope over the cells that two patches share. In time it changes nothing:
            # each patch has every day, with the same weights
            window=TriangularWindow(width=min(shared) + 1),
            aggregation=spatial.aggregation.OverlapAdd(),
        )
        field = XarrayField(sea)
        patches = parallel_map(
            patcher, field, lambda part: self._map(passes, part), n_workers=1
        )
        merged = np.asarray(patcher.merge(patches, field.domain))
        return sea.copy(data=merged).rename("sla").assign_attrs(units="m")

    def _map(self, passes: xr.Dataset, part: xr.DataArray) -> np.ndarray:
        """The maps of one patch, from the passes around it."""
        shown, beside = {}, {}
        held = np.ones(passes.sizes["points"], bool)
        for axis, step in (("lat", self.lat[2]), ("lon", self.lon[2])):
            low, high = (float(part[axis][end]) for end in (0, -1))
            shown[axis] = [low, high, step]
            least, most, coarse = self.wide[axis]
            low, high = max(least, low - self.rim), min(most, high + self.rim)
            beside[axis] = [low, high, coarse]
            places = passes[axis].values
            held &= (places >= low - self.reach) & (places <= high + self.reach)
        method = self.method_of(shown, beside)
        maps = method(passes.isel(points=held))
        return maps.transpose("time", "lat", "lon").values

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, but for the land."""
        kept = ("days", "lon", "lat", "wide", "size", "overlap", "rim", "reach")
        box = {axis: list(self.wide[axis]) for axis in ("lon", "lat")}
        first = self.method_of({"lon": self.lon, "lat": self.lat}, box)
        return {
            **{key: getattr(self, key) for key in kept},
            "method": first.get_config(),
        }
