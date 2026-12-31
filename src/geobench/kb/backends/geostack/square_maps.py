"""Daily maps of a wide sea, made in squares and blended where the squares overlap.

The cost of `FlowSmoother` grows with the cube of the area it maps at once, and what it
learns from a pass reaches no further than a few eddies. So a wide box is cut into
squares, each mapped with the passes around it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from geobench.kb.backends.geostack.altimeter_maps import Operator, centers
from geobench.kb.backends.geostack.sea_level_qg import at_sea


def square_starts(cells: int, size: int, overlap: int) -> list[int]:
    """The first cell of each square, evenly spaced from end to end of an axis.

    Args:
        cells: The cells of the axis.
        size: The cells of a square.
        overlap: The fewest cells that two neighbours share.

    Raises:
        ValueError: If a square holds no more cells than two neighbours share.

    Examples:
        >>> square_starts(100, 40, 10)
        [0, 30, 60]
        >>> square_starts(30, 40, 10)
        [0]
    """
    if not 0 <= overlap < size:
        raise ValueError(f"squares of {size} cells cannot share {overlap}")
    if cells <= size:
        return [0]
    count = int(np.ceil((cells - size) / (size - overlap))) + 1
    return np.linspace(0, cells - size, count).round().astype(int).tolist()


class InSquares(Operator):
    """Passes of altimeters in, daily maps out, by a method that maps a square at once.

    Args:
        method_of: From a square to the method that maps it. A square is given by its
            cells and by the wider box that the method may work on, `rim` beyond them,
            each with `lon` and `lat` as first, last and step [degrees].
        days: The first and the last day to map.
        lon: The first and the last longitude of the maps, and their step [degrees].
        lat: The same for the latitude.
        wide: The largest box a method may work on, with `lon` and `lat` as first, last
            and step [degrees].
        size: The length of a square along both axes [degrees].
        overlap: The least that two neighbours share [degrees].
        rim: How far the box of a method goes beyond its square [degrees].
        reach: How far beyond that box a method sees passes [degrees].
        land: Where there is land, True on a `(lat, lon)` map. A square without sea is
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
        # --- where the squares start, along each axis ---
        shape, shared, starts = [axes["time"].size], [], []
        for axis, step in (("lat", self.lat[2]), ("lon", self.lon[2])):
            cells = axes[axis].size
            size = min(cells, round(self.size / step))
            shared.append(round(self.overlap / step))
            starts.append(square_starts(cells, size, shared[-1]))
            shape.append(size)
        sea = xr.DataArray(1.0, axes, tuple(axes))
        if self.land is not None:
            sea = at_sea(sea, self.land)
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
            # a slope over the cells that two squares share. In time it changes nothing:
            # each square has every day, with the same weights
            window=TriangularWindow(width=min(shared) + 1),
            aggregation=spatial.aggregation.OverlapAdd(),
        )
        field = XarrayField(sea)
        squares = parallel_map(
            patcher, field, lambda part: self._map(passes, part), n_workers=1
        )
        merged = np.asarray(patcher.merge(squares, field.domain))
        return sea.copy(data=merged).rename("sla").assign_attrs(units="m")

    def _map(self, passes: xr.Dataset, part: xr.DataArray) -> np.ndarray:
        """The maps of one square, from the passes around it."""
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
