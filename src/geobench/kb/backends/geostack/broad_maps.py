"""Daily maps of sea level in two steps: the part as wide as the basin, then the rest.

In a small sea the water rises and falls as a whole within days, with the wind and the
exchange with the ocean. Quasi-geostrophic flow does not hold that: its sea level is a
streamfunction, and a rise of all of it would stretch the water column and spin it up.
`BesideBroad` maps that part first, takes it out of the passes, gives the rest to any
mapping method, and adds it back to the maps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from geobench.kb.backends.geostack.altimeter_maps import Operator
from geobench.worlds.observers.altimeters import average_passes


class BesideBroad(Operator):
    """Passes of altimeters in, daily maps out, by a method that sees no broad part.

        η̂ = B(y) + M(y − H B(y))

    B maps the broad part b, M is the method, and H reads daily maps at the points, on
    straight lines in time and place. The covariance of B should call everything but b
    noise, and that of M should hold no b.

    Args:
        broad: B, an operator from passes to daily maps, such as an
            `OptimalInterpolation` of long scales. Its days and its box have to hold
            every point that `method` uses: the others are left out.
        method: M, any other such operator.
        average: How many neighbouring points of a pass make one for `broad`.
    """

    def __init__(self, *, broad: Any, method: Any, average: int = 1) -> None:
        self.broad, self.method, self.average = broad, method, average

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        wide = self.broad(average_passes(passes, self.average))
        points = {name: passes[name] for name in ("time", "lat", "lon")}
        rest = passes["level"] - wide.interp(points)
        held = np.isfinite(rest.values)
        if not held.any():
            raise ValueError("no point lies on the days and in the box of `broad`")
        maps = self.method(passes.assign(level=rest).isel(points=held))
        cells = {name: maps[name] for name in ("time", "lat", "lon")}
        return (maps + wide.interp(cells)).rename(maps.name).assign_attrs(maps.attrs)

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by."""
        return {
            "broad": self.broad.get_config(),
            "method": self.method.get_config(),
            "average": self.average,
        }
