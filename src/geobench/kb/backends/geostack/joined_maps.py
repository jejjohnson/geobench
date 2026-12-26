"""The maps of several seas as one map, each with its share of every cell."""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from geobench.kb.backends.geostack.sea_level_qg import to_the_shore
from geobench.worlds.observers.altimeters import in_box


__all__ = ["join_maps", "weight_of"]


def weight_of(sea: dict[str, Any], cells: xr.Dataset) -> xr.DataArray:
    """The share of a sea's map in the joined one, from 0 to 1 on `(lat, lon)`."""

    lon, lat = cells["lon"], cells["lat"]
    share = in_box(lon, lat, sea["box"]).astype(float)
    for other in sea.get("without", ()):
        share = share.where(~in_box(lon, lat, other), 0.0)
    if "fade" in sea:
        at, weight = np.transpose(sea["fade"])
        share = share * xr.DataArray(np.interp(lon, at, weight), dims="lon")
    return share


def join_maps(parts: list[tuple[xr.Dataset, xr.DataArray]]) -> xr.Dataset:
    """The mean of maps by their weights, on the cells of the weights.

    Each map is first drawn out over land, since a satellite passes between a cell of
    sea and one of land. A cell where no map has a weight stays empty.
    """
    total, known = 0.0, 0.0
    for maps, weight in parts:
        drawn = maps.map(to_the_shore)
        near = drawn.reindex_like(weight, method="nearest", tolerance=1e-3)
        total = total + near.fillna(0.0) * weight
        known = known + weight
    return total.where(known > 0) / known
