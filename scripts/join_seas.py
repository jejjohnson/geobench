"""Join the maps of the seas of a challenge into the one map that it scores.

An experiment of ``configs/mapping`` with ``seas`` makes no maps of its own: it names
the experiments that map each sea, and the run of each that makes up a method. Two
halves of one sea go from one to the other in a straight line where they overlap::

    pixi run -e mapping python scripts/join_seas.py 4dmed_2017 improved

It writes the anomaly of sea level and the geostrophic current, month by month, under
``results/predictions/mapping/<experiment>/<method>/``.
"""

from __future__ import annotations

from typing import Any

import cyclopts
import numpy as np
import xarray as xr
from map_altimeters import MAPS, experiment, read_maps
from xrops.ocn import geostrophic_velocities

from geobench.kb.backends.geostack.altimeter_maps import centers
from geobench.kb.backends.geostack.sea_level_qg import to_the_shore


app = cyclopts.App(help="Join the maps of the seas of a challenge.")


def weight_of(sea: dict[str, Any], cells: xr.Dataset) -> xr.DataArray:
    """The share of a sea's map in the joined one, from 0 to 1 on `(lat, lon)`."""

    def inside(box: dict[str, list[float]]) -> xr.DataArray:
        (west, east), (south, north) = box["lon"], box["lat"]
        lon, lat = cells["lon"], cells["lat"]
        return (lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)

    share = inside(sea["box"]).astype(float)
    for other in sea.get("without", ()):
        share = share.where(~inside(other), 0.0)
    if "fade" in sea:
        lon, weight = np.transpose(sea["fade"])
        share = share * xr.DataArray(np.interp(cells["lon"], lon, weight), dims="lon")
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


@app.default
def join(name: str, method: str) -> None:
    """Join the maps of a method.

    Args:
        name: The experiment.
        method: One of its ``methods``.
    """
    settings = experiment(name)
    cells = xr.Dataset(
        coords={axis: centers(settings["grid"][axis]) for axis in ("lat", "lon")}
    )
    joined = join_maps(
        [
            (
                read_maps(MAPS / settings["seas"][sea]["experiment"] / run),
                weight_of(settings["seas"][sea], cells),
            )
            for sea, run in settings["methods"][method].items()
        ]
    )
    current = geostrophic_velocities(joined, "ssh")
    made = joined[["sla"]].assign(ugos=current["u"], vgos=current["v"])
    made = made.rename(lat="latitude", lon="longitude").astype("float32")
    # the challenge's own code looks for the axes by their units
    made["longitude"].attrs["units"] = "degrees_east"
    made["latitude"].attrs["units"] = "degrees_north"
    folder = MAPS / name / method
    folder.mkdir(parents=True, exist_ok=True)
    for month, days in made.groupby(made["time"].dt.strftime("%Y-%m")):
        packed = {key: {"zlib": True} for key in days}
        days.to_netcdf(folder / f"{month}.nc", encoding=packed)


if __name__ == "__main__":
    app()
