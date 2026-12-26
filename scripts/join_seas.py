"""Join the maps of the seas of a challenge into the one map that it scores.

An experiment of ``configs/mapping`` with ``seas`` makes no maps of its own: it names
the experiments that map each sea, and for each of its runs the run of every sea. Two
halves of one sea go from one to the other in a straight line where they overlap::

    pixi run -e mapping python scripts/join_seas.py 4dmed_2017 improved

It writes the anomaly of sea level and the geostrophic current, month by month, under
``results/predictions/mapping/<experiment>/<run>/``, where the ``score`` and ``table``
of ``map_altimeters.py`` find them.
"""

from __future__ import annotations

import json
from typing import Any

import cyclopts
import numpy as np
import xarray as xr
from map_altimeters import MAPS, commits_of, experiment, read_maps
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
def join(name: str, run: str) -> None:
    """Join the maps of a run.

    Args:
        name: The experiment.
        run: One of its ``runs``.
    """
    settings = experiment(name)
    cells = xr.Dataset(
        coords={axis: centers(settings["grid"][axis]) for axis in ("lat", "lon")}
    )
    folders = {
        sea: MAPS / settings["seas"][sea]["experiment"] / each
        for sea, each in settings["runs"][run].items()
    }
    joined = join_maps(
        [
            (read_maps(folder), weight_of(settings["seas"][sea], cells))
            for sea, folder in folders.items()
        ]
    )
    current = geostrophic_velocities(joined, "ssh")
    made = joined[["sla"]].assign(ugos=current["u"], vgos=current["v"])
    made = made.astype("float32")
    # the challenge's own code looks for the axes by their units
    made["lon"].attrs["units"] = "degrees_east"
    made["lat"].attrs["units"] = "degrees_north"
    folder = MAPS / name / run
    folder.mkdir(parents=True, exist_ok=True)
    for month, days in made.groupby(made["time"].dt.strftime("%Y-%m")):
        packed = {key: {"zlib": True} for key in days}
        days.to_netcdf(folder / f"{month}.nc", encoding=packed)
    commits = sorted({code for each in folders.values() for code in commits_of(each)})
    manifest = {
        "run": run,
        "task": settings["task"],
        "lead_days": settings.get("lead_days"),
        "git_commit": ", ".join(commits),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    app()
