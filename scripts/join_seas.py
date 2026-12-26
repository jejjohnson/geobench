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

import cyclopts
import xarray as xr
import yaml
from map_altimeters import MAPS, commit, commits_of, experiment, read_maps
from xrops.ocn import geostrophic_velocities

from geobench.kb.backends.geostack.altimeter_maps import centers
from geobench.kb.backends.geostack.joined_maps import join_maps, weight_of


app = cyclopts.App(help="Join the maps of the seas of a challenge.")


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
        "joined_by": commit(),
    }
    chosen = {"grid": settings["grid"], "seas": settings["seas"]}
    resolved = {**chosen, "runs": settings["runs"][run]}
    (folder / "resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    app()
