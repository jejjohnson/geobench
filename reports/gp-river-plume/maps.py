"""The plume in the middle of the page's window, and one line across it.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:maps

Maps on a grid of 50 km from the exact GP, and from 400 places with the settings that VFE and FITC prefer
(`fits/places.json`), and from the 150 places that FITC has moved (`fits/move.json`). The line is for the figures
that compute in the browser: the readings of one pass close to one meridian, against latitude.
"""

import json

import numpy as np
from model import HERE, MAIN, WINDOWS, exact_map, read, sparse_map, spread
from places import middle, start

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEP, COUNT, MERIDIAN, WIDTH = (
    CONFIG["step"],
    CONFIG["count"],
    CONFIG["meridian"],
    CONFIG["width"],
)  # km, places, degrees


def theta_of(row):
    return np.log([row[name] for name in ("size", "east", "north", "days", "noise")])


def line(day):
    """Latitude and salinity (around the mean) of the pass with the most readings near the meridian."""
    lon = day.where[:, 0] / (111.2 * np.cos(np.radians(9.5))) - 60
    near = np.flatnonzero(abs(lon - MERIDIAN) < WIDTH)
    half_day = np.round(2 * day.where[near, 2]).astype(int)
    # the pass that sees the most of the line
    here = near[half_day == np.bincount(half_day).argmax()]
    here = here[np.argsort(day.where[here, 1])]
    return dict(
        km=day.where[here, 1].round(1).tolist(),
        y=day.salinity[here].round(2).tolist(),
        day=float(day.where[here, 2].mean()),
        claimed=float(day.claimed[here].mean()),
    )


if __name__ == "__main__":
    day = read(WINDOWS[MAIN])
    x, y, theta, new = day.where, day.y, start(), middle(STEP)
    z = x[spread(x, COUNT, np.exp(theta[1:4]))]
    places = json.loads((HERE / "fits/places.json").read_text())["rows"]
    moved = next(
        row
        for row in json.loads((HERE / "fits/move.json").read_text())["rows"]
        if row["way"] == "fitc"
    )
    maps = dict(exact=exact_map(theta, x, y, new))
    for way in ("vfe", "fitc"):
        fitted = next(
            row["fitted"] for row in places if row["way"] == way and row["M"] == COUNT
        )
        maps[way] = sparse_map(theta_of(fitted), z, x, y, way, new)
    maps["moved"] = sparse_map(
        theta_of(moved), np.array(moved["after"]), x, y, "fitc", new
    )
    level = float(day.salinity.mean())
    np.savez_compressed(
        HERE / "fits/maps.npz",
        new=new,
        **{
            f"{name}_mean": np.asarray(mean) + level for name, (mean, _) in maps.items()
        },
        **{f"{name}_sd": np.sqrt(np.asarray(var)) for name, (_, var) in maps.items()},
    )
    said = {
        name: dict(
            off=float(np.sqrt(((mean - maps["exact"][0]) ** 2).mean())),
            bar=float(np.sqrt(var.mean())),
        )
        for name, (mean, var) in maps.items()
    }
    print(said, level)
    (HERE / "fits/maps.json").write_text(
        json.dumps(dict(level=level, maps=said, line=line(day)), indent=1)
    )
