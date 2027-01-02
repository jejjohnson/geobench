"""The places of tutorial 34.3, `data/places.csv`: sites with a steady leak that others
have measured, and quiet places where nobody has found a plume. Not a stage: it is run
once, before `cut_year.py places`."""

import numpy as np
from cue import table
from orbits import HERE
from scipy.spatial import cKDTree
from sky import WIDE, looks

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
RADIUS = 6371.0  # km


def quiet(rng):
    """Squares with many clear looks, and no plume of TROPOMI, of a sharp satellite or of
    a plane for a long way around."""
    c, t, d = CONFIG, table(), np.load(HERE / "data/sharp.npz")
    seen = looks()
    row, column = np.nonzero(seen >= c["looks"])
    latitude, longitude = row - 89.5, column - WIDE / 2 + 0.5
    place = on_globe(latitude, longitude, RADIUS)
    free = np.abs(latitude) < c["north"]
    for lat, lon in ((t["lat"], t["lon"]), (d["latitude"], d["longitude"])):
        ok = np.isfinite(lat)
        free &= cKDTree(on_globe(lat[ok], lon[ok], RADIUS)).query(place)[0] > c["free"]
    # all squares around it are land that is seen as well
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            beside = seen[(row + a).clip(0, 179), (column + b) % WIDE]
            free &= beside >= c["looks"] * c["around"]
    left, out = rng.permutation(np.flatnonzero(free)), []
    for k in left:  # far from each other, so that no two share their readings
        if all(np.linalg.norm(place[k] - place[j]) > c["apart"] for j in out):
            out.append(k)
        if len(out) == c["quiet"]:
            break
    return latitude[out], longitude[out]


if __name__ == "__main__":
    lines = ["name,kind,latitude,longitude"]
    lines += [f"{k},leak,{a},{b}" for k, (a, b) in CONFIG["sites"].items()]
    spots = zip(*quiet(np.random.default_rng(CONFIG["seed"])), strict=True)
    lines += [f"quiet {k},quiet,{a},{b}" for k, (a, b) in enumerate(spots)]
    (HERE / "data/places.csv").write_text("\n".join(lines) + "\n")
    print(len(lines) - 1)
