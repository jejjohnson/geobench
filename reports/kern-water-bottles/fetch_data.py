"""The bottles of the page. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,shapely,pyyaml python fetch_data.py

1. Water bottles off southern California, autumn 2012 and autumn 2015 (two cruises of CalCOFI): the bottle files of the
   World Ocean Database, NCEI, 90 MB and 68 MB.
2. The coast: Natural Earth, 1:10 million.

None of them needs a login.
"""

import json
import tempfile
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np
from shapely.geometry import box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
WOD = "https://www.ncei.noaa.gov/data/oceans/ncei/wod/{0}/wod_osd_{0}.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
CRUISES = {2012: "US035485", 2015: "US038095"}
DEEPEST = CONFIG["deepest"]  # m
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)


def fetch(url):
    return urllib.request.urlopen(url, timeout=600).read()


def cruise(year):
    """One row per bottle with a good temperature, salinity and nitrate: station, place, day, depth and the three."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(fetch(WOD.format(year)))
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            get = lambda name: np.ma.filled(nc[name][:].astype(float), np.nan)
            mine = np.flatnonzero(
                np.char.startswith(
                    netCDF4.chartostring(nc["WOD_cruise_identifier"][:]), CRUISES[year]
                )
            )
            lat, lon, day = get("lat"), get("lon"), get("time")
            columns = {}
            for name in ("z", "Temperature", "Salinity", "Nitrate"):
                size = np.nan_to_num(get(f"{name}_row_size")).astype(int)
                columns[name] = (
                    np.where(get(f"{name}_WODflag") == 0, get(name), np.nan),
                    size,
                    np.r_[0, np.cumsum(size)],
                )
    rows = []
    for c in mine:
        deep = columns["z"][1][c]
        if any(
            size[c] != deep for _, size, _ in columns.values()
        ):  # one of the four was not measured here
            continue
        z, t, s, n = (
            values[first[c] : first[c] + deep] for values, _, first in columns.values()
        )
        good = np.isfinite(z + t + s + n) & (z <= DEEPEST)
        rows += [
            (year, c, lat[c], lon[c], day[c], *r)
            for r in zip(z[good], t[good], s[good], n[good], strict=True)
        ]
    print(year, len(rows), "bottles at", len({r[1] for r in rows}), "stations")
    return rows


def coast():
    """The outlines of the land in the window, as lon, lat in turn."""
    window = box(WEST, SOUTH, EAST, NORTH)
    land = unary_union(
        [
            shape(f["geometry"]).buffer(0).intersection(window)
            for f in json.loads(fetch(LAND))["features"]
            if shape(f["geometry"]).intersects(window)
        ]
    )
    return [
        np.array(p.simplify(0.01).exterior.coords).round(3).ravel().tolist()
        for p in getattr(land, "geoms", [land])
        if p.area > 2e-3
    ]


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    columns = np.array([row for year in CRUISES for row in cruise(year)], float).T
    names = (
        "year",
        "station",
        "lat",
        "lon",
        "day",
        "depth",
        "temperature",
        "salinity",
        "nitrate",
    )
    np.savez_compressed(
        folder / "bottles.npz",
        **dict(zip(names, columns.astype(np.float32), strict=True)),
    )
    (folder / "land.json").write_text(json.dumps(coast(), separators=(",", ":")))
