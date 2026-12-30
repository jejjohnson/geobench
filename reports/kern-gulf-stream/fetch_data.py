"""The crossing of the page. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with numpy,shapely,pyyaml python fetch_data.py

1. Surface temperature from NOAA Ship Ronald H. Brown, one reading a minute, 7 and 8 December 2022: the quality-controlled
   underway record of the SAMOS programme (Florida State University), served by NOAA CoastWatch's ERDDAP.
2. The coast: Natural Earth, 1:10 million.

None of them needs a login.
"""

import csv
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SHIP = (
    "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/fsuNoaaShipWTEC.csv"
    "?time,latitude,longitude,seaTemperature&time%3E=2022-12-07T10:00:00Z&time%3C=2022-12-08T23:00:00Z"
)
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)


def fetch(url):
    return urllib.request.urlopen(url, timeout=600).read().decode()


def crossing():
    """One row a minute: the time (s since 1970), the place, and the temperature of the water."""
    rows = list(csv.reader(io.StringIO(fetch(SHIP))))[
        2:
    ]  # a row of names and a row of units
    time = (
        np.array([np.datetime64(r[0].rstrip("Z")) for r in rows])
        .astype("datetime64[s]")
        .astype(int)
    )
    lat, lon, temperature = np.array([r[1:4] for r in rows], float).T
    assert (np.diff(time) > 0).all() and np.isfinite(temperature).all()
    print(len(rows), "minutes")
    return dict(
        time=time,
        lat=lat,
        lon=np.where(lon > 180, lon - 360, lon),
        temperature=temperature,
    )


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
        np.array(p.simplify(0.02).exterior.coords).round(3).ravel().tolist()
        for p in getattr(land, "geoms", [land])
        if p.area > 5e-3
    ]


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "brown.npz", **crossing())
    (folder / "land.json").write_text(json.dumps(coast(), separators=(",", ":")))
