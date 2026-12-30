"""The record of the page. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,shapely,pyyaml python fetch_data.py

1. Temperature of the sea from ships and drifting buoys, August and the first half of September 2012, between Barcelona
   and Corsica (40 to 42 N, 3 to 6 E): ICOADS release 3.0, archived by NCEI (two files, about 70 MB each).
2. The coast: Natural Earth, 1:10 million.

Neither needs a login.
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
ICOADS = "https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/2010/ICOADS_R3.0.0_2012-{:02d}.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
FRAME = CONFIG["frame"]  # of the map
DAYS = CONFIG["days"]  # 1 August to 15 September
SHIP, DRIFTER = CONFIG["ship"], CONFIG["drifter"]  # platform types of ICOADS


def month(number, first):
    """Rows of day (1.5 is noon of 1 August), lat, lon, °C and platform type; `first` is the days before this month."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(urllib.request.urlopen(ICOADS.format(number), timeout=900).read())
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            get = lambda name: np.ma.filled(nc[name][:].astype(float), np.nan)
            lat, lon, hour, water, kind = (
                get(name) for name in ("lat", "lon", "HR", "SST", "PT")
            )
            lon = np.where(lon > 180, lon - 360, lon)
            keep = (
                (lat >= SOUTH)
                & (lat < NORTH)
                & (lon >= WEST)
                & (lon < EAST)
                & np.isfinite(water)
                & np.isfinite(hour)
                & np.isin(kind, (SHIP, DRIFTER))
            )
            day = (
                np.array(
                    [
                        int(b"".join(d).decode()[-2:])
                        for d in np.ma.filled(nc["date"][keep])
                    ]
                )
                + first
                + hour[keep] / 24
            )
    return np.column_stack([day, lat[keep], lon[keep], water[keep], kind[keep]]).round(
        3
    )


def coast():
    window = box(*FRAME)
    parts = [
        shape(f["geometry"]).buffer(0).intersection(window)
        for f in json.loads(urllib.request.urlopen(LAND, timeout=900).read())[
            "features"
        ]
        if shape(f["geometry"]).intersects(window)
    ]
    land = unary_union(parts)
    return [
        np.array(p.simplify(0.02).exterior.coords).round(2).ravel().tolist()
        for p in getattr(land, "geoms", [land])
        if p.area > 3e-3
    ]


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    rows = np.concatenate([month(8, 0), month(9, 31)])
    rows = np.unique(
        rows[rows[:, 0] < DAYS + 1], axis=0
    )  # sorted by day, and without the reports that are there twice
    print(
        {
            name: int((rows[:, 4] == k).sum())
            for name, k in (("ships", SHIP), ("drifters", DRIFTER))
        }
    )
    np.savez_compressed(
        folder / "sea.npz",
        **dict(zip(("day", "lat", "lon", "water", "kind"), rows.T, strict=True)),
    )
    (folder / "land.json").write_text(json.dumps(coast(), separators=(",", ":")))
