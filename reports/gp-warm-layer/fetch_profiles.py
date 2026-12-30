"""Make `data/`: the temperature under the Arctic sea ice from ice-tethered profilers, and the coast. A download, run once.

    PYTHONPATH=src uv run --no-project --with netCDF4,requests,scipy,pyyaml python reports/gp-warm-layer/fetch_profiles.py

The World Ocean Database of NOAA, one file a year with every drifting buoy (`drb`), from its public bucket without an
account. A profiler hangs on a cable under an ice floe, climbs it a few times a day and measures at every metre. A
profile counts if it has a good value for every 10 m from 100 to 740 m; each value is the mean of those 10 m.
The basin is where NOAA's ETOPO1 is deeper than 1,000 m, in squares of 50 km, in one piece with the North Pole and
without Fram Strait. The coast is Natural Earth's, at 1:110 million.
"""

import json
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import requests
from scipy.ndimage import label

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://noaa-wod-pds.s3.amazonaws.com/{year}/wod_drb_{year}.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
FLOOR = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?altitude%5B(66):6:(90)%5D%5B(-180):15:(180)%5D"
YEARS = CONFIG["years"]
SOUTH = CONFIG["south"]
EDGES = np.arange(*CONFIG["edges"])  # m
SINCE = np.datetime64("2007-01-01")
EARTH = 6371.0  # km
CELL, DEEP, STRAIT = CONFIG["cell"], CONFIG["deep"], CONFIG["strait"]  # km, m, km


def flat(lon, lat):
    """Kilometres on a flat, equal-area map around the pole: x towards 90° E, y towards 180°."""
    r = 2 * EARTH * np.sin(np.radians(90 - lat) / 2)
    return r * np.sin(np.radians(lon)), -r * np.cos(np.radians(lon))


def profiles(year):
    """Longitude, latitude, day, instrument and the temperature in each 10 m of the good profiles of one year."""
    out = []
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        urllib.request.urlretrieve(BUCKET.format(year=year), file.name)
        with netCDF4.Dataset(file.name) as nc:
            lon, lat, day = (
                nc[name][:].filled(np.nan) for name in ("lon", "lat", "time")
            )
            depths, values = (
                nc[name][:].filled(0).astype(int)
                for name in ("z_row_size", "Temperature_row_size")
            )
            names = netCDF4.chartostring(nc["WOD_cruise_identifier"][:])
            z, kelvin, flag = (
                nc[name][:].filled(fill)
                for name, fill in (
                    ("z", np.nan),
                    ("Temperature", np.nan),
                    ("Temperature_WODflag", 9),
                )
            )
    first_z, first = (np.r_[0, np.cumsum(sizes)] for sizes in (depths, values))
    offset = (np.datetime64("1770-01-01") - SINCE).astype(float)
    for i in np.flatnonzero((lat > SOUTH) & (values == depths) & (values > 100)):
        deep, warm = z[first_z[i] : first_z[i + 1]], kelvin[first[i] : first[i + 1]]
        good = (
            (flag[first[i] : first[i + 1]] == 0)
            & (warm > -2.5)
            & (warm < 10)
            & (deep >= EDGES[0])
            & (deep < EDGES[-1])
        )
        box = np.digitize(deep[good], EDGES) - 1
        count = np.bincount(box, minlength=len(EDGES) - 1)
        if count.min() > 0:
            out.append(
                (
                    lon[i],
                    lat[i],
                    day[i] + offset,
                    names[i],
                    np.bincount(box, warm[good]) / count,
                )
            )
    return out


def coasts():
    """The outlines of the land that reaches beyond 65° N on the flat map, x and y in km in turn."""
    out = []
    for feature in requests.get(LAND, timeout=60).json()["features"]:
        shape = feature["geometry"]
        for part in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            lon, lat = np.array(part[0]).T
            if lat.max() > 65:
                out.append(
                    np.stack(flat(lon, np.maximum(lat, 55)), 1)
                    .round()
                    .astype(int)
                    .ravel()
                    .tolist()
                )
    return out


def basin():
    """The centres of the squares of the deep basin on the flat map, (C, 2) in km."""
    lat, lon, height = np.genfromtxt(
        requests.get(FLOOR, timeout=120).text.splitlines()[2:], delimiter=","
    ).T
    edges = np.arange(-2500, 2501, CELL)
    x, y = flat(lon, lat)
    total, _, _ = np.histogram2d(x, y, bins=(edges, edges), weights=height)
    count, _, _ = np.histogram2d(x, y, bins=(edges, edges))
    middle = edges[:-1] + CELL / 2
    deep = (total < -DEEP * count) & (middle > STRAIT)
    pieces, _ = label(deep)
    i, j = np.nonzero(pieces == pieces[len(middle) // 2, len(middle) // 2])
    return np.stack([middle[i], middle[j]], axis=1)


if __name__ == "__main__":
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        rows = sorted(
            (row for year in pool.map(profiles, YEARS) for row in year),
            key=lambda row: row[2],
        )
    lon, lat, day, names, celsius = (np.array(part) for part in zip(*rows, strict=True))
    found, instrument = np.unique(names, return_inverse=True)
    x, y = flat(lon, lat)
    np.savez_compressed(
        folder / "profiles.npz",
        x=x.astype("f4"), y=y.astype("f4"), day=day.astype("f4"), instrument=instrument.astype("u1"), name=found,
        depth=(EDGES[:-1] + 5).astype("f4"), celsius=celsius.astype("f4"),
    )  # fmt: skip
    np.savetxt(
        folder / "basin.csv",
        basin(),
        fmt="%.0f",
        delimiter=",",
        header="x_km,y_km",
        comments="",
    )
    (folder / "land.json").write_text(json.dumps(coasts(), separators=(",", ":")))
    print(len(rows), "profiles of", len(found), "instruments")
