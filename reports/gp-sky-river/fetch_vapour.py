"""Make `data/`: the water vapour above the North Pacific, 17 to 21 December 2010, and the coast. A download, run once.

    PYTHONPATH=src uv run --no-project --with netCDF4,numpy,pyyaml python reports/gp-sky-river/fetch_vapour.py

Total precipitable water from the microwave sounder AMSU-A on five satellites: NOAA's climate data record of
hydrological properties (doi 10.7289/V5V69GM6), public and without a login. A file is one orbit of 0.3 MB, and it starts
before the last one ends: 36,478 rows of these days are in two files. NOAA-17 is in the archive too, but its
instrument was broken by then and every scan carries the flag "do not use". The coast is Natural Earth's, at 1:110
million.
"""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDER = "https://www.ncei.noaa.gov/data/hydrological-properties/access/2010/12/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
SATELLITES = CONFIG["satellites"]
DAYS = range(
    *CONFIG["days"]
)  # the day of the year in a file's name is the one in which its orbit starts
START = (datetime(2010, 12, 17) - datetime(1998, 1, 1)).total_seconds()
HALF_A_SCAN = CONFIG["half_a_scan"]  # hours
HOURS, SOUTH_NORTH, WEST_EAST = (
    CONFIG["hours"],
    CONFIG["south_north"],
    CONFIG["west_east"],
)


def fetch(url):
    for left in (3, 2, 1, 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read()
        except OSError:
            if not left:
                raise


def orbit(name, content):
    """Latitude, longitude, hours since 17 December, vapour (kg m⁻²) and satellite of a file's readings in the box."""
    with netCDF4.Dataset(name, memory=content) as file:
        file.set_auto_mask(False)
        place, said = file["Geolocation_Time_Fields"], file["Data_Fields"]
        lat, lon = place["latitude"][:], place["longitude"][:] % 360
        hours = np.broadcast_to(
            (place["scan_time_since98"][:][:, None] - START) / 3600, lat.shape
        )
        good = np.broadcast_to(
            ((said["flag_brightness_temperature"][:] & 128) == 0).all(1)[:, None],
            lat.shape,
        )
        (a, b), (c, d) = SOUTH_NORTH, WEST_EAST
        keep = (
            good
            & (said["surface_type"][:] == 0)
            & (lat > a)
            & (lat < b)
            & (lon > c)
            & (lon < d)
            & (hours >= 0)
            & (hours < HOURS)
        )
        # negative values are flags: nearly all of them say that it rained too hard to tell
        vapour = np.where(said["TPW"][:] < 0, np.nan, said["TPW"][:])
        return (
            lat[keep],
            lon[keep],
            hours[keep],
            vapour[keep],
            np.full(keep.sum(), SATELLITES.index(name.split("_")[4])),
        )


def passes(files):
    """The columns of all files with every scan once, and the number of the pass that each reading belongs to.

    A pass crosses the box in 12 minutes, and the same satellite is back after an hour and a half.
    """
    parts = []
    for one in range(len(SATELLITES)):
        until = -np.inf
        for file in sorted(
            (f for f in files if len(f[0]) and f[4][0] == one), key=lambda f: f[2].min()
        ):
            new = file[2] > until + HALF_A_SCAN
            parts.append([column[new] for column in file])
            until = max(until, file[2].max())
    columns = [np.concatenate(column) for column in zip(*parts, strict=True)]
    order = np.lexsort((columns[2], columns[4]))
    lat, lon, hours, vapour, satellite = (column[order] for column in columns)
    starts = (np.diff(satellite, prepend=satellite[0]) != 0) | (
        np.diff(hours, prepend=hours[0]) > 0.5
    )
    return lat, lon, hours, vapour, satellite, np.cumsum(starts)


def coasts():
    """The outlines of the land, longitude (0 to 360) and latitude in turn."""
    out = []
    for feature in json.loads(fetch(LAND))["features"]:
        shape = feature["geometry"]
        for part in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            lon, lat = np.array(part[0]).T
            if (
                (lon % 360 > 180) & (lon % 360 < 260) & (lat > 10) & (lat < 60)
            ).any() and lon.max() - lon.min() < 180:
                out.append(np.stack([lon % 360, lat], 1).round(2).ravel().tolist())
    return out


if __name__ == "__main__":
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    names = sorted(
        set(re.findall(r'href="([^"]*AMSUA_TCDR_[^"]*\.nc)"', fetch(FOLDER).decode()))
    )
    names = [
        name
        for name in names
        if name.split("_")[4] in SATELLITES and int(name.split("_D10")[1][:3]) in DAYS
    ]
    with ThreadPoolExecutor(6) as pool:
        # netCDF4 isn't safe with threads, so they only wait for the network
        contents = list(pool.map(lambda name: fetch(FOLDER + name), names))
    lat, lon, hours, vapour, satellite, number = passes(
        list(map(orbit, names, contents))
    )
    np.savez_compressed(
        folder / "vapour.npz", lat=lat.astype("f4"), lon=lon.astype("f4"), hours=hours.astype("f4"), vapour=vapour.astype("f4"),
        satellite=satellite.astype("u1"), orbit=number.astype("u1"),
    )  # fmt: skip
    (folder / "land.json").write_text(json.dumps(coasts(), separators=(",", ":")))
    print(
        np.isfinite(vapour).sum(),
        "readings and",
        np.isnan(vapour).sum(),
        "flags in",
        number.max() + 1,
        "passes",
    )
