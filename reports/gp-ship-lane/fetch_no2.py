"""How `data/` was made: the NO₂ pixels of Sentinel-5P over the box, February 2023, and the coasts around it. A minute.

    PYTHONPATH=src uv run --no-project --with fsspec,h5py,aiohttp,requests,shapely,pyyaml python reports/gp-ship-lane/fetch_no2.py

The files are public and need no login (Copernicus Sentinel data, on the Registry of Open Data on AWS). An orbit is a
file of 600 MB, and only the pieces that are needed are read. Processes and not threads, since h5py has one lock.
The coasts of the little map are Natural Earth's, at 1:50 million.
"""

import datetime as dt
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fsspec
import h5py
import numpy as np
import requests
from shapely.geometry import box, shape

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://meeo-s5p.s3.eu-central-1.amazonaws.com/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
ROWS = slice(*CONFIG["rows"])  # the northern half of an orbit, a bit more
COLUMN = "nitrogendioxide_tropospheric_column"


def orbits(day):
    """The files of a day whose orbit can cross 78 to 96° E."""
    listing = requests.get(
        f"{BUCKET}?list-type=2&prefix=OFFL/L2__NO2___/{day:%Y/%m/%d}/", timeout=60
    ).text
    for key in re.findall(r"<Key>([^<]*\.nc)<", listing):
        hour, minute = re.search(r"_\d{8}T(\d\d)(\d\d)\d\d_", key).groups()
        if 4.9 < int(hour) + int(minute) / 60 < 8.6:
            yield key


def pixels(key):
    """Day, longitude, latitude and NO₂ (µmol/m²) of the good pixels of one orbit."""
    with (
        fsspec.filesystem("http").open(
            BUCKET + key, block_size=2**20, cache_type="readahead"
        ) as f,
        h5py.File(f) as h,
    ):
        product = h["PRODUCT"]
        lat, lon = product["latitude"][0, ROWS], product["longitude"][0, ROWS]
        inside = (lat >= SOUTH) & (lat < NORTH) & (lon >= WEST) & (lon < EAST)
        good, no2, error = (
            product[name][0, ROWS][inside]
            for name in ("qa_value", COLUMN, f"{COLUMN}_precision")
        )
    day = int(re.search(r"_\d{6}(\d\d)T", key)[1])
    keep = (good >= 75) & (error < 0.1)  # the provider's rule, and no fill values
    return np.c_[
        np.full(keep.sum(), day), lon[inside][keep], lat[inside][keep], no2[keep] * 1e6
    ].astype("f4")


def coasts():
    """The outlines of the land in 70 to 108° E and 8° S to 24° N, without the smallest islands."""
    out = []
    for feature in requests.get(LAND, timeout=60).json()["features"]:
        land = (
            shape(feature["geometry"]).intersection(box(70, -8, 108, 24)).simplify(0.15)
        )
        for part in getattr(land, "geoms", [land]):
            if part.geom_type == "Polygon" and part.area > 0.05:
                out.append(
                    [[round(x, 1), round(y, 1)] for x, y in part.exterior.coords]
                )
    return out


if __name__ == "__main__":
    days = [dt.date(2023, 2, day) for day in range(1, 29)]
    with ProcessPoolExecutor(8) as pool:
        table = np.concatenate(
            list(pool.map(pixels, [key for day in days for key in orbits(day)]))
        )
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    np.save(folder / "no2.npy", table)
    (folder / "land.json").write_text(
        json.dumps(coasts(), separators=(",", ":")) + "\n"
    )
    print(table.shape, table.mean(0))
