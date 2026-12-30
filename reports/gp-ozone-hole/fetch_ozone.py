"""Make `data/`: the ozone columns of Sentinel-5P south of 45° S on 1 October 2024, and the coast. A download, run once.

    PYTHONPATH=src uv run --no-project --with fsspec,h5py,aiohttp,requests,pyyaml python reports/gp-ozone-hole/fetch_ozone.py

The files are public and need no login (Copernicus Sentinel data, on the Registry of Open Data on AWS). An orbit is a
file of 330 MB, and only the pieces that are needed are read. Processes and not threads, since h5py has one lock.
The coast is Natural Earth's, at 1:110 million.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fsspec
import h5py
import numpy as np
import requests

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://meeo-s5p.s3.amazonaws.com/"
FOLDER = "OFFL/L2__O3____/2024/10/01/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
ROWS = slice(*CONFIG["rows"])  # the southern half of an orbit
DOBSON = CONFIG["dobson"]  # DU for one mol m⁻²
EARTH = 6371.0


def pixels(key):
    """Latitude, longitude and ozone (DU) of the good pixels of one orbit."""
    with (
        fsspec.filesystem("http").open(
            BUCKET + key, block_size=2**20, cache_type="readahead"
        ) as f,
        h5py.File(f) as h,
    ):
        lat, lon, good, ozone = (
            h["PRODUCT"][name][0, ROWS]
            for name in (
                "latitude",
                "longitude",
                "qa_value",
                "ozone_total_vertical_column",
            )
        )
    # the provider's rule, and no fill values
    keep = (lat < -45) & (good > 50) & (ozone > 0) & (ozone < 1)
    return lat[keep], lon[keep], (ozone[keep] * DOBSON).round(1)


def coasts():
    """The outlines of the land south of 45° S on the flat map, x and y in km in turn."""
    out = []
    for feature in requests.get(LAND, timeout=60).json()["features"]:
        shape = feature["geometry"]
        for part in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            lon, lat = np.radians(np.array(part[0]).T)
            if np.degrees(lat.min()) > -45:
                continue
            # Antarctica's outline goes down to the pole and back along 180°
            on_map = np.degrees(lat) > -89.5
            r = 2 * EARTH * np.sin((np.pi / 2 + lat) / 2)
            out.append(
                np.stack([r * np.sin(lon), r * np.cos(lon)], 1)[on_map]
                .round()
                .astype(int)
                .ravel()
                .tolist()
            )
    return out


if __name__ == "__main__":
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    listing = requests.get(f"{BUCKET}?list-type=2&prefix={FOLDER}", timeout=60).text
    keys = sorted(re.findall(r"<Key>([^<]*\.nc)<", listing))
    with ProcessPoolExecutor(8) as pool:
        orbits = list(pool.map(pixels, keys))
    lat, lon, ozone = (
        np.concatenate(part).astype("f4") for part in zip(*orbits, strict=True)
    )
    orbit = np.repeat(np.arange(len(keys)), [len(part[0]) for part in orbits]).astype(
        "u1"
    )
    np.savez_compressed(
        folder / "ozone.npz", lat=lat, lon=lon, ozone=ozone, orbit=orbit
    )
    (folder / "land.json").write_text(json.dumps(coasts(), separators=(",", ":")))
    print(len(ozone), "readings in", len(keys), "orbits")
