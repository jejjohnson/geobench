"""Make `data/`: the night-time sea of GOES-16 around Hurricane Lee, six moored buoys, the track and the coast. A download, run once.

    PYTHONPATH=src uv run --no-project --with fsspec,h5py,aiohttp,requests,numpy,pandas,pyyaml python reports/gp-hurricane-wake/fetch_wake.py

Everything is public and needs no login: the hourly sea surface temperature of NOAA's GOES-16 (Registry of Open Data on
AWS), the buoys of NOAA's National Data Buoy Center (NCEI), and the track from IBTrACS. Of each full-disk file of 26 MB
only the pieces that cover the box are read. We keep the hours from 3 to 9 UTC, 11 at night to 5 in the morning here,
because in the afternoon a thin layer at the surface warms up.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path

import fsspec
import h5py
import numpy as np
import pandas as pd
import requests

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://noaa-goes16.s3.amazonaws.com/"
FIRST, NIGHTS, HOURS = (
    CONFIG["first"],
    CONFIG["nights"],
    range(*CONFIG["hours"]),
)  # 1 September 2023 is day 244
BOX = CONFIG["box"]
BUOYS = "https://www.ncei.noaa.gov/data/oceans/ndbc/cmanwx/2023/09/"
NAMES = ("41043", "41044", "41046", "41047", "41048", "41049")
TRACK = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"


def places(h, rows=slice(None), columns=slice(None)):
    """Latitude and longitude of the pixels, from the angles of the scan (GOES-R product guide, vol. 3, 5.1.2.8)."""
    p = h["goes_imager_projection"].attrs
    a, b = p["semi_major_axis"][0], p["semi_minor_axis"][0]
    far = p["perspective_point_height"][0] + a
    x, y = (
        h[n][s] * float(h[n].attrs["scale_factor"][0])
        + float(h[n].attrs["add_offset"][0])
        for n, s in (("x", columns), ("y", rows))
    )
    x, y = np.meshgrid(x, y)
    A = np.sin(x) ** 2 + np.cos(x) ** 2 * (
        np.cos(y) ** 2 + (a / b) ** 2 * np.sin(y) ** 2
    )
    B = -2 * far * np.cos(x) * np.cos(y)
    with np.errstate(invalid="ignore"):
        r = (-B - np.sqrt(B**2 - 4 * A * (far**2 - a**2))) / (2 * A)
    sx, sy, sz = r * np.cos(x) * np.cos(y), -r * np.sin(x), r * np.cos(x) * np.sin(y)
    lat = np.degrees(np.arctan((a / b) ** 2 * sz / np.hypot(far - sx, sy)))
    return lat, p["longitude_of_projection_origin"][0] - np.degrees(
        np.arctan(sy / (far - sx))
    )


def opened(key):
    return h5py.File(
        fsspec.filesystem("http").open(
            BUCKET + key, block_size=2**20, cache_type="readahead"
        )
    )


def key_of(day, hour):
    listing = requests.get(
        f"{BUCKET}?list-type=2&prefix=ABI-L2-SSTF/2023/{day}/{hour:02d}/", timeout=60
    ).text
    found = re.findall(r"<Key>([^<]*\.nc)<", listing)
    return found[0] if found else None


def frame(job):
    """One hour in hundredths of a degree above 10 °C (0: no good reading), and its time in days since 1 September."""
    day, hour, rows, columns = job
    key = key_of(day, hour)
    if key is None:
        return None
    with opened(key) as h:
        raw, flag = h["SST"][rows, columns], h["DQF"][rows, columns]
        scale, offset = (
            float(h["SST"].attrs[n][0]) for n in ("scale_factor", "add_offset")
        )
        time = (
            float(h["t"][()]) / 86400
            - (
                pd.Timestamp("2023-09-01") - pd.Timestamp("2000-01-01 12:00")
            ).total_seconds()
            / 86400
        )
    celsius = raw * scale + offset - 273.15
    good = (flag == 0) & (raw != 65535) & (celsius > 10.01) & (celsius < 40)
    return time, np.where(good, np.round((celsius - 10) * 100), 0).astype("u2")


def buoy(name):
    """Hourly means of a buoy's water temperature: days since 1 September, °C."""
    listing = requests.get(BUOYS, timeout=60).text
    file = re.search(rf"NDBC_{name}_202309_D\d+_v00\.nc", listing)[0]
    return file, requests.get(BUOYS + file, timeout=120).content


def coasts():
    out = []
    for feature in requests.get(LAND, timeout=120).json()["features"]:
        shape = feature["geometry"]
        for part in (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        ):
            lon, lat = np.array(part[0]).T
            if ((lon > -74) & (lon < -52) & (lat > 14) & (lat < 34)).any():
                out.append(np.round(np.array(part[0]), 2).tolist())
    return out


if __name__ == "__main__":
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    with opened(key_of(FIRST, 3)) as h:
        lat, lon = places(h)
    inside = (
        (lat > BOX["south"])
        & (lat < BOX["north"])
        & (lon > BOX["west"])
        & (lon < BOX["east"])
    )
    r, c = np.where(inside.any(1))[0], np.where(inside.any(0))[0]
    rows, columns = slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)
    inside, lat, lon = (v[rows, columns] for v in (inside, lat, lon))
    jobs = [
        (FIRST + night, hour, rows, columns)
        for night in range(NIGHTS)
        for hour in HOURS
    ]
    with ProcessPoolExecutor(8) as pool:
        frames = list(pool.map(frame, jobs))
    if None in frames:  # the other scripts count on seven looks in every night
        raise ValueError("an hour is missing in the bucket")
    cube = np.stack([f[1] * inside for f in frames])
    np.savez_compressed(
        folder / "goes.npz",
        sst=cube,
        time=np.array([f[0] for f in frames]),
        lat=lat.astype("f4"),
        lon=lon.astype("f4"),
    )
    print(cube.shape, (cube > 0).sum(), "readings in", len(frames), "hours")

    for name in NAMES:
        file, content = buoy(name)
        (folder / f"buoy_{name}.nc").write_bytes(content)
        print(file, len(content))
    track = pd.read_csv(
        StringIO(requests.get(TRACK, timeout=300).text), skiprows=[1], low_memory=False
    )
    track = track[(track["NAME"] == "LEE") & (track["SEASON"] == 2023)][
        ["ISO_TIME", "LAT", "LON", "USA_WIND"]
    ]
    if track.empty:
        raise ValueError("Lee is not in the file of tracks")
    track.to_csv(folder / "track.csv", index=False)
    (folder / "land.json").write_text(json.dumps(coasts(), separators=(",", ":")))
