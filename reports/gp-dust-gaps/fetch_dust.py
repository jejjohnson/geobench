"""Eight days of dust over the tropical Atlantic, June 2020, from NOAA's climate record. Run once.

    pixi run python reports/gp-dust-gaps/fetch_dust.py

The daily files of the aerosol optical thickness record (AVHRR, version 4, 0.1°, doi 10.25921/w3zj-4y48) are on a public
bucket. Only the box from 62 to 14° W and from 5 to 32° N is kept, in `data/dust.npz`, with a mask of the cells whose
middle is on land (Natural Earth, 1:50 million).
"""

import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.path import Path as Outline

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
URL = "https://noaa-cdr-aerosol-optical-thickness-pds.s3.amazonaws.com/data/daily/2020/AOT_AVHRR_v04r00_daily-avg_202006{day}_c20241126.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_50m_land.geojson"
DAYS = range(*CONFIG["days"])


def box(day):
    with tempfile.TemporaryDirectory() as folder:
        path, _ = urllib.request.urlretrieve(
            URL.format(day=day), Path(folder) / "day.nc"
        )
        whole = xr.open_dataset(path)["aot1"][0].load()
    whole = (
        whole.assign_coords(longitude=(whole.longitude + 180) % 360 - 180)
        .sortby("longitude")
        .sortby("latitude")
    )
    return whole.sel(longitude=slice(-62, -14), latitude=slice(5, 32))


def on_land(lon, lat):
    with urllib.request.urlopen(LAND) as file:
        shapes = [feature["geometry"] for feature in json.load(file)["features"]]
    middles = np.stack(np.meshgrid(lon, lat), -1).reshape(-1, 2)
    land = np.zeros(len(middles), bool)
    for shape in shapes:
        for outside, *lakes in (
            shape["coordinates"]
            if shape["type"] == "MultiPolygon"
            else [shape["coordinates"]]
        ):
            west, south = np.min(outside, 0)[:2]
            east, north = np.max(outside, 0)[:2]
            if west > lon[-1] or east < lon[0] or south > lat[-1] or north < lat[0]:
                continue
            here = Outline(np.array(outside)[:, :2]).contains_points(middles)
            for lake in lakes:
                here &= ~Outline(np.array(lake)[:, :2]).contains_points(middles)
            land |= here
    return land.reshape(len(lat), len(lon))


if __name__ == "__main__":
    boxes = [box(day) for day in DAYS]
    out = HERE / "data/dust.npz"
    out.parent.mkdir(exist_ok=True)
    depth = np.stack([one.values for one in boxes]).astype(np.float32)
    lon, lat = boxes[0].longitude.values, boxes[0].latitude.values
    np.savez_compressed(
        out, days=np.array(DAYS), lon=lon, lat=lat, depth=depth, land=on_land(lon, lat)
    )
    print(
        {day: int(np.isfinite(one).sum()) for day, one in zip(DAYS, depth, strict=True)}
    )
