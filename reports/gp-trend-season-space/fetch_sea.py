"""Forty-three years of Mediterranean temperature from the web into `data/`. Run once; DVC keeps the result.

    pixi run -e records python reports/gp-trend-season-space/fetch_sea.py

NOAA's daily quarter-degree maps of the sea surface temperature (OISST v2.1), January 1982 to December 2024,
from NOAA's public bucket, without an account. Each day is a small zarr store, of which the Mediterranean
needs two chunks (about 40 KB). A month is the mean of its days and a box the mean of its sixteen cells.

- `boxes.csv`: the boxes of one degree that are at least half sea, with the number of sea cells.
- `monthly.csv`: the temperature (°C), one row for each month and one column for each box.
"""

import http.client
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com/data/v2.1/avhrr-zarr"
MONTHS = pd.period_range(*CONFIG["months"], freq="M")
MAPS = STORE.replace("avhrr-zarr", "avhrr")  # the same maps as NetCDF files
NO_ZARR = ("20041102", "20150528")  # the two days that the zarr copy lacks
CHUNK = CONFIG["chunk"]  # cells a side: 45 degrees
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)  # the row of chunks ends at 45° N, so the last corner of the Adriatic is out
HALF = CONFIG["half"]  # sea cells, of the sixteen in a box


def read(address):
    for wait in (1, 2, 4, 8, None):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer:
                return answer.read()
        except (OSError, http.client.HTTPException):
            if wait is None:
                raise
            time.sleep(wait)


def day_map(day):
    """One day's temperature (°C) on the 60 x 172 cells of the box, NaN on land."""
    if f"{day:%Y%m%d}" in NO_ZARR:
        with netCDF4.Dataset(
            "memory",
            memory=read(f"{MAPS}/{day:%Y%m}/oisst-avhrr-v02r01.{day:%Y%m%d}.nc"),
        ) as file:
            whole = np.ma.filled(
                file["sst"][0, 0, (SOUTH + 90) * 4 : (NORTH + 90) * 4].astype(float),
                np.nan,
            )
        return np.hstack([whole[:, WEST * 4 :], whole[:, : EAST * 4]])
    name = f"{STORE}/{day:%Y/%m}/oisst-avhrr-v02r01.{day:%Y%m%d}.zarr/sst"
    about = json.loads(read(f"{name}/.zarray"))
    assert about["chunks"] == [1, 1, CHUNK, CHUNK] and not about["filters"], day
    codec = numcodecs.get_codec(about["compressor"])
    west, east = (
        np.frombuffer(codec.decode(read(f"{name}/0.0.2.{i}")), about["dtype"]).reshape(
            CHUNK, CHUNK
        )
        for i in (7, 0)
    )
    rows = slice((SOUTH + 90) * 4 - 2 * CHUNK, (NORTH + 90) * 4 - 2 * CHUNK)
    whole = np.hstack([west[rows, CHUNK + WEST * 4 :], east[rows, : EAST * 4]])
    return np.where(whole == about["fill_value"], np.nan, whole * 0.01)


def month_map(month):
    days = pd.date_range(month.start_time, month.end_time, freq="D")
    return np.mean([day_map(day) for day in days], axis=0)


def in_the_mediterranean(lon, lat):
    """Not the Atlantic, the Bay of Biscay, the Black Sea, the Sea of Marmara or the Red Sea."""
    atlantic = (lon < -5) | ((lon < 0) & (lat > 42))
    black_sea = (lon > 26.9) & (lat > 40)
    red_sea = (lon > 32) & (lat < 31)
    return ~(atlantic | black_sea | red_sea)


if __name__ == "__main__":
    with ThreadPoolExecutor(48) as pool:
        maps = np.stack(list(pool.map(month_map, MONTHS)))  # (months, 60, 172)
    boxes = maps.reshape(len(MONTHS), NORTH - SOUTH, 4, EAST - WEST, 4)
    sea = np.isfinite(boxes).all(axis=0).sum(axis=(1, 3))
    lon, lat = np.meshgrid(np.arange(WEST, EAST) + 0.5, np.arange(SOUTH, NORTH) + 0.5)
    keep = (sea >= HALF) & in_the_mediterranean(lon, lat)
    with np.errstate(invalid="ignore"):
        values = np.nanmean(
            np.where(np.isfinite(boxes).all(axis=0), boxes, np.nan), axis=(2, 4)
        )[:, keep]
    assert np.isfinite(values).all()
    (HERE / "data").mkdir(exist_ok=True)
    pd.DataFrame(dict(lon=lon[keep], lat=lat[keep], sea_cells=sea[keep])).to_csv(
        HERE / "data/boxes.csv", index=False
    )
    pd.DataFrame(values, index=MONTHS.astype(str)).to_csv(
        HERE / "data/monthly.csv", index_label="month", float_format="%.4f"
    )
    print(values.shape, values.min().round(1), values.max().round(1))
