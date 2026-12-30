"""The share of the sea that ice covers, near Svalbard. Run by hand: the result is `data/ice.npz`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with netCDF4,numpy,pyyaml python fetch_data.py

One public source, no login: NOAA's daily OISST v2.1, a file of 1.5 MB for each day, on cells of a quarter of a degree.
"""

import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
ARCHIVE = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"


if __name__ == "__main__":
    kept = []
    for day in CONFIG["days"]:
        raw = urllib.request.urlopen(
            f"{ARCHIVE}/{day // 100}/oisst-avhrr-v02r01.{day}.nc", timeout=120
        ).read()
        with netCDF4.Dataset("day", memory=raw) as file:
            lat, lon = (np.asarray(file[name][:], float) for name in ("lat", "lon"))
            sea = ~np.ma.getmaskarray(file["sst"][0, 0])
            ice = np.ma.filled(file["ice"][0, 0], 0.0)  # no value where there is no ice
        lon, lat = np.meshgrid((lon + 180) % 360 - 180, lat)
        inside = (
            sea
            & (lat > CONFIG["lat"][0])
            & (lat < CONFIG["lat"][1])
            & (lon > CONFIG["lon"][0])
            & (lon < CONFIG["lon"][1])
        )
        kept.append(
            (lat[inside], lon[inside], np.round(100 * ice[inside]).astype(np.uint8))
        )
        print(
            day, inside.sum(), "cells of sea, ice covers", f"{ice[inside].mean():.0%}"
        )
    assert all(np.array_equal(kept[0][k], other[k]) for other in kept for k in (0, 1))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/ice.npz",
        days=np.array(CONFIG["days"]),
        lat=kept[0][0].astype(np.float32),
        lon=kept[0][1].astype(np.float32),
        ice=np.stack([k[2] for k in kept]),
    )
