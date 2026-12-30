"""A map of the sea and the rain that followed it. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,pyyaml python fetch_data.py

1. How much warmer or colder than normal the sea was in each November from 1950 to 2026, on a grid of 2 degrees: NOAA's
   Extended Reconstructed Sea Surface Temperature, version 5, from CoastWatch's ERDDAP (5 MB).
2. The rain of each month in Florida, a mean over the state: NOAA's nClimDiv, NCEI (1 MB).

None of them needs a login.
"""

import re
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
YEARS = np.arange(
    *CONFIG["years"]
)  # of the Novembers. The winter after the last one is not over yet
SEA = f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.nc?ssta%5B({YEARS[0]}-11-15):12:({YEARS[-1]}-11-15)%5D%5B(0.0)%5D%5B(-88):(88)%5D%5B(0):(358)%5D"
RAIN = "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/"
FLORIDA, INCH = "008", CONFIG["inch"]  # the state's number, and mm


def fetch(url):
    return urllib.request.urlopen(url, timeout=300).read()


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with netCDF4.Dataset("memory", memory=fetch(SEA)) as nc:
        warmer = np.ma.filled(nc["ssta"][:].astype(float), np.nan).reshape(
            len(YEARS), 89, 180
        )
        assert [
            t.year for t in netCDF4.num2date(nc["time"][:], nc["time"].units)
        ] == list(YEARS)
    name = re.search(r"climdiv-pcpnst-v[\d.]+-\d+", fetch(RAIN).decode())[0]
    months = {
        int(r[6:10]): [float(v) for v in r[10:].split()]
        for r in fetch(RAIN + name).decode().splitlines()
        if r[:3] == FLORIDA
    }
    # December, and January and February of the next year. A month that is not over yet is -9.99
    winters = [
        [months.get(y, [-9.99] * 12)[11], *months.get(y + 1, [-9.99] * 12)[:2]]
        for y in YEARS
    ]
    rain = np.array([INCH * sum(w) if min(w) >= 0 else np.nan for w in winters])
    np.savez_compressed(
        HERE / "data/winters.npz",
        year=YEARS,
        latitude=np.arange(-88, 89, 2),
        longitude=np.arange(0, 360, 2),
        warmer=warmer.astype(np.float32),
        rain=rain.round(1),
    )
    print(
        name,
        warmer.shape,
        np.isfinite(warmer).all(0).sum(),
        "cells",
        np.isfinite(rain).sum(),
        "winters",
        rain[-4:],
    )
