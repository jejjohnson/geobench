"""The world map that chapter 3 of the kernel tutorials uses. Run by hand: the result is `data/`, kept by DVC.

    python fetch_data.py

NOAA's Extended Reconstructed Sea Surface Temperature, version 5: how much warmer or colder than normal the sea was,
on a grid of 2 degrees, for each December from 2001 to 2020. From CoastWatch's ERDDAP; no login is needed.
"""

import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
YEARS = range(*CONFIG["years"])
LINK = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.csvp?ssta%5B({}-12-15)%5D%5B(0.0)%5D%5B(-88):(88)%5D%5B(0):(358)%5D"


def december(year):
    text = urllib.request.urlopen(LINK.format(year), timeout=300).read().decode()
    return np.genfromtxt(
        io.StringIO(text), delimiter=",", skip_header=1, usecols=4
    ).reshape(89, 180)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        maps = np.stack(list(pool.map(december, YEARS)))
    (HERE / "data").mkdir(exist_ok=True)
    latitude, longitude = np.arange(-88, 89, 2), np.arange(0, 360, 2)
    np.savez_compressed(
        HERE / "data/december.npz",
        year=np.array(YEARS),
        latitude=latitude,
        longitude=longitude,
        warmer=maps.astype("float32"),
    )
    print(maps.shape, np.isfinite(maps).all(0).sum(), np.nanmin(maps), np.nanmax(maps))
