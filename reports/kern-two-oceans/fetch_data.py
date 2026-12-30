"""The sea on both sides of Panama. Run by hand: the result is `data/`, kept by DVC.

    python fetch_data.py

NOAA's daily Optimum Interpolation Sea Surface Temperature, version 2.1: the first of March of 2011 to 2020, every quarter
degree from 3° N to 15° N and from 90° W to 74° W. From CoastWatch's ERDDAP; no login is needed.
"""

import io
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
YEARS = range(*CONFIG["years"])
SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csvp"
WHAT = "?sst%5B({}-03-01)%5D%5B(0.0)%5D%5B(3.125):(14.875)%5D%5B(-89.875):(-74.125)%5D"


def first_of_march(year, tries=6):
    for left in range(tries, 0, -1):
        try:
            text = (
                urllib.request.urlopen(SITE + WHAT.format(year), timeout=300)
                .read()
                .decode()
            )
            return np.genfromtxt(
                io.StringIO(text), delimiter=",", skip_header=1, usecols=(2, 3, 4)
            )
        except urllib.error.HTTPError:  # the server is busy now and then
            if left == 1:
                raise
            time.sleep(15)


if __name__ == "__main__":
    tables = [first_of_march(year) for year in YEARS]
    latitude, longitude = (np.unique(tables[0][:, k]) for k in (0, 1))
    sea = np.stack([t[:, 2].reshape(len(latitude), len(longitude)) for t in tables])
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/march.npz",
        latitude=latitude,
        longitude=longitude,
        year=np.array(YEARS),
        sea=sea.astype("float32"),
    )
    print(sea.shape, np.isfinite(sea).all(0).sum(), np.nanmin(sea), np.nanmax(sea))
