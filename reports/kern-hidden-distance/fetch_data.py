"""Twenty years of the sea on both sides of Panama, at few places. Run by hand: the result is `data/`, kept by DVC.

    python fetch_data.py

NOAA's daily Optimum Interpolation Sea Surface Temperature, version 2.1: every tenth day of the years 2001 to 2020 (37 maps a
year, from the fifth of January), every 1.5 degrees from 3.875° N to 14.375° N and from 89.375° W to 74.375° W. From
CoastWatch's ERDDAP; no login is needed.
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
WHAT = "?sst%5B({0}-01-05):10:({0}-12-31)%5D%5B(0.0)%5D%5B(3.875):6:(14.375)%5D%5B(-89.375):6:(-74.375)%5D"


def one_year(year, tries=6):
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
    tables = [one_year(year) for year in YEARS]
    latitude, longitude = (np.unique(tables[0][:, k]) for k in (0, 1))
    sea = np.stack(
        [t[:, 2].reshape(-1, len(latitude), len(longitude)) for t in tables]
    )  # year, date, latitude, longitude
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/twenty.npz",
        latitude=latitude,
        longitude=longitude,
        year=np.array(YEARS),
        sea=sea.astype("float32"),
    )
    print(sea.shape, np.isfinite(sea).all((0, 1)).sum(), np.nanmin(sea), np.nanmax(sea))
