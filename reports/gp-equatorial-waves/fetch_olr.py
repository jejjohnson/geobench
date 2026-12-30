"""Thirty-eight years of cloudiness around the equator from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-equatorial-waves/fetch_olr.py

NOAA's daily maps of outgoing longwave radiation on a grid of one degree (OLR CDR, version 2), from NOAA's
public bucket, without an account: one file of 95 MB for each year. Of each day we keep the mean from 15° S to
15° N in 120 boxes of 3° of longitude.

The record starts in 1979, but 26 of its days before 13 March 1986 have no values. From 1987 on it is complete.

- `olr.npz`: `olr` (days, boxes) in W/m², from 1 January 1987 to 31 December 2024; the first box is 0 to 3° E.
"""

import http.client
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://noaa-cdr-outgoing-longwave-radiation-daily-pds.s3.amazonaws.com/data/v02r00"
YEARS = range(*CONFIG["years"])
BAND = slice(*CONFIG["band"])  # the rows from 15° S to 15° N


def one_year(year):
    for wait in (1, 2, 4, 8, None):
        try:
            with tempfile.NamedTemporaryFile(suffix=".nc") as file:
                urllib.request.urlretrieve(
                    f"{STORE}/OLR-Daily_v02r00_s{year}0101_e{year}1231.nc", file.name
                )
                with netCDF4.Dataset(file.name) as data:
                    days, olr = (
                        np.asarray(data["time"][:]),
                        np.ma.filled(data["olr"][:, BAND].astype(np.float32), np.nan),
                    )
            break
        except (OSError, http.client.HTTPException):
            if wait is None:
                raise
            time.sleep(wait)
    assert np.all(np.diff(days) == 1) and np.isfinite(olr).all(), year
    return olr.mean(axis=1).reshape(len(olr), -1, 3).mean(axis=2)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        olr = np.concatenate(list(pool.map(one_year, YEARS)))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/olr.npz", olr=np.round(olr, 2))
    print(olr.shape, olr.min(), olr.max())
