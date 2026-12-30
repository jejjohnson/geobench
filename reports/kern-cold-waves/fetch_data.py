"""The sea temperature along one line near the equator. Run by hand: the result is `data/`, kept by DVC.

    python fetch_data.py

NOAA's daily Optimum Interpolation Sea Surface Temperature, version 2.1: every day from 20 July to 16 November 2010 at
2.125° N in the Pacific, every half degree from 150° W to 109° W. From CoastWatch's ERDDAP; no login is needed.
"""

import io
import urllib.request
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
SITE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.csvp"
WHAT = "?sst%5B(2010-07-20):(2010-11-16)%5D%5B(0.0)%5D%5B(2.125)%5D%5B(-150.125):2:(-109.125)%5D"


if __name__ == "__main__":
    text = urllib.request.urlopen(SITE + WHAT, timeout=300).read().decode()
    longitude, sea = np.genfromtxt(
        io.StringIO(text), delimiter=",", skip_header=1, usecols=(3, 4)
    ).T
    longitude = np.unique(longitude)
    sea = sea.reshape(-1, len(longitude))
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/line.npz", longitude=longitude, sea=sea.astype("float32")
    )
    print(sea.shape, sea.min(), sea.max(), np.isfinite(sea).all())
