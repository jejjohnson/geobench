"""Soil moisture and rain near Stillwater, Oklahoma, one value a day, 2013 to 2019. Writes `data/soil.npz`.

The U.S. Climate Reference Network of NOAA, daily files, public and without a login.
"""

import urllib.request
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/{year}/CRND0103-{year}-OK_Stillwater_2_W.txt"
YEARS = range(*CONFIG["years"])

if __name__ == "__main__":
    rows = []
    for year in YEARS:
        with urllib.request.urlopen(URL.format(year=year), timeout=60) as page:
            rows += [line.split() for line in page.read().decode().splitlines()]
    dates = np.array(
        [f"{r[1][:4]}-{r[1][4:6]}-{r[1][6:]}" for r in rows], "datetime64[D]"
    )
    if not (np.diff(dates) == np.timedelta64(1, "D")).all():
        raise ValueError("the days are not in order, or one is missing")
    values = np.array([[float(r[9]), *map(float, r[18:23])] for r in rows])
    values[values < -90] = np.nan  # how the files write "missing"
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    # rain in mm, moisture in % of the volume at five depths in cm
    np.savez_compressed(
        folder / "soil.npz",
        first=str(dates[0]),
        rain=values[:, 0],
        depths=[5, 10, 20, 50, 100],
        moisture=100 * values[:, 1:].T,
    )
    print(len(dates), "days, missing:", np.isnan(values).sum(0))
