"""Make `data/`: the CO₂ that ships measured in the North Atlantic, and the coast. A download, run once.

    pixi run python reports/gp-preconditioned-cg/fetch_ships.py

Writes `data/hourly.npz` from SOCAT version 2025 (NOAA's NCEI, 547 MB, no account): the fugacity of CO₂ in the
water, one mean per ship and hour, 35 to 65° N and 70° W to 0°, 2005 to 2024, flag 2 (good) only. A `cruise`
is one expocode of SOCAT.
"""

import numpy as np
import pandas as pd
from model import HERE


SOCAT = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0304549/SOCATv2025_NorthAtlantic.tsv"
NAMES = ["ship", "year", "month", "day", "hour", "lon", "lat", "co2", "flag"]


def hourly_means(source):
    """One row per ship and hour. The first 2,211 lines of the file describe the cruises."""
    table = pd.read_csv(
        source,
        sep="\t",
        skiprows=2211,
        names=NAMES,
        usecols=[0, 4, 5, 6, 7, 10, 11, 29, 31],
    )
    table["lon"] = (table.lon + 180) % 360 - 180
    inside = table.lat.between(35, 65) & table.lon.between(-70, 0)
    table = table[inside & (table.flag == 2) & table.year.between(2005, 2024)]
    return (
        table.groupby(["ship", "year", "month", "day", "hour"])[["lon", "lat", "co2"]]
        .mean()
        .reset_index()
    )


if __name__ == "__main__":
    import sys

    hourly = hourly_means(sys.argv[1] if len(sys.argv) > 1 else SOCAT)
    date = pd.to_datetime(hourly[["year", "month", "day", "hour"]])
    day = (date - pd.Timestamp("2015-01-01")) / pd.Timedelta(days=1)
    names, cruise = np.unique(hourly.ship.to_numpy(str), return_inverse=True)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/hourly.npz",
        names=names,
        cruise=cruise,
        day=day,
        year=hourly.year,
        month=hourly.month,
        lon=hourly.lon,
        lat=hourly.lat,
        co2=hourly.co2,
    )
    print(len(hourly), "readings,", len(names), "cruises")
