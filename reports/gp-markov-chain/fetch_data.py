"""Download the readings of the page on a Markov chain. No account is needed; it takes about ten minutes.

    pixi run python reports/gp-markov-chain/fetch_data.py

The buoy at 15° N, 38° W is one of PIRATA's (PMEL, daily means at 1 m). The satellite is AVHRR Pathfinder
5.3 of NOAA's NCEI, the night pixel (4 km) over the buoy. Both come from NOAA CoastWatch's ERDDAP.
"""

import pandas as pd
from model import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap"
BUOY = "/tabledap/pmelTaoDySst.csvp?time,T_25&station=%2215n38w%22&time%3C2024-01-01"
NIGHT = "/griddap/nceiPH53sstn1day.csvp"
YEARS = range(
    *CONFIG["years"]
)  # the buoy starts in 1998, the satellite's record ends in 2023


def satellite(year):
    where = f"[({year}-01-01T12:00:00Z):1:({year}-12-31T12:00:00Z)][(15.0)][(-38.0)]"
    return pd.read_csv(
        f"{ERDDAP}{NIGHT}?sea_surface_temperature{where},quality_level{where}"
    )


def save(table, name):
    table["date"] = pd.to_datetime(table["date"]).dt.strftime("%Y-%m-%d")
    (HERE / "data").mkdir(exist_ok=True)
    table.to_csv(HERE / "data" / f"{name}.csv", index=False)


if __name__ == "__main__":
    buoy = pd.read_csv(ERDDAP + BUOY).set_axis(["date", "temperature"], axis=1).dropna()
    save(buoy, "buoy")
    night = pd.concat([satellite(year) for year in YEARS])
    night.columns = ["date", "latitude", "longitude", "temperature", "quality"]
    save(night[["date", "temperature", "quality"]].dropna(), "satellite")
