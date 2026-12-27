"""Eleven thermometers of one mooring from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-full-grid/fetch_data.py

The mooring of NOAA's TAO/TRITON array on the equator at 110° W, daily means from 1 June 1996 to
21 January 1998, from NOAA's ERDDAP server, which needs no account. `temperature.csv` has one row per
day and one column per depth (m), in °C, and is empty where a thermometer was silent. Ten depths are
complete; the one at 80 m misses 75 days.
"""

import io
import urllib.request

import pandas as pd
from model import HERE, SPARE, START

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/pmelTaoDyT.csvp"
QUERY = "?time,depth,T_20&latitude=0&longitude=250&time%3E={start}&time%3C={end}"
END = CONFIG["end"]
DEPTHS = list(CONFIG["depths"])

if __name__ == "__main__":
    with urllib.request.urlopen(
        SERVER + QUERY.format(start=START, end=END), timeout=120
    ) as answer:
        table = pd.read_csv(io.BytesIO(answer.read()))
    table.columns = ["date", "depth", "temperature"]
    table["date"] = table["date"].str[:10]
    table = table[table["temperature"] < 100]  # 1e35 marks a missing reading
    wide = table.pivot_table(index="date", columns="depth", values="temperature")
    wide = wide.reindex(pd.date_range(START, END[:10]).strftime("%Y-%m-%d"))[DEPTHS]
    wide.columns = [int(depth) for depth in wide.columns]
    silent = wide.isna().sum()
    assert wide.shape == (600, 11) and silent[SPARE] == 75 and silent.sum() == 75, (
        silent
    )
    (HERE / "data").mkdir(exist_ok=True)
    wide.rename_axis("date").round(3).to_csv(HERE / "data/temperature.csv")
