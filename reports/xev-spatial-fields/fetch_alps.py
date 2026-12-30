"""The hottest day of each summer at stations in and around the Alps, from GHCN-Daily (public domain). Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-spatial-fields && env PYTHONPATH=../../src:../xev-iberia-stations uv run python fetch_alps.py
"""

import gzip
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from fields import HERE
from network import apart

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.station import rows_with_true_dates


CONFIG = read_settings(__file__)
SOURCE = CONFIG["source"]


def summers(station):
    """The hottest day of each whole summer, °C, without the values that failed a check of NOAA's."""
    raw = gzip.decompress(download(f"{SOURCE}/csv.gz/by_station/{station}.csv.gz")).decode()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tmax.csv"
        path.write_text("".join(row for row in raw.splitlines(True) if ",TMAX," in row))
        rows = [(row[1], float(row[3]), row[5]) for row in rows_with_true_dates(path)]
    table = pd.DataFrame(rows, columns=["day", "value", "flag"])
    table = table[table.flag == ""]
    day = pd.to_datetime(table.day, format="%Y%m%d")
    first, last = CONFIG["months"]
    kept = day.dt.month.between(first, last) & day.dt.year.between(*CONFIG["years"])
    by = table[kept].groupby(day[kept].dt.year).value
    tops = (by.max() / 10)[by.size() >= CONFIG["days"]]
    return tops.rename("top").rename_axis("year").reset_index().assign(station_id=station)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    edges = [(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)]
    names = ["station_id", "lat", "lon", "altitude", "name"]
    where = pd.read_fwf(
        io.BytesIO(download(f"{SOURCE}/ghcnd-stations.txt")),
        colspecs=edges,
        header=None,
        names=names,
        index_col="station_id",
    )
    south, north, west, east = CONFIG["box"]
    where = where[where.lat.between(south, north) & where.lon.between(west, east)]
    spans = pd.read_fwf(
        io.BytesIO(download(f"{SOURCE}/ghcnd-inventory.txt")),
        header=None,
        names=["station_id", "lat", "lon", "kind", "first", "last"],
    )
    spans = spans[(spans.kind == "TMAX") & (spans["last"] >= CONFIG["years"][0])]
    where = where[where.index.isin(spans.station_id)]
    with ThreadPoolExecutor(CONFIG["at_once"]) as pool:
        tops = pd.concat(pool.map(summers, where.index))
    where["years"] = tops.groupby("station_id").size()
    where = where[where.years >= CONFIG["whole"]]
    # of two stations close to each other, the longer record
    order = where.sort_values("years", ascending=False, kind="stable")
    away, keep = apart(order.lat, order.lon), []
    for i in range(len(order)):
        if all(away[i, j] >= CONFIG["apart"] for j in keep):
            keep.append(i)
    where = order.iloc[keep].sort_index()
    where.astype({"years": int}).to_csv(HERE / "data/alps.csv")
    tops = tops[tops.station_id.isin(where.index)]
    tops[["station_id", "year", "top"]].to_csv(HERE / "data/alps_years.csv", index=False)
    print(len(where), "stations,", len(tops), "summers,", int(np.sum(where.altitude > 1000)), "above 1000 m")
