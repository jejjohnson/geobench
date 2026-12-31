"""Which way the land rises at every gauge and cell, on hillsides of several widths, and the wind of ERA5 on the wettest day of each gauge and year. Run by hand after the other `fetch_` scripts: the result is `hillsides/`, kept by DVC.

    cd reports/xev-spatial-fields && env PYTHONPATH=../../src:../xev-iberia-stations uv run --with rasterio==1.4.3 --with omfiles==1.2.0 --with urllib3 python fetch_hillsides.py

The heights are those of `fetch_land.py`. The day of each maximum is in AEMET's table, so the AZURE_STORAGE_* variables have to be set (`.env.example`). The wind and the rain of its hours are from ERA5 (Copernicus), in the open copy of Open-Meteo.
"""

import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import urllib3
from fetch_land import Raster
from fields import HERE
from network import stations
from omfiles import OmFileReader
from scipy.ndimage import gaussian_filter1d

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.tutorials.storage import read_stored


CONFIG = read_settings(__file__)
HOUR = pd.Timedelta("1h")
KM = 111.2  # km in a degree of latitude


def smoothed(field, raster, wide):
    """The field after a Gaussian blur with a standard deviation of `wide` km."""
    dy = np.diff(raster.lat[:2])[0] * KM
    out = gaussian_filter1d(field, wide / dy, axis=0, truncate=CONFIG["truncate"])
    # a degree of longitude shrinks to the north, so a few rows at a time
    for i in range(0, len(out), CONFIG["rows"]):
        some = slice(i, i + CONFIG["rows"])
        dx = dy * np.cos(np.radians(raster.lat[some])).mean()
        out[some] = gaussian_filter1d(out[some], wide / dx, axis=1, truncate=CONFIG["truncate"])
    return out


def rises(field, raster):
    """How fast the land rises to the east and to the north, m per km."""
    dy = np.diff(raster.lat[:2])[0] * KM
    dx = dy * np.cos(np.radians(raster.lat))[:, None]
    return np.gradient(field, axis=1) / dx, np.gradient(field, axis=0) / dy


class Pieces:
    """An open bucket, as `omfiles` asks for it: pieces of a file."""

    pool = urllib3.PoolManager(maxsize=CONFIG["threads"])
    again = urllib3.Retry(6, backoff_factor=1, status_forcelist=[500, 502, 503, 504])

    def size(self, path):
        return int(self.pool.request("HEAD", path, retries=self.again).headers["Content-Length"])

    def cat_file(self, path, start, end, **_):
        answer = self.pool.request("GET", path, headers={"Range": f"bytes={start}-{end - 1}"}, retries=self.again)
        if answer.status != 206:
            raise OSError(f"{path} answers {answer.status}")
        return answer.data


def file_of(hour):
    """The file that holds an hour, and which of its hours it is."""
    if hour.year <= CONFIG["by_year"]:
        return f"year_{hour.year}", (hour - pd.Timestamp(hour.year, 1, 1)) // HOUR
    return (f"chunk_{(k := (hour - pd.Timestamp(0)) // HOUR) // CONFIG['chunk']}", k % CONFIG["chunk"])


def hours(name, days):
    """The 24 hours of a variable of ERA5 in the cell and on the day of each row of `days`. The first is the hour after a gauge is read, since the rain of an hour is what fell in the hour before it."""
    out = np.empty((len(days), 24))
    asked = {}
    for k, row in enumerate(days.itertuples()):
        for h in range(24):
            file, i = file_of(row.date + (CONFIG["morning"] + 1 + h) * HOUR)
            asked.setdefault(file, {}).setdefault(k, []).append((h, i))

    def one(file):
        reader = OmFileReader.from_fsspec(Pieces(), f"{CONFIG['era5']}/{name}/{file}.om")
        for k, pairs in asked[file].items():
            h, i = zip(*pairs, strict=True)
            a, b = int(days.row.iloc[k]), int(days.column.iloc[k])
            out[k, list(h)] = reader[a : a + 1, b : b + 1, i[0] : i[-1] + 1].ravel()

    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        list(pool.map(one, asked))
    if not np.isfinite(out).all():
        raise ValueError(f"{name} has holes")
    return out


def wettest(where):
    """The day of the wettest day of each whole year at every gauge."""
    table = pd.read_parquet(io.BytesIO(read_stored(CONFIG["aemet"])))
    table = table[table.year.between(*CONFIG["years"]) & table.station_id.isin(where.index) & table.precipitation_max.notna()]
    whole = table.groupby(["station_id", "year"]).month.transform("nunique") == 12
    table = table[whole].sort_values("precipitation_max", kind="stable")
    days = table.groupby(["station_id", "year"]).tail(1).sort_values(["station_id", "year"])
    return days[["station_id", "year", "precipitation_max_date", "lat", "lon"]].rename(columns={"precipitation_max_date": "date"})


if __name__ == "__main__":
    (HERE / "hillsides").mkdir(exist_ok=True)
    where = pd.concat([stations()[0], pd.read_csv(HERE / "data/gauges.csv", index_col="station_id")])
    cells = pd.read_csv(HERE / "data/iberia_cells.csv")
    land = read_settings(HERE / "fetch_land.py")
    raster = Raster(land["boxes"]["iberia"])
    shapes = [f["geometry"] for f in json.loads(download(land["coast"]))["features"]]
    dry = np.where(raster.land(shapes), np.maximum(raster.heights(), 0.0), 0.0)
    near = lambda axis, at: np.abs(axis[:, None] - np.asarray(at)).argmin(0)
    gauge, cell = ((near(raster.lat, w.lat), near(raster.lon, w.lon)) for w in (where, cells))
    lon, (south, north) = CONFIG["cut"]["longitude"], CONFIG["cut"]["latitude"]
    line = (raster.lat >= south) & (raster.lat <= north), near(raster.lon, [lon])[0]
    out = dict(widths=CONFIG["widths"], cut_latitude=raster.lat[line[0]], cut_height=dry[line])
    for name in ("gauges", "cells", "cut_smooth", "cut_rise"):
        out[name] = []
    for wide in CONFIG["widths"]:
        blurred = smoothed(dry, raster, wide)
        rise = np.stack(rises(blurred, raster), -1)
        out["gauges"].append(rise[gauge])
        out["cells"].append(rise[cell])
        out["cut_smooth"].append(blurred[line])
        out["cut_rise"].append(rise[line][:, 1])
        print(wide, "km:", np.abs(rise[gauge]).mean(0).round(1), "m per km", flush=True)
    np.savez_compressed(HERE / "hillsides/rises.npz", **{k: np.asarray(v, "f4") for k, v in out.items()})

    days = wettest(where)
    days["row"], days["column"] = (((days[k] + zero) / 0.25).round().astype(int) for k, zero in (("lat", 90), ("lon", 180)))
    cases = days[["row", "column", "date"]].drop_duplicates().reset_index(drop=True)
    east, up, rain = (hours(k, cases) for k in ("wind_u_component_100m", "wind_v_component_100m", "precipitation"))
    # the wind while it rains: a dry hour counts for next to nothing
    share = rain + CONFIG["drizzle"]
    share /= share.sum(1, keepdims=True)
    cases["east"], cases["north"] = (east * share).sum(1).round(2), (up * share).sum(1).round(2)
    days = days.merge(cases, on=["row", "column", "date"])
    days[["station_id", "year", "date", "east", "north"]].to_csv(HERE / "hillsides/winds.csv", index=False)
    print(len(days), "wettest days,", len(cases), "of them different")
