"""The readings behind the figures, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-every-unknown/fetch_floats.py

Every Argo profile in the Weddell Sea sector in forty days of winter, and the whole track of each of
those floats, from the public Argo store (no login). The depth of
the sea floor is from the open Terrain Tiles on AWS (ETOPO1 there).
"""

import gzip
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
from matplotlib.image import imread

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub"
FLOOR = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"
START, END = np.datetime64(CONFIG["start"]), np.datetime64(CONFIG["end"])
WEST, EAST, NORTH = CONFIG["west"], CONFIG["east"], CONFIG["north"]  # degrees
LEVELS = CONFIG["levels"]  # dbar, about the same number in metres
EPOCH = np.datetime64("1950-01-01")


def text(values):
    return np.ma.filled(values, b" ").astype("S1").astype(str)


def whole_float(path):
    """Every primary profile of one float: when, where, how well it was located, and three temperatures."""
    raw = urllib.request.urlopen(f"{STORE}/dac/{path}", timeout=60).read()
    rows = []
    with netCDF4.Dataset("memory", memory=raw) as f:
        numbers = {
            n: np.ma.filled(f[n][:].astype(float), np.nan)
            for n in ("PRES", "TEMP", "JULD", "LATITUDE", "LONGITUDE", "CYCLE_NUMBER")
        }
        flags = {
            n: text(f[n][:]) for n in ("TEMP_QC", "PRES_QC", "POSITION_QC", "DIRECTION")
        }
        first = np.flatnonzero(
            np.r_[True, np.diff(numbers["CYCLE_NUMBER"]) != 0]
        )  # the primary profile of each cycle
        for i in first:
            good = np.isin(flags["TEMP_QC"][i], ["1", "2"]) & np.isin(
                flags["PRES_QC"][i], ["1", "2"]
            )
            p, t = numbers["PRES"][i][good], numbers["TEMP"][i][good]
            order = np.argsort(p)
            p, t = p[order], t[order]
            at = (
                np.interp(LEVELS, p, t, left=np.nan, right=np.nan)
                if len(p) > 5
                else np.full(len(LEVELS), np.nan)
            )
            rows.append((path.split("/")[1], numbers["CYCLE_NUMBER"][i], numbers["JULD"][i], numbers["LONGITUDE"][i], numbers["LATITUDE"][i],
                         flags["POSITION_QC"][i], p[0] if len(p) else np.nan, *at))  # fmt: skip
    return pd.DataFrame(
        rows,
        columns=[
            "float",
            "cycle",
            "day",
            "lon",
            "lat",
            "position_qc",
            "shallowest",
            *(f"t{z}" for z in LEVELS),
        ],
    )


def sea_floor(zoom=3, across=(2, 3, 4), down=(5, 6)):
    """Height of the sea floor every 0.25° of latitude and 0.5° of longitude, read from map tiles."""

    def tile(x, y):
        pixels = imread(
            io.BytesIO(
                urllib.request.urlopen(f"{FLOOR}/{zoom}/{x}/{y}.png", timeout=60).read()
            )
        )
        return np.round(pixels[..., :3] * 255) @ [256, 1, 1 / 256] - 32768

    picture = np.block([[tile(x, y) for x in across] for y in down])
    lon, lat = np.meshgrid(np.arange(-60, 15.01, 0.5), np.arange(-75, -55.99, 0.25))
    size = 256 * 2**zoom  # pixels around the globe, in the Web Mercator projection
    column = (lon + 180) / 360 * size - 256 * across[0]
    row = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * size - 256 * down[0]
    return pd.DataFrame(
        dict(
            lon=lon.ravel(),
            lat=lat.ravel(),
            height_m=picture[row.astype(int), column.astype(int)].ravel(),
        )
    )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    raw = urllib.request.urlopen(
        f"{STORE}/idx/ar_index_global_prof.txt.gz", timeout=100
    ).read()
    index = pd.read_csv(
        io.BytesIO(gzip.decompress(raw)),
        comment="#",
        usecols=["file", "date", "latitude", "longitude"],
    ).dropna()
    when = pd.to_datetime(index["date"].astype("int64").astype(str), errors="coerce")
    inside = (
        (when >= START)
        & (when < END)
        & (index["latitude"] < NORTH)
        & index["longitude"].between(WEST, EAST)
    )
    folders = sorted({f.split("/profiles/")[0] for f in index["file"][inside]})
    paths = [f"{f}/{f.split('/')[1]}_prof.nc" for f in folders]
    print(len(paths), "floats", flush=True)
    with ThreadPoolExecutor(12) as pool:
        tracks = pd.concat(pool.map(whole_float, paths))
    tracks["day"] -= (START - EPOCH) / np.timedelta64(1, "D")
    tracks = tracks[tracks["day"].between(-600, 900)].dropna(subset=["day"])
    tracks.to_csv(HERE / "data/floats.csv", index=False, float_format="%.5f")
    sea_floor().to_csv(HERE / "data/floor.csv", index=False, float_format="%.2f")
    now = tracks[
        tracks["day"].between(0, 40)
        & (tracks["lat"] < NORTH)
        & tracks["lon"].between(WEST, EAST)
    ]
    print(
        tracks.shape,
        now.shape,
        now["position_qc"].value_counts().to_dict(),
        now.describe().round(2).to_string(),
    )
