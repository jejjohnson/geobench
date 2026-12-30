"""Argo's temperature profiles south of Australia, from 42 to 62° S. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with netCDF4,numpy,pandas,gsw,pyyaml python fetch_data.py

One public source, no login: the Argo store on AWS. Of each cycle we take the first profile, on the way up, and only the
readings that Argo calls good. Each profile is read off at fixed pressures. The salinity is only used for the dynamic
height (the steric height of the water between 10 and 1,500 dbar), which no fit sees.
"""

import gzip
import io
import json
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gsw
import netCDF4
import numpy as np
import pandas as pd

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
ARGO = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
WEST, SOUTH, EAST, NORTH = CONFIG["frame"]
LEVELS = np.array(CONFIG["levels"], float)
EPOCH = np.datetime64("1950-01-01")
FIRST, LAST = (
    (np.datetime64(d) - EPOCH).astype(int) for d in (CONFIG["first"], CONFIG["last"])
)


def get(url):
    for _ in range(4):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            continue
    raise OSError(url)


def one_float(path):
    """Per cycle of a float: number, day, longitude, latitude, dynamic height in m, and the temperatures."""
    number = path.split("/")[1]
    try:
        raw = get(f"{ARGO}/dac/{path}/{number}_prof.nc")
    except urllib.error.HTTPError:
        return []
    rows = []
    with netCDF4.Dataset("memory", memory=raw) as f:
        if "PSAL_ADJUSTED" not in f.variables:
            return []
        text = lambda n: np.ma.filled(f[n][:], b" ").astype("S1").astype(str)
        numbers = lambda n: np.ma.filled(f[n][:].astype(float), np.nan)
        cycle, day, lat, lon = (
            numbers(n) for n in ("CYCLE_NUMBER", "JULD", "LATITUDE", "LONGITUDE")
        )
        way, where, when, mode = (
            text(n) for n in ("DIRECTION", "POSITION_QC", "JULD_QC", "DATA_MODE")
        )
        names = [n + "_ADJUSTED" for n in ("PRES", "TEMP", "PSAL")]
        values, flags = [numbers(n) for n in names], [text(n + "_QC") for n in names]
    for i in np.flatnonzero(np.r_[True, np.diff(cycle) != 0]):
        if (
            way[i] != "A"
            or mode[i] != "D"
            or where[i] not in "12"
            or when[i] not in "12"
        ):
            continue
        if not (
            WEST < lon[i] < EAST and SOUTH < lat[i] < NORTH and FIRST <= day[i] < LAST
        ):
            continue
        p, t, s = (v[i] for v in values)
        good = np.isfinite(p + t + s) & np.all(
            [np.isin(q[i], ["1", "2"]) for q in flags], 0
        )
        p, t, s = p[good], t[good], s[good]
        if (
            len(p) < 40
            or p.min() > LEVELS[0]
            or p.max() < LEVELS[-1]
            or np.any(np.diff(p) <= 0)
            or np.diff(p).max() > CONFIG["gap"]
        ):
            continue
        salt = gsw.SA_from_SP(s, p, lon[i], lat[i])
        fine = np.arange(10.0, 1501.0, 10.0)
        height = (
            gsw.geo_strf_dyn_height(
                np.interp(fine, p, salt),
                np.interp(fine, p, gsw.CT_from_t(salt, t, p)),
                fine,
                1500,
            )[0]
            / 9.81
        )
        rows.append(
            (int(number), day[i], lon[i], lat[i], height, *np.interp(LEVELS, p, t))
        )
    return rows


def coast():
    rings = []
    for shape in json.loads(get(LAND))["features"]:
        parts = shape["geometry"]["coordinates"]
        for polygon in (
            parts if shape["geometry"]["type"] == "MultiPolygon" else [parts]
        ):
            ring = np.array(polygon[0])
            if (
                (ring[:, 0] > WEST - 3)
                & (ring[:, 0] < EAST + 3)
                & (ring[:, 1] > SOUTH - 6)
                & (ring[:, 1] < NORTH + 4)
            ).any():
                rings.append(
                    np.clip(ring, [WEST - 4, SOUTH - 6], [EAST + 4, NORTH + 6])
                    .round(2)
                    .ravel()
                    .tolist()
                )
    return rings


if __name__ == "__main__":
    index = pd.read_csv(
        io.BytesIO(gzip.decompress(get(f"{ARGO}/idx/ar_index_global_prof.txt.gz"))),
        comment="#",
        usecols=["file", "date", "latitude", "longitude"],
    ).dropna()
    when = pd.to_datetime(
        index["date"].astype("int64").astype(str),
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    inside = (
        (when >= CONFIG["first"])
        & (when < CONFIG["last"])
        & index["latitude"].between(SOUTH, NORTH)
        & index["longitude"].between(WEST, EAST)
    )
    folders = sorted({f.split("/profiles/")[0] for f in index["file"][inside]})
    print(
        len(folders), "floats,", int(inside.sum()), "profiles in the index", flush=True
    )
    with ProcessPoolExecutor(8) as pool:  # netCDF4 can't read in several threads
        rows = np.array([row for part in pool.map(one_float, folders) for row in part])
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/profiles.npz", levels=LEVELS, float=rows[:, 0].astype(int), day=rows[:, 1], lon=rows[:, 2].astype(np.float32), lat=rows[:, 3].astype(np.float32),
        height=rows[:, 4].astype(np.float32), celsius=rows[:, 5:].astype(np.float32),
    )  # fmt: skip
    (HERE / "data/land.json").write_text(json.dumps(coast(), separators=(",", ":")))
    print(len(rows), "profiles of", len(np.unique(rows[:, 0])), "floats")
