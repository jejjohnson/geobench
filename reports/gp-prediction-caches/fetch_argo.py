"""How `data/` was made: `python fetch_argo.py <folder for the downloads>` (about 4 GB, no account needed).

Salinity at 1,500 dbar of every Argo profile in the Pacific, as the float sent it and as an expert corrected it
later, for ten months: January and July of 2017 to 2021. The settings are fitted on January 2020, and the other nine
months are the test. The months were fixed before anything was fitted. And where the sea is deep enough, from ETOPO.
"""

import sys
import urllib.error
import urllib.request
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np
from model import HERE, on_sphere

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BUCKET = "https://argo-gdac-sandbox.s3.amazonaws.com/pub/geo/pacific_ocean/"
MONTHS = [
    (year, month) for year in range(*CONFIG["years"]) for month in CONFIG["months"]
]
DEPTH, REACH = CONFIG["depth"], CONFIG["reach"]  # dbar
TOPO = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo360.csv?altitude[(-60.5):30:(60.5)][(119.5):30:(290.5)]"
FIELDS = ("month", "name", "lat", "lon", "sent", "judged", "expert", "useless")


def download(url, path):
    if not path.exists():
        part = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, part)
        except urllib.error.HTTPError as problem:
            if problem.code == 404:  # a day without a file
                return None
            raise
        part.rename(path)
    return path


def at_depth(pressure, salinity):
    """Salinity at `DEPTH`, between the readings above and below, 0.001."""
    use = np.isfinite(pressure + salinity) & (abs(pressure - DEPTH) < REACH)
    p, s = pressure[use], salinity[use]
    order = np.argsort(p)
    inside = use.sum() > 1 and p.min() <= DEPTH <= p.max()
    return 1000 * np.interp(DEPTH, p[order], s[order]) if inside else np.nan


def profiles(path):
    with netCDF4.Dataset(path) as file:

        def read(name):
            return np.ma.filled(file[name][:].astype(float), np.nan)

        def flags(name):
            return np.ma.filled(file[name][:], b" ")

        pressure = read("PRES")
        names = netCDF4.chartostring(file["PLATFORM_NUMBER"][:]).astype(int)
        sent = list(map(at_depth, pressure, read("PSAL")))
        judged = list(map(at_depth, read("PRES_ADJUSTED"), read("PSAL_ADJUSTED")))
        # the flag of the salinity nearest to 1,500 dbar: 4 is "bad, can't be corrected"
        nearest = np.nanargmin(
            np.where(np.isfinite(pressure), abs(pressure - DEPTH), 1e9), axis=1
        )
        flag = flags("PSAL_ADJUSTED_QC")[np.arange(len(names)), nearest]
        expert = flags("DATA_MODE") == b"D"
        good = flags("POSITION_QC") == b"1"
        rows = [
            names,
            read("LATITUDE"),
            read("LONGITUDE") % 360,
            sent,
            judged,
            expert,
            flag == b"4",
        ]
        return np.stack(rows, axis=1)[good]


def choose(rows):
    """Our box without the Sea of Japan, and no sensor that is off by more than 0.1 from its surroundings."""
    name, lat, lon, sent = rows.T[:4]
    japan = (lat > 34) & (lat < 52) & (lon > 127) & (lon < 141.3)
    box = (lat > -40) & (lat < 60) & (lon > 120) & (lon < 290) & ~japan
    rows = rows[box & (sent > 33_800) & (sent < 35_200)]
    name, lat, lon, sent = rows.T[:4]
    where = on_sphere(lat, lon)
    near = where @ where.T
    near[name[:, None] == name] = -np.inf
    nearest = np.argpartition(-near, 20, axis=1)[:, :20]
    return rows[abs(sent - np.median(sent[nearest], axis=1)) < 100]


def deep(lat, lon, height):
    """Is the sea here deeper than 1,500 m, and not cut off from our box? `height` is every half degree, m."""
    row, column = (
        np.round((lat + 60.5) * 2).astype(int),
        np.round((lon - 119.5) * 2).astype(int),
    )
    japan = (
        (lat > 34)
        & (lat < 52)
        & (lon > 127)
        & (lon < 141.3)
        & ~((lat < 36) & (lon > 140))
    )
    caribbean = (
        ((lon > 261) & (lat > 17.5))
        | ((lon > 270) & (lat > 14))
        | ((lon > 276) & (lat > 8.8))
        | ((lon > 283) & (lat > 7))
    )
    indian = (
        ((lon < 130) & (lat < -8))
        | ((lon < 141) & (lat < -9.5))
        | ((lon < 147) & (lat < -30))
    )
    return (height[row, column.clip(0, height.shape[1] - 1)] < -1500) & ~(
        japan | caribbean | indian
    )


def maps(folder):
    """The places of the map in the figures, every 2 degrees, the ones every quarter degree, and the land."""
    height = np.loadtxt(download(TOPO, folder / "topo.csv"), delimiter=",", skiprows=2)[
        :, 2
    ].reshape(243, 343)
    out = dict(land=height[41:241, 1:341] > 0)
    for name, step in (("coarse", 2.0), ("fine", 0.25)):
        grid = np.meshgrid(
            np.arange(-40 + step / 2, 60, step),
            np.arange(120 + step / 2, 290, step),
            indexing="ij",
        )
        out[name] = deep(*grid, height)
    np.savez_compressed(HERE / "data/sea.npz", **out)
    print({k: int(v.sum()) for k, v in out.items()})


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    kept = []
    for year, month in MONTHS:
        days = range(1, monthrange(year, month)[1] + 1)
        files = [f"{year}{month:02d}{day:02d}_prof.nc" for day in days]
        with ThreadPoolExecutor(8) as pool:
            paths = list(
                pool.map(
                    lambda f: download(f"{BUCKET}{year}/{month:02d}/{f}", folder / f),
                    files,
                )
            )
        rows = choose(np.concatenate([profiles(path) for path in paths if path]))
        print(
            year,
            month,
            "days",
            sum(p is not None for p in paths),
            "profiles",
            len(rows),
            "floats",
            len(np.unique(rows[:, 0])),
            flush=True,
        )
        kept.append(np.column_stack([np.full(len(rows), 100 * year + month), rows]))
    kept = dict(zip(FIELDS, np.concatenate(kept).T, strict=True))
    whole = {"month": "i4", "name": "i4", "expert": "?", "useless": "?"}
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/argo.npz",
        **{k: v.astype(whole.get(k, "f8")) for k, v in kept.items()},
    )
    maps(folder)
