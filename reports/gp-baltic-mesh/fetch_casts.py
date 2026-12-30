"""The salinity at the surface of the Baltic Sea from ship casts, from the web into `data/casts.npz`. Run once; DVC keeps it.

    pixi run python reports/gp-baltic-mesh/fetch_casts.py

The World Ocean Database of NOAA, one file a year for probes (`ctd`) and one for bottles (`osd`), from its public bucket
without an account. A cast counts if it has at least one good salinity in the top 5.5 m, and its value is their median.
A cast that is in both files, with the same place, time and value, is kept once.

- `casts.npz`: `lon`, `lat` (degrees), `day` (since 1770-01-01) and `salt`, a row per cast.
"""

import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
BUCKET = "https://noaa-wod-pds.s3.amazonaws.com/{year}/wod_{kind}_{year}.nc"
YEARS = range(*CONFIG["years"])
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
DEEPEST, LEVELS = (
    CONFIG["deepest"],
    CONFIG["levels"],
)  # m; no cast has more values than this above it


def surface(path):
    """(casts, 4): longitude, latitude, day and the median salinity of the top metres."""
    with netCDF4.Dataset(path) as file:
        lon, lat, day = (
            file[name][:].filled(np.nan) for name in ("lon", "lat", "time")
        )
        depths, values = (
            file[name][:].filled(0).astype(int)
            for name in ("z_row_size", "Salinity_row_size")
        )
        first_z, first_s = (np.r_[0, np.cumsum(sizes)] for sizes in (depths, values))
        found = []
        for i in np.flatnonzero(
            (lon > WEST) & (lon < EAST) & (lat > SOUTH) & (lat < NORTH)
        ):
            n = min(values[i], LEVELS)
            if n == 0 or values[i] != depths[i]:
                continue
            z = file["z"][first_z[i] : first_z[i] + n].filled(np.nan)
            salt = file["Salinity"][first_s[i] : first_s[i] + n].filled(np.nan)
            flag = file["Salinity_WODflag"][first_s[i] : first_s[i] + n].filled(9)
            good = (
                (z <= DEEPEST)
                & np.isfinite(salt)
                & (salt >= 0)
                & (salt < 40)
                & (flag == 0)
            )
            if good.any():
                found.append((lon[i], lat[i], day[i], np.median(salt[good])))
    return np.array(found).reshape(-1, 4)


def get(job):
    kind, year = job
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "year.nc"
        urllib.request.urlretrieve(BUCKET.format(kind=kind, year=year), path)
        return path.read_bytes()


def read(content):
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(content)
        file.flush()
        return surface(file.name)


if __name__ == "__main__":
    jobs = [(kind, year) for year in YEARS for kind in ("ctd", "osd")]
    with ThreadPoolExecutor(4) as pool:
        parts = [
            read(content) for content in pool.map(get, jobs)
        ]  # netCDF4 reads one file at a time
    casts = np.unique(np.vstack(parts).round(4), axis=0)
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(
        folder / "casts.npz",
        **dict(zip(("lon", "lat", "day", "salt"), casts.T, strict=True)),
    )
    print(len(casts), "casts")
