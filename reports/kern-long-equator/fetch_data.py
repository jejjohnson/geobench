"""Temperature at 100 m under the tropical Pacific, from Argo floats, into `data/floats.npz`.

    PYTHONPATH=src uv run --no-project --with netCDF4,shapely,numpy,pyyaml python reports/kern-long-equator/fetch_data.py

Half a minute. Run once; DVC keeps the result. The profiles are the daily files of the Pacific in Argo's public copy on AWS (no login),
with their adjusted values where there are any and only values with a good flag. The land of the maps is Natural Earth's.
"""

import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import netCDF4
import numpy as np
from shapely import contains_xy, union_all
from shapely.geometry import shape

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SERVER = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub/geo/pacific_ocean/"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
FIRST = dt.date.fromisoformat(CONFIG["first"])
ORIGIN = dt.date(1950, 1, 1)  # of the days in the files
(WEST, EAST), (SOUTH, NORTH) = CONFIG["longitudes"], CONFIG["latitudes"]


def fetch(address):
    with urlopen(address, timeout=120) as answer:
        return answer.read()


def profiles(number):
    """The float, place, day and temperature at the depth, for each profile of one day."""
    date = FIRST + dt.timedelta(number)
    with netCDF4.Dataset(
        "day", memory=fetch(SERVER + date.strftime("%Y/%m/%Y%m%d_prof.nc"))
    ) as f:
        lat, lon, day = (
            f[k][:].filled(np.nan) for k in ("LATITUDE", "LONGITUDE", "JULD")
        )
        lon = lon % 360
        inside = (lat >= SOUTH) & (lat <= NORTH) & (lon >= WEST) & (lon <= EAST)
        names, mode, found = (
            netCDF4.chartostring(f["PLATFORM_NUMBER"][:]),
            f["DATA_MODE"][:],
            [],
        )
        for n in np.flatnonzero(inside):
            kind = "_ADJUSTED" if mode[n] in (b"A", b"D") else ""
            p, t = (f[k + kind][n].filled(np.nan) for k in ("PRES", "TEMP"))
            good = np.isfinite(p) & np.isfinite(t)
            for k in ("PRES", "TEMP"):
                good &= np.isin(f[k + kind + "_QC"][n].filled(b"9"), [b"1", b"2"])
            order = np.argsort(p[good])
            p, t = p[good][order], t[good][order]
            below = np.searchsorted(p, CONFIG["depth"])
            if (
                0 < below < len(p)
                and p[below] - p[below - 1] <= CONFIG["gap"]
                and np.isfinite(day[n])
            ):
                found.append(
                    (
                        int(str(names[n]).strip()),
                        lon[n],
                        lat[n],
                        day[n] - (FIRST - ORIGIN).days,
                        np.interp(CONFIG["depth"], p, t),
                    )
                )
    return found


def land():
    """Which cells of the maps are land, northernmost row first."""
    parts = union_all(
        [shape(f["geometry"]).buffer(0) for f in json.loads(fetch(LAND))["features"]]
    )
    wide, high = CONFIG["cell"]
    lon = np.arange(WEST + wide / 2, EAST, wide)
    lat = np.arange(NORTH - high / 2, SOUTH, -high)
    lon, lat = np.meshgrid(lon, lat)
    return lon, lat, contains_xy(parts, (lon + 180) % 360 - 180, lat)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        rows = np.array(sum(pool.map(profiles, range(CONFIG["days"])), []))
    lon, lat, dry = land()
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/floats.npz",
        number=rows[:, 0].astype(int),
        lon=rows[:, 1],
        lat=rows[:, 2],
        day=rows[:, 3],
        temperature=rows[:, 4],
        map_lon=lon,
        map_lat=lat,
        land=dry,
    )
    print(len(rows), "profiles of", len(set(rows[:, 0])), "floats")
