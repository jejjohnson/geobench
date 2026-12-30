"""The two records of the page. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,shapely,pyyaml python fetch_data.py

1. Birds counted from ships off New England, 1980 to 1988: the Cetacean and Seabird Assessment Program (CSAP) in the
   Atlantic Offshore Seabird Dataset Catalog of the USGS, archived by NCEI (accession 0115356, 91 MB).
2. Temperature of the sea from ships, casts and four moored buoys in the same waters, January 1984: ICOADS release 3.0,
   archived by NCEI (18 MB).
3. The coast: Natural Earth, 1:10 million, and places in the sea every 10 km.

None of them needs a login.
"""

import csv
import datetime as dt
import io
import json
import tempfile
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import netCDF4
import numpy as np
from shapely import contains_xy
from shapely.geometry import box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
NCEI = "https://www.ncei.noaa.gov/data"
BIRDS = f"{NCEI}/oceans/archive/arc0070/0115356/1.1/data/0-data/seabird_data_archive_NODC_30Dec2013.csv"
WATER = f"{NCEI}/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/1980/ICOADS_R3.0.0_1984-01.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
STRIP, MILE = (
    CONFIG["strip"],
    CONFIG["mile"],
)  # km: the width that is watched, and a nautical mile
NAMES = {
    "fulmar": "Northern Fulmar", "kittiwake": "Black-legged Kittiwake", "gannet": "Northern Gannet", "shearwater": "Greater Shearwater",
    "storm_petrel": "Wilson's Storm-petrel", "herring_gull": "Herring Gull", "black_backed_gull": "Great Black-backed Gull", "dovekie": "Dovekie",
}  # fmt: skip
SHIP, CAST, BUOY = (
    CONFIG["ship"],
    CONFIG["cast"],
    CONFIG["buoy"],
)  # platform types of ICOADS


def fetch(url):
    return urllib.request.urlopen(url, timeout=900).read()


def birds():
    """One row per transect of 15 minutes: cruise, number, day, place, km² watched, and the birds of each kind.

    The archive has one row per sighting. A transect without any bird at all is not in it: only its number is missing.
    """
    transects = defaultdict(list)
    for r in csv.DictReader(io.StringIO(fetch(BIRDS).decode("latin1"))):
        if r["dataset"] == "CSAP":
            transects[r["transect"]].append(r)
    rows, still = [], 0
    for name, seen in transects.items():
        first = seen[0]
        assert (
            len(
                {
                    (
                        r["observation_latitude"],
                        r["observation_longitude"],
                        r["transect_id"],
                    )
                    for r in seen
                }
            )
            == 1
        ), name
        assert {r["survey_width"] for r in seen} == {"300"}, name
        length = float(first["transect_distance"] or 0) * MILE
        if not length:  # the ship lay still: nobody knows how much sea was watched
            still += 1
            continue
        count = Counter()
        for r in seen:
            count[r["common_nm"]] += int(r["observation_count"])
        _, cruise, number = name.split("-")
        day = dt.date.fromisoformat(first["transect_start_date"]).toordinal()
        rows.append(
            (
                int(cruise),
                int(number),
                day,
                float(first["observation_latitude"]),
                float(first["observation_longitude"]),
                length * STRIP,
                *(count[n] for n in NAMES.values()),
            )
        )
    rows.sort()
    assert len({r[:2] for r in rows}) == len(rows)
    print(len(rows), "transects,", still, "without a distance")
    columns = np.array(rows, float).T
    whole = {
        k: columns[i].astype(int) for i, k in enumerate(("cruise", "number", "day"))
    }
    return (
        whole
        | dict(lat=columns[3], lon=columns[4], area=columns[5])
        | {n: columns[6 + i].astype(int) for i, n in enumerate(NAMES)}
    )


def water():
    """One row per report: place, day of January 1984 with its fraction, °C, and who measured (0 ship, 1 cast, 2 buoy)."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(fetch(WATER))
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            get = lambda name: np.ma.filled(nc[name][:].astype(float), np.nan)
            lat, lon, hour, temperature, kind = (
                get(name) for name in ("lat", "lon", "HR", "SST", "PT")
            )
            lon = np.where(lon > 180, lon - 360, lon)
            keep = (
                (lat > SOUTH)
                & (lat < NORTH)
                & (lon > WEST)
                & (lon < EAST)
                & np.isfinite(temperature)
                & np.isin(kind, SHIP + CAST + BUOY)
            )
            day = (
                np.array(
                    [
                        int(b"".join(d).decode()[-2:])
                        for d in np.ma.filled(nc["date"][keep])
                    ]
                )
                + np.nan_to_num(hour[keep]) / 24
            )
    who = np.select([np.isin(kind[keep], SHIP), np.isin(kind[keep], CAST)], [0, 1], 2)
    rows = np.column_stack(
        [
            lat[keep].round(2),
            lon[keep].round(2),
            day.round(3),
            temperature[keep].round(2),
            who,
        ]
    )
    # the buoys are in the archive from two sources, with the same hour and place: one row is enough
    _, first = np.unique(rows[:, [0, 1, 2, 4]], axis=0, return_index=True)
    rows = rows[np.sort(first)]
    print(
        {
            n: int((rows[:, 4] == k).sum())
            for k, n in enumerate(("ships", "casts", "buoys"))
        }
    )
    return dict(zip(("lat", "lon", "day", "temperature", "who"), rows.T, strict=True))


def coast():
    """The coastline (pieces of lon, lat in turn), and the sea every 10 km."""
    window = box(WEST, SOUTH, EAST, NORTH)
    land = unary_union(
        [
            shape(f["geometry"]).buffer(0).intersection(window)
            for f in json.loads(fetch(LAND))["features"]
            if shape(f["geometry"]).intersects(window)
        ]
    )
    pieces = []
    for part in getattr(land, "geoms", [land]):
        if part.area < 2e-4:
            continue
        line = np.array(part.simplify(0.006).exterior.coords)
        edge = (
            (abs(line[:, 0] - WEST) < 1e-6)
            | (abs(line[:, 0] - EAST) < 1e-6)
            | (abs(line[:, 1] - SOUTH) < 1e-6)
            | (abs(line[:, 1] - NORTH) < 1e-6)
        )
        runs = np.split(np.arange(len(line)), np.flatnonzero(edge[1:] & edge[:-1]) + 1)
        pieces += [line[run].round(3).ravel().tolist() for run in runs if len(run) > 1]
    lat, lon = np.meshgrid(
        np.arange(SOUTH, NORTH, 10 / 111.2),
        np.arange(WEST, EAST, 10 / 111.2 / np.cos(np.radians(42))),
        indexing="ij",
    )
    sea = ~contains_xy(land, lon.ravel(), lat.ravel())
    return pieces, np.column_stack([lat.ravel()[sea], lon.ravel()[sea]])


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    pieces, sea = coast()
    (folder / "land.json").write_text(json.dumps(pieces, separators=(",", ":")))
    np.savez_compressed(folder / "places.npz", sea=sea)
    np.savez_compressed(folder / "water.npz", **water())
    np.savez_compressed(folder / "transects.npz", **birds())
