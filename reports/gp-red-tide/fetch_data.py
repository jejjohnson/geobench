"""The four small records of the page. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with gsw==3.6.22,netCDF4,numpy,shapely,pyyaml python fetch_data.py

1. Water bottles from the Gulf coast of Florida, August 2018, with the cells of the alga Karenia brevis: NOAA's Harmful
   Algal BloomS Observing System, archived by NCEI (accession 0120767, version 8.8, 30 MB).
2. Oxygen and density at 69 stations of the cruise P18 in the tropical and South Pacific, 2008: the World Ocean Database
   of NOAA, one file with all profiles of the year (560 MB).
3. The day on which each tropical storm of the Atlantic formed, 1971 to 2025: IBTrACS, archived by NCEI (58 MB).
4. The coast: Natural Earth, 1:10 million, with the sea on a grid of 4 km and a line of places along the beach.

None of them needs a login.
"""

import csv
import datetime as dt
import io
import json
import tempfile
import urllib.request
from pathlib import Path

import gsw
import netCDF4
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
NCEI = "https://www.ncei.noaa.gov/data"
BOTTLES = f"{NCEI}/oceans/archive/arc0069/0120767/8.8/data/0-data/habsos_20240430.csv"
STORMS = f"{NCEI}/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
CASTS = f"{NCEI}/oceans/ncei/wod/2008/wod_ctd_2008.nc"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
FIRST, LAST = "2018/08/01", "2018/08/31"
SEASONS = CONFIG["seasons"]
P18 = CONFIG["p18"]  # the World Ocean Database's name of the cruise


def fetch(url):
    return urllib.request.urlopen(url, timeout=900).read()


def bottles():
    """One row per bottle: lat, lon, day of August, cells per litre, salinity."""
    rows = []
    for r in csv.DictReader(io.StringIO(fetch(BOTTLES).decode())):
        if r["STATE_ID"] != "FL" or not FIRST <= r["SAMPLE_DATE"] <= LAST:
            continue
        lat, lon, depth = (
            float(r["LATITUDE"]),
            float(r["LONGITUDE"]),
            float(r["SAMPLE_DEPTH"] or 0.5),
        )
        if SOUTH <= lat <= NORTH and WEST <= lon <= EAST and depth <= 1:
            rows.append(
                (
                    lat,
                    lon,
                    r["SAMPLE_DATE"],
                    r["SAMPLE_TIME"],
                    int(r["CELLCOUNT"]),
                    float(r["SALINITY"] or "nan"),
                )
            )
    # the same bottle can be in the file twice, once with its salinity and once without: that one sorts last
    rows.sort(key=lambda r: (*r[:5], np.isnan(r[5])))
    once = [r for k, r in enumerate(rows) if k == 0 or r[:5] != rows[k - 1][:5]]
    print(len(rows), "rows,", len(once), "bottles")
    return np.array([(r[0], r[1], int(r[2][-2:]), r[4], r[5]) for r in once])


def casts():
    """Oxygen (µmol/kg) and potential density (kg/m³ − 1000) every 5 m down to 1,000 m, and the place of each station."""
    grid = np.arange(5.0, 1001.0, 5.0)
    oxygen, density, place = [], [], []
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        urllib.request.urlretrieve(CASTS, file.name)
        with netCDF4.Dataset(file.name) as nc:
            cruise, lat, lon = (
                netCDF4.chartostring(nc["WOD_cruise_identifier"][:]),
                nc["lat"][:].filled(np.nan),
                nc["lon"][:].filled(np.nan),
            )
            names = ("z", "Temperature", "Salinity", "Oxygen")
            start = {
                n: np.r_[0, np.cumsum(nc[f"{n}_row_size"][:].filled(0).astype(int))]
                for n in names
            }
            for i in np.flatnonzero(
                (cruise == P18) & (lat > -40) & (np.diff(start["Oxygen"]) > 1000)
            ):
                column = {}
                for n in names:
                    part = slice(*start[n][i : i + 2])
                    good = nc[f"{n}_WODflag"][part].filled(9) == 0
                    column[n] = np.where(
                        good, nc[n][part].filled(np.nan).astype(float), np.nan
                    )
                ok = np.all([np.isfinite(v) for v in column.values()], 0)
                z, t, s, o = (column[n][ok] for n in names)
                # one cast is in the archive twice, a few metres apart
                again = any(abs(lat[i] - a) + abs(lon[i] - b) < 0.001 for a, b in place)
                if ok.sum() < 900 or z.min() > 5 or again:
                    continue
                salt = gsw.SA_from_SP(s, z, lon[i], lat[i])
                sigma = gsw.sigma0(salt, gsw.CT_from_t(salt, t, z))
                near = np.abs(z[None] - grid[:, None]).argmin(1)
                (
                    oxygen.append(o[near]),
                    density.append(sigma[near]),
                    place.append((lat[i], lon[i])),
                )
    print(len(place), "stations")
    return dict(
        depth=grid,
        oxygen=np.array(oxygen, "f4"),
        density=np.array(density, "f8"),
        place=np.array(place),
    )


def storms():
    """Year and day of the year (0 to 364) on which each storm first had winds of 34 knots or more."""
    first = {}
    for r in csv.DictReader(io.StringIO(fetch(STORMS).decode())):
        season, wind = r["SEASON"].strip(), r["USA_WIND"].strip()
        if (
            not season.isdigit()
            or not SEASONS[0] <= int(season) <= SEASONS[1]
            or r["TRACK_TYPE"].strip() != "main"
            or r["SID"] in first
        ):
            continue
        if (
            r["USA_STATUS"].strip() in ("TS", "SS", "HU", "SH")
            and wind
            and int(wind) >= 34
        ):
            day = dt.date.fromisoformat(r["ISO_TIME"][:10])
            length = (dt.date(day.year + 1, 1, 1) - dt.date(day.year, 1, 1)).days
            first[r["SID"]] = (
                int(season),
                int((day - dt.date(day.year, 1, 1)).days * 365 / length),
            )
    print(len(first), "storms")
    return np.array(list(first.values()), "i2")


def coast():
    """The coastline (pieces of lon, lat in turn), the sea every 4 km, and the outer beach every 5 km from 26.0° to 28.2° N."""
    window = box(WEST - 0.3, SOUTH - 0.3, EAST + 0.5, NORTH + 0.3)
    land = unary_union(
        [
            shape(f["geometry"]).buffer(0).intersection(window)
            for f in json.loads(fetch(LAND))["features"]
            if shape(f["geometry"]).intersects(window)
        ]
    )
    pieces = []
    for part in getattr(land, "geoms", [land]):
        line = np.array(part.exterior.coords)
        edge = (
            (abs(line[:, 0] - (WEST - 0.3)) < 1e-6)
            | (abs(line[:, 0] - (EAST + 0.5)) < 1e-6)
            | (abs(line[:, 1] - (SOUTH - 0.3)) < 1e-6)
            | (abs(line[:, 1] - (NORTH + 0.3)) < 1e-6)
        )
        runs = np.split(np.arange(len(line)), np.flatnonzero(edge[1:] & edge[:-1]) + 1)
        pieces += [line[run].round(3).ravel().tolist() for run in runs if len(run) > 1]
    lat, lon = np.meshgrid(
        np.arange(SOUTH, NORTH, 4 / 111.2),
        np.arange(WEST, EAST, 4 / 111.2 / np.cos(np.radians(27))),
        indexing="ij",
    )
    sea = ~contains_xy(land, lon.ravel(), lat.ravel())
    beach = []
    for north in np.arange(26.0, 28.21, 5 / 111.2 / np.cos(np.radians(28))):
        # from the open sea towards the coast, at a right angle to it
        far = LineString(
            [
                (-82.0 - (north - 26.0) * 0.6 - 0.9, north - 0.45),
                (-82.0 - (north - 26.0) * 0.6 + 0.9, north + 0.45),
            ]
        )
        hit = far.intersection(land)
        if not hit.is_empty:
            x, y = np.array(getattr(hit, "geoms", [hit])[0].coords)[0]
            beach.append((y, x))
    print(int(sea.sum()), "places in the sea,", len(beach), "on the beach")
    return (
        pieces,
        np.column_stack([lat.ravel()[sea], lon.ravel()[sea]]),
        np.array(beach),
    )


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    pieces, sea, beach = coast()
    (folder / "land.json").write_text(json.dumps(pieces, separators=(",", ":")))
    np.savez_compressed(folder / "places.npz", sea=sea, beach=beach)
    np.savez_compressed(
        folder / "bottles.npz",
        **dict(
            zip(("lat", "lon", "day", "cells", "salinity"), bottles().T, strict=True)
        ),
    )
    np.savez_compressed(folder / "storms.npz", first=storms())
    np.savez_compressed(folder / "casts.npz", **casts())
