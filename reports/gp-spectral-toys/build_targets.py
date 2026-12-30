"""Turn the three raw downloads into the tables the fits read.

    python build_targets.py raw/        # writes tracks.csv, storms.csv, hottest_sea.csv, land.npz

raw/ is what download.sh leaves: jason/ (714 passes), oisst/ (2,040 chunks), tc/wp.csv and
land.geojson.
"""

import glob
import json
import re
import sys
from pathlib import Path

import netCDF4
import numcodecs
import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline

RAW, OUT = Path(sys.argv[1]), Path(__file__).resolve().parent
CORRECTIONS = [
    "model_dry_tropo_corr", "rad_wet_tropo_corr", "iono_corr_alt_ku", "sea_state_bias_ku",
    "inv_bar_corr", "hf_fluctuations_corr", "ocean_tide_sol1", "solid_earth_tide", "pole_tide",
    "mean_sea_surface",
]  # fmt: skip
FLAGS = ["surface_type", "rad_surf_type", "alt_echo_type", "rain_flag"]
OTHERS = [
    "time",
    "lat",
    "lon",
    "bathymetry",
    "swh_ku",
    "sig0_ku",
    "wind_speed_alt",
    "alt",
    "range_ku",
]


def land_rings():
    rings = []
    for feature in json.load(open(RAW / "land.geojson"))["features"]:
        shape = feature["geometry"]
        parts = (
            [shape["coordinates"]]
            if shape["type"] == "Polygon"
            else shape["coordinates"]
        )
        rings += [np.array(p[0], float)[:, :2] for p in parts]
    return rings


def is_land(rings, lon, lat):
    """Longitudes in -180 to 180."""
    points, inside = (
        np.column_stack([lon.ravel(), lat.ravel()]),
        np.zeros(lon.size, bool),
    )
    for ring in rings:
        near = (points >= ring.min(0)).all(1) & (points <= ring.max(0)).all(1)
        if near.any():
            inside[near] |= Outline(ring).contains_points(points[near])
    return inside.reshape(lon.shape)


def tracks():
    """One row for every 35 seconds (about 200 km) of deep tropical Pacific, from six cycles of ten days."""
    rows = []
    for name in sorted(glob.glob(str(RAW / "jason" / "*.nc"))):
        with netCDF4.Dataset(name) as data:
            read = lambda v: np.ma.filled(data.variables[v][:].astype(float), np.nan)
            table = pd.DataFrame({v: read(v) for v in OTHERS + FLAGS + CORRECTIONS})
        table["cycle"], table["satellite_pass"] = map(
            int, re.search(r"P(\d+)_(\d+)_", name).groups()
        )
        rows.append(table[(table.lat.abs() <= 20) & table.lon.between(130, 285)])
    t = pd.concat(rows, ignore_index=True)
    caribbean = (
        ((t.lat > 8.5) & (t.lon > 276.5))
        | ((t.lat > 13.5) & (t.lon > 268))
        | ((t.lat > 17) & (t.lon > 262))
    )
    t = t[
        ~caribbean
        & (t.surface_type == 0)
        & (t.rad_surf_type == 0)
        & (t.bathymetry < -1000)
    ]
    # height with every correction and no check at all: what the Student-t example uses
    t["raw_cm"] = 100 * (
        t["alt"] - t["range_ku"] - t[CORRECTIONS].sum(axis=1, skipna=False)
    )
    # the usual limits for one-second Jason data (the file's own quality flags are empty)
    good = (
        (t.rain_flag == 0) & (t.alt_echo_type == 0) & (t.raw_cm.abs() < 200) & t.swh_ku.between(0, 11)
        & t.sig0_ku.between(7, 30) & t.wind_speed_alt.between(0, 30) & t.iono_corr_alt_ku.between(-0.4, 0.04)
        & t.rad_wet_tropo_corr.between(-0.5, -0.001) & t.sea_state_bias_ku.between(-0.5, 0)
    )  # fmt: skip
    t["good_cm"] = t.raw_cm.where(good)
    t["block"] = np.floor(t.time / 35).astype(np.int64)
    keys = ["cycle", "satellite_pass", "block"]
    table = t.groupby(keys, sort=True).agg(
        longitude=("lon", "mean"), latitude=("lat", "mean"),
        sla_cm=("good_cm", "mean"), good_readings=("good_cm", "count"),
    )  # fmt: skip
    # the first reading as it came, checked or not (`first` would skip the empty ones)
    one = t[~t.duplicated(keys)].set_index(keys)
    table["rain"], table["raw_cm"] = one.rain_flag, one.raw_cm
    table["raw_passes_checks"] = one.good_cm.notna().astype(int)
    table["sla_cm"] = table.sla_cm.where(table.good_readings >= 20)
    table["x_1000km"] = (table.longitude - 206.5) * 0.11119
    table["y_1000km"] = table.latitude * 0.11119
    table = table.reset_index().drop(columns="block").round(5)
    table.to_csv(OUT / "tracks.csv", index=False)
    failed = ((table.raw_passes_checks == 0) & table.raw_cm.notna()).sum()
    print(
        "tracks",
        len(table),
        "sla",
        table.sla_cm.notna().sum(),
        "rain",
        table.rain.sum(),
        "raw",
        table.raw_cm.notna().sum(),
        "of which fail",
        failed,
    )


def storms(rings):
    """Births of tropical storms, 1980 to 2024, counted in one-degree cells of sea."""
    t = pd.read_csv(
        RAW / "tc" / "wp.csv",
        skiprows=[1],
        low_memory=False,
        keep_default_na=False,
        na_values=["", " "],
    )
    for column in ("SEASON", "LAT", "LON", "USA_WIND"):
        t[column] = pd.to_numeric(t[column], errors="coerce")
    t = t[(t.TRACK_TYPE == "main") & t.SEASON.between(1980, 2024) & (t.USA_WIND >= 34)]
    births = t.groupby(
        "SID", sort=False
    ).first()  # the first fix with a wind of 34 knots
    lon, lat = np.arange(100.5, 180), np.arange(0.5, 35)
    count = np.histogram2d(
        births.LAT, births.LON, [np.arange(0, 36), np.arange(100, 181)]
    )[0]
    fine = (np.arange(10) + 0.5) / 10 - 0.5
    sea = np.zeros(count.shape)
    for a in fine:
        for b in fine:
            sea += ~is_land(rings, *np.meshgrid(lon + a, lat + b)) / 100
    LON, LAT = np.meshgrid(lon, lat)
    table = pd.DataFrame({
        "longitude": LON.ravel(), "latitude": LAT.ravel(), "births": count.ravel().astype(int),
        "sea_area": (sea * np.cos(np.radians(LAT))).ravel(),
        "x_1000km": ((LON - 140) * 0.11119 * np.cos(np.radians(17.5))).ravel(),
        "y_1000km": ((LAT - 17.5) * 0.11119).ravel(),
    })  # fmt: skip
    print(
        "storms",
        len(births),
        "in box",
        count.sum(),
        "lost on land cells",
        table.births[table.sea_area < 0.3].sum(),
    )
    table[table.sea_area >= 0.3].round(5).to_csv(OUT / "storms.csv", index=False)


def hottest_sea():
    """The hottest day of each year, 2005 to 2024, at one-degree steps, 20 to 36 N and 46 to 74 W."""
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=2)
    names = sorted(glob.glob(str(RAW / "oisst" / "*.chunk")))
    years = np.array([int(Path(n).stem[:4]) for n in names])
    lat, lon = 0.125 + 0.25 * np.arange(180), -89.875 + 0.25 * np.arange(180)
    every = (
        np.arange(180) % 4 == 0
    )  # neighbours a quarter degree apart say the same thing
    i, j = every & (lat > 20) & (lat < 36), every & (lon > -74) & (lon < -46)
    maps = np.stack(
        [
            np.frombuffer(codec.decode(Path(n).read_bytes()), "<i2").reshape(180, 180)[
                np.ix_(i, j)
            ]
            for n in names
        ]
    )
    assert (maps != -999).all()
    LON, LAT = np.meshgrid(lon[j], lat[i])
    rows = []
    for year in np.unique(years):
        rows.append(pd.DataFrame({
            "year": year, "longitude": LON.ravel(), "latitude": LAT.ravel(),
            "hottest_c": maps[years == year].max(0).ravel() * 0.01,
            "x_1000km": ((LON + 60) * 0.11119 * np.cos(np.radians(28))).ravel(),
            "y_1000km": ((LAT - 28) * 0.11119).ravel(),
        }))  # fmt: skip
    pd.concat(rows).round(5).to_csv(OUT / "hottest_sea.csv", index=False)
    print("hottest sea", len(rows) * LON.size)


rings = land_rings()
np.savez_compressed(
    OUT / "land.npz",
    rings=np.concatenate([np.r_[r, [[np.nan, np.nan]]] for r in rings]),
)
tracks(), storms(rings), hottest_sea()
