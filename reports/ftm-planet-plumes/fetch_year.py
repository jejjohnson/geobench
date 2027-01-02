"""Every orbit of TROPOMI in 2021, from the public copy on AWS. Not a stage: it reads
290 GB in about an hour, keeps the good readings in `raw/year/` (11 GB), and packs the
methane over land into `data/year/<month>.npz`, which DVC holds."""

import concurrent.futures as futures
import datetime as dt
import io
import re
import sys
import urllib.parse

import h5py
import numpy as np
from orbits import (
    HERE,
    LEAST,
    STEPS,
    corners,
    good,
    put,
    tiles,
    without_stripes,
)

from geobench.core.download import download
from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAME = re.compile(r"_(\d{5})_\d\d_\d{6}_")  # the number of the orbit
RAW, PACKED = HERE / "raw/year", HERE / "data/year"
RESULTS, INPUT, SIGHT = (
    f"PRODUCT/SUPPORT_DATA/{k}/"
    for k in ("DETAILED_RESULTS", "INPUT_DATA", "GEOLOCATIONS")
)
FIELDS = dict(
    x="PRODUCT/methane_mixing_ratio_bias_corrected",
    raw="PRODUCT/methane_mixing_ratio",
    sigma="PRODUCT/methane_mixing_ratio_precision",
    lat="PRODUCT/latitude",
    lon="PRODUCT/longitude",
    albedo=RESULTS + "surface_albedo_SWIR",
    nir=RESULTS + "surface_albedo_NIR",
    aerosol=RESULTS + "aerosol_optical_thickness_SWIR",
    chi2=RESULTS + "chi_square_SWIR",
    co=RESULTS + "carbonmonoxide_total_column",
    pressure=INPUT + "surface_pressure",
    rough=INPUT + "surface_altitude_precision",
    height=INPUT + "surface_altitude",
    u=INPUT + "eastward_wind",
    v=INPUT + "northward_wind",
    cloud=INPUT + "cloud_fraction_VIIRS_SWIR_IFOV",
    vza=SIGHT + "viewing_zenith_angle",
)
UNIT = dict(pressure=1e-2, co=1e3)  # hPa, mmol/m2
RADIUS = 6371.0  # km
EXACT = ("x", "raw", "lat", "lon")


def files(day):
    """The newest file of each orbit of a day."""
    ask = {"list-type": 2, "prefix": CONFIG["folder"].format(day=day)}
    page = download(CONFIG["bucket"] + "?" + urllib.parse.urlencode(ask)).decode()
    found = re.findall(r"<Key>([^<]+\.nc)</Key>", page)
    return list({NAME.search(k)[1]: k for k in sorted(found)}.values())


def keep(key):
    """One orbit: the readings of at least the quality `least`, a number each."""
    path = RAW / f"{NAME.search(key)[1]}.npz"
    if path.exists() or NAME.search(key)[1] in CONFIG["broken"]:
        return 0
    with h5py.File(io.BytesIO(download(CONFIG["bucket"] + key))) as f:
        quality = f["PRODUCT/qa_value"][0]
        there = f[FIELDS["x"]][0] < 1e5  # a hole is 9.97e36
        at = np.nonzero((quality >= CONFIG["least"]) & there)
        out = dict(row=at[0].astype("u2"), col=at[1].astype("u1"), qa=quality[at])
        out["surface"] = f[INPUT + "surface_classification"][0][at]
        for name, where in FIELDS.items():
            kind = "f4" if name in EXACT else "f2"
            out[name] = (f[where][0][at] * UNIT.get(name, 1)).astype(kind)
        kernel = f[RESULTS + "column_averaging_kernel"][0]
        out["kernel"] = kernel[..., -1][at].astype("f2")
        out["start"] = np.array(f.attrs["time_coverage_start"]).astype(str)
        out["shape"] = np.array(quality.shape)
    np.savez_compressed(path, **out)
    return len(at[0])


def middles(d, at):
    """Where the readings of each tile lie on average, in degrees."""
    ok = good(d)
    fields = [put(dict(d, p=p), "p", ok) for p in on_globe(d["lat"], d["lon"]).T]
    east, other, up = (np.nanmean(tiles(f, at), (1, 2)) for f in fields)
    north = np.degrees(np.arctan2(up, np.hypot(east, other)))
    return north.astype("f4"), np.degrees(np.arctan2(other, east)).astype("f4")


def published(d, plumes):
    """The row and column of each published plume that this orbit saw: the nearest
    reading, if it is near in space and in time."""
    start = np.datetime64(str(d["start"])[:19])
    late = (plumes["time"] - start) / np.timedelta64(1, "m")
    near = np.flatnonzero((late > 0) & (late < CONFIG["orbit_minutes"]))
    place, out = on_globe(d["lat"], d["lon"], RADIUS), []
    for k in near:
        target = on_globe(plumes["lat"][k], plumes["lon"][k], RADIUS)
        far = np.linalg.norm(place - target, axis=1)
        j = far.argmin()
        if far[j] < CONFIG["near"]:
            out.append((k, int(d["row"][j]), int(d["col"][j])))
    return np.array(out, int).reshape(-1, 3)


def pack(path):
    """The methane of one orbit over land, without stripes, in twentieths of a ppb; its
    tiles; and the plumes that others found in it."""
    d = dict(np.load(path))
    x = without_stripes(put(d, "x"))
    row, column = np.nonzero(np.isfinite(x))
    if not len(row):  # the whole orbit in clouds, or over the sea
        return dict(readings=0)
    at = corners(x)
    north, east = middles(d, at) if len(at) else (np.zeros(0), np.zeros(0))
    table = np.genfromtxt(
        HERE / "data/published.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding=None,
    )
    clock = [
        f"{a[:4]}-{a[4:6]}-{a[6:]}T{t}"
        for a, t in zip(table["date"].astype(str), table["time_UTC"], strict=True)
    ]
    plumes = dict(
        time=np.array(clock, "datetime64[s]"), lat=table["lat"], lon=table["lon"]
    )
    ok, size = good(d), CONFIG["cell"]
    # readings in each square of the globe, counted from the south and from 180 W
    square = [np.floor((d[k][ok] + o) / size) for k, o in (("lat", 90), ("lon", 180))]
    square = (square[0] * round(360 / size) + square[1]).astype(int)
    square, seen = np.unique(square, return_counts=True)
    return dict(
        orbit=int(path.stem),
        rows=int(d["shape"][0]),
        start=str(d["start"]),
        readings=len(row),
        row=row.astype("u2"),
        col=column.astype("u1"),
        gas=np.round((x[row, column] - LEAST) * STEPS).clip(0, 65535).astype("u2"),
        tile=at.astype("u2"),
        north=north,
        east=east,
        known=published(d, plumes),
        square=square.astype("i4"),
        seen=seen.astype("u2"),
    )


if __name__ == "__main__":
    first, last = (dt.date.fromisoformat(d) for d in CONFIG["days"])
    days = [first + dt.timedelta(k) for k in range((last - first).days + 1)]
    for folder in (RAW, PACKED):
        folder.mkdir(parents=True, exist_ok=True)
    with futures.ProcessPoolExecutor(CONFIG["workers"]) as pool:
        if "pack" not in sys.argv:
            for day in days:
                print(day, sum(pool.map(keep, files(day))), flush=True)
        months = {}
        for made in pool.map(pack, sorted(RAW.glob("*.npz")), chunksize=8):
            if made["readings"]:
                months.setdefault(made["start"][:7], []).append(made)
    for month, orbits in months.items():
        join = lambda k: np.concatenate([o[k] for o in orbits])
        ends = lambda k: np.cumsum([len(o[k]) for o in orbits])
        np.savez_compressed(
            PACKED / f"{month}.npz",
            **{k: np.array([o[k] for o in orbits]) for k in ("orbit", "rows", "start")},
            **{
                k: join(k)
                for k in (
                    "row",
                    "col",
                    "gas",
                    "tile",
                    "north",
                    "east",
                    "known",
                    "square",
                    "seen",
                )
            },
            **{f"{k}_ends": ends(k) for k in ("gas", "tile", "known", "square")},
        )
        print(month, len(orbits), ends("gas")[-1], ends("tile")[-1], ends("known")[-1])
