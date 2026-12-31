"""The heat and the rain of every day in every cell round Iberia, from ERA5. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-iberia-cube && env PYTHONPATH=../../src:../xev-iberia-space-maxima uv run python fetch_cube.py

ERA5 is hourly and global: one variable has 700,000 maps for our years. Two open copies need no account. Google's has a file for each hour, so the 76 years of one place are in all of them. Open-Meteo's has the hours of six neighbours side by side, so we ask that one, and compare a few hours with the other.
"""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd
import urllib3
import xarray as xr
from fetch_data import iberia
from omfiles import OmFileReader

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
HOUR = pd.Timedelta("1h")
STEP = 0.25  # degrees, in both copies
GRAVITY = 9.80665
ROWS, COLUMNS = (
    slice(*(int(round((v + zero) / STEP)) + end for v, end in zip(CONFIG["box"][k], (0, 1), strict=True)))
    for k, zero in (("latitude", 90), ("longitude", 180))
)


class Bucket:
    """A file of an open bucket, as `omfiles` asks for it: in pieces that are kept, since the hours of a row of cells lie side by side."""

    def __init__(self):
        self.pool, self.kept = urllib3.PoolManager(), {}
        self.retries = urllib3.Retry(6, backoff_factor=1, status_forcelist=[500, 502, 503, 504])

    def size(self, path):
        return int(self.pool.request("HEAD", path, retries=self.retries).headers["Content-Length"])

    def piece(self, path, k):
        if k not in self.kept:
            block = CONFIG["block"]
            span = {"Range": f"bytes={k * block}-{(k + 1) * block - 1}"}
            answer = self.pool.request("GET", path, headers=span, retries=self.retries)
            if answer.status != 206:
                raise OSError(f"{path} answers {answer.status}")
            self.kept[k] = answer.data
        return self.kept[k]

    def cat_file(self, path, start, end, **_):
        block = CONFIG["block"]
        first = start // block
        parts = [self.piece(path, k) for k in range(first, (end - 1) // block + 1)]
        return b"".join(parts)[start - first * block : end - first * block]


def files(first, last):
    """The files that hold the hours from `first` up to `last`: the name of each, and which of its hours."""
    now = first
    while now < last:
        if now.year <= CONFIG["by_year"]:
            start, end, file = pd.Timestamp(now.year, 1, 1), pd.Timestamp(now.year + 1, 1, 1), f"year_{now.year}"
        else:
            k = (now - pd.Timestamp(0)) // HOUR // CONFIG["chunk"]
            start = pd.Timestamp(0) + k * CONFIG["chunk"] * HOUR
            end, file = start + CONFIG["chunk"] * HOUR, f"chunk_{k}"
        end = min(end, last)
        yield file, slice((now - start) // HOUR, (end - start) // HOUR)
        now = end


def read(name, file, rows, when):
    """Some rows of cells of one file."""
    # a new bucket each time, so that its pieces are forgotten
    reader = OmFileReader.from_fsspec(Bucket(), f"{CONFIG['hours']}/{name}/{file}.om")
    if when.stop > reader.shape[2]:
        raise ValueError(f"{name}/{file} has only {reader.shape[2]} hours")
    return reader[rows, COLUMNS, when]


def hours(name, first, last):
    """A variable in the box for the hours from `first` up to `last`: (latitude, longitude, hour)."""
    step = CONFIG["rows"]
    rows = [slice(a, min(a + step, ROWS.stop)) for a in range(ROWS.start, ROWS.stop, step)]
    # nearly all the time goes into waiting for the server, so many ask at once
    with ThreadPoolExecutor(CONFIG["threads"]) as pool:
        asked = [[pool.submit(read, name, file, r, when) for r in rows] for file, when in files(first, last)]
        parts = [np.concatenate([a.result() for a in some]) for some in asked]
    found = np.concatenate(parts, -1)
    if not np.isfinite(found).all():
        raise ValueError(f"{name} has holes between {first} and {last}")
    return found


def by_day(values):
    """The hours of each day on an axis of their own."""
    return values.reshape(*values.shape[:2], -1, 24)


def year(n):
    """The days of a year: the highest temperature of the hours, °C, and the rain in mm, once from midnight to midnight and once from morning to morning, and of the wettest 24 hours that end on the day."""
    start, stop, day = pd.Timestamp(n, 1, 1), pd.Timestamp(n + 1, 1, 1), pd.Timedelta("1D")
    warm = hours("temperature_2m", start, stop)
    # the rain of an hour is what fell in the hour before it
    wet = hours("precipitation", start - day + HOUR, stop + day + HOUR).astype(float)
    total = np.concatenate([np.zeros((*wet.shape[:2], 1)), np.cumsum(wet, -1)], -1)
    windows = total[..., 24:] - total[..., :-24]  # the first ends at midnight, when the year starts
    days = (stop - start) // day
    return dict(
        highest=by_day(warm).max(-1),
        rain=windows[..., 24 :: 24][..., :days],
        morning=windows[..., 24 + CONFIG["morning"] :: 24][..., :days],
        window=by_day(windows[..., 1 : 1 + 24 * days]).max(-1),
    )


def google(name, hour):
    """One hour of Google's copy in the box, from south to north."""
    about = json.loads(download(f"{CONFIG['maps']}/{name}/.zarray"))
    raw = download(f"{CONFIG['maps']}/{name}/{(pd.Timestamp(hour) - pd.Timestamp('1900-01-01')) // HOUR}.0.0")
    world = np.frombuffer(numcodecs.get_codec(about["compressor"]).decode(raw), about["dtype"]).reshape(about["chunks"][1:])
    return np.roll(world[::-1], world.shape[1] // 2, 1)[ROWS, COLUMNS]


def compare():
    """How far the two copies are apart, at most."""
    for hour in map(pd.Timestamp, CONFIG["checks"]):
        for key, ours, theirs in (
            ("highest", "temperature_2m", google("2m_temperature", hour) - 273.15),
            ("rain", "precipitation", 1000 * google("total_precipitation", hour)),
        ):
            off = np.abs(hours(ours, hour, hour + HOUR)[..., 0] - theirs).max()
            print(f"{hour} {key}: {off:.3f}, of {theirs.max():.1f}")
            if off > CONFIG["close"][key] + 1e-4:
                raise ValueError("the two copies are not the same")


def storm():
    """The hours of one storm over one cell, mm."""
    about = CONFIG["storm"]
    first, last = map(pd.Timestamp, about["hours"])
    lat, lon = ((about["place"][i] - CONFIG["box"][k][0]) / STEP for i, k in enumerate(("latitude", "longitude")))
    wet = hours("precipitation", first + HOUR, last + HOUR)[int(lat), int(lon)]
    (HERE / "data/storm.json").write_text(json.dumps(dict(start=str(first), rain=np.round(wet.astype(float), 1).tolist())))


if __name__ == "__main__":
    compare()
    first, last = CONFIG["years"]
    with ProcessPoolExecutor(CONFIG["at_once"]) as pool:
        years = []
        for n, found in zip(range(first, last + 1), pool.map(year, range(first, last + 1)), strict=True):
            years.append(found)
            print(n, {k: round(float(v.max()), 1) for k, v in found.items()}, flush=True)
    where = {k: np.arange(CONFIG["box"][k][0], CONFIG["box"][k][1] + STEP / 2, STEP) for k in ("latitude", "longitude")}
    time = pd.date_range(f"{first}-01-01", f"{last}-12-31", name="time")
    about = dict(
        highest=("degC", "highest temperature of the hours of the day, UTC"),
        rain=("mm", "rain from midnight to midnight, UTC"),
        morning=("mm", f"rain from {CONFIG['morning']} UTC to {CONFIG['morning']} UTC of the next day"),
        window=("mm", "rain of the wettest 24 hours that end on the day"),
    )
    cube = xr.Dataset(
        {
            k: (("time", "latitude", "longitude"), np.concatenate([y[k] for y in years], -1).transpose(2, 0, 1).astype("f4"), dict(units=unit, long_name=name))
            for k, (unit, name) in about.items()
        },
        coords={"time": time, **where},
        attrs={"source": "ERA5, Copernicus Climate Change Service, from the open copy of Open-Meteo"},
    )
    still = CONFIG["checks"][0]
    dims = ("latitude", "longitude")
    cube["height"] = dims, google("geopotential_at_surface", still) / GRAVITY, dict(units="m")
    cube["land"] = dims, google("land_sea_mask", still), dict(units="1")
    dry = cube.highest.isel(time=slice(1)).where(cube.land >= CONFIG["land"])
    cube["iberia"] = dims, iberia(dry).values
    (HERE / "data").mkdir(exist_ok=True)
    packed = dict(dtype="i2", zlib=True, complevel=4, shuffle=True, chunksizes=(365, 11, 19), _FillValue=-32768)
    scale = {k: packed | dict(scale_factor=0.05 if k == "highest" else 0.1) for k in about}
    storm()
    cube.to_netcdf(HERE / "data/cube.nc", engine="h5netcdf", encoding=scale)
    print(cube, int(cube.iberia.sum()), "cells of Iberia,", (HERE / "data/cube.nc").stat().st_size, "bytes")
