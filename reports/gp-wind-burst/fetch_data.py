"""How `data/` was made: the wind over the central Pacific in September and October 2026, from three kinds of instruments.

    PYTHONPATH=../../src uvx --python 3.13 --with netCDF4==1.7.4 --with pyyaml --with numpy==2.4.6 python fetch_data.py

Nothing here needs an account. Everything is inside 12.5° S to 12.5° N and 160° E to 150° W, for the days in `DAYS`.

- `data/speeds.npz`: wind speed from the radar altimeters of five satellites, one reading a second. A speed has no
  direction. Copernicus Marine, product WAVE_GLO_PHY_SWH_L3_NRT_014_001 (doi 10.48670/moi-00179), variable WIND_SPEED.
- `data/scatterometer.npz`: both components of the wind from ASCAT on Metop-B and Metop-C, on a grid of 0.25°. Copernicus
  Marine, product WIND_GLO_PHY_L3_NRT_012_002 (doi 10.48670/moi-00182).
- `data/buoys.npz`: both components from the moored buoys of the TAO array, one mean a day. NOAA PMEL, from CoastWatch's
  ERDDAP server, dataset pmelTaoDyW.

Winds point to where the air goes, so a positive east component is a westerly wind.
"""

import csv
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://s3.waw3-1.cloudferro.com"
WAVES = "mdl-native-05", "native/WAVE_GLO_PHY_SWH_L3_NRT_014_001/"
WINDS = "mdl-native-04", "native/WIND_GLO_PHY_L3_NRT_012_002/"
TAO = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/pmelTaoDyW.csv0?station,latitude,longitude,time,WU_422,WV_423,QWS_5401"
# without AltiKa and HY-2B, which never cross ASCAT within an hour in these days, and CFOSAT, which has no wind speed here
SATELLITES = CONFIG["satellites"]
SCATTEROMETERS = tuple(f"metop{m}-ascat-{way}" for m in "bc" for way in ("asc", "des"))
SOUTH, NORTH, WEST, EAST = (
    CONFIG["south"],
    CONFIG["north"],
    CONFIG["west"],
    CONFIG["east"],
)
# the first ten days are for the settings, the last ten for the map
DAYS = np.concatenate(
    [np.arange(a, a + 10) for a in map(np.datetime64, CONFIG["tens"])]
)
EPOCH = np.datetime64("2026-09-25T00")  # all hours count from here
BAD = (
    65536 | 131072 | 32768 | 8192
)  # two quality controls failed, land in the cell, no wind found


def read(address):
    for _ in range(5):
        try:
            with urllib.request.urlopen(address, timeout=120) as answer:
                return answer.read()
        except OSError as error:
            last = error
    raise last


def keys(bucket, prefix):
    return re.findall(
        r"<Key>(.*?)</Key>",
        read(f"{STORE}/{bucket}?list-type=2&prefix={prefix}").decode(),
    )


def since(seconds, start):
    """Seconds since `start` in hours since `EPOCH`."""
    return np.asarray(seconds, float) / 3600 - (
        EPOCH - np.datetime64(start)
    ) / np.timedelta64(1, "h")


def altimeters(pool):
    """(reading, 5): satellite, hour, latitude, longitude, speed."""
    wanted = []
    for s, name in enumerate(SATELLITES):
        for month in np.unique(DAYS.astype("datetime64[M]")):
            wanted.append(
                (
                    s,
                    f"{WAVES[1]}cmems_obs-wave_glo_phy-swh_nrt_{name}-l3_PT1S_202211/{str(month).replace('-', '/')}/",
                )
            )
    # a file starts within three hours before its readings, and its name holds the day
    days = {str(d).replace("-", "") for d in np.concatenate([DAYS, DAYS - 1])}
    files = [
        (s, key)
        for s, prefix in wanted
        for key in keys(WAVES[0], prefix)
        if key.split("_")[-3][:8] in days
    ]
    rows = []
    for (s, _), raw in zip(
        files,
        pool.map(lambda f: read(f"{STORE}/{WAVES[0]}/{f[1]}"), files),
        strict=True,
    ):
        with netCDF4.Dataset("memory", memory=raw) as nc:
            time, lat, lon, speed = (
                np.ma.filled(nc[n][:].astype(float), np.nan)
                for n in ("time", "latitude", "longitude", "WIND_SPEED")
            )
        rows.append(
            np.stack(
                [
                    np.full(len(time), s),
                    since(time, "2000-01-01T00"),
                    lat,
                    lon % 360,
                    speed,
                ],
                1,
            )
        )
    rows = np.concatenate(rows)
    hour, lat, lon, speed = rows.T[1:]
    keep = (
        (lat > SOUTH) & (lat < NORTH) & (lon > WEST) & (lon < EAST) & np.isfinite(speed)
    )
    keep &= np.isin(EPOCH.astype("datetime64[D]") + (hour // 24).astype(int), DAYS)
    rows = rows[keep]
    # a second can be in two files: keep one
    _, first = np.unique(np.round(rows[:, :2] * [1, 3600]), axis=0, return_index=True)
    print(
        "altimeters:",
        len(files),
        "files,",
        len(rows),
        "readings,",
        len(rows) - len(first),
        "twice",
    )
    return rows[np.sort(first)]


def scatterometers(pool):
    """(cell, 6): instrument, hour, latitude, longitude, east, north."""
    files = []
    for s, name in enumerate(SCATTEROMETERS):
        for day in DAYS:
            year, month, date = str(day).split("-")
            files += [
                (s, key)
                for key in keys(
                    WINDS[0],
                    f"{WINDS[1]}cmems_obs-wind_glo_phy_nrt_l3-{name}-0.25deg_P1D-i_202611/{year}/{month}/",
                )
                if f"_{year}{month}{date}" in key
            ]
    rows = []

    def cut(file):
        return read(f"{STORE}/{WINDS[0]}/{file[1]}")

    for i in range(0, len(files), 6):
        for (s, _), raw in zip(
            files[i : i + 6], pool.map(cut, files[i : i + 6]), strict=True
        ):
            with netCDF4.Dataset("memory", memory=raw) as nc:
                lat, lon = nc["latitude"][:].data, nc["longitude"][:].data % 360
                a, b = (
                    np.flatnonzero((lat > SOUTH) & (lat < NORTH)),
                    np.flatnonzero((lon > WEST) & (lon < EAST)),
                )
                part = {
                    n: nc[n][0, a.min() : a.max() + 1][:, b]
                    for n in (
                        "measurement_time",
                        "eastward_wind",
                        "northward_wind",
                        "wvc_quality_flag",
                    )
                }
            u = np.ma.filled(part["eastward_wind"], np.nan)
            good = np.isfinite(u) & (
                (np.ma.filled(part["wvc_quality_flag"], BAD) & BAD) == 0
            )
            la, lo = np.meshgrid(lat[a], lon[b], indexing="ij")
            columns = [
                np.full(good.sum(), s),
                since(part["measurement_time"][good], "1990-01-01T00"),
                la[good],
                lo[good],
                u[good],
                np.ma.filled(part["northward_wind"], np.nan)[good],
            ]
            rows.append(np.stack(columns, 1))
    rows = np.concatenate(rows)
    print("scatterometers:", len(files), "files,", len(rows), "cells")
    return rows


def buoys():
    """Station names, and (day, 5): station, hour, latitude, longitude, east, north."""
    ask = f"&time%3E={DAYS[0]}&time%3C={DAYS[-1] + 1}&longitude%3E={WEST}&longitude%3C={EAST}&latitude%3E={SOUTH}&latitude%3C={NORTH}"
    table = [
        r
        for r in csv.reader(io.StringIO(read(TAO + ask).decode()))
        if r[4] not in ("", "NaN") and r[5] not in ("", "NaN")
    ]
    names = sorted({r[0] for r in table})
    hours = [(np.datetime64(r[3][:-1]) - EPOCH) / np.timedelta64(1, "h") for r in table]
    rows = np.array(
        [
            [
                names.index(r[0]),
                h,
                float(r[1]),
                float(r[2]) % 360,
                float(r[4]),
                float(r[5]),
            ]
            for r, h in zip(table, hours, strict=True)
        ]
    )
    rows = rows[
        np.isin(EPOCH.astype("datetime64[D]") + (rows[:, 1] // 24).astype(int), DAYS)
    ]
    print(
        "buoys:",
        len(names),
        "stations,",
        len(rows),
        "days,",
        len(rows) - len(np.unique(rows[:, :2], axis=0)),
        "twice",
    )
    return np.array(names), rows


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    names, moored = buoys()
    save = lambda name, rows, kinds, **more: np.savez_compressed(
        folder / f"{name}.npz",
        **{
            k: v.astype(
                np.int8 if k in ("satellite", "instrument", "station") else np.float32
            )
            for k, v in zip(kinds, rows.T, strict=True)
        },
        **more,
    )
    save(
        "buoys", moored, ("station", "hour", "lat", "lon", "east", "north"), names=names
    )
    with ThreadPoolExecutor(16) as pool:
        save(
            "speeds",
            altimeters(pool),
            ("satellite", "hour", "lat", "lon", "speed"),
            names=np.array(SATELLITES),
        )
        save(
            "scatterometer",
            scatterometers(pool),
            ("instrument", "hour", "lat", "lon", "east", "north"),
            names=np.array(SCATTEROMETERS),
        )
