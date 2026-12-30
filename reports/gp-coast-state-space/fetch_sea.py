"""Twenty years of hourly sea level and air pressure at twelve gauges, from the web into `data/`. Run once; DVC keeps
the result.

    pixi run python reports/gp-coast-state-space/fetch_sea.py

The sea level is NOAA's verified hourly record above mean sea level, from the ERDDAP server of CoastWatch, without an
account. It answers for less than 30 days at a time, so this is about 3,100 requests and a quarter of an hour. Pieces
that have arrived are kept in `data/pieces/` until all are there, so a run that stopped can start again.

The pressure is ERA5's mean sea level pressure every six hours, from two public copies without an account: WeatherBench 2
on 1.5 degrees until 7 January 2023, and ARCO-ERA5 on 0.25 degrees after it, averaged to the same 1.5 degrees.

- `sea.npz`: `level_mm` (hours, gauges) from `start`, with the value `missing` in the holes, and `pressure_hpa`
  (6 hours, gauges) from the same time.
"""

import json
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pandas as pd

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


START, STOP = pd.Timestamp(CONFIG["start"]), pd.Timestamp(CONFIG["stop"])
LEVEL = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/nosCoopsWLV60.csvp"
STORE = "https://storage.googleapis.com"
COARSE = f"{STORE}/weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
FINE = f"{STORE}/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
SWITCH = pd.Timestamp(CONFIG["switch"])
LAT = np.array(CONFIG["lat"])
LON = 360 - np.array(CONFIG["west"])
PIECES = model.HERE / "data/pieces"
MISSING = -32768


def get(url):
    for wait in (2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError as error:
            if (
                error.code == 404
            ):  # the server's answer for four weeks without a reading
                return b"time (UTC),waterLevel (m)\n"
            if wait is None:
                raise
            time.sleep(wait)
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def piece(job):
    """Four weeks of one gauge, in metres."""
    station, start = job
    file, stop = (
        PIECES / f"{station}_{start:%Y%m%d}.csv",
        min(start + pd.Timedelta("28D"), STOP),
    )
    if not file.exists():
        clock = "%Y-%m-%dT%H:%M:%SZ"
        answer = get(
            f"{LEVEL}?time,waterLevel&stationID=%22{station}%22&datum=%22MSL%22&time%3E={start.strftime(clock)}&time%3C{stop.strftime(clock)}"
        )
        part = file.with_suffix(".part")
        part.write_bytes(answer)
        part.rename(file)
    table = pd.read_csv(file, index_col=0)
    return pd.Series(
        table.iloc[:, 0].to_numpy(float),
        pd.to_datetime(table.index, utc=True),
        name=station,
    )


def levels():
    PIECES.mkdir(parents=True, exist_ok=True)
    stations = [station for station, _ in model.GAUGES.values()]
    jobs = [
        (station, start)
        for start in pd.date_range(START, STOP, freq="28D", inclusive="left")
        for station in stations
    ]
    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(piece, jobs))
    hours = pd.date_range(START, STOP, freq="h", inclusive="left", tz="UTC")
    columns = [
        pd.concat([p for p in parts if p.name == station]) for station in stations
    ]
    table = np.stack(
        [c[~c.index.duplicated()].reindex(hours).to_numpy() for c in columns], axis=1
    )
    return np.where(np.isfinite(table), np.round(1000 * table), MISSING).astype(
        np.int16
    )


def chunk(store, about, key):
    """One uncompressed chunk of the pressure, Pa."""
    values = numcodecs.get_codec(about["compressor"]).decode(
        get(f"{store}/mean_sea_level_pressure/{key}.0.0")
    )
    return np.frombuffer(values, about["dtype"]).reshape(about["chunks"])


def at_gauges(maps):
    """Straight lines between the points of a (..., longitude, latitude) map of 1.5 degrees that starts at 0° E, 90° S; hPa."""
    i, j = ((LAT + 90) / 1.5).astype(int), (LON / 1.5).astype(int)
    a, b = (LAT + 90) / 1.5 - i, LON / 1.5 - j
    south = (1 - b) * maps[..., j, i] + b * maps[..., j + 1, i]
    north = (1 - b) * maps[..., j, i + 1] + b * maps[..., j + 1, i + 1]
    return ((1 - a) * south + a * north) / 100


def to_coarse(fine):
    """The means of a (latitude from north, longitude) map of 0.25 degrees over boxes of 1.5 degrees, near the coast only."""
    out, side, weight = (
        np.full((240, 121), np.nan),
        np.arange(-3, 4),
        np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 6,
    )
    for i in range(int((LAT.min() + 90) / 1.5), int((LAT.max() + 90) / 1.5) + 2):
        for j in range(int(LON.min() / 1.5), int(LON.max() / 1.5) + 2):
            out[j, i] = weight @ fine[720 - 6 * i + side][:, 6 * j + side] @ weight
    return out


def pressures():
    about = {
        store: json.loads(get(f"{store}/mean_sea_level_pressure/.zarray"))
        for store in (COARSE, FINE)
    }
    six = pd.date_range(START, STOP, freq="6h", inclusive="left")
    number = ((six - pd.Timestamp("1959-01-01")) // pd.Timedelta("6h")).to_numpy()
    size = about[COARSE]["chunks"][0]
    old = six < SWITCH
    groups = np.unique(number[old] // size)
    with ThreadPoolExecutor(12) as pool:
        early = np.concatenate(
            list(pool.map(lambda k: at_gauges(chunk(COARSE, about[COARSE], k)), groups))
        )
        hours = (six[~old] - pd.Timestamp("1900-01-01")) // pd.Timedelta("1h")
        late = list(
            pool.map(
                lambda k: at_gauges(to_coarse(chunk(FINE, about[FINE], k)[0])), hours
            )
        )
    return np.concatenate(
        [early[number[old] - groups[0] * size], np.stack(late)]
    ).astype(np.float32)


if __name__ == "__main__":
    found = dict(
        level_mm=levels(),
        pressure_hpa=pressures(),
        start=str(START.date()),
        missing=MISSING,
    )
    np.savez_compressed(model.HERE / "data/sea.npz", **found)
    shutil.rmtree(PIECES)
    print(
        {k: np.shape(v) for k, v in found.items()},
        (model.HERE / "data/sea.npz").stat().st_size,
    )
