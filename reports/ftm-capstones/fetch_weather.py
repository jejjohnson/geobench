"""The wind at the two scenes of Tanager-1 and, for a year, at the well of chapter 11:
HRRR, ERA5 and the airports. Not a stage: `data.dvc` holds what it wrote, with
`uv run --with fsspec --with aiohttp`."""

import csv
import io
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import h5py
import numpy as np
import rasterio
import requests
from rasterio.warp import transform

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
MISSING = 9999


def part(url, first, last):
    """Some bytes of a file."""
    for _ in range(4):
        try:
            got = requests.get(
                url, headers={"Range": f"bytes={first}-{last}"}, timeout=60
            )
            got.raise_for_status()
            return got.content
        except requests.RequestException:
            continue
    raise OSError(url)


def airport(code, years):
    """Every report of an airport: when, the wind [m/s] and where it comes from."""
    when, speed, turn = [], [], []
    for year in years:
        text = download(f"{CONFIG['airports']}/{year}/{code}.csv").decode("latin-1")
        for row in csv.DictReader(io.StringIO(text)):
            a, _, _, v, good = row["WND"].split(",")
            if int(v) == MISSING or good in "37":  # the archive's marks for "wrong"
                continue
            when.append(np.datetime64(row["DATE"], "m"))
            speed.append(int(v) / 10)
            turn.append(np.nan if int(a) == 999 else int(a))
    return dict(when=np.array(when), wind=np.array(speed), turn=np.array(turn))


def hrrr(hour, middle):
    """Fields of one hour of HRRR on a square of cells around a place."""
    day, clock = hour.replace("-", "").split("T")
    url = f"{CONFIG['hrrr']}/hrrr.{day}/conus/hrrr.t{clock}z.wrfsfcf00.grib2"
    lines = download(f"{url}.idx").decode().splitlines()
    side, half = CONFIG["spacing"]
    out = {}
    for name, field in CONFIG["fields"].items():
        at = next(i for i, line in enumerate(lines) if f":{field}:" in line)
        first, last = (int(lines[i].split(":")[1]) for i in (at, at + 1))
        with (
            rasterio.MemoryFile(part(url, first, last - 1), ext=".grib2") as held,
            held.open() as f,
        ):
            x, y = transform("EPSG:4326", f.crs, [middle[1]], [middle[0]])
            row, column = f.index(x[0], y[0])
            row, column = int(row) - half + 1, int(column) - half + 1
            box = rasterio.windows.Window(column, row, side, side)
            out[name] = f.read(1, window=box)
            if name == "east":
                xs, ys = rasterio.transform.xy(
                    f.transform,
                    *np.meshgrid(
                        np.arange(row, row + side),
                        np.arange(column, column + side),
                        indexing="ij",
                    ),
                )
                lon, lat = transform(f.crs, "EPSG:4326", np.ravel(xs), np.ravel(ys))
                out["latitude"], out["longitude"] = (
                    np.reshape(v, (side, side)) for v in (lat, lon)
                )
    return out


def era5(job):
    """One variable of one month at the well, between the four cells around it."""
    code, month = job
    rule = CONFIG["well"]
    first = np.datetime64(month, "D")
    last = (np.datetime64(month) + 1).astype("datetime64[D]") - 1
    stem = month.replace("-", "")
    url = (
        f"{rule['store']}/{stem}/e5.oper.an.sfc.{code}.ll025sc."
        f"{str(first).replace('-', '')}00_{str(last).replace('-', '')}23.nc"
    )
    row, column = (90 - rule["at"][0]) * 4, rule["at"][1] % 360 * 4
    with (
        fsspec.filesystem("https").open(url, block_size=2**18) as file,
        h5py.File(file) as held,
    ):
        field = next(v for v in held.values() if v.ndim == 3)
        hours, (t, h, w) = field.shape[0], field.chunks
        r0, c0 = int(row) // h * h, int(column) // w * w
        if row + 1 >= r0 + h or column + 1 >= c0 + w:
            raise ValueError("the place lies between two blocks")
        where = [
            field.id.get_chunk_info_by_coord((k, r0, c0)) for k in range(0, hours, t)
        ]
        shuffled = field.shuffle
    parts = []
    for c in where:
        raw = zlib.decompress(part(url, c.byte_offset, c.byte_offset + c.size - 1))
        if shuffled:
            raw = np.frombuffer(raw, "u1").reshape(4, -1).T.tobytes()
        parts.append(np.frombuffer(raw, "<f4").reshape(t, h, w))
    field = np.concatenate(parts)[:hours]
    i, j = int(row), int(column)
    f, g = row - i, column - j
    at = lambda a, b: field[:, i + a - r0, j + b - c0]
    top = (1 - g) * at(0, 0) + g * at(0, 1)
    return (1 - f) * top + f * ((1 - g) * at(1, 0) + g * at(1, 1))


def scenes():
    out = {}
    for name, rule in CONFIG["scenes"].items():
        got = [hrrr(h, rule["middle"]) for h in rule["hours"]]
        for k in got[0]:
            out[f"{name}_{k}"] = np.array([g[k] for g in got])
        out[f"{name}_hours"] = np.array(rule["hours"], "datetime64[m]")
        for place, code in rule["airports"].items():
            seen = airport(code, [rule["hours"][0][:4]])
            day = np.datetime64(rule["hours"][0][:10])
            keep = seen["when"].astype("datetime64[D]") == day
            for k, v in seen.items():
                out[f"{name}_at_{place}_{k}"] = v[keep]
    np.savez_compressed(HERE / "data/weather.npz", **out)


def well():
    rule = CONFIG["well"]
    months = [str(np.datetime64(rule["from"]) + k) for k in range(rule["months"])]
    jobs = [(c, m) for c in rule["variables"].values() for m in months]
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(jobs, pool.map(era5, jobs), strict=True))
    out = {
        name: np.concatenate([got[c, m] for m in months]).astype("f4")
        for name, c in rule["variables"].items()
    }
    first = np.datetime64(f"{months[0]}-01T00", "h")
    out["hour"] = first + np.arange(len(out["east"]))
    seen = airport(rule["airport"]["code"], sorted({m[:4] for m in months}))
    keep = (seen["when"] >= first) & (seen["when"] <= out["hour"][-1])
    np.savez_compressed(
        HERE / "data/well_weather.npz",
        **out,
        **{f"airport_{k}": v[keep] for k, v in seen.items()},
    )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with ThreadPoolExecutor() as pool:
        for job in [pool.submit(scenes), pool.submit(well)]:
            job.result()
