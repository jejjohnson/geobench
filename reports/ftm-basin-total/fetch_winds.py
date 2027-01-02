"""Writes `data/winds.npz` and `data/layers.npz`: hourly winds of 2024 around the basin
from ERA5, near the ground for each hour, and on all low levels for a few days. Not a
stage: it takes some minutes, and needs `--with fsspec --with aiohttp`."""

import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fsspec
import h5py
import numpy as np
import requests

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
YEAR = CONFIG["year"]


def _bytes(url, start, size):
    for _ in range(5):
        try:
            got = requests.get(
                url, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=90
            )
            got.raise_for_status()
            return got.content
        except requests.RequestException:
            continue
    raise OSError(url)


def _block(url, info, shape, shuffled):
    block = zlib.decompress(_bytes(url, info.byte_offset, info.size))
    if shuffled:
        block = np.frombuffer(block, "u1").reshape(4, -1).T.tobytes()
    return np.frombuffer(block, "<f4").reshape(shape)


def window():
    """Rows (from the north) and columns (from Greenwich) of the box."""
    south, north, west, east = CONFIG["box"]
    rows = np.arange(round((90 - north) * 4), round((90 - south) * 4) + 1)
    return rows, np.arange(round((west + 360) * 4), round((east + 360) * 4) + 1)


def month(job):
    """One field near the ground for every hour of a month, in the box."""
    name, m = job
    stem = f"{YEAR}{m:02d}"
    last = (np.datetime64(f"{YEAR}-{m:02d}") + 1).astype("datetime64[D]") - 1
    code = CONFIG["surface"][name]
    url = (
        f"{CONFIG['store']}/e5.oper.an.sfc/{stem}/e5.oper.an.sfc.{code}.ll025sc."
        f"{stem}0100_{str(last).replace('-', '')}23.nc"
    )
    rows, columns = window()
    with (
        fsspec.filesystem("https").open(url, block_size=2**18) as file,
        h5py.File(file) as held,
    ):
        field = next(v for v in held.values() if v.ndim == 3)
        hours, chunk, shuffled = field.shape[0], field.chunks, field.shuffle
        _, h, w = chunk
        out = np.empty((hours, len(rows), len(columns)), "f4")
        corners = [
            (r, c)
            for r in range(rows[0] // h * h, rows[-1] + 1, h)
            for c in range(columns[0] // w * w, columns[-1] + 1, w)
        ]
        where = {
            (t, r, c): field.id.get_chunk_info_by_coord((t, r, c))
            for t in range(0, hours, chunk[0])
            for r, c in corners
        }
    for (t, r, c), info in where.items():
        block = _block(url, info, chunk, shuffled)[: hours - t]
        i = (rows >= r) & (rows < r + h)
        j = (columns >= c) & (columns < c + w)
        out[
            t : t + chunk[0],
            np.flatnonzero(i)[0] : np.flatnonzero(i)[-1] + 1,
            np.flatnonzero(j)[0] : np.flatnonzero(j)[-1] + 1,
        ] = block[:, rows[i] - r][:, :, columns[j] - c]
    return out


def moment(job):
    """One field on the low levels, at one hour."""
    name, m, d, hour = job
    day = f"{YEAR}{m:02d}{d:02d}"
    url = (
        f"{CONFIG['store']}/e5.oper.an.pl/{day[:6]}/e5.oper.an.pl."
        f"{CONFIG['levels'][name]}.ll025{'sc' if name == 'height' else 'uv'}."
        f"{day}00_{day}23.nc"
    )
    rows, columns = window()
    with (
        fsspec.filesystem("https").open(url, block_size=2**18) as file,
        h5py.File(file) as held,
    ):
        field = next(v for v in held.values() if v.ndim == 4)
        levels = held["level"][:]
        info = field.id.get_chunk_info_by_coord((hour, 0, 0, 0))
        chunk, shuffled = field.chunks, field.shuffle
    low = levels >= CONFIG["some"]["lowest"]
    block = _block(url, info, chunk, shuffled)[0]
    return levels[low], block[low][:, rows][:, :, columns]


if __name__ == "__main__":
    rows, columns = window()
    place = dict(lat=90 - rows / 4, lon=columns / 4 - 360)
    jobs = [(n, m) for n in CONFIG["surface"] for m in range(1, 13)]
    with ProcessPoolExecutor(CONFIG["workers"]) as pool:
        got = dict(zip(jobs, pool.map(month, jobs), strict=True))
    np.savez_compressed(
        HERE / "data/winds.npz",
        **place,
        **{
            n: np.concatenate([got[n, m] for m in range(1, 13)]).astype(
                "f2" if n != "pressure" else "f4"
            )
            for n in CONFIG["surface"]
        },
    )
    print("near the ground: done", flush=True)
    some = CONFIG["some"]
    times = [
        (m, d, h) for m in range(1, 13) for d in some["days"] for h in some["hours"]
    ]
    jobs = [(n, *t) for n in CONFIG["levels"] for t in times]
    with ProcessPoolExecutor(CONFIG["workers"]) as pool:
        got = dict(zip(jobs, pool.map(moment, jobs), strict=True))
    np.savez_compressed(
        HERE / "data/layers.npz",
        **place,
        level=got[jobs[0]][0],
        time=np.array(
            [np.datetime64(f"{YEAR}-{m:02d}-{d:02d}T{h:02d}") for m, d, h in times]
        ),
        **{
            n: np.stack([got[n, *t][1] for t in times]).astype("f4")
            for n in CONFIG["levels"]
        },
    )
