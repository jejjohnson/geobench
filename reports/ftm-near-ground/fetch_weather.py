"""Writes `data/`: a year of weather near the ground, from open archives. Not a stage:
`data.dvc` holds what it wrote. It takes about six minutes, and needs
`uv run --with numcodecs --with aiohttp --with fsspec --with requests`."""

import asyncio
import csv
import io
import sys
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import aiohttp
import fsspec
import h5py
import numcodecs
import numpy as np
import requests
from pyproj import Proj

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
YEAR, PLACES = CONFIG["year"], CONFIG["places"]
HOURS = np.arange(f"{YEAR}-01-01T00", f"{YEAR + 1}-01-01T00", dtype="datetime64[h]")
SIDE = 150  # cells of HRRR in one file
MISSING = 9999


# ---- what people measured
def airport(name):
    """Every hourly report of an airport: when, the wind in m/s, where it comes from in
    degrees, and whether clouds cover more than half of the sky (-1: not said)."""
    url = f"{CONFIG['airports']}/{YEAR}/{PLACES[name]['airport']}.csv"
    rows = csv.DictReader(io.StringIO(download(url).decode("latin-1")))
    when, speed, turn, cloudy = [], [], [], []
    for row in rows:
        if row["REPORT_TYPE"].strip() != "FM-15":
            continue
        a, _, _, v, good = row["WND"].split(",")
        if int(v) == MISSING or good in "37":  # the archive's marks for "wrong"
            continue
        said = row["REM"].split(" RMK")[0].split()
        covered = any(w[:3] in ("BKN", "OVC") or w[:2] == "VV" for w in said)
        bare = any(w[:3] in ("CLR", "SKC", "FEW", "SCT") for w in said)
        when.append(np.datetime64(row["DATE"], "m"))
        speed.append(int(v) / 10)
        turn.append(np.nan if int(a) == 999 else int(a))
        cloudy.append(1 if covered else 0 if bare else -1)
    return dict(
        when=np.array(when),
        wind=np.array(speed, "f4"),
        turn=np.array(turn, "f4"),
        cloudy=np.array(cloudy, "i1"),
    )


def mast(name):
    """Means of five minutes, by the time they end: wind at 1.5 m and sunlight."""
    file = f"CRNS0101-05-{YEAR}-{PLACES[name]['mast']}.txt"
    text = download(f"{CONFIG['masts']}/{YEAR}/{file}").decode()
    rows = [line.split() for line in text.splitlines()]
    when = np.array(
        [f"{r[1][:4]}-{r[1][4:6]}-{r[1][6:]}T{r[2][:2]}:{r[2][2:]}" for r in rows],
        "datetime64[m]",
    )
    wind, sun = (np.array([float(r[k]) for r in rows], "f4") for k in (21, 10))
    wind[(wind < 0) | np.array([r[22] != "0" for r in rows])] = np.nan
    sun[(sun < -90) | np.array([r[11] != "0" for r in rows])] = np.nan
    return dict(when=when, wind=wind, sun=sun)


def balloons():
    """Every level of every balloon, one below the other, with the number of its balloon;
    and when each was let go."""
    rule = CONFIG["balloons"]
    file = zipfile.ZipFile(
        io.BytesIO(download(f"{rule['url']}/{rule['station']}-data.txt.zip"))
    )
    number = lambda text, by: np.nan if int(text) <= -8888 else int(text) / by
    let_go, levels, keep = [], [], False
    for line in file.read(file.namelist()[0]).decode("latin-1").splitlines():
        if line[0] == "#":
            hour, clock = int(line[24:26]), line[27:31]
            keep = int(line[13:17]) == YEAR and hour in (0, 12) and clock[:2] != "99"
            if not keep:
                continue
            day = np.datetime64(f"{YEAR}-{line[18:20]}-{line[21:23]}", "m")
            minutes = int(clock[:2]) * 60 + (int(clock[2:]) if clock[2:] != "99" else 0)
            # a balloon of 00 UTC is let go an hour before, on the day before
            early = 1440 if minutes - hour * 60 > 720 else 0
            let_go.append(day + minutes - early)
        elif keep:
            levels.append(
                [
                    len(let_go) - 1,
                    number(line[16:21], 1),  # m above the sea
                    number(line[9:15], 100),  # hPa
                    number(line[22:27], 10),  # degrees C
                    number(line[28:33], 10),  # per cent
                    number(line[40:45], 1),  # degrees
                    number(line[46:51], 10),  # m/s
                ]
            )
    levels = np.array(levels)
    ground = {i: levels[levels[:, 0] == i][0, 1] for i in range(len(let_go))}
    up = levels[:, 1] - np.array([ground[i] for i in levels[:, 0]])
    return dict(let_go=np.array(let_go), levels=levels[up <= rule["top"]])


# ---- ERA5
def _bytes(url, start, size):
    for _ in range(4):
        try:
            got = requests.get(
                url, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60
            )
            got.raise_for_status()
            return got.content
        except requests.RequestException:
            continue
    raise OSError(url)


def era5_month(job):
    """One variable of one month at every place, between the four cells around it."""
    name, month = job
    first = np.datetime64(f"{YEAR}-{month:02d}")
    last = (first + 1).astype("datetime64[D]") - 1
    stem = f"{YEAR}{month:02d}"
    code = CONFIG["era5"]["variables"][name]
    url = (
        f"{CONFIG['era5']['store']}/{stem}/e5.oper.an.sfc.{code}.ll025sc."
        f"{stem}0100_{str(last).replace('-', '')}23.nc"
    )
    spots = np.array([p["at"] for p in PLACES.values()])
    row, column = (90 - spots[:, 0]) * 4, (spots[:, 1] % 360) * 4
    with (
        fsspec.filesystem("https").open(url, block_size=2**18) as file,
        h5py.File(file) as held,
    ):
        field = next(v for v in held.values() if v.ndim == 3)
        hours, (t, h, w) = field.shape[0], field.chunks
        r0, c0 = int(row.min()) // h * h, int(column.min()) // w * w
        assert (
            row.max() + 1 < r0 + h and column.max() + 1 < c0 + w
        )  # one chunk holds all
        where = [
            field.id.get_chunk_info_by_coord((k, r0, c0)) for k in range(0, hours, t)
        ]
        shuffled = field.shuffle
    with ThreadPoolExecutor(8) as pool:
        raw = list(pool.map(lambda c: _bytes(url, c.byte_offset, c.size), where))
    parts = []
    for block in raw:
        block = zlib.decompress(block)
        if shuffled:
            block = np.frombuffer(block, "u1").reshape(4, -1).T.tobytes()
        parts.append(np.frombuffer(block, "<f4").reshape(t, h, w))
    field = np.concatenate(parts)[:hours]
    i, j = row.astype(int), column.astype(int)
    f, g = row - i, column - j
    at = lambda a, b: field[:, i + a - r0, j + b - c0]
    top = (1 - g) * at(0, 0) + g * at(0, 1)
    return name, month, (1 - f) * top + f * ((1 - g) * at(1, 0) + g * at(1, 1))


def era5():
    names = list(CONFIG["era5"]["variables"])
    jobs = [(n, m) for n in names for m in range(1, 13)]
    with ProcessPoolExecutor(8) as pool:
        got = {(n, m): a for n, m, a in pool.map(era5_month, jobs)}
    return {
        n: np.concatenate([got[n, m] for m in range(1, 13)]).astype("f4") for n in names
    }


# ---- HRRR
def hrrr_cells():
    """The row and the column of the nearest cell of each place, on HRRR's own map."""
    lay = Proj("+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +R=6371229")
    x0, y0 = lay(-122.719528, 21.138123)
    spots = np.array([p["at"] for p in PLACES.values()])
    x, y = lay(spots[:, 1], spots[:, 0])
    return np.stack([np.rint((y - y0) / 3000), np.rint((x - x0) / 3000)], 1).astype(int)


def _hrrr_some(job):
    """Files of HRRR, a few at a time: each a (number, url, hours in it)."""
    files, cells = job

    async def one(session, number, url, hours):
        for wait in range(6):
            try:
                async with session.get(url) as answer:
                    if answer.status in (403, 404):
                        return number, None
                    answer.raise_for_status()
                    raw = numcodecs.Blosc().decode(await answer.read())
                    break
            except (aiohttp.ClientError, TimeoutError):
                await asyncio.sleep(1 + wait)
        else:
            raise OSError(url)
        # some hours are kept in two bytes, whatever the store says of itself
        kind = "<f2" if len(raw) == hours * SIDE**2 * 2 else "<f4"
        field = np.frombuffer(raw, kind).reshape(hours, SIDE, SIDE)
        return number, field[:, cells[:, 0] % SIDE, cells[:, 1] % SIDE].astype("f4")

    async def all_of_them():
        slow = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
        few = aiohttp.TCPConnector(limit=40)
        async with aiohttp.ClientSession(
            trust_env=True, connector=few, timeout=slow
        ) as s:
            return await asyncio.gather(*[one(s, *f) for f in files])

    return asyncio.run(all_of_them())


def hrrr(path, times, hours):
    """What the files `path` (a name with {day}, {hour} and {square}) hold at every place,
    one row for each of `times`, and in it `hours` hours."""
    cells = hrrr_cells()
    out = np.full((len(times), hours, len(cells)), np.nan, "f4")
    squares = sorted({(int(r) // SIDE, int(c) // SIDE) for r, c in cells})
    for square in squares:
        mine = np.flatnonzero((cells // SIDE == square).all(1))
        files = []
        for k, t in enumerate(times):
            day, hour = str(t)[:10].replace("-", ""), str(t)[11:13]
            files.append(
                (k, path.format(day=day, hour=hour, square="%d.%d" % square), hours)
            )
        parts = [(files[k::12], cells[mine]) for k in range(12)]
        with ProcessPoolExecutor(4) as pool:
            for some in pool.map(_hrrr_some, parts):
                for k, values in some:
                    if values is not None:
                        out[k][:, mine] = values
    return out


def hrrr_now(name):
    field = CONFIG["hrrr"]["now"][name]
    path = f"{CONFIG['hrrr']['store']}/{{day}}/{{day}}_{{hour}}z_anl.zarr/{field}/{field}/{{square}}"
    return hrrr(path, HOURS, 1)[:, 0]


def hrrr_ahead(name):
    rule, field = CONFIG["hrrr"]["ahead"], CONFIG["hrrr"]["now"][name]
    path = f"{CONFIG['hrrr']['store']}/{{day}}/{{day}}_{{hour}}z_fcst.zarr/{field}/{field}/0.{{square}}"
    got = hrrr(path, HOURS[rule["run"] :: 24], 48)
    # the store begins with the hour after the run
    return got[:, [h - 1 for h in rule["hours"]]]


def save(name, **values):
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"data/{name}.npz", **values)
    print(name, {k: np.shape(v) for k, v in values.items()}, flush=True)


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["airports", "masts", "balloons", "era5", "hrrr"]
    if "airports" in wanted:
        names = [n for n, p in PLACES.items() if "airport" in p]
        with ThreadPoolExecutor(4) as pool:
            for n, got in zip(names, pool.map(airport, names), strict=True):
                save(f"airport_{n}", **got)
    if "masts" in wanted:
        names = [n for n, p in PLACES.items() if "mast" in p]
        with ThreadPoolExecutor(4) as pool:
            for n, got in zip(names, pool.map(mast, names), strict=True):
                save(f"mast_{n}", **got)
    if "balloons" in wanted:
        save("balloons", **balloons())
    if "era5" in wanted:
        save("era5", places=list(PLACES), hours=HOURS, **era5())
    if "hrrr" in wanted:
        now = {n: hrrr_now(n) for n in CONFIG["hrrr"]["now"]}
        ahead = {
            f"{n}_ahead": hrrr_ahead(n) for n in CONFIG["hrrr"]["ahead"]["variables"]
        }
        save("hrrr", places=list(PLACES), hours=HOURS, **now, **ahead)
