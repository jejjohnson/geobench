"""The air of 2019 on boxes of 4 by 5 degrees: what blows through every wall in a day,
what storms lift, and how deep the air near the ground is stirred. It isn't a stage.

NASA's reanalysis MERRA-2, as the GEOS-Chem project puts it on its grid. A file a day is
read, added up into fewer layers, and thrown away. Run as

    uv run python fetch_winds.py
"""

import datetime as dt
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).resolve().parent
G, RD, RADIUS = CONFIG["gravity"], CONFIG["gas_constant"], CONFIG["radius"]
EDGES = np.array(CONFIG["layers"])  # the first of MERRA-2's layers in each of ours
LAT = np.array([-90, *np.arange(-88, 90, 4), 90.0])  # the walls between rows
DAY = 86400.0


def grab(day, kind):
    """One file of a day, in memory."""
    name = f"{day:%Y/%m}/MERRA2.{day:%Y%m%d}.{kind}.4x5.nc4"
    data = download(CONFIG["winds"] + name, tries=8)
    return netCDF4.Dataset(kind, memory=data)


def read(file, name):
    """A variable as (time, layer, row, column)."""
    return np.asarray(file[name][:], float)


def lump(x, axis=-3):
    """Add up MERRA-2's layers into ours."""
    return np.add.reduceat(x, EDGES[:-1], axis=axis)


def rounded(x, bits=12):
    """Fewer digits, so that the file packs well."""
    part, power = np.frexp(x)
    return np.ldexp(np.round(part * 2**bits) / 2**bits, power).astype(np.float32)


def flows(u, v, dp):
    """What blows through the east and the north wall of each box   [kg/s]."""
    tall = RADIUS * np.deg2rad(np.diff(LAT))  # m, north to south
    wide = RADIUS * np.cos(np.deg2rad(LAT[1:-1])) * 2 * np.pi / u.shape[-1]
    east = u * dp / G * tall[:, None]
    north = v * dp / G
    east = (east + np.roll(east, -1, -1)) / 2
    north = (north[..., 1:, :] + north[..., :-1, :]) / 2 * wide[:, None]
    return east, north


def day_of(day, every=False):
    """The flows of one day, its mean or each of its eight parts."""
    dyn, state = grab(day, "A3dyn"), grab(day, "I3")
    moist, hour = grab(day, "A3mstE"), grab(day, "A1")
    a, b = np.array(CONFIG["hybrid"]["a"]) * 100, np.array(CONFIG["hybrid"]["b"])
    wall = a[:, None, None] + b[:, None, None] * read(state, "PS")[:, None]  # Pa
    q, t = read(state, "QV"), read(state, "T")
    dp = (wall[:, :-1] - wall[:, 1:]) * (1 - q)  # Pa of dry air
    east, north = flows(read(dyn, "U"), read(dyn, "V"), dp)
    east, north, dry = lump(east), lump(north), lump(dp) / G
    if every:
        return dict(east=rounded(east), north=rounded(north), mass=rounded(dry, 20))
    thick = (
        RD * t * (1 + 0.61 * q) / G * np.log(wall[:, :-1] / np.maximum(wall[:, 1:], 1))
    )
    high = np.concatenate([0 * thick[:, :1], np.cumsum(thick, 1)], 1)[:, EDGES]  # m
    stirred = read(hour, "PBLH").reshape(8, 3, 1, *t.shape[-2:])
    inside = (stirred > high[:, None]).mean((0, 1))  # share of the day
    warm = lump(t * dp) / lump(dp)
    return dict(
        east=rounded(east.mean(0)),
        north=rounded(north.mean(0)),
        mass=rounded(dry[0], 20),  # kg/m2 at 00 UTC
        lifted=rounded(read(moist, "CMFMC").mean(0)[EDGES], 9),  # kg/m2/s
        shed=rounded(lump(read(dyn, "DTRAIN").mean(0)), 9),  # kg/m2/s, out of clouds
        stirred=rounded(inside, 7),
        warm=rounded(warm.mean(0), 9),  # K
        high=rounded(high.mean(0), 11),  # m
        lid=rounded(read(hour, "TROPPT").mean(0) / 100, 9),  # hPa, the tropopause
    )


def main():
    first = dt.date(CONFIG["year"], 1, 1)
    days = [
        first + dt.timedelta(d) for d in range(366)
    ]  # and the first of the next year
    with ProcessPoolExecutor(CONFIG["workers"], max_tasks_per_child=10) as pool:
        parts = list(pool.map(day_of, days))
        start = dt.date.fromisoformat(CONFIG["by_parts"]["from"])
        few = [start + dt.timedelta(d) for d in range(CONFIG["by_parts"]["days"] + 1)]
        fine = list(pool.map(day_of, few, [True] * len(few)))
    year = {k: np.stack([p[k] for p in parts]) for k in parts[0]}
    for k in year:
        if k != "mass":
            year[k] = year[k][:-1]
    np.savez_compressed(HERE / "data/winds.npz", lat=LAT, layers=EDGES, **year)
    np.savez_compressed(
        HERE / "data/winds_by_parts.npz",
        **{k: np.concatenate([p[k] for p in fine]) for k in fine[0]},
    )


if __name__ == "__main__":
    main()
