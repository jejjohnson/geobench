"""Make `data/`: the speed of the glacier Sermeq Kujalleq (Jakobshavn) along its centre line, 2013 to 2025. A download, run once.

    PYTHONPATH=src uv run --no-project --with "zarr>=3,aiohttp,requests,fsspec,pyyaml" python reports/gp-glacier-speed/fetch_speed.py

The speeds are those of ITS_LIVE (NASA MEaSUREs), version 2: two satellite images of the same place, and how far the ice
moved between them. The files are public and need no login. The centre line follows the mean velocity downstream from the
fastest ice 60 km inland, and 97 places on it, one every 500 m, are read from the cube with all pairs of images. Only
pairs with at most 33 days between the two images are kept, since longer ones smear the summer.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ROOT = "https://its-live-data.s3.amazonaws.com"
TILE = "N60W040/ITS_LIVE_vel{}_EPSG3413_{}_X-150000_Y-2250000.zarr"
CUBE = f"{ROOT}/datacubes/v2-updated-october2024/" + TILE.format("", "G0120")
MEAN = f"{ROOT}/composites/annual/v2-updated-september2025/" + TILE.format(
    "ocity", "120m"
)
START = CONFIG[
    "start"
]  # x, and the range of y with the trunk of the glacier, m (EPSG:3413)
FIRST, LAST = (
    CONFIG["first"],
    CONFIG["last"],
)  # km along the line, from its start to near the front
LONGEST, SINCE = (
    CONFIG["longest"],
    CONFIG["since"],
)  # days between two images, and 15 March 2013 in days since 1970
FILL = CONFIG["fill"]


def centre_line(step=50.0, length=75_000.0):
    """Places (x, y) along the mean flow, `step` metres apart, and the mean speed on every fourth pixel for a map."""
    mean = zarr.open(MEAN, mode="r")
    x, y = mean["x"][:], mean["y"][:]
    east, north, speed = (
        np.nan_to_num(np.asarray(mean[name][:], float)) for name in ("vx0", "vy0", "v0")
    )
    column = np.abs(x - START[0]).argmin()
    trunk = (y > START[1][0]) & (y < START[1][1])
    at = np.array([x[column], y[np.where(trunk, speed[:, column], -1).argmax()]])
    line = [at]
    for _ in range(int(length / step)):
        # the velocity between four pixels
        c, r = (at[0] - x[0]) / 120, (y[0] - at[1]) / 120
        i, j = int(r), int(c)
        w = np.outer([1 - r + i, r - i], [1 - c + j, c - j])
        flow = np.array(
            [(w * part[i : i + 2, j : j + 2]).sum() for part in (east, north)]
        )
        at = at + step * flow / np.hypot(*flow)
        line.append(at)
    return np.array(line), dict(x=x[::4], y=y[::4], speed=speed[::4, ::4].astype("f4"))


def one_place(cube, x, y, place, along):
    """The speed along the line for every pair of images, m per year, NaN where the pair saw nothing."""
    r, c = np.abs(y - place[1]).argmin(), np.abs(x - place[0]).argmin()
    east, north = cube["vx"][:, r, c].astype("f4"), cube["vy"][:, r, c].astype("f4")
    return np.where(
        (east == FILL) | (north == FILL), np.nan, east * along[0] + north * along[1]
    )


if __name__ == "__main__":
    folder = Path(__file__).parent / "data"
    folder.mkdir(exist_ok=True)
    line, mean = centre_line()
    index = np.rint(np.arange(FIRST, LAST + 0.1, 0.5) * 20).astype(int)
    along = line[index + 20] - line[index - 20]
    along /= np.hypot(*along.T)[:, None]

    cube = zarr.open(CUBE, mode="r")
    x, y = cube["x"][:], cube["y"][:]
    day, apart = cube["mid_date"][:], cube["date_dt"][:]
    error = np.hypot(cube["vx_error"][:], cube["vy_error"][:]) / np.sqrt(2)
    satellite = np.char.add(
        cube["mission_img1"][:].astype("U2"), cube["satellite_img1"][:].astype("U2")
    )
    with ThreadPoolExecutor(12) as pool:
        speed = np.stack(
            list(
                pool.map(
                    lambda k: one_place(cube, x, y, line[index[k]], along[k]),
                    range(len(index)),
                )
            ),
            1,
        )

    keep = (
        (apart <= LONGEST)
        & (day > SINCE)
        & np.isfinite(speed).any(1)
        & np.isfinite(error)
    )
    keep = np.flatnonzero(keep)[np.argsort(day[keep], kind="stable")]
    names = sorted(set(satellite[keep]))
    pair, place = np.nonzero(np.isfinite(speed[keep]))
    np.savez_compressed(
        folder / "speed.npz",
        # one row for a pair of images
        day=day[keep], apart=apart[keep].astype("f4"), error=error[keep].astype("f4"), satellite=np.searchsorted(names, satellite[keep]).astype("u1"), names=names,
        # one row for a reading
        pair=pair.astype("i4"), place=place.astype("u1"), speed=speed[keep][pair, place].astype("f4"),
        # km inland of the last place, and where the places are
        inland=LAST - np.arange(FIRST, LAST + 0.1, 0.5), line=line[index],
    )  # fmt: skip
    np.savez_compressed(folder / "mean_speed.npz", **mean)
    print(json.dumps(dict(pairs=len(keep), readings=len(pair), satellites=names)))
