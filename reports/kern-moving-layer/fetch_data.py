"""The temperature under the surface at eight places on the equator, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/kern-moving-layer/fetch_data.py      # half a minute

Daily means of the moorings of NOAA's TAO/TRITON array on the equator in the Pacific, from NOAA's ERDDAP server, which needs
no account. A mooring has 8 to 13 thermometers in the upper 300 m, and not always at the same depths, so we draw straight
lines between them and read them off every 20 m. We keep a day if the first thermometer is at 5 m or above, the last at 300 m
or below, and no two neighbours are more than 45 m apart above 200 m.
"""

import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/pmelTaoDyT.csv?time,depth,T_20,QT_5020&array=%22TAO/TRITON%22&latitude=0.0&longitude={}.0"
CONFIG = read_settings(__file__)
PLACES = CONFIG["places"]  # degrees east
DEPTHS = np.arange(*CONFIG["depths"])
GOOD = {"1.0", "2.0"}  # NOAA's marks for a good reading


def profiles(east):
    """One row for each good day of a mooring: the place, days since 1970, and the temperature every 20 m."""
    days, out = {}, []
    for time, depth, warm, mark in list(
        csv.reader(
            io.StringIO(download(SERVER.format(east), tries=5, wait=20).decode())
        )
    )[2:]:
        if warm != "NaN" and mark in GOOD:
            days.setdefault(time[:10], {})[float(depth)] = float(warm)
    for day, seen in days.items():
        z = np.array(sorted(seen))
        if (
            z[0] <= 5
            and z[-1] >= 300
            and (z <= 300).sum() >= 8
            and np.diff(z[z <= 200]).max() <= 45
            and z[z <= 200][-1] >= 140
        ):
            out.append(
                (
                    east,
                    np.datetime64(day).astype(int),
                    *np.interp(DEPTHS, z, [seen[v] for v in z]),
                )
            )
    return np.array(out)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:  # the server refuses more at once
        rows = np.concatenate(list(pool.map(profiles, PLACES)))
    print({east: int((rows[:, 0] == east).sum()) for east in PLACES})
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/profiles.npz",
        east=rows[:, 0].astype(np.int16),
        day=rows[:, 1].astype(np.int32),
        depth=DEPTHS,
        temperature=np.round(1000 * rows[:, 2:]).astype(np.int16),
    )
