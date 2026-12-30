"""Make `data/`: the deep-ocean recorders of 1 to 20 March 2011, from NOAA, without an account.

    pixi run python reports/gp-tide-stream/fetch_data.py

Writes `data/dart.npz`: every recorder with a reading each 15 s, in tenths of a millimetre, with the height that
NOAA got after it had taken the tide off, and where the recorder is. Station 46407 is left out, since 36,000 of its
readings in the quiet days are zero. The server often answers 503, so every file is tried a few times.
"""

import re
import time
import urllib.request

import numpy as np
from model import HERE, HOUR, MISSING

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDER = "https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu"
READINGS = CONFIG["days"] * 24 * HOUR + 1
STATIONS = CONFIG["stations"]  # fmt: skip


def fetch(station, tries=8):
    """One file: day of the year, date (6 columns), metres of water, tide, difference, pressure."""
    for turn in range(tries):
        try:
            with urllib.request.urlopen(
                f"{FOLDER}/dart{station}_20110301to20110320_meter.txt", timeout=120
            ) as answer:
                text = answer.read().decode()
            break
        except OSError:
            if turn == tries - 1:
                raise
            time.sleep(10 * (turn + 1))
    text = re.sub(r"^#.*\n", "", text, flags=re.M)
    day, metres, detided = np.loadtxt(text.splitlines(), usecols=(0, 7, 9)).T
    where = np.round((day - 60) * 24 * HOUR).astype(int)
    seen = (metres > 0) & (metres < 9000)  # 0 and 9999 mark a missing reading
    height, rest = (
        np.full(READINGS, MISSING, np.int32),
        np.full(READINGS, np.nan, np.float32),
    )
    height[where] = np.where(seen, np.round(metres * 1e4), MISSING)
    rest[where] = np.where(seen, detided * 100, np.nan)
    return height, rest


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    height, rest = (
        np.stack(part)
        for part in zip(*(fetch(station) for station in STATIONS), strict=True)
    )
    np.savez_compressed(
        HERE / "data/dart.npz",
        station=list(STATIONS),
        position=list(STATIONS.values()),
        tenth_mm=height,
        detided_cm=rest,
    )
    print(dict(zip(STATIONS, (height == MISSING).sum(1).tolist(), strict=True)))
