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


FOLDER = "https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu"
READINGS = 19 * 24 * HOUR + 1
STATIONS = {  # latitude and longitude, degrees
    "21414": (48.937, 178.251), "21415": (50.176, 171.849), "32411": (4.936, -90.653), "32412": (-17.972, -86.392),
    "32413": (-7.4003, -93.4989), "43413": (10.840, -100.085), "46402": (51.068, -164.005), "46403": (52.649, -156.921),
    "46404": (45.858, -128.797), "46408": (49.624, -169.853), "46409": (55.300, -148.492), "46410": (57.617, -143.800),
    "46411": (39.328, -127.013), "46412": (32.455, -120.557), "46419": (48.7596, -129.6104), "51407": (19.620, -156.511),
    "51425": (-9.504, -176.230), "51426": (-22.9911, -168.1031), "52405": (12.881, 132.334),
}  # fmt: skip


def fetch(station, tries=8):
    """One file: day of the year, date (6 columns), metres of water, tide, difference, pressure."""
    for turn in range(tries):
        try:
            with urllib.request.urlopen(f"{FOLDER}/dart{station}_20110301to20110320_meter.txt", timeout=120) as answer:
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
    height, rest = (np.full(READINGS, MISSING, np.int32), np.full(READINGS, np.nan, np.float32))
    height[where] = np.where(seen, np.round(metres * 1e4), MISSING)
    rest[where] = np.where(seen, detided * 100, np.nan)
    return height, rest


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    height, rest = (np.stack(part) for part in zip(*(fetch(station) for station in STATIONS), strict=True))
    np.savez_compressed(HERE / "data/dart.npz", station=list(STATIONS), position=list(STATIONS.values()), tenth_mm=height, detided_cm=rest)
    print(dict(zip(STATIONS, (height == MISSING).sum(1).tolist(), strict=True)))
