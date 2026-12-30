"""Download the sea level along the tracks of six satellites over the southwest Atlantic, 11 to 16 June 2022.

    pixi run python reports/kern-many-points/fetch_data.py

No account is needed; it takes a minute. Copernicus Marine, along-track sea level, one reading a second
(SEALEVEL_GLO_PHY_L3_MY_008_062, doi 10.48670/moi-00146). It writes `data/tracks.npz`.
"""

import re
import tempfile
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2022/06/"
SATELLITES = CONFIG["satellites"]
DAYS = tuple(f"202206{day}" for day in range(*CONFIG["days"]))
SOUTH, NORTH, WEST, EAST = (
    CONFIG["south"],
    CONFIG["north"],
    CONFIG["west"],
    CONFIG["east"],
)


def read(address):
    for _ in range(5):
        try:
            with urllib.request.urlopen(address, timeout=120) as answer:
                return answer.read()
        except OSError as error:
            last = error
    raise last


def day(satellite, key):
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(read(f"{STORE}/{key}"))
        file.flush()
        with netCDF4.Dataset(file.name) as d:
            time, latitude, longitude, level = (
                np.ma.filled(d[c][:].astype(float), np.nan)
                for c in ("time", "latitude", "longitude", "sla_filtered")
            )
    longitude = (longitude + 180) % 360 - 180
    keep = (
        (latitude > SOUTH)
        & (latitude < NORTH)
        & (longitude > WEST)
        & (longitude < EAST)
        & np.isfinite(level)
    )
    return np.c_[
        np.full(keep.sum(), satellite),
        time[keep],
        longitude[keep],
        latitude[keep],
        100 * level[keep],
    ]


if __name__ == "__main__":
    jobs = []
    for s, name in enumerate(SATELLITES):
        keys = re.findall(
            "<Key>(.*?)</Key>",
            read(f"{STORE}?list-type=2&prefix={FOLDER.format(name)}").decode(),
        )
        jobs += [(s, key) for key in keys if key.split("_")[-2] in DAYS]
    table = np.concatenate([day(*job) for job in jobs])
    table = table[np.lexsort((table[:, 1], table[:, 0]))]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/tracks.npz",
        satellite=table[:, 0].astype(np.int8),
        time=table[:, 1],
        longitude=table[:, 2],
        latitude=table[:, 3],
        level=table[:, 4].astype(np.float32),
        names=np.array(SATELLITES),
    )
    print(
        len(jobs),
        "files,",
        len(table),
        "readings",
        np.bincount(table[:, 0].astype(int)),
    )
