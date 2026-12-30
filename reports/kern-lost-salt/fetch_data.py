"""Salinity and temperature of the Argo floats as they were sent, and what an expert said of them later, from the web into `data/`.

    pixi run python reports/kern-lost-salt/fetch_data.py      # half a minute. Run once; DVC keeps the result

Argo's public copy on AWS (`argo-gdac-sandbox`), one file for each ocean and day. No login. We keep profiles that an expert has
checked (delayed mode), and of them the readings whose pressure and temperature are good and whose salinity is good (flag 1) or
bad and beyond repair (flag 4).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SERVER = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub/geo"
CONFIG = read_settings(__file__)
OCEANS, WEST = CONFIG["oceans"], CONFIG["west"]
DAYS = [
    (year, month, day)
    for year in range(*CONFIG["years"])
    for month in CONFIG["months"]
    for day in CONFIG["days"]
]
SOUTH, NORTH = CONFIG["latitudes"]
PRESSURE, NEAR = np.arange(*CONFIG["pressure"], dtype=float), CONFIG["near"]


def raw(task):
    ocean, (year, month, day) = task
    return download(
        f"{SERVER}/{ocean}/{year}/{month:02d}/{year}{month:02d}{day:02d}_prof.nc"
    )


def readings(ocean, date, file):
    """Rows of float, date, latitude, longitude, pressure, temperature, salinity as sent, and whether it was rejected."""
    rows = []
    with netCDF4.Dataset("memory", memory=file) as d:
        number = lambda name: d[name][:].filled(np.nan).astype(float)
        flag = lambda name: d[name][:].filled(b" ")
        lat, lon = number("LATITUDE"), number("LONGITUDE")
        here = (
            (lat > SOUTH)
            & (lat < NORTH)
            & (lon < WEST.get(ocean, 360))
            & (flag("DATA_MODE") == b"D")
        )
        p, t, s, verdict = (
            number("PRES"),
            number("TEMP"),
            number("PSAL"),
            flag("PSAL_ADJUSTED_QC"),
        )
        use = (
            np.isfinite(p + t + s)
            & (flag("PRES_ADJUSTED_QC") == b"1")
            & (flag("TEMP_ADJUSTED_QC") == b"1")
            & np.isin(verdict, (b"1", b"4"))
        )
        for i in np.flatnonzero(here & use.any(1)):
            name = int(b"".join(d["PLATFORM_NUMBER"][i].compressed()))
            off = np.where(use[i], abs(p[i] - PRESSURE[:, None]), np.inf)
            for z, j in zip(PRESSURE, off.argmin(1), strict=True):
                if abs(p[i, j] - z) < NEAR and use[i, j]:
                    rows.append(
                        (
                            name,
                            date,
                            lat[i],
                            lon[i],
                            z,
                            t[i, j],
                            s[i, j],
                            verdict[i, j] == b"4",
                        )
                    )
    return rows


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    tasks, rows, ocean = [(o, day) for o in OCEANS for day in DAYS], [], []
    with ThreadPoolExecutor(
        8
    ) as pool:  # the files come side by side, and the HDF5 library reads one at a time
        for (o, (year, month, day)), file in zip(
            tasks, pool.map(raw, tasks), strict=True
        ):
            found = readings(o, 10000 * year + 100 * month + day, file)
            rows, ocean = rows + found, ocean + [o] * len(found)
    a = np.array(rows, float)
    print(len(a), "readings,", int(a[:, 7].sum()), "of them rejected")
    np.savez_compressed(
        HERE / "data/readings.npz",
        ocean=ocean,
        float=a[:, 0].astype(int),
        date=a[:, 1].astype(int),
        latitude=a[:, 2].astype(np.float32),
        longitude=a[:, 3].astype(np.float32),
        pressure=a[:, 4].astype(np.int16),
        temperature=a[:, 5].astype(np.float32),
        salinity=a[:, 6].astype(np.float32),
        rejected=a[:, 7] > 0,
    )
