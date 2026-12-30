"""Weekly maps of the sea level between Hawaii and Mexico, from the web into `data/`. Run once; DVC keeps the result.

    python fetch_data.py      # about five minutes

NOAA's daily maps of the sea level anomaly from all altimeters, 0.25 degrees (`nesdisSSH1day` on NOAA CoastWatch's ERDDAP).
We keep every second cell in both directions, and one map a week, of the years 2018 to 2024.
"""

import tempfile
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.nc"
FIRST, WEEKS = np.datetime64(CONFIG["first"]), CONFIG["weeks"]


def maps(first, last):
    """All maps between two dates: days since 1970, latitude, longitude, metres."""
    where = f"?sla[({first}):1:({last})][(8.125):2:(36.125)][(-179.875):2:(-124.875)]"
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(download(SERVER + where, tries=5, wait=20))
        file.flush()
        with netCDF4.Dataset(file.name) as d:
            return (
                d["time"][:].filled() / 86400,
                d["latitude"][:].filled(),
                d["longitude"][:].filled(),
                d["sla"][:].filled(np.nan),
            )


if __name__ == "__main__":
    # some days are missing, so we read all days and take the closest one to each date
    wanted, days, sla = (FIRST + 7 * np.arange(WEEKS)).astype("datetime64[D]"), [], []
    for part in np.array_split(wanted, 28):
        day, lat, lon, level = maps(part[0], part[-1])
        take = [abs(np.floor(day) - d).argmin() for d in part.astype(int)]
        days.append(day[take]), sla.append(level[take])
    days, sla = np.concatenate(days), np.concatenate(sla)
    assert abs(np.floor(days) - wanted.astype(int)).max() <= 3, "a week without a map"
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/level.npz",
        day=days,
        latitude=lat,
        longitude=lon,
        level=np.where(np.isfinite(sla), np.round(1000 * sla), -32768).astype(np.int16),
    )
