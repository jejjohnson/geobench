"""Daily maps of the sea level in the western Gulf of Mexico, while three eddies crossed it, from the web into `data/`.

    pixi run python reports/kern-lost-dates/fetch_data.py      # a minute. Run once; DVC keeps the result

NOAA's daily maps of the sea level anomaly from all altimeters, 0.25 degrees (`nesdisSSH1day` on NOAA CoastWatch's ERDDAP).
No login.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nesdisSSH1day.nc"
CONFIG = read_settings(__file__)
EDDIES = CONFIG["eddies"]


def maps(dates):
    first, last = dates
    where = f"?sla%5B({first}):1:({last})%5D%5B(21.125):(28.375)%5D%5B(-97.875):(-87.125)%5D"
    with netCDF4.Dataset(
        "memory", memory=download(SERVER + where, tries=5, wait=20)
    ) as d:
        return (
            np.floor(d["time"][:].filled() / 86400).astype(int),
            d["latitude"][:].filled(),
            d["longitude"][:].filled(),
            d["sla"][:].filled(np.nan),
        )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    out = {}
    with ThreadPoolExecutor(2) as pool:  # the server does not like more at once
        for name, (day, lat, lon, level) in zip(
            EDDIES, pool.map(maps, EDDIES.values()), strict=True
        ):
            print(
                name,
                level.shape,
                "days without a map:",
                day[-1] - day[0] + 1 - len(day),
            )
            out |= {
                f"day_{name}": day,
                f"level_{name}": np.where(
                    np.isfinite(level), np.round(1000 * level), -32768
                ).astype(np.int16),
            }  # mm
    np.savez_compressed(HERE / "data/gulf.npz", latitude=lat, longitude=lon, **out)
