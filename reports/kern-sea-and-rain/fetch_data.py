"""Two maps for every month over the tropical Pacific, from the web into `data/`: how warm the sea was, and how much it rained.

    pixi run python reports/kern-sea-and-rain/fetch_data.py      # two minutes. Run once; DVC keeps the result

1. The sea surface temperature on a grid of 2 degrees: NOAA's Extended Reconstructed SST, version 5, from CoastWatch's ERDDAP.
2. The rain on a grid of 2.5 degrees: GPCP, version 2.3, monthly, from NCEI. One small file a month, from 1979 on. It is
   made from satellites and rain gauges, without the sea surface temperature of (1).

Neither needs a login.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FIRST, LAST = CONFIG["first"], CONFIG["last"]  # years
SOUTH, NORTH, WEST, EAST = CONFIG["box"]
SEA = f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiErsstv5.nc?sst%5B({FIRST}-01-15):1:({LAST}-12-15)%5D%5B(0.0)%5D%5B({SOUTH}):({NORTH})%5D%5B({WEST}):({EAST})%5D"
RAIN = "https://www.ncei.noaa.gov/data/global-precipitation-climatology-project-gpcp-monthly/access/{}/"


def sea():
    with netCDF4.Dataset("memory", memory=download(SEA)) as nc:
        when = netCDF4.num2date(nc["time"][:], nc["time"].units)
        assert [(t.year, t.month) for t in when] == [
            (y, m) for y in range(FIRST, LAST + 1) for m in range(1, 13)
        ]
        return (
            np.ma.filled(nc["sst"][:, 0].astype(float), np.nan),
            nc["latitude"][:].data,
            nc["longitude"][:].data,
        )


def names(year):
    """The files of a year, by month. Their names end with the day on which they were made."""
    found = re.findall(
        r'href="(gpcp_v02r03_monthly_d(\d{6})_c\d+\.nc)"',
        download(RAIN.format(year)).decode(),
    )
    return [RAIN.format(year) + name for name, _ in sorted(found, key=lambda f: f[1])]


def rain(url):
    with netCDF4.Dataset("memory", memory=download(url)) as nc:
        lat, lon = nc["latitude"][:].data, nc["longitude"][:].data
        i, j = (lat >= SOUTH) & (lat <= NORTH), (lon >= WEST) & (lon <= EAST)
        return (
            np.ma.filled(nc["precip"][0].astype(float), np.nan)[np.ix_(i, j)],
            lat[i],
            lon[j],
        )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        warm = pool.submit(sea)
        files = [u for y in pool.map(names, range(FIRST, LAST + 1)) for u in y]
        assert len(files) == 12 * (LAST - FIRST + 1), len(files)
        maps = list(pool.map(rain, files))
        sst, lat, lon = warm.result()
    wet = np.stack([m[0] for m in maps])
    print(
        sst.shape,
        wet.shape,
        np.nanmin(sst),
        np.nanmax(sst),
        np.nanmin(wet),
        np.nanmax(wet),
    )
    np.savez_compressed(
        HERE / "data/months.npz",
        first=FIRST,
        sea=np.where(np.isnan(sst), -9999, 100 * sst)
        .round()
        .astype(np.int16),  # 0.01 °C
        sea_lat=lat,
        sea_lon=lon,
        rain=(10 * wet).round().astype(np.int16),  # 0.1 mm a day
        rain_lat=maps[0][1],
        rain_lon=maps[0][2],
    )
