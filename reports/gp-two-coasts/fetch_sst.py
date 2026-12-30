"""June nights of the sea around Baja California, from the web into `data/`. Run once; DVC keeps the result.

    pixi run python reports/gp-two-coasts/fetch_sst.py

AVHRR Pathfinder 5.3, night-time, 4 km, from the ERDDAP server of CoastWatch, without an account. A first look at every
sixth pixel of all June nights of 2003 to 2022 finds the clear ones; only these are then taken in full. A night counts
as clear by the smaller of two shares: how much of the water within 200 km of the middle of the peninsula was seen on the west side,
and how much on the east side. Nights of one year are at least `APART` days from each other. The odd years give the
nights for the settings, the even years the nights for the test, and 18 June 2013, the night of the page, is added.

- `sst.npz`: `sst` (nights, latitude, longitude) in hundredths of a degree C, with the value `missing` where the quality
  is below 4 or it is land; `land`, `lat`, `lon`, `dates`, and `use`: fit, test or page.
- `clear.csv`: the first look, a row per night.
"""

import io
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/nceiPH53sstn1day.nc"
YEARS = range(*CONFIG["years"])
BOX = "%5B(32.7):{0}:(20.5)%5D%5B(-118.5):{0}:(-105)%5D"
APART, FIT, TEST = CONFIG["apart"], CONFIG["fit"], CONFIG["test"]
PAGE = "2013-06-18"
MISSING = -32768


def get(names, days, every):
    """The variables `names` over the box, every `every`-th pixel, as arrays."""
    query = ",".join(f"{name}%5B{days}%5D{BOX.format(every)}" for name in names)
    for wait in (2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(f"{SERVER}?{query}", timeout=180) as answer:
                found = netcdf_file(io.BytesIO(answer.read()), mmap=False).variables
                return {
                    name: np.array(found[name][:])
                    for name in (*names, "time", "latitude", "longitude")
                }
        except (urllib.error.URLError, TimeoutError):
            if wait is None:
                raise
            time.sleep(wait)


def good(quality):
    return (quality >= 4) & (quality <= 5)


def look(year):
    """The share of the water near the peninsula that was seen on each side, for every June night of a year."""
    found = get(
        ["quality_level", "l2p_flags"],
        f"({year}-06-01T00:00:00Z):1:({year}-06-30T23:59:59Z)",
        6,
    )
    lon, lat = np.meshgrid(found["longitude"], found["latitude"])
    side, away = model.side_and_distance(*model.to_km(lon, lat))
    water, seen = (found["l2p_flags"][0] & 2) == 0, good(found["quality_level"])
    share = {
        name: seen[:, water & (away < 200) & (side == k)].mean(axis=1)
        for k, name in enumerate(("pacific", "gulf"))
    }
    return pd.DataFrame(
        share, index=pd.to_datetime(found["time"], unit="s").strftime("%Y-%m-%d")
    )


def pick(table, count):
    """The clearest nights, at least `APART` days from each other."""
    nights = []
    for night in (
        table[["pacific", "gulf"]]
        .min(axis=1)
        .sort_values(ascending=False, kind="stable")
        .index
    ):
        if all(
            abs((pd.Timestamp(night) - pd.Timestamp(other)).days) >= APART
            for other in nights
        ):
            nights.append(night)
        if len(nights) == count:
            return sorted(nights)


def whole(night):
    found = get(
        ["sea_surface_temperature", "quality_level", "l2p_flags"],
        f"({night}T12:00:00Z)",
        1,
    )
    assert abs(
        pd.to_datetime(found["time"][0], unit="s") - pd.Timestamp(night)
    ) < pd.Timedelta("1D"), night
    land = (found["l2p_flags"][0] & 2) > 0
    keep = (
        good(found["quality_level"][0])
        & ~land
        & np.isfinite(found["sea_surface_temperature"][0])
    )
    sst = np.where(
        keep,
        np.round(100 * np.where(keep, found["sea_surface_temperature"][0], 0)),
        MISSING,
    ).astype(np.int16)
    return sst, land, found["latitude"], found["longitude"]


if __name__ == "__main__":
    folder = model.HERE / "data"
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        table = pd.concat(pool.map(look, YEARS))
        odd = pd.to_datetime(table.index).year % 2 == 1
        far = np.abs((pd.to_datetime(table.index) - pd.Timestamp(PAGE)).days) >= APART
        dates = {
            "fit": pick(table[odd & far], FIT),
            "test": pick(table[~odd], TEST),
            "page": [PAGE],
        }
        table["use"] = ""
        for use, nights in dates.items():
            table.loc[nights, "use"] = use
        table.round(3).to_csv(folder / "clear.csv", index_label="night")
        nights = [night for group in dates.values() for night in group]
        maps, land, lat, lon = zip(*pool.map(whole, nights), strict=True)
    assert all((one == land[0]).all() for one in land)
    np.savez_compressed(
        folder / "sst.npz", sst=np.stack(maps), land=land[0], lat=lat[0], lon=lon[0], dates=nights,
        use=[use for use, group in dates.items() for _ in group], missing=MISSING,
    )  # fmt: skip
    print(table[table["use"] != ""], (folder / "sst.npz").stat().st_size)
