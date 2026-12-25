"""The spring bloom of 2021 in the Bay of Biscay, from the web into `data/bay.npz`. Run once; DVC keeps the result.

    pixi run python reports/gp-grid-holes/fetch_bloom.py

MODIS Aqua, daily chlorophyll at 4 km (version R2022), from the ERDDAP server of CoastWatch, without an account.

- `log_chl` (days, latitude, longitude): the mean of log10 of the chlorophyll (mg per cubic metre) over 4 by 4 pixels
  of which at least four were seen, NaN elsewhere.
- `lat`, `lon`, `dates`.
"""

import tempfile
import urllib.request

import numpy as np
import xarray as xr
from model import HERE


MODIS = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla1day_R2022SQ.nc"
BOX = "?chlor_a%5B(2021-02-01):(2021-05-31)%5D%5B(48.0):(43.5)%5D%5B(-10.0):(-1.0)%5D"


if __name__ == "__main__":
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        with urllib.request.urlopen(MODIS + BOX, timeout=600) as page:
            file.write(page.read())
        file.flush()
        sea = xr.open_dataset(file.name)["chlor_a"].sortby("latitude").load()
    blocks = np.log10(sea).coarsen(latitude=4, longitude=4, boundary="trim")
    maps = blocks.mean().where(blocks.count() >= 4)
    np.savez_compressed(
        HERE / "data" / "bay.npz",
        log_chl=maps.values.astype(np.float64),
        lat=maps.latitude.values.astype(np.float64),
        lon=maps.longitude.values.astype(np.float64),
        dates=maps.time.values.astype("datetime64[D]").astype(str),
    )
    print(maps.shape, int(maps.notnull().sum()))
