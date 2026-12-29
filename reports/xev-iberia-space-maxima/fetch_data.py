"""The highest temperature of each day in every cell of Iberia, from E-OBS. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-iberia-space-maxima && env PYTHONPATH=../../src uv run python fetch_data.py

E-OBS is free for research and education that isn't commercial. The file for all of Europe has 900 MB.
"""

import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
EOBS = "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.25deg_reg_ensemble/tx_ens_mean_0.25deg_reg_v{}.nc"


def iberia(days):
    """Which cells are land of the peninsula: not France, not Africa, not the Balearics."""
    lat, lon = days.latitude, days.longitude
    (west, up), (east, down) = CONFIG["pyrenees"]
    border = (up + (lon - west) * (down - up) / (east - west)).where(lon > west, 90)
    islands = (lon > CONFIG["islands"]["east"]) & (lat < CONFIG["islands"]["south"])
    africa = (lon > CONFIG["africa"]["east"]) & (lat < CONFIG["africa"]["south"])
    return days.notnull().all("time") & (lat < border) & ~islands & ~africa


if __name__ == "__main__":
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(download(EOBS.format(CONFIG["version"])))
        file.flush()
        with xr.open_dataset(file.name, engine="h5netcdf") as europe:
            box = {k: slice(*ends) for k, ends in CONFIG["box"].items()}
            years = slice(str(CONFIG["first"]), str(CONFIG["last"]))
            days = europe.tx.sel(time=years, **box).load()
    cells = days.where(iberia(days)).stack(cell=("latitude", "longitude"))
    cells = cells.dropna("cell")
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/days.npz",
        highest=np.round(cells.values * 100).astype("i2"),  # hundredths of a degree
        time=cells.time.values.astype("datetime64[D]"),
        latitude=cells.latitude.values,
        longitude=cells.longitude.values,
    )
    print(f"{cells.sizes['time']} days in {cells.sizes['cell']} cells")
