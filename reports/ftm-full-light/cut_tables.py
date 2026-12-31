"""The parts of chapter 7's cross-sections that this chapter needs. Not a stage:
`data.dvc` holds what it wrote.

`python cut_tables.py <folder>` reads the tables of radtrax's format from the
folder, and writes `data/<window>_<gas>.nc`.
"""

import sys
from pathlib import Path

import xarray as xr

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)

if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    for window, gases in CONFIG["gases"].items():
        for gas in gases:
            (path,) = Path(sys.argv[1]).glob(f"{gas}_*_HITRAN2020_v2.nc")
            with xr.open_dataset(path) as whole:
                part = (
                    whole[["absorption_cross_section"]]
                    .sel(
                        wavenumber=slice(*CONFIG["windows"][window]),
                        temperature=slice(*CONFIG["temperatures"]),
                    )
                    .drop_vars("wavelength")
                    .load()
                )
            part.to_netcdf(
                HERE / f"data/{window}_{gas}.nc",
                encoding={"absorption_cross_section": {"zlib": True, "complevel": 5}},
            )
            print(window, gas, dict(part.sizes))
