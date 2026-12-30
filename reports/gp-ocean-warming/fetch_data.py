"""Fifteen years of a buoy at Ocean Station Papa, one row a day. Run by hand: the result is `data/`, kept by DVC.

    uvx --python 3.13 --with netCDF4,numpy python -I fetch_data.py

Everything is in one file of 3.6 MB: the daily record of NOAA PMEL's mooring at 50 N, 145 W in the Gulf of Alaska, June
2007 to December 2022, from the OceanSITES archive at NCEI. No login. Only the columns that the report reads are kept,
as they are in the file: the thermometers on the wire from 1 to 300 m, sunlight and heat radiation from above, wind,
air temperature, humidity and pressure. Values that the archive marks as bad are already missing there.
"""

import urllib.request
from pathlib import Path

import netCDF4
import numpy as np


HERE = Path(__file__).parent
FILE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA_GRIDDED/PAPA/OS_PAPA_200706_M_TSVM_50N145W_dy.nc"
COLUMNS = {
    "TEMP": "water",
    "SW": "sunlight",
    "LW": "longwave",
    "WSPD": "wind",
    "AIRT": "air",
    "RELH": "humidity",
    "ATMS": "pressure",
}

if __name__ == "__main__":
    raw = urllib.request.urlopen(FILE, timeout=600).read()
    with netCDF4.Dataset("memory", memory=raw) as nc:
        out = {
            "depth": np.array(nc["DEPTH"][:], np.float32),
            "day": np.floor(nc["TIME"][:]).astype(np.int32),
        }  # days since 1950
        for name, ours in COLUMNS.items():
            values, flag = (
                np.ma.filled(nc[name][:].astype(float), np.nan).squeeze(),
                np.ma.filled(nc[name + "_QC"][:], 9).squeeze(),
            )
            assert set(np.unique(flag[np.isfinite(values)])) <= {1, 2}, (
                name
            )  # good, and probably good
            out[ours] = values.astype(np.float32)
    assert (np.diff(out["day"]) == 1).all()  # no day twice, and none left out
    full = [
        tuple(row[np.isfinite(row)])
        for row in out["water"]
        if np.isfinite(row).sum() > 8
    ]
    assert len(set(full)) == len(full)  # no profile twice
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/papa.npz", **out)
    print({k: v.shape for k, v in out.items()}, (HERE / "data/papa.npz").stat().st_size)
