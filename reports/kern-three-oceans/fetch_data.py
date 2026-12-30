"""Temperature and salinity profiles of the Argo floats on twelve days of 2020, from the web into `data/`.

    pixi run python reports/kern-three-oceans/fetch_data.py      # a minute. Run once; DVC keeps the result

Argo's public copy on AWS (`argo-gdac-sandbox`), one file for each ocean and day. No login. We keep the profiles that an expert
has checked (delayed mode), and only their good salinities.
"""

from pathlib import Path

import netCDF4
import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SERVER = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub/geo"
OCEANS = "atlantic_ocean", "pacific_ocean", "indian_ocean"
CONFIG = read_settings(__file__)
YEAR, DAYS = (
    CONFIG["year"],
    [(month, day) for month in CONFIG["months"] for day in CONFIG["days"]],
)
PRESSURE = np.arange(
    *CONFIG["pressure"], dtype=float
)  # dbar, which is nearly the depth in metres


def profiles(ocean, month, day):
    raw = download(
        f"{SERVER}/{ocean}/{YEAR}/{month:02d}/{YEAR}{month:02d}{day:02d}_prof.nc"
    )
    rows = []
    with netCDF4.Dataset("memory", memory=raw) as d:
        good = lambda name: d[f"{name}_ADJUSTED_QC"][:].filled(b"9") == b"1"
        values = {
            name: d[f"{name}_ADJUSTED"][:].filled(np.nan).astype(float)
            for name in ("PRES", "TEMP", "PSAL")
        }
        use = (
            good("PRES")
            & good("TEMP")
            & good("PSAL")
            & np.isfinite(sum(values.values()))
        )
        checked = d["DATA_MODE"][:].filled(b" ") == b"D"
        for i in np.flatnonzero(checked & (use.sum(1) >= 20)):
            p, t, s = (values[name][i][use[i]] for name in ("PRES", "TEMP", "PSAL"))
            q = np.argsort(p)
            if p.min() <= PRESSURE[0] and p.max() >= PRESSURE[-1]:
                number = int(b"".join(d["PLATFORM_NUMBER"][i].compressed()))
                rows.append(
                    (
                        number,
                        10000 * YEAR + 100 * month + day,
                        float(d["LATITUDE"][i]),
                        float(d["LONGITUDE"][i]),
                        np.interp(PRESSURE, p[q], t[q]),
                        np.interp(PRESSURE, p[q], s[q]),
                    )
                )
    return rows


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    rows, ocean = [], []
    for name in OCEANS:
        for month, day in DAYS:  # the HDF5 library reads one file at a time
            found = profiles(name, month, day)
            rows, ocean = rows + found, ocean + [name] * len(found)
    number, date, lat, lon, t, s = (np.array(v) for v in zip(*rows, strict=True))
    print(len(rows), "profiles of", len(np.unique(number)), "floats")
    np.savez_compressed(
        HERE / "data/profiles.npz",
        ocean=ocean,
        float=number,
        date=date,
        latitude=lat,
        longitude=lon,
        pressure=PRESSURE,
        temperature=t.astype(np.float32),
        salinity=s.astype(np.float32),
    )
