"""The rain of each day in every cell of Iberia, the temperature of the globe and the indices of NOAA. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-iberia-drivers && env PYTHONPATH=../../src uv run python fetch_data.py

E-OBS is free for research and education that isn't commercial. The file for all of Europe has 740 MB.
The cells are those of `../xev-iberia-space-maxima`, which has the heat.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from geobench.core.download import download
from geobench.tutorials.settings import read_settings
from geobench.worlds.observers.indices import kept_years, read_index


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
HEAT = HERE.parent / "xev-iberia-space-maxima/data/days.npz"
EOBS = "https://knmi-ecad-assets-prd.s3.amazonaws.com/ensembles/data/Grid_0.25deg_reg_ensemble/rr_ens_mean_0.25deg_reg_v{}.nc"
GLOBE = "https://www.ncei.noaa.gov/data/noaa-global-surface-temperature/v6.1/access/timeseries/aravg.mon.land_ocean.90S.90N.{}.asc"
ATLANTIC = "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.amo.dat"
INDEX = "https://psl.noaa.gov/data/correlation/{}.data"
MISSING = -90.0  # and below, in the files of the indices


def rain(file):
    """The rain of each day in the cells of the heat, in tenths of a millimetre: (day, cell)."""
    cells = np.load(HEAT)
    at = {k: xr.DataArray(cells[k], dims="cell") for k in ("latitude", "longitude")}
    south, north, west, east = (
        f(cells[k]) for k in ("latitude", "longitude") for f in (np.min, np.max)
    )
    with xr.open_dataset(file, engine="h5netcdf") as europe:
        box = europe.rr.sel(
            time=slice(*CONFIG["days"]),
            latitude=slice(south - 0.1, north + 0.1),
            longitude=slice(west - 0.1, east + 0.1),
        ).load()
    days = box.sel(at, method="nearest").transpose("time", "cell")
    if bool(days.isnull().any()):
        raise ValueError("a day is missing in a cell")
    np.savez_compressed(
        HERE / "data/rain.npz",
        rain=np.round(days.values * 10).astype("i2"),
        time=days.time.values.astype("datetime64[D]"),
    )
    print(days.sizes)


def months(values):
    return pd.Series(
        {pd.Period(year=y, month=m, freq="M"): v for (y, m), v in values.items()}
    )


def three_columns(text):
    """A table with a year, a month and a value in each row."""
    rows = [line.split()[:3] for line in text.splitlines()]
    return {
        (int(a), int(b)): float(c)
        for a, b, c in (r for r in rows if len(r) == 3 and r[0].isdigit())
    }


def index(name):
    first, last = (int(m[:4]) for m in CONFIG["months"])
    path = HERE / f"data/{name}.data"
    # the file of the Scandinavian pattern has a stray ` in one number of 2024
    raw = download(INDEX.format(name)).replace(b"`", b"")
    path.write_bytes(kept_years(raw, first, last))
    values = months(read_index(path))
    path.unlink()
    return values.where(values > MISSING)


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    globe = months(
        three_columns(download(GLOBE.format(CONFIG["globe"])).decode())
    ).rename("anomaly")
    globe.rename_axis("month").to_csv(HERE / "data/globe.csv")
    atlantic = months(three_columns(download(ATLANTIC).decode()))
    table = pd.DataFrame({"amo": atlantic, **{n: index(n) for n in CONFIG["indices"]}})
    table = table.loc[slice(*CONFIG["months"])].rename_axis("month")
    table.to_csv(HERE / "data/indices.csv")
    print(table.isna().sum().to_dict(), table.index[[0, -1]])
    if sys.argv[1:]:  # a copy that is already here can be given by its path
        rain(sys.argv[1])
    else:
        with tempfile.NamedTemporaryFile(suffix=".nc") as file:
            file.write(download(EOBS.format(CONFIG["version"])))
            file.flush()
            rain(file.name)
