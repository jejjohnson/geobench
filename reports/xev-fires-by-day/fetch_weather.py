"""The weather of every day over Portugal, 2001 to 2015, from ERA5. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-fires-by-day && env PYTHONPATH=../../src:../xev-iberia-cube:../xev-iberia-space-maxima uv run --with numcodecs==0.18.0 --with omfiles==1.2.0 --with pyproj==3.7.2 python fetch_weather.py

It reads the open copy of chapter 23 (`xev-iberia-cube/fetch_cube.py`), which needs no account.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from fetch_cube import CONFIG as CUBE, STEP, by_day, hours
from pyproj import Transformer

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


def vapour(celsius):
    """The pressure of water vapour in air that is full of it   [hPa] (Magnus)."""
    a, b, c = CONFIG["magnus"]
    return a * np.exp(b * celsius / (celsius + c))


def year(n):
    """What fire feels of the weather of each day of a year: (latitude, longitude, day)."""
    span = pd.Timestamp(n, 1, 1), pd.Timestamp(n + 1, 1, 1)
    warm, dew = hours("temperature_2m", *span), hours("dew_point_2m", *span)
    speed = np.hypot(hours("wind_u_component_10m", *span), hours("wind_v_component_10m", *span))
    first, last = CONFIG["afternoon"]
    return dict(
        heat=by_day(warm).max(-1),
        thirst=by_day(vapour(warm) - vapour(dew)).max(-1),
        wind=by_day(speed)[..., first:last].mean(-1),
        # the rain of an hour is what fell in the hour before it, so this day ends at 23 h
        rain=by_day(hours("precipitation", *span)).sum(-1),
    )


def boxes():
    """The box of the weather that holds each 2 km square of the land: its middle, in degrees."""
    cells = pd.read_csv(HERE.parent / "xev-portugal-fires/data/cells.csv")
    turn = Transformer.from_crs(CONFIG["place"], 4326, always_xy=True)
    east, north = turn.transform(1000 * cells.x, 1000 * cells.y)
    return pd.DataFrame({"latitude": STEP * np.round(north / STEP), "longitude": STEP * np.round(east / STEP)})


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    boxes().to_csv(HERE / "data/boxes.csv", index=False)
    first, last = CONFIG["years"]
    with ProcessPoolExecutor(CONFIG["at_once"]) as pool:
        years = list(pool.map(year, range(first, last + 1)))
    where = {
        k: np.arange(CUBE["box"][k][0], CUBE["box"][k][1] + STEP / 2, STEP)
        for k in ("latitude", "longitude")
    }
    about = dict(
        heat=("degC", "highest temperature of the hours of the day, UTC"),
        thirst=("hPa", "largest vapour pressure deficit of the hours of the day"),
        wind=("m/s", "mean wind speed at 10 m in the afternoon, UTC"),
        rain=("mm", "rain of the 24 hours until 23 h, UTC"),
    )
    cube = xr.Dataset(
        {
            k: (
                ("time", "latitude", "longitude"),
                np.concatenate([y[k] for y in years], -1).transpose(2, 0, 1).astype("f4"),
                dict(units=unit, long_name=name),
            )
            for k, (unit, name) in about.items()
        },
        dict(time=pd.date_range(f"{first}-01-01", f"{last}-12-31"), **where),
    ).sel(latitude=slice(*CONFIG["box"]["latitude"]), longitude=slice(*CONFIG["box"]["longitude"]))
    cube.to_netcdf(
        HERE / "data/weather.nc",
        engine="h5netcdf",
        encoding={k: dict(zlib=True, shuffle=True) for k in cube},
    )
    print(cube, {k: (float(v.min()), float(v.max())) for k, v in cube.items()})
