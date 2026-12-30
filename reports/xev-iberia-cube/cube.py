"""What the pages of chapter 23 share: the cube of ERA5, its cells of Iberia, and the gauges and stations of the earlier chapters beside it."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from fetch_cube import CONFIG as FETCH
from scipy.ndimage import uniform_filter

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FIRST, LAST = FETCH["years"]
YEARS = np.arange(FIRST, LAST + 1)
DIMS = ("latitude", "longitude")


def cube(*names):
    """Some variables of the cube, in memory, each (time, latitude, longitude)."""
    with xr.open_dataset(HERE / "data/cube.nc", engine="h5netcdf") as whole:
        return whole[[*names, "height", "land", "iberia"]].load()


def of_iberia(maps, iberia):
    """The cells of the peninsula in a list: the last axis of the answer, from south to north and from west to east."""
    cells = maps.stack(cell=DIMS)
    return cells[..., iberia.stack(cell=DIMS).values]


def where(iberia):
    """The latitude and the longitude of each cell of the list."""
    cells = of_iberia(iberia, iberia)
    return pd.DataFrame({k: cells[k].values for k in DIMS})


def cell_at(places, lat, lon):
    """The cell of the list whose point is nearest to each place."""
    lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
    north = lat[:, None] - places.latitude.to_numpy()
    east = (lon[:, None] - places.longitude.to_numpy()) * np.cos(np.radians(lat))[:, None]
    return np.hypot(north, east).argmin(1)


def redrawn(seed, many=CONFIG["redrawn"]):
    """How often each year counts when as many years are drawn again: (draw, year)."""
    n = len(YEARS)
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), many)


def by_squares(maps, land, side, least):
    """The mean over the land of a square of `side` cells round each cell of the list, and which squares have at least a share `least` of land: (..., cell), (cell,)."""
    ground = land.values.astype(float)
    share = uniform_filter(ground, side, mode="constant")
    size = (0,) * (maps.ndim - 2) + (side, side)
    mean = uniform_filter(np.where(land.values, maps, 0).astype(float), size, mode="constant") / np.maximum(share, 1e-9)
    return mean[..., land.values], share[land.values] >= least


def told(draws, axis=0):
    """The median and the ends of the 90 % range, on the last axis."""
    return np.moveaxis(np.quantile(draws, CONFIG["ends"], axis=axis), 0, -1)
