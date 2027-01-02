"""What the pages of the chapter share beside the model: the ground, the units, and what
is read off the air."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from air import AREA, CONFIG as AIR, LAT

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
SECONDS = 365 * 86400.0
PPB = 28.97 / 16.04 * 1e9  # ppb for a kg of methane in a kg of air
PPT = 28.97 / 146.06 * 1e12  # parts per trillion for a kg of sulphur hexafluoride


@lru_cache
def _file():
    return dict(np.load(HERE / "data/maps.npz"))


def maps(name):
    """A map, or a map a month, from `data/maps.npz`."""
    return _file()[name].astype(float)


def landing(lat, lon):
    """A map with a one in the box that holds a place."""
    out = np.zeros((46, 72))
    out[box_of(lat, lon)] = 1
    return out


def box_of(lat, lon):
    """The row and the column of a place."""
    return np.searchsorted(LAT, lat, "right") - 1, int((lon + 182.5) // 5) % 72


def floor_of(lat, lon, high, tall, mass):
    """The layer, the row and the column of a station `high` metres above the sea. The
    ground of our boxes is smoother than the real one, so a station on a mountain stands
    some way up in the air of its box. `tall` holds the walls between the layers [m]."""
    row, place = box_of(lat, lon)
    weight = mass[:, row, place].sum() / AREA[row, place] * AIR["gravity"] / 100  # hPa
    ground = CONFIG["scale"] * np.log(CONFIG["sea"] / weight)
    above = np.clip(high - ground, 0, None)
    return max(np.searchsorted(tall[:, row, place], above, "right") - 1, 0), row, place


def landed(gas, years):
    """The flasks of a gas in some years, by station."""
    table = pd.read_csv(HERE / "data/stations.csv")
    table = table[(table.gas == gas) & table.year.between(*years)]
    return table.set_index("site")


def column(x, mass):
    """The mean over a column of air, each layer with its weight."""
    return (x * mass).sum(-3) / mass.sum(-3)


def over_globe(field):
    """The mean over the globe of a map."""
    return (field * AREA).sum((-2, -1)) / AREA.sum()


def save(name, numbers):
    """Write `fits/<name>.json`."""
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(numbers, default=plain))
