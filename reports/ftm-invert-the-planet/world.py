"""What the pages of the chapter share: the regions, their sources, and the units."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from straight import air, burn, planet  # chapter 32

from geobench.tutorials.settings import read_settings


AREA, COLUMNS, LAT, ROWS = air.AREA, air.COLUMNS, air.LAT, air.ROWS
Air, load = air.Air, air.load
MONTHS, losses, weather = burn.MONTHS, burn.losses, burn.weather
PPB, box_of, floor_of = planet.PPB, planet.box_of, planet.floor_of
landed, maps = planet.landed, planet.maps
HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
REGIONS = list(CONFIG["regions"])
DAYS = np.bincount(MONTHS)  # in each month
TG = 1e9  # kg


@lru_cache
def regions():
    """The number of the region of each box, -1 where there's none   (46, 72)."""
    out = np.full((46, 72), -1)
    lat, lon = np.meshgrid(ROWS, COLUMNS, indexing="ij")
    for i, boxes in enumerate(CONFIG["regions"].values()):
        for south, north, west, east in boxes:
            here = (lat >= south) & (lat < north) & (lon >= west) & (lon < east)
            out[here & (out < 0)] = i
    return out


def field(name):
    """A map a month of one source   [kg/s]; the wetlands as a mean of models."""
    f = maps(name)
    return f.mean(0) if f.ndim == 4 else f


def month_sum(f):
    """What a map a month lets out in each month   [Tg]."""
    return f * (DAYS * 86400 / TG)[:, None, None]


@lru_cache
def sources():
    """Wetlands, and everything else but the soils   [Tg in each month]."""
    rest = sum(field(name) for name in CONFIG["taps"])
    return dict(rest=month_sum(rest), wetlands=month_sum(field("wetlands")))


@lru_cache
def unknowns():
    """The unknown sources: [(kind, region)], each with twelve months; a region's
    wetlands are one of them if they're large enough."""
    wet = sources()["wetlands"].sum(0)
    large = [
        i for i in range(len(REGIONS)) if wet[regions() == i].sum() > CONFIG["smallest"]
    ]
    return [("rest", i) for i in range(len(REGIONS))] + [("wetlands", i) for i in large]


def pattern(kind, region, month):
    """Where a Tg of this source comes out in a month; adds up to one. Wetlands have the
    pattern of the whole year, so that they can leak when the map says no."""
    f = sources()[kind]
    f = f.sum(0) if kind == "wetlands" else f[month]
    f = f * (regions() == region)
    return f / f.sum()


def prior():
    """The maps' amounts   [Tg], (unknown source, month)."""
    return np.array(
        [
            [sources()[k][m][regions() == i].sum() for m in range(12)]
            for k, i in unknowns()
        ]
    )


def save(name, numbers):
    """Write `fits/<name>.json`."""
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else str(v)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / f"fits/{name}.json").write_text(json.dumps(numbers, default=plain))


__all__ = [
    "AREA",
    "COLUMNS",
    "CONFIG",
    "DAYS",
    "HERE",
    "LAT",
    "MONTHS",
    "PPB",
    "REGIONS",
    "ROWS",
    "TG",
    "Air",
    "air",
    "box_of",
    "field",
    "floor_of",
    "landed",
    "load",
    "losses",
    "maps",
    "month_sum",
    "pattern",
    "prior",
    "regions",
    "save",
    "sources",
    "unknowns",
    "weather",
]
