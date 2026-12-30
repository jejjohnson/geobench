"""The station that chapter 2 of the kernel tutorials uses. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,shapely,pyyaml python fetch_data.py

DYFAMED, a station 50 km off Nice in the Ligurian Sea, from the OceanSITES archive at NCEI. No login is needed.

1. The casts of a ship, about once a month, 1998 to 2007: temperature and salinity at 15 depths.
2. A buoy at the same place: the temperature of the surface every hour, 2007 to 2016.
3. The coast: Natural Earth, 1:10 million.
"""

import json
import tempfile
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np
from shapely.geometry import box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
SITE = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA/DYFAMED/OS_DYFAMED_{}.nc"
CASTS = [f"{year}_TSOF" for year in range(1998, 2008)]
BUOY = [f"{year}_R" for year in range(2007, 2017)]
DEPTHS = np.array(CONFIG["depths"])  # in decibar, which is nearly a metre

LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson"
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)


def read(name, *columns):
    """The columns of a file as numbers. Values whose flag says that they are doubtful become NaN."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(urllib.request.urlopen(SITE.format(name), timeout=600).read())
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            nc.set_auto_mask(True)
            get = lambda c: np.ma.filled(nc[c][:].astype(float), np.nan)
            return [
                get("TIME"),
                *(
                    np.where(np.isin(get(f"{c}_QC"), (1, 2)), get(c), np.nan)
                    for c in columns
                ),
            ]


def cruises():
    """Temperature and salinity of each cruise at the 15 depths: the mean of the readings close to the depth, over all casts of the cruise."""
    days, levels = [], []
    for name in CASTS:
        time, pressure, *water = read(name, "PRES", "TEMP", "PSAL")
        for t, p, *profile in zip(time, pressure, *water, strict=True):
            near = (
                abs(p[None] - DEPTHS[:, None]) <= np.maximum(2, 0.01 * DEPTHS)[:, None]
            )
            with np.errstate(invalid="ignore"):
                days.append(t)
                levels.append([np.where(near, v[None], np.nan) for v in profile])
                levels[-1] = [
                    np.array(
                        [np.nanmean(r) if np.isfinite(r).any() else np.nan for r in v]
                    )
                    for v in levels[-1]
                ]
    order = np.argsort(days)
    days, levels = np.array(days)[order], np.array(levels)[order]
    cruise = np.cumsum(
        np.r_[0, np.diff(days) > 3]
    )  # casts less than three days apart are one cruise
    means = [
        [
            np.nanmean(v) if np.isfinite(v).any() else np.nan
            for v in levels[cruise == c].reshape((cruise == c).sum(), -1).T
        ]
        for c in range(cruise.max() + 1)
    ]
    t, s = np.array(means).reshape(-1, 2, len(DEPTHS)).transpose(1, 0, 2)
    return dict(
        day=np.array([days[cruise == c].mean() for c in range(cruise.max() + 1)]),
        temperature=t,
        salinity=s,
        casts=np.bincount(cruise),
    )


def buoy():
    time, value = (
        np.concatenate(v)
        for v in zip(
            *[
                (t, v.reshape(len(t), -1)[:, 0])
                for t, v in (read(name, "TEMP") for name in BUOY)
            ],
            strict=True,
        )
    )
    good = (
        np.isfinite(value) & (value > 11) & (value < 31)
    )  # a few zeros and spikes carry a good flag
    hour, first = np.unique(np.round(24 * time[good]).astype(int), return_index=True)
    return dict(hour=hour, surface=np.round(value[good][first], 2).astype(np.float32))


def coast():
    """The outlines of the land in the window, as lon, lat in turn."""
    window = box(WEST, SOUTH, EAST, NORTH)
    shapes = [
        shape(f["geometry"])
        for f in json.loads(urllib.request.urlopen(LAND, timeout=600).read())[
            "features"
        ]
    ]
    land = unary_union(
        [g.buffer(0).intersection(window) for g in shapes if g.intersects(window)]
    )
    return [
        np.array(p.simplify(0.01).exterior.coords).round(3).ravel().tolist()
        for p in getattr(land, "geoms", [land])
        if p.area > 2e-3
    ]


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    ship, float_ = cruises(), buoy()
    np.savez_compressed(HERE / "data/station.npz", depth=DEPTHS, **ship)
    np.savez_compressed(HERE / "data/buoy.npz", **float_)
    (HERE / "data/land.json").write_text(json.dumps(coast(), separators=(",", ":")))
    print(
        len(ship["day"]),
        "cruises,",
        ship["casts"].sum(),
        "casts,",
        len(float_["hour"]),
        "hours of the buoy",
    )
