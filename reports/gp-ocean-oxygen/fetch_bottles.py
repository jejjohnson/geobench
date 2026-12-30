"""How `data/` was made: oxygen from water bottles in the tropical Pacific, the depth of the sea, and the coasts.

    PYTHONPATH=src uv run --no-project --with pandas,requests,shapely,pyyaml python reports/gp-ocean-oxygen/fetch_bottles.py

The bottles are GLODAPv2.2023, Pacific file (366 MB, public, no login; Lauvset et al., 2024, doi:10.5194/essd-16-2047-2024).
The depths are ETOPO at half a degree, from NOAA's CoastWatch, and the coasts Natural Earth's at 1:50 million.
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from shapely.affinity import translate
from shapely.geometry import box, shape

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


GLODAP = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0283442/GLODAPv2.2023_Pacific_Ocean.csv"
ETOPO = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csvp?altitude%5B(-29.75):30:(29.75)%5D%5B({}):30:({})%5D"
LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
WEST, EAST, SOUTH, NORTH, DEEP = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
    CONFIG["deep"],
)


def bottles(source):
    """One mean per cruise, station and depth, of the readings that are flagged good."""
    names = [
        "cruise",
        "station",
        "latitude",
        "longitude",
        "depth",
        "oxygen",
        "oxygenf",
        "year",
    ]
    table = pd.read_csv(source, usecols=["G2" + name for name in names])
    table.columns = table.columns.str.removeprefix("G2")
    table["longitude"] %= 360
    inside = (
        table.longitude.between(WEST, EAST)
        & table.latitude.between(SOUTH, NORTH)
        & (table.depth <= DEEP)
    )
    good = (table.oxygenf == 2) & (table.oxygen > -1)
    return (
        table[inside & good]
        .groupby(["cruise", "station", "depth"], as_index=False)
        .mean()
    )


def heights():
    """Metres above the sea at every half degree, 150 to 290° E, (120, 280) from the south-west."""
    parts = []
    for west, east in ((150.25, 179.75), (-179.75, -70.25)):
        table = pd.read_csv(
            io.StringIO(requests.get(ETOPO.format(west, east), timeout=120).text)
        )
        table.columns = ["lat", "lon", "height"]
        parts.append(
            table.pivot(index="lat", columns="lon", values="height").to_numpy()
        )
    return np.concatenate(parts, axis=1).astype("i2")


def coasts():
    """The outlines of the land in the box, without the smallest islands."""
    out = []
    for feature in requests.get(LAND, timeout=60).json()["features"]:
        for shift in (0, 360):
            land = (
                translate(shape(feature["geometry"]), shift)
                .intersection(box(WEST - 0.5, SOUTH - 0.5, EAST + 0.5, NORTH + 0.5))
                .simplify(0.1)
            )
            for part in getattr(land, "geoms", [land]):
                if part.geom_type == "Polygon" and part.area > 0.06:
                    out.append(
                        [round(v, 1) for point in part.exterior.coords for v in point]
                    )
    return out


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    table = bottles(sys.argv[1] if len(sys.argv) > 1 else GLODAP)
    columns = {
        name: table[name].to_numpy("f8")
        for name in ("longitude", "latitude", "depth", "oxygen")
    }
    columns |= {
        name: table[name].to_numpy("i4") for name in ("cruise", "station", "year")
    }
    np.savez_compressed(folder / "bottles.npz", **columns)
    np.save(folder / "heights.npy", heights())
    (folder / "land.json").write_text(
        json.dumps(coasts(), separators=(",", ":")) + "\n"
    )
    print(
        len(table),
        table.cruise.nunique(),
        "cruises",
        np.load(folder / "heights.npy").shape,
    )
