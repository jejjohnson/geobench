"""Monthly sea surface temperature around the Great Barrier Reef, and the outlines of reefs. Run by hand: the result is `data/`, kept by DVC.

    cd reports/gp-reef-thermometers && env PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters python fetch_data.py

The temperatures are NOAA Coral Reef Watch's CoralTemp, monthly means, from CoastWatch's ERDDAP. The reefs are Natural
Earth's, version 5.1.2 (public domain). No login is needed.
"""

import json
import urllib.parse
from pathlib import Path

import numpy as np

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
TEMPERATURE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW_monthly.nc"
REEFS = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_reefs.geojson"


def corners(shape):
    """All corners in the nested lists of a GeoJSON geometry."""
    return (
        [shape[:2]]
        if isinstance(shape[0], int | float)
        else [c for part in shape for c in corners(part)]
    )


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    spans = [(CONFIG["first"], 1, CONFIG["last"])] + [
        (CONFIG[k][0], CONFIG["stride"], CONFIG[k][1]) for k in ("lat", "lon")
    ]
    ask = "sea_surface_temperature" + "".join(
        f"[({low}):{step}:({high})]" for low, step, high in spans
    )
    (HERE / "data/temperature.nc").write_bytes(
        download(f"{TEMPERATURE}?{urllib.parse.quote(ask, safe='():')}")
    )
    places = np.array(
        [
            c
            for one in json.loads(download(REEFS))["features"]
            for c in corners(one["geometry"]["coordinates"])
        ]
    )
    (south, north), (west, east) = sorted(CONFIG["lat"]), CONFIG["lon"]
    here = (
        (places[:, 1] > south)
        & (places[:, 1] < north)
        & (places[:, 0] > west)
        & (places[:, 0] < east)
    )
    np.savez_compressed(
        HERE / "data/reefs.npz", lat=places[here, 1], lon=places[here, 0]
    )
    print(f"{here.sum()} corners of reefs")
