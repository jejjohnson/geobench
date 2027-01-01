"""Writes `data/era5.json`: the water above the scenes and the pressure at their ground,
from ERA5. Not a stage: `data.dvc` holds what it wrote."""

import datetime
import json

import numcodecs
import numpy as np
from sky import HERE, scene

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def value(store, variable, hour, latitude, longitude):
    """ERA5's number in the cell around a place, at the hour given."""
    since = datetime.datetime.fromisoformat(hour) - datetime.datetime(1900, 1, 1)
    url = f"{store}/{variable}/{int(since.total_seconds() // 3600)}.0.0"
    field = numcodecs.Blosc().decode(download(url))
    field = np.frombuffer(field, "<f4").reshape(721, 1440)  # quarter degrees, from 90 N
    return float(field[round((90 - latitude) * 4), round(longitude % 360 * 4) % 1440])


if __name__ == "__main__":
    out = {}
    for name, hour in CONFIG["hours"].items():
        data = scene(name)
        place = float(data.latitude.mean()), float(data.longitude.mean())
        out[name] = dict(hour=hour, place=place) | {
            short: value(CONFIG["store"], variable, hour, *place)
            for short, variable in CONFIG["variables"].items()
        }
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/era5.json").write_text(json.dumps(out, indent=1))
