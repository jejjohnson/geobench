"""Writes `data/photos.npz`: what Sentinel-2 sees at real plumes that start at no site
of our map. Not a stage: `data.dvc` holds what it wrote.

    PYTHONPATH=../../src uv run --no-project --with rasterio --with pyyaml python
fetch_photos.py"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)


def scenes(place):
    """The clear scenes over a place."""
    asked = dict(
        collections=[CONFIG["collection"]],
        intersects=dict(type="Point", coordinates=place),
        datetime=CONFIG["dates"],
        query={"eo:cloud_cover": {"lt": CONFIG["cloud"]}},
        limit=10,
    )
    request = urllib.request.Request(
        CONFIG["search"],
        json.dumps(asked).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as answer:
        return json.load(answer)["features"]


def piece(scene, place):
    """Red, green and blue around a place, as counts, or None at the edge of a scene."""
    size, bands = CONFIG["cells"], []
    for band in ("red", "green", "blue"):
        with rasterio.open(scene["assets"][band]["href"]) as s:
            x, y = transform("EPSG:4326", s.crs, *[[v] for v in place])
            row, column = s.index(x[0], y[0])
            window = Window(column - size // 2, row - size // 2, size, size)
            bands.append(s.read(1, window=window))
    found = np.stack(bands, -1)
    whole = found.shape == (size, size, 3) and found.min() > 0
    return found if whole else None


if __name__ == "__main__":
    pictures, names = [], []
    for place in CONFIG["places"]:
        for scene in scenes(place["at"]):
            found = piece(scene, place["at"])
            if found is not None:
                break
        else:
            raise SystemExit(f"no scene over {place['at']}")
        pictures.append(found)
        names.append(scene["id"])
    np.savez_compressed(HERE / "data/photos.npz", pictures=pictures, scenes=names)
    print(names)
