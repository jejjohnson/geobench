"""Fetch the desert under the plume of 10.2: a piece of a Sentinel-2 picture, from an open copy on the web. Not a stage."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform
from rasterio.windows import Window

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)

if __name__ == "__main__":
    latitude, longitude = CONFIG["corner"]
    down, across = CONFIG["size"]
    with rasterio.open(f"{CONFIG['scene']}/{CONFIG['band']}.tif") as f:
        x, y = transform("EPSG:4326", f.crs, [longitude], [latitude])
        row, column = f.index(x[0], y[0])
        light = f.read(1, window=Window(column, row, across, down)).astype("float32")
    light /= light.mean()
    (HERE / "data").mkdir(exist_ok=True)
    np.save(HERE / "data/desert.npy", light)
    print(light.shape, "brightness over its mean", np.quantile(light, [0, 0.05, 0.5, 0.95, 1]).round(3))
