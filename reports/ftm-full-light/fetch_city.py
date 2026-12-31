"""How bright the ground of a piece of Madrid is near 2.2 µm. Not a stage: `data.dvc`
holds what it wrote."""

import os

import numpy as np
import rasterio
from air import HERE
from rasterio.windows import Window

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)

if __name__ == "__main__":
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    (row, column), (down, across) = CONFIG["first"], CONFIG["size"]
    with rasterio.open(f"{CONFIG['scene']}/{CONFIG['band']}.tif") as band:
        ground = (
            band.read(1, window=Window(column, row, across, down)) * CONFIG["scale"]
        )
    np.savez_compressed(HERE / "data/city.npz", ground=ground.astype("float32"))
    print(np.quantile(ground, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1]).round(3))
