"""Four clear Sentinel-2 images of the reefs off Key Largo and the surveyed depth, from the web into `data/reef.npz`.

    PYTHONPATH=src uv run --no-project --with rasterio,pyyaml python reports/kern-reef-depth/fetch_data.py

A minute. Run once; DVC keeps the result. The images are Element 84's public copy on AWS (`sentinel-cogs`, level 2A), and the depth is
NOAA's topographic and bathymetric model of a ninth of an arc second, on AWS too. Both become means over cells of 60 m.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
IMAGES = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/17/R/NH"
DEPTHS = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/NCEI_ninth_Topobathy_2014_8483/FL"
BANDS = ("B01", "B02", "B03", "B04", "B08")
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"


def cells(address, **more):
    """A band on our cells."""
    grid = dict(
        crs="EPSG:32617",
        transform=from_origin(
            CONFIG["west"], CONFIG["north"], CONFIG["cell"], CONFIG["cell"]
        ),  # fmt: skip
        width=CONFIG["wide"],
        height=CONFIG["high"],
        resampling=Resampling.average,
    )
    with rasterio.open(address) as f, WarpedVRT(f, **grid, **more) as v:
        return v.read(1)


if __name__ == "__main__":
    bands = [f"{IMAGES}/{s}/{b}.tif" for s in CONFIG["scenes"] for b in BANDS]
    surveys = [f"{DEPTHS}/ncei19_{s}_2016v1.tif" for s in CONFIG["surveys"]]
    with ThreadPoolExecutor(8) as pool:
        light = np.array(list(pool.map(cells, bands)), np.uint16)
        height = np.array(list(pool.map(lambda a: cells(a, nodata=np.nan), surveys)))
    height = np.where(height < -1e4, np.nan, height)
    # neighbouring surveys overlap by nothing, so at most one has a value (or two on the seam)
    known = np.isfinite(height)
    height = np.where(known, height, 0).sum(0) / np.where(known.any(0), known.sum(0), np.nan)  # fmt: skip
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/reef.npz",
        light=light.reshape(len(CONFIG["scenes"]), len(BANDS), *height.shape),
        height=height.astype(np.float32),
    )
    print(known.any(0).mean().round(3), "of the cells have a depth")
