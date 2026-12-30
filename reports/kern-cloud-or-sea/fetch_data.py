"""One piece of a GOES-16 picture in five infrared channels, with the agency's cloud mask, for the map of the page.
Run by hand: the result is `data/`, kept by DVC. The pixels with buoys come from `../kern-split-window/data/`.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,pyyaml python fetch_data.py

GOES-16 is NOAA's open data on Amazon. It needs no login. Six files, about 150 MB, read and thrown away.
"""

import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-split-window"))
from geometry import places  # noqa: E402


CONFIG = read_settings(__file__)


GOES = "https://noaa-goes16.s3.amazonaws.com/"
FOLDER = "2021/074/15/"  # 15 March 2021, 15 UTC
BANDS = CONFIG["bands"]  # 3.9, 8.4, 10.3, 11.2 and 12.3 micrometres
MIDDLE = CONFIG[
    "middle"
]  # latitude and longitude, in the Atlantic between Brazil and Africa
HALF = CONFIG["half"]  # pixels of 2 km to each side


def read(name, variable):
    """One variable around the middle, and the row and the column where the piece begins."""
    found = re.findall(
        "<Key>([^<]*)",
        urllib.request.urlopen(
            f"{GOES}?list-type=2&max-keys=1&prefix=ABI-L2-{name}", timeout=60
        )
        .read()
        .decode(),
    )
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(urllib.request.urlopen(GOES + found[0], timeout=300).read())
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            row, column, _ = places(nc, np.array([MIDDLE[0]]), np.array([MIDDLE[1]]))
            i, j = int(row[0]) - HALF, int(column[0]) - HALF
            values = np.ma.filled(
                nc[variable][i : i + 2 * HALF, j : j + 2 * HALF].astype(np.float32),
                np.nan,
            )
            if "slant" in kept:
                return values
            # where each pixel is: the pixel of each place of a fine grid, looked up the other way round
            lat, lon = np.meshgrid(
                np.arange(MIDDLE[0] - 8, MIDDLE[0] + 8, 0.05),
                np.arange(MIDDLE[1] - 8, MIDDLE[1] + 8, 0.05),
                indexing="ij",
            )
            r, c, slant = (v.ravel() for v in places(nc, lat.ravel(), lon.ravel()))
            near = (abs(r - i - HALF) < HALF + 20) & (abs(c - j - HALF) < HALF + 20)

            def smooth(r, c):
                """All products of the row and the column with up to four factors."""
                r, c = (r - i) / HALF - 1, (c - j) / HALF - 1
                return np.stack(
                    [r**p * c**q for p in range(5) for q in range(5 - p)], -1
                )

            A, B = (
                smooth(r[near], c[near]),
                smooth(
                    *np.meshgrid(
                        np.arange(i, i + 2 * HALF),
                        np.arange(j, j + 2 * HALF),
                        indexing="ij",
                    )
                ),
            )
            for key, v in (
                ("slant", slant),
                ("lat", lat.ravel()),
                ("lon", lon.ravel()),
            ):
                w = np.linalg.lstsq(A, v[near], rcond=None)[0]
                assert abs(A @ w - v[near]).max() < 0.05
                kept[key] = (B @ w).astype(np.float32)
            return values


if __name__ == "__main__":
    kept = {}
    (HERE / "data").mkdir(exist_ok=True)
    bands = [
        read(f"CMIPF/{FOLDER}OR_ABI-L2-CMIPF-M6C{b:02d}_", "CMI") - 273.15
        for b in BANDS
    ]
    kept["mask"] = read(f"ACMF/{FOLDER}OR_ABI-L2-ACMF-M6_", "BCM").astype(np.int8)
    np.savez_compressed(
        HERE / "data/scene.npz", bands=np.stack(bands, -1).astype(np.float16), **kept
    )
    print(
        {k: (v.shape, float(v.min()), float(v.max())) for k, v in kept.items()},
        [(float(np.nanmin(b)), float(np.nanmax(b))) for b in bands],
    )
