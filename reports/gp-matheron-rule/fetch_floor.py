"""How `data/floor.npz` was made: GEBCO 2025, without an account.

    pixi run python reports/gp-matheron-rule/fetch_floor.py FOLDER   # FOLDER gets the two zips, 4.5 GB

The Samoan Passage, and a test set that was fixed before any fit. The rule for the test set:

1. cut the ocean between 46° S and 46° N into boxes of 1.6° x 2.0°, the size of the Samoan one;
2. keep the boxes where ships measured at least 85 % of the cells, no place (mean over one arc minute)
   is shallower than 500 m, and the place of the real sill was measured;
3. shuffle them (seed 0) and take one from each 10° x 10° of the ocean, so that no survey counts twice.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from model import HERE, NX, NY, sill

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


URL = "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2025/"
FILES = {
    "source": (
        "type_identifier_grid/netcdf/gebco_2025_tid.zip",
        "tid",
        np.dtype("i1"),
        1060432,
    ),
    "height": (
        "sub_ice_topography_bathymetry/netcdf/gebco_2025_sub_ice_topo.zip",
        "sub_ice",
        np.dtype("<i2"),
        1058396,
    ),
}  # path, part of the name inside, type, and where the table begins (h5py: `dataset.id.get_offset()`)
ROWS, COLUMNS, CELL = (
    CONFIG["rows"],
    86400,
    CONFIG["cell"],
)  # the whole Earth, and the cells of GEBCO in one arc minute
SAMOA = CONFIG["samoa"]  # west and south edge
SHARE, SHALLOW, REGION, SEED = (
    CONFIG["share"],
    CONFIG["shallow"],
    CONFIG["region"],
    CONFIG["seed"],
)


def bands(name, folder):
    """The table in bands of 2° of latitude, from south to north."""
    path, inside, kind, begin = FILES[name]
    file = folder / Path(path).name
    if not file.exists():
        subprocess.run(
            ["curl", "-sSfL", "--retry", "3", "-o", file, URL + path], check=True
        )
    with zipfile.ZipFile(file) as archive:
        member = next(
            n for n in archive.namelist() if n.endswith(".nc") and inside in n.lower()
        )
        with archive.open(member) as table:
            table.read(begin)
            for _ in range(ROWS // (CELL * NY)):
                raw = table.read(CELL * NY * COLUMNS * kind.itemsize)
                yield np.frombuffer(raw, kind).reshape(CELL * NY, COLUMNS)


def means(fine):
    """(CELL NY, CELL NX) to the mean over each arc minute, (NY, NX)."""
    return fine.reshape(NY, CELL, NX, CELL).mean(axis=(1, 3))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    wide = CELL * NX
    west, south = (
        np.arange(COLUMNS // wide) * 1.6 - 180,
        np.arange(ROWS // (CELL * NY)) * 2.0 - 90,
    )
    row, column = round((SAMOA[1] + 90) * 240), round((SAMOA[0] + 180) * 240)
    kept, halves = {}, {"source": [], "height": []}

    def samoa(b, band, name):
        """The rows of this band that belong to the passage, which lies across two bands."""
        first = b * CELL * NY
        lines = np.arange(row, row + CELL * NY)
        lines = lines[(lines >= first) & (lines < first + CELL * NY)] - first
        halves[name].append(band[lines, column : column + wide].copy())

    for b, band in enumerate(bands("source", folder)):
        samoa(b, band, "source")
        if abs(south[b] + 1) > 45:
            continue
        ship = ((band >= 10) & (band <= 17)).reshape(CELL * NY, -1, wide)
        for k in np.flatnonzero(ship.mean(axis=(0, 2)) >= SHARE):
            kept[b, k] = ship[:, k].copy()
    depths = {}
    for b, band in enumerate(bands("height", folder)):
        samoa(b, band, "height")
        for at in [at for at in kept if at[0] == b]:
            depths[at] = means(
                -band[:, at[1] * wide : (at[1] + 1) * wide].astype(float)
            )
    ship = np.concatenate(halves["source"])
    ship = (ship >= 10) & (ship <= 17)
    boxes = [
        (*SAMOA, ship.mean(), means(-np.concatenate(halves["height"]).astype(float)))
    ]
    regions = set()
    good = 0
    for i in np.random.default_rng(SEED).permutation(len(kept)):
        b, k = at = list(kept)[i]
        depth, region = depths[at], (south[b] // REGION, west[k] // REGION)
        near = abs(south[b] - SAMOA[1]) < 2.0 and abs(west[k] - SAMOA[0]) < 1.6
        if (
            depth.min() < SHALLOW
            or near
            or not means(kept[at].astype(float))[sill(depth)[1]] > 0.5
        ):
            continue
        good += 1
        if region not in regions:
            regions.add(region)
            boxes.append((west[k], south[b], kept[at].mean(), depth))
    west, south, share, depth = map(np.array, zip(*boxes, strict=True))
    order = np.r_[0, 1 + np.lexsort((west[1:], south[1:]))]
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/floor.npz",
        west=west[order],
        south=south[order],
        share=share[order],
        depth=depth[order].astype(np.float32),
    )
    print(
        f"{len(kept)} boxes with {SHARE:.0%} measured, {good} of them deep enough, {len(boxes) - 1} kept"
    )
