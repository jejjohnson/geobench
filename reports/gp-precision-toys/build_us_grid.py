"""Ground height, coast and state borders on a 10 km grid of the lower 48 states.

    python build_us_grid.py ne_50m_admin_1_states_provinces_lakes.geojson

Heights: Terrain Tiles on AWS (zoom 6, about 1.8 km). Borders: Natural Earth 1:50m, from
the nvkelso/natural-earth-vector repository. Needs numpy, pandas, pillow, matplotlib, curl.
"""

import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Outline
from PIL import Image

from build_us_stations import CENTRE, RADIUS, albers


def unproject(east, north):
    """Latitude and longitude of points on the Albers map."""
    lat0, lon0, south, up = np.radians([*CENTRE, 29.5, 45.5])
    n = (np.sin(south) + np.sin(up)) / 2
    c = np.cos(south) ** 2 + 2 * n * np.sin(south)
    top = RADIUS * np.sqrt(c - 2 * n * np.sin(lat0)) / n - north
    lat = np.arcsin((c - (np.hypot(east, top) * n / RADIUS) ** 2) / (2 * n))
    return np.degrees(lat), np.degrees(lon0 + np.arctan2(east, top) / n)


ZOOM = 6
SIDE = 2**ZOOM * 256
east, north = np.arange(-2400, 2301, 10.0), np.arange(-1450, 1501, 10.0)
E, N = np.meshgrid(east, north)
lat, lon = unproject(E, N)
column = ((lon + 180) / 360 * SIDE).astype(int)
row = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * SIDE).astype(int)


def tile(at):
    url = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/%d/%d/%d.png" % (
        ZOOM,
        *at,
    )
    content = subprocess.run(
        ["curl", "-sS", "--retry", "3", "-m", "30", url],
        capture_output=True,
        check=True,
    ).stdout
    rgb = np.asarray(Image.open(io.BytesIO(content)).convert("RGB")).astype(float)
    return at, rgb @ [256, 1, 1 / 256] - 32768


wanted = sorted(
    {(int(c), int(r)) for c, r in zip(column.ravel() // 256, row.ravel() // 256)}
)
with ThreadPoolExecutor(8) as pool:
    tiles = dict(pool.map(tile, wanted))
height = np.zeros(E.shape)
for shift in np.ndindex(5, 5):  # the mean over about 9 km, as a 10 km cell sees it
    r, c = row + shift[0] - 2, column + shift[1] - 2
    for at, values in tiles.items():
        here = (c // 256 == at[0]) & (r // 256 == at[1])
        height[here] += values[r[here] % 256, c[here] % 256] / 25


def rings(path, wanted):
    for one in json.loads(Path(path).read_text())["features"]:
        if wanted(one["properties"]):
            shape = one["geometry"]
            for polygon in (
                shape["coordinates"]
                if shape["type"] == "MultiPolygon"
                else [shape["coordinates"]]
            ):
                ring = np.array(polygon[0])
                yield np.column_stack(albers(ring[:, 1], ring[:, 0])), ring


states = [
    flat
    for flat, ring in rings(
        sys.argv[1],
        lambda p: (
            p["admin"] == "United States of America" and p["postal"] not in ("AK", "HI")
        ),
    )
]
inside = np.zeros(E.size, bool)
for flat in states:
    inside |= Outline(flat).contains_points(np.column_stack([E.ravel(), N.ravel()]))
gap = [[np.nan, np.nan]]
np.savez_compressed(
    Path(__file__).resolve().parent / "data/us_grid.npz",
    east_km=east,
    north_km=north,
    height_m=np.maximum(height, -80).round(1),
    is_land=inside.reshape(E.shape),
    states=np.concatenate([np.r_[flat, gap] for flat in states]),
)
print(E.shape, inside.sum(), height.max())
