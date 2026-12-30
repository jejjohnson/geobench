"""Was the sky clear over Costa Rica when Sentinel-2 came by? January to March 2024. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uv run --no-project --with netCDF4,numpy,shapely,pyyaml python fetch_data.py

1. The passes of Sentinel-2, with the outline of each image and its own cloud cover: the open catalogue of Element 84.
2. The cloud mask of the weather satellite GOES-16 at 16:00, 16:10 and 16:20 UTC of each day (ABI-L2-ACMF, 2 km,
   public bucket `noaa-goes16`). We keep the part over Costa Rica. About 6 GB are read, one image at a time.
3. The coast and the borders: Natural Earth, 1:10 million.
"""

import json
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
from shapely import contains_xy
from shapely.geometry import LineString, box, shape
from shapely.ops import unary_union

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
CATALOGUE = "https://earth-search.aws.element84.com/v1/search"
BUCKET = "https://noaa-goes16.s3.amazonaws.com/"
NATURAL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
START, DAYS = date(*CONFIG["start"]), CONFIG["days"]
WEST, EAST, SOUTH, NORTH = (
    CONFIG["west"],
    CONFIG["east"],
    CONFIG["south"],
    CONFIG["north"],
)
TIMES = CONFIG[
    "times"
]  # minutes of the day: the three orbits of Sentinel-2 over this window
CLEAR = CONFIG["clear"]  # 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy
FAR = CONFIG["far"]  # pixels on each side: a square of 10 km


def fetch(url, body=None):
    request = urllib.request.Request(
        url,
        body and json.dumps(body).encode(),
        {"content-type": "application/json"} if body else {},
    )
    for attempt in range(4):
        try:
            return urllib.request.urlopen(request, timeout=300).read()
        except OSError:
            if attempt == 3:
                raise


def images():
    """All images of Sentinel-2 that touch the window. Some come in two parts with the same tile and day."""
    body = dict(
        collections=["sentinel-2-l2a"],
        bbox=[WEST, SOUTH, EAST, NORTH],
        datetime=f"{START}T00:00:00Z/{START + timedelta(DAYS)}T00:00:00Z",
        limit=200,
    )
    out = []
    while body:
        page = json.loads(fetch(CATALOGUE, body))
        out += page["features"]
        body = (
            next(
                (link["body"] for link in page["links"] if link["rel"] == "next"), None
            )
            if page["features"]
            else None
        )
    found = {}
    for f in out:
        at = datetime.fromisoformat(f["properties"]["datetime"])
        minutes = at.hour * 60 + at.minute + at.second / 60
        day, slot = (
            (at.date() - START).days,
            int(np.argmin([abs(minutes - t) for t in TIMES])),
        )
        assert abs(minutes - TIMES[slot]) < 3
        found.setdefault((f["properties"]["grid:code"], day, slot), []).append(
            (f["properties"]["eo:cloud_cover"], shape(f["geometry"]).buffer(0))
        )
    print(len(out), "images of", len(found), "tiles and days")
    return found


def masks(day):
    """The names of the three cloud masks of a day. On days with an image every 5 minutes it is the first one after the time."""
    d = START + timedelta(day)
    names = sorted(
        re.findall(
            r"<Key>(.*?)</Key>",
            fetch(f"{BUCKET}?list-type=2&prefix=ABI-L2-ACMF/{d:%Y/%j}/16/").decode(),
        )
    )
    found = []
    for t in TIMES:
        near = [
            n
            for n in names
            if t - 960 <= int(re.search(r"_s\d{9}(\d\d)", n)[1]) < t - 960 + 5
        ]
        found.append(near[0] if near else None)
    return found


def ground(n):
    """Latitude and longitude of the pixels of the window, and where they are in the image."""
    g, x, y = (
        n["goes_imager_projection"],
        n["x"][:].astype(float),
        n["y"][:].astype(float),
    )
    a, b, high = (
        g.semi_major_axis,
        g.semi_minor_axis,
        g.perspective_point_height + g.semi_major_axis,
    )
    sx, sy = np.meshgrid(x, y)
    A = np.sin(sx) ** 2 + np.cos(sx) ** 2 * (
        np.cos(sy) ** 2 + (a / b) ** 2 * np.sin(sy) ** 2
    )
    B = -2 * high * np.cos(sx) * np.cos(sy)
    with np.errstate(invalid="ignore"):
        r = (-B - np.sqrt(B**2 - 4 * A * (high**2 - a**2))) / (2 * A)
        px, py, pz = (
            r * np.cos(sx) * np.cos(sy),
            -r * np.sin(sx),
            r * np.cos(sx) * np.sin(sy),
        )
        lat = np.degrees(np.arctan((a / b) ** 2 * pz / np.hypot(high - px, py)))
        lon = g.longitude_of_projection_origin - np.degrees(np.arctan(py / (high - px)))
        inside = (lat > SOUTH) & (lat < NORTH) & (lon > WEST) & (lon < EAST)
    rows, columns = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    cut = slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)
    return lat[cut], lon[cut], cut


def pieces(geometry):
    """Outlines as lon, lat in turn."""
    out = []
    for part in getattr(geometry, "geoms", [geometry]):
        cut = (
            LineString(part.exterior.coords)
            .intersection(box(WEST, SOUTH, EAST, NORTH))
            .simplify(0.008)
        )
        out += [
            np.array(p.coords).round(3).ravel().tolist()
            for p in getattr(cut, "geoms", [cut])
            if p.geom_type == "LineString" and p.length > 0.15
        ]
    return out


if __name__ == "__main__":
    folder = HERE / "data"
    folder.mkdir(exist_ok=True)
    seen = images()
    names = [masks(d) for d in range(DAYS)]
    lat = lon = cut = grid = clear = None
    # download in threads, read in one: netCDF4 crashes otherwise
    with ThreadPoolExecutor(8) as pool:
        for first in range(0, DAYS, 8):
            days = range(first, min(first + 8, DAYS))
            jobs = {
                (d, s): pool.submit(fetch, BUCKET + name)
                for d in days
                for s, name in enumerate(names[d])
                if name
            }
            for (d, s), job in jobs.items():
                with netCDF4.Dataset("mask", memory=job.result()) as n:
                    if clear is None:
                        lat, lon, cut = ground(n)
                        grid, clear = (
                            np.array([n["x"][0], n["y"][0]]),
                            np.full((DAYS, len(TIMES), *lat.shape), 255, "u1"),
                        )
                    assert np.allclose(grid, [n["x"][0], n["y"][0]])
                    assert (np.ma.filled(n["DQF"][cut], 255) == 0).all()
                    clear[d, s] = np.ma.filled(n["ACM"][cut], 255) <= CLEAR
    known = (clear != 255).all((2, 3))
    print("no mask:", [(d, s) for d, s in np.argwhere(~known)])

    countries = {
        f["properties"]["ADMIN"]: shape(f["geometry"])
        for f in json.loads(fetch(NATURAL))["features"]
        if f["properties"]["ADMIN"] in ("Costa Rica", "Nicaragua", "Panama")
    }
    land = max(countries["Costa Rica"].geoms, key=lambda g: g.area)
    mine = contains_xy(land, lon, lat)
    row, column = np.nonzero(mine)
    # a square of 10 km is clear if all its pixels are
    whole = np.ones_like(clear[:, 1], bool)
    padded = np.pad(clear[:, 1] == 1, ((0, 0), (FAR, FAR), (FAR, FAR)), mode="edge")
    for i in range(2 * FAR + 1):
        for j in range(2 * FAR + 1):
            whole &= padded[:, i : i + lat.shape[0], j : j + lat.shape[1]]

    outlines, tiles = defaultdict(list), []
    window = box(WEST, SOUTH, EAST, NORTH)
    for (day, slot), cover, outline in (
        (k[1:], *part) for k, parts in seen.items() for part in parts
    ):
        outlines[day, slot].append(outline)
        if known[day, slot] and outline.intersection(window).area > 0.95 * outline.area:
            under = contains_xy(outline, lon, lat)
            if under.sum() > 500:
                tiles.append(
                    (
                        day,
                        slot,
                        cover,
                        100 * (1 - clear[day, slot][under].mean()),
                        under.sum(),
                    )
                )
    passes, looks = [], []
    for (day, slot), parts in sorted(outlines.items()):
        look = contains_xy(unary_union(parts), lon[mine], lat[mine])
        if look.sum() > 100:
            passes.append((day, slot))
            looks.append(look)
    print(
        len(row),
        "pixels,",
        len(passes),
        "passes over the country,",
        len(tiles),
        "images compared",
    )
    np.savez_compressed(
        folder / "sky.npz", lat=lat[mine].astype("f4"), lon=lon[mine].astype("f4"), row=row.astype("i2"), column=column.astype("i2"), known=known, clear=np.packbits(clear[:, :, mine] == 1, axis=-1), whole=np.packbits(whole[:, mine], axis=-1), passes=np.array(passes, "i2"), looks=np.packbits(np.array(looks), axis=-1), tiles=np.array(tiles)
    )  # fmt: skip
    (folder / "land.json").write_text(
        json.dumps(
            dict(
                coast=pieces(land),
                others=sum((pieces(countries[k]) for k in ("Nicaragua", "Panama")), []),
            ),
            separators=(",", ":"),
        )
    )
