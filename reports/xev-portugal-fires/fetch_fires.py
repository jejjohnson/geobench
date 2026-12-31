"""The forest fires of Portugal, 2001 to 2015, and what the land is like where they start. Run by hand: the result is `data/`, kept by DVC.

    cd reports/xev-portugal-fires && env PYTHONPATH=../../src uv run --with rasterio==1.4.3 --with pyproj==3.7.2 python fetch_fires.py

The fires are the record of ICNF, in the copy of Central de Dados (public domain, PDDL). The trees are those of the year 2000 from Hansen et al. (2013, CC BY 4.0), so no fire of the record has touched them yet. The people are the map of Meta and CIESIN (about 2020, CC BY 4.0), the crops ESA WorldCover 2021 (CC BY 4.0), the heights the Terrain Tiles on AWS (Mapzen and others), and the border is Natural Earth's (public domain).
"""

import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window, from_bounds
from scipy.spatial import cKDTree

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
TO_GRID = Transformer.from_crs(4326, CONFIG["place"], always_xy=True)


def border():
    """The rings of the mainland, in km on the grid of the record."""
    west, south, east, north = CONFIG["box"]
    countries = json.loads(download(CONFIG["country"]))["features"]
    portugal = next(c for c in countries if c["properties"]["ADMIN"] == "Portugal")
    rings = []
    for polygon in portugal["geometry"]["coordinates"]:
        lon, lat = np.array(polygon[0]).T[:2]
        if west < lon.mean() < east and south < lat.mean() < north:
            x, y = TO_GRID.transform(lon, lat)
            rings.append(np.c_[x, y] / 1e3)
    return sorted(rings, key=len, reverse=True)


class Cells:
    """Square cells over the mainland, which gather the pixels of finer maps."""

    def __init__(self, rings):
        d = CONFIG["cell"]
        every = np.concatenate(rings)
        self.low = np.floor(every.min(0) / d) * d
        self.shape = tuple(np.ceil((every.max(0) - self.low) / d).astype(int))
        fine = CONFIG["fine"]
        n = round(d / fine)
        size = (self.shape[1] * n, self.shape[0] * n)
        top = self.low[1] + self.shape[1] * d
        shapes = [dict(type="Polygon", coordinates=[r.tolist()]) for r in rings]
        land = rasterize(
            shapes, size, transform=from_origin(self.low[0], top, fine, fine)
        )
        land = land[::-1].T  # x first, both going up
        self.land = land.reshape(self.shape[0], n, self.shape[1], n).mean((1, 3))

    def gather(self, pixels):
        """Sums over the pixels in each cell: their number, their values and the squares."""
        n = self.shape[0] * self.shape[1]
        sums = np.zeros((3, n))
        for lon, lat, value in pixels:
            x, y = TO_GRID.transform(lon, lat)
            i = np.floor((x / 1e3 - self.low[0]) / CONFIG["cell"]).astype(int)
            j = np.floor((y / 1e3 - self.low[1]) / CONFIG["cell"]).astype(int)
            ok = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
            at = i[ok] * self.shape[1] + j[ok]
            for k, w in enumerate((None, value[ok], value[ok] ** 2)):
                sums[k] += np.bincount(at, w, n)
        return sums.reshape(3, *self.shape)


def pixels(address, thin=1):
    """The pixels of a raster in the box, some rows at a time: longitude, latitude, value."""
    west, south, east, north = CONFIG["box"]
    with rasterio.open(address) as f:
        box = from_bounds(
            max(west, f.bounds.left),
            max(south, f.bounds.bottom),
            min(east, f.bounds.right),
            min(north, f.bounds.top),
            f.transform,
        )
        first, last = round(box.row_off), round(box.row_off + box.height)
        left, right = round(box.col_off), round(box.col_off + box.width)
        for row in range(first, last, CONFIG["rows"]):
            size = min(CONFIG["rows"], last - row), right - left
            shape = tuple(max(n // thin, 1) for n in size)  # from the overviews
            values = f.read(1, window=Window(left, row, *size[::-1]), out_shape=shape)
            i, j = (np.indices(shape) + 0.5) * np.divide(size, shape)[:, None, None]
            at = f.transform
            yield (
                (at.c + (left + j) * at.a).ravel(),
                (at.f + (row + i) * at.e).ravel(),
                values.ravel(),
            )


def people():
    """The pixels with somebody in them."""
    for lon, lat, value in pixels("/vsicurl/" + CONFIG["people"]):
        ok = np.isfinite(value) & (value > 0)
        yield lon[ok], lat[ok], value[ok].astype(float)


def trees():
    """The share of each pixel under trees in 2000, %."""
    for north in (40, 50):
        for lon, lat, value in pixels(
            f"/vsicurl/{CONFIG['trees'].format(north)}", CONFIG["thin"]["trees"]
        ):
            yield lon, lat, value.astype(float)


def crops():
    """Whether each pixel is a field, among the pixels that are land."""
    west, south, east, north = CONFIG["box"]
    for a in range(int(south // 3 * 3), int(north) + 1, 3):
        for b in range(int(west // 3 * 3), int(np.ceil(east)), 3):
            name = f"N{a:02d}W{-b:03d}"
            try:
                for lon, lat, value in pixels(
                    f"/vsicurl/{CONFIG['cover'].format(name)}", CONFIG["thin"]["cover"]
                ):
                    yield lon, lat, (value == CONFIG["crops"]).astype(float)
            except rasterio.errors.RasterioIOError as error:
                if "404" not in str(error):  # only a tile of nothing but sea is missing
                    raise


def heights():
    """The height of each pixel above the sea, m."""
    west, south, east, north = CONFIG["box"]
    z = CONFIG["zoom"]
    n = 2**z

    def row(lat):
        return (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n

    tiles = [
        (a, b)
        for a in range(int((west + 180) / 360 * n), int((east + 180) / 360 * n) + 1)
        for b in range(int(row(north)), int(row(south)) + 1)
    ]

    def one(tile):
        a, b = tile
        with (
            MemoryFile(download(f"{CONFIG['terrain']}/{z}/{a}/{b}.png")) as f,
            f.open() as png,
        ):
            red, green, blue = png.read()[:3].astype(float)
        i, j = np.indices(red.shape)
        lat = np.degrees(
            np.arctan(np.sinh(np.pi * (1 - 2 * (b + (i + 0.5) / 256) / n)))
        )
        lon = (a + (j + 0.5) / 256) / n * 360 - 180
        return (
            lon.ravel(),
            lat.ravel(),
            np.maximum(red * 256 + green + blue / 256 - 32768, 0).ravel(),
        )

    with ThreadPoolExecutor(8) as pool:
        yield from pool.map(one, tiles)


def fires():
    """The forest fires of each year that burned enough, with their place in km."""
    first, last = CONFIG["years"]
    tables = []
    for year in range(first, last + 1):
        table = pd.read_csv(
            io.BytesIO(download(CONFIG["fires"].format(year))), low_memory=False
        )
        table = table.rename(columns={"reacendimentos": "reacendimento"})
        table = table[
            (table.tipo == "Florestal") & (table.area_total >= CONFIG["least"])
        ]
        tables.append(
            pd.DataFrame(
                dict(
                    when=pd.to_datetime(
                        table.data_alerta + " " + table.hora_alerta.fillna("12:00:00")
                    ),
                    x=pd.to_numeric(table.x, errors="coerce") / 1e3,
                    y=pd.to_numeric(table.y, errors="coerce") / 1e3,
                    area=table.area_total,
                    forest=table.area_povoamento,
                    shrub=table.area_mato,
                    rekindled=table.reacendimento.astype(int),
                    cause=table.tipo_causa.fillna(""),
                )
            )
        )
        print(year, len(table))
    return pd.concat(tables).sort_values(
        ["when", "x", "y"], kind="stable", ignore_index=True
    )


if __name__ == "__main__":
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    (HERE / "data").mkdir(exist_ok=True)
    rings = border()
    (HERE / "data/border.json").write_text(
        json.dumps([r.round(2).tolist() for r in rings])
    )
    cells = Cells(rings)
    d = CONFIG["cell"]
    i, j = np.where(cells.land > 0)
    middle = np.c_[i, j] * d + cells.low + d / 2
    with ThreadPoolExecutor(4) as pool:
        maps = heights, trees, crops, people
        high, tree, field, folk = pool.map(lambda f: cells.gather(f()), maps)
    mean = high[1] / high[0]
    table = pd.DataFrame(
        dict(
            x=middle[:, 0],
            y=middle[:, 1],
            land=cells.land[i, j].round(4),
            height=mean[i, j].round(1),
            rough=np.sqrt(np.maximum(high[2] / high[0] - mean**2, 0))[i, j].round(1),
            trees=(tree[1] / tree[0])[i, j].round(2),
            crops=(field[1] / field[0])[i, j].round(4),
            people=folk[1][i, j].round(1),
        )
    )
    table.to_csv(HERE / "data/cells.csv", index=False)
    found = fires()
    # a fire without a place, or with one in the sea or abroad
    away = cKDTree(middle).query(np.nan_to_num(found[["x", "y"]].to_numpy(), nan=-1e6))[
        0
    ]
    lost = away > CONFIG["far"]
    found[~lost].round({"x": 3, "y": 3, "area": 4, "forest": 4, "shrub": 4}).to_csv(
        HERE / "data/fires.csv", index=False
    )
    print(
        len(table),
        "cells,",
        round(float((table.land * d**2).sum())),
        "km2,",
        round(table.people.sum()),
        "people",
    )
    print((~lost).sum(), "fires;", lost.sum(), "without a place on the map")
