"""What the land is like at the stations and on the maps: height, the hills around, the way to the sea, forest and towns. Run by hand after the other `fetch_` scripts: the result is `data/`, kept by DVC.

    cd reports/xev-spatial-fields && env PYTHONPATH=../../src:../xev-iberia-stations uv run --with rasterio==1.4.3 python fetch_land.py

The heights are the Terrain Tiles on AWS (Mapzen and others, from SRTM, EU-DEM and more), the land cover is ESA WorldCover 2021 (CC BY 4.0), and the coast is Natural Earth's (public domain).
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from fields import HERE, ball
from network import stations
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
STEP = CONFIG["step"]


class Raster:
    """A field on a grid of `step` degrees, with a margin round the box (south, north, west, east)."""

    def __init__(self, box):
        south, north, west, east = box
        m = CONFIG["margin"]
        self.lat = np.arange(south - m, north + m, STEP) + STEP / 2
        self.lon = np.arange(west - m, east + m, STEP) + STEP / 2

    def heights(self):
        """Metres above the sea, from the nearest pixel of the tiles."""
        z = CONFIG["zoom"]
        x = (self.lon + 180) / 360 * 2**z
        s = np.arcsinh(np.tan(np.radians(self.lat)))
        y = (1 - s / np.pi) / 2 * 2**z
        out = np.empty((len(y), len(x)))
        tiles = [(a, b) for a in np.unique(x.astype(int)) for b in np.unique(y.astype(int))]

        def one(tile):
            a, b = tile
            with MemoryFile(download(f"{CONFIG['terrain']}/{z}/{a}/{b}.png")) as f, f.open() as png:
                r, g, blue = png.read()[:3].astype(float)
            return r * 256 + g + blue / 256 - 32768

        with ThreadPoolExecutor(8) as pool:
            for (a, b), h in zip(tiles, pool.map(one, tiles), strict=True):
                i, j = np.where(y.astype(int) == b)[0], np.where(x.astype(int) == a)[0]
                row, column = ((y[i] - b) * 256).astype(int), ((x[j] - a) * 256).astype(int)
                out[np.ix_(i, j)] = h[np.ix_(row, column)]
        return out

    def cover(self):
        """The class of the land cover in 2021, from the overviews of the 10 m map; 0 where there is no tile."""
        out = np.zeros((len(self.lat), len(self.lon)), "u1")
        tiles = [(a, b) for a in np.unique(np.floor(self.lat / 3) * 3).astype(int) for b in np.unique(np.floor(self.lon / 3) * 3).astype(int)]

        def one(tile):
            a, b = tile
            name = f"{'NS'[int(a < 0)]}{abs(a):02d}{'EW'[int(b < 0)]}{abs(b):03d}"
            n = round(3 / STEP)
            try:
                with rasterio.open(f"/vsicurl/{CONFIG['cover'].format(name)}") as f:
                    return f.read(1, out_shape=(n, n))[::-1]
            except rasterio.errors.RasterioIOError as error:
                if "404" not in str(error):  # only a tile of nothing but sea is missing
                    raise
                return np.zeros((n, n), "u1")

        with ThreadPoolExecutor(4) as pool:
            for (a, b), got in zip(tiles, pool.map(one, tiles), strict=True):
                i = np.where((self.lat > a) & (self.lat < a + 3))[0]
                j = np.where((self.lon > b) & (self.lon < b + 3))[0]
                out[np.ix_(i, j)] = got[np.ix_(((self.lat[i] - a) / STEP).astype(int), ((self.lon[j] - b) / STEP).astype(int))]
        return out

    def land(self, shapes):
        """True on land, from the polygons of the coast."""
        place = from_origin(self.lon[0] - STEP / 2, self.lat[-1] + STEP / 2, STEP, STEP)
        shape = (len(self.lat), len(self.lon))
        return rasterize(shapes, shape, transform=place)[::-1] > 0


def around(raster, field, lat, lon, km):
    """The mean of a field in a disc round each place."""
    out = []
    for a, b in zip(lat, lon, strict=True):
        dy = (raster.lat - a) * 111.2
        dx = (raster.lon - b) * 111.2 * np.cos(np.radians(a))
        i, j = np.abs(dy) < km, np.abs(dx) < km
        inside = dy[i][:, None] ** 2 + dx[j] ** 2 < km**2
        out.append(field[np.ix_(i, j)][inside].mean())
    return np.array(out)


def edge(land, raster):
    """The land cells that touch the sea: a coast of points, as a tree in km."""
    sea = np.pad(~land, 1, constant_values=False)
    near = sea[:-2, 1:-1] | sea[2:, 1:-1] | sea[1:-1, :-2] | sea[1:-1, 2:]
    i, j = np.where(land & near)
    return cKDTree(ball(raster.lat[i], raster.lon[j]))


def described(raster, fields, lat, lon, height):
    """The features of places: height, the mean height around, the way to the sea, and the shares of forest and towns."""
    high, cover, land, coast = fields
    km = CONFIG["around"]
    dry = np.where(land, np.maximum(high, 0.0), 0.0)
    return pd.DataFrame(
        dict(
            altitude=height,
            hills=around(raster, dry, lat, lon, km["hills"]).round(1),
            sea=coast.query(ball(lat, lon))[0].round(2),
            trees=around(raster, cover == 10, lat, lon, km["cover"]).round(4),
            towns=around(raster, cover == 50, lat, lon, km["cover"]).round(4),
        )
    )


if __name__ == "__main__":
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    shapes = [f["geometry"] for f in json.loads(download(CONFIG["coast"]))["features"]]
    seen, others = stations()[0], pd.read_csv(HERE / "data/gauges.csv", index_col=0)
    alps = pd.read_csv(HERE / "data/alps.csv", index_col=0)
    heat = pd.read_csv(HERE / "data/heat.csv", index_col=0)
    iberia = pd.concat([seen, others, heat])
    sites = dict(iberia=iberia[~iberia.index.duplicated()], alps=alps)
    for name, box in CONFIG["boxes"].items():
        raster = Raster(box)
        high, cover = raster.heights(), raster.cover()
        land = raster.land(shapes)
        fields = high, cover, land, edge(land, raster)
        where = sites[name]
        table = described(raster, fields, where.lat, where.lon, where.altitude.to_numpy())
        table.index = where.index
        table.to_csv(HERE / f"data/{name}_land.csv")
        at = raster.heights()[np.abs(raster.lat[:, None] - where.lat.to_numpy()).argmin(0), np.abs(raster.lon[:, None] - where.lon.to_numpy()).argmin(0)]
        print(name, "tiles minus stations, m:", np.quantile(at - where.altitude, (0.05, 0.5, 0.95)))
        # the cells of the map: the means over their land
        d = CONFIG["cell"][name]
        south, north, west, east = box
        if name == "iberia":  # those of tutorial 2.2
            with np.load(HERE.parent / "xev-iberia-space-maxima/fits/maxima.npz") as f:
                middles = list(zip(f["latitude"], f["longitude"], strict=True))
        else:
            middles = [
                (a, b)
                for a in np.arange(south, north + d / 2, d)
                for b in np.arange(west, east + d / 2, d)
            ]
        rows = []
        for a, b in middles:
            some = np.ix_(np.abs(raster.lat - a) < d / 2, np.abs(raster.lon - b) < d / 2)
            dry = land[some]
            if name == "iberia" or dry.mean() > CONFIG["dry"]:
                h = high[some][dry] if dry.any() else np.zeros(1)
                rows.append((a, b, h.mean(), h.min(), h.max()))
        cells = pd.DataFrame(rows, columns=["lat", "lon", "height", "lowest", "highest"]).round(4)
        more = described(raster, fields, cells.lat, cells.lon, cells.height)
        cells.join(more.drop(columns="altitude")).to_csv(HERE / f"data/{name}_cells.csv", index=False)
        print(name, len(cells), "cells")
