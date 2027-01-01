"""One oil field: its picture, and the pads and tanks that the open map has there."""

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG, FETCH = read_settings(__file__), read_settings(HERE / "fetch_fields.py")


def looks(light):
    """What a network sees: ln(reflectance), (band, row, column), about zero and one."""
    c, l = CONFIG["look"], CONFIG["light"]
    middle = np.array(c["middle"], "float32")[:, None, None]
    ln = np.log(np.maximum(light, l["dark"]) / l["scale"], dtype="float32")
    return (ln - middle) / np.float32(c["spread"])


class Field:
    """A field on its pixels. Places are (row, column), from the north-west corner.

    Attributes:
        light: Reflectance times 10,000, (band, row, column).
        pads: The outlines of pads, in pixels (x is the column, y is the row).
        small: Outlines too small for a pad.
        tanks: The middle of each storage tank, (tank, 2).
    """

    def __init__(self, name):
        self.name, self.where = name, FETCH["fields"][name]["where"]
        self.light = np.load(HERE / f"fields/{name}.npz")["light"]
        self.side = self.light.shape[1]
        rows = json.loads((HERE / f"fields/{name}.json").read_text())
        shapes = shapely.from_wkt([r["shape"] for r in rows])
        unit = CONFIG["unit"]
        self.shapes = shapely.transform(
            shapes, lambda p: np.stack([p[:, 0] / unit, self.side - p[:, 1] / unit], 1)
        )
        self.kind = np.array([r["kind"] for r in rows])
        self.edited = np.array([r["edited"] for r in rows])
        tags = list(CONFIG["tags"]) + [None] * (name in CONFIG["untagged"])
        oil = np.array([r["of"] in tags for r in rows]) & (self.kind == "industrial")
        hectares = shapely.area(self.shapes) * unit**2 / 1e4
        low, high = CONFIG["hectares"]
        self.is_pad = oil & (hectares >= low) & (hectares <= high)
        self.pads = self.shapes[self.is_pad]
        self.small = self.shapes[oil & (hectares < low)]
        middle = shapely.centroid(self.shapes[self.kind == "tank"])
        self.tanks = shapely.get_coordinates(middle)[:, ::-1]

    @cached_property
    def seen(self):
        """The picture as a network gets it."""
        return looks(self.light)

    @cached_property
    def radar(self):
        """The mean power of all radar passes, (VV and VH, row, column), as a network
        gets it. Only the Delaware field has it."""
        with np.load(HERE / "fields/radar.npz") as file:
            power = sum(10 ** (file[k].astype("float32") / 10) for k in file)
            decibels = 10 * np.log10(power / len(file.files))
        c = CONFIG["radar"]
        middle = np.array(c["middle"], "float32")[:, None, None]
        return ((decibels - middle) / c["spread"]).astype("float32")

    @cached_property
    def middles(self):
        """The middle of each pad, (pad, 2)."""
        return shapely.get_coordinates(shapely.centroid(self.pads))[:, ::-1]

    @cached_property
    def boxes(self):
        """The box around each pad: top, left, bottom, right."""
        return shapely.bounds(self.pads)[:, [1, 0, 3, 2]]

    def drawn(self, shapes, touched=False):
        """A mask of outlines."""
        size = self.side, self.side
        if len(shapes) == 0:
            return np.zeros(size, bool)
        # a pixel grid whose rows run down, as the outlines' do
        grid = from_origin(0, 0, 1, -1)
        return rasterize(
            [(s, 1) for s in shapes], size, transform=grid, all_touched=touched
        ).astype(bool)

    def grey(self, box):
        """Brightness in the visible for a figure, 0 to 255, of a box of the picture."""
        rows, columns = box
        part = self.light[:3, rows, columns].mean(0)
        low, high = np.percentile(part, [1, 99.5])
        return np.clip((part - low) / (high - low), 0, 1) ** 0.7 * 255
