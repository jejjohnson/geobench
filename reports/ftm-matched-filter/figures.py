"""The figures of a page of chapter 12: one module for the page, and one HTML file a
figure."""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CROP = read_settings(HERE / "ground.py")["crop"]
REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "rules"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def packed(values):
    """A map in two bytes a pixel, as fine as its largest number allows."""
    values = np.asarray(values, float)
    scale = float(min(10.0, thin(32000 / np.abs(values).max(), 2)))
    return dict(values=pack(values, scale=scale), scale=scale)


def crop(maps, published):
    """Maps of the piece that is shown, with the published sources in it."""
    (top, bottom), (west, east) = CROP["rows"], CROP["columns"]
    return dict(
        rows=bottom - top,
        columns=east - west,
        maps={name: packed(values) for name, values in maps.items()},
        marks=[
            dict(name=p["name"], row=p["row"] - top, column=p["column"] - west)
            for p in published
            if top <= p["row"] < bottom and west <= p["column"] < east
        ],
    )


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            HERE / "maps.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
