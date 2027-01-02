"""The figures of a page of chapter 33: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
OLD = REPORTS / "ftm-around-the-planet"
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from figures import BORROWED, BROWSER


WORDS = {
    "boreal_america": "boreal America",
    "north_america": "North America",
    "tropical_america": "tropical America",
    "south_america": "south of S. America",
    "europe": "Europe",
    "russia": "Russia",
    "south_asia": "South Asia",
    "middle_east": "Middle East",
    "north_africa": "North Africa",
    "tropical_africa": "tropical Africa",
    "southern_africa": "southern Africa",
    "east_asia": "East Asia",
    "southeast_asia": "Southeast Asia",
    "australia": "Australia",
}


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def packed(values, top=None):
    """Maps in two bytes a box, all on one scale; `top` is where they are cut off."""
    values = np.asarray(values, float)
    top = np.nanmax(np.abs(values)) if top is None else top
    scale = float(thin(32000 / top, 3))
    short = np.clip(np.nan_to_num(values), -top, top)
    return dict(values=pack(short, scale=scale), scale=scale)


def coast():
    """The coasts of the world in tenths of a degree, a large number between lines."""
    lines = json.loads((OLD / "data/coast.json").read_text())
    flat = [v for xy in lines for v in [*np.ravel(xy), 32000, 32000]]
    return pack(np.array(flat, float), scale=1.0)


def draw(name, bench, figures, data, sources, where):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs. `sources`
    are [kind, region], `where` the map of the regions' numbers."""
    regions = dict(
        sources=[[int(kind == "wetlands"), WORDS[region]] for kind, region in sources],
        words=list(WORDS.values()),
        map=packed(where),
    )
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        dict(data, coast=coast(), regions=regions),
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            REPORTS / "ftm-matched-filter/maps.js",
            REPORTS / "ftm-advanced-filters/kit.js",
            REPORTS / "ftm-planet-boxes/planet.js",
            OLD / "world.js",
            HERE / "shared.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
