"""The figures of a page of chapter 14: one module for the page, and one HTML file a figure."""

import json

import numpy as np
from light import HERE

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


REPORTS = HERE.parent
BROWSER = REPORTS.parent / "docs/apps/browser/data"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "rules"),
    REPORTS / "xev-seville-hottest-day/seville.js": ("upright", "arrows"),
}
NOTHING = -32768  # what a pixel holds that can't be used


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def grid(name):
    """The maps of `fits/<name>.npz`."""
    return np.load(HERE / f"fits/{name}.npz")


def full(good, values):
    """Numbers of the pixels that can be trusted, back on their map."""
    out = np.full(good.shape, np.nan)
    out[good] = values
    return out


def gas_map(values, step=10.0):
    """Gas in whole steps of 10 ppm m, for the browser."""
    return pack(np.clip(values / step, -3200, 3200), "i2", missing=NOTHING)


def picture(values):
    """Red, green and blue, 0 … 1, for the browser."""
    return pack(np.clip(np.nan_to_num(values), 0, 1) * 255, "u1")


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each figure; and the same for the page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data,
        drawing=[REPORTS / "ftm-beer-lambert/light.js", HERE / "ground.js", HERE / f"{name}.js"],
        borrowed=BORROWED,
    )
