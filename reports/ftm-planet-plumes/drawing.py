"""The figures of a page of chapter 34: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

import numpy as np
from figures import BORROWED, BROWSER, packed


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def tile(gas):
    """A tile as ppb over its middle, holes as the smallest number."""
    over = np.clip(gas - np.nanmedian(gas), -99, 150)
    return packed(np.where(np.isfinite(over), over, -160), 100.0)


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
            REPORTS / "ftm-matched-filter/maps.js",
            REPORTS / "ftm-advanced-filters/kit.js",
            HERE / "world.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
