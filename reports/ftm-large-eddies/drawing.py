"""The figures of a page of chapter 6: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from plumax.gauss_plume import BRIGGS_DISPERSION_PARAMS

from figures import BORROWED, BROWSER, packed


# Briggs' curves as plumax has them, for chapter 3's plume.js
RURAL = {m: np.round(p, 6).tolist() for m, p in BRIGGS_DISPERSION_PARAMS.items()}


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def reading(values):
    """A map of readings in ppm m, in two bytes a pixel."""
    return packed(values, 1.0)


def draw(name, bench, figures, data):
    """Write `html/<name>/<name>.mjs`, which plumax's page loads, and a file for each
    figure; and the same for the page of the bench in the browser of the docs."""
    write_page(
        HERE,
        name,
        f"ftm_{name}.md",
        BROWSER / bench,
        figures,
        data | {"rural": RURAL},
        drawing=[
            REPORTS / "ftm-beer-lambert/light.js",
            REPORTS / "ftm-matched-filter/maps.js",
            REPORTS / "ftm-advanced-filters/kit.js",
            REPORTS / "ftm-near-ground/air.js",
            REPORTS / "ftm-gaussian-plume/plume.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
