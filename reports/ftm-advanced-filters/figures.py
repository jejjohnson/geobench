"""The figures of a page of chapter 13: one module for the page, and one HTML file a
figure."""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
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


def packed(values, steps=100.0):
    """A map in two bytes a pixel, `steps` to one where its largest number allows it."""
    values = np.asarray(values, float)
    scale = float(min(steps, thin(32000 / np.abs(values).max(), 2)))
    rows, columns = values.shape
    return dict(
        values=pack(values, scale=scale), scale=scale, rows=rows, columns=columns
    )


def photo(light):
    """A picture of the ground from black to white, 0 to 100."""
    light = np.asarray(light, float)
    low, high = np.quantile(light, [0.01, 0.99])
    return packed(np.clip((light - low) / (high - low), 0, 1) * 100, 1.0)


def halves(chance, words):
    """The leak that each method finds half of the time, for a figure: what to call a
    method by its name in the fit."""
    return [
        dict(words=w, half=c["half"], likely=c["likely"])
        for name, w in words.items()
        for c in [chance[name]]
    ]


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
            HERE / "kit.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
