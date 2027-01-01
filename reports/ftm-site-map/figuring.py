"""The figures of a page of chapter 23: one module for the page, and one HTML file a
figure."""

import json
from pathlib import Path

import numpy as np
from drawing import BORROWED, BROWSER, REPORTS, jpeg, thin  # noqa: F401
from read_dates import CONFIG as DATES, piece

from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def ground(years, year, place):
    """A piece of a year's middle picture (top, left, bottom, right in the field), with
    the shades as they were saved, and its size in pixels."""
    top, left, *_ = piece(DATES["field"])
    a, b, c, d = place
    light = years[year][::-1, a - top : c - top, b - left : d - left] / 255
    return dict(src=jpeg(light.transpose(1, 2, 0)), rows=c - a, columns=d - b)


def around(box, half):
    """The square of 2 `half` pixels with a box in its middle, kept inside the piece."""
    top, left, bottom, right = piece(DATES["field"])
    row, column = (np.array(box[:2]) + box[2:]) / 2
    a = int(np.clip(row - half, top, bottom - 2 * half))
    b = int(np.clip(column - half, left, right - 2 * half))
    return a, b, a + 2 * half, b + 2 * half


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
            REPORTS / "ftm-infrastructure/sites.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
