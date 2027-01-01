"""The figures of a page of chapter 16: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from figures import BORROWED, BROWSER, packed, photo  # noqa: E402, F401


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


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
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )


def ways(trial, words, false):
    """A row for each detector of a trial: the leak that it finds half of the time with
    so many false finds."""
    of = lambda n: trial["ways"][n]["falses"][false]
    return [
        dict(words=w, half=of(n)["half"], likely=of(n)["likely"])
        for n, w in words.items()
    ]
