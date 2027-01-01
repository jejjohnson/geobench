"""The figures of a page of chapter 17: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.digits import thin  # noqa: F401
from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from figures import BORROWED, BROWSER, packed, photo  # noqa: E402, F401


RULE = read_settings(HERE / "worlds.py")


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def bits(mask):
    """A mask, a bit a pixel."""
    mask = np.asarray(mask) > 0
    rows, columns = mask.shape
    return dict(bits=pack(np.packbits(mask), "uint8"), rows=rows, columns=columns)


def numbered(names):
    """A map of whole numbers, as it is."""
    return packed(names, 1)


def leak(name, rates=(2, 3, 5), steps=20):
    """A leak of `fit_shown.py` at some sizes: the filter's map and its true mask."""
    f = fit("shown")
    one = f["leaks"][name]
    return [
        dict(rate=round(f["rates"][k]), map=packed(one[k]["map"], steps),
             truth=bits(np.array(one[k]["gas"]) > RULE["seen"]))
        for k in rates
    ]  # fmt: skip


def variation():
    """Total variation with the weight and the two lines that were best on practice."""
    f = fit("level_sets")
    best = [f["best"][k] for k in ("weight", "low")]
    return next(r for r in f["flat"] if r["part"] == "test" and [r["weight"], r["low"]] == best)


def way(words, colour, row, **more):
    """A line of `bySize`: a summary of `worlds.summary`."""
    keep = {k: thin(row[k], 3) for k in ("all", "share", "half", "likely")}
    return dict(words=words, colour=colour, **keep, **more)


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
            HERE / "masks.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
