"""The figures of a page of chapter 15: one module for the page, and one HTML file a
figure. The maps and the helpers are those of chapter 12."""

import json
import sys

from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-matched-filter"))

from figures import BORROWED, BROWSER, crop, packed  # noqa: E402

from geobench.tutorials.pages import write_page  # noqa: E402


__all__ = ["crop", "draw", "fit", "packed"]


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
            HERE.parent / "ftm-beer-lambert/light.js",
            HERE.parent / "ftm-matched-filter/maps.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED,
    )
