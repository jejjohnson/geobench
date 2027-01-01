"""The figures of a page of chapter 24: one module for the page, and one HTML file a
figure."""

import json
import sys
from pathlib import Path

import numpy as np
from air import CELL as AIR_CELL
from field import CELLS, NOISE, SIDE

from geobench.tutorials.figures import pack
from geobench.tutorials.pages import write_page


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
sys.path.append(str(REPORTS / "ftm-advanced-filters"))  # the figures of chapter 13

from figures import BORROWED, BROWSER, packed


def fit(name):
    """The numbers of `fits/<name>.json`."""
    return json.loads((HERE / f"fits/{name}.json").read_text())


def field():
    """The sites of the square, and the footprints for `gasOf` of `field.js`, on cells
    of 200 m and with both sides of the wind folded onto each other."""
    f = json.loads((HERE / "data/field.json").read_text())
    with np.load(HERE / "fits/footprints.npz") as made:
        values, speeds = made["values"], made["speeds"]
    count, along, aside = values.shape
    values = (values + values[:, :, ::-1]) / 2
    values = values.reshape(count, along // 2, 2, aside // 2, 2).mean((2, 4))
    values = values[:, :, aside // 4 :] / 3600 * 1e6  # mg m-2 for 1 kg/h
    # the square root, so that the thin far gas keeps its digits
    scale = 32000 / np.sqrt(values.max())
    return dict(
        square=dict(side=SIDE, cells=CELLS, noise=round(1e6 * NOISE, 3)),  # m, mg m-2
        sites=(np.array(f["sites"]) * 1000).round().astype(int).tolist(),
        kind=f["kind"],
        chance=[round(1000 * c, 1) for c in f["chance"]],
        kinds=f["kinds"],
        gas=dict(
            values=pack(np.sqrt(values), scale=scale),
            scale=float(scale),
            speeds=speeds.tolist(),
            cell=2 * AIR_CELL,  # m, of the footprint and not of the picture
            along=along // 2,
            aside=aside // 4,
        ),
    )


def gas(values, steps=10.0):
    """A picture of the square, for `packed`, in mg m-2 and with the north on top."""
    return packed(np.asarray(values)[::-1] * 1e6, steps)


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
            REPORTS / "ftm-mass-balance/mass.js",
            REPORTS / "ftm-plume-inversion/chain.js",
            HERE / "field.js",
            HERE / f"{name}.js",
        ],
        borrowed=BORROWED
        | {
            REPORTS / "gp-four-forms/start.js": ("cholesky", "forward", "normals"),
            REPORTS / "gp-three-approximations/approx.js": ("backward",),
        },
    )
