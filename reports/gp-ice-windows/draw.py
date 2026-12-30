"""The figures of the page on local GPs, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ice-windows/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/local.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/local.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`), and the ones in BORROWED come from three other reports.
"""

import json
import re

import numpy as np
from arctic import EAST, NORTH, STEP
from hide import WAYS
from model import HERE, published
from score import MODELS, REGIONS

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "css"),
    HERE.parent / "gp-stopping-early/stopping.js": ("mix", "ramp", "legend"),
    HERE.parent / "gp-ship-lane/lane.js": ("repaint",),
}
FIGURES = {
    "data": "Nine days of three satellites",
    "windows": "One pass, five windows",
    "experts": "Five experts on one pass",
    "seams": "A patch of 600 km",
    "settings": "What each window found",
    "arctic": "The whole Arctic",
    "triangle": "Three places, two windows",
    "trust": "One satellite hidden at a time",
}
SHOWN = CONFIG["shown"]  # km, east and north
LOW, HIGH, BAR = CONFIG["low"], CONFIG["high"], CONFIG["bar"]  # cm
FROM, HEADING = (
    np.array(CONFIG["from"]),
    np.array(CONFIG["heading"]),
)  # the pass of the page, km
PIECE, FIRST, PIECES = CONFIG["piece"], CONFIG["first"], CONFIG["pieces"]  # km


def shade(values, low, high):
    """1 to 255 for the colours, 0 where there is nothing."""
    level = np.clip((np.nan_to_num(values) - low) / (high - low), 0, 1)
    return pack(np.where(np.isfinite(values), 1 + 254 * level, 0).round(), "u1")


def averages(X, y):
    """The readings, averaged over the map's pixels."""
    i, j = (
        np.floor((X[:, 0] - EAST[0]) / STEP + 0.5).astype(int),
        np.floor((X[:, 1] - NORTH[0]) / STEP + 0.5).astype(int),
    )
    inside = (i >= 0) & (j >= 0) & (i < len(EAST)) & (j < len(NORTH))
    cell = (j * len(EAST) + i)[inside]
    size, total = (
        np.bincount(cell, w, len(EAST) * len(NORTH)) for w in (None, y[inside])
    )
    return np.where(size > 0, total / np.maximum(size, 1), np.nan)


def one_pass(X, y):
    """Means over 25 km along one satellite pass of 1 March: distance in km, height in cm."""
    along, across = (
        (X[:, :2] - FROM) @ HEADING,
        (X[:, :2] - FROM) @ np.array([HEADING[1], -HEADING[0]]),
    )
    mine = (np.abs(across) < 5) & (X[:, 2] == 0)
    piece = np.floor(along[mine] / PIECE).astype(int) - FIRST
    return [
        [k * PIECE, round(float(y[mine][piece == k].mean()), 1)]
        for k in range(PIECES)
        if (piece == k).sum() >= 2
    ]


def figure_data():
    X, y = published()
    fits = {
        name: json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("patch", "scores")
    }
    with np.load(HERE / "fits/arctic.npz") as file:
        arctic = dict(file)
    with np.load(HERE / "fits/patch.npz") as file:
        patch = {
            name: pack((100 * file[name]).round(), "i2")
            for name in file.files
            if name not in ("cut150", "fade150")
        }
    x, up = (
        (axis > low) & (axis < high)
        for axis, (low, high) in zip((EAST, NORTH), SHOWN, strict=True)
    )
    crop = lambda field: field.reshape(len(NORTH), len(EAST))[np.ix_(up, x)]  # noqa: E731
    today = X[:, 2] == 0
    scores = fits["scores"]
    trust = {
        m: {
            w: {
                k: scores["scores"][m][w][k]
                for k in (
                    "error",
                    "block_error",
                    "inside",
                    "gain",
                    "block_less",
                    "regions",
                )
            }
            for w in WAYS
        }
        for m in MODELS
    }
    return dict(
        nx=int(x.sum()), ny=int(up.sum()), x0=float(EAST[x][0] - STEP / 2), y0=float(NORTH[up][0] - STEP / 2),
        obs=shade(crop(averages(X, y)), LOW, HIGH), one=shade(crop(averages(X[today], y[today])), LOW, HIGH),
        cut=shade(crop(arctic["cut"]), LOW, HIGH), fade=shade(crop(arctic["fade"]), LOW, HIGH), bar=shade(crop(arctic["bar"]), 0, BAR),
        win=arctic["windows"].round(1).tolist(), patch=patch, trust=trust, regions=[[r, scores["regions"][r]] for r in REGIONS], **{"pass": one_pass(X, y)},
    )  # fmt: skip


if __name__ == "__main__":
    module = re.sub(
        r", themed = .*",
        ";",
        figure_module(
            INTRO / "start.js", "gp_local.md", [HERE / "windows.js"], BORROWED
        ),
    )
    module = with_data(module, figure_data())
    print(write_figures(HERE / "html", "local", module, FIGURES, INTRO / "start.css"))
