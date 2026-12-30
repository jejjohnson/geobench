"""The figures of tutorial 10.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-drifting-heat/dvc.yaml:draw_region
"""

import json

import numpy as np
from laws import CONFIG as LAWS
from maps import BORROWED, DRIVERS, REPORTS, grid_of_cells
from sheets import draw
from walk import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CURVES = REPORTS / "xev-moving-heat/moving.js"
FIGURES = {
    "together": "36 stations, one climate",
    "parts": "One hottest day, taken apart",
    "hot": "One hot station, or all of them",
    "map": "Who goes its own way",
    "hidden": "Thirty years without a thermometer",
}


class Cells:
    """Where the cells of the map are."""

    def __init__(self):
        with np.load(REPORTS / "xev-iberia-space-maxima/fits/maxima.npz") as f:
            self.latitude, self.longitude = f["latitude"], f["longitude"]


def short(name):
    """A station's name in a few letters."""
    for start, word in CONFIG["names"].items():
        if name.startswith(start):
            return word
    name = name.split(",")[0].replace(" AEROPUERTO", "").replace(" BASE AÉREA", "")
    small = {"De", "Del", "La"}
    words = [w.lower() if w in small else w for w in name.title().split()]
    return " ".join(words)


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/region.json").read_text())
    tests = json.loads((HERE / "fits/region_tests.json").read_text())
    hidden = {}
    for row in tests["hidden"]:
        for i, mean, sd in zip(row["stations"], row["expected"], row["sd"], strict=True):
            both = [rounded(mean, 1), rounded(sd, 2)]
            hidden.setdefault(row["model"], {})[i] = both
    lines = ("place", "level")
    draw(
        "region",
        "xev_region.md",
        "iberia-shared-climate",
        FIGURES,
        dict(
            first=fit["years"][0],
            period=LAWS["period"],
            since=fit["since"],
            names=[short(n) for n in fit["names"]],
            lat=rounded(fit["lat"], 3),
            lon=rounded(fit["lon"], 3),
            y=[[None if v is None else round(v, 1) for v in row] for row in fit["y"]],
            region=rounded(fit["region"], 2),
            summers=rounded(fit["summers"], 2),
            apart=rounded(fit["apart"], 1),
            gone=rounded(fit["gone"], 2),
            both={k: rounded(fit["both"][k], 1) for k in lines},
            alone={k: rounded(fit["alone"][k], 1) for k in lines},
            hot=rounded(fit["hot"], 2),
            hotter=fit["hotter"],
            hidden=hidden,
            hidden_from=tests["hidden_from"],
            map=grid_of_cells(Cells()),
        ),
        shared=(DRIVERS / "drivers.js",),
        borrowed=BORROWED | {CURVES: ("band", "middle", "yearAxis")},
    )
