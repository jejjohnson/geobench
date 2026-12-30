"""The figures of tutorial 13.6, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_many_places
"""

import json

import numpy as np
from draw_space_covariates import short
from fields import HERE, RADIUS
from sheets import network
from show import show

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "bell": "A record as a bell curve",
    "kernel": "A kernel made of a few shapes",
    "ladder": "How many shapes are enough?",
    "shapes": "The map from a few shapes",
    "clock": "What it costs",
}


def on_ground(Z):
    """Latitude and longitude of points of `fields.ball`."""
    x, y, z = np.asarray(Z).T / RADIUS
    return np.degrees(np.stack([np.arcsin(z), np.arctan2(y, x)], 1))


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/many.json").read_text())
    maps = np.load(HERE / "fits/many.npz")
    drawn = CONFIG["drawn"]
    kept = ["all", *(f"{k}{m}" for k in ("waves", "bumps") for m in drawn)]
    show(
        "many_places",
        "xev_many_places.md",
        "iberia-many-places",
        FIGURES,
        network()
        | dict(
            drawn=drawn,
            bells=[b | dict(name=short(b["name"])) for b in fit["bells"]],
            ladder={
                k: [[r["shapes"], round(r["fits"], 4), round(r["off"][0], 5), round(r["sure"][0], 4)] for r in v]
                for k, v in fit["ladder"].items()
            },
            costs=fit["costs"],
            # thousandths of a logarithm: the middle of log μ and its spread
            maps={
                k: dict(middle=pack(maps[k][:, 0, 0], scale=1000), sure=pack(maps[k][:, 0, 1], scale=1000))
                for k in kept
            },
            chosen={str(m): [rounded(r, 2) for r in on_ground(fit["chosen"][str(m)])] for m in drawn},
        ),
    )
