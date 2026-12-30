"""The figures of tutorial 13.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_space_covariates
"""

import json

import numpy as np
from fields import HERE
from heat import alps
from sheets import network, short
from show import show

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "height": "The hottest day and the height",
    "alps": "A map without and with mountains",
    "section": "A cut through the Alps",
    "guessed": "Stations that the map hasn't seen",
}


def grid(lat, lon, step):
    """Where cells of `step` degrees lie, for the code that draws cells of 0.25°: everything is stretched."""
    wide = 0.25 / step
    corner = lat.min(), lon.min()
    row, column = (np.round((v - a) / step).astype(np.uint8) for v, a in zip((lat, lon), corner, strict=True))
    return dict(corner=[wide * v for v in corner], row=pack(row, "u1"), column=pack(column, "u1"), places={"none": [0, 0]})


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/covariates.json").read_text())
    maps = np.load(HERE / "fits/covariates.npz")
    where, _ = alps()
    cells = np.genfromtxt(HERE / "data/alps_cells.csv", delimiter=",", names=True)
    high = np.flatnonzero(fit["stations"]["high"])
    models = fit["models"]
    everyone = lambda name: [[i, *rounded(g, 1)] for i, g in enumerate(models[name]["guess"])]
    show(
        "space_covariates",
        "xev_space_covariates.md",
        "alps-space-covariates",
        FIGURES,
        network()
        | dict(
            ask=CONFIG["ask"],
            alps=grid(cells["lat"], cells["lon"], CONFIG["step"])
            | dict(
                lat=rounded(cells["lat"], 3),
                lon=rounded(cells["lon"], 3),
                height=cells["height"].round().astype(int).tolist(),
            ),
            maps={k: [rounded(r, 1) for r in maps[k]] for k in ("none", "height", "height_field")},
            stations=dict(
                names=[short(n) for n in where.name],
                lat=rounded(where.lat, 3),
                lon=rounded(where.lon, 3),
                height=where.altitude.round().astype(int).tolist(),
                middle=rounded(fit["stations"]["middle"], 2),
                high=[int(v) for v in fit["stations"]["high"]],
            ),
            guess=dict(
                none=everyone("none"),
                height=everyone("height"),
                climbed=[
                    [int(i), *rounded(g, 1)]
                    for i, g in zip(high, models["height"]["climbed"]["guess"], strict=True)
                ],
            ),
            off={k: {p: models[k]["tests"][p]["off"] for p in ("all", "high")} for k in ("none", "height")}
            | dict(climbed=dict(all=models["height"]["climbed"]["off"])),
        ),
    )
