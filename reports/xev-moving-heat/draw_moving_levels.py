"""The figures of tutorial 8.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-moving-heat/dvc.yaml:draw_moving_levels
"""

import json

import numpy as np
from iberia import cells
from maps import draw, grid_of_cells
from moving import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_moving_levels.py")
FIGURES = {
    "meanings": "One level for a life of many years",
    "fate": "What became of the 100-year level of 1950",
    "slopes": "If the warming slows down, or speeds up",
    "test": "Built in the past, and what came after",
    "map": "The level for 2026 to 2075 in every cell",
}


def passed(kept, name, split):
    """How many cells passed the level that should be passed once 0, 1, 2, ... times."""
    times = kept[f"{name}_{split}_times"].astype(int)
    return np.bincount(times, minlength=ASKED["next"] + 1).tolist()


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/moving_levels.json").read_text())
    kept = np.load(HERE / "fits/moving_levels.npz")
    where = cells()
    moves, still = fit["cell"]["place"], fit["cell"]["still"]
    draw(
        "moving_levels",
        "xev_moving_levels.md",
        "iberia-moving-levels",
        FIGURES,
        dict(
            first=int(where.years[0]),
            last=int(where.years[-1]),
            window=ASKED["window"],
            period=ASKED["period"],
            chance=ASKED["chance"],
            next=ASKED["next"],
            maxima=rounded(fit["maxima"], 2),
            yearly={
                k: rounded(v["yearly"], 2)
                for k, v in dict(moves=moves, still=still).items()
            },
            lives={
                k: [[r["years"], *rounded([r["once"], r["rarely"]], 3)] for r in v]
                for k, v in dict(moves=moves["lives"], still=still["lives"]).items()
            },
            old=rounded(moves["old"], 4),
            average=rounded(moves["average"], 4),
            slopes=[
                rounded([r["share"], r["chance"], r["rarely"]], 3)
                for r in moves["bends"]
            ],
            test=[
                dict(
                    split=split,
                    **{
                        k: dict(
                            passed=passed(kept, k, split),
                            broken=round(float(kept[f"{k}_{split}_broken"].mean()), 4),
                        )
                        for k in ("still", "place")
                    },
                )
                for split in ASKED["splits"]
            ],
            place=ASKED["place"],
            map=dict(
                grid_of_cells(where),
                level=pack(kept["place_rarely"], scale=100),
                still=pack(kept["still_rarely"], scale=100),
            ),
        ),
    )
