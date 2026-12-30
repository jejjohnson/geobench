"""The figures of tutorial 8.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-moving-heat/dvc.yaml:draw_all_moving
"""

import json

import numpy as np
from iberia import cells
from maps import draw, grid_of_cells
from moving import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_all_moving.py")
FIGURES = {
    "dials": "Three lines in one law",
    "cell": "Madrid, with one, two or three lines",
    "luck": "How many cells show a trend by luck?",
    "map": "Three trends in every cell",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/all_moving.json").read_text())
    kept = np.load(HERE / "fits/all_moving.npz")
    where = cells()
    # each trend from the smallest model that has it, except that the shape needs all three
    said = dict(place="place", width="width", bend="all")
    draw(
        "all_moving",
        "xev_all_moving.md",
        "iberia-three-trends",
        FIGURES,
        dict(
            years=[int(v) for v in where.years[[0, -1]]],
            asked=ASKED["asked"],
            period=ASKED["period"],
            maxima=rounded(fit["maxima"], 2),
            middle=rounded(fit["cell"]["place"]["middle"], 4),
            cell={
                k: {t: rounded(q, 2) for t, q in v["lines"].items()}
                for k, v in fit["cell"].items()
            },
            luck={k: rounded(v, 4) for k, v in fit["luck"].items()},
            place=ASKED["place"],
            map=dict(
                grid_of_cells(where),
                **{
                    k: pack(kept[f"{m}_trend"][:, :, i], scale=1000)
                    for i, (k, m) in enumerate(said.items())
                },
            ),
        ),
    )
