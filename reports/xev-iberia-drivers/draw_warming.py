"""The figures of tutorial 7.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_warming
"""

import json

import numpy as np
from figures import draw, grid_of_cells
from laws import HERE
from maps import YEARS, cell_of, heat

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_warming.py")
FIGURES = {
    "record": "76 summers, and a globe that warms",
    "against": "The hottest day against the warming of the globe",
    "climates": "The same day in two climates",
    "follow": "What the location follows",
    "ahead": "Fitted until 2000, asked about 2001 to 2025",
    "map": "What a degree of the globe means in each cell",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/warming.json").read_text())
    kept = np.load(HERE / "fits/warming.npz")
    days, when = heat()
    inside = (when.year >= YEARS[0]) & (when.year <= YEARS[-1])
    place = ASKED["place"]
    draw(
        "warming",
        "xev_warming.md",
        "iberia-warming-heat",
        FIGURES,
        dict(
            years=fit["years"],
            place=place,
            period=ASKED["period"],
            split=ASKED["split"],
            calendar=ASKED["calendar"],
            maxima=rounded(fit["maxima"], 2),
            highs=pack(days[inside, cell_of(place)], scale=10),
            warming={k: rounded(v, 3) for k, v in fit["warming"].items()},
            grid=rounded(fit["grid"], 2),
            curve={k: rounded(v, 2) for k, v in fit["curve"].items()},
            fits={
                k: dict(
                    hidden=round(f["hidden"], 2),
                    level=rounded(f["level"], 2),
                    kept=rounded(f["kept"], 3),
                    ahead=rounded(f["kept_ahead"], 3),
                )
                for k, f in fit["fits"].items()
                if "kept" in f
            },
            map=dict(
                grid_of_cells(),
                effect=pack(kept["effect"], scale=100),
                higher=pack(kept["warming"] - kept["still"], scale=100),
            ),
        ),
    )
