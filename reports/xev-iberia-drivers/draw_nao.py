"""The figures of tutorial 7.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_nao
"""

import json

import numpy as np
from figures import draw, grid_of_cells
from laws import HERE
from maps import cell_of
from rain import CONFIG as RAIN, daily, season_of

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_nao.py")
FIGURES = {
    "record": "76 winters, and the winds over the Atlantic",
    "against": "The wettest five days against the NAO",
    "columns": "The columns of the design matrix",
    "levels": "A winter you know something about, and any winter",
    "forecast": "What a forecast of the NAO is worth",
    "map": "What the NAO does in each cell",
}


def every_run(place, years):
    """The rain of every run of days inside each winter: (winter, run), zeros where a winter has fewer runs."""
    rain, when = daily()
    year, inside = season_of(when, ASKED["winter"])
    one, run = rain[:, cell_of(place)], RAIN["run"]
    rows = [
        np.convolve(one[inside & (year == y)], np.ones(run), "valid") for y in years
    ]
    return np.array([np.pad(r, (0, max(map(len, rows)) - len(r))) for r in rows])


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/nao.json").read_text())
    kept = np.load(HERE / "fits/nao.npz")
    first, last = fit["years"]
    draw(
        "nao",
        "xev_nao_rain.md",
        "iberia-nao-rain",
        FIGURES,
        dict(
            years=fit["years"],
            place=ASKED["place"],
            period=ASKED["period"],
            unit=round(fit["unit"], 3),
            maxima=rounded(fit["maxima"], 1),
            sums=pack(every_run(ASKED["place"], range(first, last + 1)), scale=10),
            drivers={k: rounded(v, 3) for k, v in fit["drivers"].items()},
            fits={
                k: dict(
                    hidden=round(f["hidden"], 2),
                    effects=rounded(f["effects"], 4),
                    middle=rounded(np.median(f["kept"], 0), 4),
                    **(dict(kept=rounded(f["kept"], 4)) if k == "nao" else {}),
                )
                for k, f in fit["fits"].items()
            },
            periods=rounded(fit["periods"], 3),
            any=rounded(fit["any"], 1),
            still=rounded(fit["still"], 1),
            forecast=dict(
                skills=fit["forecast"]["skills"],
                gain=rounded(fit["forecast"]["gain"], 2),
            ),
            map=dict(
                grid_of_cells(),
                five=pack(100 * kept["five"], scale=10),
                day=pack(100 * kept["day"], scale=10),
                mean=pack(kept["mean"], scale=10),
            ),
        ),
    )
