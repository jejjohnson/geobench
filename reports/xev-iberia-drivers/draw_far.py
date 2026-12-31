"""The figures of tutorial 7.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_far
"""

import json

import numpy as np
from figures import draw, grid_of_cells
from laws import HERE
from maps import cell_of
from rain import CONFIG as RAIN, daily, season_of

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_far.py")
FIGURES = {
    "record": "75 autumns in Seville, and the Pacific",
    "search": "Four seasons and thirteen lags",
    "lags": "Seville's autumn and the Pacific, month by month",
    "map": "What the Pacific did in each cell, and when",
    "atlantic": "The slow Atlantic and the globe",
    "wiggles": "Series that mean nothing",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/far.json").read_text())
    kept = np.load(HERE / "fits/far.npz")
    first, last = fit["years"]
    rain, when = daily()
    year, inside = season_of(when, ASKED["seasons"]["autumn"])
    one = rain[:, cell_of(ASKED["place"])]
    # every autumn has 91 days, so every row has the same length
    sums = np.array(
        [
            np.convolve(one[inside & (year == y)], np.ones(RAIN["run"]), "valid")
            for y in range(first, last + 1)
        ]
    )
    slow = fit["atlantic"]
    draw(
        "far",
        "xev_far_drivers.md",
        "iberia-far-drivers",
        FIGURES,
        dict(
            years=fit["years"],
            place=ASKED["place"],
            lag=ASKED["lag"],
            halves=ASKED["halves"],
            unit=round(fit["unit"], 3),
            rain=rounded(fit["rain"], 1),
            heat=rounded(fit["heat"], 2),
            sums=pack(sums, scale=10),
            index=rounded(fit["autumn"]["index"], 2),
            effect=rounded(fit["autumn"]["effect"], 4),
            gain=rounded(fit["autumn"]["gain"], 2),
            search=dict(
                all_line=fit["search"]["all_line"],
                seasons={
                    k: dict(
                        found=rounded(s["found"], 5),
                        line=rounded(s["line"], 5),
                        lag_line=s["lag_line"],
                        best=s["best"],
                    )
                    for k, s in fit["search"]["seasons"].items()
                },
            ),
            atlantic=dict(
                water=rounded(slow["water"], 3),
                globe=rounded(slow["globe"], 3),
                clear=ASKED["made"]["clear"],
                fits={
                    k: dict(
                        effects=rounded(f["effects"], 2) if f["effects"] else [],
                        hidden=round(f["hidden"], 2),
                        middle=rounded(f["middle"], 3),
                    )
                    for k, f in slow["fits"].items()
                },
                series=pack(slow["series"], scale=1000),
                slopes=rounded(slow["slopes"], 3),
                gains={k: rounded(g, 2) for k, g in slow["gains"].items()},
                convincing=slow["convincing"],
            ),
            map=dict(
                grid_of_cells(),
                **{k: pack(100 * kept[k], scale=10) for k in kept.files},
            ),
        ),
    )
