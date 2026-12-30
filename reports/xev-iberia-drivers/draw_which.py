"""The figures of tutorial 7.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-drivers/dvc.yaml:draw_which
"""

import json

from figures import draw
from laws import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_which.py")
FIGURES = {
    "candidates": "Twenty candidates for one record",
    "ladder": "More and more columns",
    "winters": "Winter by winter",
    "each_one": "One index at a time",
    "fishing": "Pick first, score later",
    "neighbours": "Which part do you hide?",
}
SCORES = ("fitted", "waic", "loo", "exact")


def gains(rows):
    keys = ("gain", "error")
    return [dict(name=r["name"], **{k: round(r[k], 2) for k in keys}) for r in rows]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/which.json").read_text())
    none, space = fit["none"]["each"], fit["space"]
    single = [
        dict(
            row, each=rounded([a - b for a, b in zip(s["each"], none, strict=True)], 3)
        )
        for row, s in zip(gains(fit["single"]), fit["single"], strict=True)
    ]
    draw(
        "which",
        "xev_which_covariates.md",
        "seville-which-index",
        FIGURES,
        dict(
            years=fit["years"],
            rain=rounded(fit["rain"], 1),
            names=fit["names"],
            columns=rounded(fit["columns"], 2),
            ladder=[
                dict(many=a["many"], **{k: round(a[k], 2) for k in SCORES})
                for a in fit["ladder"]
            ],
            single=single,
            next_to=gains(fit["next_to"]),
            picks=ASKED["picks"],
            fishing=dict(
                columns=fit["fishing"]["columns"],
                real=rounded(fit["fishing"]["real"], 2),
                made=[
                    dict(ranges=rounded(m["ranges"], 3)) for m in fit["fishing"]["made"]
                ],
            ),
            space=dict(
                columns=space["columns"],
                gains=rounded(space["gains"], 1),
                ranges=rounded(space["ranges"], 1),
                fooled=space["fooled"],
            ),
        ),
    )
