"""The figures of tutorial 10.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-drifting-heat/dvc.yaml:draw_markov_gp
"""

import json

from laws import CONFIG as LAWS, seville
from sheets import draw
from trends import later_years
from walk import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "months": "Every month of the record",
    "memory": "How much two months share",
    "swap": "A Gaussian in place of a month",
    "parts": "The slow state and the fast one",
    "sharper": "One value a year, or twelve",
    "july": "A hot June, and then",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/markov_gp.json").read_text())
    walk = json.loads((HERE / "fits/random_walk.json").read_text())
    top = seville()
    if walk["years"] != fit["years"]:
        raise ValueError("the walk of 10.1 is for other years")
    lines = ("location", "level")
    draw(
        "markov_gp",
        "xev_markov_gp.md",
        "seville-markov-gp",
        FIGURES,
        dict(
            first=int(top.index[0].year),
            maxima=rounded(top.to_numpy(), 1),
            period=LAWS["period"],
            later=[rounded(v, 1) for v in later_years(fit["last"])],
            months=rounded(fit["y"], 1),
            model={k: round(v, 4) for k, v in fit["models"]["both"].items()},
            best={k: rounded(v, 3) for k, v in fit["best"].items()},
            readings={k: rounded(v, 2) for k, v in fit["readings"].items()},
            parts={
                k: [rounded(v, 2) for v in both] for k, both in fit["parts"].items()
            },
            years=[int(v) for v in fit["years"]],
            climate=dict(
                months={k: rounded(fit[k], 2) for k in lines},
                years={k: rounded(walk["walk"][k], 2) for k in lines},
            ),
            july={
                k: rounded(v, 3) if isinstance(v, list) else v
                for k, v in fit["july"].items()
                if k != "blind"
            }
            | dict(blind=[0, round(fit["july"]["blind"][1], 3)]),
        ),
    )
