"""The figures of tutorial 16.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-central-italy/dvc.yaml:draw_kernels
"""

import json

import numpy as np
from figures import draw, packed
from quakes import HERE, SEEN, quakes

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "decay": "How the quakes get fewer after a large one",
    "spread": "When do the children come?",
    "kernels": "Four memories, and one without a formula",
    "growing": "The lead over the exponential, day by day",
    "week": "What each model expects for the next seven days",
}


def digits(values, many=4):
    """Rounded to a number of digits that count."""
    return [float(f"{v:.{many}g}") for v in values]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/kernels.json").read_text())
    models, free = fit["models"], fit["free"]["whole"]
    rival = np.array(models["exponential"]["growing"])
    draw(
        "kernels",
        "xev_kernels.md",
        "central-italy-kernels",
        FIGURES,
        dict(
            times=packed(quakes()),
            seen=SEEN,
            first=CONFIG["first"],
            toy=CONFIG["toy"],
            shocks=[
                dict(
                    name=name,
                    quakes=s["quakes"],
                    edges=digits(s["edges"]),
                    counts=s["counts"],
                    exponential=digits(s["exponential"]["numbers"]),
                    omori=digits(s["omori"]["numbers"]),
                )
                for name, s in fit["shocks"].items()
            ],
            whole={
                k: digits(models[k]["whole"]) for k in ("exponential", "two", "power")
            },
            free=dict(
                edges=digits(free["edges"]),
                children=digits(free["children"]),
                came=rounded(free["came"], 1),
            ),
            growing={
                k: rounded(np.array(models[k]["growing"]) - rival, 1)
                for k in ("two", "power")
            },
            week={
                k: {
                    q: rounded(models[k]["next"]["7"][q], 1)
                    for q in ("came", "middle", "low", "high")
                }
                for k in ("constant", "exponential", "power")
            },
        ),
    )
