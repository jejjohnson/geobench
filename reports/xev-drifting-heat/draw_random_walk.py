"""The figures of tutorial 10.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-drifting-heat/dvc.yaml:draw_random_walk
"""

import json

import numpy as np
from laws import CONFIG as LAWS, seville
from sheets import draw
from walk import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "walks": "What a step size claims",
    "steps": "One step size at a time",
    "known": "What the record knows about the step size",
    "future": "After the last year",
    "jump": "A station that was moved",
}
OLD = HERE.parent / "xev-moving-heat/fits"


def thin(row):
    """The two lines of a curve, short enough for a page."""
    return {k: rounded(row[k], 2) for k in ("location", "level")}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/random_walk.json").read_text())
    line = json.loads((OLD / "linear_trend.json").read_text())
    curve = json.loads((OLD / "gp_trend.json").read_text())
    top, years = seville(), [int(v) for v in fit["years"]]
    if not years == [int(v) for v in curve["years"]]:
        raise ValueError("the curves of chapter 8 are for other years")
    straight = line["moves"]
    begin = [int(v) for v in straight["years"]].index(years[0])
    straight = {
        "location": straight["location"][begin:][: len(years)],
        "level": straight["periods"][str(LAWS["period"])][begin:][: len(years)],
    }
    draw(
        "random_walk",
        "xev_random_walk.md",
        "seville-random-walk",
        FIGURES,
        dict(
            first=int(top.index[0].year),
            maxima=rounded(top.to_numpy(), 1),
            period=LAWS["period"],
            prior=rounded(fit["prior"], 2),
            dial=[
                dict(step=r["step"], location=rounded(r["location"], 2))
                for r in fit["dial"]
            ],
            known=dict(
                steps=rounded(fit["steps"]["steps"], 3),
                least=round(fit["steps"]["steps"][1] / np.sqrt(2), 3),
                before=rounded(fit["steps"]["before"], 4),
                after=rounded(fit["steps"]["after"], 4),
            ),
            years=years,
            curves=dict(
                walk=thin(fit["walk"]),
                leaning=thin(fit["leaning"]),
                gp=thin(curve["curves"]["gp"]),
                line=thin(straight),
            ),
            later=line["later"],
            jump={k: rounded(fit["jump"][k], 2) for k in ("y", "true", "walk", "line")},
        ),
    )
