"""The figures of tutorial 4.2, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-three-tails/dvc.yaml:draw_gumbel
"""

import json

from figures import draw
from laws import CONFIG, HERE, NAMES

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "steps": "What ten times rarer costs",
    "warmer": "One degree more, and how often each level is passed",
    "growing": "The level after each year of the record",
    "months": "The shape of each month",
    "normal": "The largest of n normal values",
    "trade": "Two numbers or three?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/gumbel.json").read_text())
    asked = read_settings(HERE / "fit_gumbel.py")
    period, laws = CONFIG["period"], ("gumbel", "gev")
    draw(
        "gumbel",
        "xev_gumbel.md",
        "seville-straight-line",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            period=period,
            **{"from": asked["from"]},
            at=round(fit["gev"]["levels"][str(period)][0], 1),
            paper=rounded(fit["paper"], 3),
            **{k: {n: rounded(fit[k][n], 3) for n in NAMES} for k in laws},
            growing={k: rounded(v, 2) for k, v in fit["growing"].items()},
            months=[
                dict(
                    maxima=rounded(m["maxima"], 1),
                    shape=rounded(m["gev"]["shape"], 2),
                    levels={k: round(m[k]["levels"][str(period)][0], 1) for k in laws},
                    **{k: [round(m[k][n][0], 3) for n in NAMES] for k in laws},
                )
                for m in fit["months"]
            ],
            normals=[
                dict(r, exact=rounded(r["exact"], 3), gev=rounded(r["gev"], 4))
                for r in fit["normals"]
            ],
            trade=[
                dict(
                    shape=r["shape"],
                    rows=[
                        dict(
                            years=q["years"],
                            **{k: {n: round(v, 2) for n, v in q[k].items()} for k in laws},
                        )
                        for q in r["rows"]
                    ],
                )
                for r in fit["trade"]
            ],
        ),
    )
