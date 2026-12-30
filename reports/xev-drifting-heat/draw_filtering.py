"""The figures of tutorial 10.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-drifting-heat/dvc.yaml:draw_filtering
"""

import json

from laws import CONFIG as LAWS
from sheets import draw
from walk import HERE

from geobench.tutorials.figures import rounded


FIGURES = {
    "arrive": "The years arrive",
    "step": "One round of the filter",
    "turned": "What one year can do",
    "hindsight": "Then and now",
    "forecast": "Before each year came",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/filtering.json").read_text())
    first = json.loads((HERE / "fits/random_walk.json").read_text())
    short = lambda d, digits=2: {k: rounded(v, digits) for k, v in d.items()}
    draw(
        "filtering",
        "xev_filtering.md",
        "seville-filtering",
        FIGURES,
        dict(
            first=int(fit["years"][0]),
            maxima=rounded(fit["y"], 1),
            period=LAWS["period"],
            line=fit["line"],
            law=dict(
                scale=round(first["scale"][0], 2), shape=round(first["shape"][0], 2)
            ),
            then=short(fit["then"]),
            now=short(fit["now"]),
            belief=short(fit["belief"], 3),
            turned=dict(
                y=fit["turned"]["y"],
                years=[
                    dict(year=r["year"], true=r["true"])
                    | short({k: r[k] for k in ("level", "without")})
                    for r in fit["turned"]["years"]
                ],
            ),
            ahead=dict(
                years=[int(v) for v in fit["ahead"]["years"]],
                ranges=rounded(fit["ahead"]["ranges"], 2),
                tenth=rounded(fit["ahead"]["tenth"], 2),
                above=rounded(fit["ahead"]["above"], 4),
                line=rounded(fit["ahead"]["line"], 4),
            ),
        ),
    )
