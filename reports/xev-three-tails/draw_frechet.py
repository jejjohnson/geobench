"""The figures of tutorial 4.3, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-three-tails/dvc.yaml:draw_frechet
"""

import json

from figures import draw
from laws import CONFIG, HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "broken": "When a record falls, by how much?",
    "running": "Averages of longer and longer records",
    "share": "Which storms make the average damage?",
    "hill": "The shape from the largest days",
    "opinions": "Three opinions about the shape",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/frechet.json").read_text())
    asked = read_settings(HERE / "fit_frechet.py")
    draw(
        "frechet",
        "xev_frechet.md",
        "valencia-power-tail",
        FIGURES,
        dict(
            maxima=rounded(fit["maxima"], 1),
            period=CONFIG["period"],
            power=asked["running"]["shapes"][0],
            opinions={
                k: {n: rounded(v, 4) for n, v in o.items()}
                for k, o in fit["opinions"].items()
            },
            shapes={k: rounded(v, 5) for k, v in fit["shapes"].items()},
            running=dict(
                at=fit["running"]["at"],
                shapes={
                    k: {n: [rounded(row, 3) for row in v] for n, v in r.items()}
                    for k, r in fit["running"]["shapes"].items()
                },
            ),
            hill=dict(
                days=fit["hill"]["days"],
                **{
                    k: dict(k=fit["hill"][k]["k"], shape=rounded(fit["hill"][k]["shape"], 3))
                    for k in ("power", "shifted", "rain")
                },
            ),
        ),
    )
