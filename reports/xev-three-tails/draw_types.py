"""The figures of tutorial 4.1, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-three-tails/dvc.yaml:draw_types
"""

import json

from figures import days_since_first, draw, packed_days
from laws import CONFIG, HERE, seville

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "record": "Winners of winners in Seville",
    "parents": "The largest of n values, from four laws",
    "dials": "Location, scale and shape on one axis",
    "stable": "The yearly law, asked about longer blocks",
    "types": "The best law of each type",
    "signs": "How long until a record knows its type?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/types.json").read_text())
    asked, days = read_settings(HERE / "fit_types.py"), seville().index
    draw(
        "three_types",
        "xev_three_types.md",
        "seville-three-types",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            at=days_since_first(days),
            highs=packed_days(),
            period=CONFIG["period"],
            pareto=asked["pareto"],
            middle=rounded(fit["middle"]["law"], 3),
            paper=rounded(fit["paper"], 3),
            blocks={
                k: dict(
                    maxima=rounded(b["maxima"], 1),
                    curve=rounded(b["curve"], 2),
                    **{
                        who: {n: rounded(v, 3) for n, v in b[who].items()}
                        for who in ("said", "own")
                    },
                )
                for k, b in fit["blocks"].items()
            },
            types={k: dict(best=rounded(t["best"], 5)) for k, t in fit["types"].items()},
            shapes=asked["signs"]["shapes"],
            signs=fit["signs"],
        ),
    )
