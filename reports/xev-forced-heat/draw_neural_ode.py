"""The figures of tutorial 11.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-forced-heat/dvc.yaml:draw_neural_ode
"""

import json

from node import CONFIG as NODE
from rivals import CONFIG as RIVALS
from sheets import draw, highs
from weigh import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_neural_ode.py")
FIGURES = {
    "record": "Madrid's hottest days, and a location that a network drives",
    "field": "The network says how fast, the curve follows",
    "kinds": "What the network may look at",
    "trained": "Trained without a prior",
    "future": "The years after the record",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/neural_ode.json").read_text())
    draw(
        "neural_ode",
        "xev_neural_ode.md",
        "madrid-neural-ode",
        FIGURES,
        dict(
            years=fit["years"],
            period=ASKED["period"],
            split=ASKED["trained"]["split"],
            **{k: NODE[k] for k in ("level", "unit", "hidden", "push", "start")},
            maxima=rounded(fit["maxima"], 1),
            highs=highs(RIVALS["place"]),
            fits={
                k: {q: rounded(fit["fits"][k][q], 2) for q in ("location", "level")}
                for k in ("both", "line", "smooth", "still")
            },
            nets=[[rounded(v, 3) for v in net] for net in fit["nets"]],
            trained=[
                dict(
                    steps=r["steps"],
                    location=rounded(r["location"], 2),
                    later=rounded(r["later"], 2),
                )
                for r in fit["trained"]
            ],
            believer=dict(location=rounded(fit["believer"]["location"], 2)),
        ),
    )
