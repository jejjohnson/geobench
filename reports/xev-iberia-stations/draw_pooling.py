"""The figures of tutorial 12.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-stations/dvc.yaml:draw_pooling
"""

import json

import numpy as np
from network import CONFIG as NETWORK, HERE, stations
from sheets import draw, exact, network

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NAMES = ("location", "relative", "shape")
FIGURES = {
    "dial": "How much to share",
    "spike": "The top is in the wrong place",
    "moved": "Alone, and in the group",
    "hidden": "Years that nobody saw",
    "passed": "One group is too few",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/pooling.json").read_text())
    tests = json.loads((HERE / "fits/pooling_tests.json").read_text())
    _, _, y = stations()
    middle = np.array(fit["alone"]["numbers"])[..., 0]
    draw(
        "pooling",
        "xev_pooling.md",
        "iberia-pooling",
        FIGURES,
        network()
        | dict(
            start=CONFIG["start"],
            shown=CONFIG["shown"],
            period=NETWORK["period"],
            periods=NETWORK["periods"],
            coastal=fit["coastal"],
            tops=pack(y.ravel(), scale=10, missing=-999),
            alone={k: rounded(middle[:, i], 3) for i, k in enumerate(NAMES)},
            # the spread, its best centre, how well it explains the records, the stations, and the density at the top
            dial={
                k: [
                    [
                        rounded(s, 4),
                        rounded(c, 3),
                        rounded(e, 2),
                        rounded(v, 3),
                        rounded(top, 1),
                    ]
                    for s, c, e, top, v in rows
                ]
                for k, rows in fit["dial"].items()
            },
            curves=dict(
                alone=exact(fit["alone"]["curves"], fit["alone"]["level"]),
                **{
                    k: exact(fit["groups"][k]["curves"], fit["groups"][k]["level"])
                    for k in ("pooled", "two")
                },
            ),
            rare=tests["rare"],
            tests=tests["rows"],
        ),
    )
