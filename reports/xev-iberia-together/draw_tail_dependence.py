"""The figures of tutorial 14.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_tail_dependence
"""

import json

import numpy as np
from boards import draw, network
from together import HERE, distances, ranks, season, stations

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "cloud": "Two stations, day by day",
    "curves": "Do they let go of each other?",
    "from": "The map as one station sees it",
    "trap": "A summer in common",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/tail_dependence.json").read_text())
    where = stations()
    away = distances(where)
    names = where.name.tolist()
    columns = sorted({n for pair in CONFIG["pairs"] for n in pair}, key=names.index)
    at = [names.index(n) for n in columns]
    level = fit["levels"].index(CONFIG["mapped"])
    data = network() | dict(
        start=CONFIG["start"],
        levels=fit["levels"],
        trap=fit["trap"],
        columns=columns,
        shown=[
            dict(
                a=a,
                b=b,
                i=columns.index(a),
                j=columns.index(b),
                away=round(away[names.index(a), names.index(b)], 1),
            )
            for a, b in CONFIG["pairs"]
        ],
        ranks={
            kind: pack(ranks(season(kind)[1])[:, at].ravel(), scale=10000, missing=-1)
            for kind in ("heat", "rain")
        },
    )
    for kind in ("heat", "rain"):
        chi = np.array(fit[kind]["pairs"]["chi"]["value"])[:, level]
        q = CONFIG["mapped"]
        # χ(q) back to the chance that the other one passes the level too
        joint = 1 - 2 * q + q ** (2 - chi)
        data[kind] = fit[kind]["classes"] | dict(
            map=np.round(np.clip(joint / (1 - q), 0, 1), 3).tolist()
        )
    draw("tail_dependence", "iberia-tail-dependence", FIGURES, data)
