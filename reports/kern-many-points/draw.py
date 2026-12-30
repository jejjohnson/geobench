"""The figures of the page on computing distances well.

    pixi run dvc repro reports/kern-many-points/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/crowd.mjs`.
"""

import json
import sys

import numpy as np
from fit import KS, TEST
from points import EARTH, HERE, neighbours, readings

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "tracks": "Sea level from six satellites",
    "memory": "Memory for the distances",
    "rounding": "How wrong is a distance?",
    "nearest": "How many neighbours?",
}
SHOWN = CONFIG["shown"]  # the map shows each fourth reading


def around(places, X, satellite, time, test):
    """Three places of the hidden satellite and the readings near by: km east and north, satellite, pass."""
    names = np.flatnonzero(satellite == test)
    train = np.flatnonzero(satellite != test)
    passes = np.cumsum(
        np.r_[0, (np.diff(satellite) != 0) | (np.diff(time) * 86400 >= 1.5)]
    )
    out = []
    for n in names[[len(names) // 5, len(names) // 2, 4 * len(names) // 5]]:
        i = train[neighbours(X[train], X[n : n + 1], max(KS))[1][0]]
        east = (
            np.deg2rad(places[i, 0] - places[n, 0])
            * EARTH
            * np.cos(np.deg2rad(places[n, 1]))
        )
        north = np.deg2rad(places[i, 1] - places[n, 1]) * EARTH
        out.append(
            [
                [round(float(e), 1), round(float(m), 1), int(s), int(p)]
                for e, m, s, p in zip(east, north, satellite[i], passes[i], strict=True)
            ]
        )
    return out


if __name__ == "__main__":
    said = json.loads((HERE / "fits/points.json").read_text())
    places, X, y, satellite, time = readings()
    some = slice(None, None, SHOWN)
    data = dict(
        track=dict(
            lon=pack(100 * places[some, 0]),
            lat=pack(100 * places[some, 1]),
            level=pack(np.clip(y[some], -300, 300)),
            satellite=pack(satellite[some]),
        ),
        counts=said["counts"],
        apart=said["apart"],
        rounding={
            f: {w: [float(f"{worst:.2e}") for _, worst in v] for w, v in ways.items()}
            for f, ways in said["rounding"].items()
        },
        ks=KS,
        errors=[round(said["errors"][str(k)], 3) for k in KS],
        guessed=said["guessed"],
        around=around(places, X, satellite, time, said["names"].index(TEST)),
    )
    write(HERE, "crowd", FIGURES, data)
