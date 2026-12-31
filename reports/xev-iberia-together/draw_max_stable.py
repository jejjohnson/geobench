"""The figures of tutorial 14.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_max_stable
"""

import json

import numpy as np
from boards import draw, network
from fit_max_stable import CONFIG as FIT
from together import HERE, YEARS, days, stations

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "record": "One storm, two records",
    "storms": "The highest storm wins",
    "theta": "What two stations are worth",
    "rarer": "Rarer and rarer years",
    "region": "All of Spain in one year",
}


def station(name):
    """Every wet day of a station, and the wettest of each whole year."""
    when, x = days("rain")
    x = x[:, stations().name.tolist().index(name)]
    wet = np.flatnonzero(x >= CONFIG["wet"])
    year = when.year.to_numpy()
    top, day = [], []
    for y in YEARS:
        now = np.flatnonzero(year == y)
        whole = np.isfinite(x[now]).mean() >= FIT["whole"]["rain"]
        best = now[np.nanargmax(x[now])] if whole else -1
        top.append(float(x[best]) if whole else -1)
        day.append(int(best))
    return dict(
        name=name,
        day=pack(wet, "u2"),
        rain=pack(x[wet], scale=10),
        top=top,
        when=day,
        best=int(YEARS[np.argmax(top)]),
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/max_stable.json").read_text())
    for kind in ("heat", "rain"):
        del fit[kind]["tops"]
        for m in ("brown_resnick", "schlather"):
            fit[kind][m]["theta"] = rounded(fit[kind][m]["theta"], 3)
            fit[kind][m]["theta_range"] = np.round(
                fit[kind][m]["theta_range"], 3
            ).tolist()
    fit["storms"]["heights"] = np.round(fit["storms"]["heights"], 3).tolist()
    data = network() | fit | dict(record=[station(n) for n in CONFIG["pair"]])
    draw("max_stable", "iberia-max-stable", FIGURES, data)
