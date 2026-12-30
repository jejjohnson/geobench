"""The figures of tutorial 11.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-forced-heat/dvc.yaml:draw_energy_balance
"""

import json

import numpy as np
from figures import grid_of_cells
from sheets import draw, highs
from weigh import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


ASKED = read_settings(HERE / "fit_energy_balance.py")
FIGURES = {
    "stove": "A box of water on the stove, and the globe",
    "record": "Zaragoza's hottest days, and a location that a box drives",
    "alone": "One delay at a time",
    "delay": "What is known about the delay",
    "futures": "Three futures",
    "map": "Box against line, in all of Iberia",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/energy_balance.json").read_text())
    cells = np.load(HERE / "fits/energy_balance.npz")
    spot = fit["place"]
    ends = {k: rounded(v["futures"]["stays"]["location"], 2) for k, v in spot.items() if k in ("even", "globe")}
    ends |= {k: rounded(spot[k]["location"], 2) for k in ("line", "still")}
    draw(
        "energy_balance",
        "xev_energy_balance.md",
        "iberia-heat-box",
        FIGURES,
        dict(
            years=fit["years"],
            period=ASKED["period"],
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            highs=highs(ASKED["place"]),
            delays=rounded(fit["delays"], 3),
            forcing=rounded(fit["forcing"]["stays"][: fit["years"][1] - fit["first"] + 1], 3),
            quiet=rounded(fit["quiet"], 3),
            globe=dict(
                first=fit["globe"]["first"],
                seen=rounded(fit["globe"]["seen"], 2),
                gain=rounded(fit["globe"]["gain"], 3),
            ),
            beliefs=dict(
                place=rounded(spot["even"]["belief"], 4),
                globe=rounded(fit["globe"]["belief"], 4),
                both=rounded(spot["globe"]["belief"], 4),
            ),
            ranges=dict(
                place=rounded(spot["even"]["delay"], 1),
                globe=rounded(fit["globe"]["delay"], 1),
                both=rounded(spot["globe"]["delay"], 1),
            ),
            location=ends,
            each=[
                dict(
                    {k: round(e[k], 3) for k in ("delay", "evidence", "level", "warming")},
                    shape={k: rounded(v, 3) for k, v in e["shape"].items()},
                )
                for e in spot["each"]
            ],
            futures={
                k: {q: rounded(v[q], 2) for q in ("location", "level", "more")}
                for k, v in spot["globe"]["futures"].items()
            },
            map=dict(
                grid_of_cells(),
                lead=pack(cells["box"] - cells["line"], scale=100),
                warming=pack(cells["warming"][:, 0], scale=100),
            ),
        ),
    )
