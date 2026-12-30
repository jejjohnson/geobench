"""The figures of tutorial 23.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-cube/dvc.yaml:draw_reanalysis_maps
"""

import json

import numpy as np
from boards import draw, land
from cube import HERE
from fit_maps import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "levels": "The return level of each cell",
    "regions": "The range of a region",
    "beside": "The same map from the gauges",
    "passed": "Who passes the line?",
    "drift": "Cell against station, decade by decade",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/maps.json").read_text())
    scores = json.loads((HERE / "fits/every.json").read_text())["scores"]
    with np.load(HERE / "fits/maps.npz") as f:
        kept = dict(f)
    many = fit["regions"][-1]
    draw(
        "reanalysis_maps",
        "iberia-reanalysis-maps",
        FIGURES,
        dict(
            map=land(),
            other=land(kept["lat"], kept["lon"]),
            periods=FIT["periods"],
            show=CONFIG["show"],
            curves=pack(kept["curves"].ravel(), "u2", scale=10),  # cell, period, middle and ends
            regions=[dict(side=r["side"], regions=r["regions"], alone=rounded(r["alone"], 4), together=rounded(r["together"], 4)) for r in fit["regions"][:-1]],
            whole={k: rounded(many[k], 2) for k in ("alone", "together")},
            ours=pack(kept["ours"], "u2", scale=10),
            theirs=pack(kept["theirs"], "u2", scale=10),
            passed=dict(cells=rounded(np.array(list(scores[str(FIT["length"])]["passed"].values())) / 100, 4), gauges=rounded(list(fit["gauges"]["passed"].values()), 4)),
            starts=[1950, *FIT["dials"]],
            drift={k: dict(stations=fit[f"{k}_drift"]["stations"], periods=[p and rounded(p, 3) for p in fit[f"{k}_drift"]["periods"]]) for k in ("rain", "heat")},
        ),
    )
