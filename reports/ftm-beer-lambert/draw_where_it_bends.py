"""The figures of tutorial 8.2, from the saved numbers. Nothing is computed here.

pixi run dvc repro reports/ftm-beer-lambert/dvc.yaml:draw_where_it_bends
"""

import json

import numpy as np
from figures import draw
from gas import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "lines": "The exact law and two straight lines",
    "errors": "How much of a plume each line misses",
    "picture": "A plume from above, read by a line",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/bend.json").read_text())
    slab = json.loads((HERE / "fits/slab.json").read_text())
    truth = np.load(HERE / "fits/bend.npz")["truth"]  # kg m-2 for 1 kg h-1
    every = slice(None, None, 4)
    draw(
        "where_it_bends",
        "methane-where-it-bends",
        FIGURES,
        dict(
            present=round(fit["present"], 8),
            ppm_m=fit["ppm_m"],
            air_mass=round(fit["air_mass"], 5),
            k=round(fit["k"], 5),
            k_empty=round(fit["k_empty"], 5),
            colour_k=round(fit["colour"]["k"], 4),
            tolerance=read_settings(HERE / "fit_bend.py")["tolerance"],
            slant=rounded(slab["slant"][every], 9),
            curve=rounded(slab["curve"][every], 7),
            axis=rounded(fit["axis"], 1),
            curves={
                name: {way: rounded(curve[way], 5) for way in ("taylor", "log", "maclaurin")}
                for name, curve in fit["curves"].items()
            },
            every=[
                {
                    "rate": round(e["rate"], 1),
                    "top": round(e["top"], 1),
                    "darkest": round(e["darkest"], 5),
                    "mass": {"taylor": round(e["mass"]["taylor"], 5)},
                    "at_top": {"taylor": round(e["at_top"]["taylor"], 5)},
                }
                for e in fit["every"]
            ],
            size=[truth.shape[1], truth.shape[0]],
            top=float(truth.max()),
            truth=pack(truth / truth.max(), "u2", scale=65535),
        ),
    )
