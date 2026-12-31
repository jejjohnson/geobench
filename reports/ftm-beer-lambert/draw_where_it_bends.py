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
    saved = np.load(HERE / "fits/bend.npz")
    base, truth = saved["base"], saved["truth"]  # kg m-2 for 1 kg h-1, in cells and in pixels
    half = base[: (len(base) + 1) // 2]  # the other side of the wind is the same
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
            extra=[float(f"{x:.6g}") for x in fit["ratio_axis"][every]],  # kg m-2 along the light
            ratio=rounded(fit["ratio"][every], 9),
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
            times=base.shape[1] // truth.shape[1],
            top=float(base.max()),
            cells=pack(half / base.max(), "u2", scale=65535),
        ),
    )
