"""Every figure of tutorial 7.2, as `html/<name>.html`, one figure a file, and `html/matheron.mjs`, the module
with every figure that pyrox's page loads (`docs/gp/figures/matheron.mjs`). The small tools that draw a plot or a
key, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few
more come from `../gp-many-functions/many.js`.
"""

import json

import numpy as np
import pandas as pd
from model import HERE, floor, steps

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose", "css"),
}
FIGURES = {
    "data": "The Samoan Passage, and what six ships see of it",
    "best": "The best guess and possible sea floors on one line",
    "rule": "Matheron's rule, step by step",
    "pairs": "Slide the draws, don't select them",
    "torus": "A draw on the torus",
    "maps": "The rule on the whole map",
    "histogram": "The sills of 1,000 possible sea floors",
    "where": "Where the sill is",
    "trust": "The sill in 57 other pieces of the ocean",
}


def figure_data():
    ocean, fit = floor(), json.loads((HERE / "fits/passage.json").read_text())
    boxes = pd.read_csv(HERE / "fits/boxes.csv")
    with np.load(HERE / "fits/passage.npz") as file:
        sills, alone, places = file["sills"], file["alone"], file["places"]
    names = [
        "west",
        "south",
        "truth",
        "3/2_best",
        "3/2_low",
        "3/2_middle",
        "3/2_high",
        "alone_low",
        "alone_middle",
        "alone_high",
    ]
    spots = np.argwhere(places)
    return dict(
        depth=pack(ocean["depth"][0]), step=[round(d, 4) for d in steps(ocean["south"][0])[::-1]],
        best=fit["settings"]["3/2"], sills=np.rint(np.sort(sills)).astype(int).tolist(), alone=np.rint(np.sort(alone)).astype(int).tolist(),
        guess=round(fit["best"]["depth"]), truth=round(fit["truth"]["depth"]),
        places=[[int(r), int(c), int(places[r, c])] for r, c in spots],
        boxes=boxes[names].round(1).sort_values("truth").to_numpy().tolist(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_matheron.md", [HERE / "matheron.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "matheron", module, FIGURES, INTRO / "start.css")
    )
