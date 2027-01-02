"""The figures of tutorial 6.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit
from fit_boxes import CONFIG as BOXES
from fit_closures import CONFIG as CLOSURES

from geobench.tutorials.digits import thin


FIGURES = {
    "recipes": "Three recipes for the mixing",
    "releases": "63 releases over a meadow",
    "ratio": "The recipe over the samplers",
    "valley": "Two numbers that we could learn",
    "inside": "What a box doesn't see",
    "uphill": "Heat that flows uphill",
}


if __name__ == "__main__":
    f, b = fit("closures"), fit("boxes")
    order = np.argsort(f["inverse"])  # from the sunniest to the coldest
    row = lambda v: [v[i] for i in order]
    need = np.array(b["need"])  # [moment, box, gas]
    side = np.moveaxis(need, 1, 0).reshape(len(b["boxes"]), -1)
    below = np.array(f["heights"]) <= 200
    draw(
        "closures",
        "methane-closures",
        FIGURES,
        dict(
            rule=CLOSURES,
            arcs=f["arcs"],
            shown=[
                dict(kind=s["kind"], run=f["runs"][s["release"]], letter=f["letters"][s["release"]])
                | {n: thin(np.array(s["k"][n])[below]) for n in ("constant", "similar")}
                | dict(smag=thin(np.array(s["k"]["box_20"])[below]), inverse=thin(f["inverse"][s["release"]]), star=thin(f["star"][s["release"]]))
                for s in f["shown"]
            ],
            heights=thin(np.array(f["heights"])[below]),
            runs=row(f["runs"]), letters=row(f["letters"]), day=row(f["day"]), inverse=thin(row(f["inverse"])),
            measured=thin(row(f["measured"])),
            says={n: thin(row(f["says"][n])) for n in ("constant", "similar", "both", "briggs", "box_5", "box_20", "box_100")},
            scores={n: {k: thin(v[k]) for k in ("day", "night")} | dict(twofold=thin(v["all"]["twofold"])) for n, v in f["scores"].items()},
            valley=dict(factors=thin(f["factors"]), losses=thin(f["losses"]), miss=thin(f["valley"])),
            inside=dict(boxes=b["boxes"], need=thin(b["need_all"]), says=thin(b["says_all"]), low=thin(np.quantile(side, 0.1, axis=1)), high=thin(np.quantile(side, 0.9, axis=1)), alike=thin(np.median(np.array(b["alike"]), (0, 2)))),
            # the lowest wall is left out: there the gas step's own smoothing carries a share that isn't in `heat`
            uphill={k: thin(v[1:] if k in ("top", "heat") else v, 8) for k, v in b["uphill"].items()} | dict(below=BOXES["below"]),
        ),
    )
