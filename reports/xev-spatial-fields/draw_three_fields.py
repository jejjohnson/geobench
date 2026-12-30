"""The figures of tutorial 13.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_three_fields
"""

import json

import numpy as np
from fields import HERE
from rain import CONFIG as RAIN
from sheets import network
from show import show

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NUMBERS = ("location", "relative", "shape")
FIGURES = {
    "maps": "Three maps",
    "opinions": "A station and its neighbours",
    "exam": "Who finds the coast",
    "pins": "More years, or more stations?",
}


def plain(v):
    """Location in mm, σ/μ and ξ from log μ, log(σ/μ) and ξ, on the second axis."""
    out = np.array(v, float)
    out[:, :2] = np.exp(out[:, :2])
    return out


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/three.json").read_text())
    maps = plain(np.load(HERE / "fits/three.npz")["maps"])
    alone = plain(fit["stations"]["record"]["middle"])
    show(
        "three_fields",
        "xev_three_fields.md",
        "iberia-three-fields",
        FIGURES,
        network()
        | dict(
            ask=CONFIG["ask"],
            start=CONFIG["start"],
            rare=RAIN["rare"],
            maps={
                k: [rounded(r, 3 if i else 1) for r in maps[:, i]]
                for i, k in enumerate(NUMBERS)
            },
            alone={k: rounded(alone[:, i], 3) for i, k in enumerate(NUMBERS)},
            ovals={
                k: [rounded(r, 3) for r in v["oval"]] for k, v in fit["stations"].items()
            },
            tests={k: v["tests"] for k, v in fit["fits"].items()},
            pins=fit["pins"]
            | {k: [rounded(r, 3) for r in fit["pins"][k]] for k in ("stations", "both")},
        ),
    )
