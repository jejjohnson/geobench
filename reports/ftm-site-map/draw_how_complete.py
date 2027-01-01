"""The figures of tutorial 23.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, around, draw, fit, ground, thin
from fit_how_complete import CONFIG as FIT
from fit_one_site import CONFIG as SITE
from lists import looked, three, together
from merging import row_of

from geobench.tutorials.settings import read_settings


FIGURES = {
    "rates": "What a find is worth when sites are rare",
    "lists": "Three lists of one piece of ground",
    "captured": "How many pads are there?",
    "hidden": "Why two lists count too few",
    "drawn": "Pads that experts drew, and nobody listed",
    "calibration": "Does 0.8 mean eight in ten?",
}
CONFIG = read_settings(__file__)


def examples(boxes, has):
    """For each pattern of lists the first place we called a pad and the first that is
    none, in the middle picture of the year."""
    eye, we = looked()
    row = row_of(eye, boxes)
    out = {}
    with np.load(HERE / "years.npz") as years:
        for pattern in np.unique(has, axis=0):
            one = {}
            for kind in ("pad", "none"):
                k = np.flatnonzero((has[row] == pattern).all(1) & (we == kind))
                if len(k) == 0:
                    continue
                place = around(eye[k[0]], CONFIG["half"])
                one[kind] = dict(
                    shot=ground(years, SITE["after"], place),
                    box=(eye[k[0]] - np.tile(place[:2], 2)).round(1).tolist(),
                )
            out["".join(map(str, pattern.astype(int)))] = one
    return out


if __name__ == "__main__":
    f = fit("how_complete")
    places, rows = together(three())
    draw(
        "how_complete",
        "methane-how-complete",
        FIGURES,
        dict(
            plan={k: CONFIG[k] for k in ("prior", "found", "wrong", "tiles")},
            begin=CONFIG["hidden"],
            rates=thin(f["rates"], 4),
            tile=FIT["tile"],
            patterns=thin(f["real"]["patterns"], 4),
            estimates=thin(f["real"]["estimates"], 5),
            unclear=thin(f["real"]["unclear"], 4),
            squares=thin(f["squares"], 4),
            drawn=thin(f["drawn"], 4),
            score=thin(f["score"], 4),
            by_eye=thin(f["by_eye"], 4),
            examples=examples(places, rows >= 0),
        ),
    )
