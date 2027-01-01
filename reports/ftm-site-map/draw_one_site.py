"""The figures of tutorial 23.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, draw, fit, ground, thin
from fit_one_site import CONFIG as FIT
from merging import CONFIG as MERGING, METRE, gathered, scenes_of

from geobench.tutorials.settings import read_settings


FIGURES = {
    "days": "Eight pictures of the same ground",
    "radius": "Which finds are one site?",
    "apart": "How far apart two finds lie",
    "mistakes": "Too small a radius, and too large",
    "worth": "What eight pictures add to one",
    "votes": "Seen in how many pictures?",
}
CONFIG = read_settings(__file__)


def finds(place):
    """The finds of every picture in a piece: [box, score, number of the picture]."""
    top, left, bottom, right = place
    boxes, scores, which = gathered(scenes_of(FIT["year"]), MERGING["line"])
    low, high = boxes[:, :2], boxes[:, 2:]
    keep = (high > [top, left]).all(1) & (low < [bottom, right]).all(1)
    at = boxes[keep] - [top, left, top, left]
    return [
        [*thin(b, 4), thin(s, 3), int(w)]
        for b, s, w in zip(at, scores[keep], which[keep], strict=True)
    ]


if __name__ == "__main__":
    f, n = fit("one_site"), CONFIG["side"]
    row, column = CONFIG["spot"]
    place = (row, column, row + n, column + n)
    with np.load(HERE / "years.npz") as years:
        shot = ground(years, FIT["after"], place)
    draw(
        "one_site",
        "methane-one-site",
        FIGURES,
        dict(
            shot=shot,
            finds=finds(place),
            days=f["days"],
            each=f["each"],
            metre=METRE,
            near=MERGING["near"],
            most=FIT["most"],
            years=[FIT["before"], FIT["after"]],
            slider=CONFIG["radius"],
            total=f["finds"],
            distances=thin(f["distances"], 4),
            step=FIT["edges"],
            radii=[dict(near=int(k), **v) for k, v in f["radii"].items()],
            plumes=f["plumes"],
            lists=thin(f["lists"], 4),
            by_days=f["by_days"],
            names=thin(f["names"], 3),
        ),
    )
