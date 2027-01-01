"""The figures of tutorial 23.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import HERE, around, draw, fit, ground, thin
from fit_since import CONFIG as FIT, eye
from history import YEARS
from merging import METRE, middles, row_of
from read_dates import CONFIG as DATES, piece

from geobench.tutorials.settings import read_settings


FIGURES = {
    "film": "Four places in nine years",
    "changes": "How many came, and how many went",
    "judged": "Which way is right about the year?",
    "chance": "Two states, and the chance of each",
    "place": "Where the new pads are",
}
CONFIG = read_settings(__file__)


def films(saved):
    """Some places that we looked at, in every year: picture, score, chance, light."""
    table, out = eye(), []
    with np.load(HERE / "years.npz") as years:
        for k in CONFIG["shown"]:
            box = np.array(table[k]["box"])
            row = row_of([box], saved["boxes"])[0]
            place = around(box, CONFIG["half"])
            out.append(
                dict(
                    shots=[ground(years, y, place) for y in YEARS],
                    box=(box - np.tile(place[:2], 2)).round(1).tolist(),
                    since=table[k].get("since"),
                    gone=table[k].get("gone"),
                    score=thin(saved["seen"][row], 3),
                    chance=thin(saved["pad"][row], 3),
                    light=thin(saved["light"][row], 3),
                    listed=saved["lists"][row].tolist(),
                )
            )
    return out


def first(saved):
    """Each place that ends as a pad: its row and column (km from the corner), and the
    first year that the model gives it a pad, counted from the first."""
    top, left, *_ = piece(DATES["field"])
    pad = saved["pad"] > FIT["sure"]
    at = (middles(saved["boxes"]) - [top, left]) * METRE / 1000
    return [
        [*thin(a, 3), int(y)]
        for a, y, ok in zip(at, pad.argmax(1), pad[:, -1], strict=True)
        if ok
    ]


if __name__ == "__main__":
    f = fit("since")
    with np.load(HERE / "fits/since.npz") as file:
        saved = dict(file)
    top, left, bottom, right = piece(DATES["field"])
    draw(
        "since_last_year",
        "methane-since-last-year",
        FIGURES,
        dict(
            years=[int(y) for y in YEARS],
            films=films(saved),
            law=thin(f["law"], 4),
            places=f["places"],
            pads=thin(f["pads"], 5),
            in_list=f["in_list"],
            new=f["new"],
            gone=f["gone"],
            judged=thin(f["judged"], 3),
            eye=f["eye"],
            news=f["news"],
            groups=f["groups"],
            false_news=f["false_news"],
            size=[(bottom - top) * METRE / 1000, (right - left) * METRE / 1000],
            sites=first(saved),
        ),
    )
