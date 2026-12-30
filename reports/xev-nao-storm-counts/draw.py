"""The figures of the page on a rate with covariates, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-nao-storm-counts/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/covariate_poisson.mjs`, the module with every figure that
pyrox's page loads (`docs/xtreme/figures/covariate_poisson.mjs`). The same files go to `docs/apps/browser/data/`, for the
page of the bench `nao-storm-counts` in the browser.
"""

import json

import numpy as np
from lows import CONFIG as KEPT
from lows import HERE, fixes, months, passes

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/nao-storm-counts"
BORROWED = {
    REPORTS / "gp-dust-gaps/dust.js": ("dice",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "xev-atlantic-landfalls/hurricanes.js": ("poisson",),
    REPORTS / "xev-seville-hottest-day/seville.js": ("quantile", "ends", "arrows"),
}
FIGURES = {
    "winters": "The lows of two winters",
    "counts": "Lows in a month, and the NAO of that month",
    "effect": "What one more unit of the NAO does, place by place",
    "month": "The lows of a month, once its NAO is known",
}


def flat(lat, lon):
    """Kilometres east and north on an equal-area map of the ocean."""
    box = CONFIG["box"]
    centre = ((box["south"] + box["north"]) / 2, (box["west"] + box["east"]) / 2)
    return np.rint(equal_area_map(np.asarray(lat), np.asarray(lon), centre)).astype(int)


def land():
    """The coast round the ocean, as rings on the map."""
    rings, box = (
        json.loads((REPORTS / "gp-polar-warming/data/land.json").read_text()),
        CONFIG["box"],
    )
    out = []
    for ring in rings:
        lon, lat = np.array(ring[::2]), np.array(ring[1::2])
        # a margin keeps the coast that leaves the picture in one piece
        near = (
            (lat > box["south"] - 15)
            & (lon > box["west"] - 40)
            & (lon < box["east"] + 40)
        )
        if near.any() and not (lat < -60).any():
            inside = (
                np.clip(lat, box["south"] - 15, 90),
                np.clip(lon, box["west"] - 40, box["east"] + 40),
            )
            out.append(flat(*inside).ravel().tolist())
    return out


def winter(table, rows, year):
    """The tracks of one winter, and which of its lows passed each place."""
    these = table[table.winter == year]
    kept = rows[rows.time.dt.to_period("M").isin(these.index)]
    lines = {k: flat(t.lat, t.lon).ravel().tolist() for k, t in kept.groupby("track")}
    order = {k: i for i, k in enumerate(lines)}
    near = {
        k: [order[t] for t in passes(kept, p).track] for k, p in KEPT["places"].items()
    }
    return dict(
        year=year,
        nao=round(float(these.nao.mean()), 2),
        lows=len(lines),
        tracks=list(lines.values()),
        near=near,
    )


def figure_data():
    fit = json.loads((HERE / "fits/fit.json").read_text())
    draws, table, rows = np.load(HERE / "fits/draws.npz"), months(), fixes()
    box = CONFIG["box"]
    # the corners of the picture: the southern edge is the widest
    west, _ = flat(box["south"] + 5, box["west"] + 5)
    east, _ = flat(box["south"] + 5, box["east"] - 5)
    _, south = flat(box["south"], (box["west"] + box["east"]) / 2)
    _, north = flat(box["north"], (box["west"] + box["east"]) / 2)
    return dict(
        ends=[int(west), int(east), int(south), int(north)],
        land=land(),
        near=KEPT["near"],
        many=FIT["many"],
        most=CONFIG["most"],
        winters=[winter(table, rows, y) for y in CONFIG["winters"]],
        nao=rounded(table.nao, 2),
        month=[f"{p.strftime('%B %Y')}" for p in table.index],
        places={
            k: dict(
                at=flat(*p).tolist(),
                counts=fit["places"][k]["counts"],
                draws=rounded(draws[k][:, :: draws[k].shape[1] // CONFIG["kept"]], 3),
            )
            for k, p in KEPT["places"].items()
        },
        map=[
            [
                *flat(c["lat"], c["lon"]).tolist(),
                c["lat"],
                c["lon"],
                c["lows"],
                *rounded(c["effect"], 2),
            ]
            for c in fit["map"]
        ],
    )


if __name__ == "__main__":
    if KEPT["inside"] != 0.9:
        raise ValueError(
            "the figures, and the page around them, are written for a 90 % range"
        )
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_covariate_poisson.md",
        [HERE / "lows.js"],
        BORROWED,
    )
    module = with_data(module, figure_data())
    for folder in (HERE / "html", BROWSER):
        sizes = write_figures(
            folder,
            "covariate_poisson",
            module,
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
        print(sizes)
