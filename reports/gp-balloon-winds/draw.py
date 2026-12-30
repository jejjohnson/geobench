"""The figures of the page on winds and heights, from the soundings and the saved settings. Nothing is fitted here.

    pixi run dvc repro reports/gp-balloon-winds/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/winds.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/winds.mjs`). The GPs of the maps are computed in the browser.
"""

import json
from pathlib import Path

import numpy as np
from balloons import cone, lambert, maps

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
MODEL = read_settings(HERE / "model.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("cholesky", "forward"),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "one": "What one arrow says about the wind around it",
    "map": "A storm, seen by some of the balloons",
    "blocks": "What height and wind say about each other",
    "few": "How many balloons it takes",
}


def outlines(box):
    """The lines on the map, cut where they leave the box."""
    kept = {}
    with np.load(HERE / "data/outlines.npz") as file:
        for name in file.files:
            lon, lat = file[name].astype(float).T
            x = lambert(np.clip(lat, 5, 85), lon)[0]
            near = (
                np.isfinite(lon)
                & (np.abs(lon + 95) < 80)
                & (x > box[:, 0]).all(1)
                & (x < box[:, 1]).all(1)
            )
            pieces = np.split(x, np.nonzero(~near)[0])
            kept[name] = [
                rounded(piece[1:] if i else piece, 3)
                for i, piece in enumerate(pieces)
                if len(piece) > 2
            ]
    return kept


def figure_data():
    got = maps()
    fits = json.loads((HERE / "fits/settings.json").read_text())
    scores = json.loads((HERE / "fits/scores.json").read_text())
    edge = np.array([[-0.18, 0.18], [-0.12, 0.12]])
    box = np.stack([got["x"].min(0), got["x"].max(0)], 1) + edge
    storms = []
    for day in CONFIG["storms"]:
        k = list(got["day"]).index(day)
        when = (np.datetime64("2026-01-01") + int(day)).item()
        there = np.isfinite(got["wind"][k]).all(1)
        storms.append(
            dict(
                name=f"{when.day} {when:%B}",
                height=[
                    int(h) if a else None
                    for h, a in zip(got["height"][k], there, strict=True)
                ],
                wind=[
                    rounded(w, 1) if a else None
                    for w, a in zip(got["wind"][k], there, strict=True)
                ],
            )
        )
    L = np.zeros((3, 3))
    L[np.tril_indices(3)] = fits["mix"]["settings"]["mixing"]
    B = L @ L.T
    counts = list(scores["few"]["apart"])
    return dict(
        box=dict(x=rounded(box[0], 3), y=rounded(box[1], 3)), stations=rounded(got["x"], 3), outlines=outlines(box),
        lambert=dict(zip(("n", "top", "r0"), map(float, cone()), strict=True)), prior={k: MODEL[k] for k in ("wind", "height", "slope", "usual")}, storms=storms,
        order=np.random.default_rng(CONFIG["seed"]).permutation(len(got["x"])).tolist(), fits={k: v["settings"] for k, v in fits.items() if k not in ("flat", "both")},
        together=rounded(B / np.sqrt(np.outer(np.diag(B), np.diag(B))), 3),
        few=dict(counts=[round(scores["stations"], 1) if c == "all" else int(c) for c in counts], **{k: [round(scores["few"][k][c]["rmse"], 2) for c in counts] for k in ("apart", "slope", "turned", "balance")}),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js", "gp_winds.md", [HERE / "winds.js"], BORROWED
    )
    print(
        write_figures(
            HERE / "html",
            "winds",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
