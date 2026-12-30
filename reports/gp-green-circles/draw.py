"""The figures of the page on many GPs at once, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-green-circles/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/batch.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/batch.mjs`). The curve of one pixel is computed in the browser.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG, MODEL = read_settings(__file__), read_settings(HERE / "model.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("cholesky",),
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "data": "A year of passes over one box in Kansas",
    "pack": "A rectangle for pixels with different clouds",
    "settings": "One pixel and its settings",
    "filled": "The year without clouds",
    "speed": "The same loop, written in four ways",
}


def figure_data():
    with np.load(HERE / "data/fields.npz") as file:
        day, index = file["day"], file["index"].astype(float)
    with np.load(HERE / "fits/fields.npz") as file:
        fits = {k: file[k] for k in file.files}
    said, speed = (
        json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("fields", "speed")
    )
    side, thin = index.shape[1], CONFIG["thin"]
    box = lambda v: v.reshape(*v.shape[:-1], side, side)[..., ::thin, ::thin]
    small = -(-side // thin)
    place = lambda spots: [(row // thin) * small + col // thin for row, col in spots]
    days = slice(None, None, CONFIG["every"])
    clip = lambda v: np.clip(v, -0.1, 1.05)
    return dict(
        side=small, km=side * 40 / 1000, day=day.tolist(), raw=pack(clip(index[:, ::thin, ::thin]), "i1", scale=120, missing=-128),
        at=fits["at"][days].astype(int).tolist(), full=pack(clip(box(fits["mean"].T[days])), "i1", scale=120),
        memory=pack(np.minimum(box(np.exp(fits["settings"][:, 1])) / 2, 255), "u1"), harvests=pack(box(fits["harvests"]), "u1"),
        pick=place(CONFIG["shown"]), rows=np.random.default_rng(CONFIG["seed"]).choice(small**2, CONFIG["rows"], replace=False).tolist(),
        model=dict(level=MODEL["level"]["mean"], spread=MODEL["level"]["spread"], noise=MODEL["noise"]), shared=[round(v, 3) for v in said["shared"]],
        seconds={k: float(f"{v:.3g}") for k, v in speed["seconds"].items()},
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_batch.md",
        [HERE / "circles.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "batch",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
