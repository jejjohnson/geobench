"""The figures of the page on mixed GPs, from the saved runs and fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-storm-surge/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/mixed.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/mixed.mjs`). Two GPs are computed in the browser: the storm of the reader, and the slice.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
SURGE, STORMS, LINE, SLICE, BUDGET = (
    read_settings(HERE / f"{name}.py")
    for name in ("surge", "storms", "line", "slice", "budget")
)
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("cholesky",),
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "film": "One storm in two simulators",
    "storm": "Make your own storm",
    "latent": "How many functions the coast needs",
    "slice": "Few fine runs and many coarse ones",
    "budget": "The same computing time, spent in two ways",
}


def figure_data():
    runs, line = (
        dict(np.load(HERE / f"fits/{name}.npz")) for name in ("storms", "line")
    )
    latent, budget, cut = (
        json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("latent", "budget", "slice")
    )
    least, most = np.array([STORMS[k] for k in ("place", "drop", "radius", "speed")]).T
    middle = runs["fine_level"].mean(0)
    best = next(
        row for row in latent if row["count"] == CONFIG["latents"] and row["same"]
    )
    W = np.array(best["mixing"])
    thin, point, cells = CONFIG["thin"], SLICE["point"], SURGE["cells"]
    film = dict(coarse=line["coarse_film"], fine=line["fine_film"][:, ::thin, ::thin])
    land = dict(
        coarse=line["coarse_depth"] == 0, fine=line["fine_depth"][::thin, ::thin] == 0
    )
    levels = {k: np.where(land[k], np.nan, np.clip(v, -6, 6)) for k, v in film.items()}
    first, last = SURGE["hours"]
    kept = {row["count"]: row["kept"] for row in latent}
    five = np.array(
        next(row for row in latent if row["count"] == CONFIG["mixing"] and row["same"])[
            "mixing"
        ]
    )
    return dict(
        km=SURGE["size"], points=rounded(np.stack([runs["x"], runs["y"]], 1), 1), step=float(np.hypot(*np.diff(np.array([runs["x"], runs["y"]])[:, :2])).item()),
        film={k: dict(size=v.shape[1:], level=pack(v, "i1", scale=20, missing=-128)) for k, v in levels.items()}, cells=cells,
        hours=[round(v, 1) for v in np.linspace(first, last, LINE["frames"] + 1)[1:].tolist()],
        peak={k: rounded(line[f"{k}_level"][np.abs(line[f"{k}_place"] - LINE["film"]).argmin()], 2) for k in cells},
        seconds=[round(float(v), 2) for v in runs["seconds"]],
        storm=dict(least=least.tolist(), most=most.tolist(), at=rounded((runs["fine"] - least) / (most - least), 4), latent=rounded((runs["fine_level"] - middle) @ W, 4), mixing=rounded(W, 4), middle=rounded(middle, 3), length=np.ravel(best["lengths"]).tolist(), size=best["sizes"], noise=best["noise"]),
        latent=dict(rows=[dict(count=r["count"], same=r["same"], rmse=round(r["rmse"], 4)) for r in latent], kept=kept, shapes=rounded(five * np.sign(five.sum(0)), 3), alone=round(budget["table"][-1]["ways"]["fine"]["rmse"], 4)),
        slice=dict(**cut, fine=rounded(np.stack([line["fine_place"], line["fine_level"][:, point]], 1), 3), coarse=rounded(np.stack([line["coarse_place"], line["coarse_level"][:, point]], 1), 3)),
        budget=dict(rows=[dict(budget=t["budget"], **{w: round(v["rmse"], 4) for w, v in t["ways"].items()}) for t in budget["table"]], raw=round(budget["raw"], 4), many=BUDGET["given"] * BUDGET["exchange"]),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js", "gp_mixed.md", [HERE / "surge.js"], BORROWED
    )
    print(
        write_figures(
            HERE / "html",
            "mixed",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
