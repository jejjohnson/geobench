"""The figures of the three approximations, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-three-approximations/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/approx.mjs`, the module with every figure
that pyrox's pages load (`docs/gp/figures/approx.mjs`). The small tools that draw a slider, a plot or
a legend, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.figures import figure_module, figure_page, pack, with_data
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
INTRO = HERE.parent / "gp-four-forms"
SATELLITES = CONFIG["satellites"]
PASS = CONFIG[
    "pass"
]  # the pass of the one-dimensional figure: 42 readings, from the lowest to the highest sea
FIGURES = {
    "tracks": ("tracks", "Ten days of seven satellites", None),
    "cuts": ("cuts", "Where each approximation cuts", None),
    "exact": ("exact", "The exact map", None),
    "solver": ("ways", "Approximate the solver", "solver"),
    "model": ("ways", "Approximate the model", "model"),
    "posterior": ("ways", "Approximate the posterior", "posterior"),
    "neighbours": ("neighbours", "Who a place listens to", None),
    "strip": ("strip", "The same buoys, with two meanings", None),
    "flag": ("flag", "A report that is not a number", None),
    "clock": ("clock", "When is it worth it", None),
}


def errors(maps, exact):
    """Each map as its difference from the exact one, in 8 bits, and the size of that difference."""
    found = []
    for wrong in np.asarray(maps, float) - exact:
        step = max(np.abs(wrong).max() / 127, 1e-6)
        found.append(
            dict(
                e=pack(wrong, scale=1 / step, kind=np.int8),
                s=float(f"{step:.4g}"),
                off=round(float(np.sqrt(np.mean(wrong**2))), 4),
            )
        )
    return found


def figure_data():
    with np.load(HERE / "fits/maps.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    times, exact, x = pd.read_csv(HERE / "data/times.csv"), fit["exact"], fit["x"]
    here = (fit["satellite"] == PASS[0]) & (fit["track"] == PASS[1])
    start = x[here][0]
    ways = dict(
        solver=dict(words="Steps of the solver", knows="What the solver knows", start="ready", first=4, at=fit["steps"].tolist())
        | {name: errors(fit[f"{name}_maps"], exact) for name in ("plain", "ready")}
        | {f"{name}Left": [float(f"{v:.3g}") for v in fit[f"{name}_residual"][:81]] for name in ("plain", "ready")},
        model=dict(words="Neighbours", knows="What the method knows", first=3, at=fit["neighbours"].tolist(), maps=errors(fit["near_maps"], exact), score=fit["near_score"].round(1).tolist()),
        posterior=dict(words="Buoys", knows="What the method knows", first=2, at=fit["buoy_counts"].tolist(), maps=errors(fit["vfe_maps"], exact), score=fit["vfe_score"].round(1).tolist(),
            spread=fit["vfe_sd"].mean(1).round(2).tolist(), buoys=fit["buoys"][:400].tolist()),
    )  # fmt: skip
    return dict(
        x=pack(x[:, 0], scale=10), y=pack(x[:, 1], scale=10), day=pack(x[:, 2], scale=1000), height=pack(fit["y"], scale=100),
        sat=pack([SATELLITES.index(s) for s in fit["satellite"]], kind=np.uint8),
        exact=pack(exact, scale=100), spread=pack(fit["exact_sd"], scale=100), score=round(float(fit["score"]), 2), ways=ways,
        **{"pass": dict(x=np.hypot(*(x[here][:, :2] - start[:2]).T).round(1).tolist(), y=fit["y"][here].round(2).tolist())},
        times={way: rows[["readings", "seconds"]].to_numpy().tolist() for way, rows in times.groupby("way", sort=False)},
    )  # fmt: skip


if __name__ == "__main__":
    solves = {INTRO / "start.js": ("cholesky", "forward")}
    blank = figure_module(
        INTRO / "start.js", "gp_approx*.md", [HERE / "approx.js"], solves
    )
    blank = blank.replace("\n\nfunction cholesky(", "\nfunction cholesky(").replace(
        'model.get("solved")', 'model.get("way")'
    )
    data = figure_data()
    pages = {"approx.mjs": with_data(blank, data)}
    for name, (figure, title, way) in FIGURES.items():
        # no file carries the numbers of the other ways
        module = with_data(
            blank,
            data | {"ways": {way: data["ways"][way]} if way in data["ways"] else {}},
        )
        pages[f"{name}.html"] = figure_page(
            title,
            module,
            INTRO / "start.css",
            {"figure": figure, "alt": title, "way": way},
        )
    (HERE / "html").mkdir(exist_ok=True)
    for name, page in pages.items():
        (HERE / "html" / name).write_text(page, encoding="utf-8")
