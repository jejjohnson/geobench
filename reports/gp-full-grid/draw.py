"""The figures of the page on a full grid, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-full-grid/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/grid.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/grid.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import numpy as np
import pandas as pd
from model import HERE, SPARE, readings

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "data": "Eleven thermometers through one El Niño",
    "product": "A big matrix made of two small ones",
    "sweep": "One side at a time",
    "patterns": "One pattern from each side",
    "field": "The upper 200 m on every day",
    "dial": "The score against the memory",
    "hidden": "Hide a thermometer",
    "hole": "One missing reading breaks the product",
    "silent": "The silent thermometer, filled in",
}
PATTERN_DAYS = CONFIG["pattern_days"]  # every second day is enough to draw a pattern


def rms(values):
    return round(float(np.sqrt(np.mean(np.square(values)))), 3)


def figure_data():
    table, depths = readings()
    with np.load(HERE / "fits/map.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    hidden = pd.read_csv(HERE / "fits/hidden.csv")
    # one error bar per depth is enough to draw: it hardly changes from day to day
    assert np.ptp(fit["sd"], axis=0).max() < 0.05
    thermometers = [
        dict(
            depth=int(depth),
            guess=pack(part["guess"], scale=100),
            sd=round(part["sd"].median(), 3),
            error=rms(part["guess"] - part["truth"]),
            neighbours=rms(part["neighbours"] - part["truth"]),
        )
        for depth, part in hidden[hidden["hidden"] == "depth"].groupby("depth_m")
    ]
    fit_part, volume, score, slope = fit["curve"].T
    return dict(
        days=len(table), depth=depths.astype(int).tolist(),
        T=pack(np.where(np.isnan(table), -9.99, table).T, scale=100),
        patterns=dict(width=len(table) // PATTERN_DAYS, time=pack(fit["in_time"][::PATTERN_DAYS].T, scale=10000), depth=rounded(fit["in_depth"], 4), depths=depths[depths != SPARE].astype(int).tolist(),
            gammaT=rounded(fit["gamma_t"][: fit["in_time"].shape[1]], 4), gammaS=rounded(fit["gamma_s"], 5)),
        map=dict(depth=fit["depth"].tolist(), mean=pack(fit["mean"], scale=100), sd=rounded(np.median(fit["sd"], axis=0), 3)),
        dial=dict(memory=rounded(fit["memory"], 3), fit=rounded(fit_part, 2), volume=rounded(volume, 2), score=rounded(score, 2), slope=rounded(slope, 2)),
        hidden=thermometers,
        silent=dict(day=fit["silent"].tolist(), mean=rounded(fit["fill"], 3), sd=rounded(fit["fill_sd"], 3)),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_grid.md", [HERE / "grid.js"]),
        figure_data(),
    )
    print(write_figures(HERE / "html", "grid", module, FIGURES, INTRO / "start.css"))
