"""Every figure of tutorial 8.2, as `html/<name>.html`, one figure a file, and `html/samples.mjs`, the module
with every figure that pyrox's page loads (`docs/gp/figures/samples.mjs`). The small tools that draw a plot or a
key, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few
more come from `../gp-many-functions/many.js` and `../gp-matheron-rule/matheron.js`.
"""

import json

import numpy as np
import pandas as pd
from model import EAST, HERE, LOST, NORTH, readings

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
SAMOA = HERE.parent / "gp-matheron-rule"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "css"),
    SAMOA / "matheron.js": ("cholesky", "solve", "mix", "legend"),
}
FIGURES = {
    "data": "The readings, the lost buoy and its neighbours",
    "routes": "One route on the best map, and thirty on possible seas",
    "waves": "A random sea made of waves",
    "solves": "Nine solves that share their products",
    "cloud": "Where the lost buoy may be",
    "trust": "All 17 buoys",
}


def figure_data():
    table, fit = readings(), json.loads((HERE / "fits/buoys.json").read_text())
    level = table["height_cm"].mean()
    tracks = np.stack(
        [
            (table["lon"] - np.mean(EAST)) * 2000,
            (table["lat"] - np.mean(NORTH)) * 2000,
            (table["day"] + 5) * 1000,
            (table["height_cm"] - level) * 50,
        ],
        axis=1,
    )
    buoys = pd.read_csv(HERE / "data/buoys.csv").query("day > -0.01")
    with np.load(HERE / "fits/clouds.npz") as file:
        best, slope, rest = (
            file[f"{LOST} {way}"] for way in ("best map", "slope", "slope and rest")
        )
    rows = [row for buoy in fit["buoys"].values() for row in buoy["rows"]]
    middle = lambda take: [
        round(
            float(
                np.median(
                    [v for r in rows if r["day"] == day and (v := take(r)) is not None]
                )
            ),
            1,
        )
        for day in range(1, 21)
    ]
    share = lambda way: [
        round(100 * float(np.mean([r[way]["share"] <= p for r in rows])), 1)
        for p in np.linspace(0, 1, 21)
    ]
    return dict(
        tracks=pack(tracks), land=json.loads((HERE / "data/land.json").read_text()),
        buoys={str(name): part[["day", "lon", "lat"]].round(2).to_numpy().tolist() for name, part in buoys.groupby("buoy")},
        settings=json.loads((HERE / "fits/settings.json").read_text())["settings"],
        best=best.round(1).astype(float).tolist(), slope=pack(slope * 10), rest=pack(rest * 10),
        far={"stays": middle(lambda r: r["stays"]), "goes on": middle(lambda r: r["goes on"]), "best": middle(lambda r: r["best"]), "middle": middle(lambda r: r["slope and rest"]["middle"])},
        inside=dict(slope=share("slope"), rest=share("slope and rest")),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_samples.md", [HERE / "lost.js"], BORROWED
        ),
        figure_data(),
    )
    print(write_figures(HERE / "html", "samples", module, FIGURES, INTRO / "start.css"))
