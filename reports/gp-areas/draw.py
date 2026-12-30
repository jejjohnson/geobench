"""The figures of tutorial 4.2, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-areas/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/areas.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/areas.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/`); the colours of a map are the Kuroshio's
(`../gp-many-functions/many.js`).
"""

import numpy as np
import pandas as pd
from fit import APART
from model import HERE, counts, map_of_seas

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
FIGURES = {
    "start": "Days with a buoy in 98 seas",
    "matrix": "What we store and what it means",
    "car": "The ρ of a CAR is not a correlation",
    "mix": "Draws of BYM2",
    "rows": "Hot days come in a row",
    "shrink": "Counted, model and satellite",
    "maps": "The answer on the map",
}
BORROWED = {
    KUROSHIO / "many.js": (
        "unpack",
        "range",
        "spaced",
        "choose",
        "rgb",
        "palette",
        "css",
        "spot",
    ),
    INTRO / "start.js": ("cholesky", "normals"),
}


def figure_data():
    outlines, part, _ = map_of_seas()
    table = pd.read_csv(HERE / "fits/seas.csv")
    _, _, drawn = counts()
    read = np.zeros((len(part), 366), int)
    read[drawn.sea, drawn.day] = 1 + drawn.hot
    hot = (
        pd.read_csv(HERE / "data/satellite.csv.gz")
        .pivot(index="sea", columns="day", values="hot")
        .to_numpy()
    )
    fits = {
        tag: dict(
            days=table[f"{tag}_days"].tolist(),
            hot=table[f"{tag}_hot"].tolist(),
            **{
                key: table[f"{tag}_both_{key}"].round(4).tolist()
                for key in ("mean", "low", "high")
            },
        )
        for tag in ("all", "tenth")
    }
    return dict(
        seas=outlines["seas"], links=outlines["links"], part=part.tolist(), land=outlines["land"], days=table["all_days"].tolist(), apart=APART,
        days_hot=pack((100 * hot).round(), "u1"), days_read=pack(read, "u1"), fits=dict(fits, satellite=table["satellite"].round(4).tolist()),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_areas.md", [HERE / "areas.js"], BORROWED),
        figure_data(),
        ascii_only=False,
    )
    print(write_figures(HERE / "html", "areas", module, FIGURES, INTRO / "start.css"))
