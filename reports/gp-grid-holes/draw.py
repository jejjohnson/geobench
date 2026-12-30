"""The figures of the page on a grid with holes. Nothing is fitted here: they use the saved settings.

    pixi run dvc repro reports/gp-grid-holes/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/holes.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/holes.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import base64
import json

import numpy as np
import pandas as pd
from model import FEWEST, HERE

from geobench.tutorials.figures import figure_module, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
FIGURES = {
    "data": "The Bay of Biscay under the clouds, spring 2021",
    "product": "One product through the mask, step by step",
    "stops": "When the full grid stops paying",
    "steps": "Conjugate gradients on one line through the bay",
    "draws": "The best guess and possible springs",
    "cloud": "The error under borrowed clouds",
    "clock": "Seconds for the weights, with more and more clouds",
}


def figure_data():
    with np.load(HERE / "data" / "bay.npz") as file:
        maps, lat, lon = file["log_chl"], file["lat"], file["lon"]
    # a byte a cell: 0 not seen, 1 to 254 from -1.5 to 1.5 in log10, 255 land
    seen = np.isfinite(maps)
    byte = np.where(
        seen, np.clip(np.rint((np.nan_to_num(maps) + 1.5) / 3 * 253) + 1, 1, 254), 0
    ).astype(np.uint8)
    byte[:, seen.sum(0) < FEWEST] = 255
    hidden = json.loads((HERE / "fits" / "hidden.json").read_text())
    rows = pd.read_csv(HERE / "fits" / "times.csv")
    times = {way: one.seconds.tolist() for way, one in rows.groupby("way")}
    days, places = int(rows.days[0]), int(rows.places[0])
    return dict(
        chl=base64.b64encode(byte.tobytes()).decode(), south=round(float(lat[0]), 4), west=round(float(lon[0]), 4),
        settings={n: float(f"{v:.4g}") for n, v in json.loads((HERE / "fits" / "settings.json").read_text())["settings"].items()},
        hidden={name: hidden[name] for name in ("cells", "by_age", "by_round")},
        times=times | {"share": sorted(rows.share.unique().tolist()), "days": days, "places": places, "even": 1 - (1 / days + 1 / places) ** 0.5},
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_holes.md", [HERE / "holes.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "holes", module, FIGURES, INTRO / "start.css"))
