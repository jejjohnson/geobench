"""The figures of the page on low rank plus neighbours. Nothing is fitted here: they use the saved results.

    pixi run dvc repro reports/gp-dust-gaps/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fullscale.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/fullscale.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/`).
"""

import base64
import json

import numpy as np
from model import HERE

from geobench.tutorials.figures import figure_module, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
FIGURES = {
    "data": "The dust cloud of 22 June 2020, and the strip between two passes",
    "cut": "One line through the cloud: neighbours, inducing places, or both",
    "remainder": "What the inducing places leave of the kernel",
    "whom": "Which readings does a place listen to?",
    "maps": "Four maps from the same readings",
    "split": "How to split the work",
    "hidden": "The error in hidden strips",
    "clock": "Seconds for one score, and to choose the neighbours",
}


def packed(values, low, high, land):
    """A byte a cell: 0 to 254 from `low` to `high`, 255 land."""
    byte = np.clip(np.rint((values - low) / (high - low) * 254), 0, 254).astype(
        np.uint8
    )
    byte[land] = 255
    return base64.b64encode(byte.tobytes()).decode()


def figure_data():
    with np.load(HERE / "data/dust.npz") as file:
        depth, lon, lat, land = (
            file["depth"][list(file["days"]).index(22)].astype(float),
            file["lon"],
            file["lat"],
            file["land"],
        )
    # a byte a cell: 0 not seen, 1 to 254 from -2.4 to 1.8 in log(0.3 + depth), 255 land
    seen, z = np.isfinite(depth), np.log(0.3 + np.nan_to_num(depth))
    day = np.where(seen, np.clip(np.rint((z + 2.4) / 4.2 * 253) + 1, 1, 254), 0).astype(
        np.uint8
    )
    day[land & ~seen] = 255
    patch, hidden, times = (
        json.loads((HERE / "fits" / f"{name}.json").read_text())
        for name in ("patch", "hidden", "times")
    )
    with np.load(HERE / "fits/patch.npz") as file:
        maps = {
            name: packed(file[name], -2.1, 2.1, file["land"])
            for name in ("exact", "near", "low", "both")
        }
        maps |= {
            name + "sd": packed(file[name + "_bar"], 0, 0.7, file["land"])
            for name in ("exact", "near", "low", "both")
        }
    columns = ("inducing", "neighbours", "kl", "close", "gaps")
    return dict(
        day=base64.b64encode(day.tobytes()).decode(), west=round(float(lon[0]), 3), south=round(float(lat[0]), 3), mean=round(patch["mean"], 4), **maps,
        miss={name: round(patch[name]["largest_miss"], 3) for name in ("near", "both")},
        split=sorted([float(f"{row[name]:.4g}") for name in columns] for row in patch["rows"]),
        hidden={name: hidden[name] for name in ("edges", "readings", "strips", "by")} | {"ways": {way: {name: [float(f"{v:.3g}") for v in row[name]] for name in ("by_distance", "by_strip")} for way, row in hidden["ways"].items()}},
        times={"cores": times["cores"], "rows": [row | {name: float(f"{row[name]:.3g}") for name in ("choose", "score")} for row in times["rows"]]},
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_fullscale.md", [HERE / "dust.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "fullscale", module, FIGURES, INTRO / "start.css")
    )
