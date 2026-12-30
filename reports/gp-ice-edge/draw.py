"""The figures of the page on the layers of a deep GP, from the readings and the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ice-edge/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/layers.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/layers.mjs`). One layer and the draws from the prior are computed in the browser.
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
MODEL = read_settings(HERE / "model.py")
SWEEP = read_settings(HERE / "sweep.py")
ONE = read_settings(HERE / "one.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("range", "cholesky", "forward", "normals"),
    REPORTS / "gp-many-functions/many.js": ("unpack", "rgb", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "map": "The edge of the ice, from 200 readings",
    "two": "The two layers",
    "layer": "One layer, written in two ways",
    "depth": "Draws from the prior, layer by layer",
    "net": "The stack as a network",
    "kinds": "Every kind of layer on ten maps",
    "counts": "More readings",
}


def figure_data():
    with np.load(HERE / "fits/one.npz") as file:
        one = {k: file[k].astype(float) for k in file.files}
    rows = [
        r
        for part in ("kinds", "numbers")
        for r in json.loads((HERE / f"fits/{part}.json").read_text())
    ]
    plain = [r for r in rows if not {"weights", "linear", "width"} & set(r)]
    percent = lambda v: rounded(100 * v, 1)
    grids = {
        "truth": np.nan_to_num(100 * one["grid_truth"], nan=-1),
        **{k: 100 * one[f"{k}_grid"] for k in ("smooth", "pp", "squashed")},
        "hidden": 1000 * one["pp_hidden_grid"][0],
    }
    h, mean, sd = one["pp_curve"]
    length, variance, noise, middle, spread = one["second"]
    start, end = map(np.array, ONE["line"])
    pick = lambda name, what: [
        100 * r[what] if what == "error" else r[what]
        for r in plain
        if r["name"] == name and r["many"] == SWEEP["usual"]
    ]
    mean_of = lambda name, what: [
        np.mean(
            [
                r[what] * (100 if what == "error" else 1)
                for r in plain
                if r["name"] == name and r["many"] == many
            ]
        )
        for many in SWEEP["counts"]
    ]
    waves = np.random.default_rng(CONFIG["seed"]).standard_t(
        2 * MODEL["nu"], CONFIG["waves"]
    )  # the spectrum of a Matérn kernel
    return dict(
        one=dict(
            cells=ONE["cells"], grids={k: pack(v) for k, v in grids.items()}, x=rounded(one["x"], 3), ice=rounded(100 * one["ice"], 0), hidden=rounded(one["pp_hidden_x"][0], 3),
            section={"length": round(1000 * float(np.linalg.norm(end - start))), "from": start.tolist(), "to": end.tolist(), "truth": rounded(100 * one["line_truth"], 0), **{k: percent(one[f"{k}_line"]) for k in ("smooth", "pp", "squashed")}},
            curve=dict(h=rounded(h, 3), mean=percent(mean), sd=percent(sd)), kernel=dict(length=length, variance=variance, noise=noise, middle=100 * middle, spread=100 * spread),
        ),
        few=np.sort(np.random.default_rng(CONFIG["seed"]).choice(len(one["x"]), CONFIG["few"], replace=False)).tolist(), omega=rounded(waves, 4), inner=float(np.sqrt(MODEL["inner_variance"])),
        kinds={k: {m: rounded(pick(k, m), 2) for m in ("error", "nats")} for k in ("smooth", "squashed", "p", "w", "pp", "pw", "wp", "ww")},
        counts=dict(many=SWEEP["counts"], **{k: {m: rounded(mean_of(k, m), 2) for m in ("error", "nats")} for k in ("smooth", "pp", "squashed")}),
    )  # fmt: skip


if __name__ == "__main__":
    tools = REPORTS / "gp-four-forms/start.js"
    module = figure_module(tools, "gp_layers.md", [HERE / "layers.js"], BORROWED)
    print(
        write_figures(
            HERE / "html",
            "layers",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
