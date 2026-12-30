"""The figures of the page on evidence and leave-one-out, from the readings and the saved results. Nothing is fitted here.

    pixi run dvc repro reports/gp-ice-clock/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/evidence.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/evidence.mjs`).
"""

import json
from pathlib import Path

import numpy as np
from ice import readings

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
CLOCK = read_settings(HERE / "clock.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("cholesky", "forward"),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "core": "Is there a clock in the ice?",
    "piece": "Lose a piece of the core",
    "chain": "The evidence, one reading after the other",
    "scan": "Every period, asked twice",
    "planted": "A clock that we put in",
    "gap": "The longer the missing piece",
}


def figure_data():
    clock, chain, planted, hide = (
        json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("clock", "chain", "planted", "hide")
    )
    t, y = readings()
    span, shown = (
        clock["span"],
        np.r_[np.arange(1, 100), np.arange(100, len(t) + 1, 10)],
    )
    return dict(
        age=rounded(t, 2), isotopes=rounded(y, 2), mean=float(y.mean()), claimed=CLOCK["claimed"], live=CONFIG["live"],
        scan=dict(settings=span["settings"], periods=rounded(span["periods"], 4), products=rounded(span["products"], 3), widths=span["widths"], width=CLOCK["width"], one=rounded(np.array(span["gains"])[..., 1], 3)),
        product=rounded(span["claimed_product"], 3), kernels=chain["settings"], middle=read_settings(HERE / "model.py")["middle"],
        chain=dict(n=shown.tolist(), **{k: rounded(np.array(v)[shown - 1], 2) for k, v in chain["gains"].items()}),
        planted=planted, curve=hide["curve"],
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_evidence.md",
        [HERE / "ice.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "evidence",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
