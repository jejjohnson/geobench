"""The figures of tutorial 23.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-cube/dvc.yaml:draw_every_cell
"""

import json

import numpy as np
from boards import draw, land
from cube import HERE
from fit_every import CONFIG as FIT

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "cells": "A GEV at every cell",
    "lost": "Cells that never arrived",
    "shapes": "The shape, alone and shared",
    "belief": "How sure is one shape for all?",
    "scores": "Which shape forecasts hidden years best?",
}


SHOWN = [str(k) for k in FIT["lengths"]]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/every.json").read_text())
    with np.load(HERE / "fits/every.npz") as f:
        kept = dict(f)
    best = kept["best"]
    draw(
        "every_cell",
        "iberia-every-cell",
        FIGURES,
        dict(
            map=land(),
            years=pack(kept["y"].T, "u2", scale=10),  # year after year
            best=pack(best.T, scale=1000),  # log location, log(scale / location) and shape
            unbraked=pack(np.nan_to_num(np.clip(kept["unbraked"].T, -30, 30)), scale=1000),
            state=pack(kept["state"], "u1"),
            ends=CONFIG["ends"],
            shape={k: pack(kept[f"shape_{k}"], scale=1000) for k in SHOWN},
            error={k: pack(kept[f"error_{k}"], scale=1000) for k in SHOWN},
            level={k: pack(kept[f"level_{k}"].T, scale=10) for k in SHOWN},
            scores={k: {q: rounded(v[q], 4) for q in ("gain", "error", "wide")} | dict(passed=rounded(list(v["passed"].values()), 3)) for k, v in fit["scores"].items()},
            shared={k: rounded(fit["shared"][k], 5) for k in ("naive", "fair", "redrawn")},
            worth=rounded(fit["shared"]["worth"], 1),
            period=FIT["period"],
        ),
    )
