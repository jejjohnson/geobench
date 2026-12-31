"""The figures of tutorial 22.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:draw_space_residuals
"""

import json

import numpy as np
from draw_etas import BORROWED, REPORTS, window_and_quakes
from etas import HERE, LABELS
from scipy import stats

from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


BENCH = "central-italy-space-residuals"
LEVEL = read_settings(HERE / "fit_residuals_study.py")["level"]
FIGURES = {
    "cells": "Came, expected, and what is left over",
    "usual": "How large is usual?",
    "directions": "Where the children lie, seen from their parent",
    "year": "What is left over through the year",
    "better": "Where long clouds are better than round ones",
    "study": "Which view finds which mistake",
}


def short(views):
    return {
        name: {k: np.round(v, 2).tolist() for k, v in view.items()}
        for name, view in views.items()
    }


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/residuals.json").read_text())
    study = json.loads((HERE / "fits/residuals_study.json").read_text())
    models = {}
    for name, m in fit["models"].items():
        usual = {
            k: dict(found=v["found"], range=v["checks"]["range"])
            for k, v in m["usual"].items()
        }
        for k in m["textbook"]:
            free = m["cells"][k] - len(LABELS[name])
            usual[k]["textbook"] = float(stats.chi2.ppf(LEVEL, free))
        models[name] = dict(views=short(m["views"]), usual=usual, lines=m["lines"])
    data = window_and_quakes() | dict(
        models=models,
        made=short(fit["shown"]),
        better=np.round(fit["better"]["cells"], 2).tolist(),
        study=study["found"],
    )
    print(
        write_page(
            HERE,
            "space_residuals",
            "xev_space_residuals.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "space_residuals.js"],
            borrowed=BORROWED,
        )
    )
