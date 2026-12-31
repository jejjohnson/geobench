"""The figures of tutorial 7.3, from the saved numbers of `fit_backwards.py` and `fit_continuum.py`."""

import json

import numpy as np
from panels import HERE, draw, thin

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


FIT = read_settings(HERE / "fit_backwards.py")
FIGURES = {
    "pull": "One gradient: what every line does to the methane",
    "budget": "What HITRAN's error bars do to the methane",
    "lists": "400 line lists within the error bars",
    "lab": "A cell of gas in the laboratory",
    "between_lines": "The light that water takes between its lines",
    "bend": "Forget the continuum, and let the ground bend",
}

if __name__ == "__main__":
    fit, continuum = (
        json.loads((HERE / f"fits/{n}.json").read_text())
        for n in ("backwards", "continuum")
    )
    lines, scene, cell = fit["lines"], fit["scene"], fit["lab"]
    kinds = ("strength", "gamma_air", "n_air", "delta_air")
    draw(
        "line_by_line",
        "methane-line-errors",
        FIGURES,
        dict(
            lines=dict(
                nu=pack(lines["nu"], "f4"),
                size=pack(np.array(lines["size"]) * 1e21, "f4"),
                slope={k: pack(lines[k], "f4") for k in kinds},
                sum=thin(fit["sum"]),
            ),
            scene=dict(
                first=scene["pixels"][0],
                step=FIT["every"],
                seen=thin(np.array(scene["seen"])),
            ),
            budget=thin(fit["budget"]),
            all=thin(fit["all"]),
            noise=thin(fit["noise"]),
            draws=thin(fit["draws"], 3),
            lab=thin(
                {
                    k: cell[k]
                    for k in ("after", "rest", "truth", "found", "error", "prior")
                }
            )
            | dict(nu=cell["nu"]),
            continuum=thin(continuum),
        ),
    )
