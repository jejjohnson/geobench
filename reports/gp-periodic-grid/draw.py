"""The figures of the page on the FFT solve, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-periodic-grid/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fft.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/fft.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import numpy as np
import pandas as pd
from fit import SHAPE
from model import HERE, NAMES, load_runs, periodogram, ring_guess

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose"),
}
FIGURES = {
    "data": "One satellite pass, 2,608 readings",
    "matrix": "The same sixteen places, on a ring and on a line",
    "waves": "A wave comes back as itself",
    "filter": "The best guess is a filter",
    "score": "A curve through the periodogram",
    "ends": "Whom the best guess listens to near an end",
    "result": "The pass, filtered",
}


def figure_data():
    runs = load_runs()
    page = runs[0]
    settings = (
        pd.read_csv(HERE / "fits/settings.csv")
        .query("score_of == 'ring' and kernel == @SHAPE")
        .set_index("fitted_to")[NAMES]
    )
    best = {
        name: dict(zip(("size", "reach", "noise"), row.round(3).tolist()))
        for name, row in settings.iterrows()
    }
    guess, bar = ring_guess(
        np.log(settings.loc["page"].to_numpy(float)), page["y"], page["step"]
    )
    power = np.maximum(
        periodogram(page["y"])[: page["length"] // 2 + 1], 1e-20
    )  # wave 0 is the mean, taken off
    waves = pd.read_csv(HERE / "fits/spectrum.csv").query("waves >= 100")
    return dict(
        **{"pass": dict(raw=pack(page["raw"], scale=100), guess=pack(page["mean"] + guess, scale=100), archive=pack(page["archive"], scale=100), bar=round(float(bar), 4))},
        power=pack(1000 * np.log10(power)),
        best=best["page"],
        summer=best["summer"],
        runs=len(runs),
        waves=[[float(f"{v:.4g}") for v in row] for row in waves[["wavelength_km", "power"]].to_numpy()],
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_fft.md", [HERE / "fft.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "fft", module, FIGURES, INTRO / "start.css"))
