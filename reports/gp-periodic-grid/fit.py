"""The settings: on the pass of the page, and on every complete stretch of the summer.

    pixi run dvc repro reports/gp-periodic-grid/dvc.yaml:fit

Writes `fits/settings.csv` (four kernels, each on the pass and on the summer, and the kernel of the page once
more with the exact score of a line) and `fits/spectrum.csv` (the power of the waves against the model).
"""

import numpy as np
import pandas as pd
from model import (
    HERE,
    NAMES,
    SHAPES,
    climb,
    half_wave,
    line_score,
    load_runs,
    periodogram,
    ring_score,
    wave_variances,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SHAPE = CONFIG["shape"]  # the kernel of the page
EDGES = np.geomspace(*CONFIG["edges"])  # km, of the bins of the spectrum


def spectrum(runs, summer):
    """Mean power by wavelength, on the pass and over the summer, and what the summer's settings expect."""
    rows = []
    for i, run in enumerate(runs):
        n, half = run["length"], run["length"] // 2
        wave = n * run["step"] / np.arange(1, half + 1)
        noisy = wave_variances(summer, n, run["step"]) + np.exp(2 * summer[2])
        part = [
            np.full(half, i),
            np.digitize(wave, EDGES),
            wave,
            periodogram(run["y"])[1 : half + 1],
            noisy[1 : half + 1],
        ]
        rows.append(np.stack(part))
    table = pd.DataFrame(
        np.concatenate(rows, axis=1).T,
        columns=["run", "bin", "wavelength_km", "power", "model"],
    )
    every = table.groupby("bin")
    out = pd.DataFrame(
        {
            "wavelength_km": every["wavelength_km"].agg(
                lambda w: np.exp(np.log(w).mean())
            ),
            "waves": every.size(),
        }
    )
    out["page"] = table[table["run"] == 0].groupby("bin")["power"].mean()
    return out.join(every[["power", "model"]].mean())


if __name__ == "__main__":
    runs = load_runs()
    page = runs[0]
    parts = {"page": runs[:1], "summer": runs}
    rows, best = [], {}

    def keep(name, score_of, shape, found):
        theta, score, bars = found
        half = half_wave(theta, page["step"], page["length"], shape)
        rows.append(
            [
                name,
                score_of,
                shape,
                *np.exp(theta),
                *(np.exp(theta) * bars),
                score,
                half,
            ]
        )
        best[name, score_of, shape] = theta

    for name, part in parts.items():
        powers = [(periodogram(run["y"]), run["step"]) for run in part]
        for shape in SHAPES:

            def score(theta, powers=powers, shape=shape):
                return sum(
                    ring_score(theta, power, step, shape) for power, step in powers
                )

            keep(name, "ring", shape, climb(score))
    exact = climb(
        lambda t: line_score(t, page["y"], page["step"]),
        start=best["page", "ring", SHAPE],
    )
    keep("page", "line", SHAPE, exact)

    columns = [
        "fitted_to",
        "score_of",
        "kernel",
        *NAMES,
        *(f"bar_{n}" for n in NAMES),
        "score",
        "half_wave_km",
    ]
    settings = pd.DataFrame(rows, columns=columns)
    (HERE / "fits").mkdir(exist_ok=True)
    settings.to_csv(HERE / "fits/settings.csv", index=False, float_format="%.6g")
    waves = spectrum(runs, best["summer", "ring", SHAPE])
    waves.to_csv(HERE / "fits/spectrum.csv", index=False, float_format="%.5g")
    print(settings.to_string())
    print(waves.assign(ratio=waves["power"] / waves["model"]).round(3).to_string())
