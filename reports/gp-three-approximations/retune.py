"""The settings that each approximation would choose for itself, against the exact choice.

    pixi run dvc repro reports/gp-three-approximations/dvc.yaml:retune

The buoys stay where `fit.py` put them. Writes `fits/retuned.csv`.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fit import HERE, SETTINGS, pivots, with_buoys
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNTS = CONFIG["counts"]


def best(m, x, y, first, changed_model):
    """The settings with the highest score for `m` buoys, and that score."""

    def loss(logs):
        *settings, noise = np.exp(logs)
        return -with_buoys(x, y, x[first[:m]], x[:1], settings, noise, changed_model)[0]

    start, found = np.log(list(SETTINGS.values())), np.inf
    while True:  # Nelder-Mead can stall on a ridge, so start again from where it stopped until that changes nothing
        run = minimize(
            loss,
            start,
            method="Nelder-Mead",
            options=dict(xatol=2e-3, fatol=0.05, maxfev=600),
        )
        if run.success and found - run.fun < 0.1:
            return np.r_[np.exp(run.x), -run.fun]
        start, found = run.x, run.fun


if __name__ == "__main__":
    table = pd.read_csv(HERE / "data/tracks.csv")
    x, y = (
        table[["east_km", "north_km", "day"]].to_numpy(),
        (table["height_cm"] - table["height_cm"].mean()).to_numpy(),
    )
    first, _ = pivots(x, list(SETTINGS.values())[:3], max(COUNTS))
    jobs = [(name, m) for name in ("vfe", "fitc") for m in COUNTS]
    with ThreadPoolExecutor(4) as pool:
        rows = dict(
            zip(
                jobs,
                pool.map(lambda job: best(job[1], x, y, first, job[0] == "fitc"), jobs),
            )
        )
    found = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["sd_cm", "length_km", "memory_days", "noise_cm", "score"],
    )
    found.index = pd.MultiIndex.from_tuples(found.index, names=["method", "buoys"])
    (HERE / "fits").mkdir(exist_ok=True)
    found.to_csv(HERE / "fits/retuned.csv", float_format="%.4f")
    print(found)
