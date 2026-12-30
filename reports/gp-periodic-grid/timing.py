"""How long the page's pass takes, with the FFT and with the full covariance, on one core.

    pixi run dvc repro reports/gp-periodic-grid/dvc.yaml:timing

Writes `fits/timing.csv`.
"""

import os


os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ[
    "MKL_NUM_THREADS"
] = "1"

import numpy as np
import pandas as pd
from geobench.core.timing import best_seconds
from model import (
    FIRST_GUESS,
    HERE,
    line_guess,
    line_matrix,
    line_score,
    load_runs,
    periodogram,
    ring_score,
)
from scipy.linalg import cho_factor, cho_solve


def dense_guess(theta, y, step):
    matrix = line_matrix(theta, len(y), step)
    noisy = matrix + np.exp(2 * theta[2]) * np.eye(len(y))
    return matrix @ cho_solve(cho_factor(noisy, lower=True), y)


if __name__ == "__main__":
    run = load_runs()[0]
    y, step, power = run["y"], run["step"], periodogram(run["y"])
    guess, helped = line_guess(FIRST_GUESS, y, step)
    alone = line_guess(FIRST_GUESS, y, step, help_of_ring=False)[1]
    assert np.abs(guess - dense_guess(FIRST_GUESS, y, step)).max() < 1e-6
    jobs = {
        ("score", "FFT, ring"): (lambda: ring_score(FIRST_GUESS, power, step), 200),
        ("score", "dense, line"): (lambda: line_score(FIRST_GUESS, y, step), 5),
        ("best guess, two ends", "FFT, conjugate gradients"): (
            lambda: line_guess(FIRST_GUESS, y, step),
            50,
        ),
        ("best guess, two ends", "dense"): (
            lambda: dense_guess(FIRST_GUESS, y, step),
            5,
        ),
    }
    rows = [
        [*name, len(y), best_seconds(job, repeats)]
        for name, (job, repeats) in jobs.items()
    ]
    table = pd.DataFrame(rows, columns=["job", "method", "readings", "seconds"])
    table["rounds"], table["rounds_without_ring"] = [0, 0, helped, 0], [0, 0, alone, 0]
    (HERE / "fits").mkdir(exist_ok=True)
    table.to_csv(HERE / "fits/timing.csv", index=False, float_format="%.3g")
    print(table)
