"""How long one score takes: three diagonals against the full covariance of the readings, on one core.

    pixi run dvc repro reports/gp-markov-chain/dvc.yaml:timing

Writes `fits/timing.csv`. The dense solve stops at the two years of the page.
"""

import os
from geobench.tutorials.settings import read_settings


os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ[
    "MKL_NUM_THREADS"
] = "1"

import numpy as np
import pandas as pd
from fit import long_record, two_years
from geobench.core.timing import best_seconds
from model import FIRST_GUESS, HERE, posterior
from scipy.linalg import cho_factor, cho_solve


CONFIG = read_settings(__file__)


REPEATS = CONFIG["repeats"]


def dense_score(y, theta):
    size, memory, *noise = np.exp(theta)
    which, day = np.nonzero(np.isfinite(y))
    readings = y[which, day]
    covariance = size**2 * np.exp(-np.abs(np.subtract.outer(day, day)) / memory)
    covariance[np.diag_indices(len(day))] += np.square(noise)[which]
    factor = cho_factor(covariance, lower=True)
    logdet = 2 * np.log(np.diag(factor[0])).sum()
    return -0.5 * (
        readings @ cho_solve(factor, readings) + logdet + len(day) * np.log(2 * np.pi)
    )


if __name__ == "__main__":
    y, (_, record) = two_years()[-1], long_record()
    chain = posterior(y, FIRST_GUESS)[2]
    dense = dense_score(y, FIRST_GUESS)
    assert abs(chain - dense) < 1e-6 * abs(dense)
    rows = [
        [
            "chain, with slopes and error bars",
            y.shape[1],
            best_seconds(lambda: posterior(y, FIRST_GUESS), REPEATS),
        ],
        [
            "dense, score only",
            y.shape[1],
            best_seconds(lambda: dense_score(y, FIRST_GUESS), REPEATS),
        ],
        [
            "chain, with slopes and error bars",
            record.shape[1],
            best_seconds(lambda: posterior(record, FIRST_GUESS), REPEATS),
        ],
    ]
    table = pd.DataFrame(rows, columns=["method", "days", "seconds"])
    (HERE / "fits").mkdir(exist_ok=True)
    table.to_csv(HERE / "fits/timing.csv", index=False, float_format="%.3g")
    print(table, chain - dense)
