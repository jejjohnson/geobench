"""How long one score takes, and how much memory: the dense covariance against its two sides.

    pixi run dvc repro reports/gp-full-grid/dvc.yaml:timing

The times are this machine's, so they move a little from run to run. The dense solve for ten years
would need several copies of a 10 GB matrix and is not run.
"""

import json
import os

import numpy as np
import pandas as pd
from model import HERE, SPARE, Grid, day_side, depth_side, readings
from scipy.linalg import cho_factor, cho_solve

from geobench.core.timing import best_seconds, peak_bytes


def dense(Y, depths, theta):
    days = np.arange(len(Y), dtype=float)
    A = np.kron(day_side(days, days, theta), depth_side(depths, depths, theta, depths))
    A[np.diag_indices_from(A)] += np.exp(2 * theta[2])
    y = Y.ravel()
    L, lower = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    volume = 2 * np.sum(np.log(np.diag(L)))
    return -0.5 * (y @ cho_solve((L, lower), y) + volume + len(y) * np.log(2 * np.pi))


def two_sides(Y, depths, theta):
    return Grid(Y, depths, theta).score()


def clock(score, *arguments):
    """The best of three, in seconds, the most memory it held, in MB, and the score."""

    def call():
        return score(*arguments)

    return best_seconds(call, 3), peak_bytes(call) / 1e6, call()


if __name__ == "__main__":
    table, depths = readings()
    ten = depths != SPARE
    Y = table[:, ten] - table[:, ten].mean(axis=0)
    theta = np.array(
        json.loads((HERE / "fits/settings.json").read_text())["ten"]["theta"]
    )
    # the readings don't change the cost, so ten years are the 600 days again and again
    decade = np.tile(Y, (7, 1))[:3650]
    result = [("dense", "record", Y.size, *clock(dense, Y, depths[ten], theta))]
    result += [
        ("two sides", name, t.size, *clock(two_sides, t, depths[ten], theta))
        for name, t in (("record", Y), ("decade", decade))
    ]
    frame = pd.DataFrame(
        result, columns=["way", "days", "readings", "seconds", "megabytes", "score"]
    )
    assert np.isclose(*frame.loc[frame["days"] == "record", "score"], rtol=1e-9)
    frame.assign(cores=os.cpu_count()).round(4).to_csv(
        HERE / "fits/timing.csv", index=False
    )
