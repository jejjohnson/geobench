"""The settings with the highest score on the twelve fitting days together, every third reading of each.

Size and noise are shares of the mean height of the day: the waves of August are small, and so are their differences.
"""

import json
from multiprocessing import Pool

import numpy as np
from model import HERE, days, readings, score
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NAMES = ("size", "reach", "memory", "noise")
START = CONFIG["start"]
EVERY = CONFIG["every"]


def one(job):
    theta, day = job
    rows, _ = readings(day)
    rows = rows[::EVERY]
    typical = rows[:, 3].mean()
    value, slopes = score(theta, rows[:, :3], rows[:, 3] / typical - 1)
    # back to the density of the heights in m, so that a fit in m can be compared
    return value - len(rows) * np.log(typical), slopes


if __name__ == "__main__":
    fitting = days(16)
    with Pool(4) as pool:

        def cost(logs):
            theta = dict(zip(NAMES, np.exp(logs).tolist(), strict=True))
            values, slopes = zip(
                *pool.map(one, [(theta, day) for day in fitting], chunksize=1),
                strict=True,
            )
            print(
                {k: round(v, 3) for k, v in theta.items()},
                round(sum(values), 1),
                flush=True,
            )
            return -sum(values), -np.sum(slopes, axis=0)

        best = minimize(
            cost, np.log(START), jac=True, method="L-BFGS-B", options={"ftol": 1e-9}
        )
    (HERE / "fits").mkdir(exist_ok=True)
    out = dict(
        settings=dict(zip(NAMES, np.exp(best.x).tolist(), strict=True)),
        score=-best.fun,
        days=fitting,
        every=EVERY,
    )
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(best.message, out)
