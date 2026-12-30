"""The settings of the kernel, from the score of the readings in six parts of the box, into `fits/settings.json`.

All 14,729 readings at once would need 20 seconds and 5 GB for each step of the search. Six parts of 5 by 6
degrees need a thirtieth of it. They share one set of settings, and their scores are added up. Each part also
gets its own settings, to see how much they differ.
"""

import json
from multiprocessing import Pool

import numpy as np
from model import HERE, NAMES, data, matern, readings, reaches
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


START = CONFIG["start"]
LOW, HIGH = CONFIG["low"], CONFIG["high"]


def score(t, X, y):
    """log p(y; θ) and its slopes by the logarithm of each setting."""
    theta = dict(zip(NAMES, np.exp(t), strict=True))
    apart = [
        np.subtract.outer(X[:, i], X[:, i]) ** 2 / reaches(theta)[i] ** 2
        for i in range(3)
    ]
    space, time = apart[0] + apart[1], apart[2]
    K = matern(space + time, theta["size"])
    A = K.copy()
    A[np.diag_indices(len(y))] += theta["noise"] ** 2
    L = cho_factor(A, lower=True, overwrite_a=True)
    v = cho_solve(L, y)
    value = -0.5 * (y @ v + len(y) * np.log(2 * np.pi)) - np.log(np.diag(L[0])).sum()
    M = np.outer(v, v) - cho_solve(L, np.eye(len(y)))  # slope = ½ tr(M ∂A)
    a = np.sqrt(5 * (space + time))
    bend = (
        5 / 3 * theta["size"] ** 2 * (1 + a) * np.exp(-a)
    )  # ∂k/∂log ℓ = bend · (part of ρ² that ℓ scales)
    return value, np.array(
        [
            (M * K).sum(),
            0.5 * (M * bend * space).sum(),
            0.5 * (M * bend * time).sum(),
            np.trace(M) * theta["noise"] ** 2,
        ]
    )


def parts():
    table = readings()
    where = np.floor((table["lon"] - 150) / 5).clip(0, 2) * 2 + np.floor(
        (table["lat"] + 40) / 6
    ).clip(0, 1)
    return [data(part)[:2] for _, part in table.groupby(where)]


def one(job):
    return score(*job)


def search(cost):
    bounds = [(np.log(LOW[k]), np.log(HIGH[k])) for k in NAMES]
    return minimize(
        cost,
        np.log([START[k] for k in NAMES]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-8),
    )


def alone(part):
    found = search(lambda t: tuple(-v for v in score(t, *part)))
    return dict(
        zip(NAMES, np.exp(found.x).tolist(), strict=True), readings=len(part[1])
    )


if __name__ == "__main__":
    pieces = parts()
    with Pool(4) as pool:

        def together(t):
            values, slopes = zip(
                *pool.map(one, [(t, *part) for part in pieces], chunksize=1),
                strict=True,
            )
            return -sum(values), -sum(slopes)

        found = search(together)
        H = np.stack(
            [
                (together(found.x + h)[1] - together(found.x - h)[1]) / 2e-3
                for h in 1e-3 * np.eye(4)
            ]
        )
        bars = np.sqrt(np.diag(np.linalg.inv((H + H.T) / 2)))
        each = pool.map(alone, pieces, chunksize=1)
    out = dict(
        settings=dict(zip(NAMES, np.exp(found.x).tolist(), strict=True)), bars=dict(zip(NAMES, bars.tolist(), strict=True)),
        score=-float(found.fun), parts=each, steps=int(found.nfev),
    )  # fmt: skip
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
