"""The 8,704 fixed waves with one more unknown for each barometer: an offset that stays the same all week.

A barometer with an offset breaks the assumption that every reading has an error of its own. In the model of the waves
the cure is one more column of U for each barometer, one where the reading is its own and zero elsewhere. This fits the
settings, now with the size of the offsets, and hides the barometers as `hide.py` does. A hidden barometer keeps its
unknown offset, so that goes into the bar. Writes `fits/offsets.json`.
"""

import json

import numpy as np
from fit import HALF_WIDTHS, MODES
from hide import FOLDS, judged
from model import GUESS, HERE, NAMES, Fixed, Weights, blocks, density, lengths, readings
from scipy.optimize import minimize


if __name__ == "__main__":
    where, hpa, station = readings()
    y, waves = hpa - hpa.mean(), Fixed(HALF_WIDTHS, MODES["fixed_large"])
    whose = np.unique(station, return_inverse=True)[1]
    J, S = waves.J, whose.max() + 1

    # the sums of the waves, bordered by those of the barometers
    sines, b, yy, N = waves.pass_over(where, y)
    G = np.zeros((J + S, J + S), order="F")
    G[:J, :J] = sines
    del sines
    for s in blocks(N):
        phi = waves.bare(where[s])
        for one in np.unique(whose[s]):
            G[J + one, :J] += phi[whose[s] == one].sum(axis=0)
    G[:J, J:] = G[J:, :J].T
    G[np.arange(J, J + S), np.arange(J, J + S)] = np.bincount(whose)
    b = np.concatenate([b, np.bincount(whose, y)])

    def weights_of(theta):
        return np.concatenate(
            [np.sqrt(density(theta, waves.w)), np.full(S, theta["offset"])]
        )

    def cost(logs):
        theta = dict(zip((*NAMES, "offset"), np.exp(logs).tolist(), strict=True))
        root = weights_of(theta)
        solved = Weights(G * root[:, None] * root, b * root, yy, N, theta["noise"])
        push = 0.5 * (solved.mean**2 - 1 + np.diag(solved.inverse()))
        slopes = [
            *(push[:J] @ slope for slope in waves.by_log(theta)),
            solved.noise_slope(),
            2 * push[J:].sum(),
        ]
        print(
            {k: round(v, 3) for k, v in theta.items()},
            round(solved.score, 1),
            flush=True,
        )
        return -solved.score, -np.array(slopes)

    best = minimize(
        cost,
        np.log([*GUESS.values(), 1.0]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-7},
    )
    theta = dict(zip((*NAMES, "offset"), np.exp(best.x).tolist(), strict=True))
    root = weights_of(theta)
    G *= root[:, None] * root
    b *= root
    mean, variance = np.empty(N), np.empty(N)
    for f in range(FOLDS):
        h = whose % FOLDS == f
        U = np.zeros((h.sum(), J + S))
        U[:, :J] = waves(theta, where[h])
        U[np.arange(h.sum()), J + whose[h]] = theta["offset"]
        left = Weights(
            G - U.T @ U, b - U.T @ y[h], y[~h] @ y[~h], (~h).sum(), theta["noise"]
        )
        mean[h], variance[h] = left.map(U)
    out = dict(
        settings=theta,
        score=-best.fun,
        hidden=judged(y - mean, variance, theta["noise"]),
    )
    (HERE / "fits/offsets.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)
