"""The samples against the exact posterior, on every tenth reading, into `fits/exact.json`.

The mean and the spread of the current at 200 places and days, and how often it is more than three spreads from
the mean (0.27 % for a Gaussian), from 4,000 samples: with few waves, with many, and with the same waves for all
samples. The kurtosis itself can't be measured well: a few very short waves decide it.
"""

import json

import numpy as np
from model import HERE, covariance, data, height, readings, squares, to_current, waves

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS, PLACES, SEED = CONFIG["draws"], CONFIG["places"], CONFIG["seed"]
CASES = CONFIG["cases"]


def slopes(P, X, theta):
    """The covariance of the slope at P with the heights at X, (2, places, N)."""
    a = np.sqrt(5 * squares(P, X, theta))
    bend = -5 / 3 * theta["size"] ** 2 / theta["reach"] ** 2 * (1 + a) * np.exp(-a)
    return np.stack([bend * np.subtract.outer(P[:, i], X[:, i]) for i in range(2)])


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    X, y, _ = data(readings())
    X, y = X[::10], y[::10]
    rng = np.random.default_rng(SEED)
    P = rng.uniform([-650, -600, 0], [650, 600, 20], size=(PLACES, 3))
    K, A = slopes(P, X, theta), covariance(X, theta)
    G = np.stack([np.linalg.solve(A, k.T).T for k in K])  # (2, places, N)
    mean, var = (
        G @ y,
        5 / 3 * (theta["size"] / theta["reach"]) ** 2 - (G * K).sum(axis=2),
    )
    unsure = np.argsort(-var.sum(axis=0))[:50]
    out = dict(
        readings=len(y),
        draws=DRAWS,
        places=PLACES,
        prior=5 / 3 * (theta["size"] / theta["reach"]) ** 2,
        far=float(var[:, unsure].mean()),
        chance=dict(mean=DRAWS**-0.5, spread=(2 * DRAWS) ** -0.5),
    )
    for name, (F, fresh) in CASES.items():
        same = waves(theta, F, rng)
        at_X, at_P, s = (
            np.empty((DRAWS, len(y))),
            np.empty((DRAWS, 2, PLACES)),
            theta["size"] * np.sqrt(2 / F),
        )
        for i in range(DRAWS):
            omega, phase, w = (
                waves(theta, F, rng) if fresh else (*same[:2], s * rng.normal(size=F))
            )
            at_X[i] = height((omega, phase, w), X)
            at_P[i] = -((np.sin(P @ omega.T + phase) * w) @ omega[:, :2]).T
        miss = y - at_X - theta["noise"] * rng.normal(size=at_X.shape)
        f = at_P + np.einsum("ipn,sn->sip", G, miss, optimize=True)
        z = (f - mean) / np.sqrt(var)
        rms = lambda v: float(np.sqrt(np.mean(v**2)))
        out[name] = dict(
            mean=rms((f.mean(axis=0) - mean) / np.sqrt(var)),
            spread=rms(f.std(axis=0, ddof=1) / np.sqrt(var) - 1),
            beyond=float((np.abs(z[:, :, unsure]) > 3).mean()),
        )
        print(name, out[name], flush=True)
    out["typical"] = float(
        np.sqrt((to_current(np.sqrt(var).T, P[:, 1]) ** 2).mean())
    )  # km a day, one direction
    (HERE / "fits/exact.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
