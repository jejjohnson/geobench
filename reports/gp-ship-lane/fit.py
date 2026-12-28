"""The settings with the highest score on 10,000 random readings, where the exact score takes seconds.

    python reports/gp-ship-lane/fit.py

Writes `fits/settings.json`, for the model with one field for the month and the one with a field for each day too.
"""

import json
import time

import model
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


START = CONFIG["start"]


def field(r, size, reach):
    """A Matérn-3/2 field and its slope by log reach."""
    s = np.sqrt(3) * r / reach
    near = size**2 * np.exp(-s)
    return near * (1 + s), near * s**2


def score(logs, names, r, same, y):
    """-log p(y; θ) and its slopes by the logarithm of each setting."""
    theta = dict(zip(names, np.exp(logs), strict=True))
    n = len(y)
    K, slope = field(r, theta["size"], theta["reach"])
    parts = {"size": 2 * K, "reach": slope}
    A = K.copy()
    if "day_size" in theta:
        G, slope = field(r, theta["day_size"], theta["day_reach"])
        G *= same
        A += G
        parts |= {"day_size": 2 * G, "day_reach": slope * same}
    A[np.diag_indices(n)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    w = cho_solve(factor, y)
    value = 0.5 * (y @ w + n * np.log(2 * np.pi)) + np.log(np.diag(factor[0])).sum()
    M = cho_solve(factor, np.eye(n), overwrite_b=True, check_finite=False)
    M -= np.outer(w, w)  # slope = ½ tr(M ∂A)
    slopes = {name: 0.5 * np.vdot(M, part) for name, part in parts.items()}
    slopes["noise"] = theta["noise"] ** 2 * np.trace(M)
    print(round(value, 1), {k: round(v, 2) for k, v in theta.items()}, flush=True)
    return value, np.array([slopes[name] for name in names])


def fit(names, pixels, start):
    r = cdist(pixels.x[:, :2], pixels.x[:, :2])
    same = pixels.x[:, 2:3] == pixels.x[:, 2]
    found = minimize(
        score, np.log([start[k] for k in names]), args=(names, r, same, pixels.y), jac=True, method="L-BFGS-B",
        options=dict(ftol=1e-7, gtol=0.5),
    )  # fmt: skip
    return dict(zip(names, np.exp(found.x).tolist(), strict=True)), -float(found.fun)


if __name__ == "__main__":
    seen, _, mean = model.load()
    out = dict(mean=mean, readings=len(seen.y), used=model.FIT)
    for which, names in model.SETTINGS.items():
        begin = time.perf_counter()
        start, _ = fit(names, model.some(seen, 2500), START)  # a cheap start
        theta, best = fit(names, model.some(seen), start)
        out[which] = theta | {"score": best}
        print(which, out[which], round(time.perf_counter() - begin), "s", flush=True)
    (model.HERE / "fits/settings.json").write_text(json.dumps(out, indent=1) + "\n")
