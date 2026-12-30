"""What looks unusual? A boundary around good samples, a density, an ellipse, and the part that the data don't explain."""

from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import rbf, solve_ridge
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
LEARN, TEST = CONFIG["learn"], CONFIG["test"]


def readings(ocean):
    """Salinity and temperature, whether an expert rejected the salinity, and the float, the date, the year and the pressure."""
    with np.load(HERE / "data/readings.npz") as d:
        q = d["ocean"] == ocean
        return dict(
            X=np.c_[d["salinity"], d["temperature"]][q].astype(float),
            bad=d["rejected"][q],
            float=d["float"][q],
            date=d["date"][q],
            year=d["date"][q] // 10000,
            pressure=d["pressure"][q],
        )


def split(d, rng):
    """Good samples of two halves of the floats of the first years, and everything from half of the new floats of the last years."""
    first = (d["year"] >= LEARN[0]) & (d["year"] <= LEARN[1])
    floats = np.unique(d["float"][first])
    half = np.isin(d["float"], rng.permutation(floats)[: len(floats) // 2])
    last = (d["year"] >= TEST[0]) & (d["year"] <= TEST[1])
    new = np.setdiff1d(d["float"][last], floats)
    return (
        first & half & ~d["bad"],
        first & ~half & ~d["bad"],
        last & np.isin(d["float"], rng.permutation(new)[: len(new) // 2]),
    )


def one_class(K, outside, tolerance=1e-6, most=1_000_000):
    """The weights and the threshold of a one-class model: min ½ aᵀKa with 0 ≤ a ≤ 1/(outside N) and Σa = 1.

    Each step moves weight between the two samples that break the conditions of the optimum most (SMO).
    """
    n = len(K)
    most_each = 1 / (outside * n)
    a = np.zeros(n)
    whole = int(outside * n)
    a[:whole] = most_each
    if whole < n:
        a[whole] = 1 - whole * most_each
    g, d = K @ a, np.diag(K)
    for _ in range(most):
        i = (low := np.where(a < most_each * (1 - 1e-12), g, np.inf)).argmin()
        j = (high := np.where(a > 0, g, -np.inf)).argmax()
        if high[j] - low[i] < tolerance:
            break
        move = min(
            (g[j] - g[i]) / max(d[i] + d[j] - 2 * K[i, j], 1e-12),
            most_each - a[i],
            a[j],
        )
        a[i] += move
        a[j] = a[j] - move if move < a[j] else 0.0
        g += move * (K[:, i] - K[:, j])
    else:
        raise RuntimeError("the one-class model didn't converge")
    free = (a > 0) & (a < most_each * (1 - 1e-12))
    return a, float(g[free].mean()) if free.any() else float(
        (g[a > 0].max() + g[a == 0].min(initial=g.max())) / 2
    )


def scores(Z, new, lengths, outside, ridge):
    """How unusual the new samples are, one entry a method. A larger number is more unusual, and the boundary is at zero for `one-class`."""
    out = {
        "salinity": abs(new[:, 0]),
        "ellipse": (new * np.linalg.solve(np.cov(Z.T), new.T).T).sum(1),
    }
    for length in lengths:
        k, K = rbf(new, Z, length), rbf(Z, Z, length)
        a, threshold = one_class(K, outside)
        out["one-class", length] = threshold - k @ a
        out["density", length] = -np.log(k.mean(1) + 1e-300)
        out["unexplained", length] = 1 - (k * solve_ridge(K, k.T, ridge).T).sum(1)
    return out


def loglikelihood(Z, new, length):
    """The mean log density of new samples: one bell of this length on each sample of Z."""
    return float(
        np.log(rbf(new, Z, length).mean(1) / (2 * np.pi * length**2) + 1e-300).mean()
    )


def found(score, bad, alarms):
    """The share of the bad samples that are flagged, if this share of the good ones is flagged too."""
    return float((score[bad] > np.quantile(score[~bad], 1 - alarms)).mean())
