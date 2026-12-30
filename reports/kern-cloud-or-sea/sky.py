"""Sea, low cloud or high cloud: classifiers on six infrared columns, with the truth from the drifting buoys of `../kern-split-window`."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import solve_ridge
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-two-dials"))
from ridge import line  # noqa: E402


CONFIG = read_settings(__file__)


NAMES = (
    "at 11.2 µm",
    "11.2 less 12.3 µm",
    "11.2 less 8.4 µm",
    "3.9 less 11.2 µm",
    "log of the spread",
    "slant",
)
KINDS = "sea", "low or thin cloud", "high cloud"
LOW, HIGH = (
    CONFIG["low"],
    CONFIG["high"],
)  # °C that the satellite is colder than the buoy
FARTHEST = CONFIG["farthest"]  # degrees, how slanted the satellite may look


def six(bands, spread, slant):
    """The six columns, from the temperatures at 3.9, 8.4, 10.3, 11.2 and 12.3 micrometres, and the standard deviation at 11.2 in 3 x 3 pixels."""
    warm = bands[..., 3]
    return np.stack(
        [
            warm,
            warm - bands[..., 4],
            warm - bands[..., 1],
            bands[..., 0] - warm,
            np.log(spread + 0.05),
            slant,
        ],
        -1,
    )


def pixels():
    """All pixels with a good drifter, cloudy or not, and what they show.

    We correct the satellite for the damp air with a straight line, learned where the sky is clear. If it is then still more than
    `LOW` colder than the buoy, there is a cloud in the pixel. If it is more than `HIGH` colder, the cloud is high.
    """
    with np.load(HERE.parent / "kern-split-window/data/pairs.npz") as d:
        P = d["pixels"].astype(float)
        X = six(P[:, 4, :5], P[:, :, 3].std(1), d["slant"])
        q = (
            np.isfinite(X).all(1)
            & (d["flag"] == 5)
            & (d["error"] < 0.3)
            & (d["slant"] < FARTHEST)
        )
        day = np.unique(d["time"] // 86400, return_inverse=True)[1]
        X, sea, day, mask, sure = (
            X[q],
            d["sea"][q],
            day[q],
            P[q, 4, 5].astype(int),
            (P[q, :, 5] == 0).all(1)
            & (d["quality"][q] == 0)
            & (np.ptp(P[q, :, 3], axis=1) < 1),
        )
    far = 1 / np.cos(np.radians(X[:, 5]))
    A = np.c_[np.ones(len(X)), X[:, :3], far, X[:, 1] * far]
    cold = A @ np.linalg.lstsq(A[sure], sea[sure], rcond=None)[0] - sea
    return dict(X=X, y=np.digitize(-cold, [LOW, HIGH]), day=day, mask=mask, cold=-cold)


def labels(y):
    """One column for each class: +1 for its rows, -1 for the others."""
    return np.where(y[:, None] == np.arange(3), 1.0, -1.0)


def hinge(K, Y, ridge, tries=50):
    """The squared hinge: solve, drop the rows that are right by more than one, and repeat until the same rows stay.

    A step that makes the loss larger is halved until it does not, so that the rows cannot go round in a circle.
    Returns the weights and the number of solves.
    """

    def loss(a, Ka, t):
        return np.sum(np.maximum(0, 1 - t * Ka) ** 2) + ridge * a @ Ka

    out, solves = np.zeros_like(Y), 0
    for c, t in enumerate(Y.T):
        a, Ka = np.zeros(len(t)), np.zeros(len(t))
        use = np.ones(len(t), bool)
        for _ in range(tries):
            i, full = np.flatnonzero(use), np.zeros(len(t))
            full[i] = solve_ridge(K[np.ix_(i, i)], t[i], ridge)
            solves += 1
            after = t * (K @ full) < 1
            if (after == use).all():
                break
            step, by = 1.0, full - a
            Kby = K @ by
            while (
                loss(a + step * by, Ka + step * Kby, t) > loss(a, Ka, t) and step > 1e-6
            ):
                step /= 2
            a, Ka = a + step * by, Ka + step * Kby
            use = t * Ka < 1
        else:
            raise RuntimeError("The rows keep changing.")
        out[:, c] = full
    return out, solves


def scores(X, y, new, kernel, ridge, loss):
    """The three scores for each row of `new`, and the weights."""
    m, s = X.mean(0), X.std(0)
    A, B = (X - m) / s, (new - m) / s
    K = kernel(A, A)
    a = (
        solve_ridge(K, labels(y), ridge)
        if loss == "squares"
        else hinge(K, labels(y), ridge)[0]
    )
    return kernel(B, A) @ a, a
