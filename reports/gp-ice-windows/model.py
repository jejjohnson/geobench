"""A map of the ice from many small Gaussian processes, one per window.

The height of the ice above the water at a place and day is a mean plus a Gaussian field with the Matérn-3/2 kernel

    k(r) = σ_f² (1 + √3 r) exp(−√3 r),    r² = d² / ℓ² + (t − t')² / τ²,

d in km and t in days, and each reading has its own noise σ_ε. If σ_c > 0, readings that one satellite made on one day
also share an error with the covariance σ_c² exp(−d / ℓ_c). Heights are in cm. Settings are the array
(σ_f, ℓ, τ, σ_ε), or (σ_f, ℓ, τ, σ_ε, σ_c, ℓ_c). Rows of X are (x, y, day, pass), and `pass` numbers a satellite's day.
"""

import json
import os
from pathlib import Path

from geobench.tutorials.settings import read_settings


os.environ.setdefault(
    "OPENBLAS_NUM_THREADS", "1"
)  # four processes with one thread each

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
WIDTH = CONFIG["width"]  # side of a window, km
BORROW = CONFIG["borrow"]  # how far a window reads outside, km
FIT, SEATS, FEWEST = (
    CONFIG["fit"],
    CONFIG["seats"],
    CONFIG["fewest"],
)  # readings in a fit, at most in a solve, and at least in a window
SPREAD = np.array(CONFIG["spread"])  # of the prior on the logarithm of each setting
START = np.array(CONFIG["start"])  # cm, km, days, cm, cm, km


def published():
    """The published 5 km means of the nine days around 1 March 2019, all satellites together."""
    with np.load(HERE / "data/nine_days.npz") as data:
        X = np.stack(
            [data["x"], data["y"], data["day"], 0 * data["day"]], axis=1
        ).astype(float)
        return X, data["cm"].astype(float)


def satellites():
    """5 km means of five times nine days, for each satellite on its own."""
    with np.load(HERE / "data/satellites.npz") as data:
        return {name: data[name] for name in data.files}


def away(X, centre):
    """Largest coordinate difference to a centre: at most half a width inside its square."""
    return np.abs(X[:, :2] - centre).max(axis=1)


def fade(X, centre, half, reach):
    """1 inside a square, 0 outside, smooth over `reach` km on both sides of its border."""
    u = np.clip((np.abs(X[:, :2] - centre) - half) / (2 * reach) + 0.5, 0, 1)
    return (1 - u**2 * (3 - 2 * u)).prod(axis=1)


def squares(a, b):
    """Squared distances in space and in time."""
    return ((a[:, None, :2] - b[None, :, :2]) ** 2).sum(axis=-1), (
        a[:, None, 2] - b[None, :, 2]
    ) ** 2


def ice(theta, a, b):
    """The covariance of the ice."""
    in_space, in_time = squares(a, b)
    r = np.sqrt(3 * (in_space / theta[1] ** 2 + in_time / theta[2] ** 2))
    return theta[0] ** 2 * (1 + r) * np.exp(-r)


def covariance(theta, X):
    """The covariance of the readings."""
    A = ice(theta, X, X)
    if len(theta) == 6:
        same = X[:, None, 3] == X[None, :, 3]
        A += np.where(
            same, theta[4] ** 2 * np.exp(-np.sqrt(squares(X, X)[0]) / theta[5]), 0
        )
    A[np.diag_indices_from(A)] += theta[3] ** 2
    return A


def score(log_theta, X, y):
    """−log p(y) up to a constant, and its slopes in the logarithms of the settings."""
    theta = np.exp(log_theta)
    in_space, in_time = squares(X, X)
    r = np.sqrt(3 * (in_space / theta[1] ** 2 + in_time / theta[2] ** 2))
    steep = theta[0] ** 2 * np.exp(-r)
    K = steep * (1 + r)
    A = K.copy()
    if len(theta) == 6:
        far = np.sqrt(in_space) / theta[5]
        shared = np.where(
            X[:, None, 3] == X[None, :, 3], theta[4] ** 2 * np.exp(-far), 0
        )
        A += shared
    A[np.diag_indices_from(A)] += theta[3] ** 2
    L = cholesky(A, lower=True)
    inverse = cho_solve((L, True), np.eye(len(y)))
    alpha = inverse @ y
    push = -0.5 * (np.outer(alpha, alpha) - inverse)
    slopes = [
        2 * (push * K).sum(),
        3 * (push * steep * in_space).sum() / theta[1] ** 2,
        3 * (push * steep * in_time).sum() / theta[2] ** 2,
    ]
    slopes.append(2 * theta[3] ** 2 * np.trace(push))
    if len(theta) == 6:
        slopes += [2 * (push * shared).sum(), (push * shared * far).sum()]
    return 0.5 * y @ alpha + np.log(np.diag(L)).sum(), np.array(slopes)


def fit(X, y, start):
    """The best settings of one window, with a normal prior on their logarithms around `start`."""
    middle, spread = np.log(start), SPREAD[: len(start)]

    def loss(log_theta):
        try:
            value, slopes = score(log_theta, X, y)
        except LinAlgError:
            return 1e9, np.zeros_like(middle)
        z = (log_theta - middle) / spread
        return value + 0.5 * z @ z, slopes + z / spread

    return np.exp(
        minimize(loss, middle, jac=True, method="L-BFGS-B", options=dict(maxiter=40)).x
    )


def posterior(theta, X, y, places):
    """Mean and variance of the ice at `places`, and the factor of the readings' covariance."""
    L = cholesky(covariance(theta, X), lower=True, overwrite_a=True, check_finite=False)
    half = solve_triangular(L, ice(theta, X, places), lower=True, check_finite=False)
    mean = half.T @ solve_triangular(L, y, lower=True, check_finite=False)
    return mean, theta[0] ** 2 - (half**2).sum(axis=0), L


def write(name, values):
    """A small JSON file with four digits."""

    def short(v):
        if isinstance(v, dict):
            return {k: short(q) for k, q in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [short(q) for q in v]
        return (
            int(v)
            if isinstance(v, (int, np.integer))
            else float(f"{float(v):.4g}")
            if isinstance(v, (float, np.floating))
            else v
        )

    (HERE / "fits" / name).write_text(json.dumps(short(values), indent=1) + "\n")
