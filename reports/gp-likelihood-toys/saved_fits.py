"""Predict from the saved fits, with numpy alone: no JAX, no pyrox and no refit.

    from saved_fits import load, predict_latent
    fit = load("fits/gev.all.0.npz")
    mean, variance = predict_latent(fit, inputs)  # inputs (M, 3): east / 100 km, north / 100 km, height / km

`mean` and `variance` are of the latent function f. The likelihood turns f into a
prediction: exp(f) is a rate, 1 / (1 + exp(-f)) a probability, and f the location of the
GEV, whose settings are fit["scale"] and fit["shape"].
"""

import numpy as np


def load(path):
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def kernel(fit, a, b):
    """Matérn-5/2 on position and height."""
    a, b = a / fit["lengthscales"], b / fit["lengthscales"]
    squared = ((a[:, None] - b[None]) ** 2).sum(-1)
    r = np.sqrt(5.0 * squared)
    return fit["variance"] * (1.0 + r + r**2 / 3.0) * np.exp(-r)


def predict_latent(fit, inputs):
    """Mean and variance of f at `inputs`, from the weights and the site precisions.

    mean = m(x*) + K*n w,   variance = k** - K*n (Knn + diag(1 / precision))^-1 Kn*
    """
    cross = kernel(fit, inputs, fit["inputs"])
    mean = fit["mean_level"] + fit["mean_slope"] * inputs[:, 2] + cross @ fit["weights"]
    system = kernel(fit, fit["inputs"], fit["inputs"])
    system[np.diag_indices_from(system)] += fit["jitter"] + 1.0 / fit["site_precision"]
    half = np.linalg.solve(np.linalg.cholesky(system), cross.T)
    return mean, np.maximum(fit["variance"] - (half**2).sum(0), 0.0)
