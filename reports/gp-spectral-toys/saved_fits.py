"""Predict from the saved fits, with numpy alone: no JAX, no kernellib and no refit.

    from saved_fits import load, predict_latent
    fit = load("fits/sla_gaussian.all.0.npz")
    mean, variance = predict_latent(fit, inputs)  # inputs (P, 2): x and y in 1000 km

`mean` and `variance` are of the latent function f. The likelihood turns f into a
prediction: exp(f) is a rate per unit of sea area, 1 / (1 + exp(-f)) a probability, and f
the location of the GEV, whose settings are fit["scale"] and fit["shape"].
"""

import numpy as np


def load(path):
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def basis(inputs, sizes, half_widths):
    """The sines φ_j(x) of the box, (P, M), in kernellib's order; no kernel in them."""
    parts = []
    for d, (size, half) in enumerate(zip(sizes, half_widths)):
        j = np.arange(1, size + 1)
        parts.append(
            np.sin(j * np.pi * (inputs[:, d : d + 1] + half) / (2 * half))
            / np.sqrt(half)
        )
    return (parts[0][:, :, None] * parts[1][:, None, :]).reshape(len(inputs), -1)


def density(fit):
    """The spectral density of the Matérn-5/2 at the frequency of each sine, (M,)."""
    grids = [
        np.arange(1, m + 1) * np.pi / (2 * h)
        for m, h in zip(fit["sizes"], fit["half_widths"])
    ]
    wx, wy = np.meshgrid(*grids, indexing="ij")
    lx, ly = fit["lengthscales"]
    q = (wx * lx) ** 2 + (wy * ly) ** 2
    return (fit["variance"] * lx * ly * 2 * np.pi * 5**3.5 * (5 + q) ** -3.5).ravel()


def predict_latent(fit, inputs, year=None):
    """Mean and variance of f: Φ w, and the squared length of L⁻¹ Φᵀ, where H = L Lᵀ.

    The last columns of Φ are the constant and, for the hottest sea, one per year. Leave
    `year` out there to get the average year.
    """
    phi = basis(inputs, fit["sizes"], fit["half_widths"]) * np.sqrt(density(fit))
    extra = np.zeros((len(inputs), len(fit["weights"]) - phi.shape[1]))
    extra[:, 0] = fit["constant_prior_sd"]
    if year is not None:
        extra[np.arange(len(inputs)), 1 + np.asarray(year) - int(fit["first_year"])] = (
            fit["year_prior_sd"]
        )
    elif extra.shape[1] > 1:
        extra[:, 1:] = fit["year_prior_sd"] / (extra.shape[1] - 1)
    phi = np.hstack([phi, extra])
    mean = fit["centre"] + phi @ fit["weights"]
    if "precision_cholesky" not in fit:  # the folds keep the weights only
        return mean, None
    from scipy.linalg import solve_triangular

    half = solve_triangular(fit["precision_cholesky"].astype(float), phi.T, lower=True)
    return mean, (half**2).sum(0)
