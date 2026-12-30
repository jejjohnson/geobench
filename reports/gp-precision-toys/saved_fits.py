"""Predict from the saved fits with numpy and scipy alone: no JAX, no pyrox and no refit.

    from saved_fits import load, predict_latent
    fit = load("fits/hottest_gev.all.0.npz")
    mean, sd = predict_latent(fit, place, height)   # place (M, 2): east and north   [km]

`mean` and `sd` are of the linear predictor η. The likelihood turns η into a prediction:
exp(η) is a rate, 1 / (1 + exp(-η)) a probability, and η the location of the GEV, whose
settings are fit["lik.scale"] and fit["lik.shape"].
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def load(path):
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def precision(fit):
    """The prior precision: one field, or the field and the slope side by side."""
    if fit["slope_field"]:
        parts = [matern(fit, fit[f"{name}.range_sigma"]) for name in ("field", "slope")]
        return sparse.block_diag(parts, format="csc")
    return matern(fit, fit["field.range_sigma"])


def matern(fit, range_sigma):
    """Q of a Matérn field (ν = 1) on the lattice: τ² h² (κ² I + L / h²)²."""
    h, (reach, sd) = float(fit["spacing_km"]), range_sigma
    kappa = np.sqrt(8.0) / reach
    tau = 1.0 / (np.sqrt(4.0 * np.pi) * kappa * sd)
    lines = []
    for n in fit["shape"]:
        ends = np.full(n, 2.0)
        ends[[0, -1]] = 1.0
        lines.append(sparse.diags([-np.ones(n - 1), ends, -np.ones(n - 1)], [-1, 0, 1]))
    laplacian = sparse.kronsum(lines[1], lines[0])  # C order: north varies fastest
    base = kappa**2 * sparse.eye(laplacian.shape[0]) + laplacian / h**2
    return (tau**2 * h**2 * base @ base).tocsc()


def projector(fit, place, height_km=0.0):
    """A: each point reads the four nodes around it, by bilinear weights; a slope, times height."""
    at = (np.atleast_2d(place) - fit["corner_km"]) / float(fit["spacing_km"])
    low = np.clip(np.floor(at).astype(int), 0, fit["shape"] - 2)
    part = at - low
    m, rows, cols, values = len(at), [], [], []
    for a in (0, 1):
        for b in (0, 1):
            rows.append(np.arange(m))
            cols.append((low[:, 0] + a) * fit["shape"][1] + low[:, 1] + b)
            values.append(np.abs(1 - a - part[:, 0]) * np.abs(1 - b - part[:, 1]))
    a = sparse.csr_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(m, int(np.prod(fit["shape"]))),
    )
    if fit["slope_field"]:
        a = sparse.hstack(
            [a, sparse.diags(np.broadcast_to(height_km, m)) @ a], format="csr"
        )
    return a


def posterior_precision(fit):
    """Q + Aᵀ W A, with W the site precisions of the readings."""
    a = projector(fit, fit["place_km"], fit.get("covariate_height", 0.0))
    return (precision(fit) + a.T @ sparse.diags(fit["site_precision"]) @ a).tocsc()


def predict_latent(fit, place, height_km=0.0, sd=True):
    """Mean and standard deviation of η at `place`; the sd costs one sparse factor."""
    a = projector(fit, place, height_km)
    mean = (
        fit["mean_level"]
        + fit["mean_slope"] * np.asarray(height_km)
        + a @ fit["latent_mean"]
    )
    if not sd:
        return mean, None
    factor = splu(
        posterior_precision(fit),
        permc_spec="MMD_AT_PLUS_A",
        options={"SymmetricMode": True},
        diag_pivot_thresh=0.0,
    )
    variance = np.empty(len(mean))
    for start in range(0, len(mean), 500):
        part = a[start : start + 500]
        solved = factor.solve(part.T.toarray()).T
        variance[start : start + 500] = np.asarray(part.multiply(solved).sum(1)).ravel()
    return mean, np.sqrt(variance)
