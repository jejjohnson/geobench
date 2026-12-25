"""The Gaussian process of tutorial 8.3 and what it keeps for later predictions. Salinities are in 0.001, distances in km.

    y = f(X) + b[float] + ε,   f ~ GP(0, Matérn-3/2),   b ~ N(0, own²),   ε ~ N(0, noise²)

Without `own` in the settings there are no offsets, which is the model that the page's one is compared with.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


HERE = Path(__file__).parent
FIT_MONTH = 202001
NAMES = ("size", "reach", "noise", "own")
# where the search starts, and how far it may go
START = dict(size=40.0, reach=1000.0, noise=12.0, own=8.0)
BOUNDS = dict(
    size=(5.0, 200.0), reach=(100.0, 10_000.0), noise=(0.5, 50.0), own=(0.5, 50.0)
)


def on_sphere(lat, lon):
    """Degrees north and east to a point on the sphere, km, (n, 3)."""
    lat, lon = np.radians(lat), np.radians(lon)
    return 6371.0 * np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def load(month):
    """One month of `data/argo.npz`, with the place on the sphere and the salinity minus its mean."""
    with np.load(HERE / "data/argo.npz") as file:
        use = file["month"] == month
        out = {k: file[k][use] for k in file.files if k != "month"}
    out["where"] = on_sphere(out["lat"], out["lon"])
    out["mean"] = out["sent"].mean()
    out["y"] = out["sent"] - out["mean"]
    return out


def distance(a, b):
    """Straight through the Earth, km."""
    return np.sqrt(
        np.maximum(0.0, (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T)
    )


def kernel(a, b, theta):
    q = np.sqrt(3) * distance(a, b) / theta["reach"]
    return theta["size"] ** 2 * (1 + q) * np.exp(-q)


def covariance(data, theta):
    """A, the covariance of the readings."""
    A = kernel(data["where"], data["where"], theta)
    if theta.get("own"):
        A += theta["own"] ** 2 * (data["name"][:, None] == data["name"])
    A[np.diag_indices_from(A)] += theta["noise"] ** 2
    return A


def score(data, theta):
    """The log marginal likelihood and its slopes along the logarithms of the settings."""
    y, n = data["y"], len(data["y"])
    q = np.sqrt(3) * distance(data["where"], data["where"]) / theta["reach"]
    smooth = theta["size"] ** 2 * np.exp(-q)
    K = smooth * (1 + q)
    A = K.copy()
    if "own" in theta:
        same = data["name"][:, None] == data["name"]
        A += theta["own"] ** 2 * same
    A[np.diag_indices(n)] += theta["noise"] ** 2
    factor = cho_factor(A, lower=True, overwrite_a=True)
    v = cho_solve(factor, y)
    value = -0.5 * (y @ v + n * np.log(2 * np.pi)) - np.log(np.diag(factor[0])).sum()
    inside = np.outer(v, v) - cho_solve(factor, np.eye(n))
    slope = [
        np.vdot(inside, K),
        0.5 * np.vdot(inside, smooth * q**2),
        theta["noise"] ** 2 * np.trace(inside),
    ]
    if "own" in theta:
        slope.append(theta["own"] ** 2 * inside[same].sum())
    return value, np.array(slope)


def fit(data, own=False):
    """The settings with the highest score, that score, and how many times it was computed."""
    names = NAMES if own else NAMES[:3]

    def loss(log):
        value, slope = score(data, dict(zip(names, np.exp(log), strict=True)))
        return -value, -slope

    start = np.log([START[n] for n in names])
    found = minimize(
        loss,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[np.log(BOUNDS[n]) for n in names],
        options=dict(ftol=1e-10, gtol=1e-2),
    )
    return (
        {n: float(v) for n, v in zip(names, np.exp(found.x), strict=True)},
        float(-found.fun),
        int(found.nfev),
    )


def lanczos(A, start, steps):
    """Q (N, steps) and T (steps, steps) with Qᵀ A Q = T. Every new vector is made orthogonal twice."""
    Q = np.zeros((len(start), steps))
    along, off = np.zeros(steps), np.zeros(steps)
    q = start / np.linalg.norm(start)
    for j in range(steps):
        Q[:, j] = q
        w = A @ q
        along[j] = q @ w
        for _ in range(2):
            w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        off[j] = np.linalg.norm(w)
        q = w / off[j]
    return Q, np.diag(along) + np.diag(off[:-1], 1) + np.diag(off[:-1], -1)


def cached_variance(Q, T, cross, size):
    """σ_*² from the Lanczos steps, for the columns of `cross`, and the weights that it stands for."""
    inside = Q.T @ cross
    weights = np.linalg.solve(T, inside)
    return size**2 - (inside * weights).sum(0), Q @ weights


def sea(name="coarse"):
    """The places on the map where the sea is deep enough, (M, 3), and the mask they come from."""
    with np.load(HERE / "data/sea.npz") as file:
        mask = file[name]
    step = 100 / mask.shape[0]
    lat, lon = np.meshgrid(
        np.arange(-40 + step / 2, 60, step),
        np.arange(120 + step / 2, 290, step),
        indexing="ij",
    )
    return on_sphere(lat[mask], lon[mask]), mask


def keep(data, chosen):
    """Only the chosen readings, minus their own mean."""
    out = {k: v[chosen] for k, v in data.items() if np.ndim(v)}
    out["mean"] = out["sent"].mean()
    out["y"] = out["sent"] - out["mean"]
    return out
