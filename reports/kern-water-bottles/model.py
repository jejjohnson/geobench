"""The bottles, one kernel matrix, and four things to do with it: average, solve, decompose, differentiate."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
ELL, RIDGE, SEED = (
    CONFIG["ell"],
    CONFIG["ridge"],
    CONFIG["seed"],
)  # in standard deviations of each input; λ of the ridge regression; which stations are hidden


def bottles():
    with np.load(HERE / "data/bottles.npz") as file:
        d = {k: file[k].astype(float) for k in file.files}
    first = d["year"] == 2012
    # half of the stations of 2012 make the matrix, the other half is hidden
    stations = np.unique(d["station"][first])
    np.random.default_rng(SEED).shuffle(stations)
    d["mine"] = first & np.isin(d["station"], stations[: len(stations) // 2])
    d["hidden"] = first & ~d["mine"]
    d["later"] = ~first
    raw = np.column_stack([d["temperature"], d["salinity"]])
    d["mean"], d["sd"] = raw[d["mine"]].mean(0), raw[d["mine"]].std(0)
    d["X"] = (raw - d["mean"]) / d["sd"]
    return d


def kernel(A, B, ell=ELL):
    return np.exp(-0.5 * ((A[:, None] - B[None]) ** 2).sum(-1) / ell**2)


def solve(X, y, ell=ELL, ridge=RIDGE):
    return np.linalg.solve(
        kernel(X, X, ell) + ridge * len(y) * np.eye(len(y)), y - y.mean()
    )


def slopes(new, X, alpha, ell=ELL):
    """The gradient of the solved curve at `new`, per standard deviation of each input."""
    return (
        np.einsum("mn,mnd,n->md", kernel(new, X, ell), X[None] - new[:, None], alpha)
        / ell**2
    )


def components(X, ell=ELL):
    """Eigenvalues (largest first) and eigenvectors of the centred matrix."""
    K = kernel(X, X, ell)
    middle = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
    values, vectors = np.linalg.eigh(middle)
    return values[::-1], vectors[:, ::-1]


def distance(K, station, first):
    """Squared MMD between the bottles of two sets of stations, and a function that shuffles whole stations."""
    names, row = np.unique(station, return_inverse=True)
    member = np.eye(len(names))[row]
    G, size = member.T @ K @ member, member.sum(0)
    flag = np.array([first[row == i][0] for i in range(len(names))], float)

    def of(flag):
        u = flag / (size @ flag) - (1 - flag) / (size @ (1 - flag))
        return u @ G @ u

    return of(flag), lambda rng: of(rng.permutation(flag))
