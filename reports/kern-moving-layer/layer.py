"""PCA and kernel PCA of temperature profiles, with a straight or a curved way back from the components to the profile."""

import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-split-window"))
from model import rbf, rms, solve  # noqa: F401


LEARN, CHOOSE = (2005, 2008)  # we learn from the years before the first, choose the settings on the years between, and test on the rest


def profiles():
    with np.load(HERE / "data/profiles.npz") as d:
        year = d["day"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        return dict(X=d["temperature"] / 1000, east=d["east"].astype(int), day=d["day"].astype(int), year=year, depth=d["depth"])


def some(d, first, last, many):
    """The rows of up to `many` days of each mooring between two years, evenly spread over its good days."""
    rows = []
    for east in np.unique(d["east"]):
        q = np.flatnonzero((d["east"] == east) & (d["year"] >= first) & (d["year"] < last))
        q = q[np.argsort(d["day"][q])]
        rows.append(q[np.unique(np.linspace(0, len(q) - 1, min(many, len(q))).round().astype(int))])
    return np.concatenate(rows)


def warm_layer(X, depth):
    """How deep the water is 20 °C or warmer: the first crossing, on straight lines between the depths. Zero if the surface is colder."""
    i, row = (X < 20).argmax(1), np.arange(len(X))
    above, below = X[row, i - 1], X[row, i]
    return np.where(i == 0, 0, depth[i - 1] + (depth[i] - depth[i - 1]) * (above - 20) / np.where(i == 0, 1, above - below))


def dots(A, B, length):
    """The dot product if there is no length, which makes kernel PCA the plain one."""
    return A @ B.T if length is None else rbf(A, B, length)


class Components:
    """The leading components of a kernel, from the rows of A."""

    def __init__(self, A, many, length=None):
        K = dots(A, A, length)
        self.A, self.length, self.column, self.all = A, length, K.mean(0), K.mean()
        values, U = np.linalg.eigh(K - self.column - self.column[:, None] + self.all)
        self.values, U = values[::-1][:many], U[:, ::-1][:, :many]
        self.share = self.values / (np.trace(K) - len(K) * self.all)
        self.U, self.Z = U, U * np.sqrt(self.values)

    def __call__(self, new):
        k = dots(new, self.A, self.length)
        return (k - k.mean(1, keepdims=True) - self.column + self.all) @ (self.U / np.sqrt(self.values))


def typical(Z):
    """The median distance between two rows."""
    D = np.sqrt(np.maximum((Z**2).sum(1)[:, None] + (Z**2).sum(1) - 2 * Z @ Z.T, 0))
    return np.median(D[np.triu_indices(len(Z), 1)])


def straight(Z, X, new):
    """What we want as a straight line in each component."""
    P = np.c_[np.ones(len(Z)), Z]
    return np.c_[np.ones(len(new)), new] @ np.linalg.lstsq(P, X, rcond=None)[0]


def curved(Z, X, new, ridge, width=1.0):
    """Kernel ridge from the components back to the profile. `width` is the length, in typical distances."""
    length, mean = width * typical(Z), X.mean(0)
    return mean + rbf(new, Z, length) @ solve(rbf(Z, Z, length), X - mean, ridge)
