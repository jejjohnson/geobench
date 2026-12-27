"""Maps without dates, put in order: a graph of neighbours, its smoothest eigenvector, and two ways to place a new map."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).parent
sys.path[1:1] = [str(HERE.parent / "kern-moving-layer"), str(HERE.parent / "kern-split-window")]
from layer import Components, typical  # noqa: E402, F401

EDDIES = "2019", "2020", "2022"


def eddy(name):
    """The days, and one row a map: the sea level in cm at the cells that always have one."""
    with np.load(HERE / "data/gulf.npz") as d:
        level, day = d[f"level_{name}"].reshape(len(d[f"day_{name}"]), -1), d[f"day_{name}"]
        good = (level > -32768).all(0)
        return day, level[:, good] / 10, good


def distances(A, B):
    return np.sqrt(np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T, 0))


def graph(D, k):
    """1 where one of two maps is among the k nearest of the other, else 0."""
    D = D + np.diag(np.full(len(D), np.inf))
    W = np.zeros_like(D)
    np.put_along_axis(W, np.argsort(D, 1, kind="stable")[:, :k], 1, 1)
    return np.maximum(W, W.T)


def pieces(W):
    """How many parts the graph has that no edge connects: the number of eigenvalues that are zero."""
    return int((np.linalg.eigvalsh(np.diag(W.sum(1)) - W) < 1e-9).sum())


def eigenmap(W, many=2):
    """The smoothest functions on the graph, after the constant one: L v = λ D v."""
    root = np.sqrt(W.sum(1))
    values, U = np.linalg.eigh(np.eye(len(W)) - W / root[:, None] / root)
    return values[1 : many + 1], U[:, 1 : many + 1] / root[:, None]


def linear(Z, W, many=1):
    """Locality-preserving projections: the smoothest functions on the graph that are a weighted sum of the columns of Z."""
    d = W.sum(1)
    Z = Z - d @ Z / d.sum()
    root = np.linalg.inv(np.linalg.cholesky((Z.T * d) @ Z))
    values, U = np.linalg.eigh(root @ Z.T @ (np.diag(d) - W) @ Z @ root.T)
    return root.T @ U[:, :many]


def ranks(a, b):
    """The rank correlation. The sign of a coordinate means nothing, so we drop it."""
    return float(abs(np.corrcoef(rankdata(a), rankdata(b))[0, 1]))
