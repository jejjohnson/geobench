"""Maps without dates, put in order: a graph of neighbours, its smoothest eigenvector, and two ways to place a new map."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent

CONFIG = read_settings(__file__)
EDDIES = CONFIG["eddies"]


def eddy(name):
    """The days, and one row a map: the sea level in cm at the cells that always have one."""
    with np.load(HERE / "data/gulf.npz") as d:
        level, day = (
            d[f"level_{name}"].reshape(len(d[f"day_{name}"]), -1),
            d[f"day_{name}"],
        )
        good = (level > -32768).all(0)
        return day, level[:, good] / 10, good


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
