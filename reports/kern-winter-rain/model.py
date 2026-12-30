"""Ridge regression with one weight for each cell of the sea, or with one weight for each winter."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
RIDGES = np.logspace(*CONFIG["ridges"])  # what we add to the diagonal, °C²


def winters():
    """The maps as rows, the rain in mm (nan for the winter that is not over), the years of the Novembers, and the cells.

    Each column has the root of its share of the area in it. So the dot product of two rows is the mean over the sea of the product of two maps, in °C².
    """
    with np.load(HERE / "data/winters.npz") as d:
        sea = np.isfinite(d["warmer"]).all(0)
        lat, lon = np.meshgrid(d["latitude"], d["longitude"], indexing="ij")
        cells = np.c_[lat[sea], lon[sea]].astype(float)
        share = np.cos(np.deg2rad(cells[:, 0]))
        share /= share.sum()
        return (
            d["warmer"][:, sea].astype(float) * np.sqrt(share),
            d["rain"].astype(float),
            d["year"],
            cells,
            share,
        )


def primal(X, y, ridge):
    """One weight per column."""
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)


def dual(K, y, ridge):
    """One weight per row, from the dot products alone."""
    return np.linalg.solve(K + ridge * np.eye(len(K)), y)


def middle(K, k=None):
    """Dot products after the mean map of the rows of K is taken out. `k` are those of new maps with the rows."""
    if k is None:
        k = K
    return k - k.mean(1, keepdims=True) - K.mean(0) + K.mean()


def left_out(K, y, ridges=RIDGES):
    """The error when each winter is guessed from the others, mean included, for each ridge."""
    values, U = np.linalg.eigh(middle(K))
    z, out = y - y.mean(), []
    for ridge in ridges:
        inverse = (U / (values + ridge)) @ U.T
        # the mean is a direction without a penalty, so its row of the smoother is 1/N
        out.append((ridge * inverse @ z) / (ridge * np.diag(inverse) - 1 / len(y)))
    return np.array(out)


def forecast(K, y, k):
    """New winters from the old ones. The ridge is the one with the best leave-one-out error among the old ones."""
    ridge = RIDGES[np.argmin((left_out(K, y) ** 2).mean(1))]
    return y.mean() + middle(K, k) @ dual(middle(K), y - y.mean(), ridge), ridge


def nino(X, cells, share):
    """How warm the middle of the Pacific is (5° S to 5° N, 170° to 120° W), °C."""
    box = (abs(cells[:, 0]) <= 5) & (cells[:, 1] >= 190) & (cells[:, 1] <= 240)
    return X[:, box] @ np.sqrt(share[box]) / share[box].sum()
