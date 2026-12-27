"""Kernel CCA of two sets of maps: two kernel PCAs, and one SVD between their components."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[1:1] = [str(HERE.parent / "kern-moving-layer"), str(HERE.parent / "kern-split-window")]
from layer import Components, typical  # noqa: E402, F401

LEARN, CHOOSE = 2005, 2012  # we learn from the years before the first, choose the settings on those between, and test on the rest


def months():
    """The two sets of maps, one row a month, as differences from the mean January, February, ... of the years to learn from.
    Each cell has the weight of its area."""
    with np.load(HERE / "data/months.npz") as d:
        out = dict(year=d["first"] + np.arange(len(d["sea"])) // 12, month=np.arange(len(d["sea"])) % 12)
        learn = out["year"] < LEARN
        for name, unit in (("sea", 0.01), ("rain", 0.1)):
            X = d[name].reshape(len(learn), -1).astype(float)
            lat, lon = (v.ravel() for v in np.meshgrid(d[name + "_lat"], d[name + "_lon"], indexing="ij"))
            good = (X > -9999).all(0)
            X, lat, lon = unit * X[:, good], lat[good], lon[good]
            for m in range(12):
                X[out["month"] == m] -= X[learn & (out["month"] == m)].mean(0)
            out[name] = dict(X=X, lat=lat, lon=lon, area=np.sqrt(np.cos(np.deg2rad(lat))), good=good)
    return out


def near(X, length):
    """All components of a kernel on the rows of X, without those that are only rounding. No length: the dot product."""
    with np.errstate(invalid="ignore"):  # the square root of an eigenvalue that is zero, up to rounding
        c = Components(X, len(X), None if length is None else length * typical(X))
    keep = c.values > 1e-9 * c.values[0]
    c.values, c.U, c.Z = c.values[keep], c.U[:, keep], c.Z[:, keep]
    return c


def scaled(c, penalty):
    """What each component is divided by. The penalty is a share of the largest eigenvalue."""
    return np.sqrt(c.values + penalty * c.values[0])


def shared(a, b, penalty, many=5):
    """The pairs that two sets of components share: weights for the components of each, and the correlations with the penalty."""
    U, values, V = np.linalg.svd((a.Z / scaled(a, penalty)).T @ (b.Z / scaled(b, penalty)), full_matrices=False)
    return U[:, :many] / scaled(a, penalty)[:, None], V[:many].T / scaled(b, penalty)[:, None], values[:many]


def correlation(P, Q):
    """Between the columns of two tables."""
    P, Q = P - P.mean(0), Q - Q.mean(0)
    return (P * Q).sum(0) / np.sqrt((P**2).sum(0) * (Q**2).sum(0))
