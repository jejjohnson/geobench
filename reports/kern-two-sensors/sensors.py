"""Temperature, salinity and nitrate off California: one kernel for all three, or one for each? Outputs are in units of their spread in 2015."""

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
BOTTLES = HERE.parent / "kern-water-bottles/data/bottles.npz"
NAMES = "temperature", "salinity", "nitrate"
NITRATE = CONFIG["nitrate"]


def cruise(year):
    """Places (km east, km north, and the depth in 20 times the doublings of 1 + z / 10 m), the three outputs, and the number of the station."""
    with np.load(BOTTLES) as d:
        q = d["year"] == year
        lat, lon, z = d["lat"][q], d["lon"][q], d["depth"][q]
        X = np.c_[(lon + 121) * 93, (lat - 33) * 111, 20 * np.log2(1 + z / 10)].astype(
            float
        )
        return (
            X,
            np.stack([d[k][q] for k in NAMES], 1).astype(float),
            np.unique(d["station"][q], return_inverse=True)[1],
        )


def kernel(A, B, lengths):
    """Matérn 3/2 with one length for the two horizontal directions, and one for the depth."""
    d = np.sqrt(
        3
        * sum(
            ((A[:, None, j] - B[None, :, j]) / lengths[int(j > 1)]) ** 2
            for j in range(3)
        )
    )
    return (1 + d) * np.exp(-d)


def unpack(v, many):
    """The two lengths, the matrix between the outputs, and the noise of each output."""
    L = np.zeros((many, many))
    L[np.tril_indices(many)] = v[2:-many]
    return np.exp(v[:2]), L @ L.T, np.exp(v[-many:])


def misfit(v, X, y, o, many):
    """Minus the log evidence, without the constant. `o` says which output each number is."""
    lengths, B, noise = unpack(v, many)
    c = cho_factor(
        kernel(X, X, lengths) * B[np.ix_(o, o)] + np.diag(noise[o]), lower=True
    )
    return 0.5 * y @ cho_solve(c, y) + np.log(np.diag(c[0])).sum()


def settings(X, Z, steps):
    """The settings with the most evidence. `Z` has one column for each output, all seen at the same places."""
    n, many = Z.shape
    start = np.r_[
        np.log([200, 40]),
        0.7 * np.eye(many)[np.tril_indices(many)],
        np.full(many, np.log(0.01)),
    ]
    got = minimize(
        misfit,
        start,
        (np.tile(X, (many, 1)), Z.T.ravel(), np.repeat(np.arange(many), n), many),
        method="L-BFGS-B",
        options=dict(maxiter=steps),
    )
    return unpack(got.x, many), -got.fun


def together(X, Z, seen, new, target, setting):
    """Guess one output at the places `new`. `seen[j]` says where output j was measured."""
    lengths, B, noise = setting
    A, y = (
        np.concatenate([X[q] for q in seen]),
        np.concatenate([Z[q, j] for j, q in enumerate(seen)]),
    )
    o = np.repeat(np.arange(len(seen)), [q.sum() for q in seen])
    K = kernel(A, A, lengths) * B[np.ix_(o, o)] + np.diag(noise[o])
    return (
        kernel(X[new], A, lengths)
        * B[target][o]
        @ cho_solve(cho_factor(K, lower=True), y)
    )


def as_inputs(X, Z, seen, new, ridge=0.01):
    """The rival: kernel ridge with the temperature and the salinity as columns, an RBF of length one, and no place."""
    bell = lambda P, Q: np.exp(-0.5 * ((P[:, None, :2] - Q[None, :, :2]) ** 2).sum(-1))
    m = Z[seen, NITRATE].mean()
    return m + bell(Z[new], Z[seen]) @ np.linalg.solve(
        bell(Z[seen], Z[seen]) + ridge * np.eye(seen.sum()), Z[seen, NITRATE] - m
    )


def straight(Z, seen, new):
    """The simplest rival: least squares on the temperature and the salinity."""
    A = np.c_[np.ones(len(Z)), Z[:, :2]]
    return A[new] @ np.linalg.lstsq(A[seen], Z[seen, NITRATE], rcond=None)[0]
