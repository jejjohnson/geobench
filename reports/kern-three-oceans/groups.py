"""Groups without labels: k-means written with a kernel matrix, and spectral clustering of a graph of neighbours."""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from geobench.tutorials.graphs import distances, graph
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NORTH, SOUTH = (
    CONFIG["north"],
    CONFIG["south"],
)  # ocean, latitudes and longitudes of each sea


def seas(where=NORTH):
    """The profiles of each sea: a dictionary with temperature and salinity (profiles x pressures), the float and the sea's number."""
    with np.load(HERE / "data/profiles.npz") as d:
        d = dict(d)
    d["longitude"] = (d["longitude"] + 180) % 360 - 180
    sea = np.full(len(d["float"]), -1)
    for c, (ocean, (south, north), (west, east)) in enumerate(where.values()):
        sea[
            (d["ocean"] == ocean)
            & (d["latitude"] > south)
            & (d["latitude"] < north)
            & (d["longitude"] >= west)
            & (d["longitude"] < east)
        ] = c
    q = sea >= 0
    return dict(
        T=d["temperature"][q].astype(float),
        S=d["salinity"][q].astype(float),
        float=d["float"][q],
        sea=sea[q],
        pressure=d["pressure"],
    )


def draw(d, profiles, many, rng, equal=True):
    """`many` samples (salinity, temperature) from the chosen profiles: as many from each sea, or as they come."""
    levels = d["T"].shape[1]
    each = (
        [np.flatnonzero(profiles & (d["sea"] == c)) for c in range(d["sea"].max() + 1)]
        if equal
        else [np.flatnonzero(profiles)]
    )
    at = np.concatenate(
        [
            rng.choice(
                (p[:, None] * levels + np.arange(levels)).ravel(),
                many // len(each),
                replace=False,
            )
            for p in each
        ]
    )
    return np.c_[d["S"].ravel()[at], d["T"].ravel()[at]], d["sea"][at // levels]


def right(found, truth):
    """The share of samples in the right group, with the names of the groups given in the best way."""
    C = np.array(
        [
            [((found == i) & (truth == j)).sum() for j in range(truth.max() + 1)]
            for i in range(found.max() + 1)
        ]
    )
    return float(C[linear_sum_assignment(-C)].sum() / len(truth))


def named(found, truth):
    """The same groups, with the number of the sea that each one covers best."""
    C = np.array(
        [
            [((found == i) & (truth == j)).sum() for j in range(truth.max() + 1)]
            for i in range(found.max() + 1)
        ]
    )
    name = np.empty(len(C), int)
    i, j = linear_sum_assignment(-C)
    name[i] = j
    name[np.setdiff1d(np.arange(len(C)), i)] = np.arange(len(j), len(C))
    return name[found]


def to_means(K, a, k):
    """The squared distance of every sample to the mean of every group. No mean is ever formed: only entries of K are used."""
    Z = np.eye(k)[a]
    with np.errstate(divide="ignore", invalid="ignore"):
        KZ = K @ Z / Z.sum(0)
        D = np.diag(K)[:, None] - 2 * KZ + (Z * KZ).sum(0) / Z.sum(0)
    return np.where(np.isfinite(D), D, np.inf)


def descend(K, a, k, most=300):
    """Kernel k-means from the groups `a`: the groups, and the sum of the squared distances to their means."""
    for _ in range(most):
        D = to_means(K, a, k)
        new = D.argmin(1)
        if (new == a).all():
            break
        a = new
    return a, float(to_means(K, a, k)[np.arange(len(a)), a].sum())


def start(K, k, rng):
    """k samples as the first means, each drawn far from the ones before (k-means++)."""
    far = lambda i: np.maximum(np.diag(K) + K[i, i] - 2 * K[i], 0)
    at = [rng.integers(len(K))]
    D = [far(at[0])]
    for _ in range(k - 1):
        p = np.min(D, 0)
        at.append(rng.choice(len(K), p=p / p.sum()))
        D.append(far(at[-1]))
    return np.argmin(D, 0)


def kernel_kmeans(K, k, rng, starts=20):
    """The best of some random starts, and the sum that each start ended with."""
    runs = [descend(K, start(K, k, rng), k) for _ in range(starts)]
    return min(runs, key=lambda r: r[1])[0], [r[1] for r in runs]


def one_by_one(K, a, k, rng, sweeps=200):
    """Kernel k-means that moves one sample at a time, as long as this makes the sum smaller. The diagonal of K makes no difference to it."""
    a, S = a.copy(), K @ np.eye(k)[a]
    size, own, diagonal = (
        np.bincount(a, minlength=k).astype(float),
        np.array([S[a == c, c].sum() for c in range(k)]),
        np.diag(K),
    )
    for _ in range(sweeps):
        moved = 0
        for i in rng.permutation(len(K)):
            c = a[i]
            if size[c] == 1:
                continue
            gain = (own + 2 * S[i] + diagonal[i]) / (size + 1) - own / size
            gain[c] = own[c] / size[c] - (own[c] - 2 * S[i, c] + diagonal[i]) / (
                size[c] - 1
            )  # what its own group would lose
            g = gain.argmax()
            if gain[g] > gain[c] + 1e-12:
                own[c] -= 2 * S[i, c] - diagonal[i]
                own[g] += 2 * S[i, g] + diagonal[i]
                S[:, c] -= K[:, i]
                S[:, g] += K[:, i]
                size[c] -= 1
                size[g] += 1
                a[i] = g
                moved += 1
        if not moved:
            break
    return a


def normal(W):
    """A table of similarities, each divided by the root of its row's sum and of its column's sum."""
    root = np.sqrt(W.sum(1))
    return W / root[:, None] / root


def spectral(U, k, rng):
    """k-means on the k leading eigenvectors (the columns of U, largest first), with each row at length one."""
    Y = U[:, :k] / np.maximum(np.linalg.norm(U[:, :k], axis=1, keepdims=True), 1e-300)
    return kernel_kmeans(Y @ Y.T, k, rng)[0]


def leading(M, many=8):
    values, U = np.linalg.eigh(M)
    return values[::-1][:many], U[:, ::-1][:, :many]


def mixture(Z, k, rng, starts=5, most=200):
    """A mixture of k normal distributions, each with its own shape (EM). The likeliest of some starts."""
    best = -np.inf, None
    for _ in range(starts):
        P = np.eye(k)[start(Z @ Z.T, k, rng)]
        old = -np.inf
        for _ in range(most):
            n = P.sum(0) + 1e-9
            m, logs = P.T @ Z / n[:, None], []
            for c in range(k):
                e = Z - m[c]
                L = np.linalg.cholesky(
                    (e.T * P[:, c]) @ e / n[c] + 1e-4 * np.eye(Z.shape[1])
                )
                logs.append(
                    np.log(n[c] / len(Z))
                    - np.log(np.diag(L)).sum()
                    - 0.5 * (np.linalg.solve(L, e.T) ** 2).sum(0)
                )
            total = np.logaddexp.reduce(logs, 0)
            P = np.exp(np.array(logs) - total).T
            if total.sum() - old < 1e-4:
                break
            old = total.sum()
        if total.sum() > best[0]:
            best = total.sum(), P.argmax(1)
    return best[1]


def halves(D, k, n, rng, times):
    """How often two halves of the samples agree: the groups of one half, given to the other by a vote, against its own groups."""
    same = []
    for _ in range(times):
        a, b = np.split(rng.permutation(len(D)), 2)
        ga, gb = (
            spectral(leading(normal(graph(D[np.ix_(q, q)], n)))[1], k, rng)
            for q in (a, b)
        )
        near = np.argsort(D[np.ix_(b, a)], 1)[:, :n]
        said = np.stack([(ga[near] == c).sum(1) for c in range(k)], 1).argmax(1)
        same.append(right(said, gb))
    return float(np.mean(same))


def vote(A, groups, new, n):
    """The group that most of the n nearest old samples are in."""
    near = np.argpartition(distances(new, A), n, 1)[:, :n]
    return np.stack(
        [(groups[near] == c).sum(1) for c in range(groups.max() + 1)], 1
    ).argmax(1)
