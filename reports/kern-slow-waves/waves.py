"""The sea level eight weeks later, as an average of today's sea level: who should each place listen to? Places are in degrees, the level in cm."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
WEEKS = CONFIG["weeks"]  # from the map that we see to the map that we want
LEARN = CONFIG["learn"]  # maps of 2018 to 2022. The other 104 are of 2023 and 2024


def maps():
    """Places (east, north of the middle of the map), and the maps: the level minus the mean of its map, minus the mean of the first five years."""
    with np.load(HERE / "data/level.npz") as d:
        Z, lat, lon = d["level"].astype(float), d["latitude"], d["longitude"]
    gone = Z < -30000
    sea = ~gone.all(0)
    for t in range(
        1, len(Z)
    ):  # four maps have small holes, which keep the value of the week before
        Z[t] = np.where(gone[t], Z[t - 1], Z[t])
    assert (Z[:, sea] > -30000).all()
    north, east = np.meshgrid(lat - 22.0, lon + 152.0, indexing="ij")
    Z = Z[:, sea] / 10
    Z -= Z.mean(1, keepdims=True)
    return dict(
        at=np.c_[east[sea], north[sea]],
        Z=Z - Z[:LEARN].mean(0),
        sea=sea,
        lat=lat,
        lon=lon,
    )


def pairs(Z):
    """What we see and what we want, for the years to learn from and for the years of the test. No map of the first part comes after 2022."""
    return (Z[: LEARN - WEEKS], Z[WEEKS:LEARN]), (Z[LEARN:-WEEKS], Z[LEARN + WEEKS :])


KNOTS = np.linspace(*CONFIG["knots"])


def asks(at, bend=True):
    """What the query is made of: one, where we are, and eight bumps over the latitude."""
    bumps = np.exp(-0.5 * ((at[:, 1:] - KNOTS) / 4) ** 2)
    return np.c_[np.ones(len(at)), at, bumps if bend else 0 * bumps]


def softmax(score):
    p = np.exp(score - score.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def attend(Wq, Wk, new, old, bend=True):
    """How much each new place listens to each old place."""
    q, k = asks(new, bend) @ Wq, old @ Wk
    return softmax(q @ k.T - 0.5 * (k**2).sum(1))


def start(widths):
    """Heads that are plain kernel smoothers: query and key are the place, divided by the width."""
    heads = []
    for h in widths:
        Wq = np.zeros((11, 2))
        Wq[1:3] = np.eye(2) / h
        heads.append((Wq, np.eye(2) / h))
    return heads, np.ones(len(widths)) / len(widths)


def flat(heads, mix):
    return np.concatenate([*(w.ravel() for h in heads for w in h), mix])


def unflat(v):
    H = len(v) // 27
    return [
        (
            v[26 * h : 26 * h + 22].reshape(11, 2),
            v[26 * h + 22 : 26 * h + 26].reshape(2, 2),
        )
        for h in range(H)
    ], v[26 * H :]


def loss(v, new, old, seen, wanted, bend=True):
    """Mean squared error, and its gradient, by hand."""
    heads, mix = unflat(v)
    Z = asks(new, bend)
    P = [attend(Wq, Wk, new, old, bend) for Wq, Wk in heads]
    F = [seen @ p.T for p in P]  # (maps, new places), one for each head
    off = sum(m * f for m, f in zip(mix, F, strict=True)) - wanted
    n, out = off.size, []
    for (Wq, Wk), m, p, f in zip(heads, mix, P, F, strict=True):
        g = 2 * m / n * p * (off.T @ seen - (off * f).sum(0)[:, None])  # of the scores
        k = old @ Wk
        out += [
            (Z.T @ (g @ k)).ravel(),
            (old.T @ (g.T @ (Z @ Wq) - g.sum(0)[:, None] * k)).ravel(),
        ]
    return (off**2).mean(), np.concatenate([*out, [2 / n * (off * f).sum() for f in F]])


def learn(widths, new, old, seen, wanted, bend=True, steps=150):
    got = minimize(
        loss,
        flat(*start(widths)),
        (new, old, seen, wanted, bend),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=steps),
    )
    return unflat(got.x), got.nit


def guess(model, new, old, seen, bend=True):
    heads, mix = model
    return sum(
        m * seen @ attend(Wq, Wk, new, old, bend).T
        for m, (Wq, Wk) in zip(mix, heads, strict=True)
    )


def patches(D, Z, row):
    """For each place of one latitude, the map around it: from 2 degrees west to 12 degrees east, and 1.5 degrees to both sides. Land is zero."""
    grid = np.zeros((len(Z), *D["sea"].shape))
    grid[:, D["sea"]] = Z
    grid = np.pad(grid, ((0, 0), (3, 3), (4, 24)))
    cols = np.flatnonzero(D["sea"][row])
    return np.stack(
        [grid[:, row : row + 7, c : c + 29].reshape(len(Z), -1) for c in cols], 1
    )


def regress(D, seen, wanted, later, ridges=(1e2, 1e3, 1e4, 1e5, 1e6), hold=52):
    """The strong rival: for each latitude its own linear regression on the 203 values around a place. The ridge is chosen on the last year."""
    out, row_of = np.empty(later.shape), np.nonzero(D["sea"])[0]
    for row in np.unique(row_of):
        q = row_of == row
        A, B = patches(D, seen, row), wanted[:, q]
        fit = lambda X, y, c: np.linalg.solve(
            np.einsum("tia,tib->ab", X, X, optimize=True) + c * np.eye(X.shape[2]),
            np.einsum("tia,ti->a", X, y),
        )
        off = [
            (
                (A[-hold:] @ fit(A[: -hold - WEEKS], B[: -hold - WEEKS], c) - B[-hold:])
                ** 2
            ).mean()
            for c in ridges
        ]
        out[:, q] = patches(D, later, row) @ fit(A, B, ridges[int(np.argmin(off))])
    return out


def lagged(D, seen, wanted, most=40):
    """For each latitude, the shift to the east (degrees) with the largest correlation between today and eight weeks later."""
    grid, later = (np.zeros((len(seen), *D["sea"].shape)) for _ in range(2))
    grid[:, D["sea"]], later[:, D["sea"]] = seen, wanted
    n = grid.shape[2]
    of = lambda i, s: np.corrcoef(grid[:, i, s:].ravel(), later[:, i, : n - s].ravel())[
        0, 1
    ]
    return np.array(
        [0.5 * np.argmax([of(i, s) for s in range(most)]) for i in range(grid.shape[1])]
    )


def nearest_only(P, many):
    """Keep the largest shares of each row."""
    cut = np.partition(P, -many, axis=1)[:, -many][:, None]
    Q = np.where(P >= cut, P, 0)
    return Q / Q.sum(1, keepdims=True)


def low_rank(P, ranks, rng):
    """The best matrices of each rank, by a random sketch."""
    Q = np.linalg.qr(P @ (P.T @ (P @ rng.normal(size=(P.shape[1], max(ranks) + 100)))))[
        0
    ]
    U, s, V = np.linalg.svd(Q.T @ P, full_matrices=False)
    return {r: (Q @ U[:, :r] * s[:r], V[:r]) for r in ranks}


def random_waves(q, k, many, rng):
    """Random Fourier features (tutorial 4.2) for the RBF between queries and keys: two thin matrices."""
    w, b = rng.normal(size=(2, many)), rng.uniform(0, 2 * np.pi, many)
    return (np.sqrt(2 / many) * np.cos(x @ w + b) for x in (q, k))
