"""Wave heights as Gaussian processes whose settings are cousins: exact scores on a grid of three settings, and the group."""

from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
LEFT_OUT = "41025", "44007"  # more than a quarter of the winter is missing
DAY = 8  # readings
SIZE, MEMORY, NOISE = (
    np.geomspace(0.08, 3, 34),
    np.geomspace(3, 600, 40),
    np.geomspace(0.01, 0.4, 24),
)  # log m, hours, log m
AXES = dict(size=SIZE, memory=MEMORY, noise=NOISE)
MEAN = np.log(1.4), 0.7  # of the logarithm of the height
# (median, spread of the logarithm): what we believe without neighbours
ALONE = dict(size=(0.5, 1.0), memory=(36.0, 1.0), noise=(0.05, 1.0))


def buoys():
    """Names, places and the logarithm of the wave height every three hours, NaN in the holes."""
    z = np.load(HERE / "data/waves.npz")
    keep = ~np.isin(z["name"], LEFT_OUT)
    return (
        z["name"][keep],
        z["lat"][keep],
        z["lon"][keep],
        np.log(z["height"][keep].astype(float)),
    )


def shape(d, memory):
    """Matérn-3/2, with size one."""
    a = np.sqrt(3) * abs(d) / memory
    return (1 + a) * np.exp(-a)


def record(z, first, last):
    """Hours and readings of a stretch, without the holes."""
    t, y = 3.0 * np.arange(first, last), z[first:last]
    good = np.isfinite(y)
    return t[good], y[good]


def scores(t, y):
    """log p(y | size, memory, noise) on the grid, with the mean integrated out. One eigenproblem for each memory."""
    out, y = np.empty((len(SIZE), len(MEMORY), len(NOISE))), y - MEAN[0]
    for j, memory in enumerate(MEMORY):
        w, V = np.linalg.eigh(shape(t[:, None] - t, memory))
        v = np.maximum(w, 0) * SIZE[:, None, None] ** 2 + NOISE[:, None] ** 2
        c, o = V.T @ y, V.T @ np.ones(len(t))
        yy, oy, oo = (c**2 / v).sum(-1), (c * o / v).sum(-1), (o**2 / v).sum(-1)
        out[:, j] = -0.5 * (
            np.log(2 * np.pi * v).sum(-1)
            + yy
            - oy**2 / (oo + MEAN[1] ** -2)
            + np.log(1 + MEAN[1] ** 2 * oo)
        )
    return out


def belief(centre, spread):
    """The log density on the grid of settings whose logarithms are normal."""
    a, b, c = (
        -0.5 * ((np.log(at) - m) / s) ** 2 - np.log(s)
        for at, m, s in zip(AXES.values(), centre, spread, strict=True)
    )
    return a[:, None, None] + b[:, None] + c


def alone():
    m, s = np.array(list(ALONE.values())).T
    return belief(np.log(m), s)


def share(log):
    p = np.exp(log - log.max())
    return p / p.sum()


def margins(p):
    return [p.sum(tuple(i for i in range(3) if i != a)) for a in range(3)]


def quantiles(p, q=(0.05, 0.5, 0.95)):
    out = {}
    for m, (name, at) in zip(margins(p), AXES.items(), strict=True):
        out[name] = np.exp(np.interp(q, np.cumsum(m) - 0.5 * m, np.log(at))).tolist()
    return out


def group(logs, rounds=60):
    """The centre and the spread of the group, from the scores of its members (expectation, maximisation, and again).

    The spread gets two imaginary members with a spread of 0.3, so that it can't fall to zero.
    """
    x = [np.log(at) for at in AXES.values()]
    centre, spread = np.log([m for m, _ in ALONE.values()]), np.ones(3)
    for _ in range(rounds):
        prior = belief(centre, spread)
        parts = [margins(share(log + prior)) for log in logs]
        mean = np.array([[p @ a for p, a in zip(row, x, strict=True)] for row in parts])
        var = (
            np.array([[p @ a**2 for p, a in zip(row, x, strict=True)] for row in parts])
            - mean**2
        )
        centre = mean.mean(0)
        spread = np.sqrt(
            ((var + (mean - centre) ** 2).sum(0) + 2 * 0.3**2) / (len(logs) + 2)
        )
    return centre, spread


def predict(t, y, new, size, memory, noise):
    """Mean and variance of a new reading, with the mean of the sea integrated out."""
    K = (
        size**2 * shape(t[:, None] - t, memory)
        + MEAN[1] ** 2
        + noise**2 * np.eye(len(t))
    )
    k = size**2 * shape(new[:, None] - t, memory) + MEAN[1] ** 2
    A = np.linalg.solve(K, np.column_stack([y - MEAN[0], k.T]))
    return MEAN[0] + k @ A[:, 0], size**2 + MEAN[1] ** 2 + noise**2 - (
        k * A[:, 1:].T
    ).sum(1)
