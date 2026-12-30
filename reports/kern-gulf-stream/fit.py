"""The numbers of the page: how far apart the four ways are, and what the curve says about the minutes it did not see."""

import json

import numpy as np
from model import (
    ELL,
    EVERY,
    HERE,
    NOISE,
    SIZE,
    bumps,
    features,
    kernel,
    penalty,
    readings,
    record,
    similarity,
    simulated,
    spread,
)

from geobench.tutorials.runs import rms


def crossing_of(x, t, level=20.0):
    i = int(np.argmax(np.asarray(t) < level))
    return float(np.interp(-level, [-t[i - 1], -t[i]], [x[i - 1], x[i]]))


def four(X, y):
    """Against the 19 weights: the largest difference in °C anywhere along the track."""
    new = np.linspace(0, X[-1], 1351)
    first, alpha = similarity(X, y, new)
    gap = lambda f: float(abs(f - first).max())
    few = slice(None, None, 25)
    out = dict(
        alpha=alpha.tolist(),
        price=float(alpha @ kernel(X, X) @ alpha),
        misfit=float((NOISE**4 * alpha**2).mean()),
    )
    out["features"] = {
        str(h): dict(
            n=int(bumps(X, h, X[-1]).shape[1]), gap=gap(features(X, y, new, h))
        )
        for h in (60, 40, 30, 25, 20, 10)
    }
    out["penalty"] = {
        str(j): gap(penalty(X, y, new, waves=j)[0]) for j in (10, 15, 20, 25, 30, 40)
    }
    out["covariance"] = {
        str(n): [
            float(abs(simulated(X, y, new[few], n, s) - first[few]).max())
            for s in range(5)
        ]
        for n in (100, 1000, 10000, 100000)
    }
    out["crossing"] = crossing_of(new, y.mean() + first)
    return out


def test(x, t):
    """37 crossings with other places for the readings, scored on every minute between the first and the last one."""
    rows = []
    for start in range(37):
        X, y = readings(x, t, start)
        inside = (x >= X[0]) & (x <= X[-1])
        at, truth = x[inside], t[inside]
        curve = y.mean() + similarity(X, y, at)[0]
        bar = np.hypot(spread(X, at), NOISE)
        front = abs(at - 430) < 60
        rows.append(
            dict(
                start=start, rbf=rms(curve - truth), lines=rms(np.interp(at, X, y) - truth), nearest=rms(y[abs(at[:, None] - X).argmin(1)] - truth),
                front=rms((curve - truth)[front]), rest=rms((curve - truth)[~front]), inside=float(np.mean(abs(curve - truth) < 2 * bar)), crossing=crossing_of(at, curve),
            )
        )  # fmt: skip
    return rows


def lengths(X, y, x, t):
    """The width of the similarity, judged by leaving out one reading at a time and by the minutes."""
    out, every = [], np.arange(len(X))
    inside = x <= X[-1]
    for ell in (10, 15, 20, 25, 30, 40, 50, 60, 80, 120):
        left = np.array(
            [
                y[n] - y[rest].mean() - similarity(X[rest], y[rest], X[[n]], ell)[0][0]
                for n in every
                for rest in [every != n]
            ]
        )
        out.append(
            dict(
                ell=ell,
                left_out=rms(left),
                minutes=rms(y.mean() + similarity(X, y, x[inside], ell)[0] - t[inside]),
            )
        )
    return out


if __name__ == "__main__":
    x, t = record()
    X, y = readings(x, t)
    said = dict(
        ell=ELL,
        size=SIZE,
        noise=NOISE,
        every=EVERY,
        minutes=len(x),
        length=float(x[-1]),
        mean=float(y.mean()),
        true_crossing=crossing_of(x, t),
        four=four(X, y),
        test=test(x, t),
        lengths=lengths(X, y, x, t),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/four.json").write_text(json.dumps(said, indent=1) + "\n")
    mean = {
        k: round(float(np.mean([r[k] for r in said["test"]])), 3)
        for k in said["test"][0]
    }
    print(
        mean,
        {k: v for k, v in said["four"].items() if k != "alpha"},
        said["lengths"],
        said["true_crossing"],
        sep="\n",
    )
