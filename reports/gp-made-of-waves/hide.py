"""Hide whole barometers, one tenth of them at a time, and predict everything they measured.

Hiding single hours would not test the map: the same buoy one hour earlier gives the answer away. The settings are those
of `fit.py`, from all barometers, for every way alike. For the waves the sums of the hidden readings are taken away from
the sums of all, so no other reading is touched again. Writes `fits/hidden.json`, the scores, and `fits/hidden.npz`, the
prediction of every reading by every way (mean and standard deviation in hPa, the latter with the noise).
"""

import json
import time

import numpy as np
from fit import FEATURES, HALF_WIDTHS, MODES, SEED, THIN
from model import HERE, Fixed, Random, Weights, exact_map, readings, settings

from geobench.tutorials.kernels import squared_distances
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDS = CONFIG["folds"]


def simple(where, hpa, hidden):
    """The mean of the hour, and the nearest barometer of the hour, from those that are not hidden."""
    mean, near = np.empty(hidden.sum()), np.empty(hidden.sum())
    for t in np.unique(where[:, 2]):
        mine, others = where[hidden, 2] == t, (where[:, 2] == t) & ~hidden
        mean[mine] = hpa[others].mean()
        near[mine] = hpa[others][
            squared_distances(where[hidden][mine, :2], where[others, :2]).argmin(axis=1)
        ]
    return mean, near


def hour_alone(theta, where, y, hidden):
    mean, variance = np.empty(hidden.sum()), np.empty(hidden.sum())
    for t in np.unique(where[:, 2]):
        mine, others = where[hidden, 2] == t, (where[:, 2] == t) & ~hidden
        if mine.any():
            mean[mine], variance[mine] = exact_map(
                theta, where[others, :2], y[others], where[hidden][mine, :2]
            )
    return mean, variance


def judged(off, variance=None, noise=None):
    """The error, and with a bar also the share of readings inside 95 %, the bar without the noise and the log density."""
    out = dict(
        error=float(np.sqrt(np.mean(off**2))), middle=float(np.median(np.abs(off)))
    )
    if variance is None:
        return out
    sd = np.sqrt(variance + noise**2)
    return out | dict(
        inside=float(np.mean(np.abs(off) < 1.96 * sd)), bar=float(np.sqrt(np.mean(variance))),
        nats=float(np.mean(-0.5 * (off / sd) ** 2 - np.log(sd) - 0.5 * np.log(2 * np.pi))),
    )  # fmt: skip


if __name__ == "__main__":
    where, hpa, station = readings()
    centre = hpa.mean()
    y, hour = hpa - centre, where[:, 2] - where[:, 2].min()
    names = np.unique(station)
    fold = np.searchsorted(names, station) % FOLDS
    ways = ["fixed_small", "random", "fixed_large"]
    theta = {way: settings(way) for way in [*ways, "exact", "hours"]}
    waves = {way: Fixed(HALF_WIDTHS, MODES[way]) for way in MODES} | {
        "random": Random(FEATURES, SEED)
    }
    found = {
        way: np.full((2, len(y)), np.nan)
        for way in ["hour_mean", "nearest", "hours", *ways, "exact_4", "exact_2"]
    }

    for way in ways:
        started = time.perf_counter()
        if way in MODES:
            G, b, yy, _ = waves[way].with_settings(
                theta[way], waves[way].pass_over(where, y)
            )
        else:
            G, b, yy, _ = waves[way].pass_over(theta[way], where, y)
        for f in range(FOLDS):
            h = fold == f
            U = waves[way](theta[way], where[h])
            left = Weights(
                G - U.T @ U,
                b - U.T @ y[h],
                yy - y[h] @ y[h],
                (~h).sum(),
                theta[way]["noise"],
            )
            found[way][:, h] = left.map(U)
        print(way, round(time.perf_counter() - started, 1), "s", flush=True)
    for f in range(FOLDS):
        h = fold == f
        for way, mean in zip(
            ("hour_mean", "nearest"), simple(where, hpa, h), strict=True
        ):
            found[way][0, h] = mean - centre
        found["hours"][:, h] = hour_alone(theta["hours"], where, y, h)
        for way, thin in (("exact_4", THIN), ("exact_2", 2)):
            seen = ~h & (hour % thin == 0)
            found[way][:, h] = exact_map(theta["exact"], where[seen], y[seen], where[h])
        print("fold", f, flush=True)

    scores, saved = {}, {}
    for way, (mean, variance) in found.items():
        if way in ("hour_mean", "nearest"):
            scores[way] = judged(y - mean)
            continue
        noise = theta["exact" if way.startswith("exact") else way]["noise"]
        scores[way] = judged(y - mean, variance, noise)
        saved[way] = np.stack([mean + centre, np.sqrt(variance + noise**2)]).astype(
            np.float32
        )
    print(json.dumps(scores, indent=1))
    (HERE / "fits/hidden.json").write_text(json.dumps(scores, indent=1) + "\n")
    np.savez_compressed(HERE / "fits/hidden.npz", **saved)
