"""Hide each pass in turn, fit again without it, and predict its readings.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:hide

A pass is one strip across the box, seen within a few minutes. Every method starts from the exact settings of all
readings and climbs its own score on what is left, so the hidden pass only reaches it through that start, and through the mean of
its direction, which `read` takes from all readings (one pass moves it by less than 0.1 psu, for all methods alike). The
prediction is for a reading, noise included: `nats` is the mean log density of a hidden reading, and `inside` the
share within two standard deviations. The `subset` is the exact GP on 400 random readings.
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    MAIN,
    SEED,
    WINDOWS,
    climb,
    exact_map,
    exact_score,
    read,
    score,
    sparse_map,
    spread,
)
from places import start
from windows import MOVE, STAY, moving

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


GAP, FEWEST = (
    CONFIG["gap"],
    CONFIG["fewest"],
)  # days between two passes, and readings that a pass needs
METHODS = ("exact", "vfe", "fitc", "fitc_moved", "vfe_moved", "subset", "mean")


def passes(day):
    """The number of the pass of each reading."""
    order = np.argsort(day.where[:, 2])
    number = np.empty(len(order), int)
    number[order] = np.r_[0, np.cumsum(np.diff(day.where[order, 2]) > GAP)]
    return number


def predict(method, x, y, new):
    """Mean and variance of new readings."""
    theta = start()
    unit = np.exp(theta[1:4])
    if method == "mean":
        return np.full(len(new), y.mean()), np.full(len(new), y.var())
    if method in ("exact", "subset"):
        rows = (
            np.arange(len(y))
            if method == "exact"
            else np.random.default_rng(SEED).choice(len(y), STAY, replace=False)
        )
        theta, _, _ = climb(
            exact_score, theta, x[rows], y[rows], steps=6 if method == "exact" else 60
        )
        mean, var = exact_map(theta, x[rows], y[rows], new)
    elif method.endswith("_moved"):
        way = method.removesuffix("_moved")
        p, _, _ = climb(
            lambda p, x, y: moving(p, x, y, way, MOVE, unit),
            np.r_[theta, (x[spread(x, MOVE, unit)] / unit).ravel()],
            x,
            y,
            steps=200,
        )
        theta = p[:5]
        mean, var = sparse_map(theta, p[5:].reshape(MOVE, 3) * unit, x, y, way, new)
    else:
        z = x[spread(x, STAY, unit)]
        theta, _, _ = climb(lambda p, x, y: score(p, z, x, y, method), theta, x, y)
        mean, var = sparse_map(theta, z, x, y, method, new)
    return np.asarray(mean), np.asarray(var) + np.exp(2 * theta[4])


def one(number):
    day = read(WINDOWS[MAIN])
    hidden = passes(day) == number
    x, y, new, truth = (
        jnp.asarray(day.where[~hidden]),
        day.y[~hidden],
        day.where[hidden],
        day.y[hidden],
    )
    out = dict(hidden=int(hidden.sum()), day=float(new[:, 2].mean()))
    for method in METHODS:
        mean, var = predict(method, x, y, new)
        miss = truth - mean
        out[method] = dict(
            rmse=float(np.sqrt((miss**2).mean())), nats=float(-0.5 * (miss**2 / var + np.log(2 * np.pi * var)).mean()),
            inside=float((miss**2 < 4 * var).mean()), bar=float(np.sqrt(var.mean())),
        )  # fmt: skip
    return out


if __name__ == "__main__":
    number = passes(read(WINDOWS[MAIN]))
    counts = np.bincount(number)
    rows = run_jobs(one, [(int(k),) for k in np.flatnonzero(counts >= FEWEST)])
    weight = np.array([row["hidden"] for row in rows])
    said = {}
    for method in METHODS:
        part = {
            name: np.array([row[method][name] for row in rows])
            for name in ("rmse", "nats", "inside", "bar")
        }
        gap = part["nats"] - np.array([row["exact"]["nats"] for row in rows])
        said[method] = dict(
            rmse=float(np.sqrt((weight * part["rmse"] ** 2).sum() / weight.sum())), nats=float((weight * part["nats"]).sum() / weight.sum()),
            inside=float((weight * part["inside"]).sum() / weight.sum()), bar=float(np.sqrt((weight * part["bar"] ** 2).sum() / weight.sum())),
            behind=float(gap.mean()), behind_error=float(gap.std(ddof=1) / np.sqrt(len(gap))), better=int((gap > 0).sum()),
        )  # fmt: skip
        print(method, {k: round(v, 3) for k, v in said[method].items()})
    (HERE / "fits/hidden.json").write_text(
        json.dumps(
            dict(passes=len(rows), readings=int(weight.sum()), methods=said, rows=rows),
            indent=1,
        )
    )
