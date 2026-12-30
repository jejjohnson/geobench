"""One patch of 600 km, solved with all its readings at once and with every shortcut of the page.

All ways have the same settings, so the distance to the exact map is the price of the shortcut alone.
Writes `fits/patch.npz` and `fits/patch.json`.
"""

import time

import numpy as np
from model import (
    HERE,
    WIDTH,
    away,
    covariance,
    fade,
    fit,
    ice,
    posterior,
    published,
    write,
)
from scipy.linalg import cho_factor, cho_solve

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CORNER, SIDE, PIXELS = (
    np.array(CONFIG["corner"]),
    CONFIG["side"],
    CONFIG["pixels"],
)  # km
START = CONFIG["start"]  # cm, km, days, cm
SOME, TIMES = CONFIG["some"], CONFIG["times"]  # readings of a fit, and fits to average
BORROWED, NEAREST = (0, 25, 50, 100, 150), CONFIG["nearest"]


def patch():
    """Readings of the patch and the pixels of its map, with the corner at 0."""
    X, y = published()
    inside = ((X[:, :2] >= CORNER) & (X[:, :2] < CORNER + SIDE)).all(axis=1)
    X, y = X[inside], y[inside]
    X[:, :2] -= CORNER
    axis = (np.arange(PIXELS) + 0.5) * SIDE / PIXELS
    east, north = np.meshgrid(axis, axis)
    return (
        X,
        y,
        np.stack(
            [east.ravel(), north.ravel(), 0 * east.ravel(), 0 * east.ravel() - 1],
            axis=1,
        ),
    )


def border_step(field):
    """The typical step between the two pixels on both sides of a border."""
    field, cuts = field.reshape(PIXELS, PIXELS), np.arange(1, 3) * PIXELS // 3
    return rms(
        np.concatenate(
            [
                (field[:, cuts] - field[:, cuts - 1]).ravel(),
                (field[cuts] - field[cuts - 1]).ravel(),
            ]
        )
    )


def nearest(theta, X, y, places, count):
    """Each place reads its own closest readings."""
    mean = np.empty(len(places))
    for first in range(0, len(places), 200):
        for i, k in enumerate(ice(theta, places[first : first + 200], X), start=first):
            some = np.argpartition(-k, count)[:count]
            mean[i] = k[some] @ np.linalg.solve(covariance(theta, X[some]), y[some])
    return mean


def combined(prior, means, variances):
    """The rules for experts, as in gaussx's `combine_experts`."""
    gained = 0.5 * np.log(prior / variances)
    rules = dict(
        product=(np.ones_like(means), False),
        average=(np.full_like(means, 1 / len(means)), False),
        committee=(np.ones_like(means), True),
        weighted=(gained, True),
    )
    for name, (votes, kept) in rules.items():
        precision = (votes / variances).sum(axis=0) + (
            1 - votes.sum(axis=0)
        ) / prior * kept
        yield name, (votes * means / variances).sum(axis=0) / precision, 1 / precision


def nested(theta, X, y, places, members):
    """Condition on the means of the experts: gaussx's `nested_experts`."""
    votes = [
        cho_solve(
            cho_factor(covariance(theta, X[m]), lower=True), ice(theta, X[m], places)
        )
        for m in members
    ]
    M = np.empty((len(places), len(members), len(members)))
    for i, a in enumerate(members):
        for j, b in enumerate(members[: i + 1]):
            block = covariance(theta, X[a]) if i == j else ice(theta, X[a], X[b])
            M[:, i, j] = M[:, j, i] = (votes[i] * (block @ votes[j])).sum(axis=0)
    c = np.einsum("gii->gi", M)
    weights = np.linalg.solve(M + 1e-9 * np.eye(len(members)), c[..., None])[..., 0]
    means = np.stack([v.T @ y[m] for v, m in zip(votes, members, strict=True)], axis=1)
    return (weights * means).sum(axis=1), theta[0] ** 2 - (weights * c).sum(axis=1)


if __name__ == "__main__":
    X, y, places = patch()
    level = y.mean()
    y = y - level
    draw = np.random.default_rng(CONFIG["seed"])
    fits = [
        fit(X[some], y[some], START)
        for some in (draw.choice(len(y), SOME, replace=False) for _ in range(TIMES))
    ]
    theta = np.round(np.exp(np.log(fits).mean(axis=0)), 1)
    clock = time.perf_counter()
    exact, variance, L = posterior(theta, X, y, places)
    seconds, whole = time.perf_counter() - clock, 2 * np.log(np.diag(L)).sum()
    out = dict(
        readings=len(y),
        level=level,
        spread=y.std(),
        settings=theta,
        exact=dict(
            seconds=seconds, bar=rms(np.sqrt(variance)), step=border_step(exact)
        ),
    )
    maps = dict(exact=exact)

    centres = np.array(
        [(a, b) for b in (100, 300, 500) for a in (100, 300, 500)], float
    )
    number = lambda P: (
        np.clip(P[:, 1] // WIDTH, 0, 2).astype(int) * 3
        + np.clip(P[:, 0] // WIDTH, 0, 2).astype(int)
    )  # noqa: E731
    own, home, every = number(X), number(places), np.arange(len(places))
    weights = np.stack([fade(places, c, WIDTH / 2, 50) for c in centres])
    weights /= weights.sum(axis=0)
    out["windows"] = {}
    for h in BORROWED:
        members = [
            np.flatnonzero(away(X, c) <= WIDTH / 2 + h)
            if h
            else np.flatnonzero(own == j)
            for j, c in enumerate(centres)
        ]
        clock = time.perf_counter()
        answers = [posterior(theta, X[m], y[m], places) for m in members]
        took = time.perf_counter() - clock
        means, variances = (
            np.array([a[0] for a in answers]),
            np.array([a[1] for a in answers]),
        )
        cut, faded = means[home, every], (weights * means).sum(axis=0)
        faded_variance = (weights * (variances + (means - faded) ** 2)).sum(axis=0)
        maps |= {f"cut{h}": cut, f"fade{h}": faded}
        out["windows"][h] = dict(readings=np.mean([len(m) for m in members]), seconds=took, cut=rms(cut - exact), fade=rms(faded - exact), step=border_step(cut),
                                 cut_bar=rms(np.sqrt(variances[home, every])), fade_bar=rms(np.sqrt(faded_variance)))  # fmt: skip
        if h == 0:
            blocks = sum(2 * np.log(np.diag(a[2])).sum() for a in answers)
            out["divergence"] = 0.5 * (blocks - whole)
            found = [
                *combined(theta[0] ** 2, means, variances),
                ("nested", *nested(theta, X, y, places, members)),
            ]
            out["experts"] = {
                name: dict(off=rms(mean - exact), bar=rms(np.sqrt(v)))
                for name, mean, v in found
            }
    out["nearest"] = {}
    for count in NEAREST:
        maps[f"near{count}"] = nearest(theta, X, y, places, count)
        out["nearest"][count] = rms(maps[f"near{count}"] - exact)

    # the mean over the patch, from every third pixel in both directions
    few = places.reshape(PIXELS, PIXELS, 4)[1::3, 1::3].reshape(-1, 4)
    whose = number(few)

    def joint(m, at):
        half = np.linalg.solve(
            np.linalg.cholesky(covariance(theta, X[m])), ice(theta, X[m], at)
        )
        return ice(theta, at, at) - half.T @ half

    P = joint(np.arange(len(y)), few)
    sd = np.sqrt(np.diag(P))
    each = np.array(
        [
            np.sqrt(joint(away(X, c) <= WIDTH / 2 + 50, few[whose == j]).mean())
            for j, c in enumerate(centres)
        ]
    )
    share = np.bincount(whose) / len(few)  # of the pixels, in each window
    out["mean_of_patch"] = dict(exact=np.sqrt(P.mean()), pixels_apart=np.sqrt((sd**2).sum()) / len(sd), pixels_together=sd.mean(),
                                windows_apart=np.sqrt(((share * each) ** 2).sum()), windows_together=(share * each).sum())  # fmt: skip
    np.savez_compressed(
        HERE / "fits/patch.npz",
        **{k: (v + level).astype("f4") for k, v in maps.items()},
    )
    write("patch.json", out)
    print((HERE / "fits/patch.json").read_text())
