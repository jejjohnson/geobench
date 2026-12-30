"""Hide one satellite, map the ice from the other two, and predict what the hidden one saw on the middle day.

Five times nine days and three satellites are 15 runs. Each one is done with two models of the error: noise that is new
in every reading, and in addition an error that the readings of one satellite on one day share. All settings come from
the two satellites that are not hidden. Writes `fits/hidden.npz`, which `score.py` reads. About an hour on four cores.
"""

from multiprocessing import get_context

import numpy as np
from model import (
    BORROW,
    FEWEST,
    FIT,
    HERE,
    SEATS,
    START,
    WIDTH,
    away,
    fade,
    fit,
    posterior,
    satellites,
    score,
)
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NEAR = CONFIG["near"]  # radius of the plain mean, km
SOME = CONFIG["some"]  # windows that fit the one setting for all
SMOOTH = CONFIG["smooth"]  # width of the average over the settings of the windows, km
FAR = CONFIG["far"]  # an expert speaks about places up to this many windows away
CENTRES = np.array(
    [
        (x, y)
        for x in range(*CONFIG["centres_east"])
        for y in range(*CONFIG["centres_north"])
    ],
    float,
)
WAYS = ("mean", "one, faded", "committee", "own, cut", "own, faded", "smooth, faded")
HALF = WIDTH / 2


def drawn(centre, count, salt=0):
    """A random part of a window's readings, the same at every call."""
    inside = np.flatnonzero(away(X, centre) <= HALF + BORROW)
    return np.random.default_rng(
        [salt, int(centre[0] + 9999), int(centre[1] + 9999)]
    ).permutation(inside)[:count]


def own(job):
    """The mean and the settings of one window."""
    centre, count = job
    inside = away(X, centre) <= HALF + BORROW
    if inside.sum() < FEWEST:
        return None
    level, some = y[inside].mean(), drawn(centre, FIT)
    return np.concatenate(
        [centre, [inside.sum(), level], fit(X[some], y[some] - level, START[:count])]
    )


def part(job):
    log_theta, centre, level = job
    some = drawn(centre, FIT, salt=1)
    return score(log_theta, X[some], y[some] - level)


def one_for_all(pool, centres, level, count):
    """One setting for the whole Arctic: the best for the sum of the scores of some windows."""

    def loss(log_theta):
        found = pool.map(part, [(log_theta, c, level) for c in centres], chunksize=2)
        return sum(f[0] for f in found), sum(f[1] for f in found)

    return np.exp(
        minimize(
            loss,
            np.log(START[:count]),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=25, ftol=1e-7),
        ).x
    )


def smoothed(windows):
    """The logarithms of the settings, averaged over the windows around."""
    centres = windows[:, :2]
    share = np.exp(
        -0.5 * ((centres[:, None] - centres[None]) ** 2).sum(axis=-1) / SMOOTH**2
    ) * np.sqrt(windows[:, 2])
    return np.exp(share @ np.log(windows[:, 4:]) / share.sum(axis=1)[:, None])


def error(theta):
    """The variance of a new reading around the ice."""
    return theta[3] ** 2 + (theta[4] ** 2 if len(theta) == 6 else 0)


def window(job):
    """Every setting at the hidden places near one window, and along its four sides."""
    centre, settings = job
    some, near = (
        drawn(centre, SEATS),
        np.flatnonzero(away(hidden, centre) < HALF + BORROW),
    )
    along = np.arange(-HALF + 10, HALF, 20.0)
    sides = [
        np.stack(np.broadcast_arrays(*side, 0.0, -1.0), axis=1)
        for side in ((-HALF, along), (HALF, along), (along, -HALF), (along, HALF))
    ]
    sides = np.concatenate(sides) + np.append(centre, [0, 0])
    places = np.concatenate([hidden[near], sides])
    inside, border = [], []
    for level, theta in settings:
        mean, variance, _ = posterior(theta, X[some], y[some] - level, places)
        inside.append(
            np.stack([level + mean, variance, np.full_like(mean, error(theta))])[
                :, : len(near)
            ]
        )
        border.append(level + mean[len(near) :].reshape(4, -1))
    return near, np.array(inside), np.array(border)


def expert(job):
    """One window without borrowed readings, on all places up to FAR windows away."""
    centre, level, theta = job
    mine, near = (
        away(X, centre) <= HALF,
        np.flatnonzero(away(hidden, centre) < HALF + FAR * WIDTH),
    )
    if mine.sum() < 5 or not len(near):
        return None
    return near, *posterior(theta, X[mine], y[mine] - level, hidden[near])[:2]


def glued(windows, answers, which, cut):
    """Mean, variance and error at the hidden places from the answers of all windows."""
    total, out, square = (
        np.zeros(len(hidden)),
        np.zeros((3, len(hidden))),
        np.zeros(len(hidden)),
    )
    for centre, (near, inside, _) in zip(windows[:, :2], answers, strict=True):
        weight = (
            (away(hidden[near], centre) <= HALF).astype(float)
            if cut
            else fade(hidden[near], centre, HALF, BORROW)
        )
        total[near] += weight
        out[:, near] += weight * inside[which]
        square[near] += weight * inside[which, 0] ** 2
    with np.errstate(invalid="ignore"):
        out /= total
        out[1] += square / total - out[0] ** 2
    return out


def committee(level, theta, votes):
    """The robust Bayesian committee machine."""
    prior = theta[0] ** 2
    precision, pull = np.full(len(hidden), 1 / prior), np.zeros(len(hidden))
    for near, mean, variance in votes:
        beta = 0.5 * np.log(prior / variance)
        precision[near] += beta * (1 / variance - 1 / prior)
        pull[near] += beta * mean / variance
    return np.stack(
        [level + pull / precision, 1 / precision, np.full(len(hidden), error(theta))]
    )


def plain():
    """The mean and the spread of the readings within NEAR km."""
    found = [
        y[i] if len(i) > 4 else np.full(5, np.nan)
        for i in cKDTree(X[:, :2]).query_ball_point(hidden[:, :2], NEAR)
    ]
    return np.stack(
        [
            [f.mean() for f in found],
            0 * np.array([len(f) for f in found]),
            [f.var() for f in found],
        ]
    ), np.array([len(f) for f in found])


def steps(windows, answers):
    """How far two neighbours are apart at their border, for each setting."""
    number, out = {tuple(c): n for n, c in enumerate(windows[:, :2])}, []
    for n, (x, up) in enumerate(windows[:, :2]):
        for other, mine, theirs in (((x + WIDTH, up), 1, 0), ((x, up + WIDTH), 3, 2)):
            if other in number:
                out.append(
                    np.abs(
                        answers[n][2][:, mine] - answers[number[other]][2][:, theirs]
                    )
                )
    return np.concatenate(out, axis=1)


def run(data, period, satellite):
    """One period with one satellite hidden."""
    global X, y, hidden  # read by the processes of the pool, which start as copies of this one
    now = data["period"] == period
    rows = np.stack(
        [data["x"], data["y"], data["day"], 10 * data["satellite"] + data["day"]],
        axis=1,
    ).astype(float)
    seen, target = (
        now & (data["satellite"] != satellite),
        now & (data["satellite"] == satellite) & (data["day"] == 0),
    )
    X, y, hidden = rows[seen], data["cm"][seen].astype(float), rows[target]
    level, (around, count) = y.mean(), plain()
    out = dict(place=hidden[:, :2], cm=data["cm"][target], around=count)
    with get_context("fork").Pool(4) as pool:
        for model, size in (("own noise", 4), ("shared error", 6)):
            windows = np.array(
                [
                    w
                    for w in pool.map(own, [(c, size) for c in CENTRES], chunksize=2)
                    if w is not None
                ]
            )
            some = np.random.default_rng([period, satellite]).permutation(len(windows))[
                :SOME
            ]
            one, smooth = (
                one_for_all(pool, windows[some, :2], level, size),
                smoothed(windows),
            )
            jobs = [
                (w[:2], [(level, one), (w[3], w[4:]), (w[3], s)])
                for w, s in zip(windows, smooth, strict=True)
            ]
            answers = pool.map(window, jobs, chunksize=2)
            votes = [
                v
                for v in pool.map(
                    expert, [(c, level, one) for c in CENTRES], chunksize=4
                )
                if v
            ]
            ways = [
                around,
                glued(windows, answers, 0, False),
                committee(level, one, votes),
                glued(windows, answers, 1, True),
            ]
            ways += [
                glued(windows, answers, 1, False),
                glued(windows, answers, 2, False),
            ]
            out |= {
                f"{model}/ways": np.array(ways, dtype="f4"),
                f"{model}/steps": steps(windows, answers).astype("f4"),
            }
            out |= {f"{model}/windows": windows, f"{model}/one": np.append(level, one)}
    return out


if __name__ == "__main__":
    data, found = satellites(), {}
    for period in np.unique(data["period"]):
        for satellite in range(3):
            found |= {
                f"{period}/{satellite}/{k}": v
                for k, v in run(data, period, satellite).items()
            }
            print(
                period,
                satellite,
                *(
                    found[f"{period}/{satellite}/{m}/one"].round(1)
                    for m in ("own noise", "shared error")
                ),
                flush=True,
            )
    np.savez_compressed(HERE / "fits/hidden.npz", **found)
